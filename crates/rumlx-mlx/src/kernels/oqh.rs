//! Low-level `oQh v1` Metal 3.2 kernel wrappers (`rumlx_mlx_base.metallib`, `oqh_v1.metal`).
//!
//! Covers:
//! - Row-scale uniform QMV & gather QMV (`bits in {2, 3, 4, 5, 6, 8}`, optional fused pair)
//! - Row-scale prefill QMM & gather QMM via MLX `quantized_matmul` / `gather_qmm`
//!   (`_FOLD_MAX_BITS = 5`: folds `rscale` into group scales/biases for `bits <= 5`,
//!   uses unit scales + post-multiply for `bits in {6, 8}` to avoid BF16 bias rounding)
//! - Producer FWHT ops (`oqh_norm`, `oqh_act` m0/m2/m3 split & pair, `oqh_gnorm` with
//!   explicit [`GatedNormAct::SiLU`] vs [`GatedNormAct::Sigmoid`] isolation)
//! - Rotated-basis and plain-basis dequantization helpers.

use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::ops;
use crate::primitives::{
    oqh_act_had_prim, oqh_gather_qmv_prim, oqh_gnorm_had_prim, oqh_qmv_prim, oqh_rmsnorm_had_prim,
};

/// Maximum bit width for folding `rscale` into MLX affine group `(scales, biases)`.
/// Above 5 bits, `-center * rscale` rounding in BF16/FP16 degrades accuracy, so 6/8-bit
/// uses unit scales (`1.0`, `-center`) and multiplies the output by `rscale`.
const FOLD_MAX_BITS: i32 = 5;

/// Explicit gating activation for `oqh_gnorm` (per-head 128 gated RMSNorm + block FWHT).
///
/// Prevents Qwen4 Sigmoid gating and Qwen3.5 SiLU gating from ever cross-wiring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GatedNormAct {
    /// Qwen3.5 gated RMSNorm: `norm(x) * silu(z)`.
    SiLU = 0,
    /// Qwen4 gated RMSNorm: `norm(x) * sigmoid(z)`.
    Sigmoid = 1,
}

impl GatedNormAct {
    #[inline]
    pub const fn as_code(self) -> i32 {
        self as i32
    }
}

fn select_group_size(k: i32) -> Result<i32, MlxError> {
    for gs in [128, 64, 32] {
        if k % gs == 0 {
            return Ok(gs);
        }
    }
    Err(MlxError::InvalidArg(format!(
        "oqh row-scale K={k} must be divisible by 32, 64, or 128"
    )))
}

fn row_view(
    w: &MlxArray,
    rscale: &MlxArray,
    bits: i32,
    dtype: Dtype,
) -> Result<(MlxArray, MlxArray, i32), MlxError> {
    let w_shape = w.shape();
    let k = (*w_shape.last().ok_or_else(|| {
        MlxError::ShapeMismatch("oqh row_view: weight cannot be scalar".into())
    })?) * 32
        / bits;
    let gs = select_group_size(k)?;
    let center = ((1u32 << bits) - 1) as f32 * 0.5;
    let rs = if rscale.dtype() == dtype {
        rscale.clone()
    } else {
        rscale.astype(dtype)?
    };
    let mut target_shape = rs.shape();
    target_shape.push(k / gs);
    let scales = ops::broadcast_to(&rs.expand_dims(-1)?, &target_shape)?;
    let neg_center = MlxArray::from_f32(-center).astype(dtype)?;
    let biases = scales.mul(&neg_center)?;
    Ok((scales, biases, gs))
}

fn unit_view(
    w: &MlxArray,
    bits: i32,
    dtype: Dtype,
) -> Result<(MlxArray, MlxArray, i32), MlxError> {
    let w_shape = w.shape();
    if w_shape.len() < 2 {
        return Err(MlxError::ShapeMismatch(format!(
            "oqh unit_view expects rank >= 2 weight, got {w_shape:?}"
        )));
    }
    let k = w_shape[w_shape.len() - 1] * 32 / bits;
    let gs = select_group_size(k)?;
    let center = ((1u32 << bits) - 1) as f32 * 0.5;
    let mut shape = w_shape[..w_shape.len() - 1].to_vec();
    shape.push(k / gs);
    let scales = MlxArray::ones(&shape, dtype)?;
    let biases = MlxArray::full(&shape, -center, dtype)?;
    Ok((scales, biases, gs))
}

/// Row-scale oQh v1 QMV (`bits in {2, 3, 4, 5, 6, 8}`, optional fused pair `[..., 2N]`).
pub fn oqh_qmv(
    x: &MlxArray,
    w: &MlxArray,
    rscale: &MlxArray,
    pair: Option<(&MlxArray, &MlxArray)>,
    bits: i32,
) -> Result<MlxArray, MlxError> {
    oqh_qmv_prim(x, w, rscale, pair, bits)
}

/// Row-scale oQh v1 routed-expert gather QMV (`bits in {2, 3, 4, 5, 6, 8}`, optional fused pair).
pub fn oqh_gather_qmv(
    x: &MlxArray,
    w: &MlxArray,
    rscale: &MlxArray,
    indices: &MlxArray,
    pair: Option<(&MlxArray, &MlxArray)>,
    bits: i32,
) -> Result<MlxArray, MlxError> {
    let idx_u32 = if indices.dtype() == Dtype::UInt32 {
        indices.clone()
    } else {
        indices.astype(Dtype::UInt32)?
    };
    oqh_gather_qmv_prim(x, w, rscale, &idx_u32, pair, bits)
}

/// Row-scale oQh v1 prefill QMM through MLX `quantized_matmul` (using NAX where available).
pub fn oqh_qmm(
    x: &MlxArray,
    w: &MlxArray,
    rscale: &MlxArray,
    bits: i32,
) -> Result<MlxArray, MlxError> {
    if bits <= FOLD_MAX_BITS {
        let (s, b, gs) = row_view(w, rscale, bits, x.dtype())?;
        ops::quantized_matmul(x, w, &s, Some(&b), true, Some(gs), Some(bits), "affine")
    } else {
        let (s1, b1, gs) = unit_view(w, bits, x.dtype())?;
        let y = ops::quantized_matmul(x, w, &s1, Some(&b1), true, Some(gs), Some(bits), "affine")?;
        let rs = if rscale.dtype() == y.dtype() {
            rscale.clone()
        } else {
            rscale.astype(y.dtype())?
        };
        y.mul(&rs)
    }
}

/// Row-scale oQh v1 routed-expert gather QMM through MLX `gather_qmm`.
pub fn oqh_gather_qmm(
    x: &MlxArray,
    w: &MlxArray,
    rscale: &MlxArray,
    indices: &MlxArray,
    bits: i32,
    sorted_indices: bool,
) -> Result<MlxArray, MlxError> {
    if bits <= FOLD_MAX_BITS {
        let (s, b, gs) = row_view(w, rscale, bits, x.dtype())?;
        ops::gather_qmm(
            x,
            w,
            &s,
            Some(&b),
            None,
            Some(indices),
            true,
            Some(gs),
            Some(bits),
            "affine",
            sorted_indices,
        )
    } else {
        let (s1, b1, gs) = unit_view(w, bits, x.dtype())?;
        let y = ops::gather_qmm(
            x,
            w,
            &s1,
            Some(&b1),
            None,
            Some(indices),
            true,
            Some(gs),
            Some(bits),
            "affine",
            sorted_indices,
        )?;
        let rs_sel = ops::take_axis(rscale, indices, 0)?;
        let rs_cast = if rs_sel.dtype() == y.dtype() {
            rs_sel
        } else {
            rs_sel.astype(y.dtype())?
        };
        // Match `y` rank: `gather_qmm` keeps the inner unit dim `[..., 1, N]` when `x` has `[..., 1, K]`.
        let rs_aligned = if rs_cast.ndim() + 1 == y.ndim() {
            rs_cast.expand_dims(-2)?
        } else {
            rs_cast
        };
        y.mul(&rs_aligned)
    }
}

/// Fused Row RMSNorm + 256-wide block FWHT (`D % 256 == 0 && D <= 8192`).
/// Returns `(rotated, plain)`.
pub fn oqh_rmsnorm_had(
    x: &MlxArray,
    weight: &MlxArray,
    signs: &MlxArray,
    eps: f32,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let dt = x.dtype();
    let w = if weight.dtype() == dt {
        weight.clone()
    } else {
        weight.astype(dt)?
    };
    let sg = flatten_signs(signs, dt)?;
    oqh_rmsnorm_had_prim(x, &w, &sg, eps)
}

/// Pure input rotation (`mode = 3`): `H_block(x * signs)`.
pub fn oqh_rotate(x: &MlxArray, signs: &MlxArray, block: i32) -> Result<MlxArray, MlxError> {
    let dt = x.dtype();
    let sg = flatten_signs(signs, dt)?;
    oqh_act_had_prim(x, None, &sg, block, 3, false, 0.0)
}

/// Fused activation + block FWHT on separate `(gate, up)` tensors:
/// - `limit == None` -> `mode = 0` (`silu(a) * b`)
/// - `limit == Some(lim)` -> `mode = 2` (`silu(min(a, lim)) * clamp(b, -lim, lim)`)
pub fn oqh_act_pair_had(
    a: &MlxArray,
    b: &MlxArray,
    signs: &MlxArray,
    block: i32,
    limit: Option<f32>,
) -> Result<MlxArray, MlxError> {
    let dt = a.dtype();
    let b_cast = if b.dtype() == dt {
        b.clone()
    } else {
        b.astype(dt)?
    };
    let sg = flatten_signs(signs, dt)?;
    let (mode, lim) = match limit {
        Some(l) => (2, l),
        None => (0, 0.0),
    };
    oqh_act_had_prim(a, Some(&b_cast), &sg, block, mode, false, lim)
}

/// Fused activation + block FWHT on concatenated `[..., 2 * L]` `gate | up` tensor.
pub fn oqh_act_split_had(
    ab: &MlxArray,
    signs: &MlxArray,
    block: i32,
    limit: Option<f32>,
) -> Result<MlxArray, MlxError> {
    let dt = ab.dtype();
    let sg = flatten_signs(signs, dt)?;
    let (mode, lim) = match limit {
        Some(l) => (2, l),
        None => (0, 0.0),
    };
    oqh_act_had_prim(ab, None, &sg, block, mode, true, lim)
}

/// Fused per-head 128 gated RMSNorm + block FWHT with explicit [`GatedNormAct`].
/// Returns `(rotated, plain)`.
pub fn oqh_gnorm_had(
    x: &MlxArray,
    z: &MlxArray,
    weight: &MlxArray,
    signs: &MlxArray,
    eps: f32,
    block: i32,
    gate_act: GatedNormAct,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let out_dt = z.dtype();
    let w = if weight.dtype() == out_dt {
        weight.clone()
    } else {
        weight.astype(out_dt)?
    };
    let sg = flatten_signs(signs, out_dt)?;
    oqh_gnorm_had_prim(x, z, &w, &sg, eps, block, gate_act.as_code())
}

/// Dequantizes a row-scale oQh v1 weight into the **rotated** basis `[N, K]` (without inverse FWHT).
pub fn oqh_dequantize_row_scale_rotated(
    w: &MlxArray,
    rscale: &MlxArray,
    bits: i32,
    dtype: Dtype,
) -> Result<MlxArray, MlxError> {
    let (s1, b1, gs) = unit_view(w, bits, Dtype::Float32)?;
    let w_unit = ops::dequantize(
        w,
        &s1,
        Some(&b1),
        Some(gs),
        Some(bits),
        "affine",
        Some(Dtype::Float32),
    )?;
    let rs = rscale.astype(Dtype::Float32)?.expand_dims(-1)?;
    let w_rot = w_unit.mul(&rs)?;
    if dtype == Dtype::Float32 {
        Ok(w_rot)
    } else {
        w_rot.astype(dtype)
    }
}

/// Dequantizes a row-scale oQh v1 weight back into the **plain** input basis `[N, K]`.
pub fn oqh_dequantize_row_scale(
    w: &MlxArray,
    rscale: &MlxArray,
    signs: &MlxArray,
    block: i32,
    bits: i32,
    dtype: Dtype,
) -> Result<MlxArray, MlxError> {
    let work_dt = if matches!(dtype, Dtype::BFloat16 | Dtype::Float16) {
        dtype
    } else {
        Dtype::BFloat16
    };
    let w_rot = oqh_dequantize_row_scale_rotated(w, rscale, bits, work_dt)?;
    let k = w_rot.dim(-1);
    let ones = MlxArray::ones(&[k], work_dt)?;
    let w_h = oqh_rotate(&w_rot, &ones, block)?;
    let sg = flatten_signs(signs, work_dt)?;
    let plain = w_h.mul(&sg)?;
    if plain.dtype() == dtype {
        Ok(plain)
    } else {
        plain.astype(dtype)
    }
}

/// Dequantizes a group-affine oQh v1 weight into the **rotated** basis `[N, K]`.
pub fn oqh_dequantize_group_affine_rotated(
    w: &MlxArray,
    scales: &MlxArray,
    biases: &MlxArray,
    group_size: i32,
    bits: i32,
    dtype: Dtype,
) -> Result<MlxArray, MlxError> {
    ops::dequantize(
        w,
        scales,
        Some(biases),
        Some(group_size),
        Some(bits),
        "affine",
        Some(dtype),
    )
}

/// Dequantizes a group-affine oQh v1 weight back into the **plain** input basis `[N, K]`.
#[allow(clippy::too_many_arguments)]
pub fn oqh_dequantize_group_affine(
    w: &MlxArray,
    scales: &MlxArray,
    biases: &MlxArray,
    signs: &MlxArray,
    block: i32,
    group_size: i32,
    bits: i32,
    dtype: Dtype,
) -> Result<MlxArray, MlxError> {
    let work_dt = if matches!(dtype, Dtype::BFloat16 | Dtype::Float16) {
        dtype
    } else {
        Dtype::BFloat16
    };
    let w_rot = oqh_dequantize_group_affine_rotated(w, scales, biases, group_size, bits, work_dt)?;
    let k = w_rot.dim(-1);
    let ones = MlxArray::ones(&[k], work_dt)?;
    let w_h = oqh_rotate(&w_rot, &ones, block)?;
    let sg = flatten_signs(signs, work_dt)?;
    let plain = w_h.mul(&sg)?;
    if plain.dtype() == dtype {
        Ok(plain)
    } else {
        plain.astype(dtype)
    }
}

pub(crate) fn flatten_signs(signs: &MlxArray, dtype: Dtype) -> Result<MlxArray, MlxError> {
    let flat = if signs.ndim() == 1 {
        signs.clone()
    } else {
        signs.reshape(&[-1])?
    };
    if flat.dtype() == dtype {
        Ok(flat)
    } else {
        flat.astype(dtype)
    }
}
