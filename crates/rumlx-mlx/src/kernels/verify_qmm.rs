//! Unified verify-shape & M5 NAX quantized matrix multiplication dispatch:
//! - Automatic dispatch for [`quantized_linear_forward_dispatched`] across:
//!   - `msg` (`N >= 16384`, `M in 2..=4`, 4/5/6/8-bit affine)
//!   - `sg8` (`M in 2..=8` & 2-tile `9..=16`, 2/3/4/5/6/8-bit affine, `N % 8 == 0`)
//!   - `row_exact_qmv` (`VerifyRowExact` bit-exact M=1 `qmv_fast`/`qmv` arithmetic)
//!   - `nax_skinny_qmm` (M5/M6 `M in 9..=48`, 4/5/6/8-bit GS64/GS128, `N >= 32`, `N % 32 == 0`)
//!   - `oq_a8_nax` (M5/M6 whitelist `AF4/5/6/8G64` long Prefill `M >= 128`)
//! - Carrier-safe [`grouped_linear_forward`] (`row_exact_qmv` / `vk_group_sg8` +
//!   mixed Dense/Quantized splitting) and [`swiglu_mlp_forward_dispatched`]
//!   (`vk_swiglu_sg8`).
//! - M5 NAX segmented MoE helper [`m5_gather_qmm_nax_dispatch`].
//! - Zero-copy views [`QuantLinearView`], [`DenseLinearView`], and [`LinearProject`]
//!   keeping Tier 2 `kernels` decoupled from Tier 3 `nn::linear`.

use crate::array::{Dtype, MlxArray, QuantMode};
use crate::error::MlxError;
use crate::kernels::elementwise::fused_swiglu;
use crate::metallib::has_nax_jit_consecutive;
use crate::ops;
use crate::primitives;
use crate::telemetry::{QmmDispatchMode, QmmKernel, current_qmm_dispatch_mode, record_qmm};

/// NVFP4 tensor-level scale normalization divisor (`F8E4M3_MAX * F4E2M1_MAX = 448 * 6`).
const NVFP4_GLOBAL_SCALE_DIVISOR: f32 = 2688.0;

/// Zero-copy borrowed view of a dense linear layer (`y = x @ weight^T [+ bias]`).
#[derive(Debug, Clone, Copy)]
pub struct DenseLinearView<'a> {
    pub weight: &'a MlxArray,
    pub bias: Option<&'a MlxArray>,
}

impl DenseLinearView<'_> {
    #[inline]
    pub fn out_features(&self) -> i32 {
        self.weight.dim(0)
    }

    #[inline]
    pub fn in_features(&self) -> i32 {
        self.weight.dim(1)
    }
}

/// Zero-copy borrowed view of a quantized linear layer, keeping Tier 2 `kernels`
/// decoupled from Tier 3 `nn::linear::QuantizedLinear`.
#[derive(Debug, Clone, Copy)]
pub struct QuantLinearView<'a> {
    pub weight: &'a MlxArray,
    pub scales: &'a MlxArray,
    pub biases: Option<&'a MlxArray>,
    pub bias: Option<&'a MlxArray>,
    pub global_scale: Option<&'a MlxArray>,
    pub group_size: i32,
    pub bits: i32,
    pub mode: QuantMode,
}

impl QuantLinearView<'_> {
    #[inline]
    pub fn out_features(&self) -> i32 {
        self.weight.dim(0)
    }

    #[inline]
    pub fn in_features(&self) -> i32 {
        self.scales.dim(1) * self.group_size
    }
}

/// Polymorphic projection seam implemented by Tier 3 linear carriers
/// (`Linear`, `QuantizedLinear`, `GgufLinear`, `OqhLinear`, `TrellisLinear`,
/// `MaybeQuantizedLinear`) so Tier 2 kernels never import `crate::nn`.
pub trait LinearProject {
    fn as_quant_view(&self) -> Option<QuantLinearView<'_>>;

    fn as_dense_view(&self) -> Option<DenseLinearView<'_>> {
        None
    }

    fn project(&self, x: &MlxArray) -> Result<MlxArray, MlxError>;
}

/// Exact MLX v0.32.5 `qmv_fast` K-alignment predicate (`quantized.cpp:151,487`):
/// `K % (pack_factor * (bits == 2 ? 1 : 2) * 32) == 0` (512 for 2/3/4/5-bit, 256 for 6/8-bit).
#[inline]
pub fn mlx_qmv_fast_layout_for_bits(k: i32, bits: i32) -> bool {
    let pack = match bits {
        3 | 5 => 8,
        6 => 4,
        _ => 32 / bits,
    };
    let align = pack * if bits == 2 { 1 } else { 2 } * 32;
    k % align == 0
}

/// Legacy helper kept for backward compatibility (4-bit `K % 512 == 0 && N % 8 == 0`).
#[inline]
pub fn mlx_qmv_fast_layout(k: i32, n: i32) -> bool {
    n % 8 == 0 && k % 512 == 0
}

fn affine_common_eligible<'a>(
    ql: QuantLinearView<'a>,
    x: &MlxArray,
) -> Option<(i32, i32, i32, &'a MlxArray)> {
    if ql.mode != QuantMode::Affine || ql.global_scale.is_some() {
        return None;
    }
    let biases = ql.biases?;
    let dtype = x.dtype();
    if !matches!(dtype, Dtype::BFloat16 | Dtype::Float16)
        || x.ndim() < 2
        || ql.weight.dtype() != Dtype::UInt32
        || ql.weight.ndim() != 2
        || ql.scales.dtype() != dtype
        || biases.dtype() != dtype
        || !matches!(ql.group_size, 32 | 64 | 128)
    {
        return None;
    }
    let k = *x.shape().last()?;
    if k <= 0 || k != ql.in_features() || k % ql.group_size != 0 {
        return None;
    }
    let n = ql.out_features();
    if n <= 0 {
        return None;
    }
    let m = (x.size() / (k as usize)) as i32;
    if m <= 0 {
        return None;
    }
    Some((m, n, k, biases))
}

fn row_exact_eligible(bits: i32, gs: i32, k: i32, _n: i32) -> bool {
    if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) || !matches!(gs, 32 | 64 | 128) || k % 8 != 0 {
        return false;
    }
    // MLX routes K in {64, 128} with power-of-2 bits to `qmv_quad` instead of `qmv`.
    if matches!(k, 64 | 128) && matches!(bits, 2 | 4 | 8) {
        return false;
    }
    let fast = mlx_qmv_fast_layout_for_bits(k, bits);
    let pack = if bits == 3 || bits == 5 {
        8
    } else if bits == 6 {
        4
    } else {
        32 / bits
    };
    let vpt = pack * if fast && bits > 2 { 2 } else { 1 };
    gs % vpt == 0
}

fn apply_linear_bias(out: MlxArray, bias: Option<&MlxArray>) -> Result<MlxArray, MlxError> {
    match bias {
        Some(b) => {
            if b.dtype() == out.dtype() {
                out.add(b)
            } else {
                let b_cast = b.astype(out.dtype())?;
                out.add(&b_cast)
            }
        }
        None => Ok(out),
    }
}

fn stock_quantized_linear_raw(
    ql: QuantLinearView<'_>,
    x: &MlxArray,
) -> Result<MlxArray, MlxError> {
    record_qmm(QmmKernel::StockQuantizedMatmul);
    let raw_out = ops::quantized_matmul(
        x,
        ql.weight,
        ql.scales,
        ql.biases,
        true,
        Some(ql.group_size),
        Some(ql.bits),
        ql.mode.as_str(),
    )?;
    if ql.mode == QuantMode::Nvfp4
        && let Some(gs) = ql.global_scale
    {
        let scale = gs
            .astype(Dtype::Float32)?
            .div(&MlxArray::from_f32(NVFP4_GLOBAL_SCALE_DIVISOR))?;
        let out_dtype = raw_out.dtype();
        return if out_dtype == Dtype::Float32 {
            raw_out.mul(&scale)
        } else {
            raw_out
                .astype(Dtype::Float32)?
                .mul(&scale)?
                .astype(out_dtype)
        };
    }
    Ok(raw_out)
}

#[inline]
fn nax_skinny_eligible(bits: i32, group_size: i32, m: i32, n: i32, k: i32) -> bool {
    (9..=48).contains(&m)
        && matches!(bits, 4 | 5 | 6 | 8)
        && matches!(group_size, 64 | 128)
        && k % group_size == 0
        && k % 64 == 0
        && n >= 32
        && n % 32 == 0
}

fn oq_a8_nax_linear_raw(
    ql: QuantLinearView<'_>,
    biases: &MlxArray,
    x: &MlxArray,
) -> Result<MlxArray, MlxError> {
    // AF8G64 uses GS64 activation scaling + natural K order + checkpoint [N, groups] metadata.
    // AF4/AF5G64 uses rowwise activation scaling + v8 permuted K order + [groups, N] metadata.
    let (act_mode, v8_permute) = if ql.bits == 8 { (1, false) } else { (0, true) };
    let (qa, sa, ra) = primitives::oq_a8_quantize(x, act_mode, v8_permute)?;
    let (scales_for_kernel, biases_for_kernel) = if ql.bits == 8 {
        (ql.scales.clone(), biases.clone())
    } else {
        (
            ql.scales.transpose()?.contiguous()?,
            biases.transpose()?.contiguous()?,
        )
    };
    record_qmm(QmmKernel::OqA8Nax);
    primitives::oq_a8_nax_qmm(
        &qa,
        &sa,
        &ra,
        ql.weight,
        &scales_for_kernel,
        &biases_for_kernel,
        ql.bits,
        act_mode,
    )
}

/// Automatic dispatch entry point for quantized linear projections.
pub fn quantized_linear_forward_dispatched<'a>(
    ql: impl Into<QuantLinearView<'a>>,
    x: &MlxArray,
) -> Result<MlxArray, MlxError> {
    let ql = ql.into();
    let mode = current_qmm_dispatch_mode();

    if let Some((m, n, k, biases)) = affine_common_eligible(ql, x) {
        let has_metal4 = crate::runtime::has_metal4_nax();
        let has_nax = has_nax_jit_consecutive();

        match mode {
            QmmDispatchMode::VerifyRowExact => {
                if (2..=16).contains(&m) && row_exact_eligible(ql.bits, ql.group_size, k, n) {
                    let fast = mlx_qmv_fast_layout_for_bits(k, ql.bits);
                    record_qmm(QmmKernel::RowExactQmv);
                    let mut outs = primitives::row_exact_qmv(
                        x,
                        &[(ql.weight, ql.scales, biases)],
                        ql.group_size,
                        ql.bits,
                        fast,
                    )?;
                    return apply_linear_bias(outs.pop().unwrap(), ql.bias);
                } else if m > 1 {
                    let lead = x.shape()[..x.ndim() - 1].to_vec();
                    let flat = x.reshape(&[m, k])?;
                    let mut rows = Vec::with_capacity(m as usize);
                    for r in 0..m {
                        let xr = flat.slice_axis(0, r, r + 1)?;
                        rows.push(stock_quantized_linear_raw(ql, &xr)?);
                    }
                    let row_refs: Vec<&MlxArray> = rows.iter().collect();
                    let mut out_shape = lead;
                    out_shape.push(n);
                    let y = ops::concatenate(&row_refs, 0)?.reshape(&out_shape)?;
                    return apply_linear_bias(y, ql.bias);
                }
            }
            QmmDispatchMode::VerifyFast => {
                if n >= 16384
                    && (2..=4).contains(&m)
                    && matches!(ql.bits, 4 | 5 | 6 | 8)
                    && k % 8 == 0
                {
                    record_qmm(QmmKernel::Msg);
                    let y = primitives::verify_msg(
                        x,
                        ql.weight,
                        ql.scales,
                        biases,
                        ql.group_size,
                        ql.bits,
                    )?;
                    return apply_linear_bias(y, ql.bias);
                }

                if !has_metal4
                    && (2..=8).contains(&m)
                    && matches!(ql.bits, 2..=6 | 8)
                    && n >= 8
                    && n % 8 == 0
                {
                    record_qmm(QmmKernel::Sg8);
                    let y = primitives::verify_sg8(
                        x,
                        ql.weight,
                        ql.scales,
                        biases,
                        ql.group_size,
                        ql.bits,
                    )?;
                    return apply_linear_bias(y, ql.bias);
                }

                if has_nax && nax_skinny_eligible(ql.bits, ql.group_size, m, n, k) {
                    record_qmm(QmmKernel::NaxSkinnyQmm);
                    let y = primitives::nax_skinny_qmm(
                        x,
                        ql.weight,
                        ql.scales,
                        biases,
                        ql.group_size,
                        ql.bits,
                    )?;
                    return apply_linear_bias(y, ql.bias);
                }

                if !has_metal4
                    && (9..=16).contains(&m)
                    && matches!(ql.bits, 2..=6 | 8)
                    && n >= 8
                    && n % 8 == 0
                {
                    record_qmm(QmmKernel::Sg8);
                    let y = primitives::verify_sg8(
                        x,
                        ql.weight,
                        ql.scales,
                        biases,
                        ql.group_size,
                        ql.bits,
                    )?;
                    return apply_linear_bias(y, ql.bias);
                }

                if has_nax
                    && m >= 128
                    && matches!(ql.bits, 4 | 5 | 6 | 8)
                    && ql.group_size == 64
                    && k % 64 == 0
                    && n % 64 == 0
                {
                    let y = oq_a8_nax_linear_raw(ql, biases, x)?;
                    return apply_linear_bias(y, ql.bias);
                }
            }
            QmmDispatchMode::Normal => {
                if has_nax
                    && m >= 128
                    && matches!(ql.bits, 4 | 5 | 6 | 8)
                    && ql.group_size == 64
                    && k % 64 == 0
                    && n % 64 == 0
                {
                    let y = oq_a8_nax_linear_raw(ql, biases, x)?;
                    return apply_linear_bias(y, ql.bias);
                }
            }
        }
    }

    let raw = stock_quantized_linear_raw(ql, x)?;
    apply_linear_bias(raw, ql.bias)
}

/// Carrier-safe multi-projection forward sharing input `x`.
pub fn grouped_linear_forward(
    layers: &[&dyn LinearProject],
    x: &MlxArray,
) -> Result<Vec<MlxArray>, MlxError> {
    if layers.is_empty() {
        return Ok(Vec::new());
    }
    if layers.len() == 1 {
        return Ok(vec![layers[0].project(x)?]);
    }

    let mode = current_qmm_dispatch_mode();
    let dtype = x.dtype();
    let mut results: Vec<Option<MlxArray>> = vec![None; layers.len()];

    if matches!(dtype, Dtype::BFloat16 | Dtype::Float16) && x.ndim() >= 2 {
        let k = *x.shape().last().unwrap();
        let m = if k > 0 {
            (x.size() / (k as usize)) as i32
        } else {
            0
        };

        match mode {
            QmmDispatchMode::VerifyRowExact if (2..=16).contains(&m) => {
                let mut buckets: Vec<((i32, i32, bool), Vec<usize>)> = Vec::new();
                for (idx, layer) in layers.iter().enumerate() {
                    if let Some(ql) = layer.as_quant_view()
                        && ql.bias.is_none()
                        && let Some((_, n, lk, _)) = affine_common_eligible(ql, x)
                        && lk == k
                        && row_exact_eligible(ql.bits, ql.group_size, k, n)
                    {
                        let key = (ql.bits, ql.group_size, mlx_qmv_fast_layout_for_bits(k, ql.bits));
                        if let Some((_, list)) = buckets.iter_mut().find(|(bk, _)| *bk == key) {
                            list.push(idx);
                        } else {
                            buckets.push((key, vec![idx]));
                        }
                    }
                }
                for ((bits, gs, fast), idxs) in buckets {
                    if idxs.len() < 2 {
                        continue;
                    }
                    for chunk in idxs.chunks(4) {
                        if chunk.len() < 2 {
                            continue;
                        }
                        let mut parts = Vec::with_capacity(chunk.len());
                        for &i in chunk {
                            if let Some(ql) = layers[i].as_quant_view() {
                                parts.push((ql.weight, ql.scales, ql.biases.unwrap()));
                            }
                        }
                        record_qmm(QmmKernel::RowExactQmvGroup);
                        let outs = primitives::row_exact_qmv(x, &parts, gs, bits, fast)?;
                        for (&i, out) in chunk.iter().zip(outs) {
                            results[i] = Some(out);
                        }
                    }
                }
            }
            QmmDispatchMode::VerifyFast if (2..=16).contains(&m) && !crate::runtime::has_metal4_nax() => {
                let mut buckets: Vec<(i32, Vec<usize>)> = Vec::new();
                for (idx, layer) in layers.iter().enumerate() {
                    if let Some(ql) = layer.as_quant_view()
                        && ql.bias.is_none()
                        && matches!(ql.bits, 2..=6 | 8)
                        && let Some((_, n, lk, _)) = affine_common_eligible(ql, x)
                        && lk == k
                        && n % 8 == 0
                    {
                        if let Some((_, list)) =
                            buckets.iter_mut().find(|(bgs, _)| *bgs == ql.group_size)
                        {
                            list.push(idx);
                        } else {
                            buckets.push((ql.group_size, vec![idx]));
                        }
                    }
                }
                for (gs, idxs) in buckets {
                    if idxs.len() < 2 {
                        continue;
                    }
                    for chunk in idxs.chunks(4) {
                        if chunk.len() < 2 {
                            continue;
                        }
                        let mut parts = Vec::with_capacity(chunk.len());
                        for &i in chunk {
                            if let Some(ql) = layers[i].as_quant_view() {
                                parts.push((ql.weight, ql.scales, ql.biases.unwrap(), ql.bits));
                            }
                        }
                        record_qmm(QmmKernel::VkGroupSg8);
                        let outs = primitives::verify_group_sg8(x, &parts, gs)?;
                        for (&i, out) in chunk.iter().zip(outs) {
                            results[i] = Some(out);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let mut final_outs = Vec::with_capacity(layers.len());
    for (idx, slot) in results.into_iter().enumerate() {
        match slot {
            Some(y) => final_outs.push(y),
            None => final_outs.push(layers[idx].project(x)?),
        }
    }
    Ok(final_outs)
}

/// Fused SwiGLU MLP projection `silu(gate(x)) * up(x)`.
pub fn swiglu_mlp_forward_dispatched(
    gate: &dyn LinearProject,
    up: &dyn LinearProject,
    x: &MlxArray,
) -> Result<MlxArray, MlxError> {
    if current_qmm_dispatch_mode() == QmmDispatchMode::VerifyFast
        && !crate::runtime::has_metal4_nax()
        && let (Some(gq), Some(uq)) = (gate.as_quant_view(), up.as_quant_view())
        && gq.bias.is_none()
        && uq.bias.is_none()
        && gq.bits == uq.bits
        && gq.group_size == uq.group_size
        && matches!(gq.bits, 2..=6 | 8)
        && let (Some((m, gn, gk, gb)), Some((_, un, uk, ub))) = (
            affine_common_eligible(gq, x),
            affine_common_eligible(uq, x),
        )
        && gn == un
        && gk == uk
        && gn % 8 == 0
        && (2..=16).contains(&m)
    {
        record_qmm(QmmKernel::VkSwigluSg8);
        return primitives::verify_swiglu_sg8(
            x,
            gq.weight,
            gq.scales,
            gb,
            uq.weight,
            uq.scales,
            ub,
            gq.group_size,
            gq.bits,
        );
    }

    let mut outs = grouped_linear_forward(&[gate, up], x)?;
    let up_out = outs.pop().unwrap();
    let gate_out = outs.pop().unwrap();
    fused_swiglu(&gate_out, &up_out)
}

/// Dispatches M5/M6 NAX segmented single-expert MoE `gather_qmm` (with optional
/// fused SwiGLU epilogue `epi = 1` and zero-copy `row_map`) using 1-expert views
/// to bypass MLX's 50 MiB command buffer auto-flush.
///
/// Returns `Ok(None)` if NAX JIT is unavailable/disabled or shapes fall outside
/// supported affine NAX geometry so callers fall back cleanly.
#[allow(clippy::too_many_arguments)]
pub fn m5_gather_qmm_nax_dispatch(
    x: &MlxArray,
    w_view: &MlxArray,
    scales_view: &MlxArray,
    biases_view: &MlxArray,
    sorted_indices: &MlxArray,
    row_map: Option<&MlxArray>,
    num_experts: i32,
    n_out: i32,
    k_in: i32,
    group_size: i32,
    bits: i32,
    epi: i32,
) -> Result<Option<MlxArray>, MlxError> {
    if !has_nax_jit_consecutive() {
        return Ok(None);
    }
    let dtype = x.dtype();
    if !matches!(dtype, Dtype::BFloat16 | Dtype::Float16)
        || !matches!(bits, 4 | 5 | 6 | 8)
        || !matches!(group_size, 32 | 64 | 128)
        || num_experts <= 0
        || num_experts > 2048
        || n_out <= 0
        || n_out % 32 != 0
        || k_in <= 0
        || k_in % 32 != 0
        || k_in % group_size != 0
        || scales_view.dtype() != dtype
        || biases_view.dtype() != dtype
        || (epi != 0 && n_out % 64 != 0)
    {
        return Ok(None);
    }

    let idx_u32 = if sorted_indices.dtype() == Dtype::UInt32 {
        sorted_indices.clone()
    } else {
        sorted_indices.astype(Dtype::UInt32)?
    };
    let (use_row_map, rmap_u32) = match row_map {
        Some(rm) => {
            let r = if rm.dtype() == Dtype::UInt32 {
                rm.clone()
            } else {
                rm.astype(Dtype::UInt32)?
            };
            (true, r)
        }
        None => (false, idx_u32.clone()),
    };

    record_qmm(if epi != 0 {
        QmmKernel::M5GatherQmmNaxSwiglu
    } else {
        QmmKernel::M5GatherQmmNax
    });

    let out = primitives::m5_gather_qmm_nax(
        x,
        w_view,
        scales_view,
        biases_view,
        &idx_u32,
        &rmap_u32,
        num_experts,
        n_out,
        k_in,
        group_size,
        bits,
        epi,
        use_row_map,
    )?;
    Ok(Some(out))
}
