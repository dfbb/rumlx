//! Shared high-performance fused elementwise & attention-prologue Metal kernels:
//! - [`fused_swiglu`] (`silu(gate) * up`)
//! - [`fused_residual_rmsnorm`] (`h = x + residual; out = rms_norm(h)`)
//! - [`fused_snake1d`] (`x + (1 / (beta + 1e-9)) * sin^2(alpha * x)`)
//! - [`fused_qk_norm_rope`] / [`fused_qk_norm_rope_ex`] (Q/K RMSNorm + full/partial RoPE + layout transpose)

use std::sync::OnceLock;

use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::fast::{self, MetalKernel, TemplateArg};
use crate::metallib::metal_is_available;
use crate::ops;

// ============================================================================
// 1. fused_swiglu(gate, up) -> silu(gate) * up
// ============================================================================

const FUSED_SWIGLU_METAL_SOURCE: &str = r#"
    uint idx = thread_position_in_grid.x;
    if (idx >= uint(N)) return;
    float g = float(gate[idx]);
    float u = float(up[idx]);
    // MLX overflow-safe sigmoid: 1 / (1 + exp(|g|)), selecting branch by sign.
    float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
    float sig = (g < 0.0f) ? sy : (1.0f - sy);
    out[idx] = T((g * sig) * u);
"#;

static SWIGLU_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_swiglu_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = SWIGLU_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_fused_swiglu",
            &["gate", "up"],
            &["out"],
            FUSED_SWIGLU_METAL_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Fused SwiGLU activation: `silu(gate) * up` in a single Metal kernel.
///
/// Supports `Float16`, `BFloat16`, and `Float32` tensors of matching shape.
/// Falls back to composed `ops::silu(gate)?.mul(up)` when Metal is unavailable
/// or for unsupported dtypes.
pub fn fused_swiglu(gate: &MlxArray, up: &MlxArray) -> Result<MlxArray, MlxError> {
    let shape = gate.shape();
    if shape != up.shape() {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_swiglu shape mismatch: gate={shape:?}, up={:?}",
            up.shape()
        )));
    }
    let dtype = gate.dtype();
    let n = gate.size();
    if n == 0 {
        return Ok(gate.clone());
    }
    let up_same = if up.dtype() == dtype {
        up.clone()
    } else {
        up.astype(dtype)?
    };

    if metal_is_available()
        && matches!(dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
        && n <= i32::MAX as usize
    {
        let kernel = get_swiglu_kernel()?;
        let n_i32 = n as i32;
        let tg = n_i32.clamp(1, 256);
        let grid_x = ((n_i32 + tg - 1) / tg) * tg;
        let mut outs = kernel.apply(
            &[gate, &up_same],
            &[&shape],
            &[dtype],
            (grid_x, 1, 1),
            (tg, 1, 1),
            &[("T", TemplateArg::Dtype(dtype)), ("N", TemplateArg::Int(n_i32))],
            None,
            false,
        )?;
        Ok(outs.pop().unwrap())
    } else {
        ops::silu(gate)?.mul(&up_same)
    }
}

// ============================================================================
// 2. fused_residual_rmsnorm(x, residual, weight, eps, zero_centered) -> (out, h)
// ============================================================================

const FUSED_RESIDUAL_RMSNORM_METAL_SOURCE: &str = r#"
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr uint THREADS = 256;
    constexpr uint NSG = 8;

    threadgroup float sg_sum[NSG];

    size_t base = size_t(row) * size_t(D);
    float local_sq = 0.0f;
    for (uint i = tid; i < uint(D); i += THREADS) {
        T h_q = T(float(x[base + i]) + float(residual[base + i]));
        h_out[base + i] = h_q;
        float h_qf = float(h_q);
        local_sq += h_qf * h_qf;
    }
    float s = simd_sum(local_sq);
    if (lane == 0) {
        sg_sum[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = (lane < NSG) ? sg_sum[lane] : 0.0f;
    total_sq = simd_sum(total_sq);
    float inv_rms = metal::precise::rsqrt(total_sq / float(D) + eps_buf[0]);

    for (uint i = tid; i < uint(D); i += THREADS) {
        float hv = float(h_out[base + i]);
        float wv = ZERO_CENTERED ? (1.0f + float(weight[i])) : float(weight[i]);
        normed_out[base + i] = T(hv * inv_rms * wv);
    }
"#;

static RESIDUAL_RMSNORM_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_residual_rmsnorm_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = RESIDUAL_RMSNORM_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_fused_residual_rmsnorm",
            &["x", "residual", "weight", "eps_buf"],
            &["normed_out", "h_out"],
            FUSED_RESIDUAL_RMSNORM_METAL_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Fused residual addition + RMSNorm in a single Metal kernel:
/// `h = x + residual`, `out = rms_norm(h, weight_eff, eps)`.
///
/// When `zero_centered == true`, uses `1.0 + weight` as the multiplicative scale.
/// Supports `Float16`, `BFloat16`, and `Float32`. Returns `(out, h)`.
pub fn fused_residual_rmsnorm(
    x: &MlxArray,
    residual: &MlxArray,
    weight: &MlxArray,
    eps: f32,
    zero_centered: bool,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let shape = x.shape();
    if shape.is_empty() || shape != residual.shape() {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_residual_rmsnorm expects matching non-scalar shapes: x={shape:?}, residual={:?}",
            residual.shape()
        )));
    }
    let dim = *shape.last().unwrap();
    let w_flat = weight.flatten(0, -1)?;
    if w_flat.dim(0) != dim {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_residual_rmsnorm weight len ({}) != last dim ({dim})",
            w_flat.dim(0)
        )));
    }

    let dtype = x.dtype();
    let res_same = if residual.dtype() == dtype {
        residual.clone()
    } else {
        residual.astype(dtype)?
    };
    let num_rows: usize = shape[..shape.len() - 1].iter().map(|&d| d as usize).product();
    if num_rows == 0 || dim == 0 {
        let h = x.add(&res_same)?;
        return Ok((h.clone(), h));
    }

    if metal_is_available()
        && matches!(dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
        && num_rows <= (i32::MAX / 256) as usize
    {
        let kernel = get_residual_rmsnorm_kernel()?;
        let w_cast = if w_flat.dtype() == dtype {
            w_flat
        } else {
            w_flat.astype(dtype)?
        };
        let eps_buf = MlxArray::from_slice_f32(&[eps], &[1])?;
        let outs = kernel.apply(
            &[x, &res_same, &w_cast, &eps_buf],
            &[&shape, &shape],
            &[dtype, dtype],
            ((num_rows as i32) * 256, 1, 1),
            (256, 1, 1),
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("D", TemplateArg::Int(dim)),
                ("ZERO_CENTERED", TemplateArg::Bool(zero_centered)),
            ],
            None,
            false,
        )?;
        let mut iter = outs.into_iter();
        let normed_out = iter.next().unwrap();
        let h_out = iter.next().unwrap();
        Ok((normed_out, h_out))
    } else {
        let h = x.add(&res_same)?;
        let eff_w = if zero_centered {
            w_flat
                .astype(Dtype::Float32)?
                .add(&MlxArray::from_f32(1.0))?
                .astype(dtype)?
        } else if w_flat.dtype() == dtype {
            w_flat
        } else {
            w_flat.astype(dtype)?
        };
        let out = fast::rms_norm(&h, Some(&eff_w), eps)?;
        Ok((out, h))
    }
}

// ============================================================================
// 3. fused_snake1d(x, alpha, beta_opt) -> x + (1 / (beta + 1e-9)) * sin^2(alpha * x)
// ============================================================================

const FUSED_SNAKE1D_METAL_SOURCE: &str = r#"
    uint idx = thread_position_in_grid.x;
    if (idx >= uint(N)) return;
    uint c = idx % uint(C);
    float xv = float(x[idx]);
    float a = float(alpha[c]);
    float b = float(beta[c]);
    float s = metal::precise::sin(xv * a);
    out[idx] = T(xv + (s * s) / (b + 1e-9f));
"#;

static SNAKE1D_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_snake1d_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = SNAKE1D_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_fused_snake1d",
            &["x", "alpha", "beta"],
            &["out"],
            FUSED_SNAKE1D_METAL_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Fused periodic Snake1d / SnakeBeta activation in a single Metal kernel:
/// `x + (1 / (beta + 1e-9)) * sin^2(alpha * x)`.
///
/// Expects NLC (`[..., C]`) layout for `x`. When `beta_opt` is `None`, uses
/// `beta = alpha` (standard FishS1Dac `Snake1d`). `alpha` and optional `beta`
/// may have shape `[C]`, `[1, C, 1]`, or `[1, 1, C]` and are flattened to `[C]`.
/// Supports `Float16`, `BFloat16`, and `Float32`.
pub fn fused_snake1d(
    x: &MlxArray,
    alpha: &MlxArray,
    beta_opt: Option<&MlxArray>,
) -> Result<MlxArray, MlxError> {
    let shape = x.shape();
    if shape.is_empty() {
        return Err(MlxError::ShapeMismatch(
            "fused_snake1d requires at least a 1D tensor".into(),
        ));
    }
    let c = *shape.last().unwrap();
    let alpha_flat = alpha.flatten(0, -1)?;
    if alpha_flat.dim(0) != c {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_snake1d alpha len ({}) != last dim ({c})",
            alpha_flat.dim(0)
        )));
    }
    let beta_flat = match beta_opt {
        Some(b) => {
            let bf = b.flatten(0, -1)?;
            if bf.dim(0) != c {
                return Err(MlxError::ShapeMismatch(format!(
                    "fused_snake1d beta len ({}) != last dim ({c})",
                    bf.dim(0)
                )));
            }
            bf
        }
        None => alpha_flat.clone(),
    };

    let dtype = x.dtype();
    let n = x.size();
    if n == 0 {
        return Ok(x.clone());
    }

    if metal_is_available()
        && matches!(dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
        && n <= i32::MAX as usize
    {
        let kernel = get_snake1d_kernel()?;
        let a_cast = if alpha_flat.dtype() == dtype {
            alpha_flat
        } else {
            alpha_flat.astype(dtype)?
        };
        let b_cast = if beta_flat.dtype() == dtype {
            beta_flat
        } else {
            beta_flat.astype(dtype)?
        };
        let n_i32 = n as i32;
        let tg = n_i32.clamp(1, 256);
        let grid_x = ((n_i32 + tg - 1) / tg) * tg;
        let mut outs = kernel.apply(
            &[x, &a_cast, &b_cast],
            &[&shape],
            &[dtype],
            (grid_x, 1, 1),
            (tg, 1, 1),
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("N", TemplateArg::Int(n_i32)),
                ("C", TemplateArg::Int(c)),
            ],
            None,
            false,
        )?;
        Ok(outs.pop().unwrap())
    } else {
        let x_f32 = x.astype(Dtype::Float32)?;
        let a_f32 = alpha_flat.astype(Dtype::Float32)?;
        let b_f32 = beta_flat.astype(Dtype::Float32)?;
        let s = ops::sin(&x_f32.mul(&a_f32)?)?.square()?;
        let inv = ops::reciprocal(&b_f32.add(&MlxArray::from_f32(1e-9))?)?;
        let out = x_f32.add(&s.mul(&inv)?)?;
        if dtype == Dtype::Float32 {
            Ok(out)
        } else {
            out.astype(dtype)
        }
    }
}

// ============================================================================
// 4. fused_qk_norm_rope(q, k, q_w, k_w, cos, sin, eps)
// ============================================================================

const FUSED_QK_NORM_ROPE_METAL_SOURCE: &str = r#"
    constexpr uint NSG = 4;
    uint sg_global = threadgroup_position_in_grid.x * NSG + simdgroup_index_in_threadgroup;
    uint total_rows = uint(B) * uint(L) * uint(HQ + HK);
    if (sg_global >= total_rows) return;

    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint heads_tot = uint(HQ + HK);
    uint h_comb = sg_global % heads_tot;
    uint bl = sg_global / heads_tot;
    uint l = bl % uint(L);
    uint b = bl / uint(L);

    bool is_q = (h_comb < uint(HQ));
    uint h = is_q ? h_comb : (h_comb - uint(HQ));

    // Per-simdgroup scratch buffer for normalized values (supports D <= 512).
    threadgroup float norm_buf[NSG * D];
    threadgroup float* row_buf = norm_buf + sg * uint(D);

    float ss = 0.0f;
    if (is_q) {
        size_t qb = size_t(b) * q_strides[0] + size_t(l) * q_strides[1]
            + size_t(h) * size_t(D) * q_strides[2];
        for (uint c = lane; c < uint(D); c += 32u) {
            float v = float(q[qb + size_t(c) * q_strides[2]]);
            row_buf[c] = v;
            ss += v * v;
        }
    } else {
        size_t kb = size_t(b) * k_strides[0] + size_t(l) * k_strides[1]
            + size_t(h) * size_t(D) * k_strides[2];
        for (uint c = lane; c < uint(D); c += 32u) {
            float v = float(k[kb + size_t(c) * k_strides[2]]);
            row_buf[c] = v;
            ss += v * v;
        }
    }
    ss = simd_sum(ss);
    float inv_rms = metal::precise::rsqrt(ss / float(D) + eps_buf[0]);

    for (uint c = lane; c < uint(D); c += 32u) {
        float wv = is_q
            ? float(wq[size_t(c) * wq_strides[0]])
            : float(wk[size_t(c) * wk_strides[0]]);
        float w_eff = ZERO_CENTERED ? (1.0f + wv) : wv;
        row_buf[c] = row_buf[c] * inv_rms * w_eff;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint cos_b = (COS_BATCHED != 0) ? b : 0u;
    size_t cos_row = size_t(cos_b) * cos_t_strides[0] + size_t(l) * cos_t_strides[1];
    size_t sin_row = size_t(cos_b) * sin_t_strides[0] + size_t(l) * sin_t_strides[1];

    device T* dst = is_q
        ? (out_q + ((size_t(b) * uint(HQ) + h) * uint(L) + l) * uint(D))
        : (out_k + ((size_t(b) * uint(HK) + h) * uint(L) + l) * uint(D));

    uint half_d = uint(D) >> 1;
    for (uint p = lane; p < half_d; p += 32u) {
        #pragma STDC FP_CONTRACT OFF
        if (p < uint(ROT_HALF)) {
            float cosine = float(cos_t[cos_row + size_t(p) * cos_t_strides[2]]);
            float sine = float(sin_t[sin_row + size_t(p) * sin_t_strides[2]]);
            uint i0 = TRADITIONAL ? (2u * p) : p;
            uint i1 = TRADITIONAL ? (2u * p + 1u) : (p + uint(ROT_HALF));
            float a = row_buf[i0];
            float bv = row_buf[i1];
            dst[i0] = T(a * cosine - bv * sine);
            dst[i1] = T(a * sine + bv * cosine);
        } else {
            uint i0 = 2u * p;
            uint i1 = 2u * p + 1u;
            dst[i0] = T(row_buf[i0]);
            dst[i1] = T(row_buf[i1]);
        }
    }
"#;

static QK_NORM_ROPE_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_qk_norm_rope_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = QK_NORM_ROPE_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_fused_qk_norm_rope",
            &["q", "k", "wq", "wk", "cos_t", "sin_t", "eps_buf"],
            &["out_q", "out_k"],
            FUSED_QK_NORM_ROPE_METAL_SOURCE,
            "",
            false, // preserve zero-copy strided QKV views!
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn normalize_qk_3d(x: &MlxArray, head_dim: i32, name: &str) -> Result<(MlxArray, i32, i32, i32), MlxError> {
    let shape = x.shape();
    match shape.as_slice() {
        [b, l, width] => {
            if width % head_dim != 0 {
                return Err(MlxError::ShapeMismatch(format!(
                    "fused_qk_norm_rope {name} width ({width}) not divisible by head_dim ({head_dim})"
                )));
            }
            Ok((x.clone(), *b, *l, width / head_dim))
        }
        [b, l, h, d] => {
            if *d != head_dim {
                return Err(MlxError::ShapeMismatch(format!(
                    "fused_qk_norm_rope {name} head_dim ({d}) != weight dim ({head_dim})"
                )));
            }
            // Contiguous 4D -> zero-copy 3D reshape; non-contiguous 4D materializes first.
            let x_c = if x.is_row_contiguous().unwrap_or(false) {
                x.clone()
            } else {
                x.contiguous()?
            };
            Ok((x_c.reshape(&[*b, *l, h * d])?, *b, *l, *h))
        }
        _ => Err(MlxError::ShapeMismatch(format!(
            "fused_qk_norm_rope {name} expects 3D [B, L, H*D] or 4D [B, L, H, D], got {shape:?}"
        ))),
    }
}

/// Fused Q/K RMSNorm + RoPE + head-major `[B, H, L, D]` transpose in a single Metal kernel.
///
/// Supports:
/// - `q`: `[B, L, Hq * D]` (including zero-copy strided slices from packed QKV) or `[B, L, Hq, D]`
/// - `k`: `[B, L, Hk * D]` or `[B, L, Hk, D]` (supports both MHA `Hq == Hk` and GQA `Hq != Hk`)
/// - `q_w`, `k_w`: `[D]` RMSNorm weights
/// - `cos`, `sin`: `[L, rot_half]` or `[B, L, rot_half]` (where `2 * rot_half <= D`)
/// - `traditional`: `true` for adjacent complex pairs `(2p, 2p+1)` (Qwen-Image-2.1 DiT),
///   `false` for split-half pairs `(p, p + rot_half)` (Qwen4 / Llama)
/// - `zero_centered`: `true` applies `1.0 + weight` scaling, `false` applies `weight` directly
///
/// Returns `(out_q: [B, Hq, L, D], out_k: [B, Hk, L, D])`.
#[allow(clippy::too_many_arguments)]
pub fn fused_qk_norm_rope_ex(
    q: &MlxArray,
    k: &MlxArray,
    q_w: &MlxArray,
    k_w: &MlxArray,
    cos: &MlxArray,
    sin: &MlxArray,
    eps: f32,
    traditional: bool,
    zero_centered: bool,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let wq_flat = q_w.flatten(0, -1)?;
    let wk_flat = k_w.flatten(0, -1)?;
    let head_dim = wq_flat.dim(0);
    if head_dim <= 0 || head_dim % 2 != 0 || wk_flat.dim(0) != head_dim {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_qk_norm_rope expects even positive head_dim matching q_w ({head_dim}) and k_w ({})",
            wk_flat.dim(0)
        )));
    }

    let (q3, b, l, hq) = normalize_qk_3d(q, head_dim, "q")?;
    let (k3, kb, kl, hk) = normalize_qk_3d(k, head_dim, "k")?;
    if kb != b || kl != l {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_qk_norm_rope batch/seq mismatch: q=[{b}, {l}, ..], k=[{kb}, {kl}, ..]"
        )));
    }

    // Normalize cos/sin to 3D [B_cos, L, rot_half]
    let (cos3, sin3, cos_batched, rot_half) = match cos.shape().as_slice() {
        [cl, rh] => {
            if *cl != l || sin.shape() != [*cl, *rh] {
                return Err(MlxError::ShapeMismatch(format!(
                    "fused_qk_norm_rope cos/sin shape mismatch: cos={:?}, sin={:?}, expected [{l}, rot_half]",
                    cos.shape(),
                    sin.shape()
                )));
            }
            (cos.expand_dims(0)?, sin.expand_dims(0)?, 0i32, *rh)
        }
        [cb, cl, rh] => {
            if (*cb != 1 && *cb != b) || *cl != l || sin.shape() != [*cb, *cl, *rh] {
                return Err(MlxError::ShapeMismatch(format!(
                    "fused_qk_norm_rope cos/sin shape mismatch: cos={:?}, sin={:?}, expected [1|{b}, {l}, rot_half]",
                    cos.shape(),
                    sin.shape()
                )));
            }
            (cos.clone(), sin.clone(), if *cb == 1 { 0 } else { 1 }, *rh)
        }
        other => {
            return Err(MlxError::ShapeMismatch(format!(
                "fused_qk_norm_rope cos expects 2D [L, rot_half] or 3D [B, L, rot_half], got {other:?}"
            )));
        }
    };
    if rot_half <= 0 || rot_half * 2 > head_dim {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_qk_norm_rope rot_half ({rot_half}) out of range for head_dim ({head_dim})"
        )));
    }

    let dtype = q3.dtype();
    if b == 0 || l == 0 {
        let oq = MlxArray::zeros(&[b, hq, l, head_dim], dtype)?;
        let ok = MlxArray::zeros(&[b, hk, l, head_dim], dtype)?;
        return Ok((oq, ok));
    }

    let k3_same = if k3.dtype() == dtype {
        k3
    } else {
        k3.astype(dtype)?
    };
    let wq_same = if wq_flat.dtype() == dtype {
        wq_flat
    } else {
        wq_flat.astype(dtype)?
    };
    let wk_same = if wk_flat.dtype() == dtype {
        wk_flat
    } else {
        wk_flat.astype(dtype)?
    };

    if metal_is_available()
        && head_dim <= 512
        && matches!(dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
    {
        let kernel = get_qk_norm_rope_kernel()?;
        let eps_buf = MlxArray::from_slice_f32(&[eps], &[1])?;
        let total_rows = (b as usize) * (l as usize) * ((hq + hk) as usize);
        let nsg = 4usize;
        let num_tgs = total_rows.div_ceil(nsg);
        let grid_x = (num_tgs * nsg * 32) as i32;
        let out_q_shape = [b, hq, l, head_dim];
        let out_k_shape = [b, hk, l, head_dim];
        let outs = kernel.apply(
            &[&q3, &k3_same, &wq_same, &wk_same, &cos3, &sin3, &eps_buf],
            &[&out_q_shape, &out_k_shape],
            &[dtype, dtype],
            (grid_x, 1, 1),
            ((nsg * 32) as i32, 1, 1),
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("B", TemplateArg::Int(b)),
                ("L", TemplateArg::Int(l)),
                ("HQ", TemplateArg::Int(hq)),
                ("HK", TemplateArg::Int(hk)),
                ("D", TemplateArg::Int(head_dim)),
                ("ROT_HALF", TemplateArg::Int(rot_half)),
                ("COS_BATCHED", TemplateArg::Int(cos_batched)),
                ("TRADITIONAL", TemplateArg::Bool(traditional)),
                ("ZERO_CENTERED", TemplateArg::Bool(zero_centered)),
            ],
            None,
            false,
        )?;
        let mut iter = outs.into_iter();
        return Ok((iter.next().unwrap(), iter.next().unwrap()));
    }

    // Composed-ops fallback for non-Metal or D > 512
    let apply_fallback = |x3: &MlxArray, w: &MlxArray, h: i32| -> Result<MlxArray, MlxError> {
        let x4 = x3.reshape(&[b, l, h, head_dim])?;
        let eff_w = if zero_centered {
            w.astype(Dtype::Float32)?
                .add(&MlxArray::from_f32(1.0))?
                .astype(dtype)?
        } else {
            w.clone()
        };
        let xn = fast::rms_norm(&x4, Some(&eff_w), eps)?.astype(Dtype::Float32)?;
        let rot_dim = rot_half * 2;
        let c4 = cos3.astype(Dtype::Float32)?.expand_dims(2)?; // [1|B, L, 1, rot_half]
        let s4 = sin3.astype(Dtype::Float32)?.expand_dims(2)?;
        let rotated = if rot_dim == head_dim {
            apply_rope_ops(&xn, &c4, &s4, traditional)?
        } else {
            let parts = ops::split_sections(&xn, &[rot_dim], -1)?;
            let r = apply_rope_ops(&parts[0], &c4, &s4, traditional)?;
            ops::concatenate(&[&r, &parts[1]], -1)?
        };
        rotated.transpose_axes(&[0, 2, 1, 3])?.astype(dtype)
    };
    Ok((
        apply_fallback(&q3, &wq_same, hq)?,
        apply_fallback(&k3_same, &wk_same, hk)?,
    ))
}

fn apply_rope_ops(
    x: &MlxArray,
    cos4: &MlxArray,
    sin4: &MlxArray,
    traditional: bool,
) -> Result<MlxArray, MlxError> {
    let shape = x.shape();
    let (b, l, h, d) = (shape[0], shape[1], shape[2], shape[3]);
    let half = d / 2;
    if traditional {
        let p = x.reshape(&[b, l, h, half, 2])?;
        let r = p.slice_axis(4, 0, 1)?.squeeze_axis(4)?;
        let i = p.slice_axis(4, 1, 2)?.squeeze_axis(4)?;
        let out_r = r.mul(cos4)?.sub(&i.mul(sin4)?)?;
        let out_i = r.mul(sin4)?.add(&i.mul(cos4)?)?;
        ops::stack(&[&out_r, &out_i], -1)?.reshape(&[b, l, h, d])
    } else {
        let x1 = x.slice_axis(3, 0, half)?;
        let x2 = x.slice_axis(3, half, d)?;
        let out1 = x1.mul(cos4)?.sub(&x2.mul(sin4)?)?;
        let out2 = x1.mul(sin4)?.add(&x2.mul(cos4)?)?;
        ops::concatenate(&[&out1, &out2], -1)
    }
}

/// Fused Q/K RMSNorm + RoPE + `[B, H, L, D]` transpose (traditional adjacent-pair
/// complex RoPE, matching Qwen-Image-2.1 DiT `fused_qk_norm_rope`).
///
/// For split-half LLM RoPE (e.g. Qwen4) or zero-centered weights, see
/// [`fused_qk_norm_rope_ex`].
pub fn fused_qk_norm_rope(
    q: &MlxArray,
    k: &MlxArray,
    q_w: &MlxArray,
    k_w: &MlxArray,
    cos: &MlxArray,
    sin: &MlxArray,
    eps: f32,
) -> Result<(MlxArray, MlxArray), MlxError> {
    fused_qk_norm_rope_ex(q, k, q_w, k_w, cos, sin, eps, true, false)
}
