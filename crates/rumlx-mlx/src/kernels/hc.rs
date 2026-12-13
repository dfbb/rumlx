//! Qwen4 4-Stream Hyper-Connections (HC) fused Metal kernels (P0-3), aligned with
//! `3rd/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/hc_fused.py`.
//!
//! Provides:
//! - [`fused_hc_pre_mix`]: single-launch grouped per-stream RMSNorm + dynamic `alpha`
//!   weighted 4-stream reduction (`[B, L, HC * D] -> (mixed: [B, L, D], normed: [B, L, HC * D])`)
//! - [`fused_hc_grouped_norm_inject`]: single-launch deferred residual write + grouped per-stream
//!   RMSNorm (fusing cross-subblock `defer_write` to eliminate `[B, L, 4*H]` round-trips)
//! - [`fused_hc_post_combine`]: single-launch dynamic `beta` (optional `2 * sigmoid(raw / HC)`)
//!   4-stream residual injection (`[B, L, HC * D] + beta * block_out -> [B, L, HC * D]`)
//! - [`fused_hc_quantized_decode`]: full 2-launch Qwen4 quantized HC block (`down + inject` +
//!   `up + sigmoid + 4-stream mean mix`, supporting `bits ∈ {4,5,6,8}`, `GS ∈ {32,64}`).

use std::sync::OnceLock;

use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::fast::{MetalKernel, TemplateArg};
use crate::kernels::moe::{QMV_AFFINE_HEADER, qmv_fast_layout};
use crate::metallib::metal_is_available;
use crate::nn::linear::QuantizedLinear;
use crate::ops;
use crate::quant::QuantMode;

// ============================================================================
// 1. Deferred Residual Write + Grouped Per-Stream RMSNorm
// ============================================================================

const HC_GROUPED_NORM_SOURCE: &str = r#"
    const uint row = threadgroup_position_in_grid.z;
    const uint s = threadgroup_position_in_grid.y;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float part[8];

    const size_t K = size_t(HC) * size_t(H);
    const auto xp = x + size_t(row) * K + size_t(s) * size_t(H);
    const auto wp = w + size_t(s) * size_t(H);
    device T* op = xn + size_t(row) * K + size_t(s) * size_t(H);

    float ss = 0.0f;
    for (uint k = t; k < uint(H); k += 256u) {
        float v = float(xp[k]);
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = (lane < 8u) ? part[lane] : 0.0f;
    tot = simd_sum(tot);
    const float inv = metal::precise::rsqrt(tot / float(H) + eps_buf[0]);

    for (uint k = t; k < uint(H); k += 256u) {
        float wv = ZERO_CENTERED ? (1.0f + float(wp[k])) : float(wp[k]);
        op[k] = static_cast<T>(float(xp[k]) * inv * wv);
    }
"#;

const HC_GROUPED_NORM_WITH_INJECT_SOURCE: &str = r#"
    const uint row = threadgroup_position_in_grid.z;
    const uint s = threadgroup_position_in_grid.y;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float part[8];

    const size_t K = size_t(HC) * size_t(H);
    const auto xp = x + size_t(row) * K + size_t(s) * size_t(H);
    const auto bp = block_out + size_t(row) * size_t(H);
    const auto wp = w + size_t(s) * size_t(H);
    device T* hp = h_out + size_t(row) * K + size_t(s) * size_t(H);
    device T* op = xn + size_t(row) * K + size_t(s) * size_t(H);
    const float beta_s = float(beta[size_t(row) * size_t(HC) + size_t(s)]);

    float ss = 0.0f;
    for (uint k = t; k < uint(H); k += 256u) {
        float hv = float(xp[k]) + beta_s * float(bp[k]);
        hp[k] = static_cast<T>(hv);
        ss += hv * hv;
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = (lane < 8u) ? part[lane] : 0.0f;
    tot = simd_sum(tot);
    const float inv = metal::precise::rsqrt(tot / float(H) + eps_buf[0]);

    for (uint k = t; k < uint(H); k += 256u) {
        float wv = ZERO_CENTERED ? (1.0f + float(wp[k])) : float(wp[k]);
        op[k] = static_cast<T>(float(hp[k]) * inv * wv);
    }
"#;

static HC_GROUPED_NORM_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();
static HC_GROUPED_NORM_INJECT_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_hc_grouped_norm_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = HC_GROUPED_NORM_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_hc_grouped_norm",
            &["x", "w", "eps_buf"],
            &["xn"],
            HC_GROUPED_NORM_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_hc_grouped_norm_inject_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = HC_GROUPED_NORM_INJECT_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_hc_grouped_norm_inject",
            &["x", "block_out", "beta", "w", "eps_buf"],
            &["xn", "h_out"],
            HC_GROUPED_NORM_WITH_INJECT_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Fuses optional deferred residual injection (`hyper_input + pending_beta * pending_out`)
/// with grouped per-stream RMSNorm over `[B, L, hc_count * H]` in a single Metal launch.
///
/// Returns `(normed: [B, L, hc_count * H], updated_hyper: Option<[B, L, hc_count * H]>)`.
#[allow(clippy::too_many_arguments)]
pub fn fused_hc_grouped_norm_inject(
    hyper_input: &MlxArray,
    hc_norm_weight: &MlxArray,
    hc_count: i32,
    eps: f32,
    zero_centered: bool,
    pending_block_out: Option<&MlxArray>,
    pending_beta: Option<&MlxArray>,
) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
    let shape = hyper_input.shape();
    if shape.len() != 3 || hc_count <= 0 || shape[2] % hc_count != 0 {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_hc_grouped_norm_inject expects 3D [B, L, HC*H] with HC={hc_count}, got {shape:?}"
        )));
    }
    let (b, l, k) = (shape[0], shape[1], shape[2]);
    let h = k / hc_count;
    let rows = b * l;
    let dtype = hyper_input.dtype();
    let w_flat = hc_norm_weight.flatten(0, -1)?;
    if w_flat.dim(0) != k {
        return Err(MlxError::ShapeMismatch(format!(
            "hc_norm_weight len ({}) != HC*H ({k})",
            w_flat.dim(0)
        )));
    }

    if rows == 0 {
        return Ok((
            hyper_input.clone(),
            pending_block_out.map(|_| hyper_input.clone()),
        ));
    }

    if metal_is_available() && matches!(dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32) {
        let w_cast = if w_flat.dtype() == dtype {
            w_flat
        } else {
            w_flat.astype(dtype)?
        };
        let eps_buf = MlxArray::from_slice_f32(&[eps], &[1])?;
        if let (Some(blk), Some(beta)) = (pending_block_out, pending_beta) {
            let blk_c = if blk.dtype() == dtype {
                blk.clone()
            } else {
                blk.astype(dtype)?
            };
            let beta_c = if beta.dtype() == dtype {
                beta.clone()
            } else {
                beta.astype(dtype)?
            };
            let kernel = get_hc_grouped_norm_inject_kernel()?;
            let outs = kernel.apply(
                &[hyper_input, &blk_c, &beta_c, &w_cast, &eps_buf],
                &[&shape, &shape],
                &[dtype, dtype],
                (256, hc_count, rows),
                (256, 1, 1),
                &[
                    ("T", TemplateArg::Dtype(dtype)),
                    ("HC", TemplateArg::Int(hc_count)),
                    ("H", TemplateArg::Int(h)),
                    ("ZERO_CENTERED", TemplateArg::Bool(zero_centered)),
                ],
                None,
                false,
            )?;
            let mut iter = outs.into_iter();
            return Ok((iter.next().unwrap(), Some(iter.next().unwrap())));
        } else {
            let kernel = get_hc_grouped_norm_kernel()?;
            let mut outs = kernel.apply(
                &[hyper_input, &w_cast, &eps_buf],
                &[&shape],
                &[dtype],
                (256, hc_count, rows),
                (256, 1, 1),
                &[
                    ("T", TemplateArg::Dtype(dtype)),
                    ("HC", TemplateArg::Int(hc_count)),
                    ("H", TemplateArg::Int(h)),
                    ("ZERO_CENTERED", TemplateArg::Bool(zero_centered)),
                ],
                None,
                false,
            )?;
            return Ok((outs.pop().unwrap(), None));
        }
    }

    // Composed fallback
    let (h_cur, updated) = if let (Some(blk), Some(beta)) = (pending_block_out, pending_beta) {
        let upd = fused_hc_post_combine(hyper_input, blk, beta, false)?;
        (upd.clone(), Some(upd))
    } else {
        (hyper_input.clone(), None)
    };
    let grouped = h_cur.reshape(&[b, l, hc_count, h])?.astype(Dtype::Float32)?;
    let normed = crate::fast::rms_norm(&grouped, None, eps)?.reshape(&shape)?;
    let w_eff = if zero_centered {
        w_flat
            .astype(Dtype::Float32)?
            .add(&MlxArray::from_f32(1.0))?
    } else {
        w_flat.astype(Dtype::Float32)?
    };
    let out = normed.mul(&w_eff)?.astype(dtype)?;
    Ok((out, updated))
}

// ============================================================================
// 2. Fused HC Pre-Mix (`fused_hc_pre_mix`: 4-stream dynamic alpha mix)
// ============================================================================

const HC_PRE_MIX_SOURCE: &str = r#"
    const uint row = threadgroup_position_in_grid.y;
    const uint d = thread_position_in_grid.x;
    if (d >= uint(H)) return;

    const size_t base = size_t(row) * size_t(HC) * size_t(H);
    float acc = 0.0f;
    for (int s = 0; s < HC; ++s) {
        float xv = float(normed[base + size_t(s) * size_t(H) + d]);
        float av;
        if constexpr (PER_ELEM_ALPHA) {
            av = float(alpha[base + size_t(s) * size_t(H) + d]);
        } else {
            av = float(alpha[size_t(row) * size_t(HC) + size_t(s)]);
        }
        if constexpr (APPLY_SIGMOID) {
            float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(av)));
            av = (av < 0.0f) ? sy : (1.0f - sy);
        }
        acc += av * xv;
    }
    if constexpr (MEAN_REDUCE) {
        acc /= float(HC);
    }
    mixed[size_t(row) * size_t(H) + d] = static_cast<T>(acc);
"#;

static HC_PRE_MIX_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_hc_pre_mix_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = HC_PRE_MIX_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_hc_pre_mix",
            &["normed", "alpha"],
            &["mixed"],
            HC_PRE_MIX_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Fused 4-stream Hyper-Connections pre-mix kernel (`[B, L, HC * H] -> [B, L, H]`):
/// computes `mixed[b, l, d] = reduce_s(gate(alpha) * normed[b, l, s, d])`.
///
/// Supports both:
/// - Element-wise dynamic `alpha` of shape `[B, L, HC * H]` (Qwen4 `input_mix_weight_up` output)
/// - Per-stream scalar dynamic `alpha` of shape `[B, L, HC]`
///
/// When `apply_sigmoid == true`, fuses `sigmoid(alpha)` inside the kernel; when
/// `mean_reduce == true`, divides the sum by `hc_count` (matching Qwen4 `GatedResidual`).
pub fn fused_hc_pre_mix(
    normed: &MlxArray,
    alpha: &MlxArray,
    hc_count: i32,
    apply_sigmoid: bool,
    mean_reduce: bool,
) -> Result<MlxArray, MlxError> {
    let shape = normed.shape();
    if shape.len() != 3 || hc_count <= 0 || shape[2] % hc_count != 0 {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_hc_pre_mix expects 3D [B, L, HC*H] with HC={hc_count}, got {shape:?}"
        )));
    }
    let (b, l, k) = (shape[0], shape[1], shape[2]);
    let h = k / hc_count;
    let rows = b * l;
    let dtype = normed.dtype();

    let a_shape = alpha.shape();
    let per_elem = if a_shape == [b, l, k] {
        true
    } else if a_shape == [b, l, hc_count] {
        false
    } else {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_hc_pre_mix alpha shape {a_shape:?} must be [{b}, {l}, {k}] or [{b}, {l}, {hc_count}]"
        )));
    };

    if rows == 0 {
        return MlxArray::zeros(&[b, l, h], dtype);
    }

    if metal_is_available() && matches!(dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32) {
        let a_cast = if alpha.dtype() == dtype {
            alpha.clone()
        } else {
            alpha.astype(dtype)?
        };
        let kernel = get_hc_pre_mix_kernel()?;
        let tg = h.clamp(1, 256);
        let grid_x = ((h + tg - 1) / tg) * tg;
        let mut outs = kernel.apply(
            &[normed, &a_cast],
            &[&[b, l, h]],
            &[dtype],
            (grid_x, rows, 1),
            (tg, 1, 1),
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("HC", TemplateArg::Int(hc_count)),
                ("H", TemplateArg::Int(h)),
                ("PER_ELEM_ALPHA", TemplateArg::Bool(per_elem)),
                ("APPLY_SIGMOID", TemplateArg::Bool(apply_sigmoid)),
                ("MEAN_REDUCE", TemplateArg::Bool(mean_reduce)),
            ],
            None,
            false,
        )?;
        return Ok(outs.pop().unwrap());
    }

    // Fallback
    let a_f32 = alpha.astype(Dtype::Float32)?;
    let a_act = if apply_sigmoid {
        ops::sigmoid(&a_f32)?
    } else {
        a_f32
    };
    let a_4d = if per_elem {
        a_act.reshape(&[b, l, hc_count, h])?
    } else {
        a_act.reshape(&[b, l, hc_count, 1])?
    };
    let n_4d = normed.reshape(&[b, l, hc_count, h])?.astype(Dtype::Float32)?;
    let prod = n_4d.mul(&a_4d)?;
    let reduced = if mean_reduce {
        prod.mean_axis(-2, false)?
    } else {
        prod.sum_axis(-2, false)?
    };
    reduced.astype(dtype)
}

// ============================================================================
// 3. Fused HC Post-Combine (`fused_hc_post_combine`: 4-stream residual writeback)
// ============================================================================

const HC_POST_COMBINE_SOURCE: &str = r#"
    const uint row = threadgroup_position_in_grid.y;
    const uint d = thread_position_in_grid.x;
    if (d >= uint(H)) return;

    const size_t base = size_t(row) * size_t(HC) * size_t(H);
    const float blk = float(block_out[size_t(row) * size_t(H) + d]);
    for (int s = 0; s < HC; ++s) {
        float bv = float(beta[size_t(row) * size_t(HC) + size_t(s)]);
        if constexpr (APPLY_2SIGMOID) {
            float scaled = bv / float(HC);
            float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(scaled)));
            bv = 2.0f * ((scaled < 0.0f) ? sy : (1.0f - sy));
        }
        const size_t idx = base + size_t(s) * size_t(H) + d;
        out[idx] = static_cast<T>(float(hyper_in[idx]) + bv * blk);
    }
"#;

static HC_POST_COMBINE_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_hc_post_combine_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = HC_POST_COMBINE_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_hc_post_combine",
            &["hyper_in", "block_out", "beta"],
            &["out"],
            HC_POST_COMBINE_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Fused 4-stream Hyper-Connections post-combine / residual injection kernel:
/// `out[b, l, s, d] = hyper_input[b, l, s, d] + beta_eff[b, l, s] * block_output[b, l, d]`.
///
/// When `apply_2sigmoid == true`, computes `beta_eff = 2 * sigmoid(beta / hc_count)`
/// in-kernel (matching Qwen4 `block_inject_weight` mapping).
pub fn fused_hc_post_combine(
    hyper_input: &MlxArray,
    block_output: &MlxArray,
    beta: &MlxArray,
    apply_2sigmoid: bool,
) -> Result<MlxArray, MlxError> {
    let h_shape = hyper_input.shape();
    let b_shape = block_output.shape();
    let w_shape = beta.shape();
    if h_shape.len() != 3 || b_shape.len() != 3 || w_shape.len() != 3 {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_hc_post_combine expects 3D tensors: hyper={h_shape:?}, block={b_shape:?}, beta={w_shape:?}"
        )));
    }
    let (b, l, h) = (b_shape[0], b_shape[1], b_shape[2]);
    let hc = w_shape[2];
    if h_shape != [b, l, hc * h] || w_shape != [b, l, hc] {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_hc_post_combine shape mismatch: hyper={h_shape:?}, block={b_shape:?}, beta={w_shape:?}"
        )));
    }
    let dtype = hyper_input.dtype();
    let rows = b * l;
    if rows == 0 {
        return Ok(hyper_input.clone());
    }

    if metal_is_available() && matches!(dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32) {
        let blk_c = if block_output.dtype() == dtype {
            block_output.clone()
        } else {
            block_output.astype(dtype)?
        };
        let beta_c = if beta.dtype() == dtype {
            beta.clone()
        } else {
            beta.astype(dtype)?
        };
        let kernel = get_hc_post_combine_kernel()?;
        let tg = h.clamp(1, 256);
        let grid_x = ((h + tg - 1) / tg) * tg;
        let mut outs = kernel.apply(
            &[hyper_input, &blk_c, &beta_c],
            &[&h_shape],
            &[dtype],
            (grid_x, rows, 1),
            (tg, 1, 1),
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("HC", TemplateArg::Int(hc)),
                ("H", TemplateArg::Int(h)),
                ("APPLY_2SIGMOID", TemplateArg::Bool(apply_2sigmoid)),
            ],
            None,
            false,
        )?;
        return Ok(outs.pop().unwrap());
    }

    // Fallback
    let beta_eff = if apply_2sigmoid {
        let scaled = beta
            .astype(Dtype::Float32)?
            .mul(&MlxArray::from_f32(1.0 / (hc as f32)))?;
        ops::sigmoid(&scaled)?.mul(&MlxArray::from_f32(2.0))?.astype(dtype)?
    } else if beta.dtype() == dtype {
        beta.clone()
    } else {
        beta.astype(dtype)?
    };
    let out_4d = block_output.astype(dtype)?.expand_dims(2)?;
    let w_4d = beta_eff.expand_dims(3)?;
    let inj = out_4d.mul(&w_4d)?.reshape(&h_shape)?;
    hyper_input.add(&inj)
}

// ============================================================================
// 4. Full Fused Quantized Qwen4 HC Decode/Verify (`fused_hc_quantized_decode`)
// ============================================================================

const HC_QUANT_DOWN_INJECT_SOURCE: &str = r#"
    const uint tg = threadgroup_position_in_grid.y;
    const uint row = threadgroup_position_in_grid.z;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const auto x = xn + size_t(row) * K;
    const int rg = int(sg & 1);
    const int ks = int(sg >> 1);
    constexpr int SLICE = K / 4;

    if (int(tg) < R / 8) {
      threadgroup float part[4][8];
      const int out_row = int(tg) * 8 + rg * 4;
      constexpr int PF = qmv_pack_factor<BITS_D>();
      constexpr int BP = qmv_bytes_per_pack<BITS_D>();
      constexpr int PPT = (FAST_D && BITS_D > 2) ? 2 : 1;
      constexpr int VPT = PF * PPT;
      constexpr int BLOCK = VPT * 32;
      constexpr int GROUPS = K / GS_D;
      constexpr int ROW_BYTES = K * BP / PF;
      constexpr int SCALE_STEP = GS_D / VPT;

      auto wp = qmv_as_u8(down_w)
          + size_t(out_row) * ROW_BYTES + size_t(ks) * (SLICE * BP / PF) + int(lane) * PPT * BP;
      auto sp = down_s + size_t(out_row) * GROUPS + ks * (SLICE / GS_D) + int(lane) / SCALE_STEP;
      auto bp = down_b + size_t(out_row) * GROUPS + ks * (SLICE / GS_D) + int(lane) / SCALE_STEP;
      auto xp = x + ks * SLICE + int(lane) * VPT;

      float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float xv[VPT];
      constexpr int TAIL = SLICE % BLOCK;
      for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
        float sum = qmv_load_vector<T, BITS_D, VPT>(xp, xv);
        for (int r = 0; r < 4; ++r) {
          result[r] += qmv_qdot_n<BITS_D>(
              wp + size_t(r) * ROW_BYTES, xv, float(sp[size_t(r) * GROUPS]), float(bp[size_t(r) * GROUPS]), sum, VPT);
        }
        wp += BLOCK * BP / PF;
        sp += BLOCK / GS_D;
        bp += BLOCK / GS_D;
        xp += BLOCK;
      }
      if constexpr (TAIL > 0) {
        const int rem = clamp(int(TAIL - int(lane) * VPT), 0, VPT);
        if (rem > 0) {
          float sum = qmv_load_vector_safe<T, BITS_D, VPT>(xp, xv, rem);
          for (int r = 0; r < 4; ++r) {
            result[r] += qmv_qdot_n<BITS_D>(
                wp + size_t(r) * ROW_BYTES, xv, float(sp[size_t(r) * GROUPS]), float(bp[size_t(r) * GROUPS]), sum, rem);
          }
        }
      }
      for (int r = 0; r < 4; ++r) {
        float v = simd_sum(result[r]);
        if (lane == 0) part[ks][rg * 4 + r] = v;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg < 2 && lane < 4) {
        const int r = int(lane);
        float v = (part[0][sg * 4 + r] + part[1][sg * 4 + r] + part[2][sg * 4 + r] + part[3][sg * 4 + r]) / 4.0f;
        act[size_t(row) * R + int(tg) * 8 + int(sg) * 4 + r] = static_cast<T>(v * rumlx_sigmoid<float>(v));
      }
      return;
    }

    if (HAS_INJ == 0) return;
    {
      threadgroup float part[4][4];
      if (rg == 0) {
        constexpr int PF = qmv_pack_factor<BITS_I>();
        constexpr int BP = qmv_bytes_per_pack<BITS_I>();
        constexpr int VPT = PF;
        constexpr int BLOCK = VPT * 32;
        constexpr int GROUPS = K / GS_I;
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int SCALE_STEP = GS_I / VPT;

        auto wp = qmv_as_u8(inj_w)
            + size_t(ks) * (SLICE * BP / PF) + int(lane) * BP;
        auto sp = inj_s + ks * (SLICE / GS_I) + int(lane) / SCALE_STEP;
        auto bp = inj_b + ks * (SLICE / GS_I) + int(lane) / SCALE_STEP;
        auto xp = x + ks * SLICE + int(lane) * VPT;

        float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float xv[VPT];
        constexpr int TAIL = SLICE % BLOCK;
        for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
          float sum = qmv_load_vector<T, BITS_I, VPT>(xp, xv);
          for (int r = 0; r < 4; ++r) {
            result[r] += qmv_qdot_n<BITS_I>(
                wp + size_t(r) * ROW_BYTES, xv, float(sp[size_t(r) * GROUPS]), float(bp[size_t(r) * GROUPS]), sum, VPT);
          }
          wp += BLOCK * BP / PF;
          sp += BLOCK / GS_I;
          bp += BLOCK / GS_I;
          xp += BLOCK;
        }
        if constexpr (TAIL > 0) {
          const int rem = clamp(int(TAIL - int(lane) * VPT), 0, VPT);
          if (rem > 0) {
            float sum = qmv_load_vector_safe<T, BITS_I, VPT>(xp, xv, rem);
            for (int r = 0; r < 4; ++r) {
              result[r] += qmv_qdot_n<BITS_I>(
                  wp + size_t(r) * ROW_BYTES, xv, float(sp[size_t(r) * GROUPS]), float(bp[size_t(r) * GROUPS]), sum, rem);
            }
          }
        }
        for (int r = 0; r < 4; ++r) {
          float v = simd_sum(result[r]);
          if (lane == 0) part[ks][r] = v;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0 && lane < 4) {
        const int r = int(lane);
        float v = (part[0][r] + part[1][r] + part[2][r] + part[3][r]) / 4.0f;
        inj[size_t(row) * 4 + r] = static_cast<T>(2.0f * rumlx_sigmoid<float>(v));
      }
    }
"#;

const HC_QUANT_UP_MIX_SOURCE: &str = r#"
    const uint g = threadgroup_position_in_grid.y;
    const uint t = thread_index_in_threadgroup;
    const int h = int(g) * 64 + int(t >> 2);
    const int s = int(t & 3);
    if (h >= H) return;
    const int n = s * H + h;
    constexpr int PF = qmv_pack_factor<BITS_U>();
    constexpr int BP = qmv_bytes_per_pack<BITS_U>();
    constexpr int ROW_BYTES = R * BP / PF;
    constexpr int GROUPS_R = R / GS_U;
    constexpr int CH = 2 * PF;
    constexpr int CPG = GS_U / CH;

    const auto w = qmv_as_u8(up_w) + size_t(n) * ROW_BYTES;
    const auto sp = up_s + size_t(n) * GROUPS_R;
    const auto bp = up_b + size_t(n) * GROUPS_R;
    float xv[CH];
    const int row = int(threadgroup_position_in_grid.z);
    const auto a = act + size_t(row) * R;
    float acc = 0.0f;
    for (int gq = 0; gq < GROUPS_R; ++gq) {
      const float sc = float(sp[gq]);
      const float bi = float(bp[gq]);
      for (int c = 0; c < CPG; ++c) {
        const int e = gq * GS_U + c * CH;
        float sum = qmv_load_vector<T, BITS_U, CH>(a + e, xv);
        acc += qmv_qdot_n<BITS_U>(w + size_t(e) * BP / PF, xv, sc, bi, sum, CH);
      }
    }
    float gate = rumlx_sigmoid<float>(acc);
    float v = gate * float(xn[size_t(row) * (4 * H) + n]);
    v += simd_shuffle_down(v, 1);
    v += simd_shuffle_down(v, 2);
    if (s == 0) {
      mixed[size_t(row) * H + h] = static_cast<T>(v * 0.25f);
    }
"#;

static HC_QUANT_DOWN_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();
static HC_QUANT_UP_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_hc_quant_down_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = HC_QUANT_DOWN_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_hc_quant_down_inject",
            &["xn", "down_w", "down_s", "down_b", "inj_w", "inj_s", "inj_b"],
            &["act", "inj"],
            HC_QUANT_DOWN_INJECT_SOURCE,
            QMV_AFFINE_HEADER,
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_hc_quant_up_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = HC_QUANT_UP_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_hc_quant_up_mix",
            &["xn", "act", "up_w", "up_s", "up_b"],
            &["mixed"],
            HC_QUANT_UP_MIX_SOURCE,
            QMV_AFFINE_HEADER,
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Return tuple of [`fused_hc_quantized_decode`]:
/// `(mixed: [B, L, H], inject_weights: Option<[B, L, 4]>, updated_hyper: Option<[B, L, 4*H]>)`.
pub type HcQuantDecodeOutput = (MlxArray, Option<MlxArray>, Option<MlxArray>);

/// Fused quantized Qwen4 4-stream HC decode/verify block (`M = B * L <= 16`,
/// `bits ∈ {4, 5, 6, 8}`, `GS ∈ {32, 64}`, `Float16`/`BFloat16`):
/// fuses optional deferred residual write + grouped RMSNorm -> `down/inject` + SiLU/2*sigmoid ->
/// `up` + sigmoid + 4-stream mean reduction.
///
/// Returns `Ok(Some((mixed: [B, L, H], inject_weights: Option<[B, L, 4]>, updated_hyper: Option<[B, L, 4*H]>)))`,
/// or `Ok(None)` when inputs fall outside quantized fused geometry.
#[allow(clippy::too_many_arguments)]
pub fn fused_hc_quantized_decode(
    hyper_input: &MlxArray,
    hc_norm_weight: &MlxArray,
    down_proj: &QuantizedLinear,
    up_proj: &QuantizedLinear,
    inject_proj: Option<&QuantizedLinear>,
    eps: f32,
    zero_centered: bool,
    pending_block_out: Option<&MlxArray>,
    pending_beta: Option<&MlxArray>,
) -> Result<Option<HcQuantDecodeOutput>, MlxError> {
    if !metal_is_available() {
        return Ok(None);
    }
    let shape = hyper_input.shape();
    if shape.len() != 3 {
        return Ok(None);
    }
    let (b, l, k) = (shape[0], shape[1], shape[2]);
    let rows = b * l;
    let dtype = hyper_input.dtype();
    if rows <= 0 || rows > 16 || k % 4 != 0 || !matches!(dtype, Dtype::Float16 | Dtype::BFloat16) {
        return Ok(None);
    }
    let h = k / 4;
    let r = down_proj.out_features();

    let fmt_ok = |ql: &QuantizedLinear| -> bool {
        ql.mode == QuantMode::Affine
            && matches!(ql.bits, 4 | 5 | 6 | 8)
            && matches!(ql.group_size, 32 | 64)
            && ql.biases.is_some()
            && ql.bias.is_none()
            && ql.scales.dtype() == dtype
    };
    if !fmt_ok(down_proj)
        || !fmt_ok(up_proj)
        || down_proj.in_features() != k
        || up_proj.in_features() != r
        || up_proj.out_features() != k
        || r % 8 != 0
        || r % up_proj.group_size != 0
        || h % down_proj.group_size != 0
    {
        return Ok(None);
    }
    if let Some(inj) = inject_proj
        && (!fmt_ok(inj) || inj.in_features() != k || inj.out_features() != 4 || h % inj.group_size != 0)
    {
        return Ok(None);
    }

    // 1. Grouped norm (+ optional deferred write)
    let (xn, updated_hyper) = fused_hc_grouped_norm_inject(
        hyper_input,
        hc_norm_weight,
        4,
        eps,
        zero_centered,
        pending_block_out,
        pending_beta,
    )?;

    // 2. Down + optional inject projection
    let down_kernel = get_hc_quant_down_kernel()?;
    let (has_inj, inj_w, inj_s, inj_b, bits_i, gs_i) = match inject_proj {
        Some(inj) => (
            1i32,
            inj.weight.clone(),
            inj.scales.clone(),
            inj.biases.as_ref().unwrap().clone(),
            inj.bits,
            inj.group_size,
        ),
        None => (
            0i32,
            down_proj.weight.clone(),
            down_proj.scales.clone(),
            down_proj.biases.as_ref().unwrap().clone(),
            down_proj.bits,
            down_proj.group_size,
        ),
    };
    let fast_d = i32::from(qmv_fast_layout(h, down_proj.bits));
    let n_tgs_y = (r / 8) + has_inj;
    let d_outs = down_kernel.apply(
        &[
            &xn,
            &down_proj.weight,
            &down_proj.scales,
            down_proj.biases.as_ref().unwrap(),
            &inj_w,
            &inj_s,
            &inj_b,
        ],
        &[&[rows, r], &[rows, 4]],
        &[dtype, dtype],
        (256, n_tgs_y, rows),
        (256, 1, 1),
        &[
            ("T", TemplateArg::Dtype(dtype)),
            ("K", TemplateArg::Int(k)),
            ("R", TemplateArg::Int(r)),
            ("BITS_D", TemplateArg::Int(down_proj.bits)),
            ("GS_D", TemplateArg::Int(down_proj.group_size)),
            ("FAST_D", TemplateArg::Int(fast_d)),
            ("HAS_INJ", TemplateArg::Int(has_inj)),
            ("BITS_I", TemplateArg::Int(bits_i)),
            ("GS_I", TemplateArg::Int(gs_i)),
        ],
        None,
        false,
    )?;
    let act = &d_outs[0];
    let inj_out = if has_inj != 0 {
        Some(d_outs[1].reshape(&[b, l, 4])?)
    } else {
        None
    };

    // 3. Up + sigmoid + 4-stream mean mix
    let up_kernel = get_hc_quant_up_kernel()?;
    let up_groups = (h + 63) / 64;
    let mut u_outs = up_kernel.apply(
        &[
            &xn,
            act,
            &up_proj.weight,
            &up_proj.scales,
            up_proj.biases.as_ref().unwrap(),
        ],
        &[&[b, l, h]],
        &[dtype],
        (256, up_groups, rows),
        (256, 1, 1),
        &[
            ("T", TemplateArg::Dtype(dtype)),
            ("H", TemplateArg::Int(h)),
            ("R", TemplateArg::Int(r)),
            ("BITS_U", TemplateArg::Int(up_proj.bits)),
            ("GS_U", TemplateArg::Int(up_proj.group_size)),
        ],
        None,
        false,
    )?;
    let mixed = u_outs.pop().unwrap();
    Ok(Some((mixed, inj_out, updated_hyper)))
}
