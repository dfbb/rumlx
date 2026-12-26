//! GPU-resident sampling kernels and penalty operators (P0-14), aligned with
//! `3rd/omlx/omlx/utils/sampling.py`.
//!
//! Eliminates copying 248k-vocab FP32 logits to CPU by executing:
//! 1. Stage 1 (`rumlx_topk_block_max_lse`): 128-wide block max + online LSE (`V <= 262144`)
//! 2. Stage 2 (`rumlx_topk_merge_sorted`): exact descending top-K `(ids, logprobs)` (`K <= 64`)
//! 3. Stage 3 (`rumlx_fused_topk_sample`): single-simdgroup fused `top_p` + `min_p` +
//!    `temperature` + prefix-sum CDF categorical draw (`K <= 64`)
//! 4. Pure-GPU fallback for arbitrary `K > 64` or `V > 262144`, plus GPU-side
//!    `repetition_penalty`, `presence_penalty`, and `frequency_penalty`.

use std::sync::OnceLock;

use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::fast::{MetalKernel, TemplateArg};
use crate::metallib::metal_is_available;
use crate::ops;
use crate::primitives;
use crate::telemetry::{KernelId, record_dispatch};

/// Exact Top-K (`1 <= k <= min(64, V)`) over the last axis of BF16/FP16/F32 tensors
/// (`rumlx_mlx_base.metallib`), returning sorted descending `(indices [..., k] Int32, values [..., k] Float32)`.
pub fn topk_indices(x: &MlxArray, k: i32) -> Result<(MlxArray, MlxArray), MlxError> {
    let out = primitives::topk_indices_prim(x, k)?;
    record_dispatch(KernelId::TopkIndices);
    Ok(out)
}

const TOP_K_CHUNK: i32 = 128;
const TOPK_METAL_MIN_VOCAB: i32 = 256;
const TOPK_METAL_MAX_VOCAB: i32 = 262_144;
const TOPK_METAL_MAX_K: i32 = 64;

const TOPK_STAGE1_SOURCE: &str = r#"
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    uint blk = threadgroup_position_in_grid.x * 8u + sg;
    uint row = threadgroup_position_in_grid.y;
    uint n_blk = (uint(V) + 127u) >> 7;
    if (blk >= n_blk) return;

    uint base = row * uint(V) + blk * 128u;
    uint rem = uint(V) - blk * 128u;
    uint lim = rem < 128u ? rem : 128u;

    float v0 = (lane < lim) ? float(logits[base + lane]) : -INFINITY;
    float v1 = (lane + 32u < lim) ? float(logits[base + lane + 32u]) : -INFINITY;
    float v2 = (lane + 64u < lim) ? float(logits[base + lane + 64u]) : -INFINITY;
    float v3 = (lane + 96u < lim) ? float(logits[base + lane + 96u]) : -INFINITY;

    float bm = simd_max(max(max(v0, v1), max(v2, v3)));

    float bs = 0.0f;
    if (COMPUTE_LSE != 0) {
        float s = 0.0f;
        if (bm > -INFINITY) {
            if (v0 > -INFINITY) s += exp(v0 - bm);
            if (v1 > -INFINITY) s += exp(v1 - bm);
            if (v2 > -INFINITY) s += exp(v2 - bm);
            if (v3 > -INFINITY) s += exp(v3 - bm);
        }
        bs = simd_sum(s);
    }

    if (lane == 0u) {
        uint out_idx = row * n_blk + blk;
        bmax[out_idx] = bm;
        if (COMPUTE_LSE != 0) {
            blse[out_idx] = (bm > -INFINITY && bs > 0.0f) ? (bm + log(bs)) : -INFINITY;
        }
    }
"#;

const TOPK_STAGE2_SOURCE: &str = r#"
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    uint row = threadgroup_position_in_grid.y;
    uint n_blk = (uint(V) + 127u) >> 7;
    uint row_blk_base = row * n_blk;

    threadgroup float tg_val[2][8];
    threadgroup int tg_idx[2][8];
    threadgroup float tg_sum[8];
    threadgroup int sel_blks[64];

    float log_z = 0.0f;
    int n_sel = min(K, int(n_blk));

    {
        float bm_reg[8];
        int bi_reg[8];
        float local_lse_max = -INFINITY;
        float local_lse_sum = 0.0f;
        float best_bm = -INFINITY;
        int best_bi = -1;
        int best_slot = -1;

        for (int i = 0; i < 8; ++i) {
            uint b = tid + uint(i) * 256u;
            if (b < n_blk) {
                float m = bmax[row_blk_base + b];
                bm_reg[i] = m;
                bi_reg[i] = int(b);
                if (best_bi < 0 || m > best_bm || (m == best_bm && int(b) < best_bi)) {
                    best_bm = m;
                    best_bi = int(b);
                    best_slot = i;
                }
                if (NORMALIZE != 0) {
                    float l = blse[row_blk_base + b];
                    if (l > -INFINITY) {
                        if (local_lse_max == -INFINITY) {
                            local_lse_max = l;
                            local_lse_sum = 1.0f;
                        } else if (l > local_lse_max) {
                            local_lse_sum = local_lse_sum * exp(local_lse_max - l) + 1.0f;
                            local_lse_max = l;
                        } else {
                            local_lse_sum += exp(l - local_lse_max);
                        }
                    }
                }
            } else {
                bm_reg[i] = -INFINITY;
                bi_reg[i] = -1;
            }
        }

        if (NORMALIZE != 0) {
            float sg_m = simd_max(local_lse_max);
            float adj = (local_lse_max > -INFINITY && sg_m > -INFINITY)
                            ? local_lse_sum * exp(local_lse_max - sg_m)
                            : 0.0f;
            float sg_s = simd_sum(adj);
            if (lane == 0u) {
                tg_val[0][sg] = sg_m;
                tg_sum[sg] = sg_s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gm = tg_val[0][0];
            for (int w = 1; w < 8; ++w) gm = max(gm, tg_val[0][w]);
            float gs = 0.0f;
            if (gm > -INFINITY) {
                for (int w = 0; w < 8; ++w) {
                    if (tg_val[0][w] > -INFINITY) gs += tg_sum[w] * exp(tg_val[0][w] - gm);
                }
            }
            log_z = (gm > -INFINITY && gs > 0.0f) ? (gm + log(gs)) : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int r = 0; r < n_sel; ++r) {
            int buf = r & 1;
            float sm = simd_max(best_bm);
            int cand_i = (best_bi >= 0 && best_bm == sm) ? best_bi : 0x7fffffff;
            int si = simd_min(cand_i);
            if (lane == 0u) {
                tg_val[buf][sg] = sm;
                tg_idx[buf][sg] = si;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gm = tg_val[buf][0];
            int gi = tg_idx[buf][0];
            for (int w = 1; w < 8; ++w) {
                if (tg_idx[buf][w] < 0x7fffffff &&
                    (gi == 0x7fffffff || tg_val[buf][w] > gm ||
                     (tg_val[buf][w] == gm && tg_idx[buf][w] < gi))) {
                    gm = tg_val[buf][w];
                    gi = tg_idx[buf][w];
                }
            }
            if (tid == 0u) sel_blks[r] = gi;
            if (best_bi == gi && best_slot >= 0) {
                bm_reg[best_slot] = -INFINITY;
                bi_reg[best_slot] = -1;
                best_bm = -INFINITY;
                best_bi = -1;
                best_slot = -1;
                for (int i = 0; i < 8; ++i) {
                    if (bi_reg[i] >= 0 &&
                        (best_bi < 0 || bm_reg[i] > best_bm ||
                         (bm_reg[i] == best_bm && bi_reg[i] < best_bi))) {
                        best_bm = bm_reg[i];
                        best_bi = bi_reg[i];
                        best_slot = i;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    {
        constexpr int MAX_IT = (K + 1) >> 1;
        float ev_reg[MAX_IT];
        int ei_reg[MAX_IT];
        float best_ev = -INFINITY;
        int best_ei = -1;
        int best_eslot = -1;
        uint half_id = tid >> 7;
        uint in_blk = tid & 127u;
        uint row_base = row * uint(V);

        for (int it = 0; it < MAX_IT; ++it) {
            int sel_pos = it * 2 + int(half_id);
            if (sel_pos < n_sel) {
                int blk = sel_blks[sel_pos];
                uint col = uint(blk) * 128u + in_blk;
                if (col < uint(V)) {
                    float val = float(logits[row_base + col]);
                    ev_reg[it] = val;
                    ei_reg[it] = int(col);
                    if (best_ei < 0 || val > best_ev ||
                        (val == best_ev && int(col) < best_ei)) {
                        best_ev = val;
                        best_ei = int(col);
                        best_eslot = it;
                    }
                } else {
                    ev_reg[it] = -INFINITY;
                    ei_reg[it] = -1;
                }
            } else {
                ev_reg[it] = -INFINITY;
                ei_reg[it] = -1;
            }
        }

        for (int r = 0; r < K; ++r) {
            int buf = r & 1;
            float sm = simd_max(best_ev);
            int cand_i = (best_ei >= 0 && best_ev == sm) ? best_ei : 0x7fffffff;
            int si = simd_min(cand_i);
            if (lane == 0u) {
                tg_val[buf][sg] = sm;
                tg_idx[buf][sg] = si;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gm = tg_val[buf][0];
            int gi = tg_idx[buf][0];
            for (int w = 1; w < 8; ++w) {
                if (tg_idx[buf][w] < 0x7fffffff &&
                    (gi == 0x7fffffff || tg_val[buf][w] > gm ||
                     (tg_val[buf][w] == gm && tg_idx[buf][w] < gi))) {
                    gm = tg_val[buf][w];
                    gi = tg_idx[buf][w];
                }
            }
            if (tid == 0u) {
                out_ids[row * uint(K) + uint(r)] = gi;
                out_vals[row * uint(K) + uint(r)] = (gm > -INFINITY) ? (gm - log_z) : -INFINITY;
            }
            if (best_ei == gi && best_eslot >= 0) {
                ev_reg[best_eslot] = -INFINITY;
                ei_reg[best_eslot] = -1;
                best_ev = -INFINITY;
                best_ei = -1;
                best_eslot = -1;
                for (int it = 0; it < MAX_IT; ++it) {
                    if (ei_reg[it] >= 0 &&
                        (best_ei < 0 || ev_reg[it] > best_ev ||
                         (ev_reg[it] == best_ev && ei_reg[it] < best_ei))) {
                        best_ev = ev_reg[it];
                        best_ei = ei_reg[it];
                        best_eslot = it;
                    }
                }
            }
        }
    }
"#;

const FUSED_TOPK_SAMPLE_SOURCE: &str = r#"
    uint lane = thread_position_in_threadgroup.x;
    uint row = threadgroup_position_in_grid.y;
    float temp = params[0];
    float top_p = params[1];
    float min_p = params[2];
    threadgroup float sv[64];
    threadgroup int si[64];
    for (int i = int(lane); i < K; i += 32) {
        sv[i] = float(vals[row * uint(K) + uint(i)]);
        si[i] = int(idx[row * uint(K) + uint(i)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (K <= 32) {
        bool live = int(lane) < K;
        float lp = live ? sv[lane] : -INFINITY;
        int id = live ? si[lane] : 0;
        if (top_p > 0.0f && top_p < 1.0f) {
            float mass_above = 0.0f;
            for (int j = 0; j < K; ++j) {
                float o = simd_shuffle(lp, ushort(j));
                if (o > lp || (o == lp && j < int(lane)))
                    mass_above += exp(o);
            }
            if (!(mass_above < top_p))
                lp = -INFINITY;
        }
        if (min_p > 0.0f) {
            float floor_ = simd_max(lp) + log(min_p);
            if (lp < floor_)
                lp = -INFINITY;
        }
        float scaled = lp == -INFINITY ? -INFINITY : lp / temp;
        float sm = simd_max(scaled);
        float e = scaled == -INFINITY ? 0.0f : exp(scaled - sm);
        float total = simd_sum(e);
        float log_z = total > 0.0f ? (sm + log(total)) : sm;
        if (int(lane) < K)
            out_density[row * uint(K) + lane] = scaled == -INFINITY ? -INFINITY : (scaled - log_z);
        float cdf = total > 0.0f ? simd_prefix_inclusive_sum(e) / total : 0.0f;
        float u = uniforms[row];
        int first = simd_min((e > 0.0f && cdf > u) ? int(lane) : K);
        int last = simd_max(e > 0.0f ? int(lane) : -1);
        int pick = first < K ? first : (last >= 0 ? last : 0);
        int chosen = simd_shuffle(id, ushort(pick));
        if (lane == 0)
            out[row] = uint(chosen);
    } else {
        float lp0 = sv[lane];
        float lp1 = (int(lane) + 32 < K) ? sv[lane + 32] : -INFINITY;
        if (top_p > 0.0f && top_p < 1.0f) {
            float m0 = 0.0f, m1 = 0.0f;
            for (int j = 0; j < K; ++j) {
                float o = sv[j];
                float eo = exp(o);
                if (o > lp0 || (o == lp0 && j < int(lane)))
                    m0 += eo;
                if (int(lane) + 32 < K && (o > lp1 || (o == lp1 && j < int(lane) + 32)))
                    m1 += eo;
            }
            if (!(m0 < top_p))
                lp0 = -INFINITY;
            if (!(m1 < top_p))
                lp1 = -INFINITY;
        }
        if (min_p > 0.0f) {
            float mx = simd_max(max(lp0, lp1));
            float floor_ = mx + log(min_p);
            if (lp0 < floor_) lp0 = -INFINITY;
            if (lp1 < floor_) lp1 = -INFINITY;
        }
        float s0 = lp0 == -INFINITY ? -INFINITY : lp0 / temp;
        float s1 = lp1 == -INFINITY ? -INFINITY : lp1 / temp;
        float sm = simd_max(max(s0, s1));
        float e0 = s0 == -INFINITY ? 0.0f : exp(s0 - sm);
        float e1 = s1 == -INFINITY ? 0.0f : exp(s1 - sm);
        float sum0 = simd_sum(e0);
        float total = sum0 + simd_sum(e1);
        float log_z = total > 0.0f ? (sm + log(total)) : sm;
        out_density[row * uint(K) + lane] = s0 == -INFINITY ? -INFINITY : (s0 - log_z);
        if (int(lane) + 32 < K)
            out_density[row * uint(K) + lane + 32] = s1 == -INFINITY ? -INFINITY : (s1 - log_z);
        float u = uniforms[row] * total;
        if (u < sum0) {
            float cdf = simd_prefix_inclusive_sum(e0);
            int first = simd_min((e0 > 0.0f && cdf > u) ? int(lane) : 32);
            int last = simd_max(e0 > 0.0f ? int(lane) : -1);
            int pick = first < 32 ? first : (last >= 0 ? last : 0);
            if (lane == 0)
                out[row] = uint(si[pick]);
        } else {
            float cdf = sum0 + simd_prefix_inclusive_sum(e1);
            int first = simd_min((e1 > 0.0f && cdf > u) ? int(lane) : 32);
            int last = simd_max(e1 > 0.0f ? int(lane) : -1);
            int pick = first < 32 ? first : (last >= 0 ? last : 0);
            if (lane == 0)
                out[row] = uint(si[pick + 32]);
        }
    }
"#;

static TOPK_STAGE1_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();
static TOPK_STAGE2_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();
static FUSED_TOPK_SAMPLE_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_topk_stage1_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = TOPK_STAGE1_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_topk_block_max_lse",
            &["logits"],
            &["bmax", "blse"],
            TOPK_STAGE1_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_topk_stage2_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = TOPK_STAGE2_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_topk_merge_sorted",
            &["logits", "bmax", "blse"],
            &["out_ids", "out_vals"],
            TOPK_STAGE2_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_fused_topk_sample_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = FUSED_TOPK_SAMPLE_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_fused_topk_sample",
            &["vals", "idx", "params", "uniforms"],
            &["out", "out_density"],
            FUSED_TOPK_SAMPLE_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn can_use_metal_topk(values: &MlxArray, k: i32) -> bool {
    let shape = values.shape();
    if shape.is_empty() || values.size() == 0 {
        return false;
    }
    let vocab = *shape.last().unwrap();
    metal_is_available()
        && (1..=TOPK_METAL_MAX_K).contains(&k)
        && (TOPK_METAL_MIN_VOCAB..=TOPK_METAL_MAX_VOCAB).contains(&vocab)
        && matches!(
            values.dtype(),
            Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32
        )
}

/// Computes descending top-`k` `(indices: Int32 [..., k], vals: Float32 [..., k])`
/// entirely on GPU.
///
/// When `normalize == true`, `values` are raw logits and `vals` are exact FP32
/// log-probabilities computed via online block-LSE without materializing a
/// vocab-wide log-softmax buffer.
///
/// Uses the 2-stage Metal fast path when `256 <= V <= 262144` and `1 <= k <= 64`,
/// falling back cleanly to MLX GPU `argpartition` + `argsort` for arbitrary `k` or `V`.
pub fn fused_topk_logprobs(
    values: &MlxArray,
    k: i32,
    normalize: bool,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let shape = values.shape();
    if shape.is_empty() {
        return Err(MlxError::ShapeMismatch(
            "fused_topk_logprobs requires at least a 1D tensor".into(),
        ));
    }
    let vocab = *shape.last().unwrap();
    if k <= 0 || k > vocab {
        return Err(MlxError::InvalidArg(format!(
            "fused_topk_logprobs k ({k}) must be in 1..={vocab}"
        )));
    }
    let lead = &shape[..shape.len() - 1];
    let rows: i32 = lead.iter().copied().product::<i32>().max(1);

    let mut out_shape = lead.to_vec();
    out_shape.push(k);

    if can_use_metal_topk(values, k) {
        let flat = values.reshape(&[rows, vocab])?;
        let n_blk = (vocab + TOP_K_CHUNK - 1) / TOP_K_CHUNK;
        let n_tg_x = (n_blk + 7) / 8;
        let flag = if normalize { 1 } else { 0 };

        let k1 = get_topk_stage1_kernel()?;
        let s1_outs = k1.apply(
            &[&flat],
            &[&[rows, n_blk], &[rows, n_blk]],
            &[Dtype::Float32, Dtype::Float32],
            (n_tg_x * 256, rows, 1),
            (256, 1, 1),
            &[
                ("V", TemplateArg::Int(vocab)),
                ("COMPUTE_LSE", TemplateArg::Int(flag)),
            ],
            None,
            false,
        )?;
        let bmax = &s1_outs[0];
        let blse = &s1_outs[1];

        let k2 = get_topk_stage2_kernel()?;
        let s2_outs = k2.apply(
            &[&flat, bmax, blse],
            &[&[rows, k], &[rows, k]],
            &[Dtype::Int32, Dtype::Float32],
            (256, rows, 1),
            (256, 1, 1),
            &[
                ("V", TemplateArg::Int(vocab)),
                ("K", TemplateArg::Int(k)),
                ("NORMALIZE", TemplateArg::Int(flag)),
            ],
            None,
            false,
        )?;
        let mut iter = s2_outs.into_iter();
        let ids = iter.next().unwrap().reshape(&out_shape)?;
        let vals = iter.next().unwrap().reshape(&out_shape)?;
        return Ok((ids, vals));
    }

    // Pure-GPU fallback for arbitrary K or V
    let source = if normalize {
        let f = values.astype(Dtype::Float32)?;
        let lse = ops::logsumexp_axis(&f, -1, true)?;
        f.sub(&lse)?
    } else {
        values.astype(Dtype::Float32)?
    };
    let idx = if k < vocab {
        let neg = source.neg()?;
        let part = ops::argpartition_axis(&neg, k - 1, -1)?;
        let last_ax = (shape.len() - 1) as i32;
        part.slice_axis(last_ax, 0, k)?.astype(Dtype::Int32)?
    } else {
        let ar = MlxArray::arange(0.0, vocab as f64, 1.0, Dtype::Int32)?;
        let mut bshape = vec![1i32; shape.len()];
        bshape[shape.len() - 1] = vocab;
        ops::broadcast_to(&ar.reshape(&bshape)?, &shape)?
    };
    let vals = ops::take_along_axis(&source, &idx, -1)?;
    let order = ops::argsort_axis(&vals.neg()?, -1)?;
    let sorted_idx = ops::take_along_axis(&idx, &order, -1)?;
    let sorted_vals = ops::take_along_axis(&vals, &order, -1)?;
    Ok((sorted_idx, sorted_vals))
}

/// GPU-side repetition penalty (CTRL / HuggingFace formula):
/// positive logits for tokens in `history_ids` are divided by `penalty`,
/// negative logits are multiplied by `penalty`.
///
/// - `logits`: `[..., V]` (1D `[V]` or 2D `[B, V]`)
/// - `history_ids`: `[T]` (for 1D logits) or `[B, T]` (for 2D logits), `Int32`/`UInt32`
///   (negative entries are ignored).
pub fn apply_repetition_penalty(
    logits: &MlxArray,
    history_ids: &MlxArray,
    penalty: f32,
) -> Result<MlxArray, MlxError> {
    if (penalty - 1.0).abs() < 1e-6 || history_ids.size() == 0 {
        return Ok(logits.clone());
    }
    let orig_dtype = logits.dtype();
    let shape = logits.shape();
    let vocab = *shape.last().ok_or_else(|| {
        MlxError::ShapeMismatch("apply_repetition_penalty expects non-scalar logits".into())
    })?;
    let logits_f32 = if orig_dtype == Dtype::Float32 {
        logits.clone()
    } else {
        logits.astype(Dtype::Float32)?
    };

    // Broadcast/align history_ids to match logits rank, clamping invalid IDs to a dummy slot V.
    let mut ids_i32 = history_ids.astype(Dtype::Int32)?;
    if ids_i32.ndim() < shape.len() {
        let h_shape = ids_i32.shape();
        let mut expanded = vec![1i32; shape.len() - h_shape.len()];
        expanded.extend_from_slice(&h_shape);
        let mut target = shape[..shape.len() - 1].to_vec();
        target.push(*h_shape.last().unwrap_or(&0));
        ids_i32 = ops::broadcast_to(&ids_i32.reshape(&expanded)?, &target)?;
    }
    let valid_lo = ops::greater_equal(&ids_i32, &MlxArray::from_i32(0))?;
    let valid_hi = ops::less(&ids_i32, &MlxArray::from_i32(vocab))?;
    let valid = ops::logical_and(&valid_lo, &valid_hi)?;
    let safe_ids = ops::where_cond(&valid, &ids_i32, &MlxArray::from_i32(vocab))?;

    // Pad 1 dummy column at index `vocab` so invalid/padding token IDs write harmlessly.
    let mut pad_shape = shape.clone();
    *pad_shape.last_mut().unwrap() = 1;
    let pad_col = MlxArray::zeros(&pad_shape, Dtype::Float32)?;
    let last_ax = (shape.len() - 1) as i32;
    let padded = ops::concatenate(&[&logits_f32, &pad_col], last_ax)?;

    let selected = ops::take_along_axis(&padded, &safe_ids, last_ax)?;
    let zero = MlxArray::from_f32(0.0);
    let pen = MlxArray::from_f32(penalty);
    let inv_pen = MlxArray::from_f32(1.0 / penalty);
    let penalized = ops::where_cond(
        &ops::less(&selected, &zero)?,
        &selected.mul(&pen)?,
        &selected.mul(&inv_pen)?,
    )?;
    // Re-mask invalid slots back to original so duplicate dummy writes stay neutral.
    let updated = ops::put_along_axis(&padded, &safe_ids, &penalized, last_ax)?;
    let trimmed = updated.slice_axis(last_ax, 0, vocab)?;
    if orig_dtype == Dtype::Float32 {
        Ok(trimmed)
    } else {
        trimmed.astype(orig_dtype)
    }
}

/// GPU-side OpenAI `presence_penalty` and `frequency_penalty`:
/// `logits[t] -= presence_penalty * (count[t] > 0) + frequency_penalty * count[t]`.
///
/// Uses GPU `scatter_add_axis` for O(T) token histogramming with zero CPU copies.
pub fn apply_presence_frequency_penalty(
    logits: &MlxArray,
    history_ids: &MlxArray,
    presence_penalty: f32,
    frequency_penalty: f32,
) -> Result<MlxArray, MlxError> {
    if (presence_penalty.abs() < 1e-7 && frequency_penalty.abs() < 1e-7) || history_ids.size() == 0
    {
        return Ok(logits.clone());
    }
    let orig_dtype = logits.dtype();
    let shape = logits.shape();
    let vocab = *shape.last().ok_or_else(|| {
        MlxError::ShapeMismatch("apply_presence_frequency_penalty expects non-scalar logits".into())
    })?;
    let last_ax = (shape.len() - 1) as i32;

    let mut ids_i32 = history_ids.astype(Dtype::Int32)?;
    if ids_i32.ndim() < shape.len() {
        let h_shape = ids_i32.shape();
        let mut expanded = vec![1i32; shape.len() - h_shape.len()];
        expanded.extend_from_slice(&h_shape);
        let mut target = shape[..shape.len() - 1].to_vec();
        target.push(*h_shape.last().unwrap_or(&0));
        ids_i32 = ops::broadcast_to(&ids_i32.reshape(&expanded)?, &target)?;
    }
    let valid_lo = ops::greater_equal(&ids_i32, &MlxArray::from_i32(0))?;
    let valid_hi = ops::less(&ids_i32, &MlxArray::from_i32(vocab))?;
    let valid = ops::logical_and(&valid_lo, &valid_hi)?;
    let safe_ids = ops::where_cond(&valid, &ids_i32, &MlxArray::from_i32(vocab))?;
    let ones = ops::where_cond(
        &valid,
        &MlxArray::from_f32(1.0),
        &MlxArray::from_f32(0.0),
    )?;

    let mut count_shape = shape.clone();
    *count_shape.last_mut().unwrap() = vocab + 1;
    let zeros = MlxArray::zeros(&count_shape, Dtype::Float32)?;
    let counts_padded = ops::scatter_add_axis(&zeros, &safe_ids, &ones, last_ax)?;
    let counts = counts_padded.slice_axis(last_ax, 0, vocab)?;

    let mut penalty_term = MlxArray::zeros(&shape, Dtype::Float32)?;
    if frequency_penalty.abs() >= 1e-7 {
        penalty_term = penalty_term.add(&counts.mul(&MlxArray::from_f32(frequency_penalty))?)?;
    }
    if presence_penalty.abs() >= 1e-7 {
        let present = ops::greater(&counts, &MlxArray::from_f32(0.0))?.astype(Dtype::Float32)?;
        penalty_term = penalty_term.add(&present.mul(&MlxArray::from_f32(presence_penalty))?)?;
    }

    let logits_f32 = if orig_dtype == Dtype::Float32 {
        logits.clone()
    } else {
        logits.astype(Dtype::Float32)?
    };
    let out = logits_f32.sub(&penalty_term)?;
    if orig_dtype == Dtype::Float32 {
        Ok(out)
    } else {
        out.astype(orig_dtype)
    }
}

/// GPU-side nucleus (`top_p`) filter on normalized log-probabilities `[..., V]`.
pub fn apply_top_p(logprobs: &MlxArray, top_p: f32) -> Result<MlxArray, MlxError> {
    if !(0.0..1.0).contains(&top_p) {
        return Ok(logprobs.clone());
    }
    let lp_f32 = logprobs.astype(Dtype::Float32)?;
    let sorted_lp = ops::sort_axis(&lp_f32, -1)?;
    let sorted_probs = sorted_lp.exp()?;
    let mass_above = ops::cumsum(&sorted_probs, -1, true, false)?;
    let last_ax = (logprobs.ndim() - 1) as i32;
    let total_mass = mass_above
        .slice_axis(last_ax, 0, 1)?
        .add(&sorted_probs.slice_axis(last_ax, 0, 1)?)?;
    let cutoff = total_mass.mul(&MlxArray::from_f32(top_p))?;
    let num_dropped = ops::greater_equal(&mass_above, &cutoff)?
        .astype(Dtype::Int32)?
        .sum_axis(-1, true)?;
    let threshold = ops::take_along_axis(&sorted_lp, &num_dropped, -1)?;
    let neg_inf = MlxArray::from_f32(f32::NEG_INFINITY);
    let masked = ops::where_cond(&ops::less(&lp_f32, &threshold)?, &neg_inf, &lp_f32)?;
    if logprobs.dtype() == Dtype::Float32 {
        Ok(masked)
    } else {
        masked.astype(logprobs.dtype())
    }
}

/// GPU-side `min_p` filter on log-probabilities `[..., V]`.
pub fn apply_min_p(
    logprobs: &MlxArray,
    min_p: f32,
    min_tokens_to_keep: i32,
) -> Result<MlxArray, MlxError> {
    if min_p <= 0.0 || min_p > 1.0 {
        return Ok(logprobs.clone());
    }
    let lp_f32 = logprobs.astype(Dtype::Float32)?;
    let top_lp = ops::max_axis(&lp_f32, -1, true)?;
    let scaled_min_p = top_lp.add(&MlxArray::from_f32(min_p.ln()))?;
    let mut to_remove = ops::less(&lp_f32, &scaled_min_p)?;
    let vocab = *logprobs.shape().last().unwrap();
    if min_tokens_to_keep > 1 && min_tokens_to_keep < vocab {
        let last_ax = (logprobs.ndim() - 1) as i32;
        let part = ops::argpartition_axis(&lp_f32, vocab - min_tokens_to_keep, -1)?;
        let keep_idx = part.slice_axis(last_ax, vocab - min_tokens_to_keep, vocab)?;
        let falses = ops::broadcast_to(&MlxArray::from_bool(false), &keep_idx.shape())?;
        to_remove = ops::put_along_axis(&to_remove, &keep_idx, &falses, -1)?;
    }
    let neg_inf = MlxArray::from_f32(f32::NEG_INFINITY);
    let masked = ops::where_cond(&to_remove, &neg_inf, &lp_f32)?;
    if logprobs.dtype() == Dtype::Float32 {
        Ok(masked)
    } else {
        masked.astype(logprobs.dtype())
    }
}

/// GPU-side `top_k` filter on log-probabilities `[..., V]`.
pub fn apply_top_k(logprobs: &MlxArray, top_k: i32) -> Result<MlxArray, MlxError> {
    let vocab = *logprobs.shape().last().ok_or_else(|| {
        MlxError::ShapeMismatch("apply_top_k requires at least a 1D tensor".into())
    })?;
    if top_k <= 0 || top_k >= vocab {
        return Ok(logprobs.clone());
    }
    let (idx, vals) = fused_topk_logprobs(logprobs, top_k, false)?;
    let out = MlxArray::full(&logprobs.shape(), f32::NEG_INFINITY, logprobs.dtype())?;
    let vals_cast = if vals.dtype() == logprobs.dtype() {
        vals
    } else {
        vals.astype(logprobs.dtype())?
    };
    ops::put_along_axis(&out, &idx, &vals_cast, -1)
}

/// Configuration for [`gpu_sample`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSamplingConfig {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub min_tokens_to_keep: i32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

impl Default for GpuSamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            min_tokens_to_keep: 1,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        }
    }
}

/// Result of [`gpu_sample_with_density`]: sampled token IDs (`UInt32`), optional
/// top-K normalized sampling log-densities (fused fast path), and optional full-vocab
/// post-filter normalized sampling log-densities (fallback stochastic path).
#[derive(Debug, Clone)]
pub struct GpuSampleResult {
    pub tokens: MlxArray,
    pub topk_ids: Option<MlxArray>,
    pub topk_log_density: Option<MlxArray>,
    pub full_log_density: Option<MlxArray>,
}

/// Full GPU-resident sampling pipeline:
/// penalties -> 2-stage block-max+online-LSE top-K -> fused top-p/min-p/temperature
/// categorical sampling (with arbitrary-K GPU fallback).
///
/// - `logits`: `[..., V]` (e.g. `[V]` or `[B, V]`)
/// - `history_tokens`: optional `[T]` or `[B, T]` `Int32`/`UInt32` token history for penalties
/// - `rng_key`: optional MLX PRNG key for deterministic sampling
///
/// Returns `UInt32` token IDs of shape `logits.shape()[..ndim - 1]` (or scalar if 1D).
pub fn gpu_sample(
    logits: &MlxArray,
    history_tokens: Option<&MlxArray>,
    config: &GpuSamplingConfig,
    rng_key: Option<&MlxArray>,
) -> Result<MlxArray, MlxError> {
    gpu_sample_with_density(logits, history_tokens, config, rng_key).map(|r| r.tokens)
}

/// Same as [`gpu_sample`], additionally returning the top-K candidate IDs and
/// exact post-filter sampling log-densities when the fused Metal fast path engages.
pub fn gpu_sample_with_density(
    logits: &MlxArray,
    history_tokens: Option<&MlxArray>,
    config: &GpuSamplingConfig,
    rng_key: Option<&MlxArray>,
) -> Result<GpuSampleResult, MlxError> {
    let shape = logits.shape();
    if shape.is_empty() {
        return Err(MlxError::ShapeMismatch(
            "gpu_sample requires at least a 1D logits tensor".into(),
        ));
    }
    let vocab = *shape.last().unwrap();
    let lead = &shape[..shape.len() - 1];
    let rows: i32 = lead.iter().copied().product::<i32>().max(1);

    // 1. GPU-side penalties (zero CPU transfer)
    let mut cur = logits.clone();
    if let Some(hist) = history_tokens {
        if (config.repetition_penalty - 1.0).abs() >= 1e-6 {
            cur = apply_repetition_penalty(&cur, hist, config.repetition_penalty)?;
        }
        if config.presence_penalty.abs() >= 1e-7 || config.frequency_penalty.abs() >= 1e-7 {
            cur = apply_presence_frequency_penalty(
                &cur,
                hist,
                config.presence_penalty,
                config.frequency_penalty,
            )?;
        }
    }

    // 2. Greedy fast path (temperature <= 0)
    if config.temperature <= 0.0 {
        let tok = ops::argmax_axis(&cur, -1, false)?.astype(Dtype::UInt32)?;
        return Ok(GpuSampleResult {
            tokens: tok,
            topk_ids: None,
            topk_log_density: None,
            full_log_density: None,
        });
    }

    // 3. Fused 3-kernel Metal fast path for `1 <= top_k <= 64`, `min_tokens_to_keep == 1`
    let use_fused = config.top_k > 0
        && config.top_k <= TOPK_METAL_MAX_K
        && config.top_k < vocab
        && config.min_tokens_to_keep <= 1
        && metal_is_available();

    if use_fused {
        let k = config.top_k;
        let (ids, logprobs_k) = fused_topk_logprobs(&cur, k, true)?;
        let params = MlxArray::from_slice_f32(
            &[
                config.temperature,
                if config.top_p > 0.0 && config.top_p < 1.0 {
                    config.top_p
                } else {
                    0.0
                },
                config.min_p.max(0.0),
            ],
            &[3],
        )?;
        let low = MlxArray::from_f32(0.0);
        let high = MlxArray::from_f32(1.0);
        let uniforms = ops::random_uniform(&low, &high, &[rows], Dtype::Float32, rng_key)?;
        let sample_kernel = get_fused_topk_sample_kernel()?;
        let outs = sample_kernel.apply(
            &[
                &logprobs_k.reshape(&[rows, k])?,
                &ids.reshape(&[rows, k])?,
                &params,
                &uniforms,
            ],
            &[&[rows], &[rows, k]],
            &[Dtype::UInt32, Dtype::Float32],
            (32, rows, 1),
            (32, 1, 1),
            &[("K", TemplateArg::Int(k))],
            None,
            false,
        )?;
        let mut iter = outs.into_iter();
        let raw_tok = iter.next().unwrap();
        let raw_density = iter.next().unwrap();
        let tokens = if lead.is_empty() {
            raw_tok.reshape(&[])?
        } else {
            raw_tok.reshape(lead)?
        };
        let mut density_shape = lead.to_vec();
        density_shape.push(k);
        return Ok(GpuSampleResult {
            tokens,
            topk_ids: Some(ids),
            topk_log_density: Some(raw_density.reshape(&density_shape)?),
            full_log_density: None,
        });
    }

    // 4. General pure-GPU fallback (arbitrary K > 64, top_k == 0, V > 262144, etc.)
    let f32_logits = cur.astype(Dtype::Float32)?;
    let lse = ops::logsumexp_axis(&f32_logits, -1, true)?;
    let mut logprobs = f32_logits.sub(&lse)?;

    if config.top_p > 0.0 && config.top_p < 1.0 {
        logprobs = apply_top_p(&logprobs, config.top_p)?;
    }
    if config.min_p > 0.0 {
        logprobs = apply_min_p(&logprobs, config.min_p, config.min_tokens_to_keep.max(1))?;
    }
    if config.top_k > 0 && config.top_k < vocab {
        logprobs = apply_top_k(&logprobs, config.top_k)?;
    }
    let scaled = logprobs.mul(&MlxArray::from_f32(1.0 / config.temperature))?;
    let norm_lse = ops::logsumexp_axis(&scaled, -1, true)?;
    let full_log_density = scaled.sub(&norm_lse)?;
    let sampled = ops::random_categorical(&scaled, -1, rng_key)?.astype(Dtype::UInt32)?;
    Ok(GpuSampleResult {
        tokens: sampled,
        topk_ids: None,
        topk_log_density: None,
        full_log_density: Some(full_log_density),
    })
}

const FUSED_TOPK_SAMPLE_INCLUSIVE_SOURCE: &str = r#"
    uint lane = thread_position_in_threadgroup.x;
    uint row = threadgroup_position_in_grid.y;
    float top_p = params[0];
    threadgroup float sv[64];
    threadgroup int si[64];
    for (int i = int(lane); i < K; i += 32) {
        sv[i] = float(vals[row * uint(K) + uint(i)]);
        si[i] = int(idx[row * uint(K) + uint(i)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (K <= 32) {
        bool live = int(lane) < K;
        float lp = live ? sv[lane] : -INFINITY;
        int id = live ? si[lane] : 0;
        if (top_p > 0.0f && top_p < 1.0f) {
            float p = (live && lp > -INFINITY) ? exp(lp) : 0.0f;
            float passed = simd_prefix_inclusive_sum(p);
            if (lane > 0u && passed > top_p) {
                lp = -INFINITY;
            }
        }
        float sm = simd_max(lp);
        float e = (lp > -INFINITY) ? exp(lp - sm) : 0.0f;
        float total = simd_sum(e);
        float cdf = total > 0.0f ? (simd_prefix_inclusive_sum(e) / total) : 0.0f;
        float u = uniforms[row];
        int first = simd_min((e > 0.0f && cdf > u) ? int(lane) : K);
        int last = simd_max(e > 0.0f ? int(lane) : -1);
        int pick = first < K ? first : (last >= 0 ? last : 0);
        int chosen = simd_shuffle(id, ushort(pick));
        if (lane == 0u) {
            out[row] = chosen;
        }
    } else {
        float lp0 = sv[lane];
        float lp1 = (int(lane) + 32 < K) ? sv[lane + 32] : -INFINITY;
        if (top_p > 0.0f && top_p < 1.0f) {
            float p0 = (lp0 > -INFINITY) ? exp(lp0) : 0.0f;
            float p1 = (lp1 > -INFINITY) ? exp(lp1) : 0.0f;
            float pass0 = simd_prefix_inclusive_sum(p0);
            float sum_p0 = simd_sum(p0);
            float pass1 = sum_p0 + simd_prefix_inclusive_sum(p1);
            if (lane > 0u && pass0 > top_p) lp0 = -INFINITY;
            if (pass1 > top_p) lp1 = -INFINITY;
        }
        float sm = simd_max(max(lp0, lp1));
        float e0 = (lp0 > -INFINITY) ? exp(lp0 - sm) : 0.0f;
        float e1 = (lp1 > -INFINITY) ? exp(lp1 - sm) : 0.0f;
        float sum0 = simd_sum(e0);
        float total = sum0 + simd_sum(e1);
        float u = uniforms[row] * total;
        if (u < sum0) {
            float cdf = simd_prefix_inclusive_sum(e0);
            int first = simd_min((e0 > 0.0f && cdf > u) ? int(lane) : 32);
            int last = simd_max(e0 > 0.0f ? int(lane) : -1);
            int pick = first < 32 ? first : (last >= 0 ? last : 0);
            if (lane == 0u) {
                out[row] = si[pick];
            }
        } else {
            float cdf = sum0 + simd_prefix_inclusive_sum(e1);
            int first = simd_min((e1 > 0.0f && cdf > u) ? int(lane) : 32);
            int last = simd_max(e1 > 0.0f ? int(lane) : -1);
            int pick = first < 32 ? first : (last >= 0 ? last : 0);
            if (lane == 0u) {
                out[row] = si[pick + 32];
            }
        }
    }
"#;

static FUSED_TOPK_SAMPLE_INCLUSIVE_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_fused_topk_sample_inclusive_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = FUSED_TOPK_SAMPLE_INCLUSIVE_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_fused_topk_sample_inclusive",
            &["vals", "idx", "params", "uniforms"],
            &["out"],
            FUSED_TOPK_SAMPLE_INCLUSIVE_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Samples one `Int32` token ID per row from `logits: [..., V]` using descending
/// top-k followed by **inclusive** prefix-sum top-p nucleus masking (rank 0 is
/// always kept; any rank > 0 whose inclusive cumulative probability exceeds
/// `top_p` is dropped).
///
/// Engages the fused Metal fast path (`fused_topk_logprobs` + single-simdgroup
/// inclusive draw) for `1 <= top_k <= 64`, `top_k < V`, and `256 <= V <= 262_144`,
/// with a pure-GPU fallback outside that envelope.
pub fn gpu_sample_top_k_inclusive_top_p(
    logits: &MlxArray,
    top_k: usize,
    top_p: f32,
    temperature: f32,
    key: Option<&MlxArray>,
) -> Result<MlxArray, MlxError> {
    let shape = logits.shape();
    if shape.is_empty() {
        return Err(MlxError::ShapeMismatch(
            "gpu_sample_top_k_inclusive_top_p requires at least a 1D logits tensor".into(),
        ));
    }
    let vocab = *shape.last().unwrap();
    if vocab <= 0 {
        return Err(MlxError::ShapeMismatch(format!(
            "gpu_sample_top_k_inclusive_top_p invalid vocab size {vocab}"
        )));
    }
    let lead = &shape[..shape.len() - 1];
    let rows: i32 = lead.iter().copied().product::<i32>().max(1);

    if temperature <= 0.0 {
        return ops::argmax_axis(logits, -1, false)?.astype(Dtype::Int32);
    }

    let k = if top_k == 0 {
        vocab
    } else {
        (top_k as i32).min(vocab).max(1)
    };

    let logits_f32 = if logits.dtype() == Dtype::Float32 {
        logits.clone()
    } else {
        logits.astype(Dtype::Float32)?
    };
    let logits_2d = logits_f32.reshape(&[rows, vocab])?;
    let scaled = if (temperature - 1.0).abs() < 1e-6 {
        logits_2d
    } else {
        logits_2d.mul(&MlxArray::from_f32(1.0 / temperature))?
    };
    let row_max = ops::max_axis(&scaled, -1, true)?;
    let shifted = scaled.sub(&row_max)?;

    let use_metal_topk = metal_is_available()
        && (1..=TOPK_METAL_MAX_K).contains(&k)
        && k < vocab
        && (TOPK_METAL_MIN_VOCAB..=TOPK_METAL_MAX_VOCAB).contains(&vocab);

    if use_metal_topk {
        let (sorted_ids, sorted_logprobs) = fused_topk_logprobs(&shifted, k, true)?;
        let params = MlxArray::from_slice_f32(
            &[if top_p > 0.0 && top_p < 1.0 {
                top_p
            } else {
                0.0
            }],
            &[1],
        )?;
        let low = MlxArray::from_f32(0.0);
        let high = MlxArray::from_f32(1.0);
        let uniforms = ops::random_uniform(&low, &high, &[rows], Dtype::Float32, key)?;
        let kernel = get_fused_topk_sample_inclusive_kernel()?;
        let mut outs = kernel.apply(
            &[&sorted_logprobs, &sorted_ids, &params, &uniforms],
            &[&[rows]],
            &[Dtype::Int32],
            (32, rows, 1),
            (32, 1, 1),
            &[("K", TemplateArg::Int(k))],
            None,
            false,
        )?;
        let raw = outs.pop().unwrap();
        return if lead.is_empty() {
            raw.reshape(&[])
        } else {
            raw.reshape(lead)
        };
    }

    let (ids, values) = if k < vocab {
        let part = ops::argpartition_axis(&shifted.neg()?, k - 1, -1)?;
        let top_ids = part.slice_axis(-1, 0, k)?;
        let top_vals = ops::take_along_axis(&shifted, &top_ids, -1)?;
        (top_ids, top_vals)
    } else {
        let arange = MlxArray::arange(0.0, vocab as f64, 1.0, Dtype::Int32)?.reshape(&[1, vocab])?;
        let all_ids = ops::broadcast_to(&arange, &[rows, vocab])?;
        (all_ids, shifted.clone())
    };

    let order = ops::argsort_axis(&values.neg()?, -1)?;
    let sorted_values = ops::take_along_axis(&values, &order, -1)?;
    let sorted_ids = ops::take_along_axis(&ids, &order, -1)?;

    let masked_logits = if top_p > 0.0 && top_p < 1.0 {
        let lse = ops::logsumexp_axis(&shifted, -1, true)?;
        let probs = sorted_values.sub(&lse)?.exp()?;
        let passed = ops::cumsum(&probs, -1, false, true)?;
        let ranks = MlxArray::arange(0.0, k as f64, 1.0, Dtype::Int32)?.reshape(&[1, k])?;
        let r_gt_0 = ops::greater(&ranks, &MlxArray::from_i32(0))?;
        let dropped = ops::logical_and(&ops::greater(&passed, &MlxArray::from_f32(top_p))?, &r_gt_0)?;
        ops::where_cond(&dropped, &MlxArray::from_f32(f32::NEG_INFINITY), &sorted_values)?
    } else {
        sorted_values
    };

    let choice = ops::random_categorical(&masked_logits, -1, key)?;
    let picked = ops::take_along_axis(&sorted_ids, &choice.expand_dims(-1)?, -1)?
        .squeeze_axis(-1)?
        .astype(Dtype::Int32)?;
    if lead.is_empty() {
        picked.reshape(&[])
    } else {
        picked.reshape(lead)
    }
}
