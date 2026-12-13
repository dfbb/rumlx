//! Top-k / Top-p nucleus sampling and Repetition-Aware Sampling (RAS)
//! aligned with `3rd/mlx-audio/mlx_audio/tts/models/fish_drama3/drama3.py`.
//!
//! Accelerated with:
//! - [`rumlx_mlx::kernels::gpu_sample`] (3-kernel Metal fast path) for `keep_crossing = true`
//!   bounded top-k draws (`1 <= k <= 64`, `256 <= V <= 262144`, including every RAS retry draw).
//! - [`rumlx_mlx::kernels::fused_topk_logprobs`] + single-simdgroup inclusive top-p sample kernel
//!   for all 9 codebook head draws (`V = 4096, k = 30, keep_crossing = false`, 3 kernels total).
//! - [`rumlx_mlx::CompiledFn::compile_shapeless`] for pure elementwise math subgraphs
//!   (temperature scale/shift, probability normalization, top-p masking, and RAS history check),
//!   keeping all RNG and non-shapeless `cumsum` ops strictly outside compiled closures.

use std::sync::OnceLock;

use rumlx_mlx::kernels::{GpuSamplingConfig, fused_topk_logprobs, gpu_sample};
use rumlx_mlx::{
    CompiledFn, Dtype, MetalKernel, MlxArray, MlxError, TemplateArg, metal_is_available, ops,
};

use crate::config::{MIN_TEMPERATURE, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P};

const METAL_TOPK_MIN_VOCAB: i32 = 256;
const METAL_TOPK_MAX_VOCAB: i32 = 262_144;
const METAL_TOPK_MAX_K: i32 = 64;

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
            "rumlx_tts_fused_topk_sample_inclusive",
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

static SCALE_SHIFT_FN: OnceLock<Result<CompiledFn, String>> = OnceLock::new();
static PROBS_FROM_LSE_FN: OnceLock<Result<CompiledFn, String>> = OnceLock::new();
static APPLY_TOPP_MASK_FN: OnceLock<Result<CompiledFn, String>> = OnceLock::new();
static RAS_SELECT_FN: OnceLock<Result<CompiledFn, String>> = OnceLock::new();

fn get_scale_shift_fn() -> Result<&'static CompiledFn, MlxError> {
    let entry = SCALE_SHIFT_FN.get_or_init(|| {
        CompiledFn::compile_shapeless(|inputs| {
            // inputs: [logits_f32: [B, V], inv_temp: [] f32]
            let x_scaled = inputs[0].mul(&inputs[1])?;
            let row_max = ops::max_axis(&x_scaled, -1, true)?;
            let shifted = x_scaled.sub(&row_max)?;
            Ok(vec![shifted])
        })
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_probs_from_lse_fn() -> Result<&'static CompiledFn, MlxError> {
    let entry = PROBS_FROM_LSE_FN.get_or_init(|| {
        CompiledFn::compile_shapeless(|inputs| {
            // inputs: [sorted_vals: [B, k], lse: [B, 1]]
            let probs = inputs[0].sub(&inputs[1])?.exp()?;
            Ok(vec![probs])
        })
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_apply_topp_mask_fn() -> Result<&'static CompiledFn, MlxError> {
    let entry = APPLY_TOPP_MASK_FN.get_or_init(|| {
        CompiledFn::compile_shapeless(|inputs| {
            // inputs: [sorted_vals: [B, k], passed: [B, k], top_p: [] f32, rank_gt_0: [1, k] bool]
            let over_p = ops::greater(&inputs[1], &inputs[2])?;
            let dropped = ops::logical_and(&over_p, &inputs[3])?;
            let neg_inf = MlxArray::from_f32(f32::NEG_INFINITY);
            let masked = ops::where_cond(&dropped, &neg_inf, &inputs[0])?;
            Ok(vec![masked])
        })
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_ras_select_fn() -> Result<&'static CompiledFn, MlxError> {
    let entry = RAS_SELECT_FN.get_or_init(|| {
        CompiledFn::compile_shapeless(|inputs| {
            // inputs: [first: [B], retry: [B], history: [W], sem_begin: [], sem_end: []]
            let matches = ops::equal(&inputs[2].expand_dims(0)?, &inputs[0].expand_dims(1)?)?;
            let match_counts = matches.astype(Dtype::Int32)?.sum_axis(-1, false)?;
            let repeated = ops::greater(&match_counts, &MlxArray::from_i32(0))?;
            let is_ge = ops::greater_equal(&inputs[0], &inputs[3])?;
            let is_le = ops::less_equal(&inputs[0], &inputs[4])?;
            let is_semantic = ops::logical_and(&is_ge, &is_le)?;
            let should_retry = ops::logical_and(&repeated, &is_semantic)?;
            let chosen = ops::where_cond(&should_retry, &inputs[1], &inputs[0])?;
            Ok(vec![chosen])
        })
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn rank_gt_0_mask(k: i32) -> Result<MlxArray, MlxError> {
    let ranks = MlxArray::arange(0.0, k as f64, 1.0, Dtype::Int32)?.reshape(&[1, k])?;
    ops::greater(&ranks, &MlxArray::from_i32(0))
}

/// Samples one token ID per batch row from `logits: [B, V]` -> `[B]` (Int32).
///
/// Exact semantics from `drama3.py:sample_top_k_top_p`:
/// - Temperature is applied before top-p in Float32, shifted by row max for stability.
/// - Cumulative probability runs over the full vocabulary (`logsumexp(x)`).
/// - `top_k: None` or `Some(0)` keeps all vocabulary entries.
/// - `keep_crossing = true` uses exclusive cumsum so the token crossing `top_p` stays
///   reachable (used by main-token draws so EOS stays reachable).
/// - Rank 0 is always retained even if its probability alone exceeds `top_p`.
pub fn sample_top_k_top_p(
    logits: &MlxArray,
    temperature: f32,
    top_k: Option<usize>,
    top_p: f32,
    keep_crossing: bool,
) -> Result<MlxArray, MlxError> {
    let shape = logits.shape();
    if shape.len() != 2 {
        return Err(MlxError::ShapeMismatch(format!(
            "sample_top_k_top_p expects 2D [B, V] logits, got {shape:?}"
        )));
    }
    let batch = shape[0];
    let vocab = shape[1];
    let eff_temp = temperature.max(MIN_TEMPERATURE);
    let inv_temp = 1.0 / eff_temp;
    let is_unit_temp = (eff_temp - 1.0).abs() < 1e-6;

    let k = match top_k {
        None | Some(0) => vocab,
        Some(tk) => (tk as i32).min(vocab).max(1),
    };

    let logits_f32 = if logits.dtype() == Dtype::Float32 {
        logits.clone()
    } else {
        logits.astype(Dtype::Float32)?
    };

    let use_metal_topk = metal_is_available()
        && (1..=METAL_TOPK_MAX_K).contains(&k)
        && k < vocab
        && (METAL_TOPK_MIN_VOCAB..=METAL_TOPK_MAX_VOCAB).contains(&vocab);

    // Fast path 1: 3-kernel Metal `gpu_sample` for `keep_crossing = true` bounded top-k
    // (RAS retry draws and main-token draws with top_k <= 64).
    // Pre-scaling logits and passing `config.temperature = 1.0` preserves Drama 3's exact
    // temperature-before-top_p full-vocab LSE + exclusive cumsum semantics.
    if use_metal_topk && keep_crossing {
        let scaled = if is_unit_temp {
            logits_f32
        } else {
            let inv_t_arr = MlxArray::from_f32(inv_temp);
            get_scale_shift_fn()?.call_one(&[&logits_f32, &inv_t_arr])?
        };
        let cfg = GpuSamplingConfig {
            temperature: 1.0,
            top_k: k,
            top_p,
            min_p: 0.0,
            min_tokens_to_keep: 1,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        };
        return gpu_sample(&scaled, None, &cfg, None)?.astype(Dtype::Int32);
    }

    // Fast path 2: 2-stage Metal `fused_topk_logprobs` + single-simdgroup inclusive top-p
    // categorical draw for all 9 codebook head draws (`V = 4096, k = 30, keep_crossing = false`).
    if use_metal_topk && !keep_crossing {
        let scaled = if is_unit_temp {
            logits_f32
        } else {
            let inv_t_arr = MlxArray::from_f32(inv_temp);
            get_scale_shift_fn()?.call_one(&[&logits_f32, &inv_t_arr])?
        };
        let (sorted_ids, sorted_logprobs) = fused_topk_logprobs(&scaled, k, true)?;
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
        let uniforms = ops::random_uniform(&low, &high, &[batch], Dtype::Float32, None)?;
        let kernel = get_fused_topk_sample_inclusive_kernel()?;
        let mut outs = kernel.apply(
            &[&sorted_logprobs, &sorted_ids, &params, &uniforms],
            &[&[batch]],
            &[Dtype::Int32],
            (32, batch, 1),
            (32, 1, 1),
            &[("K", TemplateArg::Int(k))],
            None,
            false,
        )?;
        return Ok(outs.pop().unwrap());
    }

    // General path (default uncapped main-token draw `top_k = None`, `k > 64`, or tiny vocab):
    // compiled scale/shift + compiled prob/mask ops with `cumsum` and RNG outside `CompiledFn`.
    let inv_t_arr = MlxArray::from_f32(inv_temp);
    let x = get_scale_shift_fn()?.call_one(&[&logits_f32, &inv_t_arr])?;

    let (ids, values) = if k < vocab {
        let neg_x = x.neg()?;
        let part = ops::argpartition_axis(&neg_x, k - 1, -1)?;
        let top_ids = part.slice_axis(-1, 0, k)?;
        let top_vals = ops::take_along_axis(&x, &top_ids, -1)?;
        (top_ids, top_vals)
    } else {
        let arange = MlxArray::arange(0.0, vocab as f64, 1.0, Dtype::Int32)?.reshape(&[1, vocab])?;
        let all_ids = ops::broadcast_to(&arange, &[batch, vocab])?;
        (all_ids, x.clone())
    };

    let order = ops::argsort_axis(&values.neg()?, -1)?;
    let sorted_values = ops::take_along_axis(&values, &order, -1)?;
    let sorted_ids = ops::take_along_axis(&ids, &order, -1)?;

    let masked_logits = if top_p > 0.0 && top_p < 1.0 {
        let lse = ops::logsumexp_axis(&x, -1, true)?;
        let probs = get_probs_from_lse_fn()?.call_one(&[&sorted_values, &lse])?;
        let passed = ops::cumsum(&probs, -1, false, !keep_crossing)?;
        let top_p_arr = MlxArray::from_f32(top_p);
        let r_gt_0 = rank_gt_0_mask(k)?;
        get_apply_topp_mask_fn()?.call_one(&[&sorted_values, &passed, &top_p_arr, &r_gt_0])?
    } else {
        sorted_values
    };

    let choice = ops::random_categorical(&masked_logits, -1, None)?; // [B]
    ops::take_along_axis(&sorted_ids, &choice.expand_dims(-1)?, -1)?
        .squeeze_axis(-1)?
        .astype(Dtype::Int32)
}

/// Samples the main token (`[B]` Int32) with Repetition-Aware Sampling (RAS).
///
/// If the primary draw is a semantic token that already appears in `history`
/// (the last `RAS_WINDOW = 16` main tokens), it is replaced by a secondary draw
/// at `(RAS_TEMPERATURE=1.0, RAS_TOP_K=30, RAS_TOP_P=0.95)`.
#[allow(clippy::too_many_arguments)]
pub fn sample_main_token_ras(
    logits: &MlxArray,
    candidate_ids: &MlxArray,
    history: &MlxArray,
    semantic_begin: i32,
    semantic_end: i32,
    temperature: f32,
    top_k: Option<usize>,
    top_p: f32,
) -> Result<MlxArray, MlxError> {
    let first_idx = sample_top_k_top_p(logits, temperature, top_k, top_p, true)?;
    let first = ops::take_axis(candidate_ids, &first_idx, 0)?.astype(Dtype::Int32)?;

    let retry_idx = sample_top_k_top_p(logits, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P, true)?;
    let retry = ops::take_axis(candidate_ids, &retry_idx, 0)?.astype(Dtype::Int32)?;

    let sem_begin_arr = MlxArray::from_i32(semantic_begin);
    let sem_end_arr = MlxArray::from_i32(semantic_end);
    get_ras_select_fn()?.call_one(&[&first, &retry, history, &sem_begin_arr, &sem_end_arr])
}
