//! Pure-GPU sampling, repetition/presence/frequency penalties, compiled log-density
//! evaluation, and single-`eval` greedy/stochastic speculative verification helpers.

#[allow(unused_imports)]
use super::*;

/// Temperature threshold at or below which greedy argmax sampling is used.
pub(super) const GREEDY_TEMP_EPS: f32 = 1e-5;

// ============================================================================
// 1. Sampling Configuration, Compiled Log-Density & Pure-GPU Sampling (P0-6, P0-14)
// ============================================================================

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// Number of most-recent generated tokens considered for repetition/presence/frequency
    /// penalties (`0` = full generated history).
    pub repetition_context_size: usize,
    pub max_tokens: usize,
    pub seed: Option<u64>,
    pub stop_token_ids: Vec<u32>,
    pub stop_sequences: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_context_size: 0,
            // Bounded by the engine's remaining `max_context` in `prepare_prefilling_request`.
            max_tokens: usize::MAX,
            seed: None,
            // Stop tokens are supplied by the active model's `ModelChatAdapter::stop_token_ids()`.
            stop_token_ids: Vec::new(),
            stop_sequences: Vec::new(),
        }
    }
}

impl SamplingParams {
    pub fn is_greedy(&self) -> bool {
        self.temperature <= GREEDY_TEMP_EPS
    }

    pub fn has_penalties(&self) -> bool {
        (self.repetition_penalty - 1.0).abs() >= 1e-6
            || self.presence_penalty.abs() >= 1e-7
            || self.frequency_penalty.abs() >= 1e-7
    }

    pub fn to_gpu_config(&self) -> GpuSamplingConfig {
        GpuSamplingConfig {
            temperature: if self.is_greedy() {
                0.0
            } else {
                self.temperature
            },
            top_k: self.top_k.min(i32::MAX as usize) as i32,
            top_p: self.top_p,
            min_p: self.min_p,
            min_tokens_to_keep: 1,
            repetition_penalty: self.repetition_penalty,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
        }
    }
}

/// Deterministic counter-based seed generator producing independent MLX PRNG keys.
#[derive(Debug, Clone)]
pub(super) struct GpuKeyGen {
    seed: u64,
    step: u64,
}

impl GpuKeyGen {
    pub(super) fn new(seed: u64) -> Self {
        Self { seed, step: 0 }
    }

    pub(super) fn next_key(&mut self) -> Result<MlxArray, MlxError> {
        self.step = self.step.wrapping_add(1);
        let mixed = self
            .seed
            .wrapping_add(self.step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut z = mixed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ops::random_key(z ^ (z >> 31))
    }
}

/// Shapeless-compiled GPU log-softmax (`logits -> log_softmax(logits_f32)`), safe across
/// arbitrary `[..., V]` shapes with zero state leakage (P0-6).
fn compiled_log_softmax_fn() -> Result<&'static CompiledFn, MlxError> {
    static CELL: OnceLock<Result<CompiledFn, String>> = OnceLock::new();
    let res = CELL.get_or_init(|| {
        CompiledFn::compile_shapeless(|inputs| {
            let f = inputs[0].astype(Dtype::Float32)?;
            let lse = ops::logsumexp_axis(&f, -1, true)?;
            Ok(vec![f.sub(&lse)?])
        })
        .map_err(|e| e.to_string())
    });
    res.as_ref().map_err(|e| MlxError::CApi(e.clone()))
}

fn penalty_window(history: &[u32], ctx_size: usize) -> &[u32] {
    if ctx_size > 0 && history.len() > ctx_size {
        &history[history.len() - ctx_size..]
    } else {
        history
    }
}

pub(super) fn history_slice_to_gpu(history: &[u32], ctx_size: usize) -> Result<Option<MlxArray>, MlxError> {
    let win = penalty_window(history, ctx_size);
    if win.is_empty() {
        return Ok(None);
    }
    let i32_ids: Vec<i32> = win.iter().map(|&t| t as i32).collect();
    Ok(Some(MlxArray::from_slice_i32(
        &i32_ids,
        &[i32_ids.len() as i32],
    )?))
}

pub(super) fn concat_gpu_history(
    base: Option<&MlxArray>,
    extra: &[MlxArray],
    ctx_size: usize,
) -> Result<Option<MlxArray>, MlxError> {
    if base.is_none() && extra.is_empty() {
        return Ok(None);
    }
    let mut parts: Vec<MlxArray> = Vec::with_capacity(1 + extra.len());
    if let Some(b) = base {
        parts.push(b.reshape(&[b.size() as i32])?.astype(Dtype::Int32)?);
    }
    for e in extra {
        parts.push(e.reshape(&[e.size() as i32])?.astype(Dtype::Int32)?);
    }
    let refs: Vec<&MlxArray> = parts.iter().collect();
    let mut combined = if refs.len() == 1 {
        refs[0].clone()
    } else {
        ops::concatenate(&refs, 0)?
    };
    if ctx_size > 0 && (combined.dim(0) as usize) > ctx_size {
        let len = combined.dim(0);
        combined = combined.slice_axis(0, len - ctx_size as i32, len)?;
    }
    Ok(Some(combined))
}

/// Applies GPU penalties + temperature/top_p/min_p/top_k filters and returns the exact
/// normalized sampling log-density `[..., V]` (used by full-vocab GPU MTP verification).
fn gpu_normalized_sampling_log_density(
    logits: &MlxArray,
    history_gpu: Option<&MlxArray>,
    cfg: &GpuSamplingConfig,
) -> Result<MlxArray, MlxError> {
    let mut cur = logits.clone();
    if let Some(hist) = history_gpu {
        if (cfg.repetition_penalty - 1.0).abs() >= 1e-6 {
            cur = apply_repetition_penalty(&cur, hist, cfg.repetition_penalty)?;
        }
        if cfg.presence_penalty.abs() >= 1e-7 || cfg.frequency_penalty.abs() >= 1e-7 {
            cur = apply_presence_frequency_penalty(
                &cur,
                hist,
                cfg.presence_penalty,
                cfg.frequency_penalty,
            )?;
        }
    }
    let vocab = *cur.shape().last().unwrap_or(&0);
    let mut logprobs = compiled_log_softmax_fn()?.call_one(&[&cur])?;
    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        logprobs = apply_top_p(&logprobs, cfg.top_p)?;
    }
    if cfg.min_p > 0.0 {
        logprobs = apply_min_p(&logprobs, cfg.min_p, cfg.min_tokens_to_keep.max(1))?;
    }
    if cfg.top_k > 0 && cfg.top_k < vocab {
        logprobs = apply_top_k(&logprobs, cfg.top_k)?;
    }
    let scaled = logprobs.mul(&MlxArray::from_f32(1.0 / cfg.temperature.max(1e-6)))?;
    let norm_lse = ops::logsumexp_axis(&scaled, -1, true)?;
    scaled.sub(&norm_lse)
}

/// Public GPU-resident token sampler for `[1, 1, V]`, `[B, V]`, or `[V]` logits (P0-14).
///
/// Executes penalties (`repetition_penalty`, `presence_penalty`, `frequency_penalty`) and
/// `temperature`/`top_k`/`top_p`/`min_p` filtering completely on GPU without copying the
/// 248k-vocab FP32 logits vector to host memory.
pub fn gpu_sample_from_logits(
    logits: &MlxArray,
    history: &[u32],
    params: &SamplingParams,
    rng_key: Option<&MlxArray>,
) -> Result<MlxArray, MlxError> {
    let shape = logits.shape();
    let vocab = *shape
        .last()
        .ok_or_else(|| MlxError::ShapeMismatch("empty logits tensor".into()))?;
    let flat = if shape.len() == 3 && shape[0] == 1 && shape[1] == 1 {
        logits.reshape(&[vocab])?
    } else if shape.len() == 3 && shape[1] == 1 {
        logits.reshape(&[shape[0], vocab])?
    } else {
        logits.clone()
    };
    let hist_gpu = if params.has_penalties() {
        history_slice_to_gpu(history, params.repetition_context_size)?
    } else {
        None
    };
    let cfg = params.to_gpu_config();
    gpu_sample(&flat, hist_gpu.as_ref(), &cfg, rng_key)
}

/// Samples a single token (`[1]` `UInt32`) + optional sampling density for GPU MTP verification.
#[derive(Debug, Clone)]
pub(super) enum DraftDensityGpu {
    Greedy,
    TopK { ids: MlxArray, log_density: MlxArray },
    Full { log_density: MlxArray },
}

pub(super) fn gpu_sample_1tok_for_mtp(
    logits_1_1_v: &MlxArray,
    history_gpu: Option<&MlxArray>,
    params: &SamplingParams,
    rng_key: &MlxArray,
) -> Result<(MlxArray, DraftDensityGpu), MlxError> {
    let vocab = *logits_1_1_v.shape().last().unwrap();
    let logits_1v = logits_1_1_v.reshape(&[1, vocab])?;
    let cfg = params.to_gpu_config();
    if params.is_greedy() {
        let tok = gpu_sample(&logits_1v, history_gpu, &cfg, None)?.reshape(&[1])?;
        return Ok((tok, DraftDensityGpu::Greedy));
    }
    let res = gpu_sample_with_density(&logits_1v, history_gpu, &cfg, Some(rng_key))?;
    let tok = res.tokens.reshape(&[1])?;
    if let (Some(ids), Some(ld)) = (res.topk_ids, res.topk_log_density) {
        Ok((
            tok,
            DraftDensityGpu::TopK {
                ids,
                log_density: ld,
            },
        ))
    } else if let Some(full_ld) = res.full_log_density {
        Ok((tok, DraftDensityGpu::Full { log_density: full_ld }))
    } else {
        let full_ld = gpu_normalized_sampling_log_density(&logits_1v, history_gpu, &cfg)?;
        Ok((tok, DraftDensityGpu::Full { log_density: full_ld }))
    }
}

/// Normalizes a per-step draft density tensor with redundant leading `1` dimensions
/// (e.g. `[K]`, `[1, K]`, `[1, 1, K]`) into canonical `[1, K]` while strictly validating
/// element count and leading dimensions.
pub(super) fn normalize_draft_row_2d(
    arr: &MlxArray,
    expected_cols: Option<i32>,
    label: &str,
) -> Result<MlxArray, MlxError> {
    let shape = arr.shape();
    if shape.is_empty() {
        return Err(MlxError::ShapeMismatch(format!(
            "{label}: empty draft density tensor"
        )));
    }
    let cols = *shape.last().unwrap();
    if cols <= 0 {
        return Err(MlxError::ShapeMismatch(format!(
            "{label}: invalid trailing dim {cols} in shape {shape:?}"
        )));
    }
    let lead_prod: usize = shape[..shape.len() - 1]
        .iter()
        .try_fold(1usize, |acc, &d| {
            if d <= 0 {
                None
            } else {
                acc.checked_mul(d as usize)
            }
        })
        .ok_or_else(|| {
            MlxError::ShapeMismatch(format!("{label}: invalid leading dims in shape {shape:?}"))
        })?;
    if lead_prod != 1 || arr.size() != cols as usize {
        return Err(MlxError::ShapeMismatch(format!(
            "{label}: expected single-step row with leading product 1 and {cols} elements, got shape {shape:?} (size={})",
            arr.size()
        )));
    }
    if let Some(exp) = expected_cols
        && cols != exp
    {
        return Err(MlxError::ShapeMismatch(format!(
            "{label}: expected trailing dim {exp}, got {cols} (shape {shape:?})"
        )));
    }
    if shape.len() == 2 && shape[0] == 1 {
        Ok(arr.clone())
    } else {
        arr.reshape(&[1, cols])
    }
}

pub(super) fn normalize_topk_density_step(
    ids: &MlxArray,
    log_density: &MlxArray,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let ids_2d = normalize_draft_row_2d(ids, None, "draft topk_ids")?;
    let k = ids_2d.dim(1);
    let ld_2d = normalize_draft_row_2d(log_density, Some(k), "draft topk_log_density")?
        .astype(Dtype::Float32)?;
    Ok((ids_2d, ld_2d))
}

/// Concrete zero-cost wrapper for lossless pure-GPU speculative verification
/// (greedy argmax match + stochastic rejection/residual/bonus sampling).
pub(super) struct LosslessGpuVerifier;

impl LosslessGpuVerifier {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify(
        verify_logits: &MlxArray,
        draft_tok_arrs: &[MlxArray],
        draft_densities: &[DraftDensityGpu],
        base_history: &[u32],
        params: &SamplingParams,
        key_gen: &mut GpuKeyGen,
    ) -> Result<MlxArray, MlxError> {
        gpu_verify_speculative_round(
            verify_logits,
            draft_tok_arrs,
            draft_densities,
            base_history,
            params,
            key_gen,
        )
    }
}

/// Pure-GPU speculative verification (BOTH greedy and lossless stochastic rejection +
/// residual `max(p - q, 0)` + bonus sampling) returning ONE tiny `Int32[2]` array
/// `[n_accepted, final_tok]` (8 bytes readback, zero 4–9 MB F32 logits host copy!) (P0-7).
#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_verify_speculative_round(
    verify_logits: &MlxArray, // [1, draft_k + 1, V]
    draft_tok_arrs: &[MlxArray],
    draft_densities: &[DraftDensityGpu],
    base_history: &[u32],
    params: &SamplingParams,
    key_gen: &mut GpuKeyGen,
) -> Result<MlxArray, MlxError> {
    let draft_k = draft_tok_arrs.len();
    let draft_k_i32 = draft_k as i32;
    let vocab = verify_logits.dim(2);
    let logits_2d = verify_logits.reshape(&[draft_k_i32 + 1, vocab])?;
    let cfg = params.to_gpu_config();
    let has_penalties = params.has_penalties();
    let base_hist_gpu = if has_penalties {
        history_slice_to_gpu(base_history, params.repetition_context_size)?
    } else {
        None
    };

    let d_refs: Vec<&MlxArray> = draft_tok_arrs.iter().collect();
    let draft_toks_i32 = if d_refs.len() == 1 {
        d_refs[0].reshape(&[1])?.astype(Dtype::Int32)?
    } else {
        ops::concatenate(&d_refs, 0)?
            .reshape(&[draft_k_i32])?
            .astype(Dtype::Int32)?
    };

    // ------------------------------------------------------------------
    // Path A: Pure-GPU Greedy Verify (with or without per-step penalties)
    // ------------------------------------------------------------------
    if params.is_greedy() {
        let target_toks_i32 = if !has_penalties {
            ops::argmax_axis(&logits_2d, -1, false)?
                .reshape(&[draft_k_i32 + 1])?
                .astype(Dtype::Int32)?
        } else {
            // Exact per-position history `base_history ∪ draft_toks[0..i]` on GPU!
            let mut per_pos = Vec::with_capacity(draft_k + 1);
            for i in 0..=draft_k {
                let row = logits_2d.slice_axis(0, i as i32, i as i32 + 1)?;
                let hist_i = concat_gpu_history(
                    base_hist_gpu.as_ref(),
                    &draft_tok_arrs[..i],
                    params.repetition_context_size,
                )?;
                let tok_i = gpu_sample(&row, hist_i.as_ref(), &cfg, None)?
                    .reshape(&[1])?
                    .astype(Dtype::Int32)?;
                per_pos.push(tok_i);
            }
            let p_refs: Vec<&MlxArray> = per_pos.iter().collect();
            ops::concatenate(&p_refs, 0)?
        };

        let target_prefix = target_toks_i32.slice_axis(0, 0, draft_k_i32)?;
        let accept_mask = ops::equal(&draft_toks_i32, &target_prefix)?;
        let rejected_i32 = ops::logical_not(&accept_mask)?.astype(Dtype::Int32)?;
        let prefix_rejects = ops::cumsum(&rejected_i32, 0, false, true)?;
        let still_ok = ops::equal(&prefix_rejects, &MlxArray::from_i32(0))?.astype(Dtype::Int32)?;
        let n_accepted = still_ok.sum_axis(0, false)?.reshape(&[1])?;
        let final_tok = ops::take_axis(&target_toks_i32, &n_accepted, 0)?.reshape(&[1])?;
        return ops::concatenate(&[&n_accepted, &final_tok], 0);
    }

    // ------------------------------------------------------------------
    // Path B: Pure-GPU Lossless Stochastic Verify (Rejection + Residual + Bonus)
    // ------------------------------------------------------------------
    if draft_densities.len() != draft_k {
        return Err(MlxError::ShapeMismatch(format!(
            "gpu_verify_speculative_round: draft_densities.len() ({}) != draft_k ({draft_k})",
            draft_densities.len()
        )));
    }

    let all_topk = !draft_densities.is_empty()
        && draft_densities
            .iter()
            .all(|d| matches!(d, DraftDensityGpu::TopK { .. }));

    let zero = MlxArray::from_f32(0.0);
    let one = MlxArray::from_f32(1.0);
    let tiny = MlxArray::from_f32(1e-30);
    let eps_sum = MlxArray::from_f32(1e-12);
    let eps_log = MlxArray::from_f32(1e-38);

    // Bonus token at position `draft_k`
    let bonus_row = logits_2d.slice_axis(0, draft_k_i32, draft_k_i32 + 1)?;
    let bonus_hist = if has_penalties {
        concat_gpu_history(
            base_hist_gpu.as_ref(),
            draft_tok_arrs,
            params.repetition_context_size,
        )?
    } else {
        None
    };
    let bonus_key = key_gen.next_key()?;
    let bonus_tok = gpu_sample(&bonus_row, bonus_hist.as_ref(), &cfg, Some(&bonus_key))?
        .reshape(&[1])?
        .astype(Dtype::Int32)?;

    let u_key = key_gen.next_key()?;
    let res_key = key_gen.next_key()?;
    let u = ops::random_uniform(&zero, &one, &[draft_k_i32], Dtype::Float32, Some(&u_key))?;
    let d_col = draft_toks_i32.reshape(&[draft_k_i32, 1])?;

    let target_uses_topk = cfg.top_k > 0
        && cfg.top_k <= 64
        && cfg.top_k < vocab
        && cfg.min_tokens_to_keep <= 1
        && rumlx_mlx::metal_is_available();

    // Normalize compact TopK rows to `[1, K]` and verify homogeneous K across steps before
    // entering the compact `[D, K]` Metal path (fall back to full-vocab if K varies per step).
    let normalized_topk_pair = if all_topk && target_uses_topk {
        let mut norm_ids: Vec<MlxArray> = Vec::with_capacity(draft_k);
        let mut norm_lds: Vec<MlxArray> = Vec::with_capacity(draft_k);
        let mut common_k: Option<i32> = None;
        let mut homogeneous = true;
        for d in draft_densities {
            if let DraftDensityGpu::TopK { ids, log_density } = d {
                let (ids_2d, ld_2d) = normalize_topk_density_step(ids, log_density)?;
                let k_step = ids_2d.dim(1);
                match common_k {
                    None => common_k = Some(k_step),
                    Some(prev) if prev != k_step => homogeneous = false,
                    _ => {}
                }
                norm_ids.push(ids_2d);
                norm_lds.push(ld_2d);
            }
        }
        if homogeneous && !norm_ids.is_empty() {
            Some((norm_ids, norm_lds))
        } else {
            None
        }
    } else {
        None
    };

    let (p_d, q_d, corr_toks) = if let Some((norm_ids, norm_lds)) = normalized_topk_pair {
        // Compact [draft_k, top_k] Metal path (top_k <= 64): zero 248k dense allocations!
        let q_ids_refs: Vec<&MlxArray> = norm_ids.iter().collect();
        let q_ld_refs: Vec<&MlxArray> = norm_lds.iter().collect();
        let q_ids = if draft_k == 1 {
            q_ids_refs[0].clone()
        } else {
            ops::concatenate(&q_ids_refs, 0)?
        };
        let q_ld = if draft_k == 1 {
            q_ld_refs[0].clone()
        } else {
            ops::concatenate(&q_ld_refs, 0)?
        };
        let q_top = q_ids.dim(1);

        let (p_ids, p_ld) = if !has_penalties {
            let prefix_logits = logits_2d.slice_axis(0, 0, draft_k_i32)?;
            let dummy_key = key_gen.next_key()?;
            let res = gpu_sample_with_density(&prefix_logits, None, &cfg, Some(&dummy_key))?;
            (
                res.topk_ids.expect("topk path active"),
                res.topk_log_density.expect("topk path active"),
            )
        } else {
            let mut p_id_rows = Vec::with_capacity(draft_k);
            let mut p_ld_rows = Vec::with_capacity(draft_k);
            for i in 0..draft_k {
                let row = logits_2d.slice_axis(0, i as i32, i as i32 + 1)?;
                let hist_i = concat_gpu_history(
                    base_hist_gpu.as_ref(),
                    &draft_tok_arrs[..i],
                    params.repetition_context_size,
                )?;
                let k_i = key_gen.next_key()?;
                let res =
                    gpu_sample_with_density(&row, hist_i.as_ref(), &cfg, Some(&k_i))?;
                p_id_rows.push(res.topk_ids.expect("topk path active"));
                p_ld_rows.push(res.topk_log_density.expect("topk path active"));
            }
            let id_refs: Vec<&MlxArray> = p_id_rows.iter().collect();
            let ld_refs: Vec<&MlxArray> = p_ld_rows.iter().collect();
            let p_ids_cat = if draft_k == 1 {
                id_refs[0].clone()
            } else {
                ops::concatenate(&id_refs, 0)?
            };
            let p_ld_cat = if draft_k == 1 {
                ld_refs[0].clone()
            } else {
                ops::concatenate(&ld_refs, 0)?
            };
            (p_ids_cat, p_ld_cat)
        };
        let p_top = p_ids.dim(1);

        let p_prob = ops::exp(&p_ld)?;
        let q_prob = ops::exp(&q_ld)?;
        let q_d = ops::where_cond(&ops::equal(&q_ids, &d_col)?, &q_prob, &zero)?
            .sum_axis(-1, false)?;
        let p_d = ops::where_cond(&ops::equal(&p_ids, &d_col)?, &p_prob, &zero)?
            .sum_axis(-1, false)?;

        // Residual max(p(x) - q(x), 0) over top_k candidates: [draft_k, p_top, q_top]
        let match_mat = ops::equal(
            &p_ids.reshape(&[draft_k_i32, p_top, 1])?,
            &q_ids.reshape(&[draft_k_i32, 1, q_top])?,
        )?;
        let q_at_p = ops::where_cond(
            &match_mat,
            &q_prob.reshape(&[draft_k_i32, 1, q_top])?,
            &zero,
        )?
        .sum_axis(-1, false)?;
        let res = ops::maximum(&p_prob.sub(&q_at_p)?, &zero)?;
        let res_sum = res.sum_axis(-1, true)?;
        let res_probs = ops::where_cond(
            &ops::greater(&res_sum, &eps_sum)?,
            &res.div(&ops::maximum(&res_sum, &eps_sum)?)?,
            &p_prob,
        )?;
        let res_log = ops::log(&ops::maximum(&res_probs, &eps_log)?)?;
        let res_slot = ops::random_categorical(&res_log, -1, Some(&res_key))?
            .reshape(&[draft_k_i32, 1])?;
        let corr_toks = ops::take_along_axis(&p_ids, &res_slot, -1)?
            .reshape(&[draft_k_i32])?
            .astype(Dtype::Int32)?;
        (p_d, q_d, corr_toks)
    } else {
        // Full-vocab pure-GPU fallback (top_k == 0 or top_k > 64)
        let mut q_ld_list = Vec::with_capacity(draft_k);
        for (step_idx, d) in draft_densities.iter().enumerate() {
            match d {
                DraftDensityGpu::Full { log_density } => {
                    let full_2d =
                        normalize_draft_row_2d(log_density, Some(vocab), "draft full_log_density")?
                            .astype(Dtype::Float32)?;
                    q_ld_list.push(full_2d);
                }
                DraftDensityGpu::TopK { ids, log_density } => {
                    let (ids_2d, ld_2d) = normalize_topk_density_step(ids, log_density)?;
                    let full_neg_inf =
                        MlxArray::full(&[1, vocab], f32::NEG_INFINITY, Dtype::Float32)?;
                    q_ld_list.push(ops::put_along_axis(&full_neg_inf, &ids_2d, &ld_2d, -1)?);
                }
                DraftDensityGpu::Greedy => {
                    // Dirac proposal distribution `q(d) = 1.0` (`log q(d) = 0.0`, `-inf` elsewhere):
                    // exact acceptance rate `min(1, p(d)/1) = p(d)` and residual zeroes out `d`,
                    // preserving lossless target sampling distribution `p`!
                    let full_neg_inf =
                        MlxArray::full(&[1, vocab], f32::NEG_INFINITY, Dtype::Float32)?;
                    let tok_idx = draft_tok_arrs[step_idx]
                        .reshape(&[1, 1])?
                        .astype(Dtype::Int32)?;
                    let zero_val = MlxArray::full(&[1, 1], 0.0f32, Dtype::Float32)?;
                    q_ld_list.push(ops::put_along_axis(&full_neg_inf, &tok_idx, &zero_val, -1)?);
                }
            }
        }
        let q_refs: Vec<&MlxArray> = q_ld_list.iter().collect();
        let q_ld = if draft_k == 1 {
            q_refs[0].clone()
        } else {
            ops::concatenate(&q_refs, 0)?
        };

        let p_ld = if !has_penalties {
            let prefix_logits = logits_2d.slice_axis(0, 0, draft_k_i32)?;
            gpu_normalized_sampling_log_density(&prefix_logits, None, &cfg)?
        } else {
            let mut rows = Vec::with_capacity(draft_k);
            for i in 0..draft_k {
                let row = logits_2d.slice_axis(0, i as i32, i as i32 + 1)?;
                let hist_i = concat_gpu_history(
                    base_hist_gpu.as_ref(),
                    &draft_tok_arrs[..i],
                    params.repetition_context_size,
                )?;
                rows.push(gpu_normalized_sampling_log_density(
                    &row,
                    hist_i.as_ref(),
                    &cfg,
                )?);
            }
            let r_refs: Vec<&MlxArray> = rows.iter().collect();
            if draft_k == 1 {
                r_refs[0].clone()
            } else {
                ops::concatenate(&r_refs, 0)?
            }
        };

        let p_prob = ops::exp(&p_ld)?;
        let q_prob = ops::exp(&q_ld)?;
        let p_d = ops::take_along_axis(&p_prob, &d_col, -1)?.reshape(&[draft_k_i32])?;
        let q_d = ops::take_along_axis(&q_prob, &d_col, -1)?.reshape(&[draft_k_i32])?;
        let res = ops::maximum(&p_prob.sub(&q_prob)?, &zero)?;
        let res_sum = res.sum_axis(-1, true)?;
        let res_probs = ops::where_cond(
            &ops::greater(&res_sum, &eps_sum)?,
            &res.div(&ops::maximum(&res_sum, &eps_sum)?)?,
            &p_prob,
        )?;
        let res_log = ops::log(&ops::maximum(&res_probs, &eps_log)?)?;
        let corr_toks = ops::random_categorical(&res_log, -1, Some(&res_key))?
            .reshape(&[draft_k_i32])?
            .astype(Dtype::Int32)?;
        (p_d, q_d, corr_toks)
    };

    let ratio = ops::where_cond(
        &ops::less_equal(&q_d, &zero)?,
        &ops::where_cond(&ops::greater(&p_d, &zero)?, &one, &zero)?,
        &ops::minimum(&one, &p_d.div(&ops::maximum(&q_d, &tiny)?)?)?,
    )?;
    let accept_mask = ops::less(&u, &ratio)?;
    let rejected_i32 = ops::logical_not(&accept_mask)?.astype(Dtype::Int32)?;
    let prefix_rejects = ops::cumsum(&rejected_i32, 0, false, true)?;
    let still_ok = ops::equal(&prefix_rejects, &MlxArray::from_i32(0))?.astype(Dtype::Int32)?;
    let n_accepted = still_ok.sum_axis(0, false)?.reshape(&[1])?;
    let all_next = ops::concatenate(&[&corr_toks, &bonus_tok], 0)?;
    let final_tok = ops::take_axis(&all_next, &n_accepted, 0)?.reshape(&[1])?;
    ops::concatenate(&[&n_accepted, &final_tok], 0)
}

