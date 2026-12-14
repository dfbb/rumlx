//! Unified Phase-1 speculative decoding engine (`rumlx-llm`):
//! - [`coarse_head`]: Multi-carrier safe 3-bit GS128 [`CoarseDraftHead`] with per-request
//!   3-tensor quantized Affine rescoring and normalized sparse proposal distributions
//! - [`batch_policy`]: Measured `tok/ms` [`BatchPolicy`] and cross-cohort [`ParkMemory`]
//!   with 4-streak `<0.9x` auto-parking and `128..=4096` exponential backoff
//! - [`context_copy`]: Warm-safe [`ContextCopy`] suffix lookup expanding to `MAX_COPY = 15`
//! - [`dflash_turbo`]: DFlash2 Turbo linear-only Q4 whitelist, 60% [`DraftVocabulary`]
//!   global-ID mapping, in-place [`DFlashRingCache`], fused Metal selector/ring attention,
//!   async `predraft`/`adopt_predraft`, and default causal window `4`
//! - [`lightning_mtp`]: Multi-request continuous batch shared verification with per-UID
//!   independent rollback and optional [`VerifyTree`] non-contiguous [`commit_accepted_path`].

pub mod batch_policy;
pub mod coarse_head;
pub mod context_copy;
pub mod dflash_turbo;
pub mod dspark;
pub mod gemma4_assistant;
pub mod lightning_mtp;

pub use dspark::{
    DSPARK_WEIGHTS_FILENAME, DSparkContextRing, DSparkSession, DeepSeekV41DSparkAttention,
    DeepSeekV41DSparkConfidenceHead, DeepSeekV41DSparkConfig, DeepSeekV41DSparkDrafter,
    DeepSeekV41DSparkMarkovHead, DeepSeekV41DSparkStage, DeepSeekV41DSparkState,
    Inkling2DSparkConfig, Inkling2DSparkDrafter, mix_rmsnorm,
};
pub use gemma4_assistant::{
    Gemma4AssistantConfig, Gemma4AssistantDrafter, Gemma4AssistantLayer, Gemma4AssistantState,
    Gemma4Rope, Gemma4SharedKvBank, Gemma4SharedKvSlice, compute_proportional_rope_freqs,
};

pub use batch_policy::{
    BatchPolicy, CLEAR_LOSS_STREAK_LIMIT, CLEAR_LOSS_THRESHOLD, HELD_UP_DECISIONS,
    MARGINAL_LOSS_STREAK_LIMIT, MARGINAL_LOSS_THRESHOLD, PARK_COOLDOWN_MAX, PARK_COOLDOWN_MIN,
    PRIOR_ACCEPTANCE, ParkMemory,
};
pub use coarse_head::{
    COARSE_HEAD_BITS, COARSE_HEAD_DEFAULT_TOPK, COARSE_HEAD_GROUP_SIZE,
    COARSE_HEAD_MIN_RUNTIME_VOCAB, CoarseDraftHead, CoarseRescoreOutput, CoarseStochasticSample,
    coarse_rescore_quantized_dispatch_count, reset_coarse_rescore_quantized_dispatch_count,
};
pub use context_copy::{
    ContextCopy, ENTER_MATCH, MAX_CANDIDATES, MAX_COPY, MAX_MATCH, MIN_COPY, MISSES_BEFORE_QUIET,
    NARROW_COPY, QUIET_CYCLES,
};
pub use dflash_turbo::{
    DEFAULT_CAUSAL_DFLASH2_BLOCK, DFlashPredraft, DFlashRingCache, DFlashRingUpdate,
    DFlashTurboDraft, DFlashTurboSession, DRAFT_VOCAB_RECENT_TOKENS, DraftVocabSelection,
    DraftVocabulary, QWEN_DRAFT_VOCAB_LEAD_END, QWEN_DRAFT_VOCAB_TAIL_START, QWEN_FULL_VOCAB_SIZE,
};
pub use lightning_mtp::{
    LightningMtpCoordinator, LightningMtpVerifyOutput, LightningMtpVerifyRequest,
    commit_accepted_path, max_speculative_batch_size,
};

/// Builds the per-step GPU penalty history (`base_history ∪ prior_drafts`) when any
/// repetition/presence/frequency penalty is active, returning `None` otherwise.
pub fn build_draft_step_history(
    history_gpu: Option<&rumlx_mlx::MlxArray>,
    prior_drafts: &[rumlx_mlx::MlxArray],
    sampling: &rumlx_mlx::kernels::GpuSamplingConfig,
) -> Result<Option<rumlx_mlx::MlxArray>, rumlx_mlx::MlxError> {
    let has_penalties = (sampling.repetition_penalty - 1.0).abs() >= 1e-6
        || sampling.presence_penalty.abs() >= 1e-7
        || sampling.frequency_penalty.abs() >= 1e-7;
    if !has_penalties {
        return Ok(None);
    }
    let mut parts: Vec<rumlx_mlx::MlxArray> = Vec::with_capacity(prior_drafts.len() + 1);
    if let Some(h) = history_gpu
        && h.size() > 0
    {
        parts.push(
            h.reshape(&[h.size() as i32])?
                .astype(rumlx_mlx::Dtype::Int32)?,
        );
    }
    for t in prior_drafts {
        parts.push(t.reshape(&[1])?.astype(rumlx_mlx::Dtype::Int32)?);
    }
    if parts.is_empty() {
        Ok(None)
    } else if parts.len() == 1 {
        Ok(parts.pop())
    } else {
        let refs: Vec<&rumlx_mlx::MlxArray> = parts.iter().collect();
        Ok(Some(rumlx_mlx::ops::concatenate(&refs, 0)?))
    }
}

/// Samples a single speculative draft step, normalizing single-step logits to `[1, V]` before
/// invoking `gpu_sample_with_density`:
/// - Returns `GenericDraftDensity::Greedy` strictly when `sampling.temperature <= 0.0`.
/// - Otherwise returns `GenericDraftDensity::TopK` (`[1, K]`) or `GenericDraftDensity::Full`
///   (`res.full_log_density`, `[1, V]`) containing full penalties, top-p/min-p/top-k truncation,
///   and temperature-scaled log-softmax normalization.
pub fn sample_generic_draft_step(
    logits: &rumlx_mlx::MlxArray,
    step_hist: Option<&rumlx_mlx::MlxArray>,
    sampling: &rumlx_mlx::kernels::GpuSamplingConfig,
    rng_key: Option<&rumlx_mlx::MlxArray>,
) -> Result<(rumlx_mlx::MlxArray, crate::traits::GenericDraftDensity), rumlx_mlx::MlxError> {
    let shape = logits.shape();
    let vocab = *shape.last().ok_or_else(|| {
        rumlx_mlx::MlxError::ShapeMismatch(
            "sample_generic_draft_step requires non-empty logits".into(),
        )
    })?;
    let logits_1v = if shape.len() == 2 && shape[0] == 1 {
        logits.clone()
    } else if shape.len() == 3 && shape[0] == 1 && shape[1] > 1 {
        logits
            .slice_axis(1, shape[1] - 1, shape[1])?
            .reshape(&[1, vocab])?
    } else {
        logits.reshape(&[1, vocab])?
    };

    if sampling.temperature <= 0.0 {
        let tok = rumlx_mlx::kernels::gpu_sample(&logits_1v, step_hist, sampling, None)?
            .reshape(&[1])?
            .astype(rumlx_mlx::Dtype::UInt32)?;
        return Ok((tok, crate::traits::GenericDraftDensity::Greedy));
    }

    let res = rumlx_mlx::kernels::gpu_sample_with_density(&logits_1v, step_hist, sampling, rng_key)?;
    let tok = res.tokens.reshape(&[1])?.astype(rumlx_mlx::Dtype::UInt32)?;
    let dens = if let (Some(ids), Some(ld)) = (res.topk_ids, res.topk_log_density) {
        crate::traits::GenericDraftDensity::TopK {
            ids,
            log_density: ld,
        }
    } else if let Some(full_ld) = res.full_log_density {
        crate::traits::GenericDraftDensity::Full {
            log_density: full_ld,
        }
    } else {
        return Err(rumlx_mlx::MlxError::InvalidArg(
            "gpu_sample_with_density returned neither topk nor full_log_density for temperature > 0.0"
                .into(),
        ));
    };
    Ok((tok, dens))
}
