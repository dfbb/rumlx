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
