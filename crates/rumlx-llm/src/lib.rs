//! `rumlx-llm`: Pure-Rust Apple Silicon MLX text/multimodal LLM engine (`:9001`)
//! targeting `Qwen4-35B-A3B-Uncensored-oQ6e-mtp`.
//!
//! Public integration contract (Wave 4 `rumlx-cli`):
//! - [`LlmFactory`] implementing [`rumlx_core::ModelFactory`]
//! - [`run_worker`] initializing embedded `mlx.metallib` and serving OpenAI + observability routes
//! - [`build_llm_router`] mounting `POST /v1/chat/completions`, `POST /api/cancel/{request_id}`,
//!   + [`rumlx_server::build_base_router`]

pub mod cache;
pub mod config;
pub mod models;
pub mod qwen4;
pub mod scheduler;
pub mod server;
pub mod speculative;
pub mod tokenizer;
pub mod traits;

pub use cache::{
    BlockPagedPrefixCache, CacheBlock, CachedVisionFeatures, CompressedDeltaNetSnap,
    DEFAULT_VISION_CACHE_MAX_ENTRIES, DEFAULT_VISION_CACHE_RAM_BYTES,
    DEFAULT_VISION_CACHE_SSD_BYTES, DeltaNetSidecarDtype, DeltaNetSnap, HybridRecurrentSidecar,
    IndexerBlockSlice, KvBlockSlice, MtpSnap, PREFIX_BLOCK_SIZE, PagedPrefixMatch,
    PagedSsdCacheStore, PendingMtpCatchup, PleLayerSnap, PrefixCachePool, PrefixCacheStats,
    QsaIndexerSnap, Qwen4BoundarySnapshot, Qwen4SpeculativeWindow, StandardKvLlmCache,
    VisionCacheStats, VisionFeatureCache, array_all_finite, compute_paged_block_hashes,
};
pub use config::{
    BASE_ACTIVATION_SCRATCH_BYTES, DEFAULT_UNBOUNDED_PREFIX_CACHE_BYTES,
    DELTANET_STATE_PER_SLOT_BYTES, DFlash2Config, EosTokenId, HOST_OVERHEAD_BYTES,
    INDEXER_BYTES_PER_TOKEN, KvQuantFormat, LayerType, LlmEffectiveParams, LlmFactory,
    LlmModelGeometry, LlmWeightBreakdown, MtpConfig, PleMode, PreprocessorConfig, Qwen4MoeConfig,
    Qwen4TextConfig, Qwen4VisionConfig, ResolvedPleMode, RopeParameters, RuntimeMemoryPlan,
    activation_scratch_bytes_for_resident, deltanet_state_bytes_for_config,
    estimate_kv_and_runtime_workspace_bytes,
    estimate_kv_and_runtime_workspace_bytes_for_breakdown, indexer_bytes_per_token_for_config,
    kv_bytes_per_token, kv_bytes_per_token_for_config, kv_bytes_per_token_for_format,
    per_token_kv_indexer_bytes, per_token_kv_indexer_bytes_for_config, plan_runtime_memory_caps,
    plan_runtime_memory_caps_for_config, should_quantize_kv_layer,
};
pub use models::load_llm_model;
pub use qwen4::dflash::{
    CandidateSelector, DFlash2DraftModel, DFlashConfidenceSizer, DFlashSelectedPosition,
    GroupedDynamicCausalConv,
};
pub use qwen4::hc::{GatedResidual, expand_streams, inject_residual};
pub use qwen4::model::{
    AttentionBlock, BatchLayerCache, BatchQsaCache, BatchQwen4Cache, DecoderLayer,
    DeltaNetLayerCache, ForwardOutput, LayerCache, LogitsMode, Qwen4Cache, Qwen4GraphNodeIds,
    Qwen4Model, build_qwen4_graph_spec, permute_qwen4exp_gdn_v_heads_grouped,
};
pub use qwen4::mtp::{MtpStep0Snapshot, Qwen4MtpLayer, Qwen4MtpModule};
pub use qwen4::ple::{
    InRamShardedEmbedding, NgramEmbeddingBackend, PLE_ROW_CACHE_MAX_BYTES, PleCache, PleConfig,
    PleGpuGatherOutput, PleSpeculativeSnapshot, Qwen4PleLayer, SsdPleRowCache, SsdShardedEmbedding,
    gpu_hash_and_gather_16head, ple_gpu_hash_gather_dispatch_count,
    reset_ple_gpu_hash_gather_dispatch_count,
};
pub use qwen4::qsa::{
    QsaAttention, QsaCache, QsaIndexer, QsaIndexerCache, QsaIndexerProjection,
    QsaIndexerSpeculativeSnapshot, QsaKvStorage, QsaRopeInput, QsaSelection,
};
pub use qwen4::vision::{MRopePrefillData, PreprocessedImage, Qwen4VisionTower};
pub use scheduler::{
    ChatGenerationRequest, ContextCopy, DecodeFairnessGate, DepthController, GenerationEvent,
    GenerationSummary, LlmEngine, SamplingParams, StopSequenceMatcher, gpu_sample_from_logits,
};
pub use server::{build_llm_router, run_worker};
pub use speculative::{
    BatchPolicy, CoarseDraftHead, CoarseRescoreOutput, CoarseStochasticSample,
    DEFAULT_CAUSAL_DFLASH2_BLOCK, DFlashPredraft, DFlashRingCache, DFlashRingUpdate,
    DFlashTurboDraft, DFlashTurboSession, DraftVocabSelection, DraftVocabulary,
    LightningMtpCoordinator, LightningMtpVerifyOutput, LightningMtpVerifyRequest, MAX_COPY,
    NARROW_COPY, ParkMemory, coarse_rescore_quantized_dispatch_count, commit_accepted_path,
    max_speculative_batch_size, reset_coarse_rescore_quantized_dispatch_count,
};
pub use tokenizer::{
    ChatMessage, ChatOptions, ChatPart, ChatRole, ChatToolCall, IncrementalTokenDecoder,
    ParsedToolCall, Qwen4ChatEncoder, Qwen4Tokenizer, ReasoningEffort, StreamingDelta,
    StreamingResponseParser, TiktokenBpe, ToolDefinition,
};
pub use traits::{
    ChatResponseParser, HiddenTap, HiddenTapKind, LlmCache, LlmForwardOutput, LlmModel,
    LlmModelInfo, ModelChatAdapter, PlainTextResponseParser, Qwen4ChatAdapter,
    SpeculativeCapability, VerifyTree,
};
