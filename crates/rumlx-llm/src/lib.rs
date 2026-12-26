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
    DEFAULT_VISION_CACHE_SSD_BYTES, DeltaNetSidecarDtype, DeltaNetSnap, GenericPrefixCachePool,
    HybridRecurrentSidecar, IndexerBlockSlice, KvBlockSlice, MtpSnap, PREFIX_BLOCK_SIZE,
    PagedPrefixMatch, PagedSsdCacheStore, PleLayerSnap, PrefixCachePool,
    PrefixCacheStats, QsaIndexerSnap, Qwen4BoundarySnapshot,
    StandardKvLlmCache, StandardKvPrefixSnapshot, VisionCacheStats, VisionFeatureCache,
    array_all_finite, compute_paged_block_hashes, model_cache_identity,
};
pub use rumlx_core::DEFAULT_TEXT_MAX_CONTEXT;
pub use config::{
    BASE_ACTIVATION_SCRATCH_BYTES, DEEPSEEK_V41_FLASH_MAX_DISK_BYTES,
    DEEPSEEK_V41_FLASH_MAX_HIDDEN_SIZE, DEEPSEEK_V41_FLASH_MAX_LAYERS,
    DEEPSEEK_V41_FLASH_MAX_MOE_PARAMS, DEEPSEEK_V41_FLASH_MAX_UNQUANTIZED_BYTES,
    DEFAULT_UNBOUNDED_PREFIX_CACHE_BYTES, DELTANET_STATE_PER_SLOT_BYTES, DFlash2Config, EosTokenId,
    HOST_OVERHEAD_BYTES, INDEXER_BYTES_PER_TOKEN, KvQuantFormat, LayerType, LlmEffectiveParams,
    LlmFactory, LlmModelGeometry, LlmWeightBreakdown, MtpConfig, PleMode, PreprocessorConfig,
    Qwen4MoeConfig, Qwen4TextConfig, Qwen4VisionConfig, ResolvedPleMode, RopeParameters,
    RuntimeMemoryPlan, activation_scratch_bytes_for_resident, deltanet_state_bytes_for_config,
    estimate_kv_and_runtime_workspace_bytes,
    estimate_kv_and_runtime_workspace_bytes_for_breakdown, indexer_bytes_per_token_for_config,
    kv_bytes_per_token, kv_bytes_per_token_for_config, kv_bytes_per_token_for_format,
    per_token_kv_indexer_bytes, per_token_kv_indexer_bytes_for_config, plan_runtime_memory_caps,
    plan_runtime_memory_caps_for_breakdown, plan_runtime_memory_caps_for_config,
    should_quantize_kv_layer, validate_deepseek_v41_flash_config_json,
    validate_deepseek_v41_flash_path,
};
pub use models::deepseek_v41::{
    DEEPSEEK_ENGRAM_SSD_CACHE_MAX_BYTES, DeepSeekEngramHasher, DeepSeekEngramLayer,
    DeepSeekEngramTable, DeepSeekEngramTableManifest, DeepSeekSsdEngramTable, DeepSeekV41Attention,
    DeepSeekV41Block, DeepSeekV41Cache, DeepSeekV41Compressor, DeepSeekV41Config,
    DeepSeekV41FlashModel, DeepSeekV41Gate, DeepSeekV41GraphNodeIds, DeepSeekV41Indexer,
    DeepSeekV41LayerCache, DeepSeekV41LayerVerifyState, DeepSeekV41MoE, DeepSeekV41RoutedExperts,
    DeepSeekV41SharedAttnState, DeepSeekV41SharedExpert, DeepSeekV41VerifyStash, NumpyPcg64,
    apply_rope_v41, build_deepseek_compressed_token_map,
    build_deepseek_compressed_token_map_from_pieces, build_deepseek_v41_graph_spec,
    clamped_swiglu_v41, compute_deepseek_v41_rope_freqs, dense_embedding, dense_linear,
    extract_wo_a_weight_3d, hc_mixes_v41, hc_post_v41, hc_pre_v41,
    normalize_deepseek_engram_token, quantized_embedding, quantized_linear, rms_norm_v41,
    sinkhorn_knopp_mhc,
};
pub use models::gemma4::{
    Gemma4AudioConfig, Gemma4AudioEncoder, Gemma4Cache, Gemma4Config, Gemma4GraphNodeIds,
    Gemma4LayerCache, Gemma4Model, Gemma4SlidingRingCache, Gemma4VisionConfig, Gemma4VisionEncoder,
    build_gemma4_graph_spec, gemma4_audio_encoder_rows, gemma4_compact_audio_rows,
};
pub use models::glm4_moe::{
    Glm4MoeCheckpointAuditReport, Glm4MoeConfig, Glm4MoeGraphNodeIds, Glm4MoeModel,
    build_glm4_moe_graph_spec, noaux_tc_route_f32, resolve_glm4_moe_dir,
    validate_glm4_moe_checkpoint_layout,
};
pub use models::inkling2::{
    Inkling2Cache, Inkling2CheckpointAuditReport, Inkling2Config, Inkling2GgufKeyMap,
    Inkling2LoopConfig, Inkling2Model, Inkling2TextConfig, Inkling2VisionConfig,
    Inkling2VisionTower, build_inkling2_graph_spec, preprocess_inkling2_image_bytes,
    validate_inkling2_checkpoint_layout,
};
pub use models::inkling_small::{
    InklingSmallCache, InklingSmallConfig, InklingSmallModel, InklingSmallMtp,
    InklingSmallMtpConfig, InklingSmallMtpState, InklingSmallQuantMeta, InklingSmallTextConfig,
    InklingSmallVisionConfig, InklingSmallVisionTower, build_inkling_small_graph_spec,
    load_hf_quant_config_fallback, shared_experts_to_dense_tensor,
};
pub use models::{
    LLM_FAMILIES, LlmFamilyDescriptor, family_descriptor, is_supported_llm_arch, load_llm_model,
    plan_runtime_memory_caps_for_entry,
};
pub use models::qwen35::{
    Qwen35Attention, Qwen35Cache, Qwen35Config, Qwen35DeltaNet, Qwen35GraphNodeIds,
    Qwen35LayerCache, Qwen35Linear, Qwen35Model, Qwen35MtpHiddenVariant, Qwen35MtpModule,
    Qwen35MtpState, Qwen35Rope, Qwen35VisionConfig, Qwen35VisionTower, Qwen35YarnParams,
    build_qwen35_graph_spec, compute_yarn_rope_freqs, dequantize_qwen38_block_fp8,
    split_qwen3_next_qkvz_ba, try_split_qwen3_next_projections_at_load,
};
pub use qwen4::Qwen4ChatAdapter;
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
    GenerationSummary, LightningMtpCoordinator, LightningMtpVerifyOutput,
    LightningMtpVerifyRequest, LlmEngine, PendingMtpCatchup, Qwen4SpeculativeWindow,
    SamplingParams, StopSequenceMatcher, commit_accepted_path, gpu_sample_from_logits,
    max_speculative_batch_size,
};
pub use server::{build_llm_router, run_worker};
pub use speculative::{
    BatchPolicy, CoarseDraftHead, CoarseRescoreOutput, CoarseStochasticSample,
    DEFAULT_CAUSAL_DFLASH2_BLOCK, DFlashPredraft, DFlashRingCache, DFlashRingUpdate,
    DFlashTurboDraft, DFlashTurboSession, DSPARK_WEIGHTS_FILENAME, DSparkContextRing,
    DSparkSession, DeepSeekV41DSparkAttention, DeepSeekV41DSparkConfidenceHead,
    DeepSeekV41DSparkConfig, DeepSeekV41DSparkDrafter, DeepSeekV41DSparkMarkovHead,
    DeepSeekV41DSparkStage, DeepSeekV41DSparkState, DraftVocabSelection, DraftVocabulary,
    Gemma4AssistantConfig, Gemma4AssistantDrafter, Gemma4AssistantLayer, Gemma4AssistantState,
    Gemma4Rope, Gemma4SharedKvBank, Gemma4SharedKvSlice, Inkling2DSparkConfig,
    Inkling2DSparkDrafter, MAX_COPY, NARROW_COPY, ParkMemory, build_draft_step_history,
    coarse_rescore_quantized_dispatch_count, compute_proportional_rope_freqs,
    reset_coarse_rescore_quantized_dispatch_count, sample_generic_draft_step,
};
pub use tokenizer::{
    ChatMessage, ChatOptions, ChatPart, ChatRole, ChatToolCall, DEEPSEEK_V41_ASSISTANT_TOKEN,
    DEEPSEEK_V41_BOS_TOKEN, DEEPSEEK_V41_DEFAULT_EOS_ID, DEEPSEEK_V41_DEFAULT_IMAGE_TOKEN_ID,
    DEEPSEEK_V41_DSML_TOKEN, DEEPSEEK_V41_EOS_TOKEN, DEEPSEEK_V41_IMAGE_PLACEHOLDER,
    DEEPSEEK_V41_SYSTEM_TOKEN, DEEPSEEK_V41_TOOL_CALLS_END, DEEPSEEK_V41_TOOL_CALLS_START,
    DEEPSEEK_V41_USER_TOKEN, DeepSeekV41ChatAdapter, DeepSeekV41ResponseParser,
    GEMMA4_CHANNEL_CLOSE, GEMMA4_CHANNEL_OPEN, GEMMA4_DEFAULT_BOS_ID, GEMMA4_DEFAULT_EOS_ID,
    GEMMA4_DEFAULT_TURN_END_ID, Gemma4ChatAdapter, Gemma4ResponseParser,
    HY_V3_BOS_ID, HY_V3_EOS_ID, HyV3ChatAdapter, HyV3ResponseParser, HyV3TemplateVariant,
    INKLING2_EOS_ID, INKLING2_IMAGE_PAD_ID, INKLING2_PAD_ID, IncrementalTokenDecoder,
    Inkling2ChatAdapter, Inkling2ResponseParser, ParsedToolCall, QWEN35_DEFAULT_ENDOFTEXT_ID,
    QWEN35_DEFAULT_IM_END_ID, Qwen4ChatEncoder, Qwen4Tokenizer, Qwen35ChatAdapter,
    Qwen35ResponseParser, ReasoningEffort, StreamingDelta, StreamingResponseParser, TiktokenBpe,
    ToolDefinition, detect_hy_v3_variant, detect_hy_v3_variant_from_metadata,
    parse_deepseek_v41_dsml_tool_calls, strip_gemma4_prior_assistant_markup,
};
pub use traits::{
    ChatResponseParser, GenericDraftDensity, GenericDraftOutput, HiddenTap, HiddenTapKind,
    LlmCache, LlmForwardOutput, LlmModel, LlmModelInfo, ModelChatAdapter, PlainTextResponseParser,
    PrefixSnapshot, SpeculativeCapability, SpeculativeDraftState, VerifyTree,
};
