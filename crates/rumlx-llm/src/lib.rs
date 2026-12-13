//! `rumlx-llm`: Pure-Rust Apple Silicon MLX text/multimodal LLM engine (`:9001`)
//! targeting `Qwen4-35B-A3B-Uncensored-oQ6e-mtp`.
//!
//! Public integration contract (Wave 4 `rumlx-cli`):
//! - [`LlmFactory`] implementing [`rumlx_core::ModelFactory`]
//! - [`run_worker`] initializing embedded `mlx.metallib` and serving OpenAI + observability routes
//! - [`build_llm_router`] mounting `POST /v1/chat/completions` + [`rumlx_server::build_base_router`]

pub mod cache;
pub mod config;
pub mod qwen4;
pub mod scheduler;
pub mod server;
pub mod tokenizer;

pub use cache::{
    DeltaNetSnap, MtpSnap, PREFIX_BLOCK_SIZE, PleLayerSnap, PrefixCachePool, PrefixCacheStats,
    QsaIndexerSnap, Qwen4BoundarySnapshot, Qwen4SpeculativeWindow,
};
pub use config::{
    BASE_ACTIVATION_SCRATCH_BYTES, DELTANET_STATE_PER_SLOT_BYTES, DFlash2Config, EosTokenId,
    HOST_OVERHEAD_BYTES, INDEXER_BYTES_PER_TOKEN, LayerType, LlmEffectiveParams, LlmFactory,
    LlmWeightBreakdown, MtpConfig, PleMode, PreprocessorConfig, Qwen4MoeConfig, Qwen4TextConfig,
    Qwen4VisionConfig, ResolvedPleMode, RopeParameters, RuntimeMemoryPlan, kv_bytes_per_token,
    per_token_kv_indexer_bytes, plan_runtime_memory_caps,
};
pub use qwen4::dflash::DFlash2DraftModel;
pub use qwen4::hc::{GatedResidual, expand_streams, inject_residual};
pub use qwen4::model::{
    AttentionBlock, DecoderLayer, DeltaNetLayerCache, ForwardOutput, LayerCache, LogitsMode,
    Qwen4Cache, Qwen4GraphNodeIds, Qwen4Model, build_qwen4_graph_spec,
};
pub use qwen4::mtp::{MtpStep0Snapshot, Qwen4MtpLayer, Qwen4MtpModule};
pub use qwen4::ple::{
    InRamShardedEmbedding, NgramEmbeddingBackend, PleCache, PleConfig, PleSpeculativeSnapshot,
    Qwen4PleLayer, SsdShardedEmbedding,
};
pub use qwen4::qsa::{
    QsaAttention, QsaCache, QsaIndexer, QsaIndexerCache, QsaIndexerSpeculativeSnapshot,
    QsaKvStorage, QsaRopeInput, QsaSelection,
};
pub use qwen4::vision::{MRopePrefillData, PreprocessedImage, Qwen4VisionTower};
pub use scheduler::{
    ChatGenerationRequest, GenerationEvent, GenerationSummary, LlmEngine, SamplingParams,
};
pub use server::{build_llm_router, run_worker};
pub use tokenizer::{
    ChatMessage, ChatOptions, ChatPart, ChatRole, IncrementalTokenDecoder, ParsedToolCall,
    Qwen4ChatEncoder, Qwen4Tokenizer, ReasoningEffort, StreamingDelta, StreamingResponseParser,
    TiktokenBpe, ToolDefinition,
};
