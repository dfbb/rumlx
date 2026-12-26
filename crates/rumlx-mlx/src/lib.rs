//! Safe, ergonomic Apple Silicon MLX runtime, tensor operations, custom Metal
//! kernels, mmap safetensors loader, and parameterized shared neural-network
//! building blocks for `rumlx` (LLM, Image, TTS, and ASR workers).

pub mod array;
pub mod compile;
pub mod error;
pub mod fast;
pub mod gguf;
mod gguf_tables;
pub mod kernels;
pub mod metallib;
pub mod nn;
pub mod ops;
pub mod oqh;
pub(crate) mod primitives;
pub mod quant;
pub mod runtime;
pub mod telemetry;

pub use array::{
    Dtype, MetalDeviceInfoSummary, MlxArray, QuantMode, Stream, active_memory, async_eval,
    cache_memory, clear_cache, device_recommended_max_working_set_size, eval, eval_with_retry,
    get_active_memory, get_cache_memory, get_peak_memory, metal_device_info, peak_memory,
    reset_peak_memory, safe_clear_cache, safe_clear_cache_on, set_cache_limit,
    set_chunk_memory_limit, set_memory_limit, set_wired_limit, synchronize_default_gpu_stream,
};
pub use compile::{
    CompileMode, CompiledFn, clear_compile_cache, disable_compile, enable_compile,
    set_compile_mode,
};
pub use error::MlxError;
pub use fast::{MetalKernel, TemplateArg};
pub use gguf::{
    GgufArchive, GgufEmbedding, GgufExperts, GgufLinear, GgufLoadedTensor, GgufOneExpertViews,
    GgufQuantFormat, GgufRawEmbedTable, GgufSsdTableHandle, GgufStagingStats, GgufTensorClass,
    GgufTiledVHeadRowOrder, MAX_GGUF_STAGING_BYTES,
};
// Minimal root re-exports retained solely for out-of-scope crates (`rumlx-asr`, `rumlx-image`).
// All other kernel operations live exclusively under `rumlx_mlx::kernels` (the Kernel Catalog).
pub use kernels::{
    fused_qk_norm_rope, fused_qk_norm_rope_ex, fused_residual_rmsnorm, fused_swiglu,
};
pub use oqh::{
    OqhLinear, OqhProducerFusion, OqhScaleKind, OqhSwitchLinear, TrellisExpertStack,
    TrellisExperts, TrellisFoldedMoE, TrellisLinear,
};
pub use metallib::{
    MLX_METALLIB_BYTES, MetallibArtifact, MetallibInventory, RUMLX_MLX_BASE_METALLIB_BYTES,
    RUMLX_MLX_NAX_METALLIB_BYTES, current_metallib_path, default_metallib_cache_dir,
    embedded_metallib_sha256, embedded_mlx_base_metallib_sha256, embedded_mlx_nax_metallib_sha256,
    ensure_all_metallibs_loaded, extract_all_metallibs_to, extract_embedded_metallib_to,
    has_nax_jit_consecutive, init_embedded_mlx_runtime, is_nax_available, metal_is_available,
};
pub use nn::{
    ArraysCache, BatchKvCache, DeltaNetCache, DeltaNetDeferredVerify, DeltaNetPendingReplay,
    DeltaNetSpeculativeSnapshot, Embedding, GatedDeltaNetConfig, GatedDeltaNetLayer,
    GdnStepOptions, GgufSwitchLinear, KvCache, KvQuantFormat, LayerNorm, Linear,
    MaybeQuantizedEmbedding, MaybeQuantizedLinear, MoeLayer, MoeOffloadBudgetPlan, MoeOutput,
    NVFP4_KV_LAYOUT_VERSION, Nvfp4KvCache, Nvfp4Tensor, OffloadExpertSource, OffloadSwitchLinear,
    OffloadSwitchLinearStats, OneExpertQuantViews, OutputGateAct, QuantizedEmbedding,
    QuantizedKvCache, QuantizedLinear, QuantizedTensor, RmsNorm, RmsNormConfig, RmsNormGated,
    RotatingKvCache, SharedMlp, StaticPrefixKvCache, SwitchGlu, SwitchLinear, TrellisMoE,
    ladder_capacity, normalize_conv1d_weight, simulate_moe_offload_budget,
};
pub use quant::{LinearWeightKind, QuantConfig, SafetensorsLoader, TensorMeta};
pub use runtime::{
    GpuJob, MlxGpuExecutor, bootstrap_mlx_worker, has_metal4_nax, probe_hardware_profile,
    recommended_safe_wired_limit,
};
