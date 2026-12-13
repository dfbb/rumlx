//! Safe, ergonomic Apple Silicon MLX runtime, tensor operations, custom Metal
//! kernels, mmap safetensors loader, and parameterized shared neural-network
//! building blocks for `rumlx` (LLM, Image, TTS, and ASR workers).

pub mod array;
pub mod error;
pub mod fast;
pub mod kernels;
pub mod metallib;
pub mod nn;
pub mod ops;
pub mod quant;
pub mod runtime;

pub use array::{
    Dtype, MetalDeviceInfoSummary, MlxArray, Stream, async_eval, clear_cache,
    device_recommended_max_working_set_size, eval, get_active_memory, get_cache_memory,
    get_peak_memory, metal_device_info, reset_peak_memory, set_cache_limit, set_memory_limit,
    set_wired_limit,
};
pub use error::MlxError;
pub use fast::{MetalKernel, TemplateArg};
pub use kernels::{
    DELTANET_STEP_METAL_SOURCE, fused_gated_delta_step, fused_gated_delta_step_with_trace,
    gated_delta_recurrence_ops,
};
pub use metallib::{
    current_metallib_path, default_metallib_cache_dir, embedded_metallib_sha256,
    extract_embedded_metallib_to, init_embedded_mlx_runtime, is_nax_available, metal_is_available,
};
pub use nn::{
    ArraysCache, DeltaNetCache, DeltaNetSpeculativeSnapshot, Embedding, GatedDeltaNetConfig,
    GatedDeltaNetLayer, KvCache, LayerNorm, Linear, MaybeQuantizedEmbedding, MaybeQuantizedLinear,
    MoeLayer, MoeOutput, OutputGateAct, QuantizedEmbedding, QuantizedKvCache, QuantizedLinear,
    QuantizedTensor, RmsNorm, RmsNormConfig, RmsNormGated, SharedMlp, SwitchGlu, SwitchLinear,
    normalize_conv1d_weight,
};
pub use quant::{LinearWeightKind, QuantConfig, QuantMode, SafetensorsLoader, TensorMeta};
pub use runtime::{GpuJob, MlxGpuExecutor, probe_hardware_profile};
