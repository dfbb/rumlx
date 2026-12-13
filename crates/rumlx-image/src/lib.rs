//! Native Apple Silicon MLX image generation engine (`rumlx-image`, port `9002`)
//! implementing `Qwen-Image-2.1` / `Qwen-Image-2.1-Turbo`.
//!
//! Key capabilities aligned with `3rd/mflux/src/mflux/models/qwen21/`:
//! - Unquantized BF16 `Qwen3-VL-8B` text encoder (`skip_quantization = true`) with
//!   hardware-adaptive residency (`Resident` ≥48 GB, `UnloadAfterEncode` 32–36 GB,
//!   `SsdLayerStream` ≤24 GB) and prompt embedding LRU cache.
//! - 32-layer `QwenImage21Transformer2DModel` (`causal_condition = true`, 3-axis RoPE
//!   `[16, 56, 56]`) with lazy per-layer in-place MLX affine quantization (`-q 4/-q 8`)
//!   and step-independent text-prefix K/V caching.
//! - `FlowMatchEulerDiscreteScheduler` aligned with `qwen21_scheduler.py:94-106`.
//! - `AutoencoderKLQwenImage21` residual VAE with low-memory row-strip decoding and PNG I/O.

pub mod config;
pub mod pipeline;
pub mod scheduler;
pub mod server;
pub mod text_encoder;
pub mod transformer;
pub mod vae;

pub use config::{
    GRAPH_NODE_TEXT_ENCODER, GRAPH_NODE_TRANSFORMER_FIRST, ImageBudgetPlan, ImageError,
    ImageFactory, ImageRuntimeOptions, ModelIndexConfig, QuantizeOption, QwenImage21Config,
    SchedulerConfig, TextEncoderConfig, TextEncoderPolicy, TransformerConfig, VaeConfig,
    build_image_graph_spec, estimate_image_workspace_bytes, normalize_image_dimension,
    select_text_encoder_policy_for_ram,
};
pub use pipeline::{GenerateImageParams, GeneratedImageResult, QwenImage21Pipeline};
pub use scheduler::{
    FlowMatchEulerDiscreteScheduler, QWEN21_TURBO_SAMPLE_SIGMAS, interpolate_sample_sigmas,
};
pub use server::{
    ImageAdmissionLimits, ImageBackend, ImageGenerationDefaults, ImageGenerationRequest,
    PipelineImageBackend, build_image_router, build_image_router_with_limits, run_worker,
};
pub use text_encoder::{
    CachedPromptEmbedding, PromptEmbeddingCache, QWEN21_MAX_PROMPT_TOKENS, QWEN21_SYSTEM_PREFIX,
    QWEN21_SYSTEM_PROMPT, Qwen21TextEncoder, format_qwen21_prompt,
};
pub use transformer::{Qwen21Rope, QwenImage21Transformer, apply_qwen21_rope};
pub use vae::{
    AutoencoderKLQwenImage21, decode_image_bytes_to_rgb_tensor, encode_rgb_tensor_to_png,
};
