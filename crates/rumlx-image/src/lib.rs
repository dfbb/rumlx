//! Native Apple Silicon MLX image generation engine (`rumlx-image`, port `9002`)
//! implementing `Qwen-Image-2.1` / `Qwen-Image-2.1-Turbo`.
//!
//! Key capabilities aligned with `3rd/mflux/src/mflux/models/qwen21/` and `3rd/OminiX-MLX`:
//! - Unquantized BF16 `Qwen3-VL-8B` text encoder (`skip_quantization = true`) with
//!   hardware-adaptive residency (`Resident` ≥48 GB, `UnloadAfterEncode` 32–36 GB,
//!   `SsdLayerStream` ≤24 GB), background SSD prefetch + `async_eval` overlap, single-pass
//!   `batch=2` CFG streaming, configurable `apply_final_norm`, and prompt embedding LRU cache.
//! - 32-layer `QwenImage21Transformer2DModel` (`causal_condition = true`, 3-axis RoPE
//!   `[16, 56, 56]` GPU LUT + geometry cache) with packed QKV & Gate-Up GEMMs, custom Metal
//!   `fused_qk_norm_rope` & `fused_swiglu`, `CompiledFn` graph compilation, precomputed
//!   full-schedule AdaLN modulations, padding mask + `batch=2` merged CFG, `ComputePrecision`
//!   (`BF16`/`FP16`/`F32`), FBCache/TeaCache `StepCache`, offline LoRA baking, and lazy
//!   per-layer in-place MLX affine quantization (`Q4`/`Q6`/`Q8`/`BF16`/`Auto`).
//! - `FlowMatchEulerDiscreteScheduler` with unclamped Base `mu` extrapolation, compiled Euler
//!   step, and `cfg_end` truncation.
//! - `AutoencoderKLQwenImage21` residual VAE with unified load-time weight/compute dtype
//!   (eliminating hot-path BF16->F32 casts), row-strip low-memory decoding, cosine-blended
//!   tiled encoding, GPU-side `UInt8` RGB & RGBA PNG output, EXIF orientation correction, and
//!   alpha white-background compositing.

pub mod config;
pub mod lora;
pub mod pipeline;
pub mod scheduler;
pub mod server;
pub mod step_cache;
pub mod text_encoder;
pub mod transformer;
pub mod vae;

pub use config::{
    ComputePrecision, GRAPH_NODE_TEXT_ENCODER, GRAPH_NODE_TRANSFORMER_FIRST, ImageBudgetPlan,
    ImageError, ImageFactory, ImageRuntimeOptions, ModelIndexConfig, QWEN21_TURBO_DEFAULT_STEPS,
    QWEN21_TURBO_FAST_STEPS, QuantizeOption, QwenImage21Config, SchedulerConfig, TextEncoderConfig,
    TextEncoderPolicy, TransformerConfig, TurboGuidancePolicy, VaeConfig, build_image_graph_spec,
    estimate_image_workspace_bytes, normalize_image_dimension, select_text_encoder_policy_for_ram,
};
pub use lora::{LoraBank, LoraSpec, bake_lora_into_linear, compute_lora_delta_f32};
pub use pipeline::{
    GenerateImageParams, GeneratedImageResult, QwenImage21Pipeline, resolve_cfg_negative_prompt,
};
pub use scheduler::{
    FlowMatchEulerDiscreteScheduler, QWEN21_TURBO_SAMPLE_SIGMAS, cfg_end_cutoff,
    interpolate_sample_sigmas,
};
pub use server::{
    ImageAdmissionLimits, ImageBackend, ImageGenerationDefaults, ImageGenerationRequest,
    PipelineImageBackend, build_image_router, build_image_router_with_limits, run_worker,
};
pub use step_cache::{
    DEFAULT_FBCACHE_THRESHOLD, FirstBlockStepCache, STEP_CACHE_AUTO_MIN_STEPS, StepCachePolicy,
    TEACACHE_MIN_STEPS, TEACACHE_PROTECTED_FRACTION, TeaStepCache,
};
pub use text_encoder::{
    CachedPromptEmbedding, EncodedPromptPair, PromptEmbeddingCache, QWEN21_MAX_PROMPT_TOKENS,
    QWEN21_SYSTEM_PREFIX, QWEN21_SYSTEM_PROMPT, Qwen21TextEncoder, build_causal_padding_mask_f32,
    format_qwen21_prompt,
};
pub use transformer::{
    PreparedCfgBatch, PreparedStepModulation, Qwen21Rope, QwenImage21Transformer,
    apply_qwen21_rope, gated_residual,
};
pub use vae::{
    AutoencoderKLQwenImage21, VAE_ENCODE_TILE_OVERLAP, VAE_ENCODE_TILE_SIZE,
    composite_alpha_over_white, decode_image_bytes_to_rgb_tensor,
    decode_image_bytes_to_rgba_tensor, decode_oriented_image, encode_image_tensor_to_png,
    encode_nhwc_tiled, encode_rgb_tensor_to_png, encode_rgba_tensor_to_png,
    quantize_image_tensor_to_u8, vae_conv_norm_smoke_step,
};
