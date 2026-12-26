//! Native macOS Metal 4 NAX + M1–M4 MPS runtime, SSD block streamer, and
//! `AVFoundation` (`AVAssetWriter` / VideoToolbox H.264 / AudioToolbox AAC) MP4 muxer
//! for `rumlx`.
//!
//! Zero Swift toolchain and zero `ffmpeg` dependencies. Two independent embedded
//! metallibs are compiled at build time:
//! - [`BASE_METALLIB_BYTES`] (`rumlx_base.metallib`, `-std=metal3.1`, macOS 15.0+):
//!   always loaded across M1–M6 Apple Silicon Macs.
//! - [`NAX_METALLIB_BYTES`] (`rumlx_nax.metallib`, `-std=metal4.0`, macOS 26.0+):
//!   loaded at runtime **only** when [`MetalDeviceInfo::has_metal4_nax`] is `true`.

pub mod buffer;
pub mod device;
pub mod kernels;
pub mod media;
pub mod streaming;

use rumlx_core::CoreError;
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Embedded universal Metal 3.1 shader library (`rumlx_base.metallib`).
pub const BASE_METALLIB_BYTES: &[u8] = include_bytes!(env!("RUMLX_BASE_METALLIB_PATH"));

/// Embedded Metal 4.0 NAX shader library (`rumlx_nax.metallib`).
/// Loaded only when `MetalDeviceInfo::has_metal4_nax == true`.
pub const NAX_METALLIB_BYTES: &[u8] = include_bytes!(env!("RUMLX_NAX_METALLIB_PATH"));

/// Embedded Metal 4.0 register-fragment (`rumlx_nax::mma`) source compiled online via
/// `newLibraryWithSource:` with `MTLMathModeSafe` and probed `RUMLX_FRAG_PAIRS` (M1–M4 vs M5/M6).
pub const NAX_REG_SOURCE: &str = include_str!(env!("RUMLX_NAX_REG_SOURCE_PATH"));

/// SHA-256 hex digest of the embedded `rumlx_base.metallib`.
pub fn base_metallib_sha256() -> String {
    hex::encode(Sha256::digest(BASE_METALLIB_BYTES))
}

/// SHA-256 hex digest of the embedded `rumlx_nax.metallib`.
pub fn nax_metallib_sha256() -> String {
    hex::encode(Sha256::digest(NAX_METALLIB_BYTES))
}

/// Unified error type for `rumlx-metal`.
#[derive(Debug, Error)]
pub enum MetalError {
    #[error("Metal device unavailable or unsupported: {0}")]
    Device(String),

    #[error("Metal 4 NAX is not supported on this GPU ({0})")]
    NaxUnsupported(String),

    #[error("Metal buffer allocation or bounds error: {0}")]
    Buffer(String),

    #[error("Metal kernel dispatch or execution failed: {0}")]
    Kernel(String),

    #[error("invalid tensor shape or parameter: {0}")]
    InvalidShape(String),

    #[error("SSD weight streaming error: {0}")]
    Streaming(String),

    #[error("AVAssetWriter media error: {0}")]
    Media(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

impl From<MetalError> for CoreError {
    fn from(err: MetalError) -> Self {
        CoreError::System(err.to_string())
    }
}

pub use buffer::{
    BufferPoolStats, MetalBuffer, MetalBufferPool, PooledMetalBuffer, PurgeableState, StorageMode,
};
pub use device::{
    FragmentLayout, HostHardwareProbe, KernelBinding, MetalCommandStream, MetalContext,
    MetalDeviceInfo, MpsGemmDtype, PipelineHandle, probe_hardware_profile, probe_host_hardware,
    probe_metal_device,
};
pub use kernels::{
    BufferSlice, Conv2dConfig, Conv3dConfig, DEFAULT_HADAMARD_SEED, GateResAdalnConfig,
    GemmEpilogue, GemmOutputDtype, HadamardInputDtype, HadamardQuantMode, QuantizedWeightI4,
    QuantizedWeightI8, VSA_CUBE, VSA_TILE, VsaAttentionDtype, VsaScratch, VsaTilePlan, W8A8NaxTile,
    audio_add_scaled_f32, audio_alias_free_snake_f32, audio_causal_conv1d_im2col_f32,
    audio_clip_f32, audio_conv_transpose1d_col2im_f32, audio_snake_beta_f32, bf16_vae_ops,
    cast_bf16_to_f16, cast_bf16_to_f16_offset, cast_bf16_to_f32, cast_f16_to_bf16,
    cast_f16_to_f32, cast_f32_to_bf16, cast_f32_to_f16, cast_f32_to_f16_offset,
    causal_gqa_attention, causal_gqa_attention_bf16, causal_gqa_attention_f16,
    causal_gqa_attention_f32, fc1_swiglu_hadamard_q8_nax, fc1_swiglu_int8,
    flash_attention_dense_bf16, flash_attention_dense_f16, flash_attention_dense_f32,
    flash_attention_dense_m31, flash_attention_dense_qk8, flash_attention_dense_with_layout,
    fwht_256_inplace, gate_residual_adaln_hadamard_q8, gated_residual_bf16, gated_residual_f16,
    gated_residual_f32, gelu_approx_bf16, gelu_approx_f16, gelu_approx_f32, gemm_bf16_nax,
    gemm_bf16_nax_typed, gemm_bf16_nax_typed_sliced, gemm_f32_mps, gemm_fp16_mps,
    gemm_fp16_to_f32_mps, gemm_w4a8_nax, gemm_w4a8_nax_typed, gemm_w8a8_nax,
    gemm_w8a8_nax_splitk, gemm_w8a8_nax_with_tile, hadamard_quantize_weights_i8_gpu, hadamard_rotate_quant_i8, hadamard_rotate_weights_bf16_i8,
    hadamard_rotate_weights_i4, hadamard_rotate_weights_i8, hadamard_sign, layernorm_silu_bf16,
    layernorm_silu_f16, layernorm_silu_f32, qkv_int8_split_qknorm_rope, qkv_split_rope_vit,
    quantize_qk_int8, quantize_weights_i4_gpu, recommended_split_k, rgb_f32_to_nv12_buf,
    rgb_u8_to_nv12_buf, rms_norm_bf16, rms_norm_f16, rms_norm_f32, rms_norm_f32_to_bf16,
    rms_norm_f32_to_f16, rope_bf16, rope_f16, rope_f32, swiglu_bf16, swiglu_f16, swiglu_f32,
    swiglu_f32_to_bf16, swiglu_f32_to_f16, swiglu_split_bf16, swiglu_split_f16,
    swiglu_split_f32_to_bf16, swiglu_split_f32_to_f16, video_blend_tile_f32,
    video_temporal_crossfade_f32, video_unpatchify_bf16, video_unpatchify_f16,
    video_unpatchify_f32, vsa_attention_forward, vsa_attention_forward_bf16,
    vsa_attention_forward_f16, vsa_attention_forward_head_major, vsa_attention_forward_m31,
    vsa_attention_forward_qk8,
};
pub use media::{AvMp4Writer, Mp4ProbeInfo, probe_mp4};
pub use streaming::{
    DEFAULT_IO_THREADS, DEFAULT_READ_CHUNK_BYTES, DEFAULT_RING_SLOTS, LoraTensorPatch,
    SafetensorsEntry, SafetensorsIndex, SsdBlockStreamer, StreamBlockSpec, StreamedBlockGuard,
    StreamedTensorView, StreamerConfig, TensorDtype, set_fd_nocache,
};
