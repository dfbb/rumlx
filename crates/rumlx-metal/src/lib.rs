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

pub use buffer::{MetalBuffer, StorageMode};
pub use device::{
    KernelBinding, MetalCommandStream, MetalContext, MetalDeviceInfo, MpsGemmDtype,
    probe_metal_device,
};
pub use kernels::{
    Conv2dConfig, Conv3dConfig, DEFAULT_HADAMARD_SEED, GemmEpilogue, GemmOutputDtype,
    HadamardInputDtype, HadamardQuantMode, QuantizedWeightI4, QuantizedWeightI8, VSA_CUBE,
    VSA_TILE, VsaAttentionDtype, VsaScratch, VsaTilePlan, bf16_vae_ops, cast_bf16_to_f16,
    cast_bf16_to_f32, cast_f16_to_bf16, cast_f16_to_f32, cast_f32_to_bf16, cast_f32_to_f16,
    flash_attention_dense_bf16, flash_attention_dense_f16, flash_attention_dense_f32,
    fwht_256_inplace, gemm_bf16_nax, gemm_bf16_nax_typed, gemm_f32_mps, gemm_fp16_mps,
    gemm_w4a8_nax, gemm_w8a8_nax, hadamard_rotate_quant_i8, hadamard_rotate_weights_bf16_i8,
    hadamard_rotate_weights_i4, hadamard_rotate_weights_i8, hadamard_sign, rms_norm_bf16,
    rms_norm_f32, rope_bf16, rope_f16, rope_f32, swiglu_bf16, swiglu_f32, vsa_attention_forward,
    vsa_attention_forward_bf16, vsa_attention_forward_f16,
};
pub use media::{AvMp4Writer, Mp4ProbeInfo, probe_mp4};
pub use streaming::{
    LoraTensorPatch, SafetensorsEntry, SafetensorsIndex, SsdBlockStreamer, StreamBlockSpec,
    StreamedBlockGuard, StreamedTensorView, TensorDtype, set_fd_nocache,
};
