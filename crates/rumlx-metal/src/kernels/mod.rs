//! Metal 4 NAX and Metal 3.1 kernel launchers organized by domain.

mod attention;
mod audio;
mod dit_fused;
mod elementwise;
mod gemm;
mod quant;
mod vae_bf16;
mod video;

use bytemuck::{Pod, Zeroable};

use crate::MetalError;
use crate::buffer::MetalBuffer;

/// Default non-zero seed for 256-block randomized Hadamard rotation.
pub const DEFAULT_HADAMARD_SEED: u32 = 0x517C_C1B7;

/// Hadamard rotation block width (256 channels, orthonormal scaling 1/16).
pub const HADAMARD_BLOCK_SIZE: usize = 256;

/// VSA tile capacity (64 tokens per tile).
pub const VSA_TILE: usize = 64;

/// VSA 3D video cube dimensions: `[latent_frames, patch_rows, patch_cols]`.
pub const VSA_CUBE: [usize; 3] = [4, 4, 4];

/// Borrowed view into a [`MetalBuffer`] starting at an explicit byte offset.
#[derive(Clone, Copy)]
pub struct BufferSlice<'a> {
    pub buf: &'a MetalBuffer,
    pub byte_offset: usize,
}

impl<'a> BufferSlice<'a> {
    /// Returns a slice covering the entire buffer starting at byte offset `0`.
    pub const fn whole(buf: &'a MetalBuffer) -> Self {
        Self {
            buf,
            byte_offset: 0,
        }
    }

    /// Returns a slice starting at `byte_offset` bytes into `buf`.
    pub const fn offset(buf: &'a MetalBuffer, byte_offset: usize) -> Self {
        Self { buf, byte_offset }
    }

    pub(crate) fn check_bounds(&self, required_bytes: usize, label: &str) -> Result<(), MetalError> {
        let end = self.byte_offset.checked_add(required_bytes).ok_or_else(|| {
            MetalError::Buffer(format!(
                "{label} buffer offset overflow: offset={}, len={required_bytes}",
                self.byte_offset
            ))
        })?;
        if end > self.buf.capacity_bytes() {
            return Err(MetalError::Buffer(format!(
                "{label} buffer slice out of bounds: offset={}, len={required_bytes}, capacity={}",
                self.byte_offset,
                self.buf.capacity_bytes()
            )));
        }
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub(crate) struct RawElemParams {
    count: u32,
    rows: u32,
    cols: u32,
    stride: u32,
    alpha: f32,
    beta: f32,
    pad0: u32,
    pad1: u32,
}

pub use quant::{hadamard_sign, fwht_256_inplace, QuantizedWeightI8, QuantizedWeightI4, hadamard_rotate_weights_i8, hadamard_rotate_weights_bf16_i8, hadamard_rotate_weights_i4, HadamardInputDtype, HadamardQuantMode, hadamard_rotate_quant_i8, hadamard_quantize_weights_i8_gpu, quantize_weights_i4_gpu};
pub use gemm::{GemmOutputDtype, GemmEpilogue, W8A8NaxTile, gemm_w8a8_nax_with_tile, gemm_w8a8_nax, recommended_split_k, gemm_w8a8_nax_splitk, gemm_w4a8_nax_typed, gemm_w4a8_nax, gemm_bf16_nax_typed, gemm_bf16_nax, gemm_fp16_mps, gemm_f32_mps, gemm_fp16_to_f32_mps, gemm_bf16_nax_typed_sliced};
pub use dit_fused::{qkv_int8_split_qknorm_rope, fc1_swiglu_int8, fc1_swiglu_hadamard_q8_nax, GateResAdalnConfig, gate_residual_adaln_hadamard_q8};
pub use attention::{VsaAttentionDtype, VsaTilePlan, VsaScratch, vsa_attention_forward, vsa_attention_forward_f16, vsa_attention_forward_bf16, vsa_attention_forward_head_major, vsa_attention_forward_m31, flash_attention_dense_f16, flash_attention_dense_bf16, flash_attention_dense_f32, flash_attention_dense_with_layout, flash_attention_dense_m31, causal_gqa_attention, causal_gqa_attention_f16, causal_gqa_attention_bf16, causal_gqa_attention_f32, quantize_qk_int8, flash_attention_dense_qk8, vsa_attention_forward_qk8};
pub use elementwise::{rms_norm_f32, rms_norm_bf16, rms_norm_f16, rms_norm_f32_to_bf16, rms_norm_f32_to_f16, layernorm_silu_f32, layernorm_silu_bf16, layernorm_silu_f16, qkv_split_rope_vit, rope_f32, rope_f16, rope_bf16, swiglu_f32, swiglu_bf16, swiglu_f16, swiglu_f32_to_f16, swiglu_f32_to_bf16, swiglu_split_f32_to_bf16, swiglu_split_f32_to_f16, swiglu_split_bf16, swiglu_split_f16, gelu_approx_f32, gelu_approx_bf16, gelu_approx_f16, gated_residual_f32, gated_residual_bf16, gated_residual_f16, cast_bf16_to_f32, cast_f32_to_bf16, cast_f32_to_f16, cast_f16_to_f32, cast_f16_to_bf16, cast_bf16_to_f16, cast_bf16_to_f16_offset, cast_f32_to_f16_offset};
pub use audio::{audio_alias_free_snake_f32, audio_snake_beta_f32, audio_causal_conv1d_im2col_f32, audio_conv_transpose1d_col2im_f32, audio_add_scaled_f32, audio_clip_f32};
pub use video::{video_unpatchify_f32, video_unpatchify_bf16, video_unpatchify_f16, video_blend_tile_f32, video_temporal_crossfade_f32, rgb_f32_to_nv12_buf, rgb_u8_to_nv12_buf};
pub use vae_bf16::{Conv2dConfig, Conv3dConfig, bf16_vae_ops};
