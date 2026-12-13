//! Native Metal 36-Layer ViT Video VAE Decoder (`AutoencoderKLMiniMaxH3`).
//!
//! Optimized full-GPU low-precision pipeline (`P0-7` / `P2-1`):
//! - **Fused QKV + ViT RoPE + NAX FlashAttention**: loads `to_q`/`to_k`/`to_v` concatenated into
//!   a single `[3 * INNER, HIDDEN]` QKV matrix (supporting both Diffusers and native/ComfyUI
//!   checkpoints), executes 1 GEMM + `qkv_split_rope_vit` + NAX `flash_attention_dense_{bf16,f16}`
//!   (or optional INT8-QK `flash_attention_dense_qk8`), eliminating redundant BF16<->F32 casts
//!   and 1,728+ per-block host syncs.
//! - **Full-GPU Post-Processing**: `layernorm_silu_f32` -> `proj_out` -> `video_unpatchify_f32` ->
//!   `video_blend_tile_f32` -> `video_temporal_crossfade_f32` producing planar `[3, F, H, W]` F32
//!   directly consumable by `AvMp4Writer::push_video_frame_metal_rgb_f32` with zero CPU RGB24 copy.
//! - **True Single-Layer Streaming**: non-resident FP16 low-RAM mode executes layer-outer /
//!   tile-inner with peak weight footprint ~134 MiB (1 ViT block at a time, read once per chunk).
//! - **`VIDEO_VAE_TILE_OVERLAP_MIN = 32`**: reduces tile area/count by 14%–33% (aligned with `mmh3`)
//!   and folds `post_quant_conv` into `proj_in` at load time.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use half::{bf16, f16};
use rumlx_core::TraceRegistry;
use rumlx_metal::{
    GemmEpilogue, GemmOutputDtype, MetalBuffer, MetalContext, MetalError, SafetensorsIndex,
    StorageMode, VsaAttentionDtype, flash_attention_dense_bf16, flash_attention_dense_f16,
    flash_attention_dense_qk8, gated_residual_f32, gemm_bf16_nax, gemm_bf16_nax_typed,
    gemm_f32_mps, gemm_fp16_mps, gemm_fp16_to_f32_mps, layernorm_silu_f32, qkv_split_rope_vit,
    quantize_qk_int8, rms_norm_f32_to_bf16, rms_norm_f32_to_f16, swiglu_bf16, swiglu_f16,
    video_blend_tile_f32, video_temporal_crossfade_f32, video_unpatchify_f32,
};
use serde::Deserialize;

use crate::config::{VideoGraphNodes, VideoVaePrecision};
use crate::modulation::{read_tensor_as_bf16, read_tensor_as_f16, read_tensor_as_f32};

const LATENT_CHANNELS: usize = 24;
const CHUNK_LATENT_TIME: usize = 7;
const CANVAS_FRAMES: usize = CHUNK_LATENT_TIME * 4; // 28 decoded frames per 7-latent chunk
const CHUNK_STEP_FRAMES: usize = 17;
const TAIL_FRAMES: usize = 5;
const FRAME_OFFSET: usize = 3;
const TAIL_SRC_OFFSET: usize = 23;
const HIDDEN: usize = 2048;
const LAYERS: usize = 36;
const HEADS: usize = 32;
const HEAD_DIM: usize = 64;
const INNER: usize = HEADS * HEAD_DIM; // 2048
const FFN: usize = 8192;
const REGISTERS: usize = 4;
const SUFFIX: usize = 5; // 4 register tokens + 1 zero suffix token
const ROPE_HALF: usize = 24;
const ROPE_ROT_DIM: usize = ROPE_HALF * 2; // 48
const OUTPUT_PATCH: usize = 3 * 4 * 16 * 16; // 3072
const SPATIAL_RATIO: usize = 16;
const TILE_PIXELS: usize = 256;
const NORM_EPS: f32 = 1e-5;

/// Default minimum spatial tile overlap in pixels (`P2-1`, aligned with `mmh3`).
pub const VIDEO_VAE_TILE_OVERLAP_MIN: usize = 32;

/// Checkpoint key convention detected for the Video VAE weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoVaeCheckpointFormat {
    /// HuggingFace Diffusers (`decoder.proj_in`, `attn.to_{q,k,v}`, `attn.to_out.0`, `ff.net.0.proj` `[up, gate]`).
    Diffusers,
    /// Native / ComfyUI (`decoder.x_embedder`, `attn.to_qkv` interleaved `[H, 3, D]`, `attn.to_out`, `ff.w1` `[gate, up]`).
    NativeComfy,
}

#[derive(Deserialize)]
struct VaeConfigJson {
    latents_mean: Vec<f32>,
    latents_std: Vec<f32>,
}

struct TileAxis {
    count: usize,
    length: usize,
    starts: Vec<usize>,
    overlaps: Vec<usize>,
}

impl TileAxis {
    fn build(extent: usize, tile_pixels: usize, overlap_min: usize) -> Result<Self, MetalError> {
        if extent == 0 || !extent.is_multiple_of(SPATIAL_RATIO) {
            return Err(MetalError::InvalidShape(format!(
                "video VAE extent {extent} must be a positive multiple of {SPATIAL_RATIO}"
            )));
        }
        if extent <= tile_pixels {
            return Ok(Self {
                count: 1,
                length: extent,
                starts: vec![0],
                overlaps: Vec::new(),
            });
        }
        let mut count = extent.div_ceil(tile_pixels);
        while tile_pixels * count - overlap_min * (count - 1) < extent {
            count += 1;
        }
        let mut overlaps = vec![overlap_min; count - 1];
        let remaining = tile_pixels * count - overlap_min * (count - 1) - extent;
        for unit in 0..(remaining / SPATIAL_RATIO) {
            overlaps[unit % (count - 1)] += SPATIAL_RATIO;
        }
        let mut starts = vec![0usize; count];
        for i in 1..count {
            starts[i] = starts[i - 1] + tile_pixels - overlaps[i - 1];
        }
        Ok(Self {
            count,
            length: tile_pixels,
            starts,
            overlaps,
        })
    }
}

fn choose_tile_pixels_with_overlap(pixel_h: usize, pixel_w: usize, overlap_min: usize) -> usize {
    let mut best = TILE_PIXELS;
    let mut best_score = u64::MAX;
    for pixels in (TILE_PIXELS..=320).step_by(SPATIAL_RATIO) {
        let cy = TileAxis::build(pixel_h, pixels, overlap_min)
            .map(|a| a.count)
            .unwrap_or(1);
        let cx = TileAxis::build(pixel_w, pixels, overlap_min)
            .map(|a| a.count)
            .unwrap_or(1);
        let score = (cy as u64) * (cx as u64) * (pixels as u64) * (pixels as u64);
        if score < best_score {
            best = pixels;
            best_score = score;
        }
    }
    best
}

/// Plans optimal VideoVAE tile size and `(tiles_y, tiles_x)` counts for a given pixel resolution
/// using `overlap_min` (typically [`VIDEO_VAE_TILE_OVERLAP_MIN`]).
pub fn plan_video_vae_tiles(
    pixel_h: usize,
    pixel_w: usize,
    overlap_min: usize,
) -> Result<(usize, usize, usize), MetalError> {
    let tile_pixels = choose_tile_pixels_with_overlap(pixel_h, pixel_w, overlap_min);
    let y = TileAxis::build(pixel_h, tile_pixels, overlap_min)?;
    let x = TileAxis::build(pixel_w, tile_pixels, overlap_min)?;
    Ok((tile_pixels, y.count, x.count))
}

/// Folds `post_quant_conv` (`[channels, channels]`, bias `[channels]`) into `proj_in`
/// (`[hidden, channels]`, bias `[hidden]`) at load time (`W_fused = W_in @ W_post`,
/// `b_fused = b_in + W_in @ b_post`), eliminating one GEMM per tile (`P2-1`).
pub fn fold_post_quant_into_proj_in(
    post_w: &[f32],
    post_b: &[f32],
    proj_w: &[f32],
    proj_b: &[f32],
    hidden: usize,
    channels: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut w_fused = vec![0.0f32; hidden * channels];
    let mut b_fused = vec![0.0f32; hidden];
    for r in 0..hidden {
        let mut b_acc = proj_b[r];
        let proj_row = &proj_w[r * channels..(r + 1) * channels];
        for o in 0..channels {
            b_acc += proj_row[o] * post_b[o];
        }
        b_fused[r] = b_acc;
        for k in 0..channels {
            let mut acc = 0.0f32;
            for o in 0..channels {
                acc += proj_row[o] * post_w[o * channels + k];
            }
            w_fused[r * channels + k] = acc;
        }
    }
    (w_fused, b_fused)
}

/// De-interleaves native/ComfyUI `attn.to_qkv` (`[heads, 3, head_dim, row_stride]`) into the
/// contiguous `[3, heads, head_dim, row_stride]` layout expected by `qkv_split_rope_vit`.
pub fn reorder_native_qkv_to_packed<T: Copy + Default>(
    interleaved: &[T],
    heads: usize,
    head_dim: usize,
    row_stride: usize,
) -> Vec<T> {
    let head_elems = head_dim * row_stride;
    let inner_elems = heads * head_elems;
    let mut out = vec![T::default(); 3 * inner_elems];
    for h in 0..heads {
        let src_h = h * 3 * head_elems;
        let dst_h = h * head_elems;
        out[dst_h..dst_h + head_elems]
            .copy_from_slice(&interleaved[src_h..src_h + head_elems]);
        out[inner_elems + dst_h..inner_elems + dst_h + head_elems]
            .copy_from_slice(&interleaved[src_h + head_elems..src_h + 2 * head_elems]);
        out[2 * inner_elems + dst_h..2 * inner_elems + dst_h + head_elems]
            .copy_from_slice(&interleaved[src_h + 2 * head_elems..src_h + 3 * head_elems]);
    }
    out
}

/// Swaps `[gate, up]` halves of native/ComfyUI `ff.w1` into `[up, gate]` for `swiglu_*`.
pub fn swap_swiglu_halves<T: Copy + Default>(gate_up: &[T]) -> Vec<T> {
    let half = gate_up.len() / 2;
    let mut out = vec![T::default(); gate_up.len()];
    out[..half].copy_from_slice(&gate_up[half..]);
    out[half..].copy_from_slice(&gate_up[..half]);
    out
}

/// Detects whether a VideoVAE safetensors index uses Diffusers or Native/ComfyUI key names.
pub fn detect_video_vae_format(index: &SafetensorsIndex) -> VideoVaeCheckpointFormat {
    if index.get("decoder.x_embedder.weight").is_some()
        || index
            .get("decoder.transformer_blocks.0.attn.to_qkv.weight")
            .is_some()
    {
        VideoVaeCheckpointFormat::NativeComfy
    } else {
        VideoVaeCheckpointFormat::Diffusers
    }
}

struct VaeBlockWeights {
    norm1: MetalBuffer,  // F32 [2048]
    qkv_w: MetalBuffer,  // BF16 (NAX) or F16 (MPS) [6144, 2048] packed [Q | K | V]
    qkv_b: MetalBuffer,  // F32 [6144] applied inside `qkv_split_rope_vit`
    out_w: MetalBuffer,  // BF16 (NAX) or F16 (MPS) [2048, 2048]
    out_b: MetalBuffer,  // F32 [2048] (NAX epilogue or MPS `gemm_fp16_to_f32_mps`)
    scale1: MetalBuffer, // F32 [2048]
    norm2: MetalBuffer,  // F32 [2048]
    fc1_w: MetalBuffer,  // BF16 (NAX) or F16 (MPS) [16384, 2048] packed [up | gate]
    fc1_b: MetalBuffer,  // F32 (NAX) or F16 (MPS) [16384]
    fc2_w: MetalBuffer,  // BF16 (NAX) or F16 (MPS) [2048, 8192]
    fc2_b: MetalBuffer,  // F32 [2048] (NAX epilogue or MPS `gemm_fp16_to_f32_mps`)
    scale2: MetalBuffer, // F32 [2048]
}

struct VaeGlobalWeights {
    /// Folded `proj_in @ post_quant_conv` (`[2048, 24]`, F32).
    fused_proj_in_w: MetalBuffer,
    /// Folded `proj_in_b + proj_in_w @ post_quant_conv_b` (`[2048]`, F32).
    fused_proj_in_b: MetalBuffer,
    /// `[5, 2048]` F32 buffer containing `[4 register tokens | 1 zero suffix token]`.
    suffix_tokens: MetalBuffer,
    norm_out_w: MetalBuffer, // F32 [2048]
    norm_out_b: MetalBuffer, // F32 [2048]
    proj_out_w: MetalBuffer, // F32 [3072, 2048]
    proj_out_b: MetalBuffer, // F32 [3072]
}

struct VaeTileScratch {
    act_lowp: MetalBuffer,
    qkv_lowp: MetalBuffer,
    q_rot: MetalBuffer,
    k_rot: MetalBuffer,
    v_buf: MetalBuffer,
    heads_buf: MetalBuffer,
    ff1_lowp: MetalBuffer,
    mps_branch_f32: Option<MetalBuffer>,
    q_i8: Option<MetalBuffer>,
    k_i8: Option<MetalBuffer>,
    q_scales: Option<MetalBuffer>,
    k_scales: Option<MetalBuffer>,
    norm_out_buf: MetalBuffer,
    projected_buf: MetalBuffer,
    rope_cos_buf: MetalBuffer,
    rope_sin_buf: MetalBuffer,
    ones_head: MetalBuffer,
    zero_rtype: MetalBuffer,
}

/// Decoded RGB24 video clip.
#[derive(Debug, Clone)]
pub struct DecodedVideoFrames {
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    /// Tightly packed RGB24 bytes: `frames * height * width * 3`.
    pub rgb24: Vec<u8>,
}

/// Video VAE decoder holding either hot-resident BF16/FP16 weights (`>=48 GiB` NAX)
/// or on-demand staged/single-layer-streamed weights (`16–48 GiB`).
pub struct FastH3VideoVae {
    ctx: MetalContext,
    vae_dir: PathBuf,
    precision: VideoVaePrecision,
    resident: bool,
    use_qk8_attn: bool,
    latent_mean: [f32; LATENT_CHANNELS],
    latent_std: [f32; LATENT_CHANNELS],
    globals: Option<VaeGlobalWeights>,
    blocks: Option<Vec<VaeBlockWeights>>,
}

impl FastH3VideoVae {
    pub fn new(
        ctx: &MetalContext,
        model_dir: &Path,
        precision: VideoVaePrecision,
        resident: bool,
    ) -> Result<Self, MetalError> {
        let vae_dir = model_dir.join("vae");
        let cfg_raw = fs::read_to_string(vae_dir.join("config.json"))?;
        let cfg: VaeConfigJson = serde_json::from_str(&cfg_raw)?;
        if cfg.latents_mean.len() != LATENT_CHANNELS || cfg.latents_std.len() != LATENT_CHANNELS {
            return Err(MetalError::InvalidShape(
                "video VAE latents_mean/latents_std length must be 24".to_string(),
            ));
        }
        let mut latent_mean = [0.0f32; LATENT_CHANNELS];
        let mut latent_std = [1.0f32; LATENT_CHANNELS];
        latent_mean.copy_from_slice(&cfg.latents_mean);
        latent_std.copy_from_slice(&cfg.latents_std);

        let use_bf16_nax = precision == VideoVaePrecision::Bf16
            && ctx.has_metal4_nax()
            && ctx.has_nax_library();

        let (globals, blocks) = if resident {
            let index = SafetensorsIndex::open_dir(&vae_dir)?;
            let format = detect_video_vae_format(&index);
            let g = load_global_weights(ctx, &index, format)?;
            let mut blks = Vec::with_capacity(LAYERS);
            for i in 0..LAYERS {
                blks.push(load_vae_block(ctx, &index, i, format, use_bf16_nax)?);
            }
            tracing::info!(
                layers = LAYERS,
                precision = ?precision,
                format = ?format,
                "loaded hot-resident fused Video VAE decoder"
            );
            (Some(g), Some(blks))
        } else {
            (None, None)
        };

        Ok(Self {
            ctx: ctx.clone(),
            vae_dir,
            precision,
            resident,
            use_qk8_attn: false,
            latent_mean,
            latent_std,
            globals,
            blocks,
        })
    }

    /// Enables or disables INT8-QK quantized NAX FlashAttention (`flash_attention_dense_qk8`).
    pub fn with_qk8_attention(mut self, enabled: bool) -> Self {
        self.use_qk8_attn = enabled;
        self
    }

    pub fn set_qk8_attention(&mut self, enabled: bool) {
        self.use_qk8_attn = enabled;
    }

    pub fn precision(&self) -> VideoVaePrecision {
        self.precision
    }

    pub fn is_resident(&self) -> bool {
        self.resident
    }

    /// Decodes a normalized video latent `[24, latent_t, latent_h, latent_w]` on GPU and invokes
    /// `on_chunk(planar_rgb_f32_buf, chunk_start_frame, chunk_frames, height, width)` for each
    /// decoded chunk (zero CPU RGB24 copy — feeds `AvMp4Writer::push_video_frame_metal_rgb_f32`
    /// directly in planar `[3, chunk_frames, H, W]` F32 `[0, 1]` layout!).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_planar_gpu_chunks(
        &self,
        normalized_latent: &[f32],
        latent_t: usize,
        latent_h: usize,
        latent_w: usize,
        target_frames: usize,
        trace: &TraceRegistry,
        nodes: &VideoGraphNodes,
        cancel_flag: &AtomicBool,
        mut on_progress: impl FnMut(usize, usize),
        mut on_chunk: impl FnMut(&MetalBuffer, usize, usize, usize, usize) -> Result<(), MetalError>,
    ) -> Result<(usize, usize, usize), MetalError> {
        if latent_t < CHUNK_LATENT_TIME || !(latent_t - 2).is_multiple_of(5) {
            return Err(MetalError::InvalidShape(format!(
                "invalid Video VAE latent_t={latent_t} (expected 5*k + 2 >= 7)"
            )));
        }
        trace.inc_node(nodes.video_vae);

        let chunks = (latent_t - 2) / 5;
        let decoded_frames = chunks * CHUNK_STEP_FRAMES + TAIL_FRAMES;
        let out_frames = target_frames.min(decoded_frames).max(1);
        let pixel_h = latent_h * SPATIAL_RATIO;
        let pixel_w = latent_w * SPATIAL_RATIO;
        let tile_pixels =
            choose_tile_pixels_with_overlap(pixel_h, pixel_w, VIDEO_VAE_TILE_OVERLAP_MIN);
        let y_axis = TileAxis::build(pixel_h, tile_pixels, VIDEO_VAE_TILE_OVERLAP_MIN)?;
        let x_axis = TileAxis::build(pixel_w, tile_pixels, VIDEO_VAE_TILE_OVERLAP_MIN)?;
        let tile_lh = y_axis.length / SPATIAL_RATIO;
        let tile_lw = x_axis.length / SPATIAL_RATIO;
        let patches = CHUNK_LATENT_TIME * tile_lh * tile_lw;
        let sequence = patches + SUFFIX;
        let tile_count = y_axis.count * x_axis.count;

        let use_bf16_nax = self.precision == VideoVaePrecision::Bf16
            && self.ctx.has_metal4_nax()
            && self.ctx.has_nax_library();
        let use_qk8 = self.use_qk8_attn && self.ctx.has_metal4_nax() && self.ctx.has_nax_library();
        let single_layer_stream = !self.resident && !use_bf16_nax;

        // Open index transiently when non-resident.
        let temp_index = if !self.resident {
            Some(SafetensorsIndex::open_dir(&self.vae_dir)?)
        } else {
            None
        };
        let temp_format = temp_index.as_ref().map(detect_video_vae_format);
        let temp_globals = if let (Some(idx), Some(fmt)) = (temp_index.as_ref(), temp_format) {
            Some(load_global_weights(&self.ctx, idx, fmt)?)
        } else {
            None
        };
        // Non-resident BF16 (e.g. 32–36 GiB staged): load all 36 blocks transiently (~4.8 GiB)
        // for fast tile-outer decode and release immediately when `decode` finishes.
        // Non-resident FP16 (16–24 GiB low-RAM): stream 1 block (~134 MiB) at a time layer-outer
        // across all tiles in a chunk so peak RAM stays minimal while reading disk only once/chunk.
        let temp_blocks = if let (Some(idx), Some(fmt)) = (temp_index.as_ref(), temp_format)
            && !single_layer_stream
        {
            let mut blks = Vec::with_capacity(LAYERS);
            for i in 0..LAYERS {
                if cancel_flag.load(Ordering::Acquire) {
                    return Err(MetalError::Kernel("cancelled loading Video VAE".to_string()));
                }
                blks.push(load_vae_block(&self.ctx, idx, i, fmt, use_bf16_nax)?);
            }
            Some(blks)
        } else {
            None
        };

        let globals = self
            .globals
            .as_ref()
            .or(temp_globals.as_ref())
            .expect("globals loaded");
        let resident_or_staged_blocks = self.blocks.as_ref().or(temp_blocks.as_ref());

        // Precompute tile 3D ViT RoPE tables and reusable pooled GPU scratch.
        let (rope_cos, rope_sin) = build_video_vae_rope(tile_lh, tile_lw, sequence);
        let pool = self.ctx.buffer_pool();
        let scratch = VaeTileScratch {
            act_lowp: pool.acquire(sequence * FFN * 2, StorageMode::Private)?,
            qkv_lowp: pool.acquire(sequence * INNER * 3 * 2, StorageMode::Private)?,
            q_rot: pool.acquire(sequence * INNER * 2, StorageMode::Private)?,
            k_rot: pool.acquire(sequence * INNER * 2, StorageMode::Private)?,
            v_buf: pool.acquire(sequence * INNER * 2, StorageMode::Private)?,
            heads_buf: pool.acquire(sequence * INNER * 2, StorageMode::Private)?,
            ff1_lowp: pool.acquire(sequence * FFN * 2 * 2, StorageMode::Private)?,
            mps_branch_f32: if !use_bf16_nax {
                Some(pool.acquire(sequence * HIDDEN * 4, StorageMode::Private)?)
            } else {
                None
            },
            q_i8: if use_qk8 {
                Some(pool.acquire(sequence * INNER, StorageMode::Private)?)
            } else {
                None
            },
            k_i8: if use_qk8 {
                Some(pool.acquire(sequence * INNER, StorageMode::Private)?)
            } else {
                None
            },
            q_scales: if use_qk8 {
                Some(pool.acquire(sequence * HEADS * 4, StorageMode::Private)?)
            } else {
                None
            },
            k_scales: if use_qk8 {
                Some(pool.acquire(sequence * HEADS * 4, StorageMode::Private)?)
            } else {
                None
            },
            norm_out_buf: pool.acquire(patches * HIDDEN * 4, StorageMode::Private)?,
            projected_buf: pool.acquire(patches * OUTPUT_PATCH * 4, StorageMode::Private)?,
            rope_cos_buf: self.ctx.buffer_from_slice(&rope_cos)?,
            rope_sin_buf: self.ctx.buffer_from_slice(&rope_sin)?,
            ones_head: self.ctx.buffer_from_slice(&vec![1.0f32; HEAD_DIM])?,
            zero_rtype: self.ctx.buffer_from_slice(&vec![0u8; sequence])?,
        };

        // Per-tile tiny latent buffers (eliminates mid-chunk host syncs on upload).
        let mut latent_bufs = Vec::with_capacity(tile_count);
        for _ in 0..tile_count {
            latent_bufs.push(self.ctx.alloc_shared_uninit(patches * LATENT_CHANNELS * 4)?);
        }

        // Hidden buffer(s): 1 shared across tiles for tile-outer, or `tile_count` for layer-outer streaming.
        let mut hidden_bufs = Vec::with_capacity(if single_layer_stream { tile_count } else { 1 });
        for _ in 0..(if single_layer_stream { tile_count } else { 1 }) {
            hidden_bufs.push(pool.acquire(sequence * HIDDEN * 4, StorageMode::Private)?);
        }

        // Ring of unpatchified tile buffers (`x_axis.count + 1` covers both `left` and `above`).
        let ring_len = if y_axis.count > 1 {
            x_axis.count + 1
        } else if x_axis.count > 1 {
            2
        } else {
            1
        };
        let tile_unpatch_bytes = 3 * CANVAS_FRAMES * y_axis.length * x_axis.length * 4;
        let mut tile_ring = Vec::with_capacity(ring_len);
        for _ in 0..ring_len {
            tile_ring.push(pool.acquire(tile_unpatch_bytes, StorageMode::Private)?);
        }

        // Full-frame GPU canvas `[3, 28, pixel_h, pixel_w]`, 5-frame raw tail `[3, 5, H, W]`,
        // and output planar RGB `[3, max_chunk_frames, H, W]` F32 (`[0, 1]`).
        let plane_hw = pixel_h * pixel_w;
        let canvas_buf = self
            .ctx
            .alloc_shared_uninit(3 * CANVAS_FRAMES * plane_hw * 4)?;
        let mut tail_buf = self
            .ctx
            .alloc_shared_uninit(3 * TAIL_FRAMES * plane_hw * 4)?;
        let max_out_chunk_frames = CHUNK_STEP_FRAMES + TAIL_FRAMES; // 22 on last chunk
        let out_chunk_buf = self
            .ctx
            .alloc_shared_uninit(3 * max_out_chunk_frames * plane_hw * 4)?;

        let mut stream = self.ctx.new_stream()?;
        let total_work = chunks * tile_count;
        let mut completed_work = 0usize;
        let mut emitted_frames = 0usize;

        for chunk in 0..chunks {
            if cancel_flag.load(Ordering::Acquire) {
                return Err(MetalError::Kernel(
                    "cancelled during Video VAE decode".to_string(),
                ));
            }
            let chunk_start_frame = chunk * CHUNK_STEP_FRAMES;
            if chunk_start_frame >= out_frames {
                break;
            }

            // Upload all tile latents for this chunk into distinct shared staging buffers (no race!).
            for (ty, &start_y) in y_axis.starts.iter().enumerate().take(y_axis.count) {
                for (tx, &start_x) in x_axis.starts.iter().enumerate().take(x_axis.count) {
                    let ti = ty * x_axis.count + tx;
                    let tile_in = extract_and_denorm_tile(
                        normalized_latent,
                        latent_t,
                        latent_h,
                        latent_w,
                        chunk * 5,
                        start_y / SPATIAL_RATIO,
                        start_x / SPATIAL_RATIO,
                        tile_lh,
                        tile_lw,
                        &self.latent_mean,
                        &self.latent_std,
                    );
                    latent_bufs[ti].copy_from_slice(&tile_in)?;
                }
            }

            if single_layer_stream {
                let idx = temp_index.as_ref().expect("streaming index");
                let fmt = temp_format.expect("streaming format");

                // 1. Project all tiles into `hidden_bufs[0..tile_count]` + pack suffix on GPU.
                for ti in 0..tile_count {
                    encode_tile_entry(
                        &mut stream,
                        &latent_bufs[ti],
                        globals,
                        &hidden_bufs[ti],
                        patches,
                        sequence,
                    )?;
                }

                // 2. True single-layer streaming: load 1 ViT block (~134 MiB), process all tiles
                //    in this chunk, sync once, and release the block before loading the next!
                for blk_idx in 0..LAYERS {
                    if cancel_flag.load(Ordering::Acquire) {
                        return Err(MetalError::Kernel(
                            "cancelled during Video VAE streamed decode".to_string(),
                        ));
                    }
                    let blk = load_vae_block(&self.ctx, idx, blk_idx, fmt, false)?;
                    for hidden_buf in hidden_bufs.iter().take(tile_count) {
                        encode_vae_vit_block(
                            &mut stream,
                            hidden_buf,
                            &blk,
                            &scratch,
                            sequence,
                            false,
                            use_qk8,
                        )?;
                    }
                    // Single sync per layer keeps peak VideoVAE weight RAM at ~134 MiB.
                    stream.sync()?;
                }

                // 3. Unpatchify & spatial feather-blend all tiles onto GPU `canvas_buf`.
                for ty in 0..y_axis.count {
                    for tx in 0..x_axis.count {
                        let ti = ty * x_axis.count + tx;
                        encode_tile_exit_and_blend(
                            &mut stream,
                            &hidden_bufs[ti],
                            globals,
                            &scratch,
                            &tile_ring,
                            &canvas_buf,
                            &y_axis,
                            &x_axis,
                            ty,
                            tx,
                            patches,
                            pixel_h,
                            pixel_w,
                        )?;
                        completed_work += 1;
                        on_progress(completed_work, total_work);
                    }
                }
            } else {
                let blocks = resident_or_staged_blocks.expect("blocks loaded");
                let hidden_buf = &hidden_bufs[0];

                for ty in 0..y_axis.count {
                    for tx in 0..x_axis.count {
                        if cancel_flag.load(Ordering::Acquire) {
                            return Err(MetalError::Kernel(
                                "cancelled during Video VAE decode".to_string(),
                            ));
                        }
                        let ti = ty * x_axis.count + tx;
                        encode_tile_entry(
                            &mut stream,
                            &latent_bufs[ti],
                            globals,
                            hidden_buf,
                            patches,
                            sequence,
                        )?;

                        for (blk_idx, blk) in blocks.iter().enumerate() {
                            encode_vae_vit_block(
                                &mut stream,
                                hidden_buf,
                                blk,
                                &scratch,
                                sequence,
                                use_bf16_nax,
                                use_qk8,
                            )?;
                            if (blk_idx + 1).is_multiple_of(12) {
                                stream.commit()?;
                            }
                        }

                        encode_tile_exit_and_blend(
                            &mut stream,
                            hidden_buf,
                            globals,
                            &scratch,
                            &tile_ring,
                            &canvas_buf,
                            &y_axis,
                            &x_axis,
                            ty,
                            tx,
                            patches,
                            pixel_h,
                            pixel_w,
                        )?;
                        stream.commit()?;

                        completed_work += 1;
                        on_progress(completed_work, total_work);
                    }
                }
            }

            // Temporal crossfade + ImageNet denorm + [0, 1] clamp on GPU into `out_chunk_buf`.
            let is_last_chunk = chunk + 1 == chunks;
            let raw_chunk_frames = if is_last_chunk {
                CHUNK_STEP_FRAMES + TAIL_FRAMES
            } else {
                CHUNK_STEP_FRAMES
            };
            let emit_frames = raw_chunk_frames.min(out_frames - chunk_start_frame);
            let main_copy = emit_frames.min(CHUNK_STEP_FRAMES);

            video_temporal_crossfade_f32(
                &mut stream,
                &canvas_buf,
                if chunk > 0 { Some(&tail_buf) } else { None },
                &out_chunk_buf,
                plane_hw,
                CANVAS_FRAMES,
                emit_frames,
                FRAME_OFFSET,
                main_copy,
                if chunk > 0 { TAIL_FRAMES } else { 0 },
                0,
            )?;
            if emit_frames > CHUNK_STEP_FRAMES {
                video_temporal_crossfade_f32(
                    &mut stream,
                    &canvas_buf,
                    None,
                    &out_chunk_buf,
                    plane_hw,
                    CANVAS_FRAMES,
                    emit_frames,
                    TAIL_SRC_OFFSET,
                    emit_frames - CHUNK_STEP_FRAMES,
                    0,
                    CHUNK_STEP_FRAMES,
                )?;
            }

            // Single sync per chunk!
            stream.sync()?;

            // Preserve raw 5-frame tail `[3, 5, H, W]` for crossfade with the next chunk.
            if !is_last_chunk && chunk_start_frame + CHUNK_STEP_FRAMES < out_frames {
                let src = canvas_buf.as_slice::<f32>()?;
                let dst = tail_buf.as_mut_slice::<f32>()?;
                for c in 0..3 {
                    let s_off = (c * CANVAS_FRAMES + TAIL_SRC_OFFSET) * plane_hw;
                    let d_off = c * TAIL_FRAMES * plane_hw;
                    dst[d_off..d_off + TAIL_FRAMES * plane_hw]
                        .copy_from_slice(&src[s_off..s_off + TAIL_FRAMES * plane_hw]);
                }
            }

            on_chunk(&out_chunk_buf, chunk_start_frame, emit_frames, pixel_h, pixel_w)?;
            emitted_frames += emit_frames;
        }

        // Return pooled scratch buffers to `MetalBufferPool` (and mark volatile if idle).
        let mut to_recycle = vec![
            scratch.act_lowp,
            scratch.qkv_lowp,
            scratch.q_rot,
            scratch.k_rot,
            scratch.v_buf,
            scratch.heads_buf,
            scratch.ff1_lowp,
            scratch.norm_out_buf,
            scratch.projected_buf,
        ];
        if let Some(b) = scratch.mps_branch_f32 {
            to_recycle.push(b);
        }
        if let Some(b) = scratch.q_i8 {
            to_recycle.push(b);
        }
        if let Some(b) = scratch.k_i8 {
            to_recycle.push(b);
        }
        if let Some(b) = scratch.q_scales {
            to_recycle.push(b);
        }
        if let Some(b) = scratch.k_scales {
            to_recycle.push(b);
        }
        to_recycle.extend(hidden_bufs);
        to_recycle.extend(tile_ring);
        for buf in to_recycle {
            pool.release(buf);
        }
        pool.mark_all_volatile();

        Ok((emitted_frames, pixel_h, pixel_w))
    }

    /// Decodes a normalized video latent `[24, latent_t, latent_h, latent_w]` into packed RGB24
    /// bytes, truncating to `target_frames` (must be `<= decoded_frames`).
    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        &self,
        normalized_latent: &[f32],
        latent_t: usize,
        latent_h: usize,
        latent_w: usize,
        target_frames: usize,
        trace: &TraceRegistry,
        nodes: &VideoGraphNodes,
        cancel_flag: &AtomicBool,
        on_progress: impl FnMut(usize, usize),
    ) -> Result<DecodedVideoFrames, MetalError> {
        let pixel_h = latent_h * SPATIAL_RATIO;
        let pixel_w = latent_w * SPATIAL_RATIO;
        let plane_hw = pixel_h * pixel_w;
        let mut rgb24 = Vec::new();

        let (out_frames, h, w) = self.decode_planar_gpu_chunks(
            normalized_latent,
            latent_t,
            latent_h,
            latent_w,
            target_frames,
            trace,
            nodes,
            cancel_flag,
            on_progress,
            |planar_buf, _start_frame, chunk_frames, _h, _w| {
                let data = planar_buf.as_slice::<f32>()?;
                let r_plane = &data[0..chunk_frames * plane_hw];
                let g_plane = &data[chunk_frames * plane_hw..2 * chunk_frames * plane_hw];
                let b_plane = &data[2 * chunk_frames * plane_hw..3 * chunk_frames * plane_hw];
                rgb24.reserve(chunk_frames * plane_hw * 3);
                for i in 0..(chunk_frames * plane_hw) {
                    rgb24.push((r_plane[i].clamp(0.0, 1.0) * 255.0).round() as u8);
                    rgb24.push((g_plane[i].clamp(0.0, 1.0) * 255.0).round() as u8);
                    rgb24.push((b_plane[i].clamp(0.0, 1.0) * 255.0).round() as u8);
                }
                Ok(())
            },
        )?;

        Ok(DecodedVideoFrames {
            frames: out_frames,
            height: h,
            width: w,
            rgb24,
        })
    }
}

fn encode_tile_entry(
    stream: &mut rumlx_metal::MetalCommandStream,
    latent_buf: &MetalBuffer,
    globals: &VaeGlobalWeights,
    hidden_buf: &MetalBuffer,
    patches: usize,
    sequence: usize,
) -> Result<(), MetalError> {
    // 1. Folded `proj_in(post_quant_conv(latent))` -> `hidden_buf[0..patches, 0..HIDDEN]`
    gemm_f32_mps(
        stream,
        latent_buf,
        &globals.fused_proj_in_w,
        hidden_buf,
        patches,
        HIDDEN,
        LATENT_CHANNELS,
        Some(&globals.fused_proj_in_b),
    )?;
    // 2. Copy `[4 register tokens | 1 zero suffix]` -> `hidden_buf[patches..sequence, 0..HIDDEN]` on GPU!
    video_blend_tile_f32(
        stream,
        &globals.suffix_tokens,
        None,
        None,
        hidden_buf,
        1,
        sequence,
        HIDDEN,
        SUFFIX,
        HIDDEN,
        patches,
        0,
        SUFFIX,
        HIDDEN,
        0,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_vae_vit_block(
    stream: &mut rumlx_metal::MetalCommandStream,
    hidden_buf: &MetalBuffer,
    blk: &VaeBlockWeights,
    scratch: &VaeTileScratch,
    sequence: usize,
    use_bf16_nax: bool,
    use_qk8: bool,
) -> Result<(), MetalError> {
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    if use_bf16_nax {
        // 1. Fused RMSNorm F32 -> BF16 (0 redundant casts!)
        rms_norm_f32_to_bf16(
            stream,
            hidden_buf,
            Some(&blk.norm1),
            None,
            &scratch.act_lowp,
            sequence,
            HIDDEN,
            NORM_EPS,
        )?;
        // 2. Single concatenated QKV NAX BF16 GEMM (plain t128x128 BF16 output)
        gemm_bf16_nax_typed(
            stream,
            &scratch.act_lowp,
            &blk.qkv_w,
            &scratch.qkv_lowp,
            GemmOutputDtype::Bf16,
            sequence,
            INNER * 3,
            HIDDEN,
            &GemmEpilogue::default(),
        )?;
        // 3. Fused QKV split + F32 bias + Q/K per-head RMSNorm + 3D ViT RoPE (token-major!)
        qkv_split_rope_vit(
            stream,
            &scratch.qkv_lowp,
            Some(&blk.qkv_b),
            Some(&scratch.ones_head),
            Some(&scratch.ones_head),
            &scratch.rope_cos_buf,
            &scratch.rope_sin_buf,
            &scratch.q_rot,
            &scratch.k_rot,
            &scratch.v_buf,
            VsaAttentionDtype::Bf16,
            sequence,
            HEADS,
            HEAD_DIM,
            ROPE_ROT_DIM,
            NORM_EPS,
            false,
        )?;
        // 4. Metal 4 NAX Dense FlashAttention (BF16 or INT8-QK)
        if use_qk8 {
            let q_i8 = scratch.q_i8.as_ref().expect("q_i8");
            let k_i8 = scratch.k_i8.as_ref().expect("k_i8");
            let q_sc = scratch.q_scales.as_ref().expect("q_scales");
            let k_sc = scratch.k_scales.as_ref().expect("k_scales");
            quantize_qk_int8(
                stream,
                &scratch.q_rot,
                VsaAttentionDtype::Bf16,
                q_i8,
                q_sc,
                sequence,
                HEADS,
                HEAD_DIM,
                false,
                true,
            )?;
            quantize_qk_int8(
                stream,
                &scratch.k_rot,
                VsaAttentionDtype::Bf16,
                k_i8,
                k_sc,
                sequence,
                HEADS,
                HEAD_DIM,
                false,
                true,
            )?;
            flash_attention_dense_qk8(
                stream,
                q_i8,
                k_i8,
                q_sc,
                k_sc,
                &scratch.v_buf,
                &scratch.heads_buf,
                VsaAttentionDtype::Bf16,
                sequence,
                HEADS,
                HEADS,
                HEAD_DIM,
                scale,
                false,
                false,
            )?;
        } else {
            flash_attention_dense_bf16(
                stream,
                &scratch.q_rot,
                &scratch.k_rot,
                &scratch.v_buf,
                &scratch.heads_buf,
                sequence,
                HEADS,
                HEAD_DIM,
                scale,
            )?;
        }
        // 5. Out-proj directly from BF16 `heads_buf` with fused bias + `scale1` residual add!
        gemm_bf16_nax(
            stream,
            &scratch.heads_buf,
            &blk.out_w,
            hidden_buf,
            sequence,
            HIDDEN,
            INNER,
            &GemmEpilogue {
                bias: Some(&blk.out_b),
                residual_add: true,
                gate: Some((&scratch.zero_rtype, &blk.scale1, HIDDEN)),
                ..Default::default()
            },
        )?;

        // 6. MLP: fused RMSNorm -> BF16 FC1 -> BF16 SwiGLU -> FC2 + fused `scale2` residual!
        rms_norm_f32_to_bf16(
            stream,
            hidden_buf,
            Some(&blk.norm2),
            None,
            &scratch.act_lowp,
            sequence,
            HIDDEN,
            NORM_EPS,
        )?;
        gemm_bf16_nax_typed(
            stream,
            &scratch.act_lowp,
            &blk.fc1_w,
            &scratch.ff1_lowp,
            GemmOutputDtype::Bf16,
            sequence,
            FFN * 2,
            HIDDEN,
            &GemmEpilogue {
                bias: Some(&blk.fc1_b),
                ..Default::default()
            },
        )?;
        swiglu_bf16(stream, &scratch.ff1_lowp, &scratch.act_lowp, sequence, FFN)?;
        gemm_bf16_nax(
            stream,
            &scratch.act_lowp,
            &blk.fc2_w,
            hidden_buf,
            sequence,
            HIDDEN,
            FFN,
            &GemmEpilogue {
                bias: Some(&blk.fc2_b),
                residual_add: true,
                gate: Some((&scratch.zero_rtype, &blk.scale2, HIDDEN)),
                ..Default::default()
            },
        )
    } else {
        let branch = scratch.mps_branch_f32.as_ref().expect("mps_branch_f32");

        // 1. Fused RMSNorm F32 -> FP16 -> single concatenated QKV MPS GEMM (0 syncs!)
        rms_norm_f32_to_f16(
            stream,
            hidden_buf,
            Some(&blk.norm1),
            None,
            &scratch.act_lowp,
            sequence,
            HIDDEN,
            NORM_EPS,
        )?;
        gemm_fp16_mps(
            stream,
            &scratch.act_lowp,
            &blk.qkv_w,
            &scratch.qkv_lowp,
            sequence,
            INNER * 3,
            HIDDEN,
            None,
        )?;
        // 2. Fused QKV split + F32 bias + Q/K RMSNorm + 3D ViT RoPE (FP16)
        qkv_split_rope_vit(
            stream,
            &scratch.qkv_lowp,
            Some(&blk.qkv_b),
            Some(&scratch.ones_head),
            Some(&scratch.ones_head),
            &scratch.rope_cos_buf,
            &scratch.rope_sin_buf,
            &scratch.q_rot,
            &scratch.k_rot,
            &scratch.v_buf,
            VsaAttentionDtype::F16,
            sequence,
            HEADS,
            HEAD_DIM,
            ROPE_ROT_DIM,
            NORM_EPS,
            false,
        )?;
        // 3. Dense FlashAttention (NAX/M3.1 FP16 or optional QK8)
        if use_qk8 {
            let q_i8 = scratch.q_i8.as_ref().expect("q_i8");
            let k_i8 = scratch.k_i8.as_ref().expect("k_i8");
            let q_sc = scratch.q_scales.as_ref().expect("q_scales");
            let k_sc = scratch.k_scales.as_ref().expect("k_scales");
            quantize_qk_int8(
                stream,
                &scratch.q_rot,
                VsaAttentionDtype::F16,
                q_i8,
                q_sc,
                sequence,
                HEADS,
                HEAD_DIM,
                false,
                true,
            )?;
            quantize_qk_int8(
                stream,
                &scratch.k_rot,
                VsaAttentionDtype::F16,
                k_i8,
                k_sc,
                sequence,
                HEADS,
                HEAD_DIM,
                false,
                true,
            )?;
            flash_attention_dense_qk8(
                stream,
                q_i8,
                k_i8,
                q_sc,
                k_sc,
                &scratch.v_buf,
                &scratch.heads_buf,
                VsaAttentionDtype::F16,
                sequence,
                HEADS,
                HEADS,
                HEAD_DIM,
                scale,
                false,
                false,
            )?;
        } else {
            flash_attention_dense_f16(
                stream,
                &scratch.q_rot,
                &scratch.k_rot,
                &scratch.v_buf,
                &scratch.heads_buf,
                sequence,
                HEADS,
                HEAD_DIM,
                scale,
            )?;
        }
        // 4. Out-proj FP16->F32 + GPU `gated_residual_f32` (0 syncs, 0 CPU loops!)
        gemm_fp16_to_f32_mps(
            stream,
            &scratch.heads_buf,
            &blk.out_w,
            branch,
            sequence,
            HIDDEN,
            INNER,
            Some(&blk.out_b),
        )?;
        gated_residual_f32(
            stream,
            hidden_buf,
            branch,
            Some(&blk.scale1),
            None,
            HIDDEN,
            1.0,
            sequence,
            HIDDEN,
        )?;

        // 5. MLP: fused RMSNorm -> FP16 FC1 -> FP16 SwiGLU -> FP16->F32 FC2 + GPU gated residual!
        rms_norm_f32_to_f16(
            stream,
            hidden_buf,
            Some(&blk.norm2),
            None,
            &scratch.act_lowp,
            sequence,
            HIDDEN,
            NORM_EPS,
        )?;
        gemm_fp16_mps(
            stream,
            &scratch.act_lowp,
            &blk.fc1_w,
            &scratch.ff1_lowp,
            sequence,
            FFN * 2,
            HIDDEN,
            Some(&blk.fc1_b),
        )?;
        swiglu_f16(stream, &scratch.ff1_lowp, &scratch.act_lowp, sequence, FFN)?;
        gemm_fp16_to_f32_mps(
            stream,
            &scratch.act_lowp,
            &blk.fc2_w,
            branch,
            sequence,
            HIDDEN,
            FFN,
            Some(&blk.fc2_b),
        )?;
        gated_residual_f32(
            stream,
            hidden_buf,
            branch,
            Some(&blk.scale2),
            None,
            HIDDEN,
            1.0,
            sequence,
            HIDDEN,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_tile_exit_and_blend(
    stream: &mut rumlx_metal::MetalCommandStream,
    hidden_buf: &MetalBuffer,
    globals: &VaeGlobalWeights,
    scratch: &VaeTileScratch,
    tile_ring: &[MetalBuffer],
    canvas_buf: &MetalBuffer,
    y_axis: &TileAxis,
    x_axis: &TileAxis,
    ty: usize,
    tx: usize,
    patches: usize,
    pixel_h: usize,
    pixel_w: usize,
) -> Result<(), MetalError> {
    // 1. Full-GPU Output LayerNorm (`silu = false`) on `patches` rows
    layernorm_silu_f32(
        stream,
        hidden_buf,
        Some(&globals.norm_out_w),
        Some(&globals.norm_out_b),
        &scratch.norm_out_buf,
        patches,
        HIDDEN,
        false,
        NORM_EPS,
    )?;
    // 2. Output projection `[patches, 2048] -> [patches, 3072]`
    gemm_f32_mps(
        stream,
        &scratch.norm_out_buf,
        &globals.proj_out_w,
        &scratch.projected_buf,
        patches,
        OUTPUT_PATCH,
        HIDDEN,
        Some(&globals.proj_out_b),
    )?;
    // 3. Full-GPU unpatchify -> `[1, 3, 28, tile_h, tile_w]` raw F32 into ring slot
    let ti = ty * x_axis.count + tx;
    let ring_len = tile_ring.len();
    let cur_tile = &tile_ring[ti % ring_len];
    video_unpatchify_f32(
        stream,
        &scratch.projected_buf,
        cur_tile,
        1,
        CANVAS_FRAMES,
        y_axis.length,
        x_axis.length,
        4,
        SPATIAL_RATIO,
        SPATIAL_RATIO,
    )?;
    // 4. Full-GPU spatial linear feather blend onto `[3 * 28, pixel_h, pixel_w]` canvas
    let above = if ty > 0 {
        Some(&tile_ring[(ti - x_axis.count) % ring_len])
    } else {
        None
    };
    let left = if tx > 0 {
        Some(&tile_ring[(ti - 1) % ring_len])
    } else {
        None
    };
    let ov_top = if ty > 0 { y_axis.overlaps[ty - 1] } else { 0 };
    let ov_left = if tx > 0 { x_axis.overlaps[tx - 1] } else { 0 };
    let keep_h = y_axis.length
        - if ty + 1 < y_axis.count {
            y_axis.overlaps[ty]
        } else {
            0
        };
    let keep_w = x_axis.length
        - if tx + 1 < x_axis.count {
            x_axis.overlaps[tx]
        } else {
            0
        };
    video_blend_tile_f32(
        stream,
        cur_tile,
        above,
        left,
        canvas_buf,
        3 * CANVAS_FRAMES,
        pixel_h,
        pixel_w,
        y_axis.length,
        x_axis.length,
        y_axis.starts[ty],
        x_axis.starts[tx],
        keep_h,
        keep_w,
        ov_top,
        ov_left,
    )
}

fn load_global_weights(
    ctx: &MetalContext,
    index: &SafetensorsIndex,
    format: VideoVaeCheckpointFormat,
) -> Result<VaeGlobalWeights, MetalError> {
    let (proj_in_w_name, proj_in_b_name) = match format {
        VideoVaeCheckpointFormat::Diffusers => ("decoder.proj_in.weight", "decoder.proj_in.bias"),
        VideoVaeCheckpointFormat::NativeComfy => {
            ("decoder.x_embedder.weight", "decoder.x_embedder.bias")
        }
    };
    let raw_proj_in_w = read_tensor_as_f32(index, proj_in_w_name)?;
    let raw_proj_in_b = read_tensor_as_f32(index, proj_in_b_name)?;

    let (fused_w, fused_b) = if index.get("post_quant_conv.weight").is_some() {
        let post_w = read_tensor_as_f32(index, "post_quant_conv.weight")?;
        let post_b = if index.get("post_quant_conv.bias").is_some() {
            read_tensor_as_f32(index, "post_quant_conv.bias")?
        } else {
            vec![0.0f32; LATENT_CHANNELS]
        };
        fold_post_quant_into_proj_in(
            &post_w,
            &post_b,
            &raw_proj_in_w,
            &raw_proj_in_b,
            HIDDEN,
            LATENT_CHANNELS,
        )
    } else {
        (raw_proj_in_w, raw_proj_in_b)
    };

    let registers = read_tensor_as_f32(index, "decoder.register_tokens")?;
    if registers.len() != REGISTERS * HIDDEN {
        return Err(MetalError::InvalidShape(format!(
            "decoder.register_tokens len {} != {}",
            registers.len(),
            REGISTERS * HIDDEN
        )));
    }
    let mut suffix = vec![0.0f32; SUFFIX * HIDDEN];
    suffix[..REGISTERS * HIDDEN].copy_from_slice(&registers);

    Ok(VaeGlobalWeights {
        fused_proj_in_w: ctx.buffer_from_slice(&fused_w)?,
        fused_proj_in_b: ctx.buffer_from_slice(&fused_b)?,
        suffix_tokens: ctx.buffer_from_slice(&suffix)?,
        norm_out_w: ctx.buffer_from_slice(&read_tensor_as_f32(index, "decoder.norm_out.weight")?)?,
        norm_out_b: ctx.buffer_from_slice(&read_tensor_as_f32(index, "decoder.norm_out.bias")?)?,
        proj_out_w: ctx.buffer_from_slice(&read_tensor_as_f32(index, "decoder.proj_out.weight")?)?,
        proj_out_b: ctx.buffer_from_slice(&read_tensor_as_f32(index, "decoder.proj_out.bias")?)?,
    })
}

fn load_vae_block(
    ctx: &MetalContext,
    index: &SafetensorsIndex,
    idx: usize,
    format: VideoVaeCheckpointFormat,
    use_bf16_nax: bool,
) -> Result<VaeBlockWeights, MetalError> {
    let p = format!("decoder.transformer_blocks.{idx}.");

    let load_w_raw_bf16 = |suffix: &str| -> Result<Vec<bf16>, MetalError> {
        read_tensor_as_bf16(index, &format!("{p}{suffix}"))
    };
    let load_w_raw_f16 = |suffix: &str| -> Result<Vec<f16>, MetalError> {
        read_tensor_as_f16(index, &format!("{p}{suffix}"))
    };
    let load_f32 = |suffix: &str| -> Result<Vec<f32>, MetalError> {
        read_tensor_as_f32(index, &format!("{p}{suffix}"))
    };

    // Concatenated QKV `[3 * INNER, HIDDEN]` + F32 bias `[3 * INNER]` (for `qkv_split_rope_vit`).
    let (qkv_w, qkv_b, out_w, out_b, fc1_w, fc1_b, fc2_w, fc2_b) = match format {
        VideoVaeCheckpointFormat::Diffusers => {
            let qkv_w = if use_bf16_nax {
                let mut v = load_w_raw_bf16("attn.to_q.weight")?;
                v.extend(load_w_raw_bf16("attn.to_k.weight")?);
                v.extend(load_w_raw_bf16("attn.to_v.weight")?);
                ctx.buffer_from_slice(&v)?
            } else {
                let mut v = load_w_raw_f16("attn.to_q.weight")?;
                v.extend(load_w_raw_f16("attn.to_k.weight")?);
                v.extend(load_w_raw_f16("attn.to_v.weight")?);
                ctx.buffer_from_slice(&v)?
            };
            let mut qb = load_f32("attn.to_q.bias")?;
            qb.extend(load_f32("attn.to_k.bias")?);
            qb.extend(load_f32("attn.to_v.bias")?);
            let qkv_b = ctx.buffer_from_slice(&qb)?;

            let out_w = if use_bf16_nax {
                ctx.buffer_from_slice(&load_w_raw_bf16("attn.to_out.0.weight")?)?
            } else {
                ctx.buffer_from_slice(&load_w_raw_f16("attn.to_out.0.weight")?)?
            };
            let out_b = ctx.buffer_from_slice(&load_f32("attn.to_out.0.bias")?)?;

            // Diffusers `ff.net.0.proj` packs [up, gate], matching `rumlx_metal::swiglu_*` directly!
            let fc1_w = if use_bf16_nax {
                ctx.buffer_from_slice(&load_w_raw_bf16("ff.net.0.proj.weight")?)?
            } else {
                ctx.buffer_from_slice(&load_w_raw_f16("ff.net.0.proj.weight")?)?
            };
            let fc1_b = if use_bf16_nax {
                ctx.buffer_from_slice(&load_f32("ff.net.0.proj.bias")?)?
            } else {
                ctx.buffer_from_slice(&load_w_raw_f16("ff.net.0.proj.bias")?)?
            };
            let fc2_w = if use_bf16_nax {
                ctx.buffer_from_slice(&load_w_raw_bf16("ff.net.2.weight")?)?
            } else {
                ctx.buffer_from_slice(&load_w_raw_f16("ff.net.2.weight")?)?
            };
            let fc2_b = ctx.buffer_from_slice(&load_f32("ff.net.2.bias")?)?;

            (qkv_w, qkv_b, out_w, out_b, fc1_w, fc1_b, fc2_w, fc2_b)
        }
        VideoVaeCheckpointFormat::NativeComfy => {
            // Native `attn.to_qkv` is head-interleaved `[HEADS, 3, HEAD_DIM, HIDDEN]` -> de-interleave
            // into contiguous `[3, HEADS, HEAD_DIM, HIDDEN]` for `qkv_split_rope_vit`!
            let qkv_w = if use_bf16_nax {
                let raw = load_w_raw_bf16("attn.to_qkv.weight")?;
                ctx.buffer_from_slice(&reorder_native_qkv_to_packed(&raw, HEADS, HEAD_DIM, HIDDEN))?
            } else {
                let raw = load_w_raw_f16("attn.to_qkv.weight")?;
                ctx.buffer_from_slice(&reorder_native_qkv_to_packed(&raw, HEADS, HEAD_DIM, HIDDEN))?
            };
            let raw_b = load_f32("attn.to_qkv.bias")?;
            let qkv_b = ctx.buffer_from_slice(&reorder_native_qkv_to_packed(
                &raw_b, HEADS, HEAD_DIM, 1,
            ))?;

            let out_w = if use_bf16_nax {
                ctx.buffer_from_slice(&load_w_raw_bf16("attn.to_out.weight")?)?
            } else {
                ctx.buffer_from_slice(&load_w_raw_f16("attn.to_out.weight")?)?
            };
            let out_b = ctx.buffer_from_slice(&load_f32("attn.to_out.bias")?)?;

            // Native `ff.w1` packs [gate, up] -> swap halves to [up, gate] for `swiglu_*`!
            let fc1_w = if use_bf16_nax {
                let raw = load_w_raw_bf16("ff.w1.weight")?;
                ctx.buffer_from_slice(&swap_swiglu_halves(&raw))?
            } else {
                let raw = load_w_raw_f16("ff.w1.weight")?;
                ctx.buffer_from_slice(&swap_swiglu_halves(&raw))?
            };
            let fc1_b = if use_bf16_nax {
                let raw = load_f32("ff.w1.bias")?;
                ctx.buffer_from_slice(&swap_swiglu_halves(&raw))?
            } else {
                let raw = load_w_raw_f16("ff.w1.bias")?;
                ctx.buffer_from_slice(&swap_swiglu_halves(&raw))?
            };
            let fc2_w = if use_bf16_nax {
                ctx.buffer_from_slice(&load_w_raw_bf16("ff.w2.weight")?)?
            } else {
                ctx.buffer_from_slice(&load_w_raw_f16("ff.w2.weight")?)?
            };
            let fc2_b = ctx.buffer_from_slice(&load_f32("ff.w2.bias")?)?;

            (qkv_w, qkv_b, out_w, out_b, fc1_w, fc1_b, fc2_w, fc2_b)
        }
    };

    Ok(VaeBlockWeights {
        norm1: ctx.buffer_from_slice(&load_f32("norm1.weight")?)?,
        qkv_w,
        qkv_b,
        out_w,
        out_b,
        scale1: ctx.buffer_from_slice(&load_f32("scale1")?)?,
        norm2: ctx.buffer_from_slice(&load_f32("norm2.weight")?)?,
        fc1_w,
        fc1_b,
        fc2_w,
        fc2_b,
        scale2: ctx.buffer_from_slice(&load_f32("scale2")?)?,
    })
}

fn build_video_vae_rope(tile_lh: usize, tile_lw: usize, sequence: usize) -> (Vec<f32>, Vec<f32>) {
    let mut cos_tab = vec![1.0f32; sequence * ROPE_HALF];
    let mut sin_tab = vec![0.0f32; sequence * ROPE_HALF];
    let two_pi = 2.0f32 * std::f32::consts::PI;

    let mut row = 0usize;
    for t in 0..CHUNK_LATENT_TIME {
        for h in 0..tile_lh {
            for w in 0..tile_lw {
                let axes = [
                    2.0 * ((t as f32 + 0.5) / CHUNK_LATENT_TIME as f32) - 1.0,
                    2.0 * ((h as f32 + 0.5) / tile_lh as f32) - 1.0,
                    2.0 * ((w as f32 + 0.5) / tile_lw as f32) - 1.0,
                ];
                for (axis, &coord) in axes.iter().enumerate() {
                    for freq in 0..8 {
                        let inv = 1.0 / 100.0f32.powf((freq as f32) * 0.125);
                        let angle = two_pi * coord * inv;
                        let off = row * ROPE_HALF + axis * 8 + freq;
                        cos_tab[off] = angle.cos();
                        sin_tab[off] = angle.sin();
                    }
                }
                row += 1;
            }
        }
    }
    // Trailing suffix tokens (4 registers + 1 zero) stay identity (cos=1, sin=0).
    (cos_tab, sin_tab)
}

#[allow(clippy::too_many_arguments)]
fn extract_and_denorm_tile(
    latent: &[f32],
    full_t: usize,
    full_h: usize,
    full_w: usize,
    start_t: usize,
    start_y: usize,
    start_x: usize,
    tile_h: usize,
    tile_w: usize,
    mean: &[f32; LATENT_CHANNELS],
    std: &[f32; LATENT_CHANNELS],
) -> Vec<f32> {
    let mut rows = Vec::with_capacity(CHUNK_LATENT_TIME * tile_h * tile_w * LATENT_CHANNELS);
    for t in 0..CHUNK_LATENT_TIME {
        let src_t = (start_t + t).min(full_t - 1);
        for y in 0..tile_h {
            let src_y = start_y + y;
            for x in 0..tile_w {
                let src_x = start_x + x;
                for c in 0..LATENT_CHANNELS {
                    let idx = ((c * full_t + src_t) * full_h + src_y) * full_w + src_x;
                    rows.push(latent[idx] * std[c] + mean[c]);
                }
            }
        }
    }
    rows
}

/// Runs a compact synthetic VideoVAE fused QKV + RoPE + FlashAttention (`FP16`/`BF16`/`QK8`)
/// stage on GPU for regression verification (`P0-7`).
#[allow(clippy::too_many_arguments)]
pub fn run_video_vae_fused_attn_gpu(
    ctx: &MetalContext,
    x_f32: &[f32],
    qkv_w_f32: &[f32],
    qkv_b_f32: &[f32],
    cos_tab: &[f32],
    sin_tab: &[f32],
    seq_len: usize,
    heads: usize,
    head_dim: usize,
    rot_dim: usize,
    use_qk8: bool,
) -> Result<Vec<f32>, MetalError> {
    let inner = heads * head_dim;
    let x_f16: Vec<f16> = x_f32.iter().map(|&v| f16::from_f32(v)).collect();
    let w_f16: Vec<f16> = qkv_w_f32.iter().map(|&v| f16::from_f32(v)).collect();
    let x_buf = ctx.buffer_from_slice(&x_f16)?;
    let w_buf = ctx.buffer_from_slice(&w_f16)?;
    let b_buf = ctx.buffer_from_slice(qkv_b_f32)?;
    let ones_buf = ctx.buffer_from_slice(&vec![1.0f32; head_dim])?;
    let cos_buf = ctx.buffer_from_slice(cos_tab)?;
    let sin_buf = ctx.buffer_from_slice(sin_tab)?;
    let qkv_buf = ctx.alloc_private(seq_len * 3 * inner * 2)?;
    let q_rot = ctx.alloc_private(seq_len * inner * 2)?;
    let k_rot = ctx.alloc_private(seq_len * inner * 2)?;
    let v_buf = ctx.alloc_private(seq_len * inner * 2)?;
    let out_f16 = ctx.alloc_shared(seq_len * inner * 2)?;

    let mut stream = ctx.new_stream()?;
    gemm_fp16_mps(
        &mut stream,
        &x_buf,
        &w_buf,
        &qkv_buf,
        seq_len,
        3 * inner,
        inner,
        None,
    )?;
    qkv_split_rope_vit(
        &mut stream,
        &qkv_buf,
        Some(&b_buf),
        Some(&ones_buf),
        Some(&ones_buf),
        &cos_buf,
        &sin_buf,
        &q_rot,
        &k_rot,
        &v_buf,
        VsaAttentionDtype::F16,
        seq_len,
        heads,
        head_dim,
        rot_dim,
        NORM_EPS,
        false,
    )?;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    if use_qk8 && ctx.has_metal4_nax() && ctx.has_nax_library() {
        let q_i8 = ctx.alloc_private(seq_len * inner)?;
        let k_i8 = ctx.alloc_private(seq_len * inner)?;
        let q_sc = ctx.alloc_private(seq_len * heads * 4)?;
        let k_sc = ctx.alloc_private(seq_len * heads * 4)?;
        quantize_qk_int8(
            &mut stream,
            &q_rot,
            VsaAttentionDtype::F16,
            &q_i8,
            &q_sc,
            seq_len,
            heads,
            head_dim,
            false,
            true,
        )?;
        quantize_qk_int8(
            &mut stream,
            &k_rot,
            VsaAttentionDtype::F16,
            &k_i8,
            &k_sc,
            seq_len,
            heads,
            head_dim,
            false,
            true,
        )?;
        flash_attention_dense_qk8(
            &mut stream,
            &q_i8,
            &k_i8,
            &q_sc,
            &k_sc,
            &v_buf,
            &out_f16,
            VsaAttentionDtype::F16,
            seq_len,
            heads,
            heads,
            head_dim,
            scale,
            false,
            false,
        )?;
    } else {
        flash_attention_dense_f16(
            &mut stream,
            &q_rot,
            &k_rot,
            &v_buf,
            &out_f16,
            seq_len,
            heads,
            head_dim,
            scale,
        )?;
    }
    stream.sync()?;
    Ok(out_f16.as_slice::<f16>()?.iter().map(|v| v.to_f32()).collect())
}
