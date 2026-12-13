//! Native Metal 36-Layer ViT Video VAE Decoder (`AutoencoderKLMiniMaxH3`).
//!
//! Supports both:
//! - **BF16 Fast Path** (`VideoVaePrecision::Bf16` + M5/M6 Metal 4 NAX): hot-resident ~4.8 GiB
//!   BF16 block weights with fused `scale1`/`scale2` gated residual add in `gemm_bf16_nax`.
//! - **Low-Memory FP16 Path** (`VideoVaePrecision::Fp16` or M1–M4 MPS): converts weights to
//!   FP16 and supports non-resident streaming block-by-block decoding on 16–36 GiB Macs.
//!
//! Implements spatial overlapping tile decoding (`256..320` px tiles, >=64 px linear blend)
//! and temporal chunk decoding (7 latent frames -> 22 pixel frames, 5-frame linear crossfade)
//! matching `inf/h3-metal/h3_video_vae.c`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use half::{bf16, f16};
use rumlx_core::TraceRegistry;
use rumlx_metal::{
    GemmEpilogue, MetalBuffer, MetalContext, MetalError, SafetensorsIndex,
    VsaScratch, VsaTilePlan, cast_f16_to_f32, cast_f32_to_bf16, cast_f32_to_f16, gemm_bf16_nax,
    gemm_f32_mps, gemm_fp16_mps, rms_norm_f32, rope_f32, swiglu_f32, vsa_attention_forward,
};
use serde::Deserialize;

use crate::config::{VideoGraphNodes, VideoVaePrecision};
use crate::modulation::{read_tensor_as_bf16, read_tensor_as_f16, read_tensor_as_f32};

const LATENT_CHANNELS: usize = 24;
const CHUNK_LATENT_TIME: usize = 7;
const FIRST_CHUNK_FRAMES: usize = 22;
const FRAME_OFFSET: usize = 3;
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
const TILE_OVERLAP_MIN: usize = 64;
const NORM_EPS: f32 = 1e-5;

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
    fn build(extent: usize, tile_pixels: usize) -> Result<Self, MetalError> {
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
        while tile_pixels * count - TILE_OVERLAP_MIN * (count - 1) < extent {
            count += 1;
        }
        let mut overlaps = vec![TILE_OVERLAP_MIN; count - 1];
        let remaining = tile_pixels * count - TILE_OVERLAP_MIN * (count - 1) - extent;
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

fn choose_tile_pixels(pixel_h: usize, pixel_w: usize) -> usize {
    let mut best = TILE_PIXELS;
    let mut best_score = u64::MAX;
    for pixels in (TILE_PIXELS..=320).step_by(SPATIAL_RATIO) {
        let cy = TileAxis::build(pixel_h, pixels).map(|a| a.count).unwrap_or(1);
        let cx = TileAxis::build(pixel_w, pixels).map(|a| a.count).unwrap_or(1);
        let score = (cy as u64) * (cx as u64) * (pixels as u64) * (pixels as u64);
        if score < best_score {
            best = pixels;
            best_score = score;
        }
    }
    best
}

struct VaeBlockWeights {
    norm1: MetalBuffer, // F32 [2048]
    q_w: MetalBuffer,   // BF16 (NAX) or F16 (MPS) [2048, 2048]
    q_b: MetalBuffer,   // F32 (NAX) or F16 (MPS) [2048]
    k_w: MetalBuffer,
    k_b: MetalBuffer,
    v_w: MetalBuffer,
    v_b: MetalBuffer,
    out_w: MetalBuffer,
    out_b: MetalBuffer,
    scale1: MetalBuffer, // F32 [2048]
    norm2: MetalBuffer,  // F32 [2048]
    fc1_w: MetalBuffer,  // [16384, 2048]
    fc1_b: MetalBuffer,  // [16384]
    fc2_w: MetalBuffer,  // [2048, 8192]
    fc2_b: MetalBuffer,  // [2048]
    scale2: MetalBuffer, // F32 [2048]
}

struct VaeGlobalWeights {
    post_w: MetalBuffer,       // F32 [24, 24]
    post_b: MetalBuffer,       // F32 [24]
    proj_in_w: MetalBuffer,    // F32 [2048, 24]
    proj_in_b: MetalBuffer,    // F32 [2048]
    registers: Vec<f32>,       // [4 * 2048]
    norm_out_w: Vec<f32>,      // [2048]
    norm_out_b: Vec<f32>,      // [2048]
    proj_out_w: MetalBuffer,   // F32 [3072, 2048]
    proj_out_b: MetalBuffer,   // F32 [3072]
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
/// or on-demand staged/streamed weights (`16–48 GiB`).
pub struct FastH3VideoVae {
    ctx: MetalContext,
    vae_dir: PathBuf,
    precision: VideoVaePrecision,
    resident: bool,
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
            let g = load_global_weights(ctx, &index)?;
            let mut blks = Vec::with_capacity(LAYERS);
            for i in 0..LAYERS {
                blks.push(load_vae_block(ctx, &index, i, use_bf16_nax)?);
            }
            tracing::info!(
                layers = LAYERS,
                precision = ?precision,
                "loaded hot-resident Video VAE decoder"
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
            latent_mean,
            latent_std,
            globals,
            blocks,
        })
    }

    pub fn precision(&self) -> VideoVaePrecision {
        self.precision
    }

    pub fn is_resident(&self) -> bool {
        self.resident
    }

    /// Decodes a normalized video latent `[24, latent_t, latent_h, latent_w]` into RGB24 frames,
    /// truncating to `target_frames` (must be `<= decoded_frames`).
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
        mut on_progress: impl FnMut(usize, usize),
    ) -> Result<DecodedVideoFrames, MetalError> {
        if latent_t < CHUNK_LATENT_TIME || !(latent_t - 2).is_multiple_of(5) {
            return Err(MetalError::InvalidShape(format!(
                "invalid Video VAE latent_t={latent_t} (expected 5*k + 2 >= 7)"
            )));
        }
        trace.inc_node(nodes.video_vae);

        let chunks = (latent_t - 2) / 5;
        let decoded_frames = chunks * 17 + 5;
        let pixel_h = latent_h * SPATIAL_RATIO;
        let pixel_w = latent_w * SPATIAL_RATIO;
        let tile_pixels = choose_tile_pixels(pixel_h, pixel_w);
        let y_axis = TileAxis::build(pixel_h, tile_pixels)?;
        let x_axis = TileAxis::build(pixel_w, tile_pixels)?;
        let tile_lh = y_axis.length / SPATIAL_RATIO;
        let tile_lw = x_axis.length / SPATIAL_RATIO;
        let patches = CHUNK_LATENT_TIME * tile_lh * tile_lw;
        let sequence = patches + SUFFIX;

        let use_bf16_nax = self.precision == VideoVaePrecision::Bf16
            && self.ctx.has_metal4_nax()
            && self.ctx.has_nax_library();

        // If non-resident, open index and load globals/blocks transiently (or layer-by-layer on FP16).
        let temp_index = if !self.resident {
            Some(SafetensorsIndex::open_dir(&self.vae_dir)?)
        } else {
            None
        };
        let temp_globals = if let Some(ref idx) = temp_index {
            Some(load_global_weights(&self.ctx, idx)?)
        } else {
            None
        };
        // On non-resident BF16 (e.g. 32 GB Staged), load all 36 blocks transiently (~4.8 GiB)
        // for fast tiled decode and drop them immediately when `decode()` returns!
        // On non-resident FP16 (16–24 GB low-RAM), stream blocks one at a time per tile if needed,
        // or keep transient FP16 (~4.8 GiB peak when DiT is already freed/streamed).
        let temp_blocks = if let Some(ref idx) = temp_index {
            let mut blks = Vec::with_capacity(LAYERS);
            for i in 0..LAYERS {
                if cancel_flag.load(Ordering::Acquire) {
                    return Err(MetalError::Kernel("cancelled loading Video VAE".to_string()));
                }
                blks.push(load_vae_block(&self.ctx, idx, i, use_bf16_nax)?);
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
        let blocks = self
            .blocks
            .as_ref()
            .or(temp_blocks.as_ref())
            .expect("blocks loaded");

        // Precompute tile 3D ViT RoPE tables + dense attention VsaTilePlan (all prefix tiles -> full attention).
        let (rope_cos, rope_sin) = build_video_vae_rope(tile_lh, tile_lw, sequence);
        let rope_cos_buf = self.ctx.buffer_from_slice(&rope_cos)?;
        let rope_sin_buf = self.ctx.buffer_from_slice(&rope_sin)?;
        let ones_head = self.ctx.buffer_from_slice(&vec![1.0f32; HEAD_DIM])?;
        let zero_rtype = self.ctx.buffer_from_slice(&vec![0u8; sequence])?;

        let tile_lens: Vec<usize> = (0..sequence)
            .step_by(64)
            .map(|s| (sequence - s).min(64))
            .collect();
        let dense_plan = VsaTilePlan::from_tile_lengths(tile_lens.len(), &tile_lens)?;
        let dense_scratch = VsaScratch::new(&self.ctx, &dense_plan, HEADS, HEAD_DIM)?;

        // Reusable GPU tile scratch buffers
        let mut latent_buf = self.ctx.alloc_shared(patches * LATENT_CHANNELS * 4)?;
        let post_buf = self.ctx.alloc_shared(patches * LATENT_CHANNELS * 4)?;
        let patch_hidden = self.ctx.alloc_shared(patches * HIDDEN * 4)?;
        let mut hidden_buf = self.ctx.alloc_shared(sequence * HIDDEN * 4)?;
        let norm_buf = self.ctx.alloc_shared(sequence * HIDDEN * 4)?;
        let act_lowp = self.ctx.alloc_shared(sequence * FFN * 2)?;
        let q_raw = self.ctx.alloc_private(sequence * INNER * 4)?;
        let k_raw = self.ctx.alloc_private(sequence * INNER * 4)?;
        let v_buf = self.ctx.alloc_private(sequence * INNER * 4)?;
        let q_rot = self.ctx.alloc_private(sequence * INNER * 4)?;
        let k_rot = self.ctx.alloc_private(sequence * INNER * 4)?;
        let heads_buf = self.ctx.alloc_private(sequence * INNER * 4)?;
        let ff1_buf = self.ctx.alloc_private(sequence * FFN * 2 * 4)?;
        let act_f32 = self.ctx.alloc_private(sequence * FFN * 4)?;
        let mps_out_f16 = if !use_bf16_nax {
            Some(self.ctx.alloc_private(sequence * FFN * 2 * 2)?)
        } else {
            None
        };
        let mps_branch_f32 = if !use_bf16_nax {
            Some(self.ctx.alloc_shared(sequence * HIDDEN * 4)?)
        } else {
            None
        };
        let mut norm_out_buf = self.ctx.alloc_shared(sequence * HIDDEN * 4)?;
        let projected_buf = self.ctx.alloc_shared(sequence * OUTPUT_PATCH * 4)?;

        let mut stream = self.ctx.new_stream()?;
        let tile_count = y_axis.count * x_axis.count;
        let total_work = chunks * tile_count;
        let mut completed_work = 0usize;

        let frame_elems = pixel_h * pixel_w * 3;
        let mut final_rgb_f32 = vec![0.0f32; decoded_frames * frame_elems];
        let mut temporal_overlap = vec![0.0f32; 5 * frame_elems];

        for chunk in 0..chunks {
            let mut decoded_tiles: Vec<Vec<f32>> = Vec::with_capacity(tile_count);

            for &start_y in y_axis.starts.iter().take(y_axis.count) {
                for &start_x in x_axis.starts.iter().take(x_axis.count) {
                    if cancel_flag.load(Ordering::Acquire) {
                        return Err(MetalError::Kernel(
                            "cancelled during Video VAE decode".to_string(),
                        ));
                    }

                    // 1. Extract & denormalize latent tile [7, tile_lh, tile_lw, 24]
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
                    latent_buf.copy_from_slice(&tile_in)?;

                    // 2. post_quant_conv (1x1) + proj_in -> pack [patches | 4 registers | 1 zero]
                    gemm_f32_mps(
                        &mut stream,
                        &latent_buf,
                        &globals.post_w,
                        &post_buf,
                        patches,
                        LATENT_CHANNELS,
                        LATENT_CHANNELS,
                        Some(&globals.post_b),
                    )?;
                    gemm_f32_mps(
                        &mut stream,
                        &post_buf,
                        &globals.proj_in_w,
                        &patch_hidden,
                        patches,
                        HIDDEN,
                        LATENT_CHANNELS,
                        Some(&globals.proj_in_b),
                    )?;
                    stream.sync()?;

                    {
                        let dst = hidden_buf.as_mut_slice::<f32>()?;
                        let p_elems = patches * HIDDEN;
                        let r_elems = REGISTERS * HIDDEN;
                        dst[0..p_elems].copy_from_slice(patch_hidden.as_slice::<f32>()?);
                        dst[p_elems..p_elems + r_elems].copy_from_slice(&globals.registers);
                        dst[p_elems + r_elems..sequence * HIDDEN].fill(0.0);
                    }

                    // 3. 36 ViT Transformer blocks
                    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
                    for (blk_idx, blk) in blocks.iter().enumerate() {
                        rms_norm_f32(
                            &mut stream,
                            &hidden_buf,
                            Some(&blk.norm1),
                            None,
                            &norm_buf,
                            sequence,
                            HIDDEN,
                            NORM_EPS,
                        )?;

                        if use_bf16_nax {
                            cast_f32_to_bf16(&mut stream, &norm_buf, &act_lowp, sequence * HIDDEN)?;
                            for (w, b, dst) in [
                                (&blk.q_w, &blk.q_b, &q_raw),
                                (&blk.k_w, &blk.k_b, &k_raw),
                                (&blk.v_w, &blk.v_b, &v_buf),
                            ] {
                                gemm_bf16_nax(
                                    &mut stream,
                                    &act_lowp,
                                    w,
                                    dst,
                                    sequence,
                                    INNER,
                                    HIDDEN,
                                    &GemmEpilogue {
                                        bias: Some(b),
                                        ..Default::default()
                                    },
                                )?;
                            }
                        } else {
                            let out16 = mps_out_f16.as_ref().expect("mps_out_f16");
                            cast_f32_to_f16(&mut stream, &norm_buf, &act_lowp, sequence * HIDDEN)?;
                            for (w, b, dst) in [
                                (&blk.q_w, &blk.q_b, &q_raw),
                                (&blk.k_w, &blk.k_b, &k_raw),
                                (&blk.v_w, &blk.v_b, &v_buf),
                            ] {
                                gemm_fp16_mps(
                                    &mut stream,
                                    &act_lowp,
                                    w,
                                    out16,
                                    sequence,
                                    INNER,
                                    HIDDEN,
                                    Some(b),
                                )?;
                                cast_f16_to_f32(&mut stream, out16, dst, sequence * INNER)?;
                            }
                        }

                        // Per-head unweighted RMSNorm (`ones_head`) + 3D ViT RoPE (`rot_dim = 48`)
                        rope_f32(
                            &mut stream,
                            &q_raw,
                            Some(&ones_head),
                            &rope_cos_buf,
                            &rope_sin_buf,
                            &q_rot,
                            sequence,
                            HEADS,
                            HEAD_DIM,
                            ROPE_ROT_DIM,
                            NORM_EPS,
                        )?;
                        rope_f32(
                            &mut stream,
                            &k_raw,
                            Some(&ones_head),
                            &rope_cos_buf,
                            &rope_sin_buf,
                            &k_rot,
                            sequence,
                            HEADS,
                            HEAD_DIM,
                            ROPE_ROT_DIM,
                            NORM_EPS,
                        )?;

                        // Dense self-attention via `vsa_attention_forward` (all prefix tiles!)
                        vsa_attention_forward(
                            &mut stream,
                            &q_rot,
                            &k_rot,
                            &v_buf,
                            None,
                            &heads_buf,
                            &dense_plan,
                            HEADS,
                            HEAD_DIM,
                            scale,
                            0.0,
                            Some(&dense_scratch),
                        )?;

                        // Attention output projection + residual * scale1
                        if use_bf16_nax {
                            cast_f32_to_bf16(&mut stream, &heads_buf, &act_lowp, sequence * INNER)?;
                            gemm_bf16_nax(
                                &mut stream,
                                &act_lowp,
                                &blk.out_w,
                                &hidden_buf,
                                sequence,
                                HIDDEN,
                                INNER,
                                &GemmEpilogue {
                                    bias: Some(&blk.out_b),
                                    residual_add: true,
                                    gate: Some((&zero_rtype, &blk.scale1, HIDDEN)),
                                    ..Default::default()
                                },
                            )?;
                        } else {
                            let out16 = mps_out_f16.as_ref().expect("mps_out_f16");
                            let branch = mps_branch_f32.as_ref().expect("mps_branch_f32");
                            cast_f32_to_f16(&mut stream, &heads_buf, &act_lowp, sequence * INNER)?;
                            gemm_fp16_mps(
                                &mut stream,
                                &act_lowp,
                                &blk.out_w,
                                out16,
                                sequence,
                                HIDDEN,
                                INNER,
                                Some(&blk.out_b),
                            )?;
                            cast_f16_to_f32(&mut stream, out16, branch, sequence * HIDDEN)?;
                            stream.sync()?;
                            scale_add_cpu(&mut hidden_buf, branch, &blk.scale1, sequence, HIDDEN)?;
                        }

                        // MLP norm -> fc1 -> SwiGLU -> fc2 + residual * scale2
                        rms_norm_f32(
                            &mut stream,
                            &hidden_buf,
                            Some(&blk.norm2),
                            None,
                            &norm_buf,
                            sequence,
                            HIDDEN,
                            NORM_EPS,
                        )?;

                        if use_bf16_nax {
                            cast_f32_to_bf16(&mut stream, &norm_buf, &act_lowp, sequence * HIDDEN)?;
                            gemm_bf16_nax(
                                &mut stream,
                                &act_lowp,
                                &blk.fc1_w,
                                &ff1_buf,
                                sequence,
                                FFN * 2,
                                HIDDEN,
                                &GemmEpilogue {
                                    bias: Some(&blk.fc1_b),
                                    ..Default::default()
                                },
                            )?;
                            swiglu_f32(&mut stream, &ff1_buf, &act_f32, sequence, FFN)?;
                            cast_f32_to_bf16(&mut stream, &act_f32, &act_lowp, sequence * FFN)?;
                            gemm_bf16_nax(
                                &mut stream,
                                &act_lowp,
                                &blk.fc2_w,
                                &hidden_buf,
                                sequence,
                                HIDDEN,
                                FFN,
                                &GemmEpilogue {
                                    bias: Some(&blk.fc2_b),
                                    residual_add: true,
                                    gate: Some((&zero_rtype, &blk.scale2, HIDDEN)),
                                    ..Default::default()
                                },
                            )?;
                            if (blk_idx + 1) % 6 == 0 {
                                stream.commit()?;
                            }
                        } else {
                            let out16 = mps_out_f16.as_ref().expect("mps_out_f16");
                            let branch = mps_branch_f32.as_ref().expect("mps_branch_f32");
                            cast_f32_to_f16(&mut stream, &norm_buf, &act_lowp, sequence * HIDDEN)?;
                            gemm_fp16_mps(
                                &mut stream,
                                &act_lowp,
                                &blk.fc1_w,
                                out16,
                                sequence,
                                FFN * 2,
                                HIDDEN,
                                Some(&blk.fc1_b),
                            )?;
                            cast_f16_to_f32(&mut stream, out16, &ff1_buf, sequence * FFN * 2)?;
                            swiglu_f32(&mut stream, &ff1_buf, &act_f32, sequence, FFN)?;
                            cast_f32_to_f16(&mut stream, &act_f32, &act_lowp, sequence * FFN)?;
                            gemm_fp16_mps(
                                &mut stream,
                                &act_lowp,
                                &blk.fc2_w,
                                out16,
                                sequence,
                                HIDDEN,
                                FFN,
                                Some(&blk.fc2_b),
                            )?;
                            cast_f16_to_f32(&mut stream, out16, branch, sequence * HIDDEN)?;
                            stream.sync()?;
                            scale_add_cpu(&mut hidden_buf, branch, &blk.scale2, sequence, HIDDEN)?;
                        }
                    }

                    // 4. Output LayerNorm + proj_out
                    stream.sync()?;
                    layer_norm_cpu(
                        hidden_buf.as_slice::<f32>()?,
                        &globals.norm_out_w,
                        &globals.norm_out_b,
                        norm_out_buf.as_mut_slice::<f32>()?,
                        sequence,
                        HIDDEN,
                        NORM_EPS,
                    );
                    gemm_f32_mps(
                        &mut stream,
                        &norm_out_buf,
                        &globals.proj_out_w,
                        &projected_buf,
                        sequence,
                        OUTPUT_PATCH,
                        HIDDEN,
                        Some(&globals.proj_out_b),
                    )?;
                    stream.sync()?;

                    // 5. Unpack 22 RGB float frames for this tile
                    let tile_rgb =
                        unpack_tile_frames(projected_buf.as_slice::<f32>()?, tile_lh, tile_lw);
                    decoded_tiles.push(tile_rgb);

                    completed_work += 1;
                    on_progress(completed_work, total_work);
                }
            }

            // Stitch spatial tiles into one 22-frame chunk
            let mut chunk_rgb = stitch_tiles(&decoded_tiles, &y_axis, &x_axis, FIRST_CHUNK_FRAMES);

            // Temporal overlap crossfade with previous chunk's last 5 frames
            if chunk > 0 {
                for frame in 0..5 {
                    let alpha = (frame as f32) / 5.0;
                    let base = frame * frame_elems;
                    for i in 0..frame_elems {
                        chunk_rgb[base + i] = temporal_overlap[base + i] * (1.0 - alpha)
                            + chunk_rgb[base + i] * alpha;
                    }
                }
            }
            let dst_base = chunk * 17 * frame_elems;
            final_rgb_f32[dst_base..dst_base + 17 * frame_elems]
                .copy_from_slice(&chunk_rgb[0..17 * frame_elems]);
            temporal_overlap
                .copy_from_slice(&chunk_rgb[17 * frame_elems..22 * frame_elems]);
        }

        // Write trailing 5 frames from final temporal overlap
        let tail_base = chunks * 17 * frame_elems;
        final_rgb_f32[tail_base..tail_base + 5 * frame_elems].copy_from_slice(&temporal_overlap);

        // Slice to requested `target_frames` and convert float [0, 1] -> u8 RGB24
        let out_frames = target_frames.min(decoded_frames).max(1);
        let total_bytes = out_frames * frame_elems;
        let mut rgb24 = Vec::with_capacity(total_bytes);
        for &v in &final_rgb_f32[..total_bytes] {
            rgb24.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
        }

        Ok(DecodedVideoFrames {
            frames: out_frames,
            height: pixel_h,
            width: pixel_w,
            rgb24,
        })
    }
}

fn load_global_weights(
    ctx: &MetalContext,
    index: &SafetensorsIndex,
) -> Result<VaeGlobalWeights, MetalError> {
    let post_w = ctx.buffer_from_slice(&read_tensor_as_f32(index, "post_quant_conv.weight")?)?;
    let post_b = ctx.buffer_from_slice(&read_tensor_as_f32(index, "post_quant_conv.bias")?)?;
    let proj_in_w = ctx.buffer_from_slice(&read_tensor_as_f32(index, "decoder.proj_in.weight")?)?;
    let proj_in_b = ctx.buffer_from_slice(&read_tensor_as_f32(index, "decoder.proj_in.bias")?)?;
    let registers = read_tensor_as_f32(index, "decoder.register_tokens")?;
    let norm_out_w = read_tensor_as_f32(index, "decoder.norm_out.weight")?;
    let norm_out_b = read_tensor_as_f32(index, "decoder.norm_out.bias")?;
    let proj_out_w = ctx.buffer_from_slice(&read_tensor_as_f32(index, "decoder.proj_out.weight")?)?;
    let proj_out_b = ctx.buffer_from_slice(&read_tensor_as_f32(index, "decoder.proj_out.bias")?)?;
    Ok(VaeGlobalWeights {
        post_w,
        post_b,
        proj_in_w,
        proj_in_b,
        registers,
        norm_out_w,
        norm_out_b,
        proj_out_w,
        proj_out_b,
    })
}

fn load_vae_block(
    ctx: &MetalContext,
    index: &SafetensorsIndex,
    idx: usize,
    use_bf16_nax: bool,
) -> Result<VaeBlockWeights, MetalError> {
    let p = format!("decoder.transformer_blocks.{idx}.");
    let load_w = |suffix: &str| -> Result<MetalBuffer, MetalError> {
        let name = format!("{p}{suffix}");
        if use_bf16_nax {
            let v: Vec<bf16> = read_tensor_as_bf16(index, &name)?;
            ctx.buffer_from_slice(&v)
        } else {
            let v: Vec<f16> = read_tensor_as_f16(index, &name)?;
            ctx.buffer_from_slice(&v)
        }
    };
    let load_b = |suffix: &str| -> Result<MetalBuffer, MetalError> {
        let name = format!("{p}{suffix}");
        if use_bf16_nax {
            ctx.buffer_from_slice(&read_tensor_as_f32(index, &name)?)
        } else {
            ctx.buffer_from_slice(&read_tensor_as_f16(index, &name)?)
        }
    };

    Ok(VaeBlockWeights {
        norm1: ctx.buffer_from_slice(&read_tensor_as_f32(index, &format!("{p}norm1.weight"))?)?,
        q_w: load_w("attn.to_q.weight")?,
        q_b: load_b("attn.to_q.bias")?,
        k_w: load_w("attn.to_k.weight")?,
        k_b: load_b("attn.to_k.bias")?,
        v_w: load_w("attn.to_v.weight")?,
        v_b: load_b("attn.to_v.bias")?,
        out_w: load_w("attn.to_out.0.weight")?,
        out_b: load_b("attn.to_out.0.bias")?,
        scale1: ctx.buffer_from_slice(&read_tensor_as_f32(index, &format!("{p}scale1"))?)?,
        norm2: ctx.buffer_from_slice(&read_tensor_as_f32(index, &format!("{p}norm2.weight"))?)?,
        // Diffusers `ff.net.0.proj` packs [up, gate], matching `rumlx_metal::swiglu_f32` directly!
        fc1_w: load_w("ff.net.0.proj.weight")?,
        fc1_b: load_b("ff.net.0.proj.bias")?,
        fc2_w: load_w("ff.net.2.weight")?,
        fc2_b: load_b("ff.net.2.bias")?,
        scale2: ctx.buffer_from_slice(&read_tensor_as_f32(index, &format!("{p}scale2"))?)?,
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

fn unpack_tile_frames(projected: &[f32], tile_lh: usize, tile_lw: usize) -> Vec<f32> {
    let pixel_h = tile_lh * SPATIAL_RATIO;
    let pixel_w = tile_lw * SPATIAL_RATIO;
    let mut rgb = vec![0.0f32; FIRST_CHUNK_FRAMES * pixel_h * pixel_w * 3];
    let mean = [0.485f32, 0.456f32, 0.406f32];
    let std = [0.229f32, 0.224f32, 0.225f32];

    for frame in 0..FIRST_CHUNK_FRAMES {
        let mut decoded_t = frame + FRAME_OFFSET;
        if frame >= 17 {
            decoded_t += 3;
        }
        let patch_t = decoded_t / 4;
        let within_t = decoded_t % 4;
        for y in 0..pixel_h {
            let py = y / SPATIAL_RATIO;
            let wy = y % SPATIAL_RATIO;
            for x in 0..pixel_w {
                let px = x / SPATIAL_RATIO;
                let wx = x % SPATIAL_RATIO;
                let patch = (patch_t * tile_lh + py) * tile_lw + px;
                let patch_base = patch * OUTPUT_PATCH;
                let dst_base = ((frame * pixel_h + y) * pixel_w + x) * 3;
                for c in 0..3 {
                    let comp = ((c * 4 + within_t) * 16 + wy) * 16 + wx;
                    let val = (projected[patch_base + comp] * std[c] + mean[c]).clamp(0.0, 1.0);
                    rgb[dst_base + c] = val;
                }
            }
        }
    }
    rgb
}

fn stitch_tiles(
    tiles: &[Vec<f32>],
    y_axis: &TileAxis,
    x_axis: &TileAxis,
    frame_count: usize,
) -> Vec<f32> {
    let full_h = y_axis.starts[y_axis.count - 1] + y_axis.length;
    let full_w = x_axis.starts[x_axis.count - 1] + x_axis.length;
    let mut rgb = vec![0.0f32; frame_count * full_h * full_w * 3];

    for ty in 0..y_axis.count {
        for tx in 0..x_axis.count {
            let idx = ty * x_axis.count + tx;
            let current = &tiles[idx];
            let above = if ty > 0 {
                Some(&tiles[idx - x_axis.count])
            } else {
                None
            };
            let left = if tx > 0 { Some(&tiles[idx - 1]) } else { None };
            let overlap_y = if ty > 0 { y_axis.overlaps[ty - 1] } else { 0 };
            let overlap_x = if tx > 0 { x_axis.overlaps[tx - 1] } else { 0 };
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

            for frame in 0..frame_count {
                for y in 0..keep_h {
                    for x in 0..keep_w {
                        let local = ((frame * y_axis.length + y) * x_axis.length + x) * 3;
                        let dst = ((frame * full_h + (y_axis.starts[ty] + y)) * full_w
                            + (x_axis.starts[tx] + x))
                            * 3;
                        for c in 0..3 {
                            let mut val = current[local + c];
                            if let Some(ab) = above
                                && y < overlap_y
                            {
                                let top = ((frame * y_axis.length
                                    + (y_axis.length - overlap_y + y))
                                    * x_axis.length
                                    + x)
                                    * 3
                                    + c;
                                let alpha = (y as f32) / (overlap_y as f32);
                                val = ab[top] * (1.0 - alpha) + val * alpha;
                            }
                            if let Some(lf) = left
                                && x < overlap_x
                            {
                                let prior = ((frame * y_axis.length + y) * x_axis.length
                                    + (x_axis.length - overlap_x + x))
                                    * 3
                                    + c;
                                let alpha = (x as f32) / (overlap_x as f32);
                                val = lf[prior] * (1.0 - alpha) + val * alpha;
                            }
                            rgb[dst + c] = val;
                        }
                    }
                }
            }
        }
    }
    rgb
}

fn scale_add_cpu(
    hidden: &mut MetalBuffer,
    branch: &MetalBuffer,
    scale: &MetalBuffer,
    rows: usize,
    width: usize,
) -> Result<(), MetalError> {
    let b = branch.as_slice::<f32>()?;
    let s = scale.as_slice::<f32>()?;
    let h = hidden.as_mut_slice::<f32>()?;
    for r in 0..rows {
        let off = r * width;
        for c in 0..width {
            h[off + c] += b[off + c] * s[c];
        }
    }
    Ok(())
}

fn layer_norm_cpu(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
    rows: usize,
    width: usize,
    eps: f32,
) {
    let inv_w = 1.0 / (width as f32);
    for r in 0..rows {
        let row = &x[r * width..(r + 1) * width];
        let dst = &mut out[r * width..(r + 1) * width];
        let mean: f32 = row.iter().copied().sum::<f32>() * inv_w;
        let var: f32 = row
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            * inv_w;
        let inv_std = 1.0 / (var + eps).sqrt();
        for c in 0..width {
            dst[c] = (row[c] - mean) * inv_std * weight[c] + bias[c];
        }
    }
}
