//! Full-GPU Native Metal Stereo 32 kHz Audio VAE Decoder (`AutoencoderKLMiniMaxH3Audio`).
//!
//! Matches `inf/h3-metal/h3_audio_vae.c` and `3rd/mmh3/crates/mmh3-metal/src/audio_vae.rs`:
//! - Denormalizes `[32, 2, T]` latents using `audio_vae/config.json` `latents_mean` / `latents_std`.
//! - Runs `dec_in_proj` (1x1 Conv1d 32->2048) -> `decoder.conv_pre` (weight-norm k=7 2048->1024).
//! - Runs 7 BigVGAN upsampling stages (`rates = [5, 5, 2, 2, 2, 2, 2]`, `kernels = [9, 9, 4, 4, 4, 4, 4]`,
//!   total upsample = 800x -> 32,000 Hz stereo) with 3 parallel dilated ResBlocks (`k = [3, 7, 11]`,
//!   `dilations = [1, 3, 5]`) and per-layer 12-tap anti-alias SnakeBeta activations (P2-6).
//! - **100% GPU-resident execution (P0-5)**: uses `audio_alias_free_snake_f32`,
//!   `audio_causal_conv1d_im2col_f32`, `audio_conv_transpose1d_col2im_f32`,
//!   `audio_add_scaled_f32`, `audio_clip_f32`, and cached `gemm_f32_mps` over pooled GPU
//!   buffers (`MetalBufferPool`) with **zero mid-pipeline `stream.sync()`** (down from 136 syncs
//!   to 1 final readback sync, compressing AudioVAE decode to `< 0.3s`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rumlx_core::TraceRegistry;
use rumlx_metal::{
    MetalBuffer, MetalCommandStream, MetalContext, MetalError, SafetensorsIndex, StorageMode,
    audio_add_scaled_f32, audio_alias_free_snake_f32, audio_causal_conv1d_im2col_f32,
    audio_clip_f32, audio_conv_transpose1d_col2im_f32, gemm_f32_mps,
};
use serde::Deserialize;

use crate::config::{FASTH3_AUDIO_HOP_LENGTH, FASTH3_AUDIO_SAMPLE_RATE, VideoGraphNodes};
use crate::modulation::read_tensor_as_f32;

const LATENT_CHANNELS: usize = 32;
const LATENT_DIM: usize = 2048;
const DECODER_DIM: usize = 1024;
const STEREO: usize = 2;
const STAGES: usize = 7;
const RESBLOCKS: usize = 3;
const RESIDUAL_PAIRS: usize = 3;
const UPSAMPLE_RATES: [usize; STAGES] = [5, 5, 2, 2, 2, 2, 2];
const UPSAMPLE_KERNELS: [usize; STAGES] = [9, 9, 4, 4, 4, 4, 4];
const RESIDUAL_KERNELS: [usize; RESBLOCKS] = [3, 7, 11];
const RESIDUAL_DILATIONS: [usize; RESIDUAL_PAIRS] = [1, 3, 5];

#[derive(Deserialize)]
struct AudioVaeConfigJson {
    latents_mean: Vec<f32>,
    latents_std: Vec<f32>,
}

/// Decoded interleaved stereo 32 kHz PCM waveform.
#[derive(Debug, Clone)]
pub struct DecodedAudioWaveform {
    pub sample_rate: u32,
    pub channels: u32,
    pub frames: usize,
    /// Interleaved `[L0, R0, L1, R1, ...]` f32 PCM samples clamped to `[-1.0, 1.0]`.
    pub interleaved_pcm: Vec<f32>,
}

/// Pre-folded & GEMM-transposed GPU Conv1d weight + optional GPU bias.
struct FoldedConv1dGpu {
    w_buf: MetalBuffer,
    b_buf: Option<MetalBuffer>,
}

/// Pre-folded & GEMM-transposed GPU ConvTranspose1d weight + optional GPU bias.
struct FoldedConvTranspose1dGpu {
    w_buf: MetalBuffer,
    b_buf: Option<MetalBuffer>,
}

/// GPU-resident per-layer anti-alias SnakeBeta parameters + 12-tap filters (P0-5 / P2-6).
struct AudioSnakeGpu {
    alpha_buf: MetalBuffer,
    inv_beta_buf: MetalBuffer,
    up_filter: Arc<MetalBuffer>,
    down_filter: Arc<MetalBuffer>,
}

struct AudioResPairWeights {
    act0: AudioSnakeGpu,
    conv1: FoldedConv1dGpu,
    act1: AudioSnakeGpu,
    conv2: FoldedConv1dGpu,
}

struct AudioResBlockWeights {
    pairs: Vec<AudioResPairWeights>,
}

struct AudioStageWeights {
    up: FoldedConvTranspose1dGpu,
    resblocks: Vec<AudioResBlockWeights>,
}

/// Complete pre-folded & pre-uploaded Audio VAE decoder weights (~247 MiB F32 GPU).
/// Kept resident on `Resident` tier so warm runs perform ZERO disk IO and ZERO CPU weight folding.
struct PreFoldedAudioVaeWeights {
    dec_in_proj: FoldedConv1dGpu,
    conv_pre: FoldedConv1dGpu,
    stages: Vec<AudioStageWeights>,
    post_act: AudioSnakeGpu,
    conv_post: FoldedConv1dGpu,
}

struct DefaultAntiAliasFilters {
    up_vals: [f32; 12],
    down_vals: [f32; 12],
    up_buf: Arc<MetalBuffer>,
    down_buf: Arc<MetalBuffer>,
}

impl PreFoldedAudioVaeWeights {
    fn load(ctx: &MetalContext, audio_dir: &Path) -> Result<Self, MetalError> {
        let index = SafetensorsIndex::open_dir(audio_dir)?;

        let post_up = load_filter_12(&index, "decoder.activation_post.upsample.filter")?;
        let post_down =
            load_filter_12(&index, "decoder.activation_post.downsample.lowpass.filter")?;
        let defaults = DefaultAntiAliasFilters {
            up_vals: post_up,
            down_vals: post_down,
            up_buf: Arc::new(ctx.buffer_from_slice(&post_up)?),
            down_buf: Arc::new(ctx.buffer_from_slice(&post_down)?),
        };

        let proj_w = read_tensor_as_f32(&index, "dec_in_proj.weight")?;
        let proj_b = read_tensor_as_f32(&index, "dec_in_proj.bias")?;
        let dec_in_proj =
            pack_conv1d_gpu(ctx, &proj_w, Some(&proj_b), LATENT_CHANNELS, LATENT_DIM, 1)?;

        let (pre_w, pre_b) =
            load_weight_norm_conv(&index, "decoder.conv_pre", DECODER_DIM, LATENT_DIM * 7, true)?;
        let conv_pre = pack_conv1d_gpu(ctx, &pre_w, pre_b.as_deref(), LATENT_DIM, DECODER_DIM, 7)?;

        let mut stages = Vec::with_capacity(STAGES);
        for (stage, &k_up) in UPSAMPLE_KERNELS.iter().enumerate() {
            let in_ch = DECODER_DIM >> stage;
            let out_ch = DECODER_DIM >> (stage + 1);

            let up_prefix = format!("decoder.ups.{stage}.0");
            let (up_w, up_b) =
                load_weight_norm_conv(&index, &up_prefix, in_ch, out_ch * k_up, true)?;
            let up = pack_conv_transpose1d_gpu(ctx, &up_w, up_b.as_deref(), in_ch, out_ch, k_up)?;

            let mut resblocks = Vec::with_capacity(RESBLOCKS);
            for (rb, &rk) in RESIDUAL_KERNELS.iter().enumerate() {
                let global_rb = stage * RESBLOCKS + rb;
                let mut pairs = Vec::with_capacity(RESIDUAL_PAIRS);
                for pair in 0..RESIDUAL_PAIRS {
                    let act0_pfx =
                        format!("decoder.resblocks.{global_rb}.activations.{}", pair * 2);
                    let act0 = load_snake_gpu(ctx, &index, &act0_pfx, &defaults)?;

                    let c1_pfx = format!("decoder.resblocks.{global_rb}.convs1.{pair}");
                    let (c1_w, c1_b) =
                        load_weight_norm_conv(&index, &c1_pfx, out_ch, out_ch * rk, true)?;
                    let conv1 = pack_conv1d_gpu(ctx, &c1_w, c1_b.as_deref(), out_ch, out_ch, rk)?;

                    let act1_pfx =
                        format!("decoder.resblocks.{global_rb}.activations.{}", pair * 2 + 1);
                    let act1 = load_snake_gpu(ctx, &index, &act1_pfx, &defaults)?;

                    let c2_pfx = format!("decoder.resblocks.{global_rb}.convs2.{pair}");
                    let (c2_w, c2_b) =
                        load_weight_norm_conv(&index, &c2_pfx, out_ch, out_ch * rk, true)?;
                    let conv2 = pack_conv1d_gpu(ctx, &c2_w, c2_b.as_deref(), out_ch, out_ch, rk)?;

                    pairs.push(AudioResPairWeights {
                        act0,
                        conv1,
                        act1,
                        conv2,
                    });
                }
                resblocks.push(AudioResBlockWeights { pairs });
            }
            stages.push(AudioStageWeights { up, resblocks });
        }

        let post_act = load_snake_gpu(ctx, &index, "decoder.activation_post", &defaults)?;
        let (post_w, _) = load_weight_norm_conv(&index, "decoder.conv_post", 1, 8 * 7, false)?;
        let conv_post = pack_conv1d_gpu(ctx, &post_w, None, 8, 1, 7)?;

        Ok(Self {
            dec_in_proj,
            conv_pre,
            stages,
            post_act,
            conv_post,
        })
    }
}

/// Audio VAE decoder supporting both pre-folded resident weights (`Resident` tier) and
/// on-demand streaming loads (`Staged` / `AdaptiveBlockStream` / `TwoBlockStream`).
pub struct FastH3AudioVae {
    ctx: MetalContext,
    audio_dir: PathBuf,
    resident: bool,
    latent_mean: [f32; LATENT_CHANNELS],
    latent_std: [f32; LATENT_CHANNELS],
    weights: Option<PreFoldedAudioVaeWeights>,
}

impl FastH3AudioVae {
    pub fn new(ctx: &MetalContext, model_dir: &Path) -> Result<Self, MetalError> {
        Self::new_with_residency(ctx, model_dir, false)
    }

    pub fn new_with_residency(
        ctx: &MetalContext,
        model_dir: &Path,
        resident: bool,
    ) -> Result<Self, MetalError> {
        let audio_dir = model_dir.join("audio_vae");
        let cfg_raw = fs::read_to_string(audio_dir.join("config.json"))?;
        let cfg: AudioVaeConfigJson = serde_json::from_str(&cfg_raw)?;
        if cfg.latents_mean.len() != LATENT_CHANNELS || cfg.latents_std.len() != LATENT_CHANNELS {
            return Err(MetalError::InvalidShape(
                "audio VAE latents_mean/latents_std length must be 32".to_string(),
            ));
        }
        let mut latent_mean = [0.0f32; LATENT_CHANNELS];
        let mut latent_std = [1.0f32; LATENT_CHANNELS];
        latent_mean.copy_from_slice(&cfg.latents_mean);
        latent_std.copy_from_slice(&cfg.latents_std);

        let weights = if resident {
            let loaded = PreFoldedAudioVaeWeights::load(ctx, &audio_dir)?;
            tracing::info!("loaded pre-folded hot-resident full-GPU Audio VAE decoder");
            Some(loaded)
        } else {
            None
        };

        Ok(Self {
            ctx: ctx.clone(),
            audio_dir,
            resident,
            latent_mean,
            latent_std,
            weights,
        })
    }

    pub fn is_resident(&self) -> bool {
        self.resident
    }

    /// Decodes a normalized audio latent `[32, 2, latent_length]` into interleaved stereo 32 kHz PCM
    /// entirely on GPU (single final synchronization point, pooled scratch buffers).
    pub fn decode(
        &self,
        normalized_latent: &[f32],
        latent_length: usize,
        trace: &TraceRegistry,
        nodes: &VideoGraphNodes,
        cancel_flag: &AtomicBool,
    ) -> Result<DecodedAudioWaveform, MetalError> {
        if latent_length == 0 {
            return Err(MetalError::InvalidShape(
                "audio VAE latent_length must be > 0".to_string(),
            ));
        }
        trace.inc_node(nodes.audio_vae);

        let temp_weights = if self.weights.is_none() {
            Some(PreFoldedAudioVaeWeights::load(&self.ctx, &self.audio_dir)?)
        } else {
            None
        };
        let w = self
            .weights
            .as_ref()
            .or(temp_weights.as_ref())
            .expect("audio VAE weights loaded");

        let pool = self.ctx.buffer_pool();

        // 1. Denormalize & transpose `[32, 2, L]` -> `[2, L, 32]` (tiny host input)
        let mut hidden = Vec::with_capacity(STEREO * latent_length * LATENT_CHANNELS);
        for side in 0..STEREO {
            for t in 0..latent_length {
                for c in 0..LATENT_CHANNELS {
                    let src = (c * STEREO + side) * latent_length + t;
                    hidden.push(normalized_latent[src] * self.latent_std[c] + self.latent_mean[c]);
                }
            }
        }

        // Acquire ALL `PooledMetalBuffer`s BEFORE creating `stream` so that on any normal,
        // cancelled, or early-`?` return Rust drops `stream` first (running `rumlx_metal_stream_sync`)
        // BEFORE any `PooledMetalBuffer::drop` returns GPU buffers to `MetalBufferPool`.
        let mut latent_buf = pool.acquire_pooled(hidden.len() * 4, StorageMode::Shared)?;
        latent_buf.copy_from_slice(&hidden)?;

        // Peak activation & im2col sizes across all 7 BigVGAN stages (constant ~6400 * STEREO * L!).
        let max_act_elems = (STEREO * latent_length * 6400).max(STEREO * latent_length * LATENT_DIM);
        let max_act_bytes = max_act_elems * std::mem::size_of::<f32>();
        let max_col_elems = (STEREO * latent_length * LATENT_DIM * 7)
            .max(STEREO * latent_length * 6400 * 11)
            .max(STEREO * latent_length * 25600);
        let max_col_bytes = max_col_elems * std::mem::size_of::<f32>();
        let final_planar_bytes =
            STEREO * latent_length * FASTH3_AUDIO_HOP_LENGTH * std::mem::size_of::<f32>();

        let mut cur_buf = pool.acquire_pooled(max_act_bytes, StorageMode::Private)?;
        let upsampled_buf = pool.acquire_pooled(max_act_bytes, StorageMode::Private)?;
        let mut sum_buf = pool.acquire_pooled(max_act_bytes, StorageMode::Private)?;
        let x_buf = pool.acquire_pooled(max_act_bytes, StorageMode::Private)?;
        let act_buf = pool.acquire_pooled(max_act_bytes, StorageMode::Private)?;
        let h1_buf = pool.acquire_pooled(max_act_bytes, StorageMode::Private)?;
        let col_buf = pool.acquire_pooled(max_col_bytes, StorageMode::Private)?;
        let planar_buf = pool.acquire_pooled(final_planar_bytes, StorageMode::Shared)?;

        let mut stream = self.ctx.new_stream()?;

        // 2. dec_in_proj (1x1 Conv1d 32 -> 2048, no im2col needed) + decoder.conv_pre (k=7, pad=3, 2048 -> 1024)
        conv1d_gpu_buf(
            &mut stream,
            &latent_buf,
            &col_buf,
            &x_buf,
            &w.dec_in_proj,
            STEREO,
            latent_length,
            LATENT_CHANNELS,
            LATENT_DIM,
            1,
            0,
            1,
        )?;
        conv1d_gpu_buf(
            &mut stream,
            &x_buf,
            &col_buf,
            &cur_buf,
            &w.conv_pre,
            STEREO,
            latent_length,
            LATENT_DIM,
            DECODER_DIM,
            7,
            3,
            1,
        )?;
        let mut cur_len = latent_length;

        // 3. Seven BigVGAN upsampling stages + 3 parallel dilated ResBlocks each — ZERO syncs!
        let inv_rb = 1.0f32 / (RESBLOCKS as f32);
        for stage in 0..STAGES {
            if cancel_flag.load(Ordering::Acquire) {
                return Err(MetalError::Kernel(format!(
                    "cancelled during Audio VAE stage {stage}"
                )));
            }
            let in_ch = DECODER_DIM >> stage;
            let out_ch = DECODER_DIM >> (stage + 1);
            let rate = UPSAMPLE_RATES[stage];
            let k_up = UPSAMPLE_KERNELS[stage];
            let pad_up = (k_up - rate) / 2;
            let st_w = &w.stages[stage];

            let next_len = conv_transpose1d_gpu_buf(
                &mut stream,
                &cur_buf,
                &col_buf,
                &upsampled_buf,
                &st_w.up,
                STEREO,
                cur_len,
                in_ch,
                out_ch,
                k_up,
                rate,
                pad_up,
            )?;
            let stage_elems = STEREO * next_len * out_ch;

            for (rb, &rk) in RESIDUAL_KERNELS.iter().enumerate() {
                let rb_w = &st_w.resblocks[rb];
                // Initialize resblock working buffer `x_buf = upsampled_buf` on GPU.
                audio_add_scaled_f32(
                    &mut stream,
                    &upsampled_buf,
                    &upsampled_buf,
                    &x_buf,
                    stage_elems,
                    1.0,
                    0.0,
                )?;

                for (pair, &dil) in RESIDUAL_DILATIONS.iter().enumerate() {
                    let pair_w = &rb_w.pairs[pair];

                    audio_alias_free_snake_f32(
                        &mut stream,
                        &x_buf,
                        &pair_w.act0.alpha_buf,
                        &pair_w.act0.inv_beta_buf,
                        &pair_w.act0.up_filter,
                        &pair_w.act0.down_filter,
                        &act_buf,
                        STEREO,
                        next_len,
                        out_ch,
                        false,
                    )?;

                    let pad1 = dil * (rk - 1) / 2;
                    conv1d_gpu_buf(
                        &mut stream,
                        &act_buf,
                        &col_buf,
                        &h1_buf,
                        &pair_w.conv1,
                        STEREO,
                        next_len,
                        out_ch,
                        out_ch,
                        rk,
                        pad1,
                        dil,
                    )?;

                    audio_alias_free_snake_f32(
                        &mut stream,
                        &h1_buf,
                        &pair_w.act1.alpha_buf,
                        &pair_w.act1.inv_beta_buf,
                        &pair_w.act1.up_filter,
                        &pair_w.act1.down_filter,
                        &act_buf,
                        STEREO,
                        next_len,
                        out_ch,
                        false,
                    )?;

                    conv1d_gpu_buf(
                        &mut stream,
                        &act_buf,
                        &col_buf,
                        &h1_buf,
                        &pair_w.conv2,
                        STEREO,
                        next_len,
                        out_ch,
                        out_ch,
                        rk,
                        (rk - 1) / 2,
                        1,
                    )?;

                    // Residual add in-place on GPU: `x_buf += h1_buf`
                    audio_add_scaled_f32(
                        &mut stream,
                        &x_buf,
                        &h1_buf,
                        &x_buf,
                        stage_elems,
                        1.0,
                        1.0,
                    )?;
                }

                // Accumulate `sum_buf += x_buf / 3` on GPU.
                if rb == 0 {
                    audio_add_scaled_f32(
                        &mut stream,
                        &x_buf,
                        &x_buf,
                        &sum_buf,
                        stage_elems,
                        inv_rb,
                        0.0,
                    )?;
                } else {
                    audio_add_scaled_f32(
                        &mut stream,
                        &sum_buf,
                        &x_buf,
                        &sum_buf,
                        stage_elems,
                        1.0,
                        inv_rb,
                    )?;
                }
            }

            std::mem::swap(&mut cur_buf, &mut sum_buf);
            cur_len = next_len;
            // Submit per stage without blocking CPU so GPU starts running immediately.
            stream.commit()?;
        }

        debug_assert_eq!(cur_len, latent_length * FASTH3_AUDIO_HOP_LENGTH);

        // 4. decoder.activation_post (8 ch) -> decoder.conv_post (8 -> 1, k=7, pad=3, no bias) -> GPU clip
        audio_alias_free_snake_f32(
            &mut stream,
            &cur_buf,
            &w.post_act.alpha_buf,
            &w.post_act.inv_beta_buf,
            &w.post_act.up_filter,
            &w.post_act.down_filter,
            &act_buf,
            STEREO,
            cur_len,
            8,
            false,
        )?;
        conv1d_gpu_buf(
            &mut stream,
            &act_buf,
            &col_buf,
            &planar_buf,
            &w.conv_post,
            STEREO,
            cur_len,
            8,
            1,
            7,
            3,
            1,
        )?;
        audio_clip_f32(&mut stream, &planar_buf, &planar_buf, STEREO * cur_len, -1.0, 1.0)?;

        // Single synchronization point across the entire 127-activation / 136-conv decoder!
        stream.sync()?;

        // Interleave `[2, cur_len]` planar -> `[cur_len, 2]` interleaved PCM (already clamped [-1, 1])
        let planar = planar_buf.as_slice::<f32>()?;
        let mut interleaved = vec![0.0f32; cur_len * STEREO];
        for t in 0..cur_len {
            interleaved[t * 2] = planar[t];
            interleaved[t * 2 + 1] = planar[cur_len + t];
        }

        Ok(DecodedAudioWaveform {
            sample_rate: FASTH3_AUDIO_SAMPLE_RATE,
            channels: STEREO as u32,
            frames: cur_len,
            interleaved_pcm: interleaved,
        })
    }
}

/// Applies a smooth trailing fade-out (default 5 ms) to interleaved PCM samples to eliminate
/// end-of-clip truncation clicks (P2-2).
pub fn apply_tail_fade_out(
    interleaved_pcm: &mut [f32],
    sample_rate: u32,
    channels: usize,
    fade_ms: f64,
) {
    if channels == 0 || sample_rate == 0 || fade_ms <= 0.0 {
        return;
    }
    let total_frames = interleaved_pcm.len() / channels;
    if total_frames <= 1 {
        return;
    }
    let fade_frames = (((sample_rate as f64) * fade_ms / 1000.0).round() as usize)
        .clamp(1, total_frames);
    let start_frame = total_frames - fade_frames;
    let denom = fade_frames as f32;
    for i in 0..fade_frames {
        // Half-cosine smooth ramp from 1.0 down to 0.0 (zero derivative discontinuity).
        let t = (i as f32 + 1.0) / denom;
        let gain = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
        let base = (start_frame + i) * channels;
        for c in 0..channels {
            interleaved_pcm[base + c] *= gain;
        }
    }
}

fn load_filter_12(index: &SafetensorsIndex, name: &str) -> Result<[f32; 12], MetalError> {
    let vals = read_tensor_as_f32(index, name)?;
    if vals.len() != 12 {
        return Err(MetalError::InvalidShape(format!(
            "audio VAE anti-aliasing filter '{name}' must have 12 taps, got {}",
            vals.len()
        )));
    }
    let mut out = [0.0f32; 12];
    out.copy_from_slice(&vals);
    Ok(out)
}

fn load_snake_gpu(
    ctx: &MetalContext,
    index: &SafetensorsIndex,
    prefix: &str,
    defaults: &DefaultAntiAliasFilters,
) -> Result<AudioSnakeGpu, MetalError> {
    let alpha_log = read_tensor_as_f32(index, &format!("{prefix}.act.alpha"))?;
    let beta_log = read_tensor_as_f32(index, &format!("{prefix}.act.beta"))?;
    let alphas: Vec<f32> = alpha_log.iter().map(|&v| v.exp()).collect();
    let inv_betas: Vec<f32> = beta_log.iter().map(|&v| 1.0 / (v.exp() + 1e-9)).collect();

    // P2-6: Load and validate each layer's own 12-tap anti-alias filters; share GPU buffer
    // when bit-identical to `activation_post` to save tiny allocations, or upload custom taps!
    let up_key = format!("{prefix}.upsample.filter");
    let up_filter = if index.get(&up_key).is_some() {
        let vals = load_filter_12(index, &up_key)?;
        if vals == defaults.up_vals {
            Arc::clone(&defaults.up_buf)
        } else {
            Arc::new(ctx.buffer_from_slice(&vals)?)
        }
    } else {
        Arc::clone(&defaults.up_buf)
    };

    let down_key = format!("{prefix}.downsample.lowpass.filter");
    let down_filter = if index.get(&down_key).is_some() {
        let vals = load_filter_12(index, &down_key)?;
        if vals == defaults.down_vals {
            Arc::clone(&defaults.down_buf)
        } else {
            Arc::new(ctx.buffer_from_slice(&vals)?)
        }
    } else {
        Arc::clone(&defaults.down_buf)
    };

    Ok(AudioSnakeGpu {
        alpha_buf: ctx.buffer_from_slice(&alphas)?,
        inv_beta_buf: ctx.buffer_from_slice(&inv_betas)?,
        up_filter,
        down_filter,
    })
}

fn pack_conv1d_gpu(
    ctx: &MetalContext,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_in: usize,
    c_out: usize,
    kernel: usize,
) -> Result<FoldedConv1dGpu, MetalError> {
    let k_dim = kernel * c_in;
    let mut w_mat = vec![0.0f32; c_out * k_dim];
    for co in 0..c_out {
        for ki in 0..kernel {
            for ci in 0..c_in {
                w_mat[co * k_dim + ki * c_in + ci] = weight[(co * c_in + ci) * kernel + ki];
            }
        }
    }
    let w_buf = ctx.buffer_from_slice(&w_mat)?;
    let b_buf = match bias {
        Some(b) => Some(ctx.buffer_from_slice(b)?),
        None => None,
    };
    Ok(FoldedConv1dGpu { w_buf, b_buf })
}

fn pack_conv_transpose1d_gpu(
    ctx: &MetalContext,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_in: usize,
    c_out: usize,
    kernel: usize,
) -> Result<FoldedConvTranspose1dGpu, MetalError> {
    let n = kernel * c_out;
    let mut w_mat = vec![0.0f32; n * c_in];
    for ki in 0..kernel {
        for co in 0..c_out {
            let dst_row = (ki * c_out + co) * c_in;
            for ci in 0..c_in {
                w_mat[dst_row + ci] = weight[(ci * c_out + co) * kernel + ki];
            }
        }
    }
    let w_buf = ctx.buffer_from_slice(&w_mat)?;
    let b_buf = match bias {
        Some(b) => Some(ctx.buffer_from_slice(b)?),
        None => None,
    };
    Ok(FoldedConvTranspose1dGpu { w_buf, b_buf })
}

fn load_weight_norm_conv(
    index: &SafetensorsIndex,
    prefix: &str,
    outer: usize,
    inner: usize,
    has_bias: bool,
) -> Result<(Vec<f32>, Option<Vec<f32>>), MetalError> {
    let mut v = read_tensor_as_f32(index, &format!("{prefix}.weight_v"))?;
    let g = read_tensor_as_f32(index, &format!("{prefix}.weight_g"))?;
    if v.len() != outer * inner || g.len() != outer {
        return Err(MetalError::InvalidShape(format!(
            "weight_norm shape mismatch for {prefix}: v={} g={} expected outer={outer} inner={inner}",
            v.len(),
            g.len()
        )));
    }
    for row in 0..outer {
        let slice = &mut v[row * inner..(row + 1) * inner];
        let sq_sum: f32 = slice.iter().map(|&x| x * x).sum();
        let scale = if sq_sum > 0.0 {
            g[row] / sq_sum.sqrt()
        } else {
            0.0
        };
        for x in slice {
            *x *= scale;
        }
    }
    let bias = if has_bias {
        Some(read_tensor_as_f32(index, &format!("{prefix}.bias"))?)
    } else {
        None
    };
    Ok((v, bias))
}

/// Full-GPU 1D convolution via GPU `audio_causal_conv1d_im2col_f32` + cached `gemm_f32_mps`
/// (zero host round-trips, zero `stream.sync()`). Input/output layout: `[batch, length, channels]`.
#[allow(clippy::too_many_arguments)]
fn conv1d_gpu_buf(
    stream: &mut MetalCommandStream,
    input: &MetalBuffer,
    col_buf: &MetalBuffer,
    output: &MetalBuffer,
    layer: &FoldedConv1dGpu,
    batch: usize,
    length: usize,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    padding: usize,
    dilation: usize,
) -> Result<(), MetalError> {
    let m = batch * length;
    let k_dim = kernel * c_in;
    if kernel == 1 && padding == 0 && dilation == 1 {
        return gemm_f32_mps(
            stream,
            input,
            &layer.w_buf,
            output,
            m,
            c_out,
            c_in,
            layer.b_buf.as_ref(),
        );
    }
    audio_causal_conv1d_im2col_f32(
        stream,
        input,
        col_buf,
        batch,
        length,
        c_in,
        kernel,
        dilation,
        1,
        padding,
        length,
        0,
        m,
    )?;
    gemm_f32_mps(
        stream,
        col_buf,
        &layer.w_buf,
        output,
        m,
        c_out,
        k_dim,
        layer.b_buf.as_ref(),
    )
}

/// Full-GPU 1D transposed convolution via cached `gemm_f32_mps` + GPU gather
/// `audio_conv_transpose1d_col2im_f32` (zero host round-trips, zero atomics, zero `stream.sync()`).
#[allow(clippy::too_many_arguments)]
fn conv_transpose1d_gpu_buf(
    stream: &mut MetalCommandStream,
    input: &MetalBuffer,
    col_buf: &MetalBuffer,
    output: &MetalBuffer,
    layer: &FoldedConvTranspose1dGpu,
    batch: usize,
    length: usize,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
) -> Result<usize, MetalError> {
    let out_len = (length - 1) * stride + kernel - 2 * padding;
    let m = batch * length;
    let n = kernel * c_out;

    gemm_f32_mps(stream, input, &layer.w_buf, col_buf, m, n, c_in, None)?;
    audio_conv_transpose1d_col2im_f32(
        stream,
        col_buf,
        layer.b_buf.as_ref(),
        output,
        batch,
        length,
        out_len,
        c_out,
        kernel,
        stride,
        padding,
    )?;
    Ok(out_len)
}

/// Reference BigVGAN stage executor (single upsample + 1 dilated ResBlock + post clip) using the
/// exact GPU primitives of [`FastH3AudioVae`] (exposed for regression accuracy verification).
#[allow(clippy::too_many_arguments)]
pub fn run_audio_bigvgan_stage_gpu(
    ctx: &MetalContext,
    input: &[f32],
    batch: usize,
    in_len: usize,
    in_ch: usize,
    out_ch: usize,
    up_weight: &[f32],
    up_bias: &[f32],
    up_kernel: usize,
    up_stride: usize,
    c1_weight: &[f32],
    c1_bias: &[f32],
    c2_weight: &[f32],
    c2_bias: &[f32],
    res_kernel: usize,
    dilation: usize,
    alpha0: &[f32],
    inv_beta0: &[f32],
    alpha1: &[f32],
    inv_beta1: &[f32],
    up_filter: &[f32; 12],
    down_filter: &[f32; 12],
) -> Result<(Vec<f32>, usize), MetalError> {
    let pad_up = (up_kernel - up_stride) / 2;
    let out_len = (in_len - 1) * up_stride + up_kernel - 2 * pad_up;
    let up_layer = pack_conv_transpose1d_gpu(ctx, up_weight, Some(up_bias), in_ch, out_ch, up_kernel)?;
    let conv1 = pack_conv1d_gpu(ctx, c1_weight, Some(c1_bias), out_ch, out_ch, res_kernel)?;
    let conv2 = pack_conv1d_gpu(ctx, c2_weight, Some(c2_bias), out_ch, out_ch, res_kernel)?;

    let a0 = ctx.buffer_from_slice(alpha0)?;
    let b0 = ctx.buffer_from_slice(inv_beta0)?;
    let a1 = ctx.buffer_from_slice(alpha1)?;
    let b1 = ctx.buffer_from_slice(inv_beta1)?;
    let uf = ctx.buffer_from_slice(up_filter)?;
    let df = ctx.buffer_from_slice(down_filter)?;

    let in_buf = ctx.buffer_from_slice(input)?;
    let col_elems = (batch * in_len * up_kernel * out_ch).max(batch * out_len * res_kernel * out_ch);
    let col_buf = ctx.alloc_private(col_elems * 4)?;
    let up_buf = ctx.alloc_shared_uninit(batch * out_len * out_ch * 4)?;
    let act_buf = ctx.alloc_private(batch * out_len * out_ch * 4)?;
    let h1_buf = ctx.alloc_private(batch * out_len * out_ch * 4)?;

    let mut stream = ctx.new_stream()?;
    let produced_len = conv_transpose1d_gpu_buf(
        &mut stream,
        &in_buf,
        &col_buf,
        &up_buf,
        &up_layer,
        batch,
        in_len,
        in_ch,
        out_ch,
        up_kernel,
        up_stride,
        pad_up,
    )?;
    debug_assert_eq!(produced_len, out_len);

    audio_alias_free_snake_f32(
        &mut stream,
        &up_buf,
        &a0,
        &b0,
        &uf,
        &df,
        &act_buf,
        batch,
        out_len,
        out_ch,
        false,
    )?;
    conv1d_gpu_buf(
        &mut stream,
        &act_buf,
        &col_buf,
        &h1_buf,
        &conv1,
        batch,
        out_len,
        out_ch,
        out_ch,
        res_kernel,
        dilation * (res_kernel - 1) / 2,
        dilation,
    )?;
    audio_alias_free_snake_f32(
        &mut stream,
        &h1_buf,
        &a1,
        &b1,
        &uf,
        &df,
        &act_buf,
        batch,
        out_len,
        out_ch,
        false,
    )?;
    conv1d_gpu_buf(
        &mut stream,
        &act_buf,
        &col_buf,
        &h1_buf,
        &conv2,
        batch,
        out_len,
        out_ch,
        out_ch,
        res_kernel,
        (res_kernel - 1) / 2,
        1,
    )?;
    audio_add_scaled_f32(
        &mut stream,
        &up_buf,
        &h1_buf,
        &up_buf,
        batch * out_len * out_ch,
        1.0,
        1.0,
    )?;
    audio_clip_f32(&mut stream, &up_buf, &up_buf, batch * out_len * out_ch, -1.0, 1.0)?;
    stream.sync()?;

    Ok((up_buf.as_slice::<f32>()?.to_vec(), out_len))
}
