//! Native Metal Stereo 32 kHz Audio VAE Decoder (`AutoencoderKLMiniMaxH3Audio`).
//!
//! Matches `inf/h3-metal/h3_audio_vae.c`:
//! - Denormalizes `[32, 2, T]` latents using `audio_vae/config.json` `latents_mean` / `latents_std`.
//! - Runs `dec_in_proj` (1x1 Conv1d 32->2048) -> `decoder.conv_pre` (weight-norm k=7 2048->1024).
//! - Runs 7 BigVGAN upsampling stages (`rates = [5, 5, 2, 2, 2, 2, 2]`, `kernels = [9, 9, 4, 4, 4, 4, 4]`,
//!   total upsample = 800x -> 32,000 Hz stereo) with 3 parallel dilated ResBlocks (`k = [3, 7, 11]`,
//!   `dilations = [1, 3, 5]`) and fused BigVGAN alias-free SnakeBeta activations.
//! - Uses `rumlx_metal::gemm_f32_mps` (im2col / col2im GEMM) for all 1D convolutions and
//!   transposed convolutions on GPU, with multi-threaded alias-free SnakeBeta.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use rumlx_core::TraceRegistry;
use rumlx_metal::{
    MetalBuffer, MetalCommandStream, MetalContext, MetalError, SafetensorsIndex, gemm_f32_mps,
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

/// Pre-folded & GEMM-transposed GPU ConvTranspose1d weight + optional host bias.
struct FoldedConvTranspose1dGpu {
    w_buf: MetalBuffer,
    bias: Option<Vec<f32>>,
}

struct AudioResPairWeights {
    act0_alphas: Vec<f32>,
    act0_inv_betas: Vec<f32>,
    conv1: FoldedConv1dGpu,
    act1_alphas: Vec<f32>,
    act1_inv_betas: Vec<f32>,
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
    up_filter: [f32; 12],
    down_filter: [f32; 12],
    dec_in_proj: FoldedConv1dGpu,
    conv_pre: FoldedConv1dGpu,
    stages: Vec<AudioStageWeights>,
    post_alphas: Vec<f32>,
    post_inv_betas: Vec<f32>,
    conv_post: FoldedConv1dGpu,
}

impl PreFoldedAudioVaeWeights {
    fn load(ctx: &MetalContext, audio_dir: &Path) -> Result<Self, MetalError> {
        let index = SafetensorsIndex::open_dir(audio_dir)?;

        let up_filter_v = read_tensor_as_f32(&index, "decoder.activation_post.upsample.filter")?;
        let down_filter_v =
            read_tensor_as_f32(&index, "decoder.activation_post.downsample.lowpass.filter")?;
        if up_filter_v.len() != 12 || down_filter_v.len() != 12 {
            return Err(MetalError::InvalidShape(
                "audio VAE anti-aliasing filter must have 12 taps".to_string(),
            ));
        }
        let mut up_filter = [0.0f32; 12];
        let mut down_filter = [0.0f32; 12];
        up_filter.copy_from_slice(&up_filter_v);
        down_filter.copy_from_slice(&down_filter_v);

        let proj_w = read_tensor_as_f32(&index, "dec_in_proj.weight")?;
        let proj_b = read_tensor_as_f32(&index, "dec_in_proj.bias")?;
        let dec_in_proj = pack_conv1d_gpu(ctx, &proj_w, Some(&proj_b), LATENT_CHANNELS, LATENT_DIM, 1)?;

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
            let up = pack_conv_transpose1d_gpu(ctx, &up_w, up_b, in_ch, out_ch, k_up)?;

            let mut resblocks = Vec::with_capacity(RESBLOCKS);
            for (rb, &rk) in RESIDUAL_KERNELS.iter().enumerate() {
                let global_rb = stage * RESBLOCKS + rb;
                let mut pairs = Vec::with_capacity(RESIDUAL_PAIRS);
                for pair in 0..RESIDUAL_PAIRS {
                    let act0_pfx =
                        format!("decoder.resblocks.{global_rb}.activations.{}", pair * 2);
                    let (act0_alphas, act0_inv_betas) = load_snake_params(&index, &act0_pfx)?;

                    let c1_pfx = format!("decoder.resblocks.{global_rb}.convs1.{pair}");
                    let (c1_w, c1_b) =
                        load_weight_norm_conv(&index, &c1_pfx, out_ch, out_ch * rk, true)?;
                    let conv1 = pack_conv1d_gpu(ctx, &c1_w, c1_b.as_deref(), out_ch, out_ch, rk)?;

                    let act1_pfx =
                        format!("decoder.resblocks.{global_rb}.activations.{}", pair * 2 + 1);
                    let (act1_alphas, act1_inv_betas) = load_snake_params(&index, &act1_pfx)?;

                    let c2_pfx = format!("decoder.resblocks.{global_rb}.convs2.{pair}");
                    let (c2_w, c2_b) =
                        load_weight_norm_conv(&index, &c2_pfx, out_ch, out_ch * rk, true)?;
                    let conv2 = pack_conv1d_gpu(ctx, &c2_w, c2_b.as_deref(), out_ch, out_ch, rk)?;

                    pairs.push(AudioResPairWeights {
                        act0_alphas,
                        act0_inv_betas,
                        conv1,
                        act1_alphas,
                        act1_inv_betas,
                        conv2,
                    });
                }
                resblocks.push(AudioResBlockWeights { pairs });
            }
            stages.push(AudioStageWeights { up, resblocks });
        }

        let (post_alphas, post_inv_betas) = load_snake_params(&index, "decoder.activation_post")?;
        let (post_w, _) = load_weight_norm_conv(&index, "decoder.conv_post", 1, 8 * 7, false)?;
        let conv_post = pack_conv1d_gpu(ctx, &post_w, None, 8, 1, 7)?;

        Ok(Self {
            up_filter,
            down_filter,
            dec_in_proj,
            conv_pre,
            stages,
            post_alphas,
            post_inv_betas,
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
            tracing::info!("loaded pre-folded hot-resident Audio VAE decoder");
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

    /// Decodes a normalized audio latent `[32, 2, latent_length]` into interleaved stereo 32 kHz PCM.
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

        let mut stream = self.ctx.new_stream()?;

        // 1. Denormalize & transpose `[32, 2, L]` -> `[2, L, 32]`
        let mut hidden = Vec::with_capacity(STEREO * latent_length * LATENT_CHANNELS);
        for side in 0..STEREO {
            for t in 0..latent_length {
                for c in 0..LATENT_CHANNELS {
                    let src = (c * STEREO + side) * latent_length + t;
                    hidden.push(normalized_latent[src] * self.latent_std[c] + self.latent_mean[c]);
                }
            }
        }

        // 2. dec_in_proj (1x1 Conv1d 32 -> 2048) + decoder.conv_pre (k=7, pad=3, 2048 -> 1024)
        let projected = conv1d_gpu(
            &self.ctx,
            &mut stream,
            &hidden,
            &w.dec_in_proj,
            STEREO,
            latent_length,
            LATENT_CHANNELS,
            LATENT_DIM,
            1,
            0,
            1,
        )?;

        let mut cur = conv1d_gpu(
            &self.ctx,
            &mut stream,
            &projected,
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

        // 3. Seven BigVGAN upsampling stages + 3 parallel dilated ResBlocks each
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

            let (upsampled, next_len) = conv_transpose1d_gpu(
                &self.ctx,
                &mut stream,
                &cur,
                &st_w.up,
                STEREO,
                cur_len,
                in_ch,
                out_ch,
                k_up,
                rate,
                pad_up,
            )?;

            let mut sum = vec![0.0f32; STEREO * next_len * out_ch];
            for (rb, &rk) in RESIDUAL_KERNELS.iter().enumerate() {
                let rb_w = &st_w.resblocks[rb];
                let mut x = upsampled.clone();
                for (pair, &dil) in RESIDUAL_DILATIONS.iter().enumerate() {
                    let pair_w = &rb_w.pairs[pair];
                    let act0 = alias_free_snake_cpu(
                        &x,
                        &pair_w.act0_alphas,
                        &pair_w.act0_inv_betas,
                        &w.up_filter,
                        &w.down_filter,
                        STEREO,
                        next_len,
                        out_ch,
                    );

                    let pad1 = dil * (rk - 1) / 2;
                    let h1 = conv1d_gpu(
                        &self.ctx,
                        &mut stream,
                        &act0,
                        &pair_w.conv1,
                        STEREO,
                        next_len,
                        out_ch,
                        out_ch,
                        rk,
                        pad1,
                        dil,
                    )?;

                    let act1 = alias_free_snake_cpu(
                        &h1,
                        &pair_w.act1_alphas,
                        &pair_w.act1_inv_betas,
                        &w.up_filter,
                        &w.down_filter,
                        STEREO,
                        next_len,
                        out_ch,
                    );

                    let h2 = conv1d_gpu(
                        &self.ctx,
                        &mut stream,
                        &act1,
                        &pair_w.conv2,
                        STEREO,
                        next_len,
                        out_ch,
                        out_ch,
                        rk,
                        (rk - 1) / 2,
                        1,
                    )?;

                    for (dst, &src) in x.iter_mut().zip(h2.iter()) {
                        *dst += src;
                    }
                }
                for (acc, &val) in sum.iter_mut().zip(x.iter()) {
                    *acc += val;
                }
            }

            let inv_rb = 1.0f32 / (RESBLOCKS as f32);
            for v in &mut sum {
                *v *= inv_rb;
            }
            cur = sum;
            cur_len = next_len;
        }

        debug_assert_eq!(cur_len, latent_length * FASTH3_AUDIO_HOP_LENGTH);

        // 4. decoder.activation_post (8 ch) -> decoder.conv_post (8 -> 1, k=7, pad=3, no bias) -> clip
        let post_act = alias_free_snake_cpu(
            &cur,
            &w.post_alphas,
            &w.post_inv_betas,
            &w.up_filter,
            &w.down_filter,
            STEREO,
            cur_len,
            8,
        );
        let planar = conv1d_gpu(
            &self.ctx,
            &mut stream,
            &post_act,
            &w.conv_post,
            STEREO,
            cur_len,
            8,
            1,
            7,
            3,
            1,
        )?;

        // Interleave `[2, cur_len]` planar -> `[cur_len, 2]` interleaved PCM clamped to [-1, 1]
        let mut interleaved = vec![0.0f32; cur_len * STEREO];
        for t in 0..cur_len {
            interleaved[t * 2] = planar[t].clamp(-1.0, 1.0);
            interleaved[t * 2 + 1] = planar[cur_len + t].clamp(-1.0, 1.0);
        }

        Ok(DecodedAudioWaveform {
            sample_rate: FASTH3_AUDIO_SAMPLE_RATE,
            channels: STEREO as u32,
            frames: cur_len,
            interleaved_pcm: interleaved,
        })
    }
}

fn load_snake_params(
    index: &SafetensorsIndex,
    prefix: &str,
) -> Result<(Vec<f32>, Vec<f32>), MetalError> {
    let alpha_log = read_tensor_as_f32(index, &format!("{prefix}.act.alpha"))?;
    let beta_log = read_tensor_as_f32(index, &format!("{prefix}.act.beta"))?;
    let alphas: Vec<f32> = alpha_log.iter().map(|&v| v.exp()).collect();
    let inv_betas: Vec<f32> = beta_log.iter().map(|&v| 1.0 / (v.exp() + 1e-9)).collect();
    Ok((alphas, inv_betas))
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
    bias: Option<Vec<f32>>,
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
    Ok(FoldedConvTranspose1dGpu { w_buf, bias })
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

/// GPU-accelerated 1D convolution via im2col + `gemm_f32_mps` using pre-packed GPU weights.
/// Input/output layout: `[batch, length, channels]`.
#[allow(clippy::too_many_arguments)]
fn conv1d_gpu(
    ctx: &MetalContext,
    stream: &mut MetalCommandStream,
    input: &[f32],
    layer: &FoldedConv1dGpu,
    batch: usize,
    length: usize,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    padding: usize,
    dilation: usize,
) -> Result<Vec<f32>, MetalError> {
    let m = batch * length;
    let k_dim = kernel * c_in;

    // Build im2col `[batch * length, kernel * c_in]`
    let mut col = vec![0.0f32; m * k_dim];
    for b in 0..batch {
        for t in 0..length {
            let row_base = (b * length + t) * k_dim;
            for ki in 0..kernel {
                let src_t = (t as isize) + (ki * dilation) as isize - (padding as isize);
                if src_t >= 0 && (src_t as usize) < length {
                    let src_off = (b * length + src_t as usize) * c_in;
                    col[row_base + ki * c_in..row_base + (ki + 1) * c_in]
                        .copy_from_slice(&input[src_off..src_off + c_in]);
                }
            }
        }
    }

    let a_buf = ctx.buffer_from_slice(&col)?;
    let out_buf = ctx.alloc_shared(m * c_out * 4)?;
    gemm_f32_mps(
        stream,
        &a_buf,
        &layer.w_buf,
        &out_buf,
        m,
        c_out,
        k_dim,
        layer.b_buf.as_ref(),
    )?;
    stream.sync()?;
    Ok(out_buf.as_slice::<f32>()?.to_vec())
}

/// GPU-accelerated 1D transposed convolution via `gemm_f32_mps` + col2im scatter-add
/// using pre-packed GPU weights.
#[allow(clippy::too_many_arguments)]
fn conv_transpose1d_gpu(
    ctx: &MetalContext,
    stream: &mut MetalCommandStream,
    input: &[f32],
    layer: &FoldedConvTranspose1dGpu,
    batch: usize,
    length: usize,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
) -> Result<(Vec<f32>, usize), MetalError> {
    let out_len = (length - 1) * stride + kernel - 2 * padding;
    let m = batch * length;
    let n = kernel * c_out;

    let a_buf = ctx.buffer_from_slice(input)?;
    let col_buf = ctx.alloc_shared(m * n * 4)?;
    gemm_f32_mps(stream, &a_buf, &layer.w_buf, &col_buf, m, n, c_in, None)?;
    stream.sync()?;

    let col = col_buf.as_slice::<f32>()?;
    let mut out = vec![0.0f32; batch * out_len * c_out];
    if let Some(ref b_vec) = layer.bias {
        for b in 0..batch {
            for t in 0..out_len {
                let off = (b * out_len + t) * c_out;
                out[off..off + c_out].copy_from_slice(b_vec);
            }
        }
    }
    for b in 0..batch {
        for t_in in 0..length {
            let col_row = (b * length + t_in) * n;
            for ki in 0..kernel {
                let t_out = (t_in * stride + ki) as isize - (padding as isize);
                if t_out >= 0 && (t_out as usize) < out_len {
                    let dst_off = (b * out_len + t_out as usize) * c_out;
                    let src_off = col_row + ki * c_out;
                    for co in 0..c_out {
                        out[dst_off + co] += col[src_off + co];
                    }
                }
            }
        }
    }
    Ok((out, out_len))
}

/// Fused BigVGAN 2x upsample -> SnakeBeta -> 2x low-pass downsample matching
/// `inf/h3-metal/h3_shaders.metal:836-875` bit-for-bit, parallelized across threads.
#[allow(clippy::too_many_arguments)]
fn alias_free_snake_cpu(
    input: &[f32],
    alphas: &[f32],
    inv_betas: &[f32],
    up_filter: &[f32; 12],
    down_filter: &[f32; 12],
    batch: usize,
    length: usize,
    channels: usize,
) -> Vec<f32> {
    let up2: [f32; 12] = std::array::from_fn(|k| 2.0 * up_filter[k]);
    let mut output = vec![0.0f32; batch * length * channels];

    let max_t = (length as isize) - 1;
    let max_up_t = ((length * 2) as isize) - 1;

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16);
    let total_rows = batch * length;
    let chunk_rows = total_rows.div_ceil(n_threads).max(1);

    std::thread::scope(|s| {
        for (chunk_idx, out_chunk) in output.chunks_mut(chunk_rows * channels).enumerate() {
            let start_row = chunk_idx * chunk_rows;
            let num_rows = out_chunk.len() / channels;
            let alphas_ref = alphas;
            let inv_betas_ref = inv_betas;
            s.spawn(move || {
                for local_r in 0..num_rows {
                    let global_r = start_row + local_r;
                    let b = global_r / length;
                    let t = global_r % length;
                    let b_base = b * length;
                    let dst_row = &mut out_chunk[local_r * channels..(local_r + 1) * channels];

                    // Precompute the 12 down_k taps' source indices for this time step `t`!
                    for (down_k, &df) in down_filter.iter().enumerate() {
                        let up_t = ((t * 2) as isize + down_k as isize - 5).clamp(0, max_up_t);
                        let raw_t = up_t + 15;
                        // Only up_k matching parity of raw_t contribute (6 taps!).
                        let parity = (raw_t & 1) as usize;
                        let mut taps = [(0usize, 0.0f32); 6];
                        let mut tap_count = 0usize;
                        let mut up_k = parity;
                        while up_k < 12 {
                            let num = raw_t - up_k as isize;
                            if num >= 0 {
                                let src_t = ((num / 2) - 5).clamp(0, max_t) as usize;
                                taps[tap_count] = ((b_base + src_t) * channels, up2[up_k]);
                                tap_count += 1;
                            }
                            up_k += 2;
                        }

                        for c in 0..channels {
                            let mut upsampled = 0.0f32;
                            for &(base, w) in &taps[..tap_count] {
                                upsampled += input[base + c] * w;
                            }
                            let sine = (alphas_ref[c] * upsampled).sin();
                            let activated = upsampled + sine * sine * inv_betas_ref[c];
                            dst_row[c] += activated * df;
                        }
                    }
                }
            });
        }
    });

    output
}
