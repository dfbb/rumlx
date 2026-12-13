//! Precomputed 4-step `[999, 749, 500, 250]` AdaLN modulation tables with folded RMSNorm weights.
//!
//! Eliminates the 24.23 GiB `transformer_blocks.*.adaln_proj.linear.weight` matrices from
//! unified memory after a one-time streaming projection at load time, reducing resident
//! modulation memory from 24.23 GiB down to ~77 MiB (`>300x` reduction).

use std::collections::HashMap;
use std::path::Path;

use half::{bf16, f16};
use rumlx_metal::{
    GemmEpilogue, MetalBuffer, MetalCommandStream, MetalContext, MetalError, SafetensorsIndex,
    TensorDtype, cast_bf16_to_f16, gemm_bf16_nax, gemm_fp16_to_f32_mps,
};

use crate::config::{DitModelConfig, FASTH3_AUDIO_SHIFT, FASTH3_DMD_STEPS, FASTH3_VIDEO_SHIFT};

/// AdaLN modality index matching MiniMax-H3 / FastH3 `adaln_proj` output ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Modality {
    Video = 0,
    Text = 1,
    Audio = 2,
}

pub const MODALITY_COUNT: usize = 3;
pub const ADALN_SLOTS: usize = 6; // [shift1, scale1, gate1, shift2, scale2, gate2]

/// Shifted rectified-flow sigma schedules for video (`shift = 12.0`) and audio (`shift = 3.0`).
#[derive(Debug, Clone, PartialEq)]
pub struct FastH3SigmaSchedule {
    pub steps: usize,
    pub dmd_steps: Vec<u32>,
    /// Length `steps + 1`, ending at `0.0`.
    pub video: Vec<f32>,
    /// Length `steps + 1`, ending at `0.0`.
    pub audio: Vec<f32>,
}

/// Maps an unshifted sigma `b in [0, 1]` through MiniMax-H3's flow shift:
/// `shift * b / (1 + (shift - 1) * b)`.
#[inline]
pub fn time_shift_sigma(sigma: f32, from_shift: f32, to_shift: f32) -> f32 {
    let base = sigma / (from_shift + sigma * (1.0 - from_shift));
    to_shift * base / (1.0 + (to_shift - 1.0) * base)
}

impl FastH3SigmaSchedule {
    /// Builds the official FastH3 distilled 4-step schedule from `[999, 749, 500, 250]`.
    pub fn fasth3_4step() -> Self {
        Self::from_dmd_steps(&FASTH3_DMD_STEPS, FASTH3_VIDEO_SHIFT, FASTH3_AUDIO_SHIFT)
    }

    /// Builds a schedule from explicit DMD integer timesteps (0..=1000) and modality shifts.
    pub fn from_dmd_steps(dmd_steps: &[u32], shift_video: f32, shift_audio: f32) -> Self {
        let mut video = Vec::with_capacity(dmd_steps.len() + 1);
        let mut audio = Vec::with_capacity(dmd_steps.len() + 1);
        for &s in dmd_steps {
            let base = (s as f32) / 1000.0;
            video.push(time_shift_sigma(base, 1.0, shift_video));
            audio.push(time_shift_sigma(base, 1.0, shift_audio));
        }
        video.push(0.0);
        audio.push(0.0);
        Self {
            steps: dmd_steps.len(),
            dmd_steps: dmd_steps.to_vec(),
            video,
            audio,
        }
    }

    /// Builds a uniform `steps`-forward schedule on `linspace(1, 0, steps + 1)` when a non-4-step
    /// count is requested.
    pub fn uniform(steps: usize, shift_video: f32, shift_audio: f32) -> Self {
        let steps = steps.max(1);
        let mut dmd_steps = Vec::with_capacity(steps);
        let mut video = Vec::with_capacity(steps + 1);
        let mut audio = Vec::with_capacity(steps + 1);
        for i in 0..steps {
            let base = 1.0 - (i as f32) / (steps as f32);
            dmd_steps.push((base * 1000.0).round() as u32);
            video.push(time_shift_sigma(base, 1.0, shift_video));
            audio.push(time_shift_sigma(base, 1.0, shift_audio));
        }
        video.push(0.0);
        audio.push(0.0);
        Self {
            steps,
            dmd_steps,
            video,
            audio,
        }
    }

    /// Computes sinusoidal timestep features `[num_rows, freq_dim]` matching `h3_dit_schedule.c:148-157`.
    pub fn build_timestep_features(&self, freq_dim: usize) -> (Vec<f32>, Vec<usize>, Vec<usize>) {
        let mut distinct_times: Vec<f32> = Vec::with_capacity(self.steps * 2);
        let mut video_rows = Vec::with_capacity(self.steps);
        let mut audio_rows = Vec::with_capacity(self.steps);

        let mut push_or_find = |t: f32| -> usize {
            if let Some(pos) = distinct_times
                .iter()
                .position(|&x| (x - t).abs() < 1e-7)
            {
                pos
            } else {
                let idx = distinct_times.len();
                distinct_times.push(t);
                idx
            }
        };

        for step in 0..self.steps {
            let tv = 1.0 - self.video[step];
            let ta = 1.0 - self.audio[step];
            if tv <= ta {
                let vr = push_or_find(tv);
                let ar = push_or_find(ta);
                video_rows.push(vr);
                audio_rows.push(ar);
            } else {
                let ar = push_or_find(ta);
                let vr = push_or_find(tv);
                video_rows.push(vr);
                audio_rows.push(ar);
            }
        }

        let half = freq_dim / 2;
        let ln_10000 = 10000.0f32.ln();
        let mut features = vec![0.0f32; distinct_times.len() * freq_dim];
        for (row, &t) in distinct_times.iter().enumerate() {
            for i in 0..half {
                let freq = (-ln_10000 * (i as f32) / (half as f32)).exp();
                let angle = t * freq;
                features[row * freq_dim + i] = angle.cos();
                features[row * freq_dim + half + i] = angle.sin();
            }
        }
        (features, video_rows, audio_rows)
    }
}

/// Host-side folded modulation vectors for one DiT block at one denoising step.
///
/// Layout for all 3 modalities (`0 = Video, 1 = Text, 2 = Audio`):
/// - `attn_mod_folded`: `[3, 2 * hidden]` (`[scale1_folded | shift1]`), directly consumed by
///   `rumlx_metal::hadamard_rotate_quant_i8(..., HadamardQuantMode::RmsNormMod)`.
/// - `attn_mod_rmsnorm`: `[3, 2 * hidden]` (`[scale1_folded - 1.0 | shift1]`), directly consumed by
///   `rumlx_metal::rms_norm_f32` / `rms_norm_bf16` (which computes `v * (1 + md[c]) + md[D+c]`)
///   with `weight = None`.
/// - `attn_gate`: `[3, hidden]` (`gate1`), directly consumed by `GemmEpilogue::gate`.
/// - `mlp_mod_folded`: `[3, 2 * hidden]` (`[scale2_folded | shift2]`).
/// - `mlp_mod_rmsnorm`: `[3, 2 * hidden]` (`[scale2_folded - 1.0 | shift2]`).
/// - `mlp_gate`: `[3, hidden]` (`gate2`).
#[derive(Debug, Clone)]
pub struct FoldedBlockStepHost {
    pub attn_mod_folded: Vec<f32>,
    pub attn_mod_rmsnorm: Vec<f32>,
    pub attn_gate: Vec<f32>,
    pub mlp_mod_folded: Vec<f32>,
    pub mlp_mod_rmsnorm: Vec<f32>,
    pub mlp_gate: Vec<f32>,
}

/// Folds `norm1_weight` and `norm2_weight` into raw AdaLN projections `[time_rows, 3, 6, hidden]`
/// for a single block across all `steps` denoising steps.
///
/// Exact AdaLN formula (matching `inf/h3-metal/h3_shaders.metal:553-582`):
/// - `scale1_folded = norm1_weight * (1.0 + raw[t_row, modality, slot=1])`
/// - `shift1        = raw[t_row, modality, slot=0]`
/// - `gate1         = raw[t_row, modality, slot=2]`
/// - `scale2_folded = norm2_weight * (1.0 + raw[t_row, modality, slot=4])`
/// - `shift2        = raw[t_row, modality, slot=3]`
/// - `gate2         = raw[t_row, modality, slot=5]`
pub fn fold_block_modulation_host(
    raw_mod: &[f32],
    norm1_weight: &[f32],
    norm2_weight: &[f32],
    video_rows: &[usize],
    audio_rows: &[usize],
    hidden: usize,
) -> Vec<FoldedBlockStepHost> {
    let steps = video_rows.len();
    let row_stride = MODALITY_COUNT * ADALN_SLOTS * hidden;
    let mut out = Vec::with_capacity(steps);

    for step in 0..steps {
        let mut attn_mod_folded = vec![0.0f32; MODALITY_COUNT * 2 * hidden];
        let mut attn_mod_rmsnorm = vec![0.0f32; MODALITY_COUNT * 2 * hidden];
        let mut attn_gate = vec![0.0f32; MODALITY_COUNT * hidden];
        let mut mlp_mod_folded = vec![0.0f32; MODALITY_COUNT * 2 * hidden];
        let mut mlp_mod_rmsnorm = vec![0.0f32; MODALITY_COUNT * 2 * hidden];
        let mut mlp_gate = vec![0.0f32; MODALITY_COUNT * hidden];

        for m in 0..MODALITY_COUNT {
            // Video (0) and Text (1) use video_rows[step]; Audio (2) uses audio_rows[step].
            let t_row = if m == Modality::Audio as usize {
                audio_rows[step]
            } else {
                video_rows[step]
            };
            let base = t_row * row_stride + m * ADALN_SLOTS * hidden;
            let shift1 = &raw_mod[base..base + hidden];
            let scale1 = &raw_mod[base + hidden..base + 2 * hidden];
            let gate1 = &raw_mod[base + 2 * hidden..base + 3 * hidden];
            let shift2 = &raw_mod[base + 3 * hidden..base + 4 * hidden];
            let scale2 = &raw_mod[base + 4 * hidden..base + 5 * hidden];
            let gate2 = &raw_mod[base + 5 * hidden..base + 6 * hidden];

            let mod_off = m * 2 * hidden;
            let gate_off = m * hidden;
            for c in 0..hidden {
                let s1 = norm1_weight[c] * (1.0 + scale1[c]);
                attn_mod_folded[mod_off + c] = s1;
                attn_mod_folded[mod_off + hidden + c] = shift1[c];
                attn_mod_rmsnorm[mod_off + c] = s1 - 1.0;
                attn_mod_rmsnorm[mod_off + hidden + c] = shift1[c];
                attn_gate[gate_off + c] = gate1[c];

                let s2 = norm2_weight[c] * (1.0 + scale2[c]);
                mlp_mod_folded[mod_off + c] = s2;
                mlp_mod_folded[mod_off + hidden + c] = shift2[c];
                mlp_mod_rmsnorm[mod_off + c] = s2 - 1.0;
                mlp_mod_rmsnorm[mod_off + hidden + c] = shift2[c];
                mlp_gate[gate_off + c] = gate2[c];
            }
        }

        out.push(FoldedBlockStepHost {
            attn_mod_folded,
            attn_mod_rmsnorm,
            attn_gate,
            mlp_mod_folded,
            mlp_mod_rmsnorm,
            mlp_gate,
        });
    }
    out
}

/// GPU-resident folded modulation buffers for a single DiT block at one denoising step.
pub struct BlockStepModGpu {
    pub attn_mod_folded: MetalBuffer,
    pub attn_mod_rmsnorm: MetalBuffer,
    pub attn_gate: MetalBuffer,
    pub mlp_mod_folded: MetalBuffer,
    pub mlp_mod_rmsnorm: MetalBuffer,
    pub mlp_gate: MetalBuffer,
}

/// GPU-resident folded final-layer modulation (`[scale_folded - 1.0 | shift]` for `rms_norm_f32`).
pub struct FinalStepModGpu {
    /// `[1, 2 * hidden]` for video rows (`rtype = 0`).
    pub video_mod_rmsnorm: MetalBuffer,
    /// `[1, 2 * hidden]` for audio rows (`rtype = 0`).
    pub audio_mod_rmsnorm: MetalBuffer,
}

/// Complete precomputed modulation tables for all 50 DiT blocks + final output norm.
pub struct PrecomputedModulation {
    pub schedule: FastH3SigmaSchedule,
    pub hidden: usize,
    /// `[num_layers][steps]`
    pub blocks: Vec<Vec<BlockStepModGpu>>,
    /// `[steps]`
    pub final_steps: Vec<FinalStepModGpu>,
    pub resident_bytes: usize,
}

impl PrecomputedModulation {
    /// Streams `time_embedder`, `transformer_blocks.{0..50}.adaln_proj`, `norm1/2`, and `norm_out`
    /// from `transformer_dir`, computes and folds all 4-step modulation tables on GPU, and
    /// immediately discards the 24.23 GiB `adaln_proj` matrices.
    pub fn precompute_from_dir(
        ctx: &MetalContext,
        transformer_dir: &Path,
        dit_cfg: &DitModelConfig,
        schedule: FastH3SigmaSchedule,
    ) -> Result<Self, MetalError> {
        let index = SafetensorsIndex::open_dir(transformer_dir)?;
        Self::precompute_from_index(ctx, &index, dit_cfg, schedule)
    }

    pub fn precompute_from_index(
        ctx: &MetalContext,
        index: &SafetensorsIndex,
        dit_cfg: &DitModelConfig,
        schedule: FastH3SigmaSchedule,
    ) -> Result<Self, MetalError> {
        let mut stream = ctx.new_stream()?;
        let hidden = dit_cfg.hidden_size;
        let time_dim = dit_cfg.time_embed_dim;
        let time_hidden = dit_cfg.time_embed_hidden_dim;
        let freq_dim = dit_cfg.freq_dim;
        let block_out = MODALITY_COUNT * ADALN_SLOTS * hidden;

        let (features, video_rows, audio_rows) = schedule.build_timestep_features(freq_dim);
        let time_rows = features.len() / freq_dim;

        // 1. Compute time_embedder(features) -> silu(linear_2(silu(linear_1(features)))) [time_rows, 2688]
        let t_emb_f32 = compute_time_embeddings_cpu(
            index,
            &features,
            time_rows,
            freq_dim,
            time_hidden,
            time_dim,
        )?;

        let use_nax = ctx.has_metal4_nax() && ctx.has_nax_library();
        let t_emb_bf16_vec: Vec<bf16> = t_emb_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let t_emb_f16_vec: Vec<f16> = t_emb_f32.iter().map(|&v| f16::from_f32(v)).collect();
        let t_emb_gpu = if use_nax {
            ctx.buffer_from_slice(&t_emb_bf16_vec)?
        } else {
            ctx.buffer_from_slice(&t_emb_f16_vec)?
        };

        // Reusable weight, bias, and FP32 output staging buffers (uninit avoids CPU zero-fill faults).
        let mut adaln_w_buf = ctx.alloc_shared_uninit(block_out * time_dim * 2)?;
        let mps_w_f16_buf = if !use_nax {
            Some(ctx.alloc_private(block_out * time_dim * 2)?)
        } else {
            None
        };
        let mut bias_gpu = ctx.alloc_shared_uninit(block_out * std::mem::size_of::<f32>())?;
        let out_raw_buf = ctx.alloc_shared_uninit(time_rows * block_out * std::mem::size_of::<f32>())?;
        let mut raw_host = vec![0.0f32; time_rows * block_out];

        let mut blocks = Vec::with_capacity(dit_cfg.num_layers);
        let mut resident_bytes = 0usize;

        for blk in 0..dit_cfg.num_layers {
            let w_name = format!("transformer_blocks.{blk}.adaln_proj.linear.weight");
            let b_name = format!("transformer_blocks.{blk}.adaln_proj.linear.bias");
            let n1_name = format!("transformer_blocks.{blk}.norm1.weight");
            let n2_name = format!("transformer_blocks.{blk}.norm2.weight");

            let bias_f32 = read_tensor_as_f32(index, &b_name)?;
            let norm1_f32 = read_tensor_as_f32(index, &n1_name)?;
            let norm2_f32 = read_tensor_as_f32(index, &n2_name)?;
            bias_gpu.copy_from_slice(&bias_f32)?;

            if use_nax {
                index.read_tensor_into(&w_name, adaln_w_buf.as_mut_bytes()?)?;
                gemm_bf16_nax(
                    &mut stream,
                    &t_emb_gpu,
                    &adaln_w_buf,
                    &out_raw_buf,
                    time_rows,
                    block_out,
                    time_dim,
                    &GemmEpilogue {
                        bias: Some(&bias_gpu),
                        ..Default::default()
                    },
                )?;
                stream.sync()?;
                raw_host.copy_from_slice(out_raw_buf.as_slice::<f32>()?);
            } else {
                // M1–M4 fallback (P1-7): GPU BF16->F16 cast + FP16->FP32 accumulating MPS GEMM
                // avoids both CPU 24 GiB conversion and FP16 output overflow on high AdaLN shifts.
                let entry = index
                    .get(&w_name)
                    .ok_or_else(|| MetalError::Streaming(format!("missing tensor '{w_name}'")))?;
                let w_f16_dst = mps_w_f16_buf.as_ref().expect("mps_w_f16_buf");
                if entry.dtype == TensorDtype::Bf16 {
                    index.read_tensor_into(&w_name, adaln_w_buf.as_mut_bytes()?)?;
                    cast_bf16_to_f16(&mut stream, &adaln_w_buf, w_f16_dst, block_out * time_dim)?;
                    gemm_fp16_to_f32_mps(
                        &mut stream,
                        &t_emb_gpu,
                        w_f16_dst,
                        &out_raw_buf,
                        time_rows,
                        block_out,
                        time_dim,
                        Some(&bias_gpu),
                    )?;
                } else {
                    let w_f16 = read_tensor_as_f16(index, &w_name)?;
                    adaln_w_buf.copy_from_slice(&w_f16)?;
                    gemm_fp16_to_f32_mps(
                        &mut stream,
                        &t_emb_gpu,
                        &adaln_w_buf,
                        &out_raw_buf,
                        time_rows,
                        block_out,
                        time_dim,
                        Some(&bias_gpu),
                    )?;
                }
                stream.sync()?;
                raw_host.copy_from_slice(out_raw_buf.as_slice::<f32>()?);
            }

            let folded_steps = fold_block_modulation_host(
                &raw_host,
                &norm1_f32,
                &norm2_f32,
                &video_rows,
                &audio_rows,
                hidden,
            );
            let mut step_gpus = Vec::with_capacity(folded_steps.len());
            for fs in folded_steps {
                let attn_mod_folded = ctx.buffer_from_slice(&fs.attn_mod_folded)?;
                let attn_mod_rmsnorm = ctx.buffer_from_slice(&fs.attn_mod_rmsnorm)?;
                let attn_gate = ctx.buffer_from_slice(&fs.attn_gate)?;
                let mlp_mod_folded = ctx.buffer_from_slice(&fs.mlp_mod_folded)?;
                let mlp_mod_rmsnorm = ctx.buffer_from_slice(&fs.mlp_mod_rmsnorm)?;
                let mlp_gate = ctx.buffer_from_slice(&fs.mlp_gate)?;
                resident_bytes += attn_mod_folded.len()
                    + attn_mod_rmsnorm.len()
                    + attn_gate.len()
                    + mlp_mod_folded.len()
                    + mlp_mod_rmsnorm.len()
                    + mlp_gate.len();
                step_gpus.push(BlockStepModGpu {
                    attn_mod_folded,
                    attn_mod_rmsnorm,
                    attn_gate,
                    mlp_mod_folded,
                    mlp_mod_rmsnorm,
                    mlp_gate,
                });
            }
            blocks.push(step_gpus);
        }

        // 2. Final output modulation: `norm_out.linear` [2*hidden, time_dim] + `norm_out.norm.weight` [hidden]
        let final_w = read_tensor_as_f32(index, "norm_out.linear.weight")?;
        let final_b = read_tensor_as_f32(index, "norm_out.linear.bias")?;
        let final_norm = read_tensor_as_f32(index, "norm_out.norm.weight")?;
        let final_out = 2 * hidden;
        let final_raw = linear_cpu_f32(&t_emb_f32, &final_w, &final_b, time_rows, final_out, time_dim);

        let mut final_steps = Vec::with_capacity(schedule.steps);
        for step in 0..schedule.steps {
            let build_final = |t_row: usize| -> Vec<f32> {
                let base = t_row * final_out;
                let shift = &final_raw[base..base + hidden];
                let scale = &final_raw[base + hidden..base + 2 * hidden];
                let mut tab = vec![0.0f32; 2 * hidden];
                for c in 0..hidden {
                    tab[c] = final_norm[c] * (1.0 + scale[c]) - 1.0;
                    tab[hidden + c] = shift[c];
                }
                tab
            };
            let v_buf = ctx.buffer_from_slice(&build_final(video_rows[step]))?;
            let a_buf = ctx.buffer_from_slice(&build_final(audio_rows[step]))?;
            resident_bytes += v_buf.len() + a_buf.len();
            final_steps.push(FinalStepModGpu {
                video_mod_rmsnorm: v_buf,
                audio_mod_rmsnorm: a_buf,
            });
        }

        tracing::info!(
            layers = dit_cfg.num_layers,
            steps = schedule.steps,
            resident_mib = format!("{:.1}", resident_bytes as f64 / (1024.0 * 1024.0)),
            "precomputed FastH3 modulation tables (discarded 24.23 GiB adaln_proj weights)"
        );

        Ok(Self {
            schedule,
            hidden,
            blocks,
            final_steps,
            resident_bytes,
        })
    }
}

/// Helper to read any safetensors tensor (`BF16`, `F16`, or `F32`) as a host `Vec<f32>`.
pub(crate) fn read_tensor_as_f32(
    index: &SafetensorsIndex,
    name: &str,
) -> Result<Vec<f32>, MetalError> {
    let entry = index
        .get(name)
        .ok_or_else(|| MetalError::Streaming(format!("missing tensor '{name}'")))?;
    let mut raw = vec![0u8; entry.byte_len];
    index.read_tensor_into(name, &mut raw)?;
    bytes_to_f32(&raw, entry.dtype, name)
}

/// Helper to read any safetensors tensor (`BF16`, `F16`, or `F32`) as a host `Vec<f16>`.
pub(crate) fn read_tensor_as_f16(
    index: &SafetensorsIndex,
    name: &str,
) -> Result<Vec<f16>, MetalError> {
    let entry = index
        .get(name)
        .ok_or_else(|| MetalError::Streaming(format!("missing tensor '{name}'")))?;
    let mut raw = vec![0u8; entry.byte_len];
    index.read_tensor_into(name, &mut raw)?;
    bytes_to_f16(&raw, entry.dtype, name)
}

/// Helper to read any safetensors tensor as a host `Vec<bf16>`.
pub(crate) fn read_tensor_as_bf16(
    index: &SafetensorsIndex,
    name: &str,
) -> Result<Vec<bf16>, MetalError> {
    let entry = index
        .get(name)
        .ok_or_else(|| MetalError::Streaming(format!("missing tensor '{name}'")))?;
    let mut raw = vec![0u8; entry.byte_len];
    index.read_tensor_into(name, &mut raw)?;
    match entry.dtype {
        TensorDtype::Bf16 => Ok(bytemuck::cast_slice::<u8, bf16>(&raw).to_vec()),
        TensorDtype::F32 => Ok(bytemuck::cast_slice::<u8, f32>(&raw)
            .iter()
            .map(|&v| bf16::from_f32(v))
            .collect()),
        TensorDtype::F16 => Ok(bytemuck::cast_slice::<u8, f16>(&raw)
            .iter()
            .map(|&v| bf16::from_f32(v.to_f32()))
            .collect()),
        other => Err(MetalError::Streaming(format!(
            "unsupported dtype {other:?} for tensor '{name}'"
        ))),
    }
}

pub(crate) fn bytes_to_f32(
    raw: &[u8],
    dtype: TensorDtype,
    name: &str,
) -> Result<Vec<f32>, MetalError> {
    match dtype {
        TensorDtype::F32 => Ok(bytemuck::cast_slice::<u8, f32>(raw).to_vec()),
        TensorDtype::Bf16 => Ok(bytemuck::cast_slice::<u8, bf16>(raw)
            .iter()
            .map(|v| v.to_f32())
            .collect()),
        TensorDtype::F16 => Ok(bytemuck::cast_slice::<u8, f16>(raw)
            .iter()
            .map(|v| v.to_f32())
            .collect()),
        other => Err(MetalError::Streaming(format!(
            "unsupported dtype {other:?} for tensor '{name}'"
        ))),
    }
}

pub(crate) fn bytes_to_f16(
    raw: &[u8],
    dtype: TensorDtype,
    name: &str,
) -> Result<Vec<f16>, MetalError> {
    match dtype {
        TensorDtype::F16 => Ok(bytemuck::cast_slice::<u8, f16>(raw).to_vec()),
        TensorDtype::Bf16 => Ok(bytemuck::cast_slice::<u8, bf16>(raw)
            .iter()
            .map(|v| f16::from_f32(v.to_f32()))
            .collect()),
        TensorDtype::F32 => Ok(bytemuck::cast_slice::<u8, f32>(raw)
            .iter()
            .map(|&v| f16::from_f32(v))
            .collect()),
        other => Err(MetalError::Streaming(format!(
            "unsupported dtype {other:?} for tensor '{name}'"
        ))),
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn linear_cpu_f32(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        let x_row = &x[row * k..(row + 1) * k];
        for col in 0..n {
            let w_row = &w[col * k..(col + 1) * k];
            let mut acc = bias[col];
            for j in 0..k {
                acc += x_row[j] * w_row[j];
            }
            out[row * n + col] = acc;
        }
    }
    out
}

fn compute_time_embeddings_cpu(
    index: &SafetensorsIndex,
    features: &[f32],
    time_rows: usize,
    freq_dim: usize,
    time_hidden: usize,
    time_dim: usize,
) -> Result<Vec<f32>, MetalError> {
    let w1 = read_tensor_as_f32(index, "time_embedder.linear_1.weight")?;
    let b1 = read_tensor_as_f32(index, "time_embedder.linear_1.bias")?;
    let w2 = read_tensor_as_f32(index, "time_embedder.linear_2.weight")?;
    let b2 = read_tensor_as_f32(index, "time_embedder.linear_2.bias")?;

    let mut h = linear_cpu_f32(features, &w1, &b1, time_rows, time_hidden, freq_dim);
    for v in &mut h {
        *v = silu(*v);
    }
    let mut t_emb = linear_cpu_f32(&h, &w2, &b2, time_rows, time_dim, time_hidden);
    for v in &mut t_emb {
        *v = silu(*v);
    }
    Ok(t_emb)
}

/// Convenience helper for dispatching `"gemm_bf16_nax_f32"` directly against a sliced offset
/// inside a reusable `SsdBlockStreamer` slot buffer with zero intermediate copies.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct RawGemmParams {
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub a_stride: i32,
    pub w_stride: i32,
    pub c_stride: i32,
    pub groups: i32,
    pub g_stride: i32,
    pub has_bias: i32,
    pub has_residual: i32,
    pub has_gate: i32,
    pub has_lora: i32,
    pub lora_rank: i32,
    pub lora_t_stride: i32,
    pub lora_b_stride: i32,
    pub lora_scale: f32,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_bf16_nax_with_weight_offset_typed(
    stream: &mut MetalCommandStream,
    a_bf16: &MetalBuffer,
    w_bf16_slot: &MetalBuffer,
    w_byte_offset: usize,
    out: &MetalBuffer,
    out_dtype: rumlx_metal::GemmOutputDtype,
    m: usize,
    n: usize,
    k: usize,
    epilogue: &GemmEpilogue<'_>,
) -> Result<(), MetalError> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let (has_gate, rtype_buf, gate_buf, g_stride) = match epilogue.gate {
        Some((rt, g, gs)) => (1i32, rt, g, gs as i32),
        None => (0i32, out, out, 0i32),
    };
    let (has_lora, lora_t_buf, lora_b_buf, lora_rank, lora_scale) = match epilogue.lora {
        Some((lt, lb, r, sc)) => (1i32, lt, lb, r as i32, sc),
        None => (0i32, out, out, 0i32, 1.0f32),
    };
    let (has_bias, bias_buf) = match epilogue.bias {
        Some(b) => (1i32, b),
        None => (0i32, out),
    };
    let params = RawGemmParams {
        m: m as i32,
        n: n as i32,
        k: k as i32,
        a_stride: k as i32,
        w_stride: k as i32,
        c_stride: n as i32,
        groups: 1,
        g_stride,
        has_bias,
        has_residual: i32::from(epilogue.residual_add || has_gate != 0),
        has_gate,
        has_lora,
        lora_rank,
        lora_t_stride: lora_rank,
        lora_b_stride: lora_rank,
        lora_scale,
    };
    let plain = epilogue.bias.is_none()
        && !epilogue.residual_add
        && epilogue.gate.is_none()
        && epilogue.lora.is_none();
    let (kernel_name, tm, tn, tpg): (&str, u32, u32, u32) = if m >= 128 && n >= 128 {
        let name = match (out_dtype, plain) {
            (rumlx_metal::GemmOutputDtype::F32, true) => "gemm_bf16_nax_t128x128_plain_f32",
            (rumlx_metal::GemmOutputDtype::F32, false) => "gemm_bf16_nax_t128x128_gen_f32",
            (rumlx_metal::GemmOutputDtype::Bf16, true) => "gemm_bf16_nax_t128x128_plain_bf16",
            (rumlx_metal::GemmOutputDtype::Bf16, false) => "gemm_bf16_nax_t128x128_gen_bf16",
            (rumlx_metal::GemmOutputDtype::F16, true) => "gemm_bf16_nax_t128x128_plain_f16",
            (rumlx_metal::GemmOutputDtype::F16, false) => "gemm_bf16_nax_t128x128_gen_f16",
        };
        (name, 128, 128, 256)
    } else if m <= 96 && n >= 256 && out_dtype != rumlx_metal::GemmOutputDtype::F16 {
        let name = match (out_dtype, plain) {
            (rumlx_metal::GemmOutputDtype::F32, true) => "gemm_bf16_nax_t64x256_plain_f32",
            (rumlx_metal::GemmOutputDtype::F32, false) => "gemm_bf16_nax_t64x256_gen_f32",
            (rumlx_metal::GemmOutputDtype::Bf16, true) => "gemm_bf16_nax_t64x256_plain_bf16",
            (rumlx_metal::GemmOutputDtype::Bf16, false) => "gemm_bf16_nax_t64x256_gen_bf16",
            _ => unreachable!(),
        };
        (name, 64, 256, 256)
    } else {
        let name = match out_dtype {
            rumlx_metal::GemmOutputDtype::F32 => "gemm_bf16_nax_f32",
            rumlx_metal::GemmOutputDtype::F16 => "gemm_bf16_nax_f16",
            rumlx_metal::GemmOutputDtype::Bf16 => "gemm_bf16_nax_bf16",
        };
        (name, 64, 128, 128)
    };
    let bindings = [
        rumlx_metal::KernelBinding::Buffer {
            buffer: a_bf16,
            offset: 0,
            index: 0,
        },
        rumlx_metal::KernelBinding::Buffer {
            buffer: w_bf16_slot,
            offset: w_byte_offset,
            index: 1,
        },
        rumlx_metal::KernelBinding::Buffer {
            buffer: out,
            offset: 0,
            index: 2,
        },
        rumlx_metal::KernelBinding::Buffer {
            buffer: bias_buf,
            offset: 0,
            index: 3,
        },
        rumlx_metal::KernelBinding::Buffer {
            buffer: rtype_buf,
            offset: 0,
            index: 4,
        },
        rumlx_metal::KernelBinding::Buffer {
            buffer: gate_buf,
            offset: 0,
            index: 5,
        },
        rumlx_metal::KernelBinding::Buffer {
            buffer: lora_t_buf,
            offset: 0,
            index: 6,
        },
        rumlx_metal::KernelBinding::Buffer {
            buffer: lora_b_buf,
            offset: 0,
            index: 7,
        },
        rumlx_metal::KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 8,
        },
    ];
    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    stream.dispatch_threadgroups(
        kernel_name,
        true,
        &bindings,
        None,
        (grid_x, grid_y, 1),
        (tpg, 1, 1),
    )
}

#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn gemm_bf16_nax_with_weight_offset(
    stream: &mut MetalCommandStream,
    a_bf16: &MetalBuffer,
    w_bf16_slot: &MetalBuffer,
    w_byte_offset: usize,
    out_f32: &MetalBuffer,
    m: usize,
    n: usize,
    k: usize,
    epilogue: &GemmEpilogue<'_>,
) -> Result<(), MetalError> {
    gemm_bf16_nax_with_weight_offset_typed(
        stream,
        a_bf16,
        w_bf16_slot,
        w_byte_offset,
        out_f32,
        rumlx_metal::GemmOutputDtype::F32,
        m,
        n,
        k,
        epilogue,
    )
}

/// Lookup helper for locating a named view inside a `StreamedBlockGuard`'s view slice.
pub(crate) fn view_map(
    views: &[rumlx_metal::StreamedTensorView],
) -> HashMap<&str, &rumlx_metal::StreamedTensorView> {
    views.iter().map(|v| (v.name.as_str(), v)).collect()
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct RawElemParams {
    count: u32,
    rows: u32,
    cols: u32,
    stride: u32,
    alpha: f32,
    beta: f32,
    pad0: u32,
    pad1: u32,
}

/// GPU-side zero-sync cast of a tensor slice at `byte_offset` inside a streamed slot buffer
/// (`BF16` or `F32`) directly into a destination FP16 `MetalBuffer` (P0-4/P0-6: eliminates
/// multi-gigabyte CPU `bytes_to_f16` loops & per-layer `stream.sync()` on M1–M4 MPS).
#[allow(clippy::too_many_arguments)]
pub(crate) fn cast_slot_slice_to_f16_gpu(
    stream: &mut MetalCommandStream,
    slot_buf: &MetalBuffer,
    byte_offset: usize,
    byte_len: usize,
    dtype: TensorDtype,
    dst_f16: &mut MetalBuffer,
    count: usize,
    name: &str,
) -> Result<(), MetalError> {
    if count == 0 {
        return Ok(());
    }
    let kernel_name = match dtype {
        TensorDtype::Bf16 => "cast_bf16_to_f16",
        TensorDtype::F32 => "cast_f32_to_f16",
        TensorDtype::F16 => {
            // Rare F16 checkpoint fallback: synchronize before host copy into shared buffer.
            stream.sync()?;
            let raw = &slot_buf.as_bytes()?[byte_offset..byte_offset + byte_len];
            dst_f16.copy_from_slice(bytemuck::cast_slice::<u8, f16>(raw))?;
            return Ok(());
        }
        other => {
            return Err(MetalError::Streaming(format!(
                "unsupported dtype {other:?} for streamed tensor '{name}'"
            )));
        }
    };
    let p = RawElemParams {
        count: count as u32,
        ..Default::default()
    };
    let bindings = [
        rumlx_metal::KernelBinding::Buffer {
            buffer: slot_buf,
            offset: byte_offset,
            index: 0,
        },
        rumlx_metal::KernelBinding::Buffer {
            buffer: dst_f16,
            offset: 0,
            index: 1,
        },
        rumlx_metal::KernelBinding::Bytes {
            data: bytemuck::bytes_of(&p),
            index: 2,
        },
    ];
    stream.dispatch_threads(kernel_name, false, &bindings, None, (count as u32, 1, 1), (256, 1, 1))
}
