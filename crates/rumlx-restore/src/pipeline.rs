//! End-to-end streaming restoration pipeline orchestration, finite guards, and stage metrics
//! for `Topaz-StarLightPrecise` (SLP26: 3B NaDiT + 3D Causal VAE).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use rumlx_core::TraceRegistry;
use rumlx_mlx::{
    Dtype, MlxArray, MlxError, eval, ops, peak_memory, reset_peak_memory, safe_clear_cache,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::{
    DEFAULT_DECODER_FILENAME, GeometryPlan, NODE_FFMPEG_DECODE, NODE_FFMPEG_ENCODE, NODE_NADIT_3B,
    NODE_VAE_DECODE, NODE_VAE_ENCODE, OptProfile, ResolutionMode, RestoreConfigError,
    RestoreEffectiveParams, StepCacheMode, compute_geometry, normalize_decoder_filename,
};
use crate::dit::{DitError, DitOptFlags, NaDiT3B};
use crate::media::{
    FfmpegBins, MediaError, StreamingVideoReader, StreamingVideoWriter, discover_ffmpeg_bins,
    probe_video,
};
use crate::pt_loader::{PtLoadError, load_pt_bf16_tensor};
use crate::schedule::{
    DEFAULT_NUM_TRAIN_TIMESTEPS, ScheduleError, blend_temporal_chunks, cfg_cache_skip_steps,
    cfg_combine, cfg_combine_cached, check_step_finite, dump_noise_safetensors, euler_v_lerp_step,
    latent_condition_noise, load_noise_safetensors, sample_chunk_noises_bf16, temporal_chunks,
    timestep_transform, uniform_trailing_timesteps,
};
use crate::step_cache::build_step_cache;
use crate::vae::{
    VAE_LATENT_CHANNELS, VaeError, VaeOptFlags, VideoAutoencoder3D, ndhwc_to_rgb24_opt,
};

/// Default precomputed positive text embedding filename inside the SLP26 model directory.
pub const POS_EMB_FILENAME: &str = "pos_emb.pt";
/// Default precomputed negative text embedding filename inside the SLP26 model directory.
pub const NEG_EMB_FILENAME: &str = "neg_emb.pt";
/// Default safetensors filename used when `--noise-dump` / `--noise-load` points to a directory.
pub const DEFAULT_NOISE_FILENAME: &str = "noise.safetensors";

/// Errors produced by [`RestorePipeline`].
#[derive(Debug, Error)]
pub enum PipelineError {
    #[error("configuration error: {0}")]
    Config(#[from] RestoreConfigError),

    #[error("media I/O error: {0}")]
    Media(#[from] MediaError),

    #[error("embedding loader error: {0}")]
    PtLoad(#[from] PtLoadError),

    #[error("VAE error: {0}")]
    Vae(#[from] VaeError),

    #[error("NaDiT error: {0}")]
    Dit(#[from] DitError),

    #[error("diffusion schedule error: {0}")]
    Schedule(#[from] ScheduleError),

    #[error("MLX runtime error: {0}")]
    Mlx(#[from] MlxError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("restore job cancelled")]
    Cancelled,

    #[error(
        "non-finite activation detected during diffusion (chunk {chunk}, step {step}/{total_steps})"
    )]
    NonFiniteStep {
        chunk: usize,
        step: usize,
        total_steps: usize,
    },

    #[error("non-finite pixel values detected during VAE decode (slice {slice})")]
    NonFiniteDecodedPixels { slice: usize },

    #[error("missing required noise tensor `{key}` in `{}`", path.display())]
    MissingNoiseKey { path: PathBuf, key: String },

    #[error("invalid pipeline input: {0}")]
    InvalidInput(String),
}

/// Per-job restoration parameters for [`RestorePipeline::run_file`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RestoreJobParams {
    pub resolution_mode: ResolutionMode,
    pub decoder: String,
    pub steps: usize,
    pub cfg_scale: f32,
    pub cfg_cache: bool,
    pub noise_scale: f32,
    pub seed: u64,
    pub shared_noise: bool,
    pub chunk_size: usize,
    pub overlap: usize,
    pub vae_split_size: usize,
    pub opt_profile: OptProfile,
    pub step_cache_mode: StepCacheMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_dump: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_load: Option<PathBuf>,
}

/// Alias matching CLI/worker job request terminology.
pub type RestoreJobRequest = RestoreJobParams;

impl Default for RestoreJobParams {
    fn default() -> Self {
        Self::from_effective(&RestoreEffectiveParams::default())
    }
}

impl RestoreJobParams {
    /// Builds job parameters inheriting all runtime defaults from [`RestoreEffectiveParams`].
    pub fn from_effective(eff: &RestoreEffectiveParams) -> Self {
        Self {
            resolution_mode: eff.resolution_mode,
            decoder: eff.decoder.clone(),
            steps: eff.steps,
            cfg_scale: eff.cfg_scale,
            cfg_cache: eff.cfg_cache,
            noise_scale: eff.noise_scale,
            seed: eff.seed,
            shared_noise: eff.shared_noise,
            chunk_size: eff.chunk_size,
            overlap: eff.overlap,
            vae_split_size: eff.vae_split_size,
            opt_profile: OptProfile::Tier2,
            step_cache_mode: eff.step_cache_mode,
            noise_dump: None,
            noise_load: None,
        }
    }

    /// Validates all per-job numeric and filename invariants.
    pub fn validate(&self) -> Result<(), RestoreConfigError> {
        normalize_decoder_filename(&self.decoder)?;
        if self.steps == 0 {
            return Err(RestoreConfigError::InvalidParam {
                name: "steps".into(),
                value: "0".into(),
                reason: "steps must be >= 1".into(),
            });
        }
        if !self.cfg_scale.is_finite() || self.cfg_scale < 0.0 {
            return Err(RestoreConfigError::InvalidParam {
                name: "cfg_scale".into(),
                value: self.cfg_scale.to_string(),
                reason: "cfg_scale must be finite and >= 0.0".into(),
            });
        }
        if !self.noise_scale.is_finite() || !(0.0..=1.0).contains(&self.noise_scale) {
            return Err(RestoreConfigError::InvalidParam {
                name: "noise_scale".into(),
                value: self.noise_scale.to_string(),
                reason: "noise_scale must be finite and within [0.0, 1.0]".into(),
            });
        }
        if self.chunk_size == 0 {
            return Err(RestoreConfigError::InvalidParam {
                name: "chunk_size".into(),
                value: "0".into(),
                reason: "chunk_size must be >= 1".into(),
            });
        }
        if self.overlap >= self.chunk_size {
            return Err(RestoreConfigError::InvalidParam {
                name: "overlap".into(),
                value: self.overlap.to_string(),
                reason: format!("overlap must be < chunk_size ({})", self.chunk_size),
            });
        }
        if self.vae_split_size == 0 {
            return Err(RestoreConfigError::InvalidParam {
                name: "vae_split_size".into(),
                value: "0".into(),
                reason: "vae_split_size must be >= 1".into(),
            });
        }
        Ok(())
    }
}

/// Stage-level wall-clock timings and memory/cache telemetry returned by a restore run.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StageTimings {
    pub decode_ms: f64,
    pub vae_encode_ms: f64,
    pub dit_ms: f64,
    pub vae_decode_ms: f64,
    pub encode_ms: f64,
    pub total_ms: f64,
    pub peak_memory_bytes: u64,
    pub cache_hit_steps: usize,
    pub total_diffusion_steps: usize,
}

/// Incremental progress update emitted during [`RestorePipeline::run_file`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RestoreProgress {
    pub stage: String,
    pub step: usize,
    pub total_steps: usize,
    pub fraction: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_id: Option<usize>,
}

/// Completed restoration output metadata, resolved geometry, and stage timings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RestoreRunResult {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub geometry: GeometryPlan,
    pub timings: StageTimings,
}

/// Alias matching CLI/worker job result terminology.
pub type RestoreJobResult = RestoreRunResult;

/// End-to-end pure-Rust restoration pipeline holding resident embeddings, 3D Causal VAE,
/// and 3B NaDiT backbone.
pub struct RestorePipeline {
    model_dir: PathBuf,
    effective_params: RestoreEffectiveParams,
    ffmpeg_bins: FfmpegBins,
    vae: VideoAutoencoder3D,
    dit: NaDiT3B,
    pos_txt: MlxArray,
    neg_txt: MlxArray,
    trace: Option<Arc<TraceRegistry>>,
}

impl RestorePipeline {
    /// Loads `pos_emb.pt`, `neg_emb.pt`, 3D Causal VAE, and 3B NaDiT from `model_dir`
    /// and verifies `ffmpeg`/`ffprobe` availability.
    pub fn new(
        model_dir: &Path,
        effective_params: RestoreEffectiveParams,
    ) -> Result<Self, PipelineError> {
        effective_params.validate()?;
        let ffmpeg_bins = discover_ffmpeg_bins()?;

        let pos_path = model_dir.join(POS_EMB_FILENAME);
        let neg_path = model_dir.join(NEG_EMB_FILENAME);
        let pos_txt = load_pt_bf16_tensor(&pos_path)?;
        let neg_txt = load_pt_bf16_tensor(&neg_path)?;
        eval(&[&pos_txt, &neg_txt])?;

        let decoder_name = if effective_params.decoder.trim().is_empty() {
            DEFAULT_DECODER_FILENAME
        } else {
            effective_params.decoder.as_str()
        };
        let vae = VideoAutoencoder3D::load(model_dir, Some(decoder_name))?;
        let dit = NaDiT3B::load(
            model_dir,
            effective_params.block_residency,
            effective_params.effective_precision(),
        )?;

        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            effective_params,
            ffmpeg_bins,
            vae,
            dit,
            pos_txt,
            neg_txt,
            trace: None,
        })
    }

    /// Attaches a [`TraceRegistry`] to record live 5-node DAG execution counters.
    pub fn with_trace(mut self, trace: Arc<TraceRegistry>) -> Self {
        self.trace = Some(trace);
        self
    }

    /// Returns the model root directory.
    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    /// Returns the startup [`RestoreEffectiveParams`].
    pub fn effective_params(&self) -> &RestoreEffectiveParams {
        &self.effective_params
    }

    /// Returns the discovered `ffmpeg` / `ffprobe` binary paths.
    pub fn ffmpeg_bins(&self) -> &FfmpegBins {
        &self.ffmpeg_bins
    }

    /// Executes the full streaming restoration pipeline on `input`, writing atomically to `output`.
    ///
    /// - When `allow_overwrite == false`, commits via non-overwriting hard-link (auto-numbering
    ///   `_slp_1.mp4`, `_slp_2.mp4`, ... on collision).
    /// - When `allow_overwrite == true` (CLI `--overwrite` only), atomically replaces `output`
    ///   while still refusing to overwrite `input`.
    /// - On cancellation or error, immediately aborts active `ffmpeg` children and unlinks `.tmp`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_file(
        &mut self,
        input: &Path,
        output: &Path,
        allow_overwrite: bool,
        params: &RestoreJobParams,
        cancel: &AtomicBool,
        mut on_progress: impl FnMut(RestoreProgress),
    ) -> Result<RestoreRunResult, PipelineError> {
        params.validate()?;
        check_cancelled(cancel)?;

        let _ = reset_peak_memory();
        let total_start = Instant::now();

        // 1. Probe input video & compute aligned geometry plan.
        emit_progress(
            &mut on_progress,
            "probing",
            0,
            1,
            0.01,
            Some("probing input video metadata".into()),
            Some(NODE_FFMPEG_DECODE),
        );
        let probe = probe_video(&self.ffmpeg_bins, input)?;
        let geom = compute_geometry(
            probe.width,
            probe.height,
            probe.frame_count,
            params.resolution_mode,
        )?;
        check_cancelled(cancel)?;

        let vae_opt = resolve_vae_opt_flags(params.opt_profile);
        let use_vae_kernels = vae_opt.fused_groupnorm_silu_pad || vae_opt.fused_upsample_shuffle_pad;
        self.vae.set_opt_flags(vae_opt);

        // 2. Streaming FFmpeg decode + 3D Causal VAE encode.
        emit_progress(
            &mut on_progress,
            "vae_encode",
            0,
            1,
            0.02,
            Some(format!(
                "encoding {} frames ({}x{} -> {}x{}, padded {}x{}x{})",
                geom.orig_frames,
                geom.orig_w,
                geom.orig_h,
                geom.scaled_w,
                geom.target_h,
                geom.padded_frames,
                geom.target_h,
                geom.padded_w
            )),
            Some(NODE_VAE_ENCODE),
        );

        let mut reader = StreamingVideoReader::open(&self.ffmpeg_bins, input, &geom)?;
        let mut decode_ms = 0.0_f64;
        let mut encode_abort_err: Option<PipelineError> = None;
        let vae_encode_wall_start = Instant::now();
        let trace_ref = self.trace.clone();

        let encoded_res = self.vae.encode_sliced_with_progress(
            geom.padded_frames,
            params.vae_split_size,
            |start, end| {
                if cancel.load(Ordering::Relaxed) {
                    encode_abort_err = Some(PipelineError::Cancelled);
                    return Err(VaeError::InvalidInput("cancelled".into()));
                }
                let needed = end - start;
                let t_dec = Instant::now();
                let slice_opt = match reader.next_slice_rgb_bf16_mlx(needed) {
                    Ok(v) => v,
                    Err(e) => {
                        encode_abort_err = Some(PipelineError::Media(e));
                        return Err(VaeError::InvalidInput("media decode failed".into()));
                    }
                };
                decode_ms += t_dec.elapsed().as_secs_f64() * 1000.0;
                if let Some(ref tr) = trace_ref {
                    tr.inc_node(NODE_FFMPEG_DECODE);
                }

                match slice_opt {
                    Some((arr, got)) if got == needed => Ok(arr),
                    Some((_, got)) => {
                        encode_abort_err =
                            Some(PipelineError::Media(MediaError::FrameCountMismatch {
                                expected: needed,
                                actual: got,
                            }));
                        Err(VaeError::InvalidInput("short frame slice".into()))
                    }
                    None => {
                        encode_abort_err =
                            Some(PipelineError::Media(MediaError::FrameCountMismatch {
                                expected: geom.padded_frames,
                                actual: reader.frames_yielded(),
                            }));
                        Err(VaeError::InvalidInput("unexpected EOF".into()))
                    }
                }
            },
            |done, total| {
                if let Some(ref tr) = trace_ref {
                    tr.inc_node(NODE_VAE_ENCODE);
                }
                let frac = 0.02 + 0.10 * (done as f32 / total.max(1) as f32);
                emit_progress(
                    &mut on_progress,
                    "vae_encode",
                    done,
                    total,
                    frac,
                    Some(format!("VAE encode slice {done}/{total}")),
                    Some(NODE_VAE_ENCODE),
                );
            },
        );

        let encoded_5d = match encoded_res {
            Ok(latents) => latents,
            Err(vae_err) => {
                reader.abort();
                if let Some(err) = encode_abort_err {
                    return Err(err);
                }
                return Err(PipelineError::Vae(vae_err));
            }
        };
        drop(reader);

        let vae_encode_wall_ms = vae_encode_wall_start.elapsed().as_secs_f64() * 1000.0;
        let vae_encode_ms = (vae_encode_wall_ms - decode_ms).max(0.0);

        check_cancelled(cancel)?;

        // [1, T_lat, Z_H, Z_W, 16] -> [T_lat, Z_H, Z_W, 16]
        let cond_full = encoded_5d.squeeze_axis(0)?;
        let cond_shape = cond_full.shape();
        if cond_shape.len() != 4 || cond_shape[3] as usize != VAE_LATENT_CHANNELS {
            return Err(PipelineError::InvalidInput(format!(
                "unexpected VAE encoded latent shape {cond_shape:?}"
            )));
        }
        let t_lat = cond_shape[0] as usize;
        let z_h = cond_shape[1] as usize;
        let z_w = cond_shape[2] as usize;

        // 3. Temporal chunked NaDiT-3B flow-matching diffusion.
        let dit_start = Instant::now();
        let chunks = temporal_chunks(t_lat, params.chunk_size, params.overlap);
        let timesteps =
            uniform_trailing_timesteps(DEFAULT_NUM_TRAIN_TIMESTEPS as usize, params.steps);
        let dit_opt = dit_opt_flags_for_profile(params.opt_profile);
        let mut step_cache = build_step_cache(params.step_cache_mode);

        // VelocityGuard strictly enforces full CFG on every computed step (`cfg_cache = false`).
        let effective_cfg_cache =
            params.cfg_cache && params.step_cache_mode != StepCacheMode::VelocityGuard;
        let skip_both: HashSet<usize> = HashSet::new();
        let cfg_skip_steps = if effective_cfg_cache {
            cfg_cache_skip_steps(params.steps, &skip_both)
        } else {
            HashSet::new()
        };

        let loaded_noises = if let Some(ref load_path) = params.noise_load {
            Some(load_noise_map(load_path)?)
        } else {
            None
        };
        let mut dumped_noises: Vec<(String, MlxArray)> = Vec::new();
        let mut chunk_outputs: Vec<(usize, usize, MlxArray)> = Vec::with_capacity(chunks.len());

        let total_planned_steps = chunks.len().saturating_mul(timesteps.len()).max(1);
        let mut completed_steps = 0usize;
        let mut cache_hit_steps = 0usize;

        for (chunk_idx, &(c_start, c_end)) in chunks.iter().enumerate() {
            check_cancelled(cancel)?;
            if let Some(cache) = step_cache.as_deref_mut() {
                cache.on_chunk_start(chunk_idx);
            }
            let c_len = c_end - c_start;
            let cond_chunk = cond_full.slice_axis(0, c_start as i32, c_end as i32)?;
            let chunk_shape_i32 = [
                c_len as i32,
                z_h as i32,
                z_w as i32,
                VAE_LATENT_CHANNELS as i32,
            ];

            let (base_noise, aug_noise) = if let Some(ref map) = loaded_noises {
                let load_path = params.noise_load.as_deref().unwrap_or(Path::new(""));
                let base_key = format!("chunk_{chunk_idx}_base");
                let aug_key = format!("chunk_{chunk_idx}_aug");
                let base = resolve_loaded_noise(map, load_path, &base_key, &chunk_shape_i32)?;
                let aug = resolve_loaded_noise(map, load_path, &aug_key, &chunk_shape_i32)?;
                (base, aug)
            } else {
                sample_chunk_noises_bf16(&chunk_shape_i32, params.seed, params.shared_noise)?
            };

            if params.noise_dump.is_some() {
                dumped_noises.push((format!("chunk_{chunk_idx}_base"), base_noise.clone()));
                dumped_noises.push((format!("chunk_{chunk_idx}_aug"), aug_noise.clone()));
            }

            let cond_noisy =
                latent_condition_noise(&cond_chunk, &base_noise, &aug_noise, params.noise_scale)?;
            let cond_mask =
                MlxArray::ones(&[c_len as i32, z_h as i32, z_w as i32, 1], Dtype::BFloat16)?;
            let mut z = base_noise;
            let mut cached_cfg_delta: Option<MlxArray> = None;

            for (step_idx, &raw_t) in timesteps.iter().enumerate() {
                check_cancelled(cancel)?;

                let t_trans =
                    timestep_transform(raw_t, (c_len, z_h, z_w), DEFAULT_NUM_TRAIN_TIMESTEPS);
                let next_t_trans = if step_idx + 1 < timesteps.len() {
                    timestep_transform(
                        timesteps[step_idx + 1],
                        (c_len, z_h, z_w),
                        DEFAULT_NUM_TRAIN_TIMESTEPS,
                    )
                } else {
                    0.0
                };

                let model_input = ops::concatenate(&[&z, &cond_noisy, &cond_mask], 3)?;
                let use_cfg_cache = effective_cfg_cache
                    && cfg_skip_steps.contains(&step_idx)
                    && cached_cfg_delta.is_some();
                let compute_negative =
                    (params.cfg_scale - 1.0).abs() > f32::EPSILON && !use_cfg_cache;

                let (pred_pos, pred_neg_opt, step_cache_hit) = self.dit.forward_cfg_step_cached(
                    &model_input,
                    t_trans,
                    (c_len, z_h, z_w),
                    &self.pos_txt,
                    &self.neg_txt,
                    compute_negative,
                    &dit_opt,
                    step_idx,
                    timesteps.len(),
                    step_cache.as_deref_mut(),
                )?;
                if step_cache_hit {
                    cache_hit_steps += 1;
                }

                let velocity = if (params.cfg_scale - 1.0).abs() <= f32::EPSILON {
                    pred_pos.clone()
                } else if use_cfg_cache {
                    if !step_cache_hit {
                        cache_hit_steps += 1;
                    }
                    let delta = cached_cfg_delta
                        .as_ref()
                        .expect("cached_cfg_delta verified Some");
                    cfg_combine_cached(&pred_pos, delta, params.cfg_scale)?
                } else {
                    let pred_neg = pred_neg_opt
                        .as_ref()
                        .expect("pred_neg computed when compute_negative == true");
                    if effective_cfg_cache {
                        cached_cfg_delta = Some(pred_pos.sub(pred_neg)?);
                    }
                    cfg_combine(pred_neg, &pred_pos, params.cfg_scale)?
                };

                let next_z = euler_v_lerp_step(
                    &z,
                    &velocity,
                    t_trans,
                    next_t_trans,
                    DEFAULT_NUM_TRAIN_TIMESTEPS,
                )?;

                // Single-scalar GPU finite guard (also applies command-queue backpressure).
                let is_finite = if let Some(ref pred_neg) = pred_neg_opt {
                    check_step_finite(&[&pred_pos, pred_neg, &velocity, &next_z])?
                } else {
                    check_step_finite(&[&pred_pos, &velocity, &next_z])?
                };
                if !is_finite {
                    return Err(PipelineError::NonFiniteStep {
                        chunk: chunk_idx,
                        step: step_idx + 1,
                        total_steps: timesteps.len(),
                    });
                }

                z = next_z;
                completed_steps += 1;
                if let Some(ref tr) = self.trace {
                    tr.inc_node(NODE_NADIT_3B);
                }

                let frac = 0.12 + 0.76 * (completed_steps as f32 / total_planned_steps as f32);
                emit_progress(
                    &mut on_progress,
                    "nadit_3b",
                    completed_steps,
                    total_planned_steps,
                    frac,
                    Some(format!(
                        "chunk {}/{} · step {}/{}",
                        chunk_idx + 1,
                        chunks.len(),
                        step_idx + 1,
                        timesteps.len()
                    )),
                    Some(NODE_NADIT_3B),
                );
            }

            eval(&[&z])?;
            safe_clear_cache()?;
            chunk_outputs.push((c_start, c_end, z));
        }

        if let Some(ref dump_target) = params.noise_dump {
            let dump_path = resolve_noise_file_path(dump_target, true);
            let refs: Vec<(&str, &MlxArray)> = dumped_noises
                .iter()
                .map(|(name, arr)| (name.as_str(), arr))
                .collect();
            dump_noise_safetensors(&dump_path, &refs)?;
        }

        // 4. Cosine temporal chunk blending.
        let blended = blend_temporal_chunks(&chunk_outputs, t_lat)?;
        drop(chunk_outputs);
        drop(cond_full);
        drop(encoded_5d);

        let blended_5d = blended.expand_dims(0)?;
        eval(&[&blended_5d])?;
        safe_clear_cache()?;

        let dit_ms = dit_start.elapsed().as_secs_f64() * 1000.0;
        check_cancelled(cancel)?;

        // 5. 3D Causal VAE streaming decode -> Streaming FFmpeg encode.
        self.vae
            .ensure_decoder_variant(&self.model_dir, &params.decoder)?;
        self.vae.set_opt_flags(vae_opt);
        let allow_step2 = resolve_decode_step2(params.opt_profile);

        let mut writer = StreamingVideoWriter::open(
            &self.ffmpeg_bins,
            input,
            output,
            &geom,
            &probe,
            allow_overwrite,
        )?;

        let mut encode_write_ms = 0.0_f64;
        let mut decode_abort_err: Option<PipelineError> = None;
        let mut decoded_slice_idx = 0usize;
        let vae_decode_wall_start = Instant::now();
        let trace_dec = self.trace.clone();

        let decode_res = self.vae.decode_sliced_with_progress(
            &blended_5d,
            params.vae_split_size,
            allow_step2,
            |rgb_chunk| {
                if cancel.load(Ordering::Relaxed) {
                    decode_abort_err = Some(PipelineError::Cancelled);
                    return Err(VaeError::InvalidInput("cancelled".into()));
                }
                let slice_idx = decoded_slice_idx;
                decoded_slice_idx += 1;

                let (rgb_bytes, all_finite) = ndhwc_to_rgb24_opt(&rgb_chunk, use_vae_kernels)?;
                if !all_finite {
                    decode_abort_err =
                        Some(PipelineError::NonFiniteDecodedPixels { slice: slice_idx });
                    return Err(VaeError::InvalidInput("non-finite decoded pixels".into()));
                }

                let chunk_frames = rgb_chunk.dim(1) as usize;
                let t_enc = Instant::now();
                if let Err(media_err) = writer.write_frames_rgb24(&rgb_bytes, chunk_frames) {
                    decode_abort_err = Some(PipelineError::Media(media_err));
                    return Err(VaeError::InvalidInput("ffmpeg encode write failed".into()));
                }
                encode_write_ms += t_enc.elapsed().as_secs_f64() * 1000.0;
                if let Some(ref tr) = trace_dec {
                    tr.inc_node(NODE_FFMPEG_ENCODE);
                }
                Ok(())
            },
            |done, total| {
                if let Some(ref tr) = trace_dec {
                    tr.inc_node(NODE_VAE_DECODE);
                }
                let frac = 0.88 + 0.10 * (done as f32 / total.max(1) as f32);
                emit_progress(
                    &mut on_progress,
                    "vae_decode",
                    done,
                    total,
                    frac,
                    Some(format!("VAE decode + encode slice {done}/{total}")),
                    Some(NODE_VAE_DECODE),
                );
            },
        );

        if let Err(vae_err) = decode_res {
            writer.abort();
            if let Some(err) = decode_abort_err {
                return Err(err);
            }
            return Err(PipelineError::Vae(vae_err));
        }

        if cancel.load(Ordering::Relaxed) {
            writer.abort();
            return Err(PipelineError::Cancelled);
        }

        let vae_decode_wall_ms = vae_decode_wall_start.elapsed().as_secs_f64() * 1000.0;
        let vae_decode_ms = (vae_decode_wall_ms - encode_write_ms).max(0.0);

        emit_progress(
            &mut on_progress,
            "finalizing",
            1,
            1,
            0.99,
            Some("finalizing MP4 container and committing output".into()),
            Some(NODE_FFMPEG_ENCODE),
        );

        let t_finish = Instant::now();
        let committed_output = writer.finish()?;
        let encode_ms = encode_write_ms + t_finish.elapsed().as_secs_f64() * 1000.0;

        safe_clear_cache()?;
        let peak_memory_bytes = peak_memory().unwrap_or(0);
        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;

        emit_progress(
            &mut on_progress,
            "completed",
            1,
            1,
            1.0,
            Some(format!("saved to {}", committed_output.display())),
            Some(NODE_FFMPEG_ENCODE),
        );

        Ok(RestoreRunResult {
            input_path: input.to_path_buf(),
            output_path: committed_output,
            geometry: geom,
            timings: StageTimings {
                decode_ms,
                vae_encode_ms,
                dit_ms,
                vae_decode_ms,
                encode_ms,
                total_ms,
                peak_memory_bytes,
                cache_hit_steps,
                total_diffusion_steps: completed_steps,
            },
        })
    }
}

fn check_cancelled(cancel: &AtomicBool) -> Result<(), PipelineError> {
    if cancel.load(Ordering::Relaxed) {
        Err(PipelineError::Cancelled)
    } else {
        Ok(())
    }
}

fn emit_progress(
    on_progress: &mut impl FnMut(RestoreProgress),
    stage: &str,
    step: usize,
    total_steps: usize,
    fraction: f32,
    message: Option<String>,
    node_id: Option<usize>,
) {
    on_progress(RestoreProgress {
        stage: stage.to_string(),
        step,
        total_steps,
        fraction: fraction.clamp(0.0, 1.0),
        message,
        node_id,
    });
}

fn env_bool_override(name: &str, default: bool) -> bool {
    match std::env::var(name).ok().as_deref().map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => default,
    }
}

fn dit_opt_flags_for_profile(profile: OptProfile) -> DitOptFlags {
    let base = match profile {
        OptProfile::Baseline => DitOptFlags::default(),
        OptProfile::Tier1 | OptProfile::Tier2 => DitOptFlags {
            block0_shared_qkv: true,
            batched_cfg_vid_gemm: true,
            fused_mlp_gu: true,
            bucketed_window_sdpa: true,
            use_metal_kernels: true,
            cache_txt_in: true,
        },
    };
    DitOptFlags {
        block0_shared_qkv: env_bool_override("RUMLX_RESTORE_T1_BLOCK0_QKV", base.block0_shared_qkv),
        batched_cfg_vid_gemm: env_bool_override(
            "RUMLX_RESTORE_T1_BATCH_CFG",
            base.batched_cfg_vid_gemm,
        ),
        fused_mlp_gu: env_bool_override("RUMLX_RESTORE_T1_FUSED_MLP", base.fused_mlp_gu),
        bucketed_window_sdpa: env_bool_override(
            "RUMLX_RESTORE_T1_BUCKET_SDPA",
            base.bucketed_window_sdpa,
        ),
        use_metal_kernels: env_bool_override("RUMLX_RESTORE_T1_KERNELS", base.use_metal_kernels),
        cache_txt_in: base.cache_txt_in,
    }
}

fn resolve_vae_opt_flags(profile: OptProfile) -> VaeOptFlags {
    // Custom fused VAE GroupNorm/Upsample kernels reverted as default on Apple M5 Max
    // (slower than MLX built-ins), while strictly-lossless `conv3d -> conv2d` temporal-tap
    // decomposition eliminates MLX's explicit 3D im2col buffer.
    let use_vae_kernels = env_bool_override("RUMLX_RESTORE_T1_VAE_KERNELS", false);
    let conv3d_via_conv2d = env_bool_override(
        "RUMLX_RESTORE_T1_CONV2D_DECOMP",
        !matches!(profile, OptProfile::Baseline),
    );
    VaeOptFlags {
        fused_groupnorm_silu_pad: use_vae_kernels,
        fused_upsample_shuffle_pad: use_vae_kernels,
        conv3d_via_conv2d,
    }
}

fn resolve_decode_step2(_profile: OptProfile) -> bool {
    // Reverted as default on Apple M5 Max: decode_latent_step=2 regressed 720p vae_dec
    // from 58.89s to 88.16s and spiked peak Metal memory from 57.16 GiB to 92.34 GiB.
    env_bool_override("RUMLX_RESTORE_T1_DECODE_STEP2", false)
}

/// Resolves a `--noise-dump` / `--noise-load` path: if it is a directory (or lacks a `.safetensors`
/// extension when dumping), resolves to `<dir>/noise.safetensors`.
fn resolve_noise_file_path(path: &Path, for_dump: bool) -> PathBuf {
    let has_safetensors_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"));
    if path.is_dir() || (!has_safetensors_ext && (for_dump || !path.is_file())) {
        path.join(DEFAULT_NOISE_FILENAME)
    } else {
        path.to_path_buf()
    }
}

fn load_noise_map(path: &Path) -> Result<HashMap<String, MlxArray>, PipelineError> {
    let single_file = resolve_noise_file_path(path, false);
    if single_file.is_file() {
        return Ok(load_noise_safetensors(&single_file)?);
    }

    // Fallback: directory containing per-chunk safetensors files (e.g. `chunk_0_base.safetensors`).
    if path.is_dir() {
        let mut combined = HashMap::new();
        for entry in std::fs::read_dir(path)? {
            let entry = entry?;
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
            {
                let map = load_noise_safetensors(&p)?;
                for (k, v) in map {
                    combined.insert(k, v);
                }
            }
        }
        if !combined.is_empty() {
            return Ok(combined);
        }
    }

    Ok(load_noise_safetensors(&single_file)?)
}

fn resolve_loaded_noise(
    map: &HashMap<String, MlxArray>,
    source_path: &Path,
    key: &str,
    expected_shape: &[i32; 4],
) -> Result<MlxArray, PipelineError> {
    let arr = map.get(key).ok_or_else(|| PipelineError::MissingNoiseKey {
        path: source_path.to_path_buf(),
        key: key.to_string(),
    })?;
    if arr.shape().as_slice() != expected_shape {
        return Err(PipelineError::InvalidInput(format!(
            "loaded noise `{key}` shape {:?} does not match expected chunk shape {expected_shape:?}",
            arr.shape()
        )));
    }
    if arr.dtype() == Dtype::BFloat16 {
        Ok(arr.clone())
    } else {
        Ok(arr.astype(Dtype::BFloat16)?)
    }
}
