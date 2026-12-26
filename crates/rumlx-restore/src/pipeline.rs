//! End-to-end streaming restoration pipeline orchestration, finite guards, and stage metrics
//! for `Topaz-StarLightPrecise` (SLP26: 3B NaDiT + 3D Causal VAE).

use std::collections::{HashMap, HashSet, VecDeque};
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

pub use crate::config::{RestoreJobParams, RestoreJobRequest};
use crate::config::{
    BlockResidency, DEFAULT_DECODER_FILENAME, GeometryPlan, JobCancelState, NODE_FFMPEG_DECODE,
    NODE_FFMPEG_ENCODE, NODE_NADIT_3B, NODE_VAE_DECODE, NODE_VAE_ENCODE, PrecisionMode,
    ResolutionMode, RestoreConfigError, RestoreEffectiveParams, RestoreOptOverrides, RestorePolicy,
    compute_geometry, effective_decode_latent_step, estimate_restore_budget,
    paths_refer_to_same_file,
};
use crate::dit::{DitError, DitOptFlags, NaDiT3B};
use crate::media::{
    FfmpegBins, MediaError, StreamingVideoReader, StreamingVideoWriter, VideoProbe,
    discover_ffmpeg_bins, probe_video_with_cancel,
};
use crate::pt_loader::{PtLoadError, load_pt_bf16_tensor};
use crate::schedule::{
    DEFAULT_NUM_TRAIN_TIMESTEPS, RollingTemporalBlender, ScheduleError, cfg_cache_skip_steps,
    cfg_combine, cfg_combine_cached, check_step_finite, dump_noise_safetensors_checked,
    euler_v_lerp_step, latent_condition_noise, load_noise_safetensors, sample_chunk_noises_bf16,
    temporal_chunks, timestep_transform, uniform_trailing_timesteps,
};
use crate::step_cache::build_step_cache_with_thresholds;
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

    #[error(
        "insufficient worker memory budget for {target_height}p restore job: required {required_bytes} bytes > available cap {available_bytes} bytes"
    )]
    InsufficientMemory {
        required_bytes: u64,
        available_bytes: u64,
        target_height: usize,
    },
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

/// Pre-flight resolution-aware job memory check comparing the hard RAM budget for
/// `target_height` against the worker's admitted `memory_cap_bytes` (no-op when `0`).
pub fn check_job_memory_budget(
    residency: BlockResidency,
    precision: PrecisionMode,
    target_height: usize,
    memory_cap_bytes: u64,
    total_ram_bytes: u64,
) -> Result<(), PipelineError> {
    if memory_cap_bytes == 0 {
        return Ok(());
    }
    let job_res = if target_height > 480 {
        ResolutionMode::P720
    } else {
        ResolutionMode::P480
    };
    let needed =
        estimate_restore_budget(residency, precision, job_res, total_ram_bytes).hard_ram_cap_bytes;
    if needed > memory_cap_bytes {
        return Err(PipelineError::InsufficientMemory {
            required_bytes: needed,
            available_bytes: memory_cap_bytes,
            target_height,
        });
    }
    Ok(())
}

struct RestoreJobPlan {
    policy: RestorePolicy,
    dump_path_checked: Option<PathBuf>,
    probe: VideoProbe,
    geom: GeometryPlan,
    t_lat: usize,
    z_h: usize,
    z_w: usize,
    chunks: Vec<(usize, usize)>,
    timesteps: Vec<f32>,
    enc_vae_opt: VaeOptFlags,
    dec_vae_opt: VaeOptFlags,
    use_vae_kernels: bool,
    first_enc_chunk: usize,
    encode_streaming: bool,
    total_enc_slices: usize,
    dec_latent_step: usize,
    first_dec_step: usize,
    decode_streaming: bool,
    total_dec_slices: usize,
    dit_opt: DitOptFlags,
    effective_cfg_cache: bool,
    cfg_skip_steps: HashSet<usize>,
    total_planned_steps: usize,
}

/// End-to-end pure-Rust restoration pipeline holding resident embeddings, 3D Causal VAE,
/// and 3B NaDiT backbone.
pub struct RestorePipeline {
    model_dir: PathBuf,
    effective_params: RestoreEffectiveParams,
    opt_overrides: RestoreOptOverrides,
    ffmpeg_bins: FfmpegBins,
    vae: VideoAutoencoder3D,
    dit: NaDiT3B,
    pos_txt: MlxArray,
    neg_txt: MlxArray,
    trace: Option<Arc<TraceRegistry>>,
    memory_cap_bytes: u64,
}

impl RestorePipeline {
    /// Loads `pos_emb.pt`, `neg_emb.pt`, 3D Causal VAE, and 3B NaDiT from `model_dir`
    /// and verifies `ffmpeg`/`ffprobe` availability.
    pub fn new(
        model_dir: &Path,
        effective_params: RestoreEffectiveParams,
    ) -> Result<Self, PipelineError> {
        effective_params.validate()?;
        let opt_overrides = RestoreOptOverrides::from_env();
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
        let dit = NaDiT3B::load_with_q8_start(
            model_dir,
            effective_params.block_residency,
            effective_params.effective_precision(),
            opt_overrides.q8_start_block,
        )?;

        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            effective_params,
            opt_overrides,
            ffmpeg_bins,
            vae,
            dit,
            pos_txt,
            neg_txt,
            trace: None,
            memory_cap_bytes: 0,
        })
    }

    /// Attaches a [`TraceRegistry`] to record live 5-node DAG execution counters.
    pub fn with_trace(mut self, trace: Arc<TraceRegistry>) -> Self {
        self.trace = Some(trace);
        self
    }

    /// Configures the worker's admitted memory cap in bytes so out-of-budget jobs (e.g. a 720p
    /// job submitted to a worker admitted for 480p) fail fast before Metal OOM.
    pub fn with_memory_cap(mut self, cap_bytes: u64) -> Self {
        self.memory_cap_bytes = cap_bytes;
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

    /// Executes the full rolling streaming restoration pipeline on `input`, writing atomically
    /// to `output`.
    ///
    /// - When `allow_overwrite == false`, commits via strict atomic exclusive move (auto-numbering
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
        on_progress: impl FnMut(RestoreProgress),
    ) -> Result<RestoreRunResult, PipelineError> {
        let policy = RestorePolicy::resolve_with_overrides(
            &self.effective_params,
            params,
            self.opt_overrides,
        )?;
        let cancel_state = JobCancelState::new();
        self.run_file_inner(
            input,
            output,
            allow_overwrite,
            policy,
            &cancel_state,
            Some(cancel),
            on_progress,
        )
    }

    /// Like [`Self::run_file`], coordinating cancellation and irrevocable final commit through
    /// an atomic [`JobCancelState`] (`Running -> Cancelling` vs `Running -> Committing`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_file_with_cancel_state(
        &mut self,
        input: &Path,
        output: &Path,
        allow_overwrite: bool,
        params: &RestoreJobParams,
        cancel_state: &JobCancelState,
        on_progress: impl FnMut(RestoreProgress),
    ) -> Result<RestoreRunResult, PipelineError> {
        let policy = RestorePolicy::resolve_with_overrides(
            &self.effective_params,
            params,
            self.opt_overrides,
        )?;
        self.run_file_with_policy(
            input,
            output,
            &policy,
            allow_overwrite,
            cancel_state,
            on_progress,
        )
    }

    /// Executes the pipeline using a pre-validated [`RestorePolicy`] without re-validating
    /// parameters or re-reading environment overrides.
    pub fn run_file_with_policy(
        &mut self,
        input_path: &Path,
        output_path: &Path,
        policy: &RestorePolicy,
        overwrite: bool,
        cancel: &JobCancelState,
        on_progress: impl FnMut(RestoreProgress),
    ) -> Result<RestoreRunResult, PipelineError> {
        self.run_file_inner(
            input_path,
            output_path,
            overwrite,
            policy.clone(),
            cancel,
            None,
            on_progress,
        )
    }

    fn plan_restore_job(
        &self,
        input: &Path,
        policy: RestorePolicy,
        dump_path_checked: Option<PathBuf>,
        is_cancelled: &impl Fn() -> bool,
        on_progress: &mut impl FnMut(RestoreProgress),
    ) -> Result<RestoreJobPlan, PipelineError> {
        // 1. Cancellable input video probe + aligned geometry plan + pre-flight memory check.
        emit_progress(
            on_progress,
            "probing",
            0,
            1,
            0.01,
            Some("probing input video metadata".into()),
            Some(NODE_FFMPEG_DECODE),
        );
        let probe = probe_video_with_cancel(&self.ffmpeg_bins, input, is_cancelled)
            .map_err(map_media_err)?;
        let geom = compute_geometry(
            probe.width,
            probe.height,
            probe.frame_count,
            policy.job.resolution_mode,
        )?;
        check_cancelled_fn(is_cancelled)?;

        let total_ram = rumlx_core::read_total_ram_bytes().unwrap_or(self.memory_cap_bytes);
        check_job_memory_budget(
            policy.block_residency,
            policy.effective_precision(),
            geom.target_h,
            self.memory_cap_bytes,
            total_ram,
        )?;

        let t_lat = 1 + (geom.padded_frames - 1) / 4;
        let z_h = geom.target_h / 8;
        let z_w = geom.padded_w / 8;
        let chunks = temporal_chunks(t_lat, policy.job.chunk_size, policy.job.overlap);
        let timesteps =
            uniform_trailing_timesteps(DEFAULT_NUM_TRAIN_TIMESTEPS as usize, policy.job.steps);

        let (enc_vae_opt, dec_vae_opt) = policy.vae_opt_flags();
        let use_vae_kernels =
            dec_vae_opt.fused_groupnorm_silu_pad || dec_vae_opt.fused_upsample_shuffle_pad;
        let allow_step2 = policy.decode_step2();

        let first_enc_chunk = policy.job.vae_split_size + 1;
        let encode_streaming = geom.padded_frames > first_enc_chunk;
        let total_enc_slices = if encode_streaming {
            1 + (geom.padded_frames - first_enc_chunk).div_ceil(policy.job.vae_split_size)
        } else {
            1
        };

        let (dec_latent_step, first_dec_step) =
            effective_decode_latent_step(policy.job.vae_split_size, z_h, z_w, allow_step2);
        let decode_streaming = t_lat > first_dec_step;
        let total_dec_slices = if decode_streaming {
            1 + (t_lat - first_dec_step).div_ceil(dec_latent_step)
        } else {
            1
        };

        let dit_opt = policy.dit_opt_flags();
        let effective_cfg_cache = policy.effective_cfg_cache();
        let skip_both: HashSet<usize> = HashSet::new();
        let cfg_skip_steps = if effective_cfg_cache {
            cfg_cache_skip_steps(policy.job.steps, &skip_both)
        } else {
            HashSet::new()
        };
        let total_planned_steps = chunks.len().saturating_mul(timesteps.len()).max(1);

        Ok(RestoreJobPlan {
            policy,
            dump_path_checked,
            probe,
            geom,
            t_lat,
            z_h,
            z_w,
            chunks,
            timesteps,
            enc_vae_opt,
            dec_vae_opt,
            use_vae_kernels,
            first_enc_chunk,
            encode_streaming,
            total_enc_slices,
            dec_latent_step,
            first_dec_step,
            decode_streaming,
            total_dec_slices,
            dit_opt,
            effective_cfg_cache,
            cfg_skip_steps,
            total_planned_steps,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_file_inner(
        &mut self,
        input: &Path,
        output: &Path,
        allow_overwrite: bool,
        policy: RestorePolicy,
        cancel_state: &JobCancelState,
        external_cancel: Option<&AtomicBool>,
        mut on_progress: impl FnMut(RestoreProgress),
    ) -> Result<RestoreRunResult, PipelineError> {
        let is_cancelled = || {
            cancel_state.is_cancelled()
                || external_cancel.is_some_and(|c| c.load(Ordering::Acquire))
        };
        check_cancelled_fn(&is_cancelled)?;

        let dump_path_checked = validate_job_paths(input, output, allow_overwrite, &policy.job)?;

        let _ = reset_peak_memory();
        let total_start = Instant::now();

        let RestoreJobPlan {
            policy,
            dump_path_checked,
            probe,
            geom,
            t_lat,
            z_h,
            z_w,
            chunks,
            timesteps,
            enc_vae_opt,
            dec_vae_opt,
            use_vae_kernels,
            first_enc_chunk,
            encode_streaming,
            total_enc_slices,
            dec_latent_step,
            first_dec_step,
            decode_streaming,
            total_dec_slices,
            dit_opt,
            effective_cfg_cache,
            cfg_skip_steps,
            total_planned_steps,
        } = self.plan_restore_job(
            input,
            policy,
            dump_path_checked,
            &is_cancelled,
            &mut on_progress,
        )?;
        let params = &policy.job;

        // Prepare VAE decoder variant and opt flags upfront before starting disjoint sessions.
        self.vae
            .ensure_decoder_variant(&self.model_dir, &params.decoder)?;
        self.vae
            .set_encoder_decoder_opt_flags(enc_vae_opt, dec_vae_opt);

        let mut step_cache = build_step_cache_with_thresholds(
            params.step_cache_mode,
            policy.step_cache_thresholds(),
        );

        let loaded_noises = if let Some(ref load_path) = params.noise_load {
            Some(load_noise_map(load_path)?)
        } else {
            None
        };
        let mut dumped_noises: Vec<(String, MlxArray)> = Vec::new();
        let mut completed_steps = 0usize;
        let mut cache_hit_steps = 0usize;

        let mut decode_ms = 0.0_f64;
        let mut vae_encode_ms = 0.0_f64;
        let mut dit_ms = 0.0_f64;
        let mut vae_decode_ms = 0.0_f64;
        let mut encode_write_ms = 0.0_f64;

        let mut encoded_frames = 0usize;
        let mut total_encoded_latents = 0usize;
        let mut enc_slices_done = 0usize;
        let mut decoded_latents = 0usize;
        let mut dec_slices_done = 0usize;

        let mut writer: Option<StreamingVideoWriter> = None;

        emit_progress(
            &mut on_progress,
            "vae_encode",
            0,
            total_enc_slices,
            0.02,
            Some(format!(
                "streaming {} frames ({}x{} -> {}x{}, padded {}x{}x{})",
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

        // 2-5. O(chunk_size) rolling streaming pipeline:
        //      FFmpeg decode -> VAE encode -> NaDiT diffusion -> FP32 rolling blend ->
        //      VAE decode -> FFmpeg encode.
        {
            let mut reader = Some(
                StreamingVideoReader::open_with_stream(
                    &self.ffmpeg_bins,
                    input,
                    &geom,
                    probe.video_stream_index,
                    None,
                )
                .map_err(map_media_err)?,
            );
            let (enc_sess_raw, mut dec_sess) = self
                .vae
                .start_streaming_sessions(encode_streaming, decode_streaming)?;
            let mut enc_sess = Some(enc_sess_raw);

            // Rolling conditioning window: each element is `[1, Z_H, Z_W, 16]` BF16.
            let mut cond_window_start = 0usize;
            let mut cond_frames: VecDeque<MlxArray> = VecDeque::new();

            // Rolling FP32 temporal blend window (length <= chunk_size).
            let mut blender = RollingTemporalBlender::new(t_lat, chunks.clone())?;

            // Rolling finalized latent queue waiting for VAE decode slices.
            let mut decode_queue: VecDeque<MlxArray> = VecDeque::new();

            for (chunk_idx, &(c_start, c_end)) in chunks.iter().enumerate() {
                check_cancelled_fn(&is_cancelled)?;
                if let Some(cache) = step_cache.as_deref_mut() {
                    cache.on_chunk_start(chunk_idx);
                }

                // 2a. Pull encode slices ONLY until `cond_window_end >= c_end`.
                while cond_window_start + cond_frames.len() < c_end {
                    check_cancelled_fn(&is_cancelled)?;

                    let remaining_rgb = geom.padded_frames.saturating_sub(encoded_frames);
                    if remaining_rgb == 0 {
                        return Err(PipelineError::InvalidInput(format!(
                            "VAE encoder produced {} latent frames, fewer than required chunk end {c_end}",
                            cond_window_start + cond_frames.len()
                        )));
                    }
                    let slice_rgb_len = if encoded_frames == 0 {
                        remaining_rgb.min(first_enc_chunk)
                    } else {
                        remaining_rgb.min(params.vae_split_size)
                    };

                    let t_dec = Instant::now();
                    let slice_opt = reader
                        .as_mut()
                        .ok_or(PipelineError::Media(MediaError::ReaderClosed))?
                        .next_slice_rgb_bf16_mlx_with_cancel(slice_rgb_len, &is_cancelled)
                        .map_err(map_media_err)?;
                    decode_ms += t_dec.elapsed().as_secs_f64() * 1000.0;
                    if let Some(ref tr) = self.trace {
                        tr.inc_node(NODE_FFMPEG_DECODE);
                    }

                    let (rgb_arr, got) = match slice_opt {
                        Some((arr, got)) if got == slice_rgb_len => (arr, got),
                        Some((_, got)) => {
                            return Err(PipelineError::Media(MediaError::FrameCountMismatch {
                                expected: slice_rgb_len,
                                actual: got,
                            }));
                        }
                        None => {
                            return Err(PipelineError::Media(MediaError::FrameCountMismatch {
                                expected: geom.padded_frames,
                                actual: encoded_frames,
                            }));
                        }
                    };

                    let t_venc = Instant::now();
                    let lat_5d = enc_sess
                        .as_mut()
                        .ok_or(PipelineError::Vae(VaeError::EncoderNotLoaded))?
                        .encode_slice(&rgb_arr)?;
                    drop(rgb_arr);
                    eval(&[&lat_5d])?;
                    safe_clear_cache()?;
                    vae_encode_ms += t_venc.elapsed().as_secs_f64() * 1000.0;

                    let lat_shape = lat_5d.shape();
                    if lat_shape.len() != 5
                        || lat_shape[0] != 1
                        || lat_shape[2] as usize != z_h
                        || lat_shape[3] as usize != z_w
                        || lat_shape[4] as usize != VAE_LATENT_CHANNELS
                    {
                        return Err(PipelineError::InvalidInput(format!(
                            "unexpected VAE encoded latent slice shape {lat_shape:?} (expected [1, T, {z_h}, {z_w}, {VAE_LATENT_CHANNELS}])"
                        )));
                    }

                    let lat_4d = lat_5d.squeeze_axis(0)?;
                    let t_slice = lat_4d.dim(0) as usize;
                    if t_slice == 1 {
                        cond_frames.push_back(lat_4d);
                    } else {
                        for t in 0..t_slice {
                            let frame = lat_4d
                                .slice_axis(0, t as i32, (t + 1) as i32)?
                                .contiguous()?;
                            eval(&[&frame])?;
                            cond_frames.push_back(frame);
                        }
                    }

                    encoded_frames += got;
                    total_encoded_latents += t_slice;
                    enc_slices_done += 1;

                    if let Some(ref tr) = self.trace {
                        tr.inc_node(NODE_VAE_ENCODE);
                    }
                    emit_progress(
                        &mut on_progress,
                        "vae_encode",
                        enc_slices_done,
                        total_enc_slices,
                        compute_streaming_progress(
                            enc_slices_done,
                            total_enc_slices,
                            completed_steps,
                            total_planned_steps,
                            dec_slices_done,
                            total_dec_slices,
                        ),
                        Some(format!(
                            "VAE encode slice {enc_slices_done}/{total_enc_slices}"
                        )),
                        Some(NODE_VAE_ENCODE),
                    );

                    // Release reader and encoder session as soon as all padded frames are encoded.
                    if encoded_frames == geom.padded_frames {
                        reader = None;
                        enc_sess = None;
                        safe_clear_cache()?;
                    }
                }

                // Pop conditioning frames strictly before `c_start`.
                while cond_window_start < c_start {
                    cond_frames.pop_front();
                    cond_window_start += 1;
                }

                let c_len = c_end - c_start;
                if cond_window_start != c_start || cond_frames.len() < c_len {
                    return Err(PipelineError::InvalidInput(format!(
                        "conditioning window mismatch for chunk ({c_start}, {c_end}): window_start={cond_window_start}, len={}",
                        cond_frames.len()
                    )));
                }

                let t_dit_chunk = Instant::now();
                let cond_chunk = if c_len == 1 {
                    cond_frames[0].clone()
                } else {
                    let refs: Vec<&MlxArray> = cond_frames.iter().take(c_len).collect();
                    ops::concatenate(&refs, 0)?
                };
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

                if dump_path_checked.is_some() {
                    dumped_noises.push((format!("chunk_{chunk_idx}_base"), base_noise.clone()));
                    dumped_noises.push((format!("chunk_{chunk_idx}_aug"), aug_noise.clone()));
                }

                let cond_noisy = latent_condition_noise(
                    &cond_chunk,
                    &base_noise,
                    &aug_noise,
                    params.noise_scale,
                )?;
                drop(cond_chunk);

                // Drop conditioning frames no longer needed by subsequent chunks before diffusing.
                let next_c_start = if chunk_idx + 1 < chunks.len() {
                    chunks[chunk_idx + 1].0
                } else {
                    t_lat
                };
                while cond_window_start < next_c_start && !cond_frames.is_empty() {
                    cond_frames.pop_front();
                    cond_window_start += 1;
                }

                let cond_mask =
                    MlxArray::ones(&[c_len as i32, z_h as i32, z_w as i32, 1], Dtype::BFloat16)?;
                let mut z = base_noise;
                let mut cached_cfg_delta: Option<MlxArray> = None;

                // 3. NaDiT-3B flow-matching diffusion for this chunk.
                for (step_idx, &raw_t) in timesteps.iter().enumerate() {
                    check_cancelled_fn(&is_cancelled)?;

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

                    let (pred_pos, pred_neg_opt, step_cache_hit) =
                        self.dit.forward_cfg_step_cached(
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

                    emit_progress(
                        &mut on_progress,
                        "nadit_3b",
                        completed_steps,
                        total_planned_steps,
                        compute_streaming_progress(
                            enc_slices_done,
                            total_enc_slices,
                            completed_steps,
                            total_planned_steps,
                            dec_slices_done,
                            total_dec_slices,
                        ),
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

                // 4. Rolling FP32 cosine temporal blend accumulation (O(chunk_size) memory).
                let is_last_chunk = chunk_idx + 1 == chunks.len();
                let finalized_frames = blender.push_chunk(chunk_idx, &z)?;
                if !finalized_frames.is_empty() {
                    let fin_refs: Vec<&MlxArray> = finalized_frames.iter().collect();
                    eval(&fin_refs)?;
                    decode_queue.extend(finalized_frames);
                }

                // Materialize remaining unfinalized overlap accumulators so `z` is freed immediately.
                blender.eval_pending()?;
                drop(z);
                drop(cond_noisy);
                drop(cond_mask);
                drop(cached_cfg_delta);
                safe_clear_cache()?;
                dit_ms += t_dit_chunk.elapsed().as_secs_f64() * 1000.0;

                // 5. Drain finalized latents through streaming VAE decode -> lazy FFmpeg writer.
                loop {
                    let needed_lat = if decoded_latents == 0 {
                        first_dec_step.min(t_lat)
                    } else {
                        dec_latent_step
                    };
                    let take_lat = if decode_queue.len() >= needed_lat {
                        needed_lat
                    } else if is_last_chunk && !decode_queue.is_empty() {
                        decode_queue.len()
                    } else {
                        break;
                    };

                    check_cancelled_fn(&is_cancelled)?;

                    if writer.is_none() {
                        writer = Some(
                            StreamingVideoWriter::open_cancellable(
                                &self.ffmpeg_bins,
                                input,
                                output,
                                &geom,
                                &probe,
                                allow_overwrite,
                                None,
                            )
                            .map_err(map_media_err)?,
                        );
                    }

                    let mut slice_frames = Vec::with_capacity(take_lat);
                    for _ in 0..take_lat {
                        slice_frames
                            .push(decode_queue.pop_front().expect("checked decode_queue len"));
                    }
                    let z_slice_4d = if take_lat == 1 {
                        slice_frames.pop().expect("take_lat == 1")
                    } else {
                        let refs: Vec<&MlxArray> = slice_frames.iter().collect();
                        ops::concatenate(&refs, 0)?
                    };
                    let z_slice_5d = z_slice_4d.expand_dims(0)?;

                    let t_vdec = Instant::now();
                    let rgb_chunk = dec_sess.decode_slice(&z_slice_5d)?;
                    drop(z_slice_5d);
                    drop(z_slice_4d);
                    drop(slice_frames);
                    eval(&[&rgb_chunk])?;
                    let (rgb_bytes, all_finite) = ndhwc_to_rgb24_opt(&rgb_chunk, use_vae_kernels)?;
                    let chunk_frames = rgb_chunk.dim(1) as usize;
                    drop(rgb_chunk);
                    safe_clear_cache()?;
                    vae_decode_ms += t_vdec.elapsed().as_secs_f64() * 1000.0;

                    if !all_finite {
                        if let Some(w) = writer.take() {
                            w.abort();
                        }
                        return Err(PipelineError::NonFiniteDecodedPixels {
                            slice: dec_slices_done,
                        });
                    }

                    let t_fenc = Instant::now();
                    writer
                        .as_mut()
                        .expect("writer lazily opened")
                        .write_frames_rgb24_with_cancel(&rgb_bytes, chunk_frames, &is_cancelled)
                        .map_err(map_media_err)?;
                    encode_write_ms += t_fenc.elapsed().as_secs_f64() * 1000.0;

                    decoded_latents += take_lat;
                    dec_slices_done += 1;
                    if let Some(ref tr) = self.trace {
                        tr.inc_node(NODE_VAE_DECODE);
                        tr.inc_node(NODE_FFMPEG_ENCODE);
                    }
                    emit_progress(
                        &mut on_progress,
                        "vae_decode",
                        dec_slices_done,
                        total_dec_slices,
                        compute_streaming_progress(
                            enc_slices_done,
                            total_enc_slices,
                            completed_steps,
                            total_planned_steps,
                            dec_slices_done,
                            total_dec_slices,
                        ),
                        Some(format!(
                            "VAE decode + encode slice {dec_slices_done}/{total_dec_slices}"
                        )),
                        Some(NODE_VAE_DECODE),
                    );
                }
            }

            if total_encoded_latents != t_lat {
                return Err(PipelineError::InvalidInput(format!(
                    "encoded latent frame count ({total_encoded_latents}) != expected ({t_lat})"
                )));
            }
            if decoded_latents != t_lat || !decode_queue.is_empty() || !blender.is_empty() {
                return Err(PipelineError::InvalidInput(format!(
                    "streaming pipeline drained {decoded_latents}/{t_lat} latents (queued={}, blend_rem={})",
                    decode_queue.len(),
                    blender.pending_len()
                )));
            }
            blender.finish()?;

            // Explicit drop releases reader, encoder session, and decoder session cleanly.
            drop(reader);
            drop(enc_sess);
            drop(dec_sess);
        }

        if let Some(ref dump_path) = dump_path_checked {
            let refs: Vec<(&str, &MlxArray)> = dumped_noises
                .iter()
                .map(|(name, arr)| (name.as_str(), arr))
                .collect();
            dump_noise_safetensors_checked(dump_path, &refs, allow_overwrite)?;
        }

        check_cancelled_fn(&is_cancelled)?;

        let writer = writer.ok_or_else(|| {
            PipelineError::InvalidInput("streaming writer was never initialized".into())
        })?;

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
        let committed_output = writer
            .finish_with_cancel(cancel_state, &is_cancelled)
            .map_err(map_media_err)?;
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

fn map_media_err(err: MediaError) -> PipelineError {
    match err {
        MediaError::Cancelled => PipelineError::Cancelled,
        other => PipelineError::Media(other),
    }
}

fn check_cancelled_fn(is_cancelled: &impl Fn() -> bool) -> Result<(), PipelineError> {
    if is_cancelled() {
        Err(PipelineError::Cancelled)
    } else {
        Ok(())
    }
}

fn compute_streaming_progress(
    enc_done: usize,
    enc_total: usize,
    dit_done: usize,
    dit_total: usize,
    dec_done: usize,
    dec_total: usize,
) -> f32 {
    let enc_f = enc_done as f32 / enc_total.max(1) as f32;
    let dit_f = dit_done as f32 / dit_total.max(1) as f32;
    let dec_f = dec_done as f32 / dec_total.max(1) as f32;
    (0.02 + 0.10 * enc_f + 0.76 * dit_f + 0.10 * dec_f).clamp(0.0, 0.98)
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

fn validate_job_paths(
    input: &Path,
    output: &Path,
    allow_overwrite: bool,
    params: &RestoreJobParams,
) -> Result<Option<PathBuf>, PipelineError> {
    if paths_refer_to_same_file(input, output) {
        return Err(PipelineError::Config(
            RestoreConfigError::OutputMatchesInput {
                path: output.to_path_buf(),
            },
        ));
    }
    let Some(ref dump_target) = params.noise_dump else {
        return Ok(None);
    };
    let dump_path = resolve_noise_file_path(dump_target, true);
    if paths_refer_to_same_file(dump_target, input) || paths_refer_to_same_file(&dump_path, input) {
        return Err(PipelineError::Config(
            RestoreConfigError::OutputMatchesInput {
                path: dump_target.clone(),
            },
        ));
    }
    if paths_refer_to_same_file(dump_target, output) || paths_refer_to_same_file(&dump_path, output)
    {
        return Err(PipelineError::Config(
            RestoreConfigError::InvalidOutputPath {
                path: dump_target.clone(),
                reason: "noise_dump path must not refer to the same file as output".into(),
            },
        ));
    }
    if !allow_overwrite && dump_path.symlink_metadata().is_ok() {
        return Err(PipelineError::Config(
            RestoreConfigError::OutputAlreadyExists { path: dump_path },
        ));
    }
    Ok(Some(dump_path))
}

/// Resolves a `--noise-dump` / `--noise-load` path: if it is an existing directory (or a
/// non-existent path lacking a `.safetensors` extension when dumping), resolves to
/// `<dir>/noise.safetensors`. Existing regular files are kept as-is so collision checks never
/// turn a file path into `<file>/noise.safetensors`.
pub fn resolve_noise_file_path(path: &Path, for_dump: bool) -> PathBuf {
    let has_safetensors_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"));
    if path.is_dir() || (!has_safetensors_ext && !path.is_file() && for_dump) {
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
