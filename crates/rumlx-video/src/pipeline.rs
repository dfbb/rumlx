//! End-to-end FastH3 T2AV pipeline:
//! Streamed Qwen3-VL-32B TextEnc (+ prompt LRU cache) -> 2 Refiner -> 50 DiT VSA ->
//! Video VAE (BF16 fast / FP16 low-RAM) + Audio VAE (32 kHz stereo) -> `AvMp4Writer` MP4.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use parking_lot::Mutex;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rumlx_core::{HardwareProfile, ModelEntry, ProgressSnapshot, TraceRegistry};
use rumlx_metal::{AvMp4Writer, MetalContext, MetalError};
use rumlx_server::WorkerServerState;
use serde_json::Value;
use uuid::Uuid;

use crate::audio_vae::FastH3AudioVae;
use crate::config::{
    DitModelConfig, DitResidencyPolicy, FASTH3_AUDIO_SHIFT, FASTH3_VAE_SPATIAL_RATIO,
    FASTH3_VIDEO_SHIFT, FastH3InferenceConfig, VideoEffectiveParams, VideoExecutionPlan,
    VideoFactory, VideoGraphNodes, align_frame_count, align_spatial_dim, audio_latent_frames,
    video_latent_frames,
};
use crate::dit::{FastH3Dit, FastH3Lora, PackedT2avLayout};
use crate::modulation::FastH3SigmaSchedule;
use crate::text_encoder::Qwen3VlTextEncoder;
use crate::video_vae::FastH3VideoVae;

/// Per-request video generation parameters.
#[derive(Debug, Clone)]
pub struct VideoGenerationParams {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub steps: usize,
    pub fps: u32,
    pub seed: u64,
    pub vsa_sparsity: f64,
    pub lora_path: Option<PathBuf>,
    pub lora_scale: f32,
    pub output_path: Option<PathBuf>,
}

/// Per-stage wall-clock timing telemetry for [`VideoPipeline::generate`].
#[derive(Debug, Clone, Copy, Default)]
pub struct VideoStageTimings {
    pub text_encoder_secs: f64,
    pub dit_load_secs: f64,
    pub token_refiner_secs: f64,
    pub dit_denoise_secs: f64,
    pub video_vae_secs: f64,
    pub audio_vae_secs: f64,
    pub mp4_mux_secs: f64,
}

/// Canonical cache key for the currently resident [`FastH3Dit`] instance.
///
/// Tracks `(steps, loaded_lora_path, loaded_lora_scale)` so:
/// - Switching from a LoRA request back to a non-LoRA (`None`) request ALWAYS reloads a clean DiT
///   (preventing LoRA weight pollution into subsequent normal requests, Astra-Sys #7).
/// - Repeating requests with identical `(steps, lora_path, lora_scale)` hot-reuse the loaded DiT
///   without unnecessary disk reloads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DitReloadKey {
    pub steps: usize,
    pub lora_path: Option<PathBuf>,
    pub lora_scale_bits: u32,
}

impl DitReloadKey {
    pub fn new(steps: usize, lora_path: Option<PathBuf>, lora_scale: f32) -> Self {
        let lora_scale_bits = if lora_path.is_some() {
            let normalized = if lora_scale == 0.0 { 0.0f32 } else { lora_scale };
            normalized.to_bits()
        } else {
            0u32
        };
        Self {
            steps,
            lora_path,
            lora_scale_bits,
        }
    }

    pub fn needs_reload(loaded: Option<&Self>, requested: &Self) -> bool {
        loaded != Some(requested)
    }
}

struct LoadedDitState {
    key: DitReloadKey,
    dit: FastH3Dit,
}

/// Output artifact & telemetry returned by [`VideoPipeline::generate`].
#[derive(Debug, Clone)]
pub struct VideoGenerationResult {
    pub mp4_path: PathBuf,
    pub mp4_bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: u32,
    pub duration_seconds: f64,
    pub has_audio: bool,
    pub seed: u64,
    pub dit_steps: usize,
    pub sec_per_clip: f64,
    pub sec_per_dit_step: f64,
    pub effective_fps: f64,
    pub prompt_cache_hit: bool,
    pub stage_timings: VideoStageTimings,
}

/// Stateful native Metal FastH3 T2AV pipeline.
pub struct VideoPipeline {
    ctx: MetalContext,
    entry: ModelEntry,
    dit_cfg: DitModelConfig,
    inf_cfg: FastH3InferenceConfig,
    plan: VideoExecutionPlan,
    effective: VideoEffectiveParams,
    data_dir: PathBuf,
    nodes: VideoGraphNodes,
    text_encoder: Qwen3VlTextEncoder,
    dit: Mutex<Option<LoadedDitState>>,
    video_vae: FastH3VideoVae,
    audio_vae: FastH3AudioVae,
    default_lora: Option<Arc<FastH3Lora>>,
}

impl VideoPipeline {
    /// Initializes the Metal runtime, precomputes 4-step modulation tables, and loads
    /// resident components according to the hardware-selected [`VideoExecutionPlan`].
    pub fn load(
        ctx: MetalContext,
        entry: ModelEntry,
        effective_params: &Value,
        hw: &HardwareProfile,
        data_dir: PathBuf,
        nodes: VideoGraphNodes,
    ) -> Result<Self, MetalError> {
        let model_dir = &entry.path;
        let dit_cfg = DitModelConfig::load(model_dir)
            .map_err(|e| MetalError::Streaming(format!("failed to load transformer config: {e}")))?;
        let inf_cfg = FastH3InferenceConfig::load(model_dir)
            .map_err(|e| MetalError::Streaming(format!("failed to load fastvideo config: {e}")))?;
        let (plan, budget) = VideoFactory::plan_and_budget(effective_params, hw)
            .map_err(|e| MetalError::InvalidShape(e.to_string()))?;
        let effective = VideoEffectiveParams::from_json(effective_params, hw);

        tracing::info!(
            model = %entry.name,
            precision = ?plan.dit_precision,
            residency = ?plan.dit_residency,
            vae_precision = ?plan.vae_precision,
            vae_resident = plan.vae_resident,
            text_encoder = ?plan.text_encoder,
            ram_cap_gib = format!("{:.2}", budget.hard_ram_cap_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
            "initializing FastH3 native Metal video pipeline"
        );

        let default_lora = if let Some(ref lp) = effective.lora_path {
            Some(Arc::new(FastH3Lora::load(Path::new(lp), effective.lora_scale)?))
        } else {
            None
        };

        let text_encoder = Qwen3VlTextEncoder::new(model_dir, effective.prompt_cache_size)?;
        let resident_audio = plan.dit_residency == DitResidencyPolicy::Resident;
        let audio_vae = FastH3AudioVae::new_with_residency(&ctx, model_dir, resident_audio)?;
        let video_vae =
            FastH3VideoVae::new(&ctx, model_dir, plan.vae_precision, plan.vae_resident)?;

        // For Resident / AdaptiveBlockStream / TwoBlockStream, prepare DiT at startup so warm
        // requests skip loading/modulation completely. For `Staged` (36–48 GB M5 NAX), load DiT
        // on demand and release before VAE so peak RSS stays bounded.
        let initial_dit = if plan.dit_residency != DitResidencyPolicy::Staged {
            let schedule = build_schedule(effective.steps, &inf_cfg);
            let key = DitReloadKey::new(
                schedule.steps,
                default_lora.as_ref().and_then(|l| l.path.clone()),
                default_lora.as_ref().map(|l| l.scale).unwrap_or(0.0),
            );
            let loaded = FastH3Dit::load(
                &ctx,
                model_dir,
                dit_cfg.clone(),
                schedule,
                plan.dit_precision,
                plan.dit_residency,
                default_lora.clone(),
            )?;
            Some(LoadedDitState { key, dit: loaded })
        } else {
            None
        };

        Ok(Self {
            ctx,
            entry,
            dit_cfg,
            inf_cfg,
            plan,
            effective,
            data_dir,
            nodes,
            text_encoder,
            dit: Mutex::new(initial_dit),
            video_vae,
            audio_vae,
            default_lora,
        })
    }

    pub fn plan(&self) -> VideoExecutionPlan {
        self.plan
    }

    pub fn effective_params(&self) -> &VideoEffectiveParams {
        &self.effective
    }

    pub fn entry(&self) -> &ModelEntry {
        &self.entry
    }

    /// Executes full T2AV generation:
    /// TextEnc (streamed + LRU cached) -> Refiner -> 50-layer VSA DiT -> Video VAE + Audio VAE -> AVAssetWriter MP4.
    pub fn generate(
        &self,
        params: &VideoGenerationParams,
        trace: &TraceRegistry,
        base_state: Option<&WorkerServerState>,
        cancel_flag: &AtomicBool,
    ) -> Result<VideoGenerationResult, MetalError> {
        let clip_start = Instant::now();
        let update_prog = |stage: &str, step: usize, total: usize, msg: Option<String>| {
            if let Some(st) = base_state {
                let mut snap = ProgressSnapshot::in_progress(stage, step, total, msg);
                snap.elapsed_secs = clip_start.elapsed().as_secs_f64();
                st.set_progress(snap);
            }
        };

        let width = align_spatial_dim(params.width);
        let height = align_spatial_dim(params.height);
        let target_frames = params.num_frames.max(5);
        let aligned_frames = align_frame_count(target_frames);
        let latent_t = video_latent_frames(aligned_frames);
        let latent_h = (height as usize) / FASTH3_VAE_SPATIAL_RATIO;
        let latent_w = (width as usize) / FASTH3_VAE_SPATIAL_RATIO;
        let audio_t = audio_latent_frames(aligned_frames);

        // 1. Streamed Qwen3-VL-32B TextEncoder (with LRU prompt embedding cache)
        let mut stage_timings = VideoStageTimings::default();
        let t_text = Instant::now();
        update_prog("text_encoder", 0, 50, Some("encoding prompt".to_string()));
        let (text_emb, prompt_cache_hit) = self.text_encoder.encode_prompt(
            &self.ctx,
            &params.prompt,
            trace,
            &self.nodes,
            cancel_flag,
            |done, total| {
                update_prog("text_encoder", done, total, None);
            },
        )?;
        stage_timings.text_encoder_secs = t_text.elapsed().as_secs_f64();

        if cancel_flag.load(Ordering::Acquire) {
            return Err(MetalError::Kernel("cancelled after text encoding".to_string()));
        }

        // 2. Acquire or stage FastH3 DiT (keyed on `(steps, effective_lora_path, effective_lora_scale)`)
        let want_schedule = build_schedule(params.steps, &self.inf_cfg);
        let (effective_lora_path, effective_lora_scale) = if let Some(ref lp) = params.lora_path {
            (Some(lp.clone()), params.lora_scale)
        } else if let Some(ref def_lora) = self.default_lora {
            (def_lora.path.clone(), def_lora.scale)
        } else {
            (None, 0.0f32)
        };
        let want_key = DitReloadKey::new(
            want_schedule.steps,
            effective_lora_path,
            effective_lora_scale,
        );

        let layout = PackedT2avLayout::build(
            text_emb.tokens,
            latent_t,
            latent_h,
            latent_w,
            audio_t,
        );

        // Initialize deterministic joint video + audio Gaussian noise from ONE shared RNG stream
        // so video and audio latents are independent draws (never cloned from identical seed!).
        let video_elems = self.dit_cfg.in_channels * latent_t * latent_h * latent_w;
        let audio_elems = self.dit_cfg.audio_in_channels * 2 * audio_t;
        let (mut video_latent, mut audio_latent) =
            sample_joint_initial_latents(params.seed, video_elems, audio_elems);

        let denoise_metrics = {
            let mut dit_guard = self.dit.lock();
            let need_reload =
                DitReloadKey::needs_reload(dit_guard.as_ref().map(|s| &s.key), &want_key);
            if need_reload {
                let t_load = Instant::now();
                let req_lora = if let Some(ref lp) = params.lora_path {
                    Some(Arc::new(FastH3Lora::load(lp, params.lora_scale)?))
                } else {
                    self.default_lora.clone()
                };
                // Drop previous DiT first so memory stays bounded.
                *dit_guard = None;
                update_prog("loading_dit", 0, 1, Some("loading FastH3 DiT".to_string()));
                let loaded = FastH3Dit::load(
                    &self.ctx,
                    &self.entry.path,
                    self.dit_cfg.clone(),
                    want_schedule,
                    self.plan.dit_precision,
                    self.plan.dit_residency,
                    req_lora,
                )?;
                *dit_guard = Some(LoadedDitState {
                    key: want_key,
                    dit: loaded,
                });
                stage_timings.dit_load_secs = t_load.elapsed().as_secs_f64();
            }
            let dit = &dit_guard.as_ref().expect("DiT loaded").dit;

            let t_refiner = Instant::now();
            update_prog("token_refiner", 0, 2, Some("refining text tokens".to_string()));
            let refined_text = dit.refine_text(&text_emb, trace, &self.nodes)?;
            update_prog("token_refiner", 2, 2, None);
            stage_timings.token_refiner_secs = t_refiner.elapsed().as_secs_f64();

            let metrics = dit.denoise_t2av(
                &refined_text,
                &layout,
                &mut video_latent,
                &mut audio_latent,
                params.vsa_sparsity,
                trace,
                &self.nodes,
                cancel_flag,
                |step, total| {
                    update_prog(
                        "denoise",
                        step,
                        total,
                        Some(format!("DiT step {step}/{total}")),
                    );
                },
            )?;
            stage_timings.dit_denoise_secs = metrics.total_dit_secs;

            // Staged tier (36–48 GiB NAX): release INT8 DiT BEFORE running Video VAE so peak stays bounded!
            if self.plan.dit_residency == DitResidencyPolicy::Staged {
                *dit_guard = None;
            }
            metrics
        };

        if cancel_flag.load(Ordering::Acquire) {
            return Err(MetalError::Kernel("cancelled after DiT denoising".to_string()));
        }

        // 3. Video VAE decode (36L ViT, tiled)
        let t_vvae = Instant::now();
        update_prog("video_vae", 0, 1, Some("decoding video frames".to_string()));
        let video_frames = self.video_vae.decode(
            &video_latent,
            latent_t,
            latent_h,
            latent_w,
            target_frames as usize,
            trace,
            &self.nodes,
            cancel_flag,
            |done, total| {
                update_prog("video_vae", done, total, None);
            },
        )?;
        stage_timings.video_vae_secs = t_vvae.elapsed().as_secs_f64();

        if cancel_flag.load(Ordering::Acquire) {
            return Err(MetalError::Kernel("cancelled after Video VAE".to_string()));
        }

        // 4. Audio VAE decode (32 kHz stereo)
        let t_avae = Instant::now();
        update_prog("audio_vae", 0, 1, Some("decoding stereo audio".to_string()));
        let audio_wave = self.audio_vae.decode(
            &audio_latent,
            audio_t,
            trace,
            &self.nodes,
            cancel_flag,
        )?;
        update_prog("audio_vae", 1, 1, None);
        stage_timings.audio_vae_secs = t_avae.elapsed().as_secs_f64();

        // 5. Synchronize audio length to video duration and mux H.264 + AAC MP4 via AvMp4Writer!
        let t_mux = Instant::now();
        update_prog("muxing", 0, 1, Some("writing H.264 + AAC MP4".to_string()));
        trace.inc_node(self.nodes.muxer);

        let mp4_path = match &params.output_path {
            Some(p) => {
                if let Some(parent) = p.parent() {
                    fs::create_dir_all(parent)?;
                }
                p.clone()
            }
            None => {
                let videos_dir = self.data_dir.join("videos");
                fs::create_dir_all(&videos_dir)?;
                videos_dir.join(format!("clip-{}.mp4", Uuid::new_v4()))
            }
        };

        let out_frames = video_frames.frames;
        let fps = params.fps.max(1);
        let duration_seconds = (out_frames as f64) / (fps as f64);
        let target_audio_frames =
            ((duration_seconds * (audio_wave.sample_rate as f64)).round() as usize).max(1);
        let target_audio_samples = target_audio_frames * (audio_wave.channels as usize);
        let mut synced_pcm = audio_wave.interleaved_pcm;
        if synced_pcm.len() > target_audio_samples {
            synced_pcm.truncate(target_audio_samples);
        } else if synced_pcm.len() < target_audio_samples {
            synced_pcm.resize(target_audio_samples, 0.0);
        }

        let mut writer = AvMp4Writer::new(
            &mp4_path,
            video_frames.width as u32,
            video_frames.height as u32,
            fps as f64,
            audio_wave.sample_rate,
            audio_wave.channels,
        )?;
        // Interleave video frames and audio chunks in presentation-timestamp order so
        // `AVAssetWriter` (`expectsMediaDataInRealTime = NO`) never hits cross-track
        // interleaving backpressure on clips longer than ~1 second.
        let frame_stride = video_frames.width * video_frames.height * 3;
        let audio_channels = audio_wave.channels as usize;
        let mut audio_cursor_frames = 0usize;
        for f in 0..out_frames {
            let slice = &video_frames.rgb24[f * frame_stride..(f + 1) * frame_stride];
            writer.push_video_frame_rgb24(f as u64, slice)?;

            let next_audio_frames = ((f + 1) * target_audio_frames) / out_frames.max(1);
            if next_audio_frames > audio_cursor_frames {
                let pcm_slice = &synced_pcm
                    [audio_cursor_frames * audio_channels..next_audio_frames * audio_channels];
                writer.push_audio_pcm_f32(pcm_slice)?;
                audio_cursor_frames = next_audio_frames;
            }
        }
        if audio_cursor_frames < target_audio_frames {
            writer.push_audio_pcm_f32(&synced_pcm[audio_cursor_frames * audio_channels..])?;
        }
        writer.finish()?;

        let mp4_bytes = fs::read(&mp4_path)?;
        stage_timings.mp4_mux_secs = t_mux.elapsed().as_secs_f64();
        let sec_per_clip = clip_start.elapsed().as_secs_f64();
        let effective_fps = if sec_per_clip > 0.0 {
            (out_frames as f64) / sec_per_clip
        } else {
            0.0
        };

        if let Some(st) = base_state {
            st.set_progress(ProgressSnapshot::idle());
        }

        Ok(VideoGenerationResult {
            mp4_path,
            mp4_bytes,
            width: video_frames.width as u32,
            height: video_frames.height as u32,
            num_frames: out_frames as u32,
            fps,
            duration_seconds,
            has_audio: true,
            seed: params.seed,
            dit_steps: denoise_metrics.steps_executed,
            sec_per_clip,
            sec_per_dit_step: denoise_metrics.sec_per_dit_step,
            effective_fps,
            prompt_cache_hit,
            stage_timings,
        })
    }
}

fn build_schedule(steps: usize, inf_cfg: &FastH3InferenceConfig) -> FastH3SigmaSchedule {
    if steps == inf_cfg.dmd_denoising_steps.len() && !inf_cfg.dmd_denoising_steps.is_empty() {
        FastH3SigmaSchedule::from_dmd_steps(
            &inf_cfg.dmd_denoising_steps,
            FASTH3_VIDEO_SHIFT,
            FASTH3_AUDIO_SHIFT,
        )
    } else if steps == 4 {
        FastH3SigmaSchedule::fasth3_4step()
    } else {
        FastH3SigmaSchedule::uniform(steps, FASTH3_VIDEO_SHIFT, FASTH3_AUDIO_SHIFT)
    }
}

/// Sequentially samples independent standard-normal `video_latent` and `audio_latent` tensors
/// from ONE shared `StdRng::seed_from_u64(seed)` stream (never resetting the seed to clone noise).
pub fn sample_joint_initial_latents(
    seed: u64,
    video_elems: usize,
    audio_elems: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let video = sample_standard_normal_with_rng(&mut rng, video_elems);
    let audio = sample_standard_normal_with_rng(&mut rng, audio_elems);
    (video, audio)
}

fn sample_standard_normal_with_rng(rng: &mut StdRng, count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    let two_pi = 2.0f64 * std::f64::consts::PI;
    while out.len() < count {
        let u1: f64 = rng.random::<f64>().clamp(1e-12, 1.0 - 1e-12);
        let u2: f64 = rng.random::<f64>();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = two_pi * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < count {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}
