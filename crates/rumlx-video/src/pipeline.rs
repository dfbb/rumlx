//! End-to-end FastH3 T2AV pipeline:
//! Qwen3-VL-32B TextEnc (Resident or 3-slot 8-thread streamed + memory & disk prompt cache) ->
//! 2 Refiner -> 50 DiT VSA (3 fused NAX kernels + online LoRA) ->
//! Audio VAE (full-GPU BigVGAN + 5ms fade-out) + Video VAE (fused GPU planar RGB F32 chunks) ->
//! Zero-copy `AvMp4Writer::push_video_frame_metal_rgb_f32` BT.709 H.264 + AAC `finish_to_path`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, UNIX_EPOCH};

use parking_lot::Mutex;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rumlx_core::{HardwareProfile, ModelEntry, ProgressSnapshot, TraceRegistry};
use rumlx_metal::{AvMp4Writer, MetalContext, MetalError};
use rumlx_server::WorkerServerState;
use serde_json::Value;
use uuid::Uuid;

use crate::audio_vae::{FastH3AudioVae, apply_tail_fade_out};
use crate::config::{
    DitModelConfig, DitResidencyPolicy, FASTH3_AUDIO_SHIFT, FASTH3_VAE_SPATIAL_RATIO,
    FASTH3_VIDEO_SHIFT, FastH3InferenceConfig, VideoEffectiveParams, VideoExecutionPlan,
    VideoFactory, VideoGraphNodes, align_frame_count, align_spatial_dim,
    audio_latent_frames_for_fps, video_latent_frames,
};
use crate::dit::{FastH3Dit, FastH3Lora, PackedT2avLayout};
use crate::modulation::FastH3SigmaSchedule;
use crate::text_encoder::Qwen3VlTextEncoder;
use crate::video_vae::FastH3VideoVae;

const AUDIO_TAIL_FADE_MS: f64 = 5.0;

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
/// Tracks `(steps, loaded_lora_path, loaded_lora_scale)`:
/// - [`DitReloadKey::needs_base_weight_reload`] only triggers a 20 GiB DiT base reload when the
///   step schedule changes (or no DiT is loaded yet).
/// - [`DitReloadKey::needs_lora_update`] detects any LoRA path/scale/clear change and hot-swaps
///   online NAX LoRA tensors in milliseconds via [`FastH3Dit::set_lora`] (`P0-9`), guaranteeing
///   zero LoRA pollution into subsequent normal requests without reloading base weights!
/// - [`DitReloadKey::needs_reload`] remains `loaded != Some(requested)` for full backwards
///   compatibility with state-change checks.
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

    /// Returns `true` if either the DiT base schedule OR the active LoRA configuration changed.
    pub fn needs_reload(loaded: Option<&Self>, requested: &Self) -> bool {
        loaded != Some(requested)
    }

    /// Returns `true` ONLY when base 20 GiB DiT weights / step modulation tables must be reloaded
    /// (i.e. not yet loaded or `steps` changed). Changing `lora_scale` or `lora_path` does NOT
    /// trigger a base weight reload when online NAX LoRA is active (`P0-9`)!
    pub fn needs_base_weight_reload(loaded: Option<&Self>, requested: &Self) -> bool {
        match loaded {
            None => true,
            Some(prev) => prev.steps != requested.steps,
        }
    }

    /// Returns `true` when online LoRA GPU state needs to be updated (attached, rescaled, switched,
    /// or cleared back to `None`).
    pub fn needs_lora_update(loaded: Option<&Self>, requested: &Self) -> bool {
        match loaded {
            None => true,
            Some(prev) => {
                prev.lora_path != requested.lora_path
                    || prev.lora_scale_bits != requested.lora_scale_bits
            }
        }
    }
}

/// File metadata fingerprint used to detect on-disk LoRA updates (including overwrites and
/// atomic renames) before reusing any cached [`FastH3Lora`] instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoraFileStamp {
    pub len: u64,
    pub mtime_nanos: u128,
    pub ctime_secs: i64,
    pub ctime_nsec: i64,
    pub ino: u64,
}

fn file_stamp(path: &Path) -> Option<LoraFileStamp> {
    let meta = fs::metadata(path).ok()?;
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    #[cfg(unix)]
    let (ctime_secs, ctime_nsec, ino) = {
        use std::os::unix::fs::MetadataExt;
        (meta.ctime(), meta.ctime_nsec(), meta.ino())
    };
    #[cfg(not(unix))]
    let (ctime_secs, ctime_nsec, ino) = (0i64, 0i64, 0u64);
    Some(LoraFileStamp {
        len: meta.len(),
        mtime_nanos,
        ctime_secs,
        ctime_nsec,
        ino,
    })
}

#[derive(Clone)]
struct CachedDefaultLora {
    path: PathBuf,
    stamp: Option<LoraFileStamp>,
    lora: Arc<FastH3Lora>,
}

/// Resolution result returned by [`DefaultLoraCache::resolve_for_request`].
pub struct ResolvedRequestLora {
    pub effective_path: Option<PathBuf>,
    pub effective_scale: f32,
    pub lora: Option<Arc<FastH3Lora>>,
    pub loaded_stamp: Option<LoraFileStamp>,
    pub reloaded_from_disk: bool,
}

/// Tracks the startup default LoRA cache and resolves effective LoRA weights against live disk
/// metadata on BOTH base-DiT reloads (`steps` changed / `Staged`) and zero-reload hot-swaps.
pub struct DefaultLoraCache {
    default_spec: Option<(PathBuf, f32)>,
    cached: Mutex<Option<CachedDefaultLora>>,
}

impl DefaultLoraCache {
    /// Loads the optional startup default LoRA from disk and records its exact file stamp.
    pub fn load_default(path: Option<&Path>, scale: f32) -> Result<Self, MetalError> {
        if let Some(lp) = path {
            let stamp = file_stamp(lp);
            let lora = Arc::new(FastH3Lora::load(lp, scale)?);
            let path_buf = lp.to_path_buf();
            Ok(Self {
                default_spec: Some((path_buf.clone(), scale)),
                cached: Mutex::new(Some(CachedDefaultLora {
                    path: path_buf,
                    stamp,
                    lora,
                })),
            })
        } else {
            Ok(Self {
                default_spec: None,
                cached: Mutex::new(None),
            })
        }
    }

    /// Returns the startup default LoRA (if any) together with the exact file stamp it was loaded from.
    pub fn initial_lora(&self) -> (Option<Arc<FastH3Lora>>, Option<LoraFileStamp>) {
        let guard = self.cached.lock();
        match guard.as_ref() {
            Some(c) => (Some(Arc::clone(&c.lora)), c.stamp),
            None => (None, None),
        }
    }

    /// Computes the effective `(path, scale)` for a request, falling back to startup default LoRA
    /// when `req_lora_path` is `None`.
    pub fn effective_spec(
        &self,
        req_lora_path: Option<&Path>,
        req_lora_scale: f32,
    ) -> (Option<PathBuf>, f32) {
        if let Some(lp) = req_lora_path {
            (Some(lp.to_path_buf()), req_lora_scale)
        } else if let Some((ref def_path, def_scale)) = self.default_spec {
            (Some(def_path.clone()), def_scale)
        } else {
            (None, 0.0f32)
        }
    }

    /// Resolves the LoRA to apply for a request, reusing an in-memory LoRA ONLY when its path and
    /// recorded [`LoraFileStamp`] strictly match the current file on disk. Whenever the file on
    /// disk has changed (or has no valid cached copy), reloads fresh weights from disk, updates
    /// the cached default LoRA if applicable, and returns the exact stamp of the loaded version.
    pub fn resolve_for_request(
        &self,
        req_lora_path: Option<&Path>,
        req_lora_scale: f32,
        active_key: Option<&DitReloadKey>,
        active_stamp: Option<LoraFileStamp>,
        active_lora: Option<&Arc<FastH3Lora>>,
    ) -> Result<ResolvedRequestLora, MetalError> {
        let (effective_path, effective_scale) =
            self.effective_spec(req_lora_path, req_lora_scale);
        let Some(lp) = effective_path.as_deref() else {
            return Ok(ResolvedRequestLora {
                effective_path: None,
                effective_scale: 0.0,
                lora: None,
                loaded_stamp: None,
                reloaded_from_disk: false,
            });
        };

        let disk_stamp = file_stamp(lp);

        // 1. Reuse currently attached DiT LoRA iff path & on-disk metadata match strictly.
        if active_key.and_then(|k| k.lora_path.as_deref()) == Some(lp)
            && disk_stamp.is_some()
            && active_stamp == disk_stamp
            && let Some(existing) = active_lora
        {
            let reused = if existing.scale.to_bits() == effective_scale.to_bits() {
                Arc::clone(existing)
            } else {
                Arc::new(existing.with_scale(effective_scale))
            };
            return Ok(ResolvedRequestLora {
                effective_path,
                effective_scale,
                lora: Some(reused),
                loaded_stamp: active_stamp,
                reloaded_from_disk: false,
            });
        }

        // 2. Reuse cached default LoRA iff path & on-disk metadata match strictly.
        {
            let guard = self.cached.lock();
            if let Some(entry) = guard.as_ref()
                && entry.path.as_path() == lp
                && disk_stamp.is_some()
                && entry.stamp == disk_stamp
            {
                let reused = if entry.lora.scale.to_bits() == effective_scale.to_bits() {
                    Arc::clone(&entry.lora)
                } else {
                    Arc::new(entry.lora.with_scale(effective_scale))
                };
                return Ok(ResolvedRequestLora {
                    effective_path,
                    effective_scale,
                    lora: Some(reused),
                    loaded_stamp: entry.stamp,
                    reloaded_from_disk: false,
                });
            }
        }

        // 3. Disk version changed or uncached: reload fresh from disk and record actual stamp.
        let load_stamp = file_stamp(lp);
        let fresh = Arc::new(FastH3Lora::load(lp, effective_scale)?);
        if let Some((ref def_path, def_scale)) = self.default_spec
            && def_path.as_path() == lp
        {
            let cached_lora = if fresh.scale.to_bits() == def_scale.to_bits() {
                Arc::clone(&fresh)
            } else {
                Arc::new(fresh.with_scale(def_scale))
            };
            *self.cached.lock() = Some(CachedDefaultLora {
                path: def_path.clone(),
                stamp: load_stamp,
                lora: cached_lora,
            });
        }

        Ok(ResolvedRequestLora {
            effective_path,
            effective_scale,
            lora: Some(fresh),
            loaded_stamp: load_stamp,
            reloaded_from_disk: true,
        })
    }
}

struct LoadedDitState {
    key: DitReloadKey,
    lora_file_stamp: Option<LoraFileStamp>,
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
    default_lora: DefaultLoraCache,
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
        Self::load_with_caps(ctx, entry, effective_params, hw, data_dir, nodes, None, None)
    }

    /// Initializes the video pipeline while validating the live [`MetalContext`]'s real NAX
    /// capability against optional worker `(memory_cap_bytes, metal_wired_cap_bytes)` limits so
    /// a runtime NAX fallback never silently loads an over-budget 39.5 GiB FP16 DiT.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_caps(
        ctx: MetalContext,
        entry: ModelEntry,
        effective_params: &Value,
        hw: &HardwareProfile,
        data_dir: PathBuf,
        nodes: VideoGraphNodes,
        memory_cap_bytes: Option<u64>,
        metal_wired_cap_bytes: Option<u64>,
    ) -> Result<Self, MetalError> {
        let model_dir = &entry.path;
        let dit_cfg = DitModelConfig::load(model_dir)
            .map_err(|e| MetalError::Streaming(format!("failed to load transformer config: {e}")))?;
        let inf_cfg = FastH3InferenceConfig::load(model_dir)
            .map_err(|e| MetalError::Streaming(format!("failed to load fastvideo config: {e}")))?;
        let actual_has_nax = ctx.has_metal4_nax() && ctx.has_nax_library();
        let (plan, budget) = VideoFactory::resolve_plan_for_context(
            effective_params,
            hw,
            actual_has_nax,
            memory_cap_bytes,
            metal_wired_cap_bytes,
        )
        .map_err(|e| MetalError::InvalidShape(e.to_string()))?;
        let effective_hw = HardwareProfile {
            has_metal4_nax: hw.has_metal4_nax && actual_has_nax,
            ..hw.clone()
        };
        let effective = VideoEffectiveParams::from_json(effective_params, &effective_hw);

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

        let default_lora = DefaultLoraCache::load_default(
            effective.lora_path.as_deref().map(Path::new),
            effective.lora_scale,
        )?;

        // True `TextEncoderPolicy::Resident` + persistent disk prompt cache (`P1-4`)!
        let prompt_cache_dir = data_dir.join("video_prompt_cache");
        let text_encoder = Qwen3VlTextEncoder::with_options(
            &ctx,
            model_dir,
            effective.prompt_cache_size,
            plan.text_encoder,
            Some(prompt_cache_dir),
        )?;
        let resident_audio = plan.dit_residency == DitResidencyPolicy::Resident;
        let audio_vae = FastH3AudioVae::new_with_residency(&ctx, model_dir, resident_audio)?;
        let video_vae =
            FastH3VideoVae::new(&ctx, model_dir, plan.vae_precision, plan.vae_resident)?;

        // For Resident / AdaptiveBlockStream / TwoBlockStream, prepare DiT at startup so warm
        // requests skip loading/modulation completely. For `Staged` (36–48 GB M5 NAX), load DiT
        // on demand and release before VAE so peak RSS stays bounded.
        let initial_dit = if plan.dit_residency != DitResidencyPolicy::Staged {
            let schedule = build_schedule(effective.steps, &inf_cfg);
            let (init_lora, init_stamp) = default_lora.initial_lora();
            let lora_path = init_lora.as_ref().and_then(|l| l.path.clone());
            let key = DitReloadKey::new(
                schedule.steps,
                lora_path,
                init_lora.as_ref().map(|l| l.scale).unwrap_or(0.0),
            );
            let loaded = FastH3Dit::load(
                &ctx,
                model_dir,
                dit_cfg.clone(),
                schedule,
                plan.dit_precision,
                plan.dit_residency,
                init_lora,
            )?;
            Some(LoadedDitState {
                key,
                lora_file_stamp: init_stamp,
                dit: loaded,
            })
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

    /// Executes full T2AV generation, streaming zero-copy GPU planar RGB F32 -> NV12 directly to
    /// disk via `AvMp4Writer::finish_to_path`, and reading back `mp4_bytes` for callers that need
    /// inline bytes (e.g. `b64_mp4` / binary HTTP responses).
    pub fn generate(
        &self,
        params: &VideoGenerationParams,
        trace: &TraceRegistry,
        base_state: Option<&WorkerServerState>,
        cancel_flag: &AtomicBool,
    ) -> Result<VideoGenerationResult, MetalError> {
        self.generate_inner(params, trace, base_state, cancel_flag, true)
    }

    /// Executes full T2AV generation directly to disk (`AvMp4Writer::finish_to_path`) WITHOUT
    /// reading the finished MP4 back into RAM (`mp4_bytes` is empty, `P0-10`).
    pub fn generate_to_disk(
        &self,
        params: &VideoGenerationParams,
        trace: &TraceRegistry,
        base_state: Option<&WorkerServerState>,
        cancel_flag: &AtomicBool,
    ) -> Result<VideoGenerationResult, MetalError> {
        self.generate_inner(params, trace, base_state, cancel_flag, false)
    }

    fn generate_inner(
        &self,
        params: &VideoGenerationParams,
        trace: &TraceRegistry,
        base_state: Option<&WorkerServerState>,
        cancel_flag: &AtomicBool,
        read_back_mp4_bytes: bool,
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
        let fps = params.fps.max(1);
        let target_frames = params.num_frames.max(5);
        let aligned_frames = align_frame_count(target_frames);
        let latent_t = video_latent_frames(aligned_frames);
        let latent_h = (height as usize) / FASTH3_VAE_SPATIAL_RATIO;
        let latent_w = (width as usize) / FASTH3_VAE_SPATIAL_RATIO;
        // Exact target-duration audio latent frames for arbitrary FPS (`P2-2`: no 24fps hardcode,
        // avoids ~14% wasted audio decode from aligned_frames padding!).
        let audio_t = audio_latent_frames_for_fps(target_frames, fps);

        // 1. Qwen3-VL-32B TextEncoder (Resident or 3-slot 8-thread streamed + memory & disk cache)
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

        // 2. Acquire/stage FastH3 DiT with zero-reload online LoRA hot-swapping (`P0-9`)
        let want_schedule = build_schedule(params.steps, &self.inf_cfg);
        let (effective_lora_path, effective_lora_scale) = self
            .default_lora
            .effective_spec(params.lora_path.as_deref(), params.lora_scale);
        let want_stamp = effective_lora_path.as_deref().and_then(file_stamp);
        let want_key = DitReloadKey::new(
            want_schedule.steps,
            effective_lora_path.clone(),
            effective_lora_scale,
        );

        let layout = PackedT2avLayout::build(
            text_emb.tokens,
            latent_t,
            latent_h,
            latent_w,
            audio_t,
        );

        let video_elems = self.dit_cfg.in_channels * latent_t * latent_h * latent_w;
        let audio_elems = self.dit_cfg.audio_in_channels * 2 * audio_t;
        let (mut video_latent, mut audio_latent) =
            sample_joint_initial_latents(params.seed, video_elems, audio_elems);

        let denoise_metrics = {
            let mut dit_guard = self.dit.lock();
            let need_base_reload = DitReloadKey::needs_base_weight_reload(
                dit_guard.as_ref().map(|s| &s.key),
                &want_key,
            );
            if need_base_reload {
                let t_load = Instant::now();
                let resolved = self.default_lora.resolve_for_request(
                    params.lora_path.as_deref(),
                    params.lora_scale,
                    dit_guard.as_ref().map(|s| &s.key),
                    dit_guard.as_ref().and_then(|s| s.lora_file_stamp),
                    dit_guard.as_ref().and_then(|s| s.dit.active_lora()),
                )?;
                let loaded_key = DitReloadKey::new(
                    want_schedule.steps,
                    resolved.effective_path,
                    resolved.effective_scale,
                );
                *dit_guard = None;
                update_prog("loading_dit", 0, 1, Some("loading FastH3 DiT".to_string()));
                let loaded = FastH3Dit::load(
                    &self.ctx,
                    &self.entry.path,
                    self.dit_cfg.clone(),
                    want_schedule,
                    self.plan.dit_precision,
                    self.plan.dit_residency,
                    resolved.lora,
                )?;
                *dit_guard = Some(LoadedDitState {
                    key: loaded_key,
                    lora_file_stamp: resolved.loaded_stamp,
                    dit: loaded,
                });
                stage_timings.dit_load_secs = t_load.elapsed().as_secs_f64();
            } else {
                let state = dit_guard.as_mut().expect("DiT loaded");
                let lora_changed = DitReloadKey::needs_lora_update(Some(&state.key), &want_key)
                    || (effective_lora_path.is_some()
                        && (want_stamp.is_none() || state.lora_file_stamp != want_stamp));
                if lora_changed {
                    let t_lora = Instant::now();
                    let resolved = self.default_lora.resolve_for_request(
                        params.lora_path.as_deref(),
                        params.lora_scale,
                        Some(&state.key),
                        state.lora_file_stamp,
                        state.dit.active_lora(),
                    )?;
                    let loaded_key = DitReloadKey::new(
                        want_schedule.steps,
                        resolved.effective_path,
                        resolved.effective_scale,
                    );
                    state.dit.set_lora(resolved.lora)?;
                    state.key = loaded_key;
                    state.lora_file_stamp = resolved.loaded_stamp;
                    stage_timings.dit_load_secs = t_lora.elapsed().as_secs_f64();
                }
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

        // 3. Full-GPU Audio VAE decode FIRST (<0.3s, ~1.5 MB PCM) so audio can interleave seamlessly
        //    with zero-copy GPU VideoVAE chunks as they stream straight into `AvMp4Writer`!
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

        if cancel_flag.load(Ordering::Acquire) {
            return Err(MetalError::Kernel("cancelled after Audio VAE".to_string()));
        }

        // Synchronize audio length to exact target video duration + apply 5ms fade-out (`P2-2`).
        let chunks = (latent_t - 2) / 5;
        let max_decoded_frames = chunks * 17 + 5;
        let expected_out_frames = (target_frames as usize).min(max_decoded_frames).max(1);
        let duration_seconds = (expected_out_frames as f64) / (fps as f64);
        let target_audio_frames =
            ((duration_seconds * (audio_wave.sample_rate as f64)).round() as usize).max(1);
        let audio_channels = audio_wave.channels as usize;
        let target_audio_samples = target_audio_frames * audio_channels;
        let mut synced_pcm = audio_wave.interleaved_pcm;
        if synced_pcm.len() > target_audio_samples {
            synced_pcm.truncate(target_audio_samples);
        } else if synced_pcm.len() < target_audio_samples {
            synced_pcm.resize(target_audio_samples, 0.0);
        }
        apply_tail_fade_out(
            &mut synced_pcm,
            audio_wave.sample_rate,
            audio_channels,
            AUDIO_TAIL_FADE_MS,
        );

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

        // 4. Open BT.709 VBR H.264 + AAC `AvMp4Writer` & stream zero-copy GPU VideoVAE chunks! (`P0-10`)
        trace.inc_node(self.nodes.muxer);
        let mut writer = AvMp4Writer::new(
            &mp4_path,
            width,
            height,
            fps as f64,
            audio_wave.sample_rate,
            audio_wave.channels,
        )?;
        let mut audio_cursor_frames = 0usize;
        let mut mux_secs_acc = 0.0f64;

        let t_vvae = Instant::now();
        update_prog("video_vae", 0, 1, Some("decoding & encoding video frames".to_string()));
        let (out_frames, pixel_h, pixel_w) = self.video_vae.decode_planar_gpu_chunks(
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
            |planar_rgb_f32, chunk_start_frame, chunk_frames, _h, _w| {
                let t_push = Instant::now();
                for local_f in 0..chunk_frames {
                    let global_f = chunk_start_frame + local_f;
                    // Zero-copy GPU planar RGB F32 -> NV12 IOSurface via CVMetalTextureCache (`P0-10`)!
                    writer.push_video_frame_metal_rgb_f32(
                        &self.ctx,
                        planar_rgb_f32,
                        chunk_frames,
                        local_f,
                        true,
                        global_f as u64,
                    )?;
                    // Interleave audio in PTS order to avoid AVAssetWriter cross-track backpressure.
                    let next_audio_frames =
                        ((global_f + 1) * target_audio_frames) / expected_out_frames.max(1);
                    if next_audio_frames > audio_cursor_frames {
                        let pcm_slice = &synced_pcm[audio_cursor_frames * audio_channels
                            ..next_audio_frames * audio_channels];
                        writer.push_audio_pcm_f32(pcm_slice)?;
                        audio_cursor_frames = next_audio_frames;
                    }
                }
                mux_secs_acc += t_push.elapsed().as_secs_f64();
                Ok(())
            },
        )?;
        let total_vvae_and_push = t_vvae.elapsed().as_secs_f64();
        stage_timings.video_vae_secs = (total_vvae_and_push - mux_secs_acc).max(0.0);

        // 5. Flush trailing audio & stream-finalize MP4 directly to disk (`finish_to_path`, P0-10)!
        let t_fin = Instant::now();
        update_prog("muxing", 0, 1, Some("finalizing BT.709 H.264 + AAC MP4".to_string()));
        if audio_cursor_frames < target_audio_frames {
            writer.push_audio_pcm_f32(&synced_pcm[audio_cursor_frames * audio_channels..])?;
        }
        let final_mp4_path = writer.finish_to_path()?;
        let mp4_bytes = if read_back_mp4_bytes {
            fs::read(&final_mp4_path)?
        } else {
            Vec::new()
        };
        stage_timings.mp4_mux_secs = mux_secs_acc + t_fin.elapsed().as_secs_f64();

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
            mp4_path: final_mp4_path,
            mp4_bytes,
            width: pixel_w as u32,
            height: pixel_h as u32,
            num_frames: out_frames as u32,
            fps,
            duration_seconds: (out_frames as f64) / (fps as f64),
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
