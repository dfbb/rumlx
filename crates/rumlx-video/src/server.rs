//! OpenAI-compatible HTTP server (`POST /v1/videos/generations`) and worker entrypoint
//! for `rumlx-video` (`:9005`).
//!
//! Enforces strict capability gating (**Review Focus #5**):
//! - When `entry.capabilities.ref2va == false`, any request containing `reference_image`,
//!   `reference_audio`, `reference_video`, or `references` MUST return HTTP `400 Bad Request`
//!   with `"Unsupported for current checkpoint"`.
//! - When `entry.capabilities.fl2va == false`, any request containing `first_frame`,
//!   `last_frame`, or `keyframes` likewise returns HTTP `400 Bad Request`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use base64::Engine as _;
use rumlx_core::{HardwareProfile, ModelEntry, ProgressSnapshot, TraceRegistry};
use rumlx_metal::{MetalContext, probe_metal_device};
use rumlx_server::{WorkerServerState, build_base_router, serve_worker};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard, watch};

use crate::config::{
    DitComputePrecision, DitModelConfig, DitResidencyPolicy, FASTH3_DEFAULT_VSA_SPARSITY,
    FASTH3_MAX_VSA_TILES, TextEncoderPolicy, VideoEffectiveParams, VideoExecutionPlan,
    VideoFactory, VideoVaePrecision, align_frame_count, align_spatial_dim, build_fasth3_graph_spec,
};
use crate::pipeline::{VideoGenerationParams, VideoGenerationResult, VideoPipeline};

/// OpenAI-style video generation request payload accepted by `POST /v1/videos/generations`.
#[derive(Debug, Clone, Deserialize)]
pub struct VideoGenerationRequest {
    pub prompt: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default, alias = "frames")]
    pub num_frames: Option<u32>,
    #[serde(default)]
    pub steps: Option<usize>,
    #[serde(default)]
    pub fps: Option<u32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub vsa_sparsity: Option<f64>,
    #[serde(default)]
    pub lora_path: Option<String>,
    #[serde(default)]
    pub lora_scale: Option<f32>,
    #[serde(default)]
    pub response_format: Option<String>,

    // Capability-gated Ref2VA fields (rejected with 400 when `capabilities.ref2va == false`)
    #[serde(default, alias = "ref_image")]
    pub reference_image: Option<Value>,
    #[serde(default, alias = "ref_audio")]
    pub reference_audio: Option<Value>,
    #[serde(default, alias = "ref_video")]
    pub reference_video: Option<Value>,
    #[serde(default)]
    pub references: Option<Vec<Value>>,

    // Capability-gated FL2VA fields (rejected with 400 when `capabilities.fl2va == false`)
    #[serde(default)]
    pub first_frame: Option<Value>,
    #[serde(default)]
    pub last_frame: Option<Value>,
    #[serde(default)]
    pub keyframes: Option<Vec<Value>>,
}

impl VideoGenerationRequest {
    /// Returns `true` if any Ref2VA reference input field is present and non-empty/non-null.
    pub fn has_ref2va_inputs(&self) -> bool {
        value_is_present(&self.reference_image)
            || value_is_present(&self.reference_audio)
            || value_is_present(&self.reference_video)
            || self.references.as_ref().is_some_and(|v| !v.is_empty())
    }

    /// Returns `true` if any FL2VA first/last-frame keyframe field is present and non-empty/non-null.
    pub fn has_fl2va_inputs(&self) -> bool {
        value_is_present(&self.first_frame)
            || value_is_present(&self.last_frame)
            || self.keyframes.as_ref().is_some_and(|v| !v.is_empty())
    }
}

fn value_is_present(val: &Option<Value>) -> bool {
    match val {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) => !s.trim().is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(_) => true,
    }
}

/// Shared router state for `rumlx-video`.
pub struct VideoRouterState {
    pub base: Arc<WorkerServerState>,
    pub defaults: VideoEffectiveParams,
    pub plan: VideoExecutionPlan,
    pub memory_cap_bytes: u64,
    pub metal_wired_cap_bytes: u64,
    pub pipeline: Option<Arc<VideoPipeline>>,
    /// Serializes GPU video generations to protect unified memory caps.
    /// Held via `OwnedMutexGuard` moved into `spawn_blocking` so client disconnects never release
    /// the lock before GPU inference finishes.
    pub generation_lock: Arc<AsyncMutex<()>>,
}

impl VideoRouterState {
    /// Creates router state backed by a loaded [`VideoPipeline`], using its startup-admitted budget
    /// as default memory & Metal wired caps.
    pub fn new(base: Arc<WorkerServerState>, pipeline: Arc<VideoPipeline>) -> Self {
        let defaults = pipeline.effective_params().clone();
        let plan = pipeline.plan();
        let budget = VideoFactory::estimate_request_budget_for_fps(
            plan,
            defaults.width,
            defaults.height,
            defaults.num_frames,
            defaults.steps,
            defaults.fps,
        );
        Self::new_with_caps(
            base,
            pipeline,
            budget.hard_ram_cap_bytes,
            budget.metal_wired_bytes,
        )
    }

    /// Creates router state backed by a loaded [`VideoPipeline`] and explicit worker memory/wired caps.
    pub fn new_with_caps(
        base: Arc<WorkerServerState>,
        pipeline: Arc<VideoPipeline>,
        memory_cap_bytes: u64,
        metal_wired_cap_bytes: u64,
    ) -> Self {
        let defaults = pipeline.effective_params().clone();
        let plan = pipeline.plan();
        let admitted = VideoFactory::estimate_request_budget_for_fps(
            plan,
            defaults.width,
            defaults.height,
            defaults.num_frames,
            defaults.steps,
            defaults.fps,
        );
        Self {
            base,
            defaults,
            plan,
            memory_cap_bytes: if memory_cap_bytes > 0 {
                memory_cap_bytes
            } else {
                admitted.hard_ram_cap_bytes
            },
            metal_wired_cap_bytes: if metal_wired_cap_bytes > 0 {
                metal_wired_cap_bytes
            } else {
                admitted.metal_wired_bytes
            },
            pipeline: Some(pipeline),
            generation_lock: Arc::new(AsyncMutex::new(())),
        }
    }

    /// Creates a lightweight router state without loading 129 GiB model weights (for HTTP
    /// capability-gating, request budget, concurrency, and observability unit tests).
    pub fn without_pipeline(base: Arc<WorkerServerState>, defaults: VideoEffectiveParams) -> Self {
        let plan = VideoExecutionPlan {
            text_encoder: TextEncoderPolicy::StreamedSingleLayer,
            dit_precision: DitComputePrecision::Metal4NaxInt8,
            dit_residency: DitResidencyPolicy::Resident,
            vae_precision: VideoVaePrecision::Bf16,
            vae_resident: true,
            default_width: defaults.width,
            default_height: defaults.height,
            default_num_frames: defaults.num_frames,
        };
        let admitted = VideoFactory::estimate_request_budget_for_fps(
            plan,
            defaults.width,
            defaults.height,
            defaults.num_frames,
            defaults.steps,
            defaults.fps,
        );
        Self {
            base,
            defaults,
            plan,
            memory_cap_bytes: admitted.hard_ram_cap_bytes,
            metal_wired_cap_bytes: admitted.metal_wired_bytes,
            pipeline: None,
            generation_lock: Arc::new(AsyncMutex::new(())),
        }
    }

    /// Overrides the execution plan and memory/wired caps (useful for unit tests covering specific tiers).
    pub fn with_budget_caps(
        mut self,
        plan: VideoExecutionPlan,
        memory_cap_bytes: u64,
        metal_wired_cap_bytes: u64,
    ) -> Self {
        self.plan = plan;
        self.memory_cap_bytes = memory_cap_bytes;
        self.metal_wired_cap_bytes = metal_wired_cap_bytes;
        self
    }
}

/// RAII guard moved INTO the `spawn_blocking` closure so that:
/// 1. Dropping/cancelling the HTTP handler future on client disconnect NEVER releases `generation_lock`
///    while the GPU inference thread is still executing (Astra-Sys #3).
/// 2. `requests_active` and progress state are always cleaned up on normal return, error, or panic.
struct ActiveGenerationGuard {
    _lock_guard: OwnedMutexGuard<()>,
    base: Arc<WorkerServerState>,
}

impl Drop for ActiveGenerationGuard {
    fn drop(&mut self) {
        self.base.update_stats(|s| {
            s.requests_active = s.requests_active.saturating_sub(1);
        });
        self.base.set_progress(ProgressSnapshot::idle());
    }
}

/// Builds the complete `rumlx-video` HTTP [`axum::Router`], merging `POST /v1/videos/generations`
/// with [`rumlx_server::build_base_router`] (`/health`, `/v1/models`, `/api/stats`, `/api/progress`,
/// `/api/cancel`, `/api/graph`, `/api/trace`, `/api/trace/stream`, `/api/trace/reset`).
pub fn build_video_router(state: Arc<VideoRouterState>) -> Router {
    let base_router = build_base_router(Arc::clone(&state.base));
    let video_routes = Router::new()
        .route("/v1/videos/generations", post(videos_generations_handler))
        .with_state(state);
    video_routes.merge(base_router)
}

fn error_response(status: StatusCode, code: &str, message: impl Into<String>) -> Response {
    let msg = message.into();
    (
        status,
        Json(json!({
            "error": {
                "message": msg,
                "type": "invalid_request_error",
                "code": code,
            }
        })),
    )
        .into_response()
}

async fn videos_generations_handler(
    State(state): State<Arc<VideoRouterState>>,
    Json(req): Json<VideoGenerationRequest>,
) -> Response {
    // 1. Strict Capability Gating (Review Focus #5 & Astra-Sys #9):
    // Until reference/keyframe conditioning is wired into `VideoPipeline`, reject ALL ref2va/fl2va
    // reference inputs unconditionally with HTTP 400 so inputs are never silently dropped.
    if req.has_ref2va_inputs() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "unsupported_for_current_checkpoint",
            "Unsupported for current checkpoint: ref2va reference conditioning is not implemented in this video pipeline",
        );
    }
    if req.has_fl2va_inputs() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "unsupported_for_current_checkpoint",
            "Unsupported for current checkpoint: fl2va first/last-frame conditioning is not implemented in this video pipeline",
        );
    }

    if req.prompt.trim().is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_prompt",
            "prompt must not be empty",
        );
    }

    // 2. Request-time RAM, Metal Wired, and VSA tile-limit budget validation (including explicit FPS)
    let req_width = req.width.unwrap_or(state.defaults.width);
    let req_height = req.height.unwrap_or(state.defaults.height);
    let req_frames = req.num_frames.unwrap_or(state.defaults.num_frames);
    let req_steps = req.steps.unwrap_or(state.defaults.steps);
    let req_fps_raw = req.fps.unwrap_or(state.defaults.fps);
    if req_width == 0 || req_height == 0 || req_frames == 0 || req_steps == 0 || req_fps_raw == 0 {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_dimensions",
            "width, height, num_frames, steps, and fps must all be positive",
        );
    }
    let req_fps = req_fps_raw.max(1);
    let req_budget = VideoFactory::estimate_request_budget_for_fps(
        state.plan,
        req_width,
        req_height,
        req_frames,
        req_steps,
        req_fps,
    );
    if req_budget.hard_ram_cap_bytes > state.memory_cap_bytes
        || req_budget.metal_wired_bytes > state.metal_wired_cap_bytes
    {
        return error_response(
            StatusCode::BAD_REQUEST,
            "memory_budget_exceeded",
            format!(
                "requested video ({}x{}, {} frames aligned to {}, {} fps, {} steps) requires {:.2} GiB RAM / {:.2} GiB Metal wired, exceeding worker caps {:.2} GiB RAM / {:.2} GiB Metal wired",
                align_spatial_dim(req_width),
                align_spatial_dim(req_height),
                req_frames,
                align_frame_count(req_frames.max(5)),
                req_fps,
                req_steps,
                req_budget.hard_ram_cap_bytes as f64 / (rumlx_core::GIB as f64),
                req_budget.metal_wired_bytes as f64 / (rumlx_core::GIB as f64),
                state.memory_cap_bytes as f64 / (rumlx_core::GIB as f64),
                state.metal_wired_cap_bytes as f64 / (rumlx_core::GIB as f64),
            ),
        );
    }
    let req_vsa_tiles =
        VideoFactory::estimate_vsa_tiles(req_width, req_height, req_frames, req_fps);
    if req_vsa_tiles > FASTH3_MAX_VSA_TILES as u64 {
        return error_response(
            StatusCode::BAD_REQUEST,
            "vsa_tile_limit_exceeded",
            format!(
                "requested video ({}x{}, {} frames @ {} fps) produces {} VSA tiles, exceeding kernel limit {}",
                align_spatial_dim(req_width),
                align_spatial_dim(req_height),
                req_frames,
                req_fps,
                req_vsa_tiles,
                FASTH3_MAX_VSA_TILES,
            ),
        );
    }

    // 3. Bounded non-blocking admission via `try_lock_owned()` (returns 429 when busy) and
    // ownership transfer into `spawn_blocking` so client disconnect never drops the lock early!
    let Ok(owned_guard) = Arc::clone(&state.generation_lock).try_lock_owned() else {
        return error_response(
            StatusCode::TOO_MANY_REQUESTS,
            "video_worker_busy",
            "another video generation request is already in progress",
        );
    };

    let Some(pipeline) = state.pipeline.clone() else {
        drop(owned_guard);
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine_not_loaded",
            "video pipeline is not initialized",
        );
    };

    state.base.reset_cancel();
    state.base.update_stats(|s| {
        s.requests_active = s.requests_active.saturating_add(1);
    });
    let active_guard = ActiveGenerationGuard {
        _lock_guard: owned_guard,
        base: Arc::clone(&state.base),
    };

    let seed = req.seed.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(42)
    });
    let gen_params = VideoGenerationParams {
        prompt: req.prompt.clone(),
        width: req_width,
        height: req_height,
        num_frames: req_frames,
        steps: req_steps,
        fps: req_fps,
        seed,
        vsa_sparsity: req
            .vsa_sparsity
            .unwrap_or(state.defaults.vsa_sparsity)
            .clamp(0.0, 0.99),
        lora_path: req
            .lora_path
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from),
        lora_scale: req.lora_scale.unwrap_or(state.defaults.lora_scale),
        output_path: None,
    };

    let base_for_task = Arc::clone(&state.base);
    let disk_only = matches!(req.response_format.as_deref(), Some("file_path"));
    let result = tokio::task::spawn_blocking(move || {
        // Keep `active_guard` (holding `OwnedMutexGuard<()>`) alive inside the blocking GPU thread
        // until `pipeline.generate` truly completes, even if the caller HTTP future is cancelled.
        let _guard = active_guard;
        if disk_only {
            pipeline.generate_to_disk(
                &gen_params,
                &base_for_task.trace,
                Some(&base_for_task),
                &base_for_task.cancel_flag,
            )
        } else {
            pipeline.generate(
                &gen_params,
                &base_for_task.trace,
                Some(&base_for_task),
                &base_for_task.cancel_flag,
            )
        }
    })
    .await;

    match result {
        Ok(Ok(res)) => {
            record_clip_stats(&state.base, &res);
            format_generation_response(&state.base.entry.id, req.response_format.as_deref(), res)
        }
        Ok(Err(err)) => {
            let msg = err.to_string();
            let status = if state.base.is_cancelled() || msg.contains("cancelled") {
                StatusCode::from_u16(499).unwrap_or(StatusCode::REQUEST_TIMEOUT)
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            error_response(status, "video_generation_failed", msg)
        }
        Err(join_err) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "worker_task_panicked",
            join_err.to_string(),
        ),
    }
}

fn record_clip_stats(base: &WorkerServerState, res: &VideoGenerationResult) {
    base.update_stats(|s| {
        s.requests_completed = s.requests_completed.saturating_add(1);
        s.total_clips = s.total_clips.saturating_add(1);
        s.sec_per_clip = Some(res.sec_per_clip);
        s.sec_per_dit_step = Some(res.sec_per_dit_step);
        s.effective_fps = Some(res.effective_fps);
    });
}

fn format_generation_response(
    model_id: &str,
    response_format: Option<&str>,
    res: VideoGenerationResult,
) -> Response {
    if matches!(response_format, Some("mp4" | "binary")) {
        let mut resp = (StatusCode::OK, res.mp4_bytes).into_response();
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("video/mp4"),
        );
        return resp;
    }

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let b64_mp4 = if matches!(response_format, Some("file_path")) {
        None
    } else {
        Some(base64::engine::general_purpose::STANDARD.encode(&res.mp4_bytes))
    };

    let mut item = json!({
        "file_path": res.mp4_path.to_string_lossy(),
        "mime_type": "video/mp4",
        "width": res.width,
        "height": res.height,
        "num_frames": res.num_frames,
        "fps": res.fps,
        "duration_seconds": res.duration_seconds,
        "has_audio": res.has_audio,
        "seed": res.seed,
        "prompt_cache_hit": res.prompt_cache_hit,
    });
    if let Some(b64) = b64_mp4
        && let Some(obj) = item.as_object_mut()
    {
        obj.insert("b64_mp4".to_string(), Value::String(b64));
    }

    (
        StatusCode::OK,
        Json(json!({
            "created": created,
            "model": model_id,
            "data": [item],
            "usage": {
                "dit_steps": res.dit_steps,
                "sec_per_clip": res.sec_per_clip,
                "sec_per_dit_step": res.sec_per_dit_step,
                "effective_fps": res.effective_fps,
            }
        })),
    )
        .into_response()
}

/// Worker process entrypoint consumed by Wave 4 `rumlx-cli` (`rumlx worker --kind video`).
///
/// Initializes [`MetalContext`], builds the static FastH3 `ModelGraphSpec` + `TraceRegistry`,
/// precomputes 4-step modulation tables & loads the video pipeline according to the resolved
/// hardware tier, and serves HTTP until `shutdown_rx` or SIGTERM/SIGINT triggers graceful exit.
#[allow(clippy::too_many_arguments)]
pub async fn run_worker(
    entry: ModelEntry,
    effective_params: Value,
    host: String,
    port: u16,
    memory_cap_bytes: u64,
    metal_wired_cap_bytes: u64,
    data_dir: PathBuf,
    shutdown_rx: watch::Receiver<bool>,
) -> anyhow::Result<()> {
    let device_info = probe_metal_device()?;
    let total_ram_bytes = rumlx_core::read_total_ram_bytes()
        .unwrap_or_else(|_| memory_cap_bytes.max(16 * rumlx_core::GIB));
    let chip_name = {
        let c = rumlx_core::read_chip_name();
        if c == "Unknown" || c.is_empty() {
            device_info.name.clone()
        } else {
            c
        }
    };
    let hw = HardwareProfile {
        chip_name,
        total_ram_bytes,
        metal_wired_limit_bytes: if device_info.recommended_max_working_set_size > 0 {
            device_info.recommended_max_working_set_size
        } else {
            metal_wired_cap_bytes
        },
        has_metal4_nax: device_info.has_metal4_nax,
    };

    tracing::info!(
        model_id = %entry.id,
        host = %host,
        port,
        chip = %hw.chip_name,
        has_metal4_nax = hw.has_metal4_nax,
        memory_cap_bytes,
        metal_wired_cap_bytes,
        vsa_default_sparsity = FASTH3_DEFAULT_VSA_SPARSITY,
        "starting rumlx-video worker"
    );

    let ctx = MetalContext::new()?;
    let actual_has_nax = ctx.has_metal4_nax() && ctx.has_nax_library();
    if hw.has_metal4_nax && !actual_has_nax {
        tracing::warn!(
            chip = %hw.chip_name,
            ctx_has_metal4_nax = ctx.has_metal4_nax(),
            ctx_has_nax_library = ctx.has_nax_library(),
            "Metal 4 NAX probe succeeded earlier, but live MetalContext lacks NAX library; re-evaluating plan and memory budget"
        );
    }
    let (_validated_plan, _validated_budget) = VideoFactory::resolve_plan_for_context(
        &effective_params,
        &hw,
        actual_has_nax,
        (memory_cap_bytes > 0).then_some(memory_cap_bytes),
        (metal_wired_cap_bytes > 0).then_some(metal_wired_cap_bytes),
    )?;

    let dit_cfg = DitModelConfig::load(&entry.path)?;
    let (graph_spec, nodes) = build_fasth3_graph_spec(&entry.id, &dit_cfg);
    let trace = Arc::new(TraceRegistry::new(graph_spec));
    let base_state = Arc::new(WorkerServerState::new(entry.clone(), trace));

    let pipeline = Arc::new(VideoPipeline::load_with_caps(
        ctx,
        entry,
        &effective_params,
        &hw,
        data_dir,
        nodes,
        (memory_cap_bytes > 0).then_some(memory_cap_bytes),
        (metal_wired_cap_bytes > 0).then_some(metal_wired_cap_bytes),
    )?);

    let router_state = Arc::new(VideoRouterState::new_with_caps(
        base_state,
        pipeline,
        memory_cap_bytes,
        metal_wired_cap_bytes,
    ));
    let router = build_video_router(router_state);
    serve_worker(&host, port, router, shutdown_rx).await?;
    Ok(())
}
