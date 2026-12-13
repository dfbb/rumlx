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
use tokio::sync::{Mutex as AsyncMutex, watch};

use crate::config::{
    DitModelConfig, FASTH3_DEFAULT_VSA_SPARSITY, VideoEffectiveParams, build_fasth3_graph_spec,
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
    pub pipeline: Option<Arc<VideoPipeline>>,
    /// Serializes GPU video generations to protect unified memory caps.
    pub generation_lock: AsyncMutex<()>,
}

impl VideoRouterState {
    /// Creates router state backed by a loaded [`VideoPipeline`].
    pub fn new(base: Arc<WorkerServerState>, pipeline: Arc<VideoPipeline>) -> Self {
        let defaults = pipeline.effective_params().clone();
        Self {
            base,
            defaults,
            pipeline: Some(pipeline),
            generation_lock: AsyncMutex::new(()),
        }
    }

    /// Creates a lightweight router state without loading 129 GiB model weights (for HTTP
    /// capability-gating & observability unit tests).
    pub fn without_pipeline(base: Arc<WorkerServerState>, defaults: VideoEffectiveParams) -> Self {
        Self {
            base,
            defaults,
            pipeline: None,
            generation_lock: AsyncMutex::new(()),
        }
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
    // 1. Strict Capability Gating (Review Focus #5)
    if req.has_ref2va_inputs() && !state.base.entry.capabilities.ref2va {
        return error_response(
            StatusCode::BAD_REQUEST,
            "unsupported_for_current_checkpoint",
            "Unsupported for current checkpoint: ref2va reference inputs require transformer_ref weights",
        );
    }
    if req.has_fl2va_inputs() && !state.base.entry.capabilities.fl2va {
        return error_response(
            StatusCode::BAD_REQUEST,
            "unsupported_for_current_checkpoint",
            "Unsupported for current checkpoint: fl2va first/last-frame conditioning is not supported by this checkpoint",
        );
    }

    if req.prompt.trim().is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_prompt",
            "prompt must not be empty",
        );
    }

    let Some(pipeline) = state.pipeline.clone() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine_not_loaded",
            "video pipeline is not initialized",
        );
    };

    let _guard = state.generation_lock.lock().await;
    state.base.reset_cancel();
    state.base.update_stats(|s| {
        s.requests_active = s.requests_active.saturating_add(1);
    });

    let seed = req.seed.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(42)
    });
    let gen_params = VideoGenerationParams {
        prompt: req.prompt.clone(),
        width: req.width.unwrap_or(state.defaults.width),
        height: req.height.unwrap_or(state.defaults.height),
        num_frames: req.num_frames.unwrap_or(state.defaults.num_frames),
        steps: req.steps.unwrap_or(state.defaults.steps).max(1),
        fps: req.fps.unwrap_or(state.defaults.fps).max(1),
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
    let result = tokio::task::spawn_blocking(move || {
        pipeline.generate(
            &gen_params,
            &base_for_task.trace,
            Some(&base_for_task),
            &base_for_task.cancel_flag,
        )
    })
    .await;

    state.base.update_stats(|s| {
        s.requests_active = s.requests_active.saturating_sub(1);
    });
    state.base.set_progress(ProgressSnapshot::idle());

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
    let dit_cfg = DitModelConfig::load(&entry.path)?;
    let (graph_spec, nodes) = build_fasth3_graph_spec(&entry.id, &dit_cfg);
    let trace = Arc::new(TraceRegistry::new(graph_spec));
    let base_state = Arc::new(WorkerServerState::new(entry.clone(), trace));

    let pipeline = Arc::new(VideoPipeline::load(
        ctx,
        entry,
        &effective_params,
        &hw,
        data_dir,
        nodes,
    )?);

    let router_state = Arc::new(VideoRouterState::new(base_state, pipeline));
    let router = build_video_router(router_state);
    serve_worker(&host, port, router, shutdown_rx).await?;
    Ok(())
}
