use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use parking_lot::Mutex;
use rand::Rng;
use rumlx_core::{ModelEntry, ProgressSnapshot, TraceRegistry};
use rumlx_mlx::MlxGpuExecutor;
use rumlx_server::{WorkerServerState, build_base_router, serve_worker};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::watch;
use tracing::{info, warn};

use crate::config::{
    ImageError, ImageRuntimeOptions, QwenImage21Config, TextEncoderPolicy, build_image_graph_spec,
};
use crate::pipeline::{GenerateImageParams, GeneratedImageResult, QwenImage21Pipeline};

/// Default generation parameters derived from frozen `effective_params` for the HTTP layer.
#[derive(Debug, Clone)]
pub struct ImageGenerationDefaults {
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub guidance: f32,
}

impl Default for ImageGenerationDefaults {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 1024,
            steps: 4,
            guidance: 1.0,
        }
    }
}

/// OpenAI-compatible `POST /v1/images/generations` JSON payload with `rumlx` extensions.
#[derive(Debug, Clone, Deserialize)]
pub struct ImageGenerationRequest {
    pub prompt: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub n: Option<usize>,
    #[serde(default)]
    pub size: Option<String>,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default, alias = "num_inference_steps")]
    pub steps: Option<usize>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default, alias = "guidance_scale")]
    pub guidance: Option<f32>,
    #[serde(default)]
    pub negative_prompt: Option<String>,
    #[serde(default, alias = "image")]
    pub image_b64: Option<String>,
    #[serde(default, alias = "strength")]
    pub image_strength: Option<f32>,
    #[serde(default)]
    pub response_format: Option<String>,
}

/// Pluggable image generation backend mounted behind [`build_image_router`].
#[async_trait]
pub trait ImageBackend: Send + Sync + 'static {
    fn defaults(&self) -> ImageGenerationDefaults;

    async fn generate(
        &self,
        params: GenerateImageParams,
        state: Arc<WorkerServerState>,
    ) -> Result<GeneratedImageResult, ImageError>;
}

/// Production backend executing [`QwenImage21Pipeline`] serialized on a dedicated [`MlxGpuExecutor`].
pub struct PipelineImageBackend {
    gpu: Arc<MlxGpuExecutor>,
    pipeline: Arc<Mutex<QwenImage21Pipeline>>,
    defaults: ImageGenerationDefaults,
    gen_mutex: Arc<tokio::sync::Mutex<()>>,
}

impl PipelineImageBackend {
    pub fn new(
        gpu: Arc<MlxGpuExecutor>,
        pipeline: QwenImage21Pipeline,
        defaults: ImageGenerationDefaults,
    ) -> Self {
        Self {
            gpu,
            pipeline: Arc::new(Mutex::new(pipeline)),
            defaults,
            gen_mutex: Arc::new(tokio::sync::Mutex::new(())),
        }
    }
}

#[async_trait]
impl ImageBackend for PipelineImageBackend {
    fn defaults(&self) -> ImageGenerationDefaults {
        self.defaults.clone()
    }

    async fn generate(
        &self,
        params: GenerateImageParams,
        state: Arc<WorkerServerState>,
    ) -> Result<GeneratedImageResult, ImageError> {
        let _guard = self.gen_mutex.lock().await;
        let gpu = Arc::clone(&self.gpu);
        let pipeline = Arc::clone(&self.pipeline);
        let cancel_flag = Arc::clone(&state.cancel_flag);
        let worker_state = Arc::clone(&state);

        tokio::task::spawn_blocking(move || {
            let job_result = gpu.run(move || {
                let mut pipe = pipeline.lock();
                match pipe.generate(&params, Some(&worker_state), Some(&cancel_flag)) {
                    Ok(out) => Ok(Ok(out)),
                    Err(e) => Ok(Err(e)),
                }
            });
            match job_result {
                Ok(inner) => inner,
                Err(mlx_err) => Err(ImageError::Mlx(mlx_err)),
            }
        })
        .await
        .map_err(|e| ImageError::Other(format!("generation task panicked: {e}")))?
    }
}

#[derive(Clone)]
struct ImageRouteState {
    server_state: Arc<WorkerServerState>,
    backend: Arc<dyn ImageBackend>,
}

/// Builds the complete `rumlx-image` Axum 0.8 worker router:
/// - `POST /v1/images/generations` (OpenAI-compatible txt2img + `image_b64`/`image_strength` img2img)
/// - Shared `rumlx_server::build_base_router` (`/health`, `/v1/models`, `/api/stats`, `/api/progress`,
///   `/api/cancel`, `/api/graph`, `/api/trace`, `/api/trace/stream`, `/api/trace/reset`)
pub fn build_image_router(
    server_state: Arc<WorkerServerState>,
    backend: Arc<dyn ImageBackend>,
) -> Router {
    let base = build_base_router(Arc::clone(&server_state));
    let route_state = ImageRouteState {
        server_state,
        backend,
    };

    let image_routes = Router::new()
        .route("/v1/images/generations", post(images_generations_handler))
        .with_state(route_state);

    base.merge(image_routes)
}

async fn images_generations_handler(
    State(state): State<ImageRouteState>,
    Json(req): Json<ImageGenerationRequest>,
) -> Response {
    let defaults = state.backend.defaults();

    // Resolve dimensions from explicit width/height or OpenAI `size` ("WxH").
    let (size_w, size_h) = match req.size.as_deref() {
        Some(raw) if !raw.trim().is_empty() => match parse_size_string(raw) {
            Ok(dims) => (Some(dims.0), Some(dims.1)),
            Err(msg) => return error_response(StatusCode::BAD_REQUEST, "invalid_request", &msg),
        },
        _ => (None, None),
    };

    let width = req.width.or(size_w).unwrap_or(defaults.width);
    let height = req.height.or(size_h).unwrap_or(defaults.height);
    if !(64..=4096).contains(&width) || !(64..=4096).contains(&height) {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "width and height must be within 64..=4096",
        );
    }

    let steps = req.steps.unwrap_or(defaults.steps);
    if steps == 0 || steps > 200 {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "steps must be within 1..=200",
        );
    }

    let guidance = req.guidance.unwrap_or(defaults.guidance);
    let count = req.n.unwrap_or(1).clamp(1, 4);

    let image_bytes = match req.image_b64.as_deref() {
        Some(raw) if !raw.trim().is_empty() => match decode_base64_image(raw) {
            Ok(bytes) => Some(bytes),
            Err(msg) => return error_response(StatusCode::BAD_REQUEST, "invalid_request", &msg),
        },
        _ => None,
    };

    let base_seed = req.seed.unwrap_or_else(|| rand::rng().random::<u64>());

    state.server_state.reset_cancel();
    state.server_state.update_stats(|s| {
        s.requests_active = s.requests_active.saturating_add(1);
    });

    let mut data_items = Vec::with_capacity(count);
    let mut last_result: Option<GeneratedImageResult> = None;

    for idx in 0..count {
        let params = GenerateImageParams {
            prompt: req.prompt.clone(),
            negative_prompt: req.negative_prompt.clone(),
            width,
            height,
            steps,
            seed: base_seed.wrapping_add(idx as u64),
            guidance,
            image_bytes: image_bytes.clone(),
            image_strength: req.image_strength,
        };

        match state
            .backend
            .generate(params, Arc::clone(&state.server_state))
            .await
        {
            Ok(out) => {
                let b64 = BASE64_STANDARD.encode(&out.png_bytes);
                data_items.push(json!({
                    "b64_json": b64,
                    "revised_prompt": req.prompt,
                }));
                state.server_state.update_stats(|s| {
                    s.total_images = s.total_images.saturating_add(1);
                    s.steps_per_sec = Some(out.steps_per_sec);
                    s.last_generation_secs = Some(out.elapsed_secs);
                    s.extra
                        .insert("prompt_cache_hit".to_string(), json!(out.prompt_cache_hit));
                });
                last_result = Some(out);
            }
            Err(ImageError::Cancelled { step, total_steps }) => {
                state.server_state.set_progress(ProgressSnapshot::idle());
                state.server_state.update_stats(|s| {
                    s.requests_active = s.requests_active.saturating_sub(1);
                });
                let status = StatusCode::from_u16(499).unwrap_or(StatusCode::CONFLICT);
                return error_response(
                    status,
                    "cancelled",
                    &format!("generation cancelled at step {step}/{total_steps}"),
                );
            }
            Err(ImageError::InvalidRequest(msg)) => {
                state.server_state.set_progress(ProgressSnapshot::idle());
                state.server_state.update_stats(|s| {
                    s.requests_active = s.requests_active.saturating_sub(1);
                });
                return error_response(StatusCode::BAD_REQUEST, "invalid_request", &msg);
            }
            Err(err) => {
                warn!(error = %err, "image generation failed");
                state.server_state.set_progress(ProgressSnapshot::idle());
                state.server_state.update_stats(|s| {
                    s.requests_active = s.requests_active.saturating_sub(1);
                });
                return error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "internal_error",
                    &err.to_string(),
                );
            }
        }
    }

    state.server_state.set_progress(ProgressSnapshot::idle());
    state.server_state.update_stats(|s| {
        s.requests_active = s.requests_active.saturating_sub(1);
        s.requests_completed = s.requests_completed.saturating_add(1);
    });

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let meta = last_result.as_ref().map(|r| {
        json!({
            "seed": r.seed,
            "width": r.width,
            "height": r.height,
            "steps": r.steps_executed,
            "elapsed_secs": r.elapsed_secs,
            "steps_per_sec": r.steps_per_sec,
            "prompt_cache_hit": r.prompt_cache_hit,
        })
    });

    (
        StatusCode::OK,
        Json(json!({
            "created": created,
            "data": data_items,
            "rumlx": meta,
        })),
    )
        .into_response()
}

fn parse_size_string(raw: &str) -> Result<(u32, u32), String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    let (w_str, h_str) = trimmed
        .split_once('x')
        .ok_or_else(|| format!("invalid size `{raw}`, expected `<width>x<height>`"))?;
    let w = w_str
        .trim()
        .parse::<u32>()
        .map_err(|_| format!("invalid width in size `{raw}`"))?;
    let h = h_str
        .trim()
        .parse::<u32>()
        .map_err(|_| format!("invalid height in size `{raw}`"))?;
    Ok((w, h))
}

fn decode_base64_image(raw: &str) -> Result<Vec<u8>, String> {
    let payload = if let Some((_, rest)) = raw.split_once("base64,") {
        rest.trim()
    } else {
        raw.trim()
    };
    BASE64_STANDARD
        .decode(payload)
        .map_err(|e| format!("invalid base64 image payload: {e}"))
}

fn error_response(status: StatusCode, code: &str, message: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message,
                "type": code,
                "code": code,
            }
        })),
    )
        .into_response()
}

/// Unified worker entry point invoked by `rumlx-cli` (`rumlx worker --kind image ...`).
///
/// Initializes the embedded MLX metallib runtime as its first operation, loads
/// `QwenImage21Pipeline` on a dedicated [`MlxGpuExecutor`], and serves HTTP until shutdown.
#[allow(clippy::too_many_arguments)]
pub async fn run_worker(
    entry: ModelEntry,
    effective_params: Value,
    host: String,
    port: u16,
    memory_cap_bytes: u64,
    metal_wired_cap_bytes: u64,
    _data_dir: PathBuf,
    shutdown_rx: watch::Receiver<bool>,
) -> anyhow::Result<()> {
    rumlx_mlx::init_embedded_mlx_runtime(Some(memory_cap_bytes), None)?;

    if metal_wired_cap_bytes > 0 {
        let _ = rumlx_mlx::set_wired_limit(metal_wired_cap_bytes);
    }

    let hw = rumlx_mlx::probe_hardware_profile()?;
    let model_cfg = QwenImage21Config::load_from_dir(&entry.path)?;
    let options = ImageRuntimeOptions::from_params(&effective_params, &hw, model_cfg.is_turbo())?;

    // Keep MLX buffer cache bounded when streaming or unloading the 15.8 GiB text encoder
    // so freed layer/model buffers return promptly to the unified memory pool.
    match options.text_encoder_policy {
        TextEncoderPolicy::SsdLayerStream => {
            let _ = rumlx_mlx::set_cache_limit(1024 * 1024 * 1024);
        }
        TextEncoderPolicy::UnloadAfterEncode => {
            let _ = rumlx_mlx::set_cache_limit(2 * 1024 * 1024 * 1024);
        }
        TextEncoderPolicy::Resident => {}
    }

    let graph_spec = build_image_graph_spec(&entry.id, model_cfg.transformer.num_layers);
    let trace = Arc::new(TraceRegistry::new(graph_spec));

    let defaults = ImageGenerationDefaults {
        width: options.default_width,
        height: options.default_height,
        steps: options.default_steps,
        guidance: options.default_guidance,
    };

    info!(
        model_id = %entry.id,
        host = %host,
        port,
        chip = %hw.chip_name,
        quantize = ?options.quantize,
        text_encoder_policy = options.text_encoder_policy.as_str(),
        "starting rumlx-image worker"
    );

    let gpu = Arc::new(MlxGpuExecutor::spawn());
    let model_path = entry.path.clone();
    let load_options = options.clone();
    let load_trace = Arc::clone(&trace);
    let gpu_for_load = Arc::clone(&gpu);

    let pipeline = tokio::task::spawn_blocking(move || {
        let res = gpu_for_load.run(move || {
            match QwenImage21Pipeline::load(&model_path, load_options, load_trace) {
                Ok(p) => Ok(Ok(p)),
                Err(e) => Ok(Err(e)),
            }
        });
        match res {
            Ok(inner) => inner,
            Err(mlx_err) => Err(ImageError::Mlx(mlx_err)),
        }
    })
    .await??;

    let server_state = Arc::new(WorkerServerState::new(entry, trace));
    let backend: Arc<dyn ImageBackend> =
        Arc::new(PipelineImageBackend::new(gpu, pipeline, defaults));
    let router = build_image_router(server_state, backend);

    serve_worker(&host, port, router, shutdown_rx).await?;
    Ok(())
}
