use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use axum::extract::{FromRequestParts, State};
use axum::http::StatusCode;
use axum::http::request::Parts;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use parking_lot::Mutex;
use rand::Rng;
use rumlx_core::{MIB, ModelEntry, ProgressSnapshot, TraceRegistry};
use rumlx_mlx::MlxGpuExecutor;
use rumlx_server::{WorkerServerState, build_base_router, serve_worker};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, watch};
use tracing::{info, warn};

use crate::config::{
    ImageBudgetPlan, ImageError, ImageFactory, ImageRuntimeOptions, QwenImage21Config,
    TextEncoderPolicy, build_image_graph_spec, estimate_image_workspace_bytes,
    normalize_image_dimension,
};
use crate::pipeline::{GenerateImageParams, GeneratedImageResult, QwenImage21Pipeline};

/// Startup-admitted request limits enforced on every `POST /v1/images/generations` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageAdmissionLimits {
    /// Text encoder residency policy selected at startup (controls workspace scaling formula).
    pub text_encoder_policy: TextEncoderPolicy,
    /// Maximum spatial pixels (`width * height`) admitted from frozen `effective_params`.
    pub admitted_max_pixels: u64,
    /// Maximum runtime workspace bytes admitted at worker startup.
    pub admitted_workspace_bytes: u64,
    /// Maximum concurrent in-flight generation requests (`try_acquire_owned`; excess -> 429).
    pub max_in_flight: usize,
}

impl ImageAdmissionLimits {
    /// Derives request-time limits directly from the startup [`ImageBudgetPlan`] and wired cap.
    pub fn from_budget_plan(
        plan: &ImageBudgetPlan,
        metal_wired_cap_bytes: u64,
        max_in_flight: usize,
    ) -> Self {
        let admitted_workspace_bytes = if metal_wired_cap_bytes > 0 {
            let cap_workspace =
                metal_wired_cap_bytes.saturating_sub(plan.budget.resident_weights_bytes);
            plan.admitted_workspace_bytes.min(cap_workspace)
        } else {
            plan.admitted_workspace_bytes
        };
        Self {
            text_encoder_policy: plan.text_encoder_policy,
            admitted_max_pixels: plan.admitted_max_pixels,
            admitted_workspace_bytes,
            max_in_flight: max_in_flight.max(1),
        }
    }

    /// Convenience constructor deriving pixel & workspace limits from `(policy, width, height)`.
    pub fn for_dimensions(
        policy: TextEncoderPolicy,
        width: u32,
        height: u32,
        max_in_flight: usize,
    ) -> Self {
        let w = normalize_image_dimension(width);
        let h = normalize_image_dimension(height);
        Self {
            text_encoder_policy: policy,
            admitted_max_pixels: (w as u64).saturating_mul(h as u64),
            admitted_workspace_bytes: estimate_image_workspace_bytes(policy, w, h),
            max_in_flight: max_in_flight.max(1),
        }
    }

    /// Validates that a requested `(width, height)` fits within startup-admitted workspace
    /// and pixel ceilings.
    pub fn validate_resolution(&self, width: u32, height: u32) -> Result<(), String> {
        let pixels = (width as u64).saturating_mul(height as u64);
        let required_workspace =
            estimate_image_workspace_bytes(self.text_encoder_policy, width, height);
        if required_workspace > self.admitted_workspace_bytes {
            return Err(format!(
                "requested resolution {width}x{height} ({pixels} pixels) requires {} MiB runtime workspace, exceeding startup-admitted limit of {} MiB (max {} pixels)",
                required_workspace / MIB,
                self.admitted_workspace_bytes / MIB,
                self.admitted_max_pixels,
            ));
        }
        if pixels > self.admitted_max_pixels {
            return Err(format!(
                "requested resolution {width}x{height} ({pixels} pixels) exceeds startup-admitted limit of {} pixels",
                self.admitted_max_pixels,
            ));
        }
        Ok(())
    }
}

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
    #[serde(default)]
    pub cfg_end: Option<f32>,
    #[serde(default)]
    pub step_cache_threshold: Option<f32>,
    #[serde(default, alias = "teacache_ratio")]
    pub step_cache_ratio: Option<f32>,
    #[serde(default, alias = "transparent", alias = "rgba")]
    pub output_rgba: Option<bool>,
}

/// Pluggable image generation backend mounted behind [`build_image_router`].
#[async_trait]
pub trait ImageBackend: Send + Sync + 'static {
    fn defaults(&self) -> ImageGenerationDefaults;

    /// Startup-admitted resolution, workspace, and concurrency limits enforced by the HTTP layer.
    fn admission_limits(&self) -> ImageAdmissionLimits {
        let d = self.defaults();
        ImageAdmissionLimits::for_dimensions(
            TextEncoderPolicy::SsdLayerStream,
            d.width,
            d.height,
            1,
        )
    }

    /// Runs a single generation while owning the concurrency [`OwnedSemaphorePermit`].
    ///
    /// Backends executing on blocking GPU threads must move `permit` into the blocking task
    /// so client disconnect never releases the slot while GPU work is still executing,
    /// returning `Some(permit)` once the blocking step completes cleanly.
    async fn generate(
        &self,
        params: GenerateImageParams,
        state: Arc<WorkerServerState>,
        permit: OwnedSemaphorePermit,
    ) -> (
        Result<GeneratedImageResult, ImageError>,
        Option<OwnedSemaphorePermit>,
    );
}

/// Production backend executing [`QwenImage21Pipeline`] serialized on a dedicated [`MlxGpuExecutor`].
pub struct PipelineImageBackend {
    gpu: Arc<MlxGpuExecutor>,
    pipeline: Arc<Mutex<QwenImage21Pipeline>>,
    defaults: ImageGenerationDefaults,
    limits: ImageAdmissionLimits,
    gen_mutex: Arc<tokio::sync::Mutex<()>>,
}

impl PipelineImageBackend {
    pub fn new(
        gpu: Arc<MlxGpuExecutor>,
        pipeline: QwenImage21Pipeline,
        defaults: ImageGenerationDefaults,
        limits: ImageAdmissionLimits,
    ) -> Self {
        Self {
            gpu,
            pipeline: Arc::new(Mutex::new(pipeline)),
            defaults,
            limits,
            gen_mutex: Arc::new(tokio::sync::Mutex::new(())),
        }
    }
}

#[async_trait]
impl ImageBackend for PipelineImageBackend {
    fn defaults(&self) -> ImageGenerationDefaults {
        self.defaults.clone()
    }

    fn admission_limits(&self) -> ImageAdmissionLimits {
        self.limits
    }

    async fn generate(
        &self,
        params: GenerateImageParams,
        state: Arc<WorkerServerState>,
        permit: OwnedSemaphorePermit,
    ) -> (
        Result<GeneratedImageResult, ImageError>,
        Option<OwnedSemaphorePermit>,
    ) {
        let gen_guard = Arc::clone(&self.gen_mutex).lock_owned().await;
        let gpu = Arc::clone(&self.gpu);
        let pipeline = Arc::clone(&self.pipeline);
        let cancel_flag = Arc::clone(&state.cancel_flag);
        let worker_state = Arc::clone(&state);

        let handle = tokio::task::spawn_blocking(move || {
            // Keep both the GPU serialization guard and the concurrency semaphore permit
            // inside the blocking GPU task until inference finishes, preventing premature
            // slot release if the HTTP client disconnects mid-request.
            let _gen_guard = gen_guard;
            let job_result = gpu.run(move || {
                let mut pipe = pipeline.lock();
                match pipe.generate(&params, Some(&worker_state), Some(&cancel_flag)) {
                    Ok(out) => Ok(Ok(out)),
                    Err(e) => Ok(Err(e)),
                }
            });
            let res = match job_result {
                Ok(inner) => inner,
                Err(mlx_err) => Err(ImageError::Mlx(mlx_err)),
            };
            (res, permit)
        });

        match handle.await {
            Ok((res, permit)) => (res, Some(permit)),
            Err(e) => (
                Err(ImageError::Other(format!("generation task panicked: {e}"))),
                None,
            ),
        }
    }
}

#[derive(Clone)]
struct ImageRouteState {
    server_state: Arc<WorkerServerState>,
    backend: Arc<dyn ImageBackend>,
    limits: ImageAdmissionLimits,
    in_flight_semaphore: Arc<Semaphore>,
}

/// Acquires a bounded in-flight permit before Axum reads or parses the JSON request body.
struct InFlightPermit(OwnedSemaphorePermit);

impl FromRequestParts<ImageRouteState> for InFlightPermit {
    type Rejection = Response;

    async fn from_request_parts(
        _parts: &mut Parts,
        state: &ImageRouteState,
    ) -> Result<Self, Self::Rejection> {
        Arc::clone(&state.in_flight_semaphore)
            .try_acquire_owned()
            .map(Self)
            .map_err(|_| {
                error_response(
                    StatusCode::TOO_MANY_REQUESTS,
                    "too_many_requests",
                    "image worker is at maximum in-flight capacity; retry shortly",
                )
            })
    }
}

/// Ensures `requests_active` and progress state are always cleaned up on early exit or disconnect.
struct ActiveRequestGuard {
    server_state: Arc<WorkerServerState>,
    completed: bool,
}

impl ActiveRequestGuard {
    fn enter(server_state: Arc<WorkerServerState>) -> Self {
        server_state.update_stats(|s| {
            s.requests_active = s.requests_active.saturating_add(1);
        });
        Self {
            server_state,
            completed: false,
        }
    }

    fn mark_completed(mut self) {
        self.completed = true;
        self.server_state.set_progress(ProgressSnapshot::idle());
        self.server_state.update_stats(|s| {
            s.requests_active = s.requests_active.saturating_sub(1);
            s.requests_completed = s.requests_completed.saturating_add(1);
        });
    }
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.server_state.set_progress(ProgressSnapshot::idle());
            self.server_state.update_stats(|s| {
                s.requests_active = s.requests_active.saturating_sub(1);
            });
        }
    }
}

/// Builds the complete `rumlx-image` Axum 0.8 worker router using `backend.admission_limits()`:
/// - `POST /v1/images/generations` (OpenAI-compatible txt2img + `image_b64`/`image_strength` img2img)
/// - Shared `rumlx_server::build_base_router` (`/health`, `/v1/models`, `/api/stats`, `/api/progress`,
///   `/api/cancel`, `/api/graph`, `/api/trace`, `/api/trace/stream`, `/api/trace/reset`)
pub fn build_image_router(
    server_state: Arc<WorkerServerState>,
    backend: Arc<dyn ImageBackend>,
) -> Router {
    let limits = backend.admission_limits();
    build_image_router_with_limits(server_state, backend, limits)
}

/// Builds the `rumlx-image` Axum 0.8 router with explicit startup-admitted [`ImageAdmissionLimits`].
pub fn build_image_router_with_limits(
    server_state: Arc<WorkerServerState>,
    backend: Arc<dyn ImageBackend>,
    limits: ImageAdmissionLimits,
) -> Router {
    let base = build_base_router(Arc::clone(&server_state));
    let max_in_flight = limits.max_in_flight.max(1);
    let route_state = ImageRouteState {
        server_state,
        backend,
        limits,
        in_flight_semaphore: Arc::new(Semaphore::new(max_in_flight)),
    };

    let image_routes = Router::new()
        .route("/v1/images/generations", post(images_generations_handler))
        .with_state(route_state);

    base.merge(image_routes)
}

async fn images_generations_handler(
    State(state): State<ImageRouteState>,
    InFlightPermit(permit): InFlightPermit,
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
    if let Err(msg) = state.limits.validate_resolution(width, height) {
        return error_response(StatusCode::BAD_REQUEST, "invalid_request", &msg);
    }

    let steps = req.steps.unwrap_or(defaults.steps);
    if steps == 0 || steps > 200 {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "steps must be within 1..=200",
        );
    }

    if let Some(strength) = req.image_strength
        && (!strength.is_finite() || !(0.0..=1.0).contains(&strength))
    {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "image_strength must be finite and within 0.0..=1.0",
        );
    }

    if let Some(cfg_end) = req.cfg_end
        && (!cfg_end.is_finite() || cfg_end <= 0.0 || cfg_end > 1.0)
    {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "cfg_end must be finite and within (0.0, 1.0]",
        );
    }

    if let Some(threshold) = req.step_cache_threshold
        && (!threshold.is_finite() || threshold < 0.0)
    {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "step_cache_threshold must be finite and >= 0.0",
        );
    }

    if let Some(ratio) = req.step_cache_ratio
        && (!ratio.is_finite() || ratio <= 0.0 || ratio >= 1.0)
    {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "step_cache_ratio must be finite and within (0.0, 1.0)",
        );
    }

    let guidance = req.guidance.unwrap_or(defaults.guidance);
    let output_rgba = req.output_rgba.unwrap_or(false);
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
    let active_guard = ActiveRequestGuard::enter(Arc::clone(&state.server_state));

    let mut data_items = Vec::with_capacity(count);
    let mut last_result: Option<GeneratedImageResult> = None;
    let mut active_permit = Some(permit);

    for idx in 0..count {
        let Some(current_permit) = active_permit.take() else {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                "in-flight generation permit unavailable",
            );
        };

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
            cfg_end: req.cfg_end,
            step_cache_threshold: req.step_cache_threshold,
            step_cache_ratio: req.step_cache_ratio,
            output_rgba,
        };

        let (gen_result, returned_permit) = state
            .backend
            .generate(params, Arc::clone(&state.server_state), current_permit)
            .await;
        active_permit = returned_permit;

        match gen_result {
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
                let status = StatusCode::from_u16(499).unwrap_or(StatusCode::CONFLICT);
                return error_response(
                    status,
                    "cancelled",
                    &format!("generation cancelled at step {step}/{total_steps}"),
                );
            }
            Err(ImageError::InvalidRequest(msg)) => {
                return error_response(StatusCode::BAD_REQUEST, "invalid_request", &msg);
            }
            Err(err) => {
                warn!(error = %err, "image generation failed");
                return error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "internal_error",
                    &err.to_string(),
                );
            }
        }
    }

    active_guard.mark_completed();
    drop(active_permit);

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
    let budget_plan = ImageFactory::new().plan_budget(&entry, &effective_params, &hw)?;
    let limits = ImageAdmissionLimits::from_budget_plan(
        &budget_plan,
        metal_wired_cap_bytes,
        options.max_in_flight,
    );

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
        admitted_max_pixels = limits.admitted_max_pixels,
        admitted_workspace_mib = limits.admitted_workspace_bytes / MIB,
        max_in_flight = limits.max_in_flight,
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
        Arc::new(PipelineImageBackend::new(gpu, pipeline, defaults, limits));
    let router = build_image_router_with_limits(server_state, backend, limits);

    serve_worker(&host, port, router, shutdown_rx).await?;
    Ok(())
}
