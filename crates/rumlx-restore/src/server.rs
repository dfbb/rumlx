//! Single-slot loopback-locked `:9006` async restoration worker HTTP server.
//!
//! Security & concurrency invariants:
//! - Served exclusively through [`rumlx_server::serve_worker_loopback_strict`] (no
//!   `CorsLayer::permissive()`, enforcing loopback peer IP + `Host` + `Origin`/`Sec-Fetch-Site`
//!   across the entire merged router including `/api/cancel`).
//! - [`HttpRestoreJobRequest`] uses `#[serde(deny_unknown_fields)]` and omits `output_path` and
//!   `overwrite`, forcing non-overwriting same-directory `<stem>_slp[_N].mp4` output.
//! - Single-slot `tokio::sync::Mutex::try_lock_owned` returns HTTP `429 Too Many Requests`
//!   (`{"error":"restore_worker_busy"}`) whenever a job is already active.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Instant;

use anyhow::Context as _;
use async_trait::async_trait;
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use parking_lot::RwLock;
use rumlx_core::{ModelEntry, ProgressSnapshot, TraceRegistry};
use rumlx_mlx::{MlxGpuExecutor, probe_hardware_profile, set_wired_limit};
use rumlx_server::{
    WorkerServerState, build_base_router, is_loopback_bind_host, serve_worker_loopback_strict,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard, watch};
use uuid::Uuid;

use crate::config::{
    GeometryPlan, ResolutionMode, RestoreEffectiveParams, StepCacheMode, build_restore_graph_spec,
    compute_geometry, normalize_decoder_filename, resolve_same_dir_output_path,
};
use crate::media::{discover_ffmpeg_bins, probe_video};
use crate::pipeline::{
    PipelineError, RestoreJobParams, RestorePipeline, RestoreProgress, RestoreRunResult,
    StageTimings,
};

/// Maximum number of completed/cancelled/failed job summaries retained in memory.
pub const MAX_RETAINED_COMPLETED_JOBS: usize = 16;

/// HTTP request payload accepted by `POST /v1/restore/jobs`.
///
/// Strictly forbids `output_path`, `overwrite`, or any unknown fields via
/// `#[serde(deny_unknown_fields)]`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HttpRestoreJobRequest {
    pub input_path: String,
    #[serde(default)]
    pub resolution_mode: Option<ResolutionMode>,
    #[serde(default)]
    pub decoder: Option<String>,
    #[serde(default)]
    pub step_cache_mode: Option<StepCacheMode>,
    #[serde(default)]
    pub steps: Option<usize>,
    #[serde(default)]
    pub cfg_scale: Option<f32>,
    #[serde(default)]
    pub cfg_cache: Option<bool>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub noise_scale: Option<f32>,
    #[serde(default)]
    pub shared_noise: Option<bool>,
    #[serde(default)]
    pub chunk_size: Option<usize>,
    #[serde(default)]
    pub overlap: Option<usize>,
    #[serde(default)]
    pub vae_split_size: Option<usize>,
}

impl HttpRestoreJobRequest {
    /// Merges request overrides on top of worker `defaults` and validates all parameters.
    pub fn into_job_params(
        &self,
        defaults: &RestoreEffectiveParams,
    ) -> Result<RestoreJobParams, String> {
        let mut params = RestoreJobParams::from_effective(defaults);
        if let Some(mode) = self.resolution_mode {
            params.resolution_mode = mode;
        }
        if let Some(ref dec) = self.decoder {
            params.decoder = normalize_decoder_filename(dec).map_err(|e| e.to_string())?;
        }
        if let Some(cache) = self.step_cache_mode {
            params.step_cache_mode = cache;
        }
        if let Some(steps) = self.steps {
            params.steps = steps;
        }
        if let Some(cfg_scale) = self.cfg_scale {
            params.cfg_scale = cfg_scale;
        }
        if let Some(cfg_cache) = self.cfg_cache {
            params.cfg_cache = cfg_cache;
        }
        if let Some(seed) = self.seed {
            params.seed = seed;
        }
        if let Some(noise_scale) = self.noise_scale {
            params.noise_scale = noise_scale;
        }
        if let Some(shared_noise) = self.shared_noise {
            params.shared_noise = shared_noise;
        }
        if let Some(chunk_size) = self.chunk_size {
            params.chunk_size = chunk_size;
        }
        if let Some(overlap) = self.overlap {
            params.overlap = overlap;
        }
        if let Some(vae_split_size) = self.vae_split_size {
            params.vae_split_size = vae_split_size;
        }
        params.validate().map_err(|e| e.to_string())?;
        Ok(params)
    }
}

/// Request payload accepted by `POST /v1/restore/probe`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HttpRestoreProbeRequest {
    pub input_path: String,
    #[serde(default)]
    pub resolution_mode: Option<ResolutionMode>,
}

/// Lifecycle state of an asynchronous restore job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RestoreJobStatus {
    Running,
    Completed,
    Cancelled,
    Failed,
}

impl RestoreJobStatus {
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled | Self::Failed)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
        }
    }
}

/// In-memory job state returned by `GET /v1/restore/jobs/{id}` and SSE events.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestoreJobRecord {
    pub job_id: String,
    pub id: String,
    pub status: RestoreJobStatus,
    pub stage: String,
    pub progress: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    pub input_path: String,
    pub output_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geometry: Option<GeometryPlan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timings: Option<StageTimings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Pluggable execution backend for [`RestoreRouterState`] (real MLX pipeline in production,
/// deterministic mock backend in tests).
#[async_trait]
pub trait RestoreBackend: Send + Sync {
    async fn run_job(
        &self,
        input_path: PathBuf,
        output_path: PathBuf,
        params: RestoreJobParams,
        cancel: Arc<AtomicBool>,
        on_progress: Arc<dyn Fn(RestoreProgress) + Send + Sync>,
    ) -> Result<RestoreRunResult, PipelineError>;
}

/// Real MLX GPU-executor-backed restoration backend.
pub struct MlxRestoreBackend {
    executor: Arc<MlxGpuExecutor>,
    pipeline: Arc<StdMutex<RestorePipeline>>,
}

impl MlxRestoreBackend {
    pub fn new(executor: Arc<MlxGpuExecutor>, pipeline: RestorePipeline) -> Self {
        Self {
            executor,
            pipeline: Arc::new(StdMutex::new(pipeline)),
        }
    }
}

#[async_trait]
impl RestoreBackend for MlxRestoreBackend {
    async fn run_job(
        &self,
        input_path: PathBuf,
        output_path: PathBuf,
        params: RestoreJobParams,
        cancel: Arc<AtomicBool>,
        on_progress: Arc<dyn Fn(RestoreProgress) + Send + Sync>,
    ) -> Result<RestoreRunResult, PipelineError> {
        let executor = Arc::clone(&self.executor);
        let pipeline = Arc::clone(&self.pipeline);

        tokio::task::spawn_blocking(move || {
            let outcome = executor.run(move || {
                let mut guard = pipeline.lock().map_err(|_| {
                    rumlx_mlx::MlxError::InvalidArg("pipeline mutex poisoned".into())
                })?;
                let res = guard.run_file(
                    &input_path,
                    &output_path,
                    false, // HTTP server strictly enforces non-overwriting output.
                    &params,
                    cancel.as_ref(),
                    |prog| on_progress(prog),
                );
                Ok(res)
            });

            match outcome {
                Ok(inner) => inner,
                Err(mlx_err) => Err(PipelineError::Mlx(mlx_err)),
            }
        })
        .await
        .map_err(|join_err| {
            PipelineError::InvalidInput(format!("restore worker task panicked: {join_err}"))
        })?
    }
}

#[derive(Default)]
struct JobStore {
    jobs: HashMap<String, RestoreJobRecord>,
    completed_order: VecDeque<String>,
}

impl JobStore {
    fn insert_running(&mut self, record: RestoreJobRecord) {
        self.jobs.insert(record.job_id.clone(), record);
    }

    fn get(&self, job_id: &str) -> Option<RestoreJobRecord> {
        self.jobs.get(job_id).cloned()
    }

    fn update_progress(&mut self, job_id: &str, prog: &RestoreProgress) {
        if let Some(rec) = self.jobs.get_mut(job_id)
            && !rec.status.is_terminal()
        {
            rec.stage = prog.stage.clone();
            rec.progress = prog.fraction.clamp(0.0, 1.0);
            rec.message = prog.message.clone();
        }
    }

    fn finish_job(&mut self, job_id: &str, update: impl FnOnce(&mut RestoreJobRecord)) {
        if let Some(rec) = self.jobs.get_mut(job_id) {
            update(rec);
        }
        if !self.completed_order.iter().any(|id| id == job_id) {
            self.completed_order.push_back(job_id.to_string());
        }
        while self.completed_order.len() > MAX_RETAINED_COMPLETED_JOBS {
            if let Some(oldest) = self.completed_order.pop_front() {
                let should_remove = self
                    .jobs
                    .get(&oldest)
                    .is_some_and(|r| r.status.is_terminal());
                if should_remove {
                    self.jobs.remove(&oldest);
                }
            }
        }
    }
}

/// Shared state for the `:9006` restoration HTTP router.
pub struct RestoreRouterState {
    pub base: Arc<WorkerServerState>,
    pub defaults: RestoreEffectiveParams,
    backend: Arc<dyn RestoreBackend>,
    slot_lock: Arc<AsyncMutex<()>>,
    store: Arc<RwLock<JobStore>>,
    active_cancel: Arc<RwLock<Option<(String, Arc<AtomicBool>)>>>,
}

impl RestoreRouterState {
    /// Creates router state and registers a cancel hook on `base` so `POST /api/cancel`
    /// cancels any currently running restoration job.
    pub fn new(
        base: Arc<WorkerServerState>,
        defaults: RestoreEffectiveParams,
        backend: Arc<dyn RestoreBackend>,
    ) -> Self {
        let active_cancel: Arc<RwLock<Option<(String, Arc<AtomicBool>)>>> =
            Arc::new(RwLock::new(None));
        let hook_cancel = Arc::clone(&active_cancel);
        base.register_cancel_hook(Arc::new(move || {
            if let Some((_, ref flag)) = *hook_cancel.read() {
                flag.store(true, Ordering::SeqCst);
            }
        }));

        Self {
            base,
            defaults,
            backend,
            slot_lock: Arc::new(AsyncMutex::new(())),
            store: Arc::new(RwLock::new(JobStore::default())),
            active_cancel,
        }
    }
}

/// Builds the complete `:9006` restoration worker [`Router`], merging `rumlx-server`'s
/// shared observability/control routes (`/health`, `/v1/models`, `/api/stats`, `/api/progress`,
/// `/api/cancel`, `/api/graph`, `/api/trace`, `/api/trace/stream`, `/api/trace/reset`) with
/// the restore job endpoints.
pub fn build_restore_router(
    state: Arc<RestoreRouterState>,
    base_state: Arc<WorkerServerState>,
) -> Router {
    let restore_routes = Router::new()
        .route("/v1/restore/probe", post(probe_handler))
        .route("/v1/restore/jobs", post(create_job_handler))
        .route("/v1/restore/jobs/{id}", get(get_job_handler))
        .route("/v1/restore/jobs/{id}/events", get(job_events_handler))
        .route("/v1/restore/jobs/{id}/cancel", post(cancel_job_handler))
        .with_state(state);

    build_base_router(base_state).merge(restore_routes)
}

async fn probe_handler(
    State(state): State<Arc<RestoreRouterState>>,
    Json(req): Json<HttpRestoreProbeRequest>,
) -> Response {
    let trimmed = req.input_path.trim();
    if trimmed.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "input_path must not be empty",
        );
    }

    let input_path = PathBuf::from(trimmed);
    let mode = req
        .resolution_mode
        .unwrap_or(state.defaults.resolution_mode);
    let out_path = match resolve_same_dir_output_path(&input_path) {
        Ok(p) => p,
        Err(err) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_input_path",
                err.to_string(),
            );
        }
    };

    let probe_res = tokio::task::spawn_blocking(move || {
        let bins = discover_ffmpeg_bins()?;
        let probe = probe_video(&bins, &input_path)?;
        let geom = compute_geometry(probe.width, probe.height, probe.frame_count, mode)?;
        Ok::<_, PipelineError>((probe, geom))
    })
    .await;

    match probe_res {
        Ok(Ok((probe, geom))) => (
            StatusCode::OK,
            Json(json!({
                "input_path": trimmed,
                "output_path": out_path.to_string_lossy(),
                "width": probe.width,
                "height": probe.height,
                "fps": probe.fps_f64,
                "fps_expr": probe.fps_expr,
                "frame_count": probe.frame_count,
                "has_audio": probe.has_audio,
                "geometry": geom,
            })),
        )
            .into_response(),
        Ok(Err(err)) => error_response(StatusCode::BAD_REQUEST, "probe_failed", err.to_string()),
        Err(join_err) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "probe_panicked",
            join_err.to_string(),
        ),
    }
}

async fn create_job_handler(
    State(state): State<Arc<RestoreRouterState>>,
    Json(req): Json<HttpRestoreJobRequest>,
) -> Response {
    let trimmed_input = req.input_path.trim();
    if trimmed_input.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "input_path must not be empty",
        );
    }

    let params = match req.into_job_params(&state.defaults) {
        Ok(p) => p,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, "invalid_params", msg),
    };

    // Single-slot concurrency gate: immediately return 429 when another job holds the slot.
    let slot_guard: OwnedMutexGuard<()> = match Arc::clone(&state.slot_lock).try_lock_owned() {
        Ok(guard) => guard,
        Err(_) => {
            return error_response(
                StatusCode::TOO_MANY_REQUESTS,
                "restore_worker_busy",
                "restore worker is already processing an active job",
            );
        }
    };

    let input_path = PathBuf::from(trimmed_input);
    let output_path = match resolve_same_dir_output_path(&input_path) {
        Ok(p) => p,
        Err(err) => {
            drop(slot_guard);
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_input_path",
                err.to_string(),
            );
        }
    };

    let job_id = Uuid::new_v4().to_string();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let output_path_str = output_path.to_string_lossy().to_string();

    let initial_record = RestoreJobRecord {
        job_id: job_id.clone(),
        id: job_id.clone(),
        status: RestoreJobStatus::Running,
        stage: "queued".to_string(),
        progress: 0.0,
        message: Some("queued for restoration".to_string()),
        input_path: trimmed_input.to_string(),
        output_path: output_path_str.clone(),
        geometry: None,
        timings: None,
        error: None,
    };

    state.store.write().insert_running(initial_record);
    *state.active_cancel.write() = Some((job_id.clone(), Arc::clone(&cancel_flag)));
    state.base.reset_cancel();
    state.base.set_progress(ProgressSnapshot {
        active: true,
        stage: "queued".to_string(),
        step: 0,
        total_steps: params.steps,
        fraction: 0.0,
        message: Some("queued for restoration".to_string()),
        elapsed_secs: 0.0,
        eta_secs: None,
    });

    let job_state = Arc::clone(&state);
    let spawned_job_id = job_id.clone();
    let started_at = Instant::now();

    tokio::spawn(async move {
        // Hold the slot mutex guard for the entire lifetime of the background job.
        let _guard = slot_guard;

        let progress_store = Arc::clone(&job_state.store);
        let progress_base = Arc::clone(&job_state.base);
        let progress_job_id = spawned_job_id.clone();

        let on_progress: Arc<dyn Fn(RestoreProgress) + Send + Sync> =
            Arc::new(move |prog: RestoreProgress| {
                progress_store
                    .write()
                    .update_progress(&progress_job_id, &prog);
                let elapsed_secs = started_at.elapsed().as_secs_f64();
                let eta_secs = if prog.fraction > 0.02 && prog.fraction < 1.0 {
                    Some(elapsed_secs * ((1.0 - prog.fraction) as f64) / (prog.fraction as f64))
                } else {
                    None
                };
                progress_base.set_progress(ProgressSnapshot {
                    active: true,
                    stage: prog.stage,
                    step: prog.step,
                    total_steps: prog.total_steps,
                    fraction: prog.fraction.clamp(0.0, 1.0),
                    message: prog.message,
                    elapsed_secs,
                    eta_secs,
                });
            });

        let result = job_state
            .backend
            .run_job(
                input_path,
                output_path,
                params,
                Arc::clone(&cancel_flag),
                on_progress,
            )
            .await;

        let elapsed_secs = started_at.elapsed().as_secs_f64();
        match result {
            Ok(run_res) => {
                let final_out = run_res.output_path.to_string_lossy().to_string();
                job_state.store.write().finish_job(&spawned_job_id, |rec| {
                    rec.status = RestoreJobStatus::Completed;
                    rec.stage = "completed".to_string();
                    rec.progress = 1.0;
                    rec.message = Some("restoration completed".to_string());
                    rec.output_path = final_out.clone();
                    rec.geometry = Some(run_res.geometry);
                    rec.timings = Some(run_res.timings.clone());
                    rec.error = None;
                });
                job_state.base.set_progress(ProgressSnapshot {
                    active: false,
                    stage: "completed".to_string(),
                    step: 1,
                    total_steps: 1,
                    fraction: 1.0,
                    message: Some(format!("saved to {final_out}")),
                    elapsed_secs,
                    eta_secs: Some(0.0),
                });
            }
            Err(PipelineError::Cancelled) => {
                job_state.store.write().finish_job(&spawned_job_id, |rec| {
                    rec.status = RestoreJobStatus::Cancelled;
                    rec.stage = "cancelled".to_string();
                    rec.message = Some("job cancelled".to_string());
                    rec.error = None;
                });
                job_state.base.set_progress(ProgressSnapshot {
                    active: false,
                    stage: "cancelled".to_string(),
                    step: 0,
                    total_steps: 0,
                    fraction: 0.0,
                    message: Some("job cancelled".to_string()),
                    elapsed_secs,
                    eta_secs: None,
                });
            }
            Err(err) => {
                let err_msg = err.to_string();
                tracing::error!(job_id = %spawned_job_id, error = %err_msg, "restore job failed");
                job_state.store.write().finish_job(&spawned_job_id, |rec| {
                    rec.status = RestoreJobStatus::Failed;
                    rec.stage = "failed".to_string();
                    rec.message = Some("job failed".to_string());
                    rec.error = Some(err_msg.clone());
                });
                job_state.base.set_progress(ProgressSnapshot {
                    active: false,
                    stage: "failed".to_string(),
                    step: 0,
                    total_steps: 0,
                    fraction: 0.0,
                    message: Some(err_msg),
                    elapsed_secs,
                    eta_secs: None,
                });
            }
        }

        // Clear active cancel pointer only if it still points to this job.
        let mut active = job_state.active_cancel.write();
        if active
            .as_ref()
            .is_some_and(|(active_id, _)| active_id == &spawned_job_id)
        {
            *active = None;
        }
    });

    (
        StatusCode::ACCEPTED,
        Json(json!({
            "job_id": job_id,
            "id": job_id,
            "status": "running",
            "stage": "queued",
            "progress": 0.0,
            "output_path": output_path_str,
        })),
    )
        .into_response()
}

async fn get_job_handler(
    State(state): State<Arc<RestoreRouterState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    match state.store.read().get(&job_id) {
        Some(record) => (StatusCode::OK, Json(record)).into_response(),
        None => error_response(
            StatusCode::NOT_FOUND,
            "job_not_found",
            format!("restore job `{job_id}` not found"),
        ),
    }
}

async fn job_events_handler(
    State(state): State<Arc<RestoreRouterState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    let Some(record) = state.store.read().get(&job_id) else {
        return error_response(
            StatusCode::NOT_FOUND,
            "job_not_found",
            format!("restore job `{job_id}` not found"),
        );
    };

    let payload = serde_json::to_string(&record).unwrap_or_else(|_| "{}".to_string());
    let event_name = if record.status.is_terminal() {
        record.status.as_str()
    } else {
        "progress"
    };
    let body = format!("event: {event_name}\ndata: {payload}\n\n");

    let mut resp = (StatusCode::OK, body).into_response();
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp
}

async fn cancel_job_handler(
    State(state): State<Arc<RestoreRouterState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    let Some(record) = state.store.read().get(&job_id) else {
        return error_response(
            StatusCode::NOT_FOUND,
            "job_not_found",
            format!("restore job `{job_id}` not found"),
        );
    };

    if record.status.is_terminal() {
        return (
            StatusCode::OK,
            Json(json!({
                "job_id": job_id,
                "cancelled": false,
                "status": record.status,
            })),
        )
            .into_response();
    }

    if let Some((ref active_id, ref flag)) = *state.active_cancel.read()
        && active_id == &job_id
    {
        flag.store(true, Ordering::SeqCst);
    }
    state.base.request_cancel();

    (
        StatusCode::OK,
        Json(json!({
            "job_id": job_id,
            "cancelled": true,
            "status": "cancelling",
        })),
    )
        .into_response()
}

fn error_response(status: StatusCode, code: &'static str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "error": code,
            "message": message.into(),
        })),
    )
        .into_response()
}

/// Worker process entrypoint consumed by `rumlx-cli` (`rumlx worker --kind restore`).
///
/// Enforces loopback-only bind (`127.0.0.1` / `::1`, falling back to `127.0.0.1` if a
/// non-loopback host is passed), initializes [`MlxGpuExecutor`], loads [`RestorePipeline`],
/// and serves via [`serve_worker_loopback_strict`] with zero `CorsLayer::permissive()`.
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
    let bind_host = if is_loopback_bind_host(&host) {
        host.trim().to_string()
    } else {
        tracing::warn!(
            requested_host = %host,
            "restore worker enforces strict loopback binding; overriding host to 127.0.0.1"
        );
        "127.0.0.1".to_string()
    };

    let mem_cap = (memory_cap_bytes > 0).then_some(memory_cap_bytes);
    let cache_cap = (memory_cap_bytes > 0).then_some(memory_cap_bytes / 4);
    let executor = Arc::new(
        MlxGpuExecutor::spawn_with_init(mem_cap, cache_cap)
            .context("failed to initialize MLX GPU executor for restore worker")?,
    );

    if metal_wired_cap_bytes > 0 {
        let wired_cap = metal_wired_cap_bytes;
        executor
            .run(move || {
                let _ = set_wired_limit(wired_cap)?;
                Ok(())
            })
            .context("failed to apply Metal wired memory cap")?;
    }

    let hw = executor
        .run(probe_hardware_profile)
        .context("failed to probe Apple Silicon hardware profile")?;

    let defaults = RestoreEffectiveParams::from_json(&effective_params, Some(&hw))
        .context("invalid restore worker effective_params")?;

    tracing::info!(
        model_id = %entry.id,
        host = %bind_host,
        port,
        chip = %hw.chip_name,
        block_residency = %defaults.block_residency,
        precision = %defaults.effective_precision(),
        decoder = %defaults.decoder,
        memory_cap_bytes,
        metal_wired_cap_bytes,
        "starting rumlx-restore loopback-strict worker"
    );

    let graph_spec = build_restore_graph_spec(&entry.id);
    let trace = Arc::new(TraceRegistry::new(graph_spec));
    let base_state = Arc::new(WorkerServerState::new(entry.clone(), Arc::clone(&trace)));

    let model_path = entry.path.clone();
    let defaults_for_load = defaults.clone();
    let trace_for_load = Arc::clone(&trace);
    let pipeline = executor
        .run(move || {
            let pipe = RestorePipeline::new(&model_path, defaults_for_load)
                .map_err(|e| rumlx_mlx::MlxError::InvalidArg(e.to_string()))?
                .with_trace(trace_for_load);
            Ok(pipe)
        })
        .context("failed to load Topaz-StarLightPrecise restore pipeline")?;

    let backend = Arc::new(MlxRestoreBackend::new(Arc::clone(&executor), pipeline));
    let router_state = Arc::new(RestoreRouterState::new(
        Arc::clone(&base_state),
        defaults,
        backend,
    ));
    let router = build_restore_router(router_state, base_state);

    serve_worker_loopback_strict(&bind_host, port, router, shutdown_rx)
        .await
        .context("restore worker HTTP server terminated with error")?;
    Ok(())
}

/// Helper used by tests and diagnostics to ensure a requested output path stays in the
/// same directory as `input`.
pub fn is_same_parent_dir(input: &Path, output: &Path) -> bool {
    let p_in = input
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let p_out = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    p_in == p_out
}
