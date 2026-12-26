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
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use anyhow::Context as _;
use async_trait::async_trait;
use axum::extract::{Path as AxumPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use parking_lot::RwLock;
use rumlx_core::{ProgressSnapshot, TraceRegistry};
use rumlx_mlx::{MlxGpuExecutor, bootstrap_mlx_worker, set_cache_limit};
use rumlx_server::{
    ActiveSlotGuard, WorkerLaunchConfig, WorkerServerState, build_base_router,
    is_loopback_bind_host, openai_error_response, serve_worker_loopback_strict,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard};
use uuid::Uuid;

use crate::config::{
    GeometryPlan, JobCancelState, ResolutionMode, RestoreEffectiveParams, StepCacheMode,
    build_restore_graph_spec, compute_geometry, normalize_decoder_filename, profile_for_step_cache,
    resolve_same_dir_output_path,
};
use crate::media::{VideoProbe, discover_ffmpeg_bins, probe_video};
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
            params.opt_profile = profile_for_step_cache(cache);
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
/// deterministic mock backend in tests and `--mock-workers`).
#[async_trait]
pub trait RestoreBackend: Send + Sync {
    /// Executes one restoration job coordinated with an atomic [`JobCancelState`]
    /// (`Running -> Cancelling` vs `Running -> Committing`).
    async fn run_job(
        &self,
        input_path: PathBuf,
        output_path: PathBuf,
        params: RestoreJobParams,
        cancel_state: Arc<JobCancelState>,
        on_progress: Arc<dyn Fn(RestoreProgress) + Send + Sync>,
    ) -> Result<RestoreRunResult, PipelineError>;

    /// Probes input video metadata and computes the restoration geometry plan.
    ///
    /// Default implementation invokes `ffprobe` on `input_path`.
    async fn probe_input(
        &self,
        input_path: PathBuf,
        mode: ResolutionMode,
    ) -> Result<(VideoProbe, GeometryPlan), PipelineError> {
        tokio::task::spawn_blocking(move || {
            let bins = discover_ffmpeg_bins()?;
            let probe = probe_video(&bins, &input_path)?;
            let geom = compute_geometry(probe.width, probe.height, probe.frame_count, mode)?;
            Ok((probe, geom))
        })
        .await
        .map_err(|join_err| {
            PipelineError::InvalidInput(format!("probe task panicked: {join_err}"))
        })?
    }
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
        cancel_state: Arc<JobCancelState>,
        on_progress: Arc<dyn Fn(RestoreProgress) + Send + Sync>,
    ) -> Result<RestoreRunResult, PipelineError> {
        let executor = Arc::clone(&self.executor);
        let pipeline = Arc::clone(&self.pipeline);

        tokio::task::spawn_blocking(move || {
            let outcome = executor.run(move || {
                let mut guard = pipeline.lock().map_err(|_| {
                    rumlx_mlx::MlxError::InvalidArg("pipeline mutex poisoned".into())
                })?;
                let res = guard.run_file_with_cancel_state(
                    &input_path,
                    &output_path,
                    false, // HTTP server strictly enforces non-overwriting output.
                    &params,
                    cancel_state.as_ref(),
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

/// Active-job cancellation handle stored in [`RestoreRouterState::active_job`].
struct ActiveJobControl {
    job_id: String,
    cancel_state: Arc<JobCancelState>,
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
    active_job: Arc<RwLock<Option<ActiveJobControl>>>,
}

impl RestoreRouterState {
    /// Creates router state and registers a cancel hook on `base` so global `POST /api/cancel`
    /// cancels whichever restoration job is currently active (if not yet committing).
    pub fn new(
        base: Arc<WorkerServerState>,
        defaults: RestoreEffectiveParams,
        backend: Arc<dyn RestoreBackend>,
    ) -> Self {
        let active_job: Arc<RwLock<Option<ActiveJobControl>>> = Arc::new(RwLock::new(None));
        let hook_active = Arc::clone(&active_job);
        base.register_cancel_hook(Arc::new(move || {
            if let Some(ref ctrl) = *hook_active.read() {
                let _ = ctrl.cancel_state.request_cancel();
            }
        }));

        Self {
            base,
            defaults,
            backend,
            slot_lock: Arc::new(AsyncMutex::new(())),
            store: Arc::new(RwLock::new(JobStore::default())),
            active_job,
        }
    }

    /// Cancels whichever job is currently active (if not yet in the irrevocable commit phase).
    pub fn cancel_active_job(&self) {
        if let Some(ref ctrl) = *self.active_job.read() {
            let _ = ctrl.cancel_state.request_cancel();
        }
    }

    /// Waits until the single-slot execution mutex is released (all active job cleanup finished).
    pub async fn wait_idle(&self) {
        let _guard = self.slot_lock.lock().await;
    }
}

/// Builds only the `/v1/restore/*` routes backed by `state` (without `rumlx-server` base routes),
/// allowing callers that already merge `build_base_router` (such as mock workers) to reuse the
/// exact production restore router.
pub fn build_restore_routes(state: Arc<RestoreRouterState>) -> Router {
    Router::new()
        .route("/v1/restore/probe", post(probe_handler))
        .route("/v1/restore/jobs", post(create_job_handler))
        .route("/v1/restore/jobs/{id}", get(get_job_handler))
        .route("/v1/restore/jobs/{id}/cancel", post(cancel_job_handler))
        .with_state(state)
}

/// Builds the complete `:9006` restoration worker [`Router`], merging `rumlx-server`'s
/// shared observability/control routes (`/health`, `/v1/models`, `/api/stats`, `/api/progress`,
/// `/api/cancel`, `/api/graph`, `/api/trace`, `/api/trace/stream`, `/api/trace/reset`) with
/// the restore job endpoints.
pub fn build_restore_router(
    state: Arc<RestoreRouterState>,
    base_state: Arc<WorkerServerState>,
) -> Router {
    build_base_router(base_state).merge(build_restore_routes(state))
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

    match state.backend.probe_input(input_path, mode).await {
        Ok((probe, geom)) => (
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
                "video_stream_index": probe.video_stream_index,
                "geometry": geom,
            })),
        )
            .into_response(),
        Err(err) => error_response(StatusCode::BAD_REQUEST, "probe_failed", err.to_string()),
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
    let cancel_state = Arc::new(JobCancelState::new());
    let output_path_str = output_path.to_string_lossy().to_string();

    let initial_record = RestoreJobRecord {
        job_id: job_id.clone(),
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
    *state.active_job.write() = Some(ActiveJobControl {
        job_id: job_id.clone(),
        cancel_state: Arc::clone(&cancel_state),
    });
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
    let active_guard = ActiveSlotGuard::acquire(Arc::clone(&state.base), slot_guard, true);

    let job_state = Arc::clone(&state);
    let spawned_job_id = job_id.clone();
    let started_at = Instant::now();

    tokio::spawn(async move {
        // Hold `active_guard` (which owns `slot_guard`) for the lifetime of the background job:
        // on drop (including panic), `requests_active` decrements and progress resets to idle
        // BEFORE releasing the slot mutex so `wait_idle()` sees clean idle state.
        let _active_guard = active_guard;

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
                Arc::clone(&cancel_state),
                on_progress,
            )
            .await;

        let elapsed_secs = started_at.elapsed().as_secs_f64();
        match result {
            Ok(run_res) => {
                let _ = cancel_state.try_begin_commit();
                let final_out = run_res.output_path.to_string_lossy().to_string();
                job_state.base.update_stats(|st| {
                    st.requests_completed = st.requests_completed.saturating_add(1);
                    st.total_clips = st.total_clips.saturating_add(1);
                    let total_secs = run_res.timings.total_ms / 1000.0;
                    st.sec_per_clip = Some(total_secs);
                    st.sec_per_dit_step = (run_res.timings.total_diffusion_steps > 0).then(|| {
                        (run_res.timings.dit_ms / 1000.0)
                            / run_res.timings.total_diffusion_steps as f64
                    });
                    st.effective_fps = (total_secs > 0.0)
                        .then(|| run_res.geometry.orig_frames as f64 / total_secs);
                });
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
                job_state.base.update_stats(|st| {
                    let prev = st
                        .extra
                        .get("requests_failed")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    st.extra
                        .insert("requests_failed".to_string(), json!(prev.saturating_add(1)));
                });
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

        // Clear active job handle only if it still points to this job.
        let mut active = job_state.active_job.write();
        if active
            .as_ref()
            .is_some_and(|ctrl| ctrl.job_id == spawned_job_id)
        {
            *active = None;
        }
    });

    (
        StatusCode::ACCEPTED,
        Json(json!({
            "job_id": job_id,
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

async fn cancel_job_handler(
    State(state): State<Arc<RestoreRouterState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    // Match against `active_job` under lock first; NEVER invoke global `base.request_cancel()`
    // here so a stale cancel-by-ID can never touch a newer job.
    {
        let active_guard = state.active_job.read();
        if let Some(ref ctrl) = *active_guard
            && ctrl.job_id == job_id
        {
            if !ctrl.cancel_state.request_cancel() {
                return (
                    StatusCode::OK,
                    Json(json!({
                        "job_id": job_id,
                        "cancelled": false,
                        "status": "finalizing",
                    })),
                )
                    .into_response();
            }
            return (
                StatusCode::OK,
                Json(json!({
                    "job_id": job_id,
                    "cancelled": true,
                    "status": "cancelling",
                })),
            )
                .into_response();
        }
    }

    let Some(record) = state.store.read().get(&job_id) else {
        return error_response(
            StatusCode::NOT_FOUND,
            "job_not_found",
            format!("restore job `{job_id}` not found"),
        );
    };

    (
        StatusCode::OK,
        Json(json!({
            "job_id": job_id,
            "cancelled": false,
            "status": record.status,
        })),
    )
        .into_response()
}

fn error_response(status: StatusCode, code: &'static str, message: impl Into<String>) -> Response {
    let error_type = if status == StatusCode::TOO_MANY_REQUESTS {
        "rate_limit_error"
    } else if status.is_server_error() {
        "server_error"
    } else {
        "invalid_request_error"
    };
    openai_error_response(status, error_type, Some(code), message)
}

/// Worker process entrypoint consumed by `rumlx-cli` (`rumlx worker --kind restore`).
///
/// Enforces loopback-only bind (`127.0.0.1` / `::1`, falling back to `127.0.0.1` if a
/// non-loopback host is passed), initializes [`MlxGpuExecutor`], loads [`RestorePipeline`],
/// and serves via [`serve_worker_loopback_strict`] with zero `CorsLayer::permissive()`.
pub async fn run_worker(cfg: WorkerLaunchConfig) -> anyhow::Result<()> {
    let WorkerLaunchConfig {
        entry,
        effective_params,
        host,
        port,
        memory_cap_bytes,
        metal_wired_cap_bytes,
        data_dir: _,
        shutdown_rx,
    } = cfg;
    let bind_host = if is_loopback_bind_host(&host) {
        host.trim().to_string()
    } else {
        tracing::warn!(
            requested_host = %host,
            "restore worker enforces strict loopback binding; overriding host to 127.0.0.1"
        );
        "127.0.0.1".to_string()
    };

    let executor = Arc::new(MlxGpuExecutor::spawn());
    let hw = executor
        .run(move || {
            let (_metallib_path, hw) =
                bootstrap_mlx_worker(memory_cap_bytes, metal_wired_cap_bytes)?;
            if memory_cap_bytes > 0 {
                let _ = set_cache_limit(memory_cap_bytes / 4);
            }
            Ok(hw)
        })
        .context("failed to initialize MLX GPU executor for restore worker")?;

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
                .with_trace(trace_for_load)
                .with_memory_cap(memory_cap_bytes);
            Ok(pipe)
        })
        .context("failed to load Topaz-StarLightPrecise restore pipeline")?;

    let backend = Arc::new(MlxRestoreBackend::new(Arc::clone(&executor), pipeline));
    let router_state = Arc::new(RestoreRouterState::new(
        Arc::clone(&base_state),
        defaults,
        backend,
    ));
    let router = build_restore_router(Arc::clone(&router_state), base_state);

    // Cancel active job immediately when shutdown is requested so child ffmpeg/ffprobe
    // processes terminate without waiting for HTTP drain first.
    let mut cancel_watch_rx = shutdown_rx.clone();
    let cancel_router_state = Arc::clone(&router_state);
    let cancel_watcher = tokio::spawn(async move {
        while !*cancel_watch_rx.borrow() {
            if cancel_watch_rx.changed().await.is_err() {
                break;
            }
        }
        cancel_router_state.cancel_active_job();
    });

    let serve_res = serve_worker_loopback_strict(&bind_host, port, router, shutdown_rx).await;
    cancel_watcher.abort();

    // Ensure active job cleanup finishes (up to 4s) so child ffmpeg/ffprobe processes
    // are killed/reaped and `.rumlx_tmp.*.mp4` is unlinked.
    router_state.cancel_active_job();
    if tokio::time::timeout(Duration::from_secs(4), router_state.wait_idle())
        .await
        .is_err()
    {
        tracing::warn!(
            "timed out waiting 4s for active restore job cleanup during graceful worker shutdown"
        );
    }

    serve_res.context("restore worker HTTP server terminated with error")?;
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
