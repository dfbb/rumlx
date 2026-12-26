use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::routing::{get, post};
use axum::{Json, Router};
use parking_lot::RwLock;
use rumlx_core::{
    EngineStats, ModelEntry, ModelGraphSpec, ProgressSnapshot, TraceRegistry, TraceSnapshot,
};
use serde_json::{Value, json};

use crate::sse::trace_stream_handler;

/// Callback invoked whenever `WorkerServerState::request_cancel()` / `POST /api/cancel` fires.
pub type CancelHook = Arc<dyn Fn() + Send + Sync>;

/// Shared state mounted on every modality worker's base HTTP router.
pub struct WorkerServerState {
    pub entry: ModelEntry,
    pub stats: Arc<RwLock<EngineStats>>,
    pub progress: Arc<RwLock<ProgressSnapshot>>,
    pub cancel_flag: Arc<AtomicBool>,
    cancel_hooks: Arc<RwLock<Vec<CancelHook>>>,
    pub trace: Arc<TraceRegistry>,
    pub sse_subscribers: Arc<AtomicUsize>,
}

impl WorkerServerState {
    /// Creates a new worker server state initialized with idle progress,
    /// zeroed stats tagged with `entry.id` / `entry.kind`, and zero SSE subscribers.
    pub fn new(entry: ModelEntry, trace: Arc<TraceRegistry>) -> Self {
        let stats = EngineStats {
            model_id: entry.id.clone(),
            kind: Some(entry.kind),
            ..Default::default()
        };
        Self {
            entry,
            stats: Arc::new(RwLock::new(stats)),
            progress: Arc::new(RwLock::new(ProgressSnapshot::idle())),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            cancel_hooks: Arc::new(RwLock::new(Vec::new())),
            trace,
            sse_subscribers: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Returns a cloned [`EngineStats`] snapshot, ensuring `model_id` and `kind`
    /// default to `self.entry` if left empty.
    pub fn stats_snapshot(&self) -> EngineStats {
        let mut snap = self.stats.read().clone();
        if snap.model_id.is_empty() {
            snap.model_id = self.entry.id.clone();
        }
        if snap.kind.is_none() {
            snap.kind = Some(self.entry.kind);
        }
        snap
    }

    /// Mutates runtime [`EngineStats`] under a short write lock.
    pub fn update_stats<F>(&self, f: F)
    where
        F: FnOnce(&mut EngineStats),
    {
        let mut guard = self.stats.write();
        f(&mut guard);
    }

    /// Returns the latest [`ProgressSnapshot`].
    pub fn progress_snapshot(&self) -> ProgressSnapshot {
        self.progress.read().clone()
    }

    /// Replaces the current [`ProgressSnapshot`].
    pub fn set_progress(&self, snapshot: ProgressSnapshot) {
        *self.progress.write() = snapshot;
    }

    /// Returns whether cancellation has been requested via `POST /api/cancel`.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::Acquire)
    }

    /// Registers a callback invoked on every [`Self::request_cancel`] (`POST /api/cancel`).
    ///
    /// Multi-request workers (such as `rumlx-llm`) register a hook that cancels only
    /// currently in-flight per-request tokens without poisoning future submissions.
    pub fn register_cancel_hook(&self, hook: CancelHook) {
        self.cancel_hooks.write().push(hook);
    }

    /// Sets the cancellation flag to `true` and invokes all registered cancel hooks.
    #[inline]
    pub fn request_cancel(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
        let hooks: Vec<CancelHook> = self.cancel_hooks.read().clone();
        for hook in hooks {
            hook();
        }
    }

    /// Clears the cancellation flag before starting a new request.
    #[inline]
    pub fn reset_cancel(&self) {
        self.cancel_flag.store(false, Ordering::SeqCst);
    }

    /// Returns the active `/api/trace/stream` SSE subscriber count.
    #[inline]
    pub fn sse_subscriber_count(&self) -> usize {
        self.sse_subscribers.load(Ordering::Acquire)
    }
}

/// Panic-safe RAII guard tracking an in-flight Modality Worker slot/request.
///
/// Increments `requests_active` on acquisition. On drop (including early return or panic),
/// decrements `requests_active` and optionally resets [`ProgressSnapshot::idle()`] **before**
/// releasing the owned `_slot` permit/lock so idle observers never see a stale active count.
pub struct ActiveSlotGuard<T = ()> {
    base: Arc<WorkerServerState>,
    reset_progress_on_drop: bool,
    _slot: T,
}

impl<T> ActiveSlotGuard<T> {
    /// Acquires the active-request counter alongside an optional owned slot lock/permit `slot`.
    pub fn acquire(base: Arc<WorkerServerState>, slot: T, reset_progress_on_drop: bool) -> Self {
        base.update_stats(|s| {
            s.requests_active = s.requests_active.saturating_add(1);
        });
        Self {
            base,
            reset_progress_on_drop,
            _slot: slot,
        }
    }
}

impl<T> Drop for ActiveSlotGuard<T> {
    fn drop(&mut self) {
        self.base.update_stats(|s| {
            s.requests_active = s.requests_active.saturating_sub(1);
        });
        if self.reset_progress_on_drop {
            self.base.set_progress(ProgressSnapshot::idle());
        }
    }
}

/// Builds the shared worker observability & control router (`axum` 0.8).
///
/// Mounted endpoints:
/// - `GET /health`
/// - `GET /v1/models` (OpenAI-compatible list including `capabilities`)
/// - `GET /api/stats`
/// - `GET /api/progress`
/// - `POST /api/cancel`
/// - `GET /api/graph`
/// - `GET /api/trace`
/// - `GET /api/trace/stream` (4 Hz SSE toggling expert tracing while subscribers > 0)
/// - `POST /api/trace/reset`
pub fn build_base_router(state: Arc<WorkerServerState>) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/api/stats", get(stats_handler))
        .route("/api/progress", get(progress_handler))
        .route("/api/cancel", post(cancel_handler))
        .route("/api/graph", get(graph_handler))
        .route("/api/trace", get(trace_handler))
        .route("/api/trace/stream", get(trace_stream_handler))
        .route("/api/trace/reset", post(trace_reset_handler))
        .with_state(state)
}

fn process_started_unix_secs() -> u64 {
    static STARTED: OnceLock<u64> = OnceLock::new();
    *STARTED.get_or_init(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    })
}

async fn health_handler(State(state): State<Arc<WorkerServerState>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "model_id": state.entry.id,
        "model_name": state.entry.name,
        "kind": state.entry.kind,
        "arch": state.entry.arch,
        "pid": std::process::id(),
        "sse_subscribers": state.sse_subscribers.load(Ordering::Relaxed),
    }))
}

async fn models_handler(State(state): State<Arc<WorkerServerState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [
            {
                "id": state.entry.id,
                "object": "model",
                "created": process_started_unix_secs(),
                "owned_by": "rumlx",
                "name": state.entry.name,
                "kind": state.entry.kind,
                "arch": state.entry.arch,
                "capabilities": state.entry.capabilities,
            }
        ]
    }))
}

async fn stats_handler(State(state): State<Arc<WorkerServerState>>) -> Json<EngineStats> {
    Json(state.stats_snapshot())
}

async fn progress_handler(State(state): State<Arc<WorkerServerState>>) -> Json<ProgressSnapshot> {
    Json(state.progress_snapshot())
}

async fn cancel_handler(State(state): State<Arc<WorkerServerState>>) -> Json<Value> {
    state.request_cancel();
    Json(json!({
        "cancelled": true,
    }))
}

async fn graph_handler(State(state): State<Arc<WorkerServerState>>) -> Json<ModelGraphSpec> {
    Json(state.trace.spec().clone())
}

async fn trace_handler(State(state): State<Arc<WorkerServerState>>) -> Json<TraceSnapshot> {
    Json(state.trace.snapshot())
}

async fn trace_reset_handler(State(state): State<Arc<WorkerServerState>>) -> Json<TraceSnapshot> {
    state.trace.reset();
    Json(state.trace.snapshot())
}
