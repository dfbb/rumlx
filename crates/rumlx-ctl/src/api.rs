use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::extract::{DefaultBodyLimit, Path, Query, Request, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post, put};
use axum::{Json, Router};
use rumlx_server::{
    is_protected_restore_or_fs_path, shutdown_signal, strip_cors_response_headers,
    validate_http_loopback_request, wait_for_watch_shutdown,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::{oneshot, watch};
use tower_http::cors::CorsLayer;

use crate::MAX_BODY_LIMIT_BYTES;
use crate::assets::{index_handler, static_fallback_handler};
use crate::fs_bridge::fs_router;
use crate::proxy::{proxy_handler, proxy_root_handler};
use crate::supervisor::{CtlError, Supervisor};

/// Marker extension inserted ONLY by [`loopback_restore_guard_middleware`] after verifying
/// loopback peer IP, strict loopback `Host` (matching the bound control-plane port),
/// same-origin `Origin`, and `Sec-Fetch-Site`.
///
/// Checked in both `/api/fs/*` handlers and `proxy_dispatch` for `ModelKind::Restore` as
/// defense-in-depth against path-normalization or routing mismatches.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VerifiedLoopbackRestore;

#[derive(Debug, Clone, Copy)]
struct LoopbackGuardState {
    expected_port: u16,
}

#[derive(Debug, Default, Deserialize)]
struct StartModelRequest {
    #[serde(default)]
    params: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct LogsQuery {
    #[serde(default = "default_log_tail")]
    tail: usize,
}

fn default_log_tail() -> usize {
    200
}

/// Builds the complete `axum` 0.8 control-plane router with `{param}` / `{*path}` captures,
/// `DefaultBodyLimit::max(128 MiB)`, CORS for non-restore routes, loopback-only `/api/fs/*`
/// mounted outside `CorsLayer::permissive()`, an outermost loopback/`Host`/`Origin`/`Sec-Fetch-Site`
/// guard protecting `/api/fs*` and `/proxy/<restore-variant>*`, streaming reverse proxy, and
/// embedded Web UI.
///
/// Uses `supervisor.config().serve_port` as the expected `Host`/`Origin` port. When binding an
/// ephemeral listener (`:0`), prefer [`build_ctl_router_with_port`] with `listener.local_addr()?.port()`.
pub fn build_ctl_router(supervisor: Arc<Supervisor>) -> Router {
    let expected_port = supervisor.config().serve_port;
    build_ctl_router_with_port(supervisor, expected_port)
}

/// Builds the control-plane router with an explicit `expected_port` for strict loopback
/// `Host` and `Origin` validation on `/api/fs/*` and `/proxy/restore*`.
pub fn build_ctl_router_with_port(supervisor: Arc<Supervisor>, expected_port: u16) -> Router {
    let public_router = Router::new()
        .route("/", get(index_handler))
        .route("/api/system", get(system_handler))
        .route("/api/models", get(list_models_handler))
        .route("/api/models/rescan", post(rescan_models_handler))
        .route("/api/models/{id}/start", post(start_model_handler))
        .route("/api/models/{id}/stop", post(stop_model_handler))
        .route("/api/models/{id}/params", put(update_params_handler))
        .route("/api/models/{id}/logs", get(model_logs_handler))
        .route("/proxy/{kind}", any(proxy_root_handler))
        .route("/proxy/{kind}/{*path}", any(proxy_handler))
        .fallback(static_fallback_handler)
        .with_state(supervisor)
        .layer(CorsLayer::permissive());

    let guard_state = LoopbackGuardState { expected_port };

    // Local filesystem bridge routes MUST NEVER mount `CorsLayer::permissive()`.
    fs_router()
        .merge(public_router)
        .layer(DefaultBodyLimit::max(MAX_BODY_LIMIT_BYTES))
        .layer(middleware::from_fn_with_state(
            guard_state,
            loopback_restore_guard_middleware,
        ))
}

/// Binds `(host, port)` and serves the control plane until `shutdown_rx` receives `true`
/// or the process receives `SIGINT` / `SIGTERM`, stopping all active workers gracefully on exit.
pub async fn serve_control_plane(
    host: &str,
    port: u16,
    supervisor: Arc<Supervisor>,
    shutdown_rx: Option<watch::Receiver<bool>>,
) -> Result<(), CtlError> {
    let listener = TcpListener::bind((host, port)).await?;
    serve_control_plane_on_listener(listener, supervisor, shutdown_rx).await
}

/// Serves the control plane on a pre-bound [`TcpListener`] with `ConnectInfo<SocketAddr>`
/// injected for loopback verification on `/api/fs/*` and `/proxy/restore*`.
pub async fn serve_control_plane_on_listener(
    listener: TcpListener,
    supervisor: Arc<Supervisor>,
    shutdown_rx: Option<watch::Receiver<bool>>,
) -> Result<(), CtlError> {
    let local_addr = listener.local_addr().map_err(CtlError::Io)?;
    let bound_port = local_addr.port();
    tracing::info!(addr = ?local_addr, "rumlx control plane listening");

    let (graceful_tx, graceful_rx) = watch::channel(false);
    let (workers_done_tx, workers_done_rx) = oneshot::channel::<()>();
    let shutdown_triggered = Arc::new(AtomicBool::new(false));

    let sup_for_shutdown = Arc::clone(&supervisor);
    let triggered_for_task = Arc::clone(&shutdown_triggered);
    let signal_task = tokio::spawn(async move {
        let rx = match shutdown_rx {
            Some(rx) => rx,
            None => {
                let (_tx, rx) = watch::channel(false);
                rx
            }
        };
        shutdown_signal(rx).await;
        triggered_for_task.store(true, Ordering::SeqCst);
        tracing::info!(
            "control plane shutting down; cancelling active proxy streams and stopping all workers concurrently"
        );
        // 1. Immediately broadcast cancellation to all active reverse-proxy streams (e.g. SSE).
        sup_for_shutdown.trigger_shutdown();
        // 2. Wake Axum graceful shutdown immediately.
        let _ = graceful_tx.send(true);
        // 3. Concurrently stop all active workers without waiting for HTTP drain first.
        sup_for_shutdown.shutdown_all().await;
        let _ = workers_done_tx.send(());
    });

    let app = build_ctl_router_with_port(Arc::clone(&supervisor), bound_port);
    let result = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(wait_for_watch_shutdown(graceful_rx))
    .await
    .map_err(CtlError::Io);

    if shutdown_triggered.load(Ordering::SeqCst) {
        let _ = workers_done_rx.await;
    } else {
        signal_task.abort();
        supervisor.trigger_shutdown();
        supervisor.shutdown_all().await;
    }

    result
}

async fn system_handler(State(sup): State<Arc<Supervisor>>) -> Json<crate::supervisor::SystemInfo> {
    Json(sup.system_info())
}

async fn list_models_handler(State(sup): State<Arc<Supervisor>>) -> Json<Value> {
    let models = sup.list_models();
    Json(json!({ "models": models }))
}

async fn rescan_models_handler(State(sup): State<Arc<Supervisor>>) -> Response {
    match sup.rescan_models() {
        Ok(models) => Json(json!({ "models": models })).into_response(),
        Err(err) => error_response(err),
    }
}

async fn start_model_handler(
    State(sup): State<Arc<Supervisor>>,
    Path(id): Path<String>,
    body: Option<Json<StartModelRequest>>,
) -> Response {
    let params_override = body.and_then(|Json(req)| req.params);
    match sup.start_model(&id, params_override).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => error_response(err),
    }
}

async fn stop_model_handler(
    State(sup): State<Arc<Supervisor>>,
    Path(id): Path<String>,
) -> Response {
    match sup.stop_model(&id).await {
        Ok(status) => Json(json!({ "id": id, "status": status })).into_response(),
        Err(err) => error_response(err),
    }
}

async fn update_params_handler(
    State(sup): State<Arc<Supervisor>>,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    // Support either direct `{ "max_context": 16384 }` or wrapped `{ "params": { ... } }`.
    let params = match body {
        Value::Object(mut map)
            if map.len() == 1 && map.get("params").is_some_and(Value::is_object) =>
        {
            map.remove("params").unwrap_or_else(|| json!({}))
        }
        other => other,
    };

    match sup.update_model_params(&id, params) {
        Ok(model) => Json(model).into_response(),
        Err(err) => error_response(err),
    }
}

async fn model_logs_handler(
    State(sup): State<Arc<Supervisor>>,
    Path(id): Path<String>,
    Query(query): Query<LogsQuery>,
) -> Response {
    let tail = query.tail.clamp(1, 2000);
    match sup.model_logs(&id, tail) {
        Ok(resp) => Json(resp).into_response(),
        Err(err) => error_response(err),
    }
}

/// Converts [`CtlError`] into a canonical JSON HTTP error response with accurate status codes.
pub fn error_response(err: CtlError) -> Response {
    let (status, error_type, code) = match &err {
        CtlError::ModelNotFound(_) => {
            (StatusCode::NOT_FOUND, "invalid_request_error", "model_not_found")
        }
        CtlError::InvalidModelKind(_) => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_model_kind",
        ),
        CtlError::InvalidRequest(_) => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
        ),
        CtlError::KindAlreadyActive { .. } => {
            (StatusCode::CONFLICT, "conflict_error", "kind_already_active")
        }
        CtlError::HardwareIncompatible(_) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_request_error",
            "hardware_incompatible",
        ),
        CtlError::AdmissionDenied(_) => (
            StatusCode::INSUFFICIENT_STORAGE,
            "server_error",
            "admission_denied",
        ),
        CtlError::WorkerUnavailable { .. } => (
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "worker_unavailable",
        ),
        CtlError::WorkerCrashedOnStart { .. } => (
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "worker_crashed_on_start",
        ),
        CtlError::Upstream(_) => (StatusCode::BAD_GATEWAY, "server_error", "upstream_error"),
        CtlError::Spawn(_) | CtlError::Core(_) | CtlError::Io(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "internal_error",
        ),
    };

    rumlx_server::openai_error_response(status, error_type, Some(code), err.to_string())
}

/* ==================== 1B Loopback & Same-Origin Guard ==================== */

async fn loopback_restore_guard_middleware(
    State(guard): State<LoopbackGuardState>,
    mut req: Request,
    next: Next,
) -> Response {
    if !is_protected_restore_or_fs_path(req.uri().path()) {
        return next.run(req).await;
    }

    if let Err(rejection) = validate_http_loopback_request(&req, guard.expected_port) {
        return rejection.into_response_for_port(guard.expected_port);
    }

    req.extensions_mut().insert(VerifiedLoopbackRestore);
    let mut resp = next.run(req).await;
    strip_cors_response_headers(resp.headers_mut());
    resp
}
