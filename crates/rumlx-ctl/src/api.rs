use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post, put};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::{oneshot, watch};
use tower_http::cors::CorsLayer;

use crate::MAX_BODY_LIMIT_BYTES;
use crate::assets::{index_handler, static_fallback_handler};
use crate::proxy::{proxy_handler, proxy_root_handler};
use crate::supervisor::{CtlError, Supervisor};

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
/// `DefaultBodyLimit::max(128 MiB)`, CORS, streaming `/proxy/{kind}/{*path}`, and embedded Web UI.
pub fn build_ctl_router(supervisor: Arc<Supervisor>) -> Router {
    Router::new()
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
        .layer(DefaultBodyLimit::max(MAX_BODY_LIMIT_BYTES))
        .layer(CorsLayer::permissive())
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

/// Serves the control plane on a pre-bound [`TcpListener`].
pub async fn serve_control_plane_on_listener(
    listener: TcpListener,
    supervisor: Arc<Supervisor>,
    shutdown_rx: Option<watch::Receiver<bool>>,
) -> Result<(), CtlError> {
    let addr = listener.local_addr().ok();
    tracing::info!(?addr, "rumlx control plane listening");

    let (graceful_tx, graceful_rx) = watch::channel(false);
    let (workers_done_tx, workers_done_rx) = oneshot::channel::<()>();
    let shutdown_triggered = Arc::new(AtomicBool::new(false));

    let sup_for_shutdown = Arc::clone(&supervisor);
    let triggered_for_task = Arc::clone(&shutdown_triggered);
    let signal_task = tokio::spawn(async move {
        shutdown_signal(shutdown_rx).await;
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

    let app = build_ctl_router(Arc::clone(&supervisor));
    let result = axum::serve(listener, app)
        .with_graceful_shutdown(wait_for_watch_true(graceful_rx))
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

async fn wait_for_watch_true(mut rx: watch::Receiver<bool>) {
    loop {
        if *rx.borrow_and_update() {
            return;
        }
        if rx.changed().await.is_err() {
            if *rx.borrow() {
                return;
            }
            std::future::pending::<()>().await;
        }
    }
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

/// Converts [`CtlError`] into a structured JSON HTTP error response with accurate status codes.
pub fn error_response(err: CtlError) -> Response {
    let (status, code) = match &err {
        CtlError::ModelNotFound(_) => (StatusCode::NOT_FOUND, "model_not_found"),
        CtlError::InvalidModelKind(_) => (StatusCode::BAD_REQUEST, "invalid_model_kind"),
        CtlError::InvalidRequest(_) => (StatusCode::BAD_REQUEST, "invalid_request"),
        CtlError::KindAlreadyActive { .. } => (StatusCode::CONFLICT, "kind_already_active"),
        CtlError::HardwareIncompatible(_) => {
            (StatusCode::UNPROCESSABLE_ENTITY, "hardware_incompatible")
        }
        CtlError::AdmissionDenied(_) => (StatusCode::INSUFFICIENT_STORAGE, "admission_denied"),
        CtlError::WorkerUnavailable { .. } => {
            (StatusCode::SERVICE_UNAVAILABLE, "worker_unavailable")
        }
        CtlError::WorkerCrashedOnStart { .. } => {
            (StatusCode::INTERNAL_SERVER_ERROR, "worker_crashed_on_start")
        }
        CtlError::Upstream(_) => (StatusCode::BAD_GATEWAY, "upstream_error"),
        CtlError::Spawn(_) | CtlError::Core(_) | CtlError::Io(_) => {
            (StatusCode::INTERNAL_SERVER_ERROR, "internal_error")
        }
    };

    (
        status,
        Json(json!({
            "error": {
                "message": err.to_string(),
                "code": code,
            }
        })),
    )
        .into_response()
}

async fn shutdown_signal(mut shutdown_rx: Option<watch::Receiver<bool>>) {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    let watch_wait = async move {
        if let Some(rx) = shutdown_rx.as_mut() {
            loop {
                if *rx.borrow_and_update() {
                    return;
                }
                if rx.changed().await.is_err() {
                    if *rx.borrow() {
                        return;
                    }
                    std::future::pending::<()>().await;
                }
            }
        } else {
            std::future::pending::<()>().await;
        }
    };

    tokio::select! {
        () = ctrl_c => {}
        () = terminate => {}
        () = watch_wait => {}
    }
}
