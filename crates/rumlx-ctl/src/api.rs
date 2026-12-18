use std::io::SeekFrom;
use std::net::{IpAddr, SocketAddr};
use std::path::{Component, Path as FsPath, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::body::Body;
use axum::extract::{ConnectInfo, DefaultBodyLimit, Path, Query, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, Version, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post, put};
use axum::{Extension, Json, Router};
use bytes::Bytes;
use futures_util::Stream;
use rumlx_core::ModelKind;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio::net::TcpListener;
use tokio::sync::{oneshot, watch};
use tower_http::cors::CorsLayer;

use crate::MAX_BODY_LIMIT_BYTES;
use crate::assets::{index_handler, static_fallback_handler};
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

const ALLOWED_VIDEO_EXTENSIONS: &[&str] = &["mp4", "mov", "mkv", "avi", "webm", "m4v", "ts"];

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

    // Local filesystem bridge routes MUST NEVER mount `CorsLayer::permissive()`.
    let fs_router = Router::new()
        .route("/api/fs/pick-video", post(fs_pick_video_handler))
        .route("/api/fs/list", get(fs_list_handler))
        .route("/api/fs/video", get(fs_video_handler));

    let guard_state = LoopbackGuardState { expected_port };

    fs_router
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

    let app = build_ctl_router_with_port(Arc::clone(&supervisor), bound_port);
    let result = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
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

/* ==================== 1B Loopback & Same-Origin Guard ==================== */

pub(crate) fn local_only_response() -> Response {
    (
        StatusCode::FORBIDDEN,
        Json(json!({
            "error": "local_only",
            "message": "local video restore and filesystem routes only accept loopback connections (127.0.0.1 or ::1); please open http://127.0.0.1:9000 locally"
        })),
    )
        .into_response()
}

fn forbidden_origin_response() -> Response {
    (
        StatusCode::FORBIDDEN,
        Json(json!({
            "error": "forbidden_origin",
            "message": "request rejected by strict loopback Host/Origin/Sec-Fetch-Site policy"
        })),
    )
        .into_response()
}

fn bad_fs_request_response(code: &'static str, message: impl Into<String>) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({
            "error": code,
            "message": message.into(),
        })),
    )
        .into_response()
}

async fn loopback_restore_guard_middleware(
    State(guard): State<LoopbackGuardState>,
    mut req: Request,
    next: Next,
) -> Response {
    if !is_protected_restore_or_fs_path(req.uri().path()) {
        return next.run(req).await;
    }

    if let Err(resp) = validate_loopback_restore_request(&req, guard.expected_port) {
        return resp;
    }

    req.extensions_mut().insert(VerifiedLoopbackRestore);
    let mut resp = next.run(req).await;
    strip_cors_response_headers(resp.headers_mut());
    resp
}

fn strip_cors_response_headers(headers: &mut HeaderMap) {
    for name in [
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        header::ACCESS_CONTROL_ALLOW_CREDENTIALS,
        header::ACCESS_CONTROL_ALLOW_METHODS,
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        header::ACCESS_CONTROL_EXPOSE_HEADERS,
        header::ACCESS_CONTROL_MAX_AGE,
    ] {
        headers.remove(name);
    }
}

fn is_protected_restore_or_fs_path(raw_path: &str) -> bool {
    let mut segs = raw_path.split('/').filter(|s| !s.is_empty());
    let Some(raw_seg0) = segs.next() else {
        return false;
    };

    let Ok(seg0) = percent_decode_strict(raw_seg0) else {
        // Malformed percent-encoding in the first segment: fail closed.
        return true;
    };

    if seg0.eq_ignore_ascii_case("api") {
        let Some(raw_seg1) = segs.next() else {
            return false;
        };
        return match percent_decode_strict(raw_seg1) {
            Ok(seg1) => seg1.eq_ignore_ascii_case("fs"),
            // Fail closed on malformed `%` encoding under `/api/...`.
            Err(()) => true,
        };
    }

    if seg0.eq_ignore_ascii_case("proxy") {
        let Some(raw_seg1) = segs.next() else {
            return false;
        };
        return match percent_decode_strict(raw_seg1) {
            Ok(seg1) => matches!(ModelKind::from_str(&seg1), Ok(ModelKind::Restore)),
            // Fail closed on malformed UTF-8 / invalid `%` encoding under `/proxy/...`.
            Err(()) => true,
        };
    }

    false
}

fn percent_decode_strict(segment: &str) -> Result<String, ()> {
    let bytes = segment.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(());
            }
            let hi = hex_nibble(bytes[i + 1]).ok_or(())?;
            let lo = hex_nibble(bytes[i + 2]).ok_or(())?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| ())
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn is_loopback_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => {
            v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
    }
}

fn validate_loopback_restore_request(req: &Request, expected_port: u16) -> Result<(), Response> {
    // 1. Peer IP MUST come from `ConnectInfo<SocketAddr>` and be loopback (checked first).
    let Some(peer) = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ci| ci.0)
    else {
        return Err(local_only_response());
    };
    if !is_loopback_ip(peer.ip()) {
        return Err(local_only_response());
    }

    // 2. Validate `Host` (or HTTP/2 `:authority`), `Origin`, and `Sec-Fetch-Site`.
    if req.headers().contains_key(header::HOST) || req.version() != Version::HTTP_2 {
        validate_loopback_headers(req.headers(), expected_port)
    } else if let Some(auth) = req.uri().authority() {
        let mut headers = req.headers().clone();
        if let Ok(val) = HeaderValue::from_str(auth.as_str()) {
            headers.insert(header::HOST, val);
        }
        validate_loopback_headers(&headers, expected_port)
    } else {
        validate_loopback_headers(req.headers(), expected_port)
    }
}

fn validate_loopback_headers(headers: &HeaderMap, expected_port: u16) -> Result<(), Response> {
    let validated_port = validate_loopback_host_header(headers, expected_port)?;
    validate_loopback_origin_header(headers, validated_port)?;
    validate_sec_fetch_site_header(headers)?;
    Ok(())
}

fn validate_loopback_host_header(headers: &HeaderMap, expected_port: u16) -> Result<u16, Response> {
    let mut iter = headers.get_all(header::HOST).iter();
    let Some(host_val) = iter.next() else {
        return Err(forbidden_origin_response());
    };
    if iter.next().is_some() {
        return Err(forbidden_origin_response());
    }
    let host_str = host_val
        .to_str()
        .map_err(|_| forbidden_origin_response())?;
    let port = parse_loopback_authority_port(host_str).ok_or_else(forbidden_origin_response)?;
    if port != expected_port {
        return Err(forbidden_origin_response());
    }
    Ok(port)
}

fn validate_loopback_origin_header(
    headers: &HeaderMap,
    expected_port: u16,
) -> Result<(), Response> {
    let mut iter = headers.get_all(header::ORIGIN).iter();
    let Some(origin_val) = iter.next() else {
        return Ok(());
    };
    if iter.next().is_some() {
        return Err(forbidden_origin_response());
    }
    let origin_str = origin_val
        .to_str()
        .map_err(|_| forbidden_origin_response())?;
    if origin_str.is_empty() || origin_str.eq_ignore_ascii_case("null") {
        return Err(forbidden_origin_response());
    }
    let authority = origin_str
        .strip_prefix("http://")
        .ok_or_else(forbidden_origin_response)?;
    let port = parse_loopback_authority_port(authority).ok_or_else(forbidden_origin_response)?;
    if port != expected_port {
        return Err(forbidden_origin_response());
    }
    Ok(())
}

fn validate_sec_fetch_site_header(headers: &HeaderMap) -> Result<(), Response> {
    let mut iter = headers.get_all("sec-fetch-site").iter();
    let Some(val) = iter.next() else {
        return Ok(());
    };
    if iter.next().is_some() {
        return Err(forbidden_origin_response());
    }
    let s = val
        .to_str()
        .map_err(|_| forbidden_origin_response())?
        .trim();
    if s.eq_ignore_ascii_case("same-origin") || s.eq_ignore_ascii_case("none") {
        Ok(())
    } else {
        Err(forbidden_origin_response())
    }
}

fn parse_loopback_authority_port(authority: &str) -> Option<u16> {
    if authority.is_empty()
        || authority.bytes().any(|b| {
            b.is_ascii_whitespace()
                || b.is_ascii_control()
                || matches!(b, b'/' | b'?' | b'#' | b'@')
        })
    {
        return None;
    }

    if let Some(after_bracket) = authority.strip_prefix('[') {
        let (addr, rest) = after_bracket.split_once(']')?;
        if addr != "::1" {
            return None;
        }
        return parse_optional_port(rest);
    }

    if let Some((host, port_str)) = authority.split_once(':') {
        if port_str.contains(':') {
            return None;
        }
        if !is_allowed_loopback_hostname(host) {
            return None;
        }
        parse_strict_port(port_str)
    } else {
        if !is_allowed_loopback_hostname(authority) {
            return None;
        }
        Some(80)
    }
}

fn is_allowed_loopback_hostname(host: &str) -> bool {
    host == "127.0.0.1" || host.eq_ignore_ascii_case("localhost")
}

fn parse_optional_port(rest: &str) -> Option<u16> {
    if rest.is_empty() {
        Some(80)
    } else if let Some(port_str) = rest.strip_prefix(':') {
        parse_strict_port(port_str)
    } else {
        None
    }
}

fn parse_strict_port(port_str: &str) -> Option<u16> {
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    port_str.parse::<u16>().ok()
}

// ==================== Local Filesystem Bridge (`/api/fs/*`) ====================

#[derive(Debug, Default, Deserialize)]
struct FsListQuery {
    #[serde(default)]
    dir: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct FsVideoQuery {
    #[serde(default)]
    path: String,
}

#[derive(Debug, Serialize)]
struct FsListEntry {
    name: String,
    path: String,
    is_dir: bool,
    size_bytes: Option<u64>,
}

/// `POST /api/fs/pick-video` — invokes macOS Finder file picker via `osascript`.
async fn fs_pick_video_handler(verified: Option<Extension<VerifiedLoopbackRestore>>) -> Response {
    if verified.is_none() {
        return local_only_response();
    }

    let script =
        r#"POSIX path of (choose file of type {"public.movie"} with prompt "选择要修复的本地视频")"#;
    let output = tokio::process::Command::new("osascript")
        .arg("-e")
        .arg(script)
        .stdin(std::process::Stdio::null())
        .output()
        .await;

    match output {
        Err(err) => (
            StatusCode::CONFLICT,
            Json(json!({
                "error": "gui_unavailable",
                "message": format!("macOS Finder picker unavailable: {err}")
            })),
        )
            .into_response(),
        Ok(out) if out.status.success() => {
            let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if path.is_empty() {
                (StatusCode::OK, Json(json!({ "cancelled": true }))).into_response()
            } else {
                (StatusCode::OK, Json(json!({ "path": path }))).into_response()
            }
        }
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            let lower = stderr.to_ascii_lowercase();
            if is_gui_unavailable_stderr(&lower) {
                (
                    StatusCode::CONFLICT,
                    Json(json!({
                        "error": "gui_unavailable",
                        "message": if stderr.is_empty() {
                            "GUI Finder session is unavailable (headless environment)".to_string()
                        } else {
                            stderr
                        }
                    })),
                )
                    .into_response()
            } else if lower.contains("-128")
                || lower.contains("user canceled")
                || lower.contains("user cancelled")
                || out.status.code() == Some(1)
            {
                (StatusCode::OK, Json(json!({ "cancelled": true }))).into_response()
            } else {
                (
                    StatusCode::CONFLICT,
                    Json(json!({
                        "error": "gui_unavailable",
                        "message": if stderr.is_empty() {
                            format!("osascript exited with status {}", out.status)
                        } else {
                            stderr
                        }
                    })),
                )
                    .into_response()
            }
        }
    }
}

fn is_gui_unavailable_stderr(lower: &str) -> bool {
    lower.contains("no user interaction allowed")
        || lower.contains("-1713")
        || lower.contains("windowserver")
        || lower.contains("kcgerror")
        || lower.contains("connection invalid")
        || lower.contains("not allowed to send apple events")
        || lower.contains("-10810")
        || lower.contains("cannot connect")
        || lower.contains("no gui")
}

/// `GET /api/fs/list?dir=<path>` — lists subdirectories and allowed video files (skipping dotfiles).
async fn fs_list_handler(
    verified: Option<Extension<VerifiedLoopbackRestore>>,
    Query(query): Query<FsListQuery>,
) -> Response {
    if verified.is_none() {
        return local_only_response();
    }

    let requested_dir = match query.dir.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => {
            if contains_parent_dir_component(raw) {
                return bad_fs_request_response(
                    "invalid_path",
                    "directory path must not contain `..` segments",
                );
            }
            let p = FsPath::new(raw);
            if !p.is_absolute() {
                return bad_fs_request_response("invalid_path", "directory path must be absolute");
            }
            p.to_path_buf()
        }
        None => default_browse_dir(),
    };

    match tokio::fs::metadata(&requested_dir).await {
        Ok(m) if m.is_dir() => {}
        Ok(_) => {
            return bad_fs_request_response("invalid_path", "requested path is not a directory");
        }
        Err(err) => {
            return bad_fs_request_response(
                "invalid_path",
                format!("directory is inaccessible: {err}"),
            );
        }
    }

    let canonical_dir = match tokio::fs::canonicalize(&requested_dir).await {
        Ok(p) => p,
        Err(err) => {
            return bad_fs_request_response(
                "invalid_path",
                format!("failed to canonicalize directory: {err}"),
            );
        }
    };

    let mut read_dir = match tokio::fs::read_dir(&canonical_dir).await {
        Ok(rd) => rd,
        Err(err) => {
            return bad_fs_request_response(
                "invalid_path",
                format!("failed to read directory: {err}"),
            );
        }
    };

    let mut entries: Vec<FsListEntry> = Vec::new();
    while let Ok(Some(entry)) = read_dir.next_entry().await {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let path = entry.path();
        let Ok(entry_meta) = tokio::fs::metadata(&path).await else {
            continue;
        };
        if entry_meta.is_dir() {
            entries.push(FsListEntry {
                name,
                path: path.to_string_lossy().into_owned(),
                is_dir: true,
                size_bytes: None,
            });
        } else if entry_meta.is_file() && is_allowed_video_path(&path) {
            entries.push(FsListEntry {
                name,
                path: path.to_string_lossy().into_owned(),
                is_dir: false,
                size_bytes: Some(entry_meta.len()),
            });
        }
    }

    entries.sort_by(|a, b| {
        b.is_dir
            .cmp(&a.is_dir)
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
            .then_with(|| a.name.cmp(&b.name))
    });

    let parent = canonical_dir
        .parent()
        .map(|p| p.to_string_lossy().into_owned());

    Json(json!({
        "dir": canonical_dir.to_string_lossy(),
        "parent": parent,
        "entries": entries,
    }))
    .into_response()
}

fn default_browse_dir() -> PathBuf {
    let volumes = FsPath::new("/Volumes");
    if volumes.is_dir() {
        return volumes.to_path_buf();
    }
    if let Some(home) = std::env::var_os("HOME") {
        let p = PathBuf::from(home);
        if p.is_dir() {
            return p;
        }
    }
    PathBuf::from("/")
}

/// `GET /api/fs/video?path=<abs_path>` — streams an existing regular video file with HTTP `Range` (`206`).
async fn fs_video_handler(
    verified: Option<Extension<VerifiedLoopbackRestore>>,
    Query(query): Query<FsVideoQuery>,
    headers: HeaderMap,
) -> Response {
    if verified.is_none() {
        return local_only_response();
    }

    let raw_path = query.path.trim();
    if raw_path.is_empty() || contains_parent_dir_component(raw_path) {
        return bad_fs_request_response(
            "invalid_path",
            "video path must be non-empty and must not contain `..` segments",
        );
    }

    let path = FsPath::new(raw_path);
    if !path.is_absolute() {
        return bad_fs_request_response("invalid_path", "video path must be absolute");
    }
    if !is_allowed_video_path(path) {
        return bad_fs_request_response(
            "invalid_video_path",
            "only video files (.mp4, .mov, .mkv, .avi, .webm, .m4v, .ts) are allowed",
        );
    }

    let canonical = match tokio::fs::canonicalize(path).await {
        Ok(p) => p,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({
                    "error": "not_found",
                    "message": format!("video file not found: {raw_path}")
                })),
            )
                .into_response();
        }
        Err(err) => {
            return bad_fs_request_response(
                "invalid_path",
                format!("failed to resolve video path: {err}"),
            );
        }
    };

    // Re-check extension after symlink resolution to prevent `.mp4 -> /etc/passwd` bypasses.
    if !is_allowed_video_path(&canonical) {
        return bad_fs_request_response(
            "invalid_video_path",
            "resolved target does not have an allowed video file extension",
        );
    }

    let meta = match tokio::fs::metadata(&canonical).await {
        Ok(m) if m.is_file() => m,
        Ok(_) => {
            return bad_fs_request_response("invalid_video_path", "path is not a regular file");
        }
        Err(err) => {
            return bad_fs_request_response(
                "invalid_path",
                format!("failed to inspect video file: {err}"),
            );
        }
    };

    let file_len = meta.len();
    let content_type = video_content_type(&canonical);

    let mut file = match tokio::fs::File::open(&canonical).await {
        Ok(f) => f,
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "error": "io_error",
                    "message": format!("failed to open video file: {err}")
                })),
            )
                .into_response();
        }
    };

    if let Some(range_val) = headers.get(header::RANGE) {
        let range_str = match range_val.to_str() {
            Ok(s) => s,
            Err(_) => return range_not_satisfiable_response(file_len),
        };
        let Some((start, end)) = parse_byte_range(range_str, file_len) else {
            return range_not_satisfiable_response(file_len);
        };
        let chunk_len = end - start + 1;
        if let Err(err) = file.seek(SeekFrom::Start(start)).await {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "error": "io_error",
                    "message": format!("failed to seek video file: {err}")
                })),
            )
                .into_response();
        }

        let mut resp = Response::new(Body::from_stream(stream_file_range(file, chunk_len)));
        *resp.status_mut() = StatusCode::PARTIAL_CONTENT;
        let resp_headers = resp.headers_mut();
        resp_headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
        resp_headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
        resp_headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        if let Ok(cr) = HeaderValue::from_str(&format!("bytes {start}-{end}/{file_len}")) {
            resp_headers.insert(header::CONTENT_RANGE, cr);
        }
        if let Ok(cl) = HeaderValue::from_str(&chunk_len.to_string()) {
            resp_headers.insert(header::CONTENT_LENGTH, cl);
        }
        return resp;
    }

    let mut resp = Response::new(Body::from_stream(stream_file_range(file, file_len)));
    *resp.status_mut() = StatusCode::OK;
    let resp_headers = resp.headers_mut();
    resp_headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp_headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    resp_headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if let Ok(cl) = HeaderValue::from_str(&file_len.to_string()) {
        resp_headers.insert(header::CONTENT_LENGTH, cl);
    }
    resp
}

fn range_not_satisfiable_response(file_len: u64) -> Response {
    let mut resp = (
        StatusCode::RANGE_NOT_SATISFIABLE,
        Json(json!({
            "error": "range_not_satisfiable",
            "message": "requested byte range is not satisfiable"
        })),
    )
        .into_response();
    if let Ok(cr) = HeaderValue::from_str(&format!("bytes */{file_len}")) {
        resp.headers_mut().insert(header::CONTENT_RANGE, cr);
    }
    resp.headers_mut()
        .insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    resp
}

fn parse_byte_range(header_val: &str, file_len: u64) -> Option<(u64, u64)> {
    if file_len == 0 {
        return None;
    }
    let trimmed = header_val.trim();
    let Some(prefix) = trimmed.as_bytes().get(..6) else {
        return None;
    };
    if !prefix.eq_ignore_ascii_case(b"bytes=") {
        return None;
    }
    let spec = trimmed[6..].trim();
    if spec.is_empty() || spec.contains(',') {
        return None;
    }
    let (start_s, end_s) = spec.split_once('-')?;
    let start_s = start_s.trim();
    let end_s = end_s.trim();

    if start_s.is_empty() {
        let suffix = end_s.parse::<u64>().ok()?;
        if suffix == 0 {
            return None;
        }
        let start = file_len.saturating_sub(suffix);
        return Some((start, file_len - 1));
    }

    let start = start_s.parse::<u64>().ok()?;
    if start >= file_len {
        return None;
    }
    if end_s.is_empty() {
        return Some((start, file_len - 1));
    }
    let raw_end = end_s.parse::<u64>().ok()?;
    if start > raw_end {
        return None;
    }
    Some((start, raw_end.min(file_len - 1)))
}

fn stream_file_range(
    file: tokio::fs::File,
    remaining: u64,
) -> impl Stream<Item = Result<Bytes, std::io::Error>> {
    const CHUNK_SIZE: usize = 64 * 1024;
    futures_util::stream::try_unfold((file, remaining), |(mut file, rem)| async move {
        if rem == 0 {
            return Ok::<_, std::io::Error>(None);
        }
        let to_read = rem.min(CHUNK_SIZE as u64) as usize;
        let mut buf = vec![0u8; to_read];
        let n = file.read(&mut buf).await?;
        if n == 0 {
            return Ok(None);
        }
        buf.truncate(n);
        Ok(Some((Bytes::from(buf), (file, rem - n as u64))))
    })
}

fn contains_parent_dir_component(raw: &str) -> bool {
    if raw.contains('\0') {
        return true;
    }
    FsPath::new(raw)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
}

fn is_allowed_video_path(path: &FsPath) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            ALLOWED_VIDEO_EXTENSIONS
                .iter()
                .any(|allowed| ext.eq_ignore_ascii_case(allowed))
        })
}

fn video_content_type(path: &FsPath) -> &'static str {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "mp4" | "m4v" => "video/mp4",
        "mov" => "video/quicktime",
        "mkv" => "video/x-matroska",
        "avi" => "video/x-msvideo",
        "webm" => "video/webm",
        "ts" => "video/mp2t",
        _ => "application/octet-stream",
    }
}
