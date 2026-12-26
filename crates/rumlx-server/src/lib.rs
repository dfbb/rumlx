//! Shared worker HTTP server base, 4 Hz SSE trace streaming, and parent-death watchdog.

pub mod routes;
pub mod sse;
pub mod watchdog;

pub use parking_lot::RwLock;
pub use routes::{ActiveSlotGuard, WorkerServerState, build_base_router};
pub use sse::{SseSubscriberGuard, TRACE_STREAM_HZ, TRACE_STREAM_INTERVAL, TraceStreamEvent};
pub use watchdog::{ParentWatchdogExit, spawn_parent_watchdog, spawn_parent_watchdog_owned};

use std::net::{IpAddr, SocketAddr};
use std::str::FromStr;

use axum::extract::{ConnectInfo, DefaultBodyLimit, Request};
use axum::http::{HeaderMap, StatusCode, Version, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json, Router};
use rumlx_core::ModelKind;
use thiserror::Error;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tower_http::cors::CorsLayer;

/// Unified launch configuration passed to every Modality Worker entrypoint (`run_worker`).
#[derive(Debug, Clone)]
pub struct WorkerLaunchConfig {
    pub entry: rumlx_core::ModelEntry,
    pub effective_params: serde_json::Value,
    pub host: String,
    pub port: u16,
    pub memory_cap_bytes: u64,
    pub metal_wired_cap_bytes: u64,
    pub data_dir: std::path::PathBuf,
    pub shutdown_rx: tokio::sync::watch::Receiver<bool>,
}

/// Standard OpenAI-compatible nested JSON error envelope (`{"error": {"message", "type", "code"}}`)
/// shared across all OpenAI modality endpoints, loopback guard rejections, `/api/fs/*`, and control-plane APIs.
pub fn openai_error_response(
    status: StatusCode,
    error_type: &str,
    code: Option<&str>,
    message: impl Into<String>,
) -> Response {
    let message = message.into();
    let body = match code {
        Some(c) => serde_json::json!({
            "error": {
                "message": message,
                "type": error_type,
                "code": c,
            }
        }),
        None => serde_json::json!({
            "error": {
                "message": message,
                "type": error_type,
            }
        }),
    };
    (status, Json(body)).into_response()
}

/// Maximum request body size (128 MiB) applied to every worker's merged router
/// so large audio, image, and video uploads bypass Axum's default 2 MiB limit.
pub const MAX_BODY_LIMIT_BYTES: usize = 128 * 1024 * 1024;

/// Internal shutdown broadcast token injected into worker routers so long-lived
/// SSE streams (`/api/trace/stream`) terminate cleanly on graceful shutdown.
#[derive(Clone)]
pub(crate) struct ShutdownToken(pub(crate) watch::Receiver<bool>);

/// Errors returned by `rumlx-server` lifecycle functions.
#[derive(Debug, Error)]
pub enum ServerError {
    #[error("failed to bind TCP listener on `{addr}`: {source}")]
    Bind {
        addr: String,
        #[source]
        source: std::io::Error,
    },

    #[error("strict loopback server refuses to bind non-loopback address `{0}` (only 127.0.0.1 or ::1 allowed)")]
    NonLoopbackBind(String),

    #[error("HTTP server error: {0}")]
    Serve(#[from] std::io::Error),

    #[error("watchdog error: {0}")]
    Watchdog(String),

    #[error("core error: {0}")]
    Core(#[from] rumlx_core::CoreError),
}

/// Applies shared worker middleware layers (`DefaultBodyLimit::max(128 MiB)` and CORS)
/// onto a finalized, merged worker [`Router`].
pub fn apply_worker_layers(router: Router) -> Router {
    router
        .layer(DefaultBodyLimit::max(MAX_BODY_LIMIT_BYTES))
        .layer(CorsLayer::permissive())
}

/// Binds `host:port`, mounts shared body-limit (128 MiB) and CORS layers on the
/// final merged `router`, and serves HTTP until either `shutdown_rx` receives `true`
/// or the process receives `SIGTERM` / `SIGINT`.
pub async fn serve_worker(
    host: &str,
    port: u16,
    router: Router,
    shutdown_rx: watch::Receiver<bool>,
) -> Result<(), ServerError> {
    let listener = TcpListener::bind((host, port))
        .await
        .map_err(|source| ServerError::Bind {
            addr: format!("{host}:{port}"),
            source,
        })?;
    serve_worker_on_listener(listener, router, shutdown_rx).await
}

/// Serves a finalized worker [`Router`] on an already-bound [`TcpListener`] with
/// 128 MiB body limit, CORS, and coordinated SIGTERM/SIGINT + watchdog shutdown.
pub async fn serve_worker_on_listener(
    listener: TcpListener,
    router: Router,
    shutdown_rx: watch::Receiver<bool>,
) -> Result<(), ServerError> {
    let local_addr = listener.local_addr().ok();
    tracing::info!(?local_addr, "worker HTTP server listening");

    let (graceful_tx, graceful_rx) = watch::channel(*shutdown_rx.borrow());
    let server_shutdown_rx = graceful_rx.clone();

    let relay = tokio::spawn(async move {
        shutdown_signal(shutdown_rx).await;
        let _ = graceful_tx.send(true);
    });

    let app = apply_worker_layers(router).layer(Extension(ShutdownToken(graceful_rx)));

    let result = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            wait_for_watch_shutdown(server_shutdown_rx).await;
        })
        .await
        .map_err(ServerError::Serve);

    relay.abort();
    result
}

/// Structured rejection reasons for the strict loopback / same-origin guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopbackRejection {
    /// Missing `ConnectInfo<SocketAddr>` or non-loopback peer IP (`403 {"error":"local_only"}`).
    LocalOnly,
    /// Invalid/DNS-rebinding `Host`, cross-origin/null `Origin`, or disallowed `Sec-Fetch-Site`
    /// (`403 {"error":"forbidden_origin"}`).
    ForbiddenOrigin,
}

impl LoopbackRejection {
    pub const fn error_code(self) -> &'static str {
        match self {
            Self::LocalOnly => "local_only",
            Self::ForbiddenOrigin => "forbidden_origin",
        }
    }

    pub const fn default_message(self) -> &'static str {
        match self {
            Self::LocalOnly => {
                "endpoint only accepts local loopback connections (127.0.0.1 or ::1)"
            }
            Self::ForbiddenOrigin => {
                "request rejected by strict loopback Host/Origin/Sec-Fetch-Site policy"
            }
        }
    }

    pub fn into_response(self) -> Response {
        openai_error_response(
            StatusCode::FORBIDDEN,
            "invalid_request_error",
            Some(self.error_code()),
            self.default_message(),
        )
    }

    /// Formats the rejection with the actual bound `expected_port` interpolated for local-only
    /// user guidance (avoiding hardcoded `:9000` messages).
    pub fn into_response_for_port(self, expected_port: u16) -> Response {
        match self {
            Self::LocalOnly => openai_error_response(
                StatusCode::FORBIDDEN,
                "invalid_request_error",
                Some(self.error_code()),
                format!(
                    "local video restore and filesystem routes only accept loopback connections (127.0.0.1 or ::1); please open http://127.0.0.1:{expected_port} locally"
                ),
            ),
            Self::ForbiddenOrigin => self.into_response(),
        }
    }
}

/// Removes all CORS response headers so loopback-only routes never advertise cross-origin access.
pub fn strip_cors_response_headers(headers: &mut HeaderMap) {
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

/// Strictly percent-decodes a single URL path segment, failing closed on malformed `%XX`
/// sequences or invalid UTF-8.
pub fn percent_decode_strict(segment: &str) -> Result<String, ()> {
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

/// Returns `true` if `raw_path` targets a local-only filesystem (`/api/fs/*`) or video
/// restoration proxy (`/proxy/restore/*`, `/proxy/video_restore/*`) route, failing closed
/// on malformed percent-encoding.
pub fn is_protected_restore_or_fs_path(raw_path: &str) -> bool {
    let mut segs = raw_path.split('/').filter(|s| !s.is_empty());
    let Some(raw_seg0) = segs.next() else {
        return false;
    };

    let Ok(seg0) = percent_decode_strict(raw_seg0) else {
        return true;
    };

    if seg0.eq_ignore_ascii_case("api") {
        let Some(raw_seg1) = segs.next() else {
            return false;
        };
        return match percent_decode_strict(raw_seg1) {
            Ok(seg1) => seg1.eq_ignore_ascii_case("fs"),
            Err(()) => true,
        };
    }

    if seg0.eq_ignore_ascii_case("proxy") {
        let Some(raw_seg1) = segs.next() else {
            return false;
        };
        return match percent_decode_strict(raw_seg1) {
            Ok(seg1) => matches!(ModelKind::from_str(&seg1), Ok(ModelKind::Restore)),
            Err(()) => true,
        };
    }

    false
}

/// Returns `true` iff `host` is an explicit loopback bind address (`127.0.0.1` or `::1`).
pub fn is_loopback_bind_host(host: &str) -> bool {
    matches!(host.trim(), "127.0.0.1" | "::1")
}

/// Returns `true` iff `ip` is a loopback address (`127.0.0.0/8`, `::1`, or IPv4-mapped loopback).
pub fn is_loopback_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => {
            v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
    }
}

/// Parses a `Host` or `Origin` authority (`127.0.0.1[:port]`, `localhost[:port]`, or
/// `[::1][:port]`) and returns the parsed port (defaulting to `80` when omitted).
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

/// Validates the `Host` header against DNS rebinding:
/// hostname must be `127.0.0.1`, `localhost`, or `[::1]` and port must equal `expected_port`
/// (never compared against client ephemeral `peer.port()`).
pub fn validate_loopback_host_header(
    headers: &HeaderMap,
    expected_port: u16,
) -> Result<u16, LoopbackRejection> {
    let mut host_iter = headers.get_all(header::HOST).iter();
    let Some(host_val) = host_iter.next() else {
        return Err(LoopbackRejection::ForbiddenOrigin);
    };
    if host_iter.next().is_some() {
        return Err(LoopbackRejection::ForbiddenOrigin);
    }
    let host_str = host_val
        .to_str()
        .map_err(|_| LoopbackRejection::ForbiddenOrigin)?;
    let port =
        parse_loopback_authority_port(host_str).ok_or(LoopbackRejection::ForbiddenOrigin)?;
    if port != expected_port {
        return Err(LoopbackRejection::ForbiddenOrigin);
    }
    Ok(port)
}

/// Validates an optional `Origin` header: when present, rejects `"null"`, non-`http://` schemes,
/// non-loopback hosts, paths/userinfo, duplicate `Origin` headers, or port mismatches.
pub fn validate_loopback_origin_header(
    headers: &HeaderMap,
    expected_port: u16,
) -> Result<(), LoopbackRejection> {
    let mut origin_iter = headers.get_all(header::ORIGIN).iter();
    let Some(origin_val) = origin_iter.next() else {
        return Ok(());
    };
    if origin_iter.next().is_some() {
        return Err(LoopbackRejection::ForbiddenOrigin);
    }
    let origin_str = origin_val
        .to_str()
        .map_err(|_| LoopbackRejection::ForbiddenOrigin)?;
    if origin_str.is_empty() || origin_str.eq_ignore_ascii_case("null") {
        return Err(LoopbackRejection::ForbiddenOrigin);
    }
    let authority = origin_str
        .strip_prefix("http://")
        .ok_or(LoopbackRejection::ForbiddenOrigin)?;
    let port =
        parse_loopback_authority_port(authority).ok_or(LoopbackRejection::ForbiddenOrigin)?;
    if port != expected_port {
        return Err(LoopbackRejection::ForbiddenOrigin);
    }
    Ok(())
}

/// Validates an optional `Sec-Fetch-Site` header: when present, allows ONLY `same-origin` or `none`.
pub fn validate_sec_fetch_site_header(headers: &HeaderMap) -> Result<(), LoopbackRejection> {
    let mut iter = headers.get_all("sec-fetch-site").iter();
    let Some(val) = iter.next() else {
        return Ok(());
    };
    if iter.next().is_some() {
        return Err(LoopbackRejection::ForbiddenOrigin);
    }
    let s = val
        .to_str()
        .map_err(|_| LoopbackRejection::ForbiddenOrigin)?
        .trim();
    if s.eq_ignore_ascii_case("same-origin") || s.eq_ignore_ascii_case("none") {
        Ok(())
    } else {
        Err(LoopbackRejection::ForbiddenOrigin)
    }
}

/// Full fail-closed validation of peer loopback IP, `Host` (matching `expected_port`),
/// `Origin`, and `Sec-Fetch-Site`.
///
/// Peer IP is checked first so missing `ConnectInfo` or non-loopback peers always receive
/// `LoopbackRejection::LocalOnly` (`403 {"error":"local_only"}`).
pub fn validate_loopback_request(
    peer_addr: Option<SocketAddr>,
    headers: &HeaderMap,
    expected_port: u16,
) -> Result<(), LoopbackRejection> {
    let peer = peer_addr.ok_or(LoopbackRejection::LocalOnly)?;
    if !is_loopback_ip(peer.ip()) {
        return Err(LoopbackRejection::LocalOnly);
    }
    let validated_port = validate_loopback_host_header(headers, expected_port)?;
    validate_loopback_origin_header(headers, validated_port)?;
    validate_sec_fetch_site_header(headers)?;
    Ok(())
}

/// Full fail-closed validation of an incoming Axum [`Request`]: extracts `ConnectInfo<SocketAddr>`,
/// synthesizes `Host` from HTTP/2 `:authority` when `Host` is absent, and enforces loopback peer IP,
/// `Host` (matching `expected_port`), `Origin`, and `Sec-Fetch-Site`.
pub fn validate_http_loopback_request(
    req: &Request,
    expected_port: u16,
) -> Result<(), LoopbackRejection> {
    let peer_addr = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ci| ci.0);

    // For HTTP/2 requests where `:authority` is populated instead of a `Host` header, synthesize
    // a header map view only when `Host` is absent and HTTP/2 authority is present.
    if req.headers().contains_key(header::HOST) || req.version() != Version::HTTP_2 {
        validate_loopback_request(peer_addr, req.headers(), expected_port)
    } else if let Some(auth) = req.uri().authority() {
        let mut headers = req.headers().clone();
        if let Ok(val) = axum::http::HeaderValue::from_str(auth.as_str()) {
            headers.insert(header::HOST, val);
        }
        validate_loopback_request(peer_addr, &headers, expected_port)
    } else {
        validate_loopback_request(peer_addr, req.headers(), expected_port)
    }
}

async fn strict_loopback_middleware(bound_port: u16, req: Request, next: Next) -> Response {
    if let Err(rejection) = validate_http_loopback_request(&req, bound_port) {
        return rejection.into_response();
    }

    next.run(req).await
}

/// Applies strict loopback-only layers (`DefaultBodyLimit::max(128 MiB)` + outer loopback,
/// `Host`, `Origin`, and `Sec-Fetch-Site` guard) WITHOUT `CorsLayer::permissive()`.
pub fn apply_strict_loopback_layers(router: Router, bound_port: u16) -> Router {
    router
        .layer(DefaultBodyLimit::max(MAX_BODY_LIMIT_BYTES))
        .layer(middleware::from_fn(move |req, next| {
            strict_loopback_middleware(bound_port, req, next)
        }))
}

/// Binds strictly on a loopback address (`127.0.0.1` or `::1`), omits `CorsLayer::permissive()`,
/// enforces loopback peer IP + `Host` (bound port) + `Origin` + `Sec-Fetch-Site` across the
/// entire router (including `/api/cancel`), and serves with `ConnectInfo<SocketAddr>`.
pub async fn serve_worker_loopback_strict(
    host: &str,
    port: u16,
    router: Router,
    shutdown_rx: watch::Receiver<bool>,
) -> Result<(), ServerError> {
    let trimmed = host.trim();
    if !is_loopback_bind_host(trimmed) {
        return Err(ServerError::NonLoopbackBind(host.to_string()));
    }
    let listener = TcpListener::bind((trimmed, port))
        .await
        .map_err(|source| ServerError::Bind {
            addr: format!("{trimmed}:{port}"),
            source,
        })?;
    serve_worker_loopback_strict_on_listener(listener, router, shutdown_rx).await
}

/// Serves a finalized worker [`Router`] on an already-bound loopback [`TcpListener`] with
/// 128 MiB body limit, NO `CorsLayer::permissive()`, strict loopback/`Host`/`Origin`/
/// `Sec-Fetch-Site` enforcement on the entire router, `ConnectInfo<SocketAddr>` injection,
/// and coordinated SIGTERM/SIGINT + watchdog shutdown.
pub async fn serve_worker_loopback_strict_on_listener(
    listener: TcpListener,
    router: Router,
    shutdown_rx: watch::Receiver<bool>,
) -> Result<(), ServerError> {
    let local_addr = listener.local_addr().map_err(ServerError::Serve)?;
    if !is_loopback_ip(local_addr.ip()) {
        return Err(ServerError::NonLoopbackBind(local_addr.to_string()));
    }
    let bound_port = local_addr.port();
    tracing::info!(?local_addr, "strict loopback worker HTTP server listening");

    let (graceful_tx, graceful_rx) = watch::channel(*shutdown_rx.borrow());
    let server_shutdown_rx = graceful_rx.clone();

    let relay = tokio::spawn(async move {
        shutdown_signal(shutdown_rx).await;
        let _ = graceful_tx.send(true);
    });

    let app = router
        .layer(DefaultBodyLimit::max(MAX_BODY_LIMIT_BYTES))
        .layer(Extension(ShutdownToken(graceful_rx)))
        .layer(middleware::from_fn(move |req, next| {
            strict_loopback_middleware(bound_port, req, next)
        }));

    let result = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(async move {
        wait_for_watch_shutdown(server_shutdown_rx).await;
    })
    .await
    .map_err(ServerError::Serve);

    relay.abort();
    result
}

/// Resolves when either `shutdown_rx` becomes `true` or the process receives `SIGINT`/`SIGTERM`.
pub async fn shutdown_signal(shutdown_rx: watch::Receiver<bool>) {
    tokio::select! {
        () = wait_for_watch_shutdown(shutdown_rx) => {
            tracing::info!("watchdog/shutdown channel triggered; starting graceful worker shutdown");
        }
        () = wait_for_os_signal() => {}
    }
}

/// Resolves when `shutdown_rx` becomes `true`; stays pending forever if all senders drop
/// while the value is still `false` (so OS signals remain the active trigger).
pub async fn wait_for_watch_shutdown(mut shutdown_rx: watch::Receiver<bool>) {
    loop {
        if *shutdown_rx.borrow_and_update() {
            return;
        }
        if shutdown_rx.changed().await.is_err() {
            if *shutdown_rx.borrow() {
                return;
            }
            // All senders dropped without requesting shutdown (e.g. watchdog disabled
            // when neither parent_pid nor pipe_fd was given); stay alive for OS signals.
            std::future::pending::<()>().await;
        }
    }
}

async fn wait_for_os_signal() {
    let ctrl_c = async {
        if let Err(err) = tokio::signal::ctrl_c().await {
            tracing::warn!(error = %err, "failed to install SIGINT handler");
            std::future::pending::<()>().await;
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut stream) => {
                stream.recv().await;
            }
            Err(err) => {
                tracing::warn!(error = %err, "failed to install SIGTERM handler");
                std::future::pending::<()>().await;
            }
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {
            tracing::info!("received SIGINT; starting graceful worker shutdown");
        }
        () = terminate => {
            tracing::info!("received SIGTERM; starting graceful worker shutdown");
        }
    }
}
