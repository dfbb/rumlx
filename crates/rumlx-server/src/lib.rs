//! Shared worker HTTP server base, 4 Hz SSE trace streaming, and parent-death watchdog.

pub mod routes;
pub mod sse;
pub mod watchdog;

pub use parking_lot::RwLock;
pub use routes::{WorkerServerState, build_base_router};
pub use sse::{SseSubscriberGuard, TRACE_STREAM_HZ, TRACE_STREAM_INTERVAL, TraceStreamEvent};
pub use watchdog::spawn_parent_watchdog;

use std::net::{IpAddr, SocketAddr};

use axum::extract::{ConnectInfo, DefaultBodyLimit, Request};
use axum::http::{HeaderMap, StatusCode, Version, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json, Router};
use thiserror::Error;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tower_http::cors::CorsLayer;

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
        (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({
                "error": self.error_code(),
                "message": self.default_message(),
            })),
        )
            .into_response()
    }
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

async fn strict_loopback_middleware(bound_port: u16, req: Request, next: Next) -> Response {
    let peer_addr = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ci| ci.0);

    // For HTTP/2 requests where `:authority` is populated instead of a `Host` header, synthesize
    // a header map view only when `Host` is absent and HTTP/2 authority is present.
    let result = if req.headers().contains_key(header::HOST) || req.version() != Version::HTTP_2 {
        validate_loopback_request(peer_addr, req.headers(), bound_port)
    } else if let Some(auth) = req.uri().authority() {
        let mut headers = req.headers().clone();
        if let Ok(val) = axum::http::HeaderValue::from_str(auth.as_str()) {
            headers.insert(header::HOST, val);
        }
        validate_loopback_request(peer_addr, &headers, bound_port)
    } else {
        validate_loopback_request(peer_addr, req.headers(), bound_port)
    };

    if let Err(rejection) = result {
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

async fn shutdown_signal(shutdown_rx: watch::Receiver<bool>) {
    tokio::select! {
        () = wait_for_watch_shutdown(shutdown_rx) => {
            tracing::info!("watchdog/shutdown channel triggered; starting graceful worker shutdown");
        }
        () = wait_for_os_signal() => {}
    }
}

async fn wait_for_watch_shutdown(mut shutdown_rx: watch::Receiver<bool>) {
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
