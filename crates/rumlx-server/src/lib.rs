//! Shared worker HTTP server base, 4 Hz SSE trace streaming, and parent-death watchdog.

pub mod routes;
pub mod sse;
pub mod watchdog;

pub use parking_lot::RwLock;
pub use routes::{WorkerServerState, build_base_router};
pub use sse::{SseSubscriberGuard, TRACE_STREAM_HZ, TRACE_STREAM_INTERVAL, TraceStreamEvent};
pub use watchdog::spawn_parent_watchdog;

use axum::extract::DefaultBodyLimit;
use axum::{Extension, Router};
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
