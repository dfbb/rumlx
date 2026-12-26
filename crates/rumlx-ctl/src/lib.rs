//! Control plane (`:9000`), OS-isolated worker supervisor, streaming reverse proxy,
//! TTS auto-ASR `ref_text` completion, and embedded zero-build Web SPA.

pub mod api;
pub mod assets;
mod fs_bridge;
pub mod proxy;
pub mod supervisor;

pub use api::{build_ctl_router, serve_control_plane, serve_control_plane_on_listener};
pub use supervisor::{
    ActiveWorkerSummary, CtlError, LogRingBuffer, ModelInfo, OpenAiExample, Supervisor,
    SupervisorConfig, SystemInfo, WorkerLogResponse,
};

/// Maximum HTTP request body size (128 MiB) applied to the finalized control-plane router
/// so large audio, image, and video uploads bypass Axum's default 2 MiB limit.
pub const MAX_BODY_LIMIT_BYTES: usize = 128 * 1024 * 1024;
