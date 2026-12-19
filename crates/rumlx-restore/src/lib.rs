//! Pure-Rust inference engine for `Topaz-StarLightPrecise` (SLP26: 3B NaDiT + 3D Causal VAE).

pub mod config;
pub mod dit;
pub mod kernels;
pub mod media;
pub mod pipeline;
pub mod pt_loader;
pub mod schedule;
pub mod server;
pub mod step_cache;
pub mod vae;

pub use config::{
    BlockResidency, DEFAULT_DECODER_FILENAME, GeometryPlan, NODE_FFMPEG_DECODE, NODE_FFMPEG_ENCODE,
    NODE_NADIT_3B, NODE_VAE_DECODE, NODE_VAE_ENCODE, OptProfile, PrecisionMode, ResolutionMode,
    RestoreConfigError, RestoreEffectiveParams, RestoreFactory, StepCacheMode,
    build_restore_graph_spec, compute_geometry, effective_decode_latent_step,
    normalize_decoder_filename, padded_frame_indices, resolve_cli_output_path,
    resolve_same_dir_output_path,
};
pub use pipeline::{
    PipelineError, RestoreJobParams, RestoreJobRequest, RestoreJobResult, RestorePipeline,
    RestoreProgress, RestoreRunResult, StageTimings,
};
pub use server::{
    HttpRestoreJobRequest, HttpRestoreProbeRequest, MAX_RETAINED_COMPLETED_JOBS, MlxRestoreBackend,
    RestoreBackend, RestoreJobRecord, RestoreJobStatus, RestoreRouterState, build_restore_router,
    run_worker,
};
