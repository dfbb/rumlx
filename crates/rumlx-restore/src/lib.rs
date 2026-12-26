//! Pure-Rust inference engine for `Topaz-StarLightPrecise` (SLP26: 3B NaDiT + 3D Causal VAE).

pub mod config;
pub mod dit;
pub mod factory;
pub mod fs_util;
pub mod kernels;
pub mod media;
pub mod pipeline;
pub mod pt_loader;
pub mod schedule;
pub mod server;
pub mod step_cache;
pub mod vae;

pub use config::{
    BlockResidency, DEFAULT_DECODER_FILENAME, DEFAULT_FB_THRESH, DEFAULT_MAG_THRESH,
    DEFAULT_Q8_START_BLOCK, DEFAULT_TAYLOR_THRESH, DEFAULT_TEA_THRESH, DEFAULT_VEL_THRESH,
    GeometryPlan, JobCancelState, NODE_FFMPEG_DECODE, NODE_FFMPEG_ENCODE, NODE_NADIT_3B,
    NODE_VAE_DECODE, NODE_VAE_ENCODE, OptProfile, PrecisionMode, ResolutionMode,
    RestoreConfigError, RestoreEffectiveParams, RestoreFactory, RestoreJobParams,
    RestoreJobRequest, RestoreOptOverrides, RestorePolicy, StepCacheMode, StepCacheThresholds,
    atomic_move_no_overwrite, build_restore_graph_spec, compute_geometry,
    default_step_cache_for_profile, effective_decode_latent_step, effective_precision_for,
    estimate_restore_budget, normalize_decoder_filename, padded_frame_indices,
    paths_refer_to_same_file, profile_for_step_cache, resolve_cli_output_path,
    resolve_same_dir_output_path, resolve_step_cache_for_profile, validate_profile_and_cache,
    write_bytes_atomic,
};
pub use media::VideoProbe;
pub use pipeline::{
    PipelineError, RestoreJobResult, RestorePipeline, RestoreProgress, RestoreRunResult,
    StageTimings, check_job_memory_budget,
};
pub use schedule::dump_noise_safetensors_checked;
pub use server::{
    HttpRestoreJobRequest, HttpRestoreProbeRequest, MAX_RETAINED_COMPLETED_JOBS, MlxRestoreBackend,
    RestoreBackend, RestoreJobRecord, RestoreJobStatus, RestoreRouterState, build_restore_router,
    build_restore_routes, run_worker,
};
