mod mock_worker;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, bail};
use clap::{Args, Parser, Subcommand};
use rumlx_asr::AsrFactory;
use rumlx_core::{
    GIB, ModelEntry, ModelFactory, ModelInspection, ModelKind, StateStore, arch_default_params,
    discover_models, hardware_default_params, inspect_model_dir_with_reason, merge_params,
    metal_wired_cap_bytes, read_chip_name, read_memory_snapshot, read_total_ram_bytes,
    safety_margin_bytes,
};
use rumlx_ctl::{Supervisor, SupervisorConfig, serve_control_plane};
use rumlx_image::ImageFactory;
use rumlx_llm::LlmFactory;
use rumlx_mlx::MlxGpuExecutor;
use rumlx_restore::{
    BlockResidency, DEFAULT_DECODER_FILENAME, JobCancelState, OptProfile, PrecisionMode,
    ResolutionMode, RestoreFactory, RestoreJobParams, RestorePipeline, RestorePolicy,
    StepCacheMode, normalize_decoder_filename, paths_refer_to_same_file, resolve_cli_output_path,
    write_bytes_atomic,
};
use rumlx_tts::TtsFactory;
use rumlx_video::VideoFactory;
use serde_json::{Value, json};
use tokio::sync::watch;
use tracing_subscriber::EnvFilter;

const DEFAULT_MODELS_DIR: &str = "/Volumes/DFBBDISK/ai/local/models";
const PARENT_DEATH_FORCE_EXIT_DELAY: std::time::Duration = std::time::Duration::from_millis(60);
// Exceeds `rumlx-restore`'s 4 s `wait_idle` window so ffmpeg/ffprobe children and temp MP4s reap cleanly.
const RESTORE_PARENT_DEATH_FORCE_EXIT_DELAY: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Debug, Parser)]
#[command(
    name = "rumlx",
    version,
    about = "Pure-Rust single-binary Apple Silicon local multimodal inference engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Start the control plane (:9000), embedded Web UI, and worker supervisor
    Serve(ServeArgs),
    /// Run a single OS-isolated modality worker process (usually self-exec'd by `rumlx serve`)
    Worker(WorkerArgs),
    /// Restore / upscale a local video using Topaz-StarLightPrecise (SLP26)
    Restore(RestoreArgs),
    /// Discover local models and inspect capabilities & hardware memory compatibility
    Models(ModelsArgs),
    /// Print Apple Silicon chip, Metal 4 NAX, Mach memory, wired cap, and embedded metallib digests
    Doctor(DoctorArgs),
}

#[derive(Debug, Args)]
struct ServeArgs {
    /// Host address to bind control plane and workers
    #[arg(long, default_value = "0.0.0.0")]
    host: String,

    /// Control-plane HTTP port (workers automatically bind port + 1..=6)
    #[arg(long, default_value_t = 9000)]
    port: u16,

    /// Model root directory to scan (repeatable)
    #[arg(long = "models-dir")]
    models_dir: Vec<PathBuf>,

    /// Data directory for persisted state.json and models.toml
    #[arg(long)]
    data_dir: Option<PathBuf>,

    /// Spawn child workers in `--mock` mode (for integration tests & UI verification)
    #[arg(long)]
    mock_workers: bool,
}

#[derive(Debug, Args)]
struct WorkerArgs {
    /// Modality kind: llm | image | tts | asr | video | restore
    #[arg(long)]
    kind: ModelKind,

    /// Local model directory or GGUF file path
    #[arg(long)]
    model_dir: PathBuf,

    /// Explicit canonical model ID passed by `rumlx-ctl` (preserves 2-level container IDs)
    #[arg(long)]
    model_id: Option<String>,

    /// Host address to bind the worker HTTP server
    #[arg(long, default_value = "0.0.0.0")]
    host: String,

    /// TCP port to bind the worker HTTP server
    #[arg(long)]
    port: u16,

    /// Hard runtime RAM cap enforced by the worker (bytes)
    #[arg(long)]
    memory_cap_bytes: u64,

    /// Metal wired working-set cap enforced by the worker (bytes)
    #[arg(long)]
    metal_wired_cap_bytes: u64,

    /// Frozen effective parameters JSON passed verbatim by `rumlx-ctl`
    #[arg(long, default_value = "{}")]
    params_json: String,

    /// Data directory for caches/state
    #[arg(long)]
    data_dir: Option<PathBuf>,

    /// Supervising parent PID monitored via macOS kqueue EVFILT_PROC
    #[arg(long)]
    parent_pid: Option<u32>,

    /// Inherited anonymous pipe read-end FD monitored for parent-death EOF
    #[arg(long)]
    parent_pipe_fd: Option<i32>,

    /// Skip vision encoder / `mmproj` weights (language-only mode)
    #[arg(long, default_value_t = false)]
    language_only: bool,

    /// Run as a lightweight mock worker (simulating DAG, SSE trace, progress & validation)
    #[arg(long)]
    mock: bool,
}

#[derive(Debug, Args)]
struct RestoreArgs {
    /// Input local video path
    #[arg(short = 'i', long = "input")]
    input: PathBuf,

    /// Explicit output video path (defaults to same-directory `<stem>_slp.mp4`)
    #[arg(short = 'o', long = "output")]
    output: Option<PathBuf>,

    /// Allow overwriting an existing output file (never overwrites the input video)
    #[arg(long, default_value_t = false)]
    overwrite: bool,

    /// Path to the `Topaz-StarLightPrecise` model directory (auto-discovered if omitted)
    #[arg(long)]
    model: Option<PathBuf>,

    /// Target vertical resolution strategy: auto | 480 | 720
    #[arg(long, default_value = "auto")]
    resolution: ResolutionMode,

    /// 3D Causal VAE decoder checkpoint (`default` | `m05` | `m10` | `*.safetensors`)
    #[arg(long, alias = "vae-variant", default_value = DEFAULT_DECODER_FILENAME)]
    decoder: String,

    /// Number of flow-matching diffusion steps
    #[arg(long, default_value_t = 50)]
    steps: usize,

    /// Classifier-Free Guidance scale
    #[arg(long, default_value_t = 7.5)]
    cfg_scale: f32,

    /// Opt-in CFG negative-branch delta caching (tradeoff: faster, slightly approximate)
    #[arg(long, default_value_t = false)]
    cfg_cache: bool,

    /// Deterministic base PRNG seed (reset per temporal chunk)
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Latent condition noise augmentation scale (`[0.0, 1.0]`)
    #[arg(long, default_value_t = 0.25)]
    noise_scale: f32,

    /// Broadcast single-frame noise across all latent frames in each chunk
    #[arg(long, default_value_t = false)]
    shared_noise: bool,

    /// Temporal latent chunk length for NaDiT diffusion
    #[arg(long, default_value_t = 9)]
    chunk_size: usize,

    /// Overlap frames between adjacent temporal latent chunks
    #[arg(long, default_value_t = 3)]
    overlap: usize,

    /// Temporal frame slice size for streaming 3D Causal VAE encode/decode
    #[arg(long, default_value_t = 4)]
    vae_split_size: usize,

    /// Runtime optimization tier profile: baseline | tier1 | tier2
    #[arg(long, default_value = "tier2")]
    opt_profile: OptProfile,

    /// Tier 2 algorithmic step cache: off | fb | taylor | tea | mag | vel
    /// (defaults to `tea_cache` for `tier2` and `off` for `baseline`/`tier1`)
    #[arg(long)]
    step_cache: Option<StepCacheMode>,

    /// NaDiT weight precision mode: bf16 | q8_mixed
    #[arg(long, alias = "weight-quant", default_value = "bf16")]
    precision: PrecisionMode,

    /// NaDiT 32-block residency policy: resident | streaming (auto by host RAM if omitted)
    #[arg(long)]
    block_residency: Option<BlockResidency>,

    /// Dump per-chunk `(base_noise, aug_noise)` tensors to a `.safetensors` file or directory
    #[arg(long, alias = "noise-dump-dir")]
    noise_dump: Option<PathBuf>,

    /// Load pre-dumped per-chunk `(base_noise, aug_noise)` tensors from a `.safetensors` file or directory
    #[arg(long, alias = "noise-load-dir")]
    noise_load: Option<PathBuf>,

    /// Write structured stage timings & geometry metrics JSON to this path
    #[arg(long)]
    stage_metrics: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct ModelsArgs {
    /// Model root directory to scan (repeatable)
    #[arg(long = "models-dir")]
    models_dir: Vec<PathBuf>,

    /// Data directory containing persisted parameter overrides
    #[arg(long)]
    data_dir: Option<PathBuf>,

    /// Emit machine-readable JSON output
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct DoctorArgs {
    /// Emit machine-readable JSON output
    #[arg(long)]
    json: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    init_tracing();
    let cli = Cli::parse();

    match cli.command {
        Commands::Serve(args) => cmd_serve(args).await,
        Commands::Worker(args) => cmd_worker(args).await,
        Commands::Restore(args) => cmd_restore(args),
        Commands::Models(args) => cmd_models(args),
        Commands::Doctor(args) => cmd_doctor(args),
    }
}

/// Stderr writer that silently ignores `BrokenPipe` errors.
///
/// Critical for OS-isolated worker subprocesses: when the supervising `rumlx serve`
/// parent exits abruptly, the worker's piped stdout/stderr immediately return `EPIPE`.
/// Without absorbing `BrokenPipe`, `tracing_subscriber::fmt` panics inside the
/// parent-death watchdog thread before `shutdown_tx.send(true)` can run.
struct PipeSafeStderr;

impl std::io::Write for PipeSafeStderr {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match std::io::stderr().write(buf) {
            Ok(n) => Ok(n),
            Err(err) if err.kind() == std::io::ErrorKind::BrokenPipe => Ok(buf.len()),
            Err(err) => Err(err),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match std::io::stderr().flush() {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
            Err(err) => Err(err),
        }
    }
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info,tower_http=warn,hyper=warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .with_writer(|| PipeSafeStderr)
        .try_init();
}

fn resolve_models_dirs(dirs: Vec<PathBuf>) -> Vec<PathBuf> {
    if dirs.is_empty() {
        vec![PathBuf::from(DEFAULT_MODELS_DIR)]
    } else {
        dirs
    }
}

fn resolve_data_dir(dir: Option<PathBuf>) -> PathBuf {
    dir.unwrap_or_else(StateStore::default_data_dir)
}

fn build_real_factories() -> Vec<Arc<dyn ModelFactory>> {
    vec![
        Arc::new(LlmFactory::new()),
        Arc::new(ImageFactory::new()),
        Arc::new(TtsFactory::new()),
        Arc::new(AsrFactory::new()),
        Arc::new(VideoFactory::new()),
        Arc::new(RestoreFactory),
    ]
}

async fn cmd_serve(args: ServeArgs) -> anyhow::Result<()> {
    let worker_bin =
        std::env::current_exe().context("failed to resolve current executable path")?;
    let models_dirs = resolve_models_dirs(args.models_dir);
    let data_dir = resolve_data_dir(args.data_dir);

    let factories: Vec<Arc<dyn ModelFactory>> = if args.mock_workers {
        // Inject the lightweight 128 MiB mock factory adapter through the same ModelFactory seam.
        vec![Arc::new(rumlx_ctl::supervisor::MockModelFactory)]
    } else {
        build_real_factories()
    };

    let config = SupervisorConfig {
        worker_bin,
        host: args.host.clone(),
        serve_port: args.port,
        models_dirs,
        data_dir,
        mock_workers: args.mock_workers,
        factories,
    };

    let supervisor = Supervisor::new(config)?;
    tracing::info!(
        host = %args.host,
        port = args.port,
        mock_workers = args.mock_workers,
        "starting rumlx control plane"
    );

    serve_control_plane(&args.host, args.port, supervisor, None).await?;
    Ok(())
}

async fn cmd_worker(args: WorkerArgs) -> anyhow::Result<()> {
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let force_exit_delay = if args.kind == ModelKind::Restore {
        RESTORE_PARENT_DEATH_FORCE_EXIT_DELAY
    } else {
        PARENT_DEATH_FORCE_EXIT_DELAY
    };
    let force_exit = (args.parent_pid.is_some() || args.parent_pipe_fd.is_some())
        .then(|| rumlx_server::ParentWatchdogExit::process_exit_after(force_exit_delay));
    rumlx_server::spawn_parent_watchdog_owned(
        args.parent_pid,
        args.parent_pipe_fd,
        shutdown_tx,
        force_exit,
    );

    let mut effective_params: Value = serde_json::from_str(&args.params_json)
        .with_context(|| format!("invalid --params-json payload: {}", args.params_json))?;
    if args.language_only {
        if !effective_params.is_object() {
            effective_params = json!({});
        }
        if let Some(obj) = effective_params.as_object_mut() {
            obj.insert("language_only".into(), json!(true));
        }
    }
    let data_dir = resolve_data_dir(args.data_dir);

    let entry = resolve_worker_entry(
        args.kind,
        &args.model_dir,
        args.model_id.as_deref(),
        args.mock,
    )?;

    let launch_cfg = rumlx_server::WorkerLaunchConfig {
        entry,
        effective_params,
        host: args.host,
        port: args.port,
        memory_cap_bytes: args.memory_cap_bytes,
        metal_wired_cap_bytes: args.metal_wired_cap_bytes,
        data_dir,
        shutdown_rx,
    };

    if args.mock {
        tracing::info!(
            kind = %args.kind,
            model_id = %launch_cfg.entry.id,
            port = launch_cfg.port,
            "starting rumlx mock worker"
        );
        return mock_worker::run_mock_worker(launch_cfg).await;
    }

    tracing::info!(
        kind = %args.kind,
        model_id = %launch_cfg.entry.id,
        model_dir = %launch_cfg.entry.path.display(),
        host = %launch_cfg.host,
        port = launch_cfg.port,
        memory_cap_bytes = launch_cfg.memory_cap_bytes,
        metal_wired_cap_bytes = launch_cfg.metal_wired_cap_bytes,
        "starting rumlx modality worker"
    );

    match args.kind {
        ModelKind::Llm => rumlx_llm::run_worker(launch_cfg).await,
        ModelKind::Image => rumlx_image::run_worker(launch_cfg).await,
        ModelKind::Tts => rumlx_tts::run_worker(launch_cfg).await,
        ModelKind::Asr => rumlx_asr::run_worker(launch_cfg).await,
        ModelKind::Video => rumlx_video::run_worker(launch_cfg).await,
        ModelKind::Restore => rumlx_restore::run_worker(launch_cfg).await,
    }
}

fn resolve_worker_entry(
    kind: ModelKind,
    model_dir: &Path,
    explicit_model_id: Option<&str>,
    allow_synthetic: bool,
) -> anyhow::Result<ModelEntry> {
    let mut entry = load_or_synthesize_entry(kind, model_dir, allow_synthetic)?;
    if let Some(id) = explicit_model_id.map(str::trim).filter(|s| !s.is_empty()) {
        entry.id = id.to_string();
    }
    Ok(entry)
}

fn load_or_synthesize_entry(
    kind: ModelKind,
    model_dir: &Path,
    allow_synthetic: bool,
) -> anyhow::Result<ModelEntry> {
    match inspect_model_dir_with_reason(model_dir) {
        Ok(ModelInspection::Recognized(mut entry)) => {
            entry.kind = kind;
            return Ok(entry);
        }
        Ok(ModelInspection::Rejected(rej)) => {
            if !allow_synthetic {
                bail!(
                    "model path `{}` rejected for kind `{}`: {}",
                    model_dir.display(),
                    kind,
                    rej
                );
            }
        }
        Err(err) => {
            if !allow_synthetic {
                bail!(
                    "failed to inspect model path `{}` for kind `{}`: {}",
                    model_dir.display(),
                    kind,
                    err
                );
            }
        }
    }

    let name = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(kind.as_str())
        .to_string();
    let arch = kind.default_arch();
    let capabilities = kind.default_capabilities();
    let default_params = arch_default_params(&arch);

    Ok(ModelEntry {
        id: name.clone(),
        name,
        path: model_dir.to_path_buf(),
        kind,
        arch,
        capabilities,
        disk_bytes: 0,
        default_params,
    })
}

/// Resolves `--step-cache` according to `--opt-profile`.
///
/// `baseline` and `tier1` default to `StepCacheMode::Off` and reject any non-`off` step cache,
/// while `tier2` defaults to `StepCacheMode::TeaCache` unless explicitly overridden.
fn resolve_cli_step_cache(
    opt_profile: OptProfile,
    explicit: Option<StepCacheMode>,
) -> anyhow::Result<StepCacheMode> {
    rumlx_restore::resolve_step_cache_for_profile(opt_profile, explicit).map_err(Into::into)
}

/// Returns `true` if `candidate` aliases `protected` directly, via hard-link, or via symlink
/// (including a dangling symlink targeting a not-yet-created `protected` output path).
fn path_aliases_file(candidate: &Path, protected: &Path) -> bool {
    if paths_refer_to_same_file(candidate, protected) {
        return true;
    }
    if let Ok(target) = std::fs::read_link(candidate) {
        let resolved = if target.is_absolute() {
            target
        } else {
            candidate
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .join(target)
        };
        if paths_refer_to_same_file(&resolved, protected) {
            return true;
        }
    }
    false
}

/// Pre-flight validation for `--stage-metrics` and `--noise-dump` run BEFORE model loading or
/// inference so neither auxiliary output can clobber `input`, `output`, each other, or existing
/// files when `--overwrite` is false.
fn validate_restore_aux_outputs(
    input: &Path,
    output: &Path,
    stage_metrics: Option<&Path>,
    noise_dump: Option<&Path>,
    overwrite: bool,
) -> anyhow::Result<()> {
    if let Some(metrics_path) = stage_metrics {
        if metrics_path.as_os_str().is_empty() {
            bail!("--stage-metrics path must not be empty");
        }
        if metrics_path.is_dir() {
            bail!(
                "--stage-metrics path `{}` is an existing directory",
                metrics_path.display()
            );
        }
        if path_aliases_file(metrics_path, input) {
            bail!(
                "refusing to write --stage-metrics `{}`: refers to input video `{}`",
                metrics_path.display(),
                input.display()
            );
        }
        if path_aliases_file(metrics_path, output) {
            bail!(
                "refusing to write --stage-metrics `{}`: refers to output video `{}`",
                metrics_path.display(),
                output.display()
            );
        }
        if !overwrite && metrics_path.symlink_metadata().is_ok() {
            bail!(
                "--stage-metrics path `{}` already exists (pass --overwrite to replace)",
                metrics_path.display()
            );
        }
    }

    if let Some(noise_dump_raw) = noise_dump {
        if noise_dump_raw.as_os_str().is_empty() {
            bail!("--noise-dump path must not be empty");
        }
        if path_aliases_file(noise_dump_raw, input) {
            bail!(
                "refusing to use --noise-dump `{}`: refers to input video `{}`",
                noise_dump_raw.display(),
                input.display()
            );
        }
        if path_aliases_file(noise_dump_raw, output) {
            bail!(
                "refusing to use --noise-dump `{}`: refers to output video `{}`",
                noise_dump_raw.display(),
                output.display()
            );
        }

        let noise_file = rumlx_restore::pipeline::resolve_noise_file_path(noise_dump_raw, true);
        if noise_file != noise_dump_raw
            && noise_dump_raw.symlink_metadata().is_ok()
            && !noise_dump_raw.is_dir()
        {
            bail!(
                "--noise-dump directory `{}` already exists as a non-directory file",
                noise_dump_raw.display()
            );
        }
        if noise_file.is_dir() {
            bail!(
                "--noise-dump target `{}` is an existing directory",
                noise_file.display()
            );
        }
        if path_aliases_file(&noise_file, input) {
            bail!(
                "refusing to write --noise-dump `{}`: refers to input video `{}`",
                noise_file.display(),
                input.display()
            );
        }
        if path_aliases_file(&noise_file, output) {
            bail!(
                "refusing to write --noise-dump `{}`: refers to output video `{}`",
                noise_file.display(),
                output.display()
            );
        }
        if let Some(metrics_path) = stage_metrics
            && (path_aliases_file(metrics_path, &noise_file)
                || path_aliases_file(&noise_file, metrics_path)
                || path_aliases_file(metrics_path, noise_dump_raw))
        {
            bail!(
                "--stage-metrics `{}` and --noise-dump `{}` refer to the same file",
                metrics_path.display(),
                noise_file.display()
            );
        }
        if !overwrite && noise_file.symlink_metadata().is_ok() {
            bail!(
                "--noise-dump target `{}` already exists (pass --overwrite to replace)",
                noise_file.display()
            );
        }
    }

    Ok(())
}

fn cmd_restore(args: RestoreArgs) -> anyhow::Result<()> {
    let output_path = resolve_cli_output_path(&args.input, args.output.as_deref(), args.overwrite)
        .context("failed to resolve restore output path")?;

    validate_restore_aux_outputs(
        &args.input,
        &output_path,
        args.stage_metrics.as_deref(),
        args.noise_dump.as_deref(),
        args.overwrite,
    )?;

    let step_cache = resolve_cli_step_cache(args.opt_profile, args.step_cache)?;
    let decoder = normalize_decoder_filename(&args.decoder).context("invalid --decoder value")?;

    let model_dir = match args.model {
        Some(dir) => dir,
        None => {
            let discovered = discover_models(&[PathBuf::from(DEFAULT_MODELS_DIR)])?;
            discovered
                .into_iter()
                .find(|entry| entry.kind == ModelKind::Restore)
                .map(|entry| entry.path)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "no Topaz-StarLightPrecise restore model found under `{DEFAULT_MODELS_DIR}`; pass `--model <DIR>`"
                    )
                })?
        }
    };

    let hw = rumlx_metal::probe_hardware_profile();
    let block_residency = args
        .block_residency
        .unwrap_or_else(|| BlockResidency::for_total_ram(hw.total_ram_bytes));

    let job_params = RestoreJobParams {
        resolution_mode: args.resolution,
        decoder,
        steps: args.steps,
        cfg_scale: args.cfg_scale,
        cfg_cache: args.cfg_cache,
        noise_scale: args.noise_scale,
        seed: args.seed,
        shared_noise: args.shared_noise,
        chunk_size: args.chunk_size,
        overlap: args.overlap,
        vae_split_size: args.vae_split_size,
        opt_profile: args.opt_profile,
        step_cache_mode: step_cache,
        noise_dump: args.noise_dump,
        noise_load: args.noise_load,
    };
    let policy = RestorePolicy::from_job_params(&job_params, block_residency, args.precision)
        .context("invalid restore job parameters")?;
    let effective = policy.job.to_effective(policy.block_residency, policy.precision);

    let executor = MlxGpuExecutor::spawn_with_init(None, None)
        .context("failed to initialize embedded MLX GPU executor")?;

    let input_path = args.input.clone();
    let out_for_run = output_path.clone();
    let overwrite = args.overwrite;
    let cancel = Arc::new(JobCancelState::new());

    tracing::info!(
        model_dir = %model_dir.display(),
        input = %input_path.display(),
        output = %out_for_run.display(),
        resolution = %policy.job.resolution_mode,
        decoder = %policy.job.decoder,
        steps = policy.job.steps,
        cfg_scale = policy.job.cfg_scale,
        opt_profile = %policy.job.opt_profile,
        step_cache = %policy.job.step_cache_mode,
        block_residency = %policy.block_residency,
        precision = %policy.effective_precision(),
        "starting rumlx restore"
    );

    let run_result = executor
        .run(move || {
            let mut pipeline = RestorePipeline::new(&model_dir, effective)
                .map_err(|e| rumlx_mlx::MlxError::InvalidArg(e.to_string()))?;
            let res = pipeline
                .run_file_with_policy(
                    &input_path,
                    &out_for_run,
                    &policy,
                    overwrite,
                    cancel.as_ref(),
                    |prog| {
                        tracing::info!(
                            stage = %prog.stage,
                            step = prog.step,
                            total_steps = prog.total_steps,
                            pct = (prog.fraction * 100.0).round() as u32,
                            message = prog.message.as_deref().unwrap_or(""),
                            "restore progress"
                        );
                    },
                )
                .map_err(|e| rumlx_mlx::MlxError::InvalidArg(e.to_string()))?;
            Ok(res)
        })
        .context("restore pipeline execution failed")?;

    let t = &run_result.timings;
    println!("Restored video: {}", run_result.output_path.display());
    println!(
        "Geometry:       {}x{} ({} frames) -> {}x{} (padded {}x{}x{})",
        run_result.geometry.orig_w,
        run_result.geometry.orig_h,
        run_result.geometry.orig_frames,
        run_result.geometry.scaled_w,
        run_result.geometry.target_h,
        run_result.geometry.padded_frames,
        run_result.geometry.target_h,
        run_result.geometry.padded_w,
    );
    println!(
        "Stage timings:  decode={:.2}s  vae_enc={:.2}s  nadit={:.2}s  vae_dec={:.2}s  encode={:.2}s  total={:.2}s",
        t.decode_ms / 1000.0,
        t.vae_encode_ms / 1000.0,
        t.dit_ms / 1000.0,
        t.vae_decode_ms / 1000.0,
        t.encode_ms / 1000.0,
        t.total_ms / 1000.0,
    );
    println!(
        "Memory / Cache: peak={:.2} GiB  cache_hits={}/{}",
        t.peak_memory_bytes as f64 / GIB as f64,
        t.cache_hit_steps,
        t.total_diffusion_steps,
    );

    if let Some(metrics_path) = args.stage_metrics {
        if path_aliases_file(&metrics_path, &args.input)
            || path_aliases_file(&metrics_path, &run_result.output_path)
        {
            bail!(
                "refusing to write --stage-metrics `{}`: aliases input or restored output video",
                metrics_path.display()
            );
        }
        if let Some(parent) = metrics_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create parent directory for stage metrics `{}`",
                    metrics_path.display()
                )
            })?;
        }
        let body = serde_json::to_string_pretty(&run_result)
            .context("failed to serialize stage metrics JSON")?;
        write_bytes_atomic(&metrics_path, body.as_bytes(), args.overwrite).with_context(|| {
            format!("failed to write stage metrics `{}`", metrics_path.display())
        })?;
        println!("Stage metrics:  {}", metrics_path.display());
    }

    Ok(())
}

fn cmd_models(args: ModelsArgs) -> anyhow::Result<()> {
    let models_dirs = resolve_models_dirs(args.models_dir);
    let data_dir = resolve_data_dir(args.data_dir);
    let store = StateStore::from_data_dir(&data_dir);
    let persisted = store.load().unwrap_or_default();

    let hw = rumlx_metal::probe_hardware_profile();
    let entries = discover_models(&models_dirs)?;
    let factories = build_real_factories();
    let estimate_for = |e: &ModelEntry, eff: &Value| {
        for factory in &factories {
            if factory.supports(e) {
                return factory.estimate_budget(e, eff, &hw);
            }
        }
        rumlx_ctl::supervisor::fallback_architecture_budget(e, eff, &hw)
    };

    if args.json {
        let out: Vec<Value> = entries
            .iter()
            .map(|e| {
                let eff = merge_params(
                    &hardware_default_params(e, &hw),
                    persisted.model_params.get(&e.id),
                );
                let budget_res = estimate_for(e, &eff);
                json!({
                    "id": e.id,
                    "name": e.name,
                    "path": e.path,
                    "kind": e.kind,
                    "port": e.kind.default_port(),
                    "arch": e.arch,
                    "disk_bytes": e.disk_bytes,
                    "capabilities": e.capabilities,
                    "effective_params": eff,
                    "budget": budget_res.as_ref().ok(),
                    "compatible": budget_res.is_ok(),
                    "incompatibility_reason": budget_res.err().map(|err| err.to_string()),
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    println!(
        "Host: {} | RAM: {:.1} GiB | Metal Wired Cap (90%): {:.1} GiB | NAX: {}",
        hw.chip_name,
        hw.total_ram_bytes as f64 / GIB as f64,
        metal_wired_cap_bytes(hw.metal_wired_limit_bytes) as f64 / GIB as f64,
        if hw.has_metal4_nax { "yes" } else { "no" }
    );
    println!();

    if entries.is_empty() {
        println!("No models discovered in {:?}", models_dirs);
        return Ok(());
    }

    println!(
        "{:<46} {:<6} {:<5} {:<18} {:>9} {:>10}  STATUS",
        "MODEL", "KIND", "PORT", "ARCH", "DISK", "EST RAM"
    );
    println!("{}", "-".repeat(116));

    for e in &entries {
        let eff = merge_params(
            &hardware_default_params(e, &hw),
            persisted.model_params.get(&e.id),
        );
        let budget_res = estimate_for(e, &eff);
        let (est_str, status_str) = match budget_res {
            Ok(b) => {
                let wired_cap = metal_wired_cap_bytes(hw.metal_wired_limit_bytes);
                let margin = safety_margin_bytes(hw.total_ram_bytes);
                let ok = b.metal_wired_bytes <= wired_cap
                    && b.hard_ram_cap_bytes.saturating_add(margin) <= hw.total_ram_bytes;
                (
                    format!("{:.1} GiB", b.hard_ram_cap_bytes as f64 / GIB as f64),
                    if ok {
                        "OK".to_string()
                    } else {
                        "INSUFFICIENT RAM/WIRED".to_string()
                    },
                )
            }
            Err(err) => ("—".to_string(), format!("INCOMPATIBLE: {err}")),
        };
        println!(
            "{:<46} {:<6} {:<5} {:<18} {:>8.1}G {:>10}  {}",
            truncate(&e.name, 46),
            e.kind.as_str(),
            e.kind.default_port(),
            e.arch.as_str(),
            e.disk_bytes as f64 / GIB as f64,
            est_str,
            status_str
        );
    }

    Ok(())
}

fn cmd_doctor(args: DoctorArgs) -> anyhow::Result<()> {
    let chip_name = read_chip_name();
    let total_ram_bytes = read_total_ram_bytes().unwrap_or(0);
    let metal = rumlx_metal::probe_metal_device();

    let (gpu_name, has_nax, arch_gen, wired_limit) = match &metal {
        Ok(m) => (
            m.name.clone(),
            m.has_metal4_nax,
            m.architecture_gen,
            m.recommended_max_working_set_size,
        ),
        Err(err) => (format!("unavailable ({err})"), false, 0, 0),
    };

    let mem_snap = read_memory_snapshot(wired_limit).ok();
    let effective_avail = mem_snap.map(|s| s.effective_available_bytes).unwrap_or(0);
    let wired_cap_90 = metal_wired_cap_bytes(wired_limit);
    let margin = safety_margin_bytes(total_ram_bytes);

    let mlx_sha = rumlx_mlx::embedded_metallib_sha256();
    let mlx_len = rumlx_mlx::MLX_METALLIB_BYTES.len();
    let mlx_base_sha = rumlx_mlx::embedded_mlx_base_metallib_sha256();
    let mlx_base_len = rumlx_mlx::RUMLX_MLX_BASE_METALLIB_BYTES.len();
    let mlx_nax_sha = rumlx_mlx::embedded_mlx_nax_metallib_sha256();
    let mlx_nax_len = rumlx_mlx::RUMLX_MLX_NAX_METALLIB_BYTES.len();
    let base_sha = rumlx_metal::base_metallib_sha256();
    let nax_sha = rumlx_metal::nax_metallib_sha256();
    let base_len = rumlx_metal::BASE_METALLIB_BYTES.len();
    let nax_len = rumlx_metal::NAX_METALLIB_BYTES.len();

    if args.json {
        let doc = json!({
            "chip_name": chip_name,
            "gpu_name": gpu_name,
            "architecture_gen": arch_gen,
            "has_metal4_nax": has_nax,
            "total_ram_bytes": total_ram_bytes,
            "effective_available_bytes": effective_avail,
            "safety_margin_bytes": margin,
            "metal_wired_limit_bytes": wired_limit,
            "metal_wired_cap_90_bytes": wired_cap_90,
            "embedded_metallibs": {
                "mlx_metallib": { "sha256": mlx_sha, "bytes": mlx_len },
                "rumlx_mlx_base_metallib": { "sha256": mlx_base_sha, "bytes": mlx_base_len },
                "rumlx_mlx_nax_metallib": { "sha256": mlx_nax_sha, "bytes": mlx_nax_len },
                "rumlx_base_metallib": { "sha256": base_sha, "bytes": base_len },
                "rumlx_nax_metallib": { "sha256": nax_sha, "bytes": nax_len },
            }
        });
        println!("{}", serde_json::to_string_pretty(&doc)?);
        return Ok(());
    }

    println!("rumlx doctor — Apple Silicon Diagnostics");
    println!("========================================");
    println!("Chip                 : {chip_name}");
    println!("Metal GPU            : {gpu_name} (Apple GPU Gen {arch_gen})");
    println!(
        "Metal 4 NAX          : {}",
        if has_nax {
            "ENABLED ✓"
        } else {
            "not available (MPS FP16 fallback)"
        }
    );
    println!(
        "Unified RAM (Mach)   : {:.2} GiB total | {:.2} GiB effective available | {:.2} GiB safety margin",
        total_ram_bytes as f64 / GIB as f64,
        effective_avail as f64 / GIB as f64,
        margin as f64 / GIB as f64,
    );
    println!(
        "Metal Wired Limit    : {:.2} GiB recommendedMaxWorkingSetSize | {:.2} GiB 90% admission cap",
        wired_limit as f64 / GIB as f64,
        wired_cap_90 as f64 / GIB as f64,
    );
    println!();
    println!("Embedded Metallibs (Single-Binary Integrity)");
    println!("  mlx.metallib           : sha256:{mlx_sha} ({mlx_len} bytes)");
    println!("  rumlx_mlx_base.metallib: sha256:{mlx_base_sha} ({mlx_base_len} bytes)");
    println!("  rumlx_mlx_nax.metallib : sha256:{mlx_nax_sha} ({mlx_nax_len} bytes)");
    println!("  rumlx_base.metallib    : sha256:{base_sha} ({base_len} bytes)");
    println!("  rumlx_nax.metallib     : sha256:{nax_sha} ({nax_len} bytes)");

    Ok(())
}

fn truncate(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn test_worker_args_model_id_preserves_two_level_container_id() {
        let cli = Cli::try_parse_from([
            "rumlx",
            "worker",
            "--kind",
            "llm",
            "--model-dir",
            "/tmp/ModelA/weights",
            "--model-id",
            "modela-2level",
            "--port",
            "9001",
            "--memory-cap-bytes",
            "1000000000",
            "--metal-wired-cap-bytes",
            "1000000000",
        ])
        .expect("worker CLI must accept --model-id");
        match cli.command {
            Commands::Worker(args) => {
                assert_eq!(args.model_id.as_deref(), Some("modela-2level"));
            }
            other => panic!("expected Worker command, got {other:?}"),
        }

        // Two distinct 2-level dirs sharing identical leaf name `weights` keep distinct IDs.
        let tmp = tempfile::tempdir().unwrap();
        let dir_a = tmp.path().join("ModelA").join("weights");
        let dir_b = tmp.path().join("ModelB").join("weights");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        for d in [&dir_a, &dir_b] {
            std::fs::write(d.join("config.json"), r#"{"model_type":"glm4_moe"}"#).unwrap();
        }
        let ea = resolve_worker_entry(ModelKind::Llm, &dir_a, Some("modela"), false).unwrap();
        let eb = resolve_worker_entry(ModelKind::Llm, &dir_b, Some("modelb"), false).unwrap();
        assert_eq!(ea.id, "modela");
        assert_eq!(eb.id, "modelb");
        assert_ne!(ea.path, eb.path);
    }

    #[test]
    fn test_cli_parses_restore_subcommand_defaults_and_flags() {
        let cli = Cli::try_parse_from([
            "rumlx",
            "restore",
            "-i",
            "/tmp/a.mp4",
            "--resolution",
            "720",
            "--stage-metrics",
            "/tmp/m.json",
        ])
        .expect("restore CLI subcommand should parse");

        match cli.command {
            Commands::Restore(args) => {
                assert_eq!(args.input, PathBuf::from("/tmp/a.mp4"));
                assert_eq!(args.resolution, ResolutionMode::P720);
                assert_eq!(args.opt_profile, OptProfile::Tier2);
                assert_eq!(args.steps, 50);
                assert!((args.cfg_scale - 7.5).abs() < 1e-6);
                assert!(!args.cfg_cache);
                assert_eq!(args.seed, 42);
                assert!((args.noise_scale - 0.25).abs() < 1e-6);
                assert!(!args.shared_noise);
                assert_eq!(args.chunk_size, 9);
                assert_eq!(args.overlap, 3);
                assert_eq!(args.vae_split_size, 4);
                assert_eq!(args.step_cache, None);
                assert_eq!(
                    resolve_cli_step_cache(args.opt_profile, args.step_cache).unwrap(),
                    StepCacheMode::TeaCache
                );
                assert_eq!(args.precision, PrecisionMode::Bf16);
                assert_eq!(args.stage_metrics, Some(PathBuf::from("/tmp/m.json")));
            }
            other => panic!("expected Restore command, got {other:?}"),
        }

        let cli_base = Cli::try_parse_from([
            "rumlx",
            "restore",
            "-i",
            "/tmp/a.mp4",
            "--opt-profile",
            "baseline",
            "--step-cache",
            "off",
        ])
        .expect("restore CLI baseline override should parse");
        match cli_base.command {
            Commands::Restore(args) => {
                assert_eq!(args.opt_profile, OptProfile::Baseline);
                assert_eq!(args.step_cache, Some(StepCacheMode::Off));
                assert_eq!(
                    resolve_cli_step_cache(args.opt_profile, args.step_cache).unwrap(),
                    StepCacheMode::Off
                );
            }
            other => panic!("expected Restore command, got {other:?}"),
        }
    }

    #[test]
    fn test_cli_restore_opt_profile_step_cache_resolution() {
        let parse_and_resolve = |argv: &[&str]| -> anyhow::Result<StepCacheMode> {
            let cli = Cli::try_parse_from(argv).expect("CLI parse should succeed");
            match cli.command {
                Commands::Restore(args) => {
                    resolve_cli_step_cache(args.opt_profile, args.step_cache)
                }
                other => panic!("expected Restore command, got {other:?}"),
            }
        };

        // Baseline defaults to Off (never silently enables TeaCache).
        assert_eq!(
            parse_and_resolve(&[
                "rumlx",
                "restore",
                "-i",
                "foo.mp4",
                "--opt-profile",
                "baseline"
            ])
            .unwrap(),
            StepCacheMode::Off
        );

        // Tier1 defaults to Off (never silently enables TeaCache).
        assert_eq!(
            parse_and_resolve(&[
                "rumlx",
                "restore",
                "-i",
                "foo.mp4",
                "--opt-profile",
                "tier1"
            ])
            .unwrap(),
            StepCacheMode::Off
        );

        // Default profile (tier2) defaults to TeaCache.
        assert_eq!(
            parse_and_resolve(&["rumlx", "restore", "-i", "foo.mp4"]).unwrap(),
            StepCacheMode::TeaCache
        );

        // Tier2 allows explicit step cache overrides including `off` and `mag`.
        assert_eq!(
            parse_and_resolve(&[
                "rumlx",
                "restore",
                "-i",
                "foo.mp4",
                "--opt-profile",
                "tier2",
                "--step-cache",
                "off",
            ])
            .unwrap(),
            StepCacheMode::Off
        );
        assert_eq!(
            parse_and_resolve(&[
                "rumlx",
                "restore",
                "-i",
                "foo.mp4",
                "--opt-profile",
                "tier2",
                "--step-cache",
                "mag",
            ])
            .unwrap(),
            StepCacheMode::MagCache
        );

        // Baseline / tier1 reject any non-off explicit step cache.
        assert!(
            parse_and_resolve(&[
                "rumlx",
                "restore",
                "-i",
                "foo.mp4",
                "--opt-profile",
                "baseline",
                "--step-cache",
                "tea_cache",
            ])
            .is_err()
        );
        assert!(
            parse_and_resolve(&[
                "rumlx",
                "restore",
                "-i",
                "foo.mp4",
                "--opt-profile",
                "tier1",
                "--step-cache",
                "tea_cache",
            ])
            .is_err()
        );
    }

    #[test]
    fn test_validate_restore_aux_outputs_blocks_collisions_and_unforced_overwrites() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("clip.mp4");
        std::fs::write(&input, b"original-input").unwrap();
        let output = dir.path().join("clip_slp.mp4");
        let existing_metrics = dir.path().join("metrics.json");
        std::fs::write(&existing_metrics, b"{}").unwrap();
        let existing_dir = dir.path().join("metrics_dir");
        std::fs::create_dir_all(&existing_dir).unwrap();

        // 1. --stage-metrics pointing at existing directory is rejected even with --overwrite.
        assert!(
            validate_restore_aux_outputs(&input, &output, Some(&existing_dir), None, true).is_err()
        );

        // 2. --stage-metrics colliding directly with input or output is rejected even with --overwrite.
        assert!(validate_restore_aux_outputs(&input, &output, Some(&input), None, true).is_err());
        assert!(validate_restore_aux_outputs(&input, &output, Some(&output), None, true).is_err());

        // 3. --stage-metrics existing file rejected without --overwrite, allowed with --overwrite.
        assert!(
            validate_restore_aux_outputs(&input, &output, Some(&existing_metrics), None, false)
                .is_err()
        );
        assert!(
            validate_restore_aux_outputs(&input, &output, Some(&existing_metrics), None, true)
                .is_ok()
        );

        // 4. Symlink & hard-link collisions with input or output are rejected even with --overwrite.
        #[cfg(unix)]
        {
            let input_symlink = dir.path().join("metrics_to_input.json");
            std::os::unix::fs::symlink(&input, &input_symlink).unwrap();
            assert!(
                validate_restore_aux_outputs(&input, &output, Some(&input_symlink), None, true)
                    .is_err()
            );

            let output_symlink = dir.path().join("metrics_to_output.json");
            std::os::unix::fs::symlink(&output, &output_symlink).unwrap();
            assert!(
                validate_restore_aux_outputs(&input, &output, Some(&output_symlink), None, true)
                    .is_err()
            );

            let input_hardlink = dir.path().join("metrics_hardlink.json");
            std::fs::hard_link(&input, &input_hardlink).unwrap();
            assert!(
                validate_restore_aux_outputs(&input, &output, Some(&input_hardlink), None, true)
                    .is_err()
            );

            let noise_input_symlink = dir.path().join("dump_to_input.safetensors");
            std::os::unix::fs::symlink(&input, &noise_input_symlink).unwrap();
            assert!(
                validate_restore_aux_outputs(
                    &input,
                    &output,
                    None,
                    Some(&noise_input_symlink),
                    true,
                )
                .is_err()
            );

            let noise_input_hardlink = dir.path().join("dump_hardlink.safetensors");
            std::fs::hard_link(&input, &noise_input_hardlink).unwrap();
            assert!(
                validate_restore_aux_outputs(
                    &input,
                    &output,
                    None,
                    Some(&noise_input_hardlink),
                    true,
                )
                .is_err()
            );

            // Existing output + hard-link to output must also be rejected for --noise-dump.
            let existing_out = dir.path().join("existing_out.mp4");
            std::fs::write(&existing_out, b"prior-output").unwrap();
            let noise_out_hardlink = dir.path().join("dump_out_hardlink.safetensors");
            std::fs::hard_link(&existing_out, &noise_out_hardlink).unwrap();
            assert!(
                validate_restore_aux_outputs(
                    &input,
                    &existing_out,
                    None,
                    Some(&noise_out_hardlink),
                    true,
                )
                .is_err()
            );

            // Directory-resolved <dir>/noise.safetensors hard-linked to input must be rejected.
            let dump_subdir = dir.path().join("dump_sub");
            std::fs::create_dir_all(&dump_subdir).unwrap();
            std::fs::hard_link(&input, dump_subdir.join("noise.safetensors")).unwrap();
            assert!(
                validate_restore_aux_outputs(&input, &output, None, Some(&dump_subdir), true)
                    .is_err()
            );
        }

        // 5. --noise-dump directly referencing input or output is rejected even with --overwrite.
        assert!(validate_restore_aux_outputs(&input, &output, None, Some(&input), true).is_err());
        assert!(validate_restore_aux_outputs(&input, &output, None, Some(&output), true).is_err());

        // 6. --noise-dump existing file (via dir or explicit .safetensors) respects --overwrite.
        let noise_dir = dir.path().join("noise_dir");
        std::fs::create_dir_all(&noise_dir).unwrap();
        let noise_in_dir = noise_dir.join("noise.safetensors");
        std::fs::write(&noise_in_dir, b"existing-noise").unwrap();
        assert!(
            validate_restore_aux_outputs(&input, &output, None, Some(&noise_dir), false).is_err()
        );
        assert!(
            validate_restore_aux_outputs(&input, &output, None, Some(&noise_dir), true).is_ok()
        );

        // 7. --stage-metrics aliasing --noise-dump (file or dir-resolved) rejected even with --overwrite.
        assert!(
            validate_restore_aux_outputs(
                &input,
                &output,
                Some(&noise_in_dir),
                Some(&noise_dir),
                true,
            )
            .is_err()
        );
        let explicit_noise = dir.path().join("fresh.safetensors");
        assert!(
            validate_restore_aux_outputs(
                &input,
                &output,
                Some(&explicit_noise),
                Some(&explicit_noise),
                true,
            )
            .is_err()
        );

        // 8. Clean disjoint fresh paths succeed without --overwrite.
        let fresh_metrics = dir.path().join("fresh_metrics.json");
        let fresh_noise_dir = dir.path().join("fresh_noise_dir");
        assert!(
            validate_restore_aux_outputs(
                &input,
                &output,
                Some(&fresh_metrics),
                Some(&fresh_noise_dir),
                false,
            )
            .is_ok()
        );

        // 9. Atomic metrics write refuses to overwrite when allow_overwrite=false.
        write_bytes_atomic(&fresh_metrics, b"{\"ok\":true}", false).unwrap();
        assert!(write_bytes_atomic(&fresh_metrics, b"{\"ok\":false}", false).is_err());
        assert_eq!(std::fs::read(&fresh_metrics).unwrap(), b"{\"ok\":true}");
        write_bytes_atomic(&fresh_metrics, b"{\"ok\":2}", true).unwrap();
        assert_eq!(std::fs::read(&fresh_metrics).unwrap(), b"{\"ok\":2}");
    }

    #[test]
    fn test_cli_parses_worker_kind_restore() {
        let cli = Cli::try_parse_from([
            "rumlx",
            "worker",
            "--kind",
            "restore",
            "--model-dir",
            "/tmp/Topaz-StarLightPrecise",
            "--host",
            "127.0.0.1",
            "--port",
            "9006",
            "--memory-cap-bytes",
            "12884901888",
            "--metal-wired-cap-bytes",
            "11274289152",
        ])
        .expect("worker CLI must accept --kind restore");

        match cli.command {
            Commands::Worker(args) => {
                assert_eq!(args.kind, ModelKind::Restore);
                assert_eq!(args.host, "127.0.0.1");
                assert_eq!(args.port, 9006);
            }
            other => panic!("expected Worker command, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn test_mock_worker_restore_handles_job_lifecycle() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("demo.mp4");
        std::fs::write(&input, b"mock-video").unwrap();

        let entry = ModelEntry {
            id: "Topaz-StarLightPrecise".to_string(),
            name: "Topaz StarLightPrecise".to_string(),
            path: dir.path().to_path_buf(),
            kind: ModelKind::Restore,
            arch: rumlx_core::ArchitectureId::TopazStarLightPrecise,
            capabilities: rumlx_core::ModelCapabilities {
                video_restore: true,
                ..Default::default()
            },
            disk_bytes: 0,
            default_params: json!({}),
        };

        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let data_dir = dir.path().to_path_buf();
        let server = tokio::spawn(async move {
            mock_worker::run_mock_worker(rumlx_server::WorkerLaunchConfig {
                entry,
                effective_params: json!({}),
                host: "127.0.0.1".to_string(),
                port,
                memory_cap_bytes: 0,
                metal_wired_cap_bytes: 0,
                data_dir,
                shutdown_rx,
            })
            .await
        });

        let client = reqwest::Client::new();
        let health_url = format!("http://127.0.0.1:{port}/health");
        let mut ready = false;
        for _ in 0..40 {
            if let Ok(resp) = client.get(&health_url).send().await
                && resp.status().is_success()
            {
                ready = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(ready, "mock restore worker failed to start");

        let jobs_url = format!("http://127.0.0.1:{port}/v1/restore/jobs");
        let resp = client
            .post(&jobs_url)
            .json(&json!({ "input_path": input.to_string_lossy() }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::ACCEPTED);
        let created: Value = resp.json().await.unwrap();
        let job_id = created["job_id"].as_str().unwrap().to_string();

        let poll_url = format!("http://127.0.0.1:{port}/v1/restore/jobs/{job_id}");
        let mut completed = false;
        for _ in 0..50 {
            let poll: Value = client
                .get(&poll_url)
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            if poll["status"] == "completed" {
                completed = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(completed, "mock restore job should reach completed status");

        // Verify mock restore worker populated full EngineStats KPIs and cleaned up requests_active.
        let stats: Value = client
            .get(format!("http://127.0.0.1:{port}/api/stats"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(stats["requests_active"], 0);
        assert_eq!(stats["requests_completed"], 1);
        assert_eq!(stats["total_clips"], 1);
        assert!(
            stats["sec_per_clip"].as_f64().is_some_and(|v| v > 0.0),
            "expected positive sec_per_clip, got {stats}"
        );
        assert!(
            stats["sec_per_dit_step"].as_f64().is_some_and(|v| v > 0.0),
            "expected positive sec_per_dit_step, got {stats}"
        );
        assert!(
            stats["effective_fps"].as_f64().is_some_and(|v| v > 0.0),
            "expected positive effective_fps, got {stats}"
        );

        let _ = shutdown_tx.send(true);
        let _ = tokio::time::timeout(Duration::from_secs(2), server).await;
    }
}
