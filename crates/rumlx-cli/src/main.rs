mod mock_worker;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, bail};
use clap::{Args, Parser, Subcommand};
use rumlx_asr::AsrFactory;
use rumlx_core::{
    ArchitectureId, GIB, HardwareProfile, ModelCapabilities, ModelEntry, ModelFactory,
    ModelInspection, ModelKind, StateStore, discover_models, hardware_default_params,
    inspect_model_dir_with_reason, merge_params, metal_wired_cap_bytes, read_chip_name,
    read_memory_snapshot, read_total_ram_bytes, safety_margin_bytes,
};
use rumlx_ctl::{Supervisor, SupervisorConfig, serve_control_plane};
use rumlx_image::ImageFactory;
use rumlx_llm::LlmFactory;
use rumlx_mlx::MlxGpuExecutor;
use rumlx_restore::{
    BlockResidency, DEFAULT_DECODER_FILENAME, OptProfile, PrecisionMode, ResolutionMode,
    RestoreEffectiveParams, RestoreFactory, RestoreJobParams, RestorePipeline, StepCacheMode,
    normalize_decoder_filename, resolve_cli_output_path,
};
use rumlx_tts::TtsFactory;
use rumlx_video::VideoFactory;
use serde_json::{Value, json};
use tokio::sync::watch;
use tracing_subscriber::EnvFilter;

const DEFAULT_MODELS_DIR: &str = "/Volumes/DFBBDISK/ai/local/models";
const PARENT_DEATH_FORCE_EXIT_DELAY: std::time::Duration = std::time::Duration::from_millis(60);

struct ThreadUnparkWaker(std::thread::Thread);

impl std::task::Wake for ThreadUnparkWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

/// Blocks the current OS thread (independent of any Tokio runtime) until the
/// parent-death watchdog channel observes `true` (returns `true`) or all senders
/// drop without signalling parent death (returns `false`).
fn wait_for_parent_death_blocking(mut rx: watch::Receiver<bool>) -> bool {
    let waker = std::task::Waker::from(Arc::new(ThreadUnparkWaker(std::thread::current())));
    let mut cx = std::task::Context::from_waker(&waker);

    loop {
        if *rx.borrow_and_update() {
            return true;
        }
        let changed_res = {
            let mut changed = std::pin::pin!(rx.changed());
            loop {
                match std::future::Future::poll(changed.as_mut(), &mut cx) {
                    std::task::Poll::Ready(res) => break res,
                    std::task::Poll::Pending => std::thread::park(),
                }
            }
        };
        if changed_res.is_err() {
            return *rx.borrow();
        }
    }
}

/// Spawns a dedicated OS thread that monitors `parent_dead_rx` (distinct from normal
/// `SIGTERM` graceful shutdown). Once parent death is signalled, it waits `grace_delay`
/// (60 ms in production) and invokes `on_force_exit` (`libc::_exit(0)`) so workers
/// blocked in model loading or synchronous GPU inference release VRAM & ports < 100 ms.
fn spawn_parent_death_force_exit_thread<F>(
    parent_dead_rx: watch::Receiver<bool>,
    grace_delay: std::time::Duration,
    on_force_exit: F,
) -> std::io::Result<std::thread::JoinHandle<()>>
where
    F: FnOnce() + Send + 'static,
{
    std::thread::Builder::new()
        .name("rumlx-parent-death-exit".to_string())
        .spawn(move || {
            if wait_for_parent_death_blocking(parent_dead_rx) {
                std::thread::sleep(grace_delay);
                on_force_exit();
            }
        })
}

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

    /// Control-plane HTTP port (workers automatically bind port + 1..=5)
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
    #[arg(long, default_value = "tea_cache")]
    step_cache: StepCacheMode,

    /// NaDiT weight precision mode: bf16 | q8_mixed
    #[arg(long, alias = "weight-quant", default_value = "bf16")]
    precision: PrecisionMode,

    /// NaDiT 32-block residency policy: resident | streaming (auto by host RAM if omitted)
    #[arg(long)]
    block_residency: Option<BlockResidency>,

    /// Optional color-fix post-processing mode (reserved, default: none)
    #[arg(long, default_value = "none")]
    color_fix: String,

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

    let factories = if args.mock_workers {
        // Keep `--mock-workers` compatible with lightweight 128 MiB mock admission budgets
        // across all Mac RAM sizes (including simultaneous multi-worker mock tests).
        Vec::new()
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

    // When supervised (`--parent-pid` or `--parent-pipe-fd`), spawn an independent OS thread
    // watching ONLY the parent-death channel (normal SIGTERM keeps graceful shutdown).
    if args.parent_pid.is_some() || args.parent_pipe_fd.is_some() {
        let parent_dead_rx = shutdown_rx.clone();
        if let Err(err) = spawn_parent_death_force_exit_thread(
            parent_dead_rx,
            PARENT_DEATH_FORCE_EXIT_DELAY,
            || {
                // SAFETY: Abnormal parent death detected; terminate immediately after the
                // 60 ms grace window so blocked model loading / GPU inference releases VRAM
                // and bound TCP ports within 100 ms.
                unsafe {
                    libc::_exit(0);
                }
            },
        ) {
            tracing::error!(error = %err, "failed to spawn parent-death force-exit thread");
        }
    }

    // Install parent-death watchdog (kqueue EVFILT_PROC + anonymous pipe EOF) immediately.
    rumlx_server::spawn_parent_watchdog(args.parent_pid, args.parent_pipe_fd, shutdown_tx);

    // `spawn_parent_watchdog` synchronously dups `parent_pipe_fd` with FD_CLOEXEC;
    // close the original inherited descriptor so no extra copy remains open.
    if let Some(fd) = args.parent_pipe_fd
        && fd >= 0
    {
        // SAFETY: fd was inherited for the watchdog and already duplicated.
        unsafe {
            libc::close(fd);
        }
    }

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

    if args.mock {
        tracing::info!(
            kind = %args.kind,
            model_id = %entry.id,
            port = args.port,
            "starting rumlx mock worker"
        );
        return mock_worker::run_mock_worker(
            args.kind,
            entry,
            effective_params,
            args.host,
            args.port,
            args.memory_cap_bytes,
            args.metal_wired_cap_bytes,
            data_dir,
            shutdown_rx,
        )
        .await;
    }

    tracing::info!(
        kind = %args.kind,
        model_id = %entry.id,
        model_dir = %entry.path.display(),
        host = %args.host,
        port = args.port,
        memory_cap_bytes = args.memory_cap_bytes,
        metal_wired_cap_bytes = args.metal_wired_cap_bytes,
        "starting rumlx modality worker"
    );

    match args.kind {
        ModelKind::Llm => {
            rumlx_llm::run_worker(
                entry,
                effective_params,
                args.host,
                args.port,
                args.memory_cap_bytes,
                args.metal_wired_cap_bytes,
                data_dir,
                shutdown_rx,
            )
            .await
        }
        ModelKind::Image => {
            rumlx_image::run_worker(
                entry,
                effective_params,
                args.host,
                args.port,
                args.memory_cap_bytes,
                args.metal_wired_cap_bytes,
                data_dir,
                shutdown_rx,
            )
            .await
        }
        ModelKind::Tts => {
            rumlx_tts::run_worker(
                entry,
                effective_params,
                args.host,
                args.port,
                args.memory_cap_bytes,
                args.metal_wired_cap_bytes,
                data_dir,
                shutdown_rx,
            )
            .await
        }
        ModelKind::Asr => {
            rumlx_asr::run_worker(
                entry,
                effective_params,
                args.host,
                args.port,
                args.memory_cap_bytes,
                args.metal_wired_cap_bytes,
                data_dir,
                shutdown_rx,
            )
            .await
        }
        ModelKind::Video => {
            rumlx_video::run_worker(
                entry,
                effective_params,
                args.host,
                args.port,
                args.memory_cap_bytes,
                args.metal_wired_cap_bytes,
                data_dir,
                shutdown_rx,
            )
            .await
        }
        ModelKind::Restore => {
            rumlx_restore::run_worker(
                entry,
                effective_params,
                args.host,
                args.port,
                args.memory_cap_bytes,
                args.metal_wired_cap_bytes,
                data_dir,
                shutdown_rx,
            )
            .await
        }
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
    let (arch, capabilities) = match kind {
        ModelKind::Llm => (
            ArchitectureId::Qwen4Moe,
            ModelCapabilities {
                chat: true,
                vision_input: true,
                ..Default::default()
            },
        ),
        ModelKind::Image => (
            ArchitectureId::QwenImage21,
            ModelCapabilities {
                txt2img: true,
                img2img: true,
                ..Default::default()
            },
        ),
        ModelKind::Tts => (
            ArchitectureId::FishDrama3,
            ModelCapabilities {
                tts: true,
                voice_clone_requires_ref_text: true,
                ..Default::default()
            },
        ),
        ModelKind::Asr => (
            ArchitectureId::CohereAsrV2,
            ModelCapabilities {
                asr: true,
                word_timestamps: true,
                ..Default::default()
            },
        ),
        ModelKind::Video => (
            ArchitectureId::MiniMaxH3Fast,
            ModelCapabilities {
                t2av: true,
                fl2va: false,
                ref2va: false,
                ..Default::default()
            },
        ),
        ModelKind::Restore => (
            ArchitectureId::TopazStarLightPrecise,
            ModelCapabilities {
                video_restore: true,
                ..Default::default()
            },
        ),
    };

    Ok(ModelEntry {
        id: name.clone(),
        name,
        path: model_dir.to_path_buf(),
        kind,
        arch,
        capabilities,
        disk_bytes: 0,
        default_params: json!({}),
    })
}

fn cmd_restore(args: RestoreArgs) -> anyhow::Result<()> {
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

    let output_path = resolve_cli_output_path(&args.input, args.output.as_deref(), args.overwrite)
        .context("failed to resolve restore output path")?;

    let decoder = normalize_decoder_filename(&args.decoder).context("invalid --decoder value")?;

    if !args.color_fix.eq_ignore_ascii_case("none") && !args.color_fix.trim().is_empty() {
        tracing::warn!(
            color_fix = %args.color_fix,
            "color-fix post-processing is reserved in baseline SLP26; proceeding with faithful VAE output"
        );
    }

    let executor = MlxGpuExecutor::spawn_with_init(None, None)
        .context("failed to initialize embedded MLX GPU executor")?;
    let hw = executor
        .run(rumlx_mlx::probe_hardware_profile)
        .unwrap_or_else(|_| probe_hardware_profile());
    let block_residency = args
        .block_residency
        .unwrap_or_else(|| BlockResidency::for_total_ram(hw.total_ram_bytes));

    let effective = RestoreEffectiveParams {
        block_residency,
        precision: args.precision,
        resolution_mode: args.resolution,
        decoder: decoder.clone(),
        step_cache_mode: args.step_cache,
        steps: args.steps,
        cfg_scale: args.cfg_scale,
        cfg_cache: args.cfg_cache,
        noise_scale: args.noise_scale,
        seed: args.seed,
        shared_noise: args.shared_noise,
        chunk_size: args.chunk_size,
        overlap: args.overlap,
        vae_split_size: args.vae_split_size,
    };
    effective
        .validate()
        .context("invalid restore startup parameters")?;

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
        step_cache_mode: args.step_cache,
        noise_dump: args.noise_dump,
        noise_load: args.noise_load,
    };
    job_params
        .validate()
        .context("invalid restore job parameters")?;

    let input_path = args.input.clone();
    let out_for_run = output_path.clone();
    let overwrite = args.overwrite;
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));

    tracing::info!(
        model_dir = %model_dir.display(),
        input = %input_path.display(),
        output = %out_for_run.display(),
        resolution = %job_params.resolution_mode,
        decoder = %job_params.decoder,
        steps = job_params.steps,
        cfg_scale = job_params.cfg_scale,
        opt_profile = %job_params.opt_profile,
        block_residency = %effective.block_residency,
        precision = %effective.effective_precision(),
        "starting rumlx restore"
    );

    let run_result = executor
        .run(move || {
            let mut pipeline = RestorePipeline::new(&model_dir, effective)
                .map_err(|e| rumlx_mlx::MlxError::InvalidArg(e.to_string()))?;
            let res = pipeline
                .run_file(
                    &input_path,
                    &out_for_run,
                    overwrite,
                    &job_params,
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
        std::fs::write(&metrics_path, body).with_context(|| {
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

    let hw = probe_hardware_profile();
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

fn probe_hardware_profile() -> HardwareProfile {
    let chip_name = read_chip_name();
    let total_ram_bytes = read_total_ram_bytes().unwrap_or(16 * GIB);
    match rumlx_metal::probe_metal_device() {
        Ok(m) => HardwareProfile {
            chip_name: if chip_name == "Unknown" {
                m.name
            } else {
                chip_name
            },
            total_ram_bytes,
            metal_wired_limit_bytes: m.recommended_max_working_set_size,
            has_metal4_nax: m.has_metal4_nax,
        },
        Err(_) => HardwareProfile {
            chip_name,
            total_ram_bytes,
            metal_wired_limit_bytes: total_ram_bytes * 3 / 4,
            has_metal4_nax: false,
        },
    }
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
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    use super::*;

    #[test]
    fn test_parent_death_force_exit_fires_within_100ms_without_tokio() {
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (fired_tx, fired_rx) = mpsc::channel::<Instant>();

        let handle = spawn_parent_death_force_exit_thread(
            shutdown_rx,
            PARENT_DEATH_FORCE_EXIT_DELAY,
            move || {
                let _ = fired_tx.send(Instant::now());
            },
        )
        .expect("spawn parent-death force-exit thread");

        // Must stay quiescent before parent death fires.
        std::thread::sleep(Duration::from_millis(25));
        assert!(fired_rx.try_recv().is_err());

        // Trigger parent death on a plain OS thread (no Tokio runtime required).
        let trigger_at = Instant::now();
        shutdown_tx.send(true).expect("signal parent death");

        assert_eq!(PARENT_DEATH_FORCE_EXIT_DELAY, Duration::from_millis(60));
        let fired_at = fired_rx
            .recv_timeout(Duration::from_millis(500))
            .expect("parent-death force-exit thread must fire promptly after parent death");
        let elapsed = fired_at.duration_since(trigger_at);
        assert!(
            elapsed >= Duration::from_millis(50) && elapsed <= Duration::from_millis(500),
            "expected ~60 ms grace window (allowing OS scheduler jitter <=500 ms), got {elapsed:?}"
        );

        handle.join().expect("join force-exit thread");
    }

    #[test]
    fn test_parent_death_force_exit_ignores_clean_channel_drop() {
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let fired = Arc::new(AtomicBool::new(false));
        let fired_clone = Arc::clone(&fired);

        let handle = spawn_parent_death_force_exit_thread(
            shutdown_rx,
            PARENT_DEATH_FORCE_EXIT_DELAY,
            move || {
                fired_clone.store(true, Ordering::SeqCst);
            },
        )
        .expect("spawn parent-death force-exit thread");

        drop(shutdown_tx);
        handle.join().expect("join force-exit thread");
        assert!(
            !fired.load(Ordering::SeqCst),
            "force-exit callback must NOT fire unless parent death actually signalled true"
        );
    }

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
                assert_eq!(args.step_cache, StepCacheMode::TeaCache);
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
                assert_eq!(args.step_cache, StepCacheMode::Off);
            }
            other => panic!("expected Restore command, got {other:?}"),
        }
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
            arch: ArchitectureId::TopazStarLightPrecise,
            capabilities: ModelCapabilities {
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
            mock_worker::run_mock_worker(
                ModelKind::Restore,
                entry,
                json!({}),
                "127.0.0.1".to_string(),
                port,
                0,
                0,
                data_dir,
                shutdown_rx,
            )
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

        let _ = shutdown_tx.send(true);
        let _ = tokio::time::timeout(Duration::from_secs(2), server).await;
    }
}
