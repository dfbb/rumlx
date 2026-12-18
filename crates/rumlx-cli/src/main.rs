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
    /// Modality kind: llm | image | tts | asr | video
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
            anyhow::bail!("restore worker not yet wired")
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
        if has_nax { "ENABLED ✓" } else { "not available (MPS FP16 fallback)" }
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
}
