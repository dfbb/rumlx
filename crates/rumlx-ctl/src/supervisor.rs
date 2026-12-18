use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use chrono::Utc;
use parking_lot::{Mutex, RwLock};
use rumlx_core::{
    ActiveAllocation, AdmissionError, ArchitectureId, CoreError, GIB, HardwareProfile, MIB,
    MemoryBudget, MemorySnapshot, ModelCapabilities, ModelEntry, ModelFactory, ModelKind,
    PersistedState, StateStore, WorkerStatus, check_admission, discover_models,
    hardware_default_params, merge_params, metal_wired_cap_bytes, read_chip_name,
    read_memory_snapshot, read_process_rss_bytes, read_total_ram_bytes, safety_margin_bytes,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::watch;

const MAX_LOG_LINES: usize = 1000;
const MAX_STDERR_TAIL_LINES: usize = 40;
const GRACEFUL_STOP_TIMEOUT: Duration = Duration::from_secs(5);
const KILL_REAP_TIMEOUT: Duration = Duration::from_secs(2);
const HEALTH_POLL_INTERVAL: Duration = Duration::from_millis(30);

/// Errors returned by control-plane supervisor operations.
#[derive(Debug, Error)]
pub enum CtlError {
    #[error("model not found: {0}")]
    ModelNotFound(String),

    #[error("invalid model kind: {0}")]
    InvalidModelKind(String),

    #[error("invalid request: {0}")]
    InvalidRequest(String),

    #[error(
        "modality `{kind}` already has an active worker `{active_model_id}` on port {port}; stop it before starting another"
    )]
    KindAlreadyActive {
        kind: ModelKind,
        active_model_id: String,
        port: u16,
    },

    #[error("model incompatible with current hardware: {0}")]
    HardwareIncompatible(String),

    #[error("memory admission denied: {0}")]
    AdmissionDenied(#[from] AdmissionError),

    #[error("worker for modality `{kind}` is not running (status: {status})")]
    WorkerUnavailable { kind: ModelKind, status: String },

    #[error("worker `{model_id}` exited unexpectedly during startup: {detail}")]
    WorkerCrashedOnStart { model_id: String, detail: String },

    #[error("failed to spawn worker process: {0}")]
    Spawn(String),

    #[error("upstream proxy error: {0}")]
    Upstream(String),

    #[error("core error: {0}")]
    Core(#[from] CoreError),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

/// Configuration for [`Supervisor`].
#[derive(Clone)]
pub struct SupervisorConfig {
    /// Path to the executable invoked to spawn worker processes (typically `std::env::current_exe()`).
    pub worker_bin: PathBuf,
    /// Host interface that control plane and workers bind to (e.g. `"0.0.0.0"` or `"127.0.0.1"`).
    pub host: String,
    /// Control-plane HTTP port (default `9000`); worker ports are `kind.port_for_serve(serve_port)`.
    pub serve_port: u16,
    /// Directories scanned for local models.
    pub models_dirs: Vec<PathBuf>,
    /// Persistent user data directory (`~/.config/rumlx` by default).
    pub data_dir: PathBuf,
    /// When `true`, spawns child workers with `--mock` and falls back to lightweight budgets when no factory matches.
    pub mock_workers: bool,
    /// Registered modality factories used to compute exact runtime [`MemoryBudget`]s.
    pub factories: Vec<Arc<dyn ModelFactory>>,
}

impl SupervisorConfig {
    /// Convenience constructor with default host `"0.0.0.0"` and serve port `9000`.
    pub fn new(
        worker_bin: PathBuf,
        serve_port: u16,
        models_dirs: Vec<PathBuf>,
        data_dir: PathBuf,
        mock_workers: bool,
        factories: Vec<Arc<dyn ModelFactory>>,
    ) -> Self {
        Self {
            worker_bin,
            host: "0.0.0.0".to_string(),
            serve_port,
            models_dirs,
            data_dir,
            mock_workers,
            factories,
        }
    }

    /// Loopback host used by `rumlx-ctl` when connecting locally to spawned workers.
    pub fn local_connect_host(&self) -> &str {
        match self.host.as_str() {
            "0.0.0.0" | "" => "127.0.0.1",
            "::" | "[::]" => "::1",
            other => other,
        }
    }

    /// Host interface passed via `--host` when spawning a worker for `kind`.
    ///
    /// Security invariant (`1B`): `ModelKind::Restore` (`:9006`) ALWAYS binds strictly to a
    /// local loopback address (`"::1"` when control plane binds `"::"`/`"::1"`, otherwise
    /// `"127.0.0.1"`), even when `rumlx serve` listens on `"0.0.0.0"` or an explicit LAN IP.
    pub fn worker_bind_host(&self, kind: ModelKind) -> &str {
        if kind == ModelKind::Restore {
            match self.host.trim() {
                "::" | "[::]" | "::1" | "[::1]" => "::1",
                _ => "127.0.0.1",
            }
        } else {
            self.host.as_str()
        }
    }

    /// Host address used by `rumlx-ctl` when probing `/health`, proxying, or displaying local
    /// endpoints for `kind`. Matches [`Self::worker_bind_host`] for `ModelKind::Restore`.
    pub fn local_connect_host_for_kind(&self, kind: ModelKind) -> &str {
        if kind == ModelKind::Restore {
            self.worker_bind_host(kind)
        } else {
            self.local_connect_host()
        }
    }
}

/// Bounded ring buffer capturing stdout/stderr lines from a worker subprocess.
#[derive(Debug, Default)]
pub struct LogRingBuffer {
    lines: VecDeque<String>,
    stderr_tail: VecDeque<String>,
    max_lines: usize,
    max_stderr_tail: usize,
}

impl LogRingBuffer {
    pub fn new(max_lines: usize) -> Self {
        Self {
            lines: VecDeque::with_capacity(max_lines.min(256)),
            stderr_tail: VecDeque::with_capacity(MAX_STDERR_TAIL_LINES),
            max_lines: max_lines.max(1),
            max_stderr_tail: MAX_STDERR_TAIL_LINES,
        }
    }

    pub fn push_stdout(&mut self, line: &str) {
        let entry = format!("{} [stdout] {}", Utc::now().format("%H:%M:%S%.3f"), line);
        self.push_line(entry);
    }

    pub fn push_stderr(&mut self, line: &str) {
        let entry = format!("{} [stderr] {}", Utc::now().format("%H:%M:%S%.3f"), line);
        self.push_line(entry);
        if self.stderr_tail.len() >= self.max_stderr_tail {
            self.stderr_tail.pop_front();
        }
        self.stderr_tail.push_back(line.to_string());
    }

    pub fn push_system(&mut self, line: &str) {
        let entry = format!("{} [ctl] {}", Utc::now().format("%H:%M:%S%.3f"), line);
        self.push_line(entry);
    }

    fn push_line(&mut self, line: String) {
        if self.lines.len() >= self.max_lines {
            self.lines.pop_front();
        }
        self.lines.push_back(line);
    }

    pub fn tail(&self, count: usize) -> Vec<String> {
        let n = count.min(self.lines.len());
        let skip = self.lines.len().saturating_sub(n);
        self.lines.iter().skip(skip).cloned().collect()
    }

    pub fn stderr_tail_string(&self) -> String {
        self.stderr_tail
            .iter()
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    }

    pub fn clear(&mut self) {
        self.lines.clear();
        self.stderr_tail.clear();
    }
}

/// RAII wrapper for a raw Unix pipe file descriptor.
struct OwnedPipeFd(libc::c_int);

impl Drop for OwnedPipeFd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            // SAFETY: owned file descriptor created via `libc::pipe`.
            unsafe {
                libc::close(self.0);
            }
            self.0 = -1;
        }
    }
}

fn create_parent_death_pipe() -> std::io::Result<(OwnedPipeFd, OwnedPipeFd)> {
    let mut fds = [-1i32; 2];
    // SAFETY: `fds` is a valid writable 2-element array.
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    let read_fd = OwnedPipeFd(fds[0]);
    let write_fd = OwnedPipeFd(fds[1]);
    // Set FD_CLOEXEC on BOTH ends so concurrent/future child processes never inherit
    // either fd. In the target child's `pre_exec`, we clear FD_CLOEXEC on `read_fd` only.
    for fd in [read_fd.0, write_fd.0] {
        // SAFETY: valid open pipe fd.
        if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok((read_fd, write_fd))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReadinessEvent {
    Pending,
    Ready,
    Exited,
}

struct WorkerSlot {
    instance_id: u64,
    model_id: String,
    kind: ModelKind,
    port: u16,
    budget: MemoryBudget,
    effective_params: Value,
    status: WorkerStatus,
    logs: Arc<Mutex<LogRingBuffer>>,
    stop_requested: Arc<AtomicBool>,
    exit_rx: watch::Receiver<bool>,
    /// Kept open for the lifetime of this worker; closed on stop/exit or parent death.
    _pipe_write_fd: Option<OwnedPipeFd>,
}

/// Optional user overrides from `<data_dir>/models.toml`.
#[derive(Debug, Clone, Default, Deserialize)]
struct ModelsToml {
    #[serde(default)]
    models_dirs: Vec<PathBuf>,
    #[serde(default)]
    aliases: BTreeMap<String, String>,
    #[serde(default)]
    params: BTreeMap<String, Value>,
}

struct SupervisorState {
    entries: Vec<ModelEntry>,
    persisted: PersistedState,
    toml_params: BTreeMap<String, Value>,
    slots: HashMap<ModelKind, WorkerSlot>,
    logs_by_model: HashMap<String, Arc<Mutex<LogRingBuffer>>>,
}

/// Probed GPU + unified memory host details.
#[derive(Debug, Clone)]
struct ProbedHardware {
    profile: HardwareProfile,
    gpu_name: String,
    architecture_gen: u32,
}

/// Summary of an active/crashed modality slot returned inside `GET /api/system`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveWorkerSummary {
    pub kind: ModelKind,
    pub model_id: String,
    pub port: u16,
    pub status: WorkerStatus,
    pub budget: MemoryBudget,
    pub rss_bytes: Option<u64>,
}

/// Live system & memory telemetry returned by `GET /api/system`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemInfo {
    pub chip_name: String,
    pub gpu_name: String,
    pub has_metal4_nax: bool,
    pub architecture_gen: u32,
    pub total_ram_bytes: u64,
    pub effective_available_bytes: u64,
    pub metal_wired_limit_bytes: u64,
    pub metal_wired_cap_bytes: u64,
    pub safety_margin_bytes: u64,
    pub committed_ram_bytes: u64,
    pub committed_wired_bytes: u64,
    pub live_workers_rss_bytes: u64,
    pub serve_port: u16,
    pub mock_workers: bool,
    pub lan_ips: Vec<String>,
    pub active_workers: BTreeMap<String, ActiveWorkerSummary>,
}

/// OpenAI-compatible connection hints rendered on each model card.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiExample {
    pub direct_base_url: String,
    pub proxy_base_url: String,
    pub endpoint: String,
    pub curl: String,
}

/// Enriched model metadata returned by `GET /api/models`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub path: PathBuf,
    pub kind: ModelKind,
    pub arch: ArchitectureId,
    pub port: u16,
    pub capabilities: ModelCapabilities,
    pub disk_bytes: u64,
    pub default_params: Value,
    pub saved_params: Value,
    pub effective_params: Value,
    pub budget: Option<MemoryBudget>,
    pub compatible: bool,
    pub incompatibility_reason: Option<String>,
    pub status: WorkerStatus,
    pub slot_occupied_by: Option<String>,
    pub rss_bytes: Option<u64>,
    pub openai_example: OpenAiExample,
}

/// Response returned by `GET /api/models/{id}/logs`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerLogResponse {
    pub id: String,
    pub kind: ModelKind,
    pub status: WorkerStatus,
    pub lines: Vec<String>,
    pub stderr_tail: String,
}

/// Result returned by `POST /api/models/{id}/start`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StartModelResponse {
    pub id: String,
    pub kind: ModelKind,
    pub port: u16,
    pub status: WorkerStatus,
    pub budget: MemoryBudget,
    pub effective_params: Value,
}

/// OS-process worker supervisor enforcing single-instance per modality,
/// unified RAM + Metal Wired admission control, parent-death pipe inheritance,
/// crash isolation, and ring-buffered log capture.
pub struct Supervisor {
    config: SupervisorConfig,
    hw: ProbedHardware,
    state_store: StateStore,
    state: RwLock<SupervisorState>,
    /// Serializes start/stop admission & slot mutation so concurrent starts cannot race.
    lifecycle_lock: tokio::sync::Mutex<()>,
    next_instance_id: AtomicU64,
    http_client: reqwest::Client,
    /// Broadcasts control-plane shutdown to cancel all active reverse-proxy streams (e.g. SSE).
    shutdown_tx: watch::Sender<bool>,
}

impl Supervisor {
    /// Creates a new supervisor, probes Metal/Mach hardware, loads persisted state,
    /// and scans configured model directories.
    pub fn new(config: SupervisorConfig) -> Result<Arc<Self>, CtlError> {
        let hw = probe_host_hardware();
        let state_store = StateStore::from_data_dir(&config.data_dir);
        let persisted = state_store.load().unwrap_or_default();
        let models_toml = load_models_toml(&config.data_dir);

        let scan_dirs = collect_scan_dirs(&config.models_dirs, &persisted, &models_toml);
        let entries = discover_models(&scan_dirs)?;

        // Long-lived streaming client (SSE / video generation may stay open for minutes).
        let http_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .pool_idle_timeout(Duration::from_secs(90))
            .build()
            .map_err(|e| CtlError::Upstream(format!("failed to build HTTP client: {e}")))?;

        let mut persisted_with_aliases = persisted;
        for (k, v) in models_toml.aliases {
            persisted_with_aliases.aliases.entry(k).or_insert(v);
        }

        let (shutdown_tx, _) = watch::channel(false);

        let sup = Arc::new(Self {
            config,
            hw,
            state_store,
            state: RwLock::new(SupervisorState {
                entries,
                persisted: persisted_with_aliases,
                toml_params: models_toml.params,
                slots: HashMap::new(),
                logs_by_model: HashMap::new(),
            }),
            lifecycle_lock: tokio::sync::Mutex::new(()),
            next_instance_id: AtomicU64::new(1),
            http_client,
            shutdown_tx,
        });

        Ok(sup)
    }

    pub fn config(&self) -> &SupervisorConfig {
        &self.config
    }

    pub fn hardware_profile(&self) -> &HardwareProfile {
        &self.hw.profile
    }

    pub fn http_client(&self) -> &reqwest::Client {
        &self.http_client
    }

    /// Subscribes to the control-plane shutdown broadcast used to terminate active proxy streams.
    pub fn subscribe_shutdown(&self) -> watch::Receiver<bool> {
        self.shutdown_tx.subscribe()
    }

    /// Broadcasts control-plane shutdown so all active proxied SSE / streaming bodies close immediately.
    pub fn trigger_shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
    }

    /// Re-scans model directories and refreshes the in-memory model catalog.
    pub fn rescan_models(&self) -> Result<Vec<ModelInfo>, CtlError> {
        let models_toml = load_models_toml(&self.config.data_dir);
        let scan_dirs = {
            let st = self.state.read();
            collect_scan_dirs(&self.config.models_dirs, &st.persisted, &models_toml)
        };
        let entries = discover_models(&scan_dirs)?;
        {
            let mut st = self.state.write();
            st.entries = entries;
            st.toml_params = models_toml.params;
        }
        Ok(self.list_models())
    }

    /// Returns live system hardware, memory, Metal wired cap, committed budget,
    /// and LAN IP information (`GET /api/system`).
    pub fn system_info(&self) -> SystemInfo {
        let snap = read_live_memory_snapshot(&self.hw.profile);
        let safety_margin = safety_margin_bytes(snap.total_ram_bytes);
        let wired_cap = metal_wired_cap_bytes(snap.metal_wired_limit_bytes);

        let mut committed_ram_bytes = 0u64;
        let mut committed_wired_bytes = 0u64;
        let mut live_workers_rss_bytes = 0u64;
        let mut active_workers = BTreeMap::new();

        {
            let st = self.state.read();
            for (kind, slot) in &st.slots {
                let rss = match slot.status {
                    WorkerStatus::Running { pid, .. } | WorkerStatus::Starting { pid, .. } => {
                        read_process_rss_bytes(pid)
                    }
                    _ => None,
                };
                if matches!(
                    slot.status,
                    WorkerStatus::Starting { .. } | WorkerStatus::Running { .. }
                ) {
                    committed_ram_bytes =
                        committed_ram_bytes.saturating_add(slot.budget.hard_ram_cap_bytes);
                    committed_wired_bytes =
                        committed_wired_bytes.saturating_add(slot.budget.metal_wired_bytes);
                    if let Some(bytes) = rss {
                        live_workers_rss_bytes = live_workers_rss_bytes.saturating_add(bytes);
                    }
                }
                active_workers.insert(
                    kind.as_str().to_string(),
                    ActiveWorkerSummary {
                        kind: *kind,
                        model_id: slot.model_id.clone(),
                        port: slot.port,
                        status: slot.status.clone(),
                        budget: slot.budget,
                        rss_bytes: rss,
                    },
                );
            }
        }

        SystemInfo {
            chip_name: self.hw.profile.chip_name.clone(),
            gpu_name: self.hw.gpu_name.clone(),
            has_metal4_nax: self.hw.profile.has_metal4_nax,
            architecture_gen: self.hw.architecture_gen,
            total_ram_bytes: snap.total_ram_bytes,
            effective_available_bytes: snap.effective_available_bytes,
            metal_wired_limit_bytes: snap.metal_wired_limit_bytes,
            metal_wired_cap_bytes: wired_cap,
            safety_margin_bytes: safety_margin,
            committed_ram_bytes,
            committed_wired_bytes,
            live_workers_rss_bytes,
            serve_port: self.config.serve_port,
            mock_workers: self.config.mock_workers,
            lan_ips: enumerate_lan_ips(),
            active_workers,
        }
    }

    /// Lists all discovered models with hardware compatibility, estimated budget,
    /// effective params, live lifecycle status, and OpenAI usage examples (`GET /api/models`).
    pub fn list_models(&self) -> Vec<ModelInfo> {
        let st = self.state.read();
        st.entries
            .iter()
            .map(|entry| self.build_model_info_locked(entry, &st))
            .collect()
    }

    fn build_model_info_locked(
        &self,
        entry: &ModelEntry,
        st: &SupervisorState,
    ) -> ModelInfo {
        let port = entry.kind.port_for_serve(self.config.serve_port);
        let default_params = hardware_default_params(entry, &self.hw.profile);
        let toml_over = st.toml_params.get(&entry.id);
        let with_toml = merge_params(&default_params, toml_over);
        let saved_params = st
            .persisted
            .model_params
            .get(&entry.id)
            .cloned()
            .unwrap_or_else(|| json!({}));
        let effective_params = merge_params(&with_toml, st.persisted.model_params.get(&entry.id));

        let (budget, compatible, incompatibility_reason) =
            self.evaluate_compatibility(entry, &effective_params);

        let (status, slot_occupied_by, rss_bytes) = match st.slots.get(&entry.kind) {
            Some(slot) if slot.model_id == entry.id => {
                let rss = match slot.status {
                    WorkerStatus::Running { pid, .. } | WorkerStatus::Starting { pid, .. } => {
                        read_process_rss_bytes(pid)
                    }
                    _ => None,
                };
                (slot.status.clone(), None, rss)
            }
            Some(slot)
                if matches!(
                    slot.status,
                    WorkerStatus::Starting { .. } | WorkerStatus::Running { .. }
                ) =>
            {
                (WorkerStatus::Stopped, Some(slot.model_id.clone()), None)
            }
            _ => (WorkerStatus::Stopped, None, None),
        };

        let display_host = self.config.local_connect_host_for_kind(entry.kind);
        let openai_example = build_openai_example(
            entry,
            display_host,
            self.config.serve_port,
            port,
        );

        ModelInfo {
            id: entry.id.clone(),
            name: entry.name.clone(),
            path: entry.path.clone(),
            kind: entry.kind,
            arch: entry.arch.clone(),
            port,
            capabilities: entry.capabilities.clone(),
            disk_bytes: entry.disk_bytes,
            default_params,
            saved_params,
            effective_params,
            budget,
            compatible,
            incompatibility_reason,
            status,
            slot_occupied_by,
            rss_bytes,
            openai_example,
        }
    }

    /// Persists user parameter overrides for `model_id` into `<data_dir>/state.json` (`PUT /api/models/{id}/params`).
    pub fn update_model_params(
        &self,
        model_id: &str,
        params: Value,
    ) -> Result<ModelInfo, CtlError> {
        if !params.is_object() {
            return Err(CtlError::InvalidRequest(
                "model parameters must be a JSON object".to_string(),
            ));
        }

        let mut st = self.state.write();
        let entry = st
            .entries
            .iter()
            .find(|e| e.id == model_id)
            .cloned()
            .ok_or_else(|| CtlError::ModelNotFound(model_id.to_string()))?;

        st.persisted
            .model_params
            .insert(entry.id.clone(), params);
        self.state_store.save(&st.persisted)?;
        Ok(self.build_model_info_locked(&entry, &st))
    }

    /// Returns ring-buffered stdout/stderr logs for `model_id` (`GET /api/models/{id}/logs`).
    pub fn model_logs(&self, model_id: &str, tail: usize) -> Result<WorkerLogResponse, CtlError> {
        let st = self.state.read();
        let entry = st
            .entries
            .iter()
            .find(|e| e.id == model_id)
            .ok_or_else(|| CtlError::ModelNotFound(model_id.to_string()))?;

        let status = match st.slots.get(&entry.kind) {
            Some(slot) if slot.model_id == entry.id => slot.status.clone(),
            _ => WorkerStatus::Stopped,
        };

        let (lines, stderr_tail) = match st.logs_by_model.get(&entry.id) {
            Some(buf) => {
                let guard = buf.lock();
                (guard.tail(tail), guard.stderr_tail_string())
            }
            None => (Vec::new(), String::new()),
        };

        Ok(WorkerLogResponse {
            id: entry.id.clone(),
            kind: entry.kind,
            status,
            lines,
            stderr_tail,
        })
    }

    /// Returns the active local URL (`http://<connect_host>:<port>`) if a worker of `kind` is `Running`.
    pub fn running_worker_endpoint(&self, kind: ModelKind) -> Result<(String, u16), CtlError> {
        let st = self.state.read();
        match st.slots.get(&kind) {
            Some(slot) => match &slot.status {
                WorkerStatus::Running { port, .. } => {
                    let host = self.config.local_connect_host_for_kind(kind);
                    let url = if host.contains(':') {
                        format!("http://[{host}]:{port}")
                    } else {
                        format!("http://{host}:{port}")
                    };
                    Ok((url, *port))
                }
                other => Err(CtlError::WorkerUnavailable {
                    kind,
                    status: status_label(other).to_string(),
                }),
            },
            None => Err(CtlError::WorkerUnavailable {
                kind,
                status: "stopped".to_string(),
            }),
        }
    }

    /// Returns the frozen `effective_params` for an active slot (useful for tests & inspection).
    pub fn active_slot_params(&self, kind: ModelKind) -> Option<Value> {
        self.state
            .read()
            .slots
            .get(&kind)
            .map(|s| s.effective_params.clone())
    }

    /// Starts a model worker process with:
    /// 1. Same-modality mutual exclusion (`409 Conflict` if `Starting | Running`)
    /// 2. Single freeze of `effective_params` passed identically to `estimate_budget` and `--params-json`
    /// 3. Live Mach + Metal Wired + `unspent_running` RSS `check_admission`
    /// 4. Inherited anonymous parent-death pipe (`--parent-pipe-fd`) + `--parent-pid`
    /// 5. Ring-buffered log capture & isolated crash monitoring
    pub async fn start_model(
        self: &Arc<Self>,
        model_id: &str,
        request_params_override: Option<Value>,
    ) -> Result<StartModelResponse, CtlError> {
        let _guard = self.lifecycle_lock.lock().await;

        // 1. Lookup model & enforce same-kind mutex, freezing `effective_params` ONCE.
        let (entry, effective_params) = {
            let st = self.state.read();
            let entry = st
                .entries
                .iter()
                .find(|e| e.id == model_id)
                .cloned()
                .ok_or_else(|| CtlError::ModelNotFound(model_id.to_string()))?;

            if let Some(existing) = st.slots.get(&entry.kind)
                && matches!(
                    existing.status,
                    WorkerStatus::Starting { .. } | WorkerStatus::Running { .. }
                )
            {
                return Err(CtlError::KindAlreadyActive {
                    kind: entry.kind,
                    active_model_id: existing.model_id.clone(),
                    port: existing.port,
                });
            }

            let hw_defaults = hardware_default_params(&entry, &self.hw.profile);
            let with_toml = merge_params(&hw_defaults, st.toml_params.get(&entry.id));
            let with_saved = merge_params(&with_toml, st.persisted.model_params.get(&entry.id));
            let frozen = merge_params(&with_saved, request_params_override.as_ref());
            (entry, frozen)
        };

        // 2. Compute MemoryBudget using the exact frozen `effective_params`.
        let budget = self
            .estimate_budget_for(&entry, &effective_params)
            .map_err(|e| CtlError::HardwareIncompatible(e.to_string()))?;

        // 3. Gather live ActiveAllocations across all active slots + live MemorySnapshot.
        let active_allocs: Vec<ActiveAllocation> = {
            let st = self.state.read();
            st.slots
                .values()
                .filter_map(|slot| match slot.status {
                    WorkerStatus::Starting { .. } => Some(ActiveAllocation {
                        kind: slot.kind,
                        is_starting: true,
                        budget: slot.budget,
                        current_rss_bytes: 0,
                    }),
                    WorkerStatus::Running { pid, .. } => Some(ActiveAllocation {
                        kind: slot.kind,
                        is_starting: false,
                        budget: slot.budget,
                        current_rss_bytes: read_process_rss_bytes(pid).unwrap_or(0),
                    }),
                    _ => None,
                })
                .collect()
        };

        let snap = read_live_memory_snapshot(&self.hw.profile);
        check_admission(&budget, &active_allocs, &snap)?;

        // 4. Spawn self-exec child worker with parent-death pipe.
        let port = entry.kind.port_for_serve(self.config.serve_port);
        let params_json_str = serde_json::to_string(&effective_params)
            .map_err(|e| CtlError::InvalidRequest(format!("failed to serialize params: {e}")))?;

        let (read_pipe, write_pipe) = create_parent_death_pipe()
            .map_err(|e| CtlError::Spawn(format!("failed to create parent-death pipe: {e}")))?;
        let child_pipe_fd = read_pipe.0;

        let mut cmd = Command::new(&self.config.worker_bin);
        cmd.arg("worker")
            .arg("--kind")
            .arg(entry.kind.as_str())
            .arg("--model-dir")
            .arg(&entry.path)
            .arg("--model-id")
            .arg(&entry.id)
            .arg("--host")
            .arg(self.config.worker_bind_host(entry.kind))
            .arg("--port")
            .arg(port.to_string())
            .arg("--memory-cap-bytes")
            .arg(budget.hard_ram_cap_bytes.to_string())
            .arg("--metal-wired-cap-bytes")
            .arg(budget.metal_wired_bytes.to_string())
            .arg("--params-json")
            .arg(&params_json_str)
            .arg("--data-dir")
            .arg(&self.config.data_dir)
            .arg("--parent-pid")
            .arg(std::process::id().to_string())
            .arg("--parent-pipe-fd")
            .arg(child_pipe_fd.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        if self.config.mock_workers {
            cmd.arg("--mock");
        }

        // SAFETY: `libc::fcntl` is async-signal-safe; clears FD_CLOEXEC ONLY on `child_pipe_fd`
        // so this child inherits the read end while the write end remains FD_CLOEXEC and closes on exec.
        unsafe {
            cmd.pre_exec(move || {
                let rc = libc::fcntl(child_pipe_fd, libc::F_SETFD, 0);
                if rc != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }

        let mut child = cmd.spawn().map_err(|e| {
            CtlError::Spawn(format!(
                "failed to spawn `{}` worker for `{}`: {e}",
                self.config.worker_bin.display(),
                entry.id
            ))
        })?;

        // Close parent's copy of the read end immediately so EOF fires cleanly on parent exit.
        drop(read_pipe);

        let pid = child.id().unwrap_or(0);
        let instance_id = self.next_instance_id.fetch_add(1, Ordering::SeqCst);
        let stop_requested = Arc::new(AtomicBool::new(false));
        let (exit_tx, exit_rx) = watch::channel::<bool>(false);
        let (ready_tx, mut ready_rx) = watch::channel(ReadinessEvent::Pending);

        let logs = {
            let mut st = self.state.write();
            let buf = st
                .logs_by_model
                .entry(entry.id.clone())
                .or_insert_with(|| Arc::new(Mutex::new(LogRingBuffer::new(MAX_LOG_LINES))))
                .clone();
            {
                let mut g = buf.lock();
                g.clear();
                g.push_system(&format!(
                    "spawned worker pid={pid} kind={} port={port} mock={} cap={} MiB wired={} MiB",
                    entry.kind,
                    self.config.mock_workers,
                    budget.hard_ram_cap_bytes / MIB,
                    budget.metal_wired_bytes / MIB,
                ));
            }
            st.slots.insert(
                entry.kind,
                WorkerSlot {
                    instance_id,
                    model_id: entry.id.clone(),
                    kind: entry.kind,
                    port,
                    budget,
                    effective_params: effective_params.clone(),
                    status: WorkerStatus::Starting { pid, port },
                    logs: Arc::clone(&buf),
                    stop_requested: Arc::clone(&stop_requested),
                    exit_rx: exit_rx.clone(),
                    _pipe_write_fd: Some(write_pipe),
                },
            );
            buf
        };

        // Spawn stdout & stderr capture tasks.
        let stdout_task = child.stdout.take().map(|out| {
            let logs = Arc::clone(&logs);
            tokio::spawn(async move {
                let mut lines = BufReader::new(out).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    logs.lock().push_stdout(&line);
                }
            })
        });
        let stderr_task = child.stderr.take().map(|err| {
            let logs = Arc::clone(&logs);
            tokio::spawn(async move {
                let mut lines = BufReader::new(err).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    logs.lock().push_stderr(&line);
                }
            })
        });

        // Spawn child exit monitor (updates ONLY this kind's slot on crash).
        {
            let sup = Arc::clone(self);
            let kind = entry.kind;
            let model_id_owned = entry.id.clone();
            let logs = Arc::clone(&logs);
            let stop_requested = Arc::clone(&stop_requested);
            let ready_tx_exit = ready_tx.clone();
            tokio::spawn(async move {
                let wait_res = child.wait().await;
                // Allow stdout/stderr tasks a short window to flush trailing panic/error lines.
                if let Some(t) = stdout_task {
                    let _ = tokio::time::timeout(Duration::from_millis(120), t).await;
                }
                if let Some(t) = stderr_task {
                    let _ = tokio::time::timeout(Duration::from_millis(120), t).await;
                }

                let (exit_code, signal) = match wait_res {
                    Ok(status) => {
                        #[cfg(unix)]
                        let sig = std::os::unix::process::ExitStatusExt::signal(&status);
                        #[cfg(not(unix))]
                        let sig = None;
                        (status.code(), sig)
                    }
                    Err(err) => {
                        logs.lock()
                            .push_stderr(&format!("waitpid error for worker {model_id_owned}: {err}"));
                        (None, None)
                    }
                };

                let stderr_tail = logs.lock().stderr_tail_string();
                let was_stopped = stop_requested.load(Ordering::SeqCst);

                {
                    let mut st = sup.state.write();
                    if let Some(slot) = st.slots.get_mut(&kind)
                        && slot.instance_id == instance_id
                    {
                        // Drop pipe write fd once child has exited.
                        slot._pipe_write_fd = None;
                        if was_stopped {
                            slot.status = WorkerStatus::Stopped;
                            logs.lock().push_system(&format!(
                                "worker stopped cleanly (exit_code={exit_code:?}, signal={signal:?})"
                            ));
                        } else {
                            slot.status = WorkerStatus::Crashed {
                                exit_code,
                                signal,
                                stderr_tail: stderr_tail.clone(),
                            };
                            logs.lock().push_system(&format!(
                                "worker crashed unexpectedly (exit_code={exit_code:?}, signal={signal:?})"
                            ));
                            tracing::warn!(
                                model_id = %model_id_owned,
                                %kind,
                                ?exit_code,
                                ?signal,
                                "worker process crashed; isolated to modality slot"
                            );
                        }
                    }
                }

                let _ = exit_tx.send(true);
                let _ = ready_tx_exit.send(ReadinessEvent::Exited);
            });
        }

        // Spawn /health readiness poller (promotes Starting -> Running once HTTP server responds 200).
        {
            let sup = Arc::clone(self);
            let kind = entry.kind;
            let connect_host = self.config.local_connect_host_for_kind(kind).to_string();
            let health_url = if connect_host.contains(':') {
                format!("http://[{connect_host}]:{port}/health")
            } else {
                format!("http://{connect_host}:{port}/health")
            };
            let mut exit_rx_poll = exit_rx.clone();
            let client = self.http_client.clone();
            let stop_requested = Arc::clone(&stop_requested);
            let logs = Arc::clone(&logs);
            tokio::spawn(async move {
                loop {
                    if stop_requested.load(Ordering::SeqCst) || *exit_rx_poll.borrow() {
                        break;
                    }

                    let probe = tokio::time::timeout(
                        Duration::from_millis(500),
                        client.get(&health_url).send(),
                    )
                    .await;
                    if let Ok(Ok(resp)) = probe
                        && resp.status().is_success()
                    {
                        let mut promoted = false;
                        {
                            let mut st = sup.state.write();
                            if let Some(slot) = st.slots.get_mut(&kind)
                                && slot.instance_id == instance_id
                                && matches!(slot.status, WorkerStatus::Starting { .. })
                            {
                                slot.status = WorkerStatus::Running { pid, port };
                                promoted = true;
                            }
                        }
                        if promoted {
                            logs.lock().push_system(&format!(
                                "worker ready on {health_url} (pid={pid})"
                            ));
                            let _ = ready_tx.send(ReadinessEvent::Ready);
                        }
                        break;
                    }

                    tokio::select! {
                        _ = tokio::time::sleep(HEALTH_POLL_INTERVAL) => {}
                        _ = exit_rx_poll.changed() => {
                            if *exit_rx_poll.borrow() {
                                break;
                            }
                        }
                    }
                }
            });
        }

        // Wait briefly for readiness so mock/fast workers immediately return `running`,
        // while huge real models return `starting` cleanly without HTTP timeouts.
        let initial_wait = if self.config.mock_workers {
            Duration::from_secs(10)
        } else {
            Duration::from_secs(3)
        };
        let _ = tokio::time::timeout(initial_wait, async {
            while *ready_rx.borrow_and_update() == ReadinessEvent::Pending {
                if ready_rx.changed().await.is_err() {
                    break;
                }
            }
        })
        .await;

        let current_status = {
            let st = self.state.read();
            st.slots
                .get(&entry.kind)
                .filter(|s| s.instance_id == instance_id)
                .map(|s| s.status.clone())
                .unwrap_or(WorkerStatus::Stopped)
        };

        if let WorkerStatus::Crashed {
            exit_code,
            signal,
            stderr_tail,
        } = &current_status
        {
            return Err(CtlError::WorkerCrashedOnStart {
                model_id: entry.id.clone(),
                detail: format!(
                    "exit_code={exit_code:?}, signal={signal:?}, stderr={stderr_tail}"
                ),
            });
        }

        Ok(StartModelResponse {
            id: entry.id,
            kind: entry.kind,
            port,
            status: current_status,
            budget,
            effective_params,
        })
    }

    /// Gracefully stops the active worker for `model_id` (`SIGTERM`, 5s wait, then `SIGKILL`).
    pub async fn stop_model(&self, model_id: &str) -> Result<WorkerStatus, CtlError> {
        let _guard = self.lifecycle_lock.lock().await;

        let kind = {
            let st = self.state.read();
            st.entries
                .iter()
                .find(|e| e.id == model_id)
                .map(|e| e.kind)
                .ok_or_else(|| CtlError::ModelNotFound(model_id.to_string()))?
        };

        self.stop_kind_locked(kind, Some(model_id)).await
    }

    /// Gracefully stops any active worker in slot `kind`.
    pub async fn stop_kind(&self, kind: ModelKind) -> Result<WorkerStatus, CtlError> {
        let _guard = self.lifecycle_lock.lock().await;
        self.stop_kind_locked(kind, None).await
    }

    /// Gracefully stops all active worker processes concurrently (called when `rumlx serve` exits).
    pub async fn shutdown_all(&self) {
        self.trigger_shutdown();
        let _guard = self.lifecycle_lock.lock().await;
        let _ = tokio::join!(
            self.stop_kind_locked(ModelKind::Llm, None),
            self.stop_kind_locked(ModelKind::Image, None),
            self.stop_kind_locked(ModelKind::Tts, None),
            self.stop_kind_locked(ModelKind::Asr, None),
            self.stop_kind_locked(ModelKind::Video, None),
            self.stop_kind_locked(ModelKind::Restore, None),
        );
    }

    async fn stop_kind_locked(
        &self,
        kind: ModelKind,
        expected_model_id: Option<&str>,
    ) -> Result<WorkerStatus, CtlError> {
        let target = {
            let st = self.state.read();
            st.slots.get(&kind).and_then(|slot| {
                if let Some(expected) = expected_model_id
                    && slot.model_id != expected
                {
                    return None;
                }
                match slot.status {
                    WorkerStatus::Starting { pid, .. } | WorkerStatus::Running { pid, .. } => {
                        Some((
                            slot.instance_id,
                            pid,
                            Arc::clone(&slot.stop_requested),
                            slot.exit_rx.clone(),
                            Arc::clone(&slot.logs),
                        ))
                    }
                    _ => None,
                }
            })
        };

        let Some((instance_id, pid, stop_requested, mut exit_rx, logs)) = target else {
            // If the model is currently in `Crashed` state and user clicks stop/clear, reset to Stopped.
            let mut st = self.state.write();
            if let Some(slot) = st.slots.get_mut(&kind)
                && expected_model_id.is_none_or(|m| slot.model_id == m)
                && matches!(slot.status, WorkerStatus::Crashed { .. })
            {
                slot.status = WorkerStatus::Stopped;
            }
            return Ok(WorkerStatus::Stopped);
        };

        stop_requested.store(true, Ordering::SeqCst);
        logs.lock()
            .push_system(&format!("sending SIGTERM to worker pid={pid}"));

        if pid > 0 {
            // SAFETY: valid PID owned by this supervisor.
            unsafe {
                libc::kill(pid as libc::pid_t, libc::SIGTERM);
            }
        }

        let exited_gracefully = tokio::time::timeout(GRACEFUL_STOP_TIMEOUT, async {
            while !*exit_rx.borrow_and_update() {
                if exit_rx.changed().await.is_err() {
                    break;
                }
            }
        })
        .await
        .is_ok();

        if !exited_gracefully && pid > 0 {
            logs.lock().push_system(&format!(
                "worker pid={pid} did not exit within 5s after SIGTERM; sending SIGKILL"
            ));
            // SAFETY: escalate to SIGKILL after 5s timeout.
            unsafe {
                libc::kill(pid as libc::pid_t, libc::SIGKILL);
            }
            let _ = tokio::time::timeout(KILL_REAP_TIMEOUT, async {
                while !*exit_rx.borrow_and_update() {
                    if exit_rx.changed().await.is_err() {
                        break;
                    }
                }
            })
            .await;
        }

        {
            let mut st = self.state.write();
            if let Some(slot) = st.slots.get_mut(&kind)
                && slot.instance_id == instance_id
            {
                slot._pipe_write_fd = None;
                slot.status = WorkerStatus::Stopped;
            }
        }

        Ok(WorkerStatus::Stopped)
    }

    fn estimate_budget_for(
        &self,
        entry: &ModelEntry,
        effective_params: &Value,
    ) -> Result<MemoryBudget, CoreError> {
        for factory in &self.config.factories {
            if factory.supports(entry) {
                return factory.estimate_budget(entry, effective_params, &self.hw.profile);
            }
        }
        if self.config.mock_workers {
            return Ok(MemoryBudget {
                resident_weights_bytes: 64 * MIB,
                runtime_workspace_bytes: 32 * MIB,
                metal_wired_bytes: 64 * MIB,
                hard_ram_cap_bytes: 128 * MIB,
            });
        }
        fallback_architecture_budget(entry, effective_params, &self.hw.profile)
    }

    fn evaluate_compatibility(
        &self,
        entry: &ModelEntry,
        effective_params: &Value,
    ) -> (Option<MemoryBudget>, bool, Option<String>) {
        let budget = match self.estimate_budget_for(entry, effective_params) {
            Ok(b) => b,
            Err(err) => return (None, false, Some(err.to_string())),
        };

        let total_ram = self.hw.profile.total_ram_bytes;
        let margin = safety_margin_bytes(total_ram);
        let wired_cap = metal_wired_cap_bytes(self.hw.profile.metal_wired_limit_bytes);

        if budget.metal_wired_bytes > wired_cap {
            let need_gb = (budget.metal_wired_bytes as f64 / GIB as f64).ceil() as u64;
            let cap_gb = wired_cap as f64 / GIB as f64;
            return (
                Some(budget),
                false,
                Some(format!(
                    "本机 Metal Wired 上限不足：预计需 ~{need_gb} GiB Wired（当前 90% 上限 {cap_gb:.1} GiB）"
                )),
            );
        }

        if budget.hard_ram_cap_bytes.saturating_add(margin) > total_ram {
            let need_gb =
                (budget.hard_ram_cap_bytes.saturating_add(margin) as f64 / GIB as f64).ceil()
                    as u64;
            return (
                Some(budget),
                false,
                Some(format!("本机内存不足（需 ≥{need_gb} GB 统一内存）")),
            );
        }

        (Some(budget), true, None)
    }
}

/// Architecture-aligned fallback estimator used when no modality `ModelFactory` is registered
/// (e.g. `rumlx models` before Wave 4 wires all 5 engine crates, or unrecognized checkpoints).
pub fn fallback_architecture_budget(
    entry: &ModelEntry,
    params: &Value,
    hw: &HardwareProfile,
) -> Result<MemoryBudget, CoreError> {
    match entry.arch {
        ArchitectureId::Qwen4Moe => {
            let language_only = params
                .get("language_only")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let ple_mode = params
                .get("ple_mode")
                .and_then(Value::as_str)
                .unwrap_or("auto");
            let is_gguf_ssd_ple = entry
                .default_params
                .get("has_ssd_streaming_ple")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            if is_gguf_ssd_ple {
                // GGUF Flash-Next (79.35 GiB + 0.85 GiB mmproj) keeps 26.82 GiB PLE on SSD
                // with a 237 MiB row cache -> ~53.6 GiB resident (52.75 GiB language-only).
                let resident: u64 = if language_only {
                    (52.8 * GIB as f64) as u64
                } else {
                    (53.65 * GIB as f64) as u64
                };
                let kv_reserve: u64 = 4 * GIB;
                let wired = resident.saturating_add(kv_reserve);
                return Ok(MemoryBudget {
                    resident_weights_bytes: resident,
                    runtime_workspace_bytes: kv_reserve,
                    metal_wired_bytes: wired,
                    hard_ram_cap_bytes: wired.saturating_add(GIB),
                });
            }

            let non_ple_bytes: u64 = if language_only {
                (27.83 * GIB as f64) as u64
            } else {
                (28.66 * GIB as f64) as u64
            };
            let ple_bytes: u64 = (16.71 * GIB as f64) as u64;
            let kv_reserve: u64 = 4 * GIB;
            let wired_85 = ((hw.metal_wired_limit_bytes as u128) * 85 / 100) as u64;
            let wired_cap = metal_wired_cap_bytes(hw.metal_wired_limit_bytes);

            if non_ple_bytes.saturating_add(2 * GIB) > wired_cap {
                return Err(CoreError::InvalidConfig(
                    "本机内存不足：Qwen4-35B-oQ6e 常驻骨干需 ≥27.8 GiB Wired，至少需要 48 GB Mac"
                        .to_string(),
                ));
            }

            let use_in_ram = match ple_mode {
                "in_ram" => true,
                "ssd" | "off" => false,
                _ => non_ple_bytes
                    .saturating_add(ple_bytes)
                    .saturating_add(kv_reserve)
                    <= wired_85,
            };

            let resident = if use_in_ram {
                non_ple_bytes.saturating_add(ple_bytes)
            } else {
                non_ple_bytes
            };
            let wired = resident.saturating_add(kv_reserve);
            Ok(MemoryBudget {
                resident_weights_bytes: resident,
                runtime_workspace_bytes: kv_reserve,
                metal_wired_bytes: wired,
                hard_ram_cap_bytes: wired.saturating_add(2 * GIB),
            })
        }
        ArchitectureId::Qwen35 => {
            let resident = if entry.disk_bytes > 0 {
                entry.disk_bytes.max(2 * GIB)
            } else {
                20 * GIB
            };
            let workspace = if hw.total_ram_bytes >= 48 * GIB {
                3 * GIB
            } else {
                2 * GIB
            };
            let wired = resident.saturating_add(workspace);
            Ok(MemoryBudget {
                resident_weights_bytes: resident,
                runtime_workspace_bytes: workspace,
                metal_wired_bytes: wired,
                hard_ram_cap_bytes: wired.saturating_add(GIB),
            })
        }
        ArchitectureId::Inkling2Loop => {
            let resident = if entry.disk_bytes > 0 {
                entry.disk_bytes.max(2 * GIB)
            } else {
                18 * GIB
            };
            let workspace = (2.5 * GIB as f64) as u64;
            let wired = resident.saturating_add(workspace);
            Ok(MemoryBudget {
                resident_weights_bytes: resident,
                runtime_workspace_bytes: workspace,
                metal_wired_bytes: wired,
                hard_ram_cap_bytes: wired.saturating_add(GIB),
            })
        }
        ArchitectureId::InklingSmall => {
            let resident = if entry.disk_bytes > 0 {
                entry.disk_bytes.max(GIB)
            } else {
                6 * GIB
            };
            let workspace = (1.5 * GIB as f64) as u64;
            let wired = resident.saturating_add(workspace);
            Ok(MemoryBudget {
                resident_weights_bytes: resident,
                runtime_workspace_bytes: workspace,
                metal_wired_bytes: wired,
                hard_ram_cap_bytes: wired.saturating_add(512 * MIB),
            })
        }
        ArchitectureId::Glm4MoeHyV3 => {
            let resident = if entry.disk_bytes > 0 {
                entry.disk_bytes.max(2 * GIB)
            } else {
                (21.5 * GIB as f64) as u64
            };
            let workspace = 3 * GIB;
            let wired = resident.saturating_add(workspace);
            Ok(MemoryBudget {
                resident_weights_bytes: resident,
                runtime_workspace_bytes: workspace,
                metal_wired_bytes: wired,
                hard_ram_cap_bytes: wired.saturating_add(GIB),
            })
        }
        ArchitectureId::Gemma4 => {
            let resident = if entry.disk_bytes > 0 {
                entry.disk_bytes.max(GIB)
            } else {
                16 * GIB
            };
            let workspace = (2.5 * GIB as f64) as u64;
            let wired = resident.saturating_add(workspace);
            Ok(MemoryBudget {
                resident_weights_bytes: resident,
                runtime_workspace_bytes: workspace,
                metal_wired_bytes: wired,
                hard_ram_cap_bytes: wired.saturating_add(GIB),
            })
        }
        ArchitectureId::DeepSeekV41Flash => {
            let resident = if entry.disk_bytes > 0 {
                entry.disk_bytes.max(4 * GIB)
            } else {
                36 * GIB
            };
            let workspace = 4 * GIB;
            let wired = resident.saturating_add(workspace);
            Ok(MemoryBudget {
                resident_weights_bytes: resident,
                runtime_workspace_bytes: workspace,
                metal_wired_bytes: wired,
                hard_ram_cap_bytes: wired.saturating_add(2 * GIB),
            })
        }
        ArchitectureId::QwenImage21 => {
            let quantize = params.get("quantize").and_then(Value::as_u64).unwrap_or(4);
            let dit_bytes: u64 = match quantize {
                4 => (5.5 * GIB as f64) as u64,
                8 => (9.5 * GIB as f64) as u64,
                _ => (13.5 * GIB as f64) as u64,
            };
            let policy = params
                .get("text_encoder_policy")
                .and_then(Value::as_str)
                .unwrap_or(if hw.total_ram_bytes >= 48 * GIB {
                    "resident"
                } else if hw.total_ram_bytes >= 32 * GIB {
                    "unload_after_encode"
                } else {
                    "ssd_layer_stream"
                });
            let text_enc_bytes: u64 = match policy {
                "resident" => (15.8 * GIB as f64) as u64,
                "unload_after_encode" => 0,
                _ => (1.5 * GIB as f64) as u64,
            };
            let vae_workspace: u64 = 2 * GIB;
            let resident = dit_bytes.saturating_add(text_enc_bytes);
            let wired = resident.saturating_add(vae_workspace);
            let peak_ram = if policy == "unload_after_encode" {
                wired.max((17.5 * GIB as f64) as u64)
            } else {
                wired.saturating_add(GIB)
            };
            Ok(MemoryBudget {
                resident_weights_bytes: resident,
                runtime_workspace_bytes: vae_workspace,
                metal_wired_bytes: wired,
                hard_ram_cap_bytes: peak_ram,
            })
        }
        ArchitectureId::FishDrama3 => {
            if hw.total_ram_bytes < 36 * GIB {
                return Err(CoreError::InvalidConfig(
                    "本机内存不足：Fish Audio Drama 3 (4-bit) 峰值约 26.5 GiB，需 ≥36 GB Mac"
                        .to_string(),
                ));
            }
            let resident = (22.13 * GIB as f64) as u64;
            let workspace = (4.4 * GIB as f64) as u64;
            let wired = (25.5 * GIB as f64) as u64;
            Ok(MemoryBudget {
                resident_weights_bytes: resident,
                runtime_workspace_bytes: workspace,
                metal_wired_bytes: wired,
                hard_ram_cap_bytes: resident.saturating_add(workspace),
            })
        }
        ArchitectureId::CohereAsrV2 => {
            let resident = (2.1 * GIB as f64) as u64;
            let workspace = (0.7 * GIB as f64) as u64;
            Ok(MemoryBudget {
                resident_weights_bytes: resident,
                runtime_workspace_bytes: workspace,
                metal_wired_bytes: (2.4 * GIB as f64) as u64,
                hard_ram_cap_bytes: resident.saturating_add(workspace),
            })
        }
        ArchitectureId::MiniMaxH3Fast => {
            if hw.has_metal4_nax && hw.total_ram_bytes >= 48 * GIB {
                Ok(MemoryBudget {
                    resident_weights_bytes: (25.0 * GIB as f64) as u64,
                    runtime_workspace_bytes: (13.0 * GIB as f64) as u64,
                    metal_wired_bytes: (34.0 * GIB as f64) as u64,
                    hard_ram_cap_bytes: (38.0 * GIB as f64) as u64,
                })
            } else if hw.has_metal4_nax && hw.total_ram_bytes >= 32 * GIB {
                Ok(MemoryBudget {
                    resident_weights_bytes: (20.5 * GIB as f64) as u64,
                    runtime_workspace_bytes: (3.5 * GIB as f64) as u64,
                    metal_wired_bytes: (21.5 * GIB as f64) as u64,
                    hard_ram_cap_bytes: (24.0 * GIB as f64) as u64,
                })
            } else if !hw.has_metal4_nax && hw.total_ram_bytes >= 36 * GIB {
                Ok(MemoryBudget {
                    resident_weights_bytes: (14.0 * GIB as f64) as u64,
                    runtime_workspace_bytes: (6.0 * GIB as f64) as u64,
                    metal_wired_bytes: (18.0 * GIB as f64) as u64,
                    hard_ram_cap_bytes: (20.0 * GIB as f64) as u64,
                })
            } else {
                Ok(MemoryBudget {
                    resident_weights_bytes: (7.5 * GIB as f64) as u64,
                    runtime_workspace_bytes: (4.5 * GIB as f64) as u64,
                    metal_wired_bytes: (9.5 * GIB as f64) as u64,
                    hard_ram_cap_bytes: (12.0 * GIB as f64) as u64,
                })
            }
        }
        ArchitectureId::TopazStarLightPrecise => {
            let block_residency = params
                .get("block_residency")
                .and_then(Value::as_str)
                .unwrap_or(if hw.total_ram_bytes >= 24 * GIB {
                    "resident"
                } else {
                    "streaming"
                });
            let precision = params
                .get("precision")
                .and_then(Value::as_str)
                .unwrap_or("bf16");
            if block_residency.trim().eq_ignore_ascii_case("streaming") {
                Ok(MemoryBudget {
                    resident_weights_bytes: (1.2 * GIB as f64) as u64,
                    runtime_workspace_bytes: (4.8 * GIB as f64) as u64,
                    metal_wired_bytes: (5.0 * GIB as f64) as u64,
                    hard_ram_cap_bytes: (6.0 * GIB as f64) as u64,
                })
            } else if precision.trim().eq_ignore_ascii_case("q8_mixed") {
                Ok(MemoryBudget {
                    resident_weights_bytes: (4.3 * GIB as f64) as u64,
                    runtime_workspace_bytes: (5.0 * GIB as f64) as u64,
                    metal_wired_bytes: (8.0 * GIB as f64) as u64,
                    hard_ram_cap_bytes: (9.5 * GIB as f64) as u64,
                })
            } else {
                Ok(MemoryBudget {
                    resident_weights_bytes: (7.0 * GIB as f64) as u64,
                    runtime_workspace_bytes: (5.0 * GIB as f64) as u64,
                    metal_wired_bytes: (10.5 * GIB as f64) as u64,
                    hard_ram_cap_bytes: (12.0 * GIB as f64) as u64,
                })
            }
        }
        ArchitectureId::Unknown(_) => {
            // Never blindly mirror raw disk size for unknown checkpoints; use a bounded heuristic.
            let est_weights = entry.disk_bytes.clamp(512 * MIB, 32 * GIB);
            let workspace = (est_weights / 5).clamp(256 * MIB, 4 * GIB);
            let cap = est_weights.saturating_add(workspace);
            Ok(MemoryBudget {
                resident_weights_bytes: est_weights,
                runtime_workspace_bytes: workspace,
                metal_wired_bytes: cap,
                hard_ram_cap_bytes: cap,
            })
        }
    }
}

fn probe_host_hardware() -> ProbedHardware {
    let chip_name = read_chip_name();
    let total_ram_bytes = read_total_ram_bytes().unwrap_or(16 * GIB);

    match rumlx_metal::probe_metal_device() {
        Ok(metal) => {
            let resolved_chip = if chip_name == "Unknown" || chip_name == "Apple Silicon" {
                metal.name.clone()
            } else {
                chip_name
            };
            let wired_limit = if metal.recommended_max_working_set_size > 0 {
                metal.recommended_max_working_set_size
            } else {
                total_ram_bytes * 3 / 4
            };
            ProbedHardware {
                profile: HardwareProfile {
                    chip_name: resolved_chip,
                    total_ram_bytes,
                    metal_wired_limit_bytes: wired_limit,
                    has_metal4_nax: metal.has_metal4_nax,
                },
                gpu_name: metal.name,
                architecture_gen: metal.architecture_gen,
            }
        }
        Err(err) => {
            tracing::warn!(error = %err, "Metal device probe unavailable; using fallback hardware profile");
            ProbedHardware {
                profile: HardwareProfile {
                    chip_name: chip_name.clone(),
                    total_ram_bytes,
                    metal_wired_limit_bytes: total_ram_bytes * 3 / 4,
                    has_metal4_nax: false,
                },
                gpu_name: chip_name,
                architecture_gen: 0,
            }
        }
    }
}

fn read_live_memory_snapshot(hw: &HardwareProfile) -> MemorySnapshot {
    match read_memory_snapshot(hw.metal_wired_limit_bytes) {
        Ok(snap) => snap,
        Err(_) => MemorySnapshot {
            total_ram_bytes: hw.total_ram_bytes,
            effective_available_bytes: hw.total_ram_bytes.saturating_mul(3) / 4,
            metal_wired_limit_bytes: hw.metal_wired_limit_bytes,
        },
    }
}

fn load_models_toml(data_dir: &Path) -> ModelsToml {
    let path = data_dir.join("models.toml");
    let Ok(text) = std::fs::read_to_string(&path) else {
        return ModelsToml::default();
    };
    toml::from_str(&text).unwrap_or_default()
}

fn collect_scan_dirs(
    cli_dirs: &[PathBuf],
    persisted: &PersistedState,
    models_toml: &ModelsToml,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for d in cli_dirs
        .iter()
        .chain(persisted.models_dirs.iter())
        .chain(models_toml.models_dirs.iter())
    {
        if !dirs.contains(d) {
            dirs.push(d.clone());
        }
    }
    dirs
}

fn status_label(status: &WorkerStatus) -> &'static str {
    match status {
        WorkerStatus::Stopped => "stopped",
        WorkerStatus::Starting { .. } => "starting",
        WorkerStatus::Running { .. } => "running",
        WorkerStatus::Crashed { .. } => "crashed",
    }
}

fn build_openai_example(
    entry: &ModelEntry,
    host: &str,
    serve_port: u16,
    worker_port: u16,
) -> OpenAiExample {
    let url_host = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_string()
    };
    let direct_base_url = format!("http://{url_host}:{worker_port}/v1");
    let proxy_base_url = format!(
        "http://{url_host}:{serve_port}/proxy/{}/v1",
        entry.kind.as_str()
    );
    let (endpoint, curl) = match entry.kind {
        ModelKind::Llm => (
            "/v1/chat/completions".to_string(),
            format!(
                "curl -sN {direct_base_url}/chat/completions \\\n  -H 'Content-Type: application/json' \\\n  -d '{{\"model\":\"{}\",\"stream\":true,\"messages\":[{{\"role\":\"user\",\"content\":\"你好，请介绍一下你自己\"}}]}}'",
                entry.id
            ),
        ),
        ModelKind::Image => (
            "/v1/images/generations".to_string(),
            format!(
                "curl -s {direct_base_url}/images/generations \\\n  -H 'Content-Type: application/json' \\\n  -d '{{\"model\":\"{}\",\"prompt\":\"a cinematic studio portrait of an apple silicon mac\",\"width\":1024,\"height\":1024,\"steps\":4}}'",
                entry.id
            ),
        ),
        ModelKind::Tts => (
            "/v1/audio/speech".to_string(),
            format!(
                "curl -s {direct_base_url}/audio/speech \\\n  -H 'Content-Type: application/json' \\\n  -d '{{\"model\":\"{}\",\"input\":\"你好，欢迎使用 rumlx 本地语音合成。\"}}' \\\n  --output speech.wav",
                entry.id
            ),
        ),
        ModelKind::Asr => (
            "/v1/audio/transcriptions".to_string(),
            format!(
                "curl -s {direct_base_url}/audio/transcriptions \\\n  -F 'file=@sample.wav' \\\n  -F 'language=auto' \\\n  -F 'transcript_mode=clean'"
            ),
        ),
        ModelKind::Video => (
            "/v1/videos/generations".to_string(),
            format!(
                "curl -s {direct_base_url}/videos/generations \\\n  -H 'Content-Type: application/json' \\\n  -d '{{\"model\":\"{}\",\"prompt\":\"ocean waves hitting volcanic cliffs at golden hour\",\"width\":768,\"height\":448,\"num_frames\":49,\"steps\":4}}'",
                entry.id
            ),
        ),
        ModelKind::Restore => (
            "/v1/restore/jobs".to_string(),
            format!(
                "curl -s {direct_base_url}/restore/jobs \\\n  -H 'Content-Type: application/json' \\\n  -d '{{\"input_path\":\"/path/to/video.mp4\",\"resolution_mode\":\"auto\"}}'"
            ),
        ),
    };

    OpenAiExample {
        direct_base_url,
        proxy_base_url,
        endpoint,
        curl,
    }
}

/// Enumerates active non-loopback IPv4 LAN addresses on the host via `getifaddrs`.
pub fn enumerate_lan_ips() -> Vec<String> {
    let mut ips = Vec::new();
    #[cfg(unix)]
    {
        let mut ifap: *mut libc::ifaddrs = std::ptr::null_mut();
        // SAFETY: `ifap` is a valid out-pointer.
        if unsafe { libc::getifaddrs(&mut ifap) } == 0 {
            let mut cur = ifap;
            while !cur.is_null() {
                // SAFETY: `cur` is a non-null node in the linked list returned by `getifaddrs`.
                let ifa = unsafe { &*cur };
                if !ifa.ifa_addr.is_null() {
                    let flags = ifa.ifa_flags as i32;
                    let is_up = (flags & libc::IFF_UP) != 0;
                    let is_loopback = (flags & libc::IFF_LOOPBACK) != 0;
                    // SAFETY: `ifa_addr` is non-null.
                    let family = unsafe { (*ifa.ifa_addr).sa_family as i32 };
                    if is_up && !is_loopback && family == libc::AF_INET {
                        // SAFETY: `sa_family == AF_INET` guarantees `sockaddr_in` layout.
                        let sin = unsafe { &*(ifa.ifa_addr as *const libc::sockaddr_in) };
                        let ip = std::net::Ipv4Addr::from(u32::from_be(sin.sin_addr.s_addr));
                        if !ip.is_loopback() && !ip.is_link_local() && !ip.is_unspecified() {
                            let s = ip.to_string();
                            if !ips.contains(&s) {
                                ips.push(s);
                            }
                        }
                    }
                }
                cur = ifa.ifa_next;
            }
            // SAFETY: frees the list allocated by `getifaddrs`.
            unsafe {
                libc::freeifaddrs(ifap);
            }
        }
    }
    ips.sort();
    ips
}

#[cfg(test)]
mod pass_a_supervisor_tests {
    use super::*;
    use rumlx_core::ModelCapabilities;
    use serde_json::json;

    #[test]
    fn test_fallback_architecture_budget_never_clamps_down_large_models() {
        let hw = HardwareProfile {
            chip_name: "Apple M5 Max".into(),
            total_ram_bytes: 256 * GIB,
            metal_wired_limit_bytes: 216 * GIB,
            has_metal4_nax: true,
        };
        let huge_disk = 140 * GIB;
        for arch in [
            ArchitectureId::Qwen35,
            ArchitectureId::Inkling2Loop,
            ArchitectureId::InklingSmall,
            ArchitectureId::Glm4MoeHyV3,
            ArchitectureId::Gemma4,
            ArchitectureId::DeepSeekV41Flash,
        ] {
            let entry = ModelEntry {
                id: format!("large-{arch:?}"),
                name: format!("large-{arch:?}"),
                path: PathBuf::from("/tmp/nonexistent"),
                kind: ModelKind::Llm,
                arch: arch.clone(),
                capabilities: ModelCapabilities {
                    chat: true,
                    ..Default::default()
                },
                disk_bytes: huge_disk,
                default_params: json!({}),
            };
            let bud = fallback_architecture_budget(&entry, &json!({}), &hw).unwrap();
            assert_eq!(
                bud.resident_weights_bytes, huge_disk,
                "fallback budget for {arch:?} must NOT clamp down 140 GiB weights to an arbitrary upper cap"
            );

            // Tiny disk bytes still respect the `.max(min)` safety floor.
            let mut tiny_entry = entry;
            tiny_entry.disk_bytes = 256 * MIB;
            let tiny_bud = fallback_architecture_budget(&tiny_entry, &json!({}), &hw).unwrap();
            assert!(
                tiny_bud.resident_weights_bytes >= GIB,
                "fallback budget floor violated for {arch:?}: {}",
                tiny_bud.resident_weights_bytes
            );
        }
    }
}
