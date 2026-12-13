use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};

use rumlx_core::{HardwareProfile, read_chip_name, read_total_ram_bytes};

pub use crate::array::{
    active_memory, cache_memory, eval_with_retry, peak_memory, safe_clear_cache,
    safe_clear_cache_on, set_cache_limit, set_chunk_memory_limit, set_memory_limit,
    set_wired_limit, synchronize_default_gpu_stream,
};
use crate::array::device_recommended_max_working_set_size;
use crate::error::MlxError;
use crate::metallib::init_embedded_mlx_runtime;
pub use crate::metallib::is_nax_available;

fn is_nax_force_disabled() -> bool {
    std::env::var("RUMLX_FORCE_DISABLE_NAX")
        .ok()
        .is_some_and(|v| {
            let trimmed = v.trim();
            trimmed == "1"
                || trimmed.eq_ignore_ascii_case("true")
                || trimmed.eq_ignore_ascii_case("yes")
        })
}

/// Independent host Metal 4 NAX capability probe (`macOS >= 26.2`, `MTLGPUFamilyMetal4`,
/// and `MTLGPUFamilyApple10`), decoupled from MLX compile-time macros.
///
/// Respects runtime override `RUMLX_FORCE_DISABLE_NAX=1` (returning `false` so
/// M1–M4 fallback paths can be verified deterministically on M5/M6 hardware).
pub fn has_metal4_nax() -> bool {
    if is_nax_force_disabled() {
        return false;
    }
    // SAFETY: Pure cached Metal/OS capability query returning bool.
    unsafe { mlx_sys::rumlx_host_has_metal4_nax() }
}

type GpuTask = Box<dyn FnOnce() + Send + 'static>;

/// Dedicated single-thread Metal GPU command executor for MLX workloads.
///
/// Serializes MLX graph building, `async_eval`, and command submission onto one
/// persistent OS thread so async HTTP handlers never contend on Metal streams
/// or trigger cross-thread MLX graph races.
pub struct MlxGpuExecutor {
    tx: Option<Sender<GpuTask>>,
    handle: Option<JoinHandle<()>>,
}

impl MlxGpuExecutor {
    /// Spawns a dedicated single-thread GPU executor.
    ///
    /// Callers should invoke [`init_embedded_mlx_runtime`] before submitting MLX
    /// work (or use [`Self::spawn_with_init`]).
    pub fn spawn() -> Self {
        let (tx, rx): (Sender<GpuTask>, Receiver<GpuTask>) = mpsc::channel();
        let handle = thread::Builder::new()
            .name("rumlx-mlx-gpu".to_string())
            .spawn(move || {
                while let Ok(task) = rx.recv() {
                    task();
                }
            })
            .expect("failed to spawn rumlx-mlx-gpu executor thread");
        Self {
            tx: Some(tx),
            handle: Some(handle),
        }
    }

    /// Initializes the embedded MLX runtime and spawns the dedicated GPU executor.
    pub fn spawn_with_init(
        memory_cap_bytes: Option<u64>,
        cache_cap_bytes: Option<u64>,
    ) -> Result<Self, MlxError> {
        let exec = Self::spawn();
        exec.run(move || {
            init_embedded_mlx_runtime(memory_cap_bytes, cache_cap_bytes)?;
            Ok(())
        })?;
        Ok(exec)
    }

    /// Executes `f` on the dedicated GPU thread and blocks until it finishes.
    pub fn run<F, R>(&self, f: F) -> Result<R, MlxError>
    where
        F: FnOnce() -> Result<R, MlxError> + Send + 'static,
        R: Send + 'static,
    {
        let tx = self.tx.as_ref().ok_or(MlxError::ExecutorClosed)?;
        let (res_tx, res_rx) = mpsc::sync_channel::<Result<R, MlxError>>(1);
        let task: GpuTask = Box::new(move || {
            let outcome = f();
            let _ = res_tx.send(outcome);
        });
        tx.send(task).map_err(|_| MlxError::ExecutorClosed)?;
        res_rx.recv().map_err(|_| MlxError::ExecutorClosed)?
    }

    /// Submits `f` asynchronously on the dedicated GPU thread, returning a
    /// handle whose [`GpuJob::wait`] collects the result (allowing overlap of
    /// host work / HTTP streaming with GPU execution).
    pub fn submit<F, R>(&self, f: F) -> Result<GpuJob<R>, MlxError>
    where
        F: FnOnce() -> Result<R, MlxError> + Send + 'static,
        R: Send + 'static,
    {
        let tx = self.tx.as_ref().ok_or(MlxError::ExecutorClosed)?;
        let (res_tx, res_rx) = mpsc::sync_channel::<Result<R, MlxError>>(1);
        let task: GpuTask = Box::new(move || {
            let outcome = f();
            let _ = res_tx.send(outcome);
        });
        tx.send(task).map_err(|_| MlxError::ExecutorClosed)?;
        Ok(GpuJob { rx: res_rx })
    }
}

/// Pending job submitted to [`MlxGpuExecutor::submit`].
pub struct GpuJob<R> {
    rx: Receiver<Result<R, MlxError>>,
}

impl<R> GpuJob<R> {
    /// Waits for the submitted GPU closure to finish and returns its result.
    pub fn wait(self) -> Result<R, MlxError> {
        self.rx.recv().map_err(|_| MlxError::ExecutorClosed)?
    }
}

impl Drop for MlxGpuExecutor {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.handle.take()
            && handle.thread().id() != thread::current().id()
        {
            let _ = handle.join();
        }
    }
}

/// Probes the host Apple Silicon [`HardwareProfile`] via `rumlx-core` and MLX Metal.
///
/// Ensure [`init_embedded_mlx_runtime`] has been called first.
pub fn probe_hardware_profile() -> Result<HardwareProfile, MlxError> {
    let chip_name = read_chip_name();
    let total_ram_bytes = read_total_ram_bytes()?;
    let metal_wired_limit_bytes = device_recommended_max_working_set_size();
    let has_metal4_nax = has_metal4_nax();
    Ok(HardwareProfile {
        chip_name,
        total_ram_bytes,
        metal_wired_limit_bytes,
        has_metal4_nax,
    })
}

/// Computes a safe wired Metal memory limit leaving at least 5% OS headroom
/// and clamping against `MTLDevice.recommendedMaxWorkingSetSize`.
pub fn recommended_safe_wired_limit(total_ram_bytes: u64) -> u64 {
    let os_headroom_cap = total_ram_bytes.saturating_mul(95) / 100;
    let metal_cap = device_recommended_max_working_set_size();
    if metal_cap > 0 {
        metal_cap.min(os_headroom_cap)
    } else {
        os_headroom_cap
    }
}
