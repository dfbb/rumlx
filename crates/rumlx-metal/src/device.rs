use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::sync::{Arc, OnceLock};

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};

use crate::buffer::{MetalBuffer, MetalBufferPool};
use crate::{BASE_METALLIB_BYTES, MetalError, NAX_METALLIB_BYTES, NAX_REG_SOURCE};

/// Cooperative-tensor fragment layout probed at runtime on macOS 26+ Apple Silicon GPUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum FragmentLayout {
    /// `mpp::tensor_ops` is not available or uses an unrecognized layout (use Metal 3.1 + MPS).
    #[default]
    Unknown = 0,
    /// Apple M5 / M6+ Neural Accelerators (4 consecutive columns per lane per row).
    Consecutive = 1,
    /// Apple M1–M4 on macOS 26+ (`mpp::tensor_ops` pairs layout: columns c, c+1, c+8, c+9).
    Pairs = 2,
}

impl FragmentLayout {
    fn from_raw(v: u32) -> Self {
        match v {
            1 => Self::Consecutive,
            2 => Self::Pairs,
            _ => Self::Unknown,
        }
    }

    pub fn supports_tensor_ops(self) -> bool {
        self != Self::Unknown
    }
}

/// Hardware capability summary probed from the system's Apple Silicon Metal GPU.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetalDeviceInfo {
    pub name: String,
    pub recommended_max_working_set_size: u64,
    pub has_metal4_nax: bool,
    pub architecture_gen: u32,
    #[serde(default)]
    pub fragment_layout: FragmentLayout,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawMetalDeviceInfo {
    name: [c_char; 256],
    recommended_max_working_set_size: u64,
    max_buffer_length: u64,
    architecture_gen: u32,
    has_metal4_nax: u32,
    fragment_layout: u32,
}

impl Default for RawMetalDeviceInfo {
    fn default() -> Self {
        Self {
            name: [0; 256],
            recommended_max_working_set_size: 0,
            max_buffer_length: 0,
            architecture_gen: 0,
            has_metal4_nax: 0,
            fragment_layout: 0,
        }
    }
}

impl RawMetalDeviceInfo {
    fn into_public(self) -> MetalDeviceInfo {
        // SAFETY: `self.name` is always NUL-terminated by `snprintf` in `metal_bridge.m`.
        let name = unsafe { CStr::from_ptr(self.name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        MetalDeviceInfo {
            name,
            recommended_max_working_set_size: self.recommended_max_working_set_size,
            has_metal4_nax: self.has_metal4_nax != 0,
            architecture_gen: self.architecture_gen,
            fragment_layout: FragmentLayout::from_raw(self.fragment_layout),
        }
    }
}

#[repr(C)]
pub(crate) struct RawMetalCtx {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct RawMetalStream {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RawMetalBinding {
    pub buffer: *mut c_void,
    pub bytes: *const c_void,
    pub offset_or_len: usize,
    pub index: u32,
}

/// Matrix data type supported by MPS GEMM (`gemm_fp16_mps` / `gemm_f32_mps` / `gemm_fp16_to_f32_mps`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MpsGemmDtype {
    Float16 = 0,
    Float32 = 1,
}

/// Descriptor for a single Metal compute shader `[[buffer(index)]]` binding.
pub enum KernelBinding<'a> {
    Buffer {
        buffer: &'a MetalBuffer,
        offset: usize,
        index: u32,
    },
    Bytes {
        data: &'a [u8],
        index: u32,
    },
}

#[cfg(target_os = "macos")]
pub(crate) type MetalDeallocatorFn = extern "C" fn(*mut c_void);
#[cfg(target_os = "macos")]
type MetalCompletedFn = extern "C" fn(*mut c_void);

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn rumlx_metal_probe(
        info: *mut RawMetalDeviceInfo,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;

    fn rumlx_metal_ctx_create_ex(
        base_lib: *const u8,
        base_len: usize,
        nax_lib: *const u8,
        nax_len: usize,
        nax_reg_src: *const c_char,
        nax_reg_src_len: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut RawMetalCtx;

    fn rumlx_metal_ctx_destroy(ctx: *mut RawMetalCtx);

    fn rumlx_metal_ctx_info(ctx: *const RawMetalCtx, out: *mut RawMetalDeviceInfo);

    fn rumlx_metal_ctx_current_allocated_bytes(ctx: *const RawMetalCtx) -> u64;

    fn rumlx_metal_ctx_has_nax_library(ctx: *const RawMetalCtx) -> c_int;

    pub(crate) fn rumlx_metal_ctx_device_handle(ctx: *const RawMetalCtx) -> *mut c_void;

    pub(crate) fn rumlx_metal_buffer_alloc(
        ctx: *mut RawMetalCtx,
        bytes: usize,
        private_storage: c_int,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;

    pub(crate) fn rumlx_metal_buffer_wrap_nocopy(
        ctx: *mut RawMetalCtx,
        addr: *mut c_void,
        bytes: usize,
        deallocator: Option<MetalDeallocatorFn>,
        user_data: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;

    pub(crate) fn rumlx_metal_buffer_set_purgeable(buf: *mut c_void, state: c_int) -> c_int;

    pub(crate) fn rumlx_metal_buffer_contents(buf: *mut c_void) -> *mut c_void;
    pub(crate) fn rumlx_metal_buffer_length(buf: *mut c_void) -> usize;
    pub(crate) fn rumlx_metal_buffer_release(buf: *mut c_void);

    fn rumlx_metal_pipeline_resolve(
        ctx: *mut RawMetalCtx,
        kernel_name: *const c_char,
        use_nax_lib: c_int,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;

    fn rumlx_metal_pipeline_release(pso: *mut c_void);

    fn rumlx_metal_stream_create(
        ctx: *mut RawMetalCtx,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut RawMetalStream;

    fn rumlx_metal_stream_destroy(stream: *mut RawMetalStream);

    fn rumlx_metal_stream_commit(
        stream: *mut RawMetalStream,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;

    fn rumlx_metal_stream_add_completed_handler(
        stream: *mut RawMetalStream,
        callback: MetalCompletedFn,
        user_data: *mut c_void,
        commit_now: c_int,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;

    fn rumlx_metal_stream_sync(
        stream: *mut RawMetalStream,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;

    fn rumlx_metal_stream_dispatch_pso(
        stream: *mut RawMetalStream,
        pso: *mut c_void,
        bindings: *const RawMetalBinding,
        num_bindings: usize,
        tg_mem_bytes: usize,
        tg_mem_index: u32,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        tpg_x: u32,
        tpg_y: u32,
        tpg_z: u32,
        dispatch_threads: c_int,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;

    fn rumlx_metal_stream_mps_gemm_ex(
        stream: *mut RawMetalStream,
        buf_a: *mut c_void,
        off_a: usize,
        buf_b: *mut c_void,
        off_b: usize,
        buf_c: *mut c_void,
        off_c: usize,
        m: u32,
        n: u32,
        k: u32,
        lda: u32,
        ldb: u32,
        ldc: u32,
        transpose_a: c_int,
        transpose_b: c_int,
        alpha: f64,
        beta: f64,
        dtype_in: c_int,
        dtype_out: c_int,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;
}

pub(crate) fn extract_err(buf: &[c_char]) -> String {
    // SAFETY: `buf` is zero-initialized and populated by `vsnprintf`.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn apply_nax_override(mut info: MetalDeviceInfo) -> MetalDeviceInfo {
    if rumlx_core::is_nax_force_disabled() {
        info.has_metal4_nax = false;
        info.fragment_layout = FragmentLayout::Unknown;
    }
    info
}

/// Probes the default Apple Silicon Metal GPU for working set limits and dynamic
/// `mpp::tensor_ops` / Metal 4 NAX capability across M1–M6 Macs.
///
/// Respects runtime override `RUMLX_FORCE_DISABLE_NAX=1` (matching `rumlx-mlx`), forcing
/// `has_metal4_nax = false` and `fragment_layout = FragmentLayout::Unknown` for deterministic
/// M1–M4 MPS fallback testing on M5/M6 hardware.
pub fn probe_metal_device() -> Result<MetalDeviceInfo, MetalError> {
    #[cfg(target_os = "macos")]
    {
        let mut raw = RawMetalDeviceInfo::default();
        let mut err = [0 as c_char; 512];
        // SAFETY: valid pointers to stack-allocated structs.
        let ok = unsafe { rumlx_metal_probe(&mut raw, err.as_mut_ptr(), err.len()) };
        if ok == 0 {
            return Err(MetalError::Device(extract_err(&err)));
        }
        Ok(apply_nax_override(raw.into_public()))
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err(MetalError::Device(
            "Metal runtime is only available on macOS".to_string(),
        ))
    }
}

/// Canonical host hardware + Metal GPU probe result shared by the Control Plane, CLI, and
/// non-MLX Modality Workers (`rumlx-video`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostHardwareProbe {
    pub profile: rumlx_core::HardwareProfile,
    pub gpu_name: String,
    pub architecture_gen: u32,
}

/// Probes host Apple Silicon unified memory and Metal GPU capabilities with safe fallbacks
/// (`recommended_max_working_set_size > 0` guard and `"Apple Silicon"` chip fallback).
pub fn probe_host_hardware() -> HostHardwareProbe {
    let chip_name = rumlx_core::read_chip_name();
    let total_ram_bytes = rumlx_core::read_total_ram_bytes().unwrap_or(16 * rumlx_core::GIB);

    match probe_metal_device() {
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
            HostHardwareProbe {
                profile: rumlx_core::HardwareProfile {
                    chip_name: resolved_chip,
                    total_ram_bytes,
                    metal_wired_limit_bytes: wired_limit,
                    has_metal4_nax: metal.has_metal4_nax,
                },
                gpu_name: metal.name,
                architecture_gen: metal.architecture_gen,
            }
        }
        Err(_) => HostHardwareProbe {
            profile: rumlx_core::HardwareProfile {
                chip_name: chip_name.clone(),
                total_ram_bytes,
                metal_wired_limit_bytes: total_ram_bytes * 3 / 4,
                has_metal4_nax: false,
            },
            gpu_name: chip_name,
            architecture_gen: 0,
        },
    }
}

/// Convenience wrapper returning only the canonical [`rumlx_core::HardwareProfile`].
pub fn probe_hardware_profile() -> rumlx_core::HardwareProfile {
    probe_host_hardware().profile
}

struct PipelineInner {
    raw: *mut c_void,
}

// SAFETY: `MTLComputePipelineState` is immutable and thread-safe once compiled.
unsafe impl Send for PipelineInner {}
unsafe impl Sync for PipelineInner {}

impl Drop for PipelineInner {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if !self.raw.is_null() {
            // SAFETY: owned retained `MTLComputePipelineState` from `rumlx_metal_pipeline_resolve`.
            unsafe { rumlx_metal_pipeline_release(self.raw) };
        }
    }
}

/// Pre-resolved, zero-overhead handle to a compiled `MTLComputePipelineState`.
#[derive(Clone)]
pub struct PipelineHandle {
    inner: Arc<PipelineInner>,
}

impl PipelineHandle {
    pub(crate) fn raw_ptr(&self) -> *mut c_void {
        self.inner.raw
    }
}

pub(crate) struct ContextInner {
    pub(crate) raw: *mut RawMetalCtx,
    pub(crate) info: MetalDeviceInfo,
    pub(crate) max_buffer_length: u64,
    pipelines: RwLock<HashMap<(bool, String), PipelineHandle>>,
    default_pool: OnceLock<MetalBufferPool>,
}

// SAFETY: Objective-C `MTLDevice`, `MTLCommandQueue`, `MTLLibrary`, and the synchronized
// pipeline/MPS caches inside `RumlxMetalContextObj` are thread-safe.
unsafe impl Send for ContextInner {}
unsafe impl Sync for ContextInner {}

impl Drop for ContextInner {
    fn drop(&mut self) {
        // Release default pool buffers and cached pipelines before destroying the Metal context.
        let _ = self.default_pool.take();
        self.pipelines.write().clear();
        #[cfg(target_os = "macos")]
        if !self.raw.is_null() {
            // SAFETY: owned pointer created by `rumlx_metal_ctx_create`.
            unsafe { rumlx_metal_ctx_destroy(self.raw) };
        }
    }
}

/// Thread-safe handle to the Metal device, command queue, embedded shader libraries,
/// pre-resolved compute pipeline cache, cached MPS matrix products, and reusable buffer pool.
#[derive(Clone)]
pub struct MetalContext {
    pub(crate) inner: Arc<ContextInner>,
}

impl MetalContext {
    /// Initializes the Metal runtime, loading `rumlx_base.metallib` unconditionally and
    /// `rumlx_nax.metallib` when the runtime `FragmentLayout` probe detects `mpp::tensor_ops`.
    pub fn new() -> Result<Self, MetalError> {
        #[cfg(target_os = "macos")]
        {
            let mut err = [0 as c_char; 1024];
            let disable_nax = rumlx_core::is_nax_force_disabled();
            let (nax_ptr, nax_len, nax_reg_ptr, nax_reg_len) = if disable_nax {
                (std::ptr::null(), 0, std::ptr::null(), 0)
            } else {
                (
                    NAX_METALLIB_BYTES.as_ptr(),
                    NAX_METALLIB_BYTES.len(),
                    NAX_REG_SOURCE.as_ptr().cast::<c_char>(),
                    NAX_REG_SOURCE.len(),
                )
            };
            // SAFETY: static embedded slices remain valid for the duration of the call.
            let raw = unsafe {
                rumlx_metal_ctx_create_ex(
                    BASE_METALLIB_BYTES.as_ptr(),
                    BASE_METALLIB_BYTES.len(),
                    nax_ptr,
                    nax_len,
                    nax_reg_ptr,
                    nax_reg_len,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if raw.is_null() {
                return Err(MetalError::Device(extract_err(&err)));
            }
            let mut raw_info = RawMetalDeviceInfo::default();
            // SAFETY: `raw` is non-null and valid.
            unsafe { rumlx_metal_ctx_info(raw, &mut raw_info) };
            let max_buffer_length = raw_info.max_buffer_length;
            let info = apply_nax_override(raw_info.into_public());
            Ok(Self {
                inner: Arc::new(ContextInner {
                    raw,
                    info,
                    max_buffer_length,
                    pipelines: RwLock::new(HashMap::with_capacity(64)),
                    default_pool: OnceLock::new(),
                }),
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (BASE_METALLIB_BYTES, NAX_METALLIB_BYTES);
            Err(MetalError::Device(
                "Metal runtime is only available on macOS".to_string(),
            ))
        }
    }

    pub fn device_info(&self) -> &MetalDeviceInfo {
        &self.inner.info
    }

    /// Returns the number of live strong [`MetalContext`] references sharing this underlying
    /// Metal device context (useful for verifying zero reference cycles with `default_pool`).
    pub fn strong_count(&self) -> usize {
        Arc::strong_count(&self.inner)
    }

    pub fn has_metal4_nax(&self) -> bool {
        self.inner.info.has_metal4_nax
    }

    /// Cooperative-tensor register fragment layout probed on this GPU.
    pub fn fragment_layout(&self) -> FragmentLayout {
        self.inner.info.fragment_layout
    }

    /// Returns `true` if `rumlx_nax.metallib` was actually loaded into the device
    /// and NAX is not force-disabled via `RUMLX_FORCE_DISABLE_NAX`.
    pub fn has_nax_library(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            if !self.inner.info.has_metal4_nax {
                return false;
            }
            // SAFETY: `self.inner.raw` is valid for `&self`.
            unsafe { rumlx_metal_ctx_has_nax_library(self.inner.raw) != 0 }
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn raw_device_ptr(&self) -> *mut c_void {
        // SAFETY: `self.inner.raw` is valid for `&self`.
        unsafe { rumlx_metal_ctx_device_handle(self.inner.raw) }
    }

    pub fn max_buffer_length(&self) -> u64 {
        self.inner.max_buffer_length
    }

    pub fn current_allocated_bytes(&self) -> u64 {
        #[cfg(target_os = "macos")]
        {
            // SAFETY: `self.inner.raw` is valid for `&self`.
            unsafe { rumlx_metal_ctx_current_allocated_bytes(self.inner.raw) }
        }
        #[cfg(not(target_os = "macos"))]
        {
            0
        }
    }

    /// Resolves and caches a [`PipelineHandle`] for zero-overhead repeated dispatches.
    pub fn pipeline(
        &self,
        kernel_name: &str,
        use_nax_lib: bool,
    ) -> Result<PipelineHandle, MetalError> {
        {
            let guard = self.inner.pipelines.read();
            if let Some(handle) = guard.get(&(use_nax_lib, kernel_name.to_string())) {
                return Ok(handle.clone());
            }
        }
        #[cfg(target_os = "macos")]
        {
            if use_nax_lib && !self.has_nax_library() {
                return Err(MetalError::NaxUnsupported(self.device_info().name.clone()));
            }
            let c_name = CString::new(kernel_name)
                .map_err(|_| MetalError::Kernel(format!("invalid kernel name: {kernel_name}")))?;
            let mut err = [0 as c_char; 512];
            // SAFETY: valid pointers for synchronous pipeline lookup/compilation.
            let raw = unsafe {
                rumlx_metal_pipeline_resolve(
                    self.inner.raw,
                    c_name.as_ptr(),
                    i32::from(use_nax_lib),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if raw.is_null() {
                return Err(MetalError::Kernel(extract_err(&err)));
            }
            let handle = PipelineHandle {
                inner: Arc::new(PipelineInner { raw }),
            };
            let mut guard = self.inner.pipelines.write();
            let entry = guard
                .entry((use_nax_lib, kernel_name.to_string()))
                .or_insert_with(|| handle.clone());
            Ok(entry.clone())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (kernel_name, use_nax_lib);
            Err(MetalError::Device("macOS only".to_string()))
        }
    }

    /// Returns the context's shared bucketed [`MetalBufferPool`] (capped at `min(workingSet/2, 8 GiB)`).
    pub fn buffer_pool(&self) -> &MetalBufferPool {
        self.inner
            .default_pool
            .get_or_init(|| MetalBufferPool::with_default_limit(self))
    }

    /// Creates a new single-stream batched command encoder bound to this context.
    pub fn new_stream(&self) -> Result<MetalCommandStream, MetalError> {
        MetalCommandStream::new(self)
    }

    /// Allocates a zero-initialized shared (CPU + GPU unified memory) Metal buffer.
    pub fn alloc_shared(&self, bytes: usize) -> Result<MetalBuffer, MetalError> {
        MetalBuffer::alloc_shared(self, bytes)
    }

    /// Allocates a shared Metal buffer WITHOUT CPU zero-fill page faults (ideal for GPU outputs).
    pub fn alloc_shared_uninit(&self, bytes: usize) -> Result<MetalBuffer, MetalError> {
        MetalBuffer::alloc_shared_uninit(self, bytes)
    }

    /// Allocates a GPU-private Metal buffer (fast scratch / intermediate tensors).
    pub fn alloc_private(&self, bytes: usize) -> Result<MetalBuffer, MetalError> {
        MetalBuffer::alloc_private(self, bytes)
    }

    /// Allocates a shared Metal buffer initialized from a typed POD slice.
    pub fn buffer_from_slice<T: bytemuck::Pod>(
        &self,
        data: &[T],
    ) -> Result<MetalBuffer, MetalError> {
        MetalBuffer::from_slice(self, data)
    }

    /// Maps a file read-only into a zero-copy unified-memory [`MetalBuffer`] via `mmap` +
    /// `newBufferWithBytesNoCopy`.
    pub fn new_buffer_mmap_nocopy(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<MetalBuffer, MetalError> {
        MetalBuffer::new_buffer_mmap_nocopy(self, path)
    }
}

/// Single-stream batched Metal command encoder that keeps consecutive compute dispatches
/// in a single `MTLComputeCommandEncoder` and submits per-stage command buffers.
pub struct MetalCommandStream {
    ctx: MetalContext,
    raw: *mut RawMetalStream,
}

// SAFETY: A `MetalCommandStream` is exclusively owned (`&mut self` for all mutations)
// and may be moved across threads (e.g., to a dedicated GPU worker thread).
unsafe impl Send for MetalCommandStream {}

impl Drop for MetalCommandStream {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if !self.raw.is_null() {
            // SAFETY: owned pointer created by `rumlx_metal_stream_create`.
            unsafe { rumlx_metal_stream_destroy(self.raw) };
        }
    }
}

#[cfg(target_os = "macos")]
extern "C" fn invoke_boxed_completion(user_data: *mut c_void) {
    if !user_data.is_null() {
        // SAFETY: `user_data` was produced by `Box::into_raw(Box::new(callback))` and invoked once.
        let cb: Box<Box<dyn FnOnce() + Send + 'static>> =
            unsafe { Box::from_raw(user_data.cast()) };
        cb();
    }
}

impl MetalCommandStream {
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        #[cfg(target_os = "macos")]
        {
            let mut err = [0 as c_char; 512];
            // SAFETY: `ctx.inner.raw` is valid and retained via `ctx.clone()`.
            let raw =
                unsafe { rumlx_metal_stream_create(ctx.inner.raw, err.as_mut_ptr(), err.len()) };
            if raw.is_null() {
                return Err(MetalError::Kernel(extract_err(&err)));
            }
            Ok(Self {
                ctx: ctx.clone(),
                raw,
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = ctx;
            Err(MetalError::Device(
                "Metal runtime is only available on macOS".to_string(),
            ))
        }
    }

    pub fn context(&self) -> &MetalContext {
        &self.ctx
    }

    /// Closes the current encoder (if any) and commits the active command buffer asynchronously.
    pub fn commit(&mut self) -> Result<(), MetalError> {
        #[cfg(target_os = "macos")]
        {
            let mut err = [0 as c_char; 512];
            // SAFETY: `self.raw` is valid for `&mut self`.
            let ok = unsafe { rumlx_metal_stream_commit(self.raw, err.as_mut_ptr(), err.len()) };
            if ok == 0 {
                return Err(MetalError::Kernel(extract_err(&err)));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(MetalError::Device("macOS only".to_string()))
        }
    }

    /// Attaches an asynchronous GPU completion callback to the current command buffer (or commits
    /// a lightweight fence if work is already in flight). If no work is queued or in flight,
    /// `callback` runs immediately before returning.
    pub fn on_completed(
        &mut self,
        commit_now: bool,
        callback: impl FnOnce() + Send + 'static,
    ) -> Result<(), MetalError> {
        #[cfg(target_os = "macos")]
        {
            let boxed: Box<Box<dyn FnOnce() + Send + 'static>> = Box::new(Box::new(callback));
            let user_data = Box::into_raw(boxed).cast::<c_void>();
            let mut err = [0 as c_char; 512];
            // SAFETY: `user_data` is reclaimed inside `invoke_boxed_completion` on success,
            // or reclaimed below on failure.
            let ok = unsafe {
                rumlx_metal_stream_add_completed_handler(
                    self.raw,
                    invoke_boxed_completion,
                    user_data,
                    i32::from(commit_now),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if ok == 0 {
                // SAFETY: bridge failed before attaching callback, so reclaim box now.
                unsafe {
                    let _ = Box::from_raw(user_data.cast::<Box<dyn FnOnce() + Send + 'static>>());
                }
                return Err(MetalError::Kernel(extract_err(&err)));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (commit_now, callback);
            Err(MetalError::Device("macOS only".to_string()))
        }
    }

    /// Commits any open work and blocks until all pending command buffers on this stream finish.
    pub fn sync(&mut self) -> Result<(), MetalError> {
        #[cfg(target_os = "macos")]
        {
            let mut err = [0 as c_char; 512];
            // SAFETY: `self.raw` is valid for `&mut self`.
            let ok = unsafe { rumlx_metal_stream_sync(self.raw, err.as_mut_ptr(), err.len()) };
            if ok == 0 {
                return Err(MetalError::Kernel(extract_err(&err)));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(MetalError::Device("macOS only".to_string()))
        }
    }

    /// Dispatches a compute kernel by threadgroup grid `(gx, gy, gz)` and threadgroup size `(tx, ty, tz)`.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_threadgroups(
        &mut self,
        kernel_name: &str,
        use_nax_lib: bool,
        bindings: &[KernelBinding<'_>],
        tg_mem: Option<(usize, u32)>,
        grid: (u32, u32, u32),
        threads_per_group: (u32, u32, u32),
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline(kernel_name, use_nax_lib)?;
        self.dispatch_pso_impl(&pso, bindings, tg_mem, grid, threads_per_group, false)
    }

    /// Dispatches a compute kernel by non-uniform thread count `(gx, gy, gz)` and threadgroup size `(tx, ty, tz)`.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_threads(
        &mut self,
        kernel_name: &str,
        use_nax_lib: bool,
        bindings: &[KernelBinding<'_>],
        tg_mem: Option<(usize, u32)>,
        grid_threads: (u32, u32, u32),
        threads_per_group: (u32, u32, u32),
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline(kernel_name, use_nax_lib)?;
        self.dispatch_pso_impl(&pso, bindings, tg_mem, grid_threads, threads_per_group, true)
    }

    /// Dispatches a pre-resolved [`PipelineHandle`] by threadgroups with zero string/lock overhead.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_pipeline_threadgroups(
        &mut self,
        pipeline: &PipelineHandle,
        bindings: &[KernelBinding<'_>],
        tg_mem: Option<(usize, u32)>,
        grid: (u32, u32, u32),
        threads_per_group: (u32, u32, u32),
    ) -> Result<(), MetalError> {
        self.dispatch_pso_impl(pipeline, bindings, tg_mem, grid, threads_per_group, false)
    }

    /// Dispatches a pre-resolved [`PipelineHandle`] by threads with zero string/lock overhead.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_pipeline_threads(
        &mut self,
        pipeline: &PipelineHandle,
        bindings: &[KernelBinding<'_>],
        tg_mem: Option<(usize, u32)>,
        grid_threads: (u32, u32, u32),
        threads_per_group: (u32, u32, u32),
    ) -> Result<(), MetalError> {
        self.dispatch_pso_impl(pipeline, bindings, tg_mem, grid_threads, threads_per_group, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_pso_impl(
        &mut self,
        pipeline: &PipelineHandle,
        bindings: &[KernelBinding<'_>],
        tg_mem: Option<(usize, u32)>,
        grid: (u32, u32, u32),
        tpg: (u32, u32, u32),
        dispatch_threads: bool,
    ) -> Result<(), MetalError> {
        #[cfg(target_os = "macos")]
        {
            let convert = |b: &KernelBinding<'_>| match b {
                KernelBinding::Buffer {
                    buffer,
                    offset,
                    index,
                } => RawMetalBinding {
                    buffer: buffer.raw_ptr(),
                    bytes: std::ptr::null(),
                    offset_or_len: *offset,
                    index: *index,
                },
                KernelBinding::Bytes { data, index } => RawMetalBinding {
                    buffer: std::ptr::null_mut(),
                    bytes: data.as_ptr().cast::<c_void>(),
                    offset_or_len: data.len(),
                    index: *index,
                },
            };

            let mut stack_buf = [RawMetalBinding {
                buffer: std::ptr::null_mut(),
                bytes: std::ptr::null(),
                offset_or_len: 0,
                index: 0,
            }; 16];
            let heap_buf: Vec<RawMetalBinding>;
            let raw_slice: &[RawMetalBinding] = if bindings.len() <= stack_buf.len() {
                for (dst, src) in stack_buf.iter_mut().zip(bindings.iter()) {
                    *dst = convert(src);
                }
                &stack_buf[..bindings.len()]
            } else {
                heap_buf = bindings.iter().map(convert).collect();
                &heap_buf
            };

            let (tg_bytes, tg_idx) = tg_mem.unwrap_or((0, 0));
            let mut err = [0 as c_char; 512];
            // SAFETY: all pointers remain valid for the duration of this synchronous encode call.
            let ok = unsafe {
                rumlx_metal_stream_dispatch_pso(
                    self.raw,
                    pipeline.raw_ptr(),
                    raw_slice.as_ptr(),
                    raw_slice.len(),
                    tg_bytes,
                    tg_idx,
                    grid.0,
                    grid.1,
                    grid.2,
                    tpg.0,
                    tpg.1,
                    tpg.2,
                    i32::from(dispatch_threads),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if ok == 0 {
                return Err(MetalError::Kernel(extract_err(&err)));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (pipeline, bindings, tg_mem, grid, tpg, dispatch_threads);
            Err(MetalError::Device("macOS only".to_string()))
        }
    }

    /// Encodes `C = alpha * op(A) * op(B) + beta * C` using cached `MPSMatrixMultiplication`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_mps_gemm(
        &mut self,
        a: &MetalBuffer,
        off_a: usize,
        b: &MetalBuffer,
        off_b: usize,
        c: &MetalBuffer,
        off_c: usize,
        m: u32,
        n: u32,
        k: u32,
        lda: u32,
        ldb: u32,
        ldc: u32,
        transpose_a: bool,
        transpose_b: bool,
        alpha: f64,
        beta: f64,
        dtype: MpsGemmDtype,
    ) -> Result<(), MetalError> {
        self.encode_mps_gemm_ex(
            a,
            off_a,
            b,
            off_b,
            c,
            off_c,
            m,
            n,
            k,
            lda,
            ldb,
            ldc,
            transpose_a,
            transpose_b,
            alpha,
            beta,
            dtype,
            dtype,
        )
    }

    /// Extended cached `MPSMatrixMultiplication` supporting mixed input/output dtypes
    /// (e.g., `Float16` inputs accumulating directly into `Float32` output).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_mps_gemm_ex(
        &mut self,
        a: &MetalBuffer,
        off_a: usize,
        b: &MetalBuffer,
        off_b: usize,
        c: &MetalBuffer,
        off_c: usize,
        m: u32,
        n: u32,
        k: u32,
        lda: u32,
        ldb: u32,
        ldc: u32,
        transpose_a: bool,
        transpose_b: bool,
        alpha: f64,
        beta: f64,
        dtype_in: MpsGemmDtype,
        dtype_out: MpsGemmDtype,
    ) -> Result<(), MetalError> {
        #[cfg(target_os = "macos")]
        {
            let mut err = [0 as c_char; 512];
            // SAFETY: buffer handles remain valid during encoding and are retained by Metal until command completion.
            let ok = unsafe {
                rumlx_metal_stream_mps_gemm_ex(
                    self.raw,
                    a.raw_ptr(),
                    off_a,
                    b.raw_ptr(),
                    off_b,
                    c.raw_ptr(),
                    off_c,
                    m,
                    n,
                    k,
                    lda,
                    ldb,
                    ldc,
                    i32::from(transpose_a),
                    i32::from(transpose_b),
                    alpha,
                    beta,
                    dtype_in as c_int,
                    dtype_out as c_int,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if ok == 0 {
                return Err(MetalError::Kernel(extract_err(&err)));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (
                a, off_a, b, off_b, c, off_c, m, n, k, lda, ldb, ldc, transpose_a, transpose_b,
                alpha, beta, dtype_in, dtype_out,
            );
            Err(MetalError::Device("macOS only".to_string()))
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::buffer::{MetalBufferPool, StorageMode};

    #[test]
    fn test_metal_context_drops_cleanly_without_buffer_pool_cycle() {
        let ctx = MetalContext::new().expect("MetalContext::new");
        let weak = Arc::downgrade(&ctx.inner);

        // Initialize `ContextInner::default_pool`, acquire and recycle both Shared & Private buffers,
        // and create a standalone `MetalBufferPool` + plain `MetalBuffer`.
        let default_pool = ctx.buffer_pool().clone();
        let standalone_pool = MetalBufferPool::new(&ctx, 8 * 1024 * 1024);
        let standalone_buf = ctx.alloc_shared(4096).expect("alloc_shared");
        {
            let b1 = default_pool
                .acquire_pooled(16 * 1024, StorageMode::Shared)
                .expect("acquire_pooled shared");
            let b2 = default_pool
                .acquire_pooled(32 * 1024, StorageMode::Private)
                .expect("acquire_pooled private");
            let b3 = standalone_pool
                .acquire_pooled(8 * 1024, StorageMode::Shared)
                .expect("standalone acquire_pooled");
            assert_eq!(
                ctx.strong_count(),
                1,
                "neither default_pool, standalone_pool, nor MetalBuffers may retain ContextInner"
            );
            drop((b1, b2, b3));
        }
        assert!(default_pool.stats().pooled_count >= 2);
        assert_eq!(
            ctx.strong_count(),
            1,
            "returning buffers to default_pool must not create a strong reference cycle"
        );
        assert_eq!(weak.strong_count(), 1);

        // Dropping the sole `MetalContext` must immediately destroy `ContextInner` (strong_count -> 0)
        // even while `default_pool`, `standalone_pool`, and `standalone_buf` are still in scope.
        drop(ctx);
        assert_eq!(
            weak.strong_count(),
            0,
            "ContextInner leaked via strong reference cycle after MetalContext::drop"
        );
        assert!(weak.upgrade().is_none());

        // Attempting a fresh uncached allocation on a pool whose context dropped must fail cleanly.
        assert!(
            standalone_pool
                .acquire(256 * 1024, StorageMode::Shared)
                .is_err()
        );
        drop((standalone_buf, standalone_pool, default_pool));
    }
}
