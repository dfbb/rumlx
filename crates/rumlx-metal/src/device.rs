use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::{BASE_METALLIB_BYTES, MetalError, NAX_METALLIB_BYTES};

/// Hardware capability summary probed from the system's Apple Silicon Metal GPU.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetalDeviceInfo {
    pub name: String,
    pub recommended_max_working_set_size: u64,
    pub has_metal4_nax: bool,
    pub architecture_gen: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawMetalDeviceInfo {
    name: [c_char; 256],
    recommended_max_working_set_size: u64,
    max_buffer_length: u64,
    architecture_gen: u32,
    has_metal4_nax: u32,
}

impl Default for RawMetalDeviceInfo {
    fn default() -> Self {
        Self {
            name: [0; 256],
            recommended_max_working_set_size: 0,
            max_buffer_length: 0,
            architecture_gen: 0,
            has_metal4_nax: 0,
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

/// Matrix data type supported by MPS GEMM (`gemm_fp16_mps` / `gemm_f32_mps`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MpsGemmDtype {
    Float16 = 0,
    Float32 = 1,
}

/// Descriptor for a single Metal compute shader `[[buffer(index)]]` binding.
pub enum KernelBinding<'a> {
    Buffer {
        buffer: &'a crate::MetalBuffer,
        offset: usize,
        index: u32,
    },
    Bytes {
        data: &'a [u8],
        index: u32,
    },
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn rumlx_metal_probe(
        info: *mut RawMetalDeviceInfo,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;

    fn rumlx_metal_ctx_create(
        base_lib: *const u8,
        base_len: usize,
        nax_lib: *const u8,
        nax_len: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut RawMetalCtx;

    fn rumlx_metal_ctx_destroy(ctx: *mut RawMetalCtx);

    fn rumlx_metal_ctx_info(ctx: *const RawMetalCtx, out: *mut RawMetalDeviceInfo);

    fn rumlx_metal_ctx_current_allocated_bytes(ctx: *const RawMetalCtx) -> u64;

    fn rumlx_metal_ctx_has_nax_library(ctx: *const RawMetalCtx) -> c_int;

    pub(crate) fn rumlx_metal_buffer_alloc(
        ctx: *mut RawMetalCtx,
        bytes: usize,
        private_storage: c_int,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;

    pub(crate) fn rumlx_metal_buffer_contents(buf: *mut c_void) -> *mut c_void;
    pub(crate) fn rumlx_metal_buffer_length(buf: *mut c_void) -> usize;
    pub(crate) fn rumlx_metal_buffer_release(buf: *mut c_void);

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

    fn rumlx_metal_stream_sync(
        stream: *mut RawMetalStream,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;

    fn rumlx_metal_stream_dispatch(
        stream: *mut RawMetalStream,
        kernel_name: *const c_char,
        use_nax_lib: c_int,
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

    fn rumlx_metal_stream_mps_gemm(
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
        dtype: c_int,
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

/// Probes the default Apple Silicon Metal GPU for working set limits and Metal 4 NAX capability.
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
        Ok(raw.into_public())
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err(MetalError::Device(
            "Metal runtime is only available on macOS".to_string(),
        ))
    }
}

pub(crate) struct ContextInner {
    pub(crate) raw: *mut RawMetalCtx,
    pub(crate) info: MetalDeviceInfo,
    pub(crate) max_buffer_length: u64,
}

// SAFETY: Objective-C `MTLDevice`, `MTLCommandQueue`, `MTLLibrary`, and the synchronized
// pipeline cache inside `RumlxMetalContextObj` are thread-safe.
unsafe impl Send for ContextInner {}
unsafe impl Sync for ContextInner {}

impl Drop for ContextInner {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if !self.raw.is_null() {
            // SAFETY: owned pointer created by `rumlx_metal_ctx_create`.
            unsafe { rumlx_metal_ctx_destroy(self.raw) };
        }
    }
}

/// Thread-safe handle to the Metal device, command queue, embedded shader libraries,
/// and cached compute pipeline states.
#[derive(Clone)]
pub struct MetalContext {
    pub(crate) inner: Arc<ContextInner>,
}

impl MetalContext {
    /// Initializes the Metal runtime, loading `rumlx_base.metallib` unconditionally and
    /// `rumlx_nax.metallib` **only** when `has_metal4_nax == true`.
    pub fn new() -> Result<Self, MetalError> {
        #[cfg(target_os = "macos")]
        {
            let mut err = [0 as c_char; 1024];
            // SAFETY: static embedded slices remain valid for the duration of the call.
            let raw = unsafe {
                rumlx_metal_ctx_create(
                    BASE_METALLIB_BYTES.as_ptr(),
                    BASE_METALLIB_BYTES.len(),
                    NAX_METALLIB_BYTES.as_ptr(),
                    NAX_METALLIB_BYTES.len(),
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
            let info = raw_info.into_public();
            Ok(Self {
                inner: Arc::new(ContextInner {
                    raw,
                    info,
                    max_buffer_length,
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

    pub fn has_metal4_nax(&self) -> bool {
        self.inner.info.has_metal4_nax
    }

    /// Returns `true` if `rumlx_nax.metallib` was actually loaded into the device.
    pub fn has_nax_library(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            // SAFETY: `self.inner.raw` is valid for `&self`.
            unsafe { rumlx_metal_ctx_has_nax_library(self.inner.raw) != 0 }
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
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

    /// Creates a new single-stream batched command encoder bound to this context.
    pub fn new_stream(&self) -> Result<MetalCommandStream, MetalError> {
        MetalCommandStream::new(self)
    }

    /// Allocates a zero-initialized shared (CPU + GPU unified memory) Metal buffer.
    pub fn alloc_shared(&self, bytes: usize) -> Result<crate::MetalBuffer, MetalError> {
        crate::MetalBuffer::alloc_shared(self, bytes)
    }

    /// Allocates a GPU-private Metal buffer (fast scratch / intermediate tensors).
    pub fn alloc_private(&self, bytes: usize) -> Result<crate::MetalBuffer, MetalError> {
        crate::MetalBuffer::alloc_private(self, bytes)
    }

    /// Allocates a shared Metal buffer initialized from a typed POD slice.
    pub fn buffer_from_slice<T: bytemuck::Pod>(
        &self,
        data: &[T],
    ) -> Result<crate::MetalBuffer, MetalError> {
        crate::MetalBuffer::from_slice(self, data)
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
        self.dispatch_impl(
            kernel_name,
            use_nax_lib,
            bindings,
            tg_mem,
            grid,
            threads_per_group,
            false,
        )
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
        self.dispatch_impl(
            kernel_name,
            use_nax_lib,
            bindings,
            tg_mem,
            grid_threads,
            threads_per_group,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_impl(
        &mut self,
        kernel_name: &str,
        use_nax_lib: bool,
        bindings: &[KernelBinding<'_>],
        tg_mem: Option<(usize, u32)>,
        grid: (u32, u32, u32),
        tpg: (u32, u32, u32),
        dispatch_threads: bool,
    ) -> Result<(), MetalError> {
        #[cfg(target_os = "macos")]
        {
            if use_nax_lib && !self.ctx.has_nax_library() {
                return Err(MetalError::NaxUnsupported(self.ctx.device_info().name.clone()));
            }
            let c_name = CString::new(kernel_name)
                .map_err(|_| MetalError::Kernel(format!("invalid kernel name: {kernel_name}")))?;
            let raw_bindings: Vec<RawMetalBinding> = bindings
                .iter()
                .map(|b| match b {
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
                })
                .collect();
            let (tg_bytes, tg_idx) = tg_mem.unwrap_or((0, 0));
            let mut err = [0 as c_char; 512];
            // SAFETY: all pointers remain valid for the duration of this synchronous encode call.
            let ok = unsafe {
                rumlx_metal_stream_dispatch(
                    self.raw,
                    c_name.as_ptr(),
                    i32::from(use_nax_lib),
                    raw_bindings.as_ptr(),
                    raw_bindings.len(),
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
            let _ = (kernel_name, use_nax_lib, bindings, tg_mem, grid, tpg, dispatch_threads);
            Err(MetalError::Device("macOS only".to_string()))
        }
    }

    /// Encodes `C = alpha * op(A) * op(B) + beta * C` using `MPSMatrixMultiplication`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_mps_gemm(
        &mut self,
        a: &crate::MetalBuffer,
        off_a: usize,
        b: &crate::MetalBuffer,
        off_b: usize,
        c: &crate::MetalBuffer,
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
        #[cfg(target_os = "macos")]
        {
            let mut err = [0 as c_char; 512];
            // SAFETY: buffer handles remain valid during encoding and are retained by Metal until command completion.
            let ok = unsafe {
                rumlx_metal_stream_mps_gemm(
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
                    dtype as c_int,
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
                alpha, beta, dtype,
            );
            Err(MetalError::Device("macOS only".to_string()))
        }
    }
}
