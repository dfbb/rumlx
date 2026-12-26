use std::ffi::{CStr, c_int, c_void};
use std::fmt;

use half::{bf16, f16};
use serde::{Deserialize, Serialize};

use crate::error::{MlxError, check_status, clear_last_error, ensure_error_handler_installed};

/// Quantization scheme supported by MLX v0.32.5 (`affine`, `mxfp4`, `nvfp4`, `mxfp8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuantMode {
    #[default]
    Affine,
    Mxfp4,
    Nvfp4,
    Mxfp8,
}

impl QuantMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Affine => "affine",
            Self::Mxfp4 => "mxfp4",
            Self::Nvfp4 => "nvfp4",
            Self::Mxfp8 => "mxfp8",
        }
    }

    pub fn parse(s: &str) -> Result<Self, MlxError> {
        match s.to_ascii_lowercase().as_str() {
            "affine" => Ok(Self::Affine),
            "mxfp4" => Ok(Self::Mxfp4),
            "nvfp4" => Ok(Self::Nvfp4),
            "mxfp8" => Ok(Self::Mxfp8),
            other => Err(MlxError::InvalidArg(format!(
                "unsupported quantization mode: {other}"
            ))),
        }
    }
}

/// Element data type of an [`MlxArray`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    Bool,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Int8,
    Int16,
    Int32,
    Int64,
    Float16,
    Float32,
    Float64,
    BFloat16,
    Complex64,
}

impl Dtype {
    pub fn to_mlx(self) -> mlx_sys::mlx_dtype {
        match self {
            Self::Bool => mlx_sys::mlx_dtype__MLX_BOOL,
            Self::UInt8 => mlx_sys::mlx_dtype__MLX_UINT8,
            Self::UInt16 => mlx_sys::mlx_dtype__MLX_UINT16,
            Self::UInt32 => mlx_sys::mlx_dtype__MLX_UINT32,
            Self::UInt64 => mlx_sys::mlx_dtype__MLX_UINT64,
            Self::Int8 => mlx_sys::mlx_dtype__MLX_INT8,
            Self::Int16 => mlx_sys::mlx_dtype__MLX_INT16,
            Self::Int32 => mlx_sys::mlx_dtype__MLX_INT32,
            Self::Int64 => mlx_sys::mlx_dtype__MLX_INT64,
            Self::Float16 => mlx_sys::mlx_dtype__MLX_FLOAT16,
            Self::Float32 => mlx_sys::mlx_dtype__MLX_FLOAT32,
            Self::Float64 => mlx_sys::mlx_dtype__MLX_FLOAT64,
            Self::BFloat16 => mlx_sys::mlx_dtype__MLX_BFLOAT16,
            Self::Complex64 => mlx_sys::mlx_dtype__MLX_COMPLEX64,
        }
    }

    pub fn from_mlx(raw: mlx_sys::mlx_dtype) -> Self {
        match raw {
            mlx_sys::mlx_dtype__MLX_BOOL => Self::Bool,
            mlx_sys::mlx_dtype__MLX_UINT8 => Self::UInt8,
            mlx_sys::mlx_dtype__MLX_UINT16 => Self::UInt16,
            mlx_sys::mlx_dtype__MLX_UINT32 => Self::UInt32,
            mlx_sys::mlx_dtype__MLX_UINT64 => Self::UInt64,
            mlx_sys::mlx_dtype__MLX_INT8 => Self::Int8,
            mlx_sys::mlx_dtype__MLX_INT16 => Self::Int16,
            mlx_sys::mlx_dtype__MLX_INT32 => Self::Int32,
            mlx_sys::mlx_dtype__MLX_INT64 => Self::Int64,
            mlx_sys::mlx_dtype__MLX_FLOAT16 => Self::Float16,
            mlx_sys::mlx_dtype__MLX_FLOAT32 => Self::Float32,
            mlx_sys::mlx_dtype__MLX_FLOAT64 => Self::Float64,
            mlx_sys::mlx_dtype__MLX_BFLOAT16 => Self::BFloat16,
            mlx_sys::mlx_dtype__MLX_COMPLEX64 => Self::Complex64,
            other => panic!("unknown mlx_dtype value: {other}"),
        }
    }

    pub fn from_safetensors(dt: safetensors::Dtype) -> Result<Self, MlxError> {
        match dt {
            safetensors::Dtype::BOOL => Ok(Self::Bool),
            // Native 1-byte FP8 encodings (`F8_E4M3` weights/NVFP4 scales, `F8_E8M0` MXFP8
            // microscaling exponents) are preserved verbatim as single-byte `UInt8` payloads
            // so downstream FP8 / NVFP4 / MXFP8 decoders consume raw bit patterns losslessly.
            safetensors::Dtype::U8
            | safetensors::Dtype::F8_E4M3
            | safetensors::Dtype::F8_E8M0 => Ok(Self::UInt8),
            safetensors::Dtype::U16 => Ok(Self::UInt16),
            safetensors::Dtype::U32 => Ok(Self::UInt32),
            safetensors::Dtype::U64 => Ok(Self::UInt64),
            safetensors::Dtype::I8 => Ok(Self::Int8),
            safetensors::Dtype::I16 => Ok(Self::Int16),
            safetensors::Dtype::I32 => Ok(Self::Int32),
            safetensors::Dtype::I64 => Ok(Self::Int64),
            safetensors::Dtype::F16 => Ok(Self::Float16),
            safetensors::Dtype::F32 => Ok(Self::Float32),
            safetensors::Dtype::F64 => Ok(Self::Float64),
            safetensors::Dtype::BF16 => Ok(Self::BFloat16),
            other => Err(MlxError::Safetensors(format!(
                "unsupported safetensors dtype: {other:?}"
            ))),
        }
    }

    pub const fn item_size(self) -> usize {
        match self {
            Self::Bool | Self::UInt8 | Self::Int8 => 1,
            Self::UInt16 | Self::Int16 | Self::Float16 | Self::BFloat16 => 2,
            Self::UInt32 | Self::Int32 | Self::Float32 => 4,
            Self::UInt64 | Self::Int64 | Self::Float64 | Self::Complex64 => 8,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(self, Self::Float16 | Self::Float32 | Self::Float64 | Self::BFloat16)
    }
}

impl fmt::Display for Dtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

/// Summary of the active Metal GPU reported by MLX.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalDeviceInfoSummary {
    pub architecture: String,
    pub max_buffer_length: u64,
    pub max_recommended_working_set_size: u64,
    pub memory_size: u64,
}

/// Queries MLX's Metal device metadata.
///
/// Remember to call [`crate::init_embedded_mlx_runtime`] before calling this.
pub fn metal_device_info() -> MetalDeviceInfoSummary {
    ensure_error_handler_installed();
    // SAFETY: Plain C struct return value.
    let raw = unsafe { mlx_sys::mlx_metal_device_info() };
    let arch = unsafe { CStr::from_ptr(raw.architecture.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    MetalDeviceInfoSummary {
        architecture: arch,
        max_buffer_length: raw.max_buffer_length as u64,
        max_recommended_working_set_size: raw.max_recommended_working_set_size as u64,
        memory_size: raw.memory_size as u64,
    }
}

/// Returns `MTLDevice.recommendedMaxWorkingSetSize` reported by MLX Metal.
pub fn device_recommended_max_working_set_size() -> u64 {
    metal_device_info().max_recommended_working_set_size
}

/// RAII wrapper around `mlx_sys::mlx_stream`.
pub struct Stream {
    raw: mlx_sys::mlx_stream,
}

// SAFETY: MLX streams are lightweight handles to thread-safe MLX runtime queues.
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    /// Returns the default GPU stream.
    pub fn gpu() -> Self {
        ensure_error_handler_installed();
        // SAFETY: Always returns a valid owned `mlx_stream`.
        let raw = unsafe { mlx_sys::mlx_default_gpu_stream_new() };
        Self { raw }
    }

    /// Returns the default CPU stream.
    pub fn cpu() -> Self {
        ensure_error_handler_installed();
        // SAFETY: Always returns a valid owned `mlx_stream`.
        let raw = unsafe { mlx_sys::mlx_default_cpu_stream_new() };
        Self { raw }
    }

    /// Returns a newly created dedicated GPU stream.
    pub fn new_gpu() -> Self {
        ensure_error_handler_installed();
        unsafe {
            let dev = mlx_sys::mlx_device_new_type(mlx_sys::mlx_device_type__MLX_GPU, 0);
            let raw = mlx_sys::mlx_stream_new_device(dev);
            mlx_sys::mlx_device_free(dev);
            Self { raw }
        }
    }

    /// Returns the default stream for the current default MLX device (GPU on Apple Silicon).
    pub fn default_device() -> Self {
        Self::gpu()
    }

    #[inline]
    pub(crate) fn raw(&self) -> mlx_sys::mlx_stream {
        self.raw
    }

    /// Synchronizes host execution with all work enqueued on this stream.
    pub fn synchronize(&self) -> Result<(), MlxError> {
        clear_last_error();
        let rc = unsafe { mlx_sys::mlx_synchronize(self.raw) };
        check_status(rc, "mlx_synchronize")
    }
}

impl Clone for Stream {
    fn clone(&self) -> Self {
        unsafe {
            let mut raw = mlx_sys::mlx_stream_new();
            let rc = mlx_sys::mlx_stream_set(&mut raw, self.raw);
            assert_eq!(rc, 0, "mlx_stream_set failed during Stream::clone");
            Self { raw }
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if !self.raw.ctx.is_null() {
            unsafe {
                mlx_sys::mlx_stream_free(self.raw);
            }
            self.raw.ctx = std::ptr::null_mut();
        }
    }
}

impl fmt::Debug for Stream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Stream")
            .field("ctx", &self.raw.ctx)
            .finish()
    }
}

/// Returns a raw handle to the thread-local default GPU stream (lazily initialized
/// after `init_embedded_mlx_runtime`).
#[inline]
pub(crate) fn default_gpu_stream() -> mlx_sys::mlx_stream {
    thread_local! {
        static GPU_STREAM: Stream = Stream::gpu();
    }
    GPU_STREAM.with(|s| s.raw())
}

/// RAII wrapper around `mlx_sys::mlx_array`.
///
/// Cloning an [`MlxArray`] is O(1) (increments the underlying C++ refcount).
/// Use [`MlxArray::deep_copy`] when an independent materialized buffer is required.
pub struct MlxArray {
    raw: mlx_sys::mlx_array,
}

// SAFETY: MLX C++ `array` manages its inner `ArrayDesc` via `std::shared_ptr`
// with atomic reference counts. Callers serialize GPU execution through
// `MlxGpuExecutor`.
unsafe impl Send for MlxArray {}

impl MlxArray {
    #[inline]
    pub(crate) unsafe fn from_raw(raw: mlx_sys::mlx_array) -> Self {
        Self { raw }
    }

    #[inline]
    pub(crate) fn raw(&self) -> mlx_sys::mlx_array {
        self.raw
    }

    /// Returns MLX's unique per-array descriptor identity (`mlx::core::array::id()`).
    #[inline]
    pub fn array_id(&self) -> u64 {
        unsafe { mlx_sys::rumlx_array_id(self.raw) }
    }

    /// Creates an empty placeholder `mlx_array` (used internally as an FFI out-param).
    #[inline]
    pub(crate) fn new_empty_raw() -> mlx_sys::mlx_array {
        unsafe { mlx_sys::mlx_array_new() }
    }

    /// Creates a null `mlx_array` sentinel for optional `/* may be null */` FFI params.
    #[inline]
    pub(crate) fn null_raw() -> mlx_sys::mlx_array {
        mlx_sys::mlx_array {
            ctx: std::ptr::null_mut(),
        }
    }

    pub fn from_bool(val: bool) -> Self {
        ensure_error_handler_installed();
        unsafe { Self::from_raw(mlx_sys::mlx_array_new_bool(val)) }
    }

    pub fn from_i32(val: i32) -> Self {
        ensure_error_handler_installed();
        unsafe { Self::from_raw(mlx_sys::mlx_array_new_int(val)) }
    }

    pub fn from_f32(val: f32) -> Self {
        ensure_error_handler_installed();
        unsafe { Self::from_raw(mlx_sys::mlx_array_new_float32(val)) }
    }

    pub fn from_f64(val: f64) -> Self {
        ensure_error_handler_installed();
        unsafe { Self::from_raw(mlx_sys::mlx_array_new_float64(val)) }
    }

    /// Constructs an array by copying raw little-endian element bytes into MLX.
    pub fn from_raw_bytes(bytes: &[u8], shape: &[i32], dtype: Dtype) -> Result<Self, MlxError> {
        ensure_error_handler_installed();
        let mut count: usize = 1;
        for &d in shape {
            if d < 0 {
                return Err(MlxError::InvalidArg(format!(
                    "negative dimension {d} in shape {shape:?}"
                )));
            }
            count = count.checked_mul(d as usize).ok_or_else(|| {
                MlxError::InvalidArg(format!("shape element count overflow: {shape:?}"))
            })?;
        }
        let expected_bytes = count.checked_mul(dtype.item_size()).ok_or_else(|| {
            MlxError::InvalidArg(format!("byte size overflow for {shape:?} {dtype}"))
        })?;
        if bytes.len() != expected_bytes {
            return Err(MlxError::ShapeMismatch(format!(
                "raw byte length {} does not match shape {shape:?} * {dtype} ({expected_bytes} bytes)",
                bytes.len()
            )));
        }
        let raw = unsafe {
            mlx_sys::mlx_array_new_data(
                bytes.as_ptr() as *const c_void,
                shape.as_ptr(),
                shape.len() as c_int,
                dtype.to_mlx(),
            )
        };
        if raw.ctx.is_null() {
            return Err(MlxError::CApi("mlx_array_new_data returned null".into()));
        }
        Ok(unsafe { Self::from_raw(raw) })
    }

    pub fn from_slice_f32(data: &[f32], shape: &[i32]) -> Result<Self, MlxError> {
        Self::from_raw_bytes(bytemuck::cast_slice(data), shape, Dtype::Float32)
    }

    pub fn from_slice_f16(data: &[f16], shape: &[i32]) -> Result<Self, MlxError> {
        Self::from_raw_bytes(bytemuck::cast_slice(data), shape, Dtype::Float16)
    }

    pub fn from_slice_bf16(data: &[bf16], shape: &[i32]) -> Result<Self, MlxError> {
        Self::from_raw_bytes(bytemuck::cast_slice(data), shape, Dtype::BFloat16)
    }

    pub fn from_slice_i32(data: &[i32], shape: &[i32]) -> Result<Self, MlxError> {
        Self::from_raw_bytes(bytemuck::cast_slice(data), shape, Dtype::Int32)
    }

    pub fn from_slice_i64(data: &[i64], shape: &[i32]) -> Result<Self, MlxError> {
        Self::from_raw_bytes(bytemuck::cast_slice(data), shape, Dtype::Int64)
    }

    pub fn from_slice_u32(data: &[u32], shape: &[i32]) -> Result<Self, MlxError> {
        Self::from_raw_bytes(bytemuck::cast_slice(data), shape, Dtype::UInt32)
    }

    pub fn from_slice_u8(data: &[u8], shape: &[i32]) -> Result<Self, MlxError> {
        Self::from_raw_bytes(data, shape, Dtype::UInt8)
    }

    pub fn from_slice_bool(data: &[bool], shape: &[i32]) -> Result<Self, MlxError> {
        // SAFETY: `bool` in Rust has size 1 and valid 0/1 bit representation matching C99 bool.
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len()) };
        Self::from_raw_bytes(bytes, shape, Dtype::Bool)
    }

    pub fn zeros(shape: &[i32], dtype: Dtype) -> Result<Self, MlxError> {
        crate::ops::zeros(shape, dtype)
    }

    pub fn ones(shape: &[i32], dtype: Dtype) -> Result<Self, MlxError> {
        crate::ops::ones(shape, dtype)
    }

    pub fn full(shape: &[i32], val: f32, dtype: Dtype) -> Result<Self, MlxError> {
        let scalar = Self::from_f32(val);
        crate::ops::full(shape, &scalar, dtype)
    }

    pub fn arange(start: f64, stop: f64, step: f64, dtype: Dtype) -> Result<Self, MlxError> {
        crate::ops::arange(start, stop, step, dtype)
    }

    pub fn linspace(start: f64, stop: f64, num: i32, dtype: Dtype) -> Result<Self, MlxError> {
        crate::ops::linspace(start, stop, num, dtype)
    }

    pub fn ndim(&self) -> usize {
        unsafe { mlx_sys::mlx_array_ndim(self.raw) }
    }

    pub fn shape(&self) -> Vec<i32> {
        let ndim = self.ndim();
        if ndim == 0 {
            return Vec::new();
        }
        let ptr = unsafe { mlx_sys::mlx_array_shape(self.raw) };
        if ptr.is_null() {
            return Vec::new();
        }
        unsafe { std::slice::from_raw_parts(ptr, ndim) }.to_vec()
    }

    pub fn dim(&self, axis: i32) -> i32 {
        unsafe { mlx_sys::mlx_array_dim(self.raw, axis) }
    }

    pub fn size(&self) -> usize {
        unsafe { mlx_sys::mlx_array_size(self.raw) }
    }

    pub fn nbytes(&self) -> usize {
        unsafe { mlx_sys::mlx_array_nbytes(self.raw) }
    }

    pub fn itemsize(&self) -> usize {
        unsafe { mlx_sys::mlx_array_itemsize(self.raw) }
    }

    pub fn dtype(&self) -> Dtype {
        Dtype::from_mlx(unsafe { mlx_sys::mlx_array_dtype(self.raw) })
    }

    /// Evaluates this single array synchronously on MLX.
    pub fn eval(&self) -> Result<(), MlxError> {
        clear_last_error();
        let rc = unsafe { mlx_sys::mlx_array_eval(self.raw) };
        check_status(rc, "mlx_array_eval")
    }

    /// Creates an independent contiguous copy of the array's data (suitable for
    /// snapshot caches that must remain isolated from subsequent mutations).
    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        let contig = crate::ops::contiguous(self, false)?;
        crate::ops::copy(&contig)
    }

    /// Returns `true` if the evaluated array's storage is row-contiguous in memory.
    pub fn is_row_contiguous(&self) -> Result<bool, MlxError> {
        let mut res = false;
        clear_last_error();
        let rc = unsafe { mlx_sys::_mlx_array_is_row_contiguous(&mut res, self.raw) };
        check_status(rc, "_mlx_array_is_row_contiguous")?;
        Ok(res)
    }

    /// Returns the element strides of the array.
    pub fn strides(&self) -> Vec<usize> {
        let ndim = self.ndim();
        if ndim == 0 {
            return Vec::new();
        }
        let ptr = unsafe { mlx_sys::mlx_array_strides(self.raw) };
        if ptr.is_null() {
            return Vec::new();
        }
        unsafe { std::slice::from_raw_parts(ptr, ndim) }.to_vec()
    }

    /// Evaluates the array (if not already evaluated) and returns the raw
    /// underlying memory address of its first element (used to verify zero-copy
    /// buffer aliasing such as 1-expert views).
    pub fn data_ptr(&self) -> Result<usize, MlxError> {
        self.eval()?;
        if self.size() == 0 {
            return Ok(0);
        }
        let addr = match self.dtype() {
            Dtype::Bool => unsafe { mlx_sys::mlx_array_data_bool(self.raw) as usize },
            Dtype::UInt8 => unsafe { mlx_sys::mlx_array_data_uint8(self.raw) as usize },
            Dtype::Int8 => unsafe { mlx_sys::mlx_array_data_int8(self.raw) as usize },
            Dtype::UInt16 => unsafe { mlx_sys::mlx_array_data_uint16(self.raw) as usize },
            Dtype::Int16 => unsafe { mlx_sys::mlx_array_data_int16(self.raw) as usize },
            Dtype::UInt32 => unsafe { mlx_sys::mlx_array_data_uint32(self.raw) as usize },
            Dtype::Int32 => unsafe { mlx_sys::mlx_array_data_int32(self.raw) as usize },
            Dtype::UInt64 => unsafe { mlx_sys::mlx_array_data_uint64(self.raw) as usize },
            Dtype::Int64 => unsafe { mlx_sys::mlx_array_data_int64(self.raw) as usize },
            Dtype::Float32 => unsafe { mlx_sys::mlx_array_data_float32(self.raw) as usize },
            Dtype::Float64 => unsafe { mlx_sys::mlx_array_data_float64(self.raw) as usize },
            Dtype::Complex64 => unsafe { mlx_sys::mlx_array_data_complex64(self.raw) as usize },
            Dtype::Float16 | Dtype::BFloat16 => {
                // `mlx_array_data_uint16` returns `data<uint16_t>()` which matches
                // 2-byte element stride for both FP16 and BF16 without requiring
                // `HAS_FLOAT16`/`HAS_BFLOAT16` C macros.
                unsafe { mlx_sys::mlx_array_data_uint16(self.raw) as usize }
            }
        };
        if addr == 0 {
            return Err(MlxError::CApi("mlx_array_data_* returned null".into()));
        }
        Ok(addr)
    }

    /// Evaluates and reads back all elements as `Vec<f32>` (converting dtype if needed).
    ///
    /// Fast path: when `self` is already `Float32`, evaluated, and row-contiguous,
    /// avoids constructing a redundant `contiguous` op and second GPU sync.
    pub fn to_vec_f32(&self) -> Result<Vec<f32>, MlxError> {
        let arr = if self.dtype() == Dtype::Float32 {
            self.eval()?;
            if self.is_row_contiguous().unwrap_or(false) {
                self.clone()
            } else {
                let contig = crate::ops::contiguous(self, false)?;
                contig.eval()?;
                contig
            }
        } else {
            let cast = crate::ops::astype(self, Dtype::Float32)?;
            let contig = crate::ops::contiguous(&cast, false)?;
            contig.eval()?;
            contig
        };
        let len = arr.size();
        if len == 0 {
            return Ok(Vec::new());
        }
        let ptr = unsafe { mlx_sys::mlx_array_data_float32(arr.raw) };
        if ptr.is_null() {
            return Err(MlxError::CApi("mlx_array_data_float32 returned null".into()));
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec())
    }

    /// Evaluates and reads back all elements as `Vec<i32>` (converting dtype if needed).
    pub fn to_vec_i32(&self) -> Result<Vec<i32>, MlxError> {
        let arr = if self.dtype() == Dtype::Int32 {
            self.eval()?;
            if self.is_row_contiguous().unwrap_or(false) {
                self.clone()
            } else {
                let contig = crate::ops::contiguous(self, false)?;
                contig.eval()?;
                contig
            }
        } else {
            let cast = crate::ops::astype(self, Dtype::Int32)?;
            let contig = crate::ops::contiguous(&cast, false)?;
            contig.eval()?;
            contig
        };
        let len = arr.size();
        if len == 0 {
            return Ok(Vec::new());
        }
        let ptr = unsafe { mlx_sys::mlx_array_data_int32(arr.raw) };
        if ptr.is_null() {
            return Err(MlxError::CApi("mlx_array_data_int32 returned null".into()));
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec())
    }

    /// Evaluates and reads back all elements as `Vec<i64>` (converting dtype if needed).
    pub fn to_vec_i64(&self) -> Result<Vec<i64>, MlxError> {
        let arr = if self.dtype() == Dtype::Int64 {
            self.eval()?;
            if self.is_row_contiguous().unwrap_or(false) {
                self.clone()
            } else {
                let contig = crate::ops::contiguous(self, false)?;
                contig.eval()?;
                contig
            }
        } else {
            let cast = crate::ops::astype(self, Dtype::Int64)?;
            let contig = crate::ops::contiguous(&cast, false)?;
            contig.eval()?;
            contig
        };
        let len = arr.size();
        if len == 0 {
            return Ok(Vec::new());
        }
        let ptr = unsafe { mlx_sys::mlx_array_data_int64(arr.raw) };
        if ptr.is_null() {
            return Err(MlxError::CApi("mlx_array_data_int64 returned null".into()));
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec())
    }

    /// Evaluates and reads back all elements as `Vec<u32>` (converting dtype if needed).
    pub fn to_vec_u32(&self) -> Result<Vec<u32>, MlxError> {
        let arr = if self.dtype() == Dtype::UInt32 {
            self.eval()?;
            if self.is_row_contiguous().unwrap_or(false) {
                self.clone()
            } else {
                let contig = crate::ops::contiguous(self, false)?;
                contig.eval()?;
                contig
            }
        } else {
            let cast = crate::ops::astype(self, Dtype::UInt32)?;
            let contig = crate::ops::contiguous(&cast, false)?;
            contig.eval()?;
            contig
        };
        let len = arr.size();
        if len == 0 {
            return Ok(Vec::new());
        }
        let ptr = unsafe { mlx_sys::mlx_array_data_uint32(arr.raw) };
        if ptr.is_null() {
            return Err(MlxError::CApi("mlx_array_data_uint32 returned null".into()));
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec())
    }

    /// Evaluates and reads back all elements as `Vec<u8>` (converting dtype if needed).
    pub fn to_vec_u8(&self) -> Result<Vec<u8>, MlxError> {
        let arr = if self.dtype() == Dtype::UInt8 {
            self.eval()?;
            if self.is_row_contiguous().unwrap_or(false) {
                self.clone()
            } else {
                let contig = crate::ops::contiguous(self, false)?;
                contig.eval()?;
                contig
            }
        } else {
            let cast = crate::ops::astype(self, Dtype::UInt8)?;
            let contig = crate::ops::contiguous(&cast, false)?;
            contig.eval()?;
            contig
        };
        let len = arr.size();
        if len == 0 {
            return Ok(Vec::new());
        }
        let ptr = unsafe { mlx_sys::mlx_array_data_uint8(arr.raw) };
        if ptr.is_null() {
            return Err(MlxError::CApi("mlx_array_data_uint8 returned null".into()));
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec())
    }

    /// Evaluates and reads back all elements as `Vec<half::bf16>`.
    pub fn to_vec_bf16(&self) -> Result<Vec<bf16>, MlxError> {
        let arr = if self.dtype() == Dtype::BFloat16 {
            crate::ops::contiguous(self, false)?
        } else {
            let cast = crate::ops::astype(self, Dtype::BFloat16)?;
            crate::ops::contiguous(&cast, false)?
        };
        let as_u16 = crate::ops::view(&arr, Dtype::UInt16)?;
        as_u16.eval()?;
        let len = as_u16.size();
        if len == 0 {
            return Ok(Vec::new());
        }
        let ptr = unsafe { mlx_sys::mlx_array_data_uint16(as_u16.raw) };
        if ptr.is_null() {
            return Err(MlxError::CApi("mlx_array_data_uint16 returned null".into()));
        }
        let raw_u16 = unsafe { std::slice::from_raw_parts(ptr, len) };
        Ok(raw_u16.iter().copied().map(bf16::from_bits).collect())
    }

    /// Evaluates and reads back all elements as `Vec<half::f16>`.
    pub fn to_vec_f16(&self) -> Result<Vec<f16>, MlxError> {
        let arr = if self.dtype() == Dtype::Float16 {
            crate::ops::contiguous(self, false)?
        } else {
            let cast = crate::ops::astype(self, Dtype::Float16)?;
            crate::ops::contiguous(&cast, false)?
        };
        let as_u16 = crate::ops::view(&arr, Dtype::UInt16)?;
        as_u16.eval()?;
        let len = as_u16.size();
        if len == 0 {
            return Ok(Vec::new());
        }
        let ptr = unsafe { mlx_sys::mlx_array_data_uint16(as_u16.raw) };
        if ptr.is_null() {
            return Err(MlxError::CApi("mlx_array_data_uint16 returned null".into()));
        }
        let raw_u16 = unsafe { std::slice::from_raw_parts(ptr, len) };
        Ok(raw_u16.iter().copied().map(f16::from_bits).collect())
    }

    pub fn item_f32(&self) -> Result<f32, MlxError> {
        let arr = if self.dtype() == Dtype::Float32 {
            self.clone()
        } else {
            crate::ops::astype(self, Dtype::Float32)?
        };
        arr.eval()?;
        let mut out = 0.0f32;
        clear_last_error();
        let rc = unsafe { mlx_sys::mlx_array_item_float32(&mut out, arr.raw) };
        check_status(rc, "mlx_array_item_float32")?;
        Ok(out)
    }

    pub fn item_i32(&self) -> Result<i32, MlxError> {
        let arr = if self.dtype() == Dtype::Int32 {
            self.clone()
        } else {
            crate::ops::astype(self, Dtype::Int32)?
        };
        arr.eval()?;
        let mut out = 0i32;
        clear_last_error();
        let rc = unsafe { mlx_sys::mlx_array_item_int32(&mut out, arr.raw) };
        check_status(rc, "mlx_array_item_int32")?;
        Ok(out)
    }

    pub fn item_u32(&self) -> Result<u32, MlxError> {
        let arr = if self.dtype() == Dtype::UInt32 {
            self.clone()
        } else {
            crate::ops::astype(self, Dtype::UInt32)?
        };
        arr.eval()?;
        let mut out = 0u32;
        clear_last_error();
        let rc = unsafe { mlx_sys::mlx_array_item_uint32(&mut out, arr.raw) };
        check_status(rc, "mlx_array_item_uint32")?;
        Ok(out)
    }

    pub fn item_bool(&self) -> Result<bool, MlxError> {
        let arr = if self.dtype() == Dtype::Bool {
            self.clone()
        } else {
            crate::ops::astype(self, Dtype::Bool)?
        };
        arr.eval()?;
        let mut out = false;
        clear_last_error();
        let rc = unsafe { mlx_sys::mlx_array_item_bool(&mut out, arr.raw) };
        check_status(rc, "mlx_array_item_bool")?;
        Ok(out)
    }
}

impl Clone for MlxArray {
    fn clone(&self) -> Self {
        unsafe {
            let mut raw = mlx_sys::mlx_array_new();
            let rc = mlx_sys::mlx_array_set(&mut raw, self.raw);
            assert_eq!(rc, 0, "mlx_array_set failed during MlxArray::clone");
            Self { raw }
        }
    }
}

impl Drop for MlxArray {
    fn drop(&mut self) {
        if !self.raw.ctx.is_null() {
            unsafe {
                mlx_sys::mlx_array_free(self.raw);
            }
            self.raw.ctx = std::ptr::null_mut();
        }
    }
}

impl fmt::Debug for MlxArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlxArray")
            .field("shape", &self.shape())
            .field("dtype", &self.dtype())
            .finish()
    }
}

/// RAII helper for `mlx_vector_array` FFI conversions.
pub(crate) struct RawArrayVec {
    raw: mlx_sys::mlx_vector_array,
}

impl RawArrayVec {
    pub(crate) fn from_slice(arrays: &[&MlxArray]) -> Self {
        let raws: Vec<mlx_sys::mlx_array> = arrays.iter().map(|a| a.raw()).collect();
        let raw = unsafe { mlx_sys::mlx_vector_array_new_data(raws.as_ptr(), raws.len()) };
        Self { raw }
    }

    pub(crate) fn new_empty() -> Self {
        let raw = unsafe { mlx_sys::mlx_vector_array_new() };
        Self { raw }
    }

    #[inline]
    pub(crate) fn raw(&self) -> mlx_sys::mlx_vector_array {
        self.raw
    }

    #[inline]
    pub(crate) fn raw_mut(&mut self) -> &mut mlx_sys::mlx_vector_array {
        &mut self.raw
    }

    pub(crate) fn to_arrays(&self) -> Result<Vec<MlxArray>, MlxError> {
        let len = unsafe { mlx_sys::mlx_vector_array_size(self.raw) };
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let mut elem = MlxArray::new_empty_raw();
            clear_last_error();
            let rc = unsafe { mlx_sys::mlx_vector_array_get(&mut elem, self.raw, i) };
            check_status(rc, "mlx_vector_array_get")?;
            out.push(unsafe { MlxArray::from_raw(elem) });
        }
        Ok(out)
    }
}

impl Drop for RawArrayVec {
    fn drop(&mut self) {
        if !self.raw.ctx.is_null() {
            unsafe {
                mlx_sys::mlx_vector_array_free(self.raw);
            }
            self.raw.ctx = std::ptr::null_mut();
        }
    }
}

/// Synchronously evaluates a batch of lazy MLX arrays.
pub fn eval(arrays: &[&MlxArray]) -> Result<(), MlxError> {
    if arrays.is_empty() {
        return Ok(());
    }
    let vec = RawArrayVec::from_slice(arrays);
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_eval(vec.raw()) };
    check_status(rc, "mlx_eval")
}

/// Asynchronously schedules evaluation of a batch of lazy MLX arrays without blocking.
pub fn async_eval(arrays: &[&MlxArray]) -> Result<(), MlxError> {
    if arrays.is_empty() {
        return Ok(());
    }
    let vec = RawArrayVec::from_slice(arrays);
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_async_eval(vec.raw()) };
    check_status(rc, "mlx_async_eval")
}

/// Process-wide lock serializing Metal buffer-pool reclamation (`safe_clear_cache`)
/// against concurrent host-side buffer readers.
static METAL_CACHE_SYNC_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Per-owner temporary prefill chunk memory limits (`3rd/omlx/omlx/utils/metal_sync.py`).
struct ChunkLimitState {
    limits: std::collections::HashMap<u64, u64>,
    default_limit: Option<u64>,
}

static CHUNK_MEMORY_LIMITS: std::sync::OnceLock<std::sync::Mutex<ChunkLimitState>> =
    std::sync::OnceLock::new();

fn chunk_limit_state() -> &'static std::sync::Mutex<ChunkLimitState> {
    CHUNK_MEMORY_LIMITS.get_or_init(|| {
        std::sync::Mutex::new(ChunkLimitState {
            limits: std::collections::HashMap::new(),
            default_limit: None,
        })
    })
}

/// Synchronizes the calling thread's default GPU stream with the host.
pub fn synchronize_default_gpu_stream() -> Result<(), MlxError> {
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_synchronize(default_gpu_stream()) };
    check_status(rc, "mlx_synchronize(default_gpu)")
}

/// Synchronizes in-flight GPU work on `stream` (if provided) and the default GPU
/// stream before releasing MLX's idle Metal buffer pool back to macOS.
///
/// Prevents Metal driver UAF / `completeMemory() prepare count underflow` panics
/// when `async_eval` command buffers are still in flight (see `3rd/omlx/omlx/utils/metal_sync.py`).
pub fn safe_clear_cache_on(stream: Option<&Stream>) -> Result<(), MlxError> {
    let _guard = METAL_CACHE_SYNC_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(s) = stream {
        s.synchronize()?;
    }
    synchronize_default_gpu_stream()?;
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_clear_cache() };
    check_status(rc, "mlx_clear_cache")
}

/// Synchronizes the default GPU stream and safely clears MLX's Metal buffer cache.
pub fn safe_clear_cache() -> Result<(), MlxError> {
    safe_clear_cache_on(None)
}

/// Releases idle buffers in MLX's allocator cache back to macOS after draining
/// in-flight GPU work on the default stream.
pub fn clear_cache() -> Result<(), MlxError> {
    safe_clear_cache()
}

/// Applies or removes an advisory MLX memory limit for a specific prefill chunk owner.
///
/// When multiple owners register limits concurrently, the tightest (minimum) limit
/// wins; when the last owner clears its limit (`None`), the original limit is restored.
pub fn set_chunk_memory_limit(owner: u64, limit_bytes: Option<u64>) -> Result<(), MlxError> {
    let mut state = chunk_limit_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    match limit_bytes {
        None => {
            if state.limits.remove(&owner).is_none() {
                return Ok(());
            }
        }
        Some(lim) => {
            state.limits.insert(owner, lim.max(1));
        }
    }
    if let Some(&effective) = state.limits.values().min() {
        let prev = set_memory_limit(effective)?;
        if state.default_limit.is_none() {
            state.default_limit = Some(prev);
        }
    } else if let Some(orig) = state.default_limit.take() {
        let _ = set_memory_limit(orig)?;
    }
    Ok(())
}

/// Evaluates `arrays`, automatically draining and clearing MLX's Metal buffer cache
/// and retrying on transient memory-pressure failures (`eval_with_retry`).
pub fn eval_with_retry(arrays: &[&MlxArray], max_retries: usize) -> Result<(), MlxError> {
    if arrays.is_empty() {
        return Ok(());
    }
    let mut attempt = 0usize;
    loop {
        match eval(arrays) {
            Ok(()) => return Ok(()),
            Err(err) if attempt < max_retries => {
                attempt += 1;
                let _ = safe_clear_cache();
                tracing::warn!(
                    attempt,
                    max_retries,
                    error = %err,
                    "eval_with_retry: retrying after safe_clear_cache()"
                );
            }
            Err(err) => return Err(err),
        }
    }
}

/// Sets MLX's advisory memory limit (returns previous limit).
pub fn set_memory_limit(limit_bytes: u64) -> Result<u64, MlxError> {
    let mut prev: usize = 0;
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_set_memory_limit(&mut prev, limit_bytes as usize) };
    check_status(rc, "mlx_set_memory_limit")?;
    Ok(prev as u64)
}

/// Sets MLX's idle buffer reuse cache limit (returns previous limit).
pub fn set_cache_limit(limit_bytes: u64) -> Result<u64, MlxError> {
    let mut prev: usize = 0;
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_set_cache_limit(&mut prev, limit_bytes as usize) };
    check_status(rc, "mlx_set_cache_limit")?;
    Ok(prev as u64)
}

/// Sets MLX's wired Metal memory limit (returns previous limit).
pub fn set_wired_limit(limit_bytes: u64) -> Result<u64, MlxError> {
    let mut prev: usize = 0;
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_set_wired_limit(&mut prev, limit_bytes as usize) };
    check_status(rc, "mlx_set_wired_limit")?;
    Ok(prev as u64)
}

/// Returns active MLX GPU/unified memory in bytes.
pub fn get_active_memory() -> Result<u64, MlxError> {
    let mut val: usize = 0;
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_get_active_memory(&mut val) };
    check_status(rc, "mlx_get_active_memory")?;
    Ok(val as u64)
}

/// Alias for [`get_active_memory`].
#[inline]
pub fn active_memory() -> Result<u64, MlxError> {
    get_active_memory()
}

/// Returns cached idle MLX memory in bytes.
pub fn get_cache_memory() -> Result<u64, MlxError> {
    let mut val: usize = 0;
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_get_cache_memory(&mut val) };
    check_status(rc, "mlx_get_cache_memory")?;
    Ok(val as u64)
}

/// Alias for [`get_cache_memory`].
#[inline]
pub fn cache_memory() -> Result<u64, MlxError> {
    get_cache_memory()
}

/// Returns peak MLX memory observed since startup or last reset.
pub fn get_peak_memory() -> Result<u64, MlxError> {
    let mut val: usize = 0;
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_get_peak_memory(&mut val) };
    check_status(rc, "mlx_get_peak_memory")?;
    Ok(val as u64)
}

/// Alias for [`get_peak_memory`].
#[inline]
pub fn peak_memory() -> Result<u64, MlxError> {
    get_peak_memory()
}

/// Resets MLX's peak memory high-water mark.
pub fn reset_peak_memory() -> Result<(), MlxError> {
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_reset_peak_memory() };
    check_status(rc, "mlx_reset_peak_memory")
}
