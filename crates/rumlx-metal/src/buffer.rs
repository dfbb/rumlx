use std::ffi::{c_char, c_void};
use std::slice;

use bytemuck::Pod;

use crate::MetalError;
use crate::device::MetalContext;
#[cfg(target_os = "macos")]
use crate::device::{
    extract_err, rumlx_metal_buffer_alloc, rumlx_metal_buffer_contents, rumlx_metal_buffer_length,
    rumlx_metal_buffer_release,
};

/// Storage mode of a Metal buffer on Apple Silicon unified memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageMode {
    /// CPU + GPU coherent unified memory (`MTLResourceStorageModeShared`).
    Shared,
    /// GPU-private memory (`MTLResourceStorageModePrivate`, no CPU pointer).
    Private,
}

/// RAII wrapper around an `id<MTLBuffer>`.
pub struct MetalBuffer {
    _ctx: MetalContext,
    raw: *mut c_void,
    logical_len: usize,
    allocated_len: usize,
    mode: StorageMode,
}

// SAFETY: `MTLBuffer` handles are reference-counted Metal objects that can be moved and
// referenced across threads; callers synchronize CPU vs GPU access via `MetalCommandStream::sync`.
unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl Drop for MetalBuffer {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if !self.raw.is_null() {
            // SAFETY: owned retained `MTLBuffer` from `rumlx_metal_buffer_alloc`.
            unsafe { rumlx_metal_buffer_release(self.raw) };
        }
    }
}

impl MetalBuffer {
    /// Allocates a shared (CPU + GPU) buffer with at least `bytes` capacity, zero-initialized.
    pub fn alloc_shared(ctx: &MetalContext, bytes: usize) -> Result<Self, MetalError> {
        let mut buf = Self::alloc_raw(ctx, bytes, StorageMode::Shared)?;
        buf.as_mut_bytes()?.fill(0);
        Ok(buf)
    }

    /// Allocates a GPU-private scratch buffer with at least `bytes` capacity.
    pub fn alloc_private(ctx: &MetalContext, bytes: usize) -> Result<Self, MetalError> {
        Self::alloc_raw(ctx, bytes, StorageMode::Private)
    }

    fn alloc_raw(
        ctx: &MetalContext,
        bytes: usize,
        mode: StorageMode,
    ) -> Result<Self, MetalError> {
        #[cfg(target_os = "macos")]
        {
            let mut err = [0 as c_char; 512];
            let private_flag = i32::from(mode == StorageMode::Private);
            // SAFETY: `ctx.inner.raw` is valid and cloned into `Self`.
            let raw = unsafe {
                rumlx_metal_buffer_alloc(
                    ctx.inner.raw,
                    bytes,
                    private_flag,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if raw.is_null() {
                return Err(MetalError::Buffer(extract_err(&err)));
            }
            // SAFETY: `raw` is a valid non-null `MTLBuffer`.
            let allocated_len = unsafe { rumlx_metal_buffer_length(raw) };
            Ok(Self {
                _ctx: ctx.clone(),
                raw,
                logical_len: bytes,
                allocated_len,
                mode,
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (ctx, bytes, mode);
            Err(MetalError::Device("macOS only".to_string()))
        }
    }

    /// Allocates a shared Metal buffer and copies `data` into it.
    pub fn from_slice<T: Pod>(ctx: &MetalContext, data: &[T]) -> Result<Self, MetalError> {
        let raw_bytes = bytemuck::cast_slice::<T, u8>(data);
        let mut buf = Self::alloc_raw(ctx, raw_bytes.len(), StorageMode::Shared)?;
        if !raw_bytes.is_empty() {
            buf.as_mut_bytes()?[..raw_bytes.len()].copy_from_slice(raw_bytes);
        }
        Ok(buf)
    }

    pub(crate) fn raw_ptr(&self) -> *mut c_void {
        self.raw
    }

    /// Requested logical byte size.
    pub fn len(&self) -> usize {
        self.logical_len
    }

    pub fn is_empty(&self) -> bool {
        self.logical_len == 0
    }

    /// Underlying aligned allocation byte size.
    pub fn capacity_bytes(&self) -> usize {
        self.allocated_len
    }

    pub fn storage_mode(&self) -> StorageMode {
        self.mode
    }

    fn contents_ptr(&self) -> Result<*mut u8, MetalError> {
        if self.mode == StorageMode::Private {
            return Err(MetalError::Buffer(
                "cannot map CPU pointer on a GPU-private MetalBuffer".to_string(),
            ));
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: `self.raw` is a valid shared `MTLBuffer`.
            let ptr = unsafe { rumlx_metal_buffer_contents(self.raw) };
            if ptr.is_null() {
                return Err(MetalError::Buffer(
                    "MTLBuffer.contents returned null".to_string(),
                ));
            }
            Ok(ptr.cast::<u8>())
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(MetalError::Device("macOS only".to_string()))
        }
    }

    /// Read-only view of the buffer's logical bytes.
    pub fn as_bytes(&self) -> Result<&[u8], MetalError> {
        let ptr = self.contents_ptr()?;
        // SAFETY: `logical_len <= allocated_len` and `ptr` is valid for `allocated_len` bytes.
        Ok(unsafe { slice::from_raw_parts(ptr, self.logical_len) })
    }

    /// Mutable view of the buffer's logical bytes.
    pub fn as_mut_bytes(&mut self) -> Result<&mut [u8], MetalError> {
        let ptr = self.contents_ptr()?;
        // SAFETY: exclusive `&mut self` and `logical_len <= allocated_len`.
        Ok(unsafe { slice::from_raw_parts_mut(ptr, self.logical_len) })
    }

    /// Mutable view of the full allocated capacity (used by `SsdBlockStreamer` ring slots).
    pub fn as_mut_capacity_bytes(&mut self) -> Result<&mut [u8], MetalError> {
        let ptr = self.contents_ptr()?;
        // SAFETY: exclusive `&mut self` and `ptr` is valid for `allocated_len` bytes.
        Ok(unsafe { slice::from_raw_parts_mut(ptr, self.allocated_len) })
    }

    /// Typed read-only slice over the buffer contents.
    pub fn as_slice<T: Pod>(&self) -> Result<&[T], MetalError> {
        let bytes = self.as_bytes()?;
        bytemuck::try_cast_slice(bytes).map_err(|e| {
            MetalError::Buffer(format!(
                "failed to view {} bytes as typed slice: {e}",
                bytes.len()
            ))
        })
    }

    /// Typed mutable slice over the buffer contents.
    pub fn as_mut_slice<T: Pod>(&mut self) -> Result<&mut [T], MetalError> {
        let bytes = self.as_mut_bytes()?;
        let byte_len = bytes.len();
        bytemuck::try_cast_slice_mut(bytes).map_err(|e| {
            MetalError::Buffer(format!(
                "failed to view {byte_len} bytes as mutable typed slice: {e}"
            ))
        })
    }

    /// Copies a typed POD slice into the buffer starting at byte offset 0.
    pub fn copy_from_slice<T: Pod>(&mut self, data: &[T]) -> Result<(), MetalError> {
        let src = bytemuck::cast_slice::<T, u8>(data);
        if src.len() > self.allocated_len {
            return Err(MetalError::Buffer(format!(
                "slice of {} bytes exceeds MetalBuffer capacity {}",
                src.len(),
                self.allocated_len
            )));
        }
        let ptr = self.contents_ptr()?;
        // SAFETY: checked `src.len() <= self.allocated_len`, exclusive `&mut self`.
        let dst = unsafe { slice::from_raw_parts_mut(ptr, src.len()) };
        dst.copy_from_slice(src);
        Ok(())
    }

    /// Copies the buffer contents into a newly allocated `Vec<T>`.
    pub fn to_vec<T: Pod>(&self) -> Result<Vec<T>, MetalError> {
        Ok(self.as_slice::<T>()?.to_vec())
    }
}
