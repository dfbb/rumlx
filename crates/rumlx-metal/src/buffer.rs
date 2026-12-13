use std::collections::{BTreeMap, VecDeque};
use std::ffi::{c_char, c_void};
use std::fs::File;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::slice;
use std::sync::{Arc, Weak};

use bytemuck::Pod;
use parking_lot::Mutex;

use crate::MetalError;
use crate::device::{ContextInner, MetalContext};
#[cfg(target_os = "macos")]
use crate::device::{
    extract_err, rumlx_metal_buffer_alloc, rumlx_metal_buffer_contents, rumlx_metal_buffer_length,
    rumlx_metal_buffer_release, rumlx_metal_buffer_set_purgeable, rumlx_metal_buffer_wrap_nocopy,
};

/// Storage mode of a Metal buffer on Apple Silicon unified memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StorageMode {
    /// CPU + GPU coherent unified memory (`MTLResourceStorageModeShared`).
    Shared,
    /// GPU-private memory (`MTLResourceStorageModePrivate`, no CPU pointer).
    Private,
}

/// macOS Metal purgeable backing-store state (`MTLPurgeableState`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PurgeableState {
    KeepCurrent = 0,
    NonVolatile = 1,
    Volatile = 2,
    Empty = 3,
}

impl PurgeableState {
    #[cfg(target_os = "macos")]
    fn from_raw(v: i32) -> Self {
        match v {
            1 => Self::NonVolatile,
            2 => Self::Volatile,
            3 => Self::Empty,
            _ => Self::KeepCurrent,
        }
    }
}

#[cfg(target_os = "macos")]
struct MmapDeallocCtx {
    addr: *mut c_void,
    map_len: usize,
}

#[cfg(target_os = "macos")]
extern "C" fn munmap_deallocator(user_data: *mut c_void) {
    if !user_data.is_null() {
        // SAFETY: `user_data` was allocated by `Box::into_raw` in `from_mmap_file` and invoked once by Metal.
        let ctx: Box<MmapDeallocCtx> = unsafe { Box::from_raw(user_data.cast()) };
        unsafe {
            libc::munmap(ctx.addr, ctx.map_len);
        }
    }
}

/// RAII wrapper around an `id<MTLBuffer>`.
///
/// Each `MTLBuffer` natively retains its owning `MTLDevice` inside Metal, so `MetalBuffer`
/// intentionally does NOT hold a strong `MetalContext` reference (preventing a reference cycle
/// through `ContextInner::default_pool`).
pub struct MetalBuffer {
    raw: *mut c_void,
    logical_len: usize,
    allocated_len: usize,
    mode: StorageMode,
    read_only: bool,
}

// SAFETY: `MTLBuffer` handles are reference-counted Metal objects that can be moved and
// referenced across threads; callers synchronize CPU vs GPU access via `MetalCommandStream::sync`.
unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl Drop for MetalBuffer {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if !self.raw.is_null() {
            // SAFETY: owned retained `MTLBuffer` from `rumlx_metal_buffer_alloc` / `wrap_nocopy`.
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

    /// Allocates a shared (CPU + GPU) buffer without touching pages via CPU `fill(0)`.
    /// Eliminates first-touch page-fault overhead for GPU-written output and scratch buffers.
    pub fn alloc_shared_uninit(ctx: &MetalContext, bytes: usize) -> Result<Self, MetalError> {
        Self::alloc_raw(ctx, bytes, StorageMode::Shared)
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
                raw,
                logical_len: bytes,
                allocated_len,
                mode,
                read_only: false,
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (ctx, bytes, mode);
            Err(MetalError::Device("macOS only".to_string()))
        }
    }

    /// Opens `path` read-only, maps it with `mmap(PROT_READ, MAP_PRIVATE)`, and wraps the
    /// page-aligned region directly into a zero-copy `MTLBuffer` via `newBufferWithBytesNoCopy`.
    /// The underlying mapping is unmapped automatically when Metal releases the buffer.
    pub fn new_buffer_mmap_nocopy(
        ctx: &MetalContext,
        path: impl AsRef<Path>,
    ) -> Result<Self, MetalError> {
        let file = File::open(path.as_ref())?;
        let byte_len = usize::try_from(file.metadata()?.len()).map_err(|_| {
            MetalError::Buffer(format!(
                "file too large to mmap: {}",
                path.as_ref().display()
            ))
        })?;
        Self::from_mmap_file(ctx, &file, byte_len)
    }

    /// Wraps an open read-only `File` (`byte_len > 0`) as a zero-copy unified-memory `MTLBuffer`.
    pub fn from_mmap_file(
        ctx: &MetalContext,
        file: &File,
        byte_len: usize,
    ) -> Result<Self, MetalError> {
        if byte_len == 0 {
            return Err(MetalError::Buffer(
                "cannot mmap zero-length file into MetalBuffer".to_string(),
            ));
        }
        #[cfg(target_os = "macos")]
        {
            use std::os::unix::io::AsRawFd;
            let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
            let page_size = page_size.max(4096);
            let map_len = (byte_len + page_size - 1) & !(page_size - 1);

            // SAFETY: valid file descriptor, length > 0, read-only private mapping.
            let addr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    map_len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if addr == libc::MAP_FAILED || addr.is_null() {
                return Err(MetalError::Io(std::io::Error::last_os_error()));
            }

            let dealloc_ctx = Box::into_raw(Box::new(MmapDeallocCtx { addr, map_len }));
            let mut err = [0 as c_char; 512];
            // SAFETY: `addr` is page-aligned and valid for `map_len` bytes; Metal calls
            // `munmap_deallocator` when the `MTLBuffer` is released.
            let raw = unsafe {
                rumlx_metal_buffer_wrap_nocopy(
                    ctx.inner.raw,
                    addr,
                    map_len,
                    Some(munmap_deallocator),
                    dealloc_ctx.cast::<c_void>(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if raw.is_null() {
                // Bridge does not invoke deallocator on failure; clean up here.
                unsafe {
                    let _ = Box::from_raw(dealloc_ctx);
                    libc::munmap(addr, map_len);
                }
                return Err(MetalError::Buffer(extract_err(&err)));
            }

            let allocated_len = unsafe { rumlx_metal_buffer_length(raw) };
            Ok(Self {
                raw,
                logical_len: byte_len,
                allocated_len,
                mode: StorageMode::Shared,
                read_only: true,
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (ctx, file);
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

    /// Sets the Metal purgeable backing-store state (`NonVolatile`, `Volatile`, `Empty`,
    /// or `KeepCurrent`) and returns the previous state.
    pub fn set_purgeable_state(&self, state: PurgeableState) -> PurgeableState {
        #[cfg(target_os = "macos")]
        {
            // SAFETY: `self.raw` is a valid retained `MTLBuffer`.
            let prev = unsafe { rumlx_metal_buffer_set_purgeable(self.raw, state as i32) };
            PurgeableState::from_raw(prev)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = state;
            PurgeableState::KeepCurrent
        }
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

    /// Returns `true` if this buffer wraps read-only memory (e.g., `new_buffer_mmap_nocopy`).
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    pub(crate) fn set_logical_len(&mut self, len: usize) {
        debug_assert!(len <= self.allocated_len);
        self.logical_len = len.min(self.allocated_len);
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
        if self.read_only {
            return Err(MetalError::Buffer(
                "cannot obtain mutable view on a read-only mmap MetalBuffer".to_string(),
            ));
        }
        let ptr = self.contents_ptr()?;
        // SAFETY: exclusive `&mut self`, writable allocation, `logical_len <= allocated_len`.
        Ok(unsafe { slice::from_raw_parts_mut(ptr, self.logical_len) })
    }

    /// Mutable view of the full allocated capacity (used by `SsdBlockStreamer` ring slots).
    pub fn as_mut_capacity_bytes(&mut self) -> Result<&mut [u8], MetalError> {
        if self.read_only {
            return Err(MetalError::Buffer(
                "cannot obtain mutable view on a read-only mmap MetalBuffer".to_string(),
            ));
        }
        let ptr = self.contents_ptr()?;
        // SAFETY: exclusive `&mut self`, writable allocation, `ptr` valid for `allocated_len` bytes.
        Ok(unsafe { slice::from_raw_parts_mut(ptr, self.allocated_len) })
    }

    /// Raw writable pointer to backing shared memory for disjoint multi-threaded `pread` writes.
    ///
    /// # Safety
    /// Callers must guarantee disjoint byte ranges and external synchronization with GPU reads.
    pub(crate) fn shared_mut_ptr_raw(&self) -> Result<(*mut u8, usize), MetalError> {
        if self.read_only {
            return Err(MetalError::Buffer(
                "cannot write into a read-only mmap MetalBuffer".to_string(),
            ));
        }
        let ptr = self.contents_ptr()?;
        Ok((ptr, self.allocated_len))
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
        if self.read_only {
            return Err(MetalError::Buffer(
                "cannot write into a read-only mmap MetalBuffer".to_string(),
            ));
        }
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

// ============================================================================
// Bucketed Reusable MetalBufferPool (P0-8)
// ============================================================================

const MAX_POOL_BUFFERS: usize = 256;
const DEFAULT_POOL_CAP_BYTES: usize = 8 * 1024 * 1024 * 1024; // 8 GiB ceiling

/// Rounds `min_bytes` up into a 1/4-octave size bucket (`<= 25%` internal slack, >= 4 KiB)
/// so repeated layer/step scratch allocations achieve near-100% reuse without 2x power-of-2 waste.
fn bucket_size(min_bytes: usize) -> usize {
    let min_bytes = min_bytes.max(4096);
    let pow2 = min_bytes.next_power_of_two();
    let prev = pow2 >> 1;
    let step = (prev >> 2).max(4096);
    min_bytes.div_ceil(step) * step
}

/// Telemetry counters for [`MetalBufferPool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BufferPoolStats {
    pub allocations: u64,
    pub reuses: u64,
    pub pooled_bytes: usize,
    pub pooled_count: usize,
    pub max_pool_bytes: usize,
}

struct PooledEntry {
    buf: MetalBuffer,
    volatile: bool,
    seq: u64,
}

struct PoolState {
    buckets: BTreeMap<(StorageMode, usize), VecDeque<PooledEntry>>,
    pooled_bytes: usize,
    pooled_count: usize,
    allocations: u64,
    reuses: u64,
    next_seq: u64,
}

struct PoolInner {
    /// Weak reference to `ContextInner` so `ContextInner::default_pool -> PoolInner` never forms
    /// a strong reference cycle preventing `MetalContext` destruction.
    ctx: Weak<ContextInner>,
    max_pool_bytes: usize,
    state: Mutex<PoolState>,
}

/// Thread-safe, size-bucketed Metal GPU buffer pool avoiding repeated `newBuffer` allocations
/// and page-table fault churn across DiT steps, VAE tiles, and AudioVAE stages.
#[derive(Clone)]
pub struct MetalBufferPool {
    inner: Arc<PoolInner>,
}

impl MetalBufferPool {
    /// Creates a new pool bound to `ctx` with a maximum retained byte budget `max_pool_bytes`.
    pub fn new(ctx: &MetalContext, max_pool_bytes: usize) -> Self {
        Self {
            inner: Arc::new(PoolInner {
                ctx: Arc::downgrade(&ctx.inner),
                max_pool_bytes,
                state: Mutex::new(PoolState {
                    buckets: BTreeMap::new(),
                    pooled_bytes: 0,
                    pooled_count: 0,
                    allocations: 0,
                    reuses: 0,
                    next_seq: 1,
                }),
            }),
        }
    }

    /// Creates a pool sized to `min(recommendedMaxWorkingSetSize / 2, 8 GiB)`.
    pub fn with_default_limit(ctx: &MetalContext) -> Self {
        let ws = ctx.device_info().recommended_max_working_set_size as usize;
        let limit = (ws / 2).clamp(256 * 1024 * 1024, DEFAULT_POOL_CAP_BYTES);
        Self::new(ctx, limit)
    }

    /// Acquires a buffer with at least `min_bytes` capacity from the matching size bucket, or
    /// allocates a fresh bucket-sized buffer if none is available (or if a volatile buffer was
    /// purged by macOS).
    pub fn acquire(&self, min_bytes: usize, mode: StorageMode) -> Result<MetalBuffer, MetalError> {
        let bucket = bucket_size(min_bytes);
        {
            let mut st_guard = self.inner.state.lock();
            let st = &mut *st_guard;
            if let Some(queue) = st.buckets.get_mut(&(mode, bucket)) {
                while let Some(mut entry) = queue.pop_back() {
                    st.pooled_bytes = st.pooled_bytes.saturating_sub(entry.buf.capacity_bytes());
                    st.pooled_count = st.pooled_count.saturating_sub(1);
                    if entry.volatile {
                        let prev = entry.buf.set_purgeable_state(PurgeableState::NonVolatile);
                        if prev == PurgeableState::Empty {
                            // Backing pages were reclaimed by the OS; discard and try next.
                            continue;
                        }
                    }
                    entry.buf.set_logical_len(min_bytes);
                    st.reuses += 1;
                    return Ok(entry.buf);
                }
            }
        }

        let ctx_inner = self.inner.ctx.upgrade().ok_or_else(|| {
            MetalError::Device("MetalContext dropped before MetalBufferPool allocation".to_string())
        })?;
        let ctx = MetalContext { inner: ctx_inner };
        let mut buf = MetalBuffer::alloc_raw(&ctx, bucket, mode)?;
        buf.set_logical_len(min_bytes);
        self.inner.state.lock().allocations += 1;
        Ok(buf)
    }

    /// Acquires an RAII [`PooledMetalBuffer`] that automatically returns its backing buffer to
    /// this pool when dropped.
    pub fn acquire_pooled(
        &self,
        min_bytes: usize,
        mode: StorageMode,
    ) -> Result<PooledMetalBuffer, MetalError> {
        let buf = self.acquire(min_bytes, mode)?;
        Ok(PooledMetalBuffer {
            pool: self.clone(),
            buf: Some(buf),
        })
    }

    /// Returns a buffer to the pool for future reuse. Read-only `mmap` buffers and buffers larger
    /// than `max_pool_bytes` (or returned after `MetalContext` drop) are dropped immediately
    /// instead of retained.
    pub fn release(&self, buf: MetalBuffer) {
        if buf.is_read_only()
            || buf.capacity_bytes() > self.inner.max_pool_bytes
            || self.inner.ctx.strong_count() == 0
        {
            return;
        }
        let cap = buf.capacity_bytes();
        let mode = buf.storage_mode();
        let mut st = self.inner.state.lock();

        // Evict oldest pooled buffers until within both byte and count limits.
        // Do NOT call `set_purgeable_state(Empty)` here: simply dropping `MetalBuffer`
        // (`CFRelease`) allows Metal to safely reclaim backing pages once any in-flight
        // `MTLCommandBuffer` referencing the buffer has completed.
        while (st.pooled_bytes + cap > self.inner.max_pool_bytes
            || st.pooled_count >= MAX_POOL_BUFFERS)
            && st.pooled_count > 0
        {
            let oldest_key = st
                .buckets
                .iter()
                .filter_map(|(k, q)| q.front().map(|e| (*k, e.seq)))
                .min_by_key(|(_, seq)| *seq)
                .map(|(k, _)| k);
            let Some(key) = oldest_key else { break };
            if let Some(q) = st.buckets.get_mut(&key)
                && let Some(evicted) = q.pop_front()
            {
                st.pooled_bytes = st.pooled_bytes.saturating_sub(evicted.buf.capacity_bytes());
                st.pooled_count = st.pooled_count.saturating_sub(1);
                drop(evicted);
            }
        }

        if st.pooled_bytes + cap > self.inner.max_pool_bytes || st.pooled_count >= MAX_POOL_BUFFERS
        {
            return;
        }

        let seq = st.next_seq;
        st.next_seq += 1;
        st.pooled_bytes += cap;
        st.pooled_count += 1;
        st.buckets
            .entry((mode, cap))
            .or_default()
            .push_back(PooledEntry {
                buf,
                volatile: false,
                seq,
            });
    }

    /// Marks all currently idle pooled buffers `MTLPurgeableStateVolatile` so macOS may reclaim
    /// their physical pages under memory pressure without evicting resident model weights.
    pub fn mark_all_volatile(&self) {
        let mut st = self.inner.state.lock();
        for queue in st.buckets.values_mut() {
            for entry in queue.iter_mut() {
                if !entry.volatile {
                    entry.buf.set_purgeable_state(PurgeableState::Volatile);
                    entry.volatile = true;
                }
            }
        }
    }

    /// Releases all idle pooled buffers (relying on `MetalBuffer::drop` / `CFRelease` so Metal
    /// safely reclaims physical memory once any referencing command buffer finishes).
    pub fn clear(&self) {
        let mut st = self.inner.state.lock();
        st.buckets.clear();
        st.pooled_bytes = 0;
        st.pooled_count = 0;
    }

    pub fn stats(&self) -> BufferPoolStats {
        let st = self.inner.state.lock();
        BufferPoolStats {
            allocations: st.allocations,
            reuses: st.reuses,
            pooled_bytes: st.pooled_bytes,
            pooled_count: st.pooled_count,
            max_pool_bytes: self.inner.max_pool_bytes,
        }
    }
}

/// RAII lease on a pooled [`MetalBuffer`]; automatically returns the buffer to [`MetalBufferPool`]
/// on drop.
pub struct PooledMetalBuffer {
    pool: MetalBufferPool,
    buf: Option<MetalBuffer>,
}

impl PooledMetalBuffer {
    /// Detaches the underlying [`MetalBuffer`] from the pool so it will not be recycled on drop.
    pub fn into_inner(mut self) -> MetalBuffer {
        self.buf.take().expect("PooledMetalBuffer buffer present")
    }
}

impl Deref for PooledMetalBuffer {
    type Target = MetalBuffer;

    fn deref(&self) -> &Self::Target {
        self.buf.as_ref().expect("PooledMetalBuffer buffer present")
    }
}

impl DerefMut for PooledMetalBuffer {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.buf.as_mut().expect("PooledMetalBuffer buffer present")
    }
}

impl Drop for PooledMetalBuffer {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.pool.release(buf);
        }
    }
}
