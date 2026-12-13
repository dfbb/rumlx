use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
#[cfg(target_os = "macos")]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};

use parking_lot::{Condvar, Mutex};
use serde::Deserialize;

use crate::MetalError;
use crate::buffer::{MetalBuffer, PurgeableState};
use crate::device::{MetalCommandStream, MetalContext};

/// Advisory hint on macOS disabling XNU Unified Buffer Cache (UBC) page retention for `file`.
///
/// Prevents streaming multi-gigabyte `.safetensors` shards from polluting the OS page cache
/// and evicting resident GPU/Metal weights during repeated inference runs.
pub fn set_fd_nocache(file: &File) {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `file.as_raw_fd()` is a valid open file descriptor and `F_NOCACHE` takes an int flag.
        unsafe {
            let _ = libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = file;
    }
}

const TENSOR_ALIGN: usize = 256;

/// Default triple-buffered ring depth (1 active GPU block + 1 ready block + 1 loading block).
pub const DEFAULT_RING_SLOTS: usize = 3;

/// Default concurrent `pread` worker thread count per streamed block (saturates Apple NVMe).
pub const DEFAULT_IO_THREADS: usize = 8;

/// Default large-tensor `pread` chunk split size (16 MiB, matching `3rd/mmh3`).
pub const DEFAULT_READ_CHUNK_BYTES: usize = 16 * 1024 * 1024;

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

/// Safetensors element dtype parsed from file headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDtype {
    F32,
    F16,
    Bf16,
    I8,
    U8,
    I32,
    I64,
    U32,
    Other,
}

impl TensorDtype {
    fn from_safetensors_str(s: &str) -> Self {
        match s {
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::Bf16,
            "I8" => Self::I8,
            "U8" => Self::U8,
            "I32" => Self::I32,
            "I64" => Self::I64,
            "U32" => Self::U32,
            _ => Self::Other,
        }
    }
}

/// Location and metadata of a single tensor inside a safetensors shard.
#[derive(Debug, Clone)]
pub struct SafetensorsEntry {
    pub name: String,
    pub shard_idx: usize,
    /// Absolute byte offset from start of the shard file (`8 + header_len + data_offsets[0]`).
    pub file_offset: u64,
    pub byte_len: usize,
    pub dtype: TensorDtype,
    pub shape: Vec<usize>,
}

#[derive(Deserialize)]
struct IndexJson {
    weight_map: HashMap<String, String>,
}

#[derive(Deserialize)]
struct RawTensorHeader {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// Header-only multi-shard safetensors index.
///
/// Opens shard file descriptors without faulting tens of gigabytes of weights into RAM,
/// enabling low-RSS parallel `pread` streaming directly into reusable `MetalBuffer`s.
pub struct SafetensorsIndex {
    shards: Vec<File>,
    shard_paths: Vec<PathBuf>,
    entries: HashMap<String, SafetensorsEntry>,
}

impl SafetensorsIndex {
    /// Opens either a sharded safetensors directory (via `*.safetensors.index.json`)
    /// or all `.safetensors` files in `dir`.
    pub fn open_dir(dir: &Path) -> Result<Self, MetalError> {
        let mut shard_files = Vec::new();
        for candidate in [
            "diffusion_pytorch_model.safetensors.index.json",
            "model.safetensors.index.json",
        ] {
            let idx_path = dir.join(candidate);
            if idx_path.is_file() {
                let raw = std::fs::read_to_string(&idx_path)?;
                let parsed: IndexJson = serde_json::from_str(&raw)?;
                let mut unique: Vec<String> = parsed.weight_map.into_values().collect();
                unique.sort();
                unique.dedup();
                for rel in unique {
                    shard_files.push(dir.join(rel));
                }
                break;
            }
        }
        if shard_files.is_empty() {
            for entry in std::fs::read_dir(dir)? {
                let path = entry?.path();
                if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                    shard_files.push(path);
                }
            }
            shard_files.sort();
        }
        if shard_files.is_empty() {
            return Err(MetalError::Streaming(format!(
                "no .safetensors shards found in {}",
                dir.display()
            )));
        }
        Self::open_files(&shard_files)
    }

    /// Parses only the JSON headers of the given `.safetensors` files.
    pub fn open_files(files: &[PathBuf]) -> Result<Self, MetalError> {
        let mut shards = Vec::with_capacity(files.len());
        let mut shard_paths = Vec::with_capacity(files.len());
        let mut entries = HashMap::new();

        for (shard_idx, path) in files.iter().enumerate() {
            let mut f = File::open(path)?;
            set_fd_nocache(&f);
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf)?;
            let header_len = u64::from_le_bytes(len_buf);
            if header_len == 0 || header_len > 256 * 1024 * 1024 {
                return Err(MetalError::Streaming(format!(
                    "invalid safetensors header length {header_len} in {}",
                    path.display()
                )));
            }
            let mut header_bytes = vec![0u8; header_len as usize];
            f.read_exact(&mut header_bytes)?;
            let data_base = 8u64 + header_len;

            let map: HashMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)?;
            for (name, val) in map {
                if name == "__metadata__" {
                    continue;
                }
                let raw: RawTensorHeader = serde_json::from_value(val)?;
                if raw.data_offsets[1] < raw.data_offsets[0] {
                    return Err(MetalError::Streaming(format!(
                        "invalid data_offsets for tensor '{name}' in {}",
                        path.display()
                    )));
                }
                let byte_len = (raw.data_offsets[1] - raw.data_offsets[0]) as usize;
                entries.insert(
                    name.clone(),
                    SafetensorsEntry {
                        name,
                        shard_idx,
                        file_offset: data_base + raw.data_offsets[0],
                        byte_len,
                        dtype: TensorDtype::from_safetensors_str(&raw.dtype),
                        shape: raw.shape,
                    },
                );
            }
            shards.push(f);
            shard_paths.push(path.clone());
        }

        Ok(Self {
            shards,
            shard_paths,
            entries,
        })
    }

    pub fn shard_paths(&self) -> &[PathBuf] {
        &self.shard_paths
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&self, name: &str) -> Option<&SafetensorsEntry> {
        self.entries.get(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// Reads raw tensor bytes directly from disk into `dst` (`dst.len() == entry.byte_len`).
    pub fn read_tensor_into(&self, name: &str, dst: &mut [u8]) -> Result<(), MetalError> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| MetalError::Streaming(format!("tensor '{name}' not found in index")))?;
        if dst.len() != entry.byte_len {
            return Err(MetalError::Streaming(format!(
                "buffer len {} != tensor '{}' byte_len {}",
                dst.len(),
                name,
                entry.byte_len
            )));
        }
        self.read_range_into(entry.shard_idx, entry.file_offset, dst, &entry.name)
    }

    fn read_range_into(
        &self,
        shard_idx: usize,
        file_offset: u64,
        dst: &mut [u8],
        label: &str,
    ) -> Result<(), MetalError> {
        let file = &self.shards[shard_idx];
        let mut read_so_far = 0usize;
        while read_so_far < dst.len() {
            let n = file.read_at(&mut dst[read_so_far..], file_offset + read_so_far as u64)?;
            if n == 0 {
                return Err(MetalError::Streaming(format!(
                    "unexpected EOF reading tensor '{label}' from {}",
                    self.shard_paths[shard_idx].display()
                )));
            }
            read_so_far += n;
        }
        Ok(())
    }

    /// Groups tensors matching `{prefix}.{layer_idx}.*` into consecutive blocks.
    /// Set `layers_per_block = 1` for single-layer TextEnc streaming or `2` for 2-block DiT streaming.
    pub fn blocks_by_prefix(
        &self,
        prefix: &str,
        max_layers: Option<usize>,
        layers_per_block: usize,
    ) -> Vec<StreamBlockSpec> {
        let layers_per_block = layers_per_block.max(1);
        let mut by_layer: HashMap<usize, Vec<String>> = HashMap::new();
        let dot_prefix = format!("{prefix}.");

        for name in self.entries.keys() {
            if let Some(rest) = name.strip_prefix(&dot_prefix)
                && let Some((idx_str, _)) = rest.split_once('.')
                && let Ok(layer_idx) = idx_str.parse::<usize>()
            {
                if max_layers.is_some_and(|lim| layer_idx >= lim) {
                    continue;
                }
                by_layer.entry(layer_idx).or_default().push(name.clone());
            }
        }

        let mut layer_ids: Vec<usize> = by_layer.keys().copied().collect();
        layer_ids.sort_unstable();

        let mut blocks = Vec::new();
        for (block_index, chunk) in layer_ids.chunks(layers_per_block).enumerate() {
            let mut tensor_names = Vec::new();
            for &lid in chunk {
                if let Some(mut names) = by_layer.remove(&lid) {
                    names.sort();
                    tensor_names.extend(names);
                }
            }
            blocks.push(StreamBlockSpec {
                block_index,
                tensor_names,
            });
        }
        blocks
    }

    /// Convenience grouping for Qwen3-VL TextEncoder single-layer streaming
    /// (`model.language_model.layers.{0..max_layers}.*`).
    pub fn qwen3_vl_text_encoder_blocks(&self, max_layers: Option<usize>) -> Vec<StreamBlockSpec> {
        self.blocks_by_prefix("model.language_model.layers", max_layers, 1)
    }

    /// Convenience grouping for FastH3 DiT blocks (`transformer_blocks.{i}.*`, including
    /// `attn.to_gate_compress.weight`, `adaln_proj`, `attn`, `ff`, and `norm` tensors).
    /// Supports both 1-block and 2-block (`blocks_per_slot = 2`) streaming.
    pub fn fasth3_dit_blocks(&self, blocks_per_slot: usize) -> Vec<StreamBlockSpec> {
        self.blocks_by_prefix("transformer_blocks", None, blocks_per_slot.max(1))
    }
}

/// Logical block definition grouping one or more model layers streamed together.
#[derive(Debug, Clone)]
pub struct StreamBlockSpec {
    pub block_index: usize,
    pub tensor_names: Vec<String>,
}

/// Optional dynamic LoRA adapter metadata bound to a base tensor inside a streamed block.
#[derive(Debug, Clone)]
pub struct LoraTensorPatch {
    pub target_tensor: String,
    pub lora_a_name: String,
    pub lora_b_name: String,
    pub scale: f32,
}

/// Offset and metadata of one streamed tensor inside a reusable slot `MetalBuffer`.
#[derive(Debug, Clone)]
pub struct StreamedTensorView {
    pub name: String,
    pub byte_offset: usize,
    pub byte_len: usize,
    pub dtype: TensorDtype,
    pub shape: Vec<usize>,
}

/// Configuration for [`SsdBlockStreamer::with_config`].
#[derive(Debug, Clone)]
pub struct StreamerConfig {
    /// Ring buffer slot count (enforced `>= 3` for full IO+encode+GPU overlap).
    pub ring_slots: usize,
    /// Concurrent `pread` worker threads per block load (default 8).
    pub io_threads: usize,
    /// Maximum byte length per `pread` slice so large tensors shard across IO workers (default 16 MiB).
    pub read_chunk_bytes: usize,
    /// Optional dynamic LoRA patches per block index.
    pub block_loras: HashMap<usize, Vec<LoraTensorPatch>>,
}

impl Default for StreamerConfig {
    fn default() -> Self {
        Self {
            ring_slots: DEFAULT_RING_SLOTS,
            io_threads: DEFAULT_IO_THREADS,
            read_chunk_bytes: DEFAULT_READ_CHUNK_BYTES,
            block_loras: HashMap::new(),
        }
    }
}

/// Immutable per-load snapshot handed to [`StreamedBlockGuard`] at `acquire()` time so consumer
/// reads (`with_slot`, `buffer()`, `tensor()`, `copy_tensor_bytes()`) hold **zero** locks!
struct SlotSnapshot {
    tensors: Vec<StreamedTensorView>,
    tensor_map: HashMap<String, usize>,
    lora_entries: Vec<LoraTensorPatch>,
}

/// Lightweight scheduler state per ring slot (protected by `Mutex<StreamerState>`).
/// Never holds the `MetalBuffer` itself, so background IO never blocks on consumer GPU work!
struct SlotMeta {
    buffer: Arc<MetalBuffer>,
    loaded_block: Option<usize>,
    snapshot: Option<Arc<SlotSnapshot>>,
    in_use: bool,
    loading: bool,
    /// `false` once a block is queued/loaded into this slot until a consumer acquires and drops
    /// its [`StreamedBlockGuard`]; `true` once empty or already consumed. Background IO MUST NOT
    /// evict a slot where `loaded_block.is_some() && !consumed`.
    consumed: bool,
    load_error: Option<String>,
}

struct StreamerState {
    slots: Vec<SlotMeta>,
    pending_queue: VecDeque<usize>,
    shutdown: bool,
}

#[derive(Clone)]
struct ReadTask {
    shard_idx: usize,
    file_offset: u64,
    dst_offset: usize,
    byte_len: usize,
    label: String,
}

struct ReadBatch {
    index: Arc<SafetensorsIndex>,
    dst_base_addr: usize,
    dst_cap: usize,
    tasks: Vec<ReadTask>,
    next_task: AtomicUsize,
    remaining_workers: AtomicUsize,
    first_error: Mutex<Option<String>>,
    done_lock: Mutex<bool>,
    done_cv: Condvar,
}

impl ReadBatch {
    fn run_worker(&self) {
        loop {
            let idx = self.next_task.fetch_add(1, Ordering::Relaxed);
            if idx >= self.tasks.len() {
                break;
            }
            if self.first_error.lock().is_some() {
                break;
            }
            let task = &self.tasks[idx];
            let end = task.dst_offset + task.byte_len;
            if end > self.dst_cap {
                let mut err = self.first_error.lock();
                if err.is_none() {
                    *err = Some(format!(
                        "slot overflow loading '{}' ({end} > {})",
                        task.label, self.dst_cap
                    ));
                }
                break;
            }
            // SAFETY: Every `ReadTask` writes to a disjoint `[dst_offset..end]` range inside the
            // exclusively-owned `loading == true` slot buffer.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    (self.dst_base_addr + task.dst_offset) as *mut u8,
                    task.byte_len,
                )
            };
            if let Err(e) =
                self.index
                    .read_range_into(task.shard_idx, task.file_offset, dst, &task.label)
            {
                let mut err = self.first_error.lock();
                if err.is_none() {
                    *err = Some(e.to_string());
                }
                break;
            }
        }
        if self.remaining_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
            let mut done = self.done_lock.lock();
            *done = true;
            self.done_cv.notify_all();
        }
    }
}

struct PreadPoolState {
    generation: u64,
    current_batch: Option<Arc<ReadBatch>>,
    shutdown: bool,
}

/// Persistent N-thread `pread` worker pool (default 8 threads) reading disjoint tensor chunks
/// concurrently into a single ring slot with zero thread-spawn overhead per block.
struct ParallelPreadPool {
    shared: Arc<(Mutex<PreadPoolState>, Condvar)>,
    workers: Vec<JoinHandle<()>>,
    num_threads: usize,
}

impl ParallelPreadPool {
    fn new(num_threads: usize) -> Result<Self, MetalError> {
        let num_threads = num_threads.clamp(1, 32);
        let shared = Arc::new((
            Mutex::new(PreadPoolState {
                generation: 0,
                current_batch: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let mut workers = Vec::with_capacity(num_threads);
        for wid in 0..num_threads {
            let shared_w = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("rumlx-pread-{wid}"))
                .spawn(move || {
                    let (lock, cv) = &*shared_w;
                    let mut seen_gen = 0u64;
                    loop {
                        let batch = {
                            let mut st = lock.lock();
                            while !st.shutdown && st.generation == seen_gen {
                                cv.wait(&mut st);
                            }
                            if st.shutdown {
                                return;
                            }
                            seen_gen = st.generation;
                            st.current_batch.clone()
                        };
                        if let Some(batch) = batch {
                            batch.run_worker();
                        }
                    }
                })
                .map_err(|e| {
                    MetalError::Streaming(format!("failed to spawn pread worker {wid}: {e}"))
                })?;
            workers.push(handle);
        }
        Ok(Self {
            shared,
            workers,
            num_threads,
        })
    }

    fn execute(
        &self,
        index: &Arc<SafetensorsIndex>,
        dst_base_addr: usize,
        dst_cap: usize,
        tasks: Vec<ReadTask>,
    ) -> Option<String> {
        if tasks.is_empty() {
            return None;
        }
        // Fast inline path for tiny synthetic test blocks (< 64 KiB total and <= 2 tasks).
        let total_bytes: usize = tasks.iter().map(|t| t.byte_len).sum();
        if self.num_threads <= 1 || (tasks.len() <= 2 && total_bytes < 64 * 1024) {
            for task in &tasks {
                let end = task.dst_offset + task.byte_len;
                if end > dst_cap {
                    return Some(format!(
                        "slot overflow loading '{}' ({end} > {dst_cap})",
                        task.label
                    ));
                }
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (dst_base_addr + task.dst_offset) as *mut u8,
                        task.byte_len,
                    )
                };
                if let Err(e) =
                    index.read_range_into(task.shard_idx, task.file_offset, dst, &task.label)
                {
                    return Some(e.to_string());
                }
            }
            return None;
        }

        let batch = Arc::new(ReadBatch {
            index: Arc::clone(index),
            dst_base_addr,
            dst_cap,
            tasks,
            next_task: AtomicUsize::new(0),
            remaining_workers: AtomicUsize::new(self.num_threads),
            first_error: Mutex::new(None),
            done_lock: Mutex::new(false),
            done_cv: Condvar::new(),
        });

        {
            let (lock, cv) = &*self.shared;
            let mut st = lock.lock();
            st.current_batch = Some(Arc::clone(&batch));
            st.generation += 1;
            cv.notify_all();
        }

        let mut done = batch.done_lock.lock();
        while !*done {
            batch.done_cv.wait(&mut done);
        }
        drop(done);

        // Clear batch reference so the Arc drops immediately.
        self.shared.0.lock().current_batch = None;
        batch.first_error.lock().take()
    }
}

impl Drop for ParallelPreadPool {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.shared;
            let mut st = lock.lock();
            st.shutdown = true;
            st.current_batch = None;
            cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Lock-free triple-buffered (N >= 3 slots) async background-IO ring prefetcher with an
/// 8-thread concurrent `pread` pool streaming safetensors blocks directly into reusable
/// `MetalBuffer`s with 100% IO/compute overlap.
pub struct SsdBlockStreamer {
    shared: Arc<(Mutex<StreamerState>, Condvar)>,
    blocks_loaded_total: Arc<AtomicU64>,
    worker: Option<JoinHandle<()>>,
    num_blocks: usize,
    num_slots: usize,
    io_threads: usize,
    slot_capacity_bytes: usize,
}

impl SsdBlockStreamer {
    /// Creates a streamer with `ring_slots.max(3)` reusable shared `MetalBuffer`s and an
    /// 8-thread concurrent `pread` pool sized to the largest block in `blocks`.
    pub fn new(
        ctx: &MetalContext,
        index: Arc<SafetensorsIndex>,
        blocks: Vec<StreamBlockSpec>,
        ring_slots: usize,
    ) -> Result<Self, MetalError> {
        Self::with_config(
            ctx,
            index,
            blocks,
            StreamerConfig {
                ring_slots: ring_slots.max(DEFAULT_RING_SLOTS),
                ..Default::default()
            },
        )
    }

    /// Creates a streamer with optional per-block dynamic LoRA descriptors attached to each slot.
    pub fn with_lora(
        ctx: &MetalContext,
        index: Arc<SafetensorsIndex>,
        blocks: Vec<StreamBlockSpec>,
        ring_slots: usize,
        block_loras: HashMap<usize, Vec<LoraTensorPatch>>,
    ) -> Result<Self, MetalError> {
        Self::with_config(
            ctx,
            index,
            blocks,
            StreamerConfig {
                ring_slots: ring_slots.max(DEFAULT_RING_SLOTS),
                block_loras,
                ..Default::default()
            },
        )
    }

    /// Creates a streamer with explicit ring depth (`>= 3`), parallel `pread` thread count,
    /// chunk split size, and per-block LoRA metadata.
    pub fn with_config(
        ctx: &MetalContext,
        index: Arc<SafetensorsIndex>,
        blocks: Vec<StreamBlockSpec>,
        config: StreamerConfig,
    ) -> Result<Self, MetalError> {
        if blocks.is_empty() {
            return Err(MetalError::Streaming(
                "SsdBlockStreamer requires at least one block".to_string(),
            ));
        }
        let ring_slots = config.ring_slots.max(DEFAULT_RING_SLOTS);
        let io_threads = config.io_threads.clamp(1, 32);
        let read_chunk_bytes = config.read_chunk_bytes.max(64 * 1024);

        // Precompute maximum aligned slot size across all blocks.
        let mut max_slot_bytes = 4096usize;
        for blk in &blocks {
            let mut offset = 0usize;
            for name in &blk.tensor_names {
                let entry = index.get(name).ok_or_else(|| {
                    MetalError::Streaming(format!(
                        "block {} references missing tensor '{}'",
                        blk.block_index, name
                    ))
                })?;
                offset = align_up(offset, TENSOR_ALIGN);
                offset += entry.byte_len;
            }
            max_slot_bytes = max_slot_bytes.max(align_up(offset, 4096));
        }

        let mut slots = Vec::with_capacity(ring_slots);
        for _ in 0..ring_slots {
            // Uninitialized shared allocation avoids up-front CPU zero-fill page faults.
            let buffer = Arc::new(ctx.alloc_shared_uninit(max_slot_bytes)?);
            slots.push(SlotMeta {
                buffer,
                loaded_block: None,
                snapshot: None,
                in_use: false,
                loading: false,
                consumed: true,
                load_error: None,
            });
        }

        let num_blocks = blocks.len();
        let shared = Arc::new((
            Mutex::new(StreamerState {
                slots,
                pending_queue: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let blocks_loaded_total = Arc::new(AtomicU64::new(0));
        let pread_pool = ParallelPreadPool::new(io_threads)?;

        let shared_bg = Arc::clone(&shared);
        let loaded_bg = Arc::clone(&blocks_loaded_total);
        let block_loras = config.block_loras;
        let worker = thread::Builder::new()
            .name("rumlx-ssd-streamer".to_string())
            .spawn(move || {
                Self::io_loop(
                    shared_bg,
                    loaded_bg,
                    index,
                    blocks,
                    block_loras,
                    pread_pool,
                    read_chunk_bytes,
                );
            })
            .map_err(|e| MetalError::Streaming(format!("failed to spawn IO thread: {e}")))?;

        Ok(Self {
            shared,
            blocks_loaded_total,
            worker: Some(worker),
            num_blocks,
            num_slots: ring_slots,
            io_threads,
            slot_capacity_bytes: max_slot_bytes,
        })
    }

    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    pub fn io_threads(&self) -> usize {
        self.io_threads
    }

    pub fn slot_capacity_bytes(&self) -> usize {
        self.slot_capacity_bytes
    }

    /// Total number of block loads performed from disk by the background IO engine.
    pub fn blocks_loaded_count(&self) -> u64 {
        self.blocks_loaded_total.load(Ordering::Acquire)
    }

    /// Marks idle consumed ring slots as `MTLPurgeableStateVolatile` when streaming is paused.
    pub fn mark_idle_slots_volatile(&self) {
        let (lock, _) = &*self.shared;
        let st = lock.lock();
        for slot in &st.slots {
            if !slot.in_use && !slot.loading && slot.consumed {
                slot.buffer.set_purgeable_state(PurgeableState::Volatile);
            }
        }
    }

    /// Enqueues asynchronous background disk prefetch for `block_idx` into a free ring slot.
    pub fn prefetch(&self, block_idx: usize) -> Result<(), MetalError> {
        if block_idx >= self.num_blocks {
            return Err(MetalError::Streaming(format!(
                "block_idx {block_idx} out of range (num_blocks={})",
                self.num_blocks
            )));
        }
        let (lock, cv) = &*self.shared;
        let mut st = lock.lock();
        if let Some(slot) = st
            .slots
            .iter_mut()
            .find(|s| s.loaded_block == Some(block_idx) && s.load_error.is_none())
        {
            // Pin already-resident slot as pending consumption so background IO does not evict it
            // before `acquire(block_idx)` claims it.
            slot.consumed = false;
            return Ok(());
        }
        if !st.pending_queue.contains(&block_idx) {
            st.pending_queue.push_back(block_idx);
            cv.notify_all();
        }
        Ok(())
    }

    /// Waits for `block_idx` to finish loading into a reusable `MetalBuffer` and returns a
    /// lock-free RAII guard. Dropping the guard (or handing it to
    /// [`StreamedBlockGuard::release_after_stream`]) releases the slot to the background prefetcher.
    pub fn acquire(&self, block_idx: usize) -> Result<StreamedBlockGuard, MetalError> {
        if block_idx >= self.num_blocks {
            return Err(MetalError::Streaming(format!(
                "block_idx {block_idx} out of range (num_blocks={})",
                self.num_blocks
            )));
        }
        let (lock, cv) = &*self.shared;
        let mut st = lock.lock();
        loop {
            if let Some(slot_idx) = st
                .slots
                .iter()
                .position(|s| s.loaded_block == Some(block_idx) && !s.loading)
            {
                if let Some(err) = st.slots[slot_idx].load_error.take() {
                    st.slots[slot_idx].loaded_block = None;
                    st.slots[slot_idx].snapshot = None;
                    st.slots[slot_idx].consumed = true;
                    cv.notify_all();
                    return Err(MetalError::Streaming(err));
                }
                let buffer = Arc::clone(&st.slots[slot_idx].buffer);
                let snapshot = Arc::clone(
                    st.slots[slot_idx]
                        .snapshot
                        .as_ref()
                        .expect("loaded slot must have snapshot"),
                );
                st.slots[slot_idx].in_use = true;
                return Ok(StreamedBlockGuard {
                    shared: Arc::clone(&self.shared),
                    buffer,
                    snapshot,
                    slot_idx,
                    block_index: block_idx,
                });
            }
            if st.shutdown {
                return Err(MetalError::Streaming(
                    "SsdBlockStreamer shut down while waiting for block".to_string(),
                ));
            }

            let in_slot_loading = st
                .slots
                .iter()
                .any(|s| s.loaded_block == Some(block_idx) && s.loading);
            if !in_slot_loading {
                if let Some(pos) = st.pending_queue.iter().position(|&b| b == block_idx) {
                    if pos > 0 {
                        st.pending_queue.remove(pos);
                        st.pending_queue.push_front(block_idx);
                    }
                } else {
                    st.pending_queue.push_front(block_idx);
                }

                // Deadlock safeguard if a caller prefetched `ring_slots` other blocks, abandoned
                // them without acquiring, and then requested a different `block_idx`: if no slot
                // is free/consumed/loading/in_use, explicitly release the oldest unconsumed slot.
                let any_available_or_active = st
                    .slots
                    .iter()
                    .any(|s| s.in_use || s.loading || s.loaded_block.is_none() || s.consumed);
                if !any_available_or_active
                    && let Some((evict_idx, _)) = st
                        .slots
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, s)| s.loaded_block.unwrap_or(usize::MAX))
                {
                    st.slots[evict_idx].consumed = true;
                }
                cv.notify_all();
            }

            cv.wait(&mut st);
        }
    }

    fn io_loop(
        shared: Arc<(Mutex<StreamerState>, Condvar)>,
        blocks_loaded_total: Arc<AtomicU64>,
        index: Arc<SafetensorsIndex>,
        blocks: Vec<StreamBlockSpec>,
        block_loras: HashMap<usize, Vec<LoraTensorPatch>>,
        pread_pool: ParallelPreadPool,
        read_chunk_bytes: usize,
    ) {
        let (lock, cv) = &*shared;
        loop {
            let (slot_idx, block_idx, buf_arc) = {
                let mut st = lock.lock();
                loop {
                    if st.shutdown {
                        return;
                    }
                    // Look for an empty slot first, otherwise evict ONLY an already-consumed slot
                    // (never an unconsumed `loaded && !consumed` slot), preferring the consumed
                    // slot with the smallest `loaded_block` index.
                    let free_slot = st
                        .slots
                        .iter()
                        .position(|s| !s.in_use && !s.loading && s.loaded_block.is_none())
                        .or_else(|| {
                            st.slots
                                .iter()
                                .enumerate()
                                .filter(|(_, s)| !s.in_use && !s.loading && s.consumed)
                                .min_by_key(|(_, s)| s.loaded_block.unwrap_or(0))
                                .map(|(idx, _)| idx)
                        });
                    if let (Some(slot_i), Some(blk_i)) =
                        (free_slot, st.pending_queue.front().copied())
                    {
                        st.pending_queue.pop_front();
                        // Skip if another slot already has this block cleanly loaded/loading.
                        if let Some(existing) = st
                            .slots
                            .iter_mut()
                            .find(|s| s.loaded_block == Some(blk_i) && s.load_error.is_none())
                        {
                            existing.consumed = false;
                            continue;
                        }
                        st.slots[slot_i].loaded_block = Some(blk_i);
                        st.slots[slot_i].loading = true;
                        st.slots[slot_i].consumed = false;
                        st.slots[slot_i].load_error = None;
                        st.slots[slot_i].snapshot = None;
                        let buf_arc = Arc::clone(&st.slots[slot_i].buffer);
                        break (slot_i, blk_i, buf_arc);
                    }
                    cv.wait(&mut st);
                }
            };

            // Lock is completely released here: 8-thread parallel `pread` runs concurrently with
            // GPU command encoding and execution on other slots!
            buf_arc.set_purgeable_state(PurgeableState::NonVolatile);
            let spec = &blocks[block_idx];
            let mut tensors = Vec::with_capacity(spec.tensor_names.len());
            let mut tensor_map = HashMap::with_capacity(spec.tensor_names.len());
            let mut read_tasks = Vec::with_capacity(spec.tensor_names.len() * 2);
            let mut load_err: Option<String> = None;

            // Sort tensors by `(shard_idx, file_offset)` for sequential NVMe/APFS disk reads.
            let mut ordered_entries: Vec<&SafetensorsEntry> =
                Vec::with_capacity(spec.tensor_names.len());
            for name in &spec.tensor_names {
                match index.get(name) {
                    Some(entry) => ordered_entries.push(entry),
                    None => {
                        load_err = Some(format!("missing tensor '{name}' in safetensors index"));
                        break;
                    }
                }
            }
            ordered_entries.sort_by_key(|e| (e.shard_idx, e.file_offset));

            if load_err.is_none() {
                match buf_arc.shared_mut_ptr_raw() {
                    Ok((dst_ptr, dst_cap)) => {
                        let mut offset = 0usize;
                        let mut total_bytes = 0usize;
                        for entry in &ordered_entries {
                            offset = align_up(offset, TENSOR_ALIGN);
                            let end = offset + entry.byte_len;
                            if end > dst_cap {
                                load_err = Some(format!(
                                    "slot overflow loading '{}' ({end} > {dst_cap})",
                                    entry.name
                                ));
                                break;
                            }
                            let view_idx = tensors.len();
                            tensors.push(StreamedTensorView {
                                name: entry.name.clone(),
                                byte_offset: offset,
                                byte_len: entry.byte_len,
                                dtype: entry.dtype,
                                shape: entry.shape.clone(),
                            });
                            tensor_map.insert(entry.name.clone(), view_idx);
                            total_bytes += entry.byte_len;
                            offset = end;
                        }

                        if load_err.is_none() {
                            // Choose chunk size so large blocks always fan out across all 8 threads
                            // (e.g., 16 MiB cap, or smaller when a block has few large tensors).
                            let adaptive_chunk = if total_bytes >= 512 * 1024 {
                                (total_bytes / (pread_pool.num_threads * 2))
                                    .clamp(256 * 1024, read_chunk_bytes)
                            } else {
                                read_chunk_bytes
                            };

                            for (view, entry) in tensors.iter().zip(ordered_entries.iter()) {
                                let mut pos = 0usize;
                                while pos < entry.byte_len {
                                    let chunk = (entry.byte_len - pos).min(adaptive_chunk);
                                    read_tasks.push(ReadTask {
                                        shard_idx: entry.shard_idx,
                                        file_offset: entry.file_offset + pos as u64,
                                        dst_offset: view.byte_offset + pos,
                                        byte_len: chunk,
                                        label: entry.name.clone(),
                                    });
                                    pos += chunk;
                                }
                            }

                            load_err = pread_pool.execute(
                                &index,
                                dst_ptr as usize,
                                dst_cap,
                                read_tasks,
                            );
                        }
                    }
                    Err(e) => {
                        load_err = Some(e.to_string());
                    }
                }
            }

            let loras = block_loras.get(&block_idx).cloned().unwrap_or_default();
            let snapshot = Arc::new(SlotSnapshot {
                tensors,
                tensor_map,
                lora_entries: loras,
            });
            blocks_loaded_total.fetch_add(1, Ordering::Release);

            let mut st = lock.lock();
            st.slots[slot_idx].snapshot = Some(snapshot);
            st.slots[slot_idx].load_error = load_err;
            st.slots[slot_idx].loading = false;
            st.slots[slot_idx].consumed = false;
            cv.notify_all();
        }
    }
}

impl Drop for SsdBlockStreamer {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.shared;
            let mut st = lock.lock();
            st.shutdown = true;
            cv.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Lock-free RAII lease on a loaded ring slot returned by [`SsdBlockStreamer::acquire`].
///
/// While alive, the background IO engine will never overwrite this slot's reusable `MetalBuffer`,
/// and **no mutex is held** during `with_slot`, `buffer()`, or GPU kernel encoding!
pub struct StreamedBlockGuard {
    shared: Arc<(Mutex<StreamerState>, Condvar)>,
    buffer: Arc<MetalBuffer>,
    snapshot: Arc<SlotSnapshot>,
    slot_idx: usize,
    block_index: usize,
}

impl StreamedBlockGuard {
    pub fn block_index(&self) -> usize {
        self.block_index
    }

    pub fn slot_index(&self) -> usize {
        self.slot_idx
    }

    /// Direct lock-free reference to the slot's reusable `MetalBuffer`.
    pub fn buffer(&self) -> &MetalBuffer {
        &self.buffer
    }

    /// Direct lock-free slice of loaded tensor views in this slot.
    pub fn tensors(&self) -> &[StreamedTensorView] {
        &self.snapshot.tensors
    }

    /// Direct lock-free slice of dynamic LoRA patches attached to this block.
    pub fn lora_entries(&self) -> &[LoraTensorPatch] {
        &self.snapshot.lora_entries
    }

    /// Executes a closure with direct lock-free read-only access to the slot's reusable
    /// `MetalBuffer`, tensor slice descriptors, and attached LoRA patches.
    ///
    /// **Zero mutexes are held while `f` executes**, allowing 100% overlap between GPU encoding/
    /// execution on this slot and 8-thread background `pread` on other ring slots.
    pub fn with_slot<R>(
        &self,
        f: impl FnOnce(&MetalBuffer, &[StreamedTensorView], &[LoraTensorPatch]) -> R,
    ) -> R {
        f(
            &self.buffer,
            &self.snapshot.tensors,
            &self.snapshot.lora_entries,
        )
    }

    /// Looks up a tensor view by name inside this loaded block (lock-free).
    pub fn tensor(&self, name: &str) -> Option<StreamedTensorView> {
        self.snapshot
            .tensor_map
            .get(name)
            .map(|&i| self.snapshot.tensors[i].clone())
    }

    /// Copies the bytes of a named tensor out of the reusable `MetalBuffer` into a host `Vec<u8>`
    /// (lock-free).
    pub fn copy_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, MetalError> {
        let &idx = self
            .snapshot
            .tensor_map
            .get(name)
            .ok_or_else(|| MetalError::Streaming(format!("tensor '{name}' not in block")))?;
        let view = &self.snapshot.tensors[idx];
        let all = self.buffer.as_bytes()?;
        Ok(all[view.byte_offset..view.byte_offset + view.byte_len].to_vec())
    }

    /// Hands ownership of this slot lease to `stream`'s Metal command buffer completion handler
    /// so the slot is returned to the background prefetcher asynchronously the moment the GPU
    /// finishes reading it — eliminating per-block `stream.sync()` stalls!
    pub fn release_after_stream(
        self,
        stream: &mut MetalCommandStream,
        commit_now: bool,
    ) -> Result<(), MetalError> {
        stream.on_completed(commit_now, move || {
            drop(self);
        })
    }
}

impl Drop for StreamedBlockGuard {
    fn drop(&mut self) {
        let (lock, cv) = &*self.shared;
        let mut st = lock.lock();
        st.slots[self.slot_idx].in_use = false;
        st.slots[self.slot_idx].consumed = true;
        cv.notify_all();
    }
}
