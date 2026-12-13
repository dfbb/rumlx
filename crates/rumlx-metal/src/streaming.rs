use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
#[cfg(target_os = "macos")]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::{self, JoinHandle};

use parking_lot::{Condvar, Mutex};
use serde::Deserialize;

use crate::MetalError;
use crate::buffer::MetalBuffer;
use crate::device::MetalContext;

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
/// enabling low-RSS streaming via `pread` directly into reusable `MetalBuffer`s.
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
        self.read_entry_into(entry, dst)
    }

    fn read_entry_into(&self, entry: &SafetensorsEntry, dst: &mut [u8]) -> Result<(), MetalError> {
        let file = &self.shards[entry.shard_idx];
        let mut read_so_far = 0usize;
        while read_so_far < dst.len() {
            let n = file.read_at(&mut dst[read_so_far..], entry.file_offset + read_so_far as u64)?;
            if n == 0 {
                return Err(MetalError::Streaming(format!(
                    "unexpected EOF reading tensor '{}' from {}",
                    entry.name,
                    self.shard_paths[entry.shard_idx].display()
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

struct SlotBuffer {
    buffer: MetalBuffer,
    loaded_block: Option<usize>,
    tensors: Vec<StreamedTensorView>,
    tensor_map: HashMap<String, usize>,
    lora_entries: Vec<LoraTensorPatch>,
    in_use: bool,
    loading: bool,
    /// `false` once a block is queued/loaded into this slot until a consumer acquires and drops
    /// its [`StreamedBlockGuard`]; `true` once empty or already consumed. Background IO MUST NOT
    /// evict a slot where `loaded_block.is_some() && !consumed`.
    consumed: bool,
    load_error: Option<String>,
}

struct StreamerShared {
    slots: Vec<SlotBuffer>,
    pending_queue: VecDeque<usize>,
    shutdown: bool,
}

/// Double-buffered async background-IO ring prefetcher streaming safetensors layers/blocks
/// directly from disk into reusable `MetalBuffer`s.
pub struct SsdBlockStreamer {
    shared: Arc<(Mutex<StreamerShared>, Condvar)>,
    blocks_loaded_total: Arc<AtomicU64>,
    worker: Option<JoinHandle<()>>,
    num_blocks: usize,
    slot_capacity_bytes: usize,
}

impl SsdBlockStreamer {
    /// Creates a new streamer with `ring_slots` (minimum 2 for double-buffering) reusable
    /// shared `MetalBuffer`s sized to the largest block in `blocks`.
    pub fn new(
        ctx: &MetalContext,
        index: Arc<SafetensorsIndex>,
        blocks: Vec<StreamBlockSpec>,
        ring_slots: usize,
    ) -> Result<Self, MetalError> {
        Self::with_lora(ctx, index, blocks, ring_slots, HashMap::new())
    }

    /// Creates a streamer with optional per-block dynamic LoRA descriptors attached to each slot.
    pub fn with_lora(
        ctx: &MetalContext,
        index: Arc<SafetensorsIndex>,
        blocks: Vec<StreamBlockSpec>,
        ring_slots: usize,
        block_loras: HashMap<usize, Vec<LoraTensorPatch>>,
    ) -> Result<Self, MetalError> {
        if blocks.is_empty() {
            return Err(MetalError::Streaming(
                "SsdBlockStreamer requires at least one block".to_string(),
            ));
        }
        let ring_slots = ring_slots.max(2);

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
            let buffer = ctx.alloc_shared(max_slot_bytes)?;
            slots.push(SlotBuffer {
                buffer,
                loaded_block: None,
                tensors: Vec::new(),
                tensor_map: HashMap::new(),
                lora_entries: Vec::new(),
                in_use: false,
                loading: false,
                consumed: true,
                load_error: None,
            });
        }

        let num_blocks = blocks.len();
        let shared = Arc::new((
            Mutex::new(StreamerShared {
                slots,
                pending_queue: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let blocks_loaded_total = Arc::new(AtomicU64::new(0));

        let shared_bg = Arc::clone(&shared);
        let loaded_bg = Arc::clone(&blocks_loaded_total);
        let worker = thread::Builder::new()
            .name("rumlx-ssd-streamer".to_string())
            .spawn(move || {
                Self::io_loop(shared_bg, loaded_bg, index, blocks, block_loras);
            })
            .map_err(|e| MetalError::Streaming(format!("failed to spawn IO thread: {e}")))?;

        Ok(Self {
            shared,
            blocks_loaded_total,
            worker: Some(worker),
            num_blocks,
            slot_capacity_bytes: max_slot_bytes,
        })
    }

    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    pub fn slot_capacity_bytes(&self) -> usize {
        self.slot_capacity_bytes
    }

    /// Total number of block loads performed from disk by the background IO thread.
    pub fn blocks_loaded_count(&self) -> u64 {
        self.blocks_loaded_total.load(Ordering::Acquire)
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
            // before `acquire(block_idx)` claims it (e.g. when starting a new denoising step).
            slot.consumed = false;
            return Ok(());
        }
        if !st.pending_queue.contains(&block_idx) {
            st.pending_queue.push_back(block_idx);
            cv.notify_all();
        }
        Ok(())
    }

    /// Waits for `block_idx` to finish loading into a reusable `MetalBuffer` and returns an RAII
    /// guard. Dropping the guard marks the slot consumed and releases it to the background prefetcher.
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
                    st.slots[slot_idx].consumed = true;
                    cv.notify_all();
                    return Err(MetalError::Streaming(err));
                }
                st.slots[slot_idx].in_use = true;
                return Ok(StreamedBlockGuard {
                    shared: Arc::clone(&self.shared),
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
                let any_available_or_active = st.slots.iter().any(|s| {
                    s.in_use || s.loading || s.loaded_block.is_none() || s.consumed
                });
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
        shared: Arc<(Mutex<StreamerShared>, Condvar)>,
        blocks_loaded_total: Arc<AtomicU64>,
        index: Arc<SafetensorsIndex>,
        blocks: Vec<StreamBlockSpec>,
        block_loras: HashMap<usize, Vec<LoraTensorPatch>>,
    ) {
        let (lock, cv) = &*shared;
        loop {
            let (slot_idx, block_idx, mut buf) = {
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
                        st.slots[slot_i].tensors.clear();
                        st.slots[slot_i].tensor_map.clear();
                        st.slots[slot_i].lora_entries.clear();
                        // Temporarily swap out raw pointer info by keeping lock released during disk IO:
                        // We acquire raw byte slice safely because `loading == true` prevents any other
                        // reader or writer from touching `slots[slot_i].buffer`.
                        let ptr = st.slots[slot_i]
                            .buffer
                            .as_mut_capacity_bytes()
                            .expect("streamer slot uses shared storage")
                            .as_mut_ptr();
                        let cap = st.slots[slot_i].buffer.capacity_bytes();
                        break (slot_i, blk_i, (ptr as usize, cap));
                    }
                    cv.wait(&mut st);
                }
            };

            let spec = &blocks[block_idx];
            let mut tensors = Vec::with_capacity(spec.tensor_names.len());
            let mut tensor_map = HashMap::with_capacity(spec.tensor_names.len());
            let mut offset = 0usize;
            let mut load_err: Option<String> = None;

            // SAFETY: `slots[slot_idx].loading == true` guarantees exclusive access to this
            // slot's backing `MetalBuffer` memory while `lock` is dropped.
            let slot_mem = unsafe { std::slice::from_raw_parts_mut(buf.0 as *mut u8, buf.1) };

            for name in &spec.tensor_names {
                match index.get(name) {
                    Some(entry) => {
                        offset = align_up(offset, TENSOR_ALIGN);
                        let end = offset + entry.byte_len;
                        if end > slot_mem.len() {
                            load_err = Some(format!(
                                "slot overflow loading '{name}' ({end} > {})",
                                slot_mem.len()
                            ));
                            break;
                        }
                        if let Err(e) = index.read_entry_into(entry, &mut slot_mem[offset..end]) {
                            load_err = Some(e.to_string());
                            break;
                        }
                        let view_idx = tensors.len();
                        tensors.push(StreamedTensorView {
                            name: name.clone(),
                            byte_offset: offset,
                            byte_len: entry.byte_len,
                            dtype: entry.dtype,
                            shape: entry.shape.clone(),
                        });
                        tensor_map.insert(name.clone(), view_idx);
                        offset = end;
                    }
                    None => {
                        load_err = Some(format!("missing tensor '{name}' in safetensors index"));
                        break;
                    }
                }
            }
            let _ = &mut buf;

            let loras = block_loras.get(&block_idx).cloned().unwrap_or_default();
            blocks_loaded_total.fetch_add(1, Ordering::Release);
            let mut st = lock.lock();
            st.slots[slot_idx].tensors = tensors;
            st.slots[slot_idx].tensor_map = tensor_map;
            st.slots[slot_idx].lora_entries = loras;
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

/// RAII lease on a loaded ring slot returned by [`SsdBlockStreamer::acquire`].
///
/// While alive, the background IO thread will never overwrite this slot's reusable `MetalBuffer`.
pub struct StreamedBlockGuard {
    shared: Arc<(Mutex<StreamerShared>, Condvar)>,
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

    /// Executes a closure with direct read-only access to the slot's reusable `MetalBuffer`,
    /// its tensor slice descriptors, and attached LoRA patches.
    pub fn with_slot<R>(
        &self,
        f: impl FnOnce(&MetalBuffer, &[StreamedTensorView], &[LoraTensorPatch]) -> R,
    ) -> R {
        let (lock, _) = &*self.shared;
        let st = lock.lock();
        let slot = &st.slots[self.slot_idx];
        f(&slot.buffer, &slot.tensors, &slot.lora_entries)
    }

    /// Looks up a tensor view by name inside this loaded block.
    pub fn tensor(&self, name: &str) -> Option<StreamedTensorView> {
        let (lock, _) = &*self.shared;
        let st = lock.lock();
        let slot = &st.slots[self.slot_idx];
        slot.tensor_map.get(name).map(|&i| slot.tensors[i].clone())
    }

    /// Copies the bytes of a named tensor out of the reusable `MetalBuffer` into a host `Vec<u8>`.
    pub fn copy_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, MetalError> {
        let (lock, _) = &*self.shared;
        let st = lock.lock();
        let slot = &st.slots[self.slot_idx];
        let &idx = slot
            .tensor_map
            .get(name)
            .ok_or_else(|| MetalError::Streaming(format!("tensor '{name}' not in block")))?;
        let view = &slot.tensors[idx];
        let all = slot.buffer.as_bytes()?;
        Ok(all[view.byte_offset..view.byte_offset + view.byte_len].to_vec())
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
