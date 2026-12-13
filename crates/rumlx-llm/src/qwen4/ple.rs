//! Per-Layer N-gram Embedding (PLE) for Qwen4-35B-A3B (`layers.1.ple.*`).
//!
//! Features:
//! - SplitMix64 deterministic multipliers & prime per-head vocabularies (16 heads × 128 dim = 2048)
//! - EOS-boundary-aware right shifts (`ngram_size = 3`, `context_len = 2`)
//! - Dual storage backends:
//!   - [`InRamShardedEmbedding`] (dense or affine-quantized shards resident in RAM)
//!   - [`SsdShardedEmbedding`] (zero-load `memmap2` + `MADV_RANDOM`/`MADV_WILLNEED` on-demand
//!     row gather directly from `.safetensors` files, dequantizing only gathered rows)
//! - Grouped zero-centered F32 RMSNorms (`norm_key`, `norm_query`, `norm_conv`)
//! - Signed-sqrt sigmoid gating + dilated causal depthwise `conv1d` (`kernel = 4, dilation = 3`,
//!   state length `9`) + SiLU
//! - Exact speculative rollback via [`PleSpeculativeSnapshot`] / [`PleCache::rollback`].

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;
use rumlx_mlx::{
    Dtype, Linear, MaybeQuantizedLinear, MlxArray, MlxError, QuantMode, RmsNorm, RmsNormConfig,
    SafetensorsLoader, normalize_conv1d_weight, ops,
};
use safetensors::SafeTensors;

use crate::config::{Qwen4TextConfig, ResolvedPleMode};

// ============================================================================
// Deterministic SplitMix64 Multipliers & Prime Table Layout
// ============================================================================

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

#[inline]
pub fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

pub fn build_layer_multipliers(
    unigram_vocab_size: usize,
    ngram_size: usize,
    ple_layer_index: usize,
    seed: u64,
) -> Vec<i64> {
    let max_long: u64 = i64::MAX as u64;
    let multiplier_max = max_long / (unigram_vocab_size.max(1) as u64);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));

    (0..ngram_size)
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((index + 1) as u64));
            let m = 2u64
                .wrapping_mul(splitmix64(value) % half_bound)
                .wrapping_add(1);
            m as i64
        })
        .collect()
}

pub fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let limit = (value as f64).sqrt() as u64;
    let mut divisor = 3u64;
    while divisor <= limit {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

pub fn find_nth_prime_after(start: u64, count: usize) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

pub fn even_shard_sizes(num_embeddings: usize, num_shards: usize) -> Result<Vec<usize>, MlxError> {
    if num_shards == 0 || num_shards > num_embeddings {
        return Err(MlxError::InvalidArg(format!(
            "PLE num_shards ({num_shards}) must be in [1, num_embeddings ({num_embeddings})]"
        )));
    }
    let base = num_embeddings / num_shards;
    let remainder = num_embeddings % num_shards;
    Ok((0..num_shards)
        .map(|i| base + usize::from(i < remainder))
        .collect())
}

pub fn shift_right_ignore_eos(
    token_history: &[i64],
    batch: usize,
    seq_len: usize,
    shift: usize,
    eos_token_id: i64,
) -> Vec<i64> {
    if shift == 0 {
        return token_history.to_vec();
    }
    let mut out = vec![eos_token_id; batch * seq_len];
    for b in 0..batch {
        let row = &token_history[b * seq_len..(b + 1) * seq_len];
        let out_row = &mut out[b * seq_len..(b + 1) * seq_len];
        let mut prev_eos: i64 = -1;
        for t in 0..seq_len {
            let segment_start = (prev_eos + 1) as usize;
            let pos_in_seg = t - segment_start;
            if pos_in_seg >= shift && t >= shift {
                out_row[t] = row[t - shift];
            } else {
                out_row[t] = eos_token_id;
            }
            if row[t] == eos_token_id {
                prev_eos = t as i64;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn compute_ngram_indices(
    token_history: &[i64],
    batch: usize,
    hist_len: usize,
    output_len: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    eos_token_id: i64,
    layer_multipliers: &[i64],
    head_vocab_sizes: &[i64],
    head_offsets: &[i64],
) -> Vec<i64> {
    let ngram_heads = (ngram_size - 1) * heads_per_ngram;
    let shifted: Vec<Vec<i64>> = (0..ngram_size)
        .map(|s| shift_right_ignore_eos(token_history, batch, hist_len, s, eos_token_id))
        .collect();

    let start_t = hist_len - output_len;
    let mut out = vec![0i64; batch * output_len * ngram_heads];

    for b in 0..batch {
        for out_t in 0..output_len {
            let t = start_t + out_t;
            let cell = b * hist_len + t;
            let dst_base = (b * output_len + out_t) * ngram_heads;

            for ngram in 2..=ngram_size {
                let start_h = (ngram - 2) * heads_per_ngram;
                let end_h = start_h + heads_per_ngram;
                let mut mixed = shifted[0][cell].wrapping_mul(layer_multipliers[0]);
                for pos in 1..ngram {
                    mixed ^= shifted[pos][cell].wrapping_mul(layer_multipliers[pos]);
                }
                for h in start_h..end_h {
                    let row = mixed.rem_euclid(head_vocab_sizes[h]) + head_offsets[h];
                    out[dst_base + h] = row;
                }
            }
        }
    }
    out
}

// ============================================================================
// PleConfig, PleCache & PleSpeculativeSnapshot
// ============================================================================

#[derive(Debug, Clone)]
pub struct PleConfig {
    pub layer_idx: usize,
    pub ple_layer_index: usize,
    pub hidden_size: usize,
    pub hc_count: usize,
    pub ple_embed_dim: usize,
    pub conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub make_ngram_vocab_size_divisible_by: usize,
    pub split_ngram_parts: usize,
    pub unigram_vocab_size: usize,
    pub eos_token_id: i64,
    pub seed: u64,
    pub rms_norm_eps: f32,
}

impl PleConfig {
    pub fn from_text_config(cfg: &Qwen4TextConfig, layer_idx: usize) -> Result<Self, MlxError> {
        let ple_layer_index = cfg.ple_layer_index_for(layer_idx).ok_or_else(|| {
            MlxError::InvalidArg(format!(
                "layer {layer_idx} (1-indexed {}) not in ple_layer_ids {:?}",
                layer_idx + 1,
                cfg.ple_layer_ids
            ))
        })?;
        let ple = Self {
            layer_idx,
            ple_layer_index,
            hidden_size: cfg.hidden_size as usize,
            hc_count: cfg.hc_count as usize,
            ple_embed_dim: cfg.effective_ple_embed_dim(),
            conv_kernel_size: cfg.ple_conv_kernel_size as usize,
            ngram_size: cfg.ngram_size as usize,
            heads_per_ngram: cfg.heads_per_ngram as usize,
            ngram_vocab_size_base: cfg.ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by: cfg.make_ngram_vocab_size_divisible_by,
            split_ngram_parts: cfg.split_ngram_parts,
            unigram_vocab_size: cfg.vocab_size as usize,
            eos_token_id: cfg.primary_eos_token_id(),
            seed: cfg.seed,
            rms_norm_eps: cfg.rms_norm_eps,
        };
        ple.validate()?;
        Ok(ple)
    }

    pub fn validate(&self) -> Result<(), MlxError> {
        if self.ngram_size < 2 || self.heads_per_ngram == 0 || self.conv_kernel_size == 0 {
            return Err(MlxError::InvalidArg("invalid PLE hyperparameters".into()));
        }
        let heads = self.ngram_heads();
        if self.ple_embed_dim == 0 || !self.ple_embed_dim.is_multiple_of(heads) {
            return Err(MlxError::InvalidArg(format!(
                "ple_embed_dim ({}) must be divisible by ngram_heads ({heads})",
                self.ple_embed_dim
            )));
        }
        Ok(())
    }

    #[inline]
    pub const fn context_len(&self) -> usize {
        self.ngram_size - 1
    }

    #[inline]
    pub const fn ngram_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    #[inline]
    pub const fn head_dim(&self) -> usize {
        self.ple_embed_dim / self.ngram_heads()
    }

    #[inline]
    pub const fn hc_hidden_size(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    #[inline]
    pub const fn conv_dilation(&self) -> usize {
        self.ngram_size
    }

    #[inline]
    pub const fn short_conv_state_len(&self) -> usize {
        (self.conv_kernel_size - 1) * self.conv_dilation()
    }

    #[allow(clippy::type_complexity)]
    pub fn table_layout(&self) -> Result<(Vec<i64>, Vec<i64>, usize, usize, Vec<usize>), MlxError> {
        let heads = self.ngram_heads();
        let mut head_vocab_sizes = Vec::with_capacity(heads);
        let mut head_offsets = Vec::with_capacity(heads);
        let mut total_vocab_size = 0usize;
        for head_idx in 0..heads {
            let global_head_idx = self.ple_layer_index * heads + head_idx;
            let size = find_nth_prime_after(
                self.ngram_vocab_size_base.saturating_sub(1) as u64,
                global_head_idx + 1,
            ) as usize;
            head_vocab_sizes.push(size as i64);
            head_offsets.push(total_vocab_size as i64);
            total_vocab_size += size;
        }
        let div = self.make_ngram_vocab_size_divisible_by.max(1);
        let padded_vocab_size = total_vocab_size.div_ceil(div) * div;
        let shard_sizes = even_shard_sizes(padded_vocab_size, self.split_ngram_parts)?;
        Ok((
            head_vocab_sizes,
            head_offsets,
            total_vocab_size,
            padded_vocab_size,
            shard_sizes,
        ))
    }
}

/// Snapshot captured during speculative verify window so [`PleCache`] can roll back
/// cleanly to any accepted draft count `accepted in 0..window` (retaining `accepted + 1`).
#[derive(Debug, Clone)]
pub struct PleSpeculativeSnapshot {
    pub history: Vec<i64>,
    pub input_ids: Vec<i64>,
    pub batch: usize,
    pub context_len: usize,
    pub window: usize,
    /// Dilated conv state immediately before verify window (`[B, state_len, hc_hidden]`).
    pub conv_state: MlxArray,
    /// Normalized gated values fed to conv1d during verify window (`[B, window, hc_hidden]`).
    pub conv_inputs: MlxArray,
}

/// Recurrent cache for Layer-1 PLE (`token_history` + `dilation = 3` len-9 `conv_state`).
#[derive(Debug, Clone, Default)]
pub struct PleCache {
    pub token_history: Option<Vec<i64>>,
    pub batch_size: usize,
    pub conv_state: Option<MlxArray>,
    pub speculative_snapshot: Option<PleSpeculativeSnapshot>,
}

impl PleCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.token_history = None;
        self.batch_size = 0;
        self.conv_state = None;
        self.speculative_snapshot = None;
    }

    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        Ok(Self {
            token_history: self.token_history.clone(),
            batch_size: self.batch_size,
            conv_state: match &self.conv_state {
                Some(c) => Some(c.deep_copy()?),
                None => None,
            },
            speculative_snapshot: None,
        })
    }

    pub fn estimated_nbytes(&self) -> u64 {
        let hist_b = self
            .token_history
            .as_ref()
            .map(|h| (h.len() * std::mem::size_of::<i64>()) as u64)
            .unwrap_or(0);
        let conv_b = self
            .conv_state
            .as_ref()
            .map(|c| c.nbytes() as u64)
            .unwrap_or(0);
        hist_b + conv_b
    }

    /// Rolls back `token_history` and dilated `conv_state` after accepting `accepted`
    /// draft tokens out of a verify window of length `W` (retaining `accepted + 1` tokens).
    pub fn rollback(&mut self, accepted: usize) -> Result<(), MlxError> {
        let snap = self.speculative_snapshot.take().ok_or_else(|| {
            MlxError::InvalidArg("PleCache::rollback called without active speculative snapshot".into())
        })?;
        if accepted >= snap.window {
            return Err(MlxError::InvalidArg(format!(
                "PleCache::rollback accepted ({accepted}) >= verify window ({})",
                snap.window
            )));
        }
        let retained = accepted + 1;

        let mut restored_history = Vec::with_capacity(snap.batch * snap.context_len);
        for b in 0..snap.batch {
            let mut full = Vec::with_capacity(snap.context_len + snap.window);
            full.extend_from_slice(&snap.history[b * snap.context_len..(b + 1) * snap.context_len]);
            full.extend_from_slice(&snap.input_ids[b * snap.window..(b + 1) * snap.window]);
            restored_history.extend_from_slice(&full[retained..retained + snap.context_len]);
        }
        self.token_history = Some(restored_history);
        self.batch_size = snap.batch;

        let state_len = snap.conv_state.dim(1) as usize;
        if state_len > 0 {
            let combined = ops::concatenate(&[&snap.conv_state, &snap.conv_inputs], 1)?;
            self.conv_state = Some(combined.slice_axis(
                1,
                retained as i32,
                (retained + state_len) as i32,
            )?);
        }
        Ok(())
    }
}

// ============================================================================
// Sharded Embedding Backends: In-RAM & SSD On-Demand (`memmap2`)
// ============================================================================

#[derive(Debug, Clone)]
pub enum InRamShard {
    Dense {
        weight: MlxArray,
    },
    AffineQuantized {
        weight: MlxArray,
        scales: MlxArray,
        biases: Option<MlxArray>,
        bits: i32,
        group_size: i32,
        mode: QuantMode,
    },
}

impl InRamShard {
    fn num_rows(&self) -> usize {
        match self {
            Self::Dense { weight } | Self::AffineQuantized { weight, .. } => weight.dim(0) as usize,
        }
    }

    fn gather(&self, local_rows: &MlxArray) -> Result<MlxArray, MlxError> {
        match self {
            Self::Dense { weight } => ops::take_axis(weight, local_rows, 0),
            Self::AffineQuantized {
                weight,
                scales,
                biases,
                bits,
                group_size,
                mode,
            } => {
                let w = ops::take_axis(weight, local_rows, 0)?;
                let s = ops::take_axis(scales, local_rows, 0)?;
                let b = match biases {
                    Some(b) => Some(ops::take_axis(b, local_rows, 0)?),
                    None => None,
                };
                ops::dequantize(
                    &w,
                    &s,
                    b.as_ref(),
                    Some(*group_size),
                    Some(*bits),
                    mode.as_str(),
                    None,
                )
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct InRamShardedEmbedding {
    pub shards: Vec<InRamShard>,
    pub shard_offsets: Vec<usize>,
    pub head_dim: usize,
    pub weight_scale: Option<MlxArray>,
}

impl InRamShardedEmbedding {
    pub fn new(
        shards: Vec<InRamShard>,
        head_dim: usize,
        weight_scale: Option<MlxArray>,
    ) -> Result<Self, MlxError> {
        if shards.is_empty() {
            return Err(MlxError::InvalidArg("InRamShardedEmbedding requires >= 1 shard".into()));
        }
        let mut shard_offsets = Vec::with_capacity(shards.len() + 1);
        shard_offsets.push(0);
        for s in &shards {
            shard_offsets.push(shard_offsets.last().unwrap() + s.num_rows());
        }
        Ok(Self {
            shards,
            shard_offsets,
            head_dim,
            weight_scale,
        })
    }

    pub fn total_rows(&self) -> usize {
        *self.shard_offsets.last().unwrap()
    }

    pub fn lookup_flat(&self, indices: &[i64]) -> Result<MlxArray, MlxError> {
        let total = self.total_rows() as i64;
        if indices.is_empty() {
            let dt = self
                .weight_scale
                .as_ref()
                .map(MlxArray::dtype)
                .unwrap_or(Dtype::Float32);
            return MlxArray::zeros(&[0, self.head_dim as i32], dt);
        }

        let mut by_shard: HashMap<usize, (Vec<usize>, Vec<i32>)> = HashMap::new();
        for (pos, &row) in indices.iter().enumerate() {
            if row < 0 || row >= total {
                return Err(MlxError::InvalidArg(format!(
                    "PLE n-gram row index {row} out of range [0, {total})"
                )));
            }
            let sid = find_shard(&self.shard_offsets, row as usize);
            let local_row = (row as usize - self.shard_offsets[sid]) as i32;
            let entry = by_shard.entry(sid).or_default();
            entry.0.push(pos);
            entry.1.push(local_row);
        }

        let mut shard_ids: Vec<usize> = by_shard.keys().copied().collect();
        shard_ids.sort_unstable();

        let mut parts = Vec::with_capacity(shard_ids.len());
        let mut inverse_pos = vec![0i32; indices.len()];
        let mut running = 0i32;

        for sid in shard_ids {
            let (positions, local_rows) = &by_shard[&sid];
            let idx_arr = MlxArray::from_slice_i32(local_rows, &[local_rows.len() as i32])?;
            let part = self.shards[sid].gather(&idx_arr)?;
            for &orig_pos in positions {
                inverse_pos[orig_pos] = running;
                running += 1;
            }
            parts.push(part);
        }

        let merged = if parts.len() == 1 {
            parts.pop().unwrap()
        } else {
            let refs: Vec<&MlxArray> = parts.iter().collect();
            ops::concatenate(&refs, 0)?
        };

        let inv_arr = MlxArray::from_slice_i32(&inverse_pos, &[inverse_pos.len() as i32])?;
        let ordered = ops::take_axis(&merged, &inv_arr, 0)?;
        apply_optional_weight_scale(ordered, self.weight_scale.as_ref())
    }
}

struct TensorSliceMeta {
    dtype: Dtype,
    shape: Vec<usize>,
    byte_start: usize,
    byte_end: usize,
}

struct MappedSafetensorFile {
    _path: PathBuf,
    mmap: Mmap,
    tensors: HashMap<String, TensorSliceMeta>,
}

impl MappedSafetensorFile {
    fn open(path: &Path) -> Result<Self, MlxError> {
        let file = File::open(path)?;
        // SAFETY: Immutable read-only safetensors shard.
        let mmap = unsafe { Mmap::map(&file)? };
        #[cfg(unix)]
        unsafe {
            let _ = libc::madvise(
                mmap.as_ptr() as *mut libc::c_void,
                mmap.len(),
                libc::MADV_RANDOM,
            );
        }
        let (header_len, meta) = SafeTensors::read_metadata(&mmap).map_err(|e| {
            MlxError::Safetensors(format!("failed to read header {}: {e}", path.display()))
        })?;
        let data_base = 8 + header_len;
        let mut tensors = HashMap::new();
        for (name, info) in meta.tensors() {
            let dtype = Dtype::from_safetensors(info.dtype)?;
            tensors.insert(
                name.clone(),
                TensorSliceMeta {
                    dtype,
                    shape: info.shape.clone(),
                    byte_start: data_base + info.data_offsets.0,
                    byte_end: data_base + info.data_offsets.1,
                },
            );
        }
        Ok(Self {
            _path: path.to_path_buf(),
            mmap,
            tensors,
        })
    }

    fn advise_rows(&self, key: &str, local_rows: &[usize]) {
        let Some(meta) = self.tensors.get(key) else {
            return;
        };
        if meta.shape.len() != 2 || meta.shape[0] == 0 {
            return;
        }
        let row_bytes = (meta.byte_end - meta.byte_start) / meta.shape[0];
        if row_bytes == 0 {
            return;
        }
        #[cfg(unix)]
        {
            let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
            for &r in local_rows {
                let off = meta.byte_start + r * row_bytes;
                let page_off = (off / page_size) * page_size;
                let end = (off + row_bytes).min(self.mmap.len());
                if page_off < end {
                    unsafe {
                        let _ = libc::madvise(
                            self.mmap.as_ptr().add(page_off) as *mut libc::c_void,
                            end - page_off,
                            libc::MADV_WILLNEED,
                        );
                    }
                }
            }
        }
    }

    fn gather_rows(&self, key: &str, local_rows: &[usize]) -> Result<MlxArray, MlxError> {
        let meta = self
            .tensors
            .get(key)
            .ok_or_else(|| MlxError::Safetensors(format!("SSD PLE key not found: {key}")))?;
        if meta.shape.len() != 2 {
            return Err(MlxError::ShapeMismatch(format!(
                "SSD PLE tensor {key} expected rank 2, got {:?}",
                meta.shape
            )));
        }
        let rows_total = meta.shape[0];
        let cols = meta.shape[1];
        let row_bytes = cols * meta.dtype.item_size();
        let mut buf = vec![0u8; local_rows.len() * row_bytes];
        for (i, &r) in local_rows.iter().enumerate() {
            if r >= rows_total {
                return Err(MlxError::InvalidArg(format!(
                    "SSD PLE row {r} out of bounds for {key} ({rows_total})"
                )));
            }
            let src_start = meta.byte_start + r * row_bytes;
            let src_end = src_start + row_bytes;
            buf[i * row_bytes..(i + 1) * row_bytes].copy_from_slice(&self.mmap[src_start..src_end]);
        }
        MlxArray::from_raw_bytes(&buf, &[local_rows.len() as i32, cols as i32], meta.dtype)
    }
}

#[derive(Debug, Clone)]
struct SsdShardSpec {
    weight_key: String,
    weight_file: PathBuf,
    quant: Option<SsdQuantSpec>,
}

#[derive(Debug, Clone)]
struct SsdQuantSpec {
    scales_key: String,
    scales_file: PathBuf,
    biases_key: Option<String>,
    biases_file: Option<PathBuf>,
    bits: i32,
    group_size: i32,
    mode: QuantMode,
}

/// Zero-load SSD-backed sharded n-gram embedding table (keeps 16.7 GiB PLE shards on SSD).
pub struct SsdShardedEmbedding {
    shard_specs: Vec<SsdShardSpec>,
    shard_offsets: Vec<usize>,
    mmaps: HashMap<PathBuf, Arc<MappedSafetensorFile>>,
    head_dim: usize,
    weight_scale: Option<MlxArray>,
}

impl std::fmt::Debug for SsdShardedEmbedding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SsdShardedEmbedding")
            .field("num_shards", &self.shard_specs.len())
            .field("total_rows", &self.total_rows())
            .field("head_dim", &self.head_dim)
            .finish()
    }
}

impl SsdShardedEmbedding {
    pub fn open(
        loader: &SafetensorsLoader,
        ple_prefix: &str,
        shard_sizes: &[usize],
        head_dim: usize,
    ) -> Result<Self, MlxError> {
        let ngram_prefix = format!("{ple_prefix}.ple_embedding.ngram_embedding");
        let shard_files = loader.shard_files();
        let mut mmaps: HashMap<PathBuf, Arc<MappedSafetensorFile>> = HashMap::new();

        let mut get_mmap = |p: &Path| -> Result<Arc<MappedSafetensorFile>, MlxError> {
            let pb = p.to_path_buf();
            if let Some(m) = mmaps.get(&pb) {
                return Ok(Arc::clone(m));
            }
            let opened = Arc::new(MappedSafetensorFile::open(p)?);
            mmaps.insert(pb, Arc::clone(&opened));
            Ok(opened)
        };

        let mut shard_specs = Vec::with_capacity(shard_sizes.len());
        let mut shard_offsets = Vec::with_capacity(shard_sizes.len() + 1);
        shard_offsets.push(0);

        for (shard_idx, &expected_rows) in shard_sizes.iter().enumerate() {
            let base = resolve_shard_base_in_loader(loader, &ngram_prefix, shard_idx).ok_or_else(
                || {
                    MlxError::Safetensors(format!(
                        "PLE shard {shard_idx} not found under {ngram_prefix}"
                    ))
                },
            )?;
            let w_key = format!("{base}.weight");
            let w_meta = loader
                .tensor_meta(&w_key)
                .ok_or_else(|| MlxError::Safetensors(format!("missing {w_key}")))?;
            if w_meta.shape.len() != 2 || w_meta.shape[0] as usize != expected_rows {
                return Err(MlxError::ShapeMismatch(format!(
                    "PLE shard {w_key} shape {:?} != [{expected_rows}, _]",
                    w_meta.shape
                )));
            }
            let weight_file = shard_files[w_meta.shard_idx].to_path_buf();
            let _ = get_mmap(&weight_file)?;

            let quant = match loader.inspect_linear(&base)? {
                rumlx_mlx::LinearWeightKind::Quantized {
                    bits,
                    group_size,
                    mode,
                    has_biases,
                    ..
                } => {
                    let scales_key = format!("{base}.scales");
                    let s_meta = loader.tensor_meta(&scales_key).unwrap();
                    let scales_file = shard_files[s_meta.shard_idx].to_path_buf();
                    let _ = get_mmap(&scales_file)?;

                    let (biases_key, biases_file) = if has_biases {
                        let bk = format!("{base}.biases");
                        let b_meta = loader.tensor_meta(&bk).unwrap();
                        let bf = shard_files[b_meta.shard_idx].to_path_buf();
                        let _ = get_mmap(&bf)?;
                        (Some(bk), Some(bf))
                    } else {
                        (None, None)
                    };
                    Some(SsdQuantSpec {
                        scales_key,
                        scales_file,
                        biases_key,
                        biases_file,
                        bits,
                        group_size,
                        mode,
                    })
                }
                rumlx_mlx::LinearWeightKind::Dense { .. } => None,
            };

            shard_specs.push(SsdShardSpec {
                weight_key: w_key,
                weight_file,
                quant,
            });
            shard_offsets.push(shard_offsets.last().unwrap() + expected_rows);
        }

        let weight_scale = loader.load_tensor_opt(&format!("{ngram_prefix}.weight_scale"))?;

        Ok(Self {
            shard_specs,
            shard_offsets,
            mmaps,
            head_dim,
            weight_scale,
        })
    }

    pub fn total_rows(&self) -> usize {
        *self.shard_offsets.last().unwrap()
    }

    pub fn lookup_flat(&self, indices: &[i64]) -> Result<MlxArray, MlxError> {
        let total = self.total_rows() as i64;
        if indices.is_empty() {
            let dt = self
                .weight_scale
                .as_ref()
                .map(MlxArray::dtype)
                .unwrap_or(Dtype::Float32);
            return MlxArray::zeros(&[0, self.head_dim as i32], dt);
        }

        let mut by_shard: HashMap<usize, (Vec<usize>, Vec<usize>)> = HashMap::new();
        for (pos, &row) in indices.iter().enumerate() {
            if row < 0 || row >= total {
                return Err(MlxError::InvalidArg(format!(
                    "SSD PLE row index {row} out of range [0, {total})"
                )));
            }
            let sid = find_shard(&self.shard_offsets, row as usize);
            let local_row = row as usize - self.shard_offsets[sid];
            let entry = by_shard.entry(sid).or_default();
            entry.0.push(pos);
            entry.1.push(local_row);
        }

        let mut touched: Vec<usize> = by_shard.keys().copied().collect();
        touched.sort_unstable();

        // Phase 1: Prefetch touched pages with MADV_WILLNEED
        for &sid in &touched {
            let (_, local_rows) = &by_shard[&sid];
            let spec = &self.shard_specs[sid];
            self.mmaps[&spec.weight_file].advise_rows(&spec.weight_key, local_rows);
            if let Some(q) = &spec.quant {
                self.mmaps[&q.scales_file].advise_rows(&q.scales_key, local_rows);
                if let (Some(bf), Some(bk)) = (&q.biases_file, &q.biases_key) {
                    self.mmaps[bf].advise_rows(bk, local_rows);
                }
            }
        }

        // Phase 2: Copy only needed rows and dequantize on GPU
        let mut parts = Vec::with_capacity(touched.len());
        let mut inverse_pos = vec![0i32; indices.len()];
        let mut running = 0i32;

        for &sid in &touched {
            let (positions, local_rows) = &by_shard[&sid];
            let spec = &self.shard_specs[sid];
            let w_arr = self.mmaps[&spec.weight_file].gather_rows(&spec.weight_key, local_rows)?;
            let part = if let Some(q) = &spec.quant {
                let s_arr = self.mmaps[&q.scales_file].gather_rows(&q.scales_key, local_rows)?;
                let b_arr = match (&q.biases_file, &q.biases_key) {
                    (Some(bf), Some(bk)) => Some(self.mmaps[bf].gather_rows(bk, local_rows)?),
                    _ => None,
                };
                ops::dequantize(
                    &w_arr,
                    &s_arr,
                    b_arr.as_ref(),
                    Some(q.group_size),
                    Some(q.bits),
                    q.mode.as_str(),
                    None,
                )?
            } else {
                w_arr
            };

            for &orig_pos in positions {
                inverse_pos[orig_pos] = running;
                running += 1;
            }
            parts.push(part);
        }

        let merged = if parts.len() == 1 {
            parts.pop().unwrap()
        } else {
            let refs: Vec<&MlxArray> = parts.iter().collect();
            ops::concatenate(&refs, 0)?
        };
        let inv_arr = MlxArray::from_slice_i32(&inverse_pos, &[inverse_pos.len() as i32])?;
        let ordered = ops::take_axis(&merged, &inv_arr, 0)?;
        apply_optional_weight_scale(ordered, self.weight_scale.as_ref())
    }
}

#[derive(Debug)]
pub enum NgramEmbeddingBackend {
    InRam(InRamShardedEmbedding),
    Ssd(SsdShardedEmbedding),
}

impl NgramEmbeddingBackend {
    pub fn lookup_flat(&self, indices: &[i64]) -> Result<MlxArray, MlxError> {
        match self {
            Self::InRam(ram) => ram.lookup_flat(indices),
            Self::Ssd(ssd) => ssd.lookup_flat(indices),
        }
    }
}

fn find_shard(offsets: &[usize], row: usize) -> usize {
    match offsets.binary_search(&row) {
        Ok(idx) => {
            let mut i = idx;
            while i + 1 < offsets.len() && offsets[i] == offsets[i + 1] {
                i += 1;
            }
            i
        }
        Err(next) => next - 1,
    }
}

fn apply_optional_weight_scale(
    values: MlxArray,
    weight_scale: Option<&MlxArray>,
) -> Result<MlxArray, MlxError> {
    if let Some(scale) = weight_scale {
        let casted = if values.dtype() == scale.dtype() {
            values
        } else {
            values.astype(scale.dtype())?
        };
        casted.mul(scale)
    } else {
        Ok(values)
    }
}

fn resolve_shard_base_in_loader(
    loader: &SafetensorsLoader,
    ngram_prefix: &str,
    shard_idx: usize,
) -> Option<String> {
    for base in [
        format!("{ngram_prefix}.shards.{shard_idx}"),
        format!("{ngram_prefix}.shard_{shard_idx}"),
        format!("{ngram_prefix}.{shard_idx}"),
    ] {
        if loader.contains(&format!("{base}.weight")) {
            return Some(base);
        }
    }
    None
}

/// Reads an `Int64` MLX tensor back to host `Vec<i64>` with full 64-bit precision
/// by reinterpreting its raw little-endian bytes as `UInt32` pairs.
fn mlx_i64_to_vec(arr: &MlxArray) -> Result<Vec<i64>, MlxError> {
    let i64_contig = arr.astype(Dtype::Int64)?.contiguous()?;
    let n = i64_contig.size();
    if n == 0 {
        return Ok(Vec::new());
    }
    let flat = i64_contig.reshape(&[n as i32])?;
    let u32_view = ops::view(&flat, Dtype::UInt32)?;
    let words = u32_view.to_vec_u32()?;
    let mut out = Vec::with_capacity(n);
    let (chunks, _) = words.as_chunks::<2>();
    for chunk in chunks {
        let bits = (chunk[0] as u64) | ((chunk[1] as u64) << 32);
        out.push(bits as i64);
    }
    Ok(out)
}

// ============================================================================
// Qwen4PleLayer
// ============================================================================

#[derive(Debug)]
pub struct Qwen4PleLayer {
    pub config: PleConfig,
    pub layer_multipliers: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
    pub backend: NgramEmbeddingBackend,
    pub key_proj: MaybeQuantizedLinear,
    pub value_proj: MaybeQuantizedLinear,
    pub norm_key: RmsNorm,
    pub norm_query: RmsNorm,
    pub norm_conv: RmsNorm,
    /// Normalized depthwise conv1d weight `[hc_hidden_size, kernel_size]`.
    pub conv1d_weight: MlxArray,
}

impl Qwen4PleLayer {
    /// Creates a tiny dense synthetic PLE layer (ideal for fast unit tests).
    pub fn new_synthetic(config: PleConfig) -> Result<Self, MlxError> {
        config.validate()?;
        let (head_vocab_sizes, head_offsets, _, _, shard_sizes) = config.table_layout()?;
        let layer_multipliers = build_layer_multipliers(
            config.unigram_vocab_size,
            config.ngram_size,
            config.ple_layer_index,
            config.seed,
        );
        let head_dim = config.head_dim() as i32;
        let mut shards = Vec::with_capacity(shard_sizes.len());
        for &rows in &shard_sizes {
            let w = ops::random_normal(
                &[rows as i32, head_dim],
                Dtype::Float32,
                0.0,
                0.05,
                None,
            )?;
            shards.push(InRamShard::Dense { weight: w });
        }
        let ram = InRamShardedEmbedding::new(shards, config.head_dim(), None)?;

        let hc_dim = config.hc_hidden_size() as i32;
        let ple_dim = config.ple_embed_dim as i32;
        let hidden = config.hidden_size as i32;
        let k = config.conv_kernel_size as i32;

        let norm_cfg = RmsNormConfig {
            eps: config.rms_norm_eps,
            zero_centered_unshifted: true,
            group_size: Some(config.hidden_size),
            compute_f32: true,
        };
        let norm_key = RmsNorm::new(hc_dim as usize, norm_cfg)?;
        let norm_query = RmsNorm::new(hc_dim as usize, norm_cfg)?;
        let norm_conv = RmsNorm::new(hc_dim as usize, norm_cfg)?;

        let key_proj = MaybeQuantizedLinear::Dense(Linear::new(ple_dim, hc_dim, false)?);
        let value_proj = MaybeQuantizedLinear::Dense(Linear::new(ple_dim, hidden, false)?);
        let conv1d_weight = ops::random_normal(&[hc_dim, k], Dtype::Float32, 0.0, 0.1, None)?;

        Ok(Self {
            config,
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            backend: NgramEmbeddingBackend::InRam(ram),
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d_weight,
        })
    }

    /// Loads `layers.{layer_idx}.ple.*` from `loader` in either `InRam` or `Ssd` mode.
    pub fn load(
        loader: &SafetensorsLoader,
        ple_prefix: &str,
        config: PleConfig,
        mode: ResolvedPleMode,
        zero_centered_unshifted: bool,
    ) -> Result<Self, MlxError> {
        config.validate()?;
        let (default_sizes, default_offsets, _, _, shard_sizes) = config.table_layout()?;
        let default_mults = build_layer_multipliers(
            config.unigram_vocab_size,
            config.ngram_size,
            config.ple_layer_index,
            config.seed,
        );

        let load_i64_or = |key: &str, fallback: Vec<i64>| -> Result<Vec<i64>, MlxError> {
            match loader.load_tensor_opt(key)? {
                Some(arr) => mlx_i64_to_vec(&arr),
                None => Ok(fallback),
            }
        };

        let layer_multipliers = load_i64_or(
            &format!("{ple_prefix}.ple_embedding.layer_multipliers"),
            default_mults,
        )?;
        let head_vocab_sizes = load_i64_or(
            &format!("{ple_prefix}.ple_embedding.ngram_heads_vocab_sizes"),
            default_sizes,
        )?;
        let head_offsets = load_i64_or(
            &format!("{ple_prefix}.ple_embedding.ngram_heads_offsets"),
            default_offsets,
        )?;

        let ngram_prefix = format!("{ple_prefix}.ple_embedding.ngram_embedding");
        let backend = match mode {
            ResolvedPleMode::InRam => {
                let mut shards = Vec::with_capacity(shard_sizes.len());
                for (shard_idx, &expected_rows) in shard_sizes.iter().enumerate() {
                    let base = resolve_shard_base_in_loader(loader, &ngram_prefix, shard_idx)
                        .ok_or_else(|| {
                            MlxError::Safetensors(format!(
                                "InRam PLE shard {shard_idx} not found under {ngram_prefix}"
                            ))
                        })?;
                    match loader.inspect_linear(&base)? {
                        rumlx_mlx::LinearWeightKind::Quantized {
                            bits,
                            group_size,
                            mode: qmode,
                            has_biases,
                            ..
                        } => {
                            let weight = loader.load_tensor(&format!("{base}.weight"))?;
                            if weight.dim(0) as usize != expected_rows {
                                return Err(MlxError::ShapeMismatch(format!(
                                    "PLE shard {base} rows {} != {expected_rows}",
                                    weight.dim(0)
                                )));
                            }
                            let scales = loader.load_tensor(&format!("{base}.scales"))?;
                            let biases = if has_biases {
                                Some(loader.load_tensor(&format!("{base}.biases"))?)
                            } else {
                                None
                            };
                            shards.push(InRamShard::AffineQuantized {
                                weight,
                                scales,
                                biases,
                                bits,
                                group_size,
                                mode: qmode,
                            });
                        }
                        rumlx_mlx::LinearWeightKind::Dense { .. } => {
                            let weight = loader.load_tensor(&format!("{base}.weight"))?;
                            shards.push(InRamShard::Dense { weight });
                        }
                    }
                }
                let weight_scale =
                    loader.load_tensor_opt(&format!("{ngram_prefix}.weight_scale"))?;
                NgramEmbeddingBackend::InRam(InRamShardedEmbedding::new(
                    shards,
                    config.head_dim(),
                    weight_scale,
                )?)
            }
            ResolvedPleMode::Ssd => NgramEmbeddingBackend::Ssd(SsdShardedEmbedding::open(
                loader,
                ple_prefix,
                &shard_sizes,
                config.head_dim(),
            )?),
            ResolvedPleMode::Off => {
                return Err(MlxError::InvalidArg(
                    "Qwen4PleLayer::load called with ResolvedPleMode::Off".into(),
                ));
            }
        };

        let key_proj = loader.load_linear(&format!("{ple_prefix}.key_proj"))?;
        let value_proj = loader.load_linear(&format!("{ple_prefix}.value_proj"))?;

        let norm_cfg = RmsNormConfig {
            eps: config.rms_norm_eps,
            zero_centered_unshifted,
            group_size: Some(config.hidden_size),
            compute_f32: true,
        };
        let norm_key = RmsNorm::from_weight(
            loader.load_tensor(&format!("{ple_prefix}.norm_key.weight"))?,
            norm_cfg,
        )?;
        let norm_query = RmsNorm::from_weight(
            loader.load_tensor(&format!("{ple_prefix}.norm_query.weight"))?,
            norm_cfg,
        )?;
        let norm_conv = RmsNorm::from_weight(
            loader.load_tensor(&format!("{ple_prefix}.norm_conv.weight"))?,
            norm_cfg,
        )?;
        let conv1d_weight = normalize_conv1d_weight(
            loader.load_tensor(&format!("{ple_prefix}.conv1d.weight"))?,
            config.hc_hidden_size() as i32,
            config.conv_kernel_size as i32,
        )?;

        Ok(Self {
            config,
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            backend,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d_weight,
        })
    }

    fn previous_context(&self, batch: usize, cache: Option<&PleCache>) -> Vec<i64> {
        let ctx_len = self.config.context_len();
        if let Some(c) = cache
            && let Some(hist) = &c.token_history
            && c.batch_size == batch
            && hist.len() == batch * ctx_len
        {
            return hist.clone();
        }
        vec![self.config.eos_token_id; batch * ctx_len]
    }

    fn short_conv(
        &self,
        x: &MlxArray,
        cache: Option<&mut PleCache>,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let batch = x.dim(0);
        let seq_len = x.dim(1);
        let channels = x.dim(2);
        let state_len = self.config.short_conv_state_len() as i32;
        let kernel_size = self.config.conv_kernel_size;
        let dilation = self.config.conv_dilation();

        let prev_state = match cache.as_deref().and_then(|c| c.conv_state.as_ref()) {
            Some(s) => s.clone(),
            None => MlxArray::zeros(&[batch, state_len, channels], x.dtype())?,
        };

        let conv_input = if state_len > 0 {
            ops::concatenate(&[&prev_state, x], 1)?
        } else {
            x.clone()
        };

        if let Some(c) = cache
            && state_len > 0
        {
            let total_t = conv_input.dim(1);
            c.conv_state = Some(conv_input.slice_axis(1, total_t - state_len, total_t)?);
        }

        let orig_dtype = x.dtype();
        let conv_in_f32 = conv_input.astype(Dtype::Float32)?;
        let w_f32 = self.conv1d_weight.astype(Dtype::Float32)?;

        let mut acc: Option<MlxArray> = None;
        for tap in 0..kernel_size {
            let start = (tap * dilation) as i32;
            let end = start + seq_len;
            let slice = conv_in_f32.slice_axis(1, start, end)?; // [B, L, C]
            let w_tap = w_f32.slice_axis(1, tap as i32, tap as i32 + 1)?.squeeze_axis(1)?; // [C]
            let term = slice.mul(&w_tap)?;
            acc = Some(match acc {
                None => term,
                Some(prev) => prev.add(&term)?,
            });
        }
        let conv_out = ops::silu(&acc.unwrap())?.astype(orig_dtype)?;
        Ok((conv_out, prev_state))
    }

    /// Computes PLE residual delta `[B, L, hc_count * hidden_size]` to add to `hidden_states`.
    ///
    /// Pass host token IDs directly (`host_ids` flattened `[B * L]`) to avoid forcing an
    /// unnecessary GPU->CPU `eval()` inside Layer 1!
    pub fn forward_with_host_ids(
        &self,
        hidden_states: &MlxArray,
        host_ids: &[i64],
        mut cache: Option<&mut PleCache>,
        target_verify: bool,
    ) -> Result<MlxArray, MlxError> {
        let shape = hidden_states.shape();
        if shape.len() != 3 || shape[2] as usize != self.config.hc_hidden_size() {
            return Err(MlxError::ShapeMismatch(format!(
                "PLE expects hidden_states [B, L, {}], got {shape:?}",
                self.config.hc_hidden_size()
            )));
        }
        let batch = shape[0] as usize;
        let seq_len = shape[1] as usize;
        if host_ids.len() != batch * seq_len {
            return Err(MlxError::ShapeMismatch(format!(
                "PLE host_ids len ({}) != B*L ({})",
                host_ids.len(),
                batch * seq_len
            )));
        }

        let hc_count = self.config.hc_count as i32;
        let hidden_size = self.config.hidden_size as i32;
        let capture_spec = target_verify && seq_len > 1;

        if let Some(c) = cache.as_deref_mut() {
            c.speculative_snapshot = None;
        }

        // 1. N-gram hashing & sharded table lookup
        let ctx_len = self.config.context_len();
        let prev_ctx = self.previous_context(batch, cache.as_deref());
        let hist_len = ctx_len + seq_len;
        let mut token_history = Vec::with_capacity(batch * hist_len);
        for b in 0..batch {
            token_history.extend_from_slice(&prev_ctx[b * ctx_len..(b + 1) * ctx_len]);
            token_history.extend_from_slice(&host_ids[b * seq_len..(b + 1) * seq_len]);
        }

        if let Some(c) = cache.as_deref_mut() {
            let mut next_ctx = Vec::with_capacity(batch * ctx_len);
            for b in 0..batch {
                let row = &token_history[b * hist_len..(b + 1) * hist_len];
                next_ctx.extend_from_slice(&row[hist_len - ctx_len..]);
            }
            c.token_history = Some(next_ctx);
            c.batch_size = batch;
        }

        let ngram_indices = compute_ngram_indices(
            &token_history,
            batch,
            hist_len,
            seq_len,
            self.config.ngram_size,
            self.config.heads_per_ngram,
            self.config.eos_token_id,
            &self.layer_multipliers,
            &self.head_vocab_sizes,
            &self.head_offsets,
        );

        let flat_embeds = self.backend.lookup_flat(&ngram_indices)?;
        let embeddings = flat_embeds
            .reshape(&[batch as i32, seq_len as i32, self.config.ple_embed_dim as i32])?
            .astype(hidden_states.dtype())?;

        // 2. Key / value / query projections + grouped F32 RMSNorms
        let keys_flat = self.key_proj.forward(&embeddings)?;
        let keys = self
            .norm_key
            .forward(&keys_flat)?
            .reshape(&[batch as i32, seq_len as i32, hc_count, hidden_size])?;
        let values = self.value_proj.forward(&embeddings)?; // [B, L, H]
        let queries = self
            .norm_query
            .forward(hidden_states)?
            .reshape(&[batch as i32, seq_len as i32, hc_count, hidden_size])?;

        // 3. Per-stream signed-sqrt sigmoid gate
        let inv_sqrt_h = MlxArray::from_f32((self.config.hidden_size as f32).sqrt().recip());
        let gate_raw = keys
            .astype(Dtype::Float32)?
            .mul(&queries.astype(Dtype::Float32)?)?
            .sum_axis(-1, true)?
            .mul(&inv_sqrt_h)?;
        let gate_mag = ops::sqrt(&ops::maximum(&gate_raw.abs()?, &MlxArray::from_f32(1e-6))?)?;
        let gate = ops::sign(&gate_raw)?.mul(&gate_mag)?;
        let gate_sig = ops::sigmoid(&gate)?.astype(hidden_states.dtype())?;
        let values_exp = values.expand_dims(2)?; // [B, L, 1, H]
        let gated_values = gate_sig.mul(&values_exp)?.reshape(&shape)?;

        // 4. Normalize gated values + dilated causal conv1d (dilation = 3, K = 4) + SiLU
        let normed = self.norm_conv.forward(&gated_values)?;
        let (conv_out, prev_conv_state) = self.short_conv(&normed, cache.as_deref_mut())?;

        if capture_spec
            && let Some(c) = cache
        {
            c.speculative_snapshot = Some(PleSpeculativeSnapshot {
                history: prev_ctx,
                input_ids: host_ids.to_vec(),
                batch,
                context_len: ctx_len,
                window: seq_len,
                conv_state: prev_conv_state,
                conv_inputs: normed,
            });
        }

        gated_values.add(&conv_out)
    }
}
