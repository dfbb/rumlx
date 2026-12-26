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

use std::cell::Cell;
use std::collections::HashMap;
use std::fs::File;
use std::hash::{Hash, Hasher};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::JoinHandle;

use memmap2::Mmap;
use parking_lot::Mutex;
use rumlx_mlx::kernels::VerifyTree;
use rumlx_mlx::{
    CompiledFn, Dtype, GgufArchive, GgufQuantFormat, GgufSsdTableHandle, GgufTensorClass, Linear,
    MaybeQuantizedLinear, MlxArray, MlxError, QuantMode, RmsNorm, RmsNormConfig,
    SafetensorsLoader, kernels, metal_is_available, normalize_conv1d_weight, ops,
};
use safetensors::SafeTensors;

use crate::config::{Qwen4TextConfig, ResolvedPleMode};

thread_local! {
    static PLE_GPU_HASH_GATHER_DISPATCH_COUNT: Cell<u64> = const { Cell::new(0) };
}

/// Resets the thread-local dispatch counter for [`gpu_hash_and_gather_16head`].
pub fn reset_ple_gpu_hash_gather_dispatch_count() {
    PLE_GPU_HASH_GATHER_DISPATCH_COUNT.with(|c| c.set(0));
}

/// Returns how many times the compiled Metal 3.2 `ple_gpu_hash_gather_16head`
/// primitive was dispatched on the current thread since the last reset.
pub fn ple_gpu_hash_gather_dispatch_count() -> u64 {
    PLE_GPU_HASH_GATHER_DISPATCH_COUNT.with(Cell::get)
}

/// Output of [`gpu_hash_and_gather_16head`].
#[derive(Debug, Clone)]
pub struct PleGpuGatherOutput {
    /// Concatenated per-head embeddings `[B, L, ngram_heads * head_dim]`
    /// (e.g. `16 * 128 = 2048` for Qwen4-35B, `16 * 160 = 2560` for Flash-Next).
    pub embeddings: MlxArray,
    /// Exact 64-bit hashed table row indices `[B, L, ngram_heads]` (`Int64`),
    /// 100% bit-identical to CPU [`compute_ngram_indices`].
    pub row_indices: MlxArray,
    /// Updated trailing token context `[B, ngram_size - 1]` (`Int64`) kept resident on GPU.
    pub next_history: MlxArray,
}

/// Hard LRU memory ceiling for [`SsdPleRowCache`] (**237 MiB**, matching §5.1.3).
///
/// For Flash-Next's 90 B/row `IQ4_NL` `per_layer_token_embd.weight` table (26.822 GiB on disk),
/// 237 MiB caches ~2.76 million compressed rows without breaching the 58 GiB RSS gate.
pub const PLE_ROW_CACHE_MAX_BYTES: usize = 237 * 1024 * 1024;

/// Maximum byte gap between sorted SSD PLE row offsets merged into a single `pread` call (64 KiB).
const PLE_PREAD_MAX_GAP: usize = 64 * 1024;
/// Maximum byte span of a single coalesced `pread` call (4 MiB).
const PLE_PREAD_MAX_SPAN: usize = 4 * 1024 * 1024;
/// Maximum number of concurrent NVMe `pread` worker threads during SSD PLE gather.
const PLE_PREAD_MAX_THREADS: usize = 8;

fn compiled_ple_signed_sqrt_gate_fn() -> Result<&'static CompiledFn, MlxError> {
    static FN: std::sync::OnceLock<Result<CompiledFn, String>> = std::sync::OnceLock::new();
    let res = FN.get_or_init(|| {
        CompiledFn::compile_shapeless(|inputs| {
            // inputs[0]: keys [B, L, HC, H], inputs[1]: queries [B, L, HC, H],
            // inputs[2]: values [B, L, 1, H], inputs[3]: inv_sqrt_h scalar (F32)
            let orig_dtype = inputs[2].dtype();
            let k_f32 = inputs[0].astype(Dtype::Float32)?;
            let q_f32 = inputs[1].astype(Dtype::Float32)?;
            let gate_raw = k_f32.mul(&q_f32)?.sum_axis(-1, true)?.mul(&inputs[3])?;
            let gate_mag = ops::sqrt(&ops::maximum(
                &gate_raw.abs()?,
                &MlxArray::from_f32(1e-6),
            )?)?;
            let gate = ops::sign(&gate_raw)?.mul(&gate_mag)?;
            let gate_sig = ops::sigmoid(&gate)?.astype(orig_dtype)?;
            Ok(vec![gate_sig.mul(&inputs[2])?])
        })
        .map_err(|e| e.to_string())
    });
    res.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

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
            eos_token_id: cfg.effective_ple_eos_token_id(),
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
    /// Pre-verify GPU token history `[B, context_len]` (`Int64`) for zero-sync GPU PLE rollback.
    pub gpu_history: Option<MlxArray>,
    /// Verify window GPU token IDs `[B, window]` (`Int64`) for zero-sync GPU PLE rollback.
    pub gpu_input_ids: Option<MlxArray>,
    pub batch: usize,
    pub context_len: usize,
    pub window: usize,
    /// Dilated conv state immediately before verify window (`[B, state_len, hc_hidden]`).
    pub conv_state: MlxArray,
    /// Normalized gated values fed to conv1d during verify window (`[B, window, hc_hidden]`).
    pub conv_inputs: MlxArray,
}

/// Recurrent cache for Layer-1 PLE (`token_history` + GPU `gpu_token_history` +
/// `dilation = 3` len-9 `conv_state`).
#[derive(Debug, Clone, Default)]
pub struct PleCache {
    pub token_history: Option<Vec<i64>>,
    /// GPU-resident trailing token context `[B, context_len]` (`Int64`) eliminating
    /// draft->verify CPU synchronization on resident PLE.
    pub gpu_token_history: Option<MlxArray>,
    pub batch_size: usize,
    pub conv_state: Option<MlxArray>,
    pub speculative_snapshot: Option<PleSpeculativeSnapshot>,
    /// Dedicated PLE EOS token ID used when padding empty rows during `BatchQwen4Cache::merge`.
    pub eos_token_id: Option<i64>,
}

impl PleCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_eos_token_id(eos_token_id: i64) -> Self {
        Self {
            eos_token_id: Some(eos_token_id),
            ..Self::default()
        }
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(h) = &self.gpu_token_history {
            out.push(h);
        }
        if let Some(c) = &self.conv_state {
            out.push(c);
        }
    }

    pub fn reset(&mut self) {
        self.token_history = None;
        self.gpu_token_history = None;
        self.batch_size = 0;
        self.conv_state = None;
        self.speculative_snapshot = None;
    }

    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        Ok(Self {
            token_history: self.token_history.clone(),
            gpu_token_history: match &self.gpu_token_history {
                Some(h) => Some(h.deep_copy()?),
                None => None,
            },
            batch_size: self.batch_size,
            conv_state: match &self.conv_state {
                Some(c) => Some(c.deep_copy()?),
                None => None,
            },
            speculative_snapshot: None,
            eos_token_id: self.eos_token_id,
        })
    }

    pub fn estimated_nbytes(&self) -> u64 {
        let hist_b = self
            .token_history
            .as_ref()
            .map(|h| (h.len() * std::mem::size_of::<i64>()) as u64)
            .or_else(|| self.gpu_token_history.as_ref().map(|h| h.nbytes() as u64))
            .unwrap_or(0);
        let conv_b = self
            .conv_state
            .as_ref()
            .map(|c| c.nbytes() as u64)
            .unwrap_or(0);
        hist_b + conv_b
    }

    /// Rolls back `token_history`, `gpu_token_history`, and dilated `conv_state` after
    /// accepting `accepted` draft tokens out of a verify window of length `W` (retaining `accepted + 1`).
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

        if !snap.history.is_empty() && !snap.input_ids.is_empty() {
            let mut restored_history = Vec::with_capacity(snap.batch * snap.context_len);
            for b in 0..snap.batch {
                let mut full = Vec::with_capacity(snap.context_len + snap.window);
                full.extend_from_slice(
                    &snap.history[b * snap.context_len..(b + 1) * snap.context_len],
                );
                full.extend_from_slice(&snap.input_ids[b * snap.window..(b + 1) * snap.window]);
                restored_history.extend_from_slice(&full[retained..retained + snap.context_len]);
            }
            self.token_history = Some(restored_history);
        } else {
            self.token_history = None;
        }

        if let (Some(gpu_hist), Some(gpu_ids)) = (&snap.gpu_history, &snap.gpu_input_ids) {
            let full_gpu = ops::concatenate(&[gpu_hist, gpu_ids], 1)?;
            self.gpu_token_history = Some(full_gpu.slice_axis(
                1,
                retained as i32,
                (retained + snap.context_len) as i32,
            )?);
        } else {
            self.gpu_token_history = None;
        }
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

    /// Commits a possibly non-contiguous accepted [`VerifyTree`] path `accepted_rows`
    /// (e.g. `[0, 1, 5, 11]`), compacting `token_history`, `gpu_token_history`, and
    /// `dilation = 3` `conv_state` (len 9) along ONLY the accepted rows with zero sibling pollution.
    pub fn commit_accepted_path(&mut self, accepted_rows: &[usize]) -> Result<(), MlxError> {
        if accepted_rows.is_empty() {
            return Err(MlxError::InvalidArg(
                "PleCache::commit_accepted_path requires non-empty accepted_rows".into(),
            ));
        }
        if accepted_rows.iter().enumerate().all(|(i, &r)| r == i) {
            return self.rollback(accepted_rows.len() - 1);
        }
        let snap = self.speculative_snapshot.take().ok_or_else(|| {
            MlxError::InvalidArg(
                "PleCache::commit_accepted_path called without active speculative snapshot".into(),
            )
        })?;
        let mut path_i32 = Vec::with_capacity(accepted_rows.len());
        for &r in accepted_rows {
            if r >= snap.window {
                return Err(MlxError::InvalidArg(format!(
                    "PleCache::commit_accepted_path row {r} out of bounds for window {}",
                    snap.window
                )));
            }
            path_i32.push(r as i32);
        }
        let l_acc = accepted_rows.len();
        let path_idx = MlxArray::from_slice_i32(&path_i32, &[l_acc as i32])?;

        if !snap.history.is_empty() && !snap.input_ids.is_empty() {
            let mut restored_history = Vec::with_capacity(snap.batch * snap.context_len);
            for b in 0..snap.batch {
                let mut full = Vec::with_capacity(snap.context_len + l_acc);
                full.extend_from_slice(
                    &snap.history[b * snap.context_len..(b + 1) * snap.context_len],
                );
                let row_ids = &snap.input_ids[b * snap.window..(b + 1) * snap.window];
                for &r in accepted_rows {
                    full.push(row_ids[r]);
                }
                restored_history.extend_from_slice(&full[l_acc..l_acc + snap.context_len]);
            }
            self.token_history = Some(restored_history);
        } else {
            self.token_history = None;
        }

        if let (Some(gpu_hist), Some(gpu_ids)) = (&snap.gpu_history, &snap.gpu_input_ids) {
            let acc_gpu_ids = ops::take_axis(gpu_ids, &path_idx, 1)?;
            let full_gpu = ops::concatenate(&[gpu_hist, &acc_gpu_ids], 1)?;
            self.gpu_token_history = Some(full_gpu.slice_axis(
                1,
                l_acc as i32,
                (l_acc + snap.context_len) as i32,
            )?);
        } else {
            self.gpu_token_history = None;
        }
        self.batch_size = snap.batch;

        let state_len = snap.conv_state.dim(1) as usize;
        if state_len > 0 {
            let acc_inputs = ops::take_axis(&snap.conv_inputs, &path_idx, 1)?;
            let combined = ops::concatenate(&[&snap.conv_state, &acc_inputs], 1)?;
            self.conv_state = Some(
                combined
                    .slice_axis(1, l_acc as i32, (l_acc + state_len) as i32)?
                    .contiguous()?,
            );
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

#[derive(Debug, Clone)]
struct TensorSliceMeta {
    dtype: Dtype,
    shape: Vec<usize>,
    byte_start: usize,
}

struct MappedSafetensorFile {
    _path: PathBuf,
    file: File,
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
                },
            );
        }
        Ok(Self {
            _path: path.to_path_buf(),
            file,
            mmap,
            tensors,
        })
    }

    fn tensor_row_layout(&self, key: &str) -> Result<(Dtype, usize, usize, usize), MlxError> {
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
        Ok((meta.dtype, rows_total, cols, row_bytes))
    }

    /// Reads a sorted list of `(file_byte_offset, dst_slot)` requests from `self.file`
    /// using coalesced `pread` (`FileExt::read_exact_at`, merging runs with gap <= 64 KiB)
    /// into `dst_buf` (`dst_slot * row_bytes`), minimizing random NVMe IOPS without
    /// mmap page-fault storms.
    fn pread_coalesced_rows(
        &self,
        reqs: &mut [(usize, usize)],
        row_bytes: usize,
        dst_buf: &mut [u8],
    ) -> Result<(), MlxError> {
        if reqs.is_empty() || row_bytes == 0 {
            return Ok(());
        }
        reqs.sort_unstable_by_key(|&(off, _)| off);

        let mut scratch = Vec::new();
        let mut i = 0usize;
        while i < reqs.len() {
            let run_start_off = reqs[i].0;
            let mut run_end_off = run_start_off + row_bytes;
            let mut j = i + 1;
            while j < reqs.len() {
                let next_off = reqs[j].0;
                let next_end = next_off + row_bytes;
                let gap = next_off.saturating_sub(run_end_off);
                let span = next_end.saturating_sub(run_start_off);
                if gap <= PLE_PREAD_MAX_GAP && span <= PLE_PREAD_MAX_SPAN {
                    run_end_off = run_end_off.max(next_end);
                    j += 1;
                } else {
                    break;
                }
            }

            let span = run_end_off - run_start_off;
            if j == i + 1 {
                // Single-row read directly into destination slice (zero scratch copy!)
                let dst_off = reqs[i].1 * row_bytes;
                let dst_slice = &mut dst_buf[dst_off..dst_off + row_bytes];
                self.read_exact_range(run_start_off, dst_slice)?;
            } else {
                scratch.resize(span, 0);
                self.read_exact_range(run_start_off, &mut scratch)?;
                for &(off, dst_slot) in &reqs[i..j] {
                    let rel = off - run_start_off;
                    let dst_off = dst_slot * row_bytes;
                    dst_buf[dst_off..dst_off + row_bytes]
                        .copy_from_slice(&scratch[rel..rel + row_bytes]);
                }
            }
            i = j;
        }
        Ok(())
    }

    #[inline]
    fn read_exact_range(&self, offset: usize, dst: &mut [u8]) -> Result<(), MlxError> {
        let end = offset + dst.len();
        if end > self.mmap.len() {
            return Err(MlxError::InvalidArg(format!(
                "SSD PLE read [{offset}..{end}) exceeds file len {}",
                self.mmap.len()
            )));
        }
        #[cfg(unix)]
        {
            self.file.read_exact_at(dst, offset as u64)?;
            Ok(())
        }
        #[cfg(not(unix))]
        {
            dst.copy_from_slice(&self.mmap[offset..end]);
            Ok(())
        }
    }

    fn gather_rows_bytes(
        &self,
        key: &str,
        local_rows: &[usize],
    ) -> Result<(Vec<u8>, usize, Dtype), MlxError> {
        let (dtype, rows_total, cols, row_bytes) = self.tensor_row_layout(key)?;
        let meta = &self.tensors[key];
        let mut reqs = Vec::with_capacity(local_rows.len());
        for (slot, &r) in local_rows.iter().enumerate() {
            if r >= rows_total {
                return Err(MlxError::InvalidArg(format!(
                    "SSD PLE row {r} out of bounds for {key} ({rows_total})"
                )));
            }
            reqs.push((meta.byte_start + r * row_bytes, slot));
        }
        let mut buf = vec![0u8; local_rows.len() * row_bytes];
        self.pread_coalesced_rows(&mut reqs, row_bytes, &mut buf)?;
        Ok((buf, cols, dtype))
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

/// Pure-host pre-gathered SSD PLE payload (created on either the GPU thread or a
/// background lookahead prefetch thread with ZERO Metal calls).
struct GatheredSsdRows {
    /// Mapping from caller position -> unique row index in `[0..unique_count)`.
    inverse_pos: Vec<i32>,
    payload: GatheredSsdPayload,
}

enum GatheredSsdPayload {
    /// Fast path: all touched shards share one uniform quantized layout ->
    /// ONLY 3 GPU uploads + 1 single `ops::dequantize`!
    UniformQuantized {
        unique_count: usize,
        w_bytes: Vec<u8>,
        w_cols: usize,
        w_dtype: Dtype,
        s_bytes: Vec<u8>,
        s_cols: usize,
        s_dtype: Dtype,
        b_bytes: Option<(Vec<u8>, usize, Dtype)>,
        bits: i32,
        group_size: i32,
        mode: QuantMode,
    },
    /// General path for dense or mixed-quantization shards.
    PerShard(Vec<GatheredSsdShard>),
}

struct GatheredSsdShard {
    rows: usize,
    w_bytes: Vec<u8>,
    w_cols: usize,
    w_dtype: Dtype,
    quant: Option<GatheredSsdShardQuant>,
}

struct GatheredSsdShardQuant {
    s_bytes: Vec<u8>,
    s_cols: usize,
    s_dtype: Dtype,
    b_bytes: Option<(Vec<u8>, usize, Dtype)>,
    bits: i32,
    group_size: i32,
    mode: QuantMode,
}

struct PrefetchJob {
    indices: Vec<i64>,
    hash: u64,
    handle: JoinHandle<Result<GatheredSsdRows, MlxError>>,
}

struct SsdSharedState {
    shard_specs: Vec<SsdShardSpec>,
    shard_offsets: Vec<usize>,
    mmaps: HashMap<PathBuf, Arc<MappedSafetensorFile>>,
}

fn hash_indices(indices: &[i64]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    indices.hash(&mut h);
    h.finish()
}

impl SsdSharedState {
    fn total_rows(&self) -> usize {
        *self.shard_offsets.last().unwrap()
    }

    /// Deduplicates requested row indices, sorts offsets per file, coalesces `pread`
    /// runs within 64 KiB across parallel I/O threads, and aggregates uniform quantized
    /// shards into 1 contiguous host buffer.
    fn gather_host_rows(&self, indices: &[i64]) -> Result<GatheredSsdRows, MlxError> {
        let total = self.total_rows() as i64;
        // 1. Deduplicate global rows while preserving exact output mapping
        let mut unique_map: HashMap<usize, usize> = HashMap::with_capacity(indices.len());
        let mut unique_rows: Vec<(usize, usize)> = Vec::with_capacity(indices.len()); // (sid, local_row)
        let mut inverse_pos = Vec::with_capacity(indices.len());

        for &row in indices {
            if row < 0 || row >= total {
                return Err(MlxError::InvalidArg(format!(
                    "SSD PLE row index {row} out of range [0, {total})"
                )));
            }
            let r_usize = row as usize;
            let u_idx = match unique_map.get(&r_usize) {
                Some(&idx) => idx,
                None => {
                    let idx = unique_rows.len();
                    let sid = find_shard(&self.shard_offsets, r_usize);
                    let local_row = r_usize - self.shard_offsets[sid];
                    unique_rows.push((sid, local_row));
                    unique_map.insert(r_usize, idx);
                    idx
                }
            };
            inverse_pos.push(u_idx as i32);
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        struct UniformQuantFmt {
            bits: i32,
            group_size: i32,
            mode: QuantMode,
            has_biases: bool,
            w_cols: usize,
            w_dtype: Dtype,
            s_cols: usize,
            s_dtype: Dtype,
            b_layout: Option<(usize, Dtype)>,
        }

        // Check if every touched shard shares one uniform quantized format (true for all 128 Qwen4 PLE shards!)
        let uniform_fmt: Option<UniformQuantFmt> = {
            let mut fmt = None;
            let mut ok = !unique_rows.is_empty();
            for &(sid, _) in &unique_rows {
                let spec = &self.shard_specs[sid];
                let Some(q) = &spec.quant else {
                    ok = false;
                    break;
                };
                let (w_dt, _, w_cols, _) =
                    self.mmaps[&spec.weight_file].tensor_row_layout(&spec.weight_key)?;
                let (s_dt, _, s_cols, _) =
                    self.mmaps[&q.scales_file].tensor_row_layout(&q.scales_key)?;
                let b_layout = match (&q.biases_file, &q.biases_key) {
                    (Some(bf), Some(bk)) => {
                        let (b_dt, _, b_cols, _) = self.mmaps[bf].tensor_row_layout(bk)?;
                        Some((b_cols, b_dt))
                    }
                    _ => None,
                };
                let cur = UniformQuantFmt {
                    bits: q.bits,
                    group_size: q.group_size,
                    mode: q.mode,
                    has_biases: b_layout.is_some(),
                    w_cols,
                    w_dtype: w_dt,
                    s_cols,
                    s_dtype: s_dt,
                    b_layout,
                };
                match fmt {
                    None => fmt = Some(cur),
                    Some(prev) if prev == cur => {}
                    Some(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok { fmt } else { None }
        };

        if let Some(UniformQuantFmt {
            bits,
            group_size,
            mode,
            has_biases,
            w_cols,
            w_dtype,
            s_cols,
            s_dtype,
            b_layout,
        }) = uniform_fmt
        {
            let unique_count = unique_rows.len();
            let w_row_bytes = w_cols * w_dtype.item_size();
            let s_row_bytes = s_cols * s_dtype.item_size();
            let b_row_bytes = b_layout.map(|(bc, bdt)| bc * bdt.item_size()).unwrap_or(0);

            // Group read requests by physical file so coalesced `pread` merges across shards in the same file!
            let mut w_by_file: HashMap<&PathBuf, Vec<(usize, usize)>> = HashMap::new();
            let mut s_by_file: HashMap<&PathBuf, Vec<(usize, usize)>> = HashMap::new();
            let mut b_by_file: HashMap<&PathBuf, Vec<(usize, usize)>> = HashMap::new();

            for (slot, &(sid, local_row)) in unique_rows.iter().enumerate() {
                let spec = &self.shard_specs[sid];
                let w_meta = &self.mmaps[&spec.weight_file].tensors[&spec.weight_key];
                w_by_file
                    .entry(&spec.weight_file)
                    .or_default()
                    .push((w_meta.byte_start + local_row * w_row_bytes, slot));

                let q = spec.quant.as_ref().unwrap();
                let s_meta = &self.mmaps[&q.scales_file].tensors[&q.scales_key];
                s_by_file
                    .entry(&q.scales_file)
                    .or_default()
                    .push((s_meta.byte_start + local_row * s_row_bytes, slot));

                if has_biases
                    && let (Some(bf), Some(bk)) = (&q.biases_file, &q.biases_key)
                {
                    let b_meta = &self.mmaps[bf].tensors[bk];
                    b_by_file
                        .entry(bf)
                        .or_default()
                        .push((b_meta.byte_start + local_row * b_row_bytes, slot));
                }
            }

            let mut w_bytes = vec![0u8; unique_count * w_row_bytes];
            let mut s_bytes = vec![0u8; unique_count * s_row_bytes];
            let mut b_bytes = if has_biases {
                Some(vec![0u8; unique_count * b_row_bytes])
            } else {
                None
            };

            // Execute coalesced `pread` across files (parallelized when multiple files are touched).
            let read_file_map = |by_file: HashMap<&PathBuf, Vec<(usize, usize)>>,
                                 row_b: usize,
                                 out: &mut [u8]|
             -> Result<(), MlxError> {
                if by_file.len() <= 1 || unique_count < 32 {
                    for (path, mut reqs) in by_file {
                        self.mmaps[path].pread_coalesced_rows(&mut reqs, row_b, out)?;
                    }
                    return Ok(());
                }
                type FileReadTask<'a> = (&'a Arc<MappedSafetensorFile>, Vec<(usize, usize)>);
                type WorkerRows = Result<Vec<(usize, Vec<u8>)>, MlxError>;
                let tasks: Vec<FileReadTask<'_>> = by_file
                    .into_iter()
                    .map(|(p, reqs)| (&self.mmaps[p], reqs))
                    .collect();
                let n_workers = tasks.len().min(PLE_PREAD_MAX_THREADS);
                let chunk_sz = tasks.len().div_ceil(n_workers);
                let mut gathered: Vec<WorkerRows> = Vec::with_capacity(n_workers);
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(n_workers);
                    for group in tasks.chunks(chunk_sz) {
                        handles.push(s.spawn(move || -> Result<Vec<(usize, Vec<u8>)>, MlxError> {
                            let mut local_out = Vec::new();
                            for (mf, reqs_ref) in group {
                                let mut local_reqs: Vec<(usize, usize)> = reqs_ref
                                    .iter()
                                    .enumerate()
                                    .map(|(idx, &(off, _))| (off, idx))
                                    .collect();
                                let mut tmp = vec![0u8; reqs_ref.len() * row_b];
                                mf.pread_coalesced_rows(&mut local_reqs, row_b, &mut tmp)?;
                                for (idx, &(_, orig_slot)) in reqs_ref.iter().enumerate() {
                                    local_out.push((
                                        orig_slot,
                                        tmp[idx * row_b..(idx + 1) * row_b].to_vec(),
                                    ));
                                }
                            }
                            Ok(local_out)
                        }));
                    }
                    for h in handles {
                        gathered.push(h.join().unwrap_or_else(|_| {
                            Err(MlxError::CApi("SSD PLE pread worker panicked".into()))
                        }));
                    }
                });
                for res in gathered {
                    for (slot, row_data) in res? {
                        out[slot * row_b..(slot + 1) * row_b].copy_from_slice(&row_data);
                    }
                }
                Ok(())
            };

            read_file_map(w_by_file, w_row_bytes, &mut w_bytes)?;
            read_file_map(s_by_file, s_row_bytes, &mut s_bytes)?;
            if let Some(ref mut bb) = b_bytes {
                read_file_map(b_by_file, b_row_bytes, bb)?;
            }

            let b_opt = b_bytes
                .zip(b_layout)
                .map(|(buf, (b_cols, b_dtype))| (buf, b_cols, b_dtype));

            return Ok(GatheredSsdRows {
                inverse_pos,
                payload: GatheredSsdPayload::UniformQuantized {
                    unique_count,
                    w_bytes,
                    w_cols,
                    w_dtype,
                    s_bytes,
                    s_cols,
                    s_dtype,
                    b_bytes: b_opt,
                    bits,
                    group_size,
                    mode,
                },
            });
        }

        // General path: group unique rows by shard (handles dense or heterogeneous shards)
        let mut by_shard: HashMap<usize, (Vec<usize>, Vec<usize>)> = HashMap::new();
        for (u_idx, &(sid, local_row)) in unique_rows.iter().enumerate() {
            let entry = by_shard.entry(sid).or_default();
            entry.0.push(u_idx);
            entry.1.push(local_row);
        }
        let mut touched: Vec<usize> = by_shard.keys().copied().collect();
        touched.sort_unstable();

        let mut u_to_flat = vec![0i32; unique_rows.len()];
        let mut running = 0i32;
        let mut shard_payloads = Vec::with_capacity(touched.len());

        for &sid in &touched {
            let (u_indices, local_rows) = &by_shard[&sid];
            let spec = &self.shard_specs[sid];
            let (w_bytes, w_cols, w_dtype) =
                self.mmaps[&spec.weight_file].gather_rows_bytes(&spec.weight_key, local_rows)?;
            let quant = if let Some(q) = &spec.quant {
                let (s_bytes, s_cols, s_dtype) =
                    self.mmaps[&q.scales_file].gather_rows_bytes(&q.scales_key, local_rows)?;
                let b_bytes = match (&q.biases_file, &q.biases_key) {
                    (Some(bf), Some(bk)) => Some(self.mmaps[bf].gather_rows_bytes(bk, local_rows)?),
                    _ => None,
                };
                Some(GatheredSsdShardQuant {
                    s_bytes,
                    s_cols,
                    s_dtype,
                    b_bytes,
                    bits: q.bits,
                    group_size: q.group_size,
                    mode: q.mode,
                })
            } else {
                None
            };
            for &u_idx in u_indices {
                u_to_flat[u_idx] = running;
                running += 1;
            }
            shard_payloads.push(GatheredSsdShard {
                rows: local_rows.len(),
                w_bytes,
                w_cols,
                w_dtype,
                quant,
            });
        }

        let remapped_inv: Vec<i32> = inverse_pos
            .into_iter()
            .map(|u| u_to_flat[u as usize])
            .collect();

        Ok(GatheredSsdRows {
            inverse_pos: remapped_inv,
            payload: GatheredSsdPayload::PerShard(shard_payloads),
        })
    }
}

/// Zero-load SSD-backed sharded n-gram embedding table (keeps 16.7 GiB PLE shards on SSD)
/// with deduplicated coalesced `pread` (64 KiB gap merge), single-buffer GPU upload/dequantize,
/// and lookahead asynchronous chunk prefetching (P1-4).
pub struct SsdShardedEmbedding {
    shared: Arc<SsdSharedState>,
    head_dim: usize,
    weight_scale: Option<MlxArray>,
    prefetch_slot: Mutex<Option<PrefetchJob>>,
    prefetch_hits: AtomicU64,
    prefetch_misses: AtomicU64,
}

impl std::fmt::Debug for SsdShardedEmbedding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SsdShardedEmbedding")
            .field("num_shards", &self.shared.shard_specs.len())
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
                    bits: inferred_bits,
                    group_size: inferred_gs,
                    mode,
                    has_biases,
                    ..
                } => {
                    let scales_key = format!("{base}.scales");
                    let s_meta = loader.tensor_meta(&scales_key).unwrap();
                    let scales_file = shard_files[s_meta.shard_idx].to_path_buf();
                    let _ = get_mmap(&scales_file)?;

                    // Derive exact `(group_size, bits)` directly from safetensors tensor shapes
                    // against known `head_dim` (handles mixed-quant checkpoints like oQ6e where
                    // PLE is 4-bit while backbone is 6-bit, or missing `config.json` metadata!).
                    let s_cols = s_meta.shape.get(1).copied().unwrap_or(0);
                    let w_cols = w_meta.shape.get(1).copied().unwrap_or(0);
                    let group_size = if s_cols > 0 && (head_dim as i32) % s_cols == 0 {
                        (head_dim as i32) / s_cols
                    } else {
                        inferred_gs
                    };
                    let bits = if w_cols > 0 && (w_cols * 32) % (head_dim as i32) == 0 {
                        (w_cols * 32) / (head_dim as i32)
                    } else {
                        inferred_bits
                    };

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
                rumlx_mlx::LinearWeightKind::OqhV1 { .. }
                | rumlx_mlx::LinearWeightKind::Trellis { .. } => {
                    return Err(MlxError::Safetensors(format!(
                        "PLE SSD shard '{base}' cannot use oQh/Trellis carrier"
                    )));
                }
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
            shared: Arc::new(SsdSharedState {
                shard_specs,
                shard_offsets,
                mmaps,
            }),
            head_dim,
            weight_scale,
            prefetch_slot: Mutex::new(None),
            prefetch_hits: AtomicU64::new(0),
            prefetch_misses: AtomicU64::new(0),
        })
    }

    pub fn prefetch_stats(&self) -> (u64, u64) {
        (
            self.prefetch_hits.load(Ordering::Relaxed),
            self.prefetch_misses.load(Ordering::Relaxed),
        )
    }

    pub fn total_rows(&self) -> usize {
        self.shared.total_rows()
    }

    /// Launches a background pure-host coalesced `pread` gather for `indices` so SSD I/O
    /// overlaps with the current chunk's 40-layer GPU forward pass (P1-4 lookahead prefetch).
    pub fn prefetch_async(&self, indices: Vec<i64>) {
        if indices.is_empty() {
            return;
        }
        let hash = hash_indices(&indices);
        let shared = Arc::clone(&self.shared);
        let indices_clone = indices.clone();
        let handle = std::thread::spawn(move || shared.gather_host_rows(&indices_clone));
        let mut slot = self.prefetch_slot.lock();
        *slot = Some(PrefetchJob {
            indices,
            hash,
            handle,
        });
    }

    pub fn lookup_flat(&self, indices: &[i64]) -> Result<MlxArray, MlxError> {
        if indices.is_empty() {
            let dt = self
                .weight_scale
                .as_ref()
                .map(MlxArray::dtype)
                .unwrap_or(Dtype::Float32);
            return MlxArray::zeros(&[0, self.head_dim as i32], dt);
        }

        // Check lookahead prefetch slot first (zero redundant SSD I/O on hit!)
        let req_hash = hash_indices(indices);
        let prefetched = {
            let mut slot = self.prefetch_slot.lock();
            match slot.as_ref() {
                Some(job) if job.hash == req_hash && job.indices == indices => slot.take(),
                _ => None,
            }
        };

        let gathered = match prefetched {
            Some(job) => {
                self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                job.handle.join().unwrap_or_else(|_| {
                    Err(MlxError::CApi("SSD PLE prefetch thread panicked".into()))
                })?
            }
            None => {
                self.prefetch_misses.fetch_add(1, Ordering::Relaxed);
                self.shared.gather_host_rows(indices)?
            }
        };

        let merged = match gathered.payload {
            GatheredSsdPayload::UniformQuantized {
                unique_count,
                w_bytes,
                w_cols,
                w_dtype,
                s_bytes,
                s_cols,
                s_dtype,
                b_bytes,
                bits,
                group_size,
                mode,
            } => {
                // Single contiguous GPU upload (3 tensors max) + ONE `ops::dequantize`!
                let n = unique_count as i32;
                let w_arr = MlxArray::from_raw_bytes(&w_bytes, &[n, w_cols as i32], w_dtype)?;
                let s_arr = MlxArray::from_raw_bytes(&s_bytes, &[n, s_cols as i32], s_dtype)?;
                let b_arr = match b_bytes {
                    Some((bb, b_cols, b_dtype)) => {
                        Some(MlxArray::from_raw_bytes(&bb, &[n, b_cols as i32], b_dtype)?)
                    }
                    None => None,
                };
                ops::dequantize(
                    &w_arr,
                    &s_arr,
                    b_arr.as_ref(),
                    Some(group_size),
                    Some(bits),
                    mode.as_str(),
                    None,
                )?
            }
            GatheredSsdPayload::PerShard(shards) => {
                let mut parts = Vec::with_capacity(shards.len());
                for sh in shards {
                    let n = sh.rows as i32;
                    let w_arr =
                        MlxArray::from_raw_bytes(&sh.w_bytes, &[n, sh.w_cols as i32], sh.w_dtype)?;
                    let part = if let Some(q) = sh.quant {
                        let s_arr = MlxArray::from_raw_bytes(
                            &q.s_bytes,
                            &[n, q.s_cols as i32],
                            q.s_dtype,
                        )?;
                        let b_arr = match q.b_bytes {
                            Some((bb, b_cols, b_dtype)) => {
                                Some(MlxArray::from_raw_bytes(&bb, &[n, b_cols as i32], b_dtype)?)
                            }
                            None => None,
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
                    parts.push(part);
                }
                if parts.len() == 1 {
                    parts.pop().unwrap()
                } else {
                    let refs: Vec<&MlxArray> = parts.iter().collect();
                    ops::concatenate(&refs, 0)?
                }
            }
        };

        let inv_arr =
            MlxArray::from_slice_i32(&gathered.inverse_pos, &[gathered.inverse_pos.len() as i32])?;
        let ordered = ops::take_axis(&merged, &inv_arr, 0)?;
        apply_optional_weight_scale(ordered, self.weight_scale.as_ref())
    }
}

enum SsdPleRowSource {
    Gguf(GgufSsdTableHandle),
    Safetensors(SsdShardedEmbedding),
}

const PLE_SLOT_NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
struct PleArenaSlot {
    key: u64,
    prev: u32,
    next: u32,
}

#[inline]
fn ple_hash_key(mut x: u64) -> usize {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x as usize
}

/// Computes `(max_slots, max_table_buckets)` for a contiguous flat arena + intrusive LRU
/// metadata + open-addressing index table such that:
/// `max_slots * (row_bytes + sizeof(PleArenaSlot)) + max_table_buckets * sizeof(u32) <= max_bytes`.
fn compute_ple_arena_layout(max_bytes: usize, row_bytes: usize) -> (usize, usize) {
    let slot_meta = std::mem::size_of::<PleArenaSlot>();
    let Some(slot_bytes) = row_bytes.checked_add(slot_meta) else {
        return (0, 0);
    };
    if row_bytes == 0 || max_bytes < slot_bytes + 8 {
        return (0, 0);
    }
    let mut best_slots = 0usize;
    let mut best_buckets = 0usize;
    let mut buckets = 2usize;
    while let Some(table_bytes) = buckets.checked_mul(std::mem::size_of::<u32>()) {
        if table_bytes >= max_bytes {
            break;
        }
        let rem = max_bytes - table_bytes;
        let by_bytes = rem / slot_bytes;
        let by_load = (buckets * 3 / 4).min(buckets - 1);
        let cand = by_bytes.min(by_load);
        if cand > best_slots {
            best_slots = cand;
            best_buckets = buckets;
        }
        match buckets.checked_mul(2) {
            Some(next) => buckets = next,
            None => break,
        }
    }
    (best_slots, best_buckets)
}

/// Fixed-budget Flat Arena LRU (3 contiguous `Vec`s, zero per-row `Vec`/`Box` heap allocations).
///
/// Guarantees `arena_bytes + meta_bytes + index_bytes <= max_bytes` at all times, and `clear()`
/// immediately drops all backing containers (`capacity == 0`, 0 bytes retained).
struct SsdPleLruState {
    row_bytes: usize,
    max_bytes: usize,
    max_slots: usize,
    max_buckets: usize,
    arena: Vec<u8>,
    slots: Vec<PleArenaSlot>,
    table: Vec<u32>,
    head: u32,
    tail: u32,
}

impl SsdPleLruState {
    fn new(row_bytes: usize, max_bytes: usize) -> Self {
        let (max_slots, max_buckets) = compute_ple_arena_layout(max_bytes, row_bytes);
        Self {
            row_bytes,
            max_bytes,
            max_slots,
            max_buckets,
            arena: Vec::new(),
            slots: Vec::new(),
            table: Vec::new(),
            head: PLE_SLOT_NONE,
            tail: PLE_SLOT_NONE,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.slots.len()
    }

    /// Exact total heap bytes allocated across `arena + slots + index table`.
    #[inline]
    fn allocated_bytes(&self) -> usize {
        self.arena.capacity()
            + self.slots.capacity() * std::mem::size_of::<PleArenaSlot>()
            + self.table.capacity() * std::mem::size_of::<u32>()
    }

    fn clear(&mut self) {
        self.arena = Vec::new();
        self.slots = Vec::new();
        self.table = Vec::new();
        self.head = PLE_SLOT_NONE;
        self.tail = PLE_SLOT_NONE;
    }

    #[inline]
    fn table_find(&self, key: u64) -> Option<(usize, u32)> {
        if self.table.is_empty() {
            return None;
        }
        let mask = self.table.len() - 1;
        let mut b = ple_hash_key(key) & mask;
        loop {
            let slot = self.table[b];
            if slot == PLE_SLOT_NONE {
                return None;
            }
            if self.slots[slot as usize].key == key {
                return Some((b, slot));
            }
            b = (b + 1) & mask;
        }
    }

    #[inline]
    fn table_insert(&mut self, key: u64, slot_idx: u32) {
        let mask = self.table.len() - 1;
        let mut b = ple_hash_key(key) & mask;
        while self.table[b] != PLE_SLOT_NONE {
            b = (b + 1) & mask;
        }
        self.table[b] = slot_idx;
    }

    /// Backward-shift deletion (Knuth Algorithm R) — zero tombstones, constant probe length.
    fn table_remove(&mut self, key: u64) -> Option<u32> {
        let (mut hole, removed) = self.table_find(key)?;
        let mask = self.table.len() - 1;
        let mut cur = (hole + 1) & mask;
        loop {
            let slot = self.table[cur];
            if slot == PLE_SLOT_NONE {
                break;
            }
            let home = ple_hash_key(self.slots[slot as usize].key) & mask;
            if (hole.wrapping_sub(home) & mask) < (cur.wrapping_sub(home) & mask) {
                self.table[hole] = slot;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        self.table[hole] = PLE_SLOT_NONE;
        Some(removed)
    }

    #[inline]
    fn detach(&mut self, idx: u32) {
        let s = self.slots[idx as usize];
        if s.prev != PLE_SLOT_NONE {
            self.slots[s.prev as usize].next = s.next;
        } else {
            self.head = s.next;
        }
        if s.next != PLE_SLOT_NONE {
            self.slots[s.next as usize].prev = s.prev;
        } else {
            self.tail = s.prev;
        }
        self.slots[idx as usize].prev = PLE_SLOT_NONE;
        self.slots[idx as usize].next = PLE_SLOT_NONE;
    }

    #[inline]
    fn push_front(&mut self, idx: u32) {
        self.slots[idx as usize].prev = PLE_SLOT_NONE;
        self.slots[idx as usize].next = self.head;
        if self.head != PLE_SLOT_NONE {
            self.slots[self.head as usize].prev = idx;
        } else {
            self.tail = idx;
        }
        self.head = idx;
    }

    #[inline]
    fn touch(&mut self, idx: u32) {
        if self.head != idx {
            self.detach(idx);
            self.push_front(idx);
        }
    }

    fn get(&mut self, key: u64) -> Option<&[u8]> {
        let (_, slot) = self.table_find(key)?;
        self.touch(slot);
        let off = (slot as usize) * self.row_bytes;
        Some(&self.arena[off..off + self.row_bytes])
    }

    fn grow_for_one_more(&mut self) {
        let cur_cap = self.slots.capacity();
        let target_slots = if cur_cap == 0 {
            64usize.min(self.max_slots)
        } else {
            cur_cap.saturating_mul(2).min(self.max_slots)
        };
        let target_buckets = if target_slots == self.max_slots {
            self.max_buckets
        } else {
            let mut b = 2usize;
            while b < self.max_buckets && (b * 3 / 4).min(b - 1) < target_slots {
                b *= 2;
            }
            b.min(self.max_buckets)
        };
        let mut new_arena = Vec::with_capacity(target_slots * self.row_bytes);
        new_arena.extend_from_slice(&self.arena);
        self.arena = new_arena;

        let mut new_slots = Vec::with_capacity(target_slots);
        new_slots.extend_from_slice(&self.slots);
        self.slots = new_slots;

        self.table = Vec::new();
        let mut new_table = Vec::with_capacity(target_buckets);
        new_table.resize(target_buckets, PLE_SLOT_NONE);
        self.table = new_table;
        for idx in 0..self.slots.len() {
            let k = self.slots[idx].key;
            self.table_insert(k, idx as u32);
        }
        debug_assert!(self.allocated_bytes() <= self.max_bytes);
    }

    fn put(&mut self, key: u64, data: &[u8]) {
        if self.max_slots == 0 || data.len() != self.row_bytes {
            return;
        }
        if let Some((_, slot)) = self.table_find(key) {
            let off = (slot as usize) * self.row_bytes;
            self.arena[off..off + self.row_bytes].copy_from_slice(data);
            self.touch(slot);
            return;
        }
        if self.slots.len() < self.max_slots {
            if self.slots.len() == self.slots.capacity() {
                self.grow_for_one_more();
            }
            let idx = self.slots.len() as u32;
            self.arena.extend_from_slice(data);
            self.slots.push(PleArenaSlot {
                key,
                prev: PLE_SLOT_NONE,
                next: PLE_SLOT_NONE,
            });
            self.push_front(idx);
            self.table_insert(key, idx);
        } else {
            let victim = self.tail;
            debug_assert_ne!(victim, PLE_SLOT_NONE);
            let old_key = self.slots[victim as usize].key;
            self.detach(victim);
            let removed = self.table_remove(old_key);
            debug_assert_eq!(removed, Some(victim));
            self.slots[victim as usize].key = key;
            let off = (victim as usize) * self.row_bytes;
            self.arena[off..off + self.row_bytes].copy_from_slice(data);
            self.push_front(victim);
            self.table_insert(key, victim);
        }
    }
}

/// Byte-bounded LRU row cache (hard ceiling [`PLE_ROW_CACHE_MAX_BYTES`] = 237 MiB)
/// layered in front of SSD-resident PLE tables (both GGUF `IQ4_NL` `F_NOCACHE` `pread`
/// and safetensors [`SsdShardedEmbedding`]).
///
/// For GGUF `per_layer_token_embd.weight` (`IQ4_NL`, 90 B/row, 160 dims/head), the LRU
/// stores compact compressed GGML row bytes (90 B/entry), coalesces cache-miss `pread`s
/// within 64 KiB gaps across up to 8 threads, and dequantizes on the fly into FP32/BF16
/// for 16-head concat (`16 * 160 = 2560`).
pub struct SsdPleRowCache {
    source: SsdPleRowSource,
    head_dim: usize,
    max_bytes: usize,
    state: Mutex<SsdPleLruState>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl std::fmt::Debug for SsdPleRowCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let cur = self.current_bytes();
        let kind = match &self.source {
            SsdPleRowSource::Gguf(h) => format!("Gguf({}:{})", h.name, h.ggml_type.name()),
            SsdPleRowSource::Safetensors(_) => "Safetensors".to_string(),
        };
        f.debug_struct("SsdPleRowCache")
            .field("source", &kind)
            .field("head_dim", &self.head_dim)
            .field("current_bytes", &cur)
            .field("max_bytes", &self.max_bytes)
            .field("hits", &self.hit_count())
            .field("misses", &self.miss_count())
            .finish()
    }
}

impl SsdPleRowCache {
    /// Creates a row cache over a GGUF `SsdStreamingRows` table (e.g., `per_layer_token_embd.weight`),
    /// enforcing `arena_bytes + meta_bytes + index_bytes <= max_bytes <= PLE_ROW_CACHE_MAX_BYTES` (237 MiB).
    pub fn from_gguf(handle: GgufSsdTableHandle, max_bytes: usize) -> Self {
        let head_dim = handle.row_dim as usize;
        let row_bytes = handle.row_bytes as usize;
        let cap = max_bytes.min(PLE_ROW_CACHE_MAX_BYTES);
        Self {
            source: SsdPleRowSource::Gguf(handle),
            head_dim,
            max_bytes: cap,
            state: Mutex::new(SsdPleLruState::new(row_bytes, cap)),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Creates a row cache over a safetensors [`SsdShardedEmbedding`],
    /// enforcing `arena_bytes + meta_bytes + index_bytes <= max_bytes <= PLE_ROW_CACHE_MAX_BYTES` (237 MiB).
    pub fn from_safetensors(ssd: SsdShardedEmbedding, max_bytes: usize) -> Self {
        let head_dim = ssd.head_dim;
        let row_bytes = head_dim * std::mem::size_of::<f32>();
        let cap = max_bytes.min(PLE_ROW_CACHE_MAX_BYTES);
        Self {
            source: SsdPleRowSource::Safetensors(ssd),
            head_dim,
            max_bytes: cap,
            state: Mutex::new(SsdPleLruState::new(row_bytes, cap)),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Returns exact total heap bytes currently allocated by the flat arena, slot metadata,
    /// and index table (`<= max_bytes`, `0` when empty or after [`Self::clear`]).
    #[inline]
    pub fn current_bytes(&self) -> usize {
        self.state.lock().allocated_bytes()
    }

    /// Alias for [`Self::current_bytes`]: exact heap capacity across all 3 arena buffers.
    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        self.state.lock().allocated_bytes()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.state.lock().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.state.lock().len() == 0
    }

    #[inline]
    pub fn max_slots(&self) -> usize {
        self.state.lock().max_slots
    }

    #[inline]
    pub fn hit_count(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn miss_count(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Releases all cached rows and drops all backing heap containers (`capacity == 0`).
    pub fn clear(&self) {
        self.state.lock().clear();
    }

    pub fn prefetch_async(&self, indices: Vec<i64>) {
        if let SsdPleRowSource::Safetensors(ssd) = &self.source {
            ssd.prefetch_async(indices);
        }
    }

    pub fn prefetch_stats(&self) -> (u64, u64) {
        match &self.source {
            SsdPleRowSource::Safetensors(ssd) => ssd.prefetch_stats(),
            SsdPleRowSource::Gguf(_) => (self.hit_count(), self.miss_count()),
        }
    }

    fn insert_cached_rows(&self, entries: Vec<(u64, Vec<u8>)>) {
        if self.max_bytes == 0 || entries.is_empty() {
            return;
        }
        let mut st = self.state.lock();
        for (row_idx, bytes) in entries {
            st.put(row_idx, &bytes);
        }
    }

    /// Looks up flattened 1-D row indices `[N]` -> `[N, head_dim]` (`Float32`).
    pub fn lookup_flat(&self, indices: &[i64]) -> Result<MlxArray, MlxError> {
        if indices.is_empty() {
            return MlxArray::zeros(&[0, self.head_dim as i32], Dtype::Float32);
        }
        match &self.source {
            SsdPleRowSource::Gguf(handle) => self.lookup_flat_gguf(handle, indices),
            SsdPleRowSource::Safetensors(ssd) => self.lookup_flat_safetensors(ssd, indices),
        }
    }

    /// Looks up flattened `[B * L * num_heads]` row indices and concatenates heads into
    /// `[B, L, num_heads * head_dim]` (e.g. `[B, L, 16 * 160 = 2560]` for Flash-Next).
    pub fn lookup_16head_concat(
        &self,
        indices: &[i64],
        batch: usize,
        seq_len: usize,
        num_heads: usize,
    ) -> Result<MlxArray, MlxError> {
        let expected = batch * seq_len * num_heads;
        if indices.len() != expected {
            return Err(MlxError::ShapeMismatch(format!(
                "SsdPleRowCache::lookup_16head_concat indices len {} != B*L*H ({expected})",
                indices.len()
            )));
        }
        let flat = self.lookup_flat(indices)?;
        flat.reshape(&[batch as i32, seq_len as i32, (num_heads * self.head_dim) as i32])
    }

    fn lookup_flat_gguf(
        &self,
        handle: &GgufSsdTableHandle,
        indices: &[i64],
    ) -> Result<MlxArray, MlxError> {
        let row_bytes = handle.row_bytes as usize;
        let head_dim = self.head_dim;

        // Deduplicate requested row indices while preserving output order via `inverse_pos`.
        let mut unique_rows: Vec<u64> = Vec::with_capacity(indices.len());
        let mut row_to_pos: HashMap<u64, usize> = HashMap::with_capacity(indices.len());
        let mut inverse_pos: Vec<usize> = Vec::with_capacity(indices.len());
        for &raw_idx in indices {
            if raw_idx < 0 || (raw_idx as u64) >= handle.num_rows {
                return Err(MlxError::InvalidArg(format!(
                    "GGUF PLE row index {raw_idx} out of bounds for `{}` (num_rows={})",
                    handle.name, handle.num_rows
                )));
            }
            let r = raw_idx as u64;
            let pos = match row_to_pos.get(&r) {
                Some(&p) => p,
                None => {
                    let p = unique_rows.len();
                    unique_rows.push(r);
                    row_to_pos.insert(r, p);
                    p
                }
            };
            inverse_pos.push(pos);
        }

        let unique_count = unique_rows.len();
        let mut raw_slots: Vec<Vec<u8>> = vec![Vec::new(); unique_count];
        let mut misses: Vec<(usize, u64)> = Vec::new();
        {
            let mut st = self.state.lock();
            let mut local_hits = 0u64;
            let mut local_misses = 0u64;
            for (pos, &row_idx) in unique_rows.iter().enumerate() {
                if let Some(cached) = st.get(row_idx) {
                    raw_slots[pos] = cached.to_vec();
                    local_hits += 1;
                } else {
                    misses.push((pos, row_idx));
                    local_misses += 1;
                }
            }
            self.hits.fetch_add(local_hits, Ordering::Relaxed);
            self.misses.fetch_add(local_misses, Ordering::Relaxed);
        }

        if !misses.is_empty() {
            misses.sort_unstable_by_key(|&(_, row_idx)| row_idx);

            // Coalesce sorted row misses into contiguous `pread` spans within 64 KiB gap / 4 MiB max span.
            struct Span {
                start_byte: u64,
                end_byte: u64,
                items: Vec<(usize, u64, usize)>, // (unique_pos, row_idx, offset_in_span)
            }
            let mut spans: Vec<Span> = Vec::new();
            for &(pos, row_idx) in &misses {
                let row_start = row_idx * (row_bytes as u64);
                let row_end = row_start + (row_bytes as u64);
                let merge = spans.last().is_some_and(|s| {
                    let gap = row_start.saturating_sub(s.end_byte);
                    let new_len = row_end.saturating_sub(s.start_byte);
                    gap <= PLE_PREAD_MAX_GAP as u64 && new_len <= PLE_PREAD_MAX_SPAN as u64
                });
                if merge {
                    let s = spans.last_mut().unwrap();
                    let rel = (row_start - s.start_byte) as usize;
                    s.end_byte = s.end_byte.max(row_end);
                    s.items.push((pos, row_idx, rel));
                } else {
                    spans.push(Span {
                        start_byte: row_start,
                        end_byte: row_end,
                        items: vec![(pos, row_idx, 0)],
                    });
                }
            }

            type FetchedRow = (usize, u64, Vec<u8>);
            let mut fetched: Vec<FetchedRow> = Vec::with_capacity(misses.len());
            if spans.len() <= 2 {
                let mut span_buf = Vec::new();
                for span in &spans {
                    let span_len = (span.end_byte - span.start_byte) as usize;
                    span_buf.resize(span_len, 0u8);
                    handle.read_range_bytes(span.start_byte, &mut span_buf)?;
                    for &(pos, row_idx, rel) in &span.items {
                        fetched.push((pos, row_idx, span_buf[rel..rel + row_bytes].to_vec()));
                    }
                }
            } else {
                let num_threads = spans.len().min(PLE_PREAD_MAX_THREADS);
                let chunk_size = spans.len().div_ceil(num_threads);
                let results: Vec<Result<Vec<FetchedRow>, MlxError>> =
                    std::thread::scope(|s| {
                        let mut handles = Vec::with_capacity(num_threads);
                        for chunk in spans.chunks(chunk_size) {
                            handles.push(s.spawn(move || {
                                let mut local = Vec::new();
                                let mut span_buf = Vec::new();
                                for span in chunk {
                                    let span_len = (span.end_byte - span.start_byte) as usize;
                                    span_buf.resize(span_len, 0u8);
                                    handle.read_range_bytes(span.start_byte, &mut span_buf)?;
                                    for &(pos, row_idx, rel) in &span.items {
                                        local.push((
                                            pos,
                                            row_idx,
                                            span_buf[rel..rel + row_bytes].to_vec(),
                                        ));
                                    }
                                }
                                Ok(local)
                            }));
                        }
                        handles
                            .into_iter()
                            .map(|h| {
                                h.join().unwrap_or_else(|_| {
                                    Err(MlxError::CApi("GGUF PLE pread worker panicked".into()))
                                })
                            })
                            .collect()
                    });
                for r in results {
                    fetched.extend(r?);
                }
            }

            let mut to_cache = Vec::with_capacity(fetched.len());
            for (pos, row_idx, bytes) in fetched {
                to_cache.push((row_idx, bytes.clone()));
                raw_slots[pos] = bytes;
            }
            self.insert_cached_rows(to_cache);
        }

        // Dequantize unique rows from GGML format into FP32.
        let mut unique_f32 = vec![0.0f32; unique_count * head_dim];
        for (pos, raw) in raw_slots.iter().enumerate() {
            let dst = &mut unique_f32[pos * head_dim..(pos + 1) * head_dim];
            rumlx_mlx::gguf::dequantize_ggml_row_f32(handle.ggml_type, raw, head_dim, dst)?;
        }

        // Gather in original index order.
        let mut out_f32 = vec![0.0f32; indices.len() * head_dim];
        for (i, &u_pos) in inverse_pos.iter().enumerate() {
            out_f32[i * head_dim..(i + 1) * head_dim]
                .copy_from_slice(&unique_f32[u_pos * head_dim..(u_pos + 1) * head_dim]);
        }
        MlxArray::from_slice_f32(&out_f32, &[indices.len() as i32, head_dim as i32])
    }

    fn lookup_flat_safetensors(
        &self,
        ssd: &SsdShardedEmbedding,
        indices: &[i64],
    ) -> Result<MlxArray, MlxError> {
        let head_dim = self.head_dim;
        let row_bytes = head_dim * std::mem::size_of::<f32>();

        let mut unique_rows: Vec<u64> = Vec::with_capacity(indices.len());
        let mut row_to_pos: HashMap<u64, usize> = HashMap::with_capacity(indices.len());
        let mut inverse_pos: Vec<usize> = Vec::with_capacity(indices.len());
        for &raw_idx in indices {
            if raw_idx < 0 || (raw_idx as usize) >= ssd.total_rows() {
                return Err(MlxError::InvalidArg(format!(
                    "Safetensors PLE row index {raw_idx} out of bounds (total_rows={})",
                    ssd.total_rows()
                )));
            }
            let r = raw_idx as u64;
            let pos = match row_to_pos.get(&r) {
                Some(&p) => p,
                None => {
                    let p = unique_rows.len();
                    unique_rows.push(r);
                    row_to_pos.insert(r, p);
                    p
                }
            };
            inverse_pos.push(pos);
        }

        let unique_count = unique_rows.len();
        let mut unique_f32 = vec![0.0f32; unique_count * head_dim];
        let mut miss_positions: Vec<usize> = Vec::new();
        let mut miss_ids: Vec<i64> = Vec::new();
        {
            let mut st = self.state.lock();
            let mut local_hits = 0u64;
            let mut local_misses = 0u64;
            for (pos, &row_idx) in unique_rows.iter().enumerate() {
                if let Some(cached) = st.get(row_idx)
                    && cached.len() == row_bytes
                {
                    let dst = &mut unique_f32[pos * head_dim..(pos + 1) * head_dim];
                    for (d, chunk) in dst.iter_mut().zip(cached.as_chunks::<4>().0.iter()) {
                        *d = f32::from_le_bytes(*chunk);
                    }
                    local_hits += 1;
                } else {
                    miss_positions.push(pos);
                    miss_ids.push(row_idx as i64);
                    local_misses += 1;
                }
            }
            self.hits.fetch_add(local_hits, Ordering::Relaxed);
            self.misses.fetch_add(local_misses, Ordering::Relaxed);
        }

        let mut preferred_dtype = Dtype::Float32;
        if !miss_ids.is_empty() {
            let fetched_arr = ssd.lookup_flat(&miss_ids)?;
            preferred_dtype = fetched_arr.dtype();
            let fetched_f32 = fetched_arr.astype(Dtype::Float32)?.to_vec_f32()?;
            let mut to_cache = Vec::with_capacity(miss_positions.len());
            for (i, &pos) in miss_positions.iter().enumerate() {
                let row = &fetched_f32[i * head_dim..(i + 1) * head_dim];
                unique_f32[pos * head_dim..(pos + 1) * head_dim].copy_from_slice(row);
                to_cache.push((unique_rows[pos], bytemuck::cast_slice(row).to_vec()));
            }
            self.insert_cached_rows(to_cache);
        }

        let mut out_f32 = vec![0.0f32; indices.len() * head_dim];
        for (i, &u_pos) in inverse_pos.iter().enumerate() {
            out_f32[i * head_dim..(i + 1) * head_dim]
                .copy_from_slice(&unique_f32[u_pos * head_dim..(u_pos + 1) * head_dim]);
        }
        let arr = MlxArray::from_slice_f32(&out_f32, &[indices.len() as i32, head_dim as i32])?;
        if preferred_dtype != Dtype::Float32 {
            arr.astype(preferred_dtype)
        } else {
            Ok(arr)
        }
    }
}

#[derive(Debug)]
pub enum NgramEmbeddingBackend {
    InRam(InRamShardedEmbedding),
    Ssd(SsdShardedEmbedding),
    RowCached(SsdPleRowCache),
}

impl NgramEmbeddingBackend {
    pub fn lookup_flat(&self, indices: &[i64]) -> Result<MlxArray, MlxError> {
        match self {
            Self::InRam(ram) => ram.lookup_flat(indices),
            Self::Ssd(ssd) => ssd.lookup_flat(indices),
            Self::RowCached(cache) => cache.lookup_flat(indices),
        }
    }

    pub fn prefetch_async(&self, indices: Vec<i64>) {
        match self {
            Self::InRam(_) => {}
            Self::Ssd(ssd) => ssd.prefetch_async(indices),
            Self::RowCached(cache) => cache.prefetch_async(indices),
        }
    }

    pub fn prefetch_stats(&self) -> (u64, u64) {
        match self {
            Self::InRam(_) => (0, 0),
            Self::Ssd(ssd) => ssd.prefetch_stats(),
            Self::RowCached(cache) => cache.prefetch_stats(),
        }
    }

    pub fn clear_row_cache(&self) {
        if let Self::RowCached(cache) = self {
            cache.clear();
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

/// GPU 16-head Resident PLE N-gram hashing + windowed multi-shard gather & **concat**
/// (`metal/base/ple_gpu_hash.metal` in `rumlx_mlx_base.metallib`).
///
/// Strictly hashes all `(ngram_size - 1) * heads_per_ngram` heads (16 heads for
/// `ngram_size = 3, heads_per_ngram = 8`) using checkpoint `layer_multipliers`,
/// `head_vocab_sizes`, `head_offsets`, and dedicated `ple_eos_token_id` (NEVER
/// hardcoded tokenizer EOS), producing:
/// - `row_indices [B, L, ngram_heads]` (`Int64`): 100% bit-identical to CPU [`compute_ngram_indices`]
/// - `embeddings [B, L, ngram_heads * head_dim]`: per-head gathered & concatenated
///   (`16 * 128 = 2048` for Qwen4-35B, `16 * 160 = 2560` for Flash-Next)
/// - `next_history [B, ngram_size - 1]` (`Int64`): updated GPU context with zero CPU sync.
#[allow(clippy::too_many_arguments)]
pub fn gpu_hash_and_gather_16head(
    prev_history: &MlxArray,
    input_ids: &MlxArray,
    layer_multipliers: &MlxArray,
    head_vocab_sizes: &MlxArray,
    head_offsets: &MlxArray,
    ngram_size: usize,
    heads_per_ngram: usize,
    ple_eos_token_id: i64,
    table: &InRamShardedEmbedding,
) -> Result<PleGpuGatherOutput, MlxError> {
    let prev_sh = prev_history.shape();
    let ids_sh = input_ids.shape();
    let ctx_len = ngram_size.saturating_sub(1);
    let ngram_heads = ctx_len * heads_per_ngram;
    if prev_sh.len() != 2 || ids_sh.len() != 2 || prev_sh[0] != ids_sh[0] || prev_sh[1] as usize != ctx_len {
        return Err(MlxError::ShapeMismatch(format!(
            "gpu_hash_and_gather_16head expects prev_history=[B,{ctx_len}] and input_ids=[B,L], got prev={prev_sh:?}, ids={ids_sh:?}"
        )));
    }
    let batch = ids_sh[0] as usize;
    let seq_len = ids_sh[1] as usize;
    if !(2..=8).contains(&ngram_size) || heads_per_ngram == 0 {
        return Err(MlxError::InvalidArg(format!(
            "gpu_hash_and_gather_16head invalid ngram_size={ngram_size}, heads_per_ngram={heads_per_ngram}"
        )));
    }

    let prev_i64 = if prev_history.dtype() == Dtype::Int64 {
        prev_history.clone()
    } else {
        prev_history.astype(Dtype::Int64)?
    };
    let ids_c = match input_ids.dtype() {
        Dtype::Int64 | Dtype::Int32 => input_ids.clone(),
        _ => input_ids.astype(Dtype::Int64)?,
    };
    let mults_i64 = if layer_multipliers.dtype() == Dtype::Int64 {
        layer_multipliers.clone()
    } else {
        layer_multipliers.astype(Dtype::Int64)?
    };
    let sizes_i64 = if head_vocab_sizes.dtype() == Dtype::Int64 {
        head_vocab_sizes.clone()
    } else {
        head_vocab_sizes.astype(Dtype::Int64)?
    };
    let offs_i64 = if head_offsets.dtype() == Dtype::Int64 {
        head_offsets.clone()
    } else {
        head_offsets.astype(Dtype::Int64)?
    };

    if metal_is_available() && !table.shards.is_empty() && batch > 0 && seq_len > 0 {
        let shard_offsets_i64: Vec<i64> = table.shard_offsets.iter().map(|&o| o as i64).collect();
        let (has_weight_scale, w_scale_f32) = match &table.weight_scale {
            Some(s) => (true, s.astype(Dtype::Float32)?.reshape(&[1])?),
            None => (false, MlxArray::from_slice_f32(&[1.0], &[1])?),
        };

        // Check uniform Dense layout
        let all_dense = match &table.shards[0] {
            InRamShard::Dense { weight }
                if matches!(weight.dtype(), Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32) =>
            {
                let dt = weight.dtype();
                table
                    .shards
                    .iter()
                    .all(|s| matches!(s, InRamShard::Dense { weight: w } if w.dtype() == dt))
            }
            _ => false,
        };
        if all_dense {
            let weights: Vec<&MlxArray> = table
                .shards
                .iter()
                .map(|s| match s {
                    InRamShard::Dense { weight } => weight,
                    _ => unreachable!(),
                })
                .collect();
            let ple_view = kernels::PleShardedTableView {
                layer_multipliers: &mults_i64,
                head_vocab_sizes: &sizes_i64,
                head_offsets: &offs_i64,
                weight_scale: &w_scale_f32,
                shard_weights: &weights,
                shard_scales: None,
                shard_biases: None,
                shard_offsets: &shard_offsets_i64,
                ngram_size: ngram_size as i32,
                heads_per_ngram: heads_per_ngram as i32,
                head_dim: table.head_dim as i32,
                ple_eos_token_id,
                bits: 0,
                group_size: 0,
                has_biases: false,
                has_weight_scale,
            };
            let (mut embeddings, row_indices, next_history) =
                kernels::ple_hash_gather_16head(&ple_view, &prev_i64, &ids_c)?;
            if let Some(sc) = &table.weight_scale
                && embeddings.dtype() != sc.dtype()
            {
                embeddings = embeddings.astype(sc.dtype())?;
            }
            PLE_GPU_HASH_GATHER_DISPATCH_COUNT.with(|c| c.set(c.get() + 1));
            return Ok(PleGpuGatherOutput {
                embeddings,
                row_indices,
                next_history,
            });
        }

        // Check uniform AffineQuantized layout (`bits in {2,3,4,5,6,8}`, `group_size in {32,64,128}`)
        if let InRamShard::AffineQuantized {
            scales: first_sc,
            biases: first_bi,
            bits,
            group_size,
            mode,
            ..
        } = &table.shards[0]
            && *mode == QuantMode::Affine
            && matches!(*bits, 2 | 3 | 4 | 5 | 6 | 8)
            && matches!(*group_size, 32 | 64 | 128)
            && matches!(
                first_sc.dtype(),
                Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32
            )
        {
            let sc_dt = first_sc.dtype();
            let has_biases = first_bi.is_some();
            let all_quant = table.shards.iter().all(|s| {
                matches!(
                    s,
                    InRamShard::AffineQuantized {
                        scales,
                        biases,
                        bits: b,
                        group_size: gs,
                        mode: m,
                        ..
                    } if *b == *bits
                        && *gs == *group_size
                        && *m == QuantMode::Affine
                        && scales.dtype() == sc_dt
                        && biases.is_some() == has_biases
                )
            });
            if all_quant {
                let mut weights = Vec::with_capacity(table.shards.len());
                let mut scales = Vec::with_capacity(table.shards.len());
                let mut biases = Vec::with_capacity(table.shards.len());
                for s in &table.shards {
                    if let InRamShard::AffineQuantized {
                        weight: w,
                        scales: sc,
                        biases: bi,
                        ..
                    } = s
                    {
                        weights.push(w);
                        scales.push(sc);
                        biases.push(bi.as_ref().unwrap_or(sc));
                    }
                }
                let ple_view = kernels::PleShardedTableView {
                    layer_multipliers: &mults_i64,
                    head_vocab_sizes: &sizes_i64,
                    head_offsets: &offs_i64,
                    weight_scale: &w_scale_f32,
                    shard_weights: &weights,
                    shard_scales: Some(&scales),
                    shard_biases: Some(&biases),
                    shard_offsets: &shard_offsets_i64,
                    ngram_size: ngram_size as i32,
                    heads_per_ngram: heads_per_ngram as i32,
                    head_dim: table.head_dim as i32,
                    ple_eos_token_id,
                    bits: *bits,
                    group_size: *group_size,
                    has_biases,
                    has_weight_scale,
                };
                let (mut embeddings, row_indices, next_history) =
                    kernels::ple_hash_gather_16head(&ple_view, &prev_i64, &ids_c)?;
                if let Some(sc) = &table.weight_scale
                    && embeddings.dtype() != sc.dtype()
                {
                    embeddings = embeddings.astype(sc.dtype())?;
                }
                PLE_GPU_HASH_GATHER_DISPATCH_COUNT.with(|c| c.set(c.get() + 1));
                return Ok(PleGpuGatherOutput {
                    embeddings,
                    row_indices,
                    next_history,
                });
            }
        }
    }

    // Reference CPU fallback (heterogeneous shards or non-Metal)
    let prev_vec = prev_i64.to_vec_i64()?;
    let ids_vec = ids_c.astype(Dtype::Int64)?.to_vec_i64()?;
    let mults_vec = mults_i64.to_vec_i64()?;
    let sizes_vec = sizes_i64.to_vec_i64()?;
    let offs_vec = offs_i64.to_vec_i64()?;

    let hist_len = ctx_len + seq_len;
    let mut full_hist = Vec::with_capacity(batch * hist_len);
    let mut next_vec = Vec::with_capacity(batch * ctx_len);
    for b in 0..batch {
        let start = full_hist.len();
        full_hist.extend_from_slice(&prev_vec[b * ctx_len..(b + 1) * ctx_len]);
        full_hist.extend_from_slice(&ids_vec[b * seq_len..(b + 1) * seq_len]);
        next_vec.extend_from_slice(&full_hist[start + hist_len - ctx_len..start + hist_len]);
    }
    let rows = compute_ngram_indices(
        &full_hist,
        batch,
        hist_len,
        seq_len,
        ngram_size,
        heads_per_ngram,
        ple_eos_token_id,
        &mults_vec,
        &sizes_vec,
        &offs_vec,
    );
    let embeddings = table.lookup_flat(&rows)?.reshape(&[
        batch as i32,
        seq_len as i32,
        (ngram_heads * table.head_dim) as i32,
    ])?;
    let row_indices =
        MlxArray::from_slice_i64(&rows, &[batch as i32, seq_len as i32, ngram_heads as i32])?;
    let next_history = MlxArray::from_slice_i64(&next_vec, &[batch as i32, ctx_len as i32])?;
    Ok(PleGpuGatherOutput {
        embeddings,
        row_indices,
        next_history,
    })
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
    /// Pre-uploaded GPU hash parameter arrays (`Int64`, zero per-step upload).
    gpu_layer_multipliers: MlxArray,
    gpu_head_vocab_sizes: MlxArray,
    gpu_head_offsets: MlxArray,
    pub backend: NgramEmbeddingBackend,
    pub key_proj: MaybeQuantizedLinear,
    pub value_proj: MaybeQuantizedLinear,
    pub norm_key: RmsNorm,
    pub norm_query: RmsNorm,
    pub norm_conv: RmsNorm,
    /// Normalized depthwise conv1d weight `[hc_hidden_size, kernel_size]`.
    pub conv1d_weight: MlxArray,
    /// Native MLX NLC depthwise conv1d weight `[hc_hidden_size, kernel_size, 1]`.
    conv1d_weight_nlc: MlxArray,
}

impl Qwen4PleLayer {
    /// Returns `true` when this PLE layer's n-gram shards are resident in GPU/RAM.
    #[inline]
    pub fn is_resident(&self) -> bool {
        matches!(self.backend, NgramEmbeddingBackend::InRam(_))
    }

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
        let gpu_layer_multipliers =
            MlxArray::from_slice_i64(&layer_multipliers, &[layer_multipliers.len() as i32])?;
        let gpu_head_vocab_sizes =
            MlxArray::from_slice_i64(&head_vocab_sizes, &[head_vocab_sizes.len() as i32])?;
        let gpu_head_offsets =
            MlxArray::from_slice_i64(&head_offsets, &[head_offsets.len() as i32])?;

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
        let conv1d_weight_nlc = conv1d_weight.reshape(&[hc_dim, k, 1])?;

        Ok(Self {
            config,
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            gpu_layer_multipliers,
            gpu_head_vocab_sizes,
            gpu_head_offsets,
            backend: NgramEmbeddingBackend::InRam(ram),
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d_weight,
            conv1d_weight_nlc,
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
                        rumlx_mlx::LinearWeightKind::OqhV1 { .. }
                        | rumlx_mlx::LinearWeightKind::Trellis { .. } => {
                            return Err(MlxError::Safetensors(format!(
                                "PLE in-RAM shard '{base}' cannot use oQh/Trellis carrier"
                            )));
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
            ResolvedPleMode::Ssd => {
                let ssd = SsdShardedEmbedding::open(
                    loader,
                    ple_prefix,
                    &shard_sizes,
                    config.head_dim(),
                )?;
                NgramEmbeddingBackend::RowCached(SsdPleRowCache::from_safetensors(
                    ssd,
                    PLE_ROW_CACHE_MAX_BYTES,
                ))
            }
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
        let conv1d_weight_nlc = conv1d_weight.reshape(&[
            config.hc_hidden_size() as i32,
            config.conv_kernel_size as i32,
            1,
        ])?;

        let gpu_layer_multipliers =
            MlxArray::from_slice_i64(&layer_multipliers, &[layer_multipliers.len() as i32])?;
        let gpu_head_vocab_sizes =
            MlxArray::from_slice_i64(&head_vocab_sizes, &[head_vocab_sizes.len() as i32])?;
        let gpu_head_offsets =
            MlxArray::from_slice_i64(&head_offsets, &[head_offsets.len() as i32])?;

        Ok(Self {
            config,
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            gpu_layer_multipliers,
            gpu_head_vocab_sizes,
            gpu_head_offsets,
            backend,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d_weight,
            conv1d_weight_nlc,
        })
    }

    /// Loads `blk.{layer_idx}.ple_*` and `per_layer_token_embd.weight` from a native GGUF
    /// archive (`qwen4exp` format), using 1-centered RMSNorms (`zero_centered_unshifted = false`)
    /// and a byte-capped [`SsdPleRowCache`] (`<= 237 MiB`).
    pub fn load_from_gguf(
        archive: &GgufArchive,
        layer_idx: usize,
        config: PleConfig,
        row_cache_max_bytes: usize,
    ) -> Result<Self, MlxError> {
        config.validate()?;
        let (default_sizes, default_offsets, _, _, _) = config.table_layout()?;
        let default_mults = build_layer_multipliers(
            config.unigram_vocab_size,
            config.ngram_size,
            config.ple_layer_index,
            config.seed,
        );

        let idx = archive.index();
        let arch = idx.architecture().unwrap_or("qwen4exp");
        let get_i64_vec = |suffix: &str, fallback: Vec<i64>| -> Vec<i64> {
            let key = format!("{arch}.ple.{suffix}");
            idx.get_i64_array(&key)
                .or_else(|| {
                    idx.get_u64_array(&key)
                        .map(|v| v.into_iter().map(|x| x as i64).collect())
                })
                .filter(|v| !v.is_empty())
                .unwrap_or(fallback)
        };

        let layer_multipliers = get_i64_vec("layer_multipliers", default_mults);
        let head_vocab_sizes = get_i64_vec("head_vocab_sizes", default_sizes);
        let head_offsets = get_i64_vec("head_offsets", default_offsets);

        let handle = archive.open_ssd_streaming_rows("per_layer_token_embd.weight")?;
        if handle.row_dim as usize != config.head_dim() {
            return Err(MlxError::ShapeMismatch(format!(
                "GGUF per_layer_token_embd row_dim {} != expected head_dim {}",
                handle.row_dim,
                config.head_dim()
            )));
        }
        let backend = NgramEmbeddingBackend::RowCached(SsdPleRowCache::from_gguf(
            handle,
            row_cache_max_bytes,
        ));

        let load_gguf_proj = |name: &str| -> Result<MaybeQuantizedLinear, MlxError> {
            let info = idx.tensor(name).ok_or_else(|| {
                MlxError::InvalidArg(format!("GGUF PLE projection missing: `{name}`"))
            })?;
            match rumlx_mlx::gguf::classify_tensor(info) {
                GgufTensorClass::MdggPlanar
                    if info.dims.len() == 2
                        && (info.dims[1] as usize).is_multiple_of(64)
                        && GgufQuantFormat::from_ggml_type(info.ggml_type, info.dims[0] as usize)
                            .is_ok() =>
                {
                    Ok(MaybeQuantizedLinear::Gguf(archive.load_mdgg_linear(name)?))
                }
                GgufTensorClass::SmallQuantDequant => {
                    let w = archive.load_small_quant_dequant(name, Dtype::BFloat16)?;
                    Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(w, None)))
                }
                _ => {
                    let w = archive.load_native_float(name)?;
                    Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(w, None)))
                }
            }
        };

        let prefix = format!("blk.{layer_idx}");
        let key_proj = load_gguf_proj(&format!("{prefix}.ple_key.weight"))?;
        let value_proj = load_gguf_proj(&format!("{prefix}.ple_value.weight"))?;

        // GGUF qwen4exp RMSNorm weights are 1-centered (never apply +1 shift!).
        let norm_cfg = RmsNormConfig {
            eps: config.rms_norm_eps,
            zero_centered_unshifted: false,
            group_size: Some(config.hidden_size),
            compute_f32: true,
        };
        let norm_key = RmsNorm::from_weight(
            archive.load_native_float(&format!("{prefix}.ple_norm_key.weight"))?,
            norm_cfg,
        )?;
        let norm_query = RmsNorm::from_weight(
            archive.load_native_float(&format!("{prefix}.ple_norm_query.weight"))?,
            norm_cfg,
        )?;
        let norm_conv = RmsNorm::from_weight(
            archive.load_native_float(&format!("{prefix}.ple_norm_conv.weight"))?,
            norm_cfg,
        )?;

        let conv1d_weight = normalize_conv1d_weight(
            archive.load_native_float(&format!("{prefix}.ple_conv1d.weight"))?,
            config.hc_hidden_size() as i32,
            config.conv_kernel_size as i32,
        )?;
        let conv1d_weight_nlc = conv1d_weight.reshape(&[
            config.hc_hidden_size() as i32,
            config.conv_kernel_size as i32,
            1,
        ])?;

        let gpu_layer_multipliers =
            MlxArray::from_slice_i64(&layer_multipliers, &[layer_multipliers.len() as i32])?;
        let gpu_head_vocab_sizes =
            MlxArray::from_slice_i64(&head_vocab_sizes, &[head_vocab_sizes.len() as i32])?;
        let gpu_head_offsets =
            MlxArray::from_slice_i64(&head_offsets, &[head_offsets.len() as i32])?;

        Ok(Self {
            config,
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            gpu_layer_multipliers,
            gpu_head_vocab_sizes,
            gpu_head_offsets,
            backend,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d_weight,
            conv1d_weight_nlc,
        })
    }

    /// Clears the 237 MiB SSD PLE LRU row cache (no-op for resident tables).
    pub fn clear_row_cache(&self) {
        self.backend.clear_row_cache();
    }

    /// Triggers background SSD PLE lookahead prefetch for the upcoming chunk `next_host_ids`
    /// given the `context_len` trailing tokens preceding it (`prev_context`).
    /// No-op when PLE is backed by RAM.
    pub fn prefetch_next_chunk(
        &self,
        prev_context: &[i64],
        batch: usize,
        next_host_ids: &[i64],
    ) {
        if !matches!(
            self.backend,
            NgramEmbeddingBackend::Ssd(_) | NgramEmbeddingBackend::RowCached(_)
        ) || next_host_ids.is_empty()
        {
            return;
        }
        let ctx_len = self.config.context_len();
        let seq_len = next_host_ids.len() / batch.max(1);
        if seq_len == 0 || prev_context.len() != batch * ctx_len {
            return;
        }
        let hist_len = ctx_len + seq_len;
        let mut token_history = Vec::with_capacity(batch * hist_len);
        for b in 0..batch {
            token_history.extend_from_slice(&prev_context[b * ctx_len..(b + 1) * ctx_len]);
            token_history.extend_from_slice(&next_host_ids[b * seq_len..(b + 1) * seq_len]);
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
        self.backend.prefetch_async(ngram_indices);
    }

    /// Returns `true` when this PLE layer is backed by resident RAM/GPU shards
    /// (`InRam`), enabling zero-CPU-sync GPU hashing & gathering during draft→verify.
    pub fn is_gpu_resident(&self) -> bool {
        matches!(self.backend, NgramEmbeddingBackend::InRam(_))
    }

    /// Returns `(prefetch_hits, prefetch_misses)` for SSD-backed PLE lookups.
    pub fn prefetch_stats(&self) -> (u64, u64) {
        self.backend.prefetch_stats()
    }

    fn previous_context(&self, batch: usize, cache: Option<&PleCache>) -> Result<Vec<i64>, MlxError> {
        let ctx_len = self.config.context_len();
        if let Some(c) = cache {
            if let Some(hist) = &c.token_history
                && c.batch_size == batch
                && hist.len() == batch * ctx_len
            {
                return Ok(hist.clone());
            }
            if let Some(gpu_hist) = &c.gpu_token_history
                && gpu_hist.ndim() == 2
                && gpu_hist.dim(0) as usize == batch
                && gpu_hist.dim(1) as usize == ctx_len
            {
                let v = gpu_hist.astype(Dtype::Int64)?.to_vec_i64()?;
                if v.len() == batch * ctx_len {
                    return Ok(v);
                }
            }
        }
        Ok(vec![self.config.eos_token_id; batch * ctx_len])
    }

    fn previous_gpu_context(
        &self,
        batch: usize,
        cache: Option<&PleCache>,
    ) -> Result<MlxArray, MlxError> {
        let ctx_len = self.config.context_len();
        if let Some(c) = cache {
            if let Some(gpu_hist) = &c.gpu_token_history
                && gpu_hist.ndim() == 2
                && gpu_hist.dim(0) as usize == batch
                && gpu_hist.dim(1) as usize == ctx_len
            {
                return Ok(gpu_hist.clone());
            }
            if let Some(host_hist) = &c.token_history
                && c.batch_size == batch
                && host_hist.len() == batch * ctx_len
            {
                return MlxArray::from_slice_i64(host_hist, &[batch as i32, ctx_len as i32]);
            }
        }
        let fill = vec![self.config.eos_token_id; batch * ctx_len];
        MlxArray::from_slice_i64(&fill, &[batch as i32, ctx_len as i32])
    }

    /// Runs the shared post-embedding PLE projection, signed-sqrt gating, and dilated conv1d.
    fn finish_ple_from_embeddings(
        &self,
        hidden_states: &MlxArray,
        embeddings: &MlxArray,
        cache: Option<&mut PleCache>,
    ) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
        let shape = hidden_states.shape();
        let batch = shape[0];
        let seq_len = shape[1];
        let hc_count = self.config.hc_count as i32;
        let hidden_size = self.config.hidden_size as i32;

        // Grouped key + value projections via carrier-safe `MaybeQuantizedLinear::grouped_forward`
        let mut proj_outs =
            MaybeQuantizedLinear::grouped_forward(&[&self.key_proj, &self.value_proj], embeddings)?;
        let values = proj_outs.pop().unwrap(); // [B, L, H]
        let keys_flat = proj_outs.pop().unwrap();
        let keys = self
            .norm_key
            .forward(&keys_flat)?
            .reshape(&[batch, seq_len, hc_count, hidden_size])?;
        let queries = self
            .norm_query
            .forward(hidden_states)?
            .reshape(&[batch, seq_len, hc_count, hidden_size])?;

        // Per-stream signed-sqrt sigmoid gate (shapeless-compiled MLX subgraph, P0-6)
        let inv_sqrt_h = MlxArray::from_f32((self.config.hidden_size as f32).sqrt().recip());
        let values_exp = values.expand_dims(2)?; // [B, L, 1, H]
        let gated_values = compiled_ple_signed_sqrt_gate_fn()?
            .call_one(&[&keys, &queries, &values_exp, &inv_sqrt_h])?
            .reshape(&shape)?;

        // Normalize gated values + dilated causal conv1d (dilation = 3, K = 4) + SiLU
        let normed = self.norm_conv.forward(&gated_values)?;
        let (conv_out, prev_conv_state) = self.short_conv(&normed, cache)?;
        let delta = gated_values.add(&conv_out)?;
        Ok((delta, prev_conv_state, normed))
    }

    /// Computes PLE residual delta `[B, L, hc_count * hidden_size]` directly from GPU-resident
    /// `gpu_ids: [B, L]` (`Int32` or `Int64`) with **ZERO CPU synchronization** when backed by
    /// resident `InRam` shards (eliminating draft->verify host stalls!).
    ///
    /// Falls back cleanly to `forward_with_host_ids` for SSD-offloaded PLE tables.
    pub fn forward_with_gpu_ids(
        &self,
        hidden_states: &MlxArray,
        gpu_ids: &MlxArray,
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
        let ids_2d = if gpu_ids.ndim() == 2 {
            gpu_ids.clone()
        } else {
            gpu_ids.reshape(&[batch as i32, seq_len as i32])?
        };
        if ids_2d.dim(0) as usize != batch || ids_2d.dim(1) as usize != seq_len {
            return Err(MlxError::ShapeMismatch(format!(
                "PLE gpu_ids shape {:?} != [{batch}, {seq_len}]",
                ids_2d.shape()
            )));
        }

        let NgramEmbeddingBackend::InRam(ref ram) = self.backend else {
            // SSD backend requires host row indices for NVMe `pread`.
            let host_ids = ids_2d.astype(Dtype::Int64)?.to_vec_i64()?;
            return self.forward_with_host_ids(hidden_states, &host_ids, cache, target_verify);
        };

        let capture_spec = target_verify && seq_len > 1;
        if let Some(c) = cache.as_deref_mut() {
            c.speculative_snapshot = None;
        }

        let ctx_len = self.config.context_len();
        let prev_gpu = self.previous_gpu_context(batch, cache.as_deref())?;
        let gpu_out = gpu_hash_and_gather_16head(
            &prev_gpu,
            &ids_2d,
            &self.gpu_layer_multipliers,
            &self.gpu_head_vocab_sizes,
            &self.gpu_head_offsets,
            self.config.ngram_size,
            self.config.heads_per_ngram,
            self.config.eos_token_id,
            ram,
        )?;

        if let Some(c) = cache.as_deref_mut() {
            c.gpu_token_history = Some(gpu_out.next_history);
            // Clear stale host history so any future snapshot lazily reads the up-to-date GPU history.
            c.token_history = None;
            c.batch_size = batch;
            c.eos_token_id = Some(self.config.eos_token_id);
        }

        let embeddings = if gpu_out.embeddings.dtype() == hidden_states.dtype() {
            gpu_out.embeddings
        } else {
            gpu_out.embeddings.astype(hidden_states.dtype())?
        };

        let (delta, prev_conv_state, normed) =
            self.finish_ple_from_embeddings(hidden_states, &embeddings, cache.as_deref_mut())?;

        if capture_spec
            && let Some(c) = cache
        {
            let ids_i64 = if ids_2d.dtype() == Dtype::Int64 {
                ids_2d
            } else {
                ids_2d.astype(Dtype::Int64)?
            };
            c.speculative_snapshot = Some(PleSpeculativeSnapshot {
                history: Vec::new(),
                input_ids: Vec::new(),
                gpu_history: Some(prev_gpu),
                gpu_input_ids: Some(ids_i64),
                batch,
                context_len: ctx_len,
                window: seq_len,
                conv_state: prev_conv_state,
                conv_inputs: normed,
            });
        }

        Ok(delta)
    }

    fn short_conv(
        &self,
        x: &MlxArray,
        cache: Option<&mut PleCache>,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let batch = x.dim(0);
        let channels = x.dim(2);
        let state_len = self.config.short_conv_state_len() as i32;
        let dilation = self.config.conv_dilation() as i32;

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

        // Single native MLX dilated depthwise NLC conv1d (`groups = channels`, `dilation = 3`),
        // eliminating the 4-tap slice+mul+add F32 loop (P1-4)!
        let orig_dtype = x.dtype();
        let w_dtype = self.conv1d_weight_nlc.dtype();
        let conv_in_c = if conv_input.dtype() == w_dtype {
            conv_input
        } else {
            conv_input.astype(w_dtype)?
        };
        let raw_conv = ops::conv1d(
            &conv_in_c,
            &self.conv1d_weight_nlc,
            1,
            0,
            dilation,
            channels,
        )?;
        let conv_out = ops::silu(&raw_conv)?;
        let conv_out = if conv_out.dtype() == orig_dtype {
            conv_out
        } else {
            conv_out.astype(orig_dtype)?
        };
        Ok((conv_out, prev_state))
    }

    /// Computes PLE residual delta `[B, L, hc_count * hidden_size]` to add to `hidden_states`.
    ///
    /// For resident (`InRam`) PLE tables on GPU, routes through the compiled Metal 3.2
    /// [`gpu_hash_and_gather_16head`] kernel while maintaining host history parity.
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

        let capture_spec = target_verify && seq_len > 1;
        if let Some(c) = cache.as_deref_mut() {
            c.speculative_snapshot = None;
        }

        let ctx_len = self.config.context_len();
        let (embeddings, prev_ctx_snap, prev_gpu_snap, ids_gpu_snap) =
            if let NgramEmbeddingBackend::InRam(ref ram) = self.backend
                && metal_is_available()
            {
                let prev_gpu = self.previous_gpu_context(batch, cache.as_deref())?;
                let ids_gpu =
                    MlxArray::from_slice_i64(host_ids, &[batch as i32, seq_len as i32])?;
                let gpu_out = gpu_hash_and_gather_16head(
                    &prev_gpu,
                    &ids_gpu,
                    &self.gpu_layer_multipliers,
                    &self.gpu_head_vocab_sizes,
                    &self.gpu_head_offsets,
                    self.config.ngram_size,
                    self.config.heads_per_ngram,
                    self.config.eos_token_id,
                    ram,
                )?;
                let existing_host_ctx = cache.as_deref().and_then(|c| {
                    if c.batch_size == batch {
                        c.token_history
                            .as_ref()
                            .filter(|h| h.len() == batch * ctx_len)
                            .cloned()
                    } else {
                        None
                    }
                });
                let next_host_ctx = if let Some(ref prev_h) = existing_host_ctx {
                    let hist_len = ctx_len + seq_len;
                    let mut next = Vec::with_capacity(batch * ctx_len);
                    for b in 0..batch {
                        let mut row = Vec::with_capacity(hist_len);
                        row.extend_from_slice(&prev_h[b * ctx_len..(b + 1) * ctx_len]);
                        row.extend_from_slice(&host_ids[b * seq_len..(b + 1) * seq_len]);
                        next.extend_from_slice(&row[hist_len - ctx_len..]);
                    }
                    Some(next)
                } else if seq_len >= ctx_len {
                    let mut next = Vec::with_capacity(batch * ctx_len);
                    for b in 0..batch {
                        let row = &host_ids[b * seq_len..(b + 1) * seq_len];
                        next.extend_from_slice(&row[seq_len - ctx_len..]);
                    }
                    Some(next)
                } else {
                    None
                };
                if let Some(c) = cache.as_deref_mut() {
                    c.token_history = next_host_ctx;
                    c.gpu_token_history = Some(gpu_out.next_history);
                    c.batch_size = batch;
                    c.eos_token_id = Some(self.config.eos_token_id);
                }
                let emb = if gpu_out.embeddings.dtype() == hidden_states.dtype() {
                    gpu_out.embeddings
                } else {
                    gpu_out.embeddings.astype(hidden_states.dtype())?
                };
                (emb, existing_host_ctx.unwrap_or_default(), Some(prev_gpu), Some(ids_gpu))
            } else {
                let prev_ctx = self.previous_context(batch, cache.as_deref())?;
                let hist_len = ctx_len + seq_len;
                let mut token_history = Vec::with_capacity(batch * hist_len);
                for b in 0..batch {
                    token_history.extend_from_slice(&prev_ctx[b * ctx_len..(b + 1) * ctx_len]);
                    token_history.extend_from_slice(&host_ids[b * seq_len..(b + 1) * seq_len]);
                }

                let mut next_ctx = Vec::with_capacity(batch * ctx_len);
                for b in 0..batch {
                    let row = &token_history[b * hist_len..(b + 1) * hist_len];
                    next_ctx.extend_from_slice(&row[hist_len - ctx_len..]);
                }
                if let Some(c) = cache.as_deref_mut() {
                    c.token_history = Some(next_ctx);
                    c.gpu_token_history = None;
                    c.batch_size = batch;
                    c.eos_token_id = Some(self.config.eos_token_id);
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
                let emb = flat_embeds
                    .reshape(&[batch as i32, seq_len as i32, self.config.ple_embed_dim as i32])?
                    .astype(hidden_states.dtype())?;
                (emb, prev_ctx, None, None)
            };

        let (delta, prev_conv_state, normed) =
            self.finish_ple_from_embeddings(hidden_states, &embeddings, cache.as_deref_mut())?;

        if capture_spec
            && let Some(c) = cache
        {
            c.speculative_snapshot = Some(PleSpeculativeSnapshot {
                history: prev_ctx_snap,
                input_ids: host_ids.to_vec(),
                gpu_history: prev_gpu_snap,
                gpu_input_ids: ids_gpu_snap,
                batch,
                context_len: ctx_len,
                window: seq_len,
                conv_state: prev_conv_state,
                conv_inputs: normed,
            });
        }

        Ok(delta)
    }

    /// Executes PLE over a [`VerifyTree`] with exact ancestor-chain backtracking:
    /// - 3-gram hashing walks each row's `parent` chain back `1..ngram_size-1` steps
    ///   (falling back into pre-verify `token_history` and clamping at `ple_eos_token_id`).
    /// - Dilated depthwise causal `conv1d(K=4, dilation=3)` walks each row's `parent` chain
    ///   back `3, 6, 9` steps (falling back into pre-verify `conv_state` of length 9).
    /// - Never pollutes committed `cache.token_history` or `cache.conv_state` with sibling
    ///   branches; captures [`PleSpeculativeSnapshot`] for [`PleCache::commit_accepted_path`].
    pub fn forward_with_verify_tree(
        &self,
        hidden_states: &MlxArray,
        host_ids: &[i64],
        mut cache: Option<&mut PleCache>,
        tree: &VerifyTree,
    ) -> Result<MlxArray, MlxError> {
        let shape = hidden_states.shape();
        if shape.len() != 3 || shape[2] as usize != self.config.hc_hidden_size() {
            return Err(MlxError::ShapeMismatch(format!(
                "PLE tree forward expects hidden_states [B, L, {}], got {shape:?}",
                self.config.hc_hidden_size()
            )));
        }
        let batch = shape[0] as usize;
        let seq_len = shape[1] as usize;
        tree.validate(seq_len)?;
        if tree.is_linear_chain() {
            return self.forward_with_host_ids(hidden_states, host_ids, cache, true);
        }
        if host_ids.len() != batch * seq_len {
            return Err(MlxError::ShapeMismatch(format!(
                "PLE tree host_ids len ({}) != B*L ({})",
                host_ids.len(),
                batch * seq_len
            )));
        }

        if let Some(c) = cache.as_deref_mut() {
            c.speculative_snapshot = None;
        }

        let ctx_len = self.config.context_len();
        let prev_ctx = self.previous_context(batch, cache.as_deref())?;
        let prev_gpu = self.previous_gpu_context(batch, cache.as_deref())?;
        let ids_gpu = MlxArray::from_slice_i64(host_ids, &[batch as i32, seq_len as i32])?;

        // Build ancestor chains once for all tree rows
        let mut chains: Vec<Vec<usize>> = Vec::with_capacity(seq_len);
        for r in 0..seq_len {
            let mut chain = Vec::new();
            let mut cur = r as i32;
            while cur >= 0 {
                chain.push(cur as usize);
                cur = tree.parent[cur as usize];
            }
            chain.reverse();
            chains.push(chain);
        }

        // 1. Exact tree 3-gram hashing along `parent` chains (zero sibling pollution)
        let ngram_size = self.config.ngram_size;
        let hpn = self.config.heads_per_ngram;
        let ngram_heads = self.config.ngram_heads();
        let eos = self.config.eos_token_id;
        let mut flat_indices = vec![0i64; batch * seq_len * ngram_heads];
        for b in 0..batch {
            let prev_row = &prev_ctx[b * ctx_len..(b + 1) * ctx_len];
            let ids_row = &host_ids[b * seq_len..(b + 1) * seq_len];
            for (r, chain) in chains.iter().enumerate() {
                let d = chain.len() - 1;
                let mut shifted = vec![eos; ngram_size];
                shifted[0] = ids_row[chain[d]];
                let mut hit_eos = false;
                for (s, slot) in shifted.iter_mut().enumerate().skip(1) {
                    let tok = if s <= d {
                        ids_row[chain[d - s]]
                    } else {
                        let back_in_prev = s - d;
                        if back_in_prev <= ctx_len {
                            prev_row[ctx_len - back_in_prev]
                        } else {
                            eos
                        }
                    };
                    if tok == eos {
                        hit_eos = true;
                    }
                    *slot = if hit_eos { eos } else { tok };
                }

                let dst_base = (b * seq_len + r) * ngram_heads;
                let mut mixed_u = (shifted[0] as u64).wrapping_mul(self.layer_multipliers[0] as u64);
                for ngram in 2..=ngram_size {
                    mixed_u ^= (shifted[ngram - 1] as u64)
                        .wrapping_mul(self.layer_multipliers[ngram - 1] as u64);
                    let mixed = mixed_u as i64;
                    let start_h = (ngram - 2) * hpn;
                    for i in 0..hpn {
                        let h = start_h + i;
                        let v = self.head_vocab_sizes[h];
                        let rem = mixed.rem_euclid(v);
                        flat_indices[dst_base + h] = rem + self.head_offsets[h];
                    }
                }
            }
        }

        let flat_embeds = self.backend.lookup_flat(&flat_indices)?;
        let embeddings = flat_embeds
            .reshape(&[batch as i32, seq_len as i32, self.config.ple_embed_dim as i32])?
            .astype(hidden_states.dtype())?;

        // 2. Shared key/value projection + signed-sqrt gating + norm_conv
        let b_i32 = batch as i32;
        let l_i32 = seq_len as i32;
        let hc_count = self.config.hc_count as i32;
        let hidden_size = self.config.hidden_size as i32;
        let mut proj_outs =
            MaybeQuantizedLinear::grouped_forward(&[&self.key_proj, &self.value_proj], &embeddings)?;
        let values = proj_outs.pop().unwrap();
        let keys_flat = proj_outs.pop().unwrap();
        let keys = self
            .norm_key
            .forward(&keys_flat)?
            .reshape(&[b_i32, l_i32, hc_count, hidden_size])?;
        let queries = self
            .norm_query
            .forward(hidden_states)?
            .reshape(&[b_i32, l_i32, hc_count, hidden_size])?;
        let inv_sqrt_h = MlxArray::from_f32((self.config.hidden_size as f32).sqrt().recip());
        let values_exp = values.expand_dims(2)?;
        let gated_values = compiled_ple_signed_sqrt_gate_fn()?
            .call_one(&[&keys, &queries, &values_exp, &inv_sqrt_h])?
            .reshape(&shape)?;
        let normed = self.norm_conv.forward(&gated_values)?;

        // 3. Exact tree dilated depthwise causal conv1d (`K = 4, dilation = 3`, steps back `9, 6, 3, 0`)
        //    along `parent` chains without mutating committed `cache.conv_state`!
        let channels = normed.dim(2);
        let k_sz = self.config.conv_kernel_size;
        let dilation = self.config.conv_dilation();
        let state_len = self.config.short_conv_state_len() as i32;
        let prev_conv_state = match cache.as_deref().and_then(|c| c.conv_state.as_ref()) {
            Some(s) => s.clone(),
            None => MlxArray::zeros(&[b_i32, state_len, channels], normed.dtype())?,
        };
        let combined = if state_len > 0 {
            ops::concatenate(&[&prev_conv_state, &normed], 1)?
        } else {
            normed.clone()
        };
        let combined_f32 = combined.astype(Dtype::Float32)?;
        let w_f32 = self
            .conv1d_weight_nlc
            .reshape(&[channels, k_sz as i32])?
            .astype(Dtype::Float32)?;

        let mut tap_indices: Vec<Vec<i32>> = vec![Vec::with_capacity(seq_len); k_sz];
        for chain in &chains {
            let d = chain.len() - 1;
            for (k, tap_vec) in tap_indices.iter_mut().enumerate().take(k_sz) {
                let back = (k_sz - 1 - k) * dilation;
                let src_idx = if back <= d {
                    state_len + chain[d - back] as i32
                } else {
                    state_len - (back - d) as i32
                };
                tap_vec.push(src_idx);
            }
        }

        let mut conv_acc = MlxArray::zeros(&[b_i32, l_i32, channels], Dtype::Float32)?;
        for (k, idxs) in tap_indices.iter().enumerate() {
            let idx_arr = MlxArray::from_slice_i32(idxs, &[l_i32])?;
            let tap_vals = ops::take_axis(&combined_f32, &idx_arr, 1)?;
            let w_k = w_f32
                .slice_axis(1, k as i32, k as i32 + 1)?
                .reshape(&[1, 1, channels])?;
            conv_acc = conv_acc.add(&tap_vals.mul(&w_k)?)?;
        }
        let conv_out = ops::silu(&conv_acc)?.astype(normed.dtype())?;
        let delta = gated_values.add(&conv_out)?;

        // 4. Preserve pre-tree committed state and capture snapshot for `commit_accepted_path`
        if let Some(c) = cache {
            c.eos_token_id = Some(self.config.eos_token_id);
            c.speculative_snapshot = Some(PleSpeculativeSnapshot {
                history: prev_ctx,
                input_ids: host_ids.to_vec(),
                gpu_history: Some(prev_gpu),
                gpu_input_ids: Some(ids_gpu),
                batch,
                context_len: ctx_len,
                window: seq_len,
                conv_state: prev_conv_state,
                conv_inputs: normed,
            });
        }

        Ok(delta)
    }
}
