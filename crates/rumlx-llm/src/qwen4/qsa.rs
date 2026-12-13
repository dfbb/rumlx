//! Qwen Sparse Attention (QSA) and MQA Lightning Indexer (`Qwen4MoeTextAttention`).
//!
//! Wave B optimizations:
//! - Direct-index 2-launch Metal [`sparse_gqa_attention`] + fused [`qsa_indexer_score_topk`]
//!   (4-pass GPU Radix Top-K, zero `take_axis` KV gather copies, zero dense `[B,1,S,kv_len]` masks)
//! - 2-Pass fused quantized SDPA (`QuantizedKvCache::update_and_attend`) with optional asymmetric
//!   K/V bit-widths (`k_bits`, `v_bits`) and orthogonal RHT rotation — eliminating full-history
//!   BF16 dequantization on every decode step
//! - Geometric ratio-ladder growth (`ladder_capacity`) + `reserve_capacity` on KV & Indexer caches
//! - Vectorized `rope_pos_delta != 0` block RoPE and full `tail_mrope` snapshot preservation (P2-5)
//! - Batched `B > 1` decode support backed by [`rumlx_mlx::BatchKvCache`]
//! - Shapeless `CompiledFn` output gating.

use std::sync::OnceLock;

use rumlx_mlx::{
    BatchKvCache, CompiledFn, Dtype, KvCache, Linear, MaybeQuantizedLinear, MlxArray, MlxError,
    QsaPrepRope, QuantizedKvCache, RmsNorm, RmsNormConfig, SafetensorsLoader, VerifyTree, fast,
    ladder_capacity, ops, prep_qk_mrope_fused, qsa_indexer_score_topk, sparse_gqa_attention,
    verify_sdpa_fused,
};

use crate::config::Qwen4TextConfig;
use crate::qwen4::vision::apply_partial_mrope;

/// Threshold kept for backward-compatible struct fields (fused `sparse_gqa_attention`
/// now handles all sparse lengths directly with zero dense mask materialization).
const DEFAULT_SPARSE_PREFILL_MIN_CONTEXT: i32 = 32_768;

fn compiled_output_gate_fn() -> Result<&'static CompiledFn, MlxError> {
    static FN: OnceLock<Result<CompiledFn, String>> = OnceLock::new();
    let res = FN.get_or_init(|| {
        CompiledFn::compile_shapeless(|inputs| {
            // inputs[0]: out [B, S, Hq*D], inputs[1]: gate [B, S, Hq*D]
            Ok(vec![inputs[0].mul(&ops::sigmoid(&inputs[1])?)?])
        })
        .map_err(|e| e.to_string())
    });
    res.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Computes batched 1D NeoX RoPE `(cos, sin)` of shape `[B, S, rotary_dim]` on GPU for
/// heterogeneous per-batch starting positions `offsets` and constant per-step stride `stride`.
#[allow(non_snake_case)]
fn compute_batched_rope_cos_sin(
    offsets: &[i32],
    seq_len: i32,
    stride: i32,
    rotary_dim: i32,
    rope_theta: f32,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let B = offsets.len() as i32;
    let half_dim = rotary_dim / 2;
    let inv_freq_vals: Vec<f32> = (0..half_dim)
        .map(|i| {
            let exp = (2 * i) as f64 / (rotary_dim as f64);
            (1.0 / (rope_theta as f64).powf(exp)) as f32
        })
        .collect();
    let inv_freq = MlxArray::from_slice_f32(&inv_freq_vals, &[1, 1, half_dim])?;
    let base_offs = MlxArray::from_slice_i32(offsets, &[B, 1, 1])?.astype(Dtype::Float32)?;
    let steps = MlxArray::arange(0.0, seq_len as f64, 1.0, Dtype::Float32)?
        .mul(&MlxArray::from_f32(stride as f32))?
        .reshape(&[1, seq_len, 1])?;
    let pos = base_offs.add(&steps)?; // [B, S, 1]
    let half_angles = pos.mul(&inv_freq)?; // [B, S, half_dim]
    let angles = ops::concatenate(&[&half_angles, &half_angles], -1)?; // [B, S, rotary_dim]
    Ok((ops::cos(&angles)?, ops::sin(&angles)?))
}

// ============================================================================
// KV Storage (Full Precision BF16/F32 or Affine Asymmetric/RHT Quantized)
// ============================================================================

/// Polymorphic KV storage supporting standard BF16/F32 [`KvCache`] and optional
/// affine-quantized [`QuantizedKvCache`] (with asymmetric K/V bit-widths, RHT rotation,
/// ratio-ladder growth, and 2-pass fused quantized SDPA).
#[derive(Debug, Clone)]
pub enum QsaKvStorage {
    Full(KvCache),
    Quantized(QuantizedKvCache),
}

impl Default for QsaKvStorage {
    fn default() -> Self {
        Self::new(None)
    }
}

impl QsaKvStorage {
    pub fn new(kv_bits: Option<i32>) -> Self {
        Self::new_with_options(kv_bits, kv_bits, false, 0)
    }

    /// Creates a [`QsaKvStorage`] with independent `(k_bits, v_bits)` bit-widths,
    /// optional orthogonal RHT rotation (`use_rht`), and ratio-ladder geometric growth.
    pub fn new_with_options(
        k_bits: Option<i32>,
        v_bits: Option<i32>,
        use_rht: bool,
        rht_seed: u64,
    ) -> Self {
        let valid = |b: Option<i32>| b.filter(|v| matches!(v, 2 | 3 | 4 | 5 | 6 | 8));
        match (valid(k_bits), valid(v_bits)) {
            (Some(kb), Some(vb)) => {
                let mut q = QuantizedKvCache::new_asymmetric(64, kb, vb).with_geometric_growth(true);
                if use_rht {
                    q = q.with_rht(rht_seed);
                }
                Self::Quantized(q)
            }
            (Some(b), None) | (None, Some(b)) => {
                let mut q = QuantizedKvCache::new_asymmetric(64, b, b).with_geometric_growth(true);
                if use_rht {
                    q = q.with_rht(rht_seed);
                }
                Self::Quantized(q)
            }
            (None, None) => Self::Full(KvCache::new().with_geometric_growth(true)),
        }
    }

    pub fn offset(&self) -> usize {
        match self {
            Self::Full(c) => c.offset,
            Self::Quantized(c) => c.offset,
        }
    }

    pub fn max_capacity(&self) -> Option<usize> {
        match self {
            Self::Full(c) => c.max_capacity,
            Self::Quantized(c) => c.max_capacity,
        }
    }

    pub fn set_max_capacity(&mut self, max_capacity: Option<usize>) {
        match self {
            Self::Full(c) => c.set_max_capacity(max_capacity),
            Self::Quantized(c) => c.set_max_capacity(max_capacity),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reserve_capacity(
        &mut self,
        min_capacity: usize,
        batch: i32,
        n_kv_heads: i32,
        head_dim: i32,
        dtype: Dtype,
    ) -> Result<(), MlxError> {
        match self {
            Self::Full(c) => {
                c.reserve_capacity(min_capacity, batch, n_kv_heads, head_dim, head_dim, dtype)
            }
            Self::Quantized(c) => {
                c.reserve_capacity(min_capacity, batch, n_kv_heads, head_dim, dtype)
            }
        }
    }

    /// Appends all backing MLX arrays for this layer's KV cache into `out` for batched `eval()`.
    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        match self {
            Self::Full(c) => c.collect_eval_arrays(out),
            Self::Quantized(c) => c.collect_eval_arrays(out),
        }
    }

    /// Returns the active `(keys, values)` views when backed by full-precision [`KvCache`].
    pub fn fetch_full(&self) -> Result<Option<(MlxArray, MlxArray)>, MlxError> {
        match self {
            Self::Full(c) => c.fetch(),
            Self::Quantized(_) => Ok(None),
        }
    }

    pub fn update_and_fetch(
        &mut self,
        new_keys: &MlxArray,
        new_values: &MlxArray,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        match self {
            Self::Full(c) => c.update_and_fetch(new_keys, new_values),
            Self::Quantized(c) => c.update_and_fetch_dequantized(new_keys, new_values),
        }
    }

    pub fn trim(&mut self, n: usize) {
        match self {
            Self::Full(c) => c.trim(n),
            Self::Quantized(c) => c.trim(n),
        }
    }

    pub fn truncate(&mut self, new_offset: usize) {
        match self {
            Self::Full(c) => c.truncate(new_offset),
            Self::Quantized(c) => {
                if new_offset < c.offset {
                    c.trim(c.offset - new_offset);
                }
            }
        }
    }

    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        match self {
            Self::Full(c) => Ok(Self::Full(c.deep_copy()?)),
            Self::Quantized(c) => Ok(Self::Quantized(c.deep_copy()?)),
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::Full(c) => c.reset(),
            Self::Quantized(c) => c.reset(),
        }
    }

    pub fn reset_keep_capacity(&mut self) {
        match self {
            Self::Full(c) => c.reset_keep_capacity(),
            Self::Quantized(c) => c.reset_keep_capacity(),
        }
    }

    /// Estimates byte footprint of active KV tokens in this layer.
    pub fn estimated_nbytes(&self, n_kv_heads: i32, head_dim: i32) -> u64 {
        let toks = self.offset() as u64;
        let per_tensor_elems = (n_kv_heads as u64) * (head_dim as u64);
        match self {
            Self::Full(_) => toks * per_tensor_elems * 4, // K + V in BF16 (2 bytes each)
            Self::Quantized(q) => {
                let gs = q.group_size.max(1) as u64;
                let k_packed = (per_tensor_elems * (q.k_bits as u64)).div_ceil(8);
                let v_packed = (per_tensor_elems * (q.v_bits as u64)).div_ceil(8);
                let meta_per_tensor = (per_tensor_elems / gs) * 4; // BF16 scale + bias
                toks * (k_packed + v_packed + meta_per_tensor * 2)
            }
        }
    }
}

// ============================================================================
// QSA Lightning Indexer Cache & Speculative Snapshot
// ============================================================================

/// Metadata enabling standalone [`QsaCache::commit_accepted_path`] to re-compress
/// ONLY accepted path rows into `compress_ratio = 4` Indexer blocks with zero sibling
/// contamination, without requiring a `&Qwen4Model` reference.
#[derive(Debug, Clone)]
pub struct QsaIndexerCommitMeta {
    pub k_layernorm: RmsNorm,
    pub compress_ratio: i32,
    pub rotary_dim: i32,
    pub rope_theta: f32,
    pub head_dim: i32,
    pub rope_pos_delta: i32,
}

/// Snapshot captured during a speculative verify window so [`QsaIndexerCache`] can
/// roll back cleanly across `compress_ratio = 4` block boundaries.
#[derive(Debug, Clone)]
pub struct QsaIndexerSpeculativeSnapshot {
    pub prev_block_count: i32,
    pub prev_tail: Option<MlxArray>,
    pub prev_tail_mrope: Option<(MlxArray, MlxArray)>,
    pub prev_total_len: i32,
    /// Raw pre-norm, pre-RoPE indexer keys `[B, W, indexer_head_dim]` from the verify window.
    pub raw_k_window: MlxArray,
    /// Optional metadata for standalone `commit_accepted_path` non-contiguous re-compression.
    pub commit_meta: Option<QsaIndexerCommitMeta>,
}

/// Ratio-ladder allocated compressed block-key cache for a QSA MQA Lightning Indexer.
#[derive(Debug, Clone)]
pub struct QsaIndexerCache {
    pub block_keys_buf: Option<MlxArray>,
    pub block_count: i32,
    pub step: i32,
    pub geometric_growth: bool,
    /// Incomplete trailing raw keys `[B, tail_len (< compress_ratio), indexer_head_dim]`.
    pub tail: Option<MlxArray>,
    /// Optional trailing 3D M-RoPE `(cos, sin)` (`[B, tail_len, rotary_dim]`) aligned with
    /// `tail` during chunked multimodal prefill when a chunk ends mid-block.
    pub tail_mrope: Option<(MlxArray, MlxArray)>,
    pub total_len: i32,
    pub speculative_snapshot: Option<QsaIndexerSpeculativeSnapshot>,
}

impl Default for QsaIndexerCache {
    fn default() -> Self {
        Self::new()
    }
}

impl QsaIndexerCache {
    pub fn new() -> Self {
        Self::with_step(256)
    }

    pub fn with_step(step: i32) -> Self {
        Self {
            block_keys_buf: None,
            block_count: 0,
            step: step.max(1),
            geometric_growth: true,
            tail: None,
            tail_mrope: None,
            total_len: 0,
            speculative_snapshot: None,
        }
    }

    pub fn with_geometric_growth(mut self, enabled: bool) -> Self {
        self.geometric_growth = enabled;
        self
    }

    pub fn capacity(&self) -> usize {
        self.block_keys_buf
            .as_ref()
            .map(|b| b.dim(1) as usize)
            .unwrap_or(0)
    }

    fn plan_capacity(&self, needed: usize) -> i32 {
        let step = self.step.max(1) as usize;
        if self.geometric_growth {
            ladder_capacity(needed, step, 8, None) as i32
        } else {
            (needed.div_ceil(step).max(1) * step) as i32
        }
    }

    /// Pre-allocates block-key storage for at least `min_blocks` compressed blocks.
    #[allow(clippy::too_many_arguments)]
    pub fn reserve_capacity(
        &mut self,
        min_blocks: usize,
        batch: i32,
        head_dim: i32,
        dtype: Dtype,
    ) -> Result<(), MlxError> {
        if min_blocks == 0 || self.capacity() >= min_blocks {
            return Ok(());
        }
        let target_cap = self.plan_capacity(min_blocks);
        let new_buf = MlxArray::zeros(&[batch, target_cap, head_dim], dtype)?;
        let buf = if self.block_count > 0
            && let Some(old_buf) = &self.block_keys_buf
        {
            let old = old_buf.slice_axis(1, 0, self.block_count)?;
            ops::slice_update_axis(&new_buf, &old, 1, 0, self.block_count)?
        } else {
            new_buf
        };
        self.block_keys_buf = Some(buf);
        Ok(())
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(b) = &self.block_keys_buf {
            out.push(b);
        }
        if let Some(t) = &self.tail {
            out.push(t);
        }
        if let Some((c, s)) = &self.tail_mrope {
            out.push(c);
            out.push(s);
        }
    }

    pub fn num_blocks(&self) -> i32 {
        self.block_count
    }

    pub fn restore_pre_verify(
        &mut self,
        prev_block_count: i32,
        prev_tail: Option<MlxArray>,
        prev_total_len: i32,
    ) {
        self.restore_pre_verify_with_mrope(prev_block_count, prev_tail, None, prev_total_len);
    }

    pub fn restore_pre_verify_with_mrope(
        &mut self,
        prev_block_count: i32,
        prev_tail: Option<MlxArray>,
        prev_tail_mrope: Option<(MlxArray, MlxArray)>,
        prev_total_len: i32,
    ) {
        self.block_count = prev_block_count.min(self.block_count);
        self.tail = prev_tail;
        self.tail_mrope = prev_tail_mrope;
        self.total_len = prev_total_len;
    }

    /// Appends `new_blocks` (`[B, num_new, D]`) and returns active view `[B, total_blocks, D]`.
    pub fn append_blocks(&mut self, new_blocks: &MlxArray) -> Result<MlxArray, MlxError> {
        let shape = new_blocks.shape();
        let (b, num_new, d) = (shape[0], shape[1], shape[2]);
        if num_new == 0 {
            return self
                .active_blocks()?
                .ok_or_else(|| MlxError::InvalidArg("QsaIndexerCache has no blocks yet".into()));
        }

        let prev = self.block_count;
        let next = prev + num_new;
        let needs_grow = match &self.block_keys_buf {
            None => true,
            Some(buf) => next > buf.dim(1),
        };

        if needs_grow {
            let new_cap = self.plan_capacity(next as usize);
            let new_buf = MlxArray::zeros(&[b, new_cap, d], new_blocks.dtype())?;
            let buf = if prev > 0 {
                let old = self
                    .block_keys_buf
                    .as_ref()
                    .unwrap()
                    .slice_axis(1, 0, prev)?;
                ops::slice_update_axis(&new_buf, &old, 1, 0, prev)?
            } else {
                new_buf
            };
            self.block_keys_buf = Some(buf);
        }

        let updated = ops::slice_update_axis(
            self.block_keys_buf.as_ref().unwrap(),
            new_blocks,
            1,
            prev,
            next,
        )?;
        let view = updated.slice_axis(1, 0, next)?;
        self.block_keys_buf = Some(updated);
        self.block_count = next;
        Ok(view)
    }

    pub fn active_blocks(&self) -> Result<Option<MlxArray>, MlxError> {
        if self.block_count == 0 {
            return Ok(None);
        }
        match &self.block_keys_buf {
            Some(buf) => Ok(Some(buf.slice_axis(1, 0, self.block_count)?)),
            None => Ok(None),
        }
    }

    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        let block_keys_buf = if self.block_count > 0 {
            match &self.block_keys_buf {
                Some(buf) => Some(buf.slice_axis(1, 0, self.block_count)?.deep_copy()?),
                None => None,
            }
        } else {
            None
        };
        let tail = match &self.tail {
            Some(t) => Some(t.deep_copy()?),
            None => None,
        };
        let tail_mrope = match &self.tail_mrope {
            Some((c, s)) => Some((c.deep_copy()?, s.deep_copy()?)),
            None => None,
        };
        Ok(Self {
            block_keys_buf,
            block_count: self.block_count,
            step: self.step,
            geometric_growth: self.geometric_growth,
            tail,
            tail_mrope,
            total_len: self.total_len,
            speculative_snapshot: None,
        })
    }

    pub fn reset(&mut self) {
        self.block_keys_buf = None;
        self.block_count = 0;
        self.tail = None;
        self.tail_mrope = None;
        self.total_len = 0;
        self.speculative_snapshot = None;
    }

    pub fn reset_keep_capacity(&mut self) {
        self.block_count = 0;
        self.tail = None;
        self.tail_mrope = None;
        self.total_len = 0;
        self.speculative_snapshot = None;
    }

    pub fn estimated_nbytes(&self) -> u64 {
        let blocks_b = if self.block_count > 0 {
            self.block_keys_buf
                .as_ref()
                .map(|b| {
                    (self.block_count as u64)
                        * (b.dim(0) as u64)
                        * (b.dim(2) as u64)
                        * b.itemsize() as u64
                })
                .unwrap_or(0)
        } else {
            0
        };
        let tail_b = self.tail.as_ref().map(|t| t.nbytes() as u64).unwrap_or(0);
        let mrope_b = self
            .tail_mrope
            .as_ref()
            .map(|(c, s)| (c.nbytes() + s.nbytes()) as u64)
            .unwrap_or(0);
        blocks_b + tail_b + mrope_b
    }
}

/// Snapshot captured during non-linear [`VerifyTree`] verification so
/// [`QsaCache::commit_accepted_path`] can gather non-contiguous accepted rows (e.g. `[0, 1, 5, 11]`)
/// and compact KV storage back to exact clean-sequence parity (supporting both Full & Quantized KV).
#[derive(Debug, Clone)]
pub struct QsaKvTreeVerifySnapshot {
    pub prefix_len: usize,
    pub window_len: usize,
    pub raw_k_window: MlxArray,
    pub raw_v_window: MlxArray,
}

/// Combined Full-Attention KV + Lightning Indexer cache for one QSA layer.
#[derive(Debug, Clone, Default)]
pub struct QsaCache {
    pub kv: QsaKvStorage,
    pub indexer: QsaIndexerCache,
    pub tree_verify_kv: Option<QsaKvTreeVerifySnapshot>,
}

impl QsaCache {
    pub fn new(kv_bits: Option<i32>) -> Self {
        Self::new_with_options(kv_bits, kv_bits, false, 0)
    }

    pub fn new_with_options(
        k_bits: Option<i32>,
        v_bits: Option<i32>,
        use_rht: bool,
        rht_seed: u64,
    ) -> Self {
        Self {
            kv: QsaKvStorage::new_with_options(k_bits, v_bits, use_rht, rht_seed),
            indexer: QsaIndexerCache::new().with_geometric_growth(true),
            tree_verify_kv: None,
        }
    }

    pub fn offset(&self) -> usize {
        self.kv.offset()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reserve_capacity(
        &mut self,
        min_tokens: usize,
        batch: i32,
        n_kv_heads: i32,
        head_dim: i32,
        indexer_head_dim: i32,
        compress_ratio: i32,
        dtype: Dtype,
    ) -> Result<(), MlxError> {
        self.kv
            .reserve_capacity(min_tokens, batch, n_kv_heads, head_dim, dtype)?;
        let min_blocks = min_tokens / (compress_ratio.max(1) as usize);
        if min_blocks > 0 {
            self.indexer
                .reserve_capacity(min_blocks, batch, indexer_head_dim, dtype)?;
        }
        Ok(())
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.kv.collect_eval_arrays(out);
        self.indexer.collect_eval_arrays(out);
    }

    pub fn reset(&mut self) {
        self.kv.reset();
        self.indexer.reset();
        self.tree_verify_kv = None;
    }

    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        Ok(Self {
            kv: self.kv.deep_copy()?,
            indexer: self.indexer.deep_copy()?,
            tree_verify_kv: None,
        })
    }

    /// Commits a possibly non-contiguous accepted tree path `accepted_rows` (e.g. `[0, 1, 5, 11]`),
    /// gathering only the accepted KV rows and re-compressing ONLY the accepted Indexer keys
    /// across `compress_ratio = 4` boundaries with zero sibling branch contamination.
    pub fn commit_accepted_path(&mut self, accepted_rows: &[usize]) -> Result<(), MlxError> {
        if accepted_rows.is_empty() {
            return Err(MlxError::InvalidArg(
                "QsaCache::commit_accepted_path requires non-empty accepted_rows".into(),
            ));
        }
        let path_i32: Vec<i32> = accepted_rows.iter().map(|&r| r as i32).collect();
        let l_acc = path_i32.len() as i32;
        let path_idx = MlxArray::from_slice_i32(&path_i32, &[l_acc])?;

        // 1. Compact KV cache along the accepted path
        if let Some(kv_snap) = self.tree_verify_kv.take() {
            for &r in accepted_rows {
                if r >= kv_snap.window_len {
                    return Err(MlxError::InvalidArg(format!(
                        "QsaCache::commit_accepted_path row {r} out of bounds for window {}",
                        kv_snap.window_len
                    )));
                }
            }
            self.kv.truncate(kv_snap.prefix_len);
            let k_acc = ops::take_axis(&kv_snap.raw_k_window, &path_idx, 2)?.contiguous()?;
            let v_acc = ops::take_axis(&kv_snap.raw_v_window, &path_idx, 2)?.contiguous()?;
            let _ = self.kv.update_and_fetch(&k_acc, &v_acc)?;
        }

        // 2. Compact QSA Indexer: restore pre-verify state and ingest ONLY accepted rows
        if let Some(idx_snap) = self.indexer.speculative_snapshot.take() {
            let window = idx_snap.raw_k_window.dim(1) as usize;
            for &r in accepted_rows {
                if r >= window {
                    return Err(MlxError::InvalidArg(format!(
                        "QsaIndexer commit_accepted_path row {r} out of bounds for window {window}"
                    )));
                }
            }
            self.indexer.restore_pre_verify_with_mrope(
                idx_snap.prev_block_count,
                idx_snap.prev_tail,
                idx_snap.prev_tail_mrope,
                idx_snap.prev_total_len,
            );
            let k_acc = ops::take_axis(&idx_snap.raw_k_window, &path_idx, 1)?.contiguous()?;
            if let Some(meta) = idx_snap.commit_meta {
                ingest_raw_keys_with_meta(&k_acc, &mut self.indexer, None, &meta)?;
            } else {
                return Err(MlxError::InvalidArg(
                    "QsaCache::commit_accepted_path missing QsaIndexerCommitMeta".into(),
                ));
            }
        }
        Ok(())
    }
}

// ============================================================================
// QsaRopeInput & QsaIndexer
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub enum QsaRopeInput<'a> {
    Offset(i32),
    /// Explicit per-token 1D NeoX RoPE positions `[B, S]` (`Int32`) for `VerifyTree` (`base + depth[r]`).
    Positions(&'a MlxArray),
    MRope {
        cos: &'a MlxArray,
        sin: &'a MlxArray,
    },
}

#[derive(Debug, Clone)]
pub struct QsaSelection {
    /// Physical KV positions selected for each query: `[B, S, max_selected]` (Int32).
    pub token_indices: MlxArray,
    /// Validity mask: `[B, S, max_selected]` (Bool).
    pub valid_mask: MlxArray,
    /// Valid selected token count per query row: `[B, S]` (Int32) for direct-index [`sparse_gqa_attention`].
    pub token_counts: Option<MlxArray>,
}

/// Indexer Q/K projection layout supporting both safetensors fused `index_qk_proj`
/// and GGUF separated (often BF16) `indexer.{q_proj, k_proj}`.
#[derive(Debug, Clone)]
pub enum QsaIndexerProjection {
    Fused(MaybeQuantizedLinear),
    Separate {
        q_proj: MaybeQuantizedLinear,
        k_proj: MaybeQuantizedLinear,
    },
}

/// MQA Lightning Indexer (`self_attn.indexer`).
#[derive(Debug, Clone)]
pub struct QsaIndexer {
    pub n_heads: i32,
    pub kv_heads: i32,
    pub head_dim: i32,
    pub token_budget: i32,
    pub compress_ratio: i32,
    pub block_topk: i32,
    pub rotary_dim: i32,
    pub rope_theta: f32,

    pub projection: QsaIndexerProjection,
    pub q_layernorm: RmsNorm,
    pub k_layernorm: RmsNorm,
}

impl QsaIndexer {
    pub fn new_dense(config: &Qwen4TextConfig, rope_theta: f32) -> Result<Self, MlxError> {
        let n_heads = config.indexer_n_heads;
        let kv_heads = config.indexer_kv_heads;
        let head_dim = config.indexer_head_dim;
        let token_budget = config.indexer_budget;
        let compress_ratio = config.indexer_compress_ratio;
        let block_topk = (token_budget / compress_ratio).max(1);
        let rotary_dim = config.rotary_dim().min(head_dim);

        let index_qk_proj = MaybeQuantizedLinear::Dense(Linear::new(
            config.hidden_size,
            (n_heads + kv_heads) * head_dim,
            false,
        )?);
        let norm_cfg = RmsNormConfig::qwen4(config.rms_norm_eps, None);
        let q_layernorm = RmsNorm::new(head_dim as usize, norm_cfg)?;
        let k_layernorm = RmsNorm::new(head_dim as usize, norm_cfg)?;

        Ok(Self {
            n_heads,
            kv_heads,
            head_dim,
            token_budget,
            compress_ratio,
            block_topk,
            rotary_dim,
            rope_theta,
            projection: QsaIndexerProjection::Fused(index_qk_proj),
            q_layernorm,
            k_layernorm,
        })
    }

    pub fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        config: &Qwen4TextConfig,
        rope_theta: f32,
        zero_centered_unshifted: bool,
    ) -> Result<Self, MlxError> {
        let n_heads = config.indexer_n_heads;
        let kv_heads = config.indexer_kv_heads;
        let head_dim = config.indexer_head_dim;
        let token_budget = config.indexer_budget;
        let compress_ratio = config.indexer_compress_ratio;
        let block_topk = (token_budget / compress_ratio).max(1);
        let rotary_dim = config.rotary_dim().min(head_dim);

        let norm_cfg = RmsNormConfig {
            eps: config.rms_norm_eps,
            zero_centered_unshifted,
            group_size: None,
            compute_f32: false,
        };
        let projection = if loader.contains(&format!("{prefix}.index_qk_proj.weight")) {
            QsaIndexerProjection::Fused(loader.load_linear(&format!("{prefix}.index_qk_proj"))?)
        } else {
            QsaIndexerProjection::Separate {
                q_proj: loader.load_linear(&format!("{prefix}.q_proj"))?,
                k_proj: loader.load_linear(&format!("{prefix}.k_proj"))?,
            }
        };
        let q_layernorm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.q_layernorm.weight"))?,
            norm_cfg,
        )?;
        let k_layernorm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.k_layernorm.weight"))?,
            norm_cfg,
        )?;

        Ok(Self {
            n_heads,
            kv_heads,
            head_dim,
            token_budget,
            compress_ratio,
            block_topk,
            rotary_dim,
            rope_theta,
            projection,
            q_layernorm,
            k_layernorm,
        })
    }

    #[allow(non_snake_case)]
    fn ingest_raw_keys(
        &self,
        raw_k: &MlxArray,
        cache: &mut QsaIndexerCache,
        mrope_cos_sin: Option<(&MlxArray, &MlxArray)>,
        rope_pos_delta: i32,
    ) -> Result<(), MlxError> {
        let shape = raw_k.shape();
        let (B, S) = (shape[0], shape[1]);
        let r = self.compress_ratio;
        let prev_tail_len = cache.tail.as_ref().map(|t| t.dim(1)).unwrap_or(0);

        let combined = match cache.tail.take() {
            Some(prev_tail) => ops::concatenate(&[&prev_tail, raw_k], 1)?,
            None => raw_k.clone(),
        };
        let prev_tail_mrope = cache.tail_mrope.take();
        let combined_mrope = match (prev_tail_mrope, mrope_cos_sin) {
            (Some((tc, ts)), Some((c, s))) => Some((
                ops::concatenate(&[&tc, c], 1)?,
                ops::concatenate(&[&ts, s], 1)?,
            )),
            (None, Some((c, s))) if prev_tail_len == 0 => Some((c.clone(), s.clone())),
            _ => None,
        };
        let combined_len = combined.dim(1);
        let num_new_blocks = combined_len / r;
        let rem = combined_len % r;

        if num_new_blocks > 0 {
            let prev_blocks = cache.num_blocks();
            let complete = combined
                .slice_axis(1, 0, num_new_blocks * r)?
                .reshape(&[B, num_new_blocks, r, self.head_dim])?;
            let pooled = complete
                .astype(Dtype::Float32)?
                .mean_axis(2, false)?
                .astype(raw_k.dtype())?;
            let normed = self.k_layernorm.forward(&pooled)?; // [B, num_new_blocks, D]
            let normed_4d = normed.reshape(&[B, 1, num_new_blocks, self.head_dim])?;

            let roped = if let Some((ref comb_cos, ref comb_sin)) = combined_mrope {
                let starts =
                    MlxArray::arange(0.0, (num_new_blocks * r) as f64, r as f64, Dtype::Int32)?;
                let b_cos = ops::take_axis(comb_cos, &starts, 1)?;
                let b_sin = ops::take_axis(comb_sin, &starts, 1)?;
                let (rot, _) = apply_partial_mrope(&normed_4d, None, &b_cos, &b_sin)?;
                rot.reshape(&[B, num_new_blocks, self.head_dim])?
            } else if rope_pos_delta == 0 {
                // block_rope with scale = compress_ratio places block i at exact token pos (prev_blocks + i) * r
                fast::rope(
                    &normed_4d,
                    self.rotary_dim,
                    false,
                    Some(self.rope_theta),
                    r as f32,
                    prev_blocks,
                    None,
                )?
                .reshape(&[B, num_new_blocks, self.head_dim])?
            } else if num_new_blocks == 1 {
                let start_pos = prev_blocks * r + rope_pos_delta;
                fast::rope(
                    &normed_4d,
                    self.rotary_dim,
                    false,
                    Some(self.rope_theta),
                    1.0,
                    start_pos,
                    None,
                )?
                .reshape(&[B, num_new_blocks, self.head_dim])?
            } else {
                // P2-5 fix: fully vectorized GPU RoPE for arbitrary `rope_pos_delta != 0`
                // and `num_new_blocks > 1` (eliminates Rust per-block loop & graph bloat!).
                let start_pos = prev_blocks * r + rope_pos_delta;
                let (b_cos, b_sin) = compute_batched_rope_cos_sin(
                    &[start_pos],
                    num_new_blocks,
                    r,
                    self.rotary_dim,
                    self.rope_theta,
                )?;
                let b_cos = if B > 1 {
                    ops::broadcast_to(&b_cos, &[B, num_new_blocks, self.rotary_dim])?
                } else {
                    b_cos
                };
                let b_sin = if B > 1 {
                    ops::broadcast_to(&b_sin, &[B, num_new_blocks, self.rotary_dim])?
                } else {
                    b_sin
                };
                let (rot, _) = apply_partial_mrope(&normed_4d, None, &b_cos, &b_sin)?;
                rot.reshape(&[B, num_new_blocks, self.head_dim])?
            };
            cache.append_blocks(&roped)?;
        }

        if rem > 0 {
            let tail_start = num_new_blocks * r;
            cache.tail = Some(combined.slice_axis(1, tail_start, combined_len)?);
            if let Some((comb_cos, comb_sin)) = combined_mrope {
                cache.tail_mrope = Some((
                    comb_cos.slice_axis(1, tail_start, combined_len)?,
                    comb_sin.slice_axis(1, tail_start, combined_len)?,
                ));
            }
        }
        cache.total_len += S;
        Ok(())
    }

    /// Rolls back [`QsaIndexerCache`] after accepting `accepted` draft tokens out of a
    /// verify window of length `W` (retaining `accepted + 1` tokens), faithfully replaying
    /// raw keys across `compress_ratio = 4` boundaries.
    pub fn rollback_cache(
        &self,
        cache: &mut QsaIndexerCache,
        accepted: usize,
        rope_pos_delta: i32,
    ) -> Result<(), MlxError> {
        let snap = cache.speculative_snapshot.take().ok_or_else(|| {
            MlxError::InvalidArg(
                "QsaIndexer::rollback_cache called without active speculative snapshot".into(),
            )
        })?;
        let window = snap.raw_k_window.dim(1) as usize;
        if accepted >= window {
            return Err(MlxError::InvalidArg(format!(
                "QsaIndexer::rollback_cache accepted ({accepted}) >= verify window ({window})"
            )));
        }
        cache.restore_pre_verify_with_mrope(
            snap.prev_block_count,
            snap.prev_tail,
            snap.prev_tail_mrope,
            snap.prev_total_len,
        );
        let retained = (accepted + 1) as i32;
        let retained_k = snap.raw_k_window.slice_axis(1, 0, retained)?;
        self.ingest_raw_keys(&retained_k, cache, None, rope_pos_delta)
    }

    #[allow(non_snake_case)]
    pub fn forward_with_options(
        &self,
        x: &MlxArray,
        cache: &mut QsaIndexerCache,
        rope_input: QsaRopeInput<'_>,
        rope_pos_delta: i32,
        capture_snapshot: bool,
    ) -> Result<Option<QsaSelection>, MlxError> {
        let shape = x.shape();
        let (B, S) = (shape[0], shape[1]);
        let (q_raw, raw_k) = match &self.projection {
            QsaIndexerProjection::Fused(qk_proj) => {
                let qk = qk_proj.forward(x)?; // [B, S, (n_heads + 1) * head_dim]
                let split = self.n_heads * self.head_dim;
                let q = qk
                    .slice_axis(2, 0, split)?
                    .reshape(&[B, S, self.n_heads, self.head_dim])?;
                let k = qk
                    .slice_axis(2, split, qk.dim(2))?
                    .reshape(&[B, S, self.head_dim])?;
                (q, k)
            }
            QsaIndexerProjection::Separate { q_proj, k_proj } => {
                let mut outs = MaybeQuantizedLinear::grouped_forward(&[q_proj, k_proj], x)?;
                let k = outs.pop().unwrap().reshape(&[B, S, self.head_dim])?;
                let q = outs
                    .pop()
                    .unwrap()
                    .reshape(&[B, S, self.n_heads, self.head_dim])?;
                (q, k)
            }
        };
        self.forward_from_projected(
            &q_raw,
            &raw_k,
            cache,
            rope_input,
            rope_pos_delta,
            capture_snapshot,
        )
    }

    #[allow(non_snake_case)]
    pub fn forward_from_projected(
        &self,
        q_raw: &MlxArray,
        raw_k: &MlxArray,
        cache: &mut QsaIndexerCache,
        rope_input: QsaRopeInput<'_>,
        rope_pos_delta: i32,
        capture_snapshot: bool,
    ) -> Result<Option<QsaSelection>, MlxError> {
        self.forward_from_projected_ex(
            q_raw,
            raw_k,
            cache,
            rope_input,
            rope_pos_delta,
            capture_snapshot,
            false,
        )
    }

    /// Extended indexer forward supporting `defer_tree_ingest`: when `true` (non-linear
    /// [`VerifyTree`]), captures the pre-verify snapshot & `raw_k_window` WITHOUT feeding
    /// sibling tree rows into `compress_ratio = 4` compressed blocks or `tail`!
    #[allow(non_snake_case, clippy::too_many_arguments)]
    pub fn forward_from_projected_ex(
        &self,
        q_raw: &MlxArray,
        raw_k: &MlxArray,
        cache: &mut QsaIndexerCache,
        rope_input: QsaRopeInput<'_>,
        rope_pos_delta: i32,
        capture_snapshot: bool,
        defer_tree_ingest: bool,
    ) -> Result<Option<QsaSelection>, MlxError> {
        let shape = raw_k.shape();
        let (B, _S) = (shape[0], shape[1]);
        cache.speculative_snapshot = None;

        // 1. Capture pre-verify snapshot if requested, then ingest raw keys (skipped when
        //    `defer_tree_ingest` so sibling tree branches NEVER enter compress_ratio=4 blocks!)
        let offset = cache.total_len;
        if capture_snapshot || defer_tree_ingest {
            cache.speculative_snapshot = Some(QsaIndexerSpeculativeSnapshot {
                prev_block_count: cache.num_blocks(),
                prev_tail: cache.tail.clone(),
                prev_tail_mrope: cache.tail_mrope.clone(),
                prev_total_len: cache.total_len,
                raw_k_window: raw_k.clone(),
                commit_meta: Some(QsaIndexerCommitMeta {
                    k_layernorm: self.k_layernorm.clone(),
                    compress_ratio: self.compress_ratio,
                    rotary_dim: self.rotary_dim,
                    rope_theta: self.rope_theta,
                    head_dim: self.head_dim,
                    rope_pos_delta,
                }),
            });
        }
        if defer_tree_ingest {
            // Do NOT ingest sibling rows into compressed blocks or tail during tree verify!
            // Keep dense `verify_sdpa_fused` with 32-bit `ancestors` mask active.
            return Ok(None);
        }

        let mrope_cs = match rope_input {
            QsaRopeInput::MRope { cos, sin } => Some((cos, sin)),
            QsaRopeInput::Offset(_) | QsaRopeInput::Positions(_) => None,
        };
        self.ingest_raw_keys(raw_k, cache, mrope_cs, rope_pos_delta)?;
        let kv_len = cache.total_len;

        // 2. Fast path: all visible tokens fit within token_budget
        if kv_len <= self.token_budget {
            return Ok(None);
        }

        // 3. Score complete compressed blocks + GPU 4-pass Radix Top-K (`qsa_indexer_score_topk`)
        let block_keys = cache.active_blocks()?.ok_or_else(|| {
            MlxError::InvalidArg("QsaIndexer expected compressed blocks when kv_len > budget".into())
        })?;

        let q_normed = self
            .q_layernorm
            .forward(q_raw)?
            .transpose_axes(&[0, 2, 1, 3])?; // [B, n_heads, S, D]
        let q = match rope_input {
            QsaRopeInput::Offset(pos_offset) => fast::rope(
                &q_normed,
                self.rotary_dim,
                false,
                Some(self.rope_theta),
                1.0,
                pos_offset,
                None,
            )?,
            QsaRopeInput::Positions(positions) => {
                let half_dim = self.rotary_dim / 2;
                let inv_vals: Vec<f32> = (0..half_dim)
                    .map(|i| {
                        let exp = (2 * i) as f64 / (self.rotary_dim as f64);
                        (1.0 / (self.rope_theta as f64).powf(exp)) as f32
                    })
                    .collect();
                let inv = MlxArray::from_slice_f32(&inv_vals, &[1, 1, half_dim])?;
                let pos_f = positions.astype(Dtype::Float32)?.reshape(&[B, _S, 1])?;
                let half_ang = pos_f.mul(&inv)?;
                let ang = ops::concatenate(&[&half_ang, &half_ang], -1)?;
                let (q_rot, _) = apply_partial_mrope(&q_normed, None, &ops::cos(&ang)?, &ops::sin(&ang)?)?;
                q_rot
            }
            QsaRopeInput::MRope { cos, sin } => {
                let (q_rot, _) = apply_partial_mrope(&q_normed, None, cos, sin)?;
                q_rot
            }
        };

        let q_offsets = vec![offset; B as usize];
        let topk = qsa_indexer_score_topk(
            &q,
            &block_keys,
            &q_offsets,
            self.compress_ratio,
            self.block_topk,
            kv_len,
        )?;

        let max_sel = topk.token_indices.dim(2);
        let pos_grid =
            MlxArray::arange(0.0, max_sel as f64, 1.0, Dtype::Int32)?.reshape(&[1, 1, max_sel])?;
        let valid_mask = ops::less(&pos_grid, &topk.token_counts.expand_dims(-1)?)?;

        Ok(Some(QsaSelection {
            token_indices: topk.token_indices,
            valid_mask,
            token_counts: Some(topk.token_counts),
        }))
    }
}

/// Standalone helper used by [`QsaCache::commit_accepted_path`] to re-compress accepted
/// raw keys across `compress_ratio = 4` boundaries without requiring `&QsaIndexer`.
#[allow(non_snake_case)]
fn ingest_raw_keys_with_meta(
    raw_k: &MlxArray,
    cache: &mut QsaIndexerCache,
    mrope_cos_sin: Option<(&MlxArray, &MlxArray)>,
    meta: &QsaIndexerCommitMeta,
) -> Result<(), MlxError> {
    let shape = raw_k.shape();
    let (B, S) = (shape[0], shape[1]);
    if S == 0 {
        return Ok(());
    }
    let r = meta.compress_ratio.max(1);
    let prev_tail_len = cache.tail.as_ref().map(|t| t.dim(1)).unwrap_or(0);

    let combined = match cache.tail.take() {
        Some(prev_tail) => ops::concatenate(&[&prev_tail, raw_k], 1)?,
        None => raw_k.clone(),
    };
    let prev_tail_mrope = cache.tail_mrope.take();
    let combined_mrope = match (prev_tail_mrope, mrope_cos_sin) {
        (Some((tc, ts)), Some((c, s))) => Some((
            ops::concatenate(&[&tc, c], 1)?,
            ops::concatenate(&[&ts, s], 1)?,
        )),
        (None, Some((c, s))) if prev_tail_len == 0 => Some((c.clone(), s.clone())),
        _ => None,
    };
    let combined_len = combined.dim(1);
    let num_new_blocks = combined_len / r;
    let rem = combined_len % r;

    if num_new_blocks > 0 {
        let prev_blocks = cache.num_blocks();
        let complete = combined
            .slice_axis(1, 0, num_new_blocks * r)?
            .reshape(&[B, num_new_blocks, r, meta.head_dim])?;
        let pooled = complete
            .astype(Dtype::Float32)?
            .mean_axis(2, false)?
            .astype(raw_k.dtype())?;
        let normed = meta.k_layernorm.forward(&pooled)?;
        let normed_4d = normed.reshape(&[B, 1, num_new_blocks, meta.head_dim])?;

        let roped = if let Some((ref comb_cos, ref comb_sin)) = combined_mrope {
            let starts =
                MlxArray::arange(0.0, (num_new_blocks * r) as f64, r as f64, Dtype::Int32)?;
            let b_cos = ops::take_axis(comb_cos, &starts, 1)?;
            let b_sin = ops::take_axis(comb_sin, &starts, 1)?;
            let (rot, _) = apply_partial_mrope(&normed_4d, None, &b_cos, &b_sin)?;
            rot.reshape(&[B, num_new_blocks, meta.head_dim])?
        } else if meta.rope_pos_delta == 0 {
            fast::rope(
                &normed_4d,
                meta.rotary_dim,
                false,
                Some(meta.rope_theta),
                r as f32,
                prev_blocks,
                None,
            )?
            .reshape(&[B, num_new_blocks, meta.head_dim])?
        } else {
            let start_pos = prev_blocks * r + meta.rope_pos_delta;
            let (b_cos, b_sin) = compute_batched_rope_cos_sin(
                &[start_pos],
                num_new_blocks,
                r,
                meta.rotary_dim,
                meta.rope_theta,
            )?;
            let b_cos = if B > 1 {
                ops::broadcast_to(&b_cos, &[B, num_new_blocks, meta.rotary_dim])?
            } else {
                b_cos
            };
            let b_sin = if B > 1 {
                ops::broadcast_to(&b_sin, &[B, num_new_blocks, meta.rotary_dim])?
            } else {
                b_sin
            };
            let (rot, _) = apply_partial_mrope(&normed_4d, None, &b_cos, &b_sin)?;
            rot.reshape(&[B, num_new_blocks, meta.head_dim])?
        };
        cache.append_blocks(&roped)?;
    }

    if rem > 0 {
        let tail_start = num_new_blocks * r;
        cache.tail = Some(combined.slice_axis(1, tail_start, combined_len)?);
        if let Some((comb_cos, comb_sin)) = combined_mrope {
            cache.tail_mrope = Some((
                comb_cos.slice_axis(1, tail_start, combined_len)?,
                comb_sin.slice_axis(1, tail_start, combined_len)?,
            ));
        }
    }
    cache.total_len += S;
    Ok(())
}

// ============================================================================
// QsaAttention
// ============================================================================

/// Qwen Sparse Attention (QSA) layer (`self_attn`).
#[derive(Debug, Clone)]
pub struct QsaAttention {
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub rotary_dim: i32,
    pub rope_theta: f32,
    pub scale: f32,
    pub sparse_prefill_min_context: i32,

    pub q_proj: MaybeQuantizedLinear,
    pub k_proj: MaybeQuantizedLinear,
    pub v_proj: MaybeQuantizedLinear,
    pub o_proj: MaybeQuantizedLinear,
    pub q_norm: RmsNorm,
    pub k_norm: RmsNorm,
    pub indexer: Option<QsaIndexer>,
}

impl QsaAttention {
    pub fn new_dense(
        config: &Qwen4TextConfig,
        rope_theta: f32,
        with_indexer: bool,
    ) -> Result<Self, MlxError> {
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;
        let hidden = config.hidden_size;
        let rotary_dim = config.rotary_dim();

        let q_proj = MaybeQuantizedLinear::Dense(Linear::new(
            hidden,
            n_heads * head_dim * 2,
            config.attention_bias,
        )?);
        let k_proj = MaybeQuantizedLinear::Dense(Linear::new(
            hidden,
            n_kv_heads * head_dim,
            config.attention_bias,
        )?);
        let v_proj = MaybeQuantizedLinear::Dense(Linear::new(
            hidden,
            n_kv_heads * head_dim,
            config.attention_bias,
        )?);
        let o_proj = MaybeQuantizedLinear::Dense(Linear::new(
            n_heads * head_dim,
            hidden,
            config.attention_bias,
        )?);

        let norm_cfg = RmsNormConfig::qwen4(config.rms_norm_eps, None);
        let q_norm = RmsNorm::new(head_dim as usize, norm_cfg)?;
        let k_norm = RmsNorm::new(head_dim as usize, norm_cfg)?;
        let indexer = if with_indexer {
            Some(QsaIndexer::new_dense(config, rope_theta)?)
        } else {
            None
        };

        Ok(Self {
            n_heads,
            n_kv_heads,
            head_dim,
            rotary_dim,
            rope_theta,
            scale: (head_dim as f32).sqrt().recip(),
            sparse_prefill_min_context: DEFAULT_SPARSE_PREFILL_MIN_CONTEXT,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            indexer,
        })
    }

    pub fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        config: &Qwen4TextConfig,
        rope_theta: f32,
        zero_centered_unshifted: bool,
    ) -> Result<Self, MlxError> {
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;
        let rotary_dim = config.rotary_dim();

        let norm_cfg = RmsNormConfig {
            eps: config.rms_norm_eps,
            zero_centered_unshifted,
            group_size: None,
            compute_f32: false,
        };
        let q_proj = loader.load_linear(&format!("{prefix}.q_proj"))?;
        let k_proj = loader.load_linear(&format!("{prefix}.k_proj"))?;
        let v_proj = loader.load_linear(&format!("{prefix}.v_proj"))?;
        let o_proj = loader.load_linear(&format!("{prefix}.o_proj"))?;
        let q_norm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.q_norm.weight"))?,
            norm_cfg,
        )?;
        let k_norm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.k_norm.weight"))?,
            norm_cfg,
        )?;

        let idx_prefix = format!("{prefix}.indexer");
        let indexer = if loader.contains(&format!("{idx_prefix}.index_qk_proj.weight"))
            || (loader.contains(&format!("{idx_prefix}.q_proj.weight"))
                && loader.contains(&format!("{idx_prefix}.k_proj.weight")))
        {
            Some(QsaIndexer::load(
                loader,
                &idx_prefix,
                config,
                rope_theta,
                zero_centered_unshifted,
            )?)
        } else {
            None
        };

        Ok(Self {
            n_heads,
            n_kv_heads,
            head_dim,
            rotary_dim,
            rope_theta,
            scale: (head_dim as f32).sqrt().recip(),
            sparse_prefill_min_context: DEFAULT_SPARSE_PREFILL_MIN_CONTEXT,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            indexer,
        })
    }

    #[allow(non_snake_case)]
    pub fn forward_with_options(
        &self,
        x: &MlxArray,
        cache: &mut QsaCache,
        rope_input: QsaRopeInput<'_>,
        rope_pos_delta: i32,
        capture_snapshot: bool,
    ) -> Result<MlxArray, MlxError> {
        self.forward_with_tree(
            x,
            cache,
            rope_input,
            rope_pos_delta,
            capture_snapshot,
            None,
        )
    }

    /// Carrier-safe grouped Q (+ output gate), K, V, and optional Indexer projections
    /// shared by single-request, tree-verify, and Lightning MTP multi-request shared verify.
    #[allow(non_snake_case, clippy::type_complexity)]
    pub fn project_qkv_and_indexer(
        &self,
        x: &MlxArray,
    ) -> Result<(MlxArray, MlxArray, MlxArray, Option<(MlxArray, MlxArray)>), MlxError> {
        let shape = x.shape();
        let (B, S) = (shape[0], shape[1]);
        match &self.indexer {
            None => {
                let mut outs = MaybeQuantizedLinear::grouped_forward(
                    &[&self.q_proj, &self.k_proj, &self.v_proj],
                    x,
                )?;
                let v = outs.pop().unwrap();
                let k = outs.pop().unwrap();
                let q = outs.pop().unwrap();
                Ok((q, k, v, None))
            }
            Some(idx) => match &idx.projection {
                QsaIndexerProjection::Fused(idx_qk) => {
                    let mut outs = MaybeQuantizedLinear::grouped_forward(
                        &[&self.q_proj, &self.k_proj, &self.v_proj, idx_qk],
                        x,
                    )?;
                    let idx_out = outs.pop().unwrap();
                    let v = outs.pop().unwrap();
                    let k = outs.pop().unwrap();
                    let q = outs.pop().unwrap();
                    let split = idx.n_heads * idx.head_dim;
                    let idx_q = idx_out
                        .slice_axis(2, 0, split)?
                        .reshape(&[B, S, idx.n_heads, idx.head_dim])?;
                    let idx_k = idx_out
                        .slice_axis(2, split, idx_out.dim(2))?
                        .reshape(&[B, S, idx.head_dim])?;
                    Ok((q, k, v, Some((idx_q, idx_k))))
                }
                QsaIndexerProjection::Separate { q_proj, k_proj } => {
                    let mut outs = MaybeQuantizedLinear::grouped_forward(
                        &[&self.q_proj, &self.k_proj, &self.v_proj, q_proj, k_proj],
                        x,
                    )?;
                    let idx_k = outs.pop().unwrap().reshape(&[B, S, idx.head_dim])?;
                    let idx_q = outs
                        .pop()
                        .unwrap()
                        .reshape(&[B, S, idx.n_heads, idx.head_dim])?;
                    let v = outs.pop().unwrap();
                    let k = outs.pop().unwrap();
                    let q = outs.pop().unwrap();
                    Ok((q, k, v, Some((idx_q, idx_k))))
                }
            },
        }
    }

    /// Executes QSA prep/RoPE, optional Indexer, KV update, SDPA, and output gating
    /// from pre-projected `(q_proj_out, k_proj_out, v_proj_out, idx_proj_outs)` for a single
    /// request cache (returning pre-`o_proj` gated tensor `[B, S, Hq * D]`).
    #[allow(non_snake_case, clippy::too_many_arguments)]
    pub fn attend_from_projected(
        &self,
        q_proj_out: &MlxArray,
        k_proj_out: &MlxArray,
        v_proj_out: &MlxArray,
        idx_proj_outs: Option<(&MlxArray, &MlxArray)>,
        cache: &mut QsaCache,
        rope_input: QsaRopeInput<'_>,
        rope_pos_delta: i32,
        capture_snapshot: bool,
        ancestors_mask: Option<&MlxArray>,
        defer_tree_indexer: bool,
    ) -> Result<MlxArray, MlxError> {
        let shape = q_proj_out.shape();
        let (B, S) = (shape[0], shape[1]);
        let offset = cache.kv.offset() as i32;
        cache.tree_verify_kv = None;

        let v = v_proj_out
            .reshape(&[B, S, self.n_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?; // [B, n_kv_heads, S, D]

        // 2. Single-launch fused Q/K RMSNorm + Gate split + Partial NeoX RoPE / 3D M-RoPE + Transpose
        let prep_rope = match rope_input {
            QsaRopeInput::Offset(pos_offset) => QsaPrepRope::Offset {
                offset: pos_offset,
                rope_theta: self.rope_theta,
            },
            QsaRopeInput::Positions(positions) => QsaPrepRope::Positions {
                positions,
                rope_theta: self.rope_theta,
            },
            QsaRopeInput::MRope { cos, sin } => QsaPrepRope::MRope { cos, sin },
        };
        let (q, k, gate_opt) = prep_qk_mrope_fused(
            q_proj_out,
            k_proj_out,
            &self.q_norm.weight,
            &self.k_norm.weight,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.rotary_dim,
            self.q_norm.config.eps,
            true,
            prep_rope,
        )?;
        let gate = gate_opt.expect("QSA q_has_gate=true must return gate");

        if defer_tree_indexer {
            cache.tree_verify_kv = Some(QsaKvTreeVerifySnapshot {
                prefix_len: offset as usize,
                window_len: S as usize,
                raw_k_window: k.clone(),
                raw_v_window: v.clone(),
            });
        }

        // 3. Run MQA Lightning Indexer from pre-projected Q/K
        let selection = match (&self.indexer, idx_proj_outs) {
            (Some(indexer), Some((idx_q, idx_k))) => indexer.forward_from_projected_ex(
                idx_q,
                idx_k,
                &mut cache.indexer,
                rope_input,
                rope_pos_delta,
                capture_snapshot,
                defer_tree_indexer,
            )?,
            _ => None,
        };

        // 4. Update KV cache & execute optimal dense / 2-pass quantized / direct-index sparse /
        //    zero-copy verify SDPA
        let attn_out = match (&mut cache.kv, selection) {
            (QsaKvStorage::Quantized(q_kv), None) => {
                if let Some(anc) = ancestors_mask {
                    let (keys, values) = q_kv.update_and_fetch_dequantized(&k, &v)?;
                    let kv_len = keys.dim(2);
                    verify_sdpa_fused(&q, &keys, &values, kv_len, self.scale, Some(anc))?
                } else {
                    q_kv.update_and_attend(&q, &k, &v, self.scale, S > 1)?
                }
            }
            (QsaKvStorage::Quantized(q_kv), Some(sel)) => q_kv.update_and_attend_sparse(
                &q,
                &k,
                &v,
                &sel.token_indices,
                sel.token_counts.as_ref(),
                self.scale,
            )?,
            (QsaKvStorage::Full(kv), None) => {
                let (keys, values) = kv.update_and_fetch(&k, &v)?;
                let kv_len = keys.dim(2);
                if (S <= 32 || ancestors_mask.is_some())
                    && (32..=256).contains(&self.head_dim)
                    && self.head_dim % 32 == 0
                {
                    verify_sdpa_fused(&q, &keys, &values, kv_len, self.scale, ancestors_mask)?
                } else if S == 1 {
                    fast::scaled_dot_product_attention(
                        &q, &keys, &values, self.scale, "", None, None,
                    )?
                } else if offset == 0 && ancestors_mask.is_none() {
                    fast::scaled_dot_product_attention(
                        &q, &keys, &values, self.scale, "causal", None, None,
                    )?
                } else {
                    let causal_mask = create_causal_bool_mask(S, offset, kv_len)?;
                    fast::scaled_dot_product_attention(
                        &q,
                        &keys,
                        &values,
                        self.scale,
                        "array",
                        Some(&causal_mask),
                        None,
                    )?
                }
            }
            (QsaKvStorage::Full(kv), Some(sel)) => {
                let (keys, values) = kv.update_and_fetch(&k, &v)?;
                sparse_gqa_attention(
                    &q,
                    &keys,
                    &values,
                    &sel.token_indices,
                    sel.token_counts.as_ref(),
                    self.scale,
                    None,
                )?
            }
        };

        // 5. Output gate (shapeless-compiled `out * sigmoid(gate)`)
        let out = attn_out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[B, S, self.n_heads * self.head_dim])?;
        compiled_output_gate_fn()?.call_one(&[&out, &gate])
    }

    /// QSA forward with optional `ancestors_mask` (`VerifyTree` 32-bit ancestor bitmask),
    /// carrier-safe `MaybeQuantizedLinear::grouped_forward` across Q/K/V + fused or separated
    /// BF16 `indexer.{q_proj, k_proj}`, single-launch [`prep_qk_mrope_fused`], and zero-copy
    /// [`verify_sdpa_fused`].
    #[allow(non_snake_case)]
    pub fn forward_with_tree(
        &self,
        x: &MlxArray,
        cache: &mut QsaCache,
        rope_input: QsaRopeInput<'_>,
        rope_pos_delta: i32,
        capture_snapshot: bool,
        ancestors_mask: Option<&MlxArray>,
    ) -> Result<MlxArray, MlxError> {
        let (q_proj_out, k_proj_out, v_proj_out, idx_proj_outs) =
            self.project_qkv_and_indexer(x)?;
        let gated = self.attend_from_projected(
            &q_proj_out,
            &k_proj_out,
            &v_proj_out,
            idx_proj_outs.as_ref().map(|(q, k)| (q, k)),
            cache,
            rope_input,
            rope_pos_delta,
            capture_snapshot,
            ancestors_mask,
            false,
        )?;
        self.o_proj.forward(&gated)
    }

    /// Full [`VerifyTree`] forward:
    /// - Encodes RoPE positions at `base + tree.depth[r]`
    /// - Masks sibling branches via 32-bit `tree.ancestors` in [`verify_sdpa_fused`]
    /// - Prevents sibling rows from entering `compress_ratio = 4` `QsaIndexer` compressed blocks
    /// - Records [`QsaKvTreeVerifySnapshot`] + [`QsaIndexerSpeculativeSnapshot`] for
    ///   exact non-contiguous compaction in [`QsaCache::commit_accepted_path`].
    #[allow(non_snake_case)]
    pub fn forward_with_verify_tree(
        &self,
        x: &MlxArray,
        cache: &mut QsaCache,
        tree: &VerifyTree,
        rope_pos_delta: i32,
    ) -> Result<MlxArray, MlxError> {
        let shape = x.shape();
        let (B, S) = (shape[0], shape[1]);
        tree.validate(S as usize)?;
        let base_pos = cache.kv.offset() as i32 + rope_pos_delta;
        let mut pos_vals = Vec::with_capacity((B * S) as usize);
        for _ in 0..B {
            for &depth in tree.depth.iter().take(S as usize) {
                pos_vals.push(base_pos + depth);
            }
        }
        let pos_arr = MlxArray::from_slice_i32(&pos_vals, &[B, S])?;
        let anc_arr = MlxArray::from_slice_u32(&tree.ancestors[..S as usize], &[S])?;
        let non_linear = !tree.is_linear_chain();

        let (q_proj_out, k_proj_out, v_proj_out, idx_proj_outs) =
            self.project_qkv_and_indexer(x)?;
        let gated = self.attend_from_projected(
            &q_proj_out,
            &k_proj_out,
            &v_proj_out,
            idx_proj_outs.as_ref().map(|(q, k)| (q, k)),
            cache,
            QsaRopeInput::Positions(&pos_arr),
            rope_pos_delta,
            true,
            Some(&anc_arr),
            non_linear,
        )?;
        self.o_proj.forward(&gated)
    }

    /// Batched `B >= 1` decode forward backed by [`rumlx_mlx::BatchKvCache`] (Continuous Batching, P0-13).
    ///
    /// Uses carrier-safe `MaybeQuantizedLinear::grouped_forward` for Q/K/V and single-launch
    /// [`prep_qk_mrope_fused`] for heterogeneous per-row GPU RoPE offsets (`rope_offsets[b]`).
    #[allow(non_snake_case)]
    pub fn forward_batched(
        &self,
        x: &MlxArray,
        batch_kv: &mut BatchKvCache,
        rope_offsets: &[i32],
    ) -> Result<MlxArray, MlxError> {
        let shape = x.shape();
        let (B, S) = (shape[0], shape[1]);
        if rope_offsets.len() != B as usize {
            return Err(MlxError::ShapeMismatch(format!(
                "QsaAttention::forward_batched rope_offsets len ({}) != B ({B})",
                rope_offsets.len()
            )));
        }

        let mut outs = MaybeQuantizedLinear::grouped_forward(
            &[&self.q_proj, &self.k_proj, &self.v_proj],
            x,
        )?;
        let v_proj_out = outs.pop().unwrap();
        let k_proj_out = outs.pop().unwrap();
        let q_proj_out = outs.pop().unwrap();
        let v = v_proj_out
            .reshape(&[B, S, self.n_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let mut pos_vals = Vec::with_capacity((B * S) as usize);
        for &off in rope_offsets {
            for s in 0..S {
                pos_vals.push(off + s);
            }
        }
        let positions = MlxArray::from_slice_i32(&pos_vals, &[B, S])?;
        let (q, k, gate_opt) = prep_qk_mrope_fused(
            &q_proj_out,
            &k_proj_out,
            &self.q_norm.weight,
            &self.k_norm.weight,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.rotary_dim,
            self.q_norm.config.eps,
            true,
            QsaPrepRope::Positions {
                positions: &positions,
                rope_theta: self.rope_theta,
            },
        )?;
        let gate = gate_opt.expect("QSA q_has_gate=true must return gate");

        let (keys, values) = batch_kv.update_and_fetch(&k, &v)?;
        let mask = batch_kv.make_attention_mask(S as usize)?;
        let attn_out = fast::scaled_dot_product_attention(
            &q,
            &keys,
            &values,
            self.scale,
            "array",
            Some(&mask),
            None,
        )?;

        let out = attn_out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[B, S, self.n_heads * self.head_dim])?;
        let gated = compiled_output_gate_fn()?.call_one(&[&out, &gate])?;
        self.o_proj.forward(&gated)
    }
}

/// Builds a boolean causal attention mask `[1, 1, S, kv_len]` where query `i` (at
/// position `offset + i`) attends to key `j` iff `j <= offset + i`.
pub fn create_causal_bool_mask(seq_len: i32, offset: i32, kv_len: i32) -> Result<MlxArray, MlxError> {
    let q_pos = MlxArray::arange(offset as f64, (offset + seq_len) as f64, 1.0, Dtype::Int32)?
        .reshape(&[1, 1, seq_len, 1])?;
    let k_pos = MlxArray::arange(0.0, kv_len as f64, 1.0, Dtype::Int32)?
        .reshape(&[1, 1, 1, kv_len])?;
    ops::less_equal(&k_pos, &q_pos)
}

/// Converts sparse [`QsaSelection`] into a dense causal boolean mask `[B, 1, S, kv_len]`
/// (retained for backward compatibility & reference testing).
#[allow(non_snake_case)]
pub fn build_selection_mask(sel: &QsaSelection, kv_len: i32) -> Result<MlxArray, MlxError> {
    let shape = sel.token_indices.shape();
    let (B, S) = (shape[0], shape[1]);
    let sentinel = MlxArray::from_i32(kv_len);
    let tok_safe = ops::where_cond(&sel.valid_mask, &sel.token_indices, &sentinel)?;
    let keep = MlxArray::zeros(&[B, S, kv_len + 1], Dtype::Bool)?;
    let trues = ops::broadcast_to(&MlxArray::from_bool(true), &tok_safe.shape())?;
    let keep = ops::put_along_axis(&keep, &tok_safe, &trues, -1)?;
    keep.slice_axis(2, 0, kv_len)?.reshape(&[B, 1, S, kv_len])
}
