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

use rumlx_mlx::kernels::{
    QsaPrepRope, VerifyTree, prep_qk_mrope_fused, qsa_indexer_score_topk, sparse_gqa_attention,
    verify_sdpa_fused,
};
use rumlx_mlx::{
    BatchKvCache, CompiledFn, Dtype, GgufArchive, GgufQuantFormat, GgufTensorClass, KvCache,
    KvQuantFormat, Linear, MaybeQuantizedLinear, MlxArray, MlxError, Nvfp4KvCache,
    QuantizedKvCache, RmsNorm, RmsNormConfig, SafetensorsLoader, fast, ladder_capacity, ops,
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
    Nvfp4(Nvfp4KvCache),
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

    /// Creates a [`QsaKvStorage`] for an explicit [`KvQuantFormat`] (`Full`, `Affine4`,
    /// `Affine8`, `Nvfp4Gqa8`, `Nvfp4Gqa12`) with optional asymmetric affine bit-widths & RHT.
    pub fn new_with_format(
        format: KvQuantFormat,
        k_bits: Option<i32>,
        v_bits: Option<i32>,
        use_rht: bool,
        rht_seed: u64,
    ) -> Self {
        match format {
            KvQuantFormat::Nvfp4Gqa8 => {
                Self::Nvfp4(Nvfp4KvCache::new_gqa8().with_geometric_growth(true))
            }
            KvQuantFormat::Nvfp4Gqa12 => {
                Self::Nvfp4(Nvfp4KvCache::new_gqa12().with_geometric_growth(true))
            }
            KvQuantFormat::Affine4 => Self::new_with_options(
                k_bits.or(Some(4)),
                v_bits.or(Some(4)),
                use_rht,
                rht_seed,
            ),
            KvQuantFormat::Affine8 => Self::new_with_options(
                k_bits.or(Some(8)),
                v_bits.or(Some(8)),
                use_rht,
                rht_seed,
            ),
            KvQuantFormat::Full => Self::new_with_options(k_bits, v_bits, use_rht, rht_seed),
        }
    }

    /// Returns the concrete [`KvQuantFormat`] of this storage layer.
    pub fn kv_format(&self) -> KvQuantFormat {
        match self {
            Self::Full(_) => KvQuantFormat::Full,
            Self::Quantized(q) => KvQuantFormat::from_legacy_bits(Some(q.k_bits)),
            Self::Nvfp4(n) => n.format,
        }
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
            Self::Nvfp4(c) => c.offset,
        }
    }

    pub fn max_capacity(&self) -> Option<usize> {
        match self {
            Self::Full(c) => c.max_capacity,
            Self::Quantized(c) => c.max_capacity,
            Self::Nvfp4(c) => c.max_capacity,
        }
    }

    pub fn set_max_capacity(&mut self, max_capacity: Option<usize>) {
        match self {
            Self::Full(c) => c.set_max_capacity(max_capacity),
            Self::Quantized(c) => c.set_max_capacity(max_capacity),
            Self::Nvfp4(c) => c.set_max_capacity(max_capacity),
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
            Self::Nvfp4(c) => c.reserve_capacity(min_capacity, batch, n_kv_heads, head_dim),
        }
    }

    /// Appends all backing MLX arrays for this layer's KV cache into `out` for batched `eval()`.
    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        match self {
            Self::Full(c) => c.collect_eval_arrays(out),
            Self::Quantized(c) => c.collect_eval_arrays(out),
            Self::Nvfp4(c) => c.collect_eval_arrays(out),
        }
    }

    /// Returns the active `(keys, values)` views when backed by full-precision [`KvCache`].
    pub fn fetch_full(&self) -> Result<Option<(MlxArray, MlxArray)>, MlxError> {
        match self {
            Self::Full(c) => c.fetch(),
            Self::Quantized(_) | Self::Nvfp4(_) => Ok(None),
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
            Self::Nvfp4(c) => c.update_and_fetch_dequantized(new_keys, new_values),
        }
    }

    pub fn trim(&mut self, n: usize) {
        match self {
            Self::Full(c) => c.trim(n),
            Self::Quantized(c) => c.trim(n),
            Self::Nvfp4(c) => c.trim(n),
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
            Self::Nvfp4(c) => {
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
            Self::Nvfp4(c) => Ok(Self::Nvfp4(c.deep_copy()?)),
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::Full(c) => c.reset(),
            Self::Quantized(c) => c.reset(),
            Self::Nvfp4(c) => c.reset(),
        }
    }

    pub fn reset_keep_capacity(&mut self) {
        match self {
            Self::Full(c) => c.reset_keep_capacity(),
            Self::Quantized(c) => c.reset_keep_capacity(),
            Self::Nvfp4(c) => c.reset_keep_capacity(),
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
            Self::Nvfp4(_) => {
                // Exact 4.5 bpw: 8B E2M1 codes + 1B E4M3 scale per 16 values = 9/16 B/elem per tensor.
                let per_tensor = (per_tensor_elems / 2) + (per_tensor_elems / 16);
                toks * per_tensor * 2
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

    pub fn new_with_format(
        format: KvQuantFormat,
        k_bits: Option<i32>,
        v_bits: Option<i32>,
        use_rht: bool,
        rht_seed: u64,
    ) -> Self {
        Self {
            kv: QsaKvStorage::new_with_format(format, k_bits, v_bits, use_rht, rht_seed),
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
            let is_contiguous_prefix = accepted_rows.iter().enumerate().all(|(i, &r)| r == i);
            if is_contiguous_prefix {
                self.kv.truncate(kv_snap.prefix_len + accepted_rows.len());
            } else {
                self.kv.truncate(kv_snap.prefix_len);
                let k_acc = ops::take_axis(&kv_snap.raw_k_window, &path_idx, 2)?.contiguous()?;
                let v_acc = ops::take_axis(&kv_snap.raw_v_window, &path_idx, 2)?.contiguous()?;
                match &mut self.kv {
                    QsaKvStorage::Full(kv) => {
                        let _ = kv.update_and_fetch(&k_acc, &v_acc)?;
                    }
                    QsaKvStorage::Quantized(q_kv) => {
                        let _ = q_kv.update_and_fetch_quantized(&k_acc, &v_acc)?;
                    }
                    QsaKvStorage::Nvfp4(nv_kv) => {
                        nv_kv.commit_accepted_path(kv_snap.prefix_len, accepted_rows)?;
                    }
                }
            }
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
        let projection = if loader.has_linear(&format!("{prefix}.index_qk_proj")) {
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

    /// Loads `blk.{i}.indexer.*` from a native `qwen4exp` GGUF archive, keeping separate
    /// BF16 `indexer.{q_proj, k_proj}` cleanly isolated from quantized Q/K/V carriers and
    /// using 1-centered RMSNorms (`zero_centered_unshifted = false`).
    pub fn load_from_gguf(
        archive: &GgufArchive,
        prefix: &str,
        config: &Qwen4TextConfig,
        rope_theta: f32,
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
            zero_centered_unshifted: false,
            group_size: None,
            compute_f32: false,
        };

        let load_proj = |name: &str| -> Result<MaybeQuantizedLinear, MlxError> {
            let info = archive.index().tensor(name).ok_or_else(|| {
                MlxError::InvalidArg(format!("GGUF QSA indexer projection missing: `{name}`"))
            })?;
            match rumlx_mlx::gguf::classify_tensor(info) {
                GgufTensorClass::NativeFloat => Ok(MaybeQuantizedLinear::Dense(
                    Linear::from_weights(archive.load_native_float(name)?, None),
                )),
                GgufTensorClass::SmallQuantDequant => Ok(MaybeQuantizedLinear::Dense(
                    Linear::from_weights(
                        archive.load_small_quant_dequant(name, Dtype::BFloat16)?,
                        None,
                    ),
                )),
                GgufTensorClass::MdggPlanar
                    if info.dims.len() == 2
                        && (info.dims[1] as usize).is_multiple_of(64)
                        && GgufQuantFormat::from_ggml_type(info.ggml_type, info.dims[0] as usize)
                            .is_ok() =>
                {
                    if matches!(
                        info.ggml_type,
                        rumlx_core::gguf_meta::GgmlType::BF16
                            | rumlx_core::gguf_meta::GgmlType::F16
                            | rumlx_core::gguf_meta::GgmlType::F32
                    ) {
                        Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(
                            archive.load_native_float(name)?,
                            None,
                        )))
                    } else {
                        Ok(MaybeQuantizedLinear::Gguf(archive.load_mdgg_linear(name)?))
                    }
                }
                _ => Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(
                    archive.load_native_float(name)?,
                    None,
                ))),
            }
        };

        let projection = QsaIndexerProjection::Separate {
            q_proj: load_proj(&format!("{prefix}.q_proj.weight"))?,
            k_proj: load_proj(&format!("{prefix}.k_proj.weight"))?,
        };
        let q_layernorm = RmsNorm::from_weight(
            archive.load_native_float(&format!("{prefix}.q_norm.weight"))?,
            norm_cfg,
        )?;
        let k_layernorm = RmsNorm::from_weight(
            archive.load_native_float(&format!("{prefix}.k_norm.weight"))?,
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

    /// Applies `q_layernorm` + RoPE to projected indexer queries `[B, S, n_heads, head_dim]`,
    /// returning `[B, n_heads, S, head_dim]`.
    #[allow(non_snake_case)]
    fn prepare_queries(
        &self,
        q_raw: &MlxArray,
        rope_input: QsaRopeInput<'_>,
        B: i32,
        S: i32,
    ) -> Result<MlxArray, MlxError> {
        let q_normed = self
            .q_layernorm
            .forward(q_raw)?
            .transpose_axes(&[0, 2, 1, 3])?; // [B, n_heads, S, D]
        match rope_input {
            QsaRopeInput::Offset(pos_offset) => fast::rope(
                &q_normed,
                self.rotary_dim,
                false,
                Some(self.rope_theta),
                1.0,
                pos_offset,
                None,
            ),
            QsaRopeInput::Positions(positions) => {
                let half_dim = self.rotary_dim / 2;
                let inv_vals: Vec<f32> = (0..half_dim)
                    .map(|i| {
                        let exp = (2 * i) as f64 / (self.rotary_dim as f64);
                        (1.0 / (self.rope_theta as f64).powf(exp)) as f32
                    })
                    .collect();
                let inv = MlxArray::from_slice_f32(&inv_vals, &[1, 1, half_dim])?;
                let pos_f = positions.astype(Dtype::Float32)?.reshape(&[B, S, 1])?;
                let half_ang = pos_f.mul(&inv)?;
                let ang = ops::concatenate(&[&half_ang, &half_ang], -1)?;
                let (q_rot, _) =
                    apply_partial_mrope(&q_normed, None, &ops::cos(&ang)?, &ops::sin(&ang)?)?;
                Ok(q_rot)
            }
            QsaRopeInput::MRope { cos, sin } => {
                let (q_rot, _) = apply_partial_mrope(&q_normed, None, cos, sin)?;
                Ok(q_rot)
            }
        }
    }

    /// Extended indexer forward supporting `defer_tree_ingest`: when `true` ([`VerifyTree`]),
    /// captures the pre-verify snapshot & `raw_k_window` WITHOUT mutating compressed blocks
    /// or `tail`, while still executing sparse block retrieval (`qsa_indexer_score_topk`) over
    /// committed history + per-node ancestor-chain cross-boundary blocks whenever visible
    /// length exceeds `self.token_budget`.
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
        self.forward_from_projected_with_tree(
            q_raw,
            raw_k,
            cache,
            rope_input,
            rope_pos_delta,
            capture_snapshot,
            defer_tree_ingest,
            None,
        )
    }

    /// Full tree-aware indexer forward: when `defer_tree_ingest == true`, skips mutating
    /// `cache` (`self.ingest_raw_keys`) so sibling branches never contaminate `compress_ratio = 4`
    /// blocks, yet still runs `qsa_indexer_score_topk` over committed history blocks plus
    /// temporary ancestor-chain cross-boundary blocks when visible length `> self.token_budget`,
    /// returning exact physical KV indices (history + tree ancestors) for direct-index sparse SDPA.
    #[allow(non_snake_case, clippy::too_many_arguments)]
    pub fn forward_from_projected_with_tree(
        &self,
        q_raw: &MlxArray,
        raw_k: &MlxArray,
        cache: &mut QsaIndexerCache,
        rope_input: QsaRopeInput<'_>,
        rope_pos_delta: i32,
        capture_snapshot: bool,
        defer_tree_ingest: bool,
        verify_tree: Option<&VerifyTree>,
    ) -> Result<Option<QsaSelection>, MlxError> {
        let shape = raw_k.shape();
        let (B, S) = (shape[0], shape[1]);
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
            return self.select_sparse_deferred_tree(
                q_raw,
                raw_k,
                cache,
                rope_input,
                rope_pos_delta,
                verify_tree,
                B,
                S,
            );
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

        let q = self.prepare_queries(q_raw, rope_input, B, S)?;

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

    /// Deferred-ingest tree sparse selection: leaves `cache` completely untouched (preventing
    /// sibling branches from entering `compress_ratio = 4` blocks), yet computes exact Top-K
    /// sparse selection over committed history blocks + per-node ancestor-chain cross-boundary
    /// blocks whenever `max_visible_len > self.token_budget`.
    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn select_sparse_deferred_tree(
        &self,
        q_raw: &MlxArray,
        raw_k: &MlxArray,
        cache: &QsaIndexerCache,
        rope_input: QsaRopeInput<'_>,
        rope_pos_delta: i32,
        verify_tree: Option<&VerifyTree>,
        B: i32,
        S: i32,
    ) -> Result<Option<QsaSelection>, MlxError> {
        let s_usize = S as usize;
        let mut chains: Vec<Vec<usize>> = Vec::with_capacity(s_usize);
        if let Some(tree) = verify_tree {
            tree.validate(s_usize)?;
            for row in 0..s_usize {
                let mut chain = Vec::with_capacity(tree.depth[row] as usize + 1);
                let mut cur = row as i32;
                while cur >= 0 {
                    chain.push(cur as usize);
                    cur = tree.parent[cur as usize];
                }
                chain.reverse();
                chains.push(chain);
            }
        } else {
            for row in 0..s_usize {
                chains.push((0..=row).collect());
            }
        }

        let prefix_len = cache.total_len;
        let r = self.compress_ratio.max(1);
        let prev_blocks = cache.num_blocks();
        let prev_tail_len = cache.tail.as_ref().map(|t| t.dim(1)).unwrap_or(0);

        let visible_lens: Vec<i32> = chains
            .iter()
            .map(|ch| prefix_len + ch.len() as i32)
            .collect();
        let max_visible_len = visible_lens.iter().copied().max().unwrap_or(prefix_len);
        if max_visible_len <= self.token_budget {
            return Ok(None);
        }

        let n_comps: Vec<i32> = visible_lens.iter().map(|&vl| vl / r).collect();
        let extra_blocks: Vec<i32> = chains
            .iter()
            .map(|ch| (prev_tail_len + ch.len() as i32) / r)
            .collect();
        let rem_tails: Vec<i32> = chains
            .iter()
            .map(|ch| (prev_tail_len + ch.len() as i32) % r)
            .collect();
        let max_extra = extra_blocks.iter().copied().max().unwrap_or(0);
        let min_n_comp = n_comps.iter().copied().min().unwrap_or(0);

        let phys_pos = |row: usize, logical_p: i32| -> i32 {
            if logical_p < prefix_len {
                logical_p
            } else {
                let j = (logical_p - prefix_len) as usize;
                prefix_len + chains[row][j] as i32
            }
        };

        let q = self.prepare_queries(q_raw, rope_input, B, S)?;

        let tail_slots = (r - 1).max(0);
        let max_selected = self.block_topk * r + tail_slots;

        let tail_toks = if tail_slots > 0 {
            let mut tail_vals = vec![0i32; s_usize * tail_slots as usize];
            for row in 0..s_usize {
                let tail_base = n_comps[row] * r;
                for t in 0..rem_tails[row] {
                    tail_vals[row * tail_slots as usize + t as usize] =
                        phys_pos(row, tail_base + t);
                }
            }
            let t_arr = MlxArray::from_slice_i32(&tail_vals, &[1, S, tail_slots])?;
            if B > 1 {
                ops::broadcast_to(&t_arr, &[B, S, tail_slots])?
            } else {
                t_arr
            }
        } else {
            MlxArray::zeros(&[B, S, 0], Dtype::Int32)?
        };

        let mut counts_1b = Vec::with_capacity(s_usize);
        for row in 0..s_usize {
            let c = (n_comps[row].min(self.block_topk) * r + rem_tails[row]).min(max_selected);
            counts_1b.push(c);
        }
        let mut counts_all = Vec::with_capacity((B as usize) * s_usize);
        for _ in 0..B {
            counts_all.extend_from_slice(&counts_1b);
        }
        let token_counts = MlxArray::from_slice_i32(&counts_all, &[B, S])?;

        // Stage 1: Score shared committed history blocks `0..prev_blocks` in ONE fused kernel call.
        let k_hist = prev_blocks.min(self.block_topk);
        let hist_blocks_opt = cache.active_blocks()?;
        let hist_topk_opt = if prev_blocks > 0 {
            let hist_blocks = hist_blocks_opt.as_ref().ok_or_else(|| {
                MlxError::InvalidArg(
                    "QsaIndexer expected compressed blocks when prev_blocks > 0".into(),
                )
            })?;
            let hist_offsets = vec![prev_blocks * r; B as usize];
            Some(qsa_indexer_score_topk(
                &q,
                hist_blocks,
                &hist_offsets,
                r,
                self.block_topk,
                prev_blocks * r,
            )?)
        } else {
            None
        };

        let token_indices = if max_extra == 0 && min_n_comp >= self.block_topk {
            // Fast path: no tree node crosses a `compress_ratio` block boundary and all rows
            // already have `>= block_topk` committed historical blocks.
            let hist_topk = hist_topk_opt.as_ref().unwrap();
            let blk_toks = hist_topk
                .token_indices
                .slice_axis(2, 0, self.block_topk * r)?;
            if tail_slots > 0 {
                ops::concatenate(&[&blk_toks, &tail_toks], 2)?
            } else {
                blk_toks
            }
        } else {
            // Build temporary per-row cross-boundary / in-tree compressed blocks along each node's
            // exact ancestor chain (never mutating `cache`), then run ONE batched Stage-2 Top-K
            // over `TopK(committed_history) U extra_blocks(row)`.
            let extra_blk_keys_opt = if max_extra > 0 {
                let pool_src = match &cache.tail {
                    Some(prev_tail) => ops::concatenate(&[prev_tail, raw_k], 1)?,
                    None => raw_k.clone(),
                };
                let mut gather_idx = vec![0i32; s_usize * (max_extra as usize) * (r as usize)];
                for (row, &eb) in extra_blocks.iter().enumerate() {
                    for e in 0..eb {
                        for j in 0..r {
                            let step_in_comb = e * r + j;
                            let src_idx = if step_in_comb < prev_tail_len {
                                step_in_comb
                            } else {
                                let ch_step = (step_in_comb - prev_tail_len) as usize;
                                prev_tail_len + chains[row][ch_step] as i32
                            };
                            let flat =
                                ((row * max_extra as usize + e as usize) * r as usize) + j as usize;
                            gather_idx[flat] = src_idx;
                        }
                    }
                }
                let idx_arr = MlxArray::from_slice_i32(&gather_idx, &[S * max_extra * r])?;
                let gathered = ops::take_axis(&pool_src, &idx_arr, 1)?;
                let complete = gathered.reshape(&[B * S, max_extra, r, self.head_dim])?;
                let pooled = complete
                    .astype(Dtype::Float32)?
                    .mean_axis(2, false)?
                    .astype(raw_k.dtype())?;
                let normed = self.k_layernorm.forward(&pooled)?;
                let normed_4d = normed.reshape(&[B * S, 1, max_extra, self.head_dim])?;

                let roped = if prev_tail_len > 0
                    && let Some((ref tc, ref ts)) = cache.tail_mrope
                {
                    let b0_cos = tc.slice_axis(1, 0, 1)?; // [B, 1, rot]
                    let b0_sin = ts.slice_axis(1, 0, 1)?;
                    let (cos_all, sin_all) = if max_extra == 1 {
                        let c = ops::broadcast_to(
                            &b0_cos.expand_dims(1)?,
                            &[B, S, 1, self.rotary_dim],
                        )?
                        .reshape(&[B * S, 1, self.rotary_dim])?;
                        let s = ops::broadcast_to(
                            &b0_sin.expand_dims(1)?,
                            &[B, S, 1, self.rotary_dim],
                        )?
                        .reshape(&[B * S, 1, self.rotary_dim])?;
                        (c, s)
                    } else {
                        let (rem_c, rem_s) = compute_batched_rope_cos_sin(
                            &[(prev_blocks + 1) * r + rope_pos_delta],
                            max_extra - 1,
                            r,
                            self.rotary_dim,
                            self.rope_theta,
                        )?;
                        let b0_c_bs = ops::broadcast_to(
                            &b0_cos.expand_dims(1)?,
                            &[B, S, 1, self.rotary_dim],
                        )?
                        .reshape(&[B * S, 1, self.rotary_dim])?;
                        let b0_s_bs = ops::broadcast_to(
                            &b0_sin.expand_dims(1)?,
                            &[B, S, 1, self.rotary_dim],
                        )?
                        .reshape(&[B * S, 1, self.rotary_dim])?;
                        let rem_c_bs =
                            ops::broadcast_to(&rem_c, &[B * S, max_extra - 1, self.rotary_dim])?;
                        let rem_s_bs =
                            ops::broadcast_to(&rem_s, &[B * S, max_extra - 1, self.rotary_dim])?;
                        (
                            ops::concatenate(&[&b0_c_bs, &rem_c_bs], 1)?,
                            ops::concatenate(&[&b0_s_bs, &rem_s_bs], 1)?,
                        )
                    };
                    let (rot, _) = apply_partial_mrope(&normed_4d, None, &cos_all, &sin_all)?;
                    rot.reshape(&[B * S, max_extra, self.head_dim])?
                } else if rope_pos_delta == 0 {
                    fast::rope(
                        &normed_4d,
                        self.rotary_dim,
                        false,
                        Some(self.rope_theta),
                        r as f32,
                        prev_blocks,
                        None,
                    )?
                    .reshape(&[B * S, max_extra, self.head_dim])?
                } else if max_extra == 1 {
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
                    .reshape(&[B * S, max_extra, self.head_dim])?
                } else {
                    let start_pos = prev_blocks * r + rope_pos_delta;
                    let (b_cos, b_sin) = compute_batched_rope_cos_sin(
                        &[start_pos],
                        max_extra,
                        r,
                        self.rotary_dim,
                        self.rope_theta,
                    )?;
                    let b_cos = ops::broadcast_to(&b_cos, &[B * S, max_extra, self.rotary_dim])?;
                    let b_sin = ops::broadcast_to(&b_sin, &[B * S, max_extra, self.rotary_dim])?;
                    let (rot, _) = apply_partial_mrope(&normed_4d, None, &b_cos, &b_sin)?;
                    rot.reshape(&[B * S, max_extra, self.head_dim])?
                };
                Some(roped)
            } else {
                None
            };

            let (hist_cand_opt, hist_phys_opt) = if k_hist > 0 {
                let hist_blocks = hist_blocks_opt.as_ref().unwrap();
                let hist_blk_ids = hist_topk_opt
                    .as_ref()
                    .unwrap()
                    .block_indices
                    .slice_axis(2, 0, k_hist)?;
                let hist_blk_ids_safe = ops::maximum(&hist_blk_ids, &MlxArray::from_i32(0))?;
                let flat_ids = hist_blk_ids_safe.reshape(&[B, S * k_hist, 1])?;
                let flat_ids_d = ops::broadcast_to(&flat_ids, &[B, S * k_hist, self.head_dim])?;
                let hist_cand = ops::take_along_axis(hist_blocks, &flat_ids_d, 1)?
                    .reshape(&[B * S, k_hist, self.head_dim])?;
                let r_offs = MlxArray::arange(0.0, r as f64, 1.0, Dtype::Int32)?
                    .reshape(&[1, 1, 1, r])?;
                let hist_phys = hist_blk_ids_safe
                    .expand_dims(-1)?
                    .mul(&MlxArray::from_i32(r))?
                    .add(&r_offs)?;
                (Some(hist_cand), Some(hist_phys))
            } else {
                (None, None)
            };

            let extra_phys_opt = if max_extra > 0 {
                let mut ep_vals = vec![0i32; s_usize * (max_extra as usize) * (r as usize)];
                for (row, &eb) in extra_blocks.iter().enumerate() {
                    for e in 0..eb {
                        for j in 0..r {
                            let lp = (prev_blocks + e) * r + j;
                            let flat =
                                ((row * max_extra as usize + e as usize) * r as usize) + j as usize;
                            ep_vals[flat] = phys_pos(row, lp);
                        }
                    }
                }
                let ep = MlxArray::from_slice_i32(&ep_vals, &[1, S, max_extra, r])?;
                let ep_b = if B > 1 {
                    ops::broadcast_to(&ep, &[B, S, max_extra, r])?
                } else {
                    ep
                };
                Some(ep_b)
            } else {
                None
            };

            let n_cand = k_hist + max_extra;
            let cand_blocks = match (hist_cand_opt, extra_blk_keys_opt) {
                (Some(h), Some(e)) => ops::concatenate(&[&h, &e], 1)?,
                (Some(h), None) => h,
                (None, Some(e)) => e,
                (None, None) => unreachable!("max_visible_len > token_budget implies n_cand > 0"),
            };
            let cand_phys_toks = match (hist_phys_opt, extra_phys_opt) {
                (Some(h), Some(e)) => ops::concatenate(&[&h, &e], 2)?,
                (Some(h), None) => h,
                (None, Some(e)) => e,
                (None, None) => unreachable!(),
            };

            let q_bs = q
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[B * S, self.n_heads, 1, self.head_dim])?;
            let mut stage2_offsets = Vec::with_capacity((B * S) as usize);
            for _ in 0..B {
                for &eb in &extra_blocks {
                    let nc = k_hist + eb;
                    stage2_offsets.push(if nc > 0 { nc * r - 1 } else { 0 });
                }
            }
            let stage2 = qsa_indexer_score_topk(
                &q_bs,
                &cand_blocks,
                &stage2_offsets,
                r,
                self.block_topk,
                n_cand * r,
            )?;

            let sel_c = stage2.block_indices.reshape(&[B * S, self.block_topk])?;
            let sel_c_safe = ops::maximum(&sel_c, &MlxArray::from_i32(0))?;
            let cand_phys_flat = cand_phys_toks.reshape(&[B * S, n_cand, r])?;
            let sel_idx_3d = ops::broadcast_to(
                &sel_c_safe.expand_dims(-1)?,
                &[B * S, self.block_topk, r],
            )?;
            let blk_toks = ops::take_along_axis(&cand_phys_flat, &sel_idx_3d, 1)?
                .reshape(&[B, S, self.block_topk * r])?;
            let sparse_toks = if tail_slots > 0 {
                ops::concatenate(&[&blk_toks, &tail_toks], 2)?
            } else {
                blk_toks
            };

            if min_n_comp < self.block_topk {
                let mut full_vals = vec![0i32; s_usize * max_selected as usize];
                let mut full_mask = vec![false; s_usize];
                for row in 0..s_usize {
                    if n_comps[row] < self.block_topk {
                        full_mask[row] = true;
                        let vl = visible_lens[row].min(max_selected);
                        for lp in 0..vl {
                            full_vals[row * max_selected as usize + lp as usize] =
                                phys_pos(row, lp);
                        }
                    }
                }
                let full_arr = MlxArray::from_slice_i32(&full_vals, &[1, S, max_selected])?;
                let full_arr_b = if B > 1 {
                    ops::broadcast_to(&full_arr, &[B, S, max_selected])?
                } else {
                    full_arr
                };
                let mask_arr = MlxArray::from_slice_bool(&full_mask, &[1, S, 1])?;
                ops::where_cond(&mask_arr, &full_arr_b, &sparse_toks)?
            } else {
                sparse_toks
            }
        };

        let pos_grid = MlxArray::arange(0.0, max_selected as f64, 1.0, Dtype::Int32)?
            .reshape(&[1, 1, max_selected])?;
        let valid_mask = ops::less(&pos_grid, &token_counts.expand_dims(-1)?)?;

        Ok(Some(QsaSelection {
            token_indices,
            valid_mask,
            token_counts: Some(token_counts),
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

/// Load-time concatenated homogeneous affine quantized input projection for [`QsaAttention`].
#[derive(Debug, Clone)]
pub enum QsaFusedInProj {
    /// Homogeneous `[q_proj, k_proj, v_proj]` (used when `indexer` is absent or mixed-carrier BF16).
    Qkv {
        fused: rumlx_mlx::QuantizedLinear,
        q_dim: i32,
        k_dim: i32,
        v_dim: i32,
    },
    /// Homogeneous `[q_proj, k_proj, v_proj, index_qk_proj]` in a single launch.
    QkvIdxFused {
        fused: rumlx_mlx::QuantizedLinear,
        q_dim: i32,
        k_dim: i32,
        v_dim: i32,
        idx_dim: i32,
    },
    /// Homogeneous `[q_proj, k_proj, v_proj, indexer.q_proj, indexer.k_proj]` in a single launch.
    QkvIdxSep {
        fused: rumlx_mlx::QuantizedLinear,
        q_dim: i32,
        k_dim: i32,
        v_dim: i32,
        idx_q_dim: i32,
        idx_k_dim: i32,
    },
}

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
    pub fused_in_proj: Option<QsaFusedInProj>,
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
            fused_in_proj: None,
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
        let indexer = if loader.has_linear(&format!("{idx_prefix}.index_qk_proj"))
            || (loader.has_linear(&format!("{idx_prefix}.q_proj"))
                && loader.has_linear(&format!("{idx_prefix}.k_proj")))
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

        let mut attn = Self {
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
            fused_in_proj: None,
        };
        let _ = attn.try_fuse_in_proj()?;
        Ok(attn)
    }

    /// Loads `blk.{layer_idx}.attn_*` + optional separate BF16 `blk.{layer_idx}.indexer.*`
    /// from a native `qwen4exp` GGUF archive (1-centered RMSNorms, mixed quantized Q/K/V + BF16 indexer).
    pub fn load_from_gguf(
        archive: &GgufArchive,
        blk_prefix: &str,
        config: &Qwen4TextConfig,
        rope_theta: f32,
    ) -> Result<Self, MlxError> {
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;
        let rotary_dim = config.rotary_dim();

        // GGUF qwen4exp norms are 1-centered (`zero_centered_unshifted = false`).
        let norm_cfg = RmsNormConfig {
            eps: config.rms_norm_eps,
            zero_centered_unshifted: false,
            group_size: None,
            compute_f32: false,
        };

        let load_proj = |name: &str| -> Result<MaybeQuantizedLinear, MlxError> {
            let info = archive.index().tensor(name).ok_or_else(|| {
                MlxError::InvalidArg(format!("GGUF QSA projection missing: `{name}`"))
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
                GgufTensorClass::SmallQuantDequant => Ok(MaybeQuantizedLinear::Dense(
                    Linear::from_weights(
                        archive.load_small_quant_dequant(name, Dtype::BFloat16)?,
                        None,
                    ),
                )),
                _ => Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(
                    archive.load_native_float(name)?,
                    None,
                ))),
            }
        };

        let q_proj = load_proj(&format!("{blk_prefix}.attn_q.weight"))?;
        let k_proj = load_proj(&format!("{blk_prefix}.attn_k.weight"))?;
        let v_proj = load_proj(&format!("{blk_prefix}.attn_v.weight"))?;
        let o_proj = load_proj(&format!("{blk_prefix}.attn_output.weight"))?;
        let q_norm = RmsNorm::from_weight(
            archive.load_native_float(&format!("{blk_prefix}.attn_q_norm.weight"))?,
            norm_cfg,
        )?;
        let k_norm = RmsNorm::from_weight(
            archive.load_native_float(&format!("{blk_prefix}.attn_k_norm.weight"))?,
            norm_cfg,
        )?;

        let idx_prefix = format!("{blk_prefix}.indexer");
        let indexer = if archive
            .index()
            .tensor(&format!("{idx_prefix}.q_proj.weight"))
            .is_some()
            && archive
                .index()
                .tensor(&format!("{idx_prefix}.k_proj.weight"))
                .is_some()
        {
            Some(QsaIndexer::load_from_gguf(
                archive,
                &idx_prefix,
                config,
                rope_theta,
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
            fused_in_proj: None,
        })
    }

    /// Attempts load-time concatenation of homogeneous unbiased `QuantMode::Affine`
    /// `{q_proj, k_proj, v_proj}` (plus `indexer` projections when also homogeneous!)
    /// into a single `QuantizedLinear`, replacing individual fields with zero-copy views.
    ///
    /// Mixed carriers (e.g. GGUF BF16 indexer with quantized Q/K/V) cleanly retain
    /// independent indexer projection while still fusing homogeneous Q/K/V!
    pub fn try_fuse_in_proj(&mut self) -> Result<bool, MlxError> {
        if let Some(ref mut idx) = self.indexer {
            match &mut idx.projection {
                QsaIndexerProjection::Fused(idx_qk) => {
                    if let Some((fused, mut views, dims)) =
                        rumlx_mlx::QuantizedLinear::try_concat_homogeneous(&[
                            &self.q_proj,
                            &self.k_proj,
                            &self.v_proj,
                            idx_qk,
                        ])?
                    {
                        *idx_qk = MaybeQuantizedLinear::Quantized(views.pop().unwrap());
                        self.v_proj = MaybeQuantizedLinear::Quantized(views.pop().unwrap());
                        self.k_proj = MaybeQuantizedLinear::Quantized(views.pop().unwrap());
                        self.q_proj = MaybeQuantizedLinear::Quantized(views.pop().unwrap());
                        self.fused_in_proj = Some(QsaFusedInProj::QkvIdxFused {
                            fused,
                            q_dim: dims[0],
                            k_dim: dims[1],
                            v_dim: dims[2],
                            idx_dim: dims[3],
                        });
                        return Ok(true);
                    }
                }
                QsaIndexerProjection::Separate { q_proj, k_proj } => {
                    if let Some((fused, mut views, dims)) =
                        rumlx_mlx::QuantizedLinear::try_concat_homogeneous(&[
                            &self.q_proj,
                            &self.k_proj,
                            &self.v_proj,
                            q_proj,
                            k_proj,
                        ])?
                    {
                        *k_proj = MaybeQuantizedLinear::Quantized(views.pop().unwrap());
                        *q_proj = MaybeQuantizedLinear::Quantized(views.pop().unwrap());
                        self.v_proj = MaybeQuantizedLinear::Quantized(views.pop().unwrap());
                        self.k_proj = MaybeQuantizedLinear::Quantized(views.pop().unwrap());
                        self.q_proj = MaybeQuantizedLinear::Quantized(views.pop().unwrap());
                        self.fused_in_proj = Some(QsaFusedInProj::QkvIdxSep {
                            fused,
                            q_dim: dims[0],
                            k_dim: dims[1],
                            v_dim: dims[2],
                            idx_q_dim: dims[3],
                            idx_k_dim: dims[4],
                        });
                        return Ok(true);
                    }
                }
            }
        }

        if let Some((fused, mut views, dims)) =
            rumlx_mlx::QuantizedLinear::try_concat_homogeneous(&[
                &self.q_proj,
                &self.k_proj,
                &self.v_proj,
            ])?
        {
            self.v_proj = MaybeQuantizedLinear::Quantized(views.pop().unwrap());
            self.k_proj = MaybeQuantizedLinear::Quantized(views.pop().unwrap());
            self.q_proj = MaybeQuantizedLinear::Quantized(views.pop().unwrap());
            self.fused_in_proj = Some(QsaFusedInProj::Qkv {
                fused,
                q_dim: dims[0],
                k_dim: dims[1],
                v_dim: dims[2],
            });
            return Ok(true);
        }

        self.fused_in_proj = None;
        Ok(false)
    }

    #[inline]
    pub fn is_in_proj_fused(&self) -> bool {
        self.fused_in_proj.is_some()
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

        if let Some(ref fused_in) = self.fused_in_proj {
            match (fused_in, &self.indexer) {
                (
                    QsaFusedInProj::QkvIdxFused {
                        fused,
                        q_dim,
                        k_dim,
                        v_dim,
                        idx_dim,
                    },
                    Some(idx),
                ) => {
                    let all = fused.forward(x)?;
                    let o1 = *q_dim;
                    let o2 = o1 + *k_dim;
                    let o3 = o2 + *v_dim;
                    let o4 = o3 + *idx_dim;
                    let q = all.slice_axis(-1, 0, o1)?;
                    let k = all.slice_axis(-1, o1, o2)?;
                    let v = all.slice_axis(-1, o2, o3)?;
                    let split = idx.n_heads * idx.head_dim;
                    let idx_q = all
                        .slice_axis(-1, o3, o3 + split)?
                        .reshape(&[B, S, idx.n_heads, idx.head_dim])?;
                    let idx_k = all
                        .slice_axis(-1, o3 + split, o4)?
                        .reshape(&[B, S, idx.head_dim])?;
                    return Ok((q, k, v, Some((idx_q, idx_k))));
                }
                (
                    QsaFusedInProj::QkvIdxSep {
                        fused,
                        q_dim,
                        k_dim,
                        v_dim,
                        idx_q_dim,
                        idx_k_dim,
                    },
                    Some(idx),
                ) => {
                    let all = fused.forward(x)?;
                    let o1 = *q_dim;
                    let o2 = o1 + *k_dim;
                    let o3 = o2 + *v_dim;
                    let o4 = o3 + *idx_q_dim;
                    let o5 = o4 + *idx_k_dim;
                    let q = all.slice_axis(-1, 0, o1)?;
                    let k = all.slice_axis(-1, o1, o2)?;
                    let v = all.slice_axis(-1, o2, o3)?;
                    let idx_q = all
                        .slice_axis(-1, o3, o4)?
                        .reshape(&[B, S, idx.n_heads, idx.head_dim])?;
                    let idx_k = all
                        .slice_axis(-1, o4, o5)?
                        .reshape(&[B, S, idx.head_dim])?;
                    return Ok((q, k, v, Some((idx_q, idx_k))));
                }
                (
                    QsaFusedInProj::Qkv {
                        fused,
                        q_dim,
                        k_dim,
                        v_dim,
                    },
                    idx_opt,
                ) => {
                    let all = fused.forward(x)?;
                    let o1 = *q_dim;
                    let o2 = o1 + *k_dim;
                    let o3 = o2 + *v_dim;
                    let q = all.slice_axis(-1, 0, o1)?;
                    let k = all.slice_axis(-1, o1, o2)?;
                    let v = all.slice_axis(-1, o2, o3)?;
                    let idx_out = match idx_opt {
                        None => None,
                        Some(idx) => match &idx.projection {
                            QsaIndexerProjection::Fused(idx_qk) => {
                                let out = idx_qk.forward(x)?;
                                let split = idx.n_heads * idx.head_dim;
                                let idx_q = out
                                    .slice_axis(2, 0, split)?
                                    .reshape(&[B, S, idx.n_heads, idx.head_dim])?;
                                let idx_k = out
                                    .slice_axis(2, split, out.dim(2))?
                                    .reshape(&[B, S, idx.head_dim])?;
                                Some((idx_q, idx_k))
                            }
                            QsaIndexerProjection::Separate { q_proj, k_proj } => {
                                let mut outs =
                                    MaybeQuantizedLinear::grouped_forward(&[q_proj, k_proj], x)?;
                                let idx_k = outs.pop().unwrap().reshape(&[B, S, idx.head_dim])?;
                                let idx_q = outs
                                    .pop()
                                    .unwrap()
                                    .reshape(&[B, S, idx.n_heads, idx.head_dim])?;
                                Some((idx_q, idx_k))
                            }
                        },
                    };
                    return Ok((q, k, v, idx_out));
                }
                _ => {}
            }
        }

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
        self.attend_from_projected_with_tree(
            q_proj_out,
            k_proj_out,
            v_proj_out,
            idx_proj_outs,
            cache,
            rope_input,
            rope_pos_delta,
            capture_snapshot,
            ancestors_mask,
            defer_tree_indexer,
            None,
        )
    }

    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn attend_from_projected_with_tree(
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
        verify_tree: Option<&VerifyTree>,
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
            (Some(indexer), Some((idx_q, idx_k))) => indexer.forward_from_projected_with_tree(
                idx_q,
                idx_k,
                &mut cache.indexer,
                rope_input,
                rope_pos_delta,
                capture_snapshot,
                defer_tree_indexer,
                verify_tree,
            )?,
            _ => None,
        };

        // 4. Update KV cache & execute optimal dense / 2-pass quantized / direct-index sparse /
        //    zero-copy verify SDPA
        let attn_out = match (&mut cache.kv, selection) {
            (QsaKvStorage::Nvfp4(nv_kv), None) => nv_kv.update_and_attend_with_ancestors(
                &q,
                &k,
                &v,
                self.scale,
                S > 1,
                ancestors_mask,
            )?,
            (QsaKvStorage::Nvfp4(nv_kv), Some(sel)) => nv_kv.update_and_attend_sparse(
                &q,
                &k,
                &v,
                &sel.token_indices,
                sel.token_counts.as_ref(),
                self.scale,
            )?,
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
                if ancestors_mask.is_some()
                    && (32..=256).contains(&self.head_dim)
                    && self.head_dim % 32 == 0
                {
                    verify_sdpa_fused(&q, &keys, &values, kv_len, self.scale, ancestors_mask)?
                } else if S == 1 {
                    fast::scaled_dot_product_attention(
                        &q, &keys, &values, self.scale, "", None, None,
                    )?
                } else if S <= 32 && ancestors_mask.is_none() {
                    chunked_causal_verify_sdpa(
                        &q,
                        &keys,
                        &values,
                        self.scale,
                        self.n_heads,
                        self.n_kv_heads,
                        rumlx_mlx::telemetry::current_qmm_dispatch_mode()
                            == rumlx_mlx::telemetry::QmmDispatchMode::VerifyRowExact,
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

        let (q_proj_out, k_proj_out, v_proj_out, idx_proj_outs) =
            self.project_qkv_and_indexer(x)?;
        // Always pass `defer_tree_indexer = true` (even when `tree.is_linear_chain()`) so
        // `QsaKvTreeVerifySnapshot` + `QsaIndexerSpeculativeSnapshot` are ALWAYS captured for
        // unified compaction in `QsaCache::commit_accepted_path`.
        let gated = self.attend_from_projected_with_tree(
            &q_proj_out,
            &k_proj_out,
            &v_proj_out,
            idx_proj_outs.as_ref().map(|(q, k)| (q, k)),
            cache,
            QsaRopeInput::Positions(&pos_arr),
            rope_pos_delta,
            true,
            Some(&anc_arr),
            true,
            Some(tree),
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
        let zeros = vec![0i32; rope_offsets.len()];
        self.forward_batched_with_indexers(x, batch_kv, None, rope_offsets, &zeros)
    }

    /// Batched `B >= 1` decode forward backed by [`rumlx_mlx::BatchKvCache`] plus optional
    /// per-row [`QsaIndexerCache`] ingestion so extracted rows retain exact compressed blocks.
    #[allow(non_snake_case)]
    pub fn forward_batched_with_indexers(
        &self,
        x: &MlxArray,
        batch_kv: &mut BatchKvCache,
        indexers: Option<&mut [QsaIndexerCache]>,
        rope_offsets: &[i32],
        mrope_position_deltas: &[i32],
    ) -> Result<MlxArray, MlxError> {
        let shape = x.shape();
        let (B, S) = (shape[0], shape[1]);
        if rope_offsets.len() != B as usize {
            return Err(MlxError::ShapeMismatch(format!(
                "QsaAttention::forward_batched rope_offsets len ({}) != B ({B})",
                rope_offsets.len()
            )));
        }
        if mrope_position_deltas.len() != B as usize {
            return Err(MlxError::ShapeMismatch(format!(
                "QsaAttention::forward_batched mrope_position_deltas len ({}) != B ({B})",
                mrope_position_deltas.len()
            )));
        }

        let (q_proj_out, k_proj_out, v_proj_out, idx_k_opt) = match (&self.indexer, &indexers) {
            (Some(_), Some(_)) => {
                let (q, k, v, idx_qk) = self.project_qkv_and_indexer(x)?;
                (q, k, v, idx_qk.map(|(_, ik)| ik))
            }
            _ => {
                if let Some(ref fused_in) = self.fused_in_proj {
                    let (fused, q_dim, k_dim, v_dim) = match fused_in {
                        QsaFusedInProj::Qkv {
                            fused,
                            q_dim,
                            k_dim,
                            v_dim,
                        }
                        | QsaFusedInProj::QkvIdxFused {
                            fused,
                            q_dim,
                            k_dim,
                            v_dim,
                            ..
                        }
                        | QsaFusedInProj::QkvIdxSep {
                            fused,
                            q_dim,
                            k_dim,
                            v_dim,
                            ..
                        } => (fused, *q_dim, *k_dim, *v_dim),
                    };
                    let all = fused.forward(x)?;
                    let o1 = q_dim;
                    let o2 = o1 + k_dim;
                    let o3 = o2 + v_dim;
                    (
                        all.slice_axis(-1, 0, o1)?,
                        all.slice_axis(-1, o1, o2)?,
                        all.slice_axis(-1, o2, o3)?,
                        None,
                    )
                } else {
                    let mut outs = MaybeQuantizedLinear::grouped_forward(
                        &[&self.q_proj, &self.k_proj, &self.v_proj],
                        x,
                    )?;
                    let v = outs.pop().unwrap();
                    let k = outs.pop().unwrap();
                    let q = outs.pop().unwrap();
                    (q, k, v, None)
                }
            }
        };

        if let (Some(indexer), Some(idx_caches), Some(idx_k)) =
            (&self.indexer, indexers, idx_k_opt.as_ref())
        {
            if idx_caches.len() != B as usize {
                return Err(MlxError::ShapeMismatch(format!(
                    "QsaAttention::forward_batched indexers len ({}) != B ({B})",
                    idx_caches.len()
                )));
            }
            for (b, idx_cache) in idx_caches.iter_mut().enumerate() {
                let raw_k_b = idx_k.slice_axis(0, b as i32, b as i32 + 1)?;
                indexer.ingest_raw_keys(&raw_k_b, idx_cache, None, mrope_position_deltas[b])?;
            }
        }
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

/// MLX v0.32.5 vector-SDPA kernel plan (`(passes, blocks)`) for `rows` query rows over
/// `key_len` keys (aligned with `3rd/omlx/omlx/patches/qwen35_verify_sdpa_split.py:104-135`).
#[inline]
fn mlx_vector_sdpa_plan(key_len: i32, gqa_factor: i32, rows: i32) -> (i32, i32) {
    if key_len < 1024 {
        return (1, 1);
    }
    let n_simds = gqa_factor * rows;
    if rumlx_mlx::has_metal4_nax() {
        // Apple10 (M5/M6, devc == 'd')
        let blocks = if n_simds <= 2 && key_len > 8192 {
            256
        } else if n_simds >= 6 {
            if (16384..65536).contains(&key_len) {
                512
            } else if key_len >= 65536 {
                1024
            } else {
                128
            }
        } else {
            128
        };
        (2, blocks)
    } else {
        // Conservative M1–M4 multi-tier partition boundaries
        let blocks = if key_len > 1024 && n_simds > 4 {
            if key_len <= 8192 {
                128
            } else if key_len <= 32768 {
                256
            } else if key_len <= 65536 {
                512
            } else {
                1024
            }
        } else {
            64
        };
        (2, blocks)
    }
}

/// 4-row (budget `q_len * gqa_factor <= 32`) chunked stock causal vector SDPA
/// (`3rd/omlx/omlx/patches/qwen35_verify_sdpa_split.py:73-182`).
///
/// Replaces the slower `verify_sdpa_fused` on contiguous causal verify windows (`S <= 32`,
/// `ancestors_mask.is_none()`), yielding 1.65x–14.6x lower latency on MLX v0.32.5 while
/// keeping every row on its exact `M=1` kernel plan when `row_exact == true`.
fn chunked_causal_verify_sdpa(
    queries: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    scale: f32,
    n_heads: i32,
    n_kv_heads: i32,
    row_exact: bool,
) -> Result<MlxArray, MlxError> {
    let q_len = queries.dim(2);
    let kv_len = keys.dim(2);
    let gqa_factor = (n_heads / n_kv_heads.max(1)).max(1);
    let limit = (32 / gqa_factor).max(1);

    let mut outs: Vec<MlxArray> = Vec::with_capacity(((q_len + limit - 1) / limit) as usize);
    let mut c0 = 0i32;
    while c0 < q_len {
        let mut c1 = (c0 + limit).min(q_len);
        if row_exact && kv_len >= 1024 {
            while c1 - c0 > 1 {
                let kv_end = kv_len - (q_len - c1);
                let plan = mlx_vector_sdpa_plan(kv_end, gqa_factor, c1 - c0);
                let all_match = (0..(c1 - c0))
                    .all(|off| mlx_vector_sdpa_plan(kv_end - off, gqa_factor, 1) == plan);
                if all_match {
                    break;
                }
                c1 -= 1;
            }
        }
        let kv_end = kv_len - (q_len - c1);
        let q_chunk = if c0 == 0 && c1 == q_len {
            queries.clone()
        } else {
            queries.slice_axis(2, c0, c1)?
        };
        let (k_chunk, v_chunk) = if kv_end == kv_len {
            (keys.clone(), values.clone())
        } else {
            (
                keys.slice_axis(2, 0, kv_end)?,
                values.slice_axis(2, 0, kv_end)?,
            )
        };
        let chunk_out = fast::scaled_dot_product_attention(
            &q_chunk, &k_chunk, &v_chunk, scale, "causal", None, None,
        )?;
        outs.push(chunk_out);
        c0 = c1;
    }

    if outs.len() == 1 {
        Ok(outs.pop().unwrap())
    } else {
        let refs: Vec<&MlxArray> = outs.iter().collect();
        ops::concatenate(&refs, 2)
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
