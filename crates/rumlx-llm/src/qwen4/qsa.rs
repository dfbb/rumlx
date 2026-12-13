//! Qwen Sparse Attention (QSA) and MQA Lightning Indexer (`Qwen4MoeTextAttention`).
//!
//! Features:
//! - 16 query heads, 2 KV heads (`head_dim = 256`, GQA 8×)
//! - Double-width `q_proj` producing `[query | output_gate]` (`out * sigmoid(gate)`)
//! - Per-head zero-centered Q/K RMSNorm (`q_norm`, `k_norm`)
//! - Partial NeoX RoPE (`partial_rotary_factor = 0.25`, `rotary_dim = 64`, `rope_theta = 1e7`)
//!   + 3D interleaved M-RoPE for multimodal inputs
//! - Optional 4-bit / 8-bit affine quantized KV cache (`QuantizedKvCache`) alongside BF16 `KvCache`
//! - MQA Lightning Indexer (`4Q / 1K`, `indexer_head_dim = 128`, `compress_ratio = 4`, `budget = 2048`)
//! - Exact transactional rollback across `compress_ratio = 4` boundaries via
//!   [`QsaIndexerSpeculativeSnapshot`] (Review Focus #3).

use rumlx_mlx::{
    Dtype, KvCache, Linear, MaybeQuantizedLinear, MlxArray, MlxError, QuantizedKvCache, RmsNorm,
    RmsNormConfig, SafetensorsLoader, fast, ops,
};

use crate::config::Qwen4TextConfig;
use crate::qwen4::vision::apply_partial_mrope;

/// Threshold above which `B == 1` sparse prefill gathers KV in query blocks instead of
/// materializing a dense `[B, 1, S, kv_len]` boolean mask.
const DEFAULT_SPARSE_PREFILL_MIN_CONTEXT: i32 = 32_768;
const SPARSE_PREFILL_QUERY_BLOCK: i32 = 128;

// ============================================================================
// KV Storage (Full Precision BF16/F32 or Affine 4/8-bit Quantized)
// ============================================================================

/// Polymorphic KV storage supporting standard BF16/F32 [`KvCache`] and optional
/// 4-bit or 8-bit [`QuantizedKvCache`] for long-context memory governance.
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
        match kv_bits {
            Some(bits @ (4 | 8)) => Self::Quantized(QuantizedKvCache::new(64, bits)),
            _ => Self::Full(KvCache::new()),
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

    /// Appends all backing MLX arrays for this layer's KV cache into `out` for batched `eval()`.
    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        match self {
            Self::Full(c) => c.collect_eval_arrays(out),
            Self::Quantized(c) => c.collect_eval_arrays(out),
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

    /// Estimates byte footprint of active KV tokens in this layer.
    pub fn estimated_nbytes(&self, n_kv_heads: i32, head_dim: i32) -> u64 {
        let toks = self.offset() as u64;
        let elems_per_tok = 2u64 * (n_kv_heads as u64) * (head_dim as u64);
        match self {
            Self::Full(_) => toks * elems_per_tok * 2, // BF16
            Self::Quantized(q) => {
                let bits = q.bits as u64;
                let gs = q.group_size.max(1) as u64;
                let packed_bytes = (elems_per_tok * bits).div_ceil(8);
                let meta_bytes = (elems_per_tok / gs) * 4; // BF16 scale + bias
                toks * (packed_bytes + meta_bytes)
            }
        }
    }
}

// ============================================================================
// QSA Lightning Indexer Cache & Speculative Snapshot
// ============================================================================

/// Snapshot captured during a speculative verify window so [`QsaIndexerCache`] can
/// roll back cleanly across `compress_ratio = 4` block boundaries.
#[derive(Debug, Clone)]
pub struct QsaIndexerSpeculativeSnapshot {
    pub prev_block_count: i32,
    pub prev_tail: Option<MlxArray>,
    pub prev_total_len: i32,
    /// Raw pre-norm, pre-RoPE indexer keys `[B, W, indexer_head_dim]` from the verify window.
    pub raw_k_window: MlxArray,
}

/// Step-allocated compressed block-key cache for a QSA MQA Lightning Indexer.
#[derive(Debug, Clone)]
pub struct QsaIndexerCache {
    pub block_keys_buf: Option<MlxArray>,
    pub block_count: i32,
    pub step: i32,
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
            tail: None,
            tail_mrope: None,
            total_len: 0,
            speculative_snapshot: None,
        }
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
        self.block_count = prev_block_count.min(self.block_count);
        self.tail = prev_tail;
        self.tail_mrope = None;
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
            let n_steps = (next + self.step - 1) / self.step;
            let new_cap = (n_steps * self.step).max(1);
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

    pub fn estimated_nbytes(&self) -> u64 {
        let blocks_b = if self.block_count > 0 {
            self.block_keys_buf
                .as_ref()
                .map(|b| (self.block_count as u64) * (b.dim(0) as u64) * (b.dim(2) as u64) * b.itemsize() as u64)
                .unwrap_or(0)
        } else {
            0
        };
        let tail_b = self.tail.as_ref().map(|t| t.nbytes() as u64).unwrap_or(0);
        blocks_b + tail_b
    }
}

/// Combined Full-Attention KV + Lightning Indexer cache for one QSA layer.
#[derive(Debug, Clone, Default)]
pub struct QsaCache {
    pub kv: QsaKvStorage,
    pub indexer: QsaIndexerCache,
}

impl QsaCache {
    pub fn new(kv_bits: Option<i32>) -> Self {
        Self {
            kv: QsaKvStorage::new(kv_bits),
            indexer: QsaIndexerCache::new(),
        }
    }

    pub fn offset(&self) -> usize {
        self.kv.offset()
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.kv.collect_eval_arrays(out);
        self.indexer.collect_eval_arrays(out);
    }

    pub fn reset(&mut self) {
        self.kv.reset();
        self.indexer.reset();
    }

    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        Ok(Self {
            kv: self.kv.deep_copy()?,
            indexer: self.indexer.deep_copy()?,
        })
    }
}

// ============================================================================
// QsaRopeInput & QsaIndexer
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub enum QsaRopeInput<'a> {
    Offset(i32),
    MRope {
        cos: &'a MlxArray,
        sin: &'a MlxArray,
    },
}

#[derive(Debug, Clone)]
pub struct QsaSelection {
    /// Physical KV positions selected for each query: `[B, S, (k + 1) * compress_ratio]` (Int32).
    pub token_indices: MlxArray,
    /// Validity mask: `[B, S, (k + 1) * compress_ratio]` (Bool).
    pub valid_mask: MlxArray,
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

    pub index_qk_proj: MaybeQuantizedLinear,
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
            index_qk_proj,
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
        let index_qk_proj = loader.load_linear(&format!("{prefix}.index_qk_proj"))?;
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
            index_qk_proj,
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
                let starts = MlxArray::arange(0.0, (num_new_blocks * r) as f64, r as f64, Dtype::Int32)?;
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
                let mut parts = Vec::with_capacity(num_new_blocks as usize);
                for bi in 0..num_new_blocks {
                    let b_slice = normed_4d.slice_axis(2, bi, bi + 1)?;
                    let start_pos = (prev_blocks + bi) * r + rope_pos_delta;
                    let r_b = fast::rope(
                        &b_slice,
                        self.rotary_dim,
                        false,
                        Some(self.rope_theta),
                        1.0,
                        start_pos,
                        None,
                    )?
                    .reshape(&[B, 1, self.head_dim])?;
                    parts.push(r_b);
                }
                let refs: Vec<&MlxArray> = parts.iter().collect();
                ops::concatenate(&refs, 1)?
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
        cache.restore_pre_verify(snap.prev_block_count, snap.prev_tail, snap.prev_total_len);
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
        let r = self.compress_ratio;
        cache.speculative_snapshot = None;

        // 1. Project fused indexer Q and K
        let qk = self.index_qk_proj.forward(x)?; // [B, S, (n_heads + 1) * head_dim]
        let split = self.n_heads * self.head_dim;
        let q_raw = qk
            .slice_axis(2, 0, split)?
            .reshape(&[B, S, self.n_heads, self.head_dim])?;
        let raw_k = qk
            .slice_axis(2, split, qk.dim(2))?
            .reshape(&[B, S, self.head_dim])?;

        // 2. Capture pre-verify snapshot if requested, then ingest raw keys
        let offset = cache.total_len;
        if capture_snapshot {
            cache.speculative_snapshot = Some(QsaIndexerSpeculativeSnapshot {
                prev_block_count: cache.num_blocks(),
                prev_tail: cache.tail.clone(),
                prev_total_len: cache.total_len,
                raw_k_window: raw_k.clone(),
            });
        }
        let mrope_cs = match rope_input {
            QsaRopeInput::MRope { cos, sin } => Some((cos, sin)),
            QsaRopeInput::Offset(_) => None,
        };
        self.ingest_raw_keys(&raw_k, cache, mrope_cs, rope_pos_delta)?;
        let kv_len = cache.total_len;

        // 3. Fast path: all visible tokens fit within token_budget
        if kv_len <= self.token_budget {
            return Ok(None);
        }

        // 4. Score complete compressed blocks with Lightning Indexer queries
        let block_keys = cache.active_blocks()?.ok_or_else(|| {
            MlxError::InvalidArg("QsaIndexer expected compressed blocks when kv_len > budget".into())
        })?;
        let n_blocks = block_keys.dim(1);

        let q_normed = self
            .q_layernorm
            .forward(&q_raw)?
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
            )?
            .astype(Dtype::Float32)?,
            QsaRopeInput::MRope { cos, sin } => {
                let (q_rot, _) = apply_partial_mrope(&q_normed, None, cos, sin)?;
                q_rot.astype(Dtype::Float32)?
            }
        };

        let k_t = block_keys
            .astype(Dtype::Float32)?
            .expand_dims(1)?
            .transpose_axes(&[0, 1, 3, 2])?; // [B, 1, D, n_blocks]

        // scores: sum_h(relu(q_h @ k_b^T)) / sqrt(head_dim) -> [B, S, n_blocks]
        let raw_scores = q.matmul(&k_t)?;
        let zero = MlxArray::from_f32(0.0);
        let inv_sqrt_d = MlxArray::from_f32(1.0 / (self.head_dim as f32).sqrt());
        let scores = ops::maximum(&raw_scores, &zero)?
            .sum_axis(1, false)?
            .mul(&inv_sqrt_d)?;

        // 5. Causal block mask: query at pos p sees complete blocks b < (p + 1) / r
        let q_pos = MlxArray::arange(offset as f64, (offset + S) as f64, 1.0, Dtype::Int32)?;
        let n_complete_1d = ops::floor_divide(&q_pos.add(&MlxArray::from_i32(1))?, &MlxArray::from_i32(r))?;
        let n_complete = ops::broadcast_to(&n_complete_1d.reshape(&[1, S])?, &[B, S])?;
        let cols = MlxArray::arange(0.0, n_blocks as f64, 1.0, Dtype::Int32)?;

        let visible = ops::less(&cols.reshape(&[1, 1, n_blocks])?, &n_complete.reshape(&[B, S, 1])?)?;
        let neg_inf = MlxArray::from_f32(f32::NEG_INFINITY);
        let masked_scores = ops::where_cond(&visible, &scores, &neg_inf)?;

        // 6. Top-k block selection
        let k = self.block_topk.min(n_blocks);
        let (top_ids, best_scores) = if k < n_blocks {
            let neg_scores = masked_scores.neg()?;
            let part = ops::argpartition_axis(&neg_scores, k - 1, -1)?;
            let ids = part.slice_axis(2, 0, k)?.astype(Dtype::Int32)?;
            let top_s = ops::take_along_axis(&masked_scores, &ids, -1)?;
            (ids, top_s)
        } else {
            let ids = ops::broadcast_to(&cols.reshape(&[1, 1, n_blocks])?, &[B, S, n_blocks])?;
            (ids, masked_scores)
        };

        let picked_blocks = ops::greater(&best_scores, &neg_inf)?; // [B, S, k]

        // 7. Append each query's incomplete trailing block `n_complete`
        let n_comp_3d = n_complete.reshape(&[B, S, 1])?;
        let all_ids = ops::concatenate(&[&top_ids, &n_comp_3d], -1)?; // [B, S, k+1]
        let r_offs = MlxArray::arange(0.0, r as f64, 1.0, Dtype::Int32)?.reshape(&[1, 1, 1, r])?;
        let tok = all_ids
            .reshape(&[B, S, k + 1, 1])?
            .mul(&MlxArray::from_i32(r))?
            .add(&r_offs)?
            .reshape(&[B, S, (k + 1) * r])?;

        let ones_bool = ops::broadcast_to(&MlxArray::from_bool(true), &[B, S, 1])?;
        let picked_all = ops::concatenate(&[&picked_blocks, &ones_bool], -1)?;
        let picked_tok = ops::broadcast_to(&picked_all.reshape(&[B, S, k + 1, 1])?, &[B, S, k + 1, r])?
            .reshape(&[B, S, (k + 1) * r])?;

        let q_pos_3d = q_pos.reshape(&[1, S, 1])?;
        let valid_mask = ops::logical_and(&picked_tok, &ops::less_equal(&tok, &q_pos_3d)?)?;
        let token_indices = ops::minimum(&tok, &MlxArray::from_i32(kv_len - 1))?;

        Ok(Some(QsaSelection {
            token_indices,
            valid_mask,
        }))
    }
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
        let indexer = if loader.contains(&format!("{idx_prefix}.index_qk_proj.weight")) {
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
        let shape = x.shape();
        let (B, S) = (shape[0], shape[1]);
        let offset = cache.kv.offset() as i32;

        // 1. Q (+ output gate), K, V projections
        let q_and_gate = self
            .q_proj
            .forward(x)?
            .reshape(&[B, S, self.n_heads, self.head_dim * 2])?;
        let q_raw = q_and_gate.slice_axis(3, 0, self.head_dim)?;
        let gate = q_and_gate
            .slice_axis(3, self.head_dim, self.head_dim * 2)?
            .reshape(&[B, S, self.n_heads * self.head_dim])?;

        let k_raw = self
            .k_proj
            .forward(x)?
            .reshape(&[B, S, self.n_kv_heads, self.head_dim])?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape(&[B, S, self.n_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?; // [B, n_kv_heads, S, D]

        // 2. Per-head Q/K RMSNorm
        let q = self.q_norm.forward(&q_raw)?.transpose_axes(&[0, 2, 1, 3])?;
        let k = self.k_norm.forward(&k_raw)?.transpose_axes(&[0, 2, 1, 3])?;

        // 3. Partial NeoX RoPE or 3D M-RoPE
        let (q, k) = match rope_input {
            QsaRopeInput::Offset(pos_offset) => {
                let q = fast::rope(
                    &q,
                    self.rotary_dim,
                    false,
                    Some(self.rope_theta),
                    1.0,
                    pos_offset,
                    None,
                )?;
                let k = fast::rope(
                    &k,
                    self.rotary_dim,
                    false,
                    Some(self.rope_theta),
                    1.0,
                    pos_offset,
                    None,
                )?;
                (q, k)
            }
            QsaRopeInput::MRope { cos, sin } => {
                let (q, k_opt) = apply_partial_mrope(&q, Some(&k), cos, sin)?;
                (q, k_opt.expect("k passed to apply_partial_mrope"))
            }
        };

        // 4. Update KV cache
        let (keys, values) = cache.kv.update_and_fetch(&k, &v)?;
        let kv_len = keys.dim(2);

        // 5. Run MQA Lightning Indexer (if present)
        let selection = match &self.indexer {
            Some(indexer) => indexer.forward_with_options(
                x,
                &mut cache.indexer,
                rope_input,
                rope_pos_delta,
                capture_snapshot,
            )?,
            None => None,
        };

        // 6. Execute dense causal or sparse QSA SDPA
        let attn_out = match selection {
            None => {
                if S == 1 {
                    fast::scaled_dot_product_attention(&q, &keys, &values, self.scale, "", None, None)?
                } else if offset == 0 {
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
            Some(sel) => {
                if S == 1 {
                    self.sparse_decode_sdpa(&q, &keys, &values, &sel)?
                } else if B == 1 && kv_len >= self.sparse_prefill_min_context {
                    self.sparse_prefill_gather_sdpa(&q, &keys, &values, &sel)?
                } else {
                    let mask = build_selection_mask(&sel, kv_len)?;
                    fast::scaled_dot_product_attention(
                        &q,
                        &keys,
                        &values,
                        self.scale,
                        "array",
                        Some(&mask),
                        None,
                    )?
                }
            }
        };

        // 7. Output gate & projection
        let out = attn_out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[B, S, self.n_heads * self.head_dim])?;
        let gated = out.mul(&ops::sigmoid(&gate)?)?;
        self.o_proj.forward(&gated)
    }

    #[allow(non_snake_case)]
    fn sparse_decode_sdpa(
        &self,
        q: &MlxArray,
        keys: &MlxArray,
        values: &MlxArray,
        sel: &QsaSelection,
    ) -> Result<MlxArray, MlxError> {
        let B = q.dim(0);
        let kv_len = keys.dim(2);
        let M = sel.token_indices.dim(2);

        let first = MlxArray::arange(
            0.0,
            (B * self.n_kv_heads * kv_len) as f64,
            kv_len as f64,
            Dtype::Int32,
        )?
        .reshape(&[B, self.n_kv_heads, 1])?;
        let rows = first.add(&sel.token_indices)?; // [B, n_kv_heads, M]

        let keys_flat = keys.reshape(&[-1, self.head_dim])?;
        let values_flat = values.reshape(&[-1, self.head_dim])?;
        let k_sel = ops::take_axis(&keys_flat, &rows, 0)?;
        let v_sel = ops::take_axis(&values_flat, &rows, 0)?;

        let mask = sel.valid_mask.reshape(&[B, 1, 1, M])?;
        fast::scaled_dot_product_attention(q, &k_sel, &v_sel, self.scale, "array", Some(&mask), None)
    }

    #[allow(non_snake_case)]
    fn sparse_prefill_gather_sdpa(
        &self,
        q: &MlxArray,
        keys: &MlxArray,
        values: &MlxArray,
        sel: &QsaSelection,
    ) -> Result<MlxArray, MlxError> {
        let S = q.dim(2);
        let G = self.n_heads / self.n_kv_heads;
        let mut chunk_outs = Vec::new();

        let mut s0 = 0;
        while s0 < S {
            let s1 = (s0 + SPARSE_PREFILL_QUERY_BLOCK).min(S);
            let chunk_s = s1 - s0;
            let idx = sel
                .token_indices
                .slice_axis(0, 0, 1)?
                .squeeze_axis(0)?
                .slice_axis(0, s0, s1)?; // [chunk_s, M]
            let M = idx.dim(1);
            let mask = sel
                .valid_mask
                .slice_axis(0, 0, 1)?
                .squeeze_axis(0)?
                .slice_axis(0, s0, s1)?
                .reshape(&[chunk_s, 1, 1, M])?;

            let mut kv_group_outs = Vec::with_capacity(self.n_kv_heads as usize);
            for g in 0..self.n_kv_heads {
                let kg_src = keys
                    .slice_axis(0, 0, 1)?
                    .squeeze_axis(0)?
                    .slice_axis(0, g, g + 1)?
                    .squeeze_axis(0)?; // [kv_len, D]
                let vg_src = values
                    .slice_axis(0, 0, 1)?
                    .squeeze_axis(0)?
                    .slice_axis(0, g, g + 1)?
                    .squeeze_axis(0)?;
                let k_g = ops::take_axis(&kg_src, &idx, 0)?
                    .reshape(&[chunk_s, 1, M, self.head_dim])?;
                let v_g = ops::take_axis(&vg_src, &idx, 0)?
                    .reshape(&[chunk_s, 1, M, self.head_dim])?;
                let q_g = q
                    .slice_axis(0, 0, 1)?
                    .squeeze_axis(0)?
                    .slice_axis(0, g * G, (g + 1) * G)?
                    .slice_axis(1, s0, s1)?
                    .transpose_axes(&[1, 0, 2])?
                    .reshape(&[chunk_s, 1, G, self.head_dim])?;
                let o_g = fast::scaled_dot_product_attention(
                    &q_g,
                    &k_g,
                    &v_g,
                    self.scale,
                    "array",
                    Some(&mask),
                    None,
                )?;
                kv_group_outs.push(o_g);
            }
            let refs: Vec<&MlxArray> = kv_group_outs.iter().collect();
            let chunk_out =
                ops::concatenate(&refs, 2)?.reshape(&[chunk_s, self.n_heads, self.head_dim])?;
            chunk_outs.push(chunk_out);
            s0 = s1;
        }

        let refs: Vec<&MlxArray> = chunk_outs.iter().collect();
        ops::concatenate(&refs, 0)?
            .transpose_axes(&[1, 0, 2])?
            .reshape(&[1, self.n_heads, S, self.head_dim])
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

/// Converts sparse [`QsaSelection`] into a dense causal boolean mask `[B, 1, S, kv_len]`.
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
