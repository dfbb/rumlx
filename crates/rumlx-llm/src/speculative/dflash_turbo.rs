//! DFlash2 Turbo acceleration stack (`3rd/omlx/omlx/speculative/dflash/`).
//!
//! Delivers all 6 Phase-1 Turbo upgrades:
//! 1. Linear-only Q4 GS64 quantization (`DFlash2DraftModel::quantize_linear_layers_only_q4`),
//!    preserving BF16 `candidate_selector` codebooks, 3D dynamic convs, and RMSNorms.
//! 2. 60% [`DraftVocabulary`] pruning (Qwen 248,320 -> leading 148,288 + tail 320) with
//!    strict local-to-global ID mapping BEFORE codebook lookup / chain update / sparse q,
//!    automatically falling back to full vocabulary when any recent token falls outside.
//! 3. Single-launch fused Metal 3.2 `CandidateSelector` (`rumlx_dflash2_select_*`).
//! 4. Zero-copy in-place [`DFlashRingCache`] + Metal 3.2 `block_attention`
//!    (`rumlx_dflash_block_attention_*`), eliminating per-step KV concatenation copies.
//! 5. Zero-sync GPU [`DFlashTurboSession::predraft`] / [`DFlashTurboSession::adopt_predraft`]
//!    overlapping next-round DFlash2 drafting via `async_eval` with CPU verify/SSE emit.
//! 6. Default causal block limit of `4` ([`DEFAULT_CAUSAL_DFLASH2_BLOCK`]).

use rumlx_mlx::kernels::{GpuSamplingConfig, gpu_sample_with_density};
use rumlx_mlx::telemetry::{QmmDispatchMode, with_qmm_dispatch_mode};
use rumlx_mlx::{
    Dtype, MaybeQuantizedEmbedding, MaybeQuantizedLinear, MlxArray, MlxError, QuantMode,
    QuantizedLinear, async_eval, ops,
};

use crate::qwen4::dflash::DFlash2DraftModel;

/// Default causal DFlash2 block size (1 anchor + 7 drafted tokens = 8 rows),
/// paired with GPU `conf_2d` dynamic verify-window truncation so drafting stays
/// parallel while verification stays lean (`avg_M ~ 4.5-5.5`).
pub const DEFAULT_CAUSAL_DFLASH2_BLOCK: usize = 8;
/// Initial dynamic ring allocation step (128 slots, aligned with `3rd/omlx` `drafter.py:915`).
const RING_GROWTH_STEP: usize = 128;
/// Number of recent tokens scanned by [`DraftVocabulary::select`].
pub const DRAFT_VOCAB_RECENT_TOKENS: usize = 64;
/// Default Qwen4 248,320 vocabulary leading range (59.7%, 64-row tile aligned).
pub const QWEN_DRAFT_VOCAB_LEAD_END: usize = 148_288;
/// Default Qwen4 248,320 vocabulary tail start (320 special/chat/tool tokens, 64-row aligned).
pub const QWEN_DRAFT_VOCAB_TAIL_START: usize = 248_000;
/// Full Qwen4 vocabulary size.
pub const QWEN_FULL_VOCAB_SIZE: usize = 248_320;
/// Extra headroom slots in the in-place ring buffer so speculative `predraft` writes
/// up to 16 verify rows without ever clobbering active sliding-window history.
const RING_PREDRAFT_HEADROOM: usize = 16;

// ============================================================================
// 1. 60% DraftVocabulary Pruning + Local -> Global ID Mapping
// ============================================================================

/// Active pruned vocabulary selection returned by [`DraftVocabulary::select`].
#[derive(Debug, Clone)]
pub struct DraftVocabSelection {
    pub lead_end: usize,
    pub tail_start: usize,
    pub full_vocab_size: usize,
    pub global_ids: MlxArray,
}

impl DraftVocabSelection {
    /// Returns the `[sub_vocab]` (`Int32`) lookup table mapping local column indices
    /// `[0..lead_end, lead_end..sub_vocab]` back to global vocabulary token IDs.
    pub fn global_ids(&self) -> &MlxArray {
        &self.global_ids
    }

    pub fn pruned_vocab_size(&self) -> usize {
        self.lead_end + self.full_vocab_size.saturating_sub(self.tail_start)
    }

    /// Maps local indices of arbitrary shape into global vocabulary token IDs.
    pub fn map_local_to_global(&self, local_ids: &MlxArray) -> Result<MlxArray, MlxError> {
        let orig_shape = local_ids.shape();
        let flat = local_ids.reshape(&[-1])?.astype(Dtype::Int32)?;
        let mapped = ops::take_axis(&self.global_ids, &flat, 0)?;
        mapped.reshape(&orig_shape)
    }
}

/// 60% pruned draft vocabulary (`[0..lead_end) U [tail_start..vocab_size)`) with
/// automatic fallback to full vocabulary whenever any recent token falls in the
/// excluded middle range `[lead_end..tail_start)`.
#[derive(Debug, Clone)]
pub struct DraftVocabulary {
    full_vocab_size: usize,
    lead_end: usize,
    tail_start: usize,
    global_ids: MlxArray,
}

impl DraftVocabulary {
    /// Builds a [`DraftVocabulary`] covering `[0..lead_end) U [tail_start..vocab_size)`.
    pub fn from_ranges(
        vocab_size: usize,
        lead_end: usize,
        tail_start: usize,
    ) -> Result<Self, MlxError> {
        if vocab_size == 0 || lead_end == 0 || lead_end > tail_start || tail_start > vocab_size {
            return Err(MlxError::InvalidArg(format!(
                "DraftVocabulary invalid ranges: vocab={vocab_size}, lead_end={lead_end}, tail_start={tail_start}"
            )));
        }
        let sub_len = lead_end + (vocab_size - tail_start);
        let mut ids = Vec::with_capacity(sub_len);
        for id in 0..lead_end {
            ids.push(id as i32);
        }
        for id in tail_start..vocab_size {
            ids.push(id as i32);
        }
        let global_ids = MlxArray::from_slice_i32(&ids, &[sub_len as i32])?;
        Ok(Self {
            full_vocab_size: vocab_size,
            lead_end,
            tail_start,
            global_ids,
        })
    }

    /// Builds the default 60% Qwen pruned vocabulary:
    /// - For Qwen4 (`248,320`): exact leading `148,288` + tail `320` (`[248,000..248,320)`).
    /// - For smaller test vocabularies (`>= 256`): ~60% leading + tail aligned to 64 rows.
    pub fn qwen_pruned_60(vocab_size: usize) -> Result<Option<Self>, MlxError> {
        if vocab_size == QWEN_FULL_VOCAB_SIZE {
            return Self::from_ranges(
                QWEN_FULL_VOCAB_SIZE,
                QWEN_DRAFT_VOCAB_LEAD_END,
                QWEN_DRAFT_VOCAB_TAIL_START,
            )
            .map(Some);
        }
        if vocab_size < 256 {
            return Ok(None);
        }
        let tile = 64usize;
        let tail_len = (vocab_size / 16).clamp(tile, 320);
        let tail_len = (tail_len / tile) * tile;
        let lead_end = (((vocab_size * 3) / 5) / tile) * tile;
        let tail_start = vocab_size.saturating_sub(tail_len);
        if lead_end == 0 || lead_end >= tail_start {
            return Ok(None);
        }
        Self::from_ranges(vocab_size, lead_end, tail_start).map(Some)
    }

    pub const fn full_vocab_size(&self) -> usize {
        self.full_vocab_size
    }

    pub const fn lead_end(&self) -> usize {
        self.lead_end
    }

    pub const fn tail_start(&self) -> usize {
        self.tail_start
    }

    pub const fn pruned_vocab_size(&self) -> usize {
        self.lead_end + (self.full_vocab_size - self.tail_start)
    }

    pub fn global_ids(&self) -> &MlxArray {
        &self.global_ids
    }

    #[inline]
    pub fn contains_token(&self, token_id: u32) -> bool {
        let id = token_id as usize;
        id < self.lead_end || (id >= self.tail_start && id < self.full_vocab_size)
    }

    /// Selects the pruned vocabulary if every token in the trailing window of
    /// `recent_tokens` (up to [`DRAFT_VOCAB_RECENT_TOKENS`] = 64) falls within
    /// `[0..lead_end) U [tail_start..full_vocab_size)`.
    ///
    /// Returns `None` when any recent token falls outside the subset, triggering
    /// automatic fallback to the full `lm_head` vocabulary.
    pub fn select(&self, recent_tokens: &[u32]) -> Option<DraftVocabSelection> {
        if recent_tokens.is_empty() {
            return None;
        }
        let start = recent_tokens.len().saturating_sub(DRAFT_VOCAB_RECENT_TOKENS);
        if !recent_tokens[start..]
            .iter()
            .all(|&tok| self.contains_token(tok))
        {
            return None;
        }
        Some(DraftVocabSelection {
            lead_end: self.lead_end,
            tail_start: self.tail_start,
            full_vocab_size: self.full_vocab_size,
            global_ids: self.global_ids.clone(),
        })
    }

    /// Computes draft logits ONLY over the selected `[0..lead_end)` and
    /// `[tail_start..full_vocab_size)` rows of `lm_head` (saving ~40% `lm_head` bandwidth).
    pub fn score_logits(
        &self,
        hidden: &MlxArray,
        lm_head: &MaybeQuantizedLinear,
        sel: &DraftVocabSelection,
    ) -> Result<MlxArray, MlxError> {
        let lead_end = sel.lead_end as i32;
        let tail_start = sel.tail_start as i32;
        let vocab = sel.full_vocab_size as i32;
        let has_tail = tail_start < vocab;

        let project_slice = |start: i32, end: i32| -> Result<MlxArray, MlxError> {
            match lm_head {
                MaybeQuantizedLinear::Dense(linear) => {
                    let w_sl = linear.weight.slice_axis(0, start, end)?;
                    let h_in = if hidden.dtype() == w_sl.dtype() {
                        hidden.clone()
                    } else {
                        hidden.astype(w_sl.dtype())?
                    };
                    let mut out = h_in.matmul(&w_sl.transpose()?)?;
                    if let Some(bias) = &linear.bias {
                        let b_sl = bias.slice_axis(0, start, end)?;
                        out = out.add(&b_sl)?;
                    }
                    Ok(out)
                }
                MaybeQuantizedLinear::Quantized(ql) => {
                    let w_sl = ql.weight.slice_axis(0, start, end)?;
                    let s_sl = ql.scales.slice_axis(0, start, end)?;
                    let b_sl = match &ql.biases {
                        Some(bi) => Some(bi.slice_axis(0, start, end)?),
                        None => None,
                    };
                    let bias_sl = match &ql.bias {
                        Some(b) => Some(b.slice_axis(0, start, end)?),
                        None => None,
                    };
                    let h_in = if ql.mode == QuantMode::Affine
                        && hidden.dtype() != ql.scales.dtype()
                    {
                        hidden.astype(ql.scales.dtype())?
                    } else {
                        hidden.clone()
                    };
                    let sliced_ql = QuantizedLinear::from_parts_with_global_scale(
                        w_sl,
                        s_sl,
                        b_sl,
                        bias_sl,
                        ql.global_scale.clone(),
                        ql.group_size,
                        ql.bits,
                        ql.mode,
                    );
                    sliced_ql.forward(&h_in)
                }
                MaybeQuantizedLinear::Gguf(gl) => {
                    let t0 = start / 64;
                    let t1 = (end + 63) / 64;
                    let p0_sl = gl.plane0.slice_axis(0, t0, t1)?;
                    let p1_sl = match &gl.plane1 {
                        Some(p1) => Some(p1.slice_axis(0, t0, t1)?),
                        None => None,
                    };
                    let meta_sl = gl.meta.slice_axis(0, t0, t1)?;
                    let bias_sl = match &gl.bias {
                        Some(b) => Some(b.slice_axis(0, t0 * 64, t1 * 64)?),
                        None => None,
                    };
                    let sliced_gl = rumlx_mlx::GgufLinear {
                        plane0: p0_sl,
                        plane1: p1_sl,
                        meta: meta_sl,
                        fmt: gl.fmt,
                        in_features: gl.in_features,
                        out_features: ((t1 - t0) * 64) as usize,
                        bias: bias_sl,
                    };
                    let full = sliced_gl.forward(hidden)?;
                    let rel_start = start - t0 * 64;
                    let rel_end = end - t0 * 64;
                    if rel_start == 0 && rel_end == (t1 - t0) * 64 {
                        Ok(full)
                    } else {
                        full.slice_axis(-1, rel_start, rel_end)
                    }
                }
                MaybeQuantizedLinear::Oqh(_) | MaybeQuantizedLinear::Trellis(_) => {
                    let full = lm_head.forward(hidden)?;
                    full.slice_axis(-1, start, end)
                }
            }
        };

        let lead_logits = project_slice(0, lead_end)?;
        if !has_tail {
            return Ok(lead_logits);
        }
        let tail_logits = project_slice(tail_start, vocab)?;
        ops::concatenate(&[&lead_logits, &tail_logits], -1)
    }
}

// ============================================================================
// 2. Zero-Copy In-Place Ring Cache (`DFlashRingCache`)
// ============================================================================

/// Per-request in-place sliding-window ring KV cache for DFlash2 Turbo.
///
/// Stores RoPE-rotated context keys/values directly in fixed-capacity ring buffers
/// `[1, n_kv_heads, capacity, head_dim]` alongside each slot's absolute token position
/// `pos [1, capacity]` (`-1` for unwritten slots). Consumed directly by the Metal 3.2
/// `rumlx_dflash_block_attention` kernel with **zero history concatenation copies**.
#[derive(Debug, Clone)]
pub struct DFlashRingCache {
    pub keys: Vec<MlxArray>,
    pub values: Vec<MlxArray>,
    /// Absolute position stored in each ring slot (`[1, capacity]`, `Int32`, `-1` = empty).
    pub pos: MlxArray,
    /// Total committed context tokens written into the ring so far.
    pub fed: usize,
    /// Current physical ring slot capacity (grows dynamically in 128-slot steps up to `max_capacity`).
    pub capacity: usize,
    /// Maximum physical ring slot capacity (`>= window_slots + RING_PREDRAFT_HEADROOM`).
    pub max_capacity: usize,
    /// Sliding window size (`W`, attending positions `>= q_pos - (W - 1)`).
    pub sliding_window: Option<usize>,
    pub dtype: Dtype,
}

/// Functional ring update returned by `DFlash2DraftModel::forward_block_ring`.
/// When `commit == false` (speculative `predraft`), the caller keeps this update
/// in [`DFlashPredraft`] without touching the committed [`DFlashRingCache`] until
/// [`DFlashTurboSession::adopt_predraft`] commits it.
#[derive(Debug, Clone)]
pub struct DFlashRingUpdate {
    pub keys: Vec<MlxArray>,
    pub values: Vec<MlxArray>,
    pub pos: MlxArray,
    pub base_fed: usize,
    pub written_len: usize,
}

impl DFlashRingCache {
    /// Allocates an empty dynamically-growing ring cache sized for `model`,
    /// starting at `min(128, max_capacity)` slots so short/medium contexts never
    /// scan all 2064 ring slots.
    pub fn new(model: &DFlash2DraftModel, dtype: Dtype) -> Result<Self, MlxError> {
        let sw = model.config.effective_sliding_window();
        let window_base = sw.unwrap_or_else(|| model.config.sliding_window.max(2048));
        let max_capacity = (window_base + RING_PREDRAFT_HEADROOM).max(32);
        let capacity = RING_GROWTH_STEP.min(max_capacity);
        let n_layers = model.num_layers();
        let n_kv = model.config.num_key_value_heads;
        let head_dim = model.config.head_dim;

        let mut keys = Vec::with_capacity(n_layers);
        let mut values = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            keys.push(MlxArray::zeros(&[1, n_kv, capacity as i32, head_dim], dtype)?);
            values.push(MlxArray::zeros(&[1, n_kv, capacity as i32, head_dim], dtype)?);
        }
        let pos = ops::broadcast_to(&MlxArray::from_i32(-1), &[1, capacity as i32])?;
        Ok(Self {
            keys,
            values,
            pos,
            fed: 0,
            capacity,
            max_capacity,
            sliding_window: sw,
            dtype,
        })
    }

    /// Grows an unwrapped ring buffer in 128-slot steps up to `max_capacity` BEFORE
    /// `needed = base_fed + ctx_len` exceeds `capacity`, appending empty `-1` slots
    /// without disturbing any committed slot `[0..fed)`.
    pub fn ensure_capacity(&mut self, needed: usize) -> Result<(), MlxError> {
        if self.capacity >= self.max_capacity || needed <= self.capacity {
            return Ok(());
        }
        let target = needed
            .div_ceil(RING_GROWTH_STEP)
            .saturating_mul(RING_GROWTH_STEP)
            .min(self.max_capacity);
        if target <= self.capacity {
            return Ok(());
        }
        let extra = (target - self.capacity) as i32;
        let b = self.pos.dim(0);
        if !self.keys.is_empty() {
            let n_kv = self.keys[0].dim(1);
            let head_dim = self.keys[0].dim(3);
            let kv_pad = MlxArray::zeros(&[b, n_kv, extra, head_dim], self.dtype)?;
            for (k, v) in self.keys.iter_mut().zip(self.values.iter_mut()) {
                *k = ops::concatenate(&[&*k, &kv_pad], 2)?;
                *v = ops::concatenate(&[&*v, &kv_pad], 2)?;
            }
        }
        let pos_pad = ops::broadcast_to(&MlxArray::from_i32(-1), &[b, extra])?;
        self.pos = ops::concatenate(&[&self.pos, &pos_pad], 1)?;
        self.capacity = target;
        Ok(())
    }

    /// Returns `true` once the ring has reached `max_capacity` and wrapped circularly.
    #[inline]
    pub const fn is_wrapped_for(&self, end_pos: usize) -> bool {
        self.capacity >= self.max_capacity && end_pos > self.capacity
    }

    pub fn apply_update(&mut self, update: DFlashRingUpdate, committed_len: usize) {
        self.capacity = update.pos.dim(1) as usize;
        self.keys = update.keys;
        self.values = update.values;
        self.pos = update.pos;
        self.fed = update.base_fed + committed_len;
    }

    pub fn reset(&mut self) -> Result<(), MlxError> {
        let init_cap = RING_GROWTH_STEP.min(self.max_capacity);
        let b = self.pos.dim(0);
        if !self.keys.is_empty() {
            let n_kv = self.keys[0].dim(1);
            let head_dim = self.keys[0].dim(3);
            for (k, v) in self.keys.iter_mut().zip(self.values.iter_mut()) {
                *k = MlxArray::zeros(&[b, n_kv, init_cap as i32, head_dim], self.dtype)?;
                *v = MlxArray::zeros(&[b, n_kv, init_cap as i32, head_dim], self.dtype)?;
            }
        }
        self.capacity = init_cap;
        self.pos = ops::broadcast_to(&MlxArray::from_i32(-1), &[b, init_cap as i32])?;
        self.fed = 0;
        Ok(())
    }
}

/// Writes `new_vals` (`[..., n, ...]`) along `axis` into circular ring `ring` of length
/// `capacity` starting at logical index `base`, using at most two contiguous
/// `ops::slice_update_axis` updates (zero full-history concatenation!).
pub(crate) fn write_circular_ring_axis(
    ring: &MlxArray,
    new_vals: &MlxArray,
    axis: i32,
    base: usize,
    capacity: usize,
) -> Result<MlxArray, MlxError> {
    let n = new_vals.dim(axis) as usize;
    if n == 0 {
        return Ok(ring.clone());
    }
    let (src, eff_base, eff_n) = if n > capacity {
        let skip = n - capacity;
        (
            new_vals.slice_axis(axis, skip as i32, n as i32)?,
            base + skip,
            capacity,
        )
    } else {
        (new_vals.clone(), base, n)
    };
    let start = eff_base % capacity;
    let first = eff_n.min(capacity - start);
    let first_src = if first == eff_n {
        src.clone()
    } else {
        src.slice_axis(axis, 0, first as i32)?
    };
    let updated = ops::slice_update_axis(
        ring,
        &first_src,
        axis,
        start as i32,
        (start + first) as i32,
    )?;
    if first < eff_n {
        let rem = eff_n - first;
        let second_src = src.slice_axis(axis, first as i32, eff_n as i32)?;
        ops::slice_update_axis(&updated, &second_src, axis, 0, rem as i32)
    } else {
        Ok(updated)
    }
}

// ============================================================================
// 3. DFlashTurboSession (`draft_step` + Zero-Sync Async `predraft`/`adopt_predraft`)
// ============================================================================

/// Output of one DFlash2 Turbo drafting step (synchronous or adopted from `predraft`).
#[derive(Debug, Clone)]
pub struct DFlashTurboDraft {
    /// Drafted token IDs `[draft_k]` (`Int32`, global token IDs).
    pub tokens_cat: MlxArray,
    /// Per-position token arrays `[1]` (`UInt32`) ready for `gpu_verify_speculative_round`.
    pub draft_tok_arrs: Vec<MlxArray>,
    /// Per-position global candidate IDs `[1, C]` (`Int32`) when stochastic sampling is active.
    pub candidate_ids: Vec<Option<MlxArray>>,
    /// Per-position normalized log-probabilities `[1, C]` (`Float32`) when stochastic.
    pub candidate_log_densities: Vec<Option<MlxArray>>,
    /// Per-position normalized full-vocab log-probabilities `[1, V]` (`Float32`) when
    /// stochastic fallback runs without a compact top-K path (`top_k == 0` or `top_k > 64`).
    pub full_log_densities: Vec<Option<MlxArray>>,
    /// Per-position selector confidence `[1, draft_k]` (`Float32`) when fused selector ran.
    pub confidences: Option<MlxArray>,
    pub draft_k: usize,
}

impl DFlashTurboDraft {
    /// Truncates this parallel draft block to its leading `new_k` (`1 <= new_k <= draft_k`)
    /// high-confidence tokens before target verification.
    pub fn truncate_to(&mut self, new_k: usize) -> Result<(), MlxError> {
        let k = new_k.clamp(1, self.draft_k.max(1));
        if k >= self.draft_k {
            return Ok(());
        }
        self.tokens_cat = self.tokens_cat.slice_axis(0, 0, k as i32)?;
        self.draft_tok_arrs.truncate(k);
        self.candidate_ids.truncate(k);
        self.candidate_log_densities.truncate(k);
        self.full_log_densities.truncate(k);
        if let Some(ref conf) = self.confidences {
            self.confidences = Some(conf.slice_axis(1, 0, k as i32)?);
        }
        self.draft_k = k;
        Ok(())
    }
}

/// Pending asynchronous speculative DFlash2 draft awaiting host acceptance readback.
#[derive(Debug, Clone)]
pub struct DFlashPredraft {
    ring_update: DFlashRingUpdate,
    draft: DFlashTurboDraft,
}

/// Stateful per-request DFlash2 Turbo controller combining:
/// - In-place [`DFlashRingCache`] + zero-copy Metal 3.2 `block_attention`
/// - Optional 60% [`DraftVocabulary`] pruning + local->global ID mapping
/// - Single-launch fused Metal 3.2 `CandidateSelector`
/// - Zero-sync `predraft` / `adopt_predraft` / `discard_predraft` `async_eval` overlap
/// - Default causal block size `4` ([`DEFAULT_CAUSAL_DFLASH2_BLOCK`]).
#[derive(Debug, Clone)]
pub struct DFlashTurboSession {
    ring: DFlashRingCache,
    vocabulary: Option<DraftVocabulary>,
    default_block: usize,
    predraft: Option<DFlashPredraft>,
}

impl DFlashTurboSession {
    pub fn new(
        model: &DFlash2DraftModel,
        vocabulary: Option<DraftVocabulary>,
        dtype: Dtype,
    ) -> Result<Self, MlxError> {
        let ring = DFlashRingCache::new(model, dtype)?;
        let default_block = model.default_causal_block_size();
        Ok(Self {
            ring,
            vocabulary,
            default_block,
            predraft: None,
        })
    }

    pub const fn default_block_size(&self) -> usize {
        self.default_block
    }

    pub const fn ring_fed(&self) -> usize {
        self.ring.fed
    }

    pub fn has_predraft(&self) -> bool {
        self.predraft.is_some()
    }

    pub fn ring_cache(&self) -> &DFlashRingCache {
        &self.ring
    }

    pub fn ring_cache_mut(&mut self) -> &mut DFlashRingCache {
        &mut self.ring
    }

    /// Discards any in-flight speculative predraft without modifying the committed ring.
    pub fn discard_predraft(&mut self) {
        self.predraft = None;
    }

    /// Adopts the queued speculative predraft after host reads `committed_count` (`accepted + 1`),
    /// committing the updated ring cache and returning the already-evaluating draft block.
    pub fn adopt_predraft(&mut self, committed_count: usize) -> Result<DFlashTurboDraft, MlxError> {
        let pre = self.predraft.take().ok_or_else(|| {
            MlxError::InvalidArg("DFlashTurboSession::adopt_predraft called with no predraft".into())
        })?;
        self.ring.apply_update(pre.ring_update, committed_count);
        Ok(pre.draft)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_draft_core(
        &mut self,
        model: &DFlash2DraftModel,
        embed_tokens: &MaybeQuantizedEmbedding,
        lm_head: Option<&MaybeQuantizedLinear>,
        target_hiddens: &MlxArray,
        anchor_gpu: &MlxArray, // [1] Int32
        draft_k: usize,
        recent_tokens: &[u32],
        sampling_cfg: &GpuSamplingConfig,
        uniforms: Option<&MlxArray>,
        commit: bool,
        lazy_totals: Option<&MlxArray>,
    ) -> Result<(DFlashTurboDraft, DFlashRingUpdate), MlxError> {
        let draft_k = draft_k.max(1);
        let mask_ids = ops::broadcast_to(
            &MlxArray::from_i32(model.mask_token_id as i32),
            &[1, draft_k as i32],
        )?;
        let anchor_2d = anchor_gpu.reshape(&[1, 1])?.astype(Dtype::Int32)?;
        let noise_ids = ops::concatenate(&[&anchor_2d, &mask_ids], 1)?; // [1, draft_k + 1]
        let noise_embeds = embed_tokens.forward(&noise_ids)?;

        // Check 60% DraftVocabulary pruning (only active when fused CandidateSelector & explicit lm_head are present)
        let vocab_sel = if model.candidate_selector.is_some() && lm_head.is_some() {
            self.vocabulary
                .as_ref()
                .and_then(|v| v.select(recent_tokens))
        } else {
            None
        };

        // Run the 5-layer 4-bit DFlash2 backbone in Normal mode (NEVER route 4-bit layers
        // into Metal 3.2 `sg8`, which suffers 240x BF16 cancellation and is 1.36-1.75x slower
        // than MLX v0.32.5 NAX stock QMM).
        let (h_out, ring_update) = with_qmm_dispatch_mode(QmmDispatchMode::Normal, || {
            model.forward_block_ring(
                target_hiddens,
                &noise_embeds,
                &mut self.ring,
                commit,
                lazy_totals,
            )
        })?;
        let mask_h = h_out.slice_axis(1, 1, (draft_k + 1) as i32)?;
        // Arm `VerifyFast` ONLY around `lm_head` / `DraftVocabulary::score_logits` when
        // `draft_k in 2..=4` so large-vocab scoring hits the 8-simdgroup `msg` kernel.
        let score_head = || -> Result<MlxArray, MlxError> {
            if let (Some(vocab), Some(sel), Some(head)) =
                (&self.vocabulary, &vocab_sel, lm_head)
            {
                vocab.score_logits(&mask_h, head, sel)
            } else if let Some(head) = lm_head {
                head.forward(&mask_h)
            } else {
                embed_tokens.as_linear(&mask_h)
            }
        };
        let raw_logits = if (2..=4).contains(&draft_k) {
            with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, score_head)?
        } else {
            with_qmm_dispatch_mode(QmmDispatchMode::Normal, score_head)?
        };
        let draft_logits = model.scale_logits(&raw_logits)?;

        let draft = if let Some(selector) = model.candidate_selector.as_ref() {
            let gids = vocab_sel.as_ref().map(DraftVocabSelection::global_ids);
            let (tokens_2d, cands_3d, logq_3d, conf_2d) = selector
                .select_positions_fused_gpu_anchor(
                    &mask_h,
                    &draft_logits,
                    &anchor_gpu.reshape(&[1])?.astype(Dtype::Int32)?,
                    sampling_cfg,
                    model.config.final_logit_softcapping(),
                    gids,
                    uniforms,
                )?;
            let tokens_cat = tokens_2d.reshape(&[draft_k as i32])?.astype(Dtype::Int32)?;
            let greedy = sampling_cfg.temperature <= 0.0;
            let mut draft_tok_arrs = Vec::with_capacity(draft_k);
            let mut candidate_ids = Vec::with_capacity(draft_k);
            let mut candidate_log_densities = Vec::with_capacity(draft_k);
            for p in 0..draft_k as i32 {
                let tok_p = tokens_cat
                    .slice_axis(0, p, p + 1)?
                    .astype(Dtype::UInt32)?;
                draft_tok_arrs.push(tok_p);
                if greedy {
                    candidate_ids.push(None);
                    candidate_log_densities.push(None);
                } else {
                    let c_p = cands_3d.slice_axis(1, p, p + 1)?.squeeze_axis(1)?; // [1, C]
                    let lq_p = logq_3d.slice_axis(1, p, p + 1)?.squeeze_axis(1)?; // [1, C]
                    candidate_ids.push(Some(c_p));
                    candidate_log_densities.push(Some(lq_p));
                }
            }
            DFlashTurboDraft {
                tokens_cat,
                draft_tok_arrs,
                candidate_ids,
                candidate_log_densities,
                full_log_densities: vec![None; draft_k],
                confidences: Some(conf_2d),
                draft_k,
            }
        } else if sampling_cfg.temperature <= 0.0 {
            // Greedy fallback without CandidateSelector
            let greedy_ids = ops::argmax_axis(&draft_logits, -1, false)?
                .reshape(&[draft_k as i32])?
                .astype(Dtype::Int32)?;
            let mut draft_tok_arrs = Vec::with_capacity(draft_k);
            let mut candidate_ids = Vec::with_capacity(draft_k);
            let mut candidate_log_densities = Vec::with_capacity(draft_k);
            let mut full_log_densities = Vec::with_capacity(draft_k);
            for p in 0..draft_k as i32 {
                draft_tok_arrs.push(greedy_ids.slice_axis(0, p, p + 1)?.astype(Dtype::UInt32)?);
                candidate_ids.push(None);
                candidate_log_densities.push(None);
                full_log_densities.push(None);
            }
            DFlashTurboDraft {
                tokens_cat: greedy_ids,
                draft_tok_arrs,
                candidate_ids,
                candidate_log_densities,
                full_log_densities,
                confidences: None,
                draft_k,
            }
        } else {
            // Stochastic fallback without CandidateSelector: sample with exact post-filter density
            let vocab = draft_logits.dim(2);
            let logits_2d = draft_logits.reshape(&[draft_k as i32, vocab])?;
            let sample = gpu_sample_with_density(&logits_2d, None, sampling_cfg, None)?;
            let tokens_cat = sample
                .tokens
                .reshape(&[draft_k as i32])?
                .astype(Dtype::Int32)?;
            let mut draft_tok_arrs = Vec::with_capacity(draft_k);
            let mut candidate_ids = Vec::with_capacity(draft_k);
            let mut candidate_log_densities = Vec::with_capacity(draft_k);
            let mut full_log_densities = Vec::with_capacity(draft_k);
            for p in 0..draft_k as i32 {
                draft_tok_arrs.push(tokens_cat.slice_axis(0, p, p + 1)?.astype(Dtype::UInt32)?);
                if let (Some(ids), Some(ld)) = (&sample.topk_ids, &sample.topk_log_density) {
                    candidate_ids.push(Some(ids.slice_axis(0, p, p + 1)?));
                    candidate_log_densities.push(Some(ld.slice_axis(0, p, p + 1)?));
                    full_log_densities.push(None);
                } else if let Some(ref fld) = sample.full_log_density {
                    candidate_ids.push(None);
                    candidate_log_densities.push(None);
                    full_log_densities.push(Some(fld.slice_axis(0, p, p + 1)?));
                } else {
                    candidate_ids.push(None);
                    candidate_log_densities.push(None);
                    full_log_densities.push(None);
                }
            }
            DFlashTurboDraft {
                tokens_cat,
                draft_tok_arrs,
                candidate_ids,
                candidate_log_densities,
                full_log_densities,
                confidences: None,
                draft_k,
            }
        };

        Ok((draft, ring_update))
    }

    /// Executes a synchronous committed DFlash2 Turbo draft step.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_step(
        &mut self,
        model: &DFlash2DraftModel,
        embed_tokens: &MaybeQuantizedEmbedding,
        lm_head: &MaybeQuantizedLinear,
        committed_target_hiddens: &MlxArray,
        anchor_token: u32,
        draft_k: usize,
        recent_tokens: &[u32],
        sampling_cfg: &GpuSamplingConfig,
        uniforms: Option<&MlxArray>,
    ) -> Result<DFlashTurboDraft, MlxError> {
        self.draft_step_with_opt_head(
            model,
            embed_tokens,
            Some(lm_head),
            committed_target_hiddens,
            anchor_token,
            draft_k,
            recent_tokens,
            sampling_cfg,
            uniforms,
        )
    }

    /// Variant of [`Self::draft_step`] supporting tied embeddings (`lm_head == None`).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_step_with_opt_head(
        &mut self,
        model: &DFlash2DraftModel,
        embed_tokens: &MaybeQuantizedEmbedding,
        lm_head: Option<&MaybeQuantizedLinear>,
        committed_target_hiddens: &MlxArray,
        anchor_token: u32,
        draft_k: usize,
        recent_tokens: &[u32],
        sampling_cfg: &GpuSamplingConfig,
        uniforms: Option<&MlxArray>,
    ) -> Result<DFlashTurboDraft, MlxError> {
        self.predraft = None;
        let anchor_gpu = MlxArray::from_slice_i32(&[anchor_token as i32], &[1])?;
        let (draft, _upd) = self.run_draft_core(
            model,
            embed_tokens,
            lm_head,
            committed_target_hiddens,
            &anchor_gpu,
            draft_k,
            recent_tokens,
            sampling_cfg,
            uniforms,
            true,
            None,
        )?;
        Ok(draft)
    }

    /// Launches a **zero-sync** asynchronous next-round DFlash2 draft (`async_eval`)
    /// BEFORE host reads the current verify round's acceptance count.
    ///
    /// - `verify_target_hiddens`: all `W` verify rows (`[1, W, K * H]`).
    /// - `lazy_committed_count`: lazy GPU `[1]` (`Int32`) holding `accepted + 1`.
    /// - `lazy_anchor_token`: lazy GPU `[1]` (`Int32`) holding `final_tok`.
    ///
    /// Leaves the committed [`DFlashRingCache`] untouched until [`Self::adopt_predraft`].
    #[allow(clippy::too_many_arguments)]
    pub fn predraft(
        &mut self,
        model: &DFlash2DraftModel,
        embed_tokens: &MaybeQuantizedEmbedding,
        lm_head: &MaybeQuantizedLinear,
        verify_target_hiddens: &MlxArray,
        lazy_committed_count: &MlxArray,
        lazy_anchor_token: &MlxArray,
        draft_k: usize,
        recent_tokens: &[u32],
        sampling_cfg: &GpuSamplingConfig,
        uniforms: Option<&MlxArray>,
    ) -> Result<bool, MlxError> {
        self.predraft_with_opt_head(
            model,
            embed_tokens,
            Some(lm_head),
            verify_target_hiddens,
            lazy_committed_count,
            lazy_anchor_token,
            draft_k,
            recent_tokens,
            sampling_cfg,
            uniforms,
        )
    }

    /// Variant of [`Self::predraft`] supporting tied embeddings (`lm_head == None`).
    #[allow(clippy::too_many_arguments)]
    pub fn predraft_with_opt_head(
        &mut self,
        model: &DFlash2DraftModel,
        embed_tokens: &MaybeQuantizedEmbedding,
        lm_head: Option<&MaybeQuantizedLinear>,
        verify_target_hiddens: &MlxArray,
        lazy_committed_count: &MlxArray,
        lazy_anchor_token: &MlxArray,
        draft_k: usize,
        recent_tokens: &[u32],
        sampling_cfg: &GpuSamplingConfig,
        uniforms: Option<&MlxArray>,
    ) -> Result<bool, MlxError> {
        let w = verify_target_hiddens.dim(1) as usize;
        if w == 0 || w > self.ring.max_capacity {
            return Ok(false);
        }
        let base_arr = MlxArray::from_slice_i32(&[self.ring.fed as i32], &[1])?;
        let totals = base_arr.add(&lazy_committed_count.reshape(&[1])?.astype(Dtype::Int32)?)?;

        let (draft, ring_update) = self.run_draft_core(
            model,
            embed_tokens,
            lm_head,
            verify_target_hiddens,
            lazy_anchor_token,
            draft_k,
            recent_tokens,
            sampling_cfg,
            uniforms,
            false,
            Some(&totals),
        )?;

        // Kick off GPU execution asynchronously while host settles verify + SSE emit!
        let mut to_eval: Vec<&MlxArray> = vec![&draft.tokens_cat, &ring_update.pos];
        for c in draft.candidate_ids.iter().flatten() {
            to_eval.push(c);
        }
        for lq in draft.candidate_log_densities.iter().flatten() {
            to_eval.push(lq);
        }
        for flq in draft.full_log_densities.iter().flatten() {
            to_eval.push(flq);
        }
        if let Some(ref conf) = draft.confidences {
            to_eval.push(conf);
        }
        async_eval(&to_eval)?;

        self.predraft = Some(DFlashPredraft { ring_update, draft });
        Ok(true)
    }
}
