//! Dual-mode state snapshots and application-bounded prefix cache pool (v1.2 §6.1, Review Focus #3).
//!
//! Strictly decouples two orthogonal snapshot types:
//! 1. **Prefix Boundary Snapshot ([`Qwen4BoundarySnapshot`])**:
//!    Fixed Paged block size `PREFIX_BLOCK_SIZE = 16` (`4 × indexer_compress_ratio`),
//!    capturing and restoring ALL 5 state components at fixed boundary `T`:
//!    - 10 Full-Attention KV caches (`full_attn_kv`, BF16 or 4/8-bit quantized)
//!    - 10 QSA Lightning Indexer caches (`qsa_indexer`: `block_keys_buf` + `tail` + `total_len`)
//!    - 30 Gated DeltaNet caches (`deltanet`: `recurrent_state` + `conv_state` + `step`)
//!    - Layer 1 PLE cache (`ple_cache`: trailing 2 `token_history` + `dilation=3` len-9 `conv_state`)
//!    - 1-layer hybrid MTP state (`mtp_state`: Full-Attn KV + QSA Indexer + trailing `last_hc_hidden`)
//!
//!    Managed inside [`PrefixCachePool`] with strict byte-cap LRU eviction under `--memory-cap-bytes`.
//!
//! 2. **MTP Speculative Verification Window ([`Qwen4SpeculativeWindow`])**:
//!    Supports exact partial draft acceptance rollback for ANY `accepted in 0..=num_drafts`
//!    (`rejected = num_drafts - accepted`, `retained = accepted + 1`) across all 5 states,
//!    including single-batch MTP target-hidden replay (`verify_out.hc_hidden[:, 0..accepted]` +
//!    `embed(draft_tokens[0..accepted])`).

use std::num::NonZeroUsize;

use lru::LruCache;
use rumlx_core::TraceRegistry;
use rumlx_mlx::{MlxArray, MlxError, eval};
use sha2::{Digest, Sha256};

use crate::config::Qwen4TextConfig;
use crate::qwen4::model::{ForwardOutput, LayerCache, Qwen4Cache, Qwen4Model};
use crate::qwen4::mtp::{MtpStep0Snapshot, Qwen4MtpModule};
use crate::qwen4::ple::PleCache;
use crate::qwen4::qsa::{QsaCache, QsaIndexerCache, QsaKvStorage};

/// Fixed Paged prefix cache block size (`16 = 4 × indexer_compress_ratio`), guaranteeing
/// that Full-Attention KV and QSA Lightning Indexer block boundaries stay aligned.
pub const PREFIX_BLOCK_SIZE: usize = 16;

// ============================================================================
// 1. Prefix Boundary Snapshot (`Qwen4BoundarySnapshot`)
// ============================================================================

/// Deep-copied QSA Lightning Indexer state for one Full-Attention layer.
#[derive(Debug, Clone)]
pub struct QsaIndexerSnap {
    pub block_keys_buf: Option<MlxArray>,
    pub block_count: i32,
    pub tail: Option<MlxArray>,
    pub total_len: i32,
}

impl QsaIndexerSnap {
    pub fn from_cache(cache: &QsaIndexerCache) -> Result<Self, MlxError> {
        let copied = cache.deep_copy()?;
        Ok(Self {
            block_keys_buf: copied.block_keys_buf,
            block_count: copied.block_count,
            tail: copied.tail,
            total_len: copied.total_len,
        })
    }

    pub fn restore_into(&self, dst: &mut QsaIndexerCache) -> Result<(), MlxError> {
        dst.block_keys_buf = match &self.block_keys_buf {
            Some(b) => Some(b.deep_copy()?),
            None => None,
        };
        dst.block_count = self.block_count;
        dst.tail = match &self.tail {
            Some(t) => Some(t.deep_copy()?),
            None => None,
        };
        dst.total_len = self.total_len;
        dst.speculative_snapshot = None;
        Ok(())
    }

    pub fn estimated_nbytes(&self) -> u64 {
        let a = self
            .block_keys_buf
            .as_ref()
            .map(|x| x.nbytes() as u64)
            .unwrap_or(0);
        let b = self.tail.as_ref().map(|x| x.nbytes() as u64).unwrap_or(0);
        a + b
    }
}

/// Deep-copied Gated DeltaNet recurrent + causal conv state for one Linear-Attention layer.
#[derive(Debug, Clone)]
pub struct DeltaNetSnap {
    pub recurrent_state: Option<MlxArray>,
    pub conv_state: Option<MlxArray>,
    pub step: i32,
}

impl DeltaNetSnap {
    pub fn estimated_nbytes(&self) -> u64 {
        let a = self
            .recurrent_state
            .as_ref()
            .map(|x| x.nbytes() as u64)
            .unwrap_or(0);
        let b = self
            .conv_state
            .as_ref()
            .map(|x| x.nbytes() as u64)
            .unwrap_or(0);
        a + b
    }
}

/// Deep-copied Layer-1 PLE state (trailing 2 `token_history` + `dilation=3` len-9 `conv_state`).
#[derive(Debug, Clone)]
pub struct PleLayerSnap {
    pub layer_idx: usize,
    pub token_history: Option<Vec<i64>>,
    pub batch_size: usize,
    pub conv_state: Option<MlxArray>,
}

impl PleLayerSnap {
    pub fn from_cache(layer_idx: usize, cache: &PleCache) -> Result<Self, MlxError> {
        Ok(Self {
            layer_idx,
            token_history: cache.token_history.clone(),
            batch_size: cache.batch_size,
            conv_state: match &cache.conv_state {
                Some(c) => Some(c.deep_copy()?),
                None => None,
            },
        })
    }

    pub fn restore_into(&self, dst: &mut PleCache) -> Result<(), MlxError> {
        dst.token_history = self.token_history.clone();
        dst.batch_size = self.batch_size;
        dst.conv_state = match &self.conv_state {
            Some(c) => Some(c.deep_copy()?),
            None => None,
        };
        dst.speculative_snapshot = None;
        Ok(())
    }

    pub fn estimated_nbytes(&self) -> u64 {
        let h = self
            .token_history
            .as_ref()
            .map(|v| (v.len() * std::mem::size_of::<i64>()) as u64)
            .unwrap_or(0);
        let c = self
            .conv_state
            .as_ref()
            .map(|x| x.nbytes() as u64)
            .unwrap_or(0);
        h + c
    }
}

/// Deep-copied 1-layer hybrid MTP state (Full-Attn KV + QSA Indexer + trailing `hc_hidden`).
#[derive(Debug, Clone)]
pub struct MtpSnap {
    pub kv_layers: Vec<QsaKvStorage>,
    pub indexer_layers: Vec<QsaIndexerSnap>,
    /// Trailing pre-mixer 4-stream hidden state `[B, 1, hc_count * hidden_size]` at `token_pos - 1`.
    pub last_hc_hidden: Option<MlxArray>,
}

impl MtpSnap {
    pub fn capture(
        mtp_cache: &[QsaCache],
        last_hc_hidden: Option<&MlxArray>,
    ) -> Result<Self, MlxError> {
        let mut kv_layers = Vec::with_capacity(mtp_cache.len());
        let mut indexer_layers = Vec::with_capacity(mtp_cache.len());
        for c in mtp_cache {
            kv_layers.push(c.kv.deep_copy()?);
            indexer_layers.push(QsaIndexerSnap::from_cache(&c.indexer)?);
        }
        let last_hc_hidden = match last_hc_hidden {
            Some(h) => Some(h.deep_copy()?),
            None => None,
        };
        Ok(Self {
            kv_layers,
            indexer_layers,
            last_hc_hidden,
        })
    }

    pub fn restore_into(&self, dst: &mut [QsaCache]) -> Result<Option<MlxArray>, MlxError> {
        if dst.len() != self.kv_layers.len() {
            return Err(MlxError::InvalidArg(format!(
                "MtpSnap layer count ({}) != dst ({})",
                self.kv_layers.len(),
                dst.len()
            )));
        }
        for ((d, kv), idx) in dst
            .iter_mut()
            .zip(self.kv_layers.iter())
            .zip(self.indexer_layers.iter())
        {
            let prev_max_cap = d.kv.max_capacity();
            let mut restored_kv = kv.deep_copy()?;
            if prev_max_cap.is_some() {
                restored_kv.set_max_capacity(prev_max_cap);
            }
            d.kv = restored_kv;
            idx.restore_into(&mut d.indexer)?;
        }
        match &self.last_hc_hidden {
            Some(h) => Ok(Some(h.deep_copy()?)),
            None => Ok(None),
        }
    }

    pub fn estimated_nbytes(&self, config: &Qwen4TextConfig) -> u64 {
        let mut total = 0u64;
        for kv in &self.kv_layers {
            total = total.saturating_add(
                kv.estimated_nbytes(config.num_key_value_heads, config.head_dim),
            );
        }
        for idx in &self.indexer_layers {
            total = total.saturating_add(idx.estimated_nbytes());
        }
        if let Some(h) = &self.last_hc_hidden {
            total = total.saturating_add(h.nbytes() as u64);
        }
        total
    }
}

/// Complete fixed-boundary Qwen4 state snapshot (Spec §6.1) covering all 5 state groups.
#[derive(Debug, Clone)]
pub struct Qwen4BoundarySnapshot {
    pub token_pos: usize,
    pub full_attn_kv_len: usize,
    /// Deep-copied KV storage for all Full-Attention (QSA) layers (10 in Qwen4-35B).
    pub full_attn_kv: Vec<QsaKvStorage>,
    /// Deep-copied QSA Lightning Indexer state for all Full-Attention layers (10 in Qwen4-35B).
    pub qsa_indexer: Vec<QsaIndexerSnap>,
    /// Deep-copied Gated DeltaNet state for all Linear-Attention layers (30 in Qwen4-35B).
    pub deltanet: Vec<DeltaNetSnap>,
    /// Deep-copied Layer-1 PLE state (2 token history + dilation=3 len-9 conv state).
    pub ple_cache: Option<PleLayerSnap>,
    /// Deep-copied 1-layer hybrid MTP state + trailing 4-stream `last_hc_hidden`.
    pub mtp_state: Option<MtpSnap>,
    pub mrope_position_delta: i32,
    pub estimated_bytes: u64,
}

impl Qwen4BoundarySnapshot {
    /// Captures an isolated, materialized deep copy of all 5 Qwen4 state groups.
    pub fn capture(
        cache: &Qwen4Cache,
        mtp_cache: Option<&[QsaCache]>,
        last_hc_hidden: Option<&MlxArray>,
        config: &Qwen4TextConfig,
    ) -> Result<Self, MlxError> {
        let mut full_attn_kv = Vec::new();
        let mut qsa_indexer = Vec::new();
        let mut deltanet = Vec::new();
        let mut ple_cache = None;

        for (layer_idx, lc) in cache.layers.iter().enumerate() {
            match lc {
                LayerCache::Full(qsa) => {
                    full_attn_kv.push(qsa.kv.deep_copy()?);
                    qsa_indexer.push(QsaIndexerSnap::from_cache(&qsa.indexer)?);
                }
                LayerCache::Linear(dn) => {
                    let rec = match &dn.deltanet.state {
                        Some(s) => Some(s.deep_copy()?),
                        None => None,
                    };
                    let conv = match &dn.deltanet.conv_state {
                        Some(c) => Some(c.deep_copy()?),
                        None => None,
                    };
                    deltanet.push(DeltaNetSnap {
                        recurrent_state: rec,
                        conv_state: conv,
                        step: dn.deltanet.step,
                    });
                    if let Some(p) = &dn.ple {
                        ple_cache = Some(PleLayerSnap::from_cache(layer_idx, p)?);
                    }
                }
            }
        }

        let mtp_state = match mtp_cache {
            Some(mc) => Some(MtpSnap::capture(mc, last_hc_hidden)?),
            None => None,
        };

        // Materialize ALL 5 snapshot state groups (including all 10 full_attn_kv layers
        // and the 11th MTP full-attention KV layer!) so cached prefixes never retain lazy
        // computation graph ancestors or 16× oversized backing KV buffers.
        let mut to_eval: Vec<&MlxArray> = Vec::new();
        for kv in &full_attn_kv {
            kv.collect_eval_arrays(&mut to_eval);
        }
        for idx in &qsa_indexer {
            if let Some(b) = &idx.block_keys_buf {
                to_eval.push(b);
            }
            if let Some(t) = &idx.tail {
                to_eval.push(t);
            }
        }
        for dn in &deltanet {
            if let Some(s) = &dn.recurrent_state {
                to_eval.push(s);
            }
            if let Some(c) = &dn.conv_state {
                to_eval.push(c);
            }
        }
        if let Some(p) = &ple_cache
            && let Some(c) = &p.conv_state
        {
            to_eval.push(c);
        }
        if let Some(m) = &mtp_state {
            for kv in &m.kv_layers {
                kv.collect_eval_arrays(&mut to_eval);
            }
            for idx in &m.indexer_layers {
                if let Some(b) = &idx.block_keys_buf {
                    to_eval.push(b);
                }
                if let Some(t) = &idx.tail {
                    to_eval.push(t);
                }
            }
            if let Some(h) = &m.last_hc_hidden {
                to_eval.push(h);
            }
        }
        eval(&to_eval)?;

        let mut estimated_bytes = 0u64;
        for kv in &full_attn_kv {
            estimated_bytes = estimated_bytes
                .saturating_add(kv.estimated_nbytes(config.num_key_value_heads, config.head_dim));
        }
        for idx in &qsa_indexer {
            estimated_bytes = estimated_bytes.saturating_add(idx.estimated_nbytes());
        }
        for dn in &deltanet {
            estimated_bytes = estimated_bytes.saturating_add(dn.estimated_nbytes());
        }
        if let Some(p) = &ple_cache {
            estimated_bytes = estimated_bytes.saturating_add(p.estimated_nbytes());
        }
        if let Some(m) = &mtp_state {
            estimated_bytes = estimated_bytes.saturating_add(m.estimated_nbytes(config));
        }

        Ok(Self {
            token_pos: cache.token_pos(),
            full_attn_kv_len: cache.full_attn_kv_len(),
            full_attn_kv,
            qsa_indexer,
            deltanet,
            ple_cache,
            mtp_state,
            mrope_position_delta: cache.mrope_position_delta,
            estimated_bytes,
        })
    }

    /// Restores all 5 state groups into fresh/reused live caches via materialized deep copies,
    /// returning the restored trailing `last_hc_hidden` (if MTP snapshot was present).
    pub fn restore_into(
        &self,
        cache: &mut Qwen4Cache,
        mut mtp_cache: Option<&mut [QsaCache]>,
    ) -> Result<Option<MlxArray>, MlxError> {
        let mut full_i = 0usize;
        let mut linear_i = 0usize;

        for (layer_idx, lc) in cache.layers.iter_mut().enumerate() {
            match lc {
                LayerCache::Full(qsa) => {
                    let kv_src = self.full_attn_kv.get(full_i).ok_or_else(|| {
                        MlxError::InvalidArg("Qwen4BoundarySnapshot full_attn_kv count mismatch".into())
                    })?;
                    let idx_src = self.qsa_indexer.get(full_i).ok_or_else(|| {
                        MlxError::InvalidArg("Qwen4BoundarySnapshot qsa_indexer count mismatch".into())
                    })?;
                    let prev_max_cap = qsa.kv.max_capacity().or(cache.max_context);
                    let mut restored_kv = kv_src.deep_copy()?;
                    if prev_max_cap.is_some() {
                        restored_kv.set_max_capacity(prev_max_cap);
                    }
                    qsa.kv = restored_kv;
                    idx_src.restore_into(&mut qsa.indexer)?;
                    full_i += 1;
                }
                LayerCache::Linear(dn) => {
                    let src = self.deltanet.get(linear_i).ok_or_else(|| {
                        MlxError::InvalidArg("Qwen4BoundarySnapshot deltanet count mismatch".into())
                    })?;
                    dn.deltanet.state = match &src.recurrent_state {
                        Some(s) => Some(s.deep_copy()?),
                        None => None,
                    };
                    dn.deltanet.conv_state = match &src.conv_state {
                        Some(c) => Some(c.deep_copy()?),
                        None => None,
                    };
                    dn.deltanet.step = src.step;
                    dn.deltanet.speculative_snapshot = None;

                    if let Some(p_snap) = &self.ple_cache
                        && p_snap.layer_idx == layer_idx
                    {
                        let ple_dst = dn.ple.get_or_insert_with(PleCache::new);
                        p_snap.restore_into(ple_dst)?;
                    }
                    linear_i += 1;
                }
            }
        }
        cache.mrope_position_delta = self.mrope_position_delta;

        let restored_last_hc = match (mtp_cache.as_deref_mut(), &self.mtp_state) {
            (Some(mc), Some(ms)) => ms.restore_into(mc)?,
            _ => None,
        };

        // Materialize all restored arrays (including all 10 backbone full-attn KV layers and
        // the 11th MTP KV layer) so live request caches are fully decoupled from snapshot buffers.
        let mut to_eval: Vec<&MlxArray> = Vec::new();
        cache.collect_eval_arrays(&mut to_eval);
        if let Some(mc) = mtp_cache.as_deref() {
            for c in mc {
                c.collect_eval_arrays(&mut to_eval);
            }
        }
        if let Some(h) = &restored_last_hc {
            to_eval.push(h);
        }
        eval(&to_eval)?;

        Ok(restored_last_hc)
    }
}

// ============================================================================
// Prefix Cache Pool (Fixed Block-16 Paged Hashing + Hard-Cap Byte LRU)
// ============================================================================

/// Telemetry reported by [`PrefixCachePool`] for `/api/stats`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PrefixCacheStats {
    pub lookups: u64,
    pub hits: u64,
    pub total_prompt_tokens: u64,
    pub cached_prefix_tokens: u64,
    pub current_bytes: u64,
    pub max_bytes: u64,
    pub entry_count: usize,
}

impl PrefixCacheStats {
    pub fn hit_rate(&self) -> f64 {
        if self.total_prompt_tokens == 0 {
            0.0
        } else {
            (self.cached_prefix_tokens as f64) / (self.total_prompt_tokens as f64)
        }
    }
}

/// Application-level hard-bounded LRU pool of block-16 aligned [`Qwen4BoundarySnapshot`]s.
///
/// Enforces `--memory-cap-bytes` directly on cache structures rather than relying on
/// MLX's advisory `mlx_set_memory_limit`.
pub struct PrefixCachePool {
    lru: LruCache<[u8; 32], Qwen4BoundarySnapshot>,
    current_bytes: u64,
    max_bytes: u64,
    salt: [u8; 16],
    lookups: u64,
    hits: u64,
    total_prompt_tokens: u64,
    cached_prefix_tokens: u64,
}

impl PrefixCachePool {
    pub fn new(max_bytes: u64, kv_bits: Option<i32>, has_mtp: bool) -> Self {
        let mut h = Sha256::new();
        h.update(b"rumlx-qwen4-prefix-v1:");
        h.update([kv_bits.unwrap_or(0) as u8, u8::from(has_mtp)]);
        let digest = h.finalize();
        let mut salt = [0u8; 16];
        salt.copy_from_slice(&digest[..16]);

        // Unbounded count cap; actual bound is strictly enforced by `max_bytes`.
        let cap = NonZeroUsize::new(4096).unwrap();
        Self {
            lru: LruCache::new(cap),
            current_bytes: 0,
            max_bytes,
            salt,
            lookups: 0,
            hits: 0,
            total_prompt_tokens: 0,
            cached_prefix_tokens: 0,
        }
    }

    /// Computes chained SHA-256 hashes for every block-16 boundary (`16, 32, 48, ...`).
    pub fn block_hashes(&self, tokens: &[u32]) -> Vec<(usize, [u8; 32])> {
        let n_blocks = tokens.len() / PREFIX_BLOCK_SIZE;
        let mut out = Vec::with_capacity(n_blocks);
        let mut prev = [0u8; 32];
        for b in 0..n_blocks {
            let start = b * PREFIX_BLOCK_SIZE;
            let end = start + PREFIX_BLOCK_SIZE;
            let mut hasher = Sha256::new();
            hasher.update(self.salt);
            hasher.update(prev);
            for &tok in &tokens[start..end] {
                hasher.update(tok.to_le_bytes());
            }
            let digest: [u8; 32] = hasher.finalize().into();
            out.push((end, digest));
            prev = digest;
        }
        out
    }

    /// Finds the longest cached block-16 boundary strictly shorter than `tokens.len()`
    /// (leaving at least 1 token so the caller computes next-token logits).
    pub fn match_longest_prefix(
        &mut self,
        tokens: &[u32],
    ) -> Option<(usize, Qwen4BoundarySnapshot)> {
        self.lookups += 1;
        self.total_prompt_tokens = self.total_prompt_tokens.saturating_add(tokens.len() as u64);

        if tokens.len() <= PREFIX_BLOCK_SIZE || self.max_bytes == 0 {
            return None;
        }
        let max_usable = tokens.len() - 1;
        let hashes = self.block_hashes(&tokens[..max_usable]);
        for (boundary_len, key) in hashes.into_iter().rev() {
            if let Some(snap) = self.lru.get(&key) {
                self.hits += 1;
                self.cached_prefix_tokens = self
                    .cached_prefix_tokens
                    .saturating_add(boundary_len as u64);
                return Some((boundary_len, snap.clone()));
            }
        }
        None
    }

    /// Inserts a block-16 aligned boundary snapshot, evicting LRU entries until
    /// `current_bytes + snap.estimated_bytes <= max_bytes`.
    pub fn insert(&mut self, prefix_tokens: &[u32], snapshot: Qwen4BoundarySnapshot) -> bool {
        if self.max_bytes == 0
            || prefix_tokens.is_empty()
            || !prefix_tokens.len().is_multiple_of(PREFIX_BLOCK_SIZE)
            || snapshot.token_pos != prefix_tokens.len()
        {
            return false;
        }
        let bytes = snapshot.estimated_bytes;
        if bytes > self.max_bytes {
            return false;
        }

        let Some((_, key)) = self.block_hashes(prefix_tokens).pop() else {
            return false;
        };

        if let Some(old) = self.lru.pop(&key) {
            self.current_bytes = self.current_bytes.saturating_sub(old.estimated_bytes);
        }

        let mut evicted = false;
        while self.current_bytes.saturating_add(bytes) > self.max_bytes {
            if let Some((_, victim)) = self.lru.pop_lru() {
                self.current_bytes = self.current_bytes.saturating_sub(victim.estimated_bytes);
                evicted = true;
            } else {
                break;
            }
        }
        if evicted {
            let _ = rumlx_mlx::clear_cache();
        }

        if self.current_bytes.saturating_add(bytes) > self.max_bytes {
            return false;
        }

        self.current_bytes = self.current_bytes.saturating_add(bytes);
        self.lru.put(key, snapshot);
        true
    }

    pub fn clear(&mut self) {
        self.lru.clear();
        self.current_bytes = 0;
        let _ = rumlx_mlx::clear_cache();
    }

    pub fn stats(&self) -> PrefixCacheStats {
        PrefixCacheStats {
            lookups: self.lookups,
            hits: self.hits,
            total_prompt_tokens: self.total_prompt_tokens,
            cached_prefix_tokens: self.cached_prefix_tokens,
            current_bytes: self.current_bytes,
            max_bytes: self.max_bytes,
            entry_count: self.lru.len(),
        }
    }
}

// ============================================================================
// 2. MTP Speculative Verification Window (`Qwen4SpeculativeWindow`)
// ============================================================================

/// Transactional MTP speculative verification & zero-drift rollback coordinator
/// (Review Focus #3, Spec §6.1).
///
/// Orchestrates all 5 synchronized rollbacks after verifying `[last_tok, d_0..d_{K-1}]`:
/// 1. Backbone 10 Full-Attn KV `trim(rejected)`
/// 2. Backbone 10 `QsaIndexerSpeculativeSnapshot` replay across `compress_ratio = 4`
/// 3. Backbone 30 `DeltaNetSpeculativeSnapshot` (`step_states[accepted]` + `conv_combined` slice)
/// 4. Layer-1 `PleSpeculativeSnapshot` (`token_history` + `dilation=3` `conv_state`)
/// 5. MTP cache rolled back to `mtp_offset_before + 1` + single-batch target-hidden replay of
///    `verify_out.hc_hidden[:, 0..accepted]` + `embed(draft_tokens[0..accepted])`.
#[derive(Debug, Clone)]
pub struct Qwen4SpeculativeWindow {
    pub num_drafts: usize,
    pub draft_tokens: Vec<u32>,
    pub mtp_step0_snap: MtpStep0Snapshot,
}

impl Qwen4SpeculativeWindow {
    /// Runs target model verification on `[last_tok, d_0..d_{K-1}]` with
    /// `capture_verify = true` so all 30 DeltaNet, 10 QSA Indexer, and Layer-1 PLE
    /// speculative snapshots are recorded atomically.
    pub fn verify_target(
        &self,
        model: &Qwen4Model,
        cache: &mut Qwen4Cache,
        last_tok: u32,
        trace: Option<&TraceRegistry>,
    ) -> Result<ForwardOutput, MlxError> {
        let mut verify_ids = Vec::with_capacity(self.num_drafts + 1);
        verify_ids.push(last_tok);
        verify_ids.extend_from_slice(&self.draft_tokens);
        model.forward_tokens(&verify_ids, cache, true, trace)
    }

    /// Commits `accepted in 0..=num_drafts` draft tokens and rolls back all 5 state groups,
    /// returning `(next_last_hc_hidden, optional_mtp_replay_topk_indices)`.
    #[allow(clippy::too_many_arguments)]
    pub fn rollback_and_resync(
        &self,
        model: &Qwen4Model,
        cache: &mut Qwen4Cache,
        mtp: &Qwen4MtpModule,
        mtp_cache: &mut [QsaCache],
        verify_out: &ForwardOutput,
        accepted: usize,
        trace: Option<&TraceRegistry>,
    ) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
        if accepted > self.num_drafts {
            return Err(MlxError::InvalidArg(format!(
                "Qwen4SpeculativeWindow accepted ({accepted}) > num_drafts ({})",
                self.num_drafts
            )));
        }

        // States 1–4: Backbone 10 Full-Attn KV + 10 QSA Indexers + 30 DeltaNets + Layer-1 PLE
        model.rollback_backbone_cache(cache, accepted, self.num_drafts)?;

        // State 5a: Roll back MTP KV + QSA Indexer to exact `mtp_offset_before + 1`
        self.mtp_step0_snap.rollback_mtp_cache(mtp_cache);

        // State 5b: If accepted > 0, single-batch replay exact target `hc_hidden[:, 0..accepted]`
        // paired with `embed(draft_tokens[0..accepted])` so MTP KV has zero drift from target!
        let mut replay_topk = None;
        if accepted > 0 {
            let acc_i32 = accepted as i32;
            let sync_h = verify_out.hc_hidden.slice_axis(1, 0, acc_i32)?;
            let sync_ids_i32: Vec<i32> = self.draft_tokens[..accepted]
                .iter()
                .map(|&t| t as i32)
                .collect();
            let sync_toks = MlxArray::from_slice_i32(&sync_ids_i32, &[1, acc_i32])?;
            let sync_emb = model.embed_tokens(&sync_toks)?;
            let (_, _, topk_opt) = mtp.forward(
                &sync_h,
                &sync_emb,
                mtp_cache,
                cache.mrope_position_delta,
                trace,
                model.graph_ids.mtp,
            )?;
            replay_topk = topk_opt;
        }

        // Next round's exact target hidden state is `verify_out.hc_hidden[:, accepted..accepted+1]`
        let next_idx = accepted as i32;
        let next_hc_hidden = verify_out.hc_hidden.slice_axis(1, next_idx, next_idx + 1)?;
        Ok((next_hc_hidden, replay_topk))
    }
}
