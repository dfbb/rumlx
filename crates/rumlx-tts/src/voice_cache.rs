//! Joint deep-copy voice prefix snapshot cache (Backbone + all 13 Codebook Tower layers, LRU=4).
//!
//! Review Focus #4 (cache half):
//! - Cache key is `sha256(ref_audio_bytes || ref_text || speaker_tag)` with length prefixes.
//! - [`VoicePrefixSnapshot`] independently deep-copies **every** Backbone layer cache
//!   (GatedDeltaNet recurrent+conv state and FullAttn KV cache, at offset `system_rows`) AND
//!   **all 13** Tower cross-frame [`KvCache`]s (at offset `min(stop, T - 1)` per `drama3.py:271-382`).
//! - Both capture and restore directly materialize underlying KV buffers via
//!   [`KvCache::collect_eval_arrays`] (zero intermediate `Slice` nodes) so live generation
//!   mutations never corrupt cached snapshots.

use std::num::NonZeroUsize;

use lru::LruCache;
use rumlx_mlx::nn::KvCache;
use rumlx_mlx::{MlxArray, MlxError, eval};
use sha2::{Digest, Sha256};

use crate::backbone::BackboneLayerCache;
use crate::config::{TOWER_LAYER_COUNT, VOICE_CACHE_SIZE};

/// Computes the deterministic SHA-256 voice cache key over length-prefixed
/// `(ref_audio_bytes, ref_text)` pairs and `speaker_tag`.
pub fn compute_voice_cache_key(references: &[(&[u8], &str)], speaker_tag: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update((references.len() as u64).to_le_bytes());
    for (audio_bytes, ref_text) in references {
        hasher.update((audio_bytes.len() as u64).to_le_bytes());
        hasher.update(audio_bytes);
        let text_bytes = ref_text.as_bytes();
        hasher.update((text_bytes.len() as u64).to_le_bytes());
        hasher.update(text_bytes);
    }
    let tag_bytes = speaker_tag.as_bytes();
    hasher.update((tag_bytes.len() as u64).to_le_bytes());
    hasher.update(tag_bytes);
    hex::encode(hasher.finalize())
}

/// Deep-copied joint snapshot of Backbone caches (DeltaNet + FullAttn) and all 13 Tower KV caches.
#[derive(Debug, Clone)]
pub struct VoicePrefixSnapshot {
    pub backbone_caches: Vec<BackboneLayerCache>,
    pub tower_kv_caches: [KvCache; TOWER_LAYER_COUNT],
    pub backbone_offset: usize,
    pub tower_offset: usize,
}

impl VoicePrefixSnapshot {
    /// Captures an isolated deep copy of all Backbone caches and all 13 Tower [`KvCache`]s,
    /// materializing the underlying KV buffers directly via `collect_eval_arrays`.
    pub fn capture(
        backbone_caches: &[BackboneLayerCache],
        tower_caches: &[KvCache],
    ) -> Result<Self, MlxError> {
        if tower_caches.len() != TOWER_LAYER_COUNT {
            return Err(MlxError::InvalidArg(format!(
                "VoicePrefixSnapshot requires exactly {TOWER_LAYER_COUNT} tower KV caches, got {}",
                tower_caches.len()
            )));
        }

        let backbone_offset = backbone_caches
            .first()
            .map(BackboneLayerCache::offset)
            .unwrap_or(0);
        for (idx, c) in backbone_caches.iter().enumerate() {
            if c.offset() != backbone_offset {
                return Err(MlxError::InvalidArg(format!(
                    "inconsistent backbone cache offset at layer {idx}: {} != {backbone_offset}",
                    c.offset()
                )));
            }
        }

        let tower_offset = tower_caches[0].offset;
        for (idx, c) in tower_caches.iter().enumerate() {
            if c.offset != tower_offset {
                return Err(MlxError::InvalidArg(format!(
                    "inconsistent tower KV cache offset at layer {idx}: {} != {tower_offset}",
                    c.offset
                )));
            }
        }

        let mut copied_backbone = Vec::with_capacity(backbone_caches.len());
        for c in backbone_caches {
            copied_backbone.push(c.deep_copy()?);
        }

        let mut copied_tower_vec = Vec::with_capacity(TOWER_LAYER_COUNT);
        for c in tower_caches {
            copied_tower_vec.push(c.deep_copy()?);
        }

        // P0 #3 fix: directly materialize underlying KV/DeltaNet backing buffers (no `fetch()` Slices).
        let mut to_eval: Vec<&MlxArray> = Vec::with_capacity(
            copied_backbone.len() * 2 + copied_tower_vec.len() * 2,
        );
        for dc in &copied_backbone {
            dc.collect_eval_arrays(&mut to_eval);
        }
        for dc in &copied_tower_vec {
            dc.collect_eval_arrays(&mut to_eval);
        }
        if !to_eval.is_empty() {
            eval(&to_eval)?;
        }

        let tower_kv_caches: [KvCache; TOWER_LAYER_COUNT] = copied_tower_vec
            .try_into()
            .expect("tower_kv_caches length verified == TOWER_LAYER_COUNT");

        Ok(Self {
            backbone_caches: copied_backbone,
            tower_kv_caches,
            backbone_offset,
            tower_offset,
        })
    }

    /// Restores fresh, independently deep-copied live `(backbone_caches, tower_caches)` from
    /// this snapshot so subsequent decode steps cannot mutate cached tensors.
    pub fn restore(&self) -> Result<(Vec<BackboneLayerCache>, Vec<KvCache>), MlxError> {
        let mut live_backbone = Vec::with_capacity(self.backbone_caches.len());
        for c in &self.backbone_caches {
            live_backbone.push(c.deep_copy()?);
        }

        let mut live_tower = Vec::with_capacity(TOWER_LAYER_COUNT);
        for c in &self.tower_kv_caches {
            live_tower.push(c.deep_copy()?);
        }

        let mut to_eval: Vec<&MlxArray> =
            Vec::with_capacity(live_backbone.len() * 2 + live_tower.len() * 2);
        for dc in &live_backbone {
            dc.collect_eval_arrays(&mut to_eval);
        }
        for dc in &live_tower {
            dc.collect_eval_arrays(&mut to_eval);
        }
        if !to_eval.is_empty() {
            eval(&to_eval)?;
        }

        Ok((live_backbone, live_tower))
    }
}

/// Cached encoded references and prefilled system-block snapshot for a single voice key.
#[derive(Debug, Clone)]
pub struct CachedVoice {
    /// Encoded `(ref_text, dac_codes [num_codebooks, T_ref])` pairs.
    pub references: Vec<(String, MlxArray)>,
    /// Optional prefilled system-block snapshot (`Backbone + all 13 Tower layers`).
    pub prefix: Option<VoicePrefixSnapshot>,
}

/// Bounded LRU voice prefix cache (default capacity = `VOICE_CACHE_SIZE = 4`).
pub struct VoicePrefixCache {
    lru: LruCache<String, CachedVoice>,
    hits: u64,
    misses: u64,
}

impl Default for VoicePrefixCache {
    fn default() -> Self {
        Self::new(VOICE_CACHE_SIZE)
    }
}

impl VoicePrefixCache {
    /// Creates an LRU voice cache holding at most `capacity` voices (`>= 1`).
    pub fn new(capacity: usize) -> Self {
        let cap = NonZeroUsize::new(capacity.max(1)).expect("capacity >= 1");
        Self {
            lru: LruCache::new(cap),
            hits: 0,
            misses: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.lru.cap().get()
    }

    pub fn len(&self) -> usize {
        self.lru.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lru.is_empty()
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    pub fn hit_rate(&self) -> Option<f64> {
        let total = self.hits + self.misses;
        if total == 0 {
            None
        } else {
            Some(self.hits as f64 / total as f64)
        }
    }

    /// Looks up a voice entry by key (promoting it to MRU) and tracks hit/miss stats.
    pub fn get_mut(&mut self, key: &str) -> Option<&mut CachedVoice> {
        if self.lru.contains(key) {
            self.hits += 1;
            self.lru.get_mut(key)
        } else {
            self.misses += 1;
            None
        }
    }

    /// Peeks without mutating LRU order or hit/miss stats.
    pub fn peek(&self, key: &str) -> Option<&CachedVoice> {
        self.lru.peek(key)
    }

    /// Mutably peeks an existing entry without altering LRU recency or hit/miss counters
    /// (used to attach a freshly captured prefix snapshot on first miss without fabricating a hit).
    pub fn peek_mut(&mut self, key: &str) -> Option<&mut CachedVoice> {
        self.lru.peek_mut(key)
    }

    /// Inserts or updates a cached voice entry (evicting the LRU entry when full).
    pub fn put(&mut self, key: String, voice: CachedVoice) -> Option<(String, CachedVoice)> {
        self.lru.push(key, voice)
    }

    pub fn clear(&mut self) {
        self.lru.clear();
    }
}
