//! Standard KV-backed [`LlmCache`] (`StandardKvLlmCache`), its [`PrefixSnapshot`]
//! implementation (`StandardKvPrefixSnapshot`), and a family-neutral LRU prefix pool
//! (`GenericPrefixCachePool`) built purely on the [`LlmCache`] snapshot seam.

use std::any::Any;
use std::num::NonZeroUsize;

use lru::LruCache;
use rumlx_mlx::{MlxArray, MlxError};

use crate::traits::{LlmCache, PrefixSnapshot};

/// Deep-copied standard per-layer KV snapshot captured at a prompt token boundary.
#[derive(Debug)]
pub struct StandardKvPrefixSnapshot {
    pub layers: Vec<rumlx_mlx::KvCache>,
    pub token_count: usize,
    pub estimated_bytes: u64,
}

impl PrefixSnapshot for StandardKvPrefixSnapshot {
    fn token_count(&self) -> usize {
        self.token_count
    }

    fn estimated_bytes(&self) -> u64 {
        self.estimated_bytes
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Reusable per-request `LlmCache` backed by standard per-layer [`rumlx_mlx::KvCache`] slots,
/// suitable for standard GQA / MoE transformer models (`Hy-MT3` / `glm4_moe` / `hy_v3`, etc.).
#[derive(Debug)]
pub struct StandardKvLlmCache {
    pub layers: Vec<rumlx_mlx::KvCache>,
    pub max_context: Option<usize>,
}

impl StandardKvLlmCache {
    pub fn new(num_layers: usize, max_context: Option<usize>) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let mut c = rumlx_mlx::KvCache::new();
            c.set_max_capacity(max_context);
            layers.push(c);
        }
        Self {
            layers,
            max_context,
        }
    }
}

impl LlmCache for StandardKvLlmCache {
    fn token_pos(&self) -> usize {
        self.layers.first().map(|c| c.offset).unwrap_or(0)
    }

    fn set_max_context(&mut self, max_context: usize) {
        self.max_context = Some(max_context);
        for c in &mut self.layers {
            c.set_max_capacity(Some(max_context));
        }
    }

    fn reset(&mut self) {
        for c in &mut self.layers {
            c.reset();
        }
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        for c in &self.layers {
            c.collect_eval_arrays(out);
        }
    }

    fn capture_prefix_snapshot(&self) -> Result<Option<Box<dyn PrefixSnapshot>>, MlxError> {
        let token_count = self.token_pos();
        let mut layers = Vec::with_capacity(self.layers.len());
        let mut estimated_bytes = 0u64;
        for layer in &self.layers {
            let cloned = layer.deep_copy()?;
            let mut arrays = Vec::new();
            cloned.collect_eval_arrays(&mut arrays);
            for arr in arrays {
                estimated_bytes = estimated_bytes.saturating_add(arr.nbytes() as u64);
            }
            layers.push(cloned);
        }
        Ok(Some(Box::new(StandardKvPrefixSnapshot {
            layers,
            token_count,
            estimated_bytes,
        })))
    }

    fn restore_prefix_snapshot(&mut self, snapshot: &dyn PrefixSnapshot) -> Result<bool, MlxError> {
        let Some(snap) = snapshot.as_any().downcast_ref::<StandardKvPrefixSnapshot>() else {
            return Ok(false);
        };
        if snap.layers.len() != self.layers.len() {
            return Ok(false);
        }
        let mut restored = Vec::with_capacity(snap.layers.len());
        for layer in &snap.layers {
            let mut copy = layer.deep_copy()?;
            copy.set_max_capacity(self.max_context);
            restored.push(copy);
        }
        self.layers = restored;
        Ok(true)
    }

    fn truncate_to(&mut self, new_len: usize) -> Result<bool, MlxError> {
        for c in &mut self.layers {
            c.truncate(new_len);
        }
        Ok(true)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Family-neutral byte-bounded LRU prefix cache pool operating solely on the
/// [`LlmCache::capture_prefix_snapshot`] / [`LlmCache::restore_prefix_snapshot`] seam.
///
/// Any `LlmModel` whose `LlmCache` implements `PrefixSnapshot` (such as `StandardKvLlmCache`)
/// can reuse cached prompt prefixes without downcasting to concrete cache types.
pub struct GenericPrefixCachePool {
    max_bytes: u64,
    used_bytes: u64,
    entries: LruCache<Vec<u32>, Box<dyn PrefixSnapshot>>,
    lookups: u64,
    hits: u64,
    total_prompt_tokens: u64,
    cached_prefix_tokens: u64,
}

impl GenericPrefixCachePool {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            entries: LruCache::new(NonZeroUsize::new(256).expect("non-zero capacity")),
            lookups: 0,
            hits: 0,
            total_prompt_tokens: 0,
            cached_prefix_tokens: 0,
        }
    }

    pub fn stats(&self) -> crate::cache::PrefixCacheStats {
        crate::cache::PrefixCacheStats {
            lookups: self.lookups,
            hits: self.hits,
            total_prompt_tokens: self.total_prompt_tokens,
            cached_prefix_tokens: self.cached_prefix_tokens,
            current_bytes: self.used_bytes,
            max_bytes: self.max_bytes,
            entry_count: self.entries.len(),
            ssd_hits: 0,
            ssd_bytes: 0,
            ssd_corrupt_fallbacks: 0,
        }
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
    }

    /// Captures a snapshot from `cache` and stores it under `prefix_tokens` when supported
    /// and within `max_bytes`. Returns `Ok(true)` if stored.
    pub fn insert_from_cache(
        &mut self,
        prefix_tokens: Vec<u32>,
        cache: &dyn LlmCache,
    ) -> Result<bool, MlxError> {
        if self.max_bytes == 0 || prefix_tokens.is_empty() {
            return Ok(false);
        }
        let Some(snapshot) = cache.capture_prefix_snapshot()? else {
            return Ok(false);
        };
        let bytes = snapshot.estimated_bytes().max(1);
        if bytes > self.max_bytes {
            return Ok(false);
        }
        if let Some(prev) = self.entries.pop(&prefix_tokens) {
            self.used_bytes = self.used_bytes.saturating_sub(prev.estimated_bytes().max(1));
        }
        while self.used_bytes.saturating_add(bytes) > self.max_bytes {
            let Some((_, evicted)) = self.entries.pop_lru() else {
                break;
            };
            self.used_bytes = self
                .used_bytes
                .saturating_sub(evicted.estimated_bytes().max(1));
        }
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.entries.put(prefix_tokens, snapshot);
        Ok(true)
    }

    /// Finds the longest strict prefix (`matched_len < prompt_tokens.len()`) in the pool
    /// and restores it into `cache`. Returns the restored token count (`0` on miss).
    pub fn match_and_restore(
        &mut self,
        prompt_tokens: &[u32],
        cache: &mut dyn LlmCache,
    ) -> Result<usize, MlxError> {
        if prompt_tokens.len() <= 1 {
            return Ok(0);
        }
        self.lookups += 1;
        self.total_prompt_tokens += prompt_tokens.len() as u64;
        if self.entries.is_empty() {
            return Ok(0);
        }
        let best_key = self
            .entries
            .iter()
            .filter(|(k, _)| k.len() < prompt_tokens.len() && prompt_tokens.starts_with(k))
            .max_by_key(|(k, _)| k.len())
            .map(|(k, _)| k.clone());
        let Some(key) = best_key else {
            return Ok(0);
        };
        let Some(snapshot) = self.entries.get(&key) else {
            return Ok(0);
        };
        if cache.restore_prefix_snapshot(snapshot.as_ref())? {
            let matched = snapshot.token_count();
            if matched > 0 {
                self.hits += 1;
                self.cached_prefix_tokens += matched as u64;
            }
            Ok(matched)
        } else {
            Ok(0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rumlx_mlx::Dtype;

    #[test]
    fn test_standard_kv_prefix_snapshot_roundtrip_and_truncate() {
        let mut cache = StandardKvLlmCache::new(2, Some(64));
        let k = MlxArray::zeros(&[1, 2, 4, 8], Dtype::Float32).expect("zeros k");
        let v = MlxArray::zeros(&[1, 2, 4, 8], Dtype::Float32).expect("zeros v");
        for layer in &mut cache.layers {
            let _ = layer.update_and_fetch(&k, &v).expect("append kv");
        }
        assert_eq!(cache.token_pos(), 4);

        let mut pool = GenericPrefixCachePool::new(1024 * 1024);
        assert!(
            pool.insert_from_cache(vec![10, 20, 30, 40], &cache)
                .expect("insert snapshot")
        );
        assert_eq!(pool.len(), 1);
        assert!(pool.used_bytes() > 0);

        let mut target = StandardKvLlmCache::new(2, Some(64));
        let matched = pool
            .match_and_restore(&[10, 20, 30, 40, 50], &mut target)
            .expect("restore snapshot");
        assert_eq!(matched, 4);
        assert_eq!(target.token_pos(), 4);

        // Strict prefix requirement: exact prompt match does not restore full prompt
        let mut target_exact = StandardKvLlmCache::new(2, Some(64));
        let matched_exact = pool
            .match_and_restore(&[10, 20, 30, 40], &mut target_exact)
            .expect("exact prompt");
        assert_eq!(matched_exact, 0);

        let stats = pool.stats();
        assert_eq!(stats.lookups, 2);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.total_prompt_tokens, 9);
        assert_eq!(stats.cached_prefix_tokens, 4);
        assert_eq!(stats.entry_count, 1);
        assert_eq!(stats.current_bytes, pool.used_bytes());
        assert!(stats.current_bytes > 0);
        assert_eq!(stats.max_bytes, 1024 * 1024);

        assert!(target.truncate_to(2).expect("truncate"));
        assert_eq!(target.token_pos(), 2);
    }
}
