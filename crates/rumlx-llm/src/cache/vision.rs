//! Vision Feature Cache (`VisionFeatureCache`): RAM LRU + optional SSD safetensors
//! persistence keyed by `(model_compat, sha256(image_bytes))`.

#[allow(unused_imports)]
use super::*;

/// Default Vision Feature Cache RAM budget (1 GiB).
pub const DEFAULT_VISION_CACHE_RAM_BYTES: u64 = 1024 * 1024 * 1024;
/// Default Vision Feature Cache RAM entry cap.
pub const DEFAULT_VISION_CACHE_MAX_ENTRIES: usize = 20;
/// Default Vision Feature Cache SSD budget (10 GiB).
pub const DEFAULT_VISION_CACHE_SSD_BYTES: u64 = 10 * 1024 * 1024 * 1024;

// ============================================================================
// 5. Vision Feature Cache (RAM LRU + Optional SSD Safetensors Persistence, P1-10)
// ============================================================================

/// Cached output of Qwen4-VL image preprocessing + 27-layer ViT encoding.
#[derive(Debug, Clone)]
pub struct CachedVisionFeatures {
    pub visual_embeds: MlxArray,
    pub grid_thw: [i32; 3],
    pub num_vision_tokens: usize,
    pub estimated_bytes: u64,
}

/// Telemetry counters for [`VisionFeatureCache`].
#[derive(Debug, Clone, Copy, Default)]
pub struct VisionCacheStats {
    pub lookups: u64,
    pub ram_hits: u64,
    pub ssd_hits: u64,
    pub ram_bytes: u64,
    pub ram_entries: usize,
    pub ssd_bytes: u64,
    pub ssd_corrupt_fallbacks: u64,
}

#[derive(Debug, Serialize, Deserialize)]
struct VisionJsonMeta {
    grid_thw: [i32; 3],
    num_vision_tokens: usize,
}

enum VisionWriteMsg {
    Write {
        hash: [u8; 32],
        path: PathBuf,
        payload: Vec<u8>,
    },
    Flush(mpsc::Sender<()>),
    Shutdown,
}

struct VisionSsdState {
    entries: LruCache<[u8; 32], (PathBuf, u64)>,
    total_bytes: u64,
}

/// RAM LRU + optional SSD persistence cache for VLM image embeddings (`visual_embeds` +
/// `grid_thw`), keyed by `(model_compat, sha256(image_bytes))` (P1-10).
///
/// Multi-turn VLM requests carrying the same image skip BOTH CPU image preprocessing and
/// the full 27-layer ViT forward pass!
pub struct VisionFeatureCache {
    compat_sig: String,
    ram_lru: LruCache<[u8; 32], CachedVisionFeatures>,
    ram_bytes: u64,
    max_ram_bytes: u64,

    ssd_dir: Option<PathBuf>,
    ssd_max_bytes: u64,
    ssd_index: Arc<Mutex<VisionSsdState>>,
    ssd_pending: Arc<Mutex<HashMap<[u8; 32], Vec<u8>>>>,
    ssd_tx: Option<mpsc::SyncSender<VisionWriteMsg>>,
    ssd_handle: Option<JoinHandle<()>>,

    lookups: u64,
    ram_hits: u64,
    ssd_hits: u64,
    ssd_corrupt_fallbacks: u64,
}

impl VisionFeatureCache {
    pub fn new(
        model_compat_key: &str,
        max_ram_bytes: u64,
        max_ram_entries: usize,
        ssd_dir: Option<PathBuf>,
        ssd_max_bytes: u64,
    ) -> Self {
        let compat_sig = format!("rumlx-vision-v1:{model_compat_key}");
        let entry_cap = NonZeroUsize::new(max_ram_entries.max(1)).unwrap();

        let mut ssd_entries = LruCache::new(NonZeroUsize::new(8192).unwrap());
        let mut ssd_total_bytes = 0u64;
        let mut active_ssd_dir = None;

        if let Some(dir) = ssd_dir
            && ssd_max_bytes > 0
            && fs::create_dir_all(&dir).is_ok()
        {
            Self::scan_ssd_dir(&dir, &mut ssd_entries, &mut ssd_total_bytes);
            active_ssd_dir = Some(dir);
        }

        let ssd_index = Arc::new(Mutex::new(VisionSsdState {
            entries: ssd_entries,
            total_bytes: ssd_total_bytes,
        }));
        Self::trim_ssd_budget(&ssd_index, ssd_max_bytes);
        let ssd_pending: Arc<Mutex<HashMap<[u8; 32], Vec<u8>>>> =
            Arc::new(Mutex::new(HashMap::new()));

        let (ssd_tx, ssd_handle) = if active_ssd_dir.is_some() {
            let (tx, rx) = mpsc::sync_channel::<VisionWriteMsg>(64);
            let idx_bg = Arc::clone(&ssd_index);
            let pend_bg = Arc::clone(&ssd_pending);
            let handle = thread::Builder::new()
                .name("rumlx-vision-ssd-writer".into())
                .spawn(move || {
                    while let Ok(msg) = rx.recv() {
                        match msg {
                            VisionWriteMsg::Write {
                                hash,
                                path,
                                payload,
                            } => {
                                let len = payload.len() as u64;
                                if atomic_write_file(&path, &payload).is_ok() {
                                    let mut idx = idx_bg.lock();
                                    if let Some((_, old_len)) = idx.entries.pop(&hash) {
                                        idx.total_bytes = idx.total_bytes.saturating_sub(old_len);
                                    }
                                    idx.entries.put(hash, (path, len));
                                    idx.total_bytes = idx.total_bytes.saturating_add(len);
                                    drop(idx);
                                    Self::trim_ssd_budget(&idx_bg, ssd_max_bytes);
                                }
                                pend_bg.lock().remove(&hash);
                            }
                            VisionWriteMsg::Flush(ack) => {
                                let _ = ack.send(());
                            }
                            VisionWriteMsg::Shutdown => break,
                        }
                    }
                })
                .ok();
            (Some(tx), handle)
        } else {
            (None, None)
        };

        Self {
            compat_sig,
            ram_lru: LruCache::new(entry_cap),
            ram_bytes: 0,
            max_ram_bytes,
            ssd_dir: active_ssd_dir,
            ssd_max_bytes,
            ssd_index,
            ssd_pending,
            ssd_tx,
            ssd_handle,
            lookups: 0,
            ram_hits: 0,
            ssd_hits: 0,
            ssd_corrupt_fallbacks: 0,
        }
    }

    /// Returns the compatibility signature isolating this cache on disk.
    pub fn compat_sig(&self) -> &str {
        &self.compat_sig
    }

    fn scan_ssd_dir(
        dir: &Path,
        entries: &mut LruCache<[u8; 32], (PathBuf, u64)>,
        total_bytes: &mut u64,
    ) {
        let Ok(buckets) = fs::read_dir(dir) else {
            return;
        };
        for b in buckets.flatten() {
            let bp = b.path();
            if !bp.is_dir() {
                continue;
            }
            let Ok(files) = fs::read_dir(&bp) else {
                continue;
            };
            for f in files.flatten() {
                let fp = f.path();
                let Some(name) = fp.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if name.starts_with("_tmp_") {
                    let _ = fs::remove_file(&fp);
                    continue;
                }
                let Some(stem) = name.strip_suffix(".safetensors") else {
                    continue;
                };
                let Ok(raw) = hex::decode(stem) else {
                    continue;
                };
                if raw.len() != 32 {
                    continue;
                }
                let mut h = [0u8; 32];
                h.copy_from_slice(&raw);
                let sz = f.metadata().map(|m| m.len()).unwrap_or(0);
                entries.put(h, (fp, sz));
                *total_bytes = total_bytes.saturating_add(sz);
            }
        }
    }

    fn trim_ssd_budget(index: &Arc<Mutex<VisionSsdState>>, max_bytes: u64) {
        let mut idx = index.lock();
        while idx.total_bytes > max_bytes {
            let Some((_, (p, sz))) = idx.entries.pop_lru() else {
                break;
            };
            let _ = fs::remove_file(&p);
            idx.total_bytes = idx.total_bytes.saturating_sub(sz);
        }
    }

    /// Computes canonical SHA-256 content hash for raw image bytes (also usable directly
    /// in VLM `extra_key_ranges` for [`BlockPagedPrefixCache`]).
    pub fn image_sha256(image_bytes: &[u8]) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(image_bytes);
        hasher.finalize().into()
    }

    pub fn ssd_file_path(&self, image_hash: &[u8; 32]) -> Option<PathBuf> {
        let dir = self.ssd_dir.as_ref()?;
        let hex_str = hex::encode(image_hash);
        Some(dir.join(&hex_str[..1]).join(format!("{hex_str}.safetensors")))
    }

    pub fn flush_ssd(&self) {
        if let Some(tx) = &self.ssd_tx {
            let (ack_tx, ack_rx) = mpsc::channel();
            if tx.send(VisionWriteMsg::Flush(ack_tx)).is_ok() {
                let _ = ack_rx.recv();
            }
        }
    }

    /// Looks up cached vision features by raw image bytes (checking RAM LRU first, then SSD).
    pub fn get(&mut self, image_bytes: &[u8]) -> Option<CachedVisionFeatures> {
        let hash = Self::image_sha256(image_bytes);
        self.get_by_hash(&hash)
    }

    pub fn get_by_hash(&mut self, image_hash: &[u8; 32]) -> Option<CachedVisionFeatures> {
        self.lookups += 1;
        if let Some(entry) = self.ram_lru.get(image_hash) {
            self.ram_hits += 1;
            return Some(entry.clone());
        }

        // Check in-flight async SSD write buffer or persisted SSD file.
        let raw_opt = if let Some(buf) = self.ssd_pending.lock().get(image_hash).cloned() {
            Some((buf, None))
        } else if let Some(path) = self.ssd_file_path(image_hash) {
            fs::read(&path).ok().map(|b| (b, Some(path)))
        } else {
            None
        };
        let (bytes, path_opt) = raw_opt?;

        match self.decode_entry(&bytes) {
            Ok(feat) => {
                self.ssd_hits += 1;
                self.insert_ram_only(*image_hash, feat.clone());
                Some(feat)
            }
            Err(e) => {
                self.ssd_corrupt_fallbacks += 1;
                tracing::warn!(
                    target: "rumlx_llm::cache",
                    "corrupted VisionFeatureCache SSD file ({e}); deleting and recomputing ViT"
                );
                if let Some(p) = path_opt {
                    let _ = fs::remove_file(&p);
                }
                let mut idx = self.ssd_index.lock();
                if let Some((p, sz)) = idx.entries.pop(image_hash) {
                    let _ = fs::remove_file(&p);
                    idx.total_bytes = idx.total_bytes.saturating_sub(sz);
                }
                None
            }
        }
    }

    fn decode_entry(&self, bytes: &[u8]) -> Result<CachedVisionFeatures, MlxError> {
        let (mut tensors, json_meta) = deserialize_safetensors_checked(bytes, &self.compat_sig)?;
        let meta: VisionJsonMeta = serde_json::from_str(&json_meta)
            .map_err(|e| MlxError::Safetensors(format!("vision json decode failed: {e}")))?;
        let embeds = tensors
            .remove("visual_embeds")
            .ok_or_else(|| MlxError::Safetensors("missing visual_embeds tensor".into()))?;
        if !array_all_finite(&embeds)? {
            return Err(MlxError::Safetensors(
                "visual_embeds contains NaN/Inf".into(),
            ));
        }
        let estimated_bytes = embeds.nbytes() as u64;
        Ok(CachedVisionFeatures {
            visual_embeds: embeds,
            grid_thw: meta.grid_thw,
            num_vision_tokens: meta.num_vision_tokens,
            estimated_bytes,
        })
    }

    fn insert_ram_only(&mut self, hash: [u8; 32], feat: CachedVisionFeatures) -> bool {
        if self.max_ram_bytes == 0 || feat.estimated_bytes > self.max_ram_bytes {
            return false;
        }
        if let Some(old) = self.ram_lru.pop(&hash) {
            self.ram_bytes = self.ram_bytes.saturating_sub(old.estimated_bytes);
        }
        let mut evicted = false;
        while self.ram_bytes.saturating_add(feat.estimated_bytes) > self.max_ram_bytes
            || self.ram_lru.len() >= self.ram_lru.cap().get()
        {
            let Some((_, victim)) = self.ram_lru.pop_lru() else {
                break;
            };
            self.ram_bytes = self.ram_bytes.saturating_sub(victim.estimated_bytes);
            evicted = true;
        }
        if evicted {
            let _ = safe_clear_cache();
        }
        if self.ram_bytes.saturating_add(feat.estimated_bytes) > self.max_ram_bytes {
            return false;
        }
        self.ram_bytes = self.ram_bytes.saturating_add(feat.estimated_bytes);
        self.ram_lru.put(hash, feat);
        true
    }

    /// Inserts materialized `(visual_embeds, grid_thw, num_vision_tokens)` into RAM LRU
    /// and asynchronously persists to SSD (when configured). Rejects non-finite embeddings.
    pub fn insert(
        &mut self,
        image_bytes: &[u8],
        visual_embeds: &MlxArray,
        grid_thw: [i32; 3],
        num_vision_tokens: usize,
    ) -> Result<bool, MlxError> {
        let hash = Self::image_sha256(image_bytes);
        self.insert_by_hash(hash, visual_embeds, grid_thw, num_vision_tokens)
    }

    pub fn insert_by_hash(
        &mut self,
        hash: [u8; 32],
        visual_embeds: &MlxArray,
        grid_thw: [i32; 3],
        num_vision_tokens: usize,
    ) -> Result<bool, MlxError> {
        if !array_all_finite(visual_embeds)? {
            return Ok(false);
        }
        let copied = visual_embeds.deep_copy()?;
        copied.eval()?;
        let estimated_bytes = copied.nbytes() as u64;
        let feat = CachedVisionFeatures {
            visual_embeds: copied,
            grid_thw,
            num_vision_tokens,
            estimated_bytes,
        };

        if let (Some(tx), Some(path)) = (&self.ssd_tx, self.ssd_file_path(&hash))
            && estimated_bytes <= self.ssd_max_bytes
        {
            let mut tensors = BTreeMap::new();
            tensors.insert(
                "visual_embeds".to_string(),
                array_to_serialized_tensor(&feat.visual_embeds)?,
            );
            let json_meta = serde_json::to_string(&VisionJsonMeta {
                grid_thw,
                num_vision_tokens,
            })
            .map_err(|e| MlxError::Safetensors(format!("vision json encode failed: {e}")))?;
            if let Ok(payload) =
                serialize_safetensors_checked(&tensors, &self.compat_sig, &json_meta)
            {
                self.ssd_pending.lock().insert(hash, payload.clone());
                if tx
                    .try_send(VisionWriteMsg::Write {
                        hash,
                        path,
                        payload,
                    })
                    .is_err()
                {
                    self.ssd_pending.lock().remove(&hash);
                }
            }
        }

        Ok(self.insert_ram_only(hash, feat))
    }

    pub fn stats(&self) -> VisionCacheStats {
        VisionCacheStats {
            lookups: self.lookups,
            ram_hits: self.ram_hits,
            ssd_hits: self.ssd_hits,
            ram_bytes: self.ram_bytes,
            ram_entries: self.ram_lru.len(),
            ssd_bytes: self.ssd_index.lock().total_bytes,
            ssd_corrupt_fallbacks: self.ssd_corrupt_fallbacks,
        }
    }
}

impl Drop for VisionFeatureCache {
    fn drop(&mut self) {
        if let Some(tx) = &self.ssd_tx {
            let _ = tx.send(VisionWriteMsg::Shutdown);
        }
        if let Some(h) = self.ssd_handle.take() {
            let _ = h.join();
        }
    }
}

