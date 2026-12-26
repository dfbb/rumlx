//! Optional SSD Tiered Cache Store (`PagedSsdCacheStore`) persisting evicted KV blocks
//! and Hybrid recurrent sidecars under `data_dir/prefix_cache/` with asynchronous atomic
//! writes, SHA-256 verification, background prefetch, and corruption fallback.

#[allow(unused_imports)]
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum SsdKey {
    KvBlock([u8; 32]),
    Sidecar([u8; 32]),
}

enum SsdWriteMsg {
    Write {
        key: SsdKey,
        path: PathBuf,
        payload: Vec<u8>,
    },
    Flush(mpsc::Sender<()>),
    Shutdown,
}

#[derive(Debug)]
struct SsdIndexState {
    entries: LruCache<SsdKey, (PathBuf, u64)>,
    total_bytes: u64,
}

/// Optional SSD Tiered Cache Store (P0-11) persisting evicted KV blocks and Hybrid
/// recurrent sidecars under `data_dir/prefix_cache/` with asynchronous atomic writes,
/// SHA-256 verification, background prefetch, and automatic corruption fallback.
pub struct PagedSsdCacheStore {
    root_dir: PathBuf,
    compat_sig: String,
    max_bytes: u64,
    index: Arc<Mutex<SsdIndexState>>,
    pending_writes: Arc<Mutex<HashMap<SsdKey, Vec<u8>>>>,
    prefetched: Arc<Mutex<LruCache<SsdKey, Vec<u8>>>>,
    write_tx: mpsc::SyncSender<SsdWriteMsg>,
    writer_handle: Option<JoinHandle<()>>,
    corrupt_fallbacks: AtomicU64,
}

impl PagedSsdCacheStore {
    pub fn open(
        root_dir: impl AsRef<Path>,
        compat_sig: impl Into<String>,
        max_bytes: u64,
    ) -> std::io::Result<Self> {
        let root_dir = root_dir.as_ref().to_path_buf();
        let compat_sig = compat_sig.into();
        fs::create_dir_all(&root_dir)?;
        fs::create_dir_all(root_dir.join("sidecar"))?;

        let cap = NonZeroUsize::new(65_536).unwrap();
        let mut entries = LruCache::new(cap);
        let mut total_bytes = 0u64;

        // Startup recovery scan: clean stale `_tmp_` files and index existing valid files.
        Self::scan_bucket_root(&root_dir, false, &mut entries, &mut total_bytes);
        Self::scan_bucket_root(&root_dir.join("sidecar"), true, &mut entries, &mut total_bytes);

        let index = Arc::new(Mutex::new(SsdIndexState {
            entries,
            total_bytes,
        }));
        Self::enforce_disk_budget(&index, max_bytes);

        let pending_writes: Arc<Mutex<HashMap<SsdKey, Vec<u8>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let prefetched: Arc<Mutex<LruCache<SsdKey, Vec<u8>>>> =
            Arc::new(Mutex::new(LruCache::new(NonZeroUsize::new(64).unwrap())));

        let (tx, rx) = mpsc::sync_channel::<SsdWriteMsg>(256);
        let idx_bg = Arc::clone(&index);
        let pend_bg = Arc::clone(&pending_writes);
        let writer_handle = thread::Builder::new()
            .name("rumlx-ssd-prefix-writer".into())
            .spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        SsdWriteMsg::Write { key, path, payload } => {
                            let len = payload.len() as u64;
                            if atomic_write_file(&path, &payload).is_ok() {
                                let mut idx = idx_bg.lock();
                                if let Some((_, old_len)) = idx.entries.pop(&key) {
                                    idx.total_bytes = idx.total_bytes.saturating_sub(old_len);
                                }
                                idx.entries.put(key, (path, len));
                                idx.total_bytes = idx.total_bytes.saturating_add(len);
                                drop(idx);
                                Self::enforce_disk_budget(&idx_bg, max_bytes);
                            }
                            pend_bg.lock().remove(&key);
                        }
                        SsdWriteMsg::Flush(ack) => {
                            let _ = ack.send(());
                        }
                        SsdWriteMsg::Shutdown => break,
                    }
                }
            })?;

        Ok(Self {
            root_dir,
            compat_sig,
            max_bytes,
            index,
            pending_writes,
            prefetched,
            write_tx: tx,
            writer_handle: Some(writer_handle),
            corrupt_fallbacks: AtomicU64::new(0),
        })
    }

    fn scan_bucket_root(
        base: &Path,
        is_sidecar: bool,
        entries: &mut LruCache<SsdKey, (PathBuf, u64)>,
        total_bytes: &mut u64,
    ) {
        let Ok(buckets) = fs::read_dir(base) else {
            return;
        };
        for bucket in buckets.flatten() {
            let bpath = bucket.path();
            if !bpath.is_dir() {
                continue;
            }
            let Some(bname) = bpath.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if bname.len() != 1 || !bname.chars().all(|c| c.is_ascii_hexdigit()) {
                continue;
            }
            let Ok(files) = fs::read_dir(&bpath) else {
                continue;
            };
            for file in files.flatten() {
                let fpath = file.path();
                let Some(fname) = fpath.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if fname.starts_with("_tmp_") {
                    let _ = fs::remove_file(&fpath);
                    continue;
                }
                let Some(hex_stem) = fname.strip_suffix(".safetensors") else {
                    continue;
                };
                let Ok(raw) = hex::decode(hex_stem) else {
                    continue;
                };
                if raw.len() != 32 {
                    continue;
                }
                let mut h = [0u8; 32];
                h.copy_from_slice(&raw);
                let size = file.metadata().map(|m| m.len()).unwrap_or(0);
                let key = if is_sidecar {
                    SsdKey::Sidecar(h)
                } else {
                    SsdKey::KvBlock(h)
                };
                entries.put(key, (fpath, size));
                *total_bytes = total_bytes.saturating_add(size);
            }
        }
    }

    fn enforce_disk_budget(index: &Arc<Mutex<SsdIndexState>>, max_bytes: u64) {
        let mut idx = index.lock();
        while idx.total_bytes > max_bytes {
            let Some((_, (path, sz))) = idx.entries.pop_lru() else {
                break;
            };
            let _ = fs::remove_file(&path);
            idx.total_bytes = idx.total_bytes.saturating_sub(sz);
        }
    }

    fn path_for(&self, key: SsdKey) -> PathBuf {
        let (subdir, hash) = match key {
            SsdKey::KvBlock(h) => (self.root_dir.clone(), h),
            SsdKey::Sidecar(h) => (self.root_dir.join("sidecar"), h),
        };
        let hex_str = hex::encode(hash);
        let bucket = &hex_str[..1];
        subdir.join(bucket).join(format!("{hex_str}.safetensors"))
    }

    fn contains_key(&self, key: SsdKey) -> bool {
        if self.pending_writes.lock().contains_key(&key) {
            return true;
        }
        if self.index.lock().entries.contains(&key) {
            return true;
        }
        self.path_for(key).is_file()
    }

    pub fn contains_block(&self, hash: &[u8; 32]) -> bool {
        self.contains_key(SsdKey::KvBlock(*hash))
    }

    pub fn contains_sidecar(&self, hash: &[u8; 32]) -> bool {
        self.contains_key(SsdKey::Sidecar(*hash))
    }

    pub fn block_file_path(&self, hash: &[u8; 32]) -> PathBuf {
        self.path_for(SsdKey::KvBlock(*hash))
    }

    pub fn sidecar_file_path(&self, hash: &[u8; 32]) -> PathBuf {
        self.path_for(SsdKey::Sidecar(*hash))
    }

    /// Asynchronously enqueues an evicted KV block for atomic SSD write.
    pub fn save_block_async(&self, block: &CacheBlock) -> bool {
        if self.max_bytes == 0 || block.estimated_bytes > self.max_bytes {
            return false;
        }
        let Ok(payload) = block.to_safetensors_bytes(&self.compat_sig) else {
            return false;
        };
        let key = SsdKey::KvBlock(block.hash);
        let path = self.path_for(key);
        self.pending_writes.lock().insert(key, payload.clone());
        match self.write_tx.try_send(SsdWriteMsg::Write { key, path, payload }) {
            Ok(()) => true,
            Err(_) => {
                self.pending_writes.lock().remove(&key);
                false
            }
        }
    }

    /// Asynchronously enqueues a Hybrid recurrent sidecar for atomic SSD write.
    pub fn save_sidecar_async(&self, hash: [u8; 32], sidecar: &HybridRecurrentSidecar) -> bool {
        if self.max_bytes == 0 || sidecar.estimated_bytes > self.max_bytes {
            return false;
        }
        let Ok(payload) = sidecar.to_safetensors_bytes(&self.compat_sig) else {
            return false;
        };
        let key = SsdKey::Sidecar(hash);
        let path = self.path_for(key);
        self.pending_writes.lock().insert(key, payload.clone());
        match self.write_tx.try_send(SsdWriteMsg::Write { key, path, payload }) {
            Ok(()) => true,
            Err(_) => {
                self.pending_writes.lock().remove(&key);
                false
            }
        }
    }

    /// Blocks until all queued async SSD writes have completed and renamed cleanly.
    pub fn flush(&self) {
        let (tx, rx) = mpsc::channel();
        if self.write_tx.send(SsdWriteMsg::Flush(tx)).is_ok() {
            let _ = rx.recv();
        }
    }

    /// Spawns a background file-prefetch task for upcoming SSD blocks so I/O overlaps compute.
    pub fn prefetch_blocks_async(&self, hashes: &[[u8; 32]]) {
        let to_read: Vec<(SsdKey, PathBuf)> = hashes
            .iter()
            .filter_map(|h| {
                let key = SsdKey::KvBlock(*h);
                if self.pending_writes.lock().contains_key(&key)
                    || self.prefetched.lock().contains(&key)
                {
                    return None;
                }
                let path = self.path_for(key);
                if path.is_file() {
                    Some((key, path))
                } else {
                    None
                }
            })
            .collect();
        if to_read.is_empty() {
            return;
        }
        let pref = Arc::clone(&self.prefetched);
        let _ = thread::Builder::new()
            .name("rumlx-ssd-prefix-prefetch".into())
            .spawn(move || {
                for (key, path) in to_read {
                    if let Ok(bytes) = fs::read(&path) {
                        pref.lock().put(key, bytes);
                    }
                }
            });
    }

    fn read_raw_bytes(&self, key: SsdKey) -> Option<(Vec<u8>, Option<PathBuf>)> {
        if let Some(buf) = self.pending_writes.lock().get(&key).cloned() {
            return Some((buf, None));
        }
        if let Some(buf) = self.prefetched.lock().pop(&key) {
            let path = self.path_for(key);
            return Some((buf, Some(path)));
        }
        let path = {
            let mut idx = self.index.lock();
            idx.entries.get(&key).map(|(p, _)| p.clone())
        }
        .unwrap_or_else(|| self.path_for(key));

        match fs::read(&path) {
            Ok(bytes) => Some((bytes, Some(path))),
            Err(_) => {
                let mut idx = self.index.lock();
                if let Some((_, sz)) = idx.entries.pop(&key) {
                    idx.total_bytes = idx.total_bytes.saturating_sub(sz);
                }
                None
            }
        }
    }

    fn purge_corrupt_entry(&self, key: SsdKey, path: Option<PathBuf>, reason: &str) {
        self.corrupt_fallbacks.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(
            target: "rumlx_llm::cache",
            "corrupted SSD prefix cache entry detected ({reason}); deleting and falling back to uncached prefill"
        );
        if let Some(p) = path {
            let _ = fs::remove_file(&p);
        }
        let mut idx = self.index.lock();
        if let Some((p, sz)) = idx.entries.pop(&key) {
            let _ = fs::remove_file(&p);
            idx.total_bytes = idx.total_bytes.saturating_sub(sz);
        }
    }

    pub fn load_block(&self, hash: &[u8; 32], block_id: u64) -> Option<CacheBlock> {
        let key = SsdKey::KvBlock(*hash);
        let (bytes, path) = self.read_raw_bytes(key)?;
        match CacheBlock::from_safetensors_bytes(&bytes, &self.compat_sig, *hash, block_id) {
            Ok(blk) => Some(blk),
            Err(e) => {
                self.purge_corrupt_entry(key, path, &e.to_string());
                None
            }
        }
    }

    pub fn load_sidecar(&self, hash: &[u8; 32]) -> Option<HybridRecurrentSidecar> {
        let key = SsdKey::Sidecar(*hash);
        let (bytes, path) = self.read_raw_bytes(key)?;
        match HybridRecurrentSidecar::from_safetensors_bytes(&bytes, &self.compat_sig) {
            Ok(sc) => Some(sc),
            Err(e) => {
                self.purge_corrupt_entry(key, path, &e.to_string());
                None
            }
        }
    }

    pub fn total_bytes(&self) -> u64 {
        self.index.lock().total_bytes
    }

    pub fn corrupt_fallbacks(&self) -> u64 {
        self.corrupt_fallbacks.load(Ordering::Relaxed)
    }

    pub fn clear(&self) {
        self.flush();
        self.pending_writes.lock().clear();
        self.prefetched.lock().clear();
        let mut idx = self.index.lock();
        while let Some((_, (p, _))) = idx.entries.pop_lru() {
            let _ = fs::remove_file(&p);
        }
        idx.total_bytes = 0;
    }
}

impl Drop for PagedSsdCacheStore {
    fn drop(&mut self) {
        let _ = self.write_tx.send(SsdWriteMsg::Shutdown);
        if let Some(h) = self.writer_handle.take() {
            let _ = h.join();
        }
    }
}

