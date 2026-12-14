//! Dual-mode state snapshots, Block-Paged Prefix Cache (RAM + optional SSD tier),
//! split compressed Hybrid recurrent sidecar, Vision Feature Cache, and MTP
//! speculative verification rollback coordinator (Spec §6.1, P0-10/11, P1-9/10, P2-5).
//!
//! Strictly decouples:
//! 1. **Block-Paged Prefix Cache ([`BlockPagedPrefixCache`])**:
//!    - Chained SHA-256 block hashes (`PREFIX_BLOCK_SIZE = 16`, incorporating `model_name`,
//!      KV compatibility signature without `has_mtp`, and VLM `extra_key_ranges`).
//!    - Incremental per-block KV + QSA Indexer slices (`<= 16` tokens each) with reference
//!      counting (`ref_count`), Copy-on-Write (`cow_clone_block` / `fork_block_table`),
//!      O(1) LRU eviction, and non-aligned tail block indexing (`tail_index`).
//!    - Split compressed [`HybridRecurrentSidecar`] (30 DeltaNet + Layer-1 PLE with
//!      `Float32` / `BFloat16` / `RhtInt8` / `RhtInt16` compression, `isfinite` check,
//!      walk-back truncation to the latest valid recurrent checkpoint, and independent
//!      MTP sidecar LRU keyed by backbone tip hash).
//!    - Optional **SSD Tiering ([`PagedSsdCacheStore`])** under `data_dir/prefix_cache/`:
//!      16-bucket sharded `.safetensors` files with embedded SHA-256 checksums, atomic
//!      `_tmp_<uuid>` -> `sync_all` -> `rename` background writer (never blocks Metal!),
//!      async prefetch queue, and automatic corruption/crash fallback to uncached prefill.
//!
//! 2. **Vision Feature Cache ([`VisionFeatureCache`])**:
//!    - RAM LRU + optional SSD safetensors persistence under `data_dir/vision_cache/`
//!      keyed by `(model_compat, sha256(image_bytes))` caching `(visual_embeds, grid_thw)`
//!      so multi-turn VLM requests skip redundant image preprocessing and 27-layer ViT.
//!
//! 3. **Legacy Boundary Snapshot Pool ([`Qwen4BoundarySnapshot`] / [`PrefixCachePool`])**
//!    retained for full backward compatibility.
//!
//! 4. **MTP Speculative Verification Window ([`Qwen4SpeculativeWindow`])**:
//!    - Supports exact partial draft acceptance rollback for ANY `accepted in 0..=num_drafts`
//!      across all 5 state groups, plus P0-7 fused replay + step-0 draft (`LastTokenOnly`).

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};

use lru::LruCache;
use parking_lot::Mutex;
use rumlx_core::TraceRegistry;
use rumlx_mlx::kernels::{rht_rotate_forward, rht_rotate_inverse, rht_sign_vector};
use rumlx_mlx::{
    Dtype, KvQuantFormat, MlxArray, MlxError, Nvfp4KvCache, Nvfp4Tensor, QmmDispatchMode,
    current_qmm_dispatch_mode, eval, ops, safe_clear_cache, with_qmm_dispatch_mode,
};
use safetensors::SafeTensors;
use safetensors::tensor::TensorView;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::Qwen4TextConfig;
use crate::qwen4::model::{ForwardOutput, LayerCache, Qwen4Cache, Qwen4Model};
use crate::qwen4::mtp::{MtpStep0Snapshot, Qwen4MtpModule};
use crate::qwen4::ple::PleCache;
use crate::qwen4::qsa::{QsaCache, QsaIndexerCache, QsaKvStorage};

/// Fixed Paged prefix cache block size (`16 = 4 × indexer_compress_ratio`), guaranteeing
/// that Full-Attention KV and QSA Lightning Indexer block boundaries stay aligned.
pub const PREFIX_BLOCK_SIZE: usize = 16;

/// QSA Lightning Indexer compression ratio (4 tokens per compressed block key).
const INDEXER_COMPRESS_RATIO: usize = 4;

/// Default RHT seed for DeltaNet recurrent-state sidecar compression (`RhtInt8` / `RhtInt16`).
const DELTANET_SIDECAR_RHT_SEED: u64 = 0x517cc1b727220a95;

/// Default Vision Feature Cache RAM budget (1 GiB).
pub const DEFAULT_VISION_CACHE_RAM_BYTES: u64 = 1024 * 1024 * 1024;
/// Default Vision Feature Cache RAM entry cap.
pub const DEFAULT_VISION_CACHE_MAX_ENTRIES: usize = 20;
/// Default Vision Feature Cache SSD budget (10 GiB).
pub const DEFAULT_VISION_CACHE_SSD_BYTES: u64 = 10 * 1024 * 1024 * 1024;

// ============================================================================
// Shared Safetensors Serialization, Integrity & Finiteness Helpers
// ============================================================================

#[derive(Debug, Clone)]
struct SerializedTensor {
    shape: Vec<usize>,
    dtype: safetensors::Dtype,
    bytes: Vec<u8>,
}

fn dtype_to_safetensors(dt: Dtype) -> Result<safetensors::Dtype, MlxError> {
    match dt {
        Dtype::Bool => Ok(safetensors::Dtype::BOOL),
        Dtype::UInt8 => Ok(safetensors::Dtype::U8),
        Dtype::UInt16 => Ok(safetensors::Dtype::U16),
        Dtype::UInt32 => Ok(safetensors::Dtype::U32),
        Dtype::UInt64 => Ok(safetensors::Dtype::U64),
        Dtype::Int8 => Ok(safetensors::Dtype::I8),
        Dtype::Int16 => Ok(safetensors::Dtype::I16),
        Dtype::Int32 => Ok(safetensors::Dtype::I32),
        Dtype::Int64 => Ok(safetensors::Dtype::I64),
        Dtype::Float16 => Ok(safetensors::Dtype::F16),
        Dtype::Float32 => Ok(safetensors::Dtype::F32),
        Dtype::Float64 => Ok(safetensors::Dtype::F64),
        Dtype::BFloat16 => Ok(safetensors::Dtype::BF16),
        Dtype::Complex64 => Err(MlxError::Safetensors(
            "Complex64 is not supported in safetensors cache serialization".into(),
        )),
    }
}

fn array_to_serialized_tensor(arr: &MlxArray) -> Result<SerializedTensor, MlxError> {
    let dt = arr.dtype();
    let st_dt = dtype_to_safetensors(dt)?;
    let shape: Vec<usize> = arr.shape().into_iter().map(|d| d.max(0) as usize).collect();
    if arr.size() == 0 {
        return Ok(SerializedTensor {
            shape,
            dtype: st_dt,
            bytes: Vec::new(),
        });
    }
    let contig = ops::contiguous(arr, false)?;
    let flat = contig.flatten(0, -1)?;
    let bytes = ops::view(&flat, Dtype::UInt8)?.to_vec_u8()?;
    Ok(SerializedTensor {
        shape,
        dtype: st_dt,
        bytes,
    })
}

fn tensor_view_to_array(view: &TensorView<'_>) -> Result<MlxArray, MlxError> {
    let dtype = Dtype::from_safetensors(view.dtype())?;
    let shape: Vec<i32> = view
        .shape()
        .iter()
        .map(|&d| i32::try_from(d))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| MlxError::Safetensors("tensor dimension overflows i32".into()))?;
    MlxArray::from_raw_bytes(view.data(), &shape, dtype)
}

/// Returns `true` iff every element in `arr` is finite (no NaN or ±Inf).
pub fn array_all_finite(arr: &MlxArray) -> Result<bool, MlxError> {
    if arr.size() == 0 || !arr.dtype().is_float() {
        return Ok(true);
    }
    let finite = ops::isfinite(arr)?;
    ops::all(&finite, false)?.item_bool()
}

fn compute_tensors_sha256(tensors: &BTreeMap<String, SerializedTensor>, json_meta: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"rumlx-st-v1:");
    hasher.update((json_meta.len() as u64).to_le_bytes());
    hasher.update(json_meta.as_bytes());
    for (name, t) in tensors {
        hasher.update((name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(format!("{:?}", t.dtype).as_bytes());
        hasher.update((t.shape.len() as u64).to_le_bytes());
        for &d in &t.shape {
            hasher.update((d as u64).to_le_bytes());
        }
        hasher.update((t.bytes.len() as u64).to_le_bytes());
        hasher.update(&t.bytes);
    }
    hex::encode(hasher.finalize())
}

const PERSISTENT_CACHE_VERSION: &str = "2";

/// Builds a collision-resistant model compatibility identity binding BOTH `model_id`
/// and a SHA-256 digest of the canonicalized checkpoint path, preventing distinct
/// 2-level weight directories with identical leaf names (e.g. `A/weights` vs `B/weights`)
/// from ever colliding on persisted prefix or vision caches.
pub fn model_cache_identity(model_id: &str, model_path: &Path) -> String {
    let canonical = fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf());
    let path_str = canonical.to_string_lossy();
    let mut h = Sha256::new();
    h.update(path_str.as_bytes());
    let digest = h.finalize();
    let mut hex = String::with_capacity(16);
    for b in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    format!("{model_id}@p{hex}")
}

fn serialize_safetensors_checked(
    tensors: &BTreeMap<String, SerializedTensor>,
    compat_sig: &str,
    json_meta: &str,
) -> Result<Vec<u8>, MlxError> {
    let payload_sha256 = compute_tensors_sha256(tensors, json_meta);
    let mut views: Vec<(&str, TensorView<'_>)> = Vec::with_capacity(tensors.len());
    for (name, t) in tensors {
        let tv = TensorView::new(t.dtype, t.shape.clone(), &t.bytes)
            .map_err(|e| MlxError::Safetensors(format!("TensorView build failed for {name}: {e}")))?;
        views.push((name.as_str(), tv));
    }
    let mut metadata = HashMap::with_capacity(4);
    metadata.insert("version".to_string(), PERSISTENT_CACHE_VERSION.to_string());
    metadata.insert("compat_sig".to_string(), compat_sig.to_string());
    metadata.insert("payload_sha256".to_string(), payload_sha256);
    metadata.insert("json_meta".to_string(), json_meta.to_string());

    safetensors::serialize(views, Some(metadata))
        .map_err(|e| MlxError::Safetensors(format!("safetensors serialize failed: {e}")))
}

fn deserialize_safetensors_checked(
    bytes: &[u8],
    expected_compat_sig: &str,
) -> Result<(BTreeMap<String, MlxArray>, String), MlxError> {
    let (_hdr_size, header) = SafeTensors::read_metadata(bytes)
        .map_err(|e| MlxError::Safetensors(format!("invalid safetensors header: {e}")))?;
    let meta = header
        .metadata()
        .as_ref()
        .ok_or_else(|| MlxError::Safetensors("missing cache metadata header".into()))?;
    if meta.get("version").map(String::as_str) != Some(PERSISTENT_CACHE_VERSION) {
        return Err(MlxError::Safetensors("cache version mismatch".into()));
    }
    if meta.get("compat_sig").map(String::as_str) != Some(expected_compat_sig) {
        return Err(MlxError::Safetensors(
            "cache compatibility signature mismatch".into(),
        ));
    }
    let expected_sha = meta
        .get("payload_sha256")
        .ok_or_else(|| MlxError::Safetensors("missing payload_sha256".into()))?;
    let json_meta = meta
        .get("json_meta")
        .ok_or_else(|| MlxError::Safetensors("missing json_meta".into()))?
        .clone();

    let st = SafeTensors::deserialize(bytes)
        .map_err(|e| MlxError::Safetensors(format!("safetensors deserialize failed: {e}")))?;

    let mut names: Vec<String> = st.names().into_iter().map(str::to_string).collect();
    names.sort();

    let mut hasher = Sha256::new();
    hasher.update(b"rumlx-st-v1:");
    hasher.update((json_meta.len() as u64).to_le_bytes());
    hasher.update(json_meta.as_bytes());

    let mut out = BTreeMap::new();
    for name in names {
        let tv = st
            .tensor(&name)
            .map_err(|e| MlxError::Safetensors(format!("missing tensor {name}: {e}")))?;
        hasher.update((name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(format!("{:?}", tv.dtype()).as_bytes());
        hasher.update((tv.shape().len() as u64).to_le_bytes());
        for &d in tv.shape() {
            hasher.update((d as u64).to_le_bytes());
        }
        hasher.update((tv.data().len() as u64).to_le_bytes());
        hasher.update(tv.data());

        let arr = tensor_view_to_array(&tv)?;
        out.insert(name, arr);
    }

    let actual_sha = hex::encode(hasher.finalize());
    if &actual_sha != expected_sha {
        return Err(MlxError::Safetensors(format!(
            "cache checksum mismatch: expected {expected_sha}, got {actual_sha}"
        )));
    }
    Ok((out, json_meta))
}

fn atomic_write_file(target: &Path, payload: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_name = format!("_tmp_{}.safetensors", uuid::Uuid::new_v4());
    let tmp_path = target.with_file_name(tmp_name);
    let write_res = (|| -> std::io::Result<()> {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(payload)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    Ok(())
}

// ============================================================================
// 1. Prefix Boundary Snapshot (`Qwen4BoundarySnapshot`)
// ============================================================================

/// Deep-copied QSA Lightning Indexer state for one Full-Attention layer.
#[derive(Debug, Clone)]
pub struct QsaIndexerSnap {
    pub block_keys_buf: Option<MlxArray>,
    pub block_count: i32,
    pub tail: Option<MlxArray>,
    /// Preserved trailing unaligned M-RoPE `(cos, sin)` buffers (P2-5).
    pub tail_mrope: Option<(MlxArray, MlxArray)>,
    pub total_len: i32,
}

impl QsaIndexerSnap {
    pub fn from_cache(cache: &QsaIndexerCache) -> Result<Self, MlxError> {
        let copied = cache.deep_copy()?;
        Ok(Self {
            block_keys_buf: copied.block_keys_buf,
            block_count: copied.block_count,
            tail: copied.tail,
            tail_mrope: copied.tail_mrope,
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
        dst.tail_mrope = match &self.tail_mrope {
            Some((c, s)) => Some((c.deep_copy()?, s.deep_copy()?)),
            None => None,
        };
        dst.total_len = self.total_len;
        dst.speculative_snapshot = None;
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

    pub fn estimated_nbytes(&self) -> u64 {
        let a = self
            .block_keys_buf
            .as_ref()
            .map(|x| x.nbytes() as u64)
            .unwrap_or(0);
        let b = self.tail.as_ref().map(|x| x.nbytes() as u64).unwrap_or(0);
        let c = self
            .tail_mrope
            .as_ref()
            .map(|(cos, sin)| (cos.nbytes() + sin.nbytes()) as u64)
            .unwrap_or(0);
        a + b + c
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
        let token_history = match (&cache.token_history, &cache.gpu_token_history) {
            (Some(h), _) => Some(h.clone()),
            (None, Some(gpu_h)) => Some(gpu_h.to_vec_i64()?),
            (None, None) => None,
        };
        Ok(Self {
            layer_idx,
            token_history,
            batch_size: cache.batch_size,
            conv_state: match &cache.conv_state {
                Some(c) => Some(c.deep_copy()?),
                None => None,
            },
        })
    }

    pub fn restore_into(&self, dst: &mut PleCache) -> Result<(), MlxError> {
        dst.token_history = self.token_history.clone();
        dst.gpu_token_history = None;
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
        let snap = Self {
            kv_layers,
            indexer_layers,
            last_hc_hidden,
        };
        let mut to_eval: Vec<&MlxArray> = Vec::new();
        for kv in &snap.kv_layers {
            kv.collect_eval_arrays(&mut to_eval);
        }
        for idx in &snap.indexer_layers {
            idx.collect_eval_arrays(&mut to_eval);
        }
        if let Some(h) = &snap.last_hc_hidden {
            to_eval.push(h);
        }
        if !to_eval.is_empty() {
            eval(&to_eval)?;
        }
        Ok(snap)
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

        let mut to_eval: Vec<&MlxArray> = Vec::new();
        for kv in &full_attn_kv {
            kv.collect_eval_arrays(&mut to_eval);
        }
        for idx in &qsa_indexer {
            idx.collect_eval_arrays(&mut to_eval);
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
                idx.collect_eval_arrays(&mut to_eval);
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
                        MlxError::InvalidArg(
                            "Qwen4BoundarySnapshot full_attn_kv count mismatch".into(),
                        )
                    })?;
                    let idx_src = self.qsa_indexer.get(full_i).ok_or_else(|| {
                        MlxError::InvalidArg(
                            "Qwen4BoundarySnapshot qsa_indexer count mismatch".into(),
                        )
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
                    dn.deltanet.reset();
                    dn.deltanet.state = match &src.recurrent_state {
                        Some(s) => Some(s.deep_copy()?),
                        None => None,
                    };
                    dn.deltanet.conv_state = match &src.conv_state {
                        Some(c) => Some(c.deep_copy()?),
                        None => None,
                    };
                    dn.deltanet.step = src.step;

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
// 2. Legacy Prefix Cache Pool (Retained for Backward Compatibility)
// ============================================================================

/// Telemetry reported by prefix caches for `/api/stats`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PrefixCacheStats {
    pub lookups: u64,
    pub hits: u64,
    pub total_prompt_tokens: u64,
    pub cached_prefix_tokens: u64,
    pub current_bytes: u64,
    pub max_bytes: u64,
    pub entry_count: usize,
    pub ssd_hits: u64,
    pub ssd_bytes: u64,
    pub ssd_corrupt_fallbacks: u64,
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
            let _ = safe_clear_cache();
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
        let _ = safe_clear_cache();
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
            ssd_hits: 0,
            ssd_bytes: 0,
            ssd_corrupt_fallbacks: 0,
        }
    }
}

// ============================================================================
// 3. Split Compressed Hybrid Recurrent Sidecar (P1-9)
// ============================================================================

/// Storage compression mode for the 30 Gated DeltaNet recurrent states in
/// [`HybridRecurrentSidecar`] (P1-9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DeltaNetSidecarDtype {
    /// Lossless F32 storage (1×).
    Float32,
    /// Direct BF16 cast (2× compression).
    #[default]
    BFloat16,
    /// Orthogonal RHT rotation + per-row symmetric INT8 quantization (4× compression).
    RhtInt8,
    /// Orthogonal RHT rotation + per-row symmetric INT16 quantization (2× compression, near-F32).
    RhtInt16,
}

/// Compressed snapshot of one Gated DeltaNet layer (`recurrent_state` + lossless `conv_state`).
#[derive(Debug, Clone)]
pub struct CompressedDeltaNetSnap {
    pub recurrent_state: Option<MlxArray>,
    pub recurrent_scale: Option<MlxArray>,
    pub storage_dtype: DeltaNetSidecarDtype,
    pub orig_dtype: Dtype,
    pub rht_applied: bool,
    pub conv_state: Option<MlxArray>,
    pub step: i32,
}

impl CompressedDeltaNetSnap {
    /// Compresses a live DeltaNet `(state, conv_state, step)` into a sidecar entry,
    /// returning `Err` if any floating value is NaN/Inf.
    pub fn compress(
        state: Option<&MlxArray>,
        conv_state: Option<&MlxArray>,
        step: i32,
        mode: DeltaNetSidecarDtype,
    ) -> Result<Self, MlxError> {
        let conv_copy = match conv_state {
            Some(c) => {
                if !array_all_finite(c)? {
                    return Err(MlxError::InvalidArg(
                        "DeltaNet conv_state contains NaN/Inf; refusing to cache".into(),
                    ));
                }
                Some(c.deep_copy()?)
            }
            None => None,
        };

        let Some(s) = state else {
            return Ok(Self {
                recurrent_state: None,
                recurrent_scale: None,
                storage_dtype: mode,
                orig_dtype: Dtype::Float32,
                rht_applied: false,
                conv_state: conv_copy,
                step,
            });
        };

        if !array_all_finite(s)? {
            return Err(MlxError::InvalidArg(
                "DeltaNet recurrent_state contains NaN/Inf; refusing to cache".into(),
            ));
        }

        let orig_dtype = s.dtype();
        let (rec_out, scale_out, rht_applied) = match mode {
            DeltaNetSidecarDtype::Float32 => (s.astype(Dtype::Float32)?.deep_copy()?, None, false),
            DeltaNetSidecarDtype::BFloat16 => {
                (s.astype(Dtype::BFloat16)?.deep_copy()?, None, false)
            }
            DeltaNetSidecarDtype::RhtInt8 | DeltaNetSidecarDtype::RhtInt16 => {
                let s_f32 = s.astype(Dtype::Float32)?;
                let last_dim = *s_f32.shape().last().unwrap_or(&0);
                let use_rht = last_dim > 0 && (last_dim & (last_dim - 1)) == 0;
                let work = if use_rht {
                    let signs = rht_sign_vector(last_dim, DELTANET_SIDECAR_RHT_SEED)?;
                    rht_rotate_forward(&s_f32, &signs)?
                } else {
                    s_f32
                };
                let qmax = if mode == DeltaNetSidecarDtype::RhtInt8 {
                    127.0f32
                } else {
                    32767.0f32
                };
                let abs_max = ops::max_axis(&ops::abs(&work)?, -1, true)?;
                let scale = ops::maximum(
                    &abs_max.div(&MlxArray::from_f32(qmax))?,
                    &MlxArray::from_f32(1e-12),
                )?;
                let scaled = ops::round(&work.div(&scale)?, 0)?;
                let clipped = ops::clip(
                    &scaled,
                    Some(&MlxArray::from_f32(-qmax)),
                    Some(&MlxArray::from_f32(qmax)),
                )?;
                let q = if mode == DeltaNetSidecarDtype::RhtInt8 {
                    clipped.astype(Dtype::Int8)?.deep_copy()?
                } else {
                    clipped.astype(Dtype::Int16)?.deep_copy()?
                };
                (q, Some(scale.astype(Dtype::Float32)?.deep_copy()?), use_rht)
            }
        };

        Ok(Self {
            recurrent_state: Some(rec_out),
            recurrent_scale: scale_out,
            storage_dtype: mode,
            orig_dtype,
            rht_applied,
            conv_state: conv_copy,
            step,
        })
    }

    /// Decompresses back into live DeltaNet `(state, conv_state)` arrays with finiteness validation.
    pub fn decompress(&self) -> Result<(Option<MlxArray>, Option<MlxArray>), MlxError> {
        let state = match &self.recurrent_state {
            None => None,
            Some(q) => {
                let restored = match self.storage_dtype {
                    DeltaNetSidecarDtype::Float32 | DeltaNetSidecarDtype::BFloat16 => {
                        if q.dtype() == self.orig_dtype {
                            q.deep_copy()?
                        } else {
                            q.astype(self.orig_dtype)?
                        }
                    }
                    DeltaNetSidecarDtype::RhtInt8 | DeltaNetSidecarDtype::RhtInt16 => {
                        let scale = self.recurrent_scale.as_ref().ok_or_else(|| {
                            MlxError::InvalidArg("missing recurrent_scale for RHT sidecar".into())
                        })?;
                        let deq = q.astype(Dtype::Float32)?.mul(scale)?;
                        let unrot = if self.rht_applied {
                            let last_dim = *deq.shape().last().unwrap_or(&0);
                            let signs = rht_sign_vector(last_dim, DELTANET_SIDECAR_RHT_SEED)?;
                            rht_rotate_inverse(&deq, &signs)?
                        } else {
                            deq
                        };
                        if self.orig_dtype == Dtype::Float32 {
                            unrot
                        } else {
                            unrot.astype(self.orig_dtype)?
                        }
                    }
                };
                if !array_all_finite(&restored)? {
                    return Err(MlxError::InvalidArg(
                        "restored DeltaNet recurrent_state is non-finite".into(),
                    ));
                }
                Some(restored)
            }
        };

        let conv = match &self.conv_state {
            None => None,
            Some(c) => {
                if !array_all_finite(c)? {
                    return Err(MlxError::InvalidArg(
                        "restored DeltaNet conv_state is non-finite".into(),
                    ));
                }
                Some(c.deep_copy()?)
            }
        };
        Ok((state, conv))
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(s) = &self.recurrent_state {
            out.push(s);
        }
        if let Some(sc) = &self.recurrent_scale {
            out.push(sc);
        }
        if let Some(c) = &self.conv_state {
            out.push(c);
        }
    }

    pub fn estimated_nbytes(&self) -> u64 {
        let a = self
            .recurrent_state
            .as_ref()
            .map(|x| x.nbytes() as u64)
            .unwrap_or(0);
        let b = self
            .recurrent_scale
            .as_ref()
            .map(|x| x.nbytes() as u64)
            .unwrap_or(0);
        let c = self
            .conv_state
            .as_ref()
            .map(|x| x.nbytes() as u64)
            .unwrap_or(0);
        a + b + c
    }
}

/// Independent Hybrid recurrent checkpoint (30 DeltaNet layers + Layer-1 PLE),
/// decoupled from paged Full-Attention KV blocks so walk-back and SSD tiering can
/// evict or restore recurrent states separately (P1-9).
#[derive(Debug, Clone)]
pub struct HybridRecurrentSidecar {
    pub token_pos: usize,
    pub mrope_position_delta: i32,
    pub deltanet: Vec<CompressedDeltaNetSnap>,
    pub ple_cache: Option<PleLayerSnap>,
    pub estimated_bytes: u64,
}

#[derive(Debug, Serialize, Deserialize)]
struct SidecarJsonMeta {
    token_pos: usize,
    mrope_position_delta: i32,
    deltanet_meta: Vec<DeltaNetMetaEntry>,
    ple_layer_idx: Option<usize>,
    ple_batch_size: usize,
    ple_token_history: Option<Vec<i64>>,
    ple_has_conv: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct DeltaNetMetaEntry {
    has_state: bool,
    has_scale: bool,
    has_conv: bool,
    storage_dtype: DeltaNetSidecarDtype,
    orig_dtype: String,
    rht_applied: bool,
    step: i32,
}

fn dtype_to_str(d: Dtype) -> &'static str {
    match d {
        Dtype::Float16 => "f16",
        Dtype::BFloat16 => "bf16",
        Dtype::Float32 => "f32",
        Dtype::Float64 => "f64",
        Dtype::Int8 => "i8",
        Dtype::Int16 => "i16",
        Dtype::Int32 => "i32",
        Dtype::Int64 => "i64",
        Dtype::UInt8 => "u8",
        Dtype::UInt16 => "u16",
        Dtype::UInt32 => "u32",
        Dtype::UInt64 => "u64",
        Dtype::Bool => "bool",
        Dtype::Complex64 => "c64",
    }
}

fn str_to_dtype(s: &str) -> Result<Dtype, MlxError> {
    match s {
        "f16" => Ok(Dtype::Float16),
        "bf16" => Ok(Dtype::BFloat16),
        "f32" => Ok(Dtype::Float32),
        "f64" => Ok(Dtype::Float64),
        "i8" => Ok(Dtype::Int8),
        "i16" => Ok(Dtype::Int16),
        "i32" => Ok(Dtype::Int32),
        "i64" => Ok(Dtype::Int64),
        "u8" => Ok(Dtype::UInt8),
        "u16" => Ok(Dtype::UInt16),
        "u32" => Ok(Dtype::UInt32),
        "u64" => Ok(Dtype::UInt64),
        "bool" => Ok(Dtype::Bool),
        other => Err(MlxError::Safetensors(format!("unknown dtype tag: {other}"))),
    }
}

impl HybridRecurrentSidecar {
    pub fn capture(
        cache: &Qwen4Cache,
        mode: DeltaNetSidecarDtype,
    ) -> Result<Self, MlxError> {
        let mut deltanet = Vec::new();
        let mut ple_cache = None;
        for (layer_idx, lc) in cache.layers.iter().enumerate() {
            if let LayerCache::Linear(dn) = lc {
                deltanet.push(CompressedDeltaNetSnap::compress(
                    dn.deltanet.state.as_ref(),
                    dn.deltanet.conv_state.as_ref(),
                    dn.deltanet.step,
                    mode,
                )?);
                if let Some(p) = &dn.ple {
                    ple_cache = Some(PleLayerSnap::from_cache(layer_idx, p)?);
                }
            }
        }
        let mut to_eval: Vec<&MlxArray> = Vec::new();
        for d in &deltanet {
            d.collect_eval_arrays(&mut to_eval);
        }
        if let Some(p) = &ple_cache
            && let Some(c) = &p.conv_state
        {
            to_eval.push(c);
        }
        if !to_eval.is_empty() {
            eval(&to_eval)?;
        }
        let mut estimated_bytes = 0u64;
        for d in &deltanet {
            estimated_bytes = estimated_bytes.saturating_add(d.estimated_nbytes());
        }
        if let Some(p) = &ple_cache {
            estimated_bytes = estimated_bytes.saturating_add(p.estimated_nbytes());
        }
        Ok(Self {
            token_pos: cache.token_pos(),
            mrope_position_delta: cache.mrope_position_delta,
            deltanet,
            ple_cache,
            estimated_bytes,
        })
    }

    pub fn restore_into(&self, cache: &mut Qwen4Cache) -> Result<(), MlxError> {
        let mut linear_i = 0usize;
        for (layer_idx, lc) in cache.layers.iter_mut().enumerate() {
            if let LayerCache::Linear(dn) = lc {
                let src = self.deltanet.get(linear_i).ok_or_else(|| {
                    MlxError::InvalidArg("HybridRecurrentSidecar deltanet count mismatch".into())
                })?;
                let (state, conv) = src.decompress()?;
                dn.deltanet.reset();
                dn.deltanet.state = state;
                dn.deltanet.conv_state = conv;
                dn.deltanet.step = src.step;
                dn.ple = None;
                if let Some(p_snap) = &self.ple_cache
                    && p_snap.layer_idx == layer_idx
                {
                    let ple_dst = dn.ple.get_or_insert_with(PleCache::new);
                    p_snap.restore_into(ple_dst)?;
                }
                linear_i += 1;
            }
        }
        cache.mrope_position_delta = self.mrope_position_delta;
        Ok(())
    }

    fn to_safetensors_bytes(&self, compat_sig: &str) -> Result<Vec<u8>, MlxError> {
        let mut tensors = BTreeMap::new();
        let mut dn_meta = Vec::with_capacity(self.deltanet.len());
        for (i, d) in self.deltanet.iter().enumerate() {
            if let Some(s) = &d.recurrent_state {
                tensors.insert(format!("dn.{i}.state"), array_to_serialized_tensor(s)?);
            }
            if let Some(sc) = &d.recurrent_scale {
                tensors.insert(format!("dn.{i}.scale"), array_to_serialized_tensor(sc)?);
            }
            if let Some(c) = &d.conv_state {
                tensors.insert(format!("dn.{i}.conv"), array_to_serialized_tensor(c)?);
            }
            dn_meta.push(DeltaNetMetaEntry {
                has_state: d.recurrent_state.is_some(),
                has_scale: d.recurrent_scale.is_some(),
                has_conv: d.conv_state.is_some(),
                storage_dtype: d.storage_dtype,
                orig_dtype: dtype_to_str(d.orig_dtype).to_string(),
                rht_applied: d.rht_applied,
                step: d.step,
            });
        }
        let (ple_layer_idx, ple_batch_size, ple_token_history, ple_has_conv) =
            if let Some(p) = &self.ple_cache {
                if let Some(c) = &p.conv_state {
                    tensors.insert("ple.conv".to_string(), array_to_serialized_tensor(c)?);
                }
                (
                    Some(p.layer_idx),
                    p.batch_size,
                    p.token_history.clone(),
                    p.conv_state.is_some(),
                )
            } else {
                (None, 0, None, false)
            };

        let meta = SidecarJsonMeta {
            token_pos: self.token_pos,
            mrope_position_delta: self.mrope_position_delta,
            deltanet_meta: dn_meta,
            ple_layer_idx,
            ple_batch_size,
            ple_token_history,
            ple_has_conv,
        };
        let json_meta = serde_json::to_string(&meta)
            .map_err(|e| MlxError::Safetensors(format!("sidecar json encode failed: {e}")))?;
        serialize_safetensors_checked(&tensors, compat_sig, &json_meta)
    }

    fn from_safetensors_bytes(bytes: &[u8], expected_compat_sig: &str) -> Result<Self, MlxError> {
        let (mut tensors, json_meta) =
            deserialize_safetensors_checked(bytes, expected_compat_sig)?;
        let meta: SidecarJsonMeta = serde_json::from_str(&json_meta)
            .map_err(|e| MlxError::Safetensors(format!("sidecar json decode failed: {e}")))?;

        let mut deltanet = Vec::with_capacity(meta.deltanet_meta.len());
        let mut estimated_bytes = 0u64;
        for (i, entry) in meta.deltanet_meta.into_iter().enumerate() {
            let recurrent_state = if entry.has_state {
                let s = tensors.remove(&format!("dn.{i}.state")).ok_or_else(|| {
                    MlxError::Safetensors(format!("missing dn.{i}.state tensor"))
                })?;
                if !array_all_finite(&s)? {
                    return Err(MlxError::Safetensors(format!("non-finite dn.{i}.state")));
                }
                Some(s)
            } else {
                None
            };
            let recurrent_scale = if entry.has_scale {
                let sc = tensors.remove(&format!("dn.{i}.scale")).ok_or_else(|| {
                    MlxError::Safetensors(format!("missing dn.{i}.scale tensor"))
                })?;
                if !array_all_finite(&sc)? {
                    return Err(MlxError::Safetensors(format!("non-finite dn.{i}.scale")));
                }
                Some(sc)
            } else {
                None
            };
            let conv_state = if entry.has_conv {
                let c = tensors.remove(&format!("dn.{i}.conv")).ok_or_else(|| {
                    MlxError::Safetensors(format!("missing dn.{i}.conv tensor"))
                })?;
                if !array_all_finite(&c)? {
                    return Err(MlxError::Safetensors(format!("non-finite dn.{i}.conv")));
                }
                Some(c)
            } else {
                None
            };
            let snap = CompressedDeltaNetSnap {
                recurrent_state,
                recurrent_scale,
                storage_dtype: entry.storage_dtype,
                orig_dtype: str_to_dtype(&entry.orig_dtype)?,
                rht_applied: entry.rht_applied,
                conv_state,
                step: entry.step,
            };
            estimated_bytes = estimated_bytes.saturating_add(snap.estimated_nbytes());
            deltanet.push(snap);
        }

        let ple_cache = if let Some(layer_idx) = meta.ple_layer_idx {
            let conv_state = if meta.ple_has_conv {
                let c = tensors
                    .remove("ple.conv")
                    .ok_or_else(|| MlxError::Safetensors("missing ple.conv tensor".into()))?;
                if !array_all_finite(&c)? {
                    return Err(MlxError::Safetensors("non-finite ple.conv".into()));
                }
                Some(c)
            } else {
                None
            };
            let p = PleLayerSnap {
                layer_idx,
                token_history: meta.ple_token_history,
                batch_size: meta.ple_batch_size,
                conv_state,
            };
            estimated_bytes = estimated_bytes.saturating_add(p.estimated_nbytes());
            Some(p)
        } else {
            None
        };

        Ok(Self {
            token_pos: meta.token_pos,
            mrope_position_delta: meta.mrope_position_delta,
            deltanet,
            ple_cache,
            estimated_bytes,
        })
    }
}

// ============================================================================
// 4. Block-Paged KV Blocks + SSD Tiered Store (P0-10 / P0-11)
// ============================================================================

/// Incremental KV slice for a single Full-Attention layer covering `<= PREFIX_BLOCK_SIZE` tokens.
#[derive(Debug, Clone)]
pub enum KvBlockSlice {
    Full {
        keys: MlxArray,
        values: MlxArray,
    },
    Quantized {
        k_weight: MlxArray,
        k_scales: MlxArray,
        k_biases: Option<MlxArray>,
        v_weight: MlxArray,
        v_scales: MlxArray,
        v_biases: Option<MlxArray>,
        group_size: i32,
        k_bits: i32,
        v_bits: i32,
        use_rht: bool,
        rht_seed: u64,
    },
    Nvfp4 {
        k_codes: MlxArray,
        k_scales: MlxArray,
        v_codes: MlxArray,
        v_scales: MlxArray,
        format: KvQuantFormat,
    },
}

impl KvBlockSlice {
    fn from_storage_range(
        storage: &QsaKvStorage,
        start: usize,
        end: usize,
    ) -> Result<Self, MlxError> {
        let s = start as i32;
        let e = end as i32;
        match storage {
            QsaKvStorage::Full(kv) => {
                let Some((k, v)) = kv.fetch()? else {
                    return Err(MlxError::InvalidArg("cannot slice empty Full KvCache".into()));
                };
                Ok(Self::Full {
                    keys: k.slice_axis(2, s, e)?.deep_copy()?,
                    values: v.slice_axis(2, s, e)?.deep_copy()?,
                })
            }
            QsaKvStorage::Quantized(q) => {
                let mut arrs: Vec<&MlxArray> = Vec::with_capacity(6);
                q.collect_eval_arrays(&mut arrs);
                let (kw, ks, kb, vw, vs, vb) = if arrs.len() == 6 {
                    (
                        arrs[0].slice_axis(2, s, e)?.deep_copy()?,
                        arrs[1].slice_axis(2, s, e)?.deep_copy()?,
                        Some(arrs[2].slice_axis(2, s, e)?.deep_copy()?),
                        arrs[3].slice_axis(2, s, e)?.deep_copy()?,
                        arrs[4].slice_axis(2, s, e)?.deep_copy()?,
                        Some(arrs[5].slice_axis(2, s, e)?.deep_copy()?),
                    )
                } else if arrs.len() == 4 {
                    (
                        arrs[0].slice_axis(2, s, e)?.deep_copy()?,
                        arrs[1].slice_axis(2, s, e)?.deep_copy()?,
                        None,
                        arrs[2].slice_axis(2, s, e)?.deep_copy()?,
                        arrs[3].slice_axis(2, s, e)?.deep_copy()?,
                        None,
                    )
                } else {
                    return Err(MlxError::InvalidArg(format!(
                        "unexpected QuantizedKvCache array count: {}",
                        arrs.len()
                    )));
                };
                Ok(Self::Quantized {
                    k_weight: kw,
                    k_scales: ks,
                    k_biases: kb,
                    v_weight: vw,
                    v_scales: vs,
                    v_biases: vb,
                    group_size: q.group_size,
                    k_bits: q.k_bits,
                    v_bits: q.v_bits,
                    use_rht: q.use_rht,
                    rht_seed: q.rht_seed,
                })
            }
            QsaKvStorage::Nvfp4(nv) => {
                let kb = nv.keys.as_ref().ok_or_else(|| {
                    MlxError::InvalidArg("cannot slice empty Nvfp4KvCache keys".into())
                })?;
                let vb = nv.values.as_ref().ok_or_else(|| {
                    MlxError::InvalidArg("cannot slice empty Nvfp4KvCache values".into())
                })?;
                Ok(Self::Nvfp4 {
                    k_codes: kb.codes.slice_axis(2, s, e)?.deep_copy()?,
                    k_scales: kb.scales.slice_axis(2, s, e)?.deep_copy()?,
                    v_codes: vb.codes.slice_axis(2, s, e)?.deep_copy()?,
                    v_scales: vb.scales.slice_axis(2, s, e)?.deep_copy()?,
                    format: nv.format,
                })
            }
        }
    }

    fn deep_copy(&self) -> Result<Self, MlxError> {
        match self {
            Self::Full { keys, values } => Ok(Self::Full {
                keys: keys.deep_copy()?,
                values: values.deep_copy()?,
            }),
            Self::Quantized {
                k_weight,
                k_scales,
                k_biases,
                v_weight,
                v_scales,
                v_biases,
                group_size,
                k_bits,
                v_bits,
                use_rht,
                rht_seed,
            } => Ok(Self::Quantized {
                k_weight: k_weight.deep_copy()?,
                k_scales: k_scales.deep_copy()?,
                k_biases: match k_biases {
                    Some(b) => Some(b.deep_copy()?),
                    None => None,
                },
                v_weight: v_weight.deep_copy()?,
                v_scales: v_scales.deep_copy()?,
                v_biases: match v_biases {
                    Some(b) => Some(b.deep_copy()?),
                    None => None,
                },
                group_size: *group_size,
                k_bits: *k_bits,
                v_bits: *v_bits,
                use_rht: *use_rht,
                rht_seed: *rht_seed,
            }),
            Self::Nvfp4 {
                k_codes,
                k_scales,
                v_codes,
                v_scales,
                format,
            } => Ok(Self::Nvfp4 {
                k_codes: k_codes.deep_copy()?,
                k_scales: k_scales.deep_copy()?,
                v_codes: v_codes.deep_copy()?,
                v_scales: v_scales.deep_copy()?,
                format: *format,
            }),
        }
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        match self {
            Self::Full { keys, values } => {
                out.push(keys);
                out.push(values);
            }
            Self::Quantized {
                k_weight,
                k_scales,
                k_biases,
                v_weight,
                v_scales,
                v_biases,
                ..
            } => {
                out.push(k_weight);
                out.push(k_scales);
                if let Some(b) = k_biases {
                    out.push(b);
                }
                out.push(v_weight);
                out.push(v_scales);
                if let Some(b) = v_biases {
                    out.push(b);
                }
            }
            Self::Nvfp4 {
                k_codes,
                k_scales,
                v_codes,
                v_scales,
                ..
            } => {
                out.push(k_codes);
                out.push(k_scales);
                out.push(v_codes);
                out.push(v_scales);
            }
        }
    }

    fn estimated_nbytes(&self) -> u64 {
        match self {
            Self::Full { keys, values } => (keys.nbytes() + values.nbytes()) as u64,
            Self::Quantized {
                k_weight,
                k_scales,
                k_biases,
                v_weight,
                v_scales,
                v_biases,
                ..
            } => {
                let kb = k_biases.as_ref().map(|x| x.nbytes()).unwrap_or(0);
                let vb = v_biases.as_ref().map(|x| x.nbytes()).unwrap_or(0);
                (k_weight.nbytes() + k_scales.nbytes() + kb + v_weight.nbytes() + v_scales.nbytes() + vb)
                    as u64
            }
            Self::Nvfp4 {
                k_codes,
                k_scales,
                v_codes,
                v_scales,
                ..
            } => (k_codes.nbytes() + k_scales.nbytes() + v_codes.nbytes() + v_scales.nbytes()) as u64,
        }
    }
}

/// Incremental QSA Lightning Indexer slice for one block (`<= 4` compressed blocks + optional tail).
#[derive(Debug, Clone)]
pub struct IndexerBlockSlice {
    pub block_keys: Option<MlxArray>,
    pub block_count: i32,
    pub tail: Option<MlxArray>,
    pub tail_mrope: Option<(MlxArray, MlxArray)>,
    pub token_count: i32,
}

impl IndexerBlockSlice {
    fn from_cache_range(
        cache: &QsaIndexerCache,
        start: usize,
        end: usize,
        is_tail_block: bool,
    ) -> Result<Self, MlxError> {
        let len = end.saturating_sub(start);
        let blk_start = (start / INDEXER_COMPRESS_RATIO) as i32;
        let blk_count = (len / INDEXER_COMPRESS_RATIO) as i32;
        let block_keys = if blk_count > 0 {
            let buf = cache.block_keys_buf.as_ref().ok_or_else(|| {
                MlxError::InvalidArg("QsaIndexerCache missing block_keys_buf for slice".into())
            })?;
            Some(buf.slice_axis(1, blk_start, blk_start + blk_count)?.deep_copy()?)
        } else {
            None
        };
        let (tail, tail_mrope) = if is_tail_block && !len.is_multiple_of(INDEXER_COMPRESS_RATIO) {
            let t = match &cache.tail {
                Some(x) => Some(x.deep_copy()?),
                None => None,
            };
            let tm = match &cache.tail_mrope {
                Some((c, s)) => Some((c.deep_copy()?, s.deep_copy()?)),
                None => None,
            };
            (t, tm)
        } else {
            (None, None)
        };
        Ok(Self {
            block_keys,
            block_count: blk_count,
            tail,
            tail_mrope,
            token_count: len as i32,
        })
    }

    fn deep_copy(&self) -> Result<Self, MlxError> {
        Ok(Self {
            block_keys: match &self.block_keys {
                Some(b) => Some(b.deep_copy()?),
                None => None,
            },
            block_count: self.block_count,
            tail: match &self.tail {
                Some(t) => Some(t.deep_copy()?),
                None => None,
            },
            tail_mrope: match &self.tail_mrope {
                Some((c, s)) => Some((c.deep_copy()?, s.deep_copy()?)),
                None => None,
            },
            token_count: self.token_count,
        })
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(b) = &self.block_keys {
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

    fn estimated_nbytes(&self) -> u64 {
        let a = self.block_keys.as_ref().map(|x| x.nbytes() as u64).unwrap_or(0);
        let b = self.tail.as_ref().map(|x| x.nbytes() as u64).unwrap_or(0);
        let c = self
            .tail_mrope
            .as_ref()
            .map(|(cos, sin)| (cos.nbytes() + sin.nbytes()) as u64)
            .unwrap_or(0);
        a + b + c
    }
}

/// One paged block (`<= PREFIX_BLOCK_SIZE` tokens) stored inside [`BlockPagedPrefixCache`].
#[derive(Debug, Clone)]
pub struct CacheBlock {
    pub block_id: u64,
    pub hash: [u8; 32],
    pub parent_hash: Option<[u8; 32]>,
    pub token_count: usize,
    pub kv_layers: Vec<KvBlockSlice>,
    pub indexer_layers: Vec<IndexerBlockSlice>,
    pub ref_count: usize,
    pub estimated_bytes: u64,
}

#[derive(Debug, Serialize, Deserialize)]
struct KvBlockJsonMeta {
    hash_hex: String,
    parent_hash_hex: Option<String>,
    token_count: usize,
    kv_meta: Vec<KvLayerMetaEntry>,
    idx_meta: Vec<IndexerLayerMetaEntry>,
}

#[derive(Debug, Serialize, Deserialize)]
enum KvLayerMetaEntry {
    Full,
    Quantized {
        has_k_bias: bool,
        has_v_bias: bool,
        group_size: i32,
        k_bits: i32,
        v_bits: i32,
        use_rht: bool,
        rht_seed: u64,
    },
    Nvfp4 {
        format: KvQuantFormat,
        layout_version: u32,
    },
}

#[derive(Debug, Serialize, Deserialize)]
struct IndexerLayerMetaEntry {
    has_block_keys: bool,
    block_count: i32,
    has_tail: bool,
    has_tail_mrope: bool,
    token_count: i32,
}

impl CacheBlock {
    pub fn is_shared(&self) -> bool {
        self.ref_count > 1
    }

    pub fn deep_copy(&self, new_block_id: u64) -> Result<Self, MlxError> {
        let mut kv_layers = Vec::with_capacity(self.kv_layers.len());
        for kv in &self.kv_layers {
            kv_layers.push(kv.deep_copy()?);
        }
        let mut indexer_layers = Vec::with_capacity(self.indexer_layers.len());
        for idx in &self.indexer_layers {
            indexer_layers.push(idx.deep_copy()?);
        }
        let copy = Self {
            block_id: new_block_id,
            hash: self.hash,
            parent_hash: self.parent_hash,
            token_count: self.token_count,
            kv_layers,
            indexer_layers,
            ref_count: 0,
            estimated_bytes: self.estimated_bytes,
        };
        let mut to_eval: Vec<&MlxArray> = Vec::new();
        for kv in &copy.kv_layers {
            kv.collect_eval_arrays(&mut to_eval);
        }
        for idx in &copy.indexer_layers {
            idx.collect_eval_arrays(&mut to_eval);
        }
        if !to_eval.is_empty() {
            eval(&to_eval)?;
        }
        Ok(copy)
    }

    fn to_safetensors_bytes(&self, compat_sig: &str) -> Result<Vec<u8>, MlxError> {
        let mut tensors = BTreeMap::new();
        let mut kv_meta = Vec::with_capacity(self.kv_layers.len());
        for (i, kv) in self.kv_layers.iter().enumerate() {
            match kv {
                KvBlockSlice::Full { keys, values } => {
                    tensors.insert(format!("kv.{i}.k"), array_to_serialized_tensor(keys)?);
                    tensors.insert(format!("kv.{i}.v"), array_to_serialized_tensor(values)?);
                    kv_meta.push(KvLayerMetaEntry::Full);
                }
                KvBlockSlice::Quantized {
                    k_weight,
                    k_scales,
                    k_biases,
                    v_weight,
                    v_scales,
                    v_biases,
                    group_size,
                    k_bits,
                    v_bits,
                    use_rht,
                    rht_seed,
                } => {
                    tensors.insert(format!("kv.{i}.kw"), array_to_serialized_tensor(k_weight)?);
                    tensors.insert(format!("kv.{i}.ks"), array_to_serialized_tensor(k_scales)?);
                    if let Some(b) = k_biases {
                        tensors.insert(format!("kv.{i}.kb"), array_to_serialized_tensor(b)?);
                    }
                    tensors.insert(format!("kv.{i}.vw"), array_to_serialized_tensor(v_weight)?);
                    tensors.insert(format!("kv.{i}.vs"), array_to_serialized_tensor(v_scales)?);
                    if let Some(b) = v_biases {
                        tensors.insert(format!("kv.{i}.vb"), array_to_serialized_tensor(b)?);
                    }
                    kv_meta.push(KvLayerMetaEntry::Quantized {
                        has_k_bias: k_biases.is_some(),
                        has_v_bias: v_biases.is_some(),
                        group_size: *group_size,
                        k_bits: *k_bits,
                        v_bits: *v_bits,
                        use_rht: *use_rht,
                        rht_seed: *rht_seed,
                    });
                }
                KvBlockSlice::Nvfp4 {
                    k_codes,
                    k_scales,
                    v_codes,
                    v_scales,
                    format,
                } => {
                    tensors.insert(format!("kv.{i}.kc"), array_to_serialized_tensor(k_codes)?);
                    tensors.insert(format!("kv.{i}.ks"), array_to_serialized_tensor(k_scales)?);
                    tensors.insert(format!("kv.{i}.vc"), array_to_serialized_tensor(v_codes)?);
                    tensors.insert(format!("kv.{i}.vs"), array_to_serialized_tensor(v_scales)?);
                    kv_meta.push(KvLayerMetaEntry::Nvfp4 {
                        format: *format,
                        layout_version: format.layout_version(),
                    });
                }
            }
        }

        let mut idx_meta = Vec::with_capacity(self.indexer_layers.len());
        for (i, idx) in self.indexer_layers.iter().enumerate() {
            if let Some(bk) = &idx.block_keys {
                tensors.insert(format!("idx.{i}.bk"), array_to_serialized_tensor(bk)?);
            }
            if let Some(t) = &idx.tail {
                tensors.insert(format!("idx.{i}.tail"), array_to_serialized_tensor(t)?);
            }
            if let Some((c, s)) = &idx.tail_mrope {
                tensors.insert(format!("idx.{i}.tm_cos"), array_to_serialized_tensor(c)?);
                tensors.insert(format!("idx.{i}.tm_sin"), array_to_serialized_tensor(s)?);
            }
            idx_meta.push(IndexerLayerMetaEntry {
                has_block_keys: idx.block_keys.is_some(),
                block_count: idx.block_count,
                has_tail: idx.tail.is_some(),
                has_tail_mrope: idx.tail_mrope.is_some(),
                token_count: idx.token_count,
            });
        }

        let meta = KvBlockJsonMeta {
            hash_hex: hex::encode(self.hash),
            parent_hash_hex: self.parent_hash.map(hex::encode),
            token_count: self.token_count,
            kv_meta,
            idx_meta,
        };
        let json_meta = serde_json::to_string(&meta)
            .map_err(|e| MlxError::Safetensors(format!("kv block json encode failed: {e}")))?;
        serialize_safetensors_checked(&tensors, compat_sig, &json_meta)
    }

    fn from_safetensors_bytes(
        bytes: &[u8],
        expected_compat_sig: &str,
        expected_hash: [u8; 32],
        block_id: u64,
    ) -> Result<Self, MlxError> {
        let (mut tensors, json_meta) =
            deserialize_safetensors_checked(bytes, expected_compat_sig)?;
        let meta: KvBlockJsonMeta = serde_json::from_str(&json_meta)
            .map_err(|e| MlxError::Safetensors(format!("kv block json decode failed: {e}")))?;
        if meta.hash_hex != hex::encode(expected_hash) {
            return Err(MlxError::Safetensors("block hash metadata mismatch".into()));
        }
        let parent_hash = match meta.parent_hash_hex {
            Some(ref h) => {
                let raw = hex::decode(h)
                    .map_err(|e| MlxError::Safetensors(format!("bad parent_hash hex: {e}")))?;
                if raw.len() != 32 {
                    return Err(MlxError::Safetensors("parent_hash length != 32".into()));
                }
                let mut arr = [0u8; 32];
                arr.copy_from_slice(&raw);
                Some(arr)
            }
            None => None,
        };

        let mut kv_layers = Vec::with_capacity(meta.kv_meta.len());
        let mut estimated_bytes = 0u64;
        for (i, entry) in meta.kv_meta.into_iter().enumerate() {
            let slice = match entry {
                KvLayerMetaEntry::Full => {
                    let keys = tensors.remove(&format!("kv.{i}.k")).ok_or_else(|| {
                        MlxError::Safetensors(format!("missing kv.{i}.k tensor"))
                    })?;
                    let values = tensors.remove(&format!("kv.{i}.v")).ok_or_else(|| {
                        MlxError::Safetensors(format!("missing kv.{i}.v tensor"))
                    })?;
                    KvBlockSlice::Full { keys, values }
                }
                KvLayerMetaEntry::Quantized {
                    has_k_bias,
                    has_v_bias,
                    group_size,
                    k_bits,
                    v_bits,
                    use_rht,
                    rht_seed,
                } => {
                    let k_weight = tensors.remove(&format!("kv.{i}.kw")).ok_or_else(|| {
                        MlxError::Safetensors(format!("missing kv.{i}.kw"))
                    })?;
                    let k_scales = tensors.remove(&format!("kv.{i}.ks")).ok_or_else(|| {
                        MlxError::Safetensors(format!("missing kv.{i}.ks"))
                    })?;
                    let k_biases = if has_k_bias {
                        Some(tensors.remove(&format!("kv.{i}.kb")).ok_or_else(|| {
                            MlxError::Safetensors(format!("missing kv.{i}.kb"))
                        })?)
                    } else {
                        None
                    };
                    let v_weight = tensors.remove(&format!("kv.{i}.vw")).ok_or_else(|| {
                        MlxError::Safetensors(format!("missing kv.{i}.vw"))
                    })?;
                    let v_scales = tensors.remove(&format!("kv.{i}.vs")).ok_or_else(|| {
                        MlxError::Safetensors(format!("missing kv.{i}.vs"))
                    })?;
                    let v_biases = if has_v_bias {
                        Some(tensors.remove(&format!("kv.{i}.vb")).ok_or_else(|| {
                            MlxError::Safetensors(format!("missing kv.{i}.vb"))
                        })?)
                    } else {
                        None
                    };
                    KvBlockSlice::Quantized {
                        k_weight,
                        k_scales,
                        k_biases,
                        v_weight,
                        v_scales,
                        v_biases,
                        group_size,
                        k_bits,
                        v_bits,
                        use_rht,
                        rht_seed,
                    }
                }
                KvLayerMetaEntry::Nvfp4 {
                    format,
                    layout_version,
                } => {
                    if !format.is_nvfp4() || layout_version != format.layout_version() {
                        return Err(MlxError::Safetensors(format!(
                            "incompatible NVFP4 KV block format {format:?} / layout_version={layout_version}"
                        )));
                    }
                    let k_codes = tensors.remove(&format!("kv.{i}.kc")).ok_or_else(|| {
                        MlxError::Safetensors(format!("missing kv.{i}.kc"))
                    })?;
                    let k_scales = tensors.remove(&format!("kv.{i}.ks")).ok_or_else(|| {
                        MlxError::Safetensors(format!("missing kv.{i}.ks"))
                    })?;
                    let v_codes = tensors.remove(&format!("kv.{i}.vc")).ok_or_else(|| {
                        MlxError::Safetensors(format!("missing kv.{i}.vc"))
                    })?;
                    let v_scales = tensors.remove(&format!("kv.{i}.vs")).ok_or_else(|| {
                        MlxError::Safetensors(format!("missing kv.{i}.vs"))
                    })?;
                    KvBlockSlice::Nvfp4 {
                        k_codes,
                        k_scales,
                        v_codes,
                        v_scales,
                        format,
                    }
                }
            };
            estimated_bytes = estimated_bytes.saturating_add(slice.estimated_nbytes());
            kv_layers.push(slice);
        }

        let mut indexer_layers = Vec::with_capacity(meta.idx_meta.len());
        for (i, entry) in meta.idx_meta.into_iter().enumerate() {
            let block_keys = if entry.has_block_keys {
                Some(tensors.remove(&format!("idx.{i}.bk")).ok_or_else(|| {
                    MlxError::Safetensors(format!("missing idx.{i}.bk"))
                })?)
            } else {
                None
            };
            let tail = if entry.has_tail {
                Some(tensors.remove(&format!("idx.{i}.tail")).ok_or_else(|| {
                    MlxError::Safetensors(format!("missing idx.{i}.tail"))
                })?)
            } else {
                None
            };
            let tail_mrope = if entry.has_tail_mrope {
                let c = tensors.remove(&format!("idx.{i}.tm_cos")).ok_or_else(|| {
                    MlxError::Safetensors(format!("missing idx.{i}.tm_cos"))
                })?;
                let s = tensors.remove(&format!("idx.{i}.tm_sin")).ok_or_else(|| {
                    MlxError::Safetensors(format!("missing idx.{i}.tm_sin"))
                })?;
                Some((c, s))
            } else {
                None
            };
            let idx = IndexerBlockSlice {
                block_keys,
                block_count: entry.block_count,
                tail,
                tail_mrope,
                token_count: entry.token_count,
            };
            estimated_bytes = estimated_bytes.saturating_add(idx.estimated_nbytes());
            indexer_layers.push(idx);
        }

        Ok(Self {
            block_id,
            hash: expected_hash,
            parent_hash,
            token_count: meta.token_count,
            kv_layers,
            indexer_layers,
            ref_count: 0,
            estimated_bytes,
        })
    }
}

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

/// Result returned by [`BlockPagedPrefixCache::match_and_restore`].
#[derive(Debug)]
pub struct PagedPrefixMatch {
    /// Total prefix tokens restored (strictly `< prompt_tokens.len()`).
    pub matched_tokens: usize,
    /// Ordered block hashes of the matched chain (pinned via `ref_count` if requested).
    pub block_hashes: Vec<[u8; 32]>,
    /// Whether the decoupled MTP sidecar was also restored from `mtp_sidecars`.
    pub mtp_restored: bool,
    /// Restored trailing 4-stream `last_hc_hidden` when MTP sidecar hit.
    pub restored_last_hc: Option<MlxArray>,
    /// Number of blocks promoted from the SSD tier during this lookup.
    pub ssd_blocks_loaded: usize,
}

/// Computes chained SHA-256 block hashes over `tokens` (for every complete block of
/// `PREFIX_BLOCK_SIZE = 16` plus an optional non-aligned trailing tail block), incorporating
/// `salt` (`model_name` + KV format, excluding `has_mtp`) and VLM `extra_key_ranges`
/// (`(start_tok, end_tok, image_sha256)`).
pub fn compute_paged_block_hashes(
    salt: &[u8; 16],
    tokens: &[u32],
    extra_key_ranges: &[(usize, usize, [u8; 32])],
) -> Vec<(usize, usize, [u8; 32])> {
    if tokens.is_empty() {
        return Vec::new();
    }
    let n_full = tokens.len() / PREFIX_BLOCK_SIZE;
    let has_tail = !tokens.len().is_multiple_of(PREFIX_BLOCK_SIZE);
    let mut out = Vec::with_capacity(n_full + usize::from(has_tail));
    let mut prev = [0u8; 32];

    let hash_span = |prev_h: &[u8; 32], start: usize, end: usize| -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(salt);
        hasher.update(prev_h);
        hasher.update(((end - start) as u32).to_le_bytes());
        for &tok in &tokens[start..end] {
            hasher.update(tok.to_le_bytes());
        }
        for &(r_start, r_end, ref img_hash) in extra_key_ranges {
            if r_start < end && r_end > start {
                let rel_s = (r_start.max(start) - start) as u32;
                let rel_e = (r_end.min(end) - start) as u32;
                hasher.update(b"vlm:");
                hasher.update(rel_s.to_le_bytes());
                hasher.update(rel_e.to_le_bytes());
                hasher.update(img_hash);
            }
        }
        hasher.finalize().into()
    };

    for b in 0..n_full {
        let start = b * PREFIX_BLOCK_SIZE;
        let end = start + PREFIX_BLOCK_SIZE;
        let digest = hash_span(&prev, start, end);
        out.push((start, end, digest));
        prev = digest;
    }
    if has_tail {
        let start = n_full * PREFIX_BLOCK_SIZE;
        let end = tokens.len();
        let digest = hash_span(&prev, start, end);
        out.push((start, end, digest));
    }
    out
}

/// Block-Paged Prefix Cache with Copy-on-Write (`ref_count`), tail indexing, split
/// compressed Hybrid recurrent sidecar (DeltaNet + PLE walk-back), independent MTP
/// sidecar LRU, and optional SSD Tiering (P0-10, P0-11, P1-9).
pub struct BlockPagedPrefixCache {
    ram_blocks: HashMap<[u8; 32], CacheBlock>,
    lru_order: LruCache<[u8; 32], ()>,
    /// Maps `parent_hash -> trailing non-16-aligned tail block hashes`.
    tail_index: HashMap<[u8; 32], Vec<[u8; 32]>>,
    /// Decoupled Hybrid recurrent sidecars keyed by block tip hash.
    sidecars: LruCache<[u8; 32], HybridRecurrentSidecar>,
    /// Independent MTP state LRU keyed by backbone tip hash (does not pollute backbone salt!).
    mtp_sidecars: LruCache<[u8; 32], MtpSnap>,
    /// Optional SSD tier for evicted blocks & sidecars.
    ssd_store: Option<PagedSsdCacheStore>,

    current_kv_bytes: u64,
    current_sidecar_bytes: u64,
    current_mtp_bytes: u64,
    max_ram_bytes: u64,
    sidecar_dtype: DeltaNetSidecarDtype,
    kv_format: KvQuantFormat,
    is_hybrid_model: bool,
    salt: [u8; 16],
    compat_sig: String,
    next_block_id: u64,

    lookups: u64,
    hits: u64,
    ssd_hits: u64,
    total_prompt_tokens: u64,
    cached_prefix_tokens: u64,
}

impl BlockPagedPrefixCache {
    /// Creates a new [`BlockPagedPrefixCache`].
    ///
    /// Notice that `has_mtp` is intentionally NOT part of the block hash salt: toggling
    /// MTP speculative decoding preserves 100% of backbone KV & recurrent prefix hits!
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_name: &str,
        config: &Qwen4TextConfig,
        max_ram_bytes: u64,
        kv_k_bits: Option<i32>,
        kv_v_bits: Option<i32>,
        kv_rht: bool,
        sidecar_dtype: DeltaNetSidecarDtype,
        ssd_dir: Option<PathBuf>,
        ssd_max_bytes: u64,
    ) -> Self {
        Self::new_with_ple_layers(
            model_name,
            config,
            max_ram_bytes,
            kv_k_bits,
            kv_v_bits,
            kv_rht,
            sidecar_dtype,
            ssd_dir,
            ssd_max_bytes,
            &[],
        )
    }

    /// Creates a new [`BlockPagedPrefixCache`] incorporating the sorted active PLE layer
    /// indices into `compat_sig` and the block hash salt so snapshots created with different
    /// PLE configurations (`ple_mode=off` vs loaded PLE layers) never collide or cross-pollute.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_ple_layers(
        model_name: &str,
        config: &Qwen4TextConfig,
        max_ram_bytes: u64,
        kv_k_bits: Option<i32>,
        kv_v_bits: Option<i32>,
        kv_rht: bool,
        sidecar_dtype: DeltaNetSidecarDtype,
        ssd_dir: Option<PathBuf>,
        ssd_max_bytes: u64,
        ple_layers: &[usize],
    ) -> Self {
        let kv_format = KvQuantFormat::from_legacy_bits(kv_k_bits.or(kv_v_bits));
        Self::new_with_kv_format(
            model_name,
            config,
            max_ram_bytes,
            kv_format,
            kv_k_bits,
            kv_v_bits,
            kv_rht,
            sidecar_dtype,
            ssd_dir,
            ssd_max_bytes,
            ple_layers,
        )
    }

    /// Creates a [`BlockPagedPrefixCache`] with explicit [`KvQuantFormat`] isolation
    /// (`compat_sig` incorporates `kv_mode`, GQA ratio, and layout version so `Affine4`,
    /// `Nvfp4Gqa8`, and `Nvfp4Gqa12` are strictly mutually exclusive across RAM & SSD).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_kv_format(
        model_name: &str,
        config: &Qwen4TextConfig,
        max_ram_bytes: u64,
        kv_format: KvQuantFormat,
        kv_k_bits: Option<i32>,
        kv_v_bits: Option<i32>,
        kv_rht: bool,
        sidecar_dtype: DeltaNetSidecarDtype,
        ssd_dir: Option<PathBuf>,
        ssd_max_bytes: u64,
        ple_layers: &[usize],
    ) -> Self {
        let mut sorted_ple: Vec<usize> = ple_layers.to_vec();
        sorted_ple.sort_unstable();
        sorted_ple.dedup();
        let ple_tag = sorted_ple
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let gqa_ratio = (config.num_attention_heads / config.num_key_value_heads.max(1)).max(1);
        let compat_sig = format!(
            "rumlx-paged-v4:{model_name}:L{}:HQ{}:HKV{}:GQA{}:D{}:kv={}:lv{}:k{}:v{}:rht{}:ple[{ple_tag}]",
            config.num_hidden_layers,
            config.num_attention_heads,
            config.num_key_value_heads,
            gqa_ratio,
            config.head_dim,
            kv_format.as_str(),
            kv_format.layout_version(),
            kv_k_bits.unwrap_or(0),
            kv_v_bits.unwrap_or(0),
            u8::from(kv_rht),
        );
        let mut h = Sha256::new();
        h.update(compat_sig.as_bytes());
        let digest = h.finalize();
        let mut salt = [0u8; 16];
        salt.copy_from_slice(&digest[..16]);

        let is_hybrid_model = config
            .effective_layer_types()
            .contains(&crate::config::LayerType::LinearAttention);
        let ssd_store = if let Some(dir) = ssd_dir
            && ssd_max_bytes > 0
        {
            match PagedSsdCacheStore::open(&dir, &compat_sig, ssd_max_bytes) {
                Ok(store) => Some(store),
                Err(e) => {
                    tracing::warn!(
                        target: "rumlx_llm::cache",
                        "failed to open SSD prefix cache at {}: {e}; running RAM-only",
                        dir.display()
                    );
                    None
                }
            }
        } else {
            None
        };

        Self {
            ram_blocks: HashMap::new(),
            lru_order: LruCache::new(NonZeroUsize::new(65_536).unwrap()),
            tail_index: HashMap::new(),
            sidecars: LruCache::new(NonZeroUsize::new(1024).unwrap()),
            mtp_sidecars: LruCache::new(NonZeroUsize::new(256).unwrap()),
            ssd_store,
            current_kv_bytes: 0,
            current_sidecar_bytes: 0,
            current_mtp_bytes: 0,
            max_ram_bytes,
            sidecar_dtype,
            kv_format,
            is_hybrid_model,
            salt,
            compat_sig,
            next_block_id: 1,
            lookups: 0,
            hits: 0,
            ssd_hits: 0,
            total_prompt_tokens: 0,
            cached_prefix_tokens: 0,
        }
    }

    pub fn compat_sig(&self) -> &str {
        &self.compat_sig
    }

    pub fn ssd_store(&self) -> Option<&PagedSsdCacheStore> {
        self.ssd_store.as_ref()
    }

    pub fn flush_ssd(&self) {
        if let Some(ssd) = &self.ssd_store {
            ssd.flush();
        }
    }

    pub fn current_ram_bytes(&self) -> u64 {
        self.current_kv_bytes
            .saturating_add(self.current_sidecar_bytes)
            .saturating_add(self.current_mtp_bytes)
    }

    pub fn block_hashes(
        &self,
        tokens: &[u32],
        extra_key_ranges: &[(usize, usize, [u8; 32])],
    ) -> Vec<(usize, usize, [u8; 32])> {
        compute_paged_block_hashes(&self.salt, tokens, extra_key_ranges)
    }

    /// Pins `hashes` in RAM by incrementing `ref_count` (prevents LRU eviction while active).
    pub fn pin_blocks(&mut self, hashes: &[[u8; 32]]) {
        for h in hashes {
            if let Some(blk) = self.ram_blocks.get_mut(h) {
                blk.ref_count = blk.ref_count.saturating_add(1);
                self.lru_order.promote(h);
            }
        }
    }

    /// Releases one reference on each block in `hashes`.
    pub fn unpin_blocks(&mut self, hashes: &[[u8; 32]]) {
        for h in hashes {
            if let Some(blk) = self.ram_blocks.get_mut(h) {
                blk.ref_count = blk.ref_count.saturating_sub(1);
            }
        }
    }

    /// Zero-copy forks an existing block table by incrementing `ref_count` on every shared block.
    pub fn fork_block_table(&mut self, hashes: &[[u8; 32]]) -> Vec<[u8; 32]> {
        self.pin_blocks(hashes);
        hashes.to_vec()
    }

    /// Returns `true` if the block has more than 1 live pinned reference (`ref_count > 1`).
    pub fn is_block_shared(&self, hash: &[u8; 32]) -> bool {
        self.ram_blocks
            .get(hash)
            .map(|b| b.is_shared())
            .unwrap_or(false)
    }

    /// Returns the current `ref_count` of a block in RAM.
    pub fn block_ref_count(&self, hash: &[u8; 32]) -> usize {
        self.ram_blocks.get(hash).map(|b| b.ref_count).unwrap_or(0)
    }

    /// Copy-on-Write clone: returns an isolated materialized deep copy when `ref_count > 1`
    /// (shared across concurrent requests), or a cheap handle clone when exclusively owned.
    pub fn cow_clone_block(&mut self, hash: &[u8; 32]) -> Result<Option<CacheBlock>, MlxError> {
        let Some(blk) = self.ram_blocks.get(hash) else {
            return Ok(None);
        };
        if blk.is_shared() {
            let id = self.next_block_id;
            self.next_block_id += 1;
            Ok(Some(blk.deep_copy(id)?))
        } else {
            Ok(Some(blk.clone()))
        }
    }

    /// Returns all cached partial tail block hashes hanging off `parent_hash`.
    pub fn tail_children(&self, parent_hash: &[u8; 32]) -> &[[u8; 32]] {
        self.tail_index
            .get(parent_hash)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    fn has_block_anywhere(&self, hash: &[u8; 32]) -> bool {
        self.ram_blocks.contains_key(hash)
            || self
                .ssd_store
                .as_ref()
                .map(|s| s.contains_block(hash))
                .unwrap_or(false)
    }

    fn has_sidecar_anywhere(&self, hash: &[u8; 32]) -> bool {
        self.sidecars.contains(hash)
            || self
                .ssd_store
                .as_ref()
                .map(|s| s.contains_sidecar(hash))
                .unwrap_or(false)
    }

    fn evict_ram_to_budget(&mut self, incoming_bytes: u64) {
        if self.max_ram_bytes == 0 {
            return;
        }
        let mut evicted_any = false;
        while self.current_ram_bytes().saturating_add(incoming_bytes) > self.max_ram_bytes {
            // 1. Prefer evicting oldest MTP sidecar first (cheapest to rebuild — 1-layer).
            if self.current_mtp_bytes > 0
                && let Some((_, mtp_victim)) = self.mtp_sidecars.pop_lru()
            {
                let mut sz = 0u64;
                for kv in &mtp_victim.kv_layers {
                    let mut arrs = Vec::new();
                    kv.collect_eval_arrays(&mut arrs);
                    sz = sz.saturating_add(arrs.iter().map(|a| a.nbytes() as u64).sum::<u64>());
                }
                for idx in &mtp_victim.indexer_layers {
                    sz = sz.saturating_add(idx.estimated_nbytes());
                }
                if let Some(h) = &mtp_victim.last_hc_hidden {
                    sz = sz.saturating_add(h.nbytes() as u64);
                }
                self.current_mtp_bytes = self.current_mtp_bytes.saturating_sub(sz);
                evicted_any = true;
                continue;
            }

            // 2. Evict unpinned LRU KV block (demoting to SSD if enabled).
            let victim_hash = self
                .lru_order
                .iter()
                .rev()
                .find_map(|(h, _)| {
                    self.ram_blocks
                        .get(h)
                        .filter(|b| b.ref_count == 0)
                        .map(|_| *h)
                });
            if let Some(vh) = victim_hash {
                self.lru_order.pop(&vh);
                if let Some(blk) = self.ram_blocks.remove(&vh) {
                    self.current_kv_bytes =
                        self.current_kv_bytes.saturating_sub(blk.estimated_bytes);
                    if let Some(parent) = blk.parent_hash
                        && blk.token_count < PREFIX_BLOCK_SIZE
                        && let Some(children) = self.tail_index.get_mut(&parent)
                    {
                        children.retain(|c| c != &vh);
                        if children.is_empty() {
                            self.tail_index.remove(&parent);
                        }
                    }
                    if let Some(ssd) = &self.ssd_store {
                        let _ = ssd.save_block_async(&blk);
                    }
                    evicted_any = true;
                    continue;
                }
            }

            // 3. Evict oldest Hybrid recurrent sidecar (demoting to SSD if enabled).
            if let Some((sh, sc)) = self.sidecars.pop_lru() {
                self.current_sidecar_bytes =
                    self.current_sidecar_bytes.saturating_sub(sc.estimated_bytes);
                if let Some(ssd) = &self.ssd_store {
                    let _ = ssd.save_sidecar_async(sh, &sc);
                }
                evicted_any = true;
                continue;
            }

            // All remaining blocks are pinned (`ref_count > 0`); cannot evict more.
            break;
        }
        if evicted_any {
            let _ = safe_clear_cache();
        }
    }

    fn insert_block_ram(&mut self, block: CacheBlock) -> bool {
        if self.max_ram_bytes == 0 || block.estimated_bytes > self.max_ram_bytes {
            // Too big for RAM; try direct SSD write if SSD tier exists.
            if let Some(ssd) = &self.ssd_store {
                let _ = ssd.save_block_async(&block);
            }
            return false;
        }
        let h = block.hash;
        if let Some(existing) = self.ram_blocks.get(&h) {
            self.lru_order.promote(&h);
            return existing.token_count == block.token_count;
        }
        self.evict_ram_to_budget(block.estimated_bytes);
        if self.current_ram_bytes().saturating_add(block.estimated_bytes) > self.max_ram_bytes {
            if let Some(ssd) = &self.ssd_store {
                let _ = ssd.save_block_async(&block);
            }
            return false;
        }
        if block.token_count < PREFIX_BLOCK_SIZE
            && let Some(parent) = block.parent_hash
        {
            let entry = self.tail_index.entry(parent).or_default();
            if !entry.contains(&h) {
                entry.push(h);
            }
        }
        self.current_kv_bytes = self.current_kv_bytes.saturating_add(block.estimated_bytes);
        self.ram_blocks.insert(h, block);
        self.lru_order.put(h, ());
        true
    }

    fn insert_sidecar_ram(&mut self, hash: [u8; 32], sidecar: HybridRecurrentSidecar) -> bool {
        if self.max_ram_bytes == 0 || sidecar.estimated_bytes > self.max_ram_bytes {
            if let Some(ssd) = &self.ssd_store {
                let _ = ssd.save_sidecar_async(hash, &sidecar);
            }
            return false;
        }
        if let Some(old) = self.sidecars.pop(&hash) {
            self.current_sidecar_bytes = self
                .current_sidecar_bytes
                .saturating_sub(old.estimated_bytes);
        }
        self.evict_ram_to_budget(sidecar.estimated_bytes);
        if self
            .current_ram_bytes()
            .saturating_add(sidecar.estimated_bytes)
            > self.max_ram_bytes
        {
            if let Some(ssd) = &self.ssd_store {
                let _ = ssd.save_sidecar_async(hash, &sidecar);
            }
            return false;
        }
        self.current_sidecar_bytes = self
            .current_sidecar_bytes
            .saturating_add(sidecar.estimated_bytes);
        self.sidecars.put(hash, sidecar);
        true
    }

    /// Incrementally stores newly computed KV blocks (skipping blocks already cached!),
    /// the tip compressed [`HybridRecurrentSidecar`], and optional independent [`MtpSnap`].
    ///
    /// Supports both block-16 aligned boundaries AND non-16-aligned tail prefixes.
    #[allow(clippy::too_many_arguments)]
    pub fn store_from_cache(
        &mut self,
        prefix_tokens: &[u32],
        extra_key_ranges: &[(usize, usize, [u8; 32])],
        cache: &Qwen4Cache,
        mtp_cache: Option<&[QsaCache]>,
        last_hc_hidden: Option<&MlxArray>,
        config: &Qwen4TextConfig,
    ) -> Result<usize, MlxError> {
        if (self.max_ram_bytes == 0 && self.ssd_store.is_none())
            || prefix_tokens.is_empty()
            || cache.token_pos() < prefix_tokens.len()
        {
            return Ok(0);
        }

        let chain = self.block_hashes(prefix_tokens, extra_key_ranges);
        if chain.is_empty() {
            return Ok(0);
        }

        let mut stored_new_blocks = 0usize;
        let mut prev_hash: Option<[u8; 32]> = None;

        for &(start, end, hash) in &chain {
            let is_tail = (end - start) < PREFIX_BLOCK_SIZE;
            if self.ram_blocks.contains_key(&hash) {
                self.lru_order.promote(&hash);
                prev_hash = Some(hash);
                continue;
            }
            if self
                .ssd_store
                .as_ref()
                .map(|s| s.contains_block(&hash))
                .unwrap_or(false)
            {
                prev_hash = Some(hash);
                continue;
            }

            let mut kv_layers = Vec::new();
            let mut indexer_layers = Vec::new();
            let mut est_bytes = 0u64;
            for lc in &cache.layers {
                if let LayerCache::Full(qsa) = lc {
                    let kv_slice = KvBlockSlice::from_storage_range(&qsa.kv, start, end)?;
                    let idx_slice =
                        IndexerBlockSlice::from_cache_range(&qsa.indexer, start, end, is_tail)?;
                    est_bytes = est_bytes
                        .saturating_add(kv_slice.estimated_nbytes())
                        .saturating_add(idx_slice.estimated_nbytes());
                    kv_layers.push(kv_slice);
                    indexer_layers.push(idx_slice);
                }
            }

            let id = self.next_block_id;
            self.next_block_id += 1;
            let block = CacheBlock {
                block_id: id,
                hash,
                parent_hash: prev_hash,
                token_count: end - start,
                kv_layers,
                indexer_layers,
                ref_count: 0,
                estimated_bytes: est_bytes,
            };
            {
                let mut to_eval: Vec<&MlxArray> = Vec::new();
                for kv in &block.kv_layers {
                    kv.collect_eval_arrays(&mut to_eval);
                }
                for idx in &block.indexer_layers {
                    idx.collect_eval_arrays(&mut to_eval);
                }
                if !to_eval.is_empty() {
                    eval(&to_eval)?;
                }
            }
            if self.insert_block_ram(block) {
                stored_new_blocks += 1;
            }
            prev_hash = Some(hash);
        }

        // Capture & store tip Hybrid recurrent sidecar (only if token_pos == prefix_tokens.len()).
        let tip_hash = chain.last().unwrap().2;
        if self.is_hybrid_model && cache.token_pos() == prefix_tokens.len() {
            match HybridRecurrentSidecar::capture(cache, self.sidecar_dtype) {
                Ok(sidecar) => {
                    self.insert_sidecar_ram(tip_hash, sidecar);
                }
                Err(e) => {
                    tracing::warn!(
                        target: "rumlx_llm::cache",
                        "skipping HybridRecurrentSidecar capture: {e}"
                    );
                }
            }
        }

        // Capture & store independent MTP sidecar keyed by backbone tip hash.
        if let Some(mc) = mtp_cache
            && cache.token_pos() == prefix_tokens.len()
        {
            let snap = MtpSnap::capture(mc, last_hc_hidden)?;
            let sz = snap.estimated_nbytes(config);
            if self.max_ram_bytes > 0 && sz <= self.max_ram_bytes / 2 {
                if let Some(old) = self.mtp_sidecars.pop(&tip_hash) {
                    self.current_mtp_bytes = self
                        .current_mtp_bytes
                        .saturating_sub(old.estimated_nbytes(config));
                }
                self.evict_ram_to_budget(sz);
                if self.current_ram_bytes().saturating_add(sz) <= self.max_ram_bytes {
                    self.current_mtp_bytes = self.current_mtp_bytes.saturating_add(sz);
                    self.mtp_sidecars.put(tip_hash, snap);
                }
            }
        }

        Ok(stored_new_blocks)
    }

    /// Finds the longest valid cached prefix strictly shorter than `tokens.len()` (applying
    /// Hybrid recurrent walk-back when DeltaNet/PLE sidecars are required), loads any SSD
    /// blocks transparently (with async prefetch + corruption auto-fallback), and restores
    /// all 5 state groups into `cache` (+ optional `mtp_cache`).
    pub fn match_and_restore(
        &mut self,
        tokens: &[u32],
        extra_key_ranges: &[(usize, usize, [u8; 32])],
        cache: &mut Qwen4Cache,
        mut mtp_cache: Option<&mut [QsaCache]>,
    ) -> Result<Option<PagedPrefixMatch>, MlxError> {
        self.lookups += 1;
        self.total_prompt_tokens = self.total_prompt_tokens.saturating_add(tokens.len() as u64);

        if tokens.len() <= 1 || (self.max_ram_bytes == 0 && self.ssd_store.is_none()) {
            return Ok(None);
        }

        // Leave at least 1 token so the caller computes next-token logits.
        let usable_tokens = &tokens[..tokens.len() - 1];
        let chain = self.block_hashes(usable_tokens, extra_key_ranges);
        if chain.is_empty() {
            return Ok(None);
        }

        // Step 1: Walk forward to find longest contiguous chain of available KV blocks.
        let mut max_kv_blocks = 0usize;
        for &(_, _, hash) in &chain {
            if self.has_block_anywhere(&hash) {
                max_kv_blocks += 1;
            } else {
                break;
            }
        }
        if max_kv_blocks == 0 {
            return Ok(None);
        }

        // Trigger async SSD prefetch for any matched blocks not yet in RAM!
        if let Some(ssd) = &self.ssd_store {
            let ssd_hashes: Vec<[u8; 32]> = chain[..max_kv_blocks]
                .iter()
                .filter_map(|&(_, _, h)| (!self.ram_blocks.contains_key(&h)).then_some(h))
                .collect();
            if !ssd_hashes.is_empty() {
                ssd.prefetch_blocks_async(&ssd_hashes);
            }
        }

        // Step 2: Hybrid walk-back — find the deepest boundary <= max_kv_blocks that has a
        // valid recurrent sidecar (in RAM or SSD) AND whose entire KV chain loads cleanly!
        let mut chosen_len = max_kv_blocks;
        while chosen_len > 0 {
            let tip_hash = chain[chosen_len - 1].2;
            if self.is_hybrid_model && !self.has_sidecar_anywhere(&tip_hash) {
                chosen_len -= 1;
                continue;
            }

            // Try loading sidecar first (if hybrid).
            let mut ssd_loaded = 0usize;
            let loaded_sidecar = if self.is_hybrid_model {
                if let Some(sc) = self.sidecars.get(&tip_hash).cloned() {
                    Some(sc)
                } else if let Some(ssd) = &self.ssd_store {
                    match ssd.load_sidecar(&tip_hash) {
                        Some(sc) => {
                            ssd_loaded += 1;
                            self.insert_sidecar_ram(tip_hash, sc.clone());
                            Some(sc)
                        }
                        None => {
                            // Corrupt or missing SSD sidecar -> walk back to earlier checkpoint!
                            chosen_len -= 1;
                            continue;
                        }
                    }
                } else {
                    chosen_len -= 1;
                    continue;
                }
            } else {
                None
            };

            // Try loading every KV block in `0..chosen_len` (promoting SSD blocks on demand).
            let mut loaded_blocks: Vec<CacheBlock> = Vec::with_capacity(chosen_len);
            let mut failed_idx: Option<usize> = None;
            for (idx, &(_, _, h)) in chain[..chosen_len].iter().enumerate() {
                if let Some(blk) = self.ram_blocks.get(&h).cloned() {
                    self.lru_order.promote(&h);
                    loaded_blocks.push(blk);
                } else if let Some(ssd) = &self.ssd_store {
                    let id = self.next_block_id;
                    self.next_block_id += 1;
                    match ssd.load_block(&h, id) {
                        Some(blk) => {
                            ssd_loaded += 1;
                            self.insert_block_ram(blk.clone());
                            loaded_blocks.push(blk);
                        }
                        None => {
                            // Corrupt/missing SSD block at `idx` -> truncate walk-back to `idx`!
                            failed_idx = Some(idx);
                            break;
                        }
                    }
                } else {
                    failed_idx = Some(idx);
                    break;
                }
            }

            if let Some(bad_i) = failed_idx {
                chosen_len = bad_i;
                continue;
            }

            // Reassemble KV & QSA Indexer layers + restore Hybrid sidecar + optional MTP sidecar.
            let restore_res = self.restore_assembled(
                &loaded_blocks,
                loaded_sidecar.as_ref(),
                &tip_hash,
                cache,
                mtp_cache.as_deref_mut(),
            );
            match restore_res {
                Ok((mtp_restored, restored_last_hc)) => {
                    let matched_tokens = chain[chosen_len - 1].1;
                    let block_hashes: Vec<[u8; 32]> =
                        chain[..chosen_len].iter().map(|&(_, _, h)| h).collect();
                    self.hits += 1;
                    if ssd_loaded > 0 {
                        self.ssd_hits += 1;
                    }
                    self.cached_prefix_tokens = self
                        .cached_prefix_tokens
                        .saturating_add(matched_tokens as u64);
                    return Ok(Some(PagedPrefixMatch {
                        matched_tokens,
                        block_hashes,
                        mtp_restored,
                        restored_last_hc,
                        ssd_blocks_loaded: ssd_loaded,
                    }));
                }
                Err(e) => {
                    tracing::warn!(
                        target: "rumlx_llm::cache",
                        "paged prefix restore failed at block {chosen_len} ({e}); walking back"
                    );
                    cache.reset();
                    if let Some(mc) = mtp_cache.as_deref_mut() {
                        for c in mc.iter_mut() {
                            c.reset();
                        }
                    }
                    chosen_len -= 1;
                    continue;
                }
            }
        }

        Ok(None)
    }

    fn restore_assembled(
        &mut self,
        blocks: &[CacheBlock],
        sidecar: Option<&HybridRecurrentSidecar>,
        tip_hash: &[u8; 32],
        cache: &mut Qwen4Cache,
        mut mtp_cache: Option<&mut [QsaCache]>,
    ) -> Result<(bool, Option<MlxArray>), MlxError> {
        let mut full_i = 0usize;
        let total_tokens: usize = blocks.iter().map(|b| b.token_count).sum();

        for lc in cache.layers.iter_mut() {
            if let LayerCache::Full(qsa) = lc {
                let first_kv = blocks[0].kv_layers.get(full_i).ok_or_else(|| {
                    MlxError::InvalidArg("CacheBlock kv_layers count mismatch".into())
                })?;
                let prev_max_cap = qsa.kv.max_capacity().or(cache.max_context);

                match first_kv {
                    KvBlockSlice::Full { .. } => {
                        let mut ks: Vec<&MlxArray> = Vec::with_capacity(blocks.len());
                        let mut vs: Vec<&MlxArray> = Vec::with_capacity(blocks.len());
                        for b in blocks {
                            match &b.kv_layers[full_i] {
                                KvBlockSlice::Full { keys, values } => {
                                    ks.push(keys);
                                    vs.push(values);
                                }
                                _ => {
                                    return Err(MlxError::InvalidArg(
                                        "mixed Full/Quantized blocks in chain".into(),
                                    ));
                                }
                            }
                        }
                        let k_cat = if ks.len() == 1 {
                            ks[0].deep_copy()?
                        } else {
                            ops::concatenate(&ks, 2)?
                        };
                        let v_cat = if vs.len() == 1 {
                            vs[0].deep_copy()?
                        } else {
                            ops::concatenate(&vs, 2)?
                        };
                        let mut fresh = QsaKvStorage::new(None);
                        fresh.set_max_capacity(prev_max_cap);
                        let _ = fresh.update_and_fetch(&k_cat, &v_cat)?;
                        qsa.kv = fresh;
                    }
                    KvBlockSlice::Quantized {
                        group_size,
                        k_bits,
                        v_bits,
                        use_rht,
                        rht_seed,
                        ..
                    } => {
                        let gs = *group_size;
                        let kb = *k_bits;
                        let vb = *v_bits;
                        let rht = *use_rht;
                        let seed = *rht_seed;
                        let mut kw_v = Vec::with_capacity(blocks.len());
                        let mut ks_v = Vec::with_capacity(blocks.len());
                        let mut kb_v = Vec::with_capacity(blocks.len());
                        let mut vw_v = Vec::with_capacity(blocks.len());
                        let mut vs_v = Vec::with_capacity(blocks.len());
                        let mut vb_v = Vec::with_capacity(blocks.len());
                        let mut has_kb = false;
                        let mut has_vb = false;
                        for b in blocks {
                            match &b.kv_layers[full_i] {
                                KvBlockSlice::Quantized {
                                    k_weight,
                                    k_scales,
                                    k_biases,
                                    v_weight,
                                    v_scales,
                                    v_biases,
                                    ..
                                } => {
                                    kw_v.push(k_weight);
                                    ks_v.push(k_scales);
                                    if let Some(bias) = k_biases {
                                        has_kb = true;
                                        kb_v.push(bias);
                                    }
                                    vw_v.push(v_weight);
                                    vs_v.push(v_scales);
                                    if let Some(bias) = v_biases {
                                        has_vb = true;
                                        vb_v.push(bias);
                                    }
                                }
                                _ => {
                                    return Err(MlxError::InvalidArg(
                                        "mixed Quantized/Full blocks in chain".into(),
                                    ));
                                }
                            }
                        }
                        let cat = |arrs: &[&MlxArray]| -> Result<MlxArray, MlxError> {
                            if arrs.len() == 1 {
                                Ok(arrs[0].clone())
                            } else {
                                ops::concatenate(arrs, 2)
                            }
                        };
                        let kw_cat = cat(&kw_v)?;
                        let ks_cat = cat(&ks_v)?;
                        let kb_cat = if has_kb { Some(cat(&kb_v)?) } else { None };
                        let vw_cat = cat(&vw_v)?;
                        let vs_cat = cat(&vs_v)?;
                        let vb_cat = if has_vb { Some(cat(&vb_v)?) } else { None };

                        let scale_dtype = ks_cat.dtype();
                        let mut k_deq = ops::dequantize(
                            &kw_cat,
                            &ks_cat,
                            kb_cat.as_ref(),
                            Some(gs),
                            Some(kb),
                            "affine",
                            Some(scale_dtype),
                        )?;
                        let mut v_deq = ops::dequantize(
                            &vw_cat,
                            &vs_cat,
                            vb_cat.as_ref(),
                            Some(gs),
                            Some(vb),
                            "affine",
                            Some(scale_dtype),
                        )?;
                        if rht {
                            let hd = k_deq.dim(3);
                            let signs = rht_sign_vector(hd, seed)?;
                            k_deq = rht_rotate_inverse(&k_deq, &signs)?;
                            v_deq = rht_rotate_inverse(&v_deq, &signs)?;
                        }
                        let mut fresh =
                            QsaKvStorage::new_with_options(Some(kb), Some(vb), rht, seed);
                        fresh.set_max_capacity(prev_max_cap);
                        match &mut fresh {
                            QsaKvStorage::Quantized(qc) => {
                                qc.group_size = gs;
                                let _ = qc.update_and_fetch_quantized(&k_deq, &v_deq)?;
                            }
                            _ => unreachable!(),
                        }
                        qsa.kv = fresh;
                    }
                    KvBlockSlice::Nvfp4 { format, .. } => {
                        let expected_fmt = *format;
                        if !expected_fmt.is_nvfp4() || expected_fmt != self.kv_format {
                            return Err(MlxError::InvalidArg(format!(
                                "NVFP4 KV block format mismatch: block={expected_fmt:?} vs cache={:?}",
                                self.kv_format
                            )));
                        }
                        let mut kc_v = Vec::with_capacity(blocks.len());
                        let mut ks_v = Vec::with_capacity(blocks.len());
                        let mut vc_v = Vec::with_capacity(blocks.len());
                        let mut vs_v = Vec::with_capacity(blocks.len());
                        for b in blocks {
                            match &b.kv_layers[full_i] {
                                KvBlockSlice::Nvfp4 {
                                    k_codes,
                                    k_scales,
                                    v_codes,
                                    v_scales,
                                    format: blk_fmt,
                                } if *blk_fmt == expected_fmt => {
                                    kc_v.push(k_codes);
                                    ks_v.push(k_scales);
                                    vc_v.push(v_codes);
                                    vs_v.push(v_scales);
                                }
                                _ => {
                                    return Err(MlxError::InvalidArg(
                                        "mixed or cross-format NVFP4 blocks in chain".into(),
                                    ));
                                }
                            }
                        }
                        let cat = |arrs: &[&MlxArray]| -> Result<MlxArray, MlxError> {
                            if arrs.len() == 1 {
                                arrs[0].deep_copy()
                            } else {
                                ops::concatenate(arrs, 2)
                            }
                        };
                        let k_packed = Nvfp4Tensor {
                            codes: cat(&kc_v)?,
                            scales: cat(&ks_v)?,
                        };
                        let v_packed = Nvfp4Tensor {
                            codes: cat(&vc_v)?,
                            scales: cat(&vs_v)?,
                        };
                        let mut nv = Nvfp4KvCache::new(expected_fmt)?;
                        nv.set_max_capacity(prev_max_cap);
                        nv.load_packed_nvfp4(k_packed, v_packed)?;
                        qsa.kv = QsaKvStorage::Nvfp4(nv);
                    }
                }

                // Reassemble QSA Lightning Indexer block keys + optional trailing tail.
                let mut bk_parts: Vec<&MlxArray> = Vec::with_capacity(blocks.len());
                let mut total_idx_blocks = 0i32;
                for b in blocks {
                    let idx_s = &b.indexer_layers[full_i];
                    if let Some(bk) = &idx_s.block_keys {
                        bk_parts.push(bk);
                    }
                    total_idx_blocks += idx_s.block_count;
                }
                qsa.indexer.block_keys_buf = if bk_parts.is_empty() {
                    None
                } else if bk_parts.len() == 1 {
                    Some(bk_parts[0].deep_copy()?)
                } else {
                    Some(ops::concatenate(&bk_parts, 1)?)
                };
                qsa.indexer.block_count = total_idx_blocks;
                let last_idx = &blocks.last().unwrap().indexer_layers[full_i];
                qsa.indexer.tail = match &last_idx.tail {
                    Some(t) => Some(t.deep_copy()?),
                    None => None,
                };
                qsa.indexer.tail_mrope = match &last_idx.tail_mrope {
                    Some((c, s)) => Some((c.deep_copy()?, s.deep_copy()?)),
                    None => None,
                };
                qsa.indexer.total_len = total_tokens as i32;
                qsa.indexer.speculative_snapshot = None;
                full_i += 1;
            }
        }

        if let Some(sc) = sidecar {
            sc.restore_into(cache)?;
        }

        let (mtp_restored, restored_last_hc) = match (
            mtp_cache.as_deref_mut(),
            self.mtp_sidecars.get(tip_hash).cloned(),
        ) {
            (Some(mc), Some(ms)) => (true, ms.restore_into(mc)?),
            _ => (false, None),
        };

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
        if !to_eval.is_empty() {
            eval(&to_eval)?;
        }

        Ok((mtp_restored, restored_last_hc))
    }

    pub fn clear(&mut self) {
        self.ram_blocks.clear();
        self.lru_order.clear();
        self.tail_index.clear();
        self.sidecars.clear();
        self.mtp_sidecars.clear();
        self.current_kv_bytes = 0;
        self.current_sidecar_bytes = 0;
        self.current_mtp_bytes = 0;
        if let Some(ssd) = &self.ssd_store {
            ssd.clear();
        }
        let _ = safe_clear_cache();
    }

    pub fn stats(&self) -> PrefixCacheStats {
        let (ssd_bytes, ssd_corrupt) = match &self.ssd_store {
            Some(s) => (s.total_bytes(), s.corrupt_fallbacks()),
            None => (0, 0),
        };
        PrefixCacheStats {
            lookups: self.lookups,
            hits: self.hits,
            total_prompt_tokens: self.total_prompt_tokens,
            cached_prefix_tokens: self.cached_prefix_tokens,
            current_bytes: self.current_ram_bytes(),
            max_bytes: self.max_ram_bytes,
            entry_count: self.ram_blocks.len(),
            ssd_hits: self.ssd_hits,
            ssd_bytes,
            ssd_corrupt_fallbacks: ssd_corrupt,
        }
    }
}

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

// ============================================================================
// 6. MTP Speculative Verification Window (`Qwen4SpeculativeWindow`)
// ============================================================================

/// Transactional MTP speculative verification & zero-drift rollback coordinator
/// (Review Focus #3, Spec §6.1, P0-7).
#[derive(Debug, Clone)]
pub struct Qwen4SpeculativeWindow {
    pub num_drafts: usize,
    pub draft_tokens: Vec<u32>,
    pub mtp_step0_snap: MtpStep0Snapshot,
}

impl Qwen4SpeculativeWindow {
    /// Runs target model verification on `[last_tok, d_0..d_{K-1}]` with
    /// `capture_verify = true` so all 30 DeltaNet (`forward_verify_deferred`), 10 QSA
    /// Indexer, and Layer-1 PLE speculative snapshots are recorded atomically.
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
            let mut run_replay = || {
                mtp.forward(
                    &sync_h,
                    &sync_emb,
                    mtp_cache,
                    cache.mrope_position_delta,
                    trace,
                    model.graph_ids.mtp,
                )
            };
            let (_, _, topk_opt) = if accepted >= 2
                && current_qmm_dispatch_mode() == QmmDispatchMode::Normal
            {
                with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, run_replay)?
            } else {
                run_replay()?
            };
            replay_topk = topk_opt;
        }

        let next_idx = accepted as i32;
        let next_hc_hidden = verify_out.hc_hidden.slice_axis(1, next_idx, next_idx + 1)?;
        Ok((next_hc_hidden, replay_topk))
    }

    /// **P0-7 Fused Replay + Step-0 Draft (`LastTokenOnly`)**:
    ///
    /// Rolls back all 5 state groups for `accepted in 0..=num_drafts` AND merges:
    /// - Replay of `verify_out.hc_hidden[:, 0..accepted]` + `embed(draft_tokens[0..accepted])`
    /// - Next round's step-0 draft `verify_out.hc_hidden[:, accepted..accepted+1]` +
    ///   `embed(next_last_tok)`
    ///
    /// into ONE single `mtp.forward_with_last_only(..., true)` call (computing `lm_head` ONLY
    /// on the final position `accepted`), then immediately captures the next round's
    /// [`MtpStep0Snapshot`] so the next draft chain starts directly at step 1!
    ///
    /// Returns `(step0_logits [1, 1, vocab], step0_hc_out [1, 1, hc*D], next_step0_snap, next_last_hc_hidden, opt_topk)`.
    #[allow(clippy::too_many_arguments)]
    pub fn rollback_and_fused_step0_draft(
        &self,
        model: &Qwen4Model,
        cache: &mut Qwen4Cache,
        mtp: &Qwen4MtpModule,
        mtp_cache: &mut [QsaCache],
        verify_out: &ForwardOutput,
        accepted: usize,
        next_last_tok: u32,
        trace: Option<&TraceRegistry>,
    ) -> Result<(MlxArray, MlxArray, MtpStep0Snapshot, MlxArray, Option<MlxArray>), MlxError> {
        if accepted > self.num_drafts {
            return Err(MlxError::InvalidArg(format!(
                "Qwen4SpeculativeWindow accepted ({accepted}) > num_drafts ({})",
                self.num_drafts
            )));
        }

        // States 1–4: Backbone rollback (uses O(1) commit_deferred on 30 DeltaNet layers!)
        model.rollback_backbone_cache(cache, accepted, self.num_drafts)?;

        // State 5a: Roll back MTP KV + QSA Indexer to exact `mtp_offset_before + 1`
        self.mtp_step0_snap.rollback_mtp_cache(mtp_cache);

        // State 5b + Next Step-0 Draft FUSED into ONE `mtp.forward_with_last_only`!
        let total_len = (accepted + 1) as i32;
        let fused_h = verify_out.hc_hidden.slice_axis(1, 0, total_len)?;
        let mut fused_ids = Vec::with_capacity(accepted + 1);
        for &tok in &self.draft_tokens[..accepted] {
            fused_ids.push(tok as i32);
        }
        fused_ids.push(next_last_tok as i32);
        let fused_toks = MlxArray::from_slice_i32(&fused_ids, &[1, total_len])?;
        let fused_emb = model.embed_tokens(&fused_toks)?;

        let mut run_fused = || -> Result<(MlxArray, MlxArray, Option<MlxArray>), MlxError> {
            let (step0_mixed, step0_hc_out, topk_opt) = mtp.forward_with_last_only(
                &fused_h,
                &fused_emb,
                mtp_cache,
                cache.mrope_position_delta,
                true,
                trace,
                model.graph_ids.mtp,
            )?;
            let step0_logits = model.apply_lm_head(&step0_mixed)?;
            Ok((step0_logits, step0_hc_out, topk_opt))
        };
        let (step0_logits, step0_hc_out, topk_opt) = if total_len >= 2
            && current_qmm_dispatch_mode() == QmmDispatchMode::Normal
        {
            with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, run_fused)?
        } else {
            run_fused()?
        };
        let next_step0_snap = MtpStep0Snapshot::capture(mtp_cache);
        let next_idx = accepted as i32;
        let next_hc_hidden = verify_out.hc_hidden.slice_axis(1, next_idx, next_idx + 1)?;
        Ok((
            step0_logits,
            step0_hc_out,
            next_step0_snap,
            next_hc_hidden,
            topk_opt,
        ))
    }

    /// Same as [`Self::rollback_and_fused_step0_draft`], returning pre-`lm_head` `step0_mixed`
    /// so [`crate::speculative::CoarseDraftHead`] can screen + rescore Top-64 without running
    /// the full `lm_head` projection on step 0.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn rollback_and_fused_step0_hidden(
        &self,
        model: &Qwen4Model,
        cache: &mut Qwen4Cache,
        mtp: &Qwen4MtpModule,
        mtp_cache: &mut [QsaCache],
        verify_out: &ForwardOutput,
        accepted: usize,
        next_last_tok: u32,
        trace: Option<&TraceRegistry>,
    ) -> Result<(MlxArray, MlxArray, MtpStep0Snapshot, MlxArray, Option<MlxArray>), MlxError> {
        if accepted > self.num_drafts {
            return Err(MlxError::InvalidArg(format!(
                "Qwen4SpeculativeWindow accepted ({accepted}) > num_drafts ({})",
                self.num_drafts
            )));
        }

        model.rollback_backbone_cache(cache, accepted, self.num_drafts)?;
        self.mtp_step0_snap.rollback_mtp_cache(mtp_cache);

        let total_len = (accepted + 1) as i32;
        let fused_h = verify_out.hc_hidden.slice_axis(1, 0, total_len)?;
        let mut fused_ids = Vec::with_capacity(accepted + 1);
        for &tok in &self.draft_tokens[..accepted] {
            fused_ids.push(tok as i32);
        }
        fused_ids.push(next_last_tok as i32);
        let fused_toks = MlxArray::from_slice_i32(&fused_ids, &[1, total_len])?;
        let fused_emb = model.embed_tokens(&fused_toks)?;

        let mut run_fused = || {
            mtp.forward_with_last_only(
                &fused_h,
                &fused_emb,
                mtp_cache,
                cache.mrope_position_delta,
                true,
                trace,
                model.graph_ids.mtp,
            )
        };
        let (step0_mixed, step0_hc_out, topk_opt) = if total_len >= 2
            && current_qmm_dispatch_mode() == QmmDispatchMode::Normal
        {
            with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, run_fused)?
        } else {
            run_fused()?
        };
        let next_step0_snap = MtpStep0Snapshot::capture(mtp_cache);
        let next_idx = accepted as i32;
        let next_hc_hidden = verify_out.hc_hidden.slice_axis(1, next_idx, next_idx + 1)?;
        Ok((
            step0_mixed,
            step0_hc_out,
            next_step0_snap,
            next_hc_hidden,
            topk_opt,
        ))
    }
}

/// Optional queue of unsynced `(hc_hidden, tok_id)` pairs produced by non-MTP drafters
/// such as 3-gram `ContextCopy` so the MTP cache can lazily catch up in one batched forward
/// before the next MTP draft cycle (P1-7).
#[derive(Debug, Default)]
pub struct PendingMtpCatchup {
    pub hidden_states: Vec<MlxArray>,
    pub token_ids: Vec<i32>,
}

impl PendingMtpCatchup {
    pub fn is_empty(&self) -> bool {
        self.token_ids.is_empty()
    }

    pub fn push(&mut self, hc_hidden_1tok: MlxArray, token_id: u32) {
        self.hidden_states.push(hc_hidden_1tok);
        self.token_ids.push(token_id as i32);
    }

    pub fn clear(&mut self) {
        self.hidden_states.clear();
        self.token_ids.clear();
    }

    /// Replays all queued `(hc_hidden, token_id)` pairs into `mtp_cache` in ONE batched forward.
    pub fn flush_into_mtp(
        &mut self,
        model: &Qwen4Model,
        mtp: &Qwen4MtpModule,
        mtp_cache: &mut [QsaCache],
        mrope_position_delta: i32,
        trace: Option<&TraceRegistry>,
    ) -> Result<(), MlxError> {
        if self.token_ids.is_empty() {
            return Ok(());
        }
        let h_refs: Vec<&MlxArray> = self.hidden_states.iter().collect();
        let h_cat = if h_refs.len() == 1 {
            h_refs[0].clone()
        } else {
            ops::concatenate(&h_refs, 1)?
        };
        let len = self.token_ids.len() as i32;
        let toks = MlxArray::from_slice_i32(&self.token_ids, &[1, len])?;
        let emb = model.embed_tokens(&toks)?;
        let mut run_flush = || {
            mtp.forward_with_last_only(
                &h_cat,
                &emb,
                mtp_cache,
                mrope_position_delta,
                true,
                trace,
                model.graph_ids.mtp,
            )
        };
        let _ = if len >= 2 && current_qmm_dispatch_mode() == QmmDispatchMode::Normal {
            with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, run_flush)?
        } else {
            run_flush()?
        };
        self.clear();
        Ok(())
    }
}

// ============================================================================
// Generic Standard KV Cache implementing `LlmCache` (for Modern Non-Qwen4 Models)
// ============================================================================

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

impl crate::traits::LlmCache for StandardKvLlmCache {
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

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}
