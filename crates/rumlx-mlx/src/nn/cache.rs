use serde::{Deserialize, Serialize};

use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::kernels::deltanet::fused_gdn_replay_state;
use crate::kernels::quant_kv::{
    nvfp4_kv_commit, nvfp4_kv_dequant, nvfp4_kv_sdpa, nvfp4_kv_sparse_sdpa, nvfp4_kv_write,
    quantized_kv_sdpa_with_visible, quantized_kv_sparse_sdpa_with_visible, rht_rotate_forward,
    rht_rotate_inverse, rht_sign_vector,
};
use crate::ops;
use crate::quant::QuantMode;

/// Layout version tag for 4.5 bpw NVFP4 KV storage (8B E2M1 codes + 1B E4M3 scale per 16 values,
/// no global scale), included in prefix-cache `compat_sig` to prevent format aliasing.
pub const NVFP4_KV_LAYOUT_VERSION: u32 = 1;

/// Explicit KV cache storage format distinguishing full precision, affine quantization,
/// and independent GQA8 (`16Q/2KV/256D`) vs GQA12 (`24Q/2KV/256D`) 4.5 bpw NVFP4 kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvQuantFormat {
    #[default]
    Full,
    Affine4,
    Affine8,
    Nvfp4Gqa8,
    Nvfp4Gqa12,
}

impl KvQuantFormat {
    pub fn parse(s: &str) -> Result<Self, MlxError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "full" | "bf16" | "fp16" | "none" => Ok(Self::Full),
            "affine4" | "affine_4" | "q4" | "4" => Ok(Self::Affine4),
            "affine8" | "affine_8" | "q8" | "int8" | "8" => Ok(Self::Affine8),
            "nvfp4_gqa8" | "nvfp4-gqa8" | "nvfp4_8" => Ok(Self::Nvfp4Gqa8),
            "nvfp4_gqa12" | "nvfp4-gqa12" | "nvfp4_12" => Ok(Self::Nvfp4Gqa12),
            other => Err(MlxError::InvalidArg(format!(
                "unsupported kv_format '{other}'; expected full | affine4 | affine8 | nvfp4_gqa8 | nvfp4_gqa12"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Affine4 => "affine4",
            Self::Affine8 => "affine8",
            Self::Nvfp4Gqa8 => "nvfp4_gqa8",
            Self::Nvfp4Gqa12 => "nvfp4_gqa12",
        }
    }

    /// Required GQA ratio (`num_attention_heads / num_key_value_heads`) for NVFP4 variants.
    pub const fn gqa_ratio(self) -> Option<i32> {
        match self {
            Self::Nvfp4Gqa8 => Some(8),
            Self::Nvfp4Gqa12 => Some(12),
            Self::Full | Self::Affine4 | Self::Affine8 => None,
        }
    }

    pub const fn is_nvfp4(self) -> bool {
        matches!(self, Self::Nvfp4Gqa8 | Self::Nvfp4Gqa12)
    }

    pub const fn layout_version(self) -> u32 {
        match self {
            Self::Full | Self::Affine4 | Self::Affine8 => 1,
            Self::Nvfp4Gqa8 | Self::Nvfp4Gqa12 => NVFP4_KV_LAYOUT_VERSION,
        }
    }

    /// Derives [`KvQuantFormat`] from legacy `kv_bits` when no explicit format was provided.
    pub const fn from_legacy_bits(kv_bits: Option<i32>) -> Self {
        match kv_bits {
            Some(4) => Self::Affine4,
            Some(8) => Self::Affine8,
            _ => Self::Full,
        }
    }
}

/// Exact 4.5 bpw NVFP4 packed KV tensor:
/// - `codes`: `UInt8 [B, Hkv, T, D / 2]` (2 E2M1 codes per byte, no global scale)
/// - `scales`: `UInt8 [B, Hkv, T, D / 16]` (1 FP8 E4M3 scale byte per 16 values)
#[derive(Debug, Clone)]
pub struct Nvfp4Tensor {
    pub codes: MlxArray,
    pub scales: MlxArray,
}

impl Nvfp4Tensor {
    pub fn slice_seq(&self, end: i32) -> Result<Self, MlxError> {
        Ok(Self {
            codes: self.codes.slice_axis(2, 0, end)?,
            scales: self.scales.slice_axis(2, 0, end)?,
        })
    }

    pub fn slice_seq_range(&self, start: i32, end: i32) -> Result<Self, MlxError> {
        Ok(Self {
            codes: self.codes.slice_axis(2, start, end)?,
            scales: self.scales.slice_axis(2, start, end)?,
        })
    }

    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        Ok(Self {
            codes: self.codes.deep_copy()?,
            scales: self.scales.deep_copy()?,
        })
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.codes);
        out.push(&self.scales);
    }

    /// Exact byte size of active tokens `[0..visible)` (4.5 bpw = 9 bytes per 16 values).
    pub fn active_nbytes(&self, visible: usize) -> usize {
        let shape_c = self.codes.shape();
        let shape_s = self.scales.shape();
        if shape_c.len() != 4 || shape_s.len() != 4 {
            return 0;
        }
        let b = shape_c[0].max(0) as usize;
        let hkv = shape_c[1].max(0) as usize;
        let c_dim = shape_c[3].max(0) as usize;
        let s_dim = shape_s[3].max(0) as usize;
        b * hkv * visible * (c_dim + s_dim)
    }
}

/// Exact 4.5 bpw NVFP4 KV cache with independent GQA8 (`16Q/2KV/256D`) and
/// GQA12 (`24Q/2KV/256D`) write / dense-read / sparse-read / commit Metal kernels.
#[derive(Debug, Clone)]
pub struct Nvfp4KvCache {
    pub format: KvQuantFormat,
    pub keys: Option<Nvfp4Tensor>,
    pub values: Option<Nvfp4Tensor>,
    pub offset: usize,
    pub step: usize,
    pub max_capacity: Option<usize>,
    pub geometric_growth: bool,
}

impl Nvfp4KvCache {
    pub fn new(format: KvQuantFormat) -> Result<Self, MlxError> {
        if !format.is_nvfp4() {
            return Err(MlxError::InvalidArg(format!(
                "Nvfp4KvCache requires Nvfp4Gqa8 or Nvfp4Gqa12, got {format:?}"
            )));
        }
        Ok(Self {
            format,
            keys: None,
            values: None,
            offset: 0,
            step: 256,
            max_capacity: None,
            geometric_growth: true,
        })
    }

    pub fn new_gqa8() -> Self {
        Self::new(KvQuantFormat::Nvfp4Gqa8).unwrap()
    }

    pub fn new_gqa12() -> Self {
        Self::new(KvQuantFormat::Nvfp4Gqa12).unwrap()
    }

    pub fn gqa_ratio(&self) -> i32 {
        self.format.gqa_ratio().unwrap_or(8)
    }

    pub fn with_step(mut self, step: usize) -> Self {
        self.step = step.max(1);
        self
    }

    pub fn with_max_capacity(mut self, max_capacity: usize) -> Self {
        self.max_capacity = Some(max_capacity);
        self
    }

    pub fn with_geometric_growth(mut self, enabled: bool) -> Self {
        self.geometric_growth = enabled;
        self
    }

    pub fn set_max_capacity(&mut self, max_capacity: Option<usize>) {
        self.max_capacity = max_capacity;
    }

    pub fn capacity(&self) -> usize {
        self.keys
            .as_ref()
            .map(|k| k.codes.dim(2) as usize)
            .unwrap_or(0)
    }

    fn plan_capacity(&self, needed: usize) -> usize {
        if self.geometric_growth {
            ladder_capacity(needed, self.step, 8, self.max_capacity)
        } else {
            let target = needed.div_ceil(self.step) * self.step;
            match self.max_capacity {
                Some(cap) => target.min(cap).max(needed),
                None => target,
            }
        }
    }

    /// Pre-allocates backing NVFP4 buffers for `min_capacity` tokens.
    pub fn reserve_capacity(
        &mut self,
        min_capacity: usize,
        batch: i32,
        n_kv_heads: i32,
        head_dim: i32,
    ) -> Result<(), MlxError> {
        if min_capacity == 0 || min_capacity <= self.capacity() {
            return Ok(());
        }
        if let Some(cap) = self.max_capacity
            && min_capacity > cap
        {
            return Err(MlxError::InvalidArg(format!(
                "Nvfp4KvCache reserve_capacity ({min_capacity}) exceeds max_capacity ({cap})"
            )));
        }
        let target_cap = self.plan_capacity(min_capacity) as i32;
        let prev = self.offset;
        let alloc = |slot: &mut Option<Nvfp4Tensor>| -> Result<(), MlxError> {
            let mut c_buf =
                MlxArray::zeros(&[batch, n_kv_heads, target_cap, head_dim / 2], Dtype::UInt8)?;
            let mut s_buf =
                MlxArray::zeros(&[batch, n_kv_heads, target_cap, head_dim / 16], Dtype::UInt8)?;
            if prev > 0
                && let Some(old) = slot.as_ref()
            {
                let oc = old.codes.slice_axis(2, 0, prev as i32)?;
                let os = old.scales.slice_axis(2, 0, prev as i32)?;
                c_buf = ops::slice_update_axis(&c_buf, &oc, 2, 0, prev as i32)?;
                s_buf = ops::slice_update_axis(&s_buf, &os, 2, 0, prev as i32)?;
            }
            *slot = Some(Nvfp4Tensor {
                codes: c_buf,
                scales: s_buf,
            });
            Ok(())
        };
        alloc(&mut self.keys)?;
        alloc(&mut self.values)?;
        Ok(())
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(k) = &self.keys {
            k.collect_eval_arrays(out);
        }
        if let Some(v) = &self.values {
            v.collect_eval_arrays(out);
        }
    }

    /// Directly loads pre-packed 4.5 bpw NVFP4 K/V tensors (e.g., restored from Paged/SSD cache)
    /// without lossy dequantization/requantization!
    pub fn load_packed_nvfp4(
        &mut self,
        k_packed: Nvfp4Tensor,
        v_packed: Nvfp4Tensor,
    ) -> Result<(), MlxError> {
        let seq_len = k_packed.codes.dim(2) as usize;
        if let Some(max_cap) = self.max_capacity
            && seq_len > max_cap
        {
            return Err(MlxError::InvalidArg(format!(
                "Nvfp4KvCache packed load ({seq_len}) exceeds max_capacity ({max_cap})"
            )));
        }
        let b = k_packed.codes.dim(0);
        let hkv = k_packed.codes.dim(1);
        let head_dim = k_packed.codes.dim(3) * 2;
        self.reset();
        self.reserve_capacity(seq_len.max(1), b, hkv, head_dim)?;
        if seq_len > 0 {
            let kb = self.keys.as_mut().unwrap();
            kb.codes = ops::slice_update_axis(&kb.codes, &k_packed.codes, 2, 0, seq_len as i32)?;
            kb.scales = ops::slice_update_axis(&kb.scales, &k_packed.scales, 2, 0, seq_len as i32)?;
            let vb = self.values.as_mut().unwrap();
            vb.codes = ops::slice_update_axis(&vb.codes, &v_packed.codes, 2, 0, seq_len as i32)?;
            vb.scales = ops::slice_update_axis(&vb.scales, &v_packed.scales, 2, 0, seq_len as i32)?;
            self.offset = seq_len;
        }
        Ok(())
    }

    /// Quantizes `new_keys` and `new_values` via the format's independent GQA8/GQA12 kernel,
    /// appends them into backing buffers, and returns active views.
    pub fn update_and_fetch_nvfp4(
        &mut self,
        new_keys: &MlxArray,
        new_values: &MlxArray,
    ) -> Result<(Nvfp4Tensor, Nvfp4Tensor), MlxError> {
        let seq_len = new_keys.dim(2) as usize;
        let prev = self.offset;
        let next = prev + seq_len;
        if let Some(max_cap) = self.max_capacity
            && next > max_cap
        {
            return Err(MlxError::InvalidArg(format!(
                "Nvfp4KvCache physical capacity exceeded: write [{prev}..{next}] exceeds max_capacity {max_cap}"
            )));
        }
        let (k_nv, v_nv) = nvfp4_kv_write(new_keys, new_values, self.gqa_ratio())?;
        let b = new_keys.dim(0);
        let hkv = new_keys.dim(1);
        let head_dim = new_keys.dim(3);
        if next > self.capacity() {
            self.reserve_capacity(next, b, hkv, head_dim)?;
        }
        let kb = self.keys.as_mut().unwrap();
        kb.codes = ops::slice_update_axis(&kb.codes, &k_nv.codes, 2, prev as i32, next as i32)?;
        kb.scales = ops::slice_update_axis(&kb.scales, &k_nv.scales, 2, prev as i32, next as i32)?;
        let vb = self.values.as_mut().unwrap();
        vb.codes = ops::slice_update_axis(&vb.codes, &v_nv.codes, 2, prev as i32, next as i32)?;
        vb.scales = ops::slice_update_axis(&vb.scales, &v_nv.scales, 2, prev as i32, next as i32)?;
        self.offset = next;
        Ok((kb.slice_seq(next as i32)?, vb.slice_seq(next as i32)?))
    }

    /// Quantizes & appends `new_keys`/`new_values`, then runs dense 2-pass NVFP4 SDPA.
    pub fn update_and_attend(
        &mut self,
        queries: &MlxArray,
        new_keys: &MlxArray,
        new_values: &MlxArray,
        scale: f32,
        causal: bool,
    ) -> Result<MlxArray, MlxError> {
        self.update_and_attend_with_ancestors(queries, new_keys, new_values, scale, causal, None)
    }

    /// Quantizes & appends `new_keys`/`new_values`, then runs dense 2-pass NVFP4 SDPA
    /// with optional `VerifyTree` 32-bit `ancestors_mask`.
    pub fn update_and_attend_with_ancestors(
        &mut self,
        queries: &MlxArray,
        new_keys: &MlxArray,
        new_values: &MlxArray,
        scale: f32,
        causal: bool,
        ancestors_mask: Option<&MlxArray>,
    ) -> Result<MlxArray, MlxError> {
        let _ = self.update_and_fetch_nvfp4(new_keys, new_values)?;
        let kb = self.keys.as_ref().unwrap();
        let vb = self.values.as_ref().unwrap();
        nvfp4_kv_sdpa(
            queries,
            kb,
            vb,
            self.offset as i32,
            self.gqa_ratio(),
            scale,
            causal,
            ancestors_mask,
        )
    }

    /// Quantizes & appends `new_keys`/`new_values`, then runs direct-index sparse 2-pass NVFP4 SDPA.
    pub fn update_and_attend_sparse(
        &mut self,
        queries: &MlxArray,
        new_keys: &MlxArray,
        new_values: &MlxArray,
        token_indices: &MlxArray,
        token_counts: Option<&MlxArray>,
        scale: f32,
    ) -> Result<MlxArray, MlxError> {
        let _ = self.update_and_fetch_nvfp4(new_keys, new_values)?;
        self.attend_sparse_existing(queries, token_indices, token_counts, scale)
    }

    /// Runs direct-index sparse 2-pass NVFP4 SDPA against already-stored KV tokens.
    pub fn attend_sparse_existing(
        &self,
        queries: &MlxArray,
        token_indices: &MlxArray,
        token_counts: Option<&MlxArray>,
        scale: f32,
    ) -> Result<MlxArray, MlxError> {
        let kb = self
            .keys
            .as_ref()
            .ok_or_else(|| MlxError::InvalidArg("Nvfp4KvCache is empty".into()))?;
        let vb = self
            .values
            .as_ref()
            .ok_or_else(|| MlxError::InvalidArg("Nvfp4KvCache is empty".into()))?;
        nvfp4_kv_sparse_sdpa(
            queries,
            kb,
            vb,
            self.offset as i32,
            token_indices,
            token_counts,
            self.gqa_ratio(),
            scale,
        )
    }

    /// Appends `new_keys`/`new_values` and returns dequantized `(K, V)` (for compatibility/tests).
    pub fn update_and_fetch_dequantized(
        &mut self,
        new_keys: &MlxArray,
        new_values: &MlxArray,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let dtype = new_keys.dtype();
        let (kb, vb) = self.update_and_fetch_nvfp4(new_keys, new_values)?;
        let k = nvfp4_kv_dequant(&kb, dtype)?;
        let v = nvfp4_kv_dequant(&vb, dtype)?;
        Ok((k, v))
    }

    /// Compacts accepted speculative verify rows directly in packed 4.5 bpw storage via
    /// `nvfp4_kv_commit_gqa8` / `nvfp4_kv_commit_gqa12`.
    pub fn commit_accepted_path(
        &mut self,
        base_offset: usize,
        accepted_rows: &[usize],
    ) -> Result<(), MlxError> {
        let Some(kb) = self.keys.as_ref() else {
            return Ok(());
        };
        let Some(vb) = self.values.as_ref() else {
            return Ok(());
        };
        if accepted_rows.is_empty() {
            self.offset = base_offset.min(self.offset);
            return Ok(());
        }
        let (new_k, new_v) = nvfp4_kv_commit(
            kb,
            vb,
            accepted_rows,
            base_offset as i32,
            self.gqa_ratio(),
        )?;
        self.keys = Some(new_k);
        self.values = Some(new_v);
        self.offset = base_offset + accepted_rows.len();
        Ok(())
    }

    /// Measures exact stored bits per weight of active NVFP4 KV entries (must equal `4.5`).
    pub fn measured_bits_per_weight(&self) -> Option<f64> {
        let kb = self.keys.as_ref()?;
        let vb = self.values.as_ref()?;
        if self.offset == 0 {
            return None;
        }
        let shape = kb.codes.shape();
        let b = shape[0].max(0) as usize;
        let hkv = shape[1].max(0) as usize;
        let head_dim = (shape[3].max(0) as usize) * 2;
        let total_elems = 2 * b * hkv * self.offset * head_dim;
        if total_elems == 0 {
            return None;
        }
        let total_bytes = kb.active_nbytes(self.offset) + vb.active_nbytes(self.offset);
        Some((total_bytes as f64 * 8.0) / (total_elems as f64))
    }

    pub fn trim(&mut self, n: usize) {
        self.offset = self.offset.saturating_sub(n);
    }

    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        Ok(Self {
            format: self.format,
            keys: match &self.keys {
                Some(k) => Some(k.deep_copy()?),
                None => None,
            },
            values: match &self.values {
                Some(v) => Some(v.deep_copy()?),
                None => None,
            },
            offset: self.offset,
            step: self.step,
            max_capacity: self.max_capacity,
            geometric_growth: self.geometric_growth,
        })
    }

    pub fn reset(&mut self) {
        self.keys = None;
        self.values = None;
        self.offset = 0;
    }

    pub fn reset_keep_capacity(&mut self) {
        self.offset = 0;
    }
}

/// Computes a ratio-ladder buffer capacity (`>= needed`) aligned to `step`,
/// preventing `O(N^2 / step)` full-history copies during long prefill/decode
/// (`3rd/omlx/omlx/patches/kv_roll.py:11-15`).
///
/// For `needed <= step`, allocates `step` to avoid over-allocating tiny caches.
/// Above `step`, allocates in grains of `max(step, prev_pow2(needed) / fraction)`
/// with one spare grain of headroom, optionally clamped by `max_capacity`.
pub fn ladder_capacity(
    needed: usize,
    step: usize,
    fraction: usize,
    max_capacity: Option<usize>,
) -> usize {
    let step = step.max(1);
    let needed = needed.max(1);
    let cap = if needed <= step {
        step
    } else {
        let frac = fraction.max(1);
        let bit_len = (usize::BITS - needed.leading_zeros()) as usize;
        let pow2 = 1usize << bit_len.saturating_sub(1);
        let raw_grain = step.max(pow2 / frac);
        let grain = raw_grain.div_ceil(step) * step;
        (needed + 2 * grain - 1) / grain * grain
    };
    match max_capacity {
        Some(max_cap) => cap.min(max_cap).max(needed),
        None => cap,
    }
}

/// Ladder-allocated attention Key/Value cache (`[B, H_kv, capacity, D]`).
///
/// Uses geometric/ladder growth by default (eliminating `O(N^2/256)` copies on
/// long contexts) and supports [`Self::reserve_capacity`], [`Self::reset_keep_capacity`],
/// O(1) `trim(n)` for speculative rollback, and `deep_copy()` for isolated snapshots.
#[derive(Debug, Clone)]
pub struct KvCache {
    keys: Option<MlxArray>,
    values: Option<MlxArray>,
    pub offset: usize,
    pub step: usize,
    /// Optional physical maximum token capacity enforced before any KV allocation or write.
    pub max_capacity: Option<usize>,
    /// When `true` (default), grows capacity along a ratio ladder instead of fixed `step` increments.
    pub geometric_growth: bool,
}

impl Default for KvCache {
    fn default() -> Self {
        Self::new()
    }
}

impl KvCache {
    pub fn new() -> Self {
        Self::with_step(256)
    }

    pub fn with_step(step: usize) -> Self {
        Self {
            keys: None,
            values: None,
            offset: 0,
            step: step.max(1),
            max_capacity: None,
            geometric_growth: true,
        }
    }

    pub fn with_max_capacity(mut self, max_capacity: usize) -> Self {
        self.max_capacity = Some(max_capacity);
        self
    }

    pub fn with_geometric_growth(mut self, enabled: bool) -> Self {
        self.geometric_growth = enabled;
        self
    }

    pub fn set_max_capacity(&mut self, max_capacity: Option<usize>) {
        self.max_capacity = max_capacity;
    }

    pub fn capacity(&self) -> usize {
        self.keys.as_ref().map(|k| k.dim(2) as usize).unwrap_or(0)
    }

    fn plan_capacity(&self, needed: usize) -> usize {
        if self.geometric_growth {
            ladder_capacity(needed, self.step, 8, self.max_capacity)
        } else {
            let mut cap = needed.div_ceil(self.step).max(1) * self.step;
            if let Some(max_cap) = self.max_capacity {
                cap = cap.min(max_cap);
            }
            cap
        }
    }

    /// Pre-allocates or grows backing `(keys, values)` buffers to hold at least
    /// `min_capacity` tokens (preserving existing `[0..offset]`), avoiding repeated
    /// reallocations across chunked prefill.
    pub fn reserve_capacity(
        &mut self,
        min_capacity: usize,
        batch: i32,
        n_kv_heads: i32,
        k_dim: i32,
        v_dim: i32,
        dtype: Dtype,
    ) -> Result<(), MlxError> {
        if let Some(max_cap) = self.max_capacity
            && min_capacity > max_cap
        {
            return Err(MlxError::InvalidArg(format!(
                "KvCache::reserve_capacity ({min_capacity}) exceeds max_capacity ({max_cap})"
            )));
        }
        if self.capacity() >= min_capacity {
            return Ok(());
        }
        let target_cap = self.plan_capacity(min_capacity) as i32;
        let new_k = MlxArray::zeros(&[batch, n_kv_heads, target_cap, k_dim], dtype)?;
        let new_v = MlxArray::zeros(&[batch, n_kv_heads, target_cap, v_dim], dtype)?;
        let (k_buf, v_buf) = if self.offset > 0
            && let (Some(ok), Some(ov)) = (&self.keys, &self.values)
        {
            let prev = self.offset as i32;
            (
                ops::slice_update_axis(&new_k, &ok.slice_axis(2, 0, prev)?, 2, 0, prev)?,
                ops::slice_update_axis(&new_v, &ov.slice_axis(2, 0, prev)?, 2, 0, prev)?,
            )
        } else {
            (new_k, new_v)
        };
        self.keys = Some(k_buf);
        self.values = Some(v_buf);
        Ok(())
    }

    /// Appends internal MLX arrays (`keys`, `values`) to `out` for batched materialization.
    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(k) = &self.keys {
            out.push(k);
        }
        if let Some(v) = &self.values {
            out.push(v);
        }
    }

    /// Appends `new_keys` and `new_values` (`[B, H_kv, L, D]`) and returns the
    /// active `(keys, values)` slice `[B, H_kv, 0..offset+L, D]`.
    pub fn update_and_fetch(
        &mut self,
        new_keys: &MlxArray,
        new_values: &MlxArray,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let k_shape = new_keys.shape();
        let v_shape = new_values.shape();
        if k_shape.len() != 4 || v_shape.len() != 4 {
            return Err(MlxError::ShapeMismatch(format!(
                "KvCache expects 4D [B, H, L, D] tensors, got k={k_shape:?}, v={v_shape:?}"
            )));
        }
        let batch = k_shape[0];
        let n_kv_heads = k_shape[1];
        let seq_len = k_shape[2] as usize;
        let k_dim = k_shape[3];
        let v_dim = v_shape[3];

        let prev = self.offset;
        let next = prev + seq_len;

        if let Some(max_cap) = self.max_capacity
            && next > max_cap
        {
            return Err(MlxError::InvalidArg(format!(
                "KvCache physical capacity exceeded: write [{prev}..{next}] exceeds max_capacity {max_cap}"
            )));
        }

        let needs_alloc = match &self.keys {
            None => true,
            Some(buf) => next > buf.dim(2) as usize,
        };

        if needs_alloc {
            let new_cap = self.plan_capacity(next) as i32;
            let new_k_buf = MlxArray::zeros(&[batch, n_kv_heads, new_cap, k_dim], new_keys.dtype())?;
            let new_v_buf =
                MlxArray::zeros(&[batch, n_kv_heads, new_cap, v_dim], new_values.dtype())?;

            let (k_buf, v_buf) = if prev > 0 {
                let old_k = self.keys.as_ref().unwrap().slice_axis(2, 0, prev as i32)?;
                let old_v = self.values.as_ref().unwrap().slice_axis(2, 0, prev as i32)?;
                (
                    ops::slice_update_axis(&new_k_buf, &old_k, 2, 0, prev as i32)?,
                    ops::slice_update_axis(&new_v_buf, &old_v, 2, 0, prev as i32)?,
                )
            } else {
                (new_k_buf, new_v_buf)
            };
            self.keys = Some(k_buf);
            self.values = Some(v_buf);
        }

        let k_buf = ops::slice_update_axis(
            self.keys.as_ref().unwrap(),
            new_keys,
            2,
            prev as i32,
            next as i32,
        )?;
        let v_buf = ops::slice_update_axis(
            self.values.as_ref().unwrap(),
            new_values,
            2,
            prev as i32,
            next as i32,
        )?;

        let k_view = k_buf.slice_axis(2, 0, next as i32)?;
        let v_view = v_buf.slice_axis(2, 0, next as i32)?;

        self.keys = Some(k_buf);
        self.values = Some(v_buf);
        self.offset = next;

        Ok((k_view, v_view))
    }

    /// Returns the currently valid `(keys, values)` views without mutating state.
    pub fn fetch(&self) -> Result<Option<(MlxArray, MlxArray)>, MlxError> {
        if self.offset == 0 {
            return Ok(None);
        }
        match (&self.keys, &self.values) {
            (Some(k), Some(v)) => Ok(Some((
                k.slice_axis(2, 0, self.offset as i32)?,
                v.slice_axis(2, 0, self.offset as i32)?,
            ))),
            _ => Ok(None),
        }
    }

    /// Trims `n` trailing tokens from the logical KV cache length (for speculative rollback).
    pub fn trim(&mut self, n: usize) {
        self.offset = self.offset.saturating_sub(n);
    }

    /// Truncates the logical KV cache length to `new_offset`.
    pub fn truncate(&mut self, new_offset: usize) {
        self.offset = self.offset.min(new_offset);
    }

    /// Creates an independent deep copy of the active KV prefix `[0..offset]`.
    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        if self.offset == 0 {
            let mut empty = Self::with_step(self.step);
            empty.max_capacity = self.max_capacity;
            empty.geometric_growth = self.geometric_growth;
            return Ok(empty);
        }
        let (k, v) = match (&self.keys, &self.values) {
            (Some(k), Some(v)) => (
                Some(k.slice_axis(2, 0, self.offset as i32)?.deep_copy()?),
                Some(v.slice_axis(2, 0, self.offset as i32)?.deep_copy()?),
            ),
            _ => (None, None),
        };
        Ok(Self {
            keys: k,
            values: v,
            offset: self.offset,
            step: self.step,
            max_capacity: self.max_capacity,
            geometric_growth: self.geometric_growth,
        })
    }

    /// Resets logical offset to 0 and releases backing GPU buffers.
    pub fn reset(&mut self) {
        self.keys = None;
        self.values = None;
        self.offset = 0;
    }

    /// Resets logical offset to 0 while keeping preallocated backing buffers for reuse.
    pub fn reset_keep_capacity(&mut self) {
        self.offset = 0;
    }
}

// ============================================================================
// QuantizedKvCache (Asymmetric K/V bits + optional RHT + 2-pass fused SDPA)
// ============================================================================

/// Quantized tuple `(packed_data, scales, biases)` stored inside [`QuantizedKvCache`].
#[derive(Debug, Clone)]
pub struct QuantizedTensor {
    pub weight: MlxArray,
    pub scales: MlxArray,
    pub biases: Option<MlxArray>,
}

impl QuantizedTensor {
    fn slice_seq(&self, stop: i32) -> Result<Self, MlxError> {
        Ok(Self {
            weight: self.weight.slice_axis(2, 0, stop)?,
            scales: self.scales.slice_axis(2, 0, stop)?,
            biases: match &self.biases {
                Some(b) => Some(b.slice_axis(2, 0, stop)?),
                None => None,
            },
        })
    }

    fn deep_copy_seq(&self, stop: i32) -> Result<Self, MlxError> {
        Ok(Self {
            weight: self.weight.slice_axis(2, 0, stop)?.deep_copy()?,
            scales: self.scales.slice_axis(2, 0, stop)?.deep_copy()?,
            biases: match &self.biases {
                Some(b) => Some(b.slice_axis(2, 0, stop)?.deep_copy()?),
                None => None,
            },
        })
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.weight);
        out.push(&self.scales);
        if let Some(b) = &self.biases {
            out.push(b);
        }
    }
}

/// Affine-quantized KV cache supporting:
/// - Symmetric (`bits = 4 | 8`) AND asymmetric K/V bit widths (`k_bits`, `v_bits`,
///   e.g. `K=3, V=4` ~3.5-bit equivalent or `K=8, V=4`)
/// - Optional deterministic RHT orthogonal rotation (`with_rht`) to suppress channel outliers
/// - 2-pass fused quantized SDPA ([`Self::update_and_attend`]) reading packed codes directly
///   without dequantizing historical KV buffers back to BF16/FP16
/// - Ladder growth, `reserve_capacity`, and backward-compatible `update_and_fetch_dequantized`.
#[derive(Debug, Clone)]
pub struct QuantizedKvCache {
    keys: Option<QuantizedTensor>,
    values: Option<QuantizedTensor>,
    pub offset: usize,
    pub step: usize,
    pub group_size: i32,
    /// Primary / key bit width (retained for backward compatibility).
    pub bits: i32,
    /// Key quantization bit width (`2 | 3 | 4 | 5 | 6 | 8`).
    pub k_bits: i32,
    /// Value quantization bit width (`2 | 3 | 4 | 5 | 6 | 8`).
    pub v_bits: i32,
    pub mode: QuantMode,
    /// Optional physical maximum token capacity enforced before any KV allocation or write.
    pub max_capacity: Option<usize>,
    /// Ratio-ladder capacity growth (default `true`).
    pub geometric_growth: bool,
    /// Enable deterministic RHT orthogonal rotation on K/V (and Q/output in `update_and_attend`).
    pub use_rht: bool,
    pub rht_seed: u64,
    rht_signs: Option<MlxArray>,
}

impl QuantizedKvCache {
    pub fn new(group_size: i32, bits: i32) -> Self {
        Self::new_asymmetric(group_size, bits, bits)
    }

    /// Creates a quantized KV cache with independent key (`k_bits`) and value (`v_bits`)
    /// bit widths (e.g. `k_bits=3, v_bits=4` for ~3.5-bit KV compression, or `k_bits=8, v_bits=4`).
    pub fn new_asymmetric(group_size: i32, k_bits: i32, v_bits: i32) -> Self {
        Self {
            keys: None,
            values: None,
            offset: 0,
            step: 256,
            group_size,
            bits: k_bits,
            k_bits,
            v_bits,
            mode: QuantMode::Affine,
            max_capacity: None,
            geometric_growth: true,
            use_rht: false,
            rht_seed: 0,
            rht_signs: None,
        }
    }

    pub fn with_step(mut self, step: usize) -> Self {
        self.step = step.max(1);
        self
    }

    pub fn with_max_capacity(mut self, max_capacity: usize) -> Self {
        self.max_capacity = Some(max_capacity);
        self
    }

    pub fn with_geometric_growth(mut self, enabled: bool) -> Self {
        self.geometric_growth = enabled;
        self
    }

    /// Enables deterministic RHT orthogonal rotation before quantization (for power-of-2 head dim).
    pub fn with_rht(mut self, seed: u64) -> Self {
        self.use_rht = true;
        self.rht_seed = seed;
        self.rht_signs = None;
        self
    }

    pub fn set_max_capacity(&mut self, max_capacity: Option<usize>) {
        self.max_capacity = max_capacity;
    }

    pub fn capacity(&self) -> usize {
        self.keys
            .as_ref()
            .map(|k| k.weight.dim(2) as usize)
            .unwrap_or(0)
    }

    fn plan_capacity(&self, needed: usize) -> usize {
        if self.geometric_growth {
            ladder_capacity(needed, self.step, 8, self.max_capacity)
        } else {
            let mut cap = needed.div_ceil(self.step).max(1) * self.step;
            if let Some(max_cap) = self.max_capacity {
                cap = cap.min(max_cap);
            }
            cap
        }
    }

    fn ensure_rht_signs(&mut self, dim: i32) -> Result<Option<MlxArray>, MlxError> {
        if !self.use_rht {
            return Ok(None);
        }
        if let Some(s) = &self.rht_signs
            && s.dim(0) == dim
        {
            return Ok(Some(s.clone()));
        }
        if (dim <= 0) || (dim & (dim - 1)) != 0 {
            return Err(MlxError::InvalidArg(format!(
                "QuantizedKvCache RHT requires power-of-2 head_dim, got {dim}"
            )));
        }
        let signs = rht_sign_vector(dim, self.rht_seed)?;
        self.rht_signs = Some(signs.clone());
        Ok(Some(signs))
    }

    /// Pre-allocates quantized backing buffers for at least `min_capacity` tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn reserve_capacity(
        &mut self,
        min_capacity: usize,
        batch: i32,
        n_kv_heads: i32,
        head_dim: i32,
        scale_dtype: Dtype,
    ) -> Result<(), MlxError> {
        if let Some(max_cap) = self.max_capacity
            && min_capacity > max_cap
        {
            return Err(MlxError::InvalidArg(format!(
                "QuantizedKvCache::reserve_capacity ({min_capacity}) exceeds max_capacity ({max_cap})"
            )));
        }
        if self.capacity() >= min_capacity {
            return Ok(());
        }
        let cap = self.plan_capacity(min_capacity) as i32;
        let k_packed = (head_dim * self.k_bits) / 32;
        let v_packed = (head_dim * self.v_bits) / 32;
        let n_groups = head_dim / self.group_size;
        let has_biases = self.mode == QuantMode::Affine;
        let prev = self.offset as i32;

        let grow_one = |slot: &mut Option<QuantizedTensor>, packed: i32| -> Result<(), MlxError> {
            let mut w_buf = MlxArray::zeros(&[batch, n_kv_heads, cap, packed], Dtype::UInt32)?;
            let mut s_buf = MlxArray::zeros(&[batch, n_kv_heads, cap, n_groups], scale_dtype)?;
            let mut b_buf = if has_biases {
                Some(MlxArray::zeros(&[batch, n_kv_heads, cap, n_groups], scale_dtype)?)
            } else {
                None
            };
            if prev > 0
                && let Some(old) = slot.as_ref()
            {
                w_buf = ops::slice_update_axis(&w_buf, &old.weight.slice_axis(2, 0, prev)?, 2, 0, prev)?;
                s_buf = ops::slice_update_axis(&s_buf, &old.scales.slice_axis(2, 0, prev)?, 2, 0, prev)?;
                if let (Some(bb), Some(ob)) = (b_buf.as_mut(), old.biases.as_ref()) {
                    *bb = ops::slice_update_axis(bb, &ob.slice_axis(2, 0, prev)?, 2, 0, prev)?;
                }
            }
            *slot = Some(QuantizedTensor {
                weight: w_buf,
                scales: s_buf,
                biases: b_buf,
            });
            Ok(())
        };

        grow_one(&mut self.keys, k_packed)?;
        grow_one(&mut self.values, v_packed)?;
        Ok(())
    }

    /// Appends internal quantized MLX arrays (`weight`, `scales`, optional `biases` for K & V)
    /// to `out` for batched materialization.
    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(k) = &self.keys {
            k.collect_eval_arrays(out);
        }
        if let Some(v) = &self.values {
            v.collect_eval_arrays(out);
        }
    }

    /// Quantizes `new_keys` & `new_values` along the head dimension (applying optional
    /// RHT rotation and asymmetric `k_bits`/`v_bits`), appends them to the backing
    /// buffers, and returns the active quantized views.
    pub fn update_and_fetch_quantized(
        &mut self,
        new_keys: &MlxArray,
        new_values: &MlxArray,
    ) -> Result<(QuantizedTensor, QuantizedTensor), MlxError> {
        let seq_len = new_keys.dim(2) as usize;
        let head_dim = new_keys.dim(3);
        let prev = self.offset;
        let next = prev + seq_len;

        if let Some(max_cap) = self.max_capacity
            && next > max_cap
        {
            return Err(MlxError::InvalidArg(format!(
                "QuantizedKvCache physical capacity exceeded: write [{prev}..{next}] exceeds max_capacity {max_cap}"
            )));
        }

        let (k_in, v_in) = if let Some(signs) = self.ensure_rht_signs(head_dim)? {
            (
                rht_rotate_forward(new_keys, &signs)?,
                rht_rotate_forward(new_values, &signs)?,
            )
        } else {
            (new_keys.clone(), new_values.clone())
        };

        let (qk, sk, bk) = ops::quantize(
            &k_in,
            Some(self.group_size),
            Some(self.k_bits),
            self.mode.as_str(),
        )?;
        let (qv, sv, bv) = ops::quantize(
            &v_in,
            Some(self.group_size),
            Some(self.v_bits),
            self.mode.as_str(),
        )?;

        let target_cap = self.plan_capacity(next) as i32;
        let update_buf = |slot: &mut Option<QuantizedTensor>,
                          w_in: &MlxArray,
                          s_in: &MlxArray,
                          b_in: Option<&MlxArray>|
         -> Result<QuantizedTensor, MlxError> {
            let needs_alloc = match slot {
                None => true,
                Some(t) => next > t.weight.dim(2) as usize,
            };
            if needs_alloc {
                let mut w_shape = w_in.shape();
                w_shape[2] = target_cap;
                let mut s_shape = s_in.shape();
                s_shape[2] = target_cap;

                let mut w_buf = MlxArray::zeros(&w_shape, w_in.dtype())?;
                let mut s_buf = MlxArray::zeros(&s_shape, s_in.dtype())?;
                let mut b_buf = match b_in {
                    Some(b) => {
                        let mut b_shape = b.shape();
                        b_shape[2] = target_cap;
                        Some(MlxArray::zeros(&b_shape, b.dtype())?)
                    }
                    None => None,
                };

                if prev > 0
                    && let Some(old) = slot.as_ref()
                {
                    let old_w = old.weight.slice_axis(2, 0, prev as i32)?;
                    let old_s = old.scales.slice_axis(2, 0, prev as i32)?;
                    w_buf = ops::slice_update_axis(&w_buf, &old_w, 2, 0, prev as i32)?;
                    s_buf = ops::slice_update_axis(&s_buf, &old_s, 2, 0, prev as i32)?;
                    if let (Some(bb), Some(old_b)) = (b_buf.as_mut(), old.biases.as_ref()) {
                        let old_bs = old_b.slice_axis(2, 0, prev as i32)?;
                        *bb = ops::slice_update_axis(bb, &old_bs, 2, 0, prev as i32)?;
                    }
                }
                *slot = Some(QuantizedTensor {
                    weight: w_buf,
                    scales: s_buf,
                    biases: b_buf,
                });
            }

            let cur = slot.as_mut().unwrap();
            cur.weight = ops::slice_update_axis(&cur.weight, w_in, 2, prev as i32, next as i32)?;
            cur.scales = ops::slice_update_axis(&cur.scales, s_in, 2, prev as i32, next as i32)?;
            if let (Some(bb), Some(bi)) = (cur.biases.as_mut(), b_in) {
                *bb = ops::slice_update_axis(bb, bi, 2, prev as i32, next as i32)?;
            }
            cur.slice_seq(next as i32)
        };

        let k_view = update_buf(&mut self.keys, &qk, &sk, bk.as_ref())?;
        let v_view = update_buf(&mut self.values, &qv, &sv, bv.as_ref())?;
        self.offset = next;

        Ok((k_view, v_view))
    }

    /// Quantizes and appends `new_keys`/`new_values`, then executes the 2-pass fused
    /// quantized SDPA Metal kernel directly on the packed backing buffers (NEVER
    /// dequantizing historical KV back to BF16/FP16!).
    ///
    /// When `use_rht == true`, rotates `queries` by `R` before attention and inverse-rotates
    /// the output by `R^T` after attention (exact orthogonal equivalence).
    pub fn update_and_attend(
        &mut self,
        queries: &MlxArray,
        new_keys: &MlxArray,
        new_values: &MlxArray,
        scale: f32,
        causal: bool,
    ) -> Result<MlxArray, MlxError> {
        let _ = self.update_and_fetch_quantized(new_keys, new_values)?;
        let head_dim = queries.dim(3);
        let signs = self.ensure_rht_signs(head_dim)?;
        let q_rot = match &signs {
            Some(s) => rht_rotate_forward(queries, s)?,
            None => queries.clone(),
        };
        let k_buf = self.keys.as_ref().unwrap();
        let v_buf = self.values.as_ref().unwrap();
        let out_rot = quantized_kv_sdpa_with_visible(
            &q_rot,
            k_buf,
            v_buf,
            self.offset as i32,
            self.k_bits,
            self.v_bits,
            self.group_size,
            scale,
            causal,
        )?;
        match &signs {
            Some(s) => rht_rotate_inverse(&out_rot, s),
            None => Ok(out_rot),
        }
    }

    /// Quantizes and appends `new_keys`/`new_values`, then executes the direct-index
    /// 2-pass sparse fused quantized SDPA Metal kernel directly on the packed backing buffers
    /// (ZERO `take_axis` gather copies, ZERO full-history `ops::dequantize`!).
    ///
    /// When `use_rht == true`, rotates `queries` by `R` before attention and inverse-rotates
    /// the output by `R^T` after attention (exact orthogonal equivalence).
    pub fn update_and_attend_sparse(
        &mut self,
        queries: &MlxArray,
        new_keys: &MlxArray,
        new_values: &MlxArray,
        token_indices: &MlxArray,
        token_counts: Option<&MlxArray>,
        scale: f32,
    ) -> Result<MlxArray, MlxError> {
        let _ = self.update_and_fetch_quantized(new_keys, new_values)?;
        let head_dim = queries.dim(3);
        let signs = self.ensure_rht_signs(head_dim)?;
        let q_rot = match &signs {
            Some(s) => rht_rotate_forward(queries, s)?,
            None => queries.clone(),
        };
        let k_buf = self.keys.as_ref().unwrap();
        let v_buf = self.values.as_ref().unwrap();
        let out_rot = quantized_kv_sparse_sdpa_with_visible(
            &q_rot,
            k_buf,
            v_buf,
            self.offset as i32,
            token_indices,
            token_counts,
            self.k_bits,
            self.v_bits,
            self.group_size,
            scale,
        )?;
        match &signs {
            Some(s) => rht_rotate_inverse(&out_rot, s),
            None => Ok(out_rot),
        }
    }

    /// Updates the cache and returns dequantized `(keys, values)` ready for stock SDPA
    /// (retained for backward compatibility; prefer [`Self::update_and_attend`] on hot paths).
    pub fn update_and_fetch_dequantized(
        &mut self,
        new_keys: &MlxArray,
        new_values: &MlxArray,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let dtype = new_keys.dtype();
        let head_dim = new_keys.dim(3);
        let (qk, qv) = self.update_and_fetch_quantized(new_keys, new_values)?;
        let k = ops::dequantize(
            &qk.weight,
            &qk.scales,
            qk.biases.as_ref(),
            Some(self.group_size),
            Some(self.k_bits),
            self.mode.as_str(),
            Some(dtype),
        )?;
        let v = ops::dequantize(
            &qv.weight,
            &qv.scales,
            qv.biases.as_ref(),
            Some(self.group_size),
            Some(self.v_bits),
            self.mode.as_str(),
            Some(dtype),
        )?;
        if let Some(signs) = self.ensure_rht_signs(head_dim)? {
            Ok((
                rht_rotate_inverse(&k, &signs)?,
                rht_rotate_inverse(&v, &signs)?,
            ))
        } else {
            Ok((k, v))
        }
    }

    pub fn trim(&mut self, n: usize) {
        self.offset = self.offset.saturating_sub(n);
    }

    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        if self.offset == 0 {
            let mut empty = Self::new_asymmetric(self.group_size, self.k_bits, self.v_bits);
            empty.step = self.step;
            empty.mode = self.mode;
            empty.max_capacity = self.max_capacity;
            empty.geometric_growth = self.geometric_growth;
            empty.use_rht = self.use_rht;
            empty.rht_seed = self.rht_seed;
            empty.rht_signs = self.rht_signs.clone();
            return Ok(empty);
        }
        let stop = self.offset as i32;
        Ok(Self {
            keys: match &self.keys {
                Some(k) => Some(k.deep_copy_seq(stop)?),
                None => None,
            },
            values: match &self.values {
                Some(v) => Some(v.deep_copy_seq(stop)?),
                None => None,
            },
            offset: self.offset,
            step: self.step,
            group_size: self.group_size,
            bits: self.bits,
            k_bits: self.k_bits,
            v_bits: self.v_bits,
            mode: self.mode,
            max_capacity: self.max_capacity,
            geometric_growth: self.geometric_growth,
            use_rht: self.use_rht,
            rht_seed: self.rht_seed,
            rht_signs: self.rht_signs.clone(),
        })
    }

    pub fn reset(&mut self) {
        self.keys = None;
        self.values = None;
        self.offset = 0;
    }

    pub fn reset_keep_capacity(&mut self) {
        self.offset = 0;
    }
}

// ============================================================================
// BatchKvCache (Continuous Batching with left_padding, filter, extend, extract)
// ============================================================================

/// Right-aligned batched Key/Value cache (`[B, H_kv, capacity, D]`) for
/// iteration-level Continuous Batching (`3rd/omlx/omlx/patches/vlm_batch_kv_capacity.py`).
///
/// Every active row `i` occupies physical columns `[left_padding[i] .. phys_end)`,
/// with logical sequence length `offsets[i] = phys_end - left_padding[i]`.
#[derive(Debug, Clone)]
pub struct BatchKvCache {
    keys: Option<MlxArray>,
    values: Option<MlxArray>,
    pub left_padding: Vec<usize>,
    pub offsets: Vec<usize>,
    pub phys_end: usize,
    pub step: usize,
    pub max_capacity: Option<usize>,
}

impl BatchKvCache {
    /// Creates an empty `BatchKvCache` for `left_padding.len()` sequences.
    pub fn new(left_padding: Vec<usize>) -> Self {
        Self::with_step(left_padding, 256)
    }

    pub fn with_step(left_padding: Vec<usize>, step: usize) -> Self {
        let b = left_padding.len();
        Self {
            keys: None,
            values: None,
            left_padding,
            offsets: vec![0; b],
            phys_end: 0,
            step: step.max(1),
            max_capacity: None,
        }
    }

    /// Wraps a single [`KvCache`] (`B = 1`) into a 1-row `BatchKvCache`.
    pub fn from_single(cache: KvCache) -> Result<Self, MlxError> {
        let offset = cache.offset;
        let step = cache.step;
        let max_capacity = cache.max_capacity;
        let (keys, values) = match cache.fetch()? {
            Some((k, v)) => (Some(k.contiguous()?), Some(v.contiguous()?)),
            None => (None, None),
        };
        Ok(Self {
            keys,
            values,
            left_padding: vec![0],
            offsets: vec![offset],
            phys_end: offset,
            step,
            max_capacity,
        })
    }

    /// Merges multiple single-sequence [`KvCache`]s into one right-aligned
    /// `BatchKvCache` by left-padding shorter sequences to `max_offset`.
    pub fn merge(caches: Vec<KvCache>) -> Result<Self, MlxError> {
        if caches.is_empty() {
            return Err(MlxError::InvalidArg(
                "BatchKvCache::merge requires at least one cache".into(),
            ));
        }
        let max_len = caches.iter().map(|c| c.offset).max().unwrap_or(0);
        let step = caches[0].step;
        let left_padding: Vec<usize> = caches.iter().map(|c| max_len - c.offset).collect();
        let offsets: Vec<usize> = caches.iter().map(|c| c.offset).collect();

        if max_len == 0 {
            return Ok(Self {
                keys: None,
                values: None,
                left_padding,
                offsets,
                phys_end: 0,
                step,
                max_capacity: None,
            });
        }

        // Find template shape/dtype from the first non-empty cache
        let (n_kv_heads, k_dim, v_dim, dtype) = {
            let mut found = None;
            for c in &caches {
                if let Some((k, v)) = c.fetch()? {
                    found = Some((k.dim(1), k.dim(3), v.dim(3), k.dtype()));
                    break;
                }
            }
            found.ok_or_else(|| MlxError::InvalidArg("no populated cache found in merge".into()))?
        };

        let cap = ladder_capacity(max_len, step, 8, None) as i32;
        let mut padded_ks = Vec::with_capacity(caches.len());
        let mut padded_vs = Vec::with_capacity(caches.len());
        let tail_spare = cap - (max_len as i32);

        for (i, c) in caches.iter().enumerate() {
            let lpad = left_padding[i] as i32;
            match c.fetch()? {
                Some((k, v)) => {
                    let mut k_parts = Vec::with_capacity(3);
                    let mut v_parts = Vec::with_capacity(3);
                    let z_left_k;
                    let z_left_v;
                    let z_right_k;
                    let z_right_v;
                    if lpad > 0 {
                        z_left_k = MlxArray::zeros(&[1, n_kv_heads, lpad, k_dim], dtype)?;
                        z_left_v = MlxArray::zeros(&[1, n_kv_heads, lpad, v_dim], dtype)?;
                        k_parts.push(&z_left_k);
                        v_parts.push(&z_left_v);
                    }
                    k_parts.push(&k);
                    v_parts.push(&v);
                    if tail_spare > 0 {
                        z_right_k = MlxArray::zeros(&[1, n_kv_heads, tail_spare, k_dim], dtype)?;
                        z_right_v = MlxArray::zeros(&[1, n_kv_heads, tail_spare, v_dim], dtype)?;
                        k_parts.push(&z_right_k);
                        v_parts.push(&z_right_v);
                    }
                    padded_ks.push(ops::concatenate(&k_parts, 2)?);
                    padded_vs.push(ops::concatenate(&v_parts, 2)?);
                }
                None => {
                    padded_ks.push(MlxArray::zeros(&[1, n_kv_heads, cap, k_dim], dtype)?);
                    padded_vs.push(MlxArray::zeros(&[1, n_kv_heads, cap, v_dim], dtype)?);
                }
            }
        }
        let k_refs: Vec<&MlxArray> = padded_ks.iter().collect();
        let v_refs: Vec<&MlxArray> = padded_vs.iter().collect();
        Ok(Self {
            keys: Some(ops::concatenate(&k_refs, 0)?),
            values: Some(ops::concatenate(&v_refs, 0)?),
            left_padding,
            offsets,
            phys_end: max_len,
            step,
            max_capacity: None,
        })
    }

    pub fn batch_size(&self) -> usize {
        self.offsets.len()
    }

    pub fn capacity(&self) -> usize {
        self.keys.as_ref().map(|k| k.dim(2) as usize).unwrap_or(0)
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(k) = &self.keys {
            out.push(k);
        }
        if let Some(v) = &self.values {
            out.push(v);
        }
    }

    /// Appends `new_keys` & `new_values` (`[B, H_kv, L, D]`) to all batch rows and
    /// returns active physical slices `[B, H_kv, 0..phys_end+L, D]`.
    pub fn update_and_fetch(
        &mut self,
        new_keys: &MlxArray,
        new_values: &MlxArray,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let k_shape = new_keys.shape();
        let v_shape = new_values.shape();
        if k_shape.len() != 4 || v_shape.len() != 4 {
            return Err(MlxError::ShapeMismatch(format!(
                "BatchKvCache expects 4D [B, H, L, D], got k={k_shape:?}, v={v_shape:?}"
            )));
        }
        let b = k_shape[0] as usize;
        if b != self.batch_size() {
            return Err(MlxError::ShapeMismatch(format!(
                "BatchKvCache batch mismatch: cache has {}, got {b}",
                self.batch_size()
            )));
        }
        let n_kv_heads = k_shape[1];
        let seq_len = k_shape[2] as usize;
        let k_dim = k_shape[3];
        let v_dim = v_shape[3];

        let prev = self.phys_end;
        let next = prev + seq_len;
        if let Some(max_cap) = self.max_capacity
            && next > max_cap
        {
            return Err(MlxError::InvalidArg(format!(
                "BatchKvCache physical capacity exceeded: {next} > {max_cap}"
            )));
        }

        let needs_alloc = match &self.keys {
            None => true,
            Some(buf) => next > buf.dim(2) as usize,
        };
        if needs_alloc {
            let cap = ladder_capacity(next, self.step, 8, self.max_capacity) as i32;
            let new_k = MlxArray::zeros(&[b as i32, n_kv_heads, cap, k_dim], new_keys.dtype())?;
            let new_v = MlxArray::zeros(&[b as i32, n_kv_heads, cap, v_dim], new_values.dtype())?;
            let (k_buf, v_buf) = if prev > 0
                && let (Some(ok), Some(ov)) = (&self.keys, &self.values)
            {
                (
                    ops::slice_update_axis(&new_k, &ok.slice_axis(2, 0, prev as i32)?, 2, 0, prev as i32)?,
                    ops::slice_update_axis(&new_v, &ov.slice_axis(2, 0, prev as i32)?, 2, 0, prev as i32)?,
                )
            } else {
                (new_k, new_v)
            };
            self.keys = Some(k_buf);
            self.values = Some(v_buf);
        }

        let k_buf = ops::slice_update_axis(
            self.keys.as_ref().unwrap(),
            new_keys,
            2,
            prev as i32,
            next as i32,
        )?;
        let v_buf = ops::slice_update_axis(
            self.values.as_ref().unwrap(),
            new_values,
            2,
            prev as i32,
            next as i32,
        )?;
        let k_view = k_buf.slice_axis(2, 0, next as i32)?;
        let v_view = v_buf.slice_axis(2, 0, next as i32)?;

        self.keys = Some(k_buf);
        self.values = Some(v_buf);
        self.phys_end = next;
        for (off, &pad) in self.offsets.iter_mut().zip(self.left_padding.iter()) {
            *off = next.saturating_sub(pad);
        }
        Ok((k_view, v_view))
    }

    /// Retains only the rows listed in `keep_indices`, automatically dropping any
    /// common leading left-padding shared by all surviving rows.
    pub fn filter_indices(&mut self, keep_indices: &[usize]) -> Result<(), MlxError> {
        if keep_indices.is_empty() {
            self.keys = None;
            self.values = None;
            self.left_padding.clear();
            self.offsets.clear();
            self.phys_end = 0;
            return Ok(());
        }
        let b = self.batch_size();
        for &idx in keep_indices {
            if idx >= b {
                return Err(MlxError::InvalidArg(format!(
                    "BatchKvCache::filter_indices index {idx} out of bounds (B={b})"
                )));
            }
        }
        let new_pads: Vec<usize> = keep_indices.iter().map(|&i| self.left_padding[i]).collect();
        let new_offs: Vec<usize> = keep_indices.iter().map(|&i| self.offsets[i]).collect();
        let shift = new_pads.iter().copied().min().unwrap_or(0);

        if let (Some(k), Some(v)) = (&self.keys, &self.values) {
            let idx_i32: Vec<i32> = keep_indices.iter().map(|&i| i as i32).collect();
            let idx_arr = MlxArray::from_slice_i32(&idx_i32, &[idx_i32.len() as i32])?;
            let k_sel = ops::take_axis(k, &idx_arr, 0)?;
            let v_sel = ops::take_axis(v, &idx_arr, 0)?;
            if shift > 0 {
                let cap = k_sel.dim(2);
                self.keys = Some(k_sel.slice_axis(2, shift as i32, cap)?.contiguous()?);
                self.values = Some(v_sel.slice_axis(2, shift as i32, cap)?.contiguous()?);
                self.phys_end = self.phys_end.saturating_sub(shift);
            } else {
                self.keys = Some(k_sel);
                self.values = Some(v_sel);
            }
        }
        self.left_padding = new_pads.into_iter().map(|p| p - shift).collect();
        self.offsets = new_offs;
        Ok(())
    }

    /// Concatenates another [`BatchKvCache`] onto `self` along the batch dimension,
    /// right-aligning both batches by padding whichever has smaller `phys_end`.
    pub fn extend(&mut self, other: &BatchKvCache) -> Result<(), MlxError> {
        if other.batch_size() == 0 {
            return Ok(());
        }
        if self.batch_size() == 0 {
            *self = other.clone();
            return Ok(());
        }
        let max_end = self.phys_end.max(other.phys_end);
        let pad_self = max_end - self.phys_end;
        let pad_other = max_end - other.phys_end;

        let cap = ladder_capacity(max_end.max(1), self.step, 8, self.max_capacity) as i32;
        let spare = cap - (max_end as i32);

        let align_bank = |arr_opt: Option<&MlxArray>,
                          b_cnt: i32,
                          cur_end: usize,
                          lpad: usize,
                          template: &MlxArray|
         -> Result<MlxArray, MlxError> {
            let n_h = template.dim(1);
            let d = template.dim(3);
            let dt = template.dtype();
            if let Some(arr) = arr_opt
                && cur_end > 0
            {
                let active = arr.slice_axis(2, 0, cur_end as i32)?;
                let mut parts: Vec<MlxArray> = Vec::with_capacity(3);
                if lpad > 0 {
                    parts.push(MlxArray::zeros(&[b_cnt, n_h, lpad as i32, d], dt)?);
                }
                parts.push(active);
                if spare > 0 {
                    parts.push(MlxArray::zeros(&[b_cnt, n_h, spare, d], dt)?);
                }
                let refs: Vec<&MlxArray> = parts.iter().collect();
                ops::concatenate(&refs, 2)
            } else {
                MlxArray::zeros(&[b_cnt, n_h, cap, d], dt)
            }
        };

        if let Some((tk, tv)) = self
            .keys
            .as_ref()
            .zip(self.values.as_ref())
            .or_else(|| other.keys.as_ref().zip(other.values.as_ref()))
        {
            let k1 = align_bank(
                self.keys.as_ref(),
                self.batch_size() as i32,
                self.phys_end,
                pad_self,
                tk,
            )?;
            let k2 = align_bank(
                other.keys.as_ref(),
                other.batch_size() as i32,
                other.phys_end,
                pad_other,
                tk,
            )?;
            let v1 = align_bank(
                self.values.as_ref(),
                self.batch_size() as i32,
                self.phys_end,
                pad_self,
                tv,
            )?;
            let v2 = align_bank(
                other.values.as_ref(),
                other.batch_size() as i32,
                other.phys_end,
                pad_other,
                tv,
            )?;
            self.keys = Some(ops::concatenate(&[&k1, &k2], 0)?);
            self.values = Some(ops::concatenate(&[&v1, &v2], 0)?);
        }

        for p in &mut self.left_padding {
            *p += pad_self;
        }
        self.left_padding
            .extend(other.left_padding.iter().map(|&p| p + pad_other));
        self.offsets.extend_from_slice(&other.offsets);
        self.phys_end = max_end;
        Ok(())
    }

    /// Extracts sequence `idx` as a standalone unpadded [`KvCache`] (`B = 1`).
    pub fn extract_row(&self, idx: usize) -> Result<KvCache, MlxError> {
        if idx >= self.batch_size() {
            return Err(MlxError::InvalidArg(format!(
                "BatchKvCache::extract_row index {idx} out of bounds (B={})",
                self.batch_size()
            )));
        }
        let mut out = KvCache::with_step(self.step);
        let pad = self.left_padding[idx];
        let end = self.phys_end;
        let len = end.saturating_sub(pad);
        if len > 0
            && let (Some(k), Some(v)) = (&self.keys, &self.values)
        {
            let k_row = k
                .slice_axis(0, idx as i32, (idx + 1) as i32)?
                .slice_axis(2, pad as i32, end as i32)?
                .contiguous()?;
            let v_row = v
                .slice_axis(0, idx as i32, (idx + 1) as i32)?
                .slice_axis(2, pad as i32, end as i32)?
                .contiguous()?;
            out.keys = Some(k_row);
            out.values = Some(v_row);
            out.offset = len;
        }
        Ok(out)
    }

    /// Uniformly trims `n` trailing tokens from every sequence in the batch.
    pub fn trim_all(&mut self, n: usize) {
        let drop = n.min(self.phys_end);
        self.phys_end -= drop;
        for (off, &pad) in self.offsets.iter_mut().zip(self.left_padding.iter()) {
            *off = self.phys_end.saturating_sub(pad);
        }
    }

    /// Builds a `[B, 1, q_len, phys_end]` boolean causal+left-padding attention mask
    /// where row `b` query `i` (at physical column `phys_end - q_len + i`) attends to
    /// key column `j` iff `left_padding[b] <= j <= phys_end - q_len + i`.
    pub fn make_attention_mask(&self, q_len: usize) -> Result<MlxArray, MlxError> {
        let b = self.batch_size() as i32;
        let q_i32 = q_len as i32;
        let end = self.phys_end as i32;
        let start = (end - q_i32).max(0);
        let q_pos = MlxArray::arange(start as f64, (start + q_i32) as f64, 1.0, Dtype::Int32)?
            .reshape(&[1, 1, q_i32, 1])?;
        let k_pos = MlxArray::arange(0.0, end as f64, 1.0, Dtype::Int32)?
            .reshape(&[1, 1, 1, end])?;
        let pads_i32: Vec<i32> = self.left_padding.iter().map(|&p| p as i32).collect();
        let pads = MlxArray::from_slice_i32(&pads_i32, &[b, 1, 1, 1])?;
        let causal = ops::less_equal(&k_pos, &q_pos)?;
        let non_pad = ops::greater_equal(&k_pos, &pads)?;
        ops::logical_and(&causal, &non_pad)
    }
}

// ============================================================================
// RotatingKvCache (Sliding window with attention sinks `keep`)
// ============================================================================

/// Fixed-memory sliding-window KV cache preserving the first `keep` sink tokens
/// while evicting the oldest non-sink tokens once `offset > max_size`.
#[derive(Debug, Clone)]
pub struct RotatingKvCache {
    keys: Option<MlxArray>,
    values: Option<MlxArray>,
    pub max_size: usize,
    pub keep: usize,
    pub offset: usize,
    pub step: usize,
    /// Current logical number of stored tokens (`<= max_size`).
    stored: usize,
}

impl RotatingKvCache {
    pub fn new(max_size: usize, keep: usize) -> Result<Self, MlxError> {
        Self::with_step(max_size, keep, 256)
    }

    pub fn with_step(max_size: usize, keep: usize, step: usize) -> Result<Self, MlxError> {
        if max_size == 0 || keep >= max_size {
            return Err(MlxError::InvalidArg(format!(
                "RotatingKvCache requires 0 <= keep ({keep}) < max_size ({max_size})"
            )));
        }
        Ok(Self {
            keys: None,
            values: None,
            max_size,
            keep,
            offset: 0,
            step: step.max(1),
            stored: 0,
        })
    }

    pub fn active_len(&self) -> usize {
        self.stored
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(k) = &self.keys {
            out.push(k);
        }
        if let Some(v) = &self.values {
            out.push(v);
        }
    }

    /// Appends `new_keys` & `new_values` (`[B, H_kv, L, D]`), preserving the first
    /// `keep` sink tokens and retaining the most recent `max_size - keep` trailing
    /// tokens in exact temporal order.
    pub fn update_and_fetch(
        &mut self,
        new_keys: &MlxArray,
        new_values: &MlxArray,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let incoming = new_keys.dim(2) as usize;
        if incoming == 0 {
            return self.fetch()?.ok_or_else(|| {
                MlxError::InvalidArg("RotatingKvCache empty fetch with incoming=0".into())
            });
        }

        let (comb_k, comb_v) = match (&self.keys, &self.values) {
            (Some(ok), Some(ov)) if self.stored > 0 => (
                ops::concatenate(&[&ok.slice_axis(2, 0, self.stored as i32)?, new_keys], 2)?,
                ops::concatenate(&[&ov.slice_axis(2, 0, self.stored as i32)?, new_values], 2)?,
            ),
            _ => (new_keys.clone(), new_values.clone()),
        };

        let total = comb_k.dim(2) as usize;
        let (next_k, next_v, next_stored) = if total <= self.max_size {
            (comb_k, comb_v, total)
        } else {
            let tail_len = self.max_size - self.keep;
            let tail_start = (total - tail_len) as i32;
            let total_i32 = total as i32;
            if self.keep > 0 {
                let k_sinks = comb_k.slice_axis(2, 0, self.keep as i32)?;
                let v_sinks = comb_v.slice_axis(2, 0, self.keep as i32)?;
                let k_tail = comb_k.slice_axis(2, tail_start, total_i32)?;
                let v_tail = comb_v.slice_axis(2, tail_start, total_i32)?;
                (
                    ops::concatenate(&[&k_sinks, &k_tail], 2)?.contiguous()?,
                    ops::concatenate(&[&v_sinks, &v_tail], 2)?.contiguous()?,
                    self.max_size,
                )
            } else {
                (
                    comb_k.slice_axis(2, tail_start, total_i32)?.contiguous()?,
                    comb_v.slice_axis(2, tail_start, total_i32)?.contiguous()?,
                    self.max_size,
                )
            }
        };

        self.keys = Some(next_k.clone());
        self.values = Some(next_v.clone());
        self.stored = next_stored;
        self.offset += incoming;
        Ok((next_k, next_v))
    }

    pub fn fetch(&self) -> Result<Option<(MlxArray, MlxArray)>, MlxError> {
        if self.stored == 0 {
            return Ok(None);
        }
        match (&self.keys, &self.values) {
            (Some(k), Some(v)) => Ok(Some((
                k.slice_axis(2, 0, self.stored as i32)?,
                v.slice_axis(2, 0, self.stored as i32)?,
            ))),
            _ => Ok(None),
        }
    }

    pub fn trim(&mut self, n: usize) {
        let drop = n.min(self.stored);
        self.stored -= drop;
        self.offset = self.offset.saturating_sub(drop);
    }

    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        let (k, v) = match self.fetch()? {
            Some((kk, vv)) => (Some(kk.deep_copy()?), Some(vv.deep_copy()?)),
            None => (None, None),
        };
        Ok(Self {
            keys: k,
            values: v,
            max_size: self.max_size,
            keep: self.keep,
            offset: self.offset,
            step: self.step,
            stored: self.stored,
        })
    }

    pub fn reset(&mut self) {
        self.keys = None;
        self.values = None;
        self.offset = 0;
        self.stored = 0;
    }
}

// ============================================================================
// StaticPrefixKvCache (Zero-copy read-only shared system-prompt prefix view)
// ============================================================================

/// Zero-copy read-only shared prefix KV cache (`3rd/omlx/.../qwen4_exp/cache.py:2733-2848`).
///
/// Allows multiple concurrent requests sharing an identical system prompt to
/// borrow the same underlying MLX refcounted `(keys, values)` GPU buffers at
/// O(1) memory cost (`share_read_only()`), without mutating or copying the prefix.
#[derive(Debug, Clone)]
pub struct StaticPrefixKvCache {
    keys: Option<MlxArray>,
    values: Option<MlxArray>,
    pub offset: usize,
    pub max_size: usize,
    pub step: usize,
    pub read_only: bool,
}

impl StaticPrefixKvCache {
    /// Creates a writable fixed-capacity `StaticPrefixKvCache` to populate a prefix.
    pub fn new(max_size: usize, step: usize) -> Self {
        Self {
            keys: None,
            values: None,
            offset: 0,
            max_size,
            step: step.max(1),
            read_only: false,
        }
    }

    /// Creates a zero-copy read-only `StaticPrefixKvCache` view from an existing [`KvCache`].
    pub fn from_kv_cache(cache: &KvCache) -> Result<Self, MlxError> {
        let (keys, values) = match cache.fetch()? {
            Some((k, v)) => (Some(k), Some(v)),
            None => (None, None),
        };
        Ok(Self {
            keys,
            values,
            offset: cache.offset,
            max_size: cache.offset,
            step: cache.step,
            read_only: true,
        })
    }

    /// Freezes this cache as read-only so future clones share its GPU buffers safely.
    pub fn freeze(&mut self) {
        self.read_only = true;
    }

    /// Returns a zero-copy read-only view sharing the exact same GPU `(keys, values)`
    /// buffers (O(1) MLX C++ refcount increment, zero memory duplication).
    pub fn share_read_only(&self) -> Self {
        Self {
            keys: self.keys.clone(),
            values: self.values.clone(),
            offset: self.offset,
            max_size: self.max_size,
            step: self.step,
            read_only: true,
        }
    }

    pub fn prefix_len(&self) -> usize {
        self.offset
    }

    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(k) = &self.keys {
            out.push(k);
        }
        if let Some(v) = &self.values {
            out.push(v);
        }
    }

    /// Returns the zero-copy populated prefix slice `[0..offset]`.
    pub fn fetch(&self) -> Result<Option<(MlxArray, MlxArray)>, MlxError> {
        if self.offset == 0 {
            return Ok(None);
        }
        match (&self.keys, &self.values) {
            (Some(k), Some(v)) => Ok(Some((
                k.slice_axis(2, 0, self.offset as i32)?,
                v.slice_axis(2, 0, self.offset as i32)?,
            ))),
            _ => Ok(None),
        }
    }

    /// In `read_only == true` mode, returns `[prefix, new_keys]` without mutating
    /// the shared prefix buffer. In writable mode, writes into the preallocated buffer.
    pub fn update_and_fetch(
        &mut self,
        new_keys: &MlxArray,
        new_values: &MlxArray,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        if self.read_only {
            return match self.fetch()? {
                Some((pk, pv)) => Ok((
                    ops::concatenate(&[&pk, new_keys], 2)?,
                    ops::concatenate(&[&pv, new_values], 2)?,
                )),
                None => Ok((new_keys.clone(), new_values.clone())),
            };
        }

        let seq_len = new_keys.dim(2) as usize;
        let prev = self.offset;
        let end = prev + seq_len;
        let needs_alloc = match &self.keys {
            None => true,
            Some(k) => end > k.dim(2) as usize,
        };
        if needs_alloc {
            let cap = if end <= self.max_size {
                self.max_size.max(end)
            } else {
                ladder_capacity(end, self.step, 8, None)
            } as i32;
            let k_shape = new_keys.shape();
            let v_shape = new_values.shape();
            let mut new_k =
                MlxArray::zeros(&[k_shape[0], k_shape[1], cap, k_shape[3]], new_keys.dtype())?;
            let mut new_v =
                MlxArray::zeros(&[v_shape[0], v_shape[1], cap, v_shape[3]], new_values.dtype())?;
            if prev > 0
                && let (Some(ok), Some(ov)) = (&self.keys, &self.values)
            {
                new_k = ops::slice_update_axis(&new_k, &ok.slice_axis(2, 0, prev as i32)?, 2, 0, prev as i32)?;
                new_v = ops::slice_update_axis(&new_v, &ov.slice_axis(2, 0, prev as i32)?, 2, 0, prev as i32)?;
            }
            self.keys = Some(new_k);
            self.values = Some(new_v);
            self.max_size = cap as usize;
        }

        let k_buf = ops::slice_update_axis(
            self.keys.as_ref().unwrap(),
            new_keys,
            2,
            prev as i32,
            end as i32,
        )?;
        let v_buf = ops::slice_update_axis(
            self.values.as_ref().unwrap(),
            new_values,
            2,
            prev as i32,
            end as i32,
        )?;
        let k_view = k_buf.slice_axis(2, 0, end as i32)?;
        let v_view = v_buf.slice_axis(2, 0, end as i32)?;
        self.keys = Some(k_buf);
        self.values = Some(v_buf);
        self.offset = end;
        Ok((k_view, v_view))
    }

    pub fn trim(&mut self, n: usize) {
        if !self.read_only {
            self.offset = self.offset.saturating_sub(n);
        }
    }
}

// ============================================================================
// ArraysCache & DeltaNetCache (with MTP Deferred Verify Replay)
// ============================================================================

/// Fixed-slot generic array cache (used for conv states, cross-attention KV, or
/// recurrent hidden states across modalities).
#[derive(Debug, Clone, Default)]
pub struct ArraysCache {
    pub slots: Vec<Option<MlxArray>>,
    pub offset: usize,
}

impl ArraysCache {
    pub fn new(num_slots: usize) -> Self {
        Self {
            slots: vec![None; num_slots],
            offset: 0,
        }
    }

    pub fn get(&self, idx: usize) -> Option<&MlxArray> {
        self.slots.get(idx).and_then(Option::as_ref)
    }

    pub fn set(&mut self, idx: usize, arr: MlxArray) -> Result<(), MlxError> {
        if idx >= self.slots.len() {
            return Err(MlxError::InvalidArg(format!(
                "ArraysCache slot {idx} out of bounds (len={})",
                self.slots.len()
            )));
        }
        self.slots[idx] = Some(arr);
        Ok(())
    }

    pub fn take(&mut self, idx: usize) -> Option<MlxArray> {
        self.slots.get_mut(idx).and_then(Option::take)
    }

    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        let mut copied = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            match slot {
                Some(arr) => copied.push(Some(arr.deep_copy()?)),
                None => copied.push(None),
            }
        }
        Ok(Self {
            slots: copied,
            offset: self.offset,
        })
    }

    pub fn reset(&mut self) {
        for slot in &mut self.slots {
            *slot = None;
        }
        self.offset = 0;
    }
}

/// Snapshot captured during a speculative verification window so [`DeltaNetCache`]
/// can roll back cleanly to any accepted draft count `accepted in 0..window`
/// (retaining `accepted + 1` tokens).
#[derive(Debug, Clone)]
pub struct DeltaNetSpeculativeSnapshot {
    /// Concatenated `[prev_conv_state, new_qkv_nlc]` (`[B, state_len + window, conv_dim]`).
    pub conv_combined: MlxArray,
    /// Trailing causal conv state length (`conv_kernel_size - 1`).
    pub conv_state_len: i32,
    /// Per-step recurrent state `[B, num_v_heads, Dv, Dk]` after each token `0..window`
    /// (populated by the op-by-op fallback path).
    pub step_states: Vec<MlxArray>,
    /// Contiguous `[B, window, num_v_heads, Dv, Dk]` recurrent state trace produced in
    /// one fused Metal kernel dispatch (used when `T <= 8` on GPU).
    pub state_trace: Option<MlxArray>,
    /// `DeltaNetCache::step` immediately before the verify window.
    pub prev_step: i32,
}

/// Lightweight deferred-commit record captured by
/// [`crate::nn::GatedDeltaNetLayer::forward_verify_deferred`], avoiding the
/// 300-480 MB per-step `state_trace` write during MTP verification.
#[derive(Debug, Clone)]
pub struct DeltaNetDeferredVerify {
    pub base_state: MlxArray,
    pub k: MlxArray,
    pub v: MlxArray,
    pub decay: MlxArray,
    pub beta: MlxArray,
    /// NLC `[B, state_len + window, conv_dim]` combined conv history.
    pub conv_combined: MlxArray,
    pub conv_state_len: i32,
    pub prev_step: i32,
}

/// Pending replay token retained after [`DeltaNetCache::commit_deferred`] so the
/// next [`crate::nn::GatedDeltaNetLayer::forward_verify_deferred`] fuses replay
/// directly in registers with zero extra launch.
#[derive(Debug, Clone)]
pub struct DeltaNetPendingReplay {
    pub base_state: MlxArray,
    pub k: MlxArray,
    pub v: MlxArray,
    pub decay: MlxArray,
    pub beta: MlxArray,
    pub keep_steps: i32,
}

/// Fixed-size recurrent cache for a [`crate::nn::GatedDeltaNetLayer`].
#[derive(Debug, Clone, Default)]
pub struct DeltaNetCache {
    /// Delta-rule associative memory state: `[B, num_v_heads, value_head_dim, key_head_dim]` (Float32).
    pub state: Option<MlxArray>,
    /// Causal depthwise conv1d sliding buffer in native NLC layout: `[B, conv_kernel_size - 1, conv_dim]`.
    pub conv_state: Option<MlxArray>,
    /// Total tokens processed so far.
    pub step: i32,
    /// Optional snapshot captured during legacy `forward_with_snapshot(..., true)`.
    pub speculative_snapshot: Option<DeltaNetSpeculativeSnapshot>,
    /// Lightweight deferred verify record (zero `state_trace` write).
    pub deferred_verify: Option<DeltaNetDeferredVerify>,
    /// Pending in-register replay for consecutive MTP verify rounds.
    pub pending_replay: Option<DeltaNetPendingReplay>,
}

impl DeltaNetCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(s) = &self.state {
            out.push(s);
        }
        if let Some(c) = &self.conv_state {
            out.push(c);
        }
    }

    pub fn reset(&mut self) {
        self.state = None;
        self.conv_state = None;
        self.step = 0;
        self.speculative_snapshot = None;
        self.deferred_verify = None;
        self.pending_replay = None;
    }

    /// Returns `true` if a deferred MTP verify window is awaiting [`Self::commit_deferred`].
    pub fn has_deferred_verify(&self) -> bool {
        self.deferred_verify.is_some()
    }

    /// Commits `accepted` draft tokens (`0..window`, retaining `accepted + 1` tokens)
    /// from the active [`DeltaNetDeferredVerify`] record:
    /// - Sets `self.state` to a **lazy** replay graph (`fused_gdn_replay_state`) so any
    ///   standard reader automatically observes the exact committed state;
    /// - Stores [`DeltaNetPendingReplay`] so a subsequent `forward_verify_deferred`
    ///   replays the `accepted + 1` steps directly in registers with zero extra launch!
    pub fn commit_deferred(&mut self, accepted: usize) -> Result<(), MlxError> {
        let rec = self.deferred_verify.take().ok_or_else(|| {
            MlxError::InvalidArg(
                "DeltaNetCache::commit_deferred called without an active deferred verify".into(),
            )
        })?;
        let window = rec.k.dim(1) as usize;
        if accepted >= window {
            return Err(MlxError::InvalidArg(format!(
                "DeltaNetCache::commit_deferred accepted ({accepted}) >= verify window ({window})"
            )));
        }
        let retained = (accepted + 1) as i32;
        let lazy_state = fused_gdn_replay_state(
            &rec.base_state,
            &rec.k,
            &rec.v,
            &rec.decay,
            &rec.beta,
            retained,
        )?;
        self.state = Some(lazy_state);
        self.conv_state = Some(
            rec.conv_combined
                .slice_axis(1, retained, retained + rec.conv_state_len)?
                .contiguous()?,
        );
        self.step = rec.prev_step + retained;
        self.pending_replay = Some(DeltaNetPendingReplay {
            base_state: rec.base_state,
            k: rec.k,
            v: rec.v,
            decay: rec.decay,
            beta: rec.beta,
            keep_steps: retained,
        });
        Ok(())
    }

    /// Commits an arbitrary (possibly non-contiguous) root-to-node path `accepted_rows`
    /// (e.g. `[0, 1, 5, 11]`) from a `VerifyTree` deferred verification record by gathering
    /// only the accepted rows' `(k, v, decay, beta)` and raw `qkv` conv history before
    /// replaying the delta-rule recurrence and compacting `conv_state`.
    pub fn commit_accepted_path(&mut self, accepted_rows: &[usize]) -> Result<(), MlxError> {
        if accepted_rows.is_empty() {
            return Err(MlxError::InvalidArg(
                "DeltaNetCache::commit_accepted_path requires non-empty accepted_rows".into(),
            ));
        }
        // Fast path for contiguous linear chain [0, 1, ..., accepted]
        if accepted_rows.iter().enumerate().all(|(i, &r)| r == i) {
            return self.rollback(accepted_rows.len() - 1);
        }
        let rec = self.deferred_verify.take().ok_or_else(|| {
            MlxError::InvalidArg(
                "DeltaNetCache::commit_accepted_path requires an active deferred verify".into(),
            )
        })?;
        let window = rec.k.dim(1) as usize;
        let mut path_i32 = Vec::with_capacity(accepted_rows.len());
        for &r in accepted_rows {
            if r >= window {
                return Err(MlxError::InvalidArg(format!(
                    "DeltaNetCache::commit_accepted_path row {r} out of bounds for window {window}"
                )));
            }
            path_i32.push(r as i32);
        }
        let l_acc = accepted_rows.len() as i32;
        let path_idx = MlxArray::from_slice_i32(&path_i32, &[l_acc])?;

        let k_acc = ops::take_axis(&rec.k, &path_idx, 1)?.contiguous()?;
        let v_acc = ops::take_axis(&rec.v, &path_idx, 1)?.contiguous()?;
        let decay_acc = ops::take_axis(&rec.decay, &path_idx, 1)?.contiguous()?;
        let beta_acc = ops::take_axis(&rec.beta, &path_idx, 1)?.contiguous()?;

        let lazy_state = fused_gdn_replay_state(
            &rec.base_state,
            &k_acc,
            &v_acc,
            &decay_acc,
            &beta_acc,
            l_acc,
        )?;
        self.state = Some(lazy_state);

        let st_len = rec.conv_state_len;
        let prev_conv = rec.conv_combined.slice_axis(1, 0, st_len)?;
        let qkv_win = rec.conv_combined.slice_axis(1, st_len, st_len + window as i32)?;
        let qkv_acc = ops::take_axis(&qkv_win, &path_idx, 1)?;
        let combined_acc = ops::concatenate(&[&prev_conv, &qkv_acc], 1)?;
        self.conv_state = Some(
            combined_acc
                .slice_axis(1, l_acc, l_acc + st_len)?
                .contiguous()?,
        );
        self.step = rec.prev_step + l_acc;
        self.pending_replay = Some(DeltaNetPendingReplay {
            base_state: rec.base_state,
            k: k_acc,
            v: v_acc,
            decay: decay_acc,
            beta: beta_acc,
            keep_steps: l_acc,
        });
        Ok(())
    }

    /// Deep-copies `state` and `conv_state` into an isolated snapshot (clears
    /// any transient speculative window).
    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        Ok(Self {
            state: match &self.state {
                Some(s) => Some(s.deep_copy()?),
                None => None,
            },
            conv_state: match &self.conv_state {
                Some(c) => Some(c.deep_copy()?),
                None => None,
            },
            step: self.step,
            speculative_snapshot: None,
            deferred_verify: None,
            pending_replay: None,
        })
    }

    /// Rolls back DeltaNet recurrent & conv state after accepting `accepted` draft
    /// tokens out of a verify window of length `W` (retaining `accepted + 1` tokens).
    pub fn rollback(&mut self, accepted: usize) -> Result<(), MlxError> {
        if self.deferred_verify.is_some() {
            return self.commit_deferred(accepted);
        }
        let snap = self.speculative_snapshot.take().ok_or_else(|| {
            MlxError::InvalidArg(
                "DeltaNetCache::rollback called without an active speculative snapshot".into(),
            )
        })?;
        let restored_state = if let Some(trace) = &snap.state_trace {
            let window = trace.dim(1) as usize;
            if accepted >= window {
                return Err(MlxError::InvalidArg(format!(
                    "DeltaNetCache::rollback accepted ({accepted}) >= verify window ({window})"
                )));
            }
            if accepted + 1 == window
                && let Some(cur) = self.state.take()
            {
                cur
            } else {
                trace
                    .slice_axis(1, accepted as i32, (accepted + 1) as i32)?
                    .squeeze_axis(1)?
            }
        } else {
            if accepted >= snap.step_states.len() {
                return Err(MlxError::InvalidArg(format!(
                    "DeltaNetCache::rollback accepted ({accepted}) >= verify window ({})",
                    snap.step_states.len()
                )));
            }
            snap.step_states[accepted].clone()
        };
        let retained = (accepted + 1) as i32;
        self.state = Some(restored_state);
        self.conv_state = Some(
            snap.conv_combined
                .slice_axis(1, retained, retained + snap.conv_state_len)?
                .contiguous()?,
        );
        self.step = snap.prev_step + retained;
        Ok(())
    }
}
