use crate::array::MlxArray;
use crate::error::MlxError;
use crate::ops;
use crate::quant::QuantMode;

/// Step-allocated attention Key/Value cache (`[B, H_kv, capacity, D]`).
///
/// Allocates backing buffers in `step`-token increments (default 256) to avoid
/// quadratic reallocations during autoregressive decode, and supports O(1)
/// `trim(n)` for speculative decoding rollback as well as `deep_copy()` for
/// isolated prefix/voice cache snapshots.
#[derive(Debug, Clone)]
pub struct KvCache {
    keys: Option<MlxArray>,
    values: Option<MlxArray>,
    pub offset: usize,
    pub step: usize,
    /// Optional physical maximum token capacity enforced before any KV allocation or write.
    pub max_capacity: Option<usize>,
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
        }
    }

    pub fn with_max_capacity(mut self, max_capacity: usize) -> Self {
        self.max_capacity = Some(max_capacity);
        self
    }

    pub fn set_max_capacity(&mut self, max_capacity: Option<usize>) {
        self.max_capacity = max_capacity;
    }

    pub fn capacity(&self) -> usize {
        self.keys.as_ref().map(|k| k.dim(2) as usize).unwrap_or(0)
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
            let n_steps = next.div_ceil(self.step).max(1);
            let mut new_cap_usize = n_steps * self.step;
            if let Some(max_cap) = self.max_capacity {
                new_cap_usize = new_cap_usize.min(max_cap);
            }
            let new_cap = new_cap_usize as i32;
            let new_k_buf = MlxArray::zeros(&[batch, n_kv_heads, new_cap, k_dim], new_keys.dtype())?;
            let new_v_buf = MlxArray::zeros(&[batch, n_kv_heads, new_cap, v_dim], new_values.dtype())?;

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
        })
    }

    pub fn reset(&mut self) {
        self.keys = None;
        self.values = None;
        self.offset = 0;
    }
}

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

/// Affine-quantized KV cache (4-bit or 8-bit) for long-context memory savings.
#[derive(Debug, Clone)]
pub struct QuantizedKvCache {
    keys: Option<QuantizedTensor>,
    values: Option<QuantizedTensor>,
    pub offset: usize,
    pub step: usize,
    pub group_size: i32,
    pub bits: i32,
    pub mode: QuantMode,
    /// Optional physical maximum token capacity enforced before any KV allocation or write.
    pub max_capacity: Option<usize>,
}

impl QuantizedKvCache {
    pub fn new(group_size: i32, bits: i32) -> Self {
        Self {
            keys: None,
            values: None,
            offset: 0,
            step: 256,
            group_size,
            bits,
            mode: QuantMode::Affine,
            max_capacity: None,
        }
    }

    pub fn with_max_capacity(mut self, max_capacity: usize) -> Self {
        self.max_capacity = Some(max_capacity);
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

    /// Quantizes `new_keys` & `new_values` along the head dimension, appends them
    /// to the step-allocated quantized buffers, and returns the active quantized views.
    pub fn update_and_fetch_quantized(
        &mut self,
        new_keys: &MlxArray,
        new_values: &MlxArray,
    ) -> Result<(QuantizedTensor, QuantizedTensor), MlxError> {
        let seq_len = new_keys.dim(2) as usize;
        let prev = self.offset;
        let next = prev + seq_len;

        if let Some(max_cap) = self.max_capacity
            && next > max_cap
        {
            return Err(MlxError::InvalidArg(format!(
                "QuantizedKvCache physical capacity exceeded: write [{prev}..{next}] exceeds max_capacity {max_cap}"
            )));
        }

        let (qk, sk, bk) = ops::quantize(
            new_keys,
            Some(self.group_size),
            Some(self.bits),
            self.mode.as_str(),
        )?;
        let (qv, sv, bv) = ops::quantize(
            new_values,
            Some(self.group_size),
            Some(self.bits),
            self.mode.as_str(),
        )?;

        let max_capacity = self.max_capacity;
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
                let n_steps = next.div_ceil(self.step).max(1);
                let mut cap_usize = n_steps * self.step;
                if let Some(max_cap) = max_capacity {
                    cap_usize = cap_usize.min(max_cap);
                }
                let cap = cap_usize as i32;
                let mut w_shape = w_in.shape();
                w_shape[2] = cap;
                let mut s_shape = s_in.shape();
                s_shape[2] = cap;

                let mut w_buf = MlxArray::zeros(&w_shape, w_in.dtype())?;
                let mut s_buf = MlxArray::zeros(&s_shape, s_in.dtype())?;
                let mut b_buf = match b_in {
                    Some(b) => {
                        let mut b_shape = b.shape();
                        b_shape[2] = cap;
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

    /// Updates the cache and returns dequantized `(keys, values)` ready for SDPA.
    pub fn update_and_fetch_dequantized(
        &mut self,
        new_keys: &MlxArray,
        new_values: &MlxArray,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let dtype = new_keys.dtype();
        let (qk, qv) = self.update_and_fetch_quantized(new_keys, new_values)?;
        let k = ops::dequantize(
            &qk.weight,
            &qk.scales,
            qk.biases.as_ref(),
            Some(self.group_size),
            Some(self.bits),
            self.mode.as_str(),
            Some(dtype),
        )?;
        let v = ops::dequantize(
            &qv.weight,
            &qv.scales,
            qv.biases.as_ref(),
            Some(self.group_size),
            Some(self.bits),
            self.mode.as_str(),
            Some(dtype),
        )?;
        Ok((k, v))
    }

    pub fn trim(&mut self, n: usize) {
        self.offset = self.offset.saturating_sub(n);
    }

    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        if self.offset == 0 {
            let mut empty = Self::new(self.group_size, self.bits);
            empty.step = self.step;
            empty.mode = self.mode;
            empty.max_capacity = self.max_capacity;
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
            mode: self.mode,
            max_capacity: self.max_capacity,
        })
    }

    pub fn reset(&mut self) {
        self.keys = None;
        self.values = None;
        self.offset = 0;
    }
}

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
    /// Concatenated `[prev_conv_state, new_qkv_cf]` (`[B, conv_dim, state_len + window]`).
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

/// Fixed-size recurrent cache for a [`crate::nn::GatedDeltaNetLayer`].
#[derive(Debug, Clone, Default)]
pub struct DeltaNetCache {
    /// Delta-rule associative memory state: `[B, num_v_heads, value_head_dim, key_head_dim]` (Float32).
    pub state: Option<MlxArray>,
    /// Causal depthwise conv1d sliding buffer: `[B, conv_dim, conv_kernel_size - 1]`.
    pub conv_state: Option<MlxArray>,
    /// Total tokens processed so far.
    pub step: i32,
    /// Optional snapshot captured during MTP speculative verification.
    pub speculative_snapshot: Option<DeltaNetSpeculativeSnapshot>,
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
        })
    }

    /// Rolls back DeltaNet recurrent & conv state after accepting `accepted` draft
    /// tokens out of a verify window of length `W` (retaining `accepted + 1` tokens).
    pub fn rollback(&mut self, accepted: usize) -> Result<(), MlxError> {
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
                // All drafts accepted: `self.state` already holds standalone `state_out`,
                // letting the T× larger `state_trace` buffer free immediately.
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
        self.conv_state = Some(snap.conv_combined.slice_axis(
            2,
            retained,
            retained + snap.conv_state_len,
        )?);
        self.step = snap.prev_step + retained;
        Ok(())
    }
}
