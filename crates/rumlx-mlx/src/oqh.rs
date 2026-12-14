//! High-level `oQh v1` (Hadamard-rotated row-scale + group-affine GS128 + producer FWHT)
//! and `oQh v2` (FITQ 16x16 Trellis dense linear, gated MoE, and standalone/folded experts)
//! neural-network modules.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use crate::array::{Dtype, MlxArray, eval};
use crate::error::MlxError;
use crate::fast;
use crate::kernels::moe::{make_one_expert_view, router_gemv_topk, router_softmax_topk};
use crate::kernels::oqh::{
    GatedNormAct, oqh_act_pair_had, oqh_act_split_had, oqh_dequantize_group_affine,
    oqh_dequantize_group_affine_rotated, oqh_dequantize_row_scale,
    oqh_dequantize_row_scale_rotated, oqh_gather_qmm, oqh_gather_qmv, oqh_gnorm_had, oqh_qmm,
    oqh_qmv, oqh_rmsnorm_had, oqh_rotate,
};
use crate::kernels::trellis::{
    TRELLIS_DECODE_MAX_M, TRELLIS_MOE_DECODE_ROWS, TRELLIS_ROT_OUT, TrellisActivation, TrellisCode,
    trellis_dense_gemm, trellis_dense_gemv, trellis_dequant, trellis_moe_act_rotate,
    trellis_moe_combine, trellis_moe_decode_dn, trellis_moe_decode_gu, trellis_moe_gemm,
    trellis_moe_plan, trellis_rot_in_for, trellis_rotate,
};
use crate::nn::linear::MaybeQuantizedLinear;
use crate::ops;
use crate::runtime::has_metal4_nax;

// ============================================================================
// oQh v1: Producer FWHT Fusion (`_MEMO` & One-Shot `_HANDOFF`)
// ============================================================================

const MEMO_CAPACITY: usize = 8;

struct MemoSlot {
    input_id: u64,
    block: i32,
    signs_id: u64,
    /// Keeps the plain input array alive so MLX cannot recycle its `ArrayDesc*`
    /// address (prevents pointer-reuse ABA collisions on `array_id()`).
    _plain_keepalive: MlxArray,
    rotated: MlxArray,
}

struct HandoffSlot {
    block: i32,
    signs_id: u64,
    expected_elems: usize,
    rotated: MlxArray,
}

thread_local! {
    static OQH_MEMO: RefCell<Vec<MemoSlot>> = RefCell::new(Vec::with_capacity(MEMO_CAPACITY));
    static OQH_HANDOFF: RefCell<HashMap<u64, HandoffSlot>> = RefCell::new(HashMap::new());
    static OQH_MEMO_HITS: Cell<u64> = const { Cell::new(0) };
    static OQH_MEMO_MISSES: Cell<u64> = const { Cell::new(0) };
    static OQH_HANDOFF_HITS: Cell<u64> = const { Cell::new(0) };
}

/// Producer-side Hadamard rotation fusion coordinator for `oQh v1`.
///
/// - `_MEMO`: thread-local 8-slot ring buffer strictly keyed on `(input_id, block, signs_id)`.
///   Sign mismatches ALWAYS reject reuse and fall back to fresh rotation.
/// - `_HANDOFF`: one-shot map from producer (`oqh_gnorm`) to consumer (`out_proj`) that
///   survives shape-only reshapes (`[B, T, H, 128] -> [B, T, H*128]`), validated against
///   `(block, signs_id, expected_elems)` and removed on first consumption.
pub struct OqhProducerFusion;

impl OqhProducerFusion {
    /// Computes a deterministic 64-bit FNV-1a content fingerprint over `signs` bytes,
    /// shape, and dtype. Sibling projections sharing identical sign vectors get the
    /// same `signs_id`; differing sign vectors get distinct IDs.
    pub fn compute_signs_id(signs: &MlxArray) -> Result<u64, MlxError> {
        let flat = signs.reshape(&[-1])?.astype(Dtype::Float32)?;
        eval(&[&flat])?;
        let vals = flat.to_vec_f32()?;
        let mut h: u64 = 14695981039346656037u64;
        for &d in &signs.shape() {
            for b in d.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(1099511628211u64);
            }
        }
        for &v in &vals {
            // Canonicalize sign bit (+1 vs -1) so FP16/BF16/F32 copies hash identically.
            let bit: u8 = if v < 0.0 { 1 } else { 0 };
            h ^= u64::from(bit);
            h = h.wrapping_mul(1099511628211u64);
        }
        Ok(h)
    }

    pub fn clear_memo() {
        OQH_MEMO.with(|m| m.borrow_mut().clear());
    }

    pub fn clear_handoff() {
        OQH_HANDOFF.with(|h| h.borrow_mut().clear());
    }

    pub fn reset_fusion_stats() {
        OQH_MEMO_HITS.with(|c| c.set(0));
        OQH_MEMO_MISSES.with(|c| c.set(0));
        OQH_HANDOFF_HITS.with(|c| c.set(0));
    }

    pub fn memo_hit_count() -> u64 {
        OQH_MEMO_HITS.with(|c| c.get())
    }

    pub fn memo_miss_count() -> u64 {
        OQH_MEMO_MISSES.with(|c| c.get())
    }

    pub fn handoff_hit_count() -> u64 {
        OQH_HANDOFF_HITS.with(|c| c.get())
    }

    /// Stores a producer-computed rotated tensor in `_MEMO` for `(plain.array_id(), block, signs_id)`.
    pub fn memo_store(plain: &MlxArray, block: i32, signs_id: u64, rotated: &MlxArray) {
        let input_id = plain.array_id();
        OQH_MEMO.with(|m| {
            let mut slots = m.borrow_mut();
            if let Some(pos) = slots
                .iter()
                .position(|s| s.input_id == input_id && s.block == block && s.signs_id == signs_id)
            {
                slots[pos].rotated = rotated.clone();
                return;
            }
            if slots.len() >= MEMO_CAPACITY {
                slots.remove(0);
            }
            slots.push(MemoSlot {
                input_id,
                block,
                signs_id,
                _plain_keepalive: plain.clone(),
                rotated: rotated.clone(),
            });
        });
    }

    /// Looks up `(x.array_id(), block, signs_id)` in `_MEMO`; on miss, rotates `x`
    /// with `oqh_rotate` and caches the result.
    pub fn rotate_memoized(
        x: &MlxArray,
        signs: &MlxArray,
        block: i32,
        signs_id: u64,
    ) -> Result<MlxArray, MlxError> {
        let input_id = x.array_id();
        let cached = OQH_MEMO.with(|m| {
            let slots = m.borrow();
            slots
                .iter()
                .rev()
                .find(|s| s.input_id == input_id && s.block == block && s.signs_id == signs_id)
                .map(|s| s.rotated.clone())
        });
        if let Some(rot) = cached {
            OQH_MEMO_HITS.with(|c| c.set(c.get() + 1));
            return Ok(rot);
        }
        OQH_MEMO_MISSES.with(|c| c.set(c.get() + 1));
        let rot = oqh_rotate(x, signs, block)?;
        Self::memo_store(x, block, signs_id, &rot);
        Ok(rot)
    }

    /// Registers a one-shot rotated handoff tensor under `handoff_id`.
    pub fn handoff_store(
        handoff_id: u64,
        block: i32,
        signs_id: u64,
        expected_elems: usize,
        rotated: MlxArray,
    ) {
        OQH_HANDOFF.with(|h| {
            h.borrow_mut().insert(
                handoff_id,
                HandoffSlot {
                    block,
                    signs_id,
                    expected_elems,
                    rotated,
                },
            );
        });
    }

    /// Consumes a one-shot handoff tensor if `(handoff_id, block, signs_id, expected_elems)`
    /// all match. Always removes `handoff_id` on access so mismatched stale slots never linger.
    pub fn handoff_take(
        handoff_id: u64,
        block: i32,
        signs_id: u64,
        expected_elems: usize,
    ) -> Option<MlxArray> {
        OQH_HANDOFF.with(|h| {
            let slot = h.borrow_mut().remove(&handoff_id)?;
            if slot.block == block
                && slot.signs_id == signs_id
                && slot.expected_elems == expected_elems
            {
                OQH_HANDOFF_HITS.with(|c| c.set(c.get() + 1));
                Some(slot.rotated)
            } else {
                None
            }
        })
    }

    /// Runs fused `oqh_norm` (`RMSNorm + 256-block FWHT`) when eligible, returning
    /// `(plain, Some(rotated))` and memoizing `(plain, 256, signs_id) -> rotated`.
    ///
    /// Automatically skips fusion (falling back to plain `fast::rms_norm` and returning
    /// `(plain, None)`) whenever:
    /// - `is_hc_norm == true` (Qwen4 4-stream `hc_norm`)
    /// - `D % 256 != 0` or `D > 8192`
    /// - input dtype is not `BF16` or `FP16`.
    pub fn rmsnorm_had_if_eligible(
        x: &MlxArray,
        weight: &MlxArray,
        signs: &MlxArray,
        signs_id: u64,
        eps: f32,
        is_hc_norm: bool,
    ) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
        let d = x.dim(-1);
        let eligible = !is_hc_norm
            && d > 0
            && d % 256 == 0
            && d <= 8192
            && matches!(x.dtype(), Dtype::BFloat16 | Dtype::Float16)
            && signs.size() == d as usize;
        if !eligible {
            let plain = fast::rms_norm(x, Some(weight), eps)?;
            return Ok((plain, None));
        }
        let (rot, plain) = oqh_rmsnorm_had(x, weight, signs, eps)?;
        Self::memo_store(&plain, 256, signs_id, &rot);
        Ok((plain, Some(rot)))
    }

    /// Runs fused per-head 128 gated RMSNorm (`GatedNormAct::SiLU` for Qwen3.5 or
    /// `GatedNormAct::Sigmoid` for Qwen4) + block FWHT, registering the rotated output
    /// as a one-shot `_HANDOFF` under `handoff_id` and also memoizing `plain`.
    #[allow(clippy::too_many_arguments)]
    pub fn gnorm_had_with_handoff(
        x: &MlxArray,
        z: &MlxArray,
        weight: &MlxArray,
        signs: &MlxArray,
        signs_id: u64,
        eps: f32,
        block: i32,
        gate_act: GatedNormAct,
        handoff_id: u64,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let (rot, plain) = oqh_gnorm_had(x, z, weight, signs, eps, block, gate_act)?;
        Self::memo_store(&plain, block, signs_id, &rot);
        Self::handoff_store(handoff_id, block, signs_id, rot.size(), rot.clone());
        Ok((rot, plain))
    }

    /// Fused `oqh_act` on separate `(gate, up)` tensors (`limit = None` -> m0 SwiGLU;
    /// `limit = Some(l)` -> m2 clamped SwiGLU).
    pub fn act_had(
        a: &MlxArray,
        b: &MlxArray,
        signs: &MlxArray,
        block: i32,
        limit: Option<f32>,
    ) -> Result<MlxArray, MlxError> {
        oqh_act_pair_had(a, b, signs, block, limit)
    }

    /// Fused `oqh_act` on concatenated `[..., 2 * L]` `gate | up` tensor.
    pub fn act_split_had(
        ab: &MlxArray,
        signs: &MlxArray,
        block: i32,
        limit: Option<f32>,
    ) -> Result<MlxArray, MlxError> {
        oqh_act_split_had(ab, signs, block, limit)
    }

    /// Standalone `oqh_act` mode 3 (pure block FWHT rotation).
    pub fn rotate(x: &MlxArray, signs: &MlxArray, block: i32) -> Result<MlxArray, MlxError> {
        oqh_rotate(x, signs, block)
    }
}

// ============================================================================
// oQh v1: `OqhLinear` & `OqhSwitchLinear`
// ============================================================================

/// Scaling representation for an `oQh v1` rotated weight matrix.
#[derive(Debug, Clone)]
pub enum OqhScaleKind {
    /// Per-row uniform scale `w = rscale * (q - (2^bits - 1) / 2)`, `bits in {2,3,4,5,6,8}`.
    RowScale { rscale: MlxArray },
    /// Per-group affine `(oqh_scales, oqh_biases)` (typically GS128).
    GroupAffine {
        oqh_scales: MlxArray,
        oqh_biases: MlxArray,
        group_size: i32,
    },
}

/// `oQh v1` Hadamard-rotated linear projection (row-scale or group-affine GS128).
#[derive(Debug, Clone)]
pub struct OqhLinear {
    pub weight: MlxArray,
    pub scale: OqhScaleKind,
    pub oqh_signs: MlxArray,
    pub bias: Option<Box<MlxArray>>,
    pub bits: i32,
    pub block: i32,
    pub signs_id: u64,
    handoff_id: Option<NonZeroU64>,
}

impl OqhLinear {
    /// Constructs a row-scale `oQh v1` linear projection (`bits in {2, 3, 4, 5, 6, 8}`).
    pub fn from_row_scale(
        weight: MlxArray,
        rscale: MlxArray,
        oqh_signs: MlxArray,
        bias: Option<MlxArray>,
        bits: i32,
    ) -> Result<Self, MlxError> {
        if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) {
            return Err(MlxError::InvalidArg(format!(
                "OqhLinear::from_row_scale unsupported bits={bits}"
            )));
        }
        let w_shape = weight.shape();
        if w_shape.len() != 2 {
            return Err(MlxError::ShapeMismatch(format!(
                "OqhLinear weight must be 2D, got {w_shape:?}"
            )));
        }
        let in_features = w_shape[1] * 32 / bits;
        let block = infer_oqh_block(&oqh_signs, in_features)?;
        let signs_id = OqhProducerFusion::compute_signs_id(&oqh_signs)?;
        Ok(Self {
            weight,
            scale: OqhScaleKind::RowScale { rscale },
            oqh_signs,
            bias: bias.map(Box::new),
            bits,
            block,
            signs_id,
            handoff_id: None,
        })
    }

    /// Constructs a group-affine `oQh v1` linear projection (`oqh_scales`/`oqh_biases`, GS128).
    pub fn from_group_affine(
        weight: MlxArray,
        oqh_scales: MlxArray,
        oqh_biases: MlxArray,
        oqh_signs: MlxArray,
        bias: Option<MlxArray>,
        bits: i32,
        group_size: i32,
    ) -> Result<Self, MlxError> {
        if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) {
            return Err(MlxError::InvalidArg(format!(
                "OqhLinear::from_group_affine unsupported bits={bits}"
            )));
        }
        let w_shape = weight.shape();
        if w_shape.len() != 2 {
            return Err(MlxError::ShapeMismatch(format!(
                "OqhLinear weight must be 2D, got {w_shape:?}"
            )));
        }
        let in_features = oqh_scales.dim(1) * group_size;
        let block = infer_oqh_block(&oqh_signs, in_features)?;
        let signs_id = OqhProducerFusion::compute_signs_id(&oqh_signs)?;
        Ok(Self {
            weight,
            scale: OqhScaleKind::GroupAffine {
                oqh_scales,
                oqh_biases,
                group_size,
            },
            oqh_signs,
            bias: bias.map(Box::new),
            bits,
            block,
            signs_id,
            handoff_id: None,
        })
    }

    pub fn with_handoff_id(mut self, handoff_id: u64) -> Self {
        self.handoff_id = NonZeroU64::new(handoff_id);
        self
    }

    #[inline]
    pub fn handoff_id(&self) -> Option<u64> {
        self.handoff_id.map(NonZeroU64::get)
    }

    #[inline]
    pub fn in_features(&self) -> i32 {
        match &self.scale {
            OqhScaleKind::RowScale { .. } => self.weight.dim(1) * 32 / self.bits,
            OqhScaleKind::GroupAffine {
                oqh_scales,
                group_size,
                ..
            } => oqh_scales.dim(1) * *group_size,
        }
    }

    #[inline]
    pub fn out_features(&self) -> i32 {
        self.weight.dim(0)
    }

    pub fn activation_dtype(&self) -> Dtype {
        match &self.scale {
            OqhScaleKind::RowScale { rscale } => rscale.dtype(),
            OqhScaleKind::GroupAffine { oqh_scales, .. } => oqh_scales.dtype(),
        }
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.weight);
        match &self.scale {
            OqhScaleKind::RowScale { rscale } => out.push(rscale),
            OqhScaleKind::GroupAffine {
                oqh_scales,
                oqh_biases,
                ..
            } => {
                out.push(oqh_scales);
                out.push(oqh_biases);
            }
        }
        out.push(&self.oqh_signs);
        if let Some(b) = &self.bias {
            out.push(b);
        }
    }

    pub fn eval_weights(&self) -> Result<(), MlxError> {
        let mut refs = Vec::with_capacity(5);
        self.collect_eval_arrays(&mut refs);
        eval(&refs)
    }

    /// Concatenates homogeneous `OqhLinear` layers sharing `(in_features, bits, block, signs_id, scale kind)`
    /// along `axis = 0` (`out_features`).
    pub fn concat_out_features(layers: &[&OqhLinear]) -> Result<Self, MlxError> {
        if layers.is_empty() {
            return Err(MlxError::InvalidArg(
                "OqhLinear::concat_out_features requires at least one layer".into(),
            ));
        }
        let first = layers[0];
        let first_in = first.in_features();
        let has_bias = first.bias.is_some();
        for (i, l) in layers.iter().enumerate() {
            if l.in_features() != first_in
                || l.bits != first.bits
                || l.block != first.block
                || l.signs_id != first.signs_id
                || l.bias.is_some() != has_bias
            {
                return Err(MlxError::InvalidArg(format!(
                    "OqhLinear::concat_out_features incompatible layer {i}"
                )));
            }
        }
        let ws: Vec<&MlxArray> = layers.iter().map(|l| &l.weight).collect();
        let weight = ops::concatenate(&ws, 0)?;
        let bias = if has_bias {
            let bs: Vec<&MlxArray> = layers.iter().map(|l| l.bias.as_deref().unwrap()).collect();
            Some(Box::new(ops::concatenate(&bs, 0)?))
        } else {
            None
        };
        let scale = match &first.scale {
            OqhScaleKind::RowScale { .. } => {
                let mut rs = Vec::with_capacity(layers.len());
                for l in layers {
                    match &l.scale {
                        OqhScaleKind::RowScale { rscale } => rs.push(rscale),
                        OqhScaleKind::GroupAffine { .. } => {
                            return Err(MlxError::InvalidArg(
                                "OqhLinear::concat_out_features cannot mix RowScale and GroupAffine"
                                    .into(),
                            ));
                        }
                    }
                }
                OqhScaleKind::RowScale {
                    rscale: ops::concatenate(&rs, 0)?,
                }
            }
            OqhScaleKind::GroupAffine { group_size, .. } => {
                let gs0 = *group_size;
                let mut ss = Vec::with_capacity(layers.len());
                let mut bs = Vec::with_capacity(layers.len());
                for l in layers {
                    match &l.scale {
                        OqhScaleKind::GroupAffine {
                            oqh_scales,
                            oqh_biases,
                            group_size: gs,
                        } if *gs == gs0 => {
                            ss.push(oqh_scales);
                            bs.push(oqh_biases);
                        }
                        _ => {
                            return Err(MlxError::InvalidArg(
                                "OqhLinear::concat_out_features incompatible GroupAffine layers"
                                    .into(),
                            ));
                        }
                    }
                }
                OqhScaleKind::GroupAffine {
                    oqh_scales: ops::concatenate(&ss, 0)?,
                    oqh_biases: ops::concatenate(&bs, 0)?,
                    group_size: gs0,
                }
            }
        };
        Ok(Self {
            weight,
            scale,
            oqh_signs: first.oqh_signs.clone(),
            bias,
            bits: first.bits,
            block: first.block,
            signs_id: first.signs_id,
            handoff_id: first.handoff_id,
        })
    }

    /// Projects plain input `x` (auto-casts FP32 -> BF16/FP16 -> FP32, checks one-shot
    /// `_HANDOFF` and `_MEMO`, then runs rotated projection).
    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let orig_dtype = x.dtype();
        let target_dt = if matches!(orig_dtype, Dtype::BFloat16 | Dtype::Float16) {
            orig_dtype
        } else {
            let act_dt = self.activation_dtype();
            if matches!(act_dt, Dtype::BFloat16 | Dtype::Float16) {
                act_dt
            } else {
                Dtype::BFloat16
            }
        };

        // Check one-shot `_HANDOFF` first (survives reshape from producer e.g. `oqh_gnorm`)
        let x_rot = if let Some(hid) = self.handoff_id() {
            if let Some(rot) =
                OqhProducerFusion::handoff_take(hid, self.block, self.signs_id, x.size())
            {
                let mut target_shape = x.shape();
                let rot_shaped = if rot.shape() == target_shape {
                    rot
                } else {
                    if target_shape.is_empty() {
                        target_shape.push(self.in_features());
                    }
                    rot.reshape(&target_shape)?
                };
                if rot_shaped.dtype() == target_dt {
                    rot_shaped
                } else {
                    rot_shaped.astype(target_dt)?
                }
            } else {
                let x_cast = if x.dtype() == target_dt {
                    x.clone()
                } else {
                    x.astype(target_dt)?
                };
                OqhProducerFusion::rotate_memoized(
                    &x_cast,
                    &self.oqh_signs,
                    self.block,
                    self.signs_id,
                )?
            }
        } else {
            let x_cast = if x.dtype() == target_dt {
                x.clone()
            } else {
                x.astype(target_dt)?
            };
            OqhProducerFusion::rotate_memoized(
                &x_cast,
                &self.oqh_signs,
                self.block,
                self.signs_id,
            )?
        };

        let y = self.forward_rotated(&x_rot)?;
        if y.dtype() == orig_dtype {
            Ok(y)
        } else {
            y.astype(orig_dtype)
        }
    }

    /// Projects an already Hadamard-rotated activation `x_rot` (in BF16/FP16).
    pub fn forward_rotated(&self, x_rot: &MlxArray) -> Result<MlxArray, MlxError> {
        let rows = x_rot.size() / (self.in_features() as usize);
        let y = match &self.scale {
            OqhScaleKind::RowScale { rscale } => {
                let rs = if rscale.dtype() == x_rot.dtype() {
                    rscale.clone()
                } else {
                    rscale.astype(x_rot.dtype())?
                };
                if rows <= 8 {
                    oqh_qmv(x_rot, &self.weight, &rs, None, self.bits)?
                } else {
                    oqh_qmm(x_rot, &self.weight, &rs, self.bits)?
                }
            }
            OqhScaleKind::GroupAffine {
                oqh_scales,
                oqh_biases,
                group_size,
            } => {
                let x_cast;
                let x_ref = if x_rot.dtype() == oqh_scales.dtype() {
                    x_rot
                } else {
                    x_cast = x_rot.astype(oqh_scales.dtype())?;
                    &x_cast
                };
                ops::quantized_matmul(
                    x_ref,
                    &self.weight,
                    oqh_scales,
                    Some(oqh_biases),
                    true,
                    Some(*group_size),
                    Some(self.bits),
                    "affine",
                )?
            }
        };
        match &self.bias {
            Some(b) => {
                if b.dtype() == y.dtype() {
                    y.add(b)
                } else {
                    y.add(&b.astype(y.dtype())?)
                }
            }
            None => Ok(y),
        }
    }

    /// Dequantizes back into the plain input basis `[out_features, in_features]`.
    pub fn dequantize(&self) -> Result<MlxArray, MlxError> {
        let dt = self.activation_dtype();
        match &self.scale {
            OqhScaleKind::RowScale { rscale } => oqh_dequantize_row_scale(
                &self.weight,
                rscale,
                &self.oqh_signs,
                self.block,
                self.bits,
                dt,
            ),
            OqhScaleKind::GroupAffine {
                oqh_scales,
                oqh_biases,
                group_size,
            } => oqh_dequantize_group_affine(
                &self.weight,
                oqh_scales,
                oqh_biases,
                &self.oqh_signs,
                self.block,
                *group_size,
                self.bits,
                dt,
            ),
        }
    }

    /// Dequantizes into the **rotated** basis `[out_features, in_features]` (without inverse FWHT).
    pub fn dequantize_rotated(&self) -> Result<MlxArray, MlxError> {
        let dt = self.activation_dtype();
        match &self.scale {
            OqhScaleKind::RowScale { rscale } => {
                oqh_dequantize_row_scale_rotated(&self.weight, rscale, self.bits, dt)
            }
            OqhScaleKind::GroupAffine {
                oqh_scales,
                oqh_biases,
                group_size,
            } => oqh_dequantize_group_affine_rotated(
                &self.weight,
                oqh_scales,
                oqh_biases,
                *group_size,
                self.bits,
                dt,
            ),
        }
    }

    /// Dequantizes a row chunk `[start..end]` into the **rotated** basis (used by
    /// `CoarseDraftHead::build` in 16,384-row chunks to keep peak RAM bounded).
    pub fn dequantize_rotated_rows(
        &self,
        start: i32,
        end: i32,
        out_dtype: Dtype,
    ) -> Result<MlxArray, MlxError> {
        let w_chunk = self.weight.slice_axis(0, start, end)?;
        match &self.scale {
            OqhScaleKind::RowScale { rscale } => {
                let rs_chunk = rscale.slice_axis(0, start, end)?;
                oqh_dequantize_row_scale_rotated(&w_chunk, &rs_chunk, self.bits, out_dtype)
            }
            OqhScaleKind::GroupAffine {
                oqh_scales,
                oqh_biases,
                group_size,
            } => {
                let s_chunk = oqh_scales.slice_axis(0, start, end)?;
                let b_chunk = oqh_biases.slice_axis(0, start, end)?;
                oqh_dequantize_group_affine_rotated(
                    &w_chunk,
                    &s_chunk,
                    &b_chunk,
                    *group_size,
                    self.bits,
                    out_dtype,
                )
            }
        }
    }

    /// Rescores gathered candidate rows `row_indices [k]` against a pre-rotated hidden vector
    /// `x_rot [1, in_features]` directly in the rotated basis using native `oqh_qmv` or
    /// `ops::quantized_matmul` (without dequantizing the full matrix).
    pub fn rescore_rotated_rows(
        &self,
        x_rot: &MlxArray,
        row_indices: &MlxArray,
    ) -> Result<MlxArray, MlxError> {
        let w_sub = ops::take_axis(&self.weight, row_indices, 0)?;
        let y = match &self.scale {
            OqhScaleKind::RowScale { rscale } => {
                let rs_sub = ops::take_axis(rscale, row_indices, 0)?;
                let rs_cast = if rs_sub.dtype() == x_rot.dtype() {
                    rs_sub
                } else {
                    rs_sub.astype(x_rot.dtype())?
                };
                oqh_qmv(x_rot, &w_sub, &rs_cast, None, self.bits)?
            }
            OqhScaleKind::GroupAffine {
                oqh_scales,
                oqh_biases,
                group_size,
            } => {
                let x_cast;
                let x_ref = if x_rot.dtype() == oqh_scales.dtype() {
                    x_rot
                } else {
                    x_cast = x_rot.astype(oqh_scales.dtype())?;
                    &x_cast
                };
                let s_sub = ops::take_axis(oqh_scales, row_indices, 0)?;
                let b_sub = ops::take_axis(oqh_biases, row_indices, 0)?;
                ops::quantized_matmul(
                    x_ref,
                    &w_sub,
                    &s_sub,
                    Some(&b_sub),
                    true,
                    Some(*group_size),
                    Some(self.bits),
                    "affine",
                )?
            }
        };
        match &self.bias {
            Some(b) => {
                let b_sub = ops::take_axis(b, row_indices, 0)?;
                if b_sub.dtype() == y.dtype() {
                    y.add(&b_sub)
                } else {
                    y.add(&b_sub.astype(y.dtype())?)
                }
            }
            None => Ok(y),
        }
    }
}

/// `oQh v1` stacked per-expert linear projection (`[E, N, packed_K]`) supporting
/// row-scale and group-affine GS128 experts with memoized input rotation.
#[derive(Debug, Clone)]
pub struct OqhSwitchLinear {
    pub weight: MlxArray,
    pub scale: OqhScaleKind,
    pub oqh_signs: MlxArray,
    pub bits: i32,
    pub block: i32,
    pub num_experts: i32,
    pub in_features: i32,
    pub out_features: i32,
    pub signs_id: u64,
}

impl OqhSwitchLinear {
    pub fn from_row_scale(
        weight: MlxArray,
        rscale: MlxArray,
        oqh_signs: MlxArray,
        bits: i32,
    ) -> Result<Self, MlxError> {
        let w_shape = weight.shape();
        if w_shape.len() != 3 {
            return Err(MlxError::ShapeMismatch(format!(
                "OqhSwitchLinear weight must be 3D [E, N, packed_K], got {w_shape:?}"
            )));
        }
        let num_experts = w_shape[0];
        let out_features = w_shape[1];
        let in_features = w_shape[2] * 32 / bits;
        let block = infer_oqh_block(&oqh_signs, in_features)?;
        let signs_id = OqhProducerFusion::compute_signs_id(&oqh_signs)?;
        Ok(Self {
            weight,
            scale: OqhScaleKind::RowScale { rscale },
            oqh_signs,
            bits,
            block,
            num_experts,
            in_features,
            out_features,
            signs_id,
        })
    }

    pub fn from_group_affine(
        weight: MlxArray,
        oqh_scales: MlxArray,
        oqh_biases: MlxArray,
        oqh_signs: MlxArray,
        bits: i32,
        group_size: i32,
    ) -> Result<Self, MlxError> {
        let w_shape = weight.shape();
        if w_shape.len() != 3 {
            return Err(MlxError::ShapeMismatch(format!(
                "OqhSwitchLinear weight must be 3D [E, N, packed_K], got {w_shape:?}"
            )));
        }
        let num_experts = w_shape[0];
        let out_features = w_shape[1];
        let in_features = oqh_scales.dim(2) * group_size;
        let block = infer_oqh_block(&oqh_signs, in_features)?;
        let signs_id = OqhProducerFusion::compute_signs_id(&oqh_signs)?;
        Ok(Self {
            weight,
            scale: OqhScaleKind::GroupAffine {
                oqh_scales,
                oqh_biases,
                group_size,
            },
            oqh_signs,
            bits,
            block,
            num_experts,
            in_features,
            out_features,
            signs_id,
        })
    }

    pub fn activation_dtype(&self) -> Dtype {
        match &self.scale {
            OqhScaleKind::RowScale { rscale } => rscale.dtype(),
            OqhScaleKind::GroupAffine { oqh_scales, .. } => oqh_scales.dtype(),
        }
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.weight);
        match &self.scale {
            OqhScaleKind::RowScale { rscale } => out.push(rscale),
            OqhScaleKind::GroupAffine {
                oqh_scales,
                oqh_biases,
                ..
            } => {
                out.push(oqh_scales);
                out.push(oqh_biases);
            }
        }
        out.push(&self.oqh_signs);
    }

    /// Applies routed expert projection to `x` indexed by `indices`.
    pub fn apply(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        sorted_indices: bool,
    ) -> Result<MlxArray, MlxError> {
        let orig_dtype = x.dtype();
        let target_dt = if matches!(orig_dtype, Dtype::BFloat16 | Dtype::Float16) {
            orig_dtype
        } else {
            let act_dt = self.activation_dtype();
            if matches!(act_dt, Dtype::BFloat16 | Dtype::Float16) {
                act_dt
            } else {
                Dtype::BFloat16
            }
        };
        let x_cast = if x.dtype() == target_dt {
            x.clone()
        } else {
            x.astype(target_dt)?
        };
        let x_rot =
            OqhProducerFusion::rotate_memoized(&x_cast, &self.oqh_signs, self.block, self.signs_id)?;

        let x_rows = x_rot.size() / (self.in_features as usize);
        let n_idx = indices.size();
        let out = match &self.scale {
            OqhScaleKind::RowScale { rscale } => {
                let rs = if rscale.dtype() == target_dt {
                    rscale.clone()
                } else {
                    rscale.astype(target_dt)?
                };
                // Fast native gather_qmv when x has 1 shared row or 1:1 rows per route index
                if (x_rows == 1 || x_rows == n_idx) && n_idx <= 64 {
                    let y = oqh_gather_qmv(&x_rot, &self.weight, &rs, indices, None, self.bits)?;
                    // Preserve SwitchGlu expected inner unit axis if `x` has rank == indices.ndim + 2
                    if x.ndim() == indices.ndim() + 2 && x.dim(-2) == 1 {
                        let mut sh = indices.shape();
                        sh.push(1);
                        sh.push(self.out_features);
                        y.reshape(&sh)?
                    } else {
                        y
                    }
                } else {
                    oqh_gather_qmm(
                        &x_rot,
                        &self.weight,
                        &rs,
                        indices,
                        self.bits,
                        sorted_indices,
                    )?
                }
            }
            OqhScaleKind::GroupAffine {
                oqh_scales,
                oqh_biases,
                group_size,
            } => {
                let x_cast;
                let x_ref = if x_rot.dtype() == oqh_scales.dtype() {
                    &x_rot
                } else {
                    x_cast = x_rot.astype(oqh_scales.dtype())?;
                    &x_cast
                };
                ops::gather_qmm(
                    x_ref,
                    &self.weight,
                    oqh_scales,
                    Some(oqh_biases),
                    None,
                    Some(indices),
                    true,
                    Some(*group_size),
                    Some(self.bits),
                    "affine",
                    sorted_indices,
                )?
            }
        };
        if out.dtype() == orig_dtype {
            Ok(out)
        } else {
            out.astype(orig_dtype)
        }
    }

    /// Single-launch paired `gate | up` gather QMV when both `self` and `other` are
    /// compatible row-scale `OqhSwitchLinear` projections sharing `bits` and `signs_id`.
    pub fn apply_pair(
        &self,
        other: &OqhSwitchLinear,
        x: &MlxArray,
        indices: &MlxArray,
        sorted_indices: bool,
    ) -> Result<MlxArray, MlxError> {
        let orig_dtype = x.dtype();
        let target_dt = if matches!(orig_dtype, Dtype::BFloat16 | Dtype::Float16) {
            orig_dtype
        } else {
            Dtype::BFloat16
        };
        let x_cast = if x.dtype() == target_dt {
            x.clone()
        } else {
            x.astype(target_dt)?
        };
        let x_rot =
            OqhProducerFusion::rotate_memoized(&x_cast, &self.oqh_signs, self.block, self.signs_id)?;
        let x_rows = x_rot.size() / (self.in_features as usize);
        let n_idx = indices.size();

        if self.bits == other.bits
            && self.signs_id == other.signs_id
            && self.out_features == other.out_features
            && self.out_features % 4 == 0
            && (x_rows == 1 || x_rows == n_idx)
            && n_idx <= 64
            && let (
                OqhScaleKind::RowScale { rscale: rs_a },
                OqhScaleKind::RowScale { rscale: rs_b },
            ) = (&self.scale, &other.scale)
        {
            let rs_a_c = if rs_a.dtype() == target_dt {
                rs_a.clone()
            } else {
                rs_a.astype(target_dt)?
            };
            let rs_b_c = if rs_b.dtype() == target_dt {
                rs_b.clone()
            } else {
                rs_b.astype(target_dt)?
            };
            let y = oqh_gather_qmv(
                &x_rot,
                &self.weight,
                &rs_a_c,
                indices,
                Some((&other.weight, &rs_b_c)),
                self.bits,
            )?;
            let y = if x.ndim() == indices.ndim() + 2 && x.dim(-2) == 1 {
                let mut sh = indices.shape();
                sh.push(1);
                sh.push(2 * self.out_features);
                y.reshape(&sh)?
            } else {
                y
            };
            return if y.dtype() == orig_dtype {
                Ok(y)
            } else {
                y.astype(orig_dtype)
            };
        }
        let a = self.apply(x, indices, sorted_indices)?;
        let b = other.apply(x, indices, sorted_indices)?;
        ops::concatenate(&[&a, &b], -1)
    }
}

fn infer_oqh_block(signs: &MlxArray, in_features: i32) -> Result<i32, MlxError> {
    let sh = signs.shape();
    let total = signs.size() as i32;
    if total != in_features {
        return Err(MlxError::ShapeMismatch(format!(
            "oqh_signs total elements ({total}) != in_features ({in_features})"
        )));
    }
    let blk = if sh.len() >= 2 {
        *sh.last().unwrap()
    } else if in_features % 256 == 0 {
        256
    } else {
        128
    };
    if blk != 128 && blk != 256 {
        return Err(MlxError::InvalidArg(format!(
            "oqh_signs block must be 128 or 256, got {blk} from shape {sh:?}"
        )));
    }
    Ok(blk)
}

// ============================================================================
// oQh v2: FITQ 16x16 Trellis Linear, MoE, and Standalone/Folded Experts
// ============================================================================

#[derive(Debug, Clone)]
struct TrellisLinearRuntime {
    /// Precomputed `tq_rscale / sqrt(rot_in * 128)` for decode GEMV.
    rs_decode: MlxArray,
    /// Precomputed `tq_rscale / sqrt(128)` for prefill GEMM & dequant.
    rs_prefill: MlxArray,
    isign_flat: MlxArray,
    osign_flat: MlxArray,
}

/// `oQh v2` FITQ 16x16 Trellis dense linear projection (`T2..T6`).
#[derive(Debug, Clone)]
pub struct TrellisLinear {
    pub tq_words: MlxArray,
    pub tq_rscale: MlxArray,
    pub tq_isign: MlxArray,
    pub tq_osign: MlxArray,
    rt: Box<TrellisLinearRuntime>,
    code: TrellisCode,
    in_features: i32,
    out_features: i32,
    rot_in: i32,
}

impl TrellisLinear {
    /// Constructs a [`TrellisLinear`] from safetensors tensors:
    /// - `tq_words`: `[N, K * W / 256]` `UInt32` (repacked FITQ tile words)
    /// - `tq_rscale`: `[N]` `Float32` (with FITQ `UNIT[code]` ALREADY folded in)
    /// - `tq_isign`: `[K / rot_in, rot_in / 32]` (or `[K / 32]`) `UInt32`
    /// - `tq_osign`: `[N / 128, 4]` (or `[N / 32]`) `UInt32`
    pub fn from_parts(
        tq_words: MlxArray,
        tq_rscale: MlxArray,
        tq_isign: MlxArray,
        tq_osign: MlxArray,
    ) -> Result<Self, MlxError> {
        let w_shape = tq_words.shape();
        if w_shape.len() != 2 || tq_words.dtype() != Dtype::UInt32 {
            return Err(MlxError::ShapeMismatch(format!(
                "TrellisLinear tq_words must be 2D UInt32, got {w_shape:?} {:?}",
                tq_words.dtype()
            )));
        }
        let out_features = w_shape[0];
        let cols = w_shape[1];
        let in_features = (tq_isign.size() * 32) as i32;
        if out_features <= 0 || out_features % 128 != 0 || in_features <= 0 || in_features % 128 != 0
        {
            return Err(MlxError::ShapeMismatch(format!(
                "TrellisLinear requires N%128==0 and K%128==0, got [{out_features}, {in_features}]"
            )));
        }
        if tq_rscale.size() != out_features as usize || tq_osign.size() * 32 != out_features as usize
        {
            return Err(MlxError::ShapeMismatch(format!(
                "TrellisLinear rscale/osign size mismatch for N={out_features}"
            )));
        }
        if tq_osign.ndim() == 2 && tq_osign.dim(1) != 4 {
            return Err(MlxError::ShapeMismatch(format!(
                "TrellisLinear 2D tq_osign must have dim(1) == 4, got {:?}",
                tq_osign.shape()
            )));
        }
        if tq_osign.ndim() != 1 && tq_osign.ndim() != 2 {
            return Err(MlxError::ShapeMismatch(format!(
                "TrellisLinear tq_osign must be 1D or 2D, got {:?}",
                tq_osign.shape()
            )));
        }
        let rot_in = match tq_isign.ndim() {
            2 => {
                let r = tq_isign.dim(1) * 32;
                if !(128..=4096).contains(&r)
                    || !(r as u32).is_power_of_two()
                    || in_features % r != 0
                {
                    return Err(MlxError::ShapeMismatch(format!(
                        "TrellisLinear invalid 2D tq_isign rot_in={r} for K={in_features} (shape {:?})",
                        tq_isign.shape()
                    )));
                }
                r
            }
            1 => trellis_rot_in_for(in_features),
            other => {
                return Err(MlxError::ShapeMismatch(format!(
                    "TrellisLinear tq_isign must be 1D or 2D, got {other}D {:?}",
                    tq_isign.shape()
                )));
            }
        };
        let code = TrellisCode::from_repacked_cols(in_features, cols)?;
        let rs_f32 = tq_rscale.reshape(&[out_features])?.astype(Dtype::Float32)?;
        let inv_sqrt_out = 1.0f32 / (TRELLIS_ROT_OUT as f32).sqrt();
        let inv_sqrt_in = 1.0f32 / (rot_in as f32).sqrt();
        let rs_prefill = rs_f32
            .mul(&MlxArray::from_f32(inv_sqrt_out))?
            .contiguous()?;
        let rs_decode = rs_f32
            .mul(&MlxArray::from_f32(inv_sqrt_out * inv_sqrt_in))?
            .contiguous()?;
        let tq_words = tq_words.contiguous()?;
        let isign_flat = tq_isign.reshape(&[-1])?.contiguous()?;
        let osign_flat = tq_osign.reshape(&[-1])?.contiguous()?;

        Ok(Self {
            tq_words,
            tq_rscale: rs_f32,
            tq_isign,
            tq_osign,
            rt: Box::new(TrellisLinearRuntime {
                rs_decode,
                rs_prefill,
                isign_flat,
                osign_flat,
            }),
            code,
            in_features,
            out_features,
            rot_in,
        })
    }

    #[inline]
    pub fn code(&self) -> TrellisCode {
        self.code
    }

    #[inline]
    pub fn rot_in(&self) -> i32 {
        self.rot_in
    }

    #[inline]
    pub fn in_features(&self) -> i32 {
        self.in_features
    }

    #[inline]
    pub fn out_features(&self) -> i32 {
        self.out_features
    }

    #[inline]
    pub fn activation_dtype(&self) -> Dtype {
        Dtype::BFloat16
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.tq_words);
        out.push(&self.tq_rscale);
        out.push(&self.tq_isign);
        out.push(&self.tq_osign);
        out.push(&self.rt.rs_decode);
        out.push(&self.rt.rs_prefill);
        out.push(&self.rt.isign_flat);
        out.push(&self.rt.osign_flat);
    }

    pub fn eval_weights(&self) -> Result<(), MlxError> {
        let mut refs = Vec::with_capacity(8);
        self.collect_eval_arrays(&mut refs);
        eval(&refs)
    }

    /// Concatenates homogeneous `TrellisLinear` layers sharing `(code, in_features, tq_isign)`
    /// along `axis = 0` (`out_features`).
    pub fn concat_out_features(layers: &[&TrellisLinear]) -> Result<Self, MlxError> {
        if layers.is_empty() {
            return Err(MlxError::InvalidArg(
                "TrellisLinear::concat_out_features requires at least one layer".into(),
            ));
        }
        let first = layers[0];
        let mut isign_refs: Vec<&MlxArray> = Vec::with_capacity(layers.len());
        for (i, l) in layers.iter().enumerate() {
            if l.code != first.code || l.in_features != first.in_features || l.rot_in != first.rot_in
            {
                return Err(MlxError::InvalidArg(format!(
                    "TrellisLinear::concat_out_features incompatible layer {i} (code/K/rot_in mismatch)"
                )));
            }
            isign_refs.push(&l.rt.isign_flat);
        }
        eval(&isign_refs)?;
        let first_isign = first.rt.isign_flat.to_vec_u32()?;
        for (i, l) in layers.iter().enumerate().skip(1) {
            if l.rt.isign_flat.to_vec_u32()? != first_isign {
                return Err(MlxError::InvalidArg(format!(
                    "TrellisLinear::concat_out_features layer {i} has different tq_isign"
                )));
            }
        }
        let ws: Vec<&MlxArray> = layers.iter().map(|l| &l.tq_words).collect();
        let rs: Vec<&MlxArray> = layers.iter().map(|l| &l.tq_rscale).collect();
        let os_flat: Vec<&MlxArray> = layers.iter().map(|l| &l.rt.osign_flat).collect();
        let total_out: i32 = layers.iter().map(|l| l.out_features).sum();
        let tq_words = ops::concatenate(&ws, 0)?;
        let tq_rscale = ops::concatenate(&rs, 0)?;
        let tq_osign = ops::concatenate(&os_flat, 0)?.reshape(&[total_out / 128, 4])?;
        Self::from_parts(tq_words, tq_rscale, first.tq_isign.clone(), tq_osign)
    }

    /// Dequantizes the Trellis weight back into `[out_features, in_features]` BF16.
    pub fn dequantize_bf16(&self) -> Result<MlxArray, MlxError> {
        trellis_dequant(
            &self.tq_words,
            &self.rt.rs_prefill,
            &self.rt.isign_flat,
            &self.rt.osign_flat,
            self.code,
            self.out_features,
            self.in_features,
            self.rot_in,
        )
    }

    /// Projects `x [..., in_features]` -> `[..., out_features]`.
    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let orig_shape = x.shape();
        if orig_shape.is_empty() || *orig_shape.last().unwrap() != self.in_features {
            return Err(MlxError::ShapeMismatch(format!(
                "TrellisLinear::forward expected last dim {}, got {orig_shape:?}",
                self.in_features
            )));
        }
        let orig_dtype = x.dtype();
        let x_bf = if orig_dtype == Dtype::BFloat16 {
            x.clone()
        } else {
            x.astype(Dtype::BFloat16)?
        };
        let m = (x_bf.size() / (self.in_features as usize)) as i32;
        if m == 0 {
            let mut out_sh = orig_shape;
            *out_sh.last_mut().unwrap() = self.out_features;
            return MlxArray::zeros(&out_sh, orig_dtype);
        }

        let y_bf = if m <= TRELLIS_DECODE_MAX_M
            && (self.in_features % 512 == 0 || self.in_features <= 2560)
            && !(self.in_features % 512 == 0 && self.rot_in < 512)
        {
            trellis_dense_gemv(
                &self.tq_words,
                &x_bf,
                &self.rt.isign_flat,
                &self.rt.osign_flat,
                &self.rt.rs_decode,
                self.code,
                self.out_features,
                self.in_features,
                self.rot_in,
            )?
        } else {
            let x_2d = x_bf.reshape(&[m, self.in_features])?;
            let pad_m = ((m + 31) / 32) * 32;
            let (xr, xsum) = trellis_rotate(&x_2d, &self.rt.isign_flat, self.rot_in, pad_m)?;
            let y_2d = trellis_dense_gemm(
                &self.tq_words,
                &xr,
                &xsum,
                &self.rt.rs_prefill,
                &self.rt.osign_flat,
                self.code,
                m,
                self.out_features,
                self.in_features,
                self.rot_in,
            )?;
            let mut out_sh = orig_shape;
            *out_sh.last_mut().unwrap() = self.out_features;
            y_2d.reshape(&out_sh)?
        };

        if orig_dtype == Dtype::BFloat16 {
            Ok(y_bf)
        } else {
            y_bf.astype(orig_dtype)
        }
    }
}

/// Stacked `[E, N, K]` Trellis expert projection bank.
///
/// Exact expert axis convention:
/// - `gate_up` uses shared 2D `tq_isign` (`[K / rot_in, rot_in / 32]`)
/// - `down` uses per-expert 3D `tq_isign` (`[E, K / rot_in, rot_in / 32]`).
#[derive(Debug, Clone)]
pub struct TrellisExpertStack {
    pub tq_words: MlxArray,
    pub tq_rscale: MlxArray,
    pub tq_isign: MlxArray,
    pub tq_osign: MlxArray,
    pub shared_isign: bool,
    pub code: TrellisCode,
    pub num_experts: i32,
    pub out_features: i32,
    pub in_features: i32,
    pub rot_in: i32,
}

impl TrellisExpertStack {
    pub fn from_parts(
        tq_words: MlxArray,
        tq_rscale: MlxArray,
        tq_isign: MlxArray,
        tq_osign: MlxArray,
        shared_isign: bool,
    ) -> Result<Self, MlxError> {
        let w_shape = tq_words.shape();
        if w_shape.len() != 3 || tq_words.dtype() != Dtype::UInt32 {
            return Err(MlxError::ShapeMismatch(format!(
                "TrellisExpertStack tq_words must be 3D UInt32 [E, N, cols], got {w_shape:?} {:?}",
                tq_words.dtype()
            )));
        }
        let num_experts = w_shape[0];
        let out_features = w_shape[1];
        let cols = w_shape[2];

        let (in_features, rot_in) = if shared_isign {
            match tq_isign.ndim() {
                2 => {
                    let r = tq_isign.dim(1) * 32;
                    let k = (tq_isign.size() * 32) as i32;
                    (k, r)
                }
                1 => {
                    let k = (tq_isign.size() * 32) as i32;
                    (k, trellis_rot_in_for(k))
                }
                _ => {
                    return Err(MlxError::ShapeMismatch(format!(
                        "shared gate_up tq_isign must be 2D [K/rot, rot/32], got {:?}",
                        tq_isign.shape()
                    )));
                }
            }
        } else {
            let ish = tq_isign.shape();
            if (ish.len() != 3 && ish.len() != 2) || ish[0] != num_experts {
                return Err(MlxError::ShapeMismatch(format!(
                    "per-expert down tq_isign must have leading expert axis {num_experts}, got {ish:?}"
                )));
            }
            let k = ((tq_isign.size() / (num_experts as usize)) * 32) as i32;
            let r = if ish.len() == 3 {
                ish[2] * 32
            } else {
                trellis_rot_in_for(k)
            };
            (k, r)
        };

        if num_experts <= 0
            || num_experts >= 1024
            || out_features <= 0
            || out_features % 128 != 0
            || in_features <= 0
            || in_features % 128 != 0
            || !(128..=4096).contains(&rot_in)
            || !(rot_in as u32).is_power_of_two()
            || in_features % rot_in != 0
        {
            return Err(MlxError::ShapeMismatch(format!(
                "TrellisExpertStack invalid shape E={num_experts} N={out_features} K={in_features} rot_in={rot_in}"
            )));
        }

        let code = TrellisCode::from_repacked_cols(in_features, cols)?;
        let tq_words = tq_words.contiguous()?;
        let tq_rscale = tq_rscale
            .reshape(&[num_experts, out_features])?
            .astype(Dtype::Float32)?
            .contiguous()?;
        let tq_osign = tq_osign.contiguous()?;
        let tq_isign = tq_isign.contiguous()?;

        Ok(Self {
            tq_words,
            tq_rscale,
            tq_isign,
            tq_osign,
            shared_isign,
            code,
            num_experts,
            out_features,
            in_features,
            rot_in,
        })
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.tq_words);
        out.push(&self.tq_rscale);
        out.push(&self.tq_isign);
        out.push(&self.tq_osign);
    }
}

/// Shared expert specification for [`TrellisMoeBlock`].
#[derive(Debug, Clone)]
pub(crate) struct TrellisSharedBundle {
    pub gate_up_words: MlxArray,
    pub gate_up_rscale: MlxArray,
    pub gate_up_isign: MlxArray,
    pub gate_up_osign: MlxArray,
    pub down_words: MlxArray,
    pub down_rscale: MlxArray,
    pub down_osign: MlxArray,
    pub down_isign: MlxArray,
    pub gate_weight: MlxArray,
    pub shared_code: TrellisCode,
}

/// Core fused Trellis MoE execution block (decode `M <= 64` + prefill `M > 64`),
/// owning full expert word banks AND verified zero-copy 1-expert views (`v_gu`, `v_dn`)
/// to bypass MLX's 50 MiB command buffer auto-flush cap.
#[derive(Debug, Clone)]
pub(crate) struct TrellisMoeBlock {
    /// Owns full `[E, 2*I, cols]` bank so `v_gu` stays valid.
    _full_gu_words: MlxArray,
    /// Owns full `[E, H, cols]` bank so `v_dn` stays valid.
    _full_dn_words: MlxArray,
    /// Verified zero-copy 1-expert view `full_gu_words[0:1]`.
    v_gu: MlxArray,
    /// Verified zero-copy 1-expert view `full_dn_words[0:1]`.
    v_dn: MlxArray,
    wsh_gu: MlxArray,
    wsh_dn: MlxArray,
    gw: MlxArray,
    // Decode concatenated scales & signs (routed + optional shared)
    rs_gu_dec: MlxArray,
    rs_dn_dec: MlxArray,
    osd_gu: MlxArray,
    osd_dn: MlxArray,
    isg_flat: MlxArray,
    isd_dn: MlxArray,
    // Prefill separate routed & shared scales / signs
    prs_gu: MlxArray,
    prs_dn: MlxArray,
    prssh_gu: MlxArray,
    prssh_dn: MlxArray,
    os_gu_flat: MlxArray,
    os_dn_flat: MlxArray,
    ossh_gu_flat: MlxArray,
    ossh_dn_flat: MlxArray,
    code: TrellisCode,
    shared_code: TrellisCode,
    activation: TrellisActivation,
    hidden: i32,
    inter: i32,
    num_experts: i32,
    top_k: i32,
    has_shared: bool,
    rot_gu: i32,
    rot_dn: i32,
}

impl TrellisMoeBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        routed_gu: &TrellisExpertStack,
        routed_dn: &TrellisExpertStack,
        shared: Option<TrellisSharedBundle>,
        top_k: i32,
        activation: TrellisActivation,
    ) -> Result<Self, MlxError> {
        let num_experts = routed_gu.num_experts;
        let hidden = routed_gu.in_features;
        let inter = routed_dn.in_features;
        if routed_gu.out_features != 2 * inter
            || routed_dn.out_features != hidden
            || routed_dn.num_experts != num_experts
        {
            return Err(MlxError::ShapeMismatch(format!(
                "TrellisMoeBlock dimension mismatch: gu=[{},{},{}], dn=[{},{},{}]",
                routed_gu.num_experts,
                routed_gu.out_features,
                routed_gu.in_features,
                routed_dn.num_experts,
                routed_dn.out_features,
                routed_dn.in_features
            )));
        }
        if routed_gu.code != routed_dn.code {
            return Err(MlxError::InvalidArg(format!(
                "TrellisMoeBlock requires matching routed gate_up ({:?}) and down ({:?}) codes",
                routed_gu.code, routed_dn.code
            )));
        }
        if !routed_gu.shared_isign || routed_dn.shared_isign {
            return Err(MlxError::InvalidArg(
                "TrellisMoeBlock requires 2D shared gate_up.tq_isign and 3D per-expert down.tq_isign"
                    .into(),
            ));
        }
        let code = routed_gu.code;
        let rot_gu = routed_gu.rot_in;
        let rot_dn = routed_dn.rot_in;

        let full_gu_words = routed_gu.tq_words.contiguous()?;
        let full_dn_words = routed_dn.tq_words.contiguous()?;
        eval(&[&full_gu_words, &full_dn_words])?;
        let v_gu = make_one_expert_view(&full_gu_words)?;
        let v_dn = make_one_expert_view(&full_dn_words)?;

        let inv_sqrt_out = 1.0f32 / (TRELLIS_ROT_OUT as f32).sqrt();
        let inv_sqrt_gu = inv_sqrt_out / (rot_gu as f32).sqrt();
        let inv_sqrt_dn = inv_sqrt_out / (rot_dn as f32).sqrt();

        let os_gu_flat = routed_gu
            .tq_osign
            .reshape(&[num_experts, (2 * inter) / 32])?
            .contiguous()?;
        let os_dn_flat = routed_dn
            .tq_osign
            .reshape(&[num_experts, hidden / 32])?
            .contiguous()?;
        let isg_flat = routed_gu.tq_isign.reshape(&[-1])?.contiguous()?;
        let is_dn_flat = routed_dn
            .tq_isign
            .reshape(&[num_experts, inter / 32])?
            .contiguous()?;

        let prs_gu = routed_gu
            .tq_rscale
            .mul(&MlxArray::from_f32(inv_sqrt_out))?
            .contiguous()?;
        let prs_dn = routed_dn
            .tq_rscale
            .mul(&MlxArray::from_f32(inv_sqrt_out))?
            .contiguous()?;

        let mut rs_gu_parts: Vec<MlxArray> = vec![routed_gu.tq_rscale.reshape(&[-1])?];
        let mut rs_dn_parts: Vec<MlxArray> = vec![routed_dn.tq_rscale.reshape(&[-1])?];
        let mut osd_gu_parts: Vec<MlxArray> = vec![os_gu_flat.reshape(&[-1])?];
        let mut osd_dn_parts: Vec<MlxArray> = vec![os_dn_flat.reshape(&[-1])?];
        let mut isd_dn_parts: Vec<MlxArray> = vec![is_dn_flat.reshape(&[-1])?];

        let (has_shared, shared_code, wsh_gu, wsh_dn, ossh_gu_flat, ossh_dn_flat, gw, prssh_gu, prssh_dn) =
            if let Some(sh) = shared {
                let sh_gu_cols = hidden * sh.shared_code.words_per_tile() / 256;
                let sh_dn_cols = inter * sh.shared_code.words_per_tile() / 256;
                if sh.gate_up_words.shape() != [2 * inter, sh_gu_cols]
                    || sh.down_words.shape() != [hidden, sh_dn_cols]
                {
                    return Err(MlxError::ShapeMismatch(format!(
                        "TrellisMoeBlock shared expert shape mismatch: gu={:?} (expected [{}, {}]), dn={:?} (expected [{}, {}])",
                        sh.gate_up_words.shape(),
                        2 * inter,
                        sh_gu_cols,
                        sh.down_words.shape(),
                        hidden,
                        sh_dn_cols
                    )));
                }
                if sh.gate_up_rscale.size() != (2 * inter) as usize
                    || sh.gate_up_osign.size() * 32 != (2 * inter) as usize
                    || sh.down_rscale.size() != hidden as usize
                    || sh.down_osign.size() * 32 != hidden as usize
                    || sh.down_isign.size() * 32 != inter as usize
                    || sh.gate_weight.size() != hidden as usize
                {
                    return Err(MlxError::ShapeMismatch(format!(
                        "TrellisMoeBlock shared expert auxiliary tensor size mismatch (hidden={hidden}, inter={inter}, gw={})",
                        sh.gate_weight.size()
                    )));
                }
                let sh_isg_flat = sh.gate_up_isign.reshape(&[-1])?.contiguous()?;
                if sh_isg_flat.size() != isg_flat.size() {
                    return Err(MlxError::ShapeMismatch(format!(
                        "TrellisMoeBlock shared gate_up tq_isign size {} != routed {}",
                        sh_isg_flat.size(),
                        isg_flat.size()
                    )));
                }
                if sh.gate_up_isign.ndim() == 2 && sh.gate_up_isign.dim(1) * 32 != rot_gu {
                    return Err(MlxError::ShapeMismatch(format!(
                        "TrellisMoeBlock shared gate_up rot_in {} != routed rot_gu {rot_gu}",
                        sh.gate_up_isign.dim(1) * 32
                    )));
                }
                if sh.down_isign.ndim() == 2 && sh.down_isign.dim(1) * 32 != rot_dn {
                    return Err(MlxError::ShapeMismatch(format!(
                        "TrellisMoeBlock shared down rot_in {} != routed rot_dn {rot_dn}",
                        sh.down_isign.dim(1) * 32
                    )));
                }
                eval(&[&sh_isg_flat, &isg_flat])?;
                if sh_isg_flat.to_vec_u32()? != isg_flat.to_vec_u32()? {
                    return Err(MlxError::InvalidArg(
                        "TrellisMoeBlock shared_gu.tq_isign does not match routed_gu.tq_isign"
                            .into(),
                    ));
                }

                let wsh_gu = sh.gate_up_words.contiguous()?;
                let wsh_dn = sh.down_words.contiguous()?;
                let ossh_gu = sh.gate_up_osign.reshape(&[-1])?.contiguous()?;
                let ossh_dn = sh.down_osign.reshape(&[-1])?.contiguous()?;
                let issh_dn = sh.down_isign.reshape(&[-1])?.contiguous()?;
                let sh_gu_rs = sh.gate_up_rscale.reshape(&[-1])?.astype(Dtype::Float32)?;
                let sh_dn_rs = sh.down_rscale.reshape(&[-1])?.astype(Dtype::Float32)?;
                let gw = sh
                    .gate_weight
                    .reshape(&[hidden])?
                    .astype(Dtype::BFloat16)?
                    .contiguous()?;

                rs_gu_parts.push(sh_gu_rs.clone());
                rs_dn_parts.push(sh_dn_rs.clone());
                osd_gu_parts.push(ossh_gu.clone());
                osd_dn_parts.push(ossh_dn.clone());
                isd_dn_parts.push(issh_dn);

                let prssh_gu = sh_gu_rs
                    .mul(&MlxArray::from_f32(inv_sqrt_out))?
                    .contiguous()?;
                let prssh_dn = sh_dn_rs
                    .mul(&MlxArray::from_f32(inv_sqrt_out))?
                    .contiguous()?;
                (
                    true,
                    sh.shared_code,
                    wsh_gu,
                    wsh_dn,
                    ossh_gu,
                    ossh_dn,
                    gw,
                    prssh_gu,
                    prssh_dn,
                )
            } else {
                let gw = MlxArray::zeros(&[1], Dtype::BFloat16)?;
                (
                    false,
                    code,
                    v_gu.clone(),
                    v_dn.clone(),
                    os_gu_flat.clone(),
                    os_dn_flat.clone(),
                    gw,
                    prs_gu.clone(),
                    prs_dn.clone(),
                )
            };

        let rs_gu_refs: Vec<&MlxArray> = rs_gu_parts.iter().collect();
        let rs_dn_refs: Vec<&MlxArray> = rs_dn_parts.iter().collect();
        let osd_gu_refs: Vec<&MlxArray> = osd_gu_parts.iter().collect();
        let osd_dn_refs: Vec<&MlxArray> = osd_dn_parts.iter().collect();
        let isd_dn_refs: Vec<&MlxArray> = isd_dn_parts.iter().collect();

        let rs_gu_dec = ops::concatenate(&rs_gu_refs, 0)?
            .mul(&MlxArray::from_f32(inv_sqrt_gu))?
            .contiguous()?;
        let rs_dn_dec = ops::concatenate(&rs_dn_refs, 0)?
            .mul(&MlxArray::from_f32(inv_sqrt_dn))?
            .contiguous()?;
        let osd_gu = ops::concatenate(&osd_gu_refs, 0)?.contiguous()?;
        let osd_dn = ops::concatenate(&osd_dn_refs, 0)?.contiguous()?;
        let isd_dn = ops::concatenate(&isd_dn_refs, 0)?.contiguous()?;

        Ok(Self {
            _full_gu_words: full_gu_words,
            _full_dn_words: full_dn_words,
            v_gu,
            v_dn,
            wsh_gu,
            wsh_dn,
            gw,
            rs_gu_dec,
            rs_dn_dec,
            osd_gu,
            osd_dn,
            isg_flat,
            isd_dn,
            prs_gu,
            prs_dn,
            prssh_gu,
            prssh_dn,
            os_gu_flat,
            os_dn_flat,
            ossh_gu_flat,
            ossh_dn_flat,
            code,
            shared_code,
            activation,
            hidden,
            inter,
            num_experts,
            top_k,
            has_shared,
            rot_gu,
            rot_dn,
        })
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self._full_gu_words);
        out.push(&self._full_dn_words);
        out.push(&self.v_gu);
        out.push(&self.v_dn);
        if self.has_shared {
            out.push(&self.wsh_gu);
            out.push(&self.wsh_dn);
        }
        out.push(&self.gw);
        out.push(&self.rs_gu_dec);
        out.push(&self.rs_dn_dec);
        out.push(&self.osd_gu);
        out.push(&self.osd_dn);
        out.push(&self.isg_flat);
        out.push(&self.isd_dn);
        out.push(&self.prs_gu);
        out.push(&self.prs_dn);
        if self.has_shared {
            out.push(&self.prssh_gu);
            out.push(&self.prssh_dn);
        }
        out.push(&self.os_gu_flat);
        out.push(&self.os_dn_flat);
    }

    /// Computes weighted MoE output `[..., H]` (+ optional `residual`) for decode (`M <= 64`)
    /// or prefill (`M > 64`).
    pub fn forward_weighted(
        &self,
        x: &MlxArray,
        inds: &MlxArray,
        scores: &MlxArray,
        residual: Option<&MlxArray>,
    ) -> Result<MlxArray, MlxError> {
        let orig_shape = x.shape();
        let orig_dtype = x.dtype();
        let m = (x.size() / (self.hidden as usize)) as i32;
        if m == 0 {
            return MlxArray::zeros(&orig_shape, orig_dtype);
        }

        let x_bf = if x.dtype() == Dtype::BFloat16 {
            x.reshape(&[m, self.hidden])?
        } else {
            x.astype(Dtype::BFloat16)?.reshape(&[m, self.hidden])?
        };
        let inds_u32 = if inds.dtype() == Dtype::UInt32 {
            inds.reshape(&[m, self.top_k])?
        } else {
            inds.astype(Dtype::UInt32)?.reshape(&[m, self.top_k])?
        };
        let scores_bf = if scores.dtype() == Dtype::BFloat16 {
            scores.reshape(&[m, self.top_k])?
        } else {
            scores.astype(Dtype::BFloat16)?.reshape(&[m, self.top_k])?
        };
        let res_2d = match residual {
            Some(r) => {
                let r_cast = if r.dtype() == orig_dtype {
                    r.clone()
                } else {
                    r.astype(orig_dtype)?
                };
                Some(r_cast.reshape(&[m, self.hidden])?)
            }
            None => None,
        };

        let y_2d = if m <= TRELLIS_MOE_DECODE_ROWS
            && (self.hidden % 512 == 0 || self.hidden <= 2560)
            && (self.inter % 512 == 0 || self.inter <= 2560)
        {
            self.run_decode(&x_bf, &inds_u32, &scores_bf, res_2d.as_ref(), orig_dtype)?
        } else {
            self.run_prefill(&x_bf, &inds_u32, &scores_bf, res_2d.as_ref(), orig_dtype)?
        };
        y_2d.reshape(&orig_shape)
    }

    /// Computes unweighted per-slot expert outputs `[..., top_k, H]` (used by
    /// `TrellisExperts::forward_slots` when `has_shared == false`).
    pub fn forward_slots(&self, x: &MlxArray, inds: &MlxArray) -> Result<MlxArray, MlxError> {
        let orig_shape = x.shape();
        let orig_dtype = x.dtype();
        let m = (x.size() / (self.hidden as usize)) as i32;
        let mut out_shape = orig_shape[..orig_shape.len() - 1].to_vec();
        out_shape.push(self.top_k);
        out_shape.push(self.hidden);
        if m == 0 {
            return MlxArray::zeros(&out_shape, orig_dtype);
        }

        let x_bf = if x.dtype() == Dtype::BFloat16 {
            x.reshape(&[m, self.hidden])?
        } else {
            x.astype(Dtype::BFloat16)?.reshape(&[m, self.hidden])?
        };
        let inds_u32 = if inds.dtype() == Dtype::UInt32 {
            inds.reshape(&[m, self.top_k])?
        } else {
            inds.astype(Dtype::UInt32)?.reshape(&[m, self.top_k])?
        };
        let ones_scores = MlxArray::ones(&[m, self.top_k], Dtype::BFloat16)?;

        let slots = if m <= TRELLIS_MOE_DECODE_ROWS
            && (self.hidden % 512 == 0 || self.hidden <= 2560)
            && (self.inter % 512 == 0 || self.inter <= 2560)
        {
            let parts = trellis_moe_decode_gu(
                &self.v_gu,
                &self.rs_gu_dec,
                &self.osd_gu,
                &self.wsh_gu,
                &self.isg_flat,
                &x_bf,
                &inds_u32,
                &self.gw,
                self.code,
                self.shared_code,
                self.hidden,
                self.inter,
                self.num_experts,
                self.top_k,
                false,
            )?;
            let raw = trellis_moe_decode_dn(
                &self.v_dn,
                &self.rs_dn_dec,
                &self.osd_dn,
                &self.isd_dn,
                &self.wsh_dn,
                &parts,
                &inds_u32,
                &ones_scores,
                None,
                self.code,
                self.shared_code,
                self.hidden,
                self.inter,
                self.num_experts,
                self.top_k,
                false,
                false,
                self.activation,
                Dtype::BFloat16,
            )?;
            // If `inter` split into multiple K-splits (`nsplit > 1`), sum over splits per slot.
            let kr_dn = if self.inter % 512 != 0 {
                self.inter
            } else {
                2048.min(self.rot_dn)
            };
            let nsplit = self.inter / kr_dn;
            if nsplit > 1 {
                raw.reshape(&[m, self.top_k, nsplit, self.hidden])?
                    .sum_axis(2, false)?
            } else {
                raw
            }
        } else {
            let (contrib, inv) = self.run_prefill_contrib(&x_bf, &inds_u32, &ones_scores)?;
            ops::take_axis(&contrib, &inv, 0)?.reshape(&[m, self.top_k, self.hidden])?
        };

        let slots = slots.reshape(&out_shape)?;
        if slots.dtype() == orig_dtype {
            Ok(slots)
        } else {
            slots.astype(orig_dtype)
        }
    }

    fn run_decode(
        &self,
        x_bf: &MlxArray,
        inds_u32: &MlxArray,
        scores_bf: &MlxArray,
        residual: Option<&MlxArray>,
        out_dtype: Dtype,
    ) -> Result<MlxArray, MlxError> {
        let parts = trellis_moe_decode_gu(
            &self.v_gu,
            &self.rs_gu_dec,
            &self.osd_gu,
            &self.wsh_gu,
            &self.isg_flat,
            x_bf,
            inds_u32,
            &self.gw,
            self.code,
            self.shared_code,
            self.hidden,
            self.inter,
            self.num_experts,
            self.top_k,
            self.has_shared,
        )?;
        trellis_moe_decode_dn(
            &self.v_dn,
            &self.rs_dn_dec,
            &self.osd_dn,
            &self.isd_dn,
            &self.wsh_dn,
            &parts,
            inds_u32,
            scores_bf,
            residual,
            self.code,
            self.shared_code,
            self.hidden,
            self.inter,
            self.num_experts,
            self.top_k,
            self.has_shared,
            true,
            self.activation,
            out_dtype,
        )
    }

    fn run_prefill_contrib(
        &self,
        x_bf: &MlxArray,
        inds_u32: &MlxArray,
        scores_bf: &MlxArray,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let m = x_bf.dim(0);
        let has_sh_i = if self.has_shared { 1 } else { 0 };
        let topk1 = self.top_k + has_sh_i;
        let p_rows = m * topk1;

        let flat = if self.has_shared {
            let sh_col = MlxArray::full(&[m, 1], self.num_experts as f32, Dtype::UInt32)?;
            ops::concatenate(&[inds_u32, &sh_col], 1)?.reshape(&[p_rows])?
        } else {
            inds_u32.reshape(&[p_rows])?
        };
        let order = ops::argsort(&flat)?.astype(Dtype::UInt32)?;

        let bm = if has_metal4_nax() { 32 } else { 16 };
        let tmax = (p_rows + bm - 1) / bm + (self.num_experts + has_sh_i).min(p_rows);
        let (tiles, inv) = trellis_moe_plan(&order, &flat, self.num_experts, bm, p_rows, tmax)?;

        let (xr, xsum) = trellis_rotate(x_bf, &self.isg_flat, self.rot_gu, m)?;
        let sgl = if self.has_shared {
            x_bf.astype(Dtype::Float32)?
                .matmul(&self.gw.astype(Dtype::Float32)?.reshape(&[self.hidden, 1])?)?
                .reshape(&[m])?
        } else {
            MlxArray::zeros(&[1], Dtype::Float32)?
        };

        let gu = trellis_moe_gemm(
            &self.v_gu,
            &self.wsh_gu,
            &xr,
            &xsum,
            &self.prs_gu,
            &self.prssh_gu,
            &self.os_gu_flat,
            &self.ossh_gu_flat,
            &tiles,
            &order,
            scores_bf,
            &sgl,
            self.code,
            self.shared_code,
            2 * self.inter,
            self.hidden,
            self.rot_gu,
            self.num_experts,
            topk1,
            self.has_shared,
            false,
            bm,
            p_rows,
        )?;

        let (hr, hs) = trellis_moe_act_rotate(
            &gu,
            &order,
            &flat,
            &self.isd_dn,
            p_rows,
            self.inter,
            self.rot_dn,
            self.num_experts,
            self.has_shared,
            self.activation,
        )?;

        let contrib = trellis_moe_gemm(
            &self.v_dn,
            &self.wsh_dn,
            &hr,
            &hs,
            &self.prs_dn,
            &self.prssh_dn,
            &self.os_dn_flat,
            &self.ossh_dn_flat,
            &tiles,
            &order,
            scores_bf,
            &sgl,
            self.code,
            self.shared_code,
            self.hidden,
            self.inter,
            self.rot_dn,
            self.num_experts,
            topk1,
            self.has_shared,
            true,
            bm,
            p_rows,
        )?;

        Ok((contrib, inv))
    }

    fn run_prefill(
        &self,
        x_bf: &MlxArray,
        inds_u32: &MlxArray,
        scores_bf: &MlxArray,
        residual: Option<&MlxArray>,
        out_dtype: Dtype,
    ) -> Result<MlxArray, MlxError> {
        let m = x_bf.dim(0);
        let topk1 = self.top_k + if self.has_shared { 1 } else { 0 };
        let (contrib, inv) = self.run_prefill_contrib(x_bf, inds_u32, scores_bf)?;
        trellis_moe_combine(residual, &contrib, &inv, m, self.hidden, topk1, out_dtype)
    }
}

/// Complete `oQh v2` FITQ 16x16 Trellis MoE block with router, gated `shared_expert`,
/// and SwiGLU activation (e.g. Qwen3.5 / Qwen4).
#[derive(Debug, Clone)]
pub struct TrellisMoE {
    pub gate: MaybeQuantizedLinear,
    pub shared_expert_gate: MaybeQuantizedLinear,
    pub top_k: i32,
    pub norm_topk_prob: bool,
    pub num_experts: i32,
    block: TrellisMoeBlock,
}

impl TrellisMoE {
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        gate: MaybeQuantizedLinear,
        shared_expert_gate: MaybeQuantizedLinear,
        routed_gu: TrellisExpertStack,
        routed_dn: TrellisExpertStack,
        shared_gu: TrellisLinear,
        shared_dn: TrellisLinear,
        top_k: i32,
        norm_topk_prob: bool,
    ) -> Result<Self, MlxError> {
        let gw_arr = match &shared_expert_gate {
            MaybeQuantizedLinear::Dense(lin) => lin.weight.clone(),
            MaybeQuantizedLinear::Quantized(ql) => ql.dequantize(Some(Dtype::BFloat16))?,
            MaybeQuantizedLinear::Oqh(oqh) => oqh.dequantize()?,
            MaybeQuantizedLinear::Trellis(tl) => tl.dequantize_bf16()?,
            MaybeQuantizedLinear::Gguf(gl) => {
                // Evaluate identity rows via forward or reject if unsupported
                return Err(MlxError::InvalidArg(format!(
                    "TrellisMoE shared_expert_gate does not support GGUF carrier ({}x{})",
                    gl.out_features(),
                    gl.in_features()
                )));
            }
        };
        let hidden = routed_gu.in_features;
        let inter = routed_dn.in_features;
        if shared_gu.out_features() != 2 * inter
            || shared_gu.in_features() != hidden
            || shared_dn.out_features() != hidden
            || shared_dn.in_features() != inter
        {
            return Err(MlxError::ShapeMismatch(format!(
                "TrellisMoE shared expert dimensions mismatch: shared_gu=[{}, {}], shared_dn=[{}, {}], expected gu=[{}, {}], dn=[{}, {}]",
                shared_gu.out_features(),
                shared_gu.in_features(),
                shared_dn.out_features(),
                shared_dn.in_features(),
                2 * inter,
                hidden,
                hidden,
                inter
            )));
        }
        if gw_arr.size() != hidden as usize {
            return Err(MlxError::ShapeMismatch(format!(
                "TrellisMoE shared_expert_gate size {} != hidden {hidden}",
                gw_arr.size()
            )));
        }
        if shared_gu.code() != shared_dn.code() {
            return Err(MlxError::InvalidArg(format!(
                "TrellisMoE requires matching shared gate_up ({:?}) and down ({:?}) codes",
                shared_gu.code(),
                shared_dn.code()
            )));
        }
        if shared_gu.rot_in() != routed_gu.rot_in || shared_dn.rot_in() != routed_dn.rot_in {
            return Err(MlxError::InvalidArg(format!(
                "TrellisMoE shared rot_in mismatch: shared=({}, {}), routed=({}, {})",
                shared_gu.rot_in(),
                shared_dn.rot_in(),
                routed_gu.rot_in,
                routed_dn.rot_in
            )));
        }
        let routed_isg_flat = routed_gu.tq_isign.reshape(&[-1])?;
        eval(&[&shared_gu.rt.isign_flat, &routed_isg_flat])?;
        if shared_gu.rt.isign_flat.to_vec_u32()? != routed_isg_flat.to_vec_u32()? {
            return Err(MlxError::InvalidArg(
                "TrellisMoE shared_gu.tq_isign must match routed_gu.tq_isign word-for-word".into(),
            ));
        }
        let shared = TrellisSharedBundle {
            gate_up_words: shared_gu.tq_words.clone(),
            gate_up_rscale: shared_gu.tq_rscale.clone(),
            gate_up_isign: shared_gu.tq_isign.clone(),
            gate_up_osign: shared_gu.tq_osign.clone(),
            down_words: shared_dn.tq_words.clone(),
            down_rscale: shared_dn.tq_rscale.clone(),
            down_osign: shared_dn.tq_osign.clone(),
            down_isign: shared_dn.tq_isign.clone(),
            gate_weight: gw_arr,
            shared_code: shared_gu.code(),
        };
        let num_experts = routed_gu.num_experts;
        let block = TrellisMoeBlock::new(
            &routed_gu,
            &routed_dn,
            Some(shared),
            top_k,
            TrellisActivation::SiLU,
        )?;
        Ok(Self {
            gate,
            shared_expert_gate,
            top_k,
            norm_topk_prob,
            num_experts,
            block,
        })
    }

    pub fn code(&self) -> TrellisCode {
        self.block.code
    }

    pub fn shared_code(&self) -> TrellisCode {
        self.block.shared_code
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.gate.collect_eval_arrays(out);
        self.shared_expert_gate.collect_eval_arrays(out);
        self.block.collect_eval_arrays(out);
    }

    pub fn eval_weights(&self) -> Result<(), MlxError> {
        let mut refs = Vec::with_capacity(24);
        self.collect_eval_arrays(&mut refs);
        eval(&refs)
    }

    /// Runs the full TrellisMoE block (router + routed experts + gated shared expert).
    /// Returns `(hidden, topk_indices)`.
    pub fn forward(&self, x: &MlxArray) -> Result<(MlxArray, MlxArray), MlxError> {
        let shape = x.shape();
        if shape.len() != 3 {
            return Err(MlxError::ShapeMismatch(format!(
                "TrellisMoE::forward expects 3D [B, L, H], got {shape:?}"
            )));
        }
        let m = shape[0] * shape[1];
        let (indices, weights) = match &self.gate {
            MaybeQuantizedLinear::Dense(lin) if lin.bias.is_none() && m <= 16 => {
                router_gemv_topk(x, &lin.weight, self.top_k, self.norm_topk_prob)?
            }
            other => {
                let logits = other.forward(x)?;
                router_softmax_topk(&logits, self.top_k, self.norm_topk_prob)?
            }
        };
        let hidden = self.forward_routed(x, &indices, &weights, None)?;
        Ok((hidden, indices))
    }

    /// Runs routed + gated shared Trellis experts given precomputed `(inds, scores)`
    /// and optional fused residual addition.
    pub fn forward_routed(
        &self,
        x: &MlxArray,
        inds: &MlxArray,
        scores: &MlxArray,
        residual: Option<&MlxArray>,
    ) -> Result<MlxArray, MlxError> {
        self.block.forward_weighted(x, inds, scores, residual)
    }
}

/// Folded MoE block produced by [`TrellisExperts::fold_ungated_shared`] (e.g. DeepSeek-V4.1):
/// executes routed experts + ungated shared expert in a single fused pass via
/// `gate_weight = 0` (`sigmoid(0) = 0.5`) and `shared_down.tq_rscale * 2.0`.
#[derive(Debug, Clone)]
pub struct TrellisFoldedMoE {
    block: TrellisMoeBlock,
}

impl TrellisFoldedMoE {
    pub fn forward(
        &self,
        x: &MlxArray,
        inds: &MlxArray,
        scores: &MlxArray,
        residual: Option<&MlxArray>,
    ) -> Result<MlxArray, MlxError> {
        self.block.forward_weighted(x, inds, scores, residual)
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.block.collect_eval_arrays(out);
    }
}

/// Standalone `oQh v2` FITQ 16x16 Trellis routed experts without a built-in `shared_expert`.
///
/// Supports both:
/// - `Inkling2` mode (`TrellisActivation::SiTU { beta: 4.0, linear_beta: 25.0 }`, no shared expert)
/// - `DeepSeek-V4.1` mode (`TrellisActivation::ClampedSiLU { limit }` + optional
///   [`Self::fold_ungated_shared`] folding via `down.tq_rscale * 2.0` + zero `gate_weight`).
#[derive(Debug, Clone)]
pub struct TrellisExperts {
    pub gate_up: TrellisExpertStack,
    pub down: TrellisExpertStack,
    pub activation: TrellisActivation,
    cached_blocks: Arc<Mutex<HashMap<i32, TrellisMoeBlock>>>,
}

impl TrellisExperts {
    pub fn from_parts(
        gate_up: TrellisExpertStack,
        down: TrellisExpertStack,
        activation: TrellisActivation,
    ) -> Result<Self, MlxError> {
        if gate_up.num_experts != down.num_experts
            || gate_up.out_features != 2 * down.in_features
            || gate_up.in_features != down.out_features
        {
            return Err(MlxError::ShapeMismatch(format!(
                "TrellisExperts dimension mismatch: gu=[{},{},{}], dn=[{},{},{}]",
                gate_up.num_experts,
                gate_up.out_features,
                gate_up.in_features,
                down.num_experts,
                down.out_features,
                down.in_features
            )));
        }
        if gate_up.code != down.code {
            return Err(MlxError::InvalidArg(format!(
                "TrellisExperts requires matching gate_up ({:?}) and down ({:?}) codes",
                gate_up.code, down.code
            )));
        }
        if !gate_up.shared_isign || down.shared_isign {
            return Err(MlxError::InvalidArg(
                "TrellisExperts requires 2D shared gate_up.tq_isign and 3D down.tq_isign".into(),
            ));
        }
        Ok(Self {
            gate_up,
            down,
            activation,
            cached_blocks: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    fn get_or_build_block(&self, top_k: i32) -> Result<TrellisMoeBlock, MlxError> {
        let mut cache = self.cached_blocks.lock().unwrap();
        if let Some(b) = cache.get(&top_k) {
            return Ok(b.clone());
        }
        let b = TrellisMoeBlock::new(&self.gate_up, &self.down, None, top_k, self.activation)?;
        cache.insert(top_k, b.clone());
        Ok(b)
    }

    #[inline]
    pub fn code(&self) -> TrellisCode {
        self.gate_up.code
    }

    #[inline]
    pub fn num_experts(&self) -> i32 {
        self.gate_up.num_experts
    }

    #[inline]
    pub fn hidden_size(&self) -> i32 {
        self.gate_up.in_features
    }

    #[inline]
    pub fn intermediate_size(&self) -> i32 {
        self.down.in_features
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.gate_up.collect_eval_arrays(out);
        self.down.collect_eval_arrays(out);
    }

    /// Computes unweighted per-slot expert outputs `[..., top_k, hidden_size]`.
    pub fn forward_slots(&self, x: &MlxArray, inds: &MlxArray) -> Result<MlxArray, MlxError> {
        let top_k = *inds.shape().last().ok_or_else(|| {
            MlxError::ShapeMismatch("TrellisExperts::forward_slots inds cannot be scalar".into())
        })?;
        let block = self.get_or_build_block(top_k)?;
        block.forward_slots(x, inds)
    }

    /// Computes weighted expert sum `[..., hidden_size]` (+ optional `residual`).
    pub fn forward_weighted(
        &self,
        x: &MlxArray,
        inds: &MlxArray,
        scores: &MlxArray,
        residual: Option<&MlxArray>,
    ) -> Result<MlxArray, MlxError> {
        let top_k = *inds.shape().last().ok_or_else(|| {
            MlxError::ShapeMismatch(
                "TrellisExperts::forward_weighted inds cannot be scalar".into(),
            )
        })?;
        let block = self.get_or_build_block(top_k)?;
        block.forward_weighted(x, inds, scores, residual)
    }

    /// Folds an ungated Trellis `shared_expert` (`gate_proj`, `up_proj`, `down_proj`) into
    /// this expert bank by setting `gate_weight = 0` (`sigmoid(0) = 0.5`) and doubling
    /// `shared_down.tq_rscale * 2.0` (`0.5 * 2.0 = 1.0` exact, DeepSeek-V4.1 strategy).
    ///
    /// Returns `Ok(None)` if dimensions, codes, or `gate_up` input signs do not match.
    pub fn fold_ungated_shared(
        &self,
        shared_gate: &TrellisLinear,
        shared_up: &TrellisLinear,
        shared_down: &TrellisLinear,
        top_k: i32,
    ) -> Result<Option<TrellisFoldedMoE>, MlxError> {
        let hidden = self.hidden_size();
        let inter = self.intermediate_size();
        if shared_gate.in_features() != hidden
            || shared_up.in_features() != hidden
            || shared_gate.out_features() != inter
            || shared_up.out_features() != inter
            || shared_down.in_features() != inter
            || shared_down.out_features() != hidden
            || shared_gate.code() != shared_up.code()
            || shared_gate.code() != shared_down.code()
        {
            return Ok(None);
        }
        // Verify shared gate, shared up, and routed gate_up all share identical input signs.
        let sg_g = shared_gate.tq_isign.reshape(&[-1])?;
        let sg_u = shared_up.tq_isign.reshape(&[-1])?;
        let sg_r = self.gate_up.tq_isign.reshape(&[-1])?;
        eval(&[&sg_g, &sg_u, &sg_r])?;
        let g_vec = sg_g.to_vec_u32()?;
        let u_vec = sg_u.to_vec_u32()?;
        let r_vec = sg_r.to_vec_u32()?;
        if g_vec != r_vec || u_vec != r_vec {
            return Ok(None);
        }

        let sh_gu = TrellisLinear::concat_out_features(&[shared_gate, shared_up])?;
        // Zero gate weight -> sigmoid(0) = 0.5; multiply shared down rscale by 2.0 -> 1.0 exact!
        let gate_weight = MlxArray::zeros(&[1, hidden], Dtype::BFloat16)?;
        let doubled_rscale = shared_down
            .tq_rscale
            .mul(&MlxArray::from_f32(2.0))?
            .contiguous()?;

        let shared = TrellisSharedBundle {
            gate_up_words: sh_gu.tq_words,
            gate_up_rscale: sh_gu.tq_rscale,
            gate_up_isign: sh_gu.tq_isign,
            gate_up_osign: sh_gu.tq_osign,
            down_words: shared_down.tq_words.clone(),
            down_rscale: doubled_rscale,
            down_osign: shared_down.tq_osign.clone(),
            down_isign: shared_down.tq_isign.clone(),
            gate_weight,
            shared_code: shared_down.code(),
        };
        let block = TrellisMoeBlock::new(
            &self.gate_up,
            &self.down,
            Some(shared),
            top_k,
            self.activation,
        )?;
        Ok(Some(TrellisFoldedMoE { block }))
    }

    /// Same as [`Self::fold_ungated_shared`] when the ungated shared expert is already
    /// stored as a fused `gate_up_proj` + `down_proj` pair (as written by `OqhWriter`).
    pub fn fold_ungated_shared_fused(
        &self,
        shared_gate_up: &TrellisLinear,
        shared_down: &TrellisLinear,
        top_k: i32,
    ) -> Result<Option<TrellisFoldedMoE>, MlxError> {
        let hidden = self.hidden_size();
        let inter = self.intermediate_size();
        if shared_gate_up.in_features() != hidden
            || shared_gate_up.out_features() != 2 * inter
            || shared_down.in_features() != inter
            || shared_down.out_features() != hidden
            || shared_gate_up.code() != shared_down.code()
            || shared_gate_up.rot_in() != self.gate_up.rot_in
            || shared_down.rot_in() != self.down.rot_in
        {
            return Ok(None);
        }
        let sg_sh = shared_gate_up.tq_isign.reshape(&[-1])?;
        let sg_r = self.gate_up.tq_isign.reshape(&[-1])?;
        eval(&[&sg_sh, &sg_r])?;
        if sg_sh.to_vec_u32()? != sg_r.to_vec_u32()? {
            return Ok(None);
        }
        let gate_weight = MlxArray::zeros(&[1, hidden], Dtype::BFloat16)?;
        let doubled_rscale = shared_down
            .tq_rscale
            .mul(&MlxArray::from_f32(2.0))?
            .contiguous()?;
        let shared = TrellisSharedBundle {
            gate_up_words: shared_gate_up.tq_words.clone(),
            gate_up_rscale: shared_gate_up.tq_rscale.clone(),
            gate_up_isign: shared_gate_up.tq_isign.clone(),
            gate_up_osign: shared_gate_up.tq_osign.clone(),
            down_words: shared_down.tq_words.clone(),
            down_rscale: doubled_rscale,
            down_osign: shared_down.tq_osign.clone(),
            down_isign: shared_down.tq_isign.clone(),
            gate_weight,
            shared_code: shared_down.code(),
        };
        let block = TrellisMoeBlock::new(
            &self.gate_up,
            &self.down,
            Some(shared),
            top_k,
            self.activation,
        )?;
        Ok(Some(TrellisFoldedMoE { block }))
    }
}
