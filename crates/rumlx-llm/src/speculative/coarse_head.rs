//! Multi-carrier safe 3-bit GS128 [`CoarseDraftHead`] for Lightning MTP drafting.
//!
//! Aligned with `3rd/omlx/omlx/patches/mlx_lm_mtp/batch_generator.py:1853-2216`:
//! - Phase 1 supports `Dense` and `Quantized(QuantMode::Affine)` `lm_head` layers,
//!   building a compact 3-bit `group_size = 128` coarse copy in 16,384-row chunks
//!   (~195 MiB for Qwen4's 248,320 vocabulary vs ~620 MiB at 8-bit).
//! - Non-Affine quantized modes (`Nvfp4`, `Mxfp4`, `Mxfp8`) cleanly return `Ok(None)`.
//! - [`CoarseDraftHead::rescore_topk`] executes **per-request** Top-K gathering:
//!   for `Affine`, it gathers all 3 tensors (`weight`, `scales`, `biases`) per request
//!   and runs a native quantized dot product at the head's original `(bits, group_size)`
//!   — NEVER converting to dense and NEVER mixing Top-K candidates across requests.
//! - Stochastic speculative drafting normalizes the rescored candidates into a valid
//!   sparse proposal distribution (`sum(exp(log_q)) == 1.0`) to preserve exact
//!   rejection/residual sampling probabilities.

use std::cell::Cell;

use rumlx_mlx::kernels::{
    GpuSamplingConfig, apply_min_p, apply_top_k, apply_top_p, oqh_rotate, topk_indices,
};
use rumlx_mlx::{Dtype, MaybeQuantizedLinear, MlxArray, MlxError, QuantMode, QuantizedLinear, eval, ops};

/// Coarse draft projection quantization bit-width (3-bit).
pub const COARSE_HEAD_BITS: i32 = 3;
/// Coarse draft projection group size (`128`).
pub const COARSE_HEAD_GROUP_SIZE: i32 = 128;
/// Default number of coarse candidates rescored against exact `lm_head` weights.
pub const COARSE_HEAD_DEFAULT_TOPK: usize = 64;
/// Minimum vocabulary size for automatic runtime activation (`65,536`).
pub const COARSE_HEAD_MIN_RUNTIME_VOCAB: i32 = 65_536;
/// Chunk size (in vocab rows) used while building the 3-bit coarse copy so peak
/// temporary dequantization memory stays bounded.
const COARSE_BUILD_CHUNK_ROWS: i32 = 16_384;

thread_local! {
    static COARSE_RESCORE_QUANTIZED_COUNT: Cell<u64> = const { Cell::new(0) };
}

/// Resets the thread-local dispatch counter for per-request quantized 3-tensor rescore.
pub fn reset_coarse_rescore_quantized_dispatch_count() {
    COARSE_RESCORE_QUANTIZED_COUNT.with(|c| c.set(0));
}

/// Returns how many per-request quantized 3-tensor rescore dot products executed
/// on the current thread since the last reset.
pub fn coarse_rescore_quantized_dispatch_count() -> u64 {
    COARSE_RESCORE_QUANTIZED_COUNT.with(Cell::get)
}

/// Exact rescored Top-K logits and normalized sparse log-probabilities produced by
/// [`CoarseDraftHead::rescore_topk`].
#[derive(Debug, Clone)]
pub struct CoarseRescoreOutput {
    /// Per-request candidate global token IDs `[B, K]` (`Int32`).
    pub candidate_ids: MlxArray,
    /// Exact rescored logits `[B, K]` (`Float32`) computed against original `lm_head`.
    pub exact_logits: MlxArray,
    /// Normalized sparse log-probabilities `[B, K]` (`Float32`) over `candidate_ids`.
    pub sparse_log_probs: MlxArray,
}

/// Stochastic speculative draft sample over the exact rescored sparse candidate set.
#[derive(Debug, Clone)]
pub struct CoarseStochasticSample {
    /// Sampled global token IDs `[B]` (`UInt32`).
    pub tokens: MlxArray,
    /// Per-request sparse candidate global token IDs `[B, K]` (`Int32`).
    pub candidate_ids: MlxArray,
    /// Normalized proposal log-probabilities `[B, K]` (`Float32`) after top_k/top_p/min_p/temp.
    pub proposal_log_probs: MlxArray,
}

/// Compact 3-bit GS128 coarse projection head paired with exact per-request rescoring.
#[derive(Debug, Clone)]
pub struct CoarseDraftHead {
    coarse: QuantizedLinear,
    vocab_size: i32,
    hidden_size: i32,
    /// When built from an `oQh v1` head, stores `(oqh_signs, block)` so both coarse screening
    /// and exact per-request rescoring operate natively in the Hadamard-rotated basis.
    oqh_rotation: Option<(MlxArray, i32)>,
}

impl CoarseDraftHead {
    /// Attempts to build a 3-bit GS128 coarse draft copy from `lm_head`.
    ///
    /// - Returns `Ok(Some(Self))` for unbiased `Dense`, `Quantized(QuantMode::Affine)`,
    ///   and `Oqh` (`oQh v1` row-scale or group-affine) heads whose `in_features % 128 == 0`.
    /// - Returns `Ok(None)` for `Trellis` (`oQh v2` FITQ 16x16 Trellis), GGUF, non-Affine
    ///   quantization modes (`Nvfp4`, `Mxfp4`, `Mxfp8`), biased heads, or incompatible
    ///   input dimensions.
    pub fn build(lm_head: &MaybeQuantizedLinear) -> Result<Option<Self>, MlxError> {
        let in_features = lm_head.in_features();
        let vocab_size = lm_head.out_features();
        if vocab_size <= 0 || in_features <= 0 || in_features % COARSE_HEAD_GROUP_SIZE != 0 {
            return Ok(None);
        }

        let oqh_rotation = match lm_head {
            MaybeQuantizedLinear::Dense(linear) => {
                if linear.bias.is_some() {
                    return Ok(None);
                }
                if !matches!(
                    linear.weight.dtype(),
                    Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32
                ) {
                    return Ok(None);
                }
                None
            }
            MaybeQuantizedLinear::Quantized(ql) => {
                if ql.bias.is_some() {
                    return Ok(None);
                }
                match ql.mode {
                    QuantMode::Affine => None,
                    QuantMode::Nvfp4 | QuantMode::Mxfp4 | QuantMode::Mxfp8 => {
                        return Ok(None);
                    }
                }
            }
            MaybeQuantizedLinear::Oqh(oqh) => {
                if oqh.bias.is_some() {
                    return Ok(None);
                }
                Some((oqh.oqh_signs.clone(), oqh.block))
            }
            MaybeQuantizedLinear::Gguf(_) | MaybeQuantizedLinear::Trellis(_) => {
                return Ok(None);
            }
        };

        let mut w_parts: Vec<MlxArray> = Vec::new();
        let mut s_parts: Vec<MlxArray> = Vec::new();
        let mut b_parts: Vec<MlxArray> = Vec::new();

        let mut start = 0i32;
        while start < vocab_size {
            let end = (start + COARSE_BUILD_CHUNK_ROWS).min(vocab_size);
            let chunk_fp = match lm_head {
                MaybeQuantizedLinear::Dense(linear) => {
                    let sl = linear.weight.slice_axis(0, start, end)?;
                    if sl.dtype() == Dtype::Float32 {
                        sl.astype(Dtype::BFloat16)?
                    } else {
                        sl
                    }
                }
                MaybeQuantizedLinear::Quantized(ql) => {
                    let w_sl = ql.weight.slice_axis(0, start, end)?;
                    let s_sl = ql.scales.slice_axis(0, start, end)?;
                    let b_sl = match &ql.biases {
                        Some(b) => Some(b.slice_axis(0, start, end)?),
                        None => None,
                    };
                    ops::dequantize(
                        &w_sl,
                        &s_sl,
                        b_sl.as_ref(),
                        Some(ql.group_size),
                        Some(ql.bits),
                        ql.mode.as_str(),
                        None,
                    )?
                }
                MaybeQuantizedLinear::Oqh(oqh) => {
                    let chunk_dt = match oqh.activation_dtype() {
                        Dtype::Float16 => Dtype::Float16,
                        _ => Dtype::BFloat16,
                    };
                    oqh.dequantize_rotated_rows(start, end, chunk_dt)?
                }
                MaybeQuantizedLinear::Gguf(_) | MaybeQuantizedLinear::Trellis(_) => {
                    return Ok(None);
                }
            };

            let (cw, cs, cb_opt) = ops::quantize(
                &chunk_fp,
                Some(COARSE_HEAD_GROUP_SIZE),
                Some(COARSE_HEAD_BITS),
                QuantMode::Affine.as_str(),
            )?;
            let cb = cb_opt.ok_or_else(|| {
                MlxError::InvalidArg("affine 3-bit coarse quantization must return biases".into())
            })?;
            eval(&[&cw, &cs, &cb])?;
            w_parts.push(cw);
            s_parts.push(cs);
            b_parts.push(cb);
            start = end;
        }

        let (coarse_w, coarse_s, coarse_b) = if w_parts.len() == 1 {
            (
                w_parts.pop().unwrap(),
                s_parts.pop().unwrap(),
                b_parts.pop().unwrap(),
            )
        } else {
            let w_refs: Vec<&MlxArray> = w_parts.iter().collect();
            let s_refs: Vec<&MlxArray> = s_parts.iter().collect();
            let b_refs: Vec<&MlxArray> = b_parts.iter().collect();
            (
                ops::concatenate(&w_refs, 0)?,
                ops::concatenate(&s_refs, 0)?,
                ops::concatenate(&b_refs, 0)?,
            )
        };
        eval(&[&coarse_w, &coarse_s, &coarse_b])?;

        let coarse = QuantizedLinear::from_parts(
            coarse_w,
            coarse_s,
            Some(coarse_b),
            None,
            COARSE_HEAD_GROUP_SIZE,
            COARSE_HEAD_BITS,
            QuantMode::Affine,
        );

        Ok(Some(Self {
            coarse,
            vocab_size,
            hidden_size: in_features,
            oqh_rotation,
        }))
    }

    /// Builds a [`CoarseDraftHead`] only when `lm_head` has at least
    /// [`COARSE_HEAD_MIN_RUNTIME_VOCAB`] rows (65,536) where coarse filtering saves bandwidth.
    pub fn build_if_beneficial(lm_head: &MaybeQuantizedLinear) -> Result<Option<Self>, MlxError> {
        if lm_head.out_features() < COARSE_HEAD_MIN_RUNTIME_VOCAB {
            return Ok(None);
        }
        Self::build(lm_head)
    }

    pub const fn coarse_bits(&self) -> i32 {
        COARSE_HEAD_BITS
    }

    pub const fn coarse_group_size(&self) -> i32 {
        COARSE_HEAD_GROUP_SIZE
    }

    pub const fn vocab_size(&self) -> i32 {
        self.vocab_size
    }

    pub const fn hidden_size(&self) -> i32 {
        self.hidden_size
    }

    fn normalize_hidden_2d(&self, hidden: &MlxArray) -> Result<MlxArray, MlxError> {
        let shape = hidden.shape();
        match shape.as_slice() {
            [b, h] if *h == self.hidden_size => Ok(hidden.clone()),
            [b, s, h] if *h == self.hidden_size && *s >= 1 => {
                if *s == 1 {
                    hidden.reshape(&[*b, *h])
                } else {
                    hidden.slice_axis(1, *s - 1, *s)?.reshape(&[*b, *h])
                }
            }
            _ => Err(MlxError::ShapeMismatch(format!(
                "CoarseDraftHead expects [B, {0}] or [B, S, {0}], got {shape:?}",
                self.hidden_size
            ))),
        }
    }

    /// Runs 3-bit coarse candidate screening followed by **per-request** exact rescoring
    /// against `lm_head`:
    /// - `Dense`: gathers selected rows `[K, H]` and multiplies `[1, H] @ [H, K]`.
    /// - `Quantized(Affine)`: gathers all 3 tensors (`weight`, `scales`, `biases`) per
    ///   request and runs native `ops::quantized_matmul` at original `(bits, group_size)`
    ///   without ever converting to dense.
    pub fn rescore_topk(
        &self,
        hidden: &MlxArray,
        lm_head: &MaybeQuantizedLinear,
        top_k: usize,
    ) -> Result<CoarseRescoreOutput, MlxError> {
        let h_2d = self.normalize_hidden_2d(hidden)?; // [B, H]
        let batch = h_2d.dim(0);
        if batch == 0 {
            return Err(MlxError::InvalidArg(
                "CoarseDraftHead::rescore_topk requires B >= 1".into(),
            ));
        }

        let coarse_dt = self.coarse.scales.dtype();
        let h_screen = match &self.oqh_rotation {
            Some((signs, block)) => {
                let target_dt = if matches!(coarse_dt, Dtype::BFloat16 | Dtype::Float16) {
                    coarse_dt
                } else if matches!(h_2d.dtype(), Dtype::BFloat16 | Dtype::Float16) {
                    h_2d.dtype()
                } else {
                    Dtype::BFloat16
                };
                let h_cast = if h_2d.dtype() == target_dt {
                    h_2d.clone()
                } else {
                    h_2d.astype(target_dt)?
                };
                let rot = oqh_rotate(&h_cast, signs, *block)?;
                if rot.dtype() == coarse_dt {
                    rot
                } else {
                    rot.astype(coarse_dt)?
                }
            }
            None => {
                if h_2d.dtype() == coarse_dt {
                    h_2d.clone()
                } else {
                    h_2d.astype(coarse_dt)?
                }
            }
        };

        let k = (top_k.max(1) as i32).min(self.vocab_size);
        let approx = self.coarse.forward(&h_screen)?; // [B, V]
        let candidate_ids = if k < self.vocab_size {
            if rumlx_mlx::metal_is_available()
                && k <= 64
                && matches!(
                    approx.dtype(),
                    Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32
                )
            {
                let (ids, _vals) = topk_indices(&approx, k)?;
                ids
            } else {
                let approx_f32 = approx.astype(Dtype::Float32)?;
                ops::argpartition_axis(&approx_f32.neg()?, k - 1, -1)?
                    .slice_axis(1, 0, k)?
                    .astype(Dtype::Int32)?
            }
        } else {
            let ar = MlxArray::arange(0.0, self.vocab_size as f64, 1.0, Dtype::Int32)?
                .reshape(&[1, self.vocab_size])?;
            ops::broadcast_to(&ar, &[batch, self.vocab_size])?
        };

        let mut rescored_rows: Vec<MlxArray> = Vec::with_capacity(batch as usize);
        for b in 0..batch {
            let h_row = h_screen.slice_axis(0, b, b + 1)?; // [1, H] (rotated if oQh v1)
            let ids_row = candidate_ids.slice_axis(0, b, b + 1)?.reshape(&[k])?; // [K]

            let exact_row = match lm_head {
                MaybeQuantizedLinear::Dense(linear) => {
                    let w_sel = ops::take_axis(&linear.weight, &ids_row, 0)?; // [K, H]
                    let h_in = if h_row.dtype() == w_sel.dtype() {
                        h_row
                    } else {
                        h_row.astype(w_sel.dtype())?
                    };
                    let mut out = h_in.matmul(&w_sel.transpose()?)?;
                    if let Some(bias) = &linear.bias {
                        let b_sel = ops::take_axis(bias, &ids_row, 0)?.reshape(&[1, k])?;
                        out = out.add(&b_sel)?;
                    }
                    out.astype(Dtype::Float32)?
                }
                MaybeQuantizedLinear::Quantized(ql) => {
                    if ql.mode != QuantMode::Affine {
                        return Err(MlxError::InvalidArg(format!(
                            "CoarseDraftHead::rescore_topk does not support non-Affine mode {:?}",
                            ql.mode
                        )));
                    }
                    // Strictly gather all 3 quantized tensors per request and compute native
                    // quantized dot product at original (bits, group_size) — NEVER dequantize!
                    let w_sel = ops::take_axis(&ql.weight, &ids_row, 0)?;
                    let s_sel = ops::take_axis(&ql.scales, &ids_row, 0)?;
                    let b_sel = match &ql.biases {
                        Some(bi) => Some(ops::take_axis(bi, &ids_row, 0)?),
                        None => None,
                    };
                    let h_in = if h_row.dtype() == ql.scales.dtype() {
                        h_row
                    } else {
                        h_row.astype(ql.scales.dtype())?
                    };
                    let mut out = ops::quantized_matmul(
                        &h_in,
                        &w_sel,
                        &s_sel,
                        b_sel.as_ref(),
                        true,
                        Some(ql.group_size),
                        Some(ql.bits),
                        ql.mode.as_str(),
                    )?;
                    if let Some(bias) = &ql.bias {
                        let b_sel = ops::take_axis(bias, &ids_row, 0)?.reshape(&[1, k])?;
                        out = out.add(&b_sel)?;
                    }
                    COARSE_RESCORE_QUANTIZED_COUNT.with(|c| c.set(c.get() + 1));
                    out.astype(Dtype::Float32)?
                }
                MaybeQuantizedLinear::Oqh(oqh) => {
                    let act_dt = oqh.activation_dtype();
                    let target_dt = if matches!(act_dt, Dtype::BFloat16 | Dtype::Float16) {
                        act_dt
                    } else {
                        Dtype::BFloat16
                    };
                    let h_rot = if self.oqh_rotation.is_some() {
                        if h_row.dtype() == target_dt {
                            h_row
                        } else {
                            h_row.astype(target_dt)?
                        }
                    } else {
                        let hc = if h_row.dtype() == target_dt {
                            h_row
                        } else {
                            h_row.astype(target_dt)?
                        };
                        oqh_rotate(&hc, &oqh.oqh_signs, oqh.block)?
                    };
                    let out = oqh.rescore_rotated_rows(&h_rot, &ids_row)?;
                    COARSE_RESCORE_QUANTIZED_COUNT.with(|c| c.set(c.get() + 1));
                    out.astype(Dtype::Float32)?
                }
                MaybeQuantizedLinear::Gguf(_) | MaybeQuantizedLinear::Trellis(_) => {
                    return Err(MlxError::InvalidArg(
                        "CoarseDraftHead::rescore_topk does not support GGUF or oQh v2 Trellis weights"
                            .into(),
                    ));
                }
            };
            rescored_rows.push(exact_row);
        }

        let exact_logits = if rescored_rows.len() == 1 {
            rescored_rows.pop().unwrap()
        } else {
            let refs: Vec<&MlxArray> = rescored_rows.iter().collect();
            ops::concatenate(&refs, 0)?
        };
        let lse = ops::logsumexp_axis(&exact_logits, -1, true)?;
        let sparse_log_probs = exact_logits.sub(&lse)?;

        Ok(CoarseRescoreOutput {
            candidate_ids,
            exact_logits,
            sparse_log_probs,
        })
    }

    /// Selects the exact greedy argmax token `[B]` (`UInt32`) among the rescored candidates.
    pub fn greedy_tokens(
        &self,
        hidden: &MlxArray,
        lm_head: &MaybeQuantizedLinear,
        top_k: usize,
    ) -> Result<MlxArray, MlxError> {
        let out = self.rescore_topk(hidden, lm_head, top_k)?;
        let batch = out.candidate_ids.dim(0);
        let best_col = ops::argmax_axis(&out.exact_logits, -1, true)?; // [B, 1]
        ops::take_along_axis(&out.candidate_ids, &best_col, -1)?
            .reshape(&[batch])?
            .astype(Dtype::UInt32)
    }

    /// Samples stochastically from the rescored sparse candidates, returning a strictly
    /// normalized sparse proposal distribution (`sum(exp(proposal_log_probs)) == 1.0`)
    /// compatible with speculative rejection/residual sampling.
    pub fn sample_stochastic(
        &self,
        hidden: &MlxArray,
        lm_head: &MaybeQuantizedLinear,
        top_k: usize,
        sampling_cfg: &GpuSamplingConfig,
        rng_key: &MlxArray,
    ) -> Result<CoarseStochasticSample, MlxError> {
        let out = self.rescore_topk(hidden, lm_head, top_k)?;
        let batch = out.candidate_ids.dim(0);
        let c = out.candidate_ids.dim(1);

        if sampling_cfg.temperature <= 0.0 {
            let best_col = ops::argmax_axis(&out.exact_logits, -1, true)?;
            let tokens = ops::take_along_axis(&out.candidate_ids, &best_col, -1)?
                .reshape(&[batch])?
                .astype(Dtype::UInt32)?;
            return Ok(CoarseStochasticSample {
                tokens,
                candidate_ids: out.candidate_ids,
                proposal_log_probs: out.sparse_log_probs,
            });
        }

        let mut lp = out.sparse_log_probs;
        if sampling_cfg.top_k > 0 && sampling_cfg.top_k < c {
            lp = apply_top_k(&lp, sampling_cfg.top_k)?;
        }
        if sampling_cfg.top_p > 0.0 && sampling_cfg.top_p < 1.0 {
            lp = apply_top_p(&lp, sampling_cfg.top_p)?;
        }
        if sampling_cfg.min_p > 0.0 {
            lp = apply_min_p(
                &lp,
                sampling_cfg.min_p,
                sampling_cfg.min_tokens_to_keep.max(1),
            )?;
        }
        let inv_temp = MlxArray::from_f32(1.0 / sampling_cfg.temperature);
        let scaled = lp.mul(&inv_temp)?;
        let lse = ops::logsumexp_axis(&scaled, -1, true)?;
        let proposal_log_probs = scaled.sub(&lse)?;

        let pick = ops::random_categorical(&proposal_log_probs, -1, Some(rng_key))?
            .reshape(&[batch, 1])?;
        let tokens = ops::take_along_axis(&out.candidate_ids, &pick, -1)?
            .reshape(&[batch])?
            .astype(Dtype::UInt32)?;

        Ok(CoarseStochasticSample {
            tokens,
            candidate_ids: out.candidate_ids,
            proposal_log_probs,
        })
    }
}
