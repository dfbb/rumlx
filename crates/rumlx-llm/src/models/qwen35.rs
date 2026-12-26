//! Unified `Qwen3.5 / 3.6 / 3.8` & `Qwen3-Next` pure-Rust MLX engine (`Qwen35Model`).
//!
//! Aligned verbatim with first-party reference implementations:
//! - `3rd/mlx-audio/mlx_audio/lm/models/qwen3_5.py` (3:1 SiLU-GDN + gated FullAttn)
//! - `3rd/mlx-audio/mlx_audio/lm/models/qwen3_next.py` (`in_proj_qkvz` + `in_proj_ba` per-key-head split)
//! - `3rd/omlx/omlx/patches/mlx_lm_mtp/qwen35_model.py` (Lightning MTP + deferred rollback)
//! - `3rd/omlx/omlx/patches/qwen35_yarn.py` & `rope_utils.py` (YaRN 1M RoPE scaling)
//! - `3rd/omlx/omlx/patches/qwen38_modelopt_mixed.py` & `mlx_vlm_mtp/qwen38_fp8.py`
//!   (ModelOpt FP8/NVFP4 mixed carriers + Qwen3.8 128x128 block-FP8)
//! - `3rd/omlx/omlx/patches/qwen3_6_nested_visual.py` (Qwen3.6 nested `language_model.model.visual.*` ViT)
//! - `3rd/splash/runtime/model/GgufImage.cpp` (GGUF `qwen35` & `qwen35moe` layout)
//!
//! **Hard invariants**:
//! - Every Gated DeltaNet layer explicitly uses **`OutputGateAct::Silu`** (and `GatedNormAct::SiLU`
//!   when paired with `oQh` carriers) — NEVER Qwen4's `Sigmoid`!
//! - `linear_attn.norm.weight` is ALWAYS 1-centered (NEVER `+1` shifted), whereas raw-HF backbone
//!   and MTP RMSNorms shift `+1` only when unsanitized `conv1d.weight.shape[-1] != 1`.
//! - `Qwen3-Next` splits `in_proj_qkvz` (`[nk, dn | dn | ratio*dv | ratio*dv]`) and `in_proj_ba`
//!   (`[nk, ratio(b) | ratio(a)]`) strictly per key head (`b` before `a`!).

use std::any::Any;
use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use rumlx_core::{
    ArchitectureId, CoreError, GraphEdge, GraphNode, ModelGraphSpec, TraceRegistry,
};
use rumlx_mlx::kernels::{GpuSamplingConfig, TrellisActivation};
use rumlx_mlx::metallib::has_nax_jit_consecutive;
use rumlx_mlx::nn::{
    DeltaNetCache, Embedding, GatedDeltaNetConfig, GatedDeltaNetLayer, GgufSwitchLinear, KvCache,
    Linear, MaybeQuantizedEmbedding, MaybeQuantizedLinear, OutputGateAct, QuantizedLinear, RmsNorm,
    RmsNormConfig, RmsNormGated, SharedMlp, SwitchGlu, SwitchLinear, normalize_conv1d_weight,
};
use rumlx_mlx::{
    Dtype, GgufArchive, GgufEmbedding, GgufQuantFormat, GgufTensorClass, GgufTiledVHeadRowOrder,
    LinearWeightKind, MlxArray, MlxError, QuantMode, SafetensorsLoader, eval, fast, ops,
};
use serde_json::Value;

use crate::config::{EosTokenId, LayerType, LlmEffectiveParams};
use crate::qwen4::model::{LogitsMode, permute_qwen4exp_gdn_v_heads_grouped};
use crate::tokenizer::{
    QWEN35_DEFAULT_ENDOFTEXT_ID, QWEN35_DEFAULT_IM_END_ID, Qwen35ChatAdapter,
};
use crate::traits::{
    GenericDraftOutput, HiddenTap, HiddenTapKind, LlmCache, LlmForwardOutput,
    LlmModel, LlmModelInfo, ModelChatAdapter, PrefixSnapshot, SpeculativeCapability,
    SpeculativeDraftState,
};

// ============================================================================
// 1. YaRN 1M RoPE Scaling (`rope_utils.py` + `qwen35_yarn.py`)
// ============================================================================

/// Static YaRN RoPE parameters for extending Qwen3.5/3.6/3.8 context up to 1M tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen35YarnParams {
    pub factor: f32,
    pub original_max_position_embeddings: usize,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub mscale: f32,
    pub mscale_all_dim: f32,
}

impl Default for Qwen35YarnParams {
    fn default() -> Self {
        Self {
            factor: 1.0,
            original_max_position_embeddings: 262_144,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 1.0,
            mscale_all_dim: 0.0,
        }
    }
}

/// Computes exact `YarnRoPE` `(freqs, attention_mscale)` matching
/// `3rd/mlx-audio/mlx_audio/lm/models/rope_utils.py:129-184` and `qwen35_yarn.py`.
///
/// Returned `freqs` has length `dims / 2` for direct use in `fast::rope(..., base=None, freqs=Some(&freqs))`.
#[allow(clippy::too_many_arguments)]
pub fn compute_yarn_rope_freqs(
    dims: usize,
    base: f32,
    scaling_factor: f32,
    original_max_position_embeddings: usize,
    beta_fast: f32,
    beta_slow: f32,
    mscale: f32,
    mscale_all_dim: f32,
) -> (Vec<f32>, f32) {
    let half = dims / 2;
    let dims_f = dims as f64;
    let base_f = base as f64;
    let factor_f = scaling_factor as f64;
    let orig_f = (original_max_position_embeddings.max(1)) as f64;

    let find_corr_dim = |num_rot: f64| -> f64 {
        (dims_f * (orig_f / (num_rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base_f.ln())
    };
    let low = find_corr_dim(beta_fast as f64).floor().max(0.0);
    let mut high = find_corr_dim(beta_slow as f64)
        .ceil()
        .min((dims.saturating_sub(1)) as f64);
    if (high - low).abs() < 1e-12 {
        high += 0.001;
    }

    let get_mscale = |scale: f64, m: f64| -> f64 {
        if scale <= 1.0 {
            1.0
        } else {
            0.1 * m * scale.ln() + 1.0
        }
    };
    let eff_mscale = (get_mscale(factor_f, mscale as f64)
        / get_mscale(factor_f, mscale_all_dim as f64)) as f32;

    let mut freqs = Vec::with_capacity(half);
    for i in 0..half {
        let freq_extra = base_f.powf((2.0 * (i as f64)) / dims_f);
        let freq_inter = factor_f * freq_extra;
        let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
        let mask = 1.0 - ramp;
        let freq = (freq_inter * freq_extra) / (freq_inter * mask + freq_extra * (1.0 - mask));
        freqs.push(freq as f32);
    }
    (freqs, eff_mscale)
}

#[derive(Debug, Clone)]
pub struct Qwen35Rope {
    pub dims: i32,
    pub base: f32,
    pub yarn_freqs: Option<MlxArray>,
    pub mscale: f32,
}

impl Qwen35Rope {
    pub fn new(dims: i32, base: f32, yarn: Option<Qwen35YarnParams>) -> Result<Self, MlxError> {
        if let Some(y) = yarn
            && y.factor > 1.0
        {
            let (freqs, mscale) = compute_yarn_rope_freqs(
                dims as usize,
                base,
                y.factor,
                y.original_max_position_embeddings,
                y.beta_fast,
                y.beta_slow,
                y.mscale,
                y.mscale_all_dim,
            );
            let freqs_arr = MlxArray::from_slice_f32(&freqs, &[freqs.len() as i32])?;
            return Ok(Self {
                dims,
                base,
                yarn_freqs: Some(freqs_arr),
                mscale,
            });
        }
        Ok(Self {
            dims,
            base,
            yarn_freqs: None,
            mscale: 1.0,
        })
    }

    pub fn forward(&self, x: &MlxArray, offset: i32) -> Result<MlxArray, MlxError> {
        let x_in = if (self.mscale - 1.0).abs() > 1e-6 {
            let d = x.dim(-1);
            let scale_arr = MlxArray::from_f32(self.mscale).astype(x.dtype())?;
            if self.dims >= d {
                x.mul(&scale_arr)?
            } else {
                let rot = x.slice_axis(-1, 0, self.dims)?.mul(&scale_arr)?;
                let pass = x.slice_axis(-1, self.dims, d)?;
                ops::concatenate(&[&rot, &pass], -1)?
            }
        } else {
            x.clone()
        };
        if let Some(ref freqs) = self.yarn_freqs {
            fast::rope(&x_in, self.dims, false, None, 1.0, offset, Some(freqs))
        } else {
            fast::rope(&x_in, self.dims, false, Some(self.base), 1.0, offset, None)
        }
    }
}

// ============================================================================
// 2. Qwen3-Next Exact Per-Key-Head `in_proj_qkvz` + `in_proj_ba` Splitting
// ============================================================================

/// Exact per-key-head split for `Qwen3-Next`'s fused `in_proj_qkvz` and `in_proj_ba`
/// outputs (`3rd/mlx-audio/mlx_audio/lm/models/qwen3_next.py:215-236`).
///
/// Layout per key head `kh in 0..nk` (`ratio = nv / nk`):
/// - `mixed_qkvz`: `[B, S, nk * (2*dn + 2*ratio*dv)]` -> `[q(dn), k(dn), v(ratio*dv), z(ratio*dv)]`
/// - `mixed_ba`: `[B, S, nk * (2*ratio)]` -> `[b(ratio), a(ratio)]` (**`b` precedes `a`!**)
///
/// Returns `(qkv [B, S, 2*nk*dn + nv*dv], z [B, S, nv*dv], a [B, S, nv], b [B, S, nv])`.
pub fn split_qwen3_next_qkvz_ba(
    mixed_qkvz: &MlxArray,
    mixed_ba: &MlxArray,
    nk: i32,
    dn: i32,
    nv: i32,
    dv: i32,
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), MlxError> {
    if nk <= 0 || dn <= 0 || nv <= 0 || dv <= 0 || nv % nk != 0 {
        return Err(MlxError::InvalidArg(format!(
            "invalid Qwen3-Next GDN geometry nk={nk}, dn={dn}, nv={nv}, dv={dv}"
        )));
    }
    let ratio = nv / nk;
    let expected_qkvz = 2 * nk * dn + 2 * nv * dv;
    let expected_ba = 2 * nv;
    let q_shape = mixed_qkvz.shape();
    let ba_shape = mixed_ba.shape();
    if q_shape.len() != 3
        || ba_shape.len() != 3
        || q_shape[0] != ba_shape[0]
        || q_shape[1] != ba_shape[1]
        || q_shape[2] != expected_qkvz
        || ba_shape[2] != expected_ba
    {
        return Err(MlxError::ShapeMismatch(format!(
            "split_qwen3_next_qkvz_ba shape mismatch: qkvz={q_shape:?} (expected [B,S,{expected_qkvz}]), ba={ba_shape:?} (expected [B,S,{expected_ba}])"
        )));
    }

    let b_sz = q_shape[0];
    let s_len = q_shape[1];
    let group_qkvz = 2 * dn + 2 * ratio * dv;
    let key_dim = nk * dn;
    let val_dim = nv * dv;

    let qkvz_g = mixed_qkvz.reshape(&[b_sz, s_len, nk, group_qkvz])?;
    let q = qkvz_g
        .slice_axis(-1, 0, dn)?
        .reshape(&[b_sz, s_len, key_dim])?;
    let k = qkvz_g
        .slice_axis(-1, dn, 2 * dn)?
        .reshape(&[b_sz, s_len, key_dim])?;
    let v_end = 2 * dn + ratio * dv;
    let v = qkvz_g
        .slice_axis(-1, 2 * dn, v_end)?
        .reshape(&[b_sz, s_len, val_dim])?;
    let z = qkvz_g
        .slice_axis(-1, v_end, group_qkvz)?
        .reshape(&[b_sz, s_len, val_dim])?;
    let qkv = ops::concatenate(&[&q, &k, &v], -1)?;

    let ba_g = mixed_ba.reshape(&[b_sz, s_len, nk, 2 * ratio])?;
    let b = ba_g
        .slice_axis(-1, 0, ratio)?
        .reshape(&[b_sz, s_len, nv])?;
    let a = ba_g
        .slice_axis(-1, ratio, 2 * ratio)?
        .reshape(&[b_sz, s_len, nv])?;

    Ok((qkv, z, a, b))
}

fn gather_rows_maybe_quantized(
    lin: &MaybeQuantizedLinear,
    row_indices: &[i32],
) -> Result<Option<MaybeQuantizedLinear>, MlxError> {
    let idx = MlxArray::from_slice_i32(row_indices, &[row_indices.len() as i32])?;
    match lin {
        MaybeQuantizedLinear::Dense(l) => {
            let w = ops::take_axis(&l.weight, &idx, 0)?.contiguous()?;
            let bias = match &l.bias {
                Some(b) => Some(ops::take_axis(b, &idx, 0)?.contiguous()?),
                None => None,
            };
            Ok(Some(MaybeQuantizedLinear::Dense(Linear::from_weights(w, bias))))
        }
        MaybeQuantizedLinear::Quantized(ql) => {
            let w = ops::take_axis(&ql.weight, &idx, 0)?.contiguous()?;
            let s = ops::take_axis(&ql.scales, &idx, 0)?.contiguous()?;
            let biases = match &ql.biases {
                Some(b) => Some(ops::take_axis(b, &idx, 0)?.contiguous()?),
                None => None,
            };
            let bias = match &ql.bias {
                Some(b) => Some(ops::take_axis(b, &idx, 0)?.contiguous()?),
                None => None,
            };
            Ok(Some(MaybeQuantizedLinear::Quantized(
                QuantizedLinear::from_parts_with_global_scale(
                    w,
                    s,
                    biases,
                    bias,
                    ql.global_scale.clone(),
                    ql.group_size,
                    ql.bits,
                    ql.mode,
                ),
            )))
        }
        // Non-row-splittable carriers (oQh / Trellis / GGUF) use the exact runtime splitter.
        _ => Ok(None),
    }
}

/// Attempts load-time row-exact splitting of `Qwen3-Next` `in_proj_qkvz` + `in_proj_ba` into
/// `(in_proj_qkv, in_proj_z, in_proj_a, in_proj_b)` so standard Phase 1 fused GDN runs at full speed.
/// Returns `Ok(None)` for carriers that cannot be row-gathered (caller keeps runtime splitter).
#[allow(clippy::type_complexity)]
pub fn try_split_qwen3_next_projections_at_load(
    in_proj_qkvz: &Qwen35Linear,
    in_proj_ba: &Qwen35Linear,
    nk: i32,
    dn: i32,
    nv: i32,
    dv: i32,
) -> Result<
    Option<(
        MaybeQuantizedLinear,
        MaybeQuantizedLinear,
        MaybeQuantizedLinear,
        MaybeQuantizedLinear,
    )>,
    MlxError,
> {
    if in_proj_qkvz.post_scale.is_some() || in_proj_ba.post_scale.is_some() {
        return Ok(None);
    }
    if nk <= 0 || dn <= 0 || nv <= 0 || dv <= 0 || nv % nk != 0 {
        return Err(MlxError::InvalidArg(format!(
            "invalid Qwen3-Next GDN geometry nk={nk}, dn={dn}, nv={nv}, dv={dv}"
        )));
    }
    let ratio = nv / nk;
    let group_qkvz = 2 * dn + 2 * ratio * dv;
    let v_len = ratio * dv;

    let mut q_rows = Vec::with_capacity((nk * dn) as usize);
    let mut k_rows = Vec::with_capacity((nk * dn) as usize);
    let mut v_rows = Vec::with_capacity((nv * dv) as usize);
    let mut z_rows = Vec::with_capacity((nv * dv) as usize);
    for kh in 0..nk {
        let base = kh * group_qkvz;
        for r in 0..dn {
            q_rows.push(base + r);
        }
        for r in dn..2 * dn {
            k_rows.push(base + r);
        }
        for r in 2 * dn..2 * dn + v_len {
            v_rows.push(base + r);
        }
        for r in 2 * dn + v_len..group_qkvz {
            z_rows.push(base + r);
        }
    }
    let mut qkv_rows = Vec::with_capacity(q_rows.len() + k_rows.len() + v_rows.len());
    qkv_rows.extend_from_slice(&q_rows);
    qkv_rows.extend_from_slice(&k_rows);
    qkv_rows.extend_from_slice(&v_rows);

    let mut b_rows = Vec::with_capacity(nv as usize);
    let mut a_rows = Vec::with_capacity(nv as usize);
    for kh in 0..nk {
        let base = kh * (2 * ratio);
        for r in 0..ratio {
            b_rows.push(base + r);
        }
        for r in ratio..2 * ratio {
            a_rows.push(base + r);
        }
    }

    let (Some(qkv_lin), Some(z_lin), Some(a_lin), Some(b_lin)) = (
        gather_rows_maybe_quantized(&in_proj_qkvz.inner, &qkv_rows)?,
        gather_rows_maybe_quantized(&in_proj_qkvz.inner, &z_rows)?,
        gather_rows_maybe_quantized(&in_proj_ba.inner, &a_rows)?,
        gather_rows_maybe_quantized(&in_proj_ba.inner, &b_rows)?,
    ) else {
        return Ok(None);
    };
    Ok(Some((qkv_lin, z_lin, a_lin, b_lin)))
}

// ============================================================================
// 3. ModelOpt FP8/NVFP4 Mixed & Qwen3.8 Block-FP8 Linear Wrapper
// ============================================================================

/// Decodes an IEEE FP8 E4M3FN byte to `f32` (exact match to MLX `mx.from_fp8`).
#[inline]
fn decode_fp8_e4m3fn(byte: u8) -> f32 {
    let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((byte >> 3) & 0x0F) as i32;
    let mant = (byte & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 8.0) * 2.0f32.powi(-6)
    } else if exp == 15 && (byte & 0x07) == 7 {
        f32::NAN
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
}

/// Expands a Qwen3.8 128×128 block-FP8 weight + `.weight_scale_inv` grid into dense `BF16`
/// (`3rd/omlx/omlx/patches/mlx_vlm_mtp/qwen38_fp8.py`).
pub fn dequantize_qwen38_block_fp8(
    weight_u8: &MlxArray,
    scale_inv: &MlxArray,
    target_dtype: Dtype,
) -> Result<MlxArray, MlxError> {
    const BLOCK: usize = 128;
    let w_shape = weight_u8.shape();
    let s_shape = scale_inv.shape();
    if w_shape.len() != 2 || s_shape.len() != 2 {
        return Err(MlxError::ShapeMismatch(format!(
            "Qwen3.8 block-FP8 expects 2D weight & scale_inv, got {w_shape:?} & {s_shape:?}"
        )));
    }
    let rows = w_shape[0] as usize;
    let cols = w_shape[1] as usize;
    let exp_sr = rows.div_ceil(BLOCK);
    let exp_sc = cols.div_ceil(BLOCK);
    if s_shape[0] as usize != exp_sr || s_shape[1] as usize != exp_sc {
        return Err(MlxError::ShapeMismatch(format!(
            "invalid Qwen3.8 FP8 scale_inv shape {s_shape:?}; expected [{exp_sr}, {exp_sc}]"
        )));
    }
    let w_u8 = if weight_u8.dtype() == Dtype::UInt8 {
        weight_u8.clone()
    } else {
        ops::view(weight_u8, Dtype::UInt8)?
    };
    let s_f32 = scale_inv.astype(Dtype::Float32)?;
    eval(&[&w_u8, &s_f32])?;
    let raw_bytes = w_u8.to_vec_u8()?;
    let scales = s_f32.to_vec_f32()?;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let sr = r / BLOCK;
        let row_off = r * cols;
        for c in 0..cols {
            let sc = c / BLOCK;
            out[row_off + c] = decode_fp8_e4m3fn(raw_bytes[row_off + c]) * scales[sr * exp_sc + sc];
        }
    }
    let arr = MlxArray::from_slice_f32(&out, &[rows as i32, cols as i32])?;
    arr.astype(target_dtype)
}

/// Linear projection supporting all standard MLX / `oQh` / `Trellis` / `GGUF` carriers plus
/// exact ModelOpt mixed precision (`scaled_mxfp8_channel` & `scaled_nvfp4` from
/// `3rd/omlx/omlx/patches/qwen38_modelopt_mixed.py`) and Qwen3.8 128×128 block-FP8.
#[derive(Debug, Clone)]
pub struct Qwen35Linear {
    pub inner: MaybeQuantizedLinear,
    /// Optional post-matmul scale (`[out_features]` for ModelOpt channel-FP8 or scalar for
    /// ModelOpt NVFP4 `1 / weight_global_scale`). Applied strictly AFTER `quantized_matmul`.
    pub post_scale: Option<MlxArray>,
    pub post_bias: Option<MlxArray>,
}

impl Qwen35Linear {
    pub fn from_inner(inner: MaybeQuantizedLinear) -> Self {
        Self {
            inner,
            post_scale: None,
            post_bias: None,
        }
    }

    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let mut y = self.inner.forward(x)?;
        if let Some(ref sc) = self.post_scale {
            let sc_t = if sc.dtype() == y.dtype() {
                sc.clone()
            } else {
                sc.astype(y.dtype())?
            };
            y = y.mul(&sc_t)?;
        }
        if let Some(ref b) = self.post_bias {
            let b_t = if b.dtype() == y.dtype() {
                b.clone()
            } else {
                b.astype(y.dtype())?
            };
            y = y.add(&b_t)?;
        }
        Ok(y)
    }

    /// Loads a projection from `SafetensorsLoader`, transparently handling:
    /// 1. ModelOpt `scaled_nvfp4` (`weight_packed` + `weight_scale` + `weight_global_scale`)
    /// 2. ModelOpt `scaled_mxfp8_channel` (`weight` uint8 + `weight_scale` float[O])
    /// 3. Qwen3.8 block-FP8 (`weight` uint8 + `weight_scale_inv` 2D)
    /// 4. Standard MLX Dense / Affine / MXFP4 / NVFP4 / MXFP8 / oQh v1 / Trellis v2
    pub fn load_from_safetensors(
        loader: &SafetensorsLoader,
        prefix: &str,
        allow_bias: bool,
    ) -> Result<Self, MlxError> {
        let bias = if allow_bias {
            loader.load_tensor_opt(&format!("{prefix}.bias"))?
        } else {
            None
        };

        // 1. ModelOpt scaled_nvfp4 (`qwen38_modelopt_mixed.py:294-325`)
        let packed_key = format!("{prefix}.weight_packed");
        if loader.contains(&packed_key) {
            let packed = loader.load_tensor(&packed_key)?;
            let scales = loader.load_tensor(&format!("{prefix}.weight_scale"))?;
            let divisor = loader.load_tensor(&format!("{prefix}.weight_global_scale"))?;
            if packed.dtype() != Dtype::UInt8
                || scales.dtype() != Dtype::UInt8
                || packed.dim(-1) % 4 != 0
                || packed.dim(-1) != scales.dim(-1) * 8
            {
                return Err(MlxError::ShapeMismatch(format!(
                    "ModelOpt NVFP4 geometry/dtype mismatch at '{prefix}': packed={:?}({:?}), scales={:?}({:?})",
                    packed.shape(),
                    packed.dtype(),
                    scales.shape(),
                    scales.dtype()
                )));
            }
            let w_u32 = ops::view(&packed, Dtype::UInt32)?;
            let post_scale = MlxArray::from_f32(1.0)
                .div(&divisor.astype(Dtype::Float32)?)?
                .reshape(&[])?;
            let ql = QuantizedLinear::from_parts(
                w_u32,
                scales,
                None,
                None,
                16,
                4,
                QuantMode::Nvfp4,
            );
            return Ok(Self {
                inner: MaybeQuantizedLinear::Quantized(ql),
                post_scale: Some(post_scale),
                post_bias: bias,
            });
        }

        // 2. ModelOpt scaled_mxfp8_channel (`qwen38_modelopt_mixed.py:327-348`)
        let w_key = format!("{prefix}.weight");
        let ws_key = format!("{prefix}.weight_scale");
        if loader.contains(&w_key) && loader.contains(&ws_key) {
            let fp8 = loader.load_tensor(&w_key)?;
            let wscale = loader.load_tensor(&ws_key)?;
            if fp8.dtype() == Dtype::UInt8
                && fp8.ndim() == 2
                && fp8.dim(1) % 32 == 0
                && wscale.size() == fp8.dim(0) as usize
            {
                let out_f = fp8.dim(0);
                let in_f = fp8.dim(1);
                let w_u32 = ops::view(&fp8, Dtype::UInt32)?;
                let unit_scales = MlxArray::full(&[out_f, in_f / 32], 127.0, Dtype::Float32)?
                    .astype(Dtype::UInt8)?;
                let ql = QuantizedLinear::from_parts(
                    w_u32,
                    unit_scales,
                    None,
                    None,
                    32,
                    8,
                    QuantMode::Mxfp8,
                );
                return Ok(Self {
                    inner: MaybeQuantizedLinear::Quantized(ql),
                    post_scale: Some(wscale.reshape(&[out_f])?),
                    post_bias: bias,
                });
            }
        }

        // 3. Qwen3.8 block-FP8 (`qwen38_fp8.py`)
        let wsi_key = format!("{prefix}.weight_scale_inv");
        if loader.contains(&w_key) && loader.contains(&wsi_key) {
            let fp8 = loader.load_tensor(&w_key)?;
            let scale_inv = loader.load_tensor(&wsi_key)?;
            let dense_w = dequantize_qwen38_block_fp8(&fp8, &scale_inv, Dtype::BFloat16)?;
            return Ok(Self::from_inner(MaybeQuantizedLinear::Dense(
                Linear::from_weights(dense_w, bias),
            )));
        }

        // 4. Standard MLX / oQh / Trellis carriers
        let lin = loader.load_linear(prefix)?;
        Ok(Self::from_inner(lin))
    }

    pub fn into_inner_if_unscaled(self) -> Option<MaybeQuantizedLinear> {
        if self.post_scale.is_none() && self.post_bias.is_none() {
            Some(self.inner)
        } else {
            None
        }
    }
}

// ============================================================================
// 4. Configuration (`qwen3_5`, `qwen3_5_moe`, `qwen3_next`, GGUF `qwen35`/`qwen35moe`)
// ============================================================================

/// Selects which backbone hidden-state tap Qwen3.5 Lightning MTP consumes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Qwen35MtpHiddenVariant {
    /// Native HF / Qwen3.5 / Qwen3.6 MTP (`3rd/omlx/.../qwen35_model.py:491-494`).
    #[default]
    PreFinalNorm,
    /// MTPLX calibrated post-final-norm MTP (`3rd/omlx/omlx/oq.py:2144`).
    PostFinalNorm,
}

/// Optional Vision ViT config for Qwen3.5/3.6/3.8 VLMs (including Qwen3.6 nested layout).
#[derive(Debug, Clone)]
pub struct Qwen35VisionConfig {
    pub hidden_size: usize,
    pub out_hidden_size: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub in_channels: usize,
}

impl Qwen35VisionConfig {
    pub fn from_json_value(v: &Value) -> Option<Self> {
        let obj = v.as_object()?;
        let get = |k: &str, d: usize| obj.get(k).and_then(Value::as_u64).map(|x| x as usize).unwrap_or(d);
        Some(Self {
            hidden_size: get("hidden_size", 1152),
            out_hidden_size: get("out_hidden_size", 3584),
            depth: get("depth", 27),
            num_heads: get("num_heads", 16),
            patch_size: get("patch_size", 16),
            temporal_patch_size: get("temporal_patch_size", 2),
            spatial_merge_size: get("spatial_merge_size", 2),
            in_channels: get("in_channels", 3),
        })
    }
}

/// Unified configuration for `qwen3_5`, `qwen3_5_moe`, `qwen3_next`, and GGUF `qwen35`/`qwen35moe`.
#[derive(Debug, Clone)]
pub struct Qwen35Config {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub full_attention_interval: usize,
    pub layer_types: Vec<LayerType>,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub decoder_sparse_step: usize,
    pub mlp_only_layers: Vec<usize>,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    pub attention_bias: bool,
    pub tie_word_embeddings: bool,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub yarn: Option<Qwen35YarnParams>,
    pub mtp_num_hidden_layers: usize,
    pub mtp_num_experts: Option<usize>,
    pub mtp_num_experts_per_tok: Option<usize>,
    pub mtp_hidden_variant: Qwen35MtpHiddenVariant,
    pub vision_config: Option<Qwen35VisionConfig>,
    pub eos_token_ids: Vec<u32>,
    pub image_token_id: Option<u32>,
}

impl Qwen35Config {
    pub fn from_model_dir(model_dir: &Path) -> Result<Self, MlxError> {
        let cfg_path = model_dir.join("config.json");
        let raw = fs::read_to_string(&cfg_path).map_err(|e| {
            MlxError::Core(CoreError::InvalidConfig(format!(
                "failed to read {}: {e}",
                cfg_path.display()
            )))
        })?;
        let val: Value = serde_json::from_str(&raw)?;
        let mut cfg = Self::from_json_value(&val)?;
        // Check optional MTPLX runtime contract file for `post_norm` hidden variant.
        let mtplx_path = model_dir.join("mtplx_runtime.json");
        if mtplx_path.is_file()
            && let Ok(rt_raw) = fs::read_to_string(&mtplx_path)
            && let Ok(rt_val) = serde_json::from_str::<Value>(&rt_raw)
            && rt_val
                .get("base_hidden_variant")
                .or_else(|| rt_val.get("hidden_variant"))
                .and_then(Value::as_str)
                .is_some_and(|s| s.eq_ignore_ascii_case("post_norm"))
        {
            cfg.mtp_hidden_variant = Qwen35MtpHiddenVariant::PostFinalNorm;
        }
        Ok(cfg)
    }

    pub fn from_json_value(root: &Value) -> Result<Self, MlxError> {
        let tc = root
            .get("text_config")
            .filter(|v| v.is_object())
            .unwrap_or(root);

        let get_usize = |keys: &[&str], default: usize| -> usize {
            for &k in keys {
                if let Some(v) = tc.get(k).or_else(|| root.get(k)).and_then(Value::as_u64) {
                    return v as usize;
                }
            }
            default
        };
        let get_f32 = |keys: &[&str], default: f32| -> f32 {
            for &k in keys {
                if let Some(v) = tc.get(k).or_else(|| root.get(k)).and_then(Value::as_f64) {
                    return v as f32;
                }
            }
            default
        };
        let get_bool = |keys: &[&str], default: bool| -> bool {
            for &k in keys {
                if let Some(v) = tc.get(k).or_else(|| root.get(k)).and_then(Value::as_bool) {
                    return v;
                }
            }
            default
        };

        let model_type = tc
            .get("model_type")
            .or_else(|| root.get("model_type"))
            .and_then(Value::as_str)
            .unwrap_or("qwen3_5")
            .to_string();

        let vocab_size = get_usize(&["vocab_size"], 248_320);
        let hidden_size = get_usize(&["hidden_size"], 4096);
        let intermediate_size = get_usize(&["intermediate_size"], 14_336);
        let num_hidden_layers = get_usize(&["num_hidden_layers"], 32);
        let num_attention_heads = get_usize(&["num_attention_heads"], 16);
        let num_key_value_heads = get_usize(&["num_key_value_heads"], 4);
        let head_dim = get_usize(
            &["head_dim"],
            (hidden_size / num_attention_heads.max(1)).max(1),
        );
        let rms_norm_eps = get_f32(&["rms_norm_eps"], 1e-6);
        let max_position_embeddings = get_usize(&["max_position_embeddings"], 262_144);
        let full_attention_interval = get_usize(&["full_attention_interval"], 4).max(1);

        let layer_types = if let Some(arr) = tc.get("layer_types").and_then(Value::as_array) {
            arr.iter()
                .map(|v| match v.as_str().unwrap_or("linear_attention") {
                    "full_attention" => LayerType::FullAttention,
                    _ => LayerType::LinearAttention,
                })
                .collect()
        } else {
            (0..num_hidden_layers)
                .map(|i| {
                    if (i + 1) % full_attention_interval == 0 {
                        LayerType::FullAttention
                    } else {
                        LayerType::LinearAttention
                    }
                })
                .collect()
        };

        let linear_num_key_heads = get_usize(&["linear_num_key_heads"], 16);
        let linear_num_value_heads = get_usize(&["linear_num_value_heads"], 32);
        let linear_key_head_dim = get_usize(&["linear_key_head_dim"], 128);
        let linear_value_head_dim = get_usize(&["linear_value_head_dim"], 128);
        let linear_conv_kernel_dim = get_usize(&["linear_conv_kernel_dim"], 4);

        let num_experts = get_usize(&["num_experts"], 0);
        let num_experts_per_tok = get_usize(&["num_experts_per_tok"], if num_experts > 0 { 8 } else { 0 });
        let decoder_sparse_step = get_usize(&["decoder_sparse_step"], 1).max(1);
        let mlp_only_layers: Vec<usize> = tc
            .get("mlp_only_layers")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect())
            .unwrap_or_default();
        let moe_intermediate_size = get_usize(&["moe_intermediate_size"], intermediate_size);
        let shared_expert_intermediate_size = get_usize(&["shared_expert_intermediate_size"], 0);
        let default_norm_topk = !model_type.eq_ignore_ascii_case("qwen3_next");
        let norm_topk_prob = get_bool(&["norm_topk_prob"], default_norm_topk);
        let attention_bias = get_bool(&["attention_bias"], false);
        let tie_word_embeddings = get_bool(&["tie_word_embeddings"], false);

        let rope_obj = tc
            .get("rope_parameters")
            .or_else(|| tc.get("rope_scaling"))
            .filter(|v| v.is_object());
        let rope_theta = rope_obj
            .and_then(|o| o.get("rope_theta").and_then(Value::as_f64))
            .map(|x| x as f32)
            .unwrap_or_else(|| get_f32(&["rope_theta"], 10_000_000.0));
        let partial_rotary_factor = rope_obj
            .and_then(|o| o.get("partial_rotary_factor").and_then(Value::as_f64))
            .map(|x| x as f32)
            .unwrap_or_else(|| get_f32(&["partial_rotary_factor"], 0.25));

        let yarn = rope_obj.and_then(|o| {
            let rtype = o
                .get("type")
                .or_else(|| o.get("rope_type"))
                .and_then(Value::as_str)?;
            if !rtype.eq_ignore_ascii_case("yarn") {
                return None;
            }
            let factor = o.get("factor").and_then(Value::as_f64).unwrap_or(1.0) as f32;
            let orig = o
                .get("original_max_position_embeddings")
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .unwrap_or(max_position_embeddings);
            let beta_fast = o.get("beta_fast").and_then(Value::as_f64).unwrap_or(32.0) as f32;
            let beta_slow = o.get("beta_slow").and_then(Value::as_f64).unwrap_or(1.0) as f32;
            let mscale = o.get("mscale").and_then(Value::as_f64).unwrap_or(1.0) as f32;
            let mscale_all_dim =
                o.get("mscale_all_dim").and_then(Value::as_f64).unwrap_or(0.0) as f32;
            Some(Qwen35YarnParams {
                factor,
                original_max_position_embeddings: orig,
                beta_fast,
                beta_slow,
                mscale,
                mscale_all_dim,
            })
        });

        let mtp_num_hidden_layers = get_usize(&["mtp_num_hidden_layers", "num_nextn_predict_layers"], 0);
        let mtp_num_experts = tc
            .get("mtp_num_experts")
            .and_then(Value::as_u64)
            .map(|x| x as usize);
        let mtp_num_experts_per_tok = tc
            .get("mtp_num_experts_per_tok")
            .and_then(Value::as_u64)
            .map(|x| x as usize);
        let mtp_hidden_variant = tc
            .get("mtp_hidden_variant")
            .and_then(Value::as_str)
            .map(|s| {
                if s.eq_ignore_ascii_case("post_norm") {
                    Qwen35MtpHiddenVariant::PostFinalNorm
                } else {
                    Qwen35MtpHiddenVariant::PreFinalNorm
                }
            })
            .unwrap_or(Qwen35MtpHiddenVariant::PreFinalNorm);

        let vision_config = root
            .get("vision_config")
            .and_then(Qwen35VisionConfig::from_json_value);

        let eos_token_ids = tc
            .get("eos_token_id")
            .or_else(|| root.get("eos_token_id"))
            .and_then(|v| serde_json::from_value::<EosTokenId>(v.clone()).ok())
            .map(|e| {
                e.as_vec()
                    .into_iter()
                    .filter(|&x| x >= 0)
                    .map(|x| x as u32)
                    .collect::<Vec<_>>()
            })
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec![QWEN35_DEFAULT_IM_END_ID, QWEN35_DEFAULT_ENDOFTEXT_ID]);

        let image_token_id = root
            .get("image_token_id")
            .or_else(|| tc.get("image_token_id"))
            .and_then(Value::as_u64)
            .map(|x| x as u32);

        Ok(Self {
            model_type,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            max_position_embeddings,
            full_attention_interval,
            layer_types,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            num_experts,
            num_experts_per_tok,
            decoder_sparse_step,
            mlp_only_layers,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            norm_topk_prob,
            attention_bias,
            tie_word_embeddings,
            rope_theta,
            partial_rotary_factor,
            yarn,
            mtp_num_hidden_layers,
            mtp_num_experts,
            mtp_num_experts_per_tok,
            mtp_hidden_variant,
            vision_config,
            eos_token_ids,
            image_token_id,
        })
    }

    /// Parses GGUF metadata for `general.architecture` in `{"qwen35", "qwen35moe"}`.
    pub fn from_gguf(archive: &GgufArchive) -> Result<Self, MlxError> {
        let idx = archive.index();
        let arch = idx.architecture().unwrap_or("qwen35").to_string();
        let p = arch.as_str();
        let is_moe = p == "qwen35moe";

        let u_get = |suffix: &str, default: usize| -> usize {
            idx.get_u64(&format!("{p}.{suffix}"))
                .map(|v| v as usize)
                .unwrap_or(default)
        };
        let f_get = |suffix: &str, default: f32| -> f32 {
            idx.get_f64(&format!("{p}.{suffix}"))
                .map(|v| v as f32)
                .unwrap_or(default)
        };

        let hidden_size = u_get("embedding_length", 2048);
        let num_hidden_layers = u_get("block_count", 40);
        let intermediate_size = u_get("feed_forward_length", hidden_size * 3);
        let num_attention_heads = u_get("attention.head_count", 16);
        let num_key_value_heads = u_get("attention.head_count_kv", 2);
        let head_dim = u_get("attention.key_length", 256);
        let rms_norm_eps = f_get("attention.layer_norm_rms_epsilon", 1e-6);
        let max_position_embeddings = u_get("context_length", 262_144);
        let full_attention_interval = u_get("full_attention_interval", 4).max(1);
        let rope_theta = f_get("rope.freq_base", 10_000_000.0);
        let rope_dim = u_get("rope.dimension_count", head_dim / 4);
        let partial_rotary_factor = (rope_dim as f32) / (head_dim.max(1) as f32);

        let linear_conv_kernel_dim = u_get("ssm.conv_kernel", 4);
        let linear_num_key_heads = u_get("ssm.group_count", 16);
        let linear_key_head_dim = u_get("ssm.state_size", 128);
        let linear_num_value_heads = u_get("ssm.time_step_rank", 32);
        let inner_size = u_get("ssm.inner_size", linear_num_value_heads * linear_key_head_dim);
        let linear_value_head_dim = (inner_size / linear_num_value_heads.max(1)).max(1);

        let num_experts = if is_moe { u_get("expert_count", 256) } else { 0 };
        let num_experts_per_tok = if is_moe { u_get("expert_used_count", 8) } else { 0 };
        let moe_intermediate_size = u_get("expert_feed_forward_length", 512);
        let shared_expert_intermediate_size =
            u_get("expert_shared_feed_forward_length", if is_moe { moe_intermediate_size } else { 0 });

        let vocab_size = idx
            .tensor("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .map(|v| v as usize)
            .unwrap_or(248_320);

        let yarn = idx
            .get_str(&format!("{p}.rope.scaling.type"))
            .filter(|s| s.eq_ignore_ascii_case("yarn"))
            .map(|_| Qwen35YarnParams {
                factor: f_get("rope.scaling.factor", 1.0),
                original_max_position_embeddings: u_get(
                    "rope.scaling.original_context_length",
                    max_position_embeddings,
                ),
                ..Qwen35YarnParams::default()
            });

        let layer_types = (0..num_hidden_layers)
            .map(|i| {
                if (i + 1) % full_attention_interval == 0 {
                    LayerType::FullAttention
                } else {
                    LayerType::LinearAttention
                }
            })
            .collect();

        let tie_word_embeddings = idx.tensor("output.weight").is_none();
        let eos = idx
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| vec![v as u32])
            .unwrap_or_else(|| vec![QWEN35_DEFAULT_IM_END_ID, QWEN35_DEFAULT_ENDOFTEXT_ID]);

        Ok(Self {
            model_type: arch,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            max_position_embeddings,
            full_attention_interval,
            layer_types,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            num_experts,
            num_experts_per_tok,
            decoder_sparse_step: 1,
            mlp_only_layers: Vec::new(),
            moe_intermediate_size,
            shared_expert_intermediate_size,
            norm_topk_prob: true,
            attention_bias: false,
            tie_word_embeddings,
            rope_theta,
            partial_rotary_factor,
            yarn,
            mtp_num_hidden_layers: 0,
            mtp_num_experts: None,
            mtp_num_experts_per_tok: None,
            mtp_hidden_variant: Qwen35MtpHiddenVariant::PreFinalNorm,
            vision_config: None,
            eos_token_ids: eos,
            image_token_id: None,
        })
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.num_experts > 0
            && !self.mlp_only_layers.contains(&layer_idx)
            && (layer_idx + 1).is_multiple_of(self.decoder_sparse_step.max(1))
    }

    pub fn rotary_dim(&self) -> i32 {
        (((self.head_dim as f32) * self.partial_rotary_factor).round() as i32)
            .clamp(2, self.head_dim as i32)
            & !1
    }

    /// Enables static YaRN when `context_window > max_position_embeddings` (`qwen35_yarn.py`).
    pub fn with_yarn_context_window(mut self, context_window: usize) -> Self {
        if self.yarn.is_none() && context_window > self.max_position_embeddings && self.max_position_embeddings > 0 {
            let factor = (context_window as f32) / (self.max_position_embeddings as f32);
            self.yarn = Some(Qwen35YarnParams {
                factor,
                original_max_position_embeddings: self.max_position_embeddings,
                ..Qwen35YarnParams::default()
            });
            self.max_position_embeddings = context_window;
        }
        self
    }
}

// ============================================================================
// 5. Layers: Full Attention (`head_dim=256` SDPA + Gated Q), SiLU-GDN, MLP/MoE
// ============================================================================

#[derive(Debug, Clone)]
pub struct Qwen35Attention {
    pub q_proj: Qwen35Linear,
    pub k_proj: Qwen35Linear,
    pub v_proj: Qwen35Linear,
    pub o_proj: Qwen35Linear,
    pub q_norm: RmsNorm,
    pub k_norm: RmsNorm,
    pub rope: Qwen35Rope,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
}

impl Qwen35Attention {
    pub fn forward(&self, x: &MlxArray, cache: &mut KvCache) -> Result<MlxArray, MlxError> {
        let shape = x.shape();
        let b = shape[0];
        let l = shape[1];
        let offset = cache.offset as i32;

        // `q_proj` outputs `[B, L, H_q * head_dim * 2]`, split per-head into `(queries, gate)`.
        let q_proj_out = self.q_proj.forward(x)?;
        let q_split = ops::split(
            &q_proj_out.reshape(&[b, l, self.num_heads, self.head_dim * 2])?,
            2,
            -1,
        )?;
        let queries = self
            .q_norm
            .forward(&q_split[0])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let gate = q_split[1].reshape(&[b, l, self.num_heads * self.head_dim])?;

        let keys = self
            .k_norm
            .forward(
                &self
                    .k_proj
                    .forward(x)?
                    .reshape(&[b, l, self.num_kv_heads, self.head_dim])?,
            )?
            .transpose_axes(&[0, 2, 1, 3])?;
        let values = self
            .v_proj
            .forward(x)?
            .reshape(&[b, l, self.num_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let queries = self.rope.forward(&queries, offset)?;
        let keys = self.rope.forward(&keys, offset)?;
        let (keys, values) = cache.update_and_fetch(&keys, &values)?;

        let mask_mode = if l > 1 { "causal" } else { "" };
        let attn = fast::scaled_dot_product_attention(
            &queries, &keys, &values, self.scale, mask_mode, None, None,
        )?;
        let attn = attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, l, self.num_heads * self.head_dim])?;
        let gated = attn.mul(&ops::sigmoid(&gate)?)?;
        self.o_proj.forward(&gated)
    }
}

/// Gated DeltaNet block supporting both standard Qwen3.5 4-projection layout and
/// `Qwen3-Next` fused `in_proj_qkvz`/`in_proj_ba` (either load-time row-split or runtime split).
#[derive(Debug, Clone)]
pub struct Qwen35CustomDeltaNet {
    pub in_proj_qkvz: Option<Qwen35Linear>,
    pub in_proj_ba: Option<Qwen35Linear>,
    pub in_proj_qkv: Option<Qwen35Linear>,
    pub in_proj_z: Option<Qwen35Linear>,
    pub in_proj_a: Option<Qwen35Linear>,
    pub in_proj_b: Option<Qwen35Linear>,
    pub out_post_scale: Option<MlxArray>,
    pub core: GatedDeltaNetLayer,
}

impl Qwen35CustomDeltaNet {
    fn project(&self, x: &MlxArray) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), MlxError> {
        let cfg = &self.core.config;
        if let (Some(qkvz_lin), Some(ba_lin)) = (&self.in_proj_qkvz, &self.in_proj_ba) {
            let mixed_qkvz = qkvz_lin.forward(x)?;
            let mixed_ba = ba_lin.forward(x)?;
            split_qwen3_next_qkvz_ba(
                &mixed_qkvz,
                &mixed_ba,
                cfg.num_k_heads,
                cfg.key_head_dim,
                cfg.num_v_heads,
                cfg.value_head_dim,
            )
        } else {
            let qkv = self
                .in_proj_qkv
                .as_ref()
                .ok_or_else(|| MlxError::InvalidArg("missing in_proj_qkv".into()))?
                .forward(x)?;
            let z = self
                .in_proj_z
                .as_ref()
                .ok_or_else(|| MlxError::InvalidArg("missing in_proj_z".into()))?
                .forward(x)?;
            let a = self
                .in_proj_a
                .as_ref()
                .ok_or_else(|| MlxError::InvalidArg("missing in_proj_a".into()))?
                .forward(x)?;
            let b = self
                .in_proj_b
                .as_ref()
                .ok_or_else(|| MlxError::InvalidArg("missing in_proj_b".into()))?
                .forward(x)?;
            Ok((qkv, z, a, b))
        }
    }
}

#[derive(Debug, Clone)]
pub enum Qwen35DeltaNet {
    /// Standard Phase 1 [`GatedDeltaNetLayer`] with explicit `OutputGateAct::Silu`.
    Fused(Box<GatedDeltaNetLayer>),
    /// Runtime splitter wrapper for non-row-splittable `in_proj_qkvz`/`in_proj_ba` or
    /// ModelOpt scaled GDN input projections, delegating recurrence + SiLU gated norm to `core`.
    CustomProj(Box<Qwen35CustomDeltaNet>),
}

impl Qwen35DeltaNet {
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut DeltaNetCache,
        is_speculative_verify: bool,
    ) -> Result<MlxArray, MlxError> {
        match self {
            Self::Fused(layer) => {
                if is_speculative_verify {
                    layer.forward_verify_deferred(x, cache)
                } else {
                    layer.forward(x, cache)
                }
            }
            Self::CustomProj(custom) => {
                let (qkv, z, a, b) = custom.project(x)?;
                let mut out = if is_speculative_verify {
                    let flat = custom.core.forward_verify_deferred_from_projected_with_tree(
                        &qkv,
                        &z,
                        &a,
                        &b,
                        x.dtype(),
                        cache,
                        None,
                    )?;
                    custom.core.out_proj.forward(&flat)?
                } else {
                    custom
                        .core
                        .forward_from_projected(&qkv, &z, &a, &b, x.dtype(), cache)?
                };
                if let Some(sc) = &custom.out_post_scale {
                    let sc_t = if sc.dtype() == out.dtype() {
                        sc.clone()
                    } else {
                        sc.astype(out.dtype())?
                    };
                    out = out.mul(&sc_t)?;
                }
                Ok(out)
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum Qwen35Mixer {
    Linear(Box<Qwen35DeltaNet>),
    Full(Box<Qwen35Attention>),
}

#[derive(Debug, Clone)]
pub struct Qwen35DenseMlp {
    pub gate_proj: Qwen35Linear,
    pub up_proj: Qwen35Linear,
    pub down_proj: Qwen35Linear,
}

impl Qwen35DenseMlp {
    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let g = self.gate_proj.forward(x)?;
        let u = self.up_proj.forward(x)?;
        let h = ops::silu(&g)?.mul(&u)?;
        self.down_proj.forward(&h)
    }
}

#[derive(Debug, Clone)]
pub struct Qwen35SparseMoe {
    pub gate: Qwen35Linear,
    pub switch_mlp: SwitchGlu,
    pub shared_expert: Option<SharedMlp>,
    pub shared_expert_gate: Option<Qwen35Linear>,
    pub num_experts: i32,
    pub top_k: i32,
    pub norm_topk_prob: bool,
}

impl Qwen35SparseMoe {
    pub fn forward(
        &self,
        x: &MlxArray,
        capture_indices: bool,
    ) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
        let shape = x.shape();
        let (b, l, d) = (shape[0], shape[1], shape[2]);
        let gates = ops::softmax_axis(&self.gate.forward(x)?, -1, true)?;
        let k = self.top_k;
        let part = ops::argpartition_axis(&gates, -k, -1)?;
        let inds = part
            .slice_axis(-1, self.num_experts - k, self.num_experts)?
            .astype(Dtype::UInt32)?;
        let mut scores = ops::take_along_axis(&gates, &inds.astype(Dtype::Int32)?, -1)?;
        if self.norm_topk_prob {
            let denom = scores.sum_axis(-1, true)?;
            scores = scores.div(&denom)?;
        }
        let scores_t = if scores.dtype() == x.dtype() {
            scores
        } else {
            scores.astype(x.dtype())?
        };

        let routed = if (b * l) >= 64
            && has_nax_jit_consecutive()
            && let Some(nax_out) = self.switch_mlp.forward_weighted_m5_nax(
                x,
                &inds,
                &scores_t,
                self.num_experts,
            )?
        {
            nax_out
        } else {
            let y = self.switch_mlp.forward(x, &inds)?;
            let w = scores_t.reshape(&[b, l, k, 1])?;
            y.mul(&w)?.sum_axis(-2, false)?.reshape(&[b, l, d])?
        };

        let out = if let Some(ref shared) = self.shared_expert {
            let mut sh = shared.forward(x)?;
            if let Some(ref sg) = self.shared_expert_gate {
                let g = ops::sigmoid(&sg.forward(x)?)?;
                sh = sh.mul(&g)?;
            }
            routed.add(&sh)?
        } else {
            routed
        };

        let captured = if capture_indices { Some(inds) } else { None };
        Ok((out, captured))
    }
}

#[derive(Debug, Clone)]
pub enum Qwen35Ffn {
    Dense(Box<Qwen35DenseMlp>),
    Moe(Box<Qwen35SparseMoe>),
}

#[derive(Debug, Clone)]
pub struct Qwen35DecoderLayer {
    pub layer_idx: usize,
    pub input_layernorm: RmsNorm,
    pub mixer: Qwen35Mixer,
    pub post_attention_layernorm: RmsNorm,
    pub ffn: Qwen35Ffn,
}

impl Qwen35DecoderLayer {
    pub fn is_linear(&self) -> bool {
        matches!(self.mixer, Qwen35Mixer::Linear(_))
    }

    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut Qwen35LayerCache,
        is_speculative_verify: bool,
        capture_experts: bool,
    ) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
        let h_in = self.input_layernorm.forward(x)?;
        let r = match (&self.mixer, cache) {
            (Qwen35Mixer::Linear(gdn), Qwen35LayerCache::Linear(c)) => {
                gdn.forward(&h_in, c, is_speculative_verify)?
            }
            (Qwen35Mixer::Full(attn), Qwen35LayerCache::Full(c)) => attn.forward(&h_in, c)?,
            _ => {
                return Err(MlxError::InvalidArg(format!(
                    "Qwen35 layer {} cache kind mismatch",
                    self.layer_idx
                )));
            }
        };
        let h = x.add(&r)?;
        let ffn_in = self.post_attention_layernorm.forward(&h)?;
        let (ffn_out, experts) = match &self.ffn {
            Qwen35Ffn::Dense(mlp) => (mlp.forward(&ffn_in)?, None),
            Qwen35Ffn::Moe(moe) => moe.forward(&ffn_in, capture_experts)?,
        };
        Ok((h.add(&ffn_out)?, experts))
    }
}

// ============================================================================
// 6. Nested ViT Vision Interface (`qwen3_6_nested_visual.py`)
// ============================================================================

/// Lightweight Qwen3.5/3.6/3.8 ViT adapter handling flat (`vision_tower.*`, `model.visual.*`)
/// AND Qwen3.6's nested (`model.language_model.visual.*`, `language_model.model.visual.*`)
/// weight layouts, including 5D `patch_embed.proj.weight` NHWC transpose.
#[derive(Debug, Clone)]
pub struct Qwen35VisionTower {
    pub config: Qwen35VisionConfig,
    pub source_prefix: String,
    pub patch_embed_weight: Option<MlxArray>,
    pub merger_proj: Option<Qwen35Linear>,
}

impl Qwen35VisionTower {
    const PREFIXES: &'static [&'static str] = &[
        "vision_tower",
        "model.visual",
        "model.language_model.visual",
        "language_model.model.visual",
    ];

    /// Detects and loads visual weights from any supported flat or Qwen3.6 nested prefix.
    pub fn try_load(loader: &SafetensorsLoader, config: Option<&Qwen35VisionConfig>) -> Result<Option<Self>, MlxError> {
        let mut found_prefix: Option<&str> = None;
        for &cand in Self::PREFIXES {
            let needle = format!("{cand}.");
            if loader.keys().any(|k| k.starts_with(&needle)) {
                found_prefix = Some(cand);
                break;
            }
        }
        let Some(prefix) = found_prefix else {
            return Ok(None);
        };
        let cfg = config.cloned().unwrap_or(Qwen35VisionConfig {
            hidden_size: 1152,
            out_hidden_size: 3584,
            depth: 27,
            num_heads: 16,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            in_channels: 3,
        });

        let patch_key = format!("{prefix}.patch_embed.proj.weight");
        let patch_embed_weight = if let Some(mut w) = loader.load_tensor_opt(&patch_key)? {
            // Convert HF 5D `[O, C, T, H, W]` -> MLX `[O, T, H, W, C]` (`qwen38_modelopt_mixed.py:361-366`).
            if w.ndim() == 5 && w.dim(1) == cfg.in_channels as i32 {
                w = w.transpose_axes(&[0, 2, 3, 4, 1])?;
            }
            Some(w)
        } else {
            None
        };

        let merger_prefix = format!("{prefix}.merger.linear_fc2");
        let merger_proj = if loader.has_linear(&merger_prefix) {
            Some(Qwen35Linear::load_from_safetensors(loader, &merger_prefix, true)?)
        } else {
            None
        };

        Ok(Some(Self {
            config: cfg,
            source_prefix: prefix.to_string(),
            patch_embed_weight,
            merger_proj,
        }))
    }

    /// Projects pre-extracted visual patch embeddings `[N_tokens, hidden]` into LM space.
    pub fn project_visual_tokens(&self, patch_features: &MlxArray) -> Result<MlxArray, MlxError> {
        if let Some(ref proj) = self.merger_proj {
            proj.forward(patch_features)
        } else {
            Ok(patch_features.clone())
        }
    }
}

// ============================================================================
// 7. Lightning MTP Head & Per-Request Speculative State
// ============================================================================

#[derive(Debug, Clone)]
pub struct Qwen35MtpLayer {
    pub input_layernorm: RmsNorm,
    pub self_attn: Qwen35Attention,
    pub post_attention_layernorm: RmsNorm,
    pub ffn: Qwen35Ffn,
}

impl Qwen35MtpLayer {
    pub fn forward(&self, x: &MlxArray, cache: &mut KvCache) -> Result<MlxArray, MlxError> {
        let h_in = self.input_layernorm.forward(x)?;
        let r = self.self_attn.forward(&h_in, cache)?;
        let h = x.add(&r)?;
        let ffn_in = self.post_attention_layernorm.forward(&h)?;
        let (f, _) = match &self.ffn {
            Qwen35Ffn::Dense(mlp) => (mlp.forward(&ffn_in)?, None),
            Qwen35Ffn::Moe(moe) => moe.forward(&ffn_in, false)?,
        };
        h.add(&f)
    }
}

/// Qwen3.5 / 3.6 Lightning MTP head (`3rd/omlx/omlx/patches/mlx_lm_mtp/qwen35_model.py:201-236`).
#[derive(Debug, Clone)]
pub struct Qwen35MtpModule {
    pub pre_fc_norm_hidden: RmsNorm,
    pub pre_fc_norm_embedding: RmsNorm,
    pub fc: Qwen35Linear,
    pub layers: Vec<Qwen35MtpLayer>,
    pub norm: RmsNorm,
    pub hidden_variant: Qwen35MtpHiddenVariant,
    pub max_draft_depth: usize,
}

impl Qwen35MtpModule {
    pub fn forward(
        &self,
        hidden_states: &MlxArray,
        next_token_ids: &MlxArray,
        embed_tokens: &MaybeQuantizedEmbedding,
        caches: &mut [KvCache],
    ) -> Result<MlxArray, MlxError> {
        let embeds = embed_tokens.forward(next_token_ids)?;
        let e = self.pre_fc_norm_embedding.forward(&embeds)?;
        let h = self.pre_fc_norm_hidden.forward(hidden_states)?;
        let fused_in = ops::concatenate(&[&e, &h], -1)?;
        let mut x = self.fc.forward(&fused_in)?;
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            x = layer.forward(&x, cache)?;
        }
        self.norm.forward(&x)
    }
}

/// Per-request speculative state for Qwen3.5 Lightning MTP.
#[derive(Debug)]
pub struct Qwen35MtpState {
    pub caches: Vec<KvCache>,
    pub pending_hidden: Option<MlxArray>,
    pub pending_tokens: Vec<u32>,
    pub last_hidden: Option<MlxArray>,
}

impl Qwen35MtpState {
    pub fn new(num_mtp_layers: usize) -> Self {
        Self {
            caches: (0..num_mtp_layers).map(|_| KvCache::new()).collect(),
            pending_hidden: None,
            pending_tokens: Vec::new(),
            last_hidden: None,
        }
    }
}

impl SpeculativeDraftState for Qwen35MtpState {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        for c in &self.caches {
            c.collect_eval_arrays(out);
        }
        if let Some(ref h) = self.pending_hidden {
            out.push(h);
        }
        if let Some(ref h) = self.last_hidden {
            out.push(h);
        }
    }
}

// ============================================================================
// 8. Cache & Graph Spec
// ============================================================================

#[derive(Debug, Clone)]
pub enum Qwen35LayerCache {
    Linear(DeltaNetCache),
    Full(KvCache),
}

impl Qwen35LayerCache {
    pub fn offset(&self) -> usize {
        match self {
            Self::Linear(c) => c.step as usize,
            Self::Full(c) => c.offset,
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::Linear(c) => c.reset(),
            Self::Full(c) => c.reset(),
        }
    }

    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        match self {
            Self::Linear(c) => Ok(Self::Linear(c.deep_copy()?)),
            Self::Full(c) => Ok(Self::Full(c.deep_copy()?)),
        }
    }
}

/// Deep-copied hybrid SiLU-GDN + FullAttn snapshot captured at a prompt token boundary.
#[derive(Debug)]
pub struct Qwen35PrefixSnapshot {
    pub layers: Vec<Qwen35LayerCache>,
    pub token_count: usize,
    pub estimated_bytes: u64,
}

impl PrefixSnapshot for Qwen35PrefixSnapshot {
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

/// Hybrid 3:1 SiLU-GDN + FullAttn cache with exact speculative verify & rollback.
#[derive(Debug, Clone)]
pub struct Qwen35Cache {
    pub layers: Vec<Qwen35LayerCache>,
    pub max_context: Option<usize>,
}

impl Qwen35Cache {
    pub fn new(config: &Qwen35Config) -> Self {
        let layers = config
            .layer_types
            .iter()
            .map(|&lt| match lt {
                LayerType::LinearAttention => Qwen35LayerCache::Linear(DeltaNetCache::new()),
                LayerType::FullAttention => Qwen35LayerCache::Full(KvCache::new()),
            })
            .collect();
        Self {
            layers,
            max_context: None,
        }
    }

    pub fn rollback_speculative(&mut self, accepted: usize, num_drafts: usize) -> Result<(), MlxError> {
        let trim_n = num_drafts.saturating_sub(accepted);
        for c in &mut self.layers {
            match c {
                Qwen35LayerCache::Linear(dn) => {
                    dn.rollback(accepted)?;
                }
                Qwen35LayerCache::Full(kv) => {
                    if trim_n > 0 {
                        kv.trim(trim_n);
                    }
                }
            }
        }
        Ok(())
    }
}

impl LlmCache for Qwen35Cache {
    fn token_pos(&self) -> usize {
        self.layers.first().map(Qwen35LayerCache::offset).unwrap_or(0)
    }

    fn set_max_context(&mut self, max_context: usize) {
        self.max_context = Some(max_context);
        for c in &mut self.layers {
            if let Qwen35LayerCache::Full(kv) = c {
                kv.set_max_capacity(Some(max_context));
            }
        }
    }

    fn reset(&mut self) {
        for c in &mut self.layers {
            c.reset();
        }
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        for c in &self.layers {
            match c {
                Qwen35LayerCache::Linear(dn) => {
                    if let Some(ref s) = dn.state {
                        out.push(s);
                    }
                    if let Some(ref cv) = dn.conv_state {
                        out.push(cv);
                    }
                }
                Qwen35LayerCache::Full(kv) => kv.collect_eval_arrays(out),
            }
        }
    }

    fn capture_prefix_snapshot(&self) -> Result<Option<Box<dyn PrefixSnapshot>>, MlxError> {
        let token_count = self.token_pos();
        if self.layers.is_empty() || token_count == 0 {
            return Ok(None);
        }
        // Refuse to snapshot mid-speculative verify before uncommitted windows are resolved.
        for layer in &self.layers {
            if let Qwen35LayerCache::Linear(dn) = layer
                && (dn.deferred_verify.is_some() || dn.speculative_snapshot.is_some())
            {
                return Ok(None);
            }
        }
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            layers.push(layer.deep_copy()?);
        }
        let mut eval_refs = Vec::new();
        for layer in &layers {
            match layer {
                Qwen35LayerCache::Linear(dn) => dn.collect_eval_arrays(&mut eval_refs),
                Qwen35LayerCache::Full(kv) => kv.collect_eval_arrays(&mut eval_refs),
            }
        }
        let mut estimated_bytes = 0u64;
        if !eval_refs.is_empty() {
            eval(&eval_refs)?;
            for arr in &eval_refs {
                estimated_bytes = estimated_bytes.saturating_add(arr.nbytes() as u64);
            }
        }
        Ok(Some(Box::new(Qwen35PrefixSnapshot {
            layers,
            token_count,
            estimated_bytes,
        })))
    }

    fn restore_prefix_snapshot(&mut self, snapshot: &dyn PrefixSnapshot) -> Result<bool, MlxError> {
        let Some(snap) = snapshot.as_any().downcast_ref::<Qwen35PrefixSnapshot>() else {
            return Ok(false);
        };
        if snap.layers.len() != self.layers.len() {
            return Ok(false);
        }
        let mut restored = Vec::with_capacity(snap.layers.len());
        for (src, dst) in snap.layers.iter().zip(self.layers.iter()) {
            match (src, dst) {
                (Qwen35LayerCache::Linear(dn), Qwen35LayerCache::Linear(_)) => {
                    restored.push(Qwen35LayerCache::Linear(dn.deep_copy()?));
                }
                (Qwen35LayerCache::Full(kv), Qwen35LayerCache::Full(_)) => {
                    let mut copy = kv.deep_copy()?;
                    copy.set_max_capacity(self.max_context);
                    restored.push(Qwen35LayerCache::Full(copy));
                }
                _ => return Ok(false),
            }
        }
        self.layers = restored;
        Ok(true)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[derive(Debug, Clone)]
pub struct Qwen35GraphNodeIds {
    pub embed: usize,
    pub vision: Option<usize>,
    pub layers: Vec<usize>,
    pub lm_head: usize,
    pub mtp: Option<usize>,
}

pub fn build_qwen35_graph_spec(
    model_id: &str,
    config: &Qwen35Config,
    has_vision: bool,
    has_mtp: bool,
) -> (ModelGraphSpec, Qwen35GraphNodeIds) {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();

    let embed_id = 0usize;
    nodes.push(GraphNode {
        id: embed_id,
        label: "Token Embed".to_string(),
        stage: "input".to_string(),
        layer_idx: None,
        layer_type: "embedding".to_string(),
        num_experts: None,
        top_k: None,
    });

    let vision_id = if has_vision {
        let id = nodes.len();
        nodes.push(GraphNode {
            id,
            label: "Qwen3.5/3.6 Vision ViT".to_string(),
            stage: "vision".to_string(),
            layer_idx: None,
            layer_type: "vision_tower".to_string(),
            num_experts: None,
            top_k: None,
        });
        edges.push(GraphEdge {
            from: id,
            to: embed_id,
            label: Some("visual_embeds".to_string()),
        });
        Some(id)
    } else {
        None
    };

    let mut layer_ids = Vec::with_capacity(config.num_hidden_layers);
    let mut prev_id = embed_id;
    for idx in 0..config.num_hidden_layers {
        let lt = config
            .layer_types
            .get(idx)
            .copied()
            .unwrap_or(LayerType::LinearAttention);
        let is_moe = config.is_moe_layer(idx);
        let id = nodes.len();
        let (label, type_tag) = match lt {
            LayerType::LinearAttention => (
                if is_moe {
                    format!("Layer {idx:02} SiLU-GDN + MoE")
                } else {
                    format!("Layer {idx:02} SiLU-GDN + MLP")
                },
                "gated_deltanet_silu".to_string(),
            ),
            LayerType::FullAttention => (
                if is_moe {
                    format!("Layer {idx:02} FullAttn + MoE")
                } else {
                    format!("Layer {idx:02} FullAttn + MLP")
                },
                "full_attn_gated".to_string(),
            ),
        };
        nodes.push(GraphNode {
            id,
            label,
            stage: "decoder".to_string(),
            layer_idx: Some(idx),
            layer_type: type_tag,
            num_experts: is_moe.then_some(config.num_experts),
            top_k: is_moe.then_some(config.num_experts_per_tok),
        });
        edges.push(GraphEdge {
            from: prev_id,
            to: id,
            label: None,
        });
        layer_ids.push(id);
        prev_id = id;
    }

    let lm_head_id = nodes.len();
    nodes.push(GraphNode {
        id: lm_head_id,
        label: "RMSNorm + LM Head".to_string(),
        stage: "output".to_string(),
        layer_idx: None,
        layer_type: "lm_head".to_string(),
        num_experts: None,
        top_k: None,
    });
    edges.push(GraphEdge {
        from: prev_id,
        to: lm_head_id,
        label: None,
    });

    let mtp_id = if has_mtp {
        let id = nodes.len();
        nodes.push(GraphNode {
            id,
            label: "Lightning MTP Head".to_string(),
            stage: "speculative".to_string(),
            layer_idx: None,
            layer_type: "mtp_head".to_string(),
            num_experts: (config.num_experts > 0).then_some(config.mtp_num_experts.unwrap_or(config.num_experts)),
            top_k: (config.num_experts > 0).then_some(config.mtp_num_experts_per_tok.unwrap_or(config.num_experts_per_tok)),
        });
        edges.push(GraphEdge {
            from: prev_id,
            to: id,
            label: Some("hidden_tap".to_string()),
        });
        Some(id)
    } else {
        None
    };

    let spec = ModelGraphSpec {
        model_id: model_id.to_string(),
        arch: config.model_type.clone(),
        nodes,
        edges,
    };
    let ids = Qwen35GraphNodeIds {
        embed: embed_id,
        vision: vision_id,
        layers: layer_ids,
        lm_head: lm_head_id,
        mtp: mtp_id,
    };
    (spec, ids)
}

// ============================================================================
// 9. Qwen35Model Loader & Runtime
// ============================================================================

/// Pure-Rust MLX runtime for `Qwen3.5 / 3.6 / 3.8` (`qwen3_5`, `qwen3_5_moe`),
/// `Qwen3-Next` (`qwen3_next`), and GGUF `qwen35`/`qwen35moe`.
pub struct Qwen35Model {
    pub model_id: String,
    pub config: Qwen35Config,
    pub embed_tokens: MaybeQuantizedEmbedding,
    pub layers: Vec<Qwen35DecoderLayer>,
    pub norm: RmsNorm,
    pub lm_head: Option<Qwen35Linear>,
    pub vision: Option<Qwen35VisionTower>,
    pub mtp: Option<Qwen35MtpModule>,
    pub dflash_capture_layers: Vec<usize>,
    pub graph_spec: ModelGraphSpec,
    pub graph_ids: Qwen35GraphNodeIds,
    chat_adapter: Arc<dyn ModelChatAdapter>,
}

fn detect_qwen35_model_prefix(loader: &SafetensorsLoader) -> &'static str {
    for cand in [
        "language_model.model",
        "model.language_model",
        "language_model",
        "model",
    ] {
        let probe = format!("{cand}.embed_tokens.weight");
        if loader.contains(&probe) || loader.has_trellis(&format!("{cand}.embed_tokens")) {
            return cand;
        }
    }
    "model"
}

fn load_qwen35_norm(
    loader: &SafetensorsLoader,
    key: &str,
    eps: f32,
    zero_centered: bool,
) -> Result<RmsNorm, MlxError> {
    let w = loader.load_tensor(key)?;
    RmsNorm::from_weight(
        w,
        RmsNormConfig {
            eps,
            zero_centered_unshifted: zero_centered,
            group_size: None,
            compute_f32: false,
        },
    )
}

fn load_qwen35_attention_safetensors(
    loader: &SafetensorsLoader,
    prefix: &str,
    cfg: &Qwen35Config,
    zero_centered_norms: bool,
) -> Result<Qwen35Attention, MlxError> {
    let q_proj = Qwen35Linear::load_from_safetensors(
        loader,
        &format!("{prefix}.q_proj"),
        cfg.attention_bias,
    )?;
    let k_proj = Qwen35Linear::load_from_safetensors(
        loader,
        &format!("{prefix}.k_proj"),
        cfg.attention_bias,
    )?;
    let v_proj = Qwen35Linear::load_from_safetensors(
        loader,
        &format!("{prefix}.v_proj"),
        cfg.attention_bias,
    )?;
    let o_proj = Qwen35Linear::load_from_safetensors(
        loader,
        &format!("{prefix}.o_proj"),
        cfg.attention_bias,
    )?;
    let q_norm = load_qwen35_norm(
        loader,
        &format!("{prefix}.q_norm.weight"),
        cfg.rms_norm_eps,
        zero_centered_norms,
    )?;
    let k_norm = load_qwen35_norm(
        loader,
        &format!("{prefix}.k_norm.weight"),
        cfg.rms_norm_eps,
        zero_centered_norms,
    )?;
    let rope = Qwen35Rope::new(cfg.rotary_dim(), cfg.rope_theta, cfg.yarn)?;
    Ok(Qwen35Attention {
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        q_norm,
        k_norm,
        rope,
        num_heads: cfg.num_attention_heads as i32,
        num_kv_heads: cfg.num_key_value_heads as i32,
        head_dim: cfg.head_dim as i32,
        scale: (cfg.head_dim as f32).powf(-0.5),
    })
}

fn load_qwen35_deltanet_safetensors(
    loader: &SafetensorsLoader,
    prefix: &str,
    cfg: &Qwen35Config,
) -> Result<Qwen35DeltaNet, MlxError> {
    let dn_cfg = GatedDeltaNetConfig {
        hidden_size: cfg.hidden_size as i32,
        num_k_heads: cfg.linear_num_key_heads as i32,
        num_v_heads: cfg.linear_num_value_heads as i32,
        key_head_dim: cfg.linear_key_head_dim as i32,
        value_head_dim: cfg.linear_value_head_dim as i32,
        conv_kernel_size: cfg.linear_conv_kernel_dim as i32,
        rms_norm_eps: cfg.rms_norm_eps,
        // CRITICAL: Qwen3.5 / 3.6 / 3.8 / Qwen3-Next ALWAYS use SiLU output gating!
        gate_act: OutputGateAct::Silu,
    };

    let conv1d_weight = loader.load_tensor(&format!("{prefix}.conv1d.weight"))?;
    let a_log = loader.load_tensor(&format!("{prefix}.A_log"))?;
    let dt_bias = loader.load_tensor(&format!("{prefix}.dt_bias"))?;
    // CRITICAL: `linear_attn.norm` is ALWAYS 1-centered (NEVER +1 shifted!) with SiLU gating!
    let norm_w = loader.load_tensor(&format!("{prefix}.norm.weight"))?;
    let norm = RmsNormGated::from_weight(norm_w, cfg.rms_norm_eps, OutputGateAct::Silu);
    let out_proj_q35 = Qwen35Linear::load_from_safetensors(loader, &format!("{prefix}.out_proj"), false)?;
    let out_post_scale = out_proj_q35.post_scale.clone();
    let out_proj = out_proj_q35.inner;

    let qkvz_prefix = format!("{prefix}.in_proj_qkvz");
    let ba_prefix = format!("{prefix}.in_proj_ba");
    let is_qwen3_next_layout =
        loader.has_linear(&qkvz_prefix) || loader.contains(&format!("{qkvz_prefix}.weight_packed"));

    if is_qwen3_next_layout {
        let in_proj_qkvz = Qwen35Linear::load_from_safetensors(loader, &qkvz_prefix, false)?;
        let in_proj_ba = Qwen35Linear::load_from_safetensors(loader, &ba_prefix, false)?;
        if out_post_scale.is_none()
            && let Some((qkv_lin, z_lin, a_lin, b_lin)) = try_split_qwen3_next_projections_at_load(
                &in_proj_qkvz,
                &in_proj_ba,
                dn_cfg.num_k_heads,
                dn_cfg.key_head_dim,
                dn_cfg.num_v_heads,
                dn_cfg.value_head_dim,
            )?
        {
            let layer = GatedDeltaNetLayer::from_parts(
                dn_cfg,
                qkv_lin,
                z_lin,
                a_lin,
                b_lin,
                conv1d_weight,
                a_log,
                dt_bias,
                norm,
                out_proj,
            )?;
            return Ok(Qwen35DeltaNet::Fused(Box::new(layer)));
        }

        // Runtime split path (e.g. oQh/Trellis/ModelOpt carriers on Qwen3-Next): build dummy
        // lightweight 1-element linear placeholders inside `core` (never called — only
        // `forward_from_projected` and `forward_verify_deferred_from_projected_with_tree` run).
        let dummy = MaybeQuantizedLinear::Dense(Linear::from_weights(
            MlxArray::zeros(&[1, 1], Dtype::Float32)?,
            None,
        ));
        let core = GatedDeltaNetLayer::from_parts(
            dn_cfg,
            dummy.clone(),
            dummy.clone(),
            dummy.clone(),
            dummy,
            conv1d_weight,
            a_log,
            dt_bias,
            norm,
            out_proj,
        )?;
        return Ok(Qwen35DeltaNet::CustomProj(Box::new(Qwen35CustomDeltaNet {
            in_proj_qkvz: Some(in_proj_qkvz),
            in_proj_ba: Some(in_proj_ba),
            in_proj_qkv: None,
            in_proj_z: None,
            in_proj_a: None,
            in_proj_b: None,
            out_post_scale,
            core,
        })));
    }

    let in_qkv = Qwen35Linear::load_from_safetensors(loader, &format!("{prefix}.in_proj_qkv"), false)?;
    let in_z = Qwen35Linear::load_from_safetensors(loader, &format!("{prefix}.in_proj_z"), false)?;
    let in_a = Qwen35Linear::load_from_safetensors(loader, &format!("{prefix}.in_proj_a"), false)?;
    let in_b = Qwen35Linear::load_from_safetensors(loader, &format!("{prefix}.in_proj_b"), false)?;

    if out_post_scale.is_none()
        && in_qkv.post_scale.is_none()
        && in_z.post_scale.is_none()
        && in_a.post_scale.is_none()
        && in_b.post_scale.is_none()
    {
        let layer = GatedDeltaNetLayer::from_parts(
            dn_cfg,
            in_qkv.inner,
            in_z.inner,
            in_a.inner,
            in_b.inner,
            conv1d_weight,
            a_log,
            dt_bias,
            norm,
            out_proj,
        )?;
        Ok(Qwen35DeltaNet::Fused(Box::new(layer)))
    } else {
        let dummy = MaybeQuantizedLinear::Dense(Linear::from_weights(
            MlxArray::zeros(&[1, 1], Dtype::Float32)?,
            None,
        ));
        let core = GatedDeltaNetLayer::from_parts(
            dn_cfg,
            dummy.clone(),
            dummy.clone(),
            dummy.clone(),
            dummy,
            conv1d_weight,
            a_log,
            dt_bias,
            norm,
            out_proj,
        )?;
        Ok(Qwen35DeltaNet::CustomProj(Box::new(Qwen35CustomDeltaNet {
            in_proj_qkvz: None,
            in_proj_ba: None,
            in_proj_qkv: Some(in_qkv),
            in_proj_z: Some(in_z),
            in_proj_a: Some(in_a),
            in_proj_b: Some(in_b),
            out_post_scale,
            core,
        })))
    }
}

fn load_qwen35_switch_glu_safetensors(
    loader: &SafetensorsLoader,
    mlp_prefix: &str,
    num_experts: usize,
) -> Result<SwitchGlu, MlxError> {
    let sw_prefix = format!("{mlp_prefix}.switch_mlp");
    if loader.has_trellis_experts(&sw_prefix) {
        let te = loader.load_trellis_experts(&sw_prefix, TrellisActivation::SiLU)?;
        return Ok(SwitchGlu::from_trellis_experts(te));
    }
    if loader.has_linear(&format!("{sw_prefix}.gate_proj")) {
        let gate = loader.load_switch_linear(&format!("{sw_prefix}.gate_proj"))?;
        let up = loader.load_switch_linear(&format!("{sw_prefix}.up_proj"))?;
        let down = loader.load_switch_linear(&format!("{sw_prefix}.down_proj"))?;
        let mut sglu = SwitchGlu {
            gate_proj: gate,
            up_proj: up,
            down_proj: down,
        };
        let _ = sglu.fuse_gate_up();
        return Ok(sglu);
    }

    // HF fused `experts.gate_up_proj` + `experts.down_proj` (Qwen3.6 layout)
    let fused_gu_key = format!("{mlp_prefix}.experts.gate_up_proj");
    if loader.contains(&fused_gu_key) {
        let gu = loader.load_tensor(&fused_gu_key)?;
        let parts = ops::split(&gu, 2, -2)?;
        let down = loader.load_tensor(&format!("{mlp_prefix}.experts.down_proj"))?;
        let mut sglu = SwitchGlu {
            gate_proj: SwitchLinear::from_dense_weight(parts[0].contiguous()?)?,
            up_proj: SwitchLinear::from_dense_weight(parts[1].contiguous()?)?,
            down_proj: SwitchLinear::from_dense_weight(down)?,
        };
        let _ = sglu.fuse_gate_up();
        return Ok(sglu);
    }

    // Per-expert `experts.{e}.{gate,up,down}_proj` stacking (dense OR quantized MLX weights
    // including `.weight`, `.scales`, `.biases`, and NVFP4 `.global_scale`).
    let stack_per_expert = |proj: &str| -> Result<SwitchLinear, MlxError> {
        let first = format!("{mlp_prefix}.experts.0.{proj}");
        match loader.inspect_linear(&first)? {
            LinearWeightKind::Dense { .. } => {
                let mut ws = Vec::with_capacity(num_experts);
                for e in 0..num_experts {
                    ws.push(loader.load_tensor(&format!("{mlp_prefix}.experts.{e}.{proj}.weight"))?);
                }
                let refs: Vec<&MlxArray> = ws.iter().collect();
                SwitchLinear::from_dense_weight(ops::stack(&refs, 0)?)
            }
            LinearWeightKind::Quantized {
                bits,
                group_size,
                mode,
                has_biases,
                has_global_scale,
                ..
            } => {
                let mut ws = Vec::with_capacity(num_experts);
                let mut ss = Vec::with_capacity(num_experts);
                let mut bs = Vec::with_capacity(if has_biases { num_experts } else { 0 });
                let mut gss = Vec::with_capacity(if mode == QuantMode::Nvfp4 && has_global_scale {
                    num_experts
                } else {
                    0
                });
                for e in 0..num_experts {
                    let ep = format!("{mlp_prefix}.experts.{e}.{proj}");
                    ws.push(loader.load_tensor(&format!("{ep}.weight"))?);
                    ss.push(loader.load_tensor(&format!("{ep}.scales"))?);
                    if has_biases {
                        bs.push(loader.load_tensor(&format!("{ep}.biases"))?);
                    }
                    if mode == QuantMode::Nvfp4 && has_global_scale {
                        let mut g = loader.load_tensor(&format!("{ep}.global_scale"))?;
                        if g.size() == 1 && g.ndim() > 0 {
                            g = g.reshape(&[])?;
                        }
                        gss.push(g);
                    }
                }
                let w_refs: Vec<&MlxArray> = ws.iter().collect();
                let s_refs: Vec<&MlxArray> = ss.iter().collect();
                let w = ops::stack(&w_refs, 0)?;
                let s = ops::stack(&s_refs, 0)?;
                let b = if has_biases {
                    let b_refs: Vec<&MlxArray> = bs.iter().collect();
                    Some(ops::stack(&b_refs, 0)?)
                } else {
                    None
                };
                let gs = if !gss.is_empty() {
                    let g_refs: Vec<&MlxArray> = gss.iter().collect();
                    Some(ops::stack(&g_refs, 0)?)
                } else {
                    None
                };
                Ok(SwitchLinear::from_quantized_with_global_scale(
                    w, s, b, gs, group_size, bits, mode,
                ))
            }
            other => Err(MlxError::InvalidArg(format!(
                "unsupported per-expert carrier at '{first}': {other:?}"
            ))),
        }
    };
    let mut sglu = SwitchGlu {
        gate_proj: stack_per_expert("gate_proj")?,
        up_proj: stack_per_expert("up_proj")?,
        down_proj: stack_per_expert("down_proj")?,
    };
    let _ = sglu.fuse_gate_up();
    Ok(sglu)
}

fn load_qwen35_ffn_safetensors(
    loader: &SafetensorsLoader,
    mlp_prefix: &str,
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
    is_moe: bool,
) -> Result<Qwen35Ffn, MlxError> {
    if is_moe {
        let gate = Qwen35Linear::load_from_safetensors(loader, &format!("{mlp_prefix}.gate"), false)?;
        let switch_mlp = load_qwen35_switch_glu_safetensors(loader, mlp_prefix, num_experts)?;
        let sh_prefix = format!("{mlp_prefix}.shared_expert");
        let shared_expert = if loader.has_linear(&format!("{sh_prefix}.gate_proj")) {
            Some(SharedMlp {
                gate_proj: loader.load_linear(&format!("{sh_prefix}.gate_proj"))?,
                up_proj: loader.load_linear(&format!("{sh_prefix}.up_proj"))?,
                down_proj: loader.load_linear(&format!("{sh_prefix}.down_proj"))?,
                gate_up_proj: None,
            })
        } else {
            None
        };
        let sg_prefix = format!("{mlp_prefix}.shared_expert_gate");
        let shared_expert_gate = if loader.has_linear(&sg_prefix)
            || loader.contains(&format!("{sg_prefix}.weight_packed"))
        {
            Some(Qwen35Linear::load_from_safetensors(loader, &sg_prefix, false)?)
        } else {
            None
        };
        Ok(Qwen35Ffn::Moe(Box::new(Qwen35SparseMoe {
            gate,
            switch_mlp,
            shared_expert,
            shared_expert_gate,
            num_experts: num_experts as i32,
            top_k: top_k as i32,
            norm_topk_prob,
        })))
    } else {
        Ok(Qwen35Ffn::Dense(Box::new(Qwen35DenseMlp {
            gate_proj: Qwen35Linear::load_from_safetensors(
                loader,
                &format!("{mlp_prefix}.gate_proj"),
                false,
            )?,
            up_proj: Qwen35Linear::load_from_safetensors(
                loader,
                &format!("{mlp_prefix}.up_proj"),
                false,
            )?,
            down_proj: Qwen35Linear::load_from_safetensors(
                loader,
                &format!("{mlp_prefix}.down_proj"),
                false,
            )?,
        })))
    }
}

fn load_gguf_linear_qwen35(
    archive: &GgufArchive,
    name: &str,
    order: Option<GgufTiledVHeadRowOrder>,
) -> Result<MaybeQuantizedLinear, MlxError> {
    let info = archive
        .index()
        .tensor(name)
        .ok_or_else(|| MlxError::InvalidArg(format!("GGUF tensor missing: `{name}`")))?;
    let class = rumlx_mlx::gguf::classify_tensor(info);
    if class == GgufTensorClass::MdggPlanar
        && info.dims.len() == 2
        && (info.dims[1] as usize).is_multiple_of(64)
        && GgufQuantFormat::from_ggml_type(info.ggml_type, info.dims[0] as usize).is_ok()
    {
        let lin = match order {
            Some(ord) => archive.load_mdgg_linear_permuted(name, ord)?,
            None => archive.load_mdgg_linear(name)?,
        };
        return Ok(MaybeQuantizedLinear::Gguf(lin));
    }
    let mut w = match class {
        GgufTensorClass::NativeFloat => archive.load_native_float(name)?,
        _ => archive.load_small_quant_dequant(name, Dtype::BFloat16)?,
    };
    if let Some(ord) = order {
        w = permute_qwen4exp_gdn_v_heads_grouped(
            &w,
            ord.from_row,
            ord.num_k_heads,
            ord.num_v_heads,
            ord.head_rows,
        )?;
    }
    Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(w, None)))
}

fn load_gguf_linear_row_range_qwen35(
    archive: &GgufArchive,
    name: &str,
    row_start: usize,
    row_count: usize,
    order: Option<GgufTiledVHeadRowOrder>,
) -> Result<MaybeQuantizedLinear, MlxError> {
    let info = archive
        .index()
        .tensor(name)
        .ok_or_else(|| MlxError::InvalidArg(format!("GGUF tensor missing: `{name}`")))?;
    let class = rumlx_mlx::gguf::classify_tensor(info);
    if class == GgufTensorClass::MdggPlanar
        && info.dims.len() == 2
        && row_count.is_multiple_of(64)
        && GgufQuantFormat::from_ggml_type(info.ggml_type, info.dims[0] as usize).is_ok()
    {
        let lin = archive.load_mdgg_linear_row_range_permuted(name, row_start, row_count, order)?;
        return Ok(MaybeQuantizedLinear::Gguf(lin));
    }
    let full = match class {
        GgufTensorClass::NativeFloat => archive.load_native_float(name)?,
        _ => archive.load_small_quant_dequant(name, Dtype::BFloat16)?,
    };
    let mut w = full.slice_axis(0, row_start as i32, (row_start + row_count) as i32)?;
    if let Some(ord) = order {
        w = permute_qwen4exp_gdn_v_heads_grouped(
            &w,
            ord.from_row,
            ord.num_k_heads,
            ord.num_v_heads,
            ord.head_rows,
        )?;
    }
    Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(w, None)))
}

fn load_gguf_switch_linear_qwen35(
    archive: &GgufArchive,
    name: &str,
) -> Result<SwitchLinear, MlxError> {
    let info = archive
        .index()
        .tensor(name)
        .ok_or_else(|| MlxError::InvalidArg(format!("GGUF MoE tensor missing: `{name}`")))?;
    if info.dims.len() == 3
        && rumlx_mlx::gguf::classify_tensor(info) == GgufTensorClass::MdggPlanar
        && (info.dims[1] as usize).is_multiple_of(64)
        && GgufQuantFormat::from_ggml_type(info.ggml_type, info.dims[0] as usize).is_ok()
    {
        let ge = archive.load_mdgg_experts(name)?;
        return Ok(SwitchLinear::Gguf(GgufSwitchLinear::from_experts(ge)));
    }
    let raw = match rumlx_mlx::gguf::classify_tensor(info) {
        GgufTensorClass::NativeFloat => archive.load_native_float(name)?,
        _ => archive.load_small_quant_dequant(name, Dtype::BFloat16)?,
    };
    SwitchLinear::from_dense_weight(raw)
}

impl Qwen35Model {
    /// Auto-dispatches loading from either a `.gguf` / split-GGUF path (`qwen35`/`qwen35moe`)
    /// or a Safetensors directory (`qwen3_5`/`qwen3_5_moe`/`qwen3_next`).
    pub fn load_from_path(
        model_id: impl Into<String>,
        path: &Path,
        language_only: bool,
        mtp_enabled: bool,
        dflash_enabled: bool,
    ) -> Result<Self, MlxError> {
        Self::load_from_path_with_context(
            model_id,
            path,
            language_only,
            mtp_enabled,
            dflash_enabled,
            None,
        )
    }

    /// Same as [`Self::load_from_path`], optionally extending RoPE via static YaRN when
    /// `max_context > config.max_position_embeddings` (preserving checkpoint-declared YaRN).
    pub fn load_from_path_with_context(
        model_id: impl Into<String>,
        path: &Path,
        language_only: bool,
        mtp_enabled: bool,
        dflash_enabled: bool,
        max_context: Option<usize>,
    ) -> Result<Self, MlxError> {
        let is_gguf = path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            || (path.is_dir() && !path.join("config.json").is_file() && GgufArchive::open(path).is_ok());
        if is_gguf {
            Self::load_from_gguf_with_context(model_id, path, max_context)
        } else {
            Self::load_from_dir_with_context(
                model_id,
                path,
                language_only,
                mtp_enabled,
                dflash_enabled,
                max_context,
            )
        }
    }

    pub fn load_from_dir(
        model_id: impl Into<String>,
        model_dir: &Path,
        language_only: bool,
        mtp_enabled: bool,
        dflash_enabled: bool,
    ) -> Result<Self, MlxError> {
        Self::load_from_dir_with_context(
            model_id,
            model_dir,
            language_only,
            mtp_enabled,
            dflash_enabled,
            None,
        )
    }

    pub fn load_from_dir_with_context(
        model_id: impl Into<String>,
        model_dir: &Path,
        language_only: bool,
        mtp_enabled: bool,
        dflash_enabled: bool,
        max_context: Option<usize>,
    ) -> Result<Self, MlxError> {
        let model_id = model_id.into();
        let mut cfg = Qwen35Config::from_model_dir(model_dir)?;
        if let Some(ctx) = max_context {
            cfg = cfg.with_yarn_context_window(ctx);
        }
        let loader = SafetensorsLoader::open(model_dir)?;
        let prefix = detect_qwen35_model_prefix(&loader);
        let has_any_linear = |p: &str| {
            loader.has_linear(p) || loader.contains(&format!("{p}.weight_packed"))
        };

        // Detect raw-HF vs already-sanitized MLX checkpoint via `conv1d.weight` shape[-1] != 1
        // (verbatim from `qwen35_model.py:717-721`).
        let zero_centered_norms = loader.iter_tensor_metas().any(|m| {
            m.name.contains("conv1d.weight")
                && m.shape.last().copied().unwrap_or(1) != 1
        });

        let embed_tokens = loader.load_embedding(&format!("{prefix}.embed_tokens"))?;
        let norm = load_qwen35_norm(
            &loader,
            &format!("{prefix}.norm.weight"),
            cfg.rms_norm_eps,
            zero_centered_norms,
        )?;

        let lm_head = if cfg.tie_word_embeddings {
            None
        } else if has_any_linear("language_model.lm_head") {
            Some(Qwen35Linear::load_from_safetensors(
                &loader,
                "language_model.lm_head",
                false,
            )?)
        } else if has_any_linear("model.lm_head") {
            Some(Qwen35Linear::load_from_safetensors(
                &loader,
                "model.lm_head",
                false,
            )?)
        } else if has_any_linear("lm_head") {
            Some(Qwen35Linear::load_from_safetensors(&loader, "lm_head", false)?)
        } else {
            // Base VLM / tied checkpoints may omit `lm_head` even when `tie_word_embeddings` is false.
            None
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("{prefix}.layers.{l}");
            let input_layernorm = load_qwen35_norm(
                &loader,
                &format!("{lp}.input_layernorm.weight"),
                cfg.rms_norm_eps,
                zero_centered_norms,
            )?;
            let post_attention_layernorm = load_qwen35_norm(
                &loader,
                &format!("{lp}.post_attention_layernorm.weight"),
                cfg.rms_norm_eps,
                zero_centered_norms,
            )?;
            let lt = cfg
                .layer_types
                .get(l)
                .copied()
                .unwrap_or(LayerType::LinearAttention);
            let mixer = match lt {
                LayerType::LinearAttention => Qwen35Mixer::Linear(Box::new(
                    load_qwen35_deltanet_safetensors(&loader, &format!("{lp}.linear_attn"), &cfg)?,
                )),
                LayerType::FullAttention => Qwen35Mixer::Full(Box::new(
                    load_qwen35_attention_safetensors(
                        &loader,
                        &format!("{lp}.self_attn"),
                        &cfg,
                        zero_centered_norms,
                    )?,
                )),
            };
            let is_moe = cfg.is_moe_layer(l);
            let ffn = load_qwen35_ffn_safetensors(
                &loader,
                &format!("{lp}.mlp"),
                cfg.num_experts,
                cfg.num_experts_per_tok,
                cfg.norm_topk_prob,
                is_moe,
            )?;
            layers.push(Qwen35DecoderLayer {
                layer_idx: l,
                input_layernorm,
                mixer,
                post_attention_layernorm,
                ffn,
            });
        }

        let vision = if language_only {
            None
        } else {
            Qwen35VisionTower::try_load(&loader, cfg.vision_config.as_ref())?
        };

        let mtp = if mtp_enabled && cfg.mtp_num_hidden_layers > 0 {
            let mtp_prefix = if has_any_linear("language_model.mtp.fc") {
                Some("language_model.mtp")
            } else if has_any_linear("mtp.fc") {
                Some("mtp")
            } else {
                None
            };
            if let Some(mp) = mtp_prefix {
                let pre_fc_norm_hidden = load_qwen35_norm(
                    &loader,
                    &format!("{mp}.pre_fc_norm_hidden.weight"),
                    cfg.rms_norm_eps,
                    zero_centered_norms,
                )?;
                let pre_fc_norm_embedding = load_qwen35_norm(
                    &loader,
                    &format!("{mp}.pre_fc_norm_embedding.weight"),
                    cfg.rms_norm_eps,
                    zero_centered_norms,
                )?;
                let fc = Qwen35Linear::load_from_safetensors(&loader, &format!("{mp}.fc"), false)?;
                let mtp_norm = load_qwen35_norm(
                    &loader,
                    &format!("{mp}.norm.weight"),
                    cfg.rms_norm_eps,
                    zero_centered_norms,
                )?;
                let eff_exp = cfg.mtp_num_experts.unwrap_or(cfg.num_experts);
                let eff_topk = cfg.mtp_num_experts_per_tok.unwrap_or(cfg.num_experts_per_tok);
                let mut mtp_layers = Vec::with_capacity(cfg.mtp_num_hidden_layers);
                for ml in 0..cfg.mtp_num_hidden_layers {
                    let mlp = format!("{mp}.layers.{ml}");
                    let in_ln = load_qwen35_norm(
                        &loader,
                        &format!("{mlp}.input_layernorm.weight"),
                        cfg.rms_norm_eps,
                        zero_centered_norms,
                    )?;
                    let post_ln = load_qwen35_norm(
                        &loader,
                        &format!("{mlp}.post_attention_layernorm.weight"),
                        cfg.rms_norm_eps,
                        zero_centered_norms,
                    )?;
                    let attn = load_qwen35_attention_safetensors(
                        &loader,
                        &format!("{mlp}.self_attn"),
                        &cfg,
                        zero_centered_norms,
                    )?;
                    let mtp_is_moe = eff_exp > 0
                        && (has_any_linear(&format!("{mlp}.mlp.gate"))
                            || loader.contains(&format!("{mlp}.mlp.experts.gate_up_proj"))
                            || loader.has_trellis_experts(&format!("{mlp}.mlp.switch_mlp")));
                    let ffn = load_qwen35_ffn_safetensors(
                        &loader,
                        &format!("{mlp}.mlp"),
                        eff_exp,
                        eff_topk,
                        cfg.norm_topk_prob,
                        mtp_is_moe,
                    )?;
                    mtp_layers.push(Qwen35MtpLayer {
                        input_layernorm: in_ln,
                        self_attn: attn,
                        post_attention_layernorm: post_ln,
                        ffn,
                    });
                }
                Some(Qwen35MtpModule {
                    pre_fc_norm_hidden,
                    pre_fc_norm_embedding,
                    fc,
                    layers: mtp_layers,
                    norm: mtp_norm,
                    hidden_variant: cfg.mtp_hidden_variant,
                    max_draft_depth: 3,
                })
            } else {
                None
            }
        } else {
            None
        };

        let dflash_capture_layers = if dflash_enabled && cfg.num_hidden_layers >= 4 {
            let n = cfg.num_hidden_layers;
            vec![n / 4, n / 2, (3 * n) / 4, n - 1]
        } else {
            Vec::new()
        };

        let (graph_spec, graph_ids) =
            build_qwen35_graph_spec(&model_id, &cfg, vision.is_some(), mtp.is_some());
        let chat_adapter: Arc<dyn ModelChatAdapter> = Arc::new(Qwen35ChatAdapter::with_family(
            cfg.model_type.clone(),
            cfg.eos_token_ids.clone(),
            cfg.image_token_id,
        ));

        loader.advise_dontneed();
        Ok(Self {
            model_id,
            config: cfg,
            embed_tokens,
            layers,
            norm,
            lm_head,
            vision,
            mtp,
            dflash_capture_layers,
            graph_spec,
            graph_ids,
            chat_adapter,
        })
    }

    /// Loads a native GGUF `qwen35` (dense) or `qwen35moe` (MoE) checkpoint (`GgufImage.cpp:659-745`).
    pub fn load_from_gguf(model_id: impl Into<String>, path: &Path) -> Result<Self, MlxError> {
        Self::load_from_gguf_with_context(model_id, path, None)
    }

    /// Same as [`Self::load_from_gguf`], optionally extending RoPE via static YaRN when
    /// `max_context > config.max_position_embeddings` (preserving checkpoint-declared YaRN).
    pub fn load_from_gguf_with_context(
        model_id: impl Into<String>,
        path: &Path,
        max_context: Option<usize>,
    ) -> Result<Self, MlxError> {
        let model_id = model_id.into();
        let archive = GgufArchive::open(path)?;
        let mut cfg = Qwen35Config::from_gguf(&archive)?;
        if let Some(ctx) = max_context {
            cfg = cfg.with_yarn_context_window(ctx);
        }

        let has_output_weight = archive.index().tensor("output.weight").is_some();
        let embed_info = archive
            .index()
            .tensor("token_embd.weight")
            .ok_or_else(|| MlxError::InvalidArg("GGUF missing `token_embd.weight`".into()))?;
        let embed_class = rumlx_mlx::gguf::classify_tensor(embed_info);
        let mut tied_fallback_head: Option<Qwen35Linear> = None;
        let embed_tokens = match embed_class {
            GgufTensorClass::RawEmbedRows => {
                let raw = archive.load_raw_embed_rows("token_embd.weight")?;
                let mut g_emb = GgufEmbedding::from_raw_table(raw);
                if !has_output_weight {
                    if embed_info.dims.len() == 2
                        && (embed_info.dims[1] as usize).is_multiple_of(64)
                        && GgufQuantFormat::from_ggml_type(
                            embed_info.ggml_type,
                            embed_info.dims[0] as usize,
                        )
                        .is_ok()
                    {
                        let tied = archive.load_mdgg_linear("token_embd.weight")?;
                        g_emb = g_emb.with_tied_linear(tied);
                    } else {
                        let deq = archive
                            .load_small_quant_dequant("token_embd.weight", Dtype::BFloat16)?;
                        tied_fallback_head = Some(Qwen35Linear::from_inner(
                            MaybeQuantizedLinear::Dense(Linear::from_weights(deq, None)),
                        ));
                    }
                }
                MaybeQuantizedEmbedding::Gguf(g_emb)
            }
            GgufTensorClass::SmallQuantDequant => MaybeQuantizedEmbedding::Dense(
                Embedding::from_weight(
                    archive.load_small_quant_dequant("token_embd.weight", Dtype::BFloat16)?,
                ),
            ),
            _ => MaybeQuantizedEmbedding::Dense(Embedding::from_weight(
                archive.load_native_float("token_embd.weight")?,
            )),
        };

        let norm = RmsNorm::from_weight(
            archive.load_native_float("output_norm.weight")?,
            RmsNormConfig {
                eps: cfg.rms_norm_eps,
                zero_centered_unshifted: false,
                group_size: None,
                compute_f32: false,
            },
        )?;
        let lm_head = if has_output_weight {
            Some(Qwen35Linear::from_inner(load_gguf_linear_qwen35(
                &archive,
                "output.weight",
                None,
            )?))
        } else {
            tied_fallback_head
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("blk.{l}");
            let input_layernorm = RmsNorm::from_weight(
                archive.load_native_float(&format!("{p}.attn_norm.weight"))?,
                RmsNormConfig {
                    eps: cfg.rms_norm_eps,
                    zero_centered_unshifted: false,
                    group_size: None,
                    compute_f32: false,
                },
            )?;
            let post_key = if archive.index().tensor(&format!("{p}.post_attention_norm.weight")).is_some() {
                format!("{p}.post_attention_norm.weight")
            } else {
                format!("{p}.ffn_norm.weight")
            };
            let post_attention_layernorm = RmsNorm::from_weight(
                archive.load_native_float(&post_key)?,
                RmsNormConfig {
                    eps: cfg.rms_norm_eps,
                    zero_centered_unshifted: false,
                    group_size: None,
                    compute_f32: false,
                },
            )?;

            let lt = cfg
                .layer_types
                .get(l)
                .copied()
                .unwrap_or(LayerType::LinearAttention);
            let mixer = match lt {
                LayerType::LinearAttention => {
                    let dn_cfg = GatedDeltaNetConfig {
                        hidden_size: cfg.hidden_size as i32,
                        num_k_heads: cfg.linear_num_key_heads as i32,
                        num_v_heads: cfg.linear_num_value_heads as i32,
                        key_head_dim: cfg.linear_key_head_dim as i32,
                        value_head_dim: cfg.linear_value_head_dim as i32,
                        conv_kernel_size: cfg.linear_conv_kernel_dim as i32,
                        rms_norm_eps: cfg.rms_norm_eps,
                        gate_act: OutputGateAct::Silu,
                    };
                    let hk = cfg.linear_num_key_heads;
                    let hv = cfg.linear_num_value_heads;
                    let dk = cfg.linear_key_head_dim;
                    let dv = cfg.linear_value_head_dim;
                    let key_rows = 2 * hk * dk;

                    let qkv_order = GgufTiledVHeadRowOrder {
                        from_row: key_rows,
                        num_k_heads: hk,
                        num_v_heads: hv,
                        head_rows: dv,
                    };
                    let gate_order = GgufTiledVHeadRowOrder {
                        from_row: 0,
                        num_k_heads: hk,
                        num_v_heads: hv,
                        head_rows: dv,
                    };
                    let conv_dim = dn_cfg.conv_dim() as usize;
                    let value_rows = hv * dv;
                    let (in_proj_qkv, in_proj_z) =
                        if archive.index().tensor(&format!("{p}.attn_qkv.weight")).is_some() {
                            (
                                load_gguf_linear_qwen35(
                                    &archive,
                                    &format!("{p}.attn_qkv.weight"),
                                    Some(qkv_order),
                                )?,
                                load_gguf_linear_qwen35(
                                    &archive,
                                    &format!("{p}.attn_gate.weight"),
                                    Some(gate_order),
                                )?,
                            )
                        } else {
                            // `llama.cpp` fused `ATTN_QKV_GATE`: qkv rows [0..conv_dim), then gate rows [conv_dim..conv_dim+value_rows).
                            let fused_name = format!("{p}.attn_qkv_gate.weight");
                            let qkv = load_gguf_linear_row_range_qwen35(
                                &archive,
                                &fused_name,
                                0,
                                conv_dim,
                                Some(qkv_order),
                            )?;
                            let gate = load_gguf_linear_row_range_qwen35(
                                &archive,
                                &fused_name,
                                conv_dim,
                                value_rows,
                                Some(gate_order),
                            )?;
                            (qkv, gate)
                        };
                    let load_ab = |name: &str| -> Result<MaybeQuantizedLinear, MlxError> {
                        let info = archive.index().tensor(name).ok_or_else(|| {
                            MlxError::InvalidArg(format!("GGUF missing `{name}`"))
                        })?;
                        let raw = match rumlx_mlx::gguf::classify_tensor(info) {
                            GgufTensorClass::NativeFloat => archive.load_native_float(name)?,
                            _ => archive.load_small_quant_dequant(name, Dtype::BFloat16)?,
                        };
                        let perm = permute_qwen4exp_gdn_v_heads_grouped(&raw, 0, hk, hv, 1)?;
                        Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(perm, None)))
                    };
                    let (in_proj_a, in_proj_b) =
                        if archive.index().tensor(&format!("{p}.ssm_alpha.weight")).is_some() {
                            (
                                load_ab(&format!("{p}.ssm_alpha.weight"))?,
                                load_ab(&format!("{p}.ssm_beta.weight"))?,
                            )
                        } else {
                            // `llama.cpp` fused `SSM_BETA_ALPHA_CAT`: beta rows [0..hv) FIRST, alpha rows [hv..2*hv) SECOND.
                            let fused_name = format!("{p}.ssm_beta_alpha.weight");
                            let info = archive.index().tensor(&fused_name).ok_or_else(|| {
                                MlxError::InvalidArg(format!(
                                    "GGUF missing `{p}.ssm_alpha.weight` and `{fused_name}`"
                                ))
                            })?;
                            let raw = match rumlx_mlx::gguf::classify_tensor(info) {
                                GgufTensorClass::NativeFloat => archive.load_native_float(&fused_name)?,
                                _ => archive.load_small_quant_dequant(&fused_name, Dtype::BFloat16)?,
                            };
                            let hv_i32 = hv as i32;
                            if raw.dim(0) < hv_i32 * 2 {
                                return Err(MlxError::ShapeMismatch(format!(
                                    "`{fused_name}` rows {} < 2*hv ({})",
                                    raw.dim(0),
                                    hv_i32 * 2
                                )));
                            }
                            let raw_b = raw.slice_axis(0, 0, hv_i32)?;
                            let raw_a = raw.slice_axis(0, hv_i32, hv_i32 * 2)?;
                            let perm_a = permute_qwen4exp_gdn_v_heads_grouped(&raw_a, 0, hk, hv, 1)?;
                            let perm_b = permute_qwen4exp_gdn_v_heads_grouped(&raw_b, 0, hk, hv, 1)?;
                            (
                                MaybeQuantizedLinear::Dense(Linear::from_weights(perm_a, None)),
                                MaybeQuantizedLinear::Dense(Linear::from_weights(perm_b, None)),
                            )
                        };

                    let conv_raw = archive.load_native_float(&format!("{p}.ssm_conv1d.weight"))?;
                    let conv_2d = normalize_conv1d_weight(
                        conv_raw,
                        dn_cfg.conv_dim(),
                        dn_cfg.conv_kernel_size,
                    )?;
                    let conv1d_weight =
                        permute_qwen4exp_gdn_v_heads_grouped(&conv_2d, key_rows, hk, hv, dv)?;
                    let ssm_a = permute_qwen4exp_gdn_v_heads_grouped(
                        &archive.load_native_float(&format!("{p}.ssm_a"))?,
                        0,
                        hk,
                        hv,
                        1,
                    )?;
                    let dt_bias = permute_qwen4exp_gdn_v_heads_grouped(
                        &archive.load_native_float(&format!("{p}.ssm_dt.bias"))?,
                        0,
                        hk,
                        hv,
                        1,
                    )?;
                    let ssm_norm = RmsNormGated::from_weight(
                        archive.load_native_float(&format!("{p}.ssm_norm.weight"))?,
                        cfg.rms_norm_eps,
                        OutputGateAct::Silu,
                    );
                    let out_proj =
                        load_gguf_linear_qwen35(&archive, &format!("{p}.ssm_out.weight"), None)?;
                    let dn = GatedDeltaNetLayer::from_parts_with_options(
                        dn_cfg,
                        in_proj_qkv,
                        in_proj_z,
                        in_proj_a,
                        in_proj_b,
                        conv1d_weight,
                        ssm_a,
                        dt_bias,
                        ssm_norm,
                        out_proj,
                        true, // GGUF `ssm_a` is already `-exp(A_log)`
                        true, // GGUF tiled V-head column layout in `ssm_out.weight`
                    )?;
                    Qwen35Mixer::Linear(Box::new(Qwen35DeltaNet::Fused(Box::new(dn))))
                }
                LayerType::FullAttention => {
                    let q_proj = Qwen35Linear::from_inner(load_gguf_linear_qwen35(
                        &archive,
                        &format!("{p}.attn_q.weight"),
                        None,
                    )?);
                    let k_proj = Qwen35Linear::from_inner(load_gguf_linear_qwen35(
                        &archive,
                        &format!("{p}.attn_k.weight"),
                        None,
                    )?);
                    let v_proj = Qwen35Linear::from_inner(load_gguf_linear_qwen35(
                        &archive,
                        &format!("{p}.attn_v.weight"),
                        None,
                    )?);
                    let o_proj = Qwen35Linear::from_inner(load_gguf_linear_qwen35(
                        &archive,
                        &format!("{p}.attn_output.weight"),
                        None,
                    )?);
                    let q_norm = RmsNorm::from_weight(
                        archive.load_native_float(&format!("{p}.attn_q_norm.weight"))?,
                        RmsNormConfig {
                            eps: cfg.rms_norm_eps,
                            zero_centered_unshifted: false,
                            group_size: None,
                            compute_f32: false,
                        },
                    )?;
                    let k_norm = RmsNorm::from_weight(
                        archive.load_native_float(&format!("{p}.attn_k_norm.weight"))?,
                        RmsNormConfig {
                            eps: cfg.rms_norm_eps,
                            zero_centered_unshifted: false,
                            group_size: None,
                            compute_f32: false,
                        },
                    )?;
                    let rope = Qwen35Rope::new(cfg.rotary_dim(), cfg.rope_theta, cfg.yarn)?;
                    Qwen35Mixer::Full(Box::new(Qwen35Attention {
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        q_norm,
                        k_norm,
                        rope,
                        num_heads: cfg.num_attention_heads as i32,
                        num_kv_heads: cfg.num_key_value_heads as i32,
                        head_dim: cfg.head_dim as i32,
                        scale: (cfg.head_dim as f32).powf(-0.5),
                    }))
                }
            };

            let ffn = if cfg.is_moe_layer(l) {
                let gate = Qwen35Linear::from_inner(load_gguf_linear_qwen35(
                    &archive,
                    &format!("{p}.ffn_gate_inp.weight"),
                    None,
                )?);
                let switch_mlp = if archive
                    .index()
                    .tensor(&format!("{p}.ffn_gate_exps.weight"))
                    .is_some()
                {
                    let gate_exps =
                        load_gguf_switch_linear_qwen35(&archive, &format!("{p}.ffn_gate_exps.weight"))?;
                    let up_exps =
                        load_gguf_switch_linear_qwen35(&archive, &format!("{p}.ffn_up_exps.weight"))?;
                    let down_exps =
                        load_gguf_switch_linear_qwen35(&archive, &format!("{p}.ffn_down_exps.weight"))?;
                    SwitchGlu {
                        gate_proj: gate_exps,
                        up_proj: up_exps,
                        down_proj: down_exps,
                    }
                } else {
                    // `llama.cpp` fused `ffn_gate_up_exps.weight` (`[K, 2*I, E]`): first I rows gate, next I rows up.
                    let gate_up_exps = load_gguf_switch_linear_qwen35(
                        &archive,
                        &format!("{p}.ffn_gate_up_exps.weight"),
                    )?;
                    let down_exps =
                        load_gguf_switch_linear_qwen35(&archive, &format!("{p}.ffn_down_exps.weight"))?;
                    SwitchGlu {
                        gate_proj: gate_up_exps,
                        up_proj: SwitchLinear::FusedIntoGate,
                        down_proj: down_exps,
                    }
                };
                let shared_expert = if archive.index().tensor(&format!("{p}.ffn_gate_shexp.weight")).is_some() {
                    Some(SharedMlp {
                        gate_proj: load_gguf_linear_qwen35(&archive, &format!("{p}.ffn_gate_shexp.weight"), None)?,
                        up_proj: load_gguf_linear_qwen35(&archive, &format!("{p}.ffn_up_shexp.weight"), None)?,
                        down_proj: load_gguf_linear_qwen35(&archive, &format!("{p}.ffn_down_shexp.weight"), None)?,
                        gate_up_proj: None,
                    })
                } else {
                    None
                };
                let shared_expert_gate = if archive
                    .index()
                    .tensor(&format!("{p}.ffn_gate_inp_shexp.weight"))
                    .is_some()
                {
                    let mut w = archive.load_native_float(&format!("{p}.ffn_gate_inp_shexp.weight"))?;
                    if w.ndim() == 1 {
                        w = w.reshape(&[1, cfg.hidden_size as i32])?;
                    }
                    Some(Qwen35Linear::from_inner(MaybeQuantizedLinear::Dense(
                        Linear::from_weights(w, None),
                    )))
                } else {
                    None
                };
                Qwen35Ffn::Moe(Box::new(Qwen35SparseMoe {
                    gate,
                    switch_mlp,
                    shared_expert,
                    shared_expert_gate,
                    num_experts: cfg.num_experts as i32,
                    top_k: cfg.num_experts_per_tok as i32,
                    norm_topk_prob: cfg.norm_topk_prob,
                }))
            } else {
                Qwen35Ffn::Dense(Box::new(Qwen35DenseMlp {
                    gate_proj: Qwen35Linear::from_inner(load_gguf_linear_qwen35(
                        &archive,
                        &format!("{p}.ffn_gate.weight"),
                        None,
                    )?),
                    up_proj: Qwen35Linear::from_inner(load_gguf_linear_qwen35(
                        &archive,
                        &format!("{p}.ffn_up.weight"),
                        None,
                    )?),
                    down_proj: Qwen35Linear::from_inner(load_gguf_linear_qwen35(
                        &archive,
                        &format!("{p}.ffn_down.weight"),
                        None,
                    )?),
                }))
            };

            layers.push(Qwen35DecoderLayer {
                layer_idx: l,
                input_layernorm,
                mixer,
                post_attention_layernorm,
                ffn,
            });
        }

        let (graph_spec, graph_ids) = build_qwen35_graph_spec(&model_id, &cfg, false, false);
        let chat_adapter: Arc<dyn ModelChatAdapter> = Arc::new(Qwen35ChatAdapter::with_family(
            cfg.model_type.clone(),
            cfg.eos_token_ids.clone(),
            cfg.image_token_id,
        ));

        Ok(Self {
            model_id,
            config: cfg,
            embed_tokens,
            layers,
            norm,
            lm_head,
            vision: None,
            mtp: None,
            dflash_capture_layers: Vec::new(),
            graph_spec,
            graph_ids,
            chat_adapter,
        })
    }

    fn project_logits(&self, normed_hidden: &MlxArray) -> Result<MlxArray, MlxError> {
        if let Some(ref head) = self.lm_head {
            head.forward(normed_hidden)
        } else {
            self.embed_tokens.as_linear(normed_hidden)
        }
    }

    /// Runs one Lightning MTP step over `(hidden_states, next_token_ids)` and returns
    /// `(logits, mtp_post_norm_hidden)`.
    pub fn mtp_forward_step(
        &self,
        hidden_states: &MlxArray,
        next_token_ids: &MlxArray,
        mtp_caches: &mut [KvCache],
        logits_keep: usize,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let mtp = self.mtp.as_ref().ok_or_else(|| {
            MlxError::Core(CoreError::UnsupportedCapability(
                "Qwen35Model has no MTP head loaded".into(),
            ))
        })?;
        let mtp_out = mtp.forward(hidden_states, next_token_ids, &self.embed_tokens, mtp_caches)?;
        let seq = mtp_out.dim(1) as usize;
        let logits_src = if logits_keep > 0 && seq > logits_keep {
            mtp_out.slice_axis(1, (seq - logits_keep) as i32, seq as i32)?
        } else {
            mtp_out.clone()
        };
        let logits = self.project_logits(&logits_src)?;
        Ok((logits, mtp_out))
    }
}

impl LlmModel for Qwen35Model {
    fn info(&self) -> LlmModelInfo {
        LlmModelInfo {
            model_id: self.model_id.clone(),
            arch: ArchitectureId::Qwen35,
            vocab_size: self.config.vocab_size,
            hidden_size: self.config.hidden_size,
            num_hidden_layers: self.config.num_hidden_layers,
            max_position_embeddings: self.config.max_position_embeddings,
            // Raw-image byte preprocessing + multimodal prefill are not yet wired on Qwen3.5;
            // report `false` honestly so HTTP rejects vision requests with 400 rather than 500.
            has_vision: false,
            has_speculative_drafter: self.mtp.is_some(),
            has_rotating_window_cache: false,
            has_independent_ring_pointers: false,
        }
    }

    fn graph_spec(&self) -> &ModelGraphSpec {
        &self.graph_spec
    }

    fn chat_adapter(&self) -> Arc<dyn ModelChatAdapter> {
        Arc::clone(&self.chat_adapter)
    }

    fn speculative_capability(&self) -> SpeculativeCapability {
        if self.mtp.is_some() {
            SpeculativeCapability::Mtp
        } else if !self.dflash_capture_layers.is_empty() {
            SpeculativeCapability::DFlash
        } else {
            SpeculativeCapability::None
        }
    }

    fn supported_hidden_taps(&self) -> &[HiddenTapKind] {
        &[
            HiddenTapKind::PreFinalNorm,
            HiddenTapKind::PostFinalNorm,
            HiddenTapKind::NextLayerMix,
        ]
    }

    fn make_llm_cache(&self, params: &LlmEffectiveParams) -> Box<dyn LlmCache> {
        let mut cache = Qwen35Cache::new(&self.config);
        cache.set_max_context(params.max_context);
        Box::new(cache)
    }

    fn forward_tokens_mode(
        &self,
        token_ids: &[u32],
        cache: &mut dyn LlmCache,
        is_speculative_verify: bool,
        logits_mode: LogitsMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError> {
        if token_ids.is_empty() {
            return Err(MlxError::InvalidArg(
                "Qwen35Model::forward_tokens_mode requires non-empty token_ids".into(),
            ));
        }
        let qcache = cache
            .as_any_mut()
            .downcast_mut::<Qwen35Cache>()
            .ok_or_else(|| MlxError::InvalidArg("expected Qwen35Cache".into()))?;
        if qcache.layers.len() != self.layers.len() {
            return Err(MlxError::InvalidArg(format!(
                "Qwen35Cache layer count ({}) != model layers ({})",
                qcache.layers.len(),
                self.layers.len()
            )));
        }

        let seq_len = token_ids.len() as i32;
        let ids_i32: Vec<i32> = token_ids.iter().map(|&t| t as i32).collect();
        let ids_arr = MlxArray::from_slice_i32(&ids_i32, &[1, seq_len])?;
        let mut hidden = self.embed_tokens.forward(&ids_arr)?;

        let capture_experts = trace.is_some_and(TraceRegistry::expert_tracing_enabled);
        if let Some(t) = trace {
            t.inc_node(self.graph_ids.embed);
        }

        let capture_set: HashSet<usize> = self.dflash_capture_layers.iter().copied().collect();
        let mut hidden_taps = Vec::new();
        let mut expert_indices = Vec::new();

        for (idx, (layer, lcache)) in self.layers.iter().zip(qcache.layers.iter_mut()).enumerate() {
            let (next_h, exp_opt) =
                layer.forward(&hidden, lcache, is_speculative_verify, capture_experts)?;
            hidden = next_h;
            if let Some(t) = trace {
                t.inc_node(self.graph_ids.layers[idx]);
            }
            if let Some(exp) = exp_opt {
                expert_indices.push((self.graph_ids.layers[idx], exp));
            }
            if capture_set.contains(&idx) {
                hidden_taps.push(HiddenTap {
                    kind: HiddenTapKind::NextLayerMix,
                    source_index: Some(idx),
                    tensor: hidden.clone(),
                });
            }
        }

        let pre_norm_hidden = hidden;
        let post_norm_hidden = self.norm.forward(&pre_norm_hidden)?;

        hidden_taps.push(HiddenTap {
            kind: HiddenTapKind::PreFinalNorm,
            source_index: None,
            tensor: pre_norm_hidden,
        });
        hidden_taps.push(HiddenTap {
            kind: HiddenTapKind::PostFinalNorm,
            source_index: None,
            tensor: post_norm_hidden.clone(),
        });

        let logits = match logits_mode {
            LogitsMode::Skip => MlxArray::zeros(&[1, 0, self.config.vocab_size as i32], post_norm_hidden.dtype())?,
            LogitsMode::LastTokenOnly => {
                let last = post_norm_hidden.slice_axis(1, seq_len - 1, seq_len)?;
                if let Some(t) = trace {
                    t.inc_node(self.graph_ids.lm_head);
                }
                self.project_logits(&last)?
            }
            LogitsMode::AllTokens => {
                if let Some(t) = trace {
                    t.inc_node(self.graph_ids.lm_head);
                }
                self.project_logits(&post_norm_hidden)?
            }
        };

        Ok(LlmForwardOutput {
            logits,
            hidden_taps,
            expert_indices,
        })
    }

    fn rollback_cache(
        &self,
        cache: &mut dyn LlmCache,
        accepted: usize,
        num_drafts: usize,
    ) -> Result<(), MlxError> {
        let qcache = cache
            .as_any_mut()
            .downcast_mut::<Qwen35Cache>()
            .ok_or_else(|| MlxError::InvalidArg("expected Qwen35Cache".into()))?;
        qcache.rollback_speculative(accepted, num_drafts)
    }

    fn speculative_max_draft_tokens(&self) -> usize {
        self.mtp.as_ref().map(|m| m.max_draft_depth).unwrap_or(0)
    }

    fn make_speculative_state(
        &self,
        params: &LlmEffectiveParams,
    ) -> Option<Box<dyn SpeculativeDraftState>> {
        if !params.mtp_enabled {
            return None;
        }
        self.mtp.as_ref().map(|m| {
            Box::new(Qwen35MtpState::new(m.layers.len())) as Box<dyn SpeculativeDraftState>
        })
    }

    fn observe_speculative_taps(
        &self,
        taps: &[HiddenTap],
        token_ids: &[u32],
        committed_count: usize,
        state: &mut dyn SpeculativeDraftState,
    ) -> Result<(), MlxError> {
        let (Some(mtp), Some(st)) = (
            self.mtp.as_ref(),
            state.as_any_mut().downcast_mut::<Qwen35MtpState>(),
        ) else {
            return Ok(());
        };
        if committed_count == 0 {
            return Ok(());
        }
        let want_kind = match mtp.hidden_variant {
            Qwen35MtpHiddenVariant::PreFinalNorm => HiddenTapKind::PreFinalNorm,
            Qwen35MtpHiddenVariant::PostFinalNorm => HiddenTapKind::PostFinalNorm,
        };
        let Some(tap) = taps.iter().find(|t| t.kind == want_kind) else {
            return Ok(());
        };
        let h_slice = if (tap.tensor.dim(1) as usize) > committed_count {
            tap.tensor.slice_axis(1, 0, committed_count as i32)?
        } else {
            tap.tensor.clone()
        };
        let tok_slice = &token_ids[..committed_count.min(token_ids.len())];
        st.last_hidden = Some(h_slice.slice_axis(
            1,
            (h_slice.dim(1) - 1).max(0),
            h_slice.dim(1),
        )?);
        if let Some(prev) = st.pending_hidden.take() {
            st.pending_hidden = Some(ops::concatenate(&[&prev, &h_slice], 1)?);
        } else {
            st.pending_hidden = Some(h_slice);
        }
        st.pending_tokens.extend_from_slice(tok_slice);
        Ok(())
    }

    fn propose_speculative_drafts(
        &self,
        anchor_tok: u32,
        max_drafts: usize,
        history_gpu: Option<&MlxArray>,
        sampling: &GpuSamplingConfig,
        rng_keys: &[MlxArray],
        state: &mut dyn SpeculativeDraftState,
    ) -> Result<GenericDraftOutput, MlxError> {
        let mtp = self.mtp.as_ref().ok_or_else(|| {
            MlxError::Core(CoreError::UnsupportedCapability(
                "Qwen35Model has no MTP head".into(),
            ))
        })?;
        let st = state
            .as_any_mut()
            .downcast_mut::<Qwen35MtpState>()
            .ok_or_else(|| MlxError::InvalidArg("expected Qwen35MtpState".into()))?;

        let steps = max_drafts.min(mtp.max_draft_depth);
        if steps == 0 {
            return Ok(GenericDraftOutput {
                tokens: Vec::new(),
                densities: Vec::new(),
            });
        }

        // Fold committed `(h_0..h_{m-1}, t_1..t_{m-1}, anchor_tok)` through MTP KV cache,
        // remembering pre-chain cache length so speculative chain steps > 0 roll back cleanly.
        let (first_h, first_toks) = if let Some(h_all) = st.pending_hidden.take() {
            let mut toks_i32: Vec<i32> = st
                .pending_tokens
                .iter()
                .skip(1)
                .map(|&t| t as i32)
                .collect();
            toks_i32.push(anchor_tok as i32);
            st.pending_tokens.clear();
            let n = h_all.dim(1) as usize;
            if toks_i32.len() == n {
                (h_all, MlxArray::from_slice_i32(&toks_i32, &[1, n as i32])?)
            } else {
                let last_h = h_all.slice_axis(1, (n - 1) as i32, n as i32)?;
                (last_h, MlxArray::from_slice_i32(&[anchor_tok as i32], &[1, 1])?)
            }
        } else if let Some(ref lh) = st.last_hidden {
            (lh.clone(), MlxArray::from_slice_i32(&[anchor_tok as i32], &[1, 1])?)
        } else {
            return Ok(GenericDraftOutput {
                tokens: Vec::new(),
                densities: Vec::new(),
            });
        };

        let mut tokens = Vec::with_capacity(steps);
        let mut densities = Vec::with_capacity(steps);

        let (logits0, mut cur_h) = self.mtp_forward_step(&first_h, &first_toks, &mut st.caches, 1)?;
        let committed_mtp_offset = st.caches.first().map(|c| c.offset).unwrap_or(0);
        let cur_h_last = cur_h.slice_axis(1, cur_h.dim(1) - 1, cur_h.dim(1))?;
        cur_h = cur_h_last;

        let step_hist0 =
            crate::speculative::build_draft_step_history(history_gpu, &tokens, sampling)?;
        let (mut prev_tok, dens0) = crate::speculative::sample_generic_draft_step(
            &logits0,
            step_hist0.as_ref(),
            sampling,
            rng_keys.first(),
        )?;
        tokens.push(prev_tok.clone());
        densities.push(dens0);

        for s in 1..steps {
            let next_ids = prev_tok.reshape(&[1, 1])?.astype(Dtype::Int32)?;
            let (logits_s, next_h) = self.mtp_forward_step(&cur_h, &next_ids, &mut st.caches, 1)?;
            let step_hist_s =
                crate::speculative::build_draft_step_history(history_gpu, &tokens, sampling)?;
            let (tok_s, dens_s) = crate::speculative::sample_generic_draft_step(
                &logits_s,
                step_hist_s.as_ref(),
                sampling,
                rng_keys.get(s),
            )?;
            tokens.push(tok_s.clone());
            densities.push(dens_s);
            prev_tok = tok_s;
            cur_h = next_h;
        }

        // Trim speculative chain entries (> 0) from MTP KV cache so the next verify round
        // starts cleanly from `committed_mtp_offset`.
        let extra = st
            .caches
            .first()
            .map(|c| c.offset)
            .unwrap_or(0)
            .saturating_sub(committed_mtp_offset);
        if extra > 0 {
            for c in &mut st.caches {
                c.trim(extra);
            }
        }

        Ok(GenericDraftOutput { tokens, densities })
    }
}

/// Ensures `Qwen35Model` satisfies `LlmModel: Send`.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<Qwen35Model>();
};
