use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use lru::LruCache;
use parking_lot::Mutex;
use rumlx_core::TraceRegistry;
use rumlx_mlx::{
    CompiledFn, Dtype, Linear, MaybeQuantizedLinear, MlxArray, MlxError, QuantConfig,
    QuantizedLinear, RmsNorm, RmsNormConfig, SafetensorsLoader, eval, fast, fused_qk_norm_rope,
    fused_swiglu, ops, safe_clear_cache,
};
use tracing::{debug, info};

use crate::config::{
    ComputePrecision, GRAPH_NODE_TRANSFORMER_FIRST, ImageError, QuantizeOption, TransformerConfig,
};
use crate::lora::LoraBank;
use crate::step_cache::FirstBlockStepCache;

const ROPE_LUT_POS_LEN: usize = 8192;
const ROPE_LUT_NEG_LEN: usize = 1024;
const ROPE_LUT_TOTAL_LEN: usize = ROPE_LUT_POS_LEN + ROPE_LUT_NEG_LEN;

/// Precomputed GPU cosine/sine tables covering indices `[0..8192)` and `[-1024..-1]`
/// (`3rd/mflux/src/mflux/models/qwen21/model/qwen21_transformer/qwen21_rope.py:18-26`).
#[derive(Debug)]
struct RopeGpuTables {
    cos: [MlxArray; 3],
    sin: [MlxArray; 3],
}

impl RopeGpuTables {
    fn build(omegas: &[Vec<f32>; 3]) -> Result<Self, MlxError> {
        let mut indices = Vec::with_capacity(ROPE_LUT_TOTAL_LEN);
        for p in 0..ROPE_LUT_POS_LEN {
            indices.push(p as f32);
        }
        // Negative indices [-1024, ..., -1] stored at slots [8192..9216], matching Python negative indexing.
        for n in (1..=ROPE_LUT_NEG_LEN).rev() {
            indices.push(-(n as f32));
        }

        let build_axis = |omega: &[f32]| -> Result<(MlxArray, MlxArray), MlxError> {
            let half = omega.len();
            let mut c_buf = vec![0.0f32; ROPE_LUT_TOTAL_LEN * half];
            let mut s_buf = vec![0.0f32; ROPE_LUT_TOTAL_LEN * half];
            for (row_idx, &pos) in indices.iter().enumerate() {
                let row = row_idx * half;
                for (k, &w) in omega.iter().enumerate() {
                    let angle = pos * w;
                    c_buf[row + k] = angle.cos();
                    s_buf[row + k] = angle.sin();
                }
            }
            let shape = [ROPE_LUT_TOTAL_LEN as i32, half as i32];
            let c = MlxArray::from_slice_f32(&c_buf, &shape)?;
            let s = MlxArray::from_slice_f32(&s_buf, &shape)?;
            Ok((c, s))
        };

        let (c0, s0) = build_axis(&omegas[0])?;
        let (c1, s1) = build_axis(&omegas[1])?;
        let (c2, s2) = build_axis(&omegas[2])?;
        eval(&[&c0, &s0, &c1, &s1, &c2, &s2])?;
        Ok(Self {
            cos: [c0, c1, c2],
            sin: [s0, s1, s2],
        })
    }
}

/// 3-axis (frame, height, width) rotary positional embedding for `QwenImage21Transformer2DModel`.
///
/// Aligns with `3rd/mflux/src/mflux/models/qwen21/model/qwen21_transformer/qwen21_rope.py`:
/// - `theta = 10000.0`, `axes_dims_rope = [16, 56, 56]` (sum = 128 = `head_dim`, 64 angle pairs).
/// - Text tokens advance a shared position `0..text_len` on all 3 axes.
/// - Image tokens freeze the frame axis at `text_len` and use a zero-centered 2D grid
///   `[-(h - h/2) .. h/2)` × `[-(w - w/2) .. w/2)` so spatial coordinates do not drift with prompt length.
/// - Precomputes GPU lookup tables covering `[0..8192)` and `[-1024..-1]` for O(1) GPU gather.
#[derive(Debug, Clone)]
pub struct Qwen21Rope {
    pub theta: f32,
    pub axes_dim: [usize; 3],
    omegas: [Vec<f32>; 3],
    gpu_tables: Arc<Mutex<Option<RopeGpuTables>>>,
}

impl Qwen21Rope {
    pub fn new(theta: f32, axes_dim: [usize; 3]) -> Self {
        let make_omega = |dim: usize| -> Vec<f32> {
            let half = dim / 2;
            (0..half)
                .map(|k| {
                    let scale = (2 * k) as f32 / (dim as f32);
                    1.0 / theta.powf(scale)
                })
                .collect()
        };
        let omegas = [
            make_omega(axes_dim[0]),
            make_omega(axes_dim[1]),
            make_omega(axes_dim[2]),
        ];
        Self {
            theta,
            axes_dim,
            omegas,
            gpu_tables: Arc::new(Mutex::new(None)),
        }
    }

    /// Total half-head dimension (`sum(axes_dim) / 2`, 64 for `[16, 56, 56]`).
    pub const fn half_head_dim(&self) -> usize {
        (self.axes_dim[0] + self.axes_dim[1] + self.axes_dim[2]) / 2
    }

    #[inline]
    fn lut_slot(pos: i32) -> Option<i32> {
        if pos >= 0 && (pos as usize) < ROPE_LUT_POS_LEN {
            Some(pos)
        } else if pos < 0 && ((-pos) as usize) <= ROPE_LUT_NEG_LEN {
            Some((ROPE_LUT_TOTAL_LEN as i32) + pos)
        } else {
            None
        }
    }

    /// Computes `(cos, sin)` tables of shape `[text_len + img_height * img_width, sum(axes_dim) / 2]`
    /// in `Float32` using the precomputed GPU lookup tables when indices are in `[-1024, 8192)`.
    pub fn compute_cos_sin(
        &self,
        text_len: usize,
        img_height: usize,
        img_width: usize,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let num_img = img_height * img_width;
        let seq_len = text_len + num_img;
        let h_start = -((img_height - img_height / 2) as i32);
        let w_start = -((img_width - img_width / 2) as i32);
        let h_end = (img_height / 2) as i32;
        let w_end = (img_width / 2) as i32;

        let in_lut_range = text_len < ROPE_LUT_POS_LEN
            && Self::lut_slot(h_start).is_some()
            && Self::lut_slot(h_end.saturating_sub(1).max(0)).is_some()
            && Self::lut_slot(w_start).is_some()
            && Self::lut_slot(w_end.saturating_sub(1).max(0)).is_some();

        if !in_lut_range {
            return self.compute_cos_sin_analytic(text_len, img_height, img_width);
        }

        let mut frame_idx = Vec::with_capacity(seq_len);
        let mut height_idx = Vec::with_capacity(seq_len);
        let mut width_idx = Vec::with_capacity(seq_len);

        for pos in 0..text_len {
            let slot = pos as i32;
            frame_idx.push(slot);
            height_idx.push(slot);
            width_idx.push(slot);
        }

        let frame_slot = text_len as i32;
        for ih in 0..img_height {
            let h_slot = Self::lut_slot(h_start + ih as i32).expect("in range");
            for iw in 0..img_width {
                let w_slot = Self::lut_slot(w_start + iw as i32).expect("in range");
                frame_idx.push(frame_slot);
                height_idx.push(h_slot);
                width_idx.push(w_slot);
            }
        }

        let f_arr = MlxArray::from_slice_i32(&frame_idx, &[seq_len as i32])?;
        let h_arr = MlxArray::from_slice_i32(&height_idx, &[seq_len as i32])?;
        let w_arr = MlxArray::from_slice_i32(&width_idx, &[seq_len as i32])?;

        let mut guard = self.gpu_tables.lock();
        if guard.is_none() {
            *guard = Some(RopeGpuTables::build(&self.omegas)?);
        }
        let tables = guard.as_ref().expect("gpu tables initialized");

        let c0 = ops::take_axis(&tables.cos[0], &f_arr, 0)?;
        let c1 = ops::take_axis(&tables.cos[1], &h_arr, 0)?;
        let c2 = ops::take_axis(&tables.cos[2], &w_arr, 0)?;
        let s0 = ops::take_axis(&tables.sin[0], &f_arr, 0)?;
        let s1 = ops::take_axis(&tables.sin[1], &h_arr, 0)?;
        let s2 = ops::take_axis(&tables.sin[2], &w_arr, 0)?;

        let cos = ops::concatenate(&[&c0, &c1, &c2], -1)?;
        let sin = ops::concatenate(&[&s0, &s1, &s2], -1)?;
        Ok((cos, sin))
    }

    /// Reference CPU analytic computation of `(cos, sin)` tables (also used as fallback
    /// for coordinates outside `[-1024, 8192)`).
    pub fn compute_cos_sin_analytic(
        &self,
        text_len: usize,
        img_height: usize,
        img_width: usize,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let num_img = img_height * img_width;
        let seq_len = text_len + num_img;
        let half_dim = self.half_head_dim();

        let h_start = -((img_height - img_height / 2) as i32);
        let w_start = -((img_width - img_width / 2) as i32);

        let mut cos_buf = vec![0.0f32; seq_len * half_dim];
        let mut sin_buf = vec![0.0f32; seq_len * half_dim];

        let d0 = self.omegas[0].len();
        let d1 = self.omegas[1].len();
        let d2 = self.omegas[2].len();

        for pos in 0..text_len {
            let row = pos * half_dim;
            let p = pos as f32;
            for (k, &w) in self.omegas[0].iter().enumerate() {
                let a = p * w;
                cos_buf[row + k] = a.cos();
                sin_buf[row + k] = a.sin();
            }
            for (k, &w) in self.omegas[1].iter().enumerate() {
                let a = p * w;
                cos_buf[row + d0 + k] = a.cos();
                sin_buf[row + d0 + k] = a.sin();
            }
            for (k, &w) in self.omegas[2].iter().enumerate() {
                let a = p * w;
                cos_buf[row + d0 + d1 + k] = a.cos();
                sin_buf[row + d0 + d1 + k] = a.sin();
            }
        }

        let frame_f = text_len as f32;
        let frame_cos: Vec<f32> = self.omegas[0].iter().map(|&w| (frame_f * w).cos()).collect();
        let frame_sin: Vec<f32> = self.omegas[0].iter().map(|&w| (frame_f * w).sin()).collect();

        for ih in 0..img_height {
            let h_pos = (h_start + ih as i32) as f32;
            let h_cos: Vec<f32> = self.omegas[1].iter().map(|&w| (h_pos * w).cos()).collect();
            let h_sin: Vec<f32> = self.omegas[1].iter().map(|&w| (h_pos * w).sin()).collect();

            for iw in 0..img_width {
                let w_pos = (w_start + iw as i32) as f32;
                let seq_idx = text_len + ih * img_width + iw;
                let row = seq_idx * half_dim;

                cos_buf[row..row + d0].copy_from_slice(&frame_cos);
                sin_buf[row..row + d0].copy_from_slice(&frame_sin);
                cos_buf[row + d0..row + d0 + d1].copy_from_slice(&h_cos);
                sin_buf[row + d0..row + d0 + d1].copy_from_slice(&h_sin);

                for (k, &w) in self.omegas[2].iter().enumerate().take(d2) {
                    let a = w_pos * w;
                    cos_buf[row + d0 + d1 + k] = a.cos();
                    sin_buf[row + d0 + d1 + k] = a.sin();
                }
            }
        }

        let shape = [seq_len as i32, half_dim as i32];
        let cos = MlxArray::from_slice_f32(&cos_buf, &shape)?;
        let sin = MlxArray::from_slice_f32(&sin_buf, &shape)?;
        Ok((cos, sin))
    }
}

/// Applies real-form complex-pair rotary embedding (`(2k, 2k+1)` share angle `k`) in float32,
/// matching `Qwen21Attention._apply_rope` (`qwen21_attention.py:231-243`).
///
/// - `x`: `[B, L, H, D]`
/// - `cos`, `sin`: `[L, D/2]` or `[B, L, D/2]` (`Float32`)
pub fn apply_qwen21_rope(
    x: &MlxArray,
    cos: &MlxArray,
    sin: &MlxArray,
) -> Result<MlxArray, MlxError> {
    let orig_dtype = x.dtype();
    let shape = x.shape();
    let b = shape[0];
    let l = shape[1];
    let h = shape[2];
    let d = shape[3];
    let half = d / 2;

    let x_f32 = x.astype(Dtype::Float32)?.reshape(&[b, l, h, half, 2])?;
    let x_real = x_f32.slice_axis(4, 0, 1)?.squeeze_axis(4)?;
    let x_imag = x_f32.slice_axis(4, 1, 2)?.squeeze_axis(4)?;

    let (freqs_cos, freqs_sin) = if cos.ndim() == 3 {
        let cb = cos.dim(0);
        (
            cos.reshape(&[cb, l, 1, half])?,
            sin.reshape(&[cb, l, 1, half])?,
        )
    } else {
        (
            cos.reshape(&[1, l, 1, half])?,
            sin.reshape(&[1, l, 1, half])?,
        )
    };

    let out_real = x_real.mul(&freqs_cos)?.sub(&x_imag.mul(&freqs_sin)?)?;
    let out_imag = x_real.mul(&freqs_sin)?.add(&x_imag.mul(&freqs_cos)?)?;

    let paired = ops::stack(&[&out_real, &out_imag], -1)?;
    paired.reshape(&[b, l, h, d])?.astype(orig_dtype)
}

/// Shape-polymorphic compiled `x + tanh_gate * y` residual kernel (`@partial(mx.compile, shapeless=True)`).
static COMPILED_PRE_GATED_RESIDUAL: OnceLock<Result<CompiledFn, String>> = OnceLock::new();

fn compiled_pre_gated_residual() -> Option<&'static CompiledFn> {
    COMPILED_PRE_GATED_RESIDUAL
        .get_or_init(|| {
            CompiledFn::compile_shapeless(|inputs| {
                let x = &inputs[0];
                let tanh_gate = &inputs[1];
                let y = &inputs[2];
                Ok(vec![x.add(&tanh_gate.mul(y)?)?])
            })
            .map_err(|e| e.to_string())
        })
        .as_ref()
        .ok()
}

/// Shape-polymorphic compiled `x + tanh(gate) * y` residual kernel (`qwen21_transformer_block.py:124-127`).
static COMPILED_GATED_RESIDUAL: OnceLock<Result<CompiledFn, String>> = OnceLock::new();

fn compiled_raw_gated_residual() -> Option<&'static CompiledFn> {
    COMPILED_GATED_RESIDUAL
        .get_or_init(|| {
            CompiledFn::compile_shapeless(|inputs| {
                let x = &inputs[0];
                let gate = &inputs[1];
                let y = &inputs[2];
                Ok(vec![x.add(&ops::tanh(gate)?.mul(y)?)?])
            })
            .map_err(|e| e.to_string())
        })
        .as_ref()
        .ok()
}

/// Fused compiled `x + tanh(gate) * y` matching `Qwen21TransformerBlock.gated_residual`.
pub fn gated_residual(x: &MlxArray, gate: &MlxArray, y: &MlxArray) -> Result<MlxArray, MlxError> {
    if let Some(compiled) = compiled_raw_gated_residual() {
        return compiled.call_one(&[x, gate, y]);
    }
    x.add(&ops::tanh(gate)?.mul(y)?)
}

fn apply_pre_gated_residual(
    x: &MlxArray,
    tanh_gate: &MlxArray,
    y: &MlxArray,
    use_inner_compile: bool,
) -> Result<MlxArray, MlxError> {
    if use_inner_compile
        && let Some(compiled) = compiled_pre_gated_residual()
    {
        return compiled.call_one(&[x, tanh_gate, y]);
    }
    x.add(&tanh_gate.mul(y)?)
}

/// Precomputed per-step AdaLN modulation tensors (with `1 + scale` and `tanh(gate)` hoisted
/// outside the 32-block loop, eliminating 128+ redundant ops per step and the wasted 2nd row).
#[derive(Debug, Clone)]
pub struct PreparedStepModulation {
    /// `1.0 + scale1`, shape `[1, 1, inner_dim]` (stream dtype)
    pub one_plus_scale1: MlxArray,
    /// `tanh(gate1)`, shape `[1, 1, inner_dim]` (stream dtype)
    pub tanh_gate1: MlxArray,
    /// `1.0 + scale2`, shape `[1, 1, inner_dim]` (stream dtype)
    pub one_plus_scale2: MlxArray,
    /// `tanh(gate2)`, shape `[1, 1, inner_dim]` (stream dtype)
    pub tanh_gate2: MlxArray,
    /// `1.0 + norm_out_scale`, shape `[1, 1, inner_dim]` (stream dtype)
    pub one_plus_norm_scale: MlxArray,
}

/// Sinusoidal timestep projection + 2-layer SiLU MLP (`qwen21_time_text_embed.py`).
struct Qwen21TimeTextEmbed {
    freqs: MlxArray,
    time_factor: f32,
    linear_1: MaybeQuantizedLinear,
    linear_2: MaybeQuantizedLinear,
}

impl Qwen21TimeTextEmbed {
    fn load(loader: &SafetensorsLoader, lora: &LoraBank) -> Result<Self, MlxError> {
        let half = 128usize;
        let max_period = 10_000.0f32;
        let freqs_vec: Vec<f32> = (0..half)
            .map(|i| (-max_period.ln() * (i as f32) / (half as f32)).exp())
            .collect();
        let freqs = MlxArray::from_slice_f32(&freqs_vec, &[1, half as i32])?;

        // Keep timestep embedder unquantized for exact modulation accuracy.
        let linear_1 = load_linear_with_quant(
            loader,
            "time_text_embed.timestep_embedder.linear_1",
            None,
            lora,
        )?;
        let linear_2 = load_linear_with_quant(
            loader,
            "time_text_embed.timestep_embedder.linear_2",
            None,
            lora,
        )?;

        Ok(Self {
            freqs,
            time_factor: 1000.0,
            linear_1,
            linear_2,
        })
    }

    fn forward(&self, timestep_rows: &MlxArray) -> Result<MlxArray, MlxError> {
        let t_f32 = timestep_rows
            .astype(Dtype::Float32)?
            .reshape(&[timestep_rows.size() as i32, 1])?;
        let args = t_f32
            .mul(&MlxArray::from_f32(self.time_factor))?
            .mul(&self.freqs)?;
        let cos = ops::cos(&args)?;
        let sin = ops::sin(&args)?;
        // Qwen-Image-2.1 places cos in the first half and sin in the second half.
        let proj = ops::concatenate(&[&cos, &sin], -1)?.astype(Dtype::BFloat16)?;
        let h = ops::silu(&self.linear_1.forward(&proj)?)?;
        self.linear_2.forward(&h)
    }
}

/// Text conditioning projection with zero-centered RMSNorm (`qwen21_text_projection.py`).
struct Qwen21TextProjection {
    text_norm: RmsNorm,
    in_layer: MaybeQuantizedLinear,
    out_layer: MaybeQuantizedLinear,
}

impl Qwen21TextProjection {
    fn load(
        loader: &SafetensorsLoader,
        eps: f32,
        quant: Option<QuantConfig>,
        lora: &LoraBank,
    ) -> Result<Self, MlxError> {
        // Checkpoint `txt_in.text_norm.weight` is zero-centered (median ~ -0.82 -> effective ~ 0.18).
        let raw_norm = loader.load_tensor("txt_in.text_norm.weight")?;
        let norm_w = lora.apply_diff_to_tensor("txt_in.text_norm", &raw_norm)?;
        let text_norm = RmsNorm::from_weight(
            norm_w,
            RmsNormConfig {
                eps,
                zero_centered_unshifted: true,
                group_size: None,
                compute_f32: true,
            },
        )?;
        let in_layer = load_linear_with_quant(loader, "txt_in.in_layer", quant, lora)?;
        let out_layer = load_linear_with_quant(loader, "txt_in.out_layer", quant, lora)?;
        Ok(Self {
            text_norm,
            in_layer,
            out_layer,
        })
    }

    fn forward(&self, encoder_hidden_states: &MlxArray) -> Result<MlxArray, MlxError> {
        let h = self.text_norm.forward(encoder_hidden_states)?;
        let h = self.in_layer.forward(&h)?;
        let h = ops::gelu_approx(&h)?;
        self.out_layer.forward(&h)
    }
}

/// Packed or fallback separate QKV projection.
enum QkvProjection {
    Packed(MaybeQuantizedLinear),
    Separate {
        to_q: MaybeQuantizedLinear,
        to_k: MaybeQuantizedLinear,
        to_v: MaybeQuantizedLinear,
    },
}

impl QkvProjection {
    fn pack_or_fallback(
        to_q: MaybeQuantizedLinear,
        to_k: MaybeQuantizedLinear,
        to_v: MaybeQuantizedLinear,
    ) -> Result<Self, MlxError> {
        match MaybeQuantizedLinear::concat_out_features(&[&to_q, &to_k, &to_v]) {
            Ok(packed) => {
                eval_linear_weights(&packed)?;
                drop((to_q, to_k, to_v));
                Ok(Self::Packed(packed))
            }
            Err(_) => Ok(Self::Separate { to_q, to_k, to_v }),
        }
    }

    fn is_packed(&self) -> bool {
        matches!(self, Self::Packed(_))
    }

    fn forward(
        &self,
        x: &MlxArray,
        inner_dim: i32,
    ) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
        match self {
            Self::Packed(qkv_proj) => {
                let qkv = qkv_proj.forward(x)?;
                let q = qkv.slice_axis(2, 0, inner_dim)?;
                let k = qkv.slice_axis(2, inner_dim, inner_dim * 2)?;
                let v = qkv.slice_axis(2, inner_dim * 2, inner_dim * 3)?;
                Ok((q, k, v))
            }
            Self::Separate { to_q, to_k, to_v } => Ok((
                to_q.forward(x)?,
                to_k.forward(x)?,
                to_v.forward(x)?,
            )),
        }
    }
}

/// Multi-head self-attention for `QwenImage21TransformerBlock` (`qwen21_attention.py`).
///
/// Packs `to_q/to_k/to_v` into a single QKV GEMM (for both dense and quantized weights) and
/// uses the custom Metal `fused_qk_norm_rope` kernel to eliminate ~900 small ops per step.
struct Qwen21Attention {
    qkv: QkvProjection,
    to_out: MaybeQuantizedLinear,
    norm_q_weight: MlxArray,
    norm_k_weight: MlxArray,
    num_heads: i32,
    head_dim: i32,
    eps: f32,
    compute_precision: ComputePrecision,
}

impl Qwen21Attention {
    #[allow(clippy::too_many_arguments)]
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
        quant: Option<QuantConfig>,
        compute_precision: ComputePrecision,
        lora: &LoraBank,
    ) -> Result<Self, MlxError> {
        let to_q = cast_linear_for_compute_precision(
            load_linear_with_quant(loader, &format!("{prefix}.to_q"), quant, lora)?,
            compute_precision,
        )?;
        let to_k = cast_linear_for_compute_precision(
            load_linear_with_quant(loader, &format!("{prefix}.to_k"), quant, lora)?,
            compute_precision,
        )?;
        let to_v = cast_linear_for_compute_precision(
            load_linear_with_quant(loader, &format!("{prefix}.to_v"), quant, lora)?,
            compute_precision,
        )?;
        let qkv = QkvProjection::pack_or_fallback(to_q, to_k, to_v)?;

        let to_out = cast_linear_for_compute_precision(
            load_linear_with_quant(loader, &format!("{prefix}.to_out.0"), quant, lora)?,
            compute_precision,
        )?;

        // Q/K norms in QwenImage21Attention are standard 1-centered RMSNorms (median ~ 1.13).
        let raw_nq = loader.load_tensor(&format!("{prefix}.norm_q.weight"))?;
        let raw_nk = loader.load_tensor(&format!("{prefix}.norm_k.weight"))?;
        let nq = lora.apply_diff_to_tensor(&format!("{prefix}.norm_q"), &raw_nq)?;
        let nk = lora.apply_diff_to_tensor(&format!("{prefix}.norm_k"), &raw_nk)?;
        let target_dt = compute_precision.dtype();
        let norm_q_weight = if nq.dtype() == target_dt {
            nq.contiguous()?
        } else {
            nq.astype(target_dt)?.contiguous()?
        };
        let norm_k_weight = if nk.dtype() == target_dt {
            nk.contiguous()?
        } else {
            nk.astype(target_dt)?.contiguous()?
        };
        eval(&[&norm_q_weight, &norm_k_weight])?;

        Ok(Self {
            qkv,
            to_out,
            norm_q_weight,
            norm_k_weight,
            num_heads: num_heads as i32,
            head_dim: head_dim as i32,
            eps,
            compute_precision,
        })
    }

    fn project_qkv(
        &self,
        hidden_states: &MlxArray,
        rope_cos: &MlxArray,
        rope_sin: &MlxArray,
    ) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
        let shape = hidden_states.shape();
        let b = shape[0];
        let l = shape[1];
        let inner = self.num_heads * self.head_dim;

        let x_c = self.compute_precision.to_compute(hidden_states)?;
        let (q_raw, k_raw, v_raw) = self.qkv.forward(&x_c, inner)?;

        // Single Metal kernel: zero-copy strided Q/K RMSNorm + FP32 complex-pair RoPE + [B,H,L,D] transpose.
        let (q, k) = fused_qk_norm_rope(
            &q_raw,
            &k_raw,
            &self.norm_q_weight,
            &self.norm_k_weight,
            rope_cos,
            rope_sin,
            self.eps,
        )?;

        let v = v_raw
            .reshape(&[b, l, self.num_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        Ok((q, k, v))
    }

    fn unproject(&self, attn_out: &MlxArray, stream_dtype: Dtype) -> Result<MlxArray, MlxError> {
        let shape = attn_out.shape();
        let b = shape[0];
        let l = shape[2];
        let flat = attn_out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, l, self.num_heads * self.head_dim])?;
        let out = self.to_out.forward(&flat)?;
        self.compute_precision.to_stream(&out, stream_dtype)
    }

    /// Causal attention over text tokens only, returning `(out, key_text, value_text)`.
    fn text_attention(
        &self,
        hidden_states: &MlxArray,
        rope_cos: &MlxArray,
        rope_sin: &MlxArray,
    ) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
        let stream_dtype = hidden_states.dtype();
        let (q, k, v) = self.project_qkv(hidden_states, rope_cos, rope_sin)?;
        let scale = (self.head_dim as f32).powf(-0.5);
        let seq_len = q.dim(2);
        let mask_mode = if seq_len > 1 { "causal" } else { "" };
        let attn = fast::scaled_dot_product_attention(&q, &k, &v, scale, mask_mode, None, None)?;
        let out = self.unproject(&attn, stream_dtype)?;
        Ok((out, k.contiguous()?, v.contiguous()?))
    }

    /// Full image-token attention against cached `[text_kv | img_kv]` with optional key-padding mask.
    #[allow(clippy::too_many_arguments)]
    fn image_attention(
        &self,
        hidden_states: &MlxArray,
        key_text: &MlxArray,
        value_text: &MlxArray,
        rope_cos: &MlxArray,
        rope_sin: &MlxArray,
        attn_mask: Option<&MlxArray>,
    ) -> Result<MlxArray, MlxError> {
        let stream_dtype = hidden_states.dtype();
        let (q, k_img, v_img) = self.project_qkv(hidden_states, rope_cos, rope_sin)?;
        let k = ops::concatenate(&[key_text, &k_img], 2)?;
        let v = ops::concatenate(&[value_text, &v_img], 2)?;
        let scale = (self.head_dim as f32).powf(-0.5);
        let attn = if let Some(mask) = attn_mask {
            let mask_c = self.compute_precision.to_compute(mask)?;
            fast::scaled_dot_product_attention(&q, &k, &v, scale, "array", Some(&mask_c), None)?
        } else {
            fast::scaled_dot_product_attention(&q, &k, &v, scale, "", None, None)?
        };
        self.unproject(&attn, stream_dtype)
    }

    /// Joint `[text | img]` attention with explicit `[B, 1, S, S]` block-causal + padding mask.
    fn joint_attention_masked(
        &self,
        hidden_states: &MlxArray,
        rope_cos: &MlxArray,
        rope_sin: &MlxArray,
        attn_mask: &MlxArray,
    ) -> Result<MlxArray, MlxError> {
        let stream_dtype = hidden_states.dtype();
        let (q, k, v) = self.project_qkv(hidden_states, rope_cos, rope_sin)?;
        let scale = (self.head_dim as f32).powf(-0.5);
        let mask_c = self.compute_precision.to_compute(attn_mask)?;
        let attn =
            fast::scaled_dot_product_attention(&q, &k, &v, scale, "array", Some(&mask_c), None)?;
        self.unproject(&attn, stream_dtype)
    }
}

/// Packed or fallback separate SwiGLU Gate+Up projection.
enum GateUpProjection {
    Packed(MaybeQuantizedLinear),
    Separate {
        gate_layer: MaybeQuantizedLinear,
        proj: MaybeQuantizedLinear,
    },
}

impl GateUpProjection {
    fn pack_or_fallback(
        gate_layer: MaybeQuantizedLinear,
        proj: MaybeQuantizedLinear,
    ) -> Result<Self, MlxError> {
        match MaybeQuantizedLinear::concat_out_features(&[&gate_layer, &proj]) {
            Ok(packed) => {
                eval_linear_weights(&packed)?;
                drop((gate_layer, proj));
                Ok(Self::Packed(packed))
            }
            Err(_) => Ok(Self::Separate { gate_layer, proj }),
        }
    }

    fn is_packed(&self) -> bool {
        matches!(self, Self::Packed(_))
    }

    fn forward(&self, x: &MlxArray) -> Result<(MlxArray, MlxArray), MlxError> {
        match self {
            Self::Packed(gate_up_proj) => {
                let gu = gate_up_proj.forward(x)?;
                let mid = gu.dim(2) / 2;
                let gate = gu.slice_axis(2, 0, mid)?;
                let up = gu.slice_axis(2, mid, mid * 2)?;
                Ok((gate, up))
            }
            Self::Separate { gate_layer, proj } => Ok((gate_layer.forward(x)?, proj.forward(x)?)),
        }
    }
}

/// SwiGLU feed-forward network (`qwen21_feed_forward.py`) with packed `gate_up_proj` GEMM
/// and custom Metal `fused_swiglu`.
struct Qwen21SwiGluMlp {
    gate_up: GateUpProjection,
    out: MaybeQuantizedLinear,
    compute_precision: ComputePrecision,
}

impl Qwen21SwiGluMlp {
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        quant: Option<QuantConfig>,
        compute_precision: ComputePrecision,
        lora: &LoraBank,
    ) -> Result<Self, MlxError> {
        let gate_layer = cast_linear_for_compute_precision(
            load_linear_with_quant(loader, &format!("{prefix}.gate_layer"), quant, lora)?,
            compute_precision,
        )?;
        let proj = cast_linear_for_compute_precision(
            load_linear_with_quant(loader, &format!("{prefix}.proj"), quant, lora)?,
            compute_precision,
        )?;
        let gate_up = GateUpProjection::pack_or_fallback(gate_layer, proj)?;
        let out = cast_linear_for_compute_precision(
            load_linear_with_quant(loader, &format!("{prefix}.out"), quant, lora)?,
            compute_precision,
        )?;
        Ok(Self {
            gate_up,
            out,
            compute_precision,
        })
    }

    fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let stream_dtype = x.dtype();
        let x_c = self.compute_precision.to_compute(x)?;
        let (gate, up) = self.gate_up.forward(&x_c)?;
        let act = fused_swiglu(&gate, &up)?;
        let out = self.out.forward(&act)?;
        self.compute_precision.to_stream(&out, stream_dtype)
    }
}

/// Borrowed pre-evaluated AdaLN modulation scalars (`1 + scale` and `tanh(gate)`).
struct PreparedBlockMod<'a> {
    one_plus_scale1: &'a MlxArray,
    tanh_gate1: &'a MlxArray,
    one_plus_scale2: &'a MlxArray,
    tanh_gate2: &'a MlxArray,
}

/// Single `QwenImage21TransformerBlock` with shared pre-evaluated AdaLN modulation.
struct Qwen21TransformerBlock {
    attn: Qwen21Attention,
    img_mlp: Qwen21SwiGluMlp,
    eps: f32,
}

impl Qwen21TransformerBlock {
    fn load(
        loader: &SafetensorsLoader,
        idx: usize,
        cfg: &TransformerConfig,
        quant: Option<QuantConfig>,
        compute_precision: ComputePrecision,
        lora: &LoraBank,
    ) -> Result<Self, MlxError> {
        let prefix = format!("transformer_blocks.{idx}");
        let attn = Qwen21Attention::load(
            loader,
            &format!("{prefix}.attn"),
            cfg.num_attention_heads,
            cfg.attention_head_dim,
            cfg.eps,
            quant,
            compute_precision,
            lora,
        )?;
        let img_mlp = Qwen21SwiGluMlp::load(
            loader,
            &format!("{prefix}.img_mlp"),
            quant,
            compute_precision,
            lora,
        )?;
        Ok(Self {
            attn,
            img_mlp,
            eps: cfg.eps,
        })
    }

    fn text_forward(
        &self,
        hidden_states: &MlxArray,
        mods: &PreparedBlockMod<'_>,
        rope_cos: &MlxArray,
        rope_sin: &MlxArray,
    ) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
        let norm1 = fast::layer_norm(hidden_states, None, None, self.eps)?;
        let attn_in = norm1.mul(mods.one_plus_scale1)?;
        let (attn_out, key_text, value_text) =
            self.attn.text_attention(&attn_in, rope_cos, rope_sin)?;
        let h = apply_pre_gated_residual(hidden_states, mods.tanh_gate1, &attn_out, true)?;

        let norm2 = fast::layer_norm(&h, None, None, self.eps)?;
        let mlp_in = norm2.mul(mods.one_plus_scale2)?;
        let mlp_out = self.img_mlp.forward(&mlp_in)?;
        let out = apply_pre_gated_residual(&h, mods.tanh_gate2, &mlp_out, true)?;
        Ok((out, key_text, value_text))
    }

    #[allow(clippy::too_many_arguments)]
    fn image_forward(
        &self,
        hidden_states: &MlxArray,
        key_text: &MlxArray,
        value_text: &MlxArray,
        mods: &PreparedBlockMod<'_>,
        rope_cos: &MlxArray,
        rope_sin: &MlxArray,
        attn_mask: Option<&MlxArray>,
        use_inner_compile: bool,
    ) -> Result<MlxArray, MlxError> {
        let norm1 = fast::layer_norm(hidden_states, None, None, self.eps)?;
        let attn_in = norm1.mul(mods.one_plus_scale1)?;
        let attn_out = self.attn.image_attention(
            &attn_in, key_text, value_text, rope_cos, rope_sin, attn_mask,
        )?;
        let h =
            apply_pre_gated_residual(hidden_states, mods.tanh_gate1, &attn_out, use_inner_compile)?;

        let norm2 = fast::layer_norm(&h, None, None, self.eps)?;
        let mlp_in = norm2.mul(mods.one_plus_scale2)?;
        let mlp_out = self.img_mlp.forward(&mlp_in)?;
        apply_pre_gated_residual(&h, mods.tanh_gate2, &mlp_out, use_inner_compile)
    }

    fn joint_forward_masked(
        &self,
        hidden_states: &MlxArray,
        mods: &PreparedBlockMod<'_>,
        rope_cos: &MlxArray,
        rope_sin: &MlxArray,
        attn_mask: &MlxArray,
    ) -> Result<MlxArray, MlxError> {
        let norm1 = fast::layer_norm(hidden_states, None, None, self.eps)?;
        let attn_in = norm1.mul(mods.one_plus_scale1)?;
        let attn_out = self
            .attn
            .joint_attention_masked(&attn_in, rope_cos, rope_sin, attn_mask)?;
        let h = apply_pre_gated_residual(hidden_states, mods.tanh_gate1, &attn_out, true)?;

        let norm2 = fast::layer_norm(&h, None, None, self.eps)?;
        let mlp_in = norm2.mul(mods.one_plus_scale2)?;
        let mlp_out = self.img_mlp.forward(&mlp_in)?;
        apply_pre_gated_residual(&h, mods.tanh_gate2, &mlp_out, true)
    }
}

/// Independent `(text_len, latent_height, latent_width)` RoPE geometry cache entry.
#[derive(Clone)]
struct CachedRopeGeometry {
    rope_cos_txt: MlxArray,
    rope_sin_txt: MlxArray,
    rope_cos_img: MlxArray,
    rope_sin_img: MlxArray,
}

/// Cached per-block post-RoPE text K/V prefix (step-independent thanks to `causal_condition = true`).
struct CachedTextPrefix {
    prompt_gen_id: u64,
    geometry: (usize, usize, usize),
    rope_cos_img: MlxArray,
    rope_sin_img: MlxArray,
    text_kvs: Vec<(MlxArray, MlxArray)>,
}

/// Pre-stacked `batch=2` CFG text-prefix K/V + batched 3D image RoPE + optional key-padding mask.
///
/// Built once before the denoising loop so every CFG step reads all 32 DiT block weights
/// ONCE instead of twice (`batch=2` merged forward).
pub struct PreparedCfgBatch {
    pub text_len_max: usize,
    pub latent_height: usize,
    pub latent_width: usize,
    pub rope_cos_img_b2: MlxArray,
    pub rope_sin_img_b2: MlxArray,
    pub attn_mask_b2: Option<MlxArray>,
    pub text_kvs_b2: Vec<(MlxArray, MlxArray)>,
}

/// Immutable DiT weight core shared safely with `CompiledFn` step closures.
struct TransformerCore {
    eps: f32,
    img_in: MaybeQuantizedLinear,
    blocks: Vec<Qwen21TransformerBlock>,
    proj_out: MaybeQuantizedLinear,
}

impl TransformerCore {
    #[allow(clippy::too_many_arguments)]
    fn run_image_forward_slice(
        &self,
        hidden_states: &MlxArray,
        mods: &PreparedStepModulation,
        rope_cos_img: &MlxArray,
        rope_sin_img: &MlxArray,
        attn_mask: Option<&MlxArray>,
        text_kvs: &[(MlxArray, MlxArray)],
        start_block: usize,
        apply_img_in: bool,
        use_inner_compile: bool,
    ) -> Result<MlxArray, MlxError> {
        let mut h = if apply_img_in {
            self.img_in.forward(hidden_states)?
        } else {
            hidden_states.clone()
        };
        let block_mods = PreparedBlockMod {
            one_plus_scale1: &mods.one_plus_scale1,
            tanh_gate1: &mods.tanh_gate1,
            one_plus_scale2: &mods.one_plus_scale2,
            tanh_gate2: &mods.tanh_gate2,
        };
        for (block, (k_text, v_text)) in self.blocks[start_block..]
            .iter()
            .zip(text_kvs[start_block..].iter())
        {
            h = block.image_forward(
                &h,
                k_text,
                v_text,
                &block_mods,
                rope_cos_img,
                rope_sin_img,
                attn_mask,
                use_inner_compile,
            )?;
        }
        self.apply_output_head(&h, &mods.one_plus_norm_scale)
    }

    fn apply_output_head(
        &self,
        h: &MlxArray,
        one_plus_norm_scale: &MlxArray,
    ) -> Result<MlxArray, MlxError> {
        let h_normed = fast::layer_norm(h, None, None, self.eps)?.mul(one_plus_norm_scale)?;
        self.proj_out.forward(&h_normed)
    }
}

/// Cache key isolating compiled DiT step graphs across resolution, text length, batch size, and mask presence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CompiledStepKey {
    batch: i32,
    img_tokens: i32,
    text_len: i32,
    has_mask: bool,
    start_block: usize,
    apply_img_in: bool,
}

/// Native 32-layer `QwenImage21Transformer2DModel` (`causal_condition = true`, 3-axis RoPE `[16, 56, 56]`).
///
/// Key optimizations:
/// - Packed single-GEMM QKV & Gate-Up projections (dense & Q4/Q6/Q8) + `fused_swiglu`
/// - Custom Metal `fused_qk_norm_rope` attention prologue
/// - `CompiledFn` graph compilation keyed safely by `(batch, img_tokens, text_len, has_mask)`
/// - Full-schedule hoisted AdaLN precomputation (`1+scale`, `tanh(gate)`, single-row `[sigma]`)
/// - Precomputed GPU RoPE LUT + independent `(text_len, lh, lw)` geometry cache
/// - Padding mask (`encoder_hidden_states_mask`) & `batch=2` merged CFG forward
/// - Optional `ComputePrecision` (`BF16`/`FP16`/`F32`), FBCache `FirstBlockStepCache`, and offline LoRA baking
pub struct QwenImage21Transformer {
    pub config: TransformerConfig,
    pub quantize: QuantizeOption,
    pub compute_precision: ComputePrecision,
    pub compile_graphs: bool,
    pos_embed: Qwen21Rope,
    time_text_embed: Qwen21TimeTextEmbed,
    txt_in: Qwen21TextProjection,
    modulation: MaybeQuantizedLinear,
    norm_out_linear: MaybeQuantizedLinear,
    core: Arc<Mutex<TransformerCore>>,
    /// Independent RoPE geometry cache keyed by `(text_len, latent_height, latent_width)`.
    geometry_cache: LruCache<(usize, usize, usize), CachedRopeGeometry>,
    /// Bounded 2-entry cache for positive & optional negative CFG prompt text K/V prefixes.
    text_kv_cache: VecDeque<CachedTextPrefix>,
    /// Shape-keyed compiled DiT step graph cache (auto-erased via `Drop`).
    compiled_steps: LruCache<CompiledStepKey, CompiledFn>,
}

impl QwenImage21Transformer {
    /// Lazily loads and quantizes `transformer/` shard-by-shard from `model_dir/transformer`
    /// using default `BF16` compute precision, graph compilation enabled, and no LoRA.
    pub fn load(
        model_dir: impl AsRef<Path>,
        config: TransformerConfig,
        quantize: QuantizeOption,
    ) -> Result<Self, ImageError> {
        Self::load_with_options(
            model_dir,
            config,
            quantize,
            ComputePrecision::Bf16,
            &LoraBank::empty(),
            true,
        )
    }

    /// Loads `transformer/` with explicit compute precision, optional offline LoRA baking,
    /// and graph compilation toggle.
    pub fn load_with_options(
        model_dir: impl AsRef<Path>,
        config: TransformerConfig,
        quantize: QuantizeOption,
        compute_precision: ComputePrecision,
        lora: &LoraBank,
        compile_graphs: bool,
    ) -> Result<Self, ImageError> {
        let transformer_dir = model_dir.as_ref().join("transformer");
        let loader = SafetensorsLoader::open(&transformer_dir)?;
        Self::load_from_loader(
            &loader,
            config,
            quantize,
            compute_precision,
            lora,
            compile_graphs,
        )
    }

    /// Builds `QwenImage21Transformer` directly from an open [`SafetensorsLoader`]
    /// (supports both full production checkpoints and synthetic unit-test checkpoints).
    pub fn load_from_loader(
        loader: &SafetensorsLoader,
        config: TransformerConfig,
        quantize: QuantizeOption,
        compute_precision: ComputePrecision,
        lora: &LoraBank,
        compile_graphs: bool,
    ) -> Result<Self, ImageError> {
        let qcfg = quantize.quant_config();

        info!(
            num_layers = config.num_layers,
            quantize = ?quantize,
            compute_precision = compute_precision.as_str(),
            lora_adapters = lora.len(),
            compile_graphs,
            shards = loader.shard_files().len(),
            "loading QwenImage21Transformer2DModel with packed QKV/SwiGLU & lazy in-place quantization"
        );

        let pos_embed = Qwen21Rope::new(10_000.0, config.axes_dims_rope);
        let time_text_embed = Qwen21TimeTextEmbed::load(loader, lora)?;
        let txt_in = Qwen21TextProjection::load(loader, config.eps, qcfg, lora)?;

        // Keep input/output & shared modulation projections unquantized (~192 MiB BF16).
        let img_in = load_linear_with_quant(loader, "img_in", None, lora)?;
        let mod_prefix = if loader.contains("modulation.1.weight") {
            "modulation.1"
        } else {
            "modulation.layers.1"
        };
        let modulation = load_linear_with_quant(loader, mod_prefix, None, lora)?;

        let mut blocks = Vec::with_capacity(config.num_layers);
        for idx in 0..config.num_layers {
            let block = Qwen21TransformerBlock::load(
                loader,
                idx,
                &config,
                qcfg,
                compute_precision,
                lora,
            )?;
            blocks.push(block);
            // Release temporary BF16 quantization buffers every 4 blocks so peak stays flat.
            if (idx + 1) % 4 == 0 {
                let _ = safe_clear_cache();
            }
        }

        let norm_out_linear = load_linear_with_quant(loader, "norm_out.linear", None, lora)?;
        let proj_out = load_linear_with_quant(loader, "proj_out", None, lora)?;
        loader.advise_dontneed();
        let _ = safe_clear_cache();

        let core = Arc::new(Mutex::new(TransformerCore {
            eps: config.eps,
            img_in,
            blocks,
            proj_out,
        }));

        info!(
            num_layers = config.num_layers,
            quantize = ?quantize,
            compute_precision = compute_precision.as_str(),
            "QwenImage21Transformer2DModel loaded"
        );

        Ok(Self {
            config,
            quantize,
            compute_precision,
            compile_graphs,
            pos_embed,
            time_text_embed,
            txt_in,
            modulation,
            norm_out_linear,
            core,
            geometry_cache: LruCache::new(NonZeroUsize::new(16).expect("non-zero")),
            text_kv_cache: VecDeque::with_capacity(2),
            compiled_steps: LruCache::new(NonZeroUsize::new(4).expect("non-zero")),
        })
    }

    /// Returns whether all DiT blocks packed QKV and Gate-Up projections into single GEMMs.
    pub fn has_packed_projections(&self) -> bool {
        let core = self.core.lock();
        !core.blocks.is_empty()
            && core
                .blocks
                .iter()
                .all(|b| b.attn.qkv.is_packed() && b.img_mlp.gate_up.is_packed())
    }

    pub fn text_cache_len(&self) -> usize {
        self.text_kv_cache.len()
    }

    pub fn geometry_cache_len(&self) -> usize {
        self.geometry_cache.len()
    }

    pub fn compiled_graph_count(&self) -> usize {
        self.compiled_steps.len()
    }

    pub fn clear_text_cache(&mut self) {
        self.text_kv_cache.clear();
    }

    pub fn clear_compiled_graphs(&mut self) {
        self.compiled_steps.clear();
    }

    /// Precomputes timestep embeddings and hoisted per-step AdaLN modulations (`1+scale`,
    /// `tanh(gate)`, `1+norm_scale`) for ALL active sigmas in a single batched pass.
    ///
    /// Eliminates the wasted 2nd row `[sigma, 0.0]`, duplicate `ops::silu(&temb)`, and
    /// 32x per-block `1+scale` / `tanh(gate)` recomputation. Returns `(temb_all, per_step_mods)`
    /// where `temb_all: [S, inner_dim]` can also drive [`crate::step_cache::TeaStepCache`].
    pub fn precompute_step_modulations(
        &self,
        sigmas: &[f32],
    ) -> Result<(MlxArray, Vec<PreparedStepModulation>), MlxError> {
        if sigmas.is_empty() {
            return Ok((
                MlxArray::zeros(&[0, self.config.inner_dim() as i32], Dtype::BFloat16)?,
                Vec::new(),
            ));
        }

        let s = sigmas.len() as i32;
        let t_arr = MlxArray::from_slice_f32(sigmas, &[s])?;
        let temb = self.time_text_embed.forward(&t_arr)?;
        let silu_temb = ops::silu(&temb)?;
        let mod_all = self.modulation.forward(&silu_temb)?;
        let norm_scale_all = self.norm_out_linear.forward(&silu_temb)?;

        let mod_chunks = ops::split(&mod_all, 4, -1)?;
        let one = MlxArray::from_f32(1.0).astype(mod_all.dtype())?;
        let one_plus_s1_all = one.add(&mod_chunks[0])?;
        let tanh_g1_all = ops::tanh(&mod_chunks[1])?;
        let one_plus_s2_all = one.add(&mod_chunks[2])?;
        let tanh_g2_all = ops::tanh(&mod_chunks[3])?;
        let one_plus_ns_all = one.add(&norm_scale_all)?;

        eval(&[
            &temb,
            &one_plus_s1_all,
            &tanh_g1_all,
            &one_plus_s2_all,
            &tanh_g2_all,
            &one_plus_ns_all,
        ])?;

        let mut per_step = Vec::with_capacity(sigmas.len());
        for i in 0..s {
            per_step.push(PreparedStepModulation {
                one_plus_scale1: one_plus_s1_all.slice_axis(0, i, i + 1)?.expand_dims(1)?,
                tanh_gate1: tanh_g1_all.slice_axis(0, i, i + 1)?.expand_dims(1)?,
                one_plus_scale2: one_plus_s2_all.slice_axis(0, i, i + 1)?.expand_dims(1)?,
                tanh_gate2: tanh_g2_all.slice_axis(0, i, i + 1)?.expand_dims(1)?,
                one_plus_norm_scale: one_plus_ns_all.slice_axis(0, i, i + 1)?.expand_dims(1)?,
            });
        }
        Ok((temb, per_step))
    }

    /// Prepares a single-step modulation (convenience wrapper around `precompute_step_modulations`).
    pub fn prepare_single_step_modulation(
        &self,
        sigma: f32,
    ) -> Result<PreparedStepModulation, MlxError> {
        let (_, mut list) = self.precompute_step_modulations(&[sigma])?;
        Ok(list.pop().expect("1 modulation"))
    }

    /// Executes one single-branch denoising step at `sigma` (backwards-compatible entry point).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step(
        &mut self,
        hidden_states: &MlxArray,
        encoder_hidden_states: &MlxArray,
        prompt_gen_id: u64,
        sigma: f32,
        latent_height: usize,
        latent_width: usize,
        trace: Option<&TraceRegistry>,
    ) -> Result<MlxArray, MlxError> {
        let mods = self.prepare_single_step_modulation(sigma)?;
        self.forward_step_prepared(
            hidden_states,
            encoder_hidden_states,
            prompt_gen_id,
            &mods,
            latent_height,
            latent_width,
            trace,
            None,
        )
    }

    /// Executes one single-branch denoising step using precomputed [`PreparedStepModulation`],
    /// compiled DiT subgraph (`CompiledFn`), and optional FBCache [`FirstBlockStepCache`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_prepared(
        &mut self,
        hidden_states: &MlxArray,
        encoder_hidden_states: &MlxArray,
        prompt_gen_id: u64,
        mods: &PreparedStepModulation,
        latent_height: usize,
        latent_width: usize,
        trace: Option<&TraceRegistry>,
        step_cache: Option<&mut FirstBlockStepCache>,
    ) -> Result<MlxArray, MlxError> {
        let text_len = encoder_hidden_states.dim(1) as usize;
        let entry_idx = self.ensure_text_prefix_cached(
            encoder_hidden_states,
            prompt_gen_id,
            text_len,
            latent_height,
            latent_width,
        )?;
        let rope_cos_img = self.text_kv_cache[entry_idx].rope_cos_img.clone();
        let rope_sin_img = self.text_kv_cache[entry_idx].rope_sin_img.clone();
        let text_kvs = self.text_kv_cache[entry_idx].text_kvs.clone();

        self.run_image_step_with_kvs(
            hidden_states,
            mods,
            &rope_cos_img,
            &rope_sin_img,
            None,
            &text_kvs,
            trace,
            step_cache,
        )
    }

    /// Builds a [`PreparedCfgBatch`] packing positive & negative cached text-prefix K/V
    /// (`[2, H, T_max, D]`), per-branch 3D image RoPE (`[2, N_img, 64]` so `frame = T_pos`
    /// and `frame = T_neg` remain exact!), and an additive `[2, 1, 1, T_max + N_img]`
    /// key-padding mask once before the denoising loop.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_cfg_batch(
        &mut self,
        pos_embeds: &MlxArray,
        pos_gen_id: u64,
        neg_embeds: &MlxArray,
        neg_gen_id: u64,
        latent_height: usize,
        latent_width: usize,
    ) -> Result<PreparedCfgBatch, MlxError> {
        let t_pos = pos_embeds.dim(1) as usize;
        let t_neg = neg_embeds.dim(1) as usize;
        let pos_idx =
            self.ensure_text_prefix_cached(pos_embeds, pos_gen_id, t_pos, latent_height, latent_width)?;
        let pos_cos = self.text_kv_cache[pos_idx].rope_cos_img.clone();
        let pos_sin = self.text_kv_cache[pos_idx].rope_sin_img.clone();
        let pos_kvs = self.text_kv_cache[pos_idx].text_kvs.clone();

        let neg_idx =
            self.ensure_text_prefix_cached(neg_embeds, neg_gen_id, t_neg, latent_height, latent_width)?;
        let neg_cos = self.text_kv_cache[neg_idx].rope_cos_img.clone();
        let neg_sin = self.text_kv_cache[neg_idx].rope_sin_img.clone();
        let neg_kvs = self.text_kv_cache[neg_idx].text_kvs.clone();

        let t_max = t_pos.max(t_neg);
        let n_img = latent_height * latent_width;

        // Per-branch 3D RoPE [2, N_img, half_dim] preserves exact frame=t_pos vs frame=t_neg!
        let rope_cos_img_b2 = ops::stack(&[&pos_cos, &neg_cos], 0)?;
        let rope_sin_img_b2 = ops::stack(&[&pos_sin, &neg_sin], 0)?;

        let mut text_kvs_b2 = Vec::with_capacity(pos_kvs.len());
        let mut to_eval: Vec<MlxArray> = Vec::with_capacity(pos_kvs.len() * 2 + 3);
        to_eval.push(rope_cos_img_b2.clone());
        to_eval.push(rope_sin_img_b2.clone());

        for ((kp, vp), (kn, vn)) in pos_kvs.iter().zip(neg_kvs.iter()) {
            let kp_pad = pad_kv_seq(kp, t_max)?;
            let vp_pad = pad_kv_seq(vp, t_max)?;
            let kn_pad = pad_kv_seq(kn, t_max)?;
            let vn_pad = pad_kv_seq(vn, t_max)?;
            let k_b2 = ops::concatenate(&[&kp_pad, &kn_pad], 0)?.contiguous()?;
            let v_b2 = ops::concatenate(&[&vp_pad, &vn_pad], 0)?.contiguous()?;
            to_eval.push(k_b2.clone());
            to_eval.push(v_b2.clone());
            text_kvs_b2.push((k_b2, v_b2));
        }

        let attn_mask_b2 = if t_pos != t_neg {
            let mask = build_cfg_kv_padding_mask(
                &[t_pos, t_neg],
                t_max,
                n_img,
                self.compute_precision.dtype(),
            )?;
            to_eval.push(mask.clone());
            Some(mask)
        } else {
            None
        };

        let refs: Vec<&MlxArray> = to_eval.iter().collect();
        eval(&refs)?;

        Ok(PreparedCfgBatch {
            text_len_max: t_max,
            latent_height,
            latent_width,
            rope_cos_img_b2,
            rope_sin_img_b2,
            attn_mask_b2,
            text_kvs_b2,
        })
    }

    /// Executes True CFG (`pos` + `neg`) in a SINGLE `batch=2` DiT pass (halving weight reads!),
    /// returning `(noise_pred_pos, noise_pred_neg)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_cfg_batched(
        &mut self,
        latents: &MlxArray,
        cfg_batch: &PreparedCfgBatch,
        mods: &PreparedStepModulation,
        trace: Option<&TraceRegistry>,
        step_cache: Option<&mut FirstBlockStepCache>,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let latents_b2 = ops::concatenate(&[latents, latents], 0)?;
        let pred_b2 = self.run_image_step_with_kvs(
            &latents_b2,
            mods,
            &cfg_batch.rope_cos_img_b2,
            &cfg_batch.rope_sin_img_b2,
            cfg_batch.attn_mask_b2.as_ref(),
            &cfg_batch.text_kvs_b2,
            trace,
            step_cache,
        )?;
        let pred_pos = pred_b2.slice_axis(0, 0, 1)?;
        let pred_neg = pred_b2.slice_axis(0, 1, 2)?;
        Ok((pred_pos, pred_neg))
    }

    /// Joint `[text | image]` forward path supporting arbitrary `encoder_hidden_states_mask`
    /// (`[B, T]` padding mask: `1`/true = valid token, `0`/false = pad token), matching
    /// `3rd/mflux/src/mflux/models/qwen21/model/qwen21_transformer/qwen21_transformer.py:94-101,379-399`.
    ///
    /// Automatically dispatches to the fast text-K/V cached path when `B == 1` and there are no
    /// masked padding tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_with_mask(
        &mut self,
        hidden_states: &MlxArray,
        encoder_hidden_states: &MlxArray,
        encoder_hidden_states_mask: Option<&MlxArray>,
        prompt_gen_id: u64,
        sigma: f32,
        latent_height: usize,
        latent_width: usize,
        trace: Option<&TraceRegistry>,
    ) -> Result<MlxArray, MlxError> {
        let bsz = hidden_states.dim(0) as usize;
        let text_len = encoder_hidden_states.dim(1) as usize;
        let num_img = latent_height * latent_width;

        let has_padding = if let Some(mask) = encoder_hidden_states_mask {
            let valid_sum = ops::sum(&mask.astype(Dtype::Int32)?, false)?.item_i32()? as usize;
            valid_sum < bsz * text_len
        } else {
            false
        };

        if bsz == 1 && !has_padding {
            return self.forward_step(
                hidden_states,
                encoder_hidden_states,
                prompt_gen_id,
                sigma,
                latent_height,
                latent_width,
                trace,
            );
        }

        // Compute joint [sampled-t, t=0] modulations for image and text segments.
        let (_, mods_list) = self.precompute_step_modulations(&[sigma, 0.0])?;
        let img_mod = &mods_list[0];
        let txt_mod = &mods_list[1];

        let broadcast_pair = |txt_row: &MlxArray, img_row: &MlxArray| -> Result<MlxArray, MlxError> {
            let dim = txt_row.dim(2);
            let t_b = ops::broadcast_to(txt_row, &[bsz as i32, text_len as i32, dim])?;
            let i_b = ops::broadcast_to(img_row, &[bsz as i32, num_img as i32, dim])?;
            ops::concatenate(&[&t_b, &i_b], 1)
        };

        let one_plus_scale1 = broadcast_pair(&txt_mod.one_plus_scale1, &img_mod.one_plus_scale1)?;
        let tanh_gate1 = broadcast_pair(&txt_mod.tanh_gate1, &img_mod.tanh_gate1)?;
        let one_plus_scale2 = broadcast_pair(&txt_mod.one_plus_scale2, &img_mod.one_plus_scale2)?;
        let tanh_gate2 = broadcast_pair(&txt_mod.tanh_gate2, &img_mod.tanh_gate2)?;

        let joint_mods = PreparedBlockMod {
            one_plus_scale1: &one_plus_scale1,
            tanh_gate1: &tanh_gate1,
            one_plus_scale2: &one_plus_scale2,
            tanh_gate2: &tanh_gate2,
        };

        // Build per-batch RoPE: if a batch item has shorter valid text length, keep exact frame = valid_len
        // when padding exists, or shared [seq_len, half_dim] when all lengths equal text_len.
        let (rope_cos, rope_sin, attn_mask) = {
            let valid_mask_vals: Vec<bool> = if let Some(m) = encoder_hidden_states_mask {
                m.astype(Dtype::Int32)?
                    .to_vec_i32()?
                    .into_iter()
                    .map(|v| v != 0)
                    .collect()
            } else {
                vec![true; bsz * text_len]
            };

            let geom = self.get_or_build_geometry(text_len, latent_height, latent_width)?;
            let cos_full = ops::concatenate(&[&geom.rope_cos_txt, &geom.rope_cos_img], 0)?;
            let sin_full = ops::concatenate(&[&geom.rope_sin_txt, &geom.rope_sin_img], 0)?;
            let mask = build_joint_block_causal_padding_mask(
                &valid_mask_vals,
                bsz,
                text_len,
                num_img,
                self.compute_precision.dtype(),
            )?;
            (cos_full, sin_full, mask)
        };

        let txt_h = self.txt_in.forward(encoder_hidden_states)?;
        let core = self.core.lock();
        let img_h = core.img_in.forward(hidden_states)?;
        let mut h = ops::concatenate(&[&txt_h, &img_h], 1)?;

        for (idx, block) in core.blocks.iter().enumerate() {
            if let Some(tr) = trace {
                tr.inc_node(GRAPH_NODE_TRANSFORMER_FIRST + idx);
            }
            h = block.joint_forward_masked(&h, &joint_mods, &rope_cos, &rope_sin, &attn_mask)?;
        }

        let img_tail = h.slice_axis(1, text_len as i32, (text_len + num_img) as i32)?;
        core.apply_output_head(&img_tail, &img_mod.one_plus_norm_scale)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_image_step_with_kvs(
        &mut self,
        hidden_states: &MlxArray,
        mods: &PreparedStepModulation,
        rope_cos_img: &MlxArray,
        rope_sin_img: &MlxArray,
        attn_mask: Option<&MlxArray>,
        text_kvs: &[(MlxArray, MlxArray)],
        trace: Option<&TraceRegistry>,
        step_cache: Option<&mut FirstBlockStepCache>,
    ) -> Result<MlxArray, MlxError> {
        let num_layers = self.config.num_layers;
        let batch = hidden_states.dim(0);
        let img_tokens = hidden_states.dim(1);
        let text_len = text_kvs.first().map(|(k, _)| k.dim(2)).unwrap_or(0);

        // Optional FBCache path: execute block 0 first, check residual change rate,
        // and either extrapolate blocks 1..L or execute the remaining blocks (compiled!).
        if let Some(cache) = step_cache
            && num_layers >= 2
        {
            let h0 = {
                let core = self.core.lock();
                if let Some(tr) = trace {
                    tr.inc_node(GRAPH_NODE_TRANSFORMER_FIRST);
                }
                let h_in = core.img_in.forward(hidden_states)?;
                let block_mods = PreparedBlockMod {
                    one_plus_scale1: &mods.one_plus_scale1,
                    tanh_gate1: &mods.tanh_gate1,
                    one_plus_scale2: &mods.one_plus_scale2,
                    tanh_gate2: &mods.tanh_gate2,
                };
                core.blocks[0].image_forward(
                    &h_in,
                    &text_kvs[0].0,
                    &text_kvs[0].1,
                    &block_mods,
                    rope_cos_img,
                    rope_sin_img,
                    attn_mask,
                    true,
                )?
            };

            if let Some(extrapolated) = cache.try_skip(&h0)? {
                let core = self.core.lock();
                return core.apply_output_head(&extrapolated, &mods.one_plus_norm_scale);
            }

            if let Some(tr) = trace {
                for idx in 1..num_layers {
                    tr.inc_node(GRAPH_NODE_TRANSFORMER_FIRST + idx);
                }
            }

            // Full pass of blocks 1..L (we need post-last-block hidden to store residual in FBCache).
            let h_final = {
                let core = self.core.lock();
                let mut h = h0.clone();
                let block_mods = PreparedBlockMod {
                    one_plus_scale1: &mods.one_plus_scale1,
                    tanh_gate1: &mods.tanh_gate1,
                    one_plus_scale2: &mods.one_plus_scale2,
                    tanh_gate2: &mods.tanh_gate2,
                };
                for (block, (k_text, v_text)) in core.blocks[1..].iter().zip(text_kvs[1..].iter()) {
                    h = block.image_forward(
                        &h,
                        k_text,
                        v_text,
                        &block_mods,
                        rope_cos_img,
                        rope_sin_img,
                        attn_mask,
                        true,
                    )?;
                }
                h
            };
            cache.store(&h_final, &h0)?;
            let core = self.core.lock();
            return core.apply_output_head(&h_final, &mods.one_plus_norm_scale);
        }

        // Standard full-step path (with trace update + CompiledFn graph compilation).
        if let Some(tr) = trace {
            for idx in 0..num_layers {
                tr.inc_node(GRAPH_NODE_TRANSFORMER_FIRST + idx);
            }
        }

        if self.compile_graphs {
            let key = CompiledStepKey {
                batch,
                img_tokens,
                text_len,
                has_mask: attn_mask.is_some(),
                start_block: 0,
                apply_img_in: true,
            };
            let compiled = self.get_or_compile_image_step(key, num_layers)?;
            let mut inputs: Vec<&MlxArray> =
                Vec::with_capacity(8 + usize::from(attn_mask.is_some()) + num_layers * 2);
            inputs.push(hidden_states);
            inputs.push(&mods.one_plus_scale1);
            inputs.push(&mods.tanh_gate1);
            inputs.push(&mods.one_plus_scale2);
            inputs.push(&mods.tanh_gate2);
            inputs.push(&mods.one_plus_norm_scale);
            inputs.push(rope_cos_img);
            inputs.push(rope_sin_img);
            if let Some(mask) = attn_mask {
                inputs.push(mask);
            }
            for (k, v) in text_kvs {
                inputs.push(k);
                inputs.push(v);
            }
            return compiled.call_one(&inputs);
        }

        let core = self.core.lock();
        core.run_image_forward_slice(
            hidden_states,
            mods,
            rope_cos_img,
            rope_sin_img,
            attn_mask,
            text_kvs,
            0,
            true,
            true,
        )
    }

    fn get_or_compile_image_step(
        &mut self,
        key: CompiledStepKey,
        num_layers: usize,
    ) -> Result<&CompiledFn, MlxError> {
        if !self.compiled_steps.contains(&key) {
            let core_arc = Arc::clone(&self.core);
            let has_mask = key.has_mask;
            let start_block = key.start_block;
            let apply_img_in = key.apply_img_in;
            let compiled = CompiledFn::compile(move |inputs: &[MlxArray]| {
                let hidden_states = &inputs[0];
                let mods = PreparedStepModulation {
                    one_plus_scale1: inputs[1].clone(),
                    tanh_gate1: inputs[2].clone(),
                    one_plus_scale2: inputs[3].clone(),
                    tanh_gate2: inputs[4].clone(),
                    one_plus_norm_scale: inputs[5].clone(),
                };
                let rope_cos_img = &inputs[6];
                let rope_sin_img = &inputs[7];
                let (attn_mask, kv_offset) = if has_mask {
                    (Some(&inputs[8]), 9usize)
                } else {
                    (None, 8usize)
                };
                let mut text_kvs = Vec::with_capacity(num_layers);
                for i in 0..num_layers {
                    let base = kv_offset + i * 2;
                    text_kvs.push((inputs[base].clone(), inputs[base + 1].clone()));
                }
                let core = core_arc.lock();
                // Disable nested inner CompiledFn while tracing the outer compiled graph.
                let out = core.run_image_forward_slice(
                    hidden_states,
                    &mods,
                    rope_cos_img,
                    rope_sin_img,
                    attn_mask,
                    &text_kvs,
                    start_block,
                    apply_img_in,
                    false,
                )?;
                Ok(vec![out])
            })?;
            self.compiled_steps.put(key, compiled);
        }
        Ok(self
            .compiled_steps
            .get(&key)
            .expect("compiled step just inserted"))
    }

    fn get_or_build_geometry(
        &mut self,
        text_len: usize,
        latent_height: usize,
        latent_width: usize,
    ) -> Result<CachedRopeGeometry, MlxError> {
        let key = (text_len, latent_height, latent_width);
        if let Some(geom) = self.geometry_cache.get(&key) {
            return Ok(geom.clone());
        }
        let (rope_cos, rope_sin) =
            self.pos_embed
                .compute_cos_sin(text_len, latent_height, latent_width)?;
        let total_len = (text_len + latent_height * latent_width) as i32;
        let rope_cos_txt = rope_cos.slice_axis(0, 0, text_len as i32)?.contiguous()?;
        let rope_sin_txt = rope_sin.slice_axis(0, 0, text_len as i32)?.contiguous()?;
        let rope_cos_img = rope_cos
            .slice_axis(0, text_len as i32, total_len)?
            .contiguous()?;
        let rope_sin_img = rope_sin
            .slice_axis(0, text_len as i32, total_len)?
            .contiguous()?;
        eval(&[&rope_cos_txt, &rope_sin_txt, &rope_cos_img, &rope_sin_img])?;
        let geom = CachedRopeGeometry {
            rope_cos_txt,
            rope_sin_txt,
            rope_cos_img,
            rope_sin_img,
        };
        self.geometry_cache.put(key, geom.clone());
        Ok(geom)
    }

    fn ensure_text_prefix_cached(
        &mut self,
        encoder_hidden_states: &MlxArray,
        prompt_gen_id: u64,
        text_len: usize,
        latent_height: usize,
        latent_width: usize,
    ) -> Result<usize, MlxError> {
        let geometry = (text_len, latent_height, latent_width);
        if let Some(idx) = self
            .text_kv_cache
            .iter()
            .position(|c| c.prompt_gen_id == prompt_gen_id && c.geometry == geometry)
        {
            return Ok(idx);
        }

        let built = self.build_text_prefix_cache(
            encoder_hidden_states,
            prompt_gen_id,
            text_len,
            latent_height,
            latent_width,
        )?;
        if self.text_kv_cache.len() >= 2 {
            self.text_kv_cache.pop_front();
        }
        self.text_kv_cache.push_back(built);
        Ok(self.text_kv_cache.len() - 1)
    }

    /// Computes step-independent text hidden stream (`t = 0.0` single-row) and per-block post-RoPE K/V once.
    fn build_text_prefix_cache(
        &mut self,
        encoder_hidden_states: &MlxArray,
        prompt_gen_id: u64,
        text_len: usize,
        latent_height: usize,
        latent_width: usize,
    ) -> Result<CachedTextPrefix, MlxError> {
        debug!(
            text_len,
            latent_height,
            latent_width,
            "building cached text-prefix K/V for causal_condition DiT"
        );
        let geom = self.get_or_build_geometry(text_len, latent_height, latent_width)?;

        // Text tokens always read single-row t = 0.0 modulation (eliminates wasted 2nd row).
        let t0_mods = self.prepare_single_step_modulation(0.0)?;
        let block_mods = PreparedBlockMod {
            one_plus_scale1: &t0_mods.one_plus_scale1,
            tanh_gate1: &t0_mods.tanh_gate1,
            one_plus_scale2: &t0_mods.one_plus_scale2,
            tanh_gate2: &t0_mods.tanh_gate2,
        };

        let mut h = self.txt_in.forward(encoder_hidden_states)?;
        let text_kvs = {
            let core = self.core.lock();
            let mut kvs = Vec::with_capacity(core.blocks.len());
            for block in &core.blocks {
                let (next_h, k_text, v_text) = block.text_forward(
                    &h,
                    &block_mods,
                    &geom.rope_cos_txt,
                    &geom.rope_sin_txt,
                )?;
                h = next_h;
                kvs.push((k_text, v_text));
            }
            kvs
        };

        let mut to_eval: Vec<&MlxArray> = Vec::with_capacity(text_kvs.len() * 2);
        for (k, v) in &text_kvs {
            to_eval.push(k);
            to_eval.push(v);
        }
        eval(&to_eval)?;

        Ok(CachedTextPrefix {
            prompt_gen_id,
            geometry: (text_len, latent_height, latent_width),
            rope_cos_img: geom.rope_cos_img,
            rope_sin_img: geom.rope_sin_img,
            text_kvs,
        })
    }
}

fn pad_kv_seq(kv: &MlxArray, target_len: usize) -> Result<MlxArray, MlxError> {
    let shape = kv.shape();
    let cur_len = shape[2] as usize;
    if cur_len == target_len {
        return Ok(kv.clone());
    }
    let pad_len = (target_len - cur_len) as i32;
    let zeros = MlxArray::zeros(&[shape[0], shape[1], pad_len, shape[3]], kv.dtype())?;
    ops::concatenate(&[kv, &zeros], 2)
}

/// Builds an additive `[B, 1, 1, T_max + N_img]` key-padding mask for batched CFG image attention.
fn build_cfg_kv_padding_mask(
    valid_text_lens: &[usize],
    t_max: usize,
    n_img: usize,
    dtype: Dtype,
) -> Result<MlxArray, MlxError> {
    let b = valid_text_lens.len();
    let total_k = t_max + n_img;
    let mut vals = vec![0.0f32; b * total_k];
    for (bi, &valid_t) in valid_text_lens.iter().enumerate() {
        let base = bi * total_k;
        for k in valid_t..t_max {
            vals[base + k] = -1e9;
        }
    }
    let arr = MlxArray::from_slice_f32(&vals, &[b as i32, 1, 1, total_k as i32])?;
    if dtype == Dtype::Float32 {
        Ok(arr)
    } else {
        arr.astype(dtype)
    }
}

/// Builds an additive `[B, 1, S, S]` block-causal + valid-key mask for joint `[text | image]`
/// attention (`qwen21_transformer.py:386-399`).
fn build_joint_block_causal_padding_mask(
    text_valid: &[bool],
    bsz: usize,
    text_len: usize,
    num_img: usize,
    dtype: Dtype,
) -> Result<MlxArray, MlxError> {
    let seq_len = text_len + num_img;
    let mut vals = vec![-1e9f32; bsz * seq_len * seq_len];

    for b in 0..bsz {
        let b_mask = &text_valid[b * text_len..(b + 1) * text_len];
        let b_base = b * seq_len * seq_len;
        for q in 0..seq_len {
            let row = b_base + q * seq_len;
            let mut any_valid = false;
            for k in 0..seq_len {
                let causal_ok = (k <= q) || (q >= text_len);
                let key_ok = if k < text_len { b_mask[k] } else { true };
                if causal_ok && key_ok {
                    vals[row + k] = 0.0;
                    any_valid = true;
                }
            }
            if !any_valid && seq_len > 0 {
                // Guarantee finite softmax denominator even if all text tokens before q were masked.
                vals[row] = 0.0;
            }
        }
    }

    let arr = MlxArray::from_slice_f32(&vals, &[bsz as i32, 1, seq_len as i32, seq_len as i32])?;
    if dtype == Dtype::Float32 {
        Ok(arr)
    } else {
        arr.astype(dtype)
    }
}

fn eval_linear_weights(linear: &MaybeQuantizedLinear) -> Result<(), MlxError> {
    match linear {
        MaybeQuantizedLinear::Dense(l) => {
            let mut refs = vec![&l.weight];
            if let Some(ref b) = l.bias {
                refs.push(b);
            }
            eval(&refs)
        }
        MaybeQuantizedLinear::Quantized(ql) => {
            let mut refs = vec![&ql.weight, &ql.scales];
            if let Some(ref bs) = ql.biases {
                refs.push(bs);
            }
            if let Some(ref b) = ql.bias {
                refs.push(b);
            }
            eval(&refs)
        }
    }
}

/// Casts dense linear weights (or quantized scales/biases/bias) once at load time to match
/// `compute_precision`, avoiding F32 promotion during FP16 compute (`compute_precision.py:52-79`).
fn cast_linear_for_compute_precision(
    linear: MaybeQuantizedLinear,
    precision: ComputePrecision,
) -> Result<MaybeQuantizedLinear, MlxError> {
    if precision == ComputePrecision::Bf16 {
        return Ok(linear);
    }
    let target = precision.dtype();
    match linear {
        MaybeQuantizedLinear::Dense(l) => {
            let w = if l.weight.dtype() == target {
                l.weight
            } else {
                l.weight.astype(target)?
            };
            let bias = match l.bias {
                Some(b) if b.dtype() != target => Some(b.astype(target)?),
                other => other,
            };
            let out = MaybeQuantizedLinear::Dense(Linear::from_weights(w, bias));
            eval_linear_weights(&out)?;
            Ok(out)
        }
        MaybeQuantizedLinear::Quantized(ql) => {
            let scales = if ql.scales.dtype() == target {
                ql.scales
            } else {
                ql.scales.astype(target)?
            };
            let biases = match ql.biases {
                Some(bs) if bs.dtype() != target => Some(bs.astype(target)?),
                other => other,
            };
            let bias = match ql.bias {
                Some(b) if b.dtype() != target => Some(b.astype(target)?),
                other => other,
            };
            let out = MaybeQuantizedLinear::Quantized(QuantizedLinear::from_parts(
                ql.weight,
                scales,
                biases,
                bias,
                ql.group_size,
                ql.bits,
                ql.mode,
            ));
            eval_linear_weights(&out)?;
            Ok(out)
        }
    }
}

/// Loads one linear layer from `SafetensorsLoader`, baking any matching LoRA deltas BEFORE
/// immediate in-place MLX affine quantization and dropping raw BF16 buffers.
fn load_linear_with_quant(
    loader: &SafetensorsLoader,
    prefix: &str,
    quant: Option<QuantConfig>,
    lora: &LoraBank,
) -> Result<MaybeQuantizedLinear, MlxError> {
    if loader.is_quantized_prefix(prefix) {
        let loaded = loader.load_linear(prefix)?;
        if !lora.is_empty()
            && let MaybeQuantizedLinear::Quantized(ql) = &loaded
        {
            let dense_w = ql.dequantize(Some(Dtype::BFloat16))?;
            let baked = lora.apply_to_weight(prefix, &dense_w)?;
            let (w_q, scales, biases) = ops::quantize(
                &baked,
                Some(ql.group_size),
                Some(ql.bits),
                ql.mode.as_str(),
            )?;
            let out = MaybeQuantizedLinear::Quantized(QuantizedLinear::from_parts(
                w_q,
                scales,
                biases,
                ql.bias.clone(),
                ql.group_size,
                ql.bits,
                ql.mode,
            ));
            eval_linear_weights(&out)?;
            return Ok(out);
        }
        return Ok(loaded);
    }

    let raw_weight = loader.load_tensor(&format!("{prefix}.weight"))?;
    let weight = lora.apply_to_weight(prefix, &raw_weight)?;
    drop(raw_weight);
    let bias = loader.load_tensor_opt(&format!("{prefix}.bias"))?;

    if let Some(qcfg) = quant {
        let in_features = weight.dim(1);
        if in_features > 0 && in_features % qcfg.group_size == 0 {
            let w_bf16 = if weight.dtype() == Dtype::BFloat16 {
                weight
            } else {
                weight.astype(Dtype::BFloat16)?
            };
            let (w_q, scales, biases) = ops::quantize(
                &w_bf16,
                Some(qcfg.group_size),
                Some(qcfg.bits),
                qcfg.mode.as_str(),
            )?;
            // Evaluate quantized outputs immediately so the raw BF16 weight buffer can be freed!
            let mut refs: Vec<&MlxArray> = vec![&w_q, &scales];
            if let Some(ref b) = biases {
                refs.push(b);
            }
            if let Some(ref lb) = bias {
                refs.push(lb);
            }
            eval(&refs)?;
            drop(w_bf16);

            return Ok(MaybeQuantizedLinear::Quantized(QuantizedLinear::from_parts(
                w_q,
                scales,
                biases,
                bias,
                qcfg.group_size,
                qcfg.bits,
                qcfg.mode,
            )));
        }
    }

    let w_bf16 = if weight.dtype() == Dtype::BFloat16 {
        weight
    } else {
        weight.astype(Dtype::BFloat16)?
    };
    w_bf16.eval()?;
    if let Some(ref lb) = bias {
        lb.eval()?;
    }
    Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(
        w_bf16, bias,
    )))
}
