//! Conformer/RoPE encoder with 8× Conv2D subsampling, QK-Norm, Macaron SwiGLU FFN,
//! and GLU + depthwise Conv1D + BatchNorm convolution modules.
//!
//! Includes load-time optimizations:
//! - QKV (`q/k/v`) and FFN (`gate/up`) projection weight concatenation (`concat_out_features`)
//! - `k=1` pointwise Conv1D / Conv2D lowered to `addmm` / `matmul`
//! - `BatchNorm1dInference` folded directly into predecessor `depthwise_conv` weight & bias
//! - Fused `fused_swiglu`, `fused_residual_rmsnorm`, and `fused_qk_norm_rope_ex` Metal kernels
//! - Load-time `eval()` of all transposed/fused/folded derived weights & RoPE tables
//! - Asynchronous `async_eval` every 8 encoder layers to overlap graph construction & GPU execution

use std::collections::HashMap;

use rumlx_core::TraceRegistry;
use rumlx_mlx::{
    Dtype, Linear, MaybeQuantizedLinear, MlxArray, RmsNorm, RmsNormConfig, SafetensorsLoader,
    async_eval, eval, fast, fused_qk_norm_rope_ex, fused_residual_rmsnorm, fused_swiglu, ops,
};

use crate::config::{AsrError, AsrGraphNodes, EncoderConfig};

/// Default precomputed encoder RoPE table length (covers >80s chunks at 80ms/frame).
const DEFAULT_ENCODER_ROPE_CACHE_LEN: i32 = 1024;

/// Collects underlying MLX arrays of a [`MaybeQuantizedLinear`] for batched load-time `eval()`.
pub(crate) fn collect_linear_eval_arrays<'a>(
    linear: &'a MaybeQuantizedLinear,
    out: &mut Vec<&'a MlxArray>,
) {
    match linear {
        MaybeQuantizedLinear::Dense(l) => {
            out.push(&l.weight);
            if let Some(b) = &l.bias {
                out.push(b);
            }
        }
        MaybeQuantizedLinear::Quantized(ql) => {
            out.push(&ql.weight);
            out.push(&ql.scales);
            if let Some(b) = &ql.biases {
                out.push(b);
            }
            if let Some(b) = &ql.bias {
                out.push(b);
            }
        }
    }
}

/// Builds `[seq_len, head_dim / 2]` Float32 RoPE `(cos, sin)` tables matching
/// `fast::rope(..., traditional=false, base=Some(rope_theta), scale=1.0, offset)`.
pub(crate) fn build_rope_cos_sin(
    seq_len: i32,
    offset: i32,
    head_dim: i32,
    rope_theta: f32,
) -> Result<(MlxArray, MlxArray), AsrError> {
    let half = (head_dim / 2).max(1);
    let len = seq_len.max(0) as usize;
    let half_usize = half as usize;
    let theta_f64 = f64::from(rope_theta);
    let hd_f64 = f64::from(head_dim);

    let mut inv_freq = Vec::with_capacity(half_usize);
    for p in 0..half_usize {
        inv_freq.push(theta_f64.powf(-(2.0 * (p as f64)) / hd_f64));
    }

    let mut cos_data = Vec::with_capacity(len * half_usize);
    let mut sin_data = Vec::with_capacity(len * half_usize);
    for l in 0..len {
        let pos = f64::from(offset + l as i32);
        for &freq in &inv_freq {
            let (s, c) = (pos * freq).sin_cos();
            cos_data.push(c as f32);
            sin_data.push(s as f32);
        }
    }

    let cos = MlxArray::from_slice_f32(&cos_data, &[seq_len, half])?;
    let sin = MlxArray::from_slice_f32(&sin_data, &[seq_len, half])?;
    Ok((cos, sin))
}

/// 2D convolution layer in MLX NHWC channels-last layout (`weight: [C_out, KH, KW, C_in/groups]`).
///
/// For `1x1` ungrouped pointwise convolutions (`k=1, stride=(1,1), padding=(0,0), groups=1`),
/// caches the squeezed transposed 2D matrix `[C_in, C_out]` and lowers `forward` to `addmm`/`matmul`.
#[derive(Debug, Clone)]
pub(crate) struct Conv2dLayer {
    pub weight: MlxArray,
    pub bias: Option<MlxArray>,
    pub stride: (i32, i32),
    pub padding: (i32, i32),
    pub groups: i32,
    pointwise_wt: Option<MlxArray>,
}

impl Conv2dLayer {
    fn maybe_pointwise_wt(
        weight: &MlxArray,
        stride: (i32, i32),
        padding: (i32, i32),
        groups: i32,
    ) -> Result<Option<MlxArray>, AsrError> {
        let shape = weight.shape();
        if shape.len() == 4
            && shape[1] == 1
            && shape[2] == 1
            && stride == (1, 1)
            && padding == (0, 0)
            && groups == 1
        {
            let w_2d = weight.reshape(&[shape[0], shape[3]])?;
            Ok(Some(w_2d.transpose()?))
        } else {
            Ok(None)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        expected_out: i32,
        expected_k: i32,
        expected_in_per_group: i32,
        stride: (i32, i32),
        padding: (i32, i32),
        groups: i32,
    ) -> Result<Self, AsrError> {
        let mut weight = loader.load_tensor(&format!("{prefix}.weight"))?;
        let shape = weight.shape();
        if shape.len() != 4 {
            return Err(AsrError::Config(format!(
                "conv2d weight '{prefix}.weight' expected 4D, got {shape:?}"
            )));
        }
        // Normalize PyTorch OIHW -> MLX OHWI if needed.
        if shape != [expected_out, expected_k, expected_k, expected_in_per_group]
            && shape == [expected_out, expected_in_per_group, expected_k, expected_k]
        {
            weight = weight.transpose_axes(&[0, 2, 3, 1])?.contiguous()?;
        }
        let final_shape = weight.shape();
        if final_shape != [expected_out, expected_k, expected_k, expected_in_per_group] {
            return Err(AsrError::Config(format!(
                "conv2d weight '{prefix}.weight' shape mismatch: expected [{expected_out}, {expected_k}, {expected_k}, {expected_in_per_group}], got {final_shape:?}"
            )));
        }
        let bias = loader.load_tensor_opt(&format!("{prefix}.bias"))?;
        let pointwise_wt = Self::maybe_pointwise_wt(&weight, stride, padding, groups)?;
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            groups,
            pointwise_wt,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_synthetic(
        out_channels: i32,
        kernel: i32,
        in_per_group: i32,
        stride: (i32, i32),
        padding: (i32, i32),
        groups: i32,
        has_bias: bool,
        dtype: Dtype,
    ) -> Result<Self, AsrError> {
        let scale = (1.0 / ((kernel * kernel * in_per_group).max(1) as f32)).sqrt();
        let weight = ops::random_normal(
            &[out_channels, kernel, kernel, in_per_group],
            dtype,
            0.0,
            scale,
            None,
        )?;
        let bias = if has_bias {
            Some(MlxArray::zeros(&[out_channels], dtype)?)
        } else {
            None
        };
        let pointwise_wt = Self::maybe_pointwise_wt(&weight, stride, padding, groups)?;
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            groups,
            pointwise_wt,
        })
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.weight);
        if let Some(b) = &self.bias {
            out.push(b);
        }
        if let Some(pw) = &self.pointwise_wt {
            out.push(pw);
        }
    }

    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, AsrError> {
        if let Some(pw_wt) = &self.pointwise_wt {
            let x_dtype = x.dtype();
            let wt = if pw_wt.dtype() == x_dtype {
                pw_wt.clone()
            } else {
                pw_wt.astype(x_dtype)?
            };
            return match &self.bias {
                Some(b) => {
                    if b.dtype() == x_dtype {
                        Ok(ops::addmm(b, x, &wt, 1.0, 1.0)?)
                    } else {
                        let b_cast = b.astype(x_dtype)?;
                        Ok(ops::addmm(&b_cast, x, &wt, 1.0, 1.0)?)
                    }
                }
                None => Ok(x.matmul(&wt)?),
            };
        }

        let w = if self.weight.dtype() == x.dtype() {
            self.weight.clone()
        } else {
            self.weight.astype(x.dtype())?
        };
        let out = ops::conv2d(x, &w, self.stride, self.padding, (1, 1), self.groups)?;
        match &self.bias {
            Some(b) => {
                let b_cast = if b.dtype() == out.dtype() {
                    b.clone()
                } else {
                    b.astype(out.dtype())?
                };
                Ok(out.add(&b_cast)?)
            }
            None => Ok(out),
        }
    }
}

/// 1D convolution layer in MLX NLC channels-last layout (`weight: [C_out, K, C_in/groups]`).
#[derive(Debug, Clone)]
pub(crate) struct Conv1dLayer {
    pub weight: MlxArray,
    pub bias: Option<MlxArray>,
    pub stride: i32,
    pub padding: i32,
    pub dilation: i32,
    pub groups: i32,
}

impl Conv1dLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        expected_out: i32,
        expected_k: i32,
        expected_in_per_group: i32,
        stride: i32,
        padding: i32,
        dilation: i32,
        groups: i32,
    ) -> Result<Self, AsrError> {
        let mut weight = loader.load_tensor(&format!("{prefix}.weight"))?;
        let shape = weight.shape();
        if shape.len() != 3 {
            return Err(AsrError::Config(format!(
                "conv1d weight '{prefix}.weight' expected 3D, got {shape:?}"
            )));
        }
        // Normalize PyTorch OIK -> MLX OKI if needed.
        if shape != [expected_out, expected_k, expected_in_per_group]
            && shape == [expected_out, expected_in_per_group, expected_k]
        {
            weight = weight.transpose_axes(&[0, 2, 1])?.contiguous()?;
        }
        let final_shape = weight.shape();
        if final_shape != [expected_out, expected_k, expected_in_per_group] {
            return Err(AsrError::Config(format!(
                "conv1d weight '{prefix}.weight' shape mismatch: expected [{expected_out}, {expected_k}, {expected_in_per_group}], got {final_shape:?}"
            )));
        }
        let bias = loader.load_tensor_opt(&format!("{prefix}.bias"))?;
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_synthetic(
        out_channels: i32,
        kernel: i32,
        in_per_group: i32,
        stride: i32,
        padding: i32,
        dilation: i32,
        groups: i32,
        has_bias: bool,
        dtype: Dtype,
    ) -> Result<Self, AsrError> {
        let scale = (1.0 / ((kernel * in_per_group).max(1) as f32)).sqrt();
        let weight = ops::random_normal(
            &[out_channels, kernel, in_per_group],
            dtype,
            0.0,
            scale,
            None,
        )?;
        let bias = if has_bias {
            Some(MlxArray::zeros(&[out_channels], dtype)?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
        })
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.weight);
        if let Some(b) = &self.bias {
            out.push(b);
        }
    }

    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, AsrError> {
        let w = if self.weight.dtype() == x.dtype() {
            self.weight.clone()
        } else {
            self.weight.astype(x.dtype())?
        };
        let out = ops::conv1d(x, &w, self.stride, self.padding, self.dilation, self.groups)?;
        match &self.bias {
            Some(b) => {
                let b_cast = if b.dtype() == out.dtype() {
                    b.clone()
                } else {
                    b.astype(out.dtype())?
                };
                Ok(out.add(&b_cast)?)
            }
            None => Ok(out),
        }
    }
}

/// Pointwise (`k=1, stride=1, padding=0, groups=1`) dense Conv1D lowered directly to
/// `ops::addmm` / `matmul` (eliminates generic `conv1d` kernel dispatch overhead across
/// 96 Conformer pointwise convolutions and alignment heads).
#[derive(Debug, Clone)]
pub(crate) struct PointwiseConv1d {
    /// Pre-transposed 2D weight `[C_in, C_out]` (transpose view over row-contiguous `[C_out, C_in]`).
    pub weight_t: MlxArray,
    /// Optional 1D bias `[C_out]`.
    pub bias: Option<MlxArray>,
}

impl PointwiseConv1d {
    pub fn from_conv1d(conv: Conv1dLayer) -> Result<Self, AsrError> {
        let shape = conv.weight.shape();
        if shape.len() != 3
            || shape[1] != 1
            || conv.stride != 1
            || conv.padding != 0
            || conv.dilation != 1
            || conv.groups != 1
        {
            return Err(AsrError::Config(format!(
                "PointwiseConv1d requires k=1 ungrouped unit-stride conv1d, got weight={shape:?}, stride={}, pad={}, dilation={}, groups={}",
                conv.stride, conv.padding, conv.dilation, conv.groups
            )));
        }
        let weight_2d = conv.weight.squeeze_axis(1)?.contiguous()?;
        let weight_t = weight_2d.transpose()?;
        Ok(Self {
            weight_t,
            bias: conv.bias,
        })
    }

    pub fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        expected_out: i32,
        expected_in: i32,
    ) -> Result<Self, AsrError> {
        let conv = Conv1dLayer::load(loader, prefix, expected_out, 1, expected_in, 1, 0, 1, 1)?;
        Self::from_conv1d(conv)
    }

    pub fn load_f32(
        loader: &SafetensorsLoader,
        prefix: &str,
        expected_out: i32,
        expected_in: i32,
    ) -> Result<Self, AsrError> {
        let mut conv = Conv1dLayer::load(loader, prefix, expected_out, 1, expected_in, 1, 0, 1, 1)?;
        conv.weight = conv.weight.astype(Dtype::Float32)?;
        if let Some(b) = conv.bias.take() {
            conv.bias = Some(b.astype(Dtype::Float32)?);
        }
        Self::from_conv1d(conv)
    }

    pub fn new_synthetic(
        out_channels: i32,
        in_channels: i32,
        has_bias: bool,
        dtype: Dtype,
    ) -> Result<Self, AsrError> {
        let conv = Conv1dLayer::new_synthetic(
            out_channels,
            1,
            in_channels,
            1,
            0,
            1,
            1,
            has_bias,
            dtype,
        )?;
        Self::from_conv1d(conv)
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.weight_t);
        if let Some(b) = &self.bias {
            out.push(b);
        }
    }

    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, AsrError> {
        let x_dtype = x.dtype();
        let wt = if self.weight_t.dtype() == x_dtype {
            self.weight_t.clone()
        } else {
            self.weight_t.astype(x_dtype)?
        };
        match &self.bias {
            Some(b) => {
                if b.dtype() == x_dtype {
                    Ok(ops::addmm(b, x, &wt, 1.0, 1.0)?)
                } else {
                    let b_cast = b.astype(x_dtype)?;
                    Ok(ops::addmm(&b_cast, x, &wt, 1.0, 1.0)?)
                }
            }
            None => Ok(x.matmul(&wt)?),
        }
    }
}

/// Inference-mode BatchNorm1d (`y = x * scale + fused_bias`), with exact load-time
/// folding into a predecessor depthwise [`Conv1dLayer`].
#[derive(Debug, Clone)]
pub(crate) struct BatchNorm1dInference {
    scale_f32: MlxArray,
    fused_bias_f32: MlxArray,
}

impl BatchNorm1dInference {
    pub fn from_params(
        weight: &MlxArray,
        bias: &MlxArray,
        running_mean: &MlxArray,
        running_var: &MlxArray,
        eps: f32,
    ) -> Result<Self, AsrError> {
        let w = weight.astype(Dtype::Float32)?;
        let b = bias.astype(Dtype::Float32)?;
        let rm = running_mean.astype(Dtype::Float32)?;
        let rv = running_var.astype(Dtype::Float32)?;
        let inv_std = rv.add(&MlxArray::from_f32(eps))?.rsqrt()?;
        let scale_f32 = inv_std.mul(&w)?;
        let fused_bias_f32 = b.sub(&rm.mul(&scale_f32)?)?;
        Ok(Self {
            scale_f32,
            fused_bias_f32,
        })
    }

    pub fn load(loader: &SafetensorsLoader, prefix: &str, eps: f32) -> Result<Self, AsrError> {
        let weight = loader.load_tensor(&format!("{prefix}.weight"))?;
        let bias = loader.load_tensor(&format!("{prefix}.bias"))?;
        let running_mean = loader.load_tensor(&format!("{prefix}.running_mean"))?;
        let running_var = loader.load_tensor(&format!("{prefix}.running_var"))?;
        Self::from_params(&weight, &bias, &running_mean, &running_var, eps)
    }

    pub fn new_identity(dim: i32) -> Result<Self, AsrError> {
        Ok(Self {
            scale_f32: MlxArray::ones(&[dim], Dtype::Float32)?,
            fused_bias_f32: MlxArray::zeros(&[dim], Dtype::Float32)?,
        })
    }

    /// Folds `y = depthwise_conv(x) * scale + fused_bias` directly into `dw`'s weight and bias
    /// in Float32, then casts back to `dw.weight.dtype()`, eliminating runtime BN and BF16↔F32 casts.
    pub fn fold_into_depthwise_conv1d(&self, dw: &Conv1dLayer) -> Result<Conv1dLayer, AsrError> {
        let orig_dtype = dw.weight.dtype();
        let d = dw.weight.dim(0);
        let scale_3d = self.scale_f32.reshape(&[d, 1, 1])?;
        let w_folded_f32 = dw.weight.astype(Dtype::Float32)?.mul(&scale_3d)?;
        let b_folded_f32 = match &dw.bias {
            Some(b) => b
                .astype(Dtype::Float32)?
                .mul(&self.scale_f32)?
                .add(&self.fused_bias_f32)?,
            None => self.fused_bias_f32.clone(),
        };
        let weight = if orig_dtype == Dtype::Float32 {
            w_folded_f32
        } else {
            w_folded_f32.astype(orig_dtype)?
        };
        let bias = if orig_dtype == Dtype::Float32 {
            b_folded_f32
        } else {
            b_folded_f32.astype(orig_dtype)?
        };
        Ok(Conv1dLayer {
            weight,
            bias: Some(bias),
            stride: dw.stride,
            padding: dw.padding,
            dilation: dw.dilation,
            groups: dw.groups,
        })
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.scale_f32);
        out.push(&self.fused_bias_f32);
    }

    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, AsrError> {
        let dtype = x.dtype();
        let xf = if dtype == Dtype::Float32 {
            x.clone()
        } else {
            x.astype(Dtype::Float32)?
        };
        let y = xf.mul(&self.scale_f32)?.add(&self.fused_bias_f32)?;
        if dtype == Dtype::Float32 {
            Ok(y)
        } else {
            Ok(y.astype(dtype)?)
        }
    }
}

/// Gate + Up projection storage inside [`SwiGluFeedForward`].
#[derive(Debug, Clone)]
enum GateUpProj {
    /// Load-time concatenated `[2 * inter, hidden]` projection (1 QMM/GEMM instead of 2).
    Fused {
        proj: MaybeQuantizedLinear,
        gate_dim: i32,
    },
    /// Fallback when `gate_proj` and `up_proj` have incompatible quantization configs or unfused testing.
    Separate {
        gate_proj: MaybeQuantizedLinear,
        up_proj: MaybeQuantizedLinear,
    },
}

/// SwiGLU feed-forward block (`down_proj(fused_swiglu(gate_proj(x), up_proj(x)))`),
/// shared by Conformer encoder layers (96 instances) and Transformer decoder layers (8 instances).
#[derive(Debug, Clone)]
pub struct SwiGluFeedForward {
    gate_up: GateUpProj,
    pub down_proj: MaybeQuantizedLinear,
}

impl SwiGluFeedForward {
    /// Constructs a [`SwiGluFeedForward`] from separate `gate_proj`, `up_proj`, `down_proj`
    /// without fusing (primarily for fused-vs-unfused numerical parity testing).
    pub fn from_separate(
        gate_proj: MaybeQuantizedLinear,
        up_proj: MaybeQuantizedLinear,
        down_proj: MaybeQuantizedLinear,
    ) -> Self {
        Self {
            gate_up: GateUpProj::Separate { gate_proj, up_proj },
            down_proj,
        }
    }

    /// Concatenates `gate_proj` and `up_proj` along `axis=0` via
    /// [`MaybeQuantizedLinear::concat_out_features`] if not already fused.
    pub fn fuse(&mut self) -> Result<bool, AsrError> {
        let next = match &self.gate_up {
            GateUpProj::Fused { .. } => return Ok(true),
            GateUpProj::Separate { gate_proj, up_proj } => {
                let gate_dim = gate_proj.out_features();
                match MaybeQuantizedLinear::concat_out_features(&[gate_proj, up_proj]) {
                    Ok(proj) => Some(GateUpProj::Fused { proj, gate_dim }),
                    Err(_) => None,
                }
            }
        };
        if let Some(fused) = next {
            self.gate_up = fused;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn is_fused(&self) -> bool {
        matches!(self.gate_up, GateUpProj::Fused { .. })
    }

    pub fn intermediate_size(&self) -> i32 {
        match &self.gate_up {
            GateUpProj::Fused { gate_dim, .. } => *gate_dim,
            GateUpProj::Separate { gate_proj, .. } => gate_proj.out_features(),
        }
    }

    pub fn load(loader: &SafetensorsLoader, prefix: &str) -> Result<Self, AsrError> {
        let gate_proj = loader.load_linear(&format!("{prefix}.gate_proj"))?;
        let up_proj = loader.load_linear(&format!("{prefix}.up_proj"))?;
        let down_proj = loader.load_linear(&format!("{prefix}.down_proj"))?;
        let mut ff = Self::from_separate(gate_proj, up_proj, down_proj);
        ff.fuse()?;
        Ok(ff)
    }

    pub fn new_synthetic(
        hidden_size: i32,
        intermediate_size: i32,
        has_bias: bool,
    ) -> Result<Self, AsrError> {
        let mut ff = Self::new_synthetic_unfused(hidden_size, intermediate_size, has_bias)?;
        ff.fuse()?;
        Ok(ff)
    }

    pub fn new_synthetic_unfused(
        hidden_size: i32,
        intermediate_size: i32,
        has_bias: bool,
    ) -> Result<Self, AsrError> {
        Ok(Self::from_separate(
            MaybeQuantizedLinear::Dense(Linear::new(hidden_size, intermediate_size, has_bias)?),
            MaybeQuantizedLinear::Dense(Linear::new(hidden_size, intermediate_size, has_bias)?),
            MaybeQuantizedLinear::Dense(Linear::new(intermediate_size, hidden_size, has_bias)?),
        ))
    }

    pub(crate) fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        match &self.gate_up {
            GateUpProj::Fused { proj, .. } => collect_linear_eval_arrays(proj, out),
            GateUpProj::Separate { gate_proj, up_proj } => {
                collect_linear_eval_arrays(gate_proj, out);
                collect_linear_eval_arrays(up_proj, out);
            }
        }
        collect_linear_eval_arrays(&self.down_proj, out);
    }

    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, AsrError> {
        let act = match &self.gate_up {
            GateUpProj::Fused { proj, gate_dim } => {
                let gate_up = proj.forward(x)?;
                let gate = gate_up.slice_axis(-1, 0, *gate_dim)?;
                let up = gate_up.slice_axis(-1, *gate_dim, 2 * *gate_dim)?;
                fused_swiglu(&gate, &up)?
            }
            GateUpProj::Separate { gate_proj, up_proj } => {
                let gate = gate_proj.forward(x)?;
                let up = up_proj.forward(x)?;
                fused_swiglu(&gate, &up)?
            }
        };
        Ok(self.down_proj.forward(&act)?)
    }
}

/// Depthwise-separable Conv2D stage in the 8× Subsampler.
#[derive(Debug, Clone)]
struct DepthwiseSeparableConv2dStage {
    depthwise: Conv2dLayer,
    pointwise: Conv2dLayer,
}

/// 8× Conv2D spectrogram subsampler (`model.encoder.subsampler`).
#[derive(Debug, Clone)]
pub struct Subsampler {
    initial_conv: Conv2dLayer,
    stages: Vec<DepthwiseSeparableConv2dStage>,
    linear: MaybeQuantizedLinear,
}

impl Subsampler {
    pub fn load(
        loader: &SafetensorsLoader,
        cfg: &EncoderConfig,
        prefix: &str,
    ) -> Result<Self, AsrError> {
        let k = cfg.subsampling_conv_kernel_size as i32;
        let s = cfg.subsampling_conv_stride as i32;
        let d = cfg.subsampling_conv_channels as i32;
        let pad = k / 2;
        let count = cfg.subsampling_stages();

        let initial_conv = Conv2dLayer::load(
            loader,
            &format!("{prefix}.layers.0"),
            d,
            k,
            1,
            (s, s),
            (pad, pad),
            1,
        )?;

        let mut stages = Vec::with_capacity(count.saturating_sub(1));
        for stage in 1..count {
            let base = 2 + (stage - 1) * 3;
            let depthwise = Conv2dLayer::load(
                loader,
                &format!("{prefix}.layers.{base}"),
                d,
                k,
                1,
                (s, s),
                (pad, pad),
                d,
            )?;
            let pointwise = Conv2dLayer::load(
                loader,
                &format!("{prefix}.layers.{}", base + 1),
                d,
                1,
                d,
                (1, 1),
                (0, 0),
                1,
            )?;
            stages.push(DepthwiseSeparableConv2dStage {
                depthwise,
                pointwise,
            });
        }

        let linear = loader.load_linear(&format!("{prefix}.linear"))?;
        let expected_in = (cfg.subsampling_conv_channels * cfg.subsampled_freq_dim()) as i32;
        if linear.in_features() != expected_in || linear.out_features() != cfg.hidden_size as i32 {
            return Err(AsrError::Config(format!(
                "subsampler.linear shape mismatch: expected {}->{}, got {}->{}",
                expected_in,
                cfg.hidden_size,
                linear.in_features(),
                linear.out_features()
            )));
        }

        let sub = Self {
            initial_conv,
            stages,
            linear,
        };
        sub.eval_weights()?;
        Ok(sub)
    }

    pub fn new_synthetic(cfg: &EncoderConfig, dtype: Dtype) -> Result<Self, AsrError> {
        let k = cfg.subsampling_conv_kernel_size as i32;
        let s = cfg.subsampling_conv_stride as i32;
        let d = cfg.subsampling_conv_channels as i32;
        let pad = k / 2;
        let count = cfg.subsampling_stages();

        let initial_conv =
            Conv2dLayer::new_synthetic(d, k, 1, (s, s), (pad, pad), 1, true, dtype)?;
        let mut stages = Vec::with_capacity(count.saturating_sub(1));
        for _ in 1..count {
            let depthwise =
                Conv2dLayer::new_synthetic(d, k, 1, (s, s), (pad, pad), d, true, dtype)?;
            let pointwise =
                Conv2dLayer::new_synthetic(d, 1, d, (1, 1), (0, 0), 1, true, dtype)?;
            stages.push(DepthwiseSeparableConv2dStage {
                depthwise,
                pointwise,
            });
        }
        let in_dim = (cfg.subsampling_conv_channels * cfg.subsampled_freq_dim()) as i32;
        let linear =
            MaybeQuantizedLinear::Dense(Linear::new(in_dim, cfg.hidden_size as i32, true)?);
        Ok(Self {
            initial_conv,
            stages,
            linear,
        })
    }

    pub fn eval_weights(&self) -> Result<(), AsrError> {
        let mut to_eval = Vec::new();
        self.initial_conv.collect_eval_arrays(&mut to_eval);
        for st in &self.stages {
            st.depthwise.collect_eval_arrays(&mut to_eval);
            st.pointwise.collect_eval_arrays(&mut to_eval);
        }
        collect_linear_eval_arrays(&self.linear, &mut to_eval);
        if !to_eval.is_empty() {
            eval(&to_eval)?;
        }
        Ok(())
    }

    /// Returns the weight dtype of the initial Conv2D layer (`BF16` for real checkpoints).
    pub fn input_dtype(&self) -> Dtype {
        self.initial_conv.weight.dtype()
    }

    /// Runs 8× Conv2D subsampling on `[B, T, num_mel_bins]` features and returns
    /// `(subsampled_hidden [B, T_sub, hidden_size], subsampled_lengths)`.
    pub fn forward(
        &self,
        features: &MlxArray,
        lengths: &[i32],
    ) -> Result<(MlxArray, Vec<i32>), AsrError> {
        let mut cur_lengths = lengths.to_vec();
        let mut x = apply_time_mask_3d(features, &cur_lengths)?;
        x = x.expand_dims(-1)?; // [B, T, F, 1]

        // Initial strided Conv2d + mask + SiLU
        x = self.initial_conv.forward(&x)?;
        update_lengths_for_stride(&mut cur_lengths, self.initial_conv.stride.0);
        x = apply_time_mask_4d(&x, &cur_lengths)?;
        x = ops::silu(&x)?;

        // Remaining depthwise-separable Conv2d stages
        for stage in &self.stages {
            x = stage.depthwise.forward(&x)?;
            update_lengths_for_stride(&mut cur_lengths, stage.depthwise.stride.0);
            x = apply_time_mask_4d(&x, &cur_lengths)?;

            x = stage.pointwise.forward(&x)?;
            x = apply_time_mask_4d(&x, &cur_lengths)?;
            x = ops::silu(&x)?;
        }

        // Match PyTorch channel-major flattening within each time step:
        // [B, T_sub, F_sub, C] -> [B, T_sub, C, F_sub] -> [B, T_sub, C * F_sub]
        let b = x.dim(0);
        let t_sub = x.dim(1);
        let x = x.transpose_axes(&[0, 1, 3, 2])?.reshape(&[b, t_sub, -1])?;
        let out = self.linear.forward(&x)?;
        Ok((out, cur_lengths))
    }
}

fn update_lengths_for_stride(lengths: &mut [i32], stride: i32) {
    if stride <= 1 {
        return;
    }
    for len in lengths.iter_mut() {
        if *len > 0 {
            *len = (*len - 1) / stride + 1;
        }
    }
}

fn needs_padding_mask(lengths: &[i32], max_t: i32) -> bool {
    lengths.iter().any(|&l| l < max_t)
}

pub(crate) fn build_valid_bool_mask(lengths: &[i32], max_t: i32) -> Result<MlxArray, AsrError> {
    let b = lengths.len() as i32;
    let arange = MlxArray::arange(0.0, max_t as f64, 1.0, Dtype::Int32)?.reshape(&[1, max_t])?;
    let lens = MlxArray::from_slice_i32(lengths, &[b, 1])?;
    Ok(ops::less(&arange, &lens)?)
}

fn apply_time_mask_3d(x: &MlxArray, lengths: &[i32]) -> Result<MlxArray, AsrError> {
    let max_t = x.dim(1);
    if !needs_padding_mask(lengths, max_t) {
        return Ok(x.clone());
    }
    let valid = build_valid_bool_mask(lengths, max_t)?
        .expand_dims(-1)?
        .astype(x.dtype())?;
    Ok(x.mul(&valid)?)
}

fn apply_time_mask_4d(x: &MlxArray, lengths: &[i32]) -> Result<MlxArray, AsrError> {
    let max_t = x.dim(1);
    if !needs_padding_mask(lengths, max_t) {
        return Ok(x.clone());
    }
    let valid = build_valid_bool_mask(lengths, max_t)?
        .reshape(&[lengths.len() as i32, max_t, 1, 1])?
        .astype(x.dtype())?;
    Ok(x.mul(&valid)?)
}

/// QKV projection storage for [`ConformerSelfAttention`].
#[derive(Debug, Clone)]
enum EncoderQkvProj {
    /// Load-time concatenated `[3 * proj_dim, hidden]` QKV projection (1 QMM instead of 3).
    Fused {
        qkv_proj: MaybeQuantizedLinear,
        proj_dim: i32,
    },
    Separate {
        q_proj: MaybeQuantizedLinear,
        k_proj: MaybeQuantizedLinear,
        v_proj: MaybeQuantizedLinear,
    },
}

/// Conformer RoPE self-attention with QK-RMSNorm (`8Q / 8KV`, `head_dim = 160`).
#[derive(Debug, Clone)]
pub struct ConformerSelfAttention {
    proj: EncoderQkvProj,
    o_proj: MaybeQuantizedLinear,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
    rope_theta: f32,
}

impl ConformerSelfAttention {
    /// Constructs an unfused [`ConformerSelfAttention`] from explicit projections (for tests).
    #[allow(clippy::too_many_arguments)]
    pub fn from_separate(
        q_proj: MaybeQuantizedLinear,
        k_proj: MaybeQuantizedLinear,
        v_proj: MaybeQuantizedLinear,
        o_proj: MaybeQuantizedLinear,
        q_norm: Option<RmsNorm>,
        k_norm: Option<RmsNorm>,
        num_heads: i32,
        head_dim: i32,
        rope_theta: f32,
    ) -> Self {
        Self {
            proj: EncoderQkvProj::Separate {
                q_proj,
                k_proj,
                v_proj,
            },
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            rope_theta,
        }
    }

    /// Concatenates `q_proj`, `k_proj`, `v_proj` along `axis=0` via `concat_out_features`.
    pub fn fuse(&mut self) -> Result<bool, AsrError> {
        let next = match &self.proj {
            EncoderQkvProj::Fused { .. } => return Ok(true),
            EncoderQkvProj::Separate {
                q_proj,
                k_proj,
                v_proj,
            } => {
                let proj_dim = q_proj.out_features();
                if k_proj.out_features() == proj_dim && v_proj.out_features() == proj_dim {
                    match MaybeQuantizedLinear::concat_out_features(&[q_proj, k_proj, v_proj]) {
                        Ok(qkv_proj) => Some(EncoderQkvProj::Fused { qkv_proj, proj_dim }),
                        Err(_) => None,
                    }
                } else {
                    None
                }
            }
        };
        if let Some(fused) = next {
            self.proj = fused;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn is_fused(&self) -> bool {
        matches!(self.proj, EncoderQkvProj::Fused { .. })
    }

    pub fn load(
        loader: &SafetensorsLoader,
        cfg: &EncoderConfig,
        prefix: &str,
    ) -> Result<Self, AsrError> {
        let num_heads = cfg.num_attention_heads as i32;
        let head_dim = cfg.head_dim() as i32;
        let norm_cfg = RmsNormConfig::standard(cfg.rms_norm_eps);

        let q_proj = loader.load_linear(&format!("{prefix}.q_proj"))?;
        let k_proj = loader.load_linear(&format!("{prefix}.k_proj"))?;
        let v_proj = loader.load_linear(&format!("{prefix}.v_proj"))?;
        let o_proj = loader.load_linear(&format!("{prefix}.o_proj"))?;

        let (q_norm, k_norm) = if cfg.qk_norm {
            let qn = RmsNorm::from_weight(
                loader.load_tensor(&format!("{prefix}.q_norm.weight"))?,
                norm_cfg,
            )?;
            let kn = RmsNorm::from_weight(
                loader.load_tensor(&format!("{prefix}.k_norm.weight"))?,
                norm_cfg,
            )?;
            (Some(qn), Some(kn))
        } else {
            (None, None)
        };

        let mut attn = Self::from_separate(
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            head_dim,
            cfg.rope_parameters.rope_theta,
        );
        attn.fuse()?;
        Ok(attn)
    }

    pub fn new_synthetic(cfg: &EncoderConfig) -> Result<Self, AsrError> {
        let mut attn = Self::new_synthetic_unfused(cfg)?;
        attn.fuse()?;
        Ok(attn)
    }

    pub fn new_synthetic_unfused(cfg: &EncoderConfig) -> Result<Self, AsrError> {
        let h = cfg.hidden_size as i32;
        let num_heads = cfg.num_attention_heads as i32;
        let head_dim = cfg.head_dim() as i32;
        let proj_dim = num_heads * head_dim;
        let norm_cfg = RmsNormConfig::standard(cfg.rms_norm_eps);

        let (q_norm, k_norm) = if cfg.qk_norm {
            (
                Some(RmsNorm::new(head_dim as usize, norm_cfg)?),
                Some(RmsNorm::new(head_dim as usize, norm_cfg)?),
            )
        } else {
            (None, None)
        };

        Ok(Self::from_separate(
            MaybeQuantizedLinear::Dense(Linear::new(h, proj_dim, cfg.attention_bias)?),
            MaybeQuantizedLinear::Dense(Linear::new(h, proj_dim, cfg.attention_bias)?),
            MaybeQuantizedLinear::Dense(Linear::new(h, proj_dim, cfg.attention_bias)?),
            MaybeQuantizedLinear::Dense(Linear::new(
                proj_dim,
                h,
                cfg.attention_output_bias || cfg.attention_bias,
            )?),
            q_norm,
            k_norm,
            num_heads,
            head_dim,
            cfg.rope_parameters.rope_theta,
        ))
    }

    pub(crate) fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        match &self.proj {
            EncoderQkvProj::Fused { qkv_proj, .. } => collect_linear_eval_arrays(qkv_proj, out),
            EncoderQkvProj::Separate {
                q_proj,
                k_proj,
                v_proj,
            } => {
                collect_linear_eval_arrays(q_proj, out);
                collect_linear_eval_arrays(k_proj, out);
                collect_linear_eval_arrays(v_proj, out);
            }
        }
        collect_linear_eval_arrays(&self.o_proj, out);
    }

    pub fn forward(&self, x: &MlxArray, attn_mask: Option<&MlxArray>) -> Result<MlxArray, AsrError> {
        self.forward_with_rope(x, attn_mask, None)
    }

    pub(crate) fn forward_with_rope(
        &self,
        x: &MlxArray,
        attn_mask: Option<&MlxArray>,
        rope_cos_sin: Option<(&MlxArray, &MlxArray)>,
    ) -> Result<MlxArray, AsrError> {
        let b = x.dim(0);
        let t = x.dim(1);

        let (q3, k3, v3) = match &self.proj {
            EncoderQkvProj::Fused { qkv_proj, proj_dim } => {
                let qkv = qkv_proj.forward(x)?;
                let p = *proj_dim;
                (
                    qkv.slice_axis(-1, 0, p)?,
                    qkv.slice_axis(-1, p, 2 * p)?,
                    qkv.slice_axis(-1, 2 * p, 3 * p)?,
                )
            }
            EncoderQkvProj::Separate {
                q_proj,
                k_proj,
                v_proj,
            } => (q_proj.forward(x)?, k_proj.forward(x)?, v_proj.forward(x)?),
        };

        let (q, k) = if let (Some(qn), Some(kn), Some((cos, sin))) =
            (&self.q_norm, &self.k_norm, rope_cos_sin)
        {
            fused_qk_norm_rope_ex(
                &q3,
                &k3,
                &qn.weight,
                &kn.weight,
                cos,
                sin,
                qn.config.eps,
                false,
                false,
            )?
        } else {
            let mut q = q3.reshape(&[b, t, self.num_heads, self.head_dim])?;
            let mut k = k3.reshape(&[b, t, self.num_heads, self.head_dim])?;
            if let Some(qn) = &self.q_norm {
                q = qn.forward(&q)?;
            }
            if let Some(kn) = &self.k_norm {
                k = kn.forward(&k)?;
            }
            let q = q.transpose_axes(&[0, 2, 1, 3])?;
            let k = k.transpose_axes(&[0, 2, 1, 3])?;
            let q = fast::rope(&q, self.head_dim, false, Some(self.rope_theta), 1.0, 0, None)?;
            let k = fast::rope(&k, self.head_dim, false, Some(self.rope_theta), 1.0, 0, None)?;
            (q, k)
        };

        let v = v3
            .reshape(&[b, t, self.num_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let y = match attn_mask {
            Some(mask) => fast::scaled_dot_product_attention(
                &q,
                &k,
                &v,
                self.scale,
                "array",
                Some(mask),
                None,
            )?,
            None => fast::scaled_dot_product_attention(&q, &k, &v, self.scale, "", None, None)?,
        };

        let y = y.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, t, -1])?;
        Ok(self.o_proj.forward(&y)?)
    }
}

/// Conformer convolution module: Pointwise Matmul + GLU + Depthwise Conv1D (with BN folded) +
/// SiLU + Pointwise Matmul.
#[derive(Debug, Clone)]
pub struct ConformerConvolution {
    pointwise_conv1: PointwiseConv1d,
    depthwise_conv: Conv1dLayer,
    /// `None` after load-time folding into `depthwise_conv`; retained only when constructed unfolded for tests.
    norm: Option<BatchNorm1dInference>,
    pointwise_conv2: PointwiseConv1d,
}

impl ConformerConvolution {
    pub fn load(
        loader: &SafetensorsLoader,
        cfg: &EncoderConfig,
        prefix: &str,
    ) -> Result<Self, AsrError> {
        let d = cfg.hidden_size as i32;
        let k = cfg.conv_kernel_size as i32;
        let pointwise_conv1 =
            PointwiseConv1d::load(loader, &format!("{prefix}.pointwise_conv1"), 2 * d, d)?;
        let depthwise_conv = Conv1dLayer::load(
            loader,
            &format!("{prefix}.depthwise_conv"),
            d,
            k,
            1,
            1,
            k / 2,
            1,
            d,
        )?;
        let norm = BatchNorm1dInference::load(loader, &format!("{prefix}.norm"), 1e-5)?;
        let pointwise_conv2 =
            PointwiseConv1d::load(loader, &format!("{prefix}.pointwise_conv2"), d, d)?;

        let mut conv = Self {
            pointwise_conv1,
            depthwise_conv,
            norm: Some(norm),
            pointwise_conv2,
        };
        conv.fold_batch_norm()?;
        Ok(conv)
    }

    pub fn new_synthetic(cfg: &EncoderConfig, dtype: Dtype) -> Result<Self, AsrError> {
        let d = cfg.hidden_size as i32;
        let k = cfg.conv_kernel_size as i32;
        let mut conv = Self {
            pointwise_conv1: PointwiseConv1d::new_synthetic(
                2 * d,
                d,
                cfg.convolution_bias,
                dtype,
            )?,
            depthwise_conv: Conv1dLayer::new_synthetic(
                d,
                k,
                1,
                1,
                k / 2,
                1,
                d,
                cfg.convolution_bias,
                dtype,
            )?,
            norm: Some(BatchNorm1dInference::new_identity(d)?),
            pointwise_conv2: PointwiseConv1d::new_synthetic(d, d, cfg.convolution_bias, dtype)?,
        };
        conv.fold_batch_norm()?;
        Ok(conv)
    }

    /// Constructs a synthetic [`ConformerConvolution`] with non-trivial unfolded BatchNorm
    /// parameters (for verifying BN-folding numerical parity in unit tests).
    pub fn new_synthetic_with_bn(
        cfg: &EncoderConfig,
        dtype: Dtype,
        bn_weight: &MlxArray,
        bn_bias: &MlxArray,
        bn_running_mean: &MlxArray,
        bn_running_var: &MlxArray,
    ) -> Result<Self, AsrError> {
        let d = cfg.hidden_size as i32;
        let k = cfg.conv_kernel_size as i32;
        let norm = BatchNorm1dInference::from_params(
            bn_weight,
            bn_bias,
            bn_running_mean,
            bn_running_var,
            1e-5,
        )?;
        Ok(Self {
            pointwise_conv1: PointwiseConv1d::new_synthetic(
                2 * d,
                d,
                cfg.convolution_bias,
                dtype,
            )?,
            depthwise_conv: Conv1dLayer::new_synthetic(
                d,
                k,
                1,
                1,
                k / 2,
                1,
                d,
                cfg.convolution_bias,
                dtype,
            )?,
            norm: Some(norm),
            pointwise_conv2: PointwiseConv1d::new_synthetic(d, d, cfg.convolution_bias, dtype)?,
        })
    }

    /// Folds `BatchNorm1dInference` into `depthwise_conv` weight & bias (no-op if already folded).
    pub fn fold_batch_norm(&mut self) -> Result<(), AsrError> {
        if let Some(norm) = self.norm.take() {
            self.depthwise_conv = norm.fold_into_depthwise_conv1d(&self.depthwise_conv)?;
        }
        Ok(())
    }

    pub fn is_bn_folded(&self) -> bool {
        self.norm.is_none()
    }

    pub(crate) fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.pointwise_conv1.collect_eval_arrays(out);
        self.depthwise_conv.collect_eval_arrays(out);
        if let Some(norm) = &self.norm {
            norm.collect_eval_arrays(out);
        }
        self.pointwise_conv2.collect_eval_arrays(out);
    }

    pub fn forward(&self, x: &MlxArray, valid_mask_3d: Option<&MlxArray>) -> Result<MlxArray, AsrError> {
        let pw1 = self.pointwise_conv1.forward(x)?;
        let halves = ops::split(&pw1, 2, -1)?;
        let mut h = halves[0].mul(&ops::sigmoid(&halves[1])?)?;
        if let Some(mask) = valid_mask_3d {
            let m = if mask.dtype() == h.dtype() {
                mask.clone()
            } else {
                mask.astype(h.dtype())?
            };
            h = h.mul(&m)?;
        }
        let mut h = self.depthwise_conv.forward(&h)?;
        if let Some(norm) = &self.norm {
            h = norm.forward(&h)?;
        }
        let h = ops::silu(&h)?;
        self.pointwise_conv2.forward(&h)
    }
}

/// Single Macaron Conformer encoder layer.
#[derive(Debug, Clone)]
pub struct ConformerEncoderLayer {
    norm_feed_forward1: RmsNorm,
    feed_forward1: SwiGluFeedForward,
    norm_self_att: RmsNorm,
    self_attn: ConformerSelfAttention,
    norm_conv: RmsNorm,
    conv: ConformerConvolution,
    norm_feed_forward2: RmsNorm,
    feed_forward2: SwiGluFeedForward,
    ff_residual_scale: f32,
}

impl ConformerEncoderLayer {
    pub fn load(
        loader: &SafetensorsLoader,
        cfg: &EncoderConfig,
        prefix: &str,
    ) -> Result<Self, AsrError> {
        let norm_cfg = RmsNormConfig::standard(cfg.rms_norm_eps);
        Ok(Self {
            norm_feed_forward1: RmsNorm::from_weight(
                loader.load_tensor(&format!("{prefix}.norm_feed_forward1.weight"))?,
                norm_cfg,
            )?,
            feed_forward1: SwiGluFeedForward::load(loader, &format!("{prefix}.feed_forward1"))?,
            norm_self_att: RmsNorm::from_weight(
                loader.load_tensor(&format!("{prefix}.norm_self_att.weight"))?,
                norm_cfg,
            )?,
            self_attn: ConformerSelfAttention::load(loader, cfg, &format!("{prefix}.self_attn"))?,
            norm_conv: RmsNorm::from_weight(
                loader.load_tensor(&format!("{prefix}.norm_conv.weight"))?,
                norm_cfg,
            )?,
            conv: ConformerConvolution::load(loader, cfg, &format!("{prefix}.conv"))?,
            norm_feed_forward2: RmsNorm::from_weight(
                loader.load_tensor(&format!("{prefix}.norm_feed_forward2.weight"))?,
                norm_cfg,
            )?,
            feed_forward2: SwiGluFeedForward::load(loader, &format!("{prefix}.feed_forward2"))?,
            ff_residual_scale: cfg.feed_forward_residual_scale,
        })
    }

    pub fn new_synthetic(cfg: &EncoderConfig, conv_dtype: Dtype) -> Result<Self, AsrError> {
        let norm_cfg = RmsNormConfig::standard(cfg.rms_norm_eps);
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size as i32;
        Ok(Self {
            norm_feed_forward1: RmsNorm::new(h, norm_cfg)?,
            feed_forward1: SwiGluFeedForward::new_synthetic(h as i32, inter, cfg.mlp_bias)?,
            norm_self_att: RmsNorm::new(h, norm_cfg)?,
            self_attn: ConformerSelfAttention::new_synthetic(cfg)?,
            norm_conv: RmsNorm::new(h, norm_cfg)?,
            conv: ConformerConvolution::new_synthetic(cfg, conv_dtype)?,
            norm_feed_forward2: RmsNorm::new(h, norm_cfg)?,
            feed_forward2: SwiGluFeedForward::new_synthetic(h as i32, inter, cfg.mlp_bias)?,
            ff_residual_scale: cfg.feed_forward_residual_scale,
        })
    }

    pub(crate) fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.feed_forward1.collect_eval_arrays(out);
        self.self_attn.collect_eval_arrays(out);
        self.conv.collect_eval_arrays(out);
        self.feed_forward2.collect_eval_arrays(out);
    }

    /// Standalone layer forward fusing all 3 internal residual+RMSNorm transitions.
    pub fn forward(
        &self,
        x: &MlxArray,
        attn_mask: Option<&MlxArray>,
        valid_mask_3d: Option<&MlxArray>,
    ) -> Result<MlxArray, AsrError> {
        let ff_scale = MlxArray::from_f32(self.ff_residual_scale).astype(x.dtype())?;
        let normed_ff1 = self.norm_feed_forward1.forward(x)?;
        let ff1_scaled = self.feed_forward1.forward(&normed_ff1)?.mul(&ff_scale)?;

        let (normed_sa, x) = fused_residual_rmsnorm(
            x,
            &ff1_scaled,
            &self.norm_self_att.weight,
            self.norm_self_att.config.eps,
            false,
        )?;
        let attn_out = self.self_attn.forward(&normed_sa, attn_mask)?;

        let (normed_conv, x) = fused_residual_rmsnorm(
            &x,
            &attn_out,
            &self.norm_conv.weight,
            self.norm_conv.config.eps,
            false,
        )?;
        let conv_out = self.conv.forward(&normed_conv, valid_mask_3d)?;

        let (normed_ff2, x) = fused_residual_rmsnorm(
            &x,
            &conv_out,
            &self.norm_feed_forward2.weight,
            self.norm_feed_forward2.config.eps,
            false,
        )?;
        let ff2_scaled = self.feed_forward2.forward(&normed_ff2)?.mul(&ff_scale)?;
        Ok(x.add(&ff2_scaled)?)
    }

    /// Chained fused layer forward fusing ALL 4 residual+RMSNorm transitions (including the
    /// trailing transition into `next_norm`, i.e. next layer's `norm_feed_forward1` or `out_norm`).
    ///
    /// Returns `(next_normed, layer_output)` where `layer_output` is the exact post-FF2 residual
    /// hidden state prior to `next_norm` (used for intermediate alignment layer taps L8/L24).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_fused_chained(
        &self,
        x: &MlxArray,
        normed_ff1: &MlxArray,
        ff_scale: &MlxArray,
        next_norm: &RmsNorm,
        attn_mask: Option<&MlxArray>,
        valid_mask_3d: Option<&MlxArray>,
        rope_cos_sin: Option<(&MlxArray, &MlxArray)>,
    ) -> Result<(MlxArray, MlxArray), AsrError> {
        let ff1_scaled = self.feed_forward1.forward(normed_ff1)?.mul(ff_scale)?;

        let (normed_sa, x) = fused_residual_rmsnorm(
            x,
            &ff1_scaled,
            &self.norm_self_att.weight,
            self.norm_self_att.config.eps,
            false,
        )?;
        let attn_out = self
            .self_attn
            .forward_with_rope(&normed_sa, attn_mask, rope_cos_sin)?;

        let (normed_conv, x) = fused_residual_rmsnorm(
            &x,
            &attn_out,
            &self.norm_conv.weight,
            self.norm_conv.config.eps,
            false,
        )?;
        let conv_out = self.conv.forward(&normed_conv, valid_mask_3d)?;

        let (normed_ff2, x) = fused_residual_rmsnorm(
            &x,
            &conv_out,
            &self.norm_feed_forward2.weight,
            self.norm_feed_forward2.config.eps,
            false,
        )?;
        let ff2_scaled = self.feed_forward2.forward(&normed_ff2)?.mul(ff_scale)?;

        Ok(fused_residual_rmsnorm(
            &x,
            &ff2_scaled,
            &next_norm.weight,
            next_norm.config.eps,
            false,
        )?)
    }
}

/// Output produced by [`ConformerEncoder::forward`].
#[derive(Debug, Clone)]
pub struct EncoderOutput {
    /// Post-`out_norm` hidden states `[B, T_enc, encoder_hidden_size]`.
    pub hidden: MlxArray,
    /// Valid subsampled frame lengths per batch item.
    pub lengths: Vec<i32>,
    /// Optional 4D boolean mask `[B, 1, 1, T_enc]` when padding is present (`None` if unpadded).
    pub attn_mask: Option<MlxArray>,
    /// Intermediate hidden states captured at requested encoder layer indices (e.g. L8, L24).
    pub captured_states: HashMap<usize, MlxArray>,
}

/// Full 48-layer Conformer/RoPE encoder (`model.encoder`).
#[derive(Debug, Clone)]
pub struct ConformerEncoder {
    pub subsampler: Subsampler,
    pub layers: Vec<ConformerEncoderLayer>,
    pub out_norm: RmsNorm,
    rope_cos: Option<MlxArray>,
    rope_sin: Option<MlxArray>,
    head_dim: i32,
    rope_theta: f32,
    qk_norm: bool,
}

impl ConformerEncoder {
    fn build_cached_rope(cfg: &EncoderConfig) -> Result<(Option<MlxArray>, Option<MlxArray>), AsrError> {
        if !cfg.qk_norm {
            return Ok((None, None));
        }
        let head_dim = cfg.head_dim() as i32;
        if head_dim <= 0 || head_dim % 2 != 0 || head_dim > 512 {
            return Ok((None, None));
        }
        let (cos, sin) = build_rope_cos_sin(
            DEFAULT_ENCODER_ROPE_CACHE_LEN,
            0,
            head_dim,
            cfg.rope_parameters.rope_theta,
        )?;
        eval(&[&cos, &sin])?;
        Ok((Some(cos), Some(sin)))
    }

    pub fn load(
        loader: &SafetensorsLoader,
        cfg: &EncoderConfig,
        prefix: &str,
    ) -> Result<Self, AsrError> {
        let subsampler = Subsampler::load(loader, cfg, &format!("{prefix}.subsampler"))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(ConformerEncoderLayer::load(
                loader,
                cfg,
                &format!("{prefix}.layers.{i}"),
            )?);
            // Materialize transposed/fused/BN-folded weights in 8-layer batches at load time
            // to release temporary pre-fusion tensors and keep peak load RAM bounded.
            if (i + 1) % 8 == 0 || i + 1 == cfg.num_hidden_layers {
                let start = (i / 8) * 8;
                let mut to_eval = Vec::new();
                for layer in &layers[start..=i] {
                    layer.collect_eval_arrays(&mut to_eval);
                }
                if !to_eval.is_empty() {
                    eval(&to_eval)?;
                }
            }
        }
        let out_norm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.out_norm.weight"))?,
            RmsNormConfig::standard(cfg.rms_norm_eps),
        )?;
        let (rope_cos, rope_sin) = Self::build_cached_rope(cfg)?;
        Ok(Self {
            subsampler,
            layers,
            out_norm,
            rope_cos,
            rope_sin,
            head_dim: cfg.head_dim() as i32,
            rope_theta: cfg.rope_parameters.rope_theta,
            qk_norm: cfg.qk_norm,
        })
    }

    pub fn new_synthetic(cfg: &EncoderConfig, conv_dtype: Dtype) -> Result<Self, AsrError> {
        let subsampler = Subsampler::new_synthetic(cfg, conv_dtype)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            layers.push(ConformerEncoderLayer::new_synthetic(cfg, conv_dtype)?);
        }
        let out_norm = RmsNorm::new(cfg.hidden_size, RmsNormConfig::standard(cfg.rms_norm_eps))?;
        let (rope_cos, rope_sin) = Self::build_cached_rope(cfg)?;
        Ok(Self {
            subsampler,
            layers,
            out_norm,
            rope_cos,
            rope_sin,
            head_dim: cfg.head_dim() as i32,
            rope_theta: cfg.rope_parameters.rope_theta,
            qk_norm: cfg.qk_norm,
        })
    }

    pub fn input_dtype(&self) -> Dtype {
        self.subsampler.input_dtype()
    }

    fn rope_slice(&self, t_enc: i32) -> Result<Option<(MlxArray, MlxArray)>, AsrError> {
        if !self.qk_norm || self.head_dim <= 0 || self.head_dim % 2 != 0 || self.head_dim > 512 {
            return Ok(None);
        }
        if let (Some(cos), Some(sin)) = (&self.rope_cos, &self.rope_sin)
            && t_enc <= cos.dim(0)
        {
            return Ok(Some((
                cos.slice_axis(0, 0, t_enc)?,
                sin.slice_axis(0, 0, t_enc)?,
            )));
        }
        Ok(Some(build_rope_cos_sin(
            t_enc,
            0,
            self.head_dim,
            self.rope_theta,
        )?))
    }

    /// Encodes `[B, T_mel, 128]` log-Mel features, optionally capturing intermediate
    /// encoder layers (0-indexed) for word-timestamp / word-boundary heads and
    /// incrementing zero-overhead CPU `AtomicU64` trace counters when `trace` is provided.
    pub fn forward(
        &self,
        features: &MlxArray,
        lengths: &[i32],
        capture_layers: &[usize],
        trace: Option<(&TraceRegistry, &AsrGraphNodes)>,
    ) -> Result<EncoderOutput, AsrError> {
        if let Some((reg, nodes)) = trace {
            reg.inc_node(nodes.subsampler);
        }

        let (mut x, sub_lengths) = self.subsampler.forward(features, lengths)?;
        let t_enc = x.dim(1);
        let padded = needs_padding_mask(&sub_lengths, t_enc);

        let (attn_mask, valid_mask_3d) = if padded {
            let valid_2d = build_valid_bool_mask(&sub_lengths, t_enc)?;
            let b = sub_lengths.len() as i32;
            let mask_4d = valid_2d.reshape(&[b, 1, 1, t_enc])?;
            let mask_3d = valid_2d.expand_dims(-1)?.astype(x.dtype())?;
            (Some(mask_4d), Some(mask_3d))
        } else {
            (None, None)
        };

        let mut captured_states = HashMap::with_capacity(capture_layers.len());
        if self.layers.is_empty() {
            let hidden = self.out_norm.forward(&x)?;
            return Ok(EncoderOutput {
                hidden,
                lengths: sub_lengths,
                attn_mask,
                captured_states,
            });
        }

        let rope_pair = self.rope_slice(t_enc)?;
        let rope_ref = rope_pair.as_ref().map(|(c, s)| (c, s));
        let ff_scale_scalar = self.layers[0].ff_residual_scale;
        let ff_scale = MlxArray::from_f32(ff_scale_scalar).astype(x.dtype())?;

        let mut normed = self.layers[0].norm_feed_forward1.forward(&x)?;
        let num_layers = self.layers.len();

        for (i, layer) in self.layers.iter().enumerate() {
            if let Some((reg, nodes)) = trace
                && let Some(&node_id) = nodes.encoder_layers.get(i)
            {
                reg.inc_node(node_id);
            }
            let next_norm = if i + 1 < num_layers {
                &self.layers[i + 1].norm_feed_forward1
            } else {
                &self.out_norm
            };
            let layer_ff_scale;
            let scale_ref = if (layer.ff_residual_scale - ff_scale_scalar).abs() == 0.0 {
                &ff_scale
            } else {
                layer_ff_scale = MlxArray::from_f32(layer.ff_residual_scale).astype(x.dtype())?;
                &layer_ff_scale
            };

            let (next_normed, layer_out) = layer.forward_fused_chained(
                &x,
                &normed,
                scale_ref,
                next_norm,
                attn_mask.as_ref(),
                valid_mask_3d.as_ref(),
                rope_ref,
            )?;

            if capture_layers.contains(&i) {
                captured_states.insert(i, layer_out.clone());
            }
            x = layer_out;
            normed = next_normed;

            // Asynchronously flush the lazy graph every 8 layers to bound peak Metal
            // intermediate memory while overlapping CPU graph construction of the next
            // 8 layers with GPU execution of the current 8 layers.
            if (i + 1) % 8 == 0 && i + 1 < num_layers {
                async_eval(&[&x, &normed])?;
            }
        }

        // `normed` after the final layer is already `out_norm(x)` computed by fused_residual_rmsnorm!
        Ok(EncoderOutput {
            hidden: normed,
            lengths: sub_lengths,
            attn_mask,
            captured_states,
        })
    }
}
