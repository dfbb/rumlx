//! Conformer/RoPE encoder with 8× Conv2D subsampling, QK-Norm, Macaron SwiGLU FFN,
//! and GLU + depthwise Conv1D + BatchNorm convolution modules.

use std::collections::HashMap;

use rumlx_core::TraceRegistry;
use rumlx_mlx::{
    Dtype, Linear, MaybeQuantizedLinear, MlxArray, RmsNorm, RmsNormConfig, SafetensorsLoader,
    fast, ops,
};

use crate::config::{AsrError, AsrGraphNodes, EncoderConfig};

/// 2D convolution layer in MLX NHWC channels-last layout (`weight: [C_out, KH, KW, C_in/groups]`).
#[derive(Debug, Clone)]
pub(crate) struct Conv2dLayer {
    pub weight: MlxArray,
    pub bias: Option<MlxArray>,
    pub stride: (i32, i32),
    pub padding: (i32, i32),
    pub groups: i32,
}

impl Conv2dLayer {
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
            weight = weight.transpose_axes(&[0, 2, 3, 1])?;
        }
        let final_shape = weight.shape();
        if final_shape != [expected_out, expected_k, expected_k, expected_in_per_group] {
            return Err(AsrError::Config(format!(
                "conv2d weight '{prefix}.weight' shape mismatch: expected [{expected_out}, {expected_k}, {expected_k}, {expected_in_per_group}], got {final_shape:?}"
            )));
        }
        let bias = loader.load_tensor_opt(&format!("{prefix}.bias"))?;
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            groups,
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
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            groups,
        })
    }

    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, AsrError> {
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
            weight = weight.transpose_axes(&[0, 2, 1])?;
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

/// Inference-mode BatchNorm1d (`y = (x - running_mean) * rsqrt(running_var + eps) * weight + bias`).
#[derive(Debug, Clone)]
pub(crate) struct BatchNorm1dInference {
    running_mean_f32: MlxArray,
    inv_std_weight_f32: MlxArray,
    bias_f32: MlxArray,
}

impl BatchNorm1dInference {
    pub fn load(loader: &SafetensorsLoader, prefix: &str, eps: f32) -> Result<Self, AsrError> {
        let weight = loader
            .load_tensor(&format!("{prefix}.weight"))?
            .astype(Dtype::Float32)?;
        let bias_f32 = loader
            .load_tensor(&format!("{prefix}.bias"))?
            .astype(Dtype::Float32)?;
        let running_mean_f32 = loader
            .load_tensor(&format!("{prefix}.running_mean"))?
            .astype(Dtype::Float32)?;
        let running_var = loader
            .load_tensor(&format!("{prefix}.running_var"))?
            .astype(Dtype::Float32)?;
        let inv_std = running_var.add(&MlxArray::from_f32(eps))?.rsqrt()?;
        let inv_std_weight_f32 = inv_std.mul(&weight)?;
        Ok(Self {
            running_mean_f32,
            inv_std_weight_f32,
            bias_f32,
        })
    }

    pub fn new_identity(dim: i32) -> Result<Self, AsrError> {
        Ok(Self {
            running_mean_f32: MlxArray::zeros(&[dim], Dtype::Float32)?,
            inv_std_weight_f32: MlxArray::ones(&[dim], Dtype::Float32)?,
            bias_f32: MlxArray::zeros(&[dim], Dtype::Float32)?,
        })
    }

    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, AsrError> {
        let dtype = x.dtype();
        let xf = x.astype(Dtype::Float32)?;
        let y = xf
            .sub(&self.running_mean_f32)?
            .mul(&self.inv_std_weight_f32)?
            .add(&self.bias_f32)?;
        if dtype == Dtype::Float32 {
            Ok(y)
        } else {
            Ok(y.astype(dtype)?)
        }
    }
}

/// SwiGLU feed-forward block (`down_proj(silu(gate_proj(x)) * up_proj(x))`),
/// shared by Conformer encoder layers and Transformer decoder layers.
#[derive(Debug, Clone)]
pub struct SwiGluFeedForward {
    pub gate_proj: MaybeQuantizedLinear,
    pub up_proj: MaybeQuantizedLinear,
    pub down_proj: MaybeQuantizedLinear,
}

impl SwiGluFeedForward {
    pub fn load(loader: &SafetensorsLoader, prefix: &str) -> Result<Self, AsrError> {
        Ok(Self {
            gate_proj: loader.load_linear(&format!("{prefix}.gate_proj"))?,
            up_proj: loader.load_linear(&format!("{prefix}.up_proj"))?,
            down_proj: loader.load_linear(&format!("{prefix}.down_proj"))?,
        })
    }

    pub fn new_synthetic(
        hidden_size: i32,
        intermediate_size: i32,
        has_bias: bool,
    ) -> Result<Self, AsrError> {
        Ok(Self {
            gate_proj: MaybeQuantizedLinear::Dense(Linear::new(
                hidden_size,
                intermediate_size,
                has_bias,
            )?),
            up_proj: MaybeQuantizedLinear::Dense(Linear::new(
                hidden_size,
                intermediate_size,
                has_bias,
            )?),
            down_proj: MaybeQuantizedLinear::Dense(Linear::new(
                intermediate_size,
                hidden_size,
                has_bias,
            )?),
        })
    }

    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, AsrError> {
        let gate = ops::silu(&self.gate_proj.forward(x)?)?;
        let up = self.up_proj.forward(x)?;
        Ok(self.down_proj.forward(&gate.mul(&up)?)?)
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

        Ok(Self {
            initial_conv,
            stages,
            linear,
        })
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

/// Conformer RoPE self-attention with QK-RMSNorm (`8Q / 8KV`, `head_dim = 160`).
#[derive(Debug, Clone)]
pub struct ConformerSelfAttention {
    q_proj: MaybeQuantizedLinear,
    k_proj: MaybeQuantizedLinear,
    v_proj: MaybeQuantizedLinear,
    o_proj: MaybeQuantizedLinear,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
    rope_theta: f32,
}

impl ConformerSelfAttention {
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

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            rope_theta: cfg.rope_parameters.rope_theta,
        })
    }

    pub fn new_synthetic(cfg: &EncoderConfig) -> Result<Self, AsrError> {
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

        Ok(Self {
            q_proj: MaybeQuantizedLinear::Dense(Linear::new(h, proj_dim, cfg.attention_bias)?),
            k_proj: MaybeQuantizedLinear::Dense(Linear::new(h, proj_dim, cfg.attention_bias)?),
            v_proj: MaybeQuantizedLinear::Dense(Linear::new(h, proj_dim, cfg.attention_bias)?),
            o_proj: MaybeQuantizedLinear::Dense(Linear::new(
                proj_dim,
                h,
                cfg.attention_output_bias || cfg.attention_bias,
            )?),
            q_norm,
            k_norm,
            num_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            rope_theta: cfg.rope_parameters.rope_theta,
        })
    }

    pub fn forward(&self, x: &MlxArray, attn_mask: Option<&MlxArray>) -> Result<MlxArray, AsrError> {
        let b = x.dim(0);
        let t = x.dim(1);

        let mut q = self
            .q_proj
            .forward(x)?
            .reshape(&[b, t, self.num_heads, self.head_dim])?;
        let mut k = self
            .k_proj
            .forward(x)?
            .reshape(&[b, t, self.num_heads, self.head_dim])?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape(&[b, t, self.num_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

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

/// Conformer convolution module: Pointwise Conv1D + GLU + Depthwise Conv1D + BatchNorm + SiLU + Pointwise Conv1D.
#[derive(Debug, Clone)]
pub struct ConformerConvolution {
    pointwise_conv1: Conv1dLayer,
    depthwise_conv: Conv1dLayer,
    norm: BatchNorm1dInference,
    pointwise_conv2: Conv1dLayer,
}

impl ConformerConvolution {
    pub fn load(
        loader: &SafetensorsLoader,
        cfg: &EncoderConfig,
        prefix: &str,
    ) -> Result<Self, AsrError> {
        let d = cfg.hidden_size as i32;
        let k = cfg.conv_kernel_size as i32;
        let pointwise_conv1 = Conv1dLayer::load(
            loader,
            &format!("{prefix}.pointwise_conv1"),
            2 * d,
            1,
            d,
            1,
            0,
            1,
            1,
        )?;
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
        let pointwise_conv2 = Conv1dLayer::load(
            loader,
            &format!("{prefix}.pointwise_conv2"),
            d,
            1,
            d,
            1,
            0,
            1,
            1,
        )?;
        Ok(Self {
            pointwise_conv1,
            depthwise_conv,
            norm,
            pointwise_conv2,
        })
    }

    pub fn new_synthetic(cfg: &EncoderConfig, dtype: Dtype) -> Result<Self, AsrError> {
        let d = cfg.hidden_size as i32;
        let k = cfg.conv_kernel_size as i32;
        Ok(Self {
            pointwise_conv1: Conv1dLayer::new_synthetic(
                2 * d,
                1,
                d,
                1,
                0,
                1,
                1,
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
            norm: BatchNorm1dInference::new_identity(d)?,
            pointwise_conv2: Conv1dLayer::new_synthetic(
                d,
                1,
                d,
                1,
                0,
                1,
                1,
                cfg.convolution_bias,
                dtype,
            )?,
        })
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
        let h = self.depthwise_conv.forward(&h)?;
        let h = self.norm.forward(&h)?;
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

    pub fn forward(
        &self,
        x: &MlxArray,
        attn_mask: Option<&MlxArray>,
        valid_mask_3d: Option<&MlxArray>,
    ) -> Result<MlxArray, AsrError> {
        // Cast residual scalar to x.dtype() so BF16 activations are never promoted to F32.
        let ff_scale = MlxArray::from_f32(self.ff_residual_scale).astype(x.dtype())?;

        let ff1_out = self
            .feed_forward1
            .forward(&self.norm_feed_forward1.forward(x)?)?;
        let x = x.add(&ff1_out.mul(&ff_scale)?)?;

        let attn_out = self
            .self_attn
            .forward(&self.norm_self_att.forward(&x)?, attn_mask)?;
        let x = x.add(&attn_out)?;

        let conv_out = self
            .conv
            .forward(&self.norm_conv.forward(&x)?, valid_mask_3d)?;
        let x = x.add(&conv_out)?;

        let ff2_out = self
            .feed_forward2
            .forward(&self.norm_feed_forward2.forward(&x)?)?;
        Ok(x.add(&ff2_out.mul(&ff_scale)?)?)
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
}

impl ConformerEncoder {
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
        }
        let out_norm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.out_norm.weight"))?,
            RmsNormConfig::standard(cfg.rms_norm_eps),
        )?;
        Ok(Self {
            subsampler,
            layers,
            out_norm,
        })
    }

    pub fn new_synthetic(cfg: &EncoderConfig, conv_dtype: Dtype) -> Result<Self, AsrError> {
        let subsampler = Subsampler::new_synthetic(cfg, conv_dtype)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            layers.push(ConformerEncoderLayer::new_synthetic(cfg, conv_dtype)?);
        }
        let out_norm = RmsNorm::new(cfg.hidden_size, RmsNormConfig::standard(cfg.rms_norm_eps))?;
        Ok(Self {
            subsampler,
            layers,
            out_norm,
        })
    }

    pub fn input_dtype(&self) -> Dtype {
        self.subsampler.input_dtype()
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
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some((reg, nodes)) = trace
                && let Some(&node_id) = nodes.encoder_layers.get(i)
            {
                reg.inc_node(node_id);
            }
            x = layer.forward(&x, attn_mask.as_ref(), valid_mask_3d.as_ref())?;
            if capture_layers.contains(&i) {
                captured_states.insert(i, x.clone());
            }
            // Periodically materialize the lazy graph every 8 layers to bound peak
            // Metal intermediate memory on 48-layer Conformer chunks without adding
            // per-layer synchronization overhead.
            if (i + 1) % 8 == 0 {
                x.eval()?;
            }
        }

        let hidden = self.out_norm.forward(&x)?;
        Ok(EncoderOutput {
            hidden,
            lengths: sub_lengths,
            attn_mask,
            captured_states,
        })
    }
}
