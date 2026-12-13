use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::ops;
use crate::quant::QuantMode;

/// Dense linear projection `y = x @ weight^T + bias`.
#[derive(Debug, Clone)]
pub struct Linear {
    /// `[out_features, in_features]`
    pub weight: MlxArray,
    /// Optional `[out_features]`
    pub bias: Option<MlxArray>,
}

impl Linear {
    /// Creates a randomly initialized dense `Linear` layer (Xavier-like scale).
    pub fn new(in_features: i32, out_features: i32, has_bias: bool) -> Result<Self, MlxError> {
        let scale = (1.0 / (in_features.max(1) as f32)).sqrt();
        let weight = ops::random_normal(
            &[out_features, in_features],
            Dtype::Float32,
            0.0,
            scale,
            None,
        )?;
        let bias = if has_bias {
            Some(MlxArray::zeros(&[out_features], Dtype::Float32)?)
        } else {
            None
        };
        Ok(Self { weight, bias })
    }

    pub fn from_weights(weight: MlxArray, bias: Option<MlxArray>) -> Self {
        Self { weight, bias }
    }

    pub fn in_features(&self) -> i32 {
        self.weight.dim(1)
    }

    pub fn out_features(&self) -> i32 {
        self.weight.dim(0)
    }

    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let x_dtype = x.dtype();
        let wt = if self.weight.dtype() == x_dtype {
            self.weight.transpose()?
        } else {
            self.weight.astype(x_dtype)?.transpose()?
        };
        match &self.bias {
            Some(b) => {
                if b.dtype() == x_dtype {
                    ops::addmm(b, x, &wt, 1.0, 1.0)
                } else {
                    let b_cast = b.astype(x_dtype)?;
                    ops::addmm(&b_cast, x, &wt, 1.0, 1.0)
                }
            }
            None => x.matmul(&wt),
        }
    }

    /// Concatenates multiple dense [`Linear`] layers sharing the same `in_features`
    /// along `axis=0` (out_features) into a single fused projection (e.g. QKV or Gate+Up).
    pub fn concat_out_features(layers: &[&Linear]) -> Result<Self, MlxError> {
        if layers.is_empty() {
            return Err(MlxError::InvalidArg(
                "Linear::concat_out_features requires at least one layer".into(),
            ));
        }
        let in_feat = layers[0].in_features();
        let has_bias = layers[0].bias.is_some();
        for (i, l) in layers.iter().enumerate() {
            if l.in_features() != in_feat {
                return Err(MlxError::ShapeMismatch(format!(
                    "Linear::concat_out_features layer {i} in_features ({}) != {in_feat}",
                    l.in_features()
                )));
            }
            if l.bias.is_some() != has_bias {
                return Err(MlxError::InvalidArg(
                    "Linear::concat_out_features requires uniform bias presence".into(),
                ));
            }
        }
        let ws: Vec<&MlxArray> = layers.iter().map(|l| &l.weight).collect();
        let weight = ops::concatenate(&ws, 0)?;
        let bias = if has_bias {
            let bs: Vec<&MlxArray> = layers.iter().map(|l| l.bias.as_ref().unwrap()).collect();
            Some(ops::concatenate(&bs, 0)?)
        } else {
            None
        };
        Ok(Self { weight, bias })
    }

    /// Quantizes this dense linear layer in-place into a [`QuantizedLinear`].
    pub fn quantize(
        &self,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
    ) -> Result<QuantizedLinear, MlxError> {
        self.quantize_with_global_scale(group_size, bits, mode, None)
    }

    /// Quantizes this dense linear layer into a [`QuantizedLinear`] with an
    /// optional `global_scale` (float32 scalar, valid only for [`QuantMode::Nvfp4`]).
    pub fn quantize_with_global_scale(
        &self,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
        global_scale: Option<MlxArray>,
    ) -> Result<QuantizedLinear, MlxError> {
        let gs_opt = if mode == QuantMode::Nvfp4 {
            global_scale
        } else {
            None
        };
        let (w_q, scales, biases) = ops::quantize_with_global_scale(
            &self.weight,
            Some(group_size),
            Some(bits),
            mode.as_str(),
            gs_opt.as_ref(),
        )?;
        Ok(QuantizedLinear {
            weight: w_q,
            scales,
            biases,
            bias: self.bias.clone(),
            global_scale: gs_opt,
            group_size,
            bits,
            mode,
        })
    }
}

/// NVFP4 tensor-level scale normalization divisor (`F8E4M3_MAX * F4E2M1_MAX = 448.0 * 6.0`).
const NVFP4_GLOBAL_SCALE_DIVISOR: f32 = 2688.0;

/// Quantized linear projection backed by MLX `quantized_matmul`
/// (affine / mxfp4 / nvfp4 / mxfp8).
#[derive(Debug, Clone)]
pub struct QuantizedLinear {
    pub weight: MlxArray,
    pub scales: MlxArray,
    pub biases: Option<MlxArray>,
    pub bias: Option<MlxArray>,
    /// Optional float32 scalar tensor scale for [`QuantMode::Nvfp4`].
    /// Native `mlx::core::quantized_matmul` does not accept `global_scale`,
    /// so [`Self::forward`] applies `global_scale / 2688.0` scaling in Rust.
    pub global_scale: Option<MlxArray>,
    pub group_size: i32,
    pub bits: i32,
    pub mode: QuantMode,
}

impl QuantizedLinear {
    pub fn from_parts(
        weight: MlxArray,
        scales: MlxArray,
        biases: Option<MlxArray>,
        bias: Option<MlxArray>,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
    ) -> Self {
        Self::from_parts_with_global_scale(
            weight, scales, biases, bias, None, group_size, bits, mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts_with_global_scale(
        weight: MlxArray,
        scales: MlxArray,
        biases: Option<MlxArray>,
        bias: Option<MlxArray>,
        global_scale: Option<MlxArray>,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
    ) -> Self {
        let global_scale = if mode == QuantMode::Nvfp4 {
            global_scale
        } else {
            None
        };
        Self {
            weight,
            scales,
            biases,
            bias,
            global_scale,
            group_size,
            bits,
            mode,
        }
    }

    pub fn with_global_scale(mut self, global_scale: Option<MlxArray>) -> Self {
        self.global_scale = if self.mode == QuantMode::Nvfp4 {
            global_scale
        } else {
            None
        };
        self
    }

    pub fn out_features(&self) -> i32 {
        self.weight.dim(0)
    }

    pub fn in_features(&self) -> i32 {
        self.scales.dim(1) * self.group_size
    }

    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let raw_out = ops::quantized_matmul(
            x,
            &self.weight,
            &self.scales,
            self.biases.as_ref(),
            true,
            Some(self.group_size),
            Some(self.bits),
            self.mode.as_str(),
        )?;
        // Native `mlx::core::quantized_matmul` in MLX v0.32.5 has no `global_scale`
        // parameter; apply NVFP4 output scaling `global_scale / 2688.0` here.
        let out = if self.mode == QuantMode::Nvfp4 {
            if let Some(gs) = &self.global_scale {
                let scale = gs
                    .astype(Dtype::Float32)?
                    .div(&MlxArray::from_f32(NVFP4_GLOBAL_SCALE_DIVISOR))?;
                let out_dtype = raw_out.dtype();
                if out_dtype == Dtype::Float32 {
                    raw_out.mul(&scale)?
                } else {
                    raw_out
                        .astype(Dtype::Float32)?
                        .mul(&scale)?
                        .astype(out_dtype)?
                }
            } else {
                raw_out
            }
        } else {
            raw_out
        };
        match &self.bias {
            Some(b) => {
                if b.dtype() == out.dtype() {
                    out.add(b)
                } else {
                    let b_cast = b.astype(out.dtype())?;
                    out.add(&b_cast)
                }
            }
            None => Ok(out),
        }
    }

    /// Concatenates multiple [`QuantizedLinear`] layers sharing the same quantization
    /// config and `in_features` along `axis=0` (out_features).
    pub fn concat_out_features(layers: &[&QuantizedLinear]) -> Result<Self, MlxError> {
        if layers.is_empty() {
            return Err(MlxError::InvalidArg(
                "QuantizedLinear::concat_out_features requires at least one layer".into(),
            ));
        }
        let first = layers[0];
        let has_biases = first.biases.is_some();
        let has_bias = first.bias.is_some();
        for (i, l) in layers.iter().enumerate() {
            if l.group_size != first.group_size
                || l.bits != first.bits
                || l.mode != first.mode
                || l.in_features() != first.in_features()
                || l.biases.is_some() != has_biases
                || l.bias.is_some() != has_bias
                || l.global_scale.is_some()
            {
                return Err(MlxError::InvalidArg(format!(
                    "QuantizedLinear::concat_out_features incompatible layer {i}"
                )));
            }
        }
        let ws: Vec<&MlxArray> = layers.iter().map(|l| &l.weight).collect();
        let ss: Vec<&MlxArray> = layers.iter().map(|l| &l.scales).collect();
        let weight = ops::concatenate(&ws, 0)?;
        let scales = ops::concatenate(&ss, 0)?;
        let biases = if has_biases {
            let bs: Vec<&MlxArray> = layers.iter().map(|l| l.biases.as_ref().unwrap()).collect();
            Some(ops::concatenate(&bs, 0)?)
        } else {
            None
        };
        let bias = if has_bias {
            let bs: Vec<&MlxArray> = layers.iter().map(|l| l.bias.as_ref().unwrap()).collect();
            Some(ops::concatenate(&bs, 0)?)
        } else {
            None
        };
        Ok(Self {
            weight,
            scales,
            biases,
            bias,
            global_scale: None,
            group_size: first.group_size,
            bits: first.bits,
            mode: first.mode,
        })
    }

    /// Dequantizes the packed weight matrix back into a dense float tensor.
    pub fn dequantize(&self, dtype: Option<Dtype>) -> Result<MlxArray, MlxError> {
        let gs = if self.mode == QuantMode::Nvfp4 {
            self.global_scale.as_ref()
        } else {
            None
        };
        ops::dequantize_with_global_scale(
            &self.weight,
            &self.scales,
            self.biases.as_ref(),
            Some(self.group_size),
            Some(self.bits),
            self.mode.as_str(),
            gs,
            dtype,
        )
    }
}

/// Polymorphic linear layer wrapping either dense [`Linear`] or [`QuantizedLinear`].
#[derive(Debug, Clone)]
pub enum MaybeQuantizedLinear {
    Dense(Linear),
    Quantized(QuantizedLinear),
}

impl MaybeQuantizedLinear {
    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        match self {
            Self::Dense(l) => l.forward(x),
            Self::Quantized(ql) => ql.forward(x),
        }
    }

    pub fn is_quantized(&self) -> bool {
        matches!(self, Self::Quantized(_))
    }

    pub fn in_features(&self) -> i32 {
        match self {
            Self::Dense(l) => l.in_features(),
            Self::Quantized(ql) => ql.in_features(),
        }
    }

    pub fn out_features(&self) -> i32 {
        match self {
            Self::Dense(l) => l.out_features(),
            Self::Quantized(ql) => ql.out_features(),
        }
    }

    /// Concatenates homogeneous dense or quantized layers along `axis=0` (out_features).
    pub fn concat_out_features(layers: &[&MaybeQuantizedLinear]) -> Result<Self, MlxError> {
        if layers.is_empty() {
            return Err(MlxError::InvalidArg(
                "MaybeQuantizedLinear::concat_out_features requires at least one layer".into(),
            ));
        }
        match layers[0] {
            Self::Dense(_) => {
                let mut dense = Vec::with_capacity(layers.len());
                for l in layers {
                    match l {
                        Self::Dense(d) => dense.push(d),
                        Self::Quantized(_) => {
                            return Err(MlxError::InvalidArg(
                                "cannot concat mixed Dense and Quantized linear layers".into(),
                            ));
                        }
                    }
                }
                Ok(Self::Dense(Linear::concat_out_features(&dense)?))
            }
            Self::Quantized(_) => {
                let mut quant = Vec::with_capacity(layers.len());
                for l in layers {
                    match l {
                        Self::Quantized(q) => quant.push(q),
                        Self::Dense(_) => {
                            return Err(MlxError::InvalidArg(
                                "cannot concat mixed Dense and Quantized linear layers".into(),
                            ));
                        }
                    }
                }
                Ok(Self::Quantized(QuantizedLinear::concat_out_features(&quant)?))
            }
        }
    }
}

/// Dense token embedding table `[vocab_size, hidden_size]`.
#[derive(Debug, Clone)]
pub struct Embedding {
    pub weight: MlxArray,
}

impl Embedding {
    pub fn from_weight(weight: MlxArray) -> Self {
        Self { weight }
    }

    pub fn forward(&self, indices: &MlxArray) -> Result<MlxArray, MlxError> {
        ops::take_axis(&self.weight, indices, 0)
    }

    /// Projects `x` against `weight^T` (used for tied `lm_head` embeddings).
    pub fn as_linear(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        if self.weight.dtype() == x.dtype() {
            x.matmul(&self.weight.transpose()?)
        } else {
            let w = self.weight.astype(x.dtype())?;
            x.matmul(&w.transpose()?)
        }
    }
}

/// Quantized token embedding table (e.g. `cohere-transcribe-2.0-8bit` `embed_tokens`).
#[derive(Debug, Clone)]
pub struct QuantizedEmbedding {
    pub weight: MlxArray,
    pub scales: MlxArray,
    pub biases: Option<MlxArray>,
    pub group_size: i32,
    pub bits: i32,
    pub mode: QuantMode,
}

impl QuantizedEmbedding {
    pub fn from_parts(
        weight: MlxArray,
        scales: MlxArray,
        biases: Option<MlxArray>,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
    ) -> Self {
        Self {
            weight,
            scales,
            biases,
            group_size,
            bits,
            mode,
        }
    }

    pub fn forward(&self, indices: &MlxArray) -> Result<MlxArray, MlxError> {
        let w_sel = ops::take_axis(&self.weight, indices, 0)?;
        let s_sel = ops::take_axis(&self.scales, indices, 0)?;
        let b_sel = match &self.biases {
            Some(b) => Some(ops::take_axis(b, indices, 0)?),
            None => None,
        };
        ops::dequantize(
            &w_sel,
            &s_sel,
            b_sel.as_ref(),
            Some(self.group_size),
            Some(self.bits),
            self.mode.as_str(),
            None,
        )
    }

    /// Projects `x` using `quantized_matmul` against the tied quantized embedding table.
    pub fn as_linear(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        ops::quantized_matmul(
            x,
            &self.weight,
            &self.scales,
            self.biases.as_ref(),
            true,
            Some(self.group_size),
            Some(self.bits),
            self.mode.as_str(),
        )
    }
}

/// Polymorphic token embedding table supporting dense or quantized weights.
#[derive(Debug, Clone)]
pub enum MaybeQuantizedEmbedding {
    Dense(Embedding),
    Quantized(QuantizedEmbedding),
}

impl MaybeQuantizedEmbedding {
    pub fn forward(&self, indices: &MlxArray) -> Result<MlxArray, MlxError> {
        match self {
            Self::Dense(e) => e.forward(indices),
            Self::Quantized(qe) => qe.forward(indices),
        }
    }

    pub fn as_linear(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        match self {
            Self::Dense(e) => e.as_linear(x),
            Self::Quantized(qe) => qe.as_linear(x),
        }
    }
}
