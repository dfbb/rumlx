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
        let w = self.weight.astype(x.dtype())?;
        let wt = w.transpose()?;
        let out = x.matmul(&wt)?;
        match &self.bias {
            Some(b) => {
                let b_cast = b.astype(out.dtype())?;
                out.add(&b_cast)
            }
            None => Ok(out),
        }
    }

    /// Quantizes this dense linear layer in-place into a [`QuantizedLinear`].
    pub fn quantize(
        &self,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
    ) -> Result<QuantizedLinear, MlxError> {
        let (w_q, scales, biases) =
            ops::quantize(&self.weight, Some(group_size), Some(bits), mode.as_str())?;
        Ok(QuantizedLinear {
            weight: w_q,
            scales,
            biases,
            bias: self.bias.clone(),
            group_size,
            bits,
            mode,
        })
    }
}

/// Quantized linear projection backed by MLX `quantized_matmul` (4/6/8-bit affine or mxfp4).
#[derive(Debug, Clone)]
pub struct QuantizedLinear {
    pub weight: MlxArray,
    pub scales: MlxArray,
    pub biases: Option<MlxArray>,
    pub bias: Option<MlxArray>,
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
        Self {
            weight,
            scales,
            biases,
            bias,
            group_size,
            bits,
            mode,
        }
    }

    pub fn out_features(&self) -> i32 {
        self.weight.dim(0)
    }

    pub fn in_features(&self) -> i32 {
        self.scales.dim(1) * self.group_size
    }

    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let out = ops::quantized_matmul(
            x,
            &self.weight,
            &self.scales,
            self.biases.as_ref(),
            true,
            Some(self.group_size),
            Some(self.bits),
            self.mode.as_str(),
        )?;
        match &self.bias {
            Some(b) => {
                let b_cast = b.astype(out.dtype())?;
                out.add(&b_cast)
            }
            None => Ok(out),
        }
    }

    /// Dequantizes the packed weight matrix back into a dense float tensor.
    pub fn dequantize(&self, dtype: Option<Dtype>) -> Result<MlxArray, MlxError> {
        ops::dequantize(
            &self.weight,
            &self.scales,
            self.biases.as_ref(),
            Some(self.group_size),
            Some(self.bits),
            self.mode.as_str(),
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
        let w = self.weight.astype(x.dtype())?;
        x.matmul(&w.transpose()?)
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
