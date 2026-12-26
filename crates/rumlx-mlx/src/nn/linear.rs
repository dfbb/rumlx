use crate::array::{Dtype, MlxArray, QuantMode, eval};
use crate::error::MlxError;
use crate::gguf::{GgufEmbedding, GgufLinear};
use crate::kernels::verify_qmm::{
    DenseLinearView, LinearProject, QuantLinearView, grouped_linear_forward,
    quantized_linear_forward_dispatched, swiglu_mlp_forward_dispatched,
};
use crate::ops;
use crate::oqh::{OqhLinear, TrellisLinear};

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

/// Quantized linear projection backed by MLX `quantized_matmul` and automatic
/// verify-shape / M5 NAX kernel dispatch (`msg` / `sg8` / `row_exact_qmv` /
/// `nax_skinny_qmm` / `oq_a8_nax`).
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
        quantized_linear_forward_dispatched(self, x)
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

    /// Attempts to fuse 2 or more homogeneous unbiased `QuantMode::Affine` quantized
    /// linear projections sharing `(in_features, bits, group_size, weight/scales/biases dtypes)`
    /// by concatenating `(weight, scales, biases)` along `axis=0`, evaluating the fused buffer
    /// once at load time, and returning `(fused, zero_copy_views, out_dims)`.
    ///
    /// Returns `Ok(None)` if any layer is Dense, biased, non-Affine, or heterogeneous
    /// (preserving carrier-safe fallback for mixed carriers like GGUF BF16 indexers).
    #[allow(clippy::type_complexity)]
    pub fn try_concat_homogeneous(
        layers: &[&MaybeQuantizedLinear],
    ) -> Result<Option<(Self, Vec<Self>, Vec<i32>)>, MlxError> {
        if layers.len() < 2 {
            return Ok(None);
        }
        let MaybeQuantizedLinear::Quantized(first) = layers[0] else {
            return Ok(None);
        };
        if first.mode != QuantMode::Affine
            || first.global_scale.is_some()
            || first.bias.is_some()
        {
            return Ok(None);
        }
        let Some(first_biases) = first.biases.as_ref() else {
            return Ok(None);
        };
        let in_feat = first.in_features();
        let w_dt = first.weight.dtype();
        let s_dt = first.scales.dtype();
        let b_dt = first_biases.dtype();

        let mut qls: Vec<&QuantizedLinear> = Vec::with_capacity(layers.len());
        let mut dims: Vec<i32> = Vec::with_capacity(layers.len());
        for layer in layers {
            let MaybeQuantizedLinear::Quantized(ql) = layer else {
                return Ok(None);
            };
            let Some(bi) = ql.biases.as_ref() else {
                return Ok(None);
            };
            if ql.mode != QuantMode::Affine
                || ql.global_scale.is_some()
                || ql.bias.is_some()
                || ql.bits != first.bits
                || ql.group_size != first.group_size
                || ql.in_features() != in_feat
                || ql.weight.dtype() != w_dt
                || ql.scales.dtype() != s_dt
                || bi.dtype() != b_dt
            {
                return Ok(None);
            }
            qls.push(ql);
            dims.push(ql.out_features());
        }

        let ws: Vec<&MlxArray> = qls.iter().map(|l| &l.weight).collect();
        let ss: Vec<&MlxArray> = qls.iter().map(|l| &l.scales).collect();
        let bs: Vec<&MlxArray> = qls.iter().map(|l| l.biases.as_ref().unwrap()).collect();
        let weight = ops::concatenate(&ws, 0)?;
        let scales = ops::concatenate(&ss, 0)?;
        let biases = ops::concatenate(&bs, 0)?;
        crate::array::eval(&[&weight, &scales, &biases])?;

        let mut views = Vec::with_capacity(qls.len());
        let mut off = 0i32;
        for &n in &dims {
            let w_v = weight.slice_axis(0, off, off + n)?;
            let s_v = scales.slice_axis(0, off, off + n)?;
            let b_v = biases.slice_axis(0, off, off + n)?;
            views.push(Self {
                weight: w_v,
                scales: s_v,
                biases: Some(b_v),
                bias: None,
                global_scale: None,
                group_size: first.group_size,
                bits: first.bits,
                mode: QuantMode::Affine,
            });
            off += n;
        }

        let fused = Self {
            weight,
            scales,
            biases: Some(biases),
            bias: None,
            global_scale: None,
            group_size: first.group_size,
            bits: first.bits,
            mode: QuantMode::Affine,
        };
        Ok(Some((fused, views, dims)))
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

/// Polymorphic linear layer wrapping dense [`Linear`], MLX [`QuantizedLinear`],
/// on-the-fly GGUF `MDGG0001` [`GgufLinear`], `oQh v1` [`OqhLinear`], or
/// `oQh v2` FITQ 16x16 [`TrellisLinear`].
#[derive(Debug, Clone)]
pub enum MaybeQuantizedLinear {
    Dense(Linear),
    Quantized(QuantizedLinear),
    Gguf(GgufLinear),
    Oqh(OqhLinear),
    Trellis(TrellisLinear),
}

impl MaybeQuantizedLinear {
    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        match self {
            Self::Dense(l) => l.forward(x),
            Self::Quantized(ql) => ql.forward(x),
            Self::Gguf(gl) => gl.forward(x),
            Self::Oqh(ol) => ol.forward(x),
            Self::Trellis(tl) => tl.forward(x),
        }
    }

    /// Projects `x` through multiple linear layers sharing the same input,
    /// fusing compatible quantized subsets into a single Metal launch
    /// (`row_exact_qmv` or `vk_group_sg8`) while safely handling mixed carriers
    /// (e.g. Dense + Quantized + Gguf + Oqh + Trellis or heterogeneous bit-widths / group sizes).
    pub fn grouped_forward(
        layers: &[&MaybeQuantizedLinear],
        x: &MlxArray,
    ) -> Result<Vec<MlxArray>, MlxError> {
        let dyn_layers: Vec<&dyn LinearProject> =
            layers.iter().map(|&l| l as &dyn LinearProject).collect();
        grouped_linear_forward(&dyn_layers, x)
    }

    /// Computes fused SwiGLU `silu(gate(x)) * up(x)` using single-launch
    /// `vk_swiglu_sg8` in `VerifyFast` (`M in 4..=8`) when compatible, or
    /// `grouped_forward` + `fused_swiglu` otherwise.
    pub fn swiglu_mlp_forward(
        gate: &MaybeQuantizedLinear,
        up: &MaybeQuantizedLinear,
        x: &MlxArray,
    ) -> Result<MlxArray, MlxError> {
        swiglu_mlp_forward_dispatched(gate, up, x)
    }

    pub fn is_quantized(&self) -> bool {
        matches!(
            self,
            Self::Quantized(_) | Self::Gguf(_) | Self::Oqh(_) | Self::Trellis(_)
        )
    }

    pub fn in_features(&self) -> i32 {
        match self {
            Self::Dense(l) => l.in_features(),
            Self::Quantized(ql) => ql.in_features(),
            Self::Gguf(gl) => gl.in_features(),
            Self::Oqh(ol) => ol.in_features(),
            Self::Trellis(tl) => tl.in_features(),
        }
    }

    pub fn out_features(&self) -> i32 {
        match self {
            Self::Dense(l) => l.out_features(),
            Self::Quantized(ql) => ql.out_features(),
            Self::Gguf(gl) => gl.out_features(),
            Self::Oqh(ol) => ol.out_features(),
            Self::Trellis(tl) => tl.out_features(),
        }
    }

    /// Collects all underlying MLX weight/scale/bias arrays for batched load-time `eval()`.
    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        match self {
            Self::Dense(l) => {
                out.push(&l.weight);
                if let Some(b) = &l.bias {
                    out.push(b);
                }
            }
            Self::Quantized(ql) => {
                out.push(&ql.weight);
                out.push(&ql.scales);
                if let Some(b) = &ql.biases {
                    out.push(b);
                }
                if let Some(gs) = &ql.global_scale {
                    out.push(gs);
                }
                if let Some(b) = &ql.bias {
                    out.push(b);
                }
            }
            Self::Gguf(gl) => gl.collect_eval_arrays(out),
            Self::Oqh(ol) => ol.collect_eval_arrays(out),
            Self::Trellis(tl) => tl.collect_eval_arrays(out),
        }
    }

    /// Evaluates all underlying MLX weight/scale/bias arrays.
    pub fn eval_weights(&self) -> Result<(), MlxError> {
        let mut refs = Vec::with_capacity(8);
        self.collect_eval_arrays(&mut refs);
        eval(&refs)
    }

    /// Returns the preferred activation dtype for this linear carrier.
    pub fn activation_dtype(&self) -> Dtype {
        match self {
            Self::Dense(l) => l.weight.dtype(),
            Self::Quantized(ql) => ql.scales.dtype(),
            Self::Gguf(gl) => gl.activation_dtype(),
            Self::Oqh(ol) => ol.activation_dtype(),
            Self::Trellis(tl) => tl.activation_dtype(),
        }
    }

    /// Concatenates homogeneous dense, quantized, GGUF, oQh v1, or Trellis layers along `axis=0` (out_features).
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
                        _ => {
                            return Err(MlxError::InvalidArg(
                                "cannot concat mixed Dense and non-Dense linear layers".into(),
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
                        _ => {
                            return Err(MlxError::InvalidArg(
                                "cannot concat mixed Quantized and non-Quantized linear layers"
                                    .into(),
                            ));
                        }
                    }
                }
                Ok(Self::Quantized(QuantizedLinear::concat_out_features(&quant)?))
            }
            Self::Gguf(_) => {
                let mut gguf = Vec::with_capacity(layers.len());
                for l in layers {
                    match l {
                        Self::Gguf(g) => gguf.push(g),
                        _ => {
                            return Err(MlxError::InvalidArg(
                                "cannot concat mixed GGUF and non-GGUF linear layers".into(),
                            ));
                        }
                    }
                }
                Ok(Self::Gguf(GgufLinear::concat_out_features(&gguf)?))
            }
            Self::Oqh(_) => {
                let mut oqh = Vec::with_capacity(layers.len());
                for l in layers {
                    match l {
                        Self::Oqh(o) => oqh.push(o),
                        _ => {
                            return Err(MlxError::InvalidArg(
                                "cannot concat mixed Oqh and non-Oqh linear layers".into(),
                            ));
                        }
                    }
                }
                Ok(Self::Oqh(OqhLinear::concat_out_features(&oqh)?))
            }
            Self::Trellis(_) => {
                let mut trellis = Vec::with_capacity(layers.len());
                for l in layers {
                    match l {
                        Self::Trellis(t) => trellis.push(t),
                        _ => {
                            return Err(MlxError::InvalidArg(
                                "cannot concat mixed Trellis and non-Trellis linear layers".into(),
                            ));
                        }
                    }
                }
                Ok(Self::Trellis(TrellisLinear::concat_out_features(&trellis)?))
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

/// Quantized token embedding table (e.g. `cohere-transcribe-2.0-8bit` or NVFP4 `embed_tokens`).
#[derive(Debug, Clone)]
pub struct QuantizedEmbedding {
    pub weight: MlxArray,
    pub scales: MlxArray,
    pub biases: Option<MlxArray>,
    /// Optional float32 scalar tensor scale for [`QuantMode::Nvfp4`].
    pub global_scale: Option<MlxArray>,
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
        Self::from_parts_with_global_scale(weight, scales, biases, None, group_size, bits, mode)
    }

    pub fn from_parts_with_global_scale(
        weight: MlxArray,
        scales: MlxArray,
        biases: Option<MlxArray>,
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

    pub fn forward(&self, indices: &MlxArray) -> Result<MlxArray, MlxError> {
        let w_sel = ops::take_axis(&self.weight, indices, 0)?;
        let s_sel = ops::take_axis(&self.scales, indices, 0)?;
        let b_sel = match &self.biases {
            Some(b) => Some(ops::take_axis(b, indices, 0)?),
            None => None,
        };
        let gs = if self.mode == QuantMode::Nvfp4 {
            self.global_scale.as_ref()
        } else {
            None
        };
        ops::dequantize_with_global_scale(
            &w_sel,
            &s_sel,
            b_sel.as_ref(),
            Some(self.group_size),
            Some(self.bits),
            self.mode.as_str(),
            gs,
            None,
        )
    }

    /// Projects `x` against the tied quantized embedding table via
    /// [`quantized_linear_forward_dispatched`], hitting verify/NAX fast kernels
    /// (`msg`/`sg8`/`row_exact_qmv`/`nax_skinny_qmm`/`oq_a8_nax`) and preserving
    /// NVFP4 `global_scale / 2688.0` normalization.
    pub fn as_linear(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let ql = QuantizedLinear::from_parts_with_global_scale(
            self.weight.clone(),
            self.scales.clone(),
            self.biases.clone(),
            None,
            self.global_scale.clone(),
            self.group_size,
            self.bits,
            self.mode,
        );
        quantized_linear_forward_dispatched(&ql, x)
    }
}

impl<'a> From<&'a QuantizedLinear> for QuantLinearView<'a> {
    #[inline]
    fn from(ql: &'a QuantizedLinear) -> Self {
        Self {
            weight: &ql.weight,
            scales: &ql.scales,
            biases: ql.biases.as_ref(),
            bias: ql.bias.as_ref(),
            global_scale: ql.global_scale.as_ref(),
            group_size: ql.group_size,
            bits: ql.bits,
            mode: ql.mode,
        }
    }
}

impl<'a> From<&'a Linear> for DenseLinearView<'a> {
    #[inline]
    fn from(lin: &'a Linear) -> Self {
        Self {
            weight: &lin.weight,
            bias: lin.bias.as_ref(),
        }
    }
}

impl LinearProject for Linear {
    fn as_quant_view(&self) -> Option<QuantLinearView<'_>> {
        None
    }

    fn as_dense_view(&self) -> Option<DenseLinearView<'_>> {
        Some(self.into())
    }

    fn project(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        self.forward(x)
    }
}

impl LinearProject for QuantizedLinear {
    fn as_quant_view(&self) -> Option<QuantLinearView<'_>> {
        Some(self.into())
    }

    fn project(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        self.forward(x)
    }
}

impl LinearProject for GgufLinear {
    fn as_quant_view(&self) -> Option<QuantLinearView<'_>> {
        None
    }

    fn project(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        self.forward(x)
    }
}

impl LinearProject for OqhLinear {
    fn as_quant_view(&self) -> Option<QuantLinearView<'_>> {
        None
    }

    fn project(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        self.forward(x)
    }
}

impl LinearProject for TrellisLinear {
    fn as_quant_view(&self) -> Option<QuantLinearView<'_>> {
        None
    }

    fn project(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        self.forward(x)
    }
}

impl LinearProject for MaybeQuantizedLinear {
    fn as_quant_view(&self) -> Option<QuantLinearView<'_>> {
        match self {
            Self::Quantized(ql) => Some(ql.into()),
            _ => None,
        }
    }

    fn as_dense_view(&self) -> Option<DenseLinearView<'_>> {
        match self {
            Self::Dense(lin) => Some(lin.into()),
            _ => None,
        }
    }

    fn project(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        self.forward(x)
    }
}

/// Polymorphic token embedding table supporting dense, MLX-quantized, or native
/// GGUF `RawEmbedRows` ([`GgufEmbedding`]) weights.
#[derive(Debug, Clone)]
pub enum MaybeQuantizedEmbedding {
    Dense(Embedding),
    Quantized(QuantizedEmbedding),
    Gguf(GgufEmbedding),
}

impl MaybeQuantizedEmbedding {
    pub fn forward(&self, indices: &MlxArray) -> Result<MlxArray, MlxError> {
        match self {
            Self::Dense(e) => e.forward(indices),
            Self::Quantized(qe) => qe.forward(indices),
            Self::Gguf(ge) => ge.forward(indices),
        }
    }

    pub fn as_linear(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        match self {
            Self::Dense(e) => e.as_linear(x),
            Self::Quantized(qe) => qe.as_linear(x),
            Self::Gguf(ge) => ge.as_linear(x),
        }
    }

    /// Collects all underlying MLX weight/scale/raw arrays for batched load-time `eval()`.
    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        match self {
            Self::Dense(e) => out.push(&e.weight),
            Self::Quantized(qe) => {
                out.push(&qe.weight);
                out.push(&qe.scales);
                if let Some(b) = &qe.biases {
                    out.push(b);
                }
                if let Some(gs) = &qe.global_scale {
                    out.push(gs);
                }
            }
            Self::Gguf(ge) => ge.collect_eval_arrays(out),
        }
    }

    /// Evaluates all underlying MLX arrays for this embedding table.
    pub fn eval_weights(&self) -> Result<(), MlxError> {
        let mut refs = Vec::with_capacity(5);
        self.collect_eval_arrays(&mut refs);
        eval(&refs)
    }

    /// Returns the activation dtype produced by [`Self::forward`].
    pub fn activation_dtype(&self) -> Dtype {
        match self {
            Self::Dense(e) => e.weight.dtype(),
            Self::Quantized(qe) => qe.scales.dtype(),
            Self::Gguf(ge) => ge.activation_dtype(),
        }
    }
}
