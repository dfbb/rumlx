use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::fast;
use crate::ops;

/// Configuration for [`RmsNorm`].
///
/// Explicitly separates model-specific parameterization conventions:
/// - **Qwen4**: `zero_centered_unshifted: true` (raw weights are zero-centered `w`,
///   folded once at load time into `1.0 + w`), optional `group_size` for 4-branch
///   `hc_norm` and PLE grouped norms.
/// - **Fish Drama 3**: `zero_centered_unshifted: false, compute_f32: true`
///   (weights are already pre-shifted `1 + w` in F32; must NOT add `+1` again).
/// - **Standard / Cohere / Qwen-Image**: `zero_centered_unshifted: false,
///   group_size: None, compute_f32: false`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RmsNormConfig {
    pub eps: f32,
    pub zero_centered_unshifted: bool,
    pub group_size: Option<usize>,
    pub compute_f32: bool,
}

impl RmsNormConfig {
    pub const fn standard(eps: f32) -> Self {
        Self {
            eps,
            zero_centered_unshifted: false,
            group_size: None,
            compute_f32: false,
        }
    }

    pub const fn qwen4(eps: f32, group_size: Option<usize>) -> Self {
        Self {
            eps,
            zero_centered_unshifted: true,
            group_size,
            compute_f32: false,
        }
    }

    pub const fn fish_drama3_f32(eps: f32) -> Self {
        Self {
            eps,
            zero_centered_unshifted: false,
            group_size: None,
            compute_f32: true,
        }
    }
}

/// Parameterized RMSNorm supporting zero-centered folding, grouped normalization,
/// and forced Float32 computation.
#[derive(Debug, Clone)]
pub struct RmsNorm {
    /// Always stores the **effective multiplicative scale** after optional `+1` folding.
    pub weight: MlxArray,
    pub config: RmsNormConfig,
}

impl RmsNorm {
    /// Creates an identity-initialized `RmsNorm` (effective scale = 1.0).
    pub fn new(dim: usize, cfg: RmsNormConfig) -> Result<Self, MlxError> {
        if let Some(g) = cfg.group_size
            && (g == 0 || !dim.is_multiple_of(g))
        {
            return Err(MlxError::InvalidArg(format!(
                "RmsNorm dim ({dim}) must be divisible by positive group_size ({g})"
            )));
        }
        let weight = MlxArray::ones(&[dim as i32], Dtype::Float32)?;
        Ok(Self {
            weight,
            config: cfg,
        })
    }

    /// Constructs `RmsNorm` from a checkpoint weight tensor.
    ///
    /// Folds `1.0 + weight` **ONLY** when `cfg.zero_centered_unshifted == true`.
    /// When `cfg.zero_centered_unshifted == false`, the weight is preserved verbatim.
    pub fn from_weight(weight: MlxArray, cfg: RmsNormConfig) -> Result<Self, MlxError> {
        let shape = weight.shape();
        if shape.len() != 1 {
            return Err(MlxError::ShapeMismatch(format!(
                "RmsNorm weight must be 1D, got shape {shape:?}"
            )));
        }
        let dim = shape[0] as usize;
        if let Some(g) = cfg.group_size
            && (g == 0 || !dim.is_multiple_of(g))
        {
            return Err(MlxError::InvalidArg(format!(
                "RmsNorm dim ({dim}) must be divisible by positive group_size ({g})"
            )));
        }

        let effective_weight = if cfg.zero_centered_unshifted {
            let orig_dtype = weight.dtype();
            let shifted = weight
                .astype(Dtype::Float32)?
                .add(&MlxArray::from_f32(1.0))?;
            if cfg.compute_f32 {
                shifted
            } else {
                shifted.astype(orig_dtype)?
            }
        } else if cfg.compute_f32 {
            weight.astype(Dtype::Float32)?
        } else {
            weight
        };

        Ok(Self {
            weight: effective_weight,
            config: cfg,
        })
    }

    /// Applies RMS normalization (per-vector or per-group) and multiplicative scaling.
    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let input_dtype = x.dtype();
        match self.config.group_size {
            None => {
                if self.config.compute_f32 {
                    let x_f32 = if input_dtype == Dtype::Float32 {
                        x.clone()
                    } else {
                        x.astype(Dtype::Float32)?
                    };
                    let w_f32 = if self.weight.dtype() == Dtype::Float32 {
                        self.weight.clone()
                    } else {
                        self.weight.astype(Dtype::Float32)?
                    };
                    let y = fast::rms_norm(&x_f32, Some(&w_f32), self.config.eps)?;
                    if input_dtype == Dtype::Float32 {
                        Ok(y)
                    } else {
                        y.astype(input_dtype)
                    }
                } else if self.weight.dtype() == input_dtype {
                    fast::rms_norm(x, Some(&self.weight), self.config.eps)
                } else {
                    let w = self.weight.astype(input_dtype)?;
                    fast::rms_norm(x, Some(&w), self.config.eps)
                }
            }
            Some(g) => {
                let orig_shape = x.shape();
                let last_dim = *orig_shape.last().ok_or_else(|| {
                    MlxError::ShapeMismatch("RmsNorm requires at least a 1D tensor".into())
                })?;
                let g_i32 = g as i32;
                if last_dim % g_i32 != 0 {
                    return Err(MlxError::ShapeMismatch(format!(
                        "Input last dim ({last_dim}) not divisible by group_size ({g})"
                    )));
                }
                let num_groups = last_dim / g_i32;
                let mut grouped_shape = Vec::with_capacity(orig_shape.len() + 1);
                grouped_shape.extend_from_slice(&orig_shape[..orig_shape.len() - 1]);
                grouped_shape.push(num_groups);
                grouped_shape.push(g_i32);

                // Fused `fast::rms_norm` per group instead of 8 unfused ops
                let x_grouped = x.reshape(&grouped_shape)?;
                if self.config.compute_f32 {
                    let x_f32 = if input_dtype == Dtype::Float32 {
                        x_grouped
                    } else {
                        x_grouped.astype(Dtype::Float32)?
                    };
                    let normed = fast::rms_norm(&x_f32, None, self.config.eps)?.reshape(&orig_shape)?;
                    let scaled = if self.weight.dtype() == Dtype::Float32 {
                        normed.mul(&self.weight)?
                    } else {
                        let w_f32 = self.weight.astype(Dtype::Float32)?;
                        normed.mul(&w_f32)?
                    };
                    if input_dtype == Dtype::Float32 {
                        Ok(scaled)
                    } else {
                        scaled.astype(input_dtype)
                    }
                } else {
                    let normed =
                        fast::rms_norm(&x_grouped, None, self.config.eps)?.reshape(&orig_shape)?;
                    if self.weight.dtype() == input_dtype {
                        normed.mul(&self.weight)
                    } else {
                        let w = self.weight.astype(input_dtype)?;
                        normed.mul(&w)
                    }
                }
            }
        }
    }
}

/// Output gate activation function for Gated DeltaNet's [`RmsNormGated`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OutputGateAct {
    /// Used by Qwen4 (`output_gate_type = "sigmoid"`).
    Sigmoid,
    /// Used by Qwen3.5 / Fish Drama 3 (`silu`).
    Silu,
}

impl OutputGateAct {
    pub fn from_name(name: &str) -> Result<Self, MlxError> {
        match name.to_ascii_lowercase().as_str() {
            "sigmoid" => Ok(Self::Sigmoid),
            "silu" | "swish" => Ok(Self::Silu),
            other => Err(MlxError::InvalidArg(format!(
                "unsupported OutputGateAct: {other}"
            ))),
        }
    }
}

/// Independent 1-centered Gated RMSNorm used at the output of Gated DeltaNet
/// layers (`linear_attn.norm`).
///
/// **Hard invariant**: `weight` is ALWAYS 1-centered and NEVER shifted by `+1`.
/// Computes `rms_norm(x, weight, eps) * act(gate.f32)` cast back to `x.dtype()`.
#[derive(Debug, Clone)]
pub struct RmsNormGated {
    pub weight: MlxArray,
    pub eps: f32,
    pub gate_act: OutputGateAct,
}

impl RmsNormGated {
    /// Creates an identity-initialized `RmsNormGated` (`weight = ones(dim)`).
    pub fn new(dim: usize, eps: f32, gate_act: OutputGateAct) -> Result<Self, MlxError> {
        let weight = MlxArray::ones(&[dim as i32], Dtype::Float32)?;
        Ok(Self {
            weight,
            eps,
            gate_act,
        })
    }

    /// Constructs `RmsNormGated` directly from a 1-centered weight tensor
    /// (NEVER adds `+1`).
    pub fn from_weight(weight: MlxArray, eps: f32, gate_act: OutputGateAct) -> Self {
        Self {
            weight,
            eps,
            gate_act,
        }
    }

    /// Computes `rms_norm(x, weight, eps) * act(gate)` preserving `x.dtype()`.
    pub fn forward(&self, x: &MlxArray, gate: &MlxArray) -> Result<MlxArray, MlxError> {
        let input_dtype = x.dtype();
        let normed = if self.weight.dtype() == input_dtype {
            fast::rms_norm(x, Some(&self.weight), self.eps)?
        } else {
            let w = self.weight.astype(input_dtype)?;
            fast::rms_norm(x, Some(&w), self.eps)?
        };
        let gate_f32 = if gate.dtype() == Dtype::Float32 {
            gate.clone()
        } else {
            gate.astype(Dtype::Float32)?
        };
        let act_gate = match self.gate_act {
            OutputGateAct::Sigmoid => ops::sigmoid(&gate_f32)?,
            OutputGateAct::Silu => ops::silu(&gate_f32)?,
        };
        let normed_f32 = if input_dtype == Dtype::Float32 {
            normed
        } else {
            normed.astype(Dtype::Float32)?
        };
        let prod = normed_f32.mul(&act_gate)?;
        if input_dtype == Dtype::Float32 {
            Ok(prod)
        } else {
            prod.astype(input_dtype)
        }
    }
}

/// Standard LayerNorm wrapping `mlx_fast_layer_norm`.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub weight: Option<MlxArray>,
    pub bias: Option<MlxArray>,
    pub eps: f32,
}

impl LayerNorm {
    pub fn new(weight: Option<MlxArray>, bias: Option<MlxArray>, eps: f32) -> Self {
        Self { weight, bias, eps }
    }

    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let input_dtype = x.dtype();
        let w = match &self.weight {
            Some(w) if w.dtype() == input_dtype => Some(w.clone()),
            Some(w) => Some(w.astype(input_dtype)?),
            None => None,
        };
        let b = match &self.bias {
            Some(b) if b.dtype() == input_dtype => Some(b.clone()),
            Some(b) => Some(b.astype(input_dtype)?),
            None => None,
        };
        fast::layer_norm(x, w.as_ref(), b.as_ref(), self.eps)
    }
}
