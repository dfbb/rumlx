//! 4-branch Gated Residual / Hyper-Connections (`Qwen4MoeTextGatedResidual`).
//!
//! Qwen4 maintains `hc_count` (4) parallel residual streams packed along the last
//! dimension (`[B, L, hc_count * hidden_size]`).
//!
//! **Norm convention**: `hc_norm` uses grouped zero-centered F32 RMSNorm
//! (`RmsNormConfig { eps, zero_centered_unshifted: true, group_size: Some(hidden_size), compute_f32: true }`).

use rumlx_mlx::{
    Linear, MaybeQuantizedLinear, MlxArray, MlxError, RmsNorm, RmsNormConfig, SafetensorsLoader,
    ops,
};

use crate::config::Qwen4TextConfig;

/// Expands a single-stream `[B, L, hidden_size]` tensor into `hc_count` parallel
/// hyper-connection streams `[B, L, hc_count * hidden_size]`.
pub fn expand_streams(x: &MlxArray, hc_count: i32) -> Result<MlxArray, MlxError> {
    let ndim = x.ndim();
    if ndim == 0 {
        return Err(MlxError::ShapeMismatch(
            "expand_streams expects at least a 1D tensor".into(),
        ));
    }
    let mut reps = vec![1i32; ndim];
    reps[ndim - 1] = hc_count;
    ops::tile(x, &reps)
}

/// Injects a sub-block output `[B, L, hidden_size]` back into all `hc_count` streams
/// of `hyper_input` `[B, L, hc_count * hidden_size]` weighted by `injection_weights`
/// `[B, L, hc_count]`.
#[allow(non_snake_case)]
pub fn inject_residual(
    hyper_input: &MlxArray,
    block_output: &MlxArray,
    injection_weights: &MlxArray,
) -> Result<MlxArray, MlxError> {
    let shape = block_output.shape();
    if shape.len() != 3 {
        return Err(MlxError::ShapeMismatch(format!(
            "inject_residual expects 3D block_output [B, L, D], got {shape:?}"
        )));
    }
    let (B, L, D) = (shape[0], shape[1], shape[2]);
    let hc = injection_weights.dim(2);

    let out_4d = block_output.expand_dims(2)?; // [B, L, 1, D]
    let w_4d = injection_weights.expand_dims(3)?; // [B, L, hc, 1]
    let injection = out_4d.mul(&w_4d)?.reshape(&[B, L, hc * D])?;
    hyper_input.add(&injection)
}

/// 4-branch Gated Residual / Hyper-Connection module.
///
/// Used as:
/// - `layers.{i}.attn_hyper_connection` (`use_combine = true`)
/// - `layers.{i}.mlp_hyper_connection` (`use_combine = true`)
/// - `hyper_connection_mixer` (`use_combine = false`, collapses 4 streams before `lm_head`)
#[derive(Debug, Clone)]
pub struct GatedResidual {
    pub hc_count: i32,
    pub hidden_size: i32,
    pub hc_lowrank: i32,
    pub use_combine: bool,

    pub hc_norm: RmsNorm,
    pub input_mix_weight_down: MaybeQuantizedLinear,
    pub input_mix_weight_up: MaybeQuantizedLinear,
    pub block_inject_weight: Option<MaybeQuantizedLinear>,
}

impl GatedResidual {
    /// Creates a randomly initialized dense `GatedResidual` (for unit tests).
    pub fn new_dense(config: &Qwen4TextConfig, use_combine: bool) -> Result<Self, MlxError> {
        let hc_count = config.hc_count;
        let hidden_size = config.hidden_size;
        let hc_lowrank = config.hc_lowrank;
        let hc_dim = hc_count * hidden_size;

        let norm_cfg = RmsNormConfig {
            eps: config.rms_norm_eps,
            zero_centered_unshifted: true,
            group_size: Some(hidden_size as usize),
            compute_f32: true,
        };
        let hc_norm = RmsNorm::new(hc_dim as usize, norm_cfg)?;
        let input_mix_weight_down =
            MaybeQuantizedLinear::Dense(Linear::new(hc_dim, hc_lowrank, false)?);
        let input_mix_weight_up =
            MaybeQuantizedLinear::Dense(Linear::new(hc_lowrank, hc_dim, false)?);
        let block_inject_weight = if use_combine {
            Some(MaybeQuantizedLinear::Dense(Linear::new(
                hc_dim, hc_count, false,
            )?))
        } else {
            None
        };

        Ok(Self {
            hc_count,
            hidden_size,
            hc_lowrank,
            use_combine,
            hc_norm,
            input_mix_weight_down,
            input_mix_weight_up,
            block_inject_weight,
        })
    }

    /// Loads `GatedResidual` from `loader` under `prefix` (handling both separate
    /// `block_inject_weight` and fused `input_mix_weight_down` layouts).
    pub fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        config: &Qwen4TextConfig,
        use_combine: bool,
        zero_centered_unshifted: bool,
    ) -> Result<Self, MlxError> {
        let hc_count = config.hc_count;
        let hidden_size = config.hidden_size;
        let hc_lowrank = config.hc_lowrank;

        let norm_cfg = RmsNormConfig {
            eps: config.rms_norm_eps,
            zero_centered_unshifted,
            group_size: Some(hidden_size as usize),
            compute_f32: true,
        };
        let hc_norm_w = loader.load_tensor(&format!("{prefix}.hc_norm.weight"))?;
        let hc_norm = RmsNorm::from_weight(hc_norm_w, norm_cfg)?;

        let input_mix_weight_down =
            loader.load_linear(&format!("{prefix}.input_mix_weight_down"))?;
        let input_mix_weight_up = loader.load_linear(&format!("{prefix}.input_mix_weight_up"))?;

        let block_inject_weight = if use_combine {
            let inject_prefix = format!("{prefix}.block_inject_weight");
            if loader.contains(&format!("{inject_prefix}.weight")) {
                Some(loader.load_linear(&inject_prefix)?)
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            hc_count,
            hidden_size,
            hc_lowrank,
            use_combine,
            hc_norm,
            input_mix_weight_down,
            input_mix_weight_up,
            block_inject_weight,
        })
    }

    /// Mixes `hc_count` streams `[B, L, hc * D]` into `[B, L, D]` and computes
    /// per-stream residual injection weights `[B, L, hc]`.
    pub fn forward_branch(&self, hyper_input: &MlxArray) -> Result<(MlxArray, MlxArray), MlxError> {
        if !self.use_combine {
            return Err(MlxError::InvalidArg(
                "forward_branch called on GatedResidual with use_combine=false".into(),
            ));
        }
        let (mixed, inject) = self.forward_inner(hyper_input)?;
        let inject = inject.ok_or_else(|| {
            MlxError::InvalidArg("GatedResidual with use_combine=true produced no inject weights".into())
        })?;
        Ok((mixed, inject))
    }

    /// Collapses `hc_count` streams `[B, L, hc * D]` into `[B, L, D]` (final mixer).
    pub fn forward_mix(&self, hyper_input: &MlxArray) -> Result<MlxArray, MlxError> {
        let (mixed, _) = self.forward_inner(hyper_input)?;
        Ok(mixed)
    }

    #[allow(non_snake_case)]
    fn forward_inner(
        &self,
        hyper_input: &MlxArray,
    ) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
        let shape = hyper_input.shape();
        if shape.len() != 3 {
            return Err(MlxError::ShapeMismatch(format!(
                "GatedResidual expects 3D [B, L, hc * D], got {shape:?}"
            )));
        }
        let (B, L) = (shape[0], shape[1]);
        let expected_dim = self.hc_count * self.hidden_size;
        if shape[2] != expected_dim {
            return Err(MlxError::ShapeMismatch(format!(
                "GatedResidual expected last dim {expected_dim}, got {}",
                shape[2]
            )));
        }

        // 1. Grouped F32 RMSNorm per stream
        let normed = self.hc_norm.forward(hyper_input)?;
        let dtype = normed.dtype();
        let inv_hc = MlxArray::from_f32(1.0 / (self.hc_count as f32)).astype(dtype)?;

        // 2. Low-rank bottleneck mixing weights
        let down_out = self.input_mix_weight_down.forward(&normed)?;
        let (mix_down, fused_inject_raw) = if self.use_combine && self.block_inject_weight.is_none()
        {
            let mix = down_out.slice_axis(2, 0, self.hc_lowrank)?;
            let inj = down_out.slice_axis(2, self.hc_lowrank, down_out.dim(2))?;
            (mix, Some(inj))
        } else {
            (down_out, None)
        };

        let mix_hidden = ops::silu(&mix_down.mul(&inv_hc)?)?;
        let mix_weights = ops::sigmoid(&self.input_mix_weight_up.forward(&mix_hidden)?)?;

        // 3. Mean-pool weighted normalized streams across hc_count axis
        let mix_4d = mix_weights.reshape(&[B, L, self.hc_count, self.hidden_size])?;
        let normed_4d = normed.reshape(&[B, L, self.hc_count, self.hidden_size])?;
        let mixed_input = mix_4d.mul(&normed_4d)?.mean_axis(-2, false)?; // [B, L, D]

        if !self.use_combine {
            return Ok((mixed_input, None));
        }

        // 4. Per-stream injection weights: 2 * sigmoid(block_inject_weight(normed) / hc_count)
        let inject_raw = match fused_inject_raw {
            Some(inj) => inj,
            None => self
                .block_inject_weight
                .as_ref()
                .ok_or_else(|| MlxError::InvalidArg("missing block_inject_weight".into()))?
                .forward(&normed)?,
        };
        let inj_dtype = inject_raw.dtype();
        let inv_hc_inj = MlxArray::from_f32(1.0 / (self.hc_count as f32)).astype(inj_dtype)?;
        let two = MlxArray::from_f32(2.0).astype(inj_dtype)?;
        let injection_weights = ops::sigmoid(&inject_raw.mul(&inv_hc_inj)?)?.mul(&two)?;

        Ok((mixed_input, Some(injection_weights)))
    }
}
