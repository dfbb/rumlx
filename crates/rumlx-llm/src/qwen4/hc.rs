//! 4-branch Gated Residual / Hyper-Connections (`Qwen4MoeTextGatedResidual`).
//!
//! Qwen4 maintains `hc_count` (4) parallel residual streams packed along the last
//! dimension (`[B, L, hc_count * hidden_size]`).
//!
//! **Wave B Fusion (P0-3 / P0-6)**:
//! - Uses `fused_hc_quantized_decode` (2-launch Metal) when `hc_count == 4`, `M <= 16`,
//!   and projections are affine-quantized (`bits ∈ {4,5,6,8}`, `GS ∈ {32,64}`)
//! - Uses `fused_hc_grouped_norm_inject` (fusing optional cross-subblock deferred residual
//!   injection + grouped per-stream RMSNorm into 1 launch)
//! - Uses `fused_hc_pre_mix` (fusing `sigmoid` + 4-stream weighted mean into 1 launch)
//! - Uses `fused_hc_post_combine` for standalone residual injection (`inject_residual`)
//! - Uses `CompiledFn::compile_shapeless` for stateless HC scalar activation chains.

use std::sync::OnceLock;

use rumlx_mlx::kernels::{
    fused_hc_grouped_norm_inject, fused_hc_post_combine, fused_hc_pre_mix,
    fused_hc_quantized_decode,
};
use rumlx_mlx::{
    CompiledFn, Dtype, GgufArchive, GgufQuantFormat, GgufTensorClass, Linear, MaybeQuantizedLinear,
    MlxArray, MlxError, RmsNorm, RmsNormConfig, SafetensorsLoader, ops,
};

use crate::config::Qwen4TextConfig;

fn compiled_hc_down_silu_fn() -> Result<&'static CompiledFn, MlxError> {
    static FN: OnceLock<Result<CompiledFn, String>> = OnceLock::new();
    let res = FN.get_or_init(|| {
        CompiledFn::compile_shapeless(|inputs| {
            // inputs[0]: mix_down [B, L, R], inputs[1]: inv_hc scalar (same dtype)
            let scaled = inputs[0].mul(&inputs[1])?;
            Ok(vec![ops::silu(&scaled)?])
        })
        .map_err(|e| e.to_string())
    });
    res.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn compiled_hc_inject_2sigmoid_fn() -> Result<&'static CompiledFn, MlxError> {
    static FN: OnceLock<Result<CompiledFn, String>> = OnceLock::new();
    let res = FN.get_or_init(|| {
        CompiledFn::compile_shapeless(|inputs| {
            // inputs[0]: inject_raw [B, L, HC], inputs[1]: inv_hc, inputs[2]: two
            let scaled = inputs[0].mul(&inputs[1])?;
            let sig = ops::sigmoid(&scaled)?;
            Ok(vec![sig.mul(&inputs[2])?])
        })
        .map_err(|e| e.to_string())
    });
    res.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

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
/// `[B, L, hc_count]` using the fused Metal `fused_hc_post_combine` kernel.
#[allow(non_snake_case)]
pub fn inject_residual(
    hyper_input: &MlxArray,
    block_output: &MlxArray,
    injection_weights: &MlxArray,
) -> Result<MlxArray, MlxError> {
    fused_hc_post_combine(hyper_input, block_output, injection_weights, false)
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
            if loader.has_linear(&inject_prefix) {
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

    /// Loads `GatedResidual` from a native `qwen4exp` GGUF archive (`{stem}_norm.weight`,
    /// `{stem}_down.weight`, `{stem}_up.weight`, and optional `{stem}_inject.weight`, or fused
    /// `{stem}_down_inject.weight`), using 1-centered RMSNorm (`zero_centered_unshifted = false`).
    pub fn load_from_gguf(
        archive: &GgufArchive,
        stem: &str,
        config: &Qwen4TextConfig,
        use_combine: bool,
    ) -> Result<Self, MlxError> {
        let hc_count = config.hc_count;
        let hidden_size = config.hidden_size;
        let hc_lowrank = config.hc_lowrank;

        // GGUF qwen4exp norms are 1-centered (never apply +1 shift!).
        let norm_cfg = RmsNormConfig {
            eps: config.rms_norm_eps,
            zero_centered_unshifted: false,
            group_size: Some(hidden_size as usize),
            compute_f32: true,
        };
        let hc_norm_w = archive.load_native_float(&format!("{stem}_norm.weight"))?;
        let hc_norm = RmsNorm::from_weight(hc_norm_w, norm_cfg)?;

        let idx = archive.index();
        let load_linear = |name: &str, small_dtype: Dtype| -> Result<MaybeQuantizedLinear, MlxError> {
            let info = idx.tensor(name).ok_or_else(|| {
                MlxError::InvalidArg(format!("GGUF HC tensor not found: `{name}`"))
            })?;
            match rumlx_mlx::gguf::classify_tensor(info) {
                GgufTensorClass::MdggPlanar
                    if info.dims.len() == 2
                        && (info.dims[1] as usize).is_multiple_of(64)
                        && GgufQuantFormat::from_ggml_type(info.ggml_type, info.dims[0] as usize)
                            .is_ok() =>
                {
                    Ok(MaybeQuantizedLinear::Gguf(archive.load_mdgg_linear(name)?))
                }
                GgufTensorClass::SmallQuantDequant => {
                    let w = archive.load_small_quant_dequant(name, small_dtype)?;
                    Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(w, None)))
                }
                _ => {
                    let w = archive.load_native_float(name)?;
                    Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(w, None)))
                }
            }
        };

        let fused_name = format!("{stem}_down_inject.weight");
        let (input_mix_weight_down, block_inject_weight) = if idx.tensor(&fused_name).is_some() {
            // Fused llama.cpp tensor: first `hc_lowrank` rows are `down`, last `hc_count` rows are `inject`.
            let full = match rumlx_mlx::gguf::classify_tensor(idx.tensor(&fused_name).unwrap()) {
                GgufTensorClass::NativeFloat => archive.load_native_float(&fused_name)?,
                _ => archive.load_small_quant_dequant(&fused_name, Dtype::Float32)?,
            };
            let down_w = full.slice_axis(0, 0, hc_lowrank)?.contiguous()?;
            let inj = if use_combine {
                let inj_w = full
                    .slice_axis(0, hc_lowrank, hc_lowrank + hc_count)?
                    .contiguous()?;
                Some(MaybeQuantizedLinear::Dense(Linear::from_weights(inj_w, None)))
            } else {
                None
            };
            (
                MaybeQuantizedLinear::Dense(Linear::from_weights(down_w, None)),
                inj,
            )
        } else {
            let down = load_linear(&format!("{stem}_down.weight"), Dtype::BFloat16)?;
            let inject = if use_combine {
                let inj_name = format!("{stem}_inject.weight");
                if idx.tensor(&inj_name).is_some() {
                    Some(load_linear(&inj_name, Dtype::Float32)?)
                } else {
                    None
                }
            } else {
                None
            };
            (down, inject)
        };

        let input_mix_weight_up = load_linear(&format!("{stem}_up.weight"), Dtype::BFloat16)?;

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
        let (mixed, inject, _) = self.forward_branch_with_deferred(hyper_input, None, None)?;
        Ok((mixed, inject))
    }

    /// Fuses optional deferred residual injection (`pending_block_out`, `pending_beta`)
    /// from the preceding sub-block directly into this HC block's grouped RMSNorm kernel,
    /// returning `(mixed: [B, L, D], inject_weights: [B, L, hc], updated_hyper: [B, L, hc * D])`.
    pub fn forward_branch_with_deferred(
        &self,
        hyper_input: &MlxArray,
        pending_block_out: Option<&MlxArray>,
        pending_beta: Option<&MlxArray>,
    ) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
        if !self.use_combine {
            return Err(MlxError::InvalidArg(
                "forward_branch called on GatedResidual with use_combine=false".into(),
            ));
        }
        let (mixed, inject, updated_hyper) =
            self.forward_inner_deferred(hyper_input, pending_block_out, pending_beta)?;
        let inject = inject.ok_or_else(|| {
            MlxError::InvalidArg(
                "GatedResidual with use_combine=true produced no inject weights".into(),
            )
        })?;
        Ok((mixed, inject, updated_hyper))
    }

    /// Collapses `hc_count` streams `[B, L, hc * D]` into `[B, L, D]` (final mixer).
    pub fn forward_mix(&self, hyper_input: &MlxArray) -> Result<MlxArray, MlxError> {
        let (mixed, _, _) = self.forward_inner_deferred(hyper_input, None, None)?;
        Ok(mixed)
    }

    /// Collapses `hc_count` streams `[B, L, hc * D]` into `[B, L, D]` while absorbing a
    /// pending deferred residual write, returning `(mixed, updated_hyper)`.
    pub fn forward_mix_with_deferred(
        &self,
        hyper_input: &MlxArray,
        pending_block_out: Option<&MlxArray>,
        pending_beta: Option<&MlxArray>,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let (mixed, _, updated_hyper) =
            self.forward_inner_deferred(hyper_input, pending_block_out, pending_beta)?;
        Ok((mixed, updated_hyper))
    }

    /// Reference un-fused implementation preserved for numerical parity tests.
    #[allow(non_snake_case)]
    pub fn forward_reference(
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
        let normed = self.hc_norm.forward(hyper_input)?;
        let dtype = normed.dtype();
        let inv_hc = MlxArray::from_f32(1.0 / (self.hc_count as f32)).astype(dtype)?;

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

        let mix_4d = mix_weights.reshape(&[B, L, self.hc_count, self.hidden_size])?;
        let normed_4d = normed.reshape(&[B, L, self.hc_count, self.hidden_size])?;
        let mixed_input = mix_4d.mul(&normed_4d)?.mean_axis(-2, false)?;

        if !self.use_combine {
            return Ok((mixed_input, None));
        }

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

    #[allow(non_snake_case)]
    fn forward_inner_deferred(
        &self,
        hyper_input: &MlxArray,
        pending_block_out: Option<&MlxArray>,
        pending_beta: Option<&MlxArray>,
    ) -> Result<(MlxArray, Option<MlxArray>, MlxArray), MlxError> {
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

        // Fast Path A: 2-launch quantized fused HC decode/verify (`M <= 16`, `HC == 4`,
        // `bits ∈ {4,5,6,8}`, `GS ∈ {32,64}`, separate inject_proj when `use_combine`).
        if self.hc_count == 4
            && B * L > 0
            && B * L <= 16
            && let (
                MaybeQuantizedLinear::Quantized(down_q),
                MaybeQuantizedLinear::Quantized(up_q),
            ) = (&self.input_mix_weight_down, &self.input_mix_weight_up)
        {
            let inject_q = match (&self.use_combine, &self.block_inject_weight) {
                (true, Some(MaybeQuantizedLinear::Quantized(iq))) => Some(Some(iq)),
                (false, None) => Some(None),
                _ => None,
            };
            if let Some(inj_opt) = inject_q
                && let Some((mixed, inject_out, updated_opt)) = fused_hc_quantized_decode(
                    hyper_input,
                    &self.hc_norm.weight,
                    down_q.into(),
                    up_q.into(),
                    inj_opt.map(Into::into),
                    self.hc_norm.config.eps,
                    // `RmsNorm.weight` already folds `+1.0` when `zero_centered_unshifted` is true.
                    false,
                    pending_block_out,
                    pending_beta,
                )?
            {
                let updated_hyper = updated_opt.unwrap_or_else(|| hyper_input.clone());
                return Ok((mixed, inject_out, updated_hyper));
            }
        }

        // Fast Path B: Fused deferred residual write + grouped per-stream RMSNorm (1 Metal launch)
        let (normed, updated_opt) = fused_hc_grouped_norm_inject(
            hyper_input,
            &self.hc_norm.weight,
            self.hc_count,
            self.hc_norm.config.eps,
            // `RmsNorm.weight` already folds `+1.0` when `zero_centered_unshifted` is true.
            false,
            pending_block_out,
            pending_beta,
        )?;
        let updated_hyper = updated_opt.unwrap_or_else(|| hyper_input.clone());
        let dtype = normed.dtype();
        let inv_hc = MlxArray::from_f32(1.0 / (self.hc_count as f32)).astype(dtype)?;

        // Low-rank bottleneck mixing weights + shapeless-compiled SiLU activation
        let down_out = self.input_mix_weight_down.forward(&normed)?;
        let (mix_down, fused_inject_raw) = if self.use_combine && self.block_inject_weight.is_none()
        {
            let mix = down_out.slice_axis(2, 0, self.hc_lowrank)?;
            let inj = down_out.slice_axis(2, self.hc_lowrank, down_out.dim(2))?;
            (mix, Some(inj))
        } else {
            (down_out, None)
        };

        let mix_hidden = compiled_hc_down_silu_fn()?.call_one(&[&mix_down, &inv_hc])?;
        let mix_up = self.input_mix_weight_up.forward(&mix_hidden)?;

        // Fused Metal `sigmoid(mix_up) * normed` + 4-stream mean reduction (1 Metal launch)
        let mixed_input = fused_hc_pre_mix(&normed, &mix_up, self.hc_count, true, true)?;

        if !self.use_combine {
            return Ok((mixed_input, None, updated_hyper));
        }

        // Per-stream injection weights: shapeless-compiled `2 * sigmoid(inject_raw / hc_count)`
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
        let injection_weights =
            compiled_hc_inject_2sigmoid_fn()?.call_one(&[&inject_raw, &inv_hc_inj, &two])?;

        Ok((mixed_input, Some(injection_weights), updated_hyper))
    }
}
