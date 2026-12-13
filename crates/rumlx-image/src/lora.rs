//! Lightweight LoRA adapter loading and offline weight baking for `QwenImage21Transformer`.
//!
//! Aligns with `3rd/mflux/src/mflux/models/qwen21/weights/qwen21_lora_mapping.py`:
//! - Supports bare, `transformer.`, `diffusion_model.`, and `base_model.model.` prefixes.
//! - Supports Diffusers (`lora_A`/`lora_B`), Kohya/ComfyUI (`lora_down`/`lora_up`), and
//!   dot-separated (`lora.down`/`lora.up`) suffixes (with optional `.default`).
//! - Supports per-layer `.alpha` scaling (`scale * alpha / rank`), fused `img_mlp.gate_up`
//!   adapters (split into `gate_layer` and `proj` halves), and direct `.diff` weight patches.
//! - Bakes deltas offline into dense weights prior to quantization and QKV/Gate-Up packing,
//!   incurring zero runtime inference overhead.

use std::path::{Path, PathBuf};

use rumlx_mlx::{
    Dtype, Linear, MaybeQuantizedLinear, MlxArray, MlxError, QuantizedLinear, SafetensorsLoader,
    eval, ops,
};
use serde::{Deserialize, Serialize};
use tracing::info;

use crate::config::ImageError;

const PREFIXES: &[&str] = &["", "transformer.", "diffusion_model.", "base_model.model."];
const UP_SUFFIXES: &[&str] = &[
    "lora_B",
    "lora_B.default",
    "lora_up",
    "lora_up.default",
    "lora.up",
    "lora.up.default",
];
const DOWN_SUFFIXES: &[&str] = &[
    "lora_A",
    "lora_A.default",
    "lora_down",
    "lora_down.default",
    "lora.down",
    "lora.down.default",
];

/// Specification of a single LoRA checkpoint and its merge weight scale.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraSpec {
    pub path: PathBuf,
    #[serde(default = "default_lora_scale")]
    pub scale: f32,
}

fn default_lora_scale() -> f32 {
    1.0
}

impl LoraSpec {
    pub fn new(path: impl Into<PathBuf>, scale: f32) -> Self {
        Self {
            path: path.into(),
            scale,
        }
    }
}

struct LoadedLora {
    path: PathBuf,
    scale: f32,
    loader: SafetensorsLoader,
}

/// Collection of memory-mapped LoRA adapters baked offline into DiT weights during load.
#[derive(Default)]
pub struct LoraBank {
    adapters: Vec<LoadedLora>,
}

impl LoraBank {
    pub fn empty() -> Self {
        Self {
            adapters: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    pub fn len(&self) -> usize {
        self.adapters.len()
    }

    /// Opens all configured LoRA safetensors files without materializing tensors yet.
    pub fn load(specs: &[LoraSpec]) -> Result<Self, ImageError> {
        let mut adapters = Vec::with_capacity(specs.len());
        for spec in specs {
            if !spec.scale.is_finite() {
                return Err(ImageError::InvalidRequest(format!(
                    "lora_scale must be finite, got {} for {}",
                    spec.scale,
                    spec.path.display()
                )));
            }
            if spec.scale.abs() < 1e-12 {
                continue;
            }
            let loader = SafetensorsLoader::open(&spec.path)?;
            info!(
                path = %spec.path.display(),
                scale = spec.scale,
                tensors = loader.len(),
                "loaded LoRA adapter for offline DiT baking"
            );
            adapters.push(LoadedLora {
                path: spec.path.clone(),
                scale: spec.scale,
                loader,
            });
        }
        Ok(Self { adapters })
    }

    /// Convenience helper for loading a single LoRA file.
    pub fn load_single(path: impl AsRef<Path>, scale: f32) -> Result<Self, ImageError> {
        Self::load(&[LoraSpec::new(path.as_ref().to_path_buf(), scale)])
    }

    /// Applies all matching LoRA low-rank deltas (and any `.diff` patches) for `module_path`
    /// onto a dense 2D weight matrix `[out_features, in_features]` in `Float32`, returning
    /// the updated weight in `weight.dtype()`.
    pub fn apply_to_weight(
        &self,
        module_path: &str,
        weight: &MlxArray,
    ) -> Result<MlxArray, MlxError> {
        if self.adapters.is_empty() {
            return Ok(weight.clone());
        }

        let orig_dtype = weight.dtype();
        let mut acc: Option<MlxArray> = None;

        for adapter in &self.adapters {
            if let Some(delta) = adapter.compute_linear_delta(module_path)? {
                acc = Some(match acc {
                    Some(prev) => prev.add(&delta)?,
                    None => delta,
                });
            }
            if let Some(diff) = adapter.load_diff_delta(module_path)? {
                acc = Some(match acc {
                    Some(prev) => prev.add(&diff)?,
                    None => diff,
                });
            }
        }

        match acc {
            Some(total_delta) => {
                let updated = weight.astype(Dtype::Float32)?.add(&total_delta)?;
                if orig_dtype == Dtype::Float32 {
                    Ok(updated)
                } else {
                    updated.astype(orig_dtype)
                }
            }
            None => Ok(weight.clone()),
        }
    }

    /// Applies any direct `.diff` weight patches (e.g. ComfyUI RMSNorm weight diffs) for
    /// `module_path`, preserving `weight.dtype()`.
    pub fn apply_diff_to_tensor(
        &self,
        module_path: &str,
        weight: &MlxArray,
    ) -> Result<MlxArray, MlxError> {
        if self.adapters.is_empty() {
            return Ok(weight.clone());
        }

        let orig_dtype = weight.dtype();
        let mut acc: Option<MlxArray> = None;
        for adapter in &self.adapters {
            if let Some(diff) = adapter.load_diff_delta(module_path)? {
                acc = Some(match acc {
                    Some(prev) => prev.add(&diff)?,
                    None => diff,
                });
            }
        }
        match acc {
            Some(total_diff) => {
                let updated = weight.astype(Dtype::Float32)?.add(&total_diff)?;
                if orig_dtype == Dtype::Float32 {
                    Ok(updated)
                } else {
                    updated.astype(orig_dtype)
                }
            }
            None => Ok(weight.clone()),
        }
    }

    /// Returns the paths of all loaded adapters.
    pub fn adapter_paths(&self) -> Vec<&Path> {
        self.adapters.iter().map(|a| a.path.as_path()).collect()
    }
}

impl LoadedLora {
    fn compute_linear_delta(&self, module_path: &str) -> Result<Option<MlxArray>, MlxError> {
        // Primary candidate paths (including modulation.1 <-> modulation.layers.1 alias).
        let mut candidates: Vec<(String, Option<GateUpHalf>)> = vec![(module_path.to_string(), None)];
        if module_path == "modulation.1" {
            candidates.push(("modulation.layers.1".to_string(), None));
        } else if module_path == "modulation.layers.1" {
            candidates.push(("modulation.1".to_string(), None));
        }
        // Fused `img_mlp.gate_up` split mapping (`qwen21_lora_mapping.py:25-35, 76-82`).
        if let Some(base) = module_path.strip_suffix(".img_mlp.gate_layer") {
            candidates.push((format!("{base}.img_mlp.gate_up"), Some(GateUpHalf::Gate)));
        } else if let Some(base) = module_path.strip_suffix(".img_mlp.proj") {
            candidates.push((format!("{base}.img_mlp.gate_up"), Some(GateUpHalf::Proj)));
        }

        for (source, split_half) in candidates {
            if let Some((a, b, alpha)) = self.find_lora_pair(&source)? {
                let b_sliced = match split_half {
                    None => b,
                    Some(GateUpHalf::Gate) => {
                        let half = b.dim(0) / 2;
                        b.slice_axis(0, 0, half)?
                    }
                    Some(GateUpHalf::Proj) => {
                        let half = b.dim(0) / 2;
                        b.slice_axis(0, half, b.dim(0))?
                    }
                };
                let delta = compute_lora_delta_f32(&a, &b_sliced, self.scale, alpha)?;
                return Ok(Some(delta));
            }
        }

        Ok(None)
    }

    fn find_lora_pair(
        &self,
        source: &str,
    ) -> Result<Option<(MlxArray, MlxArray, Option<f32>)>, MlxError> {
        for &prefix in PREFIXES {
            let mut down_key: Option<String> = None;
            for &ds in DOWN_SUFFIXES {
                let cand = format!("{prefix}{source}.{ds}.weight");
                if self.loader.contains(&cand) {
                    down_key = Some(cand);
                    break;
                }
            }
            let Some(dk) = down_key else {
                continue;
            };

            let mut up_key: Option<String> = None;
            for &us in UP_SUFFIXES {
                let cand = format!("{prefix}{source}.{us}.weight");
                if self.loader.contains(&cand) {
                    up_key = Some(cand);
                    break;
                }
            }
            let Some(uk) = up_key else {
                continue;
            };

            let alpha_key = format!("{prefix}{source}.alpha");
            let alpha = if self.loader.contains(&alpha_key) {
                Some(self.loader.load_tensor(&alpha_key)?.item_f32()?)
            } else {
                None
            };

            let a = self.loader.load_tensor(&dk)?;
            let b = self.loader.load_tensor(&uk)?;
            return Ok(Some((a, b, alpha)));
        }
        Ok(None)
    }

    fn load_diff_delta(&self, module_path: &str) -> Result<Option<MlxArray>, MlxError> {
        for &prefix in PREFIXES {
            for suffix in ["diff", "weight.diff"] {
                let key = format!("{prefix}{module_path}.{suffix}");
                if self.loader.contains(&key) {
                    let raw = self.loader.load_tensor(&key)?.astype(Dtype::Float32)?;
                    let scaled = if (self.scale - 1.0).abs() > 1e-7 {
                        raw.mul(&MlxArray::from_f32(self.scale))?
                    } else {
                        raw
                    };
                    return Ok(Some(scaled));
                }
            }
        }
        Ok(None)
    }
}

#[derive(Clone, Copy)]
enum GateUpHalf {
    Gate,
    Proj,
}

/// Computes `eff_scale * (lora_b @ lora_a)` in `Float32`.
///
/// - `lora_a`: `[rank, in_features]`
/// - `lora_b`: `[out_features, rank]`
/// - `eff_scale`: `scale * (alpha / rank)` when `alpha` is `Some`, otherwise `scale`.
pub fn compute_lora_delta_f32(
    lora_a: &MlxArray,
    lora_b: &MlxArray,
    scale: f32,
    alpha: Option<f32>,
) -> Result<MlxArray, MlxError> {
    if lora_a.ndim() != 2 || lora_b.ndim() != 2 {
        return Err(MlxError::ShapeMismatch(format!(
            "LoRA factors must be 2D: A={:?}, B={:?}",
            lora_a.shape(),
            lora_b.shape()
        )));
    }
    let rank = lora_a.dim(0);
    if rank <= 0 || lora_b.dim(1) != rank {
        return Err(MlxError::ShapeMismatch(format!(
            "LoRA rank mismatch: A={:?}, B={:?}",
            lora_a.shape(),
            lora_b.shape()
        )));
    }
    let eff_scale = match alpha {
        Some(a) => scale * (a / rank as f32),
        None => scale,
    };
    let a_f32 = lora_a.astype(Dtype::Float32)?;
    let b_f32 = lora_b.astype(Dtype::Float32)?;
    let prod = b_f32.matmul(&a_f32)?;
    if (eff_scale - 1.0).abs() > 1e-7 {
        prod.mul(&MlxArray::from_f32(eff_scale))
    } else {
        Ok(prod)
    }
}

/// Bakes a LoRA `(A, B)` adapter offline into an existing dense or quantized linear layer.
///
/// For `QuantizedLinear`, dequantizes to `BFloat16`, adds the `Float32` LoRA delta, and
/// re-quantizes with the original `(group_size, bits, mode)`.
pub fn bake_lora_into_linear(
    linear: &MaybeQuantizedLinear,
    lora_a: &MlxArray,
    lora_b: &MlxArray,
    scale: f32,
    alpha: Option<f32>,
) -> Result<MaybeQuantizedLinear, MlxError> {
    let delta = compute_lora_delta_f32(lora_a, lora_b, scale, alpha)?;
    match linear {
        MaybeQuantizedLinear::Dense(dense) => {
            let orig_dtype = dense.weight.dtype();
            let merged = dense
                .weight
                .astype(Dtype::Float32)?
                .add(&delta)?
                .astype(orig_dtype)?;
            merged.eval()?;
            Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(
                merged,
                dense.bias.clone(),
            )))
        }
        MaybeQuantizedLinear::Quantized(ql) => {
            let w_dense = ql.dequantize(Some(Dtype::BFloat16))?;
            let merged = w_dense
                .astype(Dtype::Float32)?
                .add(&delta)?
                .astype(Dtype::BFloat16)?;
            let (w_q, scales, biases) = ops::quantize(
                &merged,
                Some(ql.group_size),
                Some(ql.bits),
                ql.mode.as_str(),
            )?;
            let mut to_eval: Vec<&MlxArray> = vec![&w_q, &scales];
            if let Some(ref b) = biases {
                to_eval.push(b);
            }
            eval(&to_eval)?;
            Ok(MaybeQuantizedLinear::Quantized(QuantizedLinear::from_parts(
                w_q,
                scales,
                biases,
                ql.bias.clone(),
                ql.group_size,
                ql.bits,
                ql.mode,
            )))
        }
        MaybeQuantizedLinear::Gguf(_)
        | MaybeQuantizedLinear::Oqh(_)
        | MaybeQuantizedLinear::Trellis(_) => Err(MlxError::InvalidArg(
            "rumlx-image LoRA weight merging does not support GGUF/oQh/Trellis linear weights"
                .into(),
        )),
    }
}
