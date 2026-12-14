use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[cfg(target_os = "macos")]
use std::os::unix::io::AsRawFd;

use memmap2::Mmap;
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

#[cfg(target_os = "macos")]
pub(crate) fn set_fd_nocache(file: &File) {
    // Best-effort hint; ignore non-fatal errors (e.g. virtual filesystems).
    unsafe {
        let _ = libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1 as libc::c_int);
    }
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn set_fd_nocache(_file: &File) {}

#[cfg(target_os = "macos")]
fn advise_mmap(mmap: &Mmap, advice: libc::c_int) {
    if !mmap.is_empty() {
        unsafe {
            let _ = libc::madvise(mmap.as_ptr() as *mut libc::c_void, mmap.len(), advice);
        }
    }
}

use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::kernels::trellis::{TrellisActivation, TrellisCode, trellis_rot_in_for};
use crate::nn::{
    Embedding, Linear, MaybeQuantizedEmbedding, MaybeQuantizedLinear, OffloadExpertSource,
    OffloadSwitchLinear, QuantizedEmbedding, QuantizedLinear, SwitchLinear,
};
use crate::oqh::{
    OqhLinear, OqhSwitchLinear, TrellisExpertStack, TrellisExperts, TrellisLinear, TrellisMoE,
};

/// Quantization scheme supported by MLX v0.32.5 (`affine`, `mxfp4`, `nvfp4`, `mxfp8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuantMode {
    #[default]
    Affine,
    Mxfp4,
    Nvfp4,
    Mxfp8,
}

impl QuantMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Affine => "affine",
            Self::Mxfp4 => "mxfp4",
            Self::Nvfp4 => "nvfp4",
            Self::Mxfp8 => "mxfp8",
        }
    }

    pub fn parse(s: &str) -> Result<Self, MlxError> {
        match s.to_ascii_lowercase().as_str() {
            "affine" => Ok(Self::Affine),
            "mxfp4" => Ok(Self::Mxfp4),
            "nvfp4" => Ok(Self::Nvfp4),
            "mxfp8" => Ok(Self::Mxfp8),
            other => Err(MlxError::InvalidArg(format!(
                "unsupported quantization mode: {other}"
            ))),
        }
    }
}

/// Quantization parameters for a single weight matrix or default checkpoint config.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantConfig {
    pub bits: i32,
    pub group_size: i32,
    pub mode: QuantMode,
}

impl Default for QuantConfig {
    fn default() -> Self {
        Self {
            bits: 4,
            group_size: 64,
            mode: QuantMode::Affine,
        }
    }
}

/// Header metadata for a single tensor inside a `.safetensors` shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: Dtype,
    /// Original safetensors dtype preserved verbatim (distinguishes native `F8_E4M3` /
    /// `F8_E8M0` from plain `U8` even when loaded into 1-byte `Dtype::UInt8`).
    pub raw_dtype: safetensors::Dtype,
    pub shape: Vec<i32>,
    pub shard_idx: usize,
    pub nbytes: usize,
}

impl TensorMeta {
    pub const fn is_fp8_e4m3(&self) -> bool {
        matches!(self.raw_dtype, safetensors::Dtype::F8_E4M3)
    }

    pub const fn is_fp8_e8m0(&self) -> bool {
        matches!(self.raw_dtype, safetensors::Dtype::F8_E8M0)
    }
}

/// Detected runtime representation of a weight module (`<prefix>.weight`, optional
/// `<prefix>.scales` / `<prefix>.biases` / `<prefix>.bias`, `oQh v1` rotated weights,
/// or `oQh v2` FITQ 16x16 Trellis weights `.tq_words`/`.tq_rscale`/`.tq_isign`/`.tq_osign`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinearWeightKind {
    Dense {
        dtype: Dtype,
        shape: Vec<i32>,
        has_bias: bool,
    },
    Quantized {
        bits: i32,
        group_size: i32,
        mode: QuantMode,
        packed_shape: Vec<i32>,
        scales_shape: Vec<i32>,
        has_biases: bool,
        has_global_scale: bool,
        has_linear_bias: bool,
    },
    OqhV1 {
        bits: i32,
        group_size: Option<i32>,
        block: i32,
        packed_shape: Vec<i32>,
        has_linear_bias: bool,
    },
    Trellis {
        code: TrellisCode,
        out_features: i32,
        in_features: i32,
        rot_in: i32,
    },
}

struct TensorLocation {
    meta: TensorMeta,
    byte_start: usize,
    byte_end: usize,
}

struct MappedShard {
    path: PathBuf,
    mmap: Arc<Mmap>,
}

/// Zero-copy `memmap2`-backed multi-shard `.safetensors` loader.
///
/// Inspects actual per-key `.scales` / `.biases` presence and optional `config.json`
/// per-module quantization overrides so mixed-precision checkpoints (such as
/// `cohere-transcribe-2.0-8bit` with BF16 convs + 8-bit affine projections,
/// `fish-audio-drama-3-4bit` with 4/8-bit layers, and `Qwen4-35B-A3B-oQ6e-mtp`)
/// are loaded with exact dtypes and quantization parameters.
pub struct SafetensorsLoader {
    shards: Vec<MappedShard>,
    tensors: HashMap<String, TensorLocation>,
    default_quant: Option<QuantConfig>,
    per_module_quant: HashMap<String, QuantConfig>,
}

impl SafetensorsLoader {
    /// Opens either a single `.safetensors` file or a model directory containing
    /// one or more `.safetensors` shards (with optional `model.safetensors.index.json`
    /// and `config.json`).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, MlxError> {
        let path = path.as_ref();
        let (shard_paths, config_dir) = if path.is_file() {
            let dir = path.parent().map(Path::to_path_buf);
            (vec![path.to_path_buf()], dir)
        } else if path.is_dir() {
            let shards = discover_shard_files(path)?;
            (shards, Some(path.to_path_buf()))
        } else {
            return Err(MlxError::Safetensors(format!(
                "path does not exist: {}",
                path.display()
            )));
        };

        if shard_paths.is_empty() {
            return Err(MlxError::Safetensors(format!(
                "no .safetensors files found at {}",
                path.display()
            )));
        }

        let (default_quant, per_module_quant) = match config_dir {
            Some(dir) => load_quant_metadata_from_dir(&dir),
            None => (None, HashMap::new()),
        };

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensors = HashMap::new();

        for (shard_idx, shard_path) in shard_paths.into_iter().enumerate() {
            let file = File::open(&shard_path)?;
            set_fd_nocache(&file);
            // SAFETY: File is opened read-only and immutable during model loading.
            let mmap = unsafe { Mmap::map(&file)? };
            #[cfg(target_os = "macos")]
            advise_mmap(&mmap, libc::MADV_SEQUENTIAL);
            let (header_len, metadata) = SafeTensors::read_metadata(&mmap).map_err(|e| {
                MlxError::Safetensors(format!(
                    "failed to read safetensors header {}: {e}",
                    shard_path.display()
                ))
            })?;
            let data_base = 8usize.checked_add(header_len).ok_or_else(|| {
                MlxError::Safetensors(format!(
                    "safetensors header length overflow in {}",
                    shard_path.display()
                ))
            })?;

            for (name, info) in metadata.tensors() {
                let dtype = Dtype::from_safetensors(info.dtype)?;
                let shape: Vec<i32> = info
                    .shape
                    .iter()
                    .map(|&d| {
                        i32::try_from(d).map_err(|_| {
                            MlxError::Safetensors(format!(
                                "tensor '{name}' dimension {d} exceeds i32::MAX"
                            ))
                        })
                    })
                    .collect::<Result<_, _>>()?;
                let byte_start = data_base + info.data_offsets.0;
                let byte_end = data_base + info.data_offsets.1;
                if byte_end > mmap.len() || byte_start > byte_end {
                    return Err(MlxError::Safetensors(format!(
                        "tensor '{name}' offsets [{byte_start}..{byte_end}) out of bounds (file len {})",
                        mmap.len()
                    )));
                }
                let nbytes = byte_end - byte_start;
                tensors.insert(
                    name.clone(),
                    TensorLocation {
                        meta: TensorMeta {
                            name: name.clone(),
                            dtype,
                            raw_dtype: info.dtype,
                            shape,
                            shard_idx,
                            nbytes,
                        },
                        byte_start,
                        byte_end,
                    },
                );
            }

            shards.push(MappedShard {
                path: shard_path,
                mmap: Arc::new(mmap),
            });
        }

        Ok(Self {
            shards,
            tensors,
            default_quant,
            per_module_quant,
        })
    }

    /// Returns paths of all memory-mapped shard files.
    pub fn shard_files(&self) -> Vec<&Path> {
        self.shards.iter().map(|s| s.path.as_path()).collect()
    }

    /// Advises the OS to release file-backed page cache for a single shard after
    /// its tensors have been copied to GPU memory (`MADV_DONTNEED` on macOS).
    pub fn advise_shard_dontneed(&self, shard_idx: usize) {
        #[cfg(target_os = "macos")]
        if let Some(shard) = self.shards.get(shard_idx) {
            advise_mmap(&shard.mmap, libc::MADV_DONTNEED);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = shard_idx;
    }

    /// Advises the OS to release file-backed page cache for all mapped shards.
    pub fn advise_dontneed(&self) {
        for idx in 0..self.shards.len() {
            self.advise_shard_dontneed(idx);
        }
    }

    /// Returns the number of tensors indexed across all shards.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Returns `true` if `key` exists in the checkpoint.
    pub fn contains(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }

    /// Iterates over all tensor keys in the checkpoint.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Iterates over all tensor metadata entries in the checkpoint.
    pub fn iter_tensor_metas(&self) -> impl Iterator<Item = &TensorMeta> {
        self.tensors.values().map(|loc| &loc.meta)
    }

    /// Returns metadata for `key` without touching GPU memory.
    pub fn tensor_meta(&self, key: &str) -> Option<&TensorMeta> {
        self.tensors.get(key).map(|loc| &loc.meta)
    }

    /// Returns checkpoint-level default quantization config parsed from `config.json`, if any.
    pub fn default_quant_config(&self) -> Option<QuantConfig> {
        self.default_quant
    }

    /// Returns `true` if `<prefix>.scales` exists (indicating a quantized module).
    pub fn is_quantized_prefix(&self, prefix: &str) -> bool {
        self.tensors.contains_key(&format!("{prefix}.scales"))
    }

    /// Returns `true` if `<prefix>` holds an `oQh v2` FITQ 16x16 Trellis projection
    /// (`tq_words`, `tq_rscale`, `tq_isign`, `tq_osign`).
    pub fn has_trellis(&self, prefix: &str) -> bool {
        self.contains(&format!("{prefix}.tq_words"))
            && self.contains(&format!("{prefix}.tq_rscale"))
            && self.contains(&format!("{prefix}.tq_isign"))
            && self.contains(&format!("{prefix}.tq_osign"))
    }

    /// Returns `true` if `<prefix>` holds an `oQh v1` Hadamard-rotated projection
    /// (`weight` + `oqh_signs` + (`rscale` | `oqh_rscale` | `oqh_scales` & `oqh_biases`)).
    pub fn has_oqh_v1(&self, prefix: &str) -> bool {
        self.contains(&format!("{prefix}.weight"))
            && self.contains(&format!("{prefix}.oqh_signs"))
            && (self.contains(&format!("{prefix}.rscale"))
                || self.contains(&format!("{prefix}.oqh_rscale"))
                || (self.contains(&format!("{prefix}.oqh_scales"))
                    && self.contains(&format!("{prefix}.oqh_biases"))))
    }

    /// Carrier-agnostic probe for a logical linear projection at `<prefix>`
    /// (dense `.weight`, MLX-quantized `.weight`+`.scales`, `oQh v1`, or `oQh v2` Trellis `.tq_words`).
    pub fn has_linear(&self, prefix: &str) -> bool {
        self.contains(&format!("{prefix}.weight")) || self.has_trellis(prefix)
    }

    /// Carrier-agnostic probe for a stacked `oQh v2` Trellis MoE expert bank at `<prefix>`
    /// (`switch_mlp`, `ffn.experts`, or `mlp.experts` containing `gate_up_proj` and `down_proj`).
    pub fn has_trellis_experts(&self, prefix: &str) -> bool {
        self.has_trellis(&format!("{prefix}.gate_up_proj"))
            && self.has_trellis(&format!("{prefix}.down_proj"))
    }

    /// Loads a single tensor by exact key into an [`MlxArray`].
    pub fn load_tensor(&self, key: &str) -> Result<MlxArray, MlxError> {
        let loc = self.tensors.get(key).ok_or_else(|| {
            MlxError::Safetensors(format!("tensor key not found: '{key}'"))
        })?;
        let shard = &self.shards[loc.meta.shard_idx];
        let raw_bytes = &shard.mmap[loc.byte_start..loc.byte_end];
        MlxArray::from_raw_bytes(raw_bytes, &loc.meta.shape, loc.meta.dtype)
    }

    /// Loads a tensor if present, returning `Ok(None)` when absent.
    pub fn load_tensor_opt(&self, key: &str) -> Result<Option<MlxArray>, MlxError> {
        if !self.contains(key) {
            return Ok(None);
        }
        self.load_tensor(key).map(Some)
    }

    /// Loads all tensors belonging to a single shard index (useful for lazy
    /// per-shard quantization without materializing the entire checkpoint at once).
    pub fn load_shard_tensors(&self, shard_idx: usize) -> Result<Vec<(String, MlxArray)>, MlxError> {
        if shard_idx >= self.shards.len() {
            return Err(MlxError::InvalidArg(format!(
                "shard_idx {shard_idx} out of range (num_shards = {})",
                self.shards.len()
            )));
        }
        let shard = &self.shards[shard_idx];
        let mut out = Vec::new();
        for (name, loc) in &self.tensors {
            if loc.meta.shard_idx == shard_idx {
                let raw_bytes = &shard.mmap[loc.byte_start..loc.byte_end];
                let arr = MlxArray::from_raw_bytes(raw_bytes, &loc.meta.shape, loc.meta.dtype)?;
                out.push((name.clone(), arr));
            }
        }
        Ok(out)
    }

    /// Inspects `<prefix>` (dense `.weight`, MLX-quantized `.scales`/`.biases`,
    /// `oQh v1` `.oqh_signs` + `.rscale`/`.oqh_scales`/`.oqh_biases`, or `oQh v2` Trellis
    /// `.tq_words`/`.tq_rscale`/`.tq_isign`/`.tq_osign`) without allocating GPU tensors.
    pub fn inspect_linear(&self, prefix: &str) -> Result<LinearWeightKind, MlxError> {
        if self.has_trellis(prefix) {
            let w_meta = self.tensor_meta(&format!("{prefix}.tq_words")).unwrap();
            let i_meta = self.tensor_meta(&format!("{prefix}.tq_isign")).unwrap();
            let ndim = w_meta.shape.len();
            if ndim < 2 {
                return Err(MlxError::Safetensors(format!(
                    "Trellis '{prefix}.tq_words' has rank {ndim} < 2"
                )));
            }
            let out_features = w_meta.shape[ndim - 2];
            let cols = w_meta.shape[ndim - 1];
            let i_ndim = i_meta.shape.len();
            if i_ndim == 0 {
                return Err(MlxError::Safetensors(format!(
                    "Trellis '{prefix}.tq_isign' has empty shape"
                )));
            }
            let (in_features, rot_in) = if i_ndim >= 2 {
                let n_blocks = i_meta.shape[i_ndim - 2];
                let block_words = i_meta.shape[i_ndim - 1];
                let rot_in = block_words.checked_mul(32).ok_or_else(|| {
                    MlxError::Safetensors(format!("Trellis '{prefix}.tq_isign' rot_in overflow"))
                })?;
                let in_features = n_blocks.checked_mul(rot_in).ok_or_else(|| {
                    MlxError::Safetensors(format!(
                        "Trellis '{prefix}.tq_isign' in_features overflow"
                    ))
                })?;
                (in_features, rot_in)
            } else {
                let in_features = i_meta.shape[0].checked_mul(32).ok_or_else(|| {
                    MlxError::Safetensors(format!(
                        "Trellis '{prefix}.tq_isign' in_features overflow"
                    ))
                })?;
                (in_features, trellis_rot_in_for(in_features))
            };
            let code = TrellisCode::from_repacked_cols(in_features, cols)?;
            return Ok(LinearWeightKind::Trellis {
                code,
                out_features,
                in_features,
                rot_in,
            });
        }

        let w_key = format!("{prefix}.weight");
        let w_meta = self.tensor_meta(&w_key).ok_or_else(|| {
            MlxError::Safetensors(format!("missing weight tensor '{w_key}' (and no '{prefix}.tq_words')"))
        })?;
        let has_linear_bias = self.contains(&format!("{prefix}.bias"));

        if self.has_oqh_v1(prefix) {
            let sg_meta = self.tensor_meta(&format!("{prefix}.oqh_signs")).unwrap();
            let in_features: i32 = sg_meta.shape.iter().copied().product();
            let packed_last = *w_meta.shape.last().ok_or_else(|| {
                MlxError::Safetensors(format!("oQh weight '{w_key}' has empty shape"))
            })?;
            if in_features <= 0 || (packed_last as i64 * 32) % (in_features as i64) != 0 {
                return Err(MlxError::Safetensors(format!(
                    "oQh v1 '{prefix}': packed_last={packed_last} incompatible with in_features={in_features}"
                )));
            }
            let bits = ((packed_last as i64 * 32) / (in_features as i64)) as i32;
            let block = if sg_meta.shape.len() >= 2 {
                *sg_meta.shape.last().unwrap()
            } else if in_features % 256 == 0 {
                256
            } else {
                128
            };
            let group_size = if let Some(s_meta) = self.tensor_meta(&format!("{prefix}.oqh_scales"))
            {
                let groups = *s_meta.shape.last().unwrap_or(&1);
                if groups <= 0 || in_features % groups != 0 {
                    return Err(MlxError::Safetensors(format!(
                        "oQh v1 '{prefix}': invalid oqh_scales groups={groups} for K={in_features}"
                    )));
                }
                Some(in_features / groups)
            } else {
                None
            };
            return Ok(LinearWeightKind::OqhV1 {
                bits,
                group_size,
                block,
                packed_shape: w_meta.shape.clone(),
                has_linear_bias,
            });
        }

        let scales_key = format!("{prefix}.scales");
        if let Some(s_meta) = self.tensor_meta(&scales_key) {
            let has_biases = self.contains(&format!("{prefix}.biases"));
            let has_global_scale = self.contains(&format!("{prefix}.global_scale"));
            let qcfg = self.resolve_quant_config(prefix, w_meta, s_meta, has_biases)?;
            Ok(LinearWeightKind::Quantized {
                bits: qcfg.bits,
                group_size: qcfg.group_size,
                mode: qcfg.mode,
                packed_shape: w_meta.shape.clone(),
                scales_shape: s_meta.shape.clone(),
                has_biases,
                has_global_scale,
                has_linear_bias,
            })
        } else {
            Ok(LinearWeightKind::Dense {
                dtype: w_meta.dtype,
                shape: w_meta.shape.clone(),
                has_bias: has_linear_bias,
            })
        }
    }

    /// Loads `<prefix>` as a [`TrellisLinear`] (`tq_words`, `tq_rscale`, `tq_isign`, `tq_osign`).
    pub fn load_trellis_linear(&self, prefix: &str) -> Result<TrellisLinear, MlxError> {
        let tq_words = self.load_tensor(&format!("{prefix}.tq_words"))?;
        let tq_rscale = self.load_tensor(&format!("{prefix}.tq_rscale"))?;
        let tq_isign = self.load_tensor(&format!("{prefix}.tq_isign"))?;
        let tq_osign = self.load_tensor(&format!("{prefix}.tq_osign"))?;
        TrellisLinear::from_parts(tq_words, tq_rscale, tq_isign, tq_osign)
    }

    /// Loads a stacked `oQh v2` Trellis expert bank (`<prefix>.gate_up_proj` with shared 2D
    /// `tq_isign` + `<prefix>.down_proj` with 3D expert-axis `tq_isign`) covering
    /// `switch_mlp`, `ffn.experts`, and `mlp.experts`.
    pub fn load_trellis_experts(
        &self,
        prefix: &str,
        activation: TrellisActivation,
    ) -> Result<TrellisExperts, MlxError> {
        let gu_prefix = format!("{prefix}.gate_up_proj");
        let dn_prefix = format!("{prefix}.down_proj");
        let gu_stack = TrellisExpertStack::from_parts(
            self.load_tensor(&format!("{gu_prefix}.tq_words"))?,
            self.load_tensor(&format!("{gu_prefix}.tq_rscale"))?,
            self.load_tensor(&format!("{gu_prefix}.tq_isign"))?,
            self.load_tensor(&format!("{gu_prefix}.tq_osign"))?,
            true,
        )?;
        let dn_stack = TrellisExpertStack::from_parts(
            self.load_tensor(&format!("{dn_prefix}.tq_words"))?,
            self.load_tensor(&format!("{dn_prefix}.tq_rscale"))?,
            self.load_tensor(&format!("{dn_prefix}.tq_isign"))?,
            self.load_tensor(&format!("{dn_prefix}.tq_osign"))?,
            false,
        )?;
        TrellisExperts::from_parts(gu_stack, dn_stack, activation)
    }

    /// Loads a full gated `TrellisMoE` block (router + `shared_expert_gate` + routed
    /// Trellis experts + Trellis `shared_expert`).
    #[allow(clippy::too_many_arguments)]
    pub fn load_trellis_moe(
        &self,
        gate_prefix: &str,
        shared_gate_prefix: &str,
        experts_prefix: &str,
        shared_prefix: &str,
        top_k: i32,
        norm_topk_prob: bool,
    ) -> Result<TrellisMoE, MlxError> {
        let gate = self.load_linear(gate_prefix)?;
        let shared_expert_gate = self.load_linear(shared_gate_prefix)?;
        let experts = self.load_trellis_experts(experts_prefix, TrellisActivation::SiLU)?;
        let shared_gu = if self.has_trellis(&format!("{shared_prefix}.gate_up_proj")) {
            self.load_trellis_linear(&format!("{shared_prefix}.gate_up_proj"))?
        } else {
            let sg = self.load_trellis_linear(&format!("{shared_prefix}.gate_proj"))?;
            let su = self.load_trellis_linear(&format!("{shared_prefix}.up_proj"))?;
            TrellisLinear::concat_out_features(&[&sg, &su])?
        };
        let shared_dn = self.load_trellis_linear(&format!("{shared_prefix}.down_proj"))?;
        TrellisMoE::from_parts(
            gate,
            shared_expert_gate,
            experts.gate_up,
            experts.down,
            shared_gu,
            shared_dn,
            top_k,
            norm_topk_prob,
        )
    }

    /// Loads `<prefix>` as Dense, MLX Quantized, `oQh v1` ([`OqhLinear`]), or `oQh v2`
    /// Trellis ([`TrellisLinear`]) based on actual carrier keys.
    pub fn load_linear(&self, prefix: &str) -> Result<MaybeQuantizedLinear, MlxError> {
        match self.inspect_linear(prefix)? {
            LinearWeightKind::Dense { has_bias, .. } => {
                let weight = self.load_tensor(&format!("{prefix}.weight"))?;
                let bias = if has_bias {
                    Some(self.load_tensor(&format!("{prefix}.bias"))?)
                } else {
                    None
                };
                Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(
                    weight, bias,
                )))
            }
            LinearWeightKind::Quantized {
                bits,
                group_size,
                mode,
                has_biases,
                has_global_scale,
                has_linear_bias,
                ..
            } => {
                let weight = self.load_tensor(&format!("{prefix}.weight"))?;
                let scales = self.load_tensor(&format!("{prefix}.scales"))?;
                let biases = if has_biases {
                    Some(self.load_tensor(&format!("{prefix}.biases"))?)
                } else {
                    None
                };
                let global_scale = if mode == QuantMode::Nvfp4 && has_global_scale {
                    Some(self.load_tensor(&format!("{prefix}.global_scale"))?)
                } else {
                    None
                };
                let bias = if has_linear_bias {
                    Some(self.load_tensor(&format!("{prefix}.bias"))?)
                } else {
                    None
                };
                Ok(MaybeQuantizedLinear::Quantized(
                    QuantizedLinear::from_parts_with_global_scale(
                        weight,
                        scales,
                        biases,
                        bias,
                        global_scale,
                        group_size,
                        bits,
                        mode,
                    ),
                ))
            }
            LinearWeightKind::OqhV1 {
                bits,
                group_size,
                has_linear_bias,
                ..
            } => {
                let weight = self.load_tensor(&format!("{prefix}.weight"))?;
                let signs = self.load_tensor(&format!("{prefix}.oqh_signs"))?;
                let bias = if has_linear_bias {
                    Some(self.load_tensor(&format!("{prefix}.bias"))?)
                } else {
                    None
                };
                let lin = if let Some(gs) = group_size {
                    let oqh_scales = self.load_tensor(&format!("{prefix}.oqh_scales"))?;
                    let oqh_biases = self.load_tensor(&format!("{prefix}.oqh_biases"))?;
                    OqhLinear::from_group_affine(
                        weight, oqh_scales, oqh_biases, signs, bias, bits, gs,
                    )?
                } else {
                    let rscale = if self.contains(&format!("{prefix}.rscale")) {
                        self.load_tensor(&format!("{prefix}.rscale"))?
                    } else {
                        self.load_tensor(&format!("{prefix}.oqh_rscale"))?
                    };
                    OqhLinear::from_row_scale(weight, rscale, signs, bias, bits)?
                };
                Ok(MaybeQuantizedLinear::Oqh(lin))
            }
            LinearWeightKind::Trellis { .. } => Ok(MaybeQuantizedLinear::Trellis(
                self.load_trellis_linear(prefix)?,
            )),
        }
    }

    /// Loads a stacked MoE expert projection (`[num_experts, out, in]`) as
    /// Dense (`gather_mm`), MLX-quantized (`gather_qmm`), or `oQh v1` (`OqhSwitchLinear`).
    pub fn load_switch_linear(&self, prefix: &str) -> Result<SwitchLinear, MlxError> {
        match self.inspect_linear(prefix)? {
            LinearWeightKind::Dense { .. } => {
                let weight = self.load_tensor(&format!("{prefix}.weight"))?;
                SwitchLinear::from_dense_weight(weight)
            }
            LinearWeightKind::Quantized {
                bits,
                group_size,
                mode,
                has_biases,
                has_global_scale,
                ..
            } => {
                let weight = self.load_tensor(&format!("{prefix}.weight"))?;
                let scales = self.load_tensor(&format!("{prefix}.scales"))?;
                let biases = if has_biases {
                    Some(self.load_tensor(&format!("{prefix}.biases"))?)
                } else {
                    None
                };
                let global_scale = if mode == QuantMode::Nvfp4 && has_global_scale {
                    Some(self.load_tensor(&format!("{prefix}.global_scale"))?)
                } else {
                    None
                };
                Ok(SwitchLinear::from_quantized_with_global_scale(
                    weight,
                    scales,
                    biases,
                    global_scale,
                    group_size,
                    bits,
                    mode,
                ))
            }
            LinearWeightKind::OqhV1 {
                bits, group_size, ..
            } => {
                let weight = self.load_tensor(&format!("{prefix}.weight"))?;
                let signs = self.load_tensor(&format!("{prefix}.oqh_signs"))?;
                let sw = if let Some(gs) = group_size {
                    let oqh_scales = self.load_tensor(&format!("{prefix}.oqh_scales"))?;
                    let oqh_biases = self.load_tensor(&format!("{prefix}.oqh_biases"))?;
                    OqhSwitchLinear::from_group_affine(weight, oqh_scales, oqh_biases, signs, bits, gs)?
                } else {
                    let rscale = if self.contains(&format!("{prefix}.rscale")) {
                        self.load_tensor(&format!("{prefix}.rscale"))?
                    } else {
                        self.load_tensor(&format!("{prefix}.oqh_rscale"))?
                    };
                    OqhSwitchLinear::from_row_scale(weight, rscale, signs, bits)?
                };
                Ok(SwitchLinear::Oqh(sw))
            }
            LinearWeightKind::Trellis { .. } => Err(MlxError::InvalidArg(format!(
                "Trellis expert bank '{prefix}' must be loaded via load_trellis_experts / load_trellis_moe"
            ))),
        }
    }

    /// Loads a stacked 3D MoE expert projection (`[E, out, in]`) as an SSD/streaming
    /// [`SwitchLinear::Offload`] bounded to `slot_capacity` resident physical GPU slots.
    ///
    /// Falls back to resident [`Self::load_switch_linear`] if `slot_capacity >= num_experts`
    /// or if the carrier (`oQh v1`) does not use disk slab streaming.
    pub fn load_offload_switch_linear(
        &self,
        prefix: &str,
        slot_capacity: usize,
    ) -> Result<SwitchLinear, MlxError> {
        match self.inspect_linear(prefix)? {
            LinearWeightKind::Dense { .. } => {
                let w_key = format!("{prefix}.weight");
                let w_loc = self.tensors.get(&w_key).ok_or_else(|| {
                    MlxError::Safetensors(format!("missing weight tensor '{w_key}'"))
                })?;
                if w_loc.meta.shape.len() != 3 {
                    return self.load_switch_linear(prefix);
                }
                let num_experts = w_loc.meta.shape[0] as usize;
                if slot_capacity >= num_experts || num_experts == 0 {
                    return self.load_switch_linear(prefix);
                }
                let out_dims = w_loc.meta.shape[1] as usize;
                let in_dims = w_loc.meta.shape[2] as usize;
                if !w_loc.meta.nbytes.is_multiple_of(num_experts) {
                    return self.load_switch_linear(prefix);
                }
                let weight_file = File::open(&self.shards[w_loc.meta.shard_idx].path)?;
                set_fd_nocache(&weight_file);
                let offload = OffloadSwitchLinear::new(
                    OffloadExpertSource::Safetensors {
                        weight_file: Arc::new(weight_file),
                        weight_offset: w_loc.byte_start as u64,
                        weight_expert_bytes: w_loc.meta.nbytes / num_experts,
                        weight_dtype: w_loc.meta.dtype,
                        weight_expert_shape: w_loc.meta.shape[1..].to_vec(),
                        scales_file: None,
                        scales_offset: 0,
                        scales_expert_bytes: 0,
                        scales_dtype: Dtype::BFloat16,
                        scales_expert_shape: Vec::new(),
                        biases_file: None,
                        biases_offset: 0,
                        biases_expert_bytes: 0,
                        biases_dtype: Dtype::BFloat16,
                        biases_expert_shape: Vec::new(),
                        num_experts,
                        in_dims,
                        out_dims,
                        group_size: 64,
                        bits: 16,
                        mode: QuantMode::Affine,
                    },
                    slot_capacity,
                )?;
                Ok(SwitchLinear::Offload(offload))
            }
            LinearWeightKind::Quantized {
                bits,
                group_size,
                mode,
                has_biases,
                has_global_scale,
                ..
            } => {
                let w_key = format!("{prefix}.weight");
                let s_key = format!("{prefix}.scales");
                let w_loc = self.tensors.get(&w_key).ok_or_else(|| {
                    MlxError::Safetensors(format!("missing weight tensor '{w_key}'"))
                })?;
                let s_loc = self.tensors.get(&s_key).ok_or_else(|| {
                    MlxError::Safetensors(format!("missing scales tensor '{s_key}'"))
                })?;
                if w_loc.meta.shape.len() != 3 || s_loc.meta.shape.len() != 3 {
                    return self.load_switch_linear(prefix);
                }
                let num_experts = w_loc.meta.shape[0] as usize;
                if slot_capacity >= num_experts || num_experts == 0 {
                    return self.load_switch_linear(prefix);
                }
                if mode == QuantMode::Nvfp4 && has_global_scale {
                    let weight = self.load_tensor(&w_key)?;
                    let scales = self.load_tensor(&s_key)?;
                    let biases = if has_biases {
                        Some(self.load_tensor(&format!("{prefix}.biases"))?)
                    } else {
                        None
                    };
                    let global_scale = Some(self.load_tensor(&format!("{prefix}.global_scale"))?);
                    let offload = OffloadSwitchLinear::new(
                        OffloadExpertSource::InMemoryQuantized {
                            weight,
                            scales,
                            biases,
                            global_scale,
                            group_size,
                            bits,
                            mode,
                        },
                        slot_capacity,
                    )?;
                    return Ok(SwitchLinear::Offload(offload));
                }
                if !w_loc.meta.nbytes.is_multiple_of(num_experts)
                    || !s_loc.meta.nbytes.is_multiple_of(num_experts)
                {
                    return self.load_switch_linear(prefix);
                }
                let out_dims = w_loc.meta.shape[1] as usize;
                let in_dims = (s_loc.meta.shape[2] * group_size) as usize;
                let weight_file = File::open(&self.shards[w_loc.meta.shard_idx].path)?;
                set_fd_nocache(&weight_file);
                let scales_file = File::open(&self.shards[s_loc.meta.shard_idx].path)?;
                set_fd_nocache(&scales_file);
                let (biases_file, biases_offset, biases_expert_bytes, biases_dtype, biases_expert_shape) =
                    if has_biases {
                        let b_key = format!("{prefix}.biases");
                        let b_loc = self.tensors.get(&b_key).ok_or_else(|| {
                            MlxError::Safetensors(format!("missing biases tensor '{b_key}'"))
                        })?;
                        let bf = File::open(&self.shards[b_loc.meta.shard_idx].path)?;
                        set_fd_nocache(&bf);
                        (
                            Some(Arc::new(bf)),
                            b_loc.byte_start as u64,
                            b_loc.meta.nbytes / num_experts,
                            b_loc.meta.dtype,
                            b_loc.meta.shape[1..].to_vec(),
                        )
                    } else {
                        (None, 0, 0, Dtype::BFloat16, Vec::new())
                    };
                let offload = OffloadSwitchLinear::new(
                    OffloadExpertSource::Safetensors {
                        weight_file: Arc::new(weight_file),
                        weight_offset: w_loc.byte_start as u64,
                        weight_expert_bytes: w_loc.meta.nbytes / num_experts,
                        weight_dtype: w_loc.meta.dtype,
                        weight_expert_shape: w_loc.meta.shape[1..].to_vec(),
                        scales_file: Some(Arc::new(scales_file)),
                        scales_offset: s_loc.byte_start as u64,
                        scales_expert_bytes: s_loc.meta.nbytes / num_experts,
                        scales_dtype: s_loc.meta.dtype,
                        scales_expert_shape: s_loc.meta.shape[1..].to_vec(),
                        biases_file,
                        biases_offset,
                        biases_expert_bytes,
                        biases_dtype,
                        biases_expert_shape,
                        num_experts,
                        in_dims,
                        out_dims,
                        group_size,
                        bits,
                        mode,
                    },
                    slot_capacity,
                )?;
                Ok(SwitchLinear::Offload(offload))
            }
            LinearWeightKind::OqhV1 { .. } => self.load_switch_linear(prefix),
            LinearWeightKind::Trellis { .. } => Err(MlxError::InvalidArg(format!(
                "Trellis expert bank '{prefix}' must be loaded via load_trellis_experts / load_trellis_moe"
            ))),
        }
    }

    /// Loads an embedding table (`<prefix>.weight`, optional `.scales`/`.biases`)
    /// as [`MaybeQuantizedEmbedding`].
    pub fn load_embedding(&self, prefix: &str) -> Result<MaybeQuantizedEmbedding, MlxError> {
        match self.inspect_linear(prefix)? {
            LinearWeightKind::Dense { .. } => {
                let weight = self.load_tensor(&format!("{prefix}.weight"))?;
                Ok(MaybeQuantizedEmbedding::Dense(Embedding::from_weight(weight)))
            }
            LinearWeightKind::Quantized {
                bits,
                group_size,
                mode,
                has_biases,
                has_global_scale,
                ..
            } => {
                let weight = self.load_tensor(&format!("{prefix}.weight"))?;
                let scales = self.load_tensor(&format!("{prefix}.scales"))?;
                let biases = if has_biases {
                    Some(self.load_tensor(&format!("{prefix}.biases"))?)
                } else {
                    None
                };
                let global_scale = if mode == QuantMode::Nvfp4 && has_global_scale {
                    Some(self.load_tensor(&format!("{prefix}.global_scale"))?)
                } else {
                    None
                };
                Ok(MaybeQuantizedEmbedding::Quantized(
                    QuantizedEmbedding::from_parts_with_global_scale(
                        weight,
                        scales,
                        biases,
                        global_scale,
                        group_size,
                        bits,
                        mode,
                    ),
                ))
            }
            LinearWeightKind::OqhV1 { .. } | LinearWeightKind::Trellis { .. } => {
                Err(MlxError::InvalidArg(format!(
                    "embedding table '{prefix}' cannot use oQh/Trellis carrier"
                )))
            }
        }
    }

    fn resolve_quant_config(
        &self,
        prefix: &str,
        w_meta: &TensorMeta,
        s_meta: &TensorMeta,
        has_biases: bool,
    ) -> Result<QuantConfig, MlxError> {
        let elem_bits = (w_meta.dtype.item_size() * 8) as i64;
        let packed_last = *w_meta.shape.last().ok_or_else(|| {
            MlxError::Safetensors(format!("quantized weight '{}' has empty shape", w_meta.name))
        })? as i64;
        let groups_last = *s_meta.shape.last().ok_or_else(|| {
            MlxError::Safetensors(format!("quantized scales '{}' has empty shape", s_meta.name))
        })? as i64;

        if groups_last <= 0 || packed_last <= 0 {
            return Err(MlxError::Safetensors(format!(
                "invalid quantized shapes for '{prefix}': weight={:?}, scales={:?}",
                w_meta.shape, s_meta.shape
            )));
        }

        let total_bits = packed_last * elem_bits;
        if total_bits % groups_last != 0 {
            return Err(MlxError::Safetensors(format!(
                "packed bits ({total_bits}) not divisible by num_groups ({groups_last}) for '{prefix}'"
            )));
        }
        let bits_per_group = total_bits / groups_last;

        // 1. Exact per-module override in config.json (with bidirectional prefix aliases:
        //    `language_model.*`, `model.language_model.*` <-> `language_model.model.*`, `model.*`).
        let cfg_hint = self
            .lookup_per_module_quant(prefix)
            .or(self.default_quant);

        if !has_biases {
            // Symmetric floating-point quantization (`nvfp4`, `mxfp4`, `mxfp8`):
            // all three have mutually exclusive `bits_per_group = group_size * bits`:
            //   - nvfp4: gs=16, bits=4  -> 64
            //   - mxfp4: gs=32, bits=4  -> 128
            //   - mxfp8: gs=32, bits=8  -> 256
            if let Some(hint) = cfg_hint {
                let expected = (hint.group_size as i64) * (hint.bits as i64);
                let mode_valid = match hint.mode {
                    QuantMode::Nvfp4 => hint.group_size == 16 && hint.bits == 4,
                    QuantMode::Mxfp4 => hint.group_size == 32 && hint.bits == 4,
                    QuantMode::Mxfp8 => hint.group_size == 32 && hint.bits == 8,
                    QuantMode::Affine => false,
                };
                if mode_valid && expected == bits_per_group {
                    return Ok(hint);
                }
            }
            match bits_per_group {
                64 => {
                    return Ok(QuantConfig {
                        bits: 4,
                        group_size: 16,
                        mode: QuantMode::Nvfp4,
                    });
                }
                128 => {
                    return Ok(QuantConfig {
                        bits: 4,
                        group_size: 32,
                        mode: QuantMode::Mxfp4,
                    });
                }
                256 => {
                    return Ok(QuantConfig {
                        bits: 8,
                        group_size: 32,
                        mode: QuantMode::Mxfp8,
                    });
                }
                _ => {}
            }
        }

        if let Some(hint) = cfg_hint {
            let expected = (hint.group_size as i64) * (hint.bits as i64);
            let mode = if has_biases {
                QuantMode::Affine
            } else {
                hint.mode
            };
            if expected == bits_per_group {
                return Ok(QuantConfig {
                    bits: hint.bits,
                    group_size: hint.group_size,
                    mode,
                });
            }
            // Group size matches, infer exact bit width for mixed-precision affine layer
            // (including 5-bit used extensively by oQ4e / oQ6e checkpoints).
            if has_biases && hint.group_size > 0 && bits_per_group % (hint.group_size as i64) == 0 {
                let inferred_bits = (bits_per_group / (hint.group_size as i64)) as i32;
                if matches!(inferred_bits, 2 | 3 | 4 | 5 | 6 | 8) {
                    return Ok(QuantConfig {
                        bits: inferred_bits,
                        group_size: hint.group_size,
                        mode: QuantMode::Affine,
                    });
                }
            }
        }

        // 2. Heuristic fallback when no config.json metadata exists.
        let mode = if has_biases {
            QuantMode::Affine
        } else {
            QuantMode::Mxfp4
        };
        for gs in [64i64, 32, 128] {
            if bits_per_group % gs == 0 {
                let b = (bits_per_group / gs) as i32;
                if matches!(b, 2 | 3 | 4 | 5 | 6 | 8) {
                    return Ok(QuantConfig {
                        bits: b,
                        group_size: gs as i32,
                        mode,
                    });
                }
            }
        }

        Err(MlxError::Safetensors(format!(
            "unable to deduce (bits, group_size) for '{prefix}' with bits_per_group={bits_per_group}"
        )))
    }

    fn lookup_per_module_quant(&self, prefix: &str) -> Option<QuantConfig> {
        if let Some(&cfg) = self.per_module_quant.get(prefix) {
            return Some(cfg);
        }
        if let Some(stripped) = prefix.strip_prefix("language_model.")
            && let Some(&cfg) = self.per_module_quant.get(stripped)
        {
            return Some(cfg);
        }
        if let Some(rest) = prefix.strip_prefix("model.language_model.") {
            let alt = format!("language_model.model.{rest}");
            if let Some(&cfg) = self.per_module_quant.get(&alt) {
                return Some(cfg);
            }
            if let Some(&cfg) = self.per_module_quant.get(&format!("model.{rest}")) {
                return Some(cfg);
            }
            if let Some(&cfg) = self.per_module_quant.get(rest) {
                return Some(cfg);
            }
        }
        if let Some(rest) = prefix.strip_prefix("language_model.model.") {
            let alt = format!("model.language_model.{rest}");
            if let Some(&cfg) = self.per_module_quant.get(&alt) {
                return Some(cfg);
            }
            if let Some(&cfg) = self.per_module_quant.get(&format!("model.{rest}")) {
                return Some(cfg);
            }
            if let Some(&cfg) = self.per_module_quant.get(rest) {
                return Some(cfg);
            }
        }
        if let Some(rest) = prefix.strip_prefix("model.") {
            if let Some(&cfg) = self.per_module_quant.get(rest) {
                return Some(cfg);
            }
            if let Some(&cfg) = self.per_module_quant.get(&format!("language_model.model.{rest}")) {
                return Some(cfg);
            }
        }
        let with_lm = format!("language_model.{prefix}");
        self.per_module_quant.get(&with_lm).copied()
    }
}

fn discover_shard_files(dir: &Path) -> Result<Vec<PathBuf>, MlxError> {
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let text = fs::read_to_string(&index_path)?;
        let val: serde_json::Value = serde_json::from_str(&text)?;
        if let Some(weight_map) = val.get("weight_map").and_then(|v| v.as_object()) {
            let mut names: Vec<String> = weight_map
                .values()
                .filter_map(|v| v.as_str().map(String::from))
                .collect();
            names.sort();
            names.dedup();
            let paths: Vec<PathBuf> = names.into_iter().map(|n| dir.join(n)).collect();
            if paths.iter().all(|p| p.is_file()) && !paths.is_empty() {
                return Ok(paths);
            }
        }
    }

    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_file() && p.extension().is_some_and(|ext| ext == "safetensors") {
            files.push(p);
        }
    }
    files.sort();
    Ok(files)
}

fn load_quant_metadata_from_dir(dir: &Path) -> (Option<QuantConfig>, HashMap<String, QuantConfig>) {
    let cfg_path = dir.join("config.json");
    let Ok(text) = fs::read_to_string(cfg_path) else {
        return (None, HashMap::new());
    };
    let Ok(root) = serde_json::from_str::<serde_json::Value>(&text) else {
        return (None, HashMap::new());
    };

    let mut default_quant = None;
    let mut per_module = HashMap::new();

    for key in ["quantization", "quantization_config"] {
        if let Some(obj) = root.get(key).and_then(|v| v.as_object()) {
            parse_quant_object(obj, &mut default_quant, &mut per_module);
        }
    }
    // Also check nested `text_config.quantization` if top-level is absent.
    if default_quant.is_none()
        && let Some(tc) = root.get("text_config").and_then(|v| v.as_object())
    {
        for key in ["quantization", "quantization_config"] {
            if let Some(obj) = tc.get(key).and_then(|v| v.as_object()) {
                parse_quant_object(obj, &mut default_quant, &mut per_module);
            }
        }
    }

    (default_quant, per_module)
}

fn parse_quant_object(
    obj: &serde_json::Map<String, serde_json::Value>,
    default_quant: &mut Option<QuantConfig>,
    per_module: &mut HashMap<String, QuantConfig>,
) {
    let top_bits = obj.get("bits").and_then(|v| v.as_i64()).map(|v| v as i32);
    let top_gs = obj
        .get("group_size")
        .and_then(|v| v.as_i64())
        .map(|v| v as i32);
    let top_mode = obj
        .get("mode")
        .and_then(|v| v.as_str())
        .and_then(|s| QuantMode::parse(s).ok())
        .unwrap_or_else(|| {
            if top_gs == Some(16) && top_bits == Some(4) {
                QuantMode::Nvfp4
            } else {
                QuantMode::Affine
            }
        });

    if let (Some(bits), Some(group_size)) = (top_bits, top_gs) {
        *default_quant = Some(QuantConfig {
            bits,
            group_size,
            mode: top_mode,
        });
    }

    for (k, v) in obj {
        if let Some(sub) = v.as_object() {
            let bits = sub
                .get("bits")
                .and_then(|x| x.as_i64())
                .map(|x| x as i32)
                .or(top_bits);
            let group_size = sub
                .get("group_size")
                .and_then(|x| x.as_i64())
                .map(|x| x as i32)
                .or(top_gs);
            let mode = sub
                .get("mode")
                .and_then(|x| x.as_str())
                .and_then(|s| QuantMode::parse(s).ok())
                .unwrap_or_else(|| {
                    if group_size == Some(16) && bits == Some(4) {
                        QuantMode::Nvfp4
                    } else {
                        top_mode
                    }
                });
            if let (Some(bits), Some(group_size)) = (bits, group_size) {
                per_module.insert(
                    k.clone(),
                    QuantConfig {
                        bits,
                        group_size,
                        mode,
                    },
                );
            }
        }
    }
}
