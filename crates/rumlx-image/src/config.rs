use std::fs;
use std::path::{Path, PathBuf};

use rumlx_core::{
    ArchitectureId, CoreError, GIB, GraphEdge, GraphNode, HardwareProfile, MIB, MemoryBudget,
    ModelEntry, ModelFactory, ModelGraphSpec, ModelKind,
};
use rumlx_mlx::{Dtype, MlxArray, MlxError, QuantConfig, QuantMode, ops};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::lora::LoraSpec;

/// Canonical runtime errors for `rumlx-image`.
#[derive(Debug, Error)]
pub enum ImageError {
    #[error("mlx error: {0}")]
    Mlx(#[from] MlxError),

    #[error("core error: {0}")]
    Core(#[from] CoreError),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("image codec error: {0}")]
    ImageCodec(String),

    #[error("invalid request: {0}")]
    InvalidRequest(String),

    #[error("generation cancelled at step {step}/{total_steps}")]
    Cancelled { step: usize, total_steps: usize },

    #[error("{0}")]
    Other(String),
}

/// Official `Qwen-Image-2.1-Turbo` default step count (all 8 `sample_sigmas` nodes,
/// matching `3rd/mflux/src/mflux/models/qwen21/model/qwen21_scheduler.py:94,134`).
pub const QWEN21_TURBO_DEFAULT_STEPS: usize = 8;

/// Fast interpolated step count for `Qwen-Image-2.1-Turbo` (4 evenly spaced nodes along the
/// 8-node curve: `[1.0, 0.95418, 0.89508, 0.704534, 0.0]`).
pub const QWEN21_TURBO_FAST_STEPS: usize = 4;

/// DiT quantization setting selected via `effective_params["quantize"]`.
///
/// Matches `mflux` Qwen-Image-2.1 (`-q 4`, `-q 6`, `-q 8`, unquantized BF16, or `"auto"`
/// RAM-adaptive selection). Note that the Qwen3-VL-8B text encoder is NEVER quantized
/// (`skip_quantization = true`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuantizeOption {
    #[default]
    Q4,
    Q6,
    Q8,
    None,
}

impl QuantizeOption {
    /// Selects a RAM-appropriate quantization tier for `QwenImage21Transformer2DModel`:
    /// - `< 20 GiB` (16 GB Macs): `Q4` (~3.95 GiB)
    /// - `20..32 GiB` (24 GB Macs): `Q6` (~5.65 GiB)
    /// - `32..64 GiB` (32–48 GB Macs): `Q8` (~7.30 GiB)
    /// - `>= 64 GiB` (64–128+ GB Macs): `None` (BF16 ~13.6 GiB, fastest and highest quality on Apple Silicon)
    pub const fn for_total_ram(total_ram_bytes: u64) -> Self {
        if total_ram_bytes >= 64 * GIB {
            Self::None
        } else if total_ram_bytes >= 32 * GIB {
            Self::Q8
        } else if total_ram_bytes >= 20 * GIB {
            Self::Q6
        } else {
            Self::Q4
        }
    }

    /// Parses `effective_params["quantize"]` (`4 | 6 | 8 | "none" | "auto" | 0 | null`),
    /// defaulting to `Q4` when omitted or `"auto"` without hardware context.
    pub fn from_params(params: &Value) -> Result<Self, CoreError> {
        let Some(val) = params.get("quantize") else {
            return Ok(Self::Q4);
        };
        if val.is_null() {
            return Ok(Self::Q4);
        }
        if let Some(n) = val.as_u64() {
            return match n {
                4 => Ok(Self::Q4),
                6 => Ok(Self::Q6),
                8 => Ok(Self::Q8),
                0 => Ok(Self::None),
                other => Err(CoreError::InvalidConfig(format!(
                    "unsupported image quantize bits `{other}`; expected 4, 6, 8, \"none\", or \"auto\""
                ))),
            };
        }
        if let Some(b) = val.as_bool() {
            return if !b {
                Ok(Self::None)
            } else {
                Ok(Self::Q4)
            };
        }
        if let Some(s) = val.as_str() {
            return match s.trim().to_ascii_lowercase().as_str() {
                "4" | "q4" | "4bit" | "4-bit" => Ok(Self::Q4),
                "6" | "q6" | "6bit" | "6-bit" => Ok(Self::Q6),
                "8" | "q8" | "8bit" | "8-bit" => Ok(Self::Q8),
                "none" | "bf16" | "fp16" | "0" | "false" => Ok(Self::None),
                "auto" => Ok(Self::Q4),
                other => Err(CoreError::InvalidConfig(format!(
                    "unsupported image quantize setting `{other}`; expected 4, 6, 8, \"none\", or \"auto\""
                ))),
            };
        }
        Err(CoreError::InvalidConfig(format!(
            "invalid image quantize value: {val}"
        )))
    }

    /// Resolves `effective_params["quantize"]` with hardware-aware auto-selection when
    /// `"quantize"` is `"auto"` or omitted.
    pub fn resolve(hw: &HardwareProfile, params: &Value) -> Result<Self, CoreError> {
        match params.get("quantize") {
            None => Ok(Self::for_total_ram(hw.total_ram_bytes)),
            Some(v) if v.is_null() => Ok(Self::for_total_ram(hw.total_ram_bytes)),
            Some(v)
                if v.as_str()
                    .is_some_and(|s| s.trim().eq_ignore_ascii_case("auto")) =>
            {
                Ok(Self::for_total_ram(hw.total_ram_bytes))
            }
            Some(_) => Self::from_params(params),
        }
    }

    /// Returns the MLX affine quantization config (`group_size = 64`), or `None` for BF16.
    pub const fn quant_config(self) -> Option<QuantConfig> {
        match self {
            Self::Q4 => Some(QuantConfig {
                bits: 4,
                group_size: 64,
                mode: QuantMode::Affine,
            }),
            Self::Q6 => Some(QuantConfig {
                bits: 6,
                group_size: 64,
                mode: QuantMode::Affine,
            }),
            Self::Q8 => Some(QuantConfig {
                bits: 8,
                group_size: 64,
                mode: QuantMode::Affine,
            }),
            Self::None => None,
        }
    }

    pub const fn bits(self) -> Option<i32> {
        match self {
            Self::Q4 => Some(4),
            Self::Q6 => Some(6),
            Self::Q8 => Some(8),
            Self::None => None,
        }
    }
}

/// Compute precision tier for DiT attention/FFN sub-modules and VAE execution.
///
/// Aligns with `3rd/mflux/src/mflux/models/common/compute_precision/compute_precision.py`:
/// - `Bf16` (default on M3/M4/M5+): native BF16 throughout, no clipping required.
/// - `Fp16` (fast path on M1/M2): runs Attention/FFN weights & activations in FP16 while
///   keeping the residual stream, AdaLN, and LayerNorms in BF16 (clamping module outputs to
///   `[-65504.0, 65504.0]` before returning to the residual stream to prevent `inf` overflow).
/// - `F32`: full float32 compute (also selectable for VAE load-time weight widening).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ComputePrecision {
    #[default]
    Bf16,
    Fp16,
    F32,
}

impl ComputePrecision {
    /// Maximum finite FP16 magnitude (`65504.0`) used to guard the residual stream.
    pub const FP16_MAX: f32 = 65_504.0;

    /// Selects the hardware-optimal default compute precision:
    /// `Fp16` on Apple M1/M2 (faster native FP16 ALU), `Bf16` on M3/M4/M5+.
    pub fn for_hardware(hw: &HardwareProfile) -> Self {
        if !hw.has_metal4_nax {
            let chip = hw.chip_name.to_ascii_uppercase();
            if chip.contains("M1") || chip.contains("M2") {
                return Self::Fp16;
            }
        }
        Self::Bf16
    }

    pub fn parse_str(raw: &str, hw: Option<&HardwareProfile>) -> Result<Self, CoreError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "fp16" | "f16" | "float16" => Ok(Self::Fp16),
            "fp32" | "f32" | "float32" => Ok(Self::F32),
            "auto" | "" => Ok(hw.map(Self::for_hardware).unwrap_or(Self::Bf16)),
            other => Err(CoreError::InvalidConfig(format!(
                "unsupported compute_precision `{other}`; expected \"bf16\", \"fp16\", \"f32\", or \"auto\""
            ))),
        }
    }

    pub fn resolve(hw: &HardwareProfile, params: &Value) -> Result<Self, CoreError> {
        if let Some(raw) = params.get("compute_precision").and_then(Value::as_str) {
            return Self::parse_str(raw, Some(hw));
        }
        Ok(Self::for_hardware(hw))
    }

    pub fn resolve_vae(params: &Value) -> Result<Self, CoreError> {
        if let Some(raw) = params.get("vae_precision").and_then(Value::as_str) {
            return Self::parse_str(raw, None);
        }
        // Default BF16 matches on-disk BF16 VAE weights with zero hot-path cast overhead
        // and fits within the 700 MiB `VAE_RESIDENT_BYTES` budget.
        Ok(Self::Bf16)
    }

    pub const fn dtype(self) -> Dtype {
        match self {
            Self::Bf16 => Dtype::BFloat16,
            Self::Fp16 => Dtype::Float16,
            Self::F32 => Dtype::Float32,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
            Self::F32 => "f32",
        }
    }

    /// Casts a floating activation into this compute precision (no-op if already matching).
    pub fn to_compute(self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let target = self.dtype();
        if x.dtype() == target {
            Ok(x.clone())
        } else {
            x.astype(target)
        }
    }

    /// Returns a compute-precision module output back to `stream_dtype`, clamping FP16 outputs
    /// to `[-65504.0, 65504.0]` so local overflow never injects `inf` into the residual stream.
    pub fn to_stream(self, x: &MlxArray, stream_dtype: Dtype) -> Result<MlxArray, MlxError> {
        let guarded = if self == Self::Fp16 {
            let lo = MlxArray::from_f32(-Self::FP16_MAX).astype(Dtype::Float16)?;
            let hi = MlxArray::from_f32(Self::FP16_MAX).astype(Dtype::Float16)?;
            ops::clip(x, Some(&lo), Some(&hi))?
        } else {
            x.clone()
        };
        if guarded.dtype() == stream_dtype {
            Ok(guarded)
        } else {
            guarded.astype(stream_dtype)
        }
    }
}

/// Behavior when `guidance > 1.0` is supplied on a distilled `Qwen-Image-2.1-Turbo` checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurboGuidancePolicy {
    /// Log a warning (Turbo is distilled for `guidance = 1.0`) and execute CFG as requested.
    #[default]
    WarnAndAllow,
    /// Log a warning and force `guidance = 1.0` (skip unconditional branch).
    WarnAndDisable,
    /// Strictly reject `guidance > 1.0` with `ImageError::InvalidRequest` (matches `mflux`).
    Reject,
}

impl TurboGuidancePolicy {
    pub fn from_params(params: &Value) -> Result<Self, CoreError> {
        let Some(raw) = params.get("turbo_guidance_policy").and_then(Value::as_str) else {
            return Ok(Self::WarnAndAllow);
        };
        match raw.trim().to_ascii_lowercase().as_str() {
            "warn_and_allow" | "allow" | "warn" => Ok(Self::WarnAndAllow),
            "warn_and_disable" | "disable" | "clamp" => Ok(Self::WarnAndDisable),
            "reject" | "strict" | "error" => Ok(Self::Reject),
            other => Err(CoreError::InvalidConfig(format!(
                "unknown turbo_guidance_policy `{other}`; expected \"warn_and_allow\", \"warn_and_disable\", or \"reject\""
            ))),
        }
    }
}

/// Residency policy for the unquantized BF16 Qwen3-VL-8B text encoder (`skip_quantization = true`).
///
/// Aligns with `docs/superpowers/specs/2026-12-12-rumlx-architecture-design.md` §6.2:
/// - `>= 48 GiB` RAM: [`TextEncoderPolicy::Resident`] (keep resident for maximum speed)
/// - `32..48 GiB` RAM (32–36 GB Macs): [`TextEncoderPolicy::UnloadAfterEncode`] (stream BF16 text encoder layers on cache miss and clear MLX caches after prompt encoding while DiT + VAE remain resident)
/// - `< 32 GiB` RAM (≤24 GB Macs): [`TextEncoderPolicy::SsdLayerStream`] (layer-by-layer streaming from safetensors with tighter workspace/cache caps, aligned with `mflux` `Streamer(cycle=False)`)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextEncoderPolicy {
    Resident,
    UnloadAfterEncode,
    SsdLayerStream,
}

impl TextEncoderPolicy {
    /// Selects the hardware-appropriate text encoder policy purely from host RAM.
    pub const fn for_total_ram(total_ram_bytes: u64) -> Self {
        if total_ram_bytes >= 48 * GIB {
            Self::Resident
        } else if total_ram_bytes >= 32 * GIB {
            Self::UnloadAfterEncode
        } else {
            Self::SsdLayerStream
        }
    }

    /// Resolves the policy from `effective_params["text_encoder_policy"]` when explicitly set,
    /// falling back to [`Self::for_total_ram`].
    pub fn resolve(hw: &HardwareProfile, params: &Value) -> Result<Self, CoreError> {
        if let Some(raw) = params.get("text_encoder_policy").and_then(Value::as_str) {
            return match raw.trim().to_ascii_lowercase().as_str() {
                "resident" => Ok(Self::Resident),
                "unload_after_encode" | "unload" => Ok(Self::UnloadAfterEncode),
                "ssd_layer_stream" | "stream" | "ssd" => Ok(Self::SsdLayerStream),
                "auto" | "" => Ok(Self::for_total_ram(hw.total_ram_bytes)),
                other => Err(CoreError::InvalidConfig(format!(
                    "unknown text_encoder_policy `{other}`"
                ))),
            };
        }
        Ok(Self::for_total_ram(hw.total_ram_bytes))
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::UnloadAfterEncode => "unload_after_encode",
            Self::SsdLayerStream => "ssd_layer_stream",
        }
    }
}

/// Top-level `model_index.json` metadata for `QwenImage21Pipeline`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelIndexConfig {
    #[serde(default)]
    pub _class_name: String,
    #[serde(default)]
    pub sample_sigmas: Option<Vec<f32>>,
}

/// `transformer/config.json` for `QwenImage21Transformer2DModel`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerConfig {
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    #[serde(default = "default_out_channels")]
    pub out_channels: usize,
    #[serde(default = "default_num_layers")]
    pub num_layers: usize,
    #[serde(default = "default_attention_head_dim")]
    pub attention_head_dim: usize,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_context_in_dim")]
    pub context_in_dim: usize,
    #[serde(default = "default_mlp_ratio")]
    pub mlp_ratio: usize,
    #[serde(default = "default_axes_dims_rope")]
    pub axes_dims_rope: [usize; 3],
    #[serde(default = "default_causal_condition")]
    pub causal_condition: bool,
    #[serde(default = "default_eps")]
    pub eps: f32,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
}

impl Default for TransformerConfig {
    fn default() -> Self {
        Self {
            in_channels: default_in_channels(),
            out_channels: default_out_channels(),
            num_layers: default_num_layers(),
            attention_head_dim: default_attention_head_dim(),
            num_attention_heads: default_num_attention_heads(),
            context_in_dim: default_context_in_dim(),
            mlp_ratio: default_mlp_ratio(),
            axes_dims_rope: default_axes_dims_rope(),
            causal_condition: default_causal_condition(),
            eps: default_eps(),
            patch_size: default_patch_size(),
        }
    }
}

impl TransformerConfig {
    pub const fn inner_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }
}

fn default_in_channels() -> usize {
    64
}
fn default_out_channels() -> usize {
    64
}
fn default_num_layers() -> usize {
    32
}
fn default_attention_head_dim() -> usize {
    128
}
fn default_num_attention_heads() -> usize {
    32
}
fn default_context_in_dim() -> usize {
    4096
}
fn default_mlp_ratio() -> usize {
    3
}
fn default_axes_dims_rope() -> [usize; 3] {
    [16, 56, 56]
}
fn default_causal_condition() -> bool {
    true
}
fn default_eps() -> f32 {
    1e-6
}
fn default_patch_size() -> usize {
    1
}

/// `scheduler/scheduler_config.json` for `FlowMatchEulerDiscreteScheduler`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerConfig {
    #[serde(default = "default_num_train_timesteps")]
    pub num_train_timesteps: usize,
    #[serde(default = "default_shift")]
    pub shift: f32,
    #[serde(default)]
    pub use_dynamic_shifting: bool,
    #[serde(default = "default_base_shift")]
    pub base_shift: f32,
    #[serde(default = "default_max_shift")]
    pub max_shift: f32,
    #[serde(default = "default_base_image_seq_len")]
    pub base_image_seq_len: usize,
    #[serde(default = "default_max_image_seq_len")]
    pub max_image_seq_len: usize,
    #[serde(default)]
    pub shift_terminal: Option<f32>,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            num_train_timesteps: default_num_train_timesteps(),
            shift: default_shift(),
            use_dynamic_shifting: false,
            base_shift: default_base_shift(),
            max_shift: default_max_shift(),
            base_image_seq_len: default_base_image_seq_len(),
            max_image_seq_len: default_max_image_seq_len(),
            shift_terminal: None,
        }
    }
}

fn default_num_train_timesteps() -> usize {
    1000
}
fn default_shift() -> f32 {
    1.0
}
fn default_base_shift() -> f32 {
    0.5
}
fn default_max_shift() -> f32 {
    0.9
}
fn default_base_image_seq_len() -> usize {
    256
}
fn default_max_image_seq_len() -> usize {
    8192
}

/// `vae/config.json` for `AutoencoderKLQwenImage21`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaeConfig {
    #[serde(default = "default_vae_base_dim")]
    pub base_dim: usize,
    #[serde(default = "default_vae_decoder_base_dim")]
    pub decoder_base_dim: usize,
    #[serde(default = "default_vae_dim_mult")]
    pub dim_mult: Vec<usize>,
    #[serde(default = "default_vae_in_channels")]
    pub in_channels: usize,
    #[serde(default = "default_vae_out_channels")]
    pub out_channels: usize,
    #[serde(default = "default_vae_num_res_blocks")]
    pub num_res_blocks: usize,
    #[serde(default = "default_vae_z_dim")]
    pub z_dim: usize,
    #[serde(default = "default_vae_scale_factor_spatial")]
    pub scale_factor_spatial: usize,
    #[serde(default = "default_vae_is_residual")]
    pub is_residual: bool,
    #[serde(default)]
    pub patch_size: Option<usize>,
    #[serde(default = "default_vae_temporal_downsample", alias = "temporal_downsample")]
    pub temperal_downsample: Vec<bool>,
    #[serde(default = "default_vae_latents_mean")]
    pub latents_mean: Vec<f32>,
    #[serde(default = "default_vae_latents_std")]
    pub latents_std: Vec<f32>,
}

impl Default for VaeConfig {
    fn default() -> Self {
        Self {
            base_dim: default_vae_base_dim(),
            decoder_base_dim: default_vae_decoder_base_dim(),
            dim_mult: default_vae_dim_mult(),
            in_channels: default_vae_in_channels(),
            out_channels: default_vae_out_channels(),
            num_res_blocks: default_vae_num_res_blocks(),
            z_dim: default_vae_z_dim(),
            scale_factor_spatial: default_vae_scale_factor_spatial(),
            is_residual: default_vae_is_residual(),
            patch_size: None,
            temperal_downsample: default_vae_temporal_downsample(),
            latents_mean: default_vae_latents_mean(),
            latents_std: default_vae_latents_std(),
        }
    }
}

fn default_vae_base_dim() -> usize {
    96
}
fn default_vae_decoder_base_dim() -> usize {
    144
}
fn default_vae_dim_mult() -> Vec<usize> {
    vec![1, 2, 4, 8, 8]
}
fn default_vae_in_channels() -> usize {
    4
}
fn default_vae_out_channels() -> usize {
    4
}
fn default_vae_num_res_blocks() -> usize {
    2
}
fn default_vae_z_dim() -> usize {
    64
}
fn default_vae_scale_factor_spatial() -> usize {
    16
}
fn default_vae_is_residual() -> bool {
    true
}
fn default_vae_temporal_downsample() -> Vec<bool> {
    vec![false, true, true, true]
}
fn default_vae_latents_mean() -> Vec<f32> {
    vec![0.0; 64]
}
fn default_vae_latents_std() -> Vec<f32> {
    vec![1.0; 64]
}

/// `text_encoder/config.json` (`text_config` section for Qwen3-VL-8B language backbone).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextEncoderFileConfig {
    #[serde(default)]
    pub text_config: TextEncoderConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextEncoderConfig {
    #[serde(default = "default_te_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_te_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_te_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_te_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_te_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_te_num_kv_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_te_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_te_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_te_max_pos")]
    pub max_position_embeddings: usize,
}

impl Default for TextEncoderConfig {
    fn default() -> Self {
        Self {
            vocab_size: default_te_vocab_size(),
            hidden_size: default_te_hidden_size(),
            intermediate_size: default_te_intermediate_size(),
            num_hidden_layers: default_te_num_hidden_layers(),
            num_attention_heads: default_te_num_attention_heads(),
            num_key_value_heads: default_te_num_kv_heads(),
            head_dim: default_te_head_dim(),
            rope_theta: default_te_rope_theta(),
            rms_norm_eps: default_eps(),
            max_position_embeddings: default_te_max_pos(),
        }
    }
}

fn default_te_vocab_size() -> usize {
    151_936
}
fn default_te_hidden_size() -> usize {
    4096
}
fn default_te_intermediate_size() -> usize {
    12_288
}
fn default_te_num_hidden_layers() -> usize {
    36
}
fn default_te_num_attention_heads() -> usize {
    32
}
fn default_te_num_kv_heads() -> usize {
    8
}
fn default_te_head_dim() -> usize {
    128
}
fn default_te_rope_theta() -> f32 {
    5_000_000.0
}
fn default_te_max_pos() -> usize {
    262_144
}

/// Complete parsed configuration bundle for a local `Qwen-Image-2.1` checkpoint directory.
#[derive(Debug, Clone)]
pub struct QwenImage21Config {
    pub model_dir: PathBuf,
    pub model_index: ModelIndexConfig,
    pub transformer: TransformerConfig,
    pub vae: VaeConfig,
    pub text_encoder: TextEncoderConfig,
    pub scheduler: SchedulerConfig,
}

impl QwenImage21Config {
    pub fn load_from_dir(model_dir: impl AsRef<Path>) -> Result<Self, ImageError> {
        let dir = model_dir.as_ref();
        let model_index: ModelIndexConfig = read_json_file(&dir.join("model_index.json"))?;
        let transformer: TransformerConfig =
            read_json_file(&dir.join("transformer").join("config.json"))?;
        let vae: VaeConfig = read_json_file(&dir.join("vae").join("config.json"))?;
        let text_file: TextEncoderFileConfig =
            read_json_file(&dir.join("text_encoder").join("config.json"))?;
        let scheduler: SchedulerConfig =
            read_json_file(&dir.join("scheduler").join("scheduler_config.json"))
                .unwrap_or_default();

        Ok(Self {
            model_dir: dir.to_path_buf(),
            model_index,
            transformer,
            vae,
            text_encoder: text_file.text_config,
            scheduler,
        })
    }

    pub fn is_turbo(&self) -> bool {
        self.model_index
            .sample_sigmas
            .as_ref()
            .is_some_and(|s| !s.is_empty())
    }
}

fn read_json_file<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, ImageError> {
    let bytes = fs::read(path)?;
    Ok(serde_json::from_slice(&bytes)?)
}

/// Runtime knobs resolved from `effective_params` and host hardware.
#[derive(Debug, Clone)]
pub struct ImageRuntimeOptions {
    pub quantize: QuantizeOption,
    pub compute_precision: ComputePrecision,
    pub vae_precision: ComputePrecision,
    pub text_encoder_policy: TextEncoderPolicy,
    /// Whether Qwen3-VL text encoder applies the final `self.norm` RMSNorm.
    ///
    /// Defaults to `false` (pre-final-norm features), aligned with official Diffusers,
    /// ComfyUI, and `mflux` `QwenImage21Edit` (`VALIDATION.md:74`). Set `true` for legacy
    /// `mflux` `text_mode = True` golden compatibility.
    pub apply_final_norm: bool,
    pub turbo_guidance_policy: TurboGuidancePolicy,
    pub default_width: u32,
    pub default_height: u32,
    pub default_steps: usize,
    pub default_guidance: f32,
    pub low_memory_vae: bool,
    pub prompt_cache_capacity: usize,
    pub max_in_flight: usize,
    /// Optional FBCache first-block relative-L1 threshold (disabled by default for Turbo / `<= 8` steps).
    pub step_cache_threshold: Option<f32>,
    /// Optional TeaCache schedule reuse ratio in `(0, 1)`.
    pub step_cache_ratio: Option<f32>,
    /// Optional default CFG truncation fraction in `(0, 1]`.
    pub cfg_end: Option<f32>,
    /// Optional LoRA adapters baked offline into DiT linear weights at load time.
    pub lora_specs: Vec<LoraSpec>,
    /// Enable MLX graph compilation (`CompiledFn`) for DiT steps, gated residuals, and Euler updates.
    pub compile_graphs: bool,
}

impl ImageRuntimeOptions {
    pub fn from_params(
        params: &Value,
        hw: &HardwareProfile,
        is_turbo: bool,
    ) -> Result<Self, CoreError> {
        let quantize = QuantizeOption::resolve(hw, params)?;
        let compute_precision = ComputePrecision::resolve(hw, params)?;
        let vae_precision = ComputePrecision::resolve_vae(params)?;
        let text_encoder_policy = TextEncoderPolicy::resolve(hw, params)?;
        let apply_final_norm = params
            .get("apply_final_norm")
            .or_else(|| params.get("text_encoder_apply_final_norm"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let turbo_guidance_policy = TurboGuidancePolicy::from_params(params)?;
        let default_width = params
            .get("width")
            .and_then(Value::as_u64)
            .map(|v| normalize_image_dimension(v.min(u32::MAX as u64) as u32))
            .unwrap_or(1024);
        let default_height = params
            .get("height")
            .and_then(Value::as_u64)
            .map(|v| normalize_image_dimension(v.min(u32::MAX as u64) as u32))
            .unwrap_or(1024);
        let default_steps = params
            .get("steps")
            .and_then(Value::as_u64)
            .map(|v| (v as usize).max(1))
            .unwrap_or(if is_turbo {
                QWEN21_TURBO_DEFAULT_STEPS
            } else {
                28
            });
        let default_guidance = params
            .get("guidance")
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .unwrap_or(if is_turbo { 1.0 } else { 4.0 });
        let low_memory_vae = params
            .get("low_memory_vae")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let prompt_cache_capacity = params
            .get("prompt_cache_capacity")
            .and_then(Value::as_u64)
            .map(|v| (v as usize).max(1))
            .unwrap_or(16);
        let max_in_flight = params
            .get("max_in_flight")
            .and_then(Value::as_u64)
            .map(|v| (v as usize).clamp(1, 4))
            .unwrap_or(1);
        let step_cache_threshold = params
            .get("step_cache_threshold")
            .and_then(Value::as_f64)
            .map(|v| v as f32);
        let step_cache_ratio = params
            .get("step_cache_ratio")
            .or_else(|| params.get("teacache_ratio"))
            .and_then(Value::as_f64)
            .map(|v| v as f32);
        let cfg_end = params
            .get("cfg_end")
            .and_then(Value::as_f64)
            .map(|v| v as f32);
        let lora_specs = parse_lora_specs(params)?;
        let compile_graphs = params
            .get("compile_graphs")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        Ok(Self {
            quantize,
            compute_precision,
            vae_precision,
            text_encoder_policy,
            apply_final_norm,
            turbo_guidance_policy,
            default_width,
            default_height,
            default_steps,
            default_guidance,
            low_memory_vae,
            prompt_cache_capacity,
            max_in_flight,
            step_cache_threshold,
            step_cache_ratio,
            cfg_end,
            lora_specs,
            compile_graphs,
        })
    }
}

fn parse_lora_specs(params: &Value) -> Result<Vec<LoraSpec>, CoreError> {
    let mut specs = Vec::new();
    if let Some(path_str) = params.get("lora_path").and_then(Value::as_str)
        && !path_str.trim().is_empty()
    {
        let scale = params
            .get("lora_scale")
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .unwrap_or(1.0);
        if !scale.is_finite() {
            return Err(CoreError::InvalidConfig("lora_scale must be finite".into()));
        }
        specs.push(LoraSpec::new(PathBuf::from(path_str.trim()), scale));
    }
    if let Some(paths_arr) = params.get("lora_paths").and_then(Value::as_array) {
        let scales_arr = params.get("lora_scales").and_then(Value::as_array);
        for (idx, p_val) in paths_arr.iter().enumerate() {
            let Some(p_str) = p_val.as_str() else {
                return Err(CoreError::InvalidConfig(format!(
                    "lora_paths[{idx}] must be a string"
                )));
            };
            if p_str.trim().is_empty() {
                continue;
            }
            let scale = scales_arr
                .and_then(|arr| arr.get(idx))
                .and_then(Value::as_f64)
                .map(|v| v as f32)
                .unwrap_or(1.0);
            if !scale.is_finite() {
                return Err(CoreError::InvalidConfig(format!(
                    "lora_scales[{idx}] must be finite"
                )));
            }
            specs.push(LoraSpec::new(PathBuf::from(p_str.trim()), scale));
        }
    }
    Ok(specs)
}

/// Static node IDs inside [`build_image_graph_spec`].
pub const GRAPH_NODE_TEXT_ENCODER: usize = 0;
pub const GRAPH_NODE_TRANSFORMER_FIRST: usize = 1;

/// Builds the immutable static architecture DAG for `QwenImage21Pipeline` served by `GET /api/graph`.
///
/// Layout:
/// - `0`: Qwen3-VL-8B TextEncoder (`skip_quantization = true`)
/// - `1..=num_layers`: 32 `QwenImage21Block`s (incremented once per block per denoising step)
/// - `1 + num_layers`: `AutoencoderKLQwenImage21` VAE decoder
pub fn build_image_graph_spec(model_id: &str, num_layers: usize) -> ModelGraphSpec {
    let mut nodes = Vec::with_capacity(num_layers + 2);
    let mut edges = Vec::with_capacity(num_layers + 1);

    nodes.push(GraphNode {
        id: GRAPH_NODE_TEXT_ENCODER,
        label: "Qwen3-VL-8B TextEnc (BF16)".to_string(),
        stage: "text_encoder".to_string(),
        layer_idx: None,
        layer_type: "TextEncoder".to_string(),
        num_experts: None,
        top_k: None,
    });

    for layer in 0..num_layers {
        let id = GRAPH_NODE_TRANSFORMER_FIRST + layer;
        nodes.push(GraphNode {
            id,
            label: format!("QwenImage21Block {layer:02}"),
            stage: "transformer".to_string(),
            layer_idx: Some(layer),
            layer_type: "QwenImage21Block".to_string(),
            num_experts: None,
            top_k: None,
        });
        edges.push(GraphEdge {
            from: id - 1,
            to: id,
            label: if layer == 0 {
                Some("prompt_embeds".to_string())
            } else {
                None
            },
        });
    }

    let vae_id = GRAPH_NODE_TRANSFORMER_FIRST + num_layers;
    nodes.push(GraphNode {
        id: vae_id,
        label: "AutoencoderKLQwenImage21 VAE".to_string(),
        stage: "vae".to_string(),
        layer_idx: None,
        layer_type: "VaeDecoder".to_string(),
        num_experts: None,
        top_k: None,
    });
    edges.push(GraphEdge {
        from: vae_id - 1,
        to: vae_id,
        label: Some("latents".to_string()),
    });

    ModelGraphSpec {
        model_id: model_id.to_string(),
        arch: ArchitectureId::QwenImage21.as_str().to_string(),
        nodes,
        edges,
    }
}

/// Accurate component runtime weight byte estimates for `Qwen-Image-2.1-Turbo`.
///
/// Measured directly against the local `Qwen-Image-2.1-Turbo` safetensors shards:
/// - `transformer/` BF16 = 13.25 GiB -> Q4 affine ~3.9 GiB, Q8 affine ~7.2 GiB, BF16 ~13.3 GiB
/// - `vae/` BF16 = 0.63 GiB (~0.70 GiB with padded buffers; strip decoding keeps peak low)
/// - `text_encoder/` Qwen3-VL-8B language model (excluding unused `visual.*` & `lm_head`):
///   14.10 GiB pure LM BF16 (~15.8 GiB full unquantized budget per spec §6.2; NEVER quantized).
const DIT_Q4_BYTES: u64 = 3_950 * MIB;
const DIT_Q6_BYTES: u64 = 5_650 * MIB;
const DIT_Q8_BYTES: u64 = 7_300 * MIB;
const DIT_BF16_BYTES: u64 = 13_600 * MIB;
const VAE_RESIDENT_BYTES: u64 = 700 * MIB;
/// Spec §6.2 unquantized Qwen3-VL-8B text encoder BF16 budget (~15.8 GiB, `skip_quantization = true`).
const TEXT_ENC_BF16_RESIDENT_BYTES: u64 = 15_800 * MIB;
/// Single-layer SSD streaming footprint: `embed_tokens` (~1.16 GiB) + 1 active decoder layer (~0.36 GiB).
const TEXT_ENC_STREAM_WORKING_BYTES: u64 = 1_550 * MIB;

/// Normalizes a spatial dimension to `[64, 4096]` aligned down to a multiple of `32`
/// (matching `3rd/mflux/.../qwen_image21_latent_creator.py:25-26` where `target_tokens % 4 == 0`).
pub const fn normalize_image_dimension(raw: u32) -> u32 {
    let clamped = if raw < 64 {
        64
    } else if raw > 4096 {
        4096
    } else {
        raw
    };
    (clamped / 32) * 32
}

/// Estimates peak runtime workspace bytes (attention/MLP activations + strip-decoded VAE buffers)
/// for a given [`TextEncoderPolicy`] and `(width, height)`.
///
/// Shared identically by startup admission ([`ImageFactory::plan_budget`]) and request-time
/// validation (`POST /v1/images/generations`) so no request can exceed startup-admitted memory.
pub const fn estimate_image_workspace_bytes(
    policy: TextEncoderPolicy,
    width: u32,
    height: u32,
) -> u64 {
    let w = if width < 64 {
        64
    } else if width > 4096 {
        4096
    } else {
        width
    } as u64;
    let h = if height < 64 {
        64
    } else if height > 4096 {
        4096
    } else {
        height
    } as u64;
    let pixels = w.saturating_mul(h);
    let tile_area = 512u64 * 512u64;
    // Ceiling tile count across 64^2..=4096^2 (1..=64) so high resolutions such as
    // 4096x4096 accurately report their multi-GiB activation & VAE workspace cost.
    let raw_tiles = pixels.div_ceil(tile_area);
    let tile_units = if raw_tiles < 1 {
        1
    } else if raw_tiles > 64 {
        64
    } else {
        raw_tiles
    };
    let pixel_workspace_mib = tile_units.saturating_mul(256);

    match policy {
        TextEncoderPolicy::Resident => (1_280 + pixel_workspace_mib) * MIB,
        TextEncoderPolicy::UnloadAfterEncode => (1_024 + pixel_workspace_mib) * MIB,
        TextEncoderPolicy::SsdLayerStream => {
            let half = pixel_workspace_mib / 2;
            let scaled = if half < 128 { 128 } else { half };
            (768 + scaled) * MIB
        }
    }
}

/// Detailed image memory budget breakdown including selected [`TextEncoderPolicy`] and [`QuantizeOption`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageBudgetPlan {
    pub quantize: QuantizeOption,
    pub text_encoder_policy: TextEncoderPolicy,
    pub text_encoder_skip_quantization: bool,
    pub dit_bytes: u64,
    pub vae_bytes: u64,
    pub text_encoder_resident_bytes: u64,
    pub admitted_max_pixels: u64,
    pub admitted_workspace_bytes: u64,
    pub budget: MemoryBudget,
}

/// Modality factory for `rumlx-image` (`Qwen-Image-2.1` / `Qwen-Image-2.1-Turbo`).
#[derive(Debug, Clone, Default)]
pub struct ImageFactory;

impl ImageFactory {
    pub fn new() -> Self {
        Self
    }

    /// Computes both the selected policy plan and exact runtime [`MemoryBudget`].
    ///
    /// Never uses raw on-disk directory size (`entry.disk_bytes`, ~31 GB) as runtime RAM.
    pub fn plan_budget(
        &self,
        _entry: &ModelEntry,
        params: &Value,
        hw: &HardwareProfile,
    ) -> Result<ImageBudgetPlan, CoreError> {
        let quantize = QuantizeOption::resolve(hw, params)?;
        let text_encoder_policy = TextEncoderPolicy::resolve(hw, params)?;

        let dit_bytes = match quantize {
            QuantizeOption::Q4 => DIT_Q4_BYTES,
            QuantizeOption::Q6 => DIT_Q6_BYTES,
            QuantizeOption::Q8 => DIT_Q8_BYTES,
            QuantizeOption::None => DIT_BF16_BYTES,
        };
        let vae_bytes = VAE_RESIDENT_BYTES;

        let width = params
            .get("width")
            .and_then(Value::as_u64)
            .map(|v| normalize_image_dimension(v.min(u32::MAX as u64) as u32))
            .unwrap_or(1024);
        let height = params
            .get("height")
            .and_then(Value::as_u64)
            .map(|v| normalize_image_dimension(v.min(u32::MAX as u64) as u32))
            .unwrap_or(1024);
        let admitted_max_pixels = (width as u64).saturating_mul(height as u64);
        let runtime_workspace_bytes =
            estimate_image_workspace_bytes(text_encoder_policy, width, height);

        let (text_encoder_resident_bytes, resident_weights_bytes, headroom) =
            match text_encoder_policy {
                TextEncoderPolicy::Resident => {
                    // TextEnc (15.8 GiB BF16, never quantized) + DiT + VAE all resident.
                    let te = TEXT_ENC_BF16_RESIDENT_BYTES;
                    let resident = te.saturating_add(dit_bytes).saturating_add(vae_bytes);
                    (te, resident, 1_536 * MIB)
                }
                TextEncoderPolicy::UnloadAfterEncode => {
                    // 32–36 GB Macs: DiT + VAE stay permanently resident in `QwenImage21Pipeline`
                    // while TextEnc streams layer-by-layer (`forward_ssd_stream`) on cache miss
                    // and clears MLX caches afterward. Peak simultaneous weight residency is the
                    // strict sum `dit + vae + TEXT_ENC_STREAM_WORKING_BYTES` (never `.max()`).
                    let te = TEXT_ENC_STREAM_WORKING_BYTES;
                    let resident = dit_bytes.saturating_add(vae_bytes).saturating_add(te);
                    (te, resident, 1_280 * MIB)
                }
                TextEncoderPolicy::SsdLayerStream => {
                    // ≤24 GB Macs: TextEnc streams 1 layer at a time from safetensors (never loads 15.8 GiB).
                    // DiT is loaded shard-by-shard and quantized immediately in-place.
                    let te = TEXT_ENC_STREAM_WORKING_BYTES;
                    let resident = dit_bytes.saturating_add(vae_bytes).saturating_add(te);
                    (te, resident, 768 * MIB)
                }
            };

        let metal_wired_bytes = resident_weights_bytes.saturating_add(runtime_workspace_bytes);
        let hard_ram_cap_bytes = metal_wired_bytes.saturating_add(headroom);

        Ok(ImageBudgetPlan {
            quantize,
            text_encoder_policy,
            text_encoder_skip_quantization: true,
            dit_bytes,
            vae_bytes,
            text_encoder_resident_bytes,
            admitted_max_pixels,
            admitted_workspace_bytes: runtime_workspace_bytes,
            budget: MemoryBudget {
                resident_weights_bytes,
                runtime_workspace_bytes,
                metal_wired_bytes,
                hard_ram_cap_bytes,
            },
        })
    }
}

impl ModelFactory for ImageFactory {
    fn kind(&self) -> ModelKind {
        ModelKind::Image
    }

    fn supports(&self, entry: &ModelEntry) -> bool {
        entry.kind == ModelKind::Image
    }

    fn estimate_budget(
        &self,
        entry: &ModelEntry,
        params: &Value,
        hw: &HardwareProfile,
    ) -> Result<MemoryBudget, CoreError> {
        Ok(self.plan_budget(entry, params, hw)?.budget)
    }
}

/// Convenience helper matching `rumlx_core` policy thresholds for tests and callers.
pub const fn select_text_encoder_policy_for_ram(total_ram_bytes: u64) -> TextEncoderPolicy {
    TextEncoderPolicy::for_total_ram(total_ram_bytes)
}
