use std::fs;
use std::path::{Path, PathBuf};

use rumlx_core::{
    ArchitectureId, CoreError, GIB, GraphEdge, GraphNode, HardwareProfile, MIB, MemoryBudget,
    ModelEntry, ModelFactory, ModelGraphSpec, ModelKind,
};
use rumlx_mlx::{MlxError, QuantConfig, QuantMode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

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

/// DiT quantization setting selected via `effective_params["quantize"]`.
///
/// Matches `mflux` Qwen-Image-2.1 (`-q 4`, `-q 8`, or unquantized BF16).
/// Note that the Qwen3-VL-8B text encoder is NEVER quantized (`skip_quantization = true`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuantizeOption {
    #[default]
    Q4,
    Q8,
    None,
}

impl QuantizeOption {
    /// Parses `effective_params["quantize"]` (`4 | 8 | "none" | 0 | null`, default `4`).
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
                8 => Ok(Self::Q8),
                0 => Ok(Self::None),
                other => Err(CoreError::InvalidConfig(format!(
                    "unsupported image quantize bits `{other}`; expected 4, 8, or \"none\""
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
                "8" | "q8" | "8bit" | "8-bit" => Ok(Self::Q8),
                "none" | "bf16" | "fp16" | "0" | "false" => Ok(Self::None),
                other => Err(CoreError::InvalidConfig(format!(
                    "unsupported image quantize setting `{other}`; expected 4, 8, or \"none\""
                ))),
            };
        }
        Err(CoreError::InvalidConfig(format!(
            "invalid image quantize value: {val}"
        )))
    }

    /// Returns the MLX affine quantization config (`group_size = 64`), or `None` for BF16.
    pub const fn quant_config(self) -> Option<QuantConfig> {
        match self {
            Self::Q4 => Some(QuantConfig {
                bits: 4,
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
            Self::Q8 => Some(8),
            Self::None => None,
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
    pub text_encoder_policy: TextEncoderPolicy,
    pub default_width: u32,
    pub default_height: u32,
    pub default_steps: usize,
    pub default_guidance: f32,
    pub low_memory_vae: bool,
    pub prompt_cache_capacity: usize,
    pub max_in_flight: usize,
}

impl ImageRuntimeOptions {
    pub fn from_params(
        params: &Value,
        hw: &HardwareProfile,
        is_turbo: bool,
    ) -> Result<Self, CoreError> {
        let quantize = QuantizeOption::from_params(params)?;
        let text_encoder_policy = TextEncoderPolicy::resolve(hw, params)?;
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
            .unwrap_or(if is_turbo { 4 } else { 28 });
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

        Ok(Self {
            quantize,
            text_encoder_policy,
            default_width,
            default_height,
            default_steps,
            default_guidance,
            low_memory_vae,
            prompt_cache_capacity,
            max_in_flight,
        })
    }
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
const DIT_Q8_BYTES: u64 = 7_300 * MIB;
const DIT_BF16_BYTES: u64 = 13_600 * MIB;
const VAE_RESIDENT_BYTES: u64 = 700 * MIB;
/// Spec §6.2 unquantized Qwen3-VL-8B text encoder BF16 budget (~15.8 GiB, `skip_quantization = true`).
const TEXT_ENC_BF16_RESIDENT_BYTES: u64 = 15_800 * MIB;
/// Single-layer SSD streaming footprint: `embed_tokens` (~1.16 GiB) + 1 active decoder layer (~0.36 GiB).
const TEXT_ENC_STREAM_WORKING_BYTES: u64 = 1_550 * MIB;

/// Normalizes a spatial dimension to `[64, 4096]` aligned down to a multiple of `16`.
pub const fn normalize_image_dimension(raw: u32) -> u32 {
    let clamped = if raw < 64 {
        64
    } else if raw > 4096 {
        4096
    } else {
        raw
    };
    (clamped / 16) * 16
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
        let quantize = QuantizeOption::from_params(params)?;
        let text_encoder_policy = TextEncoderPolicy::resolve(hw, params)?;

        let dit_bytes = match quantize {
            QuantizeOption::Q4 => DIT_Q4_BYTES,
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
