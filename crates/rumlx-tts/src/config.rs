//! Configuration types, sampling/codec constants, and error definitions for Fish Audio Drama 3.

use std::fs;
use std::path::Path;

use rumlx_audio_io::AudioIoError;
use rumlx_core::{GIB, MIB};
use rumlx_mlx::MlxError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

/// Repetition-aware sampling sliding window length over previous main tokens.
pub const RAS_WINDOW: usize = 16;
/// Retry temperature used when RAS detects a repeated semantic token.
pub const RAS_TEMPERATURE: f32 = 1.0;
/// Retry top-k cap used when RAS detects a repeated semantic token.
pub const RAS_TOP_K: Option<usize> = Some(30);
/// Retry nucleus probability used when RAS detects a repeated semantic token.
pub const RAS_TOP_P: f32 = 0.95;
/// Lower clamp for temperature to prevent division by zero or float32 underflow.
pub const MIN_TEMPERATURE: f32 = 1e-5;

/// Default maximum generated acoustic frames per text chunk (~47.5 s at 21.53 fps).
pub const DEFAULT_MAX_FRAMES: usize = 1024;
/// Default backbone main-token sampling temperature (SGLang-Omni / drama3.py).
pub const DEFAULT_TEMPERATURE: f32 = 1.0;
/// Default backbone main-token top-k (`None` = uncapped across semantic band + EOS).
pub const DEFAULT_TOP_K: Option<usize> = None;
/// Default nucleus sampling threshold.
pub const DEFAULT_TOP_P: f32 = 0.9;
/// Codebook head top-k cap (codebooks 1..9).
pub const CODEBOOK_TOP_K: usize = 30;
/// Prefill chunk length to bound intermediate activation memory.
pub const PREFILL_CHUNK: usize = 256;
/// Causal Fish S1 DAC streaming decode chunk size in frames (~4 GiB peak workspace vs ~20 GiB).
pub const DECODE_FRAMES: usize = 64;
/// Default LRU capacity for cached `(Backbone + 13-layer Tower)` voice prefix snapshots.
pub const VOICE_CACHE_SIZE: usize = 4;
/// Expected number of stateful layers in the Drama 3 codebook tower (`4 shared + 9 residual`).
pub const TOWER_LAYER_COUNT: usize = 13;

/// Measured total `.safetensors` weights for `fish-audio-drama-3-4bit`
/// (6 backbone/tower shards = 20.66 GiB + `codec.safetensors` = 1.46 GiB -> 22.13 GiB).
pub const FISH_DRAMA3_DEFAULT_WEIGHTS_BYTES: u64 = 23_760_034_761;
/// Base 64-frame causal Fish S1 DAC working set (~4 GiB).
pub const FISH_DRAMA3_BASE_DAC_WORKSPACE_BYTES: u64 = 4 * GIB;
/// Additional KV/DeltaNet/LRU voice snapshot overhead (~400 MiB -> ~26.5 GiB total).
pub const FISH_DRAMA3_CACHE_OVERHEAD_BYTES: u64 = 400 * MIB;
/// Strict minimum Apple Silicon unified memory required to host `fish-audio-drama-3-4bit`.
pub const FISH_DRAMA3_MIN_RAM_BYTES: u64 = 36 * GIB;
/// Hard ceiling on total reference audio duration per request (30 s @ 44.1 kHz).
/// Keeps the first 64-channel F32 Fish S1 DAC encoder conv output strictly <= 340 MiB (~323 MiB).
pub const MAX_REF_AUDIO_SECS: usize = 30;
/// Hard ceiling on total reference audio mono samples at 44.1 kHz (`30 * 44_100 = 1_323_000`).
pub const MAX_REF_AUDIO_SAMPLES: usize = MAX_REF_AUDIO_SECS * 44_100;
/// Default maximum in-flight HTTP synthesis requests (1 executing on GPU + 1 queued).
pub const DEFAULT_TTS_MAX_IN_FLIGHT: usize = 2;

/// Errors produced by `rumlx-tts`.
#[derive(Debug, Error)]
pub enum TtsError {
    #[error("MLX error: {0}")]
    Mlx(#[from] MlxError),

    #[error("audio I/O error: {0}")]
    AudioIo(#[from] AudioIoError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid TTS configuration: {0}")]
    InvalidConfig(String),

    #[error("invalid request: {0}")]
    InvalidRequest(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("synthesis cancelled")]
    Cancelled,
}

fn default_partial_rotary_factor() -> f32 {
    0.25
}

fn default_rope_theta() -> f32 {
    10_000_000.0
}

fn default_rope_type() -> String {
    "default".to_string()
}

/// Rotary position embedding parameters for the Qwen3.5-MoE backbone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RopeParameters {
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_rope_type", alias = "type")]
    pub rope_type: String,
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            partial_rotary_factor: default_partial_rotary_factor(),
            rope_theta: default_rope_theta(),
            rope_type: default_rope_type(),
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_false() -> bool {
    false
}

fn default_eps() -> f32 {
    1e-6
}

fn default_hidden_act() -> String {
    "silu".to_string()
}

fn default_conv_kernel() -> i32 {
    4
}

fn default_max_pos() -> i32 {
    262_144
}

/// Qwen3.5-MoE hybrid backbone configuration (`text_config` in `config.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackboneConfig {
    pub hidden_size: i32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub head_dim: i32,
    #[serde(default)]
    pub intermediate_size: i32,
    pub moe_intermediate_size: i32,
    pub shared_expert_intermediate_size: i32,
    pub num_experts: i32,
    pub num_experts_per_tok: i32,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    pub vocab_size: i32,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: i32,
    #[serde(default = "default_conv_kernel")]
    pub linear_conv_kernel_dim: i32,
    pub linear_key_head_dim: i32,
    pub linear_num_key_heads: i32,
    pub linear_num_value_heads: i32,
    pub linear_value_head_dim: i32,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub mlp_layer_types: Option<Vec<String>>,
    #[serde(default = "default_true")]
    pub attn_output_gate: bool,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default = "default_true")]
    pub layernorm_zero_centered_gamma: bool,
    #[serde(default = "default_false")]
    pub rotary_interleaved: bool,
    #[serde(default = "default_true")]
    pub shared_expert_gate: bool,
    #[serde(default = "default_true")]
    pub use_qk_norm: bool,
    #[serde(default)]
    pub rope_parameters: RopeParameters,
}

impl BackboneConfig {
    /// Returns whether layer `idx` uses GatedDeltaNet linear attention (`true`)
    /// or gated GQA full attention (`false`).
    pub fn is_linear_layer(&self, idx: usize) -> bool {
        if let Some(kind) = self.layer_types.get(idx) {
            kind == "linear_attention"
        } else {
            !(idx + 1).is_multiple_of(4)
        }
    }

    /// Rotary dimensions for backbone full-attention layers (`head_dim * partial_rotary_factor`).
    pub fn rotary_dims(&self) -> i32 {
        ((self.head_dim as f32) * self.rope_parameters.partial_rotary_factor).round() as i32
    }

    /// Validates Drama 3 backbone invariants matching `backbone.py:FIXED_TEXT_SETTINGS`.
    pub fn validate(&self) -> Result<(), TtsError> {
        if self.num_hidden_layers == 0 {
            return Err(TtsError::InvalidConfig(
                "backbone num_hidden_layers must be > 0".into(),
            ));
        }
        if !self.layer_types.is_empty() {
            if self.layer_types.len() != self.num_hidden_layers {
                return Err(TtsError::InvalidConfig(format!(
                    "layer_types len ({}) != num_hidden_layers ({})",
                    self.layer_types.len(),
                    self.num_hidden_layers
                )));
            }
            for (i, kind) in self.layer_types.iter().enumerate() {
                let expected = if (i + 1).is_multiple_of(4) {
                    "full_attention"
                } else {
                    "linear_attention"
                };
                if kind != expected {
                    return Err(TtsError::InvalidConfig(format!(
                        "expected three linear-attention layers per full one (layer {i} is {kind})"
                    )));
                }
            }
        }
        if let Some(mlp_types) = &self.mlp_layer_types
            && (mlp_types.len() != self.num_hidden_layers || mlp_types.iter().any(|t| t != "moe"))
        {
            return Err(TtsError::InvalidConfig(
                "expected a mixture-of-experts MLP in every backbone layer".into(),
            ));
        }
        if !self.attn_output_gate
            || self.hidden_act != "silu"
            || !self.layernorm_zero_centered_gamma
            || self.rotary_interleaved
            || !self.shared_expert_gate
            || !self.use_qk_norm
        {
            return Err(TtsError::InvalidConfig(
                "unsupported Fish Drama 3 text_config fixed settings".into(),
            ));
        }
        Ok(())
    }
}

fn default_tower_rope_base() -> f32 {
    10_000_000.0
}

fn default_tower_rotary_percent() -> f32 {
    0.25
}

/// 13-layer stateful temporal codebook tower configuration (`audio_decoder_config`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TowerConfig {
    pub dim: i32,
    pub n_head: i32,
    pub n_local_heads: i32,
    pub head_dim: i32,
    pub intermediate_size: i32,
    pub vocab_size: i32,
    pub num_codebooks: usize,
    pub shared_enrichment_layers: usize,
    pub vq_backbone_codebooks: usize,
    #[serde(default = "default_eps")]
    pub norm_eps: f32,
    #[serde(default = "default_tower_rope_base")]
    pub rope_base: f32,
    #[serde(default = "default_tower_rotary_percent")]
    pub rotary_percent: f32,
}

impl TowerConfig {
    /// Total stateful tower layers (`shared_enrichment_layers + num_codebooks - 1`, 13 for Drama 3).
    pub fn total_layers(&self) -> usize {
        self.shared_enrichment_layers + self.num_codebooks.saturating_sub(1)
    }

    /// Rotary dimensions for tower attention (`head_dim * rotary_percent`).
    pub fn rotary_dims(&self) -> i32 {
        ((self.head_dim as f32) * self.rotary_percent).round() as i32
    }
}

fn default_model_type() -> String {
    "fish_drama3".to_string()
}

fn default_speech_template_version() -> String {
    "reference-bracket-v1".to_string()
}

/// Top-level `config.json` for Fish Audio Drama 3.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FishDrama3Config {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    #[serde(default = "default_speech_template_version")]
    pub speech_template_version: String,
    pub text_config: BackboneConfig,
    pub audio_decoder_config: TowerConfig,
    pub semantic_start_token_id: i32,
    pub semantic_end_token_id: i32,
    pub eos_token_id: i32,
}

impl FishDrama3Config {
    /// Loads and validates `config.json` from a local model directory.
    pub fn from_dir(model_dir: &Path) -> Result<Self, TtsError> {
        let cfg_path = model_dir.join("config.json");
        let text = fs::read_to_string(&cfg_path)?;
        let cfg: Self = serde_json::from_str(&text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates template version, semantic token band, backbone invariants, and 13-layer tower shape.
    pub fn validate(&self) -> Result<(), TtsError> {
        if self.speech_template_version != "reference-bracket-v1" {
            return Err(TtsError::InvalidConfig(format!(
                "unsupported speech_template_version {:?}",
                self.speech_template_version
            )));
        }
        self.text_config.validate()?;
        let band = self.semantic_end_token_id - self.semantic_start_token_id + 1;
        if band != self.audio_decoder_config.vocab_size {
            return Err(TtsError::InvalidConfig(format!(
                "semantic band ({band}) != tower vocab_size ({})",
                self.audio_decoder_config.vocab_size
            )));
        }
        if self.audio_decoder_config.total_layers() != TOWER_LAYER_COUNT {
            return Err(TtsError::InvalidConfig(format!(
                "expected {TOWER_LAYER_COUNT} tower layers (4 shared + 9 residual), got {}",
                self.audio_decoder_config.total_layers()
            )));
        }
        Ok(())
    }

    /// Number of semantic tokens (`semantic_end - semantic_start + 1`, 4096 for Drama 3).
    pub fn semantic_band_size(&self) -> i32 {
        self.semantic_end_token_id - self.semantic_start_token_id + 1
    }

    /// Builds a compact synthetic Fish Drama 3 config (4 backbone layers = 3 DeltaNet + 1 FullAttn,
    /// full 13-layer Codebook Tower = 4 shared + 9 residual) for fast deterministic unit tests.
    pub fn tiny_for_test() -> Self {
        let backbone = BackboneConfig {
            hidden_size: 64,
            num_hidden_layers: 4,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            intermediate_size: 32,
            moe_intermediate_size: 32,
            shared_expert_intermediate_size: 32,
            num_experts: 4,
            num_experts_per_tok: 2,
            norm_topk_prob: true,
            rms_norm_eps: 1e-6,
            vocab_size: 512,
            max_position_embeddings: 4096,
            linear_conv_kernel_dim: 4,
            linear_key_head_dim: 32,
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_value_head_dim: 32,
            layer_types: vec![
                "linear_attention".to_string(),
                "linear_attention".to_string(),
                "linear_attention".to_string(),
                "full_attention".to_string(),
            ],
            mlp_layer_types: Some(vec!["moe".to_string(); 4]),
            attn_output_gate: true,
            hidden_act: "silu".to_string(),
            layernorm_zero_centered_gamma: true,
            rotary_interleaved: false,
            shared_expert_gate: true,
            use_qk_norm: true,
            rope_parameters: RopeParameters::default(),
        };
        let tower = TowerConfig {
            dim: 64,
            n_head: 2,
            n_local_heads: 1,
            head_dim: 32,
            intermediate_size: 128,
            vocab_size: 64,
            num_codebooks: 10,
            shared_enrichment_layers: 4,
            vq_backbone_codebooks: 1,
            norm_eps: 1e-6,
            rope_base: 10_000_000.0,
            rotary_percent: 0.25,
        };
        Self {
            model_type: "fish_drama3".to_string(),
            speech_template_version: "reference-bracket-v1".to_string(),
            text_config: backbone,
            audio_decoder_config: tower,
            semantic_start_token_id: 200,
            semantic_end_token_id: 263,
            eos_token_id: 2,
        }
    }
}

/// Effective worker runtime parameters merged from `effective_params` JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TtsRuntimeParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<usize>,
    pub max_frames: usize,
    pub decode_frames: usize,
    pub voice_cache_size: usize,
    pub streaming_interval: f32,
    pub max_in_flight: usize,
    pub max_ref_audio_samples: usize,
}

impl Default for TtsRuntimeParams {
    fn default() -> Self {
        Self {
            temperature: DEFAULT_TEMPERATURE,
            top_p: DEFAULT_TOP_P,
            top_k: DEFAULT_TOP_K,
            max_frames: DEFAULT_MAX_FRAMES,
            decode_frames: DECODE_FRAMES,
            voice_cache_size: VOICE_CACHE_SIZE,
            streaming_interval: 0.32,
            max_in_flight: DEFAULT_TTS_MAX_IN_FLIGHT,
            max_ref_audio_samples: MAX_REF_AUDIO_SAMPLES,
        }
    }
}

impl TtsRuntimeParams {
    /// Parses optional overrides from `effective_params` JSON, preserving Drama 3 safe defaults.
    pub fn from_json(value: &Value) -> Self {
        let mut out = Self::default();
        let Some(obj) = value.as_object() else {
            return out;
        };
        if let Some(v) = obj.get("temperature").and_then(Value::as_f64) {
            out.temperature = (v as f32).max(MIN_TEMPERATURE);
        }
        if let Some(v) = obj.get("top_p").and_then(Value::as_f64) {
            out.top_p = (v as f32).clamp(0.01, 1.0);
        }
        if let Some(v) = obj.get("top_k") {
            out.top_k = v
                .as_u64()
                .and_then(|k| if k == 0 { None } else { Some(k as usize) });
        }
        if let Some(v) = obj
            .get("max_frames")
            .or_else(|| obj.get("max_tokens"))
            .and_then(Value::as_u64)
        {
            out.max_frames = (v as usize).max(1);
        }
        if let Some(v) = obj.get("decode_frames").and_then(Value::as_u64) {
            out.decode_frames = (v as usize).clamp(8, 256);
        }
        if let Some(v) = obj.get("voice_cache_size").and_then(Value::as_u64) {
            out.voice_cache_size = (v as usize).clamp(1, 16);
        }
        if let Some(v) = obj.get("streaming_interval").and_then(Value::as_f64) {
            out.streaming_interval = (v as f32).max(0.05);
        }
        if let Some(v) = obj.get("max_in_flight").and_then(Value::as_u64)
            && v > 0
        {
            out.max_in_flight = (v as usize).clamp(1, 16);
        }
        if let Some(v) = obj.get("max_ref_audio_secs").and_then(Value::as_u64)
            && v > 0
        {
            let secs = (v as usize).clamp(1, MAX_REF_AUDIO_SECS);
            out.max_ref_audio_samples = secs.saturating_mul(44_100);
        }
        if let Some(v) = obj.get("max_ref_audio_samples").and_then(Value::as_u64)
            && v > 0
        {
            out.max_ref_audio_samples = (v as usize).clamp(1, MAX_REF_AUDIO_SAMPLES);
        }
        out
    }
}
