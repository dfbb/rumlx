//! Configuration, static DAG specification, and runtime budget estimation
//! for Cohere Transcribe 2.0 (`cohere_asr_v2`).

use std::fs;
use std::path::Path;

use rumlx_audio_io::MelConfig;
use rumlx_core::{GraphEdge, GraphNode, MIB, MemoryBudget, ModelEntry, ModelGraphSpec};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Supported ISO language codes (plus `"auto"` -> `"unklang"`).
pub const SUPPORTED_LANGUAGES: &[&str] = &[
    "auto", "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// Supported transcript normalization modes.
pub const SUPPORTED_TRANSCRIPT_MODES: &[&str] = &["verbatim", "clean"];

/// Default transcript normalization mode matching `cohere_asr_v2.py` and `processor_config.json`.
pub const DEFAULT_TRANSCRIPT_MODE: &str = "verbatim";

/// Admitted runtime workspace budget for Cohere ASR v2 (covers 35s Mel + 48-layer Conformer +
/// 8-layer Decoder KV + alignment heads + bounded decoded audio buffer).
pub const ASR_RUNTIME_WORKSPACE_BYTES: u64 = 420 * MIB;

/// Default maximum single-request audio duration in seconds (30 minutes @ 16 kHz ≈ 110 MiB).
pub const DEFAULT_MAX_AUDIO_SECS: usize = 30 * 60;

/// Default maximum single-request mono sample count (`30 min * 16_000 Hz = 28,800,000` samples,
/// ≈ 109.9 MiB in `f32`, leaving >300 MiB of the 420 MiB workspace for Conformer/Decoder).
pub const DEFAULT_MAX_AUDIO_MONO_SAMPLES: usize = DEFAULT_MAX_AUDIO_SECS * 16_000;

/// Default maximum in-flight HTTP transcription requests (1 running on GPU + 1 queued).
pub const DEFAULT_ASR_MAX_IN_FLIGHT: usize = 2;

/// Computes the safe maximum mono sample count allowed per request for a given admitted ASR
/// runtime workspace budget.
pub fn max_mono_samples_for_workspace(workspace_bytes: u64) -> usize {
    let max_audio_bytes = (workspace_bytes.saturating_mul(110) / 420)
        .min((DEFAULT_MAX_AUDIO_MONO_SAMPLES as u64) * 4);
    ((max_audio_bytes / 4) as usize).max(16_000)
}

/// Errors returned by `rumlx-asr`.
#[derive(Debug, Error)]
pub enum AsrError {
    #[error("invalid argument: {0}")]
    InvalidArg(String),

    #[error("unsupported capability: {0}")]
    UnsupportedCapability(String),

    #[error("audio I/O error: {0}")]
    AudioIo(#[from] rumlx_audio_io::AudioIoError),

    #[error("MLX error: {0}")]
    Mlx(#[from] rumlx_mlx::MlxError),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("configuration error: {0}")]
    Config(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("transcription cancelled")]
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RopeParameters {
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            rope_type: default_rope_type(),
            rope_theta: default_rope_theta(),
        }
    }
}

fn default_rope_type() -> String {
    "default".to_string()
}

fn default_rope_theta() -> f32 {
    10_000.0
}

fn default_model_type() -> String {
    "cohere_asr_v2".to_string()
}

fn default_vocab_size() -> usize {
    16_384
}

fn default_true() -> bool {
    true
}

fn default_eos_token_id() -> u32 {
    3
}

fn default_bos_token_id() -> u32 {
    4
}

fn default_pad_token_id() -> u32 {
    2
}

fn default_decoder_start_token_id() -> u32 {
    13_764
}

fn default_rms_norm_eps() -> f32 {
    2.441_406_3e-10
}

fn default_silu() -> String {
    "silu".to_string()
}

fn default_ff_residual_scale() -> f32 {
    0.5
}

fn default_enc_hidden_size() -> usize {
    1280
}

fn default_enc_layers() -> usize {
    48
}

fn default_num_heads() -> usize {
    8
}

fn default_enc_intermediate() -> usize {
    3840
}

fn default_conv_kernel_size() -> usize {
    9
}

fn default_subsampling_factor() -> usize {
    8
}

fn default_subsampling_channels() -> usize {
    256
}

fn default_subsampling_kernel() -> usize {
    3
}

fn default_subsampling_stride() -> usize {
    2
}

fn default_num_mel_bins() -> usize {
    128
}

fn default_dec_hidden_size() -> usize {
    1024
}

fn default_dec_layers() -> usize {
    8
}

fn default_dec_kv_heads() -> usize {
    4
}

fn default_dec_head_dim() -> usize {
    128
}

fn default_dec_intermediate() -> usize {
    3072
}

fn default_max_position_embeddings() -> usize {
    4096
}

fn default_wb_hidden() -> usize {
    256
}

fn default_wb_kernel() -> usize {
    5
}

fn default_wb_dilations() -> Vec<usize> {
    vec![1, 2, 4, 8]
}

/// Conformer/RoPE encoder configuration matching `cohere-transcribe-2.0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EncoderConfig {
    #[serde(default = "default_enc_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_enc_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_enc_intermediate")]
    pub intermediate_size: usize,
    #[serde(default = "default_silu")]
    pub hidden_act: String,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_true")]
    pub attention_output_bias: bool,
    #[serde(default = "default_true")]
    pub mlp_bias: bool,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub rope_parameters: RopeParameters,
    #[serde(default = "default_true")]
    pub convolution_bias: bool,
    #[serde(default = "default_conv_kernel_size")]
    pub conv_kernel_size: usize,
    #[serde(default = "default_subsampling_factor")]
    pub subsampling_factor: usize,
    #[serde(default = "default_subsampling_channels")]
    pub subsampling_conv_channels: usize,
    #[serde(default = "default_subsampling_kernel")]
    pub subsampling_conv_kernel_size: usize,
    #[serde(default = "default_subsampling_stride")]
    pub subsampling_conv_stride: usize,
    #[serde(default = "default_num_mel_bins")]
    pub num_mel_bins: usize,
    #[serde(default = "default_ff_residual_scale")]
    pub feed_forward_residual_scale: f32,
    #[serde(default = "default_true")]
    pub qk_norm: bool,
    #[serde(default = "default_silu")]
    pub subsampling_act: String,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_enc_hidden_size(),
            num_hidden_layers: default_enc_layers(),
            num_attention_heads: default_num_heads(),
            intermediate_size: default_enc_intermediate(),
            hidden_act: default_silu(),
            attention_bias: false,
            attention_output_bias: true,
            mlp_bias: true,
            rms_norm_eps: default_rms_norm_eps(),
            rope_parameters: RopeParameters::default(),
            convolution_bias: true,
            conv_kernel_size: default_conv_kernel_size(),
            subsampling_factor: default_subsampling_factor(),
            subsampling_conv_channels: default_subsampling_channels(),
            subsampling_conv_kernel_size: default_subsampling_kernel(),
            subsampling_conv_stride: default_subsampling_stride(),
            num_mel_bins: default_num_mel_bins(),
            feed_forward_residual_scale: default_ff_residual_scale(),
            qk_norm: true,
            subsampling_act: default_silu(),
        }
    }
}

impl EncoderConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads.max(1)
    }

    pub fn subsampling_stages(&self) -> usize {
        self.subsampling_factor.max(1).trailing_zeros() as usize
    }

    pub fn subsampled_freq_dim(&self) -> usize {
        let divisor = self
            .subsampling_conv_stride
            .saturating_pow(self.subsampling_stages() as u32)
            .max(1);
        self.num_mel_bins / divisor
    }
}

/// 8-layer Transformer decoder configuration matching `cohere-transcribe-2.0`.
///
/// Crucially distinguishes:
/// - **Self-Attention**: `num_attention_heads` (8Q) / `num_key_value_heads` (4KV) GQA -> KV proj out `512`.
/// - **Cross-Attention**: `num_attention_heads` (8Q) / `num_attention_heads` (8KV) MHA -> KV proj out `1024`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecoderConfig {
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_dec_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_dec_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_dec_kv_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_dec_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_dec_intermediate")]
    pub intermediate_size: usize,
    #[serde(default = "default_silu")]
    pub hidden_act: String,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub rope_parameters: RopeParameters,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_pad_token_id")]
    pub pad_token_id: u32,
    #[serde(default = "default_bos_token_id")]
    pub bos_token_id: u32,
    #[serde(default = "default_eos_token_id")]
    pub eos_token_id: u32,
    #[serde(default = "default_enc_hidden_size")]
    pub encoder_hidden_size: usize,
}

impl Default for DecoderConfig {
    fn default() -> Self {
        Self {
            vocab_size: default_vocab_size(),
            hidden_size: default_dec_hidden_size(),
            num_hidden_layers: default_dec_layers(),
            num_attention_heads: default_num_heads(),
            num_key_value_heads: default_dec_kv_heads(),
            head_dim: default_dec_head_dim(),
            intermediate_size: default_dec_intermediate(),
            hidden_act: default_silu(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_parameters: RopeParameters::default(),
            attention_bias: false,
            mlp_bias: false,
            max_position_embeddings: default_max_position_embeddings(),
            pad_token_id: default_pad_token_id(),
            bos_token_id: default_bos_token_id(),
            eos_token_id: default_eos_token_id(),
            encoder_hidden_size: default_enc_hidden_size(),
        }
    }
}

impl DecoderConfig {
    /// Self-attention KV projection output width (`num_key_value_heads * head_dim`, 512 for Cohere 2.0).
    pub fn self_kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    /// Cross-attention KV projection output width (`num_attention_heads * head_dim`, 1024 for Cohere 2.0).
    pub fn cross_kv_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    /// Query projection output width (`num_attention_heads * head_dim`, 1024 for Cohere 2.0).
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }
}

/// Optional word-timestamp CTC (L8) and dilated Conv1D word-boundary (L24) head config.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignmentHeadConfig {
    #[serde(default)]
    pub word_timestamp_layer: Option<usize>,
    #[serde(default)]
    pub vocab_size: Option<usize>,
    #[serde(default)]
    pub word_boundary_layer: Option<usize>,
    #[serde(default = "default_wb_hidden")]
    pub hidden_size: usize,
    #[serde(default = "default_wb_kernel")]
    pub kernel_size: usize,
    #[serde(default = "default_wb_dilations")]
    pub word_boundary_dilations: Vec<usize>,
}

impl Default for AlignmentHeadConfig {
    fn default() -> Self {
        Self {
            word_timestamp_layer: Some(8),
            vocab_size: Some(14_965),
            word_boundary_layer: Some(24),
            hidden_size: default_wb_hidden(),
            kernel_size: default_wb_kernel(),
            word_boundary_dilations: default_wb_dilations(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantizationMeta {
    pub bits: usize,
    pub group_size: usize,
    #[serde(default = "default_quant_mode")]
    pub mode: String,
}

fn default_quant_mode() -> String {
    "affine".to_string()
}

/// Top-level Cohere ASR v2 model configuration parsed from `config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CohereAsrConfig {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_eos_token_id")]
    pub eos_token_id: u32,
    #[serde(default = "default_bos_token_id")]
    pub bos_token_id: u32,
    #[serde(default = "default_pad_token_id")]
    pub pad_token_id: u32,
    #[serde(default = "default_decoder_start_token_id")]
    pub decoder_start_token_id: u32,
    #[serde(default)]
    pub encoder_config: EncoderConfig,
    #[serde(default)]
    pub decoder_config: DecoderConfig,
    #[serde(default)]
    pub alignment_head_config: Option<AlignmentHeadConfig>,
    // Optional flat fields from earlier MLX conversions:
    #[serde(default)]
    pub word_timestamp_layer: Option<usize>,
    #[serde(default)]
    pub word_timestamp_vocab_size: Option<usize>,
    #[serde(default)]
    pub word_boundary_layer: Option<usize>,
    #[serde(default)]
    pub word_boundary_hidden_size: Option<usize>,
    #[serde(default)]
    pub word_boundary_kernel_size: Option<usize>,
    #[serde(default)]
    pub word_boundary_dilations: Option<Vec<usize>>,
    #[serde(default)]
    pub quantization: Option<QuantizationMeta>,
    #[serde(default)]
    pub quantization_config: Option<QuantizationMeta>,
}

impl Default for CohereAsrConfig {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            vocab_size: default_vocab_size(),
            tie_word_embeddings: true,
            eos_token_id: default_eos_token_id(),
            bos_token_id: default_bos_token_id(),
            pad_token_id: default_pad_token_id(),
            decoder_start_token_id: default_decoder_start_token_id(),
            encoder_config: EncoderConfig::default(),
            decoder_config: DecoderConfig::default(),
            alignment_head_config: Some(AlignmentHeadConfig::default()),
            word_timestamp_layer: None,
            word_timestamp_vocab_size: None,
            word_boundary_layer: None,
            word_boundary_hidden_size: None,
            word_boundary_kernel_size: None,
            word_boundary_dilations: None,
            quantization: None,
            quantization_config: None,
        }
    }
}

impl CohereAsrConfig {
    /// Loads and normalizes `config.json` from a checkpoint directory.
    pub fn from_dir(model_dir: &Path) -> Result<Self, AsrError> {
        let path = model_dir.join("config.json");
        let text = fs::read_to_string(&path).map_err(|e| {
            AsrError::Config(format!("failed to read {}: {e}", path.display()))
        })?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(json_str: &str) -> Result<Self, AsrError> {
        let mut cfg: Self = serde_json::from_str(json_str)?;
        // Merge legacy flat alignment fields when `alignment_head_config` is absent.
        if cfg.alignment_head_config.is_none()
            && (cfg.word_timestamp_layer.is_some() || cfg.word_boundary_layer.is_some())
        {
            cfg.alignment_head_config = Some(AlignmentHeadConfig {
                word_timestamp_layer: cfg.word_timestamp_layer,
                vocab_size: cfg.word_timestamp_vocab_size,
                word_boundary_layer: cfg.word_boundary_layer,
                hidden_size: cfg.word_boundary_hidden_size.unwrap_or_else(default_wb_hidden),
                kernel_size: cfg.word_boundary_kernel_size.unwrap_or_else(default_wb_kernel),
                word_boundary_dilations: cfg
                    .word_boundary_dilations
                    .clone()
                    .unwrap_or_else(default_wb_dilations),
            });
        }
        Ok(cfg)
    }

    pub fn alignment_config(&self) -> Option<&AlignmentHeadConfig> {
        self.alignment_head_config.as_ref().filter(|a| {
            a.word_timestamp_layer.is_some() && a.word_boundary_layer.is_some()
        })
    }

    pub fn has_alignment_heads(&self) -> bool {
        self.alignment_config().is_some()
    }

    pub fn quant_bits(&self) -> Option<usize> {
        self.quantization
            .as_ref()
            .or(self.quantization_config.as_ref())
            .map(|q| q.bits)
    }
}

/// Audio preprocessing & chunking settings from optional `processor_config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProcessorSettings {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub preemphasis: f32,
    pub dither: f32,
    pub max_audio_clip_secs: usize,
    pub overlap_chunk_secs: usize,
    pub word_boundary_window_frames: usize,
    pub word_boundary_penalty: f64,
    pub word_boundary_min_duration_frames: usize,
    pub default_transcript_mode: String,
}

impl Default for ProcessorSettings {
    fn default() -> Self {
        let mel = MelConfig::cohere_asr_v2();
        Self {
            sample_rate: mel.sample_rate,
            n_fft: mel.n_fft,
            win_length: mel.win_length,
            hop_length: mel.hop_length,
            n_mels: mel.n_mels,
            preemphasis: mel.preemph,
            dither: mel.dither,
            max_audio_clip_secs: 35,
            overlap_chunk_secs: 5,
            word_boundary_window_frames: 48,
            word_boundary_penalty: 0.05,
            word_boundary_min_duration_frames: 6,
            default_transcript_mode: DEFAULT_TRANSCRIPT_MODE.to_string(),
        }
    }
}

impl ProcessorSettings {
    /// Loads `processor_config.json` from `model_dir` if present; otherwise returns defaults.
    pub fn from_dir_or_default(model_dir: &Path) -> Self {
        let path = model_dir.join("processor_config.json");
        let Ok(text) = fs::read_to_string(&path) else {
            return Self::default();
        };
        let Ok(root) = serde_json::from_str::<serde_json::Value>(&text) else {
            return Self::default();
        };
        let mut settings = Self::default();
        if let Some(fe) = root.get("feature_extractor").and_then(|v| v.as_object()) {
            if let Some(v) = fe.get("sampling_rate").and_then(|x| x.as_u64()) {
                settings.sample_rate = v as u32;
            }
            if let Some(v) = fe.get("n_fft").and_then(|x| x.as_u64()) {
                settings.n_fft = v as usize;
            }
            if let Some(v) = fe.get("win_length").and_then(|x| x.as_u64()) {
                settings.win_length = v as usize;
            }
            if let Some(v) = fe.get("hop_length").and_then(|x| x.as_u64()) {
                settings.hop_length = v as usize;
            }
            if let Some(v) = fe.get("feature_size").and_then(|x| x.as_u64()) {
                settings.n_mels = v as usize;
            }
            if let Some(v) = fe.get("preemphasis").and_then(|x| x.as_f64()) {
                settings.preemphasis = v as f32;
            }
            if let Some(v) = fe.get("dither").and_then(|x| x.as_f64()) {
                settings.dither = v as f32;
            }
            if let Some(v) = fe.get("max_audio_clip_s").and_then(|x| x.as_u64()) {
                settings.max_audio_clip_secs = (v as usize).max(1);
            }
            if let Some(v) = fe.get("overlap_chunk_second").and_then(|x| x.as_u64()) {
                settings.overlap_chunk_secs = v as usize;
            }
        }
        if let Some(v) = root
            .get("word_boundary_window_frames")
            .and_then(|x| x.as_u64())
        {
            settings.word_boundary_window_frames = v as usize;
        }
        if let Some(v) = root.get("word_boundary_penalty").and_then(|x| x.as_f64()) {
            settings.word_boundary_penalty = v;
        }
        if let Some(v) = root
            .get("word_boundary_min_duration_frames")
            .and_then(|x| x.as_u64())
        {
            settings.word_boundary_min_duration_frames = v as usize;
        }
        if let Some(mode) = root
            .get("prompt_slots")
            .and_then(|s| s.get("transcript_mode"))
            .and_then(|t| t.get("default"))
            .and_then(|x| x.as_str())
        {
            let norm = mode.trim().to_ascii_lowercase();
            if SUPPORTED_TRANSCRIPT_MODES.contains(&norm.as_str()) {
                settings.default_transcript_mode = norm;
            }
        }
        settings
    }

    pub fn to_mel_config(&self) -> MelConfig {
        MelConfig {
            sample_rate: self.sample_rate,
            n_fft: self.n_fft,
            hop_length: self.hop_length,
            win_length: self.win_length,
            n_mels: self.n_mels,
            fmin: 0.0,
            fmax: (self.sample_rate as f32) * 0.5,
            dither: self.dither,
            preemph: self.preemphasis,
        }
    }
}

/// Fixed node indices inside the static [`ModelGraphSpec`] for O(1) lock-free
/// `TraceRegistry::inc_node` increments in the inference hot path.
#[derive(Debug, Clone)]
pub struct AsrGraphNodes {
    pub mel_frontend: usize,
    pub subsampler: usize,
    pub encoder_layers: Vec<usize>,
    pub encoder_proj: usize,
    pub decoder_layers: Vec<usize>,
    pub lm_head: usize,
    pub word_timestamp_head: Option<usize>,
    pub word_boundary_head: Option<usize>,
}

/// Builds the immutable static architecture DAG for `GET /api/graph` and its
/// matching node index table for CPU-only `AtomicU64` tracing.
pub fn build_asr_graph_spec(
    model_id: impl Into<String>,
    cfg: &CohereAsrConfig,
) -> (ModelGraphSpec, AsrGraphNodes) {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();

    let mel_frontend = nodes.len();
    nodes.push(GraphNode {
        id: mel_frontend,
        label: format!("Mel Frontend ({}-bin Slaney)", cfg.encoder_config.num_mel_bins),
        stage: "frontend".to_string(),
        layer_idx: None,
        layer_type: "mel_frontend".to_string(),
        num_experts: None,
        top_k: None,
    });

    let subsampler = nodes.len();
    nodes.push(GraphNode {
        id: subsampler,
        label: format!(
            "{}x Conv2D Subsampler",
            cfg.encoder_config.subsampling_factor
        ),
        stage: "encoder".to_string(),
        layer_idx: None,
        layer_type: "subsampler_conv2d".to_string(),
        num_experts: None,
        top_k: None,
    });
    edges.push(GraphEdge {
        from: mel_frontend,
        to: subsampler,
        label: Some("log_mel".to_string()),
    });

    let mut encoder_layers = Vec::with_capacity(cfg.encoder_config.num_hidden_layers);
    let mut prev = subsampler;
    for i in 0..cfg.encoder_config.num_hidden_layers {
        let id = nodes.len();
        nodes.push(GraphNode {
            id,
            label: format!("Conformer Encoder L{i:02}"),
            stage: "encoder".to_string(),
            layer_idx: Some(i),
            layer_type: "conformer_encoder".to_string(),
            num_experts: None,
            top_k: None,
        });
        edges.push(GraphEdge {
            from: prev,
            to: id,
            label: None,
        });
        encoder_layers.push(id);
        prev = id;
    }

    let encoder_proj = nodes.len();
    nodes.push(GraphNode {
        id: encoder_proj,
        label: format!(
            "Encoder Proj ({}→{})",
            cfg.decoder_config.encoder_hidden_size, cfg.decoder_config.hidden_size
        ),
        stage: "bridge".to_string(),
        layer_idx: None,
        layer_type: "encoder_projection".to_string(),
        num_experts: None,
        top_k: None,
    });
    edges.push(GraphEdge {
        from: prev,
        to: encoder_proj,
        label: Some("out_norm".to_string()),
    });

    let mut decoder_layers = Vec::with_capacity(cfg.decoder_config.num_hidden_layers);
    prev = encoder_proj;
    for j in 0..cfg.decoder_config.num_hidden_layers {
        let id = nodes.len();
        nodes.push(GraphNode {
            id,
            label: format!(
                "Decoder L{j:02} ({}Q/{}KV Self + {}Q/{}KV Cross)",
                cfg.decoder_config.num_attention_heads,
                cfg.decoder_config.num_key_value_heads,
                cfg.decoder_config.num_attention_heads,
                cfg.decoder_config.num_attention_heads
            ),
            stage: "decoder".to_string(),
            layer_idx: Some(j),
            layer_type: "transformer_decoder".to_string(),
            num_experts: None,
            top_k: None,
        });
        edges.push(GraphEdge {
            from: prev,
            to: id,
            label: if j == 0 {
                Some("cross_kv_cache".to_string())
            } else {
                None
            },
        });
        decoder_layers.push(id);
        prev = id;
    }

    let lm_head = nodes.len();
    nodes.push(GraphNode {
        id: lm_head,
        label: format!("Tied LM Head ({} vocab)", cfg.vocab_size),
        stage: "decoder".to_string(),
        layer_idx: None,
        layer_type: "lm_head".to_string(),
        num_experts: None,
        top_k: None,
    });
    edges.push(GraphEdge {
        from: prev,
        to: lm_head,
        label: Some("norm".to_string()),
    });

    let mut word_timestamp_head = None;
    let mut word_boundary_head = None;
    if let Some(align) = cfg.alignment_config() {
        if let Some(ts_layer) = align.word_timestamp_layer {
            let id = nodes.len();
            nodes.push(GraphNode {
                id,
                label: format!("CTC Word Timestamp Head (L{ts_layer})"),
                stage: "alignment".to_string(),
                layer_idx: Some(ts_layer),
                layer_type: "ctc_timestamp_head".to_string(),
                num_experts: None,
                top_k: None,
            });
            if let Some(&tap_node) = encoder_layers.get(ts_layer) {
                edges.push(GraphEdge {
                    from: tap_node,
                    to: id,
                    label: Some(format!("L{ts_layer} tap")),
                });
            }
            word_timestamp_head = Some(id);
        }

        if let Some(bd_layer) = align.word_boundary_layer {
            let id = nodes.len();
            nodes.push(GraphNode {
                id,
                label: format!("Word Boundary Dilated Conv Head (L{bd_layer})"),
                stage: "alignment".to_string(),
                layer_idx: Some(bd_layer),
                layer_type: "word_boundary_head".to_string(),
                num_experts: None,
                top_k: None,
            });
            if let Some(&tap_node) = encoder_layers.get(bd_layer) {
                edges.push(GraphEdge {
                    from: tap_node,
                    to: id,
                    label: Some(format!("L{bd_layer} tap")),
                });
            }
            edges.push(GraphEdge {
                from: mel_frontend,
                to: id,
                label: Some("mel skip".to_string()),
            });
            word_boundary_head = Some(id);
        }
    }

    let spec = ModelGraphSpec {
        model_id: model_id.into(),
        arch: cfg.model_type.clone(),
        nodes,
        edges,
    };

    let node_ids = AsrGraphNodes {
        mel_frontend,
        subsampler,
        encoder_layers,
        encoder_proj,
        decoder_layers,
        lm_head,
        word_timestamp_head,
        word_boundary_head,
    };

    (spec, node_ids)
}

/// Estimates accurate runtime RAM and Metal wired budgets for Cohere ASR v2.
///
/// For `cohere-transcribe-2.0-8bit` (2.15B 8-bit affine + BF16 convs + F32 alignment heads),
/// this produces ~2.8 GiB total RAM budget (~2.4 GiB resident weights + ~0.4 GiB workspace),
/// which passes admission on every 16 GB+ Apple Silicon Mac.
pub fn estimate_cohere_asr_budget(entry: &ModelEntry) -> MemoryBudget {
    let resident_weights_bytes = match CohereAsrConfig::from_dir(&entry.path) {
        Ok(cfg) => estimate_resident_weights_bytes(&cfg),
        Err(_) => 2_450 * MIB,
    };

    // Covers 35s Mel features, 48-layer Conformer activations, 8-layer Decoder self+cross KV
    // caches, tokenizer buffers, bounded mono audio buffer, and optional F32 alignment head tensors.
    let runtime_workspace_bytes = ASR_RUNTIME_WORKSPACE_BYTES;
    let metal_wired_bytes = resident_weights_bytes.saturating_add(320 * MIB);
    let hard_ram_cap_bytes = resident_weights_bytes.saturating_add(runtime_workspace_bytes);

    MemoryBudget {
        resident_weights_bytes,
        runtime_workspace_bytes,
        metal_wired_bytes,
        hard_ram_cap_bytes,
    }
}

fn estimate_resident_weights_bytes(cfg: &CohereAsrConfig) -> u64 {
    let enc = &cfg.encoder_config;
    let dec = &cfg.decoder_config;

    let d_e = enc.hidden_size as u64;
    let i_e = enc.intermediate_size as u64;
    let n_e = enc.num_hidden_layers as u64;
    let k_conv = enc.conv_kernel_size as u64;

    // Quantized linear params in encoder:
    // - subsampler linear: d_e * (subsampling_conv_channels * subsampled_freq_dim)
    // - per layer: 2 * SwiGLU (3 * d_e * i_e) + 4 * attn (d_e * d_e)
    let sub_lin = d_e * (enc.subsampling_conv_channels as u64) * (enc.subsampled_freq_dim() as u64);
    let enc_lin_per_layer = 2 * 3 * d_e * i_e + 4 * d_e * d_e;
    let enc_lin_total = sub_lin + n_e * enc_lin_per_layer;

    // BF16 conv weights in encoder (never quantized):
    // - subsampler conv2d layers (~265K params)
    // - per layer: pw1 (2*d_e*d_e) + dw (d_e*k_conv) + pw2 (d_e*d_e)
    let enc_conv_params = 265_000 + n_e * (3 * d_e * d_e + d_e * k_conv);

    // Quantized linear + embedding params in decoder:
    let d_d = dec.hidden_size as u64;
    let i_d = dec.intermediate_size as u64;
    let n_d = dec.num_hidden_layers as u64;
    let q_dim = dec.q_dim() as u64;
    let self_kv_dim = dec.self_kv_dim() as u64;
    let cross_kv_dim = dec.cross_kv_dim() as u64;
    let embed_params = (cfg.vocab_size as u64) * d_d;
    let proj_params = (dec.encoder_hidden_size as u64) * d_d;
    let dec_layer_params = (d_d * q_dim + 2 * d_d * self_kv_dim + q_dim * d_d)
        + (d_d * q_dim + 2 * d_d * cross_kv_dim + q_dim * d_d)
        + 3 * d_d * i_d;
    let dec_lin_total = embed_params + proj_params + n_d * dec_layer_params;

    // Quantized bytes per param (including BF16 scales & biases per group_size=64 -> +4 bytes/64 = +0.0625 B/param)
    let quant_bytes_num: u64 = match cfg.quant_bits() {
        Some(4) => 563,  // 0.5625 B/param
        Some(6) => 813,  // 0.8125 B/param
        Some(8) => 1063, // 1.0625 B/param
        _ => 2000,       // BF16 dense: 2.0 B/param
    };
    let quant_bytes = ((enc_lin_total + dec_lin_total) * quant_bytes_num) / 1000;
    let conv_bf16_bytes = enc_conv_params * 2;

    // Optional F32 alignment heads (~90 MiB for 14965 x 1280 + 4 dilated blocks)
    let align_f32_bytes = if let Some(a) = cfg.alignment_config() {
        let ctc_params = (a.vocab_size.unwrap_or(14_965) as u64) * d_e;
        let wb_d = a.hidden_size as u64;
        let wb_k = a.kernel_size as u64;
        let wb_blocks = a.word_boundary_dilations.len() as u64;
        let wb_params = d_e * wb_d
            + (enc.num_mel_bins as u64) * 5 * wb_d
            + wb_blocks * (wb_d * wb_d * wb_k + wb_d * wb_d);
        (ctc_params + wb_params) * 4
    } else {
        0
    };

    // Add small 32 MiB overhead for norms, biases, and MLX buffer alignment.
    let raw = quant_bytes + conv_bf16_bytes + align_f32_bytes + 32 * MIB;
    // Clamp minimum to 256 MiB for tiny synthetic configs.
    raw.max(256 * MIB)
}
