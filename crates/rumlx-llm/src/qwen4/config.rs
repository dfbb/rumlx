//! Qwen4-MoE, Vision, Preprocessor, and DFlash2 checkpoint configuration schemas
//! (`config.json`, `preprocessor_config.json`, and GGUF `qwen4exp` metadata).

use std::fs;
use std::path::Path;

use rumlx_core::CoreError;
use rumlx_core::gguf_meta::GgufMetadataIndex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

// ============================================================================
// Qwen4-MoE Checkpoint Config Types (`config.json`)
// ============================================================================

/// Token ID field that may appear as either a single integer or a list of integers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    Single(i32),
    Multiple(Vec<i32>),
}

impl EosTokenId {
    pub fn primary(&self) -> Option<i32> {
        match self {
            Self::Single(id) => Some(*id),
            Self::Multiple(ids) => ids.first().copied(),
        }
    }

    pub fn as_vec(&self) -> Vec<i32> {
        match self {
            Self::Single(id) => vec![*id],
            Self::Multiple(ids) => ids.clone(),
        }
    }
}

/// Decoder layer attention mechanism.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LayerType {
    #[serde(rename = "linear_attention")]
    LinearAttention,
    #[serde(rename = "full_attention", alias = "indexed_attention")]
    FullAttention,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeParameters {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    #[serde(default, alias = "type")]
    pub rope_type: Option<String>,
    #[serde(default = "default_true")]
    pub mrope_interleaved: bool,
    #[serde(default = "default_mrope_section")]
    pub mrope_section: Vec<i32>,
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            rope_theta: default_rope_theta(),
            partial_rotary_factor: default_partial_rotary_factor(),
            rope_type: Some("default".to_string()),
            mrope_interleaved: true,
            mrope_section: default_mrope_section(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MtpConfig {
    #[serde(default = "default_true")]
    pub hybrid: bool,
    #[serde(default = "default_mtp_layer_types")]
    pub layer_types: Vec<LayerType>,
    #[serde(default)]
    pub mtp_use_hidden_state_from_layer: Option<i32>,
    #[serde(default = "default_mtp_num_hidden_layers")]
    pub num_hidden_layers: i32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub num_experts: Option<i32>,
    #[serde(default)]
    pub num_experts_per_tok: Option<i32>,
}

impl Default for MtpConfig {
    fn default() -> Self {
        Self {
            hybrid: true,
            layer_types: default_mtp_layer_types(),
            mtp_use_hidden_state_from_layer: None,
            num_hidden_layers: default_mtp_num_hidden_layers(),
            rope_theta: default_rope_theta(),
            num_experts: None,
            num_experts_per_tok: None,
        }
    }
}

/// Core text backbone configuration (`text_config` in `Qwen4-35B-A3B/config.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4TextConfig {
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: i32,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: i32,
    #[serde(default = "default_num_key_value_heads")]
    pub num_key_value_heads: i32,
    #[serde(default = "default_head_dim")]
    pub head_dim: i32,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: i32,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    // Hyper-Connections
    #[serde(default = "default_hc_count")]
    pub hc_count: i32,
    #[serde(default = "default_hc_lowrank")]
    pub hc_lowrank: i32,

    // Hybrid layer schedule
    #[serde(default = "default_full_attention_interval")]
    pub full_attention_interval: i32,
    #[serde(default)]
    pub layer_types: Vec<LayerType>,

    // Gated DeltaNet
    #[serde(default = "default_linear_conv_kernel_dim")]
    pub linear_conv_kernel_dim: i32,
    #[serde(default = "default_linear_num_key_heads")]
    pub linear_num_key_heads: i32,
    #[serde(default = "default_linear_num_value_heads")]
    pub linear_num_value_heads: i32,
    #[serde(default = "default_linear_key_head_dim")]
    pub linear_key_head_dim: i32,
    #[serde(default = "default_linear_value_head_dim")]
    pub linear_value_head_dim: i32,
    #[serde(default = "default_output_gate_type")]
    pub output_gate_type: String,

    // QSA Lightning Indexer
    #[serde(default = "default_indexer_n_heads")]
    pub indexer_n_heads: i32,
    #[serde(default = "default_indexer_kv_heads")]
    pub indexer_kv_heads: i32,
    #[serde(default = "default_indexer_head_dim")]
    pub indexer_head_dim: i32,
    #[serde(default = "default_indexer_budget")]
    pub indexer_budget: i32,
    #[serde(default = "default_indexer_compress_ratio")]
    pub indexer_compress_ratio: i32,

    // RoPE
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    #[serde(default)]
    pub rope_parameters: RopeParameters,

    // MoE
    #[serde(default = "default_num_experts")]
    pub num_experts: i32,
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: i32,
    #[serde(default = "default_moe_intermediate_size")]
    pub moe_intermediate_size: i32,
    #[serde(default = "default_shared_expert_intermediate_size")]
    pub shared_expert_intermediate_size: i32,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,

    // PLE (Per-Layer N-gram Embedding)
    #[serde(default)]
    pub ple_layer_ids: Vec<i32>,
    #[serde(default)]
    pub ple_embed_dim: Option<i32>,
    #[serde(default = "default_ple_conv_kernel_size")]
    pub ple_conv_kernel_size: i32,
    #[serde(default = "default_ngram_size")]
    pub ngram_size: i32,
    #[serde(default = "default_heads_per_ngram")]
    pub heads_per_ngram: i32,
    #[serde(default = "default_ngram_vocab_size_base")]
    pub ngram_vocab_size_base: usize,
    #[serde(default = "default_make_ngram_vocab_divisible_by")]
    pub make_ngram_vocab_size_divisible_by: usize,
    #[serde(default = "default_split_ngram_parts")]
    pub split_ngram_parts: usize,
    #[serde(default = "default_ple_seed")]
    pub seed: u64,
    /// Optional dedicated PLE EOS token ID (e.g. Flash-Next `248044`, distinct from
    /// tokenizer EOS `248046`). When unset, falls back to `primary_eos_token_id()`.
    #[serde(default)]
    pub ple_eos_token_id: Option<i64>,

    // MTP
    #[serde(default)]
    pub mtp: Option<MtpConfig>,
    #[serde(default)]
    pub mtp_num_hidden_layers: Option<i32>,

    // Special token IDs
    #[serde(default)]
    pub bos_token_id: Option<i32>,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
}

impl Qwen4TextConfig {
    pub fn effective_layer_types(&self) -> Vec<LayerType> {
        if self.layer_types.len() == self.num_hidden_layers as usize {
            return self.layer_types.clone();
        }
        let interval = self.full_attention_interval.max(1);
        (0..self.num_hidden_layers)
            .map(|i| {
                if (i + 1) % interval == 0 {
                    LayerType::FullAttention
                } else {
                    LayerType::LinearAttention
                }
            })
            .collect()
    }

    pub fn rotary_dim(&self) -> i32 {
        let factor = if self.rope_parameters.partial_rotary_factor > 0.0 {
            self.rope_parameters.partial_rotary_factor
        } else {
            self.partial_rotary_factor
        };
        let raw = ((self.head_dim as f32) * factor).round() as i32;
        (raw / 2) * 2
    }

    pub fn effective_ple_embed_dim(&self) -> usize {
        self.ple_embed_dim.unwrap_or(self.hidden_size) as usize
    }

    /// Returns the 0-based index into `ple_layer_ids` if 0-based `layer_idx` has PLE.
    ///
    /// Note: `config.json`'s `ple_layer_ids` is **1-indexed** (`[2]` -> 0-indexed layer `1`).
    pub fn ple_layer_index_for(&self, layer_idx: usize) -> Option<usize> {
        let one_based = (layer_idx + 1) as i32;
        self.ple_layer_ids.iter().position(|&id| id == one_based)
    }

    pub fn has_ple_on_layer(&self, layer_idx: usize) -> bool {
        self.ple_layer_index_for(layer_idx).is_some()
    }

    pub fn effective_mtp(&self) -> Option<MtpConfig> {
        if let Some(m) = &self.mtp
            && m.num_hidden_layers > 0
        {
            return Some(m.clone());
        }
        if self.mtp_num_hidden_layers.unwrap_or(0) > 0 {
            return Some(MtpConfig {
                num_hidden_layers: self.mtp_num_hidden_layers.unwrap_or(1),
                ..MtpConfig::default()
            });
        }
        None
    }

    pub fn primary_eos_token_id(&self) -> i64 {
        self.eos_token_id
            .as_ref()
            .and_then(EosTokenId::primary)
            .unwrap_or(248_044) as i64
    }

    /// Returns the dedicated PLE EOS token ID (`ple_eos_token_id` when configured,
    /// otherwise `primary_eos_token_id()`).
    pub fn effective_ple_eos_token_id(&self) -> i64 {
        self.ple_eos_token_id
            .unwrap_or_else(|| self.primary_eos_token_id())
    }

    pub fn effective_output_gate_type(&self) -> &str {
        if self.output_gate_type.is_empty() {
            "sigmoid"
        } else {
            &self.output_gate_type
        }
    }

    pub fn mrope_section_array(&self) -> [usize; 3] {
        let s = &self.rope_parameters.mrope_section;
        if s.len() == 3 {
            [s[0] as usize, s[1] as usize, s[2] as usize]
        } else {
            [11, 11, 10]
        }
    }
}

/// Vision encoder configuration (`vision_config` in `Qwen4-35B-A3B/config.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4VisionConfig {
    #[serde(default = "default_vision_depth")]
    pub depth: usize,
    #[serde(default = "default_vision_hidden_size")]
    pub hidden_size: i32,
    #[serde(default = "default_vision_intermediate_size")]
    pub intermediate_size: i32,
    #[serde(default = "default_vision_num_heads")]
    pub num_heads: i32,
    #[serde(default = "default_in_channels")]
    pub in_channels: i32,
    #[serde(default = "default_patch_size")]
    pub patch_size: i32,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: i32,
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: i32,
    #[serde(default = "default_num_pos_embed")]
    pub num_position_embeddings: i32,
    #[serde(default = "default_hidden_size")]
    pub out_hidden_size: i32,
    #[serde(default = "default_vision_hidden_act")]
    pub hidden_act: String,
    #[serde(default = "default_rms_norm_eps")]
    pub layer_norm_eps: f32,
    #[serde(default = "default_vision_rope_theta")]
    pub vision_rope_theta: f32,
}

impl Default for Qwen4VisionConfig {
    fn default() -> Self {
        Self {
            depth: default_vision_depth(),
            hidden_size: default_vision_hidden_size(),
            intermediate_size: default_vision_intermediate_size(),
            num_heads: default_vision_num_heads(),
            in_channels: default_in_channels(),
            patch_size: default_patch_size(),
            spatial_merge_size: default_spatial_merge_size(),
            temporal_patch_size: default_temporal_patch_size(),
            num_position_embeddings: default_num_pos_embed(),
            out_hidden_size: default_hidden_size(),
            hidden_act: default_vision_hidden_act(),
            layer_norm_eps: default_rms_norm_eps(),
            vision_rope_theta: default_vision_rope_theta(),
        }
    }
}

impl Qwen4VisionConfig {
    pub const fn head_dim(&self) -> i32 {
        self.hidden_size / self.num_heads
    }

    pub const fn patch_dim(&self) -> i32 {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    pub const fn merged_hidden_size(&self) -> i32 {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }

    pub fn num_grid_per_side(&self) -> i32 {
        (self.num_position_embeddings as f64).sqrt().round() as i32
    }
}

/// Image preprocessor configuration (`preprocessor_config.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreprocessorSize {
    #[serde(default = "default_shortest_edge")]
    pub shortest_edge: u32,
    #[serde(default = "default_longest_edge")]
    pub longest_edge: u32,
}

impl Default for PreprocessorSize {
    fn default() -> Self {
        Self {
            shortest_edge: default_shortest_edge(),
            longest_edge: default_longest_edge(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreprocessorConfig {
    #[serde(default = "default_patch_size_u32")]
    pub patch_size: u32,
    #[serde(default = "default_merge_size_u32")]
    pub merge_size: u32,
    #[serde(default = "default_temporal_patch_u32")]
    pub temporal_patch_size: u32,
    #[serde(default)]
    pub size: PreprocessorSize,
    #[serde(default = "default_image_mean")]
    pub image_mean: [f32; 3],
    #[serde(default = "default_image_std")]
    pub image_std: [f32; 3],
}

impl Default for PreprocessorConfig {
    fn default() -> Self {
        Self {
            patch_size: default_patch_size_u32(),
            merge_size: default_merge_size_u32(),
            temporal_patch_size: default_temporal_patch_u32(),
            size: PreprocessorSize::default(),
            image_mean: default_image_mean(),
            image_std: default_image_std(),
        }
    }
}

impl PreprocessorConfig {
    pub const fn factor(&self) -> u32 {
        self.patch_size * self.merge_size
    }

    pub fn load_or_default(model_dir: &Path) -> Self {
        let p = model_dir.join("preprocessor_config.json");
        if let Ok(raw) = fs::read_to_string(&p)
            && let Ok(cfg) = serde_json::from_str::<Self>(&raw)
        {
            return cfg;
        }
        Self::default()
    }
}

/// Top-level `Qwen4-35B-A3B` configuration (`config.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4MoeConfig {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    pub text_config: Qwen4TextConfig,
    #[serde(default)]
    pub vision_config: Option<Qwen4VisionConfig>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub language_model_only: bool,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: i32,
    #[serde(default = "default_video_token_id")]
    pub video_token_id: i32,
    #[serde(default = "default_vision_start_token_id")]
    pub vision_start_token_id: i32,
    #[serde(default = "default_vision_end_token_id")]
    pub vision_end_token_id: i32,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
}

impl Qwen4MoeConfig {
    /// Parses `config.json` from `model_dir` (supporting composite `qwen4_moe`,
    /// standalone `qwen4_moe_text`, and native GGUF `qwen4exp` directories or `.gguf` files).
    pub fn from_model_dir(model_dir: &Path) -> Result<Self, CoreError> {
        let path = model_dir.join("config.json");
        if path.is_file() {
            let raw = fs::read_to_string(&path)?;
            let val: Value = serde_json::from_str(&raw)?;
            if val.get("text_config").is_some() {
                let mut cfg: Self = serde_json::from_value(val)?;
                if cfg.text_config.eos_token_id.is_none() {
                    cfg.text_config.eos_token_id = cfg.eos_token_id.clone();
                }
                return Ok(cfg);
            } else {
                let text_config: Qwen4TextConfig = serde_json::from_value(val)?;
                let tie = text_config.tie_word_embeddings;
                let eos = text_config.eos_token_id.clone();
                return Ok(Self {
                    model_type: "qwen4_moe_text".to_string(),
                    text_config,
                    vision_config: None,
                    tie_word_embeddings: tie,
                    language_model_only: true,
                    image_token_id: default_image_token_id(),
                    video_token_id: default_video_token_id(),
                    vision_start_token_id: default_vision_start_token_id(),
                    vision_end_token_id: default_vision_end_token_id(),
                    eos_token_id: eos,
                });
            }
        }

        // Native GGUF bundle (single file or directory without `config.json`).
        let index = GgufMetadataIndex::open_dir_or_file(model_dir)?;
        Self::from_gguf_index(&index)
    }

    /// Derives [`Qwen4MoeConfig`] directly from a parsed [`GgufMetadataIndex`] (`qwen4exp`),
    /// including 0-based `ple.layers` -> 1-based `ple_layer_ids`, distinct `ple.eos_token_id`,
    /// 48-head GDN geometry, 512-expert MoE geometry, graceful `mtp = None`, and `mmproj` vision config.
    pub fn from_gguf_index(index: &GgufMetadataIndex) -> Result<Self, CoreError> {
        let arch = index.architecture().unwrap_or("qwen4exp");
        let get_u64 = |suffix: &str| index.get_u64(&format!("{arch}.{suffix}"));
        let get_f64 = |suffix: &str| index.get_f64(&format!("{arch}.{suffix}"));

        let hidden_size = get_u64("embedding_length").unwrap_or(2560) as i32;
        let num_hidden_layers = get_u64("block_count").unwrap_or(48) as i32;
        let num_attention_heads = get_u64("attention.head_count").unwrap_or(24) as i32;
        let num_key_value_heads = get_u64("attention.head_count_kv").unwrap_or(2) as i32;
        let head_dim = get_u64("attention.key_length").unwrap_or(256) as i32;
        let vocab_size = index
            .vocab_size()
            .or_else(|| index.tensor("token_embd.weight").and_then(|t| t.dims.get(1)).map(|&v| v as usize))
            .unwrap_or(248_320) as i32;
        let max_position_embeddings = get_u64("context_length").unwrap_or(262_144) as i32;
        let rms_norm_eps = get_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32;
        let tie_word_embeddings = index.tensor("output.weight").is_none();

        let hc_count = get_u64("hyper_connection.count").unwrap_or(4) as i32;
        let hc_lowrank = get_u64("hyper_connection.low_rank").unwrap_or(320) as i32;
        let full_attention_interval = get_u64("full_attention_interval").unwrap_or(4) as i32;

        // Layer schedule: honor explicit `attention.compress_ratios` if present, else `full_attention_interval`.
        let compress_ratios = index.get_u64_array(&format!("{arch}.attention.compress_ratios"));
        let layer_types: Vec<LayerType> = if let Some(ref ratios) = compress_ratios
            && ratios.len() == num_hidden_layers as usize
        {
            ratios
                .iter()
                .map(|&r| {
                    if r > 0 {
                        LayerType::FullAttention
                    } else {
                        LayerType::LinearAttention
                    }
                })
                .collect()
        } else {
            let interval = full_attention_interval.max(1);
            (0..num_hidden_layers)
                .map(|i| {
                    if (i + 1) % interval == 0 {
                        LayerType::FullAttention
                    } else {
                        LayerType::LinearAttention
                    }
                })
                .collect()
        };

        let linear_conv_kernel_dim = get_u64("ssm.conv_kernel").unwrap_or(4) as i32;
        let linear_num_key_heads = get_u64("ssm.group_count").unwrap_or(16) as i32;
        let linear_num_value_heads = get_u64("ssm.time_step_rank").unwrap_or(48) as i32;
        let linear_key_head_dim = get_u64("ssm.state_size").unwrap_or(128) as i32;
        let ssm_inner = get_u64("ssm.inner_size")
            .unwrap_or((linear_num_value_heads as u64) * (linear_key_head_dim as u64))
            as i32;
        let linear_value_head_dim = (ssm_inner / linear_num_value_heads.max(1)).max(1);

        let indexer_n_heads = get_u64("attention.indexer.head_count").unwrap_or(4) as i32;
        let indexer_head_dim = get_u64("attention.indexer.key_length").unwrap_or(128) as i32;
        let indexer_budget = get_u64("attention.indexer.top_k").unwrap_or(2048) as i32;
        let indexer_compress_ratio = compress_ratios
            .as_ref()
            .and_then(|v| v.iter().copied().find(|&r| r > 0))
            .unwrap_or(4) as i32;

        let rope_dim = get_u64("rope.dimension_count").unwrap_or(64) as f32;
        let partial_rotary_factor = (rope_dim / (head_dim.max(1) as f32)).clamp(0.01, 1.0);
        let rope_theta = get_f64("rope.freq_base").unwrap_or(10_000_000.0) as f32;
        let mrope_section = index
            .get_u64_array(&format!("{arch}.rope.dimension_sections"))
            .or_else(|| {
                index
                    .get_i64_array(&format!("{arch}.rope.dimension_sections"))
                    .map(|v| v.into_iter().map(|x| x.max(0) as u64).collect())
            })
            .map(|v| v.into_iter().take(3).map(|x| x as i32).collect::<Vec<_>>())
            .filter(|v| v.len() == 3)
            .unwrap_or_else(default_mrope_section);

        let num_experts = get_u64("expert_count").unwrap_or(512) as i32;
        let num_experts_per_tok = get_u64("expert_used_count").unwrap_or(10) as i32;
        let moe_intermediate_size = get_u64("expert_feed_forward_length").unwrap_or(640) as i32;
        let shared_expert_intermediate_size = get_u64("expert_shared_feed_forward_length")
            .unwrap_or(moe_intermediate_size as u64)
            as i32;

        // GGUF `ple.layers` is 0-based (e.g. `[1]` = Layer 1), whereas `Qwen4TextConfig::ple_layer_ids`
        // is 1-based (`[2]` -> `ple_layer_index_for(1) == Some(0)`).
        let ple_layer_ids: Vec<i32> = index
            .get_u64_array(&format!("{arch}.ple.layers"))
            .or_else(|| {
                index
                    .get_i64_array(&format!("{arch}.ple.layers"))
                    .map(|v| v.into_iter().map(|x| x.max(0) as u64).collect())
            })
            .unwrap_or_else(|| {
                if index.tensor("per_layer_token_embd.weight").is_some() {
                    vec![1]
                } else {
                    Vec::new()
                }
            })
            .into_iter()
            .map(|l| (l as i32) + 1)
            .collect();

        let ngram_size = get_u64("ple.ngram_size").unwrap_or(3) as i32;
        let heads_per_ngram = get_u64("ple.heads_per_ngram").unwrap_or(8) as i32;
        let ple_conv_kernel_size = get_u64("ple.conv_kernel").unwrap_or(4) as i32;
        let ngram_heads = (ngram_size - 1).max(1) * heads_per_ngram.max(1);
        let ple_head_dim = get_u64("embedding_length_per_layer_input")
            .or_else(|| {
                index
                    .tensor("per_layer_token_embd.weight")
                    .and_then(|t| t.dims.first().copied())
            })
            .unwrap_or((hidden_size / ngram_heads.max(1)).max(1) as u64)
            as i32;
        let ple_embed_dim = Some(ple_head_dim * ngram_heads);

        let tok_eos = index.get_u64("tokenizer.ggml.eos_token_id").map(|v| v as i32);
        let tok_bos = index.get_u64("tokenizer.ggml.bos_token_id").map(|v| v as i32);
        let ple_eos = get_u64("ple.eos_token_id").map(|v| v as i64);

        let mut eos_list = Vec::new();
        if let Some(e) = tok_eos {
            eos_list.push(e);
        }
        if let Some(pe) = ple_eos
            && !eos_list.contains(&(pe as i32))
        {
            eos_list.push(pe as i32);
        }
        let eos_token_id = if eos_list.is_empty() {
            Some(EosTokenId::Multiple(vec![248_046, 248_044]))
        } else if eos_list.len() == 1 {
            Some(EosTokenId::Single(eos_list[0]))
        } else {
            Some(EosTokenId::Multiple(eos_list))
        };

        let image_token_id = get_u64("ple.image_token_id")
            .map(|v| v as i32)
            .unwrap_or_else(default_image_token_id);

        // Graceful MTP degradation: only enable MTP when `mtp.*` weights actually exist in GGUF.
        let has_mtp_weights = index.tensors.iter().any(|t| t.name.starts_with("mtp."));
        let mtp = if has_mtp_weights {
            Some(MtpConfig::default())
        } else {
            None
        };

        let vision_config = index.mmproj.as_ref().map(|mm| {
            let depth = mm.get_u64("clip.vision.block_count").unwrap_or(27) as usize;
            let v_hidden = mm.get_u64("clip.vision.embedding_length").unwrap_or(1152) as i32;
            let v_inter = mm.get_u64("clip.vision.feed_forward_length").unwrap_or(4304) as i32;
            let v_heads = mm.get_u64("clip.vision.attention.head_count").unwrap_or(16) as i32;
            let patch_size = mm.get_u64("clip.vision.patch_size").unwrap_or(16) as i32;
            let spatial_merge_size = mm.get_u64("clip.vision.spatial_merge_size").unwrap_or(2) as i32;
            let out_hidden_size = mm
                .get_u64("clip.vision.projection_dim")
                .unwrap_or(hidden_size as u64) as i32;
            let layer_norm_eps = mm
                .get_f64("clip.vision.attention.layer_norm_epsilon")
                .unwrap_or(1e-6) as f32;
            let num_position_embeddings = mm
                .tensor("v.position_embd.weight")
                .and_then(|t| t.dims.get(1).copied())
                .map(|v| v as i32)
                .unwrap_or_else(|| {
                    let img_sz = mm.get_u64("clip.vision.image_size").unwrap_or(768) as i32;
                    let side = (img_sz / patch_size.max(1)).max(1);
                    side * side
                });
            let temporal_patch_size = if mm.tensor("v.patch_embd.weight.1").is_some() {
                2
            } else {
                1
            };
            Qwen4VisionConfig {
                depth,
                hidden_size: v_hidden,
                intermediate_size: v_inter,
                num_heads: v_heads,
                in_channels: 3,
                patch_size,
                spatial_merge_size,
                temporal_patch_size,
                num_position_embeddings,
                out_hidden_size,
                hidden_act: if mm.get_bool("clip.use_gelu").unwrap_or(true) {
                    "gelu_pytorch_tanh".to_string()
                } else {
                    "gelu".to_string()
                },
                layer_norm_eps,
                vision_rope_theta: default_vision_rope_theta(),
            }
        });

        let text_config = Qwen4TextConfig {
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            max_position_embeddings,
            rms_norm_eps,
            attention_bias: false,
            tie_word_embeddings,
            hc_count,
            hc_lowrank,
            full_attention_interval,
            layer_types,
            linear_conv_kernel_dim,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            output_gate_type: default_output_gate_type(),
            indexer_n_heads,
            indexer_kv_heads: 1,
            indexer_head_dim,
            indexer_budget,
            indexer_compress_ratio,
            partial_rotary_factor,
            rope_parameters: RopeParameters {
                rope_theta,
                partial_rotary_factor,
                rope_type: Some("default".to_string()),
                mrope_interleaved: true,
                mrope_section,
            },
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            norm_topk_prob: true,
            ple_layer_ids,
            ple_embed_dim,
            ple_conv_kernel_size,
            ngram_size,
            heads_per_ngram,
            ngram_vocab_size_base: default_ngram_vocab_size_base(),
            make_ngram_vocab_size_divisible_by: default_make_ngram_vocab_divisible_by(),
            split_ngram_parts: 1,
            seed: default_ple_seed(),
            ple_eos_token_id: ple_eos,
            mtp,
            mtp_num_hidden_layers: None,
            bos_token_id: tok_bos,
            eos_token_id: eos_token_id.clone(),
        };

        let language_model_only = vision_config.is_none();
        Ok(Self {
            model_type: arch.to_string(),
            text_config,
            vision_config,
            tie_word_embeddings,
            language_model_only,
            image_token_id,
            video_token_id: default_video_token_id(),
            vision_start_token_id: default_vision_start_token_id(),
            vision_end_token_id: default_vision_end_token_id(),
            eos_token_id,
        })
    }

    /// All configured stop / EOS token IDs (`[248046, 248044]` by default).
    pub fn stop_token_ids(&self) -> Vec<u32> {
        let mut ids = Vec::new();
        if let Some(eos) = &self.eos_token_id {
            for id in eos.as_vec() {
                if id >= 0 && !ids.contains(&(id as u32)) {
                    ids.push(id as u32);
                }
            }
        }
        if let Some(eos) = &self.text_config.eos_token_id {
            for id in eos.as_vec() {
                if id >= 0 && !ids.contains(&(id as u32)) {
                    ids.push(id as u32);
                }
            }
        }
        if ids.is_empty() {
            ids.push(248_046);
            ids.push(248_044);
        }
        ids
    }
}

/// Optional external `Qwen4-35B-A3B-DFlash2` draft model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DFlash2InnerConfig {
    #[serde(default = "default_dflash_block_size")]
    pub block_size: usize,
    #[serde(default)]
    pub target_layer_ids: Vec<usize>,
    #[serde(default = "default_dflash_mask_token_id")]
    pub mask_token_id: u32,
    /// Dynamic causal convolution kernel size (`0` when absent / DFlash v1).
    #[serde(default)]
    pub conv_kernel_size: usize,
    /// Channel group size for [`GroupedDynamicCausalConv`] (default `16`).
    #[serde(default = "default_dflash_conv_group_size")]
    pub conv_group_size: usize,
    /// Low-rank dimension for bilinear `candidate_selector` (`0` when absent).
    #[serde(default)]
    pub selector_rank: usize,
    /// Number of candidate tokens per position for `candidate_selector` (`0` when absent).
    #[serde(default)]
    pub selector_top_k: usize,
    /// Optional logits output multiplier (default `1.0`).
    #[serde(default = "default_one_f32")]
    pub output_multiplier: f32,
    /// Optional final logit softcapping applied after bilinear edge scores.
    #[serde(default)]
    pub final_logit_softcapping: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DFlash2Config {
    pub hidden_size: i32,
    pub vocab_size: i32,
    #[serde(default)]
    pub draft_vocab_size: Option<i32>,
    pub num_hidden_layers: usize,
    pub intermediate_size: i32,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub head_dim: i32,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_dflash_block_size")]
    pub block_size: usize,
    #[serde(default = "default_true")]
    pub is_causal: bool,
    #[serde(default = "default_dflash_sliding_window")]
    pub sliding_window: usize,
    #[serde(default = "default_true")]
    pub use_sliding_window: bool,
    #[serde(default)]
    pub dflash_config: Option<DFlash2InnerConfig>,
}

impl DFlash2Config {
    pub fn from_dir(dir: &Path) -> Result<Self, CoreError> {
        let raw = fs::read_to_string(dir.join("config.json"))?;
        Ok(serde_json::from_str(&raw)?)
    }

    pub fn effective_vocab_size(&self) -> i32 {
        self.draft_vocab_size.unwrap_or(self.vocab_size)
    }

    pub fn target_layer_ids(&self) -> Vec<usize> {
        self.dflash_config
            .as_ref()
            .map(|c| c.target_layer_ids.clone())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec![19, 23, 27, 31, 35])
    }

    pub fn mask_token_id(&self) -> u32 {
        self.dflash_config
            .as_ref()
            .map(|c| c.mask_token_id)
            .unwrap_or(248_077)
    }

    pub fn conv_kernel_size(&self) -> usize {
        self.dflash_config
            .as_ref()
            .map(|c| c.conv_kernel_size)
            .unwrap_or(0)
    }

    pub fn conv_group_size(&self) -> usize {
        self.dflash_config
            .as_ref()
            .map(|c| c.conv_group_size)
            .unwrap_or(16)
    }

    pub fn selector_rank(&self) -> usize {
        self.dflash_config
            .as_ref()
            .map(|c| c.selector_rank)
            .unwrap_or(0)
    }

    pub fn selector_top_k(&self) -> usize {
        self.dflash_config
            .as_ref()
            .map(|c| c.selector_top_k)
            .unwrap_or(0)
    }

    pub fn effective_sliding_window(&self) -> Option<usize> {
        if self.use_sliding_window && self.sliding_window > 0 {
            Some(self.sliding_window)
        } else {
            None
        }
    }

    pub fn output_multiplier(&self) -> f32 {
        self.dflash_config
            .as_ref()
            .map(|c| c.output_multiplier)
            .unwrap_or(1.0)
    }

    pub fn final_logit_softcapping(&self) -> Option<f32> {
        self.dflash_config
            .as_ref()
            .and_then(|c| c.final_logit_softcapping)
            .filter(|&v| v > 0.0)
    }
}

// ============================================================================
// Serde Defaults
// ============================================================================

fn default_true() -> bool {
    true
}
fn default_model_type() -> String {
    "qwen4_moe".to_string()
}
fn default_hidden_size() -> i32 {
    2048
}
fn default_num_hidden_layers() -> i32 {
    40
}
fn default_num_attention_heads() -> i32 {
    16
}
fn default_num_key_value_heads() -> i32 {
    2
}
fn default_head_dim() -> i32 {
    256
}
fn default_vocab_size() -> i32 {
    248_320
}
fn default_max_pos() -> i32 {
    1_048_576
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_hc_count() -> i32 {
    4
}
fn default_hc_lowrank() -> i32 {
    256
}
fn default_full_attention_interval() -> i32 {
    4
}
fn default_linear_conv_kernel_dim() -> i32 {
    4
}
fn default_linear_num_key_heads() -> i32 {
    16
}
fn default_linear_num_value_heads() -> i32 {
    32
}
fn default_linear_key_head_dim() -> i32 {
    128
}
fn default_linear_value_head_dim() -> i32 {
    128
}
fn default_output_gate_type() -> String {
    "sigmoid".to_string()
}
fn default_indexer_n_heads() -> i32 {
    4
}
fn default_indexer_kv_heads() -> i32 {
    1
}
fn default_indexer_head_dim() -> i32 {
    128
}
fn default_indexer_budget() -> i32 {
    2048
}
fn default_indexer_compress_ratio() -> i32 {
    4
}
fn default_partial_rotary_factor() -> f32 {
    0.25
}
fn default_rope_theta() -> f32 {
    10_000_000.0
}
fn default_mrope_section() -> Vec<i32> {
    vec![11, 11, 10]
}
fn default_mtp_layer_types() -> Vec<LayerType> {
    vec![LayerType::FullAttention]
}
fn default_mtp_num_hidden_layers() -> i32 {
    1
}
fn default_num_experts() -> i32 {
    256
}
fn default_num_experts_per_tok() -> i32 {
    8
}
fn default_moe_intermediate_size() -> i32 {
    512
}
fn default_shared_expert_intermediate_size() -> i32 {
    512
}
fn default_ple_conv_kernel_size() -> i32 {
    4
}
fn default_ngram_size() -> i32 {
    3
}
fn default_heads_per_ngram() -> i32 {
    8
}
fn default_ngram_vocab_size_base() -> usize {
    10_000_000
}
fn default_make_ngram_vocab_divisible_by() -> usize {
    512
}
fn default_split_ngram_parts() -> usize {
    128
}
fn default_ple_seed() -> u64 {
    42
}
fn default_vision_depth() -> usize {
    27
}
fn default_vision_hidden_size() -> i32 {
    1152
}
fn default_vision_intermediate_size() -> i32 {
    4304
}
fn default_vision_num_heads() -> i32 {
    16
}
fn default_in_channels() -> i32 {
    3
}
fn default_patch_size() -> i32 {
    16
}
fn default_spatial_merge_size() -> i32 {
    2
}
fn default_temporal_patch_size() -> i32 {
    2
}
fn default_num_pos_embed() -> i32 {
    2304
}
fn default_vision_hidden_act() -> String {
    "gelu_pytorch_tanh".to_string()
}
fn default_vision_rope_theta() -> f32 {
    10_000.0
}
fn default_image_token_id() -> i32 {
    248_056
}
fn default_video_token_id() -> i32 {
    248_057
}
fn default_vision_start_token_id() -> i32 {
    248_053
}
fn default_vision_end_token_id() -> i32 {
    248_054
}
fn default_shortest_edge() -> u32 {
    65_536
}
fn default_longest_edge() -> u32 {
    16_777_216
}
fn default_patch_size_u32() -> u32 {
    16
}
fn default_merge_size_u32() -> u32 {
    2
}
fn default_temporal_patch_u32() -> u32 {
    2
}
fn default_image_mean() -> [f32; 3] {
    [0.5, 0.5, 0.5]
}
fn default_image_std() -> [f32; 3] {
    [0.5, 0.5, 0.5]
}
fn default_dflash_block_size() -> usize {
    8
}
fn default_dflash_mask_token_id() -> u32 {
    248_077
}
fn default_dflash_conv_group_size() -> usize {
    16
}
fn default_dflash_sliding_window() -> usize {
    2048
}
fn default_one_f32() -> f32 {
    1.0
}
