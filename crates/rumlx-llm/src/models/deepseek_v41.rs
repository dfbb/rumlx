//! `DeepSeek-V4.1 Flash` (single-machine quantized Flash ONLY) pure-Rust MLX engine.
//!
//! Aligned verbatim with first-party references in `3rd/omlx/omlx/patches/deepseek_v41/`:
//! - `config.py`: full config aliases, CSA2 layer validation, and single-machine Flash hard gate
//!   (rejecting non-Flash multi-node / flagship / oversized checkpoints).
//! - `engram.py` + `storage.py`: independent pure-Rust DeepSeek Engram — **zero Python, never
//!   reusing Qwen4 SplitMix64**:
//!   - `NFKC + NFD + StripAccents + Lowercase + [ \t\r\n]+ -> " " + ^ $ -> \u{e000} + Strip + \u{e000} -> " "`
//!     vocabulary compression via `tokenizers::normalizers`.
//!   - Bit-exact NumPy `SeedSequence(10007 * layer_id)` + `PCG64` + Lemire `Generator.integers`
//!     odd multipliers (`bound <= 2^32` 32-bit buffered Lemire & `bound > 2^32` 64-bit Lemire).
//!   - Global unique prime table across all `(layer_id, ngram, head)`, Rolling XOR, image-token
//!     lookback barrier (`-1` -> `pad_id`, gate zeroed on image tokens), and `dot == 0 -> sigmoid(0.001)`.
//!   - Dual storage backend: In-RAM resident or coalesced `pread` SSD streaming with bounded
//!     `237 MiB` LRU row cache (`DEEPSEEK_ENGRAM_SSD_CACHE_MAX_BYTES`).
//! - `hyper_connection.py` + `language.py`: single-pass mHC with exact `hc_sinkhorn_iters`
//!   (never hardcoded or truncated).
//! - `language.py` + `cache.py` + `mtp.py`: CSA2 compressed sparse MLA with shared
//!   `kv_source_layers` / `index_source_layers`, LoRA-factorized `o_groups` (`wo_a`/`wo_b`),
//!   `compress_rope_theta` + YaRN extrapolation + inverse RoPE on attention output, learnable
//!   `attn_sink [n_heads]`, `norm_eps = 1e-20`, and exact request-level `(kv_rem, gate_rem)`
//!   compressor remainder caching & speculative rollback.
//! - `language.py` + `oqh.py`: `sqrtsoftplus` MoE (`sqrt(logaddexp(raw, 0))`) + `swiglu_limit`
//!   clamping + ungated `shared_experts`, supporting `TrellisExperts` (with automatic
//!   `fold_ungated_shared` `down.tq_rscale * 2.0`), `OqhV1`, `Quantized`, and `Dense` carriers.
//! - `dspark.py` + `mtp.py`: bidirectional DSpark speculative drafter wired through
//!   [`crate::speculative::dspark::DeepSeekV41DSparkDrafter`] with synchronized CSA2 rollback.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::num::NonZeroUsize;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use lru::LruCache;
use memmap2::Mmap;
use parking_lot::Mutex;
use rumlx_core::{
    ArchitectureId, CoreError, GraphEdge, GraphNode, ModelGraphSpec, TraceRegistry,
};
use rumlx_mlx::kernels::GpuSamplingConfig;
use rumlx_mlx::kernels::trellis::TrellisActivation;
use rumlx_mlx::nn::{
    Embedding, Linear, MaybeQuantizedEmbedding, MaybeQuantizedLinear, QuantizedEmbedding,
    QuantizedLinear, SwitchLinear,
};
use rumlx_mlx::oqh::{TrellisExperts, TrellisFoldedMoE};
use rumlx_mlx::telemetry::{QmmDispatchMode, current_qmm_dispatch_mode, with_qmm_dispatch_mode};
use rumlx_mlx::{
    Dtype, LinearWeightKind, MlxArray, MlxError, QuantMode, SafetensorsLoader, eval, ops,
};
use safetensors::SafeTensors;
use serde_json::Value;
use tokenizers::normalizers::replace::ReplacePattern;
use tokenizers::normalizers::{
    Lowercase, NFD, NFKC, NormalizerWrapper, Replace, Sequence, Strip, StripAccents,
};
use tokenizers::{NormalizedString, Normalizer};

use crate::config::{
    DEEPSEEK_V41_FLASH_MAX_DISK_BYTES, DEEPSEEK_V41_FLASH_MAX_HIDDEN_SIZE,
    DEEPSEEK_V41_FLASH_MAX_LAYERS, DEEPSEEK_V41_FLASH_MAX_MOE_PARAMS, EosTokenId,
    LlmEffectiveParams, ResolvedPleMode, validate_deepseek_v41_flash_config_json,
    validate_deepseek_v41_flash_path,
};
use crate::qwen4::model::LogitsMode;
use crate::qwen4::ple::PLE_ROW_CACHE_MAX_BYTES;
use crate::speculative::dspark::{
    DeepSeekV41DSparkConfig, DeepSeekV41DSparkDrafter, DeepSeekV41DSparkState,
};
use crate::tokenizer::{
    DEEPSEEK_V41_DEFAULT_EOS_ID, DEEPSEEK_V41_DEFAULT_IMAGE_TOKEN_ID, DeepSeekV41ChatAdapter,
    Qwen4Tokenizer,
};
use crate::traits::{
    GenericDraftOutput, HiddenTap, HiddenTapKind, LlmCache, LlmForwardOutput, LlmModel,
    LlmModelInfo, ModelChatAdapter, SpeculativeCapability, SpeculativeDraftState,
};

/// Hard LRU memory ceiling for DeepSeek-V4.1 SSD-streamed Engram rows (**237 MiB**).
pub const DEEPSEEK_ENGRAM_SSD_CACHE_MAX_BYTES: usize = PLE_ROW_CACHE_MAX_BYTES;
const ENGRAM_PREAD_MAX_GAP: usize = 64 * 1024;
const ENGRAM_PREAD_MAX_SPAN: usize = 4 * 1024 * 1024;

// ============================================================================
// 1. Configuration & Single-Machine Flash Hard Gate (`config.py`)
// ============================================================================

/// Per-table Engram storage specification parsed from `config.json -> omlx_deepseek_v41.engram_tables`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeepSeekEngramTableManifest {
    pub weight_key: String,
    pub weight_file: String,
    pub scale_key: Option<String>,
    pub scale_file: Option<String>,
    pub bias_key: Option<String>,
    pub bias_file: Option<String>,
    pub global_scale_key: Option<String>,
    pub global_scale_file: Option<String>,
    pub bits: Option<i32>,
    pub group_size: Option<i32>,
    pub mode: Option<QuantMode>,
}

fn parse_engram_quant_mode(s: &str) -> Option<QuantMode> {
    match s.to_ascii_lowercase().as_str() {
        "affine" => Some(QuantMode::Affine),
        "nvfp4" => Some(QuantMode::Nvfp4),
        "mxfp4" => Some(QuantMode::Mxfp4),
        "mxfp8" => Some(QuantMode::Mxfp8),
        _ => None,
    }
}

fn parse_engram_tables_manifest(root: &Value) -> HashMap<String, DeepSeekEngramTableManifest> {
    let mut out = HashMap::new();
    let Some(tables) = root
        .get("omlx_deepseek_v41")
        .and_then(|o| o.get("engram_tables"))
        .and_then(Value::as_object)
    else {
        return out;
    };
    for (module, spec_val) in tables {
        let Some(spec) = spec_val.as_object() else {
            continue;
        };
        let Some(weight_key) = spec.get("weight_key").and_then(Value::as_str) else {
            continue;
        };
        let Some(weight_file) = spec.get("weight_file").and_then(Value::as_str) else {
            continue;
        };
        let scale_key = spec
            .get("scale_key")
            .or_else(|| spec.get("scales_key"))
            .and_then(Value::as_str)
            .map(String::from);
        let scale_file = spec
            .get("scale_file")
            .or_else(|| spec.get("scales_file"))
            .and_then(Value::as_str)
            .map(String::from);
        let bias_key = spec
            .get("bias_key")
            .or_else(|| spec.get("biases_key"))
            .and_then(Value::as_str)
            .map(String::from);
        let bias_file = spec
            .get("bias_file")
            .or_else(|| spec.get("biases_file"))
            .and_then(Value::as_str)
            .map(String::from);
        let global_scale_key = spec
            .get("global_scale_key")
            .and_then(Value::as_str)
            .map(String::from);
        let global_scale_file = spec
            .get("global_scale_file")
            .and_then(Value::as_str)
            .map(String::from);
        let bits = spec.get("bits").and_then(Value::as_i64).map(|v| v as i32);
        let group_size = spec
            .get("group_size")
            .and_then(Value::as_i64)
            .map(|v| v as i32);
        let mode = spec
            .get("mode")
            .and_then(Value::as_str)
            .and_then(parse_engram_quant_mode);
        out.insert(
            module.clone(),
            DeepSeekEngramTableManifest {
                weight_key: weight_key.to_string(),
                weight_file: weight_file.to_string(),
                scale_key,
                scale_file,
                bias_key,
                bias_file,
                global_scale_key,
                global_scale_file,
                bits,
                group_size,
                mode,
            },
        );
    }
    out
}

/// Full `DeepSeek-V4.1 Flash` model configuration (`3rd/omlx/omlx/patches/deepseek_v41/config.py`).
#[derive(Debug, Clone)]
pub struct DeepSeekV41Config {
    pub model_type: String,
    pub is_flash: Option<bool>,
    pub variant: Option<String>,
    pub has_quantization: bool,
    pub max_seq_len: usize,
    pub vocab_size: usize,
    pub dim: usize,
    pub moe_inter_dim: usize,
    pub n_layers: usize,
    pub n_mtp_layers: usize,
    pub n_heads: usize,
    // MoE
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub n_activated_experts: usize,
    pub score_func: String,
    pub gate_temp: f32,
    pub norm_topk_prob: bool,
    pub route_scale: f32,
    pub swiglu_limit: f32,
    // CSA2 Attention
    pub q_lora_rank: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub norm_eps: f32,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub window_size: usize,
    pub compress_ratios: Vec<usize>,
    pub kv_source_layers: Vec<usize>,
    pub index_source_layers: Vec<usize>,
    pub compress_rope_theta: f32,
    pub original_seq_len: usize,
    pub rope_theta: f32,
    pub rope_factor: f32,
    pub beta_fast: usize,
    pub beta_slow: usize,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer: i32,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    // mHC Hyper-Connections
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    // Independent DeepSeek Engram
    pub engram_layer_ids: Vec<usize>,
    pub engram_num_embeddings: Vec<usize>,
    pub engram_max_ngram_size: usize,
    pub engram_vocab_size: usize,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_pad_id: usize,
    pub engram_compressed_vocab_size: usize,
    pub engram_tables: HashMap<String, DeepSeekEngramTableManifest>,
    // Vision / Multimodal flags
    pub vision_n_layers: usize,
    pub image_token_id: u32,
    // DSpark speculative drafting
    pub preserve_mtp: bool,
    pub dspark_block_size: usize,
    pub dspark_noise_token_id: u32,
    pub dspark_target_layer_ids: Vec<usize>,
    pub dspark_markov_rank: usize,
    pub dspark_n_routed_experts: usize,
    pub dspark_n_activated_experts: usize,
    // Tokenizer / Stop IDs
    pub eos_token_ids: Vec<u32>,
}

impl Default for DeepSeekV41Config {
    fn default() -> Self {
        Self {
            model_type: "deepseek_v41".to_string(),
            is_flash: Some(true),
            variant: Some("flash".to_string()),
            has_quantization: true,
            max_seq_len: 4096,
            vocab_size: 129_280,
            dim: 1024,
            moe_inter_dim: 1024,
            n_layers: 5,
            n_mtp_layers: 1,
            n_heads: 16,
            n_routed_experts: 8,
            n_shared_experts: 1,
            n_activated_experts: 2,
            score_func: "sqrtsoftplus".to_string(),
            gate_temp: 1.0,
            norm_topk_prob: true,
            route_scale: 1.0,
            swiglu_limit: 0.0,
            q_lora_rank: 256,
            head_dim: 128,
            rope_head_dim: 32,
            norm_eps: 1e-20,
            o_groups: 8,
            o_lora_rank: 256,
            window_size: 128,
            compress_ratios: vec![0, 2, 2, 1, 1, 0],
            kv_source_layers: vec![1, 3],
            index_source_layers: vec![1, 3],
            compress_rope_theta: 40_000.0,
            original_seq_len: 0,
            rope_theta: 10_000.0,
            rope_factor: 40.0,
            beta_fast: 32,
            beta_slow: 1,
            index_n_heads: 16,
            index_head_dim: 64,
            index_topk: 64,
            candidate_source_layer: -1,
            candidate_topk_blocks: 0,
            candidate_block_size: 0,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            engram_layer_ids: Vec::new(),
            engram_num_embeddings: Vec::new(),
            engram_max_ngram_size: 1,
            engram_vocab_size: 0,
            engram_n_heads: 0,
            engram_head_dim: 0,
            engram_pad_id: 2,
            engram_compressed_vocab_size: 0,
            engram_tables: HashMap::new(),
            vision_n_layers: 0,
            image_token_id: DEEPSEEK_V41_DEFAULT_IMAGE_TOKEN_ID,
            preserve_mtp: false,
            dspark_block_size: 0,
            dspark_noise_token_id: 0,
            dspark_target_layer_ids: Vec::new(),
            dspark_markov_rank: 256,
            dspark_n_routed_experts: 0,
            dspark_n_activated_experts: 0,
            eos_token_ids: vec![DEEPSEEK_V41_DEFAULT_EOS_ID],
        }
    }
}

impl DeepSeekV41Config {
    pub fn from_model_dir(model_dir: &Path, disk_bytes: u64) -> Result<Self, MlxError> {
        validate_deepseek_v41_flash_path(model_dir, disk_bytes).map_err(MlxError::Core)?;
        let cfg_path = model_dir.join("config.json");
        let raw = fs::read_to_string(&cfg_path).map_err(|e| {
            MlxError::Core(CoreError::InvalidConfig(format!(
                "failed to read {}: {e}",
                cfg_path.display()
            )))
        })?;
        let val: Value = serde_json::from_str(&raw)?;
        // `validate_deepseek_v41_flash_path` above already deducted `.engram.embed.` bytes
        // and verified the non-Engram disk ceiling; pass `0` to avoid double-counting raw disk bytes.
        Self::from_json_value(&val, 0)
    }

    pub fn from_json_value(root: &Value, disk_bytes: u64) -> Result<Self, MlxError> {
        // Hard single-machine Flash size gate before allocating any structures.
        validate_deepseek_v41_flash_config_json(root, disk_bytes).map_err(MlxError::Core)?;

        let tc = root
            .get("text_config")
            .filter(|v| v.is_object())
            .unwrap_or(root);

        let get_usize = |keys: &[&str], default: usize| -> usize {
            for &k in keys {
                if let Some(v) = tc.get(k).or_else(|| root.get(k)).and_then(Value::as_u64) {
                    return v as usize;
                }
            }
            default
        };
        let get_i32 = |keys: &[&str], default: i32| -> i32 {
            for &k in keys {
                if let Some(v) = tc.get(k).or_else(|| root.get(k)).and_then(Value::as_i64) {
                    return v as i32;
                }
            }
            default
        };
        let get_f32 = |keys: &[&str], default: f32| -> f32 {
            for &k in keys {
                if let Some(v) = tc.get(k).or_else(|| root.get(k)).and_then(Value::as_f64) {
                    return v as f32;
                }
            }
            default
        };
        let get_bool = |keys: &[&str], default: bool| -> bool {
            for &k in keys {
                if let Some(v) = tc.get(k).or_else(|| root.get(k)).and_then(Value::as_bool) {
                    return v;
                }
            }
            default
        };
        let get_usize_vec = |keys: &[&str], default: Vec<usize>| -> Vec<usize> {
            for &k in keys {
                if let Some(arr) = tc.get(k).or_else(|| root.get(k)).and_then(Value::as_array) {
                    return arr
                        .iter()
                        .filter_map(|v| v.as_u64().map(|x| x as usize))
                        .collect();
                }
            }
            default
        };

        let rope = tc
            .get("rope_scaling")
            .or_else(|| root.get("rope_scaling"))
            .filter(|v| v.is_object());

        let original_seq_len = rope
            .and_then(|r| r.get("original_max_position_embeddings").and_then(Value::as_u64))
            .map(|v| v as usize)
            .unwrap_or_else(|| get_usize(&["original_seq_len"], 0));
        let rope_factor = rope
            .and_then(|r| r.get("factor").and_then(Value::as_f64))
            .map(|v| v as f32)
            .unwrap_or_else(|| get_f32(&["rope_factor"], 1.0));
        let beta_fast = rope
            .and_then(|r| r.get("beta_fast").and_then(Value::as_u64))
            .map(|v| v as usize)
            .unwrap_or_else(|| get_usize(&["beta_fast"], 32));
        let beta_slow = rope
            .and_then(|r| r.get("beta_slow").and_then(Value::as_u64))
            .map(|v| v as usize)
            .unwrap_or_else(|| get_usize(&["beta_slow"], 1));

        let n_layers = get_usize(&["num_hidden_layers", "n_layers"], 5);
        let n_mtp_layers = get_usize(&["num_nextn_predict_layers", "n_mtp_layers"], 0);
        let compress_ratios = get_usize_vec(
            &["compress_ratios"],
            vec![0; n_layers + n_mtp_layers],
        );

        let preserve_mtp = root
            .get("omlx_deepseek_v41")
            .and_then(|o| o.get("preserve_mtp"))
            .and_then(Value::as_bool)
            .or_else(|| tc.get("preserve_mtp").and_then(Value::as_bool))
            .or_else(|| root.get("preserve_mtp").and_then(Value::as_bool))
            .unwrap_or(false);

        let has_quantization = root.get("quantization").is_some_and(Value::is_object)
            || tc.get("quantization").is_some_and(Value::is_object)
            || root.get("quantization_config").is_some_and(Value::is_object)
            || tc.get("quantization_config").is_some_and(Value::is_object)
            || root.get("omlx_oqh").is_some_and(Value::is_object)
            || root
                .get("omlx_deepseek_v41")
                .and_then(|o| o.get("quantized_modules"))
                .and_then(Value::as_object)
                .is_some_and(|m| !m.is_empty())
            || tc
                .get("dtype")
                .and_then(Value::as_str)
                .is_some_and(|d| d.eq_ignore_ascii_case("fp8") || d.eq_ignore_ascii_case("fp4"))
            || tc
                .get("expert_dtype")
                .and_then(Value::as_str)
                .is_some_and(|d| d.eq_ignore_ascii_case("fp4") || d.eq_ignore_ascii_case("fp8"));

        let eos_raw = tc.get("eos_token_id").or_else(|| root.get("eos_token_id"));
        let mut eos_token_ids: Vec<u32> = eos_raw
            .and_then(|v| serde_json::from_value::<EosTokenId>(v.clone()).ok())
            .map(|e| {
                e.as_vec()
                    .into_iter()
                    .filter(|&id| id >= 0)
                    .map(|id| id as u32)
                    .collect()
            })
            .unwrap_or_default();
        if eos_token_ids.is_empty() {
            eos_token_ids.push(DEEPSEEK_V41_DEFAULT_EOS_ID);
        }

        let vision_n_layers = root
            .get("vision_config")
            .and_then(|v| v.get("num_hidden_layers").or_else(|| v.get("n_layers")))
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or_else(|| get_usize(&["vision_n_layers"], 0));

        let cfg = Self {
            model_type: tc
                .get("model_type")
                .or_else(|| root.get("model_type"))
                .and_then(Value::as_str)
                .unwrap_or("deepseek_v41")
                .to_string(),
            is_flash: tc
                .get("is_flash")
                .or_else(|| root.get("is_flash"))
                .and_then(Value::as_bool),
            variant: tc
                .get("variant")
                .or_else(|| root.get("variant"))
                .and_then(Value::as_str)
                .map(String::from),
            has_quantization,
            max_seq_len: get_usize(&["max_position_embeddings", "max_seq_len"], 4096),
            vocab_size: get_usize(&["vocab_size"], 129_280),
            dim: get_usize(&["hidden_size", "dim"], 1024),
            moe_inter_dim: get_usize(&["moe_intermediate_size", "moe_inter_dim"], 1024),
            n_layers,
            n_mtp_layers,
            n_heads: get_usize(&["num_attention_heads", "n_heads"], 16),
            n_routed_experts: get_usize(&["n_routed_experts", "num_experts"], 8),
            n_shared_experts: get_usize(&["n_shared_experts"], 1),
            n_activated_experts: get_usize(&["num_experts_per_tok", "n_activated_experts"], 2),
            score_func: tc
                .get("scoring_func")
                .or_else(|| tc.get("score_func"))
                .or_else(|| root.get("scoring_func"))
                .or_else(|| root.get("score_func"))
                .and_then(Value::as_str)
                .unwrap_or("sqrtsoftplus")
                .to_ascii_lowercase(),
            gate_temp: get_f32(&["gate_temp"], 1.0),
            norm_topk_prob: get_bool(&["norm_topk_prob"], true),
            route_scale: get_f32(&["routed_scaling_factor", "route_scale"], 1.0),
            swiglu_limit: get_f32(&["swiglu_limit"], 0.0),
            q_lora_rank: get_usize(&["q_lora_rank"], 256),
            head_dim: get_usize(&["head_dim"], 128),
            rope_head_dim: get_usize(&["qk_rope_head_dim", "rope_head_dim"], 32),
            norm_eps: get_f32(&["rms_norm_eps", "norm_eps"], 1e-20),
            o_groups: get_usize(&["o_groups"], 8),
            o_lora_rank: get_usize(&["o_lora_rank"], 256),
            window_size: get_usize(&["sliding_window", "window_size"], 128),
            compress_ratios,
            kv_source_layers: get_usize_vec(&["kv_source_layer_ids", "kv_source_layers"], Vec::new()),
            index_source_layers: get_usize_vec(
                &["index_source_layer_ids", "index_source_layers"],
                Vec::new(),
            ),
            compress_rope_theta: get_f32(&["compress_rope_theta"], 40_000.0),
            original_seq_len,
            rope_theta: get_f32(&["rope_theta"], 10_000.0),
            rope_factor,
            beta_fast,
            beta_slow,
            index_n_heads: get_usize(&["index_n_heads"], 16),
            index_head_dim: get_usize(&["index_head_dim"], 64),
            index_topk: get_usize(&["index_topk"], 64),
            candidate_source_layer: get_i32(
                &["candidate_source_layer_id", "candidate_source_layer"],
                -1,
            ),
            candidate_topk_blocks: get_usize(&["candidate_topk_blocks"], 0),
            candidate_block_size: get_usize(&["candidate_block_size"], 0),
            hc_mult: get_usize(&["hc_mult"], 4),
            hc_sinkhorn_iters: get_usize(&["hc_sinkhorn_iters"], 20),
            hc_eps: get_f32(&["hc_eps"], 1e-6),
            engram_layer_ids: get_usize_vec(&["engram_layer_ids"], Vec::new()),
            engram_num_embeddings: get_usize_vec(&["engram_num_embeddings"], Vec::new()),
            engram_max_ngram_size: get_usize(&["engram_max_ngram_size"], 1),
            engram_vocab_size: get_usize(&["engram_vocab_size"], 0),
            engram_n_heads: get_usize(&["engram_n_heads"], 0),
            engram_head_dim: get_usize(&["engram_head_dim"], 0),
            engram_pad_id: get_usize(&["engram_pad_token_id", "engram_pad_id"], 2),
            engram_compressed_vocab_size: get_usize(&["engram_compressed_vocab_size"], 0),
            engram_tables: parse_engram_tables_manifest(root),
            vision_n_layers,
            image_token_id: get_usize(
                &["image_token_id"],
                DEEPSEEK_V41_DEFAULT_IMAGE_TOKEN_ID as usize,
            ) as u32,
            preserve_mtp,
            dspark_block_size: get_usize(&["dspark_block_size"], 0),
            dspark_noise_token_id: get_usize(&["dspark_noise_token_id"], 0) as u32,
            dspark_target_layer_ids: get_usize_vec(&["dspark_target_layer_ids"], Vec::new()),
            dspark_markov_rank: get_usize(&["dspark_markov_rank"], 256),
            dspark_n_routed_experts: get_usize(&["dspark_n_routed_experts"], 0),
            dspark_n_activated_experts: get_usize(
                &["dspark_num_experts_per_tok", "dspark_n_activated_experts"],
                0,
            ),
            eos_token_ids,
        };
        cfg.validate(disk_bytes)?;
        Ok(cfg)
    }

    /// Enforces the single-machine quantized Flash size ceiling (aligned with `discovery.rs`
    /// and `config.rs`).
    pub fn validate_flash_single_machine(&self, disk_bytes: u64) -> Result<(), MlxError> {
        if self.is_flash == Some(false) {
            return Err(MlxError::Core(CoreError::UnsupportedCapability(
                "DeepSeek-V4.1 config sets `is_flash=false`; only single-machine quantized DeepSeek-V4.1 Flash is supported".into(),
            )));
        }
        if let Some(ref variant) = self.variant {
            let vl = variant.to_ascii_lowercase();
            if matches!(vl.as_str(), "full" | "base" | "multi_node" | "flagship") {
                return Err(MlxError::Core(CoreError::UnsupportedCapability(format!(
                    "DeepSeek-V4.1 variant `{variant}` is non-Flash; only single-machine quantized Flash is supported"
                ))));
            }
        }
        if self.n_layers as u64 > DEEPSEEK_V41_FLASH_MAX_LAYERS {
            return Err(MlxError::Core(CoreError::UnsupportedCapability(format!(
                "DeepSeek-V4.1 n_layers={} (> {DEEPSEEK_V41_FLASH_MAX_LAYERS}); non-Flash multi-node checkpoints are rejected",
                self.n_layers
            ))));
        }
        if self.dim as u64 > DEEPSEEK_V41_FLASH_MAX_HIDDEN_SIZE {
            return Err(MlxError::Core(CoreError::UnsupportedCapability(format!(
                "DeepSeek-V4.1 dim={} (> {DEEPSEEK_V41_FLASH_MAX_HIDDEN_SIZE}) exceeds single-machine Flash limit",
                self.dim
            ))));
        }
        let est_moe_params = (self.n_layers as u128)
            .saturating_mul(self.n_routed_experts as u128)
            .saturating_mul(3)
            .saturating_mul(self.dim as u128)
            .saturating_mul(self.moe_inter_dim as u128);
        if est_moe_params > DEEPSEEK_V41_FLASH_MAX_MOE_PARAMS {
            return Err(MlxError::Core(CoreError::UnsupportedCapability(format!(
                "DeepSeek-V4.1 estimated MoE parameter count ({:.1}B) exceeds single-machine Flash ceiling",
                est_moe_params as f64 / 1e9
            ))));
        }
        if !self.has_quantization {
            let est_unquant_bytes = est_moe_params.saturating_mul(2);
            if est_unquant_bytes > crate::config::DEEPSEEK_V41_FLASH_MAX_UNQUANTIZED_BYTES as u128 {
                return Err(MlxError::Core(CoreError::UnsupportedCapability(format!(
                    "unquantized DeepSeek-V4.1 estimated BF16 footprint ({:.1} GiB) exceeds single-machine Flash ceiling",
                    est_unquant_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                ))));
            }
        }
        if disk_bytes > DEEPSEEK_V41_FLASH_MAX_DISK_BYTES {
            return Err(MlxError::Core(CoreError::UnsupportedCapability(format!(
                "DeepSeek-V4.1 on-disk footprint ({:.1} GiB) exceeds single-machine Flash ceiling",
                disk_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            ))));
        }
        Ok(())
    }

    /// Validates both the single-machine Flash gate and structural CSA2/MoE/Engram invariants
    /// (`config.py:242-272`).
    pub fn validate(&self, disk_bytes: u64) -> Result<(), MlxError> {
        self.validate_flash_single_machine(disk_bytes)?;
        if self.n_layers == 0 {
            return Err(MlxError::Core(CoreError::InvalidConfig(
                "DeepSeek-V4.1 n_layers must be > 0".into(),
            )));
        }
        if self.compress_ratios.len() < self.n_layers {
            return Err(MlxError::Core(CoreError::InvalidConfig(
                "compress_ratios must cover every backbone layer".into(),
            )));
        }
        if self.o_groups == 0 || !self.n_heads.is_multiple_of(self.o_groups) || !self.head_dim.is_multiple_of(32) {
            return Err(MlxError::Core(CoreError::InvalidConfig(
                "Attention heads must divide into o_groups; head_dim must divide by 32".into(),
            )));
        }
        if !self.rope_head_dim.is_multiple_of(2)
            || self.rope_head_dim > self.head_dim.min(self.index_head_dim)
        {
            return Err(MlxError::Core(CoreError::InvalidConfig(
                "Invalid RoPE head dimension".into(),
            )));
        }
        if !self.index_head_dim.is_multiple_of(32) || self.n_shared_experts != 1 {
            return Err(MlxError::Core(CoreError::InvalidConfig(
                "Expected 32-aligned index heads and one shared expert".into(),
            )));
        }
        if self.n_activated_experts == 0 || self.n_activated_experts > self.n_routed_experts {
            return Err(MlxError::Core(CoreError::InvalidConfig(
                "Invalid routed expert count".into(),
            )));
        }
        let mut source: Option<usize> = None;
        let mut index: Option<usize> = None;
        for (i, &ratio) in self.compress_ratios.iter().take(self.n_layers).enumerate() {
            if self.kv_source_layers.contains(&i) {
                source = Some(i);
                index = None;
            }
            if self.index_source_layers.contains(&i) {
                index = Some(i);
            }
            if ratio > 0 {
                let ok = source.is_some_and(|s| self.compress_ratios[s] == ratio) && index.is_some();
                if !ok {
                    return Err(MlxError::Core(CoreError::InvalidConfig(format!(
                        "Layer {i} has no compatible KV/index source for ratio {ratio}"
                    ))));
                }
            }
        }
        if self.engram_layer_ids.len() != self.engram_num_embeddings.len() {
            return Err(MlxError::Core(CoreError::InvalidConfig(
                "Engram layer/table counts differ".into(),
            )));
        }
        Ok(())
    }

    pub fn get_moe_config(&self, layer_id: usize) -> (usize, usize) {
        if layer_id < self.n_layers {
            (self.n_routed_experts, self.n_activated_experts)
        } else {
            (
                if self.dspark_n_routed_experts > 0 {
                    self.dspark_n_routed_experts
                } else {
                    self.n_routed_experts
                },
                if self.dspark_n_activated_experts > 0 {
                    self.dspark_n_activated_experts
                } else {
                    self.n_activated_experts
                },
            )
        }
    }

    pub fn dspark_config(&self) -> Option<DeepSeekV41DSparkConfig> {
        if self.dspark_block_size == 0
            || self.n_mtp_layers == 0
            || self.dspark_target_layer_ids.is_empty()
        {
            return None;
        }
        let (routed, active) = self.get_moe_config(self.n_layers);
        Some(DeepSeekV41DSparkConfig {
            dim: self.dim,
            vocab_size: self.vocab_size,
            n_heads: self.n_heads,
            head_dim: self.head_dim,
            rope_head_dim: self.rope_head_dim,
            q_lora_rank: self.q_lora_rank,
            o_groups: self.o_groups,
            o_lora_rank: self.o_lora_rank,
            norm_eps: self.norm_eps,
            rope_theta: self.rope_theta,
            window_size: self.window_size,
            hc_mult: self.hc_mult,
            hc_sinkhorn_iters: self.hc_sinkhorn_iters,
            hc_eps: self.hc_eps,
            dspark_block_size: self.dspark_block_size,
            dspark_noise_token_id: self.dspark_noise_token_id,
            dspark_target_layer_ids: self.dspark_target_layer_ids.clone(),
            dspark_markov_rank: self.dspark_markov_rank,
            n_mtp_layers: self.n_mtp_layers,
            dspark_n_routed_experts: routed,
            dspark_n_activated_experts: active,
            moe_inter_dim: self.moe_inter_dim,
            score_func: self.score_func.clone(),
            gate_temp: self.gate_temp,
            norm_topk_prob: self.norm_topk_prob,
            route_scale: self.route_scale,
            swiglu_limit: self.swiglu_limit,
        })
    }
}

// ============================================================================
// 2. Exact Numerical Primitives: RMSNorm (1e-20), RoPE + YaRN, mHC Sinkhorn
// ============================================================================

/// FP32-accumulated RMSNorm supporting `norm_eps = 1e-20` (`language.py:55-60`).
pub fn rms_norm_v41(x: &MlxArray, weight: &MlxArray, eps: f32) -> Result<MlxArray, MlxError> {
    let dt = x.dtype();
    let f = x.astype(Dtype::Float32)?;
    let sq = f.mul(&f)?;
    let mean_sq = ops::mean_axis(&sq, -1, true)?;
    let denom = mean_sq.add(&MlxArray::from_f32(eps))?;
    let inv = denom.rsqrt()?;
    let w = weight.astype(Dtype::Float32)?;
    let out = f.mul(&inv)?.mul(&w)?;
    if dt == Dtype::Float32 {
        Ok(out)
    } else {
        out.astype(dt)
    }
}

/// Safe linear forward enforcing §5.2 rule: FP32 activations are cast to BF16/FP16 before
/// quantized/oQh/Trellis kernels, while dense linear retains exact FP32 when requested.
///
/// Under [`QmmDispatchMode::VerifyRowExact`] (speculative verification blocks `M in 2..=16`),
/// dense projections match `engram.py:174-184` by evaluating each row independently so multi-row
/// BF16 GEMM reduction order cannot drift from `M=1` serial decode.
pub fn linear_forward_v41(
    lin: &MaybeQuantizedLinear,
    x: &MlxArray,
) -> Result<MlxArray, MlxError> {
    if lin.is_quantized() && x.dtype() == Dtype::Float32 {
        let act_dt = match lin.activation_dtype() {
            Dtype::Float16 => Dtype::Float16,
            _ => Dtype::BFloat16,
        };
        let x_cast = x.astype(act_dt)?;
        lin.forward(&x_cast)
    } else if !lin.is_quantized() {
        let w_dt = lin.activation_dtype();
        let x_in = if x.dtype() != w_dt {
            x.astype(w_dt)?
        } else {
            x.clone()
        };
        if current_qmm_dispatch_mode() == QmmDispatchMode::VerifyRowExact && x_in.ndim() >= 2 {
            let k = x_in.dim(-1);
            let m = (x_in.size() / (k.max(1) as usize)) as i32;
            if (2..=16).contains(&m) {
                let mut lead = x_in.shape()[..x_in.ndim() - 1].to_vec();
                let flat = x_in.reshape(&[m, k])?;
                let mut rows = Vec::with_capacity(m as usize);
                for r in 0..m {
                    rows.push(lin.forward(&flat.slice_axis(0, r, r + 1)?)?);
                }
                let refs: Vec<&MlxArray> = rows.iter().collect();
                lead.push(lin.out_features());
                return ops::concatenate(&refs, 0)?.reshape(&lead);
            }
        }
        lin.forward(&x_in)
    } else {
        lin.forward(x)
    }
}

/// Exact DeepSeek-V4.1 RoPE + YaRN frequency table (`language.py:88-116`).
pub fn compute_deepseek_v41_rope_freqs(
    d: usize,
    base: f32,
    original_seq_len: usize,
    factor: f32,
    beta_fast: usize,
    beta_slow: usize,
) -> Vec<f32> {
    let half = d / 2;
    let mut freqs = Vec::with_capacity(half);
    for k in 0..half {
        let exp = (2 * k) as f32 / (d as f32);
        let power = (base as f64).powf(exp as f64) as f32;
        freqs.push(1.0f32 / power);
    }
    if original_seq_len > 0 && factor != 1.0 {
        let corrected = |rotations: f64| -> f64 {
            (d as f64)
                * ((original_seq_len as f64) / (rotations * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * (base as f64).ln())
        };
        let low = corrected(beta_fast as f64).floor().max(0.0);
        let high = corrected(beta_slow as f64).ceil().min((d.saturating_sub(1)) as f64);
        let denom = (high - low).max(1e-3) as f32;
        for (k, freq) in freqs.iter_mut().enumerate() {
            let ramp = (((k as f32) - (low as f32)) / denom).clamp(0.0, 1.0);
            let smooth = 1.0f32 - ramp;
            *freq = (*freq / factor) * (1.0f32 - smooth) + (*freq) * smooth;
        }
    }
    freqs
}

/// Applies DeepSeek-V4.1 RoPE (or inverse RoPE) to the **last** `rope_head_dim` dimensions of `x`
/// (`[B, L, ..., D]`) using adjacent complex pairs in FP32 (`language.py:132-182`).
#[allow(clippy::too_many_arguments)]
pub fn apply_rope_v41(
    x: &MlxArray,
    positions: &[i64],
    rope_head_dim: usize,
    rope_theta: f32,
    compress_rope_theta: f32,
    original_seq_len: usize,
    rope_factor: f32,
    beta_fast: usize,
    beta_slow: usize,
    compressed: bool,
    inverse: bool,
) -> Result<MlxArray, MlxError> {
    if rope_head_dim == 0 || x.size() == 0 {
        return Ok(x.clone());
    }
    let ndim = x.ndim();
    if ndim < 3 {
        return Err(MlxError::ShapeMismatch(format!(
            "apply_rope_v41 expected ndim >= 3, got {ndim}"
        )));
    }
    let shape = x.shape();
    let seq_len = shape[1] as usize;
    if positions.len() != seq_len {
        return Err(MlxError::ShapeMismatch(format!(
            "apply_rope_v41 positions len {} != seq_len {}",
            positions.len(),
            seq_len
        )));
    }
    let d_total = *shape.last().unwrap() as usize;
    if rope_head_dim > d_total {
        return Err(MlxError::ShapeMismatch(format!(
            "rope_head_dim {rope_head_dim} > tensor last dim {d_total}"
        )));
    }
    let half = rope_head_dim / 2;
    let base = if compressed {
        compress_rope_theta
    } else {
        rope_theta
    };
    let orig = if compressed { original_seq_len } else { 0 };
    let freqs = compute_deepseek_v41_rope_freqs(
        rope_head_dim,
        base,
        orig,
        rope_factor,
        beta_fast,
        beta_slow,
    );

    let mut cos_vals = Vec::with_capacity(seq_len * half);
    let mut sin_vals = Vec::with_capacity(seq_len * half);
    for &pos in positions {
        let p_f32 = pos as f32;
        for &freq in &freqs {
            // Exact `fl32(pos * freq)` evaluated in f64 then rounded to f32 (`language.py:139`).
            let angle = (p_f32 * freq) as f64;
            cos_vals.push(angle.cos() as f32);
            let s = angle.sin() as f32;
            sin_vals.push(if inverse { -s } else { s });
        }
    }

    let mut bc_shape = vec![1i32, seq_len as i32];
    bc_shape.extend(std::iter::repeat_n(1i32, ndim - 3));
    bc_shape.push(half as i32);

    let cos = MlxArray::from_slice_f32(&cos_vals, &bc_shape)?;
    let sin = MlxArray::from_slice_f32(&sin_vals, &bc_shape)?;

    let split_at = (d_total - rope_head_dim) as i32;
    let tail = x
        .slice_axis(-1, split_at, d_total as i32)?
        .astype(Dtype::Float32)?;

    let mut pair_shape = shape[..ndim - 1].to_vec();
    pair_shape.push(half as i32);
    pair_shape.push(2);
    let pairs = tail.reshape(&pair_shape)?;
    let a = pairs.slice_axis(-1, 0, 1)?.squeeze_axis(-1)?;
    let b = pairs.slice_axis(-1, 1, 2)?.squeeze_axis(-1)?;

    let rot_a = a.mul(&cos)?.sub(&b.mul(&sin)?)?;
    let rot_b = a.mul(&sin)?.add(&b.mul(&cos)?)?;
    let stacked = ops::stack(&[&rot_a, &rot_b], -1)?;

    let mut tail_shape = shape[..ndim - 1].to_vec();
    tail_shape.push(rope_head_dim as i32);
    let rotated = stacked.reshape(&tail_shape)?.astype(x.dtype())?;

    if split_at == 0 {
        Ok(rotated)
    } else {
        let head = x.slice_axis(-1, 0, split_at)?;
        ops::concatenate(&[&head, &rotated], -1)
    }
}

/// Exact mHC Sinkhorn-Knopp normalization executing **exactly `iters` iterations**
/// (`3rd/omlx/omlx/patches/deepseek_v41/hyper_connection.py:73-78`).
///
/// Because the caller applies `softmax(comb, axis=-1) + eps` prior to Sinkhorn (performing
/// the initial row normalization), iteration 0 normalizes columns (`axis = -2`), and each
/// subsequent iteration `1..iters` normalizes rows (`axis = -1`) then columns (`axis = -2`).
pub fn sinkhorn_knopp_mhc(
    comb: &MlxArray,
    eps: f32,
    iters: usize,
) -> Result<MlxArray, MlxError> {
    let mut cur = comb.astype(Dtype::Float32)?;
    if iters == 0 {
        return Ok(cur);
    }
    let eps_arr = MlxArray::from_f32(eps);
    // Iteration 0: column normalization (`axis = -2`).
    let col_sum = cur.sum_axis(-2, true)?.add(&eps_arr)?;
    cur = cur.div(&col_sum)?;
    // Iterations 1..iters: row normalization (`axis = -1`), then column normalization (`axis = -2`).
    for _ in 1..iters {
        let row_sum = cur.sum_axis(-1, true)?.add(&eps_arr)?;
        cur = cur.div(&row_sum)?;
        let col_sum = cur.sum_axis(-2, true)?.add(&eps_arr)?;
        cur = cur.div(&col_sum)?;
    }
    Ok(cur)
}

/// Under [`QmmDispatchMode::VerifyRowExact`] (`M in 2..=16`), evaluates FP32 `lhs @ rhs`
/// row-by-row so Apple M5 Max does not lower multi-row FP32 GEMM to TF32 (`language.py:926`).
fn matmul_f32_row_exact(lhs: &MlxArray, rhs: &MlxArray) -> Result<MlxArray, MlxError> {
    if current_qmm_dispatch_mode() == QmmDispatchMode::VerifyRowExact && lhs.ndim() == 3 {
        let m = lhs.dim(1);
        if (2..=16).contains(&m) {
            let mut rows = Vec::with_capacity(m as usize);
            for t in 0..m {
                rows.push(lhs.slice_axis(1, t, t + 1)?.matmul(rhs)?);
            }
            let refs: Vec<&MlxArray> = rows.iter().collect();
            return ops::concatenate(&refs, 1);
        }
    }
    lhs.matmul(rhs)
}

/// Computes single-pass mHC mixing weights `(pre, post, comb)` (`language.py:908-944`).
#[allow(clippy::too_many_arguments)]
pub fn hc_mixes_v41(
    h: &MlxArray,
    fn_weight: &MlxArray,
    scale: &MlxArray,
    base: &MlxArray,
    hc_mult: usize,
    norm_eps: f32,
    hc_eps: f32,
    hc_sinkhorn_iters: usize,
) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
    let shape = h.shape();
    let n = hc_mult as i32;
    let dim = *shape.last().unwrap();
    let mut flat_shape = shape[..shape.len() - 2].to_vec();
    flat_shape.push(n * dim);
    let flat = h.reshape(&flat_shape)?.astype(Dtype::Float32)?;
    let fn_t = fn_weight.astype(Dtype::Float32)?.transpose_axes(&[1, 0])?;
    let rms_inv = ops::mean_axis(&flat.mul(&flat)?, -1, true)?
        .add(&MlxArray::from_f32(norm_eps))?
        .rsqrt()?;
    let mixes = matmul_f32_row_exact(&flat, &fn_t)?.mul(&rms_inv)?;

    let scale_f32 = scale.astype(Dtype::Float32)?;
    let base_f32 = base.astype(Dtype::Float32)?;
    let s0 = scale_f32.slice_axis(0, 0, 1)?;
    let s1 = scale_f32.slice_axis(0, 1, 2)?;
    let s2 = scale_f32.slice_axis(0, 2, 3)?;

    let b_pre = base_f32.slice_axis(0, 0, n)?;
    let b_post = base_f32.slice_axis(0, n, 2 * n)?;
    let b_comb = base_f32.slice_axis(0, 2 * n, (2 + n) * n)?;

    let hc_eps_arr = MlxArray::from_f32(hc_eps);
    let pre = mixes
        .slice_axis(-1, 0, n)?
        .mul(&s0)?
        .add(&b_pre)?
        .sigmoid()?
        .add(&hc_eps_arr)?;

    let post = mixes
        .slice_axis(-1, n, 2 * n)?
        .mul(&s1)?
        .add(&b_post)?
        .sigmoid()?
        .mul(&MlxArray::from_f32(2.0))?;

    let mut comb_shape = shape[..shape.len() - 2].to_vec();
    comb_shape.push(n);
    comb_shape.push(n);
    let comb_logits = mixes
        .slice_axis(-1, 2 * n, (2 + n) * n)?
        .mul(&s2)?
        .add(&b_comb)?
        .reshape(&comb_shape)?;
    let comb_init = ops::softmax_axis(&comb_logits, -1, true)?.add(&hc_eps_arr)?;
    let comb = sinkhorn_knopp_mhc(&comb_init, hc_eps, hc_sinkhorn_iters)?;

    Ok((pre, post, comb))
}

/// Weighted contraction of `hc_mult` residual streams (`language.py:948-949`).
pub fn hc_pre_v41(h: &MlxArray, pre: &MlxArray) -> Result<MlxArray, MlxError> {
    let dt = h.dtype();
    let out = h
        .astype(Dtype::Float32)?
        .mul(&pre.astype(Dtype::Float32)?.expand_dims(-1)?)?
        .sum_axis(-2, false)?;
    if dt == Dtype::Float32 {
        Ok(out)
    } else {
        out.astype(dt)
    }
}

/// Single-pass mHC four-stream residual update (`language.py:970-974`).
pub fn hc_post_v41(
    x: &MlxArray,
    residual: &MlxArray,
    post: &MlxArray,
    comb: &MlxArray,
) -> Result<MlxArray, MlxError> {
    let dt = x.dtype();
    let x_f32 = x.astype(Dtype::Float32)?;
    let res_f32 = residual.astype(Dtype::Float32)?;
    let post_f32 = post.astype(Dtype::Float32)?;
    let comb_f32 = comb.astype(Dtype::Float32)?;
    let injected = post_f32.expand_dims(-1)?.mul(&x_f32.expand_dims(-2)?)?;
    // `einsum("bsij,bsid->bsjd", comb, residual)`
    let mixed = ops::einsum("bsij,bsid->bsjd", &[&comb_f32, &res_f32])?;
    let out = injected.add(&mixed)?;
    if dt == Dtype::Float32 {
        Ok(out)
    } else {
        out.astype(dt)
    }
}

/// DeepSeek-V4.1 clamped SwiGLU (`language.py:710-715`):
/// `silu(min(gate, limit)) * clip(up, -limit, limit)` in FP32 when `limit > 0`.
pub fn clamped_swiglu_v41(
    gate: &MlxArray,
    up: &MlxArray,
    swiglu_limit: f32,
) -> Result<MlxArray, MlxError> {
    let mut g = gate.astype(Dtype::Float32)?;
    let mut u = up.astype(Dtype::Float32)?;
    if swiglu_limit > 0.0 {
        let lim = MlxArray::from_f32(swiglu_limit);
        let neg_lim = MlxArray::from_f32(-swiglu_limit);
        g = ops::minimum(&g, &lim)?;
        u = ops::clip(&u, Some(&neg_lim), Some(&lim))?;
    }
    ops::silu(&g)?.mul(&u)
}

// ============================================================================
// 3. Independent Pure-Rust DeepSeek Engram (`engram.py` + `storage.py`)
//    Zero Python, bit-exact NumPy SeedSequence + PCG64 + tokenizers normalizer!
// ============================================================================

const SEEDSEQ_INIT_A: u32 = 0x43b0_d7e5;
const SEEDSEQ_MULT_A: u32 = 0x931e_8875;
const SEEDSEQ_INIT_B: u32 = 0x8b51_f9dd;
const SEEDSEQ_MULT_B: u32 = 0x58f3_8ded;
const SEEDSEQ_MIX_MULT_L: u32 = 0xca01_f9dd;
const SEEDSEQ_MIX_MULT_R: u32 = 0x4973_f715;
const SEEDSEQ_XSHIFT: u32 = 16;
const PCG64_DEFAULT_MULTIPLIER: u128 =
    (2549297995355413924u128 << 64) | 4865540595714422341u128;

/// 100% pure-Rust, bit-exact implementation of NumPy's `np.random.default_rng(seed)`
/// (`SeedSequence(seed)` -> `PCG64` -> Lemire `Generator.integers(0, bound, dtype=np.int64)`).
#[derive(Debug, Clone)]
pub struct NumpyPcg64 {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
}

impl NumpyPcg64 {
    fn seed_sequence_u64x4(seed: u64) -> [u64; 4] {
        // Exact NumPy `_int_to_uint32_array(seed)` (0 -> [0], else little-endian u32 words).
        let mut words: Vec<u32> = Vec::with_capacity(2);
        if seed == 0 {
            words.push(0);
        } else {
            let mut v = seed;
            while v > 0 {
                words.push((v & 0xFFFF_FFFF) as u32);
                v >>= 32;
            }
        }

        let hashmix = |mut value: u32, hash_const: &mut u32| -> u32 {
            value ^= *hash_const;
            *hash_const = hash_const.wrapping_mul(SEEDSEQ_MULT_A);
            value = value.wrapping_mul(*hash_const);
            value ^ (value >> SEEDSEQ_XSHIFT)
        };
        let mix = |x: u32, y: u32| -> u32 {
            let result = SEEDSEQ_MIX_MULT_L
                .wrapping_mul(x)
                .wrapping_sub(SEEDSEQ_MIX_MULT_R.wrapping_mul(y));
            result ^ (result >> SEEDSEQ_XSHIFT)
        };

        let mut pool = [0u32; 4];
        let mut hash_const = SEEDSEQ_INIT_A;
        for (i, slot) in pool.iter_mut().enumerate() {
            let val = words.get(i).copied().unwrap_or(0);
            *slot = hashmix(val, &mut hash_const);
        }
        for i_src in 0..4 {
            for i_dst in 0..4 {
                if i_src != i_dst {
                    let h = hashmix(pool[i_src], &mut hash_const);
                    pool[i_dst] = mix(pool[i_dst], h);
                }
            }
        }
        for &w in words.iter().skip(4) {
            for slot in &mut pool {
                let h = hashmix(w, &mut hash_const);
                *slot = mix(*slot, h);
            }
        }

        // `SeedSequence.generate_state(8, dtype=np.uint32)` viewed little-endian as `[u64; 4]`.
        let mut gen_const = SEEDSEQ_INIT_B;
        let mut u32s = [0u32; 8];
        for (i, out) in u32s.iter_mut().enumerate() {
            let mut dv = pool[i % 4] ^ gen_const;
            gen_const = gen_const.wrapping_mul(SEEDSEQ_MULT_B);
            dv = dv.wrapping_mul(gen_const);
            dv ^= dv >> SEEDSEQ_XSHIFT;
            *out = dv;
        }
        [
            (u32s[0] as u64) | ((u32s[1] as u64) << 32),
            (u32s[2] as u64) | ((u32s[3] as u64) << 32),
            (u32s[4] as u64) | ((u32s[5] as u64) << 32),
            (u32s[6] as u64) | ((u32s[7] as u64) << 32),
        ]
    }

    /// Initializes `PCG64` from an integer `seed`, matching `np.random.default_rng(seed)` bit-for-bit.
    pub fn new(seed: u64) -> Self {
        let s = Self::seed_sequence_u64x4(seed);
        let initstate = ((s[0] as u128) << 64) | (s[1] as u128);
        let initseq = ((s[2] as u128) << 64) | (s[3] as u128);
        let mut rng = Self {
            state: 0,
            inc: (initseq << 1) | 1,
            has_uint32: false,
            uinteger: 0,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    #[inline]
    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(PCG64_DEFAULT_MULTIPLIER)
            .wrapping_add(self.inc);
    }

    /// Exact `pcg64_next64` (`pcg_setseq_128_xsl_rr_64_random_r`).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let x = ((self.state >> 64) as u64) ^ (self.state as u64);
        let rot = (self.state >> 122) as u32;
        x.rotate_right(rot)
    }

    /// Exact `pcg64_next32` with high-32-bit buffering (used by NumPy's `random_bounded_uint64`
    /// when `bound <= 2^32`).
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        (next & 0xFFFF_FFFF) as u32
    }

    /// Exact `np.random.default_rng(seed).integers(0, bound, dtype=np.int64)` using NumPy's
    /// dual-width Lemire rejection sampler.
    pub fn integers_i64_exclusive(&mut self, bound: u64) -> i64 {
        if bound <= 1 {
            return 0;
        }
        let rng = bound - 1;
        if rng <= u32::MAX as u64 {
            if bound == (1u64 << 32) {
                return self.next_u32() as i64;
            }
            let mut m = (self.next_u32() as u64) * bound;
            let mut lo = m & 0xFFFF_FFFF;
            if lo < bound {
                let t = ((1u64 << 32) - bound) % bound;
                while lo < t {
                    m = (self.next_u32() as u64) * bound;
                    lo = m & 0xFFFF_FFFF;
                }
            }
            (m >> 32) as i64
        } else {
            let mut m = (self.next_u64() as u128) * (bound as u128);
            let mut lo = m as u64;
            if lo < bound {
                let t = bound.wrapping_neg() % bound;
                while lo < t {
                    m = (self.next_u64() as u128) * (bound as u128);
                    lo = m as u64;
                }
            }
            (m >> 64) as i64
        }
    }
}

fn deepseek_engram_normalizer() -> Result<&'static Sequence, CoreError> {
    static NORM: OnceLock<Result<Sequence, String>> = OnceLock::new();
    let res = NORM.get_or_init(|| {
        let sentinel = "\u{e000}";
        let seq = Sequence::new(vec![
            NormalizerWrapper::NFKC(NFKC),
            NormalizerWrapper::NFD(NFD),
            NormalizerWrapper::StripAccents(StripAccents),
            NormalizerWrapper::Lowercase(Lowercase),
            NormalizerWrapper::Replace(
                Replace::new(ReplacePattern::Regex(r"[ \t\r\n]+".to_string()), " ")
                    .map_err(|e| e.to_string())?,
            ),
            NormalizerWrapper::Replace(
                Replace::new(ReplacePattern::Regex(r"^ $".to_string()), sentinel)
                    .map_err(|e| e.to_string())?,
            ),
            NormalizerWrapper::StripNormalizer(Strip::new(true, true)),
            NormalizerWrapper::Replace(
                Replace::new(ReplacePattern::String(sentinel.to_string()), " ")
                    .map_err(|e| e.to_string())?,
            ),
        ]);
        Ok(seq)
    });
    res.as_ref()
        .map_err(|e| CoreError::Other(format!("failed to build Engram normalizer: {e}")))
}

/// Normalizes a single decoded token piece according to `engram.py:26-52`:
/// `NFKC + NFD + StripAccents + Lowercase + [ \t\r\n]+ -> " " + ^ $ -> \u{e000} + Strip + \u{e000} -> " "`.
pub fn normalize_deepseek_engram_token(
    decoded_text: &str,
    raw_token: &str,
) -> Result<String, CoreError> {
    if decoded_text.contains('\u{FFFD}') {
        return Ok(raw_token.to_string());
    }
    let norm = deepseek_engram_normalizer()?;
    let mut ns = NormalizedString::from(decoded_text);
    norm.normalize(&mut ns)
        .map_err(|e| CoreError::Other(format!("Engram normalizer error: {e}")))?;
    let out = ns.get();
    if out.is_empty() {
        Ok(decoded_text.to_string())
    } else {
        Ok(out.to_string())
    }
}

/// Builds the compressed Engram token lookup map `(lookup, compressed_vocab_size)` from
/// `(decoded_text, raw_token)` pairs (`engram.py:15-59`).
pub fn build_deepseek_compressed_token_map_from_pieces(
    pieces: &[(String, String)],
) -> Result<(Vec<i64>, usize), CoreError> {
    let mut key_to_new: HashMap<String, i64> = HashMap::with_capacity(pieces.len());
    let mut lookup = Vec::with_capacity(pieces.len());
    for (decoded, raw_tok) in pieces {
        let key = normalize_deepseek_engram_token(decoded, raw_tok)?;
        let next_id = key_to_new.len() as i64;
        let id = *key_to_new.entry(key).or_insert(next_id);
        lookup.push(id);
    }
    Ok((lookup, key_to_new.len()))
}

/// Builds the compressed Engram token lookup map directly from a loaded [`Qwen4Tokenizer`]
/// (`engram.py:15-59`).
pub fn build_deepseek_compressed_token_map(
    tokenizer: &Qwen4Tokenizer,
) -> Result<(Vec<i64>, usize), CoreError> {
    let vocab_size = tokenizer.vocab_size();
    let mut key_to_new: HashMap<String, i64> = HashMap::with_capacity(vocab_size);
    let mut lookup = Vec::with_capacity(vocab_size);
    for token_id in 0..vocab_size as u32 {
        let decoded = tokenizer.decode_ids(&[token_id]).unwrap_or_default();
        let raw_tok = tokenizer
            .id_to_token(token_id)
            .unwrap_or_else(|| format!("<tok_{token_id}>"));
        let key = normalize_deepseek_engram_token(&decoded, &raw_tok)?;
        let next_id = key_to_new.len() as i64;
        let id = *key_to_new.entry(key).or_insert(next_id);
        lookup.push(id);
    }
    Ok((lookup, key_to_new.len()))
}

fn is_prime_i64(n: i64) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 {
        return true;
    }
    if n % 2 == 0 {
        return false;
    }
    let limit = (n as f64).sqrt() as i64;
    let mut d = 3i64;
    while d <= limit {
        if n % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

/// Pure-Rust `NgramHash` (`3rd/omlx/omlx/patches/deepseek_v41/engram.py:66-135`).
///
/// Uses NumPy-exact `PCG64(10007 * layer_id)` odd multipliers, a globally unique prime table
/// across all `(engram_layer_id, ngram, head)`, Rolling XOR, and image-boundary lookback reset.
#[derive(Debug, Clone)]
pub struct DeepSeekEngramHasher {
    pub token_map: Vec<i64>,
    pub compressed_vocab_size: usize,
    pub pad_id: i64,
    pub max_ngram_size: usize,
    pub n_heads: usize,
    pub engram_layer_ids: Vec<usize>,
    /// `[num_engram_layers][max_ngram_size - 1][n_heads]`
    pub primes: Vec<Vec<Vec<i64>>>,
    /// `[num_engram_layers][max_ngram_size]`
    pub multipliers: Vec<Vec<i64>>,
    /// `[num_engram_layers][(max_ngram_size - 1) * n_heads]`
    pub offsets: Vec<Vec<i64>>,
}

/// Output of [`DeepSeekEngramHasher::hash_sequence`]:
/// `(per_step_per_layer_head_row_ids, next_history)`.
pub type EngramHashSequenceOutput = (Vec<Vec<Vec<i64>>>, Vec<i64>);

impl DeepSeekEngramHasher {
    pub fn new(config: &DeepSeekV41Config, token_map: Vec<i64>) -> Result<Self, MlxError> {
        if token_map.is_empty() {
            return Err(MlxError::InvalidArg("Engram token_map cannot be empty".into()));
        }
        let max_cid = *token_map.iter().max().unwrap_or(&-1);
        let vocab = (max_cid + 1) as usize;
        if config.engram_compressed_vocab_size > 0 && vocab != config.engram_compressed_vocab_size {
            return Err(MlxError::InvalidArg(format!(
                "Engram compressed vocabulary mismatch: got {vocab}, expected {}",
                config.engram_compressed_vocab_size
            )));
        }
        if config.engram_pad_id >= token_map.len() {
            return Err(MlxError::InvalidArg(format!(
                "engram_pad_id {} out of range for token_map len {}",
                config.engram_pad_id,
                token_map.len()
            )));
        }
        let pad_id = token_map[config.engram_pad_id];
        let depth = config.engram_max_ngram_size.saturating_sub(1);

        let mut primes = Vec::with_capacity(config.engram_layer_ids.len());
        let mut multipliers = Vec::with_capacity(config.engram_layer_ids.len());
        let mut offsets = Vec::with_capacity(config.engram_layer_ids.len());
        let mut seen: HashSet<i64> = HashSet::new();

        for (layer_idx, &layer_id) in config.engram_layer_ids.iter().enumerate() {
            let mut groups = Vec::with_capacity(depth);
            let mut flat = Vec::with_capacity(depth * config.engram_n_heads);
            for _ in 0..depth {
                let mut current = (config.engram_vocab_size as i64) - 1;
                let mut group = Vec::with_capacity(config.engram_n_heads);
                for _ in 0..config.engram_n_heads {
                    current += 1;
                    while !is_prime_i64(current) || seen.contains(&current) {
                        current += 1;
                    }
                    seen.insert(current);
                    group.push(current);
                    flat.push(current);
                }
                groups.push(group);
            }
            let total_rows: i64 = flat.iter().sum();
            if let Some(&expected_rows) = config.engram_num_embeddings.get(layer_idx)
                && total_rows as usize != expected_rows
            {
                return Err(MlxError::InvalidArg(format!(
                    "Engram table rows mismatch at layer {layer_id}: primes sum={total_rows}, config={expected_rows}"
                )));
            }
            let mut layer_offsets = Vec::with_capacity(flat.len());
            let mut acc = 0i64;
            for &p in &flat {
                layer_offsets.push(acc);
                acc += p;
            }
            offsets.push(layer_offsets);
            primes.push(groups);

            // Exact `np.random.default_rng(10007 * layer_id)` odd multipliers (`engram.py:93-98`).
            let seed = 10007u64.wrapping_mul(layer_id as u64);
            let mut rng = NumpyPcg64::new(seed);
            let bound = ((i64::MAX / (vocab.max(1) as i64)) / 2).max(1) as u64;
            let mut layer_mults = Vec::with_capacity(config.engram_max_ngram_size);
            for _ in 0..config.engram_max_ngram_size {
                let v = rng.integers_i64_exclusive(bound);
                layer_mults.push(v * 2 + 1);
            }
            multipliers.push(layer_mults);
        }

        Ok(Self {
            token_map,
            compressed_vocab_size: vocab,
            pad_id,
            max_ngram_size: config.engram_max_ngram_size,
            n_heads: config.engram_n_heads,
            engram_layer_ids: config.engram_layer_ids.clone(),
            primes,
            multipliers,
            offsets,
        })
    }

    pub fn depth(&self) -> usize {
        self.max_ngram_size.saturating_sub(1)
    }

    pub fn total_heads(&self) -> usize {
        self.depth() * self.n_heads
    }

    /// Computes exact per-layer Engram row IDs for one sequence (`[L][num_layers][total_heads]`)
    /// and returns `(hashes, next_history)` (`next_history` has length `max_ngram_size - 1`).
    pub fn hash_sequence(
        &self,
        ids: &[u32],
        history: Option<&[i64]>,
        image_mask: Option<&[bool]>,
    ) -> Result<EngramHashSequenceOutput, MlxError> {
        let seq_len = ids.len();
        let depth = self.depth();
        let num_layers = self.engram_layer_ids.len();
        let total_heads = self.total_heads();

        if let Some(mask) = image_mask
            && mask.len() != seq_len
        {
            return Err(MlxError::ShapeMismatch(format!(
                "Engram image_mask len {} != ids len {seq_len}",
                mask.len()
            )));
        }

        let mut joined = Vec::with_capacity(depth + seq_len);
        if let Some(hist) = history {
            if hist.len() != depth {
                return Err(MlxError::ShapeMismatch(format!(
                    "Engram history len {} != depth {depth}",
                    hist.len()
                )));
            }
            joined.extend_from_slice(hist);
        } else {
            joined.resize(depth, -1i64);
        }

        for (t, &tok_id) in ids.iter().enumerate() {
            let idx = tok_id as usize;
            if idx >= self.token_map.len() {
                return Err(MlxError::InvalidArg(format!(
                    "Token id {tok_id} outside Engram tokenizer vocabulary ({})",
                    self.token_map.len()
                )));
            }
            let is_img = image_mask.is_some_and(|m| m[t]);
            joined.push(if is_img { -1 } else { self.token_map[idx] });
        }

        let next_history = if depth == 0 {
            Vec::new()
        } else {
            joined[joined.len() - depth..].to_vec()
        };

        let mut out = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let pos = t + depth;
            let mut blocked = false;
            let mut lookback = Vec::with_capacity(depth + 1);
            for shift in 0..=depth {
                let src = joined[pos - shift];
                if src == -1 {
                    blocked = true;
                }
                lookback.push(if blocked { self.pad_id } else { src });
            }

            let mut per_layer = Vec::with_capacity(num_layers);
            for l in 0..num_layers {
                let mults = &self.multipliers[l];
                let mut rolling = lookback[0].wrapping_mul(mults[0]);
                let mut row_ids = Vec::with_capacity(total_heads);
                let mut head_offset_idx = 0usize;
                for shift in 1..=depth {
                    let prod = lookback[shift].wrapping_mul(mults[shift]);
                    rolling ^= prod;
                    for &prime in &self.primes[l][shift - 1] {
                        let bucket = rolling.rem_euclid(prime);
                        row_ids.push(bucket + self.offsets[l][head_offset_idx]);
                        head_offset_idx += 1;
                    }
                }
                per_layer.push(row_ids);
            }
            out.push(per_layer);
        }

        Ok((out, next_history))
    }
}

/// Coalesced `pread` SSD-backed Engram embedding table strictly capped at `237 MiB`
/// (`DEEPSEEK_ENGRAM_SSD_CACHE_MAX_BYTES`), reusing the zero-fault byte-stream strategy.
struct SsdEngramShardMeta {
    file: File,
    file_len: usize,
    dtype: Dtype,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    byte_start: usize,
}

impl SsdEngramShardMeta {
    fn open(path: &Path, key: &str) -> Result<Self, MlxError> {
        let file = File::open(path)?;
        // SAFETY: Immutable read-only safetensors header read.
        let mmap = unsafe { Mmap::map(&file)? };
        let file_len = mmap.len();
        let (header_len, meta) = SafeTensors::read_metadata(&mmap).map_err(|e| {
            MlxError::Safetensors(format!("failed to read Engram shard {}: {e}", path.display()))
        })?;
        let data_base = 8 + header_len;
        let tensors = meta.tensors();
        let info = tensors.get(key).ok_or_else(|| {
            MlxError::Safetensors(format!("Engram tensor {key} missing in {}", path.display()))
        })?;
        if info.shape.len() != 2 {
            return Err(MlxError::ShapeMismatch(format!(
                "Engram tensor {key} expected rank 2, got {:?}",
                info.shape
            )));
        }
        let dtype = Dtype::from_safetensors(info.dtype)?;
        let rows = info.shape[0];
        let cols = info.shape[1];
        let row_bytes = cols * dtype.item_size();
        Ok(Self {
            file,
            file_len,
            dtype,
            rows,
            cols,
            row_bytes,
            byte_start: data_base + info.data_offsets.0,
        })
    }

    fn read_exact_at(&self, offset: usize, dst: &mut [u8]) -> Result<(), MlxError> {
        if offset + dst.len() > self.file_len {
            return Err(MlxError::InvalidArg(format!(
                "SSD Engram read [{offset}..{}) exceeds file len {}",
                offset + dst.len(),
                self.file_len
            )));
        }
        #[cfg(unix)]
        {
            self.file.read_exact_at(dst, offset as u64)?;
            Ok(())
        }
        #[cfg(not(unix))]
        {
            Err(MlxError::InvalidArg("pread unsupported on non-unix".into()))
        }
    }

    fn pread_rows(&self, row_ids: &[usize]) -> Result<Vec<u8>, MlxError> {
        let mut reqs: Vec<(usize, usize)> = Vec::with_capacity(row_ids.len());
        for (slot, &r) in row_ids.iter().enumerate() {
            if r >= self.rows {
                return Err(MlxError::InvalidArg(format!(
                    "SSD Engram row {r} out of bounds ({})",
                    self.rows
                )));
            }
            reqs.push((self.byte_start + r * self.row_bytes, slot));
        }
        reqs.sort_unstable_by_key(|&(off, _)| off);
        let mut dst = vec![0u8; row_ids.len() * self.row_bytes];
        let mut scratch = Vec::new();
        let mut i = 0usize;
        while i < reqs.len() {
            let run_start = reqs[i].0;
            let mut run_end = run_start + self.row_bytes;
            let mut j = i + 1;
            while j < reqs.len() {
                let next_off = reqs[j].0;
                let next_end = next_off + self.row_bytes;
                let gap = next_off.saturating_sub(run_end);
                let span = next_end.saturating_sub(run_start);
                if gap <= ENGRAM_PREAD_MAX_GAP && span <= ENGRAM_PREAD_MAX_SPAN {
                    run_end = run_end.max(next_end);
                    j += 1;
                } else {
                    break;
                }
            }
            if j == i + 1 {
                let dst_off = reqs[i].1 * self.row_bytes;
                self.read_exact_at(run_start, &mut dst[dst_off..dst_off + self.row_bytes])?;
            } else {
                let span = run_end - run_start;
                scratch.resize(span, 0);
                self.read_exact_at(run_start, &mut scratch)?;
                for &(off, slot) in &reqs[i..j] {
                    let rel = off - run_start;
                    let dst_off = slot * self.row_bytes;
                    dst[dst_off..dst_off + self.row_bytes]
                        .copy_from_slice(&scratch[rel..rel + self.row_bytes]);
                }
            }
            i = j;
        }
        Ok(dst)
    }
}

struct SsdEngramQuantMeta {
    scales: SsdEngramShardMeta,
    biases: Option<SsdEngramShardMeta>,
    global_scale: Option<MlxArray>,
    bits: i32,
    group_size: i32,
    mode: QuantMode,
}

/// Bounded `<= 237 MiB` SSD-streaming Engram embedding table (`engram.embed`).
pub struct DeepSeekSsdEngramTable {
    weight: SsdEngramShardMeta,
    quant: Option<SsdEngramQuantMeta>,
    head_dim: usize,
    row_entry_bytes: usize,
    cache_cap_bytes: usize,
    cache: Mutex<LruCache<usize, Vec<u8>>>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl std::fmt::Debug for DeepSeekSsdEngramTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeepSeekSsdEngramTable")
            .field("rows", &self.weight.rows)
            .field("head_dim", &self.head_dim)
            .field("cache_cap_bytes", &self.cache_cap_bytes)
            .finish()
    }
}

impl DeepSeekSsdEngramTable {
    pub fn open_dense(
        shard_path: &Path,
        weight_key: &str,
        head_dim: usize,
        cache_cap_bytes: usize,
    ) -> Result<Self, MlxError> {
        let cap = cache_cap_bytes.clamp(4096, DEEPSEEK_ENGRAM_SSD_CACHE_MAX_BYTES);
        let weight = SsdEngramShardMeta::open(shard_path, weight_key)?;
        let row_entry_bytes = weight.row_bytes.max(1);
        let max_entries = (cap / row_entry_bytes).max(1);
        Ok(Self {
            weight,
            quant: None,
            head_dim,
            row_entry_bytes,
            cache_cap_bytes: cap,
            cache: Mutex::new(LruCache::new(NonZeroUsize::new(max_entries).unwrap())),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_quantized(
        weight_path: &Path,
        weight_key: &str,
        scales_path: &Path,
        scales_key: &str,
        biases: Option<(&Path, &str)>,
        bits: i32,
        group_size: i32,
        mode: QuantMode,
        head_dim: usize,
        cache_cap_bytes: usize,
    ) -> Result<Self, MlxError> {
        Self::open_quantized_with_global_scale(
            weight_path,
            weight_key,
            scales_path,
            scales_key,
            biases,
            None,
            bits,
            group_size,
            mode,
            head_dim,
            cache_cap_bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_quantized_with_global_scale(
        weight_path: &Path,
        weight_key: &str,
        scales_path: &Path,
        scales_key: &str,
        biases: Option<(&Path, &str)>,
        global_scale: Option<MlxArray>,
        bits: i32,
        group_size: i32,
        mode: QuantMode,
        head_dim: usize,
        cache_cap_bytes: usize,
    ) -> Result<Self, MlxError> {
        let cap = cache_cap_bytes.clamp(4096, DEEPSEEK_ENGRAM_SSD_CACHE_MAX_BYTES);
        let weight = SsdEngramShardMeta::open(weight_path, weight_key)?;
        let scales = SsdEngramShardMeta::open(scales_path, scales_key)?;
        let biases_meta = match biases {
            Some((bp, bk)) => Some(SsdEngramShardMeta::open(bp, bk)?),
            None => None,
        };
        let gs = if mode == QuantMode::Nvfp4 {
            global_scale
        } else {
            None
        };
        let row_entry_bytes = (weight.row_bytes
            + scales.row_bytes
            + biases_meta.as_ref().map_or(0, |b| b.row_bytes))
        .max(1);
        let max_entries = (cap / row_entry_bytes).max(1);
        Ok(Self {
            weight,
            quant: Some(SsdEngramQuantMeta {
                scales,
                biases: biases_meta,
                global_scale: gs,
                bits,
                group_size,
                mode,
            }),
            head_dim,
            row_entry_bytes,
            cache_cap_bytes: cap,
            cache: Mutex::new(LruCache::new(NonZeroUsize::new(max_entries).unwrap())),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    pub fn cache_cap_bytes(&self) -> usize {
        self.cache_cap_bytes
    }

    pub fn cached_bytes(&self) -> usize {
        self.cache.lock().len() * self.row_entry_bytes
    }

    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    /// Gathers deduplicated rows from the bounded LRU / SSD `pread` stream and returns
    /// `[seq_len, total_heads * head_dim]` in BF16 (or weight float dtype).
    pub fn gather_rows(&self, ids: &[i64], seq_len: usize, total_heads: usize) -> Result<MlxArray, MlxError> {
        let mut unique_rows: Vec<usize> = Vec::with_capacity(ids.len());
        let mut row_to_pos: HashMap<usize, i32> = HashMap::with_capacity(ids.len());
        let mut inverse: Vec<i32> = Vec::with_capacity(ids.len());
        for &id in ids {
            if id < 0 || (id as usize) >= self.weight.rows {
                return Err(MlxError::InvalidArg(format!(
                    "SSD Engram row id {id} out of range ({})",
                    self.weight.rows
                )));
            }
            let r = id as usize;
            let idx = *row_to_pos.entry(r).or_insert_with(|| {
                let p = unique_rows.len() as i32;
                unique_rows.push(r);
                p
            });
            inverse.push(idx);
        }

        let u_cnt = unique_rows.len();
        let mut missing_positions = Vec::new();
        let mut missing_rows = Vec::new();
        let mut entries: Vec<Option<Vec<u8>>> = vec![None; u_cnt];
        {
            let mut lru = self.cache.lock();
            for (pos, &r) in unique_rows.iter().enumerate() {
                if let Some(bytes) = lru.get(&r) {
                    entries[pos] = Some(bytes.clone());
                    self.hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    missing_positions.push(pos);
                    missing_rows.push(r);
                    self.misses.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        if !missing_rows.is_empty() {
            let w_raw = self.weight.pread_rows(&missing_rows)?;
            let s_raw = match &self.quant {
                Some(q) => Some(q.scales.pread_rows(&missing_rows)?),
                None => None,
            };
            let b_raw = match &self.quant {
                Some(q) => match &q.biases {
                    Some(bm) => Some(bm.pread_rows(&missing_rows)?),
                    None => None,
                },
                None => None,
            };
            let mut lru = self.cache.lock();
            for (k, (&pos, &r)) in missing_positions.iter().zip(missing_rows.iter()).enumerate() {
                let mut packed = Vec::with_capacity(self.row_entry_bytes);
                let w_slice = &w_raw[k * self.weight.row_bytes..(k + 1) * self.weight.row_bytes];
                packed.extend_from_slice(w_slice);
                if let (Some(q), Some(sr)) = (&self.quant, &s_raw) {
                    packed.extend_from_slice(&sr[k * q.scales.row_bytes..(k + 1) * q.scales.row_bytes]);
                    if let (Some(bm), Some(br)) = (&q.biases, &b_raw) {
                        packed.extend_from_slice(&br[k * bm.row_bytes..(k + 1) * bm.row_bytes]);
                    }
                }
                lru.put(r, packed.clone());
                entries[pos] = Some(packed);
            }
        }

        let w_rb = self.weight.row_bytes;
        let mut w_buf = Vec::with_capacity(u_cnt * w_rb);
        let mut s_buf = Vec::new();
        let mut b_buf = Vec::new();
        if let Some(q) = &self.quant {
            s_buf.reserve(u_cnt * q.scales.row_bytes);
            if let Some(bm) = &q.biases {
                b_buf.reserve(u_cnt * bm.row_bytes);
            }
        }
        for ent in entries {
            let bytes = ent.unwrap();
            w_buf.extend_from_slice(&bytes[..w_rb]);
            if let Some(q) = &self.quant {
                let s_end = w_rb + q.scales.row_bytes;
                s_buf.extend_from_slice(&bytes[w_rb..s_end]);
                if let Some(bm) = &q.biases {
                    b_buf.extend_from_slice(&bytes[s_end..s_end + bm.row_bytes]);
                }
            }
        }

        let unique_emb = if let Some(q) = &self.quant {
            let w_arr = MlxArray::from_raw_bytes(
                &w_buf,
                &[u_cnt as i32, self.weight.cols as i32],
                self.weight.dtype,
            )?;
            let s_arr = MlxArray::from_raw_bytes(
                &s_buf,
                &[u_cnt as i32, q.scales.cols as i32],
                q.scales.dtype,
            )?;
            let b_arr = match &q.biases {
                Some(bm) => Some(MlxArray::from_raw_bytes(
                    &b_buf,
                    &[u_cnt as i32, bm.cols as i32],
                    bm.dtype,
                )?),
                None => None,
            };
            let gs = if q.mode == QuantMode::Nvfp4 {
                q.global_scale.as_ref()
            } else {
                None
            };
            ops::dequantize_with_global_scale(
                &w_arr,
                &s_arr,
                b_arr.as_ref(),
                Some(q.group_size),
                Some(q.bits),
                q.mode.as_str(),
                gs,
                Some(Dtype::BFloat16),
            )?
        } else {
            MlxArray::from_raw_bytes(
                &w_buf,
                &[u_cnt as i32, self.weight.cols as i32],
                self.weight.dtype,
            )?
        };

        let inv_arr = MlxArray::from_slice_i32(&inverse, &[inverse.len() as i32])?;
        let gathered = ops::take_axis(&unique_emb, &inv_arr, 0)?;
        gathered.reshape(&[1, seq_len as i32, (total_heads * self.head_dim) as i32])
    }
}

/// Dual-mode DeepSeek Engram embedding table (In-RAM or bounded `<= 237 MiB` SSD streaming).
#[derive(Debug)]
pub enum DeepSeekEngramTable {
    InRam {
        embed: MaybeQuantizedEmbedding,
        head_dim: usize,
    },
    SsdStreaming(DeepSeekSsdEngramTable),
}

impl DeepSeekEngramTable {
    pub fn gather_rows(
        &self,
        ids: &[i64],
        seq_len: usize,
        total_heads: usize,
    ) -> Result<MlxArray, MlxError> {
        match self {
            Self::InRam { embed, head_dim } => {
                // Deduplicate lookup rows to avoid redundant gathers (`engram.py:170`).
                let mut unique_ids: Vec<i32> = Vec::with_capacity(ids.len());
                let mut map: HashMap<i64, i32> = HashMap::with_capacity(ids.len());
                let mut inverse: Vec<i32> = Vec::with_capacity(ids.len());
                for &id in ids {
                    let pos = *map.entry(id).or_insert_with(|| {
                        let p = unique_ids.len() as i32;
                        unique_ids.push(id as i32);
                        p
                    });
                    inverse.push(pos);
                }
                let u_arr = MlxArray::from_slice_i32(&unique_ids, &[unique_ids.len() as i32])?;
                let u_emb = match embed {
                    MaybeQuantizedEmbedding::Quantized(qe) => {
                        let w_sel = ops::take_axis(&qe.weight, &u_arr, 0)?;
                        let s_sel = ops::take_axis(&qe.scales, &u_arr, 0)?;
                        let b_sel = match &qe.biases {
                            Some(b) => Some(ops::take_axis(b, &u_arr, 0)?),
                            None => None,
                        };
                        let gs = if qe.mode == QuantMode::Nvfp4 {
                            qe.global_scale.as_ref()
                        } else {
                            None
                        };
                        ops::dequantize_with_global_scale(
                            &w_sel,
                            &s_sel,
                            b_sel.as_ref(),
                            Some(qe.group_size),
                            Some(qe.bits),
                            qe.mode.as_str(),
                            gs,
                            Some(Dtype::BFloat16),
                        )?
                    }
                    _ => embed.forward(&u_arr)?,
                };
                let inv_arr = MlxArray::from_slice_i32(&inverse, &[inverse.len() as i32])?;
                let gathered = ops::take_axis(&u_emb, &inv_arr, 0)?;
                gathered.reshape(&[1, seq_len as i32, (total_heads * *head_dim) as i32])
            }
            Self::SsdStreaming(ssd) => ssd.gather_rows(ids, seq_len, total_heads),
        }
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Self::InRam { embed, .. } = self {
            embed.collect_eval_arrays(out);
        }
    }

    pub fn ssd_stats(&self) -> Option<(u64, u64, usize)> {
        match self {
            Self::InRam { .. } => None,
            Self::SsdStreaming(ssd) => Some((ssd.hits(), ssd.misses(), ssd.cached_bytes())),
        }
    }
}

/// DeepSeek-V4.1 per-layer Engram residual injection module (`engram.py:150-205`).
#[derive(Debug)]
pub struct DeepSeekEngramLayer {
    pub table: DeepSeekEngramTable,
    pub wkv: MaybeQuantizedLinear,
    pub q_weight: MlxArray, // [hc_mult, dim]
    pub k_weight: MlxArray, // [hc_mult, dim]
    pub hc_mult: usize,
    pub dim: usize,
    pub norm_eps: f32,
}

impl DeepSeekEngramLayer {
    pub fn forward(
        &self,
        h: &MlxArray,
        layer_ids: &[Vec<i64>],
        image_mask: Option<&[bool]>,
    ) -> Result<MlxArray, MlxError> {
        let seq_len = layer_ids.len();
        let total_heads = layer_ids.first().map_or(0, Vec::len);
        let mut flat_ids = Vec::with_capacity(seq_len * total_heads);
        for step in layer_ids {
            flat_ids.extend_from_slice(step);
        }
        let rows = self.table.gather_rows(&flat_ids, seq_len, total_heads)?;
        let kv = linear_forward_v41(&self.wkv, &rows)?;
        let key_width = (self.dim * self.hc_mult) as i32;
        let total_width = (self.dim * (self.hc_mult + 1)) as i32;
        let key = kv
            .slice_axis(-1, 0, key_width)?
            .astype(Dtype::Float32)?
            .reshape(&[1, seq_len as i32, self.hc_mult as i32, self.dim as i32])?;
        let value = kv
            .slice_axis(-1, key_width, total_width)?
            .astype(Dtype::Float32)?; // [1, L, dim]

        let x = h.astype(Dtype::Float32)?;
        let eps = MlxArray::from_f32(self.norm_eps);
        let inv_x = ops::mean_axis(&x.mul(&x)?, -1, false)?.add(&eps)?.rsqrt()?;
        let inv_k = ops::mean_axis(&key.mul(&key)?, -1, false)?
            .add(&eps)?
            .rsqrt()?;
        let inv = inv_x.mul(&inv_k)?;

        let weight = self
            .q_weight
            .astype(Dtype::Float32)?
            .mul(&self.k_weight.astype(Dtype::Float32)?)?;
        let dot = x
            .mul(&weight)?
            .mul(&key)?
            .sum_axis(-1, false)?
            .mul(&inv)?
            .mul(&MlxArray::from_f32((self.dim as f32).powf(-0.5)))?;

        // Signed-sqrt sigmoid gate; `copysign(+sqrt(1e-6), 0.0) = +0.001` (`engram.py:198-200`).
        let abs_dot = ops::maximum(&dot.abs()?, &MlxArray::from_f32(1e-6))?;
        let signed_sqrt = ops::sign(&dot)?.mul(&abs_dot.sqrt()?)?;
        let mut gate = signed_sqrt.sigmoid()?;
        let zero = MlxArray::from_f32(0.0);
        let is_zero = ops::equal(&dot, &zero)?;
        let zero_gate = MlxArray::from_f32(1.0f32 / (1.0f32 + (-0.001f32).exp()));
        gate = ops::where_cond(&is_zero, &zero_gate, &gate)?;

        if let Some(mask) = image_mask {
            let mask_bools: Vec<bool> = mask.to_vec();
            let m_arr = MlxArray::from_slice_bool(&mask_bools, &[1, seq_len as i32, 1])?;
            gate = ops::where_cond(&m_arr, &zero, &gate)?;
        }

        let injected = gate.expand_dims(-1)?.mul(&value.expand_dims(-2)?)?;
        let out = x.add(&injected)?;
        if h.dtype() == Dtype::Float32 {
            Ok(out)
        } else {
            out.astype(h.dtype())
        }
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.table.collect_eval_arrays(out);
        self.wkv.collect_eval_arrays(out);
        out.push(&self.q_weight);
        out.push(&self.k_weight);
    }
}

// ============================================================================
// 4. MoE: `sqrtsoftplus` Gate + `swiglu_limit` + `TrellisExperts` / `SwitchLinear`
// ============================================================================

/// DeepSeek-V4.1 MoE router supporting `sqrtsoftplus` (`sqrt(logaddexp(raw, 0))`),
/// `sigmoid`, and `softmax`, with optional VL `bias_vl` and strictly unbiased top-k weights
/// (`language.py:720-749`).
#[derive(Debug, Clone)]
pub struct DeepSeekV41Gate {
    pub weight: MlxArray,
    pub bias: MlxArray,
    pub bias_vl: Option<MlxArray>,
    pub n_activated_experts: usize,
    pub score_func: String,
    pub gate_temp: f32,
    pub norm_topk_prob: bool,
    pub route_scale: f32,
}

impl DeepSeekV41Gate {
    pub fn forward(
        &self,
        x: &MlxArray,
        image_mask: Option<&MlxArray>,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let x_f32 = x.astype(Dtype::Float32)?;
        let w_t = self.weight.astype(Dtype::Float32)?.transpose_axes(&[1, 0])?;
        let raw = if (self.gate_temp - 1.0).abs() > 1e-7 {
            matmul_f32_row_exact(&x_f32, &w_t)?.div(&MlxArray::from_f32(self.gate_temp))?
        } else {
            matmul_f32_row_exact(&x_f32, &w_t)?
        };
        let scores = match self.score_func.as_str() {
            "softmax" => ops::softmax_axis(&raw, -1, true)?,
            "sigmoid" => raw.sigmoid()?,
            _ => {
                // `sqrtsoftplus`: `sqrt(logaddexp(raw, 0))` (`language.py:738`)
                ops::softplus(&raw)?.sqrt()?
            }
        };
        let mut eff_bias = self.bias.astype(Dtype::Float32)?;
        if let (Some(imask), Some(b_vl)) = (image_mask, &self.bias_vl) {
            eff_bias = ops::where_cond(&imask.expand_dims(-1)?, &b_vl.astype(Dtype::Float32)?, &eff_bias)?;
        }
        let biased_neg = scores.add(&eff_bias)?.neg()?;
        let sorted = ops::argsort_axis(&biased_neg, -1)?;
        let idx = sorted
            .slice_axis(-1, 0, self.n_activated_experts as i32)?
            .astype(Dtype::UInt32)?;
        let mut weights = ops::take_along_axis(&scores, &idx.astype(Dtype::Int32)?, -1)?;
        if self.norm_topk_prob && self.n_activated_experts > 1 {
            let denom = weights.sum_axis(-1, true)?.add(&MlxArray::from_f32(1e-20))?;
            weights = weights.div(&denom)?;
        }
        if (self.route_scale - 1.0).abs() > 1e-7 {
            weights = weights.mul(&MlxArray::from_f32(self.route_scale))?;
        }
        Ok((idx, weights))
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.weight);
        out.push(&self.bias);
        if let Some(b) = &self.bias_vl {
            out.push(b);
        }
    }
}

/// Ungated shared expert MLP supporting `swiglu_limit` clamping (`language.py:505-522, 710-717`).
#[derive(Debug, Clone)]
pub struct DeepSeekV41SharedExpert {
    pub w1: MaybeQuantizedLinear,
    pub w3: MaybeQuantizedLinear,
    pub w2: MaybeQuantizedLinear,
    pub swiglu_limit: f32,
}

impl DeepSeekV41SharedExpert {
    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let dt = x.dtype();
        let gate = linear_forward_v41(&self.w1, x)?;
        let up = linear_forward_v41(&self.w3, x)?;
        let y = clamped_swiglu_v41(&gate, &up, self.swiglu_limit)?.astype(dt)?;
        linear_forward_v41(&self.w2, &y)
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.w1.collect_eval_arrays(out);
        self.w3.collect_eval_arrays(out);
        self.w2.collect_eval_arrays(out);
    }
}

/// Routed experts bank supporting `oQh v2` [`TrellisExperts`] (with optional folded ungated
/// shared expert via `down.tq_rscale * 2.0`), `OqhSwitchLinear`, `Quantized`, and `Dense`.
#[derive(Debug, Clone)]
pub enum DeepSeekV41RoutedExperts {
    Trellis {
        experts: TrellisExperts,
        folded: Option<TrellisFoldedMoE>,
    },
    Switch {
        w1: SwitchLinear,
        w3: SwitchLinear,
        w2: SwitchLinear,
        swiglu_limit: f32,
    },
}

fn collect_switch_linear_eval_arrays<'a>(sl: &'a SwitchLinear, out: &mut Vec<&'a MlxArray>) {
    match sl {
        SwitchLinear::Dense { weight_t } | SwitchLinear::FusedDenseGateUp { weight_t } => {
            out.push(weight_t);
        }
        SwitchLinear::Quantized {
            weight,
            scales,
            biases,
            global_scale,
            ..
        }
        | SwitchLinear::QuantizedWithViews {
            weight,
            scales,
            biases,
            global_scale,
            ..
        } => {
            out.push(weight);
            out.push(scales);
            if let Some(b) = biases {
                out.push(b);
            }
            if let Some(gs) = global_scale {
                out.push(gs);
            }
        }
        SwitchLinear::Oqh(oq) => oq.collect_eval_arrays(out),
        SwitchLinear::Trellis(tr) => tr.collect_eval_arrays(out),
        SwitchLinear::Gguf(_) | SwitchLinear::Offload(_) | SwitchLinear::FusedIntoGate => {}
    }
}

impl DeepSeekV41RoutedExperts {
    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        match self {
            Self::Trellis { experts, folded } => {
                experts.collect_eval_arrays(out);
                if let Some(f) = folded {
                    f.collect_eval_arrays(out);
                }
            }
            Self::Switch { w1, w3, w2, .. } => {
                collect_switch_linear_eval_arrays(w1, out);
                collect_switch_linear_eval_arrays(w3, out);
                collect_switch_linear_eval_arrays(w2, out);
            }
        }
    }
}

/// Complete DeepSeek-V4.1 MoE block (`Gate` + `RoutedExperts` + ungated `SharedExpert`).
#[derive(Debug, Clone)]
pub struct DeepSeekV41MoE {
    pub gate: DeepSeekV41Gate,
    pub experts: DeepSeekV41RoutedExperts,
    pub shared_experts: DeepSeekV41SharedExpert,
}

impl DeepSeekV41MoE {
    pub fn forward(
        &self,
        x: &MlxArray,
        image_mask: Option<&MlxArray>,
        capture_experts: bool,
    ) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
        let dt = x.dtype();
        let (idx, weights) = self.gate.forward(x, image_mask)?;
        let out = match &self.experts {
            DeepSeekV41RoutedExperts::Trellis { experts, folded } => {
                let x_in = if x.dtype() == Dtype::Float32 {
                    x.astype(Dtype::BFloat16)?
                } else {
                    x.clone()
                };
                if let Some(f) = folded {
                    f.forward(&x_in, &idx, &weights, None)?.astype(dt)?
                } else {
                    let routed = experts.forward_weighted(&x_in, &idx, &weights, None)?;
                    let shared = self.shared_experts.forward(x)?;
                    routed
                        .astype(Dtype::Float32)?
                        .add(&shared.astype(Dtype::Float32)?)?
                        .astype(dt)?
                }
            }
            DeepSeekV41RoutedExperts::Switch {
                w1,
                w3,
                w2,
                swiglu_limit,
            } => {
                // `x` is [B, L, D]; under VerifyRowExact (`L in 2..=16`), apply row-by-row
                // so multi-row BF16 `gather_mm` matches single-token decode bit-for-bit.
                let seq_len = x.dim(1);
                let routed_sum = if current_qmm_dispatch_mode() == QmmDispatchMode::VerifyRowExact
                    && (2..=16).contains(&seq_len)
                {
                    let mut rows = Vec::with_capacity(seq_len as usize);
                    for t in 0..seq_len {
                        let xt = x.slice_axis(1, t, t + 1)?.expand_dims(-2)?.expand_dims(-2)?;
                        let it = idx.slice_axis(1, t, t + 1)?;
                        let wt = weights.slice_axis(1, t, t + 1)?;
                        let gt = w1.apply(&xt, &it, false)?;
                        let ut = w3.apply(&xt, &it, false)?;
                        let yt = clamped_swiglu_v41(&gt, &ut, *swiglu_limit)?
                            .mul(&wt.expand_dims(-1)?.expand_dims(-1)?)?
                            .astype(dt)?;
                        let rt = w2.apply(&yt, &it, false)?.squeeze_axis(-2)?;
                        rows.push(rt.astype(Dtype::Float32)?.sum_axis(-2, false)?);
                    }
                    let refs: Vec<&MlxArray> = rows.iter().collect();
                    ops::concatenate(&refs, 1)?
                } else {
                    let x_exp = x.expand_dims(-2)?.expand_dims(-2)?;
                    let gate_out = w1.apply(&x_exp, &idx, false)?;
                    let up_out = w3.apply(&x_exp, &idx, false)?;
                    let mut y = clamped_swiglu_v41(&gate_out, &up_out, *swiglu_limit)?;
                    y = y
                        .mul(&weights.expand_dims(-1)?.expand_dims(-1)?)?
                        .astype(dt)?;
                    let routed = w2.apply(&y, &idx, false)?.squeeze_axis(-2)?; // [B, L, K, D]
                    routed.astype(Dtype::Float32)?.sum_axis(-2, false)?
                };
                let shared = self.shared_experts.forward(x)?.astype(Dtype::Float32)?;
                routed_sum.add(&shared)?.astype(dt)?
            }
        };
        let trace_idx = capture_experts.then_some(idx);
        Ok((out, trace_idx))
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.gate.collect_eval_arrays(out);
        self.experts.collect_eval_arrays(out);
        self.shared_experts.collect_eval_arrays(out);
    }
}

// ============================================================================
// 5. CSA2 Compressed Sparse MLA + Request-Level `(kv_rem, gate_rem)` Cache
// ============================================================================

/// Cross-layer shared compressed KV, indexer keys, selected indices, and candidate blocks
/// within a single forward pass (`language.py:427-446`).
#[derive(Debug, Default)]
pub struct DeepSeekV41SharedAttnState {
    pub kv: Option<MlxArray>,         // [1, C_total, head_dim]
    pub index_k: Option<MlxArray>,    // [1, C_total, index_head_dim]
    pub idx: Option<MlxArray>,        // [1, L, topk] Int32 (-1 = invalid)
    pub candidates: Option<MlxArray>, // [1, L, block_count] Int32 (-1 = invalid)
}

/// Per-layer verify rollback scratch recorded during speculative verification (`mtp.py:204-218`).
#[derive(Debug, Clone, Default)]
pub struct DeepSeekV41LayerVerifyState {
    /// Full `[old_window, new_kv]` prior to sliding-window trim.
    pub window_kv: Option<MlxArray>,
    /// Full `[prev_kv_rem, new_kv]` and `[prev_gate_rem, new_gate]` prior to group cutoff.
    pub compressor: Option<(MlxArray, MlxArray)>,
}

/// Per-request speculative verification stash enabling exact CSA2 `(window, compressed, index_k,
/// kv_rem, gate_rem, engram_history)` rollback (`mtp.py:179-224`).
#[derive(Debug, Clone)]
pub struct DeepSeekV41VerifyStash {
    pub before: usize,
    pub input_ids: Vec<u32>,
    pub image_mask: Option<Vec<bool>>,
    pub prev_engram_history: Vec<i64>,
    pub layer_states: Vec<DeepSeekV41LayerVerifyState>,
}

/// Per-layer CSA2 request cache (`3rd/omlx/omlx/patches/deepseek_v41/cache.py`).
#[derive(Debug, Clone)]
pub struct DeepSeekV41LayerCache {
    pub offset: usize,
    pub compress_ratio: usize,
    pub window_kv: Option<MlxArray>,
    pub compressed_kv: Option<MlxArray>,
    pub index_k: Option<MlxArray>,
    pub kv_rem: Option<MlxArray>,
    pub gate_rem: Option<MlxArray>,
}

impl DeepSeekV41LayerCache {
    pub fn new(compress_ratio: usize) -> Self {
        Self {
            offset: 0,
            compress_ratio,
            window_kv: None,
            compressed_kv: None,
            index_k: None,
            kv_rem: None,
            gate_rem: None,
        }
    }

    pub fn reset(&mut self) {
        self.offset = 0;
        self.window_kv = None;
        self.compressed_kv = None;
        self.index_k = None;
        self.kv_rem = None;
        self.gate_rem = None;
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(w) = &self.window_kv {
            out.push(w);
        }
        if let Some(c) = &self.compressed_kv {
            out.push(c);
        }
        if let Some(k) = &self.index_k {
            out.push(k);
        }
        if let Some(r) = &self.kv_rem {
            out.push(r);
        }
        if let Some(g) = &self.gate_rem {
            out.push(g);
        }
    }
}

/// Request-level cache for [`DeepSeekV41FlashModel`] holding all CSA2 layer caches,
/// compressor `(kv_rem, gate_rem)` remainder buffers, Engram lookback history, and
/// speculative verification rollback state.
#[derive(Debug)]
pub struct DeepSeekV41Cache {
    pub layers: Vec<DeepSeekV41LayerCache>,
    pub window_size: usize,
    pub max_context: usize,
    pub engram_history: Vec<i64>,
    pub verify_stash: Option<DeepSeekV41VerifyStash>,
}

impl DeepSeekV41Cache {
    pub fn new(config: &DeepSeekV41Config) -> Self {
        let layers = (0..config.n_layers)
            .map(|i| {
                let r = if config.kv_source_layers.contains(&i) {
                    config.compress_ratios[i]
                } else {
                    0
                };
                DeepSeekV41LayerCache::new(r)
            })
            .collect();
        let depth = config.engram_max_ngram_size.saturating_sub(1);
        Self {
            layers,
            window_size: config.window_size,
            max_context: config.max_seq_len,
            engram_history: vec![-1i64; depth],
            verify_stash: None,
        }
    }

    /// Exact CSA2 + Engram speculative rollback (`3rd/omlx/omlx/patches/deepseek_v41/mtp.py:179-224`).
    ///
    /// Restores sliding-window KV, truncates compressed KV & indexer keys to `end / ratio`,
    /// reconstructs exact partial compressor remainders `(kv_rem, gate_rem)` at
    /// `[cutoff..projected_end]`, and replays Engram lookback history over the committed prefix.
    pub fn rollback_speculative(
        &mut self,
        accepted: usize,
        num_drafts: usize,
        hasher: Option<&DeepSeekEngramHasher>,
    ) -> Result<(), MlxError> {
        if accepted > num_drafts {
            return Err(MlxError::InvalidArg(format!(
                "DeepSeekV41Cache rollback accepted ({accepted}) > num_drafts ({num_drafts})"
            )));
        }
        let Some(stash) = self.verify_stash.take() else {
            if accepted == num_drafts {
                return Ok(());
            }
            return Err(MlxError::InvalidArg(
                "DeepSeekV41Cache missing verify stash for partial rollback".into(),
            ));
        };
        if stash.input_ids.len() != num_drafts + 1 {
            return Err(MlxError::InvalidArg(format!(
                "DeepSeekV41Cache stash len {} != num_drafts + 1 ({})",
                stash.input_ids.len(),
                num_drafts + 1
            )));
        }
        let expected_after = stash.before + stash.input_ids.len();
        if self.layers.iter().any(|l| l.offset != expected_after) {
            return Err(MlxError::InvalidArg(
                "DeepSeekV41Cache layer offset mismatch before rollback".into(),
            ));
        }
        if accepted == num_drafts {
            return Ok(());
        }

        let count = accepted + 1;
        let end = stash.before + count;

        if let Some(h) = hasher {
            let mask_slice = stash
                .image_mask
                .as_deref()
                .map(|m| &m[..count.min(m.len())]);
            let (_, next_hist) = h.hash_sequence(
                &stash.input_ids[..count],
                Some(&stash.prev_engram_history),
                mask_slice,
            )?;
            self.engram_history = next_hist;
        }

        let window_end = stash.before.min(self.window_size) + count;
        let window_start = window_end.saturating_sub(self.window_size);

        for (layer_cache, vstate) in self.layers.iter_mut().zip(stash.layer_states.iter()) {
            if let Some(full_win) = &vstate.window_kv {
                layer_cache.window_kv = Some(full_win.slice_axis(
                    1,
                    window_start as i32,
                    window_end as i32,
                )?);
            }
            let ratio = layer_cache.compress_ratio;
            if let Some(comp_groups) = end.checked_div(ratio) {
                let comp_len = comp_groups as i32;
                if let Some(ckv) = &layer_cache.compressed_kv {
                    let take = comp_len.min(ckv.dim(1));
                    layer_cache.compressed_kv = Some(ckv.slice_axis(1, 0, take)?);
                }
                if let Some(ik) = &layer_cache.index_k {
                    let take = comp_len.min(ik.dim(1));
                    layer_cache.index_k = Some(ik.slice_axis(1, 0, take)?);
                }
                if ratio > 1
                    && let Some((kv_full, gate_full)) = &vstate.compressor
                {
                    let projected_end = (stash.before % ratio) + count;
                    let cutoff = (projected_end / ratio) * ratio;
                    layer_cache.kv_rem = Some(kv_full.slice_axis(
                        1,
                        cutoff as i32,
                        projected_end as i32,
                    )?);
                    layer_cache.gate_rem = Some(gate_full.slice_axis(
                        1,
                        cutoff as i32,
                        projected_end as i32,
                    )?);
                }
            }
            layer_cache.offset = end;
        }

        let mut refs = Vec::new();
        self.collect_eval_arrays(&mut refs);
        if !refs.is_empty() {
            eval(&refs)?;
        }
        Ok(())
    }
}

impl LlmCache for DeepSeekV41Cache {
    fn token_pos(&self) -> usize {
        self.layers.first().map_or(0, |l| l.offset)
    }

    fn set_max_context(&mut self, max_context: usize) {
        self.max_context = max_context;
    }

    fn reset(&mut self) {
        for l in &mut self.layers {
            l.reset();
        }
        self.engram_history.fill(-1);
        self.verify_stash = None;
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        for l in &self.layers {
            l.collect_eval_arrays(out);
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// CSA2 KV Compressor (`language.py:218-249`) with exact `(kv_rem, gate_rem)` cross-step
/// buffering and verify snapshot recording.
#[derive(Debug, Clone)]
pub struct DeepSeekV41Compressor {
    pub wkv: MaybeQuantizedLinear,
    pub norm_weight: MlxArray,
    pub wgate: Option<MaybeQuantizedLinear>,
    pub ratio: usize,
    pub norm_eps: f32,
}

impl DeepSeekV41Compressor {
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut DeepSeekV41LayerCache,
        start: usize,
        verify_state: Option<&mut DeepSeekV41LayerVerifyState>,
    ) -> Result<Option<MlxArray>, MlxError> {
        let r = self.ratio;
        if r <= 1 {
            let projected = linear_forward_v41(&self.wkv, x)?;
            return Ok(Some(rms_norm_v41(&projected, &self.norm_weight, self.norm_eps)?));
        }

        let x_f32 = x.astype(Dtype::Float32)?;
        let mut kv = linear_forward_v41(&self.wkv, &x_f32)?.astype(Dtype::Float32)?;
        let wgate = self.wgate.as_ref().ok_or_else(|| {
            MlxError::InvalidArg("Compressor ratio > 1 requires wgate projection".into())
        })?;
        let mut gate = linear_forward_v41(wgate, &x_f32)?.astype(Dtype::Float32)?;

        let rem = start % r;
        if rem > 0 {
            if let (Some(prev_kv), Some(prev_gate)) = (&cache.kv_rem, &cache.gate_rem) {
                let p_kv = prev_kv.slice_axis(1, 0, rem as i32)?.astype(Dtype::Float32)?;
                let p_gate = prev_gate.slice_axis(1, 0, rem as i32)?.astype(Dtype::Float32)?;
                kv = ops::concatenate(&[&p_kv, &kv], 1)?;
                gate = ops::concatenate(&[&p_gate, &gate], 1)?;
            } else {
                return Err(MlxError::InvalidArg(format!(
                    "CSA2 Compressor missing remainder buffer at start={start}, ratio={r} (rem={rem})"
                )));
            }
        }

        if let Some(vs) = verify_state {
            vs.compressor = Some((kv.clone(), gate.clone()));
        }

        let total_len = kv.dim(1) as usize;
        let cutoff = (total_len / r) * r;
        cache.kv_rem = Some(kv.slice_axis(1, cutoff as i32, total_len as i32)?);
        cache.gate_rem = Some(gate.slice_axis(1, cutoff as i32, total_len as i32)?);

        if cutoff == 0 {
            return Ok(None);
        }

        let groups = (cutoff / r) as i32;
        let head_dim = kv.dim(2);
        let kv_g = kv
            .slice_axis(1, 0, cutoff as i32)?
            .reshape(&[1, groups, r as i32, head_dim])?;
        let gate_g = gate
            .slice_axis(1, 0, cutoff as i32)?
            .reshape(&[1, groups, r as i32, head_dim])?;
        let w = ops::softmax_axis(&gate_g, 2, true)?;
        let pooled = kv_g.mul(&w)?.sum_axis(2, false)?; // [1, groups, head_dim]
        let normed = rms_norm_v41(&pooled.astype(x.dtype())?, &self.norm_weight, self.norm_eps)?;
        Ok(Some(normed))
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.wkv.collect_eval_arrays(out);
        out.push(&self.norm_weight);
        if let Some(g) = &self.wgate {
            g.collect_eval_arrays(out);
        }
    }
}

/// CSA2 Lightning Indexer (`language.py:251-344`, `kernels.py:203-225`).
#[derive(Debug, Clone)]
pub struct DeepSeekV41Indexer {
    pub wq_b: MaybeQuantizedLinear,
    pub weights_proj: MaybeQuantizedLinear,
    pub wk: Option<MaybeQuantizedLinear>,
    pub k_norm_weight: Option<MlxArray>,
    pub layer_id: usize,
    pub is_kv_source: bool,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub rope_head_dim: usize,
    pub rope_theta: f32,
    pub compress_rope_theta: f32,
    pub original_seq_len: usize,
    pub rope_factor: f32,
    pub beta_fast: usize,
    pub beta_slow: usize,
    pub norm_eps: f32,
    pub candidate_source_layer: i32,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
}

impl DeepSeekV41Indexer {
    fn candidate_block_ids(
        scores: &MlxArray,
        lengths: &[i32],
        count: usize,
        block: usize,
    ) -> Result<MlxArray, MlxError> {
        let seq_len = scores.dim(1) as usize;
        let width = scores.dim(2) as usize;
        if width == 0 || count == 0 || block == 0 {
            return MlxArray::zeros(&[1, seq_len as i32, 0], Dtype::Int32);
        }
        let s_vec = scores.astype(Dtype::Float32)?.to_vec_f32()?;
        let n_blocks = width.div_ceil(block);
        let take = count.min(n_blocks);
        let mut out = Vec::with_capacity(seq_len * take);
        for t in 0..seq_len {
            let row = &s_vec[t * width..(t + 1) * width];
            let len = lengths[t];
            let latest_blk = if len > 0 {
                Some(((len - 1) as usize) / block)
            } else {
                None
            };
            let mut blk_scores: Vec<(f32, i32)> = Vec::with_capacity(n_blocks);
            for b in 0..n_blocks {
                let mut mx = f32::NEG_INFINITY;
                if latest_blk == Some(b) {
                    mx = f32::INFINITY;
                } else {
                    let s0 = b * block;
                    let s1 = (s0 + block).min(width);
                    for &v in &row[s0..s1] {
                        if v > mx {
                            mx = v;
                        }
                    }
                }
                blk_scores.push((mx, b as i32));
            }
            blk_scores.sort_by(|a, b| {
                b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
            });
            let mut chosen: Vec<i32> = blk_scores
                .iter()
                .take(take)
                .map(|&(sc, id)| if sc.is_finite() || sc == f32::INFINITY { id } else { -1 })
                .collect();
            chosen.sort_unstable();
            out.extend_from_slice(&chosen);
        }
        MlxArray::from_slice_i32(&out, &[1, seq_len as i32, take as i32])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        x: &MlxArray,
        qr: &MlxArray,
        latent: Option<&MlxArray>,
        cache: &mut DeepSeekV41LayerCache,
        shared: &mut DeepSeekV41SharedAttnState,
        start: usize,
        ratio: usize,
    ) -> Result<MlxArray, MlxError> {
        let seq_len = x.dim(1) as usize;
        let end = start + seq_len;

        // 1. Update index keys if this layer is a kv_source_layer (`language.py:263-290`).
        if self.is_kv_source {
            let prev_len = (start / ratio) as i32;
            let mut keys = match &cache.index_k {
                Some(k) => k.slice_axis(1, 0, prev_len.min(k.dim(1)))?,
                None => MlxArray::zeros(&[1, 0, self.index_head_dim as i32], x.dtype())?,
            };
            if let Some(lat) = latent {
                let wk = self.wk.as_ref().ok_or_else(|| {
                    MlxError::InvalidArg("Indexer kv_source missing wk".into())
                })?;
                let kn = self.k_norm_weight.as_ref().ok_or_else(|| {
                    MlxError::InvalidArg("Indexer kv_source missing k_norm".into())
                })?;
                let k_proj = rms_norm_v41(&linear_forward_v41(wk, lat)?, kn, self.norm_eps)?;
                let mut pos = Vec::with_capacity(lat.dim(1) as usize);
                let mut p = (start / ratio) * ratio;
                for _ in 0..lat.dim(1) {
                    pos.push(p as i64);
                    p += ratio;
                }
                let k_rot = apply_rope_v41(
                    &k_proj,
                    &pos,
                    self.rope_head_dim,
                    self.rope_theta,
                    self.compress_rope_theta,
                    self.original_seq_len,
                    self.rope_factor,
                    self.beta_fast,
                    self.beta_slow,
                    true,
                    false,
                )?;
                keys = if keys.dim(1) == 0 {
                    k_rot
                } else {
                    ops::concatenate(&[&keys, &k_rot], 1)?
                };
            }
            cache.index_k = Some(keys.clone());
            shared.index_k = Some(keys);
        }

        // 2. Project & rotate index queries + head weights (`language.py:336-343`).
        let q_pos: Vec<i64> = (start..end).map(|p| p as i64).collect();
        let q_proj = linear_forward_v41(&self.wq_b, qr)?.reshape(&[
            1,
            seq_len as i32,
            self.index_n_heads as i32,
            self.index_head_dim as i32,
        ])?;
        let q = apply_rope_v41(
            &q_proj,
            &q_pos,
            self.rope_head_dim,
            self.rope_theta,
            self.compress_rope_theta,
            self.original_seq_len,
            self.rope_factor,
            self.beta_fast,
            self.beta_slow,
            true,
            false,
        )?;
        let w_scale = (self.index_head_dim as f32).powf(-0.5) * (self.index_n_heads as f32).powf(-0.5);
        let weights = linear_forward_v41(&self.weights_proj, x)?
            .astype(Dtype::Float32)?
            .mul(&MlxArray::from_f32(w_scale))?
            .astype(x.dtype())?
            .astype(Dtype::Float32)?; // [1, L, H_idx]

        let Some(index_k) = shared.index_k.as_ref() else {
            return MlxArray::zeros(&[1, seq_len as i32, 0], Dtype::Int32);
        };
        let n_keys = index_k.dim(1) as usize;
        if n_keys == 0 {
            if self.candidate_source_layer >= 0 && self.layer_id == self.candidate_source_layer as usize {
                shared.candidates = Some(MlxArray::zeros(&[1, seq_len as i32, 0], Dtype::Int32)?);
            }
            return MlxArray::zeros(&[1, seq_len as i32, 0], Dtype::Int32);
        }

        // 3. Exact causal ReLU-weighted head score (`kernels.py:203-225`):
        //    `score[t, r] = sum_h relu(dot(q[t, h], k[r])) * weights[t, h]`
        //    masked to `-inf` whenever `r >= (start + t + 1) / ratio`.
        let q_f32 = q.astype(Dtype::Float32)?; // [1, L, H, D]
        let k_f32 = index_k.astype(Dtype::Float32)?; // [1, N, D]
        let dots = ops::einsum("blhd,bnd->blhn", &[&q_f32, &k_f32])?;
        let relu_dots = ops::relu(&dots)?;
        let weighted = relu_dots.mul(&weights.expand_dims(-1)?)?;
        let mut scores = weighted.sum_axis(2, false)?; // [1, L, N]

        // Apply exact causal mask `r < (start + t + 1) / ratio`.
        let mut mask_vals = Vec::with_capacity(seq_len * n_keys);
        let mut visible_lengths = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let visible = (start + t + 1) / ratio;
            visible_lengths.push(visible.min(n_keys) as i32);
            for r in 0..n_keys {
                mask_vals.push(r < visible);
            }
        }
        let causal_mask = MlxArray::from_slice_bool(&mask_vals, &[1, seq_len as i32, n_keys as i32])?;
        let neg_inf = MlxArray::from_f32(f32::NEG_INFINITY);
        scores = ops::where_cond(&causal_mask, &scores, &neg_inf)?;

        // Optional candidate block pre-filtering (`language.py:305-330`).
        let use_candidates = self.candidate_source_layer >= 0
            && (self.layer_id as i32) > self.candidate_source_layer
            && shared.candidates.is_some()
            && self.candidate_block_size > 0;

        if use_candidates {
            let blocks = shared.candidates.as_ref().unwrap();
            let b_cnt = blocks.dim(2) as usize;
            let b_sz = self.candidate_block_size;
            let b_vec = blocks.to_vec_i32()?;
            let s_vec = scores.to_vec_f32()?;
            let width = b_cnt * b_sz;
            let count = self.index_topk.min(width);
            let mut out_ids = Vec::with_capacity(seq_len * count);
            for t in 0..seq_len {
                let mut cand_scores: Vec<(f32, i32)> = Vec::with_capacity(width);
                for bi in 0..b_cnt {
                    let blk = b_vec[t * b_cnt + bi];
                    for off in 0..b_sz {
                        let row = if blk >= 0 { blk * (b_sz as i32) + (off as i32) } else { -1 };
                        let sc = if row >= 0 && (row as usize) < n_keys {
                            s_vec[t * n_keys + (row as usize)]
                        } else {
                            f32::NEG_INFINITY
                        };
                        cand_scores.push((sc, row));
                    }
                }
                cand_scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut picked: Vec<i32> = cand_scores
                    .iter()
                    .take(count)
                    .map(|&(sc, r)| if sc.is_finite() { r } else { -1 })
                    .collect();
                picked.sort_unstable();
                out_ids.extend_from_slice(&picked);
            }
            return MlxArray::from_slice_i32(&out_ids, &[1, seq_len as i32, count as i32]);
        }

        if self.candidate_source_layer >= 0
            && self.layer_id == self.candidate_source_layer as usize
            && self.candidate_topk_blocks > 0
            && self.candidate_block_size > 0
        {
            let blocks = Self::candidate_block_ids(
                &scores,
                &visible_lengths,
                self.candidate_topk_blocks,
                self.candidate_block_size,
            )?;
            shared.candidates = Some(blocks);
        }

        let count = self.index_topk.min(n_keys) as i32;
        let order = ops::argsort_axis(&scores.neg()?, -1)?
            .slice_axis(-1, 0, count)?
            .astype(Dtype::Int32)?;
        let top_scores = ops::take_along_axis(&scores, &order, -1)?;
        let valid = ops::greater(&top_scores, &neg_inf)?;
        let minus_one = MlxArray::from_i32(-1);
        let masked = ops::where_cond(&valid, &order, &minus_one)?;
        ops::sort_axis(&masked, -1)
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.wq_b.collect_eval_arrays(out);
        self.weights_proj.collect_eval_arrays(out);
        if let Some(wk) = &self.wk {
            wk.collect_eval_arrays(out);
        }
        if let Some(kn) = &self.k_norm_weight {
            out.push(kn);
        }
    }
}

/// Dequantizes or extracts the 2D weight matrix of `wo_a` (`[o_groups * o_lora_rank, group_dim]`)
/// for LoRA-factorized grouped output projection (`language.py:490-502`).
pub fn extract_wo_a_weight_3d(
    wo_a: &MaybeQuantizedLinear,
    o_groups: usize,
    o_lora_rank: usize,
) -> Result<MlxArray, MlxError> {
    let w2d = match wo_a {
        MaybeQuantizedLinear::Dense(l) => l.weight.clone(),
        MaybeQuantizedLinear::Quantized(ql) => {
            let gs = if ql.mode == QuantMode::Nvfp4 {
                ql.global_scale.as_ref()
            } else {
                None
            };
            ops::dequantize_with_global_scale(
                &ql.weight,
                &ql.scales,
                ql.biases.as_ref(),
                Some(ql.group_size),
                Some(ql.bits),
                ql.mode.as_str(),
                gs,
                Some(Dtype::BFloat16),
            )?
        }
        MaybeQuantizedLinear::Oqh(ol) => ol.dequantize()?,
        MaybeQuantizedLinear::Trellis(tl) => tl.dequantize_bf16()?,
        MaybeQuantizedLinear::Gguf(_) => {
            return Err(MlxError::InvalidArg(
                "GGUF carrier unsupported for DeepSeek-V4.1 wo_a".into(),
            ));
        }
    };
    let group_dim = w2d.dim(1);
    w2d.reshape(&[o_groups as i32, o_lora_rank as i32, group_dim])
}

/// CSA2 Compressed Sparse MLA Attention (`language.py:346-503`).
#[derive(Debug, Clone)]
pub struct DeepSeekV41Attention {
    pub layer_id: usize,
    pub attn_sink: MlxArray, // [n_heads] Float32
    pub wq_a: MaybeQuantizedLinear,
    pub q_norm_weight: MlxArray,
    pub wq_b: MaybeQuantizedLinear,
    pub wkv: MaybeQuantizedLinear,
    pub kv_norm_weight: MlxArray,
    pub wo_a: MaybeQuantizedLinear,
    pub wo_b: MaybeQuantizedLinear,
    pub compressor: Option<DeepSeekV41Compressor>,
    pub indexer: Option<DeepSeekV41Indexer>,
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub window_size: usize,
    pub ratio: usize,
    pub is_kv_source: bool,
    pub is_index_source: bool,
    pub rope_theta: f32,
    pub compress_rope_theta: f32,
    pub original_seq_len: usize,
    pub rope_factor: f32,
    pub beta_fast: usize,
    pub beta_slow: usize,
    pub norm_eps: f32,
}

impl DeepSeekV41Attention {
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut DeepSeekV41LayerCache,
        shared: &mut DeepSeekV41SharedAttnState,
        start: usize,
        mut verify_state: Option<&mut DeepSeekV41LayerVerifyState>,
    ) -> Result<MlxArray, MlxError> {
        let seq_len = x.dim(1) as usize;
        let end = start + seq_len;
        let compressed = self.ratio > 0;
        let rope_positions: Vec<i64> = (start..end).map(|p| p as i64).collect();

        // 1. Latent Q and local KV projections + RMSNorm + RoPE (`language.py:385-393`).
        let qr = rms_norm_v41(
            &linear_forward_v41(&self.wq_a, x)?,
            &self.q_norm_weight,
            self.norm_eps,
        )?;
        let q = apply_rope_v41(
            &linear_forward_v41(&self.wq_b, &qr)?.reshape(&[
                1,
                seq_len as i32,
                self.n_heads as i32,
                self.head_dim as i32,
            ])?,
            &rope_positions,
            self.rope_head_dim,
            self.rope_theta,
            self.compress_rope_theta,
            self.original_seq_len,
            self.rope_factor,
            self.beta_fast,
            self.beta_slow,
            compressed,
            false,
        )?;
        let new_kv = apply_rope_v41(
            &rms_norm_v41(
                &linear_forward_v41(&self.wkv, x)?,
                &self.kv_norm_weight,
                self.norm_eps,
            )?,
            &rope_positions,
            self.rope_head_dim,
            self.rope_theta,
            self.compress_rope_theta,
            self.original_seq_len,
            self.rope_factor,
            self.beta_fast,
            self.beta_slow,
            compressed,
            false,
        )?;

        // 2. Sliding-window KV append + speculative verify snapshot (`language.py:394-401`).
        let existing_len = cache.window_kv.as_ref().map_or(0, |w| w.dim(1) as usize);
        let old_len = start.min(self.window_size).min(existing_len);
        let window_kv = if old_len > 0 {
            let old = cache
                .window_kv
                .as_ref()
                .unwrap()
                .slice_axis(1, 0, old_len as i32)?;
            ops::concatenate(&[&old, &new_kv], 1)?
        } else {
            new_kv
        };
        if let Some(vs) = verify_state.as_deref_mut() {
            vs.window_kv = Some(window_kv.clone());
        }
        let win_total = window_kv.dim(1) as usize;
        let keep_start = win_total.saturating_sub(self.window_size);
        cache.window_kv = Some(window_kv.slice_axis(1, keep_start as i32, win_total as i32)?);

        // 3. Optional compressed KV & Indexer update (`language.py:412-445`).
        if let Some(prev_groups) = start.checked_div(self.ratio) {
            let mut latent: Option<MlxArray> = None;
            if self.is_kv_source {
                if let Some(comp) = &self.compressor {
                    latent = comp.forward(x, cache, start, verify_state)?;
                }
                let prev_c = prev_groups as i32;
                let prev_kv = match &cache.compressed_kv {
                    Some(ckv) => ckv.slice_axis(1, 0, prev_c.min(ckv.dim(1)))?,
                    None => {
                        let empty = MlxArray::zeros(&[1, 0, self.head_dim as i32], x.dtype())?;
                        cache.compressed_kv = Some(empty.clone());
                        empty
                    }
                };
                shared.kv = Some(prev_kv);
            }
            if self.is_index_source
                && let Some(idxer) = &self.indexer
            {
                let idx = idxer.forward(
                    x,
                    &qr,
                    latent.as_ref(),
                    cache,
                    shared,
                    start,
                    self.ratio,
                )?;
                shared.idx = Some(idx);
            }
            if let Some(lat) = latent {
                let mut cpos = Vec::with_capacity(lat.dim(1) as usize);
                let mut p = prev_groups * self.ratio;
                for _ in 0..lat.dim(1) {
                    cpos.push(p as i64);
                    p += self.ratio;
                }
                let rot_comp = apply_rope_v41(
                    &lat,
                    &cpos,
                    self.rope_head_dim,
                    self.rope_theta,
                    self.compress_rope_theta,
                    self.original_seq_len,
                    self.rope_factor,
                    self.beta_fast,
                    self.beta_slow,
                    true,
                    false,
                )?;
                let updated = match shared.kv.as_ref() {
                    Some(prev) if prev.dim(1) > 0 => ops::concatenate(&[prev, &rot_comp], 1)?,
                    _ => rot_comp,
                };
                cache.compressed_kv = Some(updated.clone());
                shared.kv = Some(updated);
            }
        }

        // 4. Unified FP32 CSA2 sparse attention over [causal_window_kv, selected_compressed_kv]
        //    with learnable per-head `attn_sink [n_heads]` (`language.py:205-215, 403-482`).
        let scale = (self.head_dim as f32).powf(-0.5);
        let q_f32 = q.astype(Dtype::Float32)?; // [1, L, H, D]
        let win_f32 = window_kv.astype(Dtype::Float32)?; // [1, W_tot, D]
        let win_scores_raw = ops::einsum("blhd,bwd->blhw", &[&q_f32, &win_f32])?
            .mul(&MlxArray::from_f32(scale))?;

        // Exact causal sliding-window mask (`language.py:403-409`):
        // window slot `w` holds absolute position `base_pos + w` where `base_pos = start - old_len`.
        let base_pos = start - old_len;
        let mut w_mask_vals = Vec::with_capacity(seq_len * win_total);
        for t in 0..seq_len {
            let abs_q = start + t;
            let lo = abs_q.saturating_sub(self.window_size - 1);
            for w in 0..win_total {
                let abs_k = base_pos + w;
                w_mask_vals.push(abs_k >= lo && abs_k <= abs_q);
            }
        }
        let w_mask = MlxArray::from_slice_bool(
            &w_mask_vals,
            &[1, seq_len as i32, 1, win_total as i32],
        )?;
        let neg_inf = MlxArray::from_f32(f32::NEG_INFINITY);
        let win_scores = ops::where_cond(&w_mask, &win_scores_raw, &neg_inf)?;

        let sink_bc = ops::broadcast_to(
            &self
                .attn_sink
                .astype(Dtype::Float32)?
                .reshape(&[1, 1, self.n_heads as i32, 1])?,
            &[1, seq_len as i32, self.n_heads as i32, 1],
        )?;

        let attn_out_f32 = if self.ratio > 0
            && let (Some(pooled), Some(ci)) = (shared.kv.as_ref(), shared.idx.as_ref())
            && pooled.dim(1) > 0
            && ci.dim(2) > 0
        {
            let c_width = ci.dim(2);
            let zero_i32 = MlxArray::from_i32(0);
            let safe_ci = ops::maximum(ci, &zero_i32)?; // [1, L, C]
            let pooled_2d = pooled.squeeze_axis(0)?; // [N_c, D]
            let selected = ops::take_axis(
                &pooled_2d,
                &safe_ci.reshape(&[(seq_len as i32) * c_width])?,
                0,
            )?
            .reshape(&[1, seq_len as i32, c_width, self.head_dim as i32])?
            .astype(Dtype::Float32)?;

            let comp_scores_raw = ops::einsum("blhd,blcd->blhc", &[&q_f32, &selected])?
                .mul(&MlxArray::from_f32(scale))?;
            let valid_ci = ops::greater_equal(ci, &zero_i32)?.expand_dims(2)?; // [1, L, 1, C]
            let comp_scores = ops::where_cond(&valid_ci, &comp_scores_raw, &neg_inf)?;

            let all_scores = ops::concatenate(&[&win_scores, &comp_scores, &sink_bc], -1)?;
            let probs = ops::softmax_axis(&all_scores, -1, true)?;
            let w_probs = probs.slice_axis(-1, 0, win_total as i32)?;
            let c_probs = probs.slice_axis(-1, win_total as i32, (win_total as i32) + c_width)?;
            let out_w = ops::einsum("blhw,bwd->blhd", &[&w_probs, &win_f32])?;
            let out_c = ops::einsum("blhc,blcd->blhd", &[&c_probs, &selected])?;
            out_w.add(&out_c)?
        } else {
            let all_scores = ops::concatenate(&[&win_scores, &sink_bc], -1)?;
            let probs = ops::softmax_axis(&all_scores, -1, true)?;
            let w_probs = probs.slice_axis(-1, 0, win_total as i32)?;
            ops::einsum("blhw,bwd->blhd", &[&w_probs, &win_f32])?
        };

        let attn_out = attn_out_f32.astype(q.dtype())?;

        // 5. Inverse RoPE + LoRA-factorized `o_groups` output projection (`language.py:487-502`).
        let unrotated = apply_rope_v41(
            &attn_out,
            &rope_positions,
            self.rope_head_dim,
            self.rope_theta,
            self.compress_rope_theta,
            self.original_seq_len,
            self.rope_factor,
            self.beta_fast,
            self.beta_slow,
            compressed,
            true,
        )?;
        let group_dim = (self.n_heads * self.head_dim / self.o_groups) as i32;
        let grouped = unrotated
            .reshape(&[1, seq_len as i32, self.o_groups as i32, group_dim])?
            .astype(Dtype::Float32)?;
        let wo_a_3d = extract_wo_a_weight_3d(&self.wo_a, self.o_groups, self.o_lora_rank)?
            .astype(Dtype::Float32)?;
        let mid_f32 = if current_qmm_dispatch_mode() == QmmDispatchMode::VerifyRowExact
            && (2..=16).contains(&seq_len)
        {
            let mut rows = Vec::with_capacity(seq_len);
            for t in 0..seq_len as i32 {
                let gt = grouped.slice_axis(1, t, t + 1)?;
                rows.push(ops::einsum("bsgd,grd->bsgr", &[&gt, &wo_a_3d])?);
            }
            let refs: Vec<&MlxArray> = rows.iter().collect();
            ops::concatenate(&refs, 1)?
        } else {
            ops::einsum("bsgd,grd->bsgr", &[&grouped, &wo_a_3d])?
        };
        let mid = mid_f32
            .reshape(&[1, seq_len as i32, (self.o_groups * self.o_lora_rank) as i32])?
            .astype(x.dtype())?;
        linear_forward_v41(&self.wo_b, &mid)
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.attn_sink);
        self.wq_a.collect_eval_arrays(out);
        out.push(&self.q_norm_weight);
        self.wq_b.collect_eval_arrays(out);
        self.wkv.collect_eval_arrays(out);
        out.push(&self.kv_norm_weight);
        self.wo_a.collect_eval_arrays(out);
        self.wo_b.collect_eval_arrays(out);
        if let Some(c) = &self.compressor {
            c.collect_eval_arrays(out);
        }
        if let Some(idx) = &self.indexer {
            idx.collect_eval_arrays(out);
        }
    }
}

// ============================================================================
// 6. Single-Pass mHC Decoder Block (`language.py:994-1103`)
// ============================================================================

#[derive(Debug)]
pub struct DeepSeekV41Block {
    pub layer_id: usize,
    pub attn: DeepSeekV41Attention,
    pub ffn: DeepSeekV41MoE,
    pub attn_norm_weight: MlxArray,
    pub ffn_norm_weight: MlxArray,
    pub hc_attn_fn: MlxArray,
    pub hc_attn_base: MlxArray,
    pub hc_attn_scale: MlxArray,
    pub hc_ffn_fn: MlxArray,
    pub hc_ffn_base: MlxArray,
    pub hc_ffn_scale: MlxArray,
    pub engram: Option<DeepSeekEngramLayer>,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub norm_eps: f32,
}

impl DeepSeekV41Block {
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        h: &MlxArray,
        pre: &MlxArray,
        cache: &mut DeepSeekV41LayerCache,
        shared: &mut DeepSeekV41SharedAttnState,
        start: usize,
        image_mask_arr: Option<&MlxArray>,
        verify_state: Option<&mut DeepSeekV41LayerVerifyState>,
        capture_experts: bool,
    ) -> Result<(MlxArray, MlxArray, Option<MlxArray>), MlxError> {
        // 1. Attention mHC sublayer (`language.py:1075-1088`)
        let (ap, ao, ac) = hc_mixes_v41(
            h,
            &self.hc_attn_fn,
            &self.hc_attn_scale,
            &self.hc_attn_base,
            self.hc_mult,
            self.norm_eps,
            self.hc_eps,
            self.hc_sinkhorn_iters,
        )?;
        let x_attn = rms_norm_v41(&hc_pre_v41(h, pre)?, &self.attn_norm_weight, self.norm_eps)?;
        let attn_out = self.attn.forward(&x_attn, cache, shared, start, verify_state)?;
        let h_mid = hc_post_v41(&attn_out, h, &ao, &ac)?;

        // 2. FFN/MoE mHC sublayer (`language.py:1089-1103`) — consumes `ap` from step 1!
        let (fp, fo, fc) = hc_mixes_v41(
            &h_mid,
            &self.hc_ffn_fn,
            &self.hc_ffn_scale,
            &self.hc_ffn_base,
            self.hc_mult,
            self.norm_eps,
            self.hc_eps,
            self.hc_sinkhorn_iters,
        )?;
        let x_ffn = rms_norm_v41(&hc_pre_v41(&h_mid, &ap)?, &self.ffn_norm_weight, self.norm_eps)?;
        let (ffn_out, exp_idx) = self.ffn.forward(&x_ffn, image_mask_arr, capture_experts)?;
        let h_out = hc_post_v41(&ffn_out, &h_mid, &fo, &fc)?;
        Ok((h_out, fp, exp_idx))
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.attn.collect_eval_arrays(out);
        self.ffn.collect_eval_arrays(out);
        out.push(&self.attn_norm_weight);
        out.push(&self.ffn_norm_weight);
        out.push(&self.hc_attn_fn);
        out.push(&self.hc_attn_base);
        out.push(&self.hc_attn_scale);
        out.push(&self.hc_ffn_fn);
        out.push(&self.hc_ffn_base);
        out.push(&self.hc_ffn_scale);
        if let Some(eng) = &self.engram {
            eng.collect_eval_arrays(out);
        }
    }
}

// ============================================================================
// 7. Static DAG Graph Specification (`/api/graph` & `/api/trace`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct DeepSeekV41GraphNodeIds {
    pub embed: usize,
    pub layers: Vec<usize>,
    pub final_norm: usize,
    pub lm_head: usize,
    pub dspark: Option<usize>,
}

pub fn build_deepseek_v41_graph_spec(
    model_id: &str,
    config: &DeepSeekV41Config,
    has_dspark: bool,
) -> (ModelGraphSpec, DeepSeekV41GraphNodeIds) {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();

    let embed_id = 0usize;
    nodes.push(GraphNode {
        id: embed_id,
        label: "embed".into(),
        stage: "embedding".into(),
        layer_idx: None,
        layer_type: "embedding".into(),
        num_experts: None,
        top_k: None,
    });

    let mut prev = embed_id;
    let mut layer_ids = Vec::with_capacity(config.n_layers);
    for i in 0..config.n_layers {
        let id = nodes.len();
        let ratio = config.compress_ratios.get(i).copied().unwrap_or(0);
        let has_engram = config.engram_layer_ids.contains(&i);
        let kind = match (ratio > 0, has_engram) {
            (true, true) => "csa2_engram_mhc_moe",
            (true, false) => "csa2_mhc_moe",
            (false, true) => "swa_engram_mhc_moe",
            (false, false) => "swa_mhc_moe",
        };
        nodes.push(GraphNode {
            id,
            label: format!("layer_{i}"),
            stage: "decoder".into(),
            layer_idx: Some(i),
            layer_type: kind.into(),
            num_experts: Some(config.n_routed_experts),
            top_k: Some(config.n_activated_experts),
        });
        edges.push(GraphEdge {
            from: prev,
            to: id,
            label: None,
        });
        layer_ids.push(id);
        prev = id;
    }

    let norm_id = nodes.len();
    nodes.push(GraphNode {
        id: norm_id,
        label: "final_norm".into(),
        stage: "head".into(),
        layer_idx: None,
        layer_type: "rmsnorm".into(),
        num_experts: None,
        top_k: None,
    });
    edges.push(GraphEdge {
        from: prev,
        to: norm_id,
        label: None,
    });

    let head_id = nodes.len();
    nodes.push(GraphNode {
        id: head_id,
        label: "lm_head".into(),
        stage: "head".into(),
        layer_idx: None,
        layer_type: "linear".into(),
        num_experts: None,
        top_k: None,
    });
    edges.push(GraphEdge {
        from: norm_id,
        to: head_id,
        label: None,
    });

    let dspark_id = if has_dspark {
        let did = nodes.len();
        let (ds_e, ds_k) = config.get_moe_config(config.n_layers);
        nodes.push(GraphNode {
            id: did,
            label: "dspark_drafter".into(),
            stage: "speculative".into(),
            layer_idx: None,
            layer_type: "dspark_bidirectional".into(),
            num_experts: Some(ds_e),
            top_k: Some(ds_k),
        });
        edges.push(GraphEdge {
            from: head_id,
            to: did,
            label: Some("taps".into()),
        });
        Some(did)
    } else {
        None
    };

    let spec = ModelGraphSpec {
        model_id: model_id.to_string(),
        arch: ArchitectureId::DeepSeekV41Flash.as_str().into(),
        nodes,
        edges,
    };
    let ids = DeepSeekV41GraphNodeIds {
        embed: embed_id,
        layers: layer_ids,
        final_norm: norm_id,
        lm_head: head_id,
        dspark: dspark_id,
    };
    (spec, ids)
}

// ============================================================================
// 8. `DeepSeekV41FlashModel` + Checkpoint Loader + `LlmModel: Send`
// ============================================================================

/// Complete pure-Rust `DeepSeek-V4.1 Flash` engine implementing [`LlmModel`].
pub struct DeepSeekV41FlashModel {
    pub model_id: String,
    pub config: DeepSeekV41Config,
    pub embed: MaybeQuantizedEmbedding,
    pub layers: Vec<DeepSeekV41Block>,
    pub norm_weight: MlxArray,
    pub head: MaybeQuantizedLinear,
    pub engram_hasher: Option<DeepSeekEngramHasher>,
    pub dspark: Option<DeepSeekV41DSparkDrafter>,
    pub graph_spec: ModelGraphSpec,
    pub graph_ids: DeepSeekV41GraphNodeIds,
    pub chat_adapter: Arc<DeepSeekV41ChatAdapter>,
}

fn detect_weight_prefix(loader: &SafetensorsLoader) -> &'static str {
    if loader.contains("language_model.embed.weight")
        || loader.contains("language_model.embed_tokens.weight")
    {
        "language_model."
    } else if loader.contains("model.embed.weight") || loader.contains("model.embed_tokens.weight") {
        "model."
    } else {
        ""
    }
}

#[allow(clippy::too_many_arguments)]
fn load_moe_from_loader(
    loader: &SafetensorsLoader,
    ffn_prefix: &str,
    n_routed_experts: usize,
    n_activated_experts: usize,
    score_func: &str,
    gate_temp: f32,
    norm_topk_prob: bool,
    route_scale: f32,
    swiglu_limit: f32,
) -> Result<DeepSeekV41MoE, MlxError> {
    let gate_weight = loader.load_tensor(&format!("{ffn_prefix}.gate.weight"))?;
    let gate_bias = loader
        .load_tensor_opt(&format!("{ffn_prefix}.gate.bias"))?
        .unwrap_or(MlxArray::zeros(&[n_routed_experts as i32], Dtype::Float32)?);
    let bias_vl = loader.load_tensor_opt(&format!("{ffn_prefix}.gate.bias_vl"))?;
    let gate = DeepSeekV41Gate {
        weight: gate_weight,
        bias: gate_bias,
        bias_vl,
        n_activated_experts,
        score_func: score_func.to_string(),
        gate_temp,
        norm_topk_prob,
        route_scale,
    };

    // Shared expert (`shared_experts.{w1,w3,w2}` or `{gate_proj,up_proj,down_proj}`)
    let sh_prefix = format!("{ffn_prefix}.shared_experts");
    let sh_w1_key = if loader.has_linear(&format!("{sh_prefix}.w1")) {
        format!("{sh_prefix}.w1")
    } else {
        format!("{sh_prefix}.gate_proj")
    };
    let sh_w3_key = if loader.has_linear(&format!("{sh_prefix}.w3")) {
        format!("{sh_prefix}.w3")
    } else {
        format!("{sh_prefix}.up_proj")
    };
    let sh_w2_key = if loader.has_linear(&format!("{sh_prefix}.w2")) {
        format!("{sh_prefix}.w2")
    } else {
        format!("{sh_prefix}.down_proj")
    };
    let sh_w1 = loader.load_linear(&sh_w1_key)?;
    let sh_w3 = loader.load_linear(&sh_w3_key)?;
    let sh_w2 = loader.load_linear(&sh_w2_key)?;

    // Routed experts: TrellisExperts (`oQh v2`) or SwitchLinear (`w1/w3/w2`)
    let exp_prefix = format!("{ffn_prefix}.experts");
    let experts = if loader.has_trellis_experts(&exp_prefix) {
        let act = if swiglu_limit > 0.0 {
            TrellisActivation::ClampedSiLU { limit: swiglu_limit }
        } else {
            TrellisActivation::SiLU
        };
        let trellis = loader.load_trellis_experts(&exp_prefix, act)?;
        let folded = if let (
            MaybeQuantizedLinear::Trellis(tw1),
            MaybeQuantizedLinear::Trellis(tw3),
            MaybeQuantizedLinear::Trellis(tw2),
        ) = (&sh_w1, &sh_w3, &sh_w2)
        {
            trellis.fold_ungated_shared(tw1, tw3, tw2, n_activated_experts as i32)?
        } else {
            None
        };
        DeepSeekV41RoutedExperts::Trellis {
            experts: trellis,
            folded,
        }
    } else {
        let w1_key = format!("{exp_prefix}.w1");
        let w3_key = format!("{exp_prefix}.w3");
        let w2_key = format!("{exp_prefix}.w2");
        let w1 = loader.load_switch_linear(&w1_key)?;
        let w3 = loader.load_switch_linear(&w3_key)?;
        let w2 = loader.load_switch_linear(&w2_key)?;
        DeepSeekV41RoutedExperts::Switch {
            w1,
            w3,
            w2,
            swiglu_limit,
        }
    };

    let shared_experts = DeepSeekV41SharedExpert {
        w1: sh_w1,
        w3: sh_w3,
        w2: sh_w2,
        swiglu_limit,
    };

    Ok(DeepSeekV41MoE {
        gate,
        experts,
        shared_experts,
    })
}

fn find_shard_for_key(loader: &SafetensorsLoader, key: &str) -> Option<PathBuf> {
    let meta = loader.tensor_meta(key)?;
    loader
        .shard_files()
        .get(meta.shard_idx)
        .map(|p| p.to_path_buf())
}

fn load_tensor_from_safetensors_file(path: &Path, key: &str) -> Result<MlxArray, MlxError> {
    let file = File::open(path)?;
    // SAFETY: Read-only mmap of immutable safetensors shard file.
    let mmap = unsafe { Mmap::map(&file)? };
    let (header_len, meta) = SafeTensors::read_metadata(&mmap).map_err(|e| {
        MlxError::Safetensors(format!(
            "failed to read safetensors metadata {}: {e}",
            path.display()
        ))
    })?;
    let data_base = 8 + header_len;
    let info = meta.tensors().get(key).cloned().ok_or_else(|| {
        MlxError::Safetensors(format!("tensor '{key}' missing in {}", path.display()))
    })?;
    let dtype = Dtype::from_safetensors(info.dtype)?;
    let shape: Vec<i32> = info.shape.iter().map(|&d| d as i32).collect();
    let raw = &mmap[data_base + info.data_offsets.0..data_base + info.data_offsets.1];
    MlxArray::from_raw_bytes(raw, &shape, dtype)
}

fn lookup_engram_manifest<'a>(
    config: &'a DeepSeekV41Config,
    layer_idx: usize,
    embed_prefix: &str,
) -> Option<&'a DeepSeekEngramTableManifest> {
    if let Some(m) = config.engram_tables.get(embed_prefix) {
        return Some(m);
    }
    let candidates = [
        format!("language_model.layers.{layer_idx}.engram.embed"),
        format!("model.layers.{layer_idx}.engram.embed"),
        format!("layers.{layer_idx}.engram.embed"),
        format!("{layer_idx}"),
    ];
    for c in &candidates {
        if let Some(m) = config.engram_tables.get(c) {
            return Some(m);
        }
    }
    let suffix = format!(".layers.{layer_idx}.engram.embed");
    config
        .engram_tables
        .iter()
        .find(|(k, _)| k.ends_with(&suffix))
        .map(|(_, v)| v)
}

struct ResolvedEngramQuantSpec {
    scales_path: PathBuf,
    scales_key: String,
    biases: Option<(PathBuf, String)>,
    global_scale: Option<(PathBuf, String)>,
    bits: i32,
    group_size: i32,
    mode: QuantMode,
}

struct ResolvedEngramTableSpec {
    weight_path: PathBuf,
    weight_key: String,
    quant: Option<ResolvedEngramQuantSpec>,
}

fn deduce_exact_engram_bits_gs(
    weight_cols: usize,
    weight_elem_bits: usize,
    scales_cols: usize,
    head_dim: usize,
    mode: QuantMode,
    manifest_bits: Option<i32>,
    manifest_gs: Option<i32>,
) -> (i32, i32) {
    let gs = manifest_gs.unwrap_or_else(|| {
        if head_dim > 0 && scales_cols > 0 && head_dim.is_multiple_of(scales_cols) {
            (head_dim / scales_cols) as i32
        } else {
            match mode {
                QuantMode::Nvfp4 => 16,
                QuantMode::Mxfp4 | QuantMode::Mxfp8 => 32,
                QuantMode::Affine => 32,
            }
        }
    });
    let bits = manifest_bits.unwrap_or_else(|| {
        let total_bits = weight_cols.saturating_mul(weight_elem_bits);
        if head_dim > 0 && total_bits.is_multiple_of(head_dim) {
            (total_bits / head_dim) as i32
        } else {
            match mode {
                QuantMode::Nvfp4 | QuantMode::Mxfp4 => 4,
                QuantMode::Mxfp8 | QuantMode::Affine => 8,
            }
        }
    });
    (bits, gs)
}

fn resolve_engram_table_spec(
    model_dir: &Path,
    loader: &SafetensorsLoader,
    config: &DeepSeekV41Config,
    layer_idx: usize,
    embed_prefix: &str,
) -> Result<ResolvedEngramTableSpec, MlxError> {
    if let Some(m) = lookup_engram_manifest(config, layer_idx, embed_prefix) {
        let weight_path = model_dir.join(&m.weight_file);
        let quant = if let Some(ref sk) = m.scale_key {
            let scales_path = model_dir.join(m.scale_file.as_deref().unwrap_or(&m.weight_file));
            let biases = m.bias_key.as_ref().map(|bk| {
                let bf = m
                    .bias_file
                    .as_deref()
                    .or(m.scale_file.as_deref())
                    .unwrap_or(&m.weight_file);
                (model_dir.join(bf), bk.clone())
            });
            let global_scale = m.global_scale_key.as_ref().map(|gk| {
                let gf = m
                    .global_scale_file
                    .as_deref()
                    .or(m.scale_file.as_deref())
                    .unwrap_or(&m.weight_file);
                (model_dir.join(gf), gk.clone())
            });
            let mode = m.mode.unwrap_or_else(|| {
                if biases.is_some() {
                    QuantMode::Affine
                } else if global_scale.is_some()
                    || (m.bits == Some(4) && m.group_size == Some(16))
                {
                    QuantMode::Nvfp4
                } else if m.bits == Some(4) && m.group_size == Some(32) {
                    QuantMode::Mxfp4
                } else {
                    QuantMode::Mxfp8
                }
            });
            let (bits, group_size) = if let (Some(b), Some(gs)) = (m.bits, m.group_size) {
                (b, gs)
            } else {
                let wm = SsdEngramShardMeta::open(&weight_path, &m.weight_key)?;
                let sm = SsdEngramShardMeta::open(&scales_path, sk)?;
                deduce_exact_engram_bits_gs(
                    wm.cols,
                    wm.dtype.item_size() * 8,
                    sm.cols,
                    config.engram_head_dim,
                    mode,
                    m.bits,
                    m.group_size,
                )
            };
            Some(ResolvedEngramQuantSpec {
                scales_path,
                scales_key: sk.clone(),
                biases,
                global_scale,
                bits,
                group_size,
                mode,
            })
        } else {
            None
        };
        return Ok(ResolvedEngramTableSpec {
            weight_path,
            weight_key: m.weight_key.clone(),
            quant,
        });
    }

    // No manifest entry: probe exact per-table metadata via `loader.inspect_linear` (never
    // relying on global quantization defaults or blind GS64 heuristics).
    let weight_key = format!("{embed_prefix}.weight");
    let weight_path = find_shard_for_key(loader, &weight_key).ok_or_else(|| {
        MlxError::Safetensors(format!("Engram weight tensor '{weight_key}' not found"))
    })?;
    match loader.inspect_linear(embed_prefix)? {
        LinearWeightKind::Quantized {
            mut bits,
            mut group_size,
            mode,
            packed_shape,
            scales_shape,
            has_biases,
            has_global_scale,
            ..
        } => {
            let scales_key = format!("{embed_prefix}.scales");
            let scales_path = find_shard_for_key(loader, &scales_key).ok_or_else(|| {
                MlxError::Safetensors(format!("Engram scales tensor '{scales_key}' not found"))
            })?;
            // Cross-check against known `engram_head_dim` so unconfigured affine tables
            // (e.g. 4-bit GS32 vs 2-bit GS64) always resolve their unique exact `(bits, group_size)`.
            let s_cols = scales_shape.last().copied().unwrap_or(0) as usize;
            let w_cols = packed_shape.last().copied().unwrap_or(0) as usize;
            let w_elem_bits = loader
                .tensor_meta(&weight_key)
                .map(|m| m.dtype.item_size() * 8)
                .unwrap_or(32);
            if config.engram_head_dim > 0
                && s_cols > 0
                && config.engram_head_dim.is_multiple_of(s_cols)
            {
                let exact_gs = (config.engram_head_dim / s_cols) as i32;
                let total_bits = w_cols.saturating_mul(w_elem_bits);
                if group_size != exact_gs && total_bits.is_multiple_of(config.engram_head_dim) {
                    group_size = exact_gs;
                    bits = (total_bits / config.engram_head_dim) as i32;
                }
            }
            let biases = if has_biases {
                let bk = format!("{embed_prefix}.biases");
                find_shard_for_key(loader, &bk).map(|p| (p, bk))
            } else {
                None
            };
            let global_scale = if mode == QuantMode::Nvfp4 && has_global_scale {
                let gk = format!("{embed_prefix}.global_scale");
                find_shard_for_key(loader, &gk).map(|p| (p, gk))
            } else {
                None
            };
            Ok(ResolvedEngramTableSpec {
                weight_path,
                weight_key,
                quant: Some(ResolvedEngramQuantSpec {
                    scales_path,
                    scales_key,
                    biases,
                    global_scale,
                    bits,
                    group_size,
                    mode,
                }),
            })
        }
        LinearWeightKind::Dense { .. } => Ok(ResolvedEngramTableSpec {
            weight_path,
            weight_key,
            quant: None,
        }),
        other => Err(MlxError::InvalidArg(format!(
            "unsupported Engram table carrier at '{embed_prefix}': {other:?}"
        ))),
    }
}

fn load_engram_table(
    model_dir: &Path,
    loader: &SafetensorsLoader,
    config: &DeepSeekV41Config,
    layer_idx: usize,
    embed_prefix: &str,
    ple_mode: ResolvedPleMode,
) -> Result<DeepSeekEngramTable, MlxError> {
    let spec = resolve_engram_table_spec(model_dir, loader, config, layer_idx, embed_prefix)?;
    if ple_mode == ResolvedPleMode::Ssd {
        if let Some(q) = spec.quant {
            let global_scale = match &q.global_scale {
                Some((gp, gk)) => Some(load_tensor_from_safetensors_file(gp, gk)?),
                None => None,
            };
            Ok(DeepSeekEngramTable::SsdStreaming(
                DeepSeekSsdEngramTable::open_quantized_with_global_scale(
                    &spec.weight_path,
                    &spec.weight_key,
                    &q.scales_path,
                    &q.scales_key,
                    q.biases.as_ref().map(|(p, k)| (p.as_path(), k.as_str())),
                    global_scale,
                    q.bits,
                    q.group_size,
                    q.mode,
                    config.engram_head_dim,
                    DEEPSEEK_ENGRAM_SSD_CACHE_MAX_BYTES,
                )?,
            ))
        } else {
            Ok(DeepSeekEngramTable::SsdStreaming(
                DeepSeekSsdEngramTable::open_dense(
                    &spec.weight_path,
                    &spec.weight_key,
                    config.engram_head_dim,
                    DEEPSEEK_ENGRAM_SSD_CACHE_MAX_BYTES,
                )?,
            ))
        }
    } else {
        let w = load_tensor_from_safetensors_file(&spec.weight_path, &spec.weight_key)?;
        let embed = if let Some(q) = spec.quant {
            let s = load_tensor_from_safetensors_file(&q.scales_path, &q.scales_key)?;
            let b = match &q.biases {
                Some((bp, bk)) => Some(load_tensor_from_safetensors_file(bp, bk)?),
                None => None,
            };
            let gs = match &q.global_scale {
                Some((gp, gk)) => Some(load_tensor_from_safetensors_file(gp, gk)?),
                None => None,
            };
            MaybeQuantizedEmbedding::Quantized(QuantizedEmbedding::from_parts_with_global_scale(
                w,
                s,
                b,
                gs,
                q.group_size,
                q.bits,
                q.mode,
            ))
        } else {
            MaybeQuantizedEmbedding::Dense(Embedding::from_weight(w))
        };
        Ok(DeepSeekEngramTable::InRam {
            embed,
            head_dim: config.engram_head_dim,
        })
    }
}

impl DeepSeekV41FlashModel {
    /// Constructs a model from pre-built components (for synthetic TDD tests and custom builders).
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        model_id: impl Into<String>,
        config: DeepSeekV41Config,
        embed: MaybeQuantizedEmbedding,
        layers: Vec<DeepSeekV41Block>,
        norm_weight: MlxArray,
        head: MaybeQuantizedLinear,
        engram_hasher: Option<DeepSeekEngramHasher>,
        dspark: Option<DeepSeekV41DSparkDrafter>,
    ) -> Result<Self, MlxError> {
        config.validate(0)?;
        let model_id = model_id.into();
        let (graph_spec, graph_ids) =
            build_deepseek_v41_graph_spec(&model_id, &config, dspark.is_some());
        let chat_adapter = Arc::new(DeepSeekV41ChatAdapter::new(
            config.eos_token_ids.clone(),
            Some(config.image_token_id),
        ));
        Ok(Self {
            model_id,
            config,
            embed,
            layers,
            norm_weight,
            head,
            engram_hasher,
            dspark,
            graph_spec,
            graph_ids,
            chat_adapter,
        })
    }

    /// Loads a quantized single-machine `DeepSeek-V4.1 Flash` checkpoint directory.
    ///
    /// Enforces the hard single-machine Flash size gate before opening shards or allocating RAM.
    pub fn load_from_dir(
        model_id: impl Into<String>,
        model_dir: &Path,
        ple_mode: ResolvedPleMode,
        enable_dspark: bool,
    ) -> Result<Self, MlxError> {
        let config = DeepSeekV41Config::from_model_dir(model_dir, 0)?;
        let loader = SafetensorsLoader::open(model_dir)?;
        let prefix = detect_weight_prefix(&loader);

        let embed_prefix = if loader.contains(&format!("{prefix}embed.weight")) {
            format!("{prefix}embed")
        } else {
            format!("{prefix}embed_tokens")
        };
        let embed = loader.load_embedding(&embed_prefix)?;
        let norm_weight = loader.load_tensor(&format!("{prefix}norm.weight"))?;
        let head_prefix = if loader.has_linear(&format!("{prefix}head")) {
            format!("{prefix}head")
        } else {
            format!("{prefix}lm_head")
        };
        let head = loader.load_linear(&head_prefix)?;

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let lp = format!("{prefix}layers.{i}");
            let ap = format!("{lp}.attn");
            let ratio = config.compress_ratios[i];
            let is_kv_source = config.kv_source_layers.contains(&i);
            let is_index_source = config.index_source_layers.contains(&i);

            let compressor = if is_kv_source {
                let cp = format!("{ap}.compressor");
                Some(DeepSeekV41Compressor {
                    wkv: loader.load_linear(&format!("{cp}.wkv"))?,
                    norm_weight: loader.load_tensor(&format!("{cp}.norm.weight"))?,
                    wgate: if ratio > 1 {
                        Some(loader.load_linear(&format!("{cp}.wgate"))?)
                    } else {
                        None
                    },
                    ratio,
                    norm_eps: config.norm_eps,
                })
            } else {
                None
            };

            let indexer = if is_index_source {
                let ip = format!("{ap}.indexer");
                Some(DeepSeekV41Indexer {
                    wq_b: loader.load_linear(&format!("{ip}.wq_b"))?,
                    weights_proj: loader.load_linear(&format!("{ip}.weights_proj"))?,
                    wk: if is_kv_source {
                        Some(loader.load_linear(&format!("{ip}.wk"))?)
                    } else {
                        None
                    },
                    k_norm_weight: if is_kv_source {
                        Some(loader.load_tensor(&format!("{ip}.k_norm.weight"))?)
                    } else {
                        None
                    },
                    layer_id: i,
                    is_kv_source,
                    index_n_heads: config.index_n_heads,
                    index_head_dim: config.index_head_dim,
                    index_topk: config.index_topk,
                    rope_head_dim: config.rope_head_dim,
                    rope_theta: config.rope_theta,
                    compress_rope_theta: config.compress_rope_theta,
                    original_seq_len: config.original_seq_len,
                    rope_factor: config.rope_factor,
                    beta_fast: config.beta_fast,
                    beta_slow: config.beta_slow,
                    norm_eps: config.norm_eps,
                    candidate_source_layer: config.candidate_source_layer,
                    candidate_topk_blocks: config.candidate_topk_blocks,
                    candidate_block_size: config.candidate_block_size,
                })
            } else {
                None
            };

            let attn = DeepSeekV41Attention {
                layer_id: i,
                attn_sink: loader
                    .load_tensor_opt(&format!("{ap}.attn_sink"))?
                    .unwrap_or(MlxArray::zeros(&[config.n_heads as i32], Dtype::Float32)?),
                wq_a: loader.load_linear(&format!("{ap}.wq_a"))?,
                q_norm_weight: loader.load_tensor(&format!("{ap}.q_norm.weight"))?,
                wq_b: loader.load_linear(&format!("{ap}.wq_b"))?,
                wkv: loader.load_linear(&format!("{ap}.wkv"))?,
                kv_norm_weight: loader.load_tensor(&format!("{ap}.kv_norm.weight"))?,
                wo_a: loader.load_linear(&format!("{ap}.wo_a"))?,
                wo_b: loader.load_linear(&format!("{ap}.wo_b"))?,
                compressor,
                indexer,
                n_heads: config.n_heads,
                head_dim: config.head_dim,
                rope_head_dim: config.rope_head_dim,
                o_groups: config.o_groups,
                o_lora_rank: config.o_lora_rank,
                window_size: config.window_size,
                ratio,
                is_kv_source,
                is_index_source,
                rope_theta: config.rope_theta,
                compress_rope_theta: config.compress_rope_theta,
                original_seq_len: config.original_seq_len,
                rope_factor: config.rope_factor,
                beta_fast: config.beta_fast,
                beta_slow: config.beta_slow,
                norm_eps: config.norm_eps,
            };

            let ffn = load_moe_from_loader(
                &loader,
                &format!("{lp}.ffn"),
                config.n_routed_experts,
                config.n_activated_experts,
                &config.score_func,
                config.gate_temp,
                config.norm_topk_prob,
                config.route_scale,
                config.swiglu_limit,
            )?;

            let engram = if config.engram_layer_ids.contains(&i) {
                let ep = format!("{lp}.engram");
                let embed_prefix = format!("{ep}.embed");
                let table =
                    load_engram_table(model_dir, &loader, &config, i, &embed_prefix, ple_mode)?;
                Some(DeepSeekEngramLayer {
                    table,
                    wkv: loader.load_linear(&format!("{ep}.wkv"))?,
                    q_weight: loader.load_tensor(&format!("{ep}.q_weight"))?,
                    k_weight: loader.load_tensor(&format!("{ep}.k_weight"))?,
                    hc_mult: config.hc_mult,
                    dim: config.dim,
                    norm_eps: config.norm_eps,
                })
            } else {
                None
            };

            layers.push(DeepSeekV41Block {
                layer_id: i,
                attn,
                ffn,
                attn_norm_weight: loader.load_tensor(&format!("{lp}.attn_norm.weight"))?,
                ffn_norm_weight: loader.load_tensor(&format!("{lp}.ffn_norm.weight"))?,
                hc_attn_fn: loader.load_tensor(&format!("{lp}.hc_attn_fn"))?,
                hc_attn_base: loader.load_tensor(&format!("{lp}.hc_attn_base"))?,
                hc_attn_scale: loader.load_tensor(&format!("{lp}.hc_attn_scale"))?,
                hc_ffn_fn: loader.load_tensor(&format!("{lp}.hc_ffn_fn"))?,
                hc_ffn_base: loader.load_tensor(&format!("{lp}.hc_ffn_base"))?,
                hc_ffn_scale: loader.load_tensor(&format!("{lp}.hc_ffn_scale"))?,
                engram,
                hc_mult: config.hc_mult,
                hc_sinkhorn_iters: config.hc_sinkhorn_iters,
                hc_eps: config.hc_eps,
                norm_eps: config.norm_eps,
            });
        }

        // Optional Engram tokenizer-derived compressed vocabulary map.
        let engram_hasher = if !config.engram_layer_ids.is_empty() {
            let tok = Qwen4Tokenizer::from_dir(model_dir).map_err(MlxError::Core)?;
            let (token_map, _) =
                build_deepseek_compressed_token_map(&tok).map_err(MlxError::Core)?;
            Some(DeepSeekEngramHasher::new(&config, token_map)?)
        } else {
            None
        };

        // Optional bidirectional DSpark stages (`{prefix}mtp.0..`).
        let dspark = if enable_dspark
            && let Some(ds_cfg) = config.dspark_config()
            && loader.has_linear(&format!("{prefix}mtp.0.attn.wq_a"))
        {
            Some(DeepSeekV41DSparkDrafter::load_from_loader(
                &loader,
                prefix,
                ds_cfg,
                load_moe_from_loader,
            )?)
        } else {
            None
        };

        let model_id_str = model_id.into();
        let (graph_spec, graph_ids) =
            build_deepseek_v41_graph_spec(&model_id_str, &config, dspark.is_some());
        let chat_adapter = Arc::new(DeepSeekV41ChatAdapter::from_config_and_dir(
            &config.eos_token_ids,
            Some(config.image_token_id),
            Some(model_dir),
        ));

        let model = Self {
            model_id: model_id_str,
            config,
            embed,
            layers,
            norm_weight,
            head,
            engram_hasher,
            dspark,
            graph_spec,
            graph_ids,
            chat_adapter,
        };

        // Evaluate all resident weights in one batched GPU submission.
        let mut refs = Vec::new();
        model.embed.collect_eval_arrays(&mut refs);
        for l in &model.layers {
            l.collect_eval_arrays(&mut refs);
        }
        refs.push(&model.norm_weight);
        model.head.collect_eval_arrays(&mut refs);
        if let Some(ds) = &model.dspark {
            ds.collect_eval_arrays(&mut refs);
        }
        eval(&refs)?;
        Ok(model)
    }

    /// Sets or replaces the Engram compressed token map at runtime (e.g. in tests).
    pub fn set_engram_token_map(&mut self, token_map: Vec<i64>) -> Result<(), MlxError> {
        if !self.config.engram_layer_ids.is_empty() {
            self.engram_hasher = Some(DeepSeekEngramHasher::new(&self.config, token_map)?);
        }
        Ok(())
    }

    /// Runs a full forward pass (prefill, single-step decode, or speculative verify) with
    /// optional `image_mask` (`true` at `<｜deepseek_image｜>` positions).
    pub fn forward_with_image_mask(
        &self,
        token_ids: &[u32],
        image_mask: Option<&[bool]>,
        cache: &mut DeepSeekV41Cache,
        is_speculative_verify: bool,
        logits_mode: LogitsMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError> {
        // Align with `mtp.py:69-74`: run speculative verification blocks under `VerifyRowExact`
        // so quantized projections produce identical per-token numerics to M=1 serial decode.
        if is_speculative_verify && current_qmm_dispatch_mode() == QmmDispatchMode::Normal {
            return with_qmm_dispatch_mode(QmmDispatchMode::VerifyRowExact, || {
                self.forward_with_image_mask_inner(
                    token_ids,
                    image_mask,
                    cache,
                    is_speculative_verify,
                    logits_mode,
                    trace,
                )
            });
        }
        self.forward_with_image_mask_inner(
            token_ids,
            image_mask,
            cache,
            is_speculative_verify,
            logits_mode,
            trace,
        )
    }

    fn forward_with_image_mask_inner(
        &self,
        token_ids: &[u32],
        image_mask: Option<&[bool]>,
        cache: &mut DeepSeekV41Cache,
        is_speculative_verify: bool,
        logits_mode: LogitsMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err(MlxError::InvalidArg(
                "DeepSeekV41FlashModel forward requires non-empty token_ids".into(),
            ));
        }
        if cache.layers.len() != self.layers.len() {
            return Err(MlxError::InvalidArg(format!(
                "DeepSeekV41Cache layer count {} != model layers {}",
                cache.layers.len(),
                self.layers.len()
            )));
        }
        let start = cache.token_pos();
        if cache.layers.iter().any(|l| l.offset != start) {
            return Err(MlxError::InvalidArg(
                "DeepSeekV41Cache layer offsets diverged".into(),
            ));
        }

        let prev_history = cache.engram_history.clone();
        let (engram_hashes, next_history) = if !self.config.engram_layer_ids.is_empty() {
            let hasher = self.engram_hasher.as_ref().ok_or_else(|| {
                MlxError::InvalidArg(
                    "DeepSeek-V4.1 Engram layers enabled but Engram token map is not initialized"
                        .into(),
                )
            })?;
            let (h_ids, n_hist) =
                hasher.hash_sequence(token_ids, Some(&cache.engram_history), image_mask)?;
            (Some(h_ids), Some(n_hist))
        } else {
            (None, None)
        };

        let image_mask_arr = match image_mask {
            Some(m) => Some(MlxArray::from_slice_bool(m, &[1, seq_len as i32])?),
            None => None,
        };

        // 1. Token embedding + mHC stream expansion (`h: [1, L, hc_mult, D]`, `pre: [1, L, hc_mult]`).
        let ids_i32: Vec<i32> = token_ids.iter().map(|&t| t as i32).collect();
        let ids_arr = MlxArray::from_slice_i32(&ids_i32, &[1, seq_len as i32])?;
        let emb = self.embed.forward(&ids_arr)?; // [1, L, D]
        if let Some(t) = trace {
            t.inc_node(self.graph_ids.embed);
        }

        let hc_mult = self.config.hc_mult as i32;
        let mut h = ops::repeat_axis(&emb.expand_dims(-2)?, hc_mult, -2)?;
        let mut pre_init = vec![0.0f32; self.config.hc_mult];
        pre_init[0] = 1.0;
        let mut pre = ops::broadcast_to(
            &MlxArray::from_slice_f32(&pre_init, &[1, 1, hc_mult])?,
            &[1, seq_len as i32, hc_mult],
        )?;

        let mut verify_states: Option<Vec<DeepSeekV41LayerVerifyState>> = is_speculative_verify
            .then(|| vec![DeepSeekV41LayerVerifyState::default(); self.layers.len()]);
        let mut shared = DeepSeekV41SharedAttnState::default();
        let capture_experts = trace.is_some_and(TraceRegistry::expert_tracing_enabled);
        let mut expert_indices = Vec::new();
        let mut captured_taps: HashMap<usize, MlxArray> = HashMap::new();

        for (i, layer) in self.layers.iter().enumerate() {
            if let (Some(eng), Some(all_hashes)) = (&layer.engram, &engram_hashes) {
                let eng_idx = self
                    .config
                    .engram_layer_ids
                    .iter()
                    .position(|&lid| lid == i)
                    .unwrap();
                let layer_ids: Vec<Vec<i64>> =
                    all_hashes.iter().map(|step| step[eng_idx].clone()).collect();
                h = eng.forward(&h, &layer_ids, image_mask)?;
            }

            // Capture DSpark target-layer hidden state: `mean(h, axis=2)` (`language.py:1667-1672`).
            if self.config.dspark_target_layer_ids.contains(&i) {
                let mean_h = ops::mean_axis(&h, 2, false)?;
                captured_taps.insert(i, mean_h);
            }

            let v_mut = verify_states.as_mut().map(|vs| &mut vs[i]);
            let (next_h, next_pre, exp_opt) = layer.forward(
                &h,
                &pre,
                &mut cache.layers[i],
                &mut shared,
                start,
                image_mask_arr.as_ref(),
                v_mut,
                capture_experts,
            )?;
            h = next_h;
            pre = next_pre;
            cache.layers[i].offset = start + seq_len;

            if let Some(t) = trace {
                t.inc_node(self.graph_ids.layers[i]);
            }
            if let Some(exp) = exp_opt {
                expert_indices.push((self.graph_ids.layers[i], exp));
            }
        }

        if let Some(n_hist) = next_history {
            cache.engram_history = n_hist;
        }
        if let Some(vstates) = verify_states {
            cache.verify_stash = Some(DeepSeekV41VerifyStash {
                before: start,
                input_ids: token_ids.to_vec(),
                image_mask: image_mask.map(|m| m.to_vec()),
                prev_engram_history: prev_history,
                layer_states: vstates,
            });
        } else {
            cache.verify_stash = None;
        }

        // Final mHC contraction + RMSNorm (`language.py:1240-1243`).
        let final_hidden = rms_norm_v41(&hc_pre_v41(&h, &pre)?, &self.norm_weight, self.config.norm_eps)?;
        if let Some(t) = trace {
            t.inc_node(self.graph_ids.final_norm);
        }

        let logits = match logits_mode {
            LogitsMode::Skip => MlxArray::zeros(
                &[1, 0, self.config.vocab_size as i32],
                final_hidden.dtype(),
            )?,
            LogitsMode::LastTokenOnly => {
                let last = final_hidden.slice_axis(1, (seq_len - 1) as i32, seq_len as i32)?;
                if let Some(t) = trace {
                    t.inc_node(self.graph_ids.lm_head);
                }
                linear_forward_v41(&self.head, &last)?
            }
            LogitsMode::AllTokens => {
                if let Some(t) = trace {
                    t.inc_node(self.graph_ids.lm_head);
                }
                linear_forward_v41(&self.head, &final_hidden)?
            }
        };

        let mut hidden_taps = Vec::with_capacity(self.config.dspark_target_layer_ids.len() + 1);
        for &tid in &self.config.dspark_target_layer_ids {
            if let Some(t) = captured_taps.remove(&tid) {
                hidden_taps.push(HiddenTap {
                    kind: HiddenTapKind::NextLayerMix,
                    source_index: Some(tid),
                    tensor: t,
                });
            }
        }
        hidden_taps.push(HiddenTap {
            kind: HiddenTapKind::PostFinalNorm,
            source_index: None,
            tensor: final_hidden,
        });

        Ok(LlmForwardOutput {
            logits,
            hidden_taps,
            expert_indices,
        })
    }
}

impl LlmModel for DeepSeekV41FlashModel {
    fn info(&self) -> LlmModelInfo {
        LlmModelInfo {
            model_id: self.model_id.clone(),
            arch: ArchitectureId::DeepSeekV41Flash,
            vocab_size: self.config.vocab_size,
            hidden_size: self.config.dim,
            num_hidden_layers: self.config.n_layers,
            max_position_embeddings: self.config.max_seq_len,
            has_vision: false,
            has_speculative_drafter: self.dspark.is_some(),
            has_rotating_window_cache: true,
            has_independent_ring_pointers: false,
        }
    }

    fn graph_spec(&self) -> &ModelGraphSpec {
        &self.graph_spec
    }

    fn chat_adapter(&self) -> Arc<dyn ModelChatAdapter> {
        self.chat_adapter.clone()
    }

    fn speculative_capability(&self) -> SpeculativeCapability {
        if self.dspark.is_some() {
            SpeculativeCapability::DSpark
        } else {
            SpeculativeCapability::None
        }
    }

    fn supports_context_copy(&self) -> bool {
        true
    }

    fn supported_hidden_taps(&self) -> &[HiddenTapKind] {
        &[HiddenTapKind::NextLayerMix, HiddenTapKind::PostFinalNorm]
    }

    fn make_llm_cache(&self, params: &LlmEffectiveParams) -> Box<dyn LlmCache> {
        let mut cache = DeepSeekV41Cache::new(&self.config);
        cache.set_max_context(params.max_context);
        Box::new(cache)
    }

    fn forward_tokens_mode(
        &self,
        token_ids: &[u32],
        cache: &mut dyn LlmCache,
        is_speculative_verify: bool,
        logits_mode: LogitsMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError> {
        let dcache = cache
            .as_any_mut()
            .downcast_mut::<DeepSeekV41Cache>()
            .ok_or_else(|| MlxError::InvalidArg("expected DeepSeekV41Cache".into()))?;
        self.forward_with_image_mask(
            token_ids,
            None,
            dcache,
            is_speculative_verify,
            logits_mode,
            trace,
        )
    }

    fn rollback_cache(
        &self,
        cache: &mut dyn LlmCache,
        accepted: usize,
        num_drafts: usize,
    ) -> Result<(), MlxError> {
        let dcache = cache
            .as_any_mut()
            .downcast_mut::<DeepSeekV41Cache>()
            .ok_or_else(|| MlxError::InvalidArg("expected DeepSeekV41Cache".into()))?;
        dcache.rollback_speculative(accepted, num_drafts, self.engram_hasher.as_ref())
    }

    fn speculative_max_draft_tokens(&self) -> usize {
        self.dspark
            .as_ref()
            .map(|d| d.config.dspark_block_size)
            .unwrap_or(0)
    }

    fn make_speculative_state(
        &self,
        params: &LlmEffectiveParams,
    ) -> Option<Box<dyn SpeculativeDraftState>> {
        if !(params.mtp_enabled || params.dflash_enabled) {
            return None;
        }
        self.dspark
            .as_ref()
            .map(|d| Box::new(d.make_state()) as Box<dyn SpeculativeDraftState>)
    }

    fn observe_speculative_taps(
        &self,
        taps: &[HiddenTap],
        _token_ids: &[u32],
        committed_count: usize,
        state: &mut dyn SpeculativeDraftState,
    ) -> Result<(), MlxError> {
        let Some(drafter) = &self.dspark else {
            return Ok(());
        };
        let Some(st) = state.as_any_mut().downcast_mut::<DeepSeekV41DSparkState>() else {
            return Ok(());
        };
        if committed_count == 0 {
            return Ok(());
        }
        let mut ordered = Vec::with_capacity(drafter.config.dspark_target_layer_ids.len());
        for &tid in &drafter.config.dspark_target_layer_ids {
            let Some(tap) = taps
                .iter()
                .find(|t| t.kind == HiddenTapKind::NextLayerMix && t.source_index == Some(tid))
            else {
                return Err(MlxError::InvalidArg(format!(
                    "DeepSeek-V4.1 DSpark missing target layer tap {tid}"
                )));
            };
            let take = (committed_count as i32).min(tap.tensor.dim(1));
            ordered.push(tap.tensor.slice_axis(1, 0, take)?);
        }
        let refs: Vec<&MlxArray> = ordered.iter().collect();
        let main_hidden = if refs.len() == 1 {
            ordered.pop().unwrap()
        } else {
            ops::concatenate(&refs, -1)?
        };
        drafter.append_context_taps(&main_hidden, st, None)
    }

    fn propose_speculative_drafts(
        &self,
        anchor_tok: u32,
        max_drafts: usize,
        history_gpu: Option<&MlxArray>,
        sampling: &GpuSamplingConfig,
        rng_keys: &[MlxArray],
        state: &mut dyn SpeculativeDraftState,
    ) -> Result<GenericDraftOutput, MlxError> {
        let drafter = self.dspark.as_ref().ok_or_else(|| {
            MlxError::Core(CoreError::UnsupportedCapability(
                "DeepSeekV41FlashModel has no DSpark drafter".into(),
            ))
        })?;
        let st = state
            .as_any_mut()
            .downcast_mut::<DeepSeekV41DSparkState>()
            .ok_or_else(|| MlxError::InvalidArg("expected DeepSeekV41DSparkState".into()))?;
        let (out, _conf) = drafter.propose_drafts(
            anchor_tok,
            max_drafts,
            &self.embed,
            &self.head,
            history_gpu,
            sampling,
            rng_keys,
            st,
        )?;
        Ok(out)
    }

    fn ple_prefetch_stats(&self) -> Vec<(usize, u64, u64)> {
        let mut stats = Vec::new();
        for layer in &self.layers {
            if let Some(eng) = &layer.engram
                && let Some((hits, misses, _bytes)) = eng.table.ssd_stats()
            {
                stats.push((layer.layer_id, hits, misses));
            }
        }
        stats
    }
}

/// Helper constructor creating a small dense [`MaybeQuantizedLinear`] from an owned weight matrix.
pub fn dense_linear(weight: MlxArray) -> MaybeQuantizedLinear {
    MaybeQuantizedLinear::Dense(Linear::from_weights(weight, None))
}

/// Helper constructor creating a [`MaybeQuantizedEmbedding`] from an owned dense table.
pub fn dense_embedding(weight: MlxArray) -> MaybeQuantizedEmbedding {
    MaybeQuantizedEmbedding::Dense(Embedding::from_weight(weight))
}

/// Helper constructor creating a [`MaybeQuantizedEmbedding`] from a quantized table.
pub fn quantized_embedding(
    weight: MlxArray,
    scales: MlxArray,
    biases: Option<MlxArray>,
    group_size: i32,
    bits: i32,
    mode: QuantMode,
) -> MaybeQuantizedEmbedding {
    MaybeQuantizedEmbedding::Quantized(QuantizedEmbedding::from_parts(
        weight, scales, biases, group_size, bits, mode,
    ))
}

/// Helper constructor creating a quantized [`MaybeQuantizedLinear`].
pub fn quantized_linear(
    weight: MlxArray,
    scales: MlxArray,
    biases: Option<MlxArray>,
    group_size: i32,
    bits: i32,
    mode: QuantMode,
) -> MaybeQuantizedLinear {
    MaybeQuantizedLinear::Quantized(QuantizedLinear::from_parts(
        weight, scales, biases, None, group_size, bits, mode,
    ))
}
