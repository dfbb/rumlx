//! Unified `Gemma 4` (`gemma4` / `gemma4_unified`) pure-Rust MLX engine (`Gemma4Model`).
//!
//! Supports all Gemma 4 variants:
//! - Dense E2B / E4B (`num_kv_shared_layers > 0`, `hidden_size_per_layer_input > 0`,
//!   `use_double_wide_mlp = true`, donor KV sharing from last non-shared sliding/full layers)
//! - Dense 31B (`num_kv_shared_layers == 0`, `attention_k_eq_v = true`, `hidden_size_per_layer_input == 0`)
//! - Sparse MoE 26B-A4B (`enable_moe_block = true`, 128E/8A, `num_kv_shared_layers == 0`,
//!   parallel dense MLP + routed GeGLU experts, fused Metal 3.2 `gemma4_moe_decode` router & combine)
//! - Optional stateless 4-layer `Gemma4AssistantDrafter` (`language_model.mtp.*`,
//!   `SpeculativeCapability::StatelessAssistant`, consuming `HiddenTapKind::PostFinalNorm` with
//!   constant query position `valid_len - 1` and exact logical-time rotating ring rollback!)
//! - Optional vision (`vision_tower.*`) and audio (`audio_tower.*`, exact `gemma4_audio.py`
//!   placeholder arithmetic & compact padding removal) encoder interfaces.
//!
//! Aligned verbatim with first-party references:
//! - `3rd/mlx-audio/mlx_audio/lm/models/gemma4_text.py`
//! - `3rd/omlx/omlx/patches/gemma4_moe_decode.py`
//! - `3rd/omlx/omlx/patches/mlx_vlm_mtp/gemma4_vlm_runtime.py`
//! - `3rd/omlx/omlx/patches/gemma4_audio.py`

use std::any::Any;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use rumlx_core::{
    ArchitectureId, CoreError, GraphEdge, GraphNode, ModelGraphSpec, TraceRegistry,
};
use rumlx_mlx::kernels::GpuSamplingConfig;
use rumlx_mlx::metallib::metal_is_available;
use rumlx_mlx::nn::{
    KvCache, MaybeQuantizedEmbedding, MaybeQuantizedLinear, RmsNorm, RmsNormConfig, SwitchLinear,
};
use rumlx_mlx::kernels::gemma4::{
    gemma4_geglu, gemma4_logit_softcap, gemma4_moe_combine, gemma4_moe_router_topk,
};
use rumlx_mlx::{Dtype, MlxArray, MlxError, SafetensorsLoader, eval, fast, ops};
use serde_json::Value;

use crate::config::{EosTokenId, LlmEffectiveParams};
use crate::qwen4::model::LogitsMode;
use crate::speculative::gemma4_assistant::{
    Gemma4AssistantConfig, Gemma4AssistantDrafter, Gemma4AssistantState, Gemma4Rope,
    Gemma4SharedKvBank, Gemma4SharedKvSlice,
};
use crate::tokenizer::{GEMMA4_DEFAULT_EOS_ID, GEMMA4_DEFAULT_TURN_END_ID, Gemma4ChatAdapter};
use crate::traits::{
    GenericDraftOutput, HiddenTap, HiddenTapKind, LlmCache, LlmForwardOutput,
    LlmModel, LlmModelInfo, ModelChatAdapter, PrefixSnapshot, SpeculativeCapability,
    SpeculativeDraftState,
};

// ============================================================================
// 1. Audio & Vision Encoder Helpers (`3rd/omlx/omlx/patches/gemma4_audio.py`)
// ============================================================================

/// Exact Gemma 4 audio encoder token count (`3rd/omlx/omlx/patches/gemma4_audio.py:19-29`):
/// Mel framing followed by two stride-2 kernel-3 padding-1 convolutions.
pub fn gemma4_audio_encoder_rows(
    frame_length: usize,
    hop_length: usize,
    num_samples: usize,
) -> usize {
    let numer = (num_samples as isize) + ((frame_length / 2) as isize) - (frame_length as isize) - 1;
    if numer < 0 {
        return 0;
    }
    let mut rows = (numer as usize) / hop_length.max(1) + 1;
    for _ in 0..2 {
        rows = (rows - 1) / 2 + 1;
    }
    rows
}

/// Drops padded audio frames (`pad_mask[i] == true`) prior to multimodal scatter
/// (`3rd/omlx/omlx/patches/gemma4_audio.py:32-35`).
pub fn gemma4_compact_audio_rows(
    encodings: &MlxArray,
    pad_mask: &[bool],
) -> Result<MlxArray, MlxError> {
    let dim = *encodings
        .shape()
        .last()
        .ok_or_else(|| MlxError::ShapeMismatch("audio encodings must be >= 2D".into()))?;
    let total_rows = (encodings.size() / (dim.max(1) as usize)) as i32;
    let flat = encodings.reshape(&[total_rows, dim])?;
    let keep: Vec<i32> = pad_mask
        .iter()
        .enumerate()
        .filter(|&(i, &is_pad)| !is_pad && (i as i32) < total_rows)
        .map(|(i, _)| i as i32)
        .collect();
    if keep.is_empty() {
        return MlxArray::zeros(&[1, 0, dim], encodings.dtype());
    }
    let idx = MlxArray::from_slice_i32(&keep, &[keep.len() as i32])?;
    let compacted = ops::take_axis(&flat, &idx, 0)?;
    compacted.reshape(&[1, keep.len() as i32, dim])
}

#[derive(Debug, Clone)]
pub struct Gemma4VisionConfig {
    pub hidden_size: usize,
    pub patch_size: usize,
    pub image_size: usize,
}

#[derive(Debug, Clone)]
pub struct Gemma4VisionEncoder {
    pub config: Gemma4VisionConfig,
    pub projector: Option<MaybeQuantizedLinear>,
}

impl Gemma4VisionEncoder {
    pub fn try_load(
        loader: &SafetensorsLoader,
        cfg: Option<&Gemma4VisionConfig>,
    ) -> Result<Option<Self>, MlxError> {
        let has_vision_weights = loader.keys().any(|k| {
            k.starts_with("vision_tower.")
                || k.starts_with("model.vision_tower.")
                || k.starts_with("embed_vision.")
        });
        if !has_vision_weights {
            return Ok(None);
        }
        let projector = ["embed_vision.embedding_projection", "multi_modal_projector.linear"]
            .iter()
            .find(|&&p| loader.has_linear(p))
            .map(|&p| loader.load_linear(p))
            .transpose()?;
        let config = cfg.cloned().unwrap_or(Gemma4VisionConfig {
            hidden_size: 1152,
            patch_size: 14,
            image_size: 896,
        });
        Ok(Some(Self { config, projector }))
    }

    pub fn project_features(&self, features: &MlxArray) -> Result<MlxArray, MlxError> {
        if let Some(ref proj) = self.projector {
            proj.forward(features)
        } else {
            Ok(features.clone())
        }
    }
}

#[derive(Debug, Clone)]
pub struct Gemma4AudioConfig {
    pub hidden_size: usize,
    pub frame_length: usize,
    pub hop_length: usize,
    pub audio_seq_length: usize,
}

#[derive(Debug, Clone)]
pub struct Gemma4AudioEncoder {
    pub config: Gemma4AudioConfig,
    pub projector: Option<MaybeQuantizedLinear>,
}

impl Gemma4AudioEncoder {
    pub fn try_load(
        loader: &SafetensorsLoader,
        cfg: Option<&Gemma4AudioConfig>,
    ) -> Result<Option<Self>, MlxError> {
        let has_audio_weights = loader.keys().any(|k| {
            k.starts_with("audio_tower.")
                || k.starts_with("model.audio_tower.")
                || k.starts_with("embed_audio.")
        });
        if !has_audio_weights {
            return Ok(None);
        }
        let projector = ["embed_audio.embedding_projection", "audio_projector.linear"]
            .iter()
            .find(|&&p| loader.has_linear(p))
            .map(|&p| loader.load_linear(p))
            .transpose()?;
        let config = cfg.cloned().unwrap_or(Gemma4AudioConfig {
            hidden_size: 1536,
            frame_length: 400,
            hop_length: 160,
            audio_seq_length: 750,
        });
        Ok(Some(Self { config, projector }))
    }

    pub fn compute_num_tokens(&self, num_samples: usize) -> usize {
        gemma4_audio_encoder_rows(
            self.config.frame_length,
            self.config.hop_length,
            num_samples,
        )
        .min(self.config.audio_seq_length)
    }

    pub fn project_audio_features(
        &self,
        encodings: &MlxArray,
        pad_mask: &[bool],
    ) -> Result<MlxArray, MlxError> {
        let compact = gemma4_compact_audio_rows(encodings, pad_mask)?;
        if let Some(ref proj) = self.projector {
            proj.forward(&compact)
        } else {
            Ok(compact)
        }
    }
}

// ============================================================================
// 2. Gemma4Config
// ============================================================================

#[derive(Debug, Clone)]
pub struct Gemma4Config {
    pub model_type: String,
    pub vocab_size: usize,
    pub vocab_size_per_layer_input: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub num_key_value_heads: usize,
    pub num_global_key_value_heads: Option<usize>,
    pub num_kv_shared_layers: usize,
    pub hidden_size_per_layer_input: usize,
    pub sliding_window: usize,
    pub sliding_window_pattern: usize,
    pub layer_types: Vec<String>,
    pub attention_k_eq_v: bool,
    pub use_double_wide_mlp: bool,
    pub rms_norm_eps: f32,
    pub final_logit_softcapping: Option<f32>,
    pub attn_logit_softcapping: Option<f32>,
    pub tie_word_embeddings: bool,
    pub max_position_embeddings: usize,
    pub enable_moe_block: bool,
    pub num_experts: usize,
    pub top_k_experts: usize,
    pub moe_intermediate_size: usize,
    pub rope_traditional: bool,
    pub sliding_rope_theta: f32,
    pub sliding_partial_rotary_factor: f32,
    pub sliding_rope_type: String,
    pub sliding_rope_factor: f32,
    pub global_rope_theta: f32,
    pub global_partial_rotary_factor: f32,
    pub global_rope_type: String,
    pub global_rope_factor: f32,
    pub mtp_assistant_config: Option<Gemma4AssistantConfig>,
    pub vision_config: Option<Gemma4VisionConfig>,
    pub audio_config: Option<Gemma4AudioConfig>,
    pub eos_token_ids: Vec<u32>,
    pub image_token_id: Option<u32>,
}

impl Gemma4Config {
    pub fn from_model_dir(model_dir: &Path) -> Result<Self, MlxError> {
        let cfg_path = model_dir.join("config.json");
        let raw = fs::read_to_string(&cfg_path).map_err(|e| {
            MlxError::Core(CoreError::InvalidConfig(format!(
                "failed to read {}: {e}",
                cfg_path.display()
            )))
        })?;
        let val: Value = serde_json::from_str(&raw)?;
        Self::from_json_value(&val)
    }

    pub fn from_json_value(root: &Value) -> Result<Self, MlxError> {
        let tc = root
            .get("text_config")
            .filter(|v| v.is_object())
            .unwrap_or(root);

        let get_usize = |k: &str, d: usize| -> usize {
            tc.get(k)
                .or_else(|| root.get(k))
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .unwrap_or(d)
        };
        let get_f32 = |k: &str, d: f32| -> f32 {
            tc.get(k)
                .or_else(|| root.get(k))
                .and_then(Value::as_f64)
                .map(|v| v as f32)
                .unwrap_or(d)
        };
        let get_bool = |k: &str, d: bool| -> bool {
            tc.get(k)
                .or_else(|| root.get(k))
                .and_then(Value::as_bool)
                .unwrap_or(d)
        };

        let model_type = root
            .get("model_type")
            .or_else(|| tc.get("model_type"))
            .and_then(Value::as_str)
            .unwrap_or("gemma4")
            .to_string();

        let vocab_size = get_usize("vocab_size", 262_144);
        let vocab_size_per_layer_input = get_usize("vocab_size_per_layer_input", vocab_size);
        let hidden_size = get_usize("hidden_size", 1536);
        let num_hidden_layers = get_usize("num_hidden_layers", 35);
        let intermediate_size = get_usize("intermediate_size", 6144);
        let num_attention_heads = get_usize("num_attention_heads", 8);
        let head_dim = get_usize("head_dim", 256);
        let global_head_dim = get_usize("global_head_dim", 512);
        let num_key_value_heads = get_usize("num_key_value_heads", 1);
        let num_global_key_value_heads = tc
            .get("num_global_key_value_heads")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        let num_kv_shared_layers = get_usize("num_kv_shared_layers", 0);
        let hidden_size_per_layer_input = get_usize("hidden_size_per_layer_input", 0);
        let sliding_window = get_usize("sliding_window", 512).max(1);
        let sliding_window_pattern = get_usize("sliding_window_pattern", 5).max(1);
        let attention_k_eq_v = get_bool("attention_k_eq_v", false);
        let use_double_wide_mlp = get_bool("use_double_wide_mlp", num_kv_shared_layers > 0);
        let rms_norm_eps = get_f32("rms_norm_eps", 1e-6);
        let final_logit_softcapping = tc
            .get("final_logit_softcapping")
            .or_else(|| root.get("final_logit_softcapping"))
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .filter(|&v| v > 0.0);
        let attn_logit_softcapping = tc
            .get("attn_logit_softcapping")
            .or_else(|| root.get("attn_logit_softcapping"))
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .filter(|&v| v > 0.0);
        let tie_word_embeddings = get_bool("tie_word_embeddings", true);
        let max_position_embeddings = get_usize("max_position_embeddings", 131_072);
        let enable_moe_block = get_bool("enable_moe_block", false);
        let num_experts = get_usize("num_experts", if enable_moe_block { 128 } else { 0 });
        let top_k_experts = get_usize("top_k_experts", if enable_moe_block { 8 } else { 0 });
        let moe_intermediate_size = get_usize("moe_intermediate_size", intermediate_size);
        let rope_traditional = get_bool("rope_traditional", false);

        let layer_types = if let Some(arr) = tc.get("layer_types").and_then(Value::as_array) {
            arr.iter()
                .map(|v| v.as_str().unwrap_or("sliding_attention").to_string())
                .collect()
        } else {
            (0..num_hidden_layers)
                .map(|i| {
                    if (i + 1) % sliding_window_pattern == 0 {
                        "full_attention".to_string()
                    } else {
                        "sliding_attention".to_string()
                    }
                })
                .collect()
        };

        let rope_params = tc.get("rope_parameters").and_then(Value::as_object);
        let parse_rope = |key: &str, def_theta: f32, def_prf: f32, def_type: &str| {
            let sub = rope_params
                .and_then(|rp| rp.get(key))
                .and_then(Value::as_object);
            let theta = sub
                .and_then(|s| s.get("rope_theta").and_then(Value::as_f64))
                .map(|v| v as f32)
                .unwrap_or(def_theta);
            let prf = sub
                .and_then(|s| s.get("partial_rotary_factor").and_then(Value::as_f64))
                .map(|v| v as f32)
                .unwrap_or(def_prf);
            let rtype = sub
                .and_then(|s| {
                    s.get("rope_type")
                        .or_else(|| s.get("type"))
                        .and_then(Value::as_str)
                })
                .unwrap_or(def_type)
                .to_string();
            let factor = sub
                .and_then(|s| s.get("factor").and_then(Value::as_f64))
                .map(|v| v as f32)
                .unwrap_or(1.0);
            (theta, prf, rtype, factor)
        };
        let (sliding_rope_theta, sliding_partial_rotary_factor, sliding_rope_type, sliding_rope_factor) =
            parse_rope("sliding_attention", 10_000.0, 1.0, "default");
        let (global_rope_theta, global_partial_rotary_factor, global_rope_type, global_rope_factor) =
            parse_rope("full_attention", 1_000_000.0, 0.25, "proportional");

        let mtp_assistant_config = tc
            .get("mtp_assistant_config")
            .or_else(|| root.get("mtp_assistant_config"))
            .and_then(|v| Gemma4AssistantConfig::from_json_value(v, hidden_size));

        let vision_config = root
            .get("vision_config")
            .and_then(Value::as_object)
            .map(|v| Gemma4VisionConfig {
                hidden_size: v.get("hidden_size").and_then(Value::as_u64).unwrap_or(1152) as usize,
                patch_size: v.get("patch_size").and_then(Value::as_u64).unwrap_or(14) as usize,
                image_size: v.get("image_size").and_then(Value::as_u64).unwrap_or(896) as usize,
            });
        let audio_config = root
            .get("audio_config")
            .and_then(Value::as_object)
            .map(|a| Gemma4AudioConfig {
                hidden_size: a.get("hidden_size").and_then(Value::as_u64).unwrap_or(1536) as usize,
                frame_length: a.get("frame_length").and_then(Value::as_u64).unwrap_or(400) as usize,
                hop_length: a.get("hop_length").and_then(Value::as_u64).unwrap_or(160) as usize,
                audio_seq_length: a.get("audio_seq_length").and_then(Value::as_u64).unwrap_or(750)
                    as usize,
            });

        let eos_token_ids = tc
            .get("eos_token_id")
            .or_else(|| root.get("eos_token_id"))
            .and_then(|v| serde_json::from_value::<EosTokenId>(v.clone()).ok())
            .map(|e| {
                e.as_vec()
                    .into_iter()
                    .filter(|&x| x >= 0)
                    .map(|x| x as u32)
                    .collect::<Vec<_>>()
            })
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec![GEMMA4_DEFAULT_EOS_ID, GEMMA4_DEFAULT_TURN_END_ID]);

        let image_token_id = root
            .get("image_token_id")
            .or_else(|| tc.get("image_token_id"))
            .and_then(Value::as_u64)
            .map(|v| v as u32);

        Ok(Self {
            model_type,
            vocab_size,
            vocab_size_per_layer_input,
            hidden_size,
            num_hidden_layers,
            intermediate_size,
            num_attention_heads,
            head_dim,
            global_head_dim,
            num_key_value_heads,
            num_global_key_value_heads,
            num_kv_shared_layers,
            hidden_size_per_layer_input,
            sliding_window,
            sliding_window_pattern,
            layer_types,
            attention_k_eq_v,
            use_double_wide_mlp,
            rms_norm_eps,
            final_logit_softcapping,
            attn_logit_softcapping,
            tie_word_embeddings,
            max_position_embeddings,
            enable_moe_block,
            num_experts,
            top_k_experts,
            moe_intermediate_size,
            rope_traditional,
            sliding_rope_theta,
            sliding_partial_rotary_factor,
            sliding_rope_type,
            sliding_rope_factor,
            global_rope_theta,
            global_partial_rotary_factor,
            global_rope_type,
            global_rope_factor,
            mtp_assistant_config,
            vision_config,
            audio_config,
            eos_token_ids,
            image_token_id,
        })
    }

    pub fn first_kv_shared_layer(&self) -> usize {
        self.num_hidden_layers.saturating_sub(self.num_kv_shared_layers)
    }

    /// Computes the donor layer map (`3rd/mlx-audio/mlx_audio/lm/models/gemma4_text.py:433-443`):
    /// - When `num_kv_shared_layers == 0` (26B/31B): every entry is `None` (no donor).
    /// - When `num_kv_shared_layers > 0` (E2B/E4B): each layer `j >= first_kv_shared` MUST map to
    ///   `Some(donor_idx)` where `donor_idx` is the last non-shared layer `< first_kv_shared`
    ///   with matching `layer_type` (`sliding_attention` or `full_attention`); returns `Err` if
    ///   no same-type non-shared donor exists.
    pub fn donor_layer_map(&self) -> Result<Vec<Option<usize>>, MlxError> {
        let n = self.num_hidden_layers;
        let mut map = vec![None; n];
        if self.num_kv_shared_layers == 0 {
            return Ok(map);
        }
        let m = self.first_kv_shared_layer();
        let mut last_sliding: Option<usize> = None;
        let mut last_full: Option<usize> = None;
        for i in 0..m {
            if self.layer_types.get(i).map(String::as_str) == Some("full_attention") {
                last_full = Some(i);
            } else {
                last_sliding = Some(i);
            }
        }
        for (j, slot) in map.iter_mut().enumerate().take(n).skip(m) {
            let is_full = self.layer_types.get(j).map(String::as_str) == Some("full_attention");
            let donor = if is_full { last_full } else { last_sliding };
            match donor {
                Some(d) => *slot = Some(d),
                None => {
                    return Err(MlxError::InvalidArg(format!(
                        "Gemma4 shared KV layer {j} (type={}) has no same-type non-shared donor in layers 0..{m}",
                        if is_full {
                            "full_attention"
                        } else {
                            "sliding_attention"
                        }
                    )));
                }
            }
        }
        Ok(map)
    }
}

// ============================================================================
// 3. Logical-Time Rotating Sliding-Window Ring Cache & Donor-Aware Gemma4Cache
// ============================================================================

#[derive(Debug, Clone)]
struct Gemma4SlidingVerifySnap {
    pre_logical_k: Option<MlxArray>,
    pre_logical_v: Option<MlxArray>,
    pre_offset: usize,
    verify_k: MlxArray,
    verify_v: MlxArray,
}

/// Physical rotating sliding-window ring buffer with zero-loss **logical-time** rollback.
///
/// Physical storage keeps at most `max_size = sliding_window` slots arranged so that when
/// wrapped (`offset > max_size`), logical token `t` lives at physical slot `t % max_size`.
/// During speculative verify passes, a zero-copy pre-verify logical snapshot is held so that
/// rejecting `num_drafts - accepted` tokens restores every surviving oldest token in exact
/// logical-time order without losing evicted ring slots!
#[derive(Debug, Clone)]
pub struct Gemma4SlidingRingCache {
    pub max_size: usize,
    keys: Option<MlxArray>,
    values: Option<MlxArray>,
    write_ptr: usize,
    is_wrapped: bool,
    pub offset: usize,
    pre_verify_snap: Option<Gemma4SlidingVerifySnap>,
}

impl Gemma4SlidingRingCache {
    pub fn new(max_size: usize) -> Self {
        Self {
            max_size: max_size.max(1),
            keys: None,
            values: None,
            write_ptr: 0,
            is_wrapped: false,
            offset: 0,
            pre_verify_snap: None,
        }
    }

    pub fn reset(&mut self) {
        self.keys = None;
        self.values = None;
        self.write_ptr = 0;
        self.is_wrapped = false;
        self.offset = 0;
        self.pre_verify_snap = None;
    }

    /// Deep-copies the backing ring buffers and cursor metadata into an isolated snapshot,
    /// clearing any transient speculative verify backup.
    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        Ok(Self {
            max_size: self.max_size,
            keys: match &self.keys {
                Some(k) => Some(k.deep_copy()?),
                None => None,
            },
            values: match &self.values {
                Some(v) => Some(v.deep_copy()?),
                None => None,
            },
            write_ptr: self.write_ptr,
            is_wrapped: self.is_wrapped,
            offset: self.offset,
            pre_verify_snap: None,
        })
    }

    pub fn write_ptr(&self) -> usize {
        self.write_ptr
    }

    pub fn is_wrapped(&self) -> bool {
        self.is_wrapped
    }

    pub fn stored_len(&self) -> usize {
        self.keys.as_ref().map(|k| k.dim(2) as usize).unwrap_or(0)
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(ref k) = self.keys {
            out.push(k);
        }
        if let Some(ref v) = self.values {
            out.push(v);
        }
    }

    /// Returns cached `(K, V)` in strict chronological logical-time order `[oldest .. newest]`.
    pub fn to_logical_kv(&self) -> Result<Option<(MlxArray, MlxArray)>, MlxError> {
        let (Some(k), Some(v)) = (&self.keys, &self.values) else {
            return Ok(None);
        };
        let stored = k.dim(2) as usize;
        if stored == 0 {
            return Ok(None);
        }
        if !self.is_wrapped || self.write_ptr == 0 || self.write_ptr >= stored {
            return Ok(Some((k.clone(), v.clone())));
        }
        let wp = self.write_ptr as i32;
        let s = stored as i32;
        let k_log = ops::concatenate(&[&k.slice_axis(2, wp, s)?, &k.slice_axis(2, 0, wp)?], 2)?;
        let v_log = ops::concatenate(&[&v.slice_axis(2, wp, s)?, &v.slice_axis(2, 0, wp)?], 2)?;
        Ok(Some((k_log, v_log)))
    }

    /// Writes a logical-time `[oldest .. newest]` sequence into the physical rotating ring
    /// matching `new_offset`.
    fn store_logical_into_ring(
        &mut self,
        logical_k: &MlxArray,
        logical_v: &MlxArray,
        new_offset: usize,
    ) -> Result<(), MlxError> {
        let total = logical_k.dim(2) as usize;
        let w = self.max_size;
        if total == 0 {
            self.keys = None;
            self.values = None;
            self.write_ptr = 0;
            self.is_wrapped = false;
            self.offset = new_offset;
            return Ok(());
        }
        let keep = total.min(w);
        let start = (total - keep) as i32;
        let total_i32 = total as i32;
        let tail_k = if keep == total {
            logical_k.clone()
        } else {
            logical_k.slice_axis(2, start, total_i32)?
        };
        let tail_v = if keep == total {
            logical_v.clone()
        } else {
            logical_v.slice_axis(2, start, total_i32)?
        };

        if new_offset <= w || keep < w {
            self.keys = Some(tail_k.contiguous()?);
            self.values = Some(tail_v.contiguous()?);
            self.write_ptr = if keep < w { keep } else { keep % w };
            self.is_wrapped = false;
            self.offset = new_offset;
        } else {
            // Wrapped ring: logical token `t` sits at physical slot `t % W`,
            // so `tail[W - wp .. W]` occupies physical `[0..wp]` and `tail[0 .. W - wp]`
            // occupies physical `[wp..W]`.
            let wp = new_offset % w;
            let (phys_k, phys_v) = if wp == 0 {
                (tail_k.contiguous()?, tail_v.contiguous()?)
            } else {
                let split = (w - wp) as i32;
                let wi = w as i32;
                let pk = ops::concatenate(
                    &[&tail_k.slice_axis(2, split, wi)?, &tail_k.slice_axis(2, 0, split)?],
                    2,
                )?
                .contiguous()?;
                let pv = ops::concatenate(
                    &[&tail_v.slice_axis(2, split, wi)?, &tail_v.slice_axis(2, 0, split)?],
                    2,
                )?
                .contiguous()?;
                (pk, pv)
            };
            self.keys = Some(phys_k);
            self.values = Some(phys_v);
            self.write_ptr = wp;
            self.is_wrapped = true;
            self.offset = new_offset;
        }
        Ok(())
    }

    /// Updates the rotating ring with `new_k`/`new_v` (`[B, H_kv, L, D]`), returning the
    /// logical-time `(attn_k, attn_v)` slice needed for exact sliding-window attention on all `L`
    /// query rows (length `<= W` when `L == 1`, or `prev_stored + L` when `L > 1`).
    pub fn update_and_fetch(
        &mut self,
        new_k: &MlxArray,
        new_v: &MlxArray,
        is_speculative_verify: bool,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let l = new_k.dim(2) as usize;
        let prev_offset = self.offset;
        let prev_logical = self.to_logical_kv()?;

        if is_speculative_verify {
            let (pk, pv) = match &prev_logical {
                Some((k, v)) => (Some(k.clone()), Some(v.clone())),
                None => (None, None),
            };
            self.pre_verify_snap = Some(Gemma4SlidingVerifySnap {
                pre_logical_k: pk,
                pre_logical_v: pv,
                pre_offset: prev_offset,
                verify_k: new_k.clone(),
                verify_v: new_v.clone(),
            });
        } else {
            self.pre_verify_snap = None;
        }

        let (full_k, full_v) = match prev_logical {
            Some((pk, pv)) => (
                ops::concatenate(&[&pk, new_k], 2)?,
                ops::concatenate(&[&pv, new_v], 2)?,
            ),
            None => (new_k.clone(), new_v.clone()),
        };

        let new_offset = prev_offset + l;
        self.store_logical_into_ring(&full_k, &full_v, new_offset)?;

        if l == 1 {
            let total = full_k.dim(2) as usize;
            let keep = total.min(self.max_size);
            let start = (total - keep) as i32;
            Ok((
                full_k.slice_axis(2, start, total as i32)?,
                full_v.slice_axis(2, start, total as i32)?,
            ))
        } else {
            Ok((full_k, full_v))
        }
    }

    /// Exact logical-time rollback after accepting `accepted` out of `num_drafts` speculative
    /// tokens (`keep = 1 + accepted`), restoring all surviving pre-verify window entries!
    pub fn rollback_speculative(
        &mut self,
        accepted: usize,
        num_drafts: usize,
    ) -> Result<(), MlxError> {
        let keep = 1 + accepted;
        let trim_n = num_drafts.saturating_sub(accepted);
        if let Some(snap) = self.pre_verify_snap.take() {
            let vk_len = snap.verify_k.dim(2) as usize;
            let keep_clamped = keep.min(vk_len) as i32;
            let kept_vk = snap.verify_k.slice_axis(2, 0, keep_clamped)?;
            let kept_vv = snap.verify_v.slice_axis(2, 0, keep_clamped)?;
            let (comb_k, comb_v) = match (snap.pre_logical_k, snap.pre_logical_v) {
                (Some(pk), Some(pv)) => (
                    ops::concatenate(&[&pk, &kept_vk], 2)?,
                    ops::concatenate(&[&pv, &kept_vv], 2)?,
                ),
                _ => (kept_vk, kept_vv),
            };
            self.store_logical_into_ring(&comb_k, &comb_v, snap.pre_offset + (keep_clamped as usize))
        } else if trim_n > 0 {
            // Fallback when rollback is called without a verify snapshot: un-rotate to logical
            // order and slice tail `trim_n`.
            if let Some((lk, lv)) = self.to_logical_kv()? {
                let s = lk.dim(2) as usize;
                let new_s = s.saturating_sub(trim_n) as i32;
                let tk = lk.slice_axis(2, 0, new_s)?;
                let tv = lv.slice_axis(2, 0, new_s)?;
                let new_off = self.offset.saturating_sub(trim_n);
                self.store_logical_into_ring(&tk, &tv, new_off)?;
            }
            Ok(())
        } else {
            Ok(())
        }
    }

    /// Exports this sliding ring as a [`Gemma4SharedKvSlice`] for [`Gemma4AssistantDrafter`].
    pub fn to_shared_kv_slice(&self) -> Option<Gemma4SharedKvSlice> {
        let (Some(k), Some(v)) = (&self.keys, &self.values) else {
            return None;
        };
        if k.dim(2) == 0 {
            return None;
        }
        Some(Gemma4SharedKvSlice {
            keys: k.clone(),
            values: v.clone(),
            ring_write_ptr: self.write_ptr,
            is_wrapped: self.is_wrapped,
            logical_len: self.offset,
            window_size: Some(self.max_size),
        })
    }
}

#[derive(Debug, Clone)]
pub enum Gemma4LayerCache {
    Sliding(Gemma4SlidingRingCache),
    Full(KvCache),
}

impl Gemma4LayerCache {
    pub fn offset(&self) -> usize {
        match self {
            Self::Sliding(s) => s.offset,
            Self::Full(f) => f.offset,
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::Sliding(s) => s.reset(),
            Self::Full(f) => f.reset(),
        }
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        match self {
            Self::Sliding(s) => s.collect_eval_arrays(out),
            Self::Full(f) => f.collect_eval_arrays(out),
        }
    }
}

/// Deep-copied Gemma 4 hybrid sliding-ring + full-attention snapshot captured at a prompt boundary.
#[derive(Debug)]
pub struct Gemma4PrefixSnapshot {
    pub slots: Vec<Gemma4LayerCache>,
    pub token_count: usize,
    pub estimated_bytes: u64,
}

impl PrefixSnapshot for Gemma4PrefixSnapshot {
    fn token_count(&self) -> usize {
        self.token_count
    }

    fn estimated_bytes(&self) -> u64 {
        self.estimated_bytes
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Per-request Gemma 4 KV cache allocating slots ONLY for the `first_kv_shared` non-shared
/// backbone layers (`num_hidden_layers` when `num_kv_shared_layers == 0`, or strictly fewer
/// for E2B/E4B donor-sharing checkpoints).
#[derive(Debug, Clone)]
pub struct Gemma4Cache {
    pub slots: Vec<Gemma4LayerCache>,
    pub last_sliding_slot: Option<usize>,
    pub last_full_slot: Option<usize>,
    pub max_context: Option<usize>,
    /// Request-private post-forward / post-rollback logical-time shared K/V bank consumed by
    /// stateless `Gemma4AssistantDrafter` (isolated per request; never shared on `Gemma4Model`).
    pub latest_shared_kv: Option<Gemma4SharedKvBank>,
}

impl Gemma4Cache {
    pub fn new(config: &Gemma4Config) -> Self {
        let first_shared = config.first_kv_shared_layer();
        let mut slots = Vec::with_capacity(first_shared);
        let mut last_sliding_slot = None;
        let mut last_full_slot = None;
        for i in 0..first_shared {
            if config.layer_types.get(i).map(String::as_str) == Some("full_attention") {
                slots.push(Gemma4LayerCache::Full(KvCache::new()));
                last_full_slot = Some(i);
            } else {
                slots.push(Gemma4LayerCache::Sliding(Gemma4SlidingRingCache::new(
                    config.sliding_window,
                )));
                last_sliding_slot = Some(i);
            }
        }
        Self {
            slots,
            last_sliding_slot,
            last_full_slot,
            max_context: None,
            latest_shared_kv: None,
        }
    }

    /// Number of physical KV cache slots owned by this model (equals `num_hidden_layers` for
    /// 26B/31B non-donor models, and `num_hidden_layers - num_kv_shared_layers` for E2B/E4B).
    pub fn num_kv_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn rollback_speculative(
        &mut self,
        accepted: usize,
        num_drafts: usize,
    ) -> Result<(), MlxError> {
        let trim_n = num_drafts.saturating_sub(accepted);
        for slot in &mut self.slots {
            match slot {
                Gemma4LayerCache::Sliding(s) => s.rollback_speculative(accepted, num_drafts)?,
                Gemma4LayerCache::Full(f) => {
                    if trim_n > 0 {
                        f.trim(trim_n);
                    }
                }
            }
        }
        Ok(())
    }

    /// Extracts the live (post-rollback) [`Gemma4SharedKvBank`] from the backbone's last
    /// non-shared sliding-attention and full-attention layers for [`Gemma4AssistantDrafter`].
    pub fn shared_kv_bank(&self) -> Option<Gemma4SharedKvBank> {
        let valid_len = self.token_pos();
        let sliding = self.last_sliding_slot.and_then(|idx| match &self.slots[idx] {
            Gemma4LayerCache::Sliding(s) => s.to_shared_kv_slice(),
            _ => None,
        });
        let full = self.last_full_slot.and_then(|idx| match &self.slots[idx] {
            Gemma4LayerCache::Full(f) => {
                let (k, v) = f.fetch().ok()??;
                Some(Gemma4SharedKvSlice {
                    keys: k,
                    values: v,
                    ring_write_ptr: f.offset,
                    is_wrapped: false,
                    logical_len: f.offset,
                    window_size: None,
                })
            }
            _ => None,
        });
        if sliding.is_none() && full.is_none() {
            return None;
        }
        Some(Gemma4SharedKvBank {
            sliding,
            full,
            valid_len,
        })
    }
}

impl LlmCache for Gemma4Cache {
    fn token_pos(&self) -> usize {
        self.slots.first().map(Gemma4LayerCache::offset).unwrap_or(0)
    }

    fn set_max_context(&mut self, max_context: usize) {
        self.max_context = Some(max_context);
        for s in &mut self.slots {
            if let Gemma4LayerCache::Full(kv) = s {
                kv.set_max_capacity(Some(max_context));
            }
        }
    }

    fn reset(&mut self) {
        for s in &mut self.slots {
            s.reset();
        }
        self.latest_shared_kv = None;
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        for s in &self.slots {
            s.collect_eval_arrays(out);
        }
    }

    fn capture_prefix_snapshot(&self) -> Result<Option<Box<dyn PrefixSnapshot>>, MlxError> {
        let token_count = self.token_pos();
        if self.slots.is_empty() || token_count == 0 {
            return Ok(None);
        }
        // Refuse to snapshot mid-speculative verify before ring rollback/commit completes.
        for slot in &self.slots {
            if let Gemma4LayerCache::Sliding(s) = slot
                && s.pre_verify_snap.is_some()
            {
                return Ok(None);
            }
        }
        let mut slots = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            match slot {
                Gemma4LayerCache::Sliding(s) => {
                    slots.push(Gemma4LayerCache::Sliding(s.deep_copy()?));
                }
                Gemma4LayerCache::Full(f) => {
                    slots.push(Gemma4LayerCache::Full(f.deep_copy()?));
                }
            }
        }
        let mut eval_refs = Vec::new();
        for slot in &slots {
            slot.collect_eval_arrays(&mut eval_refs);
        }
        let mut estimated_bytes = 0u64;
        if !eval_refs.is_empty() {
            eval(&eval_refs)?;
            for arr in &eval_refs {
                estimated_bytes = estimated_bytes.saturating_add(arr.nbytes() as u64);
            }
        }
        Ok(Some(Box::new(Gemma4PrefixSnapshot {
            slots,
            token_count,
            estimated_bytes,
        })))
    }

    fn restore_prefix_snapshot(&mut self, snapshot: &dyn PrefixSnapshot) -> Result<bool, MlxError> {
        let Some(snap) = snapshot.as_any().downcast_ref::<Gemma4PrefixSnapshot>() else {
            return Ok(false);
        };
        if snap.slots.len() != self.slots.len() {
            return Ok(false);
        }
        let mut restored = Vec::with_capacity(snap.slots.len());
        for (src, dst) in snap.slots.iter().zip(self.slots.iter()) {
            match (src, dst) {
                (Gemma4LayerCache::Sliding(s), Gemma4LayerCache::Sliding(d))
                    if s.max_size == d.max_size =>
                {
                    restored.push(Gemma4LayerCache::Sliding(s.deep_copy()?));
                }
                (Gemma4LayerCache::Full(f), Gemma4LayerCache::Full(_)) => {
                    let mut copy = f.deep_copy()?;
                    copy.set_max_capacity(self.max_context);
                    restored.push(Gemma4LayerCache::Full(copy));
                }
                _ => return Ok(false),
            }
        }
        self.slots = restored;
        self.latest_shared_kv = self.shared_kv_bank();
        Ok(true)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// 4. Gemma 4 Layers (Attention, GeGLU MLP, Fused MoE Router & Experts, DecoderLayer)
// ============================================================================

#[inline]
fn run_gemma4_geglu(gate: &MlxArray, up: &MlxArray) -> Result<MlxArray, MlxError> {
    if metal_is_available()
        && matches!(
            gate.dtype(),
            Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32
        )
    {
        gemma4_geglu(gate, up)
    } else {
        ops::gelu_approx(gate)?.mul(up)
    }
}

#[inline]
fn apply_gemma4_softcap(x: &MlxArray, softcap: f32) -> Result<MlxArray, MlxError> {
    if metal_is_available()
        && matches!(x.dtype(), Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32)
    {
        gemma4_logit_softcap(x, softcap)
    } else {
        let sc = MlxArray::from_f32(softcap).astype(Dtype::Float32)?;
        let y = ops::tanh(&x.astype(Dtype::Float32)?.div(&sc)?)?.mul(&sc)?;
        y.astype(x.dtype())
    }
}

/// Builds an additive float attention mask `[1, 1, L, S]` for causal (and optional sliding window)
/// attention where query `i in 0..L` sits at logical position `q_offset + i` and key `j in 0..S`
/// sits at logical position `k_start + j` (`k_start = (q_offset + L) - S`).
fn build_gemma4_causal_window_mask(
    l: usize,
    s: usize,
    window_size: Option<usize>,
    dtype: Dtype,
) -> Result<MlxArray, MlxError> {
    let mut vals = vec![0.0f32; l * s];
    let neg_inf = f32::NEG_INFINITY;
    let q_base = s.saturating_sub(l);
    for i in 0..l {
        let q_pos = q_base + i;
        let row = i * s;
        for j in 0..s {
            let allowed = if j > q_pos {
                false
            } else if let Some(w) = window_size {
                (q_pos - j) < w
            } else {
                true
            };
            if !allowed {
                vals[row + j] = neg_inf;
            }
        }
    }
    let m = MlxArray::from_slice_f32(&vals, &[1, 1, l as i32, s as i32])?;
    if dtype == Dtype::Float32 {
        Ok(m)
    } else {
        m.astype(dtype)
    }
}

#[derive(Debug, Clone)]
pub struct Gemma4Attention {
    pub layer_idx: usize,
    pub is_sliding: bool,
    pub has_kv: bool,
    pub use_k_eq_v: bool,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    pub attn_logit_softcapping: Option<f32>,
    pub q_proj: MaybeQuantizedLinear,
    pub k_proj: Option<MaybeQuantizedLinear>,
    pub v_proj: Option<MaybeQuantizedLinear>,
    pub o_proj: MaybeQuantizedLinear,
    pub q_norm: RmsNorm,
    pub k_norm: Option<RmsNorm>,
    pub rope: Gemma4Rope,
}

impl Gemma4Attention {
    /// Executes Gemma 4 attention.
    /// - Non-shared layers (`has_kv == true`) project K/V, apply `k_norm` + RoPE to K and
    ///   weightless `v_norm` to V, update `cache`, and return `((attn_k, attn_v), offset)` for
    ///   downstream donor-sharing layers.
    /// - Shared layers (`has_kv == false`) NEVER write to or mutate any cache; they consume
    ///   `shared_kv` & `donor_offset` directly from their mapped donor layer!
    #[allow(clippy::type_complexity)]
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: Option<&mut Gemma4LayerCache>,
        shared_kv: Option<&(MlxArray, MlxArray)>,
        donor_offset: Option<i32>,
        is_speculative_verify: bool,
    ) -> Result<(MlxArray, (MlxArray, MlxArray), i32), MlxError> {
        let shape = x.shape();
        let (b, l) = (shape[0], shape[1]);

        let queries = self
            .q_proj
            .forward(x)?
            .reshape(&[b, l, self.n_heads, self.head_dim])?;
        let queries = self.q_norm.forward(&queries)?.transpose_axes(&[0, 2, 1, 3])?;

        let (keys, values, used_offset) = if let Some((sk, sv)) = shared_kv {
            let off = donor_offset.unwrap_or(0);
            (sk.clone(), sv.clone(), off)
        } else {
            if !self.has_kv {
                return Err(MlxError::InvalidArg(format!(
                    "Gemma4 layer {} is KV-shared (has_kv=false) but received no donor shared_kv",
                    self.layer_idx
                )));
            }
            let k_proj = self
                .k_proj
                .as_ref()
                .ok_or_else(|| MlxError::InvalidArg("missing k_proj on non-shared layer".into()))?;
            let k_norm = self
                .k_norm
                .as_ref()
                .ok_or_else(|| MlxError::InvalidArg("missing k_norm on non-shared layer".into()))?;

            let raw_k = k_proj
                .forward(x)?
                .reshape(&[b, l, self.n_kv_heads, self.head_dim])?;
            let raw_v = if self.use_k_eq_v {
                raw_k.clone()
            } else {
                self.v_proj
                    .as_ref()
                    .ok_or_else(|| MlxError::InvalidArg("missing v_proj".into()))?
                    .forward(x)?
                    .reshape(&[b, l, self.n_kv_heads, self.head_dim])?
            };

            let off = cache.as_ref().map(|c| c.offset() as i32).unwrap_or(0);
            let k_n = k_norm.forward(&raw_k)?.transpose_axes(&[0, 2, 1, 3])?;
            let k_rot = self.rope.forward(&k_n, off)?;
            // Gemma 4 V-norm is weightless RMSNormNoScale (`fast::rms_norm(v, None, eps)`).
            let v_n = fast::rms_norm(&raw_v, None, self.rms_norm_eps)?
                .transpose_axes(&[0, 2, 1, 3])?;

            let (fetched_k, fetched_v) = match cache {
                Some(Gemma4LayerCache::Sliding(ring)) => {
                    ring.update_and_fetch(&k_rot, &v_n, is_speculative_verify)?
                }
                Some(Gemma4LayerCache::Full(kv)) => kv.update_and_fetch(&k_rot, &v_n)?,
                None => (k_rot, v_n),
            };
            (fetched_k, fetched_v, off)
        };

        let queries = self.rope.forward(&queries, used_offset)?;
        let s = keys.dim(2) as usize;
        let l_u = l as usize;

        // Gemma 4 attention uses `scale = 1.0` after `q_norm` and `k_norm`!
        let attn = if let Some(softcap) = self.attn_logit_softcapping {
            // Explicit softcapped GQA attention path when checkpoint sets `attn_logit_softcapping`.
            let gqa = self.n_heads / self.n_kv_heads;
            let k_rep = if gqa > 1 {
                ops::repeat_axis(&keys, gqa, 1)?
            } else {
                keys.clone()
            };
            let v_rep = if gqa > 1 {
                ops::repeat_axis(&values, gqa, 1)?
            } else {
                values.clone()
            };
            let kt = k_rep.swapaxes(-1, -2)?;
            let mut logits = queries.matmul(&kt)?;
            logits = apply_gemma4_softcap(&logits, softcap)?;
            if l_u > 1 || (self.is_sliding && s > self.sliding_window) {
                let win = if self.is_sliding {
                    Some(self.sliding_window)
                } else {
                    None
                };
                let mask = build_gemma4_causal_window_mask(l_u, s, win, logits.dtype())?;
                logits = logits.add(&mask)?;
            }
            let probs = ops::softmax_axis(&logits, -1, true)?;
            probs.matmul(&v_rep)?
        } else if l_u == 1 {
            fast::scaled_dot_product_attention(&queries, &keys, &values, 1.0, "", None, None)?
        } else if self.is_sliding {
            let mask = build_gemma4_causal_window_mask(
                l_u,
                s,
                Some(self.sliding_window),
                queries.dtype(),
            )?;
            fast::scaled_dot_product_attention(
                &queries,
                &keys,
                &values,
                1.0,
                "array",
                Some(&mask),
                None,
            )?
        } else {
            fast::scaled_dot_product_attention(
                &queries, &keys, &values, 1.0, "causal", None, None,
            )?
        };

        let attn_flat = attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, l, self.n_heads * self.head_dim])?;
        let out = self.o_proj.forward(&attn_flat)?;
        Ok((out, (keys, values), used_offset))
    }
}

#[derive(Debug, Clone)]
pub struct Gemma4Mlp {
    pub gate_proj: MaybeQuantizedLinear,
    pub up_proj: MaybeQuantizedLinear,
    pub down_proj: MaybeQuantizedLinear,
}

impl Gemma4Mlp {
    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let g = self.gate_proj.forward(x)?;
        let u = self.up_proj.forward(x)?;
        let h = run_gemma4_geglu(&g, &u)?;
        self.down_proj.forward(&h)
    }
}

/// Gemma 4 MoE Router (`3rd/omlx/omlx/patches/gemma4_moe_decode.py` & `gemma4_text.py:117-143`).
#[derive(Debug, Clone)]
pub struct Gemma4Router {
    pub proj: MaybeQuantizedLinear,
    /// Precomputed `scale * hidden_size^-0.5` passed to `fast::rms_norm`.
    pub norm_weight: MlxArray,
    pub per_expert_scale: MlxArray,
    pub num_experts: usize,
    pub top_k: usize,
    pub eps: f32,
}

impl Gemma4Router {
    const FUSED_MAX_ROWS: usize = 16;
    const FUSED_MAX_EXPERTS: usize = 1024;
    const FUSED_MAX_TOP_K: usize = 8;

    pub fn forward(&self, x: &MlxArray) -> Result<(MlxArray, MlxArray), MlxError> {
        let nw = if self.norm_weight.dtype() == x.dtype() {
            self.norm_weight.clone()
        } else {
            self.norm_weight.astype(x.dtype())?
        };
        let x_norm = fast::rms_norm(x, Some(&nw), self.eps)?;
        let scores = self.proj.forward(&x_norm)?;

        let shape = scores.shape();
        let rows: usize = shape[..shape.len() - 1].iter().map(|&d| d as usize).product();
        let can_fuse = metal_is_available()
            && (1..=Self::FUSED_MAX_ROWS).contains(&rows)
            && self.num_experts <= Self::FUSED_MAX_EXPERTS
            && (1..=Self::FUSED_MAX_TOP_K).contains(&self.top_k)
            && matches!(
                scores.dtype(),
                Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32
            );

        if can_fuse {
            return gemma4_moe_router_topk(&scores, &self.per_expert_scale, self.top_k);
        }

        // Prefill / fallback stock path
        let k = self.top_k as i32;
        let e = self.num_experts as i32;
        let inds = ops::argpartition_axis(&scores, -k, -1)?
            .slice_axis(-1, e - k, e)?
            .astype(Dtype::UInt32)?;
        let gathered = ops::take_along_axis(&scores, &inds.astype(Dtype::Int32)?, -1)?;
        let probs = ops::softmax_axis(&gathered, -1, false)?;
        let flat_inds = inds.flatten(0, -1)?;
        let mut out_sh = shape[..shape.len() - 1].to_vec();
        out_sh.push(k);
        let escale = ops::take_axis(&self.per_expert_scale, &flat_inds, 0)?.reshape(&out_sh)?;
        let escale_t = if escale.dtype() == probs.dtype() {
            escale
        } else {
            escale.astype(probs.dtype())?
        };
        let weights = probs.mul(&escale_t)?;
        Ok((inds, weights))
    }
}

/// Gemma 4 Sparse MoE Experts using GeGLU (`gelu_approx(gate) * up`) and fused Metal
/// `gemma4_moe_combine` on decode/verify rows (`<= 16`).
#[derive(Debug, Clone)]
pub struct Gemma4Experts {
    pub gate_proj: SwitchLinear,
    pub up_proj: SwitchLinear,
    pub down_proj: SwitchLinear,
}

impl Gemma4Experts {
    const FUSED_MAX_ROWS: usize = 16;

    pub fn forward(
        &self,
        x: &MlxArray,
        top_k_indices: &MlxArray,
        top_k_weights: &MlxArray,
    ) -> Result<MlxArray, MlxError> {
        let shape = top_k_indices.shape();
        let (b, l, k) = (shape[0], shape[1], shape[2]);
        let d = x.dim(2);
        let x_exp = x.expand_dims(-2)?.expand_dims(-2)?; // [B, L, 1, 1, D]

        let g = self.gate_proj.apply(&x_exp, top_k_indices, false)?;
        let u = self.up_proj.apply(&x_exp, top_k_indices, false)?;
        let act = run_gemma4_geglu(&g, &u)?;
        let routed_raw = self.down_proj.apply(&act, top_k_indices, false)?;
        let routed = routed_raw.reshape(&[b, l, k, d])?;

        let rows = (b * l) as usize;
        let can_fuse = metal_is_available()
            && (1..=Self::FUSED_MAX_ROWS).contains(&rows)
            && matches!(
                routed.dtype(),
                Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32
            );
        if can_fuse {
            gemma4_moe_combine(&routed, top_k_weights)
        } else {
            let w_t = if top_k_weights.dtype() == routed.dtype() {
                top_k_weights.clone()
            } else {
                top_k_weights.astype(routed.dtype())?
            };
            let w_exp = w_t.reshape(&[b, l, k, 1])?;
            routed.mul(&w_exp)?.sum_axis(-2, false)
        }
    }
}

#[derive(Debug, Clone)]
pub struct Gemma4MoeBranch {
    pub router: Gemma4Router,
    pub experts: Gemma4Experts,
    pub post_feedforward_layernorm_1: RmsNorm,
    pub pre_feedforward_layernorm_2: RmsNorm,
    pub post_feedforward_layernorm_2: RmsNorm,
}

#[derive(Debug, Clone)]
pub struct Gemma4PerLayerInputGate {
    pub gate: MaybeQuantizedLinear,
    pub projection: MaybeQuantizedLinear,
    pub post_norm: RmsNorm,
}

#[derive(Debug, Clone)]
pub struct Gemma4DecoderLayer {
    pub layer_idx: usize,
    pub input_layernorm: RmsNorm,
    pub self_attn: Gemma4Attention,
    pub post_attention_layernorm: RmsNorm,
    pub pre_feedforward_layernorm: RmsNorm,
    pub mlp: Gemma4Mlp,
    pub moe: Option<Gemma4MoeBranch>,
    pub post_feedforward_layernorm: RmsNorm,
    pub pli_gate: Option<Gemma4PerLayerInputGate>,
    pub layer_scalar: MlxArray,
}

impl Gemma4DecoderLayer {
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: Option<&mut Gemma4LayerCache>,
        per_layer_input: Option<&MlxArray>,
        shared_kv: Option<&(MlxArray, MlxArray)>,
        donor_offset: Option<i32>,
        is_speculative_verify: bool,
        capture_experts: bool,
    ) -> Result<(MlxArray, (MlxArray, MlxArray), i32, Option<MlxArray>), MlxError> {
        let h_in = self.input_layernorm.forward(x)?;
        let (attn_out, kv_out, used_off) = self.self_attn.forward(
            &h_in,
            cache,
            shared_kv,
            donor_offset,
            is_speculative_verify,
        )?;
        let attn_out = self.post_attention_layernorm.forward(&attn_out)?;
        let h = x.add(&attn_out)?;

        let (ff_sum, captured_experts) = if let Some(ref moe) = self.moe {
            let h1 = self.pre_feedforward_layernorm.forward(&h)?;
            let h1 = self.mlp.forward(&h1)?;
            let h1 = moe.post_feedforward_layernorm_1.forward(&h1)?;

            let (inds, weights) = moe.router.forward(&h)?;
            let h2 = moe.pre_feedforward_layernorm_2.forward(&h)?;
            let h2 = moe.experts.forward(&h2, &inds, &weights)?;
            let h2 = moe.post_feedforward_layernorm_2.forward(&h2)?;

            let exp = if capture_experts { Some(inds) } else { None };
            (h1.add(&h2)?, exp)
        } else {
            let ff_in = self.pre_feedforward_layernorm.forward(&h)?;
            (self.mlp.forward(&ff_in)?, None)
        };

        let ff_normed = self.post_feedforward_layernorm.forward(&ff_sum)?;
        let mut out = h.add(&ff_normed)?;

        if let (Some(pli), Some(pli_in)) = (&self.pli_gate, per_layer_input) {
            let g = ops::gelu_approx(&pli.gate.forward(&out)?)?;
            let pli_t = if pli_in.dtype() == g.dtype() {
                pli_in.clone()
            } else {
                pli_in.astype(g.dtype())?
            };
            let proj = pli.projection.forward(&g.mul(&pli_t)?)?;
            let normed = pli.post_norm.forward(&proj)?;
            out = out.add(&normed)?;
        }

        let ls = if self.layer_scalar.dtype() == out.dtype() {
            self.layer_scalar.clone()
        } else {
            self.layer_scalar.astype(out.dtype())?
        };
        out = out.mul(&ls)?;

        Ok((out, kv_out, used_off, captured_experts))
    }
}

#[derive(Debug, Clone)]
pub struct Gemma4PerLayerInputEmbeds {
    pub embed_tokens_per_layer: MaybeQuantizedEmbedding,
    pub per_layer_model_projection: MaybeQuantizedLinear,
    pub per_layer_projection_norm: RmsNorm,
    pub num_layers: i32,
    pub pli_dim: i32,
    pub embed_scale: f32,
    pub proj_scale: f32,
    pub combine_scale: f32,
}

impl Gemma4PerLayerInputEmbeds {
    pub fn compute(
        &self,
        input_ids: &MlxArray,
        scaled_h: &MlxArray,
    ) -> Result<MlxArray, MlxError> {
        let shape = input_ids.shape();
        let (b, l) = (shape[0], shape[1]);

        let raw_emb = self.embed_tokens_per_layer.forward(input_ids)?;
        let es = MlxArray::from_f32(self.embed_scale).astype(raw_emb.dtype())?;
        let pli_emb = raw_emb
            .mul(&es)?
            .reshape(&[b, l, self.num_layers, self.pli_dim])?;

        let raw_proj = self.per_layer_model_projection.forward(scaled_h)?;
        let ps = MlxArray::from_f32(self.proj_scale).astype(raw_proj.dtype())?;
        let pli_proj = raw_proj
            .mul(&ps)?
            .reshape(&[b, l, self.num_layers, self.pli_dim])?;
        let pli_proj = self.per_layer_projection_norm.forward(&pli_proj)?;

        let pli_emb_t = if pli_emb.dtype() == pli_proj.dtype() {
            pli_emb
        } else {
            pli_emb.astype(pli_proj.dtype())?
        };
        let cs = MlxArray::from_f32(self.combine_scale).astype(pli_proj.dtype())?;
        pli_proj.add(&pli_emb_t)?.mul(&cs)
    }
}

// ============================================================================
// 5. Graph Spec & Gemma4Model
// ============================================================================

#[derive(Debug, Clone)]
pub struct Gemma4GraphNodeIds {
    pub embed: usize,
    pub vision: Option<usize>,
    pub audio: Option<usize>,
    pub layers: Vec<usize>,
    pub lm_head: usize,
    pub assistant: Option<usize>,
}

pub fn build_gemma4_graph_spec(
    model_id: &str,
    config: &Gemma4Config,
    has_vision: bool,
    has_audio: bool,
    has_assistant: bool,
) -> (ModelGraphSpec, Gemma4GraphNodeIds) {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();

    let embed_id = 0usize;
    nodes.push(GraphNode {
        id: embed_id,
        label: "Token Embed (scaled)".to_string(),
        stage: "input".to_string(),
        layer_idx: None,
        layer_type: "embedding".to_string(),
        num_experts: None,
        top_k: None,
    });

    let vision_id = if has_vision {
        let id = nodes.len();
        nodes.push(GraphNode {
            id,
            label: "Gemma 4 Vision Tower".to_string(),
            stage: "vision".to_string(),
            layer_idx: None,
            layer_type: "vision_tower".to_string(),
            num_experts: None,
            top_k: None,
        });
        edges.push(GraphEdge {
            from: id,
            to: embed_id,
            label: Some("vision_embeds".to_string()),
        });
        Some(id)
    } else {
        None
    };

    let audio_id = if has_audio {
        let id = nodes.len();
        nodes.push(GraphNode {
            id,
            label: "Gemma 4 Audio Tower".to_string(),
            stage: "audio".to_string(),
            layer_idx: None,
            layer_type: "audio_tower".to_string(),
            num_experts: None,
            top_k: None,
        });
        edges.push(GraphEdge {
            from: id,
            to: embed_id,
            label: Some("audio_embeds".to_string()),
        });
        Some(id)
    } else {
        None
    };

    let donor_map = config
        .donor_layer_map()
        .unwrap_or_else(|_| vec![None; config.num_hidden_layers]);
    let mut layer_ids = Vec::with_capacity(config.num_hidden_layers);
    let mut prev_id = embed_id;
    for (idx, &donor_opt) in donor_map.iter().enumerate().take(config.num_hidden_layers) {
        let is_full = config.layer_types.get(idx).map(String::as_str) == Some("full_attention");
        let is_shared = donor_opt.is_some();
        let id = nodes.len();
        let kind_str = match (is_full, is_shared) {
            (true, true) => "full_attn_kv_shared",
            (true, false) => "full_attn_global",
            (false, true) => "sliding_attn_kv_shared",
            (false, false) => "sliding_attn",
        };
        let label = format!(
            "Layer {idx:02} {}{}{}",
            if is_full { "GlobalAttn" } else { "SlidingAttn" },
            if let Some(d) = donor_opt {
                format!(" (KV<-L{d:02})")
            } else {
                String::new()
            },
            if config.enable_moe_block { " + MoE" } else { "" }
        );
        nodes.push(GraphNode {
            id,
            label,
            stage: "decoder".to_string(),
            layer_idx: Some(idx),
            layer_type: kind_str.to_string(),
            num_experts: config.enable_moe_block.then_some(config.num_experts),
            top_k: config.enable_moe_block.then_some(config.top_k_experts),
        });
        edges.push(GraphEdge {
            from: prev_id,
            to: id,
            label: None,
        });
        if let Some(donor_idx) = donor_opt {
            edges.push(GraphEdge {
                from: layer_ids[donor_idx],
                to: id,
                label: Some("shared_kv".to_string()),
            });
        }
        layer_ids.push(id);
        prev_id = id;
    }

    let lm_head_id = nodes.len();
    nodes.push(GraphNode {
        id: lm_head_id,
        label: "Final Norm + Softcap LM Head".to_string(),
        stage: "output".to_string(),
        layer_idx: None,
        layer_type: "lm_head".to_string(),
        num_experts: None,
        top_k: None,
    });
    edges.push(GraphEdge {
        from: prev_id,
        to: lm_head_id,
        label: None,
    });

    let assistant_id = if has_assistant {
        let id = nodes.len();
        nodes.push(GraphNode {
            id,
            label: "Stateless Gemma4 Assistant Head (4L)".to_string(),
            stage: "speculative".to_string(),
            layer_idx: None,
            layer_type: "gemma4_assistant".to_string(),
            num_experts: None,
            top_k: None,
        });
        edges.push(GraphEdge {
            from: lm_head_id,
            to: id,
            label: Some("PostFinalNorm + shared_kv".to_string()),
        });
        Some(id)
    } else {
        None
    };

    let spec = ModelGraphSpec {
        model_id: model_id.to_string(),
        arch: config.model_type.clone(),
        nodes,
        edges,
    };
    let ids = Gemma4GraphNodeIds {
        embed: embed_id,
        vision: vision_id,
        audio: audio_id,
        layers: layer_ids,
        lm_head: lm_head_id,
        assistant: assistant_id,
    };
    (spec, ids)
}

fn detect_gemma4_prefix(loader: &SafetensorsLoader) -> &'static str {
    for cand in ["language_model.model", "model.language_model", "model"] {
        if loader.contains(&format!("{cand}.embed_tokens.weight")) {
            return cand;
        }
    }
    "model"
}

fn load_gemma4_norm(loader: &SafetensorsLoader, key: &str, eps: f32) -> Result<RmsNorm, MlxError> {
    let w = loader.load_tensor(key)?;
    RmsNorm::from_weight(
        w,
        RmsNormConfig {
            eps,
            zero_centered_unshifted: false,
            group_size: None,
            compute_f32: false,
        },
    )
}

fn load_gemma4_experts(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
) -> Result<Gemma4Experts, MlxError> {
    let sw = format!("{layer_prefix}.experts.switch_glu");
    if loader.has_linear(&format!("{sw}.gate_proj")) {
        return Ok(Gemma4Experts {
            gate_proj: loader.load_switch_linear(&format!("{sw}.gate_proj"))?,
            up_proj: loader.load_switch_linear(&format!("{sw}.up_proj"))?,
            down_proj: loader.load_switch_linear(&format!("{sw}.down_proj"))?,
        });
    }
    // HF fused `experts.gate_up_proj` + `experts.down_proj` (`gemma4_text.py:638-649`)
    let gu_key = format!("{layer_prefix}.experts.gate_up_proj");
    if loader.contains(&gu_key) {
        let gu = loader.load_tensor(&gu_key)?;
        let parts = ops::split(&gu, 2, -2)?;
        let down = loader.load_tensor(&format!("{layer_prefix}.experts.down_proj"))?;
        return Ok(Gemma4Experts {
            gate_proj: SwitchLinear::from_dense_weight(parts[0].contiguous()?)?,
            up_proj: SwitchLinear::from_dense_weight(parts[1].contiguous()?)?,
            down_proj: SwitchLinear::from_dense_weight(down)?,
        });
    }
    Err(MlxError::Safetensors(format!(
        "Gemma4 MoE layer missing experts at '{sw}.gate_proj' or '{gu_key}'"
    )))
}

/// Pure-Rust MLX runtime for `Gemma 4` (`gemma4` / `gemma4_unified`, dense & 26B-A4B MoE).
pub struct Gemma4Model {
    pub model_id: String,
    pub config: Gemma4Config,
    pub embed_tokens: MaybeQuantizedEmbedding,
    pub embed_scale: f32,
    pub pli_embeds: Option<Gemma4PerLayerInputEmbeds>,
    pub layers: Vec<Gemma4DecoderLayer>,
    pub donor_map: Vec<Option<usize>>,
    pub norm: RmsNorm,
    pub lm_head: Option<MaybeQuantizedLinear>,
    pub vision: Option<Gemma4VisionEncoder>,
    pub audio: Option<Gemma4AudioEncoder>,
    pub assistant: Option<Gemma4AssistantDrafter>,
    pub graph_spec: ModelGraphSpec,
    pub graph_ids: Gemma4GraphNodeIds,
    chat_adapter: Arc<dyn ModelChatAdapter>,
}

impl Gemma4Model {
    pub fn load_from_dir(
        model_id: impl Into<String>,
        model_dir: &Path,
        language_only: bool,
        mtp_enabled: bool,
    ) -> Result<Self, MlxError> {
        let model_id = model_id.into();
        let cfg = Gemma4Config::from_model_dir(model_dir)?;
        let loader = SafetensorsLoader::open(model_dir)?;
        let prefix = detect_gemma4_prefix(&loader);

        let embed_tokens = loader.load_embedding(&format!("{prefix}.embed_tokens"))?;
        let embed_scale = (cfg.hidden_size as f32).sqrt();
        let norm = load_gemma4_norm(&loader, &format!("{prefix}.norm.weight"), cfg.rms_norm_eps)?;

        let lm_head = if cfg.tie_word_embeddings {
            None
        } else if loader.has_linear("language_model.lm_head") {
            Some(loader.load_linear("language_model.lm_head")?)
        } else {
            Some(loader.load_linear("lm_head")?)
        };

        let pli_embeds = if cfg.hidden_size_per_layer_input > 0 {
            let embed_tokens_per_layer =
                loader.load_embedding(&format!("{prefix}.embed_tokens_per_layer"))?;
            let per_layer_model_projection =
                loader.load_linear(&format!("{prefix}.per_layer_model_projection"))?;
            let per_layer_projection_norm = load_gemma4_norm(
                &loader,
                &format!("{prefix}.per_layer_projection_norm.weight"),
                cfg.rms_norm_eps,
            )?;
            Some(Gemma4PerLayerInputEmbeds {
                embed_tokens_per_layer,
                per_layer_model_projection,
                per_layer_projection_norm,
                num_layers: cfg.num_hidden_layers as i32,
                pli_dim: cfg.hidden_size_per_layer_input as i32,
                embed_scale: (cfg.hidden_size_per_layer_input as f32).sqrt(),
                proj_scale: (cfg.hidden_size as f32).powf(-0.5),
                combine_scale: 2.0f32.powf(-0.5),
            })
        } else {
            None
        };

        let first_shared = cfg.first_kv_shared_layer();
        let donor_map = cfg.donor_layer_map()?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);

        for l in 0..cfg.num_hidden_layers {
            let lp = format!("{prefix}.layers.{l}");
            let is_sliding =
                cfg.layer_types.get(l).map(String::as_str) != Some("full_attention");
            let has_kv = l < first_shared;
            let use_k_eq_v = cfg.attention_k_eq_v && !is_sliding;
            let head_dim = if is_sliding {
                cfg.head_dim
            } else {
                cfg.global_head_dim
            };
            let n_kv_heads = if use_k_eq_v {
                cfg.num_global_key_value_heads
                    .unwrap_or(cfg.num_key_value_heads)
            } else {
                cfg.num_key_value_heads
            };
            let rope = if is_sliding {
                Gemma4Rope::new(
                    head_dim,
                    &cfg.sliding_rope_type,
                    cfg.sliding_rope_theta,
                    cfg.sliding_partial_rotary_factor,
                    cfg.sliding_rope_factor,
                    cfg.rope_traditional,
                )?
            } else {
                Gemma4Rope::new(
                    head_dim,
                    &cfg.global_rope_type,
                    cfg.global_rope_theta,
                    cfg.global_partial_rotary_factor,
                    cfg.global_rope_factor,
                    cfg.rope_traditional,
                )?
            };

            let q_proj = loader.load_linear(&format!("{lp}.self_attn.q_proj"))?;
            let q_norm =
                load_gemma4_norm(&loader, &format!("{lp}.self_attn.q_norm.weight"), cfg.rms_norm_eps)?;
            let (k_proj, v_proj, k_norm) = if has_kv {
                let kp = loader.load_linear(&format!("{lp}.self_attn.k_proj"))?;
                let kn = load_gemma4_norm(
                    &loader,
                    &format!("{lp}.self_attn.k_norm.weight"),
                    cfg.rms_norm_eps,
                )?;
                let vp = if use_k_eq_v {
                    None
                } else {
                    Some(loader.load_linear(&format!("{lp}.self_attn.v_proj"))?)
                };
                (Some(kp), vp, Some(kn))
            } else {
                (None, None, None)
            };
            let o_proj = loader.load_linear(&format!("{lp}.self_attn.o_proj"))?;

            let self_attn = Gemma4Attention {
                layer_idx: l,
                is_sliding,
                has_kv,
                use_k_eq_v,
                n_heads: cfg.num_attention_heads as i32,
                n_kv_heads: n_kv_heads as i32,
                head_dim: head_dim as i32,
                sliding_window: cfg.sliding_window,
                rms_norm_eps: cfg.rms_norm_eps,
                attn_logit_softcapping: cfg.attn_logit_softcapping,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
                rope,
            };

            let input_layernorm =
                load_gemma4_norm(&loader, &format!("{lp}.input_layernorm.weight"), cfg.rms_norm_eps)?;
            let post_attention_layernorm = load_gemma4_norm(
                &loader,
                &format!("{lp}.post_attention_layernorm.weight"),
                cfg.rms_norm_eps,
            )?;
            let pre_feedforward_layernorm = load_gemma4_norm(
                &loader,
                &format!("{lp}.pre_feedforward_layernorm.weight"),
                cfg.rms_norm_eps,
            )?;
            let post_feedforward_layernorm = load_gemma4_norm(
                &loader,
                &format!("{lp}.post_feedforward_layernorm.weight"),
                cfg.rms_norm_eps,
            )?;

            let mlp = Gemma4Mlp {
                gate_proj: loader.load_linear(&format!("{lp}.mlp.gate_proj"))?,
                up_proj: loader.load_linear(&format!("{lp}.mlp.up_proj"))?,
                down_proj: loader.load_linear(&format!("{lp}.mlp.down_proj"))?,
            };

            let moe = if cfg.enable_moe_block {
                let r_proj = loader.load_linear(&format!("{lp}.router.proj"))?;
                let r_scale = loader.load_tensor(&format!("{lp}.router.scale"))?;
                let root_inv = MlxArray::from_f32((cfg.hidden_size as f32).powf(-0.5))
                    .astype(r_scale.dtype())?;
                let norm_weight = r_scale.mul(&root_inv)?;
                let per_expert_scale =
                    loader.load_tensor(&format!("{lp}.router.per_expert_scale"))?;
                let router = Gemma4Router {
                    proj: r_proj,
                    norm_weight,
                    per_expert_scale,
                    num_experts: cfg.num_experts,
                    top_k: cfg.top_k_experts,
                    eps: cfg.rms_norm_eps,
                };
                let experts = load_gemma4_experts(&loader, &lp)?;
                let post_ff_1 = load_gemma4_norm(
                    &loader,
                    &format!("{lp}.post_feedforward_layernorm_1.weight"),
                    cfg.rms_norm_eps,
                )?;
                let pre_ff_2 = load_gemma4_norm(
                    &loader,
                    &format!("{lp}.pre_feedforward_layernorm_2.weight"),
                    cfg.rms_norm_eps,
                )?;
                let post_ff_2 = load_gemma4_norm(
                    &loader,
                    &format!("{lp}.post_feedforward_layernorm_2.weight"),
                    cfg.rms_norm_eps,
                )?;
                Some(Gemma4MoeBranch {
                    router,
                    experts,
                    post_feedforward_layernorm_1: post_ff_1,
                    pre_feedforward_layernorm_2: pre_ff_2,
                    post_feedforward_layernorm_2: post_ff_2,
                })
            } else {
                None
            };

            let pli_gate = if cfg.hidden_size_per_layer_input > 0 {
                Some(Gemma4PerLayerInputGate {
                    gate: loader.load_linear(&format!("{lp}.per_layer_input_gate"))?,
                    projection: loader.load_linear(&format!("{lp}.per_layer_projection"))?,
                    post_norm: load_gemma4_norm(
                        &loader,
                        &format!("{lp}.post_per_layer_input_norm.weight"),
                        cfg.rms_norm_eps,
                    )?,
                })
            } else {
                None
            };

            let layer_scalar = loader
                .load_tensor_opt(&format!("{lp}.layer_scalar"))?
                .unwrap_or(MlxArray::ones(&[1], Dtype::Float32)?);

            layers.push(Gemma4DecoderLayer {
                layer_idx: l,
                input_layernorm,
                self_attn,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                mlp,
                moe,
                post_feedforward_layernorm,
                pli_gate,
                layer_scalar,
            });
        }

        let vision = if language_only {
            None
        } else {
            Gemma4VisionEncoder::try_load(&loader, cfg.vision_config.as_ref())?
        };
        let audio = if language_only {
            None
        } else {
            Gemma4AudioEncoder::try_load(&loader, cfg.audio_config.as_ref())?
        };

        let assistant = if mtp_enabled
            && let Some(ref asst_cfg) = cfg.mtp_assistant_config
        {
            let asst_prefix = ["language_model.mtp", "model.mtp", "mtp"]
                .iter()
                .find(|&&p| loader.has_linear(&format!("{p}.pre_projection")))
                .copied();
            if let Some(ap) = asst_prefix {
                Some(Gemma4AssistantDrafter::load_from_safetensors(
                    &loader,
                    ap,
                    asst_cfg.clone(),
                )?)
            } else {
                None
            }
        } else {
            None
        };

        let (graph_spec, graph_ids) = build_gemma4_graph_spec(
            &model_id,
            &cfg,
            vision.is_some(),
            audio.is_some(),
            assistant.is_some(),
        );
        let chat_adapter: Arc<dyn ModelChatAdapter> = Arc::new(Gemma4ChatAdapter::with_family(
            cfg.model_type.clone(),
            cfg.eos_token_ids.clone(),
            cfg.image_token_id,
        ));

        loader.advise_dontneed();
        Ok(Self {
            model_id,
            config: cfg,
            embed_tokens,
            embed_scale,
            pli_embeds,
            layers,
            donor_map,
            norm,
            lm_head,
            vision,
            audio,
            assistant,
            graph_spec,
            graph_ids,
            chat_adapter,
        })
    }

    /// Returns the donor KV mapping slice (`None` for non-shared layers, `Some(donor_idx)` for
    /// shared layers when `num_kv_shared_layers > 0`).
    pub fn donor_layer_map(&self) -> &[Option<usize>] {
        &self.donor_map
    }

    pub fn has_audio(&self) -> bool {
        self.audio.is_some()
    }

    fn project_logits(&self, post_norm_hidden: &MlxArray) -> Result<MlxArray, MlxError> {
        let mut logits = if let Some(ref head) = self.lm_head {
            head.forward(post_norm_hidden)?
        } else {
            self.embed_tokens.as_linear(post_norm_hidden)?
        };
        if let Some(softcap) = self.config.final_logit_softcapping {
            logits = apply_gemma4_softcap(&logits, softcap)?;
        }
        Ok(logits)
    }

    /// Runs a single stateless assistant drafter step against `shared_kv`, returning
    /// `(head_hidden [1, 1, hidden], logits [1, 1, vocab])`.
    pub fn run_assistant_step(
        &self,
        post_norm_hidden: &MlxArray,
        next_token_id: u32,
        shared_kv: &Gemma4SharedKvBank,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let drafter = self.assistant.as_ref().ok_or_else(|| {
            MlxError::Core(CoreError::UnsupportedCapability(
                "Gemma4Model has no stateless assistant drafter loaded".into(),
            ))
        })?;
        let tok_arr = MlxArray::from_slice_i32(&[next_token_id as i32], &[1, 1])?;
        drafter.forward_step(
            post_norm_hidden,
            &tok_arr,
            &self.embed_tokens,
            |h| self.project_logits(h),
            shared_kv,
        )
    }
}

impl LlmModel for Gemma4Model {
    fn info(&self) -> LlmModelInfo {
        LlmModelInfo {
            model_id: self.model_id.clone(),
            arch: ArchitectureId::Gemma4,
            vocab_size: self.config.vocab_size,
            hidden_size: self.config.hidden_size,
            num_hidden_layers: self.config.num_hidden_layers,
            max_position_embeddings: self.config.max_position_embeddings,
            // Raw-image byte preprocessing + multimodal prefill are not yet wired on Gemma 4;
            // report `false` honestly so HTTP rejects vision requests with 400 rather than 500.
            has_vision: false,
            has_speculative_drafter: self.assistant.is_some(),
            has_rotating_window_cache: true,
            has_independent_ring_pointers: false,
        }
    }

    fn graph_spec(&self) -> &ModelGraphSpec {
        &self.graph_spec
    }

    fn chat_adapter(&self) -> Arc<dyn ModelChatAdapter> {
        Arc::clone(&self.chat_adapter)
    }

    fn speculative_capability(&self) -> SpeculativeCapability {
        if self.assistant.is_some() {
            SpeculativeCapability::StatelessAssistant
        } else {
            SpeculativeCapability::None
        }
    }

    fn supported_hidden_taps(&self) -> &[HiddenTapKind] {
        &[HiddenTapKind::PostFinalNorm]
    }

    fn make_llm_cache(&self, params: &LlmEffectiveParams) -> Box<dyn LlmCache> {
        let mut cache = Gemma4Cache::new(&self.config);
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
        if token_ids.is_empty() {
            return Err(MlxError::InvalidArg(
                "Gemma4Model::forward_tokens_mode requires non-empty token_ids".into(),
            ));
        }
        let gcache = cache
            .as_any_mut()
            .downcast_mut::<Gemma4Cache>()
            .ok_or_else(|| MlxError::InvalidArg("expected Gemma4Cache".into()))?;
        let first_shared = self.config.first_kv_shared_layer();
        if gcache.slots.len() != first_shared {
            return Err(MlxError::InvalidArg(format!(
                "Gemma4Cache slot count ({}) != first_kv_shared ({first_shared})",
                gcache.slots.len()
            )));
        }

        let seq_len = token_ids.len() as i32;
        let ids_i32: Vec<i32> = token_ids.iter().map(|&t| t as i32).collect();
        let ids_arr = MlxArray::from_slice_i32(&ids_i32, &[1, seq_len])?;

        let raw_emb = self.embed_tokens.forward(&ids_arr)?;
        let scale_arr = MlxArray::from_f32(self.embed_scale).astype(raw_emb.dtype())?;
        let mut hidden = raw_emb.mul(&scale_arr)?;

        if let Some(t) = trace {
            t.inc_node(self.graph_ids.embed);
        }

        let pli_all = match &self.pli_embeds {
            Some(pli) => Some(pli.compute(&ids_arr, &hidden)?),
            None => None,
        };

        let capture_experts = trace.is_some_and(TraceRegistry::expert_tracing_enabled);
        let mut expert_indices = Vec::new();
        // Stores `(kv_out, offset)` produced by every non-shared donor layer `0..first_shared`.
        let mut donor_outputs: Vec<Option<((MlxArray, MlxArray), i32)>> = vec![None; self.layers.len()];

        for (idx, layer) in self.layers.iter().enumerate() {
            let pli_slice = match &pli_all {
                Some(all) => Some(all.slice_axis(2, idx as i32, (idx + 1) as i32)?.squeeze_axis(2)?),
                None => None,
            };

            let (next_h, kv_out, used_off, exp_opt) = if idx >= first_shared {
                let donor_idx = self.donor_map[idx].ok_or_else(|| {
                    MlxError::InvalidArg(format!(
                        "Gemma4 shared KV layer {idx} has no same-type non-shared donor (first_shared={first_shared})"
                    ))
                })?;
                let (donor_kv, donor_off) = donor_outputs[donor_idx]
                    .as_ref()
                    .ok_or_else(|| {
                        MlxError::InvalidArg(format!(
                            "Gemma4 shared layer {idx} missing donor {donor_idx} KV"
                        ))
                    })?;
                // Shared layer receives `cache = None` -> NEVER writes to or mutates donor cache!
                layer.forward(
                    &hidden,
                    None,
                    pli_slice.as_ref(),
                    Some(donor_kv),
                    Some(*donor_off),
                    is_speculative_verify,
                    capture_experts,
                )?
            } else {
                let slot = &mut gcache.slots[idx];
                layer.forward(
                    &hidden,
                    Some(slot),
                    pli_slice.as_ref(),
                    None,
                    None,
                    is_speculative_verify,
                    capture_experts,
                )?
            };

            if idx < first_shared {
                donor_outputs[idx] = Some((kv_out, used_off));
            }
            hidden = next_h;

            if let Some(t) = trace {
                t.inc_node(self.graph_ids.layers[idx]);
            }
            if let Some(exp) = exp_opt {
                expert_indices.push((self.graph_ids.layers[idx], exp));
            }
        }

        // Capture live shared K/V bank strictly inside request-private `Gemma4Cache`.
        gcache.latest_shared_kv = gcache.shared_kv_bank();

        // PostFinalNorm hidden state (`HiddenTapKind::PostFinalNorm`) consumed by Gemma4AssistantDrafter.
        let post_norm_hidden = self.norm.forward(&hidden)?;
        let hidden_taps = vec![HiddenTap {
            kind: HiddenTapKind::PostFinalNorm,
            source_index: None,
            tensor: post_norm_hidden.clone(),
        }];

        let logits = match logits_mode {
            LogitsMode::Skip => MlxArray::zeros(
                &[1, 0, self.config.vocab_size as i32],
                post_norm_hidden.dtype(),
            )?,
            LogitsMode::LastTokenOnly => {
                let last = post_norm_hidden.slice_axis(1, seq_len - 1, seq_len)?;
                if let Some(t) = trace {
                    t.inc_node(self.graph_ids.lm_head);
                }
                self.project_logits(&last)?
            }
            LogitsMode::AllTokens => {
                if let Some(t) = trace {
                    t.inc_node(self.graph_ids.lm_head);
                }
                self.project_logits(&post_norm_hidden)?
            }
        };

        Ok(LlmForwardOutput {
            logits,
            hidden_taps,
            expert_indices,
        })
    }

    fn rollback_cache(
        &self,
        cache: &mut dyn LlmCache,
        accepted: usize,
        num_drafts: usize,
    ) -> Result<(), MlxError> {
        let gcache = cache
            .as_any_mut()
            .downcast_mut::<Gemma4Cache>()
            .ok_or_else(|| MlxError::InvalidArg("expected Gemma4Cache".into()))?;
        gcache.rollback_speculative(accepted, num_drafts)?;
        // Refresh request-private shared K/V bank with the exact post-rollback logical-time ring!
        gcache.latest_shared_kv = gcache.shared_kv_bank();
        Ok(())
    }

    fn speculative_max_draft_tokens(&self) -> usize {
        self.assistant
            .as_ref()
            .map(|a| a.config.max_draft_tokens())
            .unwrap_or(0)
    }

    fn make_speculative_state(
        &self,
        params: &LlmEffectiveParams,
    ) -> Option<Box<dyn SpeculativeDraftState>> {
        if !params.mtp_enabled {
            return None;
        }
        self.assistant
            .as_ref()
            .map(|_| Box::new(Gemma4AssistantState::new()) as Box<dyn SpeculativeDraftState>)
    }

    fn observe_speculative_taps(
        &self,
        taps: &[HiddenTap],
        _token_ids: &[u32],
        committed_count: usize,
        state: &mut dyn SpeculativeDraftState,
    ) -> Result<(), MlxError> {
        let Some(st) = state.as_any_mut().downcast_mut::<Gemma4AssistantState>() else {
            return Ok(());
        };
        if committed_count == 0 {
            return Ok(());
        }
        if let Some(tap) = taps.iter().find(|t| t.kind == HiddenTapKind::PostFinalNorm) {
            let last_idx = (committed_count as i32).min(tap.tensor.dim(1)) - 1;
            let last_h = tap.tensor.slice_axis(1, last_idx.max(0), last_idx.max(0) + 1)?;
            st.last_post_norm_hidden = Some(last_h);
        }
        Ok(())
    }

    fn observe_speculative_taps_with_cache(
        &self,
        taps: &[HiddenTap],
        token_ids: &[u32],
        committed_count: usize,
        cache: &dyn LlmCache,
        state: &mut dyn SpeculativeDraftState,
    ) -> Result<(), MlxError> {
        self.observe_speculative_taps(taps, token_ids, committed_count, state)?;
        if committed_count == 0 {
            return Ok(());
        }
        if let (Some(st), Some(gcache)) = (
            state.as_any_mut().downcast_mut::<Gemma4AssistantState>(),
            cache.as_any().downcast_ref::<Gemma4Cache>(),
        ) {
            st.shared_kv = gcache
                .latest_shared_kv
                .clone()
                .or_else(|| gcache.shared_kv_bank());
        }
        Ok(())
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
        let drafter = self.assistant.as_ref().ok_or_else(|| {
            MlxError::Core(CoreError::UnsupportedCapability(
                "Gemma4Model has no stateless assistant drafter".into(),
            ))
        })?;
        let st = state
            .as_any_mut()
            .downcast_mut::<Gemma4AssistantState>()
            .ok_or_else(|| MlxError::InvalidArg("expected Gemma4AssistantState".into()))?;
        let (Some(mut cur_h), Some(shared_kv)) =
            (st.last_post_norm_hidden.clone(), st.shared_kv.as_ref())
        else {
            return Ok(GenericDraftOutput {
                tokens: Vec::new(),
                densities: Vec::new(),
            });
        };

        let steps = max_drafts.min(drafter.config.max_draft_tokens());
        if steps == 0 {
            return Ok(GenericDraftOutput {
                tokens: Vec::new(),
                densities: Vec::new(),
            });
        }

        let mut tokens = Vec::with_capacity(steps);
        let mut densities = Vec::with_capacity(steps);
        let mut cur_tok_arr = MlxArray::from_slice_i32(&[anchor_tok as i32], &[1, 1])?;

        for s in 0..steps {
            let (next_h, logits) = drafter.forward_step(
                &cur_h,
                &cur_tok_arr,
                &self.embed_tokens,
                |h| self.project_logits(h),
                shared_kv,
            )?;
            let step_hist =
                crate::speculative::build_draft_step_history(history_gpu, &tokens, sampling)?;
            let (tok_u32, dens) = crate::speculative::sample_generic_draft_step(
                &logits,
                step_hist.as_ref(),
                sampling,
                rng_keys.get(s),
            )?;
            tokens.push(tok_u32.clone());
            densities.push(dens);
            cur_tok_arr = tok_u32.reshape(&[1, 1])?.astype(Dtype::Int32)?;
            cur_h = next_h;
        }

        Ok(GenericDraftOutput { tokens, densities })
    }
}

/// Ensures `Gemma4Model` satisfies `LlmModel: Send`.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<Gemma4Model>();
};
