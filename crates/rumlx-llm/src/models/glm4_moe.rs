//! `Hy-MT3-30B-A3B` / `GLM4-MoE` / native `Hy-V3` (`glm4_moe` & `hy_v3`) pure-Rust MLX engine.
//!
//! Aligned with:
//! - Real local checkpoint `Hy-MT3-30B-A3B-abliterated-MLX-22GB` (`model_type = "glm4_moe"`,
//!   `hy_v3_source.model_type = "hy_v3"`, 48 layers: L0 dense + L1..47 128E/8A MoE,
//!   plural `shared_experts.*`, `use_qk_norm = true`, `routed_scaling_factor = 2.826`,
//!   mixed 4/5/6/8-bit affine GS64, EOS `120025`).
//! - Reference `3rd/omlx/omlx/patches/hy_v3/hy_v3_model.py` (native `hy_v3` config/weight
//!   aliases, FP32 router matmul, strict unbiased `noaux_tc` routing, MTP weight skipping).
//!
//! Key invariants:
//! - **Strict unbiased `noaux_tc` routing (Review Focus #5)**:
//!   Router logits `x @ gate.T` and `orig = sigmoid(logits)` execute in `Float32`;
//!   `scores_for_choice = orig + e_score_correction_bias` (with optional `n_group`/`topk_group`
//!   group selection) is used **solely** to choose Top-K expert indices; aggregation weights
//!   always gather strictly **unbiased** `orig[inds]`, normalize when `norm_topk_prob && top_k > 1`,
//!   and scale by `config.routed_scaling_factor` (never hardcoded).
//! - **Zero-sync MoE hot paths**:
//!   - Decode/verify (`M <= 16`): 2-launch fused Metal `moe_routed_decode_verify` with fused
//!     `switch_mlp` `gate_up_proj`, 1-expert views, and folded `shared_experts` (`shared_gate = None`).
//!   - Prefill (`M >= 64`): M5/M6 NAX segmented `forward_weighted_m5_nax` or tiled
//!     `forward_weighted_prefill`.
//!   - `TraceRegistry` captures lazy `topk_indices` only when `trace.expert_tracing_enabled()`.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rumlx_core::{
    ArchitectureId, CoreError, GraphEdge, GraphNode, ModelGraphSpec, TraceRegistry,
    inspect_model_dir,
};
use rumlx_mlx::fast;
use rumlx_mlx::kernels::inkling2 as models;
use rumlx_mlx::kernels::moe::{MoeQuantBankView, MoeSharedExpertBundle, moe_routed_decode_verify};
use rumlx_mlx::metallib::{has_nax_jit_consecutive, metal_is_available};
use rumlx_mlx::nn::{
    Embedding, Linear, MaybeQuantizedEmbedding, MaybeQuantizedLinear, QuantizedEmbedding,
    QuantizedLinear, RmsNorm, RmsNormConfig, SharedMlp, SwitchGlu, SwitchLinear,
};
use rumlx_mlx::telemetry::{QmmDispatchMode, current_qmm_dispatch_mode};
use rumlx_mlx::{
    Dtype, LinearWeightKind, MlxArray, MlxError, QuantMode, SafetensorsLoader, eval, ops,
};
use serde_json::Value;

use crate::cache::StandardKvLlmCache;
use crate::config::{EosTokenId, LlmEffectiveParams};
use crate::qwen4::model::LogitsMode;
use crate::tokenizer::{HY_V3_EOS_ID, HyV3ChatAdapter, HyV3TemplateVariant};
use crate::traits::{LlmCache, LlmForwardOutput, LlmModel, LlmModelInfo, ModelChatAdapter};

// ============================================================================
// 1. Unified Configuration (`glm4_moe` + native `hy_v3`)
// ============================================================================

/// Unified checkpoint configuration supporting both `glm4_moe` (e.g. `Hy-MT3-30B-A3B`)
/// and native `hy_v3` (`HYV3ForCausalLM`) metadata layouts.
#[derive(Debug, Clone)]
pub struct Glm4MoeConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_shared_experts: usize,
    pub first_k_dense_replace: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
    pub scoring_func: String,
    pub topk_method: String,
    pub moe_router_enable_expert_bias: bool,
    pub use_qk_norm: bool,
    pub attention_bias: bool,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_scale: f32,
    pub partial_rotary_factor: f32,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub num_nextn_predict_layers: usize,
    pub enable_moe_fp32_combine: bool,
    pub enable_lm_head_fp32: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: Option<u32>,
    pub is_hy_v3_family: bool,
}

impl Glm4MoeConfig {
    pub fn from_model_dir(model_dir: &Path) -> Result<Self, MlxError> {
        let resolved = resolve_glm4_moe_dir(model_dir);
        let cfg_path = resolved.join("config.json");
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

        let get_usize = |keys: &[&str], default: usize| -> usize {
            for &k in keys {
                if let Some(v) = tc.get(k).or_else(|| root.get(k)).and_then(Value::as_u64) {
                    return v as usize;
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

        let model_type = tc
            .get("model_type")
            .or_else(|| root.get("model_type"))
            .and_then(Value::as_str)
            .unwrap_or("glm4_moe")
            .to_string();

        let is_hy_v3_family = model_type.eq_ignore_ascii_case("hy_v3")
            || model_type.eq_ignore_ascii_case("hunyuan_v3")
            || root.get("hy_v3_source").is_some_and(|v| !v.is_null());

        let vocab_size = get_usize(&["vocab_size"], 120_832);
        let hidden_size = get_usize(&["hidden_size"], 2048);
        let intermediate_size = get_usize(&["intermediate_size"], 6912);
        let moe_intermediate_size = get_usize(&["moe_intermediate_size", "expert_hidden_dim"], 768);
        let num_hidden_layers = get_usize(&["num_hidden_layers"], 48);
        let num_attention_heads = get_usize(&["num_attention_heads"], 32);
        let num_key_value_heads = get_usize(&["num_key_value_heads"], 4);
        let head_dim = get_usize(
            &["head_dim"],
            hidden_size / num_attention_heads.max(1),
        );
        let n_routed_experts = get_usize(&["n_routed_experts", "num_experts"], 128);
        let num_experts_per_tok = get_usize(&["num_experts_per_tok"], 8);
        let n_shared_experts = get_usize(&["n_shared_experts", "num_shared_experts"], 1);
        let first_k_dense_replace = get_usize(&["first_k_dense_replace"], 1);
        let n_group = get_usize(&["n_group"], 1).max(1);
        let topk_group = get_usize(&["topk_group"], 1).max(1);
        let routed_scaling_factor =
            get_f32(&["routed_scaling_factor", "router_scaling_factor"], 1.0);
        let norm_topk_prob = get_bool(&["norm_topk_prob", "route_norm"], true);

        let scoring_func = if let Some(s) = tc
            .get("scoring_func")
            .or_else(|| root.get("scoring_func"))
            .and_then(Value::as_str)
        {
            s.to_ascii_lowercase()
        } else if !get_bool(&["moe_router_use_sigmoid"], true) {
            "softmax".to_string()
        } else {
            "sigmoid".to_string()
        };

        let topk_method = tc
            .get("topk_method")
            .or_else(|| root.get("topk_method"))
            .and_then(Value::as_str)
            .unwrap_or("noaux_tc")
            .to_ascii_lowercase();

        let moe_router_enable_expert_bias = get_bool(&["moe_router_enable_expert_bias"], true);
        let use_qk_norm = get_bool(&["use_qk_norm", "qk_norm"], is_hy_v3_family);
        let attention_bias = get_bool(&["attention_bias"], false);
        let rms_norm_eps = get_f32(&["rms_norm_eps"], 1e-5);

        // Normalize both `rope_parameters.rope_theta` (`hy_v3`) and top-level `rope_theta` (`glm4_moe`)
        let rope_params = tc
            .get("rope_parameters")
            .or_else(|| root.get("rope_parameters"))
            .or_else(|| tc.get("rope_scaling"))
            .or_else(|| root.get("rope_scaling"))
            .filter(|v| v.is_object());
        let rope_theta = rope_params
            .and_then(|rp| rp.get("rope_theta").and_then(Value::as_f64))
            .map(|v| v as f32)
            .unwrap_or_else(|| get_f32(&["rope_theta"], 1_000_000.0));
        let rope_scale = match rope_params {
            Some(rp) => {
                let rtype = rp
                    .get("rope_type")
                    .or_else(|| rp.get("type"))
                    .and_then(Value::as_str)
                    .unwrap_or("default");
                if rtype.eq_ignore_ascii_case("linear") {
                    let factor = rp.get("factor").and_then(Value::as_f64).unwrap_or(1.0) as f32;
                    if factor > 0.0 { 1.0 / factor } else { 1.0 }
                } else {
                    1.0
                }
            }
            None => 1.0,
        };

        let partial_rotary_factor = get_f32(&["partial_rotary_factor"], 1.0).clamp(0.0, 1.0);
        let max_position_embeddings = get_usize(&["max_position_embeddings"], 262_144);
        let tie_word_embeddings = get_bool(&["tie_word_embeddings"], false);
        let num_nextn_predict_layers = get_usize(&["num_nextn_predict_layers"], 0);
        let enable_moe_fp32_combine = get_bool(&["enable_moe_fp32_combine"], false);
        let enable_lm_head_fp32 = get_bool(&["enable_lm_head_fp32"], false);

        let bos_token_id = tc
            .get("bos_token_id")
            .or_else(|| root.get("bos_token_id"))
            .and_then(Value::as_u64)
            .map(|v| v as u32);
        let pad_token_id = tc
            .get("pad_token_id")
            .or_else(|| root.get("pad_token_id"))
            .and_then(Value::as_u64)
            .map(|v| v as u32);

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
        if eos_token_ids.is_empty() && is_hy_v3_family {
            eos_token_ids.push(HY_V3_EOS_ID);
        }

        Ok(Self {
            model_type,
            vocab_size,
            hidden_size,
            intermediate_size,
            moe_intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            n_routed_experts,
            num_experts_per_tok,
            n_shared_experts,
            first_k_dense_replace,
            n_group,
            topk_group,
            routed_scaling_factor,
            norm_topk_prob,
            scoring_func,
            topk_method,
            moe_router_enable_expert_bias,
            use_qk_norm,
            attention_bias,
            rms_norm_eps,
            rope_theta,
            rope_scale,
            partial_rotary_factor,
            max_position_embeddings,
            tie_word_embeddings,
            num_nextn_predict_layers,
            enable_moe_fp32_combine,
            enable_lm_head_fp32,
            bos_token_id,
            eos_token_ids,
            pad_token_id,
            is_hy_v3_family,
        })
    }

    pub fn rotary_dim(&self) -> i32 {
        let raw = ((self.head_dim as f32) * self.partial_rotary_factor).round() as i32;
        let even = (raw / 2) * 2;
        even.clamp(2, self.head_dim as i32)
    }

    pub fn layer_is_moe(&self, layer_idx: usize) -> bool {
        layer_idx >= self.first_k_dense_replace && self.n_routed_experts > 0
    }
}

/// Resolves either a direct weights directory (containing `config.json`) or a 2-level
/// parent container (such as `Hy-MT3-30B-A3B-abliterated-MLX/`).
pub fn resolve_glm4_moe_dir(path: &Path) -> PathBuf {
    if path.join("config.json").is_file() {
        return path.to_path_buf();
    }
    if let Ok(Some(entry)) = inspect_model_dir(path) {
        return entry.path;
    }
    path.to_path_buf()
}

// ============================================================================
// 2. Strict Unbiased `noaux_tc` MoE Routing (FP32)
// ============================================================================

/// Exact FP32 unbiased `noaux_tc` MoE router shared by `glm4_moe` and native `hy_v3`:
/// 1. Computes `orig = sigmoid(logits_f32)` (or `softmax(logits_f32)` when `scoring_func == "softmax"`).
/// 2. Adds `e_score_correction_bias` strictly for Top-K selection (`scores_for_choice = orig + bias`),
///    optionally applying grouped top-2-sum group masking when `n_group > 1 && topk_group < n_group`.
/// 3. Gathers strictly **unbiased** `orig[inds]` (never `scores_for_choice[inds]`), normalizes
///    with `+ 1e-20` when `norm_topk_prob && top_k > 1`, and multiplies by `routed_scaling_factor`.
///
/// Input: `logits: [B, L, E]`, `e_score_correction_bias: [E]` (both cast to `Float32` if needed).
/// Output: `(indices: [B, L, top_k] UInt32, weights: [B, L, top_k] Float32)`.
#[allow(clippy::too_many_arguments, non_snake_case)]
pub fn noaux_tc_route_f32(
    logits: &MlxArray,
    e_score_correction_bias: &MlxArray,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
    scoring_func: &str,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let sh = logits.shape();
    if sh.len() != 3 {
        return Err(MlxError::ShapeMismatch(format!(
            "noaux_tc_route_f32 expects 3D [B, L, E] logits, got {sh:?}"
        )));
    }
    let (B, L, E) = (sh[0], sh[1], sh[2]);
    let k_i32 = top_k as i32;
    if k_i32 <= 0 || k_i32 > E {
        return Err(MlxError::InvalidArg(format!(
            "noaux_tc_route_f32 invalid top_k={top_k} for E={E}"
        )));
    }

    let logits_f32 = if logits.dtype() == Dtype::Float32 {
        logits.clone()
    } else {
        logits.astype(Dtype::Float32)?
    };
    let bias_f32 = if e_score_correction_bias.dtype() == Dtype::Float32 {
        e_score_correction_bias.clone()
    } else {
        e_score_correction_bias.astype(Dtype::Float32)?
    };

    let use_sigmoid = !scoring_func.eq_ignore_ascii_case("softmax");
    let use_grouped = n_group > 1 && topk_group < n_group;

    // Fast 1-launch Metal 3.2 kernel path (exact FP32 `sigmoid + bias` select, unbiased
    // `orig / (sum + 1e-20) * routed_scaling_factor`, matching `hy_v3_model.py:expert_select`
    // bit-for-bit on real Hy-MT3 `E=128, K=8` and native Hy-V3 `E=192, K=8`).
    if use_sigmoid
        && norm_topk_prob
        && top_k > 1
        && !use_grouped
        && E <= 512
        && k_i32 <= 16
        && metal_is_available()
    {
        let n_rows = B * L;
        let logits_2d = logits_f32.reshape(&[n_rows, E])?;
        let (inds_2d, weights_2d) =
            models::inkling2_route_topk(&logits_2d, &bias_f32, k_i32, routed_scaling_factor)?;
        return Ok((
            inds_2d.reshape(&[B, L, k_i32])?,
            weights_2d.reshape(&[B, L, k_i32])?,
        ));
    }

    // General FP32 MLX-ops path: handles multi-group `n_group > 1 && topk_group < n_group`,
    // `norm_topk_prob == false`, `top_k == 1`, `scoring_func == "softmax"`, and `E > 512`.
    let orig_scores = if use_sigmoid {
        ops::sigmoid(&logits_f32)?
    } else {
        ops::softmax_axis(&logits_f32, -1, true)?
    };
    let mut scores_for_choice = ops::add(&orig_scores, &bias_f32)?;

    if use_grouped {
        let ng = n_group as i32;
        if E % ng != 0 {
            return Err(MlxError::InvalidArg(format!(
                "noaux_tc_route_f32: num_experts ({E}) must be divisible by n_group ({ng})"
            )));
        }
        let per_group = E / ng;
        let tg = (topk_group as i32).clamp(1, ng);
        let grouped = scores_for_choice.reshape(&[B, L, ng, per_group])?;
        let top2_k = 2.min(per_group);
        let group_scores = ops::topk_axis(&grouped, top2_k, -1)?.sum_axis(-1, false)?; // [B, L, ng]
        let neg_gs = group_scores.neg()?;
        let top_groups = ops::argpartition_axis(&neg_gs, tg - 1, -1)?
            .slice_axis(-1, 0, tg)?
            .astype(Dtype::Int32)?; // [B, L, tg]
        let group_ids = ops::arange(0.0, ng as f64, 1.0, Dtype::Int32)?.reshape(&[1, 1, ng, 1])?;
        let eq = ops::equal(&group_ids, &top_groups.expand_dims(-2)?)?.astype(Dtype::Float32)?;
        let allowed = ops::greater(&eq.sum_axis(-1, true)?, &MlxArray::from_f32(0.0))?; // [B, L, ng, 1]
        let mask = ops::broadcast_to(&allowed, &[B, L, ng, per_group])?;
        let neg_inf = MlxArray::from_f32(f32::NEG_INFINITY);
        let masked = ops::where_cond(&mask, &grouped, &neg_inf)?;
        scores_for_choice = masked.reshape(&[B, L, E])?;
    }

    let neg_choice = scores_for_choice.neg()?;
    let part = ops::argpartition_axis(&neg_choice, k_i32 - 1, -1)?;
    let inds_unsorted = part.slice_axis(-1, 0, k_i32)?;
    // Deterministic descending order within the selected top-k slice
    let top_choice_vals = ops::take_along_axis(&scores_for_choice, &inds_unsorted, -1)?;
    let local_order = ops::argsort_axis(&top_choice_vals.neg()?, -1)?;
    let inds = ops::take_along_axis(&inds_unsorted, &local_order, -1)?.astype(Dtype::UInt32)?;

    // Gather strictly UNBIASED `orig_scores[inds]`!
    let selected = ops::take_along_axis(&orig_scores, &inds, -1)?;
    let normalized = if norm_topk_prob && top_k > 1 {
        let denom = selected
            .sum_axis(-1, true)?
            .add(&MlxArray::from_f32(1e-20))?;
        ops::divide(&selected, &denom)?
    } else {
        selected
    };
    let weights = ops::multiply(&normalized, &MlxArray::from_f32(routed_scaling_factor))?;
    Ok((inds, weights))
}

// ============================================================================
// 3. Static DAG Graph Spec (`48 layers / 128 experts`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct Glm4MoeGraphNodeIds {
    pub embed: usize,
    pub layers: Vec<usize>,
    pub lm_head: usize,
}

pub fn build_glm4_moe_graph_spec(
    model_id: &str,
    cfg: &Glm4MoeConfig,
) -> (ModelGraphSpec, Glm4MoeGraphNodeIds) {
    let mut nodes = Vec::with_capacity(cfg.num_hidden_layers + 2);
    let mut edges = Vec::with_capacity(cfg.num_hidden_layers + 1);

    let embed_id = 0usize;
    nodes.push(GraphNode {
        id: embed_id,
        label: "Token Embedding".to_string(),
        stage: "input".to_string(),
        layer_idx: None,
        layer_type: "embedding".to_string(),
        num_experts: None,
        top_k: None,
    });

    let mut layer_ids = Vec::with_capacity(cfg.num_hidden_layers);
    let mut prev_id = embed_id;
    for l in 0..cfg.num_hidden_layers {
        let id = nodes.len();
        let is_moe = cfg.layer_is_moe(l);
        let (label, layer_type, num_experts, top_k) = if is_moe {
            (
                format!(
                    "L{l:02} GQA + MoE ({}E/{}A)",
                    cfg.n_routed_experts, cfg.num_experts_per_tok
                ),
                "glm4_moe".to_string(),
                Some(cfg.n_routed_experts),
                Some(cfg.num_experts_per_tok),
            )
        } else {
            (
                format!("L{l:02} GQA + Dense MLP"),
                "glm4_dense".to_string(),
                None,
                None,
            )
        };
        nodes.push(GraphNode {
            id,
            label,
            stage: "decoder".to_string(),
            layer_idx: Some(l),
            layer_type,
            num_experts,
            top_k,
        });
        edges.push(GraphEdge {
            from: prev_id,
            to: id,
            label: None,
        });
        layer_ids.push(id);
        prev_id = id;
    }

    let lm_head_id = nodes.len();
    nodes.push(GraphNode {
        id: lm_head_id,
        label: "Final RMSNorm + LM Head".to_string(),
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

    let spec = ModelGraphSpec {
        model_id: model_id.to_string(),
        arch: ArchitectureId::Glm4MoeHyV3.to_string(),
        nodes,
        edges,
    };
    (
        spec,
        Glm4MoeGraphNodeIds {
            embed: embed_id,
            layers: layer_ids,
            lm_head: lm_head_id,
        },
    )
}

// ============================================================================
// 4. Real Checkpoint Layout & Mixed-Quantization Audit
// ============================================================================

/// Zero-GPU-allocation structural audit report for a `glm4_moe` / `hy_v3` safetensors checkpoint.
#[derive(Debug, Clone)]
pub struct Glm4MoeCheckpointAuditReport {
    pub model_dir: PathBuf,
    pub total_keys: usize,
    pub mapped_keys: usize,
    pub skipped_mtp_keys: usize,
    pub missing_keys: Vec<String>,
    pub unmapped_keys: Vec<String>,
    pub shape_mismatches: Vec<String>,
    pub quant_mismatches: Vec<String>,
    pub num_layers: usize,
    pub first_k_dense_replace: usize,
    pub num_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub use_qk_norm: bool,
    pub routed_scaling_factor: f32,
    pub eos_token_ids: Vec<u32>,
    pub bit_width_counts: BTreeMap<i32, usize>,
}

#[allow(clippy::too_many_arguments)]
fn check_linear_module_audit(
    loader: &SafetensorsLoader,
    prefix: &str,
    expected_out: i32,
    expected_in: i32,
    expected_experts: Option<i32>,
    mapped: &mut HashSet<String>,
    missing: &mut Vec<String>,
    shape_mismatches: &mut Vec<String>,
    quant_mismatches: &mut Vec<String>,
    bit_counts: &mut BTreeMap<i32, usize>,
) {
    let w_key = format!("{prefix}.weight");
    if !loader.contains(&w_key) {
        missing.push(w_key);
        return;
    }
    mapped.insert(w_key.clone());
    if loader.contains(&format!("{prefix}.bias")) {
        mapped.insert(format!("{prefix}.bias"));
    }
    match loader.inspect_linear(prefix) {
        Ok(LinearWeightKind::Dense { shape, .. }) => {
            let want = match expected_experts {
                Some(e) => vec![e, expected_out, expected_in],
                None => vec![expected_out, expected_in],
            };
            if shape != want {
                shape_mismatches.push(format!("{w_key}: got {shape:?}, want {want:?}"));
            }
        }
        Ok(LinearWeightKind::Quantized {
            bits,
            group_size,
            packed_shape,
            scales_shape,
            has_biases,
            has_global_scale,
            ..
        }) => {
            mapped.insert(format!("{prefix}.scales"));
            if has_biases {
                mapped.insert(format!("{prefix}.biases"));
            }
            if has_global_scale {
                mapped.insert(format!("{prefix}.global_scale"));
            }
            *bit_counts.entry(bits).or_insert(0) += 1;
            let expected_groups = expected_in / group_size.max(1);
            let expected_packed = (expected_in * bits) / 32;
            let want_w = match expected_experts {
                Some(e) => vec![e, expected_out, expected_packed],
                None => vec![expected_out, expected_packed],
            };
            let want_s = match expected_experts {
                Some(e) => vec![e, expected_out, expected_groups],
                None => vec![expected_out, expected_groups],
            };
            if packed_shape != want_w {
                shape_mismatches.push(format!(
                    "{w_key}: packed got {packed_shape:?}, want {want_w:?} (bits={bits}, gs={group_size})"
                ));
            }
            if scales_shape != want_s {
                shape_mismatches.push(format!(
                    "{prefix}.scales: got {scales_shape:?}, want {want_s:?}"
                ));
            }
        }
        Ok(other) => {
            quant_mismatches.push(format!("{prefix}: unexpected carrier {other:?}"));
        }
        Err(e) => {
            quant_mismatches.push(format!("{prefix}: {e}"));
        }
    }
}

fn check_1d_norm_audit(
    loader: &SafetensorsLoader,
    key: &str,
    expected_dim: i32,
    mapped: &mut HashSet<String>,
    missing: &mut Vec<String>,
    shape_mismatches: &mut Vec<String>,
) {
    match loader.tensor_meta(key) {
        Some(meta) => {
            mapped.insert(key.to_string());
            if meta.shape != [expected_dim] {
                shape_mismatches.push(format!("{key}: got {:?}, want [{expected_dim}]", meta.shape));
            }
        }
        None => missing.push(key.to_string()),
    }
}

/// Audits every tensor key, shape, and quantization specification in a `glm4_moe` / `hy_v3`
/// checkpoint directory without allocating GPU tensors.
pub fn validate_glm4_moe_checkpoint_layout(
    model_dir: &Path,
) -> Result<Glm4MoeCheckpointAuditReport, MlxError> {
    let resolved = resolve_glm4_moe_dir(model_dir);
    let cfg = Glm4MoeConfig::from_model_dir(&resolved)?;
    let loader = SafetensorsLoader::open(&resolved)?;

    let mut mapped: HashSet<String> = HashSet::with_capacity(loader.len());
    let mut missing: Vec<String> = Vec::new();
    let mut shape_mismatches: Vec<String> = Vec::new();
    let mut quant_mismatches: Vec<String> = Vec::new();
    let mut bit_width_counts: BTreeMap<i32, usize> = BTreeMap::new();

    let h = cfg.hidden_size as i32;
    let v = cfg.vocab_size as i32;
    let q_dim = (cfg.num_attention_heads * cfg.head_dim) as i32;
    let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as i32;
    let hd = cfg.head_dim as i32;
    let inter = cfg.intermediate_size as i32;
    let moe_inter = cfg.moe_intermediate_size as i32;
    let shared_inter = (cfg.moe_intermediate_size * cfg.n_shared_experts.max(1)) as i32;
    let n_exp = cfg.n_routed_experts as i32;

    // Top-level tensors
    check_linear_module_audit(
        &loader,
        "model.embed_tokens",
        v,
        h,
        None,
        &mut mapped,
        &mut missing,
        &mut shape_mismatches,
        &mut quant_mismatches,
        &mut bit_width_counts,
    );
    check_1d_norm_audit(
        &loader,
        "model.norm.weight",
        h,
        &mut mapped,
        &mut missing,
        &mut shape_mismatches,
    );
    if !cfg.tie_word_embeddings || loader.has_linear("lm_head") {
        check_linear_module_audit(
            &loader,
            "lm_head",
            v,
            h,
            None,
            &mut mapped,
            &mut missing,
            &mut shape_mismatches,
            &mut quant_mismatches,
            &mut bit_width_counts,
        );
    }

    // Per-layer tensors
    for l in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{l}");
        check_1d_norm_audit(
            &loader,
            &format!("{p}.input_layernorm.weight"),
            h,
            &mut mapped,
            &mut missing,
            &mut shape_mismatches,
        );
        check_1d_norm_audit(
            &loader,
            &format!("{p}.post_attention_layernorm.weight"),
            h,
            &mut mapped,
            &mut missing,
            &mut shape_mismatches,
        );
        check_linear_module_audit(
            &loader,
            &format!("{p}.self_attn.q_proj"),
            q_dim,
            h,
            None,
            &mut mapped,
            &mut missing,
            &mut shape_mismatches,
            &mut quant_mismatches,
            &mut bit_width_counts,
        );
        check_linear_module_audit(
            &loader,
            &format!("{p}.self_attn.k_proj"),
            kv_dim,
            h,
            None,
            &mut mapped,
            &mut missing,
            &mut shape_mismatches,
            &mut quant_mismatches,
            &mut bit_width_counts,
        );
        check_linear_module_audit(
            &loader,
            &format!("{p}.self_attn.v_proj"),
            kv_dim,
            h,
            None,
            &mut mapped,
            &mut missing,
            &mut shape_mismatches,
            &mut quant_mismatches,
            &mut bit_width_counts,
        );
        check_linear_module_audit(
            &loader,
            &format!("{p}.self_attn.o_proj"),
            h,
            q_dim,
            None,
            &mut mapped,
            &mut missing,
            &mut shape_mismatches,
            &mut quant_mismatches,
            &mut bit_width_counts,
        );
        if cfg.use_qk_norm
            || loader.contains(&format!("{p}.self_attn.q_norm.weight"))
            || loader.contains(&format!("{p}.self_attn.k_norm.weight"))
        {
            check_1d_norm_audit(
                &loader,
                &format!("{p}.self_attn.q_norm.weight"),
                hd,
                &mut mapped,
                &mut missing,
                &mut shape_mismatches,
            );
            check_1d_norm_audit(
                &loader,
                &format!("{p}.self_attn.k_norm.weight"),
                hd,
                &mut mapped,
                &mut missing,
                &mut shape_mismatches,
            );
        }

        if !cfg.layer_is_moe(l) {
            for (proj, out_d, in_d) in [
                ("gate_proj", inter, h),
                ("up_proj", inter, h),
                ("down_proj", h, inter),
            ] {
                check_linear_module_audit(
                    &loader,
                    &format!("{p}.mlp.{proj}"),
                    out_d,
                    in_d,
                    None,
                    &mut mapped,
                    &mut missing,
                    &mut shape_mismatches,
                    &mut quant_mismatches,
                    &mut bit_width_counts,
                );
            }
        } else {
            // Router gate (`glm4_moe`: `mlp.gate`, native `hy_v3`: `mlp.router.gate`)
            let gate_prefix = if loader.has_linear(&format!("{p}.mlp.gate")) {
                format!("{p}.mlp.gate")
            } else {
                format!("{p}.mlp.router.gate")
            };
            check_linear_module_audit(
                &loader,
                &gate_prefix,
                n_exp,
                h,
                None,
                &mut mapped,
                &mut missing,
                &mut shape_mismatches,
                &mut quant_mismatches,
                &mut bit_width_counts,
            );

            // Router bias (`e_score_correction_bias`, `router.expert_bias`, or `mlp.expert_bias`)
            let bias_candidates = [
                format!("{p}.mlp.gate.e_score_correction_bias"),
                format!("{p}.mlp.router.expert_bias"),
                format!("{p}.mlp.expert_bias"),
            ];
            if let Some(bk) = bias_candidates.iter().find(|k| loader.contains(k)) {
                check_1d_norm_audit(
                    &loader,
                    bk,
                    n_exp,
                    &mut mapped,
                    &mut missing,
                    &mut shape_mismatches,
                );
            } else if cfg.moe_router_enable_expert_bias {
                missing.push(bias_candidates[0].clone());
            }

            // Routed experts: stacked `switch_mlp.*` or unstacked `experts.{0..E-1}.*`
            if loader.has_linear(&format!("{p}.mlp.switch_mlp.gate_proj")) {
                for (proj, out_d, in_d) in [
                    ("gate_proj", moe_inter, h),
                    ("up_proj", moe_inter, h),
                    ("down_proj", h, moe_inter),
                ] {
                    check_linear_module_audit(
                        &loader,
                        &format!("{p}.mlp.switch_mlp.{proj}"),
                        out_d,
                        in_d,
                        Some(n_exp),
                        &mut mapped,
                        &mut missing,
                        &mut shape_mismatches,
                        &mut quant_mismatches,
                        &mut bit_width_counts,
                    );
                }
            } else {
                for e in 0..cfg.n_routed_experts {
                    for (proj, out_d, in_d) in [
                        ("gate_proj", moe_inter, h),
                        ("up_proj", moe_inter, h),
                        ("down_proj", h, moe_inter),
                    ] {
                        check_linear_module_audit(
                            &loader,
                            &format!("{p}.mlp.experts.{e}.{proj}"),
                            out_d,
                            in_d,
                            None,
                            &mut mapped,
                            &mut missing,
                            &mut shape_mismatches,
                            &mut quant_mismatches,
                            &mut bit_width_counts,
                        );
                    }
                }
            }

            // Shared experts (`shared_experts` plural, `shared_expert` singular, or `shared_mlp`)
            if cfg.n_shared_experts > 0 {
                let shared_prefix = [
                    format!("{p}.mlp.shared_experts"),
                    format!("{p}.mlp.shared_expert"),
                    format!("{p}.mlp.shared_mlp"),
                ]
                .into_iter()
                .find(|cand| loader.has_linear(&format!("{cand}.gate_proj")))
                .unwrap_or_else(|| format!("{p}.mlp.shared_experts"));
                for (proj, out_d, in_d) in [
                    ("gate_proj", shared_inter, h),
                    ("up_proj", shared_inter, h),
                    ("down_proj", h, shared_inter),
                ] {
                    check_linear_module_audit(
                        &loader,
                        &format!("{shared_prefix}.{proj}"),
                        out_d,
                        in_d,
                        None,
                        &mut mapped,
                        &mut missing,
                        &mut shape_mismatches,
                        &mut quant_mismatches,
                        &mut bit_width_counts,
                    );
                }
            }
        }
    }

    // Account for optional skipped `hy_v3` MTP layers (`model.layers.{num_hidden_layers + i}.*`)
    let mut skipped_mtp_keys = 0usize;
    let mut unmapped_keys = Vec::new();
    for k in loader.keys() {
        if mapped.contains(k) {
            continue;
        }
        let is_mtp_layer = (0..cfg.num_nextn_predict_layers)
            .any(|i| k.starts_with(&format!("model.layers.{}.", cfg.num_hidden_layers + i)));
        if is_mtp_layer {
            skipped_mtp_keys += 1;
        } else {
            unmapped_keys.push(k.to_string());
        }
    }
    unmapped_keys.sort();
    missing.sort();

    Ok(Glm4MoeCheckpointAuditReport {
        model_dir: resolved,
        total_keys: loader.len(),
        mapped_keys: mapped.len(),
        skipped_mtp_keys,
        missing_keys: missing,
        unmapped_keys,
        shape_mismatches,
        quant_mismatches,
        num_layers: cfg.num_hidden_layers,
        first_k_dense_replace: cfg.first_k_dense_replace,
        num_routed_experts: cfg.n_routed_experts,
        num_experts_per_tok: cfg.num_experts_per_tok,
        use_qk_norm: cfg.use_qk_norm,
        routed_scaling_factor: cfg.routed_scaling_factor,
        eos_token_ids: cfg.eos_token_ids,
        bit_width_counts,
    })
}

// ============================================================================
// 5. Model Blocks (GQA Attention + Dense MLP + Unbiased `noaux_tc` MoE)
// ============================================================================

#[derive(Debug)]
struct Glm4MoeAttention {
    q_proj: MaybeQuantizedLinear,
    k_proj: MaybeQuantizedLinear,
    v_proj: MaybeQuantizedLinear,
    o_proj: MaybeQuantizedLinear,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    rotary_dim: i32,
    rope_theta: f32,
    rope_scale: f32,
    scale: f32,
}

impl Glm4MoeAttention {
    fn forward(
        &self,
        x: &MlxArray,
        kv_cache: &mut rumlx_mlx::KvCache,
        causal_mask: Option<&MlxArray>,
    ) -> Result<MlxArray, MlxError> {
        let sh = x.shape();
        let (b, l) = (sh[0], sh[1]);

        let qkv = MaybeQuantizedLinear::grouped_forward(
            &[&self.q_proj, &self.k_proj, &self.v_proj],
            x,
        )?;
        let mut q = qkv[0].reshape(&[b, l, self.n_heads, self.head_dim])?;
        let mut k = qkv[1].reshape(&[b, l, self.n_kv_heads, self.head_dim])?;
        let v = qkv[2].reshape(&[b, l, self.n_kv_heads, self.head_dim])?;

        if let Some(ref qn) = self.q_norm {
            q = qn.forward(&q)?;
        }
        if let Some(ref kn) = self.k_norm {
            k = kn.forward(&k)?;
        }

        let q = q.transpose_axes(&[0, 2, 1, 3])?;
        let k = k.transpose_axes(&[0, 2, 1, 3])?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;

        let offset = kv_cache.offset as i32;
        let q = fast::rope(
            &q,
            self.rotary_dim,
            false,
            Some(self.rope_theta),
            self.rope_scale,
            offset,
            None,
        )?;
        let k = fast::rope(
            &k,
            self.rotary_dim,
            false,
            Some(self.rope_theta),
            self.rope_scale,
            offset,
            None,
        )?;

        let (keys, values) = kv_cache.update_and_fetch(&k, &v)?;
        let attn = if l <= 1 {
            fast::scaled_dot_product_attention(&q, &keys, &values, self.scale, "", None, None)?
        } else if offset == 0 {
            fast::scaled_dot_product_attention(
                &q,
                &keys,
                &values,
                self.scale,
                "causal",
                None,
                None,
            )?
        } else {
            let owned_mask;
            let mask_ref = match causal_mask {
                Some(m) => m,
                None => {
                    owned_mask = crate::qwen4::qsa::create_causal_bool_mask(l, offset, offset + l)?;
                    &owned_mask
                }
            };
            fast::scaled_dot_product_attention(
                &q,
                &keys,
                &values,
                self.scale,
                "array",
                Some(mask_ref),
                None,
            )?
        };
        let ctx = attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, l, self.n_heads * self.head_dim])?;
        self.o_proj.forward(&ctx)
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.q_proj.collect_eval_arrays(out);
        self.k_proj.collect_eval_arrays(out);
        self.v_proj.collect_eval_arrays(out);
        self.o_proj.collect_eval_arrays(out);
        if let Some(ref qn) = self.q_norm {
            out.push(&qn.weight);
        }
        if let Some(ref kn) = self.k_norm {
            out.push(&kn.weight);
        }
    }
}

#[derive(Debug)]
struct Glm4MoeBlock {
    /// Pre-transposed FP32 router weight `[hidden_size, num_experts]` so router matmul
    /// executes in exact `Float32`, preventing BF16 rounding flips on tight 128E/192E margins.
    gate_weight_f32_t: MlxArray,
    /// FP32 `e_score_correction_bias` / `expert_bias` `[num_experts]` used ONLY for Top-K choice.
    e_score_correction_bias: MlxArray,
    switch_mlp: SwitchGlu,
    shared_experts: Option<SharedMlp>,
    num_experts: usize,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
    scoring_func: String,
    fp32_combine: bool,
}

impl Glm4MoeBlock {
    #[allow(non_snake_case)]
    fn forward(&self, x: &MlxArray) -> Result<(MlxArray, MlxArray), MlxError> {
        let sh = x.shape();
        let (B, L) = (sh[0], sh[1]);
        let M = B * L;
        let input_dtype = x.dtype();

        // 1. Strict FP32 router projection + unbiased `noaux_tc` routing
        let x_f32 = if input_dtype == Dtype::Float32 {
            x.clone()
        } else {
            x.astype(Dtype::Float32)?
        };
        let router_logits = x_f32.matmul(&self.gate_weight_f32_t)?;
        let (indices, weights) = noaux_tc_route_f32(
            &router_logits,
            &self.e_score_correction_bias,
            self.top_k,
            self.n_group,
            self.topk_group,
            self.norm_topk_prob,
            self.routed_scaling_factor,
            &self.scoring_func,
        )?;

        let shared_bundle = match &self.shared_experts {
            Some(SharedMlp {
                gate_proj: MaybeQuantizedLinear::Quantized(sg),
                up_proj: MaybeQuantizedLinear::Quantized(su),
                down_proj: MaybeQuantizedLinear::Quantized(sd),
                gate_up_proj: None,
            }) => Some(MoeSharedExpertBundle {
                gate_proj: sg.into(),
                up_proj: su.into(),
                down_proj: sd.into(),
                shared_gate: None,
            }),
            _ => None,
        };

        // 2. M5/M6 NAX segmented single-expert MoE prefill fast path (`M >= 64`)
        if M >= 64
            && !self.fp32_combine
            && current_qmm_dispatch_mode() != QmmDispatchMode::VerifyRowExact
            && has_nax_jit_consecutive()
            && let Some(routed) = self.switch_mlp.forward_weighted_m5_nax(
                x,
                &indices,
                &weights,
                self.num_experts as i32,
            )?
        {
            let hidden = match &self.shared_experts {
                Some(shared) => routed.add(&shared.forward(x)?)?,
                None => routed,
            };
            return Ok((hidden, indices));
        }

        // 3. 2-Launch fused Metal decode/verify fast path (`M <= 16`) with folded `shared_experts`
        if M <= 16
            && self.switch_mlp.is_gate_up_fused()
            && let (Some(gu_view), Some(down_view)) = (
                switch_linear_quant_bank_view(&self.switch_mlp.gate_proj),
                switch_linear_quant_bank_view(&self.switch_mlp.down_proj),
            )
        {
            if self.shared_experts.is_none() || shared_bundle.is_some() {
                if let Some(fused_out) = moe_routed_decode_verify(
                    x,
                    &indices,
                    &weights,
                    &gu_view,
                    &down_view,
                    shared_bundle.as_ref(),
                )? {
                    return Ok((fused_out, indices));
                }
            } else if let Some(routed) =
                moe_routed_decode_verify(x, &indices, &weights, &gu_view, &down_view, None)?
            {
                let hidden = match &self.shared_experts {
                    Some(shared) => routed.add(&shared.forward(x)?)?,
                    None => routed,
                };
                return Ok((hidden, indices));
            }
        }

        // 4. General routed SwitchGLU + optional shared_experts combine
        let routed = if M * (self.top_k as i32) >= 64 && !self.fp32_combine {
            self.switch_mlp
                .forward_weighted_prefill(x, &indices, &weights)?
        } else {
            let expert_out = self.switch_mlp.forward(x, &indices)?; // [B, L, K, H]
            let w_exp = weights.astype(Dtype::Float32)?.expand_dims(-1)?;
            let combined_f32 = expert_out
                .astype(Dtype::Float32)?
                .mul(&w_exp)?
                .sum_axis(-2, false)?;
            if self.fp32_combine {
                combined_f32
            } else {
                combined_f32.astype(input_dtype)?
            }
        };

        let hidden = match &self.shared_experts {
            Some(shared) => {
                let sh_out = shared.forward(x)?;
                if self.fp32_combine {
                    routed
                        .add(&sh_out.astype(Dtype::Float32)?)?
                        .astype(input_dtype)?
                } else {
                    routed.add(&sh_out)?
                }
            }
            None => {
                if self.fp32_combine {
                    routed.astype(input_dtype)?
                } else {
                    routed
                }
            }
        };
        Ok((hidden, indices))
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.gate_weight_f32_t);
        out.push(&self.e_score_correction_bias);
        collect_switch_linear_eval_arrays(&self.switch_mlp.gate_proj, out);
        collect_switch_linear_eval_arrays(&self.switch_mlp.up_proj, out);
        collect_switch_linear_eval_arrays(&self.switch_mlp.down_proj, out);
        if let Some(ref sh) = self.shared_experts {
            sh.gate_proj.collect_eval_arrays(out);
            sh.up_proj.collect_eval_arrays(out);
            sh.down_proj.collect_eval_arrays(out);
            if let Some(ref gu) = sh.gate_up_proj {
                gu.collect_eval_arrays(out);
            }
        }
    }
}

fn switch_linear_quant_bank_view(sw: &SwitchLinear) -> Option<MoeQuantBankView<'_>> {
    match sw {
        SwitchLinear::QuantizedWithViews {
            weight,
            scales,
            views,
            group_size,
            bits,
            mode,
            ..
        } if *mode == QuantMode::Affine => {
            let biases_view = views.biases_view1.as_ref()?;
            let out_dims = weight.dim(1);
            let in_dims = scales.dim(2) * *group_size;
            Some(MoeQuantBankView {
                weight_view: &views.weight_view1,
                scales_view: &views.scales_view1,
                biases_view,
                group_size: *group_size,
                bits: *bits,
                out_dims,
                in_dims,
            })
        }
        SwitchLinear::Quantized {
            weight,
            scales,
            biases,
            group_size,
            bits,
            mode,
            ..
        } if *mode == QuantMode::Affine => {
            let biases_view = biases.as_ref()?;
            let out_dims = weight.dim(1);
            let in_dims = scales.dim(2) * *group_size;
            Some(MoeQuantBankView {
                weight_view: weight,
                scales_view: scales,
                biases_view,
                group_size: *group_size,
                bits: *bits,
                out_dims,
                in_dims,
            })
        }
        _ => None,
    }
}

fn collect_switch_linear_eval_arrays<'a>(sw: &'a SwitchLinear, out: &mut Vec<&'a MlxArray>) {
    match sw {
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
        SwitchLinear::FusedIntoGate
        | SwitchLinear::Gguf(_)
        | SwitchLinear::Oqh(_)
        | SwitchLinear::Trellis(_)
        | SwitchLinear::Offload(_) => {}
    }
}

#[derive(Debug)]
enum Glm4MoeFfn {
    Dense(Box<SharedMlp>),
    MoE(Box<Glm4MoeBlock>),
}

#[derive(Debug)]
struct Glm4MoeDecoderLayer {
    input_layernorm: RmsNorm,
    self_attn: Glm4MoeAttention,
    post_attention_layernorm: RmsNorm,
    mlp: Glm4MoeFfn,
}

impl Glm4MoeDecoderLayer {
    fn forward(
        &self,
        x: &MlxArray,
        kv_cache: &mut rumlx_mlx::KvCache,
        causal_mask: Option<&MlxArray>,
    ) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
        let h_norm = self.input_layernorm.forward(x)?;
        let attn_out = self.self_attn.forward(&h_norm, kv_cache, causal_mask)?;
        let h = x.add(&attn_out)?;
        let m_in = self.post_attention_layernorm.forward(&h)?;
        let (mlp_out, expert_inds) = match &self.mlp {
            Glm4MoeFfn::Dense(mlp) => (mlp.forward(&m_in)?, None),
            Glm4MoeFfn::MoE(moe) => {
                let (out, inds) = moe.forward(&m_in)?;
                (out, Some(inds))
            }
        };
        Ok((h.add(&mlp_out)?, expert_inds))
    }

    fn eval_weights(&self) -> Result<(), MlxError> {
        let mut refs: Vec<&MlxArray> = Vec::with_capacity(32);
        refs.push(&self.input_layernorm.weight);
        refs.push(&self.post_attention_layernorm.weight);
        self.self_attn.collect_eval_arrays(&mut refs);
        match &self.mlp {
            Glm4MoeFfn::Dense(mlp) => {
                mlp.gate_proj.collect_eval_arrays(&mut refs);
                mlp.up_proj.collect_eval_arrays(&mut refs);
                mlp.down_proj.collect_eval_arrays(&mut refs);
            }
            Glm4MoeFfn::MoE(moe) => moe.collect_eval_arrays(&mut refs),
        }
        eval(&refs)
    }
}

// ============================================================================
// 6. Weight Loading Helpers (Stacked + Unstacked `hy_v3` + FP32 Router)
// ============================================================================

fn load_router_weight_f32_transposed(
    loader: &SafetensorsLoader,
    prefix: &str,
) -> Result<MlxArray, MlxError> {
    let lin = loader.load_linear(prefix)?;
    let w_f32 = match lin {
        MaybeQuantizedLinear::Dense(d) => d.weight.astype(Dtype::Float32)?,
        MaybeQuantizedLinear::Quantized(q) => q.dequantize(Some(Dtype::Float32))?,
        MaybeQuantizedLinear::Oqh(o) => o.dequantize()?.astype(Dtype::Float32)?,
        other => {
            return Err(MlxError::InvalidArg(format!(
                "unsupported router gate carrier at '{prefix}': {other:?}"
            )));
        }
    };
    w_f32.transpose()?.contiguous()
}

fn load_stacked_or_unstacked_switch_linear(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    proj_name: &str,
    num_experts: usize,
) -> Result<SwitchLinear, MlxError> {
    let stacked = format!("{layer_prefix}.mlp.switch_mlp.{proj_name}");
    if loader.has_linear(&stacked) {
        return loader.load_switch_linear(&stacked);
    }

    let first_unstacked = format!("{layer_prefix}.mlp.experts.0.{proj_name}");
    match loader.inspect_linear(&first_unstacked)? {
        LinearWeightKind::Dense { .. } => {
            let mut ws = Vec::with_capacity(num_experts);
            for e in 0..num_experts {
                ws.push(loader.load_tensor(&format!(
                    "{layer_prefix}.mlp.experts.{e}.{proj_name}.weight"
                ))?);
            }
            let refs: Vec<&MlxArray> = ws.iter().collect();
            let stacked_w = ops::stack(&refs, 0)?;
            SwitchLinear::from_dense_weight(stacked_w)
        }
        LinearWeightKind::Quantized {
            bits,
            group_size,
            mode,
            has_biases,
            ..
        } => {
            let mut ws = Vec::with_capacity(num_experts);
            let mut ss = Vec::with_capacity(num_experts);
            let mut bs = Vec::with_capacity(if has_biases { num_experts } else { 0 });
            for e in 0..num_experts {
                let ep = format!("{layer_prefix}.mlp.experts.{e}.{proj_name}");
                ws.push(loader.load_tensor(&format!("{ep}.weight"))?);
                ss.push(loader.load_tensor(&format!("{ep}.scales"))?);
                if has_biases {
                    bs.push(loader.load_tensor(&format!("{ep}.biases"))?);
                }
            }
            let w_refs: Vec<&MlxArray> = ws.iter().collect();
            let s_refs: Vec<&MlxArray> = ss.iter().collect();
            let w = ops::stack(&w_refs, 0)?;
            let s = ops::stack(&s_refs, 0)?;
            let b = if has_biases {
                let b_refs: Vec<&MlxArray> = bs.iter().collect();
                Some(ops::stack(&b_refs, 0)?)
            } else {
                None
            };
            Ok(SwitchLinear::from_quantized(w, s, b, group_size, bits, mode))
        }
        other => Err(MlxError::InvalidArg(format!(
            "unsupported unstacked expert carrier at '{first_unstacked}': {other:?}"
        ))),
    }
}

fn load_shared_mlp(
    loader: &SafetensorsLoader,
    prefix: &str,
) -> Result<SharedMlp, MlxError> {
    if loader.has_linear(&format!("{prefix}.gate_up_proj")) {
        let gate_up = loader.load_linear(&format!("{prefix}.gate_up_proj"))?;
        let down = loader.load_linear(&format!("{prefix}.down_proj"))?;
        return SharedMlp::from_fused_gate_up(gate_up, down);
    }
    Ok(SharedMlp {
        gate_proj: loader.load_linear(&format!("{prefix}.gate_proj"))?,
        up_proj: loader.load_linear(&format!("{prefix}.up_proj"))?,
        down_proj: loader.load_linear(&format!("{prefix}.down_proj"))?,
        gate_up_proj: None,
    })
}

// ============================================================================
// 7. `Glm4MoeModel` Runtime & `LlmModel: Send` Implementation
// ============================================================================

/// Full `Hy-MT3` / `GLM4-MoE` / native `Hy-V3` runtime model implementing [`LlmModel`].
#[derive(Debug)]
pub struct Glm4MoeModel {
    model_id: String,
    pub config: Glm4MoeConfig,
    embed_tokens: MaybeQuantizedEmbedding,
    layers: Vec<Glm4MoeDecoderLayer>,
    norm: RmsNorm,
    lm_head: Option<MaybeQuantizedLinear>,
    graph_spec: ModelGraphSpec,
    graph_ids: Glm4MoeGraphNodeIds,
    chat_adapter: Arc<HyV3ChatAdapter>,
    context_copy_enabled: bool,
}

impl Glm4MoeModel {
    /// Loads a `glm4_moe` / `hy_v3` checkpoint from either its weights directory or 2-level
    /// container directory (such as `Hy-MT3-30B-A3B-abliterated-MLX`).
    pub fn load_from_dir(
        model_id: impl Into<String>,
        model_dir: &Path,
        context_copy_enabled: bool,
    ) -> Result<Self, MlxError> {
        let model_id = model_id.into();
        let resolved = resolve_glm4_moe_dir(model_dir);
        let config = Glm4MoeConfig::from_model_dir(&resolved)?;
        let loader = SafetensorsLoader::open(&resolved)?;

        let norm_cfg = RmsNormConfig::standard(config.rms_norm_eps);
        let embed_tokens = loader.load_embedding("model.embed_tokens")?;
        let norm = RmsNorm::from_weight(loader.load_tensor("model.norm.weight")?, norm_cfg)?;
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(loader.load_linear("lm_head")?)
        };

        // Evaluate top-level weights immediately
        {
            let mut top_refs: Vec<&MlxArray> = Vec::with_capacity(8);
            match &embed_tokens {
                MaybeQuantizedEmbedding::Dense(e) => top_refs.push(&e.weight),
                MaybeQuantizedEmbedding::Quantized(qe) => {
                    top_refs.push(&qe.weight);
                    top_refs.push(&qe.scales);
                    if let Some(ref b) = qe.biases {
                        top_refs.push(b);
                    }
                }
                MaybeQuantizedEmbedding::Gguf(_) => {}
            }
            top_refs.push(&norm.weight);
            if let Some(ref head) = lm_head {
                head.collect_eval_arrays(&mut top_refs);
            }
            eval(&top_refs)?;
        }

        let rotary_dim = config.rotary_dim();
        let attn_scale = (config.head_dim as f32).powf(-0.5);
        let mut layers = Vec::with_capacity(config.num_hidden_layers);

        for l in 0..config.num_hidden_layers {
            let p = format!("model.layers.{l}");
            let input_layernorm =
                RmsNorm::from_weight(loader.load_tensor(&format!("{p}.input_layernorm.weight"))?, norm_cfg)?;
            let post_attention_layernorm = RmsNorm::from_weight(
                loader.load_tensor(&format!("{p}.post_attention_layernorm.weight"))?,
                norm_cfg,
            )?;

            let q_proj = loader.load_linear(&format!("{p}.self_attn.q_proj"))?;
            let k_proj = loader.load_linear(&format!("{p}.self_attn.k_proj"))?;
            let v_proj = loader.load_linear(&format!("{p}.self_attn.v_proj"))?;
            let o_proj = loader.load_linear(&format!("{p}.self_attn.o_proj"))?;

            let q_norm = if config.use_qk_norm
                || loader.contains(&format!("{p}.self_attn.q_norm.weight"))
            {
                Some(RmsNorm::from_weight(
                    loader.load_tensor(&format!("{p}.self_attn.q_norm.weight"))?,
                    norm_cfg,
                )?)
            } else {
                None
            };
            let k_norm = if config.use_qk_norm
                || loader.contains(&format!("{p}.self_attn.k_norm.weight"))
            {
                Some(RmsNorm::from_weight(
                    loader.load_tensor(&format!("{p}.self_attn.k_norm.weight"))?,
                    norm_cfg,
                )?)
            } else {
                None
            };

            let self_attn = Glm4MoeAttention {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
                n_heads: config.num_attention_heads as i32,
                n_kv_heads: config.num_key_value_heads as i32,
                head_dim: config.head_dim as i32,
                rotary_dim,
                rope_theta: config.rope_theta,
                rope_scale: config.rope_scale,
                scale: attn_scale,
            };

            let mlp = if !config.layer_is_moe(l) {
                Glm4MoeFfn::Dense(Box::new(load_shared_mlp(&loader, &format!("{p}.mlp"))?))
            } else {
                let gate_prefix = if loader.has_linear(&format!("{p}.mlp.gate")) {
                    format!("{p}.mlp.gate")
                } else {
                    format!("{p}.mlp.router.gate")
                };
                let gate_weight_f32_t = load_router_weight_f32_transposed(&loader, &gate_prefix)?;

                let e_score_correction_bias = if let Some(b) = loader
                    .load_tensor_opt(&format!("{p}.mlp.gate.e_score_correction_bias"))?
                    .or(loader.load_tensor_opt(&format!("{p}.mlp.router.expert_bias"))?)
                    .or(loader.load_tensor_opt(&format!("{p}.mlp.expert_bias"))?)
                {
                    b.astype(Dtype::Float32)?
                } else {
                    MlxArray::zeros(&[config.n_routed_experts as i32], Dtype::Float32)?
                };

                let gate_sw = load_stacked_or_unstacked_switch_linear(
                    &loader,
                    &p,
                    "gate_proj",
                    config.n_routed_experts,
                )?;
                let up_sw = load_stacked_or_unstacked_switch_linear(
                    &loader,
                    &p,
                    "up_proj",
                    config.n_routed_experts,
                )?;
                let down_sw = load_stacked_or_unstacked_switch_linear(
                    &loader,
                    &p,
                    "down_proj",
                    config.n_routed_experts,
                )?;
                let mut switch_mlp = SwitchGlu {
                    gate_proj: gate_sw,
                    up_proj: up_sw,
                    down_proj: down_sw,
                };
                // Fuse `gate_proj + up_proj` along axis 1 + build verified 1-expert views for
                // 2-launch Metal decode/verify and M5 NAX segmented prefill!
                let _ = switch_mlp.fuse_gate_up()?;

                let shared_experts = if config.n_shared_experts > 0 {
                    let cand = [
                        format!("{p}.mlp.shared_experts"),
                        format!("{p}.mlp.shared_expert"),
                        format!("{p}.mlp.shared_mlp"),
                    ]
                    .into_iter()
                    .find(|c| {
                        loader.has_linear(&format!("{c}.gate_proj"))
                            || loader.has_linear(&format!("{c}.gate_up_proj"))
                    });
                    match cand {
                        Some(sp) => Some(load_shared_mlp(&loader, &sp)?),
                        None => None,
                    }
                } else {
                    None
                };

                Glm4MoeFfn::MoE(Box::new(Glm4MoeBlock {
                    gate_weight_f32_t,
                    e_score_correction_bias,
                    switch_mlp,
                    shared_experts,
                    num_experts: config.n_routed_experts,
                    top_k: config.num_experts_per_tok,
                    n_group: config.n_group,
                    topk_group: config.topk_group,
                    norm_topk_prob: config.norm_topk_prob,
                    routed_scaling_factor: config.routed_scaling_factor,
                    scoring_func: config.scoring_func.clone(),
                    fp32_combine: config.enable_moe_fp32_combine,
                }))
            };

            let layer = Glm4MoeDecoderLayer {
                input_layernorm,
                self_attn,
                post_attention_layernorm,
                mlp,
            };
            layer.eval_weights()?;
            layers.push(layer);
        }

        loader.advise_dontneed();

        let (graph_spec, graph_ids) = build_glm4_moe_graph_spec(&model_id, &config);
        let chat_adapter = Arc::new(HyV3ChatAdapter::from_model_dir(
            &resolved,
            &config.eos_token_ids,
        ));

        Ok(Self {
            model_id,
            config,
            embed_tokens,
            layers,
            norm,
            lm_head,
            graph_spec,
            graph_ids,
            chat_adapter,
            context_copy_enabled,
        })
    }

    fn forward_backbone(
        &self,
        token_ids: &[u32],
        cache: &mut StandardKvLlmCache,
        logits_mode: LogitsMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError> {
        if token_ids.is_empty() {
            return Err(MlxError::InvalidArg("token_ids must be non-empty".into()));
        }
        if cache.layers.len() != self.layers.len() {
            return Err(MlxError::InvalidArg(format!(
                "StandardKvLlmCache layer count ({}) != Glm4MoeModel layers ({})",
                cache.layers.len(),
                self.layers.len()
            )));
        }

        let seq_len = token_ids.len() as i32;
        let ids_arr = MlxArray::from_slice_u32(token_ids, &[1, seq_len])?;
        if let Some(t) = trace {
            t.inc_node(self.graph_ids.embed);
        }
        let mut h = self.embed_tokens.forward(&ids_arr)?;

        let tracing_experts = trace.is_some_and(|t| t.expert_tracing_enabled());
        let mut expert_indices = Vec::new();
        let offset0 = cache.layers.first().map(|c| c.offset as i32).unwrap_or(0);
        let shared_causal_mask = if seq_len > 1 && offset0 > 0 {
            Some(crate::qwen4::qsa::create_causal_bool_mask(
                seq_len,
                offset0,
                offset0 + seq_len,
            )?)
        } else {
            None
        };

        for (i, (layer, kv)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
            let node_id = self.graph_ids.layers[i];
            if let Some(t) = trace {
                t.inc_node(node_id);
            }
            let (next_h, inds_opt) = layer.forward(&h, kv, shared_causal_mask.as_ref())?;
            h = next_h;
            if tracing_experts
                && let Some(inds) = inds_opt
            {
                expert_indices.push((node_id, inds));
            }
        }

        let h_norm = self.norm.forward(&h)?;
        if let Some(t) = trace {
            t.inc_node(self.graph_ids.lm_head);
        }

        let logits = match logits_mode {
            LogitsMode::Skip => MlxArray::zeros(&[1, 0, self.config.vocab_size as i32], h_norm.dtype())?,
            LogitsMode::LastTokenOnly => {
                let last = if seq_len > 1 {
                    h_norm.slice_axis(1, seq_len - 1, seq_len)?
                } else {
                    h_norm
                };
                self.project_lm_head(&last)?
            }
            LogitsMode::AllTokens => self.project_lm_head(&h_norm)?,
        };

        Ok(LlmForwardOutput {
            logits,
            hidden_taps: Vec::new(),
            expert_indices,
        })
    }

    fn project_lm_head(&self, h: &MlxArray) -> Result<MlxArray, MlxError> {
        let h_in = if self.config.enable_lm_head_fp32 && h.dtype() != Dtype::Float32 {
            h.astype(Dtype::Float32)?
        } else {
            h.clone()
        };
        match &self.lm_head {
            Some(head) => head.forward(&h_in),
            None => self.embed_tokens.as_linear(&h_in),
        }
    }

    /// Builds a compact synthetic `Glm4MoeModel` (L0 dense + L1..2 MoE 16E/4A, `use_qk_norm=true`,
    /// `routed_scaling_factor=2.826`, non-trivial `e_score_correction_bias`) for TDD parity tests.
    ///
    /// When `quantized == true`, quantizes weights across mixed 4/5/6/8-bit affine GS64
    /// (matching real `Hy-MT3-30B-A3B`) and calls `SwitchGlu::fuse_gate_up()` so the 2-launch
    /// Metal `moe_routed_decode_verify` kernel is exercised directly.
    pub fn synthetic_for_test(quantized: bool) -> Result<Self, MlxError> {
        let vocab_size = 64usize;
        let hidden_size = 128usize;
        let intermediate_size = 256usize;
        let moe_intermediate_size = 128usize;
        let num_hidden_layers = 3usize;
        let num_attention_heads = 4usize;
        let num_key_value_heads = 2usize;
        let head_dim = 32usize;
        let n_routed_experts = 16usize;
        let num_experts_per_tok = 4usize;
        let n_shared_experts = 1usize;
        let first_k_dense_replace = 1usize;
        let rms_norm_eps = 1e-5f32;
        let rope_theta = 1_000_000.0f32;
        let routed_scaling_factor = 2.826f32;

        let config = Glm4MoeConfig {
            model_type: "glm4_moe".to_string(),
            vocab_size,
            hidden_size,
            intermediate_size,
            moe_intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            n_routed_experts,
            num_experts_per_tok,
            n_shared_experts,
            first_k_dense_replace,
            n_group: 1,
            topk_group: 1,
            routed_scaling_factor,
            norm_topk_prob: true,
            scoring_func: "sigmoid".to_string(),
            topk_method: "noaux_tc".to_string(),
            moe_router_enable_expert_bias: true,
            use_qk_norm: true,
            attention_bias: false,
            rms_norm_eps,
            rope_theta,
            rope_scale: 1.0,
            partial_rotary_factor: 1.0,
            max_position_embeddings: 4096,
            tie_word_embeddings: false,
            num_nextn_predict_layers: 0,
            enable_moe_fp32_combine: false,
            enable_lm_head_fp32: false,
            bos_token_id: Some(120_000),
            eos_token_ids: vec![HY_V3_EOS_ID],
            pad_token_id: Some(120_002),
            is_hy_v3_family: true,
        };

        let act_dtype = if quantized {
            Dtype::BFloat16
        } else {
            Dtype::Float32
        };
        let norm_cfg = RmsNormConfig::standard(rms_norm_eps);

        let make_lin = |out_d: usize, in_d: usize, bits: i32| -> Result<MaybeQuantizedLinear, MlxError> {
            let w = ops::random_normal(&[out_d as i32, in_d as i32], act_dtype, 0.0, 0.06, None)?;
            if quantized {
                let (qw, qs, qb) = ops::quantize(&w, Some(64), Some(bits), "affine")?;
                Ok(MaybeQuantizedLinear::Quantized(QuantizedLinear::from_parts(
                    qw,
                    qs,
                    qb,
                    None,
                    64,
                    bits,
                    QuantMode::Affine,
                )))
            } else {
                Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(w, None)))
            }
        };

        let make_switch =
            |n_e: usize, out_d: usize, in_d: usize, bits: i32| -> Result<SwitchLinear, MlxError> {
                let w = ops::random_normal(
                    &[n_e as i32, out_d as i32, in_d as i32],
                    act_dtype,
                    0.0,
                    0.06,
                    None,
                )?;
                if quantized {
                    let (qw, qs, qb) = ops::quantize(&w, Some(64), Some(bits), "affine")?;
                    Ok(SwitchLinear::from_quantized(
                        qw,
                        qs,
                        qb,
                        64,
                        bits,
                        QuantMode::Affine,
                    ))
                } else {
                    SwitchLinear::from_dense_weight(w)
                }
            };

        let embed_w = ops::random_normal(&[vocab_size as i32, hidden_size as i32], act_dtype, 0.0, 0.1, None)?;
        let embed_tokens = if quantized {
            let (qw, qs, qb) = ops::quantize(&embed_w, Some(64), Some(6), "affine")?;
            MaybeQuantizedEmbedding::Quantized(QuantizedEmbedding::from_parts(
                qw,
                qs,
                qb,
                64,
                6,
                QuantMode::Affine,
            ))
        } else {
            MaybeQuantizedEmbedding::Dense(Embedding::from_weight(embed_w))
        };
        let norm = RmsNorm::from_weight(MlxArray::ones(&[hidden_size as i32], act_dtype)?, norm_cfg)?;
        let lm_head = Some(make_lin(vocab_size, hidden_size, 6)?);

        let q_dim = num_attention_heads * head_dim;
        let kv_dim = num_key_value_heads * head_dim;
        let attn_scale = (head_dim as f32).powf(-0.5);

        let mut layers = Vec::with_capacity(num_hidden_layers);
        for l in 0..num_hidden_layers {
            let input_layernorm =
                RmsNorm::from_weight(MlxArray::ones(&[hidden_size as i32], act_dtype)?, norm_cfg)?;
            let post_attention_layernorm =
                RmsNorm::from_weight(MlxArray::ones(&[hidden_size as i32], act_dtype)?, norm_cfg)?;

            let self_attn = Glm4MoeAttention {
                q_proj: make_lin(q_dim, hidden_size, 6)?,
                k_proj: make_lin(kv_dim, hidden_size, 6)?,
                v_proj: make_lin(kv_dim, hidden_size, 8)?,
                o_proj: make_lin(hidden_size, q_dim, 6)?,
                q_norm: Some(RmsNorm::from_weight(
                    MlxArray::ones(&[head_dim as i32], act_dtype)?,
                    norm_cfg,
                )?),
                k_norm: Some(RmsNorm::from_weight(
                    MlxArray::ones(&[head_dim as i32], act_dtype)?,
                    norm_cfg,
                )?),
                n_heads: num_attention_heads as i32,
                n_kv_heads: num_key_value_heads as i32,
                head_dim: head_dim as i32,
                rotary_dim: config.rotary_dim(),
                rope_theta,
                rope_scale: 1.0,
                scale: attn_scale,
            };

            let mlp = if l < first_k_dense_replace {
                Glm4MoeFfn::Dense(Box::new(SharedMlp {
                    gate_proj: make_lin(intermediate_size, hidden_size, 6)?,
                    up_proj: make_lin(intermediate_size, hidden_size, 6)?,
                    down_proj: make_lin(hidden_size, intermediate_size, 6)?,
                    gate_up_proj: None,
                }))
            } else {
                // Mix 4-bit (layer 2) and 5/6-bit (layer 1) + 8-bit shared down_proj!
                let gu_bits = if l == 1 { 6 } else { 4 };
                let dn_bits = if l == 1 { 5 } else { 4 };
                let gate_w = ops::random_normal(
                    &[n_routed_experts as i32, hidden_size as i32],
                    Dtype::Float32,
                    0.0,
                    0.08,
                    None,
                )?;
                let gate_weight_f32_t = gate_w.transpose()?.contiguous()?;
                let mut bias_vec = vec![0.0f32; n_routed_experts];
                bias_vec[0] = 0.65;
                bias_vec[3] = -0.45;
                bias_vec[7] = 0.35;
                let e_score_correction_bias =
                    MlxArray::from_slice_f32(&bias_vec, &[n_routed_experts as i32])?;

                let mut switch_mlp = SwitchGlu {
                    gate_proj: make_switch(
                        n_routed_experts,
                        moe_intermediate_size,
                        hidden_size,
                        gu_bits,
                    )?,
                    up_proj: make_switch(
                        n_routed_experts,
                        moe_intermediate_size,
                        hidden_size,
                        gu_bits,
                    )?,
                    down_proj: make_switch(
                        n_routed_experts,
                        hidden_size,
                        moe_intermediate_size,
                        dn_bits,
                    )?,
                };
                let _ = switch_mlp.fuse_gate_up()?;

                let shared_experts = Some(SharedMlp {
                    gate_proj: make_lin(moe_intermediate_size, hidden_size, 6)?,
                    up_proj: make_lin(moe_intermediate_size, hidden_size, 6)?,
                    down_proj: make_lin(hidden_size, moe_intermediate_size, 8)?,
                    gate_up_proj: None,
                });

                Glm4MoeFfn::MoE(Box::new(Glm4MoeBlock {
                    gate_weight_f32_t,
                    e_score_correction_bias,
                    switch_mlp,
                    shared_experts,
                    num_experts: n_routed_experts,
                    top_k: num_experts_per_tok,
                    n_group: 1,
                    topk_group: 1,
                    norm_topk_prob: true,
                    routed_scaling_factor,
                    scoring_func: "sigmoid".to_string(),
                    fp32_combine: false,
                }))
            };

            let layer = Glm4MoeDecoderLayer {
                input_layernorm,
                self_attn,
                post_attention_layernorm,
                mlp,
            };
            layer.eval_weights()?;
            layers.push(layer);
        }

        let model_id = if quantized {
            "synthetic-glm4-moe-quant".to_string()
        } else {
            "synthetic-glm4-moe-dense".to_string()
        };
        let (graph_spec, graph_ids) = build_glm4_moe_graph_spec(&model_id, &config);
        let chat_adapter = Arc::new(HyV3ChatAdapter::new(
            HyV3TemplateVariant::Unsuffixed,
            vec![HY_V3_EOS_ID],
        ));

        Ok(Self {
            model_id,
            config,
            embed_tokens,
            layers,
            norm,
            lm_head,
            graph_spec,
            graph_ids,
            chat_adapter,
            context_copy_enabled: true,
        })
    }

    /// Independent pure-FP32 reference forward pass (dequantizing any quantized weights)
    /// for numerical parity verification against fused Metal/NAX paths.
    pub fn reference_forward_f32(&self, tokens: &[u32]) -> Result<MlxArray, MlxError> {
        let l = tokens.len() as i32;
        let ids = MlxArray::from_slice_u32(tokens, &[1, l])?;
        let mut h = match &self.embed_tokens {
            MaybeQuantizedEmbedding::Dense(e) => e.forward(&ids)?.astype(Dtype::Float32)?,
            MaybeQuantizedEmbedding::Quantized(qe) => {
                let w_f32 = ops::dequantize(
                    &qe.weight,
                    &qe.scales,
                    qe.biases.as_ref(),
                    Some(qe.group_size),
                    Some(qe.bits),
                    qe.mode.as_str(),
                    Some(Dtype::Float32),
                )?;
                Embedding::from_weight(w_f32).forward(&ids)?
            }
            MaybeQuantizedEmbedding::Gguf(_) => self.embed_tokens.forward(&ids)?.astype(Dtype::Float32)?,
        };

        let ref_lin = |lin: &MaybeQuantizedLinear, x: &MlxArray| -> Result<MlxArray, MlxError> {
            match lin {
                MaybeQuantizedLinear::Dense(d) => {
                    let w = d.weight.astype(Dtype::Float32)?;
                    let y = x.matmul(&w.transpose()?)?;
                    match &d.bias {
                        Some(b) => y.add(&b.astype(Dtype::Float32)?),
                        None => Ok(y),
                    }
                }
                MaybeQuantizedLinear::Quantized(q) => {
                    let w = q.dequantize(Some(Dtype::Float32))?;
                    let y = x.matmul(&w.transpose()?)?;
                    match &q.bias {
                        Some(b) => y.add(&b.astype(Dtype::Float32)?),
                        None => Ok(y),
                    }
                }
                other => other.forward(x)?.astype(Dtype::Float32),
            }
        };

        let ref_switch_w = |sw: &SwitchLinear| -> Result<MlxArray, MlxError> {
            match sw {
                SwitchLinear::Dense { weight_t } => weight_t.transpose_axes(&[0, 2, 1])?.astype(Dtype::Float32),
                SwitchLinear::FusedDenseGateUp { weight_t } => {
                    weight_t.transpose_axes(&[0, 2, 1])?.astype(Dtype::Float32)
                }
                SwitchLinear::Quantized {
                    weight,
                    scales,
                    biases,
                    group_size,
                    bits,
                    mode,
                    ..
                }
                | SwitchLinear::QuantizedWithViews {
                    weight,
                    scales,
                    biases,
                    group_size,
                    bits,
                    mode,
                    ..
                } => ops::dequantize(
                    weight,
                    scales,
                    biases.as_ref(),
                    Some(*group_size),
                    Some(*bits),
                    mode.as_str(),
                    Some(Dtype::Float32),
                ),
                other => Err(MlxError::InvalidArg(format!(
                    "reference_forward_f32 unsupported SwitchLinear variant: {other:?}"
                ))),
            }
        };

        for layer in &self.layers {
            let h_in = layer.input_layernorm.forward(&h)?.astype(Dtype::Float32)?;
            let attn = &layer.self_attn;
            let mut q = ref_lin(&attn.q_proj, &h_in)?.reshape(&[1, l, attn.n_heads, attn.head_dim])?;
            let mut k =
                ref_lin(&attn.k_proj, &h_in)?.reshape(&[1, l, attn.n_kv_heads, attn.head_dim])?;
            let v = ref_lin(&attn.v_proj, &h_in)?.reshape(&[1, l, attn.n_kv_heads, attn.head_dim])?;
            if let Some(ref qn) = attn.q_norm {
                q = qn.forward(&q)?.astype(Dtype::Float32)?;
            }
            if let Some(ref kn) = attn.k_norm {
                k = kn.forward(&k)?.astype(Dtype::Float32)?;
            }
            let q = fast::rope(
                &q.transpose_axes(&[0, 2, 1, 3])?,
                attn.rotary_dim,
                false,
                Some(attn.rope_theta),
                attn.rope_scale,
                0,
                None,
            )?;
            let k = fast::rope(
                &k.transpose_axes(&[0, 2, 1, 3])?,
                attn.rotary_dim,
                false,
                Some(attn.rope_theta),
                attn.rope_scale,
                0,
                None,
            )?;
            let v = v.transpose_axes(&[0, 2, 1, 3])?;
            let mask_mode = if l > 1 { "causal" } else { "" };
            let ctx = fast::scaled_dot_product_attention(&q, &k, &v, attn.scale, mask_mode, None, None)?
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[1, l, attn.n_heads * attn.head_dim])?;
            let r_attn = ref_lin(&attn.o_proj, &ctx)?;
            h = h.add(&r_attn)?;

            let m_in = layer
                .post_attention_layernorm
                .forward(&h)?
                .astype(Dtype::Float32)?;
            let r_mlp = match &layer.mlp {
                Glm4MoeFfn::Dense(mlp) => {
                    let g = ref_lin(&mlp.gate_proj, &m_in)?;
                    let u = ref_lin(&mlp.up_proj, &m_in)?;
                    let act = ops::silu(&g)?.mul(&u)?;
                    ref_lin(&mlp.down_proj, &act)?
                }
                Glm4MoeFfn::MoE(moe) => {
                    let logits = m_in.matmul(&moe.gate_weight_f32_t)?;
                    let (inds, weights) = noaux_tc_route_f32(
                        &logits,
                        &moe.e_score_correction_bias,
                        moe.top_k,
                        moe.n_group,
                        moe.topk_group,
                        moe.norm_topk_prob,
                        moe.routed_scaling_factor,
                        &moe.scoring_func,
                    )?;
                    let dn_w = ref_switch_w(&moe.switch_mlp.down_proj)?;
                    let (g_w, u_w) = if moe.switch_mlp.is_gate_up_fused() {
                        let gu_w = ref_switch_w(&moe.switch_mlp.gate_proj)?;
                        let parts = ops::split(&gu_w, 2, 1)?;
                        (parts[0].clone(), parts[1].clone())
                    } else {
                        (
                            ref_switch_w(&moe.switch_mlp.gate_proj)?,
                            ref_switch_w(&moe.switch_mlp.up_proj)?,
                        )
                    };
                    let inds_flat = inds.reshape(&[l, moe.top_k as i32])?;
                    let w_flat = weights.reshape(&[l, moe.top_k as i32])?;
                    let mut rows = Vec::with_capacity(l as usize);
                    for t in 0..l {
                        let xt = m_in.slice_axis(1, t, t + 1)?.reshape(&[1, self.config.hidden_size as i32])?;
                        let mut acc = MlxArray::zeros(&[1, self.config.hidden_size as i32], Dtype::Float32)?;
                        let row_inds = inds_flat.slice_axis(0, t, t + 1)?.reshape(&[moe.top_k as i32])?;
                        let row_ws = w_flat.slice_axis(0, t, t + 1)?.reshape(&[moe.top_k as i32])?;
                        eval(&[&row_inds, &row_ws])?;
                        let iv = row_inds.to_vec_u32()?;
                        let wv = row_ws.to_vec_f32()?;
                        for (&ei, &wi) in iv.iter().zip(wv.iter()) {
                            let gw = g_w.slice_axis(0, ei as i32, ei as i32 + 1)?.squeeze_axis(0)?;
                            let uw = u_w.slice_axis(0, ei as i32, ei as i32 + 1)?.squeeze_axis(0)?;
                            let dw = dn_w.slice_axis(0, ei as i32, ei as i32 + 1)?.squeeze_axis(0)?;
                            let g = xt.matmul(&gw.transpose()?)?;
                            let u = xt.matmul(&uw.transpose()?)?;
                            let act = ops::silu(&g)?.mul(&u)?;
                            let out_e = act.matmul(&dw.transpose()?)?.mul(&MlxArray::from_f32(wi))?;
                            acc = acc.add(&out_e)?;
                        }
                        rows.push(acc);
                    }
                    let row_refs: Vec<&MlxArray> = rows.iter().collect();
                    let routed = ops::concatenate(&row_refs, 0)?.reshape(&[1, l, self.config.hidden_size as i32])?;
                    match &moe.shared_experts {
                        Some(sh) => {
                            let sg = ref_lin(&sh.gate_proj, &m_in)?;
                            let su = ref_lin(&sh.up_proj, &m_in)?;
                            let sact = ops::silu(&sg)?.mul(&su)?;
                            let sout = ref_lin(&sh.down_proj, &sact)?;
                            routed.add(&sout)?
                        }
                        None => routed,
                    }
                }
            };
            h = h.add(&r_mlp)?;
        }

        let post = self.norm.forward(&h)?.astype(Dtype::Float32)?;
        match &self.lm_head {
            Some(head) => ref_lin(head, &post),
            None => self.embed_tokens.as_linear(&post)?.astype(Dtype::Float32),
        }
    }
}

impl LlmModel for Glm4MoeModel {
    fn info(&self) -> LlmModelInfo {
        LlmModelInfo {
            model_id: self.model_id.clone(),
            arch: ArchitectureId::Glm4MoeHyV3,
            vocab_size: self.config.vocab_size,
            hidden_size: self.config.hidden_size,
            num_hidden_layers: self.config.num_hidden_layers,
            max_position_embeddings: self.config.max_position_embeddings,
            has_vision: false,
            has_speculative_drafter: false,
            has_rotating_window_cache: false,
            has_independent_ring_pointers: false,
        }
    }

    fn graph_spec(&self) -> &ModelGraphSpec {
        &self.graph_spec
    }

    fn chat_adapter(&self) -> Arc<dyn ModelChatAdapter> {
        Arc::clone(&self.chat_adapter) as Arc<dyn ModelChatAdapter>
    }

    fn supports_context_copy(&self) -> bool {
        self.context_copy_enabled
    }

    fn make_llm_cache(&self, params: &LlmEffectiveParams) -> Box<dyn LlmCache> {
        Box::new(StandardKvLlmCache::new(
            self.layers.len(),
            Some(params.max_context),
        ))
    }

    fn forward_tokens_mode(
        &self,
        token_ids: &[u32],
        cache: &mut dyn LlmCache,
        _is_speculative_verify: bool,
        logits_mode: LogitsMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError> {
        let std_cache = cache
            .as_any_mut()
            .downcast_mut::<StandardKvLlmCache>()
            .ok_or_else(|| {
                MlxError::InvalidArg("Glm4MoeModel requires StandardKvLlmCache".into())
            })?;
        self.forward_backbone(token_ids, std_cache, logits_mode, trace)
    }

    fn rollback_cache(
        &self,
        cache: &mut dyn LlmCache,
        accepted: usize,
        num_drafts: usize,
    ) -> Result<(), MlxError> {
        if accepted > num_drafts {
            return Err(MlxError::InvalidArg(format!(
                "Glm4MoeModel::rollback_cache accepted ({accepted}) > num_drafts ({num_drafts})"
            )));
        }
        let std_cache = cache
            .as_any_mut()
            .downcast_mut::<StandardKvLlmCache>()
            .ok_or_else(|| {
                MlxError::InvalidArg("Glm4MoeModel requires StandardKvLlmCache".into())
            })?;
        let trim_n = num_drafts - accepted;
        if trim_n > 0 {
            for kv in &mut std_cache.layers {
                kv.trim(trim_n);
            }
        }
        Ok(())
    }
}

/// Compile-time check enforcing `Glm4MoeModel: Send` (required by `LlmModel: Send`).
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<Glm4MoeModel>();
};
