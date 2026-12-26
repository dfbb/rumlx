//! `Inkling Small` (`inkling` / `inkling_mm_model`) pure-Rust MLX runtime with:
//! - Non-looped hybrid sliding-window / global attention with muP `1 / head_dim` scaling,
//!   banded relative positional bias (`d_rel`, `rel_extent`), optional global log-tau scaling,
//!   and causal short convolutions (`k_sconv`, `v_sconv`, `attn_sconv`, `mlp_sconv`, no `1/sqrt(K+1)` factor).
//! - Dense SwiGLU layers + fine-grained `InklingSparseMoE` (FP32 `sigmoid + e_score_correction_bias`
//!   Top-K selection, combined routed + shared `logsigmoid`/`logsumexp` softmax normalization ×
//!   `route_scale * global_scale`, NVFP4 per-expert `gate_scale`/`out_scale`, dense shared experts).
//! - Hierarchical-MLP (HMLP) `InklingSmallVisionTower` (`plan_out_scales` + `fold_timespace_to_depth`).
//! - Stateful 8-head chained Multi-Token Prediction (`InklingSmallMtp`) faithful to vLLM / oMLX
//!   `inkling_vlm_runtime.py`: PRE-norm trunk hidden input, double-normed token embeddings
//!   (`block.embed_norm(backbone.embed(tok))`), per-block persistent KV + rolling conv stash caches
//!   with exact gap refold, and raw LM head readout (`lm_head(h / logits_mup_width_multiplier)`).

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use rumlx_core::{ArchitectureId, GraphEdge, GraphNode, ModelGraphSpec, TraceRegistry};
use rumlx_mlx::fast;
use rumlx_mlx::kernels::{GpuSamplingConfig, inkling2 as models};
use rumlx_mlx::nn::{
    Embedding, Linear, MaybeQuantizedEmbedding, MaybeQuantizedLinear, QuantizedEmbedding,
    QuantizedLinear, RmsNorm, RmsNormConfig, SwitchLinear,
};
use rumlx_mlx::{
    Dtype, MlxArray, MlxError, QuantMode, SafetensorsLoader, eval, ops,
};
use serde::Deserialize;

use crate::config::LlmEffectiveParams;
use crate::qwen4::model::LogitsMode;
use crate::tokenizer::Inkling2ChatAdapter;
use crate::traits::{
    GenericDraftOutput, HiddenTap, HiddenTapKind, LlmCache, LlmForwardOutput,
    LlmModel, LlmModelInfo, ModelChatAdapter, SpeculativeCapability, SpeculativeDraftState,
};

type LinearLike = MaybeQuantizedLinear;

/// Parsed quantization specs from `config.json` (`quantization` / `quantization_config`)
/// or fallback `hf_quant_config.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InklingSmallQuantMeta {
    pub default_bits: i32,
    pub default_group_size: i32,
    pub default_mode: QuantMode,
    pub overrides: HashMap<String, (i32, i32, QuantMode)>,
}

fn parse_quant_mode(mode: Option<&str>, has_biases: bool) -> QuantMode {
    match mode.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("nvfp4") => QuantMode::Nvfp4,
        Some("mxfp8") => QuantMode::Mxfp8,
        Some("mxfp4") => QuantMode::Mxfp4,
        Some("affine") => QuantMode::Affine,
        _ if has_biases => QuantMode::Affine,
        _ => QuantMode::Mxfp8,
    }
}

fn build_quant_meta(root: &serde_json::Value) -> Option<InklingSmallQuantMeta> {
    let qobj = root
        .get("quantization")
        .or_else(|| root.get("quantization_config"))?
        .as_object()?;
    let quant_algo = qobj.get("quant_algo").and_then(|v| v.as_str());
    let mode_str = qobj.get("mode").and_then(|v| v.as_str()).or(quant_algo);
    if quant_algo.is_some_and(|s| s.eq_ignore_ascii_case("nvfp4"))
        && !qobj.contains_key("bits")
        && !qobj.contains_key("group_size")
        && !qobj.contains_key("mode")
    {
        return Some(InklingSmallQuantMeta {
            default_bits: 4,
            default_group_size: 16,
            default_mode: QuantMode::Nvfp4,
            overrides: HashMap::new(),
        });
    }
    let default_mode = parse_quant_mode(mode_str, true);
    let (fallback_bits, fallback_gs) = match default_mode {
        QuantMode::Nvfp4 => (4, 16),
        QuantMode::Mxfp4 => (4, 32),
        QuantMode::Mxfp8 => (8, 32),
        QuantMode::Affine => (8, 64),
    };
    let default_bits = qobj
        .get("bits")
        .and_then(|v| v.as_i64())
        .map(|v| v as i32)
        .unwrap_or(fallback_bits);
    let default_group_size = qobj
        .get("group_size")
        .and_then(|v| v.as_i64())
        .map(|v| v as i32)
        .unwrap_or(fallback_gs);
    let mut overrides = HashMap::new();
    for (k, v) in qobj {
        if let Some(ov) = v.as_object() {
            let bits = ov
                .get("bits")
                .and_then(|x| x.as_i64())
                .map(|x| x as i32)
                .unwrap_or(default_bits);
            let gs = ov
                .get("group_size")
                .and_then(|x| x.as_i64())
                .map(|x| x as i32)
                .unwrap_or(default_group_size);
            let mode = ov
                .get("mode")
                .and_then(|x| x.as_str())
                .map(|s| parse_quant_mode(Some(s), default_mode == QuantMode::Affine))
                .unwrap_or(default_mode);
            overrides.insert(k.clone(), (bits, gs, mode));
        }
    }
    Some(InklingSmallQuantMeta {
        default_bits,
        default_group_size,
        default_mode,
        overrides,
    })
}

/// Fallback quantization metadata loader for checkpoints that omit `quantization` /
/// `quantization_config` in `config.json` and carry a ModelOpt `hf_quant_config.json` sidecar
/// (e.g., `quant_algo == "NVFP4"` -> `(4, 16, QuantMode::Nvfp4)`).
pub fn load_hf_quant_config_fallback(dir: &Path) -> Option<InklingSmallQuantMeta> {
    let raw = std::fs::read_to_string(dir.join("hf_quant_config.json")).ok()?;
    let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let qobj = val
        .get("quantization")
        .and_then(|v| v.as_object())
        .or_else(|| val.as_object())?;
    if qobj
        .get("quant_algo")
        .and_then(|v| v.as_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("nvfp4"))
    {
        return Some(InklingSmallQuantMeta {
            default_bits: 4,
            default_group_size: 16,
            default_mode: QuantMode::Nvfp4,
            overrides: HashMap::new(),
        });
    }
    if qobj.contains_key("bits") || qobj.contains_key("group_size") || qobj.contains_key("mode") {
        return build_quant_meta(&val);
    }
    None
}

/// Flattens a 3D shared SwitchGLU tensor (`[S, I, ...]` for `gate_proj`/`up_proj`, or
/// `[S, D, ...]` for `down_proj`) into the 2D dense concatenated layout (`[S*I, ...]` or
/// `[D, S*...]`), matching `mlx_vlm/models/inkling/language.py::shared_experts_to_dense`.
pub fn shared_experts_to_dense_tensor(t: MlxArray, is_down: bool) -> Result<MlxArray, MlxError> {
    if t.ndim() != 3 {
        return Ok(t);
    }
    if is_down {
        let tr = t.transpose_axes(&[1, 0, 2])?;
        tr.reshape(&[tr.dim(0), tr.dim(1) * tr.dim(2)])
    } else {
        t.reshape(&[t.dim(0) * t.dim(1), t.dim(2)])
    }
}

fn flatten_shared_expert_linear(lin: LinearLike, is_down: bool) -> Result<LinearLike, MlxError> {
    match lin {
        LinearLike::Dense(l) => Ok(LinearLike::Dense(Linear::from_weights(
            shared_experts_to_dense_tensor(l.weight, is_down)?,
            l.bias,
        ))),
        LinearLike::Quantized(ql) => {
            let w = shared_experts_to_dense_tensor(ql.weight, is_down)?;
            let s = shared_experts_to_dense_tensor(ql.scales, is_down)?;
            let b = match ql.biases {
                Some(bi) => Some(shared_experts_to_dense_tensor(bi, is_down)?),
                None => None,
            };
            Ok(LinearLike::Quantized(
                QuantizedLinear::from_parts_with_global_scale(
                    w,
                    s,
                    b,
                    ql.bias,
                    ql.global_scale,
                    ql.group_size,
                    ql.bits,
                    ql.mode,
                ),
            ))
        }
        other => Ok(other),
    }
}

fn quant_spec_for_path(
    meta: Option<&InklingSmallQuantMeta>,
    prefix: &str,
    has_biases: bool,
) -> (i32, i32, QuantMode) {
    if let Some(m) = meta {
        if let Some(&spec) = m.overrides.get(prefix) {
            return spec;
        }
        let stripped = prefix.strip_prefix("language_model.").unwrap_or(prefix);
        if let Some(&spec) = m.overrides.get(stripped) {
            return spec;
        }
        let prefixed = format!("language_model.{stripped}");
        if let Some(&spec) = m.overrides.get(&prefixed) {
            return spec;
        }
        return (m.default_bits, m.default_group_size, m.default_mode);
    }
    if has_biases {
        (8, 64, QuantMode::Affine)
    } else {
        (4, 16, QuantMode::Nvfp4)
    }
}

/// Default ring capacity of recent committed `(trunk_pre_norm, token)` pairs kept for MTP refolds.
const MTP_RING_CAP: usize = 64;
/// Rolling conv-input stash rows kept per MTP head block for cross-cycle rewinds.
const MTP_STASH_ROWS: usize = MTP_RING_CAP + 16;

// ============================================================================
// Configuration (`config.json`)
// ============================================================================

#[derive(Debug, Clone, Deserialize)]
pub struct InklingSmallTextConfig {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_num_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default)]
    pub unpadded_vocab_size: Option<usize>,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_true")]
    pub use_embed_norm: bool,
    #[serde(default = "default_one")]
    pub logits_mup_width_multiplier: f32,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_num_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_num_kv_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_num_heads")]
    pub swa_num_attention_heads: usize,
    #[serde(default = "default_swa_kv_heads")]
    pub swa_num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub swa_head_dim: usize,
    #[serde(default = "default_sliding_window")]
    pub sliding_window_size: usize,
    #[serde(default)]
    pub local_layer_ids: Option<Vec<usize>>,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default = "default_d_rel")]
    pub d_rel: usize,
    #[serde(default = "default_rel_extent")]
    pub rel_extent: usize,
    #[serde(default)]
    pub log_scaling_n_floor: Option<usize>,
    #[serde(default = "default_log_alpha")]
    pub log_scaling_alpha: f32,
    #[serde(default = "default_sconv_k")]
    pub sconv_kernel_size: usize,
    #[serde(default)]
    pub dense_mlp_idx: usize,
    #[serde(default)]
    pub mlp_layer_types: Option<Vec<String>>,
    #[serde(default = "default_inter")]
    pub intermediate_size: usize,
    #[serde(default)]
    pub dense_intermediate_size: Option<usize>,
    #[serde(default = "default_n_routed")]
    pub n_routed_experts: usize,
    #[serde(default = "default_top_k")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_n_shared")]
    pub n_shared_experts: usize,
    #[serde(default = "default_route_scale")]
    pub route_scale: f32,
    #[serde(default)]
    pub mtp_num_hidden_layers: usize,
    #[serde(default)]
    pub mtp_local_layer_ids: Option<Vec<usize>>,
}

fn default_model_type() -> String {
    "inkling".to_string()
}
fn default_hidden_size() -> usize {
    6144
}
fn default_num_layers() -> usize {
    66
}
fn default_vocab_size() -> usize {
    201_024
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_true() -> bool {
    true
}
fn default_one() -> f32 {
    1.0
}
fn default_max_pos() -> usize {
    1_048_576
}
fn default_num_heads() -> usize {
    64
}
fn default_num_kv_heads() -> usize {
    8
}
fn default_swa_kv_heads() -> usize {
    16
}
fn default_head_dim() -> usize {
    128
}
fn default_sliding_window() -> usize {
    512
}
fn default_d_rel() -> usize {
    16
}
fn default_rel_extent() -> usize {
    1024
}
fn default_log_alpha() -> f32 {
    0.1
}
fn default_sconv_k() -> usize {
    4
}
fn default_inter() -> usize {
    24_576
}
fn default_n_routed() -> usize {
    256
}
fn default_top_k() -> usize {
    6
}
fn default_n_shared() -> usize {
    2
}
fn default_route_scale() -> f32 {
    8.0
}

impl InklingSmallTextConfig {
    pub fn layer_is_sliding(&self, i: usize) -> bool {
        if let Some(ref lt) = self.layer_types
            && let Some(s) = lt.get(i)
        {
            return s == "hybrid_sliding";
        }
        if let Some(ref locals) = self.local_layer_ids {
            return locals.contains(&i);
        }
        !(i + 1).is_multiple_of(6)
    }

    pub fn layer_is_dense(&self, i: usize) -> bool {
        if let Some(ref mlt) = self.mlp_layer_types
            && let Some(s) = mlt.get(i)
        {
            return s == "dense";
        }
        i < self.dense_mlp_idx
    }

    pub fn effective_unpadded_vocab_size(&self) -> usize {
        self.unpadded_vocab_size
            .unwrap_or(self.vocab_size)
            .min(self.vocab_size)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct InklingSmallVisionConfig {
    #[serde(default = "default_vis_model_type")]
    pub model_type: String,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_temporal_patch")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_num_channels")]
    pub num_channels: usize,
    #[serde(default = "default_vis_layers")]
    pub n_layers: usize,
    #[serde(default = "default_hidden_size")]
    pub text_hidden_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
}

fn default_vis_model_type() -> String {
    "inkling_vision".to_string()
}
fn default_patch_size() -> usize {
    40
}
fn default_temporal_patch() -> usize {
    2
}
fn default_num_channels() -> usize {
    3
}
fn default_vis_layers() -> usize {
    4
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct InklingSmallMtpConfig {
    #[serde(default, alias = "num_mtp_layers")]
    pub num_nextn_predict_layers: usize,
    #[serde(default)]
    pub local_layer_ids: Option<Vec<usize>>,
}

#[derive(Debug, Clone)]
pub struct InklingSmallConfig {
    pub model_type: String,
    pub text_config: InklingSmallTextConfig,
    pub vision_config: Option<InklingSmallVisionConfig>,
    pub mtp_config: InklingSmallMtpConfig,
    pub image_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub quant_meta: Option<InklingSmallQuantMeta>,
}

impl InklingSmallConfig {
    pub fn from_json_str(raw: &str) -> Result<Self, MlxError> {
        let v: serde_json::Value = serde_json::from_str(raw)
            .map_err(|e| MlxError::InvalidArg(format!("invalid Inkling Small config.json: {e}")))?;
        let model_type = v
            .get("model_type")
            .and_then(|x| x.as_str())
            .unwrap_or("inkling")
            .to_string();
        let mut text_config: InklingSmallTextConfig = if let Some(tc) = v.get("text_config") {
            serde_json::from_value(tc.clone()).map_err(|e| {
                MlxError::InvalidArg(format!("invalid Inkling Small text_config: {e}"))
            })?
        } else {
            serde_json::from_value(v.clone()).map_err(|e| {
                MlxError::InvalidArg(format!("invalid flat Inkling Small config: {e}"))
            })?
        };
        let mtp_config: InklingSmallMtpConfig = v
            .get("mtp_config")
            .and_then(|m| serde_json::from_value(m.clone()).ok())
            .unwrap_or_default();
        if mtp_config.num_nextn_predict_layers > 0 && text_config.mtp_num_hidden_layers == 0 {
            text_config.mtp_num_hidden_layers = mtp_config.num_nextn_predict_layers;
        }
        if text_config.mtp_local_layer_ids.is_none() && mtp_config.local_layer_ids.is_some() {
            text_config.mtp_local_layer_ids = mtp_config.local_layer_ids.clone();
        }
        let vision_config: Option<InklingSmallVisionConfig> = v
            .get("vision_config")
            .and_then(|vc| serde_json::from_value::<InklingSmallVisionConfig>(vc.clone()).ok())
            .map(|mut vc| {
                vc.text_hidden_size = text_config.hidden_size;
                vc
            });
        let image_token_id = v
            .get("image_token_id")
            .and_then(|x| x.as_u64())
            .map(|x| x as u32)
            .unwrap_or(200_054);
        let eos_token_ids = match v.get("eos_token_id") {
            Some(serde_json::Value::Number(n)) => vec![n.as_u64().unwrap_or(200_006) as u32],
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .filter_map(|x| x.as_u64().map(|n| n as u32))
                .collect(),
            _ => vec![200_006],
        };
        let quant_meta = build_quant_meta(&v);
        Ok(Self {
            model_type,
            text_config,
            vision_config,
            mtp_config,
            image_token_id,
            eos_token_ids,
            quant_meta,
        })
    }
}

// ============================================================================
// Hierarchical-MLP (HMLP) Vision Tower
// ============================================================================

fn prime_factors(mut n: usize) -> Vec<usize> {
    let mut factors = Vec::new();
    while n.is_multiple_of(2) {
        factors.push(2);
        n /= 2;
    }
    let mut p = 3usize;
    while p * p <= n {
        while n.is_multiple_of(p) {
            factors.push(p);
            n /= p;
        }
        p += 2;
    }
    if n > 1 {
        factors.push(n);
    }
    factors
}

fn linear_sum_assignment_min(cost: &[Vec<f64>]) -> Vec<usize> {
    let r = cost.len();
    let c = cost[0].len();
    let mut used = vec![false; c];
    let mut cur = vec![0usize; r];
    let mut best_cost = f64::INFINITY;
    let mut best = vec![0usize; r];

    fn dfs(
        row: usize,
        acc: f64,
        cost: &[Vec<f64>],
        used: &mut [bool],
        cur: &mut [usize],
        best_cost: &mut f64,
        best: &mut [usize],
    ) {
        if acc >= *best_cost {
            return;
        }
        if row == cost.len() {
            *best_cost = acc;
            best.copy_from_slice(cur);
            return;
        }
        for col in 0..cost[row].len() {
            if !used[col] {
                used[col] = true;
                cur[row] = col;
                dfs(row + 1, acc + cost[row][col], cost, used, cur, best_cost, best);
                used[col] = false;
            }
        }
    }

    dfs(0, 0.0, cost, &mut used, &mut cur, &mut best_cost, &mut best);
    best
}

/// Exact port of `mlx_vlm/models/inkling/vision.py::plan_out_scales`.
pub fn plan_hmlp_out_scales(
    temporal_patch_size: usize,
    patch_size: usize,
    n_layers: usize,
    n_channels: usize,
) -> Vec<[usize; 4]> {
    let mut h_fac = prime_factors(patch_size);
    h_fac.reverse();
    let mut h = Vec::with_capacity(h_fac.len());
    let mut prod = 1usize;
    for f in h_fac {
        prod *= f;
        h.push(prod);
    }
    let mut t_fac = prime_factors(temporal_patch_size);
    t_fac.reverse();
    let mut t = Vec::with_capacity(t_fac.len());
    let mut tprod = 1usize;
    for f in t_fac {
        tprod *= f;
        t.push(tprod);
    }
    let h_last = *h.last().unwrap_or(&1);

    let mut scales: Vec<[usize; 4]> = Vec::new();
    scales.push([1, 1, 1, n_channels]);
    for &hv in &h {
        let ch = (hv * hv * n_channels).div_ceil(64) * 64;
        scales.push([1, hv, hv, ch]);
    }
    for &tv in &t {
        let ch = (h_last * h_last * n_channels * tv).div_ceil(64) * 64;
        scales.push([tv, h_last, h_last, ch]);
    }

    let size_red: Vec<f64> = scales
        .iter()
        .map(|s| (s[0] * s[1] * s[2]) as f64)
        .collect();
    let total_elems = (patch_size * patch_size * temporal_patch_size * n_channels) as f64;
    let log_max = total_elems.ln();
    let mut cost = vec![vec![0.0f64; scales.len()]; n_layers + 1];
    for (r, row) in cost.iter_mut().enumerate() {
        let ideal = if n_layers == 0 {
            0.0
        } else {
            log_max * (r as f64) / (n_layers as f64)
        };
        for (c, &sr) in size_red.iter().enumerate() {
            row[c] = (ideal - sr.ln()).abs();
        }
    }

    let mut idxs = if n_layers + 1 >= scales.len() {
        cost.iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .min_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap_or(0)
            })
            .collect::<Vec<_>>()
    } else {
        linear_sum_assignment_min(&cost)
    };
    if !idxs.is_empty() {
        idxs[0] = 0;
        let last_idx = idxs.len() - 1;
        idxs[last_idx] = scales.len() - 1;
    }
    idxs.into_iter().map(|i| scales[i]).collect()
}

fn fold_timespace_to_depth(
    x: &MlxArray,
    t_fold: usize,
    hw_fold: usize,
) -> Result<MlxArray, MlxError> {
    let sh = x.shape();
    let (b, t, h, w, c) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
    let tf = t_fold as i32;
    let hwf = hw_fold as i32;
    let (tn, hn, wn) = (t / tf, h / hwf, w / hwf);
    let r = x.reshape(&[b, tn, tf, hn, hwf, wn, hwf, c])?;
    let tr = r.transpose_axes(&[0, 1, 3, 5, 2, 4, 6, 7])?;
    tr.reshape(&[b, tn, hn, wn, tf * hwf * hwf * c])
}

struct InklingSmallVisionEncoderLayer {
    t_fold: usize,
    hw_fold: usize,
    projection: LinearLike,
    layer_norm: Option<RmsNorm>,
}

impl InklingSmallVisionEncoderLayer {
    fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let mut h = if self.hw_fold > 1 || self.t_fold > 1 {
            fold_timespace_to_depth(x, self.t_fold, self.hw_fold)?
        } else {
            x.clone()
        };
        h = self.projection.forward(&h)?;
        if let Some(ref ln) = self.layer_norm {
            let n = ln.forward(&h)?;
            // Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
            let inv_sqrt2 = MlxArray::from_f32(std::f32::consts::FRAC_1_SQRT_2).astype(n.dtype())?;
            let half = MlxArray::from_f32(0.5).astype(n.dtype())?;
            let one = MlxArray::from_f32(1.0).astype(n.dtype())?;
            let erf_term = ops::erf(&ops::multiply(&n, &inv_sqrt2)?)?;
            h = ops::multiply(&ops::multiply(&n, &half)?, &ops::add(&one, &erf_term)?)?;
        }
        Ok(h)
    }
}

pub struct InklingSmallVisionTower {
    pub config: InklingSmallVisionConfig,
    encoder_layers: Vec<InklingSmallVisionEncoderLayer>,
    final_norm: RmsNorm,
}

impl InklingSmallVisionTower {
    /// Encodes `[num_patches, T, H, W, C]` -> `[num_patches, text_hidden_size]`.
    pub fn forward(&self, pixel_values: &MlxArray) -> Result<MlxArray, MlxError> {
        let num_patches = pixel_values.dim(0);
        let mut h = pixel_values.clone();
        for layer in &self.encoder_layers {
            h = layer.forward(&h)?;
        }
        h = self.final_norm.forward(&h)?;
        h.reshape(&[num_patches, self.config.text_hidden_size as i32])
    }
}

// ============================================================================
// Short Convolution, Attention, MLP, SparseMoE & Cache
// ============================================================================

#[derive(Clone)]
struct InklingSmallShortConv {
    weight: MlxArray, // [C, K] oldest-first
    kernel_size: usize,
}

impl InklingSmallShortConv {
    fn new(weight: MlxArray) -> Result<Self, MlxError> {
        let w = if weight.ndim() == 3 {
            let sh = weight.shape();
            if sh[1] == 1 && sh[2] != 1 {
                weight.reshape(&[sh[0], sh[2]])?
            } else {
                weight.reshape(&[sh[0], sh[1]])?
            }
        } else {
            weight
        };
        let kernel_size = w.dim(1) as usize;
        Ok(Self {
            weight: w,
            kernel_size,
        })
    }

    /// Runs `InklingShortConvolution` (no `1/sqrt(K+1)` factor!) and returns `(out, xp)`
    /// where `xp` has shape `[B, L + K - 1, C]` in F32 for exact rollback stashing.
    fn forward(
        &self,
        x: &MlxArray,
        state: Option<&MlxArray>,
        residual: Option<&MlxArray>,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let b = x.dim(0);
        let c = x.dim(2);
        let k = self.kernel_size as i32;
        let st = match state {
            Some(s) => s.astype(Dtype::Float32)?,
            None => MlxArray::zeros(&[b, k - 1, c], Dtype::Float32)?,
        };
        models::inkling2_short_conv(x, &self.weight, &st, residual, 1.0, false)
    }
}

struct InklingSmallConvCache {
    /// 4 slots: `[k_sconv, v_sconv, attn_sconv, mlp_sconv]` -> `[B, K-1, C]` F32.
    states: [Option<MlxArray>; 4],
    /// Stashed `[state, x]` from the last forward (or rolling window for MTP head blocks).
    stashes: [Option<MlxArray>; 4],
    rolling_cap: usize,
    kernel_size: usize,
}

impl InklingSmallConvCache {
    fn new(kernel_size: usize, rolling_cap: usize) -> Self {
        Self {
            states: [None, None, None, None],
            stashes: [None, None, None, None],
            rolling_cap,
            kernel_size,
        }
    }

    fn update(&mut self, idx: usize, xp: MlxArray, seq_len: i32) -> Result<(), MlxError> {
        let k = self.kernel_size as i32;
        let next_st = xp.slice_axis(1, seq_len, seq_len + k - 1)?;
        self.states[idx] = Some(next_st);
        if self.rolling_cap > 0 {
            let x_part = xp.slice_axis(1, k - 1, k - 1 + seq_len)?;
            let mut roll = match self.stashes[idx].take() {
                Some(prev) => ops::concatenate(&[&prev, &x_part], 1)?,
                None => xp,
            };
            let max_rows = (self.rolling_cap + self.kernel_size - 1) as i32;
            if roll.dim(1) > max_rows {
                let start = roll.dim(1) - max_rows;
                roll = roll.slice_axis(1, start, roll.dim(1))?;
            }
            self.stashes[idx] = Some(roll);
        } else {
            self.stashes[idx] = Some(xp);
        }
        Ok(())
    }

    /// Rewinds by `n_reject` rows from the last verify call (backbone O(1) rollback).
    fn rollback_verify(&mut self, keep: i32) -> Result<(), MlxError> {
        let k = self.kernel_size as i32;
        for idx in 0..4 {
            if let Some(ref xp) = self.stashes[idx]
                && xp.dim(1) >= keep + k - 1
            {
                let st = xp.slice_axis(1, keep, keep + k - 1)?;
                self.states[idx] = Some(st);
            }
        }
        Ok(())
    }

    /// Rewinds `trim_rows` rows from a rolling stash (MTP head block cross-cycle trim).
    fn trim_rolling(&mut self, trim_rows: i32) -> Result<bool, MlxError> {
        if trim_rows <= 0 {
            return Ok(true);
        }
        let k = self.kernel_size as i32;
        for stash in &self.stashes {
            let Some(roll) = stash else {
                return Ok(false);
            };
            if roll.dim(1) - trim_rows < k - 1 {
                return Ok(false);
            }
        }
        for idx in 0..4 {
            let roll = self.stashes[idx].take().unwrap();
            let new_len = roll.dim(1) - trim_rows;
            let trimmed = roll.slice_axis(1, 0, new_len)?;
            let st = trimmed.slice_axis(1, new_len - (k - 1), new_len)?;
            self.states[idx] = Some(st);
            self.stashes[idx] = Some(trimmed);
        }
        Ok(true)
    }

    fn reset(&mut self) {
        self.states = [None, None, None, None];
        self.stashes = [None, None, None, None];
    }

    fn rewind_capacity(&self) -> usize {
        let k_minus_1 = self.kernel_size.saturating_sub(1);
        let mut cap = usize::MAX;
        for st in &self.stashes {
            match st {
                Some(a) => cap = cap.min((a.dim(1) as usize).saturating_sub(k_minus_1)),
                None => return 0,
            }
        }
        if cap == usize::MAX { 0 } else { cap }
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        for s in self.states.iter().flatten() {
            out.push(s);
        }
        if self.rolling_cap > 0 {
            for s in self.stashes.iter().flatten() {
                out.push(s);
            }
        }
    }
}

struct InklingSmallLayerCache {
    k: Option<MlxArray>, // [B, H_kv, S, D]
    v: Option<MlxArray>,
    offset: usize,
    conv: InklingSmallConvCache,
}

impl InklingSmallLayerCache {
    fn new(kernel_size: usize, rolling_cap: usize) -> Self {
        Self {
            k: None,
            v: None,
            offset: 0,
            conv: InklingSmallConvCache::new(kernel_size, rolling_cap),
        }
    }

    fn update_kv(&mut self, k_new: &MlxArray, v_new: &MlxArray) -> Result<(MlxArray, MlxArray), MlxError> {
        let l = k_new.dim(2) as usize;
        let (k_cat, v_cat) = match (&self.k, &self.v) {
            (Some(kp), Some(vp)) => (
                ops::concatenate(&[kp, k_new], 2)?,
                ops::concatenate(&[vp, v_new], 2)?,
            ),
            _ => (k_new.clone(), v_new.clone()),
        };
        self.offset += l;
        self.k = Some(k_cat.clone());
        self.v = Some(v_cat.clone());
        Ok((k_cat, v_cat))
    }

    fn trim_kv(&mut self, trim: usize) -> Result<(), MlxError> {
        if trim == 0 {
            return Ok(());
        }
        let new_off = self.offset.saturating_sub(trim);
        if new_off == 0 {
            self.k = None;
            self.v = None;
            self.offset = 0;
        } else {
            if let Some(ref k) = self.k {
                self.k = Some(k.slice_axis(2, 0, new_off as i32)?);
            }
            if let Some(ref v) = self.v {
                self.v = Some(v.slice_axis(2, 0, new_off as i32)?);
            }
            self.offset = new_off;
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.k = None;
        self.v = None;
        self.offset = 0;
        self.conv.reset();
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(ref k) = self.k {
            out.push(k);
        }
        if let Some(ref v) = self.v {
            out.push(v);
        }
        self.conv.collect_eval_arrays(out);
    }
}

pub struct InklingSmallCache {
    layers: Vec<InklingSmallLayerCache>,
    max_context: usize,
}

impl InklingSmallCache {
    pub fn new(num_layers: usize, kernel_size: usize) -> Self {
        Self {
            layers: (0..num_layers)
                .map(|_| InklingSmallLayerCache::new(kernel_size, 0))
                .collect(),
            max_context: usize::MAX,
        }
    }

    pub fn rollback_speculative(&mut self, n_accepted: usize, n_drafted: usize) -> Result<(), MlxError> {
        let trim = n_drafted.saturating_sub(n_accepted);
        let keep = (n_accepted + 1) as i32;
        for lc in &mut self.layers {
            lc.trim_kv(trim)?;
            lc.conv.rollback_verify(keep)?;
        }
        Ok(())
    }
}

impl LlmCache for InklingSmallCache {
    fn token_pos(&self) -> usize {
        self.layers.first().map(|l| l.offset).unwrap_or(0)
    }

    fn set_max_context(&mut self, max_ctx: usize) {
        self.max_context = max_ctx;
    }

    fn reset(&mut self) {
        for lc in &mut self.layers {
            lc.reset();
        }
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        for lc in &self.layers {
            lc.collect_eval_arrays(out);
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[allow(clippy::large_enum_variant)]
enum QkvrProj {
    Fused(LinearLike),
    Split {
        q_proj: LinearLike,
        k_proj: LinearLike,
        v_proj: LinearLike,
        r_proj: LinearLike,
    },
}

struct InklingSmallAttention {
    #[allow(dead_code)]
    is_sliding: bool,
    head_dim: usize,
    n_heads: usize,
    n_kv: usize,
    sliding: usize,
    rel_extent: usize,
    d_rel: usize,
    scale: f32, // muP: 1.0 / head_dim
    log_floor: Option<usize>,
    log_alpha: f32,
    qkvr: QkvrProj,
    o_proj: LinearLike,
    k_sconv: InklingSmallShortConv,
    v_sconv: InklingSmallShortConv,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    rel_proj: MlxArray, // [d_rel, rel_extent]
}

fn build_banded_additive_mask(
    rel: &MlxArray,      // [B, L, H, d_rel]
    rel_proj: &MlxArray, // [d_rel, rel_extent]
    q_offset: usize,
    s_len: usize,
    sliding: usize,
    rel_extent: usize,
) -> Result<MlxArray, MlxError> {
    let dt = rel.dtype();
    let b = rel.dim(0);
    let l = rel.dim(1);
    let h = rel.dim(2);
    let s = s_len as i32;
    let proj_dt = if rel_proj.dtype() == dt {
        rel_proj.clone()
    } else {
        rel_proj.astype(dt)?
    };
    // rl: [B, H, L, rel_extent]
    let rl = ops::matmul(rel, &proj_dt)?.transpose_axes(&[0, 2, 1, 3])?;
    let qp = ops::add(
        &ops::arange(0.0, l as f64, 1.0, Dtype::Int32)?,
        &MlxArray::from_i32(q_offset as i32),
    )?
    .reshape(&[l, 1])?;
    let kp = ops::arange(0.0, s as f64, 1.0, Dtype::Int32)?.reshape(&[1, s])?;
    let dist = ops::subtract(&qp, &kp)?; // [L, S]
    let clamped = ops::clip(
        &dist,
        Some(&MlxArray::from_i32(0)),
        Some(&MlxArray::from_i32((rel_extent - 1) as i32)),
    )?;
    let gidx = ops::broadcast_to(&clamped.reshape(&[1, 1, l, s])?, &[b, h, l, s])?;
    let mut pb = ops::take_along_axis(&rl, &gidx, -1)?;
    let outside = ops::greater_equal(&dist, &MlxArray::from_i32(rel_extent as i32))?
        .reshape(&[1, 1, l, s])?;
    let zero = MlxArray::from_f32(0.0).astype(dt)?;
    pb = ops::where_cond(&outside, &zero, &pb)?;
    let mut neg = ops::less(&dist, &MlxArray::from_i32(0))?;
    if sliding > 0 {
        let too_far = ops::greater_equal(&dist, &MlxArray::from_i32(sliding as i32))?;
        neg = ops::logical_or(&neg, &too_far)?;
    }
    let neg_inf = MlxArray::from_f32(-1e30).astype(dt)?;
    ops::where_cond(&neg.reshape(&[1, 1, l, s])?, &neg_inf, &pb)?.astype(dt)
}

impl InklingSmallAttention {
    fn forward(
        &self,
        x: &MlxArray,
        mut cache: Option<&mut InklingSmallLayerCache>,
    ) -> Result<MlxArray, MlxError> {
        let b = x.dim(0);
        let l = x.dim(1);
        let dq = (self.n_heads * self.head_dim) as i32;
        let dk = (self.n_kv * self.head_dim) as i32;
        let dv = dk;
        let dr = (self.n_heads * self.d_rel) as i32;

        let (q_lin, k_lin, v_lin, r_lin) = match &self.qkvr {
            QkvrProj::Fused(proj) => {
                let qkvr = proj.forward(x)?;
                (
                    qkvr.slice_axis(2, 0, dq)?,
                    qkvr.slice_axis(2, dq, dq + dk)?,
                    qkvr.slice_axis(2, dq + dk, dq + dk + dv)?,
                    qkvr.slice_axis(2, dq + dk + dv, dq + dk + dv + dr)?,
                )
            }
            QkvrProj::Split {
                q_proj,
                k_proj,
                v_proj,
                r_proj,
            } => (
                q_proj.forward(x)?,
                k_proj.forward(x)?,
                v_proj.forward(x)?,
                r_proj.forward(x)?,
            ),
        };

        let (k_c, k_xp) = self.k_sconv.forward(
            &k_lin,
            cache.as_deref().and_then(|c| c.conv.states[0].as_ref()),
            None,
        )?;
        let (v_c, v_xp) = self.v_sconv.forward(
            &v_lin,
            cache.as_deref().and_then(|c| c.conv.states[1].as_ref()),
            None,
        )?;
        if let Some(ref mut c) = cache {
            c.conv.update(0, k_xp, l)?;
            c.conv.update(1, v_xp, l)?;
        }

        let r = r_lin.reshape(&[b, l, self.n_heads as i32, self.d_rel as i32])?;
        let mut q = self
            .q_norm
            .forward(&q_lin.reshape(&[b, l, self.n_heads as i32, self.head_dim as i32])?)?
            .transpose_axes(&[0, 2, 1, 3])?;
        let mut k = self
            .k_norm
            .forward(&k_c.reshape(&[b, l, self.n_kv as i32, self.head_dim as i32])?)?
            .transpose_axes(&[0, 2, 1, 3])?;
        let mut v = v_c
            .reshape(&[b, l, self.n_kv as i32, self.head_dim as i32])?
            .transpose_axes(&[0, 2, 1, 3])?;

        if let Some(ref mut c) = cache {
            let (kf, vf) = c.update_kv(&k, &v)?;
            k = kf;
            v = vf;
        }
        let mut s_len = k.dim(2) as usize;
        if self.sliding > 0 && s_len > self.sliding + (l as usize) - 1 {
            let cut = (s_len - (self.sliding + (l as usize) - 1)) as i32;
            k = k.slice_axis(2, cut, s_len as i32)?;
            v = v.slice_axis(2, cut, s_len as i32)?;
            s_len = k.dim(2) as usize;
        }
        let offset = s_len - (l as usize);

        let mut mask =
            build_banded_additive_mask(&r, &self.rel_proj, offset, s_len, self.sliding, self.rel_extent)?;

        if let Some(floor) = self.log_floor {
            let qpos = ops::add(
                &ops::arange(0.0, l as f64, 1.0, Dtype::Float32)?,
                &MlxArray::from_f32((offset + 1) as f32),
            )?;
            let ratio = ops::maximum(
                &ops::divide(&qpos, &MlxArray::from_f32(floor as f32))?,
                &MlxArray::from_f32(1.0),
            )?;
            let tau = ops::add(
                &MlxArray::from_f32(1.0),
                &ops::multiply(&MlxArray::from_f32(self.log_alpha), &ops::log(&ratio)?)?,
            )?
            .reshape(&[1, 1, l, 1])?
            .astype(x.dtype())?;
            q = ops::multiply(&q, &tau)?;
            let valid = ops::greater(&mask, &MlxArray::from_f32(-1e29).astype(mask.dtype())?)?;
            let scaled_mask = ops::multiply(&mask, &tau)?;
            mask = ops::where_cond(&valid, &scaled_mask, &mask)?;
        }

        let attn = fast::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            self.scale,
            "array",
            Some(&mask),
            None,
        )?;
        let merged = attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, l, dq])?;
        self.o_proj.forward(&merged)
    }
}

struct InklingSmallDenseMlp {
    gate_proj: LinearLike,
    up_proj: LinearLike,
    down_proj: LinearLike,
    global_scale: MlxArray, // [1]
}

impl InklingSmallDenseMlp {
    fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let g = self.gate_proj.forward(x)?;
        let u = self.up_proj.forward(x)?;
        let act = ops::multiply(&ops::silu(&g)?, &u)?;
        let out = self.down_proj.forward(&act)?;
        let gs = self.global_scale.astype(out.dtype())?;
        ops::multiply(&out, &gs)
    }
}

struct InklingSmallSwitchGlu {
    gate_proj: SwitchLinear,
    up_proj: SwitchLinear,
    down_proj: SwitchLinear,
    gate_scale: Option<MlxArray>, // [E] F32 (NVFP4 s13)
    out_scale: Option<MlxArray>,  // [E] F32 (NVFP4 s13 * s2)
}

impl InklingSmallSwitchGlu {
    fn forward(&self, x: &MlxArray, idx: &MlxArray) -> Result<MlxArray, MlxError> {
        // x: [N, D], idx: [N, K] -> [N, K, D]
        let n = x.dim(0);
        let d = x.dim(1);
        let xe = x.reshape(&[n, 1, 1, d])?;
        let mut xg = self.gate_proj.apply(&xe, idx, false)?;
        let xu = self.up_proj.apply(&xe, idx, false)?;
        if let Some(ref gs) = self.gate_scale {
            let s = ops::take_axis(gs, idx, 0)?
                .astype(xg.dtype())?
                .reshape(&[n, idx.dim(1), 1, 1])?;
            xg = ops::multiply(&xg, &s)?;
        }
        let act = ops::multiply(&ops::silu(&xg)?, &xu)?;
        let mut out = self.down_proj.apply(&act, idx, false)?;
        if let Some(ref os) = self.out_scale {
            let s = ops::take_axis(os, idx, 0)?
                .astype(out.dtype())?
                .reshape(&[n, idx.dim(1), 1, 1])?;
            out = ops::multiply(&out, &s)?;
        }
        out.reshape(&[n, idx.dim(1), d])
    }
}

struct InklingSmallSharedExperts {
    gate_proj: LinearLike,
    up_proj: LinearLike,
    down_proj: LinearLike,
}

impl InklingSmallSharedExperts {
    fn forward(&self, x: &MlxArray, gamma: &MlxArray) -> Result<MlxArray, MlxError> {
        let g = self.gate_proj.forward(x)?;
        let u = self.up_proj.forward(x)?;
        let act = ops::multiply(&ops::multiply(&ops::silu(&g)?, &u)?, gamma)?;
        self.down_proj.forward(&act)
    }
}

struct InklingSmallSparseMoE {
    n_routed: usize,
    n_shared: usize,
    top_k: usize,
    route_scale: f32,
    intermediate_size: usize,
    gate_weight: MlxArray,             // [R + SH, D]
    e_score_correction_bias: MlxArray, // [R]
    global_scale: MlxArray,            // [1]
    switch_mlp: InklingSmallSwitchGlu,
    shared_experts: InklingSmallSharedExperts,
}

impl InklingSmallSparseMoE {
    fn route(&self, logits: &MlxArray) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
        // logits: [N, R + SH]
        let n = logits.dim(0);
        let r = self.n_routed as i32;
        let sh = self.n_shared as i32;
        let k = self.top_k as i32;
        let lf = logits.astype(Dtype::Float32)?;
        let routed_logits = lf.slice_axis(1, 0, r)?;
        let shared_logits = lf.slice_axis(1, r, r + sh)?;
        let scores = ops::sigmoid(&routed_logits)?;
        let sfc = ops::add(&scores, &self.e_score_correction_bias.astype(Dtype::Float32)?)?;
        let neg_sfc = ops::negative(&sfc)?;
        let idx = ops::argsort_axis(&neg_sfc, -1)?
            .slice_axis(1, 0, k)?
            .astype(Dtype::UInt32)?;
        let picked_logits = ops::take_along_axis(&routed_logits, &idx, -1)?;
        let tl = ops::concatenate(&[&picked_logits, &shared_logits], -1)?; // [N, K + SH]
        // Exact logsigmoid(tl) = -logaddexp(0, -tl)
        let zero = MlxArray::from_f32(0.0);
        let neg_tl = ops::negative(&tl)?;
        let max_z = ops::maximum(&neg_tl, &zero)?;
        let abs_neg = ops::abs(&neg_tl)?;
        let lad = ops::add(
            &max_z,
            &ops::log(&ops::add(&MlxArray::from_f32(1.0), &ops::exp(&ops::negative(&abs_neg)?)?)?)?,
        )?;
        let lp = ops::negative(&lad)?;
        let lse = ops::logsumexp_axis(&lp, -1, true)?;
        let scale = ops::multiply(
            &MlxArray::from_f32(self.route_scale),
            &self.global_scale.astype(Dtype::Float32)?,
        )?;
        let w = ops::multiply(&ops::exp(&ops::subtract(&lp, &lse)?)?, &scale)?;
        let topk_w = w.slice_axis(1, 0, k)?.astype(logits.dtype())?;
        let shared_w = w.slice_axis(1, k, k + sh)?.astype(logits.dtype())?;
        let gamma = ops::broadcast_to(
            &shared_w.reshape(&[n, sh, 1])?,
            &[n, sh, self.intermediate_size as i32],
        )?
        .reshape(&[n, sh * (self.intermediate_size as i32)])?;
        Ok((idx, topk_w, gamma))
    }

    fn forward(
        &self,
        x: &MlxArray,
        capture_experts: bool,
    ) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
        let b = x.dim(0);
        let l = x.dim(1);
        let d = x.dim(2);
        let xf = x.reshape(&[b * l, d])?;
        let gw = if self.gate_weight.dtype() == xf.dtype() {
            self.gate_weight.clone()
        } else {
            self.gate_weight.astype(xf.dtype())?
        };
        let logits = ops::matmul(&xf, &gw.transpose()?)?;
        let (idx, topk_w, gamma) = self.route(&logits)?;
        let routed = self.switch_mlp.forward(&xf, &idx)?; // [N, K, D]
        let yr = ops::sum_axis(
            &ops::multiply(&routed, &topk_w.reshape(&[b * l, self.top_k as i32, 1])?)?,
            -2,
            false,
        )?;
        let ys = self.shared_experts.forward(&xf, &gamma)?;
        let y = ops::add(&yr, &ys)?.reshape(&[b, l, d])?.astype(x.dtype())?;
        Ok((y, capture_experts.then_some(idx)))
    }
}

#[allow(clippy::large_enum_variant)]
enum InklingSmallMlp {
    Dense(InklingSmallDenseMlp),
    MoE(InklingSmallSparseMoE),
}

struct InklingSmallLayer {
    self_attn: InklingSmallAttention,
    mlp: InklingSmallMlp,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    attn_sconv: InklingSmallShortConv,
    mlp_sconv: InklingSmallShortConv,
}

impl InklingSmallLayer {
    fn forward(
        &self,
        x: &MlxArray,
        mut cache: Option<&mut InklingSmallLayerCache>,
        capture_experts: bool,
    ) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
        let l = x.dim(1);
        let a_in = self.input_layernorm.forward(x)?;
        let r_attn = self.self_attn.forward(&a_in, cache.as_deref_mut())?;
        let (h, a_xp) = self.attn_sconv.forward(
            &r_attn,
            cache.as_deref().and_then(|c| c.conv.states[2].as_ref()),
            Some(x),
        )?;
        if let Some(ref mut c) = cache {
            c.conv.update(2, a_xp, l)?;
        }

        let m_in = self.post_attention_layernorm.forward(&h)?;
        let (r_mlp, exp_idx) = match &self.mlp {
            InklingSmallMlp::Dense(d) => (d.forward(&m_in)?, None),
            InklingSmallMlp::MoE(m) => m.forward(&m_in, capture_experts)?,
        };
        let (out, m_xp) = self.mlp_sconv.forward(
            &r_mlp,
            cache.as_deref().and_then(|c| c.conv.states[3].as_ref()),
            Some(&h),
        )?;
        if let Some(ref mut c) = cache {
            c.conv.update(3, m_xp, l)?;
        }
        Ok((out, exp_idx))
    }
}

// ============================================================================
// 8-Head Chained MTP (`InklingSmallMtp` + `InklingSmallMtpState`)
// ============================================================================

struct InklingSmallMtpBlock {
    embed_norm: RmsNorm,
    hidden_norm: RmsNorm,
    input_proj: LinearLike,
    transformer_block: InklingSmallLayer,
}

impl InklingSmallMtpBlock {
    fn forward(
        &self,
        hidden_states: &MlxArray,     // [1, L, H]
        double_norm_emb: &MlxArray,   // [1, L, H] already passed through backbone.embed()
        cache: Option<&mut InklingSmallLayerCache>,
    ) -> Result<MlxArray, MlxError> {
        let h_norm = self.hidden_norm.forward(hidden_states)?;
        let e_norm = self.embed_norm.forward(double_norm_emb)?;
        let cat = ops::concatenate(&[&h_norm, &e_norm], -1)?;
        let proj = self.input_proj.forward(&cat)?;
        let (out, _) = self.transformer_block.forward(&proj, cache, false)?;
        Ok(out)
    }
}

pub struct InklingSmallMtp {
    blocks: Vec<InklingSmallMtpBlock>,
    sconv_k: usize,
}

impl InklingSmallMtp {
    pub fn num_heads(&self) -> usize {
        self.blocks.len()
    }
}

/// Persistent per-request 8-head MTP speculative state (mirrors `_InklingMTPCacheList`).
pub struct InklingSmallMtpState {
    caches: Vec<InklingSmallLayerCache>,
    base: Vec<usize>,
    valid_rows: Vec<usize>,
    frontier: usize,
    /// Recent committed pairs `(trunk_pre_norm [1, r, H], token [1, r] u32)`.
    ring_hid: Option<MlxArray>,
    ring_tok: Option<MlxArray>,
    /// Uncommitted pairs buffered during `observe_speculative_taps` before the next fold.
    pending_hid_chunks: Vec<MlxArray>,
    pending_tok_chunks: Vec<u32>,
    /// The last observed trunk pre-norm hidden waiting for the next committed token to form a pair.
    dangling_hid: Option<MlxArray>,
}

impl InklingSmallMtpState {
    pub fn new(num_heads: usize, sconv_k: usize) -> Self {
        Self {
            caches: (0..num_heads)
                .map(|_| InklingSmallLayerCache::new(sconv_k, MTP_STASH_ROWS))
                .collect(),
            base: vec![0; num_heads],
            valid_rows: vec![0; num_heads],
            frontier: 0,
            ring_hid: None,
            ring_tok: None,
            pending_hid_chunks: Vec::new(),
            pending_tok_chunks: Vec::new(),
            dangling_hid: None,
        }
    }

    fn push_observed_step(&mut self, pre_norm_slice: &MlxArray, tokens: &[u32], keep: usize) -> Result<(), MlxError> {
        let n = keep.min(tokens.len()).min(pre_norm_slice.dim(1) as usize);
        for (i, &tok) in tokens.iter().take(n).enumerate() {
            if let Some(prev_h) = self.dangling_hid.take() {
                self.pending_hid_chunks.push(prev_h);
                self.pending_tok_chunks.push(tok);
            }
            let hi = pre_norm_slice.slice_axis(1, i as i32, i as i32 + 1)?;
            self.dangling_hid = Some(hi);
        }
        Ok(())
    }

    fn commit_anchor(&mut self, anchor_tok: u32) {
        if let Some(prev_h) = self.dangling_hid.take() {
            self.pending_hid_chunks.push(prev_h);
            self.pending_tok_chunks.push(anchor_tok);
        }
    }
    pub fn reset(&mut self) {
        for c in &mut self.caches {
            c.reset();
        }
        self.base.fill(0);
        self.valid_rows.fill(0);
        self.frontier = 0;
        self.ring_hid = None;
        self.ring_tok = None;
        self.pending_hid_chunks.clear();
        self.pending_tok_chunks.clear();
        self.dangling_hid = None;
    }

    pub fn base(&self) -> &[usize] {
        &self.base
    }

    pub fn valid_rows(&self) -> &[usize] {
        &self.valid_rows
    }

    pub fn offsets(&self) -> Vec<usize> {
        self.caches.iter().map(|c| c.offset).collect()
    }

    pub fn frontier(&self) -> usize {
        self.frontier
    }
}

impl SpeculativeDraftState for InklingSmallMtpState {

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(ref rh) = self.ring_hid {
            out.push(rh);
        }
        if let Some(ref rt) = self.ring_tok {
            out.push(rt);
        }
        if let Some(ref dh) = self.dangling_hid {
            out.push(dh);
        }
        for p in &self.pending_hid_chunks {
            out.push(p);
        }
        for c in &self.caches {
            c.collect_eval_arrays(out);
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// Graph Spec
// ============================================================================

pub fn build_inkling_small_graph_spec(model_id: &str, cfg: &InklingSmallTextConfig) -> ModelGraphSpec {
    let mut nodes = Vec::with_capacity(cfg.num_hidden_layers + 3);
    let mut edges = Vec::with_capacity(cfg.num_hidden_layers + 2);
    nodes.push(GraphNode {
        id: 0,
        label: "Embedding + RMSNorm".to_string(),
        stage: "embed".to_string(),
        layer_idx: None,
        layer_type: "embedding".to_string(),
        num_experts: None,
        top_k: None,
    });
    let mut prev = 0usize;
    for i in 0..cfg.num_hidden_layers {
        let is_moe = !cfg.layer_is_dense(i);
        let id = i + 1;
        let kind_tag = if cfg.layer_is_sliding(i) { "SWA" } else { "Full" };
        nodes.push(GraphNode {
            id,
            label: format!(
                "L{i} {kind_tag} {}",
                if is_moe { "MoE" } else { "Dense" }
            ),
            stage: "decoder".to_string(),
            layer_idx: Some(i),
            layer_type: if cfg.layer_is_sliding(i) {
                "sliding_attention".to_string()
            } else {
                "full_attention".to_string()
            },
            num_experts: is_moe.then_some(cfg.n_routed_experts),
            top_k: is_moe.then_some(cfg.num_experts_per_tok),
        });
        edges.push(GraphEdge {
            from: prev,
            to: id,
            label: None,
        });
        prev = id;
    }
    let lm_head_id = cfg.num_hidden_layers + 1;
    nodes.push(GraphNode {
        id: lm_head_id,
        label: "Final Norm + muP LM Head".to_string(),
        stage: "lm_head".to_string(),
        layer_idx: None,
        layer_type: "lm_head".to_string(),
        num_experts: None,
        top_k: None,
    });
    edges.push(GraphEdge {
        from: prev,
        to: lm_head_id,
        label: None,
    });
    if cfg.mtp_num_hidden_layers > 0 {
        let mtp_id = lm_head_id + 1;
        nodes.push(GraphNode {
            id: mtp_id,
            label: format!("{}-Head Chained MTP", cfg.mtp_num_hidden_layers),
            stage: "mtp".to_string(),
            layer_idx: None,
            layer_type: "mtp".to_string(),
            num_experts: None,
            top_k: None,
        });
        edges.push(GraphEdge {
            from: prev,
            to: mtp_id,
            label: Some("pre_final_norm".to_string()),
        });
    }
    ModelGraphSpec {
        model_id: model_id.to_string(),
        arch: ArchitectureId::InklingSmall.to_string(),
        nodes,
        edges,
    }
}

// ============================================================================
// `InklingSmallModel`
// ============================================================================

pub struct InklingSmallModel {
    pub model_id: String,
    pub config: InklingSmallConfig,
    embed_tokens: MaybeQuantizedEmbedding,
    embed_norm: Option<RmsNorm>,
    layers: Vec<InklingSmallLayer>,
    norm: RmsNorm,
    lm_head: Option<LinearLike>,
    pub vision_tower: Option<InklingSmallVisionTower>,
    pub mtp: Option<InklingSmallMtp>,
    adapter: Arc<Inkling2ChatAdapter>,
    graph: ModelGraphSpec,
}

impl InklingSmallModel {
    pub fn mtp_num_heads(&self) -> usize {
        self.mtp.as_ref().map(|m| m.num_heads()).unwrap_or(0)
    }

    /// Embedding lookup including backbone `embed_norm` when `use_embed_norm` is enabled.
    pub fn embed(&self, ids: &MlxArray) -> Result<MlxArray, MlxError> {
        let h = self.embed_tokens.forward(ids)?;
        if let Some(ref en) = self.embed_norm {
            en.forward(&h)
        } else {
            Ok(h)
        }
    }

    /// Computes logits from a normalized (or raw MTP) hidden state `[B, L, H]`.
    fn logits_from_hidden_raw(&self, h: &MlxArray) -> Result<MlxArray, MlxError> {
        let scaled = if (self.config.text_config.logits_mup_width_multiplier - 1.0).abs() > 1e-6 {
            ops::divide(
                h,
                &MlxArray::from_f32(self.config.text_config.logits_mup_width_multiplier)
                    .astype(h.dtype())?,
            )?
        } else {
            h.clone()
        };
        let mut logits = match &self.lm_head {
            Some(head) => head.forward(&scaled)?,
            None => self.embed_tokens.as_linear(&scaled)?,
        };
        let uv = self.config.text_config.effective_unpadded_vocab_size();
        let v = logits.dim(logits.ndim() as i32 - 1) as usize;
        if uv < v {
            let idx = ops::arange(0.0, v as f64, 1.0, Dtype::Int32)?;
            let keep = ops::less(&idx, &MlxArray::from_i32(uv as i32))?;
            let neg_inf = MlxArray::from_f32(f32::NEG_INFINITY).astype(logits.dtype())?;
            logits = ops::where_cond(&keep, &logits, &neg_inf)?;
        }
        Ok(logits)
    }

    #[allow(clippy::type_complexity)]
    fn forward_backbone(
        &self,
        tokens: &[u32],
        cache: Option<&mut InklingSmallCache>,
        logits_mode: LogitsMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<(MlxArray, MlxArray, Vec<(usize, MlxArray)>), MlxError> {
        let l = tokens.len() as i32;
        let ids = MlxArray::from_slice_u32(tokens, &[1, l])?;
        let mut h = self.embed(&ids)?;
        let capture_experts = trace.is_some_and(|t| t.expert_tracing_enabled());
        let mut expert_indices = Vec::new();
        let mut cache_opt = cache;
        for (i, layer) in self.layers.iter().enumerate() {
            let lc = cache_opt.as_deref_mut().map(|c| &mut c.layers[i]);
            let (next_h, exp) = layer.forward(&h, lc, capture_experts)?;
            h = next_h;
            if let Some(e) = exp {
                expert_indices.push((i, e));
            }
        }
        let pre_norm = h;
        let logits = match logits_mode {
            LogitsMode::LastTokenOnly => {
                let last = pre_norm.slice_axis(1, l - 1, l)?;
                let post_norm = self.norm.forward(&last)?;
                self.logits_from_hidden_raw(&post_norm)?
            }
            LogitsMode::AllTokens => {
                let post_norm = self.norm.forward(&pre_norm)?;
                self.logits_from_hidden_raw(&post_norm)?
            }
            LogitsMode::Skip => MlxArray::zeros(
                &[1, 0, self.config.text_config.vocab_size as i32],
                pre_norm.dtype(),
            )?,
        };
        Ok((logits, pre_norm, expert_indices))
    }

    /// Loads an `InklingSmallModel` from a Safetensors directory (supports both raw
    /// `model.llm.*` / `model.mtp.layers.*` and sanitized `language_model.model.*` /
    /// `language_model.mtp.blocks.*` weight layouts).
    pub fn load_from_dir(
        model_id: &str,
        dir: &Path,
        language_only: bool,
        load_mtp: bool,
    ) -> Result<Self, MlxError> {
        let cfg_raw = std::fs::read_to_string(dir.join("config.json")).map_err(|e| {
            MlxError::InvalidArg(format!(
                "failed to read Inkling Small config.json in {}: {e}",
                dir.display()
            ))
        })?;
        let mut config = InklingSmallConfig::from_json_str(&cfg_raw)?;
        if config.quant_meta.is_none() {
            config.quant_meta = load_hf_quant_config_fallback(dir);
        }
        let tc = &config.text_config;
        let loader = SafetensorsLoader::open(dir)?;
        let all_keys: HashSet<String> = loader.keys().map(|s| s.to_string()).collect();

        let pick = |candidates: &[String]| -> Result<String, MlxError> {
            for c in candidates {
                if all_keys.contains(c) {
                    return Ok(c.clone());
                }
            }
            Err(MlxError::InvalidArg(format!(
                "missing Inkling Small tensor; tried {:?}",
                candidates
            )))
        };

        let load_linear_candidates = |prefixes: &[String]| -> Result<LinearLike, MlxError> {
            for prefix in prefixes {
                if loader.has_trellis(prefix) {
                    return loader.load_linear(prefix);
                }
                let w_key = format!("{prefix}.weight");
                if all_keys.contains(&w_key) {
                    if loader.has_oqh_v1(prefix) {
                        return loader.load_linear(prefix);
                    }
                    let s_key = format!("{prefix}.scales");
                    let b_key = format!("{prefix}.biases");
                    let gs_key = format!("{prefix}.global_scale");
                    let bias_key = format!("{prefix}.bias");
                    let w = loader.load_tensor(&w_key)?;
                    let linear_bias = if all_keys.contains(&bias_key) {
                        Some(loader.load_tensor(&bias_key)?)
                    } else {
                        None
                    };
                    if all_keys.contains(&s_key) {
                        let s = loader.load_tensor(&s_key)?;
                        let b = if all_keys.contains(&b_key) {
                            Some(loader.load_tensor(&b_key)?)
                        } else {
                            None
                        };
                        let (bits, gs, mode) = quant_spec_for_path(
                            config.quant_meta.as_ref(),
                            prefix,
                            b.is_some(),
                        );
                        let global_scale = if all_keys.contains(&gs_key) {
                            Some(loader.load_tensor(&gs_key)?)
                        } else {
                            None
                        };
                        return Ok(LinearLike::Quantized(
                            QuantizedLinear::from_parts_with_global_scale(
                                w,
                                s,
                                b,
                                linear_bias,
                                global_scale,
                                gs,
                                bits,
                                mode,
                            ),
                        ));
                    }
                    return Ok(LinearLike::Dense(Linear::from_weights(w, linear_bias)));
                }
            }
            Err(MlxError::InvalidArg(format!(
                "missing Inkling Small linear; tried {:?}",
                prefixes
            )))
        };

        let load_sconv_candidates = |candidates: &[String]| -> Result<InklingSmallShortConv, MlxError> {
            let k = pick(candidates)?;
            InklingSmallShortConv::new(loader.load_tensor(&k)?)
        };

        // Embedding
        let embed_prefix = if all_keys.contains("language_model.model.embed_tokens.weight") {
            "language_model.model.embed_tokens"
        } else if all_keys.contains("model.embed_tokens.weight") {
            "model.embed_tokens"
        } else {
            "model.llm.embed"
        };
        let embed_w = loader.load_tensor(&format!("{embed_prefix}.weight"))?;
        let embed_tokens = if all_keys.contains(&format!("{embed_prefix}.scales")) {
            let s = loader.load_tensor(&format!("{embed_prefix}.scales"))?;
            let b = if all_keys.contains(&format!("{embed_prefix}.biases")) {
                Some(loader.load_tensor(&format!("{embed_prefix}.biases"))?)
            } else {
                None
            };
            let (bits, gs, mode) =
                quant_spec_for_path(config.quant_meta.as_ref(), embed_prefix, b.is_some());
            MaybeQuantizedEmbedding::Quantized(QuantizedEmbedding::from_parts(
                embed_w, s, b, gs, bits, mode,
            ))
        } else {
            MaybeQuantizedEmbedding::Dense(Embedding::from_weight(embed_w))
        };

        let embed_norm = if tc.use_embed_norm {
            let k = pick(&[
                "language_model.model.embed_norm.weight".into(),
                "model.embed_norm.weight".into(),
                "model.llm.embed_norm.weight".into(),
            ])?;
            Some(RmsNorm::from_weight(
                loader.load_tensor(&k)?,
                RmsNormConfig::standard(tc.rms_norm_eps),
            )?)
        } else {
            None
        };

        let norm_k = pick(&[
            "language_model.model.norm.weight".into(),
            "model.norm.weight".into(),
            "model.llm.norm.weight".into(),
        ])?;
        let norm = RmsNorm::from_weight(
            loader.load_tensor(&norm_k)?,
            RmsNormConfig::standard(tc.rms_norm_eps),
        )?;

        let lm_head = if tc.tie_word_embeddings {
            None
        } else {
            Some(load_linear_candidates(&[
                "language_model.lm_head".into(),
                "lm_head".into(),
                "model.llm.unembed".into(),
            ])?)
        };

        let load_layer = |layer_idx: usize,
                          is_sliding: bool,
                          is_dense: bool,
                          prefixes: &[String]|
         -> Result<InklingSmallLayer, MlxError> {
            let head_dim = if is_sliding { tc.swa_head_dim } else { tc.head_dim };
            let n_heads = if is_sliding {
                tc.swa_num_attention_heads
            } else {
                tc.num_attention_heads
            };
            let n_kv = if is_sliding {
                tc.swa_num_key_value_heads
            } else {
                tc.num_key_value_heads
            };
            let sliding = if is_sliding { tc.sliding_window_size } else { 0 };
            let rel_extent = if is_sliding {
                tc.sliding_window_size
            } else {
                tc.rel_extent
            };
            let p_map = |sub: &str| -> Vec<String> {
                prefixes.iter().map(|p| format!("{p}.{sub}")).collect()
            };

            let qkvr = if prefixes
                .iter()
                .any(|p| loader.has_linear(&format!("{p}.self_attn.qkvr_proj")))
            {
                QkvrProj::Fused(load_linear_candidates(&p_map("self_attn.qkvr_proj"))?)
            } else {
                let mut q_c = p_map("self_attn.q_proj");
                q_c.extend(p_map("attn.wq_du"));
                let mut k_c = p_map("self_attn.k_proj");
                k_c.extend(p_map("attn.wk_dv"));
                let mut v_c = p_map("self_attn.v_proj");
                v_c.extend(p_map("attn.wv_dv"));
                let mut r_c = p_map("self_attn.r_proj");
                r_c.extend(p_map("attn.wr_du"));
                QkvrProj::Split {
                    q_proj: load_linear_candidates(&q_c)?,
                    k_proj: load_linear_candidates(&k_c)?,
                    v_proj: load_linear_candidates(&v_c)?,
                    r_proj: load_linear_candidates(&r_c)?,
                }
            };
            let mut o_c = p_map("self_attn.o_proj");
            o_c.extend(p_map("attn.wo_ud"));
            let o_proj = load_linear_candidates(&o_c)?;

            let mut ks_c = p_map("self_attn.k_sconv.conv.weight");
            ks_c.extend(p_map("attn.k_sconv.weight"));
            let k_sconv = load_sconv_candidates(&ks_c)?;
            let mut vs_c = p_map("self_attn.v_sconv.conv.weight");
            vs_c.extend(p_map("attn.v_sconv.weight"));
            let v_sconv = load_sconv_candidates(&vs_c)?;

            let mut qn_c = p_map("self_attn.q_norm.weight");
            qn_c.extend(p_map("attn.q_norm.weight"));
            let q_norm = RmsNorm::from_weight(
                loader.load_tensor(&pick(&qn_c)?)?,
                RmsNormConfig::standard(tc.rms_norm_eps),
            )?;
            let mut kn_c = p_map("self_attn.k_norm.weight");
            kn_c.extend(p_map("attn.k_norm.weight"));
            let k_norm = RmsNorm::from_weight(
                loader.load_tensor(&pick(&kn_c)?)?,
                RmsNormConfig::standard(tc.rms_norm_eps),
            )?;

            let mut rp_c = p_map("self_attn.rel_proj");
            rp_c.extend(p_map("attn.rel_logits_proj.proj"));
            rp_c.extend(p_map("attn.rel_logits_proj"));
            let rel_proj = loader.load_tensor(&pick(&rp_c)?)?;

            let self_attn = InklingSmallAttention {
                is_sliding,
                head_dim,
                n_heads,
                n_kv,
                sliding,
                rel_extent,
                d_rel: tc.d_rel,
                scale: 1.0 / (head_dim as f32),
                log_floor: if is_sliding { None } else { tc.log_scaling_n_floor },
                log_alpha: tc.log_scaling_alpha,
                qkvr,
                o_proj,
                k_sconv,
                v_sconv,
                q_norm,
                k_norm,
                rel_proj,
            };

            let mut in_ln_c = p_map("input_layernorm.weight");
            in_ln_c.extend(p_map("attn_norm.weight"));
            let input_layernorm = RmsNorm::from_weight(
                loader.load_tensor(&pick(&in_ln_c)?)?,
                RmsNormConfig::standard(tc.rms_norm_eps),
            )?;

            let mut post_ln_c = p_map("post_attention_layernorm.weight");
            post_ln_c.extend(p_map("mlp_norm.weight"));
            let post_attention_layernorm = RmsNorm::from_weight(
                loader.load_tensor(&pick(&post_ln_c)?)?,
                RmsNormConfig::standard(tc.rms_norm_eps),
            )?;

            let mut as_c = p_map("attn_sconv.conv.weight");
            as_c.extend(p_map("attn_sconv.weight"));
            let attn_sconv = load_sconv_candidates(&as_c)?;

            let mut ms_c = p_map("mlp_sconv.conv.weight");
            ms_c.extend(p_map("mlp_sconv.weight"));
            let mlp_sconv = load_sconv_candidates(&ms_c)?;

            let mlp = if is_dense {
                let mut gs_c = p_map("mlp.global_scale");
                gs_c.extend(p_map("mlp.gate.global_scale"));
                let global_scale = if let Ok(k) = pick(&gs_c) {
                    loader.load_tensor(&k)?
                } else {
                    MlxArray::from_slice_f32(&[1.0], &[1])?
                };
                if let Ok(w13_k) = pick(&p_map("mlp.w13_dn.weight")) {
                    let w13 = loader.load_tensor(&w13_k)?;
                    let (gw, uw) = split_interleaved_gate_up(&w13)?;
                    let dw = loader.load_tensor(&pick(&p_map("mlp.w2_md.weight"))?)?;
                    InklingSmallMlp::Dense(InklingSmallDenseMlp {
                        gate_proj: LinearLike::Dense(Linear::from_weights(gw, None)),
                        up_proj: LinearLike::Dense(Linear::from_weights(uw, None)),
                        down_proj: LinearLike::Dense(Linear::from_weights(dw, None)),
                        global_scale,
                    })
                } else {
                    InklingSmallMlp::Dense(InklingSmallDenseMlp {
                        gate_proj: load_linear_candidates(&p_map("mlp.gate_proj"))?,
                        up_proj: load_linear_candidates(&p_map("mlp.up_proj"))?,
                        down_proj: load_linear_candidates(&p_map("mlp.down_proj"))?,
                        global_scale,
                    })
                }
            } else {
                let mut gw_c = p_map("mlp.gate_weight");
                gw_c.extend(p_map("mlp.gate.weight"));
                let gate_weight = loader.load_tensor(&pick(&gw_c)?)?;
                let mut gb_c = p_map("mlp.e_score_correction_bias");
                gb_c.extend(p_map("mlp.gate.bias"));
                let e_score_correction_bias = loader.load_tensor(&pick(&gb_c)?)?;
                let mut gs_c = p_map("mlp.global_scale");
                gs_c.extend(p_map("mlp.gate.global_scale"));
                let global_scale = if let Ok(k) = pick(&gs_c) {
                    loader.load_tensor(&k)?
                } else {
                    MlxArray::from_slice_f32(&[1.0], &[1])?
                };

                let load_switch = |sub: &str| -> Result<SwitchLinear, MlxError> {
                    for p in prefixes {
                        let full = format!("{p}.{sub}");
                        let wk = format!("{full}.weight");
                        if all_keys.contains(&wk) {
                            let w = loader.load_tensor(&wk)?;
                            let sk = format!("{full}.scales");
                            let bk = format!("{full}.biases");
                            if all_keys.contains(&sk) {
                                let s = loader.load_tensor(&sk)?;
                                let b = if all_keys.contains(&bk) {
                                    Some(loader.load_tensor(&bk)?)
                                } else {
                                    None
                                };
                                let (bits, gs, mode) = quant_spec_for_path(
                                    config.quant_meta.as_ref(),
                                    &full,
                                    b.is_some(),
                                );
                                return Ok(SwitchLinear::from_quantized(
                                    w, s, b, gs, bits, mode,
                                ));
                            }
                            return SwitchLinear::from_dense_weight(w);
                        }
                    }
                    Err(MlxError::InvalidArg(format!(
                        "missing Inkling Small switch expert {sub} at layer {layer_idx}"
                    )))
                };

                let (gate_proj, up_proj, down_proj, gate_scale, out_scale) =
                    if let Ok(w13_k) = pick(&p_map("mlp.experts.w13_weight")) {
                        let w13 = loader.load_tensor(&w13_k)?;
                        let w2 = loader.load_tensor(&pick(&p_map("mlp.experts.w2_weight"))?)?;
                        if w13.dtype() == Dtype::UInt8 {
                            let s13 = loader.load_tensor(&pick(&p_map("mlp.experts.w13_weight.scale"))?)?;
                            let s2 = loader.load_tensor(&pick(&p_map("mlp.experts.w2_weight.scale"))?)?;
                            let sc2_13 = loader
                                .load_tensor(&pick(&p_map("mlp.experts.w13_weight.scale2"))?)?
                                .astype(Dtype::Float32)?;
                            let sc2_2 = loader
                                .load_tensor(&pick(&p_map("mlp.experts.w2_weight.scale2"))?)?
                                .astype(Dtype::Float32)?;
                            let (gw, uw) =
                                split_interleaved_gate_up(&ops::view(&w13, Dtype::UInt32)?)?;
                            let (gs, us) = split_interleaved_gate_up(&s13)?;
                            (
                                SwitchLinear::from_quantized(gw, gs, None, 16, 4, QuantMode::Nvfp4),
                                SwitchLinear::from_quantized(uw, us, None, 16, 4, QuantMode::Nvfp4),
                                SwitchLinear::from_quantized(
                                    ops::view(&w2, Dtype::UInt32)?,
                                    s2,
                                    None,
                                    16,
                                    4,
                                    QuantMode::Nvfp4,
                                ),
                                Some(sc2_13.clone()),
                                Some(ops::multiply(&sc2_13, &sc2_2)?),
                            )
                        } else {
                            let (gw, uw) = split_interleaved_gate_up(&w13)?;
                            (
                                SwitchLinear::from_dense_weight(gw)?,
                                SwitchLinear::from_dense_weight(uw)?,
                                SwitchLinear::from_dense_weight(w2)?,
                                None,
                                None,
                            )
                        }
                    } else {
                        let gp = load_switch("mlp.switch_mlp.gate_proj")
                            .or_else(|_| load_switch("mlp.experts.gate_proj"))?;
                        let up = load_switch("mlp.switch_mlp.up_proj")
                            .or_else(|_| load_switch("mlp.experts.up_proj"))?;
                        let dp = load_switch("mlp.switch_mlp.down_proj")
                            .or_else(|_| load_switch("mlp.experts.down_proj"))?;
                        let gs = pick(&p_map("mlp.switch_mlp.gate_scale"))
                            .ok()
                            .and_then(|k| loader.load_tensor(&k).ok());
                        let os = pick(&p_map("mlp.switch_mlp.out_scale"))
                            .ok()
                            .and_then(|k| loader.load_tensor(&k).ok());
                        (gp, up, dp, gs, os)
                    };

                let shared_experts = if let Ok(sw13_k) =
                    pick(&p_map("mlp.shared_experts.shared_w13_weight"))
                {
                    let sw13 = loader.load_tensor(&sw13_k)?;
                    let (sg, su) = split_interleaved_gate_up(&sw13)?;
                    let sd = loader.load_tensor(&pick(&p_map("mlp.shared_experts.shared_w2_weight"))?)?;
                    InklingSmallSharedExperts {
                        gate_proj: LinearLike::Dense(Linear::from_weights(
                            shared_experts_to_dense_tensor(sg, false)?,
                            None,
                        )),
                        up_proj: LinearLike::Dense(Linear::from_weights(
                            shared_experts_to_dense_tensor(su, false)?,
                            None,
                        )),
                        down_proj: LinearLike::Dense(Linear::from_weights(
                            shared_experts_to_dense_tensor(sd, true)?,
                            None,
                        )),
                    }
                } else {
                    InklingSmallSharedExperts {
                        gate_proj: flatten_shared_expert_linear(
                            load_linear_candidates(&p_map("mlp.shared_experts.gate_proj"))?,
                            false,
                        )?,
                        up_proj: flatten_shared_expert_linear(
                            load_linear_candidates(&p_map("mlp.shared_experts.up_proj"))?,
                            false,
                        )?,
                        down_proj: flatten_shared_expert_linear(
                            load_linear_candidates(&p_map("mlp.shared_experts.down_proj"))?,
                            true,
                        )?,
                    }
                };

                InklingSmallMlp::MoE(InklingSmallSparseMoE {
                    n_routed: tc.n_routed_experts,
                    n_shared: tc.n_shared_experts,
                    top_k: tc.num_experts_per_tok,
                    route_scale: tc.route_scale,
                    intermediate_size: tc.intermediate_size,
                    gate_weight,
                    e_score_correction_bias,
                    global_scale,
                    switch_mlp: InklingSmallSwitchGlu {
                        gate_proj,
                        up_proj,
                        down_proj,
                        gate_scale,
                        out_scale,
                    },
                    shared_experts,
                })
            };

            Ok(InklingSmallLayer {
                self_attn,
                mlp,
                input_layernorm,
                post_attention_layernorm,
                attn_sconv,
                mlp_sconv,
            })
        };

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for i in 0..tc.num_hidden_layers {
            let prefixes = vec![
                format!("language_model.model.layers.{i}"),
                format!("model.layers.{i}"),
                format!("model.llm.layers.{i}"),
            ];
            layers.push(load_layer(
                i,
                tc.layer_is_sliding(i),
                tc.layer_is_dense(i),
                &prefixes,
            )?);
        }

        // Optional Vision Tower
        let vision_tower = if !language_only
            && let Some(ref vc) = config.vision_config
            && all_keys
                .iter()
                .any(|k| k.starts_with("vision_tower.") || k.starts_with("model.visual."))
        {
            let scales = plan_hmlp_out_scales(
                vc.temporal_patch_size,
                vc.patch_size,
                vc.n_layers,
                vc.num_channels,
            );
            let n_last = vc.n_layers.saturating_sub(1);
            let mut enc = Vec::with_capacity(scales.len().saturating_sub(1));
            for i in 0..scales.len().saturating_sub(1) {
                let s = scales[i];
                let e = scales[i + 1];
                let proj = load_linear_candidates(&[
                    format!("vision_tower.encoder_layers.{i}.projection"),
                    format!("model.visual.layers.linear_{i}"),
                ])?;
                let ln = if i != n_last {
                    let k = pick(&[
                        format!("vision_tower.encoder_layers.{i}.layer_norm.weight"),
                        format!("model.visual.layers.norm_{i}.weight"),
                    ])?;
                    Some(RmsNorm::from_weight(
                        loader.load_tensor(&k)?,
                        RmsNormConfig::standard(vc.rms_norm_eps),
                    )?)
                } else {
                    None
                };
                enc.push(InklingSmallVisionEncoderLayer {
                    t_fold: e[0] / s[0],
                    hw_fold: e[1] / s[1],
                    projection: proj,
                    layer_norm: ln,
                });
            }
            let fn_k = pick(&[
                "vision_tower.final_norm.weight".into(),
                "model.visual.final_norm.weight".into(),
            ])?;
            let final_norm = RmsNorm::from_weight(
                loader.load_tensor(&fn_k)?,
                RmsNormConfig::standard(vc.rms_norm_eps),
            )?;
            Some(InklingSmallVisionTower {
                config: vc.clone(),
                encoder_layers: enc,
                final_norm,
            })
        } else {
            None
        };

        // Optional 8-head MTP
        let mtp = if load_mtp && tc.mtp_num_hidden_layers > 0 {
            let local_set: HashSet<usize> = tc
                .mtp_local_layer_ids
                .clone()
                .unwrap_or_default()
                .into_iter()
                .collect();
            let mut blocks = Vec::with_capacity(tc.mtp_num_hidden_layers);
            let mut all_found = true;
            for j in 0..tc.mtp_num_hidden_layers {
                let base_c = [
                    format!("language_model.mtp.blocks.{j}"),
                    format!("model.mtp.layers.{j}"),
                    format!("mtp.layers.{j}"),
                ];
                let en_k = base_c
                    .iter()
                    .map(|b| format!("{b}.embed_norm.weight"))
                    .find(|k| all_keys.contains(k));
                let Some(en_k) = en_k else {
                    all_found = false;
                    break;
                };
                let embed_norm = RmsNorm::from_weight(
                    loader.load_tensor(&en_k)?,
                    RmsNormConfig::standard(tc.rms_norm_eps),
                )?;
                let hn_k = pick(
                    &base_c
                        .iter()
                        .map(|b| format!("{b}.hidden_norm.weight"))
                        .collect::<Vec<_>>(),
                )?;
                let hidden_norm = RmsNorm::from_weight(
                    loader.load_tensor(&hn_k)?,
                    RmsNormConfig::standard(tc.rms_norm_eps),
                )?;
                let input_proj = load_linear_candidates(
                    &base_c
                        .iter()
                        .map(|b| format!("{b}.input_proj"))
                        .collect::<Vec<_>>(),
                )?;
                let tb_prefixes: Vec<String> = base_c
                    .iter()
                    .map(|b| format!("{b}.transformer_block"))
                    .collect();
                let transformer_block =
                    load_layer(j, local_set.contains(&j), true, &tb_prefixes)?;
                blocks.push(InklingSmallMtpBlock {
                    embed_norm,
                    hidden_norm,
                    input_proj,
                    transformer_block,
                });
            }
            if all_found && !blocks.is_empty() {
                Some(InklingSmallMtp {
                    blocks,
                    sconv_k: tc.sconv_kernel_size,
                })
            } else {
                None
            }
        } else {
            None
        };

        let graph = build_inkling_small_graph_spec(model_id, tc);
        let adapter = Arc::new(Inkling2ChatAdapter::for_inkling_small(
            config.eos_token_ids.clone(),
            Some(config.image_token_id),
        ));

        Ok(Self {
            model_id: model_id.to_string(),
            adapter,
            config,
            embed_tokens,
            embed_norm,
            layers,
            norm,
            lm_head,
            vision_tower,
            mtp,
            graph,
        })
    }

    /// Runs one full 8-head chained speculative proposal round using persistent per-block caches.
    fn propose_mtp_round(
        &self,
        anchor_tok: u32,
        draft_k: usize,
        history_gpu: Option<&MlxArray>,
        sampling: &GpuSamplingConfig,
        rng_keys: &[MlxArray],
        st: &mut InklingSmallMtpState,
    ) -> Result<GenericDraftOutput, MlxError> {
        let Some(ref mtp) = self.mtp else {
            return Err(MlxError::InvalidArg("InklingSmallModel has no MTP module".into()));
        };
        let active = draft_k.clamp(1, mtp.blocks.len());
        st.commit_anchor(anchor_tok);

        // Append newly committed pairs into the ring buffer
        let n_new = st.pending_tok_chunks.len();
        if n_new > 0 {
            let new_tok = MlxArray::from_slice_u32(&st.pending_tok_chunks, &[1, n_new as i32])?;
            let h_refs: Vec<&MlxArray> = st.pending_hid_chunks.iter().collect();
            let new_hid = if h_refs.len() == 1 {
                h_refs[0].clone()
            } else {
                ops::concatenate(&h_refs, 1)?
            };
            st.pending_tok_chunks.clear();
            st.pending_hid_chunks.clear();

            let (ring_tok, ring_hid) = match (st.ring_tok.take(), st.ring_hid.take()) {
                (Some(rt), Some(rh)) => (
                    ops::concatenate(&[&rt, &new_tok], 1)?,
                    ops::concatenate(&[&rh, &new_hid], 1)?,
                ),
                _ => (new_tok, new_hid),
            };
            let rlen = ring_tok.dim(1) as usize;
            if rlen > MTP_RING_CAP {
                let start = (rlen - MTP_RING_CAP) as i32;
                st.ring_tok = Some(ring_tok.slice_axis(1, start, rlen as i32)?);
                st.ring_hid = Some(ring_hid.slice_axis(1, start, rlen as i32)?);
            } else {
                st.ring_tok = Some(ring_tok);
                st.ring_hid = Some(ring_hid);
            }
            st.frontier += n_new;
        }

        let Some(ref ring_tok) = st.ring_tok else {
            return Err(MlxError::InvalidArg("InklingSmallMtpState has empty ring".into()));
        };
        let Some(ref ring_hid) = st.ring_hid else {
            return Err(MlxError::InvalidArg("InklingSmallMtpState has empty ring_hid".into()));
        };
        let ring_len = ring_tok.dim(1) as usize;
        let f_new = st.frontier;

        // Compute uniform refold window start `w0` across active blocks
        let mut w0 = f_new.saturating_sub(1);
        let mut floor = f_new.saturating_sub(ring_len);
        for j in 0..active {
            w0 = w0.min(st.valid_rows[j]);
            if st.caches[j].offset > 0 {
                let cap = st.caches[j].conv.rewind_capacity();
                floor = floor.max((st.base[j] + st.caches[j].offset).saturating_sub(cap));
            }
        }
        if floor > w0 {
            w0 = floor;
        }

        // Anchor empty head caches to `w0`, reset heads with a cache gap (`end_j < w0`) or
        // backward underflow (`w0 < base[j]`), and trim provisional rows back to `w0`.
        for j in 0..active {
            if st.caches[j].offset == 0 {
                st.base[j] = w0;
                continue;
            }
            let end_j = st.base[j] + st.caches[j].offset;
            if end_j < w0 || w0 < st.base[j] {
                st.caches[j].reset();
                st.base[j] = w0;
            } else if end_j > w0 {
                let r = end_j - w0;
                if st.caches[j].conv.trim_rolling(r as i32)? {
                    st.caches[j].trim_kv(r)?;
                } else {
                    st.caches[j].reset();
                    st.base[j] = w0;
                }
            }
        }

        let win_len = f_new.saturating_sub(w0).max(1) as i32;
        let r_i32 = ring_len as i32;
        let mut win_tok = ring_tok.slice_axis(1, r_i32 - win_len, r_i32)?;
        let mut win_hid = ring_hid.slice_axis(1, r_i32 - win_len, r_i32)?;

        let mut tokens = Vec::with_capacity(active);
        let mut densities = Vec::with_capacity(active);
        let vocab = self.config.text_config.vocab_size as i32;

        for j in 0..active {
            let emb = self.embed(&win_tok)?;
            let out_h = mtp.blocks[j].forward(&win_hid, &emb, Some(&mut st.caches[j]))?;
            let last_h = out_h.slice_axis(1, win_len - 1, win_len)?;
            // Raw LM head readout — explicitly skips trunk final norm!
            let logits = self.logits_from_hidden_raw(&last_h)?.reshape(&[1, vocab])?;
            let step_hist =
                crate::speculative::build_draft_step_history(history_gpu, &tokens, sampling)?;
            let (tok, density) = crate::speculative::sample_generic_draft_step(
                &logits,
                step_hist.as_ref(),
                sampling,
                rng_keys.get(j),
            )?;
            tokens.push(tok.clone());
            densities.push(density);

            // Shift token stream left by 1 and append newest draft for block `j + 1`
            if j + 1 < active {
                let next_col = tok.reshape(&[1, 1])?.astype(Dtype::UInt32)?;
                win_tok = if win_len > 1 {
                    ops::concatenate(&[&win_tok.slice_axis(1, 1, win_len)?, &next_col], 1)?
                } else {
                    next_col
                };
                win_hid = out_h;
            }
            st.valid_rows[j] = st.valid_rows[j].max(f_new.saturating_sub(1 + j));
        }

        Ok(GenericDraftOutput { tokens, densities })
    }

    // ========================================================================
    // Synthetic Builder & Independent FP32 Reference (for TDD Unit Tests)
    // ========================================================================

    /// Builds a small deterministic synthetic `InklingSmallModel` with 1 dense + 1 MoE layer
    /// (both sliding and global, log-tau scaling enabled, padded vocab tail) and an 8-head
    /// chained MTP module (`blocks[0..8]`) for numerical parity testing.
    pub fn new_synthetic_with_8head_mtp() -> Result<Self, MlxError> {
        ops::random_seed(420_010)?;
        let h = 32usize;
        let v_unpadded = 60usize;
        let v_total = 64usize;
        let head_dim = 8usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let d_rel = 4usize;
        let rel_extent = 16usize;
        let sliding = 8usize;
        let k_conv = 4usize;
        let inter_dense = 48usize;
        let inter_moe = 16usize;
        let n_routed = 8usize;
        let top_k = 2usize;
        let n_shared = 2usize;
        let n_mtp = 8usize;

        let tc = InklingSmallTextConfig {
            model_type: "inkling".into(),
            hidden_size: h,
            num_hidden_layers: 2,
            vocab_size: v_total,
            unpadded_vocab_size: Some(v_unpadded),
            rms_norm_eps: 1e-6,
            tie_word_embeddings: false,
            use_embed_norm: true,
            logits_mup_width_multiplier: 1.5,
            max_position_embeddings: 1024,
            num_attention_heads: n_heads,
            num_key_value_heads: n_kv,
            head_dim,
            swa_num_attention_heads: n_heads,
            swa_num_key_value_heads: n_kv,
            swa_head_dim: head_dim,
            sliding_window_size: sliding,
            local_layer_ids: Some(vec![0]),
            layer_types: Some(vec!["hybrid_sliding".into(), "hybrid".into()]),
            d_rel,
            rel_extent,
            log_scaling_n_floor: Some(3),
            log_scaling_alpha: 0.1,
            sconv_kernel_size: k_conv,
            dense_mlp_idx: 1,
            mlp_layer_types: Some(vec!["dense".into(), "moe".into()]),
            intermediate_size: inter_moe,
            dense_intermediate_size: Some(inter_dense),
            n_routed_experts: n_routed,
            num_experts_per_tok: top_k,
            n_shared_experts: n_shared,
            route_scale: 8.0,
            mtp_num_hidden_layers: n_mtp,
            mtp_local_layer_ids: Some(vec![0, 1, 2, 4, 5, 6]),
        };

        let r_norm = |shape: &[i32], std: f32| -> Result<MlxArray, MlxError> {
            ops::random_normal(shape, Dtype::Float32, 0.0, std, None)
        };
        let ones = |n: usize| -> Result<MlxArray, MlxError> {
            MlxArray::from_slice_f32(&vec![1.0f32; n], &[n as i32])
        };

        let make_layer = |is_sliding: bool, is_dense: bool| -> Result<InklingSmallLayer, MlxError> {
            let dq = n_heads * head_dim;
            let dk = n_kv * head_dim;
            let dr = n_heads * d_rel;
            let re = if is_sliding { sliding } else { rel_extent };
            let qkvr = QkvrProj::Fused(LinearLike::Dense(Linear::from_weights(
                r_norm(&[(dq + 2 * dk + dr) as i32, h as i32], 0.15)?,
                None,
            )));
            let o_proj =
                LinearLike::Dense(Linear::from_weights(r_norm(&[h as i32, dq as i32], 0.15)?, None));
            let k_sconv = InklingSmallShortConv::new(r_norm(&[dk as i32, k_conv as i32], 0.15)?)?;
            let v_sconv = InklingSmallShortConv::new(r_norm(&[dk as i32, k_conv as i32], 0.15)?)?;
            let q_norm = RmsNorm::from_weight(
                ones(head_dim)?,
                RmsNormConfig::standard(tc.rms_norm_eps),
            )?;
            let k_norm = RmsNorm::from_weight(
                ones(head_dim)?,
                RmsNormConfig::standard(tc.rms_norm_eps),
            )?;
            let rel_proj = r_norm(&[d_rel as i32, re as i32], 0.15)?;

            let self_attn = InklingSmallAttention {
                is_sliding,
                head_dim,
                n_heads,
                n_kv,
                sliding: if is_sliding { sliding } else { 0 },
                rel_extent: re,
                d_rel,
                scale: 1.0 / (head_dim as f32),
                log_floor: if is_sliding { None } else { tc.log_scaling_n_floor },
                log_alpha: tc.log_scaling_alpha,
                qkvr,
                o_proj,
                k_sconv,
                v_sconv,
                q_norm,
                k_norm,
                rel_proj,
            };

            let mlp = if is_dense {
                InklingSmallMlp::Dense(InklingSmallDenseMlp {
                    gate_proj: LinearLike::Dense(Linear::from_weights(
                        r_norm(&[inter_dense as i32, h as i32], 0.15)?,
                        None,
                    )),
                    up_proj: LinearLike::Dense(Linear::from_weights(
                        r_norm(&[inter_dense as i32, h as i32], 0.15)?,
                        None,
                    )),
                    down_proj: LinearLike::Dense(Linear::from_weights(
                        r_norm(&[h as i32, inter_dense as i32], 0.15)?,
                        None,
                    )),
                    global_scale: MlxArray::from_slice_f32(&[0.85], &[1])?,
                })
            } else {
                InklingSmallMlp::MoE(InklingSmallSparseMoE {
                    n_routed,
                    n_shared,
                    top_k,
                    route_scale: tc.route_scale,
                    intermediate_size: inter_moe,
                    gate_weight: r_norm(&[(n_routed + n_shared) as i32, h as i32], 0.2)?,
                    e_score_correction_bias: r_norm(&[n_routed as i32], 0.3)?,
                    global_scale: MlxArray::from_slice_f32(&[0.9], &[1])?,
                    switch_mlp: InklingSmallSwitchGlu {
                        gate_proj: SwitchLinear::from_dense_weight(r_norm(
                            &[n_routed as i32, inter_moe as i32, h as i32],
                            0.12,
                        )?)?,
                        up_proj: SwitchLinear::from_dense_weight(r_norm(
                            &[n_routed as i32, inter_moe as i32, h as i32],
                            0.12,
                        )?)?,
                        down_proj: SwitchLinear::from_dense_weight(r_norm(
                            &[n_routed as i32, h as i32, inter_moe as i32],
                            0.12,
                        )?)?,
                        gate_scale: Some(MlxArray::from_slice_f32(&vec![1.1; n_routed], &[n_routed as i32])?),
                        out_scale: Some(MlxArray::from_slice_f32(&vec![0.95; n_routed], &[n_routed as i32])?),
                    },
                    shared_experts: InklingSmallSharedExperts {
                        gate_proj: LinearLike::Dense(Linear::from_weights(
                            r_norm(&[(n_shared * inter_moe) as i32, h as i32], 0.12)?,
                            None,
                        )),
                        up_proj: LinearLike::Dense(Linear::from_weights(
                            r_norm(&[(n_shared * inter_moe) as i32, h as i32], 0.12)?,
                            None,
                        )),
                        down_proj: LinearLike::Dense(Linear::from_weights(
                            r_norm(&[h as i32, (n_shared * inter_moe) as i32], 0.12)?,
                            None,
                        )),
                    },
                })
            };

            Ok(InklingSmallLayer {
                self_attn,
                mlp,
                input_layernorm: RmsNorm::from_weight(
                    ones(h)?,
                    RmsNormConfig::standard(tc.rms_norm_eps),
                )?,
                post_attention_layernorm: RmsNorm::from_weight(
                    ones(h)?,
                    RmsNormConfig::standard(tc.rms_norm_eps),
                )?,
                attn_sconv: InklingSmallShortConv::new(r_norm(&[h as i32, k_conv as i32], 0.12)?)?,
                mlp_sconv: InklingSmallShortConv::new(r_norm(&[h as i32, k_conv as i32], 0.12)?)?,
            })
        };

        let embed_tokens =
            MaybeQuantizedEmbedding::Dense(Embedding::from_weight(r_norm(&[v_total as i32, h as i32], 0.25)?));
        let embed_norm = Some(RmsNorm::from_weight(
            ones(h)?,
            RmsNormConfig::standard(tc.rms_norm_eps),
        )?);
        let layers = vec![make_layer(true, true)?, make_layer(false, false)?];
        let norm = RmsNorm::from_weight(ones(h)?, RmsNormConfig::standard(tc.rms_norm_eps))?;
        let lm_head = Some(LinearLike::Dense(Linear::from_weights(
            r_norm(&[v_total as i32, h as i32], 0.2)?,
            None,
        )));

        let mtp_locals: HashSet<usize> = tc
            .mtp_local_layer_ids
            .clone()
            .unwrap_or_default()
            .into_iter()
            .collect();
        let mut blocks = Vec::with_capacity(n_mtp);
        for j in 0..n_mtp {
            blocks.push(InklingSmallMtpBlock {
                embed_norm: RmsNorm::from_weight(
                    ones(h)?,
                    RmsNormConfig::standard(tc.rms_norm_eps),
                )?,
                hidden_norm: RmsNorm::from_weight(
                    ones(h)?,
                    RmsNormConfig::standard(tc.rms_norm_eps),
                )?,
                input_proj: LinearLike::Dense(Linear::from_weights(
                    r_norm(&[h as i32, (2 * h) as i32], 0.12)?,
                    None,
                )),
                transformer_block: make_layer(mtp_locals.contains(&j), true)?,
            });
        }

        let config = InklingSmallConfig {
            model_type: "inkling".into(),
            text_config: tc.clone(),
            vision_config: None,
            mtp_config: InklingSmallMtpConfig {
                num_nextn_predict_layers: n_mtp,
                local_layer_ids: tc.mtp_local_layer_ids.clone(),
            },
            image_token_id: 200_054,
            eos_token_ids: vec![200_006],
            quant_meta: None,
        };
        let graph = build_inkling_small_graph_spec("synthetic-inkling-small", &config.text_config);

        Ok(Self {
            model_id: "synthetic-inkling-small".into(),
            config,
            embed_tokens,
            embed_norm,
            layers,
            norm,
            lm_head,
            vision_tower: None,
            mtp: Some(InklingSmallMtp {
                blocks,
                sconv_k: k_conv,
            }),
            adapter: Arc::new(Inkling2ChatAdapter::for_inkling_small(
                vec![200_006],
                Some(200_054),
            )),
            graph,
        })
    }

    /// Independent pure-FP32 reference forward for backbone verification (returns `(logits, pre_norm)`).
    pub fn reference_forward_f32(&self, tokens: &[u32]) -> Result<(MlxArray, MlxArray), MlxError> {
        let l = tokens.len();
        let ids = MlxArray::from_slice_u32(tokens, &[1, l as i32])?;
        let mut h = self.embed(&ids)?.astype(Dtype::Float32)?;
        for layer in &self.layers {
            h = ref_layer_f32(layer, &h)?;
        }
        let pre_norm = h;
        let post = self.norm.forward(&pre_norm)?.astype(Dtype::Float32)?;
        let logits = self.logits_from_hidden_raw(&post)?.astype(Dtype::Float32)?;
        Ok((logits, pre_norm))
    }

    /// Runs the 8-head MTP chain via the live module blocks on `(pre_norm, prompt, anchor)` and
    /// returns `(draft_tokens, stacked_logits [depth, vocab])`.
    pub fn mtp_chain_greedy_for_test(
        &self,
        pre_norm: &MlxArray,
        prompt: &[u32],
        anchor: u32,
        depth: usize,
    ) -> Result<(Vec<u32>, MlxArray), MlxError> {
        let Some(ref mtp) = self.mtp else {
            return Err(MlxError::InvalidArg("no MTP module".into()));
        };
        let active = depth.min(mtp.blocks.len());
        let mut win_toks: Vec<u32> = prompt[1..].to_vec();
        win_toks.push(anchor);
        let mut win_tok = MlxArray::from_slice_u32(&win_toks, &[1, win_toks.len() as i32])?;
        let mut win_hid = pre_norm.clone();
        let win_len = win_tok.dim(1);

        let mut draft_toks = Vec::with_capacity(active);
        let mut step_logits = Vec::with_capacity(active);
        for (j, blk) in mtp.blocks.iter().enumerate().take(active) {
            let emb = self.embed(&win_tok)?;
            let out_h = blk.forward(&win_hid, &emb, None)?;
            let last_h = out_h.slice_axis(1, win_len - 1, win_len)?;
            let logits = self
                .logits_from_hidden_raw(&last_h)?
                .reshape(&[self.config.text_config.vocab_size as i32])?;
            let tok = ops::argmax_axis(&logits, -1, false)?;
            eval(&[&logits, &tok])?;
            let tid = tok.item_u32()?;
            draft_toks.push(tid);
            step_logits.push(logits.reshape(&[1, self.config.text_config.vocab_size as i32])?);
            if j + 1 < active {
                let next_col = MlxArray::from_slice_u32(&[tid], &[1, 1])?;
                win_tok = if win_len > 1 {
                    ops::concatenate(&[&win_tok.slice_axis(1, 1, win_len)?, &next_col], 1)?
                } else {
                    next_col
                };
                win_hid = out_h;
            }
        }
        let refs: Vec<&MlxArray> = step_logits.iter().collect();
        let stacked = ops::concatenate(&refs, 0)?;
        Ok((draft_toks, stacked))
    }

    /// Independent pure-FP32 reference for the 8-head chained MTP (explicitly checking
    /// double-normed embedding, PRE-norm hidden, shifted token stream, and raw LM head readout).
    pub fn reference_mtp_8head_f32(
        &self,
        pre_norm: &MlxArray,
        prompt: &[u32],
        anchor: u32,
        depth: usize,
    ) -> Result<(Vec<u32>, MlxArray), MlxError> {
        let Some(ref mtp) = self.mtp else {
            return Err(MlxError::InvalidArg("no MTP module".into()));
        };
        let active = depth.min(mtp.blocks.len());
        let mut win_toks: Vec<u32> = prompt[1..].to_vec();
        win_toks.push(anchor);
        let mut win_hid = pre_norm.astype(Dtype::Float32)?;
        let win_len = win_toks.len() as i32;

        let mut draft_toks = Vec::with_capacity(active);
        let mut step_logits = Vec::with_capacity(active);
        for (j, blk) in mtp.blocks.iter().enumerate().take(active) {
            let ids = MlxArray::from_slice_u32(&win_toks, &[1, win_len])?;
            // Double-normed embedding: block.embed_norm(backbone.embed_norm(embed_tokens(ids)))
            let emb1 = self.embed(&ids)?.astype(Dtype::Float32)?;
            let emb2 = blk.embed_norm.forward(&emb1)?.astype(Dtype::Float32)?;
            let h_n = blk.hidden_norm.forward(&win_hid)?.astype(Dtype::Float32)?;
            let cat = ops::concatenate(&[&h_n, &emb2], -1)?;
            let proj = blk.input_proj.forward(&cat)?.astype(Dtype::Float32)?;
            let out_h = ref_layer_f32(&blk.transformer_block, &proj)?;
            let last_h = out_h.slice_axis(1, win_len - 1, win_len)?;
            // Raw LM head readout (NO trunk self.norm!)
            let logits = self
                .logits_from_hidden_raw(&last_h)?
                .astype(Dtype::Float32)?
                .reshape(&[self.config.text_config.vocab_size as i32])?;
            let tok = ops::argmax_axis(&logits, -1, false)?;
            eval(&[&logits, &tok])?;
            let tid = tok.item_u32()?;
            draft_toks.push(tid);
            step_logits.push(logits.reshape(&[1, self.config.text_config.vocab_size as i32])?);
            if j + 1 < active {
                win_toks.remove(0);
                win_toks.push(tid);
                win_hid = out_h;
            }
        }
        let refs: Vec<&MlxArray> = step_logits.iter().collect();
        let stacked = ops::concatenate(&refs, 0)?;
        Ok((draft_toks, stacked))
    }
}

fn split_interleaved_gate_up(v: &MlxArray) -> Result<(MlxArray, MlxArray), MlxError> {
    let sh = v.shape();
    let nd = sh.len();
    let two_i = sh[nd - 2];
    let hidden = sh[nd - 1];
    let mut reshaped: Vec<i32> = sh[..nd - 2].to_vec();
    reshaped.push(two_i / 2);
    reshaped.push(2);
    reshaped.push(hidden);
    let w = v.reshape(&reshaped)?;
    let g_idx = MlxArray::from_slice_i32(&[0], &[1])?;
    let u_idx = MlxArray::from_slice_i32(&[1], &[1])?;
    let mut out_sh: Vec<i32> = sh[..nd - 2].to_vec();
    out_sh.push(two_i / 2);
    out_sh.push(hidden);
    let g = ops::take_axis(&w, &g_idx, (nd - 1) as i32)?.reshape(&out_sh)?;
    let u = ops::take_axis(&w, &u_idx, (nd - 1) as i32)?.reshape(&out_sh)?;
    Ok((g, u))
}

fn ref_sconv_f32(
    sconv: &InklingSmallShortConv,
    x: &MlxArray,
    residual: Option<&MlxArray>,
) -> Result<MlxArray, MlxError> {
    let b = x.dim(0);
    let l = x.dim(1);
    let c = x.dim(2);
    let k = sconv.kernel_size as i32;
    let xf = x.astype(Dtype::Float32)?;
    let wf = sconv.weight.astype(Dtype::Float32)?; // [C, K]
    let pad = MlxArray::zeros(&[b, k - 1, c], Dtype::Float32)?;
    let xp = ops::concatenate(&[&pad, &xf], 1)?;
    let mut acc = MlxArray::zeros(&[b, l, c], Dtype::Float32)?;
    for tap in 0..k {
        let slice = xp.slice_axis(1, tap, tap + l)?;
        let wt = wf.slice_axis(1, tap, tap + 1)?.reshape(&[1, 1, c])?;
        acc = ops::add(&acc, &ops::multiply(&slice, &wt)?)?;
    }
    let inner = ops::add(&acc, &xf)?;
    match residual {
        Some(res) => ops::add(&inner, &res.astype(Dtype::Float32)?),
        None => Ok(inner),
    }
}

fn ref_layer_f32(layer: &InklingSmallLayer, x: &MlxArray) -> Result<MlxArray, MlxError> {
    let b = x.dim(0);
    let l = x.dim(1);
    let a_in = layer.input_layernorm.forward(x)?.astype(Dtype::Float32)?;
    let attn = &layer.self_attn;
    let dq = (attn.n_heads * attn.head_dim) as i32;
    let dk = (attn.n_kv * attn.head_dim) as i32;
    let dr = (attn.n_heads * attn.d_rel) as i32;
    let (ql, kl, vl, rl) = match &attn.qkvr {
        QkvrProj::Fused(p) => {
            let all = p.forward(&a_in)?.astype(Dtype::Float32)?;
            (
                all.slice_axis(2, 0, dq)?,
                all.slice_axis(2, dq, dq + dk)?,
                all.slice_axis(2, dq + dk, dq + 2 * dk)?,
                all.slice_axis(2, dq + 2 * dk, dq + 2 * dk + dr)?,
            )
        }
        QkvrProj::Split {
            q_proj,
            k_proj,
            v_proj,
            r_proj,
        } => (
            q_proj.forward(&a_in)?.astype(Dtype::Float32)?,
            k_proj.forward(&a_in)?.astype(Dtype::Float32)?,
            v_proj.forward(&a_in)?.astype(Dtype::Float32)?,
            r_proj.forward(&a_in)?.astype(Dtype::Float32)?,
        ),
    };
    let kc = ref_sconv_f32(&attn.k_sconv, &kl, None)?;
    let vc = ref_sconv_f32(&attn.v_sconv, &vl, None)?;
    let r = rl.reshape(&[b, l, attn.n_heads as i32, attn.d_rel as i32])?;
    let mut q = attn
        .q_norm
        .forward(&ql.reshape(&[b, l, attn.n_heads as i32, attn.head_dim as i32])?)?
        .astype(Dtype::Float32)?
        .transpose_axes(&[0, 2, 1, 3])?;
    let k = attn
        .k_norm
        .forward(&kc.reshape(&[b, l, attn.n_kv as i32, attn.head_dim as i32])?)?
        .astype(Dtype::Float32)?
        .transpose_axes(&[0, 2, 1, 3])?;
    let v = vc
        .reshape(&[b, l, attn.n_kv as i32, attn.head_dim as i32])?
        .transpose_axes(&[0, 2, 1, 3])?;
    let mut mask = build_banded_additive_mask(
        &r,
        &attn.rel_proj.astype(Dtype::Float32)?,
        0,
        l as usize,
        attn.sliding,
        attn.rel_extent,
    )?;
    if let Some(floor) = attn.log_floor {
        let qpos = ops::arange(1.0, (l + 1) as f64, 1.0, Dtype::Float32)?;
        let ratio = ops::maximum(
            &ops::divide(&qpos, &MlxArray::from_f32(floor as f32))?,
            &MlxArray::from_f32(1.0),
        )?;
        let tau = ops::add(
            &MlxArray::from_f32(1.0),
            &ops::multiply(&MlxArray::from_f32(attn.log_alpha), &ops::log(&ratio)?)?,
        )?
        .reshape(&[1, 1, l, 1])?;
        q = ops::multiply(&q, &tau)?;
        let valid = ops::greater(&mask, &MlxArray::from_f32(-1e29))?;
        mask = ops::where_cond(&valid, &ops::multiply(&mask, &tau)?, &mask)?;
    }
    // Reference GQA expansion + manual softmax SDPA with muP scale = 1 / head_dim
    let repeat = attn.n_heads / attn.n_kv;
    let k_exp = if repeat > 1 {
        ops::broadcast_to(
            &k.reshape(&[b, attn.n_kv as i32, 1, l, attn.head_dim as i32])?,
            &[b, attn.n_kv as i32, repeat as i32, l, attn.head_dim as i32],
        )?
        .reshape(&[b, attn.n_heads as i32, l, attn.head_dim as i32])?
    } else {
        k
    };
    let v_exp = if repeat > 1 {
        ops::broadcast_to(
            &v.reshape(&[b, attn.n_kv as i32, 1, l, attn.head_dim as i32])?,
            &[b, attn.n_kv as i32, repeat as i32, l, attn.head_dim as i32],
        )?
        .reshape(&[b, attn.n_heads as i32, l, attn.head_dim as i32])?
    } else {
        v
    };
    let scores = ops::add(
        &ops::multiply(
            &ops::matmul(&q, &k_exp.transpose_axes(&[0, 1, 3, 2])?)?,
            &MlxArray::from_f32(attn.scale),
        )?,
        &mask,
    )?;
    let probs = ops::softmax_axis(&scores, -1, true)?;
    let ctx = ops::matmul(&probs, &v_exp)?
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[b, l, dq])?;
    let r_attn = attn.o_proj.forward(&ctx)?.astype(Dtype::Float32)?;
    let h = ref_sconv_f32(&layer.attn_sconv, &r_attn, Some(x))?;

    let m_in = layer
        .post_attention_layernorm
        .forward(&h)?
        .astype(Dtype::Float32)?;
    let r_mlp = match &layer.mlp {
        InklingSmallMlp::Dense(d) => d.forward(&m_in)?.astype(Dtype::Float32)?,
        InklingSmallMlp::MoE(m) => m.forward(&m_in, false)?.0.astype(Dtype::Float32)?,
    };
    ref_sconv_f32(&layer.mlp_sconv, &r_mlp, Some(&h))
}

impl LlmModel for InklingSmallModel {
    fn info(&self) -> LlmModelInfo {
        let tc = &self.config.text_config;
        LlmModelInfo {
            model_id: self.model_id.clone(),
            arch: ArchitectureId::InklingSmall,
            vocab_size: tc.vocab_size,
            hidden_size: tc.hidden_size,
            num_hidden_layers: tc.num_hidden_layers,
            max_position_embeddings: tc.max_position_embeddings,
            // Raw-image byte preprocessing + multimodal prefill are not yet wired on Inkling Small;
            // report `false` honestly so HTTP rejects vision requests with 400 rather than 500.
            has_vision: false,
            has_speculative_drafter: self.mtp.is_some(),
            has_rotating_window_cache: true,
            has_independent_ring_pointers: false,
        }
    }

    fn graph_spec(&self) -> &ModelGraphSpec {
        &self.graph
    }

    fn chat_adapter(&self) -> Arc<dyn ModelChatAdapter> {
        Arc::clone(&self.adapter) as Arc<dyn ModelChatAdapter>
    }

    fn make_llm_cache(&self, params: &LlmEffectiveParams) -> Box<dyn LlmCache> {
        let mut c = InklingSmallCache::new(
            self.config.text_config.num_hidden_layers,
            self.config.text_config.sconv_kernel_size,
        );
        c.set_max_context(params.max_context);
        Box::new(c)
    }

    fn forward_tokens_mode(
        &self,
        tokens: &[u32],
        cache: &mut dyn LlmCache,
        _is_verify: bool,
        logits_mode: LogitsMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError> {
        let c = cache
            .as_any_mut()
            .downcast_mut::<InklingSmallCache>()
            .ok_or_else(|| MlxError::InvalidArg("expected InklingSmallCache".into()))?;
        let (logits, pre_norm, expert_indices) =
            self.forward_backbone(tokens, Some(c), logits_mode, trace)?;
        let hidden_taps = if self.mtp.is_some() {
            vec![HiddenTap {
                kind: HiddenTapKind::PreFinalNorm,
                source_index: Some(self.config.text_config.num_hidden_layers),
                tensor: pre_norm,
            }]
        } else {
            Vec::new()
        };
        Ok(LlmForwardOutput {
            logits,
            expert_indices,
            hidden_taps,
        })
    }

    fn rollback_cache(
        &self,
        cache: &mut dyn LlmCache,
        n_accepted: usize,
        n_drafted: usize,
    ) -> Result<(), MlxError> {
        let c = cache
            .as_any_mut()
            .downcast_mut::<InklingSmallCache>()
            .ok_or_else(|| MlxError::InvalidArg("expected InklingSmallCache".into()))?;
        c.rollback_speculative(n_accepted, n_drafted)
    }

    fn speculative_capability(&self) -> SpeculativeCapability {
        if self.mtp.is_some() {
            SpeculativeCapability::Mtp
        } else {
            SpeculativeCapability::None
        }
    }

    fn supported_hidden_taps(&self) -> &'static [HiddenTapKind] {
        &[HiddenTapKind::PreFinalNorm]
    }

    fn speculative_max_draft_tokens(&self) -> usize {
        self.mtp.as_ref().map(|m| m.num_heads()).unwrap_or(0)
    }

    fn make_speculative_state(
        &self,
        params: &LlmEffectiveParams,
    ) -> Option<Box<dyn SpeculativeDraftState>> {
        if !params.mtp_enabled {
            return None;
        }
        self.mtp.as_ref().map(|m| {
            Box::new(InklingSmallMtpState::new(m.num_heads(), m.sconv_k))
                as Box<dyn SpeculativeDraftState>
        })
    }

    fn observe_speculative_taps(
        &self,
        taps: &[HiddenTap],
        tokens: &[u32],
        accepted_plus_one: usize,
        state: &mut dyn SpeculativeDraftState,
    ) -> Result<(), MlxError> {
        let Some(st) = state.as_any_mut().downcast_mut::<InklingSmallMtpState>() else {
            return Ok(());
        };
        if let Some(tap) = taps.iter().find(|t| t.kind == HiddenTapKind::PreFinalNorm) {
            st.push_observed_step(&tap.tensor, tokens, accepted_plus_one)?;
        }
        Ok(())
    }

    fn propose_speculative_drafts(
        &self,
        anchor_tok: u32,
        draft_k: usize,
        history_gpu: Option<&MlxArray>,
        sampling: &GpuSamplingConfig,
        rng_keys: &[MlxArray],
        state: &mut dyn SpeculativeDraftState,
    ) -> Result<GenericDraftOutput, MlxError> {
        let st = state
            .as_any_mut()
            .downcast_mut::<InklingSmallMtpState>()
            .ok_or_else(|| MlxError::InvalidArg("expected InklingSmallMtpState".into()))?;
        self.propose_mtp_round(anchor_tok, draft_k, history_gpu, sampling, rng_keys, st)
    }
}

/// Ensures `InklingSmallModel` is `Send` (required by `LlmModel: Send`).
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<InklingSmallModel>();
};
