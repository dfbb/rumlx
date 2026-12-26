//! `Inkling-2-Mini` (`inkling2_loop` Safetensors + GGUF `inkling2`/`inkling2_loop` +
//! `TrellisExperts` carrier + tri-format `nvfp4`/`mxfp8`/`affine-8` + 48-visit looped
//! Attention Residuals + No-RoPE `sconv(k=4)` & `rel_extent=1024` sink attention +
//! `Inkling2VisionTower` + bidirectional `Inkling2DSparkDrafter`).

use std::any::Any;
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use rumlx_core::{
    ArchitectureId, CoreError, GgmlType, GgufValue, GraphEdge, GraphNode, ModelGraphSpec,
    TraceRegistry,
};
use rumlx_mlx::kernels::{
    GpuSamplingConfig, TrellisActivation, inkling2 as model_kernels, make_one_expert_view,
};
use rumlx_mlx::telemetry::{QmmDispatchMode, with_qmm_dispatch_mode};
use rumlx_mlx::{
    Dtype, GgufArchive, GgufEmbedding, LayerNorm, Linear, MaybeQuantizedEmbedding,
    MaybeQuantizedLinear, MlxArray, MlxError, QuantMode, QuantizedLinear, RmsNorm, RmsNormConfig,
    SafetensorsLoader, SwitchLinear, TrellisExperts, async_eval, eval, fast, ops,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::{EosTokenId, LlmEffectiveParams};
use crate::qwen4::model::LogitsMode;
use crate::speculative::{
    DSPARK_WEIGHTS_FILENAME, DSparkSession, Inkling2DSparkConfig, Inkling2DSparkDrafter,
};
use crate::tokenizer::{
    INKLING2_EOS_ID, INKLING2_IMAGE_PAD_ID, INKLING2_PAD_ID, Inkling2ChatAdapter,
};
use crate::traits::{
    GenericDraftOutput, HiddenTap, HiddenTapKind, LlmCache, LlmForwardOutput, LlmModel,
    LlmModelInfo, ModelChatAdapter, SpeculativeCapability, SpeculativeDraftState,
};

const UNIT_RMS_EPS: f32 = 1e-6;
const NVFP4_DENOMINATOR: f32 = 448.0 * 6.0; // 2688.0

// ============================================================================
// 1. Configuration Structs & Schedule
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Inkling2LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    #[serde(default = "default_gate_rank")]
    pub gate_rank: usize,
    #[serde(default)]
    pub is_varloop: bool,
}

fn default_gate_rank() -> usize {
    64
}

fn default_hidden_size() -> usize {
    2304
}
fn default_num_layers() -> usize {
    24
}
fn default_vocab_size() -> usize {
    201_024
}
fn default_unpadded_vocab() -> usize {
    200_058
}
fn default_num_heads() -> usize {
    24
}
fn default_num_kv_heads() -> usize {
    8
}
fn default_head_dim() -> usize {
    128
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
fn default_rms_eps() -> f32 {
    1e-6
}
fn default_qk_clip() -> f32 {
    22.627_417
}
fn default_r_clip() -> f32 {
    8.0
}
fn default_sconv_k() -> usize {
    4
}
fn default_final_softcap() -> f32 {
    30.0
}
fn default_window() -> usize {
    1024
}
fn default_attn_res_block() -> usize {
    6
}
fn default_routed_experts() -> usize {
    128
}
fn default_experts_per_tok() -> usize {
    8
}
fn default_inter_size() -> usize {
    1152
}
fn default_gate_softcap() -> f32 {
    4.0
}
fn default_up_softcap() -> f32 {
    25.0
}
fn default_route_scale() -> f32 {
    8.0
}
fn default_max_len() -> usize {
    1_048_576
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Inkling2TextConfig {
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_num_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_unpadded_vocab")]
    pub unpadded_vocab_size: usize,
    #[serde(default = "default_max_len", alias = "max_position_embeddings")]
    pub model_max_length: usize,
    #[serde(default = "default_num_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_num_kv_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default)]
    pub swa_num_attention_heads: Option<usize>,
    #[serde(default)]
    pub swa_num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub swa_head_dim: Option<usize>,
    #[serde(default = "default_window")]
    pub sliding_window_size: usize,
    #[serde(default = "default_d_rel")]
    pub d_rel: usize,
    #[serde(default = "default_rel_extent")]
    pub rel_extent: usize,
    #[serde(default)]
    pub log_scaling_n_floor: Option<usize>,
    #[serde(default = "default_log_alpha")]
    pub log_scaling_alpha: f32,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_qk_clip")]
    pub qk_l2_clip_threshold: f32,
    #[serde(default = "default_r_clip")]
    pub rel_l2_clip_threshold: f32,
    #[serde(default)]
    pub local_layer_ids: Option<Vec<usize>>,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default = "default_sconv_k", alias = "conv_kernel_size")]
    pub sconv_kernel_size: usize,
    #[serde(default = "default_attn_res_block")]
    pub n_layers_per_attn_res_block: usize,
    #[serde(default = "default_routed_experts")]
    pub n_routed_experts: usize,
    #[serde(default = "default_experts_per_tok")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_inter_size", alias = "moe_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_gate_softcap")]
    pub mlp_gate_softcap: f32,
    #[serde(default = "default_up_softcap")]
    pub mlp_up_softcap: f32,
    #[serde(default = "default_route_scale")]
    pub route_scale: f32,
    #[serde(default = "default_final_softcap")]
    pub final_logit_softcapping: f32,
    #[serde(default)]
    pub loop_config: Option<Inkling2LoopConfig>,
}

impl Inkling2TextConfig {
    pub fn swa_heads(&self) -> usize {
        self.swa_num_attention_heads
            .unwrap_or(self.num_attention_heads)
    }

    pub fn swa_kv_heads(&self) -> usize {
        self.swa_num_key_value_heads
            .unwrap_or(self.num_key_value_heads)
    }

    pub fn swa_head_dim(&self) -> usize {
        self.swa_head_dim.unwrap_or(self.head_dim)
    }

    pub fn is_sliding(&self, layer_idx: usize) -> bool {
        if let Some(ref types) = self.layer_types
            && let Some(t) = types.get(layer_idx)
        {
            return t == "hybrid_sliding" || t == "sliding_attention";
        }
        if let Some(ref locals) = self.local_layer_ids {
            return locals.contains(&layer_idx);
        }
        !(layer_idx + 1).is_multiple_of(self.n_layers_per_attn_res_block)
    }

    /// Execution schedule of `(physical_layer_idx, loop_pass)` pairs (48 visits on Inkling-2-Mini).
    pub fn layer_schedule(&self) -> Result<Vec<(usize, usize)>, MlxError> {
        let n = self.num_hidden_layers;
        let Some(ref lp) = self.loop_config else {
            return Ok((0..n).map(|i| (i, 0)).collect());
        };
        let block = self.n_layers_per_attn_res_block.max(1);
        if lp.core_start == 0
            || lp.core_start >= lp.core_end
            || lp.core_end > n
            || lp.core_start % block != 0
            || lp.core_end % block != 0
            || lp.num_passes == 0
        {
            return Err(MlxError::InvalidArg(format!(
                "unsupported Inkling-2 loop_config: {lp:?} (num_hidden_layers={n}, block={block})"
            )));
        }
        let mut sched = Vec::with_capacity(
            lp.core_start + lp.num_passes * (lp.core_end - lp.core_start) + (n - lp.core_end),
        );
        for i in 0..lp.core_start {
            sched.push((i, 0));
        }
        for pass in 0..lp.num_passes {
            for i in lp.core_start..lp.core_end {
                sched.push((i, pass));
            }
        }
        for i in lp.core_end..n {
            sched.push((i, 0));
        }
        Ok(sched)
    }

    pub fn is_loop_layer(&self, layer_idx: usize) -> bool {
        self.loop_config
            .as_ref()
            .is_some_and(|lp| layer_idx >= lp.core_start && layer_idx < lp.core_end)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Inkling2VisionConfig {
    #[serde(default = "default_v_hidden")]
    pub hidden_size: usize,
    #[serde(default = "default_v_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_v_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_v_patch", alias = "native_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_v_merge", alias = "adapter_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_v_grid")]
    pub posemb_grid_size: usize,
    #[serde(default = "default_v_proj_hidden")]
    pub projection_hidden_dim: usize,
    #[serde(default)]
    pub projector_bias: bool,
    #[serde(default = "default_v_ln_eps")]
    pub layer_norm_eps: f32,
    #[serde(default = "default_v_mlp_ratio")]
    pub mlp_ratio: f32,
    #[serde(default = "default_v_channels")]
    pub num_channels: usize,
    #[serde(default = "default_v_rope")]
    pub rope_theta: f32,
    #[serde(default = "default_hidden_size")]
    pub text_hidden_size: usize,
}

fn default_v_hidden() -> usize {
    1024
}
fn default_v_layers() -> usize {
    23
}
fn default_v_heads() -> usize {
    16
}
fn default_v_patch() -> usize {
    20
}
fn default_v_merge() -> usize {
    2
}
fn default_v_grid() -> usize {
    32
}
fn default_v_proj_hidden() -> usize {
    4096
}
fn default_v_ln_eps() -> f32 {
    1e-5
}
fn default_v_mlp_ratio() -> f32 {
    4.0
}
fn default_v_channels() -> usize {
    3
}
fn default_v_rope() -> f32 {
    10_000.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Inkling2RawMtpConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_dspark_rope")]
    pub rope_theta: f32,
    #[serde(default)]
    pub local_layer_ids: Vec<usize>,
    #[serde(default = "default_window")]
    pub sliding_window_size: usize,
    #[serde(default = "default_block_size")]
    pub block_size: usize,
    #[serde(default = "default_markov_rank")]
    pub markov_rank: usize,
    #[serde(default)]
    pub markov_head_type: Option<String>,
    #[serde(default)]
    pub target_layer_ids: Vec<usize>,
}

fn default_dspark_rope() -> f32 {
    1_000_000.0
}
fn default_block_size() -> usize {
    8
}
fn default_markov_rank() -> usize {
    256
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Inkling2Config {
    #[serde(default)]
    pub model_type: String,
    pub text_config: Inkling2TextConfig,
    #[serde(default)]
    pub vision_config: Option<Inkling2VisionConfig>,
    #[serde(default)]
    pub mtp_config: Option<Inkling2RawMtpConfig>,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
    #[serde(default = "default_image_tok")]
    pub image_token_id: u32,
}

fn default_image_tok() -> u32 {
    INKLING2_IMAGE_PAD_ID
}

impl Inkling2Config {
    pub fn from_model_dir(model_dir: &Path) -> Result<Self, MlxError> {
        let cfg_path = model_dir.join("config.json");
        let raw = fs::read_to_string(&cfg_path).map_err(|e| {
            MlxError::Core(CoreError::InvalidConfig(format!(
                "failed to read {}: {e}",
                cfg_path.display()
            )))
        })?;
        let val: Value = serde_json::from_str(&raw)?;
        if val.get("text_config").is_some() {
            Ok(serde_json::from_value(val)?)
        } else {
            // Flat text-only Inkling-2 config fallback.
            let text_config: Inkling2TextConfig = serde_json::from_value(val.clone())?;
            let eos_token_id: Option<EosTokenId> = val
                .get("eos_token_id")
                .and_then(|v| serde_json::from_value(v.clone()).ok());
            Ok(Self {
                model_type: val
                    .get("model_type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("inkling2_loop")
                    .to_string(),
                text_config,
                vision_config: None,
                mtp_config: None,
                eos_token_id,
                image_token_id: INKLING2_IMAGE_PAD_ID,
            })
        }
    }

    pub fn stop_token_ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = match &self.eos_token_id {
            Some(EosTokenId::Single(id)) => vec![*id as u32],
            Some(EosTokenId::Multiple(v)) if !v.is_empty() => {
                v.iter().map(|&id| id as u32).collect()
            }
            _ => vec![INKLING2_EOS_ID],
        };
        if !ids.contains(&INKLING2_PAD_ID) {
            ids.push(INKLING2_PAD_ID);
        }
        ids
    }

    pub fn dspark_config(&self) -> Option<Inkling2DSparkConfig> {
        let mtp = self.mtp_config.as_ref()?;
        if mtp.markov_head_type.as_deref() != Some("rnn_hidden") {
            return None;
        }
        Some(Inkling2DSparkConfig {
            hidden_size: mtp.hidden_size,
            num_hidden_layers: mtp.num_hidden_layers,
            num_attention_heads: mtp.num_attention_heads,
            num_key_value_heads: mtp.num_key_value_heads,
            head_dim: mtp.head_dim,
            intermediate_size: mtp.intermediate_size,
            rms_norm_eps: mtp.rms_norm_eps,
            rope_theta: mtp.rope_theta,
            local_layer_ids: mtp.local_layer_ids.clone(),
            sliding_window: mtp.sliding_window_size,
            block_size: mtp.block_size,
            markov_rank: mtp.markov_rank,
            target_layer_ids: mtp.target_layer_ids.clone(),
            vocab_size: self.text_config.vocab_size,
            unpadded_vocab_size: self.text_config.unpadded_vocab_size,
            final_logit_softcapping: self.text_config.final_logit_softcapping,
        })
    }
}

// ============================================================================
// 2. GGUF Key Mapping (`inkling2` Unsloth & `inkling2_loop` Converter Layouts)
// ============================================================================

/// Exact GGUF metadata and tensor key mapper supporting both Inkling-2 GGUF layouts
/// documented in `3rd/splash/runtime/model/Inkling2LoopGguf.cpp`:
/// - `inkling2_loop` (llama.cpp converter layout: `loop.start`/`loop.end`/`loop.count`,
///   `loop_{q,k,v,ffn}_ctrl_*`, per-layer `blk.{i}.loop_msg_query.weight`)
/// - `inkling2` (Unsloth layout: `loop.core_start`/`loop.core_end`/`num_loops`,
///   `loop_{attn,k,v,mlp}_*`, global `loop_res_query.weight` + `loop_kv_res_query.weight`).
#[derive(Debug, Clone)]
pub struct Inkling2GgufKeyMap {
    pub architecture: String,
    pub per_application: bool,
    pub num_weight_layers: usize,
    pub core_start: usize,
    pub core_end: usize,
}

impl Inkling2GgufKeyMap {
    pub fn for_architecture(
        arch: &str,
        num_weight_layers: usize,
        core_start: usize,
        core_end: usize,
    ) -> Self {
        let per_application = arch == "inkling2";
        Self {
            architecture: arch.to_string(),
            per_application,
            num_weight_layers,
            core_start,
            core_end,
        }
    }

    pub fn loop_start_meta_key(&self) -> String {
        if self.per_application {
            format!("{}.loop.core_start", self.architecture)
        } else {
            format!("{}.loop.start", self.architecture)
        }
    }

    pub fn loop_end_meta_key(&self) -> String {
        if self.per_application {
            format!("{}.loop.core_end", self.architecture)
        } else {
            format!("{}.loop.end", self.architecture)
        }
    }

    pub fn loop_passes_meta_key(&self) -> String {
        if self.per_application {
            format!("{}.num_loops", self.architecture)
        } else {
            format!("{}.loop.count", self.architecture)
        }
    }

    pub fn global_embed_key(&self) -> &'static str {
        "token_embd.weight"
    }

    pub fn global_embed_norm_key(&self) -> &'static str {
        "token_embd_norm.weight"
    }

    pub fn global_output_res_query_key(&self) -> &'static str {
        "output_res_query.weight"
    }

    pub fn global_output_norm_key(&self) -> &'static str {
        "output_norm.weight"
    }

    pub fn global_lm_head_key(&self) -> &'static str {
        "output.weight"
    }

    pub fn layer_expert_gate_up_key(&self, layer: usize) -> String {
        format!("blk.{layer}.ffn_gate_up_exps.weight")
    }

    pub fn layer_expert_down_key(&self, layer: usize) -> String {
        format!("blk.{layer}.ffn_down_exps.weight")
    }

    pub fn layer_router_bias_key(&self, layer: usize) -> String {
        format!("blk.{layer}.exp_probs_b.bias")
    }

    pub fn layer_rel_bias_key(&self, layer: usize) -> String {
        format!("blk.{layer}.attn_rel_bias.weight")
    }

    pub fn layer_k_conv_proj_key(&self, layer: usize) -> String {
        format!("blk.{layer}.attn_k_conv_proj.weight")
    }

    pub fn layer_v_conv_proj_key(&self, layer: usize) -> String {
        format!("blk.{layer}.attn_v_conv_proj.weight")
    }

    fn gate_stem(&self, gate_idx: usize) -> &'static str {
        if self.per_application {
            ["loop_attn_", "loop_k_", "loop_v_", "loop_mlp_"][gate_idx]
        } else {
            ["loop_q_ctrl_", "loop_k_ctrl_", "loop_v_ctrl_", "loop_ffn_ctrl_"][gate_idx]
        }
    }

    pub fn loop_gate_down_key(&self, layer: usize, gate_idx: usize) -> String {
        format!("blk.{layer}.{}down.weight", self.gate_stem(gate_idx))
    }

    pub fn loop_gate_forget_key(&self, layer: usize, gate_idx: usize) -> String {
        format!("blk.{layer}.{}forget.weight", self.gate_stem(gate_idx))
    }

    pub fn loop_gate_gain_key(&self, layer: usize, gate_idx: usize) -> String {
        format!("blk.{layer}.{}gain.weight", self.gate_stem(gate_idx))
    }
}

// ============================================================================
// 3. Real Checkpoint Key/Shape Zero-Gap Layout Validator
// ============================================================================

/// Summary returned by [`validate_inkling2_checkpoint_layout`] after auditing every tensor key
/// and shape in `config.json`, `model.safetensors.index.json` (all shards), and `mtp.safetensors`.
#[derive(Debug, Clone)]
pub struct Inkling2CheckpointAuditReport {
    pub num_physical_layers: usize,
    pub num_visits: usize,
    pub num_routed_experts: usize,
    pub nvfp4_layers: Vec<usize>,
    pub mxfp8_layers: Vec<usize>,
    pub dspark_target_layer_ids: Vec<usize>,
    pub total_main_keys: usize,
    pub total_mtp_keys: usize,
    pub unmapped_main_keys: Vec<String>,
    pub missing_main_keys: Vec<String>,
    pub unmapped_mtp_keys: Vec<String>,
    pub missing_mtp_keys: Vec<String>,
}

/// Audits every single key and shape in a real `Inkling-2-Mini` safetensors directory
/// (`config.json` + all shards + `mtp.safetensors`) without loading weights into GPU memory.
pub fn validate_inkling2_checkpoint_layout(
    model_dir: &Path,
) -> Result<Inkling2CheckpointAuditReport, MlxError> {
    let cfg = Inkling2Config::from_model_dir(model_dir)?;
    let tc = &cfg.text_config;
    let schedule = tc.layer_schedule()?;
    let loader = SafetensorsLoader::open(model_dir)?;

    let mut expected_main: HashSet<String> = HashSet::new();
    let add_linear_keys = |set: &mut HashSet<String>, prefix: &str, ldr: &SafetensorsLoader| {
        set.insert(format!("{prefix}.weight"));
        if ldr.contains(&format!("{prefix}.scales")) {
            set.insert(format!("{prefix}.scales"));
        }
        if ldr.contains(&format!("{prefix}.biases")) {
            set.insert(format!("{prefix}.biases"));
        }
        if ldr.contains(&format!("{prefix}.bias")) {
            set.insert(format!("{prefix}.bias"));
        }
        if ldr.contains(&format!("{prefix}.global_scale")) {
            set.insert(format!("{prefix}.global_scale"));
        }
    };

    add_linear_keys(&mut expected_main, "model.embed", &loader);
    expected_main.insert("model.embed_norm.weight".into());
    expected_main.insert("model.final_input.query".into());
    expected_main.insert("model.norm.weight".into());
    add_linear_keys(&mut expected_main, "lm_head", &loader);

    let mut nvfp4_layers = Vec::new();
    let mut mxfp8_layers = Vec::new();

    for i in 0..tc.num_hidden_layers {
        let p = format!("model.layers.{i}");
        if i > 0 {
            expected_main.insert(format!("{p}.attn_input.query"));
        }
        expected_main.insert(format!("{p}.mlp_input.query"));
        if tc.is_sliding(i) {
            add_linear_keys(&mut expected_main, &format!("{p}.attn.in_proj"), &loader);
            expected_main.insert(format!("{p}.attn.k_conv"));
            expected_main.insert(format!("{p}.attn.v_conv"));
            expected_main.insert(format!("{p}.attn_norm.weight"));
        } else {
            add_linear_keys(&mut expected_main, &format!("{p}.attn.q_proj"), &loader);
            add_linear_keys(&mut expected_main, &format!("{p}.attn.k_proj"), &loader);
            add_linear_keys(&mut expected_main, &format!("{p}.attn.v_proj"), &loader);
            expected_main.insert(format!("{p}.attn.k_static"));
            expected_main.insert(format!("{p}.attn.v_static"));
            expected_main.insert(format!("{p}.q_input_norm.weight"));
            expected_main.insert(format!("{p}.k_input_norm.weight"));
            expected_main.insert(format!("{p}.v_input_norm.weight"));
        }
        add_linear_keys(&mut expected_main, &format!("{p}.attn.o_proj"), &loader);
        expected_main.insert(format!("{p}.attn.q_scale"));
        expected_main.insert(format!("{p}.attn.r_scale"));
        expected_main.insert(format!("{p}.attn.rel_proj"));
        expected_main.insert(format!("{p}.attn_conv"));
        expected_main.insert(format!("{p}.mlp_conv"));
        expected_main.insert(format!("{p}.mlp_norm.weight"));
        expected_main.insert(format!("{p}.mlp.router_weight"));
        expected_main.insert(format!("{p}.mlp.router_bias"));

        let w13_p = format!("{p}.mlp.experts.w13");
        let w2_p = format!("{p}.mlp.experts.w2");
        add_linear_keys(&mut expected_main, &w13_p, &loader);
        add_linear_keys(&mut expected_main, &w2_p, &loader);
        if let Ok(rumlx_mlx::LinearWeightKind::Quantized { mode, .. }) =
            loader.inspect_linear(&w13_p)
        {
            match mode {
                QuantMode::Nvfp4 => nvfp4_layers.push(i),
                QuantMode::Mxfp8 => mxfp8_layers.push(i),
                _ => {}
            }
        }
        if tc.is_loop_layer(i) {
            expected_main.insert(format!("{p}.loop_down"));
            expected_main.insert(format!("{p}.loop_gain_forget"));
            expected_main.insert(format!("{p}.loop_message.query"));
        }
    }

    if let Some(ref vc) = cfg.vision_config {
        expected_main.insert("vision_tower.backbone.embeddings.class_embedding".into());
        expected_main.insert("vision_tower.backbone.embeddings.cls_position_embedding".into());
        expected_main.insert("vision_tower.backbone.embeddings.position_embedding".into());
        add_linear_keys(
            &mut expected_main,
            "vision_tower.backbone.embeddings.patch_embedding",
            &loader,
        );
        expected_main.insert("vision_tower.backbone.ln_pre.weight".into());
        expected_main.insert("vision_tower.backbone.ln_pre.bias".into());
        for i in 0..vc.num_hidden_layers {
            let vp = format!("vision_tower.backbone.layers.{i}");
            expected_main.insert(format!("{vp}.ln_1.weight"));
            expected_main.insert(format!("{vp}.ln_1.bias"));
            expected_main.insert(format!("{vp}.ln_2.weight"));
            expected_main.insert(format!("{vp}.ln_2.bias"));
            expected_main.insert(format!("{vp}.ls_1.gamma"));
            expected_main.insert(format!("{vp}.ls_2.gamma"));
            add_linear_keys(&mut expected_main, &format!("{vp}.self_attn.q_proj"), &loader);
            add_linear_keys(&mut expected_main, &format!("{vp}.self_attn.k_proj"), &loader);
            add_linear_keys(&mut expected_main, &format!("{vp}.self_attn.v_proj"), &loader);
            add_linear_keys(
                &mut expected_main,
                &format!("{vp}.self_attn.out_proj"),
                &loader,
            );
            add_linear_keys(&mut expected_main, &format!("{vp}.mlp.c_fc"), &loader);
            add_linear_keys(&mut expected_main, &format!("{vp}.mlp.c_proj"), &loader);
        }
        add_linear_keys(&mut expected_main, "vision_tower.proj_in", &loader);
        add_linear_keys(&mut expected_main, "vision_tower.proj_out", &loader);
    }

    let actual_main: HashSet<String> = loader.keys().map(String::from).collect();
    let mut unmapped_main_keys: Vec<String> = actual_main
        .difference(&expected_main)
        .cloned()
        .collect();
    let mut missing_main_keys: Vec<String> = expected_main
        .difference(&actual_main)
        .cloned()
        .collect();
    unmapped_main_keys.sort();
    missing_main_keys.sort();

    // Audit `mtp.safetensors` if present
    let mut unmapped_mtp_keys = Vec::new();
    let mut missing_mtp_keys = Vec::new();
    let mut total_mtp_keys = 0usize;
    let dspark_target_layer_ids = cfg
        .dspark_config()
        .map(|d| d.target_layer_ids)
        .unwrap_or_default();

    let mtp_path = model_dir.join(DSPARK_WEIGHTS_FILENAME);
    if mtp_path.is_file()
        && let Some(dcfg) = cfg.dspark_config()
    {
        let mtp_loader = SafetensorsLoader::open(&mtp_path)?;
        total_mtp_keys = mtp_loader.len();
        let mut expected_mtp: HashSet<String> = HashSet::new();
        expected_mtp.insert("fuse_weight".into());
        expected_mtp.insert("mask_embed".into());
        expected_mtp.insert("norm.weight".into());
        for i in 0..dcfg.num_hidden_layers {
            let p = format!("layers.{i}");
            expected_mtp.insert(format!("{p}.dflare_norm.weight"));
            expected_mtp.insert(format!("{p}.input_layernorm.weight"));
            expected_mtp.insert(format!("{p}.post_attention_layernorm.weight"));
            expected_mtp.insert(format!("{p}.self_attn.q_proj.weight"));
            expected_mtp.insert(format!("{p}.self_attn.k_proj.weight"));
            expected_mtp.insert(format!("{p}.self_attn.v_proj.weight"));
            expected_mtp.insert(format!("{p}.self_attn.o_proj.weight"));
            expected_mtp.insert(format!("{p}.self_attn.k_proj_ctx.weight"));
            expected_mtp.insert(format!("{p}.self_attn.v_proj_ctx.weight"));
            expected_mtp.insert(format!("{p}.self_attn.q_norm.weight"));
            expected_mtp.insert(format!("{p}.self_attn.k_norm.weight"));
            expected_mtp.insert(format!("{p}.self_attn.k_norm_ctx.weight"));
            expected_mtp.insert(format!("{p}.mlp.gate_proj.weight"));
            expected_mtp.insert(format!("{p}.mlp.up_proj.weight"));
            expected_mtp.insert(format!("{p}.mlp.down_proj.weight"));
        }
        expected_mtp.insert("markov_head.dflare_norm.weight".into());
        expected_mtp.insert("markov_head.markov_w1.weight".into());
        expected_mtp.insert("markov_head.rnn_proj.weight".into());
        expected_mtp.insert("markov_head.rnn_proj.bias".into());
        expected_mtp.insert("markov_head.hidden_out.weight".into());
        expected_mtp.insert("markov_head.hidden_out.bias".into());

        let actual_mtp: HashSet<String> = mtp_loader.keys().map(String::from).collect();
        unmapped_mtp_keys = actual_mtp.difference(&expected_mtp).cloned().collect();
        missing_mtp_keys = expected_mtp.difference(&actual_mtp).cloned().collect();
        unmapped_mtp_keys.sort();
        missing_mtp_keys.sort();
    }

    Ok(Inkling2CheckpointAuditReport {
        num_physical_layers: tc.num_hidden_layers,
        num_visits: schedule.len(),
        num_routed_experts: tc.n_routed_experts,
        nvfp4_layers,
        mxfp8_layers,
        dspark_target_layer_ids,
        total_main_keys: actual_main.len(),
        total_mtp_keys,
        unmapped_main_keys,
        missing_main_keys,
        unmapped_mtp_keys,
        missing_mtp_keys,
    })
}

// ============================================================================
// 4. Static 48-Visit / 128-Expert Graph Spec
// ============================================================================

#[derive(Debug, Clone)]
pub struct Inkling2GraphNodeIds {
    pub embed: usize,
    pub vision: Option<usize>,
    pub visits: Vec<usize>,
    pub lm_head: usize,
    pub dspark: Option<usize>,
}

pub fn build_inkling2_graph_spec(
    model_id: &str,
    config: &Inkling2TextConfig,
    schedule: &[(usize, usize)],
    has_vision: bool,
    has_dspark: bool,
) -> (ModelGraphSpec, Inkling2GraphNodeIds) {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();

    let embed_id = 0usize;
    nodes.push(GraphNode {
        id: embed_id,
        label: "Token Embed + RMSNorm".to_string(),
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
            label: "Inkling2 Vision ViT (23L)".to_string(),
            stage: "vision".to_string(),
            layer_idx: None,
            layer_type: "vision_tower".to_string(),
            num_experts: None,
            top_k: None,
        });
        edges.push(GraphEdge {
            from: id,
            to: embed_id,
            label: Some("visual_embeds".to_string()),
        });
        Some(id)
    } else {
        None
    };

    let num_experts = Some(config.n_routed_experts);
    let top_k = Some(config.num_experts_per_tok);
    let mut visit_ids = Vec::with_capacity(schedule.len());
    let mut prev_id = embed_id;

    for (visit_idx, &(layer_idx, loop_pass)) in schedule.iter().enumerate() {
        let id = nodes.len();
        let is_sliding = config.is_sliding(layer_idx);
        let (label, layer_type) = if is_sliding {
            (
                format!("Visit {visit_idx:02} (L{layer_idx:02} P{loop_pass}) Sliding + MoE"),
                "inkling2_sliding".to_string(),
            )
        } else {
            (
                format!("Visit {visit_idx:02} (L{layer_idx:02} P{loop_pass}) FullAttn + MoE"),
                "inkling2_full".to_string(),
            )
        };
        nodes.push(GraphNode {
            id,
            label,
            stage: "decoder".to_string(),
            layer_idx: Some(visit_idx),
            layer_type,
            num_experts,
            top_k,
        });
        edges.push(GraphEdge {
            from: prev_id,
            to: id,
            label: None,
        });
        visit_ids.push(id);
        prev_id = id;
    }

    let lm_head_id = nodes.len();
    nodes.push(GraphNode {
        id: lm_head_id,
        label: "AttnRes Readout + LM Head".to_string(),
        stage: "output".to_string(),
        layer_idx: None,
        layer_type: "lm_head".to_string(),
        num_experts: None,
        top_k: None,
    });
    edges.push(GraphEdge {
        from: prev_id,
        to: lm_head_id,
        label: Some("attn_res".to_string()),
    });

    let dspark_id = if has_dspark {
        let id = nodes.len();
        nodes.push(GraphNode {
            id,
            label: "Bidirectional DSpark (3L + RNN Markov)".to_string(),
            stage: "speculative".to_string(),
            layer_idx: None,
            layer_type: "dspark".to_string(),
            num_experts: None,
            top_k: None,
        });
        edges.push(GraphEdge {
            from: lm_head_id,
            to: id,
            label: Some("taps[5,23,41,48]".to_string()),
        });
        Some(id)
    } else {
        None
    };

    let spec = ModelGraphSpec {
        model_id: model_id.to_string(),
        arch: "inkling2_loop".to_string(),
        nodes,
        edges,
    };
    let ids = Inkling2GraphNodeIds {
        embed: embed_id,
        vision: vision_id,
        visits: visit_ids,
        lm_head: lm_head_id,
        dspark: dspark_id,
    };
    (spec, ids)
}

// ============================================================================
// 5. Per-Visit Sliding/Full Cache with Exact Rollback (`Inkling2Cache`)
// ============================================================================

const KV_ALLOC_STEP: usize = 256;

#[derive(Debug, Clone)]
pub struct Inkling2VisitCache {
    pub is_sliding: bool,
    pub window: usize,
    pub keys: Option<MlxArray>,
    pub values: Option<MlxArray>,
    /// Start index of valid keys inside the preallocated sliding buffer (0 for full layers).
    pub buf_start: usize,
    pub kv_len: usize,
    /// Total logical tokens processed by this visit (used for `log_tau` on full layers).
    pub logical_len: usize,
    /// Four causal conv states `[k_conv, v_conv, attn_conv, mlp_conv]`, each `[1, K-1, C]` F32.
    pub conv_states: [Option<MlxArray>; 4],
    /// Saved padded conv windows `[1, L + K - 1, C]` from the latest speculative verify pass.
    pub verify_xp: Option<[MlxArray; 4]>,
    pub conv_k: usize,
}

impl Inkling2VisitCache {
    pub fn new(is_sliding: bool, window: usize, conv_k: usize) -> Self {
        Self {
            is_sliding,
            window: if is_sliding { window } else { 0 },
            keys: None,
            values: None,
            buf_start: 0,
            kv_len: 0,
            logical_len: 0,
            conv_states: [None, None, None, None],
            verify_xp: None,
            conv_k,
        }
    }

    pub fn reset(&mut self) {
        self.keys = None;
        self.values = None;
        self.buf_start = 0;
        self.kv_len = 0;
        self.logical_len = 0;
        self.conv_states = [None, None, None, None];
        self.verify_xp = None;
    }

    /// Appends `[B, Hkv, L, D]` keys and values into a preallocated growth buffer and returns
    /// zero-copy strided `[B, Hkv, S, D]` views consumed directly by `inkling2_banded_sink_attn`.
    ///
    /// During speculative verify (`preserve_for_rollback == true`), sliding visits keep
    /// enough historical keys so rolling back `L - 1` tokens preserves the full `window - 1`
    /// reachable history with zero loss.
    pub fn update_and_fetch(
        &mut self,
        new_k: &MlxArray,
        new_v: &MlxArray,
        preserve_for_rollback: bool,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let b = new_k.dim(0);
        let hkv = new_k.dim(1);
        let l = new_k.dim(2) as usize;
        let d = new_k.dim(3);
        let dt = new_k.dtype();

        if self.is_sliding && self.window > 0 {
            let max_keep = if preserve_for_rollback {
                self.window + l + 16
            } else {
                self.window + l
            };
            let prev_end = self.buf_start + self.kv_len;
            let next_end = prev_end + l;
            let cur_cap = self.keys.as_ref().map(|k| k.dim(2) as usize).unwrap_or(0);

            if next_end > cur_cap {
                let keep_old = self.kv_len.min(self.window + 32);
                let needed = keep_old + l;
                let new_cap = if needed <= self.window + 256 {
                    needed.div_ceil(KV_ALLOC_STEP) * KV_ALLOC_STEP
                } else {
                    (self.window + 512).max(needed.div_ceil(KV_ALLOC_STEP) * KV_ALLOC_STEP)
                };
                let mut k_buf = MlxArray::zeros(&[b, hkv, new_cap as i32, d], dt)?;
                let mut v_buf = MlxArray::zeros(&[b, hkv, new_cap as i32, d], dt)?;
                if keep_old > 0
                    && let (Some(old_k), Some(old_v)) = (&self.keys, &self.values)
                {
                    let src_start = (prev_end - keep_old) as i32;
                    let src_end = prev_end as i32;
                    let ok = old_k.slice_axis(2, src_start, src_end)?;
                    let ov = old_v.slice_axis(2, src_start, src_end)?;
                    k_buf = ops::slice_update(
                        &k_buf,
                        &ok,
                        &[0, 0, 0, 0],
                        &[b, hkv, keep_old as i32, d],
                        &[1, 1, 1, 1],
                    )?;
                    v_buf = ops::slice_update(
                        &v_buf,
                        &ov,
                        &[0, 0, 0, 0],
                        &[b, hkv, keep_old as i32, d],
                        &[1, 1, 1, 1],
                    )?;
                }
                self.keys = Some(k_buf);
                self.values = Some(v_buf);
                self.buf_start = 0;
                self.kv_len = keep_old;
            }

            let write_start = self.buf_start + self.kv_len;
            let write_end = write_start + l;
            let k_buf = self.keys.take().unwrap();
            let v_buf = self.values.take().unwrap();
            let k_upd = ops::slice_update(
                &k_buf,
                new_k,
                &[0, 0, write_start as i32, 0],
                &[b, hkv, write_end as i32, d],
                &[1, 1, 1, 1],
            )?;
            let v_upd = ops::slice_update(
                &v_buf,
                new_v,
                &[0, 0, write_start as i32, 0],
                &[b, hkv, write_end as i32, d],
                &[1, 1, 1, 1],
            )?;

            self.kv_len += l;
            if self.kv_len > max_keep {
                let drop = self.kv_len - max_keep;
                self.buf_start += drop;
                self.kv_len = max_keep;
            }
            let view_start = self.buf_start as i32;
            let view_end = (self.buf_start + self.kv_len) as i32;
            let k_view = k_upd.slice_axis(2, view_start, view_end)?;
            let v_view = v_upd.slice_axis(2, view_start, view_end)?;
            self.keys = Some(k_upd);
            self.values = Some(v_upd);
            self.logical_len += l;
            return Ok((k_view, v_view));
        }

        // Full-attention visit: growable step-allocated buffer (zero per-token full copy!)
        let prev = self.kv_len;
        let next = prev + l;
        let cur_cap = self.keys.as_ref().map(|k| k.dim(2) as usize).unwrap_or(0);
        if next > cur_cap {
            let new_cap = next.div_ceil(KV_ALLOC_STEP) * KV_ALLOC_STEP;
            let mut k_buf = MlxArray::zeros(&[b, hkv, new_cap as i32, d], dt)?;
            let mut v_buf = MlxArray::zeros(&[b, hkv, new_cap as i32, d], dt)?;
            if prev > 0
                && let (Some(old_k), Some(old_v)) = (&self.keys, &self.values)
            {
                let ok = old_k.slice_axis(2, 0, prev as i32)?;
                let ov = old_v.slice_axis(2, 0, prev as i32)?;
                k_buf = ops::slice_update(
                    &k_buf,
                    &ok,
                    &[0, 0, 0, 0],
                    &[b, hkv, prev as i32, d],
                    &[1, 1, 1, 1],
                )?;
                v_buf = ops::slice_update(
                    &v_buf,
                    &ov,
                    &[0, 0, 0, 0],
                    &[b, hkv, prev as i32, d],
                    &[1, 1, 1, 1],
                )?;
            }
            self.keys = Some(k_buf);
            self.values = Some(v_buf);
        }
        let k_buf = self.keys.take().unwrap();
        let v_buf = self.values.take().unwrap();
        let k_upd = ops::slice_update(
            &k_buf,
            new_k,
            &[0, 0, prev as i32, 0],
            &[b, hkv, next as i32, d],
            &[1, 1, 1, 1],
        )?;
        let v_upd = ops::slice_update(
            &v_buf,
            new_v,
            &[0, 0, prev as i32, 0],
            &[b, hkv, next as i32, d],
            &[1, 1, 1, 1],
        )?;
        let k_view = k_upd.slice_axis(2, 0, next as i32)?;
        let v_view = v_upd.slice_axis(2, 0, next as i32)?;
        self.keys = Some(k_upd);
        self.values = Some(v_upd);
        self.kv_len = next;
        self.logical_len += l;
        Ok((k_view, v_view))
    }

    pub fn rollback(&mut self, accepted: usize, num_drafts: usize) -> Result<(), MlxError> {
        let rejected = num_drafts.saturating_sub(accepted);
        if rejected == 0 {
            self.verify_xp = None;
            return Ok(());
        }
        if rejected > self.kv_len || rejected > self.logical_len {
            return Err(MlxError::InvalidArg(format!(
                "Inkling2VisitCache rollback rejected={rejected} exceeds kv_len={} logical_len={}",
                self.kv_len, self.logical_len
            )));
        }
        self.kv_len -= rejected;
        self.logical_len -= rejected;
        let xp = self.verify_xp.take().ok_or_else(|| {
            MlxError::InvalidArg(
                "Inkling2VisitCache rollback found no saved verify_xp conv windows".into(),
            )
        })?;
        let keep = accepted + 1;
        let width = self.conv_k.saturating_sub(1);
        for (slot, win) in xp.into_iter().enumerate() {
            if width > 0 {
                self.conv_states[slot] =
                    Some(win.slice_axis(1, keep as i32, (keep + width) as i32)?);
            }
        }
        Ok(())
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(ref k) = self.keys {
            out.push(k);
        }
        if let Some(ref v) = self.values {
            out.push(v);
        }
        for s in self.conv_states.iter().flatten() {
            out.push(s);
        }
        if let Some(ref xps) = self.verify_xp {
            for x in xps {
                out.push(x);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Inkling2Cache {
    pub visits: Vec<Inkling2VisitCache>,
    pub max_context: usize,
}

impl Inkling2Cache {
    pub fn new(config: &Inkling2TextConfig, schedule: &[(usize, usize)]) -> Self {
        let visits = schedule
            .iter()
            .map(|&(layer_idx, _)| {
                Inkling2VisitCache::new(
                    config.is_sliding(layer_idx),
                    config.sliding_window_size,
                    config.sconv_kernel_size,
                )
            })
            .collect();
        Self {
            visits,
            max_context: config.model_max_length,
        }
    }
}

impl LlmCache for Inkling2Cache {
    fn token_pos(&self) -> usize {
        self.visits.first().map(|v| v.logical_len).unwrap_or(0)
    }

    fn set_max_context(&mut self, max_context: usize) {
        self.max_context = max_context;
    }

    fn reset(&mut self) {
        for v in &mut self.visits {
            v.reset();
        }
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        for v in &self.visits {
            v.collect_eval_arrays(out);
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
// 6. Inkling-2 Vision Tower (`vision.py`)
// ============================================================================

#[derive(Debug, Clone)]
struct VisionEncoderLayer {
    ln_1: LayerNorm,
    ln_2: LayerNorm,
    q_proj: MaybeQuantizedLinear,
    k_proj: MaybeQuantizedLinear,
    v_proj: MaybeQuantizedLinear,
    out_proj: MaybeQuantizedLinear,
    c_fc: MaybeQuantizedLinear,
    c_proj: MaybeQuantizedLinear,
    ls_1_gamma: MlxArray,
    ls_2_gamma: MlxArray,
    n_heads: i32,
    head_dim: i32,
    scale: f32,
}

impl VisionEncoderLayer {
    fn rotate_pairs(x: &MlxArray, cos: &MlxArray, sin: &MlxArray) -> Result<MlxArray, MlxError> {
        let orig_dt = x.dtype();
        let xf = x.astype(Dtype::Float32)?;
        let sh = xf.shape();
        let mut pair_sh = sh.clone();
        let last = *pair_sh.last().unwrap();
        *pair_sh.last_mut().unwrap() = last / 2;
        pair_sh.push(2);
        let pairs = xf.reshape(&pair_sh)?;
        let x0 = pairs.slice_axis(-1, 0, 1)?;
        let x1 = pairs.slice_axis(-1, 1, 2)?;
        let neg_x1 = x1.neg()?;
        let rot = ops::concatenate(&[&neg_x1, &x0], -1)?.reshape(&sh)?;
        let out = xf.mul(cos)?.add(&rot.mul(sin)?)?;
        out.astype(orig_dt)
    }

    fn forward(&self, x: &MlxArray, cos: &MlxArray, sin: &MlxArray) -> Result<MlxArray, MlxError> {
        let len = x.dim(0);
        let h_in = self.ln_1.forward(x)?;
        let q = self
            .q_proj
            .forward(&h_in)?
            .reshape(&[len, self.n_heads, self.head_dim])?;
        let k = self
            .k_proj
            .forward(&h_in)?
            .reshape(&[len, self.n_heads, self.head_dim])?;
        let v = self
            .v_proj
            .forward(&h_in)?
            .reshape(&[len, self.n_heads, self.head_dim])?;
        let q = Self::rotate_pairs(&q, cos, sin)?
            .transpose_axes(&[1, 0, 2])?
            .reshape(&[1, self.n_heads, len, self.head_dim])?;
        let k = Self::rotate_pairs(&k, cos, sin)?
            .transpose_axes(&[1, 0, 2])?
            .reshape(&[1, self.n_heads, len, self.head_dim])?;
        let v = v
            .transpose_axes(&[1, 0, 2])?
            .reshape(&[1, self.n_heads, len, self.head_dim])?;
        let attn = fast::scaled_dot_product_attention(&q, &k, &v, self.scale, "", None, None)?
            .reshape(&[self.n_heads, len, self.head_dim])?
            .transpose_axes(&[1, 0, 2])?
            .reshape(&[len, self.n_heads * self.head_dim])?;
        let attn = self.out_proj.forward(&attn)?;
        let x = x.add(&attn.mul(&self.ls_1_gamma.astype(attn.dtype())?)?)?;

        let m_in = self.ln_2.forward(&x)?;
        let m_mid = gelu(&self.c_fc.forward(&m_in)?)?;
        let m_out = self.c_proj.forward(&m_mid)?;
        x.add(&m_out.mul(&self.ls_2_gamma.astype(m_out.dtype())?)?)
    }
}

fn gelu(x: &MlxArray) -> Result<MlxArray, MlxError> {
    let dt = x.dtype();
    let inv_sqrt2 = MlxArray::from_f32(std::f32::consts::FRAC_1_SQRT_2).astype(dt)?;
    let half = MlxArray::from_f32(0.5).astype(dt)?;
    let one = MlxArray::from_f32(1.0).astype(dt)?;
    let erf_term = ops::erf(&ops::multiply(x, &inv_sqrt2)?)?;
    ops::multiply(&ops::multiply(x, &half)?, &ops::add(&one, &erf_term)?)
}

/// Decodes PNG/JPEG/WebP image bytes into Inkling-2 vision blocks
/// `[rows * cols, patch * merge, patch * merge, 3]` and `(grid_thw, num_vision_tokens)`,
/// matching `Inkling2ImageProcessor` (8px 204/153 alpha checkerboard compositing, proportional
/// downscale inside the 4096-token budget, right/bottom `-1.0` padding on the 0-255 scale, and
/// `(x - 127.5) / 127.5` Float32 normalization).
pub fn preprocess_inkling2_image_bytes(
    image_bytes: &[u8],
    cfg: &Inkling2VisionConfig,
) -> Result<(MlxArray, [usize; 3], usize), MlxError> {
    use image::imageops::FilterType;

    let mut img = image::load_from_memory(image_bytes)
        .map_err(|e| MlxError::InvalidArg(format!("failed to decode Inkling-2 image bytes: {e}")))?;
    let block = cfg.patch_size.saturating_mul(cfg.spatial_merge_size).max(1);
    let max_tokens: usize = 4096;

    let (mut w, mut h) = (img.width() as usize, img.height() as usize);
    if w == 0 || h == 0 {
        return Err(MlxError::InvalidArg("Inkling-2 image has zero dimension".into()));
    }
    let cur_tokens = h.div_ceil(block).saturating_mul(w.div_ceil(block));
    if cur_tokens > max_tokens {
        let scale = ((max_tokens as f64) / (cur_tokens as f64)).sqrt();
        let new_w = ((w as f64 * scale).floor() as u32).max(1);
        let new_h = ((h as f64 * scale).floor() as u32).max(1);
        img = img.resize_exact(new_w, new_h, FilterType::CatmullRom);
        w = img.width() as usize;
        h = img.height() as usize;
    }

    let rgb_pixels: Vec<u8> = if img.color().has_alpha() {
        let rgba = img.to_rgba8();
        let raw = rgba.as_raw();
        let mut out = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            let cy = y / 8;
            for x in 0..w {
                let cx = x / 8;
                let bg: u32 = if (cy + cx) % 2 == 0 { 204 } else { 153 };
                let idx = (y * w + x) * 4;
                let a = raw[idx + 3] as u32;
                let inv_a = 255 - a;
                for c in 0..3 {
                    let v = (raw[idx + c] as u32 * a + bg * inv_a + 127) / 255;
                    out.push(v as u8);
                }
            }
        }
        out
    } else {
        img.to_rgb8().into_raw()
    };

    let rows = h.div_ceil(block).max(1);
    let cols = w.div_ceil(block).max(1);
    let num_tokens = rows * cols;
    let pad_val = (-1.0f32 - 127.5f32) / 127.5f32;
    let mut blocks = vec![pad_val; num_tokens * block * block * 3];

    for br in 0..rows {
        for bc in 0..cols {
            let tok_off = (br * cols + bc) * block * block * 3;
            for py in 0..block {
                let y = br * block + py;
                if y >= h {
                    break;
                }
                for px in 0..block {
                    let x = bc * block + px;
                    if x >= w {
                        break;
                    }
                    let src = (y * w + x) * 3;
                    let dst = tok_off + (py * block + px) * 3;
                    blocks[dst] = (rgb_pixels[src] as f32 - 127.5) / 127.5;
                    blocks[dst + 1] = (rgb_pixels[src + 1] as f32 - 127.5) / 127.5;
                    blocks[dst + 2] = (rgb_pixels[src + 2] as f32 - 127.5) / 127.5;
                }
            }
        }
    }

    let pixel_values = MlxArray::from_slice_f32(
        &blocks,
        &[num_tokens as i32, block as i32, block as i32, 3],
    )?;
    Ok((pixel_values, [1, rows, cols], num_tokens))
}

/// Inkling-2 23-layer Vision Transformer (`vision_tower.*`) with bilinear 32x32 position table,
/// axial 2D interleaved RoPE, LayerScale, and 2x2 spatial merge projector.
#[derive(Debug, Clone)]
pub struct Inkling2VisionTower {
    pub config: Inkling2VisionConfig,
    patch_embedding: MaybeQuantizedLinear,
    position_embedding: MlxArray,
    class_embedding: MlxArray,
    cls_position_embedding: MlxArray,
    ln_pre: LayerNorm,
    layers: Vec<VisionEncoderLayer>,
    proj_in: MaybeQuantizedLinear,
    proj_out: MaybeQuantizedLinear,
}

impl Inkling2VisionTower {
    pub fn load_from_safetensors(
        loader: &SafetensorsLoader,
        config: Inkling2VisionConfig,
    ) -> Result<Self, MlxError> {
        let patch_embedding =
            loader.load_linear("vision_tower.backbone.embeddings.patch_embedding")?;
        let position_embedding =
            loader.load_tensor("vision_tower.backbone.embeddings.position_embedding")?;
        let class_embedding =
            loader.load_tensor("vision_tower.backbone.embeddings.class_embedding")?;
        let cls_position_embedding =
            loader.load_tensor("vision_tower.backbone.embeddings.cls_position_embedding")?;
        let ln_pre = LayerNorm::new(
            Some(loader.load_tensor("vision_tower.backbone.ln_pre.weight")?),
            Some(loader.load_tensor("vision_tower.backbone.ln_pre.bias")?),
            config.layer_norm_eps,
        );

        let head_dim = (config.hidden_size / config.num_attention_heads) as i32;
        let scale = (head_dim as f32).powf(-0.5);
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let vp = format!("vision_tower.backbone.layers.{i}");
            layers.push(VisionEncoderLayer {
                ln_1: LayerNorm::new(
                    Some(loader.load_tensor(&format!("{vp}.ln_1.weight"))?),
                    Some(loader.load_tensor(&format!("{vp}.ln_1.bias"))?),
                    config.layer_norm_eps,
                ),
                ln_2: LayerNorm::new(
                    Some(loader.load_tensor(&format!("{vp}.ln_2.weight"))?),
                    Some(loader.load_tensor(&format!("{vp}.ln_2.bias"))?),
                    config.layer_norm_eps,
                ),
                q_proj: loader.load_linear(&format!("{vp}.self_attn.q_proj"))?,
                k_proj: loader.load_linear(&format!("{vp}.self_attn.k_proj"))?,
                v_proj: loader.load_linear(&format!("{vp}.self_attn.v_proj"))?,
                out_proj: loader.load_linear(&format!("{vp}.self_attn.out_proj"))?,
                c_fc: loader.load_linear(&format!("{vp}.mlp.c_fc"))?,
                c_proj: loader.load_linear(&format!("{vp}.mlp.c_proj"))?,
                ls_1_gamma: loader.load_tensor(&format!("{vp}.ls_1.gamma"))?,
                ls_2_gamma: loader.load_tensor(&format!("{vp}.ls_2.gamma"))?,
                n_heads: config.num_attention_heads as i32,
                head_dim,
                scale,
            });
        }
        let proj_in = loader.load_linear("vision_tower.proj_in")?;
        let proj_out = loader.load_linear("vision_tower.proj_out")?;
        Ok(Self {
            config,
            patch_embedding,
            position_embedding,
            class_embedding,
            cls_position_embedding,
            ln_pre,
            layers,
            proj_in,
            proj_out,
        })
    }

    fn grid_coords(rows: usize, cols: usize, merge: usize) -> (Vec<usize>, Vec<usize>) {
        let blocks_w = cols / merge;
        let total = rows * cols;
        let mut r_out = Vec::with_capacity(total);
        let mut c_out = Vec::with_capacity(total);
        for within in 0..total {
            let in_col = within % merge;
            let in_row = (within / merge) % merge;
            let block_col = (within / (merge * merge)) % blocks_w;
            let block_row = within / (merge * merge * blocks_w);
            r_out.push(block_row * merge + in_row);
            c_out.push(block_col * merge + in_col);
        }
        (r_out, c_out)
    }

    fn bilinear_taps(indices: &[usize], size: usize, side: usize) -> (Vec<[usize; 2]>, Vec<[f32; 2]>) {
        let mut taps = Vec::with_capacity(indices.len());
        let mut weights = Vec::with_capacity(indices.len());
        for &idx in indices {
            let src = ((idx as f32) + 0.5) * (side as f32) / (size as f32) - 0.5;
            let fl = src.floor();
            let t0 = (fl as isize).clamp(0, (side - 1) as isize) as usize;
            let t1 = (fl as isize + 1).clamp(0, (side - 1) as isize) as usize;
            let w0 = (1.0 - (src - fl).abs()).max(0.0);
            let w1 = (1.0 - (src - fl - 1.0).abs()).max(0.0);
            taps.push([t0, t1]);
            weights.push([w0, w1]);
        }
        (taps, weights)
    }

    fn axial_rope(&self, rows: usize, cols: usize) -> Result<(MlxArray, MlxArray), MlxError> {
        let merge = self.config.spatial_merge_size;
        let (r_coords, c_coords) = Self::grid_coords(rows * merge, cols * merge, merge);
        let n = 1 + r_coords.len();
        let head_dim = self.config.hidden_size / self.config.num_attention_heads;
        let half = head_dim / 2;
        let n_freq = half / 2;
        let inv_freq: Vec<f32> = (0..n_freq)
            .map(|i| 1.0 / self.config.rope_theta.powf((2 * i) as f32 / (half as f32)))
            .collect();

        let mut cos_v = Vec::with_capacity(n * head_dim);
        let mut sin_v = Vec::with_capacity(n * head_dim);
        for tok in 0..n {
            let ph = if tok == 0 { 0.0 } else { (r_coords[tok - 1] + 1) as f32 };
            let pw = if tok == 0 { 0.0 } else { (c_coords[tok - 1] + 1) as f32 };
            for &f in &inv_freq {
                let a = pw * f;
                cos_v.push(a.cos());
                cos_v.push(a.cos());
                sin_v.push(a.sin());
                sin_v.push(a.sin());
            }
            for &f in &inv_freq {
                let a = ph * f;
                cos_v.push(a.cos());
                cos_v.push(a.cos());
                sin_v.push(a.sin());
                sin_v.push(a.sin());
            }
        }
        let cos = MlxArray::from_slice_f32(&cos_v, &[n as i32, 1, head_dim as i32])?;
        let sin = MlxArray::from_slice_f32(&sin_v, &[n as i32, 1, head_dim as i32])?;
        Ok((cos, sin))
    }

    /// Encodes pixel blocks `[sum(rows * cols), P*m, P*m, C]` for images with `(t, rows, cols)` grids.
    pub fn forward(
        &self,
        pixel_values: &MlxArray,
        image_grid_thw: &[[usize; 3]],
    ) -> Result<MlxArray, MlxError> {
        let merge = self.config.spatial_merge_size;
        let patch = self.config.patch_size;
        let channels = self.config.num_channels;
        let side = self.config.posemb_grid_size;

        let mut outputs: Vec<MlxArray> = Vec::with_capacity(image_grid_thw.len());
        let mut start = 0usize;
        for &[_t, rows, cols] in image_grid_thw {
            let count = rows * cols;
            let blocks = pixel_values.slice_axis(0, start as i32, (start + count) as i32)?;
            start += count;
            let x = blocks
                .reshape(&[
                    count as i32,
                    merge as i32,
                    patch as i32,
                    merge as i32,
                    patch as i32,
                    channels as i32,
                ])?
                .transpose_axes(&[0, 1, 3, 2, 4, 5])?
                .reshape(&[
                    (count * merge * merge) as i32,
                    (patch * patch * channels) as i32,
                ])?;
            let mut h = self.patch_embedding.forward(&x)?;
            let dt = h.dtype();

            let grid_h = rows * merge;
            let grid_w = cols * merge;
            let (rc, cc) = Self::grid_coords(grid_h, grid_w, merge);
            let (ht, hw) = Self::bilinear_taps(&rc, grid_h, side);
            let (wt, ww) = Self::bilinear_taps(&cc, grid_w, side);
            let n_patches = rc.len();
            let mut idx_flat = Vec::with_capacity(n_patches * 4);
            let mut w_flat = Vec::with_capacity(n_patches * 4);
            for p in 0..n_patches {
                for hi in 0..2 {
                    for wi in 0..2 {
                        idx_flat.push((ht[p][hi] * side + wt[p][wi]) as i32);
                        w_flat.push(hw[p][hi] * ww[p][wi]);
                    }
                }
            }
            let idx_arr = MlxArray::from_slice_i32(&idx_flat, &[n_patches as i32 * 4])?;
            let w_arr = MlxArray::from_slice_f32(&w_flat, &[n_patches as i32, 4, 1])?;
            let pos_tbl = ops::take_axis(&self.position_embedding, &idx_arr, 0)?
                .reshape(&[n_patches as i32, 4, self.config.hidden_size as i32])?
                .astype(Dtype::Float32)?;
            let pos = pos_tbl.mul(&w_arr)?.sum_axis(1, false)?.astype(dt)?;
            h = h.add(&pos)?;

            let cls = self
                .class_embedding
                .add(&self.cls_position_embedding)?
                .astype(dt)?
                .reshape(&[1, self.config.hidden_size as i32])?;
            h = ops::concatenate(&[&cls, &h], 0)?;
            h = self.ln_pre.forward(&h)?;

            let (cos, sin) = self.axial_rope(rows, cols)?;
            for layer in &self.layers {
                h = layer.forward(&h, &cos, &sin)?;
            }
            let patches = h
                .slice_axis(0, 1, h.dim(0))?
                .reshape(&[count as i32, (merge * merge * self.config.hidden_size) as i32])?;
            let projected = self.proj_out.forward(&gelu(&self.proj_in.forward(&patches)?)?)?;
            outputs.push(projected);
        }

        if outputs.len() == 1 {
            Ok(outputs.pop().unwrap())
        } else {
            let refs: Vec<&MlxArray> = outputs.iter().collect();
            ops::concatenate(&refs, 0)
        }
    }
}

// ============================================================================
// 7. Layer Components (Attention, Tri-Format Experts, Loop Controllers)
// ============================================================================

fn unit_rms_f32(x: &MlxArray) -> Result<MlxArray, MlxError> {
    let xf = if x.dtype() == Dtype::Float32 {
        x.clone()
    } else {
        x.astype(Dtype::Float32)?
    };
    fast::rms_norm(&xf, None, UNIT_RMS_EPS)
}

fn attn_res_mix(
    blocks: &[MlxArray],
    partial_n: &MlxArray,
    query_f32: &MlxArray,
    scale: f32,
) -> Result<MlxArray, MlxError> {
    let mut srcs: Vec<&MlxArray> = Vec::with_capacity(blocks.len() + 1);
    for b in blocks {
        srcs.push(b);
    }
    srcs.push(partial_n);
    let stacked = ops::stack(&srcs, -2)?; // [B, L, NS, H] FP32
    let logits = stacked
        .matmul(&query_f32.transpose()?)?
        .mul(&MlxArray::from_f32(scale))?; // [B, L, NS, Q]
    let w = ops::softmax_axis(&logits, -2, true)?; // [B, L, NS, Q]
    w.swapaxes(-1, -2)?.matmul(&stacked) // [B, L, Q, H]
}

fn mix_loop_messages(
    x: &MlxArray,           // [N, B, L, H] F32
    messages: &MlxArray,    // [N, B, L, H] F32
    down: &MlxArray,        // [N, 2, H, r] F32
    gain_forget: &MlxArray, // [N, r, 2H] F32
) -> Result<MlxArray, MlxError> {
    let n = x.dim(0);
    let b = x.dim(1);
    let l = x.dim(2);
    let h = x.dim(3);
    let r = down.dim(3);
    let rows = b * l;

    let ux = unit_rms_f32(x)?
        .astype(Dtype::BFloat16)?
        .astype(Dtype::Float32)?
        .reshape(&[n, rows, h])?;
    let um = unit_rms_f32(messages)?
        .astype(Dtype::BFloat16)?
        .astype(Dtype::Float32)?
        .reshape(&[n, rows, h])?;
    let d0 = down.slice_axis(1, 0, 1)?.reshape(&[n, h, r])?;
    let d1 = down.slice_axis(1, 1, 2)?.reshape(&[n, h, r])?;

    let low = ux
        .matmul(&d0)?
        .add(&um.matmul(&d1)?)?
        .astype(Dtype::BFloat16)?
        .astype(Dtype::Float32)?; // [N, rows, r]
    let gates = low.matmul(gain_forget)?.reshape(&[n, b, l, 2 * h])?;
    let gain = ops::tanh(&gates.slice_axis(-1, 0, h)?)?;
    let forget = ops::tanh(&gates.slice_axis(-1, h, 2 * h)?)?;
    let one = MlxArray::from_f32(1.0);
    one.sub(&forget)?.mul(x)?.add(&gain.mul(messages)?)
}

fn slice_linear_rows(
    lin: &MaybeQuantizedLinear,
    start: i32,
    end: i32,
) -> Result<MaybeQuantizedLinear, MlxError> {
    match lin {
        MaybeQuantizedLinear::Dense(l) => Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(
            l.weight.slice_axis(0, start, end)?,
            match &l.bias {
                Some(b) => Some(b.slice_axis(0, start, end)?),
                None => None,
            },
        ))),
        MaybeQuantizedLinear::Quantized(ql) => {
            Ok(MaybeQuantizedLinear::Quantized(
                QuantizedLinear::from_parts_with_global_scale(
                    ql.weight.slice_axis(0, start, end)?,
                    ql.scales.slice_axis(0, start, end)?,
                    match &ql.biases {
                        Some(bi) => Some(bi.slice_axis(0, start, end)?),
                        None => None,
                    },
                    match &ql.bias {
                        Some(b) => Some(b.slice_axis(0, start, end)?),
                        None => None,
                    },
                    ql.global_scale.clone(),
                    ql.group_size,
                    ql.bits,
                    ql.mode,
                ),
            ))
        }
        other => Err(MlxError::InvalidArg(format!(
            "row slicing not supported on carrier {:?}",
            std::mem::discriminant(other)
        ))),
    }
}

#[derive(Debug, Clone)]
enum SlidingProj {
    Fused {
        in_proj: MaybeQuantizedLinear,
        /// Pre-sliced views for looped passes (`loop_pass > 0`) where `xq`, `xk`, `xv` differ.
        q_view: Option<MaybeQuantizedLinear>,
        k_view: Option<MaybeQuantizedLinear>,
        v_view: Option<MaybeQuantizedLinear>,
        tail_view: Option<MaybeQuantizedLinear>,
    },
    Split {
        q_proj: MaybeQuantizedLinear,
        k_proj: MaybeQuantizedLinear,
        v_proj: MaybeQuantizedLinear,
        r_proj: MaybeQuantizedLinear,
        gate_proj: MaybeQuantizedLinear,
        sink_proj: MaybeQuantizedLinear,
    },
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
enum GlobalProj {
    Fused {
        q_proj: MaybeQuantizedLinear,
        k_proj: MaybeQuantizedLinear,
        v_proj: MaybeQuantizedLinear,
    },
    Split {
        q_proj: MaybeQuantizedLinear,
        r_proj: MaybeQuantizedLinear,
        gate_proj: MaybeQuantizedLinear,
        sink_proj: MaybeQuantizedLinear,
        k_proj: MaybeQuantizedLinear,
        k_conv_proj: MaybeQuantizedLinear,
        v_proj: MaybeQuantizedLinear,
        v_conv_proj: MaybeQuantizedLinear,
    },
}

#[derive(Debug, Clone)]
enum Inkling2AttnProj {
    Sliding {
        proj: SlidingProj,
        k_conv: MlxArray, // [dkv, K]
        v_conv: MlxArray, // [dkv, K]
    },
    Global {
        proj: GlobalProj,
        k_static: MlxArray, // [K, dkv], lag 0 = current
        v_static: MlxArray, // [K, dkv], lag 0 = current
    },
}

#[derive(Debug, Clone)]
struct Inkling2Attention {
    #[allow(dead_code)]
    sliding: bool,
    n_heads: i32,
    n_kv: i32,
    head_dim: i32,
    d_rel: i32,
    window: i32,
    scale: f32,
    log_floor: Option<usize>,
    log_alpha: f32,
    conv_k: i32,
    qk_clip: f32,
    r_clip: f32,
    sconv_scale: f32,
    dconv_scale: f32,
    proj: Inkling2AttnProj,
    o_proj: MaybeQuantizedLinear,
    q_scale: MlxArray,
    r_scale: MlxArray,
    rel_proj: MlxArray,
}

impl Inkling2Attention {
    fn is_affine8(&self) -> bool {
        let check = |l: &MaybeQuantizedLinear| matches!(
            l,
            MaybeQuantizedLinear::Quantized(ql) if ql.mode == QuantMode::Affine && ql.bits == 8
        );
        check(&self.o_proj)
    }

    fn log_tau(&self, prev_pos: usize, length: usize) -> Result<Option<MlxArray>, MlxError> {
        let Some(floor) = self.log_floor else {
            return Ok(None);
        };
        let floor_f = floor as f32;
        let mut vals = Vec::with_capacity(length);
        for i in 0..length {
            let pos = (prev_pos + i + 1) as f32;
            let ratio = (pos / floor_f).max(1.0);
            vals.push(1.0 + self.log_alpha * ratio.ln());
        }
        Ok(Some(MlxArray::from_slice_f32(&vals, &[1, length as i32])?))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        xq: &MlxArray,
        xk: Option<&MlxArray>,
        xv: Option<&MlxArray>,
        ks: &MlxArray,
        vs: &MlxArray,
        tau: Option<&MlxArray>,
        visit_cache: &mut Inkling2VisitCache,
        is_speculative_verify: bool,
    ) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
        let dq = self.n_heads * self.head_dim;
        let dkv = self.n_kv * self.head_dim;
        let dr = self.n_heads * self.d_rel;

        let (q, k, v_f32, r, gate, sink, k_xp, v_xp) = match &self.proj {
            Inkling2AttnProj::Sliding {
                proj,
                k_conv,
                v_conv,
            } => {
                let (q, k_raw, v_raw, r, gate, sink) = match proj {
                    SlidingProj::Fused {
                        in_proj,
                        q_view,
                        k_view,
                        v_view,
                        tail_view,
                    } => {
                        if let (Some(xk_in), Some(xv_in)) = (xk, xv) {
                            if let (Some(qv), Some(kv), Some(vv), Some(tv)) =
                                (q_view, k_view, v_view, tail_view)
                            {
                                let mut qt = MaybeQuantizedLinear::grouped_forward(&[qv, tv], xq)?;
                                let tail = qt.pop().unwrap();
                                let q = qt.pop().unwrap();
                                let k = kv.forward(xk_in)?;
                                let v = vv.forward(xv_in)?;
                                let r = tail.slice_axis(-1, 0, dr)?;
                                let gate = tail.slice_axis(-1, dr, dr + dq)?;
                                let sink = tail.slice_axis(-1, dr + dq, dr + dq + self.n_heads)?;
                                (q, k, v, r, gate, sink)
                            } else {
                                let pq = in_proj.forward(xq)?;
                                let pk = in_proj.forward(xk_in)?;
                                let pv = in_proj.forward(xv_in)?;
                                let q = pq.slice_axis(-1, 0, dq)?;
                                let k = pk.slice_axis(-1, dq, dq + dkv)?;
                                let v = pv.slice_axis(-1, dq + dkv, dq + 2 * dkv)?;
                                let r = pq.slice_axis(-1, dq + 2 * dkv, dq + 2 * dkv + dr)?;
                                let gate =
                                    pq.slice_axis(-1, dq + 2 * dkv + dr, 2 * dq + 2 * dkv + dr)?;
                                let sink = pq.slice_axis(
                                    -1,
                                    2 * dq + 2 * dkv + dr,
                                    2 * dq + 2 * dkv + dr + self.n_heads,
                                )?;
                                (q, k, v, r, gate, sink)
                            }
                        } else {
                            let all = in_proj.forward(xq)?;
                            let c0 = dq;
                            let c1 = c0 + dkv;
                            let c2 = c1 + dkv;
                            let c3 = c2 + dr;
                            let c4 = c3 + dq;
                            let c5 = c4 + self.n_heads;
                            (
                                all.slice_axis(-1, 0, c0)?,
                                all.slice_axis(-1, c0, c1)?,
                                all.slice_axis(-1, c1, c2)?,
                                all.slice_axis(-1, c2, c3)?,
                                all.slice_axis(-1, c3, c4)?,
                                all.slice_axis(-1, c4, c5)?,
                            )
                        }
                    }
                    SlidingProj::Split {
                        q_proj,
                        k_proj,
                        v_proj,
                        r_proj,
                        gate_proj,
                        sink_proj,
                    } => {
                        let xk_eff = xk.unwrap_or(xq);
                        let xv_eff = xv.unwrap_or(xq);
                        (
                            q_proj.forward(xq)?,
                            k_proj.forward(xk_eff)?,
                            v_proj.forward(xv_eff)?,
                            r_proj.forward(xq)?,
                            gate_proj.forward(xq)?,
                            sink_proj.forward(xq)?,
                        )
                    }
                };
                let (k, k_xp) =
                    model_kernels::inkling2_short_conv(&k_raw, k_conv, ks, None, self.sconv_scale, false)?;
                let (v_f32, v_xp) =
                    model_kernels::inkling2_short_conv(&v_raw, v_conv, vs, None, self.sconv_scale, true)?;
                (q, k, v_f32, r, gate, sink, k_xp, v_xp)
            }
            Inkling2AttnProj::Global {
                proj,
                k_static,
                v_static,
            } => {
                let xk_eff = xk.unwrap_or(xq);
                let xv_eff = xv.unwrap_or(xq);
                let (q, r, gate, sink, k_raw, k_dyn, v_raw, v_dyn) = match proj {
                    GlobalProj::Fused {
                        q_proj,
                        k_proj,
                        v_proj,
                    } => {
                        let qp = q_proj.forward(xq)?;
                        let kp = k_proj.forward(xk_eff)?;
                        let vp = v_proj.forward(xv_eff)?;
                        let c0 = dq;
                        let c1 = c0 + dr;
                        let c2 = c1 + dq;
                        let c3 = c2 + self.n_heads;
                        let dtaps = self.n_kv * self.conv_k;
                        (
                            qp.slice_axis(-1, 0, c0)?,
                            qp.slice_axis(-1, c0, c1)?,
                            qp.slice_axis(-1, c1, c2)?,
                            qp.slice_axis(-1, c2, c3)?,
                            kp.slice_axis(-1, 0, dkv)?,
                            kp.slice_axis(-1, dkv, dkv + dtaps)?,
                            vp.slice_axis(-1, 0, dkv)?,
                            vp.slice_axis(-1, dkv, dkv + dtaps)?,
                        )
                    }
                    GlobalProj::Split {
                        q_proj,
                        r_proj,
                        gate_proj,
                        sink_proj,
                        k_proj,
                        k_conv_proj,
                        v_proj,
                        v_conv_proj,
                    } => (
                        q_proj.forward(xq)?,
                        r_proj.forward(xq)?,
                        gate_proj.forward(xq)?,
                        sink_proj.forward(xq)?,
                        k_proj.forward(xk_eff)?,
                        k_conv_proj.forward(xk_eff)?,
                        v_proj.forward(xv_eff)?,
                        v_conv_proj.forward(xv_eff)?,
                    ),
                };
                let (k, k_xp) = model_kernels::inkling2_dynamic_conv(
                    &k_raw,
                    &k_dyn,
                    k_static,
                    ks,
                    self.n_kv,
                    self.dconv_scale,
                    false,
                )?;
                let (v_f32, v_xp) = model_kernels::inkling2_dynamic_conv(
                    &v_raw,
                    &v_dyn,
                    v_static,
                    vs,
                    self.n_kv,
                    self.dconv_scale,
                    true,
                )?;
                (q, k, v_f32, r, gate, sink, k_xp, v_xp)
            }
        };

        let (q_h, k_h, v_h, r_h) = model_kernels::inkling2_qkv_post(
            &q,
            &k,
            &v_f32,
            &r,
            &self.q_scale,
            &self.r_scale,
            tau,
            self.n_heads,
            self.n_kv,
            self.qk_clip,
            self.r_clip,
        )?;
        let rel = if self.rel_proj.dtype() == r_h.dtype() {
            r_h.matmul(&self.rel_proj)?
        } else {
            r_h.matmul(&self.rel_proj.astype(r_h.dtype())?)?
        }; // [B, L, Hq, rel_extent]
        let q_bhld = q_h.transpose_axes(&[0, 2, 1, 3])?;
        let k_bhld = k_h.transpose_axes(&[0, 2, 1, 3])?;
        let v_bhld = v_h.transpose_axes(&[0, 2, 1, 3])?;

        let (k_all, v_all) =
            visit_cache.update_and_fetch(&k_bhld, &v_bhld, is_speculative_verify)?;
        let attended = model_kernels::inkling2_banded_sink_attn(
            &q_bhld,
            &k_all,
            &v_all,
            &rel,
            &sink,
            self.scale,
            self.window,
        )?; // [B, Hq, L, D]
        let gated = model_kernels::inkling2_output_gate(&attended, &gate)?;
        let out = self.o_proj.forward(&gated)?;
        Ok((out, k_xp, v_xp))
    }
}

/// Stacked expert projection carrying optional NVFP4 `global_scale` (`[E]` F32) so BF16/F32
/// activations can apply `global_scale / 2688.0` strictly BEFORE `SiTU(4, 25)` softcap (and
/// FP16 activations pass `global_scale` into `gather_qmm` without double scaling).
#[derive(Debug, Clone)]
struct ExpertSwitchProj {
    linear: SwitchLinear,
    /// Per-expert `[E]` F32 amax (NVFP4 only; `None` for MXFP8, Affine, GGUF, Dense).
    nvfp4_global_scale: Option<MlxArray>,
    quant_mode: Option<QuantMode>,
    /// Zero-copy 1-expert `(weight_view1, scales_view1)` for NVFP4/MXFP8 flush-free dispatch.
    fp_views: Option<(MlxArray, MlxArray)>,
    /// `(num_experts, n_out, k_in, bits)` for `inkling2_fp_experts`.
    fp_meta: Option<(i32, i32, i32, i32)>,
}

impl ExpertSwitchProj {
    fn from_safetensors(loader: &SafetensorsLoader, prefix: &str) -> Result<Self, MlxError> {
        match loader.inspect_linear(prefix)? {
            rumlx_mlx::LinearWeightKind::Quantized {
                bits,
                group_size,
                mode,
                has_biases,
                has_global_scale,
                ..
            } => {
                let weight = loader.load_tensor(&format!("{prefix}.weight"))?;
                let scales = loader.load_tensor(&format!("{prefix}.scales"))?;
                let biases = if has_biases {
                    Some(loader.load_tensor(&format!("{prefix}.biases"))?)
                } else {
                    None
                };
                let gs = if mode == QuantMode::Nvfp4 && has_global_scale {
                    Some(
                        loader
                            .load_tensor(&format!("{prefix}.global_scale"))?
                            .astype(Dtype::Float32)?,
                    )
                } else {
                    None
                };
                // Keep `SwitchLinear` unscaled so we control exact pre-softcap NVFP4 scaling
                // for BF16/F32 vs in-kernel scaling for FP16 with zero double-scaling!
                let linear =
                    SwitchLinear::from_quantized(weight, scales, biases, group_size, bits, mode);
                Ok(Self {
                    linear,
                    nvfp4_global_scale: gs,
                    quant_mode: Some(mode),
                    fp_views: None,
                    fp_meta: None,
                })
            }
            _ => Ok(Self {
                linear: loader.load_switch_linear(prefix)?,
                nvfp4_global_scale: None,
                quant_mode: None,
                fp_views: None,
                fp_meta: None,
            }),
        }
    }

    fn attach_fp_views(&mut self) -> Result<(), MlxError> {
        if let SwitchLinear::Quantized {
            weight,
            scales,
            biases: None,
            group_size,
            bits,
            mode,
            ..
        } = &mut self.linear
        {
            let is_fp = (*mode == QuantMode::Nvfp4 && *bits == 4 && *group_size == 16)
                || (*mode == QuantMode::Mxfp8 && *bits == 8 && *group_size == 32);
            if is_fp && weight.ndim() == 3 && scales.ndim() == 3 && scales.dtype() == Dtype::UInt8
            {
                let w_c = weight.contiguous()?;
                let s_c = scales.contiguous()?;
                eval(&[&w_c, &s_c])?;
                let w_v1 = make_one_expert_view(&w_c)?;
                let s_v1 = make_one_expert_view(&s_c)?;
                let num_experts = w_c.dim(0);
                let n_out = w_c.dim(1);
                let k_in = s_c.dim(2) * *group_size;
                *weight = w_c;
                *scales = s_c;
                self.fp_views = Some((w_v1, s_v1));
                self.fp_meta = Some((num_experts, n_out, k_in, *bits));
            }
        }
        Ok(())
    }

    fn apply_raw(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        sorted_indices: bool,
    ) -> Result<(MlxArray, Option<&MlxArray>), MlxError> {
        // Float16 activations would overflow unscaled ~1e4 NVFP4 outputs, so pass `global_scale`
        // into native `gather_qmm_with_global_scale` and return `post_scale = None`.
        if self.quant_mode == Some(QuantMode::Nvfp4)
            && x.dtype() == Dtype::Float16
            && let Some(ref gs) = self.nvfp4_global_scale
            && let SwitchLinear::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
                mode,
                ..
            } = &self.linear
        {
            let y = ops::gather_qmm_with_global_scale(
                x,
                weight,
                scales,
                biases.as_ref(),
                None,
                Some(indices),
                true,
                Some(*group_size),
                Some(*bits),
                mode.as_str(),
                Some(gs),
                sorted_indices,
            )?;
            return Ok((y, None));
        }

        let y = self.linear.apply(x, indices, sorted_indices)?;
        Ok((y, self.nvfp4_global_scale.as_ref()))
    }
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
enum Inkling2ExpertBackend {
    Switch {
        w13: ExpertSwitchProj,
        w2: ExpertSwitchProj,
        is_interleaved: bool,
        gcap: f32,
        ucap: f32,
    },
    Trellis(TrellisExperts),
}

#[derive(Debug, Clone)]
struct Inkling2MoE {
    top_k: i32,
    route_scale: f32,
    router_weight: MlxArray, // [E, H] F32
    router_bias: MlxArray,   // [E] F32
    backend: Inkling2ExpertBackend,
}

impl Inkling2MoE {
    fn quant_mode(&self) -> Option<QuantMode> {
        match &self.backend {
            Inkling2ExpertBackend::Switch { w13, .. } => w13.quant_mode,
            Inkling2ExpertBackend::Trellis(_) => None,
        }
    }

    fn forward_inner(
        &self,
        x: &MlxArray,
        x_f32_flat: Option<&MlxArray>,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let b = x.dim(0);
        let l = x.dim(1);
        let h = x.dim(2);
        let n_tok = b * l;
        let flat = x.reshape(&[n_tok, h])?;
        let flat_f32_owned;
        let flat_f32 = match x_f32_flat {
            Some(f) => f,
            None => {
                flat_f32_owned = flat.astype(Dtype::Float32)?;
                &flat_f32_owned
            }
        };
        let logits = model_kernels::inkling2_router_gemv(flat_f32, &self.router_weight)?; // [N, E] F32
        let (inds, mut weights) =
            model_kernels::inkling2_route_topk(&logits, &self.router_bias, self.top_k, self.route_scale)?;

        let out_f32 = match &self.backend {
            Inkling2ExpertBackend::Trellis(trellis) => trellis
                .forward_weighted(&flat, &inds, &weights, None)?
                .astype(Dtype::Float32)?,
            Inkling2ExpertBackend::Switch {
                w13,
                w2,
                is_interleaved,
                gcap,
                ucap,
            } => {
                // `x_exp`: `[N, 1, 1, H]`, `inds`: `[N, K]`
                let x_exp = flat.reshape(&[n_tok, 1, 1, h])?;
                let (y13, gs13) = w13.apply_raw(&x_exp, &inds, false)?; // [N, K, 1, 2*I]
                let two_i = y13.dim(-1);
                let n_routes = n_tok * self.top_k;
                let y13_2d = y13.reshape(&[n_routes, two_i])?;
                let inds_flat = inds.reshape(&[n_routes])?;
                let act = model_kernels::inkling2_situ_interleaved(
                    &y13_2d,
                    gs13,
                    Some(&inds_flat),
                    *gcap,
                    *ucap,
                    *is_interleaved,
                )?; // [N*K, I]
                let inter = two_i / 2;
                let act_4d = act.reshape(&[n_tok, self.top_k, 1, inter])?;
                let (z_raw, gs2) = w2.apply_raw(&act_4d, &inds, false)?; // [N, K, 1, H]
                let z = z_raw.reshape(&[n_tok, self.top_k, h])?;
                if let Some(gs2_arr) = gs2 {
                    let s2 = ops::take_axis(gs2_arr, &inds_flat, 0)?
                        .reshape(&[n_tok, self.top_k])?
                        .mul(&MlxArray::from_f32(1.0 / NVFP4_DENOMINATOR))?;
                    weights = weights.mul(&s2)?;
                }
                z.astype(Dtype::Float32)?
                    .mul(&weights.reshape(&[n_tok, self.top_k, 1])?)?
                    .sum_axis(1, false)?
            }
        };
        Ok((out_f32.reshape(&[b, l, h])?, inds))
    }

    /// Fused MoE + post-MLP causal short conv + FP32 residual add:
    /// Uses `inkling2_fp_experts` (1-expert view + RB=4 grouped + fused SiTU) +
    /// `inkling2_moe_short_conv` on NVFP4/MXFP8 decode & verify (`n_routes <= 256`),
    /// falling back cleanly for GGUF, Trellis, FP32, or long prefill.
    #[allow(clippy::too_many_arguments)]
    fn forward_with_short_conv(
        &self,
        x: &MlxArray,
        x_f32_flat: Option<&MlxArray>,
        mlp_conv: &MlxArray,
        state: &MlxArray,
        residual_f32: &MlxArray,
        conv_scale: f32,
    ) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
        let b = x.dim(0);
        let l = x.dim(1);
        let h = x.dim(2);
        let n_tok = b * l;
        let n_routes = n_tok * self.top_k;

        if matches!(x.dtype(), Dtype::BFloat16 | Dtype::Float16)
            && n_routes > 0
            && n_routes <= 256
            && let Inkling2ExpertBackend::Switch {
                w13,
                w2,
                is_interleaved: true,
                gcap,
                ucap,
            } = &self.backend
            && let (Some((w13_v1, s13_v1)), Some((e13, n13, k13, b13))) =
                (&w13.fp_views, w13.fp_meta)
            && let (Some((w2_v1, s2_v1)), Some((e2, n2, k2, b2))) = (&w2.fp_views, w2.fp_meta)
            && n13 % 8 == 0
            && n2 % 4 == 0
            && e13 <= 512
        {
            let flat = x.reshape(&[n_tok, h])?;
            let flat_f32_owned;
            let flat_f32 = match x_f32_flat {
                Some(f) => f,
                None => {
                    flat_f32_owned = flat.astype(Dtype::Float32)?;
                    &flat_f32_owned
                }
            };
            let logits = model_kernels::inkling2_router_gemv(flat_f32, &self.router_weight)?;
            let (inds, weights) = model_kernels::inkling2_route_topk(
                &logits,
                &self.router_bias,
                self.top_k,
                self.route_scale,
            )?;
            let act = model_kernels::inkling2_fp_experts(
                &flat,
                w13_v1,
                s13_v1,
                w13.nvfp4_global_scale.as_ref(),
                &inds,
                e13,
                n13,
                k13,
                b13,
                self.top_k,
                true,
                false,
                *gcap,
                *ucap,
            )?;
            let z = model_kernels::inkling2_fp_experts(
                &act,
                w2_v1,
                s2_v1,
                w2.nvfp4_global_scale.as_ref(),
                &inds,
                e2,
                n2,
                k2,
                b2,
                1,
                false,
                true,
                0.0,
                0.0,
            )?;
            let (next_h, xp3) = model_kernels::inkling2_moe_short_conv(
                &z,
                &weights,
                None,
                None,
                mlp_conv,
                state,
                residual_f32,
                b,
                l,
                conv_scale,
            )?;
            return Ok((next_h, xp3, inds));
        }

        let (moe_f32, inds) = self.forward_inner(x, x_f32_flat)?;
        let moe_dt = moe_f32.astype(x.dtype())?;
        let (next_h, xp3) = model_kernels::inkling2_short_conv(
            &moe_dt,
            mlp_conv,
            state,
            Some(residual_f32),
            conv_scale,
            false,
        )?;
        Ok((next_h, xp3, inds))
    }
}

#[derive(Debug, Clone)]
struct LoopControllerWeights {
    message_query: MlxArray, // [4, H] F32
    down: MlxArray,          // [4, 2, H, r] F32
    gain_forget: MlxArray,   // [4, r, 2H] F32
    /// Pre-packed lossless BF16 `(down_t_pre [3,2,R,H], gf_t_pre [3,H,2,R],
    /// down_t_post [1,2,R,H], gf_t_post [1,H,2,R])` for fused `inkling2_loop_mix`.
    bf16_packed: Option<(MlxArray, MlxArray, MlxArray, MlxArray)>,
}

impl LoopControllerWeights {
    fn maybe_pack_bf16(&mut self) -> Result<(), MlxError> {
        let h = self.down.dim(2);
        let r = self.down.dim(3);
        if h <= 0 || h > 4096 || h % 4 != 0 || r <= 0 || r % 2 != 0 {
            return Ok(());
        }
        let d_bf = self.down.astype(Dtype::BFloat16)?;
        let gf_bf = self.gain_forget.astype(Dtype::BFloat16)?;
        let d_err = d_bf.astype(Dtype::Float32)?.sub(&self.down)?.abs()?.max_all()?;
        let gf_err = gf_bf
            .astype(Dtype::Float32)?
            .sub(&self.gain_forget)?
            .abs()?
            .max_all()?;
        eval(&[&d_err, &gf_err])?;
        if d_err.item_f32()? == 0.0 && gf_err.item_f32()? == 0.0 {
            let down_t = d_bf.transpose_axes(&[0, 1, 3, 2])?; // [4, 2, R, H]
            let gf_t = gf_bf.reshape(&[4, r, 2, h])?.transpose_axes(&[0, 3, 2, 1])?; // [4, H, 2, R]
            let d_pre = down_t.slice_axis(0, 0, 3)?.contiguous()?;
            let d_post = down_t.slice_axis(0, 3, 4)?.contiguous()?;
            let gf_pre = gf_t.slice_axis(0, 0, 3)?.contiguous()?;
            let gf_post = gf_t.slice_axis(0, 3, 4)?.contiguous()?;
            eval(&[&d_pre, &d_post, &gf_pre, &gf_post])?;
            self.bf16_packed = Some((d_pre, gf_pre, d_post, gf_post));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
enum LayerInputNorms {
    Sliding(RmsNorm),
    Global { q: RmsNorm, k: RmsNorm, v: RmsNorm },
}

#[derive(Debug, Clone)]
struct Inkling2Layer {
    layer_idx: usize,
    sliding: bool,
    is_boundary: bool,
    attn_res_scale: f32,
    attn_input_query: Option<MlxArray>, // [1 or 3, H] F32 (None for layer 0)
    mlp_input_query: MlxArray,          // [1, H] F32
    loop_ctrl: Option<LoopControllerWeights>,
    attn: Inkling2Attention,
    mlp: Inkling2MoE,
    attn_norms: LayerInputNorms,
    mlp_norm: RmsNorm,
    attn_conv: MlxArray, // [H, K]
    mlp_conv: MlxArray,  // [H, K]
    conv_scale: f32,
    conv_k: i32,
    /// Pre-cached FP32 norm weights `[1, H]` (sliding) or `[3, H]` (global) for fused kernels.
    attn_norm_w_f32: Option<MlxArray>,
    /// Pre-cached FP32 MLP norm weights `[1, H]`.
    mlp_norm_w_f32: Option<MlxArray>,
    rms_norm_eps: f32,
}

impl Inkling2Layer {
    fn prepare_runtime(&mut self, rms_norm_eps: f32) -> Result<Vec<MlxArray>, MlxError> {
        self.rms_norm_eps = rms_norm_eps;
        let mut to_eval: Vec<MlxArray> = Vec::new();
        let h = self.mlp_input_query.dim(1);

        let anw = match &self.attn_norms {
            LayerInputNorms::Sliding(n) => n.weight.astype(Dtype::Float32)?.reshape(&[1, h])?,
            LayerInputNorms::Global { q, k, v } => {
                let qw = q.weight.astype(Dtype::Float32)?.reshape(&[1, h])?;
                let kw = k.weight.astype(Dtype::Float32)?.reshape(&[1, h])?;
                let vw = v.weight.astype(Dtype::Float32)?.reshape(&[1, h])?;
                ops::concatenate(&[&qw, &kw, &vw], 0)?
            }
        };
        let mnw = self.mlp_norm.weight.astype(Dtype::Float32)?.reshape(&[1, h])?;
        to_eval.push(anw.clone());
        to_eval.push(mnw.clone());
        self.attn_norm_w_f32 = Some(anw);
        self.mlp_norm_w_f32 = Some(mnw);

        let target_dt = self.attn.q_scale.dtype();
        if self.attn.rel_proj.dtype() != target_dt {
            self.attn.rel_proj = self.attn.rel_proj.astype(target_dt)?;
        }
        to_eval.push(self.attn.rel_proj.clone());
        to_eval.push(self.mlp.router_weight.clone());
        to_eval.push(self.mlp.router_bias.clone());
        to_eval.push(self.mlp_input_query.clone());
        if let Some(ref q) = self.attn_input_query {
            to_eval.push(q.clone());
        }

        if let Some(ref mut ctrl) = self.loop_ctrl {
            ctrl.maybe_pack_bf16()?;
            to_eval.push(ctrl.message_query.clone());
        }
        if let Inkling2ExpertBackend::Switch { w13, w2, .. } = &mut self.mlp.backend {
            w13.attach_fp_views()?;
            w2.attach_fp_views()?;
            if let Some(ref gs) = w13.nvfp4_global_scale {
                to_eval.push(gs.clone());
            }
            if let Some(ref gs) = w2.nvfp4_global_scale {
                to_eval.push(gs.clone());
            }
        }
        Ok(to_eval)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        h: &MlxArray,
        blocks: &mut Vec<MlxArray>,
        visit_cache: &mut Inkling2VisitCache,
        bank: Option<&(Vec<MlxArray>, MlxArray)>,
        tau: Option<&MlxArray>,
        is_speculative_verify: bool,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let b = h.dim(0);
        let l = h.dim(1);
        let hidden = h.dim(2);
        let dt = h.dtype();
        let dkv = self.attn.n_kv * self.attn.head_dim;
        let k_minus_1 = self.conv_k - 1;
        let can_fused_ar = blocks.len() <= 6 && hidden <= 4096;

        let get_state = |slot: usize, width: i32| -> Result<MlxArray, MlxError> {
            match &visit_cache.conv_states[slot] {
                Some(s) => Ok(s.clone()),
                None => MlxArray::zeros(&[b, k_minus_1, width], Dtype::Float32),
            }
        };
        let s0 = get_state(0, dkv)?;
        let s1 = get_state(1, dkv)?;
        let s2 = get_state(2, hidden)?;
        let s3 = get_state(3, hidden)?;

        let messages = match (bank, &self.loop_ctrl) {
            (Some((bank_blocks, bank_partial)), Some(ctrl)) => {
                if bank_blocks.len() <= 6 && hidden <= 4096 {
                    let (msg, _, _) = model_kernels::inkling2_attn_res_fused(
                        bank_partial,
                        &ctrl.message_query,
                        None,
                        bank_blocks,
                        self.attn_res_scale,
                        UNIT_RMS_EPS,
                        self.rms_norm_eps,
                        Dtype::Float32,
                        false,
                        false,
                        true,
                    )?;
                    Some(msg)
                } else {
                    Some(attn_res_mix(
                        bank_blocks,
                        bank_partial,
                        &ctrl.message_query,
                        self.attn_res_scale,
                    )?)
                }
            }
            _ => None,
        };

        let mut h_f32_opt: Option<MlxArray> = None;
        let (xq, xk_opt, xv_opt, h_n_for_boundary) = if self.layer_idx > 0
            && can_fused_ar
            && let Some(ref anw) = self.attn_norm_w_f32
        {
            let q_arr = self.attn_input_query.as_ref().unwrap();
            if let (Some(msg), Some(ctrl)) = (&messages, &self.loop_ctrl) {
                let (attn_mixed, _, pn_opt) = model_kernels::inkling2_attn_res_fused(
                    h,
                    q_arr,
                    None,
                    blocks,
                    self.attn_res_scale,
                    UNIT_RMS_EPS,
                    self.rms_norm_eps,
                    Dtype::Float32,
                    false,
                    self.is_boundary,
                    false,
                )?;
                if let Some((ref d_pre, ref gf_pre, _, _)) = ctrl.bf16_packed {
                    let (out3, _) = model_kernels::inkling2_loop_mix(
                        &attn_mixed,
                        msg,
                        d_pre,
                        gf_pre,
                        anw,
                        0,
                        3,
                        UNIT_RMS_EPS,
                        self.rms_norm_eps,
                        dt,
                        false,
                    )?;
                    let xq = out3.slice_axis(0, 0, 1)?.reshape(&[b, l, hidden])?;
                    let xk = out3.slice_axis(0, 1, 2)?.reshape(&[b, l, hidden])?;
                    let xv = out3.slice_axis(0, 2, 3)?.reshape(&[b, l, hidden])?;
                    (xq, Some(xk), Some(xv), pn_opt)
                } else {
                    let (xq_f, xk_f, xv_f) = if self.sliding {
                        let m0 = attn_mixed.slice_axis(2, 0, 1)?.reshape(&[b, l, hidden])?;
                        (m0.clone(), m0.clone(), m0)
                    } else {
                        (
                            attn_mixed.slice_axis(2, 0, 1)?.reshape(&[b, l, hidden])?,
                            attn_mixed.slice_axis(2, 1, 2)?.reshape(&[b, l, hidden])?,
                            attn_mixed.slice_axis(2, 2, 3)?.reshape(&[b, l, hidden])?,
                        )
                    };
                    let x_stack = ops::stack(&[&xq_f, &xk_f, &xv_f], 0)?;
                    let m_stack = msg.slice_axis(2, 0, 3)?.transpose_axes(&[2, 0, 1, 3])?;
                    let d3 = ctrl.down.slice_axis(0, 0, 3)?;
                    let gf3 = ctrl.gain_forget.slice_axis(0, 0, 3)?;
                    let mixed3 = mix_loop_messages(&x_stack, &m_stack, &d3, &gf3)?;
                    let mxq = mixed3.slice_axis(0, 0, 1)?.reshape(&[b, l, hidden])?;
                    let mxk = mixed3.slice_axis(0, 1, 2)?.reshape(&[b, l, hidden])?;
                    let mxv = mixed3.slice_axis(0, 2, 3)?.reshape(&[b, l, hidden])?;
                    let (xq, xk, xv) = match &self.attn_norms {
                        LayerInputNorms::Sliding(norm) => (
                            norm.forward(&mxq)?.astype(dt)?,
                            norm.forward(&mxk)?.astype(dt)?,
                            norm.forward(&mxv)?.astype(dt)?,
                        ),
                        LayerInputNorms::Global { q, k, v } => (
                            q.forward(&mxq)?.astype(dt)?,
                            k.forward(&mxk)?.astype(dt)?,
                            v.forward(&mxv)?.astype(dt)?,
                        ),
                    };
                    (xq, Some(xk), Some(xv), pn_opt)
                }
            } else {
                let (out_q, _, pn_opt) = model_kernels::inkling2_attn_res_fused(
                    h,
                    q_arr,
                    Some(anw),
                    blocks,
                    self.attn_res_scale,
                    UNIT_RMS_EPS,
                    self.rms_norm_eps,
                    dt,
                    false,
                    self.is_boundary,
                    false,
                )?;
                if self.sliding {
                    (out_q.reshape(&[b, l, hidden])?, None, None, pn_opt)
                } else {
                    let xq = out_q.slice_axis(0, 0, 1)?.reshape(&[b, l, hidden])?;
                    let xk = out_q.slice_axis(0, 1, 2)?.reshape(&[b, l, hidden])?;
                    let xv = out_q.slice_axis(0, 2, 3)?.reshape(&[b, l, hidden])?;
                    (xq, Some(xk), Some(xv), pn_opt)
                }
            }
        } else {
            let h_f32 = h.astype(Dtype::Float32)?;
            let h_n = unit_rms_f32(&h_f32)?;
            let (xq_f32, xk_f32, xv_f32) = if self.layer_idx == 0 {
                (h_f32.clone(), h_f32.clone(), h_f32.clone())
            } else {
                let q_arr = self.attn_input_query.as_ref().unwrap();
                let mixed = attn_res_mix(blocks, &h_n, q_arr, self.attn_res_scale)?;
                if self.sliding {
                    let m0 = mixed.slice_axis(2, 0, 1)?.reshape(&[b, l, hidden])?;
                    (m0.clone(), m0.clone(), m0)
                } else {
                    (
                        mixed.slice_axis(2, 0, 1)?.reshape(&[b, l, hidden])?,
                        mixed.slice_axis(2, 1, 2)?.reshape(&[b, l, hidden])?,
                        mixed.slice_axis(2, 2, 3)?.reshape(&[b, l, hidden])?,
                    )
                }
            };
            h_f32_opt = Some(h_f32);
            let (xq_f32, xk_f32, xv_f32, has_distinct_kv) =
                if let (Some(msg), Some(ctrl)) = (&messages, &self.loop_ctrl) {
                    let x_stack = ops::stack(&[&xq_f32, &xk_f32, &xv_f32], 0)?;
                    let m_stack = msg.slice_axis(2, 0, 3)?.transpose_axes(&[2, 0, 1, 3])?;
                    let d3 = ctrl.down.slice_axis(0, 0, 3)?;
                    let gf3 = ctrl.gain_forget.slice_axis(0, 0, 3)?;
                    let mixed3 = mix_loop_messages(&x_stack, &m_stack, &d3, &gf3)?;
                    (
                        mixed3.slice_axis(0, 0, 1)?.reshape(&[b, l, hidden])?,
                        mixed3.slice_axis(0, 1, 2)?.reshape(&[b, l, hidden])?,
                        mixed3.slice_axis(0, 2, 3)?.reshape(&[b, l, hidden])?,
                        true,
                    )
                } else {
                    (xq_f32, xk_f32, xv_f32, !self.sliding)
                };
            let (xq, xk_opt, xv_opt) = match &self.attn_norms {
                LayerInputNorms::Sliding(norm) => {
                    let xq = norm.forward(&xq_f32)?.astype(dt)?;
                    if has_distinct_kv {
                        let xk = norm.forward(&xk_f32)?.astype(dt)?;
                        let xv = norm.forward(&xv_f32)?.astype(dt)?;
                        (xq, Some(xk), Some(xv))
                    } else {
                        (xq, None, None)
                    }
                }
                LayerInputNorms::Global { q, k, v } => (
                    q.forward(&xq_f32)?.astype(dt)?,
                    Some(k.forward(&xk_f32)?.astype(dt)?),
                    Some(v.forward(&xv_f32)?.astype(dt)?),
                ),
            };
            (xq, xk_opt, xv_opt, self.is_boundary.then_some(h_n))
        };

        let (a_out, xp0, xp1) = self.attn.forward(
            &xq,
            xk_opt.as_ref(),
            xv_opt.as_ref(),
            &s0,
            &s1,
            tau,
            visit_cache,
            is_speculative_verify,
        )?;

        // Block boundary: push unit-RMS partial sum BEFORE post-attention residual!
        if self.is_boundary {
            let h_n = match h_n_for_boundary {
                Some(pn) => pn,
                None => unit_rms_f32(h)?,
            };
            blocks.push(h_n);
        }

        let res_for_attn = if self.is_boundary {
            None
        } else if let Some(ref hf) = h_f32_opt {
            Some(hf.clone())
        } else {
            Some(h.astype(Dtype::Float32)?)
        };
        let (residual_f32, xp2) = model_kernels::inkling2_short_conv(
            &a_out,
            &self.attn_conv,
            &s2,
            res_for_attn.as_ref(),
            self.conv_scale,
            true,
        )?;

        let can_fused_mlp_ar = blocks.len() <= 6 && hidden <= 4096;
        let (mlp_in, mlp_in_f32) = if can_fused_mlp_ar
            && let Some(ref mnw) = self.mlp_norm_w_f32
        {
            if let (Some(msg), Some(ctrl)) = (&messages, &self.loop_ctrl) {
                let (mlp_mixed, _, _) = model_kernels::inkling2_attn_res_fused(
                    &residual_f32,
                    &self.mlp_input_query,
                    None,
                    blocks,
                    self.attn_res_scale,
                    UNIT_RMS_EPS,
                    self.rms_norm_eps,
                    Dtype::Float32,
                    false,
                    false,
                    false,
                )?;
                if let Some((_, _, ref d_post, ref gf_post)) = ctrl.bf16_packed {
                    let (m_out, m_f32) = model_kernels::inkling2_loop_mix(
                        &mlp_mixed,
                        msg,
                        d_post,
                        gf_post,
                        mnw,
                        3,
                        1,
                        UNIT_RMS_EPS,
                        self.rms_norm_eps,
                        dt,
                        true,
                    )?;
                    (
                        m_out.reshape(&[b, l, hidden])?,
                        m_f32.map(|a| a.reshape(&[b * l, hidden])).transpose()?,
                    )
                } else {
                    let y1 = mlp_mixed.slice_axis(2, 0, 1)?.reshape(&[1, b, l, hidden])?;
                    let m3 = msg.slice_axis(2, 3, 4)?.transpose_axes(&[2, 0, 1, 3])?;
                    let d1 = ctrl.down.slice_axis(0, 3, 4)?;
                    let gf1 = ctrl.gain_forget.slice_axis(0, 3, 4)?;
                    let mlp_y = mix_loop_messages(&y1, &m3, &d1, &gf1)?.reshape(&[b, l, hidden])?;
                    (self.mlp_norm.forward(&mlp_y)?.astype(dt)?, None)
                }
            } else {
                let (m_out, m_f32, _) = model_kernels::inkling2_attn_res_fused(
                    &residual_f32,
                    &self.mlp_input_query,
                    Some(mnw),
                    blocks,
                    self.attn_res_scale,
                    UNIT_RMS_EPS,
                    self.rms_norm_eps,
                    dt,
                    true,
                    false,
                    false,
                )?;
                (
                    m_out.reshape(&[b, l, hidden])?,
                    m_f32.map(|a| a.reshape(&[b * l, hidden])).transpose()?,
                )
            }
        } else {
            let mut mlp_y = attn_res_mix(
                blocks,
                &unit_rms_f32(&residual_f32)?,
                &self.mlp_input_query,
                self.attn_res_scale,
            )?
            .slice_axis(2, 0, 1)?
            .reshape(&[b, l, hidden])?;

            if let (Some(msg), Some(ctrl)) = (&messages, &self.loop_ctrl) {
                let y1 = mlp_y.reshape(&[1, b, l, hidden])?;
                let m3 = msg.slice_axis(2, 3, 4)?.transpose_axes(&[2, 0, 1, 3])?;
                let d1 = ctrl.down.slice_axis(0, 3, 4)?;
                let gf1 = ctrl.gain_forget.slice_axis(0, 3, 4)?;
                mlp_y = mix_loop_messages(&y1, &m3, &d1, &gf1)?.reshape(&[b, l, hidden])?;
            }
            (self.mlp_norm.forward(&mlp_y)?.astype(dt)?, None)
        };

        let (next_h, xp3, topk_inds) = self.mlp.forward_with_short_conv(
            &mlp_in,
            mlp_in_f32.as_ref(),
            &self.mlp_conv,
            &s3,
            &residual_f32,
            self.conv_scale,
        )?;

        let next_start = l;
        let next_end = l + k_minus_1;
        visit_cache.conv_states = [
            Some(xp0.slice_axis(1, next_start, next_end)?),
            Some(xp1.slice_axis(1, next_start, next_end)?),
            Some(xp2.slice_axis(1, next_start, next_end)?),
            Some(xp3.slice_axis(1, next_start, next_end)?),
        ];
        if is_speculative_verify {
            visit_cache.verify_xp = Some([xp0, xp1, xp2, xp3]);
        } else {
            visit_cache.verify_xp = None;
        }

        Ok((next_h, topk_inds))
    }
}

// ============================================================================
// 8. Complete `Inkling2Model` (`LlmModel: Send`)
// ============================================================================

pub struct Inkling2Model {
    pub model_id: String,
    pub config: Inkling2Config,
    schedule: Vec<(usize, usize)>,
    core_start: Option<usize>,
    embed: MaybeQuantizedEmbedding,
    embed_norm: RmsNorm,
    layers: Vec<Inkling2Layer>,
    final_input_query: MlxArray, // [1, H] F32
    final_attn_res_scale: f32,
    final_norm_w_f32: MlxArray,  // [1, H] F32
    final_norm_eps: f32,
    norm: RmsNorm,
    lm_head: MaybeQuantizedLinear,
    vocab_bias_f32: Option<MlxArray>,
    pub vision_tower: Option<Inkling2VisionTower>,
    pub dspark: Option<Inkling2DSparkDrafter>,
    graph_spec: ModelGraphSpec,
    graph_ids: Inkling2GraphNodeIds,
    chat_adapter: Arc<dyn ModelChatAdapter>,
}

impl Inkling2Model {
    pub fn num_visits(&self) -> usize {
        self.schedule.len()
    }

    pub fn layer_expert_quant_mode(&self, layer_idx: usize) -> Option<QuantMode> {
        self.layers.get(layer_idx).and_then(|l| l.mlp.quant_mode())
    }

    pub fn layer_attn_is_affine8(&self, layer_idx: usize) -> bool {
        self.layers
            .get(layer_idx)
            .is_some_and(|l| l.attn.is_affine8())
    }

    /// Loads `Inkling2Model` from either a Safetensors directory (e.g. `Inkling-2-Mini-Uncensored-MLX-oQ8`)
    /// or a GGUF file/directory (`inkling2` / `inkling2_loop`).
    pub fn load_from_path(
        model_id: impl Into<String>,
        path: &Path,
        language_only: bool,
        enable_dspark: bool,
    ) -> Result<Self, MlxError> {
        let is_gguf = (path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf")))
            || (path.is_dir() && !path.join("config.json").is_file() && GgufArchive::open(path).is_ok());
        if is_gguf {
            Self::load_from_gguf(model_id, path)
        } else {
            Self::load_from_safetensors(model_id, path, language_only, enable_dspark)
        }
    }

    pub fn load_from_safetensors(
        model_id: impl Into<String>,
        model_dir: &Path,
        language_only: bool,
        enable_dspark: bool,
    ) -> Result<Self, MlxError> {
        let model_id = model_id.into();
        let config = Inkling2Config::from_model_dir(model_dir)?;
        let tc = &config.text_config;
        let schedule = tc.layer_schedule()?;
        let core_start = tc.loop_config.as_ref().map(|lp| lp.core_start);
        let loader = SafetensorsLoader::open(model_dir)?;

        let embed = loader.load_embedding("model.embed")?;
        let embed_norm = RmsNorm::from_weight(
            loader.load_tensor("model.embed_norm.weight")?,
            RmsNormConfig::standard(tc.rms_norm_eps),
        )?;
        let final_input_query = loader
            .load_tensor("model.final_input.query")?
            .reshape(&[1, tc.hidden_size as i32])?
            .astype(Dtype::Float32)?;
        let norm = RmsNorm::from_weight(
            loader.load_tensor("model.norm.weight")?,
            RmsNormConfig::standard(tc.rms_norm_eps),
        )?;
        let lm_head = loader.load_linear("lm_head")?;

        let attn_res_scale = (tc.hidden_size as f32).powf(-0.5);
        let conv_k = tc.sconv_kernel_size as i32;
        let sconv_scale = 1.0 / ((tc.sconv_kernel_size + 1) as f32).sqrt();
        let dconv_scale = 1.0 / ((2 * tc.sconv_kernel_size + 1) as f32).sqrt();

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for i in 0..tc.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let sliding = tc.is_sliding(i);
            let is_boundary = i % tc.n_layers_per_attn_res_block == 0;
            let n_heads = (if sliding { tc.swa_heads() } else { tc.num_attention_heads }) as i32;
            let n_kv = (if sliding { tc.swa_kv_heads() } else { tc.num_key_value_heads }) as i32;
            let head_dim = (if sliding { tc.swa_head_dim() } else { tc.head_dim }) as i32;
            let dq = n_heads * head_dim;
            let dkv = n_kv * head_dim;
            let dr = n_heads * tc.d_rel as i32;

            let attn_input_query = if i > 0 {
                let q = loader
                    .load_tensor(&format!("{p}.attn_input.query"))?
                    .reshape(&[if sliding { 1 } else { 3 }, tc.hidden_size as i32])?
                    .astype(Dtype::Float32)?;
                Some(q)
            } else {
                None
            };
            let mlp_input_query = loader
                .load_tensor(&format!("{p}.mlp_input.query"))?
                .reshape(&[1, tc.hidden_size as i32])?
                .astype(Dtype::Float32)?;

            let loop_ctrl = if tc.is_loop_layer(i) {
                Some(LoopControllerWeights {
                    message_query: loader
                        .load_tensor(&format!("{p}.loop_message.query"))?
                        .reshape(&[4, tc.hidden_size as i32])?
                        .astype(Dtype::Float32)?,
                    down: loader
                        .load_tensor(&format!("{p}.loop_down"))?
                        .astype(Dtype::Float32)?,
                    gain_forget: loader
                        .load_tensor(&format!("{p}.loop_gain_forget"))?
                        .astype(Dtype::Float32)?,
                    bf16_packed: None,
                })
            } else {
                None
            };

            let (attn_proj, attn_norms) = if sliding {
                let in_proj = loader.load_linear(&format!("{p}.attn.in_proj"))?;
                let (q_view, k_view, v_view, tail_view) = if tc.is_loop_layer(i) {
                    let c0 = dq;
                    let c1 = c0 + dkv;
                    let c2 = c1 + dkv;
                    let total = in_proj.out_features();
                    (
                        slice_linear_rows(&in_proj, 0, c0).ok(),
                        slice_linear_rows(&in_proj, c0, c1).ok(),
                        slice_linear_rows(&in_proj, c1, c2).ok(),
                        slice_linear_rows(&in_proj, c2, total).ok(),
                    )
                } else {
                    (None, None, None, None)
                };
                let k_conv = loader
                    .load_tensor(&format!("{p}.attn.k_conv"))?
                    .reshape(&[dkv, conv_k])?;
                let v_conv = loader
                    .load_tensor(&format!("{p}.attn.v_conv"))?
                    .reshape(&[dkv, conv_k])?;
                let norm = RmsNorm::from_weight(
                    loader.load_tensor(&format!("{p}.attn_norm.weight"))?,
                    RmsNormConfig::standard(tc.rms_norm_eps),
                )?;
                (
                    Inkling2AttnProj::Sliding {
                        proj: SlidingProj::Fused {
                            in_proj,
                            q_view,
                            k_view,
                            v_view,
                            tail_view,
                        },
                        k_conv,
                        v_conv,
                    },
                    LayerInputNorms::Sliding(norm),
                )
            } else {
                let q_proj = loader.load_linear(&format!("{p}.attn.q_proj"))?;
                let k_proj = loader.load_linear(&format!("{p}.attn.k_proj"))?;
                let v_proj = loader.load_linear(&format!("{p}.attn.v_proj"))?;
                let k_static = loader
                    .load_tensor(&format!("{p}.attn.k_static"))?
                    .reshape(&[conv_k, dkv])?;
                let v_static = loader
                    .load_tensor(&format!("{p}.attn.v_static"))?
                    .reshape(&[conv_k, dkv])?;
                let qn = RmsNorm::from_weight(
                    loader.load_tensor(&format!("{p}.q_input_norm.weight"))?,
                    RmsNormConfig::standard(tc.rms_norm_eps),
                )?;
                let kn = RmsNorm::from_weight(
                    loader.load_tensor(&format!("{p}.k_input_norm.weight"))?,
                    RmsNormConfig::standard(tc.rms_norm_eps),
                )?;
                let vn = RmsNorm::from_weight(
                    loader.load_tensor(&format!("{p}.v_input_norm.weight"))?,
                    RmsNormConfig::standard(tc.rms_norm_eps),
                )?;
                (
                    Inkling2AttnProj::Global {
                        proj: GlobalProj::Fused {
                            q_proj,
                            k_proj,
                            v_proj,
                        },
                        k_static,
                        v_static,
                    },
                    LayerInputNorms::Global {
                        q: qn,
                        k: kn,
                        v: vn,
                    },
                )
            };

            let o_proj = loader.load_linear(&format!("{p}.attn.o_proj"))?;
            let q_scale = loader
                .load_tensor(&format!("{p}.attn.q_scale"))?
                .reshape(&[n_heads, head_dim])?;
            let r_scale = loader
                .load_tensor(&format!("{p}.attn.r_scale"))?
                .reshape(&[n_heads, tc.d_rel as i32])?;
            let rel_proj = loader
                .load_tensor(&format!("{p}.attn.rel_proj"))?
                .reshape(&[tc.d_rel as i32, tc.rel_extent as i32])?;
            let _ = dr;

            let attn = Inkling2Attention {
                sliding,
                n_heads,
                n_kv,
                head_dim,
                d_rel: tc.d_rel as i32,
                window: if sliding { tc.sliding_window_size as i32 } else { 0 },
                scale: (head_dim as f32).powf(-0.5),
                log_floor: if sliding { None } else { tc.log_scaling_n_floor },
                log_alpha: tc.log_scaling_alpha,
                conv_k,
                qk_clip: tc.qk_l2_clip_threshold,
                r_clip: tc.rel_l2_clip_threshold,
                sconv_scale,
                dconv_scale,
                proj: attn_proj,
                o_proj,
                q_scale,
                r_scale,
                rel_proj,
            };

            let router_weight = loader
                .load_tensor(&format!("{p}.mlp.router_weight"))?
                .astype(Dtype::Float32)?;
            let router_bias = loader
                .load_tensor(&format!("{p}.mlp.router_bias"))?
                .astype(Dtype::Float32)?;
            let exp_prefix = format!("{p}.mlp.experts");
            let backend = if loader.has_trellis_experts(&exp_prefix) {
                let te = loader.load_trellis_experts(
                    &exp_prefix,
                    TrellisActivation::SiTU {
                        beta: tc.mlp_gate_softcap,
                        linear_beta: tc.mlp_up_softcap,
                    },
                )?;
                Inkling2ExpertBackend::Trellis(te)
            } else {
                let w13 = ExpertSwitchProj::from_safetensors(&loader, &format!("{exp_prefix}.w13"))?;
                let w2 = ExpertSwitchProj::from_safetensors(&loader, &format!("{exp_prefix}.w2"))?;
                Inkling2ExpertBackend::Switch {
                    w13,
                    w2,
                    is_interleaved: true,
                    gcap: tc.mlp_gate_softcap,
                    ucap: tc.mlp_up_softcap,
                }
            };
            let mlp = Inkling2MoE {
                top_k: tc.num_experts_per_tok as i32,
                route_scale: tc.route_scale,
                router_weight,
                router_bias,
                backend,
            };

            let mlp_norm = RmsNorm::from_weight(
                loader.load_tensor(&format!("{p}.mlp_norm.weight"))?,
                RmsNormConfig::standard(tc.rms_norm_eps),
            )?;
            let attn_conv = loader
                .load_tensor(&format!("{p}.attn_conv"))?
                .reshape(&[tc.hidden_size as i32, conv_k])?;
            let mlp_conv = loader
                .load_tensor(&format!("{p}.mlp_conv"))?
                .reshape(&[tc.hidden_size as i32, conv_k])?;

            layers.push(Inkling2Layer {
                layer_idx: i,
                sliding,
                is_boundary,
                attn_res_scale,
                attn_input_query,
                mlp_input_query,
                loop_ctrl,
                attn,
                mlp,
                attn_norms,
                mlp_norm,
                attn_conv,
                mlp_conv,
                conv_scale: sconv_scale,
                conv_k,
                attn_norm_w_f32: None,
                mlp_norm_w_f32: None,
                rms_norm_eps: tc.rms_norm_eps,
            });
        }

        let vision_tower = if !language_only
            && let Some(ref vc) = config.vision_config
            && loader.contains("vision_tower.proj_out.weight")
        {
            Some(Inkling2VisionTower::load_from_safetensors(&loader, vc.clone())?)
        } else {
            None
        };

        let mtp_path = model_dir.join(DSPARK_WEIGHTS_FILENAME);
        let dspark = if enable_dspark
            && mtp_path.is_file()
            && let Some(dcfg) = config.dspark_config()
        {
            Some(Inkling2DSparkDrafter::load_from_file(
                &mtp_path,
                dcfg,
                embed.clone(),
                embed_norm.clone(),
                lm_head.clone(),
                true,
            )?)
        } else {
            None
        };

        loader.advise_dontneed();
        Self::finish_init(
            model_id,
            config,
            schedule,
            core_start,
            embed,
            embed_norm,
            layers,
            final_input_query,
            norm,
            lm_head,
            vision_tower,
            dspark,
        )
    }

    /// Loads `Inkling2Model` from a GGUF v2/v3 bundle (`inkling2` Unsloth or `inkling2_loop`
    /// converter architecture) matching `3rd/splash/runtime/model/Inkling2LoopGguf.cpp`.
    pub fn load_from_gguf(model_id: impl Into<String>, path: &Path) -> Result<Self, MlxError> {
        let model_id = model_id.into();
        let archive = GgufArchive::open(path)?;
        let idx = archive.index();
        let arch = idx
            .architecture()
            .ok_or_else(|| MlxError::InvalidArg("GGUF missing general.architecture".into()))?
            .to_string();
        if arch != "inkling2" && arch != "inkling2_loop" {
            return Err(MlxError::InvalidArg(format!(
                "expected GGUF architecture inkling2/inkling2_loop, got `{arch}`"
            )));
        }

        let get_u = |k: &str, default: usize| -> usize {
            idx.get_u64(k).map(|v| v as usize).unwrap_or(default)
        };
        let get_f = |k: &str, default: f32| -> f32 {
            idx.get_f64(k).map(|v| v as f32).unwrap_or(default)
        };
        let p = &arch;
        let per_app = arch == "inkling2";

        let core_start = get_u(
            &format!("{p}.{}", if per_app { "loop.core_start" } else { "loop.start" }),
            6,
        );
        let core_end = get_u(
            &format!("{p}.{}", if per_app { "loop.core_end" } else { "loop.end" }),
            18,
        );
        let num_passes = get_u(
            &format!("{p}.{}", if per_app { "num_loops" } else { "loop.count" }),
            3,
        );
        let gate_rank = get_u(&format!("{p}.loop.gate_rank"), 64);
        let raw_blocks = get_u(&format!("{p}.block_count"), 24);
        let num_weight_layers = if per_app && num_passes > 1 && core_end > core_start {
            raw_blocks.saturating_sub((num_passes - 1) * (core_end - core_start))
        } else {
            raw_blocks
        };

        let hidden_size = get_u(&format!("{p}.embedding_length"), 2304);
        let vocab_size = get_u(&format!("{p}.vocab_size"), 201_024);
        let unpadded_vocab_size = get_u(&format!("{p}.vocab_size_unpadded"), vocab_size);
        let head_dim = get_u(&format!("{p}.attention.key_length"), 128);
        let n_heads = idx
            .get_u64_array(&format!("{p}.attention.head_count"))
            .and_then(|v| v.first().copied())
            .map(|v| v as usize)
            .unwrap_or_else(|| get_u(&format!("{p}.attention.head_count"), 24));
        let n_kv = idx
            .get_u64_array(&format!("{p}.attention.head_count_kv"))
            .and_then(|v| v.first().copied())
            .map(|v| v as usize)
            .unwrap_or_else(|| get_u(&format!("{p}.attention.head_count_kv"), 8));
        let sliding_window_size = get_u(&format!("{p}.attention.sliding_window"), 1024);
        let d_rel = get_u(&format!("{p}.attention.relative_length"), 16);
        let rel_extent = get_u(&format!("{p}.attention.relative_extent"), 1024);
        let rel_clip = get_f(&format!("{p}.attention.relative_clip"), 8.0);
        let qk_clip = get_f(&format!("{p}.attention.qk_clip"), 22.627_417);
        let log_floor = idx
            .get_u64(&format!("{p}.attention.log_scale_floor"))
            .map(|v| v as usize)
            .filter(|&v| v > 0);
        let log_alpha = get_f(&format!("{p}.attention.log_scale_alpha"), 0.1);
        let rms_eps = get_f(&format!("{p}.attention.layer_norm_rms_epsilon"), 1e-6);
        let sconv_k = get_u(&format!("{p}.shortconv.l_cache"), 4);
        let block_period = get_u(&format!("{p}.attn_res.block_size"), 6);
        let gcap = get_f(&format!("{p}.activation.situ_beta"), 4.0);
        let ucap = get_f(&format!("{p}.activation.situ_linear_beta"), 25.0);
        let final_softcap = get_f(&format!("{p}.final_logit_softcapping"), 30.0);
        let n_experts = get_u(&format!("{p}.expert_count"), 128);
        let top_k = get_u(&format!("{p}.expert_used_count"), 8);
        let inter_size = get_u(&format!("{p}.expert_feed_forward_length"), 1152);
        let route_scale = get_f(&format!("{p}.expert_weights_scale"), 8.0);
        let max_ctx = get_u(&format!("{p}.context_length"), 1_048_576);

        let local_layer_ids = match idx.kv(&format!("{p}.attention.sliding_window_pattern")) {
            Some(GgufValue::Array(items)) => {
                let flags: Vec<bool> = items
                    .iter()
                    .map(|v| v.as_bool().unwrap_or(false))
                    .collect();
                Some(
                    (0..num_weight_layers)
                        .filter(|&i| flags.get(i).copied().unwrap_or((i + 1) % block_period != 0))
                        .collect::<Vec<_>>(),
                )
            }
            _ => None,
        };

        let loop_config = if core_end > core_start && num_passes >= 1 {
            Some(Inkling2LoopConfig {
                core_start,
                core_end,
                num_passes,
                gate_rank,
                is_varloop: false,
            })
        } else {
            None
        };

        let tc = Inkling2TextConfig {
            hidden_size,
            num_hidden_layers: num_weight_layers,
            vocab_size,
            unpadded_vocab_size,
            model_max_length: max_ctx,
            num_attention_heads: n_heads,
            num_key_value_heads: n_kv,
            head_dim,
            swa_num_attention_heads: Some(n_heads),
            swa_num_key_value_heads: Some(n_kv),
            swa_head_dim: Some(head_dim),
            sliding_window_size,
            d_rel,
            rel_extent,
            log_scaling_n_floor: log_floor,
            log_scaling_alpha: log_alpha,
            rms_norm_eps: rms_eps,
            qk_l2_clip_threshold: qk_clip,
            rel_l2_clip_threshold: rel_clip,
            local_layer_ids,
            layer_types: None,
            sconv_kernel_size: sconv_k,
            n_layers_per_attn_res_block: block_period,
            n_routed_experts: n_experts,
            num_experts_per_tok: top_k,
            intermediate_size: inter_size,
            mlp_gate_softcap: gcap,
            mlp_up_softcap: ucap,
            route_scale,
            final_logit_softcapping: final_softcap,
            loop_config,
        };
        let schedule = tc.layer_schedule()?;
        let km = Inkling2GgufKeyMap::for_architecture(&arch, num_weight_layers, core_start, core_end);

        let load_gguf_lin = |name: &str| -> Result<MaybeQuantizedLinear, MlxError> {
            let info = archive.index().tensor(name).ok_or_else(|| {
                MlxError::InvalidArg(format!("missing GGUF tensor `{name}`"))
            })?;
            let in_feat = info.dims[0] as usize;
            let out_feat = info.dims.get(1).copied().unwrap_or(1) as usize;
            if in_feat.is_multiple_of(32) && out_feat >= 1 && !matches!(info.ggml_type, GgmlType::F32) {
                Ok(MaybeQuantizedLinear::Gguf(archive.load_mdgg_linear(name)?))
            } else {
                let w = archive.load_native_float(name)?;
                Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(w, None)))
            }
        };

        let embed = MaybeQuantizedEmbedding::Gguf(
            GgufEmbedding::from_raw_table(archive.load_raw_embed_rows(km.global_embed_key())?)
                .with_dtype(Dtype::BFloat16),
        );
        let embed_norm = RmsNorm::from_weight(
            archive.load_native_float(km.global_embed_norm_key())?,
            RmsNormConfig::standard(rms_eps),
        )?;
        let final_input_query = archive
            .load_native_float(km.global_output_res_query_key())?
            .reshape(&[1, hidden_size as i32])?
            .astype(Dtype::Float32)?;
        let norm = RmsNorm::from_weight(
            archive.load_native_float(km.global_output_norm_key())?,
            RmsNormConfig::standard(rms_eps),
        )?;
        let lm_head = load_gguf_lin(km.global_lm_head_key())?;

        // Global Unsloth loop message query tables (if `per_application`)
        let global_res_q = if km.per_application && archive.index().tensor("loop_res_query.weight").is_some() {
            Some(archive.load_native_float("loop_res_query.weight")?.astype(Dtype::Float32)?)
        } else {
            None
        };
        let global_kv_res_q =
            if km.per_application && archive.index().tensor("loop_kv_res_query.weight").is_some() {
                Some(
                    archive
                        .load_native_float("loop_kv_res_query.weight")?
                        .astype(Dtype::Float32)?,
                )
            } else {
                None
            };

        let attn_res_scale = (hidden_size as f32).powf(-0.5);
        let conv_k_i = sconv_k as i32;
        let sconv_scale = 1.0 / ((sconv_k + 1) as f32).sqrt();
        let dconv_scale = 1.0 / ((2 * sconv_k + 1) as f32).sqrt();

        let mut layers = Vec::with_capacity(num_weight_layers);
        for i in 0..num_weight_layers {
            let lp = format!("blk.{i}");
            let sliding = tc.is_sliding(i);
            let is_boundary = i % block_period == 0;
            let dkv = (n_kv * head_dim) as i32;

            let attn_input_query = if i > 0 {
                Some(
                    archive
                        .load_native_float(&format!("{lp}.attn_res_query.weight"))?
                        .reshape(&[if sliding { 1 } else { 3 }, hidden_size as i32])?
                        .astype(Dtype::Float32)?,
                )
            } else {
                None
            };
            let mlp_input_query = archive
                .load_native_float(&format!("{lp}.ffn_res_query.weight"))?
                .reshape(&[1, hidden_size as i32])?
                .astype(Dtype::Float32)?;

            let loop_ctrl = if tc.is_loop_layer(i) {
                let mq = if km.per_application {
                    let q_idx = (2 * (i - core_start)) as i32;
                    let rq = global_res_q.as_ref().ok_or_else(|| {
                        MlxError::InvalidArg("Unsloth GGUF missing loop_res_query.weight".into())
                    })?;
                    let kvq = global_kv_res_q.as_ref().ok_or_else(|| {
                        MlxError::InvalidArg(
                            "Unsloth GGUF missing loop_kv_res_query.weight".into(),
                        )
                    })?;
                    let r0 = rq.slice_axis(0, q_idx, q_idx + 1)?;
                    let r1 = kvq.slice_axis(0, q_idx, q_idx + 1)?;
                    let r2 = kvq.slice_axis(0, q_idx + 1, q_idx + 2)?;
                    let r3 = rq.slice_axis(0, q_idx + 1, q_idx + 2)?;
                    ops::concatenate(&[&r0, &r1, &r2, &r3], 0)?
                } else {
                    archive
                        .load_native_float(&format!("{lp}.loop_msg_query.weight"))?
                        .reshape(&[4, hidden_size as i32])?
                        .astype(Dtype::Float32)?
                };
                let mut downs = Vec::with_capacity(4);
                let mut gfs = Vec::with_capacity(4);
                for g in 0..4 {
                    // GGUF stores down `[r, 2*H]`, forget `[H, r]`, gain `[H, r]`
                    let d = archive
                        .load_native_float(&km.loop_gate_down_key(i, g))?
                        .astype(Dtype::Float32)?
                        .reshape(&[gate_rank as i32, 2, hidden_size as i32])?
                        .transpose_axes(&[1, 2, 0])?; // [2, H, r]
                    let gain = archive
                        .load_native_float(&km.loop_gate_gain_key(i, g))?
                        .astype(Dtype::Float32)?
                        .reshape(&[hidden_size as i32, gate_rank as i32])?
                        .transpose()?; // [r, H]
                    let forget = archive
                        .load_native_float(&km.loop_gate_forget_key(i, g))?
                        .astype(Dtype::Float32)?
                        .reshape(&[hidden_size as i32, gate_rank as i32])?
                        .transpose()?; // [r, H]
                    downs.push(d);
                    gfs.push(ops::concatenate(&[&gain, &forget], 1)?); // [r, 2H]
                }
                let d_refs: Vec<&MlxArray> = downs.iter().collect();
                let g_refs: Vec<&MlxArray> = gfs.iter().collect();
                Some(LoopControllerWeights {
                    message_query: mq,
                    down: ops::stack(&d_refs, 0)?,
                    gain_forget: ops::stack(&g_refs, 0)?,
                    bf16_packed: None,
                })
            } else {
                None
            };

            let q_proj = load_gguf_lin(&format!("{lp}.attn_q.weight"))?;
            let r_proj = load_gguf_lin(&format!("{lp}.attn_rel.weight"))?;
            let gate_proj = load_gguf_lin(&format!("{lp}.attn_gate.weight"))?;
            let sink_proj = load_gguf_lin(&format!("{lp}.attn_sink_proj.weight"))?;
            let k_proj = load_gguf_lin(&format!("{lp}.attn_k.weight"))?;
            let v_proj = load_gguf_lin(&format!("{lp}.attn_v.weight"))?;

            let (attn_proj, attn_norms) = if sliding {
                let k_conv = archive
                    .load_native_float(&format!("{lp}.attn_k_conv.weight"))?
                    .reshape(&[dkv, conv_k_i])?;
                let v_conv = archive
                    .load_native_float(&format!("{lp}.attn_v_conv.weight"))?
                    .reshape(&[dkv, conv_k_i])?;
                let norm = RmsNorm::from_weight(
                    archive.load_native_float(&format!("{lp}.attn_norm.weight"))?,
                    RmsNormConfig::standard(rms_eps),
                )?;
                (
                    Inkling2AttnProj::Sliding {
                        proj: SlidingProj::Split {
                            q_proj,
                            k_proj,
                            v_proj,
                            r_proj,
                            gate_proj,
                            sink_proj,
                        },
                        k_conv,
                        v_conv,
                    },
                    LayerInputNorms::Sliding(norm),
                )
            } else {
                let k_conv_proj = load_gguf_lin(&km.layer_k_conv_proj_key(i))?;
                let v_conv_proj = load_gguf_lin(&km.layer_v_conv_proj_key(i))?;
                // GGUF stores full-layer static conv taps `[dkv, K]` oldest-first ->
                // transpose to `[K, dkv]` and reverse lag axis so lag 0 = current!
                let rev_idx: Vec<i32> = (0..conv_k_i).rev().collect();
                let rev_arr = MlxArray::from_slice_i32(&rev_idx, &[conv_k_i])?;
                let k_static = ops::take_axis(
                    &archive
                        .load_native_float(&format!("{lp}.attn_k_conv.weight"))?
                        .reshape(&[dkv, conv_k_i])?
                        .transpose()?,
                    &rev_arr,
                    0,
                )?;
                let v_static = ops::take_axis(
                    &archive
                        .load_native_float(&format!("{lp}.attn_v_conv.weight"))?
                        .reshape(&[dkv, conv_k_i])?
                        .transpose()?,
                    &rev_arr,
                    0,
                )?;
                let qn = RmsNorm::from_weight(
                    archive.load_native_float(&format!("{lp}.attn_q_inp_norm.weight"))?,
                    RmsNormConfig::standard(rms_eps),
                )?;
                let kn = RmsNorm::from_weight(
                    archive.load_native_float(&format!("{lp}.attn_k_inp_norm.weight"))?,
                    RmsNormConfig::standard(rms_eps),
                )?;
                let vn = RmsNorm::from_weight(
                    archive.load_native_float(&format!("{lp}.attn_v_inp_norm.weight"))?,
                    RmsNormConfig::standard(rms_eps),
                )?;
                (
                    Inkling2AttnProj::Global {
                        proj: GlobalProj::Split {
                            q_proj,
                            r_proj,
                            gate_proj,
                            sink_proj,
                            k_proj,
                            k_conv_proj,
                            v_proj,
                            v_conv_proj,
                        },
                        k_static,
                        v_static,
                    },
                    LayerInputNorms::Global {
                        q: qn,
                        k: kn,
                        v: vn,
                    },
                )
            };

            let o_proj = load_gguf_lin(&format!("{lp}.attn_output.weight"))?;
            let q_scale = archive
                .load_native_float(&format!("{lp}.attn_q_clip.weight"))?
                .reshape(&[n_heads as i32, head_dim as i32])?;
            let r_scale = archive
                .load_native_float(&format!("{lp}.attn_rel_clip.weight"))?
                .reshape(&[n_heads as i32, d_rel as i32])?;
            // GGUF stores `attn_rel_bias.weight` transposed `[rel_extent, d_rel]` -> `[d_rel, rel_extent]`
            let rel_raw = archive.load_native_float(&km.layer_rel_bias_key(i))?;
            let rel_proj = if rel_raw.shape() == vec![rel_extent as i32, d_rel as i32] {
                rel_raw.transpose()?
            } else {
                rel_raw.reshape(&[d_rel as i32, rel_extent as i32])?
            };

            let attn = Inkling2Attention {
                sliding,
                n_heads: n_heads as i32,
                n_kv: n_kv as i32,
                head_dim: head_dim as i32,
                d_rel: d_rel as i32,
                window: if sliding { sliding_window_size as i32 } else { 0 },
                scale: (head_dim as f32).powf(-0.5),
                log_floor: if sliding { None } else { log_floor },
                log_alpha,
                conv_k: conv_k_i,
                qk_clip,
                r_clip: rel_clip,
                sconv_scale,
                dconv_scale,
                proj: attn_proj,
                o_proj,
                q_scale,
                r_scale,
                rel_proj,
            };

            let router_weight = archive
                .load_native_float(&format!("{lp}.ffn_gate_inp.weight"))?
                .reshape(&[n_experts as i32, hidden_size as i32])?
                .astype(Dtype::Float32)?;
            let router_bias = archive
                .load_native_float(&km.layer_router_bias_key(i))?
                .reshape(&[n_experts as i32])?
                .astype(Dtype::Float32)?;

            let load_gguf_exp = |name: &str| -> Result<ExpertSwitchProj, MlxError> {
                let info = archive.index().tensor(name).ok_or_else(|| {
                    MlxError::InvalidArg(format!("missing GGUF expert tensor `{name}`"))
                })?;
                if matches!(info.ggml_type, GgmlType::F32) {
                    let w = archive.load_native_float(name)?;
                    Ok(ExpertSwitchProj {
                        linear: SwitchLinear::from_dense_weight(w)?,
                        nvfp4_global_scale: None,
                        quant_mode: None,
                        fp_views: None,
                        fp_meta: None,
                    })
                } else {
                    let exps = archive.load_mdgg_experts(name)?;
                    Ok(ExpertSwitchProj {
                        linear: SwitchLinear::from_gguf_experts(exps),
                        nvfp4_global_scale: None,
                        quant_mode: None,
                        fp_views: None,
                        fp_meta: None,
                    })
                }
            };
            let w13 = load_gguf_exp(&km.layer_expert_gate_up_key(i))?;
            let w2 = load_gguf_exp(&km.layer_expert_down_key(i))?;
            let mlp = Inkling2MoE {
                top_k: top_k as i32,
                route_scale,
                router_weight,
                router_bias,
                backend: Inkling2ExpertBackend::Switch {
                    w13,
                    w2,
                    // GGUF `ffn_gate_up_exps` stores split halves `[gate(0..I), up(0..I)]`
                    is_interleaved: false,
                    gcap,
                    ucap,
                },
            };

            let mlp_norm = RmsNorm::from_weight(
                archive.load_native_float(&format!("{lp}.ffn_norm.weight"))?,
                RmsNormConfig::standard(rms_eps),
            )?;
            let attn_conv = archive
                .load_native_float(&format!("{lp}.attn_post_conv.weight"))?
                .reshape(&[hidden_size as i32, conv_k_i])?;
            let mlp_conv = archive
                .load_native_float(&format!("{lp}.ffn_post_conv.weight"))?
                .reshape(&[hidden_size as i32, conv_k_i])?;

            layers.push(Inkling2Layer {
                layer_idx: i,
                sliding,
                is_boundary,
                attn_res_scale,
                attn_input_query,
                mlp_input_query,
                loop_ctrl,
                attn,
                mlp,
                attn_norms,
                mlp_norm,
                attn_conv,
                mlp_conv,
                conv_scale: sconv_scale,
                conv_k: conv_k_i,
                attn_norm_w_f32: None,
                mlp_norm_w_f32: None,
                rms_norm_eps: rms_eps,
            });
        }

        let config = Inkling2Config {
            model_type: arch,
            text_config: tc,
            vision_config: None,
            mtp_config: None,
            eos_token_id: Some(EosTokenId::Single(INKLING2_EOS_ID as i32)),
            image_token_id: INKLING2_IMAGE_PAD_ID,
        };
        Self::finish_init(
            model_id,
            config,
            schedule,
            Some(core_start),
            embed,
            embed_norm,
            layers,
            final_input_query,
            norm,
            lm_head,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_init(
        model_id: String,
        config: Inkling2Config,
        schedule: Vec<(usize, usize)>,
        core_start: Option<usize>,
        embed: MaybeQuantizedEmbedding,
        embed_norm: RmsNorm,
        mut layers: Vec<Inkling2Layer>,
        final_input_query: MlxArray,
        norm: RmsNorm,
        lm_head: MaybeQuantizedLinear,
        vision_tower: Option<Inkling2VisionTower>,
        dspark: Option<Inkling2DSparkDrafter>,
    ) -> Result<Self, MlxError> {
        let tc = &config.text_config;
        let mut to_eval: Vec<MlxArray> = Vec::new();
        for layer in &mut layers {
            to_eval.extend(layer.prepare_runtime(tc.rms_norm_eps)?);
        }
        let final_norm_w_f32 = norm
            .weight
            .astype(Dtype::Float32)?
            .reshape(&[1, tc.hidden_size as i32])?;
        to_eval.push(final_norm_w_f32.clone());
        to_eval.push(final_input_query.clone());
        if !to_eval.is_empty() {
            let refs: Vec<&MlxArray> = to_eval.iter().collect();
            eval(&refs)?;
        }
        let vocab_bias_f32 = if tc.unpadded_vocab_size < tc.vocab_size {
            let mut v = vec![0.0f32; tc.vocab_size];
            for slot in &mut v[tc.unpadded_vocab_size..] {
                *slot = f32::NEG_INFINITY;
            }
            let arr = MlxArray::from_slice_f32(&v, &[tc.vocab_size as i32])?;
            eval(&[&arr])?;
            Some(arr)
        } else {
            None
        };
        let (graph_spec, graph_ids) = build_inkling2_graph_spec(
            &model_id,
            tc,
            &schedule,
            vision_tower.is_some(),
            dspark.is_some(),
        );
        let chat_adapter: Arc<dyn ModelChatAdapter> = Arc::new(Inkling2ChatAdapter::new(
            "inkling2",
            config.stop_token_ids(),
            Some(config.image_token_id),
        ));
        Ok(Self {
            model_id,
            final_attn_res_scale: (tc.hidden_size as f32).powf(-0.5),
            final_norm_w_f32,
            final_norm_eps: tc.rms_norm_eps,
            config,
            schedule,
            core_start,
            embed,
            embed_norm,
            layers,
            final_input_query,
            norm,
            lm_head,
            vocab_bias_f32,
            vision_tower,
            dspark,
            graph_spec,
            graph_ids,
            chat_adapter,
        })
    }

    /// Encodes image pixel blocks via `Inkling2VisionTower` (when loaded).
    pub fn encode_image(
        &self,
        pixel_values: &MlxArray,
        image_grid_thw: &[[usize; 3]],
    ) -> Result<MlxArray, MlxError> {
        let vt = self.vision_tower.as_ref().ok_or_else(|| {
            MlxError::Core(CoreError::UnsupportedCapability(
                "Inkling2Model loaded without vision tower".into(),
            ))
        })?;
        vt.forward(pixel_values, image_grid_thw)
    }

    /// Embeds token IDs with `embed_norm` and replaces `image_token_id` slots with un-normalized
    /// vision features (matching `model.py::embed_inputs`).
    pub fn embed_inputs(
        &self,
        token_ids: &[u32],
        vision_features: Option<&MlxArray>,
    ) -> Result<MlxArray, MlxError> {
        let tok_arr = MlxArray::from_slice_u32(token_ids, &[1, token_ids.len() as i32])?;
        let embeds = self.embed_norm.forward(&self.embed.forward(&tok_arr)?)?;
        let Some(feats) = vision_features else {
            return Ok(embeds);
        };
        let img_id = self.config.image_token_id;
        let mask_vals: Vec<bool> = token_ids.iter().map(|&t| t == img_id).collect();
        let count = mask_vals.iter().filter(|&&b| b).count();
        if count == 0 {
            return Ok(embeds);
        }
        if count != feats.dim(0) as usize {
            return Err(MlxError::ShapeMismatch(format!(
                "Inkling2 image tokens ({count}) != vision features ({})",
                feats.dim(0)
            )));
        }
        let mut idx_map = Vec::with_capacity(token_ids.len());
        let mut cur = 0i32;
        for &m in &mask_vals {
            if m {
                idx_map.push(cur);
                cur += 1;
            } else {
                idx_map.push(0);
            }
        }
        let idx_arr = MlxArray::from_slice_i32(&idx_map, &[token_ids.len() as i32])?;
        let gathered = ops::take_axis(feats, &idx_arr, 0)?
            .reshape(&[1, token_ids.len() as i32, embeds.dim(2)])?
            .astype(embeds.dtype())?;
        let mask_u8: Vec<u8> = mask_vals.iter().map(|&b| u8::from(b)).collect();
        let mask_arr = MlxArray::from_slice_u8(&mask_u8, &[1, token_ids.len() as i32, 1])?
            .astype(Dtype::Bool)?;
        ops::where_cond(&mask_arr, &gathered, &embeds)
    }

    fn logits_from_hidden(&self, h: &MlxArray) -> Result<MlxArray, MlxError> {
        let raw = self.lm_head.forward(h)?;
        let mut logits = raw.astype(Dtype::Float32)?;
        let cap = self.config.text_config.final_logit_softcapping;
        if cap > 0.0 {
            let cap_arr = MlxArray::from_f32(cap);
            logits = ops::tanh(&logits.div(&cap_arr)?)?.mul(&cap_arr)?;
        }
        if let Some(ref vb) = self.vocab_bias_f32 {
            logits = logits.add(vb)?;
        }
        Ok(logits)
    }

    fn forward_embeddings_mode(
        &self,
        embeds: &MlxArray,
        cache: &mut Inkling2Cache,
        is_speculative_verify: bool,
        logits_mode: LogitsMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError> {
        if is_speculative_verify {
            with_qmm_dispatch_mode(QmmDispatchMode::VerifyRowExact, || {
                self.forward_embeddings_inner(embeds, cache, true, logits_mode, trace)
            })
        } else {
            self.forward_embeddings_inner(embeds, cache, false, logits_mode, trace)
        }
    }

    fn forward_embeddings_inner(
        &self,
        embeds: &MlxArray,
        cache: &mut Inkling2Cache,
        is_speculative_verify: bool,
        logits_mode: LogitsMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError> {
        let tracing_experts = trace.is_some_and(|t| t.expert_tracing_enabled());
        if let Some(t) = trace {
            t.inc_node(self.graph_ids.embed);
        }

        // Determine which hidden taps to collect (for DSpark or test inspection).
        let want_taps: Vec<usize> = self
            .dspark
            .as_ref()
            .map(|d| d.config.target_layer_ids.clone())
            .unwrap_or_default();
        let mut captured_map: BTreeMap<usize, HiddenTap> = BTreeMap::new();

        let mut h = embeds.clone();
        let seq_len = h.dim(1) as usize;
        let mut blocks: Vec<MlxArray> = Vec::new();
        let mut prelude: Option<(MlxArray, Vec<MlxArray>)> = None;
        let mut bank: Option<(Vec<MlxArray>, MlxArray)> = None;
        let mut shared_tau: Option<MlxArray> = None;
        let mut expert_indices: Vec<(usize, MlxArray)> = Vec::new();

        for (visit_idx, &(layer_idx, loop_pass)) in self.schedule.iter().enumerate() {
            let layer = &self.layers[layer_idx];
            if Some(layer_idx) == self.core_start {
                if let Some((pre_h, pre_blocks)) = prelude.as_ref() {
                    let pass_blocks = if blocks.len() > pre_blocks.len() + 1 {
                        blocks[pre_blocks.len() + 1..].to_vec()
                    } else {
                        Vec::new()
                    };
                    bank = Some((pass_blocks, unit_rms_f32(&h)?));
                    h = pre_h.clone();
                    blocks = pre_blocks.clone();
                } else {
                    prelude = Some((h.clone(), blocks.clone()));
                }
            }

            // Capture AttnResVisit tap BEFORE running visit `visit_idx` (matches `model.py` L1421)!
            if want_taps.contains(&visit_idx) {
                captured_map.insert(
                    visit_idx,
                    HiddenTap {
                        kind: HiddenTapKind::AttnResVisit,
                        source_index: Some(visit_idx),
                        tensor: h.clone(),
                    },
                );
            }

            if !layer.sliding && shared_tau.is_none() {
                shared_tau = layer
                    .attn
                    .log_tau(cache.visits[visit_idx].logical_len, seq_len)?;
            }

            let (next_h, topk_inds) = layer.forward(
                &h,
                &mut blocks,
                &mut cache.visits[visit_idx],
                if loop_pass > 0 { bank.as_ref() } else { None },
                if layer.sliding {
                    None
                } else {
                    shared_tau.as_ref()
                },
                is_speculative_verify,
            )?;
            h = next_h;

            let node_id = self.graph_ids.visits[visit_idx];
            if let Some(t) = trace {
                t.inc_node(node_id);
            }
            if tracing_experts {
                expert_indices.push((node_id, topk_inds));
            }
            // Flush GPU command buffer asynchronously every 12 visits during decode/verify
            // (matching `3rd/omlx/omlx/patches/inkling2/model.py::_EVAL_EVERY = 12`).
            if seq_len <= 16 && (visit_idx + 1).is_multiple_of(12) && visit_idx + 1 < self.schedule.len() {
                async_eval(&[&h])?;
            }
        }

        // Final Attention-Residuals readout + final RMSNorm
        let post_final = if blocks.len() <= 6 && h.dim(2) <= 4096 {
            let (out_f, _, _) = model_kernels::inkling2_attn_res_fused(
                &h,
                &self.final_input_query,
                Some(&self.final_norm_w_f32),
                &blocks,
                self.final_attn_res_scale,
                UNIT_RMS_EPS,
                self.final_norm_eps,
                h.dtype(),
                false,
                false,
                false,
            )?;
            out_f.reshape(&[h.dim(0), h.dim(1), h.dim(2)])?
        } else {
            let final_mixed = attn_res_mix(
                &blocks,
                &unit_rms_f32(&h)?,
                &self.final_input_query,
                self.final_attn_res_scale,
            )?
            .slice_axis(2, 0, 1)?
            .reshape(&[h.dim(0), h.dim(1), h.dim(2)])?;
            self.norm.forward(&final_mixed)?.astype(h.dtype())?
        };

        if want_taps.contains(&self.schedule.len()) {
            captured_map.insert(
                self.schedule.len(),
                HiddenTap {
                    kind: HiddenTapKind::PostFinalNorm,
                    source_index: Some(self.schedule.len()),
                    tensor: post_final.clone(),
                },
            );
        }

        if let Some(t) = trace {
            t.inc_node(self.graph_ids.lm_head);
        }

        let logits = match logits_mode {
            LogitsMode::Skip => MlxArray::zeros(&[1, 0, self.config.text_config.vocab_size as i32], Dtype::Float32)?,
            LogitsMode::LastTokenOnly => {
                let last_h = post_final.slice_axis(1, (seq_len - 1) as i32, seq_len as i32)?;
                self.logits_from_hidden(&last_h)?
            }
            LogitsMode::AllTokens => self.logits_from_hidden(&post_final)?,
        };

        let hidden_taps: Vec<HiddenTap> = want_taps
            .iter()
            .filter_map(|id| captured_map.remove(id))
            .collect();

        Ok(LlmForwardOutput {
            logits,
            hidden_taps,
            expert_indices,
        })
    }

    // ========================================================================
    // Independent FP32 Reference Forward & Synthetic Constructors (for TDD)
    // ========================================================================

    /// Independent pure-MLX FP32 reference forward (without Inkling-2 custom Metal kernels)
    /// to verify tri-format NVFP4/MXFP8/Affine-8, unbiased router bias, interleaved `w13`
    /// `SiTU(4,25)` pre-softcap scaling, and 3-pass loop restart from prelude!
    pub fn reference_forward_f32(&self, token_ids: &[u32]) -> Result<MlxArray, MlxError> {
        let tc = &self.config.text_config;
        let tok_arr = MlxArray::from_slice_u32(token_ids, &[1, token_ids.len() as i32])?;
        let embeds_init = self.embed_norm.forward(&self.embed.forward(&tok_arr)?)?;
        let dt_w = embeds_init.dtype();
        let mut h = embeds_init.astype(Dtype::Float32)?;
        let seq_len = token_ids.len();
        let mut blocks: Vec<MlxArray> = Vec::new();
        let mut prelude: Option<(MlxArray, Vec<MlxArray>)> = None;
        let mut bank: Option<(Vec<MlxArray>, MlxArray)> = None;

        for &(layer_idx, loop_pass) in &self.schedule {
            let layer = &self.layers[layer_idx];
            if Some(layer_idx) == self.core_start {
                if let Some((pre_h, pre_blocks)) = prelude.as_ref() {
                    let pass_blocks = if blocks.len() > pre_blocks.len() + 1 {
                        blocks[pre_blocks.len() + 1..].to_vec()
                    } else {
                        Vec::new()
                    };
                    bank = Some((pass_blocks, unit_rms_f32(&h)?));
                    h = pre_h.clone();
                    blocks = pre_blocks.clone();
                } else {
                    prelude = Some((h.clone(), blocks.clone()));
                }
            }
            let h_n = unit_rms_f32(&h)?;
            let messages = if loop_pass > 0 {
                let (bb, bp) = bank.as_ref().unwrap();
                let ctrl = layer.loop_ctrl.as_ref().unwrap();
                Some(attn_res_mix(bb, bp, &ctrl.message_query, layer.attn_res_scale)?)
            } else {
                None
            };

            let (mut xq, mut xk, mut xv) = if layer.layer_idx == 0 {
                (h.clone(), h.clone(), h.clone())
            } else {
                let m = attn_res_mix(
                    &blocks,
                    &h_n,
                    layer.attn_input_query.as_ref().unwrap(),
                    layer.attn_res_scale,
                )?;
                if layer.sliding {
                    let m0 = m.slice_axis(2, 0, 1)?.reshape(&[1, seq_len as i32, tc.hidden_size as i32])?;
                    (m0.clone(), m0.clone(), m0)
                } else {
                    (
                        m.slice_axis(2, 0, 1)?.reshape(&[1, seq_len as i32, tc.hidden_size as i32])?,
                        m.slice_axis(2, 1, 2)?.reshape(&[1, seq_len as i32, tc.hidden_size as i32])?,
                        m.slice_axis(2, 2, 3)?.reshape(&[1, seq_len as i32, tc.hidden_size as i32])?,
                    )
                }
            };
            if let (Some(msg), Some(ctrl)) = (&messages, &layer.loop_ctrl) {
                let xs = ops::stack(&[&xq, &xk, &xv], 0)?;
                let ms = msg.slice_axis(2, 0, 3)?.transpose_axes(&[2, 0, 1, 3])?;
                let mx = mix_loop_messages(
                    &xs,
                    &ms,
                    &ctrl.down.slice_axis(0, 0, 3)?,
                    &ctrl.gain_forget.slice_axis(0, 0, 3)?,
                )?;
                xq = mx.slice_axis(0, 0, 1)?.reshape(&[1, seq_len as i32, tc.hidden_size as i32])?;
                xk = mx.slice_axis(0, 1, 2)?.reshape(&[1, seq_len as i32, tc.hidden_size as i32])?;
                xv = mx.slice_axis(0, 2, 3)?.reshape(&[1, seq_len as i32, tc.hidden_size as i32])?;
            }
            let (xq_n, xk_n, xv_n) = match &layer.attn_norms {
                LayerInputNorms::Sliding(n) => (n.forward(&xq)?, n.forward(&xk)?, n.forward(&xv)?),
                LayerInputNorms::Global { q, k, v } => (q.forward(&xq)?, k.forward(&xk)?, v.forward(&xv)?),
            };

            // Reference attention via pure MLX ops
            let a = &layer.attn;
            let dq = a.n_heads * a.head_dim;
            let dkv = a.n_kv * a.head_dim;
            let dr = a.n_heads * a.d_rel;
            let ref_sconv = |x_in: &MlxArray, w: &MlxArray, scale: f32, res: Option<&MlxArray>, out_dt: Option<Dtype>| -> Result<MlxArray, MlxError> {
                let wdt = dt_w;
                let xf = x_in.astype(wdt)?.astype(Dtype::Float32)?;
                let wf = w.astype(Dtype::Float32)?;
                let k_len = wf.dim(1);
                let l_len = xf.dim(1);
                let c_dim = xf.dim(2);
                let pad = MlxArray::zeros(&[1, k_len - 1, c_dim], Dtype::Float32)?;
                let xp = ops::concatenate(&[&pad, &xf], 1)?;
                let mut acc = xp
                    .slice_axis(1, 0, l_len)?
                    .mul(&wf.slice_axis(1, 0, 1)?.reshape(&[1, 1, c_dim])?)?;
                for j in 1..k_len {
                    let term = xp
                        .slice_axis(1, j, j + l_len)?
                        .mul(&wf.slice_axis(1, j, j + 1)?.reshape(&[1, 1, c_dim])?)?;
                    acc = acc.add(&term)?;
                }
                let conv_r = acc.astype(wdt)?.astype(Dtype::Float32)?;
                let mut o = conv_r
                    .add(&xf)?
                    .mul(&MlxArray::from_f32(scale))?
                    .astype(wdt)?
                    .astype(Dtype::Float32)?;
                if let Some(r) = res {
                    o = r.astype(Dtype::Float32)?.add(&o)?;
                }
                if let Some(target_dt) = out_dt {
                    o = o.astype(target_dt)?.astype(Dtype::Float32)?;
                }
                Ok(o)
            };

            let (q_raw, k_c, v_c, r_raw, gate, sink) = match &a.proj {
                Inkling2AttnProj::Sliding { proj, k_conv, v_conv } => {
                    let (q, kr, vr, r, g, s) = match proj {
                        SlidingProj::Fused { in_proj, .. } => {
                            let pq = in_proj.forward(&xq_n.astype(dt_w)?)?.astype(Dtype::Float32)?;
                            let pk = in_proj.forward(&xk_n.astype(dt_w)?)?.astype(Dtype::Float32)?;
                            let pv = in_proj.forward(&xv_n.astype(dt_w)?)?.astype(Dtype::Float32)?;
                            (
                                pq.slice_axis(-1, 0, dq)?,
                                pk.slice_axis(-1, dq, dq + dkv)?,
                                pv.slice_axis(-1, dq + dkv, dq + 2 * dkv)?,
                                pq.slice_axis(-1, dq + 2 * dkv, dq + 2 * dkv + dr)?,
                                pq.slice_axis(-1, dq + 2 * dkv + dr, 2 * dq + 2 * dkv + dr)?,
                                pq.slice_axis(-1, 2 * dq + 2 * dkv + dr, 2 * dq + 2 * dkv + dr + a.n_heads)?,
                            )
                        }
                        SlidingProj::Split { q_proj, k_proj, v_proj, r_proj, gate_proj, sink_proj } => (
                            q_proj.forward(&xq_n.astype(dt_w)?)?.astype(Dtype::Float32)?,
                            k_proj.forward(&xk_n.astype(dt_w)?)?.astype(Dtype::Float32)?,
                            v_proj.forward(&xv_n.astype(dt_w)?)?.astype(Dtype::Float32)?,
                            r_proj.forward(&xq_n.astype(dt_w)?)?.astype(Dtype::Float32)?,
                            gate_proj.forward(&xq_n.astype(dt_w)?)?.astype(Dtype::Float32)?,
                            sink_proj.forward(&xq_n.astype(dt_w)?)?.astype(Dtype::Float32)?,
                        ),
                    };
                    (
                        q,
                        ref_sconv(&kr, k_conv, a.sconv_scale, None, Some(dt_w))?,
                        ref_sconv(&vr, v_conv, a.sconv_scale, None, None)?,
                        r,
                        g,
                        s,
                    )
                }
                Inkling2AttnProj::Global { proj, k_static, v_static } => {
                    let (q, r, g, s, kr, kd, vr, vd) = match proj {
                        GlobalProj::Fused { q_proj, k_proj, v_proj } => {
                            let qp = q_proj.forward(&xq_n.astype(dt_w)?)?.astype(Dtype::Float32)?;
                            let kp = k_proj.forward(&xk_n.astype(dt_w)?)?.astype(Dtype::Float32)?;
                            let vp = v_proj.forward(&xv_n.astype(dt_w)?)?.astype(Dtype::Float32)?;
                            let dtaps = a.n_kv * a.conv_k;
                            (
                                qp.slice_axis(-1, 0, dq)?,
                                qp.slice_axis(-1, dq, dq + dr)?,
                                qp.slice_axis(-1, dq + dr, 2 * dq + dr)?,
                                qp.slice_axis(-1, 2 * dq + dr, 2 * dq + dr + a.n_heads)?,
                                kp.slice_axis(-1, 0, dkv)?,
                                kp.slice_axis(-1, dkv, dkv + dtaps)?,
                                vp.slice_axis(-1, 0, dkv)?,
                                vp.slice_axis(-1, dkv, dkv + dtaps)?,
                            )
                        }
                        GlobalProj::Split { q_proj, r_proj, gate_proj, sink_proj, k_proj, k_conv_proj, v_proj, v_conv_proj } => (
                            q_proj.forward(&xq_n.astype(dt_w)?)?.astype(Dtype::Float32)?,
                            r_proj.forward(&xq_n.astype(dt_w)?)?.astype(Dtype::Float32)?,
                            gate_proj.forward(&xq_n.astype(dt_w)?)?.astype(Dtype::Float32)?,
                            sink_proj.forward(&xq_n.astype(dt_w)?)?.astype(Dtype::Float32)?,
                            k_proj.forward(&xk_n.astype(dt_w)?)?.astype(Dtype::Float32)?,
                            k_conv_proj.forward(&xk_n.astype(dt_w)?)?.astype(Dtype::Float32)?,
                            v_proj.forward(&xv_n.astype(dt_w)?)?.astype(Dtype::Float32)?,
                            v_conv_proj.forward(&xv_n.astype(dt_w)?)?.astype(Dtype::Float32)?,
                        ),
                    };
                    let ref_dconv = |xin: &MlxArray, dyn_t: &MlxArray, sw: &MlxArray| -> Result<MlxArray, MlxError> {
                        let wdt = sw.dtype();
                        let xf = xin.astype(wdt)?.astype(Dtype::Float32)?;
                        let pad = MlxArray::zeros(&[1, a.conv_k - 1, dkv], Dtype::Float32)?;
                        let xp = ops::concatenate(&[&pad, &xf], 1)?;
                        let dyn_5 = dyn_t.astype(wdt)?.astype(Dtype::Float32)?.reshape(&[1, seq_len as i32, a.n_kv, 1, a.conv_k])?;
                        let sw_f = sw.astype(Dtype::Float32)?;
                        let mut acc: Option<MlxArray> = None;
                        for lag in 0..a.conv_k {
                            let start = a.conv_k - 1 - lag;
                            let win = xp.slice_axis(1, start, start + seq_len as i32)?
                                .reshape(&[1, seq_len as i32, a.n_kv, a.head_dim])?;
                            let sw_lag = sw_f.slice_axis(0, lag, lag + 1)?.reshape(&[1, 1, a.n_kv, a.head_dim])?;
                            let d_lag = dyn_5.slice_axis(4, lag, lag + 1)?.reshape(&[1, seq_len as i32, a.n_kv, 1])?;
                            let term = win.mul(&sw_lag.add(&d_lag)?)?;
                            acc = Some(match acc {
                                None => term,
                                Some(prev) => prev.add(&term)?,
                            });
                        }
                        acc.unwrap()
                            .reshape(&[1, seq_len as i32, dkv])?
                            .add(&xf)?
                            .mul(&MlxArray::from_f32(a.dconv_scale))?
                            .astype(wdt)?
                            .astype(Dtype::Float32)
                    };
                    (q, ref_dconv(&kr, &kd, k_static)?, ref_dconv(&vr, &vd, v_static)?, r, g, s)
                }
            };

            let l2_clip = |x: &MlxArray, sc: Option<&MlxArray>, thresh: f32| -> Result<MlxArray, MlxError> {
                let xf = match sc {
                    Some(s) => x.mul(&s.astype(Dtype::Float32)?)?,
                    None => x.clone(),
                };
                let norm = ops::sqrt(&xf.mul(&xf)?.sum_axis(-1, true)?)?;
                let factor = ops::minimum(
                    &MlxArray::from_f32(thresh).div(&norm.add(&MlxArray::from_f32(1e-6))?)?,
                    &MlxArray::from_f32(1.0),
                )?;
                xf.mul(&factor)
            };
            let mut qh = l2_clip(
                &q_raw.reshape(&[1, seq_len as i32, a.n_heads, a.head_dim])?,
                Some(&a.q_scale.reshape(&[1, 1, a.n_heads, a.head_dim])?),
                a.qk_clip,
            )?
            .astype(dt_w)?
            .astype(Dtype::Float32)?;
            let kh = l2_clip(
                &k_c.reshape(&[1, seq_len as i32, a.n_kv, a.head_dim])?,
                None,
                a.qk_clip,
            )?
            .astype(dt_w)?
            .astype(Dtype::Float32)?;
            let vh = unit_rms_f32(&v_c.reshape(&[1, seq_len as i32, a.n_kv, a.head_dim])?)?
                .astype(dt_w)?
                .astype(Dtype::Float32)?;
            let mut rh = l2_clip(
                &r_raw.reshape(&[1, seq_len as i32, a.n_heads, a.d_rel])?,
                Some(&a.r_scale.reshape(&[1, 1, a.n_heads, a.d_rel])?),
                a.r_clip,
            )?
            .astype(dt_w)?
            .astype(Dtype::Float32)?;
            if let Some(tau) = a.log_tau(0, seq_len)? {
                let t4 = tau.reshape(&[1, seq_len as i32, 1, 1])?;
                qh = qh.mul(&t4)?.astype(dt_w)?.astype(Dtype::Float32)?;
                rh = rh.mul(&t4)?.astype(dt_w)?.astype(Dtype::Float32)?;
            }
            let rel = rh
                .astype(dt_w)?
                .matmul(&a.rel_proj.astype(dt_w)?)?
                .astype(Dtype::Float32)?;
            let q_bhld = qh.transpose_axes(&[0, 2, 1, 3])?;
            let k_bhld = kh.transpose_axes(&[0, 2, 1, 3])?;
            let v_bhld = vh.transpose_axes(&[0, 2, 1, 3])?;

            // Reference attention via zero-key sink + additive mask
            let zero_kv = MlxArray::zeros(&[1, a.n_kv, 1, a.head_dim], Dtype::Float32)?;
            let kz = ops::concatenate(&[&zero_kv, &k_bhld], 2)?;
            let vz = ops::concatenate(&[&zero_kv, &v_bhld], 2)?;
            eval(&[&rel, &sink])?;
            let rel_v = rel.to_vec_f32()?;
            let sink_v = sink.to_vec_f32()?;
            let r_ext = a.rel_proj.dim(1) as usize;
            let mut mask_v = vec![f32::NEG_INFINITY; (a.n_heads as usize) * seq_len * (seq_len + 1)];
            for hh in 0..(a.n_heads as usize) {
                for qi in 0..seq_len {
                    let row_off = (hh * seq_len + qi) * (seq_len + 1);
                    mask_v[row_off] = sink_v[qi * (a.n_heads as usize) + hh];
                    for kj in 0..=qi {
                        let dist = qi - kj;
                        if a.window > 0 && dist >= a.window as usize {
                            continue;
                        }
                        mask_v[row_off + 1 + kj] = if dist < r_ext {
                            rel_v[(qi * (a.n_heads as usize) + hh) * r_ext + dist]
                        } else {
                            0.0
                        };
                    }
                }
            }
            let mask_arr = MlxArray::from_slice_f32(
                &mask_v,
                &[1, a.n_heads, seq_len as i32, (seq_len + 1) as i32],
            )?;
            let att = fast::scaled_dot_product_attention(
                &q_bhld,
                &kz,
                &vz,
                a.scale,
                "array",
                Some(&mask_arr),
                None,
            )?
            .astype(dt_w)?
            .astype(Dtype::Float32)?;
            let att_flat = att.transpose_axes(&[0, 2, 1, 3])?.reshape(&[1, seq_len as i32, dq])?;
            let gated = att_flat.mul(&ops::sigmoid(&gate)?)?;
            let a_out = a.o_proj.forward(&gated.astype(dt_w)?)?.astype(Dtype::Float32)?;

            if layer.is_boundary {
                blocks.push(h_n);
            }
            let residual = ref_sconv(
                &a_out,
                &layer.attn_conv,
                layer.conv_scale,
                if layer.is_boundary { None } else { Some(&h) },
                None,
            )?;
            let mut my = attn_res_mix(&blocks, &unit_rms_f32(&residual)?, &layer.mlp_input_query, layer.attn_res_scale)?
                .slice_axis(2, 0, 1)?
                .reshape(&[1, seq_len as i32, tc.hidden_size as i32])?;
            if let (Some(msg), Some(ctrl)) = (&messages, &layer.loop_ctrl) {
                let y1 = my.reshape(&[1, 1, seq_len as i32, tc.hidden_size as i32])?;
                let m3 = msg.slice_axis(2, 3, 4)?.transpose_axes(&[2, 0, 1, 3])?;
                my = mix_loop_messages(
                    &y1,
                    &m3,
                    &ctrl.down.slice_axis(0, 3, 4)?,
                    &ctrl.gain_forget.slice_axis(0, 3, 4)?,
                )?
                .reshape(&[1, seq_len as i32, tc.hidden_size as i32])?;
            }
            let mlp_in = layer.mlp_norm.forward(&my)?.astype(dt_w)?;
            // Independent pure-MLX MoE reference (NO custom Metal kernels):
            // FP32 unbiased router (`sigmoid + bias` picks Top-K; weights use unbiased `sigmoid * route_scale`)
            // + interleaved/split w13 `SiTU(gcap, ucap)` with `global_scale / 2688.0` applied BEFORE softcap!
            let flat_m = mlp_in.reshape(&[seq_len as i32, tc.hidden_size as i32])?;
            let r_logits = flat_m
                .astype(Dtype::Float32)?
                .matmul(&layer.mlp.router_weight.transpose()?)?;
            let r_sig = ops::sigmoid(&r_logits)?;
            let r_biased = r_sig.add(&layer.mlp.router_bias)?;
            let top_k = layer.mlp.top_k;
            let inds = ops::argsort_axis(&ops::negative(&r_biased)?, -1)?
                .slice_axis(1, 0, top_k)?
                .astype(Dtype::UInt32)?;
            let picked = ops::take_along_axis(&r_sig, &inds, -1)?;
            let denom = picked.sum_axis(-1, true)?.add(&MlxArray::from_f32(1e-20))?;
            let mut r_weights = picked
                .div(&denom)?
                .mul(&MlxArray::from_f32(layer.mlp.route_scale))?;
            let moe_f32 = match &layer.mlp.backend {
                Inkling2ExpertBackend::Trellis(trellis) => trellis
                    .forward_weighted(&flat_m, &inds, &r_weights, None)?
                    .astype(Dtype::Float32)?,
                Inkling2ExpertBackend::Switch {
                    w13,
                    w2,
                    is_interleaved,
                    gcap,
                    ucap,
                } => {
                    let x_exp = flat_m.reshape(&[seq_len as i32, 1, 1, tc.hidden_size as i32])?;
                    let (y13_raw, gs13) = w13.apply_raw(&x_exp, &inds, false)?;
                    let mut y13 = y13_raw.astype(Dtype::Float32)?;
                    if let Some(gs) = gs13 {
                        let s13 = ops::take_axis(gs, &inds, 0)?
                            .mul(&MlxArray::from_f32(1.0 / NVFP4_DENOMINATOR))?
                            .reshape(&[seq_len as i32, top_k, 1, 1])?;
                        y13 = y13.mul(&s13)?;
                    }
                    let two_i = y13.dim(-1);
                    let inter = two_i / 2;
                    let (gate_pre, up_pre) = if *is_interleaved {
                        let r4 = y13.reshape(&[seq_len as i32, top_k, 1, inter, 2])?;
                        (
                            r4.slice_axis(4, 0, 1)?.reshape(&[seq_len as i32, top_k, 1, inter])?,
                            r4.slice_axis(4, 1, 2)?.reshape(&[seq_len as i32, top_k, 1, inter])?,
                        )
                    } else {
                        (
                            y13.slice_axis(3, 0, inter)?,
                            y13.slice_axis(3, inter, two_i)?,
                        )
                    };
                    let gcap_a = MlxArray::from_f32(*gcap);
                    let ucap_a = MlxArray::from_f32(*ucap);
                    let g_act = ops::tanh(&gate_pre.div(&gcap_a)?)?
                        .mul(&gcap_a)?
                        .mul(&ops::sigmoid(&gate_pre)?)?;
                    let u_act = ops::tanh(&up_pre.div(&ucap_a)?)?.mul(&ucap_a)?;
                    let act = g_act.mul(&u_act)?.astype(dt_w)?;
                    let (z_raw, gs2) = w2.apply_raw(&act, &inds, false)?;
                    let z = z_raw
                        .reshape(&[seq_len as i32, top_k, tc.hidden_size as i32])?
                        .astype(Dtype::Float32)?;
                    if let Some(gs) = gs2 {
                        let s2 = ops::take_axis(gs, &inds, 0)?
                            .mul(&MlxArray::from_f32(1.0 / NVFP4_DENOMINATOR))?;
                        r_weights = r_weights.mul(&s2)?;
                    }
                    z.mul(&r_weights.reshape(&[seq_len as i32, top_k, 1])?)?
                        .sum_axis(1, false)?
                }
            }
            .reshape(&[1, seq_len as i32, tc.hidden_size as i32])?;
            h = ref_sconv(&moe_f32, &layer.mlp_conv, layer.conv_scale, Some(&residual), Some(dt_w))?;
        }

        let final_mixed = attn_res_mix(
            &blocks,
            &unit_rms_f32(&h)?,
            &self.final_input_query,
            self.final_attn_res_scale,
        )?
        .slice_axis(2, 0, 1)?
        .reshape(&[1, seq_len as i32, tc.hidden_size as i32])?;
        let post_final = self.norm.forward(&final_mixed)?;
        self.logits_from_hidden(&post_final.astype(Dtype::BFloat16)?)
    }

    /// Builds a compact tri-format (`NVFP4 + MXFP8 + Affine-8`) 3-pass looped `Inkling2Model`
    /// for fast TDD numerical verification (6 physical layers, block=2, core=[2..4), 3 passes = 10 visits).
    pub fn new_synthetic_tri_format_looped() -> Result<Self, MlxError> {
        Self::build_synthetic_tri_format(false)
    }

    /// Builds the same tri-format 3-pass looped `Inkling2Model` with a bound bidirectional DSpark drafter.
    pub fn new_synthetic_tri_format_looped_with_dspark() -> Result<Self, MlxError> {
        Self::build_synthetic_tri_format(true)
    }

    fn build_synthetic_tri_format(with_dspark: bool) -> Result<Self, MlxError> {
        let hidden = 64usize;
        let num_layers = 6usize; // block=2: L0..1 prelude, L2..3 core (3 passes = 6 visits), L4..5 coda -> 10 visits!
        let vocab_size = 128usize;
        let unpadded_vocab = 112usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let head_dim = 32usize;
        let d_rel = 8usize;
        let rel_extent = 16usize;
        let window = 16usize;
        let conv_k = 4usize;
        let n_experts = 16usize;
        let top_k = 4usize;
        let inter = 32usize;
        let gate_rank = 16usize;

        let tc = Inkling2TextConfig {
            hidden_size: hidden,
            num_hidden_layers: num_layers,
            vocab_size,
            unpadded_vocab_size: unpadded_vocab,
            model_max_length: 512,
            num_attention_heads: n_heads,
            num_key_value_heads: n_kv,
            head_dim,
            swa_num_attention_heads: Some(n_heads),
            swa_num_key_value_heads: Some(n_kv),
            swa_head_dim: Some(head_dim),
            sliding_window_size: window,
            d_rel,
            rel_extent,
            log_scaling_n_floor: Some(8),
            log_scaling_alpha: 0.1,
            rms_norm_eps: 1e-6,
            qk_l2_clip_threshold: 22.627_417,
            rel_l2_clip_threshold: 8.0,
            local_layer_ids: Some(vec![0, 2, 4]), // odd layers global (1, 3, 5)
            layer_types: None,
            sconv_kernel_size: conv_k,
            n_layers_per_attn_res_block: 2,
            n_routed_experts: n_experts,
            num_experts_per_tok: top_k,
            intermediate_size: inter,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            route_scale: 8.0,
            final_logit_softcapping: 30.0,
            loop_config: Some(Inkling2LoopConfig {
                core_start: 2,
                core_end: 4,
                num_passes: 3,
                gate_rank,
                is_varloop: false,
            }),
        };
        let schedule = tc.layer_schedule()?; // 2 + 3*2 + 2 = 10 visits!
        let mtp_config = if with_dspark {
            Some(Inkling2RawMtpConfig {
                hidden_size: hidden,
                num_hidden_layers: 2,
                num_attention_heads: n_heads,
                num_key_value_heads: n_kv,
                head_dim,
                intermediate_size: 128,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                local_layer_ids: vec![0],
                sliding_window_size: 32,
                block_size: 6,
                markov_rank: 16,
                markov_head_type: Some("rnn_hidden".into()),
                target_layer_ids: vec![1, 5, 7, schedule.len()],
            })
        } else {
            None
        };
        let config = Inkling2Config {
            model_type: "inkling2_loop".into(),
            text_config: tc.clone(),
            vision_config: None,
            mtp_config,
            eos_token_id: Some(EosTokenId::Single(INKLING2_EOS_ID as i32)),
            image_token_id: INKLING2_IMAGE_PAD_ID,
        };

        let make_affine8 = |out_d: usize, in_d: usize| -> Result<MaybeQuantizedLinear, MlxError> {
            let w = ops::random_normal(
                &[out_d as i32, in_d as i32],
                Dtype::BFloat16,
                0.0,
                0.08,
                None,
            )?;
            let ql = Linear::from_weights(w, None).quantize(64, 8, QuantMode::Affine)?;
            Ok(MaybeQuantizedLinear::Quantized(ql))
        };

        let embed_w = ops::random_normal(
            &[vocab_size as i32, hidden as i32],
            Dtype::BFloat16,
            0.0,
            0.1,
            None,
        )?;
        let (ew_q, ew_s, ew_b) = ops::quantize(&embed_w, Some(64), Some(8), "affine")?;
        let embed = MaybeQuantizedEmbedding::Quantized(rumlx_mlx::QuantizedEmbedding::from_parts(
            ew_q, ew_s, ew_b, 64, 8, QuantMode::Affine,
        ));
        let embed_norm = RmsNorm::from_weight(
            MlxArray::ones(&[hidden as i32], Dtype::BFloat16)?,
            RmsNormConfig::standard(1e-6),
        )?;
        let final_input_query = ops::random_normal(&[1, hidden as i32], Dtype::Float32, 0.0, 0.1, None)?;
        let norm = RmsNorm::from_weight(
            MlxArray::ones(&[hidden as i32], Dtype::BFloat16)?,
            RmsNormConfig::standard(1e-6),
        )?;
        let lm_head_w = ops::random_normal(&[vocab_size as i32, hidden as i32], Dtype::Float32, 0.0, 0.04, None)?;
        let (lw_q, lw_s, lw_b) = ops::quantize(&lm_head_w, Some(64), Some(8), "affine")?;
        let lm_head = MaybeQuantizedLinear::Quantized(QuantizedLinear::from_parts(
            lw_q, lw_s, lw_b, None, 64, 8, QuantMode::Affine,
        ));

        let dq = n_heads * head_dim;
        let dkv = n_kv * head_dim;
        let dr = n_heads * d_rel;
        let attn_res_scale = (hidden as f32).powf(-0.5);
        let sconv_scale = 1.0 / ((conv_k + 1) as f32).sqrt();
        let dconv_scale = 1.0 / ((2 * conv_k + 1) as f32).sqrt();

        let make_experts = |out_d: usize, in_d: usize, mode: QuantMode| -> Result<ExpertSwitchProj, MlxError> {
            let mut wqs = Vec::with_capacity(n_experts);
            let mut wss = Vec::with_capacity(n_experts);
            let mut gss = Vec::with_capacity(n_experts);
            for _ in 0..n_experts {
                let we = ops::random_normal(&[out_d as i32, in_d as i32], Dtype::Float32, 0.0, 0.04, None)?;
                if mode == QuantMode::Nvfp4 {
                    let gs = we.abs()?.max_all()?.astype(Dtype::Float32)?;
                    let (wq, ws, _) = ops::quantize_with_global_scale(&we, Some(16), Some(4), "nvfp4", Some(&gs))?;
                    wqs.push(wq);
                    wss.push(ws);
                    gss.push(gs);
                } else {
                    let (wq, ws, _) = ops::quantize_with_global_scale(&we, Some(32), Some(8), "mxfp8", None)?;
                    wqs.push(wq);
                    wss.push(ws);
                }
            }
            let wq_refs: Vec<&MlxArray> = wqs.iter().collect();
            let ws_refs: Vec<&MlxArray> = wss.iter().collect();
            let bank_w = ops::stack(&wq_refs, 0)?;
            let bank_s = ops::stack(&ws_refs, 0)?;
            let (gs_opt, group_size, bits) = if mode == QuantMode::Nvfp4 {
                let g_refs: Vec<&MlxArray> = gss.iter().collect();
                (Some(ops::stack(&g_refs, 0)?), 16, 4)
            } else {
                (None, 32, 8)
            };
            Ok(ExpertSwitchProj {
                linear: SwitchLinear::from_quantized(bank_w, bank_s, None, group_size, bits, mode),
                nvfp4_global_scale: gs_opt,
                quant_mode: Some(mode),
                fp_views: None,
                fp_meta: None,
            })
        };

        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let sliding = tc.is_sliding(i);
            let is_boundary = i % tc.n_layers_per_attn_res_block == 0;
            let attn_input_query = if i > 0 {
                Some(ops::random_normal(
                    &[if sliding { 1 } else { 3 }, hidden as i32],
                    Dtype::Float32,
                    0.0,
                    0.1,
                    None,
                )?)
            } else {
                None
            };
            let mlp_input_query = ops::random_normal(&[1, hidden as i32], Dtype::Float32, 0.0, 0.1, None)?;
            let loop_ctrl = if tc.is_loop_layer(i) {
                Some(LoopControllerWeights {
                    message_query: ops::random_normal(&[4, hidden as i32], Dtype::Float32, 0.0, 0.1, None)?,
                    down: ops::random_normal(
                        &[4, 2, hidden as i32, gate_rank as i32],
                        Dtype::Float32,
                        0.0,
                        0.05,
                        None,
                    )?,
                    gain_forget: ops::random_normal(
                        &[4, gate_rank as i32, (2 * hidden) as i32],
                        Dtype::Float32,
                        0.0,
                        0.05,
                        None,
                    )?,
                    bf16_packed: None,
                })
            } else {
                None
            };

            let (attn_proj, attn_norms) = if sliding {
                let total_out = dq + 2 * dkv + dr + dq + n_heads;
                let in_proj = make_affine8(total_out, hidden)?;
                let (qv, kv, vv, tv) = if tc.is_loop_layer(i) {
                    let c0 = dq as i32;
                    let c1 = c0 + dkv as i32;
                    let c2 = c1 + dkv as i32;
                    (
                        slice_linear_rows(&in_proj, 0, c0).ok(),
                        slice_linear_rows(&in_proj, c0, c1).ok(),
                        slice_linear_rows(&in_proj, c1, c2).ok(),
                        slice_linear_rows(&in_proj, c2, total_out as i32).ok(),
                    )
                } else {
                    (None, None, None, None)
                };
                (
                    Inkling2AttnProj::Sliding {
                        proj: SlidingProj::Fused {
                            in_proj,
                            q_view: qv,
                            k_view: kv,
                            v_view: vv,
                            tail_view: tv,
                        },
                        k_conv: ops::random_normal(&[dkv as i32, conv_k as i32], Dtype::BFloat16, 0.0, 0.05, None)?,
                        v_conv: ops::random_normal(&[dkv as i32, conv_k as i32], Dtype::BFloat16, 0.0, 0.05, None)?,
                    },
                    LayerInputNorms::Sliding(RmsNorm::from_weight(
                        MlxArray::ones(&[hidden as i32], Dtype::BFloat16)?,
                        RmsNormConfig::standard(1e-6),
                    )?),
                )
            } else {
                let q_proj = make_affine8(dq + dr + dq + n_heads, hidden)?;
                let k_proj = make_affine8(dkv + n_kv * conv_k, hidden)?;
                let v_proj = make_affine8(dkv + n_kv * conv_k, hidden)?;
                (
                    Inkling2AttnProj::Global {
                        proj: GlobalProj::Fused { q_proj, k_proj, v_proj },
                        k_static: ops::random_normal(&[conv_k as i32, dkv as i32], Dtype::BFloat16, 0.0, 0.05, None)?,
                        v_static: ops::random_normal(&[conv_k as i32, dkv as i32], Dtype::BFloat16, 0.0, 0.05, None)?,
                    },
                    LayerInputNorms::Global {
                        q: RmsNorm::from_weight(
                            MlxArray::ones(&[hidden as i32], Dtype::BFloat16)?,
                            RmsNormConfig::standard(1e-6),
                        )?,
                        k: RmsNorm::from_weight(
                            MlxArray::ones(&[hidden as i32], Dtype::BFloat16)?,
                            RmsNormConfig::standard(1e-6),
                        )?,
                        v: RmsNorm::from_weight(
                            MlxArray::ones(&[hidden as i32], Dtype::BFloat16)?,
                            RmsNormConfig::standard(1e-6),
                        )?,
                    },
                )
            };

            let attn = Inkling2Attention {
                sliding,
                n_heads: n_heads as i32,
                n_kv: n_kv as i32,
                head_dim: head_dim as i32,
                d_rel: d_rel as i32,
                window: if sliding { window as i32 } else { 0 },
                scale: (head_dim as f32).powf(-0.5),
                log_floor: if sliding { None } else { Some(8) },
                log_alpha: 0.1,
                conv_k: conv_k as i32,
                qk_clip: 22.627_417,
                r_clip: 8.0,
                sconv_scale,
                dconv_scale,
                proj: attn_proj,
                o_proj: make_affine8(hidden, dq)?,
                q_scale: MlxArray::ones(&[n_heads as i32, head_dim as i32], Dtype::BFloat16)?,
                r_scale: MlxArray::ones(&[n_heads as i32, d_rel as i32], Dtype::BFloat16)?,
                rel_proj: ops::random_normal(&[d_rel as i32, rel_extent as i32], Dtype::BFloat16, 0.0, 0.05, None)?,
            };

            // Tri-format mix: L0..3 NVFP4 (with global_scale) + L4..5 MXFP8 + Affine-8 attention!
            let exp_mode = if i < num_layers - 2 {
                QuantMode::Nvfp4
            } else {
                QuantMode::Mxfp8
            };
            let w13 = make_experts(2 * inter, hidden, exp_mode)?;
            let w2 = make_experts(hidden, inter, exp_mode)?;
            let mlp = Inkling2MoE {
                top_k: top_k as i32,
                route_scale: 8.0,
                router_weight: ops::random_normal(&[n_experts as i32, hidden as i32], Dtype::Float32, 0.0, 1.0, None)?,
                router_bias: ops::random_normal(&[n_experts as i32], Dtype::Float32, 0.0, 0.3, None)?,
                backend: Inkling2ExpertBackend::Switch {
                    w13,
                    w2,
                    is_interleaved: true,
                    gcap: 4.0,
                    ucap: 25.0,
                },
            };

            layers.push(Inkling2Layer {
                layer_idx: i,
                sliding,
                is_boundary,
                attn_res_scale,
                attn_input_query,
                mlp_input_query,
                loop_ctrl,
                attn,
                mlp,
                attn_norms,
                mlp_norm: RmsNorm::from_weight(
                    MlxArray::ones(&[hidden as i32], Dtype::BFloat16)?,
                    RmsNormConfig::standard(1e-6),
                )?,
                attn_conv: ops::random_normal(&[hidden as i32, conv_k as i32], Dtype::BFloat16, 0.0, 0.05, None)?,
                mlp_conv: ops::random_normal(&[hidden as i32, conv_k as i32], Dtype::BFloat16, 0.0, 0.05, None)?,
                conv_scale: sconv_scale,
                conv_k: conv_k as i32,
                attn_norm_w_f32: None,
                mlp_norm_w_f32: None,
                rms_norm_eps: 1e-6,
            });
        }

        let dspark = if with_dspark {
            let dcfg = config.dspark_config().unwrap();
            Some(Inkling2DSparkDrafter::new_synthetic(
                dcfg,
                embed.clone(),
                embed_norm.clone(),
                lm_head.clone(),
            )?)
        } else {
            None
        };

        Self::finish_init(
            "inkling2-synthetic".into(),
            config,
            schedule,
            Some(2),
            embed,
            embed_norm,
            layers,
            final_input_query,
            norm,
            lm_head,
            None,
            dspark,
        )
    }

    /// Writes a valid synthetic GGUF v3 file (`general.architecture = "inkling2"`), loads it via
    /// [`Self::load_from_gguf`], and returns `(loaded_model, reference_logits)` for round-trip parity testing.
    pub fn build_and_load_synthetic_gguf_roundtrip() -> Result<(Self, MlxArray), MlxError> {
        let hidden = 32usize;
        let num_layers = 4usize; // block=2, core=[2..4) -> 2 passes = 2 + 4 = 6 visits
        let vocab = 32usize;
        let n_heads = 2usize;
        let n_kv = 2usize;
        let head_dim = 16usize;
        let d_rel = 4usize;
        let rel_extent = 8usize;
        let window = 8usize;
        let conv_k = 4usize;
        let n_experts = 4usize;
        let top_k = 2usize;
        let inter = 16usize;
        let gate_rank = 8usize;
        let dq = n_heads * head_dim;
        let dkv = n_kv * head_dim;
        let dr = n_heads * d_rel;

        // Build minimal GGUF v3 binary in a temp directory
        let tmp_dir = std::env::temp_dir().join(format!(
            "rumlx-inkling2-gguf-test-{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp_dir);
        let gguf_path = tmp_dir.join("synthetic-inkling2.gguf");

        let mut kv_entries: Vec<(String, u32, Vec<u8>)> = Vec::new();
        let push_str = |v: &mut Vec<(String, u32, Vec<u8>)>, k: &str, s: &str| {
            let mut b = Vec::new();
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
            v.push((k.into(), 8u32, b));
        };
        let push_u32 = |v: &mut Vec<(String, u32, Vec<u8>)>, k: &str, val: u32| {
            v.push((k.into(), 4u32, val.to_le_bytes().to_vec()));
        };
        let push_f32 = |v: &mut Vec<(String, u32, Vec<u8>)>, k: &str, val: f32| {
            v.push((k.into(), 6u32, val.to_le_bytes().to_vec()));
        };
        let push_bool_arr = |v: &mut Vec<(String, u32, Vec<u8>)>, k: &str, vals: &[bool]| {
            let mut b = Vec::new();
            b.extend_from_slice(&7u32.to_le_bytes()); // elem_type = BOOL
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &x in vals {
                b.push(u8::from(x));
            }
            v.push((k.into(), 9u32, b));
        };
        let push_u32_arr = |v: &mut Vec<(String, u32, Vec<u8>)>, k: &str, vals: &[u32]| {
            let mut b = Vec::new();
            b.extend_from_slice(&4u32.to_le_bytes()); // elem_type = U32
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &x in vals {
                b.extend_from_slice(&x.to_le_bytes());
            }
            v.push((k.into(), 9u32, b));
        };

        // Use Unsloth `inkling2` layout with per-application block_count = 6 (2 prelude + 2 passes * 2 core)
        push_str(&mut kv_entries, "general.architecture", "inkling2");
        push_u32(&mut kv_entries, "inkling2.block_count", 6);
        push_u32(&mut kv_entries, "inkling2.context_length", 256);
        push_u32(&mut kv_entries, "inkling2.embedding_length", hidden as u32);
        push_u32(&mut kv_entries, "inkling2.vocab_size", vocab as u32);
        push_u32(&mut kv_entries, "inkling2.vocab_size_unpadded", vocab as u32);
        push_u32_arr(&mut kv_entries, "inkling2.attention.head_count", &[n_heads as u32; 6]);
        push_u32_arr(&mut kv_entries, "inkling2.attention.head_count_kv", &[n_kv as u32; 6]);
        push_u32(&mut kv_entries, "inkling2.attention.key_length", head_dim as u32);
        push_u32(&mut kv_entries, "inkling2.attention.sliding_window", window as u32);
        push_bool_arr(
            &mut kv_entries,
            "inkling2.attention.sliding_window_pattern",
            &[true, false, true, false, true, false],
        );
        push_u32(&mut kv_entries, "inkling2.attention.relative_length", d_rel as u32);
        push_u32(&mut kv_entries, "inkling2.attention.relative_extent", rel_extent as u32);
        push_f32(&mut kv_entries, "inkling2.attention.relative_clip", 8.0);
        push_f32(&mut kv_entries, "inkling2.attention.qk_clip", 22.627_417);
        push_u32(&mut kv_entries, "inkling2.attention.log_scale_floor", 8);
        push_f32(&mut kv_entries, "inkling2.attention.log_scale_alpha", 0.1);
        push_f32(&mut kv_entries, "inkling2.attention.layer_norm_rms_epsilon", 1e-6);
        push_u32(&mut kv_entries, "inkling2.shortconv.l_cache", conv_k as u32);
        push_u32(&mut kv_entries, "inkling2.attn_res.block_size", 2);
        push_u32(&mut kv_entries, "inkling2.loop.core_start", 2);
        push_u32(&mut kv_entries, "inkling2.loop.core_end", 4);
        push_u32(&mut kv_entries, "inkling2.num_loops", 2);
        push_u32(&mut kv_entries, "inkling2.loop.gate_rank", gate_rank as u32);
        push_f32(&mut kv_entries, "inkling2.activation.situ_beta", 4.0);
        push_f32(&mut kv_entries, "inkling2.activation.situ_linear_beta", 25.0);
        push_f32(&mut kv_entries, "inkling2.final_logit_softcapping", 30.0);
        push_u32(&mut kv_entries, "inkling2.expert_count", n_experts as u32);
        push_u32(&mut kv_entries, "inkling2.expert_used_count", top_k as u32);
        push_u32(&mut kv_entries, "inkling2.expert_feed_forward_length", inter as u32);
        push_f32(&mut kv_entries, "inkling2.expert_weights_scale", 8.0);

        // Deterministic F32 tensors (ggml_type = 0 = F32, dims in GGML innermost-first order!)
        let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        let mut seed = 12345u64;
        let mut make_f32 = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = ((seed >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
                    u * scale
                })
                .collect()
        };
        let ones = |n: usize| vec![1.0f32; n];

        tensors.push(("token_embd.weight".into(), vec![hidden as u64, vocab as u64], make_f32(vocab * hidden, 0.1)));
        tensors.push(("token_embd_norm.weight".into(), vec![hidden as u64], ones(hidden)));
        tensors.push(("output_res_query.weight".into(), vec![hidden as u64], make_f32(hidden, 0.1)));
        tensors.push(("output_norm.weight".into(), vec![hidden as u64], ones(hidden)));
        tensors.push(("output.weight".into(), vec![hidden as u64, vocab as u64], make_f32(vocab * hidden, 0.1)));
        // Global Unsloth loop message queries: 2 core layers -> 4 rows each
        tensors.push(("loop_res_query.weight".into(), vec![hidden as u64, 4], make_f32(4 * hidden, 0.1)));
        tensors.push(("loop_kv_res_query.weight".into(), vec![hidden as u64, 4], make_f32(4 * hidden, 0.1)));

        for i in 0..num_layers {
            let p = format!("blk.{i}");
            let sliding = i % 2 == 0;
            if i > 0 {
                let q_rows = if sliding { 1 } else { 3 };
                tensors.push((format!("{p}.attn_res_query.weight"), vec![hidden as u64, q_rows], make_f32(q_rows as usize * hidden, 0.1)));
            }
            if sliding {
                tensors.push((format!("{p}.attn_norm.weight"), vec![hidden as u64], ones(hidden)));
            } else {
                tensors.push((format!("{p}.attn_q_inp_norm.weight"), vec![hidden as u64], ones(hidden)));
                tensors.push((format!("{p}.attn_k_inp_norm.weight"), vec![hidden as u64], ones(hidden)));
                tensors.push((format!("{p}.attn_v_inp_norm.weight"), vec![hidden as u64], ones(hidden)));
                tensors.push((format!("{p}.attn_k_conv_proj.weight"), vec![hidden as u64, (n_kv * conv_k) as u64], make_f32(n_kv * conv_k * hidden, 0.05)));
                tensors.push((format!("{p}.attn_v_conv_proj.weight"), vec![hidden as u64, (n_kv * conv_k) as u64], make_f32(n_kv * conv_k * hidden, 0.05)));
            }
            tensors.push((format!("{p}.attn_q.weight"), vec![hidden as u64, dq as u64], make_f32(dq * hidden, 0.08)));
            tensors.push((format!("{p}.attn_gate.weight"), vec![hidden as u64, dq as u64], make_f32(dq * hidden, 0.08)));
            tensors.push((format!("{p}.attn_rel.weight"), vec![hidden as u64, dr as u64], make_f32(dr * hidden, 0.08)));
            tensors.push((format!("{p}.attn_sink_proj.weight"), vec![hidden as u64, n_heads as u64], make_f32(n_heads * hidden, 0.08)));
            tensors.push((format!("{p}.attn_k.weight"), vec![hidden as u64, dkv as u64], make_f32(dkv * hidden, 0.08)));
            tensors.push((format!("{p}.attn_v.weight"), vec![hidden as u64, dkv as u64], make_f32(dkv * hidden, 0.08)));
            tensors.push((format!("{p}.attn_q_clip.weight"), vec![dq as u64], ones(dq)));
            tensors.push((format!("{p}.attn_rel_clip.weight"), vec![dr as u64], ones(dr)));
            tensors.push((format!("{p}.attn_rel_bias.weight"), vec![d_rel as u64, rel_extent as u64], make_f32(d_rel * rel_extent, 0.05)));
            tensors.push((format!("{p}.attn_k_conv.weight"), vec![conv_k as u64, dkv as u64], make_f32(dkv * conv_k, 0.05)));
            tensors.push((format!("{p}.attn_v_conv.weight"), vec![conv_k as u64, dkv as u64], make_f32(dkv * conv_k, 0.05)));
            tensors.push((format!("{p}.attn_output.weight"), vec![dq as u64, hidden as u64], make_f32(hidden * dq, 0.08)));
            tensors.push((format!("{p}.attn_post_conv.weight"), vec![conv_k as u64, hidden as u64], make_f32(hidden * conv_k, 0.05)));
            tensors.push((format!("{p}.ffn_res_query.weight"), vec![hidden as u64], make_f32(hidden, 0.1)));
            tensors.push((format!("{p}.ffn_norm.weight"), vec![hidden as u64], ones(hidden)));
            tensors.push((format!("{p}.ffn_gate_inp.weight"), vec![hidden as u64, n_experts as u64], make_f32(n_experts * hidden, 0.1)));
            tensors.push((format!("{p}.ffn_gate_up_exps.weight"), vec![hidden as u64, (2 * inter) as u64, n_experts as u64], make_f32(n_experts * 2 * inter * hidden, 0.08)));
            tensors.push((format!("{p}.ffn_down_exps.weight"), vec![inter as u64, hidden as u64, n_experts as u64], make_f32(n_experts * hidden * inter, 0.08)));
            tensors.push((format!("{p}.exp_probs_b.bias"), vec![n_experts as u64], make_f32(n_experts, 0.05)));
            tensors.push((format!("{p}.ffn_post_conv.weight"), vec![conv_k as u64, hidden as u64], make_f32(hidden * conv_k, 0.05)));
            if (2..4).contains(&i) {
                for stem in ["loop_attn_", "loop_k_", "loop_v_", "loop_mlp_"] {
                    tensors.push((format!("{p}.{stem}down.weight"), vec![(2 * hidden) as u64, gate_rank as u64], make_f32(gate_rank * 2 * hidden, 0.05)));
                    tensors.push((format!("{p}.{stem}forget.weight"), vec![gate_rank as u64, hidden as u64], make_f32(hidden * gate_rank, 0.05)));
                    tensors.push((format!("{p}.{stem}gain.weight"), vec![gate_rank as u64, hidden as u64], make_f32(hidden * gate_rank, 0.05)));
                }
            }
        }

        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes()); // version 3
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(kv_entries.len() as u64).to_le_bytes());
        for (k, vtype, bytes) in &kv_entries {
            hdr.extend_from_slice(&(k.len() as u64).to_le_bytes());
            hdr.extend_from_slice(k.as_bytes());
            hdr.extend_from_slice(&vtype.to_le_bytes());
            hdr.extend_from_slice(bytes);
        }

        let align = 32usize;
        let mut data_buf = Vec::new();
        for (name, dims, vals) in &tensors {
            while data_buf.len() % align != 0 {
                data_buf.push(0u8);
            }
            let offset = data_buf.len() as u64;
            hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
            hdr.extend_from_slice(name.as_bytes());
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
            hdr.extend_from_slice(&offset.to_le_bytes());
            for &f in vals {
                data_buf.extend_from_slice(&f.to_le_bytes());
            }
        }
        while hdr.len() % align != 0 {
            hdr.push(0u8);
        }
        {
            let mut file = File::create(&gguf_path)?;
            file.write_all(&hdr)?;
            file.write_all(&data_buf)?;
        }

        let model = Self::load_from_gguf("inkling2-synthetic-gguf", &gguf_path)?;
        let ref_logits = model.reference_forward_f32(&[1, 2, 3])?;
        let _ = fs::remove_file(&gguf_path);
        Ok((model, ref_logits))
    }
}

impl LlmModel for Inkling2Model {
    fn info(&self) -> LlmModelInfo {
        let tc = &self.config.text_config;
        LlmModelInfo {
            model_id: self.model_id.clone(),
            arch: ArchitectureId::Inkling2Loop,
            vocab_size: tc.vocab_size,
            hidden_size: tc.hidden_size,
            num_hidden_layers: self.schedule.len(),
            max_position_embeddings: tc.model_max_length,
            has_vision: self.vision_tower.is_some(),
            has_speculative_drafter: self.dspark.is_some(),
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
        if self.dspark.is_some() {
            SpeculativeCapability::DSpark
        } else {
            SpeculativeCapability::None
        }
    }

    fn supported_hidden_taps(&self) -> &[HiddenTapKind] {
        &[HiddenTapKind::AttnResVisit, HiddenTapKind::PostFinalNorm]
    }

    fn make_llm_cache(&self, params: &LlmEffectiveParams) -> Box<dyn LlmCache> {
        let mut c = Inkling2Cache::new(&self.config.text_config, &self.schedule);
        c.set_max_context(params.max_context);
        Box::new(c)
    }

    fn forward_tokens_mode(
        &self,
        token_ids: &[u32],
        cache: &mut dyn LlmCache,
        is_speculative_verify: bool,
        logits_mode: LogitsMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError> {
        let ic = cache
            .as_any_mut()
            .downcast_mut::<Inkling2Cache>()
            .ok_or_else(|| {
                MlxError::InvalidArg("Inkling2Model requires Inkling2Cache".into())
            })?;
        let embeds = self.embed_inputs(token_ids, None)?;
        self.forward_embeddings_mode(&embeds, ic, is_speculative_verify, logits_mode, trace)
    }

    fn supports_gpu_token_array_forward(&self) -> bool {
        true
    }

    fn forward_token_array_mode(
        &self,
        token_ids: &MlxArray,
        cache: &mut dyn LlmCache,
        is_speculative_verify: bool,
        logits_mode: LogitsMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError> {
        let ic = cache
            .as_any_mut()
            .downcast_mut::<Inkling2Cache>()
            .ok_or_else(|| {
                MlxError::InvalidArg("Inkling2Model requires Inkling2Cache".into())
            })?;
        let n_toks = token_ids.size() as i32;
        let ids_2d = token_ids.reshape(&[1, n_toks])?.astype(Dtype::UInt32)?;
        let embeds = self.embed_norm.forward(&self.embed.forward(&ids_2d)?)?;
        self.forward_embeddings_mode(&embeds, ic, is_speculative_verify, logits_mode, trace)
    }

    fn encode_vision_image(&self, raw_bytes: &[u8]) -> Result<(MlxArray, usize), MlxError> {
        let vt = self.vision_tower.as_ref().ok_or_else(|| {
            MlxError::Core(CoreError::UnsupportedCapability(format!(
                "Inkling2Model `{}` loaded without vision_tower",
                self.model_id
            )))
        })?;
        let (pixel_values, grid_thw, num_tokens) =
            preprocess_inkling2_image_bytes(raw_bytes, &vt.config)?;
        let feats = vt.forward(&pixel_values, &[grid_thw])?;
        Ok((feats, num_tokens))
    }

    fn forward_multimodal_tokens_mode(
        &self,
        token_ids: &[u32],
        image_features: &[MlxArray],
        cache: &mut dyn LlmCache,
        logits_mode: LogitsMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError> {
        let ic = cache
            .as_any_mut()
            .downcast_mut::<Inkling2Cache>()
            .ok_or_else(|| {
                MlxError::InvalidArg("Inkling2Model requires Inkling2Cache".into())
            })?;
        let combined;
        let vis_opt = if image_features.is_empty() {
            None
        } else if image_features.len() == 1 {
            Some(&image_features[0])
        } else {
            let refs: Vec<&MlxArray> = image_features.iter().collect();
            combined = ops::concatenate(&refs, 0)?;
            Some(&combined)
        };
        let embeds = self.embed_inputs(token_ids, vis_opt)?;
        self.forward_embeddings_mode(&embeds, ic, false, logits_mode, trace)
    }

    fn rollback_cache(
        &self,
        cache: &mut dyn LlmCache,
        accepted: usize,
        num_drafts: usize,
    ) -> Result<(), MlxError> {
        let ic = cache
            .as_any_mut()
            .downcast_mut::<Inkling2Cache>()
            .ok_or_else(|| {
                MlxError::InvalidArg("Inkling2Model requires Inkling2Cache".into())
            })?;
        for visit in &mut ic.visits {
            visit.rollback(accepted, num_drafts)?;
        }
        Ok(())
    }

    fn speculative_max_draft_tokens(&self) -> usize {
        self.dspark
            .as_ref()
            .map(|d| d.config.max_draft_tokens())
            .unwrap_or(0)
    }

    fn make_speculative_state(
        &self,
        params: &LlmEffectiveParams,
    ) -> Option<Box<dyn SpeculativeDraftState>> {
        if !(params.dflash_enabled || params.mtp_enabled) {
            return None;
        }
        self.dspark
            .as_ref()
            .map(|d| Box::new(d.make_session()) as Box<dyn SpeculativeDraftState>)
    }

    fn observe_speculative_taps(
        &self,
        taps: &[HiddenTap],
        _token_ids: &[u32],
        committed_count: usize,
        state: &mut dyn SpeculativeDraftState,
    ) -> Result<(), MlxError> {
        let Some(ref dspark) = self.dspark else {
            return Ok(());
        };
        let sess = state
            .as_any_mut()
            .downcast_mut::<DSparkSession>()
            .ok_or_else(|| {
                MlxError::InvalidArg("Inkling2Model expected DSparkSession".into())
            })?;
        dspark.ingest_taps(taps, committed_count, sess)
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
        let dspark = self.dspark.as_ref().ok_or_else(|| {
            MlxError::Core(CoreError::UnsupportedCapability(
                "Inkling2Model has no loaded DSpark drafter".into(),
            ))
        })?;
        let sess = state
            .as_any()
            .downcast_ref::<DSparkSession>()
            .ok_or_else(|| {
                MlxError::InvalidArg("Inkling2Model expected DSparkSession".into())
            })?;
        dspark.propose_drafts(anchor_tok, max_drafts, history_gpu, sampling, rng_keys, sess)
    }
}

