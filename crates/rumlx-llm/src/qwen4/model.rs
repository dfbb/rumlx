//! Complete Qwen4-MoE text/multimodal backbone (`Qwen4Model`), hybrid layer caches,
//! static `ModelGraphSpec` builder, and zero-overhead `TraceRegistry` hooks.
//!
//! **Strict Norm Separation (v1.2 §6.1)**:
//! - Standard & grouped norms (`hc_norm`, `q_norm`, `k_norm`, `indexer.{q,k}_layernorm`,
//!   `ple.norm_{key,query,conv}`, `mtp.pre_fc_norm_{embedding,hidden}`):
//!   `RmsNorm` with `RmsNormConfig { zero_centered_unshifted: true, ... }`.
//! - All 30 Gated DeltaNet `linear_attn.norm`:
//!   independent 1-centered `RmsNormGated::from_weight(..., OutputGateAct::Sigmoid)` (**NEVER `+1`**!).

use std::collections::HashMap;
use std::path::Path;

use rumlx_core::{GraphEdge, GraphNode, ModelGraphSpec, TraceRegistry};
use rumlx_mlx::{
    DeltaNetCache, Dtype, Embedding, GatedDeltaNetConfig, GatedDeltaNetLayer, Linear,
    MaybeQuantizedEmbedding, MaybeQuantizedLinear, MlxArray, MlxError, MoeLayer, OutputGateAct,
    RmsNormGated, SafetensorsLoader, ops,
};

use crate::config::{LayerType, PreprocessorConfig, Qwen4MoeConfig, Qwen4TextConfig, ResolvedPleMode};
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::hc::{GatedResidual, expand_streams, inject_residual};
use crate::qwen4::mtp::{Qwen4MtpModule, load_moe_layer};
use crate::qwen4::ple::{PleCache, PleConfig, Qwen4PleLayer};
use crate::qwen4::qsa::{QsaAttention, QsaCache, QsaRopeInput};
use crate::qwen4::vision::Qwen4VisionTower;

// ============================================================================
// Static Architecture Graph & Node Index Map (Zero-Overhead Visualization)
// ============================================================================

/// Fixed node IDs inside [`ModelGraphSpec`] for lock-free O(1) `trace.inc_node(id)` calls.
#[derive(Debug, Clone)]
pub struct Qwen4GraphNodeIds {
    pub embed: usize,
    pub vision: Option<usize>,
    pub ple: Option<usize>,
    pub layers: Vec<usize>,
    pub lm_head: usize,
    pub mtp: Option<usize>,
}

/// Constructs the immutable static 40-layer Qwen4-MoE DAG served by `GET /api/graph`.
pub fn build_qwen4_graph_spec(
    model_id: &str,
    config: &Qwen4TextConfig,
    has_vision: bool,
    has_ple: bool,
    has_mtp: bool,
) -> (ModelGraphSpec, Qwen4GraphNodeIds) {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();

    let embed_id = 0usize;
    nodes.push(GraphNode {
        id: embed_id,
        label: "Token Embed + 4x HC".to_string(),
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
            label: "Vision ViT (27L)".to_string(),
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

    let ple_id = if has_ple {
        let id = nodes.len();
        let ple_layer_idx = config
            .ple_layer_ids
            .first()
            .map(|&v| v.saturating_sub(1) as usize)
            .unwrap_or(1);
        nodes.push(GraphNode {
            id,
            label: format!("PLE N-Gram (L{ple_layer_idx:02})"),
            stage: "ple".to_string(),
            layer_idx: Some(ple_layer_idx),
            layer_type: "ple_ngram".to_string(),
            num_experts: None,
            top_k: None,
        });
        Some(id)
    } else {
        None
    };

    let layer_types = config.effective_layer_types();
    let num_experts = Some(config.num_experts as usize);
    let top_k = Some(config.num_experts_per_tok as usize);
    let mut layer_ids = Vec::with_capacity(layer_types.len());
    let mut prev_id = embed_id;

    for (idx, &ltype) in layer_types.iter().enumerate() {
        if let Some(pid) = ple_id
            && config.has_ple_on_layer(idx)
        {
            edges.push(GraphEdge {
                from: prev_id,
                to: pid,
                label: Some("4-stream hc".to_string()),
            });
            prev_id = pid;
        }
        let id = nodes.len();
        let (label, type_tag) = match ltype {
            LayerType::LinearAttention => (
                format!("Layer {idx:02} DeltaNet + MoE"),
                "gated_deltanet".to_string(),
            ),
            LayerType::FullAttention => (
                format!("Layer {idx:02} QSA FullAttn + MoE"),
                "full_attn_qsa".to_string(),
            ),
        };
        nodes.push(GraphNode {
            id,
            label,
            stage: "decoder".to_string(),
            layer_idx: Some(idx),
            layer_type: type_tag,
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
        label: "HC Mixer + LM Head".to_string(),
        stage: "output".to_string(),
        layer_idx: None,
        layer_type: "lm_head".to_string(),
        num_experts: None,
        top_k: None,
    });
    edges.push(GraphEdge {
        from: prev_id,
        to: lm_head_id,
        label: Some("mix 4->1".to_string()),
    });

    let mtp_id = if has_mtp {
        let id = nodes.len();
        nodes.push(GraphNode {
            id,
            label: "MTP Draft Head (1L QSA+MoE)".to_string(),
            stage: "speculative".to_string(),
            layer_idx: None,
            layer_type: "mtp_head".to_string(),
            num_experts,
            top_k,
        });
        edges.push(GraphEdge {
            from: prev_id,
            to: id,
            label: Some("hc_hidden".to_string()),
        });
        Some(id)
    } else {
        None
    };

    let spec = ModelGraphSpec {
        model_id: model_id.to_string(),
        arch: "qwen4_moe".to_string(),
        nodes,
        edges,
    };
    let ids = Qwen4GraphNodeIds {
        embed: embed_id,
        vision: vision_id,
        ple: ple_id,
        layers: layer_ids,
        lm_head: lm_head_id,
        mtp: mtp_id,
    };
    (spec, ids)
}

// ============================================================================
// Hybrid Layer & Model Cache
// ============================================================================

#[derive(Debug, Clone, Default)]
pub struct DeltaNetLayerCache {
    pub deltanet: DeltaNetCache,
    pub ple: Option<PleCache>,
}

impl DeltaNetLayerCache {
    pub fn new(with_ple: bool) -> Self {
        Self {
            deltanet: DeltaNetCache::new(),
            ple: if with_ple {
                Some(PleCache::new())
            } else {
                None
            },
        }
    }

    pub fn reset(&mut self) {
        self.deltanet.reset();
        if let Some(p) = &mut self.ple {
            p.reset();
        }
    }

    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        Ok(Self {
            deltanet: self.deltanet.deep_copy()?,
            ple: match &self.ple {
                Some(p) => Some(p.deep_copy()?),
                None => None,
            },
        })
    }
}

#[derive(Debug, Clone)]
pub enum LayerCache {
    Linear(DeltaNetLayerCache),
    Full(QsaCache),
}

impl LayerCache {
    pub fn offset(&self) -> usize {
        match self {
            Self::Linear(c) => c.deltanet.step as usize,
            Self::Full(c) => c.offset(),
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::Linear(c) => c.reset(),
            Self::Full(c) => c.reset(),
        }
    }

    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        match self {
            Self::Linear(c) => Ok(Self::Linear(c.deep_copy()?)),
            Self::Full(c) => Ok(Self::Full(c.deep_copy()?)),
        }
    }
}

/// Complete hybrid backbone cache covering all 40 Qwen4 layers (30 DeltaNet + 10 QSA + Layer 1 PLE).
#[derive(Debug, Clone)]
pub struct Qwen4Cache {
    pub layers: Vec<LayerCache>,
    pub mrope_position_delta: i32,
    pub kv_bits: Option<i32>,
    /// Optional physical context ceiling enforced prior to every KV write.
    pub max_context: Option<usize>,
}

impl Qwen4Cache {
    pub fn new(config: &Qwen4TextConfig, kv_bits: Option<i32>) -> Self {
        let layer_types = config.effective_layer_types();
        let layers = layer_types
            .into_iter()
            .enumerate()
            .map(|(i, lt)| match lt {
                LayerType::LinearAttention => {
                    LayerCache::Linear(DeltaNetLayerCache::new(config.has_ple_on_layer(i)))
                }
                LayerType::FullAttention => LayerCache::Full(QsaCache::new(kv_bits)),
            })
            .collect();
        Self {
            layers,
            mrope_position_delta: 0,
            kv_bits,
            max_context: None,
        }
    }

    /// Configures a hard physical capacity limit on `self` and every Full-Attention KV layer.
    pub fn set_max_context(&mut self, max_context: usize) {
        self.max_context = Some(max_context);
        for layer in &mut self.layers {
            if let LayerCache::Full(qsa) = layer {
                qsa.kv.set_max_capacity(Some(max_context));
            }
        }
    }

    /// Validates that appending `new_tokens` will not exceed `self.max_context`.
    pub fn check_capacity(&self, new_tokens: usize) -> Result<(), MlxError> {
        if let Some(max_ctx) = self.max_context {
            let next = self.token_pos().saturating_add(new_tokens);
            if next > max_ctx {
                return Err(MlxError::InvalidArg(format!(
                    "Qwen4Cache physical capacity exceeded: token_pos ({}) + new_tokens ({new_tokens}) = {next} > max_context ({max_ctx})",
                    self.token_pos()
                )));
            }
        }
        Ok(())
    }

    /// Appends all live cache tensors (Full-Attn KV, QSA Indexer, DeltaNet, PLE) to `out`
    /// so chunked prefill can materialize every state group cleanly between chunks.
    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        for layer in &self.layers {
            match layer {
                LayerCache::Full(qsa) => qsa.collect_eval_arrays(out),
                LayerCache::Linear(dn) => {
                    dn.deltanet.collect_eval_arrays(out);
                    if let Some(p) = &dn.ple
                        && let Some(c) = &p.conv_state
                    {
                        out.push(c);
                    }
                }
            }
        }
    }

    pub fn token_pos(&self) -> usize {
        self.layers.first().map(LayerCache::offset).unwrap_or(0)
    }

    pub fn full_attn_kv_len(&self) -> usize {
        self.layers
            .iter()
            .find_map(|l| match l {
                LayerCache::Full(c) => Some(c.offset()),
                LayerCache::Linear(_) => None,
            })
            .unwrap_or(self.token_pos())
    }

    pub fn reset(&mut self) {
        for l in &mut self.layers {
            l.reset();
        }
        self.mrope_position_delta = 0;
    }

    pub fn estimated_nbytes(&self, config: &Qwen4TextConfig) -> u64 {
        let mut total = 0u64;
        for layer in &self.layers {
            match layer {
                LayerCache::Linear(c) => {
                    if let Some(s) = &c.deltanet.state {
                        total = total.saturating_add(s.nbytes() as u64);
                    }
                    if let Some(cv) = &c.deltanet.conv_state {
                        total = total.saturating_add(cv.nbytes() as u64);
                    }
                    if let Some(p) = &c.ple {
                        total = total.saturating_add(p.estimated_nbytes());
                    }
                }
                LayerCache::Full(c) => {
                    total = total.saturating_add(
                        c.kv.estimated_nbytes(config.num_key_value_heads, config.head_dim),
                    );
                    total = total.saturating_add(c.indexer.estimated_nbytes());
                }
            }
        }
        total
    }
}

// ============================================================================
// DecoderLayer & Qwen4Model
// ============================================================================

#[derive(Debug, Clone)]
pub enum AttentionBlock {
    Linear(GatedDeltaNetLayer),
    Full(QsaAttention),
}

#[derive(Debug, Clone)]
pub struct DecoderLayer {
    pub layer_idx: usize,
    pub layer_type: LayerType,
    pub attention: AttentionBlock,
    pub mlp: MoeLayer,
    pub attn_hyper_connection: GatedResidual,
    pub mlp_hyper_connection: GatedResidual,
}

impl DecoderLayer {
    pub fn new_dense(config: &Qwen4TextConfig, layer_idx: usize) -> Result<Self, MlxError> {
        let layer_types = config.effective_layer_types();
        let layer_type = layer_types[layer_idx];
        let attention = match layer_type {
            LayerType::LinearAttention => {
                let dn_cfg = deltanet_config_from_text(config)?;
                AttentionBlock::Linear(GatedDeltaNetLayer::new(dn_cfg)?)
            }
            LayerType::FullAttention => AttentionBlock::Full(QsaAttention::new_dense(
                config,
                config.rope_parameters.rope_theta,
                true,
            )?),
        };
        let mlp = MoeLayer::new_dense(
            config.hidden_size,
            config.num_experts,
            config.num_experts_per_tok,
            config.moe_intermediate_size,
            Some(config.shared_expert_intermediate_size),
            config.norm_topk_prob,
        )?;
        let attn_hyper_connection = GatedResidual::new_dense(config, true)?;
        let mlp_hyper_connection = GatedResidual::new_dense(config, true)?;
        Ok(Self {
            layer_idx,
            layer_type,
            attention,
            mlp,
            attn_hyper_connection,
            mlp_hyper_connection,
        })
    }

    pub fn load(
        loader: &SafetensorsLoader,
        layer_prefix: &str,
        config: &Qwen4TextConfig,
        layer_idx: usize,
        zero_centered_unshifted: bool,
    ) -> Result<Self, MlxError> {
        let layer_types = config.effective_layer_types();
        let layer_type = layer_types[layer_idx];

        let attention = match layer_type {
            LayerType::LinearAttention => {
                let p = format!("{layer_prefix}.linear_attn");
                let dn_cfg = deltanet_config_from_text(config)?;
                // HARD INVARIANT: 30 DeltaNet layers use 1-centered RmsNormGated(Sigmoid) — NEVER +1!
                let norm = RmsNormGated::from_weight(
                    loader.load_tensor(&format!("{p}.norm.weight"))?,
                    config.rms_norm_eps,
                    dn_cfg.gate_act,
                );
                let dn = GatedDeltaNetLayer::from_parts(
                    dn_cfg,
                    loader.load_linear(&format!("{p}.in_proj_qkv"))?,
                    loader.load_linear(&format!("{p}.in_proj_z"))?,
                    loader.load_linear(&format!("{p}.in_proj_a"))?,
                    loader.load_linear(&format!("{p}.in_proj_b"))?,
                    loader.load_tensor(&format!("{p}.conv1d.weight"))?,
                    loader.load_tensor(&format!("{p}.A_log"))?,
                    loader.load_tensor(&format!("{p}.dt_bias"))?,
                    norm,
                    loader.load_linear(&format!("{p}.out_proj"))?,
                )?;
                AttentionBlock::Linear(dn)
            }
            LayerType::FullAttention => AttentionBlock::Full(QsaAttention::load(
                loader,
                &format!("{layer_prefix}.self_attn"),
                config,
                config.rope_parameters.rope_theta,
                zero_centered_unshifted,
            )?),
        };

        let mlp = load_moe_layer(
            loader,
            &format!("{layer_prefix}.mlp"),
            config.num_experts,
            config.num_experts_per_tok,
            config.norm_topk_prob,
        )?;
        let attn_hyper_connection = GatedResidual::load(
            loader,
            &format!("{layer_prefix}.attn_hyper_connection"),
            config,
            true,
            zero_centered_unshifted,
        )?;
        let mlp_hyper_connection = GatedResidual::load(
            loader,
            &format!("{layer_prefix}.mlp_hyper_connection"),
            config,
            true,
            zero_centered_unshifted,
        )?;

        Ok(Self {
            layer_idx,
            layer_type,
            attention,
            mlp,
            attn_hyper_connection,
            mlp_hyper_connection,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        hidden_states: &MlxArray,
        ple_host_ids: Option<&[i64]>,
        ple_layer: Option<&Qwen4PleLayer>,
        cache: &mut LayerCache,
        mrope_cos_sin: Option<(&MlxArray, &MlxArray)>,
        mrope_position_delta: i32,
        capture_verify: bool,
        trace: Option<&TraceRegistry>,
        layer_node_id: usize,
        ple_node_id: Option<usize>,
    ) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
        // 1. Optional PLE residual before attn_hyper_connection (Layer 1)
        let h = if let (Some(ple), Some(ids)) = (ple_layer, ple_host_ids) {
            if let (Some(tr), Some(pid)) = (trace, ple_node_id) {
                tr.inc_node(pid);
            }
            let ple_cache = match cache {
                LayerCache::Linear(c) => c.ple.get_or_insert_with(PleCache::new),
                LayerCache::Full(_) => {
                    return Err(MlxError::InvalidArg(
                        "PLE is only supported on linear_attention layers".into(),
                    ));
                }
            };
            let delta = ple.forward_with_host_ids(hidden_states, ids, Some(ple_cache), capture_verify)?;
            hidden_states.add(&delta)?
        } else {
            hidden_states.clone()
        };

        if let Some(tr) = trace {
            tr.inc_node(layer_node_id);
        }

        // 2. Attention branch with 4-stream hyper-connection
        let (attn_in, attn_inject) = self.attn_hyper_connection.forward_branch(&h)?;
        let attn_out = match (&self.attention, cache) {
            (AttentionBlock::Linear(dn), LayerCache::Linear(c)) => {
                dn.forward_with_snapshot(&attn_in, &mut c.deltanet, capture_verify)?
            }
            (AttentionBlock::Full(qsa), LayerCache::Full(c)) => {
                let rope_input = match mrope_cos_sin {
                    Some((cos, sin)) => QsaRopeInput::MRope { cos, sin },
                    None => QsaRopeInput::Offset(c.kv.offset() as i32 + mrope_position_delta),
                };
                qsa.forward_with_options(
                    &attn_in,
                    c,
                    rope_input,
                    mrope_position_delta,
                    capture_verify,
                )?
            }
            _ => {
                return Err(MlxError::InvalidArg(format!(
                    "cache/layer type mismatch at layer {}",
                    self.layer_idx
                )));
            }
        };
        let h = inject_residual(&h, &attn_out, &attn_inject)?;

        // 3. MoE MLP branch with 4-stream hyper-connection (ZERO inter-layer eval!)
        let (mlp_in, mlp_inject) = self.mlp_hyper_connection.forward_branch(&h)?;
        let moe_out = self.mlp.forward_with_indices(&mlp_in)?;
        let h_out = inject_residual(&h, &moe_out.hidden, &mlp_inject)?;

        let tracked_experts = if trace.is_some_and(TraceRegistry::expert_tracing_enabled) {
            Some(moe_out.topk_indices)
        } else {
            None
        };

        Ok((h_out, tracked_experts))
    }
}

fn deltanet_config_from_text(cfg: &Qwen4TextConfig) -> Result<GatedDeltaNetConfig, MlxError> {
    let gate_act = OutputGateAct::from_name(cfg.effective_output_gate_type())?;
    Ok(GatedDeltaNetConfig {
        hidden_size: cfg.hidden_size,
        num_k_heads: cfg.linear_num_key_heads,
        num_v_heads: cfg.linear_num_value_heads,
        key_head_dim: cfg.linear_key_head_dim,
        value_head_dim: cfg.linear_value_head_dim,
        conv_kernel_size: cfg.linear_conv_kernel_dim,
        rms_norm_eps: cfg.rms_norm_eps,
        gate_act,
    })
}

/// Controls which sequence positions have `hyper_connection_mixer` + `lm_head` evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitsMode {
    /// Compute logits for every position `[B, L, vocab_size]` (used by MTP verification windows and tests).
    AllTokens,
    /// Compute logits only for the final token `hidden[:, -1:, :]` (`[B, 1, vocab_size]`),
    /// avoiding multi-GiB `[B, L, 248320]` prefill allocations.
    LastTokenOnly,
    /// Skip `hyper_connection_mixer` and `lm_head` completely (used for intermediate prefill chunks).
    Skip,
}

/// Output of a forward pass through [`Qwen4Model`].
#[derive(Debug, Clone)]
pub struct ForwardOutput {
    /// Vocabulary logits (`[B, L, V]`, `[B, 1, V]`, or empty `[B, 0, V]` depending on [`LogitsMode`]).
    pub logits: MlxArray,
    /// Post-mixer single-stream hidden states (`[B, L, H]`, `[B, 1, H]`, or `[B, 0, H]`).
    pub hidden_states: MlxArray,
    /// Pre-mixer 4-stream hyper-connection hidden states `[B, L, hc_count * hidden_size]`
    /// (fed to MTP head / `Qwen4SpeculativeWindow` target replay).
    pub hc_hidden: MlxArray,
    /// Lazy `(graph_node_id, topk_indices)` pairs populated ONLY when
    /// `trace.expert_tracing_enabled() == true` so callers evaluate them in the step's
    /// natural `eval()` with zero inter-layer GPU sync barriers.
    pub expert_indices: Vec<(usize, MlxArray)>,
}

/// Complete Qwen4-MoE model including backbone, Layer-1 PLE, 1-layer hybrid MTP,
/// optional Vision ViT tower, and optional DFlash2 drafter.
pub struct Qwen4Model {
    pub config: Qwen4MoeConfig,
    pub embed_tokens: MaybeQuantizedEmbedding,
    pub layers: Vec<DecoderLayer>,
    pub hyper_connection_mixer: GatedResidual,
    pub lm_head: Option<MaybeQuantizedLinear>,
    pub ple_layers: HashMap<usize, Qwen4PleLayer>,
    pub mtp: Option<Qwen4MtpModule>,
    pub vision_tower: Option<Qwen4VisionTower>,
    pub dflash: Option<DFlash2DraftModel>,
    pub mtp_hidden_layer_idx: Option<usize>,
    pub graph_ids: Qwen4GraphNodeIds,
    pub graph_spec: ModelGraphSpec,
}

impl Qwen4Model {
    /// Builds a tiny synthetic `Qwen4Model` with dense random weights (for fast unit tests).
    pub fn new_synthetic(
        model_id: &str,
        config: Qwen4MoeConfig,
        with_ple: bool,
        with_mtp: bool,
    ) -> Result<Self, MlxError> {
        let tc = &config.text_config;
        let embed_w = ops::random_normal(
            &[tc.vocab_size, tc.hidden_size],
            Dtype::Float32,
            0.0,
            0.05,
            None,
        )?;
        let embed_tokens = MaybeQuantizedEmbedding::Dense(Embedding::from_weight(embed_w));

        let mut layers = Vec::with_capacity(tc.num_hidden_layers as usize);
        for i in 0..tc.num_hidden_layers as usize {
            layers.push(DecoderLayer::new_dense(tc, i)?);
        }
        let hyper_connection_mixer = GatedResidual::new_dense(tc, false)?;
        let lm_head = if !config.tie_word_embeddings {
            Some(MaybeQuantizedLinear::Dense(Linear::new(
                tc.hidden_size,
                tc.vocab_size,
                false,
            )?))
        } else {
            None
        };

        let mut ple_layers = HashMap::new();
        if with_ple {
            for &one_based in &tc.ple_layer_ids {
                if one_based >= 1 {
                    let layer_idx = (one_based - 1) as usize;
                    let ple_cfg = PleConfig::from_text_config(tc, layer_idx)?;
                    ple_layers.insert(layer_idx, Qwen4PleLayer::new_synthetic(ple_cfg)?);
                }
            }
        }

        let mtp = if with_mtp {
            Some(Qwen4MtpModule::new_dense(tc)?)
        } else {
            None
        };
        let mtp_hidden_layer_idx = tc
            .mtp
            .as_ref()
            .and_then(|m| m.mtp_use_hidden_state_from_layer)
            .map(|i| i as usize);

        let (graph_spec, graph_ids) =
            build_qwen4_graph_spec(model_id, tc, false, !ple_layers.is_empty(), mtp.is_some());

        Ok(Self {
            config,
            embed_tokens,
            layers,
            hyper_connection_mixer,
            lm_head,
            ple_layers,
            mtp,
            vision_tower: None,
            dflash: None,
            mtp_hidden_layer_idx,
            graph_ids,
            graph_spec,
        })
    }

    /// Loads `Qwen4-35B-A3B` (mixed-precision `oQ6e` / `oQ4e` / BF16) from `model_dir`
    /// using mmap-backed [`SafetensorsLoader`].
    ///
    /// - When `ple_mode == ResolvedPleMode::Ssd`: NEVER loads the 128 PLE n-gram shards into RAM.
    /// - When `ple_mode == ResolvedPleMode::Off`: skips PLE completely.
    /// - When `language_only == true`: skips `vision_tower.*` completely.
    pub fn load_from_dir(
        model_id: &str,
        model_dir: &Path,
        ple_mode: ResolvedPleMode,
        language_only: bool,
        enable_mtp: bool,
        enable_dflash: bool,
    ) -> Result<Self, MlxError> {
        let config = Qwen4MoeConfig::from_model_dir(model_dir)
            .map_err(|e| MlxError::InvalidArg(format!("failed to parse Qwen4 config.json: {e}")))?;
        let tc = &config.text_config;

        let loader = SafetensorsLoader::open(model_dir)?;
        let (model_prefix, lm_head_prefix) = detect_weight_prefixes(&loader);
        let zero_centered_unshifted = detect_zero_centered_norms(&loader);

        tracing::info!(
            model_dir = %model_dir.display(),
            model_prefix,
            lm_head_prefix,
            zero_centered_unshifted,
            ?ple_mode,
            language_only,
            enable_mtp,
            "loading Qwen4-MoE weights"
        );

        let embed_tokens = loader.load_embedding(&format!("{model_prefix}.embed_tokens"))?;
        let hyper_connection_mixer = GatedResidual::load(
            &loader,
            &format!("{model_prefix}.hyper_connection_mixer"),
            tc,
            false,
            zero_centered_unshifted,
        )?;
        let lm_head = if !config.tie_word_embeddings
            && loader.contains(&format!("{lm_head_prefix}.weight"))
        {
            Some(loader.load_linear(lm_head_prefix)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(tc.num_hidden_layers as usize);
        for i in 0..tc.num_hidden_layers as usize {
            let layer_prefix = format!("{model_prefix}.layers.{i}");
            layers.push(DecoderLayer::load(
                &loader,
                &layer_prefix,
                tc,
                i,
                zero_centered_unshifted,
            )?);
        }

        let mut ple_layers = HashMap::new();
        if ple_mode != ResolvedPleMode::Off {
            for &one_based in &tc.ple_layer_ids {
                if one_based >= 1 {
                    let layer_idx = (one_based - 1) as usize;
                    let ple_prefix = format!("{model_prefix}.layers.{layer_idx}.ple");
                    if loader.contains(&format!("{ple_prefix}.key_proj.weight")) {
                        let ple_cfg = PleConfig::from_text_config(tc, layer_idx)?;
                        let ple = Qwen4PleLayer::load(
                            &loader,
                            &ple_prefix,
                            ple_cfg,
                            ple_mode,
                            zero_centered_unshifted,
                        )?;
                        ple_layers.insert(layer_idx, ple);
                    }
                }
            }
        }

        let mtp = if enable_mtp {
            Qwen4MtpModule::load(&loader, tc, zero_centered_unshifted)?
        } else {
            None
        };

        let vision_tower = if !language_only
            && loader.contains("vision_tower.patch_embed.proj.weight")
            && let Some(vcfg) = config.vision_config.clone()
        {
            let preproc = PreprocessorConfig::load_or_default(model_dir);
            Some(Qwen4VisionTower::load(&loader, vcfg, preproc)?)
        } else {
            None
        };

        let dflash = if enable_dflash {
            DFlash2DraftModel::load_if_present(model_dir)?
        } else {
            None
        };

        let mtp_hidden_layer_idx = tc
            .mtp
            .as_ref()
            .and_then(|m| m.mtp_use_hidden_state_from_layer)
            .map(|i| i as usize);

        let (graph_spec, graph_ids) = build_qwen4_graph_spec(
            model_id,
            tc,
            vision_tower.is_some(),
            !ple_layers.is_empty(),
            mtp.is_some(),
        );

        rumlx_mlx::clear_cache()?;

        Ok(Self {
            config,
            embed_tokens,
            layers,
            hyper_connection_mixer,
            lm_head,
            ple_layers,
            mtp,
            vision_tower,
            dflash,
            mtp_hidden_layer_idx,
            graph_ids,
            graph_spec,
        })
    }

    pub fn make_cache(&self, kv_bits: Option<i32>) -> Qwen4Cache {
        Qwen4Cache::new(&self.config.text_config, kv_bits)
    }

    pub fn make_mtp_cache(&self, kv_bits: Option<i32>) -> Option<Vec<QsaCache>> {
        self.mtp.as_ref().map(|m| m.make_cache(kv_bits))
    }

    pub fn embed_tokens(&self, token_ids: &MlxArray) -> Result<MlxArray, MlxError> {
        self.embed_tokens.forward(token_ids)
    }

    pub fn apply_lm_head(&self, hidden: &MlxArray) -> Result<MlxArray, MlxError> {
        match &self.lm_head {
            Some(head) => head.forward(hidden),
            None => self.embed_tokens.as_linear(hidden),
        }
    }

    /// Forward pass from token IDs (`host_ids` for `B = 1` sequence) returning full-window logits,
    /// post-mixer hidden states, pre-mixer 4-stream `hc_hidden`, and lazy MoE expert indices.
    pub fn forward_tokens(
        &self,
        token_ids: &[u32],
        cache: &mut Qwen4Cache,
        capture_verify: bool,
        trace: Option<&TraceRegistry>,
    ) -> Result<ForwardOutput, MlxError> {
        self.forward_tokens_with_logits_mode(
            token_ids,
            cache,
            capture_verify,
            LogitsMode::AllTokens,
            trace,
        )
    }

    /// Forward pass from token IDs computing `lm_head` ONLY for the last token (`[1, 1, V]`).
    pub fn forward_tokens_last_logits(
        &self,
        token_ids: &[u32],
        cache: &mut Qwen4Cache,
        trace: Option<&TraceRegistry>,
    ) -> Result<ForwardOutput, MlxError> {
        self.forward_tokens_with_logits_mode(
            token_ids,
            cache,
            false,
            LogitsMode::LastTokenOnly,
            trace,
        )
    }

    /// Forward pass from token IDs with explicit [`LogitsMode`].
    pub fn forward_tokens_with_logits_mode(
        &self,
        token_ids: &[u32],
        cache: &mut Qwen4Cache,
        capture_verify: bool,
        logits_mode: LogitsMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<ForwardOutput, MlxError> {
        let ids_i32: Vec<i32> = token_ids.iter().map(|&t| t as i32).collect();
        let ids_i64: Vec<i64> = token_ids.iter().map(|&t| t as i64).collect();
        let ids_arr = MlxArray::from_slice_i32(&ids_i32, &[1, ids_i32.len() as i32])?;
        if let Some(tr) = trace {
            tr.inc_node(self.graph_ids.embed);
        }
        let inputs_embeds = self.embed_tokens(&ids_arr)?;
        self.forward_embeddings_with_logits_mode(
            &inputs_embeds,
            Some(&ids_i64),
            cache,
            None,
            capture_verify,
            logits_mode,
            trace,
        )
    }

    /// Forward pass from pre-computed `inputs_embeds` `[B, L, H]` returning full-window logits
    /// (supports multimodal spliced visual embeddings + 3D interleaved M-RoPE `(cos, sin)`).
    pub fn forward_embeddings(
        &self,
        inputs_embeds: &MlxArray,
        ple_host_ids: Option<&[i64]>,
        cache: &mut Qwen4Cache,
        mrope_cos_sin: Option<(&MlxArray, &MlxArray)>,
        capture_verify: bool,
        trace: Option<&TraceRegistry>,
    ) -> Result<ForwardOutput, MlxError> {
        self.forward_embeddings_with_logits_mode(
            inputs_embeds,
            ple_host_ids,
            cache,
            mrope_cos_sin,
            capture_verify,
            LogitsMode::AllTokens,
            trace,
        )
    }

    /// Forward pass from pre-computed `inputs_embeds` `[B, L, H]` with explicit [`LogitsMode`]
    /// and pre-write physical KV capacity enforcement.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_embeddings_with_logits_mode(
        &self,
        inputs_embeds: &MlxArray,
        ple_host_ids: Option<&[i64]>,
        cache: &mut Qwen4Cache,
        mrope_cos_sin: Option<(&MlxArray, &MlxArray)>,
        capture_verify: bool,
        logits_mode: LogitsMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<ForwardOutput, MlxError> {
        if cache.layers.len() != self.layers.len() {
            return Err(MlxError::InvalidArg(format!(
                "Qwen4Cache has {} layers, expected {}",
                cache.layers.len(),
                self.layers.len()
            )));
        }
        let batch = inputs_embeds.dim(0);
        let seq_len = inputs_embeds.dim(1);
        cache.check_capacity(seq_len as usize)?;

        let mut h = expand_streams(inputs_embeds, self.config.text_config.hc_count)?;
        let mut captured_pre_mixer: Option<MlxArray> = None;
        let mrope_delta = cache.mrope_position_delta;
        let mut expert_indices = Vec::new();

        for (i, (layer, layer_cache)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate()
        {
            let ple = self.ple_layers.get(&i);
            let node_id = self.graph_ids.layers[i];
            let (h_next, topk_opt) = layer.forward(
                &h,
                ple_host_ids,
                ple,
                layer_cache,
                mrope_cos_sin,
                mrope_delta,
                capture_verify,
                trace,
                node_id,
                self.graph_ids.ple,
            )?;
            h = h_next;
            if let Some(topk) = topk_opt {
                expert_indices.push((node_id, topk));
            }
            if self.mtp_hidden_layer_idx == Some(i) {
                captured_pre_mixer = Some(h.clone());
            }
        }

        let hc_hidden = captured_pre_mixer.unwrap_or_else(|| h.clone());
        let (hidden_states, logits) = match logits_mode {
            LogitsMode::AllTokens => {
                if let Some(tr) = trace {
                    tr.inc_node(self.graph_ids.lm_head);
                }
                let hidden_states = self.hyper_connection_mixer.forward_mix(&h)?;
                let logits = self.apply_lm_head(&hidden_states)?;
                (hidden_states, logits)
            }
            LogitsMode::LastTokenOnly => {
                if let Some(tr) = trace {
                    tr.inc_node(self.graph_ids.lm_head);
                }
                let h_last = if seq_len > 1 {
                    h.slice_axis(1, seq_len - 1, seq_len)?
                } else {
                    h
                };
                let hidden_last = self.hyper_connection_mixer.forward_mix(&h_last)?;
                let logits = self.apply_lm_head(&hidden_last)?;
                (hidden_last, logits)
            }
            LogitsMode::Skip => {
                let dt = h.dtype();
                let empty_h = MlxArray::zeros(&[batch, 0, self.config.text_config.hidden_size], dt)?;
                let empty_l = MlxArray::zeros(&[batch, 0, self.config.text_config.vocab_size], dt)?;
                (empty_h, empty_l)
            }
        };

        Ok(ForwardOutput {
            logits,
            hidden_states,
            hc_hidden,
            expert_indices,
        })
    }

    /// Rolls back all backbone layer caches (30 DeltaNet + Layer-1 PLE + 10 Full-Attn KV &
    /// QSA Indexer) after a speculative verify window of length `num_drafts + 1` in which
    /// `accepted` draft tokens (`0..=num_drafts`) were accepted.
    pub fn rollback_backbone_cache(
        &self,
        cache: &mut Qwen4Cache,
        accepted: usize,
        num_drafts: usize,
    ) -> Result<(), MlxError> {
        if accepted > num_drafts {
            return Err(MlxError::InvalidArg(format!(
                "rollback_backbone_cache accepted ({accepted}) > num_drafts ({num_drafts})"
            )));
        }
        let rejected = num_drafts - accepted;
        let mrope_delta = cache.mrope_position_delta;

        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            match (&layer.attention, layer_cache) {
                (AttentionBlock::Linear(_), LayerCache::Linear(dn_layer_cache)) => {
                    if dn_layer_cache.deltanet.speculative_snapshot.is_some() {
                        dn_layer_cache.deltanet.rollback(accepted)?;
                    }
                    if let Some(ple_cache) = dn_layer_cache.ple.as_mut()
                        && ple_cache.speculative_snapshot.is_some()
                    {
                        ple_cache.rollback(accepted)?;
                    }
                }
                (AttentionBlock::Full(qsa), LayerCache::Full(qsa_cache)) => {
                    qsa_cache.kv.trim(rejected);
                    if let Some(indexer) = &qsa.indexer
                        && qsa_cache.indexer.speculative_snapshot.is_some()
                    {
                        indexer.rollback_cache(&mut qsa_cache.indexer, accepted, mrope_delta)?;
                    }
                }
                _ => {
                    return Err(MlxError::InvalidArg(format!(
                        "cache/layer mismatch during rollback at layer {}",
                        layer.layer_idx
                    )));
                }
            }
        }
        Ok(())
    }
}

fn detect_weight_prefixes(loader: &SafetensorsLoader) -> (&'static str, &'static str) {
    let model_prefix = if loader
        .keys()
        .any(|k| k.starts_with("language_model.model."))
    {
        "language_model.model"
    } else if loader
        .keys()
        .any(|k| k.starts_with("model.language_model."))
    {
        "model.language_model"
    } else {
        "model"
    };

    let lm_head_prefix = if loader.contains("language_model.lm_head.weight") {
        "language_model.lm_head"
    } else {
        "lm_head"
    };

    (model_prefix, lm_head_prefix)
}

fn detect_zero_centered_norms(loader: &SafetensorsLoader) -> bool {
    loader.keys().any(|k| {
        k.starts_with("model.language_model.")
            || k.starts_with("language_model.")
            || k.ends_with("block_inject_weight.weight")
    })
}
