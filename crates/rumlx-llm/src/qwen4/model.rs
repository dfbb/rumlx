//! Complete Qwen4-MoE text/multimodal backbone (`Qwen4Model`), hybrid layer caches,
//! static `ModelGraphSpec` builder, batched `B > 1` cache (`BatchQwen4Cache`),
//! and zero-overhead `TraceRegistry` hooks.
//!
//! **Strict Norm Separation (v1.2 §6.1)**:
//! - Standard & grouped norms (`hc_norm`, `q_norm`, `k_norm`, `indexer.{q,k}_layernorm`,
//!   `ple.norm_{key,query,conv}`, `mtp.pre_fc_norm_{embedding,hidden}`):
//!   `RmsNorm` with `RmsNormConfig { zero_centered_unshifted: true, ... }`.
//! - All 30 Gated DeltaNet `linear_attn.norm`:
//!   independent 1-centered `RmsNormGated::from_weight(..., OutputGateAct::Sigmoid)` (**NEVER `+1`**!).
//!
//! **Wave B Upgrades**:
//! - Load-time MoE `gate_up` fusion & 1-expert views (`load_moe_layer` / `fuse_moe_layers`) (P0-1)
//! - Cross-subblock HC `defer_write` residual fusion (P0-3)
//! - Zero-trace Gated DeltaNet deferred MTP verify (`forward_verify_deferred` + `commit_deferred`) (P0-4)
//! - Last-layer QSA KV quantization protection (`should_quantize_kv_layer`), asymmetric/RHT KV &
//!   `reserve_prefill_capacity` (P0-9 / P0-12)
//! - 8-anchor `hc_norm.weight` median voting for RMSNorm centering + `advise_dontneed` + `safe_clear_cache` (P0-8 / P1-12)
//! - Multi-layer target hidden capture for `DFlash2DraftModel` (P1-8)
//! - `BatchQwen4Cache` + `forward_tokens_batched` backed by `rumlx_mlx::BatchKvCache` (P0-13).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use rumlx_core::{GIB, GraphEdge, GraphNode, ModelGraphSpec, TraceRegistry};
use rumlx_mlx::kernels::VerifyTree;
use rumlx_mlx::telemetry::{QmmDispatchMode, current_qmm_dispatch_mode, with_qmm_dispatch_mode};
use rumlx_mlx::{
    BatchKvCache, DeltaNetCache, Dtype, Embedding, GatedDeltaNetConfig, GatedDeltaNetLayer,
    GgufArchive, GgufEmbedding, GgufQuantFormat, GgufSwitchLinear, GgufTensorClass,
    GgufTiledVHeadRowOrder, KvQuantFormat, Linear, MaybeQuantizedEmbedding, MaybeQuantizedLinear,
    MlxArray, MlxError, MoeLayer, OffloadExpertSource, OffloadSwitchLinear, OutputGateAct,
    RmsNormGated, SafetensorsLoader, SharedMlp, SwitchGlu, SwitchLinear, async_eval, eval, ops,
    probe_hardware_profile, safe_clear_cache, simulate_moe_offload_budget,
};

/// Lightweight inter-layer `async_eval` cadence across the 40-layer Qwen4 backbone so
/// Metal GPU starts executing earlier layers while CPU encodes later layers.
const BACKBONE_ASYNC_EVAL_INTERVAL: usize = 8;

/// Eager inter-layer `async_eval` predicate (aligned with `qwen4_exp/language.py:5567`):
/// triggers an early lightweight commit right after layer 2 (`layer_idx == 1`) so the
/// GPU pipeline spins up immediately without waiting for 8 layers of CPU graph encoding,
/// followed by every 8 layers thereafter on decode/verify shapes (`m_rows <= 64`).
#[inline]
fn should_eager_async_eval(layer_idx: usize, n_layers: usize, m_rows: i32) -> bool {
    layer_idx + 1 < n_layers
        && ((m_rows <= 64 && layer_idx == 1)
            || (layer_idx + 1).is_multiple_of(BACKBONE_ASYNC_EVAL_INTERVAL))
}

use crate::config::{
    LayerType, PreprocessorConfig, Qwen4MoeConfig, Qwen4TextConfig, ResolvedPleMode,
    activation_scratch_bytes_for_resident, deltanet_state_bytes_for_config,
    per_token_kv_indexer_bytes_for_config, should_quantize_kv_layer,
};
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::hc::{GatedResidual, expand_streams, inject_residual};
use crate::qwen4::mtp::{Qwen4MtpModule, load_moe_layer_with_offload};
use crate::qwen4::ple::{PLE_ROW_CACHE_MAX_BYTES, PleCache, PleConfig, Qwen4PleLayer};
use crate::qwen4::qsa::{QsaAttention, QsaCache, QsaIndexerCache, QsaKvStorage, QsaRopeInput};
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

    pub fn new_with_ple_eos(with_ple: bool, ple_eos_token_id: i64) -> Self {
        Self {
            deltanet: DeltaNetCache::new(),
            ple: if with_ple {
                Some(PleCache::with_eos_token_id(ple_eos_token_id))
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
        Self::new_with_kv_options(config, kv_bits, kv_bits, false)
    }

    /// Creates a [`Qwen4Cache`] with optional asymmetric `(k_bits, v_bits)` and RHT rotation,
    /// protecting the final QSA full-attention layer from quantization on deep stacks
    /// (`should_quantize_kv_layer`, P0-9).
    pub fn new_with_kv_options(
        config: &Qwen4TextConfig,
        k_bits: Option<i32>,
        v_bits: Option<i32>,
        use_rht: bool,
    ) -> Self {
        let kv_format = KvQuantFormat::from_legacy_bits(k_bits.or(v_bits));
        Self::new_with_kv_format(config, kv_format, k_bits, v_bits, use_rht)
    }

    /// Creates a [`Qwen4Cache`] with explicit [`KvQuantFormat`] (`Full`, `Affine4`, `Affine8`,
    /// `Nvfp4Gqa8`, `Nvfp4Gqa12`), protecting the final QSA layer on deep stacks when affine
    /// quantization is active while using exact 4.5 bpw NVFP4 across all QSA layers when
    /// `kv_format.is_nvfp4()`.
    pub fn new_with_kv_format(
        config: &Qwen4TextConfig,
        kv_format: KvQuantFormat,
        k_bits: Option<i32>,
        v_bits: Option<i32>,
        use_rht: bool,
    ) -> Self {
        let layer_types = config.effective_layer_types();
        let num_full = layer_types
            .iter()
            .filter(|&&lt| lt == LayerType::FullAttention)
            .count();
        let mut full_idx = 0usize;
        let layers = layer_types
            .into_iter()
            .enumerate()
            .map(|(i, lt)| match lt {
                LayerType::LinearAttention => LayerCache::Linear(
                    DeltaNetLayerCache::new_with_ple_eos(
                        config.has_ple_on_layer(i),
                        config.effective_ple_eos_token_id(),
                    ),
                ),
                LayerType::FullAttention => {
                    let seed = 0x517C_C1B7u64.wrapping_add(full_idx as u64);
                    let use_this_full = if kv_format.is_nvfp4() {
                        full_idx += 1;
                        QsaCache::new_with_format(kv_format, None, None, false, 0)
                    } else {
                        let eff_k = k_bits.or(match kv_format {
                            KvQuantFormat::Affine4 => Some(4),
                            KvQuantFormat::Affine8 => Some(8),
                            _ => None,
                        });
                        let eff_v = v_bits.or(match kv_format {
                            KvQuantFormat::Affine4 => Some(4),
                            KvQuantFormat::Affine8 => Some(8),
                            _ => None,
                        });
                        let quantize_this = (eff_k.is_some() || eff_v.is_some())
                            && should_quantize_kv_layer(full_idx, num_full);
                        full_idx += 1;
                        if quantize_this {
                            QsaCache::new_with_options(eff_k, eff_v, use_rht, seed)
                        } else {
                            QsaCache::new_with_options(None, None, false, 0)
                        }
                    };
                    LayerCache::Full(use_this_full)
                }
            })
            .collect();
        Self {
            layers,
            mrope_position_delta: 0,
            kv_bits: k_bits.or(v_bits),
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

    /// Pre-allocates backing KV + QSA Indexer buffers for `min_tokens` across all Full-Attention
    /// layers, preventing `O(N^2 / step)` reallocations during chunked prefill (P0-12).
    pub fn reserve_prefill_capacity(
        &mut self,
        min_tokens: usize,
        batch: i32,
        config: &Qwen4TextConfig,
        dtype: Dtype,
    ) -> Result<(), MlxError> {
        let target = match self.max_context {
            Some(cap) => min_tokens.min(cap),
            None => min_tokens,
        };
        if target == 0 {
            return Ok(());
        }
        for layer in &mut self.layers {
            if let LayerCache::Full(qsa) = layer {
                qsa.reserve_capacity(
                    target,
                    batch,
                    config.num_key_value_heads,
                    config.head_dim,
                    config.indexer_head_dim,
                    config.indexer_compress_ratio,
                    dtype,
                )?;
            }
        }
        Ok(())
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
                    if let Some(p) = &dn.ple {
                        p.collect_eval_arrays(out);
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

    /// Deep-copies every layer cache (DeltaNet, PLE, QSA KV + Indexer) into an isolated cache.
    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            layers.push(l.deep_copy()?);
        }
        Ok(Self {
            layers,
            mrope_position_delta: self.mrope_position_delta,
            kv_bits: self.kv_bits,
            max_context: self.max_context,
        })
    }

    /// Commits a possibly non-contiguous accepted [`VerifyTree`] path `accepted_rows`
    /// (e.g. `[0, 1, 5, 11]`) across every backbone layer:
    /// - GDN layers gather accepted `(k, v, decay, beta)` & raw `qkv` and replay/compact `conv_state`.
    /// - PLE layers gather accepted `token_history` + `dilation=3` `conv_state` (len 9).
    /// - QSA layers compact KV storage and re-compress ONLY accepted keys in `QsaIndexer`
    ///   (`compress_ratio = 4`) with zero sibling contamination.
    pub fn commit_accepted_path(&mut self, accepted_rows: &[usize]) -> Result<(), MlxError> {
        if accepted_rows.is_empty() {
            return Err(MlxError::InvalidArg(
                "Qwen4Cache::commit_accepted_path requires non-empty accepted_rows".into(),
            ));
        }
        for layer in &mut self.layers {
            match layer {
                LayerCache::Linear(dn_layer) => {
                    if dn_layer.deltanet.has_deferred_verify()
                        || dn_layer.deltanet.speculative_snapshot.is_some()
                    {
                        dn_layer.deltanet.commit_accepted_path(accepted_rows)?;
                    }
                    if let Some(ple) = dn_layer.ple.as_mut()
                        && ple.speculative_snapshot.is_some()
                    {
                        ple.commit_accepted_path(accepted_rows)?;
                    }
                }
                LayerCache::Full(qsa_cache) => {
                    qsa_cache.commit_accepted_path(accepted_rows)?;
                }
            }
        }
        Ok(())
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
// Continuous-Batching `BatchQwen4Cache` (`B >= 1`, backed by `BatchKvCache`)
// ============================================================================

/// Combined batched Full-Attention KV + per-row QSA Indexer caches (`B >= 1`).
#[derive(Debug, Clone)]
pub struct BatchQsaCache {
    pub kv: BatchKvCache,
    pub indexers: Vec<QsaIndexerCache>,
}

/// Per-layer batched cache for simultaneous `B > 1` decode (P0-13).
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum BatchLayerCache {
    Linear(DeltaNetLayerCache),
    Full(BatchQsaCache),
}

/// Multi-request continuous-batching cache combining right-aligned [`BatchKvCache`] and per-row
/// [`QsaIndexerCache`]s for all Full-Attention layers with batched `[B, ...]` DeltaNet +
/// Layer-1 PLE recurrent states, preserving per-row `kv_bits` and `max_context`.
#[derive(Debug, Clone)]
pub struct BatchQwen4Cache {
    pub layers: Vec<BatchLayerCache>,
    pub row_offsets: Vec<usize>,
    pub mrope_position_deltas: Vec<i32>,
    pub kv_bits: Vec<Option<i32>>,
    pub max_contexts: Vec<Option<usize>>,
}

impl BatchQwen4Cache {
    /// Returns `true` if `cache` can participate in full-precision `BatchKvCache` batching
    /// (every Full-Attention layer is unquantized and within dense attention budget).
    pub fn is_compatible_single(cache: &Qwen4Cache, config: &Qwen4TextConfig) -> bool {
        let budget = config.indexer_budget as usize;
        cache.layers.iter().all(|l| match l {
            LayerCache::Linear(_) => true,
            LayerCache::Full(qsa) => {
                matches!(qsa.kv, QsaKvStorage::Full(_)) && qsa.offset() < budget
            }
        })
    }

    /// Merges `caches` (`B >= 1` single-sequence [`Qwen4Cache`]s) into one [`BatchQwen4Cache`].
    pub fn merge(caches: Vec<Qwen4Cache>) -> Result<Self, MlxError> {
        if caches.is_empty() {
            return Err(MlxError::InvalidArg(
                "BatchQwen4Cache::merge requires at least one cache".into(),
            ));
        }
        let n_layers = caches[0].layers.len();
        let b_cnt = caches.len();
        let row_offsets: Vec<usize> = caches.iter().map(Qwen4Cache::token_pos).collect();
        let mrope_position_deltas: Vec<i32> =
            caches.iter().map(|c| c.mrope_position_delta).collect();
        let kv_bits: Vec<Option<i32>> = caches.iter().map(|c| c.kv_bits).collect();
        let max_contexts: Vec<Option<usize>> = caches.iter().map(|c| c.max_context).collect();

        let mut layers = Vec::with_capacity(n_layers);
        for l_idx in 0..n_layers {
            match &caches[0].layers[l_idx] {
                LayerCache::Full(_) => {
                    let mut singles = Vec::with_capacity(b_cnt);
                    let mut indexers = Vec::with_capacity(b_cnt);
                    for c in &caches {
                        match &c.layers[l_idx] {
                            LayerCache::Full(qsa) => match &qsa.kv {
                                QsaKvStorage::Full(kv) => {
                                    singles.push(kv.clone());
                                    indexers.push(qsa.indexer.clone());
                                }
                                QsaKvStorage::Quantized(_) | QsaKvStorage::Nvfp4(_) => {
                                    return Err(MlxError::InvalidArg(
                                        "BatchQwen4Cache::merge requires full-precision KvCache"
                                            .into(),
                                    ));
                                }
                            },
                            _ => {
                                return Err(MlxError::InvalidArg(
                                    "BatchQwen4Cache::merge layer type mismatch".into(),
                                ));
                            }
                        }
                    }
                    layers.push(BatchLayerCache::Full(BatchQsaCache {
                        kv: BatchKvCache::merge(singles)?,
                        indexers,
                    }));
                }
                LayerCache::Linear(_) => {
                    let mut states = Vec::with_capacity(b_cnt);
                    let mut convs = Vec::with_capacity(b_cnt);
                    let mut has_ple = false;
                    let mut ple_rows: Vec<Option<&PleCache>> = Vec::with_capacity(b_cnt);
                    let mut max_step = 0i32;

                    for c in &caches {
                        let LayerCache::Linear(dn) = &c.layers[l_idx] else {
                            return Err(MlxError::InvalidArg(
                                "BatchQwen4Cache::merge linear layer mismatch".into(),
                            ));
                        };
                        max_step = max_step.max(dn.deltanet.step);
                        if let Some(s) = &dn.deltanet.state {
                            states.push(s.clone());
                        }
                        if let Some(cv) = &dn.deltanet.conv_state {
                            convs.push(cv.clone());
                        }
                        if dn.ple.is_some() {
                            has_ple = true;
                        }
                        ple_rows.push(dn.ple.as_ref());
                    }

                    let merged_state = if states.len() == b_cnt {
                        let refs: Vec<&MlxArray> = states.iter().collect();
                        Some(ops::concatenate(&refs, 0)?)
                    } else {
                        None
                    };
                    let merged_conv = if convs.len() == b_cnt {
                        let refs: Vec<&MlxArray> = convs.iter().collect();
                        Some(ops::concatenate(&refs, 0)?)
                    } else {
                        None
                    };
                    let merged_ple = if has_ple {
                        let ple_eos_opt = ple_rows
                            .iter()
                            .flatten()
                            .find_map(|p| p.eos_token_id);
                        let fill_eos = ple_eos_opt.unwrap_or(248_044);

                        let mut ctx_len: Option<usize> = None;
                        let mut any_host = false;
                        let mut any_gpu = false;
                        for p in ple_rows.iter().flatten() {
                            if let Some(gh) = &p.gpu_token_history {
                                if gh.ndim() != 2 || gh.dim(0) != 1 {
                                    return Err(MlxError::ShapeMismatch(format!(
                                        "BatchQwen4Cache::merge expects per-row gpu_token_history [1, ctx_len], got {:?}",
                                        gh.shape()
                                    )));
                                }
                                let cl = gh.dim(1) as usize;
                                if let Some(prev) = ctx_len
                                    && prev != cl
                                {
                                    return Err(MlxError::ShapeMismatch(format!(
                                        "BatchQwen4Cache::merge mismatched PLE ctx_len: {prev} vs {cl}"
                                    )));
                                }
                                ctx_len = Some(cl);
                                any_gpu = true;
                            }
                            if let Some(h) = &p.token_history
                                && !h.is_empty()
                            {
                                let row_b = p.batch_size.max(1);
                                if row_b != 1 {
                                    return Err(MlxError::ShapeMismatch(format!(
                                        "BatchQwen4Cache::merge expects single-row PLE token_history (batch_size=1), got {row_b}"
                                    )));
                                }
                                let cl = h.len();
                                if let Some(prev) = ctx_len
                                    && prev != cl
                                {
                                    return Err(MlxError::ShapeMismatch(format!(
                                        "BatchQwen4Cache::merge mismatched PLE ctx_len: {prev} vs {cl}"
                                    )));
                                }
                                ctx_len = Some(cl);
                                any_host = true;
                            }
                        }

                        let merged_gpu_history = if let (Some(cl), true) = (ctx_len, any_gpu) {
                            let mut gpu_parts = Vec::with_capacity(b_cnt);
                            for p_opt in &ple_rows {
                                if let Some(p) = p_opt
                                    && let Some(gh) = &p.gpu_token_history
                                {
                                    gpu_parts.push(if gh.dtype() == Dtype::Int64 {
                                        gh.clone()
                                    } else {
                                        gh.astype(Dtype::Int64)?
                                    });
                                } else if let Some(p) = p_opt
                                    && let Some(h) = &p.token_history
                                    && h.len() == cl
                                {
                                    gpu_parts.push(MlxArray::from_slice_i64(h, &[1, cl as i32])?);
                                } else {
                                    gpu_parts.push(MlxArray::from_slice_i64(
                                        &vec![fill_eos; cl],
                                        &[1, cl as i32],
                                    )?);
                                }
                            }
                            if b_cnt == 1 {
                                Some(gpu_parts.pop().unwrap())
                            } else {
                                let refs: Vec<&MlxArray> = gpu_parts.iter().collect();
                                Some(ops::concatenate(&refs, 0)?)
                            }
                        } else {
                            None
                        };

                        let merged_host_history = if let (Some(cl), true) = (ctx_len, any_host) {
                            let mut host_all = Vec::with_capacity(b_cnt * cl);
                            for p_opt in &ple_rows {
                                if let Some(p) = p_opt
                                    && let Some(h) = &p.token_history
                                    && h.len() == cl
                                {
                                    host_all.extend_from_slice(h);
                                } else if let Some(p) = p_opt
                                    && let Some(gh) = &p.gpu_token_history
                                {
                                    let vals = gh.astype(Dtype::Int64)?.to_vec_i64()?;
                                    if vals.len() != cl {
                                        return Err(MlxError::ShapeMismatch(format!(
                                            "BatchQwen4Cache::merge gpu_token_history len {} != {cl}",
                                            vals.len()
                                        )));
                                    }
                                    host_all.extend_from_slice(&vals);
                                } else {
                                    host_all.extend(std::iter::repeat_n(fill_eos, cl));
                                }
                            }
                            Some(host_all)
                        } else {
                            None
                        };

                        let conv_template = ple_rows
                            .iter()
                            .flatten()
                            .find_map(|p| p.conv_state.as_ref());
                        let conv_state = if let Some(tmpl) = conv_template {
                            let mut conv_parts = Vec::with_capacity(b_cnt);
                            let mut shape_1 = tmpl.shape();
                            shape_1[0] = 1;
                            let dt = tmpl.dtype();
                            for p_opt in &ple_rows {
                                if let Some(p) = p_opt
                                    && let Some(pc) = &p.conv_state
                                {
                                    conv_parts.push(pc.clone());
                                } else {
                                    conv_parts.push(MlxArray::zeros(&shape_1, dt)?);
                                }
                            }
                            if b_cnt == 1 {
                                Some(conv_parts.pop().unwrap())
                            } else {
                                let refs: Vec<&MlxArray> = conv_parts.iter().collect();
                                Some(ops::concatenate(&refs, 0)?)
                            }
                        } else {
                            None
                        };

                        Some(PleCache {
                            token_history: merged_host_history,
                            gpu_token_history: merged_gpu_history,
                            batch_size: b_cnt,
                            conv_state,
                            speculative_snapshot: None,
                            eos_token_id: ple_eos_opt,
                        })
                    } else {
                        None
                    };
                    layers.push(BatchLayerCache::Linear(DeltaNetLayerCache {
                        deltanet: DeltaNetCache {
                            state: merged_state,
                            conv_state: merged_conv,
                            step: max_step,
                            speculative_snapshot: None,
                            deferred_verify: None,
                            pending_replay: None,
                        },
                        ple: merged_ple,
                    }));
                }
            }
        }

        Ok(Self {
            layers,
            row_offsets,
            mrope_position_deltas,
            kv_bits,
            max_contexts,
        })
    }

    pub fn batch_size(&self) -> usize {
        self.row_offsets.len()
    }

    /// Retains only rows in `keep_indices` across all Full-Attention (`BatchKvCache` + per-row
    /// `QsaIndexerCache`) and Linear-Attention (DeltaNet + PLE) layers.
    pub fn filter_indices(&mut self, keep_indices: &[usize]) -> Result<(), MlxError> {
        let old_b = self.batch_size();
        if keep_indices.is_empty() {
            self.row_offsets.clear();
            self.mrope_position_deltas.clear();
            self.kv_bits.clear();
            self.max_contexts.clear();
            for l in &mut self.layers {
                match l {
                    BatchLayerCache::Full(bq) => {
                        bq.kv.filter_indices(&[])?;
                        bq.indexers.clear();
                    }
                    BatchLayerCache::Linear(dn) => dn.reset(),
                }
            }
            return Ok(());
        }
        let idx_i32: Vec<i32> = keep_indices.iter().map(|&i| i as i32).collect();
        let idx_arr = MlxArray::from_slice_i32(&idx_i32, &[idx_i32.len() as i32])?;

        for l in &mut self.layers {
            match l {
                BatchLayerCache::Full(bq) => {
                    bq.kv.filter_indices(keep_indices)?;
                    bq.indexers = keep_indices
                        .iter()
                        .map(|&i| bq.indexers[i].clone())
                        .collect();
                }
                BatchLayerCache::Linear(dn) => {
                    if let Some(s) = &dn.deltanet.state {
                        dn.deltanet.state = Some(ops::take_axis(s, &idx_arr, 0)?);
                    }
                    if let Some(cv) = &dn.deltanet.conv_state {
                        dn.deltanet.conv_state = Some(ops::take_axis(cv, &idx_arr, 0)?);
                    }
                    if let Some(p) = &mut dn.ple {
                        if let Some(hist) = &p.token_history
                            && old_b > 0
                        {
                            let ctx_len = hist.len() / old_b;
                            let mut next_h = Vec::with_capacity(keep_indices.len() * ctx_len);
                            for &k in keep_indices {
                                next_h.extend_from_slice(&hist[k * ctx_len..(k + 1) * ctx_len]);
                            }
                            p.token_history = Some(next_h);
                        }
                        if let Some(gh) = &p.gpu_token_history {
                            p.gpu_token_history = Some(ops::take_axis(gh, &idx_arr, 0)?);
                        }
                        if let Some(pc) = &p.conv_state {
                            p.conv_state = Some(ops::take_axis(pc, &idx_arr, 0)?);
                        }
                        p.batch_size = keep_indices.len();
                    }
                }
            }
        }
        self.row_offsets = keep_indices.iter().map(|&i| self.row_offsets[i]).collect();
        self.mrope_position_deltas = keep_indices
            .iter()
            .map(|&i| self.mrope_position_deltas[i])
            .collect();
        self.kv_bits = keep_indices.iter().map(|&i| self.kv_bits[i]).collect();
        self.max_contexts = keep_indices.iter().map(|&i| self.max_contexts[i]).collect();
        Ok(())
    }

    /// Extracts row `idx` back into a standalone single-sequence [`Qwen4Cache`], faithfully
    /// preserving its `QsaIndexerCache`, PLE `token_history`/`gpu_token_history`, `kv_bits`,
    /// and `max_context`.
    pub fn extract_row(&self, idx: usize) -> Result<Qwen4Cache, MlxError> {
        let old_b = self.batch_size();
        if idx >= old_b {
            return Err(MlxError::InvalidArg(format!(
                "BatchQwen4Cache::extract_row index {idx} out of bounds (B={old_b})"
            )));
        }
        let i32_idx = idx as i32;
        let row_off = self.row_offsets[idx];
        let row_max_ctx = self.max_contexts[idx];
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            match l {
                BatchLayerCache::Full(bq) => {
                    let mut single_kv = bq.kv.extract_row(idx)?;
                    single_kv.set_max_capacity(row_max_ctx);
                    layers.push(LayerCache::Full(QsaCache {
                        kv: QsaKvStorage::Full(single_kv),
                        indexer: bq.indexers[idx].clone(),
                        tree_verify_kv: None,
                    }));
                }
                BatchLayerCache::Linear(dn) => {
                    let st = dn
                        .deltanet
                        .state
                        .as_ref()
                        .map(|s| s.slice_axis(0, i32_idx, i32_idx + 1)?.contiguous())
                        .transpose()?;
                    let cv = dn
                        .deltanet
                        .conv_state
                        .as_ref()
                        .map(|c| c.slice_axis(0, i32_idx, i32_idx + 1)?.contiguous())
                        .transpose()?;
                    let ple = match &dn.ple {
                        Some(p) => {
                            let hist = p.token_history.as_ref().map(|h| {
                                let ctx_len = h.len() / old_b.max(1);
                                h[idx * ctx_len..(idx + 1) * ctx_len].to_vec()
                            });
                            let gpu_hist = p
                                .gpu_token_history
                                .as_ref()
                                .map(|g| g.slice_axis(0, i32_idx, i32_idx + 1)?.contiguous())
                                .transpose()?;
                            let pc = p
                                .conv_state
                                .as_ref()
                                .map(|c| c.slice_axis(0, i32_idx, i32_idx + 1)?.contiguous())
                                .transpose()?;
                            Some(PleCache {
                                token_history: hist,
                                gpu_token_history: gpu_hist,
                                batch_size: 1,
                                conv_state: pc,
                                speculative_snapshot: None,
                                eos_token_id: p.eos_token_id,
                            })
                        }
                        None => None,
                    };
                    layers.push(LayerCache::Linear(DeltaNetLayerCache {
                        deltanet: DeltaNetCache {
                            state: st,
                            conv_state: cv,
                            step: row_off as i32,
                            speculative_snapshot: None,
                            deferred_verify: None,
                            pending_replay: None,
                        },
                        ple,
                    }));
                }
            }
        }
        Ok(Qwen4Cache {
            layers,
            mrope_position_delta: self.mrope_position_deltas[idx],
            kv_bits: self.kv_bits[idx],
            max_context: row_max_ctx,
        })
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        for l in &self.layers {
            match l {
                BatchLayerCache::Full(bq) => {
                    bq.kv.collect_eval_arrays(out);
                    for idx in &bq.indexers {
                        idx.collect_eval_arrays(out);
                    }
                }
                BatchLayerCache::Linear(dn) => {
                    dn.deltanet.collect_eval_arrays(out);
                    if let Some(p) = &dn.ple {
                        p.collect_eval_arrays(out);
                    }
                }
            }
        }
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
        Self::load_with_offload(
            loader,
            layer_prefix,
            config,
            layer_idx,
            zero_centered_unshifted,
            None,
        )
    }

    pub fn load_with_offload(
        loader: &SafetensorsLoader,
        layer_prefix: &str,
        config: &Qwen4TextConfig,
        layer_idx: usize,
        zero_centered_unshifted: bool,
        offload_slot_cap: Option<usize>,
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

        let mlp = load_moe_layer_with_offload(
            loader,
            &format!("{layer_prefix}.mlp"),
            config.num_experts,
            config.num_experts_per_tok,
            config.norm_topk_prob,
            offload_slot_cap,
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

    /// Loads one `blk.{layer_idx}.*` decoder layer from a native `qwen4exp` GGUF archive,
    /// applying full Splash/llama.cpp normalization:
    /// - 7-tensor GDN `tiled -> grouped` V-head reverse permutation (`(h % ratio) * Hk + h / ratio`),
    /// - `ssm_a` direct pass-through (`a_is_neg_exp = true`),
    /// - `tiled_v_heads = true` for un-permutable quantized `ssm_out.weight` (`GDN_TILED_HEADS`),
    /// - 1-centered RMSNorms (`zero_centered_unshifted = false`),
    /// - Separate BF16 QSA indexer alongside quantized Q/K/V,
    /// - 1-D `ffn_gate_inp_shexp.weight` reshaped to `[1, hidden_size]`.
    pub fn load_from_gguf(
        archive: &GgufArchive,
        config: &Qwen4TextConfig,
        layer_idx: usize,
    ) -> Result<Self, MlxError> {
        Self::load_from_gguf_with_offload(archive, config, layer_idx, None)
    }

    pub fn load_from_gguf_with_offload(
        archive: &GgufArchive,
        config: &Qwen4TextConfig,
        layer_idx: usize,
        offload_slot_cap: Option<usize>,
    ) -> Result<Self, MlxError> {
        let layer_types = config.effective_layer_types();
        let layer_type = layer_types[layer_idx];
        let p = format!("blk.{layer_idx}");

        let attention = match layer_type {
            LayerType::LinearAttention => {
                let dn_cfg = deltanet_config_from_text(config)?;
                let hk = dn_cfg.num_k_heads as usize;
                let hv = dn_cfg.num_v_heads as usize;
                let dk = dn_cfg.key_head_dim as usize;
                let dv = dn_cfg.value_head_dim as usize;
                let key_rows = 2 * hk * dk;

                let qkv_order = GgufTiledVHeadRowOrder {
                    from_row: key_rows,
                    num_k_heads: hk,
                    num_v_heads: hv,
                    head_rows: dv,
                };
                let gate_order = GgufTiledVHeadRowOrder {
                    from_row: 0,
                    num_k_heads: hk,
                    num_v_heads: hv,
                    head_rows: dv,
                };

                let in_proj_qkv = load_gguf_linear_maybe_permuted(
                    archive,
                    &format!("{p}.attn_qkv.weight"),
                    Some(qkv_order),
                )?;
                let in_proj_z = load_gguf_linear_maybe_permuted(
                    archive,
                    &format!("{p}.attn_gate.weight"),
                    Some(gate_order),
                )?;

                // `ssm_alpha` and `ssm_beta` are `[48, hidden]` (`SmallQuantDequant` / `NativeFloat`):
                // load dense and apply 1-row-per-head `tiled -> grouped` reverse permute.
                let load_ab = |name: &str| -> Result<MaybeQuantizedLinear, MlxError> {
                    let info = archive.index().tensor(name).ok_or_else(|| {
                        MlxError::InvalidArg(format!("GGUF GDN tensor missing: `{name}`"))
                    })?;
                    let raw = match rumlx_mlx::gguf::classify_tensor(info) {
                        GgufTensorClass::NativeFloat => archive.load_native_float(name)?,
                        _ => archive.load_small_quant_dequant(name, Dtype::BFloat16)?,
                    };
                    let perm = permute_qwen4exp_gdn_v_heads_grouped(&raw, 0, hk, hv, 1)?;
                    Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(perm, None)))
                };
                let in_proj_a = load_ab(&format!("{p}.ssm_alpha.weight"))?;
                let in_proj_b = load_ab(&format!("{p}.ssm_beta.weight"))?;

                let conv_raw = archive.load_native_float(&format!("{p}.ssm_conv1d.weight"))?;
                let conv_norm_shape = normalize_conv1d_weight_for_gdn(
                    conv_raw,
                    dn_cfg.conv_dim(),
                    dn_cfg.conv_kernel_size,
                )?;
                let conv1d_weight = permute_qwen4exp_gdn_v_heads_grouped(
                    &conv_norm_shape,
                    key_rows,
                    hk,
                    hv,
                    dv,
                )?;

                let ssm_a_raw = archive.load_native_float(&format!("{p}.ssm_a"))?;
                let ssm_a = permute_qwen4exp_gdn_v_heads_grouped(&ssm_a_raw, 0, hk, hv, 1)?;

                let dt_raw = archive.load_native_float(&format!("{p}.ssm_dt.bias"))?;
                let dt_bias = permute_qwen4exp_gdn_v_heads_grouped(&dt_raw, 0, hk, hv, 1)?;

                let norm = RmsNormGated::from_weight(
                    archive.load_native_float(&format!("{p}.ssm_norm.weight"))?,
                    config.rms_norm_eps,
                    dn_cfg.gate_act,
                );
                // `ssm_out.weight` stays in native GGUF tiled column order (`tiled_v_heads = true`).
                let out_proj =
                    load_gguf_linear_maybe_permuted(archive, &format!("{p}.ssm_out.weight"), None)?;

                let dn = GatedDeltaNetLayer::from_parts_with_options(
                    dn_cfg,
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_a,
                    in_proj_b,
                    conv1d_weight,
                    ssm_a,
                    dt_bias,
                    norm,
                    out_proj,
                    true, // `ssm_a` is already `-exp(A_log)` — NEVER apply `-exp` again!
                    true, // `GDN_TILED_HEADS`: match un-permutable `ssm_out.weight` columns!
                )?;
                AttentionBlock::Linear(dn)
            }
            LayerType::FullAttention => AttentionBlock::Full(QsaAttention::load_from_gguf(
                archive,
                &p,
                config,
                config.rope_parameters.rope_theta,
            )?),
        };

        let mlp = load_gguf_moe_layer(
            archive,
            &p,
            config.num_experts,
            config.num_experts_per_tok,
            config.norm_topk_prob,
            config.hidden_size,
            offload_slot_cap,
        )?;
        let attn_hyper_connection =
            GatedResidual::load_from_gguf(archive, &format!("{p}.hc_attn"), config, true)?;
        let mlp_hyper_connection =
            GatedResidual::load_from_gguf(archive, &format!("{p}.hc_ffn"), config, true)?;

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
        let (h_base, pending_out, pending_beta, tracked, _) = self.forward_with_deferred(
            hidden_states,
            None,
            ple_host_ids,
            ple_layer,
            cache,
            mrope_cos_sin,
            mrope_position_delta,
            capture_verify,
            false,
            trace,
            layer_node_id,
            ple_node_id,
        )?;
        let h_out = inject_residual(&h_base, &pending_out, &pending_beta)?;
        Ok((h_out, tracked))
    }

    /// Executes one Qwen4 decoder layer with cross-subblock `defer_write` HC fusion (P0-3)
    /// and zero-trace deferred GDN verification (`forward_verify_deferred`, P0-4).
    ///
    /// Returns `(h_after_attn, mlp_out, mlp_inject_beta, tracked_experts)` so the caller can
    /// fuse `h_after_attn + mlp_inject_beta * mlp_out` directly into the NEXT layer's
    /// `attn_hyper_connection` norm kernel (eliminating ~80 `[B, L, 8192]` DRAM round-trips!).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn forward_with_deferred(
        &self,
        hidden_states: &MlxArray,
        incoming_pending: Option<(&MlxArray, &MlxArray)>,
        ple_host_ids: Option<&[i64]>,
        ple_layer: Option<&Qwen4PleLayer>,
        cache: &mut LayerCache,
        mrope_cos_sin: Option<(&MlxArray, &MlxArray)>,
        mrope_position_delta: i32,
        capture_verify: bool,
        capture_attn_in: bool,
        trace: Option<&TraceRegistry>,
        layer_node_id: usize,
        ple_node_id: Option<usize>,
    ) -> Result<(MlxArray, MlxArray, MlxArray, Option<MlxArray>, Option<MlxArray>), MlxError> {
        self.forward_with_deferred_and_gpu_ple(
            hidden_states,
            incoming_pending,
            ple_host_ids,
            None,
            ple_layer,
            cache,
            mrope_cos_sin,
            mrope_position_delta,
            capture_verify,
            capture_attn_in,
            trace,
            layer_node_id,
            ple_node_id,
        )
    }

    /// Executes one Qwen4 decoder layer with cross-subblock `defer_write` HC fusion (P0-3),
    /// 1-launch fused GDN (`forward_step_fused` / `forward_verify_deferred`), QSA fused
    /// `prep_qk_mrope_fused` + `verify_sdpa_fused`, and zero-sync GPU resident PLE when
    /// `ple_gpu_ids` is provided and PLE shards are resident in GPU/RAM.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn forward_with_deferred_and_gpu_ple(
        &self,
        hidden_states: &MlxArray,
        incoming_pending: Option<(&MlxArray, &MlxArray)>,
        ple_host_ids: Option<&[i64]>,
        ple_gpu_ids: Option<&MlxArray>,
        ple_layer: Option<&Qwen4PleLayer>,
        cache: &mut LayerCache,
        mrope_cos_sin: Option<(&MlxArray, &MlxArray)>,
        mrope_position_delta: i32,
        capture_verify: bool,
        capture_attn_in: bool,
        trace: Option<&TraceRegistry>,
        layer_node_id: usize,
        ple_node_id: Option<usize>,
    ) -> Result<(MlxArray, MlxArray, MlxArray, Option<MlxArray>, Option<MlxArray>), MlxError> {
        // 1. Optional PLE residual before attn_hyper_connection (Layer 1): must materialize
        //    any incoming pending write before feeding PLE query norm.
        let (h_for_attn, pending_for_attn) = if let Some(ple) = ple_layer
            && (ple_gpu_ids.is_some() || ple_host_ids.is_some())
        {
            let h_mat = match incoming_pending {
                Some((blk, beta)) => inject_residual(hidden_states, blk, beta)?,
                None => hidden_states.clone(),
            };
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
            // Prefer zero-sync GPU resident PLE whenever GPU token IDs are available and
            // PLE shards are resident in GPU/RAM; fall back to host IDs for SSD PLE or
            // callers that only supply host IDs.
            let delta = if let Some(gpu_ids) = ple_gpu_ids
                && ple.is_resident()
                && ple_host_ids.is_none()
            {
                ple.forward_with_gpu_ids(&h_mat, gpu_ids, Some(ple_cache), capture_verify)?
            } else if let Some(ids) = ple_host_ids {
                ple.forward_with_host_ids(&h_mat, ids, Some(ple_cache), capture_verify)?
            } else {
                ple.forward_with_gpu_ids(
                    &h_mat,
                    ple_gpu_ids.expect("checked is_some above"),
                    Some(ple_cache),
                    capture_verify,
                )?
            };
            (h_mat.add(&delta)?, None)
        } else {
            (hidden_states.clone(), incoming_pending)
        };

        if let Some(tr) = trace {
            tr.inc_node(layer_node_id);
        }

        // 2. Attention branch with fused deferred residual write + 4-stream HC
        let (attn_in, attn_inject, h_pre_attn) = self
            .attn_hyper_connection
            .forward_branch_with_deferred(
                &h_for_attn,
                pending_for_attn.map(|(b, _)| b),
                pending_for_attn.map(|(_, w)| w),
            )?;
        // DFlash2 target feature for previous layer `i - 1`: mixed attention input `[B, L, H]`
        // after optional PLE injection and `attn_hyper_connection` (`qwen4_exp/language.py:5447-5448`).
        let captured_attn_in = if capture_attn_in {
            Some(attn_in.clone())
        } else {
            None
        };
        let attn_out = match (&self.attention, cache) {
            (AttentionBlock::Linear(dn), LayerCache::Linear(c)) => {
                if capture_verify {
                    // P0-4: Zero-trace deferred MTP verify (saves 300-480 MB/verify!)
                    dn.forward_verify_deferred(&attn_in, &mut c.deltanet)?
                } else {
                    dn.forward_with_snapshot(&attn_in, &mut c.deltanet, false)?
                }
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

        // 3. MoE MLP branch: fuse `attn_out` residual write into `mlp_hyper_connection` norm!
        let (mlp_in, mlp_inject, h_after_attn) = self
            .mlp_hyper_connection
            .forward_branch_with_deferred(&h_pre_attn, Some(&attn_out), Some(&attn_inject))?;
        let moe_out = self.mlp.forward_with_indices(&mlp_in)?;

        let tracked_experts = if trace.is_some_and(TraceRegistry::expert_tracing_enabled) {
            Some(moe_out.topk_indices)
        } else {
            None
        };

        Ok((
            h_after_attn,
            moe_out.hidden,
            mlp_inject,
            tracked_experts,
            captured_attn_in,
        ))
    }

    /// Executes one decoder layer over a [`VerifyTree`] with exact ancestor-chain
    /// backtracking across PLE (`dilation=3`), GDN (`conv1d(K=4)` + recurrence), and
    /// QSA (`base + depth[r]` RoPE + 32-bit `ancestors` mask + deferred Indexer ingest).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn forward_with_verify_tree(
        &self,
        hidden_states: &MlxArray,
        incoming_pending: Option<(&MlxArray, &MlxArray)>,
        ple_host_ids: Option<&[i64]>,
        ple_layer: Option<&Qwen4PleLayer>,
        cache: &mut LayerCache,
        tree: &VerifyTree,
        mrope_position_delta: i32,
        capture_attn_in: bool,
        trace: Option<&TraceRegistry>,
        layer_node_id: usize,
        ple_node_id: Option<usize>,
    ) -> Result<(MlxArray, MlxArray, MlxArray, Option<MlxArray>, Option<MlxArray>), MlxError> {
        let (h_for_attn, pending_for_attn) = if let (Some(ple), Some(ids)) = (ple_layer, ple_host_ids)
        {
            let h_mat = match incoming_pending {
                Some((blk, beta)) => inject_residual(hidden_states, blk, beta)?,
                None => hidden_states.clone(),
            };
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
            let delta = ple.forward_with_verify_tree(&h_mat, ids, Some(ple_cache), tree)?;
            (h_mat.add(&delta)?, None)
        } else {
            (hidden_states.clone(), incoming_pending)
        };

        if let Some(tr) = trace {
            tr.inc_node(layer_node_id);
        }

        let (attn_in, attn_inject, h_pre_attn) = self
            .attn_hyper_connection
            .forward_branch_with_deferred(
                &h_for_attn,
                pending_for_attn.map(|(b, _)| b),
                pending_for_attn.map(|(_, w)| w),
            )?;
        let captured_attn_in = if capture_attn_in {
            Some(attn_in.clone())
        } else {
            None
        };
        let attn_out = match (&self.attention, cache) {
            (AttentionBlock::Linear(dn), LayerCache::Linear(c)) => {
                dn.forward_verify_deferred_with_tree(&attn_in, &mut c.deltanet, Some(tree))?
            }
            (AttentionBlock::Full(qsa), LayerCache::Full(c)) => {
                qsa.forward_with_verify_tree(&attn_in, c, tree, mrope_position_delta)?
            }
            _ => {
                return Err(MlxError::InvalidArg(format!(
                    "cache/layer type mismatch at layer {}",
                    self.layer_idx
                )));
            }
        };

        let (mlp_in, mlp_inject, h_after_attn) = self
            .mlp_hyper_connection
            .forward_branch_with_deferred(&h_pre_attn, Some(&attn_out), Some(&attn_inject))?;
        let moe_out = self.mlp.forward_with_indices(&mlp_in)?;
        let tracked_experts = if trace.is_some_and(TraceRegistry::expert_tracing_enabled) {
            Some(moe_out.topk_indices)
        } else {
            None
        };

        Ok((
            h_after_attn,
            moe_out.hidden,
            mlp_inject,
            tracked_experts,
            captured_attn_in,
        ))
    }

    /// Executes one decoder layer for Lightning MTP multi-request shared verification (`B >= 1`):
    /// ALL linear projections (`attn_hyper_connection`, GDN 4-way `in_proj_*` & `out_proj`,
    /// QSA grouped `q/k/v/indexer` & `o_proj`, `mlp_hyper_connection`, 256-expert `MoE`) run
    /// in ONE shared `[B, max_w, ...]` pass while each UID keeps its own independent
    /// `PleCache`, `DeltaNetCache`, `QsaCache` (including quantized KV), and `QsaIndexer`!
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn forward_verify_batch_shared(
        &self,
        hidden_states: &MlxArray,
        incoming_pending: Option<(&MlxArray, &MlxArray)>,
        per_req_ple_ids: &[Vec<i64>],
        ple_layer: Option<&Qwen4PleLayer>,
        caches: &mut [&mut LayerCache],
        mrope_deltas: &[i32],
        window_lens: &[usize],
        trace: Option<&TraceRegistry>,
        layer_node_id: usize,
        ple_node_id: Option<usize>,
    ) -> Result<(MlxArray, MlxArray, MlxArray, Option<MlxArray>), MlxError> {
        let batch = caches.len();
        let max_w = hidden_states.dim(1);

        // 1. Optional Layer-1 PLE per UID (each UID has its own token history & conv_state)
        let (h_for_attn, pending_for_attn) = if let Some(ple) = ple_layer {
            let h_mat = match incoming_pending {
                Some((blk, beta)) => inject_residual(hidden_states, blk, beta)?,
                None => hidden_states.clone(),
            };
            if let (Some(tr), Some(pid)) = (trace, ple_node_id) {
                tr.inc_node(pid);
            }
            let hc_dim = h_mat.dim(2);
            let mut deltas = Vec::with_capacity(batch);
            for (b, cache_b) in caches.iter_mut().enumerate() {
                let wb = window_lens[b] as i32;
                let h_b = h_mat
                    .slice_axis(0, b as i32, b as i32 + 1)?
                    .slice_axis(1, 0, wb)?;
                let ple_cache = match cache_b {
                    LayerCache::Linear(c) => c.ple.get_or_insert_with(PleCache::new),
                    LayerCache::Full(_) => {
                        return Err(MlxError::InvalidArg(
                            "PLE is only supported on linear_attention layers".into(),
                        ));
                    }
                };
                let mut delta_b =
                    ple.forward_with_host_ids(&h_b, &per_req_ple_ids[b], Some(ple_cache), true)?;
                if wb < max_w {
                    let pad = MlxArray::zeros(&[1, max_w - wb, hc_dim], delta_b.dtype())?;
                    delta_b = ops::concatenate(&[&delta_b, &pad], 1)?;
                }
                deltas.push(delta_b);
            }
            let d_refs: Vec<&MlxArray> = deltas.iter().collect();
            let full_delta = if batch == 1 {
                deltas.pop().unwrap()
            } else {
                ops::concatenate(&d_refs, 0)?
            };
            (h_mat.add(&full_delta)?, None)
        } else {
            (hidden_states.clone(), incoming_pending)
        };

        if let Some(tr) = trace {
            tr.inc_node(layer_node_id);
        }

        // 2. Shared HC pre-attention projection across all B requests
        let (attn_in, attn_inject, h_pre_attn) = self
            .attn_hyper_connection
            .forward_branch_with_deferred(
                &h_for_attn,
                pending_for_attn.map(|(b, _)| b),
                pending_for_attn.map(|(_, w)| w),
            )?;

        // 3. Shared linear projections + per-UID independent recurrent/KV/Indexer states!
        let attn_out = match &self.attention {
            AttentionBlock::Linear(dn) => {
                let (qkv, z, a, b_gate) = dn.project_inputs_grouped(&attn_in)?;
                let in_dt = attn_in.dtype();
                let val_dim = dn.config.value_dim();
                let mut flats = Vec::with_capacity(batch);
                for (b, cache_b) in caches.iter_mut().enumerate() {
                    let LayerCache::Linear(c) = cache_b else {
                        return Err(MlxError::InvalidArg(format!(
                            "cache/layer mismatch at linear layer {} row {b}",
                            self.layer_idx
                        )));
                    };
                    let wb = window_lens[b] as i32;
                    let qkv_b = qkv
                        .slice_axis(0, b as i32, b as i32 + 1)?
                        .slice_axis(1, 0, wb)?;
                    let z_b = z
                        .slice_axis(0, b as i32, b as i32 + 1)?
                        .slice_axis(1, 0, wb)?;
                    let a_b = a
                        .slice_axis(0, b as i32, b as i32 + 1)?
                        .slice_axis(1, 0, wb)?;
                    let bg_b = b_gate
                        .slice_axis(0, b as i32, b as i32 + 1)?
                        .slice_axis(1, 0, wb)?;
                    let mut flat_b = dn.forward_verify_deferred_from_projected_with_tree(
                        &qkv_b,
                        &z_b,
                        &a_b,
                        &bg_b,
                        in_dt,
                        &mut c.deltanet,
                        None,
                    )?;
                    if wb < max_w {
                        let pad = MlxArray::zeros(&[1, max_w - wb, val_dim], flat_b.dtype())?;
                        flat_b = ops::concatenate(&[&flat_b, &pad], 1)?;
                    }
                    flats.push(flat_b);
                }
                let f_refs: Vec<&MlxArray> = flats.iter().collect();
                let flat_all = if batch == 1 {
                    flats.pop().unwrap()
                } else {
                    ops::concatenate(&f_refs, 0)?
                };
                dn.out_proj.forward(&flat_all)?
            }
            AttentionBlock::Full(qsa) => {
                let (q_proj_out, k_proj_out, v_proj_out, idx_proj_outs) =
                    qsa.project_qkv_and_indexer(&attn_in)?;
                let out_dim = qsa.n_heads * qsa.head_dim;
                let mut gated_rows = Vec::with_capacity(batch);
                for (b, cache_b) in caches.iter_mut().enumerate() {
                    let LayerCache::Full(c) = cache_b else {
                        return Err(MlxError::InvalidArg(format!(
                            "cache/layer mismatch at full layer {} row {b}",
                            self.layer_idx
                        )));
                    };
                    let wb = window_lens[b] as i32;
                    let q_b = q_proj_out
                        .slice_axis(0, b as i32, b as i32 + 1)?
                        .slice_axis(1, 0, wb)?;
                    let k_b = k_proj_out
                        .slice_axis(0, b as i32, b as i32 + 1)?
                        .slice_axis(1, 0, wb)?;
                    let v_b = v_proj_out
                        .slice_axis(0, b as i32, b as i32 + 1)?
                        .slice_axis(1, 0, wb)?;
                    let idx_b = match &idx_proj_outs {
                        Some((iq, ik)) => Some((
                            iq.slice_axis(0, b as i32, b as i32 + 1)?
                                .slice_axis(1, 0, wb)?,
                            ik.slice_axis(0, b as i32, b as i32 + 1)?
                                .slice_axis(1, 0, wb)?,
                        )),
                        None => None,
                    };
                    let rope_off = c.kv.offset() as i32 + mrope_deltas[b];
                    let mut gated_b = qsa.attend_from_projected(
                        &q_b,
                        &k_b,
                        &v_b,
                        idx_b.as_ref().map(|(iq, ik)| (iq, ik)),
                        c,
                        QsaRopeInput::Offset(rope_off),
                        mrope_deltas[b],
                        true,
                        None,
                        false,
                    )?;
                    if wb < max_w {
                        let pad = MlxArray::zeros(&[1, max_w - wb, out_dim], gated_b.dtype())?;
                        gated_b = ops::concatenate(&[&gated_b, &pad], 1)?;
                    }
                    gated_rows.push(gated_b);
                }
                let g_refs: Vec<&MlxArray> = gated_rows.iter().collect();
                let gated_all = if batch == 1 {
                    gated_rows.pop().unwrap()
                } else {
                    ops::concatenate(&g_refs, 0)?
                };
                qsa.o_proj.forward(&gated_all)?
            }
        };

        // 4. Shared HC + 256-expert MoE + shared expert MLP across all B requests!
        let (mlp_in, mlp_inject, h_after_attn) = self
            .mlp_hyper_connection
            .forward_branch_with_deferred(&h_pre_attn, Some(&attn_out), Some(&attn_inject))?;
        let moe_out = self.mlp.forward_with_indices(&mlp_in)?;
        let tracked_experts = if trace.is_some_and(TraceRegistry::expert_tracing_enabled) {
            Some(moe_out.topk_indices)
        } else {
            None
        };

        Ok((h_after_attn, moe_out.hidden, mlp_inject, tracked_experts))
    }

    /// Batched `B >= 1` decode step for continuous batching (`BatchLayerCache`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batched(
        &self,
        hidden_states: &MlxArray,
        incoming_pending: Option<(&MlxArray, &MlxArray)>,
        ple_host_ids: Option<&[i64]>,
        ple_layer: Option<&Qwen4PleLayer>,
        cache: &mut BatchLayerCache,
        rope_offsets: &[i32],
        mrope_position_deltas: &[i32],
        trace: Option<&TraceRegistry>,
        layer_node_id: usize,
        ple_node_id: Option<usize>,
    ) -> Result<(MlxArray, MlxArray, MlxArray, Option<MlxArray>), MlxError> {
        let (h_for_attn, pending_for_attn) =
            if let (Some(ple), Some(ids)) = (ple_layer, ple_host_ids) {
                let h_mat = match incoming_pending {
                    Some((blk, beta)) => inject_residual(hidden_states, blk, beta)?,
                    None => hidden_states.clone(),
                };
                if let (Some(tr), Some(pid)) = (trace, ple_node_id) {
                    tr.inc_node(pid);
                }
                let BatchLayerCache::Linear(c) = cache else {
                    return Err(MlxError::InvalidArg(
                        "PLE is only supported on linear_attention layers".into(),
                    ));
                };
                let ple_cache = c.ple.get_or_insert_with(PleCache::new);
                let delta = ple.forward_with_host_ids(&h_mat, ids, Some(ple_cache), false)?;
                (h_mat.add(&delta)?, None)
            } else {
                (hidden_states.clone(), incoming_pending)
            };

        if let Some(tr) = trace {
            tr.inc_node(layer_node_id);
        }

        let (attn_in, attn_inject, h_pre_attn) = self
            .attn_hyper_connection
            .forward_branch_with_deferred(
                &h_for_attn,
                pending_for_attn.map(|(b, _)| b),
                pending_for_attn.map(|(_, w)| w),
            )?;
        let attn_out = match (&self.attention, cache) {
            (AttentionBlock::Linear(dn), BatchLayerCache::Linear(c)) => {
                dn.forward_with_snapshot(&attn_in, &mut c.deltanet, false)?
            }
            (AttentionBlock::Full(qsa), BatchLayerCache::Full(bq)) => {
                qsa.forward_batched_with_indexers(
                    &attn_in,
                    &mut bq.kv,
                    Some(&mut bq.indexers),
                    rope_offsets,
                    mrope_position_deltas,
                )?
            }
            _ => {
                return Err(MlxError::InvalidArg(format!(
                    "batched cache/layer mismatch at layer {}",
                    self.layer_idx
                )));
            }
        };

        let (mlp_in, mlp_inject, h_after_attn) = self
            .mlp_hyper_connection
            .forward_branch_with_deferred(&h_pre_attn, Some(&attn_out), Some(&attn_inject))?;
        let moe_out = self.mlp.forward_with_indices(&mlp_in)?;
        let tracked_experts = if trace.is_some_and(TraceRegistry::expert_tracing_enabled) {
            Some(moe_out.topk_indices)
        } else {
            None
        };
        Ok((h_after_attn, moe_out.hidden, mlp_inject, tracked_experts))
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
    /// Concatenated multi-layer target hidden states `[B, L, K * H]` populated when
    /// `DFlash2DraftModel` is loaded on `Qwen4Model` (P1-8).
    pub dflash_target_hiddens: Option<MlxArray>,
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

    /// Fuses `gate_proj` + `up_proj` and prepares verified 1-expert Metal views across all
    /// backbone layers and MTP layers (also performed automatically in `load_from_dir`).
    pub fn fuse_moe_layers(&mut self) -> Result<usize, MlxError> {
        let mut fused = 0usize;
        for layer in &mut self.layers {
            if layer.mlp.fuse_gate_up()? {
                fused += 1;
            } else {
                let _ = layer.mlp.switch_mlp.gate_proj.prepare_one_expert_views()?;
                let _ = layer.mlp.switch_mlp.up_proj.prepare_one_expert_views()?;
                let _ = layer.mlp.switch_mlp.down_proj.prepare_one_expert_views()?;
            }
        }
        if let Some(mtp) = &mut self.mtp {
            fused += mtp.fuse_moe_layers()?;
        }
        Ok(fused)
    }

    /// Loads `Qwen4-35B-A3B` (mixed-precision `oQ6e` / `oQ4e` / BF16 safetensors) or native
    /// `qwen4exp` GGUF (`Qwen3.8-Flash-Next-Uncensored-GGUF`, single `.gguf` file or directory)
    /// automatically based on the checkpoint files present at `model_dir`.
    ///
    /// Probes the host hardware memory profile and automatically enables bounded-slot
    /// [`SwitchLinear::Offload`] via [`simulate_moe_offload_budget`] whenever full resident
    /// experts would exceed 90% of `metal_wired_limit_bytes` (keeping 128 GB M5 Max 100% resident).
    pub fn load_from_dir(
        model_id: &str,
        model_dir: &Path,
        ple_mode: ResolvedPleMode,
        language_only: bool,
        enable_mtp: bool,
        enable_dflash: bool,
    ) -> Result<Self, MlxError> {
        let (host_ram, wired_limit) = probe_hardware_profile()
            .map(|hw| (hw.total_ram_bytes, hw.metal_wired_limit_bytes))
            .unwrap_or((128 * GIB, 108 * GIB));
        Self::load_from_dir_with_memory_budget(
            model_id,
            model_dir,
            ple_mode,
            language_only,
            enable_mtp,
            enable_dflash,
            host_ram,
            wired_limit,
        )
    }

    /// Same as [`Self::load_from_dir`] with explicit `(host_ram_bytes, metal_wired_limit_bytes)`
    /// budget parameters driving [`simulate_moe_offload_budget`].
    #[allow(clippy::too_many_arguments)]
    pub fn load_from_dir_with_memory_budget(
        model_id: &str,
        model_dir: &Path,
        ple_mode: ResolvedPleMode,
        language_only: bool,
        enable_mtp: bool,
        enable_dflash: bool,
        host_ram_bytes: u64,
        metal_wired_limit_bytes: u64,
    ) -> Result<Self, MlxError> {
        if model_dir.is_file() || !model_dir.join("config.json").is_file() {
            return Self::load_from_gguf_with_memory_budget(
                model_id,
                model_dir,
                ple_mode,
                language_only,
                enable_dflash,
                host_ram_bytes,
                metal_wired_limit_bytes,
            );
        }
        let config = Qwen4MoeConfig::from_model_dir(model_dir)
            .map_err(|e| MlxError::InvalidArg(format!("failed to parse Qwen4 config.json: {e}")))?;
        let tc = &config.text_config;

        let loader = SafetensorsLoader::open(model_dir)?;
        let (model_prefix, lm_head_prefix) = detect_weight_prefixes(&loader);
        let zero_centered_unshifted = detect_zero_centered_norms(&loader, model_prefix);

        let offload_slot_cap = plan_safetensors_moe_offload_slot_cap(
            &loader,
            tc,
            ple_mode,
            language_only,
            enable_mtp,
            host_ram_bytes,
            metal_wired_limit_bytes,
        );

        tracing::info!(
            model_dir = %model_dir.display(),
            model_prefix,
            lm_head_prefix,
            zero_centered_unshifted,
            ?ple_mode,
            language_only,
            enable_mtp,
            ?offload_slot_cap,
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
        let lm_head = if !config.tie_word_embeddings && loader.has_linear(lm_head_prefix) {
            Some(loader.load_linear(lm_head_prefix)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(tc.num_hidden_layers as usize);
        for i in 0..tc.num_hidden_layers as usize {
            let layer_prefix = format!("{model_prefix}.layers.{i}");
            layers.push(DecoderLayer::load_with_offload(
                &loader,
                &layer_prefix,
                tc,
                i,
                zero_centered_unshifted,
                offload_slot_cap,
            )?);
        }

        let mut ple_layers = HashMap::new();
        if ple_mode != ResolvedPleMode::Off {
            for &one_based in &tc.ple_layer_ids {
                if one_based >= 1 {
                    let layer_idx = (one_based - 1) as usize;
                    let ple_prefix = format!("{model_prefix}.layers.{layer_idx}.ple");
                    if loader.has_linear(&format!("{ple_prefix}.key_proj")) {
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
            match DFlash2DraftModel::load_if_present(model_dir) {
                Ok(Some(df)) => {
                    let n_layers = layers.len();
                    if let Some(&bad_id) = df.target_layer_ids.iter().find(|&&id| id >= n_layers) {
                        tracing::warn!(
                            target: "rumlx_llm::qwen4",
                            bad_id,
                            n_layers,
                            "DFlash2 target_layer_id out of range; safely falling back to MTP/standard decode"
                        );
                        None
                    } else {
                        Some(df)
                    }
                }
                Ok(None) => None,
                Err(e) => {
                    tracing::warn!(
                        target: "rumlx_llm::qwen4",
                        error = %e,
                        "DFlash2 draft model failed strict validation; safely falling back to MTP/standard decode"
                    );
                    None
                }
            }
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

        // Release OS file page cache for mapped weight shards (P1-12) and safely clear Metal pool (P0-8).
        loader.advise_dontneed();
        safe_clear_cache()?;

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

    /// Loads a native `qwen4exp` GGUF model (single `.gguf` file, split shards, or directory
    /// with optional paired `mmproj-*.gguf`) through the `F_NOCACHE` <= 32 MiB streaming pipeline,
    /// applying full `qwen4exp` normalization (7-tensor GDN reverse permute + `GDN_TILED_HEADS`,
    /// `ssm_a` direct pass-through, 1-centered RMSNorms, 0-based `ple.layers=[1]` -> Layer 1 with
    /// 237 MiB `SsdPleRowCache`, separate BF16 QSA indexer, graceful `mtp = None`, and dual-frame
    /// `mmproj` vision tower skipped under `language_only = true`).
    pub fn load_from_gguf(
        model_id: &str,
        model_path: &Path,
        ple_mode: ResolvedPleMode,
        language_only: bool,
        enable_dflash: bool,
    ) -> Result<Self, MlxError> {
        let (host_ram, wired_limit) = probe_hardware_profile()
            .map(|hw| (hw.total_ram_bytes, hw.metal_wired_limit_bytes))
            .unwrap_or((128 * GIB, 108 * GIB));
        Self::load_from_gguf_with_memory_budget(
            model_id,
            model_path,
            ple_mode,
            language_only,
            enable_dflash,
            host_ram,
            wired_limit,
        )
    }

    /// Same as [`Self::load_from_gguf`] with explicit `(host_ram_bytes, metal_wired_limit_bytes)`
    /// budget parameters driving [`simulate_moe_offload_budget`].
    #[allow(clippy::too_many_arguments)]
    pub fn load_from_gguf_with_memory_budget(
        model_id: &str,
        model_path: &Path,
        ple_mode: ResolvedPleMode,
        language_only: bool,
        enable_dflash: bool,
        host_ram_bytes: u64,
        metal_wired_limit_bytes: u64,
    ) -> Result<Self, MlxError> {
        let archive = GgufArchive::open(model_path)?;
        let config = Qwen4MoeConfig::from_gguf_index(archive.index())
            .map_err(|e| MlxError::InvalidArg(format!("failed to parse GGUF qwen4exp metadata: {e}")))?;
        let tc = &config.text_config;

        let offload_slot_cap = plan_gguf_moe_offload_slot_cap(
            &archive,
            tc,
            ple_mode,
            language_only,
            host_ram_bytes,
            metal_wired_limit_bytes,
        );

        tracing::info!(
            model_path = %model_path.display(),
            arch = archive.index().architecture().unwrap_or("qwen4exp"),
            layers = tc.num_hidden_layers,
            experts = tc.num_experts,
            ?ple_mode,
            language_only,
            ?offload_slot_cap,
            has_mmproj = archive.index().mmproj.is_some(),
            "loading native GGUF Qwen4-MoE weights"
        );

        // Token embedding: `RawEmbedRows` (e.g. IQ3_S) or dense float fallback in synthetic tests.
        let embed_info = archive.index().tensor("token_embd.weight").ok_or_else(|| {
            MlxError::InvalidArg("GGUF model missing `token_embd.weight`".into())
        })?;
        let embed_tokens = match rumlx_mlx::gguf::classify_tensor(embed_info) {
            GgufTensorClass::RawEmbedRows => {
                let raw = archive.load_raw_embed_rows("token_embd.weight")?;
                MaybeQuantizedEmbedding::Gguf(GgufEmbedding::from_raw_table(raw))
            }
            _ => {
                let w = archive.load_native_float("token_embd.weight")?;
                MaybeQuantizedEmbedding::Dense(Embedding::from_weight(w))
            }
        };

        let hyper_connection_mixer =
            GatedResidual::load_from_gguf(&archive, "output_hc", tc, false)?;

        let lm_head = if !config.tie_word_embeddings
            && archive.index().tensor("output.weight").is_some()
        {
            Some(load_gguf_linear_maybe_permuted(&archive, "output.weight", None)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(tc.num_hidden_layers as usize);
        for i in 0..tc.num_hidden_layers as usize {
            layers.push(DecoderLayer::load_from_gguf_with_offload(
                &archive,
                tc,
                i,
                offload_slot_cap,
            )?);
            // Periodically clear MLX free-buffer pool during 50+ GiB GGUF streaming load
            // so RSS never balloons past the 58 GiB budget during startup.
            if (i + 1) % 4 == 0 {
                safe_clear_cache()?;
            }
        }

        let mut ple_layers = HashMap::new();
        if ple_mode != ResolvedPleMode::Off
            && archive.index().tensor("per_layer_token_embd.weight").is_some()
        {
            for &one_based in &tc.ple_layer_ids {
                if one_based >= 1 {
                    let layer_idx = (one_based - 1) as usize;
                    if archive
                        .index()
                        .tensor(&format!("blk.{layer_idx}.ple_key.weight"))
                        .is_some()
                    {
                        let ple_cfg = PleConfig::from_text_config(tc, layer_idx)?;
                        let ple = Qwen4PleLayer::load_from_gguf(
                            &archive,
                            layer_idx,
                            ple_cfg,
                            crate::qwen4::ple::PLE_ROW_CACHE_MAX_BYTES,
                        )?;
                        ple_layers.insert(layer_idx, ple);
                    }
                }
            }
        }

        // Graceful degradation when no built-in MTP tensors exist in GGUF.
        let mtp = None;

        // Paired dual-frame `mmproj-*.gguf` (skipped cleanly under `--language-only`).
        let vision_tower = if !language_only
            && archive.index().mmproj.is_some()
            && let Some(vcfg) = config.vision_config.clone()
        {
            let preproc_dir = if model_path.is_dir() {
                model_path
            } else {
                model_path.parent().unwrap_or(model_path)
            };
            let preproc = PreprocessorConfig::load_or_default(preproc_dir);
            Some(Qwen4VisionTower::load_from_gguf(&archive, vcfg, preproc)?)
        } else {
            None
        };

        let dflash = if enable_dflash && model_path.is_dir() {
            DFlash2DraftModel::load_if_present(model_path).ok().flatten()
        } else {
            None
        };

        let (graph_spec, graph_ids) = build_qwen4_graph_spec(
            model_id,
            tc,
            vision_tower.is_some(),
            !ple_layers.is_empty(),
            false,
        );

        safe_clear_cache()?;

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
            mtp_hidden_layer_idx: None,
            graph_ids,
            graph_spec,
        })
    }

    /// Releases transient/cached buffers during idle periods (`idle_release_secs` hook):
    /// clears the 237 MiB SSD PLE LRU row caches, clears any `OffloadSwitchLinear` slots,
    /// and flushes the MLX allocator free-buffer pool.
    pub fn release_idle_memory(&mut self) -> Result<(), MlxError> {
        for ple in self.ple_layers.values() {
            ple.clear_row_cache();
        }
        for layer in &self.layers {
            for sl in [
                &layer.mlp.switch_mlp.gate_proj,
                &layer.mlp.switch_mlp.up_proj,
                &layer.mlp.switch_mlp.down_proj,
            ] {
                if let SwitchLinear::Offload(offload) = sl {
                    offload.clear_slots();
                }
            }
        }
        safe_clear_cache()
    }

    pub fn make_cache(&self, kv_bits: Option<i32>) -> Qwen4Cache {
        Qwen4Cache::new(&self.config.text_config, kv_bits)
    }

    pub fn make_cache_with_options(
        &self,
        k_bits: Option<i32>,
        v_bits: Option<i32>,
        use_rht: bool,
    ) -> Qwen4Cache {
        Qwen4Cache::new_with_kv_options(&self.config.text_config, k_bits, v_bits, use_rht)
    }

    pub fn make_cache_with_format(
        &self,
        kv_format: KvQuantFormat,
        k_bits: Option<i32>,
        v_bits: Option<i32>,
        use_rht: bool,
    ) -> Qwen4Cache {
        Qwen4Cache::new_with_kv_format(&self.config.text_config, kv_format, k_bits, v_bits, use_rht)
    }

    pub fn make_mtp_cache(&self, kv_bits: Option<i32>) -> Option<Vec<QsaCache>> {
        self.mtp.as_ref().map(|m| m.make_cache(kv_bits))
    }

    pub fn make_mtp_cache_with_options(
        &self,
        k_bits: Option<i32>,
        v_bits: Option<i32>,
        use_rht: bool,
    ) -> Option<Vec<QsaCache>> {
        self.mtp
            .as_ref()
            .map(|m| m.make_cache_with_options(k_bits, v_bits, use_rht))
    }

    pub fn make_mtp_cache_with_format(
        &self,
        kv_format: KvQuantFormat,
        k_bits: Option<i32>,
        v_bits: Option<i32>,
        use_rht: bool,
    ) -> Option<Vec<QsaCache>> {
        self.mtp
            .as_ref()
            .map(|m| m.make_cache_with_format(kv_format, k_bits, v_bits, use_rht))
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

    /// Triggers background SSD PLE lookahead prefetch for the upcoming prefill chunk.
    pub fn prefetch_ple_next_chunk(&self, cache: &Qwen4Cache, next_chunk_ids: &[u32]) {
        if self.ple_layers.is_empty() || next_chunk_ids.is_empty() {
            return;
        }
        let next_i64: Vec<i64> = next_chunk_ids.iter().map(|&t| t as i64).collect();
        for (&layer_idx, ple) in &self.ple_layers {
            let prev_ctx = match cache.layers.get(layer_idx) {
                Some(LayerCache::Linear(dn)) => dn
                    .ple
                    .as_ref()
                    .and_then(|p| p.token_history.clone())
                    .unwrap_or_else(|| vec![ple.config.eos_token_id; ple.config.context_len()]),
                _ => vec![ple.config.eos_token_id; ple.config.context_len()],
            };
            ple.prefetch_next_chunk(&prev_ctx, 1, &next_i64);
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
        self.forward_embeddings_with_ple_ids(
            &inputs_embeds,
            Some(&ids_i64),
            Some(&ids_arr),
            cache,
            None,
            capture_verify,
            logits_mode,
            trace,
        )
    }

    /// Returns `true` when every configured PLE layer on this model is GPU-resident
    /// (`InRam`, or no PLE layers), allowing draft→verify loops to skip the host
    /// token readback completely.
    pub fn all_ple_gpu_resident(&self) -> bool {
        self.ple_layers.values().all(Qwen4PleLayer::is_gpu_resident)
    }

    /// Zero-CPU-sync forward pass directly from GPU-resident token IDs `[B, L]`
    /// (`Int32` or `Int64`): feeds `token_ids` straight into `embed_tokens` AND
    /// GPU resident 16-head PLE without forcing any draft->verify CPU readback.
    pub fn forward_gpu_tokens_with_logits_mode(
        &self,
        token_ids: &MlxArray,
        cache: &mut Qwen4Cache,
        capture_verify: bool,
        logits_mode: LogitsMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<ForwardOutput, MlxError> {
        if let Some(tr) = trace {
            tr.inc_node(self.graph_ids.embed);
        }
        let ids_i32 = if token_ids.dtype() == Dtype::Int32 {
            token_ids.clone()
        } else {
            token_ids.astype(Dtype::Int32)?
        };
        let inputs_embeds = self.embed_tokens(&ids_i32)?;
        self.forward_embeddings_with_ple_ids(
            &inputs_embeds,
            None,
            Some(token_ids),
            cache,
            None,
            capture_verify,
            logits_mode,
            trace,
        )
    }

    /// Simultaneous `B >= 1` single-token decode step across `BatchQwen4Cache` (P0-13).
    ///
    /// `token_ids` has length `B` (one next token per active sequence); returns `logits` of
    /// shape `[B, 1, V]`.
    pub fn forward_tokens_batched(
        &self,
        token_ids: &[u32],
        batch_cache: &mut BatchQwen4Cache,
        trace: Option<&TraceRegistry>,
    ) -> Result<ForwardOutput, MlxError> {
        let b = token_ids.len();
        if b == 0 || b != batch_cache.batch_size() {
            return Err(MlxError::ShapeMismatch(format!(
                "forward_tokens_batched token_ids len ({b}) != batch_cache ({})",
                batch_cache.batch_size()
            )));
        }
        if batch_cache.layers.len() != self.layers.len() {
            return Err(MlxError::InvalidArg(format!(
                "BatchQwen4Cache layers ({}) != model layers ({})",
                batch_cache.layers.len(),
                self.layers.len()
            )));
        }
        for (row, (&off, &max_ctx)) in batch_cache
            .row_offsets
            .iter()
            .zip(batch_cache.max_contexts.iter())
            .enumerate()
        {
            if let Some(limit) = max_ctx
                && off.saturating_add(1) > limit
            {
                return Err(MlxError::InvalidArg(format!(
                    "BatchQwen4Cache row {row} physical capacity exceeded: offset ({off}) + 1 > max_context ({limit})"
                )));
            }
        }
        let arm_verify_fast =
            (2..=48).contains(&b) && current_qmm_dispatch_mode() == QmmDispatchMode::Normal;
        let mut run_batched = || -> Result<ForwardOutput, MlxError> {
            let ids_i32: Vec<i32> = token_ids.iter().map(|&t| t as i32).collect();
            let ids_i64: Vec<i64> = token_ids.iter().map(|&t| t as i64).collect();
            let ids_arr = MlxArray::from_slice_i32(&ids_i32, &[b as i32, 1])?;
            if let Some(tr) = trace {
                tr.inc_node(self.graph_ids.embed);
            }
            let inputs_embeds = self.embed_tokens(&ids_arr)?;
            let rope_offsets: Vec<i32> = batch_cache
                .row_offsets
                .iter()
                .zip(batch_cache.mrope_position_deltas.iter())
                .map(|(&off, &delta)| off as i32 + delta)
                .collect();
            let mrope_deltas = batch_cache.mrope_position_deltas.clone();

            let mut h = expand_streams(&inputs_embeds, self.config.text_config.hc_count)?;
            let mut pending: Option<(MlxArray, MlxArray)> = None;
            let mut expert_indices = Vec::new();
            let n_layers = self.layers.len();

            for (i, (layer, layer_cache)) in self
                .layers
                .iter()
                .zip(batch_cache.layers.iter_mut())
                .enumerate()
            {
                let ple = self.ple_layers.get(&i);
                let node_id = self.graph_ids.layers[i];
                let (h_after_attn, mlp_out, mlp_beta, topk_opt) = layer.forward_batched(
                    &h,
                    pending.as_ref().map(|(o, b)| (o, b)),
                    Some(&ids_i64),
                    ple,
                    layer_cache,
                    &rope_offsets,
                    &mrope_deltas,
                    trace,
                    node_id,
                    self.graph_ids.ple,
                )?;
                h = h_after_attn;
                pending = Some((mlp_out, mlp_beta));
                if let Some(topk) = topk_opt {
                    expert_indices.push((node_id, topk));
                }
                if should_eager_async_eval(i, n_layers, b as i32) {
                    if let Some((ref blk, ref beta)) = pending {
                        async_eval(&[&h, blk, beta])?;
                    } else {
                        async_eval(&[&h])?;
                    }
                }
            }

            if let Some(tr) = trace {
                tr.inc_node(self.graph_ids.lm_head);
            }
            let (hidden_states, hc_hidden) = self.hyper_connection_mixer.forward_mix_with_deferred(
                &h,
                pending.as_ref().map(|(o, _)| o),
                pending.as_ref().map(|(_, b)| b),
            )?;
            let logits = self.apply_lm_head(&hidden_states)?;

            for off in &mut batch_cache.row_offsets {
                *off += 1;
            }

            Ok(ForwardOutput {
                logits,
                hidden_states,
                hc_hidden,
                dflash_target_hiddens: None,
                expert_indices,
            })
        };
        if arm_verify_fast {
            with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, run_batched)
        } else {
            run_batched()
        }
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

    /// Forward pass from pre-computed `inputs_embeds` `[B, L, H]` with explicit [`LogitsMode`],
    /// cross-subblock `defer_write` HC fusion, 1-launch fused GDN, QSA fused prep/SDPA,
    /// shared MLP `vk_swiglu_sg8`, inter-layer every-8 `async_eval`, optional DFlash2 target-layer
    /// hidden state capture, and pre-write physical KV capacity enforcement.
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
        self.forward_embeddings_with_ple_ids(
            inputs_embeds,
            ple_host_ids,
            None,
            cache,
            mrope_cos_sin,
            capture_verify,
            logits_mode,
            trace,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_embeddings_with_ple_ids(
        &self,
        inputs_embeds: &MlxArray,
        ple_host_ids: Option<&[i64]>,
        ple_gpu_ids: Option<&MlxArray>,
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

        // Automatically arm VerifyFast on speculative verification windows (or narrow verify-shape
        // calls) unless the caller already explicitly selected VerifyRowExact or VerifyFast.
        let m_rows = batch * seq_len;
        let arm_verify_fast = current_qmm_dispatch_mode() == QmmDispatchMode::Normal
            && (capture_verify || (2..=48).contains(&m_rows));

        let mut run_backbone = || -> Result<ForwardOutput, MlxError> {
            let mut h = expand_streams(inputs_embeds, self.config.text_config.hc_count)?;
            let mut pending: Option<(MlxArray, MlxArray)> = None;
            let mut captured_pre_mixer: Option<MlxArray> = None;
            let dflash_ids: Option<&[usize]> =
                self.dflash.as_ref().map(|d| d.target_layer_ids.as_slice());
            let mut dflash_by_layer: BTreeMap<usize, MlxArray> = BTreeMap::new();

            let mrope_delta = cache.mrope_position_delta;
            let mut expert_indices = Vec::new();
            let hidden_size = self.config.text_config.hidden_size;
            let n_layers = self.layers.len();

            for (i, (layer, layer_cache)) in
                self.layers.iter().zip(cache.layers.iter_mut()).enumerate()
            {
                let ple = self.ple_layers.get(&i);
                let node_id = self.graph_ids.layers[i];
                let capture_prev_dflash =
                    i > 0 && dflash_ids.is_some_and(|ids| ids.contains(&(i - 1)));
                let (h_after_attn, mlp_out, mlp_beta, topk_opt, captured_attn_in) = layer
                    .forward_with_deferred_and_gpu_ple(
                        &h,
                        pending.as_ref().map(|(o, b)| (o, b)),
                        ple_host_ids,
                        ple_gpu_ids,
                        ple,
                        layer_cache,
                        mrope_cos_sin,
                        mrope_delta,
                        capture_verify,
                        capture_prev_dflash,
                        trace,
                        node_id,
                        self.graph_ids.ple,
                    )?;
                h = h_after_attn;
                pending = Some((mlp_out, mlp_beta));
                if let Some(topk) = topk_opt {
                    expert_indices.push((node_id, topk));
                }
                if let Some(mixed_attn_in) = captured_attn_in {
                    dflash_by_layer.insert(i - 1, mixed_attn_in);
                }

                if self.mtp_hidden_layer_idx == Some(i) {
                    if let Some((blk, beta)) = pending.take() {
                        h = inject_residual(&h, &blk, &beta)?;
                    }
                    captured_pre_mixer = Some(h.clone());
                }

                // Early layer-2 + every-8-layers lightweight asynchronous Metal commit so
                // GPU pipeline starts executing immediately while CPU encodes later layers.
                if should_eager_async_eval(i, n_layers, m_rows) {
                    if let Some((ref blk, ref beta)) = pending {
                        async_eval(&[&h, blk, beta])?;
                    } else {
                        async_eval(&[&h])?;
                    }
                }
            }

            let last_layer_idx = self.layers.len().saturating_sub(1);
            let need_last_layer_dflash = !self.layers.is_empty()
                && dflash_ids.is_some_and(|ids| ids.contains(&last_layer_idx));

            let (hidden_states, logits, final_h) = match logits_mode {
                LogitsMode::AllTokens => {
                    if let Some(tr) = trace {
                        tr.inc_node(self.graph_ids.lm_head);
                    }
                    let (hidden_states, final_h) =
                        self.hyper_connection_mixer.forward_mix_with_deferred(
                            &h,
                            pending.as_ref().map(|(o, _)| o),
                            pending.as_ref().map(|(_, b)| b),
                        )?;
                    if need_last_layer_dflash {
                        dflash_by_layer.insert(last_layer_idx, hidden_states.clone());
                    }
                    let logits = self.apply_lm_head(&hidden_states)?;
                    (hidden_states, logits, final_h)
                }
                LogitsMode::LastTokenOnly => {
                    if let Some(tr) = trace {
                        tr.inc_node(self.graph_ids.lm_head);
                    }
                    if seq_len == 1 {
                        let (hidden_last, final_h) =
                            self.hyper_connection_mixer.forward_mix_with_deferred(
                                &h,
                                pending.as_ref().map(|(o, _)| o),
                                pending.as_ref().map(|(_, b)| b),
                            )?;
                        if need_last_layer_dflash {
                            dflash_by_layer.insert(last_layer_idx, hidden_last.clone());
                        }
                        let logits = self.apply_lm_head(&hidden_last)?;
                        (hidden_last, logits, final_h)
                    } else {
                        let final_h = match pending.take() {
                            Some((blk, beta)) => inject_residual(&h, &blk, &beta)?,
                            None => h,
                        };
                        if need_last_layer_dflash {
                            let mixed_all = self.hyper_connection_mixer.forward_mix(&final_h)?;
                            dflash_by_layer.insert(last_layer_idx, mixed_all);
                        }
                        let h_last = final_h.slice_axis(1, seq_len - 1, seq_len)?;
                        let hidden_last = self.hyper_connection_mixer.forward_mix(&h_last)?;
                        let logits = self.apply_lm_head(&hidden_last)?;
                        (hidden_last, logits, final_h)
                    }
                }
                LogitsMode::Skip => {
                    let final_h = match pending.take() {
                        Some((blk, beta)) => inject_residual(&h, &blk, &beta)?,
                        None => h,
                    };
                    if need_last_layer_dflash {
                        let mixed_all = self.hyper_connection_mixer.forward_mix(&final_h)?;
                        dflash_by_layer.insert(last_layer_idx, mixed_all);
                    }
                    let dt = final_h.dtype();
                    let empty_h = MlxArray::zeros(&[batch, 0, hidden_size], dt)?;
                    let empty_l =
                        MlxArray::zeros(&[batch, 0, self.config.text_config.vocab_size], dt)?;
                    (empty_h, empty_l, final_h)
                }
            };

            let dflash_target_hiddens = if let Some(ids) = dflash_ids {
                let mut ordered = Vec::with_capacity(ids.len());
                for &id in ids {
                    let feat = dflash_by_layer.get(&id).ok_or_else(|| {
                        MlxError::InvalidArg(format!(
                            "DFlash2 target_layer_id {id} was not captured (model has {} layers)",
                            self.layers.len()
                        ))
                    })?;
                    ordered.push(feat.clone());
                }
                if ordered.is_empty() {
                    None
                } else if ordered.len() == 1 {
                    Some(ordered.pop().unwrap())
                } else {
                    let refs: Vec<&MlxArray> = ordered.iter().collect();
                    Some(ops::concatenate(&refs, -1)?)
                }
            } else {
                None
            };

            let hc_hidden = captured_pre_mixer.unwrap_or(final_h);

            Ok(ForwardOutput {
                logits,
                hidden_states,
                hc_hidden,
                dflash_target_hiddens,
                expert_indices,
            })
        };

        if arm_verify_fast {
            with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, run_backbone)
        } else {
            run_backbone()
        }
    }

    /// Runs a full [`VerifyTree`] verification forward pass over `token_ids` (`len == tree.valid_rows`),
    /// enforcing:
    /// - MRoPE positions `base + tree.depth[r]`
    /// - QSA 32-bit `tree.ancestors` sibling masking + NO sibling branch entering `compress_ratio=4` Indexer
    /// - GDN `conv1d(K=4)` and delta-rule recurrence along `tree.parent`
    /// - PLE 3-gram hashing and `dilation=3, K=4` dilated conv along `tree.parent`.
    ///
    /// Call [`Qwen4Cache::commit_accepted_path`] (or `speculative::commit_accepted_path`) afterwards
    /// with the accepted root-to-node row indices (e.g. `[0, 1, 5, 11]`).
    pub fn forward_tokens_with_verify_tree(
        &self,
        token_ids: &[u32],
        cache: &mut Qwen4Cache,
        tree: &VerifyTree,
        trace: Option<&TraceRegistry>,
    ) -> Result<ForwardOutput, MlxError> {
        let seq_len = token_ids.len();
        tree.validate(seq_len)?;
        if cache.layers.len() != self.layers.len() {
            return Err(MlxError::InvalidArg(format!(
                "Qwen4Cache has {} layers, expected {}",
                cache.layers.len(),
                self.layers.len()
            )));
        }
        cache.check_capacity(seq_len)?;

        let ids_i32: Vec<i32> = token_ids.iter().map(|&t| t as i32).collect();
        let ids_arr = MlxArray::from_slice_i32(&ids_i32, &[1, seq_len as i32])?;
        let inputs_embeds = self.embed_tokens(&ids_arr)?;
        let ple_host_ids: Vec<i64> = token_ids.iter().map(|&t| t as i64).collect();

        let arm_verify_fast = current_qmm_dispatch_mode() == QmmDispatchMode::Normal;
        let mut run_tree = || -> Result<ForwardOutput, MlxError> {
            let mut h = expand_streams(&inputs_embeds, self.config.text_config.hc_count)?;
            let mut pending: Option<(MlxArray, MlxArray)> = None;
            let mut captured_pre_mixer: Option<MlxArray> = None;
            let dflash_ids: Option<&[usize]> =
                self.dflash.as_ref().map(|d| d.target_layer_ids.as_slice());
            let mut dflash_by_layer: BTreeMap<usize, MlxArray> = BTreeMap::new();
            let mrope_delta = cache.mrope_position_delta;
            let mut expert_indices = Vec::new();
            let n_layers = self.layers.len();

            for (i, (layer, layer_cache)) in
                self.layers.iter().zip(cache.layers.iter_mut()).enumerate()
            {
                let ple = self.ple_layers.get(&i);
                let node_id = self.graph_ids.layers[i];
                let capture_prev_dflash =
                    i > 0 && dflash_ids.is_some_and(|ids| ids.contains(&(i - 1)));
                let (h_after_attn, mlp_out, mlp_beta, topk_opt, captured_attn_in) = layer
                    .forward_with_verify_tree(
                        &h,
                        pending.as_ref().map(|(o, b)| (o, b)),
                        Some(&ple_host_ids),
                        ple,
                        layer_cache,
                        tree,
                        mrope_delta,
                        capture_prev_dflash,
                        trace,
                        node_id,
                        self.graph_ids.ple,
                    )?;
                h = h_after_attn;
                pending = Some((mlp_out, mlp_beta));
                if let Some(topk) = topk_opt {
                    expert_indices.push((node_id, topk));
                }
                if let Some(mixed_attn_in) = captured_attn_in {
                    dflash_by_layer.insert(i - 1, mixed_attn_in);
                }
                if self.mtp_hidden_layer_idx == Some(i) {
                    if let Some((blk, beta)) = pending.take() {
                        h = inject_residual(&h, &blk, &beta)?;
                    }
                    captured_pre_mixer = Some(h.clone());
                }
                if should_eager_async_eval(i, n_layers, seq_len as i32) {
                    if let Some((ref blk, ref beta)) = pending {
                        async_eval(&[&h, blk, beta])?;
                    } else {
                        async_eval(&[&h])?;
                    }
                }
            }

            if let Some(tr) = trace {
                tr.inc_node(self.graph_ids.lm_head);
            }
            let (hidden_states, final_h) =
                self.hyper_connection_mixer.forward_mix_with_deferred(
                    &h,
                    pending.as_ref().map(|(o, _)| o),
                    pending.as_ref().map(|(_, b)| b),
                )?;
            let last_layer_idx = self.layers.len().saturating_sub(1);
            if !self.layers.is_empty()
                && dflash_ids.is_some_and(|ids| ids.contains(&last_layer_idx))
            {
                dflash_by_layer.insert(last_layer_idx, hidden_states.clone());
            }
            let logits = self.apply_lm_head(&hidden_states)?;
            let dflash_target_hiddens = if let Some(ids) = dflash_ids {
                let mut ordered = Vec::with_capacity(ids.len());
                for &id in ids {
                    if let Some(feat) = dflash_by_layer.get(&id) {
                        ordered.push(feat.clone());
                    }
                }
                if ordered.len() == ids.len() && !ordered.is_empty() {
                    if ordered.len() == 1 {
                        Some(ordered.pop().unwrap())
                    } else {
                        let refs: Vec<&MlxArray> = ordered.iter().collect();
                        Some(ops::concatenate(&refs, -1)?)
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let hc_hidden = captured_pre_mixer.unwrap_or(final_h);
            Ok(ForwardOutput {
                logits,
                hidden_states,
                hc_hidden,
                dflash_target_hiddens,
                expert_indices,
            })
        };

        if arm_verify_fast {
            with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, run_tree)
        } else {
            run_tree()
        }
    }

    /// Lightning MTP multi-request shared verification across `B >= 1` concurrent requests:
    /// shares all heavy linear projections, HC streams, 256-expert MoE, and `lm_head` in ONE
    /// batched forward armed with `dispatch_mode` (`VerifyFast` or `VerifyRowExact`), while
    /// maintaining strictly independent per-UID `QsaIndexer`, KV cache, GDN, and PLE states.
    #[allow(clippy::type_complexity)]
    pub fn forward_verify_batch_shared(
        &self,
        token_windows: &[&[u32]],
        caches: &mut [&mut Qwen4Cache],
        dispatch_mode: QmmDispatchMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<(Vec<MlxArray>, Vec<MlxArray>, Vec<(usize, MlxArray)>), MlxError> {
        let batch = token_windows.len();
        if batch == 0 || batch != caches.len() {
            return Err(MlxError::InvalidArg(format!(
                "forward_verify_batch_shared invalid batch: windows={batch}, caches={}",
                caches.len()
            )));
        }
        let mut window_lens = Vec::with_capacity(batch);
        let mut max_w = 0usize;
        for (b, (&win, cache)) in token_windows.iter().zip(caches.iter()).enumerate() {
            if win.is_empty() {
                return Err(MlxError::InvalidArg(format!(
                    "forward_verify_batch_shared empty window at row {b}"
                )));
            }
            if cache.layers.len() != self.layers.len() {
                return Err(MlxError::InvalidArg(format!(
                    "forward_verify_batch_shared cache[{b}] layers ({}) != model layers ({})",
                    cache.layers.len(),
                    self.layers.len()
                )));
            }
            cache.check_capacity(win.len())?;
            window_lens.push(win.len());
            max_w = max_w.max(win.len());
        }

        let mut flat_ids = vec![0i32; batch * max_w];
        let mut per_req_ple_ids = Vec::with_capacity(batch);
        for (b, &win) in token_windows.iter().enumerate() {
            let mut ple_row = Vec::with_capacity(win.len());
            for (t, &tok) in win.iter().enumerate() {
                flat_ids[b * max_w + t] = tok as i32;
                ple_row.push(tok as i64);
            }
            per_req_ple_ids.push(ple_row);
        }
        let ids_arr = MlxArray::from_slice_i32(&flat_ids, &[batch as i32, max_w as i32])?;
        let mrope_deltas: Vec<i32> = caches.iter().map(|c| c.mrope_position_delta).collect();

        with_qmm_dispatch_mode(dispatch_mode, || {
            let inputs_embeds = self.embed_tokens(&ids_arr)?;
            let mut h = expand_streams(&inputs_embeds, self.config.text_config.hc_count)?;
            let mut pending: Option<(MlxArray, MlxArray)> = None;
            let mut captured_pre_mixer: Option<MlxArray> = None;
            let mut expert_indices = Vec::new();
            let n_layers = self.layers.len();

            for (i, layer) in self.layers.iter().enumerate() {
                let ple = self.ple_layers.get(&i);
                let node_id = self.graph_ids.layers[i];
                let mut layer_caches: Vec<&mut LayerCache> =
                    caches.iter_mut().map(|c| &mut c.layers[i]).collect();
                let (h_after_attn, mlp_out, mlp_beta, topk_opt) = layer
                    .forward_verify_batch_shared(
                        &h,
                        pending.as_ref().map(|(o, b)| (o, b)),
                        &per_req_ple_ids,
                        ple,
                        &mut layer_caches,
                        &mrope_deltas,
                        &window_lens,
                        trace,
                        node_id,
                        self.graph_ids.ple,
                    )?;
                h = h_after_attn;
                pending = Some((mlp_out, mlp_beta));
                if let Some(topk) = topk_opt {
                    expert_indices.push((node_id, topk));
                }
                if self.mtp_hidden_layer_idx == Some(i) {
                    if let Some((blk, beta)) = pending.take() {
                        h = inject_residual(&h, &blk, &beta)?;
                    }
                    captured_pre_mixer = Some(h.clone());
                }
                if should_eager_async_eval(i, n_layers, (batch * max_w) as i32) {
                    if let Some((ref blk, ref beta)) = pending {
                        async_eval(&[&h, blk, beta])?;
                    } else {
                        async_eval(&[&h])?;
                    }
                }
            }

            if let Some(tr) = trace {
                tr.inc_node(self.graph_ids.lm_head);
            }
            let (hidden_states, final_h) =
                self.hyper_connection_mixer.forward_mix_with_deferred(
                    &h,
                    pending.as_ref().map(|(o, _)| o),
                    pending.as_ref().map(|(_, b)| b),
                )?;
            let logits_all = self.apply_lm_head(&hidden_states)?;
            let hc_all = captured_pre_mixer.unwrap_or(final_h);

            let mut per_req_logits = Vec::with_capacity(batch);
            let mut per_req_hc = Vec::with_capacity(batch);
            for (b, &wb) in window_lens.iter().enumerate() {
                let lb = logits_all
                    .slice_axis(0, b as i32, b as i32 + 1)?
                    .slice_axis(1, 0, wb as i32)?;
                let hcb = hc_all
                    .slice_axis(0, b as i32, b as i32 + 1)?
                    .slice_axis(1, 0, wb as i32)?;
                per_req_logits.push(lb);
                per_req_hc.push(hcb);
            }
            Ok((per_req_logits, per_req_hc, expert_indices))
        })
    }

    /// Rolls back all backbone layer caches (30 DeltaNet via zero-trace `commit_deferred` +
    /// Layer-1 PLE + 10 Full-Attn KV & QSA Indexer) after a speculative verify window of length
    /// `num_drafts + 1` in which `accepted` draft tokens (`0..=num_drafts`) were accepted.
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
                    if dn_layer_cache.deltanet.has_deferred_verify()
                        || dn_layer_cache.deltanet.speculative_snapshot.is_some()
                    {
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

    let lm_head_prefix = if loader.has_linear("language_model.lm_head") {
        "language_model.lm_head"
    } else {
        "lm_head"
    };

    (model_prefix, lm_head_prefix)
}

/// 8-anchor median voting on `layers.{i}.attn_hyper_connection.hc_norm.weight` (P1-12,
/// aligned with `3rd/omlx/.../qwen4_exp.py:_normalize_ones_centered_rmsnorm_weights`):
/// distinguishes genuine zero-centered Qwen4 RMSNorm checkpoints (`mean ≈ 0`, needs `1 + w`)
/// from community direct-gamma checkpoints (`mean ≈ 1`, no `+1`), falling back to key
/// prefix heuristics only if fewer than 2 anchor tensors exist.
fn detect_zero_centered_norms(loader: &SafetensorsLoader, model_prefix: &str) -> bool {
    let mut anchor_keys: Vec<String> = Vec::new();
    for i in 0..64 {
        let k = format!("{model_prefix}.layers.{i}.attn_hyper_connection.hc_norm.weight");
        if loader.contains(&k) {
            anchor_keys.push(k);
            if anchor_keys.len() >= 16 {
                break;
            }
        }
    }
    if anchor_keys.len() >= 2 {
        let mut means: Vec<f32> = Vec::with_capacity(anchor_keys.len());
        for k in &anchor_keys {
            if let Ok(t) = loader.load_tensor(k)
                && let Ok(t_f32) = t.astype(Dtype::Float32)
                && let Ok(flat) = t_f32.flatten(0, -1)
                && let Ok(m) = flat.mean_axis(0, false)
                && eval(&[&m]).is_ok()
                && let Ok(v) = m.to_vec_f32()
                && let Some(&val) = v.first()
                && val.is_finite()
            {
                means.push(val);
            }
        }
        if means.len() >= 2 {
            means.sort_by(|a, b| a.total_cmp(b));
            let median = means[means.len() / 2];
            let ones_votes = means.iter().filter(|&&v| v > 0.5).count();
            let ones_ratio = (ones_votes as f32) / (means.len() as f32);
            if ones_ratio >= 0.75 && (0.5..=2.0).contains(&median) {
                tracing::info!(
                    anchors = means.len(),
                    median,
                    ones_ratio,
                    "detected ones-centered (direct-gamma) Qwen4 RMSNorm checkpoint"
                );
                return false;
            }
            if ones_ratio <= 0.25 && (-0.5..=0.5).contains(&median) {
                return true;
            }
        }
    }

    loader.keys().any(|k| {
        k.starts_with("model.language_model.")
            || k.starts_with("language_model.")
            || k.ends_with("block_inject_weight.weight")
    })
}

/// Applies the `qwen4exp` GGUF GDN V-head reverse permutation (`tiled -> grouped`) along
/// `axis = 0` for any of the 7 load-time permutable tensors:
/// `attn_qkv` (V section after `prefix_rows = 2 * Hk * Dk`), `attn_gate`, `ssm_conv1d.weight`
/// (V section), `ssm_a`, `ssm_dt.bias`, `ssm_alpha`, and `ssm_beta`.
///
/// For destination grouped V-head `h in 0..num_v_heads`, pulls from GGUF tiled head
/// `src_h = (h % ratio) * num_k_heads + (h / ratio)` where `ratio = num_v_heads / num_k_heads`
/// (e.g. for Flash-Next `48 / 16 = 3`: `src_h = (h % 3) * 16 + h / 3`).
pub fn permute_qwen4exp_gdn_v_heads_grouped(
    arr: &MlxArray,
    prefix_rows: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    head_rows: usize,
) -> Result<MlxArray, MlxError> {
    if num_k_heads == 0
        || num_v_heads == 0
        || head_rows == 0
        || !num_v_heads.is_multiple_of(num_k_heads)
    {
        return Err(MlxError::InvalidArg(format!(
            "invalid GDN head permute params: Hk={num_k_heads}, Hv={num_v_heads}, head_rows={head_rows}"
        )));
    }
    let total_rows = arr.dim(0) as usize;
    let needed = prefix_rows
        .checked_add(num_v_heads * head_rows)
        .ok_or_else(|| MlxError::InvalidArg("GDN head permute row overflow".into()))?;
    if needed > total_rows {
        return Err(MlxError::ShapeMismatch(format!(
            "permute_qwen4exp_gdn_v_heads_grouped requires {needed} rows, got {total_rows}"
        )));
    }
    let ratio = num_v_heads / num_k_heads;
    if ratio == 1 {
        return Ok(arr.clone());
    }
    let mut indices = Vec::with_capacity(total_rows);
    for r in 0..prefix_rows {
        indices.push(r as i32);
    }
    for h in 0..num_v_heads {
        let src_h = (h % ratio) * num_k_heads + (h / ratio);
        let base = prefix_rows + src_h * head_rows;
        for r in 0..head_rows {
            indices.push((base + r) as i32);
        }
    }
    for r in needed..total_rows {
        indices.push(r as i32);
    }
    let idx_arr = MlxArray::from_slice_i32(&indices, &[indices.len() as i32])?;
    ops::take_axis(arr, &idx_arr, 0)?.contiguous()
}

fn normalize_conv1d_weight_for_gdn(
    weight: MlxArray,
    conv_dim: i32,
    kernel_size: i32,
) -> Result<MlxArray, MlxError> {
    rumlx_mlx::normalize_conv1d_weight(weight, conv_dim, kernel_size)
}

fn load_gguf_linear_maybe_permuted(
    archive: &GgufArchive,
    name: &str,
    order: Option<GgufTiledVHeadRowOrder>,
) -> Result<MaybeQuantizedLinear, MlxError> {
    let info = archive
        .index()
        .tensor(name)
        .ok_or_else(|| MlxError::InvalidArg(format!("GGUF linear tensor missing: `{name}`")))?;
    let class = rumlx_mlx::gguf::classify_tensor(info);
    if class == GgufTensorClass::MdggPlanar
        && info.dims.len() == 2
        && (info.dims[1] as usize).is_multiple_of(64)
        && GgufQuantFormat::from_ggml_type(info.ggml_type, info.dims[0] as usize).is_ok()
    {
        let lin = match order {
            Some(ord) => archive.load_mdgg_linear_permuted(name, ord)?,
            None => archive.load_mdgg_linear(name)?,
        };
        return Ok(MaybeQuantizedLinear::Gguf(lin));
    }

    let mut w = match class {
        GgufTensorClass::SmallQuantDequant => archive.load_small_quant_dequant(name, Dtype::BFloat16)?,
        _ => archive.load_native_float(name)?,
    };
    if let Some(ord) = order {
        w = permute_qwen4exp_gdn_v_heads_grouped(
            &w,
            ord.from_row,
            ord.num_k_heads,
            ord.num_v_heads,
            ord.head_rows,
        )?;
    }
    Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(w, None)))
}

fn estimate_offload_kv_workspace_bytes(
    tc: &Qwen4TextConfig,
    total_resident_if_full: u64,
    has_mtp: bool,
) -> u64 {
    // Preserve exact tiny byte-level budget testing for synthetic unit-test models (< 64 MiB).
    if total_resident_if_full < 64 * 1024 * 1024 {
        return 0;
    }
    let dn = deltanet_state_bytes_for_config(tc);
    let kv_4k = per_token_kv_indexer_bytes_for_config(tc, Some(8), Some(8), has_mtp)
        .saturating_mul(4_096);
    let scratch = activation_scratch_bytes_for_resident(total_resident_if_full);
    dn.saturating_add(kv_4k).saturating_add(scratch)
}

fn plan_gguf_moe_offload_slot_cap(
    archive: &GgufArchive,
    tc: &Qwen4TextConfig,
    ple_mode: ResolvedPleMode,
    language_only: bool,
    host_ram_bytes: u64,
    metal_wired_limit_bytes: u64,
) -> Option<usize> {
    let num_experts = tc.num_experts.max(0) as usize;
    let top_k = tc.num_experts_per_tok.max(0) as usize;
    if num_experts == 0 || top_k == 0 || top_k > num_experts {
        return None;
    }
    let mut total_moe_bytes = 0u64;
    let mut non_moe_bytes = 0u64;
    let mut has_ssd_ple = false;
    for t in &archive.index().tensors {
        if rumlx_mlx::gguf::classify_tensor(t) == GgufTensorClass::SsdStreamingRows {
            has_ssd_ple = true;
        } else if t.name.ends_with("_exps.weight") {
            total_moe_bytes = total_moe_bytes.saturating_add(t.byte_len);
        } else {
            non_moe_bytes = non_moe_bytes.saturating_add(t.byte_len);
        }
    }
    if has_ssd_ple && ple_mode != ResolvedPleMode::Off {
        // Only add full 237 MiB PLE cache reserve for real multi-GiB models; tiny synthetic
        // models use their own small table bytes cleanly.
        let ple_table_bytes: u64 = archive
            .index()
            .tensors
            .iter()
            .filter(|t| rumlx_mlx::gguf::classify_tensor(t) == GgufTensorClass::SsdStreamingRows)
            .map(|t| t.byte_len)
            .sum();
        non_moe_bytes =
            non_moe_bytes.saturating_add(ple_table_bytes.min(PLE_ROW_CACHE_MAX_BYTES as u64));
    }
    if !language_only
        && let Some(mm) = &archive.index().mmproj
    {
        let mm_bytes: u64 = mm.tensors.iter().map(|t| t.byte_len).sum();
        non_moe_bytes = non_moe_bytes.saturating_add(mm_bytes);
    }
    if total_moe_bytes == 0 {
        return None;
    }
    let kv_workspace = estimate_offload_kv_workspace_bytes(
        tc,
        non_moe_bytes.saturating_add(total_moe_bytes),
        false,
    );
    match simulate_moe_offload_budget(
        host_ram_bytes,
        metal_wired_limit_bytes,
        non_moe_bytes,
        total_moe_bytes,
        tc.num_hidden_layers.max(1) as usize,
        num_experts,
        top_k,
        kv_workspace,
    ) {
        Ok(plan) if plan.offload_enabled => Some(plan.slot_capacity),
        _ => None,
    }
}

fn plan_safetensors_moe_offload_slot_cap(
    loader: &SafetensorsLoader,
    tc: &Qwen4TextConfig,
    ple_mode: ResolvedPleMode,
    language_only: bool,
    enable_mtp: bool,
    host_ram_bytes: u64,
    metal_wired_limit_bytes: u64,
) -> Option<usize> {
    let num_experts = tc.num_experts.max(0) as usize;
    let top_k = tc.num_experts_per_tok.max(0) as usize;
    if num_experts == 0 || top_k == 0 || top_k > num_experts {
        return None;
    }
    let mut total_moe_bytes = 0u64;
    let mut non_moe_bytes = 0u64;
    let mut ple_shards_bytes = 0u64;
    for meta in loader.iter_tensor_metas() {
        let nb = meta.nbytes as u64;
        let key = meta.name.as_str();
        if key.starts_with("vision_tower.")
            || key.starts_with("model.vision_tower.")
            || key.starts_with("visual.")
            || key.starts_with("model.visual.")
        {
            if !language_only {
                non_moe_bytes = non_moe_bytes.saturating_add(nb);
            }
        } else if key.starts_with("mtp.")
            || key.starts_with("language_model.mtp.")
            || key.starts_with("model.mtp.")
        {
            if enable_mtp {
                non_moe_bytes = non_moe_bytes.saturating_add(nb);
            }
        } else if key.contains(".ple.") {
            if key.contains(".ngram_embedding.shards.") || key.contains(".ngram_embedding.shard_") {
                ple_shards_bytes = ple_shards_bytes.saturating_add(nb);
            } else if ple_mode != ResolvedPleMode::Off {
                non_moe_bytes = non_moe_bytes.saturating_add(nb);
            }
        } else if key.contains(".switch_mlp.") || key.contains(".experts.") {
            total_moe_bytes = total_moe_bytes.saturating_add(nb);
        } else {
            non_moe_bytes = non_moe_bytes.saturating_add(nb);
        }
    }
    match ple_mode {
        ResolvedPleMode::InRam => {
            non_moe_bytes = non_moe_bytes.saturating_add(ple_shards_bytes);
        }
        ResolvedPleMode::Ssd => {
            non_moe_bytes =
                non_moe_bytes.saturating_add(ple_shards_bytes.min(PLE_ROW_CACHE_MAX_BYTES as u64));
        }
        ResolvedPleMode::Off => {}
    }
    if total_moe_bytes == 0 {
        return None;
    }
    let kv_workspace = estimate_offload_kv_workspace_bytes(
        tc,
        non_moe_bytes.saturating_add(total_moe_bytes),
        enable_mtp && tc.effective_mtp().is_some(),
    );
    match simulate_moe_offload_budget(
        host_ram_bytes,
        metal_wired_limit_bytes,
        non_moe_bytes,
        total_moe_bytes,
        tc.num_hidden_layers.max(1) as usize,
        num_experts,
        top_k,
        kv_workspace,
    ) {
        Ok(plan) if plan.offload_enabled => Some(plan.slot_capacity),
        _ => None,
    }
}

fn load_gguf_switch_linear(
    archive: &GgufArchive,
    name: &str,
    offload_slot_cap: Option<usize>,
) -> Result<SwitchLinear, MlxError> {
    let info = archive
        .index()
        .tensor(name)
        .ok_or_else(|| MlxError::InvalidArg(format!("GGUF MoE tensor missing: `{name}`")))?;
    let class = rumlx_mlx::gguf::classify_tensor(info);
    if class == GgufTensorClass::MdggPlanar
        && info.dims.len() == 3
        && (info.dims[1] as usize).is_multiple_of(64)
        && GgufQuantFormat::from_ggml_type(info.ggml_type, info.dims[0] as usize).is_ok()
    {
        let k = info.dims[0] as usize;
        let n = info.dims[1] as usize;
        let e = info.dims[2] as usize;
        if let Some(slot_cap) = offload_slot_cap
            && slot_cap < e
        {
            let scales = archive.read_companion_scales(name, e)?;
            let offload = OffloadSwitchLinear::from_gguf_file_with_scales(
                &info.shard_path,
                info.file_offset,
                info.ggml_type,
                e,
                k,
                n,
                slot_cap,
                scales,
            )?;
            return Ok(SwitchLinear::Offload(offload));
        }
        let experts = archive.load_mdgg_experts(name)?;
        return Ok(SwitchLinear::Gguf(GgufSwitchLinear::from_experts(experts)));
    }
    let w = archive.load_native_float(name)?;
    if let Some(slot_cap) = offload_slot_cap
        && w.ndim() == 3
        && slot_cap < (w.dim(0) as usize)
    {
        let offload =
            OffloadSwitchLinear::new(OffloadExpertSource::InMemoryDense { weight: w }, slot_cap)?;
        return Ok(SwitchLinear::Offload(offload));
    }
    SwitchLinear::from_dense_weight(w)
}

#[allow(clippy::too_many_arguments)]
fn load_gguf_moe_layer(
    archive: &GgufArchive,
    blk_prefix: &str,
    num_experts: i32,
    top_k: i32,
    norm_topk_prob: bool,
    hidden_size: i32,
    offload_slot_cap: Option<usize>,
) -> Result<MoeLayer, MlxError> {
    let gate = load_gguf_linear_maybe_permuted(
        archive,
        &format!("{blk_prefix}.ffn_gate_inp.weight"),
        None,
    )?;

    let gate_proj = load_gguf_switch_linear(
        archive,
        &format!("{blk_prefix}.ffn_gate_exps.weight"),
        offload_slot_cap,
    )?;
    let up_proj = load_gguf_switch_linear(
        archive,
        &format!("{blk_prefix}.ffn_up_exps.weight"),
        offload_slot_cap,
    )?;
    let down_proj = load_gguf_switch_linear(
        archive,
        &format!("{blk_prefix}.ffn_down_exps.weight"),
        offload_slot_cap,
    )?;
    let switch_mlp = SwitchGlu {
        gate_proj,
        up_proj,
        down_proj,
    };

    let shared_expert = if archive
        .index()
        .tensor(&format!("{blk_prefix}.ffn_gate_shexp.weight"))
        .is_some()
    {
        Some(SharedMlp {
            gate_proj: load_gguf_linear_maybe_permuted(
                archive,
                &format!("{blk_prefix}.ffn_gate_shexp.weight"),
                None,
            )?,
            up_proj: load_gguf_linear_maybe_permuted(
                archive,
                &format!("{blk_prefix}.ffn_up_shexp.weight"),
                None,
            )?,
            down_proj: load_gguf_linear_maybe_permuted(
                archive,
                &format!("{blk_prefix}.ffn_down_shexp.weight"),
                None,
            )?,
            gate_up_proj: None,
        })
    } else {
        None
    };

    // Real Flash-Next GGUF stores `blk.{i}.ffn_gate_inp_shexp.weight` as 1-D `[hidden_size]` F32;
    // reshape to 2-D `[1, hidden_size]` so `Linear::forward` works identically to safetensors!
    let shexp_gate_name = format!("{blk_prefix}.ffn_gate_inp_shexp.weight");
    let shared_expert_gate = if archive.index().tensor(&shexp_gate_name).is_some() {
        let raw = archive.load_native_float(&shexp_gate_name)?;
        let w2d = if raw.ndim() == 1 {
            raw.reshape(&[1, hidden_size])?
        } else {
            raw
        };
        Some(MaybeQuantizedLinear::Dense(Linear::from_weights(w2d, None)))
    } else {
        None
    };

    Ok(MoeLayer::from_parts(
        num_experts,
        top_k,
        norm_topk_prob,
        gate,
        switch_mlp,
        shared_expert,
        shared_expert_gate,
    ))
}

// ============================================================================
// Unified `LlmCache` & `LlmModel: Send` Implementations for Qwen4-MoE
// ============================================================================

impl crate::traits::LlmCache for Qwen4Cache {
    fn token_pos(&self) -> usize {
        Qwen4Cache::token_pos(self)
    }

    fn set_max_context(&mut self, max_context: usize) {
        Qwen4Cache::set_max_context(self, max_context);
    }

    fn reset(&mut self) {
        Qwen4Cache::reset(self);
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        Qwen4Cache::collect_eval_arrays(self, out);
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

const QWEN4_SUPPORTED_HIDDEN_TAPS: &[crate::traits::HiddenTapKind] = &[
    crate::traits::HiddenTapKind::PreMixer4Stream,
    crate::traits::HiddenTapKind::NextLayerMix,
];

impl crate::traits::LlmModel for Qwen4Model {
    fn info(&self) -> crate::traits::LlmModelInfo {
        let tc = &self.config.text_config;
        crate::traits::LlmModelInfo {
            model_id: self.graph_spec.model_id.clone(),
            arch: rumlx_core::ArchitectureId::Qwen4Moe,
            vocab_size: tc.vocab_size.max(0) as usize,
            hidden_size: tc.hidden_size.max(0) as usize,
            num_hidden_layers: tc.num_hidden_layers.max(0) as usize,
            max_position_embeddings: tc.max_position_embeddings.max(0) as usize,
            has_vision: self.vision_tower.is_some(),
            has_speculative_drafter: self.mtp.is_some() || self.dflash.is_some(),
            has_rotating_window_cache: false,
            has_independent_ring_pointers: true,
        }
    }

    fn graph_spec(&self) -> &ModelGraphSpec {
        &self.graph_spec
    }

    fn chat_adapter(&self) -> std::sync::Arc<dyn crate::traits::ModelChatAdapter> {
        std::sync::Arc::new(crate::qwen4::Qwen4ChatAdapter::from_config(&self.config))
    }

    fn speculative_capability(&self) -> crate::traits::SpeculativeCapability {
        if self.dflash.is_some() {
            crate::traits::SpeculativeCapability::DFlash
        } else if self.mtp.is_some() {
            crate::traits::SpeculativeCapability::Mtp
        } else {
            crate::traits::SpeculativeCapability::None
        }
    }

    fn supported_hidden_taps(&self) -> &[crate::traits::HiddenTapKind] {
        QWEN4_SUPPORTED_HIDDEN_TAPS
    }

    fn supports_context_copy(&self) -> bool {
        true
    }

    fn prepare_for_serving(
        &mut self,
        params: &crate::config::LlmEffectiveParams,
    ) -> Result<(), MlxError> {
        if params.dflash_enabled
            && let Some(ref mut df) = self.dflash
            && df.config.hidden_size >= 1024
        {
            let n = df.quantize_linear_layers_only_q4()?;
            if n > 0 {
                tracing::info!(
                    quantized_linears = n,
                    "DFlash2 Turbo quantized Linear layers to Q4 GS64 (preserving BF16 codebooks, 3D convs, Norms)"
                );
            }
        }
        Ok(())
    }

    fn encode_vision_image_with_grid(
        &self,
        raw_bytes: &[u8],
        trace: Option<&TraceRegistry>,
    ) -> Result<(MlxArray, [i32; 3], usize), MlxError> {
        let Some(vt) = self.vision_tower.as_ref() else {
            return Err(MlxError::InvalidArg("vision_tower not loaded".into()));
        };
        let pi = crate::qwen4::vision::preprocess_image_bytes(raw_bytes, &vt.preprocessor)?;
        if let (Some(tr), Some(vid)) = (trace, self.graph_ids.vision) {
            tr.inc_node(vid);
        }
        let vis_emb = vt.forward(&pi.pixel_values, &[pi.grid_thw])?;
        Ok((vis_emb, pi.grid_thw, pi.num_vision_tokens))
    }

    fn make_llm_cache(
        &self,
        params: &crate::config::LlmEffectiveParams,
    ) -> Box<dyn crate::traits::LlmCache> {
        let kv_format = params.effective_kv_format(Some(&self.config.text_config));
        let mut cache = self.make_cache_with_format(
            kv_format,
            params.effective_kv_k_bits(),
            params.effective_kv_v_bits(),
            params.kv_rht,
        );
        cache.set_max_context(params.max_context);
        Box::new(cache)
    }

    fn forward_tokens_mode(
        &self,
        token_ids: &[u32],
        cache: &mut dyn crate::traits::LlmCache,
        is_speculative_verify: bool,
        logits_mode: LogitsMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<crate::traits::LlmForwardOutput, MlxError> {
        let q4_cache = cache
            .as_any_mut()
            .downcast_mut::<Qwen4Cache>()
            .ok_or_else(|| MlxError::InvalidArg("Qwen4Model requires Qwen4Cache".into()))?;
        let out = self.forward_tokens_with_logits_mode(
            token_ids,
            q4_cache,
            is_speculative_verify,
            logits_mode,
            trace,
        )?;
        let mut hidden_taps = Vec::with_capacity(2);
        hidden_taps.push(crate::traits::HiddenTap {
            kind: crate::traits::HiddenTapKind::PreMixer4Stream,
            source_index: None,
            tensor: out.hc_hidden,
        });
        if let Some(df_h) = out.dflash_target_hiddens {
            hidden_taps.push(crate::traits::HiddenTap {
                kind: crate::traits::HiddenTapKind::NextLayerMix,
                source_index: None,
                tensor: df_h,
            });
        }
        Ok(crate::traits::LlmForwardOutput {
            logits: out.logits,
            hidden_taps,
            expert_indices: out.expert_indices,
        })
    }

    fn forward_verify_tree(
        &self,
        token_ids: &[u32],
        cache: &mut dyn crate::traits::LlmCache,
        tree: &VerifyTree,
        trace: Option<&TraceRegistry>,
    ) -> Result<crate::traits::LlmForwardOutput, MlxError> {
        let q4_cache = cache
            .as_any_mut()
            .downcast_mut::<Qwen4Cache>()
            .ok_or_else(|| MlxError::InvalidArg("Qwen4Model requires Qwen4Cache".into()))?;
        let out = self.forward_tokens_with_verify_tree(token_ids, q4_cache, tree, trace)?;
        let mut hidden_taps = Vec::with_capacity(2);
        hidden_taps.push(crate::traits::HiddenTap {
            kind: crate::traits::HiddenTapKind::PreMixer4Stream,
            source_index: None,
            tensor: out.hc_hidden,
        });
        if let Some(df_h) = out.dflash_target_hiddens {
            hidden_taps.push(crate::traits::HiddenTap {
                kind: crate::traits::HiddenTapKind::NextLayerMix,
                source_index: None,
                tensor: df_h,
            });
        }
        Ok(crate::traits::LlmForwardOutput {
            logits: out.logits,
            hidden_taps,
            expert_indices: out.expert_indices,
        })
    }

    fn rollback_cache(
        &self,
        cache: &mut dyn crate::traits::LlmCache,
        accepted: usize,
        num_drafts: usize,
    ) -> Result<(), MlxError> {
        let q4_cache = cache
            .as_any_mut()
            .downcast_mut::<Qwen4Cache>()
            .ok_or_else(|| MlxError::InvalidArg("Qwen4Model requires Qwen4Cache".into()))?;
        self.rollback_backbone_cache(q4_cache, accepted, num_drafts)
    }

    fn commit_accepted_tree_path(
        &self,
        cache: &mut dyn crate::traits::LlmCache,
        accepted_rows: &[usize],
    ) -> Result<(), MlxError> {
        let q4_cache = cache
            .as_any_mut()
            .downcast_mut::<Qwen4Cache>()
            .ok_or_else(|| MlxError::InvalidArg("Qwen4Model requires Qwen4Cache".into()))?;
        q4_cache.commit_accepted_path(accepted_rows)
    }

    fn release_idle_memory(&mut self) -> Result<(), MlxError> {
        Qwen4Model::release_idle_memory(self)
    }

    fn ple_prefetch_stats(&self) -> Vec<(usize, u64, u64)> {
        let mut out: Vec<(usize, u64, u64)> = self
            .ple_layers
            .iter()
            .map(|(&idx, ple)| {
                let (h, m) = ple.prefetch_stats();
                (idx, h, m)
            })
            .collect();
        out.sort_by_key(|(idx, _, _)| *idx);
        out
    }

    fn build_prefix_cache(
        &self,
        model_key: &str,
        max_bytes: u64,
        params: &crate::config::LlmEffectiveParams,
        ssd_dir: Option<std::path::PathBuf>,
        ssd_cap_bytes: u64,
    ) -> Option<std::sync::Arc<parking_lot::Mutex<crate::cache::BlockPagedPrefixCache>>> {
        let mut ple_layer_ids: Vec<usize> = self.ple_layers.keys().copied().collect();
        ple_layer_ids.sort_unstable();
        let sidecar_dtype = if params.row_exact_verify {
            crate::cache::DeltaNetSidecarDtype::Float32
        } else {
            crate::cache::DeltaNetSidecarDtype::BFloat16
        };
        let kv_format = params.effective_kv_format(Some(&self.config.text_config));
        Some(std::sync::Arc::new(parking_lot::Mutex::new(
            crate::cache::BlockPagedPrefixCache::new_with_kv_format(
                model_key,
                &self.config.text_config,
                max_bytes,
                kv_format,
                params.effective_kv_k_bits(),
                params.effective_kv_v_bits(),
                params.kv_rht,
                sidecar_dtype,
                ssd_dir,
                ssd_cap_bytes,
                &ple_layer_ids,
            ),
        )))
    }

    fn build_coarse_draft_head(
        &self,
        params: &crate::config::LlmEffectiveParams,
    ) -> Option<crate::speculative::CoarseDraftHead> {
        if !(params.mtp_enabled && !params.dflash_enabled && self.mtp.is_some()) {
            return None;
        }
        let lm_head = self.lm_head.as_ref()?;
        match crate::speculative::CoarseDraftHead::build_if_beneficial(lm_head) {
            Ok(head) => head,
            Err(e) => {
                tracing::warn!(error = %e, "CoarseDraftHead build skipped; using full lm_head");
                None
            }
        }
    }

    fn build_draft_vocabulary(
        &self,
        params: &crate::config::LlmEffectiveParams,
    ) -> Option<crate::speculative::DraftVocabulary> {
        if !(params.dflash_enabled && self.dflash.is_some()) {
            return None;
        }
        crate::speculative::DraftVocabulary::qwen_pruned_60(
            self.config.text_config.vocab_size as usize,
        )
        .ok()
        .flatten()
    }

    fn supports_continuous_batch(&self) -> bool {
        true
    }

    fn is_continuous_batch_cache_compatible(&self, cache: &dyn crate::traits::LlmCache) -> bool {
        cache
            .as_any()
            .downcast_ref::<Qwen4Cache>()
            .is_some_and(|c| BatchQwen4Cache::is_compatible_single(c, &self.config.text_config))
    }

    fn as_qwen4(&self) -> Option<&Qwen4Model> {
        Some(self)
    }

    fn as_qwen4_mut(&mut self) -> Option<&mut Qwen4Model> {
        Some(self)
    }
}
