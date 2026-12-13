//! 1-layer hybrid Multi-Token Prediction (MTP) draft module (`mtp.*`) and
//! zero-drift speculative rollback/re-sync primitives.
//!
//! Norm invariant (verified against `Qwen4-35B-A3B` tensor spec):
//! - `mtp.pre_fc_norm_embedding`: zero-centered `(1+w)` RMSNorm (`group_size = None`)
//! - `mtp.pre_fc_norm_hidden`: **GLOBAL** zero-centered `(1+w)` RMSNorm over all
//!   `hc_count * hidden_size` (`8192`, `group_size = None` — NOT grouped!)
//! - `mtp.layers.0.{attn,mlp}_hyper_connection.hc_norm` and `mtp.hyper_connection_mixer.hc_norm`:
//!   grouped zero-centered F32 RMSNorm (`group_size = Some(hidden_size)`).

use rumlx_core::TraceRegistry;
use rumlx_mlx::{
    Linear, MaybeQuantizedLinear, MlxArray, MlxError, MoeLayer, RmsNorm, RmsNormConfig,
    SafetensorsLoader, SharedMlp, SwitchGlu,
};

use crate::config::Qwen4TextConfig;
use crate::qwen4::hc::{GatedResidual, inject_residual};
use crate::qwen4::qsa::{QsaAttention, QsaCache, QsaRopeInput};

// ============================================================================
// MTP Step-0 Snapshot (for Zero-Drift MTP Rollback)
// ============================================================================

/// Captures each MTP layer's exact KV offset and QSA indexer state immediately after
/// draft step 0 (`mtp_offset_before + 1`, which holds exact target `(last_h, last_tok)`).
///
/// Allows rolling back MTP cache after verifying `num_drafts` tokens with zero drift
/// even across `compress_ratio = 4` QSA indexer boundaries, before replaying exact
/// target `verify_out.hc_hidden[:, 0..accepted]` + `embed(draft_tokens[0..accepted])`.
#[derive(Debug, Clone)]
pub struct MtpLayerStep0Snap {
    pub offset_after_step0: usize,
    pub indexer_block_count: i32,
    pub indexer_tail: Option<MlxArray>,
    pub indexer_total_len: i32,
}

#[derive(Debug, Clone)]
pub struct MtpStep0Snapshot {
    pub layers: Vec<MtpLayerStep0Snap>,
}

impl MtpStep0Snapshot {
    pub fn capture(mtp_cache: &[QsaCache]) -> Self {
        let layers = mtp_cache
            .iter()
            .map(|c| MtpLayerStep0Snap {
                offset_after_step0: c.kv.offset(),
                indexer_block_count: c.indexer.block_count,
                indexer_tail: c.indexer.tail.clone(),
                indexer_total_len: c.indexer.total_len,
            })
            .collect();
        Self { layers }
    }

    /// Restores `mtp_cache` back to `mtp_offset_before + 1` (KV + QSA Indexer).
    pub fn rollback_mtp_cache(&self, mtp_cache: &mut [QsaCache]) {
        for (cache, snap) in mtp_cache.iter_mut().zip(self.layers.iter()) {
            cache.kv.truncate(snap.offset_after_step0);
            cache.indexer.restore_pre_verify(
                snap.indexer_block_count,
                snap.indexer_tail.clone(),
                snap.indexer_total_len,
            );
            cache.indexer.speculative_snapshot = None;
        }
    }
}

// ============================================================================
// Qwen4MtpLayer & Qwen4MtpModule
// ============================================================================

#[derive(Debug, Clone)]
pub struct Qwen4MtpLayer {
    pub attn_hyper_connection: GatedResidual,
    pub self_attn: QsaAttention,
    pub mlp_hyper_connection: GatedResidual,
    pub mlp: MoeLayer,
}

impl Qwen4MtpLayer {
    pub fn new_dense(cfg: &Qwen4TextConfig, rope_theta: f32) -> Result<Self, MlxError> {
        let attn_hyper_connection = GatedResidual::new_dense(cfg, true)?;
        let self_attn = QsaAttention::new_dense(cfg, rope_theta, true)?;
        let mlp_hyper_connection = GatedResidual::new_dense(cfg, true)?;
        let mlp = MoeLayer::new_dense(
            cfg.hidden_size,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.moe_intermediate_size,
            Some(cfg.shared_expert_intermediate_size),
            cfg.norm_topk_prob,
        )?;
        Ok(Self {
            attn_hyper_connection,
            self_attn,
            mlp_hyper_connection,
            mlp,
        })
    }

    pub fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        cfg: &Qwen4TextConfig,
        rope_theta: f32,
        num_experts: i32,
        top_k: i32,
        zero_centered_unshifted: bool,
    ) -> Result<Self, MlxError> {
        let attn_hyper_connection = GatedResidual::load(
            loader,
            &format!("{prefix}.attn_hyper_connection"),
            cfg,
            true,
            zero_centered_unshifted,
        )?;
        let self_attn = QsaAttention::load(
            loader,
            &format!("{prefix}.self_attn"),
            cfg,
            rope_theta,
            zero_centered_unshifted,
        )?;
        let mlp_hyper_connection = GatedResidual::load(
            loader,
            &format!("{prefix}.mlp_hyper_connection"),
            cfg,
            true,
            zero_centered_unshifted,
        )?;
        let mlp = load_moe_layer(
            loader,
            &format!("{prefix}.mlp"),
            num_experts,
            top_k,
            cfg.norm_topk_prob,
        )?;
        Ok(Self {
            attn_hyper_connection,
            self_attn,
            mlp_hyper_connection,
            mlp,
        })
    }

    pub fn forward(
        &self,
        hidden_states: &MlxArray,
        cache: &mut QsaCache,
        mrope_pos_delta: i32,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let (attn_in, attn_inject) = self.attn_hyper_connection.forward_branch(hidden_states)?;
        let rope_offset = cache.kv.offset() as i32 + mrope_pos_delta;
        let attn_out = self.self_attn.forward_with_options(
            &attn_in,
            cache,
            QsaRopeInput::Offset(rope_offset),
            mrope_pos_delta,
            false,
        )?;
        let h_after_attn = inject_residual(hidden_states, &attn_out, &attn_inject)?;

        let (mlp_in, mlp_inject) = self.mlp_hyper_connection.forward_branch(&h_after_attn)?;
        let moe_out = self.mlp.forward_with_indices(&mlp_in)?;
        let h_out = inject_residual(&h_after_attn, &moe_out.hidden, &mlp_inject)?;
        Ok((h_out, moe_out.topk_indices))
    }
}

/// Embedded 1-layer hybrid Multi-Token Prediction (MTP) head (`mtp.*`).
#[derive(Debug, Clone)]
pub struct Qwen4MtpModule {
    pub hidden_size: i32,
    pub hc_count: i32,
    pub rope_theta: f32,
    pub pre_fc_norm_embedding: RmsNorm,
    pub pre_fc_norm_hidden: RmsNorm,
    pub fc_embedding: MaybeQuantizedLinear,
    pub fc_hidden: MaybeQuantizedLinear,
    pub layers: Vec<Qwen4MtpLayer>,
    pub hyper_connection_mixer: GatedResidual,
}

impl Qwen4MtpModule {
    pub fn new_dense(cfg: &Qwen4TextConfig) -> Result<Self, MlxError> {
        let mtp_cfg = cfg.effective_mtp().unwrap_or_default();
        let num_layers = mtp_cfg.num_hidden_layers.max(1) as usize;
        let rope_theta = mtp_cfg.rope_theta;
        let hc_dim = (cfg.hc_count * cfg.hidden_size) as usize;

        let norm_cfg = RmsNormConfig::qwen4(cfg.rms_norm_eps, None);
        let pre_fc_norm_embedding = RmsNorm::new(cfg.hidden_size as usize, norm_cfg)?;
        // GLOBAL RMSNorm over all hc_count * hidden_size dims (NOT grouped!)
        let pre_fc_norm_hidden = RmsNorm::new(hc_dim, norm_cfg)?;
        let fc_embedding =
            MaybeQuantizedLinear::Dense(Linear::new(cfg.hidden_size, cfg.hidden_size, false)?);
        let fc_hidden =
            MaybeQuantizedLinear::Dense(Linear::new(cfg.hidden_size, cfg.hidden_size, false)?);

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(Qwen4MtpLayer::new_dense(cfg, rope_theta)?);
        }
        let hyper_connection_mixer = GatedResidual::new_dense(cfg, false)?;

        Ok(Self {
            hidden_size: cfg.hidden_size,
            hc_count: cfg.hc_count,
            rope_theta,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            layers,
            hyper_connection_mixer,
        })
    }

    /// Loads `mtp.*` (or `language_model.mtp.*`) from `loader`.
    pub fn load(
        loader: &SafetensorsLoader,
        cfg: &Qwen4TextConfig,
        zero_centered_unshifted: bool,
    ) -> Result<Option<Self>, MlxError> {
        let prefix = if loader.contains("mtp.fc_embedding.weight") {
            "mtp"
        } else if loader.contains("language_model.mtp.fc_embedding.weight") {
            "language_model.mtp"
        } else {
            return Ok(None);
        };

        let mtp_cfg = cfg.effective_mtp().unwrap_or_default();
        let num_layers = mtp_cfg.num_hidden_layers.max(1) as usize;
        let rope_theta = mtp_cfg.rope_theta;
        let num_experts = mtp_cfg.num_experts.unwrap_or(cfg.num_experts);
        let top_k = mtp_cfg.num_experts_per_tok.unwrap_or(cfg.num_experts_per_tok);

        let norm_cfg = RmsNormConfig {
            eps: cfg.rms_norm_eps,
            zero_centered_unshifted,
            group_size: None,
            compute_f32: false,
        };
        let pre_fc_norm_embedding = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.pre_fc_norm_embedding.weight"))?,
            norm_cfg,
        )?;
        // GLOBAL RMSNorm over all hc_count * hidden_size dims (NOT grouped!)
        let pre_fc_norm_hidden = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.pre_fc_norm_hidden.weight"))?,
            norm_cfg,
        )?;
        let fc_embedding = loader.load_linear(&format!("{prefix}.fc_embedding"))?;
        let fc_hidden = loader.load_linear(&format!("{prefix}.fc_hidden"))?;

        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(Qwen4MtpLayer::load(
                loader,
                &format!("{prefix}.layers.{i}"),
                cfg,
                rope_theta,
                num_experts,
                top_k,
                zero_centered_unshifted,
            )?);
        }
        let hyper_connection_mixer = GatedResidual::load(
            loader,
            &format!("{prefix}.hyper_connection_mixer"),
            cfg,
            false,
            zero_centered_unshifted,
        )?;

        Ok(Some(Self {
            hidden_size: cfg.hidden_size,
            hc_count: cfg.hc_count,
            rope_theta,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            layers,
            hyper_connection_mixer,
        }))
    }

    pub fn make_cache(&self, kv_bits: Option<i32>) -> Vec<QsaCache> {
        (0..self.layers.len())
            .map(|_| QsaCache::new(kv_bits))
            .collect()
    }

    /// Fuses next-token embeddings (`[B, L, H]`) with pre-mixer 4-stream hidden states
    /// (`[B, L, HC * H]`).
    #[allow(non_snake_case)]
    pub fn fuse_inputs(
        &self,
        token_embeddings: &MlxArray,
        hc_hidden: &MlxArray,
    ) -> Result<MlxArray, MlxError> {
        let expected_width = self.hc_count * self.hidden_size;
        let hs = if hc_hidden.ndim() == 4 {
            let s = hc_hidden.shape();
            hc_hidden.reshape(&[s[0], s[1], expected_width])?
        } else {
            hc_hidden.clone()
        };
        if hs.ndim() != 3 || hs.dim(2) != expected_width {
            return Err(MlxError::ShapeMismatch(format!(
                "MTP expects hc_hidden [B, L, {expected_width}], got {:?}",
                hs.shape()
            )));
        }
        let (B, L) = (hs.dim(0), hs.dim(1));

        let norm_emb = self.pre_fc_norm_embedding.forward(token_embeddings)?;
        let proj_emb = self.fc_embedding.forward(&norm_emb)?; // [B, L, H]

        let norm_h = self
            .pre_fc_norm_hidden
            .forward(&hs)?
            .reshape(&[B, L, self.hc_count, self.hidden_size])?;
        let proj_h = self.fc_hidden.forward(&norm_h)?; // [B, L, HC, H]

        proj_emb
            .expand_dims(2)?
            .add(&proj_h)?
            .reshape(&[B, L, expected_width])
    }

    /// Forward pass through the MTP head.
    ///
    /// Returns `(mixed_hidden [B, L, H], hc_hidden [B, L, HC*H], optional lazy topk_indices)`.
    pub fn forward(
        &self,
        hc_hidden: &MlxArray,
        token_embeddings: &MlxArray,
        cache: &mut [QsaCache],
        mrope_pos_delta: i32,
        trace: Option<&TraceRegistry>,
        mtp_node_id: Option<usize>,
    ) -> Result<(MlxArray, MlxArray, Option<MlxArray>), MlxError> {
        if cache.len() != self.layers.len() {
            return Err(MlxError::InvalidArg(format!(
                "MTP cache len ({}) != num_layers ({})",
                cache.len(),
                self.layers.len()
            )));
        }
        if let (Some(tr), Some(nid)) = (trace, mtp_node_id) {
            tr.inc_node(nid);
        }
        let mut h = self.fuse_inputs(token_embeddings, hc_hidden)?;
        let mut last_topk = None;
        for (layer, layer_cache) in self.layers.iter().zip(cache.iter_mut()) {
            let (h_next, topk) = layer.forward(&h, layer_cache, mrope_pos_delta)?;
            h = h_next;
            if trace.is_some_and(TraceRegistry::expert_tracing_enabled) {
                last_topk = Some(topk);
            }
        }
        let mixed = self.hyper_connection_mixer.forward_mix(&h)?;
        Ok((mixed, h, last_topk))
    }
}

/// Shared MoE loader for both main decoder layers and MTP layer.
pub(crate) fn load_moe_layer(
    loader: &SafetensorsLoader,
    prefix: &str,
    num_experts: i32,
    top_k: i32,
    norm_topk_prob: bool,
) -> Result<MoeLayer, MlxError> {
    let gate = loader.load_linear(&format!("{prefix}.gate"))?;

    let switch_mlp = if loader.contains(&format!("{prefix}.switch_mlp.gate_proj.weight")) {
        SwitchGlu {
            gate_proj: loader.load_switch_linear(&format!("{prefix}.switch_mlp.gate_proj"))?,
            up_proj: loader.load_switch_linear(&format!("{prefix}.switch_mlp.up_proj"))?,
            down_proj: loader.load_switch_linear(&format!("{prefix}.switch_mlp.down_proj"))?,
        }
    } else if loader.contains(&format!("{prefix}.experts.gate_up_proj")) {
        let gate_up = loader.load_tensor(&format!("{prefix}.experts.gate_up_proj"))?;
        let mid = gate_up.dim(1) / 2;
        let gate_w = gate_up.slice_axis(1, 0, mid)?;
        let up_w = gate_up.slice_axis(1, mid, gate_up.dim(1))?;
        let down_w = loader.load_tensor(&format!("{prefix}.experts.down_proj"))?;
        SwitchGlu {
            gate_proj: rumlx_mlx::SwitchLinear::from_dense_weight(gate_w)?,
            up_proj: rumlx_mlx::SwitchLinear::from_dense_weight(up_w)?,
            down_proj: rumlx_mlx::SwitchLinear::from_dense_weight(down_w)?,
        }
    } else {
        return Err(MlxError::Safetensors(format!(
            "missing MoE experts under '{prefix}'"
        )));
    };

    let sp = format!("{prefix}.shared_expert");
    let shared_expert = if loader.contains(&format!("{sp}.gate_proj.weight")) {
        Some(SharedMlp {
            gate_proj: loader.load_linear(&format!("{sp}.gate_proj"))?,
            up_proj: loader.load_linear(&format!("{sp}.up_proj"))?,
            down_proj: loader.load_linear(&format!("{sp}.down_proj"))?,
        })
    } else {
        None
    };

    let shared_expert_gate = if loader.contains(&format!("{prefix}.shared_expert_gate.weight")) {
        Some(loader.load_linear(&format!("{prefix}.shared_expert_gate"))?)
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
