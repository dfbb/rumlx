//! 1-layer hybrid Multi-Token Prediction (MTP) draft module (`mtp.*`) and
//! zero-drift speculative rollback/re-sync primitives.
//!
//! Norm invariant (verified against `Qwen4-35B-A3B` tensor spec):
//! - `mtp.pre_fc_norm_embedding`: zero-centered `(1+w)` RMSNorm (`group_size = None`)
//! - `mtp.pre_fc_norm_hidden`: **GLOBAL** zero-centered `(1+w)` RMSNorm over all
//!   `hc_count * hidden_size` (`8192`, `group_size = None` — NOT grouped!)
//! - `mtp.layers.0.{attn,mlp}_hyper_connection.hc_norm` and `mtp.hyper_connection_mixer.hc_norm`:
//!   grouped zero-centered F32 RMSNorm (`group_size = Some(hidden_size)`).
//!
//! Wave B upgrades:
//! - Load-time `MoeLayer::fuse_gate_up()` + `prepare_one_expert_views()` (P0-1)
//! - Community checkpoint `experts.gate_up_proj` (quantized + dense) & `experts.0.*` support (P1-12)
//! - Fused `LastTokenOnly` mode on `Qwen4MtpModule::forward_with_logits_mode` for single-pass
//!   rollback-replay + step-0 draft (P0-7)
//! - `defer_write` HC fusion in `Qwen4MtpLayer` (P0-3) and `tail_mrope` preservation (P2-5).

use rumlx_core::TraceRegistry;
use rumlx_mlx::{
    Linear, MaybeQuantizedLinear, MlxArray, MlxError, MoeLayer, OffloadExpertSource,
    OffloadSwitchLinear, RmsNorm, RmsNormConfig, SafetensorsLoader, SharedMlp, SwitchGlu,
    SwitchLinear, ops,
};

use crate::config::Qwen4TextConfig;
use crate::qwen4::hc::{GatedResidual, inject_residual};
use crate::qwen4::qsa::{QsaAttention, QsaCache, QsaRopeInput};

// ============================================================================
// MTP Step-0 Snapshot (for Zero-Drift MTP Rollback)
// ============================================================================

/// Captures each MTP layer's exact KV offset and QSA indexer state immediately after
/// draft step 0 (`mtp_offset_before + 1`, which holds exact target `(last_h, last_tok)`).
#[derive(Debug, Clone)]
pub struct MtpLayerStep0Snap {
    pub offset_after_step0: usize,
    pub indexer_block_count: i32,
    pub indexer_tail: Option<MlxArray>,
    pub indexer_tail_mrope: Option<(MlxArray, MlxArray)>,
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
                indexer_tail_mrope: c.indexer.tail_mrope.clone(),
                indexer_total_len: c.indexer.total_len,
            })
            .collect();
        Self { layers }
    }

    /// Restores `mtp_cache` back to `mtp_offset_before + 1` (KV + QSA Indexer + `tail_mrope`).
    pub fn rollback_mtp_cache(&self, mtp_cache: &mut [QsaCache]) {
        for (cache, snap) in mtp_cache.iter_mut().zip(self.layers.iter()) {
            cache.kv.truncate(snap.offset_after_step0);
            cache.indexer.restore_pre_verify_with_mrope(
                snap.indexer_block_count,
                snap.indexer_tail.clone(),
                snap.indexer_tail_mrope.clone(),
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
        // Fuse attn residual injection directly into `mlp_hyper_connection` norm kernel (`defer_write`)!
        let (mlp_in, mlp_inject, h_after_attn) = self
            .mlp_hyper_connection
            .forward_branch_with_deferred(hidden_states, Some(&attn_out), Some(&attn_inject))?;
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
        let prefix = if loader.has_linear("mtp.fc_embedding") {
            "mtp"
        } else if loader.has_linear("language_model.mtp.fc_embedding") {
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

    /// Fuses `gate_up` and prepares 1-expert views on all MTP MoE layers.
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
        Ok(fused)
    }

    pub fn make_cache(&self, kv_bits: Option<i32>) -> Vec<QsaCache> {
        self.make_cache_with_options(kv_bits, kv_bits, false)
    }

    pub fn make_cache_with_options(
        &self,
        k_bits: Option<i32>,
        v_bits: Option<i32>,
        use_rht: bool,
    ) -> Vec<QsaCache> {
        (0..self.layers.len())
            .map(|i| {
                QsaCache::new_with_options(k_bits, v_bits, use_rht, 0xA5A5_1000u64 + i as u64)
            })
            .collect()
    }

    pub fn make_cache_with_format(
        &self,
        kv_format: rumlx_mlx::KvQuantFormat,
        k_bits: Option<i32>,
        v_bits: Option<i32>,
        use_rht: bool,
    ) -> Vec<QsaCache> {
        (0..self.layers.len())
            .map(|i| {
                QsaCache::new_with_format(
                    kv_format,
                    k_bits,
                    v_bits,
                    use_rht,
                    0xA5A5_1000u64 + i as u64,
                )
            })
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

    /// Forward pass through the MTP head computing `hyper_connection_mixer` for all positions.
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
        self.forward_with_last_only(
            hc_hidden,
            token_embeddings,
            cache,
            mrope_pos_delta,
            false,
            trace,
            mtp_node_id,
        )
    }

    /// Forward pass through the MTP head with optional `last_token_only` mixing:
    /// when `last_token_only == true` and `L > 1` (e.g., fused `0..accepted` replay +
    /// next-round step-0 draft in a SINGLE forward!), runs `hyper_connection_mixer` ONLY
    /// on `h[:, -1:, :]` and returns `(mixed_last [B, 1, H], hc_last [B, 1, HC*H], topk)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_last_only(
        &self,
        hc_hidden: &MlxArray,
        token_embeddings: &MlxArray,
        cache: &mut [QsaCache],
        mrope_pos_delta: i32,
        last_token_only: bool,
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
        let seq_len = h.dim(1);
        let h_for_mix = if last_token_only && seq_len > 1 {
            h.slice_axis(1, seq_len - 1, seq_len)?
        } else {
            h
        };
        let mixed = self.hyper_connection_mixer.forward_mix(&h_for_mix)?;
        Ok((mixed, h_for_mix, last_topk))
    }
}

/// Shared MoE loader for both main decoder layers and MTP layer.
///
/// Supports:
/// - Standard MLX `switch_mlp.{gate_proj, up_proj, down_proj}` (quantized or dense)
/// - Stacked `experts.gate_up_proj` (both quantized `{weight, scales, biases}` and dense)
/// - Per-expert `experts.0.{gate_proj, up_proj, down_proj}.weight` stacking (P1-12)
///
/// Automatically fuses `gate_proj` + `up_proj` along `axis=1` and prepares verified
/// 1-expert Metal views (`weight[0:1]`) at load time (P0-1)!
fn load_shared_mlp(
    loader: &SafetensorsLoader,
    sp: &str,
) -> Result<Option<SharedMlp>, MlxError> {
    if loader.has_linear(&format!("{sp}.gate_proj"))
        && loader.has_linear(&format!("{sp}.up_proj"))
        && loader.has_linear(&format!("{sp}.down_proj"))
    {
        Ok(Some(SharedMlp {
            gate_proj: loader.load_linear(&format!("{sp}.gate_proj"))?,
            up_proj: loader.load_linear(&format!("{sp}.up_proj"))?,
            down_proj: loader.load_linear(&format!("{sp}.down_proj"))?,
            gate_up_proj: None,
        }))
    } else if loader.has_linear(&format!("{sp}.gate_up_proj"))
        && loader.has_linear(&format!("{sp}.down_proj"))
    {
        Ok(Some(SharedMlp::from_fused_gate_up(
            loader.load_linear(&format!("{sp}.gate_up_proj"))?,
            loader.load_linear(&format!("{sp}.down_proj"))?,
        )?))
    } else {
        Ok(None)
    }
}

fn wrap_switch_linear_offload(
    sw: SwitchLinear,
    slot_capacity: usize,
) -> Result<SwitchLinear, MlxError> {
    match sw {
        SwitchLinear::Offload(o) => Ok(SwitchLinear::Offload(o)),
        SwitchLinear::Dense { weight_t } => {
            let weight = weight_t.swapaxes(-1, -2)?.contiguous()?;
            let e = weight.dim(0) as usize;
            if slot_capacity >= e {
                return SwitchLinear::from_dense_weight(weight);
            }
            Ok(SwitchLinear::Offload(OffloadSwitchLinear::new(
                OffloadExpertSource::InMemoryDense { weight },
                slot_capacity,
            )?))
        }
        SwitchLinear::Quantized {
            weight,
            scales,
            biases,
            global_scale,
            group_size,
            bits,
            mode,
        } => {
            let e = weight.dim(0) as usize;
            if slot_capacity >= e {
                return Ok(SwitchLinear::from_quantized_with_global_scale(
                    weight,
                    scales,
                    biases,
                    global_scale,
                    group_size,
                    bits,
                    mode,
                ));
            }
            Ok(SwitchLinear::Offload(OffloadSwitchLinear::new(
                OffloadExpertSource::InMemoryQuantized {
                    weight,
                    scales,
                    biases,
                    global_scale,
                    group_size,
                    bits,
                    mode,
                },
                slot_capacity,
            )?))
        }
        other => Ok(other),
    }
}

pub(crate) fn load_moe_layer(
    loader: &SafetensorsLoader,
    prefix: &str,
    num_experts: i32,
    top_k: i32,
    norm_topk_prob: bool,
) -> Result<MoeLayer, MlxError> {
    load_moe_layer_with_offload(loader, prefix, num_experts, top_k, norm_topk_prob, None)
}

pub(crate) fn load_moe_layer_with_offload(
    loader: &SafetensorsLoader,
    prefix: &str,
    num_experts: i32,
    top_k: i32,
    norm_topk_prob: bool,
    offload_slot_cap: Option<usize>,
) -> Result<MoeLayer, MlxError> {
    let sp = format!("{prefix}.shared_expert");
    let has_shared_trellis = loader.has_trellis(&format!("{sp}.down_proj"))
        && (loader.has_trellis(&format!("{sp}.gate_up_proj"))
            || (loader.has_trellis(&format!("{sp}.gate_proj"))
                && loader.has_trellis(&format!("{sp}.up_proj"))));

    // Carrier-agnostic `oQh v2` FITQ 16x16 Trellis MoE fast path (`switch_mlp` or `experts`)
    let trellis_experts_prefix = if loader.has_trellis_experts(&format!("{prefix}.switch_mlp")) {
        Some(format!("{prefix}.switch_mlp"))
    } else if loader.has_trellis_experts(&format!("{prefix}.experts")) {
        Some(format!("{prefix}.experts"))
    } else {
        None
    };

    if let Some(exp_prefix) = trellis_experts_prefix {
        let has_shared_gate = loader.has_linear(&format!("{prefix}.shared_expert_gate"));
        if has_shared_trellis && has_shared_gate {
            match loader.load_trellis_moe(
                &format!("{prefix}.gate"),
                &format!("{prefix}.shared_expert_gate"),
                &exp_prefix,
                &sp,
                top_k,
                norm_topk_prob,
            ) {
                Ok(tmoe) => return Ok(MoeLayer::from_trellis_moe(tmoe)),
                Err(e) => {
                    tracing::warn!(
                        prefix,
                        error = %e,
                        "TrellisMoE fused shared_expert incompatible; falling back to standalone TrellisExperts + SharedMlp"
                    );
                }
            }
        }
        let gate = loader.load_linear(&format!("{prefix}.gate"))?;
        let experts =
            loader.load_trellis_experts(&exp_prefix, rumlx_mlx::kernels::TrellisActivation::SiLU)?;
        let switch_mlp = SwitchGlu::from_trellis_experts(experts);
        let shared_expert = load_shared_mlp(loader, &sp)?;
        let shared_expert_gate = if has_shared_gate {
            Some(loader.load_linear(&format!("{prefix}.shared_expert_gate"))?)
        } else {
            None
        };
        return Ok(MoeLayer::from_parts(
            num_experts,
            top_k,
            norm_topk_prob,
            gate,
            switch_mlp,
            shared_expert,
            shared_expert_gate,
        ));
    }

    let gate = loader.load_linear(&format!("{prefix}.gate"))?;

    let load_sw = |key: &str| -> Result<SwitchLinear, MlxError> {
        if let Some(slot_cap) = offload_slot_cap {
            loader.load_offload_switch_linear(key, slot_cap)
        } else {
            loader.load_switch_linear(key)
        }
    };

    let switch_mlp = if loader.has_linear(&format!("{prefix}.switch_mlp.gate_proj")) {
        SwitchGlu {
            gate_proj: load_sw(&format!("{prefix}.switch_mlp.gate_proj"))?,
            up_proj: load_sw(&format!("{prefix}.switch_mlp.up_proj"))?,
            down_proj: load_sw(&format!("{prefix}.switch_mlp.down_proj"))?,
        }
    } else if loader.contains(&format!("{prefix}.experts.gate_up_proj.weight"))
        && (loader.contains(&format!("{prefix}.experts.gate_up_proj.scales"))
            || loader.has_oqh_v1(&format!("{prefix}.experts.gate_up_proj")))
    {
        // Quantized stacked `experts.gate_up_proj.{weight, scales, biases}` layout
        let gu_prefix = format!("{prefix}.experts.gate_up_proj");
        let down_prefix = format!("{prefix}.experts.down_proj");
        let gu_sw = loader.load_switch_linear(&gu_prefix)?;
        let down_sw = loader.load_switch_linear(&down_prefix)?;
        match gu_sw {
            SwitchLinear::Quantized {
                weight,
                scales,
                biases,
                global_scale,
                group_size,
                bits,
                mode,
            } => {
                let mid = weight.dim(1) / 2;
                let gw = weight.slice_axis(1, 0, mid)?.contiguous()?;
                let uw = weight.slice_axis(1, mid, weight.dim(1))?.contiguous()?;
                let gs = scales.slice_axis(1, 0, mid)?.contiguous()?;
                let us = scales.slice_axis(1, mid, scales.dim(1))?.contiguous()?;
                let (gb, ub) = match biases {
                    Some(b) => (
                        Some(b.slice_axis(1, 0, mid)?.contiguous()?),
                        Some(b.slice_axis(1, mid, b.dim(1))?.contiguous()?),
                    ),
                    None => (None, None),
                };
                SwitchGlu {
                    gate_proj: SwitchLinear::from_quantized_with_global_scale(
                        gw,
                        gs,
                        gb,
                        global_scale.clone(),
                        group_size,
                        bits,
                        mode,
                    ),
                    up_proj: SwitchLinear::from_quantized_with_global_scale(
                        uw,
                        us,
                        ub,
                        global_scale,
                        group_size,
                        bits,
                        mode,
                    ),
                    down_proj: down_sw,
                }
            }
            SwitchLinear::Oqh(oqh_gu) => {
                let mid = oqh_gu.weight.dim(1) / 2;
                let gw = oqh_gu.weight.slice_axis(1, 0, mid)?.contiguous()?;
                let uw = oqh_gu
                    .weight
                    .slice_axis(1, mid, oqh_gu.weight.dim(1))?
                    .contiguous()?;
                let (gate_proj, up_proj) = match oqh_gu.scale {
                    rumlx_mlx::OqhScaleKind::RowScale { rscale } => {
                        let gr = rscale.slice_axis(1, 0, mid)?.contiguous()?;
                        let ur = rscale.slice_axis(1, mid, rscale.dim(1))?.contiguous()?;
                        (
                            SwitchLinear::Oqh(rumlx_mlx::OqhSwitchLinear::from_row_scale(
                                gw,
                                gr,
                                oqh_gu.oqh_signs.clone(),
                                oqh_gu.bits,
                            )?),
                            SwitchLinear::Oqh(rumlx_mlx::OqhSwitchLinear::from_row_scale(
                                uw,
                                ur,
                                oqh_gu.oqh_signs,
                                oqh_gu.bits,
                            )?),
                        )
                    }
                    rumlx_mlx::OqhScaleKind::GroupAffine {
                        oqh_scales,
                        oqh_biases,
                        group_size,
                    } => {
                        let gs = oqh_scales.slice_axis(1, 0, mid)?.contiguous()?;
                        let us = oqh_scales
                            .slice_axis(1, mid, oqh_scales.dim(1))?
                            .contiguous()?;
                        let gb = oqh_biases.slice_axis(1, 0, mid)?.contiguous()?;
                        let ub = oqh_biases
                            .slice_axis(1, mid, oqh_biases.dim(1))?
                            .contiguous()?;
                        (
                            SwitchLinear::Oqh(rumlx_mlx::OqhSwitchLinear::from_group_affine(
                                gw,
                                gs,
                                gb,
                                oqh_gu.oqh_signs.clone(),
                                oqh_gu.bits,
                                group_size,
                            )?),
                            SwitchLinear::Oqh(rumlx_mlx::OqhSwitchLinear::from_group_affine(
                                uw,
                                us,
                                ub,
                                oqh_gu.oqh_signs,
                                oqh_gu.bits,
                                group_size,
                            )?),
                        )
                    }
                };
                SwitchGlu {
                    gate_proj,
                    up_proj,
                    down_proj: down_sw,
                }
            }
            other => {
                return Err(MlxError::Safetensors(format!(
                    "unexpected quantized experts.gate_up_proj variant at '{prefix}': {other:?}"
                )));
            }
        }
    } else if loader.contains(&format!("{prefix}.experts.gate_up_proj")) {
        let gate_up = loader.load_tensor(&format!("{prefix}.experts.gate_up_proj"))?;
        let mid = gate_up.dim(1) / 2;
        let gate_w = gate_up.slice_axis(1, 0, mid)?;
        let up_w = gate_up.slice_axis(1, mid, gate_up.dim(1))?;
        let down_w = loader.load_tensor(&format!("{prefix}.experts.down_proj"))?;
        SwitchGlu {
            gate_proj: SwitchLinear::from_dense_weight(gate_w)?,
            up_proj: SwitchLinear::from_dense_weight(up_w)?,
            down_proj: SwitchLinear::from_dense_weight(down_w)?,
        }
    } else if loader.has_linear(&format!("{prefix}.experts.0.gate_proj")) {
        // Per-expert HF layout (`experts.{e}.{gate_proj, up_proj, down_proj}`) -> stack along axis 0
        let load_stacked_experts = |proj: &str| -> Result<SwitchLinear, MlxError> {
            let p0 = format!("{prefix}.experts.0.{proj}");
            match loader.inspect_linear(&p0)? {
                rumlx_mlx::LinearWeightKind::Quantized {
                    bits,
                    group_size,
                    mode,
                    has_biases,
                    ..
                } => {
                    let mut ws = Vec::with_capacity(num_experts as usize);
                    let mut ss = Vec::with_capacity(num_experts as usize);
                    let mut bs = Vec::with_capacity(num_experts as usize);
                    for e in 0..num_experts {
                        let pe = format!("{prefix}.experts.{e}.{proj}");
                        ws.push(loader.load_tensor(&format!("{pe}.weight"))?);
                        ss.push(loader.load_tensor(&format!("{pe}.scales"))?);
                        if has_biases {
                            bs.push(loader.load_tensor(&format!("{pe}.biases"))?);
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
                rumlx_mlx::LinearWeightKind::Dense { .. } => {
                    let mut ws = Vec::with_capacity(num_experts as usize);
                    for e in 0..num_experts {
                        ws.push(loader.load_tensor(&format!("{prefix}.experts.{e}.{proj}.weight"))?);
                    }
                    let refs: Vec<&MlxArray> = ws.iter().collect();
                    SwitchLinear::from_dense_weight(ops::stack(&refs, 0)?)
                }
                rumlx_mlx::LinearWeightKind::OqhV1 {
                    bits, group_size, ..
                } => {
                    let mut ws = Vec::with_capacity(num_experts as usize);
                    let mut ss = Vec::with_capacity(num_experts as usize);
                    let mut bs = Vec::with_capacity(num_experts as usize);
                    let signs = loader.load_tensor(&format!("{p0}.oqh_signs"))?;
                    for e in 0..num_experts {
                        let pe = format!("{prefix}.experts.{e}.{proj}");
                        ws.push(loader.load_tensor(&format!("{pe}.weight"))?);
                        if group_size.is_some() {
                            ss.push(loader.load_tensor(&format!("{pe}.oqh_scales"))?);
                            bs.push(loader.load_tensor(&format!("{pe}.oqh_biases"))?);
                        } else if loader.contains(&format!("{pe}.rscale")) {
                            ss.push(loader.load_tensor(&format!("{pe}.rscale"))?);
                        } else {
                            ss.push(loader.load_tensor(&format!("{pe}.oqh_rscale"))?);
                        }
                    }
                    let w_refs: Vec<&MlxArray> = ws.iter().collect();
                    let s_refs: Vec<&MlxArray> = ss.iter().collect();
                    let w = ops::stack(&w_refs, 0)?;
                    let s = ops::stack(&s_refs, 0)?;
                    if let Some(gs) = group_size {
                        let b_refs: Vec<&MlxArray> = bs.iter().collect();
                        let b = ops::stack(&b_refs, 0)?;
                        Ok(SwitchLinear::Oqh(
                            rumlx_mlx::OqhSwitchLinear::from_group_affine(w, s, b, signs, bits, gs)?,
                        ))
                    } else {
                        Ok(SwitchLinear::Oqh(
                            rumlx_mlx::OqhSwitchLinear::from_row_scale(w, s, signs, bits)?,
                        ))
                    }
                }
                rumlx_mlx::LinearWeightKind::Trellis { .. } => Err(MlxError::Safetensors(format!(
                    "unexpected per-expert Trellis layout at '{p0}'; expected stacked gate_up_proj/down_proj"
                ))),
            }
        };
        SwitchGlu {
            gate_proj: load_stacked_experts("gate_proj")?,
            up_proj: load_stacked_experts("up_proj")?,
            down_proj: load_stacked_experts("down_proj")?,
        }
    } else {
        return Err(MlxError::Safetensors(format!(
            "missing MoE experts under '{prefix}'"
        )));
    };

    let switch_mlp = if let Some(slot_cap) = offload_slot_cap {
        SwitchGlu {
            gate_proj: wrap_switch_linear_offload(switch_mlp.gate_proj, slot_cap)?,
            up_proj: wrap_switch_linear_offload(switch_mlp.up_proj, slot_cap)?,
            down_proj: wrap_switch_linear_offload(switch_mlp.down_proj, slot_cap)?,
        }
    } else {
        switch_mlp
    };

    let shared_expert = load_shared_mlp(loader, &sp)?;

    let shared_expert_gate = if loader.has_linear(&format!("{prefix}.shared_expert_gate")) {
        Some(loader.load_linear(&format!("{prefix}.shared_expert_gate"))?)
    } else {
        None
    };

    let mut moe = MoeLayer::from_parts(
        num_experts,
        top_k,
        norm_topk_prob,
        gate,
        switch_mlp,
        shared_expert,
        shared_expert_gate,
    );

    // Load-time MoE optimization (P0-1): concatenate `gate_proj` + `up_proj` and prepare
    // verified 1-expert views (`weight[0:1]`) to unlock 2-launch Decode/Verify & bypass 50MB flush!
    if offload_slot_cap.is_none() && !moe.fuse_gate_up()? {
        let _ = moe.switch_mlp.gate_proj.prepare_one_expert_views()?;
        let _ = moe.switch_mlp.up_proj.prepare_one_expert_views()?;
        let _ = moe.switch_mlp.down_proj.prepare_one_expert_views()?;
    }

    Ok(moe)
}
