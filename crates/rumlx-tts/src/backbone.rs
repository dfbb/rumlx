//! Fish Audio Drama 3 Qwen3.5-MoE hybrid backbone (3 GatedDeltaNet : 1 Gated GQA FullAttn + MoE).
//!
//! Hard parameterization invariants (verified directly against `fish-audio-drama-3-4bit` weights):
//! - All backbone RMSNorms (`input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, `norm`)
//!   are pre-shifted (`1 + w`) in Float32 by `convert.py`, so they MUST be instantiated with
//!   `RmsNormConfig::fish_drama3_f32(eps)` (`zero_centered_unshifted: false, compute_f32: true`).
//! - Every `GatedDeltaNetLayer` uses 1-centered `RmsNormGated(OutputGateAct::Silu)`.
//! - Full-attention Q/K/V projections are fused at load time via `concat_out_features`.
//! - Every `MoeLayer` invokes `fuse_gate_up()` (and `prepare_one_expert_views()`) at load time to
//!   engage 2-launch `moe_routed_decode_verify` during decode and `moe_weighted_sum_tiled` during prefill.
//! - Residual additions + pre-shifted F32 RMSNorms are fused across all 40 layers.

use rumlx_core::TraceRegistry;
use rumlx_mlx::nn::{
    DeltaNetCache, Embedding, GatedDeltaNetConfig, GatedDeltaNetLayer, KvCache, Linear,
    MaybeQuantizedEmbedding, MaybeQuantizedLinear, MoeLayer, OutputGateAct, RmsNorm,
    RmsNormConfig, RmsNormGated, SharedMlp, SwitchGlu,
};
use rumlx_mlx::{Dtype, MlxArray, MlxError, SafetensorsLoader, eval, fast, ops};

use crate::config::BackboneConfig;
use crate::fused::{compiled_attn_sigmoid_gate, fused_residual_rmsnorm_preshifted};

fn eval_linear_weights(lin: &MaybeQuantizedLinear) -> Result<(), MlxError> {
    match lin {
        MaybeQuantizedLinear::Dense(l) => {
            let mut arrs: Vec<&MlxArray> = vec![&l.weight];
            if let Some(b) = &l.bias {
                arrs.push(b);
            }
            eval(&arrs)
        }
        MaybeQuantizedLinear::Quantized(ql) => {
            let mut arrs: Vec<&MlxArray> = vec![&ql.weight, &ql.scales];
            if let Some(b) = &ql.biases {
                arrs.push(b);
            }
            if let Some(b) = &ql.bias {
                arrs.push(b);
            }
            eval(&arrs)
        }
    }
}

/// Per-layer stateful cache for [`FishBackbone`] (either DeltaNet recurrent state or FullAttn KV).
#[derive(Debug, Clone)]
pub enum BackboneLayerCache {
    DeltaNet(DeltaNetCache),
    Kv(KvCache),
}

impl BackboneLayerCache {
    /// Returns the number of tokens/rows processed into this layer's cache.
    pub fn offset(&self) -> usize {
        match self {
            Self::DeltaNet(c) => c.step.max(0) as usize,
            Self::Kv(c) => c.offset,
        }
    }

    /// Creates a completely independent deep copy of this layer's cache tensors.
    pub fn deep_copy(&self) -> Result<Self, MlxError> {
        match self {
            Self::DeltaNet(c) => Ok(Self::DeltaNet(c.deep_copy()?)),
            Self::Kv(c) => Ok(Self::Kv(c.deep_copy()?)),
        }
    }

    /// Resets the cache to empty.
    pub fn reset(&mut self) {
        match self {
            Self::DeltaNet(c) => c.reset(),
            Self::Kv(c) => c.reset(),
        }
    }

    /// Appends borrowed handles to all backing MLX arrays inside this cache for batched `eval()`.
    ///
    /// Directly materializes `KvCache`'s underlying `(keys, values)` buffers via
    /// [`KvCache::collect_eval_arrays`] without creating intermediate `Slice` nodes.
    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        match self {
            Self::DeltaNet(c) => {
                if let Some(s) = &c.state {
                    out.push(s);
                }
                if let Some(conv) = &c.conv_state {
                    out.push(conv);
                }
            }
            Self::Kv(c) => {
                c.collect_eval_arrays(out);
            }
        }
    }

    /// Pre-allocates backing KV buffer capacity when this layer uses [`KvCache`].
    pub fn reserve_capacity(
        &mut self,
        min_capacity: usize,
        batch: i32,
        n_kv_heads: i32,
        head_dim: i32,
        dtype: Dtype,
    ) -> Result<(), MlxError> {
        if let Self::Kv(kv) = self {
            kv.reserve_capacity(min_capacity, batch, n_kv_heads, head_dim, head_dim, dtype)?;
        }
        Ok(())
    }
}

/// Fused or split Q/K/V projection storage for [`BackboneFullAttention`].
#[derive(Debug, Clone)]
pub enum BackboneQkvProj {
    Fused {
        qkv_proj: MaybeQuantizedLinear,
        q_out: i32,
        k_out: i32,
    },
    Split {
        q_proj: MaybeQuantizedLinear,
        k_proj: MaybeQuantizedLinear,
        v_proj: MaybeQuantizedLinear,
    },
}

/// Gated GQA full-attention block used every 4th layer in Drama 3's Qwen3.5-MoE backbone.
///
/// Matches `Qwen3NextAttention` (`q_proj` outputs interleaved per-head `[q, gate]` of width
/// `num_heads * head_dim * 2`, with pre-shifted F32 `q_norm`/`k_norm` and non-traditional partial RoPE).
#[derive(Debug, Clone)]
pub struct BackboneFullAttention {
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub rotary_dims: i32,
    pub rope_theta: f32,
    pub scale: f32,
    pub qkv: BackboneQkvProj,
    pub o_proj: MaybeQuantizedLinear,
    pub q_norm: RmsNorm,
    pub k_norm: RmsNorm,
}

impl BackboneFullAttention {
    /// Constructs a [`BackboneFullAttention`] from separate Q/K/V projections (unfused).
    #[allow(clippy::too_many_arguments)]
    pub fn from_split_parts(
        cfg: &BackboneConfig,
        q_proj: MaybeQuantizedLinear,
        k_proj: MaybeQuantizedLinear,
        v_proj: MaybeQuantizedLinear,
        o_proj: MaybeQuantizedLinear,
        q_norm: RmsNorm,
        k_norm: RmsNorm,
    ) -> Self {
        Self {
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rotary_dims: cfg.rotary_dims(),
            rope_theta: cfg.rope_parameters.rope_theta,
            scale: (cfg.head_dim as f32).powf(-0.5),
            qkv: BackboneQkvProj::Split {
                q_proj,
                k_proj,
                v_proj,
            },
            o_proj,
            q_norm,
            k_norm,
        }
    }

    /// Returns `true` if `q_proj`, `k_proj`, and `v_proj` have been fused into one projection.
    pub fn is_qkv_fused(&self) -> bool {
        matches!(self.qkv, BackboneQkvProj::Fused { .. })
    }

    /// Fuses separate `q_proj`, `k_proj`, and `v_proj` along `axis=0` via `concat_out_features`
    /// and immediately evaluates the merged weight buffer so separate copies can be freed.
    pub fn fuse_qkv(&mut self) -> Result<bool, MlxError> {
        if self.is_qkv_fused() {
            return Ok(true);
        }
        let BackboneQkvProj::Split {
            q_proj,
            k_proj,
            v_proj,
        } = &self.qkv
        else {
            return Ok(true);
        };
        let q_out = q_proj.out_features();
        let k_out = k_proj.out_features();
        match MaybeQuantizedLinear::concat_out_features(&[q_proj, k_proj, v_proj]) {
            Ok(fused) => {
                eval_linear_weights(&fused)?;
                self.qkv = BackboneQkvProj::Fused {
                    qkv_proj: fused,
                    q_out,
                    k_out,
                };
                Ok(true)
            }
            Err(_) => Ok(false),
        }
    }

    pub fn new_synthetic(cfg: &BackboneConfig) -> Result<Self, MlxError> {
        let norm_cfg = RmsNormConfig::fish_drama3_f32(cfg.rms_norm_eps);
        let q_width = cfg.num_attention_heads * cfg.head_dim;
        let kv_width = cfg.num_key_value_heads * cfg.head_dim;
        let mut attn = Self::from_split_parts(
            cfg,
            MaybeQuantizedLinear::Dense(Linear::new(cfg.hidden_size, q_width * 2, false)?),
            MaybeQuantizedLinear::Dense(Linear::new(cfg.hidden_size, kv_width, false)?),
            MaybeQuantizedLinear::Dense(Linear::new(cfg.hidden_size, kv_width, false)?),
            MaybeQuantizedLinear::Dense(Linear::new(q_width, cfg.hidden_size, false)?),
            RmsNorm::new(cfg.head_dim as usize, norm_cfg)?,
            RmsNorm::new(cfg.head_dim as usize, norm_cfg)?,
        );
        let _ = attn.fuse_qkv()?;
        Ok(attn)
    }

    pub fn load(
        cfg: &BackboneConfig,
        loader: &SafetensorsLoader,
        prefix: &str,
    ) -> Result<Self, MlxError> {
        let norm_cfg = RmsNormConfig::fish_drama3_f32(cfg.rms_norm_eps);
        let q_proj = loader.load_linear(&format!("{prefix}.q_proj"))?;
        let k_proj = loader.load_linear(&format!("{prefix}.k_proj"))?;
        let v_proj = loader.load_linear(&format!("{prefix}.v_proj"))?;
        let o_proj = loader.load_linear(&format!("{prefix}.o_proj"))?;
        let q_norm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.q_norm.weight"))?,
            norm_cfg,
        )?;
        let k_norm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.k_norm.weight"))?,
            norm_cfg,
        )?;
        let mut attn = Self::from_split_parts(cfg, q_proj, k_proj, v_proj, o_proj, q_norm, k_norm);
        let _ = attn.fuse_qkv()?;
        Ok(attn)
    }

    #[allow(non_snake_case)]
    pub fn forward(&self, x: &MlxArray, cache: &mut KvCache) -> Result<MlxArray, MlxError> {
        let shape = x.shape();
        if shape.len() != 3 {
            return Err(MlxError::ShapeMismatch(format!(
                "BackboneFullAttention expects [B, L, D], got {shape:?}"
            )));
        }
        let (B, L) = (shape[0], shape[1]);

        let (q_proj_out, k_proj_out, v_proj_out) = match &self.qkv {
            BackboneQkvProj::Fused {
                qkv_proj,
                q_out,
                k_out,
            } => {
                let qkv = qkv_proj.forward(x)?;
                let mut parts = ops::split_sections(&qkv, &[*q_out, *q_out + *k_out], -1)?;
                let v = parts.pop().unwrap();
                let k = parts.pop().unwrap();
                let q = parts.pop().unwrap();
                (q, k, v)
            }
            BackboneQkvProj::Split {
                q_proj,
                k_proj,
                v_proj,
            } => (q_proj.forward(x)?, k_proj.forward(x)?, v_proj.forward(x)?),
        };

        let q_reshaped = q_proj_out.reshape(&[B, L, self.num_heads, self.head_dim * 2])?;
        let mut q_parts = ops::split(&q_reshaped, 2, -1)?;
        let gate = q_parts
            .pop()
            .unwrap()
            .reshape(&[B, L, self.num_heads * self.head_dim])?;
        let queries = q_parts.pop().unwrap();

        let keys = k_proj_out.reshape(&[B, L, self.num_kv_heads, self.head_dim])?;
        let values = v_proj_out
            .reshape(&[B, L, self.num_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let queries = self.q_norm.forward(&queries)?.transpose_axes(&[0, 2, 1, 3])?;
        let keys = self.k_norm.forward(&keys)?.transpose_axes(&[0, 2, 1, 3])?;

        let offset = cache.offset as i32;
        let queries = fast::rope(
            &queries,
            self.rotary_dims,
            false,
            Some(self.rope_theta),
            1.0,
            offset,
            None,
        )?;
        let keys = fast::rope(
            &keys,
            self.rotary_dims,
            false,
            Some(self.rope_theta),
            1.0,
            offset,
            None,
        )?;

        let (keys, values) = cache.update_and_fetch(&keys, &values)?;
        let mask_mode = if L > 1 { "causal" } else { "" };
        let attn_out = fast::scaled_dot_product_attention(
            &queries,
            &keys,
            &values,
            self.scale,
            mask_mode,
            None,
            None,
        )?;
        let attn_flat = attn_out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[B, L, self.num_heads * self.head_dim])?;
        let gated = compiled_attn_sigmoid_gate(&attn_flat, &gate)?;
        self.o_proj.forward(&gated)
    }
}

/// Attention variant inside a [`BackboneLayer`].
#[derive(Debug, Clone)]
pub enum BackboneAttn {
    Linear(GatedDeltaNetLayer),
    Full(BackboneFullAttention),
}

/// Single hybrid decoder layer of the Qwen3.5-MoE backbone.
#[derive(Debug, Clone)]
pub struct BackboneLayer {
    pub layer_idx: usize,
    pub is_linear: bool,
    pub input_layernorm: RmsNorm,
    pub post_attention_layernorm: RmsNorm,
    pub attn: BackboneAttn,
    pub mlp: MoeLayer,
}

impl BackboneLayer {
    pub fn new_synthetic(cfg: &BackboneConfig, layer_idx: usize) -> Result<Self, MlxError> {
        let norm_cfg = RmsNormConfig::fish_drama3_f32(cfg.rms_norm_eps);
        let is_linear = cfg.is_linear_layer(layer_idx);
        let attn = if is_linear {
            let dn_cfg = GatedDeltaNetConfig {
                hidden_size: cfg.hidden_size,
                num_k_heads: cfg.linear_num_key_heads,
                num_v_heads: cfg.linear_num_value_heads,
                key_head_dim: cfg.linear_key_head_dim,
                value_head_dim: cfg.linear_value_head_dim,
                conv_kernel_size: cfg.linear_conv_kernel_dim,
                rms_norm_eps: cfg.rms_norm_eps,
                gate_act: OutputGateAct::Silu,
            };
            BackboneAttn::Linear(GatedDeltaNetLayer::new(dn_cfg)?)
        } else {
            BackboneAttn::Full(BackboneFullAttention::new_synthetic(cfg)?)
        };

        let shared_inter = if cfg.shared_expert_intermediate_size > 0 {
            Some(cfg.shared_expert_intermediate_size)
        } else {
            None
        };
        let mut mlp = MoeLayer::new_dense(
            cfg.hidden_size,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.moe_intermediate_size,
            shared_inter,
            cfg.norm_topk_prob,
        )?;
        let _ = mlp.fuse_gate_up()?;

        Ok(Self {
            layer_idx,
            is_linear,
            input_layernorm: RmsNorm::new(cfg.hidden_size as usize, norm_cfg)?,
            post_attention_layernorm: RmsNorm::new(cfg.hidden_size as usize, norm_cfg)?,
            attn,
            mlp,
        })
    }

    pub fn load(
        cfg: &BackboneConfig,
        loader: &SafetensorsLoader,
        layer_idx: usize,
    ) -> Result<Self, MlxError> {
        let norm_cfg = RmsNormConfig::fish_drama3_f32(cfg.rms_norm_eps);
        let prefix = format!("backbone.model.layers.{layer_idx}");
        let is_linear = cfg.is_linear_layer(layer_idx);

        let input_layernorm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.input_layernorm.weight"))?,
            norm_cfg,
        )?;
        let post_attention_layernorm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.post_attention_layernorm.weight"))?,
            norm_cfg,
        )?;

        let attn = if is_linear {
            let la = format!("{prefix}.linear_attn");
            let dn_cfg = GatedDeltaNetConfig {
                hidden_size: cfg.hidden_size,
                num_k_heads: cfg.linear_num_key_heads,
                num_v_heads: cfg.linear_num_value_heads,
                key_head_dim: cfg.linear_key_head_dim,
                value_head_dim: cfg.linear_value_head_dim,
                conv_kernel_size: cfg.linear_conv_kernel_dim,
                rms_norm_eps: cfg.rms_norm_eps,
                gate_act: OutputGateAct::Silu,
            };
            let in_proj_qkv = loader.load_linear(&format!("{la}.in_proj_qkv"))?;
            let in_proj_z = loader.load_linear(&format!("{la}.in_proj_z"))?;
            let in_proj_a = loader.load_linear(&format!("{la}.in_proj_a"))?;
            let in_proj_b = loader.load_linear(&format!("{la}.in_proj_b"))?;
            let conv1d_weight = loader.load_tensor(&format!("{la}.conv1d.weight"))?;
            let a_log = loader.load_tensor(&format!("{la}.A_log"))?;
            let dt_bias = loader.load_tensor(&format!("{la}.dt_bias"))?;
            // Hard invariant: linear_attn.norm is ALWAYS 1-centered with SiLU gate.
            let norm = RmsNormGated::from_weight(
                loader.load_tensor(&format!("{la}.norm.weight"))?,
                cfg.rms_norm_eps,
                OutputGateAct::Silu,
            );
            let out_proj = loader.load_linear(&format!("{la}.out_proj"))?;
            BackboneAttn::Linear(GatedDeltaNetLayer::from_parts(
                dn_cfg,
                in_proj_qkv,
                in_proj_z,
                in_proj_a,
                in_proj_b,
                conv1d_weight,
                a_log,
                dt_bias,
                norm,
                out_proj,
            )?)
        } else {
            BackboneAttn::Full(BackboneFullAttention::load(
                cfg,
                loader,
                &format!("{prefix}.self_attn"),
            )?)
        };

        let mlp_prefix = format!("{prefix}.mlp");
        let gate = loader.load_linear(&format!("{mlp_prefix}.gate"))?;
        let switch_mlp = SwitchGlu {
            gate_proj: loader.load_switch_linear(&format!("{mlp_prefix}.switch_mlp.gate_proj"))?,
            up_proj: loader.load_switch_linear(&format!("{mlp_prefix}.switch_mlp.up_proj"))?,
            down_proj: loader.load_switch_linear(&format!("{mlp_prefix}.switch_mlp.down_proj"))?,
        };
        let shared_expert = if cfg.shared_expert_intermediate_size > 0 {
            Some(SharedMlp {
                gate_proj: loader.load_linear(&format!("{mlp_prefix}.shared_expert.gate_proj"))?,
                up_proj: loader.load_linear(&format!("{mlp_prefix}.shared_expert.up_proj"))?,
                down_proj: loader.load_linear(&format!("{mlp_prefix}.shared_expert.down_proj"))?,
            })
        } else {
            None
        };
        let shared_expert_gate = if shared_expert.is_some() && cfg.shared_expert_gate {
            Some(loader.load_linear(&format!("{mlp_prefix}.shared_expert_gate"))?)
        } else {
            None
        };
        let mut mlp = MoeLayer::from_parts(
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.norm_topk_prob,
            gate,
            switch_mlp,
            shared_expert,
            shared_expert_gate,
        );
        // Load-time MoE fusion: merges `switch_mlp.{gate_proj, up_proj}` and prepares verified
        // 1-expert views (`weight[0:1]`) for 2-launch `moe_routed_decode_verify`.
        if !mlp.fuse_gate_up()? {
            let _ = mlp.switch_mlp.down_proj.prepare_one_expert_views()?;
        }

        Ok(Self {
            layer_idx,
            is_linear,
            input_layernorm,
            post_attention_layernorm,
            attn,
            mlp,
        })
    }

    /// Runs the layer given pre-normalized `normed_x = input_layernorm(x)`, returning
    /// `(post_attn_h, mlp_out, optional_topk_indices)` so callers can fuse `post_attn_h + mlp_out`
    /// with the next layer's `input_layernorm` (or final `norm`) in a single Metal dispatch.
    fn forward_with_normed(
        &self,
        x: &MlxArray,
        normed_x: &MlxArray,
        cache: &mut BackboneLayerCache,
        capture_experts: bool,
    ) -> Result<(MlxArray, MlxArray, Option<MlxArray>), MlxError> {
        let r = match (&self.attn, cache) {
            (BackboneAttn::Linear(dn), BackboneLayerCache::DeltaNet(dn_cache)) => {
                dn.forward(normed_x, dn_cache)?
            }
            (BackboneAttn::Full(fa), BackboneLayerCache::Kv(kv_cache)) => {
                fa.forward(normed_x, kv_cache)?
            }
            _ => {
                return Err(MlxError::InvalidArg(format!(
                    "mismatched cache variant for backbone layer {} (is_linear={})",
                    self.layer_idx, self.is_linear
                )));
            }
        };
        let (mlp_in, h) =
            fused_residual_rmsnorm_preshifted(x, &r, &self.post_attention_layernorm)?;
        if capture_experts {
            let moe_out = self.mlp.forward_with_indices(&mlp_in)?;
            Ok((h, moe_out.hidden, Some(moe_out.topk_indices)))
        } else {
            let mlp_out = self.mlp.forward(&mlp_in)?;
            Ok((h, mlp_out, None))
        }
    }

    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut BackboneLayerCache,
        capture_experts: bool,
    ) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
        let normed = self.input_layernorm.forward(x)?;
        let (h, mlp_out, topk) = self.forward_with_normed(x, &normed, cache, capture_experts)?;
        Ok((h.add(&mlp_out)?, topk))
    }
}

/// Complete Qwen3.5-MoE backbone for Fish Audio Drama 3 (without full vocabulary `lm_head`).
#[derive(Debug, Clone)]
pub struct FishBackbone {
    pub config: BackboneConfig,
    pub embed_tokens: MaybeQuantizedEmbedding,
    pub layers: Vec<BackboneLayer>,
    pub norm: RmsNorm,
}

impl FishBackbone {
    /// Builds a randomly initialized synthetic backbone for fast unit testing.
    pub fn new_synthetic(config: BackboneConfig) -> Result<Self, MlxError> {
        let scale = (1.0 / (config.hidden_size.max(1) as f32)).sqrt();
        let embed_w = ops::random_normal(
            &[config.vocab_size, config.hidden_size],
            Dtype::Float32,
            0.0,
            scale,
            None,
        )?;
        let embed_tokens = MaybeQuantizedEmbedding::Dense(Embedding::from_weight(embed_w));

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(BackboneLayer::new_synthetic(&config, i)?);
        }
        let norm = RmsNorm::new(
            config.hidden_size as usize,
            RmsNormConfig::fish_drama3_f32(config.rms_norm_eps),
        )?;
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
        })
    }

    /// Loads mixed-precision 4/8-bit + BF16 + F32 weights from a [`SafetensorsLoader`].
    pub fn load(config: BackboneConfig, loader: &SafetensorsLoader) -> Result<Self, MlxError> {
        let embed_tokens = loader.load_embedding("backbone.model.embed_tokens")?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(BackboneLayer::load(&config, loader, i)?);
        }
        let norm = RmsNorm::from_weight(
            loader.load_tensor("backbone.model.norm.weight")?,
            RmsNormConfig::fish_drama3_f32(config.rms_norm_eps),
        )?;
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
        })
    }

    /// Returns the activation dtype produced by `embed_tokens`.
    pub fn activation_dtype(&self) -> Dtype {
        match &self.embed_tokens {
            MaybeQuantizedEmbedding::Dense(e) => e.weight.dtype(),
            MaybeQuantizedEmbedding::Quantized(qe) => qe.scales.dtype(),
        }
    }

    /// Allocates fresh empty caches for every backbone layer (DeltaNet or ladder-growth KvCache).
    pub fn make_cache(&self) -> Vec<BackboneLayerCache> {
        self.layers
            .iter()
            .map(|layer| {
                if layer.is_linear {
                    BackboneLayerCache::DeltaNet(DeltaNetCache::new())
                } else {
                    BackboneLayerCache::Kv(KvCache::new().with_geometric_growth(true))
                }
            })
            .collect()
    }

    /// Pre-allocates backing KV buffers for all FullAttn layers in `caches` to hold at least
    /// `min_capacity` tokens, preventing repeated reallocations during prefill and decode.
    pub fn reserve_cache_capacity(
        &self,
        caches: &mut [BackboneLayerCache],
        min_capacity: usize,
        batch: i32,
        dtype: Dtype,
    ) -> Result<(), MlxError> {
        if min_capacity == 0 {
            return Ok(());
        }
        for c in caches.iter_mut() {
            c.reserve_capacity(
                min_capacity,
                batch,
                self.config.num_key_value_heads,
                self.config.head_dim,
                dtype,
            )?;
        }
        Ok(())
    }

    /// Runs the backbone forward over frame embeddings `[B, L, hidden_size]`.
    ///
    /// Zero-sync observability:
    /// - Increments each layer's CPU `AtomicU64` counter in `trace` (no GPU sync).
    /// - When `trace.expert_tracing_enabled()` is active, appends lazy `(node_id, topk_indices)`
    ///   pairs into `expert_indices_out` for post-eval recording at the caller's natural `eval()`.
    pub fn forward_embeddings(
        &self,
        input_embeddings: &MlxArray,
        caches: &mut [BackboneLayerCache],
        trace: Option<&TraceRegistry>,
        layer_node_ids: &[usize],
        expert_indices_out: &mut Vec<(usize, MlxArray)>,
    ) -> Result<MlxArray, MlxError> {
        if caches.len() != self.layers.len() {
            return Err(MlxError::InvalidArg(format!(
                "backbone cache count ({}) != num_layers ({})",
                caches.len(),
                self.layers.len()
            )));
        }
        if self.layers.is_empty() {
            return self.norm.forward(input_embeddings);
        }

        let capture_experts = trace.is_some_and(TraceRegistry::expert_tracing_enabled);
        let mut x = input_embeddings.clone();
        let mut normed = self.layers[0].input_layernorm.forward(&x)?;
        let last_idx = self.layers.len() - 1;

        for idx in 0..self.layers.len() {
            if let Some(t) = trace
                && let Some(&node_id) = layer_node_ids.get(idx)
            {
                t.inc_node(node_id);
            }
            let (h, mlp_out, topk) =
                self.layers[idx].forward_with_normed(&x, &normed, &mut caches[idx], capture_experts)?;
            if let Some(indices) = topk
                && let Some(&node_id) = layer_node_ids.get(idx)
            {
                expert_indices_out.push((node_id, indices));
            }
            if idx < last_idx {
                let (next_normed, next_x) = fused_residual_rmsnorm_preshifted(
                    &h,
                    &mlp_out,
                    &self.layers[idx + 1].input_layernorm,
                )?;
                x = next_x;
                normed = next_normed;
            } else {
                let (final_normed, _) =
                    fused_residual_rmsnorm_preshifted(&h, &mlp_out, &self.norm)?;
                return Ok(final_normed);
            }
        }
        unreachable!("layers is non-empty")
    }
}
