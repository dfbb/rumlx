//! 8-layer Transformer decoder for Cohere Transcribe 2.0 (`cohere_asr_v2`).
//!
//! Strictly distinguishes:
//! - **Self-Attention**: 8Q / 4KV GQA (`k_proj` / `v_proj` out = `512`) with RoPE + incremental `KvCache`.
//! - **Cross-Attention**: 8Q / 8KV MHA (`k_proj` / `v_proj` out = `1024`), NO RoPE, with one-shot cached
//!   encoder K/V projected through the shared `1280 → 1024` `decoder.proj` bridge.

use rumlx_core::TraceRegistry;
use rumlx_mlx::{
    Dtype, Embedding, KvCache, Linear, MaybeQuantizedEmbedding, MaybeQuantizedLinear, MlxArray,
    RmsNorm, RmsNormConfig, SafetensorsLoader, fast, ops,
};

use crate::config::{AsrError, AsrGraphNodes, DecoderConfig};
use crate::conformer::SwiGluFeedForward;

/// Per-layer decoder KV cache holding incremental self-attention KV (`[B, 4, L, 128]`)
/// and one-shot cached cross-attention KV (`[B, 8, T_enc, 128]`).
#[derive(Debug, Clone)]
pub struct DecoderLayerCache {
    pub self_kv: KvCache,
    pub cross_kv: Option<(MlxArray, MlxArray)>,
}

impl Default for DecoderLayerCache {
    fn default() -> Self {
        Self::new()
    }
}

impl DecoderLayerCache {
    pub fn new() -> Self {
        Self {
            self_kv: KvCache::new(),
            cross_kv: None,
        }
    }
}

/// Full 8-layer decoder KV cache for one audio chunk.
#[derive(Debug, Clone)]
pub struct DecoderCache {
    pub layers: Vec<DecoderLayerCache>,
}

impl DecoderCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: (0..num_layers).map(|_| DecoderLayerCache::new()).collect(),
        }
    }

    pub fn self_offset(&self) -> usize {
        self.layers.first().map(|l| l.self_kv.offset).unwrap_or(0)
    }

    pub fn all_cross_cached(&self) -> bool {
        !self.layers.is_empty() && self.layers.iter().all(|l| l.cross_kv.is_some())
    }
}

/// Decoder self-attention (8Q / 4KV GQA + RoPE) or cross-attention (8Q / 8KV MHA, no RoPE).
#[derive(Debug, Clone)]
pub struct DecoderAttention {
    pub q_proj: MaybeQuantizedLinear,
    pub k_proj: MaybeQuantizedLinear,
    pub v_proj: MaybeQuantizedLinear,
    pub o_proj: MaybeQuantizedLinear,
    pub q_norm: RmsNorm,
    pub k_norm: RmsNorm,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub is_cross: bool,
    pub rope_theta: Option<f32>,
}

impl DecoderAttention {
    pub fn load(
        loader: &SafetensorsLoader,
        cfg: &DecoderConfig,
        prefix: &str,
        is_cross: bool,
    ) -> Result<Self, AsrError> {
        let num_heads = cfg.num_attention_heads as i32;
        let head_dim = cfg.head_dim as i32;
        // CRITICAL: Cross-attention uses full MHA (8 KV heads -> 1024), while
        // self-attention uses GQA (num_key_value_heads = 4 KV heads -> 512).
        let num_kv_heads = if is_cross {
            num_heads
        } else {
            cfg.num_key_value_heads as i32
        };

        let expected_q = num_heads * head_dim;
        let expected_kv = num_kv_heads * head_dim;
        let h = cfg.hidden_size as i32;

        let q_proj = loader.load_linear(&format!("{prefix}.q_proj"))?;
        let k_proj = loader.load_linear(&format!("{prefix}.k_proj"))?;
        let v_proj = loader.load_linear(&format!("{prefix}.v_proj"))?;
        let o_proj = loader.load_linear(&format!("{prefix}.o_proj"))?;

        if q_proj.out_features() != expected_q
            || k_proj.out_features() != expected_kv
            || v_proj.out_features() != expected_kv
            || o_proj.out_features() != h
        {
            return Err(AsrError::Config(format!(
                "decoder {} attention '{prefix}' dim mismatch: expected q={expected_q}, kv={expected_kv}, o={h}, got q={}, k={}, v={}, o={}",
                if is_cross { "cross" } else { "self" },
                q_proj.out_features(),
                k_proj.out_features(),
                v_proj.out_features(),
                o_proj.out_features(),
            )));
        }

        let norm_cfg = RmsNormConfig::standard(cfg.rms_norm_eps);
        let q_norm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.q_norm.weight"))?,
            norm_cfg,
        )?;
        let k_norm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.k_norm.weight"))?,
            norm_cfg,
        )?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            is_cross,
            rope_theta: if is_cross {
                None
            } else {
                Some(cfg.rope_parameters.rope_theta)
            },
        })
    }

    pub fn new_synthetic(cfg: &DecoderConfig, is_cross: bool) -> Result<Self, AsrError> {
        let h = cfg.hidden_size as i32;
        let num_heads = cfg.num_attention_heads as i32;
        let head_dim = cfg.head_dim as i32;
        let num_kv_heads = if is_cross {
            num_heads
        } else {
            cfg.num_key_value_heads as i32
        };
        let q_out = num_heads * head_dim;
        let kv_out = num_kv_heads * head_dim;
        let norm_cfg = RmsNormConfig::standard(cfg.rms_norm_eps);

        Ok(Self {
            q_proj: MaybeQuantizedLinear::Dense(Linear::new(h, q_out, cfg.attention_bias)?),
            k_proj: MaybeQuantizedLinear::Dense(Linear::new(h, kv_out, cfg.attention_bias)?),
            v_proj: MaybeQuantizedLinear::Dense(Linear::new(h, kv_out, cfg.attention_bias)?),
            o_proj: MaybeQuantizedLinear::Dense(Linear::new(q_out, h, cfg.attention_bias)?),
            q_norm: RmsNorm::new(head_dim as usize, norm_cfg)?,
            k_norm: RmsNorm::new(head_dim as usize, norm_cfg)?,
            num_heads,
            num_kv_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            is_cross,
            rope_theta: if is_cross {
                None
            } else {
                Some(cfg.rope_parameters.rope_theta)
            },
        })
    }

    /// Precomputes normalized cross-attention `(K, V)` tensors `[B, num_kv_heads, T_enc, head_dim]`
    /// from the projected encoder `memory` (`[B, T_enc, hidden_size]`).
    pub fn precompute_cross_kv(&self, memory: &MlxArray) -> Result<(MlxArray, MlxArray), AsrError> {
        let b = memory.dim(0);
        let t_enc = memory.dim(1);
        let k = self
            .k_norm
            .forward(
                &self
                    .k_proj
                    .forward(memory)?
                    .reshape(&[b, t_enc, self.num_kv_heads, self.head_dim])?,
            )?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = self
            .v_proj
            .forward(memory)?
            .reshape(&[b, t_enc, self.num_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        Ok((k, v))
    }

    /// Self-attention forward with RoPE and incremental GQA KV cache.
    pub fn forward_self(
        &self,
        x: &MlxArray,
        cache: &mut KvCache,
        causal: bool,
    ) -> Result<MlxArray, AsrError> {
        let b = x.dim(0);
        let t = x.dim(1);

        let q = self
            .q_norm
            .forward(
                &self
                    .q_proj
                    .forward(x)?
                    .reshape(&[b, t, self.num_heads, self.head_dim])?,
            )?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k = self
            .k_norm
            .forward(
                &self
                    .k_proj
                    .forward(x)?
                    .reshape(&[b, t, self.num_kv_heads, self.head_dim])?,
            )?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape(&[b, t, self.num_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let offset = cache.offset as i32;
        let theta = self.rope_theta.unwrap_or(10_000.0);
        let q = fast::rope(&q, self.head_dim, false, Some(theta), 1.0, offset, None)?;
        let k = fast::rope(&k, self.head_dim, false, Some(theta), 1.0, offset, None)?;

        let (k_all, v_all) = cache.update_and_fetch(&k, &v)?;
        let mask_mode = if causal && t > 1 { "causal" } else { "" };
        let y = fast::scaled_dot_product_attention(
            &q, &k_all, &v_all, self.scale, mask_mode, None, None,
        )?;
        let y = y.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, t, -1])?;
        Ok(self.o_proj.forward(&y)?)
    }

    /// Cross-attention forward (8Q / 8KV MHA, no RoPE) using cached encoder `(K, V)`.
    pub fn forward_cross(
        &self,
        x: &MlxArray,
        memory: Option<&MlxArray>,
        encoder_attn_mask: Option<&MlxArray>,
        cross_kv_slot: &mut Option<(MlxArray, MlxArray)>,
    ) -> Result<MlxArray, AsrError> {
        let b = x.dim(0);
        let t = x.dim(1);

        let q = self
            .q_norm
            .forward(
                &self
                    .q_proj
                    .forward(x)?
                    .reshape(&[b, t, self.num_heads, self.head_dim])?,
            )?
            .transpose_axes(&[0, 2, 1, 3])?;

        if cross_kv_slot.is_none() {
            let mem = memory.ok_or_else(|| {
                AsrError::InvalidArg(
                    "cross-attention requires encoder memory when cross_kv cache is empty".into(),
                )
            })?;
            *cross_kv_slot = Some(self.precompute_cross_kv(mem)?);
        }
        let (k, v) = cross_kv_slot.as_ref().expect("cross_kv just populated");

        let y = match encoder_attn_mask {
            Some(mask) => fast::scaled_dot_product_attention(
                &q,
                k,
                v,
                self.scale,
                "array",
                Some(mask),
                None,
            )?,
            None => fast::scaled_dot_product_attention(&q, k, v, self.scale, "", None, None)?,
        };
        let y = y.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, t, -1])?;
        Ok(self.o_proj.forward(&y)?)
    }
}

/// Single Cohere ASR v2 Transformer decoder layer.
#[derive(Debug, Clone)]
pub struct DecoderLayer {
    pub input_layernorm: RmsNorm,
    pub self_attn: DecoderAttention,
    pub post_attention_layernorm: RmsNorm,
    pub encoder_attn: DecoderAttention,
    pub final_layernorm: RmsNorm,
    pub mlp: SwiGluFeedForward,
}

impl DecoderLayer {
    pub fn load(
        loader: &SafetensorsLoader,
        cfg: &DecoderConfig,
        prefix: &str,
    ) -> Result<Self, AsrError> {
        let norm_cfg = RmsNormConfig::standard(cfg.rms_norm_eps);
        Ok(Self {
            input_layernorm: RmsNorm::from_weight(
                loader.load_tensor(&format!("{prefix}.input_layernorm.weight"))?,
                norm_cfg,
            )?,
            self_attn: DecoderAttention::load(
                loader,
                cfg,
                &format!("{prefix}.self_attn"),
                false,
            )?,
            post_attention_layernorm: RmsNorm::from_weight(
                loader.load_tensor(&format!("{prefix}.post_attention_layernorm.weight"))?,
                norm_cfg,
            )?,
            encoder_attn: DecoderAttention::load(
                loader,
                cfg,
                &format!("{prefix}.encoder_attn"),
                true,
            )?,
            final_layernorm: RmsNorm::from_weight(
                loader.load_tensor(&format!("{prefix}.final_layernorm.weight"))?,
                norm_cfg,
            )?,
            mlp: SwiGluFeedForward::load(loader, &format!("{prefix}.mlp"))?,
        })
    }

    pub fn new_synthetic(cfg: &DecoderConfig) -> Result<Self, AsrError> {
        let norm_cfg = RmsNormConfig::standard(cfg.rms_norm_eps);
        let h = cfg.hidden_size;
        Ok(Self {
            input_layernorm: RmsNorm::new(h, norm_cfg)?,
            self_attn: DecoderAttention::new_synthetic(cfg, false)?,
            post_attention_layernorm: RmsNorm::new(h, norm_cfg)?,
            encoder_attn: DecoderAttention::new_synthetic(cfg, true)?,
            final_layernorm: RmsNorm::new(h, norm_cfg)?,
            mlp: SwiGluFeedForward::new_synthetic(
                h as i32,
                cfg.intermediate_size as i32,
                cfg.mlp_bias,
            )?,
        })
    }

    pub fn forward(
        &self,
        x: &MlxArray,
        memory: Option<&MlxArray>,
        encoder_attn_mask: Option<&MlxArray>,
        causal: bool,
        cache: &mut DecoderLayerCache,
    ) -> Result<MlxArray, AsrError> {
        let self_out = self.self_attn.forward_self(
            &self.input_layernorm.forward(x)?,
            &mut cache.self_kv,
            causal,
        )?;
        let x = x.add(&self_out)?;

        let cross_out = self.encoder_attn.forward_cross(
            &self.post_attention_layernorm.forward(&x)?,
            memory,
            encoder_attn_mask,
            &mut cache.cross_kv,
        )?;
        let x = x.add(&cross_out)?;

        let mlp_out = self.mlp.forward(&self.final_layernorm.forward(&x)?)?;
        Ok(x.add(&mlp_out)?)
    }
}

/// 8-layer Cohere ASR v2 Transformer decoder + shared `1280 → 1024` encoder bridge projection.
#[derive(Debug, Clone)]
pub struct CohereDecoder {
    pub embed_tokens: MaybeQuantizedEmbedding,
    pub layers: Vec<DecoderLayer>,
    pub norm: RmsNorm,
    /// Shared encoder-to-decoder bridge projection (`encoder_hidden_size=1280 -> hidden_size=1024`).
    pub proj: MaybeQuantizedLinear,
    /// Optional untied output head when `tie_word_embeddings == false`.
    pub proj_out: Option<MaybeQuantizedLinear>,
    pub tie_word_embeddings: bool,
    pub config: DecoderConfig,
}

impl CohereDecoder {
    pub fn load(
        loader: &SafetensorsLoader,
        cfg: &DecoderConfig,
        tie_word_embeddings: bool,
        prefix: &str,
    ) -> Result<Self, AsrError> {
        let embed_tokens = loader.load_embedding(&format!("{prefix}.embed_tokens"))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(DecoderLayer::load(
                loader,
                cfg,
                &format!("{prefix}.layers.{i}"),
            )?);
        }
        let norm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.norm.weight"))?,
            RmsNormConfig::standard(cfg.rms_norm_eps),
        )?;
        let proj = loader.load_linear(&format!("{prefix}.proj"))?;
        if proj.in_features() != cfg.encoder_hidden_size as i32
            || proj.out_features() != cfg.hidden_size as i32
        {
            return Err(AsrError::Config(format!(
                "decoder.proj shape mismatch: expected {}->{}, got {}->{}",
                cfg.encoder_hidden_size,
                cfg.hidden_size,
                proj.in_features(),
                proj.out_features()
            )));
        }

        let proj_out = if tie_word_embeddings {
            None
        } else {
            Some(loader.load_linear("proj_out")?)
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            proj,
            proj_out,
            tie_word_embeddings,
            config: cfg.clone(),
        })
    }

    pub fn new_synthetic(
        cfg: &DecoderConfig,
        tie_word_embeddings: bool,
    ) -> Result<Self, AsrError> {
        let embed_w = ops::random_normal(
            &[cfg.vocab_size as i32, cfg.hidden_size as i32],
            Dtype::Float32,
            0.0,
            0.02,
            None,
        )?;
        let embed_tokens = MaybeQuantizedEmbedding::Dense(Embedding::from_weight(embed_w));

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            layers.push(DecoderLayer::new_synthetic(cfg)?);
        }
        let norm = RmsNorm::new(cfg.hidden_size, RmsNormConfig::standard(cfg.rms_norm_eps))?;
        let proj = MaybeQuantizedLinear::Dense(Linear::new(
            cfg.encoder_hidden_size as i32,
            cfg.hidden_size as i32,
            false,
        )?);
        let proj_out = if tie_word_embeddings {
            None
        } else {
            Some(MaybeQuantizedLinear::Dense(Linear::new(
                cfg.hidden_size as i32,
                cfg.vocab_size as i32,
                false,
            )?))
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            proj,
            proj_out,
            tie_word_embeddings,
            config: cfg.clone(),
        })
    }

    /// Creates an empty [`DecoderCache`] sized for all decoder layers.
    pub fn make_cache(&self) -> DecoderCache {
        DecoderCache::new(self.layers.len())
    }

    /// Projects encoder output (`[B, T_enc, 1280]`) through the shared `1280 → 1024`
    /// bridge and precomputes/caches Cross-Attention `(K, V)` (`[B, 8, T_enc, 128]`)
    /// once across all decoder layers.
    pub fn project_and_cache_cross_kv(
        &self,
        encoder_hidden: &MlxArray,
        trace: Option<(&TraceRegistry, &AsrGraphNodes)>,
    ) -> Result<(MlxArray, DecoderCache), AsrError> {
        if let Some((reg, nodes)) = trace {
            reg.inc_node(nodes.encoder_proj);
        }
        let memory = self.proj.forward(encoder_hidden)?;
        let mut cache = self.make_cache();
        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            layer_cache.cross_kv = Some(layer.encoder_attn.precompute_cross_kv(&memory)?);
        }
        Ok((memory, cache))
    }

    /// Runs one decoder step (prefill `[B, L]` or single-token `[B, 1]`) and returns
    /// vocabulary logits `[B, L, vocab_size]`.
    pub fn forward_logits(
        &self,
        token_ids: &MlxArray,
        memory: Option<&MlxArray>,
        encoder_attn_mask: Option<&MlxArray>,
        cache: &mut DecoderCache,
        trace: Option<(&TraceRegistry, &AsrGraphNodes)>,
    ) -> Result<MlxArray, AsrError> {
        let mut x = self.embed_tokens.forward(token_ids)?;
        let causal = token_ids.dim(1) > 1;

        for (i, (layer, layer_cache)) in
            self.layers.iter().zip(cache.layers.iter_mut()).enumerate()
        {
            if let Some((reg, nodes)) = trace
                && let Some(&node_id) = nodes.decoder_layers.get(i)
            {
                reg.inc_node(node_id);
            }
            x = layer.forward(&x, memory, encoder_attn_mask, causal, layer_cache)?;
        }

        let hidden = self.norm.forward(&x)?;
        if let Some((reg, nodes)) = trace {
            reg.inc_node(nodes.lm_head);
        }

        if self.tie_word_embeddings {
            Ok(self.embed_tokens.as_linear(&hidden)?)
        } else {
            let head = self.proj_out.as_ref().ok_or_else(|| {
                AsrError::Config("untied decoder missing proj_out head".into())
            })?;
            Ok(head.forward(&hidden)?)
        }
    }
}
