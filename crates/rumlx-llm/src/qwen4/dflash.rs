//! Optional external `Qwen4-35B-A3B-DFlash2` block-diffusion draft model support (P1-8).
//!
//! Automatically discovered under `<model_dir>/Qwen4-35B-A3B-DFlash2/` when
//! `effective_params["dflash_enabled"] == true`. Shares target `embed_tokens` and `lm_head`
//! and consumes target hidden states from `dflash_config.target_layer_ids` (`[19, 23, 27, 31, 35]`).

use std::path::Path;

use rumlx_mlx::{
    KvCache, Linear, MaybeQuantizedLinear, MlxArray, MlxError, RmsNorm, RmsNormConfig,
    SafetensorsLoader, fast, fused_swiglu, ops,
};

use crate::config::DFlash2Config;

#[derive(Debug, Clone)]
struct DFlash2Layer {
    input_layernorm: RmsNorm,
    q_proj: MaybeQuantizedLinear,
    k_proj: MaybeQuantizedLinear,
    v_proj: MaybeQuantizedLinear,
    o_proj: MaybeQuantizedLinear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    gate_proj: MaybeQuantizedLinear,
    up_proj: MaybeQuantizedLinear,
    down_proj: MaybeQuantizedLinear,
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    rope_theta: f32,
    scale: f32,
}

impl DFlash2Layer {
    fn new_dense(cfg: &DFlash2Config) -> Result<Self, MlxError> {
        let norm_cfg = RmsNormConfig::standard(cfg.rms_norm_eps);
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        Ok(Self {
            input_layernorm: RmsNorm::new(h as usize, norm_cfg)?,
            q_proj: MaybeQuantizedLinear::Dense(Linear::new(h, q_dim, false)?),
            k_proj: MaybeQuantizedLinear::Dense(Linear::new(h, kv_dim, false)?),
            v_proj: MaybeQuantizedLinear::Dense(Linear::new(h, kv_dim, false)?),
            o_proj: MaybeQuantizedLinear::Dense(Linear::new(q_dim, h, false)?),
            q_norm: RmsNorm::new(cfg.head_dim as usize, norm_cfg)?,
            k_norm: RmsNorm::new(cfg.head_dim as usize, norm_cfg)?,
            post_attention_layernorm: RmsNorm::new(h as usize, norm_cfg)?,
            gate_proj: MaybeQuantizedLinear::Dense(Linear::new(h, cfg.intermediate_size, false)?),
            up_proj: MaybeQuantizedLinear::Dense(Linear::new(h, cfg.intermediate_size, false)?),
            down_proj: MaybeQuantizedLinear::Dense(Linear::new(cfg.intermediate_size, h, false)?),
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rope_theta: cfg.rope_theta,
            scale: (cfg.head_dim as f32).sqrt().recip(),
        })
    }

    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        cfg: &DFlash2Config,
    ) -> Result<Self, MlxError> {
        let norm_cfg = RmsNormConfig::standard(cfg.rms_norm_eps);
        Ok(Self {
            input_layernorm: RmsNorm::from_weight(
                loader.load_tensor(&format!("{prefix}.input_layernorm.weight"))?,
                norm_cfg,
            )?,
            q_proj: loader.load_linear(&format!("{prefix}.self_attn.q_proj"))?,
            k_proj: loader.load_linear(&format!("{prefix}.self_attn.k_proj"))?,
            v_proj: loader.load_linear(&format!("{prefix}.self_attn.v_proj"))?,
            o_proj: loader.load_linear(&format!("{prefix}.self_attn.o_proj"))?,
            q_norm: RmsNorm::from_weight(
                loader.load_tensor(&format!("{prefix}.self_attn.q_norm.weight"))?,
                norm_cfg,
            )?,
            k_norm: RmsNorm::from_weight(
                loader.load_tensor(&format!("{prefix}.self_attn.k_norm.weight"))?,
                norm_cfg,
            )?,
            post_attention_layernorm: RmsNorm::from_weight(
                loader.load_tensor(&format!("{prefix}.post_attention_layernorm.weight"))?,
                norm_cfg,
            )?,
            gate_proj: loader.load_linear(&format!("{prefix}.mlp.gate_proj"))?,
            up_proj: loader.load_linear(&format!("{prefix}.mlp.up_proj"))?,
            down_proj: loader.load_linear(&format!("{prefix}.mlp.down_proj"))?,
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rope_theta: cfg.rope_theta,
            scale: (cfg.head_dim as f32).sqrt().recip(),
        })
    }

    #[allow(non_snake_case)]
    fn forward(
        &self,
        x: &MlxArray,
        target_ctx: &MlxArray,
        cache: &mut KvCache,
    ) -> Result<MlxArray, MlxError> {
        let (B, L) = (x.dim(0), x.dim(1));
        let normed = self.input_layernorm.forward(x)?;
        let ctx_len = target_ctx.dim(1);

        // Append only committed `target_ctx` into persistent KV cache; `normed` noise queries
        // attend to `[cached_target_ctx, normed]` without polluting persistent KV with mask noise!
        let offset = cache.offset as i32;
        let (k_ctx_all, v_ctx_all) = if ctx_len > 0 {
            let k_ctx = self
                .k_proj
                .forward(target_ctx)?
                .reshape(&[B, ctx_len, self.n_kv_heads, self.head_dim])?;
            let v_ctx = self
                .v_proj
                .forward(target_ctx)?
                .reshape(&[B, ctx_len, self.n_kv_heads, self.head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let k_ctx = self.k_norm.forward(&k_ctx)?.transpose_axes(&[0, 2, 1, 3])?;
            let k_ctx = fast::rope(
                &k_ctx,
                self.head_dim,
                false,
                Some(self.rope_theta),
                1.0,
                offset,
                None,
            )?;
            cache.update_and_fetch(&k_ctx, &v_ctx)?
        } else {
            match cache.fetch()? {
                Some(kv) => kv,
                None => (
                    MlxArray::zeros(&[B, self.n_kv_heads, 0, self.head_dim], x.dtype())?,
                    MlxArray::zeros(&[B, self.n_kv_heads, 0, self.head_dim], x.dtype())?,
                ),
            }
        };

        let noise_offset = cache.offset as i32;
        let q = self
            .q_proj
            .forward(&normed)?
            .reshape(&[B, L, self.n_heads, self.head_dim])?;
        let k_noise = self
            .k_proj
            .forward(&normed)?
            .reshape(&[B, L, self.n_kv_heads, self.head_dim])?;
        let v_noise = self
            .v_proj
            .forward(&normed)?
            .reshape(&[B, L, self.n_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let q = self.q_norm.forward(&q)?.transpose_axes(&[0, 2, 1, 3])?;
        let k_noise = self.k_norm.forward(&k_noise)?.transpose_axes(&[0, 2, 1, 3])?;
        let q = fast::rope(
            &q,
            self.head_dim,
            false,
            Some(self.rope_theta),
            1.0,
            noise_offset,
            None,
        )?;
        let k_noise = fast::rope(
            &k_noise,
            self.head_dim,
            false,
            Some(self.rope_theta),
            1.0,
            noise_offset,
            None,
        )?;

        let (keys, values) = if k_ctx_all.dim(2) > 0 {
            (
                ops::concatenate(&[&k_ctx_all, &k_noise], 2)?,
                ops::concatenate(&[&v_ctx_all, &v_noise], 2)?,
            )
        } else {
            (k_noise, v_noise)
        };

        let attn =
            fast::scaled_dot_product_attention(&q, &keys, &values, self.scale, "", None, None)?;
        let attn_flat = attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[B, L, self.n_heads * self.head_dim])?;
        let h = x.add(&self.o_proj.forward(&attn_flat)?)?;

        let n2 = self.post_attention_layernorm.forward(&h)?;
        let gate = self.gate_proj.forward(&n2)?;
        let up = self.up_proj.forward(&n2)?;
        let mlp_h = fused_swiglu(&gate, &up)?;
        h.add(&self.down_proj.forward(&mlp_h)?)
    }
}

/// Zero-sync dynamic draft window controller for DFlash2 parallel block drafting (P1-8).
#[derive(Debug, Clone)]
pub struct DFlashConfidenceSizer {
    max_block: usize,
    cur_block: usize,
    ema_accept_ratio: f64,
}

impl DFlashConfidenceSizer {
    pub fn new(max_block: usize) -> Self {
        let max_b = max_block.clamp(2, 15);
        Self {
            max_block: max_b,
            cur_block: max_b.min(7),
            ema_accept_ratio: 0.5,
        }
    }

    pub fn current_draft_len(&self, limit: usize) -> usize {
        self.cur_block.min(self.max_block).min(limit).max(1)
    }

    pub fn observe(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let ratio = (accepted as f64) / (drafted as f64);
        self.ema_accept_ratio = 0.8 * self.ema_accept_ratio + 0.2 * ratio;
        if self.ema_accept_ratio > 0.72 && self.cur_block < self.max_block {
            self.cur_block = (self.cur_block + 2).min(self.max_block);
        } else if self.ema_accept_ratio < 0.28 && self.cur_block > 2 {
            self.cur_block = (self.cur_block - 1).max(2);
        }
    }
}

/// Optional external 5-layer DFlash2 draft model (`Qwen4-35B-A3B-DFlash2`).
#[derive(Debug, Clone)]
pub struct DFlash2DraftModel {
    pub config: DFlash2Config,
    pub target_layer_ids: Vec<usize>,
    pub mask_token_id: u32,
    fc: MaybeQuantizedLinear,
    hidden_norm: RmsNorm,
    layers: Vec<DFlash2Layer>,
    norm: RmsNorm,
}

impl DFlash2DraftModel {
    /// Builds a tiny synthetic dense DFlash2 model for unit and integration tests.
    pub fn new_synthetic(config: DFlash2Config) -> Result<Self, MlxError> {
        let target_layer_ids = config.target_layer_ids();
        let in_dim = (target_layer_ids.len().max(1) as i32) * config.hidden_size;
        let norm_cfg = RmsNormConfig::standard(config.rms_norm_eps);
        let fc = MaybeQuantizedLinear::Dense(Linear::new(in_dim, config.hidden_size, false)?);
        let hidden_norm = RmsNorm::new(config.hidden_size as usize, norm_cfg)?;
        let norm = RmsNorm::new(config.hidden_size as usize, norm_cfg)?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            layers.push(DFlash2Layer::new_dense(&config)?);
        }
        let mask_token_id = config.mask_token_id();
        Ok(Self {
            config,
            target_layer_ids,
            mask_token_id,
            fc,
            hidden_norm,
            layers,
            norm,
        })
    }

    /// Attempts to load `<model_dir>/Qwen4-35B-A3B-DFlash2` if present.
    pub fn load_if_present(model_dir: &Path) -> Result<Option<Self>, MlxError> {
        let df_dir = model_dir.join("Qwen4-35B-A3B-DFlash2");
        if !df_dir.join("config.json").is_file() || !df_dir.join("model.safetensors").is_file() {
            return Ok(None);
        }
        let config = DFlash2Config::from_dir(&df_dir)
            .map_err(|e| MlxError::InvalidArg(format!("failed to parse DFlash2 config: {e}")))?;
        let loader = SafetensorsLoader::open(&df_dir)?;
        let norm_cfg = RmsNormConfig::standard(config.rms_norm_eps);

        let fc = loader.load_linear("fc")?;
        let hidden_norm =
            RmsNorm::from_weight(loader.load_tensor("hidden_norm.weight")?, norm_cfg)?;
        let norm = RmsNorm::from_weight(loader.load_tensor("norm.weight")?, norm_cfg)?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(DFlash2Layer::load(&loader, &format!("layers.{i}"), &config)?);
        }

        let target_layer_ids = config.target_layer_ids();
        let mask_token_id = config.mask_token_id();
        Ok(Some(Self {
            config,
            target_layer_ids,
            mask_token_id,
            fc,
            hidden_norm,
            layers,
            norm,
        }))
    }

    pub fn make_cache(&self) -> Vec<KvCache> {
        (0..self.layers.len())
            .map(|_| KvCache::new().with_geometric_growth(true))
            .collect()
    }

    pub fn block_size(&self) -> usize {
        self.config
            .dflash_config
            .as_ref()
            .map(|c| c.block_size)
            .unwrap_or(self.config.block_size)
            .max(2)
    }

    /// Projects concatenated multi-layer target hidden states (`[B, S, K * H]`) and runs
    /// the DFlash2 layers on `noise_embeddings` (`[B, block_size, H]`), returning
    /// final hidden states `[B, block_size, H]` ready for shared `lm_head`.
    pub fn forward_block(
        &self,
        concat_target_hiddens: &MlxArray,
        noise_embeddings: &MlxArray,
        cache: &mut [KvCache],
    ) -> Result<MlxArray, MlxError> {
        let ctx = if concat_target_hiddens.dim(1) > 0 {
            self.hidden_norm
                .forward(&self.fc.forward(concat_target_hiddens)?)?
        } else {
            MlxArray::zeros(
                &[
                    concat_target_hiddens.dim(0),
                    0,
                    self.config.hidden_size,
                ],
                noise_embeddings.dtype(),
            )?
        };
        let mut h = noise_embeddings.clone();
        for (layer, c) in self.layers.iter().zip(cache.iter_mut()) {
            h = layer.forward(&h, &ctx, c)?;
        }
        self.norm.forward(&h)
    }
}
