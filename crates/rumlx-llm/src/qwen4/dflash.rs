//! Optional external `Qwen4-35B-A3B-DFlash2` block-diffusion draft model support.
//!
//! Automatically discovered under `<model_dir>/Qwen4-35B-A3B-DFlash2/` when
//! `effective_params["dflash_enabled"] == true`. Shares target `embed_tokens` and `lm_head`
//! and consumes target hidden states from `dflash_config.target_layer_ids` (`[19, 23, 27, 31, 35]`).

use std::path::Path;

use rumlx_mlx::{
    KvCache, MaybeQuantizedLinear, MlxArray, MlxError, RmsNorm, RmsNormConfig, SafetensorsLoader,
    fast, ops,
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
        let kv_in = ops::concatenate(&[target_ctx, &normed], 1)?;
        let kv_new_len = kv_in.dim(1);

        let q = self
            .q_proj
            .forward(&normed)?
            .reshape(&[B, L, self.n_heads, self.head_dim])?;
        let k = self
            .k_proj
            .forward(&kv_in)?
            .reshape(&[B, kv_new_len, self.n_kv_heads, self.head_dim])?;
        let v = self
            .v_proj
            .forward(&kv_in)?
            .reshape(&[B, kv_new_len, self.n_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let offset = cache.offset as i32;
        let q = self.q_norm.forward(&q)?.transpose_axes(&[0, 2, 1, 3])?;
        let k = self.k_norm.forward(&k)?.transpose_axes(&[0, 2, 1, 3])?;
        let q = fast::rope(
            &q,
            self.head_dim,
            false,
            Some(self.rope_theta),
            1.0,
            offset + target_ctx.dim(1),
            None,
        )?;
        let k = fast::rope(
            &k,
            self.head_dim,
            false,
            Some(self.rope_theta),
            1.0,
            offset,
            None,
        )?;

        let (keys, values) = cache.update_and_fetch(&k, &v)?;
        let attn = fast::scaled_dot_product_attention(&q, &keys, &values, self.scale, "", None, None)?;
        let attn_flat = attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[B, L, self.n_heads * self.head_dim])?;
        let h = x.add(&self.o_proj.forward(&attn_flat)?)?;

        let n2 = self.post_attention_layernorm.forward(&h)?;
        let mlp_h = ops::silu(&self.gate_proj.forward(&n2)?)?.mul(&self.up_proj.forward(&n2)?)?;
        h.add(&self.down_proj.forward(&mlp_h)?)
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
        let hidden_norm = RmsNorm::from_weight(loader.load_tensor("hidden_norm.weight")?, norm_cfg)?;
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
        (0..self.layers.len()).map(|_| KvCache::new()).collect()
    }

    /// Projects concatenated multi-layer target hidden states (`[B, S, 5 * 2048]`) and runs
    /// the 5 DFlash2 layers on `noise_embeddings` (`[B, block_size, 2048]`), returning
    /// final hidden states `[B, block_size, 2048]` ready for shared `lm_head`.
    pub fn forward_block(
        &self,
        concat_target_hiddens: &MlxArray,
        noise_embeddings: &MlxArray,
        cache: &mut [KvCache],
    ) -> Result<MlxArray, MlxError> {
        let ctx = self
            .hidden_norm
            .forward(&self.fc.forward(concat_target_hiddens)?)?;
        let mut h = noise_embeddings.clone();
        for (layer, c) in self.layers.iter().zip(cache.iter_mut()) {
            h = layer.forward(&h, &ctx, c)?;
        }
        self.norm.forward(&h)
    }
}
