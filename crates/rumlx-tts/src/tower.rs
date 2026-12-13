//! Fish Audio Drama 3 13-layer stateful temporal Codebook Tower
//! (`4` `shared_enrichment` layers + `9` `residual` layers), aligned with
//! `3rd/mlx-audio/mlx_audio/tts/models/fish_drama3/tower.py`.
//!
//! Each of the 13 layers maintains its own cross-frame ladder-growth [`KvCache`] and temporal RoPE offset.
//! All tower norms use pre-shifted F32 `RmsNormConfig::fish_drama3_f32(norm_eps)`.
//! Feed-forward `w1`/`w3` projections are fused at load time via `concat_out_features` and activated
//! via `fused_swiglu`; residual + RMSNorm boundaries use `fused_residual_rmsnorm_preshifted`.

use rumlx_core::TraceRegistry;
use rumlx_mlx::kernels::fused_swiglu;
use rumlx_mlx::nn::{
    Embedding, KvCache, Linear, MaybeQuantizedEmbedding, MaybeQuantizedLinear, RmsNorm,
    RmsNormConfig,
};
use rumlx_mlx::{Dtype, MlxArray, MlxError, SafetensorsLoader, eval, fast, ops};

use crate::config::TowerConfig;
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

/// Gated GQA attention inside a tower block.
///
/// `wqkv` rows are laid out as `[all Q | all gates | K | V]`, with Float32 traditional RoPE.
#[derive(Debug, Clone)]
pub struct TowerAttention {
    pub n_head: i32,
    pub n_kv: i32,
    pub head_dim: i32,
    pub q_width: i32,
    pub kv_width: i32,
    pub rotary_dims: i32,
    pub rope_base: f32,
    pub scale: f32,
    pub wqkv: MaybeQuantizedLinear,
    pub wo: MaybeQuantizedLinear,
    pub q_norm: RmsNorm,
    pub k_norm: RmsNorm,
}

impl TowerAttention {
    pub fn new_synthetic(cfg: &TowerConfig) -> Result<Self, MlxError> {
        let norm_cfg = RmsNormConfig::fish_drama3_f32(cfg.norm_eps);
        let q_width = cfg.n_head * cfg.head_dim;
        let kv_width = cfg.n_local_heads * cfg.head_dim;
        Ok(Self {
            n_head: cfg.n_head,
            n_kv: cfg.n_local_heads,
            head_dim: cfg.head_dim,
            q_width,
            kv_width,
            rotary_dims: cfg.rotary_dims(),
            rope_base: cfg.rope_base,
            scale: (cfg.head_dim as f32).powf(-0.5),
            wqkv: MaybeQuantizedLinear::Dense(Linear::new(
                cfg.dim,
                2 * q_width + 2 * kv_width,
                false,
            )?),
            wo: MaybeQuantizedLinear::Dense(Linear::new(q_width, cfg.dim, false)?),
            q_norm: RmsNorm::new(cfg.head_dim as usize, norm_cfg)?,
            k_norm: RmsNorm::new(cfg.head_dim as usize, norm_cfg)?,
        })
    }

    pub fn load(
        cfg: &TowerConfig,
        loader: &SafetensorsLoader,
        prefix: &str,
    ) -> Result<Self, MlxError> {
        let norm_cfg = RmsNormConfig::fish_drama3_f32(cfg.norm_eps);
        let q_width = cfg.n_head * cfg.head_dim;
        let kv_width = cfg.n_local_heads * cfg.head_dim;
        let wqkv = loader.load_linear(&format!("{prefix}.wqkv"))?;
        let wo = loader.load_linear(&format!("{prefix}.wo"))?;
        let q_norm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.q_norm.weight"))?,
            norm_cfg,
        )?;
        let k_norm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.k_norm.weight"))?,
            norm_cfg,
        )?;
        Ok(Self {
            n_head: cfg.n_head,
            n_kv: cfg.n_local_heads,
            head_dim: cfg.head_dim,
            q_width,
            kv_width,
            rotary_dims: cfg.rotary_dims(),
            rope_base: cfg.rope_base,
            scale: (cfg.head_dim as f32).powf(-0.5),
            wqkv,
            wo,
            q_norm,
            k_norm,
        })
    }

    fn apply_rope_f32(&self, x: &MlxArray, offset: i32) -> Result<MlxArray, MlxError> {
        let orig_dtype = x.dtype();
        let x_f32 = if orig_dtype == Dtype::Float32 {
            x.clone()
        } else {
            x.astype(Dtype::Float32)?
        };
        let rotated = fast::rope(
            &x_f32,
            self.rotary_dims,
            true, // traditional=True in tower.py:43
            Some(self.rope_base),
            1.0,
            offset,
            None,
        )?;
        if orig_dtype == Dtype::Float32 {
            Ok(rotated)
        } else {
            rotated.astype(orig_dtype)
        }
    }

    #[allow(non_snake_case)]
    pub fn forward(&self, x: &MlxArray, cache: &mut KvCache) -> Result<MlxArray, MlxError> {
        let shape = x.shape();
        if shape.len() != 3 {
            return Err(MlxError::ShapeMismatch(format!(
                "TowerAttention expects [B, T, D], got {shape:?}"
            )));
        }
        let (B, T) = (shape[0], shape[1]);

        let qkv = self.wqkv.forward(x)?;
        let splits = [
            self.q_width,
            2 * self.q_width,
            2 * self.q_width + self.kv_width,
        ];
        let mut parts = ops::split_sections(&qkv, &splits, -1)?;
        let v = parts.pop().unwrap();
        let k = parts.pop().unwrap();
        let gate = parts.pop().unwrap();
        let q = parts.pop().unwrap();

        let q = self
            .q_norm
            .forward(&q.reshape(&[B, T, self.n_head, self.head_dim])?)?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k = self
            .k_norm
            .forward(&k.reshape(&[B, T, self.n_kv, self.head_dim])?)?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = v
            .reshape(&[B, T, self.n_kv, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let offset = cache.offset as i32;
        let q = self.apply_rope_f32(&q, offset)?;
        let k = self.apply_rope_f32(&k, offset)?;
        let (k, v) = cache.update_and_fetch(&k, &v)?;

        let mask_mode = if T > 1 { "causal" } else { "" };
        let out =
            fast::scaled_dot_product_attention(&q, &k, &v, self.scale, mask_mode, None, None)?;
        let out = out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[B, T, self.q_width])?;
        let gated = compiled_attn_sigmoid_gate(&out, &gate)?;
        self.wo.forward(&gated)
    }
}

/// Fused or split gate/up projection storage for [`TowerMlp`].
#[derive(Debug, Clone)]
pub enum TowerGateUpProj {
    Fused(MaybeQuantizedLinear),
    Split {
        w1: MaybeQuantizedLinear,
        w3: MaybeQuantizedLinear,
    },
}

/// SwiGLU feed-forward block (`w2(fused_swiglu(w1(x), w3(x)))`) inside a [`TowerBlock`].
#[derive(Debug, Clone)]
pub struct TowerMlp {
    pub w13: TowerGateUpProj,
    pub w2: MaybeQuantizedLinear,
}

impl TowerMlp {
    pub fn from_split_parts(
        w1: MaybeQuantizedLinear,
        w2: MaybeQuantizedLinear,
        w3: MaybeQuantizedLinear,
    ) -> Self {
        Self {
            w13: TowerGateUpProj::Split { w1, w3 },
            w2,
        }
    }

    pub fn is_gate_up_fused(&self) -> bool {
        matches!(self.w13, TowerGateUpProj::Fused(_))
    }

    /// Merges `w1` and `w3` along `axis=0` via `concat_out_features` and evaluates the fused
    /// tensor immediately so separate copies can be freed.
    pub fn fuse_gate_up(&mut self) -> Result<bool, MlxError> {
        if self.is_gate_up_fused() {
            return Ok(true);
        }
        let TowerGateUpProj::Split { w1, w3 } = &self.w13 else {
            return Ok(true);
        };
        match MaybeQuantizedLinear::concat_out_features(&[w1, w3]) {
            Ok(fused) => {
                eval_linear_weights(&fused)?;
                self.w13 = TowerGateUpProj::Fused(fused);
                Ok(true)
            }
            Err(_) => Ok(false),
        }
    }

    pub fn new_synthetic(cfg: &TowerConfig) -> Result<Self, MlxError> {
        let mut mlp = Self::from_split_parts(
            MaybeQuantizedLinear::Dense(Linear::new(cfg.dim, cfg.intermediate_size, false)?),
            MaybeQuantizedLinear::Dense(Linear::new(cfg.intermediate_size, cfg.dim, false)?),
            MaybeQuantizedLinear::Dense(Linear::new(cfg.dim, cfg.intermediate_size, false)?),
        );
        let _ = mlp.fuse_gate_up()?;
        Ok(mlp)
    }

    pub fn load(loader: &SafetensorsLoader, prefix: &str) -> Result<Self, MlxError> {
        let w1 = loader.load_linear(&format!("{prefix}.w1"))?;
        let w2 = loader.load_linear(&format!("{prefix}.w2"))?;
        let w3 = loader.load_linear(&format!("{prefix}.w3"))?;
        let mut mlp = Self::from_split_parts(w1, w2, w3);
        let _ = mlp.fuse_gate_up()?;
        Ok(mlp)
    }

    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let h = match &self.w13 {
            TowerGateUpProj::Fused(w13) => {
                let gu = w13.forward(x)?;
                let mut parts = ops::split(&gu, 2, -1)?;
                let up = parts.pop().unwrap();
                let gate = parts.pop().unwrap();
                fused_swiglu(&gate, &up)?
            }
            TowerGateUpProj::Split { w1, w3 } => {
                let gate = w1.forward(x)?;
                let up = w3.forward(x)?;
                fused_swiglu(&gate, &up)?
            }
        };
        self.w2.forward(&h)
    }
}

/// Single pre-norm transformer block inside a [`TowerLayer`].
#[derive(Debug, Clone)]
pub struct TowerBlock {
    pub attention: TowerAttention,
    pub attention_norm: RmsNorm,
    pub ffn_norm: RmsNorm,
    pub feed_forward: TowerMlp,
}

impl TowerBlock {
    pub fn new_synthetic(cfg: &TowerConfig) -> Result<Self, MlxError> {
        let norm_cfg = RmsNormConfig::fish_drama3_f32(cfg.norm_eps);
        Ok(Self {
            attention: TowerAttention::new_synthetic(cfg)?,
            attention_norm: RmsNorm::new(cfg.dim as usize, norm_cfg)?,
            ffn_norm: RmsNorm::new(cfg.dim as usize, norm_cfg)?,
            feed_forward: TowerMlp::new_synthetic(cfg)?,
        })
    }

    pub fn load(
        cfg: &TowerConfig,
        loader: &SafetensorsLoader,
        prefix: &str,
    ) -> Result<Self, MlxError> {
        let norm_cfg = RmsNormConfig::fish_drama3_f32(cfg.norm_eps);
        Ok(Self {
            attention: TowerAttention::load(cfg, loader, &format!("{prefix}.attention"))?,
            attention_norm: RmsNorm::from_weight(
                loader.load_tensor(&format!("{prefix}.attention_norm.weight"))?,
                norm_cfg,
            )?,
            ffn_norm: RmsNorm::from_weight(
                loader.load_tensor(&format!("{prefix}.ffn_norm.weight"))?,
                norm_cfg,
            )?,
            feed_forward: TowerMlp::load(loader, &format!("{prefix}.feed_forward"))?,
        })
    }

    fn forward_split_residual(
        &self,
        x: &MlxArray,
        cache: &mut KvCache,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let attn_out = self.attention.forward(&self.attention_norm.forward(x)?, cache)?;
        let (ffn_in, h) = fused_residual_rmsnorm_preshifted(x, &attn_out, &self.ffn_norm)?;
        let ffn_out = self.feed_forward.forward(&ffn_in)?;
        Ok((h, ffn_out))
    }

    pub fn forward(&self, x: &MlxArray, cache: &mut KvCache) -> Result<MlxArray, MlxError> {
        let (h, ffn_out) = self.forward_split_residual(x, cache)?;
        h.add(&ffn_out)
    }
}

/// One stateful layer of the 13-layer Codebook Tower (shared enrichment or residual).
#[derive(Debug, Clone)]
pub struct TowerLayer {
    pub enrichment: bool,
    pub embedding: MaybeQuantizedEmbedding,
    pub enorm: RmsNorm,
    pub hnorm: RmsNorm,
    pub eh_proj: MaybeQuantizedLinear,
    pub transformer_layer: TowerBlock,
    pub final_layernorm: RmsNorm,
    pub vocab_size: i32,
}

impl TowerLayer {
    pub fn new_synthetic(cfg: &TowerConfig, enrichment: bool) -> Result<Self, MlxError> {
        let norm_cfg = RmsNormConfig::fish_drama3_f32(cfg.norm_eps);
        let scale = (1.0 / (cfg.dim.max(1) as f32)).sqrt();
        let emb_w = ops::random_normal(&[cfg.vocab_size, cfg.dim], Dtype::Float32, 0.0, scale, None)?;
        Ok(Self {
            enrichment,
            embedding: MaybeQuantizedEmbedding::Dense(Embedding::from_weight(emb_w)),
            enorm: RmsNorm::new(cfg.dim as usize, norm_cfg)?,
            hnorm: RmsNorm::new(cfg.dim as usize, norm_cfg)?,
            eh_proj: MaybeQuantizedLinear::Dense(Linear::new(2 * cfg.dim, cfg.dim, false)?),
            transformer_layer: TowerBlock::new_synthetic(cfg)?,
            final_layernorm: RmsNorm::new(cfg.dim as usize, norm_cfg)?,
            vocab_size: cfg.vocab_size,
        })
    }

    pub fn load(
        cfg: &TowerConfig,
        loader: &SafetensorsLoader,
        prefix: &str,
        enrichment: bool,
    ) -> Result<Self, MlxError> {
        let norm_cfg = RmsNormConfig::fish_drama3_f32(cfg.norm_eps);
        let emb_key = if enrichment {
            format!("{prefix}.semantic_embedding")
        } else {
            format!("{prefix}.codebook_embedding")
        };
        let embedding = loader.load_embedding(&emb_key)?;
        let enorm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.enorm.weight"))?,
            norm_cfg,
        )?;
        let hnorm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.hnorm.weight"))?,
            norm_cfg,
        )?;
        let eh_proj = loader.load_linear(&format!("{prefix}.eh_proj"))?;
        let transformer_layer =
            TowerBlock::load(cfg, loader, &format!("{prefix}.transformer_layer"))?;
        let final_layernorm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.final_layernorm.weight"))?,
            norm_cfg,
        )?;
        Ok(Self {
            enrichment,
            embedding,
            enorm,
            hnorm,
            eh_proj,
            transformer_layer,
            final_layernorm,
            vocab_size: cfg.vocab_size,
        })
    }

    pub fn forward(
        &self,
        hidden: &MlxArray,
        codes: &MlxArray,
        semantic: &MlxArray,
        cache: &mut KvCache,
        extra: Option<&MlxArray>,
    ) -> Result<MlxArray, MlxError> {
        let zero = MlxArray::from_i32(0);
        let max_id = MlxArray::from_i32(self.vocab_size - 1);
        let clipped = ops::clip(codes, Some(&zero), Some(&max_id))?;
        let mut e = self.embedding.forward(&clipped)?;
        let sem_mask = semantic.expand_dims(-1)?;
        let zeros_e = ops::zeros_like(&e)?;
        e = ops::where_cond(&sem_mask, &e, &zeros_e)?;
        if let Some(ext) = extra {
            let ext_cast = if ext.dtype() == e.dtype() {
                ext.clone()
            } else {
                ext.astype(e.dtype())?
            };
            e = e.add(&ext_cast)?;
        }
        let e_normed = self.enorm.forward(&e)?;
        let h_normed = self.hnorm.forward(hidden)?;
        let cat = ops::concatenate(&[&e_normed, &h_normed], -1)?;
        let mixed = self.eh_proj.forward(&cat)?;
        let (h, ffn_out) = self.transformer_layer.forward_split_residual(&mixed, cache)?;
        let (out, _) = fused_residual_rmsnorm_preshifted(&h, &ffn_out, &self.final_layernorm)?;
        if out.dtype() == mixed.dtype() {
            Ok(out)
        } else {
            out.astype(mixed.dtype())
        }
    }
}

/// Complete 13-layer temporal Codebook Tower (`4 shared_enrichment` + `9 residual`).
#[derive(Debug, Clone)]
pub struct CodebookTower {
    pub config: TowerConfig,
    pub semantic_begin: i32,
    pub semantic_end: i32,
    pub codebook_embeddings: MaybeQuantizedEmbedding,
    pub shared_layers: Vec<TowerLayer>,
    pub residual_layers: Vec<TowerLayer>,
    pub codebook_heads: Vec<MaybeQuantizedLinear>,
}

impl CodebookTower {
    pub fn new_synthetic(
        config: TowerConfig,
        semantic_begin: i32,
        semantic_end: i32,
    ) -> Result<Self, MlxError> {
        let scale = (1.0 / (config.dim.max(1) as f32)).sqrt();
        let cb_rows = config.vocab_size * (config.num_codebooks as i32);
        let cb_w = ops::random_normal(&[cb_rows, config.dim], Dtype::Float32, 0.0, scale, None)?;
        let codebook_embeddings = MaybeQuantizedEmbedding::Dense(Embedding::from_weight(cb_w));

        let mut shared_layers = Vec::with_capacity(config.shared_enrichment_layers);
        for _ in 0..config.shared_enrichment_layers {
            shared_layers.push(TowerLayer::new_synthetic(&config, true)?);
        }
        let n_res = config.num_codebooks.saturating_sub(1);
        let mut residual_layers = Vec::with_capacity(n_res);
        let mut codebook_heads = Vec::with_capacity(n_res);
        for _ in 0..n_res {
            residual_layers.push(TowerLayer::new_synthetic(&config, false)?);
            codebook_heads.push(MaybeQuantizedLinear::Dense(Linear::new(
                config.dim,
                config.vocab_size,
                false,
            )?));
        }

        Ok(Self {
            config,
            semantic_begin,
            semantic_end,
            codebook_embeddings,
            shared_layers,
            residual_layers,
            codebook_heads,
        })
    }

    pub fn load(
        config: TowerConfig,
        semantic_begin: i32,
        semantic_end: i32,
        loader: &SafetensorsLoader,
    ) -> Result<Self, MlxError> {
        let codebook_embeddings = loader.load_embedding("tower.codebook_embeddings")?;

        let mut shared_layers = Vec::with_capacity(config.shared_enrichment_layers);
        for i in 0..config.shared_enrichment_layers {
            shared_layers.push(TowerLayer::load(
                &config,
                loader,
                &format!("tower.shared_layers.{i}"),
                true,
            )?);
        }

        let n_res = config.num_codebooks.saturating_sub(1);
        let mut residual_layers = Vec::with_capacity(n_res);
        let mut codebook_heads = Vec::with_capacity(n_res);
        for i in 0..n_res {
            residual_layers.push(TowerLayer::load(
                &config,
                loader,
                &format!("tower.residual_layers.{i}"),
                false,
            )?);
            codebook_heads.push(loader.load_linear(&format!("tower.codebook_heads.{i}"))?);
        }

        Ok(Self {
            config,
            semantic_begin,
            semantic_end,
            codebook_embeddings,
            shared_layers,
            residual_layers,
            codebook_heads,
        })
    }

    /// Total number of stateful tower layers (`13`).
    pub fn num_layers(&self) -> usize {
        self.shared_layers.len() + self.residual_layers.len()
    }

    /// Allocates 13 fresh cross-frame ladder-growth [`KvCache`]s (4 shared enrichment + 9 residual).
    pub fn make_cache(&self) -> Vec<KvCache> {
        (0..self.num_layers())
            .map(|_| KvCache::new().with_geometric_growth(true))
            .collect()
    }

    /// Pre-allocates backing KV buffers for all 13 tower layers to hold at least `min_capacity` tokens.
    pub fn reserve_cache_capacity(
        &self,
        caches: &mut [KvCache],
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
                self.config.n_local_heads,
                self.config.head_dim,
                self.config.head_dim,
                dtype,
            )?;
        }
        Ok(())
    }

    /// Returns a Bool mask of tokens falling within `[semantic_begin, semantic_end]`.
    pub fn is_semantic(&self, tokens: &MlxArray) -> Result<MlxArray, MlxError> {
        let ge = ops::greater_equal(tokens, &MlxArray::from_i32(self.semantic_begin))?;
        let le = ops::less_equal(tokens, &MlxArray::from_i32(self.semantic_end))?;
        ops::logical_and(&ge, &le)
    }

    /// Sum of codebook embeddings `first..end` for frames `[B, T, 1 + num_codebooks]`.
    pub fn embedding_sum(
        &self,
        frames: &MlxArray,
        first: usize,
        end: usize,
    ) -> Result<MlxArray, MlxError> {
        let slice = frames.slice_axis(-1, (1 + first) as i32, (1 + end) as i32)?;
        let offsets = MlxArray::arange(first as f64, end as f64, 1.0, Dtype::Int32)?
            .mul(&MlxArray::from_i32(self.config.vocab_size))?;
        let rows = slice.add(&offsets)?;
        let emb = self.codebook_embeddings.forward(&rows)?; // [B, T, end-first, dim]
        emb.sum_axis(-2, false)
    }

    /// Mixes the first `vq_backbone_codebooks` residual codebook embeddings into text embeddings
    /// on semantic rows, preserving text embeddings unchanged on text rows.
    pub fn embed_backbone(&self, frames: &MlxArray, text: &MlxArray) -> Result<MlxArray, MlxError> {
        let count = self.config.vq_backbone_codebooks;
        let scale = ((1 + count) as f32).powf(-0.5);
        let cb_sum = self.embedding_sum(frames, 1, 1 + count)?;
        let scale_arr = MlxArray::from_f32(scale).astype(text.dtype())?;
        let cb_cast = if cb_sum.dtype() == text.dtype() {
            cb_sum
        } else {
            cb_sum.astype(text.dtype())?
        };
        let mixed = text.add(&cb_cast)?.mul(&scale_arr)?;
        let main_tokens = frames.slice_axis(-1, 0, 1)?.squeeze_axis(-1)?;
        let sem = self.is_semantic(&main_tokens)?.expand_dims(-1)?;
        ops::where_cond(&sem, &mixed, text)
    }

    #[allow(clippy::too_many_arguments)]
    fn enrich(
        &self,
        hidden: &MlxArray,
        c0: &MlxArray,
        semantic: &MlxArray,
        frames: &MlxArray,
        caches: &mut [KvCache],
        trace: Option<&TraceRegistry>,
        tower_node_ids: &[usize],
    ) -> Result<MlxArray, MlxError> {
        let mut unseen = self.embedding_sum(
            frames,
            1 + self.config.vq_backbone_codebooks,
            self.config.num_codebooks,
        )?;
        let frame_main = frames.slice_axis(-1, 0, 1)?.squeeze_axis(-1)?;
        let frame_sem = self.is_semantic(&frame_main)?.expand_dims(-1)?;
        let zeros = ops::zeros_like(&unseen)?;
        unseen = ops::where_cond(&frame_sem, &unseen, &zeros)?;

        let mut h = hidden.clone();
        for (idx, layer) in self.shared_layers.iter().enumerate() {
            if let Some(t) = trace
                && let Some(&node_id) = tower_node_ids.get(idx)
            {
                t.inc_node(node_id);
            }
            let extra = if idx == 0 { Some(&unseen) } else { None };
            h = layer.forward(&h, c0, semantic, &mut caches[idx], extra)?;
        }
        Ok(h)
    }

    /// Teacher-forces all 13 tower KV caches over prompt rows `frames` labelled by `next_frames`.
    pub fn prefill(
        &self,
        hidden: &MlxArray,
        frames: &MlxArray,
        next_frames: &MlxArray,
        caches: &mut [KvCache],
        trace: Option<&TraceRegistry>,
        tower_node_ids: &[usize],
    ) -> Result<(), MlxError> {
        if caches.len() != self.num_layers() {
            return Err(MlxError::InvalidArg(format!(
                "tower cache count ({}) != num_layers ({})",
                caches.len(),
                self.num_layers()
            )));
        }
        let next_main = next_frames.slice_axis(-1, 0, 1)?.squeeze_axis(-1)?;
        let semantic = self.is_semantic(&next_main)?;
        let next_c0 = next_frames.slice_axis(-1, 1, 2)?.squeeze_axis(-1)?;
        let mut h = self.enrich(
            hidden,
            &next_c0,
            &semantic,
            frames,
            caches,
            trace,
            tower_node_ids,
        )?;

        let offset = self.shared_layers.len();
        for (idx, layer) in self.residual_layers.iter().enumerate() {
            let layer_global = offset + idx;
            if let Some(t) = trace
                && let Some(&node_id) = tower_node_ids.get(layer_global)
            {
                t.inc_node(node_id);
            }
            let codes = next_frames
                .slice_axis(-1, (idx + 1) as i32, (idx + 2) as i32)?
                .squeeze_axis(-1)?;
            h = layer.forward(&h, &codes, &semantic, &mut caches[layer_global], None)?;
        }
        Ok(())
    }

    /// Samples codebooks `c1..c9` for one frame given `hidden: [B, 1, D]`, `c0: [B, 1]`,
    /// `semantic: [B, 1]` (Bool), and previous `frame: [B, 1, 11]`.
    ///
    /// Returns `[c0, c1, ..., c9]`, each of shape `[B, 1]`.
    #[allow(clippy::too_many_arguments)]
    pub fn residual_codes<F>(
        &self,
        hidden: &MlxArray,
        c0: &MlxArray,
        semantic: &MlxArray,
        frame: &MlxArray,
        caches: &mut [KvCache],
        mut sample_head: F,
        trace: Option<&TraceRegistry>,
        tower_node_ids: &[usize],
    ) -> Result<Vec<MlxArray>, MlxError>
    where
        F: FnMut(&MlxArray) -> Result<MlxArray, MlxError>,
    {
        if caches.len() != self.num_layers() {
            return Err(MlxError::InvalidArg(format!(
                "tower cache count ({}) != num_layers ({})",
                caches.len(),
                self.num_layers()
            )));
        }
        let mut h = self.enrich(
            hidden,
            c0,
            semantic,
            frame,
            caches,
            trace,
            tower_node_ids,
        )?;
        let mut codes = Vec::with_capacity(self.config.num_codebooks);
        codes.push(c0.clone());

        let offset = self.shared_layers.len();
        for (idx, (layer, head)) in self
            .residual_layers
            .iter()
            .zip(self.codebook_heads.iter())
            .enumerate()
        {
            let layer_global = offset + idx;
            if let Some(t) = trace
                && let Some(&node_id) = tower_node_ids.get(layer_global)
            {
                t.inc_node(node_id);
            }
            let prev_code = codes.last().unwrap();
            h = layer.forward(&h, prev_code, semantic, &mut caches[layer_global], None)?;
            let logits = head.forward(&h)?; // [B, 1, vocab_size]
            let sampled = sample_head(&logits)?; // [B, 1]
            codes.push(sampled);
        }
        Ok(codes)
    }
}
