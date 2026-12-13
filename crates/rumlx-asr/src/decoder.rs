//! 8-layer Transformer decoder for Cohere Transcribe 2.0 (`cohere_asr_v2`).
//!
//! Strictly distinguishes:
//! - **Self-Attention**: 8Q / 4KV GQA (`k_proj` / `v_proj` out = `512`) with RoPE + incremental `KvCache` / `BatchKvCache`.
//! - **Cross-Attention**: 8Q / 8KV MHA (`k_proj` / `v_proj` out = `1024`), NO RoPE, with one-shot cached
//!   encoder K/V projected through the shared `1280 → 1024` `decoder.proj` bridge.
//!
//! Includes load-time and decode-path optimizations:
//! - Self-attention `q/k/v` (`1024+512+512 → 2048`), Cross-attention `k/v` (`1024+1024 → 2048`),
//!   and MLP `gate/up` (`3072+3072 → 6144`) projection fusion via `concat_out_features`
//! - Precomputed RoPE `(cos, sin)` tables + `fused_qk_norm_rope_ex` Metal kernel
//! - Fused `fused_swiglu` and `fused_residual_rmsnorm` across all 8 layers (24 transitions)
//! - Prefill last-row-only LM head (`forward_last_logits` / `forward_last_logits_batch`)
//! - Multi-chunk batched decoding via `BatchDecoderCache` backed by `rumlx_mlx::BatchKvCache`

use rumlx_core::TraceRegistry;
use rumlx_mlx::{
    BatchKvCache, Dtype, Embedding, KvCache, Linear, MaybeQuantizedEmbedding, MaybeQuantizedLinear,
    MlxArray, RmsNorm, RmsNormConfig, SafetensorsLoader, eval, fast, fused_qk_norm_rope_ex,
    fused_residual_rmsnorm, ops,
};

use crate::config::{AsrError, AsrGraphNodes, DecoderConfig};
use crate::conformer::{SwiGluFeedForward, build_rope_cos_sin, collect_linear_eval_arrays};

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
            self_kv: KvCache::with_step(256).with_geometric_growth(true),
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

    pub fn collect_self_kv_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        for lc in &self.layers {
            lc.self_kv.collect_eval_arrays(out);
        }
    }

    pub fn collect_cross_kv_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        for lc in &self.layers {
            if let Some((k, v)) = &lc.cross_kv {
                out.push(k);
                out.push(v);
            }
        }
    }
}

/// Per-layer batched decoder KV cache backed by [`BatchKvCache`] for multi-chunk
/// parallel decoding (`B > 1`).
#[derive(Debug, Clone)]
pub struct BatchDecoderLayerCache {
    pub self_kv: BatchKvCache,
    pub cross_kv: Option<(MlxArray, MlxArray)>,
}

impl BatchDecoderLayerCache {
    pub fn new(batch_size: usize) -> Self {
        Self {
            self_kv: BatchKvCache::new(vec![0; batch_size]),
            cross_kv: None,
        }
    }

    pub fn with_left_padding(left_padding: Vec<usize>) -> Self {
        Self {
            self_kv: BatchKvCache::new(left_padding),
            cross_kv: None,
        }
    }
}

/// Full 8-layer batched decoder KV cache for parallel multi-chunk decoding.
#[derive(Debug, Clone)]
pub struct BatchDecoderCache {
    pub layers: Vec<BatchDecoderLayerCache>,
}

impl BatchDecoderCache {
    pub fn new(num_layers: usize, batch_size: usize) -> Self {
        Self {
            layers: (0..num_layers)
                .map(|_| BatchDecoderLayerCache::new(batch_size))
                .collect(),
        }
    }

    pub fn with_left_padding(num_layers: usize, left_padding: Vec<usize>) -> Self {
        Self {
            layers: (0..num_layers)
                .map(|_| BatchDecoderLayerCache::with_left_padding(left_padding.clone()))
                .collect(),
        }
    }

    pub fn batch_size(&self) -> usize {
        self.layers
            .first()
            .map(|l| l.self_kv.batch_size())
            .unwrap_or(0)
    }

    pub fn phys_end(&self) -> usize {
        self.layers.first().map(|l| l.self_kv.phys_end).unwrap_or(0)
    }

    pub fn all_cross_cached(&self) -> bool {
        !self.layers.is_empty() && self.layers.iter().all(|l| l.cross_kv.is_some())
    }

    pub fn collect_self_kv_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        for lc in &self.layers {
            lc.self_kv.collect_eval_arrays(out);
        }
    }

    pub fn collect_cross_kv_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        for lc in &self.layers {
            if let Some((k, v)) = &lc.cross_kv {
                out.push(k);
                out.push(v);
            }
        }
    }
}

/// Projection storage inside [`DecoderAttention`].
#[derive(Debug, Clone)]
enum DecoderAttnProj {
    /// Self-attention fused `Q+K+V` projection (`q_dim + 2 * kv_dim`, 1 QMM instead of 3).
    SelfFused {
        qkv_proj: MaybeQuantizedLinear,
        q_dim: i32,
        kv_dim: i32,
    },
    /// Cross-attention separate `Q` (decoder hidden) + fused `K+V` (encoder memory, 1 QMM instead of 2).
    CrossFused {
        q_proj: MaybeQuantizedLinear,
        kv_proj: MaybeQuantizedLinear,
        kv_dim: i32,
    },
    /// Unfused fallback (or unfused test reference).
    Separate {
        q_proj: MaybeQuantizedLinear,
        k_proj: MaybeQuantizedLinear,
        v_proj: MaybeQuantizedLinear,
    },
}

/// Decoder self-attention (8Q / 4KV GQA + RoPE) or cross-attention (8Q / 8KV MHA, no RoPE).
#[derive(Debug, Clone)]
pub struct DecoderAttention {
    proj: DecoderAttnProj,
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
    /// Constructs an unfused [`DecoderAttention`] from separate projections (for parity tests).
    #[allow(clippy::too_many_arguments)]
    pub fn from_separate(
        q_proj: MaybeQuantizedLinear,
        k_proj: MaybeQuantizedLinear,
        v_proj: MaybeQuantizedLinear,
        o_proj: MaybeQuantizedLinear,
        q_norm: RmsNorm,
        k_norm: RmsNorm,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        is_cross: bool,
        rope_theta: Option<f32>,
    ) -> Self {
        Self {
            proj: DecoderAttnProj::Separate {
                q_proj,
                k_proj,
                v_proj,
            },
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            is_cross,
            rope_theta,
        }
    }

    /// Fuses `q/k/v` (self-attention) or `k/v` (cross-attention) along `axis=0` via
    /// [`MaybeQuantizedLinear::concat_out_features`].
    pub fn fuse(&mut self) -> Result<bool, AsrError> {
        let next = match &self.proj {
            DecoderAttnProj::SelfFused { .. } | DecoderAttnProj::CrossFused { .. } => {
                return Ok(true);
            }
            DecoderAttnProj::Separate {
                q_proj,
                k_proj,
                v_proj,
            } => {
                let q_dim = q_proj.out_features();
                let kv_dim = k_proj.out_features();
                if v_proj.out_features() != kv_dim {
                    None
                } else if self.is_cross {
                    match MaybeQuantizedLinear::concat_out_features(&[k_proj, v_proj]) {
                        Ok(kv_proj) => Some(DecoderAttnProj::CrossFused {
                            q_proj: q_proj.clone(),
                            kv_proj,
                            kv_dim,
                        }),
                        Err(_) => None,
                    }
                } else {
                    match MaybeQuantizedLinear::concat_out_features(&[q_proj, k_proj, v_proj]) {
                        Ok(qkv_proj) => Some(DecoderAttnProj::SelfFused {
                            qkv_proj,
                            q_dim,
                            kv_dim,
                        }),
                        Err(_) => None,
                    }
                }
            }
        };
        if let Some(fused) = next {
            self.proj = fused;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn is_fused(&self) -> bool {
        !matches!(self.proj, DecoderAttnProj::Separate { .. })
    }

    pub fn q_out_features(&self) -> i32 {
        match &self.proj {
            DecoderAttnProj::SelfFused { q_dim, .. } => *q_dim,
            DecoderAttnProj::CrossFused { q_proj, .. } => q_proj.out_features(),
            DecoderAttnProj::Separate { q_proj, .. } => q_proj.out_features(),
        }
    }

    pub fn k_out_features(&self) -> i32 {
        match &self.proj {
            DecoderAttnProj::SelfFused { kv_dim, .. }
            | DecoderAttnProj::CrossFused { kv_dim, .. } => *kv_dim,
            DecoderAttnProj::Separate { k_proj, .. } => k_proj.out_features(),
        }
    }

    pub fn v_out_features(&self) -> i32 {
        match &self.proj {
            DecoderAttnProj::SelfFused { kv_dim, .. }
            | DecoderAttnProj::CrossFused { kv_dim, .. } => *kv_dim,
            DecoderAttnProj::Separate { v_proj, .. } => v_proj.out_features(),
        }
    }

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

        let mut attn = Self::from_separate(
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            head_dim,
            is_cross,
            if is_cross {
                None
            } else {
                Some(cfg.rope_parameters.rope_theta)
            },
        );
        attn.fuse()?;
        Ok(attn)
    }

    pub fn new_synthetic(cfg: &DecoderConfig, is_cross: bool) -> Result<Self, AsrError> {
        let mut attn = Self::new_synthetic_unfused(cfg, is_cross)?;
        attn.fuse()?;
        Ok(attn)
    }

    pub fn new_synthetic_unfused(cfg: &DecoderConfig, is_cross: bool) -> Result<Self, AsrError> {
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

        Ok(Self::from_separate(
            MaybeQuantizedLinear::Dense(Linear::new(h, q_out, cfg.attention_bias)?),
            MaybeQuantizedLinear::Dense(Linear::new(h, kv_out, cfg.attention_bias)?),
            MaybeQuantizedLinear::Dense(Linear::new(h, kv_out, cfg.attention_bias)?),
            MaybeQuantizedLinear::Dense(Linear::new(q_out, h, cfg.attention_bias)?),
            RmsNorm::new(head_dim as usize, norm_cfg)?,
            RmsNorm::new(head_dim as usize, norm_cfg)?,
            num_heads,
            num_kv_heads,
            head_dim,
            is_cross,
            if is_cross {
                None
            } else {
                Some(cfg.rope_parameters.rope_theta)
            },
        ))
    }

    pub(crate) fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        match &self.proj {
            DecoderAttnProj::SelfFused { qkv_proj, .. } => {
                collect_linear_eval_arrays(qkv_proj, out);
            }
            DecoderAttnProj::CrossFused {
                q_proj, kv_proj, ..
            } => {
                collect_linear_eval_arrays(q_proj, out);
                collect_linear_eval_arrays(kv_proj, out);
            }
            DecoderAttnProj::Separate {
                q_proj,
                k_proj,
                v_proj,
            } => {
                collect_linear_eval_arrays(q_proj, out);
                collect_linear_eval_arrays(k_proj, out);
                collect_linear_eval_arrays(v_proj, out);
            }
        }
        collect_linear_eval_arrays(&self.o_proj, out);
    }

    /// Precomputes normalized cross-attention `(K, V)` tensors `[B, num_kv_heads, T_enc, head_dim]`
    /// from the projected encoder `memory` (`[B, T_enc, hidden_size]`).
    pub fn precompute_cross_kv(&self, memory: &MlxArray) -> Result<(MlxArray, MlxArray), AsrError> {
        let b = memory.dim(0);
        let t_enc = memory.dim(1);
        let (k3, v3) = match &self.proj {
            DecoderAttnProj::CrossFused {
                kv_proj, kv_dim, ..
            } => {
                let kv = kv_proj.forward(memory)?;
                (
                    kv.slice_axis(-1, 0, *kv_dim)?,
                    kv.slice_axis(-1, *kv_dim, 2 * *kv_dim)?,
                )
            }
            DecoderAttnProj::Separate { k_proj, v_proj, .. } => {
                (k_proj.forward(memory)?, v_proj.forward(memory)?)
            }
            DecoderAttnProj::SelfFused { .. } => {
                return Err(AsrError::InvalidArg(
                    "precompute_cross_kv called on self-attention module".into(),
                ));
            }
        };
        let k = self
            .k_norm
            .forward(&k3.reshape(&[b, t_enc, self.num_kv_heads, self.head_dim])?)?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = v3
            .reshape(&[b, t_enc, self.num_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        Ok((k, v))
    }

    fn project_self_qkv(&self, x: &MlxArray) -> Result<(MlxArray, MlxArray, MlxArray), AsrError> {
        match &self.proj {
            DecoderAttnProj::SelfFused {
                qkv_proj,
                q_dim,
                kv_dim,
            } => {
                let qkv = qkv_proj.forward(x)?;
                let q_end = *q_dim;
                let k_end = q_end + *kv_dim;
                let v_end = k_end + *kv_dim;
                Ok((
                    qkv.slice_axis(-1, 0, q_end)?,
                    qkv.slice_axis(-1, q_end, k_end)?,
                    qkv.slice_axis(-1, k_end, v_end)?,
                ))
            }
            DecoderAttnProj::Separate {
                q_proj,
                k_proj,
                v_proj,
            } => Ok((q_proj.forward(x)?, k_proj.forward(x)?, v_proj.forward(x)?)),
            DecoderAttnProj::CrossFused { .. } => Err(AsrError::InvalidArg(
                "project_self_qkv called on cross-attention module".into(),
            )),
        }
    }

    fn apply_self_qk_norm_rope(
        &self,
        q3: &MlxArray,
        k3: &MlxArray,
        b: i32,
        t: i32,
        offset: i32,
        rope_cos_sin: Option<(&MlxArray, &MlxArray)>,
    ) -> Result<(MlxArray, MlxArray), AsrError> {
        if let Some((cos, sin)) = rope_cos_sin {
            return Ok(fused_qk_norm_rope_ex(
                q3,
                k3,
                &self.q_norm.weight,
                &self.k_norm.weight,
                cos,
                sin,
                self.q_norm.config.eps,
                false,
                false,
            )?);
        }
        let q = self
            .q_norm
            .forward(&q3.reshape(&[b, t, self.num_heads, self.head_dim])?)?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k = self
            .k_norm
            .forward(&k3.reshape(&[b, t, self.num_kv_heads, self.head_dim])?)?
            .transpose_axes(&[0, 2, 1, 3])?;
        let theta = self.rope_theta.unwrap_or(10_000.0);
        let q = fast::rope(&q, self.head_dim, false, Some(theta), 1.0, offset, None)?;
        let k = fast::rope(&k, self.head_dim, false, Some(theta), 1.0, offset, None)?;
        Ok((q, k))
    }

    /// Self-attention forward with RoPE and incremental GQA KV cache.
    pub fn forward_self(
        &self,
        x: &MlxArray,
        cache: &mut KvCache,
        causal: bool,
    ) -> Result<MlxArray, AsrError> {
        self.forward_self_with_rope(x, cache, causal, None)
    }

    pub(crate) fn forward_self_with_rope(
        &self,
        x: &MlxArray,
        cache: &mut KvCache,
        causal: bool,
        rope_cos_sin: Option<(&MlxArray, &MlxArray)>,
    ) -> Result<MlxArray, AsrError> {
        let b = x.dim(0);
        let t = x.dim(1);
        let (q3, k3, v3) = self.project_self_qkv(x)?;
        let offset = cache.offset as i32;
        let (q, k) = self.apply_self_qk_norm_rope(&q3, &k3, b, t, offset, rope_cos_sin)?;
        let v = v3
            .reshape(&[b, t, self.num_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let (k_all, v_all) = cache.update_and_fetch(&k, &v)?;
        let mask_mode = if causal && t > 1 { "causal" } else { "" };
        let y = fast::scaled_dot_product_attention(
            &q, &k_all, &v_all, self.scale, mask_mode, None, None,
        )?;
        let y = y.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, t, -1])?;
        Ok(self.o_proj.forward(&y)?)
    }

    /// Batched self-attention forward backed by [`BatchKvCache`].
    pub fn forward_self_batch(
        &self,
        x: &MlxArray,
        cache: &mut BatchKvCache,
        causal: bool,
    ) -> Result<MlxArray, AsrError> {
        self.forward_self_batch_with_rope(x, cache, causal, None)
    }

    pub(crate) fn forward_self_batch_with_rope(
        &self,
        x: &MlxArray,
        cache: &mut BatchKvCache,
        causal: bool,
        rope_cos_sin: Option<(&MlxArray, &MlxArray)>,
    ) -> Result<MlxArray, AsrError> {
        let b = x.dim(0);
        let t = x.dim(1);
        let (q3, k3, v3) = self.project_self_qkv(x)?;
        let uniform_zero_pad = cache.left_padding.iter().all(|&p| p == 0);

        let (q, k) = if uniform_zero_pad {
            let offset = cache.phys_end as i32;
            self.apply_self_qk_norm_rope(&q3, &k3, b, t, offset, rope_cos_sin)?
        } else {
            // Heterogeneous left-padding: compute per-row RoPE positions [B, t, head_dim/2].
            let theta = self.rope_theta.unwrap_or(10_000.0);
            let mut row_cos = Vec::with_capacity(b as usize);
            let mut row_sin = Vec::with_capacity(b as usize);
            for &pad in &cache.left_padding {
                let row_off = cache.phys_end.saturating_sub(pad) as i32;
                let (c, s) = build_rope_cos_sin(t, row_off, self.head_dim, theta)?;
                row_cos.push(c);
                row_sin.push(s);
            }
            let c_refs: Vec<&MlxArray> = row_cos.iter().collect();
            let s_refs: Vec<&MlxArray> = row_sin.iter().collect();
            let cos_b = ops::stack(&c_refs, 0)?;
            let sin_b = ops::stack(&s_refs, 0)?;
            fused_qk_norm_rope_ex(
                &q3,
                &k3,
                &self.q_norm.weight,
                &self.k_norm.weight,
                &cos_b,
                &sin_b,
                self.q_norm.config.eps,
                false,
                false,
            )?
        };

        let v = v3
            .reshape(&[b, t, self.num_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let (k_all, v_all) = cache.update_and_fetch(&k, &v)?;
        let y = if uniform_zero_pad {
            let mask_mode = if causal && t > 1 { "causal" } else { "" };
            fast::scaled_dot_product_attention(
                &q, &k_all, &v_all, self.scale, mask_mode, None, None,
            )?
        } else {
            let mask = cache.make_attention_mask(t as usize)?;
            fast::scaled_dot_product_attention(
                &q,
                &k_all,
                &v_all,
                self.scale,
                "array",
                Some(&mask),
                None,
            )?
        };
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

        let q_lin = match &self.proj {
            DecoderAttnProj::CrossFused { q_proj, .. }
            | DecoderAttnProj::Separate { q_proj, .. } => q_proj,
            DecoderAttnProj::SelfFused { .. } => {
                return Err(AsrError::InvalidArg(
                    "forward_cross called on self-attention module".into(),
                ));
            }
        };

        let q = self
            .q_norm
            .forward(&q_lin.forward(x)?.reshape(&[b, t, self.num_heads, self.head_dim])?)?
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

    pub(crate) fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.self_attn.collect_eval_arrays(out);
        self.encoder_attn.collect_eval_arrays(out);
        self.mlp.collect_eval_arrays(out);
    }

    /// Standalone layer forward fusing both internal residual+RMSNorm transitions.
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
        let (normed_cross, x) = fused_residual_rmsnorm(
            x,
            &self_out,
            &self.post_attention_layernorm.weight,
            self.post_attention_layernorm.config.eps,
            false,
        )?;

        let cross_out = self.encoder_attn.forward_cross(
            &normed_cross,
            memory,
            encoder_attn_mask,
            &mut cache.cross_kv,
        )?;
        let (normed_mlp, x) = fused_residual_rmsnorm(
            &x,
            &cross_out,
            &self.final_layernorm.weight,
            self.final_layernorm.config.eps,
            false,
        )?;

        let mlp_out = self.mlp.forward(&normed_mlp)?;
        Ok(x.add(&mlp_out)?)
    }

    /// Chained fused forward fusing ALL 3 residual+RMSNorm transitions (including the
    /// trailing transition into `next_norm`). When `slice_last_after_self == true` and
    /// `x.dim(1) > 1` (used on the final decoder layer during prefill), slices to the
    /// last sequence position immediately after `self_attn` updates `self_kv`, skipping
    /// redundant cross-attention, MLP, and final norm work on prefix tokens `0..L-1`.
    #[allow(clippy::too_many_arguments)]
    fn forward_fused_chained(
        &self,
        x: &MlxArray,
        normed_self: &MlxArray,
        memory: Option<&MlxArray>,
        encoder_attn_mask: Option<&MlxArray>,
        causal: bool,
        cache: &mut DecoderLayerCache,
        rope_cos_sin: Option<(&MlxArray, &MlxArray)>,
        next_norm: &RmsNorm,
        slice_last_after_self: bool,
    ) -> Result<(MlxArray, MlxArray), AsrError> {
        let self_out = self.self_attn.forward_self_with_rope(
            normed_self,
            &mut cache.self_kv,
            causal,
            rope_cos_sin,
        )?;
        self.finish_fused_tail(
            x,
            &self_out,
            memory,
            encoder_attn_mask,
            &mut cache.cross_kv,
            next_norm,
            slice_last_after_self,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_fused_chained_batch(
        &self,
        x: &MlxArray,
        normed_self: &MlxArray,
        memory: Option<&MlxArray>,
        encoder_attn_mask: Option<&MlxArray>,
        causal: bool,
        cache: &mut BatchDecoderLayerCache,
        rope_cos_sin: Option<(&MlxArray, &MlxArray)>,
        next_norm: &RmsNorm,
        slice_last_after_self: bool,
    ) -> Result<(MlxArray, MlxArray), AsrError> {
        let self_out = self.self_attn.forward_self_batch_with_rope(
            normed_self,
            &mut cache.self_kv,
            causal,
            rope_cos_sin,
        )?;
        self.finish_fused_tail(
            x,
            &self_out,
            memory,
            encoder_attn_mask,
            &mut cache.cross_kv,
            next_norm,
            slice_last_after_self,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_fused_tail(
        &self,
        x: &MlxArray,
        self_out: &MlxArray,
        memory: Option<&MlxArray>,
        encoder_attn_mask: Option<&MlxArray>,
        cross_kv_slot: &mut Option<(MlxArray, MlxArray)>,
        next_norm: &RmsNorm,
        slice_last_after_self: bool,
    ) -> Result<(MlxArray, MlxArray), AsrError> {
        let (x_tail, self_tail);
        let (x_ref, self_ref) = if slice_last_after_self && x.dim(1) > 1 {
            let l = x.dim(1);
            x_tail = x.slice_axis(1, l - 1, l)?;
            self_tail = self_out.slice_axis(1, l - 1, l)?;
            (&x_tail, &self_tail)
        } else {
            (x, self_out)
        };

        let (normed_cross, x_after_self) = fused_residual_rmsnorm(
            x_ref,
            self_ref,
            &self.post_attention_layernorm.weight,
            self.post_attention_layernorm.config.eps,
            false,
        )?;

        let cross_out = self.encoder_attn.forward_cross(
            &normed_cross,
            memory,
            encoder_attn_mask,
            cross_kv_slot,
        )?;

        let (normed_mlp, x_after_cross) = fused_residual_rmsnorm(
            &x_after_self,
            &cross_out,
            &self.final_layernorm.weight,
            self.final_layernorm.config.eps,
            false,
        )?;

        let mlp_out = self.mlp.forward(&normed_mlp)?;

        Ok(fused_residual_rmsnorm(
            &x_after_cross,
            &mlp_out,
            &next_norm.weight,
            next_norm.config.eps,
            false,
        )?)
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
    rope_cos: Option<MlxArray>,
    rope_sin: Option<MlxArray>,
}

impl CohereDecoder {
    fn build_cached_rope(cfg: &DecoderConfig) -> Result<(Option<MlxArray>, Option<MlxArray>), AsrError> {
        let head_dim = cfg.head_dim as i32;
        if head_dim <= 0 || head_dim % 2 != 0 || head_dim > 512 {
            return Ok((None, None));
        }
        let max_len = (cfg.max_position_embeddings as i32).max(256);
        let (cos, sin) = build_rope_cos_sin(max_len, 0, head_dim, cfg.rope_parameters.rope_theta)?;
        eval(&[&cos, &sin])?;
        Ok((Some(cos), Some(sin)))
    }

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

        let (rope_cos, rope_sin) = Self::build_cached_rope(cfg)?;
        let dec = Self {
            embed_tokens,
            layers,
            norm,
            proj,
            proj_out,
            tie_word_embeddings,
            config: cfg.clone(),
            rope_cos,
            rope_sin,
        };
        dec.eval_weights()?;
        Ok(dec)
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

        let (rope_cos, rope_sin) = Self::build_cached_rope(cfg)?;
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            proj,
            proj_out,
            tie_word_embeddings,
            config: cfg.clone(),
            rope_cos,
            rope_sin,
        })
    }

    /// Evaluates all load-time fused/derived decoder weights so pre-fusion tensors are released.
    pub fn eval_weights(&self) -> Result<(), AsrError> {
        let mut to_eval = Vec::new();
        for layer in &self.layers {
            layer.collect_eval_arrays(&mut to_eval);
        }
        collect_linear_eval_arrays(&self.proj, &mut to_eval);
        if let Some(po) = &self.proj_out {
            collect_linear_eval_arrays(po, &mut to_eval);
        }
        if !to_eval.is_empty() {
            eval(&to_eval)?;
        }
        Ok(())
    }

    fn rope_slice(&self, offset: i32, t: i32) -> Result<Option<(MlxArray, MlxArray)>, AsrError> {
        let end = offset + t;
        if let (Some(cos), Some(sin)) = (&self.rope_cos, &self.rope_sin)
            && offset >= 0
            && end <= cos.dim(0)
        {
            return Ok(Some((
                cos.slice_axis(0, offset, end)?,
                sin.slice_axis(0, offset, end)?,
            )));
        }
        let head_dim = self.config.head_dim as i32;
        if head_dim <= 0 || head_dim % 2 != 0 || head_dim > 512 {
            return Ok(None);
        }
        Ok(Some(build_rope_cos_sin(
            t,
            offset,
            head_dim,
            self.config.rope_parameters.rope_theta,
        )?))
    }

    /// Creates an empty [`DecoderCache`] sized for all decoder layers.
    pub fn make_cache(&self) -> DecoderCache {
        DecoderCache::new(self.layers.len())
    }

    /// Creates an empty [`BatchDecoderCache`] sized for `batch_size` parallel chunks.
    pub fn make_batch_cache(&self, batch_size: usize) -> BatchDecoderCache {
        BatchDecoderCache::new(self.layers.len(), batch_size)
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

    /// Projects batched encoder output (`[B, T_enc, 1280]`) and caches Cross-Attention `(K, V)`
    /// into a [`BatchDecoderCache`].
    pub fn project_and_cache_cross_kv_batch(
        &self,
        encoder_hidden: &MlxArray,
        trace: Option<(&TraceRegistry, &AsrGraphNodes)>,
    ) -> Result<(MlxArray, BatchDecoderCache), AsrError> {
        if let Some((reg, nodes)) = trace {
            reg.inc_node(nodes.encoder_proj);
        }
        let memory = self.proj.forward(encoder_hidden)?;
        let cache = self.cache_cross_kv_from_memory_batch(&memory)?;
        Ok((memory, cache))
    }

    /// Precomputes and caches batched Cross-Attention `(K, V)` from an already-projected
    /// `memory` tensor (`[B, T_enc, hidden_size]`).
    pub fn cache_cross_kv_from_memory_batch(
        &self,
        memory: &MlxArray,
    ) -> Result<BatchDecoderCache, AsrError> {
        let batch_size = memory.dim(0) as usize;
        let mut cache = self.make_batch_cache(batch_size);
        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            layer_cache.cross_kv = Some(layer.encoder_attn.precompute_cross_kv(memory)?);
        }
        Ok(cache)
    }

    fn apply_lm_head(
        &self,
        hidden: &MlxArray,
        trace: Option<(&TraceRegistry, &AsrGraphNodes)>,
    ) -> Result<MlxArray, AsrError> {
        if let Some((reg, nodes)) = trace {
            reg.inc_node(nodes.lm_head);
        }
        if self.tie_word_embeddings {
            Ok(self.embed_tokens.as_linear(hidden)?)
        } else {
            let head = self
                .proj_out
                .as_ref()
                .ok_or_else(|| AsrError::Config("untied decoder missing proj_out head".into()))?;
            Ok(head.forward(hidden)?)
        }
    }

    fn forward_impl(
        &self,
        token_ids: &MlxArray,
        memory: Option<&MlxArray>,
        encoder_attn_mask: Option<&MlxArray>,
        cache: &mut DecoderCache,
        trace: Option<(&TraceRegistry, &AsrGraphNodes)>,
        last_row_only: bool,
    ) -> Result<MlxArray, AsrError> {
        let mut x = self.embed_tokens.forward(token_ids)?;
        let t = token_ids.dim(1);
        let causal = t > 1;
        let num_layers = self.layers.len();

        let hidden = if num_layers == 0 {
            let x_sel = if last_row_only && t > 1 {
                x.slice_axis(1, t - 1, t)?
            } else {
                x
            };
            self.norm.forward(&x_sel)?
        } else {
            let offset = cache.self_offset() as i32;
            let rope_pair = self.rope_slice(offset, t)?;
            let rope_ref = rope_pair.as_ref().map(|(c, s)| (c, s));
            let mut normed = self.layers[0].input_layernorm.forward(&x)?;

            for i in 0..num_layers {
                if let Some((reg, nodes)) = trace
                    && let Some(&node_id) = nodes.decoder_layers.get(i)
                {
                    reg.inc_node(node_id);
                }
                let is_last = i + 1 == num_layers;
                let next_norm = if is_last {
                    &self.norm
                } else {
                    &self.layers[i + 1].input_layernorm
                };
                let (next_normed, next_x) = self.layers[i].forward_fused_chained(
                    &x,
                    &normed,
                    memory,
                    encoder_attn_mask,
                    causal,
                    &mut cache.layers[i],
                    rope_ref,
                    next_norm,
                    last_row_only && is_last,
                )?;
                x = next_x;
                normed = next_normed;
            }
            normed
        };

        self.apply_lm_head(&hidden, trace)
    }

    /// Runs one decoder step (prefill `[B, L]` or single-token `[B, 1]`) and returns
    /// vocabulary logits `[B, L, vocab_size]` across all positions.
    pub fn forward_logits(
        &self,
        token_ids: &MlxArray,
        memory: Option<&MlxArray>,
        encoder_attn_mask: Option<&MlxArray>,
        cache: &mut DecoderCache,
        trace: Option<(&TraceRegistry, &AsrGraphNodes)>,
    ) -> Result<MlxArray, AsrError> {
        self.forward_impl(token_ids, memory, encoder_attn_mask, cache, trace, false)
    }

    /// Runs one decoder step (prefill `[B, L]` or single-token `[B, 1]`) and projects ONLY
    /// the last sequence position (`[:, -1:, :]`) through the LM head, returning `[B, 1, vocab_size]`.
    ///
    /// Eliminates `L - 1` redundant `[vocab_size, hidden_size]` vocabulary projections during
    /// prompt prefill while populating the exact same `DecoderCache` state.
    pub fn forward_last_logits(
        &self,
        token_ids: &MlxArray,
        memory: Option<&MlxArray>,
        encoder_attn_mask: Option<&MlxArray>,
        cache: &mut DecoderCache,
        trace: Option<(&TraceRegistry, &AsrGraphNodes)>,
    ) -> Result<MlxArray, AsrError> {
        self.forward_impl(token_ids, memory, encoder_attn_mask, cache, trace, true)
    }

    /// Batched decoder step backed by [`BatchDecoderCache`] (`BatchKvCache`), projecting ONLY
    /// the last sequence position (`[:, -1:, :]`) through the LM head and returning `[B, 1, vocab_size]`.
    pub fn forward_last_logits_batch(
        &self,
        token_ids: &MlxArray,
        memory: Option<&MlxArray>,
        encoder_attn_mask: Option<&MlxArray>,
        cache: &mut BatchDecoderCache,
        trace: Option<(&TraceRegistry, &AsrGraphNodes)>,
    ) -> Result<MlxArray, AsrError> {
        let mut x = self.embed_tokens.forward(token_ids)?;
        let t = token_ids.dim(1);
        let causal = t > 1;
        let num_layers = self.layers.len();

        let hidden = if num_layers == 0 {
            let x_sel = if t > 1 {
                x.slice_axis(1, t - 1, t)?
            } else {
                x
            };
            self.norm.forward(&x_sel)?
        } else {
            let uniform_zero_pad = cache
                .layers
                .first()
                .map(|l| l.self_kv.left_padding.iter().all(|&p| p == 0))
                .unwrap_or(true);
            let rope_pair = if uniform_zero_pad {
                self.rope_slice(cache.phys_end() as i32, t)?
            } else {
                None
            };
            let rope_ref = rope_pair.as_ref().map(|(c, s)| (c, s));
            let mut normed = self.layers[0].input_layernorm.forward(&x)?;

            for i in 0..num_layers {
                if let Some((reg, nodes)) = trace
                    && let Some(&node_id) = nodes.decoder_layers.get(i)
                {
                    reg.inc_node(node_id);
                }
                let is_last = i + 1 == num_layers;
                let next_norm = if is_last {
                    &self.norm
                } else {
                    &self.layers[i + 1].input_layernorm
                };
                let (next_normed, next_x) = self.layers[i].forward_fused_chained_batch(
                    &x,
                    &normed,
                    memory,
                    encoder_attn_mask,
                    causal,
                    &mut cache.layers[i],
                    rope_ref,
                    next_norm,
                    is_last,
                )?;
                x = next_x;
                normed = next_normed;
            }
            normed
        };

        self.apply_lm_head(&hidden, trace)
    }
}
