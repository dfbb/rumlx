//! Bidirectional `Inkling2DSparkDrafter` (`mtp.safetensors`) for `Inkling-2-Mini`.
//!
//! Faithful Rust/MLX implementation of `3rd/omlx/omlx/patches/inkling2/dspark.py` and
//! `3rd/omlx/omlx/speculative/dflash/{drafter,variants,selection}.py`:
//! - Loads all 54 tensors from `<model_dir>/mtp.safetensors` (`fuse_weight`, `mask_embed`,
//!   `norm.weight`, 3 draft layers with independent `k_proj_ctx`/`v_proj_ctx`/`k_norm_ctx`
//!   and `dflare_norm`, plus `markov_head.{dflare_norm,markov_w1,rnn_proj,hidden_out}`).
//! - Independent RoPE (`theta = 1e6`) on context K and block Q/K.
//! - Retains the newest `sliding_window - 1` (`1023`) committed context positions.
//! - Explicitly separates the 4 target hidden taps: first 3 are [`HiddenTapKind::AttnResVisit`]
//!   (`[5, 23, 41]`) and 4th is [`HiddenTapKind::PostFinalNorm`] (`48`), fused per layer via
//!   `softmax(fuse_weight)` + `dflare_norm`.
//! - **Bidirectional** attention across all `block_size` (`8`) block positions plus all valid
//!   context positions via zero-copy Metal 3.2 `dflash_block_attention_prim`.
//! - Autoregressive RNN Markov head with load-time folded `lm_head @ hidden_out` (`[V, 256]`),
//!   `softcap = 30.0`, and strict `-inf` masking over `[unpadded_vocab_size..vocab_size)`
//!   (`[200058..201024)`).

use std::any::Any;
use std::path::Path;

use rumlx_mlx::kernels::{GpuSamplingConfig, fused_swiglu, gpu_sample, gpu_sample_with_density};
use rumlx_mlx::{
    Dtype, Embedding, Linear, MaybeQuantizedEmbedding, MaybeQuantizedLinear, MlxArray, MlxError,
    QuantMode, RmsNorm, RmsNormConfig, SafetensorsLoader, eval, fast, ops, primitives,
};
use serde::{Deserialize, Serialize};

use crate::traits::{
    GenericDraftDensity, GenericDraftOutput, HiddenTap, HiddenTapKind, SpeculativeDraftState,
};

pub const DSPARK_WEIGHTS_FILENAME: &str = "mtp.safetensors";

/// Configuration for the bundled `Inkling-2-Mini` bidirectional DSpark drafter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Inkling2DSparkConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub local_layer_ids: Vec<usize>,
    pub sliding_window: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub target_layer_ids: Vec<usize>,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub final_logit_softcapping: f32,
}

impl Inkling2DSparkConfig {
    /// Context slots retained by DSpark (`sliding_window - 1`, i.e. `1023` for window `1024`).
    pub fn context_slots(&self) -> usize {
        self.sliding_window.saturating_sub(1).max(1)
    }

    /// Maximum draft tokens proposed per block (`block_size - 1`, i.e. `7` for block `8`).
    pub fn max_draft_tokens(&self) -> usize {
        self.block_size.saturating_sub(1)
    }
}

/// Mixes `T` concatenated target taps (`context`: `[B, n, T * H]`) using `alpha` (`[T]` F32)
/// and applies FP32 RMSNorm with `weight` (`[H]` F32), casting back to `context.dtype()`.
pub fn mix_rmsnorm(
    context: &MlxArray,
    alpha_f32: &MlxArray,
    weight_f32: &MlxArray,
    eps: f32,
) -> Result<MlxArray, MlxError> {
    let b = context.dim(0);
    let n = context.dim(1);
    let width = context.dim(2);
    let taps = alpha_f32.dim(0);
    if taps <= 0 || width % taps != 0 {
        return Err(MlxError::ShapeMismatch(format!(
            "DSpark mix_rmsnorm width {width} not divisible by taps {taps}"
        )));
    }
    let h = width / taps;
    let out_dt = context.dtype();
    let x = context
        .reshape(&[b, n, taps, h])?
        .astype(Dtype::Float32)?;
    let a = alpha_f32.reshape(&[1, 1, taps, 1])?;
    let mixed = x.mul(&a)?.sum_axis(2, false)?;
    let normed = fast::rms_norm(&mixed, Some(weight_f32), eps)?;
    if out_dt == Dtype::Float32 {
        Ok(normed)
    } else {
        normed.astype(out_dt)
    }
}

#[derive(Debug, Clone)]
struct DSparkLayer {
    q_proj: MaybeQuantizedLinear,
    k_proj: MaybeQuantizedLinear,
    v_proj: MaybeQuantizedLinear,
    o_proj: MaybeQuantizedLinear,
    k_proj_ctx: MaybeQuantizedLinear,
    v_proj_ctx: MaybeQuantizedLinear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    k_norm_ctx: RmsNorm,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    dflare_norm_weight_f32: MlxArray,
    alpha_f32: MlxArray,
    gate_proj: MaybeQuantizedLinear,
    up_proj: MaybeQuantizedLinear,
    down_proj: MaybeQuantizedLinear,
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    eps: f32,
}

impl DSparkLayer {
    fn project_context_kv(
        &self,
        raw_ctx: &MlxArray,
        rope_offset: i32,
        rope_theta: f32,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let b = raw_ctx.dim(0);
        let n = raw_ctx.dim(1);
        let mixed = mix_rmsnorm(
            raw_ctx,
            &self.alpha_f32,
            &self.dflare_norm_weight_f32,
            self.eps,
        )?;
        let ck = self
            .k_proj_ctx
            .forward(&mixed)?
            .reshape(&[b, n, self.n_kv_heads, self.head_dim])?;
        let ck = self.k_norm_ctx.forward(&ck)?.transpose_axes(&[0, 2, 1, 3])?;
        let ck = fast::rope(
            &ck,
            self.head_dim,
            false,
            Some(rope_theta),
            1.0,
            rope_offset,
            None,
        )?;
        let cv = self
            .v_proj_ctx
            .forward(&mixed)?
            .reshape(&[b, n, self.n_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        Ok((ck, cv))
    }

    fn forward_block(
        &self,
        h: &MlxArray,
        ctx_k: Option<&MlxArray>,
        ctx_v: Option<&MlxArray>,
        query_offset: i32,
        rope_theta: f32,
    ) -> Result<MlxArray, MlxError> {
        let b = h.dim(0);
        let blk = h.dim(1);
        let x = self.input_layernorm.forward(h)?;
        let q = self
            .q_proj
            .forward(&x)?
            .reshape(&[b, blk, self.n_heads, self.head_dim])?;
        let q = self.q_norm.forward(&q)?.transpose_axes(&[0, 2, 1, 3])?;
        let q = fast::rope(
            &q,
            self.head_dim,
            false,
            Some(rope_theta),
            1.0,
            query_offset,
            None,
        )?;

        let pk = self
            .k_proj
            .forward(&x)?
            .reshape(&[b, blk, self.n_kv_heads, self.head_dim])?;
        let pk = self.k_norm.forward(&pk)?.transpose_axes(&[0, 2, 1, 3])?;
        let pk = fast::rope(
            &pk,
            self.head_dim,
            false,
            Some(rope_theta),
            1.0,
            query_offset,
            None,
        )?;
        let pv = self
            .v_proj
            .forward(&x)?
            .reshape(&[b, blk, self.n_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        // Bidirectional block attention over all valid context keys + ALL block keys!
        let attended = match (ctx_k, ctx_v) {
            (Some(rk), Some(rv)) if rk.dim(2) > 0 => {
                let c_len = rk.dim(2);
                let dt = q.dtype();
                let rk_c = if rk.dtype() == dt {
                    rk.clone()
                } else {
                    rk.astype(dt)?
                };
                let rv_c = if rv.dtype() == dt {
                    rv.clone()
                } else {
                    rv.astype(dt)?
                };
                // Bidirectional mask: every query row 0..blk attends to all `c_len` context keys
                // AND all `blk` block keys (1u8 everywhere).
                let bidir_mask =
                    MlxArray::ones(&[b, 1, blk, c_len + blk], Dtype::UInt8)?;
                primitives::dflash_block_attention_prim(
                    &q,
                    &rk_c,
                    &rv_c,
                    &pk,
                    &pv,
                    &bidir_mask,
                    self.scale,
                )?
            }
            _ => {
                // Empty context: pure bidirectional attention over the block (`mask_mode = ""`).
                fast::scaled_dot_product_attention(&q, &pk, &pv, self.scale, "", None, None)?
            }
        };

        let attended = attended
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, blk, self.n_heads * self.head_dim])?;
        let attn_out = self.o_proj.forward(&attended)?;
        let h = h.add(&attn_out)?;

        let mlp_in = self.post_attention_layernorm.forward(&h)?;
        let g = self.gate_proj.forward(&mlp_in)?;
        let u = self.up_proj.forward(&mlp_in)?;
        let act = fused_swiglu(&g, &u)?;
        let mlp_out = self.down_proj.forward(&act)?;
        h.add(&mlp_out)
    }
}

/// Folded RNN Markov transition head matching `dspark.py::Inkling2MarkovHead`.
#[derive(Debug, Clone)]
struct Inkling2MarkovHead {
    rank: i32,
    markov_w1: Embedding,
    rnn_proj: Linear,
    #[allow(dead_code)]
    hidden_out: Linear,
    dflare_norm_weight_f32: MlxArray,
    alpha_f32: MlxArray,
    eps: f32,
    softcap: f32,
    /// `[V]` FP32 bias (`0.0` for `< unpadded_vocab_size`, `-inf` for `[unpadded..vocab)`).
    vocab_bias_f32: Option<MlxArray>,
    /// Folded `lm_head @ hidden_out.weight`: `[V, rank]` (BF16 or F32).
    fold_weight: MlxArray,
    /// Folded `lm_head @ hidden_out.bias`: `[V]` (BF16 or F32).
    fold_bias: MlxArray,
}

impl Inkling2MarkovHead {
    fn fold_lm_head(
        lm_head: &MaybeQuantizedLinear,
        hidden_out: &Linear,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let proj = hidden_out.weight.astype(Dtype::Float32)?; // [H, R]
        let bias = match &hidden_out.bias {
            Some(b) => b.astype(Dtype::Float32)?, // [H]
            None => MlxArray::zeros(&[proj.dim(0)], Dtype::Float32)?,
        };
        let vocab = lm_head.out_features();
        let target_dt = match lm_head {
            MaybeQuantizedLinear::Dense(l) if l.weight.dtype() == Dtype::Float32 => Dtype::Float32,
            _ => Dtype::BFloat16,
        };

        let chunk_rows = 16_384i32;
        let mut w_chunks: Vec<MlxArray> = Vec::new();
        let mut b_chunks: Vec<MlxArray> = Vec::new();

        let mut start = 0i32;
        while start < vocab {
            let end = (start + chunk_rows).min(vocab);
            let head_chunk_f32 = match lm_head {
                MaybeQuantizedLinear::Dense(l) => l
                    .weight
                    .slice_axis(0, start, end)?
                    .astype(Dtype::Float32)?,
                MaybeQuantizedLinear::Quantized(ql) => {
                    let w_s = ql.weight.slice_axis(0, start, end)?;
                    let sc_s = ql.scales.slice_axis(0, start, end)?;
                    let bi_s = match &ql.biases {
                        Some(bi) => Some(bi.slice_axis(0, start, end)?),
                        None => None,
                    };
                    let gs = if ql.mode == QuantMode::Nvfp4 {
                        ql.global_scale.as_ref()
                    } else {
                        None
                    };
                    ops::dequantize_with_global_scale(
                        &w_s,
                        &sc_s,
                        bi_s.as_ref(),
                        Some(ql.group_size),
                        Some(ql.bits),
                        ql.mode.as_str(),
                        gs,
                        Some(Dtype::Float32),
                    )?
                }
                MaybeQuantizedLinear::Gguf(gl) => {
                    // Dequantize full GGUF linear rows once via existing helper
                    let full = rumlx_mlx::gguf::dequantize_mdgg_linear_f32(gl)?;
                    let h = gl.in_features() as usize;
                    let slice = &full[(start as usize) * h..(end as usize) * h];
                    MlxArray::from_slice_f32(slice, &[end - start, gl.in_features()])?
                }
                MaybeQuantizedLinear::Oqh(ol) => ol
                    .dequantize()?
                    .slice_axis(0, start, end)?
                    .astype(Dtype::Float32)?,
                MaybeQuantizedLinear::Trellis(tl) => tl
                    .dequantize_bf16()?
                    .slice_axis(0, start, end)?
                    .astype(Dtype::Float32)?,
            };

            let w_part = head_chunk_f32.matmul(&proj)?.astype(target_dt)?;
            let b_part = head_chunk_f32
                .matmul(&bias.reshape(&[bias.dim(0), 1])?)?
                .reshape(&[end - start])?
                .astype(target_dt)?;
            eval(&[&w_part, &b_part])?;
            w_chunks.push(w_part);
            b_chunks.push(b_part);
            start = end;
        }

        let fold_weight = if w_chunks.len() == 1 {
            w_chunks.pop().unwrap()
        } else {
            let refs: Vec<&MlxArray> = w_chunks.iter().collect();
            ops::concatenate(&refs, 0)?
        };
        let fold_bias = if b_chunks.len() == 1 {
            b_chunks.pop().unwrap()
        } else {
            let refs: Vec<&MlxArray> = b_chunks.iter().collect();
            ops::concatenate(&refs, 0)?
        };
        eval(&[&fold_weight, &fold_bias])?;
        Ok((fold_weight, fold_bias))
    }

    fn compute_rows_f(&self, last_ctx_row: &MlxArray) -> Result<MlxArray, MlxError> {
        // `last_ctx_row`: `[1, 1, T*H]` -> `[1, H]`
        mix_rmsnorm(
            last_ctx_row,
            &self.alpha_f32,
            &self.dflare_norm_weight_f32,
            self.eps,
        )?
        .reshape(&[1, self.dflare_norm_weight_f32.dim(0)])
    }

    fn apply_step_logits(
        &self,
        base_logits_1v: &MlxArray,   // [1, V]
        draft_hidden_1h: &MlxArray,  // [1, H]
        rows_f_1h: &MlxArray,        // [1, H]
        prev_tok_1: &MlxArray,       // [1] UInt32/Int32
        state_1r: &MlxArray,         // [1, R]
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let dtype = state_1r.dtype();
        let prev_emb = self.markov_w1.forward(prev_tok_1)?.astype(dtype)?; // [1, R]
        let hid = draft_hidden_1h.astype(dtype)?;
        let rf = rows_f_1h.astype(dtype)?;
        let inputs = ops::concatenate(&[state_1r, &prev_emb, &hid, &rf], -1)?; // [1, 2R + 2H]
        let proj = self.rnn_proj.forward(&inputs)?.astype(Dtype::Float32)?; // [1, 3R]
        let r = self.rank;
        let p_gate = proj.slice_axis(-1, 0, r)?;
        let p_cand = proj.slice_axis(-1, r, 2 * r)?;
        let p_lat = proj.slice_axis(-1, 2 * r, 3 * r)?;

        let gate = ops::sigmoid(&p_gate)?.astype(dtype)?;
        let one = MlxArray::from_f32(1.0).astype(dtype)?;
        let cand = ops::tanh(&p_cand)?.astype(dtype)?;
        let kept = gate.mul(state_1r)?;
        let blend = one.sub(&gate)?.mul(&cand)?;
        let next_state = kept.add(&blend)?;

        let latent = ops::tanh(&p_lat)?.astype(self.fold_weight.dtype())?;
        let bias_out = latent
            .matmul(&self.fold_weight.transpose()?)?
            .add(&self.fold_bias)?; // [1, V]

        let mut logits = base_logits_1v
            .astype(Dtype::Float32)?
            .add(&bias_out.astype(Dtype::Float32)?)?;
        if self.softcap > 0.0 {
            let cap = MlxArray::from_f32(self.softcap);
            logits = ops::tanh(&logits.div(&cap)?)?.mul(&cap)?;
        }
        if let Some(ref vb) = self.vocab_bias_f32 {
            logits = logits.add(vb)?;
        }
        Ok((logits, next_state))
    }
}

/// Per-request sliding context state for [`Inkling2DSparkDrafter`] (capped at `1023` positions).
#[derive(Debug, Clone)]
pub struct DSparkSession {
    /// Per-layer chronological newest context keys `[1, n_kv, C, D]` (`C <= sliding_window - 1`).
    pub ctx_k: Vec<Option<MlxArray>>,
    /// Per-layer chronological newest context values `[1, n_kv, C, D]`.
    pub ctx_v: Vec<Option<MlxArray>>,
    /// Total committed logical target positions ingested so far (RoPE offset for next anchor).
    pub fed: usize,
    /// Mixed & RMS-normed newest committed tap row `[1, H]` for the RNN Markov head.
    pub last_f_rnn: Option<MlxArray>,
}

impl DSparkSession {
    pub fn new(num_layers: usize) -> Self {
        Self {
            ctx_k: vec![None; num_layers],
            ctx_v: vec![None; num_layers],
            fed: 0,
            last_f_rnn: None,
        }
    }

    /// Test helper to adjust the RoPE logical offset without altering cached K/V.
    pub fn set_fed_offset_for_test(&mut self, offset: usize) {
        self.fed = offset;
    }
}

impl SpeculativeDraftState for DSparkSession {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        for k in self.ctx_k.iter().flatten() {
            out.push(k);
        }
        for v in self.ctx_v.iter().flatten() {
            out.push(v);
        }
        if let Some(ref f) = self.last_f_rnn {
            out.push(f);
        }
    }
}

/// Bundled bidirectional DSpark drafter (`mtp.safetensors`) bound to an `Inkling2Model`.
#[derive(Debug, Clone)]
pub struct Inkling2DSparkDrafter {
    pub config: Inkling2DSparkConfig,
    layers: Vec<DSparkLayer>,
    norm: RmsNorm,
    mask_embed: MlxArray,
    markov_head: Inkling2MarkovHead,
    target_embed: MaybeQuantizedEmbedding,
    target_embed_norm: RmsNorm,
    target_lm_head: MaybeQuantizedLinear,
}

impl Inkling2DSparkDrafter {
    /// Loads `<model_dir>/mtp.safetensors` and binds it to the target model's shared
    /// `embed`, `embed_norm`, and `lm_head` (folding `lm_head` into `markov_head`).
    pub fn load_from_file(
        mtp_path: &Path,
        config: Inkling2DSparkConfig,
        target_embed: MaybeQuantizedEmbedding,
        target_embed_norm: RmsNorm,
        target_lm_head: MaybeQuantizedLinear,
        quantize_layers_q8: bool,
    ) -> Result<Self, MlxError> {
        let loader = SafetensorsLoader::open(mtp_path)?;
        let fuse_weight = loader.load_tensor("fuse_weight")?;
        let alpha_all = ops::softmax_axis(&fuse_weight.astype(Dtype::Float32)?, -1, true)?;
        let mask_embed = loader.load_tensor("mask_embed")?;
        let norm_w = loader.load_tensor("norm.weight")?;
        let norm = RmsNorm::from_weight(norm_w, RmsNormConfig::standard(config.rms_norm_eps))?;

        let maybe_quantize = |lin: MaybeQuantizedLinear| -> Result<MaybeQuantizedLinear, MlxError> {
            if !quantize_layers_q8 {
                return Ok(lin);
            }
            match lin {
                MaybeQuantizedLinear::Dense(dense)
                    if dense.bias.is_none()
                        && dense.in_features() >= 256
                        && dense.in_features() % 64 == 0
                        && dense.out_features() >= 256 =>
                {
                    Ok(MaybeQuantizedLinear::Quantized(dense.quantize(
                        64,
                        8,
                        QuantMode::Affine,
                    )?))
                }
                other => Ok(other),
            }
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("layers.{i}");
            let q_proj = maybe_quantize(loader.load_linear(&format!("{p}.self_attn.q_proj"))?)?;
            let k_proj = maybe_quantize(loader.load_linear(&format!("{p}.self_attn.k_proj"))?)?;
            let v_proj = maybe_quantize(loader.load_linear(&format!("{p}.self_attn.v_proj"))?)?;
            let o_proj = maybe_quantize(loader.load_linear(&format!("{p}.self_attn.o_proj"))?)?;
            let k_proj_ctx =
                maybe_quantize(loader.load_linear(&format!("{p}.self_attn.k_proj_ctx"))?)?;
            let v_proj_ctx =
                maybe_quantize(loader.load_linear(&format!("{p}.self_attn.v_proj_ctx"))?)?;

            let q_norm = RmsNorm::from_weight(
                loader.load_tensor(&format!("{p}.self_attn.q_norm.weight"))?,
                RmsNormConfig::standard(config.rms_norm_eps),
            )?;
            let k_norm = RmsNorm::from_weight(
                loader.load_tensor(&format!("{p}.self_attn.k_norm.weight"))?,
                RmsNormConfig::standard(config.rms_norm_eps),
            )?;
            let k_norm_ctx = RmsNorm::from_weight(
                loader.load_tensor(&format!("{p}.self_attn.k_norm_ctx.weight"))?,
                RmsNormConfig::standard(config.rms_norm_eps),
            )?;
            let input_layernorm = RmsNorm::from_weight(
                loader.load_tensor(&format!("{p}.input_layernorm.weight"))?,
                RmsNormConfig::standard(config.rms_norm_eps),
            )?;
            let post_attention_layernorm = RmsNorm::from_weight(
                loader.load_tensor(&format!("{p}.post_attention_layernorm.weight"))?,
                RmsNormConfig::standard(config.rms_norm_eps),
            )?;
            let dflare_norm_weight_f32 = loader
                .load_tensor(&format!("{p}.dflare_norm.weight"))?
                .astype(Dtype::Float32)?;
            let alpha_f32 = alpha_all
                .slice_axis(0, i as i32, i as i32 + 1)?
                .reshape(&[config.target_layer_ids.len() as i32])?
                .astype(Dtype::Float32)?;

            let gate_proj = maybe_quantize(loader.load_linear(&format!("{p}.mlp.gate_proj"))?)?;
            let up_proj = maybe_quantize(loader.load_linear(&format!("{p}.mlp.up_proj"))?)?;
            let down_proj = maybe_quantize(loader.load_linear(&format!("{p}.mlp.down_proj"))?)?;

            layers.push(DSparkLayer {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                k_proj_ctx,
                v_proj_ctx,
                q_norm,
                k_norm,
                k_norm_ctx,
                input_layernorm,
                post_attention_layernorm,
                dflare_norm_weight_f32,
                alpha_f32,
                gate_proj,
                up_proj,
                down_proj,
                n_heads: config.num_attention_heads as i32,
                n_kv_heads: config.num_key_value_heads as i32,
                head_dim: config.head_dim as i32,
                scale: (config.head_dim as f32).powf(-0.5),
                eps: config.rms_norm_eps,
            });
        }

        let markov_w1 = Embedding::from_weight(loader.load_tensor("markov_head.markov_w1.weight")?);
        let rnn_proj = Linear::from_weights(
            loader.load_tensor("markov_head.rnn_proj.weight")?,
            Some(loader.load_tensor("markov_head.rnn_proj.bias")?),
        );
        let hidden_out = Linear::from_weights(
            loader.load_tensor("markov_head.hidden_out.weight")?,
            Some(loader.load_tensor("markov_head.hidden_out.bias")?),
        );
        let m_dflare = loader
            .load_tensor("markov_head.dflare_norm.weight")?
            .astype(Dtype::Float32)?;
        let m_alpha = alpha_all
            .slice_axis(
                0,
                config.num_hidden_layers as i32,
                config.num_hidden_layers as i32 + 1,
            )?
            .reshape(&[config.target_layer_ids.len() as i32])?
            .astype(Dtype::Float32)?;

        Self::from_parts(
            config,
            layers,
            norm,
            mask_embed,
            markov_w1,
            rnn_proj,
            hidden_out,
            m_dflare,
            m_alpha,
            target_embed,
            target_embed_norm,
            target_lm_head,
        )
    }

    /// Constructs a synthetic in-memory DSpark drafter (used by unit tests).
    pub fn new_synthetic(
        config: Inkling2DSparkConfig,
        target_embed: MaybeQuantizedEmbedding,
        target_embed_norm: RmsNorm,
        target_lm_head: MaybeQuantizedLinear,
    ) -> Result<Self, MlxError> {
        let h = config.hidden_size as i32;
        let dq = (config.num_attention_heads * config.head_dim) as i32;
        let dkv = (config.num_key_value_heads * config.head_dim) as i32;
        let inter = config.intermediate_size as i32;
        let rank = config.markov_rank as i32;
        let n_taps = config.target_layer_ids.len() as i32;

        let fuse_weight = ops::random_normal(
            &[(config.num_hidden_layers + 1) as i32, n_taps],
            Dtype::Float32,
            0.0,
            0.2,
            None,
        )?;
        let alpha_all = ops::softmax_axis(&fuse_weight, -1, true)?;
        let mask_embed = ops::random_normal(&[h], Dtype::Float32, 0.0, 0.1, None)?;
        let norm = RmsNorm::from_weight(
            MlxArray::ones(&[h], Dtype::Float32)?,
            RmsNormConfig::standard(config.rms_norm_eps),
        )?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let alpha_f32 = alpha_all
                .slice_axis(0, i as i32, i as i32 + 1)?
                .reshape(&[n_taps])?;
            layers.push(DSparkLayer {
                q_proj: MaybeQuantizedLinear::Dense(Linear::new(h, dq, false)?),
                k_proj: MaybeQuantizedLinear::Dense(Linear::new(h, dkv, false)?),
                v_proj: MaybeQuantizedLinear::Dense(Linear::new(h, dkv, false)?),
                o_proj: MaybeQuantizedLinear::Dense(Linear::new(dq, h, false)?),
                k_proj_ctx: MaybeQuantizedLinear::Dense(Linear::new(h, dkv, false)?),
                v_proj_ctx: MaybeQuantizedLinear::Dense(Linear::new(h, dkv, false)?),
                q_norm: RmsNorm::from_weight(
                    MlxArray::ones(&[config.head_dim as i32], Dtype::Float32)?,
                    RmsNormConfig::standard(config.rms_norm_eps),
                )?,
                k_norm: RmsNorm::from_weight(
                    MlxArray::ones(&[config.head_dim as i32], Dtype::Float32)?,
                    RmsNormConfig::standard(config.rms_norm_eps),
                )?,
                k_norm_ctx: RmsNorm::from_weight(
                    MlxArray::ones(&[config.head_dim as i32], Dtype::Float32)?,
                    RmsNormConfig::standard(config.rms_norm_eps),
                )?,
                input_layernorm: RmsNorm::from_weight(
                    MlxArray::ones(&[h], Dtype::Float32)?,
                    RmsNormConfig::standard(config.rms_norm_eps),
                )?,
                post_attention_layernorm: RmsNorm::from_weight(
                    MlxArray::ones(&[h], Dtype::Float32)?,
                    RmsNormConfig::standard(config.rms_norm_eps),
                )?,
                dflare_norm_weight_f32: MlxArray::ones(&[h], Dtype::Float32)?,
                alpha_f32,
                gate_proj: MaybeQuantizedLinear::Dense(Linear::new(h, inter, false)?),
                up_proj: MaybeQuantizedLinear::Dense(Linear::new(h, inter, false)?),
                down_proj: MaybeQuantizedLinear::Dense(Linear::new(inter, h, false)?),
                n_heads: config.num_attention_heads as i32,
                n_kv_heads: config.num_key_value_heads as i32,
                head_dim: config.head_dim as i32,
                scale: (config.head_dim as f32).powf(-0.5),
                eps: config.rms_norm_eps,
            });
        }

        let markov_w1 = Embedding::from_weight(ops::random_normal(
            &[config.vocab_size as i32, rank],
            Dtype::Float32,
            0.0,
            0.1,
            None,
        )?);
        let rnn_proj = Linear::new(2 * rank + 2 * h, 3 * rank, true)?;
        let hidden_out = Linear::new(rank, h, true)?;
        let m_dflare = MlxArray::ones(&[h], Dtype::Float32)?;
        let m_alpha = alpha_all
            .slice_axis(
                0,
                config.num_hidden_layers as i32,
                config.num_hidden_layers as i32 + 1,
            )?
            .reshape(&[n_taps])?;

        Self::from_parts(
            config,
            layers,
            norm,
            mask_embed,
            markov_w1,
            rnn_proj,
            hidden_out,
            m_dflare,
            m_alpha,
            target_embed,
            target_embed_norm,
            target_lm_head,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        config: Inkling2DSparkConfig,
        layers: Vec<DSparkLayer>,
        norm: RmsNorm,
        mask_embed: MlxArray,
        markov_w1: Embedding,
        rnn_proj: Linear,
        hidden_out: Linear,
        m_dflare_f32: MlxArray,
        m_alpha_f32: MlxArray,
        target_embed: MaybeQuantizedEmbedding,
        target_embed_norm: RmsNorm,
        target_lm_head: MaybeQuantizedLinear,
    ) -> Result<Self, MlxError> {
        let (fold_weight, fold_bias) =
            Inkling2MarkovHead::fold_lm_head(&target_lm_head, &hidden_out)?;
        let vocab_bias_f32 = if config.unpadded_vocab_size < config.vocab_size {
            let mut v = vec![0.0f32; config.vocab_size];
            for slot in &mut v[config.unpadded_vocab_size..] {
                *slot = f32::NEG_INFINITY;
            }
            let arr = MlxArray::from_slice_f32(&v, &[config.vocab_size as i32])?;
            eval(&[&arr])?;
            Some(arr)
        } else {
            None
        };

        let markov_head = Inkling2MarkovHead {
            rank: config.markov_rank as i32,
            markov_w1,
            rnn_proj,
            hidden_out,
            dflare_norm_weight_f32: m_dflare_f32,
            alpha_f32: m_alpha_f32,
            eps: config.rms_norm_eps,
            softcap: config.final_logit_softcapping,
            vocab_bias_f32,
            fold_weight,
            fold_bias,
        };

        Ok(Self {
            config,
            layers,
            norm,
            mask_embed,
            markov_head,
            target_embed,
            target_embed_norm,
            target_lm_head,
        })
    }

    pub fn make_session(&self) -> DSparkSession {
        DSparkSession::new(self.config.num_hidden_layers)
    }

    /// Validates and ingests `committed_count` rows from the 4 target hidden taps:
    /// first 3 must be [`HiddenTapKind::AttnResVisit`] (`[5, 23, 41]` on 48-visit Inkling-2-Mini)
    /// and the 4th must be [`HiddenTapKind::PostFinalNorm`] (`48`).
    pub fn ingest_taps(
        &self,
        taps: &[HiddenTap],
        committed_count: usize,
        session: &mut DSparkSession,
    ) -> Result<(), MlxError> {
        if committed_count == 0 {
            return Ok(());
        }
        let expected_taps = self.config.target_layer_ids.len();
        if taps.len() != expected_taps {
            return Err(MlxError::InvalidArg(format!(
                "Inkling2DSparkDrafter expected {expected_taps} hidden taps, got {}",
                taps.len()
            )));
        }
        // Strictly validate tap kind separation: first N-1 are AttnResVisit, last is PostFinalNorm.
        for (idx, tap) in taps.iter().enumerate() {
            let expected_kind = if idx + 1 == expected_taps {
                HiddenTapKind::PostFinalNorm
            } else {
                HiddenTapKind::AttnResVisit
            };
            if tap.kind != expected_kind {
                return Err(MlxError::InvalidArg(format!(
                    "DSpark tap[{idx}] expected kind {expected_kind:?}, got {:?}",
                    tap.kind
                )));
            }
            if let Some(src) = tap.source_index
                && src != self.config.target_layer_ids[idx]
            {
                return Err(MlxError::InvalidArg(format!(
                    "DSpark tap[{idx}] expected source_index {}, got {src}",
                    self.config.target_layer_ids[idx]
                )));
            }
        }

        let slots = self.config.context_slots();
        let take_start = committed_count.saturating_sub(slots);
        let take_len = committed_count - take_start;
        let rope_base = (session.fed + take_start) as i32;

        let mut parts: Vec<MlxArray> = Vec::with_capacity(expected_taps);
        for tap in taps {
            let sliced = tap
                .tensor
                .slice_axis(1, take_start as i32, committed_count as i32)?;
            parts.push(sliced);
        }
        let p_refs: Vec<&MlxArray> = parts.iter().collect();
        let raw_ctx = ops::concatenate(&p_refs, -1)?; // [1, take_len, T * H]

        // Refresh Markov head's newest committed context feature row.
        let last_row = raw_ctx.slice_axis(1, (take_len - 1) as i32, take_len as i32)?;
        session.last_f_rnn = Some(self.markov_head.compute_rows_f(&last_row)?);

        // Project context K/V for each layer and maintain newest `slots` (`1023`) chronological keys.
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let (ck, cv) = layer.project_context_kv(&raw_ctx, rope_base, self.config.rope_theta)?;
            let (new_k, new_v) = match (&session.ctx_k[l_idx], &session.ctx_v[l_idx]) {
                (Some(old_k), Some(old_v)) => {
                    let cat_k = ops::concatenate(&[old_k, &ck], 2)?;
                    let cat_v = ops::concatenate(&[old_v, &cv], 2)?;
                    let tot = cat_k.dim(2) as usize;
                    if tot > slots {
                        let drop = (tot - slots) as i32;
                        (
                            cat_k.slice_axis(2, drop, tot as i32)?,
                            cat_v.slice_axis(2, drop, tot as i32)?,
                        )
                    } else {
                        (cat_k, cat_v)
                    }
                }
                _ => (ck, cv),
            };
            session.ctx_k[l_idx] = Some(new_k);
            session.ctx_v[l_idx] = Some(new_v);
        }

        session.fed += committed_count;
        Ok(())
    }

    fn forward_block_hidden_inner(
        &self,
        anchor_tok: u32,
        perturb_slot: Option<(usize, &MlxArray)>,
        session: &DSparkSession,
    ) -> Result<MlxArray, MlxError> {
        let block = self.config.block_size;
        let anchor_arr = MlxArray::from_slice_u32(&[anchor_tok], &[1, 1])?;
        let anchor_emb = self
            .target_embed_norm
            .forward(&self.target_embed.forward(&anchor_arr)?)?; // [1, 1, H]
        let dtype = anchor_emb.dtype();
        let h_dim = anchor_emb.dim(2);
        let mask_row = self.mask_embed.astype(dtype)?.reshape(&[1, 1, h_dim])?;

        let mut slots: Vec<MlxArray> = Vec::with_capacity(block);
        slots.push(anchor_emb);
        for s in 1..block {
            if let Some((ps, delta)) = perturb_slot
                && ps == s
            {
                slots.push(mask_row.add(&delta.astype(dtype)?)?);
            } else {
                slots.push(mask_row.clone());
            }
        }
        let s_refs: Vec<&MlxArray> = slots.iter().collect();
        let mut h = ops::concatenate(&s_refs, 1)?; // [1, block, H]
        let query_offset = session.fed as i32;

        for (l_idx, layer) in self.layers.iter().enumerate() {
            h = layer.forward_block(
                &h,
                session.ctx_k[l_idx].as_ref(),
                session.ctx_v[l_idx].as_ref(),
                query_offset,
                self.config.rope_theta,
            )?;
        }
        let normed = self.norm.forward(&h)?;
        // Only the `block_size - 1` mask positions propose drafts (anchor sits at slot 0).
        normed.slice_axis(1, 1, block as i32)
    }

    /// Test helper exposing normalized draft hidden states `[1, block_size - 1, H]`
    /// with optional perturbation at block position `slot` (`1..block_size`) to verify
    /// bidirectional attention.
    pub fn forward_block_hidden_for_test(
        &self,
        anchor_tok: u32,
        perturb_slot: Option<(usize, &MlxArray)>,
        session: &DSparkSession,
    ) -> Result<MlxArray, MlxError> {
        self.forward_block_hidden_inner(anchor_tok, perturb_slot, session)
    }

    /// Test helper returning the per-step Markov-adjusted, softcapped, tail-masked logits
    /// `[steps, vocab_size]` under greedy autoregressive feedback.
    pub fn propose_step_logits_for_test(
        &self,
        anchor_tok: u32,
        session: &DSparkSession,
        steps: usize,
    ) -> Result<MlxArray, MlxError> {
        let k = steps.min(self.config.max_draft_tokens()).max(1);
        let draft_hidden = self.forward_block_hidden_inner(anchor_tok, None, session)?;
        let hid_k = draft_hidden.slice_axis(1, 0, k as i32)?;
        let base_logits = self.target_lm_head.forward(&hid_k)?; // [1, k, V]
        let rows_f = match &session.last_f_rnn {
            Some(f) => f.clone(),
            None => MlxArray::zeros(&[1, self.config.hidden_size as i32], hid_k.dtype())?,
        };
        let mut state = MlxArray::zeros(&[1, self.markov_head.rank], hid_k.dtype())?;
        let mut prev = MlxArray::from_slice_u32(&[anchor_tok], &[1])?;
        let mut out_rows: Vec<MlxArray> = Vec::with_capacity(k);

        for step in 0..k {
            let bl = base_logits
                .slice_axis(1, step as i32, step as i32 + 1)?
                .reshape(&[1, self.config.vocab_size as i32])?;
            let dh = hid_k
                .slice_axis(1, step as i32, step as i32 + 1)?
                .reshape(&[1, self.config.hidden_size as i32])?;
            let (step_logits, next_state) =
                self.markov_head
                    .apply_step_logits(&bl, &dh, &rows_f, &prev, &state)?;
            state = next_state;
            prev = ops::argmax_axis(&step_logits, -1, false)?
                .reshape(&[1])?
                .astype(Dtype::UInt32)?;
            out_rows.push(step_logits);
        }
        let refs: Vec<&MlxArray> = out_rows.iter().collect();
        ops::concatenate(&refs, 0)
    }

    /// Runs a full bidirectional DSpark block + autoregressive RNN Markov head proposal round.
    pub fn propose_drafts(
        &self,
        anchor_tok: u32,
        max_drafts: usize,
        history_gpu: Option<&MlxArray>,
        sampling: &GpuSamplingConfig,
        rng_keys: &[MlxArray],
        session: &DSparkSession,
    ) -> Result<GenericDraftOutput, MlxError> {
        let k = max_drafts.min(self.config.max_draft_tokens());
        if k == 0 {
            return Ok(GenericDraftOutput {
                tokens: Vec::new(),
                densities: Vec::new(),
            });
        }
        let draft_hidden = self.forward_block_hidden_inner(anchor_tok, None, session)?;
        let hid_k = draft_hidden.slice_axis(1, 0, k as i32)?;
        let base_logits = self.target_lm_head.forward(&hid_k)?; // [1, k, V]

        let rows_f = match &session.last_f_rnn {
            Some(f) => f.clone(),
            None => MlxArray::zeros(&[1, self.config.hidden_size as i32], hid_k.dtype())?,
        };
        let mut state = MlxArray::zeros(&[1, self.markov_head.rank], hid_k.dtype())?;
        let mut prev = MlxArray::from_slice_u32(&[anchor_tok], &[1])?;

        let is_greedy = sampling.temperature <= 1e-5;
        let has_penalties = (sampling.repetition_penalty - 1.0).abs() >= 1e-6
            || sampling.presence_penalty.abs() >= 1e-7
            || sampling.frequency_penalty.abs() >= 1e-7;

        let mut tokens: Vec<MlxArray> = Vec::with_capacity(k);
        let mut densities: Vec<GenericDraftDensity> = Vec::with_capacity(k);

        for step in 0..k {
            let bl = base_logits
                .slice_axis(1, step as i32, step as i32 + 1)?
                .reshape(&[1, self.config.vocab_size as i32])?;
            let dh = hid_k
                .slice_axis(1, step as i32, step as i32 + 1)?
                .reshape(&[1, self.config.hidden_size as i32])?;
            let (step_logits, next_state) =
                self.markov_head
                    .apply_step_logits(&bl, &dh, &rows_f, &prev, &state)?;
            state = next_state;

            let step_hist = if has_penalties {
                let mut parts: Vec<MlxArray> = Vec::new();
                if let Some(h) = history_gpu {
                    parts.push(h.reshape(&[h.size() as i32])?.astype(Dtype::Int32)?);
                }
                for t in &tokens {
                    parts.push(t.reshape(&[1])?.astype(Dtype::Int32)?);
                }
                if parts.is_empty() {
                    None
                } else if parts.len() == 1 {
                    Some(parts.pop().unwrap())
                } else {
                    let refs: Vec<&MlxArray> = parts.iter().collect();
                    Some(ops::concatenate(&refs, 0)?)
                }
            } else {
                None
            };

            if is_greedy {
                let tok = gpu_sample(&step_logits, step_hist.as_ref(), sampling, None)?
                    .reshape(&[1])?
                    .astype(Dtype::UInt32)?;
                prev = tok.clone();
                tokens.push(tok);
                densities.push(GenericDraftDensity::Greedy);
            } else {
                let rng = rng_keys.get(step);
                let res =
                    gpu_sample_with_density(&step_logits, step_hist.as_ref(), sampling, rng)?;
                let tok = res.tokens.reshape(&[1])?.astype(Dtype::UInt32)?;
                prev = tok.clone();
                tokens.push(tok);
                if let (Some(ids), Some(ld)) = (res.topk_ids, res.topk_log_density) {
                    densities.push(GenericDraftDensity::TopK {
                        ids,
                        log_density: ld,
                    });
                } else {
                    let scaled = step_logits
                        .astype(Dtype::Float32)?
                        .div(&MlxArray::from_f32(sampling.temperature.max(1e-6)))?;
                    let lse = ops::logsumexp_axis(&scaled, -1, true)?;
                    densities.push(GenericDraftDensity::Full {
                        log_density: scaled.sub(&lse)?,
                    });
                }
            }
        }

        Ok(GenericDraftOutput { tokens, densities })
    }
}

// ============================================================================
// DeepSeek-V4.1 Bidirectional DSpark Drafter (`3rd/omlx/omlx/patches/deepseek_v41/dspark.py`
// & `3rd/omlx/omlx/patches/mlx_lm_mtp/deepseek_v4_dspark.py`)
// ============================================================================

use crate::models::deepseek_v41::{
    DeepSeekV41MoE, apply_rope_v41, extract_wo_a_weight_3d, hc_mixes_v41, hc_post_v41, hc_pre_v41,
    linear_forward_v41, rms_norm_v41,
};

/// Configuration for the embedded `DeepSeek-V4.1 Flash` bidirectional DSpark drafter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepSeekV41DSparkConfig {
    pub dim: usize,
    pub vocab_size: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub norm_eps: f32,
    pub rope_theta: f32,
    pub window_size: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub dspark_block_size: usize,
    pub dspark_noise_token_id: u32,
    pub dspark_target_layer_ids: Vec<usize>,
    pub dspark_markov_rank: usize,
    pub n_mtp_layers: usize,
    pub dspark_n_routed_experts: usize,
    pub dspark_n_activated_experts: usize,
    pub moe_inter_dim: usize,
    pub score_func: String,
    pub gate_temp: f32,
    pub norm_topk_prob: bool,
    pub route_scale: f32,
    pub swiglu_limit: f32,
}

/// Physical-ring context KV owned by one DeepSeek-V4.1 DSpark decoder stage
/// (`deepseek_v4_dspark.py:47-113`).
///
/// Only committed target hidden states are appended here; draft-block KV **never** enters
/// this ring. Once full, entries reside in physical `abs_pos % max_size` order.
#[derive(Debug, Clone)]
pub struct DSparkContextRing {
    pub max_size: usize,
    pub offset: usize,
    /// `[1, 1, <= max_size, head_dim]`
    pub keys: Option<MlxArray>,
}

impl DSparkContextRing {
    pub fn new(max_size: usize) -> Self {
        Self {
            max_size: max_size.max(1),
            offset: 0,
            keys: None,
        }
    }

    fn chronological(&self, value: &MlxArray) -> Result<MlxArray, MlxError> {
        let len = value.dim(2) as usize;
        if len < self.max_size || self.offset <= self.max_size {
            return Ok(value.clone());
        }
        let cutoff = self.offset % self.max_size;
        if cutoff == 0 {
            return Ok(value.clone());
        }
        let tail = value.slice_axis(2, cutoff as i32, len as i32)?;
        let head = value.slice_axis(2, 0, cutoff as i32)?;
        ops::concatenate(&[&tail, &head], 2)
    }

    fn physical(&self, value: &MlxArray, offset: usize) -> Result<MlxArray, MlxError> {
        let len = value.dim(2) as usize;
        if len < self.max_size {
            return Ok(value.clone());
        }
        let cutoff = offset % self.max_size;
        if cutoff == 0 {
            return Ok(value.clone());
        }
        let split = self.max_size - cutoff;
        let tail = value.slice_axis(2, split as i32, len as i32)?;
        let head = value.slice_axis(2, 0, split as i32)?;
        ops::concatenate(&[&tail, &head], 2)
    }

    pub fn append(
        &mut self,
        new_keys: &MlxArray,
        start_offset: Option<usize>,
    ) -> Result<(), MlxError> {
        let length = new_keys.dim(2) as usize;
        if let Some(start) = start_offset {
            if self.keys.is_none() {
                self.offset = start;
            } else if self.offset != start {
                return Err(MlxError::InvalidArg(format!(
                    "DSparkContextRing non-contiguous append: cache={}, append={start}",
                    self.offset
                )));
            }
        }
        let mut next_keys = match &self.keys {
            None => new_keys.clone(),
            Some(prev) => {
                let chrono = self.chronological(prev)?;
                ops::concatenate(&[&chrono, new_keys], 2)?
            }
        };
        let next_offset = self.offset + length;
        let cur_len = next_keys.dim(2) as usize;
        if cur_len > self.max_size {
            let start_idx = (cur_len - self.max_size) as i32;
            next_keys = next_keys.slice_axis(2, start_idx, cur_len as i32)?;
        }
        self.keys = Some(self.physical(&next_keys, next_offset)?);
        self.offset = next_offset;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.offset = 0;
        self.keys = None;
    }
}

/// Per-request state for [`DeepSeekV41DSparkDrafter`], implementing [`SpeculativeDraftState`].
#[derive(Debug, Clone)]
pub struct DeepSeekV41DSparkState {
    pub rings: Vec<DSparkContextRing>,
}

impl DeepSeekV41DSparkState {
    pub fn new(num_stages: usize, window_size: usize) -> Self {
        Self {
            rings: (0..num_stages)
                .map(|_| DSparkContextRing::new(window_size))
                .collect(),
        }
    }

    pub fn offset(&self) -> usize {
        self.rings.first().map_or(0, |r| r.offset)
    }

    pub fn reset(&mut self) {
        for r in &mut self.rings {
            r.reset();
        }
    }
}

impl SpeculativeDraftState for DeepSeekV41DSparkState {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        for r in &self.rings {
            if let Some(k) = &r.keys {
                out.push(k);
            }
        }
    }
}

/// Non-causal bidirectional MLA attention for one DeepSeek-V4.1 DSpark stage (`dspark.py:19-95`).
#[derive(Debug, Clone)]
pub struct DeepSeekV41DSparkAttention {
    pub attn_sink: MlxArray, // [n_heads] Float32
    pub wq_a: MaybeQuantizedLinear,
    pub q_norm_weight: MlxArray,
    pub wq_b: MaybeQuantizedLinear,
    pub wkv: MaybeQuantizedLinear,
    pub kv_norm_weight: MlxArray,
    pub wo_a: MaybeQuantizedLinear,
    pub wo_b: MaybeQuantizedLinear,
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
}

impl DeepSeekV41DSparkAttention {
    pub fn append_context(
        &self,
        main_x: &MlxArray,
        ring: &mut DSparkContextRing,
        start_offset: Option<usize>,
    ) -> Result<(), MlxError> {
        let start = start_offset.unwrap_or(ring.offset);
        let length = main_x.dim(1) as usize;
        let positions: Vec<i64> = (start..start + length).map(|p| p as i64).collect();
        let kv_normed = rms_norm_v41(
            &linear_forward_v41(&self.wkv, main_x)?,
            &self.kv_norm_weight,
            self.norm_eps,
        )?;
        let kv = apply_rope_v41(
            &kv_normed,
            &positions,
            self.rope_head_dim,
            self.rope_theta,
            self.rope_theta,
            0,
            1.0,
            32,
            1,
            false,
            false,
        )?;
        // Store as `[1, 1, length, head_dim]`.
        let kv4 = kv.expand_dims(1)?;
        ring.append(&kv4, start_offset)
    }

    /// Runs bidirectional block attention over `[committed_context_ring, draft_block]` with
    /// FP32 SDPA + learnable `attn_sink` + inverse RoPE + LoRA grouped `wo_a`/`wo_b`.
    /// Never writes draft KV into `ring`.
    pub fn forward_bidirectional(
        &self,
        x: &MlxArray,
        ring: &DSparkContextRing,
    ) -> Result<MlxArray, MlxError> {
        let batch = x.dim(0);
        let length = x.dim(1) as usize;
        let positions: Vec<i64> = (ring.offset..ring.offset + length)
            .map(|p| p as i64)
            .collect();

        let qr = rms_norm_v41(
            &linear_forward_v41(&self.wq_a, x)?,
            &self.q_norm_weight,
            self.norm_eps,
        )?;
        let q = apply_rope_v41(
            &linear_forward_v41(&self.wq_b, &qr)?.reshape(&[
                batch,
                length as i32,
                self.n_heads as i32,
                self.head_dim as i32,
            ])?,
            &positions,
            self.rope_head_dim,
            self.rope_theta,
            self.rope_theta,
            0,
            1.0,
            32,
            1,
            false,
            false,
        )?;

        let draft_kv = apply_rope_v41(
            &rms_norm_v41(
                &linear_forward_v41(&self.wkv, x)?,
                &self.kv_norm_weight,
                self.norm_eps,
            )?,
            &positions,
            self.rope_head_dim,
            self.rope_theta,
            self.rope_theta,
            0,
            1.0,
            32,
            1,
            false,
            false,
        )?; // [1, length, head_dim]

        let kv = match &ring.keys {
            Some(ctx) => {
                let ctx3 = ctx.squeeze_axis(1)?; // [1, ctx_len, head_dim]
                ops::concatenate(&[&ctx3, &draft_kv], 1)?
            }
            None => draft_kv,
        };

        // Exact FP32 bidirectional SDPA (`mask_mode = ""`, no causal mask!) with `attn_sink`
        // (`dspark.py:76-87`).
        let q_sdpa = q.astype(Dtype::Float32)?.transpose_axes(&[0, 2, 1, 3])?;
        let kv_sdpa = kv.expand_dims(1)?.astype(Dtype::Float32)?;
        let sink_f32 = self.attn_sink.astype(Dtype::Float32)?;
        let scale = (self.head_dim as f32).powf(-0.5);
        let sdpa_out = fast::scaled_dot_product_attention(
            &q_sdpa,
            &kv_sdpa,
            &kv_sdpa,
            scale,
            "",
            None,
            Some(&sink_f32),
        )?
        .transpose_axes(&[0, 2, 1, 3])?
        .astype(q.dtype())?;

        // Inverse RoPE + LoRA grouped output projection (`dspark.py:88-94`).
        let unrotated = apply_rope_v41(
            &sdpa_out,
            &positions,
            self.rope_head_dim,
            self.rope_theta,
            self.rope_theta,
            0,
            1.0,
            32,
            1,
            false,
            true,
        )?;
        let group_dim = (self.n_heads * self.head_dim / self.o_groups) as i32;
        let grouped = unrotated
            .reshape(&[batch, length as i32, self.o_groups as i32, group_dim])?
            .astype(Dtype::Float32)?;
        let wo_a_3d = extract_wo_a_weight_3d(&self.wo_a, self.o_groups, self.o_lora_rank)?
            .astype(Dtype::Float32)?;
        let mid = ops::einsum("bsgd,grd->bsgr", &[&grouped, &wo_a_3d])?
            .reshape(&[batch, length as i32, (self.o_groups * self.o_lora_rank) as i32])?
            .astype(x.dtype())?;
        linear_forward_v41(&self.wo_b, &mid)
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        out.push(&self.attn_sink);
        self.wq_a.collect_eval_arrays(out);
        out.push(&self.q_norm_weight);
        self.wq_b.collect_eval_arrays(out);
        self.wkv.collect_eval_arrays(out);
        out.push(&self.kv_norm_weight);
        self.wo_a.collect_eval_arrays(out);
        self.wo_b.collect_eval_arrays(out);
    }
}

/// DeepSeek-V4.1 DSpark Markov bias head (`dspark.py:97-109`).
#[derive(Debug, Clone)]
pub struct DeepSeekV41DSparkMarkovHead {
    pub embed: MaybeQuantizedEmbedding,
    pub head: MaybeQuantizedLinear,
}

impl DeepSeekV41DSparkMarkovHead {
    pub fn forward(&self, token_ids: &MlxArray) -> Result<(MlxArray, MlxArray), MlxError> {
        let emb = self.embed.forward(token_ids)?;
        let bias = linear_forward_v41(&self.head, &emb)?;
        Ok((bias, emb))
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.embed.collect_eval_arrays(out);
        self.head.collect_eval_arrays(out);
    }
}

/// DeepSeek-V4.1 DSpark confidence head (`dspark.py:111-118`).
#[derive(Debug, Clone)]
pub struct DeepSeekV41DSparkConfidenceHead {
    pub proj: MaybeQuantizedLinear,
}

impl DeepSeekV41DSparkConfidenceHead {
    pub fn forward(&self, h: &MlxArray, markov_emb: &MlxArray) -> Result<MlxArray, MlxError> {
        let joined = ops::concatenate(&[h, markov_emb], -1)?.astype(Dtype::Float32)?;
        linear_forward_v41(&self.proj, &joined)?
            .astype(Dtype::Float32)?
            .squeeze_axis(-1)
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.proj.collect_eval_arrays(out);
    }
}

/// One single-pass mHC bidirectional stage inside [`DeepSeekV41DSparkDrafter`] (`dspark.py:121-155`).
#[derive(Debug, Clone)]
pub struct DeepSeekV41DSparkStage {
    pub attn: DeepSeekV41DSparkAttention,
    pub ffn: DeepSeekV41MoE,
    pub attn_norm_weight: MlxArray,
    pub ffn_norm_weight: MlxArray,
    pub hc_attn_fn: MlxArray,
    pub hc_attn_base: MlxArray,
    pub hc_attn_scale: MlxArray,
    pub hc_ffn_fn: MlxArray,
    pub hc_ffn_base: MlxArray,
    pub hc_ffn_scale: MlxArray,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub norm_eps: f32,
}

impl DeepSeekV41DSparkStage {
    pub fn forward(
        &self,
        h: &MlxArray,
        pre: &MlxArray,
        ring: &DSparkContextRing,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let (ap, ao, ac) = hc_mixes_v41(
            h,
            &self.hc_attn_fn,
            &self.hc_attn_scale,
            &self.hc_attn_base,
            self.hc_mult,
            self.norm_eps,
            self.hc_eps,
            self.hc_sinkhorn_iters,
        )?;
        let x_attn = rms_norm_v41(&hc_pre_v41(h, pre)?, &self.attn_norm_weight, self.norm_eps)?;
        let attn_out = self.attn.forward_bidirectional(&x_attn, ring)?;
        let h_mid = hc_post_v41(&attn_out, h, &ao, &ac)?;

        let (fp, fo, fc) = hc_mixes_v41(
            &h_mid,
            &self.hc_ffn_fn,
            &self.hc_ffn_scale,
            &self.hc_ffn_base,
            self.hc_mult,
            self.norm_eps,
            self.hc_eps,
            self.hc_sinkhorn_iters,
        )?;
        let x_ffn = rms_norm_v41(&hc_pre_v41(&h_mid, &ap)?, &self.ffn_norm_weight, self.norm_eps)?;
        let (ffn_out, _) = self.ffn.forward(&x_ffn, None, false)?;
        let h_out = hc_post_v41(&ffn_out, &h_mid, &fo, &fc)?;
        Ok((h_out, fp))
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.attn.collect_eval_arrays(out);
        self.ffn.collect_eval_arrays(out);
        out.push(&self.attn_norm_weight);
        out.push(&self.ffn_norm_weight);
        out.push(&self.hc_attn_fn);
        out.push(&self.hc_attn_base);
        out.push(&self.hc_attn_scale);
        out.push(&self.hc_ffn_fn);
        out.push(&self.hc_ffn_base);
        out.push(&self.hc_ffn_scale);
    }
}

/// Embedded bidirectional DSpark speculative drafter for `DeepSeek-V4.1 Flash`
/// (`3rd/omlx/omlx/patches/deepseek_v41/dspark.py`).
#[derive(Debug, Clone)]
pub struct DeepSeekV41DSparkDrafter {
    pub config: DeepSeekV41DSparkConfig,
    pub main_proj: MaybeQuantizedLinear,
    pub main_norm_weight: MlxArray,
    pub stages: Vec<DeepSeekV41DSparkStage>,
    pub final_norm_weight: MlxArray,
    pub markov_head: DeepSeekV41DSparkMarkovHead,
    pub confidence_head: DeepSeekV41DSparkConfidenceHead,
}

impl DeepSeekV41DSparkDrafter {
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        config: DeepSeekV41DSparkConfig,
        main_proj: MaybeQuantizedLinear,
        main_norm_weight: MlxArray,
        stages: Vec<DeepSeekV41DSparkStage>,
        final_norm_weight: MlxArray,
        markov_head: DeepSeekV41DSparkMarkovHead,
        confidence_head: DeepSeekV41DSparkConfidenceHead,
    ) -> Self {
        Self {
            config,
            main_proj,
            main_norm_weight,
            stages,
            final_norm_weight,
            markov_head,
            confidence_head,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_from_loader<F>(
        loader: &SafetensorsLoader,
        prefix: &str,
        config: DeepSeekV41DSparkConfig,
        load_moe: F,
    ) -> Result<Self, MlxError>
    where
        F: Fn(
            &SafetensorsLoader,
            &str,
            usize,
            usize,
            &str,
            f32,
            bool,
            f32,
            f32,
        ) -> Result<DeepSeekV41MoE, MlxError>,
    {
        let p0 = format!("{prefix}mtp.0");
        let main_proj = loader.load_linear(&format!("{p0}.main_proj"))?;
        let main_norm_weight = loader.load_tensor(&format!("{p0}.main_norm.weight"))?;

        let mut stages = Vec::with_capacity(config.n_mtp_layers);
        for s in 0..config.n_mtp_layers {
            let sp = format!("{prefix}mtp.{s}");
            let ap = format!("{sp}.attn");
            let attn = DeepSeekV41DSparkAttention {
                attn_sink: loader
                    .load_tensor_opt(&format!("{ap}.attn_sink"))?
                    .unwrap_or(MlxArray::zeros(&[config.n_heads as i32], Dtype::Float32)?),
                wq_a: loader.load_linear(&format!("{ap}.wq_a"))?,
                q_norm_weight: loader.load_tensor(&format!("{ap}.q_norm.weight"))?,
                wq_b: loader.load_linear(&format!("{ap}.wq_b"))?,
                wkv: loader.load_linear(&format!("{ap}.wkv"))?,
                kv_norm_weight: loader.load_tensor(&format!("{ap}.kv_norm.weight"))?,
                wo_a: loader.load_linear(&format!("{ap}.wo_a"))?,
                wo_b: loader.load_linear(&format!("{ap}.wo_b"))?,
                n_heads: config.n_heads,
                head_dim: config.head_dim,
                rope_head_dim: config.rope_head_dim,
                o_groups: config.o_groups,
                o_lora_rank: config.o_lora_rank,
                rope_theta: config.rope_theta,
                norm_eps: config.norm_eps,
            };
            let ffn = load_moe(
                loader,
                &format!("{sp}.ffn"),
                config.dspark_n_routed_experts,
                config.dspark_n_activated_experts,
                &config.score_func,
                config.gate_temp,
                config.norm_topk_prob,
                config.route_scale,
                config.swiglu_limit,
            )?;
            stages.push(DeepSeekV41DSparkStage {
                attn,
                ffn,
                attn_norm_weight: loader.load_tensor(&format!("{sp}.attn_norm.weight"))?,
                ffn_norm_weight: loader.load_tensor(&format!("{sp}.ffn_norm.weight"))?,
                hc_attn_fn: loader.load_tensor(&format!("{sp}.hc_attn_fn"))?,
                hc_attn_base: loader.load_tensor(&format!("{sp}.hc_attn_base"))?,
                hc_attn_scale: loader.load_tensor(&format!("{sp}.hc_attn_scale"))?,
                hc_ffn_fn: loader.load_tensor(&format!("{sp}.hc_ffn_fn"))?,
                hc_ffn_base: loader.load_tensor(&format!("{sp}.hc_ffn_base"))?,
                hc_ffn_scale: loader.load_tensor(&format!("{sp}.hc_ffn_scale"))?,
                hc_mult: config.hc_mult,
                hc_sinkhorn_iters: config.hc_sinkhorn_iters,
                hc_eps: config.hc_eps,
                norm_eps: config.norm_eps,
            });
        }

        let pf = format!("{prefix}mtp.{}", config.n_mtp_layers - 1);
        let final_norm_weight = loader.load_tensor(&format!("{pf}.norm.weight"))?;
        let markov_head = DeepSeekV41DSparkMarkovHead {
            embed: loader.load_embedding(&format!("{pf}.markov_head.embed"))?,
            head: loader.load_linear(&format!("{pf}.markov_head.head"))?,
        };
        let confidence_head = DeepSeekV41DSparkConfidenceHead {
            proj: loader.load_linear(&format!("{pf}.confidence_head.proj"))?,
        };

        Ok(Self {
            config,
            main_proj,
            main_norm_weight,
            stages,
            final_norm_weight,
            markov_head,
            confidence_head,
        })
    }

    pub fn make_state(&self) -> DeepSeekV41DSparkState {
        DeepSeekV41DSparkState::new(self.stages.len(), self.config.window_size)
    }

    pub fn append_context_taps(
        &self,
        main_hidden: &MlxArray,
        state: &mut DeepSeekV41DSparkState,
        start_offset: Option<usize>,
    ) -> Result<(), MlxError> {
        let projected = rms_norm_v41(
            &linear_forward_v41(&self.main_proj, main_hidden)?,
            &self.main_norm_weight,
            self.config.norm_eps,
        )?;
        for (stage, ring) in self.stages.iter().zip(state.rings.iter_mut()) {
            stage.attn.append_context(&projected, ring, start_offset)?;
        }
        Ok(())
    }

    /// Computes parallel bidirectional draft hidden states `[1, width, dim]` without
    /// modifying `state` (committed context rings remain untouched).
    pub fn proposal_hidden(
        &self,
        anchor_tok: u32,
        draft_len: usize,
        embed: &MaybeQuantizedEmbedding,
        state: &DeepSeekV41DSparkState,
        perturb_slot: Option<(usize, &MlxArray)>,
    ) -> Result<MlxArray, MlxError> {
        let width = draft_len.clamp(1, self.config.dspark_block_size.max(1));
        let mut ids = vec![self.config.dspark_noise_token_id as i32; width];
        ids[0] = anchor_tok as i32;
        let ids_arr = MlxArray::from_slice_i32(&ids, &[1, width as i32])?;
        let mut emb = embed.forward(&ids_arr)?; // [1, width, dim]
        if let Some((slot, delta)) = perturb_slot
            && slot < width
        {
            let before = if slot > 0 {
                Some(emb.slice_axis(1, 0, slot as i32)?)
            } else {
                None
            };
            let cur = emb
                .slice_axis(1, slot as i32, (slot + 1) as i32)?
                .add(&delta.astype(emb.dtype())?)?;
            let after = if slot + 1 < width {
                Some(emb.slice_axis(1, (slot + 1) as i32, width as i32)?)
            } else {
                None
            };
            let mut parts: Vec<MlxArray> = Vec::with_capacity(3);
            if let Some(b) = before {
                parts.push(b);
            }
            parts.push(cur);
            if let Some(a) = after {
                parts.push(a);
            }
            let refs: Vec<&MlxArray> = parts.iter().collect();
            emb = ops::concatenate(&refs, 1)?;
        }

        let hc_mult = self.config.hc_mult as i32;
        let mut h = ops::repeat_axis(&emb.expand_dims(-2)?, hc_mult, -2)?;
        let mut pre_init = vec![0.0f32; self.config.hc_mult];
        pre_init[0] = 1.0;
        let mut pre = ops::broadcast_to(
            &MlxArray::from_slice_f32(&pre_init, &[1, 1, hc_mult])?,
            &[1, width as i32, hc_mult],
        )?;

        for (stage, ring) in self.stages.iter().zip(state.rings.iter()) {
            let (nh, np) = stage.forward(&h, &pre, ring)?;
            h = nh;
            pre = np;
        }
        hc_pre_v41(&h, &pre)
    }

    /// Runs a full bidirectional DSpark proposal block + autoregressive Markov bias loop +
    /// confidence scoring (`dspark.py:202-220`), returning `(GenericDraftOutput, confidence)`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_drafts(
        &self,
        anchor_tok: u32,
        max_drafts: usize,
        embed: &MaybeQuantizedEmbedding,
        lm_head: &MaybeQuantizedLinear,
        history_gpu: Option<&MlxArray>,
        sampling: &GpuSamplingConfig,
        rng_keys: &[MlxArray],
        state: &DeepSeekV41DSparkState,
    ) -> Result<(GenericDraftOutput, MlxArray), MlxError> {
        let k = max_drafts.min(self.config.dspark_block_size);
        if k == 0 {
            return Ok((
                GenericDraftOutput {
                    tokens: Vec::new(),
                    densities: Vec::new(),
                },
                MlxArray::zeros(&[1, 0], Dtype::Float32)?,
            ));
        }

        let h = self.proposal_hidden(anchor_tok, k, embed, state, None)?; // [1, k, dim]
        let normed = rms_norm_v41(&h, &self.final_norm_weight, self.config.norm_eps)?;
        let base_logits = linear_forward_v41(lm_head, &normed)?; // [1, k, V]

        let is_greedy = sampling.temperature <= 1e-5;
        let has_penalties = (sampling.repetition_penalty - 1.0).abs() >= 1e-6
            || sampling.presence_penalty.abs() >= 1e-7
            || sampling.frequency_penalty.abs() >= 1e-7;

        let mut prev = MlxArray::from_slice_i32(&[anchor_tok as i32], &[1])?;
        let mut tokens: Vec<MlxArray> = Vec::with_capacity(k);
        let mut densities: Vec<GenericDraftDensity> = Vec::with_capacity(k);
        let mut markov_embs: Vec<MlxArray> = Vec::with_capacity(k);

        for step in 0..k {
            let bl = base_logits
                .slice_axis(1, step as i32, (step + 1) as i32)?
                .reshape(&[1, self.config.vocab_size as i32])?
                .astype(Dtype::Float32)?;
            let (bias, memb) = self.markov_head.forward(&prev)?; // bias: [1, V], memb: [1, rank]
            let step_logits = bl.add(&bias.astype(Dtype::Float32)?)?;
            markov_embs.push(memb.expand_dims(1)?); // [1, 1, rank]

            let step_hist = if has_penalties {
                let mut parts: Vec<MlxArray> = Vec::new();
                if let Some(hg) = history_gpu {
                    parts.push(hg.reshape(&[hg.size() as i32])?.astype(Dtype::Int32)?);
                }
                for t in &tokens {
                    parts.push(t.reshape(&[1])?.astype(Dtype::Int32)?);
                }
                if parts.is_empty() {
                    None
                } else if parts.len() == 1 {
                    Some(parts.pop().unwrap())
                } else {
                    let refs: Vec<&MlxArray> = parts.iter().collect();
                    Some(ops::concatenate(&refs, 0)?)
                }
            } else {
                None
            };

            if is_greedy {
                let tok = gpu_sample(&step_logits, step_hist.as_ref(), sampling, None)?
                    .reshape(&[1])?
                    .astype(Dtype::UInt32)?;
                prev = tok.astype(Dtype::Int32)?;
                tokens.push(tok);
                densities.push(GenericDraftDensity::Greedy);
            } else {
                let rng = rng_keys.get(step);
                let res =
                    gpu_sample_with_density(&step_logits, step_hist.as_ref(), sampling, rng)?;
                let tok = res.tokens.reshape(&[1])?.astype(Dtype::UInt32)?;
                prev = tok.astype(Dtype::Int32)?;
                tokens.push(tok);
                if let (Some(ids), Some(ld)) = (res.topk_ids, res.topk_log_density) {
                    densities.push(GenericDraftDensity::TopK {
                        ids,
                        log_density: ld,
                    });
                } else {
                    let scaled = step_logits
                        .div(&MlxArray::from_f32(sampling.temperature.max(1e-6)))?;
                    let lse = ops::logsumexp_axis(&scaled, -1, true)?;
                    densities.push(GenericDraftDensity::Full {
                        log_density: scaled.sub(&lse)?,
                    });
                }
            }
        }

        let memb_refs: Vec<&MlxArray> = markov_embs.iter().collect();
        let all_memb = ops::concatenate(&memb_refs, 1)?; // [1, k, rank]
        let confidence = self.confidence_head.forward(&h, &all_memb)?;
        Ok((GenericDraftOutput { tokens, densities }, confidence))
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.main_proj.collect_eval_arrays(out);
        out.push(&self.main_norm_weight);
        for s in &self.stages {
            s.collect_eval_arrays(out);
        }
        out.push(&self.final_norm_weight);
        self.markov_head.collect_eval_arrays(out);
        self.confidence_head.collect_eval_arrays(out);
    }
}
