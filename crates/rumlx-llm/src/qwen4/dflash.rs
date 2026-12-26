//! Optional external `Qwen4-35B-A3B-DFlash2` block-diffusion draft model support (P1-8).
//!
//! Automatically discovered under `<model_dir>/Qwen4-35B-A3B-DFlash2/` when
//! `effective_params["dflash_enabled"] == true`. Shares target `embed_tokens` and `lm_head`
//! and consumes target hidden states from `dflash_config.target_layer_ids` (`[19, 23, 27, 31, 35]`).
//!
//! Aligned with `3rd/omlx/omlx/speculative/dflash/{drafter.py, kernels.py, selection.py}`:
//! - Per-layer [`GroupedDynamicCausalConv`] wrapping attention (`attention_conv`) and MLP (`mlp_conv`)
//! - Bounded sliding-window [`RotatingKvCache`] + causal block & per-row sliding-window attention mask
//! - Left-to-right bilinear [`CandidateSelector`] (`hidden_projection`, `predecessor_codebook`,
//!   `successor_codebook`, `selector_top_k`)
//! - Strict checkpoint weight & dimension validation (never silently drops weights).

use std::path::Path;
use std::sync::OnceLock;

use rumlx_mlx::kernels::{
    GpuSamplingConfig, QsaPrepRope, apply_min_p, apply_top_k, apply_top_p, dflash2_select,
    dflash_block_attention, prep_qk_mrope_fused, topk_indices,
};
use rumlx_mlx::{
    Dtype, Linear, MaybeQuantizedLinear, MetalKernel, MlxArray, MlxError, QuantMode,
    QuantizedLinear, RmsNorm, RmsNormConfig, RotatingKvCache, SafetensorsLoader, TemplateArg, eval,
    fast, metal_is_available, ops,
};

use crate::config::DFlash2Config;
use crate::speculative::dflash_turbo::{
    DEFAULT_CAUSAL_DFLASH2_BLOCK, DFlashRingCache, DFlashRingUpdate, write_circular_ring_axis,
};

// ============================================================================
// 1. Grouped Dynamic Causal Convolution (`attention_conv` & `mlp_conv`)
// ============================================================================

const DFLASH2_CONV_SOURCE: &str = r#"
    const uint B_SZ = uint(x_shape[0]);
    const uint L_SZ = uint(x_shape[1]);
    const uint total = B_SZ * L_SZ * uint(H);
    const uint e = thread_position_in_grid.x;
    if (e >= total) return;
    const uint c = e % uint(H);
    const uint bl = e / uint(H);
    const uint t = bl % L_SZ;
    const uint g = c / uint(GS);
    T acc = T(0);
    for (int o = 0; o < KS; ++o) {
        const T xv = (int(t) >= o) ? x[e - uint(o) * uint(H)] : T(0);
        const T k = static_cast<T>(
            float(base[(SET * KS + o) * H + int(c)])
            + float(dyn[((bl * 2u + uint(SET)) * uint(KS) + uint(o)) * uint(G) + g]));
        const T prod = static_cast<T>(float(k) * float(xv));
        acc = static_cast<T>(float(acc) + float(prod));
    }
    out[e] = acc;
"#;

static DFLASH2_CONV_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_dflash2_conv_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = DFLASH2_CONV_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_dflash2_grouped_dynamic_conv",
            &["x", "dyn", "base"],
            &["out"],
            DFLASH2_CONV_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// DFlash2 `GroupedDynamicCausalConv` wrapping attention and MLP blocks
/// (`3rd/omlx/omlx/speculative/dflash/kernels.py:13-72`).
#[derive(Debug, Clone)]
pub struct GroupedDynamicCausalConv {
    /// Static base convolution weights `[2, kernel_size, hidden_size]`.
    pub base_kernel: MlxArray,
    /// Dynamic per-group kernel projection `[2 * kernel_size * groups, hidden_size]`.
    pub kernel_projection: MaybeQuantizedLinear,
    pub kernel_size: usize,
    pub group_size: usize,
    pub hidden_size: usize,
}

impl GroupedDynamicCausalConv {
    pub fn new_dense(
        hidden_size: usize,
        kernel_size: usize,
        group_size: usize,
    ) -> Result<Self, MlxError> {
        if kernel_size == 0 || group_size == 0 || hidden_size == 0 || !hidden_size.is_multiple_of(group_size) {
            return Err(MlxError::InvalidArg(format!(
                "GroupedDynamicCausalConv invalid dims: H={hidden_size}, KS={kernel_size}, GS={group_size}"
            )));
        }
        let groups = hidden_size / group_size;
        let out_dim = 2 * kernel_size * groups;
        let base_kernel = ops::random_normal(
            &[2, kernel_size as i32, hidden_size as i32],
            Dtype::Float32,
            0.0,
            0.02,
            None,
        )?;
        let kernel_projection =
            MaybeQuantizedLinear::Dense(Linear::new(hidden_size as i32, out_dim as i32, false)?);
        Ok(Self {
            base_kernel,
            kernel_projection,
            kernel_size,
            group_size,
            hidden_size,
        })
    }

    pub fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        hidden_size: usize,
        expected_kernel_size: Option<usize>,
        group_size: usize,
    ) -> Result<Self, MlxError> {
        if group_size == 0 || hidden_size == 0 || !hidden_size.is_multiple_of(group_size) {
            return Err(MlxError::InvalidArg(format!(
                "DFlash2 {prefix} invalid group_size ({group_size}) for hidden_size ({hidden_size})"
            )));
        }
        let base_key = format!("{prefix}.base_kernel");
        let base_kernel = loader.load_tensor(&base_key).map_err(|e| {
            MlxError::Safetensors(format!("DFlash2 missing required {base_key}: {e}"))
        })?;
        let bk_shape = base_kernel.shape();
        if bk_shape.len() != 3 || bk_shape[0] != 2 || bk_shape[2] != hidden_size as i32 || bk_shape[1] <= 0 {
            return Err(MlxError::ShapeMismatch(format!(
                "DFlash2 {base_key} expected [2, KS, {hidden_size}], got {bk_shape:?}"
            )));
        }
        let kernel_size = bk_shape[1] as usize;
        if let Some(exp_ks) = expected_kernel_size
            && exp_ks > 0
            && kernel_size != exp_ks
        {
            return Err(MlxError::ShapeMismatch(format!(
                "DFlash2 {base_key} kernel_size ({kernel_size}) != config conv_kernel_size ({exp_ks})"
            )));
        }
        let proj_prefix = format!("{prefix}.kernel_projection");
        let kernel_projection = loader.load_linear(&proj_prefix).map_err(|e| {
            MlxError::Safetensors(format!("DFlash2 missing required {proj_prefix}: {e}"))
        })?;
        let groups = hidden_size / group_size;
        let expected_out = (2 * kernel_size * groups) as i32;
        if kernel_projection.in_features() != hidden_size as i32
            || kernel_projection.out_features() != expected_out
        {
            return Err(MlxError::ShapeMismatch(format!(
                "DFlash2 {proj_prefix} expected [{expected_out}, {hidden_size}], got [{}, {}]",
                kernel_projection.out_features(),
                kernel_projection.in_features()
            )));
        }
        Ok(Self {
            base_kernel,
            kernel_projection,
            kernel_size,
            group_size,
            hidden_size,
        })
    }

    /// Computes `(prepared_hidden, dynamic_kernels)` using kernel set `0`.
    #[allow(non_snake_case)]
    pub fn prepare(&self, hidden: &MlxArray) -> Result<(MlxArray, MlxArray), MlxError> {
        let shape = hidden.shape();
        if shape.len() != 3 || shape[2] != self.hidden_size as i32 {
            return Err(MlxError::ShapeMismatch(format!(
                "GroupedDynamicCausalConv::prepare expects [B, L, {}], got {shape:?}",
                self.hidden_size
            )));
        }
        let (B, L) = (shape[0], shape[1]);
        let groups = (self.hidden_size / self.group_size) as i32;
        let dynamic = self.kernel_projection.forward(hidden)?.reshape(&[
            B,
            L,
            2,
            self.kernel_size as i32,
            groups,
        ])?;
        let out = self.convolve(hidden, &dynamic, 0)?;
        Ok((out, dynamic))
    }

    /// Applies kernel set `1` to block output using the `dynamic_kernels` from [`Self::prepare`].
    pub fn finish(&self, hidden: &MlxArray, dynamic: &MlxArray) -> Result<MlxArray, MlxError> {
        self.convolve(hidden, dynamic, 1)
    }

    #[allow(non_snake_case)]
    fn convolve(
        &self,
        hidden: &MlxArray,
        dynamic: &MlxArray,
        set_idx: i32,
    ) -> Result<MlxArray, MlxError> {
        let shape = hidden.shape();
        let (B, L, H) = (shape[0], shape[1], shape[2]);
        let dtype = hidden.dtype();
        if B == 0 || L == 0 {
            return Ok(hidden.clone());
        }
        let groups = (self.hidden_size / self.group_size) as i32;

        if metal_is_available() && matches!(dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32) {
            let dyn_c = if dynamic.dtype() == dtype {
                dynamic.clone()
            } else {
                dynamic.astype(dtype)?
            };
            let base_c = if self.base_kernel.dtype() == dtype {
                self.base_kernel.clone()
            } else {
                self.base_kernel.astype(dtype)?
            };
            let total = B * L * H;
            let grid_x = ((total + 255) / 256) * 256;
            let kernel = get_dflash2_conv_kernel()?;
            let mut outs = kernel.apply(
                &[hidden, &dyn_c, &base_c],
                &[&[B, L, H]],
                &[dtype],
                (grid_x, 1, 1),
                (256, 1, 1),
                &[
                    ("T", TemplateArg::Dtype(dtype)),
                    ("H", TemplateArg::Int(H)),
                    ("GS", TemplateArg::Int(self.group_size as i32)),
                    ("G", TemplateArg::Int(groups)),
                    ("KS", TemplateArg::Int(self.kernel_size as i32)),
                    ("SET", TemplateArg::Int(set_idx)),
                ],
                None,
                false,
            )?;
            return Ok(outs.pop().unwrap());
        }

        // Pure-MLX fallback (exact causal grouped dynamic conv)
        let ks = self.kernel_size as i32;
        let gs = self.group_size as i32;
        let dyn_set = dynamic
            .slice_axis(2, set_idx, set_idx + 1)?
            .squeeze_axis(2)? // [B, L, KS, G]
            .expand_dims(-1)?; // [B, L, KS, G, 1]
        let dyn_exp = ops::broadcast_to(&dyn_set, &[B, L, ks, groups, gs])?
            .reshape(&[B, L, ks, H])?
            .astype(Dtype::Float32)?;
        let base_set = self
            .base_kernel
            .slice_axis(0, set_idx, set_idx + 1)?
            .reshape(&[1, 1, ks, H])?
            .astype(Dtype::Float32)?;
        let k_all = dyn_exp.add(&base_set)?; // [B, L, KS, H]
        let x_f32 = hidden.astype(Dtype::Float32)?;
        let mut acc = MlxArray::zeros(&[B, L, H], Dtype::Float32)?;
        for o in 0..ks {
            let k_o = k_all.slice_axis(2, o, o + 1)?.squeeze_axis(2)?; // [B, L, H]
            let x_shift = if o == 0 {
                x_f32.clone()
            } else if o >= L {
                MlxArray::zeros(&[B, L, H], Dtype::Float32)?
            } else {
                let z = MlxArray::zeros(&[B, o, H], Dtype::Float32)?;
                let head = x_f32.slice_axis(1, 0, L - o)?;
                ops::concatenate(&[&z, &head], 1)?
            };
            acc = acc.add(&k_o.mul(&x_shift)?)?;
        }
        if dtype == Dtype::Float32 {
            Ok(acc)
        } else {
            acc.astype(dtype)
        }
    }
}

// ============================================================================
// 2. Bilinear Candidate Selector (`candidate_selector`)
// ============================================================================

/// Result for one drafted block position selected by [`CandidateSelector`].
#[derive(Debug, Clone)]
pub struct DFlashSelectedPosition {
    /// Selected token ID `[1]` (`UInt32`).
    pub token: MlxArray,
    /// Top-K candidate token IDs `[1, C]` (`Int32`) when stochastic sampling is active.
    pub candidate_ids: Option<MlxArray>,
    /// Normalized log-probabilities `[1, C]` (`Float32`) over `candidate_ids`.
    pub candidate_log_density: Option<MlxArray>,
}

/// DFlash2 left-to-right bilinear candidate selector
/// (`3rd/omlx/omlx/speculative/dflash/{drafter.py:1080-1115, selection.py:229-288}`).
#[derive(Debug, Clone)]
pub struct CandidateSelector {
    pub hidden_projection: MaybeQuantizedLinear,
    /// `[vocab_size, rank]`
    pub predecessor_codebook: MlxArray,
    /// `[vocab_size, rank]`
    pub successor_codebook: MlxArray,
    pub rank: usize,
    pub top_k: usize,
    pub vocab_size: usize,
}

impl CandidateSelector {
    pub fn new_dense(
        hidden_size: i32,
        vocab_size: i32,
        rank: usize,
        top_k: usize,
    ) -> Result<Self, MlxError> {
        if hidden_size <= 0 || vocab_size <= 0 || rank == 0 || top_k == 0 {
            return Err(MlxError::InvalidArg(format!(
                "CandidateSelector invalid dims: H={hidden_size}, V={vocab_size}, R={rank}, K={top_k}"
            )));
        }
        let hidden_projection =
            MaybeQuantizedLinear::Dense(Linear::new(hidden_size, rank as i32, false)?);
        let predecessor_codebook =
            ops::random_normal(&[vocab_size, rank as i32], Dtype::Float32, 0.0, 0.02, None)?;
        let successor_codebook =
            ops::random_normal(&[vocab_size, rank as i32], Dtype::Float32, 0.0, 0.02, None)?;
        Ok(Self {
            hidden_projection,
            predecessor_codebook,
            successor_codebook,
            rank,
            top_k,
            vocab_size: vocab_size as usize,
        })
    }

    pub fn load(loader: &SafetensorsLoader, cfg: &DFlash2Config) -> Result<Self, MlxError> {
        let hidden_projection = loader
            .load_linear("candidate_selector.hidden_projection")
            .map_err(|e| {
                MlxError::Safetensors(format!(
                    "DFlash2 missing required candidate_selector.hidden_projection: {e}"
                ))
            })?;
        let predecessor_codebook = if loader.contains("candidate_selector.predecessor_codebook") {
            loader.load_tensor("candidate_selector.predecessor_codebook")?
        } else if loader.contains("candidate_selector.predecessor_codebook.weight") {
            loader.load_tensor("candidate_selector.predecessor_codebook.weight")?
        } else {
            return Err(MlxError::Safetensors(
                "DFlash2 missing required candidate_selector.predecessor_codebook".into(),
            ));
        };
        let successor_codebook = if loader.contains("candidate_selector.successor_codebook") {
            loader.load_tensor("candidate_selector.successor_codebook")?
        } else if loader.contains("candidate_selector.successor_codebook.weight") {
            loader.load_tensor("candidate_selector.successor_codebook.weight")?
        } else {
            return Err(MlxError::Safetensors(
                "DFlash2 missing required candidate_selector.successor_codebook".into(),
            ));
        };

        let p_shape = predecessor_codebook.shape();
        let s_shape = successor_codebook.shape();
        if p_shape.len() != 2 || s_shape.len() != 2 || p_shape != s_shape {
            return Err(MlxError::ShapeMismatch(format!(
                "DFlash2 candidate_selector codebook shape mismatch: pred={p_shape:?}, succ={s_shape:?}"
            )));
        }
        let vocab_size = p_shape[0];
        let rank = p_shape[1];
        let expected_vocab = cfg.effective_vocab_size();
        if vocab_size != expected_vocab {
            return Err(MlxError::ShapeMismatch(format!(
                "DFlash2 candidate_selector codebook vocab ({vocab_size}) != config vocab_size ({expected_vocab})"
            )));
        }
        let cfg_rank = cfg.selector_rank();
        if cfg_rank > 0 && rank != cfg_rank as i32 {
            return Err(MlxError::ShapeMismatch(format!(
                "DFlash2 candidate_selector codebook rank ({rank}) != config selector_rank ({cfg_rank})"
            )));
        }
        if hidden_projection.in_features() != cfg.hidden_size
            || hidden_projection.out_features() != rank
        {
            return Err(MlxError::ShapeMismatch(format!(
                "DFlash2 candidate_selector.hidden_projection expected [{rank}, {}], got [{}, {}]",
                cfg.hidden_size,
                hidden_projection.out_features(),
                hidden_projection.in_features()
            )));
        }
        let top_k = cfg.selector_top_k();
        let effective_top_k = if top_k > 0 { top_k } else { 16 };
        Ok(Self {
            hidden_projection,
            predecessor_codebook,
            successor_codebook,
            rank: rank as usize,
            top_k: effective_top_k,
            vocab_size: vocab_size as usize,
        })
    }

    /// Selects drafted tokens left-to-right starting from `anchor_token` by scoring each
    /// position's top-`K` unary logits plus trilinear edge scores
    /// `sum_r(predecessor_codebook[pred, r] * hidden_proj[pos, r] * successor_codebook[cand, r])`.
    #[allow(clippy::too_many_arguments)]
    pub fn select_positions(
        &self,
        draft_hidden: &MlxArray,
        draft_logits: &MlxArray,
        anchor_token: u32,
        sampling_cfg: &GpuSamplingConfig,
        post_softcap: Option<f32>,
        mut next_rng_key: impl FnMut() -> Result<MlxArray, MlxError>,
    ) -> Result<Vec<DFlashSelectedPosition>, MlxError> {
        let h_shape = draft_hidden.shape();
        let l_shape = draft_logits.shape();
        if h_shape.len() != 3 || l_shape.len() != 3 || h_shape[0] != 1 || l_shape[0] != 1 {
            return Err(MlxError::ShapeMismatch(format!(
                "CandidateSelector::select_positions expects [1, P, H] & [1, P, V], got h={h_shape:?}, l={l_shape:?}"
            )));
        }
        let p_len = h_shape[1];
        let vocab = l_shape[2];
        if l_shape[1] != p_len {
            return Err(MlxError::ShapeMismatch(format!(
                "CandidateSelector::select_positions length mismatch: h={p_len}, logits={}",
                l_shape[1]
            )));
        }
        if p_len == 0 {
            return Ok(Vec::new());
        }

        let valid_vocab = vocab.min(self.vocab_size as i32);
        let search_logits = if valid_vocab < vocab {
            draft_logits.slice_axis(2, 0, valid_vocab)?
        } else {
            draft_logits.clone()
        };
        let logits_2d = search_logits
            .reshape(&[p_len, valid_vocab])?
            .astype(Dtype::Float32)?;
        let c = (self.top_k as i32).min(valid_vocab).max(1);
        let candidates = if c < valid_vocab {
            ops::argpartition_axis(&logits_2d.neg()?, c - 1, -1)?
                .slice_axis(1, 0, c)?
                .astype(Dtype::Int32)?
        } else {
            let ar = MlxArray::arange(0.0, valid_vocab as f64, 1.0, Dtype::Int32)?
                .reshape(&[1, valid_vocab])?;
            ops::broadcast_to(&ar, &[p_len, valid_vocab])?
        };
        let unary = ops::take_along_axis(&logits_2d, &candidates, -1)?; // [P, C]

        let projected = self
            .hidden_projection
            .forward(draft_hidden)?
            .reshape(&[p_len, self.rank as i32])?
            .astype(Dtype::Float32)?; // [P, R]

        let mut pred_id = MlxArray::from_slice_i32(&[anchor_token as i32], &[1])?;
        let greedy = sampling_cfg.temperature <= 0.0;
        let mut results = Vec::with_capacity(p_len as usize);

        for pos in 0..p_len {
            let cand_p = candidates.slice_axis(0, pos, pos + 1)?; // [1, C]
            let cand_p_1d = cand_p.reshape(&[c])?; // [C]
            let unary_p = unary.slice_axis(0, pos, pos + 1)?; // [1, C]
            let proj_p = projected.slice_axis(0, pos, pos + 1)?; // [1, R]

            let pred_vec = ops::take_axis(&self.predecessor_codebook, &pred_id, 0)?
                .astype(Dtype::Float32)?; // [1, R]
            let succ_vecs = ops::take_axis(&self.successor_codebook, &cand_p_1d, 0)?
                .astype(Dtype::Float32)?; // [C, R]
            let pred_proj = pred_vec.mul(&proj_p)?; // [1, R]
            let edges = pred_proj
                .mul(&succ_vecs)?
                .sum_axis(-1, false)?
                .reshape(&[1, c])?; // [1, C]

            let mut scores = unary_p.add(&edges)?; // [1, C]
            if let Some(cap) = post_softcap
                && cap > 0.0
            {
                let cap_arr = MlxArray::from_f32(cap);
                scores = ops::tanh(&scores.div(&cap_arr)?)?.mul(&cap_arr)?;
            }

            if greedy {
                let pick = ops::argmax_axis(&scores, -1, false)?.reshape(&[1, 1])?;
                let tok_i32 = ops::take_along_axis(&cand_p, &pick, -1)?
                    .reshape(&[1])?
                    .astype(Dtype::Int32)?;
                pred_id = tok_i32.clone();
                results.push(DFlashSelectedPosition {
                    token: tok_i32.astype(Dtype::UInt32)?,
                    candidate_ids: None,
                    candidate_log_density: None,
                });
            } else {
                let mut lp = scores.sub(&ops::logsumexp_axis(&scores, -1, true)?)?;
                if sampling_cfg.top_k > 0 && sampling_cfg.top_k < c {
                    lp = apply_top_k(&lp, sampling_cfg.top_k)?;
                }
                if sampling_cfg.top_p > 0.0 && sampling_cfg.top_p < 1.0 {
                    lp = apply_top_p(&lp, sampling_cfg.top_p)?;
                }
                if sampling_cfg.min_p > 0.0 {
                    lp = apply_min_p(&lp, sampling_cfg.min_p, 1)?;
                }
                let scaled = lp.mul(&MlxArray::from_f32(1.0 / sampling_cfg.temperature))?;
                let logq = scaled.sub(&ops::logsumexp_axis(&scaled, -1, true)?)?;
                let key = next_rng_key()?;
                let pick = ops::random_categorical(&logq, -1, Some(&key))?.reshape(&[1, 1])?;
                let tok_i32 = ops::take_along_axis(&cand_p, &pick, -1)?
                    .reshape(&[1])?
                    .astype(Dtype::Int32)?;
                pred_id = tok_i32.clone();
                results.push(DFlashSelectedPosition {
                    token: tok_i32.astype(Dtype::UInt32)?,
                    candidate_ids: Some(cand_p),
                    candidate_log_density: Some(logq),
                });
            }
        }
        Ok(results)
    }

    /// Fused single-launch Metal 3.2 left-to-right `CandidateSelector` accepting a host
    /// `anchor_token` and optional `vocab_global_ids` mapping table (60% `DraftVocabulary`).
    ///
    /// Maps local top-K candidate indices to global token IDs **BEFORE** codebook lookup,
    /// predecessor chain update, and sparse proposal distribution output!
    #[allow(clippy::too_many_arguments)]
    pub fn select_positions_fused(
        &self,
        draft_hidden: &MlxArray,
        draft_logits: &MlxArray,
        anchor_token: u32,
        sampling_cfg: &GpuSamplingConfig,
        post_softcap: Option<f32>,
        vocab_global_ids: Option<&MlxArray>,
        uniforms: Option<&MlxArray>,
    ) -> Result<Vec<DFlashSelectedPosition>, MlxError> {
        let anchor_gpu = MlxArray::from_slice_i32(&[anchor_token as i32], &[1])?;
        let (tokens_2d, cands_3d, logq_3d, _conf) = self.select_positions_fused_gpu_anchor(
            draft_hidden,
            draft_logits,
            &anchor_gpu,
            sampling_cfg,
            post_softcap,
            vocab_global_ids,
            uniforms,
        )?;
        let p_len = tokens_2d.dim(1);
        let greedy = sampling_cfg.temperature <= 0.0;
        let mut results = Vec::with_capacity(p_len as usize);
        for p in 0..p_len {
            let tok_p = tokens_2d
                .slice_axis(1, p, p + 1)?
                .reshape(&[1])?
                .astype(Dtype::UInt32)?;
            if greedy {
                results.push(DFlashSelectedPosition {
                    token: tok_p,
                    candidate_ids: None,
                    candidate_log_density: None,
                });
            } else {
                let cand_p = cands_3d.slice_axis(1, p, p + 1)?.squeeze_axis(1)?; // [1, C]
                let logq_p = logq_3d.slice_axis(1, p, p + 1)?.squeeze_axis(1)?; // [1, C]
                results.push(DFlashSelectedPosition {
                    token: tok_p,
                    candidate_ids: Some(cand_p),
                    candidate_log_density: Some(logq_p),
                });
            }
        }
        Ok(results)
    }

    /// Zero-sync batched single-launch Metal 3.2 `CandidateSelector` consuming a GPU
    /// `anchors` tensor `[B]` (`Int32`), returning `(tokens [B, P] i32, global_cands [B, P, C] i32,
    /// logq [B, P, C] f32, conf [B, P] f32)`.
    #[allow(clippy::too_many_arguments)]
    pub fn select_positions_fused_gpu_anchor(
        &self,
        draft_hidden: &MlxArray,
        draft_logits: &MlxArray,
        anchors: &MlxArray,
        sampling_cfg: &GpuSamplingConfig,
        post_softcap: Option<f32>,
        vocab_global_ids: Option<&MlxArray>,
        uniforms: Option<&MlxArray>,
    ) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), MlxError> {
        let h_shape = draft_hidden.shape();
        let l_shape = draft_logits.shape();
        if h_shape.len() != 3 || l_shape.len() != 3 || h_shape[0] != l_shape[0] {
            return Err(MlxError::ShapeMismatch(format!(
                "CandidateSelector::select_positions_fused expects [B, P, H] & [B, P, V], got h={h_shape:?}, l={l_shape:?}"
            )));
        }
        let batch = h_shape[0];
        let p_len = h_shape[1];
        let vocab_in = l_shape[2];
        if l_shape[1] != p_len {
            return Err(MlxError::ShapeMismatch(format!(
                "CandidateSelector::select_positions_fused length mismatch: h={p_len}, logits={}",
                l_shape[1]
            )));
        }
        if p_len == 0 {
            return Ok((
                MlxArray::zeros(&[batch, 0], Dtype::Int32)?,
                MlxArray::zeros(&[batch, 0, self.top_k as i32], Dtype::Int32)?,
                MlxArray::zeros(&[batch, 0, self.top_k as i32], Dtype::Float32)?,
                MlxArray::zeros(&[batch, 0], Dtype::Float32)?,
            ));
        }

        let valid_vocab = if vocab_global_ids.is_some() {
            vocab_in
        } else {
            vocab_in.min(self.vocab_size as i32)
        };
        let search_logits = if valid_vocab < vocab_in {
            draft_logits.slice_axis(2, 0, valid_vocab)?
        } else {
            draft_logits.clone()
        };
        let c = (self.top_k as i32).min(valid_vocab).clamp(1, 32);

        let (local_cands, unary) = if c < valid_vocab
            && metal_is_available()
            && matches!(
                search_logits.dtype(),
                Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32
            )
        {
            topk_indices(&search_logits, c)?
        } else {
            let logits_f32 = search_logits.astype(Dtype::Float32)?; // [B, P, valid_vocab]
            let lc = if c < valid_vocab {
                ops::argpartition_axis(&logits_f32.neg()?, c - 1, -1)?
                    .slice_axis(2, 0, c)?
                    .astype(Dtype::Int32)?
            } else {
                let ar = MlxArray::arange(0.0, valid_vocab as f64, 1.0, Dtype::Int32)?
                    .reshape(&[1, 1, valid_vocab])?;
                ops::broadcast_to(&ar, &[batch, p_len, valid_vocab])?
            };
            let u = ops::take_along_axis(&logits_f32, &lc, -1)?; // [B, P, C] f32
            (lc, u)
        };

        // CRITICAL: Map local pruned-vocab indices -> global token IDs BEFORE codebook lookup,
        // predecessor chaining, and sparse q construction!
        let global_cands = match vocab_global_ids {
            Some(gids) => {
                let flat = local_cands.reshape(&[-1])?;
                ops::take_axis(gids, &flat, 0)?.reshape(&[batch, p_len, c])?
            }
            None => local_cands,
        };

        let cb_dtype = self.predecessor_codebook.dtype();
        let proj_raw = self.hidden_projection.forward(draft_hidden)?; // [B, P, R]
        let proj = if proj_raw.dtype() == cb_dtype {
            proj_raw
        } else {
            proj_raw.astype(cb_dtype)?
        };
        let scb = if self.successor_codebook.dtype() == cb_dtype {
            self.successor_codebook.clone()
        } else {
            self.successor_codebook.astype(cb_dtype)?
        };

        let cap = post_softcap.unwrap_or(0.0).max(0.0);
        let mut row_params_vec = Vec::with_capacity((batch * 5) as usize);
        for _ in 0..batch {
            if sampling_cfg.temperature <= 0.0 {
                row_params_vec.extend_from_slice(&[0.0, 0.0, 0.0, 0.0, cap]);
            } else {
                row_params_vec.extend_from_slice(&[
                    sampling_cfg.temperature,
                    sampling_cfg.top_p,
                    sampling_cfg.top_k as f32,
                    sampling_cfg.min_p,
                    cap,
                ]);
            }
        }
        let row_params = MlxArray::from_slice_f32(&row_params_vec, &[batch, 5])?;
        let unif = match uniforms {
            Some(u) => u.reshape(&[batch, p_len])?.astype(Dtype::Float32)?,
            None => {
                let low = MlxArray::from_f32(0.0);
                let high = MlxArray::from_f32(1.0);
                ops::random_uniform(&low, &high, &[batch, p_len], Dtype::Float32, None)?
            }
        };
        let anchors_i32 = anchors.reshape(&[batch])?.astype(Dtype::Int32)?;

        if metal_is_available()
            && matches!(cb_dtype, Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32)
            && c <= 32
        {
            let (tokens, logq, conf) = dflash2_select(
                &global_cands,
                &unary,
                &proj,
                &anchors_i32,
                &self.predecessor_codebook,
                &scb,
                &row_params,
                &unif,
            )?;
            return Ok((tokens, global_cands, logq, conf));
        }

        // Reference fallback when Metal is unavailable
        let anchor_u32 = anchors_i32.to_vec_i32()?[0] as u32;
        let sel = self.select_positions(
            draft_hidden,
            draft_logits,
            anchor_u32,
            sampling_cfg,
            post_softcap,
            || ops::random_key(0),
        )?;
        let toks: Vec<MlxArray> = sel.iter().map(|s| s.token.astype(Dtype::Int32).unwrap()).collect();
        let tok_refs: Vec<&MlxArray> = toks.iter().collect();
        let tokens = ops::concatenate(&tok_refs, 0)?.reshape(&[1, p_len])?;
        let logq = MlxArray::zeros(&[1, p_len, c], Dtype::Float32)?;
        let conf = MlxArray::ones(&[1, p_len], Dtype::Float32)?;
        Ok((tokens, global_cands, logq, conf))
    }
}

// ============================================================================
// 3. DFlash2 Transformer Layer (Convs + Causal Sliding-Window Attention)
// ============================================================================

#[derive(Debug, Clone)]
struct DFlash2Layer {
    input_layernorm: RmsNorm,
    attention_conv: Option<GroupedDynamicCausalConv>,
    q_proj: MaybeQuantizedLinear,
    k_proj: MaybeQuantizedLinear,
    v_proj: MaybeQuantizedLinear,
    o_proj: MaybeQuantizedLinear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    mlp_conv: Option<GroupedDynamicCausalConv>,
    gate_proj: MaybeQuantizedLinear,
    up_proj: MaybeQuantizedLinear,
    gate_up_fused: Option<QuantizedLinear>,
    down_proj: MaybeQuantizedLinear,
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    rope_theta: f32,
    scale: f32,
    is_causal: bool,
    sliding_window: Option<usize>,
}

impl DFlash2Layer {
    fn new_dense(cfg: &DFlash2Config) -> Result<Self, MlxError> {
        let norm_cfg = RmsNormConfig::standard(cfg.rms_norm_eps);
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let ks = cfg.conv_kernel_size();
        let gs = cfg.conv_group_size();
        let (attention_conv, mlp_conv) = if ks > 0 {
            (
                Some(GroupedDynamicCausalConv::new_dense(h as usize, ks, gs)?),
                Some(GroupedDynamicCausalConv::new_dense(h as usize, ks, gs)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            input_layernorm: RmsNorm::new(h as usize, norm_cfg)?,
            attention_conv,
            q_proj: MaybeQuantizedLinear::Dense(Linear::new(h, q_dim, false)?),
            k_proj: MaybeQuantizedLinear::Dense(Linear::new(h, kv_dim, false)?),
            v_proj: MaybeQuantizedLinear::Dense(Linear::new(h, kv_dim, false)?),
            o_proj: MaybeQuantizedLinear::Dense(Linear::new(q_dim, h, false)?),
            q_norm: RmsNorm::new(cfg.head_dim as usize, norm_cfg)?,
            k_norm: RmsNorm::new(cfg.head_dim as usize, norm_cfg)?,
            post_attention_layernorm: RmsNorm::new(h as usize, norm_cfg)?,
            mlp_conv,
            gate_proj: MaybeQuantizedLinear::Dense(Linear::new(h, cfg.intermediate_size, false)?),
            up_proj: MaybeQuantizedLinear::Dense(Linear::new(h, cfg.intermediate_size, false)?),
            gate_up_fused: None,
            down_proj: MaybeQuantizedLinear::Dense(Linear::new(cfg.intermediate_size, h, false)?),
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rope_theta: cfg.rope_theta,
            scale: (cfg.head_dim as f32).sqrt().recip(),
            is_causal: cfg.is_causal,
            sliding_window: cfg.effective_sliding_window(),
        })
    }

    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        cfg: &DFlash2Config,
        require_convs: bool,
    ) -> Result<Self, MlxError> {
        let norm_cfg = RmsNormConfig::standard(cfg.rms_norm_eps);
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        let q_proj = loader.load_linear(&format!("{prefix}.self_attn.q_proj"))?;
        let k_proj = loader.load_linear(&format!("{prefix}.self_attn.k_proj"))?;
        let v_proj = loader.load_linear(&format!("{prefix}.self_attn.v_proj"))?;
        let o_proj = loader.load_linear(&format!("{prefix}.self_attn.o_proj"))?;
        if q_proj.in_features() != h || q_proj.out_features() != q_dim {
            return Err(MlxError::ShapeMismatch(format!(
                "DFlash2 {prefix}.self_attn.q_proj expected [{q_dim}, {h}], got [{}, {}]",
                q_proj.out_features(),
                q_proj.in_features()
            )));
        }
        if k_proj.in_features() != h || k_proj.out_features() != kv_dim {
            return Err(MlxError::ShapeMismatch(format!(
                "DFlash2 {prefix}.self_attn.k_proj expected [{kv_dim}, {h}], got [{}, {}]",
                k_proj.out_features(),
                k_proj.in_features()
            )));
        }
        if v_proj.in_features() != h || v_proj.out_features() != kv_dim {
            return Err(MlxError::ShapeMismatch(format!(
                "DFlash2 {prefix}.self_attn.v_proj expected [{kv_dim}, {h}], got [{}, {}]",
                v_proj.out_features(),
                v_proj.in_features()
            )));
        }
        if o_proj.in_features() != q_dim || o_proj.out_features() != h {
            return Err(MlxError::ShapeMismatch(format!(
                "DFlash2 {prefix}.self_attn.o_proj expected [{h}, {q_dim}], got [{}, {}]",
                o_proj.out_features(),
                o_proj.in_features()
            )));
        }

        let expected_ks = {
            let ks = cfg.conv_kernel_size();
            if ks > 0 { Some(ks) } else { None }
        };
        let gs = cfg.conv_group_size();
        let (attention_conv, mlp_conv) = if require_convs {
            (
                Some(GroupedDynamicCausalConv::load(
                    loader,
                    &format!("{prefix}.attention_conv"),
                    h as usize,
                    expected_ks,
                    gs,
                )?),
                Some(GroupedDynamicCausalConv::load(
                    loader,
                    &format!("{prefix}.mlp_conv"),
                    h as usize,
                    expected_ks,
                    gs,
                )?),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            input_layernorm: RmsNorm::from_weight(
                loader.load_tensor(&format!("{prefix}.input_layernorm.weight"))?,
                norm_cfg,
            )?,
            attention_conv,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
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
            mlp_conv,
            gate_proj: loader.load_linear(&format!("{prefix}.mlp.gate_proj"))?,
            up_proj: loader.load_linear(&format!("{prefix}.mlp.up_proj"))?,
            gate_up_fused: None,
            down_proj: loader.load_linear(&format!("{prefix}.mlp.down_proj"))?,
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rope_theta: cfg.rope_theta,
            scale: (cfg.head_dim as f32).sqrt().recip(),
            is_causal: cfg.is_causal,
            sliding_window: cfg.effective_sliding_window(),
        })
    }

    /// Builds the boolean attention mask `[1, 1, L, hist_len + L]` implementing:
    /// - per-query sliding window (`q_pos - k_pos < sliding_window`, aligned with `drafter.py:306,945-950`)
    /// - optional causal mask within the drafted block (`k_idx <= q_idx` when `is_causal == true`).
    fn build_attention_mask(
        &self,
        hist_len: i32,
        block_len: i32,
    ) -> Result<Option<MlxArray>, MlxError> {
        if !self.is_causal && self.sliding_window.is_none() {
            return Ok(None);
        }
        let total_k = hist_len + block_len;
        let q_rel = MlxArray::arange(0.0, block_len as f64, 1.0, Dtype::Int32)?
            .reshape(&[1, 1, block_len, 1])?;
        let k_rel = MlxArray::arange((-hist_len) as f64, block_len as f64, 1.0, Dtype::Int32)?
            .reshape(&[1, 1, 1, total_k])?;

        let mut mask: Option<MlxArray> = None;
        if self.is_causal {
            mask = Some(ops::less_equal(&k_rel, &q_rel)?);
        }
        if let Some(sw) = self.sliding_window {
            let slots = (sw.saturating_sub(1)) as i32;
            let lower = q_rel.sub(&MlxArray::from_i32(slots))?;
            let sw_mask = ops::greater_equal(&k_rel, &lower)?;
            mask = Some(match mask {
                Some(m) => ops::logical_and(&m, &sw_mask)?,
                None => sw_mask,
            });
        }
        Ok(mask)
    }

    #[allow(non_snake_case)]
    fn forward(
        &self,
        x: &MlxArray,
        target_ctx: &MlxArray,
        cache: &mut RotatingKvCache,
    ) -> Result<MlxArray, MlxError> {
        let (B, L) = (x.dim(0), x.dim(1));
        let residual = x.clone();
        let mut normed = self.input_layernorm.forward(x)?;
        let attn_conv_dyn = if let Some(conv) = &self.attention_conv {
            let (prep, dyn_k) = conv.prepare(&normed)?;
            normed = prep;
            Some(dyn_k)
        } else {
            None
        };

        let ctx_len = target_ctx.dim(1);

        // Append only committed `target_ctx` into bounded `RotatingKvCache`; `normed` noise
        // queries attend to `[cached_target_ctx, normed]` without polluting persistent KV!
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
        let hist_len = k_ctx_all.dim(2);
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

        let (keys, values) = if hist_len > 0 {
            (
                ops::concatenate(&[&k_ctx_all, &k_noise], 2)?,
                ops::concatenate(&[&v_ctx_all, &v_noise], 2)?,
            )
        } else {
            (k_noise, v_noise)
        };

        let mask = self.build_attention_mask(hist_len, L)?;
        let attn = match &mask {
            Some(m) => fast::scaled_dot_product_attention(
                &q,
                &keys,
                &values,
                self.scale,
                "array",
                Some(m),
                None,
            )?,
            None => fast::scaled_dot_product_attention(
                &q, &keys, &values, self.scale, "", None, None,
            )?,
        };
        let attn_flat = attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[B, L, self.n_heads * self.head_dim])?;
        let mut attn_out = self.o_proj.forward(&attn_flat)?;
        if let (Some(conv), Some(dyn_k)) = (&self.attention_conv, attn_conv_dyn.as_ref()) {
            attn_out = conv.finish(&attn_out, dyn_k)?;
        }
        let h = residual.add(&attn_out)?;

        let residual2 = h.clone();
        let mut n2 = self.post_attention_layernorm.forward(&h)?;
        let mlp_conv_dyn = if let Some(conv) = &self.mlp_conv {
            let (prep, dyn_k) = conv.prepare(&n2)?;
            n2 = prep;
            Some(dyn_k)
        } else {
            None
        };
        let mlp_h = if let Some(ref gu) = self.gate_up_fused {
            let gu_out = gu.forward(&n2)?;
            let mid = gu_out.dim(2) / 2;
            let g = gu_out.slice_axis(2, 0, mid)?;
            let u = gu_out.slice_axis(2, mid, mid * 2)?;
            rumlx_mlx::fused_swiglu(&g, &u)?
        } else {
            MaybeQuantizedLinear::swiglu_mlp_forward(&self.gate_proj, &self.up_proj, &n2)?
        };
        let mut mlp_out = self.down_proj.forward(&mlp_h)?;
        if let (Some(conv), Some(dyn_k)) = (&self.mlp_conv, mlp_conv_dyn.as_ref()) {
            mlp_out = conv.finish(&mlp_out, dyn_k)?;
        }
        residual2.add(&mlp_out)
    }

    /// Zero-copy in-place ring-cache forward pass using Metal 3.2 `rumlx_dflash_block_attention`
    /// and fused `prep_qk_mrope_fused` (supporting lazy GPU `totals` for zero-sync `predraft`).
    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn forward_ring(
        &self,
        x: &MlxArray,
        target_ctx: &MlxArray,
        ring_k: &MlxArray,
        ring_v: &MlxArray,
        base_fed: usize,
        ring_capacity: usize,
        ring_wrapped: bool,
        query_positions: &MlxArray, // [B, L] Int32
        mask: &MlxArray,            // [B, 1, L, C + L] Bool
    ) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
        let (B, L) = (x.dim(0), x.dim(1));
        let residual = x.clone();
        let mut normed = self.input_layernorm.forward(x)?;
        let attn_conv_dyn = if let Some(conv) = &self.attention_conv {
            let (prep, dyn_k) = conv.prepare(&normed)?;
            normed = prep;
            Some(dyn_k)
        } else {
            None
        };

        let ctx_len = target_ctx.dim(1);
        let (new_ring_k, new_ring_v) = if ctx_len > 0 {
            let kv_outs = MaybeQuantizedLinear::grouped_forward(
                &[&self.k_proj, &self.v_proj],
                target_ctx,
            )?;
            let k_ctx_raw = &kv_outs[0];
            let v_ctx = kv_outs[1]
                .reshape(&[B, ctx_len, self.n_kv_heads, self.head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let k_ctx = self
                .k_norm
                .forward(&k_ctx_raw.reshape(&[B, ctx_len, self.n_kv_heads, self.head_dim])?)?
                .transpose_axes(&[0, 2, 1, 3])?;
            let k_ctx = fast::rope(
                &k_ctx,
                self.head_dim,
                false,
                Some(self.rope_theta),
                1.0,
                base_fed as i32,
                None,
            )?;
            let k_ctx = if k_ctx.dtype() == ring_k.dtype() {
                k_ctx
            } else {
                k_ctx.astype(ring_k.dtype())?
            };
            let v_ctx = if v_ctx.dtype() == ring_v.dtype() {
                v_ctx
            } else {
                v_ctx.astype(ring_v.dtype())?
            };
            let rk = write_circular_ring_axis(ring_k, &k_ctx, 2, base_fed, ring_capacity)?;
            let rv = write_circular_ring_axis(ring_v, &v_ctx, 2, base_fed, ring_capacity)?;
            (rk, rv)
        } else {
            (ring_k.clone(), ring_v.clone())
        };

        // Grouped Q/K/V projections for the draft block
        let qkv_outs = MaybeQuantizedLinear::grouped_forward(
            &[&self.q_proj, &self.k_proj, &self.v_proj],
            &normed,
        )?;
        let q_proj_out = &qkv_outs[0];
        let k_proj_out = &qkv_outs[1];
        let v_noise = qkv_outs[2]
            .reshape(&[B, L, self.n_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        // Single-launch fused Q-Norm + K-Norm + GPU-position RoPE + transpose!
        let (q, k_noise, _) = prep_qk_mrope_fused(
            q_proj_out,
            k_proj_out,
            &self.q_norm.weight,
            &self.k_norm.weight,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.head_dim,
            self.q_norm.config.eps,
            false,
            QsaPrepRope::Positions {
                positions: query_positions,
                rope_theta: self.rope_theta,
            },
        )?;

        let q_dt = q.dtype();
        let rk_in = if new_ring_k.dtype() == q_dt {
            new_ring_k.clone()
        } else {
            new_ring_k.astype(q_dt)?
        };
        let rv_in = if new_ring_v.dtype() == q_dt {
            new_ring_v.clone()
        } else {
            new_ring_v.astype(q_dt)?
        };
        let kn_in = if k_noise.dtype() == q_dt {
            k_noise
        } else {
            k_noise.astype(q_dt)?
        };
        let vn_in = if v_noise.dtype() == q_dt {
            v_noise
        } else {
            v_noise.astype(q_dt)?
        };

        // Use MLX v0.32.5 stock SDPA for `blk <= 4`, while the dynamic 128-slot ring
        // has not wrapped, or on M5/M6 Metal 4 NAX where stock SDPA beats the custom
        // ring kernel by 3.18x–10.1x. Retain `dflash_block_attention_prim` for M1–M4
        // wrapped long-window blocks (`blk > 4`).
        let use_ring_kernel = L > 4
            && ring_wrapped
            && !rumlx_mlx::has_metal4_nax()
            && metal_is_available()
            && self.head_dim <= 512
            && matches!(q_dt, Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32);
        let attn = if use_ring_kernel {
            dflash_block_attention(&q, &rk_in, &rv_in, &kn_in, &vn_in, mask, self.scale)?
        } else {
            let keys = ops::concatenate(&[&rk_in, &kn_in], 2)?;
            let values = ops::concatenate(&[&rv_in, &vn_in], 2)?;
            fast::scaled_dot_product_attention(
                &q,
                &keys,
                &values,
                self.scale,
                "array",
                Some(mask),
                None,
            )?
        };

        let attn_flat = attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[B, L, self.n_heads * self.head_dim])?;
        let mut attn_out = self.o_proj.forward(&attn_flat)?;
        if let (Some(conv), Some(dyn_k)) = (&self.attention_conv, attn_conv_dyn.as_ref()) {
            attn_out = conv.finish(&attn_out, dyn_k)?;
        }
        let h = residual.add(&attn_out)?;

        let residual2 = h.clone();
        let mut n2 = self.post_attention_layernorm.forward(&h)?;
        let mlp_conv_dyn = if let Some(conv) = &self.mlp_conv {
            let (prep, dyn_k) = conv.prepare(&n2)?;
            n2 = prep;
            Some(dyn_k)
        } else {
            None
        };
        let mlp_h = if let Some(ref gu) = self.gate_up_fused {
            let gu_out = gu.forward(&n2)?;
            let mid = gu_out.dim(2) / 2;
            let g = gu_out.slice_axis(2, 0, mid)?;
            let u = gu_out.slice_axis(2, mid, mid * 2)?;
            rumlx_mlx::fused_swiglu(&g, &u)?
        } else {
            MaybeQuantizedLinear::swiglu_mlp_forward(&self.gate_proj, &self.up_proj, &n2)?
        };
        let mut mlp_out = self.down_proj.forward(&mlp_h)?;
        if let (Some(conv), Some(dyn_k)) = (&self.mlp_conv, mlp_conv_dyn.as_ref()) {
            mlp_out = conv.finish(&mlp_out, dyn_k)?;
        }
        Ok((residual2.add(&mlp_out)?, new_ring_k, new_ring_v))
    }

    fn quantize_linears_q4_gs64(&mut self) -> Result<usize, MlxError> {
        let mut count = 0usize;
        for lin in [
            &mut self.q_proj,
            &mut self.k_proj,
            &mut self.v_proj,
            &mut self.o_proj,
            &mut self.gate_proj,
            &mut self.up_proj,
            &mut self.down_proj,
        ] {
            if quantize_single_linear_q4_gs64(lin)? {
                count += 1;
            }
        }
        if let Some((fused, mut views, _)) =
            QuantizedLinear::try_concat_homogeneous(&[&self.gate_proj, &self.up_proj])?
        {
            self.up_proj = MaybeQuantizedLinear::Quantized(views.pop().unwrap());
            self.gate_proj = MaybeQuantizedLinear::Quantized(views.pop().unwrap());
            self.gate_up_fused = Some(fused);
        }
        Ok(count)
    }

    fn has_unquantized_convs_and_norms(&self) -> bool {
        let conv_ok = |c: &Option<GroupedDynamicCausalConv>| -> bool {
            match c {
                None => true,
                Some(conv) => {
                    matches!(
                        conv.base_kernel.dtype(),
                        Dtype::Float32 | Dtype::Float16 | Dtype::BFloat16
                    ) && !conv.kernel_projection.is_quantized()
                }
            }
        };
        let norm_ok = |n: &RmsNorm| {
            matches!(
                n.weight.dtype(),
                Dtype::Float32 | Dtype::Float16 | Dtype::BFloat16
            )
        };
        conv_ok(&self.attention_conv)
            && conv_ok(&self.mlp_conv)
            && norm_ok(&self.input_layernorm)
            && norm_ok(&self.post_attention_layernorm)
            && norm_ok(&self.q_norm)
            && norm_ok(&self.k_norm)
    }
}

fn quantize_single_linear_q4_gs64(lin: &mut MaybeQuantizedLinear) -> Result<bool, MlxError> {
    let MaybeQuantizedLinear::Dense(dense) = lin else {
        return Ok(false);
    };
    if dense.bias.is_some()
        || dense.in_features() <= 0
        || dense.out_features() <= 0
        || dense.in_features() % 64 != 0
    {
        return Ok(false);
    }
    let w_fp = if dense.weight.dtype() == Dtype::Float32 {
        dense.weight.astype(Dtype::BFloat16)?
    } else {
        dense.weight.clone()
    };
    let (qw, qs, qb) = ops::quantize(&w_fp, Some(64), Some(4), QuantMode::Affine.as_str())?;
    eval(&[&qw, &qs])?;
    if let Some(ref b) = qb {
        eval(&[b])?;
    }
    *lin = MaybeQuantizedLinear::Quantized(QuantizedLinear::from_parts(
        qw,
        qs,
        qb,
        None,
        64,
        4,
        QuantMode::Affine,
    ));
    Ok(true)
}

// ============================================================================
// 4. Confidence Sizer & Top-Level `DFlash2DraftModel`
// ============================================================================

/// Dynamic verify-window controller for DFlash2 parallel block drafting (`block=8`, P1-1).
///
/// Drafts the full parallel block (`draft_block_len`, up to `max_block = 7` for `block=8`,
/// which costs only +0.14ms over `block=4`), then uses the per-position top-1 probabilities
/// `conf_2d` emitted by `dflash2_select_prim` to truncate the target verify window to the
/// prefix `k*` maximizing calibrated expected throughput `E[tokens(k)] / T_cost(k)`.
#[derive(Debug, Clone)]
pub struct DFlashConfidenceSizer {
    max_block: usize,
    ema_accept_ratio: f64,
    conf_calibration: f64,
}

impl DFlashConfidenceSizer {
    /// Empirical per-round latency curve (ms, verify + parallel draft) on Apple Silicon
    /// capturing the `M=4 -> M=5` (`k=3 -> k=4`) step so low-confidence tails stay at
    /// `k=2..3` (`M=3..4`) while high-confidence spans jump cleanly to `k=5..7` (`M=6..8`).
    #[inline]
    fn est_round_ms(k: usize) -> f64 {
        match k {
            0 => 10.5,
            1 => 14.5,
            2 => 15.5,
            3 => 16.8,
            4 => 19.2,
            5 => 19.8,
            6 => 20.8,
            7 => 21.8,
            n => 21.8 + 1.0 * ((n - 7) as f64),
        }
    }

    pub fn new(max_block: usize) -> Self {
        let max_b = max_block.clamp(1, 15);
        Self {
            max_block: max_b,
            ema_accept_ratio: 0.5,
            conf_calibration: 0.92,
        }
    }

    /// Full parallel draft length for DFlash2 block forward (capped by `limit`).
    pub fn draft_block_len(&self, limit: usize) -> usize {
        self.max_block.min(limit).max(1)
    }

    /// Backward-compatible alias returning the full parallel draft length (never locks down to `k=2`).
    pub fn current_draft_len(&self, limit: usize) -> usize {
        self.draft_block_len(limit)
    }

    /// Selects the optimal verify prefix length `k* in [min(2, max_k)..=max_k]` from
    /// per-position selector confidence probabilities `confs` (`P_draft(token_i)`).
    ///
    /// Uses full-block lookahead — ONLY valid for deterministic greedy decoding
    /// (`temperature <= 0.0`). For stochastic sampling (`temperature > 0.0`), call
    /// [`Self::select_verify_len_causal`] to preserve Leviathan rejection-sampling unbiasedness.
    pub fn select_verify_len(&self, confs: &[f32], max_len: usize) -> usize {
        let max_k = confs.len().min(max_len).min(self.max_block);
        if max_k <= 2 {
            return max_k.max(1);
        }
        let min_k = 2usize.min(max_k);
        let mut cum = 1.0f64;
        let mut expected_toks = 1.0f64; // bonus token is always emitted
        let mut best_k = min_k;
        let mut best_score = -1.0f64;

        for (i, &c_raw) in confs.iter().take(max_k).enumerate() {
            let p = if c_raw.is_finite() {
                ((c_raw as f64) * self.conf_calibration).clamp(0.0, 1.0)
            } else {
                0.0
            };
            cum *= p;
            expected_toks += cum;
            let k = i + 1;
            if k >= min_k {
                let score = expected_toks / Self::est_round_ms(k);
                if score > best_score {
                    best_score = score;
                    best_k = k;
                }
            }
        }
        best_k
    }

    /// Strictly causal (no-lookahead) predictable stopping rule for stochastic sampling
    /// (`temperature > 0.0`).
    ///
    /// In `rumlx_dflash2_select_impl`, `confs[i] = max_c q_i(c)` is computed strictly BEFORE
    /// sampling `X_i`, so `confs[i]` is measurable w.r.t. `sigma(X_0, ..., X_{i-1})` and
    /// independent of `X_i`. Deciding whether to include slot `i` (`{K* >= i + 1}`) by
    /// inspecting ONLY `confs[0..=i]` and stopping immediately at the first rejection ensures
    /// `{K* >= i + 1} ⊥ X_i | X_{<i}`, keeping Leviathan rejection + residual sampling
    /// mathematically unbiased for all `temperature > 0.0`.
    pub fn select_verify_len_causal(&self, confs: &[f32], max_len: usize) -> usize {
        let max_k = confs.len().min(max_len).min(self.max_block);
        if max_k <= 1 {
            return max_k.max(1);
        }
        let mut cum = 1.0f64;
        let mut expected_toks = 1.0f64; // bonus token is always emitted
        let mut k_keep = 0usize;

        for (i, &c_raw) in confs.iter().take(max_k).enumerate() {
            let p = if c_raw.is_finite() {
                ((c_raw as f64) * self.conf_calibration).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let prev_toks = expected_toks;
            cum *= p;
            expected_toks += cum;
            let k = i + 1;

            // Always include at least slot 0 (`k == 1`), which depends only on committed anchor.
            if k == 1 {
                k_keep = 1;
                continue;
            }
            // Amortized marginal time per extra draft token from `k - 1` to `k`, smoothed so
            // we never need to peek ahead at `confs[k..]` (which depend on `X_{k-1}`).
            let prev_score = prev_toks / Self::est_round_ms(k - 1);
            let next_score = expected_toks / Self::est_round_ms(k);
            if next_score >= prev_score {
                k_keep = k;
            } else {
                // Stop immediately without inspecting any subsequent `confs[k..]`.
                break;
            }
        }
        k_keep.max(1)
    }

    /// Updates online acceptance statistics and smooth confidence calibration factor
    /// from the verified prefix's `confs` and actual `accepted` count.
    pub fn observe_with_confs(&mut self, confs: Option<&[f32]>, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let ratio = (accepted as f64) / (drafted as f64);
        self.ema_accept_ratio = 0.8 * self.ema_accept_ratio + 0.2 * ratio;

        if let Some(cs) = confs {
            let n = cs.len().min(drafted);
            if n > 0 {
                let mut cum = 1.0f64;
                let mut raw_expected = 0.0f64;
                for &c in cs.iter().take(n) {
                    let p = if c.is_finite() {
                        (c as f64).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    cum *= p;
                    raw_expected += cum;
                }
                if raw_expected > 0.25 {
                    let obs_cal = ((accepted as f64) / raw_expected).clamp(0.55, 1.08);
                    self.conf_calibration =
                        (0.85 * self.conf_calibration + 0.15 * obs_cal).clamp(0.60, 1.05);
                }
            }
        }
    }

    pub fn observe(&mut self, drafted: usize, accepted: usize) {
        self.observe_with_confs(None, drafted, accepted);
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
    pub candidate_selector: Option<CandidateSelector>,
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
        let candidate_selector = if config.selector_rank() > 0 && config.selector_top_k() > 0 {
            Some(CandidateSelector::new_dense(
                config.hidden_size,
                config.effective_vocab_size(),
                config.selector_rank(),
                config.selector_top_k(),
            )?)
        } else {
            None
        };
        let mask_token_id = config.mask_token_id();
        Ok(Self {
            config,
            target_layer_ids,
            mask_token_id,
            fc,
            hidden_norm,
            layers,
            norm,
            candidate_selector,
        })
    }

    /// Attempts to load `<model_dir>/Qwen4-35B-A3B-DFlash2` if present.
    pub fn load_if_present(model_dir: &Path) -> Result<Option<Self>, MlxError> {
        let df_dir = model_dir.join("Qwen4-35B-A3B-DFlash2");
        if !df_dir.join("config.json").is_file() || !df_dir.join("model.safetensors").is_file() {
            return Ok(None);
        }
        Self::load_from_dir(&df_dir).map(Some)
    }

    /// Strictly loads and validates a DFlash2 draft checkpoint directory.
    ///
    /// Returns an explicit error if the checkpoint declares or partially contains
    /// `attention_conv`, `mlp_conv`, or `candidate_selector` weights with any missing
    /// tensor or shape mismatch (never silently drops weights!).
    pub fn load_from_dir(df_dir: &Path) -> Result<Self, MlxError> {
        let config = DFlash2Config::from_dir(df_dir)
            .map_err(|e| MlxError::InvalidArg(format!("failed to parse DFlash2 config: {e}")))?;
        if config.hidden_size <= 0
            || config.num_hidden_layers == 0
            || config.num_attention_heads <= 0
            || config.num_key_value_heads <= 0
            || config.head_dim <= 0
            || config.num_attention_heads % config.num_key_value_heads != 0
        {
            return Err(MlxError::InvalidArg(format!(
                "invalid DFlash2 config geometry: H={}, L={}, Hq={}, Hkv={}, D={}",
                config.hidden_size,
                config.num_hidden_layers,
                config.num_attention_heads,
                config.num_key_value_heads,
                config.head_dim
            )));
        }

        let loader = SafetensorsLoader::open(df_dir)?;
        let norm_cfg = RmsNormConfig::standard(config.rms_norm_eps);
        let target_layer_ids = config.target_layer_ids();
        let expected_fc_in = (target_layer_ids.len() as i32) * config.hidden_size;

        let fc = loader.load_linear("fc")?;
        if fc.in_features() != expected_fc_in || fc.out_features() != config.hidden_size {
            return Err(MlxError::ShapeMismatch(format!(
                "DFlash2 fc expected [{}, {expected_fc_in}], got [{}, {}]",
                config.hidden_size,
                fc.out_features(),
                fc.in_features()
            )));
        }
        let hidden_norm_w = loader.load_tensor("hidden_norm.weight")?;
        if hidden_norm_w.shape() != [config.hidden_size] {
            return Err(MlxError::ShapeMismatch(format!(
                "DFlash2 hidden_norm.weight expected [{}], got {:?}",
                config.hidden_size,
                hidden_norm_w.shape()
            )));
        }
        let hidden_norm = RmsNorm::from_weight(hidden_norm_w, norm_cfg)?;

        let norm_w = loader.load_tensor("norm.weight")?;
        if norm_w.shape() != [config.hidden_size] {
            return Err(MlxError::ShapeMismatch(format!(
                "DFlash2 norm.weight expected [{}], got {:?}",
                config.hidden_size,
                norm_w.shape()
            )));
        }
        let norm = RmsNorm::from_weight(norm_w, norm_cfg)?;

        let has_any_conv_key = loader
            .keys()
            .any(|k| k.contains(".attention_conv.") || k.contains(".mlp_conv."));
        let require_convs = config.conv_kernel_size() > 0 || has_any_conv_key;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(DFlash2Layer::load(
                &loader,
                &format!("layers.{i}"),
                &config,
                require_convs,
            )?);
        }

        let has_any_selector_key = loader
            .keys()
            .any(|k| k.starts_with("candidate_selector."));
        let require_selector =
            config.selector_rank() > 0 || config.selector_top_k() > 0 || has_any_selector_key;
        let candidate_selector = if require_selector {
            Some(CandidateSelector::load(&loader, &config)?)
        } else {
            None
        };

        let mask_token_id = config.mask_token_id();
        Ok(Self {
            config,
            target_layer_ids,
            mask_token_id,
            fc,
            hidden_norm,
            layers,
            norm,
            candidate_selector,
        })
    }

    /// Returns whether every layer has dynamic `attention_conv` & `mlp_conv` loaded.
    pub fn has_dynamic_convs(&self) -> bool {
        !self.layers.is_empty()
            && self
                .layers
                .iter()
                .all(|l| l.attention_conv.is_some() && l.mlp_conv.is_some())
    }

    /// Allocates bounded sliding-window [`RotatingKvCache`] per layer (`max_size = sliding_window`).
    pub fn make_cache(&self) -> Vec<RotatingKvCache> {
        let max_size = self
            .config
            .effective_sliding_window()
            .unwrap_or(self.config.sliding_window.max(2048))
            .max(1);
        (0..self.layers.len())
            .map(|_| RotatingKvCache::new(max_size, 0).expect("sliding_window >= 1"))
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

    /// Number of transformer layers in this DFlash2 draft model.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Default causal block limit (`4` for causal DFlash2 checkpoints, aligned with
    /// `3rd/omlx/omlx/speculative/dflash/__init__.py:_CAUSAL_DFLASH2_BLOCK`).
    pub fn default_causal_block_size(&self) -> usize {
        let trained = self.block_size();
        if self.config.is_causal {
            trained.min(DEFAULT_CAUSAL_DFLASH2_BLOCK)
        } else {
            trained
        }
    }

    /// Safely quantizes **ONLY** `Linear` layers whose `in_features % 64 == 0` to
    /// 4-bit GS64 Affine (`fc`, `layers[*].{q,k,v,o,gate,up,down}_proj`, and
    /// `candidate_selector.hidden_projection`).
    ///
    /// **STRICTLY NEVER quantizes**:
    /// - `candidate_selector.predecessor_codebook` & `successor_codebook` (kept BF16)
    /// - 3D dynamic `attention_conv` & `mlp_conv`
    /// - Any `RmsNorm` layer.
    pub fn quantize_linear_layers_only_q4(&mut self) -> Result<usize, MlxError> {
        let mut count = 0usize;
        if quantize_single_linear_q4_gs64(&mut self.fc)? {
            count += 1;
        }
        for layer in &mut self.layers {
            count += layer.quantize_linears_q4_gs64()?;
        }
        if let Some(ref mut sel) = self.candidate_selector
            && quantize_single_linear_q4_gs64(&mut sel.hidden_projection)?
        {
            count += 1;
        }
        Ok(count)
    }

    /// Returns `true` iff every 3D dynamic conv (`attention_conv`/`mlp_conv`) and
    /// `RmsNorm` remains unquantized floating-point.
    pub fn has_unquantized_convs_and_norms(&self) -> bool {
        let norm_ok = |n: &RmsNorm| {
            matches!(
                n.weight.dtype(),
                Dtype::Float32 | Dtype::Float16 | Dtype::BFloat16
            )
        };
        norm_ok(&self.hidden_norm)
            && norm_ok(&self.norm)
            && self
                .layers
                .iter()
                .all(DFlash2Layer::has_unquantized_convs_and_norms)
    }

    /// Zero-copy in-place ring-cache DFlash2 forward pass supporting both committed
    /// drafting (`commit = true`) and zero-sync GPU `predraft` (`commit = false`,
    /// `lazy_totals = Some(&totals_gpu)`).
    #[allow(non_snake_case)]
    pub fn forward_block_ring(
        &self,
        concat_target_hiddens: &MlxArray,
        noise_embeddings: &MlxArray,
        ring_cache: &mut DFlashRingCache,
        commit: bool,
        lazy_totals: Option<&MlxArray>,
    ) -> Result<(MlxArray, DFlashRingUpdate), MlxError> {
        if ring_cache.keys.len() != self.layers.len()
            || ring_cache.values.len() != self.layers.len()
        {
            return Err(MlxError::InvalidArg(format!(
                "DFlash2DraftModel::forward_block_ring cache len ({}) != layers ({})",
                ring_cache.keys.len(),
                self.layers.len()
            )));
        }

        let B = noise_embeddings.dim(0);
        let L = noise_embeddings.dim(1);
        let ctx_len = concat_target_hiddens.dim(1) as usize;
        let base_fed = ring_cache.fed;
        ring_cache.ensure_capacity(base_fed + ctx_len)?;
        let capacity = ring_cache.capacity;
        let ring_wrapped = ring_cache.is_wrapped_for(base_fed + ctx_len);

        let ctx = if ctx_len > 0 {
            self.hidden_norm
                .forward(&self.fc.forward(concat_target_hiddens)?)?
        } else {
            MlxArray::zeros(&[B, 0, self.config.hidden_size], noise_embeddings.dtype())?
        };

        // Update circular slot positions (copy-on-write; never mutates committed ring if !commit)
        let new_pos = if ctx_len > 0 {
            let pos_vals = MlxArray::arange(
                base_fed as f64,
                (base_fed + ctx_len) as f64,
                1.0,
                Dtype::Int32,
            )?
            .reshape(&[1, ctx_len as i32])?;
            let pos_vals = if B > 1 {
                ops::broadcast_to(&pos_vals, &[B, ctx_len as i32])?
            } else {
                pos_vals
            };
            write_circular_ring_axis(&ring_cache.pos, &pos_vals, 1, base_fed, capacity)?
        } else {
            ring_cache.pos.clone()
        };

        let totals = match lazy_totals {
            Some(t) => t.reshape(&[B])?.astype(Dtype::Int32)?,
            None => ops::broadcast_to(
                &MlxArray::from_i32((base_fed + ctx_len) as i32),
                &[B],
            )?,
        };
        let blk_range = MlxArray::arange(0.0, L as f64, 1.0, Dtype::Int32)?.reshape(&[1, L])?;
        let query_positions = totals.reshape(&[B, 1])?.add(&blk_range)?; // [B, L]

        // Build per-query boolean mask `[B, 1, L, C + L]` over ring slots `[0..C)` + block `[0..L)`
        let pos_ge_zero = ops::greater_equal(&new_pos, &MlxArray::from_i32(0))?;
        let pos_lt_tot = ops::less(&new_pos, &totals.reshape(&[B, 1])?)?;
        let ring_valid = ops::logical_and(&pos_ge_zero, &pos_lt_tot)?; // [B, C]
        let mut hist_mask =
            ops::broadcast_to(&ring_valid.reshape(&[B, 1, capacity as i32])?, &[B, L, capacity as i32])?;
        let mut blk_mask = if self.config.is_causal {
            let q_i = blk_range.reshape(&[1, L, 1])?;
            let k_i = blk_range.reshape(&[1, 1, L])?;
            ops::broadcast_to(&ops::less_equal(&k_i, &q_i)?, &[B, L, L])?
        } else {
            MlxArray::ones(&[B, L, L], Dtype::Bool)?
        };
        if let Some(sw) = ring_cache.sliding_window {
            let slots = (sw.saturating_sub(1)) as i32;
            let q_pos_3d = query_positions.reshape(&[B, L, 1])?;
            let lower = q_pos_3d.sub(&MlxArray::from_i32(slots))?;
            let ring_sw = ops::greater_equal(&new_pos.reshape(&[B, 1, capacity as i32])?, &lower)?;
            hist_mask = ops::logical_and(&hist_mask, &ring_sw)?;
            let q_i = blk_range.reshape(&[1, L, 1])?;
            let k_i = blk_range.reshape(&[1, 1, L])?;
            let blk_sw = ops::greater_equal(&k_i, &q_i.sub(&MlxArray::from_i32(slots))?)?;
            blk_mask = ops::logical_and(&blk_mask, &ops::broadcast_to(&blk_sw, &[B, L, L])?)?;
        }
        let full_mask = ops::concatenate(&[&hist_mask, &blk_mask], 2)?.reshape(&[
            B,
            1,
            L,
            capacity as i32 + L,
        ])?;

        let mut h = noise_embeddings.clone();
        let mut next_keys = Vec::with_capacity(self.layers.len());
        let mut next_values = Vec::with_capacity(self.layers.len());
        for (idx, layer) in self.layers.iter().enumerate() {
            let (h_next, rk_next, rv_next) = layer.forward_ring(
                &h,
                &ctx,
                &ring_cache.keys[idx],
                &ring_cache.values[idx],
                base_fed,
                capacity,
                ring_wrapped,
                &query_positions,
                &full_mask,
            )?;
            h = h_next;
            next_keys.push(rk_next);
            next_values.push(rv_next);
        }

        let out = self.norm.forward(&h)?;
        let update = DFlashRingUpdate {
            keys: next_keys,
            values: next_values,
            pos: new_pos,
            base_fed,
            written_len: ctx_len,
        };
        if commit {
            ring_cache.apply_update(update.clone(), ctx_len);
        }
        Ok((out, update))
    }

    /// Projects concatenated multi-layer target hidden states (`[B, S, K * H]`) and runs
    /// the DFlash2 layers on `noise_embeddings` (`[B, block_size, H]`), returning
    /// final hidden states `[B, block_size, H]` ready for shared `lm_head`.
    pub fn forward_block(
        &self,
        concat_target_hiddens: &MlxArray,
        noise_embeddings: &MlxArray,
        cache: &mut [RotatingKvCache],
    ) -> Result<MlxArray, MlxError> {
        if cache.len() != self.layers.len() {
            return Err(MlxError::InvalidArg(format!(
                "DFlash2DraftModel::forward_block cache len ({}) != layers ({})",
                cache.len(),
                self.layers.len()
            )));
        }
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

    /// Applies `output_multiplier` and runs `candidate_selector` when present.
    pub fn scale_logits(&self, logits: &MlxArray) -> Result<MlxArray, MlxError> {
        let mult = self.config.output_multiplier();
        if (mult - 1.0).abs() > 1e-6 {
            logits.mul(&MlxArray::from_f32(mult))
        } else {
            Ok(logits.clone())
        }
    }
}
