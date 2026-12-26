pub mod deltanet;
pub mod elementwise;
pub mod gemma4;
pub mod gguf;
pub mod hc;
pub mod inkling2;
pub mod moe;
pub mod oqh;
pub mod ple;
pub mod qsa;
pub mod quant_kv;
pub mod sampling;
pub mod speculative;
pub use crate::telemetry;
pub mod trellis;
pub mod verify_qmm;

pub use crate::primitives::{
    m5_gather_qmm_nax, nax_skinny_qmm, oq_a8_nax_qmm, oq_a8_quantize, row_exact_qmv,
    verify_group_sg8, verify_msg, verify_sg8, verify_swiglu_sg8,
};
#[doc(hidden)]
pub use crate::primitives::{smoke_add, smoke_add_explicit};

pub use deltanet::{
    fused_gdn_decode, fused_gdn_prefill_pipelined, fused_gdn_replay_state,
    fused_gdn_step_single_launch, fused_gdn_verify_with_replay,
};
pub use elementwise::{
    fused_qk_norm_rope, fused_qk_norm_rope_ex, fused_residual_rmsnorm, fused_snake1d, fused_swiglu,
};
pub use gemma4::{
    gemma4_geglu, gemma4_logit_softcap, gemma4_moe_combine, gemma4_moe_router_topk,
};
pub use gguf::{
    GgufExpertsView, GgufLinearView, GgufOneExpertView, GgufRawEmbedView, gguf_embed_gather,
    gguf_linear_forward, gguf_repack, moe_gguf_switch_apply,
};
pub use hc::{
    HcQuantDecodeOutput, fused_hc_grouped_norm_inject, fused_hc_post_combine, fused_hc_pre_mix,
    fused_hc_quantized_decode,
};
pub use inkling2::{
    inkling2_attn_res_fused, inkling2_banded_sink_attn, inkling2_dynamic_conv, inkling2_fp_experts,
    inkling2_loop_mix, inkling2_moe_short_conv, inkling2_output_gate, inkling2_qkv_post,
    inkling2_route_topk, inkling2_router_gemv, inkling2_short_conv, inkling2_situ_interleaved,
};
pub use moe::{
    MoeQuantBankView, MoeSharedExpertBundle, make_one_expert_view, moe_routed_decode_verify,
    moe_routed_decode_verify_inline_router, moe_weighted_sum_tiled, qmv_fast_layout, router_gemv,
    router_gemv_topk, router_softmax_topk,
};
pub use oqh::{
    GatedNormAct, oqh_act_pair_had, oqh_act_split_had, oqh_dequantize_group_affine,
    oqh_dequantize_group_affine_rotated, oqh_dequantize_row_scale,
    oqh_dequantize_row_scale_rotated, oqh_gather_qmm, oqh_gather_qmv, oqh_gnorm_had, oqh_qmm,
    oqh_qmv, oqh_rmsnorm_had, oqh_rotate,
};
pub use ple::{PleShardedTableView, ple_hash_gather_16head};
pub use qsa::{
    QsaPrepRope, QsaTopkSelection, prep_qk_mrope_fused, qsa_indexer_score_topk,
    sparse_gqa_attention, verify_sdpa_fused,
};
pub use quant_kv::{
    Nvfp4Tensor, QuantizedTensor, nvfp4_kv_commit, nvfp4_kv_dequant, nvfp4_kv_sdpa,
    nvfp4_kv_sparse_sdpa, nvfp4_kv_write, quantized_kv_sdpa, quantized_kv_sdpa_with_visible,
    quantized_kv_sparse_sdpa_with_visible, rht_rotate_forward, rht_rotate_inverse, rht_sign_vector,
};
pub use sampling::{
    GpuSampleResult, GpuSamplingConfig, apply_min_p, apply_presence_frequency_penalty,
    apply_repetition_penalty, apply_top_k, apply_top_p, fused_topk_logprobs, gpu_sample,
    gpu_sample_top_k_inclusive_top_p, gpu_sample_with_density, topk_indices,
};
pub use speculative::{dflash_block_attention, dflash2_select};
pub use telemetry::{
    DispatchPolicy, DispatchProbe, DispatchReport, GgufKernel, KernelId, NaxOverride,
    QmmDispatchMode, QmmKernel, capture_dispatches, current_dispatch_policy, current_nax_override,
    current_qmm_dispatch_mode, try_capture_dispatches, with_dispatch_policy, with_qmm_dispatch_mode,
};
pub use trellis::{
    TRELLIS_DECODE_MAX_M, TRELLIS_MOE_DECODE_ROWS, TRELLIS_ROT_OUT, TrellisActivation,
    TrellisCode, trellis_dense_gemm, trellis_dense_gemv, trellis_dequant, trellis_moe_act_rotate,
    trellis_moe_combine, trellis_moe_decode_dn, trellis_moe_decode_gu, trellis_moe_gemm,
    trellis_moe_plan, trellis_rot_in_for, trellis_rotate,
};
pub use verify_qmm::{
    DenseLinearView, LinearProject, QuantLinearView, grouped_linear_forward,
    m5_gather_qmm_nax_dispatch, mlx_qmv_fast_layout, quantized_linear_forward_dispatched,
    swiglu_mlp_forward_dispatched,
};

use std::sync::OnceLock;

use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::fast::{MetalKernel, TemplateArg};
use crate::metallib::metal_is_available;
use crate::ops;

/// Shared speculative verification tree topology consumed by `rumlx-mlx` fused
/// GDN/QSA kernels and `rumlx-llm` tree verifiers (Tasks 4 & 9).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyTree {
    /// Immediate parent row index for each row `r in 0..valid_rows` (`-1` for anchor/root).
    pub parent: Vec<i32>,
    /// Depth of each row from root (`0` for root, `depth[parent[r]] + 1` for children).
    pub depth: Vec<i32>,
    /// 32-bit ancestor bitmask per row (bit `j` is 1 iff row `j` is an ancestor of `r`, including `r`).
    pub ancestors: Vec<u32>,
    /// Number of active/valid rows in the tree (`<= parent.len()`).
    pub valid_rows: usize,
}

impl VerifyTree {
    /// Builds a linear chain verify tree `0 -> 1 -> ... -> len - 1`.
    pub fn chain(len: usize) -> Self {
        let mut parent = Vec::with_capacity(len);
        let mut depth = Vec::with_capacity(len);
        let mut ancestors = Vec::with_capacity(len);
        for r in 0..len {
            parent.push(if r == 0 { -1 } else { (r - 1) as i32 });
            depth.push(r as i32);
            let mask = if r >= 31 {
                u32::MAX
            } else {
                (1u32 << (r + 1)) - 1
            };
            ancestors.push(mask);
        }
        Self {
            parent,
            depth,
            ancestors,
            valid_rows: len,
        }
    }

    /// Constructs a validated [`VerifyTree`] from topologically ordered parent indices
    /// (`parent[0] == -1`, `parent[r] < r as i32`).
    pub fn from_parents(parent: Vec<i32>) -> Result<Self, MlxError> {
        let n = parent.len();
        if n > 32 {
            return Err(MlxError::InvalidArg(format!(
                "VerifyTree supports at most 32 rows for 32-bit ancestor masks, got {n}"
            )));
        }
        let mut depth = vec![0i32; n];
        let mut ancestors = vec![0u32; n];
        for r in 0..n {
            let p = parent[r];
            if p < -1 || p >= r as i32 {
                return Err(MlxError::InvalidArg(format!(
                    "VerifyTree invalid parent[{r}] = {p} (must be -1 or in 0..{r})"
                )));
            }
            if p < 0 {
                depth[r] = 0;
                ancestors[r] = 1u32 << r;
            } else {
                let pu = p as usize;
                depth[r] = depth[pu] + 1;
                ancestors[r] = (1u32 << r) | ancestors[pu];
            }
        }
        Ok(Self {
            parent,
            depth,
            ancestors,
            valid_rows: n,
        })
    }

    /// Validates internal consistency for a verify block of `seq_len` rows.
    pub fn validate(&self, seq_len: usize) -> Result<(), MlxError> {
        if self.valid_rows == 0 || self.valid_rows > seq_len || self.valid_rows > 32 {
            return Err(MlxError::InvalidArg(format!(
                "VerifyTree valid_rows ({}) invalid for seq_len ({seq_len})",
                self.valid_rows
            )));
        }
        if self.parent.len() < self.valid_rows
            || self.depth.len() < self.valid_rows
            || self.ancestors.len() < self.valid_rows
        {
            return Err(MlxError::InvalidArg(format!(
                "VerifyTree metadata shorter than valid_rows ({})",
                self.valid_rows
            )));
        }
        for (r, &p) in self.parent.iter().enumerate().take(self.valid_rows) {
            if p < -1 || p >= r as i32 {
                return Err(MlxError::InvalidArg(format!(
                    "VerifyTree non-topological parent[{r}] = {p}"
                )));
            }
        }
        Ok(())
    }

    /// Returns `true` iff every active row `r in 0..valid_rows` forms a single linear chain.
    pub fn is_linear_chain(&self) -> bool {
        for r in 0..self.valid_rows {
            let expected_parent = if r == 0 { -1 } else { (r - 1) as i32 };
            let expected_anc = if r >= 31 {
                u32::MAX
            } else {
                (1u32 << (r + 1)) - 1
            };
            if self.parent.get(r).copied() != Some(expected_parent)
                || self.ancestors.get(r).copied() != Some(expected_anc)
            {
                return false;
            }
        }
        true
    }
}

/// Metal kernel body for the fused GatedDeltaNet delta-rule recurrence step.
pub const DELTANET_STEP_METAL_SOURCE: &str = include_str!("deltanet_step.metal");

static DELTANET_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();
static DELTANET_TRACE_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_deltanet_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = DELTANET_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_gated_delta_step",
            &["q", "k", "v", "decay", "beta", "state_in", "T_arr"],
            &["y", "state_out"],
            DELTANET_STEP_METAL_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_deltanet_trace_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = DELTANET_TRACE_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_gated_delta_step_trace",
            &["q", "k", "v", "decay", "beta", "state_in", "T_arr"],
            &["y", "state_out", "state_trace"],
            DELTANET_STEP_METAL_SOURCE,
            "#define RUMLX_DELTA_WRITE_TRACE 1\n",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Runs the fused GatedDeltaNet delta-rule recurrence directly in a single
/// Metal compute kernel when `Dk >= 32 && Dk % 32 == 0` and Metal is available,
/// falling back cleanly to exact op-by-op MLX recurrence for tiny test shapes.
///
/// Expected shapes:
/// - `q`, `k`: `[B, T, Hk, Dk]`
/// - `v`: `[B, T, Hv, Dv]` (`Hv % Hk == 0`)
/// - `decay`: `[B, T, Hv]` (already `exp(g)` in Float32)
/// - `beta`: `[B, T, Hv]` (already `sigmoid(b)` in Float32)
/// - `state`: `[B, Hv, Dv, Dk]` (Float32)
///
/// Returns `(y: [B, T, Hv, Dv], new_state: [B, Hv, Dv, Dk])`.
#[allow(non_snake_case)]
pub fn fused_gated_delta_step(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    decay: &MlxArray,
    beta: &MlxArray,
    state: &MlxArray,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let q_shape = q.shape();
    let v_shape = v.shape();
    let s_shape = state.shape();
    if q_shape.len() != 4 || v_shape.len() != 4 || s_shape.len() != 4 {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_gated_delta_step expects 4D q={q_shape:?}, v={v_shape:?}, state={s_shape:?}"
        )));
    }

    let (B, T, Hk, Dk) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let (Hv, Dv) = (v_shape[2], v_shape[3]);
    if Hv % Hk != 0 || s_shape != [B, Hv, Dv, Dk] {
        return Err(MlxError::ShapeMismatch(format!(
            "incompatible DeltaNet shapes: q={q_shape:?}, v={v_shape:?}, state={s_shape:?}"
        )));
    }

    if Dk >= 32 && Dk % 32 == 0 && metal_is_available() {
        let kernel = get_deltanet_kernel()?;
        let in_dtype = q.dtype();
        let st_dtype = state.dtype();
        let k_cast = k.astype(in_dtype)?;
        let v_cast = v.astype(in_dtype)?;
        let decay_f32 = decay.astype(Dtype::Float32)?;
        let beta_f32 = beta.astype(Dtype::Float32)?;
        let t_arr = MlxArray::from_slice_i32(&[T], &[1])?;

        let tg_y = Dv.clamp(1, 4);
        let out_y_shape = [B, T, Hv, Dv];
        let out_s_shape = [B, Hv, Dv, Dk];
        // `ensure_row_contiguous = true` on `MetalKernel` handles contiguity inside MLX.
        let outputs = kernel.apply(
            &[q, &k_cast, &v_cast, &decay_f32, &beta_f32, state, &t_arr],
            &[&out_y_shape, &out_s_shape],
            &[in_dtype, st_dtype],
            (32, Dv, B * Hv),
            (32, tg_y, 1),
            &[
                ("InT", TemplateArg::Dtype(in_dtype)),
                ("StT", TemplateArg::Dtype(st_dtype)),
                ("Dk", TemplateArg::Int(Dk)),
                ("Dv", TemplateArg::Int(Dv)),
                ("Hk", TemplateArg::Int(Hk)),
                ("Hv", TemplateArg::Int(Hv)),
            ],
            None,
            false,
        )?;
        let mut iter = outputs.into_iter();
        let y = iter.next().unwrap();
        let new_state = iter.next().unwrap();
        Ok((y, new_state))
    } else {
        gated_delta_recurrence_ops(q, k, v, decay, beta, state, false)
            .map(|(y, st, _)| (y, st))
    }
}

/// Runs the fused GatedDeltaNet delta-rule recurrence in ONE Metal compute kernel
/// while simultaneously writing every intermediate recurrent step state to
/// `state_trace: [B, T, Hv, Dv, Dk]` for zero-overhead MTP speculative verification
/// rollback (`T <= 8`).
///
/// Falls back to exact op-by-op MLX recurrence when `Dk < 32`, `Dk % 32 != 0`, or
/// Metal is unavailable.
#[allow(non_snake_case)]
pub fn fused_gated_delta_step_with_trace(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    decay: &MlxArray,
    beta: &MlxArray,
    state: &MlxArray,
) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
    let q_shape = q.shape();
    let v_shape = v.shape();
    let s_shape = state.shape();
    if q_shape.len() != 4 || v_shape.len() != 4 || s_shape.len() != 4 {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_gated_delta_step_with_trace expects 4D q={q_shape:?}, v={v_shape:?}, state={s_shape:?}"
        )));
    }

    let (B, T, Hk, Dk) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let (Hv, Dv) = (v_shape[2], v_shape[3]);
    if Hv % Hk != 0 || s_shape != [B, Hv, Dv, Dk] {
        return Err(MlxError::ShapeMismatch(format!(
            "incompatible DeltaNet shapes: q={q_shape:?}, v={v_shape:?}, state={s_shape:?}"
        )));
    }

    if Dk >= 32 && Dk % 32 == 0 && metal_is_available() {
        let kernel = get_deltanet_trace_kernel()?;
        let in_dtype = q.dtype();
        let st_dtype = state.dtype();
        let k_cast = k.astype(in_dtype)?;
        let v_cast = v.astype(in_dtype)?;
        let decay_f32 = decay.astype(Dtype::Float32)?;
        let beta_f32 = beta.astype(Dtype::Float32)?;
        let t_arr = MlxArray::from_slice_i32(&[T], &[1])?;

        let tg_y = Dv.clamp(1, 4);
        let out_y_shape = [B, T, Hv, Dv];
        let out_s_shape = [B, Hv, Dv, Dk];
        let out_trace_shape = [B, T, Hv, Dv, Dk];
        let outputs = kernel.apply(
            &[q, &k_cast, &v_cast, &decay_f32, &beta_f32, state, &t_arr],
            &[&out_y_shape, &out_s_shape, &out_trace_shape],
            &[in_dtype, st_dtype, st_dtype],
            (32, Dv, B * Hv),
            (32, tg_y, 1),
            &[
                ("InT", TemplateArg::Dtype(in_dtype)),
                ("StT", TemplateArg::Dtype(st_dtype)),
                ("Dk", TemplateArg::Int(Dk)),
                ("Dv", TemplateArg::Int(Dv)),
                ("Hk", TemplateArg::Int(Hk)),
                ("Hv", TemplateArg::Int(Hv)),
            ],
            None,
            false,
        )?;
        let mut iter = outputs.into_iter();
        let y = iter.next().unwrap();
        let new_state = iter.next().unwrap();
        let state_trace = iter.next().unwrap();
        Ok((y, new_state, state_trace))
    } else {
        let (y, st, steps) = gated_delta_recurrence_ops(q, k, v, decay, beta, state, true)?;
        let refs: Vec<&MlxArray> = steps.iter().collect();
        let state_trace = ops::stack(&refs, 1)?; // [B, T, Hv, Dv, Dk]
        Ok((y, st, state_trace))
    }
}

/// Op-by-op delta-rule recurrence in Float32, optionally capturing every
/// intermediate step state `[B, Hv, Dv, Dk]` for exact MTP speculative rollback.
///
/// Shapes match [`fused_gated_delta_step`]:
/// - `q`, `k`: `[B, T, Hk, Dk]`
/// - `v`: `[B, T, Hv, Dv]`
/// - `decay`: `[B, T, Hv]` (already `exp(g)`)
/// - `beta`: `[B, T, Hv]` (already `sigmoid(b)`)
/// - `state`: `[B, Hv, Dv, Dk]` (Float32)
#[allow(non_snake_case)]
pub fn gated_delta_recurrence_ops(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    decay: &MlxArray,
    beta: &MlxArray,
    state: &MlxArray,
    capture_step_states: bool,
) -> Result<(MlxArray, MlxArray, Vec<MlxArray>), MlxError> {
    let q_shape = q.shape();
    let v_shape = v.shape();
    let (B, T, Hk, Dk) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let (Hv, Dv) = (v_shape[2], v_shape[3]);
    let out_dtype = q.dtype();

    let ratio = Hv / Hk;
    let q_exp = repeat_interleave_heads(&q.astype(Dtype::Float32)?, ratio)?;
    let k_exp = repeat_interleave_heads(&k.astype(Dtype::Float32)?, ratio)?;
    let v_f32 = v.astype(Dtype::Float32)?;
    let decay_f32 = decay.astype(Dtype::Float32)?;
    let beta_f32 = beta.astype(Dtype::Float32)?;

    // Layout [B, Hv, T, ...] for exact FP32 delta-rule scan: state is [B, Hv, Dv, Dk].
    let q_row_all = q_exp.transpose_axes(&[0, 2, 1, 3])?.reshape(&[B, Hv, T, 1, Dk])?;
    let k_row_all = k_exp.transpose_axes(&[0, 2, 1, 3])?.reshape(&[B, Hv, T, 1, Dk])?;
    let v_col_all = v_f32.transpose_axes(&[0, 2, 1, 3])?.reshape(&[B, Hv, T, Dv, 1])?;
    let decay_all = decay_f32.transpose_axes(&[0, 2, 1])?.reshape(&[B, Hv, T, 1, 1])?;
    let beta_all = beta_f32.transpose_axes(&[0, 2, 1])?.reshape(&[B, Hv, T, 1, 1])?;

    let mut cur_state = state.astype(Dtype::Float32)?;
    let mut ys = Vec::with_capacity(T as usize);
    let mut step_states = if capture_step_states {
        Vec::with_capacity(T as usize)
    } else {
        Vec::new()
    };

    const EVAL_INTERVAL: i32 = 8;

    for t in 0..T {
        let dec_t = decay_all.slice_axis(2, t, t + 1)?.squeeze_axis(2)?; // [B, Hv, 1, 1]
        let k_row = k_row_all.slice_axis(2, t, t + 1)?.squeeze_axis(2)?; // [B, Hv, 1, Dk]
        let v_t = v_col_all.slice_axis(2, t, t + 1)?.squeeze_axis(2)?; // [B, Hv, Dv, 1]
        let beta_t = beta_all.slice_axis(2, t, t + 1)?.squeeze_axis(2)?; // [B, Hv, 1, 1]
        let q_row = q_row_all.slice_axis(2, t, t + 1)?.squeeze_axis(2)?; // [B, Hv, 1, Dk]

        cur_state = cur_state.mul(&dec_t)?;
        let kv_mem = cur_state.mul(&k_row)?.sum_axis(-1, true)?; // [B, Hv, Dv, 1]
        let delta = v_t.sub(&kv_mem)?.mul(&beta_t)?; // [B, Hv, Dv, 1]
        cur_state = cur_state.add(&delta.mul(&k_row)?)?; // [B, Hv, Dv, Dk]
        ys.push(cur_state.mul(&q_row)?.sum_axis(-1, true)?); // [B, Hv, Dv, 1]

        if capture_step_states {
            step_states.push(cur_state.clone());
        }

        if T > EVAL_INTERVAL && (t + 1) % EVAL_INTERVAL == 0 {
            crate::array::async_eval(&[&cur_state])?;
        }
    }

    let y_refs: Vec<&MlxArray> = ys.iter().collect();
    let y = ops::stack(&y_refs, 2)?
        .reshape(&[B, Hv, T, Dv])?
        .transpose_axes(&[0, 2, 1, 3])?
        .astype(out_dtype)?;

    Ok((y, cur_state, step_states))
}

/// Expands `[..., Hk, D]` -> `[..., Hk * ratio, D]` via repeat-interleave.
pub(crate) fn repeat_interleave_heads(x: &MlxArray, ratio: i32) -> Result<MlxArray, MlxError> {
    if ratio == 1 {
        return Ok(x.clone());
    }
    let shape = x.shape();
    let ndim = shape.len();
    let heads = shape[ndim - 2];

    let mut expanded = shape.clone();
    expanded.insert(ndim - 1, 1);
    let x = x.reshape(&expanded)?;

    let mut bcast = expanded;
    bcast[ndim - 1] = ratio;
    let x = ops::broadcast_to(&x, &bcast)?;

    let mut final_shape = shape;
    final_shape[ndim - 2] = heads * ratio;
    x.reshape(&final_shape)
}
