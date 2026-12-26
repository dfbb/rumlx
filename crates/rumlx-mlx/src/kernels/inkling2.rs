//! Validated, telemetry-instrumented Inkling-2 custom Metal kernels (Tier 2).

use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::primitives;
use crate::telemetry::{KernelId, record_dispatch};

/// Causal short convolution (`sconv(K <= 8)`) with optional FP32 residual add
/// and FP32 padded rollback window.
pub fn inkling2_short_conv(
    x: &MlxArray,
    w: &MlxArray,
    state: &MlxArray,
    residual: Option<&MlxArray>,
    scale: f32,
    out_f32: bool,
) -> Result<(MlxArray, MlxArray), MlxError> {
    if x.ndim() != 3 || w.ndim() != 2 {
        return Err(MlxError::ShapeMismatch(format!(
            "inkling2_short_conv: expected 3D x and 2D w, got x={:?}, w={:?}",
            x.shape(),
            w.shape()
        )));
    }
    let out = primitives::inkling2_short_conv(x, w, state, residual, scale, out_f32)?;
    record_dispatch(KernelId::Inkling2ShortConv);
    Ok(out)
}

/// Full-attention K/V dynamic causal short convolution + FP32 rollback window.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_dynamic_conv(
    x: &MlxArray,
    dyn_taps: &MlxArray,
    static_w: &MlxArray,
    state: &MlxArray,
    heads: i32,
    scale: f32,
    out_f32: bool,
) -> Result<(MlxArray, MlxArray), MlxError> {
    if heads <= 0 || x.ndim() != 3 {
        return Err(MlxError::InvalidArg(format!(
            "inkling2_dynamic_conv: expected heads > 0 and 3D x, got heads={heads}, x={:?}",
            x.shape()
        )));
    }
    let out =
        primitives::inkling2_dynamic_conv(x, dyn_taps, static_w, state, heads, scale, out_f32)?;
    record_dispatch(KernelId::Inkling2DynamicConv);
    Ok(out)
}

/// Fused Q/R scale + L2 clip, K L2 clip, V weightless unit-RMS, and optional log-tau scaling.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_qkv_post(
    q: &MlxArray,
    k: &MlxArray,
    v_f32: &MlxArray,
    r: &MlxArray,
    q_scale: &MlxArray,
    r_scale: &MlxArray,
    tau: Option<&MlxArray>,
    n_heads: i32,
    n_kv_heads: i32,
    qk_clip: f32,
    r_clip: f32,
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), MlxError> {
    if n_heads <= 0 || n_kv_heads <= 0 {
        return Err(MlxError::InvalidArg(format!(
            "inkling2_qkv_post: invalid head counts n_heads={n_heads}, n_kv_heads={n_kv_heads}"
        )));
    }
    let out = primitives::inkling2_qkv_post(
        q, k, v_f32, r, q_scale, r_scale, tau, n_heads, n_kv_heads, qk_clip, r_clip,
    )?;
    record_dispatch(KernelId::Inkling2QkvPost);
    Ok(out)
}

/// No-RoPE GQA banded relative-bias + per-query zero-value sink logit attention.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_banded_sink_attn(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    rel: &MlxArray,
    sink: &MlxArray,
    scale: f32,
    window: i32,
) -> Result<MlxArray, MlxError> {
    if q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 {
        return Err(MlxError::ShapeMismatch(format!(
            "inkling2_banded_sink_attn: expected 4D q/k/v, got q={:?}, k={:?}, v={:?}",
            q.shape(),
            k.shape(),
            v.shape()
        )));
    }
    let out = primitives::inkling2_banded_sink_attn(q, k, v, rel, sink, scale, window)?;
    record_dispatch(KernelId::Inkling2BandedSinkAttn);
    Ok(out)
}

/// FP32 unbiased sigmoid MoE router Top-K selection and normalized weights.
pub fn inkling2_route_topk(
    logits: &MlxArray,
    bias: &MlxArray,
    top_k: i32,
    route_scale: f32,
) -> Result<(MlxArray, MlxArray), MlxError> {
    if top_k <= 0 {
        return Err(MlxError::InvalidArg(format!(
            "inkling2_route_topk: top_k must be > 0, got {top_k}"
        )));
    }
    let out = primitives::inkling2_route_topk(logits, bias, top_k, route_scale)?;
    record_dispatch(KernelId::Inkling2RouteTopk);
    Ok(out)
}

/// Interleaved or split-half `SiTU(gcap, ucap)` with optional NVFP4 global scale.
pub fn inkling2_situ_interleaved(
    w13_out: &MlxArray,
    global_scale: Option<&MlxArray>,
    expert_inds: Option<&MlxArray>,
    gcap: f32,
    ucap: f32,
    is_interleaved: bool,
) -> Result<MlxArray, MlxError> {
    if w13_out.ndim() < 1 {
        return Err(MlxError::ShapeMismatch(
            "inkling2_situ_interleaved: w13_out must have ndim >= 1".into(),
        ));
    }
    let out = primitives::inkling2_situ_interleaved(
        w13_out,
        global_scale,
        expert_inds,
        gcap,
        ucap,
        is_interleaved,
    )?;
    record_dispatch(KernelId::Inkling2Situ);
    Ok(out)
}

/// Fused Attention-Residuals + unit-RMS + optional output RMSNorm & cast.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_attn_res_fused(
    partial: &MlxArray,
    query: &MlxArray,
    norm_w: Option<&MlxArray>,
    blocks: &[MlxArray],
    scale: f32,
    unit_eps: f32,
    norm_eps: f32,
    out_dtype: Dtype,
    want_f32: bool,
    want_pn: bool,
    skip_partial_norm: bool,
) -> Result<(MlxArray, Option<MlxArray>, Option<MlxArray>), MlxError> {
    if blocks.len() > 6 {
        return Err(MlxError::InvalidArg(format!(
            "inkling2_attn_res_fused: supports at most 6 blocks, got {}",
            blocks.len()
        )));
    }
    let out = primitives::inkling2_attn_res_fused(
        partial,
        query,
        norm_w,
        blocks,
        scale,
        unit_eps,
        norm_eps,
        out_dtype,
        want_f32,
        want_pn,
        skip_partial_norm,
    )?;
    record_dispatch(KernelId::Inkling2AttnRes);
    Ok(out)
}

/// Fused 3-pass BF16 loop controller with RMSNorm & optional F32 mirror.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_loop_mix(
    mixed: &MlxArray,
    messages: &MlxArray,
    down_t_bf16: &MlxArray,
    gf_t_bf16: &MlxArray,
    norm_w: &MlxArray,
    m0: i32,
    n_streams: i32,
    unit_eps: f32,
    norm_eps: f32,
    out_dtype: Dtype,
    want_f32: bool,
) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
    if n_streams <= 0 {
        return Err(MlxError::InvalidArg(format!(
            "inkling2_loop_mix: n_streams must be > 0, got {n_streams}"
        )));
    }
    let out = primitives::inkling2_loop_mix(
        mixed,
        messages,
        down_t_bf16,
        gf_t_bf16,
        norm_w,
        m0,
        n_streams,
        unit_eps,
        norm_eps,
        out_dtype,
        want_f32,
    )?;
    record_dispatch(KernelId::Inkling2LoopMix);
    Ok(out)
}

/// Fused attention output transpose + sigmoid output gate.
pub fn inkling2_output_gate(
    attended: &MlxArray,
    gate: &MlxArray,
) -> Result<MlxArray, MlxError> {
    if attended.ndim() != 4 || gate.ndim() != 3 {
        return Err(MlxError::ShapeMismatch(format!(
            "inkling2_output_gate: expected 4D attended and 3D gate, got {:?}, {:?}",
            attended.shape(),
            gate.shape()
        )));
    }
    let out = primitives::inkling2_output_gate(attended, gate)?;
    record_dispatch(KernelId::Inkling2OutputGate);
    Ok(out)
}

/// Row-exact FP32 MoE router GEMV (`x[N,H] @ w^T[H,E]`).
pub fn inkling2_router_gemv(x_f32: &MlxArray, w_f32: &MlxArray) -> Result<MlxArray, MlxError> {
    if x_f32.ndim() < 2 || w_f32.ndim() != 2 {
        return Err(MlxError::ShapeMismatch(format!(
            "inkling2_router_gemv: expected >=2D x and 2D w, got {:?}, {:?}",
            x_f32.shape(),
            w_f32.shape()
        )));
    }
    let out = primitives::inkling2_router_gemv(x_f32, w_f32)?;
    record_dispatch(KernelId::Inkling2RouterGemv);
    Ok(out)
}

/// Fused MoE weighted sum + optional NVFP4 scale + causal short conv + residual add.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_moe_short_conv(
    z: &MlxArray,
    weights: &MlxArray,
    gscale: Option<&MlxArray>,
    inds: Option<&MlxArray>,
    w: &MlxArray,
    state: &MlxArray,
    residual: &MlxArray,
    b: i32,
    l: i32,
    conv_scale: f32,
) -> Result<(MlxArray, MlxArray), MlxError> {
    if b <= 0 || l <= 0 {
        return Err(MlxError::InvalidArg(format!(
            "inkling2_moe_short_conv: b and l must be > 0, got b={b}, l={l}"
        )));
    }
    let out = primitives::inkling2_moe_short_conv(
        z, weights, gscale, inds, w, state, residual, b, l, conv_scale,
    )?;
    record_dispatch(KernelId::Inkling2MoeShortConv);
    Ok(out)
}

/// Expert-grouped NVFP4 (`bits=4`) / MXFP8 (`bits=8`) MoE GEMV + optional fused SiTU.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_fp_experts(
    x: &MlxArray,
    w_view1: &MlxArray,
    scales_view1: &MlxArray,
    gscale: Option<&MlxArray>,
    rhs: &MlxArray,
    num_experts: i32,
    n_out: i32,
    k_in: i32,
    bits: i32,
    lhs_div: i32,
    fused_situ: bool,
    apply_scale_in_out: bool,
    gcap: f32,
    ucap: f32,
) -> Result<MlxArray, MlxError> {
    if num_experts <= 0 || !matches!(bits, 4 | 8) {
        return Err(MlxError::InvalidArg(format!(
            "inkling2_fp_experts: expected num_experts > 0 and bits in {{4, 8}}, got num_experts={num_experts}, bits={bits}"
        )));
    }
    let out = primitives::inkling2_fp_experts(
        x,
        w_view1,
        scales_view1,
        gscale,
        rhs,
        num_experts,
        n_out,
        k_in,
        bits,
        lhs_div,
        fused_situ,
        apply_scale_in_out,
        gcap,
        ucap,
    )?;
    record_dispatch(KernelId::Inkling2FpExperts);
    Ok(out)
}
