//! Validated, telemetry-instrumented Gemma 4 custom Metal kernels (Tier 2).

use crate::array::MlxArray;
use crate::error::MlxError;
use crate::primitives;
use crate::telemetry::{KernelId, record_dispatch};

/// Fused MoE router Top-K + softmax over kept logits + `per_expert_scale` product.
pub fn gemma4_moe_router_topk(
    scores: &MlxArray,
    expert_scale: &MlxArray,
    top_k: usize,
) -> Result<(MlxArray, MlxArray), MlxError> {
    if top_k == 0 {
        return Err(MlxError::InvalidArg(
            "gemma4_moe_router_topk: top_k must be > 0".into(),
        ));
    }
    if scores.ndim() < 1 || expert_scale.ndim() != 1 {
        return Err(MlxError::ShapeMismatch(format!(
            "gemma4_moe_router_topk: invalid shapes scores={:?}, expert_scale={:?}",
            scores.shape(),
            expert_scale.shape()
        )));
    }
    let out = primitives::gemma4_moe_router_topk(scores, expert_scale, top_k)?;
    record_dispatch(KernelId::Gemma4MoeRouterTopk);
    Ok(out)
}

/// Fused MoE weighted expert combine `(weights[..., None] * routed).sum(-2)`.
pub fn gemma4_moe_combine(routed: &MlxArray, weights: &MlxArray) -> Result<MlxArray, MlxError> {
    if routed.ndim() < 2 || weights.ndim() < 1 {
        return Err(MlxError::ShapeMismatch(format!(
            "gemma4_moe_combine: invalid shapes routed={:?}, weights={:?}",
            routed.shape(),
            weights.shape()
        )));
    }
    let out = primitives::gemma4_moe_combine(routed, weights)?;
    record_dispatch(KernelId::Gemma4MoeCombine);
    Ok(out)
}

/// Fused logit softcap `tanh(x / softcap) * softcap`.
pub fn gemma4_logit_softcap(x: &MlxArray, softcap: f32) -> Result<MlxArray, MlxError> {
    if !softcap.is_finite() || softcap <= 0.0 {
        return Err(MlxError::InvalidArg(format!(
            "gemma4_logit_softcap: softcap must be finite and > 0, got {softcap}"
        )));
    }
    let out = primitives::gemma4_logit_softcap(x, softcap)?;
    record_dispatch(KernelId::Gemma4LogitSoftcap);
    Ok(out)
}

/// Fused GeGLU `gelu_approx(gate) * up`.
pub fn gemma4_geglu(gate: &MlxArray, up: &MlxArray) -> Result<MlxArray, MlxError> {
    if gate.shape() != up.shape() {
        return Err(MlxError::ShapeMismatch(format!(
            "gemma4_geglu: gate shape {:?} != up shape {:?}",
            gate.shape(),
            up.shape()
        )));
    }
    let out = primitives::gemma4_geglu(gate, up)?;
    record_dispatch(KernelId::Gemma4Geglu);
    Ok(out)
}
