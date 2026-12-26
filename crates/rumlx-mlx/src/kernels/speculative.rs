//! Speculative decoding custom Metal kernels (DFlash2 selection & zero-copy block attention).

use crate::array::MlxArray;
use crate::error::MlxError;
use crate::primitives;
use crate::telemetry::{KernelId, record_dispatch};

/// Single-launch fused DFlash2 left-to-right `CandidateSelector` (`rumlx_mlx_base.metallib`).
///
/// Returns `(tokens [B, P] i32, logq [B, P, C] f32, conf [B, P] f32)`.
#[allow(clippy::too_many_arguments)]
pub fn dflash2_select(
    cand: &MlxArray,
    unary: &MlxArray,
    proj: &MlxArray,
    anchors: &MlxArray,
    pcb: &MlxArray,
    scb: &MlxArray,
    row_params: &MlxArray,
    uniforms: &MlxArray,
) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
    let out = primitives::dflash2_select_prim(
        cand, unary, proj, anchors, pcb, scb, row_params, uniforms,
    )?;
    record_dispatch(KernelId::DFlashSelectFused);
    Ok(out)
}

/// Zero-copy in-place ring-cache DFlash2 `block_attention` (`rumlx_mlx_base.metallib`).
#[allow(clippy::too_many_arguments)]
pub fn dflash_block_attention(
    q: &MlxArray,
    ring_k: &MlxArray,
    ring_v: &MlxArray,
    block_k: &MlxArray,
    block_v: &MlxArray,
    mask: &MlxArray,
    scale: f32,
) -> Result<MlxArray, MlxError> {
    let out =
        primitives::dflash_block_attention_prim(q, ring_k, ring_v, block_k, block_v, mask, scale)?;
    record_dispatch(KernelId::DFlashBlockAttn);
    Ok(out)
}
