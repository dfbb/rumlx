//! Top-k / Top-p nucleus sampling and Repetition-Aware Sampling (RAS)
//! aligned with `3rd/mlx-audio/mlx_audio/tts/models/fish_drama3/drama3.py`.

use rumlx_mlx::{Dtype, MlxArray, MlxError, ops};

use crate::config::{MIN_TEMPERATURE, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P};

/// Samples one token ID per batch row from `logits: [B, V]` -> `[B]` (Int32).
///
/// Exact semantics from `drama3.py:sample_top_k_top_p`:
/// - Temperature is applied before top-p in Float32, shifted by row max for stability.
/// - Cumulative probability runs over the full vocabulary (`logsumexp(x)`).
/// - `top_k: None` or `Some(0)` keeps all vocabulary entries.
/// - `keep_crossing = true` uses exclusive cumsum so the token crossing `top_p` stays
///   reachable (used by main-token draws so EOS stays reachable).
/// - Rank 0 is always retained even if its probability alone exceeds `top_p`.
pub fn sample_top_k_top_p(
    logits: &MlxArray,
    temperature: f32,
    top_k: Option<usize>,
    top_p: f32,
    keep_crossing: bool,
) -> Result<MlxArray, MlxError> {
    let shape = logits.shape();
    if shape.len() != 2 {
        return Err(MlxError::ShapeMismatch(format!(
            "sample_top_k_top_p expects 2D [B, V] logits, got {shape:?}"
        )));
    }
    let batch = shape[0];
    let vocab = shape[1];
    let inv_temp = 1.0 / temperature.max(MIN_TEMPERATURE);

    let x_scaled = logits
        .astype(Dtype::Float32)?
        .mul(&MlxArray::from_f32(inv_temp))?;
    let row_max = ops::max_axis(&x_scaled, -1, true)?;
    let x = x_scaled.sub(&row_max)?;

    let k = match top_k {
        None | Some(0) => vocab,
        Some(tk) => (tk as i32).min(vocab).max(1),
    };

    let (ids, values) = if k < vocab {
        let neg_x = x.neg()?;
        let part = ops::argpartition_axis(&neg_x, k - 1, -1)?;
        let top_ids = part.slice_axis(-1, 0, k)?;
        let top_vals = ops::take_along_axis(&x, &top_ids, -1)?;
        (top_ids, top_vals)
    } else {
        let arange = MlxArray::arange(0.0, vocab as f64, 1.0, Dtype::Int32)?.reshape(&[1, vocab])?;
        let all_ids = ops::broadcast_to(&arange, &[batch, vocab])?;
        (all_ids, x.clone())
    };

    let order = ops::argsort_axis(&values.neg()?, -1)?;
    let sorted_values = ops::take_along_axis(&values, &order, -1)?;
    let sorted_ids = ops::take_along_axis(&ids, &order, -1)?;

    let lse = ops::logsumexp_axis(&x, -1, true)?;
    let probs = sorted_values.sub(&lse)?.exp()?;
    let passed = ops::cumsum(&probs, -1, false, !keep_crossing)?;

    let ranks = MlxArray::arange(0.0, k as f64, 1.0, Dtype::Int32)?.reshape(&[1, k])?;
    let rank_gt_0 = ops::greater(&ranks, &MlxArray::from_i32(0))?;
    let over_p = ops::greater(&passed, &MlxArray::from_f32(top_p))?;
    let dropped = ops::logical_and(&over_p, &rank_gt_0)?;

    let neg_inf = MlxArray::full(&sorted_values.shape(), f32::NEG_INFINITY, Dtype::Float32)?;
    let masked_logits = ops::where_cond(&dropped, &neg_inf, &sorted_values)?;
    let choice = ops::random_categorical(&masked_logits, -1, None)?; // [B]
    let chosen_id = ops::take_along_axis(&sorted_ids, &choice.expand_dims(-1)?, -1)?
        .squeeze_axis(-1)?
        .astype(Dtype::Int32)?;
    Ok(chosen_id)
}

/// Samples the main token (`[B]` Int32) with Repetition-Aware Sampling (RAS).
///
/// If the primary draw is a semantic token that already appears in `history`
/// (the last `RAS_WINDOW = 16` main tokens), it is replaced by a secondary draw
/// at `(RAS_TEMPERATURE=1.0, RAS_TOP_K=30, RAS_TOP_P=0.95)`.
#[allow(clippy::too_many_arguments)]
pub fn sample_main_token_ras(
    logits: &MlxArray,
    candidate_ids: &MlxArray,
    history: &MlxArray,
    semantic_begin: i32,
    semantic_end: i32,
    temperature: f32,
    top_k: Option<usize>,
    top_p: f32,
) -> Result<MlxArray, MlxError> {
    let first_idx = sample_top_k_top_p(logits, temperature, top_k, top_p, true)?;
    let first = ops::take_axis(candidate_ids, &first_idx, 0)?.astype(Dtype::Int32)?;

    let retry_idx = sample_top_k_top_p(logits, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P, true)?;
    let retry = ops::take_axis(candidate_ids, &retry_idx, 0)?.astype(Dtype::Int32)?;

    // history: [W], first: [B] -> compare [1, W] == [B, 1] -> reduce any over axis -1 -> [B]
    let matches = ops::equal(&history.expand_dims(0)?, &first.expand_dims(1)?)?;
    let match_counts = matches.astype(Dtype::Int32)?.sum_axis(-1, false)?;
    let repeated = ops::greater(&match_counts, &MlxArray::from_i32(0))?;

    let is_ge = ops::greater_equal(&first, &MlxArray::from_i32(semantic_begin))?;
    let is_le = ops::less_equal(&first, &MlxArray::from_i32(semantic_end))?;
    let is_semantic = ops::logical_and(&is_ge, &is_le)?;

    let should_retry = ops::logical_and(&repeated, &is_semantic)?;
    ops::where_cond(&should_retry, &retry, &first)
}
