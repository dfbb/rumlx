//! Lightning MTP multi-request shared verification coordinator and optional
//! [`VerifyTree`] non-contiguous path commit (`Review Focus #3`).
//!
//! Aligned with `3rd/omlx/omlx/patches/mlx_lm_mtp/batch_generator.py`:
//! - Multiple concurrent requests share ONE target verification pass across all heavy
//!   linear projections, HC streams, 256-expert MoE, and `lm_head`, while every UID
//!   retains an independent `QsaIndexer`, KV cache, `DeltaNetCache`, `PleCache`,
//!   accepted length, and rollback state.
//! - Arms Task 2 [`QmmDispatchMode::VerifyFast`] (or [`QmmDispatchMode::VerifyRowExact`]
//!   for bit-exact greedy/regression verification) during the verification window.
//! - Enforces rotating sliding-window cache safety ([`max_speculative_batch_size`]):
//!   models with shared rotating caches lacking independent logical ring pointers are
//!   clamped to `B = 1` during speculation.
//! - Consumes Task 3 [`VerifyTree`] and exposes standalone [`commit_accepted_path`]
//!   for non-contiguous tree paths (e.g. `[0, 1, 5, 11]`) with exact QSA/GDN/PLE parity.

use rumlx_core::TraceRegistry;
use rumlx_mlx::{MlxArray, MlxError, QmmDispatchMode, VerifyTree};

use crate::qwen4::model::{ForwardOutput, Qwen4Cache, Qwen4Model};

/// Commits an accepted (possibly non-contiguous) root-to-node path `accepted_rows`
/// (e.g. `[0, 1, 5, 11]`) into `cache` after a [`VerifyTree`] forward pass.
///
/// Compacts every layer in `cache` to exact single-step parity with zero sibling pollution:
/// - **QSA**: gathers accepted KV rows and re-compresses ONLY accepted keys into
///   `compress_ratio = 4` `QsaIndexer` blocks.
/// - **GDN**: gathers accepted `(k, v, decay, beta)` & raw `qkv`, replays delta-rule
///   recurrence from pre-verify `base_state`, and compacts `conv_state` (len 3).
/// - **PLE**: gathers accepted token history & `normed` conv inputs, compacting
///   `token_history`, `gpu_token_history`, and `dilation = 3` `conv_state` (len 9).
pub fn commit_accepted_path(
    cache: &mut Qwen4Cache,
    accepted_rows: &[usize],
) -> Result<(), MlxError> {
    cache.commit_accepted_path(accepted_rows)
}

/// Enforces the rotating sliding-window cache safety contract for speculative decoding:
/// - Models with a rotating sliding-window KV cache that do NOT maintain independent
///   per-request logical ring pointers are clamped to `B = 1` during speculative decode
///   to prevent misaligned ring truncation across heterogeneous acceptance lengths.
/// - Models with independent per-request logical ring pointers (or non-rotating caches)
///   may run full continuous speculative batches up to `requested`.
pub const fn max_speculative_batch_size(
    has_rotating_window_cache: bool,
    has_independent_ring_pointers: bool,
    requested: usize,
) -> usize {
    let req = if requested == 0 { 1 } else { requested };
    if has_rotating_window_cache && !has_independent_ring_pointers {
        1
    } else {
        req
    }
}

/// One request participating in a Lightning MTP shared verification batch.
pub struct LightningMtpVerifyRequest<'a> {
    pub uid: u64,
    pub tokens: &'a [u32],
    pub cache: &'a mut Qwen4Cache,
}

/// Per-request outputs from [`LightningMtpCoordinator::verify_shared_batch`].
#[derive(Debug, Clone)]
pub struct LightningMtpVerifyOutput {
    /// Per-request logits `[1, W_b, vocab_size]` aligned with input `requests`.
    pub per_request_logits: Vec<MlxArray>,
    /// Per-request HC hidden states `[1, W_b, hc_count * hidden_size]` for MTP head replay.
    pub per_request_hc_hidden: Vec<MlxArray>,
    /// Optional routed expert indices recorded when tracing is enabled.
    pub expert_indices: Vec<(usize, MlxArray)>,
}

/// Stateless coordinator for Lightning MTP multi-request shared verification,
/// independent per-UID rollback, and optional [`VerifyTree`] verification.
pub struct LightningMtpCoordinator;

impl LightningMtpCoordinator {
    /// Executes ONE shared verification forward across `requests` (`B >= 1`), sharing all
    /// linear projections, HC streams, MoE experts, and `lm_head` while keeping every UID's
    /// `QsaIndexer`, KV cache, `DeltaNetCache`, and `PleCache` strictly independent.
    pub fn verify_shared_batch(
        model: &Qwen4Model,
        requests: &mut [LightningMtpVerifyRequest<'_>],
        dispatch_mode: QmmDispatchMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<LightningMtpVerifyOutput, MlxError> {
        let windows: Vec<&[u32]> = requests.iter().map(|r| r.tokens).collect();
        let mut caches: Vec<&mut Qwen4Cache> =
            requests.iter_mut().map(|r| &mut *r.cache).collect();
        let (per_request_logits, per_request_hc_hidden, expert_indices) =
            model.forward_verify_batch_shared(&windows, &mut caches, dispatch_mode, trace)?;
        Ok(LightningMtpVerifyOutput {
            per_request_logits,
            per_request_hc_hidden,
            expert_indices,
        })
    }

    /// Independently rolls back one UID's backbone cache (`QsaIndexer`, KV, `DeltaNetCache`,
    /// `PleCache`) after accepting `accepted` out of `num_drafts` drafted tokens.
    pub fn rollback_request(
        model: &Qwen4Model,
        cache: &mut Qwen4Cache,
        accepted: usize,
        num_drafts: usize,
    ) -> Result<(), MlxError> {
        model.rollback_backbone_cache(cache, accepted, num_drafts)
    }

    /// Runs a [`VerifyTree`] forward pass followed by [`commit_accepted_path`] for callers
    /// opting into tree verification (`LlmEffectiveParams::tree_verify_enabled`).
    pub fn verify_tree_and_commit(
        model: &Qwen4Model,
        token_ids: &[u32],
        cache: &mut Qwen4Cache,
        tree: &VerifyTree,
        accepted_rows: &[usize],
        trace: Option<&TraceRegistry>,
    ) -> Result<ForwardOutput, MlxError> {
        let out = model.forward_tokens_with_verify_tree(token_ids, cache, tree, trace)?;
        commit_accepted_path(cache, accepted_rows)?;
        Ok(out)
    }
}
