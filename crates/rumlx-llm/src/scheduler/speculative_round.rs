//! Self-contained per-request speculative decoding state machine (`SpeculativeRound`).
//!
//! Unifies all four single-request decode modes (`Standard`, `Qwen4Mtp`, `Qwen4DFlash`,
//! and `GenericSpeculative`) behind one narrow interface with zero dependencies on
//! `LlmEngine`, tokenizers, SSE channels, or `WorkerServerState`.
//!
//! Also hosts:
//! - [`Qwen4SpeculativeWindow`] and [`PendingMtpCatchup`] (relocated from `crate::cache`)
//! - [`SpeculativeRound::step_mtp_cohort_with`] for transactional multi-request cohort
//!   transitions in sibling [`super::cohort_mtp`] with automatic `cc_synced_len` catch-up.

use std::time::Instant;

use rumlx_core::TraceRegistry;
use rumlx_mlx::telemetry::{QmmDispatchMode, current_qmm_dispatch_mode, with_qmm_dispatch_mode};
use rumlx_mlx::{Dtype, MlxArray, MlxError, MoeLayer, async_eval, eval_with_retry, ops};

use crate::qwen4::dflash::DFlashConfidenceSizer;
use crate::qwen4::model::{ForwardOutput, LogitsMode, Qwen4Cache, Qwen4Model};
use crate::qwen4::mtp::{MtpStep0Snapshot, Qwen4MtpModule};
use crate::qwen4::qsa::QsaCache;
use crate::speculative::{
    COARSE_HEAD_DEFAULT_TOPK, CoarseDraftHead, ContextCopy, DFlashTurboDraft, DFlashTurboSession,
    MAX_COPY,
};
use crate::traits::{
    GenericDraftDensity, HiddenTapKind, LlmCache, LlmModel, SpeculativeDraftState,
};

use super::control::DepthController;
use super::sampling::{
    DraftDensityGpu, GpuKeyGen, LosslessGpuVerifier, SamplingParams, concat_gpu_history,
    gpu_sample_1tok_for_mtp, gpu_sample_from_logits, history_slice_to_gpu,
    normalize_draft_row_2d, normalize_topk_density_step,
};

/// Downcasts a uniform `&dyn LlmCache` to `&Qwen4Cache` strictly inside Qwen4-private
/// speculative/cohort modules.
pub(super) fn qwen4_cache(cache: &dyn LlmCache) -> Result<&Qwen4Cache, MlxError> {
    cache.as_any().downcast_ref::<Qwen4Cache>().ok_or_else(|| {
        MlxError::InvalidArg("expected Qwen4Cache for Qwen4 specialized path".into())
    })
}

/// Downcasts a uniform `&mut dyn LlmCache` to `&mut Qwen4Cache` strictly inside Qwen4-private
/// speculative/cohort modules.
pub(super) fn qwen4_cache_mut(cache: &mut dyn LlmCache) -> Result<&mut Qwen4Cache, MlxError> {
    cache
        .as_any_mut()
        .downcast_mut::<Qwen4Cache>()
        .ok_or_else(|| {
            MlxError::InvalidArg("expected Qwen4Cache for Qwen4 specialized path".into())
        })
}

// ============================================================================
// 1. Relocated Qwen4 MTP Speculative Verification Window & Lazy Catchup
// ============================================================================

/// Transactional MTP speculative verification & zero-drift rollback coordinator
/// (Review Focus #3, Spec §6.1, P0-7).
#[derive(Debug, Clone)]
pub struct Qwen4SpeculativeWindow {
    pub num_drafts: usize,
    pub draft_tokens: Vec<u32>,
    pub mtp_step0_snap: MtpStep0Snapshot,
}

impl Qwen4SpeculativeWindow {
    /// Runs target model verification on `[last_tok, d_0..d_{K-1}]` with
    /// `capture_verify = true` so all 30 DeltaNet (`forward_verify_deferred`), 10 QSA
    /// Indexer, and Layer-1 PLE speculative snapshots are recorded atomically.
    pub fn verify_target(
        &self,
        model: &Qwen4Model,
        cache: &mut Qwen4Cache,
        last_tok: u32,
        trace: Option<&TraceRegistry>,
    ) -> Result<ForwardOutput, MlxError> {
        let mut verify_ids = Vec::with_capacity(self.num_drafts + 1);
        verify_ids.push(last_tok);
        verify_ids.extend_from_slice(&self.draft_tokens);
        model.forward_tokens(&verify_ids, cache, true, trace)
    }

    /// Commits `accepted in 0..=num_drafts` draft tokens and rolls back all 5 state groups,
    /// returning `(next_last_hc_hidden, optional_mtp_replay_topk_indices)`.
    #[allow(clippy::too_many_arguments)]
    pub fn rollback_and_resync(
        &self,
        model: &Qwen4Model,
        cache: &mut Qwen4Cache,
        mtp: &Qwen4MtpModule,
        mtp_cache: &mut [QsaCache],
        verify_out: &ForwardOutput,
        accepted: usize,
        trace: Option<&TraceRegistry>,
    ) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
        if accepted > self.num_drafts {
            return Err(MlxError::InvalidArg(format!(
                "Qwen4SpeculativeWindow accepted ({accepted}) > num_drafts ({})",
                self.num_drafts
            )));
        }

        // States 1-4: Backbone 10 Full-Attn KV + 10 QSA Indexers + 30 DeltaNets + Layer-1 PLE
        model.rollback_backbone_cache(cache, accepted, self.num_drafts)?;

        // State 5a: Roll back MTP KV + QSA Indexer to exact `mtp_offset_before + 1`
        self.mtp_step0_snap.rollback_mtp_cache(mtp_cache);

        // State 5b: If accepted > 0, single-batch replay exact target `hc_hidden[:, 0..accepted]`
        // paired with `embed(draft_tokens[0..accepted])` so MTP KV has zero drift from target!
        let mut replay_topk = None;
        if accepted > 0 {
            let acc_i32 = accepted as i32;
            let sync_h = verify_out.hc_hidden.slice_axis(1, 0, acc_i32)?;
            let sync_ids_i32: Vec<i32> = self.draft_tokens[..accepted]
                .iter()
                .map(|&t| t as i32)
                .collect();
            let sync_toks = MlxArray::from_slice_i32(&sync_ids_i32, &[1, acc_i32])?;
            let sync_emb = model.embed_tokens(&sync_toks)?;
            let mut run_replay = || {
                mtp.forward(
                    &sync_h,
                    &sync_emb,
                    mtp_cache,
                    cache.mrope_position_delta,
                    trace,
                    model.graph_ids.mtp,
                )
            };
            let (_, _, topk_opt) = if accepted >= 2
                && current_qmm_dispatch_mode() == QmmDispatchMode::Normal
            {
                with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, run_replay)?
            } else {
                run_replay()?
            };
            replay_topk = topk_opt;
        }

        let next_idx = accepted as i32;
        let next_hc_hidden = verify_out.hc_hidden.slice_axis(1, next_idx, next_idx + 1)?;
        Ok((next_hc_hidden, replay_topk))
    }

    /// **P0-7 Fused Replay + Step-0 Draft (`LastTokenOnly`)**:
    ///
    /// Rolls back all 5 state groups for `accepted in 0..=num_drafts` AND merges replay of
    /// `0..accepted` with next round's step-0 draft (`accepted`) into ONE `mtp.forward_with_last_only`
    /// call. Returns `(step0_logits, step0_hc_out, next_step0_snap, next_last_hc_hidden, opt_topk)`.
    #[allow(clippy::too_many_arguments)]
    pub fn rollback_and_fused_step0_draft(
        &self,
        model: &Qwen4Model,
        cache: &mut Qwen4Cache,
        mtp: &Qwen4MtpModule,
        mtp_cache: &mut [QsaCache],
        verify_out: &ForwardOutput,
        accepted: usize,
        next_last_tok: u32,
        trace: Option<&TraceRegistry>,
    ) -> Result<(MlxArray, MlxArray, MtpStep0Snapshot, MlxArray, Option<MlxArray>), MlxError> {
        if accepted > self.num_drafts {
            return Err(MlxError::InvalidArg(format!(
                "Qwen4SpeculativeWindow accepted ({accepted}) > num_drafts ({})",
                self.num_drafts
            )));
        }

        model.rollback_backbone_cache(cache, accepted, self.num_drafts)?;
        self.mtp_step0_snap.rollback_mtp_cache(mtp_cache);

        let total_len = (accepted + 1) as i32;
        let fused_h = verify_out.hc_hidden.slice_axis(1, 0, total_len)?;
        let mut fused_ids = Vec::with_capacity(accepted + 1);
        for &tok in &self.draft_tokens[..accepted] {
            fused_ids.push(tok as i32);
        }
        fused_ids.push(next_last_tok as i32);
        let fused_toks = MlxArray::from_slice_i32(&fused_ids, &[1, total_len])?;
        let fused_emb = model.embed_tokens(&fused_toks)?;

        let mut run_fused = || -> Result<(MlxArray, MlxArray, Option<MlxArray>), MlxError> {
            let (step0_mixed, step0_hc_out, topk_opt) = mtp.forward_with_last_only(
                &fused_h,
                &fused_emb,
                mtp_cache,
                cache.mrope_position_delta,
                true,
                trace,
                model.graph_ids.mtp,
            )?;
            let step0_logits = model.apply_lm_head(&step0_mixed)?;
            Ok((step0_logits, step0_hc_out, topk_opt))
        };
        let (step0_logits, step0_hc_out, topk_opt) = if total_len >= 2
            && current_qmm_dispatch_mode() == QmmDispatchMode::Normal
        {
            with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, run_fused)?
        } else {
            run_fused()?
        };
        let next_step0_snap = MtpStep0Snapshot::capture(mtp_cache);
        let next_idx = accepted as i32;
        let next_hc_hidden = verify_out.hc_hidden.slice_axis(1, next_idx, next_idx + 1)?;
        Ok((
            step0_logits,
            step0_hc_out,
            next_step0_snap,
            next_hc_hidden,
            topk_opt,
        ))
    }

    /// Same as [`Self::rollback_and_fused_step0_draft`], returning pre-`lm_head` `step0_mixed`
    /// so [`crate::speculative::CoarseDraftHead`] can screen + rescore Top-64 without running
    /// the full `lm_head` projection on step 0.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn rollback_and_fused_step0_hidden(
        &self,
        model: &Qwen4Model,
        cache: &mut Qwen4Cache,
        mtp: &Qwen4MtpModule,
        mtp_cache: &mut [QsaCache],
        verify_out: &ForwardOutput,
        accepted: usize,
        next_last_tok: u32,
        trace: Option<&TraceRegistry>,
    ) -> Result<(MlxArray, MlxArray, MtpStep0Snapshot, MlxArray, Option<MlxArray>), MlxError> {
        if accepted > self.num_drafts {
            return Err(MlxError::InvalidArg(format!(
                "Qwen4SpeculativeWindow accepted ({accepted}) > num_drafts ({})",
                self.num_drafts
            )));
        }

        model.rollback_backbone_cache(cache, accepted, self.num_drafts)?;
        self.mtp_step0_snap.rollback_mtp_cache(mtp_cache);

        let total_len = (accepted + 1) as i32;
        let fused_h = verify_out.hc_hidden.slice_axis(1, 0, total_len)?;
        let mut fused_ids = Vec::with_capacity(accepted + 1);
        for &tok in &self.draft_tokens[..accepted] {
            fused_ids.push(tok as i32);
        }
        fused_ids.push(next_last_tok as i32);
        let fused_toks = MlxArray::from_slice_i32(&fused_ids, &[1, total_len])?;
        let fused_emb = model.embed_tokens(&fused_toks)?;

        let mut run_fused = || {
            mtp.forward_with_last_only(
                &fused_h,
                &fused_emb,
                mtp_cache,
                cache.mrope_position_delta,
                true,
                trace,
                model.graph_ids.mtp,
            )
        };
        let (step0_mixed, step0_hc_out, topk_opt) = if total_len >= 2
            && current_qmm_dispatch_mode() == QmmDispatchMode::Normal
        {
            with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, run_fused)?
        } else {
            run_fused()?
        };
        let next_step0_snap = MtpStep0Snapshot::capture(mtp_cache);
        let next_idx = accepted as i32;
        let next_hc_hidden = verify_out.hc_hidden.slice_axis(1, next_idx, next_idx + 1)?;
        Ok((
            step0_mixed,
            step0_hc_out,
            next_step0_snap,
            next_hc_hidden,
            topk_opt,
        ))
    }
}

/// Optional queue of unsynced `(hc_hidden, tok_id)` pairs produced by non-MTP drafters
/// such as 3-gram `ContextCopy` so the MTP cache can lazily catch up in one batched forward
/// before the next MTP draft cycle (P1-7).
#[derive(Debug, Default, Clone)]
pub struct PendingMtpCatchup {
    pub hidden_states: Vec<MlxArray>,
    pub token_ids: Vec<i32>,
}

impl PendingMtpCatchup {
    pub fn is_empty(&self) -> bool {
        self.token_ids.is_empty()
    }

    pub fn push(&mut self, hc_hidden_1tok: MlxArray, token_id: u32) {
        self.hidden_states.push(hc_hidden_1tok);
        self.token_ids.push(token_id as i32);
    }

    pub fn clear(&mut self) {
        self.hidden_states.clear();
        self.token_ids.clear();
    }

    /// Replays all queued `(hc_hidden, token_id)` pairs into `mtp_cache` in ONE batched forward.
    pub fn flush_into_mtp(
        &mut self,
        model: &Qwen4Model,
        mtp: &Qwen4MtpModule,
        mtp_cache: &mut [QsaCache],
        mrope_position_delta: i32,
        trace: Option<&TraceRegistry>,
    ) -> Result<(), MlxError> {
        if self.token_ids.is_empty() {
            return Ok(());
        }
        let h_refs: Vec<&MlxArray> = self.hidden_states.iter().collect();
        let h_cat = if h_refs.len() == 1 {
            h_refs[0].clone()
        } else {
            ops::concatenate(&h_refs, 1)?
        };
        let len = self.token_ids.len() as i32;
        let toks = MlxArray::from_slice_i32(&self.token_ids, &[1, len])?;
        let emb = model.embed_tokens(&toks)?;
        let mut run_flush = || {
            mtp.forward_with_last_only(
                &h_cat,
                &emb,
                mtp_cache,
                mrope_position_delta,
                true,
                trace,
                model.graph_ids.mtp,
            )
        };
        let _ = if len >= 2 && current_qmm_dispatch_mode() == QmmDispatchMode::Normal {
            with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, run_flush)?
        } else {
            run_flush()?
        };
        self.clear();
        Ok(())
    }
}

// ============================================================================
// 2. Shared Low-Level Helpers
// ============================================================================

#[inline]
pub(super) fn context_copy_active_for_model(
    model_supports_cc: bool,
    override_param: Option<bool>,
) -> bool {
    model_supports_cc && override_param.unwrap_or(true)
}

pub(super) fn eval_and_record_experts(
    primary: &[&MlxArray],
    expert_indices: &[(usize, MlxArray)],
    trace: &TraceRegistry,
) -> Result<(), MlxError> {
    if !trace.expert_tracing_enabled() || expert_indices.is_empty() {
        return eval_with_retry(primary, 2);
    }
    let mut all: Vec<&MlxArray> = Vec::with_capacity(primary.len() + expert_indices.len());
    all.extend_from_slice(primary);
    for (_, idx_arr) in expert_indices {
        all.push(idx_arr);
    }
    eval_with_retry(&all, 2)?;
    for (node_id, idx_arr) in expert_indices {
        MoeLayer::record_post_eval_experts(trace, *node_id, idx_arr)?;
    }
    Ok(())
}

/// Pre-launched GPU-resident MTP draft chain (P0-7) overlapped with previous round's SSE emit.
pub(super) struct PendingMtpDraft {
    pub(super) draft_tok_arrs: Vec<MlxArray>,
    pub(super) draft_toks_cat: MlxArray,
    pub(super) draft_densities: Vec<DraftDensityGpu>,
    pub(super) step0_snap: MtpStep0Snapshot,
    pub(super) draft_k: usize,
    pub(super) expert_indices: Vec<(usize, MlxArray)>,
}

/// Output of preparing one UID's draft inside an MTP cohort step.
pub(super) struct PreparedCohortDraft {
    pub(super) draft_tok_arrs: Vec<MlxArray>,
    pub(super) draft_toks_cat: MlxArray,
    pub(super) draft_densities: Vec<DraftDensityGpu>,
    pub(super) step0_snap: MtpStep0Snapshot,
    pub(super) expert_indices: Vec<(usize, MlxArray)>,
}

/// Post-emit DFlash2 adopt/discard state preserving `async_eval` overlap across SSE emission.
struct PendingDFlashPostEmit {
    draft_k: usize,
    accepted: usize,
    used_confs: Option<Vec<f32>>,
    verify_target_hiddens: Option<MlxArray>,
}

// ============================================================================
// 3. Narrow Public-to-Scheduler Interface (`SpeculativeRound`)
// ============================================================================

/// Inputs borrowed for a single speculative or standard decode round (zero `LlmEngine` coupling).
pub(super) struct RoundStepContext<'a> {
    pub model: &'a dyn LlmModel,
    pub cache: &'a mut dyn LlmCache,
    pub last_tok: &'a mut u32,
    pub generated_ids: &'a [u32],
    pub stop_ids: &'a [u32],
    pub effective_max_tokens: usize,
    pub max_context: usize,
    pub sampling: &'a SamplingParams,
    pub context_copy_enabled: Option<bool>,
    pub verify_dispatch_mode: QmmDispatchMode,
    pub coarse_draft_head: Option<&'a CoarseDraftHead>,
    pub context_copy: &'a mut ContextCopy,
    pub pending_context_copy: &'a mut Option<Vec<u32>>,
    pub decode_round: &'a mut u64,
    pub key_gen: &'a mut GpuKeyGen,
    pub trace: &'a TraceRegistry,
    pub allow_async_prefetch: bool,
    pub is_cancelled: bool,
}

/// Result returned by [`SpeculativeRound::step`].
#[derive(Debug, Clone)]
pub(crate) struct RoundOutcome {
    pub emitted_tokens: Vec<u32>,
    pub spec_proposed: usize,
    pub spec_accepted: usize,
    pub context_copy_warm_hit: bool,
    pub already_pushed_to_cc: bool,
    pub finish_reason: Option<&'static str>,
}

enum SpeculativeRoundInner {
    Standard {
        pending_tok: Option<(MlxArray, Vec<(usize, MlxArray)>)>,
    },
    Mtp {
        mtp_cache: Vec<QsaCache>,
        last_hc: MlxArray,
        depth_ctrl: DepthController,
        pending_draft: Option<PendingMtpDraft>,
        pending_catchup: PendingMtpCatchup,
    },
    DFlash {
        turbo: Box<DFlashTurboSession>,
        pending_target_hiddens: Option<MlxArray>,
        pending_draft: Option<DFlashTurboDraft>,
        sizer: DFlashConfidenceSizer,
        pending_post_emit: Option<PendingDFlashPostEmit>,
    },
    GenericSpeculative {
        state: Box<dyn SpeculativeDraftState>,
        max_drafts: usize,
        depth_ctrl: DepthController,
    },
}

/// Unified per-request decode state machine absorbing `Standard`, `Qwen4Mtp`, `Qwen4DFlash`,
/// and `GenericSpeculative` modes while tracking `ContextCopy` synchronization (`cc_synced_len`).
pub(crate) struct SpeculativeRound {
    inner: SpeculativeRoundInner,
    cc_synced_len: usize,
    deferred_cc_probe: bool,
}

/// Scoped transactional handle passed to [`SpeculativeRound::step_mtp_cohort_with`].
pub(crate) struct MtpCohortView<'a> {
    mtp_cache: &'a mut Vec<QsaCache>,
    last_hc: &'a mut MlxArray,
    pending_draft: &'a mut Option<PendingMtpDraft>,
    pending_catchup: &'a mut PendingMtpCatchup,
}

impl<'a> MtpCohortView<'a> {
    /// Commits a W=1 cohort warmup/standard step: rolls back any pre-launched draft to
    /// `offset_after_step0` without double-queueing the anchor, or queues `(last_hc, anchor_tok)`.
    pub(crate) fn commit_standard_step(&mut self, next_hc: MlxArray, anchor_tok: u32) {
        if let Some(pd) = self.pending_draft.take() {
            pd.step0_snap.rollback_mtp_cache(self.mtp_cache);
        } else {
            self.pending_catchup
                .push(self.last_hc.clone(), anchor_tok);
        }
        *self.last_hc = next_hc;
    }

    /// Discards any pre-launched draft (for `ContextCopy` hits or `req_k == 0`), rolling back
    /// `mtp_cache` to `offset_after_step0`. Returns `true` when the anchor is already in `mtp_cache`.
    pub(crate) fn prepare_discard_pending_draft(&mut self) -> bool {
        if let Some(pd) = self.pending_draft.take() {
            pd.step0_snap.rollback_mtp_cache(self.mtp_cache);
            true
        } else {
            false
        }
    }

    /// Consumes (and if needed truncates) a pre-launched `PendingMtpDraft`, or flushes lazy
    /// `PendingMtpCatchup` and builds a fresh GPU-resident MTP draft chain of length `req_k`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_or_build_draft(
        &mut self,
        model: &Qwen4Model,
        mtp: &Qwen4MtpModule,
        cache: &Qwen4Cache,
        req_k: usize,
        anchor_tok: u32,
        history: &[u32],
        sampling: &SamplingParams,
        key_gen: &mut GpuKeyGen,
        coarse_head: Option<&CoarseDraftHead>,
        verify_mode: QmmDispatchMode,
        trace: &TraceRegistry,
    ) -> Result<PreparedCohortDraft, MlxError> {
        let pd = if self.pending_draft.is_some() {
            let sliced_opt = {
                let pd_ref = self.pending_draft.as_ref().unwrap();
                if pd_ref.draft_k > req_k {
                    Some(pd_ref.draft_toks_cat.slice_axis(0, 0, req_k as i32)?)
                } else {
                    None
                }
            };
            let mut pd = self.pending_draft.take().unwrap();
            if let Some(sliced) = sliced_opt {
                pd.draft_tok_arrs.truncate(req_k);
                pd.draft_densities.truncate(req_k);
                pd.draft_toks_cat = sliced;
                pd.draft_k = req_k;
            }
            pd
        } else {
            let cache_snap = MtpStep0Snapshot::capture(self.mtp_cache);
            let prev_catchup = self.pending_catchup.clone();
            let build_res = (|| -> Result<PendingMtpDraft, MlxError> {
                if !self.pending_catchup.is_empty() {
                    with_qmm_dispatch_mode(verify_mode, || {
                        self.pending_catchup.flush_into_mtp(
                            model,
                            mtp,
                            self.mtp_cache,
                            cache.mrope_position_delta,
                            Some(trace),
                        )
                    })?;
                }
                build_gpu_mtp_draft_chain_from_scratch(
                    model,
                    mtp,
                    self.mtp_cache,
                    self.last_hc,
                    anchor_tok,
                    req_k,
                    cache.mrope_position_delta,
                    history,
                    sampling,
                    key_gen,
                    coarse_head,
                    trace,
                )
            })();
            match build_res {
                Ok(pd) => pd,
                Err(e) => {
                    cache_snap.rollback_mtp_cache(self.mtp_cache);
                    *self.pending_catchup = prev_catchup;
                    return Err(e);
                }
            }
        };
        Ok(PreparedCohortDraft {
            draft_tok_arrs: pd.draft_tok_arrs,
            draft_toks_cat: pd.draft_toks_cat,
            draft_densities: pd.draft_densities,
            step0_snap: pd.step0_snap,
            expert_indices: pd.expert_indices,
        })
    }

    /// Commits one cohort verification result, rolling back `mtp_cache` when a draft snapshot
    /// was used and queueing only un-ingested committed `(hc, tok)` pairs into lazy catchup.
    pub(crate) fn commit_verify_step(
        &mut self,
        anchor_tok: u32,
        draft_tokens: &[u32],
        step0_snap_opt: Option<MtpStep0Snapshot>,
        anchor_in_mtp: bool,
        hc_win: &MlxArray,
        accepted: usize,
    ) {
        if let Some(step0_snap) = step0_snap_opt {
            step0_snap.rollback_mtp_cache(self.mtp_cache);
        } else if !anchor_in_mtp {
            self.pending_catchup
                .push(self.last_hc.clone(), anchor_tok);
        }
        for (i, &d_tok) in draft_tokens[..accepted].iter().enumerate() {
            if let Ok(h_i) = hc_win.slice_axis(1, i as i32, i as i32 + 1) {
                self.pending_catchup.push(h_i, d_tok);
            }
        }
        if let Ok(next_h) = hc_win.slice_axis(1, accepted as i32, accepted as i32 + 1) {
            *self.last_hc = next_h;
        }
    }
}

impl SpeculativeRound {
    pub(crate) fn standard() -> Self {
        Self {
            inner: SpeculativeRoundInner::Standard { pending_tok: None },
            cc_synced_len: 0,
            deferred_cc_probe: false,
        }
    }

    pub(crate) fn qwen4_mtp(
        mtp_cache: Vec<QsaCache>,
        last_hc: MlxArray,
        max_drafts: usize,
    ) -> Self {
        Self {
            inner: SpeculativeRoundInner::Mtp {
                mtp_cache,
                last_hc,
                depth_ctrl: DepthController::new(max_drafts),
                pending_draft: None,
                pending_catchup: PendingMtpCatchup::default(),
            },
            cc_synced_len: 0,
            deferred_cc_probe: false,
        }
    }

    pub(crate) fn qwen4_dflash(
        turbo: Box<DFlashTurboSession>,
        pending_target_hiddens: Option<MlxArray>,
        causal_max_draft: usize,
    ) -> Self {
        Self {
            inner: SpeculativeRoundInner::DFlash {
                turbo,
                pending_target_hiddens,
                pending_draft: None,
                sizer: DFlashConfidenceSizer::new(causal_max_draft),
                pending_post_emit: None,
            },
            cc_synced_len: 0,
            deferred_cc_probe: false,
        }
    }

    pub(crate) fn generic(state: Box<dyn SpeculativeDraftState>, max_drafts: usize) -> Self {
        Self {
            inner: SpeculativeRoundInner::GenericSpeculative {
                state,
                max_drafts,
                depth_ctrl: DepthController::new_generic(max_drafts),
            },
            cc_synced_len: 0,
            deferred_cc_probe: false,
        }
    }

    #[inline]
    pub(crate) fn is_standard(&self) -> bool {
        matches!(self.inner, SpeculativeRoundInner::Standard { .. })
    }

    #[inline]
    pub(crate) fn is_qwen4_mtp(&self) -> bool {
        matches!(self.inner, SpeculativeRoundInner::Mtp { .. })
    }

    pub(crate) fn take_standard_pending_tok(&mut self) -> Option<(MlxArray, Vec<(usize, MlxArray)>)> {
        match &mut self.inner {
            SpeculativeRoundInner::Standard { pending_tok } => pending_tok.take(),
            _ => None,
        }
    }

    /// Catches `context_copy` up with any committed tokens not yet indexed (`cc_synced_len..`).
    pub(crate) fn sync_context_copy(
        &mut self,
        context_copy: &mut ContextCopy,
        generated_tokens: &[u32],
    ) {
        if generated_tokens.len() > self.cc_synced_len {
            context_copy.push_tokens(&generated_tokens[self.cc_synced_len..]);
            self.cc_synced_len = generated_tokens.len();
        }
    }

    #[inline]
    pub(crate) fn mark_context_copy_synced(&mut self, len: usize) {
        self.cc_synced_len = len;
    }

    #[inline]
    pub(crate) fn note_context_copy_pushed(&mut self, count: usize) {
        self.cc_synced_len = self.cc_synced_len.saturating_add(count);
    }

    /// Transactional cohort transition hook used exclusively by sibling [`super::cohort_mtp`].
    ///
    /// Automatically catches `context_copy` up via `cc_synced_len` before invoking `f`, ensuring
    /// cohort verification never drops tokens from (nor double-pushes into) the 3-gram index.
    pub(crate) fn step_mtp_cohort_with<F, R>(
        &mut self,
        context_copy: &mut ContextCopy,
        generated_tokens: &[u32],
        f: F,
    ) -> Result<R, MlxError>
    where
        F: FnOnce(&mut MtpCohortView<'_>) -> Result<R, MlxError>,
    {
        self.sync_context_copy(context_copy, generated_tokens);
        match &mut self.inner {
            SpeculativeRoundInner::Mtp {
                mtp_cache,
                last_hc,
                pending_draft,
                pending_catchup,
                ..
            } => {
                let cache_snap = MtpStep0Snapshot::capture(mtp_cache);
                let prev_catchup = pending_catchup.clone();
                let prev_last_hc = last_hc.clone();
                let mut view = MtpCohortView {
                    mtp_cache,
                    last_hc,
                    pending_draft,
                    pending_catchup,
                };
                match f(&mut view) {
                    Ok(v) => Ok(v),
                    Err(e) => {
                        cache_snap.rollback_mtp_cache(mtp_cache);
                        *pending_catchup = prev_catchup;
                        *last_hc = prev_last_hc;
                        Err(e)
                    }
                }
            }
            _ => Err(MlxError::InvalidArg(
                "step_mtp_cohort_with called on non-MTP SpeculativeRound".into(),
            )),
        }
    }

    /// Executes ONE decode round across any of the 4 decode modes, launching Round `r+1`'s
    /// `async_eval` pipeline BEFORE returning [`RoundOutcome`].
    pub(super) fn step(&mut self, ctx: &mut RoundStepContext<'_>) -> Result<RoundOutcome, MlxError> {
        self.sync_context_copy(ctx.context_copy, ctx.generated_ids);
        self.deferred_cc_probe = false;

        match (&self.inner, ctx.model.as_qwen4()) {
            (SpeculativeRoundInner::Standard { .. }, _) => self.step_standard(ctx),
            (SpeculativeRoundInner::GenericSpeculative { .. }, None) => {
                self.step_generic_speculative(ctx)
            }
            (SpeculativeRoundInner::Mtp { .. }, Some(q4)) => self.step_qwen4_mtp(q4, ctx),
            (SpeculativeRoundInner::DFlash { .. }, Some(q4)) => self.step_qwen4_dflash(q4, ctx),
            (_, None) => Err(MlxError::InvalidArg(
                "Qwen4 speculative decode mode invoked on non-Qwen4 LlmModel".into(),
            )),
            (SpeculativeRoundInner::GenericSpeculative { .. }, Some(_)) => Err(MlxError::InvalidArg(
                "GenericSpeculative decode mode invoked on Qwen4Model".into(),
            )),
        }
    }

    /// Post-SSE-emit cleanup / DFlash2 `predraft` adoption / deferred `ContextCopy` probing.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finalize_after_emit(
        &mut self,
        stop_reason: Option<&str>,
        generated_len: usize,
        effective_max_tokens: usize,
        cache_token_pos: usize,
        max_context: usize,
        is_cancelled: bool,
        sampling: &SamplingParams,
        context_copy_enabled: Option<bool>,
        model_supports_cc: bool,
        context_copy: &mut ContextCopy,
        pending_context_copy: &mut Option<Vec<u32>>,
    ) -> Result<(), MlxError> {
        let cc_enabled = context_copy_active_for_model(model_supports_cc, context_copy_enabled);
        let deferred_cc = std::mem::take(&mut self.deferred_cc_probe);

        match &mut self.inner {
            SpeculativeRoundInner::Mtp { pending_draft, .. } => {
                if stop_reason.is_some() {
                    *pending_draft = None;
                    *pending_context_copy = None;
                    return Ok(());
                }
            }
            SpeculativeRoundInner::DFlash {
                turbo,
                pending_target_hiddens,
                pending_draft,
                sizer,
                pending_post_emit,
            } => {
                if let Some(post) = pending_post_emit.take() {
                    let next_rem = effective_max_tokens.saturating_sub(generated_len);
                    let next_ctx = max_context.saturating_sub(cache_token_pos + 1);
                    let can_continue =
                        stop_reason.is_none() && next_rem > 0 && next_ctx > 0 && !is_cancelled;
                    if can_continue
                        && cc_enabled
                        && sampling.is_greedy()
                        && next_rem >= 2
                        && next_ctx >= 2
                    {
                        let max_cc = MAX_COPY.min(next_rem).min(next_ctx);
                        if max_cc >= 2 {
                            *pending_context_copy = context_copy.propose_window(max_cc, Some(max_cc));
                        }
                    }
                    sizer.observe_with_confs(
                        post.used_confs.as_deref(),
                        post.draft_k,
                        post.accepted,
                    );
                    if can_continue && pending_context_copy.is_none() && turbo.has_predraft() {
                        match turbo.adopt_predraft(post.accepted + 1) {
                            Ok(adopted) => {
                                *pending_draft = Some(adopted);
                                *pending_target_hiddens = None;
                            }
                            Err(_) => {
                                turbo.discard_predraft();
                                if let Some(ref df_h) = post.verify_target_hiddens {
                                    *pending_target_hiddens =
                                        Some(df_h.slice_axis(1, 0, (post.accepted + 1) as i32)?);
                                }
                            }
                        }
                    } else {
                        turbo.discard_predraft();
                        *pending_draft = None;
                        if let Some(ref df_h) = post.verify_target_hiddens {
                            *pending_target_hiddens =
                                Some(df_h.slice_axis(1, 0, (post.accepted + 1) as i32)?);
                        }
                    }
                    return Ok(());
                }
            }
            SpeculativeRoundInner::Standard { .. }
            | SpeculativeRoundInner::GenericSpeculative { .. } => {}
        }

        if deferred_cc && stop_reason.is_none() && cc_enabled && sampling.is_greedy() {
            let next_rem = effective_max_tokens.saturating_sub(generated_len);
            let next_ctx = max_context.saturating_sub(cache_token_pos + 1);
            let max_cc = MAX_COPY.min(next_rem).min(next_ctx);
            if max_cc >= 2 {
                *pending_context_copy = context_copy.propose_window(max_cc, Some(max_cc));
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Mode 1: Standard (with async_eval + GPU token-array prefetch + ContextCopy)
    // ------------------------------------------------------------------------
    fn step_standard(&mut self, ctx: &mut RoundStepContext<'_>) -> Result<RoundOutcome, MlxError> {
        let cc_enabled = context_copy_active_for_model(
            ctx.model.supports_context_copy(),
            ctx.context_copy_enabled,
        );

        let has_pending = matches!(
            &self.inner,
            SpeculativeRoundInner::Standard {
                pending_tok: Some(_)
            }
        );
        if !has_pending && cc_enabled && ctx.sampling.is_greedy() {
            let remaining_budget = ctx.effective_max_tokens.saturating_sub(ctx.generated_ids.len());
            let max_ctx_draft = ctx.max_context.saturating_sub(ctx.cache.token_pos() + 1);
            let max_cc = MAX_COPY.min(remaining_budget.max(1)).min(max_ctx_draft);
            let cc_opt = ctx.pending_context_copy.take().or_else(|| {
                if max_cc >= 2 {
                    ctx.context_copy.propose_window(max_cc, Some(max_cc))
                } else {
                    None
                }
            });
            if let Some(cc_drafts) = cc_opt {
                return self.execute_context_copy_verify(ctx, &cc_drafts, None, None);
            }
        }

        // Zero-bubble 1-ahead GPU-tensor pipeline when model supports `forward_token_array_mode`.
        if ctx.allow_async_prefetch
            && ctx.model.supports_gpu_token_array_forward()
            && !cc_enabled
            && !ctx.sampling.has_penalties()
        {
            let (cur_tok_arr, cur_experts) = match &mut self.inner {
                SpeculativeRoundInner::Standard { pending_tok } => match pending_tok.take() {
                    Some(p) => p,
                    None => launch_gpu_decode_step(ctx, &[])?,
                },
                _ => unreachable!(),
            };

            let can_prefetch_next = ctx.generated_ids.len() + 1 < ctx.effective_max_tokens
                && ctx.cache.token_pos() + 1 < ctx.max_context
                && !ctx.is_cancelled;
            if can_prefetch_next {
                let next_out = ctx.model.forward_token_array_mode(
                    &cur_tok_arr,
                    ctx.cache,
                    false,
                    LogitsMode::LastTokenOnly,
                    Some(ctx.trace),
                )?;
                let next_key = ctx.key_gen.next_key()?;
                let next_tok_arr =
                    gpu_sample_from_logits(&next_out.logits, &[], ctx.sampling, Some(&next_key))?
                        .reshape(&[1])?
                        .astype(Dtype::UInt32)?;
                let mut async_refs: Vec<&MlxArray> = vec![&next_tok_arr];
                if ctx.trace.expert_tracing_enabled() {
                    for (_, tk) in &next_out.expert_indices {
                        async_refs.push(tk);
                    }
                }
                async_eval(&async_refs)?;
                if let SpeculativeRoundInner::Standard { pending_tok } = &mut self.inner {
                    *pending_tok = Some((next_tok_arr, next_out.expert_indices));
                }
            }

            eval_and_record_experts(&[&cur_tok_arr], &cur_experts, ctx.trace)?;
            let tok = cur_tok_arr.item_u32()?;
            *ctx.last_tok = tok;
            *ctx.decode_round += 1;
            return Ok(RoundOutcome {
                emitted_tokens: vec![tok],
                spec_proposed: 0,
                spec_accepted: 0,
                context_copy_warm_hit: false,
                already_pushed_to_cc: false,
                finish_reason: None,
            });
        }

        // Consume previous pipelined `async_eval` token (or launch now on first tick).
        let (tok_arr, expert_indices) = match &mut self.inner {
            SpeculativeRoundInner::Standard { pending_tok } => match pending_tok.take() {
                Some(p) => p,
                None => launch_gpu_decode_step(ctx, ctx.generated_ids)?,
            },
            _ => unreachable!(),
        };

        eval_and_record_experts(&[&tok_arr], &expert_indices, ctx.trace)?;
        let tok = tok_arr.item_u32()?;
        *ctx.last_tok = tok;
        *ctx.decode_round += 1;

        let is_stop_id = ctx.stop_ids.contains(&tok);
        let will_hit_max = ctx.generated_ids.len() + 1 >= ctx.effective_max_tokens;
        let has_ctx_room = ctx.cache.token_pos() < ctx.max_context;

        // Update 3-gram ContextCopy table and probe next window BEFORE launching `pending_tok`.
        let mut pushed_cc = false;
        if cc_enabled && !is_stop_id && !will_hit_max && has_ctx_room && !ctx.is_cancelled {
            ctx.context_copy.push_token(tok);
            self.note_context_copy_pushed(1);
            pushed_cc = true;
            if ctx.sampling.is_greedy() {
                let next_rem = ctx
                    .effective_max_tokens
                    .saturating_sub(ctx.generated_ids.len() + 1);
                let next_ctx = ctx.max_context.saturating_sub(ctx.cache.token_pos() + 1);
                let max_cc = MAX_COPY.min(next_rem).min(next_ctx);
                if max_cc >= 2 {
                    *ctx.pending_context_copy =
                        ctx.context_copy.propose_window(max_cc, Some(max_cc));
                }
            }
        }

        if ctx.allow_async_prefetch
            && ctx.pending_context_copy.is_none()
            && !is_stop_id
            && !will_hit_max
            && ctx.cache.token_pos() + 1 < ctx.max_context
            && !ctx.is_cancelled
        {
            let mut next_hist = ctx.generated_ids.to_vec();
            next_hist.push(tok);
            let next_pending = launch_gpu_decode_step(ctx, &next_hist)?;
            if let SpeculativeRoundInner::Standard { pending_tok } = &mut self.inner {
                *pending_tok = Some(next_pending);
            }
        }

        Ok(RoundOutcome {
            emitted_tokens: vec![tok],
            spec_proposed: 0,
            spec_accepted: 0,
            context_copy_warm_hit: false,
            already_pushed_to_cc: pushed_cc,
            finish_reason: None,
        })
    }

    // ------------------------------------------------------------------------
    // Shared 0-Draft-Forward 3-gram ContextCopy-15 Verify Round
    // ------------------------------------------------------------------------
    fn execute_context_copy_verify(
        &mut self,
        ctx: &mut RoundStepContext<'_>,
        draft_tokens: &[u32],
        mut mtp_catchup: Option<(&mut PendingMtpCatchup, &mut MlxArray, bool)>,
        mut dflash_pending_h: Option<&mut Option<MlxArray>>,
    ) -> Result<RoundOutcome, MlxError> {
        let draft_k = draft_tokens.len();
        let mut verify_ids = Vec::with_capacity(draft_k + 1);
        verify_ids.push(*ctx.last_tok);
        verify_ids.extend_from_slice(draft_tokens);
        let verify_out = with_qmm_dispatch_mode(ctx.verify_dispatch_mode, || {
            ctx.model.forward_tokens_mode(
                &verify_ids,
                ctx.cache,
                true,
                LogitsMode::AllTokens,
                Some(ctx.trace),
            )
        })?;

        let mut draft_arrs = Vec::with_capacity(draft_k);
        let mut densities = Vec::with_capacity(draft_k);
        for &t in draft_tokens {
            draft_arrs.push(MlxArray::from_slice_i32(&[t as i32], &[1])?);
            densities.push(DraftDensityGpu::Greedy);
        }

        let summary_arr = LosslessGpuVerifier::verify(
            &verify_out.logits,
            &draft_arrs,
            &densities,
            ctx.generated_ids,
            ctx.sampling,
            ctx.key_gen,
        )?;

        let hc_hidden = mtp_catchup.as_ref().and_then(|_| {
            verify_out
                .hidden_taps
                .iter()
                .find(|t| t.kind == HiddenTapKind::PreMixer4Stream)
                .map(|t| &t.tensor)
        });
        let dflash_target_hiddens = dflash_pending_h.as_ref().and_then(|_| {
            verify_out
                .hidden_taps
                .iter()
                .find(|t| t.kind == HiddenTapKind::NextLayerMix)
                .map(|t| &t.tensor)
        });

        let is_generic = matches!(self.inner, SpeculativeRoundInner::GenericSpeculative { .. });
        let mut to_eval: Vec<&MlxArray> = vec![&summary_arr];
        if let Some(hc) = hc_hidden {
            to_eval.push(hc);
        }
        if let Some(df_h) = dflash_target_hiddens {
            to_eval.push(df_h);
        }
        if is_generic {
            for tap in &verify_out.hidden_taps {
                to_eval.push(&tap.tensor);
            }
        }
        eval_and_record_experts(&to_eval, &verify_out.expert_indices, ctx.trace)?;
        let summary = summary_arr.to_vec_i32()?;
        let accepted = (summary[0].max(0) as usize).min(draft_k);
        let final_tok = summary[1] as u32;

        ctx.model.rollback_cache(ctx.cache, accepted, draft_k)?;

        if let SpeculativeRoundInner::GenericSpeculative { state, .. } = &mut self.inner {
            ctx.model.observe_speculative_taps_with_cache(
                &verify_out.hidden_taps,
                &verify_ids,
                accepted + 1,
                ctx.cache,
                state.as_mut(),
            )?;
            let mut st_evals: Vec<&MlxArray> = Vec::new();
            state.collect_eval_arrays(&mut st_evals);
            if !st_evals.is_empty() {
                let _ = async_eval(&st_evals);
            }
        }

        if let (Some((catchup, last_hc, anchor_in_mtp)), Some(hc)) =
            (mtp_catchup.as_mut(), hc_hidden)
        {
            if !*anchor_in_mtp {
                catchup.push((*last_hc).clone(), *ctx.last_tok);
            }
            for (i, &d_tok) in draft_tokens[..accepted].iter().enumerate() {
                let h_i = hc.slice_axis(1, i as i32, i as i32 + 1)?;
                catchup.push(h_i, d_tok);
            }
            let next_idx = accepted as i32;
            **last_hc = hc.slice_axis(1, next_idx, next_idx + 1)?;
        }

        if let (Some(slot), Some(df_h)) = (dflash_pending_h.as_mut(), dflash_target_hiddens) {
            let committed_h = df_h.slice_axis(1, 0, (accepted + 1) as i32)?;
            **slot = match slot.take() {
                Some(prev) => Some(ops::concatenate(&[&prev, &committed_h], 1)?),
                None => Some(committed_h),
            };
        }

        ctx.context_copy.observe(accepted, draft_k);
        let warm_hit = *ctx.decode_round >= 1;

        let mut emitted_round = Vec::with_capacity(accepted + 1);
        emitted_round.extend_from_slice(&draft_tokens[..accepted]);
        emitted_round.push(final_tok);
        *ctx.last_tok = final_tok;
        ctx.context_copy.push_tokens(&emitted_round);
        self.note_context_copy_pushed(emitted_round.len());
        *ctx.decode_round += 1;
        self.deferred_cc_probe = true;

        Ok(RoundOutcome {
            emitted_tokens: emitted_round,
            spec_proposed: draft_k,
            spec_accepted: accepted,
            context_copy_warm_hit: warm_hit,
            already_pushed_to_cc: true,
            finish_reason: None,
        })
    }

    // ------------------------------------------------------------------------
    // Mode 2: Generic Speculative (DSpark / Inkling Small / Gemma4 Assistant)
    // ------------------------------------------------------------------------
    fn step_generic_speculative(
        &mut self,
        ctx: &mut RoundStepContext<'_>,
    ) -> Result<RoundOutcome, MlxError> {
        let t_round = Instant::now();
        let remaining_budget = ctx.effective_max_tokens.saturating_sub(ctx.generated_ids.len());
        let max_draft_by_ctx = ctx.max_context.saturating_sub(ctx.cache.token_pos() + 1);
        let max_limit = remaining_budget.saturating_sub(1).min(max_draft_by_ctx);
        let (max_drafts, chosen_k) = match &self.inner {
            SpeculativeRoundInner::GenericSpeculative {
                max_drafts,
                depth_ctrl,
                ..
            } => {
                let cap = (*max_drafts).min(max_limit);
                (*max_drafts, depth_ctrl.recommended_depth_limited(cap))
            }
            _ => unreachable!(),
        };

        // Tail token fallback when remaining budget or context room allows only 1 token.
        if max_drafts.min(max_limit) == 0 || chosen_k == 0 {
            let anchor = *ctx.last_tok;
            let out = ctx
                .model
                .forward_decode_step(anchor, ctx.cache, Some(ctx.trace))?;
            let key = ctx.key_gen.next_key()?;
            let tok_arr = gpu_sample_from_logits(
                &out.logits,
                ctx.generated_ids,
                ctx.sampling,
                Some(&key),
            )?
            .reshape(&[1])?
            .astype(Dtype::UInt32)?;
            if let SpeculativeRoundInner::GenericSpeculative { state, .. } = &mut self.inner {
                ctx.model.observe_speculative_taps_with_cache(
                    &out.hidden_taps,
                    &[anchor],
                    1,
                    ctx.cache,
                    state.as_mut(),
                )?;
            }
            eval_and_record_experts(&[&tok_arr], &out.expert_indices, ctx.trace)?;
            let tok = tok_arr.item_u32()?;
            *ctx.last_tok = tok;
            *ctx.decode_round += 1;
            return Ok(RoundOutcome {
                emitted_tokens: vec![tok],
                spec_proposed: 0,
                spec_accepted: 0,
                context_copy_warm_hit: false,
                already_pushed_to_cc: false,
                finish_reason: None,
            });
        }

        // Guard ContextCopy with `model.supports_context_copy()` and route hits through
        // the shared `execute_context_copy_verify` path (matching Qwen4/Standard!).
        let cc_enabled = context_copy_active_for_model(
            ctx.model.supports_context_copy(),
            ctx.context_copy_enabled,
        );
        let cc_drafts_opt = if !cc_enabled {
            *ctx.pending_context_copy = None;
            None
        } else if let Some(cc) = ctx.pending_context_copy.take() {
            if cc.len() <= max_limit {
                Some(cc)
            } else if max_limit >= 2 {
                Some(cc[..max_limit].to_vec())
            } else {
                None
            }
        } else if ctx.sampling.is_greedy() {
            let cc_cap = MAX_COPY.min(max_limit);
            if cc_cap >= 2 {
                ctx.context_copy.propose_window(cc_cap, Some(cc_cap))
            } else {
                None
            }
        } else {
            None
        };
        if let Some(cc_drafts) = cc_drafts_opt {
            return self.execute_context_copy_verify(ctx, &cc_drafts, None, None);
        }

        let (draft_tokens_opt, draft_cat_opt, proposal_tokens, raw_densities) = {
            let draft_k = chosen_k;
            let hist_gpu = if ctx.sampling.has_penalties() {
                history_slice_to_gpu(ctx.generated_ids, ctx.sampling.repetition_context_size)?
            } else {
                None
            };
            let gpu_cfg = ctx.sampling.to_gpu_config();
            let mut rng_keys = Vec::new();
            if !ctx.sampling.is_greedy() {
                rng_keys.reserve(draft_k);
                for _ in 0..draft_k {
                    rng_keys.push(ctx.key_gen.next_key()?);
                }
            }
            let proposal = match &mut self.inner {
                SpeculativeRoundInner::GenericSpeculative { state, .. } => {
                    ctx.model.propose_speculative_drafts(
                        *ctx.last_tok,
                        draft_k,
                        hist_gpu.as_ref(),
                        &gpu_cfg,
                        &rng_keys,
                        state.as_mut(),
                    )?
                }
                _ => unreachable!(),
            };

            let actual_k = proposal.tokens.len();
            if actual_k == 0 {
                let anchor = *ctx.last_tok;
                let out =
                    ctx.model
                        .forward_decode_step(anchor, ctx.cache, Some(ctx.trace))?;
                let key = ctx.key_gen.next_key()?;
                let tok_arr = gpu_sample_from_logits(
                    &out.logits,
                    ctx.generated_ids,
                    ctx.sampling,
                    Some(&key),
                )?
                .reshape(&[1])?
                .astype(Dtype::UInt32)?;
                if let SpeculativeRoundInner::GenericSpeculative { state, .. } = &mut self.inner
                {
                    ctx.model.observe_speculative_taps_with_cache(
                        &out.hidden_taps,
                        &[anchor],
                        1,
                        ctx.cache,
                        state.as_mut(),
                    )?;
                }
                eval_and_record_experts(&[&tok_arr], &out.expert_indices, ctx.trace)?;
                let tok = tok_arr.item_u32()?;
                *ctx.last_tok = tok;
                *ctx.decode_round += 1;
                return Ok(RoundOutcome {
                    emitted_tokens: vec![tok],
                    spec_proposed: 0,
                    spec_accepted: 0,
                    context_copy_warm_hit: false,
                    already_pushed_to_cc: false,
                    finish_reason: None,
                });
            }

            let d_refs: Vec<&MlxArray> = proposal.tokens.iter().collect();
            let draft_toks_cat = if d_refs.len() == 1 {
                d_refs[0].reshape(&[1])?.astype(Dtype::Int32)?
            } else {
                ops::concatenate(&d_refs, 0)?
                    .reshape(&[actual_k as i32])?
                    .astype(Dtype::Int32)?
            };
            if ctx.model.supports_gpu_token_array_forward() {
                async_eval(&[&draft_toks_cat])?;
                (
                    None,
                    Some(draft_toks_cat),
                    proposal.tokens,
                    proposal.densities,
                )
            } else {
                eval_with_retry(&[&draft_toks_cat], 2)?;
                let draft_tokens: Vec<u32> = draft_toks_cat
                    .to_vec_i32()?
                    .into_iter()
                    .map(|x| x as u32)
                    .collect();
                (
                    Some(draft_tokens),
                    None,
                    proposal.tokens,
                    proposal.densities,
                )
            }
        };

        let actual_k = proposal_tokens.len();

        let verify_out = if let Some(ref draft_cat) = draft_cat_opt {
            let anchor_arr = MlxArray::from_slice_i32(&[*ctx.last_tok as i32], &[1])?;
            let verify_arr = ops::concatenate(&[&anchor_arr, draft_cat], 0)?;
            with_qmm_dispatch_mode(ctx.verify_dispatch_mode, || {
                ctx.model.forward_token_array_mode(
                    &verify_arr,
                    ctx.cache,
                    true,
                    LogitsMode::AllTokens,
                    Some(ctx.trace),
                )
            })?
        } else {
            let draft_tokens = draft_tokens_opt.as_ref().unwrap();
            let mut verify_seq = Vec::with_capacity(actual_k + 1);
            verify_seq.push(*ctx.last_tok);
            verify_seq.extend_from_slice(draft_tokens);
            with_qmm_dispatch_mode(ctx.verify_dispatch_mode, || {
                ctx.model.forward_tokens_mode(
                    &verify_seq,
                    ctx.cache,
                    true,
                    LogitsMode::AllTokens,
                    Some(ctx.trace),
                )
            })?
        };

        let verify_vocab = verify_out.logits.dim(2);
        let mut draft_densities: Vec<DraftDensityGpu> = Vec::with_capacity(raw_densities.len());
        for d in raw_densities {
            match d {
                GenericDraftDensity::Greedy => draft_densities.push(DraftDensityGpu::Greedy),
                GenericDraftDensity::TopK { ids, log_density } => {
                    let (ids_2d, ld_2d) = normalize_topk_density_step(&ids, &log_density)?;
                    draft_densities.push(DraftDensityGpu::TopK {
                        ids: ids_2d,
                        log_density: ld_2d,
                    });
                }
                GenericDraftDensity::Full { log_density } => {
                    let full_2d = normalize_draft_row_2d(
                        &log_density,
                        Some(verify_vocab),
                        "generic draft full_log_density",
                    )?
                    .astype(Dtype::Float32)?;
                    draft_densities.push(DraftDensityGpu::Full {
                        log_density: full_2d,
                    });
                }
            }
        }

        let summary_arr = LosslessGpuVerifier::verify(
            &verify_out.logits,
            &proposal_tokens,
            &draft_densities,
            ctx.generated_ids,
            ctx.sampling,
            ctx.key_gen,
        )?;

        let mut to_eval: Vec<&MlxArray> = vec![&summary_arr];
        if let Some(ref draft_cat) = draft_cat_opt {
            to_eval.push(draft_cat);
        }
        for tap in &verify_out.hidden_taps {
            to_eval.push(&tap.tensor);
        }
        eval_and_record_experts(&to_eval, &verify_out.expert_indices, ctx.trace)?;
        let summary = summary_arr.to_vec_i32()?;
        let accepted = (summary[0].max(0) as usize).min(actual_k);
        let final_tok = summary[1] as u32;
        let draft_tokens: Vec<u32> = match draft_tokens_opt {
            Some(v) => v,
            None => draft_cat_opt
                .as_ref()
                .unwrap()
                .to_vec_i32()?
                .into_iter()
                .map(|x| x as u32)
                .collect(),
        };
        let mut verify_seq = Vec::with_capacity(actual_k + 1);
        verify_seq.push(*ctx.last_tok);
        verify_seq.extend_from_slice(&draft_tokens);

        ctx.model.rollback_cache(ctx.cache, accepted, actual_k)?;
        let round_ms = t_round.elapsed().as_secs_f64() * 1000.0;
        if let SpeculativeRoundInner::GenericSpeculative {
            state, depth_ctrl, ..
        } = &mut self.inner
        {
            depth_ctrl.record_round_timed(actual_k, accepted, round_ms);
            ctx.model.observe_speculative_taps_with_cache(
                &verify_out.hidden_taps,
                &verify_seq,
                accepted + 1,
                ctx.cache,
                state.as_mut(),
            )?;
            let mut st_evals: Vec<&MlxArray> = Vec::new();
            state.collect_eval_arrays(&mut st_evals);
            if !st_evals.is_empty() {
                let _ = async_eval(&st_evals);
            }
        }

        let mut emitted_round = Vec::with_capacity(accepted + 1);
        emitted_round.extend_from_slice(&draft_tokens[..accepted]);
        emitted_round.push(final_tok);
        *ctx.last_tok = final_tok;
        *ctx.decode_round += 1;

        Ok(RoundOutcome {
            emitted_tokens: emitted_round,
            spec_proposed: actual_k,
            spec_accepted: accepted,
            context_copy_warm_hit: false,
            already_pushed_to_cc: false,
            finish_reason: None,
        })
    }

    // ------------------------------------------------------------------------
    // Mode 3: Qwen4 Async Zero-Blocking MTP Pipeline
    // ------------------------------------------------------------------------
    fn step_qwen4_mtp(
        &mut self,
        model: &Qwen4Model,
        ctx: &mut RoundStepContext<'_>,
    ) -> Result<RoundOutcome, MlxError> {
        let mtp = model
            .mtp
            .as_ref()
            .ok_or_else(|| MlxError::InvalidArg("MTP module missing in MTP decode mode".into()))?;
        let cc_enabled = context_copy_active_for_model(
            model.supports_context_copy(),
            ctx.context_copy_enabled,
        );

        let cur_pos = ctx.cache.token_pos();
        let remaining_budget = ctx.effective_max_tokens.saturating_sub(ctx.generated_ids.len());
        let max_draft_by_ctx = ctx.max_context.saturating_sub(cur_pos + 1);

        // Edge case: exactly 1 KV slot remaining (`cur_pos + 1 == max_context`).
        if max_draft_by_ctx == 0 {
            let out = model.forward_tokens_last_logits(
                &[*ctx.last_tok],
                qwen4_cache_mut(ctx.cache)?,
                Some(ctx.trace),
            )?;
            let key = ctx.key_gen.next_key()?;
            let tok_arr = gpu_sample_from_logits(
                &out.logits,
                ctx.generated_ids,
                ctx.sampling,
                Some(&key),
            )?;
            eval_and_record_experts(&[&tok_arr], &out.expert_indices, ctx.trace)?;
            let tok = tok_arr.item_u32()?;
            *ctx.last_tok = tok;
            return Ok(RoundOutcome {
                emitted_tokens: vec![tok],
                spec_proposed: 0,
                spec_accepted: 0,
                context_copy_warm_hit: false,
                already_pushed_to_cc: false,
                finish_reason: Some("length"),
            });
        }

        let (is_parked, has_pending_draft) = match &self.inner {
            SpeculativeRoundInner::Mtp {
                depth_ctrl,
                pending_draft,
                ..
            } => (depth_ctrl.is_parked(), pending_draft.is_some()),
            _ => unreachable!(),
        };

        if is_parked && !has_pending_draft {
            let out = model.forward_tokens_last_logits(
                &[*ctx.last_tok],
                qwen4_cache_mut(ctx.cache)?,
                Some(ctx.trace),
            )?;
            let key = ctx.key_gen.next_key()?;
            let tok_arr = gpu_sample_from_logits(
                &out.logits,
                ctx.generated_ids,
                ctx.sampling,
                Some(&key),
            )?;
            eval_and_record_experts(&[&tok_arr, &out.hc_hidden], &out.expert_indices, ctx.trace)?;
            let tok = tok_arr.item_u32()?;
            if let SpeculativeRoundInner::Mtp {
                last_hc,
                depth_ctrl,
                pending_catchup,
                ..
            } = &mut self.inner
            {
                pending_catchup.push(last_hc.clone(), *ctx.last_tok);
                *last_hc = out.hc_hidden;
                depth_ctrl.tick_parked();
            }
            *ctx.last_tok = tok;
            return Ok(RoundOutcome {
                emitted_tokens: vec![tok],
                spec_proposed: 0,
                spec_accepted: 0,
                context_copy_warm_hit: false,
                already_pushed_to_cc: false,
                finish_reason: None,
            });
        }

        // Consume pre-probed warm `ContextCopy-15` first (or probe on Round 0 when no pending draft).
        let cc_drafts_opt = if !cc_enabled {
            *ctx.pending_context_copy = None;
            None
        } else if let Some(cc) = ctx.pending_context_copy.take() {
            Some(cc)
        } else if !has_pending_draft && ctx.sampling.is_greedy() {
            let max_cc = MAX_COPY.min(remaining_budget.max(1)).min(max_draft_by_ctx);
            if max_cc >= 2 {
                ctx.context_copy.propose_window(max_cc, Some(max_cc))
            } else {
                None
            }
        } else {
            None
        };
        if let Some(cc_drafts) = cc_drafts_opt {
            let mut catchup_tmp = PendingMtpCatchup::default();
            let mut hc_tmp = MlxArray::from_f32(0.0);
            let mut anchor_in_mtp = false;
            if let SpeculativeRoundInner::Mtp {
                mtp_cache,
                pending_catchup,
                last_hc,
                pending_draft,
                ..
            } = &mut self.inner
            {
                if let Some(pd) = pending_draft.take() {
                    pd.step0_snap.rollback_mtp_cache(mtp_cache);
                    anchor_in_mtp = true;
                }
                std::mem::swap(&mut catchup_tmp, pending_catchup);
                std::mem::swap(&mut hc_tmp, last_hc);
            }
            let res = self.execute_context_copy_verify(
                ctx,
                &cc_drafts,
                Some((&mut catchup_tmp, &mut hc_tmp, anchor_in_mtp)),
                None,
            );
            if let SpeculativeRoundInner::Mtp {
                pending_catchup,
                last_hc,
                ..
            } = &mut self.inner
            {
                std::mem::swap(&mut catchup_tmp, pending_catchup);
                std::mem::swap(&mut hc_tmp, last_hc);
            }
            return res;
        }

        // 1. Obtain current round's GPU draft chain (pre-launched or built from scratch).
        let pending_draft = match &mut self.inner {
            SpeculativeRoundInner::Mtp {
                mtp_cache,
                last_hc,
                depth_ctrl,
                pending_draft,
                pending_catchup,
            } => {
                if let Some(mut pd) = pending_draft.take() {
                    if pd.draft_k > max_draft_by_ctx {
                        pd.draft_tok_arrs.truncate(max_draft_by_ctx);
                        pd.draft_densities.truncate(max_draft_by_ctx);
                        pd.draft_toks_cat = pd
                            .draft_toks_cat
                            .slice_axis(0, 0, max_draft_by_ctx as i32)?;
                        pd.draft_k = max_draft_by_ctx;
                    }
                    pd
                } else {
                    if !pending_catchup.is_empty() {
                        let mrope_delta = qwen4_cache(ctx.cache)?.mrope_position_delta;
                        with_qmm_dispatch_mode(ctx.verify_dispatch_mode, || {
                            pending_catchup.flush_into_mtp(
                                model,
                                mtp,
                                mtp_cache,
                                mrope_delta,
                                Some(ctx.trace),
                            )
                        })?;
                    }
                    let rec_k = depth_ctrl.recommended_depth().max(1);
                    let draft_k = rec_k.min(remaining_budget.max(1)).min(max_draft_by_ctx);
                    let mrope_delta = qwen4_cache(ctx.cache)?.mrope_position_delta;
                    build_gpu_mtp_draft_chain_from_scratch(
                        model,
                        mtp,
                        mtp_cache,
                        last_hc,
                        *ctx.last_tok,
                        draft_k,
                        mrope_delta,
                        ctx.generated_ids,
                        ctx.sampling,
                        ctx.key_gen,
                        ctx.coarse_draft_head,
                        ctx.trace,
                    )?
                }
            }
            _ => unreachable!(),
        };

        let draft_k = pending_draft.draft_k;

        // 2. Verify `[last_tok, d_0..d_{K-1}]` on target model + pure-GPU verify in ONE `eval()`.
        let (verify_out, mut all_verify_experts, pre_read_draft_tokens) =
            if model.all_ple_gpu_resident() {
                let last_arr = MlxArray::from_slice_i32(&[*ctx.last_tok as i32], &[1])?;
                let verify_ids_gpu =
                    ops::concatenate(&[&last_arr, &pending_draft.draft_toks_cat], 0)?
                        .reshape(&[1, (draft_k + 1) as i32])?;
                let out = with_qmm_dispatch_mode(ctx.verify_dispatch_mode, || {
                    model.forward_gpu_tokens_with_logits_mode(
                        &verify_ids_gpu,
                        qwen4_cache_mut(ctx.cache)?,
                        true,
                        LogitsMode::AllTokens,
                        Some(ctx.trace),
                    )
                })?;
                let mut ex = pending_draft.expert_indices;
                ex.extend(out.expert_indices.clone());
                (out, ex, None)
            } else {
                eval_and_record_experts(
                    &[&pending_draft.draft_toks_cat],
                    &pending_draft.expert_indices,
                    ctx.trace,
                )?;
                let draft_tokens: Vec<u32> = pending_draft
                    .draft_toks_cat
                    .to_vec_i32()?
                    .into_iter()
                    .map(|x| x as u32)
                    .collect();
                let tmp_window = Qwen4SpeculativeWindow {
                    num_drafts: draft_k,
                    draft_tokens: draft_tokens.clone(),
                    mtp_step0_snap: pending_draft.step0_snap.clone(),
                };
                let out = with_qmm_dispatch_mode(ctx.verify_dispatch_mode, || {
                    tmp_window.verify_target(
                        model,
                        qwen4_cache_mut(ctx.cache)?,
                        *ctx.last_tok,
                        Some(ctx.trace),
                    )
                })?;
                let ex = out.expert_indices.clone();
                (out, ex, Some(draft_tokens))
            };

        let verify_summary_arr = LosslessGpuVerifier::verify(
            &verify_out.logits,
            &pending_draft.draft_tok_arrs,
            &pending_draft.draft_densities,
            ctx.generated_ids,
            ctx.sampling,
            ctx.key_gen,
        )?;
        if pre_read_draft_tokens.is_some() {
            eval_and_record_experts(
                &[&verify_summary_arr, &verify_out.hc_hidden],
                &all_verify_experts,
                ctx.trace,
            )?;
        } else {
            eval_and_record_experts(
                &[
                    &verify_summary_arr,
                    &pending_draft.draft_toks_cat,
                    &verify_out.hc_hidden,
                ],
                &all_verify_experts,
                ctx.trace,
            )?;
        }
        all_verify_experts.clear();
        let draft_tokens: Vec<u32> = match pre_read_draft_tokens {
            Some(v) => v,
            None => pending_draft
                .draft_toks_cat
                .to_vec_i32()?
                .into_iter()
                .map(|x| x as u32)
                .collect(),
        };
        let window = Qwen4SpeculativeWindow {
            num_drafts: draft_k,
            draft_tokens: draft_tokens.clone(),
            mtp_step0_snap: pending_draft.step0_snap,
        };
        let summary = verify_summary_arr.to_vec_i32()?;
        let accepted = (summary[0].max(0) as usize).min(draft_k);
        let final_tok = summary[1] as u32;

        let mut emitted_round = Vec::with_capacity(accepted + 1);
        emitted_round.extend_from_slice(&draft_tokens[..accepted]);
        emitted_round.push(final_tok);

        let mut stop_in_round = false;
        let mut next_gen_len = ctx.generated_ids.len();
        for &t in &emitted_round {
            if ctx.stop_ids.contains(&t) {
                stop_in_round = true;
                break;
            }
            next_gen_len += 1;
            if next_gen_len >= ctx.effective_max_tokens {
                stop_in_round = true;
                break;
            }
        }

        let next_pos_after_rollback = ctx.cache.token_pos().saturating_sub(draft_k - accepted);
        let next_remaining = ctx.effective_max_tokens.saturating_sub(next_gen_len);
        let next_max_ctx = ctx
            .max_context
            .saturating_sub(next_pos_after_rollback + 1);

        let next_rec_k = if let SpeculativeRoundInner::Mtp { depth_ctrl, .. } = &mut self.inner {
            depth_ctrl.record_round(draft_k, accepted);
            depth_ctrl.recommended_depth()
        } else {
            0
        };

        // Feed committed tokens into ContextCopy-15 and probe BEFORE pre-launching Round r+1!
        ctx.context_copy.push_tokens(&emitted_round);
        self.note_context_copy_pushed(emitted_round.len());
        *ctx.decode_round += 1;

        if cc_enabled
            && !stop_in_round
            && !ctx.is_cancelled
            && ctx.sampling.is_greedy()
            && next_remaining >= 2
            && next_max_ctx >= 2
        {
            let max_cc = MAX_COPY.min(next_remaining).min(next_max_ctx);
            if max_cc >= 2 {
                *ctx.pending_context_copy =
                    ctx.context_copy.propose_window(max_cc, Some(max_cc));
            }
        }

        // 3. P0-7 Fused Replay + Step-0 Draft + Async GPU Draft Chain 1..next_k!
        let can_prelaunch_next = ctx.pending_context_copy.is_none()
            && !stop_in_round
            && !ctx.is_cancelled
            && next_rec_k > 0
            && next_remaining > 0
            && next_max_ctx > 0;

        if let SpeculativeRoundInner::Mtp {
            mtp_cache,
            last_hc,
            pending_draft: next_pending_slot,
            ..
        } = &mut self.inner
        {
            if can_prelaunch_next {
                let next_k = next_rec_k.min(next_remaining).min(next_max_ctx);
                let (step0_mixed, step0_hc_out, next_step0_snap, next_hc, replay_topk) =
                    with_qmm_dispatch_mode(ctx.verify_dispatch_mode, || {
                        window.rollback_and_fused_step0_hidden(
                            model,
                            qwen4_cache_mut(ctx.cache)?,
                            mtp,
                            mtp_cache,
                            &verify_out,
                            accepted,
                            final_tok,
                            Some(ctx.trace),
                        )
                    })?;
                *last_hc = next_hc;

                let mut next_history = ctx.generated_ids.to_vec();
                next_history.extend_from_slice(&emitted_round);

                let mrope_delta = qwen4_cache(ctx.cache)?.mrope_position_delta;
                let pd = finish_gpu_mtp_draft_chain_from_step0_hidden(
                    model,
                    mtp,
                    mtp_cache,
                    &step0_mixed,
                    &step0_hc_out,
                    next_step0_snap,
                    replay_topk,
                    next_k,
                    mrope_delta,
                    &next_history,
                    ctx.sampling,
                    ctx.key_gen,
                    ctx.coarse_draft_head,
                    ctx.trace,
                )?;
                *next_pending_slot = Some(pd);
            } else {
                let (next_hc, replay_topk) =
                    with_qmm_dispatch_mode(ctx.verify_dispatch_mode, || {
                        window.rollback_and_resync(
                            model,
                            qwen4_cache_mut(ctx.cache)?,
                            mtp,
                            mtp_cache,
                            &verify_out,
                            accepted,
                            Some(ctx.trace),
                        )
                    })?;
                if let (Some(nid), Some(tk)) = (model.graph_ids.mtp, replay_topk) {
                    eval_and_record_experts(&[&next_hc], &[(nid, tk)], ctx.trace)?;
                }
                *last_hc = next_hc;
            }
        }

        *ctx.last_tok = final_tok;
        Ok(RoundOutcome {
            emitted_tokens: emitted_round,
            spec_proposed: draft_k,
            spec_accepted: accepted,
            context_copy_warm_hit: false,
            already_pushed_to_cc: true,
            finish_reason: None,
        })
    }

    // ------------------------------------------------------------------------
    // Mode 4: Qwen4 DFlash2 Turbo Parallel Block Speculative Decoding
    // ------------------------------------------------------------------------
    fn step_qwen4_dflash(
        &mut self,
        model: &Qwen4Model,
        ctx: &mut RoundStepContext<'_>,
    ) -> Result<RoundOutcome, MlxError> {
        let dflash = model
            .dflash
            .as_ref()
            .ok_or_else(|| MlxError::InvalidArg("DFlash2 model missing in DFlash mode".into()))?;
        let cc_enabled = context_copy_active_for_model(
            model.supports_context_copy(),
            ctx.context_copy_enabled,
        );

        let cur_pos = ctx.cache.token_pos();
        let remaining_budget = ctx.effective_max_tokens.saturating_sub(ctx.generated_ids.len());
        let max_draft_by_ctx = ctx.max_context.saturating_sub(cur_pos + 1);
        if max_draft_by_ctx == 0 {
            let out = model.forward_tokens_last_logits(
                &[*ctx.last_tok],
                qwen4_cache_mut(ctx.cache)?,
                Some(ctx.trace),
            )?;
            let key = ctx.key_gen.next_key()?;
            let tok_arr = gpu_sample_from_logits(
                &out.logits,
                ctx.generated_ids,
                ctx.sampling,
                Some(&key),
            )?;
            eval_and_record_experts(&[&tok_arr], &out.expert_indices, ctx.trace)?;
            let tok = tok_arr.item_u32()?;
            *ctx.last_tok = tok;
            return Ok(RoundOutcome {
                emitted_tokens: vec![tok],
                spec_proposed: 0,
                spec_accepted: 0,
                context_copy_warm_hit: false,
                already_pushed_to_cc: false,
                finish_reason: Some("length"),
            });
        }

        let has_pending_df = matches!(
            &self.inner,
            SpeculativeRoundInner::DFlash {
                pending_draft: Some(_),
                ..
            }
        );
        let cc_drafts_opt = if !cc_enabled {
            *ctx.pending_context_copy = None;
            None
        } else if let Some(cc) = ctx.pending_context_copy.take() {
            Some(cc)
        } else if !has_pending_df && ctx.sampling.is_greedy() {
            let max_cc = MAX_COPY.min(remaining_budget.max(1)).min(max_draft_by_ctx);
            if max_cc >= 2 {
                ctx.context_copy.propose_window(max_cc, Some(max_cc))
            } else {
                None
            }
        } else {
            None
        };
        if let Some(cc_drafts) = cc_drafts_opt {
            let mut pending_h_tmp: Option<MlxArray> = None;
            if let SpeculativeRoundInner::DFlash {
                turbo,
                pending_target_hiddens,
                pending_draft,
                ..
            } = &mut self.inner
            {
                turbo.discard_predraft();
                *pending_draft = None;
                std::mem::swap(&mut pending_h_tmp, pending_target_hiddens);
            }
            let res = self.execute_context_copy_verify(
                ctx,
                &cc_drafts,
                None,
                Some(&mut pending_h_tmp),
            );
            if let SpeculativeRoundInner::DFlash {
                pending_target_hiddens,
                ..
            } = &mut self.inner
            {
                std::mem::swap(&mut pending_h_tmp, pending_target_hiddens);
            }
            return res;
        }

        let sampling_cfg = ctx.sampling.to_gpu_config();
        let has_penalties = ctx.sampling.has_penalties();
        let max_verify_k = max_draft_by_ctx.min(remaining_budget.max(1)).max(1);
        let (active_draft, used_confs) = match &mut self.inner {
            SpeculativeRoundInner::DFlash {
                turbo,
                pending_target_hiddens,
                pending_draft,
                sizer,
                ..
            } => {
                let mut draft = if let Some(pd) = pending_draft.take() {
                    pd
                } else {
                    let draft_k = sizer.draft_block_len(max_verify_k);
                    let ctx_h = match pending_target_hiddens.take() {
                        Some(h) => h,
                        None => MlxArray::zeros(
                            &[
                                1,
                                0,
                                (dflash.target_layer_ids.len().max(1) as i32)
                                    * dflash.config.hidden_size,
                            ],
                            turbo.ring_cache().dtype,
                        )?,
                    };
                    turbo.draft_step_with_opt_head(
                        dflash,
                        &model.embed_tokens,
                        model.lm_head.as_ref(),
                        &ctx_h,
                        *ctx.last_tok,
                        draft_k,
                        ctx.generated_ids,
                        &sampling_cfg,
                        None,
                    )?
                };

                let cap_k = draft.draft_k.min(max_verify_k).max(1);
                let used_confs = if let Some(ref conf_arr) = draft.confidences
                    && cap_k > 2
                {
                    let conf_vec = conf_arr.reshape(&[-1])?.to_vec_f32()?;
                    let verify_k = if sampling_cfg.temperature <= 0.0 {
                        sizer.select_verify_len(&conf_vec, cap_k)
                    } else {
                        sizer.select_verify_len_causal(&conf_vec, cap_k)
                    };
                    if verify_k < draft.draft_k {
                        draft.truncate_to(verify_k)?;
                    }
                    let take = verify_k.min(conf_vec.len());
                    Some(conf_vec[..take].to_vec())
                } else {
                    if cap_k < draft.draft_k {
                        draft.truncate_to(cap_k)?;
                    }
                    None
                };
                (draft, used_confs)
            }
            _ => unreachable!(),
        };

        let draft_k = active_draft.draft_k;
        let draft_tok_arrs = active_draft.draft_tok_arrs;
        let draft_toks_cat = active_draft.tokens_cat;
        let mut draft_densities = Vec::with_capacity(draft_k);
        for ((ids_opt, lq_opt), full_opt) in active_draft
            .candidate_ids
            .into_iter()
            .zip(active_draft.candidate_log_densities)
            .zip(active_draft.full_log_densities)
        {
            match (ids_opt, lq_opt, full_opt) {
                (Some(ids), Some(log_density), _) => {
                    draft_densities.push(DraftDensityGpu::TopK { ids, log_density });
                }
                (_, _, Some(log_density)) => {
                    draft_densities.push(DraftDensityGpu::Full { log_density });
                }
                _ => draft_densities.push(DraftDensityGpu::Greedy),
            }
        }

        let (verify_out, pre_read_draft_tokens) = if model.all_ple_gpu_resident() {
            let last_arr = MlxArray::from_slice_i32(&[*ctx.last_tok as i32], &[1])?;
            let verify_ids_gpu = ops::concatenate(&[&last_arr, &draft_toks_cat], 0)?
                .reshape(&[1, (draft_k + 1) as i32])?;
            let out = with_qmm_dispatch_mode(ctx.verify_dispatch_mode, || {
                model.forward_gpu_tokens_with_logits_mode(
                    &verify_ids_gpu,
                    qwen4_cache_mut(ctx.cache)?,
                    true,
                    LogitsMode::AllTokens,
                    Some(ctx.trace),
                )
            })?;
            (out, None)
        } else {
            eval_with_retry(&[&draft_toks_cat], 2)?;
            let draft_tokens: Vec<u32> = draft_toks_cat
                .to_vec_i32()?
                .into_iter()
                .map(|x| x as u32)
                .collect();
            let mut verify_ids = Vec::with_capacity(draft_k + 1);
            verify_ids.push(*ctx.last_tok);
            verify_ids.extend_from_slice(&draft_tokens);
            let out = with_qmm_dispatch_mode(ctx.verify_dispatch_mode, || {
                model.forward_tokens(
                    &verify_ids,
                    qwen4_cache_mut(ctx.cache)?,
                    true,
                    Some(ctx.trace),
                )
            })?;
            (out, Some(draft_tokens))
        };

        let summary_arr = LosslessGpuVerifier::verify(
            &verify_out.logits,
            &draft_tok_arrs,
            &draft_densities,
            ctx.generated_ids,
            ctx.sampling,
            ctx.key_gen,
        )?;

        // Zero-sync async `predraft` overlap launched BEFORE readback and SSE emission!
        if !has_penalties
            && let Some(ref df_h) = verify_out.dflash_target_hiddens
            && let SpeculativeRoundInner::DFlash { turbo, sizer, .. } = &mut self.inner
        {
            let next_k_est = sizer.draft_block_len(
                max_draft_by_ctx
                    .saturating_sub(draft_k)
                    .min(remaining_budget.saturating_sub(1))
                    .max(1),
            );
            if remaining_budget > draft_k + 1 && max_draft_by_ctx > draft_k + 1 {
                let lazy_count = summary_arr
                    .slice_axis(0, 0, 1)?
                    .add(&MlxArray::from_slice_i32(&[1], &[1])?)?;
                let lazy_anchor = summary_arr.slice_axis(0, 1, 2)?;
                let _ = turbo.predraft_with_opt_head(
                    dflash,
                    &model.embed_tokens,
                    model.lm_head.as_ref(),
                    df_h,
                    &lazy_count,
                    &lazy_anchor,
                    next_k_est,
                    ctx.generated_ids,
                    &sampling_cfg,
                    None,
                );
            }
        }

        let mut to_eval: Vec<&MlxArray> = vec![&summary_arr];
        if pre_read_draft_tokens.is_none() {
            to_eval.push(&draft_toks_cat);
        }
        if let Some(ref df_h) = verify_out.dflash_target_hiddens {
            to_eval.push(df_h);
        }
        eval_and_record_experts(&to_eval, &verify_out.expert_indices, ctx.trace)?;
        let draft_tokens: Vec<u32> = match pre_read_draft_tokens {
            Some(v) => v,
            None => draft_toks_cat
                .to_vec_i32()?
                .into_iter()
                .map(|x| x as u32)
                .collect(),
        };
        let summary = summary_arr.to_vec_i32()?;
        let accepted = (summary[0].max(0) as usize).min(draft_k);
        let final_tok = summary[1] as u32;

        model.rollback_backbone_cache(qwen4_cache_mut(ctx.cache)?, accepted, draft_k)?;

        let mut emitted_round = Vec::with_capacity(accepted + 1);
        emitted_round.extend_from_slice(&draft_tokens[..accepted]);
        emitted_round.push(final_tok);
        *ctx.last_tok = final_tok;
        ctx.context_copy.push_tokens(&emitted_round);
        self.note_context_copy_pushed(emitted_round.len());
        *ctx.decode_round += 1;

        if let SpeculativeRoundInner::DFlash {
            pending_post_emit, ..
        } = &mut self.inner
        {
            *pending_post_emit = Some(PendingDFlashPostEmit {
                draft_k,
                accepted,
                used_confs,
                verify_target_hiddens: verify_out.dflash_target_hiddens,
            });
        }

        Ok(RoundOutcome {
            emitted_tokens: emitted_round,
            spec_proposed: draft_k,
            spec_accepted: accepted,
            context_copy_warm_hit: false,
            already_pushed_to_cc: true,
            finish_reason: None,
        })
    }
}

// ============================================================================
// 4. GPU Decode & MTP Draft-Chain Builders
// ============================================================================

fn launch_gpu_decode_step(
    ctx: &mut RoundStepContext<'_>,
    history: &[u32],
) -> Result<(MlxArray, Vec<(usize, MlxArray)>), MlxError> {
    let out = ctx
        .model
        .forward_decode_step(*ctx.last_tok, ctx.cache, Some(ctx.trace))?;
    let key = ctx.key_gen.next_key()?;
    let tok_arr = gpu_sample_from_logits(&out.logits, history, ctx.sampling, Some(&key))?
        .reshape(&[1])?
        .astype(Dtype::UInt32)?;
    let mut async_refs: Vec<&MlxArray> = vec![&tok_arr];
    if ctx.trace.expert_tracing_enabled() {
        for (_, tk) in &out.expert_indices {
            async_refs.push(tk);
        }
    }
    async_eval(&async_refs)?;
    Ok((tok_arr, out.expert_indices))
}

fn sample_mtp_step_from_mixed(
    model: &Qwen4Model,
    step_mixed: &MlxArray,
    hist: Option<&MlxArray>,
    sampling: &SamplingParams,
    key: &MlxArray,
    coarse_head: Option<&CoarseDraftHead>,
) -> Result<(MlxArray, DraftDensityGpu), MlxError> {
    if let (Some(coarse), Some(lm_head)) = (coarse_head, model.lm_head.as_ref())
        && !sampling.has_penalties()
    {
        if sampling.is_greedy() {
            let tok = coarse
                .greedy_tokens(step_mixed, lm_head, COARSE_HEAD_DEFAULT_TOPK)?
                .reshape(&[1])?;
            return Ok((tok, DraftDensityGpu::Greedy));
        }
        let sample = coarse.sample_stochastic(
            step_mixed,
            lm_head,
            COARSE_HEAD_DEFAULT_TOPK,
            &sampling.to_gpu_config(),
            key,
        )?;
        return Ok((
            sample.tokens.reshape(&[1])?,
            DraftDensityGpu::TopK {
                ids: sample.candidate_ids,
                log_density: sample.proposal_log_probs,
            },
        ));
    }
    let logits = model.apply_lm_head(step_mixed)?;
    gpu_sample_1tok_for_mtp(&logits, hist, sampling, key)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_gpu_mtp_draft_chain_from_scratch(
    model: &Qwen4Model,
    mtp: &Qwen4MtpModule,
    mtp_cache: &mut [QsaCache],
    last_hc: &MlxArray,
    last_tok: u32,
    draft_k: usize,
    mrope_position_delta: i32,
    history: &[u32],
    sampling: &SamplingParams,
    key_gen: &mut GpuKeyGen,
    coarse_head: Option<&CoarseDraftHead>,
    trace: &TraceRegistry,
) -> Result<PendingMtpDraft, MlxError> {
    let tok_arr = MlxArray::from_slice_i32(&[last_tok as i32], &[1, 1])?;
    let tok_emb = model.embed_tokens(&tok_arr)?;
    let (step0_mixed, step0_hc_out, topk0) = mtp.forward_with_last_only(
        last_hc,
        &tok_emb,
        mtp_cache,
        mrope_position_delta,
        true,
        Some(trace),
        model.graph_ids.mtp,
    )?;
    let step0_snap = MtpStep0Snapshot::capture(mtp_cache);
    finish_gpu_mtp_draft_chain_from_step0_hidden(
        model,
        mtp,
        mtp_cache,
        &step0_mixed,
        &step0_hc_out,
        step0_snap,
        topk0,
        draft_k,
        mrope_position_delta,
        history,
        sampling,
        key_gen,
        coarse_head,
        trace,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_gpu_mtp_draft_chain_from_step0_hidden(
    model: &Qwen4Model,
    mtp: &Qwen4MtpModule,
    mtp_cache: &mut [QsaCache],
    step0_mixed: &MlxArray,
    step0_hc_out: &MlxArray,
    step0_snap: MtpStep0Snapshot,
    topk0: Option<MlxArray>,
    draft_k: usize,
    mrope_position_delta: i32,
    history: &[u32],
    sampling: &SamplingParams,
    key_gen: &mut GpuKeyGen,
    coarse_head: Option<&CoarseDraftHead>,
    trace: &TraceRegistry,
) -> Result<PendingMtpDraft, MlxError> {
    let has_penalties = sampling.has_penalties();
    let base_hist_gpu = if has_penalties {
        history_slice_to_gpu(history, sampling.repetition_context_size)?
    } else {
        None
    };

    let mut draft_tok_arrs: Vec<MlxArray> = Vec::with_capacity(draft_k);
    let mut draft_densities: Vec<DraftDensityGpu> = Vec::with_capacity(draft_k);
    let mut expert_indices: Vec<(usize, MlxArray)> = Vec::new();
    if let (Some(nid), Some(tk)) = (model.graph_ids.mtp, topk0) {
        expert_indices.push((nid, tk));
    }

    let k0 = key_gen.next_key()?;
    let (d0_tok, d0_den) = sample_mtp_step_from_mixed(
        model,
        step0_mixed,
        base_hist_gpu.as_ref(),
        sampling,
        &k0,
        coarse_head,
    )?;
    draft_tok_arrs.push(d0_tok.clone());
    draft_densities.push(d0_den);

    let mut cur_h = step0_hc_out.clone();
    let mut cur_tok_gpu = d0_tok;

    for _step_i in 1..draft_k {
        async_eval(&[&cur_tok_gpu, &cur_h])?;
        let tok_2d = cur_tok_gpu.reshape(&[1, 1])?.astype(Dtype::Int32)?;
        let tok_emb = model.embed_tokens(&tok_2d)?;
        let (step_mixed, next_h, topk_opt) = mtp.forward_with_last_only(
            &cur_h,
            &tok_emb,
            mtp_cache,
            mrope_position_delta,
            true,
            Some(trace),
            model.graph_ids.mtp,
        )?;
        if let (Some(nid), Some(tk)) = (model.graph_ids.mtp, topk_opt) {
            expert_indices.push((nid, tk));
        }

        let hist_i = if has_penalties {
            concat_gpu_history(
                base_hist_gpu.as_ref(),
                &draft_tok_arrs,
                sampling.repetition_context_size,
            )?
        } else {
            None
        };
        let ki = key_gen.next_key()?;
        let (di_tok, di_den) = sample_mtp_step_from_mixed(
            model,
            &step_mixed,
            hist_i.as_ref(),
            sampling,
            &ki,
            coarse_head,
        )?;
        draft_tok_arrs.push(di_tok.clone());
        draft_densities.push(di_den);
        cur_h = next_h;
        cur_tok_gpu = di_tok;
    }

    let tok_refs: Vec<&MlxArray> = draft_tok_arrs.iter().collect();
    let draft_toks_cat = if draft_k == 1 {
        tok_refs[0].reshape(&[1])?.astype(Dtype::Int32)?
    } else {
        ops::concatenate(&tok_refs, 0)?
            .reshape(&[draft_k as i32])?
            .astype(Dtype::Int32)?
    };

    let mut async_tail: Vec<&MlxArray> = vec![&draft_toks_cat, &cur_h];
    for den in &draft_densities {
        match den {
            DraftDensityGpu::Greedy => {}
            DraftDensityGpu::TopK { ids, log_density } => {
                async_tail.push(ids);
                async_tail.push(log_density);
            }
            DraftDensityGpu::Full { log_density } => {
                async_tail.push(log_density);
            }
        }
    }
    if trace.expert_tracing_enabled() {
        for (_, tk) in &expert_indices {
            async_tail.push(tk);
        }
    }
    async_eval(&async_tail)?;

    Ok(PendingMtpDraft {
        draft_tok_arrs,
        draft_toks_cat,
        draft_densities,
        step0_snap,
        draft_k,
        expert_indices,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use rumlx_core::{ArchitectureId, ModelGraphSpec, TraceRegistry};
    use rumlx_mlx::kernels::GpuSamplingConfig;
    use rumlx_mlx::{Dtype, MlxArray, MlxError, init_embedded_mlx_runtime};

    use super::*;
    use crate::cache::StandardKvLlmCache;
    use crate::config::LlmEffectiveParams;
    use crate::speculative::ENTER_MATCH;
    use crate::traits::{
        GenericDraftOutput, LlmForwardOutput, LlmModelInfo, ModelChatAdapter,
        PlainTextResponseParser,
    };

    struct DummyAdapter;
    impl ModelChatAdapter for DummyAdapter {
        fn family_name(&self) -> &'static str {
            "mock"
        }
        fn stop_token_ids(&self) -> &[u32] {
            &[]
        }
        fn image_pad_token_id(&self) -> Option<u32> {
            None
        }
        fn encode_chat_prompt(
            &self,
            _messages: &[crate::tokenizer::ChatMessage],
            _tools: &[crate::tokenizer::ToolDefinition],
            _options: &crate::tokenizer::ChatOptions,
            _tokenizer: &crate::tokenizer::Qwen4Tokenizer,
        ) -> Result<(Vec<u32>, bool), rumlx_core::CoreError> {
            Ok((vec![1], false))
        }
        fn build_response_parser(
            &self,
            _in_thinking: bool,
            _tools: Vec<crate::tokenizer::ToolDefinition>,
        ) -> Box<dyn crate::traits::ChatResponseParser> {
            Box::new(PlainTextResponseParser::new())
        }
    }

    struct DummySpecState;
    impl SpeculativeDraftState for DummySpecState {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
        fn collect_eval_arrays<'a>(&'a self, _out: &mut Vec<&'a MlxArray>) {}
    }

    struct NoCcGenericSpecModel {
        spec: ModelGraphSpec,
        verify_seq_lens: Arc<Mutex<Vec<usize>>>,
        draft_calls: AtomicUsize,
    }

    use parking_lot::Mutex;

    impl LlmModel for NoCcGenericSpecModel {
        fn info(&self) -> LlmModelInfo {
            LlmModelInfo {
                model_id: "no-cc-mock".into(),
                arch: ArchitectureId::Qwen35,
                vocab_size: 16,
                hidden_size: 8,
                num_hidden_layers: 1,
                max_position_embeddings: 64,
                has_vision: false,
                has_speculative_drafter: true,
                has_rotating_window_cache: false,
                has_independent_ring_pointers: true,
            }
        }
        fn graph_spec(&self) -> &ModelGraphSpec {
            &self.spec
        }
        fn chat_adapter(&self) -> Arc<dyn ModelChatAdapter> {
            Arc::new(DummyAdapter)
        }
        fn supports_context_copy(&self) -> bool {
            false
        }
        fn make_llm_cache(&self, params: &LlmEffectiveParams) -> Box<dyn LlmCache> {
            Box::new(StandardKvLlmCache::new(1, Some(params.max_context)))
        }
        fn forward_tokens_mode(
            &self,
            token_ids: &[u32],
            cache: &mut dyn LlmCache,
            _is_speculative_verify: bool,
            _logits_mode: LogitsMode,
            _trace: Option<&TraceRegistry>,
        ) -> Result<LlmForwardOutput, MlxError> {
            self.verify_seq_lens.lock().push(token_ids.len());
            let kv = cache
                .as_any_mut()
                .downcast_mut::<StandardKvLlmCache>()
                .unwrap();
            let seq = token_ids.len() as i32;
            let z = MlxArray::zeros(&[1, 1, seq, 4], Dtype::Float32)?;
            let _ = kv.layers[0].update_and_fetch(&z, &z)?;
            let mut logits = vec![0.0f32; token_ids.len() * 16];
            for row in 0..token_ids.len() {
                logits[row * 16 + 7] = 10.0;
            }
            Ok(LlmForwardOutput {
                logits: MlxArray::from_slice_f32(&logits, &[1, seq, 16])?,
                hidden_taps: Vec::new(),
                expert_indices: Vec::new(),
            })
        }
        fn rollback_cache(
            &self,
            cache: &mut dyn LlmCache,
            accepted: usize,
            num_drafts: usize,
        ) -> Result<(), MlxError> {
            let keep = cache.token_pos().saturating_sub(num_drafts - accepted);
            cache.truncate_to(keep)?;
            Ok(())
        }
        fn speculative_max_draft_tokens(&self) -> usize {
            2
        }
        fn propose_speculative_drafts(
            &self,
            _anchor_tok: u32,
            _max_drafts: usize,
            _history_gpu: Option<&MlxArray>,
            _sampling: &GpuSamplingConfig,
            _rng_keys: &[MlxArray],
            _state: &mut dyn SpeculativeDraftState,
        ) -> Result<GenericDraftOutput, MlxError> {
            self.draft_calls.fetch_add(1, Ordering::Relaxed);
            Ok(GenericDraftOutput {
                tokens: vec![
                    MlxArray::from_slice_i32(&[7], &[1])?,
                    MlxArray::from_slice_i32(&[7], &[1])?,
                ],
                densities: vec![GenericDraftDensity::Greedy, GenericDraftDensity::Greedy],
            })
        }
    }

    #[test]
    fn test_generic_speculative_guards_supports_context_copy_false() {
        let _ = init_embedded_mlx_runtime(None, None);
        let spec = ModelGraphSpec {
            model_id: "no-cc-mock".to_string(),
            ..Default::default()
        };
        let verify_lens = Arc::new(Mutex::new(Vec::new()));
        let model = NoCcGenericSpecModel {
            spec: spec.clone(),
            verify_seq_lens: Arc::clone(&verify_lens),
            draft_calls: AtomicUsize::new(0),
        };
        let trace = TraceRegistry::new(spec);
        // Repeating 12-token prefix (`>= ENTER_MATCH = 12`) so ContextCopy-15 would propose
        // `[13, 14]` on this greedy prompt if `supports_context_copy() == false` were unguarded.
        let mut prompt: Vec<u32> = (1..=14).collect();
        prompt.extend(1..=12);
        let mut cc = ContextCopy::new_wide_15(&prompt, ENTER_MATCH, true);
        assert!(
            cc.propose_window(MAX_COPY, Some(MAX_COPY)).is_some(),
            "test precondition: ContextCopy must have a ready match on repeating prompt"
        );
        let mut cache = StandardKvLlmCache::new(1, Some(64));
        let mut round = SpeculativeRound::generic(Box::new(DummySpecState), 2);
        let mut last_tok = 12u32;
        let mut pending_cc = None;
        let mut decode_round = 0u64;
        let mut key_gen = GpuKeyGen::new(7);
        let sampling = SamplingParams {
            temperature: 0.0,
            max_tokens: 16,
            ..SamplingParams::default()
        };
        let mut ctx = RoundStepContext {
            model: &model,
            cache: &mut cache,
            last_tok: &mut last_tok,
            generated_ids: &[],
            stop_ids: &[],
            effective_max_tokens: 16,
            max_context: 64,
            sampling: &sampling,
            // Even explicit Some(true) must NOT bypass `supports_context_copy() == false`.
            context_copy_enabled: Some(true),
            verify_dispatch_mode: QmmDispatchMode::Normal,
            coarse_draft_head: None,
            context_copy: &mut cc,
            pending_context_copy: &mut pending_cc,
            decode_round: &mut decode_round,
            key_gen: &mut key_gen,
            trace: &trace,
            allow_async_prefetch: false,
            is_cancelled: false,
        };

        let outcome = round.step(&mut ctx).unwrap();
        assert_eq!(
            model.draft_calls.load(Ordering::Relaxed),
            1,
            "supports_context_copy()==false must bypass ContextCopy and invoke generic drafter"
        );
        assert!(!outcome.context_copy_warm_hit);
        assert_eq!(verify_lens.lock().as_slice(), &[3]);
        assert_eq!(outcome.spec_proposed, 2);
    }

    #[test]
    fn test_step_mtp_cohort_with_syncs_context_copy_without_drops_or_dups() {
        let _ = init_embedded_mlx_runtime(None, None);
        let mut cc = ContextCopy::new_wide_15(&[1, 2, 3], ENTER_MATCH, true);
        let mut round = SpeculativeRound::qwen4_mtp(
            Vec::new(),
            MlxArray::from_f32(0.0),
            4,
        );

        let before = cc.len();
        assert_eq!(before, 3);

        // First cohort call catches up [10, 11, 12] from generated_tokens.
        round
            .step_mtp_cohort_with(&mut cc, &[10, 11, 12], |view| {
                assert!(!view.prepare_discard_pending_draft());
                Ok(())
            })
            .unwrap();
        assert_eq!(cc.len(), 6);

        // Second call with identical generated_tokens must NOT double-push.
        round
            .step_mtp_cohort_with(&mut cc, &[10, 11, 12], |view| {
                view.commit_standard_step(MlxArray::from_f32(1.0), 12);
                Ok(())
            })
            .unwrap();
        assert_eq!(cc.len(), 6);

        // Third call with one newly committed token pushes only token 13.
        round
            .step_mtp_cohort_with(&mut cc, &[10, 11, 12, 13], |view| {
                assert_eq!(view.pending_catchup.token_ids, vec![12]);
                Ok(())
            })
            .unwrap();
        assert_eq!(cc.len(), 7);
    }

    #[test]
    fn test_step_mtp_cohort_with_error_is_transactional() {
        let _ = init_embedded_mlx_runtime(None, None);
        let mut cc = ContextCopy::new_wide_15(&[1, 2, 3], ENTER_MATCH, true);
        let mut round = SpeculativeRound::qwen4_mtp(
            Vec::new(),
            MlxArray::from_f32(2.0),
            4,
        );
        if let SpeculativeRoundInner::Mtp {
            pending_draft,
            pending_catchup,
            ..
        } = &mut round.inner
        {
            pending_catchup.push(MlxArray::from_f32(3.0), 99);
            *pending_draft = Some(PendingMtpDraft {
                draft_tok_arrs: vec![MlxArray::from_slice_i32(&[7], &[1]).unwrap()],
                draft_toks_cat: MlxArray::from_slice_i32(&[7], &[1]).unwrap(),
                draft_densities: vec![DraftDensityGpu::Greedy],
                step0_snap: MtpStep0Snapshot { layers: Vec::new() },
                draft_k: 1,
                expert_indices: Vec::new(),
            });
        }

        let err = round.step_mtp_cohort_with(&mut cc, &[], |view| {
            view.pending_catchup.push(MlxArray::from_f32(4.0), 100);
            *view.last_hc = MlxArray::from_f32(9.0);
            Err::<(), _>(MlxError::InvalidArg("injected failure".into()))
        });
        assert!(err.is_err());

        match &round.inner {
            SpeculativeRoundInner::Mtp {
                pending_draft,
                pending_catchup,
                last_hc,
                ..
            } => {
                assert_eq!(pending_draft.as_ref().map(|d| d.draft_k), Some(1));
                assert_eq!(pending_catchup.token_ids, vec![99]);
                assert_eq!(last_hc.item_f32().unwrap(), 2.0);
            }
            _ => panic!("expected MTP SpeculativeRound"),
        }
    }
}
