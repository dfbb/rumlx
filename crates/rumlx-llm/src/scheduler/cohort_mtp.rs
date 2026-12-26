//! Lightning MTP multi-request shared verification coordinator, continuous-batch cohort
//! stepper, and optional [`VerifyTree`] non-contiguous path commit (`Review Focus #3`).
//!
//! Consolidated from `speculative/lightning_mtp.rs` and `scheduler/mod.rs`:
//! - Drives [`super::speculative_round::SpeculativeRound::step_mtp_cohort_with`] for all
//!   Warmup, `ContextCopy`, `req_k == 0`, and pre-launched draft transitions without
//!   exposing raw speculative state fields to `scheduler/mod.rs`.
//! - Shares ONE target verification pass across all heavy linear projections, HC streams,
//!   256-expert MoE, and `lm_head`, while every UID retains an independent `QsaIndexer`,
//!   KV cache, `DeltaNetCache`, `PleCache`, accepted length, and rollback state.

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::time::Instant;

use rumlx_core::TraceRegistry;
use rumlx_mlx::kernels::VerifyTree;
use rumlx_mlx::telemetry::QmmDispatchMode;
use rumlx_mlx::{Dtype, MlxArray, MlxError, ops};

use crate::cache::PREFIX_BLOCK_SIZE;
use crate::config::LlmEffectiveParams;
use crate::qwen4::model::{BatchQwen4Cache, ForwardOutput, LogitsMode, Qwen4Cache, Qwen4Model};
use crate::qwen4::mtp::MtpStep0Snapshot;
use crate::qwen4::qsa::QsaCache;
use crate::qwen4::vision::compute_mrope_prefill;
use crate::speculative::{BatchPolicy, DFlashTurboSession, MAX_COPY, ParkMemory};
use crate::traits::{LlmCache, LlmModel};

use super::sampling::{DraftDensityGpu, LosslessGpuVerifier, gpu_sample_from_logits};
use super::speculative_round::{
    SpeculativeRound, context_copy_active_for_model, eval_and_record_experts, qwen4_cache,
    qwen4_cache_mut,
};
use super::{
    ActiveDecodeRequest, LlmEngine, MultimodalPrefillContext, PrefillStepOutcome,
    PrefillingRequest, assemble_visual_embeds, compute_prefill_chunk_take,
    fail_active_decode_request, fail_prefilling_request, finalize_prefill_to_active,
};

/// Commits an accepted (possibly non-contiguous) root-to-node path `accepted_rows`
/// (e.g. `[0, 1, 5, 11]`) into `cache` after a [`VerifyTree`] forward pass.
pub fn commit_accepted_path(
    cache: &mut Qwen4Cache,
    accepted_rows: &[usize],
) -> Result<(), MlxError> {
    cache.commit_accepted_path(accepted_rows)
}

/// Enforces the rotating sliding-window cache safety contract for speculative decoding:
/// models with a rotating sliding-window KV cache lacking independent per-request logical
/// ring pointers are clamped to `B = 1` during speculative decode.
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
    /// Executes ONE shared verification forward across `requests` (`B >= 1`).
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

    /// Independently rolls back one UID's backbone cache after accepting `accepted` of `num_drafts`.
    pub fn rollback_request(
        model: &Qwen4Model,
        cache: &mut Qwen4Cache,
        accepted: usize,
        num_drafts: usize,
    ) -> Result<(), MlxError> {
        model.rollback_backbone_cache(cache, accepted, num_drafts)
    }

    /// Runs a [`VerifyTree`] forward pass followed by [`commit_accepted_path`].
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

/// Lightning MTP multi-request shared verification cohort tick (`B >= 2`).
pub(super) fn step_lightning_mtp_cohort(
    engine: &LlmEngine,
    model: &Qwen4Model,
    mut cohort: Vec<ActiveDecodeRequest>,
    policy: &mut BatchPolicy,
    last_depth: &mut Option<usize>,
    park_memory: &mut ParkMemory,
) -> Vec<ActiveDecodeRequest> {
    let trace = &engine.base_state.trace;
    let Some(mtp) = model.mtp.as_ref() else {
        return cohort;
    };
    let cc_enabled = context_copy_active_for_model(
        model.supports_context_copy(),
        engine.params.context_copy_enabled,
    );

    // 1. Reap cancelled / exhausted requests before dispatching shared GPU work.
    let mut active = Vec::with_capacity(cohort.len());
    for req in cohort.drain(..) {
        if req.is_cancelled() {
            req.flush_and_finish(engine, "cancelled".to_string());
        } else if req.generated_ids.len() >= req.effective_max_tokens
            || req.cache.token_pos() >= engine.params.max_context
        {
            req.flush_and_finish(engine, "length".to_string());
        } else {
            active.push(req);
        }
    }
    if active.is_empty() {
        return Vec::new();
    }

    let t_cycle = Instant::now();

    // 2. Ordinary decode calibration or parked cooldown: ONE shared W=1 forward!
    if policy.needs_standard() {
        let single_toks: Vec<[u32; 1]> = active.iter().map(|r| [r.last_tok]).collect();
        let step_res = (|| -> Result<Vec<(u32, MlxArray)>, MlxError> {
            let mut verify_reqs: Vec<LightningMtpVerifyRequest<'_>> = active
                .iter_mut()
                .zip(single_toks.iter())
                .map(|(r, tok_slice)| -> Result<LightningMtpVerifyRequest<'_>, MlxError> {
                    Ok(LightningMtpVerifyRequest {
                        uid: r.uid,
                        tokens: tok_slice.as_slice(),
                        cache: qwen4_cache_mut(r.cache.as_mut())?,
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let out = LightningMtpCoordinator::verify_shared_batch(
                model,
                &mut verify_reqs,
                engine.verify_dispatch_mode(),
                Some(trace),
            )?;
            let mut sampled_arrs = Vec::with_capacity(active.len());
            for (b, req) in active.iter_mut().enumerate() {
                let key = req.key_gen.next_key()?;
                let tok = gpu_sample_from_logits(
                    &out.per_request_logits[b],
                    &req.generated_ids,
                    &req.sampling,
                    Some(&key),
                )?
                .reshape(&[1])?
                .astype(Dtype::UInt32)?;
                sampled_arrs.push(tok);
            }
            let s_refs: Vec<&MlxArray> = sampled_arrs.iter().collect();
            let all_toks = if s_refs.len() == 1 {
                s_refs[0].clone()
            } else {
                ops::concatenate(&s_refs, 0)?
            };
            let mut eval_list: Vec<&MlxArray> = vec![&all_toks];
            for hc in &out.per_request_hc_hidden {
                eval_list.push(hc);
            }
            eval_and_record_experts(&eval_list, &out.expert_indices, trace)?;
            let toks = all_toks.to_vec_u32()?;
            Ok(toks
                .into_iter()
                .zip(out.per_request_hc_hidden)
                .collect())
        })();

        let elapsed_ms = t_cycle.elapsed().as_secs_f64() * 1000.0;
        policy.observe_standard(Some(elapsed_ms));
        *last_depth = None;

        let pairs = match step_res {
            Ok(v) => v,
            Err(e) => {
                let msg = e.to_string();
                for r in active {
                    fail_active_decode_request(engine, r, MlxError::CApi(msg.clone()));
                }
                return Vec::new();
            }
        };

        if active.len() >= 2 {
            engine.batch_decode_steps.fetch_add(1, Ordering::Relaxed);
        }
        engine.maybe_periodic_cache_sweep(pairs.len() as u64);

        let mut survivors = Vec::with_capacity(active.len());
        for (mut req, (tok, next_hc)) in active.into_iter().zip(pairs) {
            let rb_res = qwen4_cache_mut(req.cache.as_mut())
                .and_then(|c| LightningMtpCoordinator::rollback_request(model, c, 0, 0));
            if let Err(e) = rb_res {
                fail_active_decode_request(engine, req, e);
                continue;
            }
            let anchor_tok = req.last_tok;
            let _ = req
                .mode
                .step_mtp_cohort_with(&mut req.context_copy, &req.generated_ids, |view| {
                    view.commit_standard_step(next_hc, anchor_tok);
                    Ok(())
                });
            req.last_tok = tok;
            req.decode_round += 1;
            if let Some(reason) = req.emit_tokens_coalesced_ex(&[tok], &engine.tokenizer, false) {
                req.flush_and_finish(engine, reason);
            } else if req.generated_ids.len() >= req.effective_max_tokens
                || req.cache.token_pos() >= engine.params.max_context
            {
                req.flush_and_finish(engine, "length".to_string());
            } else {
                req.mode.mark_context_copy_synced(req.generated_ids.len());
                survivors.push(req);
            }
        }
        return survivors;
    }

    // 3. Active Lightning MTP shared verification across B requests!
    let target_depth = policy
        .cur_depth()
        .clamp(1, engine.params.num_draft_tokens.max(1));
    let mut per_req_windows: Vec<Vec<u32>> = Vec::with_capacity(active.len());
    let mut per_req_draft_toks: Vec<Vec<u32>> = Vec::with_capacity(active.len());
    let mut per_req_draft_arrs: Vec<Vec<MlxArray>> = Vec::with_capacity(active.len());
    let mut per_req_densities: Vec<Vec<DraftDensityGpu>> = Vec::with_capacity(active.len());
    let mut per_req_step0_snaps: Vec<Option<MtpStep0Snapshot>> = Vec::with_capacity(active.len());
    let mut per_req_from_cc: Vec<bool> = Vec::with_capacity(active.len());
    let mut per_req_anchor_in_mtp: Vec<bool> = Vec::with_capacity(active.len());
    let mut draft_experts: Vec<(usize, MlxArray)> = Vec::new();

    for req in &mut active {
        req.mode
            .sync_context_copy(&mut req.context_copy, &req.generated_ids);
        let cur_pos = req.cache.token_pos();
        let rem_budget = req
            .effective_max_tokens
            .saturating_sub(req.generated_ids.len());
        let max_by_ctx = engine.params.max_context.saturating_sub(cur_pos + 1);
        let max_draft_budget = rem_budget.saturating_sub(1).min(max_by_ctx);
        let req_k = target_depth.min(max_draft_budget);

        let cc_opt = if cc_enabled && req_k >= 2 && req.sampling.is_greedy() {
            req.pending_context_copy.take().or_else(|| {
                let max_cc = MAX_COPY.min(max_draft_budget);
                if max_cc >= 2 {
                    req.context_copy.propose_window(max_cc, Some(max_cc))
                } else {
                    None
                }
            })
        } else {
            req.pending_context_copy = None;
            None
        };

        if let Some(cc_drafts) = cc_opt {
            let anchor_in_mtp = req
                .mode
                .step_mtp_cohort_with(&mut req.context_copy, &req.generated_ids, |view| {
                    Ok(view.prepare_discard_pending_draft())
                })
                .unwrap_or(false);
            let mut win = Vec::with_capacity(cc_drafts.len() + 1);
            win.push(req.last_tok);
            win.extend_from_slice(&cc_drafts);
            let mut d_arrs = Vec::with_capacity(cc_drafts.len());
            let mut dens = Vec::with_capacity(cc_drafts.len());
            for &t in &cc_drafts {
                match MlxArray::from_slice_i32(&[t as i32], &[1]) {
                    Ok(a) => d_arrs.push(a),
                    Err(e) => {
                        let msg = e.to_string();
                        for r in active {
                            fail_active_decode_request(engine, r, MlxError::CApi(msg.clone()));
                        }
                        return Vec::new();
                    }
                }
                dens.push(DraftDensityGpu::Greedy);
            }
            per_req_windows.push(win);
            per_req_draft_toks.push(cc_drafts);
            per_req_draft_arrs.push(d_arrs);
            per_req_densities.push(dens);
            per_req_step0_snaps.push(None);
            per_req_from_cc.push(true);
            per_req_anchor_in_mtp.push(anchor_in_mtp);
            continue;
        }

        if req_k == 0 {
            let anchor_in_mtp = req
                .mode
                .step_mtp_cohort_with(&mut req.context_copy, &req.generated_ids, |view| {
                    Ok(view.prepare_discard_pending_draft())
                })
                .unwrap_or(false);
            per_req_windows.push(vec![req.last_tok]);
            per_req_draft_toks.push(Vec::new());
            per_req_draft_arrs.push(Vec::new());
            per_req_densities.push(Vec::new());
            per_req_step0_snaps.push(None);
            per_req_from_cc.push(false);
            per_req_anchor_in_mtp.push(anchor_in_mtp);
            continue;
        }

        let verify_mode = engine.verify_dispatch_mode();
        let anchor_tok = req.last_tok;
        let q4_cache_res = qwen4_cache(req.cache.as_ref());
        let draft_res = match q4_cache_res {
            Ok(q4_cache) => {
                let coarse_guard = engine.coarse_draft_head.lock();
                req.mode
                    .step_mtp_cohort_with(&mut req.context_copy, &req.generated_ids, |view| {
                        view.prepare_or_build_draft(
                            model,
                            mtp,
                            q4_cache,
                            req_k,
                            anchor_tok,
                            &req.generated_ids,
                            &req.sampling,
                            &mut req.key_gen,
                            coarse_guard.as_ref(),
                            verify_mode,
                            trace,
                        )
                    })
            }
            Err(e) => Err(e),
        };

        let pd = match draft_res {
            Ok(pd) => pd,
            Err(e) => {
                let msg = e.to_string();
                for r in active {
                    fail_active_decode_request(engine, r, MlxError::CApi(msg.clone()));
                }
                return Vec::new();
            }
        };
        if let Err(e) = eval_and_record_experts(&[&pd.draft_toks_cat], &pd.expert_indices, trace) {
            let msg = e.to_string();
            for r in active {
                fail_active_decode_request(engine, r, MlxError::CApi(msg.clone()));
            }
            return Vec::new();
        }
        draft_experts.extend(pd.expert_indices);
        let d_toks: Vec<u32> = match pd.draft_toks_cat.to_vec_i32() {
            Ok(v) => v.into_iter().map(|x| x as u32).collect(),
            Err(e) => {
                let msg = e.to_string();
                for r in active {
                    fail_active_decode_request(engine, r, MlxError::CApi(msg.clone()));
                }
                return Vec::new();
            }
        };
        let mut win = Vec::with_capacity(d_toks.len() + 1);
        win.push(req.last_tok);
        win.extend_from_slice(&d_toks);
        per_req_windows.push(win);
        per_req_draft_toks.push(d_toks);
        per_req_draft_arrs.push(pd.draft_tok_arrs);
        per_req_densities.push(pd.draft_densities);
        per_req_step0_snaps.push(Some(pd.step0_snap));
        per_req_from_cc.push(false);
        per_req_anchor_in_mtp.push(true);
    }

    // 4. Execute ONE shared Lightning MTP verification forward across all B requests!
    type CohortVerifyOut = (Vec<(usize, u32)>, Vec<MlxArray>);
    let verify_res = (|| -> Result<CohortVerifyOut, MlxError> {
        let mut verify_reqs: Vec<LightningMtpVerifyRequest<'_>> = active
            .iter_mut()
            .zip(per_req_windows.iter())
            .map(|(r, win)| -> Result<LightningMtpVerifyRequest<'_>, MlxError> {
                Ok(LightningMtpVerifyRequest {
                    uid: r.uid,
                    tokens: win.as_slice(),
                    cache: qwen4_cache_mut(r.cache.as_mut())?,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let out = LightningMtpCoordinator::verify_shared_batch(
            model,
            &mut verify_reqs,
            engine.verify_dispatch_mode(),
            Some(trace),
        )?;

        let mut summary_arrs = Vec::with_capacity(active.len());
        for (b, req) in active.iter_mut().enumerate() {
            if per_req_draft_arrs[b].is_empty() {
                let key = req.key_gen.next_key()?;
                let tok = gpu_sample_from_logits(
                    &out.per_request_logits[b],
                    &req.generated_ids,
                    &req.sampling,
                    Some(&key),
                )?
                .reshape(&[1])?
                .astype(Dtype::Int32)?;
                let zero = MlxArray::from_slice_i32(&[0], &[1])?;
                summary_arrs.push(ops::concatenate(&[&zero, &tok], 0)?);
            } else {
                summary_arrs.push(LosslessGpuVerifier::verify(
                    &out.per_request_logits[b],
                    &per_req_draft_arrs[b],
                    &per_req_densities[b],
                    &req.generated_ids,
                    &req.sampling,
                    &mut req.key_gen,
                )?);
            }
        }
        let mut to_eval: Vec<&MlxArray> = summary_arrs.iter().collect();
        for hc in &out.per_request_hc_hidden {
            to_eval.push(hc);
        }
        eval_and_record_experts(&to_eval, &out.expert_indices, trace)?;

        let mut results = Vec::with_capacity(active.len());
        for (b, s_arr) in summary_arrs.iter().enumerate() {
            let v = s_arr.to_vec_i32()?;
            let dk = per_req_draft_toks[b].len();
            let acc = (v[0].max(0) as usize).min(dk);
            let final_tok = v[1] as u32;
            results.push((acc, final_tok));
        }
        Ok((results, out.per_request_hc_hidden))
    })();

    let (results, per_req_hc) = match verify_res {
        Ok(v) => v,
        Err(e) => {
            let msg = e.to_string();
            for r in active {
                fail_active_decode_request(engine, r, MlxError::CApi(msg.clone()));
            }
            return Vec::new();
        }
    };

    if active.len() >= 2 {
        engine.batch_decode_steps.fetch_add(1, Ordering::Relaxed);
        engine
            .lightning_mtp_shared_verify_steps
            .fetch_add(1, Ordering::Relaxed);
    }

    // 5. Independent per-UID rollback, ContextCopy-15 pre-draft probe, and coalesced emission!
    let mut accepted_counts = Vec::with_capacity(active.len());
    let mut survivors = Vec::with_capacity(active.len());
    let mut total_emitted = 0u64;

    for (b, (mut req, ((accepted, final_tok), hc_win))) in active
        .into_iter()
        .zip(results.into_iter().zip(per_req_hc))
        .enumerate()
    {
        let draft_k = per_req_draft_toks[b].len();
        accepted_counts.push(accepted);

        let rb_res = qwen4_cache_mut(req.cache.as_mut())
            .and_then(|c| LightningMtpCoordinator::rollback_request(model, c, accepted, draft_k));
        if let Err(e) = rb_res {
            fail_active_decode_request(engine, req, e);
            continue;
        }

        let anchor_tok = req.last_tok;
        let step0_snap_opt = per_req_step0_snaps[b].take();
        let anchor_in_mtp = per_req_anchor_in_mtp[b];
        let _ = req
            .mode
            .step_mtp_cohort_with(&mut req.context_copy, &req.generated_ids, |view| {
                view.commit_verify_step(
                    anchor_tok,
                    &per_req_draft_toks[b],
                    step0_snap_opt,
                    anchor_in_mtp,
                    &hc_win,
                    accepted,
                );
                Ok(())
            });

        if per_req_from_cc[b] {
            req.context_copy.observe(accepted, draft_k);
            if req.decode_round >= 1 {
                engine
                    .context_copy_warm_hits
                    .fetch_add(1, Ordering::Relaxed);
            }
        }

        let mut emitted = Vec::with_capacity(accepted + 1);
        emitted.extend_from_slice(&per_req_draft_toks[b][..accepted]);
        emitted.push(final_tok);
        req.mtp_drafted += draft_k as u64;
        req.mtp_accepted += accepted as u64;
        req.last_tok = final_tok;
        total_emitted += emitted.len() as u64;

        req.decode_round += 1;

        let stop_reason = req.emit_tokens_coalesced_ex(&emitted, &engine.tokenizer, false);
        if let Some(reason) = stop_reason {
            req.flush_and_finish(engine, reason);
        } else if req.generated_ids.len() >= req.effective_max_tokens
            || req.cache.token_pos() >= engine.params.max_context
        {
            req.flush_and_finish(engine, "length".to_string());
        } else {
            req.mode.mark_context_copy_synced(req.generated_ids.len());
            if cc_enabled && req.sampling.is_greedy() {
                let rem = req
                    .effective_max_tokens
                    .saturating_sub(req.generated_ids.len());
                let max_ctx = engine
                    .params
                    .max_context
                    .saturating_sub(req.cache.token_pos() + 1);
                let max_cc = MAX_COPY.min(rem.saturating_sub(1)).min(max_ctx);
                if max_cc >= 2 {
                    req.pending_context_copy =
                        req.context_copy.propose_window(max_cc, Some(max_cc));
                }
            }
            survivors.push(req);
        }
    }

    engine.maybe_periodic_cache_sweep(total_emitted);

    let elapsed_ms = t_cycle.elapsed().as_secs_f64() * 1000.0;
    let stable = *last_depth == Some(target_depth);
    *last_depth = Some(target_depth);
    policy.observe_mtp(target_depth, &accepted_counts, Some(elapsed_ms), stable);
    if policy.should_park() {
        policy.park();
        park_memory.record_park(policy);
        *last_depth = None;
    }

    survivors
}

// ============================================================================
// Qwen4-Specialized Scheduler Helpers (kept out of generic `scheduler/mod.rs`)
// ============================================================================

/// Active multi-request continuous-batching decode group backed by [`BatchQwen4Cache`].
pub(super) struct BatchedDecodeGroup {
    pub(super) batch_cache: BatchQwen4Cache,
    pub(super) members: Vec<ActiveDecodeRequest>,
}

/// Checks for >= 2 compatible MTP-ready requests and runs a shared Lightning MTP cohort step.
/// Returns `true` when the cohort step ran and drained/re-queued cohort members.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_step_lightning_mtp_cohort(
    engine: &LlmEngine,
    model: &dyn LlmModel,
    running_singles: &mut VecDeque<ActiveDecodeRequest>,
    max_active: usize,
    mtp_policy: &mut Option<BatchPolicy>,
    mtp_last_depth: &mut Option<usize>,
    park_memory: &mut ParkMemory,
) -> bool {
    let Some(q4) = model.as_qwen4() else {
        return false;
    };
    let mtp_ready_count = running_singles
        .iter()
        .filter(|r| r.mode.is_qwen4_mtp())
        .count();
    let info = model.info();
    let max_spec_b = max_speculative_batch_size(
        info.has_rotating_window_cache,
        info.has_independent_ring_pointers,
        max_active,
    );
    if !(mtp_ready_count >= 2 && max_spec_b >= 2 && q4.mtp.is_some()) {
        return false;
    }

    let mut cohort = Vec::with_capacity(mtp_ready_count.min(max_spec_b));
    let mut others = VecDeque::with_capacity(running_singles.len());
    while let Some(r) = running_singles.pop_front() {
        if r.mode.is_qwen4_mtp() && cohort.len() < max_spec_b {
            cohort.push(r);
        } else {
            others.push_back(r);
        }
    }
    *running_singles = others;

    let uids: Vec<u64> = cohort.iter().map(|r| r.uid).collect();
    let cohort_changed = mtp_policy
        .as_ref()
        .is_none_or(|p| p.uids() != uids.as_slice());
    if cohort_changed {
        if let Some(old_pol) = mtp_policy.take() {
            park_memory.record_retired(&old_pol);
        }
        let mut new_pol = BatchPolicy::new(uids, engine.params.num_draft_tokens.max(1), false);
        park_memory.seed(&mut new_pol);
        *mtp_policy = Some(new_pol);
        *mtp_last_depth = None;
    }
    park_memory.tick();
    let policy = mtp_policy.as_mut().unwrap();
    let survivors =
        step_lightning_mtp_cohort(engine, q4, cohort, policy, mtp_last_depth, park_memory);
    for s in survivors {
        running_singles.push_back(s);
    }
    true
}

/// Forms or expands a `BatchQwen4Cache` group when >= 2 compatible standard requests run.
pub(super) fn try_form_or_expand_batch_group(
    engine: &LlmEngine,
    model: &dyn LlmModel,
    running_singles: &mut VecDeque<ActiveDecodeRequest>,
    batch_group: &mut Option<BatchedDecodeGroup>,
) {
    if model.as_qwen4().is_none() {
        return;
    }
    let compat_count = running_singles
        .iter()
        .filter(|r| r.can_join_batch(model))
        .count();
    let existing_count = batch_group.as_ref().map(|g| g.members.len()).unwrap_or(0);
    if existing_count + compat_count < 2 || compat_count == 0 {
        return;
    }

    let trace = &engine.base_state.trace;
    let mut ready_singles = Vec::with_capacity(compat_count);
    let mut remaining = VecDeque::with_capacity(running_singles.len());

    while let Some(mut r) = running_singles.pop_front() {
        if !r.can_join_batch(model) {
            remaining.push_back(r);
            continue;
        }
        if r.is_cancelled() {
            r.flush_and_finish(engine, "cancelled".to_string());
            continue;
        }
        let pending_opt = r.mode.take_standard_pending_tok();
        if let Some((tok_arr, expert_indices)) = pending_opt {
            if let Err(e) = eval_and_record_experts(&[&tok_arr], &expert_indices, trace) {
                fail_active_decode_request(engine, r, e);
                continue;
            }
            let tok = match tok_arr.item_u32() {
                Ok(t) => t,
                Err(e) => {
                    fail_active_decode_request(engine, r, e);
                    continue;
                }
            };
            r.last_tok = tok;
            engine.maybe_periodic_cache_sweep(1);
            if let Some(reason) = r.emit_tokens_coalesced(&[tok], &engine.tokenizer) {
                r.flush_and_finish(engine, reason);
                continue;
            }
            if r.generated_ids.len() >= r.effective_max_tokens
                || r.cache.token_pos() >= engine.params.max_context
            {
                r.flush_and_finish(engine, "length".to_string());
                continue;
            }
        }
        if r.can_join_batch(model) {
            ready_singles.push(r);
        } else {
            remaining.push_back(r);
        }
    }

    if ready_singles.is_empty() || existing_count + ready_singles.len() < 2 {
        for r in ready_singles {
            remaining.push_back(r);
        }
        *running_singles = remaining;
        return;
    }

    let mut extracted_members = Vec::with_capacity(existing_count + ready_singles.len());
    if let Some(grp) = batch_group.take() {
        let b = grp.members.len();
        let mut ok_all = true;
        let mut old_caches = Vec::with_capacity(b);
        for i in 0..b {
            match grp.batch_cache.extract_row(i) {
                Ok(c) => old_caches.push(c),
                Err(_) => {
                    ok_all = false;
                    break;
                }
            }
        }
        if ok_all {
            for (mut m, c) in grp.members.into_iter().zip(old_caches) {
                m.cache = Box::new(c);
                extracted_members.push(m);
            }
        } else {
            *batch_group = Some(grp);
            for r in ready_singles {
                remaining.push_back(r);
            }
            *running_singles = remaining;
            return;
        }
    }

    extracted_members.extend(ready_singles);
    *running_singles = remaining;

    let Some(extracted_caches) = extracted_members
        .iter()
        .map(|m| qwen4_cache(m.cache.as_ref()).ok().cloned())
        .collect::<Option<Vec<Qwen4Cache>>>()
    else {
        for m in extracted_members {
            running_singles.push_back(m);
        }
        return;
    };
    match BatchQwen4Cache::merge(extracted_caches) {
        Ok(batch_cache) => {
            *batch_group = Some(BatchedDecodeGroup {
                batch_cache,
                members: extracted_members,
            });
        }
        Err(_) => {
            for m in extracted_members {
                running_singles.push_back(m);
            }
        }
    }
}

/// Steps a `BatchQwen4Cache` multi-request decode group, demoting a lone survivor back to single.
pub(super) fn step_batched_decode_group(
    engine: &LlmEngine,
    model: &dyn LlmModel,
    mut grp: BatchedDecodeGroup,
    running_singles: &mut VecDeque<ActiveDecodeRequest>,
) -> Option<BatchedDecodeGroup> {
    let Some(q4) = model.as_qwen4() else {
        return Some(grp);
    };
    let trace = &engine.base_state.trace;

    let mut keep_indices = Vec::with_capacity(grp.members.len());
    let mut cancelled_members = Vec::new();
    let mut remaining_members = Vec::with_capacity(grp.members.len());
    for (idx, m) in grp.members.into_iter().enumerate() {
        if m.is_cancelled() {
            cancelled_members.push(m);
        } else {
            keep_indices.push(idx);
            remaining_members.push(m);
        }
    }
    for m in cancelled_members {
        m.flush_and_finish(engine, "cancelled".to_string());
    }
    if remaining_members.is_empty() {
        return None;
    }
    if keep_indices.len() != grp.batch_cache.batch_size()
        && let Err(e) = grp.batch_cache.filter_indices(&keep_indices)
    {
        let msg = format!("BatchQwen4Cache pre-step filter_indices failed: {e}");
        for m in remaining_members {
            fail_active_decode_request(engine, m, MlxError::InvalidArg(msg.clone()));
        }
        return None;
    }
    grp.members = remaining_members;

    let last_toks: Vec<u32> = grp.members.iter().map(|m| m.last_tok).collect();
    let b = grp.members.len();
    if b >= 2 {
        engine.batch_decode_steps.fetch_add(1, Ordering::Relaxed);
    }
    let step_res = (|| -> Result<Vec<u32>, MlxError> {
        let out = q4.forward_tokens_batched(&last_toks, &mut grp.batch_cache, Some(trace))?;
        let mut sampled_arrs = Vec::with_capacity(b);
        for (i, m) in grp.members.iter_mut().enumerate() {
            let row_logits = out.logits.slice_axis(0, i as i32, i as i32 + 1)?;
            let key = m.key_gen.next_key()?;
            let tok_arr = gpu_sample_from_logits(
                &row_logits,
                &m.generated_ids,
                &m.sampling,
                Some(&key),
            )?
            .reshape(&[1])?
            .astype(Dtype::UInt32)?;
            sampled_arrs.push(tok_arr);
        }
        let s_refs: Vec<&MlxArray> = sampled_arrs.iter().collect();
        let all_toks = if b == 1 {
            s_refs[0].clone()
        } else {
            ops::concatenate(&s_refs, 0)?
        };
        eval_and_record_experts(&[&all_toks], &out.expert_indices, trace)?;
        all_toks.to_vec_u32()
    })();

    let next_toks = match step_res {
        Ok(v) => v,
        Err(e) => {
            let msg = format!("BatchQwen4Cache decode step failed: {e}");
            for m in grp.members {
                fail_active_decode_request(engine, m, MlxError::InvalidArg(msg.clone()));
            }
            return None;
        }
    };

    engine.maybe_periodic_cache_sweep(next_toks.len() as u64);

    let budget = q4.config.text_config.indexer_budget as usize;
    let mut survivors = Vec::with_capacity(b);
    let mut survivor_indices = Vec::with_capacity(b);
    for (idx, (mut m, tok)) in grp.members.into_iter().zip(next_toks).enumerate() {
        m.last_tok = tok;
        let cur_pos = grp.batch_cache.row_offsets[idx];
        if let Some(reason) = m.emit_tokens_coalesced(&[tok], &engine.tokenizer) {
            m.flush_and_finish(engine, reason);
        } else if cur_pos >= engine.params.max_context
            || m.generated_ids.len() >= m.effective_max_tokens
        {
            m.flush_and_finish(engine, "length".to_string());
        } else if cur_pos >= budget {
            match grp.batch_cache.extract_row(idx) {
                Ok(extracted) => {
                    m.cache = Box::new(extracted);
                    running_singles.push_back(m);
                }
                Err(e) => fail_active_decode_request(engine, m, e),
            }
        } else {
            survivor_indices.push(idx);
            survivors.push(m);
        }
    }

    if survivors.is_empty() {
        return None;
    }
    if survivor_indices.len() != grp.batch_cache.batch_size()
        && let Err(e) = grp.batch_cache.filter_indices(&survivor_indices)
    {
        let msg = format!("BatchQwen4Cache post-step filter_indices failed: {e}");
        for m in survivors {
            fail_active_decode_request(engine, m, MlxError::InvalidArg(msg.clone()));
        }
        return None;
    }
    grp.members = survivors;
    if grp.members.len() == 1 {
        let mut single = grp.members.into_iter().next().unwrap();
        if let Ok(extracted) = grp.batch_cache.extract_row(0) {
            single.cache = Box::new(extracted);
        }
        running_singles.push_back(single);
        None
    } else {
        Some(grp)
    }
}

pub(super) struct Qwen4PrefillInit {
    pub(super) cache: Box<dyn LlmCache>,
    pub(super) mtp_cache: Option<Vec<QsaCache>>,
    pub(super) dflash_cache: Option<Vec<rumlx_mlx::RotatingKvCache>>,
    pub(super) cached_tokens: usize,
    pub(super) pinned_prefix_blocks: Vec<[u8; 32]>,
    pub(super) prev_last_hc: Option<MlxArray>,
    pub(super) multimodal: Option<MultimodalPrefillContext>,
}

/// Initializes Qwen4's specialized paged prefix cache, MTP/DFlash caches, and M-RoPE context.
/// Returns `Ok(None)` immediately for non-Qwen4 models without mutating `cached_vis_embeds`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_prepare_qwen4_prefill(
    engine: &LlmEngine,
    model: &dyn LlmModel,
    prompt_ids: &[u32],
    extra_key_ranges: &[(usize, usize, [u8; 32])],
    image_pad_token_id: Option<u32>,
    cached_vis_embeds: &mut Vec<MlxArray>,
    grids: &[[i32; 3]],
    params: &LlmEffectiveParams,
) -> Result<Option<Qwen4PrefillInit>, MlxError> {
    let Some(q4) = model.as_qwen4() else {
        return Ok(None);
    };
    let use_dflash = params.dflash_enabled && q4.dflash.is_some();
    let use_mtp = params.mtp_enabled && !use_dflash && q4.mtp.is_some();
    let kv_format = params.effective_kv_format(Some(&q4.config.text_config));
    let k_bits = params.effective_kv_k_bits();
    let v_bits = params.effective_kv_v_bits();

    let mut cache = q4.make_cache_with_format(kv_format, k_bits, v_bits, params.kv_rht);
    cache.set_max_context(params.max_context);
    let _ = cache.reserve_prefill_capacity(
        prompt_ids.len().min(params.max_context),
        1,
        &q4.config.text_config,
        Dtype::BFloat16,
    );

    let mut mtp_cache = if use_mtp {
        q4.make_mtp_cache_with_format(kv_format, k_bits, v_bits, params.kv_rht)
            .map(|mut mc| {
                for c in &mut mc {
                    c.kv.set_max_capacity(Some(params.max_context));
                }
                mc
            })
    } else {
        None
    };
    let dflash_cache = if use_dflash {
        q4.dflash.as_ref().map(|df| df.make_cache())
    } else {
        None
    };

    let mut cached_tokens = 0usize;
    let mut pinned_prefix_blocks = Vec::new();
    let mut prev_last_hc = None;

    if !use_dflash
        && let Some(ref pc) = engine.prefix_cache
    {
        let match_res = pc.lock().match_and_restore(
            prompt_ids,
            extra_key_ranges,
            &mut cache,
            mtp_cache.as_deref_mut(),
        );
        if let Ok(Some(hit)) = match_res {
            if use_mtp && !hit.mtp_restored && hit.matched_tokens < 64 {
                cache.reset();
                if let Some(mc) = mtp_cache.as_deref_mut() {
                    for c in mc.iter_mut() {
                        c.reset();
                    }
                }
            } else {
                cached_tokens = hit.matched_tokens;
                pc.lock().pin_blocks(&hit.block_hashes);
                pinned_prefix_blocks = hit.block_hashes;
                prev_last_hc = hit.restored_last_hc;
                if use_mtp && !hit.mtp_restored {
                    mtp_cache = None;
                }
            }
        }
    }

    let multimodal = if !cached_vis_embeds.is_empty() {
        let pad_id = image_pad_token_id.ok_or_else(|| {
            MlxError::InvalidArg("model chat adapter has no image_pad_token_id".into())
        })?;
        let vt = q4.vision_tower.as_ref().unwrap();
        let visual_embeds =
            assemble_visual_embeds(std::mem::take(cached_vis_embeds), prompt_ids, pad_id)?;
        let mrope = compute_mrope_prefill(
            prompt_ids,
            pad_id,
            grids,
            vt.config.spatial_merge_size,
            q4.config.text_config.rotary_dim() as usize,
            q4.config.text_config.rope_parameters.rope_theta,
            q4.config.text_config.mrope_section_array(),
            q4.config.text_config.rope_parameters.mrope_interleaved,
        )?;
        cache.mrope_position_delta = mrope.mrope_position_delta;
        let vis_cursor = prompt_ids[..cached_tokens]
            .iter()
            .filter(|&&id| id == pad_id)
            .count();
        Some(MultimodalPrefillContext {
            visual_embeds,
            mrope: Some(mrope),
            vis_cursor,
        })
    } else {
        None
    };

    Ok(Some(Qwen4PrefillInit {
        cache: Box::new(cache) as Box<dyn LlmCache>,
        mtp_cache,
        dflash_cache,
        cached_tokens,
        pinned_prefix_blocks,
        prev_last_hc,
        multimodal,
    }))
}

/// Runs one chunked-prefill step on Qwen4's specialized pipeline, returning `Err(pre)` for
/// non-Qwen4 models so the generic prefill path runs untouched.
pub(super) fn try_step_qwen4_prefill_chunk(
    engine: &LlmEngine,
    model: &dyn LlmModel,
    mut pre: PrefillingRequest,
    take: usize,
    is_final: bool,
    chunk_tokens: &[u32],
    logits_mode: LogitsMode,
) -> Result<PrefillStepOutcome, PrefillingRequest> {
    let Some(q4) = model.as_qwen4() else {
        return Err(pre);
    };
    let prompt_len = pre.prompt_ids.len();
    let chunk_size = engine.params.prefill_chunk_size.max(PREFIX_BLOCK_SIZE);
    let trace = &engine.base_state.trace;

    let chunk_res = (|| -> Result<(Option<MlxArray>, MlxArray, Option<MlxArray>), MlxError> {
        let q4_cache = qwen4_cache_mut(pre.cache.as_mut())?;
        let (out, chunk_embeds_opt) = if let Some(mm) = pre.multimodal.as_mut() {
            let pad_id = pre.image_pad_token_id.ok_or_else(|| {
                MlxError::InvalidArg("multimodal prefill missing image_pad_token_id".into())
            })?;
            let chunk_ids_i32: Vec<i32> = chunk_tokens.iter().map(|&t| t as i32).collect();
            let chunk_ids_i64: Vec<i64> = chunk_tokens.iter().map(|&t| t as i64).collect();
            let chunk_ids_arr = MlxArray::from_slice_i32(&chunk_ids_i32, &[1, take as i32])?;
            trace.inc_node(q4.graph_ids.embed);
            let chunk_text_embeds = q4.embed_tokens(&chunk_ids_arr)?;
            let n_chunk_vis = chunk_tokens.iter().filter(|&&id| id == pad_id).count();
            let chunk_embeds = if n_chunk_vis > 0 {
                let vis_slice = mm
                    .visual_embeds
                    .slice_axis(
                        0,
                        mm.vis_cursor as i32,
                        (mm.vis_cursor + n_chunk_vis) as i32,
                    )?
                    .astype(chunk_text_embeds.dtype())?;
                mm.vis_cursor += n_chunk_vis;
                splice_visual_embeddings(&chunk_text_embeds, chunk_tokens, pad_id, &vis_slice)?
            } else {
                chunk_text_embeds
            };
            let mrope = mm.mrope.as_ref().ok_or_else(|| {
                MlxError::InvalidArg("Qwen4 multimodal prefill missing M-RoPE table".into())
            })?;
            let chunk_cos = mrope
                .cos
                .slice_axis(1, pre.cursor as i32, (pre.cursor + take) as i32)?;
            let chunk_sin = mrope
                .sin
                .slice_axis(1, pre.cursor as i32, (pre.cursor + take) as i32)?;
            let out = q4.forward_embeddings_with_logits_mode(
                &chunk_embeds,
                Some(&chunk_ids_i64),
                q4_cache,
                Some((&chunk_cos, &chunk_sin)),
                false,
                logits_mode,
                Some(trace.as_ref()),
            )?;
            (out, Some(chunk_embeds))
        } else {
            let out = q4.forward_tokens_with_logits_mode(
                chunk_tokens,
                q4_cache,
                false,
                logits_mode,
                Some(trace.as_ref()),
            )?;
            (out, None)
        };

        let mtp_topk_opt = if let Some(mc) = pre.mtp_cache.as_mut() {
            prime_mtp_chunk(
                q4,
                mc,
                &out.hc_hidden,
                chunk_tokens,
                chunk_embeds_opt.as_ref(),
                pre.prev_last_hc.take(),
                q4_cache.mrope_position_delta,
                trace,
            )?
        } else {
            None
        };

        let last_h = out
            .hc_hidden
            .slice_axis(1, (take - 1) as i32, take as i32)?;

        let first_tok_arr = if is_final {
            let key = pre.key_gen.next_key()?;
            Some(gpu_sample_from_logits(
                &out.logits,
                &[],
                &pre.sampling,
                Some(&key),
            )?)
        } else {
            None
        };

        let mut extra_experts = out.expert_indices.clone();
        if let (Some(nid), Some(tk)) = (q4.graph_ids.mtp, mtp_topk_opt) {
            extra_experts.push((nid, tk));
        }

        if !is_final {
            let next_start = pre.cursor + take;
            let next_take = compute_prefill_chunk_take(next_start, prompt_len, chunk_size);
            q4.prefetch_ple_next_chunk(
                q4_cache,
                &pre.prompt_ids[next_start..next_start + next_take],
            );
        }

        let mut to_eval: Vec<&MlxArray> = Vec::new();
        to_eval.push(&last_h);
        if let Some(ref ft) = first_tok_arr {
            to_eval.push(ft);
        }
        if let Some(ref df_h) = out.dflash_target_hiddens {
            to_eval.push(df_h);
        }
        q4_cache.collect_eval_arrays(&mut to_eval);
        if let Some(mc) = pre.mtp_cache.as_deref() {
            for c in mc {
                c.collect_eval_arrays(&mut to_eval);
            }
        }
        eval_and_record_experts(&to_eval, &extra_experts, trace)?;

        Ok((first_tok_arr, last_h, out.dflash_target_hiddens))
    })();

    let (first_tok_arr, last_h, dflash_h_opt) = match chunk_res {
        Ok(v) => v,
        Err(e) => {
            fail_prefilling_request(engine, pre, e);
            return Ok(PrefillStepOutcome::Finished);
        }
    };

    if let Some(df_h) = dflash_h_opt {
        pre.dflash_target_chunks.push(df_h);
    }
    pre.cursor += take;
    pre.prev_last_hc = Some(last_h.clone());

    if pre.cursor > pre.cached_tokens
        && (pre.cursor.is_multiple_of(PREFIX_BLOCK_SIZE) || is_final)
        && let Some(ref pc) = engine.prefix_cache
        && let Ok(q4_cache) = qwen4_cache(pre.cache.as_ref())
    {
        let _ = pc.lock().store_from_cache(
            &pre.prompt_ids[..pre.cursor],
            &pre.extra_key_ranges,
            q4_cache,
            pre.mtp_cache.as_deref(),
            Some(&last_h),
            &q4.config.text_config,
        );
    }

    if !is_final {
        return Ok(PrefillStepOutcome::MoreChunks(Box::new(pre)));
    }

    let first_tok = match first_tok_arr.unwrap().item_u32() {
        Ok(t) => t,
        Err(e) => {
            fail_prefilling_request(engine, pre, e);
            return Ok(PrefillStepOutcome::Finished);
        }
    };

    let prefill_elapsed = pre.t_start.elapsed().as_secs_f64();
    let ttft_ms = prefill_elapsed * 1000.0;
    let computed_prompt_tokens = prompt_len.saturating_sub(pre.cached_tokens).max(1);
    let prefill_tok_s = if prefill_elapsed > 1e-6 {
        (computed_prompt_tokens as f64) / prefill_elapsed
    } else {
        0.0
    };

    let mode = if pre.dflash_cache.take().is_some()
        && let Some(df) = q4.dflash.as_ref()
    {
        let refs: Vec<&MlxArray> = pre.dflash_target_chunks.iter().collect();
        let target_cat = if refs.len() == 1 {
            refs[0].clone()
        } else {
            match ops::concatenate(&refs, 1) {
                Ok(c) => c,
                Err(e) => {
                    fail_prefilling_request(engine, pre, e);
                    return Ok(PrefillStepOutcome::Finished);
                }
            }
        };
        let draft_vocab = engine.draft_vocabulary.lock().clone();
        let turbo = match DFlashTurboSession::new(df, draft_vocab, target_cat.dtype()) {
            Ok(t) => t,
            Err(e) => {
                fail_prefilling_request(engine, pre, e);
                return Ok(PrefillStepOutcome::Finished);
            }
        };
        let causal_max_draft = df.default_causal_block_size().saturating_sub(1).max(1);
        SpeculativeRound::qwen4_dflash(Box::new(turbo), Some(target_cat), causal_max_draft)
    } else if let Some(mc) = pre.mtp_cache.take() {
        SpeculativeRound::qwen4_mtp(mc, last_h, engine.params.num_draft_tokens)
    } else {
        SpeculativeRound::standard()
    };

    Ok(finalize_prefill_to_active(
        engine,
        pre,
        first_tok,
        prefill_tok_s,
        ttft_ms,
        mode,
    ))
}

/// Primes the 1-layer hybrid MTP cache incrementally across prefill chunks using `prev_last_hc`.
#[allow(clippy::too_many_arguments)]
fn prime_mtp_chunk(
    model: &Qwen4Model,
    mtp_cache: &mut [QsaCache],
    chunk_hc_hidden: &MlxArray,
    chunk_tokens: &[u32],
    chunk_embeds_opt: Option<&MlxArray>,
    prev_last_hc: Option<MlxArray>,
    mrope_position_delta: i32,
    trace: &TraceRegistry,
) -> Result<Option<MlxArray>, MlxError> {
    let Some(mtp) = model.mtp.as_ref() else {
        return Ok(None);
    };
    let take = chunk_tokens.len();
    if let Some(prev_h) = prev_last_hc {
        let sync_h = if take > 1 {
            let tail_h = chunk_hc_hidden.slice_axis(1, 0, (take - 1) as i32)?;
            ops::concatenate(&[&prev_h, &tail_h], 1)?
        } else {
            prev_h
        };
        let emb = match chunk_embeds_opt {
            Some(ce) => ce.clone(),
            None => {
                let ids_i32: Vec<i32> = chunk_tokens.iter().map(|&t| t as i32).collect();
                let ids_arr = MlxArray::from_slice_i32(&ids_i32, &[1, take as i32])?;
                model.embed_tokens(&ids_arr)?
            }
        };
        let (_, _, tk) = mtp.forward_with_last_only(
            &sync_h,
            &emb,
            mtp_cache,
            mrope_position_delta,
            true,
            Some(trace),
            model.graph_ids.mtp,
        )?;
        Ok(tk)
    } else if take > 1 {
        let sync_h = chunk_hc_hidden.slice_axis(1, 0, (take - 1) as i32)?;
        let emb = match chunk_embeds_opt {
            Some(ce) => ce.slice_axis(1, 1, take as i32)?,
            None => {
                let ids_i32: Vec<i32> = chunk_tokens[1..].iter().map(|&t| t as i32).collect();
                let ids_arr = MlxArray::from_slice_i32(&ids_i32, &[1, (take - 1) as i32])?;
                model.embed_tokens(&ids_arr)?
            }
        };
        let (_, _, tk) = mtp.forward_with_last_only(
            &sync_h,
            &emb,
            mtp_cache,
            mrope_position_delta,
            true,
            Some(trace),
            model.graph_ids.mtp,
        )?;
        Ok(tk)
    } else {
        Ok(None)
    }
}

/// Replaces `<|image_pad|>` rows in `text_embeds` (`[1, L, H]`) with `visual_embeds` (`[N_vis, H]`).
fn splice_visual_embeddings(
    text_embeds: &MlxArray,
    input_ids: &[u32],
    image_token_id: u32,
    visual_embeds: &MlxArray,
) -> Result<MlxArray, MlxError> {
    let seq_len = input_ids.len();
    let hidden = text_embeds.dim(2);
    let n_vis = visual_embeds.dim(0) as usize;
    let pad_positions: Vec<usize> = input_ids
        .iter()
        .enumerate()
        .filter_map(|(i, &id)| (id == image_token_id).then_some(i))
        .collect();
    if pad_positions.len() != n_vis {
        return Err(MlxError::ShapeMismatch(format!(
            "image_pad token count ({}) != visual_embeds rows ({n_vis})",
            pad_positions.len()
        )));
    }
    if n_vis == 0 {
        return Ok(text_embeds.clone());
    }

    let mut segments: Vec<MlxArray> = Vec::new();
    let mut text_cursor = 0usize;
    let mut vis_cursor = 0usize;

    let mut i = 0usize;
    while i < pad_positions.len() {
        let run_start = pad_positions[i];
        let mut run_len = 1usize;
        while i + run_len < pad_positions.len() && pad_positions[i + run_len] == run_start + run_len
        {
            run_len += 1;
        }
        if run_start > text_cursor {
            segments.push(text_embeds.slice_axis(1, text_cursor as i32, run_start as i32)?);
        }
        let vis_slice = visual_embeds
            .slice_axis(0, vis_cursor as i32, (vis_cursor + run_len) as i32)?
            .reshape(&[1, run_len as i32, hidden])?;
        segments.push(vis_slice);
        text_cursor = run_start + run_len;
        vis_cursor += run_len;
        i += run_len;
    }
    if text_cursor < seq_len {
        segments.push(text_embeds.slice_axis(1, text_cursor as i32, seq_len as i32)?);
    }

    let refs: Vec<&MlxArray> = segments.iter().collect();
    ops::concatenate(&refs, 1)
}
