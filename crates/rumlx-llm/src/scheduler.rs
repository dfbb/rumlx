//! Iteration-level Continuous Batching MLX GPU scheduler with:
//! - GPU-resident sampling & penalties (`gpu_sample`, `gpu_sample_with_density`, `CompiledFn`) (P0-6, P0-14)
//! - Async zero-blocking MTP pipeline (fused replay+step-0 draft, GPU-resident draft chain,
//!   1-`eval` GPU greedy & stochastic rejection/residual/bonus verify, `async_eval` SSE overlap) (P0-7)
//! - Adaptive `DepthController` (P1-5), 3-gram `ContextCopy` prompt lookup (P1-7), and
//!   optional `DFlash2DraftModel` parallel block drafter (P1-8)
//! - `BlockPagedPrefixCache` (RAM + optional SSD tier) + `VisionFeatureCache` + SSD PLE
//!   lookahead prefetch + `safe_clear_cache` / `eval_with_retry` memory governance (P0-8/10/11, P1-4/9/10)
//! - Per-request `request_id` cancellation tokens, 3-queue (`waiting`/`prefilling`/`running`)
//!   iteration-level scheduling, `DecodeFairnessGate` debt system, and `BatchQwen4Cache`
//!   (`BatchKvCache`) concurrent multi-request decoding (P0-13, P1-11)
//! - Zero-leak `StopSequenceMatcher` + MTP coalesced `GenerationEvent::Delta` emission (P2-8)

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use parking_lot::Mutex;
use rumlx_core::{EngineStats, TraceRegistry};
use rumlx_mlx::kernels::{
    GpuSamplingConfig, apply_min_p, apply_presence_frequency_penalty, apply_repetition_penalty,
    apply_top_k, apply_top_p, gpu_sample, gpu_sample_with_density,
};
use rumlx_mlx::{
    CompiledFn, Dtype, MlxArray, MlxError, MlxGpuExecutor, MoeLayer, QmmDispatchMode,
    RotatingKvCache, async_eval, eval_with_retry, ops, safe_clear_cache, with_qmm_dispatch_mode,
};
use rumlx_server::WorkerServerState;
use serde_json::json;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};

use crate::cache::{
    BlockPagedPrefixCache, DEFAULT_VISION_CACHE_MAX_ENTRIES, DEFAULT_VISION_CACHE_RAM_BYTES,
    DEFAULT_VISION_CACHE_SSD_BYTES, DeltaNetSidecarDtype, PREFIX_BLOCK_SIZE, PendingMtpCatchup,
    PrefixCacheStats, Qwen4SpeculativeWindow, VisionCacheStats, VisionFeatureCache,
};
use crate::config::LlmEffectiveParams;
use crate::qwen4::dflash::DFlashConfidenceSizer;
use crate::qwen4::model::{BatchQwen4Cache, LogitsMode, Qwen4Cache, Qwen4Model};
use crate::qwen4::mtp::MtpStep0Snapshot;
use crate::qwen4::qsa::QsaCache;
use crate::qwen4::vision::{MRopePrefillData, compute_mrope_prefill, preprocess_image_bytes};
pub use crate::speculative::ContextCopy;
use crate::speculative::{
    BatchPolicy, COARSE_HEAD_DEFAULT_TOPK, CoarseDraftHead, DFlashTurboDraft, DFlashTurboSession,
    DraftVocabulary, ENTER_MATCH, LightningMtpCoordinator, LightningMtpVerifyRequest, MAX_COPY,
    ParkMemory, max_speculative_batch_size,
};
use crate::tokenizer::{
    ChatMessage, ChatOptions, ChatPart, IncrementalTokenDecoder, Qwen4Tokenizer, StreamingDelta,
    ToolDefinition,
};
use crate::traits::{
    ChatResponseParser, GenericDraftDensity, LlmCache, LlmModel, ModelChatAdapter,
    SpeculativeDraftState,
};

/// Temperature threshold at or below which greedy argmax sampling is used.
const GREEDY_TEMP_EPS: f32 = 1e-5;

/// Periodic safe Metal cache sweep cadence (in decoded tokens) to prevent allocator bloat (P0-8).
const SAFE_CLEAR_CACHE_TOKEN_INTERVAL: u64 = 1024;

// ============================================================================
// 1. Sampling Configuration, Compiled Log-Density & Pure-GPU Sampling (P0-6, P0-14)
// ============================================================================

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// Number of most-recent generated tokens considered for repetition/presence/frequency
    /// penalties (`0` = full generated history).
    pub repetition_context_size: usize,
    pub max_tokens: usize,
    pub seed: Option<u64>,
    pub stop_token_ids: Vec<u32>,
    pub stop_sequences: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_context_size: 0,
            max_tokens: 2048,
            seed: None,
            // Stop tokens are supplied by the active model's `ModelChatAdapter::stop_token_ids()`.
            stop_token_ids: Vec::new(),
            stop_sequences: Vec::new(),
        }
    }
}

impl SamplingParams {
    pub fn is_greedy(&self) -> bool {
        self.temperature <= GREEDY_TEMP_EPS
    }

    pub fn has_penalties(&self) -> bool {
        (self.repetition_penalty - 1.0).abs() >= 1e-6
            || self.presence_penalty.abs() >= 1e-7
            || self.frequency_penalty.abs() >= 1e-7
    }

    pub fn to_gpu_config(&self) -> GpuSamplingConfig {
        GpuSamplingConfig {
            temperature: if self.is_greedy() {
                0.0
            } else {
                self.temperature
            },
            top_k: self.top_k.min(i32::MAX as usize) as i32,
            top_p: self.top_p,
            min_p: self.min_p,
            min_tokens_to_keep: 1,
            repetition_penalty: self.repetition_penalty,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
        }
    }
}

/// Deterministic counter-based seed generator producing independent MLX PRNG keys.
#[derive(Debug, Clone)]
struct GpuKeyGen {
    seed: u64,
    step: u64,
}

impl GpuKeyGen {
    fn new(seed: u64) -> Self {
        Self { seed, step: 0 }
    }

    fn next_key(&mut self) -> Result<MlxArray, MlxError> {
        self.step = self.step.wrapping_add(1);
        let mixed = self
            .seed
            .wrapping_add(self.step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut z = mixed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ops::random_key(z ^ (z >> 31))
    }
}

/// Shapeless-compiled GPU log-softmax (`logits -> log_softmax(logits_f32)`), safe across
/// arbitrary `[..., V]` shapes with zero state leakage (P0-6).
fn compiled_log_softmax_fn() -> Result<&'static CompiledFn, MlxError> {
    static CELL: OnceLock<Result<CompiledFn, String>> = OnceLock::new();
    let res = CELL.get_or_init(|| {
        CompiledFn::compile_shapeless(|inputs| {
            let f = inputs[0].astype(Dtype::Float32)?;
            let lse = ops::logsumexp_axis(&f, -1, true)?;
            Ok(vec![f.sub(&lse)?])
        })
        .map_err(|e| e.to_string())
    });
    res.as_ref().map_err(|e| MlxError::CApi(e.clone()))
}

fn penalty_window(history: &[u32], ctx_size: usize) -> &[u32] {
    if ctx_size > 0 && history.len() > ctx_size {
        &history[history.len() - ctx_size..]
    } else {
        history
    }
}

fn history_slice_to_gpu(history: &[u32], ctx_size: usize) -> Result<Option<MlxArray>, MlxError> {
    let win = penalty_window(history, ctx_size);
    if win.is_empty() {
        return Ok(None);
    }
    let i32_ids: Vec<i32> = win.iter().map(|&t| t as i32).collect();
    Ok(Some(MlxArray::from_slice_i32(
        &i32_ids,
        &[i32_ids.len() as i32],
    )?))
}

fn concat_gpu_history(
    base: Option<&MlxArray>,
    extra: &[MlxArray],
    ctx_size: usize,
) -> Result<Option<MlxArray>, MlxError> {
    if base.is_none() && extra.is_empty() {
        return Ok(None);
    }
    let mut parts: Vec<MlxArray> = Vec::with_capacity(1 + extra.len());
    if let Some(b) = base {
        parts.push(b.reshape(&[b.size() as i32])?.astype(Dtype::Int32)?);
    }
    for e in extra {
        parts.push(e.reshape(&[e.size() as i32])?.astype(Dtype::Int32)?);
    }
    let refs: Vec<&MlxArray> = parts.iter().collect();
    let mut combined = if refs.len() == 1 {
        refs[0].clone()
    } else {
        ops::concatenate(&refs, 0)?
    };
    if ctx_size > 0 && (combined.dim(0) as usize) > ctx_size {
        let len = combined.dim(0);
        combined = combined.slice_axis(0, len - ctx_size as i32, len)?;
    }
    Ok(Some(combined))
}

/// Applies GPU penalties + temperature/top_p/min_p/top_k filters and returns the exact
/// normalized sampling log-density `[..., V]` (used by full-vocab GPU MTP verification).
fn gpu_normalized_sampling_log_density(
    logits: &MlxArray,
    history_gpu: Option<&MlxArray>,
    cfg: &GpuSamplingConfig,
) -> Result<MlxArray, MlxError> {
    let mut cur = logits.clone();
    if let Some(hist) = history_gpu {
        if (cfg.repetition_penalty - 1.0).abs() >= 1e-6 {
            cur = apply_repetition_penalty(&cur, hist, cfg.repetition_penalty)?;
        }
        if cfg.presence_penalty.abs() >= 1e-7 || cfg.frequency_penalty.abs() >= 1e-7 {
            cur = apply_presence_frequency_penalty(
                &cur,
                hist,
                cfg.presence_penalty,
                cfg.frequency_penalty,
            )?;
        }
    }
    let vocab = *cur.shape().last().unwrap_or(&0);
    let mut logprobs = compiled_log_softmax_fn()?.call_one(&[&cur])?;
    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        logprobs = apply_top_p(&logprobs, cfg.top_p)?;
    }
    if cfg.min_p > 0.0 {
        logprobs = apply_min_p(&logprobs, cfg.min_p, cfg.min_tokens_to_keep.max(1))?;
    }
    if cfg.top_k > 0 && cfg.top_k < vocab {
        logprobs = apply_top_k(&logprobs, cfg.top_k)?;
    }
    let scaled = logprobs.mul(&MlxArray::from_f32(1.0 / cfg.temperature.max(1e-6)))?;
    let norm_lse = ops::logsumexp_axis(&scaled, -1, true)?;
    scaled.sub(&norm_lse)
}

/// Public GPU-resident token sampler for `[1, 1, V]`, `[B, V]`, or `[V]` logits (P0-14).
///
/// Executes penalties (`repetition_penalty`, `presence_penalty`, `frequency_penalty`) and
/// `temperature`/`top_k`/`top_p`/`min_p` filtering completely on GPU without copying the
/// 248k-vocab FP32 logits vector to host memory.
pub fn gpu_sample_from_logits(
    logits: &MlxArray,
    history: &[u32],
    params: &SamplingParams,
    rng_key: Option<&MlxArray>,
) -> Result<MlxArray, MlxError> {
    let shape = logits.shape();
    let vocab = *shape
        .last()
        .ok_or_else(|| MlxError::ShapeMismatch("empty logits tensor".into()))?;
    let flat = if shape.len() == 3 && shape[0] == 1 && shape[1] == 1 {
        logits.reshape(&[vocab])?
    } else if shape.len() == 3 && shape[1] == 1 {
        logits.reshape(&[shape[0], vocab])?
    } else {
        logits.clone()
    };
    let hist_gpu = if params.has_penalties() {
        history_slice_to_gpu(history, params.repetition_context_size)?
    } else {
        None
    };
    let cfg = params.to_gpu_config();
    gpu_sample(&flat, hist_gpu.as_ref(), &cfg, rng_key)
}

/// Samples a single token (`[1]` `UInt32`) + optional sampling density for GPU MTP verification.
#[derive(Debug, Clone)]
enum DraftDensityGpu {
    Greedy,
    TopK { ids: MlxArray, log_density: MlxArray },
    Full { log_density: MlxArray },
}

fn gpu_sample_1tok_for_mtp(
    logits_1_1_v: &MlxArray,
    history_gpu: Option<&MlxArray>,
    params: &SamplingParams,
    rng_key: &MlxArray,
) -> Result<(MlxArray, DraftDensityGpu), MlxError> {
    let vocab = *logits_1_1_v.shape().last().unwrap();
    let logits_1v = logits_1_1_v.reshape(&[1, vocab])?;
    let cfg = params.to_gpu_config();
    if params.is_greedy() {
        let tok = gpu_sample(&logits_1v, history_gpu, &cfg, None)?.reshape(&[1])?;
        return Ok((tok, DraftDensityGpu::Greedy));
    }
    let res = gpu_sample_with_density(&logits_1v, history_gpu, &cfg, Some(rng_key))?;
    let tok = res.tokens.reshape(&[1])?;
    if let (Some(ids), Some(ld)) = (res.topk_ids, res.topk_log_density) {
        Ok((
            tok,
            DraftDensityGpu::TopK {
                ids,
                log_density: ld,
            },
        ))
    } else if let Some(full_ld) = res.full_log_density {
        Ok((tok, DraftDensityGpu::Full { log_density: full_ld }))
    } else {
        let full_ld = gpu_normalized_sampling_log_density(&logits_1v, history_gpu, &cfg)?;
        Ok((tok, DraftDensityGpu::Full { log_density: full_ld }))
    }
}

/// Normalizes a per-step draft density tensor with redundant leading `1` dimensions
/// (e.g. `[K]`, `[1, K]`, `[1, 1, K]`) into canonical `[1, K]` while strictly validating
/// element count and leading dimensions.
fn normalize_draft_row_2d(
    arr: &MlxArray,
    expected_cols: Option<i32>,
    label: &str,
) -> Result<MlxArray, MlxError> {
    let shape = arr.shape();
    if shape.is_empty() {
        return Err(MlxError::ShapeMismatch(format!(
            "{label}: empty draft density tensor"
        )));
    }
    let cols = *shape.last().unwrap();
    if cols <= 0 {
        return Err(MlxError::ShapeMismatch(format!(
            "{label}: invalid trailing dim {cols} in shape {shape:?}"
        )));
    }
    let lead_prod: usize = shape[..shape.len() - 1]
        .iter()
        .try_fold(1usize, |acc, &d| {
            if d <= 0 {
                None
            } else {
                acc.checked_mul(d as usize)
            }
        })
        .ok_or_else(|| {
            MlxError::ShapeMismatch(format!("{label}: invalid leading dims in shape {shape:?}"))
        })?;
    if lead_prod != 1 || arr.size() != cols as usize {
        return Err(MlxError::ShapeMismatch(format!(
            "{label}: expected single-step row with leading product 1 and {cols} elements, got shape {shape:?} (size={})",
            arr.size()
        )));
    }
    if let Some(exp) = expected_cols
        && cols != exp
    {
        return Err(MlxError::ShapeMismatch(format!(
            "{label}: expected trailing dim {exp}, got {cols} (shape {shape:?})"
        )));
    }
    if shape.len() == 2 && shape[0] == 1 {
        Ok(arr.clone())
    } else {
        arr.reshape(&[1, cols])
    }
}

fn normalize_topk_density_step(
    ids: &MlxArray,
    log_density: &MlxArray,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let ids_2d = normalize_draft_row_2d(ids, None, "draft topk_ids")?;
    let k = ids_2d.dim(1);
    let ld_2d = normalize_draft_row_2d(log_density, Some(k), "draft topk_log_density")?
        .astype(Dtype::Float32)?;
    Ok((ids_2d, ld_2d))
}

/// Pure-GPU speculative verification (BOTH greedy and lossless stochastic rejection +
/// residual `max(p - q, 0)` + bonus sampling) returning ONE tiny `Int32[2]` array
/// `[n_accepted, final_tok]` (8 bytes readback, zero 4–9 MB F32 logits host copy!) (P0-7).
#[allow(clippy::too_many_arguments)]
fn gpu_verify_speculative_round(
    verify_logits: &MlxArray, // [1, draft_k + 1, V]
    draft_tok_arrs: &[MlxArray],
    draft_densities: &[DraftDensityGpu],
    base_history: &[u32],
    params: &SamplingParams,
    key_gen: &mut GpuKeyGen,
) -> Result<MlxArray, MlxError> {
    let draft_k = draft_tok_arrs.len();
    let draft_k_i32 = draft_k as i32;
    let vocab = verify_logits.dim(2);
    let logits_2d = verify_logits.reshape(&[draft_k_i32 + 1, vocab])?;
    let cfg = params.to_gpu_config();
    let has_penalties = params.has_penalties();
    let base_hist_gpu = if has_penalties {
        history_slice_to_gpu(base_history, params.repetition_context_size)?
    } else {
        None
    };

    let d_refs: Vec<&MlxArray> = draft_tok_arrs.iter().collect();
    let draft_toks_i32 = if d_refs.len() == 1 {
        d_refs[0].reshape(&[1])?.astype(Dtype::Int32)?
    } else {
        ops::concatenate(&d_refs, 0)?
            .reshape(&[draft_k_i32])?
            .astype(Dtype::Int32)?
    };

    // ------------------------------------------------------------------
    // Path A: Pure-GPU Greedy Verify (with or without per-step penalties)
    // ------------------------------------------------------------------
    if params.is_greedy() {
        let target_toks_i32 = if !has_penalties {
            ops::argmax_axis(&logits_2d, -1, false)?
                .reshape(&[draft_k_i32 + 1])?
                .astype(Dtype::Int32)?
        } else {
            // Exact per-position history `base_history ∪ draft_toks[0..i]` on GPU!
            let mut per_pos = Vec::with_capacity(draft_k + 1);
            for i in 0..=draft_k {
                let row = logits_2d.slice_axis(0, i as i32, i as i32 + 1)?;
                let hist_i = concat_gpu_history(
                    base_hist_gpu.as_ref(),
                    &draft_tok_arrs[..i],
                    params.repetition_context_size,
                )?;
                let tok_i = gpu_sample(&row, hist_i.as_ref(), &cfg, None)?
                    .reshape(&[1])?
                    .astype(Dtype::Int32)?;
                per_pos.push(tok_i);
            }
            let p_refs: Vec<&MlxArray> = per_pos.iter().collect();
            ops::concatenate(&p_refs, 0)?
        };

        let target_prefix = target_toks_i32.slice_axis(0, 0, draft_k_i32)?;
        let accept_mask = ops::equal(&draft_toks_i32, &target_prefix)?;
        let rejected_i32 = ops::logical_not(&accept_mask)?.astype(Dtype::Int32)?;
        let prefix_rejects = ops::cumsum(&rejected_i32, 0, false, true)?;
        let still_ok = ops::equal(&prefix_rejects, &MlxArray::from_i32(0))?.astype(Dtype::Int32)?;
        let n_accepted = still_ok.sum_axis(0, false)?.reshape(&[1])?;
        let final_tok = ops::take_axis(&target_toks_i32, &n_accepted, 0)?.reshape(&[1])?;
        return ops::concatenate(&[&n_accepted, &final_tok], 0);
    }

    // ------------------------------------------------------------------
    // Path B: Pure-GPU Lossless Stochastic Verify (Rejection + Residual + Bonus)
    // ------------------------------------------------------------------
    if draft_densities.len() != draft_k {
        return Err(MlxError::ShapeMismatch(format!(
            "gpu_verify_speculative_round: draft_densities.len() ({}) != draft_k ({draft_k})",
            draft_densities.len()
        )));
    }

    let all_topk = !draft_densities.is_empty()
        && draft_densities
            .iter()
            .all(|d| matches!(d, DraftDensityGpu::TopK { .. }));

    let zero = MlxArray::from_f32(0.0);
    let one = MlxArray::from_f32(1.0);
    let tiny = MlxArray::from_f32(1e-30);
    let eps_sum = MlxArray::from_f32(1e-12);
    let eps_log = MlxArray::from_f32(1e-38);

    // Bonus token at position `draft_k`
    let bonus_row = logits_2d.slice_axis(0, draft_k_i32, draft_k_i32 + 1)?;
    let bonus_hist = if has_penalties {
        concat_gpu_history(
            base_hist_gpu.as_ref(),
            draft_tok_arrs,
            params.repetition_context_size,
        )?
    } else {
        None
    };
    let bonus_key = key_gen.next_key()?;
    let bonus_tok = gpu_sample(&bonus_row, bonus_hist.as_ref(), &cfg, Some(&bonus_key))?
        .reshape(&[1])?
        .astype(Dtype::Int32)?;

    let u_key = key_gen.next_key()?;
    let res_key = key_gen.next_key()?;
    let u = ops::random_uniform(&zero, &one, &[draft_k_i32], Dtype::Float32, Some(&u_key))?;
    let d_col = draft_toks_i32.reshape(&[draft_k_i32, 1])?;

    let target_uses_topk = cfg.top_k > 0
        && cfg.top_k <= 64
        && cfg.top_k < vocab
        && cfg.min_tokens_to_keep <= 1
        && rumlx_mlx::metal_is_available();

    // Normalize compact TopK rows to `[1, K]` and verify homogeneous K across steps before
    // entering the compact `[D, K]` Metal path (fall back to full-vocab if K varies per step).
    let normalized_topk_pair = if all_topk && target_uses_topk {
        let mut norm_ids: Vec<MlxArray> = Vec::with_capacity(draft_k);
        let mut norm_lds: Vec<MlxArray> = Vec::with_capacity(draft_k);
        let mut common_k: Option<i32> = None;
        let mut homogeneous = true;
        for d in draft_densities {
            if let DraftDensityGpu::TopK { ids, log_density } = d {
                let (ids_2d, ld_2d) = normalize_topk_density_step(ids, log_density)?;
                let k_step = ids_2d.dim(1);
                match common_k {
                    None => common_k = Some(k_step),
                    Some(prev) if prev != k_step => homogeneous = false,
                    _ => {}
                }
                norm_ids.push(ids_2d);
                norm_lds.push(ld_2d);
            }
        }
        if homogeneous && !norm_ids.is_empty() {
            Some((norm_ids, norm_lds))
        } else {
            None
        }
    } else {
        None
    };

    let (p_d, q_d, corr_toks) = if let Some((norm_ids, norm_lds)) = normalized_topk_pair {
        // Compact [draft_k, top_k] Metal path (top_k <= 64): zero 248k dense allocations!
        let q_ids_refs: Vec<&MlxArray> = norm_ids.iter().collect();
        let q_ld_refs: Vec<&MlxArray> = norm_lds.iter().collect();
        let q_ids = if draft_k == 1 {
            q_ids_refs[0].clone()
        } else {
            ops::concatenate(&q_ids_refs, 0)?
        };
        let q_ld = if draft_k == 1 {
            q_ld_refs[0].clone()
        } else {
            ops::concatenate(&q_ld_refs, 0)?
        };
        let q_top = q_ids.dim(1);

        let (p_ids, p_ld) = if !has_penalties {
            let prefix_logits = logits_2d.slice_axis(0, 0, draft_k_i32)?;
            let dummy_key = key_gen.next_key()?;
            let res = gpu_sample_with_density(&prefix_logits, None, &cfg, Some(&dummy_key))?;
            (
                res.topk_ids.expect("topk path active"),
                res.topk_log_density.expect("topk path active"),
            )
        } else {
            let mut p_id_rows = Vec::with_capacity(draft_k);
            let mut p_ld_rows = Vec::with_capacity(draft_k);
            for i in 0..draft_k {
                let row = logits_2d.slice_axis(0, i as i32, i as i32 + 1)?;
                let hist_i = concat_gpu_history(
                    base_hist_gpu.as_ref(),
                    &draft_tok_arrs[..i],
                    params.repetition_context_size,
                )?;
                let k_i = key_gen.next_key()?;
                let res =
                    gpu_sample_with_density(&row, hist_i.as_ref(), &cfg, Some(&k_i))?;
                p_id_rows.push(res.topk_ids.expect("topk path active"));
                p_ld_rows.push(res.topk_log_density.expect("topk path active"));
            }
            let id_refs: Vec<&MlxArray> = p_id_rows.iter().collect();
            let ld_refs: Vec<&MlxArray> = p_ld_rows.iter().collect();
            let p_ids_cat = if draft_k == 1 {
                id_refs[0].clone()
            } else {
                ops::concatenate(&id_refs, 0)?
            };
            let p_ld_cat = if draft_k == 1 {
                ld_refs[0].clone()
            } else {
                ops::concatenate(&ld_refs, 0)?
            };
            (p_ids_cat, p_ld_cat)
        };
        let p_top = p_ids.dim(1);

        let p_prob = ops::exp(&p_ld)?;
        let q_prob = ops::exp(&q_ld)?;
        let q_d = ops::where_cond(&ops::equal(&q_ids, &d_col)?, &q_prob, &zero)?
            .sum_axis(-1, false)?;
        let p_d = ops::where_cond(&ops::equal(&p_ids, &d_col)?, &p_prob, &zero)?
            .sum_axis(-1, false)?;

        // Residual max(p(x) - q(x), 0) over top_k candidates: [draft_k, p_top, q_top]
        let match_mat = ops::equal(
            &p_ids.reshape(&[draft_k_i32, p_top, 1])?,
            &q_ids.reshape(&[draft_k_i32, 1, q_top])?,
        )?;
        let q_at_p = ops::where_cond(
            &match_mat,
            &q_prob.reshape(&[draft_k_i32, 1, q_top])?,
            &zero,
        )?
        .sum_axis(-1, false)?;
        let res = ops::maximum(&p_prob.sub(&q_at_p)?, &zero)?;
        let res_sum = res.sum_axis(-1, true)?;
        let res_probs = ops::where_cond(
            &ops::greater(&res_sum, &eps_sum)?,
            &res.div(&ops::maximum(&res_sum, &eps_sum)?)?,
            &p_prob,
        )?;
        let res_log = ops::log(&ops::maximum(&res_probs, &eps_log)?)?;
        let res_slot = ops::random_categorical(&res_log, -1, Some(&res_key))?
            .reshape(&[draft_k_i32, 1])?;
        let corr_toks = ops::take_along_axis(&p_ids, &res_slot, -1)?
            .reshape(&[draft_k_i32])?
            .astype(Dtype::Int32)?;
        (p_d, q_d, corr_toks)
    } else {
        // Full-vocab pure-GPU fallback (top_k == 0 or top_k > 64)
        let mut q_ld_list = Vec::with_capacity(draft_k);
        for (step_idx, d) in draft_densities.iter().enumerate() {
            match d {
                DraftDensityGpu::Full { log_density } => {
                    let full_2d =
                        normalize_draft_row_2d(log_density, Some(vocab), "draft full_log_density")?
                            .astype(Dtype::Float32)?;
                    q_ld_list.push(full_2d);
                }
                DraftDensityGpu::TopK { ids, log_density } => {
                    let (ids_2d, ld_2d) = normalize_topk_density_step(ids, log_density)?;
                    let full_neg_inf =
                        MlxArray::full(&[1, vocab], f32::NEG_INFINITY, Dtype::Float32)?;
                    q_ld_list.push(ops::put_along_axis(&full_neg_inf, &ids_2d, &ld_2d, -1)?);
                }
                DraftDensityGpu::Greedy => {
                    // Dirac proposal distribution `q(d) = 1.0` (`log q(d) = 0.0`, `-inf` elsewhere):
                    // exact acceptance rate `min(1, p(d)/1) = p(d)` and residual zeroes out `d`,
                    // preserving lossless target sampling distribution `p`!
                    let full_neg_inf =
                        MlxArray::full(&[1, vocab], f32::NEG_INFINITY, Dtype::Float32)?;
                    let tok_idx = draft_tok_arrs[step_idx]
                        .reshape(&[1, 1])?
                        .astype(Dtype::Int32)?;
                    let zero_val = MlxArray::full(&[1, 1], 0.0f32, Dtype::Float32)?;
                    q_ld_list.push(ops::put_along_axis(&full_neg_inf, &tok_idx, &zero_val, -1)?);
                }
            }
        }
        let q_refs: Vec<&MlxArray> = q_ld_list.iter().collect();
        let q_ld = if draft_k == 1 {
            q_refs[0].clone()
        } else {
            ops::concatenate(&q_refs, 0)?
        };

        let p_ld = if !has_penalties {
            let prefix_logits = logits_2d.slice_axis(0, 0, draft_k_i32)?;
            gpu_normalized_sampling_log_density(&prefix_logits, None, &cfg)?
        } else {
            let mut rows = Vec::with_capacity(draft_k);
            for i in 0..draft_k {
                let row = logits_2d.slice_axis(0, i as i32, i as i32 + 1)?;
                let hist_i = concat_gpu_history(
                    base_hist_gpu.as_ref(),
                    &draft_tok_arrs[..i],
                    params.repetition_context_size,
                )?;
                rows.push(gpu_normalized_sampling_log_density(
                    &row,
                    hist_i.as_ref(),
                    &cfg,
                )?);
            }
            let r_refs: Vec<&MlxArray> = rows.iter().collect();
            if draft_k == 1 {
                r_refs[0].clone()
            } else {
                ops::concatenate(&r_refs, 0)?
            }
        };

        let p_prob = ops::exp(&p_ld)?;
        let q_prob = ops::exp(&q_ld)?;
        let p_d = ops::take_along_axis(&p_prob, &d_col, -1)?.reshape(&[draft_k_i32])?;
        let q_d = ops::take_along_axis(&q_prob, &d_col, -1)?.reshape(&[draft_k_i32])?;
        let res = ops::maximum(&p_prob.sub(&q_prob)?, &zero)?;
        let res_sum = res.sum_axis(-1, true)?;
        let res_probs = ops::where_cond(
            &ops::greater(&res_sum, &eps_sum)?,
            &res.div(&ops::maximum(&res_sum, &eps_sum)?)?,
            &p_prob,
        )?;
        let res_log = ops::log(&ops::maximum(&res_probs, &eps_log)?)?;
        let corr_toks = ops::random_categorical(&res_log, -1, Some(&res_key))?
            .reshape(&[draft_k_i32])?
            .astype(Dtype::Int32)?;
        (p_d, q_d, corr_toks)
    };

    let ratio = ops::where_cond(
        &ops::less_equal(&q_d, &zero)?,
        &ops::where_cond(&ops::greater(&p_d, &zero)?, &one, &zero)?,
        &ops::minimum(&one, &p_d.div(&ops::maximum(&q_d, &tiny)?)?)?,
    )?;
    let accept_mask = ops::less(&u, &ratio)?;
    let rejected_i32 = ops::logical_not(&accept_mask)?.astype(Dtype::Int32)?;
    let prefix_rejects = ops::cumsum(&rejected_i32, 0, false, true)?;
    let still_ok = ops::equal(&prefix_rejects, &MlxArray::from_i32(0))?.astype(Dtype::Int32)?;
    let n_accepted = still_ok.sum_axis(0, false)?.reshape(&[1])?;
    let all_next = ops::concatenate(&[&corr_toks, &bonus_tok], 0)?;
    let final_tok = ops::take_axis(&all_next, &n_accepted, 0)?.reshape(&[1])?;
    ops::concatenate(&[&n_accepted, &final_tok], 0)
}

// ============================================================================
// 2. Adaptive DepthController (P1-5) & 3-gram ContextCopy Prompt Lookup (P1-7)
// ============================================================================

/// Adaptive MTP draft depth controller with low-acceptance parking (P1-5).
///
/// Mirrors `3rd/omlx/omlx/mlx_lm_mtp/batch_generator.py`: tracks EWMA acceptance rate,
/// shrinks draft depth on rejection streaks, parks MTP for a brief cooldown on sustained
/// zero-acceptance stretches, and ramps back up to `max_draft` when acceptance recovers.
#[derive(Debug, Clone)]
pub struct DepthController {
    max_draft: usize,
    current_depth: usize,
    ewma_accept_rate: f64,
    zero_streak: usize,
    parked_rounds_remaining: usize,
    park_cooldown: usize,
}

impl DepthController {
    pub fn new(max_draft: usize) -> Self {
        let m = max_draft.clamp(1, 8);
        Self {
            max_draft: m,
            current_depth: m,
            ewma_accept_rate: 0.65,
            zero_streak: 0,
            parked_rounds_remaining: 0,
            park_cooldown: 8,
        }
    }

    pub fn is_parked(&self) -> bool {
        self.parked_rounds_remaining > 0
    }

    pub fn ewma_accept_rate(&self) -> f64 {
        self.ewma_accept_rate
    }

    /// Returns `0` while parked (caller performs 1-token standard decode and calls
    /// [`Self::tick_parked`]); otherwise returns `1..=max_draft`.
    pub fn recommended_depth(&self) -> usize {
        if self.parked_rounds_remaining > 0 {
            0
        } else {
            self.current_depth.clamp(1, self.max_draft)
        }
    }

    /// Advances parked cooldown by 1 single-token decode step; re-enables probing at depth 1
    /// once cooldown expires.
    pub fn tick_parked(&mut self) {
        if self.parked_rounds_remaining > 0 {
            self.parked_rounds_remaining -= 1;
            if self.parked_rounds_remaining == 0 {
                self.current_depth = 1;
                self.zero_streak = 0;
            }
        }
    }

    /// Updates depth policy after observing one MTP round (`drafted` proposed, `accepted` kept).
    pub fn record_round(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let rate = (accepted as f64) / (drafted as f64);
        self.ewma_accept_rate = 0.75 * self.ewma_accept_rate + 0.25 * rate;

        if accepted == 0 {
            self.zero_streak += 1;
            if self.zero_streak >= 6 && self.current_depth <= 1 {
                self.parked_rounds_remaining = self.park_cooldown;
            } else if self.zero_streak >= 3 && self.current_depth > 1 {
                self.current_depth = (self.current_depth / 2).max(1);
            }
        } else {
            self.zero_streak = 0;
            if (accepted == drafted || self.ewma_accept_rate >= 0.70)
                && self.current_depth < self.max_draft
            {
                self.current_depth = (self.current_depth + 1).min(self.max_draft);
            } else if self.ewma_accept_rate < 0.30 && self.current_depth > 1 {
                self.current_depth = (self.current_depth - 1).max(1);
            }
        }
    }
}

// `ContextCopy` (upgraded to `ContextCopy-15` in `crate::speculative::context_copy`)
// is re-exported above for backward compatibility.

// ============================================================================
// 3. Zero-Leak StopSequenceMatcher (P2-8) & DecodeFairnessGate (P1-11)
// ============================================================================

/// Bounded tail-window stop-sequence matcher (P2-8).
///
/// Holds at most `max_stop_len - 1` trailing bytes (char-boundary aligned) so that:
/// 1. A matched stop sequence is truncated strictly BEFORE the stop string and NEVER leaked
///    into downstream SSE deltas — even when the stop string spans multiple BPE tokens.
/// 2. Internal buffer size is strictly `O(max_stop_len)` instead of growing unboundedly over
///    long generations.
#[derive(Debug, Clone)]
pub struct StopSequenceMatcher {
    stop_sequences: Vec<String>,
    max_stop_len: usize,
    pending: String,
    stopped: bool,
}

impl StopSequenceMatcher {
    pub fn new(stop_sequences: Vec<String>) -> Self {
        let filtered: Vec<String> = stop_sequences
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        let max_stop_len = filtered.iter().map(String::len).max().unwrap_or(0);
        Self {
            stop_sequences: filtered,
            max_stop_len,
            pending: String::new(),
            stopped: false,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.stop_sequences.is_empty()
    }

    /// Pushes decoded text `chunk`, returning `(safe_text_to_emit, matched_stop)`.
    pub fn push(&mut self, chunk: &str) -> (String, bool) {
        if self.stopped {
            return (String::new(), true);
        }
        if self.stop_sequences.is_empty() {
            return (chunk.to_string(), false);
        }
        if chunk.is_empty() {
            return (String::new(), false);
        }
        self.pending.push_str(chunk);

        // Find the earliest match across all configured stop sequences.
        let mut earliest: Option<usize> = None;
        for stop in &self.stop_sequences {
            if let Some(pos) = self.pending.find(stop.as_str()) {
                earliest = Some(match earliest {
                    Some(prev) => prev.min(pos),
                    None => pos,
                });
            }
        }
        if let Some(hit_idx) = earliest {
            let safe = self.pending[..hit_idx].to_string();
            self.pending.clear();
            self.stopped = true;
            return (safe, true);
        }

        // Hold ONLY the longest tail suffix (`<= max_stop_len - 1`) that could begin a stop string.
        let mut hold = 0usize;
        let max_hold = self.pending.len().min(self.max_stop_len.saturating_sub(1));
        for stop in &self.stop_sequences {
            let cap = max_hold.min(stop.len().saturating_sub(1));
            for sz in (1..=cap).rev() {
                if self.pending.is_char_boundary(self.pending.len() - sz)
                    && stop.starts_with(&self.pending[self.pending.len() - sz..])
                {
                    hold = hold.max(sz);
                    break;
                }
            }
        }
        let emit_len = self.pending.len() - hold;
        if emit_len == 0 {
            return (String::new(), false);
        }
        let safe = self.pending[..emit_len].to_string();
        self.pending.drain(..emit_len);
        (safe, false)
    }

    /// Flushes any held tail bytes at EOS (if no stop sequence matched).
    pub fn finish(&mut self) -> String {
        if self.stopped {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

/// Debt-based Decode Fairness scheduler gate (P1-11, mirroring `forward_fairness.py`).
///
/// Prevents long chunked prefills from starving active decode streams while avoiding
/// starvation of incoming prefills under steady decode load.
#[derive(Debug, Clone)]
pub struct DecodeFairnessGate {
    prefill_debt_ms: f64,
    last_decode_at: Option<Instant>,
    stall_target_ms: f64,
    fair_share: f64,
}

impl Default for DecodeFairnessGate {
    fn default() -> Self {
        Self::new(500.0, 0.5)
    }
}

impl DecodeFairnessGate {
    pub fn new(stall_target_ms: f64, fair_share: f64) -> Self {
        Self {
            prefill_debt_ms: 0.0,
            last_decode_at: None,
            stall_target_ms: stall_target_ms.max(10.0),
            fair_share: fair_share.clamp(0.1, 0.9),
        }
    }

    pub fn prefill_debt_ms(&self) -> f64 {
        self.prefill_debt_ms
    }

    /// Returns `true` if the next GPU tick should run a decode step rather than a prefill chunk.
    pub fn should_prefer_decode(&self, has_running: bool, has_prefill: bool) -> bool {
        if !has_running {
            return false;
        }
        if !has_prefill {
            return true;
        }
        if let Some(last) = self.last_decode_at
            && last.elapsed().as_secs_f64() * 1000.0 >= self.stall_target_ms
        {
            return true;
        }
        self.prefill_debt_ms > 0.0
    }

    pub fn record_prefill(&mut self, elapsed_ms: f64) {
        self.prefill_debt_ms += elapsed_ms.max(0.0) * self.fair_share;
    }

    pub fn record_decode(&mut self, elapsed_ms: f64) {
        let credit = elapsed_ms.max(0.0) * (1.0 - self.fair_share);
        self.prefill_debt_ms = (self.prefill_debt_ms - credit).max(0.0);
        self.last_decode_at = Some(Instant::now());
    }
}

// ============================================================================
// 4. Streamed Generation Events & Request Payload
// ============================================================================

#[derive(Debug, Clone)]
pub enum GenerationEvent {
    Delta(StreamingDelta),
    Finished(GenerationSummary),
    Error(String),
}

#[derive(Debug, Clone)]
pub struct GenerationSummary {
    pub finish_reason: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub ttft_ms: f64,
    pub mtp_drafted: u64,
    pub mtp_accepted: u64,
}

#[derive(Debug, Clone)]
pub struct ChatGenerationRequest {
    pub messages: Vec<ChatMessage>,
    pub raw_images: Vec<Vec<u8>>,
    pub tools: Vec<ToolDefinition>,
    pub chat_options: ChatOptions,
    pub sampling: SamplingParams,
}

// ============================================================================
// 5. Internal Request State Machine (Prefilling -> Running -> Finished)
// ============================================================================

struct SubmittedJob {
    request_id: String,
    req: ChatGenerationRequest,
    tx: mpsc::UnboundedSender<GenerationEvent>,
    cancel_flag: Arc<AtomicBool>,
    _permit: OwnedSemaphorePermit,
}

struct MultimodalPrefillContext {
    visual_embeds: MlxArray,
    mrope: Option<MRopePrefillData>,
    vis_cursor: usize,
}

/// Pre-launched GPU-resident MTP draft chain (P0-7) overlapped with previous round's SSE emit.
struct PendingMtpDraft {
    draft_tok_arrs: Vec<MlxArray>,
    draft_toks_cat: MlxArray,
    draft_densities: Vec<DraftDensityGpu>,
    step0_snap: MtpStep0Snapshot,
    draft_k: usize,
    expert_indices: Vec<(usize, MlxArray)>,
}

/// Per-position conditional acceptance + round-cost adaptive draft depth controller for
/// generic speculative models (e.g. Inkling-2-Mini bidirectional DSpark, Inkling Small MTP),
/// inspired by `3rd/omlx/omlx/speculative/dflash/depth.py`.
///
/// Tracks per-position conditional acceptance rates `P(pos j accepted | 0..j-1 accepted)` and
/// per-depth measured round latency `T(d)` to maximize `E[tokens(d)] / T(d)` on the fly:
/// stays wide (`k = max_drafts`) on high-acceptance prose/code, shrinks to `k = 2..3` when
/// acceptance dips (e.g., terse reasoning), and probes upward immediately after full accepts.
#[derive(Debug, Clone)]
struct GenericSpecDepthController {
    max_depth: usize,
    cond_p: Vec<f64>,
    cost_ms: Vec<f64>,
    samples: Vec<u32>,
    rounds: usize,
    last_full_accept: bool,
}

impl GenericSpecDepthController {
    fn new(max_depth: usize) -> Self {
        let m = max_depth.clamp(1, 16);
        let default_priors = [0.65, 0.58, 0.52, 0.48, 0.44, 0.40, 0.36, 0.32];
        let mut cond_p = Vec::with_capacity(m);
        for j in 0..m {
            cond_p.push(default_priors[j.min(default_priors.len() - 1)]);
        }
        Self {
            max_depth: m,
            cond_p,
            cost_ms: vec![0.0; m + 1],
            samples: vec![0; m + 1],
            rounds: 0,
            last_full_accept: false,
        }
    }

    fn choose_depth(&self, limit: usize) -> usize {
        let max_d = self.max_depth.min(limit);
        if max_d <= 1 {
            return max_d;
        }
        if self.rounds == 0 {
            return max_d;
        }
        // Fallback linear cost anchor in ms from any measured depth so measured and unmeasured
        // depths share a consistent time scale (`cost_rel(d) = 1.0 + 0.25 * d`).
        let mut unit_ms = 1.0f64;
        for d in 1..=self.max_depth {
            if self.samples[d] > 0 && self.cost_ms[d] > 0.0 {
                unit_ms = self.cost_ms[d] / (1.0 + 0.25 * (d as f64));
                break;
            }
        }
        let mut best_d = 1usize;
        let mut best_tps = -1.0f64;
        let mut survival = 1.0f64;
        let mut expected = 1.0f64;
        for d in 1..=max_d {
            survival *= self.cond_p[d - 1];
            expected += survival;
            let t_ms = if self.samples[d] > 0 && self.cost_ms[d] > 0.0 {
                self.cost_ms[d]
            } else {
                unit_ms * (1.0 + 0.25 * (d as f64))
            };
            let tps = expected / t_ms.max(1e-3);
            if tps > best_tps {
                best_tps = tps;
                best_d = d;
            }
        }
        if self.last_full_accept && best_d < max_d {
            return (best_d + 1).min(max_d);
        }
        if self.rounds.is_multiple_of(12) && best_d < max_d && self.samples[best_d + 1] == 0 {
            return (best_d + 1).min(max_d);
        }
        best_d
    }

    fn observe(&mut self, drafted: usize, accepted: usize, cycle_ms: f64) {
        if drafted == 0 || drafted > self.max_depth {
            return;
        }
        self.rounds += 1;
        let alpha_p = 0.25;
        for j in 0..accepted.min(self.max_depth) {
            self.cond_p[j] = (1.0 - alpha_p) * self.cond_p[j] + alpha_p * 1.0;
        }
        if accepted < drafted && accepted < self.max_depth {
            self.cond_p[accepted] *= 1.0 - alpha_p;
        }
        self.last_full_accept = accepted >= drafted;
        if cycle_ms > 0.0 {
            let n = self.samples[drafted];
            if n == 0 {
                self.cost_ms[drafted] = cycle_ms;
            } else {
                let w = (1.0 / ((n + 1) as f64)).max(0.20);
                self.cost_ms[drafted] = (1.0 - w) * self.cost_ms[drafted] + w * cycle_ms;
            }
            self.samples[drafted] = n.saturating_add(1);
        }
    }
}

/// Per-request speculative decoding mode.
enum DecodeMode {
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
    },
    /// Generic model-driven speculative decoding mode for non-Qwen4 families
    /// (e.g., Inkling-2-Mini bidirectional DSpark, Inkling Small 8-head MTP).
    GenericSpeculative {
        state: Box<dyn SpeculativeDraftState>,
        max_drafts: usize,
        depth_ctrl: GenericSpecDepthController,
    },
}

/// Per-request cache container preserving zero-overhead typed access for Qwen4's specialized
/// speculative/batching pipelines while supporting any generic [`LlmCache`] implementation.
enum RequestCache {
    Qwen4(Qwen4Cache),
    Generic(Box<dyn LlmCache>),
}

impl RequestCache {
    fn token_pos(&self) -> usize {
        match self {
            Self::Qwen4(c) => c.token_pos(),
            Self::Generic(c) => c.token_pos(),
        }
    }

    fn as_qwen4(&self) -> Option<&Qwen4Cache> {
        match self {
            Self::Qwen4(c) => Some(c),
            Self::Generic(_) => None,
        }
    }

    fn qwen4(&self) -> Result<&Qwen4Cache, MlxError> {
        match self {
            Self::Qwen4(c) => Ok(c),
            Self::Generic(_) => Err(MlxError::InvalidArg(
                "expected Qwen4Cache for Qwen4 specialized path".into(),
            )),
        }
    }

    fn qwen4_mut(&mut self) -> Result<&mut Qwen4Cache, MlxError> {
        match self {
            Self::Qwen4(c) => Ok(c),
            Self::Generic(_) => Err(MlxError::InvalidArg(
                "expected Qwen4Cache for Qwen4 specialized path".into(),
            )),
        }
    }

    fn as_dyn(&self) -> &dyn LlmCache {
        match self {
            Self::Qwen4(c) => c,
            Self::Generic(c) => c.as_ref(),
        }
    }

    fn as_dyn_mut(&mut self) -> &mut dyn LlmCache {
        match self {
            Self::Qwen4(c) => c,
            Self::Generic(c) => c.as_mut(),
        }
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        match self {
            Self::Qwen4(c) => c.collect_eval_arrays(out),
            Self::Generic(c) => c.collect_eval_arrays(out),
        }
    }
}

struct PrefillingRequest {
    request_id: String,
    tx: mpsc::UnboundedSender<GenerationEvent>,
    cancel_flag: Arc<AtomicBool>,
    _permit: OwnedSemaphorePermit,

    sampling: SamplingParams,
    stop_ids: Vec<u32>,
    image_pad_token_id: Option<u32>,
    effective_max_tokens: usize,
    tools: Vec<ToolDefinition>,
    in_thinking: bool,

    prompt_ids: Vec<u32>,
    extra_key_ranges: Vec<(usize, usize, [u8; 32])>,
    pinned_prefix_blocks: Vec<[u8; 32]>,
    cached_tokens: usize,
    cursor: usize,

    cache: RequestCache,
    mtp_cache: Option<Vec<QsaCache>>,
    dflash_cache: Option<Vec<RotatingKvCache>>,
    dflash_target_chunks: Vec<MlxArray>,
    generic_spec_state: Option<Box<dyn SpeculativeDraftState>>,
    prev_last_hc: Option<MlxArray>,
    multimodal: Option<MultimodalPrefillContext>,
    key_gen: GpuKeyGen,
    t_start: Instant,
}

struct ActiveDecodeRequest {
    uid: u64,
    request_id: String,
    tx: mpsc::UnboundedSender<GenerationEvent>,
    cancel_flag: Arc<AtomicBool>,
    _permit: OwnedSemaphorePermit,

    sampling: SamplingParams,
    stop_ids: Vec<u32>,
    effective_max_tokens: usize,

    prompt_len: usize,
    cached_tokens: usize,
    pinned_prefix_blocks: Vec<[u8; 32]>,
    prefill_tok_s: f64,
    ttft_ms: f64,
    t_decode_start: Instant,

    cache: RequestCache,
    mode: DecodeMode,
    context_copy: ContextCopy,
    pending_context_copy: Option<Vec<u32>>,
    decode_round: u64,
    key_gen: GpuKeyGen,

    last_tok: u32,
    generated_ids: Vec<u32>,
    utf8_decoder: IncrementalTokenDecoder,
    stop_matcher: StopSequenceMatcher,
    resp_parser: Box<dyn ChatResponseParser>,

    mtp_drafted: u64,
    mtp_accepted: u64,
}

impl ActiveDecodeRequest {
    fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::Acquire) || self.tx.is_closed()
    }

    fn can_join_batch(&self, config: &crate::config::Qwen4TextConfig) -> bool {
        if !matches!(self.mode, DecodeMode::Standard { .. }) {
            return false;
        }
        let Some(q4_cache) = self.cache.as_qwen4() else {
            return false;
        };
        let budget = config.indexer_budget as usize;
        let max_final_pos = q4_cache
            .token_pos()
            .saturating_add(self.effective_max_tokens.saturating_sub(self.generated_ids.len()));
        BatchQwen4Cache::is_compatible_single(q4_cache, config) && max_final_pos < budget
    }

    /// Processes a batch of 1 or more newly accepted tokens, emitting at most ONE coalesced
    /// [`GenerationEvent::Delta`] (P2-8) and returning `Some(finish_reason)` when stopped.
    fn emit_tokens_coalesced(
        &mut self,
        tokens: &[u32],
        tokenizer: &Qwen4Tokenizer,
    ) -> Option<String> {
        self.emit_tokens_coalesced_ex(tokens, tokenizer, false)
    }

    /// Same as [`Self::emit_tokens_coalesced`], allowing callers that already pushed
    /// `tokens` into `self.context_copy` BEFORE drafting the next round to skip re-pushing.
    fn emit_tokens_coalesced_ex(
        &mut self,
        tokens: &[u32],
        tokenizer: &Qwen4Tokenizer,
        already_pushed_to_cc: bool,
    ) -> Option<String> {
        let mut combined = StreamingDelta::default();
        let mut finish_reason: Option<String> = None;

        for &tok in tokens {
            if self.stop_ids.contains(&tok) {
                finish_reason = Some("stop".to_string());
                break;
            }
            self.generated_ids.push(tok);
            if !already_pushed_to_cc {
                self.context_copy.push_token(tok);
            }
            let chunk = self.utf8_decoder.push_token(tokenizer, tok);
            if !chunk.is_empty() {
                let (safe_text, hit_stop) = self.stop_matcher.push(&chunk);
                if !safe_text.is_empty() {
                    // Use control-token-ID aware parsing when stop matcher isn't delaying text,
                    // or string parsing across buffered stop windows.
                    let d = if self.stop_matcher.is_empty() {
                        self.resp_parser.push_token_text(Some(tok), &safe_text)
                    } else {
                        self.resp_parser.push(&safe_text)
                    };
                    merge_streaming_delta(&mut combined, d);
                }
                if hit_stop || self.resp_parser.is_stopped() {
                    finish_reason = Some("stop".to_string());
                    break;
                }
            }
            if self.generated_ids.len() >= self.effective_max_tokens {
                finish_reason = Some("length".to_string());
                break;
            }
        }

        if !combined.reasoning_delta.is_empty()
            || !combined.content_delta.is_empty()
            || !combined.tool_calls.is_empty()
        {
            let _ = self.tx.send(GenerationEvent::Delta(combined));
        }

        finish_reason
    }

    fn flush_and_finish(mut self, engine: &LlmEngine, finish_reason: String) {
        if !self.pinned_prefix_blocks.is_empty() {
            if let Some(ref pc) = engine.prefix_cache {
                pc.lock().unpin_blocks(&self.pinned_prefix_blocks);
            }
            self.pinned_prefix_blocks.clear();
        }
        engine.unregister_cancel_token(&self.request_id);

        let mut final_delta = StreamingDelta::default();
        let utf8_tail = self.utf8_decoder.finish();
        if !utf8_tail.is_empty() {
            let (safe, _) = self.stop_matcher.push(&utf8_tail);
            if !safe.is_empty() {
                merge_streaming_delta(&mut final_delta, self.resp_parser.push(&safe));
            }
        }
        let stop_tail = self.stop_matcher.finish();
        if !stop_tail.is_empty() {
            merge_streaming_delta(&mut final_delta, self.resp_parser.push(&stop_tail));
        }
        merge_streaming_delta(&mut final_delta, self.resp_parser.finish());
        if !final_delta.reasoning_delta.is_empty()
            || !final_delta.content_delta.is_empty()
            || !final_delta.tool_calls.is_empty()
        {
            let _ = self.tx.send(GenerationEvent::Delta(final_delta));
        }

        let decode_elapsed = self.t_decode_start.elapsed().as_secs_f64();
        let completion_tokens = self.generated_ids.len();
        let decode_tok_s = if decode_elapsed > 1e-6 && completion_tokens > 0 {
            (completion_tokens as f64) / decode_elapsed
        } else {
            0.0
        };

        let (cum_mtp_rate, prefix_hit_rate, vision_stats) = {
            let mut tel = engine.telemetry.lock();
            tel.total_mtp_drafted = tel.total_mtp_drafted.saturating_add(self.mtp_drafted);
            tel.total_mtp_accepted = tel.total_mtp_accepted.saturating_add(self.mtp_accepted);
            let mtp_rate = if tel.total_mtp_drafted > 0 {
                Some((tel.total_mtp_accepted as f64) / (tel.total_mtp_drafted as f64))
            } else {
                None
            };
            let p_stats = engine.prefix_cache_stats();
            let hit_rate = if p_stats.total_prompt_tokens > 0 {
                Some(p_stats.hit_rate())
            } else {
                None
            };
            let v_stats = engine.vision_cache.lock().stats();
            (mtp_rate, hit_rate, v_stats)
        };

        engine.base_state.update_stats(|s: &mut EngineStats| {
            s.requests_active = s.requests_active.saturating_sub(1);
            s.requests_completed = s.requests_completed.saturating_add(1);
            s.decode_tok_s = Some(decode_tok_s);
            s.prefill_tok_s = Some(self.prefill_tok_s);
            s.ttft_ms = Some(self.ttft_ms);
            s.prompt_tokens = s.prompt_tokens.saturating_add(self.prompt_len as u64);
            s.completion_tokens = s
                .completion_tokens
                .saturating_add(completion_tokens as u64);
            s.total_tokens = s.prompt_tokens.saturating_add(s.completion_tokens);
            s.mtp_acceptance_rate = cum_mtp_rate;
            s.prefix_cache_hit_rate = prefix_hit_rate;
            if let Some(r) = cum_mtp_rate {
                s.extra.insert("mtp_accept_rate".into(), json!(r));
            }
            if let Some(r) = prefix_hit_rate {
                s.extra.insert("prefix_hit_rate".into(), json!(r));
            }
            if vision_stats.lookups > 0 {
                s.extra.insert(
                    "vision_cache_hits".into(),
                    json!(vision_stats.ram_hits + vision_stats.ssd_hits),
                );
            }
        });

        let _ = self.tx.send(GenerationEvent::Finished(GenerationSummary {
            finish_reason,
            prompt_tokens: self.prompt_len,
            cached_tokens: self.cached_tokens,
            completion_tokens,
            prefill_tok_s: self.prefill_tok_s,
            decode_tok_s,
            ttft_ms: self.ttft_ms,
            mtp_drafted: self.mtp_drafted,
            mtp_accepted: self.mtp_accepted,
        }));
    }
}

/// Active multi-request continuous-batching decode group backed by [`BatchQwen4Cache`].
struct BatchedDecodeGroup {
    batch_cache: BatchQwen4Cache,
    members: Vec<ActiveDecodeRequest>,
}

fn merge_streaming_delta(dst: &mut StreamingDelta, src: StreamingDelta) {
    dst.reasoning_delta.push_str(&src.reasoning_delta);
    dst.content_delta.push_str(&src.content_delta);
    dst.tool_calls.extend(src.tool_calls);
}

// ============================================================================
// 6. LlmEngine (Continuous Batching Scheduler + Per-Request Cancel + Caches)
// ============================================================================

#[derive(Debug, Default)]
struct CumulativeTelemetry {
    total_mtp_drafted: u64,
    total_mtp_accepted: u64,
}

fn now_epoch_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Thread-safe LLM inference engine wrapping a dedicated single-thread [`MlxGpuExecutor`],
/// loaded [`LlmModel`], [`ModelChatAdapter`], [`Qwen4Tokenizer`], optional [`BlockPagedPrefixCache`]
/// (RAM + optional SSD), [`VisionFeatureCache`] (RAM + optional SSD), per-request cancel tokens,
/// and iteration-level continuous batching scheduler.
pub struct LlmEngine {
    pub executor: MlxGpuExecutor,
    model: Mutex<Box<dyn LlmModel>>,
    chat_adapter: Arc<dyn ModelChatAdapter>,
    has_vision_loaded: bool,
    pub tokenizer: Arc<Qwen4Tokenizer>,
    pub params: LlmEffectiveParams,
    pub base_state: Arc<WorkerServerState>,
    prefix_cache: Option<Arc<Mutex<BlockPagedPrefixCache>>>,
    vision_cache: Arc<Mutex<VisionFeatureCache>>,
    concurrency: Arc<Semaphore>,
    incoming: Arc<Mutex<VecDeque<SubmittedJob>>>,
    loop_active: Arc<AtomicBool>,
    cancel_tokens: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
    decoded_tokens_since_sweep: AtomicU64,
    batch_decode_steps: AtomicU64,
    lightning_mtp_shared_verify_steps: AtomicU64,
    context_copy_warm_hits: AtomicU64,
    next_uid: AtomicU64,
    coarse_draft_head: Mutex<Option<CoarseDraftHead>>,
    draft_vocabulary: Mutex<Option<DraftVocabulary>>,
    telemetry: Arc<Mutex<CumulativeTelemetry>>,
    last_active_epoch_secs: AtomicU64,
}

impl LlmEngine {
    pub fn new<M: LlmModel + 'static>(
        executor: MlxGpuExecutor,
        model: M,
        tokenizer: Arc<Qwen4Tokenizer>,
        params: LlmEffectiveParams,
        base_state: Arc<WorkerServerState>,
        prefix_cache_max_bytes: u64,
    ) -> Self {
        Self::from_boxed_with_data_dir(
            executor,
            Box::new(model),
            tokenizer,
            params,
            base_state,
            prefix_cache_max_bytes,
            None,
        )
    }

    pub fn new_with_data_dir<M: LlmModel + 'static>(
        executor: MlxGpuExecutor,
        model: M,
        tokenizer: Arc<Qwen4Tokenizer>,
        params: LlmEffectiveParams,
        base_state: Arc<WorkerServerState>,
        prefix_cache_max_bytes: u64,
        data_dir: Option<PathBuf>,
    ) -> Self {
        Self::from_boxed_with_data_dir(
            executor,
            Box::new(model),
            tokenizer,
            params,
            base_state,
            prefix_cache_max_bytes,
            data_dir,
        )
    }

    pub fn from_boxed(
        executor: MlxGpuExecutor,
        model: Box<dyn LlmModel>,
        tokenizer: Arc<Qwen4Tokenizer>,
        params: LlmEffectiveParams,
        base_state: Arc<WorkerServerState>,
        prefix_cache_max_bytes: u64,
    ) -> Self {
        Self::from_boxed_with_data_dir(
            executor,
            model,
            tokenizer,
            params,
            base_state,
            prefix_cache_max_bytes,
            None,
        )
    }

    pub fn from_boxed_with_data_dir(
        executor: MlxGpuExecutor,
        mut model: Box<dyn LlmModel>,
        tokenizer: Arc<Qwen4Tokenizer>,
        params: LlmEffectiveParams,
        base_state: Arc<WorkerServerState>,
        prefix_cache_max_bytes: u64,
        data_dir: Option<PathBuf>,
    ) -> Self {
        let model_name = model.graph_spec().model_id.clone();
        let entry_id = if !base_state.entry.id.is_empty() {
            base_state.entry.id.as_str()
        } else {
            model_name.as_str()
        };
        let cache_model_key = if !base_state.entry.path.as_os_str().is_empty() {
            crate::cache::model_cache_identity(entry_id, &base_state.entry.path)
        } else {
            entry_id.to_string()
        };
        let chat_adapter = model.chat_adapter();
        let has_vision_loaded = model.has_vision();
        let ssd_prefix_dir = data_dir.as_ref().map(|d| d.join("prefix_cache"));
        let ssd_vision_dir = data_dir.as_ref().map(|d| d.join("vision_cache"));

        let ssd_prefix_cap = params.ssd_prefix_cache_max_bytes.unwrap_or(0);
        let vision_ssd_cap = params
            .vision_cache_max_bytes
            .unwrap_or(DEFAULT_VISION_CACHE_SSD_BYTES);

        let prefix_cache = model.as_qwen4().map(|q4| {
            let mut ple_layer_ids: Vec<usize> = q4.ple_layers.keys().copied().collect();
            ple_layer_ids.sort_unstable();
            let sidecar_dtype = if params.row_exact_verify {
                DeltaNetSidecarDtype::Float32
            } else {
                DeltaNetSidecarDtype::BFloat16
            };
            let kv_format = params.effective_kv_format(Some(&q4.config.text_config));
            Arc::new(Mutex::new(BlockPagedPrefixCache::new_with_kv_format(
                &cache_model_key,
                &q4.config.text_config,
                prefix_cache_max_bytes,
                kv_format,
                params.effective_kv_k_bits(),
                params.effective_kv_v_bits(),
                params.kv_rht,
                sidecar_dtype,
                ssd_prefix_dir,
                ssd_prefix_cap,
                &ple_layer_ids,
            )))
        });

        let vision_cache = VisionFeatureCache::new(
            &cache_model_key,
            DEFAULT_VISION_CACHE_RAM_BYTES.min(vision_ssd_cap.max(64 * 1024 * 1024)),
            DEFAULT_VISION_CACHE_MAX_ENTRIES,
            ssd_vision_dir,
            vision_ssd_cap,
        );

        let max_conc = params.max_concurrent_requests.max(1);
        let cancel_tokens: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>> =
            Arc::new(Mutex::new(HashMap::new()));

        // Register global `POST /api/cancel` hook on `base_state` so cancelling via the shared
        // worker endpoint cancels ONLY currently registered in-flight requests and NEVER poisons
        // future LLM requests submitted afterwards!
        let cancel_tokens_hook = Arc::clone(&cancel_tokens);
        base_state.register_cancel_hook(Arc::new(move || {
            let guard = cancel_tokens_hook.lock();
            for flag in guard.values() {
                flag.store(true, Ordering::Release);
            }
        }));

        // Phase 1 DFlash2 Turbo load-time Q4 linear-only whitelist (real large checkpoints)
        if let Some(q4) = model.as_qwen4_mut()
            && params.dflash_enabled
            && let Some(ref mut df) = q4.dflash
            && df.config.hidden_size >= 1024
        {
            match df.quantize_linear_layers_only_q4() {
                Ok(n) if n > 0 => {
                    tracing::info!(
                        quantized_linears = n,
                        "DFlash2 Turbo quantized Linear layers to Q4 GS64 (preserving BF16 codebooks, 3D convs, Norms)"
                    );
                }
                Ok(_) => {}
                Err(e) => {
                    tracing::warn!(error = %e, "DFlash2 Turbo linear-only Q4 quantization skipped");
                }
            }
        }
        let coarse_draft_head = if let Some(q4) = model.as_qwen4()
            && params.mtp_enabled
            && !params.dflash_enabled
            && q4.mtp.is_some()
        {
            if let Some(ref lm_head) = q4.lm_head {
                match CoarseDraftHead::build_if_beneficial(lm_head) {
                    Ok(head) => head,
                    Err(e) => {
                        tracing::warn!(error = %e, "CoarseDraftHead build skipped; using full lm_head");
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        let draft_vocabulary = if let Some(q4) = model.as_qwen4()
            && params.dflash_enabled
            && q4.dflash.is_some()
        {
            DraftVocabulary::qwen_pruned_60(q4.config.text_config.vocab_size as usize)
                .ok()
                .flatten()
        } else {
            None
        };

        Self {
            executor,
            model: Mutex::new(model),
            chat_adapter,
            has_vision_loaded,
            tokenizer,
            params,
            base_state,
            prefix_cache,
            vision_cache: Arc::new(Mutex::new(vision_cache)),
            concurrency: Arc::new(Semaphore::new(max_conc)),
            incoming: Arc::new(Mutex::new(VecDeque::new())),
            loop_active: Arc::new(AtomicBool::new(false)),
            cancel_tokens,
            decoded_tokens_since_sweep: AtomicU64::new(0),
            batch_decode_steps: AtomicU64::new(0),
            lightning_mtp_shared_verify_steps: AtomicU64::new(0),
            context_copy_warm_hits: AtomicU64::new(0),
            next_uid: AtomicU64::new(1),
            coarse_draft_head: Mutex::new(coarse_draft_head),
            draft_vocabulary: Mutex::new(draft_vocabulary),
            telemetry: Arc::new(Mutex::new(CumulativeTelemetry::default())),
            last_active_epoch_secs: AtomicU64::new(now_epoch_secs()),
        }
    }

    /// Returns the active model family's [`ModelChatAdapter`].
    pub fn chat_adapter(&self) -> &Arc<dyn ModelChatAdapter> {
        &self.chat_adapter
    }

    /// Touches the idle activity timestamp (`idle_release_secs` hook).
    pub fn touch_activity(&self) {
        self.last_active_epoch_secs
            .store(now_epoch_secs(), Ordering::Relaxed);
    }

    /// Releases transient model memory (237 MiB SSD PLE row cache, `OffloadSwitchLinear` slots,
    /// and MLX free-buffer cache) if the engine is idle for at least `idle_release_secs`.
    pub fn maybe_release_idle_memory(&self) -> bool {
        let Some(threshold) = self.params.idle_release_secs else {
            return false;
        };
        if self.loop_active.load(Ordering::Acquire) {
            return false;
        }
        let now = now_epoch_secs();
        let last = self.last_active_epoch_secs.load(Ordering::Relaxed);
        if now.saturating_sub(last) < threshold {
            return false;
        }
        if let Some(mut model) = self.model.try_lock() {
            if let Err(err) = model.release_idle_memory() {
                tracing::warn!(error = %err, "idle memory release failed");
                return false;
            }
            self.last_active_epoch_secs.store(now, Ordering::Relaxed);
            return true;
        }
        false
    }

    /// Effective verification QMM dispatch mode (`VerifyRowExact` when configured, else `VerifyFast`).
    fn verify_dispatch_mode(&self) -> QmmDispatchMode {
        if self.params.row_exact_verify {
            QmmDispatchMode::VerifyRowExact
        } else {
            QmmDispatchMode::VerifyFast
        }
    }

    pub fn has_vision(&self) -> bool {
        !self.params.language_only && self.has_vision_loaded
    }

    pub fn prefix_cache_stats(&self) -> PrefixCacheStats {
        self.prefix_cache
            .as_ref()
            .map(|pc| pc.lock().stats())
            .unwrap_or_default()
    }

    pub fn prefix_cache_compat_sig(&self) -> String {
        self.prefix_cache
            .as_ref()
            .map(|pc| pc.lock().compat_sig().to_string())
            .unwrap_or_default()
    }

    pub fn vision_cache_stats(&self) -> VisionCacheStats {
        self.vision_cache.lock().stats()
    }

    pub fn vision_cache_compat_sig(&self) -> String {
        self.vision_cache.lock().compat_sig().to_string()
    }

    /// Number of multi-request (`B >= 2`) continuous-batching decode steps executed.
    pub fn batch_decode_steps(&self) -> u64 {
        self.batch_decode_steps.load(Ordering::Relaxed)
    }

    /// Number of multi-request (`B >= 2`) Lightning MTP shared verification rounds executed.
    pub fn lightning_mtp_shared_verify_steps(&self) -> u64 {
        self.lightning_mtp_shared_verify_steps
            .load(Ordering::Relaxed)
    }

    /// Number of warm (`decode_round >= 1`) `ContextCopy-15` rounds executed.
    pub fn context_copy_warm_hits(&self) -> u64 {
        self.context_copy_warm_hits.load(Ordering::Relaxed)
    }

    /// Returns `(layer_idx, prefetch_hits, prefetch_misses)` for all loaded PLE layers.
    pub fn ple_prefetch_stats(&self) -> Vec<(usize, u64, u64)> {
        self.model.lock().ple_prefetch_stats()
    }

    /// Cancels all currently registered in-flight requests without affecting future submissions.
    pub fn cancel_all_inflight(&self) -> usize {
        let guard = self.cancel_tokens.lock();
        for flag in guard.values() {
            flag.store(true, Ordering::Release);
        }
        guard.len()
    }

    /// Cancels a single in-flight request by `request_id` without disturbing any other
    /// concurrent requests (P0-13 per-request cancellation isolation).
    pub fn cancel_request(&self, request_id: &str) -> bool {
        if let Some(flag) = self.cancel_tokens.lock().get(request_id) {
            flag.store(true, Ordering::Release);
            true
        } else {
            false
        }
    }

    fn unregister_cancel_token(&self, request_id: &str) {
        self.cancel_tokens.lock().remove(request_id);
    }

    fn maybe_periodic_cache_sweep(&self, added_tokens: u64) {
        if added_tokens == 0 {
            return;
        }
        let prev = self
            .decoded_tokens_since_sweep
            .fetch_add(added_tokens, Ordering::Relaxed);
        if (prev + added_tokens) / SAFE_CLEAR_CACHE_TOKEN_INTERVAL
            > prev / SAFE_CLEAR_CACHE_TOKEN_INTERVAL
        {
            let _ = safe_clear_cache();
        }
    }

    /// Submits a chat generation request with an auto-generated `request_id`.
    pub async fn submit_chat(
        self: &Arc<Self>,
        req: ChatGenerationRequest,
    ) -> Result<mpsc::UnboundedReceiver<GenerationEvent>, String> {
        let request_id = format!("req-{}", uuid::Uuid::new_v4());
        self.submit_chat_with_id(request_id, req).await
    }

    /// Submits a chat generation request with an explicit `request_id` for per-request
    /// cancellation via [`Self::cancel_request`].
    pub async fn submit_chat_with_id(
        self: &Arc<Self>,
        request_id: String,
        req: ChatGenerationRequest,
    ) -> Result<mpsc::UnboundedReceiver<GenerationEvent>, String> {
        if !req.raw_images.is_empty() && !self.has_vision() {
            return Err(
                "vision input is disabled (language_only=true or vision_tower absent)".into(),
            );
        }

        self.touch_activity();
        let permit = self
            .concurrency
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| "LLM concurrency semaphore closed".to_string())?;

        let (tx, rx) = mpsc::unbounded_channel::<GenerationEvent>();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        self.cancel_tokens
            .lock()
            .insert(request_id.clone(), Arc::clone(&cancel_flag));

        // NOTE: Never call `base_state.reset_cancel()` here — doing so would clobber active
        // concurrent requests! Per-request cancellation uses `cancel_flag`.
        self.base_state.update_stats(|s| {
            s.requests_active = s.requests_active.saturating_add(1);
        });

        self.incoming.lock().push_back(SubmittedJob {
            request_id,
            req,
            tx,
            cancel_flag,
            _permit: permit,
        });

        self.ensure_scheduler_running()?;
        Ok(rx)
    }

    fn ensure_scheduler_running(self: &Arc<Self>) -> Result<(), String> {
        if self
            .loop_active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Ok(());
        }
        let engine = Arc::clone(self);
        if let Err(e) = self.executor.submit(move || {
            run_continuous_scheduler_loop(&engine);
            Ok(())
        }) {
            self.loop_active.store(false, Ordering::Release);
            return Err(format!("failed to wake GPU scheduler loop: {e}"));
        }
        Ok(())
    }
}

// ============================================================================
// 7. Continuous Batching Scheduler Loop (`waiting` / `prefilling` / `running`)
// ============================================================================

fn eval_and_record_experts(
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

fn run_continuous_scheduler_loop(engine: &Arc<LlmEngine>) {
    let mut waiting: VecDeque<SubmittedJob> = VecDeque::new();
    let mut prefilling: VecDeque<PrefillingRequest> = VecDeque::new();
    let mut running_singles: VecDeque<ActiveDecodeRequest> = VecDeque::new();
    let mut batch_group: Option<BatchedDecodeGroup> = None;
    let mut park_memory = ParkMemory::new();
    let mut mtp_policy: Option<BatchPolicy> = None;
    let mut mtp_last_depth: Option<usize> = None;
    let mut fairness = DecodeFairnessGate::default();
    let max_active = engine.params.max_concurrent_requests.max(1);

    loop {
        // 1. Drain newly arrived submissions into `waiting`.
        {
            let mut inc = engine.incoming.lock();
            while let Some(job) = inc.pop_front() {
                waiting.push_back(job);
            }
        }

        // 2. Admit requests from `waiting` into `prefilling` up to `max_active`.
        while !waiting.is_empty() {
            let active_cnt = prefilling.len()
                + running_singles.len()
                + batch_group.as_ref().map(|g| g.members.len()).unwrap_or(0);
            if active_cnt >= max_active {
                break;
            }
            let job = waiting.pop_front().unwrap();
            if job.cancel_flag.load(Ordering::Acquire) || job.tx.is_closed() {
                abort_submitted_job(engine, job, "cancelled");
                continue;
            }
            let model_guard = engine.model.lock();
            match prepare_prefilling_request(engine, &**model_guard, job) {
                Ok(pre) => prefilling.push_back(pre),
                Err((req_id, tx, err)) => {
                    engine.unregister_cancel_token(&req_id);
                    engine.base_state.update_stats(|s| {
                        s.requests_active = s.requests_active.saturating_sub(1);
                    });
                    let _ = tx.send(GenerationEvent::Error(err.to_string()));
                }
            }
        }

        // 3. Reap cancelled requests from `prefilling` before spending GPU work.
        let mut kept_pre = VecDeque::with_capacity(prefilling.len());
        while let Some(mut pre) = prefilling.pop_front() {
            if pre.cancel_flag.load(Ordering::Acquire) || pre.tx.is_closed() {
                if !pre.pinned_prefix_blocks.is_empty() {
                    if let Some(ref pc) = engine.prefix_cache {
                        pc.lock().unpin_blocks(&pre.pinned_prefix_blocks);
                    }
                    pre.pinned_prefix_blocks.clear();
                }
                engine.unregister_cancel_token(&pre.request_id);
                engine.base_state.update_stats(|s| {
                    s.requests_active = s.requests_active.saturating_sub(1);
                });
                let _ = pre.tx.send(GenerationEvent::Finished(GenerationSummary {
                    finish_reason: "cancelled".to_string(),
                    prompt_tokens: pre.prompt_ids.len(),
                    cached_tokens: pre.cached_tokens,
                    completion_tokens: 0,
                    prefill_tok_s: 0.0,
                    decode_tok_s: 0.0,
                    ttft_ms: pre.t_start.elapsed().as_secs_f64() * 1000.0,
                    mtp_drafted: 0,
                    mtp_accepted: 0,
                }));
            } else {
                kept_pre.push_back(pre);
            }
        }
        prefilling = kept_pre;

        // 4. Form / expand `BatchQwen4Cache` group when >= 2 compatible standard requests run.
        {
            let model_guard = engine.model.lock();
            if let Some(q4) = model_guard.as_qwen4() {
                try_form_or_expand_batch_group(
                    engine,
                    &q4.config.text_config,
                    &mut running_singles,
                    &mut batch_group,
                );
            }
        }

        let has_running = !running_singles.is_empty() || batch_group.is_some();
        let has_prefill = !prefilling.is_empty();

        if !has_running && !has_prefill {
            // Double-check `incoming` under lock before releasing `loop_active` to avoid race.
            let inc = engine.incoming.lock();
            if inc.is_empty() {
                engine.touch_activity();
                engine.loop_active.store(false, Ordering::Release);
                break;
            }
            continue;
        }

        // 5. Consult `DecodeFairnessGate` to interleave chunked prefill & active decode ticks!
        let prefer_decode = fairness.should_prefer_decode(has_running, has_prefill);

        if prefer_decode {
            let t_dec = Instant::now();
            let model_guard = engine.model.lock();

            // 5a. Step `BatchQwen4Cache` multi-request batch (1 batched GPU forward for B >= 2!).
            if let Some(q4) = model_guard.as_qwen4()
                && let Some(grp) = batch_group.take()
                && let Some(surviving) = step_batched_decode_group(engine, q4, grp)
            {
                if surviving.members.len() == 1 {
                    // Demote back to single for optimal B=1 `async_eval` pipelining
                    let mut single = surviving.members.into_iter().next().unwrap();
                    if let Ok(extracted) = surviving.batch_cache.extract_row(0) {
                        single.cache = RequestCache::Qwen4(extracted);
                    }
                    running_singles.push_back(single);
                } else {
                    batch_group = Some(surviving);
                }
            }

            // 5b. Lightning MTP multi-request shared verification (`B >= 2` MTP requests):
            //     shares all heavy backbone linear/MoE/LM-head projections in ONE verify pass
            //     while preserving independent per-UID QsaIndexer/KV/GDN/PLE rollback and
            //     adaptive `BatchPolicy` + `ParkMemory`.
            let mtp_ready_count = running_singles
                .iter()
                .filter(|r| matches!(r.mode, DecodeMode::Mtp { .. }))
                .count();
            let info = model_guard.info();
            let max_spec_b = max_speculative_batch_size(
                info.has_rotating_window_cache,
                info.has_independent_ring_pointers,
                max_active,
            );
            if let Some(q4) = model_guard.as_qwen4()
                && mtp_ready_count >= 2
                && max_spec_b >= 2
                && q4.mtp.is_some()
            {
                let mut cohort = Vec::with_capacity(mtp_ready_count.min(max_spec_b));
                let mut others = VecDeque::with_capacity(running_singles.len());
                while let Some(r) = running_singles.pop_front() {
                    if matches!(r.mode, DecodeMode::Mtp { .. }) && cohort.len() < max_spec_b {
                        cohort.push(r);
                    } else {
                        others.push_back(r);
                    }
                }
                running_singles = others;

                let uids: Vec<u64> = cohort.iter().map(|r| r.uid).collect();
                let cohort_changed = mtp_policy
                    .as_ref()
                    .is_none_or(|p| p.uids() != uids.as_slice());
                if cohort_changed {
                    if let Some(old_pol) = mtp_policy.take() {
                        park_memory.record_retired(&old_pol);
                    }
                    let mut new_pol =
                        BatchPolicy::new(uids, engine.params.num_draft_tokens.max(1), false);
                    park_memory.seed(&mut new_pol);
                    mtp_policy = Some(new_pol);
                    mtp_last_depth = None;
                }
                park_memory.tick();
                let policy = mtp_policy.as_mut().unwrap();
                let survivors = step_lightning_mtp_cohort(
                    engine,
                    q4,
                    cohort,
                    policy,
                    &mut mtp_last_depth,
                    &mut park_memory,
                );
                for s in survivors {
                    running_singles.push_back(s);
                }
            } else if let Some(req) = running_singles.pop_front() {
                // Pause single-request async prefetch when another request is active/prefilling
                // so compatible standard requests merge cleanly into `BatchQwen4Cache`!
                let allow_async_prefetch =
                    batch_group.is_none() && running_singles.is_empty() && prefilling.is_empty();
                if let Some(still_running) =
                    step_single_decode_request(engine, &**model_guard, req, allow_async_prefetch)
                {
                    running_singles.push_back(still_running);
                }
            }

            fairness.record_decode(t_dec.elapsed().as_secs_f64() * 1000.0);
        } else if let Some(pre) = prefilling.pop_front() {
            let t_pre = Instant::now();
            let model_guard = engine.model.lock();
            match step_prefill_chunk(engine, &**model_guard, pre) {
                PrefillStepOutcome::MoreChunks(next_pre) => {
                    prefilling.push_back(*next_pre);
                }
                PrefillStepOutcome::ReadyToDecode(active) => {
                    running_singles.push_back(*active);
                }
                PrefillStepOutcome::Finished => {}
            }
            // Only accrue decode-fairness debt when active decode requests were actually
            // waiting during this prefill chunk; charging cold-start prefill when idle
            // would starve concurrent arrivals from entering Continuous Batching.
            if has_running {
                fairness.record_prefill(t_pre.elapsed().as_secs_f64() * 1000.0);
            }
        }
    }
}

fn abort_submitted_job(engine: &LlmEngine, job: SubmittedJob, reason: &str) {
    engine.unregister_cancel_token(&job.request_id);
    engine.base_state.update_stats(|s| {
        s.requests_active = s.requests_active.saturating_sub(1);
    });
    let _ = job.tx.send(GenerationEvent::Finished(GenerationSummary {
        finish_reason: reason.to_string(),
        prompt_tokens: 0,
        cached_tokens: 0,
        completion_tokens: 0,
        prefill_tok_s: 0.0,
        decode_tok_s: 0.0,
        ttft_ms: 0.0,
        mtp_drafted: 0,
        mtp_accepted: 0,
    }));
}

fn fail_active_decode_request(engine: &LlmEngine, mut req: ActiveDecodeRequest, err: MlxError) {
    if !req.pinned_prefix_blocks.is_empty() {
        if let Some(ref pc) = engine.prefix_cache {
            pc.lock().unpin_blocks(&req.pinned_prefix_blocks);
        }
        req.pinned_prefix_blocks.clear();
    }
    engine.unregister_cancel_token(&req.request_id);
    engine.base_state.update_stats(|s| {
        s.requests_active = s.requests_active.saturating_sub(1);
    });
    let _ = req.tx.send(GenerationEvent::Error(err.to_string()));
}

fn try_form_or_expand_batch_group(
    engine: &LlmEngine,
    config: &crate::config::Qwen4TextConfig,
    running_singles: &mut VecDeque<ActiveDecodeRequest>,
    batch_group: &mut Option<BatchedDecodeGroup>,
) {
    // Only merge when we have >= 2 compatible standard requests (or expanding an existing group).
    let compat_count = running_singles
        .iter()
        .filter(|r| r.can_join_batch(config))
        .count();
    let existing_count = batch_group.as_ref().map(|g| g.members.len()).unwrap_or(0);
    if existing_count + compat_count < 2 || compat_count == 0 {
        return;
    }

    let trace = &engine.base_state.trace;
    let mut ready_singles = Vec::with_capacity(compat_count);
    let mut remaining = VecDeque::with_capacity(running_singles.len());

    // First flush any in-flight `async_eval` single-token `pending_tok` on compatible singles
    // (updating `last_tok`, checking stop/length/cancel, emitting SSE) so they join the batch!
    while let Some(mut r) = running_singles.pop_front() {
        if !r.can_join_batch(config) {
            remaining.push_back(r);
            continue;
        }
        if r.is_cancelled() {
            r.flush_and_finish(engine, "cancelled".to_string());
            continue;
        }
        let pending_opt = match &mut r.mode {
            DecodeMode::Standard { pending_tok } => pending_tok.take(),
            _ => None,
        };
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
        if r.can_join_batch(config) {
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
                m.cache = RequestCache::Qwen4(c);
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
        .map(|m| m.cache.as_qwen4().cloned())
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

// ============================================================================
// 8. Prefill Preparation & Chunked Prefill Step (with Prefix & Vision Caches)
// ============================================================================

#[allow(clippy::type_complexity)]
fn prepare_prefilling_request(
    engine: &LlmEngine,
    model: &dyn LlmModel,
    mut job: SubmittedJob,
) -> Result<PrefillingRequest, (String, mpsc::UnboundedSender<GenerationEvent>, MlxError)> {
    let t_start = Instant::now();
    let params = &engine.params;
    let trace = &engine.base_state.trace;
    let adapter = engine.chat_adapter();

    // 1. Vision encoding with `VisionFeatureCache` (P1-10): cache hits skip BOTH image
    //    preprocessing and the 27-layer ViT forward pass!
    let mut cached_vis_embeds: Vec<MlxArray> = Vec::new();
    let mut grids: Vec<[i32; 3]> = Vec::new();
    let mut img_token_counts: Vec<usize> = Vec::new();
    let mut img_hashes: Vec<[u8; 32]> = Vec::new();

    if !job.req.raw_images.is_empty() {
        if let Some(q4) = model.as_qwen4() {
            let Some(vt) = q4.vision_tower.as_ref() else {
                return Err((
                    job.request_id,
                    job.tx,
                    MlxError::InvalidArg("vision_tower not loaded".into()),
                ));
            };
            for raw_bytes in &job.req.raw_images {
                let img_hash = VisionFeatureCache::image_sha256(raw_bytes);
                img_hashes.push(img_hash);

                let hit = engine.vision_cache.lock().get_by_hash(&img_hash);
                if let Some(feat) = hit {
                    cached_vis_embeds.push(feat.visual_embeds);
                    grids.push(feat.grid_thw);
                    img_token_counts.push(feat.num_vision_tokens);
                } else {
                    let pi = match preprocess_image_bytes(raw_bytes, &vt.preprocessor) {
                        Ok(v) => v,
                        Err(e) => return Err((job.request_id, job.tx, e)),
                    };
                    if let Some(vid) = q4.graph_ids.vision {
                        trace.inc_node(vid);
                    }
                    let vis_emb = match vt.forward(&pi.pixel_values, &[pi.grid_thw]) {
                        Ok(v) => v,
                        Err(e) => return Err((job.request_id, job.tx, e)),
                    };
                    let _ = engine.vision_cache.lock().insert_by_hash(
                        img_hash,
                        &vis_emb,
                        pi.grid_thw,
                        pi.num_vision_tokens,
                    );
                    cached_vis_embeds.push(vis_emb);
                    grids.push(pi.grid_thw);
                    img_token_counts.push(pi.num_vision_tokens);
                }
            }
        } else {
            if !model.has_vision() {
                return Err((
                    job.request_id,
                    job.tx,
                    MlxError::Core(rumlx_core::CoreError::UnsupportedCapability(format!(
                        "model `{}` does not support vision image inputs",
                        model.info().model_id
                    ))),
                ));
            }
            for raw_bytes in &job.req.raw_images {
                let img_hash = VisionFeatureCache::image_sha256(raw_bytes);
                img_hashes.push(img_hash);

                let hit = engine.vision_cache.lock().get_by_hash(&img_hash);
                if let Some(feat) = hit {
                    cached_vis_embeds.push(feat.visual_embeds);
                    img_token_counts.push(feat.num_vision_tokens);
                } else {
                    let (vis_emb, n_vis) = match model.encode_vision_image(raw_bytes) {
                        Ok(v) => v,
                        Err(e) => return Err((job.request_id, job.tx, e)),
                    };
                    let _ = engine.vision_cache.lock().insert_by_hash(
                        img_hash,
                        &vis_emb,
                        [1, 1, n_vis as i32],
                        n_vis,
                    );
                    cached_vis_embeds.push(vis_emb);
                    img_token_counts.push(n_vis);
                }
            }
        }

        // Patch placeholder `ChatPart::Image { num_tokens }` counts in order.
        let mut img_cursor = 0usize;
        for m in &mut job.req.messages {
            for part in &mut m.parts {
                if let ChatPart::Image { num_tokens } = part
                    && let Some(&cnt) = img_token_counts.get(img_cursor)
                {
                    *num_tokens = cnt;
                    img_cursor += 1;
                }
            }
        }
    }

    // 2. Render chat template through the active model's `ModelChatAdapter` (decoupled from Qwen4!).
    let (mut prompt_ids, in_thinking) = match adapter.encode_chat_prompt(
        &job.req.messages,
        &job.req.tools,
        &job.req.chat_options,
        &engine.tokenizer,
    ) {
        Ok(v) => v,
        Err(e) => {
            return Err((
                job.request_id,
                job.tx,
                MlxError::InvalidArg(format!("chat encoding failed: {e}")),
            ));
        }
    };
    if prompt_ids.is_empty() {
        return Err((
            job.request_id,
            job.tx,
            MlxError::InvalidArg("prompt produced 0 tokens".into()),
        ));
    }
    if prompt_ids.len() > params.max_context {
        let keep_from = prompt_ids.len() - params.max_context;
        prompt_ids.drain(..keep_from);
    }

    let image_pad_token_id = adapter.image_pad_token_id();
    // Build VLM `extra_key_ranges: Vec<(start_tok, end_tok, image_sha256)>` for multimodal
    // prefix cache isolation (P0-10)!
    let extra_key_ranges =
        build_vlm_extra_key_ranges(&prompt_ids, image_pad_token_id, &img_hashes);

    let mut stop_ids = job.req.sampling.stop_token_ids.clone();
    for &id in adapter.stop_token_ids() {
        if !stop_ids.contains(&id) {
            stop_ids.push(id);
        }
    }
    let seed = job.req.sampling.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(42)
    });
    let effective_max_tokens = job.req.sampling.max_tokens.min(params.max_context);

    let mut cached_tokens = 0usize;
    let mut pinned_prefix_blocks = Vec::new();
    let mut prev_last_hc: Option<MlxArray> = None;

    let (cache, mtp_cache, dflash_cache, generic_spec_state, multimodal) =
        if let Some(q4) = model.as_qwen4() {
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

        // 3. Block-Paged Prefix Cache lookup (works for BOTH text AND multimodal VLM prompts!)
        if !use_dflash
            && let Some(ref pc) = engine.prefix_cache
        {
            let match_res = pc.lock().match_and_restore(
                &prompt_ids,
                &extra_key_ranges,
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

        // 4. Prepare multimodal M-RoPE + spliced visual embeddings (fast-forwarding `vis_cursor`
        //    past any prefix-cached image tokens!).
        let multimodal = if !cached_vis_embeds.is_empty() {
            let Some(pad_id) = image_pad_token_id else {
                return Err((
                    job.request_id,
                    job.tx,
                    MlxError::InvalidArg("model chat adapter has no image_pad_token_id".into()),
                ));
            };
            let vt = q4.vision_tower.as_ref().unwrap();
            let visual_embeds = if cached_vis_embeds.len() == 1 {
                cached_vis_embeds.into_iter().next().unwrap()
            } else {
                let refs: Vec<&MlxArray> = cached_vis_embeds.iter().collect();
                match ops::concatenate(&refs, 0) {
                    Ok(v) => v,
                    Err(e) => return Err((job.request_id, job.tx, e)),
                }
            };
            let total_pad_count = prompt_ids.iter().filter(|&&id| id == pad_id).count();
            let total_vis_rows = visual_embeds.dim(0) as usize;
            if total_pad_count != total_vis_rows {
                return Err((
                    job.request_id,
                    job.tx,
                    MlxError::ShapeMismatch(format!(
                        "image_pad token count ({total_pad_count}) != visual_embeds rows ({total_vis_rows})"
                    )),
                ));
            }
            let mrope = match compute_mrope_prefill(
                &prompt_ids,
                pad_id,
                &grids,
                vt.config.spatial_merge_size,
                q4.config.text_config.rotary_dim() as usize,
                q4.config.text_config.rope_parameters.rope_theta,
                q4.config.text_config.mrope_section_array(),
                q4.config.text_config.rope_parameters.mrope_interleaved,
            ) {
                Ok(v) => v,
                Err(e) => return Err((job.request_id, job.tx, e)),
            };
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

        (
            RequestCache::Qwen4(cache),
            mtp_cache,
            dflash_cache,
            None,
            multimodal,
        )
    } else {
        let mut generic_cache = model.make_llm_cache(params);
        generic_cache.set_max_context(params.max_context);
        let spec_state = if model.speculative_max_draft_tokens() > 0 {
            model.make_speculative_state(params)
        } else {
            None
        };
        let multimodal = if !cached_vis_embeds.is_empty() {
            let Some(pad_id) = image_pad_token_id else {
                return Err((
                    job.request_id,
                    job.tx,
                    MlxError::InvalidArg("model chat adapter has no image_pad_token_id".into()),
                ));
            };
            let visual_embeds = if cached_vis_embeds.len() == 1 {
                cached_vis_embeds.into_iter().next().unwrap()
            } else {
                let refs: Vec<&MlxArray> = cached_vis_embeds.iter().collect();
                match ops::concatenate(&refs, 0) {
                    Ok(v) => v,
                    Err(e) => return Err((job.request_id, job.tx, e)),
                }
            };
            let total_pad_count = prompt_ids.iter().filter(|&&id| id == pad_id).count();
            let total_vis_rows = visual_embeds.dim(0) as usize;
            if total_pad_count != total_vis_rows {
                return Err((
                    job.request_id,
                    job.tx,
                    MlxError::ShapeMismatch(format!(
                        "image_pad token count ({total_pad_count}) != visual_embeds rows ({total_vis_rows})"
                    )),
                ));
            }
            Some(MultimodalPrefillContext {
                visual_embeds,
                mrope: None,
                vis_cursor: 0,
            })
        } else {
            None
        };
        (
            RequestCache::Generic(generic_cache),
            None,
            None,
            spec_state,
            multimodal,
        )
    };

    Ok(PrefillingRequest {
        request_id: job.request_id,
        tx: job.tx,
        cancel_flag: job.cancel_flag,
        _permit: job._permit,
        sampling: job.req.sampling,
        stop_ids,
        image_pad_token_id,
        effective_max_tokens,
        tools: job.req.tools,
        in_thinking,
        prompt_ids,
        extra_key_ranges,
        pinned_prefix_blocks,
        cached_tokens,
        cursor: cached_tokens,
        cache,
        mtp_cache,
        dflash_cache,
        dflash_target_chunks: Vec::new(),
        generic_spec_state,
        prev_last_hc,
        multimodal,
        key_gen: GpuKeyGen::new(seed),
        t_start,
    })
}

fn build_vlm_extra_key_ranges(
    prompt_ids: &[u32],
    image_pad_token_id: Option<u32>,
    img_hashes: &[[u8; 32]],
) -> Vec<(usize, usize, [u8; 32])> {
    if img_hashes.is_empty() {
        return Vec::new();
    }
    let Some(pad_id) = image_pad_token_id else {
        return Vec::new();
    };
    let mut ranges = Vec::with_capacity(img_hashes.len());
    let mut i = 0usize;
    let mut img_i = 0usize;
    while i < prompt_ids.len() && img_i < img_hashes.len() {
        if prompt_ids[i] == pad_id {
            let start = i;
            while i < prompt_ids.len() && prompt_ids[i] == pad_id {
                i += 1;
            }
            ranges.push((start, i, img_hashes[img_i]));
            img_i += 1;
        } else {
            i += 1;
        }
    }
    ranges
}

enum PrefillStepOutcome {
    MoreChunks(Box<PrefillingRequest>),
    ReadyToDecode(Box<ActiveDecodeRequest>),
    Finished,
}

fn compute_prefill_chunk_take(cursor: usize, prompt_len: usize, chunk_size: usize) -> usize {
    let remaining = prompt_len.saturating_sub(cursor);
    if remaining > chunk_size {
        let aligned_end = ((cursor + chunk_size) / PREFIX_BLOCK_SIZE) * PREFIX_BLOCK_SIZE;
        aligned_end
            .saturating_sub(cursor)
            .max(PREFIX_BLOCK_SIZE)
            .min(remaining)
    } else {
        remaining
    }
}

fn step_prefill_chunk(
    engine: &LlmEngine,
    model: &dyn LlmModel,
    mut pre: PrefillingRequest,
) -> PrefillStepOutcome {
    let prompt_len = pre.prompt_ids.len();
    let chunk_size = engine.params.prefill_chunk_size.max(PREFIX_BLOCK_SIZE);
    let trace = &engine.base_state.trace;

    let take = compute_prefill_chunk_take(pre.cursor, prompt_len, chunk_size);
    let is_final = pre.cursor + take == prompt_len;
    let chunk_tokens = pre.prompt_ids[pre.cursor..pre.cursor + take].to_vec();

    let logits_mode = if is_final {
        LogitsMode::LastTokenOnly
    } else {
        LogitsMode::Skip
    };

    if let Some(q4) = model.as_qwen4() {
        let chunk_res = (|| -> Result<(Option<MlxArray>, MlxArray, Option<MlxArray>), MlxError> {
            let q4_cache = pre.cache.qwen4_mut()?;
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
                    splice_visual_embeddings(&chunk_text_embeds, &chunk_tokens, pad_id, &vis_slice)?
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
                    &chunk_tokens,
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
                    &chunk_tokens,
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
                return PrefillStepOutcome::Finished;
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
            && let Some(q4_cache) = pre.cache.as_qwen4()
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
            return PrefillStepOutcome::MoreChunks(Box::new(pre));
        }

        let first_tok = match first_tok_arr.unwrap().item_u32() {
            Ok(t) => t,
            Err(e) => {
                fail_prefilling_request(engine, pre, e);
                return PrefillStepOutcome::Finished;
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
                        return PrefillStepOutcome::Finished;
                    }
                }
            };
            let draft_vocab = engine.draft_vocabulary.lock().clone();
            let turbo = match DFlashTurboSession::new(df, draft_vocab, target_cat.dtype()) {
                Ok(t) => t,
                Err(e) => {
                    fail_prefilling_request(engine, pre, e);
                    return PrefillStepOutcome::Finished;
                }
            };
            let causal_max_draft = df.default_causal_block_size().saturating_sub(1).max(1);
            DecodeMode::DFlash {
                turbo: Box::new(turbo),
                pending_target_hiddens: Some(target_cat),
                pending_draft: None,
                sizer: DFlashConfidenceSizer::new(causal_max_draft),
            }
        } else if let Some(mc) = pre.mtp_cache.take() {
            DecodeMode::Mtp {
                mtp_cache: mc,
                last_hc: last_h,
                depth_ctrl: DepthController::new(engine.params.num_draft_tokens),
                pending_draft: None,
                pending_catchup: PendingMtpCatchup::default(),
            }
        } else {
            DecodeMode::Standard { pending_tok: None }
        };

        return finalize_prefill_to_active(
            engine,
            pre,
            first_tok,
            prefill_tok_s,
            ttft_ms,
            mode,
        );
    }

    // Generic `LlmModel` prefill chunk path (all non-Qwen4 modern families + mocks).
    let generic_res = (|| -> Result<Option<MlxArray>, MlxError> {
        let out = if let Some(mm) = pre.multimodal.as_mut() {
            let pad_id = pre.image_pad_token_id.ok_or_else(|| {
                MlxError::InvalidArg("multimodal prefill missing image_pad_token_id".into())
            })?;
            let n_chunk_vis = chunk_tokens.iter().filter(|&&id| id == pad_id).count();
            if n_chunk_vis > 0 {
                let vis_slice = mm.visual_embeds.slice_axis(
                    0,
                    mm.vis_cursor as i32,
                    (mm.vis_cursor + n_chunk_vis) as i32,
                )?;
                mm.vis_cursor += n_chunk_vis;
                model.forward_multimodal_tokens_mode(
                    &chunk_tokens,
                    &[vis_slice],
                    pre.cache.as_dyn_mut(),
                    logits_mode,
                    Some(trace.as_ref()),
                )?
            } else {
                model.forward_tokens_mode(
                    &chunk_tokens,
                    pre.cache.as_dyn_mut(),
                    false,
                    logits_mode,
                    Some(trace.as_ref()),
                )?
            }
        } else {
            model.forward_tokens_mode(
                &chunk_tokens,
                pre.cache.as_dyn_mut(),
                false,
                logits_mode,
                Some(trace.as_ref()),
            )?
        };
        if let Some(ref mut spec_st) = pre.generic_spec_state {
            model.observe_speculative_taps_with_cache(
                &out.hidden_taps,
                &chunk_tokens,
                chunk_tokens.len(),
                pre.cache.as_dyn(),
                spec_st.as_mut(),
            )?;
        }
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
        let mut to_eval: Vec<&MlxArray> = Vec::new();
        if let Some(ref ft) = first_tok_arr {
            to_eval.push(ft);
        }
        pre.cache.collect_eval_arrays(&mut to_eval);
        if let Some(ref spec_st) = pre.generic_spec_state {
            spec_st.collect_eval_arrays(&mut to_eval);
        }
        eval_and_record_experts(&to_eval, &out.expert_indices, trace)?;
        Ok(first_tok_arr)
    })();

    let first_tok_arr = match generic_res {
        Ok(v) => v,
        Err(e) => {
            fail_prefilling_request(engine, pre, e);
            return PrefillStepOutcome::Finished;
        }
    };

    pre.cursor += take;
    if !is_final {
        return PrefillStepOutcome::MoreChunks(Box::new(pre));
    }

    let first_tok = match first_tok_arr.unwrap().item_u32() {
        Ok(t) => t,
        Err(e) => {
            fail_prefilling_request(engine, pre, e);
            return PrefillStepOutcome::Finished;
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

    let max_drafts = model.speculative_max_draft_tokens();
    let mode = if max_drafts > 0
        && let Some(state) = pre.generic_spec_state.take()
    {
        DecodeMode::GenericSpeculative {
            state,
            max_drafts,
            depth_ctrl: GenericSpecDepthController::new(max_drafts),
        }
    } else {
        DecodeMode::Standard { pending_tok: None }
    };

    finalize_prefill_to_active(
        engine,
        pre,
        first_tok,
        prefill_tok_s,
        ttft_ms,
        mode,
    )
}

fn finalize_prefill_to_active(
    engine: &LlmEngine,
    pre: PrefillingRequest,
    first_tok: u32,
    prefill_tok_s: f64,
    ttft_ms: f64,
    mode: DecodeMode,
) -> PrefillStepOutcome {
    let prompt_len = pre.prompt_ids.len();
    let stop_matcher = StopSequenceMatcher::new(pre.sampling.stop_sequences.clone());
    let resp_parser = engine
        .chat_adapter()
        .build_response_parser(pre.in_thinking, pre.tools);
    let context_copy = ContextCopy::new_wide_15(&pre.prompt_ids, ENTER_MATCH, true);
    let uid = engine.next_uid.fetch_add(1, Ordering::Relaxed);

    let mut active = ActiveDecodeRequest {
        uid,
        request_id: pre.request_id,
        tx: pre.tx,
        cancel_flag: pre.cancel_flag,
        _permit: pre._permit,
        sampling: pre.sampling,
        stop_ids: pre.stop_ids,
        effective_max_tokens: pre.effective_max_tokens,
        prompt_len,
        cached_tokens: pre.cached_tokens,
        pinned_prefix_blocks: pre.pinned_prefix_blocks,
        prefill_tok_s,
        ttft_ms,
        t_decode_start: Instant::now(),
        cache: pre.cache,
        mode,
        context_copy,
        pending_context_copy: None,
        decode_round: 0,
        key_gen: pre.key_gen,
        last_tok: first_tok,
        generated_ids: Vec::new(),
        utf8_decoder: IncrementalTokenDecoder::new(),
        stop_matcher,
        resp_parser,
        mtp_drafted: 0,
        mtp_accepted: 0,
    };

    if active.effective_max_tokens == 0 {
        active.flush_and_finish(engine, "length".to_string());
        return PrefillStepOutcome::Finished;
    }

    // Immediate emission of token 0 (never delayed!)
    if let Some(reason) = active.emit_tokens_coalesced(&[first_tok], &engine.tokenizer) {
        active.flush_and_finish(engine, reason);
        return PrefillStepOutcome::Finished;
    }
    engine.maybe_periodic_cache_sweep(1);

    if active.generated_ids.len() >= active.effective_max_tokens
        || active.cache.token_pos() >= engine.params.max_context
    {
        active.flush_and_finish(engine, "length".to_string());
        return PrefillStepOutcome::Finished;
    }

    PrefillStepOutcome::ReadyToDecode(Box::new(active))
}

fn fail_prefilling_request(engine: &LlmEngine, mut pre: PrefillingRequest, err: MlxError) {
    if !pre.pinned_prefix_blocks.is_empty() {
        if let Some(ref pc) = engine.prefix_cache {
            pc.lock().unpin_blocks(&pre.pinned_prefix_blocks);
        }
        pre.pinned_prefix_blocks.clear();
    }
    engine.unregister_cancel_token(&pre.request_id);
    engine.base_state.update_stats(|s| {
        s.requests_active = s.requests_active.saturating_sub(1);
    });
    let _ = pre.tx.send(GenerationEvent::Error(err.to_string()));
}

// ============================================================================
// 9. Batched Multi-Request Decode Tick (`BatchQwen4Cache`, P0-13)
// ============================================================================

fn step_batched_decode_group(
    engine: &LlmEngine,
    model: &Qwen4Model,
    mut grp: BatchedDecodeGroup,
) -> Option<BatchedDecodeGroup> {
    let trace = &engine.base_state.trace;

    // 1. Drop any cancelled members BEFORE launching the batched forward pass.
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
        && grp.batch_cache.filter_indices(&keep_indices).is_err()
    {
        for m in remaining_members {
            let _ = m
                .tx
                .send(GenerationEvent::Error("BatchQwen4Cache filter failed".into()));
            m.flush_and_finish(engine, "error".to_string());
        }
        return None;
    }
    grp.members = remaining_members;

    // 2. Run ONE batched forward pass for ALL `B` sequences simultaneously!
    let last_toks: Vec<u32> = grp.members.iter().map(|m| m.last_tok).collect();
    let b = grp.members.len();
    if b >= 2 {
        engine.batch_decode_steps.fetch_add(1, Ordering::Relaxed);
    }
    let step_res = (|| -> Result<Vec<u32>, MlxError> {
        let out = model.forward_tokens_batched(&last_toks, &mut grp.batch_cache, Some(trace))?;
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
            for m in grp.members {
                let _ = m.tx.send(GenerationEvent::Error(e.to_string()));
                engine.unregister_cancel_token(&m.request_id);
                engine.base_state.update_stats(|s| {
                    s.requests_active = s.requests_active.saturating_sub(1);
                });
            }
            return None;
        }
    };

    engine.maybe_periodic_cache_sweep(next_toks.len() as u64);

    // 3. Emit tokens & compact finished sequences out of `BatchQwen4Cache`.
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
        } else {
            survivor_indices.push(idx);
            survivors.push(m);
        }
    }

    if survivors.is_empty() {
        return None;
    }
    if survivor_indices.len() != grp.batch_cache.batch_size()
        && grp.batch_cache.filter_indices(&survivor_indices).is_err()
    {
        for m in survivors {
            m.flush_and_finish(engine, "length".to_string());
        }
        return None;
    }
    grp.members = survivors;
    Some(grp)
}

/// Lightning MTP multi-request shared verification cohort tick (`B >= 2`):
/// - When [`BatchPolicy::needs_standard`] is true (baseline `score(0)` calibration or parked
///   after 4 `<0.9x` clear losses), runs ONE shared 1-token forward across all `B` UIDs,
///   queues lazy MTP catchup per UID, and feeds `policy.observe_standard(ms)`.
/// - Otherwise drafts per UID (using `pending_context_copy`, `pending_draft`, or per-UID
///   MTP chain with [`CoarseDraftHead`]), verifies ALL `B` UIDs in ONE shared
///   [`LightningMtpCoordinator::verify_shared_batch`] forward armed with `VerifyFast` or
///   `VerifyRowExact`, independently rolls back each UID to its heterogeneous `accepted_b`,
///   probes `ContextCopy-15` BEFORE next draft, and updates `BatchPolicy` + `ParkMemory`.
fn step_lightning_mtp_cohort(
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
                        cache: r.cache.qwen4_mut()?,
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
            // `verify_shared_batch` uses deferred GDN commit even for W=1 -> commit accepted=0, draft_k=0!
            let rb_res = req
                .cache
                .qwen4_mut()
                .and_then(|c| LightningMtpCoordinator::rollback_request(model, c, 0, 0));
            if let Err(e) = rb_res {
                fail_active_decode_request(engine, req, e);
                continue;
            }
            if let DecodeMode::Mtp {
                mtp_cache,
                last_hc,
                pending_draft,
                pending_catchup,
                ..
            } = &mut req.mode
            {
                if let Some(pd) = pending_draft.take() {
                    // Roll back pre-launched draft steps 1..draft_k to `offset_after_step0`.
                    // Anchor `(last_hc, req.last_tok)` is already in `mtp_cache`; do NOT re-queue!
                    pd.step0_snap.rollback_mtp_cache(mtp_cache);
                } else {
                    pending_catchup.push(last_hc.clone(), req.last_tok);
                }
                *last_hc = next_hc;
            }
            req.last_tok = tok;
            req.context_copy.push_tokens(&[tok]);
            req.decode_round += 1;
            if let Some(reason) = req.emit_tokens_coalesced_ex(&[tok], &engine.tokenizer, true) {
                req.flush_and_finish(engine, reason);
            } else if req.generated_ids.len() >= req.effective_max_tokens
                || req.cache.token_pos() >= engine.params.max_context
            {
                req.flush_and_finish(engine, "length".to_string());
            } else {
                survivors.push(req);
            }
        }
        return survivors;
    }

    // 3. Active Lightning MTP shared verification across B requests!
    let target_depth = policy.cur_depth().clamp(1, engine.params.num_draft_tokens.max(1));
    let mut per_req_windows: Vec<Vec<u32>> = Vec::with_capacity(active.len());
    let mut per_req_draft_toks: Vec<Vec<u32>> = Vec::with_capacity(active.len());
    let mut per_req_draft_arrs: Vec<Vec<MlxArray>> = Vec::with_capacity(active.len());
    let mut per_req_densities: Vec<Vec<DraftDensityGpu>> = Vec::with_capacity(active.len());
    let mut per_req_step0_snaps: Vec<Option<MtpStep0Snapshot>> = Vec::with_capacity(active.len());
    let mut per_req_from_cc: Vec<bool> = Vec::with_capacity(active.len());
    let mut per_req_anchor_in_mtp: Vec<bool> = Vec::with_capacity(active.len());
    let mut draft_experts: Vec<(usize, MlxArray)> = Vec::new();

    for req in &mut active {
        let cur_pos = req.cache.token_pos();
        let rem_budget = req.effective_max_tokens.saturating_sub(req.generated_ids.len());
        let max_by_ctx = engine.params.max_context.saturating_sub(cur_pos + 1);
        let req_k = target_depth.min(rem_budget.max(1)).min(max_by_ctx);

        // Probe pending ContextCopy first (zero draft forward!)
        let cc_opt = if req_k >= 2 && req.sampling.is_greedy() {
            req.pending_context_copy.take().or_else(|| {
                let max_cc = MAX_COPY.min(rem_budget.max(1)).min(max_by_ctx);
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
            let mut anchor_in_mtp = false;
            if let DecodeMode::Mtp {
                mtp_cache,
                pending_draft,
                ..
            } = &mut req.mode
                && let Some(pd) = pending_draft.take()
            {
                pd.step0_snap.rollback_mtp_cache(mtp_cache);
                anchor_in_mtp = true;
            }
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
            let mut anchor_in_mtp = false;
            if let DecodeMode::Mtp {
                mtp_cache,
                pending_draft,
                ..
            } = &mut req.mode
                && let Some(pd) = pending_draft.take()
            {
                pd.step0_snap.rollback_mtp_cache(mtp_cache);
                anchor_in_mtp = true;
            }
            per_req_windows.push(vec![req.last_tok]);
            per_req_draft_toks.push(Vec::new());
            per_req_draft_arrs.push(Vec::new());
            per_req_densities.push(Vec::new());
            per_req_step0_snaps.push(None);
            per_req_from_cc.push(false);
            per_req_anchor_in_mtp.push(anchor_in_mtp);
            continue;
        }

        let draft_res = match &mut req.mode {
            DecodeMode::Mtp {
                mtp_cache,
                last_hc,
                pending_draft,
                pending_catchup,
                ..
            } => {
                if let Some(mut pd) = pending_draft.take() {
                    if pd.draft_k > req_k {
                        pd.draft_tok_arrs.truncate(req_k);
                        pd.draft_densities.truncate(req_k);
                        match pd.draft_toks_cat.slice_axis(0, 0, req_k as i32) {
                            Ok(sliced) => {
                                pd.draft_toks_cat = sliced;
                                pd.draft_k = req_k;
                                Ok(pd)
                            }
                            Err(e) => Err(e),
                        }
                    } else {
                        Ok(pd)
                    }
                } else if !pending_catchup.is_empty()
                    && let Err(e) = with_qmm_dispatch_mode(engine.verify_dispatch_mode(), || {
                        let mrope_delta = req.cache.qwen4()?.mrope_position_delta;
                        pending_catchup.flush_into_mtp(
                            model,
                            mtp,
                            mtp_cache,
                            mrope_delta,
                            Some(trace),
                        )
                    })
                {
                    Err(e)
                } else {
                    let coarse_guard = engine.coarse_draft_head.lock();
                    req.cache.qwen4().and_then(|c| {
                        build_gpu_mtp_draft_chain_from_scratch(
                            model,
                            mtp,
                            mtp_cache,
                            last_hc,
                            req.last_tok,
                            req_k,
                            c.mrope_position_delta,
                            &req.generated_ids,
                            &req.sampling,
                            &mut req.key_gen,
                            coarse_guard.as_ref(),
                            trace,
                        )
                    })
                }
            }
            _ => unreachable!(),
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
                    cache: r.cache.qwen4_mut()?,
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
                summary_arrs.push(gpu_verify_speculative_round(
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

    // 5. Independent per-UID rollback (QsaIndexer + KV + GDN + PLE + MTP cache), ContextCopy-15
    //    pre-draft probe, and coalesced emission!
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

        let rb_res = req
            .cache
            .qwen4_mut()
            .and_then(|c| LightningMtpCoordinator::rollback_request(model, c, accepted, draft_k));
        if let Err(e) = rb_res {
            fail_active_decode_request(engine, req, e);
            continue;
        }

        // Resync per-UID MTP head cache / lazy catchup
        if let DecodeMode::Mtp {
            mtp_cache,
            last_hc,
            pending_catchup,
            ..
        } = &mut req.mode
        {
            if let Some(step0_snap) = per_req_step0_snaps[b].take() {
                step0_snap.rollback_mtp_cache(mtp_cache);
                if accepted > 0 {
                    for (i, &d_tok) in per_req_draft_toks[b][..accepted].iter().enumerate() {
                        if let Ok(h_i) = hc_win.slice_axis(1, i as i32, i as i32 + 1) {
                            pending_catchup.push(h_i, d_tok);
                        }
                    }
                }
            } else {
                // ContextCopy or 0-draft round: push exact committed pairs into lazy catchup.
                // Skip `(last_hc, req.last_tok)` if a pre-launched draft already rolled `mtp_cache`
                // back to `offset_after_step0` (preventing duplicate step-0 anchor ingestion).
                if !per_req_anchor_in_mtp[b] {
                    pending_catchup.push(last_hc.clone(), req.last_tok);
                }
                for (i, &d_tok) in per_req_draft_toks[b][..accepted].iter().enumerate() {
                    if let Ok(h_i) = hc_win.slice_axis(1, i as i32, i as i32 + 1) {
                        pending_catchup.push(h_i, d_tok);
                    }
                }
            }
            if let Ok(next_h) = hc_win.slice_axis(1, accepted as i32, accepted as i32 + 1) {
                *last_hc = next_h;
            }
        }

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

        // Feed committed tokens & probe ContextCopy-15 BEFORE next draft round!
        req.context_copy.push_tokens(&emitted);
        req.decode_round += 1;

        let stop_reason = req.emit_tokens_coalesced_ex(&emitted, &engine.tokenizer, true);
        if let Some(reason) = stop_reason {
            req.flush_and_finish(engine, reason);
        } else if req.generated_ids.len() >= req.effective_max_tokens
            || req.cache.token_pos() >= engine.params.max_context
        {
            req.flush_and_finish(engine, "length".to_string());
        } else {
            if req.sampling.is_greedy() {
                let rem = req.effective_max_tokens.saturating_sub(req.generated_ids.len());
                let max_ctx = engine
                    .params
                    .max_context
                    .saturating_sub(req.cache.token_pos() + 1);
                let max_cc = MAX_COPY.min(rem).min(max_ctx);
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
// 10. Single-Request Decode Tick (Standard / Async MTP / ContextCopy / DFlash2)
// ============================================================================

fn step_single_decode_request(
    engine: &LlmEngine,
    model: &dyn LlmModel,
    mut req: ActiveDecodeRequest,
    allow_async_prefetch: bool,
) -> Option<ActiveDecodeRequest> {
    if req.is_cancelled() {
        req.flush_and_finish(engine, "cancelled".to_string());
        return None;
    }
    if req.generated_ids.len() >= req.effective_max_tokens
        || req.cache.token_pos() >= engine.params.max_context
    {
        req.flush_and_finish(engine, "length".to_string());
        return None;
    }

    let outcome = match (&req.mode, model.as_qwen4()) {
        (DecodeMode::Standard { .. }, Some(q4)) => {
            step_standard_decode(engine, q4, &mut req, allow_async_prefetch)
        }
        (DecodeMode::Standard { .. }, None) => {
            step_generic_standard_decode(engine, model, &mut req, allow_async_prefetch)
        }
        (DecodeMode::GenericSpeculative { .. }, None) => {
            step_generic_speculative_round(engine, model, &mut req)
        }
        (DecodeMode::Mtp { .. }, Some(q4)) => step_async_mtp_round(engine, q4, &mut req),
        (DecodeMode::DFlash { .. }, Some(q4)) => step_dflash_round(engine, q4, &mut req),
        (_, None) => Err(MlxError::InvalidArg(
            "Qwen4 speculative decode mode invoked on non-Qwen4 LlmModel".into(),
        )),
        (DecodeMode::GenericSpeculative { .. }, Some(_)) => Err(MlxError::InvalidArg(
            "GenericSpeculative decode mode invoked on Qwen4Model".into(),
        )),
    };

    match outcome {
        Ok(Some(finish_reason)) => {
            req.flush_and_finish(engine, finish_reason);
            None
        }
        Ok(None) => {
            if req.generated_ids.len() >= req.effective_max_tokens
                || req.cache.token_pos() >= engine.params.max_context
            {
                req.flush_and_finish(engine, "length".to_string());
                None
            } else {
                Some(req)
            }
        }
        Err(e) => {
            fail_active_decode_request(engine, req, e);
            None
        }
    }
}

/// Generic single-token GPU-sampled decode step with `async_eval` pipelining and optional
/// 3-gram `ContextCopy-15` acceleration for any non-Qwen4 [`LlmModel`] implementation.
fn step_generic_standard_decode(
    engine: &LlmEngine,
    model: &dyn LlmModel,
    req: &mut ActiveDecodeRequest,
    allow_async_prefetch: bool,
) -> Result<Option<String>, MlxError> {
    let trace = &engine.base_state.trace;

    // Optional 3-gram ContextCopy-15 fast draft on greedy prompts when supported by the model!
    let has_pending = matches!(&req.mode, DecodeMode::Standard { pending_tok: Some(_) });
    if !has_pending && model.supports_context_copy() && req.sampling.is_greedy() {
        let remaining_budget = req.effective_max_tokens.saturating_sub(req.generated_ids.len());
        let max_ctx_draft = engine
            .params
            .max_context
            .saturating_sub(req.cache.token_pos() + 1);
        let max_cc = MAX_COPY
            .min(remaining_budget.max(1))
            .min(max_ctx_draft);
        let cc_opt = req.pending_context_copy.take().or_else(|| {
            if max_cc >= 2 {
                req.context_copy.propose_window(max_cc, Some(max_cc))
            } else {
                None
            }
        });
        if let Some(cc_drafts) = cc_opt {
            return execute_generic_context_copy_verify_round(engine, model, req, &cc_drafts);
        }
    }

    // Zero-bubble 1-ahead GPU-tensor pipeline for models supporting `forward_token_array_mode`
    // (e.g. Inkling-2-Mini): launches token `t+1` directly from the in-flight GPU `tok_arr` of
    // token `t` BEFORE waiting for `tok_arr.item_u32()`, completely hiding 48-visit host graph
    // construction (~2.5–3 ms/tok) behind GPU execution of token `t`!
    if allow_async_prefetch
        && model.supports_gpu_token_array_forward()
        && !model.supports_context_copy()
        && !req.sampling.has_penalties()
    {
        let (cur_tok_arr, cur_experts) = match &mut req.mode {
            DecodeMode::Standard { pending_tok } => match pending_tok.take() {
                Some(p) => p,
                None => launch_generic_gpu_decode_step(model, req, &[], trace)?,
            },
            _ => unreachable!(),
        };

        let can_prefetch_next = req.generated_ids.len() + 1 < req.effective_max_tokens
            && req.cache.token_pos() + 1 < engine.params.max_context
            && !req.is_cancelled();
        if can_prefetch_next {
            let next_out = model.forward_token_array_mode(
                &cur_tok_arr,
                req.cache.as_dyn_mut(),
                false,
                LogitsMode::LastTokenOnly,
                Some(trace),
            )?;
            let next_key = req.key_gen.next_key()?;
            let next_tok_arr =
                gpu_sample_from_logits(&next_out.logits, &[], &req.sampling, Some(&next_key))?
                    .reshape(&[1])?
                    .astype(Dtype::UInt32)?;
            let mut async_refs: Vec<&MlxArray> = vec![&next_tok_arr];
            if trace.expert_tracing_enabled() {
                for (_, tk) in &next_out.expert_indices {
                    async_refs.push(tk);
                }
            }
            async_eval(&async_refs)?;
            if let DecodeMode::Standard { pending_tok } = &mut req.mode {
                *pending_tok = Some((next_tok_arr, next_out.expert_indices));
            }
        }

        eval_and_record_experts(&[&cur_tok_arr], &cur_experts, trace)?;
        let tok = cur_tok_arr.item_u32()?;
        req.last_tok = tok;
        req.decode_round += 1;
        engine.maybe_periodic_cache_sweep(1);
        return Ok(req.emit_tokens_coalesced(&[tok], &engine.tokenizer));
    }

    let (tok_arr, expert_indices) = match &mut req.mode {
        DecodeMode::Standard { pending_tok } => match pending_tok.take() {
            Some(p) => p,
            None => {
                let hist = req.generated_ids.clone();
                launch_generic_gpu_decode_step(model, req, &hist, trace)?
            }
        },
        _ => unreachable!(),
    };

    eval_and_record_experts(&[&tok_arr], &expert_indices, trace)?;
    let tok = tok_arr.item_u32()?;
    req.last_tok = tok;
    req.decode_round += 1;

    let is_stop_id = req.stop_ids.contains(&tok);
    let will_hit_max = req.generated_ids.len() + 1 >= req.effective_max_tokens;
    let has_ctx_room = req.cache.token_pos() < engine.params.max_context;
    let next_cancelled = req.is_cancelled();

    let mut pushed_cc = false;
    if model.supports_context_copy() && !is_stop_id && !will_hit_max && has_ctx_room && !next_cancelled {
        req.context_copy.push_token(tok);
        pushed_cc = true;
        if req.sampling.is_greedy() {
            let next_rem = req
                .effective_max_tokens
                .saturating_sub(req.generated_ids.len() + 1);
            let next_ctx = engine
                .params
                .max_context
                .saturating_sub(req.cache.token_pos() + 1);
            let max_cc = MAX_COPY.min(next_rem).min(next_ctx);
            if max_cc >= 2 {
                req.pending_context_copy = req.context_copy.propose_window(max_cc, Some(max_cc));
            }
        }
    }

    if allow_async_prefetch
        && req.pending_context_copy.is_none()
        && !is_stop_id
        && !will_hit_max
        && has_ctx_room
        && !next_cancelled
    {
        let mut next_hist = req.generated_ids.clone();
        next_hist.push(tok);
        let next_pending = launch_generic_gpu_decode_step(model, req, &next_hist, trace)?;
        if let DecodeMode::Standard { pending_tok } = &mut req.mode {
            *pending_tok = Some(next_pending);
        }
    }

    engine.maybe_periodic_cache_sweep(1);
    Ok(req.emit_tokens_coalesced_ex(&[tok], &engine.tokenizer, pushed_cc))
}

/// Runs a 0-draft-forward 3-gram `ContextCopy-15` speculative verify round on any generic
/// [`LlmModel`] supporting [`LlmModel::rollback_cache`].
fn execute_generic_context_copy_verify_round(
    engine: &LlmEngine,
    model: &dyn LlmModel,
    req: &mut ActiveDecodeRequest,
    draft_tokens: &[u32],
) -> Result<Option<String>, MlxError> {
    let trace = &engine.base_state.trace;
    let draft_k = draft_tokens.len();
    let mut verify_ids = Vec::with_capacity(draft_k + 1);
    verify_ids.push(req.last_tok);
    verify_ids.extend_from_slice(draft_tokens);
    let verify_out = with_qmm_dispatch_mode(engine.verify_dispatch_mode(), || {
        model.forward_tokens_mode(
            &verify_ids,
            req.cache.as_dyn_mut(),
            true,
            LogitsMode::AllTokens,
            Some(trace),
        )
    })?;

    let mut draft_arrs = Vec::with_capacity(draft_k);
    let mut densities = Vec::with_capacity(draft_k);
    for &t in draft_tokens {
        draft_arrs.push(MlxArray::from_slice_i32(&[t as i32], &[1])?);
        densities.push(DraftDensityGpu::Greedy);
    }

    let summary_arr = gpu_verify_speculative_round(
        &verify_out.logits,
        &draft_arrs,
        &densities,
        &req.generated_ids,
        &req.sampling,
        &mut req.key_gen,
    )?;
    eval_and_record_experts(&[&summary_arr], &verify_out.expert_indices, trace)?;
    let summary = summary_arr.to_vec_i32()?;
    let accepted = (summary[0].max(0) as usize).min(draft_k);
    let final_tok = summary[1] as u32;

    model.rollback_cache(req.cache.as_dyn_mut(), accepted, draft_k)?;

    req.context_copy.observe(accepted, draft_k);
    if req.decode_round >= 1 {
        engine
            .context_copy_warm_hits
            .fetch_add(1, Ordering::Relaxed);
    }

    let mut emitted_round = Vec::with_capacity(accepted + 1);
    emitted_round.extend_from_slice(&draft_tokens[..accepted]);
    emitted_round.push(final_tok);
    req.mtp_drafted += draft_k as u64;
    req.mtp_accepted += accepted as u64;
    req.last_tok = final_tok;
    req.context_copy.push_tokens(&emitted_round);
    req.decode_round += 1;

    engine.maybe_periodic_cache_sweep(emitted_round.len() as u64);
    let stop_reason = req.emit_tokens_coalesced_ex(&emitted_round, &engine.tokenizer, true);
    if stop_reason.is_none() && req.sampling.is_greedy() {
        let next_rem = req.effective_max_tokens.saturating_sub(req.generated_ids.len());
        let next_ctx = engine
            .params
            .max_context
            .saturating_sub(req.cache.token_pos() + 1);
        let max_cc = MAX_COPY.min(next_rem).min(next_ctx);
        if max_cc >= 2 {
            req.pending_context_copy = req.context_copy.propose_window(max_cc, Some(max_cc));
        }
    }
    Ok(stop_reason)
}

fn launch_generic_gpu_decode_step(
    model: &dyn LlmModel,
    req: &mut ActiveDecodeRequest,
    history: &[u32],
    trace: &TraceRegistry,
) -> Result<(MlxArray, Vec<(usize, MlxArray)>), MlxError> {
    let out = model.forward_decode_step(req.last_tok, req.cache.as_dyn_mut(), Some(trace))?;
    let key = req.key_gen.next_key()?;
    let tok_arr = gpu_sample_from_logits(&out.logits, history, &req.sampling, Some(&key))?
        .reshape(&[1])?
        .astype(Dtype::UInt32)?;
    let mut async_refs: Vec<&MlxArray> = vec![&tok_arr];
    if trace.expert_tracing_enabled() {
        for (_, tk) in &out.expert_indices {
            async_refs.push(tk);
        }
    }
    async_eval(&async_refs)?;
    Ok((tok_arr, out.expert_indices))
}

/// Generic speculative decode round for any non-Qwen4 [`LlmModel`] implementing
/// `propose_speculative_drafts` / `observe_speculative_taps` / `rollback_cache`
/// (e.g., Inkling-2-Mini bidirectional DSpark, Inkling Small 8-head MTP).
fn step_generic_speculative_round(
    engine: &LlmEngine,
    model: &dyn LlmModel,
    req: &mut ActiveDecodeRequest,
) -> Result<Option<String>, MlxError> {
    let t_round = Instant::now();
    let trace = &engine.base_state.trace;
    let remaining_budget = req.effective_max_tokens.saturating_sub(req.generated_ids.len());
    let max_draft_by_ctx = engine
        .params
        .max_context
        .saturating_sub(req.cache.token_pos() + 1);
    let max_limit = remaining_budget.saturating_sub(1).min(max_draft_by_ctx);
    let (max_drafts, chosen_k) = match &req.mode {
        DecodeMode::GenericSpeculative {
            max_drafts,
            depth_ctrl,
            ..
        } => {
            let cap = (*max_drafts).min(max_limit);
            (*max_drafts, depth_ctrl.choose_depth(cap))
        }
        _ => unreachable!(),
    };

    // Tail token fallback when remaining budget or context room allows only 1 token.
    if max_drafts.min(max_limit) == 0 || chosen_k == 0 {
        let anchor = req.last_tok;
        let out = model.forward_decode_step(anchor, req.cache.as_dyn_mut(), Some(trace))?;
        let key = req.key_gen.next_key()?;
        let tok_arr =
            gpu_sample_from_logits(&out.logits, &req.generated_ids, &req.sampling, Some(&key))?
                .reshape(&[1])?
                .astype(Dtype::UInt32)?;
        if let DecodeMode::GenericSpeculative { state, .. } = &mut req.mode {
            model.observe_speculative_taps_with_cache(
                &out.hidden_taps,
                &[anchor],
                1,
                req.cache.as_dyn(),
                state.as_mut(),
            )?;
        }
        eval_and_record_experts(&[&tok_arr], &out.expert_indices, trace)?;
        let tok = tok_arr.item_u32()?;
        req.last_tok = tok;
        req.decode_round += 1;
        engine.maybe_periodic_cache_sweep(1);
        return Ok(req.emit_tokens_coalesced(&[tok], &engine.tokenizer));
    }

    // 1. Optional zero-draft-forward 3-gram ContextCopy fast path on greedy prompts
    //    (mirrors `3rd/omlx/omlx/patches/inkling2/dspark.py:380`: `drafter.context_copy = True`).
    //    Allows up to `MAX_COPY` (15) tokens per verify pass (matching oMLX's 16-row verify cap).
    let cc_enabled = engine.params.context_copy_enabled.unwrap_or(true);
    let cc_drafts_opt = if cc_enabled && req.sampling.is_greedy() {
        let cc_cap = MAX_COPY.min(max_limit);
        if cc_cap >= 2 {
            req.context_copy.propose_window(cc_cap, Some(cc_cap))
        } else {
            None
        }
    } else {
        None
    };

    let (used_context_copy, draft_tokens_opt, draft_cat_opt, proposal_tokens, raw_densities) =
        if let Some(cc_toks) = cc_drafts_opt {
        let mut arrs = Vec::with_capacity(cc_toks.len());
        let mut dens = Vec::with_capacity(cc_toks.len());
        for &t in &cc_toks {
            arrs.push(MlxArray::from_slice_i32(&[t as i32], &[1])?);
            dens.push(GenericDraftDensity::Greedy);
        }
        (true, Some(cc_toks), None, arrs, dens)
    } else {
        let draft_k = chosen_k;
        // Propose `draft_k` tokens on GPU from the model's speculative drafter.
        let hist_gpu = if req.sampling.has_penalties() {
            history_slice_to_gpu(&req.generated_ids, req.sampling.repetition_context_size)?
        } else {
            None
        };
        let gpu_cfg = req.sampling.to_gpu_config();
        let mut rng_keys = Vec::new();
        if !req.sampling.is_greedy() {
            rng_keys.reserve(draft_k);
            for _ in 0..draft_k {
                rng_keys.push(req.key_gen.next_key()?);
            }
        }
        let proposal = match &mut req.mode {
            DecodeMode::GenericSpeculative { state, .. } => model.propose_speculative_drafts(
                req.last_tok,
                draft_k,
                hist_gpu.as_ref(),
                &gpu_cfg,
                &rng_keys,
                state.as_mut(),
            )?,
            _ => unreachable!(),
        };

        let actual_k = proposal.tokens.len();
        if actual_k == 0 {
            let anchor = req.last_tok;
            let out = model.forward_decode_step(anchor, req.cache.as_dyn_mut(), Some(trace))?;
            let key = req.key_gen.next_key()?;
            let tok_arr =
                gpu_sample_from_logits(&out.logits, &req.generated_ids, &req.sampling, Some(&key))?
                    .reshape(&[1])?
                    .astype(Dtype::UInt32)?;
            if let DecodeMode::GenericSpeculative { state, .. } = &mut req.mode {
                model.observe_speculative_taps_with_cache(
                    &out.hidden_taps,
                    &[anchor],
                    1,
                    req.cache.as_dyn(),
                    state.as_mut(),
                )?;
            }
            eval_and_record_experts(&[&tok_arr], &out.expert_indices, trace)?;
            let tok = tok_arr.item_u32()?;
            req.last_tok = tok;
            req.decode_round += 1;
            engine.maybe_periodic_cache_sweep(1);
            return Ok(req.emit_tokens_coalesced(&[tok], &engine.tokenizer));
        }

        let d_refs: Vec<&MlxArray> = proposal.tokens.iter().collect();
        let draft_toks_cat = if d_refs.len() == 1 {
            d_refs[0].reshape(&[1])?.astype(Dtype::Int32)?
        } else {
            ops::concatenate(&d_refs, 0)?
                .reshape(&[actual_k as i32])?
                .astype(Dtype::Int32)?
        };
        if model.supports_gpu_token_array_forward() {
            // Kick off drafter GPU execution asynchronously while host builds the 48-visit verify
            // graph directly from `draft_toks_cat` — eliminates the mid-round GPU idle bubble!
            async_eval(&[&draft_toks_cat])?;
            (false, None, Some(draft_toks_cat), proposal.tokens, proposal.densities)
        } else {
            eval_with_retry(&[&draft_toks_cat], 2)?;
            let draft_tokens: Vec<u32> = draft_toks_cat
                .to_vec_i32()?
                .into_iter()
                .map(|x| x as u32)
                .collect();
            (false, Some(draft_tokens), None, proposal.tokens, proposal.densities)
        }
    };

    let actual_k = proposal_tokens.len();

    // 2. Verify `[last_tok, d_0 .. d_{k-1}]` in ONE target forward pass!
    let verify_out = if let Some(ref draft_cat) = draft_cat_opt {
        let anchor_arr = MlxArray::from_slice_i32(&[req.last_tok as i32], &[1])?;
        let verify_arr = ops::concatenate(&[&anchor_arr, draft_cat], 0)?;
        with_qmm_dispatch_mode(engine.verify_dispatch_mode(), || {
            model.forward_token_array_mode(
                &verify_arr,
                req.cache.as_dyn_mut(),
                true,
                LogitsMode::AllTokens,
                Some(trace),
            )
        })?
    } else {
        let draft_tokens = draft_tokens_opt.as_ref().unwrap();
        let mut verify_seq = Vec::with_capacity(actual_k + 1);
        verify_seq.push(req.last_tok);
        verify_seq.extend_from_slice(draft_tokens);
        with_qmm_dispatch_mode(engine.verify_dispatch_mode(), || {
            model.forward_tokens_mode(
                &verify_seq,
                req.cache.as_dyn_mut(),
                true,
                LogitsMode::AllTokens,
                Some(trace),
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

    let summary_arr = gpu_verify_speculative_round(
        &verify_out.logits,
        &proposal_tokens,
        &draft_densities,
        &req.generated_ids,
        &req.sampling,
        &mut req.key_gen,
    )?;

    let mut to_eval: Vec<&MlxArray> = vec![&summary_arr];
    if let Some(ref draft_cat) = draft_cat_opt {
        to_eval.push(draft_cat);
    }
    for tap in &verify_out.hidden_taps {
        to_eval.push(&tap.tensor);
    }
    eval_and_record_experts(&to_eval, &verify_out.expert_indices, trace)?;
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
    verify_seq.push(req.last_tok);
    verify_seq.extend_from_slice(&draft_tokens);

    // 3. Roll back rejected target KV/conv states and feed ONLY committed taps (`accepted + 1`)
    //    into the drafter state (even after ContextCopy rounds so the drafter stays in lockstep!).
    model.rollback_cache(req.cache.as_dyn_mut(), accepted, actual_k)?;
    let round_ms = t_round.elapsed().as_secs_f64() * 1000.0;
    if let DecodeMode::GenericSpeculative {
        state, depth_ctrl, ..
    } = &mut req.mode
    {
        if !used_context_copy {
            depth_ctrl.observe(actual_k, accepted, round_ms);
        }
        model.observe_speculative_taps_with_cache(
            &verify_out.hidden_taps,
            &verify_seq,
            accepted + 1,
            req.cache.as_dyn(),
            state.as_mut(),
        )?;
        let mut st_evals: Vec<&MlxArray> = Vec::new();
        state.collect_eval_arrays(&mut st_evals);
        if !st_evals.is_empty() {
            let _ = async_eval(&st_evals);
        }
    }
    if used_context_copy {
        req.context_copy.observe(accepted, actual_k);
        if req.decode_round >= 1 {
            engine
                .context_copy_warm_hits
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    let mut emitted_round = Vec::with_capacity(accepted + 1);
    emitted_round.extend_from_slice(&draft_tokens[..accepted]);
    emitted_round.push(final_tok);
    req.mtp_drafted += actual_k as u64;
    req.mtp_accepted += accepted as u64;
    req.last_tok = final_tok;
    req.decode_round += 1;

    engine.maybe_periodic_cache_sweep((accepted + 1) as u64);
    Ok(req.emit_tokens_coalesced(&emitted_round, &engine.tokenizer))
}

/// Standard single-token GPU-sampled decode step with `async_eval` pipelining (P0-14).
/// Also attempts zero-forward 3-gram `ContextCopy` fast draft on greedy prompts when no
/// pending step is already in flight!
fn step_standard_decode(
    engine: &LlmEngine,
    model: &Qwen4Model,
    req: &mut ActiveDecodeRequest,
    allow_async_prefetch: bool,
) -> Result<Option<String>, MlxError> {
    let trace = &engine.base_state.trace;

    // Optional 3-gram ContextCopy-15 fast draft when greedy and no pipelined step is pending!
    let cc_enabled = engine.params.context_copy_enabled.unwrap_or(true);
    let has_pending = matches!(&req.mode, DecodeMode::Standard { pending_tok: Some(_) });
    if !has_pending && cc_enabled && req.sampling.is_greedy() {
        let remaining_budget = req.effective_max_tokens.saturating_sub(req.generated_ids.len());
        let max_ctx_draft = engine
            .params
            .max_context
            .saturating_sub(req.cache.token_pos() + 1);
        let max_cc = MAX_COPY
            .min(remaining_budget.max(1))
            .min(max_ctx_draft);
        let cc_opt = req.pending_context_copy.take().or_else(|| {
            if max_cc >= 2 {
                req.context_copy.propose_window(max_cc, Some(max_cc))
            } else {
                None
            }
        });
        if let Some(cc_drafts) = cc_opt {
            return execute_context_copy_verify_round(engine, model, req, &cc_drafts, None, None);
        }
    }

    // Consume previous pipelined `async_eval` token (or launch now on first tick).
    let (tok_arr, expert_indices) = match &mut req.mode {
        DecodeMode::Standard { pending_tok } => match pending_tok.take() {
            Some(p) => p,
            None => launch_gpu_decode_step(model, req, trace)?,
        },
        _ => unreachable!(),
    };

    eval_and_record_experts(&[&tok_arr], &expert_indices, trace)?;
    let tok = tok_arr.item_u32()?;
    req.last_tok = tok;
    req.decode_round += 1;

    let is_stop_id = req.stop_ids.contains(&tok);
    let will_hit_max = req.generated_ids.len() + 1 >= req.effective_max_tokens;
    let has_ctx_room = req.cache.token_pos() < engine.params.max_context;
    let next_cancelled = req.is_cancelled();

    // Update 3-gram ContextCopy table and probe next window BEFORE launching `pending_tok`
    // so warm ContextCopy-15 matches pre-empt pipelined M=1 decode (aligned with
    // `step_generic_standard_decode`).
    let mut pushed_cc = false;
    if !is_stop_id && !will_hit_max && has_ctx_room && !next_cancelled {
        req.context_copy.push_token(tok);
        pushed_cc = true;
        if cc_enabled && req.sampling.is_greedy() {
            let next_rem = req
                .effective_max_tokens
                .saturating_sub(req.generated_ids.len() + 1);
            let next_ctx = engine
                .params
                .max_context
                .saturating_sub(req.cache.token_pos() + 1);
            let max_cc = MAX_COPY.min(next_rem).min(next_ctx);
            if max_cc >= 2 {
                req.pending_context_copy = req.context_copy.propose_window(max_cc, Some(max_cc));
            }
        }
    }

    // Launch NEXT step via `async_eval` BEFORE UTF-8 decoding & SSE emission (only when solo
    // and no ContextCopy window is queued so concurrent batches and ContextCopy never stall)!
    if allow_async_prefetch
        && req.pending_context_copy.is_none()
        && !is_stop_id
        && !will_hit_max
        && has_ctx_room
        && !next_cancelled
    {
        // Include `tok` in penalty history for the next step without duplicating it in `generated_ids`.
        let mut next_hist = req.generated_ids.clone();
        next_hist.push(tok);
        let next_pending = launch_gpu_decode_step_with_hist(model, req, &next_hist, trace)?;
        if let DecodeMode::Standard { pending_tok } = &mut req.mode {
            *pending_tok = Some(next_pending);
        }
    }

    engine.maybe_periodic_cache_sweep(1);
    Ok(req.emit_tokens_coalesced_ex(&[tok], &engine.tokenizer, pushed_cc))
}

fn launch_gpu_decode_step(
    model: &Qwen4Model,
    req: &mut ActiveDecodeRequest,
    trace: &TraceRegistry,
) -> Result<(MlxArray, Vec<(usize, MlxArray)>), MlxError> {
    let hist = req.generated_ids.clone();
    launch_gpu_decode_step_with_hist(model, req, &hist, trace)
}

fn launch_gpu_decode_step_with_hist(
    model: &Qwen4Model,
    req: &mut ActiveDecodeRequest,
    history: &[u32],
    trace: &TraceRegistry,
) -> Result<(MlxArray, Vec<(usize, MlxArray)>), MlxError> {
    let q4_cache = req.cache.qwen4_mut()?;
    let out = model.forward_tokens_last_logits(&[req.last_tok], q4_cache, Some(trace))?;
    let key = req.key_gen.next_key()?;
    let tok_arr = gpu_sample_from_logits(&out.logits, history, &req.sampling, Some(&key))?
        .reshape(&[1])?
        .astype(Dtype::UInt32)?;
    let mut async_refs: Vec<&MlxArray> = vec![&tok_arr];
    if trace.expert_tracing_enabled() {
        for (_, tk) in &out.expert_indices {
            async_refs.push(tk);
        }
    }
    async_eval(&async_refs)?;
    Ok((tok_arr, out.expert_indices))
}

/// Runs a 0-draft-forward 3-gram `ContextCopy-15` speculative verify round (P1-7 / Phase 1 Task 4).
///
/// Updates `req.context_copy.observe(accepted, draft_k)`, feeds committed tokens into
/// `req.context_copy`, and probes the next `ContextCopy-15` window (expanding to `MAX_COPY = 15`
/// after verbatim full-accept rounds) BEFORE returning so warm MTP & DFlash2 stay active!
fn execute_context_copy_verify_round(
    engine: &LlmEngine,
    model: &Qwen4Model,
    req: &mut ActiveDecodeRequest,
    draft_tokens: &[u32],
    mut mtp_catchup: Option<(&mut PendingMtpCatchup, &mut MlxArray, bool)>,
    mut dflash_pending_h: Option<&mut Option<MlxArray>>,
) -> Result<Option<String>, MlxError> {
    let trace = &engine.base_state.trace;
    let draft_k = draft_tokens.len();
    let mut verify_ids = Vec::with_capacity(draft_k + 1);
    verify_ids.push(req.last_tok);
    verify_ids.extend_from_slice(draft_tokens);
    let verify_out = with_qmm_dispatch_mode(engine.verify_dispatch_mode(), || {
        model.forward_tokens(&verify_ids, req.cache.qwen4_mut()?, true, Some(trace))
    })?;

    let mut draft_arrs = Vec::with_capacity(draft_k);
    let mut densities = Vec::with_capacity(draft_k);
    for &t in draft_tokens {
        draft_arrs.push(MlxArray::from_slice_i32(&[t as i32], &[1])?);
        densities.push(DraftDensityGpu::Greedy);
    }

    let summary_arr = gpu_verify_speculative_round(
        &verify_out.logits,
        &draft_arrs,
        &densities,
        &req.generated_ids,
        &req.sampling,
        &mut req.key_gen,
    )?;
    let mut to_eval: Vec<&MlxArray> = vec![&summary_arr, &verify_out.hc_hidden];
    if let Some(ref df_h) = verify_out.dflash_target_hiddens {
        to_eval.push(df_h);
    }
    eval_and_record_experts(&to_eval, &verify_out.expert_indices, trace)?;
    let summary = summary_arr.to_vec_i32()?;
    let accepted = (summary[0].max(0) as usize).min(draft_k);
    let final_tok = summary[1] as u32;

    model.rollback_backbone_cache(req.cache.qwen4_mut()?, accepted, draft_k)?;

    if let Some((catchup, last_hc, anchor_in_mtp)) = mtp_catchup.as_mut() {
        // Queue exact `(hc_hidden, tok)` pairs for lazy batched MTP replay before next MTP round!
        if !*anchor_in_mtp {
            catchup.push((*last_hc).clone(), req.last_tok);
        }
        for (i, &d_tok) in draft_tokens[..accepted].iter().enumerate() {
            let h_i = verify_out.hc_hidden.slice_axis(1, i as i32, i as i32 + 1)?;
            catchup.push(h_i, d_tok);
        }
        let next_idx = accepted as i32;
        **last_hc = verify_out.hc_hidden.slice_axis(1, next_idx, next_idx + 1)?;
    }

    if let Some(slot) = dflash_pending_h.as_mut()
        && let Some(ref df_h) = verify_out.dflash_target_hiddens
    {
        let committed_h = df_h.slice_axis(1, 0, (accepted + 1) as i32)?;
        **slot = match slot.take() {
            Some(prev) => Some(ops::concatenate(&[&prev, &committed_h], 1)?),
            None => Some(committed_h),
        };
    }

    req.context_copy.observe(accepted, draft_k);
    if req.decode_round >= 1 {
        engine
            .context_copy_warm_hits
            .fetch_add(1, Ordering::Relaxed);
    }

    let mut emitted_round = Vec::with_capacity(accepted + 1);
    emitted_round.extend_from_slice(&draft_tokens[..accepted]);
    emitted_round.push(final_tok);
    req.mtp_drafted += draft_k as u64;
    req.mtp_accepted += accepted as u64;
    req.last_tok = final_tok;
    req.context_copy.push_tokens(&emitted_round);
    req.decode_round += 1;

    engine.maybe_periodic_cache_sweep(emitted_round.len() as u64);
    let stop_reason = req.emit_tokens_coalesced_ex(&emitted_round, &engine.tokenizer, true);
    if stop_reason.is_none() && req.sampling.is_greedy() {
        let next_rem = req.effective_max_tokens.saturating_sub(req.generated_ids.len());
        let next_ctx = engine
            .params
            .max_context
            .saturating_sub(req.cache.token_pos() + 1);
        let max_cc = MAX_COPY.min(next_rem).min(next_ctx);
        if max_cc >= 2 {
            req.pending_context_copy = req.context_copy.propose_window(max_cc, Some(max_cc));
        }
    }
    Ok(stop_reason)
}

/// **P0-7 Async Zero-Blocking MTP Pipeline + P1-5 DepthController + P1-7 ContextCopy**:
///
/// 1. Consumes pre-launched GPU draft chain (if any from previous round's overlap) OR
///    launches GPU-resident draft chain `0..K` with `async_eval` inside chain.
/// 2. Runs target verification `[last_tok, d_0..d_{K-1}]` + **1 single `eval()`** GPU verify
///    (8-byte `Int32[2]` readback for BOTH greedy and stochastic rejection/residual/bonus!).
/// 3. Immediately executes **fused replay + next step-0 draft (`LastTokenOnly`)** and chains
///    next round's `1..next_k` drafts on GPU + `async_eval` BEFORE CPU UTF-8 decode &
///    coalesced `GenerationEvent::Delta` SSE emission!
fn step_async_mtp_round(
    engine: &LlmEngine,
    model: &Qwen4Model,
    req: &mut ActiveDecodeRequest,
) -> Result<Option<String>, MlxError> {
    let trace = &engine.base_state.trace;
    let mtp = model
        .mtp
        .as_ref()
        .ok_or_else(|| MlxError::InvalidArg("MTP module missing in MTP decode mode".into()))?;

    let cur_pos = req.cache.token_pos();
    let remaining_budget = req.effective_max_tokens.saturating_sub(req.generated_ids.len());
    let max_draft_by_ctx = engine.params.max_context.saturating_sub(cur_pos + 1);

    // Edge case: exactly 1 KV slot remaining (`cur_pos + 1 == max_context`) -> 1-token target step.
    if max_draft_by_ctx == 0 {
        let out = model.forward_tokens_last_logits(&[req.last_tok], req.cache.qwen4_mut()?, Some(trace))?;
        let key = req.key_gen.next_key()?;
        let tok_arr = gpu_sample_from_logits(
            &out.logits,
            &req.generated_ids,
            &req.sampling,
            Some(&key),
        )?;
        eval_and_record_experts(&[&tok_arr], &out.expert_indices, trace)?;
        let tok = tok_arr.item_u32()?;
        req.last_tok = tok;
        engine.maybe_periodic_cache_sweep(1);
        let reason = req
            .emit_tokens_coalesced(&[tok], &engine.tokenizer)
            .unwrap_or_else(|| "length".to_string());
        return Ok(Some(reason));
    }

    // Check if DepthController is parked or if ContextCopy can bypass MTP draft entirely!
    let (is_parked, has_pending_draft) = match &req.mode {
        DecodeMode::Mtp {
            depth_ctrl,
            pending_draft,
            ..
        } => (depth_ctrl.is_parked(), pending_draft.is_some()),
        _ => unreachable!(),
    };

    if is_parked && !has_pending_draft {
        // Parked cooldown: cheap single-token target decode + queue `(hc, tok)` for lazy MTP catchup.
        let out = model.forward_tokens_last_logits(&[req.last_tok], req.cache.qwen4_mut()?, Some(trace))?;
        let key = req.key_gen.next_key()?;
        let tok_arr = gpu_sample_from_logits(
            &out.logits,
            &req.generated_ids,
            &req.sampling,
            Some(&key),
        )?;
        eval_and_record_experts(&[&tok_arr, &out.hc_hidden], &out.expert_indices, trace)?;
        let tok = tok_arr.item_u32()?;
        if let DecodeMode::Mtp {
            last_hc,
            depth_ctrl,
            pending_catchup,
            ..
        } = &mut req.mode
        {
            pending_catchup.push(last_hc.clone(), req.last_tok);
            *last_hc = out.hc_hidden;
            depth_ctrl.tick_parked();
        }
        req.last_tok = tok;
        engine.maybe_periodic_cache_sweep(1);
        return Ok(req.emit_tokens_coalesced(&[tok], &engine.tokenizer));
    }

    // Consume pre-probed warm `ContextCopy-15` first (or probe on Round 0 when no pending draft),
    // completely fixing the old `!has_pending_draft` bug that killed ContextCopy after Round 1!
    let cc_drafts_opt = if let Some(cc) = req.pending_context_copy.take() {
        Some(cc)
    } else if !has_pending_draft && req.sampling.is_greedy() {
        let max_cc = MAX_COPY
            .min(remaining_budget.max(1))
            .min(max_draft_by_ctx);
        if max_cc >= 2 {
            req.context_copy.propose_window(max_cc, Some(max_cc))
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
        if let DecodeMode::Mtp {
            mtp_cache,
            pending_catchup,
            last_hc,
            pending_draft,
            ..
        } = &mut req.mode
        {
            if let Some(pd) = pending_draft.take() {
                pd.step0_snap.rollback_mtp_cache(mtp_cache);
                anchor_in_mtp = true;
            }
            std::mem::swap(&mut catchup_tmp, pending_catchup);
            std::mem::swap(&mut hc_tmp, last_hc);
        }
        let res = execute_context_copy_verify_round(
            engine,
            model,
            req,
            &cc_drafts,
            Some((&mut catchup_tmp, &mut hc_tmp, anchor_in_mtp)),
            None,
        );
        if let DecodeMode::Mtp {
            pending_catchup,
            last_hc,
            ..
        } = &mut req.mode
        {
            std::mem::swap(&mut catchup_tmp, pending_catchup);
            std::mem::swap(&mut hc_tmp, last_hc);
        }
        return res;
    }

    // 1. Obtain current round's GPU draft chain (either pre-launched during previous round's
    //    SSE overlap or built right now on Round 0).
    let pending_draft = match &mut req.mode {
        DecodeMode::Mtp {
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
                // Flush any lazy ContextCopy/parked catchup in ONE batched MTP forward.
                if !pending_catchup.is_empty() {
                    let mrope_delta = req.cache.qwen4()?.mrope_position_delta;
                    with_qmm_dispatch_mode(engine.verify_dispatch_mode(), || {
                        pending_catchup.flush_into_mtp(
                            model,
                            mtp,
                            mtp_cache,
                            mrope_delta,
                            Some(trace),
                        )
                    })?;
                }
                let rec_k = depth_ctrl.recommended_depth().max(1);
                let draft_k = rec_k.min(remaining_budget.max(1)).min(max_draft_by_ctx);
                let mrope_delta = req.cache.qwen4()?.mrope_position_delta;
                let coarse_guard = engine.coarse_draft_head.lock();
                build_gpu_mtp_draft_chain_from_scratch(
                    model,
                    mtp,
                    mtp_cache,
                    last_hc,
                    req.last_tok,
                    draft_k,
                    mrope_delta,
                    &req.generated_ids,
                    &req.sampling,
                    &mut req.key_gen,
                    coarse_guard.as_ref(),
                    trace,
                )?
            }
        }
        _ => unreachable!(),
    };

    let draft_k = pending_draft.draft_k;

    // 2. Verify `[last_tok, d_0..d_{K-1}]` on target model + pure-GPU verify in ONE `eval()`!
    //    Armed with `VerifyFast` (or `VerifyRowExact` for exact greedy regression mode).
    let (verify_out, mut all_verify_experts, pre_read_draft_tokens) = if model.all_ple_gpu_resident()
    {
        let last_arr = MlxArray::from_slice_i32(&[req.last_tok as i32], &[1])?;
        let verify_ids_gpu = ops::concatenate(&[&last_arr, &pending_draft.draft_toks_cat], 0)?
            .reshape(&[1, (draft_k + 1) as i32])?;
        let out = with_qmm_dispatch_mode(engine.verify_dispatch_mode(), || {
            model.forward_gpu_tokens_with_logits_mode(
                &verify_ids_gpu,
                req.cache.qwen4_mut()?,
                true,
                LogitsMode::AllTokens,
                Some(trace),
            )
        })?;
        let mut ex = pending_draft.expert_indices;
        ex.extend(out.expert_indices.clone());
        (out, ex, None)
    } else {
        // SSD-offloaded PLE requires host token IDs for NVMe `pread`.
        eval_and_record_experts(
            &[&pending_draft.draft_toks_cat],
            &pending_draft.expert_indices,
            trace,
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
        let out = with_qmm_dispatch_mode(engine.verify_dispatch_mode(), || {
            tmp_window.verify_target(model, req.cache.qwen4_mut()?, req.last_tok, Some(trace))
        })?;
        let ex = out.expert_indices.clone();
        (out, ex, Some(draft_tokens))
    };

    let verify_summary_arr = gpu_verify_speculative_round(
        &verify_out.logits,
        &pending_draft.draft_tok_arrs,
        &pending_draft.draft_densities,
        &req.generated_ids,
        &req.sampling,
        &mut req.key_gen,
    )?;
    if pre_read_draft_tokens.is_some() {
        eval_and_record_experts(
            &[&verify_summary_arr, &verify_out.hc_hidden],
            &all_verify_experts,
            trace,
        )?;
    } else {
        eval_and_record_experts(
            &[
                &verify_summary_arr,
                &pending_draft.draft_toks_cat,
                &verify_out.hc_hidden,
            ],
            &all_verify_experts,
            trace,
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
    req.mtp_drafted += draft_k as u64;
    req.mtp_accepted += accepted as u64;

    // Inspect stop IDs / budget on the 1..K+1 integers (nanoseconds) BEFORE deciding whether
    // to pre-launch Round r+1's fused replay + draft chain overlapped with SSE emission!
    let mut stop_in_round = false;
    let mut next_gen_len = req.generated_ids.len();
    for &t in &emitted_round {
        if req.stop_ids.contains(&t) {
            stop_in_round = true;
            break;
        }
        next_gen_len += 1;
        if next_gen_len >= req.effective_max_tokens {
            stop_in_round = true;
            break;
        }
    }

    let next_pos_after_rollback = req.cache.token_pos().saturating_sub(draft_k - accepted);
    let next_remaining = req.effective_max_tokens.saturating_sub(next_gen_len);
    let next_max_ctx = engine
        .params
        .max_context
        .saturating_sub(next_pos_after_rollback + 1);
    let cancelled = req.cancel_flag.load(Ordering::Relaxed) || req.tx.is_closed();

    // Update adaptive DepthController
    let next_rec_k = if let DecodeMode::Mtp { depth_ctrl, .. } = &mut req.mode {
        depth_ctrl.record_round(draft_k, accepted);
        depth_ctrl.recommended_depth()
    } else {
        0
    };

    // Feed committed tokens into `ContextCopy-15` and probe BEFORE pre-launching Round r+1's
    // MTP draft! This fixes the warm-MTP `!has_pending_draft` dead-gate bug.
    req.context_copy.push_tokens(&emitted_round);
    req.decode_round += 1;

    if !stop_in_round
        && !cancelled
        && req.sampling.is_greedy()
        && next_remaining >= 2
        && next_max_ctx >= 2
    {
        let max_cc = MAX_COPY.min(next_remaining).min(next_max_ctx);
        if max_cc >= 2 {
            req.pending_context_copy = req.context_copy.propose_window(max_cc, Some(max_cc));
        }
    }

    // 3. P0-7 Fused Replay + Step-0 Draft (`LastTokenOnly`) + Async GPU Draft Chain 1..next_k!
    //    Skipped whenever `ContextCopy-15` fired for the next round (zero wasted draft work!).
    let can_prelaunch_next = req.pending_context_copy.is_none()
        && !stop_in_round
        && !cancelled
        && next_rec_k > 0
        && next_remaining > 0
        && next_max_ctx > 0;

    if let DecodeMode::Mtp {
        mtp_cache,
        last_hc,
        pending_draft: next_pending_slot,
        ..
    } = &mut req.mode
    {
        if can_prelaunch_next {
            let next_k = next_rec_k.min(next_remaining).min(next_max_ctx);
            let (step0_mixed, step0_hc_out, next_step0_snap, next_hc, replay_topk) =
                with_qmm_dispatch_mode(engine.verify_dispatch_mode(), || {
                    window.rollback_and_fused_step0_hidden(
                        model,
                        req.cache.qwen4_mut()?,
                        mtp,
                        mtp_cache,
                        &verify_out,
                        accepted,
                        final_tok,
                        Some(trace),
                    )
                })?;
            *last_hc = next_hc;

            // Build exact post-round history for next round's GPU penalty calculation.
            let mut next_history = req.generated_ids.clone();
            next_history.extend_from_slice(&emitted_round);

            let mrope_delta = req.cache.qwen4()?.mrope_position_delta;
            let coarse_guard = engine.coarse_draft_head.lock();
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
                &req.sampling,
                &mut req.key_gen,
                coarse_guard.as_ref(),
                trace,
            )?;
            *next_pending_slot = Some(pd);
        } else {
            // ContextCopy active, stopping, parked, or hitting context limit: clean rollback only.
            let (next_hc, replay_topk) =
                with_qmm_dispatch_mode(engine.verify_dispatch_mode(), || {
                    window.rollback_and_resync(
                        model,
                        req.cache.qwen4_mut()?,
                        mtp,
                        mtp_cache,
                        &verify_out,
                        accepted,
                        Some(trace),
                    )
                })?;
            if let (Some(nid), Some(tk)) = (model.graph_ids.mtp, replay_topk) {
                eval_and_record_experts(&[&next_hc], &[(nid, tk)], trace)?;
            }
            *last_hc = next_hc;
        }
    }

    req.last_tok = final_tok;
    engine.maybe_periodic_cache_sweep(emitted_round.len() as u64);

    // 4. Coalesced CPU decode + SSE emission (runs while Metal executes Round r+1's draft chain!)
    let stop_reason = req.emit_tokens_coalesced_ex(&emitted_round, &engine.tokenizer, true);
    if stop_reason.is_some()
        && let DecodeMode::Mtp { pending_draft, .. } = &mut req.mode
    {
        *pending_draft = None;
        req.pending_context_copy = None;
    }
    Ok(stop_reason)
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
fn build_gpu_mtp_draft_chain_from_scratch(
    model: &Qwen4Model,
    mtp: &crate::qwen4::mtp::Qwen4MtpModule,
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

/// Samples step 0 from `step0_mixed` (using 3-bit [`CoarseDraftHead`] when available) and
/// chains GPU-resident draft steps `1..draft_k`, calling `async_eval` inside the chain and
/// at the chain tail so Metal executes without CPU stalls!
#[allow(clippy::too_many_arguments)]
fn finish_gpu_mtp_draft_chain_from_step0_hidden(
    model: &Qwen4Model,
    mtp: &crate::qwen4::mtp::Qwen4MtpModule,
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

    // Step 0 GPU sample (zero host readback!)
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

    // Chain steps 1..draft_k completely GPU-resident (`MlxArray` token ID straight into `embed_tokens`!)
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

    // Kick off tail `async_eval` so draft chain computes concurrently with caller's SSE emit!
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

/// **Phase 1 DFlash2 Turbo Parallel Block Speculative Decoding Round**:
///
/// Combines in-place [`DFlashRingCache`] + zero-copy Metal 3.2 `block_attention`,
/// 60% [`DraftVocabulary`] global-ID mapping, fused single-launch `CandidateSelector`,
/// zero-sync `predraft`/`adopt_predraft` `async_eval` overlap, default causal block `4`,
/// and warm-safe `ContextCopy-15` checked BEFORE next-round drafting!
fn step_dflash_round(
    engine: &LlmEngine,
    model: &Qwen4Model,
    req: &mut ActiveDecodeRequest,
) -> Result<Option<String>, MlxError> {
    let trace = &engine.base_state.trace;
    let dflash = model
        .dflash
        .as_ref()
        .ok_or_else(|| MlxError::InvalidArg("DFlash2 model missing in DFlash mode".into()))?;

    let cur_pos = req.cache.token_pos();
    let remaining_budget = req.effective_max_tokens.saturating_sub(req.generated_ids.len());
    let max_draft_by_ctx = engine.params.max_context.saturating_sub(cur_pos + 1);
    if max_draft_by_ctx == 0 {
        let out = model.forward_tokens_last_logits(&[req.last_tok], req.cache.qwen4_mut()?, Some(trace))?;
        let key = req.key_gen.next_key()?;
        let tok_arr = gpu_sample_from_logits(
            &out.logits,
            &req.generated_ids,
            &req.sampling,
            Some(&key),
        )?;
        eval_and_record_experts(&[&tok_arr], &out.expert_indices, trace)?;
        let tok = tok_arr.item_u32()?;
        req.last_tok = tok;
        engine.maybe_periodic_cache_sweep(1);
        let reason = req
            .emit_tokens_coalesced(&[tok], &engine.tokenizer)
            .unwrap_or_else(|| "length".to_string());
        return Ok(Some(reason));
    }

    // 0. Check warm/initial `ContextCopy-15` BEFORE running any DFlash2 draft pass!
    let has_pending_df = matches!(
        &req.mode,
        DecodeMode::DFlash {
            pending_draft: Some(_),
            ..
        }
    );
    let cc_drafts_opt = if let Some(cc) = req.pending_context_copy.take() {
        Some(cc)
    } else if !has_pending_df && req.sampling.is_greedy() {
        let max_cc = MAX_COPY
            .min(remaining_budget.max(1))
            .min(max_draft_by_ctx);
        if max_cc >= 2 {
            req.context_copy.propose_window(max_cc, Some(max_cc))
        } else {
            None
        }
    } else {
        None
    };
    if let Some(cc_drafts) = cc_drafts_opt {
        let mut pending_h_tmp: Option<MlxArray> = None;
        if let DecodeMode::DFlash {
            turbo,
            pending_target_hiddens,
            pending_draft,
            ..
        } = &mut req.mode
        {
            turbo.discard_predraft();
            *pending_draft = None;
            std::mem::swap(&mut pending_h_tmp, pending_target_hiddens);
        }
        let res = execute_context_copy_verify_round(
            engine,
            model,
            req,
            &cc_drafts,
            None,
            Some(&mut pending_h_tmp),
        );
        if let DecodeMode::DFlash {
            pending_target_hiddens,
            ..
        } = &mut req.mode
        {
            std::mem::swap(&mut pending_h_tmp, pending_target_hiddens);
        }
        return res;
    }

    // 1. Obtain DFlash2 Turbo draft block (either adopted from previous round's async `predraft`
    //    or freshly drafted through dynamic 128-slot ring + fused `CandidateSelector`), then
    //    dynamically truncate the target verify window via GPU `conf_2d` expected throughput!
    let sampling_cfg = req.sampling.to_gpu_config();
    let has_penalties = req.sampling.has_penalties();
    let max_verify_k = max_draft_by_ctx.min(remaining_budget.max(1)).max(1);
    let (active_draft, used_confs) = match &mut req.mode {
        DecodeMode::DFlash {
            turbo,
            pending_target_hiddens,
            pending_draft,
            sizer,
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
                    req.last_tok,
                    draft_k,
                    &req.generated_ids,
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
                    // Strictly causal predictable stopping rule for temperature > 0.0:
                    // `{K* >= i + 1}` inspects ONLY `confs[0..=i]` (independent of `X_i`),
                    // preserving exact Leviathan rejection-sampling unbiasedness.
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

    // 2. Verify `[last_tok, d_0..d_{K-1}]` on target model armed with `verify_dispatch_mode()`!
    let (verify_out, pre_read_draft_tokens) = if model.all_ple_gpu_resident() {
        let last_arr = MlxArray::from_slice_i32(&[req.last_tok as i32], &[1])?;
        let verify_ids_gpu = ops::concatenate(&[&last_arr, &draft_toks_cat], 0)?
            .reshape(&[1, (draft_k + 1) as i32])?;
        let out = with_qmm_dispatch_mode(engine.verify_dispatch_mode(), || {
            model.forward_gpu_tokens_with_logits_mode(
                &verify_ids_gpu,
                req.cache.qwen4_mut()?,
                true,
                LogitsMode::AllTokens,
                Some(trace),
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
        verify_ids.push(req.last_tok);
        verify_ids.extend_from_slice(&draft_tokens);
        let out = with_qmm_dispatch_mode(engine.verify_dispatch_mode(), || {
            model.forward_tokens(&verify_ids, req.cache.qwen4_mut()?, true, Some(trace))
        })?;
        (out, Some(draft_tokens))
    };

    let summary_arr = gpu_verify_speculative_round(
        &verify_out.logits,
        &draft_tok_arrs,
        &draft_densities,
        &req.generated_ids,
        &req.sampling,
        &mut req.key_gen,
    )?;

    // 3. Zero-sync async `predraft` overlap: kick off next round's DFlash2 forward on GPU
    //    via `async_eval` BEFORE reading back `summary_arr` and emitting SSE deltas!
    if !has_penalties
        && let Some(ref df_h) = verify_out.dflash_target_hiddens
        && let DecodeMode::DFlash { turbo, sizer, .. } = &mut req.mode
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
                &req.generated_ids,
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
    eval_and_record_experts(&to_eval, &verify_out.expert_indices, trace)?;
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

    model.rollback_backbone_cache(req.cache.qwen4_mut()?, accepted, draft_k)?;

    let mut emitted_round = Vec::with_capacity(accepted + 1);
    emitted_round.extend_from_slice(&draft_tokens[..accepted]);
    emitted_round.push(final_tok);
    req.mtp_drafted += draft_k as u64;
    req.mtp_accepted += accepted as u64;
    req.last_tok = final_tok;

    // 4. Feed committed tokens into `ContextCopy-15` and probe BEFORE adopting `predraft`!
    req.context_copy.push_tokens(&emitted_round);
    req.decode_round += 1;

    let stop_reason = req.emit_tokens_coalesced_ex(&emitted_round, &engine.tokenizer, true);
    let next_rem = req.effective_max_tokens.saturating_sub(req.generated_ids.len());
    let next_ctx = engine
        .params
        .max_context
        .saturating_sub(req.cache.token_pos() + 1);
    let can_continue = stop_reason.is_none() && next_rem > 0 && next_ctx > 0 && !req.is_cancelled();

    if can_continue && req.sampling.is_greedy() && next_rem >= 2 && next_ctx >= 2 {
        let max_cc = MAX_COPY.min(next_rem).min(next_ctx);
        if max_cc >= 2 {
            req.pending_context_copy = req.context_copy.propose_window(max_cc, Some(max_cc));
        }
    }

    if let DecodeMode::DFlash {
        turbo,
        pending_target_hiddens,
        pending_draft,
        sizer,
    } = &mut req.mode
    {
        sizer.observe_with_confs(used_confs.as_deref(), draft_k, accepted);
        if can_continue && req.pending_context_copy.is_none() && turbo.has_predraft() {
            match turbo.adopt_predraft(accepted + 1) {
                Ok(adopted) => {
                    *pending_draft = Some(adopted);
                    *pending_target_hiddens = None;
                }
                Err(_) => {
                    turbo.discard_predraft();
                    if let Some(ref df_h) = verify_out.dflash_target_hiddens {
                        *pending_target_hiddens =
                            Some(df_h.slice_axis(1, 0, (accepted + 1) as i32)?);
                    }
                }
            }
        } else {
            turbo.discard_predraft();
            *pending_draft = None;
            if let Some(ref df_h) = verify_out.dflash_target_hiddens {
                *pending_target_hiddens = Some(df_h.slice_axis(1, 0, (accepted + 1) as i32)?);
            }
        }
    }

    engine.maybe_periodic_cache_sweep(emitted_round.len() as u64);
    Ok(stop_reason)
}

// ============================================================================
// 11. Helpers (MTP Prefill Priming + Multimodal Embedding Splicing)
// ============================================================================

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

#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub enum CohortPendingDraftScenario {
    /// Fresh `BatchPolicy` calibration (`policy.needs_standard() == true`) drops `PendingMtpDraft`.
    Warmup,
    /// Cohort `ContextCopy` hit drops `PendingMtpDraft`.
    ContextCopy,
    /// `max_by_ctx` clamps `req_k` below `pd.draft_k` (`req_k >= 1`), truncating `PendingMtpDraft`.
    MaxByCtxTruncate { req_k: usize },
    /// `max_by_ctx == 0` (`req_k == 0`) rolls back `PendingMtpDraft` cleanly with zero draft verify.
    MaxByCtxZero,
}

#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct CohortPendingDraftProbeResult {
    pub pre_backbone_pos: usize,
    pub pre_mtp_offset: usize,
    pub pre_draft_k: usize,
    pub post_backbone_pos: usize,
    pub mtp_offset_before_flush: usize,
    pub pending_catchup_len: usize,
    pub mtp_offset_after_flush: usize,
    pub verified_draft_k: usize,
    pub survived: bool,
    pub finish_reason: Option<String>,
    pub mtp_next_step_max_diff: f32,
    pub mtp_next_step_argmax_match: bool,
}

/// Integration-test probe exercising a real pre-launched [`PendingMtpDraft`] (from
/// `step_async_mtp_round`) entering `step_lightning_mtp_cohort` under Warmup, ContextCopy,
/// `max_by_ctx` truncation, and `req_k == 0`, verifying exact `mtp_cache.offset()` alignment,
/// zero duplicate step-0 anchor, and next-step MTP logits parity against a clean reference.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn probe_cohort_pending_draft_transition(
    executor: MlxGpuExecutor,
    model: Qwen4Model,
    tokenizer: Arc<Qwen4Tokenizer>,
    mut params: LlmEffectiveParams,
    base_state: Arc<WorkerServerState>,
    prompt_a: &[u32],
    prompt_b: &[u32],
    scenario: CohortPendingDraftScenario,
) -> Result<CohortPendingDraftProbeResult, MlxError> {
    use rumlx_mlx::eval;

    params.mtp_enabled = true;
    params.dflash_enabled = false;
    params.num_draft_tokens = params.num_draft_tokens.max(4);
    params.max_concurrent_requests = params.max_concurrent_requests.max(2);
    params.max_context = params.max_context.max(256);

    let engine_pre = LlmEngine::new(
        executor,
        model,
        Arc::clone(&tokenizer),
        params.clone(),
        Arc::clone(&base_state),
        0,
    );

    let build_active_req = |eng: &LlmEngine,
                            m: &Qwen4Model,
                            uid: u64,
                            req_id: &str,
                            prompt: &[u32]|
     -> Result<(ActiveDecodeRequest, mpsc::UnboundedReceiver<GenerationEvent>), MlxError> {
        let mtp = m
            .mtp
            .as_ref()
            .ok_or_else(|| MlxError::InvalidArg("probe requires model.mtp".into()))?;
        let trace = &eng.base_state.trace;
        let mut cache = m.make_cache(None);
        let mut mtp_cache = mtp.make_cache(None);
        let out = m.forward_tokens(prompt, &mut cache, false, Some(trace))?;
        let _ = prime_mtp_chunk(m, &mut mtp_cache, &out.hc_hidden, prompt, None, None, 0, trace)?;
        let len = prompt.len() as i32;
        let last_hc = out.hc_hidden.slice_axis(1, len - 1, len)?;
        let last_logits = out.logits.slice_axis(1, len - 1, len)?;
        let first_tok_arr = ops::argmax_axis(&last_logits, -1, false)?;
        let mut to_eval: Vec<&MlxArray> = vec![&last_hc, &first_tok_arr];
        cache.collect_eval_arrays(&mut to_eval);
        for c in &mtp_cache {
            c.collect_eval_arrays(&mut to_eval);
        }
        eval(&to_eval)?;
        let first_tok = first_tok_arr.item_u32()?;

        let (tx, rx) = mpsc::unbounded_channel();
        let permit = Arc::clone(&eng.concurrency)
            .try_acquire_owned()
            .map_err(|e| MlxError::InvalidArg(format!("semaphore acquire failed: {e}")))?;
        let mut req = ActiveDecodeRequest {
            uid,
            request_id: req_id.to_string(),
            tx,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            _permit: permit,
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 32,
                ..SamplingParams::default()
            },
            stop_ids: Vec::new(),
            effective_max_tokens: 32,
            prompt_len: prompt.len(),
            cached_tokens: 0,
            pinned_prefix_blocks: Vec::new(),
            prefill_tok_s: 0.0,
            ttft_ms: 0.0,
            t_decode_start: Instant::now(),
            cache: RequestCache::Qwen4(cache),
            mode: DecodeMode::Mtp {
                mtp_cache,
                last_hc,
                depth_ctrl: DepthController::new(eng.params.num_draft_tokens),
                pending_draft: None,
                pending_catchup: PendingMtpCatchup::default(),
            },
            context_copy: ContextCopy::new_wide_15(prompt, ENTER_MATCH, true),
            pending_context_copy: None,
            decode_round: 0,
            key_gen: GpuKeyGen::new(42 + uid),
            last_tok: first_tok,
            generated_ids: vec![first_tok],
            utf8_decoder: IncrementalTokenDecoder::new(),
            stop_matcher: StopSequenceMatcher::new(Vec::new()),
            resp_parser: eng.chat_adapter().build_response_parser(false, Vec::new()),
            mtp_drafted: 0,
            mtp_accepted: 0,
        };
        req.context_copy.push_token(first_tok);
        Ok((req, rx))
    };

    // 1. Prefill A and B; step A once in single-request async MTP so it holds a live `PendingMtpDraft`!
    let (mut req_a, mut rx_a, req_b, _rx_b, pre_backbone_pos, pre_mtp_offset, pre_draft_k, pre_drafted) = {
        let model_guard = engine_pre.model.lock();
        let q4 = model_guard.as_qwen4().unwrap();
        let (mut req_a, rx_a) = build_active_req(&engine_pre, q4, 1, "probe-a", prompt_a)?;
        let (req_b, rx_b) = build_active_req(&engine_pre, q4, 2, "probe-b", prompt_b)?;
        let stop_opt = step_async_mtp_round(&engine_pre, q4, &mut req_a)?;
        if stop_opt.is_some() {
            return Err(MlxError::InvalidArg(
                "probe req_a stopped unexpectedly on round 0".into(),
            ));
        }
        let (pre_mtp_offset, pre_draft_k) = match &req_a.mode {
            DecodeMode::Mtp {
                mtp_cache,
                pending_draft: Some(pd),
                ..
            } => (mtp_cache[0].offset(), pd.draft_k),
            _ => {
                return Err(MlxError::InvalidArg(
                    "probe req_a failed to pre-launch PendingMtpDraft on round 0".into(),
                ));
            }
        };
        let pre_backbone_pos = req_a.cache.token_pos();
        let pre_drafted = req_a.mtp_drafted;
        (
            req_a,
            rx_a,
            req_b,
            rx_b,
            pre_backbone_pos,
            pre_mtp_offset,
            pre_draft_k,
            pre_drafted,
        )
    };

    // 2. Reconstruct cohort engine with scenario-specific `max_context` (zero model clone!)
    let executor = engine_pre.executor;
    let model = engine_pre.model.into_inner();
    let mut cohort_params = params;
    match scenario {
        CohortPendingDraftScenario::MaxByCtxTruncate { req_k } => {
            cohort_params.max_context = pre_backbone_pos + 1 + req_k;
        }
        CohortPendingDraftScenario::MaxByCtxZero => {
            cohort_params.max_context = pre_backbone_pos + 1;
        }
        CohortPendingDraftScenario::Warmup | CohortPendingDraftScenario::ContextCopy => {}
    }
    let engine_cohort = LlmEngine::from_boxed(
        executor,
        model,
        tokenizer,
        cohort_params,
        base_state,
        0,
    );
    let model_guard = engine_cohort.model.lock();
    let q4_cohort = model_guard.as_qwen4().unwrap();
    let mtp = q4_cohort.mtp.as_ref().unwrap();
    let trace = &engine_cohort.base_state.trace;

    let mut policy = BatchPolicy::new(
        vec![req_a.uid, req_b.uid],
        engine_cohort.params.num_draft_tokens,
        false,
    );
    match scenario {
        CohortPendingDraftScenario::Warmup => {
            // Keep `policy.needs_standard() == true`!
        }
        CohortPendingDraftScenario::ContextCopy => {
            while policy.needs_standard() {
                policy.observe_standard(Some(1.0));
            }
            req_a.pending_context_copy = Some(vec![7, 11]);
        }
        CohortPendingDraftScenario::MaxByCtxTruncate { .. }
        | CohortPendingDraftScenario::MaxByCtxZero => {
            while policy.needs_standard() {
                policy.observe_standard(Some(1.0));
            }
            req_a.pending_context_copy = None;
        }
    }

    let mut last_depth = None;
    let mut park_memory = ParkMemory::default();
    let survivors = step_lightning_mtp_cohort(
        &engine_cohort,
        q4_cohort,
        vec![req_a, req_b],
        &mut policy,
        &mut last_depth,
        &mut park_memory,
    );

    if let Some(mut surv_a) = survivors.into_iter().find(|r| r.uid == 1) {
        let post_backbone_pos = surv_a.cache.token_pos();
        let verified_draft_k = (surv_a.mtp_drafted - pre_drafted) as usize;
        let surv_mrope_delta = surv_a.cache.qwen4()?.mrope_position_delta;

        let (mtp_offset_before_flush, pending_catchup_len, mtp_offset_after_flush, next_logits_got) =
            match &mut surv_a.mode {
                DecodeMode::Mtp {
                    mtp_cache,
                    last_hc,
                    pending_draft,
                    pending_catchup,
                    ..
                } => {
                    if pending_draft.is_some() {
                        return Err(MlxError::InvalidArg(
                            "cohort survivor must not retain stale pending_draft".into(),
                        ));
                    }
                    let off_before = mtp_cache[0].offset();
                    let catchup_len = pending_catchup.token_ids.len();
                    if !pending_catchup.is_empty() {
                        with_qmm_dispatch_mode(engine_cohort.verify_dispatch_mode(), || {
                            pending_catchup.flush_into_mtp(
                                q4_cohort,
                                mtp,
                                mtp_cache,
                                surv_mrope_delta,
                                Some(trace),
                            )
                        })?;
                    }
                    let off_after = mtp_cache[0].offset();
                    let tok_arr = MlxArray::from_slice_i32(&[surv_a.last_tok as i32], &[1, 1])?;
                    let tok_emb = q4_cohort.embed_tokens(&tok_arr)?;
                    let (mixed, _, _) = mtp.forward_with_last_only(
                        last_hc,
                        &tok_emb,
                        mtp_cache,
                        surv_mrope_delta,
                        true,
                        Some(trace),
                        q4_cohort.graph_ids.mtp,
                    )?;
                    let logits = q4_cohort.apply_lm_head(&mixed)?;
                    (off_before, catchup_len, off_after, logits)
                }
                _ => unreachable!(),
            };

        // Build clean single-step reference from scratch over exact committed token sequence!
        let mut committed = Vec::with_capacity(post_backbone_pos);
        committed.extend_from_slice(prompt_a);
        if surv_a.generated_ids.len() > 1 {
            committed.extend_from_slice(&surv_a.generated_ids[..surv_a.generated_ids.len() - 1]);
        }
        if committed.len() != post_backbone_pos {
            return Err(MlxError::InvalidArg(format!(
                "committed sequence len ({}) != post_backbone_pos ({post_backbone_pos})",
                committed.len()
            )));
        }
        let mut ref_cache = q4_cohort.make_cache(None);
        let mut ref_mtp_cache = mtp.make_cache(None);
        let ref_out = q4_cohort.forward_tokens(&committed, &mut ref_cache, false, None)?;
        let _ = prime_mtp_chunk(
            q4_cohort,
            &mut ref_mtp_cache,
            &ref_out.hc_hidden,
            &committed,
            None,
            None,
            0,
            trace,
        )?;
        let ref_last_hc = ref_out.hc_hidden.slice_axis(
            1,
            (post_backbone_pos - 1) as i32,
            post_backbone_pos as i32,
        )?;
        let tok_arr = MlxArray::from_slice_i32(&[surv_a.last_tok as i32], &[1, 1])?;
        let tok_emb = q4_cohort.embed_tokens(&tok_arr)?;
        let (ref_mixed, _, _) = mtp.forward_with_last_only(
            &ref_last_hc,
            &tok_emb,
            &mut ref_mtp_cache,
            0,
            true,
            None,
            q4_cohort.graph_ids.mtp,
        )?;
        let ref_logits = q4_cohort.apply_lm_head(&ref_mixed)?;
        let diff_arr = ops::abs(
            &next_logits_got
                .astype(Dtype::Float32)?
                .sub(&ref_logits.astype(Dtype::Float32)?)?,
        )?;
        let arg_got = ops::argmax_axis(&next_logits_got, -1, false)?;
        let arg_ref = ops::argmax_axis(&ref_logits, -1, false)?;
        eval(&[&diff_arr, &arg_got, &arg_ref])?;
        let max_diff = diff_arr
            .to_vec_f32()?
            .into_iter()
            .fold(0.0f32, f32::max);

        Ok(CohortPendingDraftProbeResult {
            pre_backbone_pos,
            pre_mtp_offset,
            pre_draft_k,
            post_backbone_pos,
            mtp_offset_before_flush,
            pending_catchup_len,
            mtp_offset_after_flush,
            verified_draft_k,
            survived: true,
            finish_reason: None,
            mtp_next_step_max_diff: max_diff,
            mtp_next_step_argmax_match: arg_got.item_u32()? == arg_ref.item_u32()?,
        })
    } else {
        // Finished cleanly (e.g., `MaxByCtxZero` reached `max_context`): inspect Finished event!
        let mut finish_reason = None;
        let mut verified_draft_k = 0usize;
        while let Ok(ev) = rx_a.try_recv() {
            match ev {
                GenerationEvent::Finished(sum) => {
                    finish_reason = Some(sum.finish_reason);
                    verified_draft_k = (sum.mtp_drafted - pre_drafted) as usize;
                }
                GenerationEvent::Error(e) => {
                    return Err(MlxError::CApi(format!("probe req_a errored: {e}")));
                }
                GenerationEvent::Delta(_) => {}
            }
        }
        Ok(CohortPendingDraftProbeResult {
            pre_backbone_pos,
            pre_mtp_offset,
            pre_draft_k,
            post_backbone_pos: pre_backbone_pos + 1,
            mtp_offset_before_flush: pre_backbone_pos,
            pending_catchup_len: 0,
            mtp_offset_after_flush: pre_backbone_pos,
            verified_draft_k,
            survived: false,
            finish_reason,
            mtp_next_step_max_diff: 0.0,
            mtp_next_step_argmax_match: true,
        })
    }
}

#[cfg(test)]
mod pass_a_scheduler_tests {
    use super::*;
    use crate::tokenizer::{
        DEEPSEEK_V41_TOOL_CALLS_END, DEEPSEEK_V41_TOOL_CALLS_START, DeepSeekV41ResponseParser,
    };
    use rumlx_mlx::{eval, init_embedded_mlx_runtime};
    use serde_json::json;

    fn make_synthetic_tokenizer(tokens: &[(&str, u32)]) -> Qwen4Tokenizer {
        let mut vocab = serde_json::Map::new();
        for &(tok, id) in tokens {
            vocab.insert(tok.to_string(), json!(id));
        }
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": false
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": vocab,
                "merges": []
            }
        });
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(
            tmp.path().join("tokenizer.json"),
            serde_json::to_string(&tok_json).unwrap(),
        )
        .unwrap();
        Qwen4Tokenizer::from_dir(tmp.path()).unwrap()
    }

    #[test]
    fn test_pass_a_d3_stochastic_verify_normalizes_rank3_1_1_20_topk_and_full_densities() {
        let _ = init_embedded_mlx_runtime(None, None);
        let vocab = 64i32;
        let k = 20i32;

        // Build target logits `[1, draft_k + 1, 64]` and draft `[1, 1, 20]` TopK densities
        // matching what `gpu_sample_with_density` produces on `[1, 1, V]` generic drafter logits.
        let params = SamplingParams {
            temperature: 0.8,
            top_k: k as usize,
            top_p: 1.0,
            min_p: 0.0,
            ..Default::default()
        };
        let cfg = params.to_gpu_config();

        for draft_k in [1usize, 3usize] {
            let mut logits_data = vec![-2.0f32; (draft_k + 1) * (vocab as usize)];
            for row in 0..=draft_k {
                for v in 0..k as usize {
                    logits_data[row * (vocab as usize) + v] = 3.0 - (v as f32) * 0.1;
                }
            }
            let verify_logits =
                MlxArray::from_slice_f32(&logits_data, &[1, (draft_k + 1) as i32, vocab]).unwrap();

            let mut draft_tok_arrs = Vec::with_capacity(draft_k);
            let mut draft_densities = Vec::with_capacity(draft_k);
            let mut key_gen = GpuKeyGen::new(1234 + draft_k as u64);

            for row in 0..draft_k {
                // Intentionally shape `[1, 1, V]` so `gpu_sample_with_density` emits `[1, 1, 20]`!
                let step_logits = verify_logits
                    .slice_axis(1, row as i32, row as i32 + 1)
                    .unwrap();
                let rk = key_gen.next_key().unwrap();
                let res = gpu_sample_with_density(&step_logits, None, &cfg, Some(&rk)).unwrap();
                let ids = res.topk_ids.expect("fused topk active for k=20 < vocab=64");
                let ld = res.topk_log_density.expect("fused topk log_density");
                assert_eq!(ids.shape(), vec![1, 1, k]);
                assert_eq!(ld.shape(), vec![1, 1, k]);
                draft_tok_arrs.push(res.tokens.reshape(&[1]).unwrap());
                draft_densities.push(DraftDensityGpu::TopK {
                    ids,
                    log_density: ld,
                });
            }

            let summary = gpu_verify_speculative_round(
                &verify_logits,
                &draft_tok_arrs,
                &draft_densities,
                &[],
                &params,
                &mut key_gen,
            )
            .expect("[1, 1, 20] TopK densities must normalize cleanly without shape mismatch");
            eval(&[&summary]).unwrap();
            let s = summary.to_vec_i32().unwrap();
            // Identical proposal `q == p` must accept ALL `draft_k` tokens!
            assert_eq!(
                s[0] as usize, draft_k,
                "exact q == p with [1, 1, 20] TopK must accept all {draft_k} drafts, got {s:?}"
            );
            assert!(s[1] >= 0 && s[1] < vocab);
        }

        // Also validate `[1, 1, V]` Full density normalization under fallback (`top_k = 0`)
        let params_full = SamplingParams {
            temperature: 0.9,
            top_k: 0,
            top_p: 0.95,
            min_p: 0.0,
            ..Default::default()
        };
        let cfg_full = params_full.to_gpu_config();
        let verify_logits = MlxArray::from_slice_f32(&vec![0.1f32; 2 * vocab as usize], &[1, 2, vocab]).unwrap();
        let step0 = verify_logits.slice_axis(1, 0, 1).unwrap(); // [1, 1, V]
        let mut kg = GpuKeyGen::new(77);
        let rk = kg.next_key().unwrap();
        let sample = gpu_sample_with_density(&step0, None, &cfg_full, Some(&rk)).unwrap();
        let full_ld = sample
            .full_log_density
            .expect("fallback stochastic sampling must yield full_log_density");
        assert_eq!(full_ld.shape(), vec![1, 1, vocab]);
        let summary_full = gpu_verify_speculative_round(
            &verify_logits,
            &[sample.tokens.reshape(&[1]).unwrap()],
            &[DraftDensityGpu::Full {
                log_density: full_ld,
            }],
            &[],
            &params_full,
            &mut kg,
        )
        .expect("[1, 1, V] Full density must normalize cleanly");
        eval(&[&summary_full]).unwrap();
        assert_eq!(summary_full.to_vec_i32().unwrap()[0], 1);

        // Invalid non-unit leading dimension `[2, 20]` must be rejected with ShapeMismatch.
        let bad = MlxArray::zeros(&[2, 20], Dtype::Float32).unwrap();
        assert!(matches!(
            normalize_draft_row_2d(&bad, None, "bad"),
            Err(MlxError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn test_pass_a_d4_greedy_dirac_proposal_preserves_exact_lossless_rejection_distribution() {
        let _ = init_embedded_mlx_runtime(None, None);
        // Target probabilities at step 0: p = [0.2, 0.5, 0.2, 0.1] (logits = ln(p))
        let probs = [0.2f32, 0.5, 0.2, 0.1];
        let step0_logits: Vec<f32> = probs.iter().map(|p| p.ln()).collect();
        let mut logits_data = Vec::with_capacity(8);
        logits_data.extend_from_slice(&step0_logits);
        logits_data.extend_from_slice(&step0_logits); // bonus row
        let verify_logits = MlxArray::from_slice_f32(&logits_data, &[1, 2, 4]).unwrap();

        // Draft token d = 0 (whose target probability is p(0) = 0.20) with DraftDensityGpu::Greedy
        let draft_tok = MlxArray::from_slice_u32(&[0u32], &[1]).unwrap();
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            ..Default::default()
        };

        let trials = 400usize;
        let mut accepted_cnt = 0usize;
        let mut rejected_counts = [0usize; 4];
        let mut kg = GpuKeyGen::new(2026_1214);
        for _ in 0..trials {
            let summary = gpu_verify_speculative_round(
                &verify_logits,
                std::slice::from_ref(&draft_tok),
                &[DraftDensityGpu::Greedy],
                &[],
                &params,
                &mut kg,
            )
            .unwrap();
            eval(&[&summary]).unwrap();
            let s = summary.to_vec_i32().unwrap();
            if s[0] == 1 {
                accepted_cnt += 1;
            } else {
                let corr = s[1] as usize;
                assert!(corr < 4);
                rejected_counts[corr] += 1;
            }
        }

        let accept_rate = (accepted_cnt as f64) / (trials as f64);
        // True probability is 0.20 (sigma = sqrt(0.2*0.8/400) = 0.02 -> 5-sigma window [0.10, 0.30]).
        // Old broken all-`-inf` bug gave accept_rate == 1.00!
        assert!(
            (0.10..=0.30).contains(&accept_rate),
            "Dirac Greedy proposal accept rate must match p(0)=0.20, got {accept_rate:.3} ({accepted_cnt}/{trials})"
        );
        // Dirac residual `max(p - delta_0, 0)` MUST strictly zero out rejected draft token `0`!
        assert_eq!(
            rejected_counts[0], 0,
            "rejected Dirac proposal must NEVER re-sample draft token 0 in residual, got {rejected_counts:?}"
        );
        // Residual conditional distribution over {1,2,3} is [0.625, 0.25, 0.125]: token 1 must dominate.
        assert!(
            rejected_counts[1] > rejected_counts[2] && rejected_counts[2] > rejected_counts[3],
            "residual distribution must follow p(x)/(1-p(0)) = [0, 0.625, 0.25, 0.125], got {rejected_counts:?}"
        );
    }

    #[test]
    fn test_pass_a_d10b_emit_tokens_coalesced_ex_skips_double_push_into_context_copy() {
        let tok = make_synthetic_tokenizer(&[("a", 1), ("b", 2), ("c", 3)]);
        let sem = Arc::new(Semaphore::new(1));
        let permit = sem.try_acquire_owned().unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let dummy_cache = crate::cache::StandardKvLlmCache::new(1, None);

        let mut req = ActiveDecodeRequest {
            uid: 1,
            request_id: "cc-dedup".into(),
            tx,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            _permit: permit,
            sampling: SamplingParams::default(),
            stop_ids: vec![99],
            effective_max_tokens: 32,
            prompt_len: 3,
            cached_tokens: 0,
            pinned_prefix_blocks: Vec::new(),
            prefill_tok_s: 0.0,
            ttft_ms: 0.0,
            t_decode_start: Instant::now(),
            cache: RequestCache::Generic(Box::new(dummy_cache)),
            mode: DecodeMode::Standard { pending_tok: None },
            context_copy: ContextCopy::new(&[1, 2, 3]),
            pending_context_copy: None,
            decode_round: 0,
            key_gen: GpuKeyGen::new(1),
            last_tok: 3,
            generated_ids: Vec::new(),
            utf8_decoder: IncrementalTokenDecoder::new(),
            stop_matcher: StopSequenceMatcher::new(Vec::new()),
            resp_parser: Box::new(crate::traits::PlainTextResponseParser::new()),
            mtp_drafted: 0,
            mtp_accepted: 0,
        };

        assert_eq!(req.context_copy.len(), 3);
        // Simulate MTP cohort / step_standard_decode pre-pushing tok=1, then calling `already_pushed_to_cc=true`
        req.context_copy.push_tokens(&[1]);
        assert!(req.emit_tokens_coalesced_ex(&[1], &tok, true).is_none());
        assert_eq!(
            req.context_copy.len(),
            4,
            "already_pushed_to_cc=true must NOT double-push into ContextCopy 3-gram table"
        );
        // Contrast with `already_pushed_to_cc=false`: pushes once.
        assert!(req.emit_tokens_coalesced_ex(&[2], &tok, false).is_none());
        assert_eq!(req.context_copy.len(), 5);
    }

    #[test]
    fn test_pass_a_d11_deepseek_dsml_closing_tag_stops_decoding_immediately() {
        let dsml_invoke = format!(
            "{DEEPSEEK_V41_TOOL_CALLS_START}\n<｜DSML｜ invoke name=\"ping\">\n<｜DSML｜ parameter name=\"k\" string=\"true\">v</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
        );
        let tok = make_synthetic_tokenizer(&[
            ("hello", 1),
            (&dsml_invoke, 2),
            (DEEPSEEK_V41_TOOL_CALLS_END, 3),
            ("trailing_junk", 4),
        ]);
        let sem = Arc::new(Semaphore::new(1));
        let permit = sem.try_acquire_owned().unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let dummy_cache = crate::cache::StandardKvLlmCache::new(1, None);

        let mut req = ActiveDecodeRequest {
            uid: 2,
            request_id: "dsml-stop".into(),
            tx,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            _permit: permit,
            sampling: SamplingParams::default(),
            stop_ids: vec![99], // Deliberately does NOT include token 3!
            effective_max_tokens: 1000,
            prompt_len: 1,
            cached_tokens: 0,
            pinned_prefix_blocks: Vec::new(),
            prefill_tok_s: 0.0,
            ttft_ms: 0.0,
            t_decode_start: Instant::now(),
            cache: RequestCache::Generic(Box::new(dummy_cache)),
            mode: DecodeMode::Standard { pending_tok: None },
            context_copy: ContextCopy::new(&[1]),
            pending_context_copy: None,
            decode_round: 0,
            key_gen: GpuKeyGen::new(2),
            last_tok: 1,
            generated_ids: Vec::new(),
            utf8_decoder: IncrementalTokenDecoder::new(),
            stop_matcher: StopSequenceMatcher::new(Vec::new()),
            resp_parser: Box::new(DeepSeekV41ResponseParser::new(false)),
            mtp_drafted: 0,
            mtp_accepted: 0,
        };

        assert!(!req.resp_parser.is_stopped());
        assert_eq!(req.emit_tokens_coalesced(&[1], &tok), None);
        assert_eq!(req.emit_tokens_coalesced(&[2], &tok), None);
        assert!(!req.resp_parser.is_stopped());

        // Emit token 3 (closing `</｜DSML｜ calls>`) + speculative trailing token 4 in the same batch:
        // scheduler MUST stop immediately at token 3 with `finish_reason = "stop"` and NEVER emit token 4!
        let reason = req.emit_tokens_coalesced(&[3, 4], &tok);
        assert_eq!(
            reason.as_deref(),
            Some("stop"),
            "DeepSeekV41ResponseParser closing DSML block must terminate decoding immediately"
        );
        assert!(req.resp_parser.is_stopped());
        assert_eq!(
            req.generated_ids,
            vec![1, 2, 3],
            "trailing token 4 after closed DSML block must not be consumed"
        );

        let mut seen_tool = None;
        while let Ok(ev) = rx.try_recv() {
            if let GenerationEvent::Delta(d) = ev
                && !d.tool_calls.is_empty()
            {
                seen_tool = Some(d.tool_calls[0].name.clone());
            }
        }
        assert_eq!(seen_tool.as_deref(), Some("ping"));
    }
}
