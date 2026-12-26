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
use rumlx_core::EngineStats;
use rumlx_mlx::kernels::{
    GpuSamplingConfig, apply_min_p, apply_presence_frequency_penalty, apply_repetition_penalty,
    apply_top_k, apply_top_p, gpu_sample, gpu_sample_with_density,
};
use rumlx_mlx::telemetry::QmmDispatchMode;
use rumlx_mlx::{
    CompiledFn, Dtype, MlxArray, MlxError, MlxGpuExecutor, RotatingKvCache, ops, safe_clear_cache,
};
use rumlx_server::WorkerServerState;
use serde_json::json;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};

use crate::cache::{
    BlockPagedPrefixCache, DEFAULT_VISION_CACHE_MAX_ENTRIES, DEFAULT_VISION_CACHE_RAM_BYTES,
    DEFAULT_VISION_CACHE_SSD_BYTES, GenericPrefixCachePool, PREFIX_BLOCK_SIZE, PrefixCacheStats,
    VisionCacheStats, VisionFeatureCache,
};
use crate::config::LlmEffectiveParams;
use crate::qwen4::model::LogitsMode;
use crate::qwen4::qsa::QsaCache;
use crate::qwen4::vision::MRopePrefillData;
pub use crate::speculative::ContextCopy;
use crate::speculative::{BatchPolicy, CoarseDraftHead, DraftVocabulary, ENTER_MATCH, ParkMemory};
use crate::tokenizer::{
    ChatMessage, ChatOptions, ChatPart, IncrementalTokenDecoder, Qwen4Tokenizer, StreamingDelta,
    ToolDefinition,
};
use crate::traits::{
    ChatResponseParser, LlmCache, LlmModel, ModelChatAdapter, SpeculativeDraftState,
};

pub mod cohort_mtp;
pub mod control;
pub mod sampling;
pub mod speculative_round;

pub use cohort_mtp::{
    LightningMtpCoordinator, LightningMtpVerifyOutput, LightningMtpVerifyRequest,
    commit_accepted_path, max_speculative_batch_size,
};
use cohort_mtp::{
    BatchedDecodeGroup, step_batched_decode_group, try_form_or_expand_batch_group,
    try_prepare_qwen4_prefill, try_step_lightning_mtp_cohort, try_step_qwen4_prefill_chunk,
};
pub use control::{DecodeFairnessGate, DepthController, StopSequenceMatcher};
pub use sampling::{SamplingParams, gpu_sample_from_logits};
use sampling::GpuKeyGen;
pub use speculative_round::{PendingMtpCatchup, Qwen4SpeculativeWindow};
#[cfg(test)]
use speculative_round::context_copy_active_for_model;
use speculative_round::{RoundStepContext, SpeculativeRound, eval_and_record_experts};

/// Periodic safe Metal cache sweep cadence (in decoded tokens) to prevent allocator bloat (P0-8).
const SAFE_CLEAR_CACHE_TOKEN_INTERVAL: u64 = 1024;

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
    cancelled: Arc<AtomicBool>,
    _permit: OwnedSemaphorePermit,
}

struct MultimodalPrefillContext {
    visual_embeds: MlxArray,
    mrope: Option<MRopePrefillData>,
    vis_cursor: usize,
}

struct PrefillingRequest {
    request_id: String,
    tx: mpsc::UnboundedSender<GenerationEvent>,
    cancelled: Arc<AtomicBool>,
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

    cache: Box<dyn LlmCache>,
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
    cancelled: Arc<AtomicBool>,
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

    cache: Box<dyn LlmCache>,
    mode: SpeculativeRound,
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
        self.cancelled.load(Ordering::Acquire) || self.tx.is_closed()
    }

    fn can_join_batch(&self, model: &dyn LlmModel) -> bool {
        self.mode.is_standard() && model.is_continuous_batch_cache_compatible(self.cache.as_ref())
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
    generic_prefix_cache: Option<Arc<Mutex<GenericPrefixCachePool>>>,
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

        let prefix_cache = model.build_prefix_cache(
            &cache_model_key,
            prefix_cache_max_bytes,
            &params,
            ssd_prefix_dir,
            ssd_prefix_cap,
        );

        let generic_prefix_cache = if prefix_cache.is_none() && prefix_cache_max_bytes > 0 {
            Some(Arc::new(Mutex::new(GenericPrefixCachePool::new(
                prefix_cache_max_bytes,
            ))))
        } else {
            None
        };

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

        // Model-specific load-time serving optimization hook (e.g., Qwen4 DFlash2 Turbo Q4 linears).
        if let Err(e) = model.prepare_for_serving(&params) {
            tracing::warn!(error = %e, "model prepare_for_serving hook failed");
        }
        let coarse_draft_head = model.build_coarse_draft_head(&params);
        let draft_vocabulary = model.build_draft_vocabulary(&params);

        Self {
            executor,
            model: Mutex::new(model),
            chat_adapter,
            has_vision_loaded,
            tokenizer,
            params,
            base_state,
            prefix_cache,
            generic_prefix_cache,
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
        if let Some(ref pc) = self.prefix_cache {
            pc.lock().stats()
        } else if let Some(ref gpc) = self.generic_prefix_cache {
            gpc.lock().stats()
        } else {
            PrefixCacheStats::default()
        }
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

    #[cfg(test)]
    pub(crate) fn insert_cancel_token_for_test(&self, request_id: &str) -> Arc<AtomicBool> {
        let flag = Arc::new(AtomicBool::new(false));
        self.cancel_tokens
            .lock()
            .insert(request_id.to_string(), Arc::clone(&flag));
        flag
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
        let cancelled = Arc::new(AtomicBool::new(false));
        self.cancel_tokens
            .lock()
            .insert(request_id.clone(), Arc::clone(&cancelled));

        // NOTE: Never call `base_state.reset_cancel()` here — doing so would clobber active
        // concurrent requests! Per-request cancellation uses `cancelled`.
        self.base_state.update_stats(|s| {
            s.requests_active = s.requests_active.saturating_add(1);
        });

        self.incoming.lock().push_back(SubmittedJob {
            request_id,
            req,
            tx,
            cancelled,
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
            if job.cancelled.load(Ordering::Acquire) || job.tx.is_closed() {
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
            if pre.cancelled.load(Ordering::Acquire) || pre.tx.is_closed() {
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

        // 4. Form / expand continuous-batch decode group when >= 2 compatible standard requests run.
        {
            let model_guard = engine.model.lock();
            if model_guard.supports_continuous_batch() {
                try_form_or_expand_batch_group(
                    engine,
                    &**model_guard,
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

            // 5a. Step multi-request continuous batch (1 batched GPU forward for B >= 2!).
            if model_guard.supports_continuous_batch()
                && let Some(grp) = batch_group.take()
            {
                batch_group =
                    step_batched_decode_group(engine, &**model_guard, grp, &mut running_singles);
            }

            // 5b. Lightning MTP multi-request shared verification (`B >= 2` MTP requests).
            let handled_cohort = try_step_lightning_mtp_cohort(
                engine,
                &**model_guard,
                &mut running_singles,
                max_active,
                &mut mtp_policy,
                &mut mtp_last_depth,
                &mut park_memory,
            );
            if !handled_cohort && let Some(req) = running_singles.pop_front() {
                // Pause single-request async prefetch when another request is active/prefilling
                // so compatible standard requests merge cleanly into the batch group!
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
                grids.push(feat.grid_thw);
                img_token_counts.push(feat.num_vision_tokens);
            } else {
                let (vis_emb, grid_thw, n_vis) =
                    match model.encode_vision_image_with_grid(raw_bytes, Some(trace.as_ref())) {
                        Ok(v) => v,
                        Err(e) => return Err((job.request_id, job.tx, e)),
                    };
                let _ = engine.vision_cache.lock().insert_by_hash(
                    img_hash,
                    &vis_emb,
                    grid_thw,
                    n_vis,
                );
                cached_vis_embeds.push(vis_emb);
                grids.push(grid_thw);
                img_token_counts.push(n_vis);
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
    let max_ctx_completion = params
        .max_context
        .saturating_sub(prompt_ids.len())
        .saturating_add(1);
    let effective_max_tokens = job.req.sampling.max_tokens.min(max_ctx_completion);

    let mut cached_tokens = 0usize;
    let mut pinned_prefix_blocks = Vec::new();
    let mut prev_last_hc: Option<MlxArray> = None;

    let q4_init = match try_prepare_qwen4_prefill(
        engine,
        model,
        &prompt_ids,
        &extra_key_ranges,
        image_pad_token_id,
        &mut cached_vis_embeds,
        &grids,
        params,
    ) {
        Ok(v) => v,
        Err(e) => return Err((job.request_id, job.tx, e)),
    };

    let (cache, mtp_cache, dflash_cache, generic_spec_state, multimodal) =
        if let Some(init) = q4_init {
            cached_tokens = init.cached_tokens;
            pinned_prefix_blocks = init.pinned_prefix_blocks;
            prev_last_hc = init.prev_last_hc;
            (
                init.cache,
                init.mtp_cache,
                init.dflash_cache,
                None,
                init.multimodal,
            )
        } else {
            let mut generic_cache = model.make_llm_cache(params);
            generic_cache.set_max_context(params.max_context);
            if extra_key_ranges.is_empty()
                && let Some(ref gpc) = engine.generic_prefix_cache
                && let Ok(matched) =
                    gpc.lock().match_and_restore(&prompt_ids, generic_cache.as_mut())
            {
                cached_tokens = matched;
            }
            let spec_state = if cached_tokens == 0 && model.speculative_max_draft_tokens() > 0 {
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
                let visual_embeds =
                    match assemble_visual_embeds(cached_vis_embeds, &prompt_ids, pad_id) {
                        Ok(v) => v,
                        Err(e) => return Err((job.request_id, job.tx, e)),
                    };
                Some(MultimodalPrefillContext {
                    visual_embeds,
                    mrope: None,
                    vis_cursor: 0,
                })
            } else {
                None
            };
            (generic_cache, None, None, spec_state, multimodal)
        };

    Ok(PrefillingRequest {
        request_id: job.request_id,
        tx: job.tx,
        cancelled: job.cancelled,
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

fn assemble_visual_embeds(
    cached_vis_embeds: Vec<MlxArray>,
    prompt_ids: &[u32],
    pad_id: u32,
) -> Result<MlxArray, MlxError> {
    let visual_embeds = if cached_vis_embeds.len() == 1 {
        cached_vis_embeds.into_iter().next().unwrap()
    } else {
        let refs: Vec<&MlxArray> = cached_vis_embeds.iter().collect();
        ops::concatenate(&refs, 0)?
    };
    let total_pad_count = prompt_ids.iter().filter(|&&id| id == pad_id).count();
    let total_vis_rows = visual_embeds.dim(0) as usize;
    if total_pad_count != total_vis_rows {
        return Err(MlxError::ShapeMismatch(format!(
            "image_pad token count ({total_pad_count}) != visual_embeds rows ({total_vis_rows})"
        )));
    }
    Ok(visual_embeds)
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

pub(super) fn compute_prefill_chunk_take(cursor: usize, prompt_len: usize, chunk_size: usize) -> usize {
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
    pre: PrefillingRequest,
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

    let mut pre = match try_step_qwen4_prefill_chunk(
        engine,
        model,
        pre,
        take,
        is_final,
        &chunk_tokens,
        logits_mode,
    ) {
        Ok(outcome) => return outcome,
        Err(pre) => pre,
    };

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
                    pre.cache.as_mut(),
                    logits_mode,
                    Some(trace.as_ref()),
                )?
            } else {
                model.forward_tokens_mode(
                    &chunk_tokens,
                    pre.cache.as_mut(),
                    false,
                    logits_mode,
                    Some(trace.as_ref()),
                )?
            }
        } else {
            model.forward_tokens_mode(
                &chunk_tokens,
                pre.cache.as_mut(),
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
                pre.cache.as_ref(),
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
    if pre.cursor > pre.cached_tokens
        && pre.extra_key_ranges.is_empty()
        && (pre.cursor.is_multiple_of(PREFIX_BLOCK_SIZE) || is_final)
        && let Some(ref gpc) = engine.generic_prefix_cache
    {
        let _ = gpc
            .lock()
            .insert_from_cache(pre.prompt_ids[..pre.cursor].to_vec(), pre.cache.as_ref());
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

    let max_drafts = model.speculative_max_draft_tokens();
    let mode = if max_drafts > 0
        && let Some(state) = pre.generic_spec_state.take()
    {
        SpeculativeRound::generic(state, max_drafts)
    } else {
        SpeculativeRound::standard()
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
    mode: SpeculativeRound,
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
        cancelled: pre.cancelled,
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
    active.mode.mark_context_copy_synced(active.generated_ids.len());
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
// 9. Single-Request Decode Tick (Standard / Async MTP / ContextCopy / DFlash2)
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

    let coarse_guard = engine.coarse_draft_head.lock();
    let is_cancelled = req.is_cancelled();
    let mut ctx = RoundStepContext {
        model,
        cache: req.cache.as_mut(),
        last_tok: &mut req.last_tok,
        generated_ids: &req.generated_ids,
        stop_ids: &req.stop_ids,
        effective_max_tokens: req.effective_max_tokens,
        max_context: engine.params.max_context,
        sampling: &req.sampling,
        context_copy_enabled: engine.params.context_copy_enabled,
        verify_dispatch_mode: engine.verify_dispatch_mode(),
        coarse_draft_head: coarse_guard.as_ref(),
        context_copy: &mut req.context_copy,
        pending_context_copy: &mut req.pending_context_copy,
        decode_round: &mut req.decode_round,
        key_gen: &mut req.key_gen,
        trace: &engine.base_state.trace,
        allow_async_prefetch,
        is_cancelled,
    };
    let step_res = req.mode.step(&mut ctx);
    drop(coarse_guard);

    let outcome = match step_res {
        Ok(o) => o,
        Err(e) => {
            fail_active_decode_request(engine, req, e);
            return None;
        }
    };

    req.mtp_drafted += outcome.spec_proposed as u64;
    req.mtp_accepted += outcome.spec_accepted as u64;
    if outcome.context_copy_warm_hit {
        engine
            .context_copy_warm_hits
            .fetch_add(1, Ordering::Relaxed);
    }
    engine.maybe_periodic_cache_sweep(outcome.emitted_tokens.len() as u64);

    let mut stop_reason = req.emit_tokens_coalesced_ex(
        &outcome.emitted_tokens,
        &engine.tokenizer,
        outcome.already_pushed_to_cc,
    );
    req.mode.mark_context_copy_synced(req.generated_ids.len());
    if stop_reason.is_none()
        && let Some(forced) = outcome.finish_reason
    {
        stop_reason = Some(forced.to_string());
    }

    if let Err(e) = req.mode.finalize_after_emit(
        stop_reason.as_deref(),
        req.generated_ids.len(),
        req.effective_max_tokens,
        req.cache.token_pos(),
        engine.params.max_context,
        req.is_cancelled(),
        &req.sampling,
        engine.params.context_copy_enabled,
        model.supports_context_copy(),
        &mut req.context_copy,
        &mut req.pending_context_copy,
    ) {
        fail_active_decode_request(engine, req, e);
        return None;
    }

    if let Some(reason) = stop_reason {
        req.flush_and_finish(engine, reason);
        None
    } else if req.generated_ids.len() >= req.effective_max_tokens
        || req.cache.token_pos() >= engine.params.max_context
    {
        req.flush_and_finish(engine, "length".to_string());
        None
    } else {
        Some(req)
    }
}

#[cfg(test)]
mod pass_a_scheduler_tests {
    use super::sampling::{
        DraftDensityGpu, gpu_verify_speculative_round, normalize_draft_row_2d,
    };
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
            cancelled: Arc::new(AtomicBool::new(false)),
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
            cache: Box::new(dummy_cache),
            mode: SpeculativeRound::standard(),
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
    fn test_emit_tokens_coalesced_ex_excludes_stop_truncated_tokens_from_context_copy() {
        let tok = make_synthetic_tokenizer(&[("a", 1), ("b", 2), ("c", 3), ("end", 99)]);
        let sem = Arc::new(Semaphore::new(2));
        let make_req = |stop_ids: Vec<u32>, effective_max_tokens: usize| {
            let (tx, _rx) = mpsc::unbounded_channel();
            ActiveDecodeRequest {
                uid: 10,
                request_id: "cc-stop-order".into(),
                tx,
                cancelled: Arc::new(AtomicBool::new(false)),
                _permit: sem.clone().try_acquire_owned().unwrap(),
                sampling: SamplingParams::default(),
                stop_ids,
                effective_max_tokens,
                prompt_len: 3,
                cached_tokens: 0,
                pinned_prefix_blocks: Vec::new(),
                prefill_tok_s: 0.0,
                ttft_ms: 0.0,
                t_decode_start: Instant::now(),
                cache: Box::new(crate::cache::StandardKvLlmCache::new(1, None)),
                mode: SpeculativeRound::standard(),
                context_copy: ContextCopy::new(&[1, 2, 3]),
                pending_context_copy: None,
                decode_round: 0,
                key_gen: GpuKeyGen::new(10),
                last_tok: 3,
                generated_ids: Vec::new(),
                utf8_decoder: IncrementalTokenDecoder::new(),
                stop_matcher: StopSequenceMatcher::new(Vec::new()),
                resp_parser: Box::new(crate::traits::PlainTextResponseParser::new()),
                mtp_drafted: 0,
                mtp_accepted: 0,
            }
        };

        // 1. Stop token ID stops immediately without pushing stop token or trailing tokens.
        let mut req_stop = make_req(vec![99], 32);
        let reason = req_stop.emit_tokens_coalesced_ex(&[1, 99, 2, 3], &tok, false);
        assert_eq!(reason.as_deref(), Some("stop"));
        assert_eq!(req_stop.generated_ids, vec![1]);
        assert_eq!(req_stop.context_copy.len(), 4);

        // 2. max_tokens truncation excludes trailing tokens from ContextCopy.
        let mut req_len = make_req(vec![99], 2);
        let reason = req_len.emit_tokens_coalesced_ex(&[1, 2, 3], &tok, false);
        assert_eq!(reason.as_deref(), Some("length"));
        assert_eq!(req_len.generated_ids, vec![1, 2]);
        assert_eq!(req_len.context_copy.len(), 5);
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
            cancelled: Arc::new(AtomicBool::new(false)),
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
            cache: Box::new(dummy_cache),
            mode: SpeculativeRound::standard(),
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

    #[test]
    fn test_context_copy_enabled_override_honored_uniformly() {
        // Explicit `Some(false)` disables ContextCopy for both Qwen4 and generic models
        assert!(!context_copy_active_for_model(true, Some(false)));
        assert!(!context_copy_active_for_model(false, Some(false)));
        // Default (`None`) follows model capability
        assert!(context_copy_active_for_model(true, None));
        assert!(!context_copy_active_for_model(false, None));
        // Explicit `Some(true)` cannot force ContextCopy on a model without rollback support
        assert!(context_copy_active_for_model(true, Some(true)));
        assert!(!context_copy_active_for_model(false, Some(true)));
    }
}
