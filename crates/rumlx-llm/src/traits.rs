//! Unified multi-architecture LLM trait contracts (`LlmModel: Send`), explicit hidden-state
//! tap semantics ([`HiddenTapKind`]), and model-agnostic chat template / stop-token / response
//! parser adapters ([`ModelChatAdapter`], [`ChatResponseParser`]).
//!
//! **Thread-safety contract**:
//! `MlxArray` is `Send` but intentionally `!Sync`. Therefore [`LlmModel`] and [`LlmCache`]
//! require `Send` (never `Sync`), matching `LlmEngine`'s `Mutex<Box<dyn LlmModel>>` owned by
//! the dedicated single-thread [`rumlx_mlx::MlxGpuExecutor`]. Conversely, [`ModelChatAdapter`]
//! holds only immutable metadata / prompt encoders and is `Send + Sync` so HTTP handlers and
//! scheduler threads can query stop tokens, image placeholders, and build parsers lock-free.

use std::any::Any;
use std::sync::Arc;

use rumlx_core::{ArchitectureId, CoreError, ModelGraphSpec, TraceRegistry};
use rumlx_mlx::kernels::GpuSamplingConfig;
use rumlx_mlx::{MlxArray, MlxError};
pub use rumlx_mlx::kernels::VerifyTree;
use serde::{Deserialize, Serialize};

use crate::config::LlmEffectiveParams;
use crate::qwen4::model::{LogitsMode, Qwen4Model};
use crate::tokenizer::{
    ChatMessage, ChatOptions, Qwen4Tokenizer, StreamingDelta, ToolDefinition,
};

// ============================================================================
// Hidden-State Tap Semantics
// ============================================================================

/// Explicit hidden-state tap semantics distinguishing how speculative drafters consume target
/// backbone activations across all 7 modern LLM model families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HiddenTapKind {
    /// Qwen4 4-stream Hyper-Connection hidden state captured before the final HC mixer
    /// (`[B, T, hc_count * hidden_size]`, consumed by Qwen4 Lightning MTP).
    PreMixer4Stream,
    /// Multi-layer intermediate hidden states mixed for causal DFlash2 block drafters
    /// (Qwen4 / Qwen3.5).
    NextLayerMix,
    /// Per-visit Attention-Residuals hidden tap (Inkling-2 looped backbone visits `[5, 23, 41]`).
    AttnResVisit,
    /// Pre-final-norm trunk hidden state (consumed by Inkling Small 8-head chained MTP).
    PreFinalNorm,
    /// Standard post-final-norm hidden state (Gemma 4 stateless assistant head, Inkling-2
    /// DSpark 4th tap `48`, and standard transformer heads).
    PostFinalNorm,
}

/// Tagged hidden-state tensor produced by a forward pass for speculative drafters.
#[derive(Debug, Clone)]
pub struct HiddenTap {
    pub kind: HiddenTapKind,
    /// Optional layer or visit index (e.g. `5`, `23`, `41`, `48` for Inkling-2 DSpark).
    pub source_index: Option<usize>,
    pub tensor: MlxArray,
}

// ============================================================================
// Decoupled Chat Template, Stop Token & Streaming Response Parser Contracts
// ============================================================================

/// Per-request incremental streaming response parser splitting decoded token streams into
/// OpenAI `reasoning_content`, visible `content`, and structured `tool_calls`.
pub trait ChatResponseParser: Send {
    /// Control-token-ID aware step (invoked when no string stop-sequence buffer is delaying text).
    fn push_token_text(&mut self, token_id: Option<u32>, text: &str) -> StreamingDelta;

    /// Text-only step (invoked when flushing buffered stop-matcher segments or UTF-8 tails).
    fn push(&mut self, chunk: &str) -> StreamingDelta;

    /// Finalizes any remaining buffered state at end-of-stream.
    fn finish(&mut self) -> StreamingDelta;

    /// Returns `true` when the response parser has reached a logical end-of-turn boundary
    /// (e.g., a complete DeepSeek-V4.1 `</｜DSML｜ calls>` tool-call block) so the
    /// scheduler terminates decoding immediately with `finish_reason = "stop"`.
    fn is_stopped(&self) -> bool {
        false
    }
}

/// Plain pass-through response parser for models without Qwen4 `<think>` / `<tool_call>`
/// control-token state machines.
///
/// Always emits text directly into `content_delta` and never triggers Qwen4 control IDs
/// (`248069` / `248058` / `248059`), preventing `Thinking` phase deadlocks on non-Qwen4 models.
#[derive(Debug, Default, Clone)]
pub struct PlainTextResponseParser;

impl PlainTextResponseParser {
    pub const fn new() -> Self {
        Self
    }
}

impl ChatResponseParser for PlainTextResponseParser {
    fn push_token_text(&mut self, _token_id: Option<u32>, text: &str) -> StreamingDelta {
        self.push(text)
    }

    fn push(&mut self, chunk: &str) -> StreamingDelta {
        StreamingDelta {
            reasoning_delta: String::new(),
            content_delta: chunk.to_string(),
            tool_calls: Vec::new(),
        }
    }

    fn finish(&mut self) -> StreamingDelta {
        StreamingDelta::default()
    }
}

/// Model-family chat template, EOS stop-token, multimodal placeholder, and response parser
/// adapter.
///
/// Decouples HTTP (`server.rs`) and continuous-batching (`scheduler.rs`) completely from
/// hardcoded Qwen4 token IDs (`248046`/`248044`/`248056`/`248069`) and `<think>` state machines.
pub trait ModelChatAdapter: Send + Sync {
    /// Short model-family tag for logging and diagnostics (e.g., `"qwen4"`, `"inkling2"`, `"hy_v3"`).
    fn family_name(&self) -> &str;

    /// Canonical EOS / stop token IDs for this checkpoint.
    fn stop_token_ids(&self) -> &[u32];

    /// Optional image placeholder token ID (e.g. `Some(248056)` for Qwen4, `Some(200054)` for
    /// Inkling-2, `None` for text-only models).
    fn image_pad_token_id(&self) -> Option<u32>;

    /// Encodes chat messages and tool definitions into exact prompt token IDs and returns
    /// `(token_ids, starts_in_thinking_mode)`.
    fn encode_chat_prompt(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        options: &ChatOptions,
        tokenizer: &Qwen4Tokenizer,
    ) -> Result<(Vec<u32>, bool), CoreError>;

    /// Builds a fresh per-request incremental response parser for this model family.
    fn build_response_parser(
        &self,
        in_thinking: bool,
        tools: Vec<ToolDefinition>,
    ) -> Box<dyn ChatResponseParser>;
}

// ============================================================================
// Unified LlmCache, PrefixSnapshot & LlmModel: Send Trait
// ============================================================================

/// Opaque, family-neutral prefix snapshot captured at a token boundary.
///
/// Standard KV caches ([`crate::cache::StandardKvLlmCache`]) and families that opt in
/// implement [`LlmCache::capture_prefix_snapshot`] / [`LlmCache::restore_prefix_snapshot`];
/// heterogeneous hybrid-state caches safely inherit the default `Ok(None)` / `Ok(false)`.
pub trait PrefixSnapshot: Send + Any {
    /// Number of committed tokens represented by this snapshot.
    fn token_count(&self) -> usize;

    /// Approximate memory footprint in bytes for cache pool budgeting and eviction.
    fn estimated_bytes(&self) -> u64;

    /// Downcast hook for the owning [`LlmCache`] implementation.
    fn as_any(&self) -> &dyn Any;
}

/// Opaque per-request KV / recurrent / sliding-window cache managed by the scheduler.
pub trait LlmCache: Send + Any {
    /// Number of tokens currently committed into this cache.
    fn token_pos(&self) -> usize;

    /// Sets the maximum sequence length cap enforced by this cache.
    fn set_max_context(&mut self, max_context: usize);

    /// Resets all cached KV / recurrent states to empty.
    fn reset(&mut self);

    /// Appends references to all live MLX arrays inside this cache for batched `eval()`.
    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>);

    /// Optional prefix snapshot capture at the cache's current token boundary.
    /// Heterogeneous hybrid-state caches safely return `Ok(None)` until opted in.
    fn capture_prefix_snapshot(&self) -> Result<Option<Box<dyn PrefixSnapshot>>, MlxError> {
        Ok(None)
    }

    /// Restores a previously captured [`PrefixSnapshot`] into this cache.
    /// Returns `Ok(true)` when applied, or `Ok(false)` if unsupported or incompatible.
    fn restore_prefix_snapshot(
        &mut self,
        _snapshot: &dyn PrefixSnapshot,
    ) -> Result<bool, MlxError> {
        Ok(false)
    }

    /// Truncates committed tokens back to `new_len <= token_pos()` when supported.
    /// Returns `Ok(true)` if truncated, or `Ok(false)` if unsupported.
    fn truncate_to(&mut self, _new_len: usize) -> Result<bool, MlxError> {
        Ok(false)
    }

    /// Downcast hook for concrete model implementations.
    fn as_any(&self) -> &dyn Any;

    /// Mutable downcast hook for concrete model implementations.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Static architecture and capability metadata for a loaded [`LlmModel`].
#[derive(Debug, Clone)]
pub struct LlmModelInfo {
    pub model_id: String,
    pub arch: ArchitectureId,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub max_position_embeddings: usize,
    pub has_vision: bool,
    pub has_speculative_drafter: bool,
    /// `true` for architectures with rotating sliding-window caches (e.g. Inkling-2, Gemma 4)
    /// that must respect `max_speculative_batch_size`.
    pub has_rotating_window_cache: bool,
    pub has_independent_ring_pointers: bool,
}

/// Speculative decoding mechanism supported by a loaded [`LlmModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpeculativeCapability {
    None,
    /// Built-in MTP draft head (Qwen4 Lightning MTP, Inkling Small 8-head MTP).
    Mtp,
    /// Causal block drafter (Qwen4 / Qwen3.5 DFlash2).
    DFlash,
    /// Bidirectional block drafter (Inkling-2 / DeepSeek-V4.1 DSpark).
    DSpark,
    /// Stateless KV-sharing assistant head (Gemma 4 assistant).
    StatelessAssistant,
}

/// Unified output returned by [`LlmModel`] forward passes.
#[derive(Debug, Clone)]
pub struct LlmForwardOutput {
    /// Logits `[1, T_logits, vocab_size]` (`T_logits == 1` for `LastTokenOnly`, `T` for
    /// `AllTokens`, or empty/dummy for `LogitsMode::Skip`).
    pub logits: MlxArray,
    /// Optional hidden-state taps explicitly tagged with [`HiddenTapKind`].
    pub hidden_taps: Vec<HiddenTap>,
    /// Optional per-MoE-layer routed expert indices `(graph_node_id, topk_inds)` when tracing.
    pub expert_indices: Vec<(usize, MlxArray)>,
}

/// Opaque per-request state owned by a non-Qwen4 [`LlmModel`] speculative drafter
/// (e.g., Inkling-2 bidirectional DSpark ring buffer, Inkling Small 8-head MTP cache,
/// Gemma 4 stateless assistant).
pub trait SpeculativeDraftState: Send + Any {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn collect_eval_arrays<'a>(&'a self, _out: &mut Vec<&'a MlxArray>) {}
}

/// Per-draft-step sampling density returned by [`LlmModel::propose_speculative_drafts`] for
/// lossless GPU rejection/residual verification in [`crate::scheduler`].
#[derive(Debug, Clone)]
pub enum GenericDraftDensity {
    Greedy,
    TopK {
        ids: MlxArray,
        log_density: MlxArray,
    },
    Full {
        log_density: MlxArray,
    },
}

/// Output of a single generic speculative draft proposal round (`1..=max_drafts` tokens).
#[derive(Debug, Clone)]
pub struct GenericDraftOutput {
    /// Proposed draft tokens, each a `[1]` `UInt32` GPU array.
    pub tokens: Vec<MlxArray>,
    /// Matching per-step sampling densities for lossless verification.
    pub densities: Vec<GenericDraftDensity>,
}

/// Unified `Send` trait implemented by all 7 modern LLM model families in `rumlx-llm`.
///
/// Because `MlxArray` is `Send` and `!Sync`, `LlmModel` requires `Send` only and executes
/// exclusively under `Mutex<Box<dyn LlmModel>>` on the dedicated GPU executor thread.
pub trait LlmModel: Send {
    /// Returns static model metadata and capabilities.
    fn info(&self) -> LlmModelInfo;

    /// Returns the immutable static DAG served by `GET /api/graph`.
    fn graph_spec(&self) -> &ModelGraphSpec;

    /// Returns this model family's chat template / stop-token / parser adapter.
    fn chat_adapter(&self) -> Arc<dyn ModelChatAdapter>;

    /// Advertises optional speculative decoding support.
    fn speculative_capability(&self) -> SpeculativeCapability {
        SpeculativeCapability::None
    }

    /// Returns `true` when this non-Qwen4 model opts into zero-draft-forward 3-gram
    /// `ContextCopy-15` speculative verification during greedy standard decoding
    /// (requires [`Self::rollback_cache`] support).
    fn supports_context_copy(&self) -> bool {
        false
    }

    /// Returns `true` when this model implements [`Self::forward_token_array_mode`] so the
    /// scheduler can feed a still-in-flight GPU token `MlxArray` directly into the next step's
    /// embedding without stalling the host for `item_u32()` / `to_vec_i32()`.
    fn supports_gpu_token_array_forward(&self) -> bool {
        false
    }

    /// Runs forward directly from a `[1, L]` (or `[L]`) GPU token-ID `MlxArray` without host sync.
    fn forward_token_array_mode(
        &self,
        _token_ids: &MlxArray,
        _cache: &mut dyn LlmCache,
        _is_speculative_verify: bool,
        _logits_mode: LogitsMode,
        _trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError> {
        Err(MlxError::InvalidArg(format!(
            "model `{}` does not implement forward_token_array_mode",
            self.info().model_id
        )))
    }

    /// Declares which [`HiddenTapKind`]s this model can emit for speculative drafters.
    fn supported_hidden_taps(&self) -> &[HiddenTapKind] {
        &[]
    }

    /// Returns `true` if a vision tower / multimodal encoder is loaded and fully wired for
    /// raw image byte encoding + multimodal prefill on this instance.
    fn has_vision(&self) -> bool {
        self.info().has_vision
    }

    /// Load-time serving optimization hook invoked once by `LlmEngine` after loading a model
    /// (e.g., Qwen4 DFlash2 Turbo linear-only Q4 quantization). Defaults to a no-op.
    fn prepare_for_serving(&mut self, _params: &LlmEffectiveParams) -> Result<(), MlxError> {
        Ok(())
    }

    /// Encodes raw encoded image bytes (PNG/JPEG/WebP) into visual feature tokens `[N_vis, H]`
    /// and returns `(visual_features, num_vision_tokens)` for generic multimodal models.
    fn encode_vision_image(&self, _raw_bytes: &[u8]) -> Result<(MlxArray, usize), MlxError> {
        Err(MlxError::Core(CoreError::UnsupportedCapability(format!(
            "model `{}` does not implement generic vision image encoding",
            self.info().model_id
        ))))
    }

    /// Encodes raw image bytes and returns `(visual_features, grid_thw, num_vision_tokens)`.
    ///
    /// Default implementation delegates to [`Self::encode_vision_image`] with a flat
    /// `[1, 1, num_vision_tokens]` grid; models with spatial M-RoPE grids (such as Qwen4)
    /// override this to report their native `[T, H, W]` grid and record vision trace nodes.
    fn encode_vision_image_with_grid(
        &self,
        raw_bytes: &[u8],
        _trace: Option<&TraceRegistry>,
    ) -> Result<(MlxArray, [i32; 3], usize), MlxError> {
        let (vis_emb, n_vis) = self.encode_vision_image(raw_bytes)?;
        Ok((vis_emb, [1, 1, n_vis as i32], n_vis))
    }

    /// Executes a multimodal prefill chunk where image placeholder tokens in `token_ids` are
    /// replaced in order by visual features from `image_features`.
    fn forward_multimodal_tokens_mode(
        &self,
        _token_ids: &[u32],
        _image_features: &[MlxArray],
        _cache: &mut dyn LlmCache,
        _logits_mode: LogitsMode,
        _trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError> {
        Err(MlxError::Core(CoreError::UnsupportedCapability(format!(
            "model `{}` does not implement generic multimodal prefill forward",
            self.info().model_id
        ))))
    }

    /// Allocates a fresh per-request cache configured according to `params`.
    fn make_llm_cache(&self, params: &LlmEffectiveParams) -> Box<dyn LlmCache>;

    /// Executes a prefill chunk, single decode token, or speculative verify window.
    fn forward_tokens_mode(
        &self,
        token_ids: &[u32],
        cache: &mut dyn LlmCache,
        is_speculative_verify: bool,
        logits_mode: LogitsMode,
        trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError>;

    /// Convenience single-token decode step returning last-token logits.
    fn forward_decode_step(
        &self,
        token_id: u32,
        cache: &mut dyn LlmCache,
        trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError> {
        self.forward_tokens_mode(
            &[token_id],
            cache,
            false,
            LogitsMode::LastTokenOnly,
            trace,
        )
    }

    /// Executes batched 1-token decode across `B` independent request caches.
    ///
    /// Default implementation runs per-request `forward_decode_step`; models with dedicated
    /// `BatchKvCache` paths may override this for fused multi-request batching.
    fn forward_batched_decode(
        &self,
        token_ids: &[u32],
        caches: &mut [&mut dyn LlmCache],
        trace: Option<&TraceRegistry>,
    ) -> Result<Vec<LlmForwardOutput>, MlxError> {
        if token_ids.len() != caches.len() {
            return Err(MlxError::InvalidArg(format!(
                "forward_batched_decode token count ({}) != cache count ({})",
                token_ids.len(),
                caches.len()
            )));
        }
        let mut outputs = Vec::with_capacity(token_ids.len());
        for (&tok, cache) in token_ids.iter().zip(caches.iter_mut()) {
            outputs.push(self.forward_decode_step(tok, *cache, trace)?);
        }
        Ok(outputs)
    }

    /// Optional tree-structured speculative verification forward pass consuming [`VerifyTree`].
    fn forward_verify_tree(
        &self,
        _token_ids: &[u32],
        _cache: &mut dyn LlmCache,
        _tree: &VerifyTree,
        _trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError> {
        Err(MlxError::Core(CoreError::UnsupportedCapability(format!(
            "model `{}` does not implement VerifyTree forward",
            self.info().model_id
        ))))
    }

    /// Rolls back `cache` after accepting `accepted` out of `num_drafts` speculative tokens.
    fn rollback_cache(
        &self,
        _cache: &mut dyn LlmCache,
        _accepted: usize,
        _num_drafts: usize,
    ) -> Result<(), MlxError> {
        Err(MlxError::Core(CoreError::UnsupportedCapability(format!(
            "model `{}` does not support speculative cache rollback",
            self.info().model_id
        ))))
    }

    /// Commits a (possibly non-contiguous) accepted path after [`Self::forward_verify_tree`].
    fn commit_accepted_tree_path(
        &self,
        _cache: &mut dyn LlmCache,
        _accepted_rows: &[usize],
    ) -> Result<(), MlxError> {
        Err(MlxError::Core(CoreError::UnsupportedCapability(format!(
            "model `{}` does not support VerifyTree path commit",
            self.info().model_id
        ))))
    }

    /// Maximum draft tokens proposed per generic speculative round (e.g., `block_size - 1 = 7`
    /// for Inkling-2 DSpark or `8` for Inkling Small 8-head MTP).
    fn speculative_max_draft_tokens(&self) -> usize {
        0
    }

    /// Allocates per-request speculative drafter state when speculative decoding is enabled for
    /// this model (returns `None` when speculative drafting is inactive or handled via `as_qwen4`).
    fn make_speculative_state(
        &self,
        _params: &LlmEffectiveParams,
    ) -> Option<Box<dyn SpeculativeDraftState>> {
        None
    }

    /// Feeds newly committed target hidden taps and tokens into the per-request speculative state
    /// (called after each prefill chunk and after each verify+rollback round with
    /// `committed_count = accepted + 1`).
    fn observe_speculative_taps(
        &self,
        _taps: &[HiddenTap],
        _token_ids: &[u32],
        _committed_count: usize,
        _state: &mut dyn SpeculativeDraftState,
    ) -> Result<(), MlxError> {
        Ok(())
    }

    /// Cache-aware variant of [`Self::observe_speculative_taps`] for models (such as Gemma 4)
    /// whose stateless assistant drafter consumes request-private shared KV banks directly from
    /// `cache` rather than shared model state. Defaults to calling [`Self::observe_speculative_taps`].
    fn observe_speculative_taps_with_cache(
        &self,
        taps: &[HiddenTap],
        token_ids: &[u32],
        committed_count: usize,
        cache: &dyn LlmCache,
        state: &mut dyn SpeculativeDraftState,
    ) -> Result<(), MlxError> {
        let _ = cache;
        self.observe_speculative_taps(taps, token_ids, committed_count, state)
    }

    /// Proposes up to `max_drafts` speculative tokens starting from `anchor_tok`.
    fn propose_speculative_drafts(
        &self,
        _anchor_tok: u32,
        _max_drafts: usize,
        _history_gpu: Option<&MlxArray>,
        _sampling: &GpuSamplingConfig,
        _rng_keys: &[MlxArray],
        _state: &mut dyn SpeculativeDraftState,
    ) -> Result<GenericDraftOutput, MlxError> {
        Err(MlxError::Core(CoreError::UnsupportedCapability(format!(
            "model `{}` does not implement generic speculative drafting",
            self.info().model_id
        ))))
    }

    /// Releases transient caches/slots and clears MLX free buffers when idle.
    fn release_idle_memory(&mut self) -> Result<(), MlxError> {
        rumlx_mlx::safe_clear_cache()
    }

    /// Optional per-layer PLE prefetch telemetry `(layer_idx, hits, misses)`.
    fn ple_prefetch_stats(&self) -> Vec<(usize, u64, u64)> {
        Vec::new()
    }

    /// Builds an architecture-specialized block-paged prefix cache when supported.
    /// Returning `None` falls back to `GenericPrefixCachePool`.
    fn build_prefix_cache(
        &self,
        _model_key: &str,
        _max_bytes: u64,
        _params: &LlmEffectiveParams,
        _ssd_dir: Option<std::path::PathBuf>,
        _ssd_cap_bytes: u64,
    ) -> Option<Arc<parking_lot::Mutex<crate::cache::BlockPagedPrefixCache>>> {
        None
    }

    /// Optional load-time coarse draft head for accelerated speculative drafting.
    fn build_coarse_draft_head(
        &self,
        _params: &LlmEffectiveParams,
    ) -> Option<crate::speculative::CoarseDraftHead> {
        None
    }

    /// Optional load-time pruned draft vocabulary for accelerated block drafting.
    fn build_draft_vocabulary(
        &self,
        _params: &LlmEffectiveParams,
    ) -> Option<crate::speculative::DraftVocabulary> {
        None
    }

    /// Returns `true` when this model provides a fused continuous-batching decode path.
    fn supports_continuous_batch(&self) -> bool {
        false
    }

    /// Returns `true` when `cache` is eligible to join this model's continuous-batch group.
    fn is_continuous_batch_cache_compatible(&self, _cache: &dyn LlmCache) -> bool {
        false
    }

    /// Zero-overhead fast-path accessor for Qwen4's specialized Lightning MTP / DFlash2 /
    /// BlockPagedPrefixCache / BatchQwen4Cache scheduler pipeline.
    fn as_qwen4(&self) -> Option<&Qwen4Model> {
        None
    }

    /// Mutable fast-path accessor for Qwen4 load-time quantization & cache hooks.
    fn as_qwen4_mut(&mut self) -> Option<&mut Qwen4Model> {
        None
    }
}
