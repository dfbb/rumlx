//! ASR worker engine (`rumlx-asr`) implementing Cohere Transcribe 2.0 (`cohere_asr_v2`).
//!
//! Exports unified Wave 4 `rumlx-cli` integration contracts:
//! - [`AsrFactory`] implementing [`rumlx_core::ModelFactory`] (~2.8 GiB runtime budget)
//! - [`run_worker`] initializing the embedded MLX runtime, loading weights, and serving HTTP
//! - [`build_asr_router`] mounting OpenAI-compatible `POST /v1/audio/transcriptions` + base routes

pub mod alignment;
pub mod config;
pub mod conformer;
pub mod decoder;
pub mod mel_gpu;
pub mod model;
pub mod server;

use std::sync::Arc;

use rumlx_core::{
    ArchitectureId, CoreError, HardwareProfile, MemoryBudget, ModelEntry, ModelFactory, ModelKind,
    TraceRegistry,
};
use rumlx_server::WorkerServerState;
use serde_json::Value;

pub use alignment::{
    AlignmentHeads, PreparedAlignmentPlan, WordAligner, WordBoundaryHead, WordTimestamp,
    WordTimestampHead, ctc_spans, is_chinese_or_japanese_script, normalize_ctc_piece,
    normalize_ctc_text, place_word_boundaries,
};
pub use config::{
    ASR_RUNTIME_WORKSPACE_BYTES, AlignmentHeadConfig, AsrError, AsrGraphNodes, CohereAsrConfig,
    DEFAULT_ASR_MAX_IN_FLIGHT, DEFAULT_MAX_AUDIO_MONO_SAMPLES, DEFAULT_MAX_AUDIO_SECS,
    DEFAULT_TRANSCRIPT_MODE, DecoderConfig, EncoderConfig, ProcessorSettings, SUPPORTED_LANGUAGES,
    SUPPORTED_TRANSCRIPT_MODES, build_asr_graph_spec, estimate_cohere_asr_budget,
    max_mono_samples_for_workspace,
};
pub use conformer::{
    ConformerConvolution, ConformerEncoder, ConformerEncoderLayer, ConformerSelfAttention,
    EncoderOutput, Subsampler, SwiGluFeedForward,
};
pub use decoder::{
    BatchDecoderCache, BatchDecoderLayerCache, CohereDecoder, DecoderAttention, DecoderCache,
    DecoderLayer, DecoderLayerCache,
};
pub use mel_gpu::GpuMelFrontend;
pub use model::{
    CohereAsrModel, DEFAULT_DECODE_SYNC_INTERVAL, DEFAULT_ENERGY_WINDOW_SAMPLES, TranscribeOptions,
    TranscriptSegment, TranscriptionOutput, build_prompt_tokens, decode_and_resample_asr_audio,
    decode_and_resample_asr_audio_owned, format_prompt_string, greedy_decode_batch,
    greedy_decode_single, join_segment_texts, plan_audio_chunks, resolve_decode_batch_size,
    validate_language, validate_transcript_mode,
};
pub use server::{
    AsrBackend, AsrRouterState, AsrServerDefaults, CohereAsrBackend, build_asr_router,
};

/// Control-plane factory for ASR (`ModelKind::Asr`) runtime memory budget estimation.
///
/// Estimates ~2.8 GiB total RAM (~2.4 GiB resident 8-bit/BF16 weights + ~0.4 GiB workspace)
/// for `cohere-transcribe-2.0-8bit`, passing admission across all 16 GB+ Apple Silicon Macs.
#[derive(Debug, Clone, Copy, Default)]
pub struct AsrFactory;

impl AsrFactory {
    pub fn new() -> Self {
        Self
    }
}

impl ModelFactory for AsrFactory {
    fn kind(&self) -> ModelKind {
        ModelKind::Asr
    }

    fn supports(&self, entry: &ModelEntry) -> bool {
        entry.kind == ModelKind::Asr
            && matches!(entry.arch, ArchitectureId::CohereAsrV2 | ArchitectureId::Unknown(_))
    }

    fn estimate_budget(
        &self,
        entry: &ModelEntry,
        _params: &Value,
        _hw: &HardwareProfile,
    ) -> Result<MemoryBudget, CoreError> {
        if entry.kind != ModelKind::Asr {
            return Err(CoreError::InvalidConfig(format!(
                "AsrFactory does not support model kind {}",
                entry.kind
            )));
        }
        Ok(estimate_cohere_asr_budget(entry))
    }
}

/// Computes the effective runtime workspace budget under `memory_cap_bytes`.
///
/// Monotonically non-decreasing for positive caps: tight caps at or below
/// `budget.resident_weights_bytes` clamp to `0`, while `0` means uncapped.
pub fn compute_effective_workspace(memory_cap_bytes: u64, budget: &MemoryBudget) -> u64 {
    if memory_cap_bytes == 0 {
        budget.runtime_workspace_bytes
    } else {
        memory_cap_bytes
            .saturating_sub(budget.resident_weights_bytes)
            .min(budget.runtime_workspace_bytes)
    }
}

/// Starts the `rumlx-asr` worker process on `host:port`.
///
/// Calls `rumlx_mlx::bootstrap_mlx_worker(memory_cap_bytes, metal_wired_cap_bytes)?` as its
/// very first action before touching any MLX API, loads the Cohere ASR v2 checkpoint on
/// a dedicated single-thread GPU actor, and serves HTTP until `shutdown_rx` or OS signal.
pub async fn run_worker(cfg: rumlx_server::WorkerLaunchConfig) -> anyhow::Result<()> {
    let (_metallib_path, _hw) =
        rumlx_mlx::bootstrap_mlx_worker(cfg.memory_cap_bytes, cfg.metal_wired_cap_bytes)?;

    let mut defaults = AsrServerDefaults::from_params(&cfg.effective_params);
    let budget = estimate_cohere_asr_budget(&cfg.entry);
    let effective_workspace = compute_effective_workspace(cfg.memory_cap_bytes, &budget);
    let admitted_max_audio_samples = max_mono_samples_for_workspace(effective_workspace);
    defaults.max_audio_samples = defaults.max_audio_samples.min(admitted_max_audio_samples);

    tracing::info!(
        model_id = %cfg.entry.id,
        path = %cfg.entry.path.display(),
        host = %cfg.host,
        port = cfg.port,
        memory_cap_bytes = cfg.memory_cap_bytes,
        max_audio_samples = defaults.max_audio_samples,
        max_in_flight = defaults.max_in_flight,
        "Loading Cohere ASR v2 checkpoint"
    );

    let backend = Arc::new(CohereAsrBackend::spawn_load_with_workspace(
        cfg.entry.path.clone(),
        cfg.entry.id.clone(),
        defaults,
        effective_workspace,
    )?);

    let trace = Arc::new(TraceRegistry::new(backend.graph_spec().clone()));
    let base_state = Arc::new(WorkerServerState::new(cfg.entry, trace));
    let router = build_asr_router(backend, base_state);

    rumlx_server::serve_worker(&cfg.host, cfg.port, router, cfg.shutdown_rx).await?;
    Ok(())
}
