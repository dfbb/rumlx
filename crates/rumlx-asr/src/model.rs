//! End-to-end Cohere Transcribe 2.0 (`cohere_asr_v2`) inference model:
//! pure-Rust audio decode/resample + GPU `as_strided`/`fft_rfft` & cached `CohereMelExtractor`
//! log-Mel frontend, quiet-boundary long-audio chunking, 48-layer Conformer encoder,
//! 8-layer GQA/MHA decoder with async 16-step pipelining & multi-chunk `BatchKvCache` batched
//! decoding, sparse 150× L8 CTC + L24 dilated Conv1D word-level alignment, and per-chunk/batch
//! `safe_clear_cache()` memory governance.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use rumlx_audio_io::{
    AudioIoError, CohereMelExtractor, decode_audio_bytes_mono_bounded_for_target,
    decode_audio_vec_mono_bounded_for_target, into_resampled_mono,
};
use rumlx_core::{ModelGraphSpec, TraceRegistry};
use rumlx_mlx::{
    Dtype, MlxArray, SafetensorsLoader, async_eval, eval, ops, safe_clear_cache,
};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::alignment::{
    AlignmentHeads, WordAligner, WordTimestamp, is_chinese_or_japanese_script,
};
use crate::config::{
    ASR_RUNTIME_WORKSPACE_BYTES, AsrError, AsrGraphNodes, CohereAsrConfig,
    DEFAULT_MAX_AUDIO_MONO_SAMPLES, DEFAULT_TRANSCRIPT_MODE, ProcessorSettings,
    SUPPORTED_LANGUAGES, SUPPORTED_TRANSCRIPT_MODES, build_asr_graph_spec,
};
use crate::conformer::{ConformerEncoder, build_valid_bool_mask};
use crate::decoder::{BatchDecoderCache, CohereDecoder, DecoderCache};
use crate::mel_gpu::GpuMelFrontend;

/// Default quiet-boundary search window step in samples (`0.1s` at `16 kHz`).
pub const DEFAULT_ENERGY_WINDOW_SAMPLES: usize = 1600;

/// Default host-GPU EOS synchronization interval for asynchronous autoregressive decoding.
pub const DEFAULT_DECODE_SYNC_INTERVAL: usize = 16;

/// Options controlling a single ASR transcription request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscribeOptions {
    /// ISO language code (`"en"`, `"zh"`, ...) or `"auto"` (`"unklang"`).
    pub language: String,
    /// `"verbatim"` (default, preserves fillers/repetitions) or `"clean"`.
    pub transcript_mode: String,
    /// Maximum decoder tokens generated per audio chunk.
    pub max_tokens: usize,
    /// Enable L8 CTC + L24 dilated Conv1D word-level timestamps.
    pub word_timestamps: bool,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            language: "auto".to_string(),
            transcript_mode: DEFAULT_TRANSCRIPT_MODE.to_string(),
            max_tokens: 1024,
            word_timestamps: false,
        }
    }
}

/// One transcribed audio segment (corresponds to a chunk in long-audio splitting).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub id: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub words: Vec<WordTimestamp>,
}

/// Complete ASR transcription output with throughput & audio timing metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionOutput {
    pub text: String,
    pub language: String,
    pub transcript_mode: String,
    pub duration_secs: f64,
    pub elapsed_secs: f64,
    pub rtf: f64,
    pub audio_speedup: f64,
    pub prompt_tokens: usize,
    pub generation_tokens: usize,
    pub segments: Vec<TranscriptSegment>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub words: Vec<WordTimestamp>,
}

/// Validates and normalizes `language` (defaults `None` / `""` to `"auto"`).
pub fn validate_language(language: Option<&str>) -> Result<String, AsrError> {
    let raw = language.unwrap_or("auto").trim().to_ascii_lowercase();
    let normalized = if raw.is_empty() {
        "auto".to_string()
    } else {
        raw
    };
    if !SUPPORTED_LANGUAGES.contains(&normalized.as_str()) {
        return Err(AsrError::InvalidArg(format!(
            "unsupported language '{normalized}'; supported: {}",
            SUPPORTED_LANGUAGES.join(", ")
        )));
    }
    Ok(normalized)
}

/// Validates and normalizes `transcript_mode` (`"verbatim"` or `"clean"`).
pub fn validate_transcript_mode(mode: Option<&str>, default_mode: &str) -> Result<String, AsrError> {
    let raw = mode.unwrap_or(default_mode).trim().to_ascii_lowercase();
    let normalized = if raw.is_empty() {
        default_mode.to_ascii_lowercase()
    } else {
        raw
    };
    if !SUPPORTED_TRANSCRIPT_MODES.contains(&normalized.as_str()) {
        return Err(AsrError::InvalidArg(format!(
            "unsupported transcript_mode '{normalized}'; expected 'verbatim' or 'clean'"
        )));
    }
    Ok(normalized)
}

/// Formats the Cohere ASR v2 control prompt string following `processor_config.json`:
/// `<|startofcontext|><|startoftranscript|><|pnc|><|{transcript_mode}|><|{lang}|>`.
pub fn format_prompt_string(language: &str, transcript_mode: &str) -> Result<String, AsrError> {
    let lang = validate_language(Some(language))?;
    let mode = validate_transcript_mode(Some(transcript_mode), DEFAULT_TRANSCRIPT_MODE)?;
    let lang_tag = if lang == "auto" {
        "unklang"
    } else {
        lang.as_str()
    };
    Ok(format!(
        "<|startofcontext|><|startoftranscript|><|pnc|><|{mode}|><|{lang_tag}|>"
    ))
}

/// Constructs the exact decoder prompt token ID sequence:
/// `[decoder_start_token_id, ...encode(prompt_string, add_special_tokens=false)]`.
pub fn build_prompt_tokens(
    tokenizer: &Tokenizer,
    decoder_start_token_id: u32,
    language: &str,
    transcript_mode: &str,
) -> Result<Vec<u32>, AsrError> {
    let prompt_str = format_prompt_string(language, transcript_mode)?;
    let enc = tokenizer
        .encode(prompt_str.as_str(), false)
        .map_err(|e| AsrError::Tokenizer(format!("failed to encode prompt '{prompt_str}': {e}")))?;
    let mut ids = Vec::with_capacity(1 + enc.get_ids().len());
    ids.push(decoder_start_token_id);
    ids.extend_from_slice(enc.get_ids());
    Ok(ids)
}

/// Splits a long mono waveform into `(start_sample, end_sample)` chunks by picking
/// the quietest `energy_window_samples` slice within the trailing `search_window_secs`
/// of each `max_chunk_secs` segment (matching `cohere_asr_v2.py`).
pub fn plan_audio_chunks(
    waveform: &[f32],
    sample_rate: u32,
    max_chunk_secs: usize,
    search_window_secs: usize,
    energy_window_samples: usize,
) -> Vec<(usize, usize)> {
    if waveform.is_empty() {
        return Vec::new();
    }
    let sr = sample_rate.max(1) as usize;
    let chunk_size = max_chunk_secs.max(1) * sr;
    let search_size = search_window_secs.min(max_chunk_secs.saturating_sub(1)) * sr;
    let window = energy_window_samples.max(1);

    let mut chunks = Vec::new();
    let mut position = 0usize;
    while position < waveform.len() {
        let mut end = (position + chunk_size).min(waveform.len());
        if end < waveform.len() && search_size > window {
            let search_start = end.saturating_sub(search_size).max(position + window);
            if search_start + window < end {
                let mut best_pos = search_start;
                let mut best_energy = f64::INFINITY;
                let mut i = search_start;
                while i + window <= end {
                    let energy: f64 = waveform[i..i + window]
                        .iter()
                        .map(|&s| {
                            let v = f64::from(s);
                            v * v
                        })
                        .sum::<f64>()
                        / (window as f64);
                    if energy < best_energy {
                        best_energy = energy;
                        best_pos = i;
                    }
                    i += window;
                }
                end = best_pos;
            }
        }
        if end <= position {
            end = (position + chunk_size).min(waveform.len());
        }
        chunks.push((position, end));
        position = end;
    }
    chunks
}

/// Joins segment texts respecting CJK/Japanese no-space script conventions.
pub fn join_segment_texts(segments: &[TranscriptSegment], language: &str) -> String {
    let non_empty: Vec<&str> = segments
        .iter()
        .map(|s| s.text.trim())
        .filter(|t| !t.is_empty())
        .collect();
    if non_empty.is_empty() {
        return String::new();
    }
    let raw_concat = non_empty.join("");
    let no_space = matches!(language, "ja" | "zh")
        || (language == "auto" && is_chinese_or_japanese_script(&raw_concat));
    if no_space {
        raw_concat
    } else {
        non_empty.join(" ")
    }
}

/// Decodes compressed/raw audio bytes directly to mono with a hard sample-count bound and
/// resamples to `target_sample_rate` (zero extra copy when the source rate already matches).
///
/// Allows up to `max_mono_samples * 3` raw pre-resample samples so 48 kHz sources enjoy the
/// full 30-minute target duration budget while still rejecting oversized or ultra-high-rate
/// streams during `symphonia` packet decoding before unbounded allocation.
pub fn decode_and_resample_asr_audio(
    audio_bytes: &[u8],
    hint_ext: Option<&str>,
    target_sample_rate: u32,
    max_mono_samples: usize,
) -> Result<Vec<f32>, AsrError> {
    let max_raw_samples = max_mono_samples.saturating_mul(3);
    let (mono, source_sr) = decode_audio_bytes_mono_bounded_for_target(
        audio_bytes,
        hint_ext,
        target_sample_rate,
        max_mono_samples,
        max_raw_samples,
    )?;
    Ok(into_resampled_mono(mono, source_sr, target_sample_rate)?)
}

/// Owned-buffer counterpart of [`decode_and_resample_asr_audio`] avoiding a duplicate copy of the
/// encoded input payload and releasing it immediately once decoding finishes.
pub fn decode_and_resample_asr_audio_owned(
    audio_bytes: Vec<u8>,
    hint_ext: Option<&str>,
    target_sample_rate: u32,
    max_mono_samples: usize,
) -> Result<Vec<f32>, AsrError> {
    let max_raw_samples = max_mono_samples.saturating_mul(3);
    let (mono, source_sr) = decode_audio_vec_mono_bounded_for_target(
        audio_bytes,
        hint_ext,
        target_sample_rate,
        max_mono_samples,
        max_raw_samples,
    )?;
    Ok(into_resampled_mono(mono, source_sr, target_sample_rate)?)
}

/// Chooses a safe multi-chunk decoder batch size (`B = 1..=8`, capped to `4` with word timestamps)
/// bounded by the admitted runtime workspace budget.
pub fn resolve_decode_batch_size(
    num_chunks: usize,
    word_timestamps: bool,
    workspace_bytes: u64,
) -> usize {
    if num_chunks <= 1 {
        return 1;
    }
    let per_slot_bytes: u64 = if word_timestamps {
        48 * 1024 * 1024
    } else {
        36 * 1024 * 1024
    };
    let usable = workspace_bytes.saturating_sub(120 * 1024 * 1024);
    let max_by_workspace = (usable / per_slot_bytes).max(1) as usize;
    let cap = if word_timestamps { 4 } else { 8 };
    num_chunks.min(cap).min(max_by_workspace).max(1)
}

/// Runs single-chunk greedy autoregressive decoding (`B = 1`) using prefill last-row LM head
/// and asynchronous `async_eval` pipelining with EOS check every `sync_interval` steps
/// (default `16`). Passing `sync_interval <= 1` executes synchronous token-by-token decoding.
#[allow(clippy::too_many_arguments)]
pub fn greedy_decode_single(
    decoder: &CohereDecoder,
    memory: &MlxArray,
    encoder_attn_mask: Option<&MlxArray>,
    cache: &mut DecoderCache,
    prompt_i32: &[i32],
    eos_token_id: u32,
    budget: usize,
    sync_interval: usize,
    trace: Option<(&TraceRegistry, &AsrGraphNodes)>,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<u32>, AsrError> {
    if budget == 0 {
        return Ok(Vec::new());
    }
    let prompt_ids = MlxArray::from_slice_i32(prompt_i32, &[1, prompt_i32.len() as i32])?;

    // Synchronous token-by-token path (exact reference when sync_interval <= 1).
    if sync_interval <= 1 {
        let mut ids = prompt_ids;
        let mut tokens = Vec::new();
        for _ in 0..budget {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err(AsrError::Cancelled);
            }
            let logits = decoder.forward_last_logits(
                &ids,
                Some(memory),
                encoder_attn_mask,
                cache,
                trace,
            )?;
            let next_tok = ops::argmax_axis(&logits.squeeze_axis(1)?, -1, true)?;
            let tok_id = next_tok.item_u32()?;
            if tok_id == eos_token_id {
                break;
            }
            tokens.push(tok_id);
            ids = next_tok.astype(Dtype::Int32)?;
        }
        return Ok(tokens);
    }

    // Asynchronous double-buffered 16-step pipeline.
    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        return Err(AsrError::Cancelled);
    }
    let eos_i32 = eos_token_id as i32;
    let eos_scalar = MlxArray::from_i32(eos_i32);

    let prefill_logits = decoder.forward_last_logits(
        &prompt_ids,
        Some(memory),
        encoder_attn_mask,
        cache,
        trace,
    )?;
    let mut current_tokens =
        ops::argmax_axis(&prefill_logits.squeeze_axis(1)?, -1, false)?.astype(Dtype::Int32)?; // [1]
    let mut finished = ops::equal(&current_tokens, &eos_scalar)?; // [1] bool

    let mut token_steps: Vec<MlxArray> = Vec::with_capacity(budget.min(256));
    token_steps.push(current_tokens.clone());

    if budget == 1 {
        let tok = current_tokens.item_i32()? as u32;
        return Ok(if tok == eos_token_id {
            Vec::new()
        } else {
            vec![tok]
        });
    }

    // Submit prefill + first argmax asynchronously right away.
    {
        let mut to_async: Vec<&MlxArray> = Vec::with_capacity(2 + cache.layers.len() * 2);
        to_async.push(&current_tokens);
        to_async.push(&finished);
        cache.collect_self_kv_eval_arrays(&mut to_async);
        async_eval(&to_async)?;
    }

    for step in 1..budget {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err(AsrError::Cancelled);
        }

        // Capture EOS state from the previous step before submitting the current step so
        // host EOS check overlaps with GPU execution of the next step!
        let pending_eos_check = if step % sync_interval == 0 {
            Some(ops::all(&finished, false)?)
        } else {
            None
        };

        let feed = ops::where_cond(&finished, &eos_scalar, &current_tokens)?.reshape(&[1, 1])?;
        let logits = decoder.forward_last_logits(
            &feed,
            Some(memory),
            encoder_attn_mask,
            cache,
            trace,
        )?;
        current_tokens =
            ops::argmax_axis(&logits.squeeze_axis(1)?, -1, false)?.astype(Dtype::Int32)?;
        finished = ops::logical_or(&finished, &ops::equal(&current_tokens, &eos_scalar)?)?;
        token_steps.push(current_tokens.clone());

        {
            let mut to_async: Vec<&MlxArray> = Vec::with_capacity(2 + cache.layers.len() * 2);
            to_async.push(&current_tokens);
            to_async.push(&finished);
            cache.collect_self_kv_eval_arrays(&mut to_async);
            async_eval(&to_async)?;
        }

        if let Some(eos_all) = pending_eos_check
            && eos_all.item_bool()?
        {
            break;
        }
    }

    let step_refs: Vec<&MlxArray> = token_steps.iter().collect();
    let stacked = ops::stack(&step_refs, 1)?; // [1, num_steps]
    let all_tokens = stacked.to_vec_i32()?;
    let mut out = Vec::with_capacity(all_tokens.len());
    for tok in all_tokens {
        let tid = tok as u32;
        if tid == eos_token_id {
            break;
        }
        out.push(tid);
    }
    Ok(out)
}

/// Runs batched multi-chunk greedy autoregressive decoding (`B >= 1`) backed by
/// [`BatchDecoderCache`] (`BatchKvCache`) with per-chunk EOS tracking, prefill last-row LM head,
/// and asynchronous `async_eval` pipelining (EOS check every `sync_interval` steps).
#[allow(clippy::too_many_arguments)]
pub fn greedy_decode_batch(
    decoder: &CohereDecoder,
    batch_memory: &MlxArray,
    batch_encoder_attn_mask: Option<&MlxArray>,
    batch_cache: &mut BatchDecoderCache,
    prompt_i32: &[i32],
    eos_token_id: u32,
    budget: usize,
    sync_interval: usize,
    trace: Option<(&TraceRegistry, &AsrGraphNodes)>,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<Vec<u32>>, AsrError> {
    let batch_size = batch_memory.dim(0) as usize;
    if batch_size == 0 {
        return Ok(Vec::new());
    }
    if budget == 0 {
        return Ok(vec![Vec::new(); batch_size]);
    }
    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        return Err(AsrError::Cancelled);
    }

    let prompt_len = prompt_i32.len();
    let mut batched_prompt = Vec::with_capacity(batch_size * prompt_len);
    for _ in 0..batch_size {
        batched_prompt.extend_from_slice(prompt_i32);
    }
    let prompt_ids =
        MlxArray::from_slice_i32(&batched_prompt, &[batch_size as i32, prompt_len as i32])?;

    let eos_i32 = eos_token_id as i32;
    let eos_scalar = MlxArray::from_i32(eos_i32);
    let effective_sync = sync_interval.max(1);

    let prefill_logits = decoder.forward_last_logits_batch(
        &prompt_ids,
        Some(batch_memory),
        batch_encoder_attn_mask,
        batch_cache,
        trace,
    )?; // [B, 1, V]
    let mut current_tokens =
        ops::argmax_axis(&prefill_logits.squeeze_axis(1)?, -1, false)?.astype(Dtype::Int32)?; // [B]
    let mut finished = ops::equal(&current_tokens, &eos_scalar)?; // [B] bool

    let mut token_steps: Vec<MlxArray> = Vec::with_capacity(budget.min(256));
    token_steps.push(current_tokens.clone());

    if budget == 1 {
        let vals = current_tokens.to_vec_i32()?;
        return Ok(vals
            .into_iter()
            .map(|t| {
                let u = t as u32;
                if u == eos_token_id {
                    Vec::new()
                } else {
                    vec![u]
                }
            })
            .collect());
    }

    {
        let mut to_async: Vec<&MlxArray> = Vec::with_capacity(2 + batch_cache.layers.len() * 2);
        to_async.push(&current_tokens);
        to_async.push(&finished);
        batch_cache.collect_self_kv_eval_arrays(&mut to_async);
        async_eval(&to_async)?;
    }

    for step in 1..budget {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err(AsrError::Cancelled);
        }

        if effective_sync == 1 {
            if ops::all(&finished, false)?.item_bool()? {
                break;
            }
            let feed = ops::where_cond(&finished, &eos_scalar, &current_tokens)?
                .reshape(&[batch_size as i32, 1])?;
            let logits = decoder.forward_last_logits_batch(
                &feed,
                Some(batch_memory),
                batch_encoder_attn_mask,
                batch_cache,
                trace,
            )?;
            current_tokens =
                ops::argmax_axis(&logits.squeeze_axis(1)?, -1, false)?.astype(Dtype::Int32)?;
            finished = ops::logical_or(&finished, &ops::equal(&current_tokens, &eos_scalar)?)?;
            token_steps.push(current_tokens.clone());
            continue;
        }

        let pending_eos_check = if step % effective_sync == 0 {
            Some(ops::all(&finished, false)?)
        } else {
            None
        };

        let feed = ops::where_cond(&finished, &eos_scalar, &current_tokens)?
            .reshape(&[batch_size as i32, 1])?;
        let logits = decoder.forward_last_logits_batch(
            &feed,
            Some(batch_memory),
            batch_encoder_attn_mask,
            batch_cache,
            trace,
        )?;
        current_tokens =
            ops::argmax_axis(&logits.squeeze_axis(1)?, -1, false)?.astype(Dtype::Int32)?;
        finished = ops::logical_or(&finished, &ops::equal(&current_tokens, &eos_scalar)?)?;
        token_steps.push(current_tokens.clone());

        {
            let mut to_async: Vec<&MlxArray> = Vec::with_capacity(2 + batch_cache.layers.len() * 2);
            to_async.push(&current_tokens);
            to_async.push(&finished);
            batch_cache.collect_self_kv_eval_arrays(&mut to_async);
            async_eval(&to_async)?;
        }

        if let Some(eos_all) = pending_eos_check
            && eos_all.item_bool()?
        {
            break;
        }
    }

    let num_steps = token_steps.len();
    let step_refs: Vec<&MlxArray> = token_steps.iter().collect();
    let stacked = ops::stack(&step_refs, 1)?; // [B, num_steps]
    let all_tokens = stacked.to_vec_i32()?;

    let mut per_row = Vec::with_capacity(batch_size);
    for b in 0..batch_size {
        let row = &all_tokens[b * num_steps..(b + 1) * num_steps];
        let mut seq = Vec::new();
        for &tok in row {
            let tid = tok as u32;
            if tid == eos_token_id {
                break;
            }
            seq.push(tid);
        }
        per_row.push(seq);
    }
    Ok(per_row)
}

/// CPU-precomputed Mel chunk produced on a background thread while the GPU processes the
/// preceding batch of chunks.
struct CpuPrefetchedMel {
    orig_idx: usize,
    start_sample: usize,
    end_sample: usize,
    mel_data: Vec<f32>,
    seq_len: usize,
    n_mels: usize,
}

/// Encoded chunk state retained while its decode batch runs.
struct EncodedChunkSlot {
    orig_idx: usize,
    start_sample: usize,
    end_sample: usize,
    seq_len: usize,
    enc_len: i32,
    memory: MlxArray,
    features_f32: Option<MlxArray>,
    captured_states: HashMap<usize, MlxArray>,
}

/// Loaded Cohere Transcribe 2.0 (`cohere_asr_v2`) inference model.
///
/// Owns all MLX weight arrays (`Send`, executed on a dedicated single GPU thread in production).
pub struct CohereAsrModel {
    pub config: CohereAsrConfig,
    pub processor: ProcessorSettings,
    pub encoder: ConformerEncoder,
    pub decoder: CohereDecoder,
    pub alignment_heads: Option<AlignmentHeads>,
    pub tokenizer: Tokenizer,
    pub aligner: Option<WordAligner>,
    pub graph_spec: ModelGraphSpec,
    pub graph_nodes: AsrGraphNodes,
    pub max_audio_samples: usize,
    pub mel_frontend: GpuMelFrontend,
    cpu_mel_extractor: Arc<CohereMelExtractor>,
}

impl CohereAsrModel {
    /// Constructs a [`CohereAsrModel`] from pre-built components (useful for synthetic
    /// end-to-end multi-chunk / batched tests without loading multi-GiB weights).
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        model_id: impl Into<String>,
        config: CohereAsrConfig,
        processor: ProcessorSettings,
        encoder: ConformerEncoder,
        decoder: CohereDecoder,
        alignment_heads: Option<AlignmentHeads>,
        tokenizer: Tokenizer,
        aligner: Option<WordAligner>,
    ) -> Result<Self, AsrError> {
        let (graph_spec, graph_nodes) = build_asr_graph_spec(model_id, &config);
        let mel_cfg = processor.to_mel_config();
        let mel_frontend = GpuMelFrontend::new(mel_cfg.clone())?;
        let cpu_mel_extractor = Arc::new(CohereMelExtractor::new(mel_cfg));
        Ok(Self {
            config,
            processor,
            encoder,
            decoder,
            alignment_heads,
            tokenizer,
            aligner,
            graph_spec,
            graph_nodes,
            max_audio_samples: DEFAULT_MAX_AUDIO_MONO_SAMPLES,
            mel_frontend,
            cpu_mel_extractor,
        })
    }

    /// Loads a `cohere-transcribe-2.0` MLX checkpoint directory (8-bit affine linears,
    /// BF16 Conv2D/Conv1D weights, and optional F32 alignment heads).
    pub fn load(model_dir: &Path, model_id: impl Into<String>) -> Result<Self, AsrError> {
        let config = CohereAsrConfig::from_dir(model_dir)?;
        let processor = ProcessorSettings::from_dir_or_default(model_dir);
        let loader = SafetensorsLoader::open(model_dir)?;

        let encoder = ConformerEncoder::load(&loader, &config.encoder_config, "model.encoder")?;
        let decoder = CohereDecoder::load(
            &loader,
            &config.decoder_config,
            config.tie_word_embeddings,
            "model.decoder",
        )?;
        let alignment_heads = AlignmentHeads::load_opt(
            &loader,
            &config.encoder_config,
            config.alignment_config(),
        )?;

        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
            AsrError::Tokenizer(format!("failed to load {}: {e}", tok_path.display()))
        })?;
        let aligner = if alignment_heads.is_some() {
            Some(WordAligner::from_tokenizer(&tokenizer)?)
        } else {
            None
        };

        Self::from_parts(
            model_id,
            config,
            processor,
            encoder,
            decoder,
            alignment_heads,
            tokenizer,
            aligner,
        )
    }

    pub fn with_max_audio_samples(mut self, max_audio_samples: usize) -> Self {
        self.max_audio_samples = max_audio_samples.max(1);
        self
    }

    pub fn supports_word_timestamps(&self) -> bool {
        self.alignment_heads.is_some() && self.aligner.is_some()
    }

    pub fn prompt_tokens(
        &self,
        language: &str,
        transcript_mode: &str,
    ) -> Result<Vec<u32>, AsrError> {
        build_prompt_tokens(
            &self.tokenizer,
            self.config.decoder_start_token_id,
            language,
            transcript_mode,
        )
    }

    /// Decodes compressed/raw audio bytes via pure-Rust `rumlx-audio-io` with strict bounded
    /// in-place mono decoding, resamples to 16 kHz mono (zero-copy when already 16 kHz),
    /// and transcribes the recording.
    pub fn transcribe_bytes(
        &self,
        audio_bytes: &[u8],
        hint_ext: Option<&str>,
        opts: &TranscribeOptions,
        trace: Option<&TraceRegistry>,
        cancel: Option<&AtomicBool>,
        progress_cb: Option<&dyn Fn(usize, usize)>,
    ) -> Result<TranscriptionOutput, AsrError> {
        let mono_16k = decode_and_resample_asr_audio(
            audio_bytes,
            hint_ext,
            self.processor.sample_rate,
            self.max_audio_samples,
        )?;
        self.transcribe_mono_16k(&mono_16k, opts, trace, cancel, progress_cb)
    }

    /// Owned-buffer counterpart of [`Self::transcribe_bytes`] avoiding a duplicate copy of the
    /// encoded input payload and releasing it before resampling and Conformer execution.
    pub fn transcribe_owned_bytes(
        &self,
        audio_bytes: Vec<u8>,
        hint_ext: Option<&str>,
        opts: &TranscribeOptions,
        trace: Option<&TraceRegistry>,
        cancel: Option<&AtomicBool>,
        progress_cb: Option<&dyn Fn(usize, usize)>,
    ) -> Result<TranscriptionOutput, AsrError> {
        let mono_16k = decode_and_resample_asr_audio_owned(
            audio_bytes,
            hint_ext,
            self.processor.sample_rate,
            self.max_audio_samples,
        )?;
        self.transcribe_mono_16k(&mono_16k, opts, trace, cancel, progress_cb)
    }

    /// Runs sparse L8 CTC (~150× reduced projection & host transfer) + L24 boundary alignment
    /// for a single decoded chunk.
    #[allow(clippy::too_many_arguments)]
    fn align_chunk_sparse(
        &self,
        text: &str,
        language: &str,
        captured_states: &HashMap<usize, MlxArray>,
        features_f32: &MlxArray,
        seq_len: usize,
        seg_start: f64,
        trace_pair: Option<(&TraceRegistry, &AsrGraphNodes)>,
    ) -> Result<Vec<WordTimestamp>, AsrError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let (Some(heads), Some(aligner)) = (&self.alignment_heads, &self.aligner) else {
            return Ok(Vec::new());
        };
        let align_lang = if language == "auto" && is_chinese_or_japanese_script(text) {
            "zh"
        } else {
            language
        };

        // 1. Build CPU word -> unique CTC class mapping FIRST so GPU only projects ~50-150 classes.
        let Some(plan) = aligner.prepare_plan(&self.tokenizer, text, align_lang)? else {
            return Ok(Vec::new());
        };
        if heads.timestamp_head.vocab_size != plan.expected_full_classes {
            return Err(AsrError::Config(format!(
                "CTC head vocab size ({}) does not match tokenizer CTC vocab + blank ({})",
                heads.timestamp_head.vocab_size, plan.expected_full_classes
            )));
        }

        // 2. GPU sparse L8 CTC (`take_axis` + `addmm`) + L24 Word Boundary head.
        let (ctc_sparse_logits, boundary_logits) = heads.forward_chunk_sparse(
            captured_states,
            features_f32,
            seq_len,
            &plan.unique_class_indices,
            trace_pair,
        )?;
        eval(&[&ctc_sparse_logits, &boundary_logits])?;

        let ctc_vec = ctc_sparse_logits.to_vec_f32()?;
        let bd_vec = boundary_logits.to_vec_f32()?;
        aligner.align_with_plan(
            &plan,
            &ctc_vec,
            &bd_vec,
            seq_len,
            seg_start,
            &self.processor,
        )
    }

    /// Transcribes a mono `f32` PCM waveform already at `processor.sample_rate` (`16 kHz`).
    ///
    /// Automatically selects:
    /// - Single-chunk (`chunks.len() == 1`): zero-copy GPU Mel (`as_strided` + `fft_rfft` + `matmul`),
    ///   48-layer fused Conformer, prefill last-row LM head, and async 16-step greedy decode.
    /// - Multi-chunk (`chunks.len() > 1`): length-sorted batched decoding (`BatchKvCache`, `B=4..8`
    ///   bounded by workspace) with background CPU `CohereMelExtractor` overlap for subsequent batches,
    ///   per-chunk EOS tracking, sparse 150× L8 alignment, and `safe_clear_cache()` after each batch.
    pub fn transcribe_mono_16k(
        &self,
        mono_16k: &[f32],
        opts: &TranscribeOptions,
        trace: Option<&TraceRegistry>,
        cancel: Option<&AtomicBool>,
        progress_cb: Option<&dyn Fn(usize, usize)>,
    ) -> Result<TranscriptionOutput, AsrError> {
        if mono_16k.len() > self.max_audio_samples {
            return Err(AsrError::AudioIo(AudioIoError::DurationLimitExceeded {
                actual_samples: mono_16k.len(),
                max_samples: self.max_audio_samples,
                sample_rate: self.processor.sample_rate,
            }));
        }
        let language = validate_language(Some(&opts.language))?;
        let transcript_mode = validate_transcript_mode(
            Some(&opts.transcript_mode),
            &self.processor.default_transcript_mode,
        )?;
        if opts.max_tokens == 0 {
            return Err(AsrError::InvalidArg("max_tokens must be positive".into()));
        }
        if opts.word_timestamps && !self.supports_word_timestamps() {
            return Err(AsrError::UnsupportedCapability(
                "current ASR checkpoint does not contain word timestamp alignment heads".into(),
            ));
        }

        let started = Instant::now();
        let sr = f64::from(self.processor.sample_rate);
        let duration_secs = mono_16k.len() as f64 / sr;

        if mono_16k.is_empty() {
            return Ok(TranscriptionOutput {
                text: String::new(),
                language,
                transcript_mode,
                duration_secs: 0.0,
                elapsed_secs: 0.0,
                rtf: 0.0,
                audio_speedup: 0.0,
                prompt_tokens: 0,
                generation_tokens: 0,
                segments: Vec::new(),
                words: Vec::new(),
            });
        }

        let prompt = self.prompt_tokens(&language, &transcript_mode)?;
        let max_pos = self.config.decoder_config.max_position_embeddings;
        let budget = opts
            .max_tokens
            .min(max_pos.saturating_sub(prompt.len()))
            .max(1);
        let prompt_i32: Vec<i32> = prompt.iter().map(|&id| id as i32).collect();

        let chunks = plan_audio_chunks(
            mono_16k,
            self.processor.sample_rate,
            self.processor.max_audio_clip_secs,
            self.processor.overlap_chunk_secs,
            DEFAULT_ENERGY_WINDOW_SAMPLES,
        );
        let total_chunks = chunks.len();
        let encoder_dtype = self.encoder.input_dtype();
        let trace_pair = trace.map(|reg| (reg, &self.graph_nodes));

        let capture_layers_arr: [usize; 2];
        let capture_slice: &[usize] = if opts.word_timestamps {
            if let Some(heads) = &self.alignment_heads {
                capture_layers_arr = heads.capture_layers();
                &capture_layers_arr
            } else {
                &[]
            }
        } else {
            &[]
        };

        let mut segments_slots: Vec<Option<TranscriptSegment>> = vec![None; total_chunks];
        let mut total_generated_tokens = 0usize;
        let mut processed_chunks = 0usize;

        if total_chunks == 1 {
            let (start_sample, end_sample) = chunks[0];
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err(AsrError::Cancelled);
            }
            if let Some(cb) = progress_cb {
                cb(0, 1);
            }

            // Scope all chunk MLX buffers so they are dropped before `safe_clear_cache()`.
            {
                let chunk = &mono_16k[start_sample..end_sample];
                if let Some((features_f32, seq_len)) = self.mel_frontend.extract(chunk)? {
                    if let Some((reg, nodes)) = trace_pair {
                        reg.inc_node(nodes.mel_frontend);
                    }
                    processed_chunks += 1;

                    let features = if encoder_dtype == Dtype::Float32 {
                        features_f32.clone()
                    } else {
                        features_f32.astype(encoder_dtype)?
                    };

                    let enc_out = self.encoder.forward(
                        &features,
                        &[seq_len as i32],
                        capture_slice,
                        trace_pair,
                    )?;

                    let (memory, mut cache) = self
                        .decoder
                        .project_and_cache_cross_kv(&enc_out.hidden, trace_pair)?;

                    // Materialize precomputed Cross-KV caches once so the decode loop never
                    // re-evaluates the 48-layer Conformer graph.
                    {
                        let mut to_eval: Vec<&MlxArray> =
                            Vec::with_capacity(1 + cache.layers.len() * 2);
                        to_eval.push(&memory);
                        cache.collect_cross_kv_eval_arrays(&mut to_eval);
                        eval(&to_eval)?;
                    }

                    let chunk_tokens = greedy_decode_single(
                        &self.decoder,
                        &memory,
                        enc_out.attn_mask.as_ref(),
                        &mut cache,
                        &prompt_i32,
                        self.config.eos_token_id,
                        budget,
                        DEFAULT_DECODE_SYNC_INTERVAL,
                        trace_pair,
                        cancel,
                    )?;

                    let text = self
                        .tokenizer
                        .decode(&chunk_tokens, true)
                        .map_err(|e| {
                            AsrError::Tokenizer(format!("decoder output decode failed: {e}"))
                        })?
                        .trim()
                        .to_string();

                    let seg_start = start_sample as f64 / sr;
                    let seg_end = end_sample as f64 / sr;
                    let seg_words = if opts.word_timestamps {
                        self.align_chunk_sparse(
                            &text,
                            &language,
                            &enc_out.captured_states,
                            &features_f32,
                            seq_len,
                            seg_start,
                            trace_pair,
                        )?
                    } else {
                        Vec::new()
                    };

                    total_generated_tokens += chunk_tokens.len();
                    segments_slots[0] = Some(TranscriptSegment {
                        id: 0,
                        start: seg_start,
                        end: seg_end,
                        text,
                        words: seg_words,
                    });
                }
            }
            safe_clear_cache()?;
        } else {
            // Multi-chunk long-audio path:
            // Sort chunks by sample length descending so chunks in the same decode batch have
            // similar durations (minimal encoder padding + synchronized EOS finish).
            let mut order: Vec<(usize, usize, usize)> = chunks
                .into_iter()
                .enumerate()
                .map(|(orig_idx, (s, e))| (orig_idx, s, e))
                .collect();
            order.sort_by(|a, b| (b.2 - b.1).cmp(&(a.2 - a.1)).then_with(|| a.0.cmp(&b.0)));

            let batch_size = resolve_decode_batch_size(
                total_chunks,
                opts.word_timestamps,
                ASR_RUNTIME_WORKSPACE_BYTES,
            );
            let batch_ranges: Vec<&[(usize, usize, usize)]> = order.chunks(batch_size).collect();
            let mut prefetched_mel: Option<Vec<CpuPrefetchedMel>> = None;
            let mut completed_chunks = 0usize;

            for (batch_idx, batch_items) in batch_ranges.iter().enumerate() {
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    return Err(AsrError::Cancelled);
                }
                if let Some(cb) = progress_cb {
                    cb(completed_chunks, total_chunks);
                }

                let cur_prefetched = prefetched_mel.take();
                let next_batch_items = batch_ranges.get(batch_idx + 1).copied();

                // Overlap CPU Mel extraction for `batch_idx + 1` with GPU encode + batched decode
                // of `batch_idx` using a scoped worker thread (strictly CPU-only; never touches MLX).
                let next_prefetched = std::thread::scope(|scope| -> Result<Option<Vec<CpuPrefetchedMel>>, AsrError> {
                    let bg_handle = next_batch_items.map(|next_items| {
                        let extractor = Arc::clone(&self.cpu_mel_extractor);
                        scope.spawn(move || -> Vec<CpuPrefetchedMel> {
                            let mut out = Vec::with_capacity(next_items.len());
                            for &(orig_idx, s, e) in next_items {
                                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                                    break;
                                }
                                let (mel_data, seq_len, n_mels) =
                                    extractor.extract(&mono_16k[s..e]);
                                out.push(CpuPrefetchedMel {
                                    orig_idx,
                                    start_sample: s,
                                    end_sample: e,
                                    mel_data,
                                    seq_len,
                                    n_mels,
                                });
                            }
                            out
                        })
                    });

                    // Run current batch strictly on the MLX GPU thread inside an inner scope so
                    // all batch MLX arrays drop before `safe_clear_cache()`.
                    let batch_res: Result<(), AsrError> = (|| {
                        let mut encoded_slots: Vec<EncodedChunkSlot> =
                            Vec::with_capacity(batch_items.len());

                        // 1. Encode each chunk in this batch at B=1 (zero encoder padding overhead,
                        //    bit-identical encoder & L8/L24 states) and async-overlap across chunks.
                        if let Some(cpu_mels) = cur_prefetched {
                            for item in cpu_mels {
                                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                                    return Err(AsrError::Cancelled);
                                }
                                if item.seq_len == 0 {
                                    continue;
                                }
                                if let Some((reg, nodes)) = trace_pair {
                                    reg.inc_node(nodes.mel_frontend);
                                }
                                processed_chunks += 1;
                                let features_f32 = MlxArray::from_slice_f32(
                                    &item.mel_data,
                                    &[1, item.seq_len as i32, item.n_mels as i32],
                                )?;
                                let slot = self.encode_single_chunk_for_batch(
                                    item.orig_idx,
                                    item.start_sample,
                                    item.end_sample,
                                    features_f32,
                                    item.seq_len,
                                    encoder_dtype,
                                    capture_slice,
                                    opts.word_timestamps,
                                    trace_pair,
                                )?;
                                encoded_slots.push(slot);
                            }
                        } else {
                            for &(orig_idx, s, e) in *batch_items {
                                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                                    return Err(AsrError::Cancelled);
                                }
                                let Some((features_f32, seq_len)) =
                                    self.mel_frontend.extract(&mono_16k[s..e])?
                                else {
                                    continue;
                                };
                                if let Some((reg, nodes)) = trace_pair {
                                    reg.inc_node(nodes.mel_frontend);
                                }
                                processed_chunks += 1;
                                let slot = self.encode_single_chunk_for_batch(
                                    orig_idx,
                                    s,
                                    e,
                                    features_f32,
                                    seq_len,
                                    encoder_dtype,
                                    capture_slice,
                                    opts.word_timestamps,
                                    trace_pair,
                                )?;
                                encoded_slots.push(slot);
                            }
                        }

                        if encoded_slots.is_empty() {
                            return Ok(());
                        }

                        // 2. Right-pad encoder memories to `max_t_enc`, build cross-attention mask,
                        //    precompute batched Cross-KV once, and run Batched Decoder (`BatchKvCache`).
                        let (batch_memory, batch_enc_mask) =
                            Self::stack_padded_memories(&encoded_slots)?;
                        let mut batch_cache = self
                            .decoder
                            .cache_cross_kv_from_memory_batch(&batch_memory)?;
                        {
                            let mut to_eval: Vec<&MlxArray> =
                                Vec::with_capacity(1 + batch_cache.layers.len() * 2);
                            to_eval.push(&batch_memory);
                            batch_cache.collect_cross_kv_eval_arrays(&mut to_eval);
                            eval(&to_eval)?;
                        }

                        let batch_token_seqs = greedy_decode_batch(
                            &self.decoder,
                            &batch_memory,
                            batch_enc_mask.as_ref(),
                            &mut batch_cache,
                            &prompt_i32,
                            self.config.eos_token_id,
                            budget,
                            DEFAULT_DECODE_SYNC_INTERVAL,
                            trace_pair,
                            cancel,
                        )?;

                        // Drop decoder caches early before optional alignment head execution.
                        drop(batch_cache);
                        drop(batch_memory);
                        drop(batch_enc_mask);

                        // 3. Detokenize & run optional sparse L8/L24 alignment per chunk, placing
                        //    each segment back at its original chronological `orig_idx`.
                        for (slot, chunk_tokens) in encoded_slots.into_iter().zip(batch_token_seqs)
                        {
                            let text = self
                                .tokenizer
                                .decode(&chunk_tokens, true)
                                .map_err(|e| {
                                    AsrError::Tokenizer(format!(
                                        "decoder output decode failed: {e}"
                                    ))
                                })?
                                .trim()
                                .to_string();

                            let seg_start = slot.start_sample as f64 / sr;
                            let seg_end = slot.end_sample as f64 / sr;
                            let seg_words = if opts.word_timestamps
                                && let Some(ref f32_mel) = slot.features_f32
                            {
                                self.align_chunk_sparse(
                                    &text,
                                    &language,
                                    &slot.captured_states,
                                    f32_mel,
                                    slot.seq_len,
                                    seg_start,
                                    trace_pair,
                                )?
                            } else {
                                Vec::new()
                            };

                            total_generated_tokens += chunk_tokens.len();
                            segments_slots[slot.orig_idx] = Some(TranscriptSegment {
                                id: slot.orig_idx,
                                start: seg_start,
                                end: seg_end,
                                text,
                                words: seg_words,
                            });
                        }

                        Ok(())
                    })();

                    let next_mels = match bg_handle {
                        Some(handle) => handle.join().ok(),
                        None => None,
                    };
                    batch_res?;
                    Ok(next_mels)
                })?;

                prefetched_mel = next_prefetched;
                completed_chunks += batch_items.len();
                // Release peak Metal buffer cache after every decode batch to prevent
                // variable-length buffer fragmentation across 50+ chunks in 30-min audio.
                safe_clear_cache()?;
            }
        }

        let mut segments = Vec::with_capacity(processed_chunks);
        let mut all_words = Vec::new();
        for seg in segments_slots.into_iter().flatten() {
            all_words.extend(seg.words.iter().cloned());
            segments.push(seg);
        }

        if let Some(cb) = progress_cb {
            cb(total_chunks, total_chunks);
        }

        let elapsed_secs = started.elapsed().as_secs_f64();
        let rtf = if duration_secs > 0.0 {
            elapsed_secs / duration_secs
        } else {
            0.0
        };
        let audio_speedup = if elapsed_secs > 0.0 && duration_secs > 0.0 {
            duration_secs / elapsed_secs
        } else {
            0.0
        };
        let full_text = join_segment_texts(&segments, &language);

        Ok(TranscriptionOutput {
            text: full_text,
            language,
            transcript_mode,
            duration_secs,
            elapsed_secs,
            rtf,
            audio_speedup,
            prompt_tokens: prompt.len() * processed_chunks,
            generation_tokens: total_generated_tokens,
            segments,
            words: all_words,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_single_chunk_for_batch(
        &self,
        orig_idx: usize,
        start_sample: usize,
        end_sample: usize,
        features_f32: MlxArray,
        seq_len: usize,
        encoder_dtype: Dtype,
        capture_slice: &[usize],
        keep_for_alignment: bool,
        trace_pair: Option<(&TraceRegistry, &AsrGraphNodes)>,
    ) -> Result<EncodedChunkSlot, AsrError> {
        let features = if encoder_dtype == Dtype::Float32 {
            features_f32.clone()
        } else {
            features_f32.astype(encoder_dtype)?
        };
        let enc_out =
            self.encoder
                .forward(&features, &[seq_len as i32], capture_slice, trace_pair)?;
        if let Some((reg, nodes)) = trace_pair {
            reg.inc_node(nodes.encoder_proj);
        }
        let memory = self.decoder.proj.forward(&enc_out.hidden)?;
        let enc_len = memory.dim(1);

        // Asynchronously materialize this chunk's memory (and captured states if aligning)
        // so the GPU executes this chunk while CPU queues the next chunk in the batch.
        {
            let mut to_async: Vec<&MlxArray> =
                Vec::with_capacity(1 + enc_out.captured_states.len());
            to_async.push(&memory);
            for st in enc_out.captured_states.values() {
                to_async.push(st);
            }
            async_eval(&to_async)?;
        }

        Ok(EncodedChunkSlot {
            orig_idx,
            start_sample,
            end_sample,
            seq_len,
            enc_len,
            memory,
            features_f32: if keep_for_alignment {
                Some(features_f32)
            } else {
                None
            },
            captured_states: enc_out.captured_states,
        })
    }

    /// Right-pads individual `[1, T_i, hidden]` projected encoder memories to `[B, max_T, hidden]`
    /// and returns an optional `[B, 1, 1, max_T]` boolean cross-attention mask when lengths differ.
    fn stack_padded_memories(
        slots: &[EncodedChunkSlot],
    ) -> Result<(MlxArray, Option<MlxArray>), AsrError> {
        let b = slots.len();
        if b == 1 {
            return Ok((slots[0].memory.clone(), None));
        }
        let max_t = slots.iter().map(|s| s.enc_len).max().unwrap_or(0);
        let lengths: Vec<i32> = slots.iter().map(|s| s.enc_len).collect();
        let needs_mask = lengths.iter().any(|&l| l < max_t);
        let mem_dtype = slots[0].memory.dtype();
        let zero = MlxArray::from_f32(0.0).astype(mem_dtype)?;

        let mut padded: Vec<MlxArray> = Vec::with_capacity(b);
        for slot in slots {
            if slot.enc_len < max_t {
                let pad_right = max_t - slot.enc_len;
                padded.push(ops::pad(
                    &slot.memory,
                    &[1],
                    &[0],
                    &[pad_right],
                    &zero,
                    "constant",
                )?);
            } else {
                padded.push(slot.memory.clone());
            }
        }
        let refs: Vec<&MlxArray> = padded.iter().collect();
        let batch_memory = ops::concatenate(&refs, 0)?;
        let mask = if needs_mask {
            Some(build_valid_bool_mask(&lengths, max_t)?.reshape(&[b as i32, 1, 1, max_t])?)
        } else {
            None
        };
        Ok((batch_memory, mask))
    }
}
