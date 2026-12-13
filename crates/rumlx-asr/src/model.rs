//! End-to-end Cohere Transcribe 2.0 (`cohere_asr_v2`) inference model:
//! pure-Rust audio decode/resample/log-Mel frontend, quiet-boundary long-audio chunking,
//! 48-layer Conformer encoder, 8-layer GQA/MHA decoder with cached cross-KV, and optional
//! L8/L24 word-level alignment.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use rumlx_audio_io::{
    AudioIoError, compute_log_mel_spectrogram, decode_audio_bytes_mono_bounded_for_target,
    decode_audio_vec_mono_bounded_for_target, into_resampled_mono,
};
use rumlx_core::{ModelGraphSpec, TraceRegistry};
use rumlx_mlx::{Dtype, MlxArray, SafetensorsLoader, eval, ops};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::alignment::{
    AlignmentHeads, WordAligner, WordTimestamp, is_chinese_or_japanese_script,
};
use crate::config::{
    AsrError, AsrGraphNodes, CohereAsrConfig, DEFAULT_MAX_AUDIO_MONO_SAMPLES, ProcessorSettings,
    SUPPORTED_LANGUAGES, SUPPORTED_TRANSCRIPT_MODES, build_asr_graph_spec,
};
use crate::conformer::ConformerEncoder;
use crate::decoder::CohereDecoder;

/// Default quiet-boundary search window step in samples (`0.1s` at `16 kHz`).
pub const DEFAULT_ENERGY_WINDOW_SAMPLES: usize = 1600;

/// Options controlling a single ASR transcription request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscribeOptions {
    /// ISO language code (`"en"`, `"zh"`, ...) or `"auto"` (`"unklang"`).
    pub language: String,
    /// `"verbatim"` (preserves fillers/repetitions) or `"clean"`.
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
            transcript_mode: "clean".to_string(),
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
    let mode = validate_transcript_mode(Some(transcript_mode), "verbatim")?;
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
/// Rejects oversized audio during `symphonia` packet decoding before allocating unbounded buffers.
pub fn decode_and_resample_asr_audio(
    audio_bytes: &[u8],
    hint_ext: Option<&str>,
    target_sample_rate: u32,
    max_mono_samples: usize,
) -> Result<Vec<f32>, AsrError> {
    let (mono, source_sr) = decode_audio_bytes_mono_bounded_for_target(
        audio_bytes,
        hint_ext,
        target_sample_rate,
        max_mono_samples,
        max_mono_samples,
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
    let (mono, source_sr) = decode_audio_vec_mono_bounded_for_target(
        audio_bytes,
        hint_ext,
        target_sample_rate,
        max_mono_samples,
        max_mono_samples,
    )?;
    Ok(into_resampled_mono(mono, source_sr, target_sample_rate)?)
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
}

impl CohereAsrModel {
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

        let (graph_spec, graph_nodes) = build_asr_graph_spec(model_id, &config);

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
        })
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

    /// Transcribes a mono `f32` PCM waveform already at `processor.sample_rate` (`16 kHz`).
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
        let transcript_mode = validate_transcript_mode(Some(&opts.transcript_mode), "clean")?;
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
        let mel_cfg = self.processor.to_mel_config();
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

        let mut segments = Vec::with_capacity(total_chunks);
        let mut all_words = Vec::new();
        let mut total_generated_tokens = 0usize;
        let mut processed_chunks = 0usize;

        for (chunk_idx, (start_sample, end_sample)) in chunks.into_iter().enumerate() {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err(AsrError::Cancelled);
            }
            if let Some(cb) = progress_cb {
                cb(chunk_idx, total_chunks);
            }

            let chunk = &mono_16k[start_sample..end_sample];
            let (mel_data, seq_len, n_mels) = compute_log_mel_spectrogram(chunk, &mel_cfg);
            if seq_len == 0 {
                continue;
            }
            if let Some((reg, nodes)) = trace_pair {
                reg.inc_node(nodes.mel_frontend);
            }
            processed_chunks += 1;

            let features_f32 =
                MlxArray::from_slice_f32(&mel_data, &[1, seq_len as i32, n_mels as i32])?;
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

            // Shared 1280->1024 projection + one-shot precomputation & caching of all 8 layers' Cross-KV
            let (memory, mut cache) = self
                .decoder
                .project_and_cache_cross_kv(&enc_out.hidden, trace_pair)?;

            // Materialize precomputed Cross-KV caches once so the autoregressive loop
            // never re-evaluates the 48-layer encoder graph.
            {
                let mut to_eval: Vec<&MlxArray> = Vec::with_capacity(1 + cache.layers.len() * 2);
                to_eval.push(&memory);
                for lc in &cache.layers {
                    if let Some((k, v)) = &lc.cross_kv {
                        to_eval.push(k);
                        to_eval.push(v);
                    }
                }
                eval(&to_eval)?;
            }

            // Autoregressive greedy decoding
            let mut ids = MlxArray::from_slice_i32(&prompt_i32, &[1, prompt_i32.len() as i32])?;
            let mut chunk_tokens: Vec<u32> = Vec::new();

            for _ in 0..budget {
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    return Err(AsrError::Cancelled);
                }
                let logits = self.decoder.forward_logits(
                    &ids,
                    Some(&memory),
                    enc_out.attn_mask.as_ref(),
                    &mut cache,
                    trace_pair,
                )?;
                let seq_dim = logits.dim(1);
                let last_logits = logits
                    .slice_axis(1, seq_dim - 1, seq_dim)?
                    .squeeze_axis(1)?; // [1, vocab_size]
                let next_tok_arr = ops::argmax_axis(&last_logits, -1, true)?; // [1, 1]
                let token_id = next_tok_arr.item_u32()?;
                if token_id == self.config.eos_token_id {
                    break;
                }
                chunk_tokens.push(token_id);
                ids = next_tok_arr.astype(Dtype::Int32)?;
            }

            let text = self
                .tokenizer
                .decode(&chunk_tokens, true)
                .map_err(|e| AsrError::Tokenizer(format!("decoder output decode failed: {e}")))?
                .trim()
                .to_string();

            let seg_start = start_sample as f64 / sr;
            let seg_end = end_sample as f64 / sr;

            let mut seg_words = Vec::new();
            if opts.word_timestamps
                && !text.is_empty()
                && let (Some(heads), Some(aligner)) = (&self.alignment_heads, &self.aligner)
            {
                let (ctc_logits, boundary_logits) = heads.forward_chunk(
                    &enc_out.captured_states,
                    &features_f32,
                    seq_len,
                    trace_pair,
                )?;
                eval(&[&ctc_logits, &boundary_logits])?;

                let ctc_classes = ctc_logits.dim(2) as usize;
                let ctc_vec = ctc_logits.to_vec_f32()?;
                let bd_vec = boundary_logits.to_vec_f32()?;
                let align_lang = if language == "auto" && is_chinese_or_japanese_script(&text) {
                    "zh"
                } else {
                    language.as_str()
                };

                seg_words = aligner.align(
                    &self.tokenizer,
                    &text,
                    align_lang,
                    &ctc_vec,
                    ctc_classes,
                    &bd_vec,
                    seq_len,
                    seg_start,
                    &self.processor,
                )?;
                all_words.extend(seg_words.iter().cloned());
            }

            total_generated_tokens += chunk_tokens.len();
            segments.push(TranscriptSegment {
                id: chunk_idx,
                start: seg_start,
                end: seg_end,
                text,
                words: seg_words,
            });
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
}
