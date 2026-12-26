//! End-to-end Fish Audio Drama 3 TTS engine:
//! - Prompt construction (`reference-bracket-v1`) with full `speaker_tag` semantic closure
//! - Chunked prefill (`PREFILL_CHUNK = 256`) updating Backbone + 13-layer Codebook Tower
//!   using `KvCache::collect_eval_arrays` and ladder-growth pre-reserved KV buffers
//! - Joint deep-copy LRU=4 voice prefix cache (`VoicePrefixSnapshot`) without double deep-copy on miss
//! - Pipelined frame-level autoregressive decode with GPU/compiled RAS sampling,
//!   EOS trailing-click `<|semantic:0|>` suppression, and async DAC overlap
//! - 64-frame chunked causal native-NLC Fish S1 DAC streaming audio decode
//! - Zero-sync static `ModelGraphSpec` & post-eval MoE expert histograms

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use parking_lot::RwLock;
use rumlx_audio_io::{
    AudioIoError, decode_to_mono_resampled_bounded, raw_sample_cap_for_target,
};
use rumlx_core::{GraphEdge, GraphNode, ModelGraphSpec, TraceRegistry};
use rumlx_mlx::nn::{KvCache, Linear, MaybeQuantizedLinear, MoeLayer};
use rumlx_mlx::{
    Dtype, MlxArray, MlxError, SafetensorsLoader, async_eval, eval, ops, safe_clear_cache,
};
use tokenizers::Tokenizer;

use crate::backbone::{BackboneLayerCache, FishBackbone};
use crate::chunking::{
    CHUNK_BYTES, CHUNK_SPEAKERS, reference_transcript_for, split_text_for_speaker,
    validate_speaker_tag, validate_text, with_speaker_tag_for,
};
use crate::codec::{FISH_S1_DAC_FRAME_LENGTH, FISH_S1_DAC_SAMPLE_RATE, FishS1Dac};
use crate::config::{
    CODEBOOK_TOP_K, DECODE_FRAMES, DEFAULT_MAX_FRAMES, DEFAULT_TEMPERATURE, DEFAULT_TOP_K,
    DEFAULT_TOP_P, FishDrama3Config, MAX_REF_AUDIO_SAMPLES, PREFILL_CHUNK, RAS_WINDOW, TtsError,
    TtsRuntimeParams, VOICE_CACHE_SIZE,
};
use crate::sampling::{sample_main_token_ras, sample_top_k_top_p};
use crate::tower::CodebookTower;
use crate::voice_cache::{
    CachedVoice, VoicePrefixCache, VoicePrefixSnapshot, compute_voice_cache_key,
};

/// Interval (in generated frames) between periodic `safe_clear_cache()` calls during long synthesis.
const DECODE_CACHE_CLEAR_INTERVAL: usize = 256;

/// Reference audio/transcript pair provided for voice cloning.
#[derive(Debug, Clone)]
pub struct ReferenceAudioInput {
    pub audio_bytes: Vec<u8>,
    pub hint_ext: Option<String>,
    pub ref_text: String,
}

/// Validates `speaker_tag` (defaulting to `<|speaker:0|>`) and computes the deterministic
/// voice-cache key once so HTTP routing and backend synthesis share one validation & hash path.
pub fn resolve_voice_cache_key(
    references: &[ReferenceAudioInput],
    speaker_tag: Option<&str>,
) -> Result<(String, String), TtsError> {
    let canonical_speaker = validate_speaker_tag(speaker_tag)?;
    let key_refs: Vec<(&[u8], &str)> = references
        .iter()
        .map(|r| (r.audio_bytes.as_slice(), r.ref_text.as_str()))
        .collect();
    let cache_key = compute_voice_cache_key(&key_refs, &canonical_speaker);
    Ok((canonical_speaker, cache_key))
}

/// Decodes and resamples all reference audio clips to `target_sample_rate` mono while enforcing
/// the hard combined sample ceiling `max_total_samples` (`<= MAX_REF_AUDIO_SAMPLES`) during decode.
pub fn decode_reference_audio_bounded(
    references: &[ReferenceAudioInput],
    target_sample_rate: u32,
    max_total_samples: usize,
) -> Result<Vec<Vec<f32>>, AudioIoError> {
    let max_total = max_total_samples.min(MAX_REF_AUDIO_SAMPLES);
    let max_raw_cap = raw_sample_cap_for_target(max_total);
    let mut out = Vec::with_capacity(references.len());
    let mut total_samples = 0usize;
    let mut remaining = max_total;

    for r in references {
        if remaining == 0 {
            return Err(AudioIoError::DurationLimitExceeded {
                actual_samples: total_samples.saturating_add(1),
                max_samples: max_total,
                sample_rate: target_sample_rate,
            });
        }
        let mono = decode_to_mono_resampled_bounded(
            &r.audio_bytes,
            r.hint_ext.as_deref(),
            target_sample_rate,
            remaining,
            max_raw_cap,
        )
        .map_err(|err| match err {
            AudioIoError::DurationLimitExceeded {
                actual_samples,
                sample_rate,
                ..
            } => AudioIoError::DurationLimitExceeded {
                actual_samples: total_samples.saturating_add(actual_samples),
                max_samples: max_total,
                sample_rate,
            },
            other => other,
        })?;
        if mono.is_empty() {
            return Err(AudioIoError::EmptyInput);
        }
        if mono.len() > remaining {
            return Err(AudioIoError::DurationLimitExceeded {
                actual_samples: total_samples.saturating_add(mono.len()),
                max_samples: max_total,
                sample_rate: target_sample_rate,
            });
        }
        total_samples = total_samples.saturating_add(mono.len());
        remaining = remaining.saturating_sub(mono.len());
        out.push(mono);
    }

    Ok(out)
}

/// Parameters controlling a single TTS synthesis call.
#[derive(Debug, Clone)]
pub struct SynthesisOptions {
    pub text: String,
    pub references: Vec<ReferenceAudioInput>,
    pub speaker_tag: Option<String>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<usize>,
    pub max_frames: usize,
    pub decode_frames: usize,
    pub stream: bool,
    pub streaming_interval: f32,
    pub first_chunk_frames: Option<usize>,
}

impl Default for SynthesisOptions {
    fn default() -> Self {
        Self {
            text: String::new(),
            references: Vec::new(),
            speaker_tag: None,
            temperature: DEFAULT_TEMPERATURE,
            top_p: DEFAULT_TOP_P,
            top_k: DEFAULT_TOP_K,
            max_frames: DEFAULT_MAX_FRAMES,
            decode_frames: DECODE_FRAMES,
            stream: false,
            streaming_interval: 0.32,
            first_chunk_frames: None,
        }
    }
}

/// Summary metrics emitted when synthesis finishes.
#[derive(Debug, Clone)]
pub struct SynthesisStats {
    pub sample_rate: u32,
    pub total_frames: usize,
    pub total_samples: usize,
    pub audio_secs: f64,
    pub elapsed_secs: f64,
    pub rtf: f64,
    pub audio_speedup: f64,
}

/// Static graph specification plus O(1) node ID table for zero-overhead CPU tracing.
#[derive(Debug, Clone)]
pub struct TtsGraphLayout {
    pub spec: ModelGraphSpec,
    pub tokenizer_node: usize,
    pub backbone_nodes: Vec<usize>,
    pub tower_nodes: Vec<usize>,
    pub dac_node: usize,
}

/// Builds the static `ModelGraphSpec` for Fish Audio Drama 3:
/// `Text Tokenizer -> Qwen3.5-MoE Backbone (40 layers w/ expert counts) -> 13-Layer Codebook Tower -> Fish S1 DAC`.
pub fn build_fish_drama3_graph(model_id: &str, cfg: &FishDrama3Config) -> TtsGraphLayout {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();

    let tokenizer_node = 0usize;
    nodes.push(GraphNode {
        id: tokenizer_node,
        label: "Text Tokenizer".to_string(),
        stage: "tokenizer".to_string(),
        layer_idx: None,
        layer_type: "tokenizer".to_string(),
        num_experts: None,
        top_k: None,
    });

    let mut prev_id = tokenizer_node;
    let mut backbone_nodes = Vec::with_capacity(cfg.text_config.num_hidden_layers);
    for i in 0..cfg.text_config.num_hidden_layers {
        let id = nodes.len();
        let is_linear = cfg.text_config.is_linear_layer(i);
        let (kind_label, layer_type) = if is_linear {
            ("DeltaNet+MoE", "gated_deltanet_moe")
        } else {
            ("FullAttn+MoE", "full_attention_moe")
        };
        nodes.push(GraphNode {
            id,
            label: format!("Backbone L{i} ({kind_label})"),
            stage: "backbone".to_string(),
            layer_idx: Some(i),
            layer_type: layer_type.to_string(),
            num_experts: Some(cfg.text_config.num_experts as usize),
            top_k: Some(cfg.text_config.num_experts_per_tok as usize),
        });
        edges.push(GraphEdge {
            from: prev_id,
            to: id,
            label: None,
        });
        backbone_nodes.push(id);
        prev_id = id;
    }

    let n_shared = cfg.audio_decoder_config.shared_enrichment_layers;
    let n_tower = cfg.audio_decoder_config.total_layers();
    let mut tower_nodes = Vec::with_capacity(n_tower);
    for j in 0..n_tower {
        let id = nodes.len();
        let (label, layer_type) = if j < n_shared {
            (format!("Tower Shared {j}"), "tower_shared_enrichment")
        } else {
            (
                format!("Tower Residual {}", j - n_shared),
                "tower_residual",
            )
        };
        nodes.push(GraphNode {
            id,
            label,
            stage: "tower".to_string(),
            layer_idx: Some(j),
            layer_type: layer_type.to_string(),
            num_experts: None,
            top_k: None,
        });
        edges.push(GraphEdge {
            from: prev_id,
            to: id,
            label: None,
        });
        tower_nodes.push(id);
        prev_id = id;
    }

    let dac_node = nodes.len();
    nodes.push(GraphNode {
        id: dac_node,
        label: "Fish S1 Causal DAC (64-frame)".to_string(),
        stage: "codec".to_string(),
        layer_idx: None,
        layer_type: "causal_dac".to_string(),
        num_experts: None,
        top_k: None,
    });
    edges.push(GraphEdge {
        from: prev_id,
        to: dac_node,
        label: Some("codes[10]".to_string()),
    });

    let spec = ModelGraphSpec {
        model_id: model_id.to_string(),
        arch: "fish_drama3".to_string(),
        nodes,
        edges,
    };

    TtsGraphLayout {
        spec,
        tokenizer_node,
        backbone_nodes,
        tower_nodes,
        dac_node,
    }
}

/// Tokenizer abstraction supporting HuggingFace `tokenizer.json` and deterministic synthetic tests.
pub enum PromptTokenizer {
    Hf(Box<Tokenizer>),
    /// Deterministic ASCII/byte tokenizer for synthetic unit tests (IDs in `10..semantic_begin`).
    Synthetic { max_text_id: i32 },
}

impl PromptTokenizer {
    fn encode_segment(&self, text: &str) -> Result<Vec<i32>, TtsError> {
        match self {
            Self::Hf(tok) => {
                let enc = tok
                    .encode(text, true)
                    .map_err(|e| TtsError::Tokenizer(e.to_string()))?;
                Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
            }
            Self::Synthetic { max_text_id } => {
                let span = (*max_text_id - 10).max(1);
                let mut ids: Vec<i32> = text
                    .as_bytes()
                    .iter()
                    .map(|&b| 10 + ((b as i32) % span))
                    .collect();
                if ids.is_empty() {
                    ids.push(10);
                }
                Ok(ids)
            }
        }
    }
}

enum PromptSegment<'a> {
    Text(String),
    Audio(&'a MlxArray),
}

struct PendingStep {
    frame: MlxArray,
    hidden: MlxArray,
    history: MlxArray,
    main: MlxArray,
    expert_indices: Vec<(usize, MlxArray)>,
}

/// Full Fish Audio Drama 3 TTS engine holding Backbone, Semantic Head, 13-layer Tower,
/// Fish S1 Causal DAC codec, Tokenizer, and bounded LRU=4 joint voice prefix cache.
pub struct FishDrama3Model {
    pub config: FishDrama3Config,
    pub backbone: FishBackbone,
    pub semantic_head: MaybeQuantizedLinear,
    pub tower: CodebookTower,
    pub candidate_ids: MlxArray,
    pub tokenizer: PromptTokenizer,
    pub codec: Option<FishS1Dac>,
    voice_cache: VoicePrefixCache,
    cached_voice_keys: Arc<RwLock<HashSet<String>>>,
    pub graph_layout: TtsGraphLayout,
    pub admitted_decode_frames: usize,
    pub admitted_max_frames: usize,
    pub max_ref_audio_samples: usize,
}

impl FishDrama3Model {
    /// Loads a full Fish Audio Drama 3 checkpoint (`config.json`, `model-*.safetensors`,
    /// `codec.safetensors`, `tokenizer.json`) from `model_dir`.
    pub fn load_from_dir(
        model_id: &str,
        model_dir: &Path,
        runtime_params: &TtsRuntimeParams,
    ) -> Result<Self, TtsError> {
        let config = FishDrama3Config::from_dir(model_dir)?;

        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| TtsError::Tokenizer(format!("failed to load {}: {e}", tok_path.display())))?;

        // Verify tokenizer special token alignment (matches drama3.py:188-194)
        let last_code = config.audio_decoder_config.vocab_size - 1;
        let checks = [
            ("<|semantic:0|>".to_string(), config.semantic_start_token_id),
            (
                format!("<|semantic:{last_code}|>"),
                config.semantic_end_token_id,
            ),
            ("<|im_end|>".to_string(), config.eos_token_id),
        ];
        for (tok_str, expected) in checks {
            let actual = tokenizer.token_to_id(&tok_str).map(|id| id as i32);
            if actual != Some(expected) {
                return Err(TtsError::InvalidConfig(format!(
                    "tokenizer and config disagree on {tok_str}: got {actual:?}, expected {expected}"
                )));
            }
        }

        let loader = SafetensorsLoader::open(model_dir)?;
        let backbone = FishBackbone::load(config.text_config.clone(), &loader)?;
        let semantic_head = loader.load_linear("semantic_head")?;
        let tower = CodebookTower::load(
            config.audio_decoder_config.clone(),
            config.semantic_start_token_id,
            config.semantic_end_token_id,
            &loader,
        )?;
        // Reuse already-mapped `codec.safetensors` when present in `loader` (no index.json),
        // avoiding opening and mapping the 1.46 GiB codec shard twice.
        let codec = if loader.contains("quantizer.semantic_quantizer.quantizers.0.codebook.weight") {
            FishS1Dac::load(&loader)?
        } else {
            FishS1Dac::load_from_dir(model_dir)?
        };
        loader.advise_dontneed();
        drop(loader);

        let candidate_ids = Self::build_candidate_ids(&config)?;
        candidate_ids.eval()?;

        let graph_layout = build_fish_drama3_graph(model_id, &config);
        let voice_cache = VoicePrefixCache::new(runtime_params.voice_cache_size);

        Ok(Self {
            config,
            backbone,
            semantic_head,
            tower,
            candidate_ids,
            tokenizer: PromptTokenizer::Hf(Box::new(tokenizer)),
            codec: Some(codec),
            voice_cache,
            cached_voice_keys: Arc::new(RwLock::new(HashSet::new())),
            graph_layout,
            admitted_decode_frames: runtime_params.decode_frames.max(1),
            admitted_max_frames: runtime_params.max_frames.max(1),
            max_ref_audio_samples: runtime_params
                .max_ref_audio_samples
                .clamp(1, MAX_REF_AUDIO_SAMPLES),
        })
    }

    /// Builds a compact synthetic Fish Drama 3 model (with real 13-layer Tower and hybrid
    /// DeltaNet+FullAttn MoE backbone) for fast unit testing without disk checkpoints.
    pub fn new_synthetic(model_id: &str, config: FishDrama3Config) -> Result<Self, TtsError> {
        config.validate()?;
        let backbone = FishBackbone::new_synthetic(config.text_config.clone())?;
        let band = config.semantic_band_size();
        let semantic_head = MaybeQuantizedLinear::Dense(Linear::new(
            config.text_config.hidden_size,
            band + 1,
            false,
        )?);
        let tower = CodebookTower::new_synthetic(
            config.audio_decoder_config.clone(),
            config.semantic_start_token_id,
            config.semantic_end_token_id,
        )?;
        let candidate_ids = Self::build_candidate_ids(&config)?;
        candidate_ids.eval()?;
        let graph_layout = build_fish_drama3_graph(model_id, &config);

        Ok(Self {
            tokenizer: PromptTokenizer::Synthetic {
                max_text_id: config.semantic_start_token_id - 1,
            },
            config,
            backbone,
            semantic_head,
            tower,
            candidate_ids,
            codec: None,
            voice_cache: VoicePrefixCache::new(VOICE_CACHE_SIZE),
            cached_voice_keys: Arc::new(RwLock::new(HashSet::new())),
            graph_layout,
            admitted_decode_frames: DECODE_FRAMES,
            admitted_max_frames: DEFAULT_MAX_FRAMES,
            max_ref_audio_samples: MAX_REF_AUDIO_SAMPLES,
        })
    }

    pub fn with_admitted_limits(
        mut self,
        admitted_decode_frames: usize,
        admitted_max_frames: usize,
    ) -> Self {
        self.admitted_decode_frames = admitted_decode_frames.max(1);
        self.admitted_max_frames = admitted_max_frames.max(1);
        self
    }

    pub fn with_max_ref_audio_samples(mut self, max_ref_audio_samples: usize) -> Self {
        self.max_ref_audio_samples = max_ref_audio_samples.clamp(1, MAX_REF_AUDIO_SAMPLES);
        self
    }

    /// Returns read-only access to the voice prefix cache (preventing callers from mutating
    /// membership without updating `cached_voice_keys`).
    pub fn voice_cache(&self) -> &VoicePrefixCache {
        &self.voice_cache
    }

    /// Looks up a cached voice entry (promoting it to MRU and updating hit/miss stats).
    pub fn get_cached_voice_mut(&mut self, key: &str) -> Option<&mut CachedVoice> {
        self.voice_cache.get_mut(key)
    }

    /// Returns the shared contention-free index of keys currently present in `voice_cache`.
    pub fn cached_voice_keys_index(&self) -> Arc<RwLock<HashSet<String>>> {
        Arc::clone(&self.cached_voice_keys)
    }

    /// Inserts or updates a cached voice entry in `voice_cache` and keeps the contention-free
    /// key index synchronized (including LRU eviction and same-key updates).
    pub fn put_cached_voice(
        &mut self,
        key: String,
        voice: CachedVoice,
    ) -> Option<(String, CachedVoice)> {
        let evicted = self.voice_cache.put(key.clone(), voice);
        let mut index = self.cached_voice_keys.write();
        if let Some((ref evicted_key, _)) = evicted {
            index.remove(evicted_key);
        }
        index.insert(key);
        evicted
    }

    /// Clears `voice_cache` and its contention-free key index together.
    pub fn clear_voice_cache(&mut self) {
        self.voice_cache.clear();
        self.cached_voice_keys.write().clear();
    }

    fn build_candidate_ids(config: &FishDrama3Config) -> Result<MlxArray, MlxError> {
        let mut ids: Vec<i32> =
            (config.semantic_start_token_id..=config.semantic_end_token_id).collect();
        ids.push(config.eos_token_id);
        let len = ids.len() as i32;
        MlxArray::from_slice_i32(&ids, &[len])
    }

    pub fn sample_rate(&self) -> u32 {
        self.codec
            .as_ref()
            .map(|c| c.sample_rate)
            .unwrap_or(FISH_S1_DAC_SAMPLE_RATE)
    }

    pub fn frame_length(&self) -> usize {
        self.codec
            .as_ref()
            .map(|c| c.frame_length)
            .unwrap_or(FISH_S1_DAC_FRAME_LENGTH)
    }

    pub fn graph_spec(&self) -> &ModelGraphSpec {
        &self.graph_layout.spec
    }

    fn check_codes(&self, codes: &MlxArray, location: &str) -> Result<(), TtsError> {
        let shape = codes.shape();
        let expected_cb = self.config.audio_decoder_config.num_codebooks as i32;
        if shape.len() != 2 || shape[0] != expected_cb {
            return Err(TtsError::InvalidRequest(format!(
                "{location}: codes must be [{expected_cb}, frames]; got {shape:?}"
            )));
        }
        if shape[1] == 0 {
            return Err(TtsError::InvalidRequest(format!(
                "{location}: codes are empty"
            )));
        }
        Ok(())
    }

    /// Builds the `reference-bracket-v1` prompt frame matrix `[T, 1 + num_codebooks]` (Int32)
    /// and returns `(frames, system_rows)`, defaulting untagged segments to `<|speaker:0|>`.
    pub fn build_frames(
        &self,
        references: &[(String, MlxArray)],
        history: &[(String, MlxArray)],
        target: &str,
        trace: Option<&TraceRegistry>,
    ) -> Result<(MlxArray, usize), TtsError> {
        self.build_frames_with_speaker(references, history, target, None, trace)
    }

    /// Builds the `reference-bracket-v1` prompt frame matrix `[T, 1 + num_codebooks]` (Int32)
    /// with explicit default `speaker_tag` propagation across references, history, and target
    /// (preserving any inline `<|speaker:N|>` tags already present in multi-speaker prompts).
    pub fn build_frames_with_speaker(
        &self,
        references: &[(String, MlxArray)],
        history: &[(String, MlxArray)],
        target: &str,
        speaker_tag: Option<&str>,
        trace: Option<&TraceRegistry>,
    ) -> Result<(MlxArray, usize), TtsError> {
        validate_text(target, "text")?;
        let default_speaker = validate_speaker_tag(speaker_tag)?;
        if let Some(t) = trace {
            t.inc_node(self.graph_layout.tokenizer_node);
        }

        let mut segments: Vec<PromptSegment<'_>> =
            vec![PromptSegment::Text("<|im_start|>system\n".to_string())];
        if !references.is_empty() {
            segments.push(PromptSegment::Text(
                "convert the provided text to speech reference to the following:".to_string(),
            ));
            for (idx, (transcript, codes)) in references.iter().enumerate() {
                let loc = format!("reference {}", idx + 1);
                validate_text(transcript, &loc)?;
                self.check_codes(codes, &loc)?;
                segments.push(PromptSegment::Text(format!(
                    "\n\n[Reference {}]\nText: {}\nSpeech: ",
                    idx + 1,
                    reference_transcript_for(transcript, &default_speaker)
                )));
                segments.push(PromptSegment::Audio(codes));
            }
        } else {
            segments.push(PromptSegment::Text(
                "convert the provided text to speech".to_string(),
            ));
        }
        segments.push(PromptSegment::Text("<|im_end|>\n".to_string()));
        let system_segments = segments.len();

        for (idx, (turn_text, codes)) in history.iter().enumerate() {
            let loc = format!("history {}", idx + 1);
            validate_text(turn_text, &loc)?;
            self.check_codes(codes, &loc)?;
            segments.push(PromptSegment::Text("<|im_start|>user\n".to_string()));
            segments.push(PromptSegment::Text(with_speaker_tag_for(
                turn_text,
                &default_speaker,
            )));
            segments.push(PromptSegment::Text("<|im_end|>\n".to_string()));
            segments.push(PromptSegment::Text(
                "<|im_start|>assistant\n<|voice|>".to_string(),
            ));
            segments.push(PromptSegment::Audio(codes));
            segments.push(PromptSegment::Text("<|im_end|>\n".to_string()));
        }

        segments.push(PromptSegment::Text("<|im_start|>user\n".to_string()));
        segments.push(PromptSegment::Text(with_speaker_tag_for(
            target,
            &default_speaker,
        )));
        segments.push(PromptSegment::Text("<|im_end|>\n".to_string()));
        segments.push(PromptSegment::Text(
            "<|im_start|>assistant\n<|voice|>".to_string(),
        ));

        let num_cb = self.config.audio_decoder_config.num_codebooks;
        let width = 1 + num_cb;
        let mut flat_rows: Vec<i32> = Vec::new();
        let mut total_rows = 0usize;
        let mut system_rows = 0usize;

        for (seg_idx, seg) in segments.into_iter().enumerate() {
            let added_rows = match seg {
                PromptSegment::Text(s) => {
                    let ids = self.tokenizer.encode_segment(&s)?;
                    let n = ids.len();
                    flat_rows.reserve(n * width);
                    for id in ids {
                        flat_rows.push(id);
                        flat_rows.resize(flat_rows.len() + num_cb, 0);
                    }
                    n
                }
                PromptSegment::Audio(codes) => {
                    let t_len = codes.dim(1) as usize;
                    let codes_i32 = codes.to_vec_i32()?; // [num_cb, t_len] row-major
                    flat_rows.reserve(t_len * width);
                    for t in 0..t_len {
                        let c0 = codes_i32[t];
                        flat_rows.push(c0 + self.config.semantic_start_token_id);
                        for cb in 0..num_cb {
                            flat_rows.push(codes_i32[cb * t_len + t]);
                        }
                    }
                    t_len
                }
            };
            total_rows += added_rows;
            if seg_idx < system_segments {
                system_rows += added_rows;
            }
        }

        let frames = MlxArray::from_slice_i32(&flat_rows, &[total_rows as i32, width as i32])?;
        Ok((frames, system_rows))
    }

    /// Computes backbone input embeddings from frame rows `[B, L, 1 + num_codebooks]`.
    pub fn embed_frames(&self, frames: &MlxArray) -> Result<MlxArray, MlxError> {
        let main_tokens = frames.slice_axis(-1, 0, 1)?.squeeze_axis(-1)?;
        let text_emb = self.backbone.embed_tokens.forward(&main_tokens)?;
        self.tower.embed_backbone(frames, &text_emb)
    }

    /// Feeds prompt rows `[start, stop)` into BOTH `backbone_caches` and all 13 `tower_caches`
    /// in `PREFILL_CHUNK = 256` chunks, returning row `stop - 1`'s backbone hidden `[1, 1, D]`.
    ///
    /// Exact alignment with `drama3.py:343-374`:
    /// - Backbone caches advance by `stop - start` (reaching `stop` from 0).
    /// - All 13 Tower `KvCache`s are teacher-forced with row `t + 1`, covering `[start, min(stop, T - 1))`.
    pub fn prefill(
        &self,
        frames: &MlxArray,
        backbone_caches: &mut [BackboneLayerCache],
        tower_caches: &mut [KvCache],
        start: usize,
        stop: usize,
        trace: Option<&TraceRegistry>,
    ) -> Result<MlxArray, MlxError> {
        let total_rows = frames.dim(0) as usize;
        if start >= stop || stop > total_rows {
            return Err(MlxError::InvalidArg(format!(
                "invalid prefill range [{start}, {stop}) for frames length {total_rows}"
            )));
        }

        // Pre-reserve KV capacity up to `stop` so chunked prefill performs zero mid-prefill copies.
        let kv_dtype = self.backbone.activation_dtype();
        self.backbone
            .reserve_cache_capacity(backbone_caches, stop, 1, kv_dtype)?;
        let tower_target = stop.min(total_rows.saturating_sub(1));
        self.tower
            .reserve_cache_capacity(tower_caches, tower_target, 1, kv_dtype)?;

        let frames_3d = frames.expand_dims(0)?; // [1, T, 11]
        let last = total_rows - 1;
        let mut hidden_opt: Option<MlxArray> = None;
        let mut expert_indices: Vec<(usize, MlxArray)> = Vec::new();

        let mut begin = start;
        while begin < stop {
            let end = (begin + PREFILL_CHUNK).min(stop);
            let f_chunk = frames_3d.slice_axis(1, begin as i32, end as i32)?;
            let emb = self.embed_frames(&f_chunk)?;

            expert_indices.clear();
            let hidden = self.backbone.forward_embeddings(
                &emb,
                backbone_caches,
                trace,
                &self.graph_layout.backbone_nodes,
                &mut expert_indices,
            )?;

            let labelled = end.min(last);
            if labelled > begin {
                let h_slice = hidden.slice_axis(1, 0, (labelled - begin) as i32)?;
                let f_cur = frames_3d.slice_axis(1, begin as i32, labelled as i32)?;
                let f_next = frames_3d.slice_axis(1, (begin + 1) as i32, (labelled + 1) as i32)?;
                self.tower.prefill(
                    &h_slice,
                    &f_cur,
                    &f_next,
                    tower_caches,
                    trace,
                    &self.graph_layout.tower_nodes,
                )?;
            }

            // P0 #3 fix: directly materialize underlying KV/DeltaNet buffers via `collect_eval_arrays`
            // without constructing 23 intermediate `Slice` views via `fetch()`.
            let mut to_eval: Vec<&MlxArray> = Vec::with_capacity(
                1 + backbone_caches.len() * 2 + tower_caches.len() * 2 + expert_indices.len(),
            );
            to_eval.push(&hidden);
            for bc in backbone_caches.iter() {
                bc.collect_eval_arrays(&mut to_eval);
            }
            for tc in tower_caches.iter() {
                tc.collect_eval_arrays(&mut to_eval);
            }
            let record_experts = trace.is_some_and(TraceRegistry::expert_tracing_enabled);
            if record_experts {
                for (_, idx_arr) in &expert_indices {
                    to_eval.push(idx_arr);
                }
            }
            eval(&to_eval)?;

            if let Some(t) = trace
                && record_experts
            {
                for (node_id, idx_arr) in &expert_indices {
                    let ids = idx_arr.to_vec_u32()?;
                    MoeLayer::record_post_eval_expert_slice(t, *node_id, &ids);
                }
            }

            hidden_opt = Some(hidden);
            begin = end;
        }

        let last_hidden = hidden_opt.expect("loop executed at least once");
        let len = last_hidden.dim(1);
        last_hidden.slice_axis(1, len - 1, len)
    }

    /// Ensures the voice key exists in the LRU=4 cache (encoding references once on miss),
    /// returning the cache key and cloned `(ref_text, codes)` pairs.
    ///
    /// When `predecoded_refs` is supplied (e.g. from the HTTP validation layer), reuses the
    /// already-decoded mono PCM clips directly to avoid decoding reference audio twice.
    fn get_or_encode_voice(
        &mut self,
        references: &[ReferenceAudioInput],
        cache_key: String,
        predecoded_refs: Option<Vec<Vec<f32>>>,
    ) -> Result<(String, Vec<(String, MlxArray)>), TtsError> {
        if let Some(existing) = self.voice_cache.get_mut(&cache_key) {
            return Ok((cache_key, existing.references.clone()));
        }

        let target_sr = self.sample_rate();
        let decoded_refs = match predecoded_refs {
            Some(pcm_vecs) if pcm_vecs.len() == references.len() => {
                // Defense-in-depth duration check on pre-decoded PCM slices.
                let mut total = 0usize;
                for v in &pcm_vecs {
                    if v.is_empty() {
                        return Err(TtsError::AudioIo(AudioIoError::EmptyInput));
                    }
                    total = total.saturating_add(v.len());
                    if total > self.max_ref_audio_samples {
                        return Err(TtsError::AudioIo(AudioIoError::DurationLimitExceeded {
                            actual_samples: total,
                            max_samples: self.max_ref_audio_samples,
                            sample_rate: target_sr,
                        }));
                    }
                }
                pcm_vecs
            }
            _ => decode_reference_audio_bounded(references, target_sr, self.max_ref_audio_samples)?,
        };

        let mut encoded_refs = Vec::with_capacity(references.len());
        for (r, mono) in references.iter().zip(decoded_refs) {
            let codec = self.codec.as_ref().ok_or_else(|| {
                TtsError::InvalidConfig("Fish S1 DAC codec is not loaded".into())
            })?;
            let codes = codec.encode(&mono)?;
            encoded_refs.push((r.ref_text.clone(), codes));
        }

        let cached = CachedVoice {
            references: encoded_refs.clone(),
            prefix: None,
        };
        self.put_cached_voice(cache_key.clone(), cached);
        Ok((cache_key, encoded_refs))
    }

    /// Returns fresh live `(backbone_caches, tower_caches)` initialized to the system block
    /// `[0, system_rows)`, populating and reusing the voice's [`VoicePrefixSnapshot`].
    ///
    /// P0 #3 fix:
    /// - On cache miss, captures a deep-copied snapshot into the cache via `peek_mut` (without
    ///   polluting hit statistics) and returns the already-prefilled live caches directly,
    ///   eliminating the second 53-layer deep copy and `eval()`.
    pub fn start_caches_for_voice(
        &mut self,
        cache_key: &str,
        frames: &MlxArray,
        system_rows: usize,
        trace: Option<&TraceRegistry>,
    ) -> Result<(Vec<BackboneLayerCache>, Vec<KvCache>), TtsError> {
        if let Some(entry) = self.voice_cache.peek(cache_key)
            && let Some(snap) = &entry.prefix
            && snap.backbone_offset == system_rows
        {
            return Ok(snap.restore()?);
        }

        let mut backbone_caches = self.backbone.make_cache();
        let mut tower_caches = self.tower.make_cache();
        self.prefill(
            frames,
            &mut backbone_caches,
            &mut tower_caches,
            0,
            system_rows,
            trace,
        )?;
        let snapshot = VoicePrefixSnapshot::capture(&backbone_caches, &tower_caches)?;
        if let Some(entry) = self.voice_cache.peek_mut(cache_key) {
            entry.prefix = Some(snapshot);
        }
        Ok((backbone_caches, tower_caches))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_step(
        &self,
        hidden: &MlxArray,
        frame: &MlxArray,
        history: &MlxArray,
        backbone_caches: &mut [BackboneLayerCache],
        tower_caches: &mut [KvCache],
        temperature: f32,
        top_k: Option<usize>,
        top_p: f32,
        trace: Option<&TraceRegistry>,
    ) -> Result<PendingStep, MlxError> {
        // hidden: [1, 1, D] -> hidden[:, 0]: [1, D]
        let h0 = hidden.squeeze_axis(1)?;
        let logits = self.semantic_head.forward(&h0)?.astype(Dtype::Float32)?;

        let main = sample_main_token_ras(
            &logits,
            &self.candidate_ids,
            history,
            self.config.semantic_start_token_id,
            self.config.semantic_end_token_id,
            temperature,
            top_k,
            top_p,
        )?; // [1] Int32

        let zero = MlxArray::from_i32(0);
        let max_code = MlxArray::from_i32(self.config.audio_decoder_config.vocab_size - 1);
        let c0 = ops::clip(
            &main.sub(&MlxArray::from_i32(self.config.semantic_start_token_id))?,
            Some(&zero),
            Some(&max_code),
        )?; // [1]
        let c0_2d = c0.expand_dims(-1)?; // [1, 1]
        let semantic = self.tower.is_semantic(&main)?.expand_dims(-1)?; // [1, 1] Bool

        let head_top_k = match top_k {
            None | Some(0) => Some(CODEBOOK_TOP_K),
            Some(k) => Some(k.min(CODEBOOK_TOP_K)),
        };

        let codes = self.tower.residual_codes(
            hidden,
            &c0_2d,
            &semantic,
            frame,
            tower_caches,
            |head_logits| {
                // head_logits: [1, 1, vocab_size] -> [1, vocab_size]
                let hl0 = head_logits.squeeze_axis(1)?;
                let ids = sample_top_k_top_p(&hl0, temperature, head_top_k, top_p, false)?;
                ids.expand_dims(-1)
            },
            trace,
            &self.graph_layout.tower_nodes,
        )?;

        let main_2d = main.expand_dims(-1)?; // [1, 1]
        let mut concat_parts: Vec<&MlxArray> = Vec::with_capacity(1 + codes.len());
        concat_parts.push(&main_2d);
        for c in &codes {
            concat_parts.push(c);
        }
        let new_frame = ops::concatenate(&concat_parts, -1)?
            .expand_dims(1)?
            .astype(Dtype::Int32)?; // [1, 1, 11]

        let emb = self.embed_frames(&new_frame)?;
        let mut expert_indices = Vec::new();
        let next_hidden = self.backbone.forward_embeddings(
            &emb,
            backbone_caches,
            trace,
            &self.graph_layout.backbone_nodes,
            &mut expert_indices,
        )?;

        let hist_len = history.dim(0);
        let tail = history.slice_axis(0, 1, hist_len)?;
        let next_history = ops::concatenate(&[&tail, &main], 0)?;

        Ok(PendingStep {
            frame: new_frame,
            hidden: next_hidden,
            history: next_history,
            main,
            expert_indices,
        })
    }

    fn init_ras_history(frames: &MlxArray) -> Result<MlxArray, MlxError> {
        let total = frames.dim(0);
        let main_col = frames.slice_axis(1, 0, 1)?.squeeze_axis(1)?;
        if total >= RAS_WINDOW as i32 {
            main_col.slice_axis(0, total - RAS_WINDOW as i32, total)
        } else {
            let pad_len = RAS_WINDOW as i32 - total;
            let pad = MlxArray::full(&[pad_len], -1.0, Dtype::Float32)?.astype(Dtype::Int32)?;
            ops::concatenate(&[&pad, &main_col], 0)
        }
    }

    fn enqueue_step_async(
        step: &PendingStep,
        backbone_caches: &[BackboneLayerCache],
        tower_caches: &[KvCache],
        trace: Option<&TraceRegistry>,
    ) -> Result<(), MlxError> {
        let mut arrays: Vec<&MlxArray> = Vec::with_capacity(
            4 + backbone_caches.len() * 2 + tower_caches.len() * 2 + step.expert_indices.len(),
        );
        arrays.push(&step.frame);
        arrays.push(&step.hidden);
        arrays.push(&step.history);
        arrays.push(&step.main);
        // Include DeltaNet `conv_state` & KV backing arrays so contiguous state slices evaluate
        // on-stream instead of accumulating lazy graph chains across 1024 frames.
        for bc in backbone_caches {
            bc.collect_eval_arrays(&mut arrays);
        }
        for tc in tower_caches {
            tc.collect_eval_arrays(&mut arrays);
        }
        if trace.is_some_and(TraceRegistry::expert_tracing_enabled) {
            for (_, idx) in &step.expert_indices {
                arrays.push(idx);
            }
        }
        async_eval(&arrays)
    }

    fn record_step_experts(step: &PendingStep, trace: Option<&TraceRegistry>) -> Result<(), MlxError> {
        if let Some(t) = trace
            && t.expert_tracing_enabled()
        {
            for (node_id, idx_arr) in &step.expert_indices {
                let ids = idx_arr.to_vec_u32()?;
                MoeLayer::record_post_eval_expert_slice(t, *node_id, &ids);
            }
        }
        Ok(())
    }

    /// Runs the pipelined autoregressive frame loop for a single prompt chunk (`frames`),
    /// returning generated `[num_codebooks]` acoustic code vectors.
    ///
    /// Exact EOS trailing-click suppression (P0 #1, aligned with `drama3.py:454-464`):
    /// - `<|semantic:0|>` is held for one step; when `eos_token_id` follows, `held` is cleared
    ///   (`held = None`) and dropped.
    /// - Only when the loop finishes `max_frames` without encountering EOS is a trailing `held`
    ///   frame appended to the returned codes.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_chunk_codes<F>(
        &self,
        frames: &MlxArray,
        backbone_caches: &mut [BackboneLayerCache],
        tower_caches: &mut [KvCache],
        hidden: &MlxArray,
        max_frames: usize,
        temperature: f32,
        top_k: Option<usize>,
        top_p: f32,
        trace: Option<&TraceRegistry>,
        cancel_flag: Option<&AtomicBool>,
        mut on_after_frame: F,
    ) -> Result<Vec<MlxArray>, TtsError>
    where
        F: FnMut(&[MlxArray]) -> Result<(), TtsError>,
    {
        let total_prompt_rows = frames.dim(0) as usize;
        let last_frame = frames
            .slice_axis(0, (total_prompt_rows - 1) as i32, total_prompt_rows as i32)?
            .expand_dims(0)?; // [1, 1, 11]
        let init_history = Self::init_ras_history(frames)?;

        let mut pending = self.decode_step(
            hidden,
            &last_frame,
            &init_history,
            backbone_caches,
            tower_caches,
            temperature,
            top_k,
            top_p,
            trace,
        )?;
        Self::enqueue_step_async(&pending, backbone_caches, tower_caches, trace)?;

        let mut held: Option<MlxArray> = None;
        let mut codes: Vec<MlxArray> = Vec::new();
        let num_cb = self.config.audio_decoder_config.num_codebooks as i32;

        for step_idx in 0..max_frames {
            if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                return Err(TtsError::Cancelled);
            }
            let current = pending;
            let next_pending = if step_idx + 1 < max_frames {
                let next = self.decode_step(
                    &current.hidden,
                    &current.frame,
                    &current.history,
                    backbone_caches,
                    tower_caches,
                    temperature,
                    top_k,
                    top_p,
                    trace,
                )?;
                Self::enqueue_step_async(&next, backbone_caches, tower_caches, trace)?;
                Some(next)
            } else {
                None
            };

            let token = current.main.item_i32()?;
            Self::record_step_experts(&current, trace)?;

            // P0 #1 fix: drop any held `<|semantic:0|>` frame when EOS follows (drama3.py:455-456).
            if token == self.config.eos_token_id {
                held = None;
                break;
            }

            if let Some(prev_held) = held.take() {
                codes.push(prev_held);
            }
            let frame_codes = current
                .frame
                .slice_axis(2, 1, 1 + num_cb)?
                .squeeze_axis(0)?
                .squeeze_axis(0)?; // [num_codebooks]
            if token == self.config.semantic_start_token_id {
                held = Some(frame_codes);
            } else {
                codes.push(frame_codes);
            }

            on_after_frame(&codes)?;

            // Periodically drain & release idle Metal buffer pool during long generations.
            if step_idx > 0 && step_idx % DECODE_CACHE_CLEAR_INTERVAL == 0 {
                let _ = safe_clear_cache();
            }

            if let Some(next) = next_pending {
                pending = next;
            } else {
                break;
            }
        }

        // Only kept when `max_frames` was exhausted without encountering EOS (`drama3.py:463-464`).
        if let Some(last_held) = held.take() {
            codes.push(last_held);
        }

        Ok(codes)
    }

    /// Synthesizes `opts.text` into streaming mono `f32` PCM chunks via `on_pcm_chunk`.
    ///
    /// Decodes acoustic frames in bounded `DECODE_FRAMES = 64` chunks through Fish S1 DAC
    /// to hold peak codec working set to ~4 GiB.
    pub fn synthesize_streaming<F, P>(
        &mut self,
        opts: &SynthesisOptions,
        trace: Option<&TraceRegistry>,
        cancel_flag: Option<&AtomicBool>,
        on_progress: P,
        on_pcm_chunk: F,
    ) -> Result<SynthesisStats, TtsError>
    where
        F: FnMut(Vec<f32>) -> Result<(), TtsError>,
        P: FnMut(usize, usize, &str),
    {
        self.synthesize_streaming_with_decoded_refs(
            opts,
            None,
            trace,
            cancel_flag,
            on_progress,
            on_pcm_chunk,
        )
    }

    /// Same as [`Self::synthesize_streaming`], optionally accepting pre-decoded mono reference
    /// PCM buffers (matching `opts.references` in order) so HTTP validation never triggers a
    /// duplicate audio decode.
    pub fn synthesize_streaming_with_decoded_refs<F, P>(
        &mut self,
        opts: &SynthesisOptions,
        predecoded_refs: Option<Vec<Vec<f32>>>,
        trace: Option<&TraceRegistry>,
        cancel_flag: Option<&AtomicBool>,
        on_progress: P,
        on_pcm_chunk: F,
    ) -> Result<SynthesisStats, TtsError>
    where
        F: FnMut(Vec<f32>) -> Result<(), TtsError>,
        P: FnMut(usize, usize, &str),
    {
        self.synthesize_streaming_with_resolved_voice(
            opts,
            predecoded_refs,
            None,
            trace,
            cancel_flag,
            on_progress,
            on_pcm_chunk,
        )
    }

    /// Same as [`Self::synthesize_streaming_with_decoded_refs`], optionally accepting a
    /// pre-validated `(canonical_speaker_tag, voice_cache_key)` pair computed by the HTTP layer
    /// so speaker validation and SHA-256 key computation happen only once per request.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_streaming_with_resolved_voice<F, P>(
        &mut self,
        opts: &SynthesisOptions,
        predecoded_refs: Option<Vec<Vec<f32>>>,
        resolved_voice: Option<(String, String)>,
        trace: Option<&TraceRegistry>,
        cancel_flag: Option<&AtomicBool>,
        mut on_progress: P,
        mut on_pcm_chunk: F,
    ) -> Result<SynthesisStats, TtsError>
    where
        F: FnMut(Vec<f32>) -> Result<(), TtsError>,
        P: FnMut(usize, usize, &str),
    {
        validate_text(&opts.text, "text")?;
        if opts.decode_frames == 0 || opts.decode_frames > self.admitted_decode_frames {
            return Err(TtsError::InvalidRequest(format!(
                "requested decode_frames ({}) exceeds admitted limit ({})",
                opts.decode_frames, self.admitted_decode_frames
            )));
        }
        if opts.max_frames == 0 || opts.max_frames > self.admitted_max_frames {
            return Err(TtsError::InvalidRequest(format!(
                "requested max_frames ({}) exceeds admitted limit ({})",
                opts.max_frames, self.admitted_max_frames
            )));
        }
        if self.codec.is_none() {
            return Err(TtsError::InvalidConfig(
                "Fish S1 DAC codec is not loaded".into(),
            ));
        }

        let started = Instant::now();
        let (speaker_tag, cache_key) = match resolved_voice {
            Some(pair) => pair,
            None => resolve_voice_cache_key(&opts.references, opts.speaker_tag.as_deref())?,
        };
        let (cache_key, encoded_refs) =
            self.get_or_encode_voice(&opts.references, cache_key, predecoded_refs)?;

        let sample_rate = self.sample_rate();
        let frame_length = self.frame_length();
        let frame_rate = sample_rate as f32 / frame_length as f32;
        let interval = (opts.streaming_interval * frame_rate).round().max(1.0) as usize;
        let first_interval = opts.first_chunk_frames.unwrap_or(interval).max(1);
        let decode_chunk_size = opts.decode_frames.clamp(1, self.admitted_decode_frames);
        let effective_max_frames = opts.max_frames.min(self.admitted_max_frames);
        let dac_node = self.graph_layout.dac_node;
        let kv_dtype = self.backbone.activation_dtype();

        let mut codec = self
            .codec
            .take()
            .ok_or_else(|| TtsError::InvalidConfig("Fish S1 DAC codec is not loaded".into()))?;
        codec.reset_streaming_state();

        let chunks = split_text_for_speaker(&opts.text, CHUNK_BYTES, CHUNK_SPEAKERS, &speaker_tag);
        let total_chunks = chunks.len().max(1);
        let mut pinned: Option<(String, MlxArray)> = None;
        let mut latest: Option<(String, MlxArray)> = None;
        let mut total_frames = 0usize;
        let mut total_samples = 0usize;

        let synth_result: Result<(), TtsError> = (|| {
            for (chunk_idx, chunk_text) in chunks.iter().enumerate() {
                if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                    return Err(TtsError::Cancelled);
                }
                on_progress(chunk_idx, total_chunks, "prefill");

                let mut history_turns = Vec::new();
                if let Some(p) = &pinned {
                    history_turns.push(p.clone());
                }
                if let Some(l) = &latest {
                    history_turns.push(l.clone());
                }

                let (frames, system_rows) = self.build_frames_with_speaker(
                    &encoded_refs,
                    &history_turns,
                    chunk_text,
                    Some(&speaker_tag),
                    trace,
                )?;
                let total_prompt_rows = frames.dim(0) as usize;

                let (mut backbone_caches, mut tower_caches) =
                    self.start_caches_for_voice(&cache_key, &frames, system_rows, trace)?;

                // Pre-reserve KV capacity across prompt + decode headroom (ladder-growth backed).
                let target_cap = total_prompt_rows + effective_max_frames.min(256);
                self.backbone
                    .reserve_cache_capacity(&mut backbone_caches, target_cap, 1, kv_dtype)?;
                self.tower
                    .reserve_cache_capacity(&mut tower_caches, target_cap, 1, kv_dtype)?;

                let hidden = self.prefill(
                    &frames,
                    &mut backbone_caches,
                    &mut tower_caches,
                    system_rows,
                    total_prompt_rows,
                    trace,
                )?;

                let mut emitted = 0usize;
                let mut pending_audio: Option<MlxArray> = None;

                on_progress(chunk_idx, total_chunks, "generate");

                let codes = self.generate_chunk_codes(
                    &frames,
                    &mut backbone_caches,
                    &mut tower_caches,
                    &hidden,
                    effective_max_frames,
                    opts.temperature,
                    opts.top_k,
                    opts.top_p,
                    trace,
                    cancel_flag,
                    |codes_so_far| {
                        // Drain previous async DAC piece while the next frame executes on GPU.
                        if let Some(audio_arr) = pending_audio.take() {
                            let pcm = audio_arr.to_vec_f32()?;
                            total_samples += pcm.len();
                            if !pcm.is_empty() {
                                on_pcm_chunk(pcm)?;
                            }
                        }

                        let due = if chunk_idx == 0 && emitted == 0 {
                            first_interval
                        } else {
                            interval
                        };
                        if opts.stream && codes_so_far.len() - emitted >= due {
                            let piece_slice = &codes_so_far[emitted..];
                            emitted = codes_so_far.len();
                            let sub_chunks: Vec<&[MlxArray]> =
                                piece_slice.chunks(decode_chunk_size).collect();
                            if let Some((last_sub, earlier)) = sub_chunks.split_last() {
                                for sub in earlier {
                                    if let Some(t) = trace {
                                        t.inc_node(dac_node);
                                    }
                                    let pcm = codec.decode_frames_chunked(sub, decode_chunk_size)?;
                                    total_samples += pcm.len();
                                    if !pcm.is_empty() {
                                        on_pcm_chunk(pcm)?;
                                    }
                                }
                                if let Some(t) = trace {
                                    t.inc_node(dac_node);
                                }
                                // Overlap async DAC decode + contiguous state eval with next frame!
                                pending_audio =
                                    Some(codec.streaming_step_frames_async(last_sub)?);
                            }
                        }
                        Ok(())
                    },
                )?;

                // Flush any in-flight async streaming DAC piece before decoding remaining tail frames.
                if let Some(audio_arr) = pending_audio.take() {
                    let pcm = audio_arr.to_vec_f32()?;
                    total_samples += pcm.len();
                    if !pcm.is_empty() {
                        on_pcm_chunk(pcm)?;
                    }
                }

                total_frames += codes.len();

                if !codes.is_empty() {
                    let refs: Vec<&MlxArray> = codes.iter().collect();
                    let stacked = ops::stack(&refs, 1)?; // [10, T_chunk]
                    stacked.eval()?;
                    let turn = (chunk_text.clone(), stacked);
                    if pinned.is_none() {
                        pinned = Some(turn);
                    } else {
                        latest = Some(turn);
                    }
                }

                if codes.len() > emitted {
                    on_progress(chunk_idx, total_chunks, "decode_dac");
                    let remaining = &codes[emitted..];
                    // Single-level chunking capped at `decode_chunk_size` (~4 GiB peak).
                    for dac_piece in remaining.chunks(decode_chunk_size) {
                        if let Some(t) = trace {
                            t.inc_node(dac_node);
                        }
                        let pcm = codec.decode_frames_chunked(dac_piece, decode_chunk_size)?;
                        total_samples += pcm.len();
                        if !pcm.is_empty() {
                            on_pcm_chunk(pcm)?;
                        }
                    }
                }

                drop(backbone_caches);
                drop(tower_caches);
                let _ = safe_clear_cache();
            }
            Ok(())
        })();

        self.codec = Some(codec);
        let _ = safe_clear_cache();
        synth_result?;

        on_progress(total_chunks, total_chunks, "done");

        let elapsed_secs = started.elapsed().as_secs_f64().max(1e-6);
        let audio_secs = total_samples as f64 / f64::from(sample_rate);
        let rtf = if audio_secs > 0.0 {
            elapsed_secs / audio_secs
        } else {
            0.0
        };
        let audio_speedup = if elapsed_secs > 0.0 {
            audio_secs / elapsed_secs
        } else {
            0.0
        };

        Ok(SynthesisStats {
            sample_rate,
            total_frames,
            total_samples,
            audio_secs,
            elapsed_secs,
            rtf,
            audio_speedup,
        })
    }
}
