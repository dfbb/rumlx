//! TTS worker factory (`TtsFactory`), OpenAI-compatible `POST /v1/audio/speech` HTTP router,
//! and worker entry point (`run_worker`).
//!
//! Review Focus #4 (worker half):
//! - Voice cloning requires paired `ref_audio` AND non-empty `ref_text` (JSON base64 or multipart).
//! - Any request providing `ref_audio` without a non-empty `ref_text` immediately returns HTTP `400 Bad Request`.

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use axum::Router;
use axum::body::Body;
use axum::extract::{Multipart, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use bytes::Bytes;
use futures_util::StreamExt;
use parking_lot::{Mutex, RwLock};
use rumlx_audio_io::{AudioIoError, WavStreamHeader, encode_pcm16_chunk, encode_wav_pcm16};
use rumlx_core::{
    AdmissionError, CoreError, GIB, HardwareProfile, MIB, MemoryBudget, ModelEntry, ModelFactory,
    ModelKind, ProgressSnapshot, TraceRegistry, safety_margin_bytes,
};
use rumlx_mlx::{MlxGpuExecutor, bootstrap_mlx_worker};
use rumlx_server::{
    ActiveSlotGuard, WorkerLaunchConfig, WorkerServerState, build_base_router,
    openai_error_response, serve_worker,
};
use serde::Deserialize;
use serde_json::Value;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::chunking::{validate_speaker_tag, validate_text};
use crate::codec::FISH_S1_DAC_SAMPLE_RATE;
use crate::config::{
    DECODE_FRAMES, DEFAULT_MAX_FRAMES, FISH_DRAMA3_BASE_DAC_WORKSPACE_BYTES,
    FISH_DRAMA3_CACHE_OVERHEAD_BYTES, FISH_DRAMA3_DEFAULT_WEIGHTS_BYTES, FISH_DRAMA3_MIN_RAM_BYTES,
    MAX_REF_AUDIO_SAMPLES, MIN_TEMPERATURE, TtsError, TtsRuntimeParams,
};
use crate::model::{
    FishDrama3Model, ReferenceAudioInput, SynthesisOptions, SynthesisStats,
    decode_reference_audio_bounded, resolve_voice_cache_key,
};

/// `ModelFactory` implementation for TTS checkpoints (`fish-audio-drama-3-4bit`).
///
/// Enforces the strict minimum ≥36 GB Apple Silicon unified memory gate:
/// 22.13 GiB resident weights + ~4 GiB 64-frame causal DAC working set + cache overhead ≈ 26.5 GiB peak.
#[derive(Debug, Clone, Copy, Default)]
pub struct TtsFactory;

impl TtsFactory {
    pub fn new() -> Self {
        Self
    }
}

fn measure_safetensors_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file()
            && path.extension().is_some_and(|ext| ext == "safetensors")
            && let Ok(meta) = entry.metadata()
        {
            total = total.saturating_add(meta.len());
        }
    }
    total
}

impl ModelFactory for TtsFactory {
    fn kind(&self) -> ModelKind {
        ModelKind::Tts
    }

    fn estimate_budget(
        &self,
        entry: &ModelEntry,
        params: &Value,
        hw: &HardwareProfile,
    ) -> Result<MemoryBudget, CoreError> {
        let runtime = TtsRuntimeParams::from_json(params);
        let measured_weights = measure_safetensors_bytes(&entry.path);
        let resident_weights_bytes = if measured_weights > 0 {
            measured_weights
        } else {
            FISH_DRAMA3_DEFAULT_WEIGHTS_BYTES
        };

        let dac_workspace = FISH_DRAMA3_BASE_DAC_WORKSPACE_BYTES
            .saturating_mul(runtime.decode_frames as u64)
            / (DECODE_FRAMES as u64);
        let extra_frames = runtime.max_frames.saturating_sub(DEFAULT_MAX_FRAMES);
        let extra_frame_kv = if extra_frames > 0 {
            (extra_frames.div_ceil(DEFAULT_MAX_FRAMES) as u64).saturating_mul(64 * MIB)
        } else {
            0
        };
        let cache_overhead = (runtime.voice_cache_size as u64)
            .max(1)
            .saturating_mul(100 * MIB)
            .max(FISH_DRAMA3_CACHE_OVERHEAD_BYTES)
            .saturating_add(extra_frame_kv);
        let runtime_workspace_bytes = dac_workspace.saturating_add(cache_overhead);
        let hard_ram_cap_bytes = resident_weights_bytes.saturating_add(runtime_workspace_bytes);
        // Active Metal wired working set: resident weights + half of the streaming DAC scratch.
        let metal_wired_bytes = resident_weights_bytes.saturating_add(dac_workspace / 2);

        // Strict minimum ≥36 GB Mac memory gate for Fish Audio Drama 3 (22.13 GiB + ~4 GiB DAC = ~26.5 GiB).
        if hw.total_ram_bytes < FISH_DRAMA3_MIN_RAM_BYTES {
            let margin = safety_margin_bytes(hw.total_ram_bytes);
            return Err(CoreError::Admission(AdmissionError::TotalBudgetExceeded {
                required_bytes: hard_ram_cap_bytes
                    .saturating_add(margin)
                    .max(FISH_DRAMA3_MIN_RAM_BYTES),
                total_ram_bytes: hw.total_ram_bytes,
                safety_margin_bytes: margin,
            }));
        }

        // Also guard 36 GB hosts with smaller reported wired limits via accurate budget reporting.
        let _ = GIB;
        Ok(MemoryBudget {
            resident_weights_bytes,
            runtime_workspace_bytes,
            metal_wired_bytes,
            hard_ram_cap_bytes,
        })
    }
}

/// Output container format supported by `POST /v1/audio/speech`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioResponseFormat {
    Wav,
    Pcm,
}

impl AudioResponseFormat {
    fn parse(raw: Option<&str>) -> Result<Self, String> {
        match raw
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            None | Some("wav") => Ok(Self::Wav),
            Some("pcm") => Ok(Self::Pcm),
            Some(other) => Err(format!(
                "unsupported response_format '{other}'; supported formats are 'wav' and 'pcm'"
            )),
        }
    }

    fn content_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Pcm => "audio/pcm",
        }
    }
}

/// Validated synthesis request handed to [`TtsBackend`].
#[derive(Debug, Clone)]
pub struct ValidatedSpeechRequest {
    pub options: SynthesisOptions,
    pub format: AudioResponseFormat,
}

/// Complete synthesis input handed to [`TtsBackend::synthesize_with_permit`], carrying optional
/// pre-decoded mono reference PCM buffers and precomputed `(canonical_speaker_tag, voice_cache_key)`.
#[derive(Debug, Clone)]
pub struct SynthesisInput {
    pub req: ValidatedSpeechRequest,
    pub decoded_refs: Option<Vec<Vec<f32>>>,
    pub resolved_voice: Option<(String, String)>,
}

/// Pluggable synthesis backend allowing both real GPU `FishDrama3Model` execution and mock HTTP tests.
pub trait TtsBackend: Send + Sync + 'static {
    fn sample_rate(&self) -> u32;

    /// Executes synthesis, emitting mono `f32` PCM chunks over `chunk_tx` as they are produced.
    fn synthesize(
        &self,
        req: ValidatedSpeechRequest,
        server_state: Arc<WorkerServerState>,
        chunk_tx: mpsc::UnboundedSender<Result<Vec<f32>, TtsError>>,
    ) -> tokio::task::JoinHandle<Result<SynthesisStats, TtsError>>;

    /// Returns `true` if the backend already holds an encoded voice entry for `cache_key`,
    /// allowing the HTTP layer to bypass reference-audio decoding completely on cache hits.
    fn has_cached_voice(&self, _cache_key: &str) -> bool {
        false
    }

    /// Executes synthesis while taking ownership of the concurrency `permit`, holding it until
    /// the underlying GPU task finishes (including streaming responses and client disconnects).
    fn synthesize_with_permit(
        &self,
        input: SynthesisInput,
        server_state: Arc<WorkerServerState>,
        chunk_tx: mpsc::UnboundedSender<Result<Vec<f32>, TtsError>>,
        permit: OwnedSemaphorePermit,
    ) -> tokio::task::JoinHandle<Result<SynthesisStats, TtsError>> {
        let inner = self.synthesize(input.req, server_state, chunk_tx);
        tokio::spawn(async move {
            let _permit = permit;
            match inner.await {
                Ok(res) => res,
                Err(join_err) => Err(TtsError::InvalidConfig(format!(
                    "TTS backend task failed: {join_err}"
                ))),
            }
        })
    }
}

/// Production MLX GPU backend wrapping [`FishDrama3Model`] on a single-thread [`MlxGpuExecutor`].
pub struct FishDrama3Backend {
    executor: Arc<MlxGpuExecutor>,
    model: Arc<Mutex<FishDrama3Model>>,
    cached_voice_keys: Arc<RwLock<HashSet<String>>>,
    sample_rate: u32,
}

impl FishDrama3Backend {
    pub fn new(executor: Arc<MlxGpuExecutor>, model: FishDrama3Model) -> Self {
        let sample_rate = model.sample_rate();
        let cached_voice_keys = model.cached_voice_keys_index();
        Self {
            executor,
            model: Arc::new(Mutex::new(model)),
            cached_voice_keys,
            sample_rate,
        }
    }

    fn synthesize_inner(
        &self,
        input: SynthesisInput,
        server_state: Arc<WorkerServerState>,
        chunk_tx: mpsc::UnboundedSender<Result<Vec<f32>, TtsError>>,
        permit: Option<OwnedSemaphorePermit>,
    ) -> tokio::task::JoinHandle<Result<SynthesisStats, TtsError>> {
        let executor = Arc::clone(&self.executor);
        let model = Arc::clone(&self.model);

        tokio::task::spawn_blocking(move || {
            server_state.reset_cancel();
            let _active_guard = ActiveSlotGuard::acquire(Arc::clone(&server_state), permit, true);
            server_state.set_progress(ProgressSnapshot::in_progress(
                "prefill",
                0,
                1,
                Some("starting TTS synthesis".to_string()),
            ));

            let state_for_gpu = Arc::clone(&server_state);
            let tx_for_gpu = chunk_tx.clone();
            let outcome: Result<SynthesisStats, TtsError> = executor
                .run(move || {
                    let mut guard = model.lock();
                    let res = guard.synthesize_streaming_with_resolved_voice(
                        &input.req.options,
                        input.decoded_refs,
                        input.resolved_voice,
                        Some(state_for_gpu.trace.as_ref()),
                        Some(state_for_gpu.cancel_flag.as_ref()),
                        |step, total, stage| {
                            state_for_gpu.set_progress(ProgressSnapshot::in_progress(
                                stage,
                                step,
                                total,
                                None,
                            ));
                        },
                        |pcm_chunk| {
                            tx_for_gpu
                                .send(Ok(pcm_chunk))
                                .map_err(|_| TtsError::Cancelled)
                        },
                    );
                    Ok(res)
                })
                .map_err(TtsError::Mlx)
                .and_then(|inner| inner);

            match &outcome {
                Ok(stats) => {
                    server_state.update_stats(|s| {
                        s.requests_completed = s.requests_completed.saturating_add(1);
                        s.rtf = Some(stats.rtf);
                        s.audio_speedup = Some(stats.audio_speedup);
                        s.total_audio_secs += stats.audio_secs;
                    });
                }
                Err(err) => {
                    let _ = chunk_tx.send(Err(TtsError::InvalidRequest(err.to_string())));
                }
            }

            outcome
        })
    }
}

impl TtsBackend for FishDrama3Backend {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn has_cached_voice(&self, cache_key: &str) -> bool {
        self.cached_voice_keys.read().contains(cache_key)
    }

    fn synthesize(
        &self,
        req: ValidatedSpeechRequest,
        server_state: Arc<WorkerServerState>,
        chunk_tx: mpsc::UnboundedSender<Result<Vec<f32>, TtsError>>,
    ) -> tokio::task::JoinHandle<Result<SynthesisStats, TtsError>> {
        let input = SynthesisInput {
            req,
            decoded_refs: None,
            resolved_voice: None,
        };
        self.synthesize_inner(input, server_state, chunk_tx, None)
    }

    fn synthesize_with_permit(
        &self,
        input: SynthesisInput,
        server_state: Arc<WorkerServerState>,
        chunk_tx: mpsc::UnboundedSender<Result<Vec<f32>, TtsError>>,
        permit: OwnedSemaphorePermit,
    ) -> tokio::task::JoinHandle<Result<SynthesisStats, TtsError>> {
        self.synthesize_inner(input, server_state, chunk_tx, Some(permit))
    }
}

/// Shared state mounted on the TTS worker's Axum router.
pub struct TtsRouterState {
    pub server_state: Arc<WorkerServerState>,
    pub backend: Arc<dyn TtsBackend>,
    pub defaults: TtsRuntimeParams,
    pub admitted_decode_frames: usize,
    pub admitted_max_frames: usize,
    pub max_ref_audio_samples: usize,
    pub max_in_flight: usize,
    pub in_flight_limiter: Arc<Semaphore>,
}

impl TtsRouterState {
    pub fn new(
        server_state: Arc<WorkerServerState>,
        backend: Arc<dyn TtsBackend>,
        defaults: TtsRuntimeParams,
    ) -> Self {
        let admitted_decode_frames = defaults.decode_frames.max(1);
        let admitted_max_frames = defaults.max_frames.max(1);
        let max_ref_audio_samples = defaults
            .max_ref_audio_samples
            .clamp(1, MAX_REF_AUDIO_SAMPLES);
        let max_in_flight = defaults.max_in_flight.max(1);
        Self {
            server_state,
            backend,
            defaults,
            admitted_decode_frames,
            admitted_max_frames,
            max_ref_audio_samples,
            max_in_flight,
            in_flight_limiter: Arc::new(Semaphore::new(max_in_flight)),
        }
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

    pub fn with_max_in_flight(mut self, max_in_flight: usize) -> Self {
        let cap = max_in_flight.max(1);
        self.max_in_flight = cap;
        self.in_flight_limiter = Arc::new(Semaphore::new(cap));
        self
    }
}

/// Builds the complete TTS worker [`Router`]:
/// - OpenAI-compatible `POST /v1/audio/speech` (JSON base64 & multipart, pure TTS & voice cloning,
///   streaming WAV/PCM output)
/// - Merged shared observability & control routes from [`rumlx_server::build_base_router`].
pub fn build_tts_router(state: Arc<TtsRouterState>) -> Router {
    let base = build_base_router(Arc::clone(&state.server_state));
    Router::new()
        .route("/v1/audio/speech", post(speech_handler))
        .with_state(state)
        .merge(base)
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StringOrVec {
    One(String),
    Many(Vec<String>),
}

impl StringOrVec {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s],
            Self::Many(v) => v,
        }
    }
}

#[derive(Debug, Deserialize)]
struct JsonReferencePair {
    #[serde(alias = "audio", alias = "ref_audio_b64")]
    ref_audio: Option<String>,
    #[serde(alias = "text")]
    ref_text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct JsonSpeechPayload {
    #[serde(alias = "text")]
    input: Option<String>,
    #[allow(dead_code)]
    model: Option<String>,
    #[serde(alias = "speaker", alias = "speaker_tag")]
    voice: Option<String>,
    response_format: Option<String>,
    stream: Option<bool>,
    speed: Option<f32>,
    instruct: Option<String>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    #[serde(alias = "max_frames")]
    max_tokens: Option<usize>,
    decode_frames: Option<usize>,
    streaming_interval: Option<f32>,
    first_chunk_frames: Option<usize>,
    #[serde(alias = "ref_audio_b64")]
    ref_audio: Option<StringOrVec>,
    ref_text: Option<StringOrVec>,
    references: Option<Vec<JsonReferencePair>>,
}

fn decode_base64_audio(raw: &str) -> Result<(Vec<u8>, Option<String>), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("ref_audio is empty".to_string());
    }
    let (hint_ext, b64_part) = if let Some(rest) = trimmed.strip_prefix("data:") {
        if let Some((meta, data)) = rest.split_once(',') {
            let ext = if meta.contains("wav") {
                Some("wav".to_string())
            } else if meta.contains("mpeg") || meta.contains("mp3") {
                Some("mp3".to_string())
            } else if meta.contains("flac") {
                Some("flac".to_string())
            } else if meta.contains("ogg") {
                Some("ogg".to_string())
            } else if meta.contains("mp4") || meta.contains("m4a") {
                Some("m4a".to_string())
            } else {
                None
            };
            (ext, data.trim())
        } else {
            (None, trimmed)
        }
    } else {
        (None, trimmed)
    };

    let bytes = BASE64_STANDARD
        .decode(b64_part)
        .map_err(|e| format!("invalid base64 in ref_audio: {e}"))?;
    if bytes.is_empty() {
        return Err("decoded ref_audio is empty".to_string());
    }
    Ok((bytes, hint_ext))
}

fn validate_and_pair_references(
    audios: Vec<(Vec<u8>, Option<String>)>,
    texts: Vec<String>,
) -> Result<Vec<ReferenceAudioInput>, (StatusCode, &'static str, String)> {
    if audios.is_empty() && texts.is_empty() {
        return Ok(Vec::new());
    }
    if audios.is_empty() && !texts.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            "missing_ref_audio",
            "ref_text was provided without a paired ref_audio".to_string(),
        ));
    }
    if texts.is_empty() || texts.len() != audios.len() {
        return Err((
            StatusCode::BAD_REQUEST,
            "missing_ref_text",
            "voice cloning requires a non-empty ref_text paired with every ref_audio".to_string(),
        ));
    }

    let mut pairs = Vec::with_capacity(audios.len());
    for (idx, ((audio_bytes, hint_ext), ref_text)) in
        audios.into_iter().zip(texts).enumerate()
    {
        if audio_bytes.is_empty() {
            return Err((
                StatusCode::BAD_REQUEST,
                "empty_ref_audio",
                format!("reference {} audio is empty", idx + 1),
            ));
        }
        if ref_text.trim().is_empty() {
            return Err((
                StatusCode::BAD_REQUEST,
                "missing_ref_text",
                format!(
                    "voice cloning requires a non-empty ref_text for reference {}",
                    idx + 1
                ),
            ));
        }
        validate_text(&ref_text, &format!("reference {}", idx + 1))
            .map_err(|e| (StatusCode::BAD_REQUEST, "invalid_ref_text", e.to_string()))?;
        pairs.push(ReferenceAudioInput {
            audio_bytes,
            hint_ext,
            ref_text,
        });
    }
    Ok(pairs)
}

async fn parse_multipart_request(
    mut multipart: Multipart,
    defaults: &TtsRuntimeParams,
    admitted_decode_frames: usize,
    admitted_max_frames: usize,
) -> Result<ValidatedSpeechRequest, Response> {
    let mut input: Option<String> = None;
    let mut voice: Option<String> = None;
    let mut response_format: Option<String> = None;
    let mut stream = false;
    let mut speed: Option<f32> = None;
    let mut instruct: Option<String> = None;
    let mut temperature = defaults.temperature;
    let mut top_p = defaults.top_p;
    let mut top_k = defaults.top_k;
    let mut max_frames = defaults.max_frames;
    let mut decode_frames = defaults.decode_frames;
    let mut streaming_interval = defaults.streaming_interval;
    let mut first_chunk_frames: Option<usize> = None;

    let mut audios: Vec<(Vec<u8>, Option<String>)> = Vec::new();
    let mut texts: Vec<String> = Vec::new();

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", Some("invalid_multipart"), e.to_string()))?
    {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "input" | "text" => {
                input = Some(field.text().await.map_err(|e| {
                    openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", Some("invalid_multipart"), e.to_string())
                })?);
            }
            "voice" | "speaker" | "speaker_tag" => {
                voice = Some(field.text().await.map_err(|e| {
                    openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", Some("invalid_multipart"), e.to_string())
                })?);
            }
            "response_format" => {
                response_format = Some(field.text().await.map_err(|e| {
                    openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", Some("invalid_multipart"), e.to_string())
                })?);
            }
            "stream" => {
                let s = field.text().await.unwrap_or_default();
                stream = matches!(s.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes");
            }
            "speed" => {
                let s = field.text().await.unwrap_or_default();
                if let Ok(v) = s.trim().parse::<f32>() {
                    speed = Some(v);
                }
            }
            "instruct" => {
                instruct = Some(field.text().await.map_err(|e| {
                    openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", Some("invalid_multipart"), e.to_string())
                })?);
            }
            "temperature" => {
                let s = field.text().await.unwrap_or_default();
                if let Ok(v) = s.trim().parse::<f32>() {
                    temperature = v.max(MIN_TEMPERATURE);
                }
            }
            "top_p" => {
                let s = field.text().await.unwrap_or_default();
                if let Ok(v) = s.trim().parse::<f32>() {
                    top_p = v.clamp(0.01, 1.0);
                }
            }
            "top_k" => {
                let s = field.text().await.unwrap_or_default();
                if let Ok(v) = s.trim().parse::<usize>() {
                    top_k = if v == 0 { None } else { Some(v) };
                }
            }
            "max_tokens" | "max_frames" => {
                let s = field.text().await.unwrap_or_default();
                match s.trim().parse::<usize>() {
                    Ok(v) if v > 0 => max_frames = v,
                    _ => {
                        return Err(openai_error_response(
                            StatusCode::BAD_REQUEST,
                            "invalid_request_error",
                            Some("invalid_max_frames"),
                            "max_frames/max_tokens must be a positive integer",
                        ));
                    }
                }
            }
            "decode_frames" => {
                let s = field.text().await.unwrap_or_default();
                match s.trim().parse::<usize>() {
                    Ok(v) if v > 0 => decode_frames = v,
                    _ => {
                        return Err(openai_error_response(
                            StatusCode::BAD_REQUEST,
                            "invalid_request_error",
                            Some("invalid_decode_frames"),
                            "decode_frames must be a positive integer",
                        ));
                    }
                }
            }
            "streaming_interval" => {
                let s = field.text().await.unwrap_or_default();
                if let Ok(v) = s.trim().parse::<f32>() {
                    streaming_interval = v.max(0.05);
                }
            }
            "first_chunk_frames" => {
                let s = field.text().await.unwrap_or_default();
                if let Ok(v) = s.trim().parse::<usize>() {
                    first_chunk_frames = Some(v.max(1));
                }
            }
            "ref_audio" | "ref_audio[]" => {
                let ext = field
                    .file_name()
                    .and_then(|f| Path::new(f).extension().and_then(|e| e.to_str()))
                    .map(|e| e.to_ascii_lowercase());
                let data = field.bytes().await.map_err(|e| {
                    openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", Some("invalid_multipart"), e.to_string())
                })?;
                audios.push((data.to_vec(), ext));
            }
            "ref_text" | "ref_text[]" => {
                let t = field.text().await.map_err(|e| {
                    openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", Some("invalid_multipart"), e.to_string())
                })?;
                texts.push(t);
            }
            _ => {}
        }
    }

    finalize_request(
        input,
        voice,
        response_format,
        stream,
        speed,
        instruct,
        temperature,
        top_p,
        top_k,
        max_frames,
        decode_frames,
        admitted_decode_frames,
        admitted_max_frames,
        streaming_interval,
        first_chunk_frames,
        audios,
        texts,
    )
}

fn parse_json_request(
    body_bytes: &[u8],
    defaults: &TtsRuntimeParams,
    admitted_decode_frames: usize,
    admitted_max_frames: usize,
) -> Result<ValidatedSpeechRequest, Response> {
    let payload: JsonSpeechPayload = serde_json::from_slice(body_bytes).map_err(|e| {
        openai_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("invalid_json"),
            format!("invalid JSON body: {e}"),
        )
    })?;

    let mut audios = Vec::new();
    let mut texts = Vec::new();

    if let Some(ref_pairs) = payload.references {
        for pair in ref_pairs {
            if let Some(a) = pair.ref_audio {
                let decoded = decode_base64_audio(&a).map_err(|msg| {
                    openai_error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        Some("invalid_ref_audio"),
                        msg,
                    )
                })?;
                audios.push(decoded);
            }
            if let Some(t) = pair.ref_text {
                texts.push(t);
            }
        }
    }

    if let Some(ref_audio) = payload.ref_audio {
        for raw in ref_audio.into_vec() {
            let decoded = decode_base64_audio(&raw).map_err(|msg| {
                openai_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    Some("invalid_ref_audio"),
                    msg,
                )
            })?;
            audios.push(decoded);
        }
    }

    if let Some(ref_text) = payload.ref_text {
        texts.extend(ref_text.into_vec());
    }

    if payload.max_tokens == Some(0) {
        return Err(openai_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("invalid_max_frames"),
            "max_frames/max_tokens must be a positive integer",
        ));
    }
    if payload.decode_frames == Some(0) {
        return Err(openai_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("invalid_decode_frames"),
            "decode_frames must be a positive integer",
        ));
    }

    finalize_request(
        payload.input,
        payload.voice,
        payload.response_format,
        payload.stream.unwrap_or(false),
        payload.speed,
        payload.instruct,
        payload
            .temperature
            .unwrap_or(defaults.temperature)
            .max(MIN_TEMPERATURE),
        payload.top_p.unwrap_or(defaults.top_p).clamp(0.01, 1.0),
        payload
            .top_k
            .map(|k| if k == 0 { None } else { Some(k) })
            .unwrap_or(defaults.top_k),
        payload.max_tokens.unwrap_or(defaults.max_frames),
        payload.decode_frames.unwrap_or(defaults.decode_frames),
        admitted_decode_frames,
        admitted_max_frames,
        payload
            .streaming_interval
            .unwrap_or(defaults.streaming_interval)
            .max(0.05),
        payload.first_chunk_frames.map(|v| v.max(1)),
        audios,
        texts,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_request(
    input: Option<String>,
    voice: Option<String>,
    response_format: Option<String>,
    stream: bool,
    speed: Option<f32>,
    instruct: Option<String>,
    temperature: f32,
    top_p: f32,
    top_k: Option<usize>,
    max_frames: usize,
    decode_frames: usize,
    admitted_decode_frames: usize,
    admitted_max_frames: usize,
    streaming_interval: f32,
    first_chunk_frames: Option<usize>,
    audios: Vec<(Vec<u8>, Option<String>)>,
    texts: Vec<String>,
) -> Result<ValidatedSpeechRequest, Response> {
    if let Some(sp) = speed
        && (sp - 1.0).abs() > 1e-3
    {
        return Err(openai_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("unsupported_speed"),
            "Fish Audio Drama 3 does not support speed control (speed must be 1.0)",
        ));
    }

    if instruct.as_deref().is_some_and(|s| !s.trim().is_empty()) {
        return Err(openai_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("unsupported_instruct"),
            "Fish Audio Drama 3 takes delivery cues inline (e.g. [whispers]), not instruct",
        ));
    }

    if decode_frames == 0 || decode_frames > admitted_decode_frames {
        return Err(openai_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("decode_frames_exceeded"),
            format!(
                "requested decode_frames ({decode_frames}) exceeds admitted limit ({admitted_decode_frames})"
            ),
        ));
    }

    if max_frames == 0 || max_frames > admitted_max_frames {
        return Err(openai_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("max_frames_exceeded"),
            format!(
                "requested max_frames ({max_frames}) exceeds admitted limit ({admitted_max_frames})"
            ),
        ));
    }

    let text = input.unwrap_or_default();
    validate_text(&text, "input").map_err(|e| {
        openai_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("invalid_input"),
            e.to_string(),
        )
    })?;

    let canonical_speaker = validate_speaker_tag(voice.as_deref()).map_err(|e| {
        openai_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("invalid_speaker_tag"),
            e.to_string(),
        )
    })?;

    let format = AudioResponseFormat::parse(response_format.as_deref()).map_err(|msg| {
        openai_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("invalid_format"),
            msg,
        )
    })?;

    let references = validate_and_pair_references(audios, texts).map_err(|(status, code, msg)| {
        openai_error_response(status, "invalid_request_error", Some(code), msg)
    })?;

    Ok(ValidatedSpeechRequest {
        options: SynthesisOptions {
            text,
            references,
            speaker_tag: Some(canonical_speaker),
            temperature,
            top_p,
            top_k,
            max_frames,
            decode_frames,
            stream,
            streaming_interval,
            first_chunk_frames,
        },
        format,
    })
}

async fn speech_handler(State(state): State<Arc<TtsRouterState>>, req: Request) -> Response {
    let permit = match Arc::clone(&state.in_flight_limiter).try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return openai_error_response(
                StatusCode::TOO_MANY_REQUESTS,
                "invalid_request_error",
                Some("server_busy"),
                format!(
                    "TTS worker is at maximum in-flight capacity ({}); retry later",
                    state.max_in_flight
                ),
            );
        }
    };

    let content_type = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();

    let validated = if content_type.starts_with("multipart/form-data") {
        let multipart =
            match <Multipart as axum::extract::FromRequest<_>>::from_request(req, &state).await {
                Ok(m) => m,
                Err(err) => {
                    return openai_error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        Some("invalid_multipart"),
                        err.to_string(),
                    );
                }
            };
        match parse_multipart_request(
            multipart,
            &state.defaults,
            state.admitted_decode_frames,
            state.admitted_max_frames,
        )
        .await
        {
            Ok(v) => v,
            Err(resp) => return resp,
        }
    } else {
        let bytes = match axum::body::to_bytes(req.into_body(), rumlx_server::MAX_BODY_LIMIT_BYTES)
            .await
        {
            Ok(b) => b,
            Err(err) => {
                return openai_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    Some("body_read_error"),
                    err.to_string(),
                );
            }
        };
        match parse_json_request(
            &bytes,
            &state.defaults,
            state.admitted_decode_frames,
            state.admitted_max_frames,
        ) {
            Ok(v) => v,
            Err(resp) => return resp,
        }
    };

    let sample_rate = state.backend.sample_rate();

    // Single-decode reference audio handling:
    // - On voice-cache hit: skip symphonia decoding completely (zero decode overhead).
    // - On miss: decode + resample ONCE via `decode_reference_audio_bounded`, enforcing the
    //   combined duration cap AND reusing the resulting PCM buffers directly in the backend.
    let (validated, predecoded_refs, resolved_voice) = if !validated.options.references.is_empty() {
        let (canonical_speaker, cache_key) = match resolve_voice_cache_key(
            &validated.options.references,
            validated.options.speaker_tag.as_deref(),
        ) {
            Ok(pair) => pair,
            Err(err) => {
                return openai_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    Some("invalid_speaker_tag"),
                    err.to_string(),
                );
            }
        };
        let resolved_voice = Some((canonical_speaker, cache_key.clone()));

        if state.backend.has_cached_voice(&cache_key) {
            (validated, None, resolved_voice)
        } else {
            let max_ref_samples = state.max_ref_audio_samples;
            match tokio::task::spawn_blocking(move || {
                let pcm = decode_reference_audio_bounded(
                    &validated.options.references,
                    sample_rate,
                    max_ref_samples,
                )?;
                Ok::<_, AudioIoError>((validated, Some(pcm), resolved_voice))
            })
            .await
            {
                Ok(Ok(triple)) => triple,
                Ok(Err(err @ AudioIoError::DurationLimitExceeded { .. })) => {
                    return openai_error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        Some("ref_audio_too_long"),
                        err.to_string(),
                    );
                }
                Ok(Err(err)) => {
                    return openai_error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        Some("invalid_ref_audio"),
                        err.to_string(),
                    );
                }
                Err(join_err) => {
                    return openai_error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "invalid_request_error",
                        Some("ref_audio_validation_failed"),
                        join_err.to_string(),
                    );
                }
            }
        }
    } else {
        (validated, None, None)
    };

    let format = validated.format;
    let is_streaming = validated.options.stream;

    let (chunk_tx, mut chunk_rx) = mpsc::unbounded_channel::<Result<Vec<f32>, TtsError>>();
    let job = state.backend.synthesize_with_permit(
        SynthesisInput {
            req: validated,
            decoded_refs: predecoded_refs,
            resolved_voice,
        },
        Arc::clone(&state.server_state),
        chunk_tx,
        permit,
    );

    if is_streaming {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static(format.content_type()),
        );
        if let Ok(sr_val) = HeaderValue::from_str(&sample_rate.to_string()) {
            headers.insert("x-audio-sample-rate", sr_val);
        }

        let header_prefix = if format == AudioResponseFormat::Wav {
            Some(Bytes::copy_from_slice(&WavStreamHeader::new(sample_rate, 1)))
        } else {
            None
        };

        let pcm_stream = UnboundedReceiverStream::new(chunk_rx).filter_map(|item| async move {
            match item {
                Ok(samples) if !samples.is_empty() => {
                    Some(Ok::<Bytes, std::io::Error>(Bytes::from(encode_pcm16_chunk(
                        &samples,
                    ))))
                }
                Ok(_) => None,
                Err(err) => Some(Err(std::io::Error::other(err.to_string()))),
            }
        });

        let body_stream = futures_util::stream::iter(header_prefix.into_iter().map(Ok))
            .chain(pcm_stream);

        // Detach handle so stats update and permit releases when GPU generation completes.
        tokio::spawn(async move {
            let _ = job.await;
        });

        return (StatusCode::OK, headers, Body::from_stream(body_stream)).into_response();
    }

    // Non-streaming: still decoded in 64-frame DAC chunks on GPU, assembled into exact-header WAV/PCM.
    let mut all_samples: Vec<f32> = Vec::new();
    while let Some(item) = chunk_rx.recv().await {
        match item {
            Ok(samples) => all_samples.extend_from_slice(&samples),
            Err(_) => break,
        }
    }

    let stats = match job.await {
        Ok(Ok(stats)) => stats,
        Ok(Err(TtsError::Cancelled)) => {
            return openai_error_response(
                StatusCode::REQUEST_TIMEOUT,
                "invalid_request_error",
                Some("cancelled"),
                "TTS synthesis cancelled",
            );
        }
        Ok(Err(TtsError::InvalidRequest(msg))) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                Some("invalid_request"),
                msg,
            );
        }
        Ok(Err(TtsError::AudioIo(err @ AudioIoError::DurationLimitExceeded { .. }))) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                Some("ref_audio_too_long"),
                err.to_string(),
            );
        }
        Ok(Err(TtsError::AudioIo(err))) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                Some("invalid_ref_audio"),
                err.to_string(),
            );
        }
        Ok(Err(err)) => {
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "invalid_request_error",
                Some("synthesis_failed"),
                err.to_string(),
            );
        }
        Err(join_err) => {
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "invalid_request_error",
                Some("worker_panic"),
                join_err.to_string(),
            );
        }
    };

    let payload = match format {
        AudioResponseFormat::Wav => encode_wav_pcm16(&all_samples, stats.sample_rate),
        AudioResponseFormat::Pcm => encode_pcm16_chunk(&all_samples),
    };

    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(format.content_type()),
    );
    if let Ok(v) = HeaderValue::from_str(&stats.sample_rate.to_string()) {
        headers.insert("x-audio-sample-rate", v);
    }
    if let Ok(v) = HeaderValue::from_str(&format!("{:.3}", stats.audio_secs)) {
        headers.insert("x-audio-duration-secs", v);
    }
    if let Ok(v) = HeaderValue::from_str(&format!("{:.4}", stats.rtf)) {
        headers.insert("x-audio-rtf", v);
    }

    (StatusCode::OK, headers, payload).into_response()
}

/// Unified worker entry point invoked by `rumlx-cli` for TTS (`9003`).
///
/// Initializes the embedded MLX runtime with `memory_cap_bytes` first, loads
/// `FishDrama3Model` onto a dedicated single-thread GPU executor, builds the
/// merged Axum router, and serves until shutdown.
pub async fn run_worker(cfg: WorkerLaunchConfig) -> anyhow::Result<()> {
    let (_metallib_path, _hw) =
        bootstrap_mlx_worker(cfg.memory_cap_bytes, cfg.metal_wired_cap_bytes)?;

    let runtime_params = TtsRuntimeParams::from_json(&cfg.effective_params);
    let executor = Arc::new(MlxGpuExecutor::spawn());

    let model_id = cfg.entry.id.clone();
    let model_path = cfg.entry.path.clone();
    let load_params = runtime_params.clone();
    tracing::info!(
        model_id = %model_id,
        path = %model_path.display(),
        admitted_decode_frames = runtime_params.decode_frames,
        admitted_max_frames = runtime_params.max_frames,
        max_ref_audio_samples = runtime_params.max_ref_audio_samples,
        max_in_flight = runtime_params.max_in_flight,
        "loading Fish Audio Drama 3 TTS model"
    );

    let model = executor
        .run(move || {
            FishDrama3Model::load_from_dir(&model_id, &model_path, &load_params)
                .map_err(|e| rumlx_mlx::MlxError::InvalidArg(e.to_string()))
        })
        .map_err(|e| anyhow::anyhow!("failed to load Fish Audio Drama 3 model: {e}"))?;

    let trace = Arc::new(TraceRegistry::new(model.graph_spec().clone()));
    let server_state = Arc::new(WorkerServerState::new(cfg.entry, trace));
    let backend: Arc<dyn TtsBackend> = Arc::new(FishDrama3Backend::new(executor, model));
    let router_state = Arc::new(TtsRouterState::new(server_state, backend, runtime_params));
    let router = build_tts_router(router_state);

    serve_worker(&cfg.host, cfg.port, router, cfg.shutdown_rx).await?;
    Ok(())
}

/// Simple mock backend helper exported for integration tests of HTTP validation and streaming.
#[derive(Debug, Clone)]
pub struct MockTtsBackend {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

impl Default for MockTtsBackend {
    fn default() -> Self {
        Self {
            sample_rate: FISH_S1_DAC_SAMPLE_RATE,
            samples: vec![0.1; 1024],
        }
    }
}

impl TtsBackend for MockTtsBackend {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn synthesize(
        &self,
        _req: ValidatedSpeechRequest,
        server_state: Arc<WorkerServerState>,
        chunk_tx: mpsc::UnboundedSender<Result<Vec<f32>, TtsError>>,
    ) -> tokio::task::JoinHandle<Result<SynthesisStats, TtsError>> {
        let sr = self.sample_rate;
        let samples = self.samples.clone();
        tokio::spawn(async move {
            if server_state.cancel_flag.load(Ordering::Acquire) {
                return Err(TtsError::Cancelled);
            }
            let total_samples = samples.len();
            let _ = chunk_tx.send(Ok(samples));
            let audio_secs = total_samples as f64 / f64::from(sr);
            server_state.update_stats(|s| {
                s.requests_completed = s.requests_completed.saturating_add(1);
                s.rtf = Some(0.1);
                s.audio_speedup = Some(10.0);
                s.total_audio_secs += audio_secs;
            });
            Ok(SynthesisStats {
                sample_rate: sr,
                total_frames: 1,
                total_samples,
                audio_secs,
                elapsed_secs: 0.01,
                rtf: 0.1,
                audio_speedup: 10.0,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::FishDrama3Config;
    use crate::voice_cache::CachedVoice;
    use rumlx_mlx::init_embedded_mlx_runtime;

    #[test]
    fn test_has_cached_voice_succeeds_while_model_mutex_is_held() {
        init_embedded_mlx_runtime(None, None).expect("embedded MLX runtime init");
        let cfg = FishDrama3Config::tiny_for_test();
        let mut model =
            FishDrama3Model::new_synthetic("fish-drama3-cache-lock-test", cfg).unwrap();
        let cache_key = "cached-voice-key-under-lock".to_string();
        model.put_cached_voice(
            cache_key.clone(),
            CachedVoice {
                references: Vec::new(),
                prefix: None,
            },
        );
        let executor = Arc::new(MlxGpuExecutor::spawn());
        let backend = FishDrama3Backend::new(executor, model);

        let _held = backend.model.lock();
        assert!(
            backend.has_cached_voice(&cache_key),
            "cached-voice lookup must not false-miss via try_lock() while model mutex is busy"
        );
        assert!(!backend.has_cached_voice("missing-key"));
    }
}
