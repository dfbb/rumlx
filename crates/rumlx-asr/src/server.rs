//! OpenAI-compatible HTTP router (`POST /v1/audio/transcriptions`) and dedicated
//! single-thread MLX GPU actor backend for `rumlx-asr`.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{self, Sender};
use std::thread::{self, JoinHandle};

use async_trait::async_trait;
use axum::extract::{Multipart, Request, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use rumlx_audio_io::AudioIoError;
use rumlx_core::{ModelGraphSpec, ProgressSnapshot};
use rumlx_server::{WorkerServerState, build_base_router};
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot};

use crate::config::{
    AsrError, DEFAULT_ASR_MAX_IN_FLIGHT, DEFAULT_MAX_AUDIO_MONO_SAMPLES, DEFAULT_TRANSCRIPT_MODE,
};
use crate::model::{
    CohereAsrModel, TranscribeOptions, TranscriptionOutput, validate_language,
    validate_transcript_mode,
};

/// Default request parameter overrides read from frozen `effective_params` JSON.
#[derive(Debug, Clone)]
pub struct AsrServerDefaults {
    pub language: String,
    pub transcript_mode: String,
    pub word_timestamps: bool,
    pub max_tokens: usize,
    pub max_audio_samples: usize,
    pub max_in_flight: usize,
}

impl Default for AsrServerDefaults {
    fn default() -> Self {
        Self {
            language: "auto".to_string(),
            transcript_mode: DEFAULT_TRANSCRIPT_MODE.to_string(),
            word_timestamps: false,
            max_tokens: 1024,
            max_audio_samples: DEFAULT_MAX_AUDIO_MONO_SAMPLES,
            max_in_flight: DEFAULT_ASR_MAX_IN_FLIGHT,
        }
    }
}

impl AsrServerDefaults {
    pub fn from_params(params: &Value) -> Self {
        let mut d = Self::default();
        if let Some(lang) = params.get("language").and_then(Value::as_str)
            && let Ok(valid) = validate_language(Some(lang))
        {
            d.language = valid;
        }
        if let Some(mode) = params.get("transcript_mode").and_then(Value::as_str)
            && let Ok(valid) = validate_transcript_mode(Some(mode), DEFAULT_TRANSCRIPT_MODE)
        {
            d.transcript_mode = valid;
        }
        if let Some(wt) = params.get("word_timestamps").and_then(Value::as_bool) {
            d.word_timestamps = wt;
        }
        if let Some(mt) = params.get("max_tokens").and_then(Value::as_u64)
            && mt > 0
        {
            d.max_tokens = mt as usize;
        }
        if let Some(max_secs) = params.get("max_audio_secs").and_then(Value::as_u64)
            && max_secs > 0
        {
            let samples = (max_secs as usize).saturating_mul(16_000);
            d.max_audio_samples = samples.clamp(16_000, DEFAULT_MAX_AUDIO_MONO_SAMPLES);
        }
        if let Some(max_samples) = params.get("max_audio_samples").and_then(Value::as_u64)
            && max_samples > 0
        {
            d.max_audio_samples = (max_samples as usize).clamp(1, DEFAULT_MAX_AUDIO_MONO_SAMPLES);
        }
        if let Some(mif) = params.get("max_in_flight").and_then(Value::as_u64)
            && mif > 0
        {
            d.max_in_flight = (mif as usize).clamp(1, 16);
        }
        d
    }
}

/// Async transcription backend interface allowing HTTP routing tests to use a
/// lightweight mock backend while production dispatches to the dedicated MLX GPU thread.
#[async_trait]
pub trait AsrBackend: Send + Sync {
    async fn transcribe(
        &self,
        audio_bytes: Vec<u8>,
        hint_ext: Option<String>,
        opts: TranscribeOptions,
        base_state: Arc<WorkerServerState>,
    ) -> Result<TranscriptionOutput, AsrError>;

    /// Dispatches transcription while taking ownership of the concurrency `permit`,
    /// holding it until the underlying GPU execution finishes (even if the caller drops).
    async fn transcribe_with_permit(
        &self,
        audio_bytes: Vec<u8>,
        hint_ext: Option<String>,
        opts: TranscribeOptions,
        base_state: Arc<WorkerServerState>,
        permit: OwnedSemaphorePermit,
    ) -> Result<TranscriptionOutput, AsrError> {
        let _permit = permit;
        self.transcribe(audio_bytes, hint_ext, opts, base_state).await
    }

    fn supports_word_timestamps(&self) -> bool;

    fn defaults(&self) -> &AsrServerDefaults;
}

struct TranscribeJob {
    audio_bytes: Vec<u8>,
    hint_ext: Option<String>,
    opts: TranscribeOptions,
    base_state: Arc<WorkerServerState>,
    reply_tx: oneshot::Sender<Result<TranscriptionOutput, AsrError>>,
    _permit: Option<OwnedSemaphorePermit>,
}

/// Dedicated single-OS-thread MLX GPU actor owning [`CohereAsrModel`].
///
/// Guarantees every MLX tensor/stream operation runs serialized on the same OS
/// thread so async Axum handlers never race on Metal command buffers.
pub struct CohereAsrBackend {
    tx: Option<Sender<TranscribeJob>>,
    handle: Option<JoinHandle<()>>,
    supports_word_timestamps: bool,
    graph_spec: ModelGraphSpec,
    defaults: AsrServerDefaults,
}

impl CohereAsrBackend {
    /// Spawns the dedicated GPU thread, loads [`CohereAsrModel`] directly on that thread,
    /// and returns once the model weights and tokenizer are ready.
    pub fn spawn_load(
        model_dir: PathBuf,
        model_id: String,
        defaults: AsrServerDefaults,
    ) -> Result<Self, AsrError> {
        let (tx, rx) = mpsc::channel::<TranscribeJob>();
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(ModelGraphSpec, bool), AsrError>>(1);

        let max_audio_samples = defaults.max_audio_samples.max(1);
        let handle = thread::Builder::new()
            .name("rumlx-asr-gpu".to_string())
            .spawn(move || {
                let model = match CohereAsrModel::load(&model_dir, &model_id) {
                    Ok(m) => {
                        let m = m.with_max_audio_samples(max_audio_samples);
                        let meta = (m.graph_spec.clone(), m.supports_word_timestamps());
                        let _ = init_tx.send(Ok(meta));
                        m
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };

                while let Ok(job) = rx.recv() {
                    let TranscribeJob {
                        audio_bytes,
                        hint_ext,
                        opts,
                        base_state: base,
                        reply_tx,
                        _permit,
                    } = job;
                    base.reset_cancel();
                    let progress_state = Arc::clone(&base);
                    let progress_cb = move |done: usize, total: usize| {
                        progress_state.set_progress(ProgressSnapshot::in_progress(
                            "transcribing",
                            done,
                            total,
                            Some(format!("chunk {done}/{total}")),
                        ));
                    };

                    let res = model.transcribe_owned_bytes(
                        audio_bytes,
                        hint_ext.as_deref(),
                        &opts,
                        Some(base.trace.as_ref()),
                        Some(base.cancel_flag.as_ref()),
                        Some(&progress_cb),
                    );
                    base.set_progress(ProgressSnapshot::idle());
                    let _ = reply_tx.send(res);
                    drop(_permit);
                }
            })
            .map_err(|e| AsrError::Config(format!("failed to spawn ASR GPU thread: {e}")))?;

        let (graph_spec, supports_word_timestamps) = init_rx
            .recv()
            .map_err(|_| AsrError::Config("ASR GPU thread terminated during model load".into()))??;

        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
            supports_word_timestamps,
            graph_spec,
            defaults,
        })
    }

    pub fn graph_spec(&self) -> &ModelGraphSpec {
        &self.graph_spec
    }
}

impl Drop for CohereAsrBackend {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl CohereAsrBackend {
    async fn enqueue_job(
        &self,
        audio_bytes: Vec<u8>,
        hint_ext: Option<String>,
        opts: TranscribeOptions,
        base_state: Arc<WorkerServerState>,
        permit: Option<OwnedSemaphorePermit>,
    ) -> Result<TranscriptionOutput, AsrError> {
        let tx = self
            .tx
            .as_ref()
            .ok_or_else(|| AsrError::Config("ASR GPU backend is shut down".into()))?;
        let (reply_tx, reply_rx) = oneshot::channel();
        tx.send(TranscribeJob {
            audio_bytes,
            hint_ext,
            opts,
            base_state,
            reply_tx,
            _permit: permit,
        })
        .map_err(|_| AsrError::Config("ASR GPU thread closed".into()))?;

        reply_rx
            .await
            .map_err(|_| AsrError::Config("ASR GPU thread dropped response channel".into()))?
    }
}

#[async_trait]
impl AsrBackend for CohereAsrBackend {
    async fn transcribe(
        &self,
        audio_bytes: Vec<u8>,
        hint_ext: Option<String>,
        opts: TranscribeOptions,
        base_state: Arc<WorkerServerState>,
    ) -> Result<TranscriptionOutput, AsrError> {
        self.enqueue_job(audio_bytes, hint_ext, opts, base_state, None)
            .await
    }

    async fn transcribe_with_permit(
        &self,
        audio_bytes: Vec<u8>,
        hint_ext: Option<String>,
        opts: TranscribeOptions,
        base_state: Arc<WorkerServerState>,
        permit: OwnedSemaphorePermit,
    ) -> Result<TranscriptionOutput, AsrError> {
        self.enqueue_job(audio_bytes, hint_ext, opts, base_state, Some(permit))
            .await
    }

    fn supports_word_timestamps(&self) -> bool {
        self.supports_word_timestamps
    }

    fn defaults(&self) -> &AsrServerDefaults {
        &self.defaults
    }
}

/// Shared state mounted on ASR routes.
pub struct AsrRouterState {
    pub backend: Arc<dyn AsrBackend>,
    pub base: Arc<WorkerServerState>,
    pub in_flight_limiter: Arc<Semaphore>,
    pub max_in_flight: usize,
}

/// Builds the complete ASR worker HTTP [`Router`]:
/// - OpenAI-compatible `POST /v1/audio/transcriptions` (multipart file upload, `language`,
///   `transcript_mode: verbatim|clean`, `response_format`, `timestamp_granularities`)
/// - Merged shared worker routes from [`rumlx_server::build_base_router`]
///   (`/health`, `/v1/models`, `/api/stats`, `/api/progress`, `/api/cancel`, `/api/graph`,
///   `/api/trace`, `/api/trace/stream`, `/api/trace/reset`).
pub fn build_asr_router(
    backend: Arc<dyn AsrBackend>,
    base_state: Arc<WorkerServerState>,
) -> Router {
    let max_in_flight = backend.defaults().max_in_flight.max(1);
    let asr_state = Arc::new(AsrRouterState {
        backend,
        base: Arc::clone(&base_state),
        in_flight_limiter: Arc::new(Semaphore::new(max_in_flight)),
        max_in_flight,
    });

    let asr_routes = Router::new()
        .route("/v1/audio/transcriptions", post(transcriptions_handler))
        .with_state(asr_state);

    build_base_router(base_state).merge(asr_routes)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResponseFormat {
    Json,
    VerboseJson,
    Text,
    Srt,
    Vtt,
}

impl ResponseFormat {
    fn parse(s: &str) -> Result<Self, AsrError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "json" => Ok(Self::Json),
            "verbose_json" => Ok(Self::VerboseJson),
            "text" => Ok(Self::Text),
            "srt" => Ok(Self::Srt),
            "vtt" => Ok(Self::Vtt),
            other => Err(AsrError::InvalidArg(format!(
                "unsupported response_format '{other}'; expected json, verbose_json, text, srt, or vtt"
            ))),
        }
    }
}

struct ActiveRequestGuard {
    base: Arc<WorkerServerState>,
}

impl ActiveRequestGuard {
    fn enter(base: Arc<WorkerServerState>) -> Self {
        base.update_stats(|s| {
            s.requests_active = s.requests_active.saturating_add(1);
        });
        Self { base }
    }
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        self.base.update_stats(|s| {
            s.requests_active = s.requests_active.saturating_sub(1);
        });
    }
}

fn api_error(status: StatusCode, error_type: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": error_type,
            }
        })),
    )
        .into_response()
}

fn parse_granularities(raw: &str, out: &mut Vec<String>) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    if trimmed.starts_with('[')
        && let Ok(arr) = serde_json::from_str::<Vec<String>>(trimmed)
    {
        for item in arr {
            let v = item.trim().to_ascii_lowercase();
            if !v.is_empty() {
                out.push(v);
            }
        }
        return;
    }
    for part in trimmed.split(',') {
        let v = part.trim().to_ascii_lowercase();
        if !v.is_empty() {
            out.push(v);
        }
    }
}

fn parse_bool_field(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

async fn transcriptions_handler(
    State(state): State<Arc<AsrRouterState>>,
    req: Request,
) -> Response {
    let permit = match Arc::clone(&state.in_flight_limiter).try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return api_error(
                StatusCode::TOO_MANY_REQUESTS,
                "server_busy",
                format!(
                    "ASR worker is at maximum in-flight capacity ({}); retry later",
                    state.max_in_flight
                ),
            );
        }
    };

    let mut multipart =
        match <Multipart as axum::extract::FromRequest<_>>::from_request(req, &state).await {
            Ok(m) => m,
            Err(err) => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!("invalid multipart request: {err}"),
                );
            }
        };

    let defaults = state.backend.defaults().clone();

    let mut file_bytes: Option<Vec<u8>> = None;
    let mut hint_ext: Option<String> = None;
    let mut language: Option<String> = None;
    let mut transcript_mode: Option<String> = None;
    let mut response_format_raw: Option<String> = None;
    let mut granularities: Vec<String> = Vec::new();
    let mut explicit_word_timestamps: Option<bool> = None;
    let mut max_tokens: usize = defaults.max_tokens;

    loop {
        let next = match multipart.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(err) => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!("invalid multipart payload: {err}"),
                );
            }
        };

        let name = next.name().unwrap_or_default().to_string();
        if name == "file" {
            if let Some(fname) = next.file_name()
                && let Some(ext) = std::path::Path::new(fname)
                    .extension()
                    .and_then(|s| s.to_str())
            {
                hint_ext = Some(ext.to_ascii_lowercase());
            }
            match next.bytes().await {
                Ok(bytes) => file_bytes = Some(bytes.to_vec()),
                Err(err) => {
                    return api_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        format!("failed to read audio file bytes: {err}"),
                    );
                }
            }
            continue;
        }

        let text = match next.text().await {
            Ok(t) => t,
            Err(err) => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!("failed to read multipart field '{name}': {err}"),
                );
            }
        };

        match name.as_str() {
            "language" => language = Some(text),
            "transcript_mode" => transcript_mode = Some(text),
            "response_format" => response_format_raw = Some(text),
            "timestamp_granularities" | "timestamp_granularities[]" => {
                parse_granularities(&text, &mut granularities);
            }
            "word_timestamps" => {
                explicit_word_timestamps = parse_bool_field(&text);
            }
            "max_tokens" => match text.trim().parse::<usize>() {
                Ok(v) if v > 0 => max_tokens = v,
                _ => {
                    return api_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "max_tokens must be a positive integer",
                    );
                }
            },
            // Standard OpenAI fields accepted for compatibility
            "model" | "prompt" | "temperature" => {}
            _ => {}
        }
    }

    let audio_bytes = match file_bytes {
        Some(bytes) if !bytes.is_empty() => bytes,
        _ => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "missing or empty required multipart field 'file'",
            );
        }
    };

    let lang = match validate_language(language.as_deref().or(Some(defaults.language.as_str()))) {
        Ok(l) => l,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };

    let mode = match validate_transcript_mode(
        transcript_mode.as_deref(),
        &defaults.transcript_mode,
    ) {
        Ok(m) => m,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };

    let response_format = match ResponseFormat::parse(response_format_raw.as_deref().unwrap_or("json")) {
        Ok(f) => f,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };

    for g in &granularities {
        if g != "word" && g != "segment" {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("unsupported timestamp_granularity '{g}'; expected 'word' or 'segment'"),
            );
        }
    }

    let requested_word_granularity = granularities.iter().any(|g| g == "word");
    let requested_segment_granularity = granularities.iter().any(|g| g == "segment");
    let word_timestamps = explicit_word_timestamps
        .unwrap_or(requested_word_granularity || defaults.word_timestamps);

    if word_timestamps && !state.backend.supports_word_timestamps() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "unsupported_capability",
            "word timestamps are not supported by the loaded ASR checkpoint",
        );
    }

    let opts = TranscribeOptions {
        language: lang,
        transcript_mode: mode,
        max_tokens,
        word_timestamps,
    };

    let _active_guard = ActiveRequestGuard::enter(Arc::clone(&state.base));

    let output = match state
        .backend
        .transcribe_with_permit(audio_bytes, hint_ext, opts, Arc::clone(&state.base), permit)
        .await
    {
        Ok(out) => out,
        Err(AsrError::InvalidArg(msg)) => {
            return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
        Err(AsrError::UnsupportedCapability(msg)) => {
            return api_error(StatusCode::BAD_REQUEST, "unsupported_capability", msg);
        }
        Err(AsrError::AudioIo(err @ AudioIoError::DurationLimitExceeded { .. })) => {
            return api_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "audio_duration_exceeded",
                err.to_string(),
            );
        }
        Err(AsrError::AudioIo(err)) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_audio_error",
                err.to_string(),
            );
        }
        Err(AsrError::Cancelled) => {
            return api_error(
                StatusCode::from_u16(499).unwrap_or(StatusCode::CONFLICT),
                "cancelled",
                "transcription cancelled",
            );
        }
        Err(err) => {
            tracing::error!(error = %err, "ASR transcription failed");
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                err.to_string(),
            );
        }
    };

    // Update worker `/api/stats` throughput & cumulative audio metrics
    state.base.update_stats(|s| {
        s.requests_completed = s.requests_completed.saturating_add(1);
        s.total_audio_secs += output.duration_secs;
        if output.duration_secs > 0.0 && output.elapsed_secs > 0.0 {
            s.rtf = Some(output.rtf);
            s.audio_speedup = Some(output.audio_speedup);
        }
        s.prompt_tokens = s.prompt_tokens.saturating_add(output.prompt_tokens as u64);
        s.completion_tokens = s
            .completion_tokens
            .saturating_add(output.generation_tokens as u64);
        s.total_tokens = s
            .total_tokens
            .saturating_add((output.prompt_tokens + output.generation_tokens) as u64);
    });

    match response_format {
        ResponseFormat::Json => {
            let mut body = json!({
                "text": output.text,
            });
            if let Some(obj) = body.as_object_mut() {
                if requested_word_granularity || explicit_word_timestamps == Some(true) {
                    obj.insert("words".to_string(), json!(output.words));
                }
                if requested_segment_granularity {
                    obj.insert("segments".to_string(), json!(output.segments));
                }
            }
            (StatusCode::OK, Json(body)).into_response()
        }
        ResponseFormat::VerboseJson => {
            let body = json!({
                "task": "transcribe",
                "language": output.language,
                "transcript_mode": output.transcript_mode,
                "duration": output.duration_secs,
                "text": output.text,
                "segments": output.segments,
                "words": output.words,
                "rtf": output.rtf,
                "audio_speedup": output.audio_speedup,
            });
            (StatusCode::OK, Json(body)).into_response()
        }
        ResponseFormat::Text => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            output.text,
        )
            .into_response(),
        ResponseFormat::Srt => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            format_srt(&output),
        )
            .into_response(),
        ResponseFormat::Vtt => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/vtt; charset=utf-8")],
            format_vtt(&output),
        )
            .into_response(),
    }
}

fn format_timestamp(secs: f64, millis_sep: char) -> String {
    let total_ms = (secs.max(0.0) * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let total_m = total_s / 60;
    let m = total_m % 60;
    let h = total_m / 60;
    format!("{h:02}:{m:02}:{s:02}{millis_sep}{ms:03}")
}

fn format_srt(output: &TranscriptionOutput) -> String {
    let mut out = String::new();
    for (idx, seg) in output.segments.iter().enumerate() {
        let text = seg.text.trim();
        if text.is_empty() {
            continue;
        }
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            idx + 1,
            format_timestamp(seg.start, ','),
            format_timestamp(seg.end, ','),
            text
        ));
    }
    out
}

fn format_vtt(output: &TranscriptionOutput) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for seg in &output.segments {
        let text = seg.text.trim();
        if text.is_empty() {
            continue;
        }
        out.push_str(&format!(
            "{} --> {}\n{}\n\n",
            format_timestamp(seg.start, '.'),
            format_timestamp(seg.end, '.'),
            text
        ));
    }
    out
}
