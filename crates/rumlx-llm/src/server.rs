//! OpenAI-compatible HTTP router (`POST /v1/chat/completions`) and worker entrypoint
//! [`run_worker`] for `rumlx-llm` (port `9001`).

use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{Path as AxumPath, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use base64::Engine as _;
use futures::stream::Stream;
use rumlx_core::TraceRegistry;
use rumlx_mlx::MlxGpuExecutor;
use rumlx_server::{
    WorkerLaunchConfig, WorkerServerState, build_base_router, openai_error_response, serve_worker,
};
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::config::{LlmEffectiveParams, LlmFactory};
use crate::models::{load_llm_model, plan_runtime_memory_caps_for_entry};
use crate::scheduler::{ChatGenerationRequest, GenerationEvent, LlmEngine, SamplingParams};
use crate::tokenizer::{
    ChatMessage, ChatOptions, ChatPart, ChatRole, ChatToolCall, ParsedToolCall, Qwen4Tokenizer,
    ReasoningEffort, ToolDefinition,
};

// ============================================================================
// OpenAI Chat Completions Request Schema
// ============================================================================

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<OpenAiMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_context_size: Option<usize>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopParam>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub preserve_thinking: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StopParam {
    Single(String),
    Multiple(Vec<String>),
}

impl StopParam {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => vec![s],
            Self::Multiple(v) => v,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct OpenAiMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

// ============================================================================
// Router Builder & Handler
// ============================================================================

/// Builds the complete `rumlx-llm` worker HTTP router:
/// - `POST /v1/chat/completions` (OpenAI SSE streaming + non-streaming, reasoning/thinking,
///   tool calls, and optional vision image input governed by `effective_params["language_only"]`)
/// - `POST /api/cancel/{request_id}` (per-request cancellation isolation, P0-13)
/// - Merged with `rumlx_server::build_base_router` (`/health`, `/v1/models`, `/api/stats`,
///   `/api/progress`, `/api/cancel`, `/api/graph`, `/api/trace`, `/api/trace/stream`, `/api/trace/reset`).
pub fn build_llm_router(engine: Arc<LlmEngine>, base_state: Arc<WorkerServerState>) -> Router {
    let llm_routes = Router::new()
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/api/cancel/{request_id}", post(cancel_request_handler))
        .with_state(engine);
    llm_routes.merge(build_base_router(base_state))
}

async fn cancel_request_handler(
    State(engine): State<Arc<LlmEngine>>,
    AxumPath(request_id): AxumPath<String>,
) -> impl IntoResponse {
    let cancelled = engine.cancel_request(&request_id);
    Json(json!({
        "request_id": request_id,
        "cancelled": cancelled,
    }))
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn resolve_openai_finish_reason(raw_reason: &str, has_tool_calls: bool) -> String {
    if has_tool_calls && raw_reason == "stop" {
        "tool_calls".to_string()
    } else {
        raw_reason.to_string()
    }
}

fn decode_image_url(url: &str) -> Result<Vec<u8>, String> {
    if let Some(rest) = url.strip_prefix("data:") {
        let Some((_meta, b64)) = rest.split_once(";base64,") else {
            return Err("data URI image_url must be base64 encoded".into());
        };
        let cleaned: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
        return base64::engine::general_purpose::STANDARD
            .decode(cleaned)
            .map_err(|e| format!("invalid base64 image payload: {e}"));
    }
    if let Some(path) = url.strip_prefix("file://") {
        return std::fs::read(path).map_err(|e| format!("failed to read local image {path}: {e}"));
    }
    Err("only base64 data:image/...;base64,... or file:// image_url is supported offline".into())
}

fn parse_openai_request(
    req: ChatCompletionRequest,
    max_context: usize,
) -> Result<ChatGenerationRequest, String> {
    if req.messages.is_empty() {
        return Err("messages must be non-empty".into());
    }

    let mut messages = Vec::with_capacity(req.messages.len());
    let mut raw_images = Vec::new();

    for m in req.messages {
        let role = match m.role.trim().to_ascii_lowercase().as_str() {
            "system" => ChatRole::System,
            "developer" => ChatRole::Developer,
            "user" => ChatRole::User,
            "assistant" => ChatRole::Assistant,
            "tool" => ChatRole::Tool,
            other => return Err(format!("unsupported message role '{other}'")),
        };

        let mut parts = Vec::new();
        match m.content {
            None | Some(Value::Null) => {}
            Some(Value::String(s)) => {
                if !s.is_empty() {
                    parts.push(ChatPart::Text(s));
                }
            }
            Some(Value::Array(items)) => {
                for item in items {
                    let typ = item
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or("text");
                    match typ {
                        "text" | "input_text" => {
                            if let Some(t) = item.get("text").and_then(Value::as_str)
                                && !t.is_empty()
                            {
                                parts.push(ChatPart::Text(t.to_string()));
                            }
                        }
                        "image_url" | "input_image" => {
                            let url = item
                                .get("image_url")
                                .and_then(|v| {
                                    v.as_str().or_else(|| v.get("url").and_then(Value::as_str))
                                })
                                .or_else(|| item.get("url").and_then(Value::as_str))
                                .ok_or_else(|| "image_url content part missing url".to_string())?;
                            let bytes = decode_image_url(url)?;
                            raw_images.push(bytes);
                            parts.push(ChatPart::Image { num_tokens: 0 });
                        }
                        _ => {}
                    }
                }
            }
            Some(other) => {
                parts.push(ChatPart::Text(other.to_string()));
            }
        }

        let mut parsed_tool_calls = Vec::new();
        if let Some(raw_calls) = m.tool_calls {
            for raw in raw_calls {
                let func = raw.get("function").unwrap_or(&raw);
                if let Some(name) = func.get("name").and_then(Value::as_str) {
                    let id = raw.get("id").and_then(Value::as_str).map(String::from);
                    let arguments = func
                        .get("arguments")
                        .cloned()
                        .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
                    parsed_tool_calls.push(ChatToolCall {
                        id,
                        name: name.to_string(),
                        arguments,
                    });
                }
            }
        }

        messages.push(ChatMessage {
            role,
            parts,
            reasoning_content: m.reasoning_content,
            tool_calls: parsed_tool_calls,
            tool_call_id: m.tool_call_id,
            name: m.name,
        });
    }

    let mut tools = Vec::new();
    if let Some(raw_tools) = req.tools {
        for t in raw_tools {
            let func = t.get("function").unwrap_or(&t);
            if let Some(name) = func.get("name").and_then(Value::as_str) {
                tools.push(ToolDefinition {
                    name: name.to_string(),
                    description: func
                        .get("description")
                        .and_then(Value::as_str)
                        .map(String::from),
                    parameters: func.get("parameters").cloned(),
                });
            }
        }
    }

    let enable_thinking = req.enable_thinking.or_else(|| {
        req.chat_template_kwargs
            .as_ref()
            .and_then(|v| v.get("enable_thinking"))
            .and_then(Value::as_bool)
    });
    let reasoning_effort = match req.reasoning_effort {
        Some(ref s) => Some(s.parse::<ReasoningEffort>().map_err(|e| e.to_string())?),
        None => None,
    };

    let preserve_thinking = req.preserve_thinking.or_else(|| {
        req.chat_template_kwargs
            .as_ref()
            .and_then(|v| v.get("preserve_thinking"))
            .and_then(Value::as_bool)
    });

    let requested_max = req.max_completion_tokens.or(req.max_tokens);
    if requested_max == Some(0) {
        return Err("max_tokens / max_completion_tokens must be at least 1".into());
    }

    let sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(0.7).max(0.0),
        top_p: req.top_p.unwrap_or(0.95).clamp(0.0, 1.0),
        top_k: req.top_k.unwrap_or(20),
        min_p: req.min_p.unwrap_or(0.0).clamp(0.0, 1.0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0).max(0.1),
        presence_penalty: req.presence_penalty.unwrap_or(0.0),
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
        repetition_context_size: req.repetition_context_size.unwrap_or(0),
        max_tokens: requested_max.unwrap_or(max_context).min(max_context),
        seed: req.seed,
        // Stop tokens are supplied by the active model's `ModelChatAdapter::stop_token_ids()`
        // in the scheduler — never hardcode Qwen4 IDs (`248046`/`248044`) in the HTTP layer.
        stop_token_ids: Vec::new(),
        stop_sequences: req.stop.map(StopParam::into_vec).unwrap_or_default(),
    };

    Ok(ChatGenerationRequest {
        messages,
        raw_images,
        tools,
        chat_options: ChatOptions {
            add_generation_prompt: true,
            enable_thinking,
            reasoning_effort,
            preserve_thinking: preserve_thinking.unwrap_or(true),
            reorder_tool_results: true,
        },
        sampling,
    })
}

fn format_tool_calls_openai(calls: &[ParsedToolCall]) -> Vec<Value> {
    calls
        .iter()
        .enumerate()
        .map(|(i, tc)| {
            json!({
                "index": i,
                "id": format!("call_{}", Uuid::new_v4().simple()),
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into()),
                }
            })
        })
        .collect()
}

async fn chat_completions_handler(
    State(engine): State<Arc<LlmEngine>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let stream_mode = req.stream;
    let model_name = req
        .model
        .clone()
        .unwrap_or_else(|| engine.base_state.entry.id.clone());

    let parsed = match parse_openai_request(req, engine.params.max_context) {
        Ok(p) => p,
        Err(msg) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                None,
                msg,
            );
        }
    };

    if !parsed.raw_images.is_empty() && !engine.has_vision() {
        return openai_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            None,
            "Vision image inputs are not supported when language_only=true or vision_tower is absent",
        );
    }

    let completion_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = unix_timestamp();

    let rx = match engine.submit_chat_with_id(completion_id.clone(), parsed).await {
        Ok(rx) => rx,
        Err(msg) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                None,
                msg,
            );
        }
    };
    let cancel_guard = CancelOnDrop::new(Arc::clone(&engine), completion_id.clone());

    if stream_mode {
        let sse_stream =
            build_sse_stream_with_cancel(rx, completion_id, created, model_name, Some(cancel_guard));
        Sse::new(sse_stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        collect_non_streaming_response(rx, completion_id, created, model_name, Some(cancel_guard))
            .await
    }
}

async fn collect_non_streaming_response(
    mut rx: tokio::sync::mpsc::UnboundedReceiver<GenerationEvent>,
    completion_id: String,
    created: u64,
    model_name: String,
    mut cancel_guard: Option<CancelOnDrop>,
) -> Response {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut summary = None;

    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::Delta(d) => {
                reasoning.push_str(&d.reasoning_delta);
                content.push_str(&d.content_delta);
                tool_calls.extend(d.tool_calls);
            }
            GenerationEvent::Finished(s) => {
                if let Some(guard) = cancel_guard.as_mut() {
                    guard.disarm();
                }
                summary = Some(s);
                break;
            }
            GenerationEvent::Error(err) => {
                if let Some(guard) = cancel_guard.as_mut() {
                    guard.disarm();
                }
                return openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    None,
                    err,
                );
            }
        }
    }

    let Some(summary) = summary else {
        return openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            None,
            "generation terminated unexpectedly before completion",
        );
    };
    let finish_reason = resolve_openai_finish_reason(&summary.finish_reason, !tool_calls.is_empty());

    let mut msg_obj = serde_json::Map::new();
    msg_obj.insert("role".into(), json!("assistant"));
    msg_obj.insert(
        "content".into(),
        if content.is_empty() && !tool_calls.is_empty() {
            Value::Null
        } else {
            json!(content)
        },
    );
    if !reasoning.is_empty() {
        msg_obj.insert("reasoning_content".into(), json!(reasoning));
    }
    if !tool_calls.is_empty() {
        msg_obj.insert("tool_calls".into(), json!(format_tool_calls_openai(&tool_calls)));
    }

    let (prompt_tokens, cached_tokens, completion_tokens) =
        (summary.prompt_tokens, summary.cached_tokens, summary.completion_tokens);

    Json(json!({
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": Value::Object(msg_obj),
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {
                "cached_tokens": cached_tokens,
            }
        }
    }))
    .into_response()
}

struct CancelOnDrop {
    engine: Arc<LlmEngine>,
    request_id: String,
    armed: bool,
}

impl CancelOnDrop {
    fn new(engine: Arc<LlmEngine>, request_id: String) -> Self {
        Self {
            engine,
            request_id,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.engine.cancel_request(&self.request_id);
        }
    }
}

#[cfg(test)]
fn build_sse_stream(
    rx: tokio::sync::mpsc::UnboundedReceiver<GenerationEvent>,
    id: String,
    created: u64,
    model: String,
) -> impl Stream<Item = Result<Event, Infallible>> {
    build_sse_stream_with_cancel(rx, id, created, model, None)
}

fn build_sse_stream_with_cancel(
    mut rx: tokio::sync::mpsc::UnboundedReceiver<GenerationEvent>,
    id: String,
    created: u64,
    model: String,
    mut cancel_guard: Option<CancelOnDrop>,
) -> impl Stream<Item = Result<Event, Infallible>> {
    async_stream(move |tx| async move {
        // Initial role chunk
        let init_chunk = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": { "role": "assistant" },
                "finish_reason": Value::Null,
            }]
        });
        if tx
            .send(Ok(Event::default().data(init_chunk.to_string())))
            .is_err()
        {
            return;
        }

        let mut had_tool_calls = false;

        loop {
            let next_ev = tokio::select! {
                biased;
                _ = tx.closed() => return,
                ev = rx.recv() => ev,
            };
            let Some(ev) = next_ev else {
                break;
            };
            match ev {
                GenerationEvent::Delta(d) => {
                    let mut delta_obj = serde_json::Map::new();
                    if !d.reasoning_delta.is_empty() {
                        delta_obj.insert("reasoning_content".into(), json!(d.reasoning_delta));
                    }
                    if !d.content_delta.is_empty() {
                        delta_obj.insert("content".into(), json!(d.content_delta));
                    }
                    if !d.tool_calls.is_empty() {
                        had_tool_calls = true;
                        delta_obj.insert(
                            "tool_calls".into(),
                            json!(format_tool_calls_openai(&d.tool_calls)),
                        );
                    }
                    if !delta_obj.is_empty() {
                        let chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": Value::Object(delta_obj),
                                "finish_reason": Value::Null,
                            }]
                        });
                        if tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                            return;
                        }
                    }
                }
                GenerationEvent::Finished(s) => {
                    if let Some(guard) = cancel_guard.as_mut() {
                        guard.disarm();
                    }
                    let finish_reason =
                        resolve_openai_finish_reason(&s.finish_reason, had_tool_calls);
                    let final_chunk = json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason,
                        }],
                        "usage": {
                            "prompt_tokens": s.prompt_tokens,
                            "completion_tokens": s.completion_tokens,
                            "total_tokens": s.prompt_tokens + s.completion_tokens,
                            "prompt_tokens_details": {
                                "cached_tokens": s.cached_tokens,
                            }
                        }
                    });
                    let _ = tx.send(Ok(Event::default().data(final_chunk.to_string())));
                    let _ = tx.send(Ok(Event::default().data("[DONE]")));
                    return;
                }
                GenerationEvent::Error(err) => {
                    if let Some(guard) = cancel_guard.as_mut() {
                        guard.disarm();
                    }
                    let err_chunk = json!({
                        "error": { "message": err, "type": "server_error" }
                    });
                    let _ = tx.send(Ok(Event::default().data(err_chunk.to_string())));
                    let _ = tx.send(Ok(Event::default().data("[DONE]")));
                    return;
                }
            }
        }

        let err_chunk = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "error": {
                "message": "generation stream terminated unexpectedly before completion",
                "type": "server_error",
            }
        });
        let _ = tx.send(Ok(Event::default().data(err_chunk.to_string())));
        let _ = tx.send(Ok(Event::default().data("[DONE]")));
    })
}

fn async_stream<F, Fut>(producer: F) -> impl Stream<Item = Result<Event, Infallible>>
where
    F: FnOnce(tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>) -> Fut + Send + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    tokio::spawn(producer(tx));
    tokio_stream::wrappers::UnboundedReceiverStream::new(rx)
}

// ============================================================================
// Worker Process Entrypoint (`rumlx worker --kind llm`)
// ============================================================================

/// Launches the `rumlx-llm` OS-isolated worker process on `host:port`.
///
/// **Hard invariants**:
/// 1. Invokes `rumlx_mlx::bootstrap_mlx_worker(memory_cap_bytes, metal_wired_cap_bytes)?`
///    as its very first operation before touching any MLX symbol.
/// 2. Computes `ResolvedPleMode` & `MemoryBudget` via [`LlmFactory`] and caps the
///    prefix cache pool strictly inside `memory_cap_bytes`.
/// 3. Loads the model on the dedicated single-thread [`MlxGpuExecutor`] and serves
///    OpenAI + shared observability routes via [`rumlx_server::serve_worker`].
pub async fn run_worker(cfg: WorkerLaunchConfig) -> anyhow::Result<()> {
    let WorkerLaunchConfig {
        entry,
        effective_params,
        host,
        port,
        memory_cap_bytes,
        metal_wired_cap_bytes,
        data_dir,
        shutdown_rx,
    } = cfg;
    // 1. MUST be first MLX call: extract embedded `mlx.metallib` by SHA-256 and inject path.
    let (metallib_path, hw) =
        rumlx_mlx::bootstrap_mlx_worker(memory_cap_bytes, metal_wired_cap_bytes)?;

    let mut eff = LlmEffectiveParams::from_value(&effective_params)?;
    let (resolved_ple_mode, budget) =
        LlmFactory::new().resolve_ple_mode_and_budget(&entry, &effective_params, &hw)?;

    // Enforce application-level memory hard cap dynamically using actual checkpoint
    // geometry (and safe non-zero Prefix Cache default when `memory_cap_bytes == 0`, P2-6).
    let requested_max_context = eff.max_context;
    let mem_plan = plan_runtime_memory_caps_for_entry(
        &entry,
        &mut eff,
        budget.resident_weights_bytes,
        memory_cap_bytes,
        Some(&hw),
    );
    if eff.max_context < requested_max_context {
        tracing::warn!(
            requested_max_context,
            clamped_max_context = eff.max_context,
            memory_cap_bytes,
            active_reserve_bytes = mem_plan.active_reserve_bytes,
            "clamped max_context to stay within memory_cap_bytes"
        );
    }

    tracing::info!(
        model_id = %entry.id,
        model_dir = %entry.path.display(),
        metallib = %metallib_path.display(),
        chip = %hw.chip_name,
        ple_mode = resolved_ple_mode.as_str(),
        language_only = eff.language_only,
        mtp_enabled = eff.mtp_enabled,
        kv_bits = ?eff.kv_bits,
        max_context = eff.max_context,
        resident_gib = format!("{:.2}", budget.resident_weights_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
        active_reserve_gib = format!("{:.2}", mem_plan.active_reserve_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
        prefix_cap_gib = format!("{:.2}", mem_plan.prefix_cache_max_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
        cap_gib = format!("{:.2}", memory_cap_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
        "starting rumlx-llm worker"
    );

    // 2. Load tokenizer on CPU & route concrete `LlmModel` on dedicated single-thread GPU executor.
    let tokenizer = Arc::new(Qwen4Tokenizer::from_dir(&entry.path)?);
    let executor = MlxGpuExecutor::spawn();
    let entry_for_load = entry.clone();
    let eff_for_load = eff.clone();

    let model = executor.run(move || load_llm_model(&entry_for_load, &eff_for_load, resolved_ple_mode))?;

    // 3. Build static ModelGraphSpec -> TraceRegistry -> WorkerServerState
    let trace = Arc::new(TraceRegistry::new(model.graph_spec().clone()));
    let base_state = Arc::new(WorkerServerState::new(entry, trace));

    let idle_release_secs = eff.idle_release_secs;
    let engine = Arc::new(LlmEngine::from_boxed_with_data_dir(
        executor,
        model,
        tokenizer,
        eff,
        Arc::clone(&base_state),
        mem_plan.prefix_cache_max_bytes,
        Some(data_dir),
    ));

    if let Some(secs) = idle_release_secs {
        let engine_idle = Arc::clone(&engine);
        let mut idle_shutdown = shutdown_rx.clone();
        let poll_secs = (secs / 2).clamp(1, 30);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(std::time::Duration::from_secs(poll_secs));
            loop {
                tokio::select! {
                    _ = interval.tick() => {
                        if engine_idle.maybe_release_idle_memory() {
                            tracing::info!(idle_release_secs = secs, "released idle LLM cache/buffer memory");
                        }
                    }
                    _ = idle_shutdown.changed() => {
                        if *idle_shutdown.borrow() {
                            break;
                        }
                    }
                }
            }
        });
    }

    let router = build_llm_router(engine, base_state);
    serve_worker(&host, port, router, shutdown_rx).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use crate::config::Qwen4MoeConfig;
    use crate::scheduler::GenerationSummary;
    use crate::tokenizer::StreamingDelta;
    use rumlx_core::{ArchitectureId, ModelEntry};
    use http_body_util::BodyExt;

    fn sample_req_json(extra: &str) -> ChatCompletionRequest {
        let raw = if extra.is_empty() {
            r#"{"messages":[{"role":"user","content":"hi"}]}"#.to_string()
        } else {
            format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],{extra}}}"#)
        };
        serde_json::from_str(&raw).expect("valid ChatCompletionRequest JSON")
    }

    async fn collect_sse_data_lines(
        stream: impl Stream<Item = Result<Event, Infallible>> + Send + 'static,
    ) -> Vec<String> {
        let resp = Sse::new(stream).into_response();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let body = String::from_utf8(bytes.to_vec()).unwrap();
        body.lines()
            .filter_map(|line| line.strip_prefix("data:").map(|s| s.trim().to_string()))
            .collect()
    }

    #[test]
    fn test_parse_openai_request_omitted_and_completion_tokens_policy() {
        let max_ctx = 327_680;

        let omitted = parse_openai_request(sample_req_json(""), max_ctx).unwrap();
        assert_eq!(omitted.sampling.max_tokens, max_ctx);

        let null_and_completion = parse_openai_request(
            sample_req_json(r#""max_tokens":null,"max_completion_tokens":8192"#),
            max_ctx,
        )
        .unwrap();
        assert_eq!(null_and_completion.sampling.max_tokens, 8192);

        let both_fields = parse_openai_request(
            sample_req_json(r#""max_tokens":1024,"max_completion_tokens":8192"#),
            max_ctx,
        )
        .unwrap();
        assert_eq!(both_fields.sampling.max_tokens, 8192);

        let clamped = parse_openai_request(sample_req_json(r#""max_tokens":500000"#), max_ctx)
            .unwrap();
        assert_eq!(clamped.sampling.max_tokens, max_ctx);

        assert!(parse_openai_request(sample_req_json(r#""max_tokens":0"#), max_ctx).is_err());
        assert!(
            parse_openai_request(sample_req_json(r#""max_completion_tokens":0"#), max_ctx).is_err()
        );
    }

    #[tokio::test]
    async fn test_resolve_openai_finish_reason_does_not_mask_truncation() {
        assert_eq!(resolve_openai_finish_reason("stop", true), "tool_calls");
        assert_eq!(resolve_openai_finish_reason("length", true), "length");
        assert_eq!(resolve_openai_finish_reason("cancelled", true), "cancelled");
        assert_eq!(resolve_openai_finish_reason("stop", false), "stop");

        let err_resp = openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            None,
            "boom",
        );
        assert_eq!(err_resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let err_bytes = err_resp.into_body().collect().await.unwrap().to_bytes();
        let err_json: Value = serde_json::from_slice(&err_bytes).unwrap();
        assert_eq!(err_json["error"]["type"], "server_error");

        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        tx.send(GenerationEvent::Delta(StreamingDelta {
            reasoning_delta: String::new(),
            content_delta: String::new(),
            tool_calls: vec![ParsedToolCall {
                name: "lookup".to_string(),
                arguments: serde_json::Map::from_iter([("q".to_string(), json!("x"))]),
            }],
        }))
        .unwrap();
        tx.send(GenerationEvent::Finished(GenerationSummary {
            finish_reason: "length".to_string(),
            prompt_tokens: 10,
            cached_tokens: 0,
            completion_tokens: 16,
            prefill_tok_s: 0.0,
            decode_tok_s: 0.0,
            ttft_ms: 0.0,
            mtp_drafted: 0,
            mtp_accepted: 0,
        }))
        .unwrap();
        drop(tx);

        let lines =
            collect_sse_data_lines(build_sse_stream(rx, "id-1".into(), 1, "model-1".into())).await;
        assert_eq!(lines.last().map(String::as_str), Some("[DONE]"));
        let final_chunk: Value = serde_json::from_str(&lines[lines.len() - 2]).unwrap();
        assert_eq!(final_chunk["choices"][0]["finish_reason"], "length");
    }

    #[tokio::test]
    async fn test_sse_and_non_stream_premature_channel_eof_surfaces_error() {
        let (tx_sse, rx_sse) = tokio::sync::mpsc::unbounded_channel();
        tx_sse
            .send(GenerationEvent::Delta(StreamingDelta {
                reasoning_delta: String::new(),
                content_delta: "partial".to_string(),
                tool_calls: Vec::new(),
            }))
            .unwrap();
        drop(tx_sse);

        let lines =
            collect_sse_data_lines(build_sse_stream(rx_sse, "id-eof".into(), 1, "m".into())).await;
        assert_eq!(lines.last().map(String::as_str), Some("[DONE]"));
        let err_chunk: Value = serde_json::from_str(&lines[lines.len() - 2]).unwrap();
        assert_eq!(err_chunk["error"]["type"], "server_error");

        let (tx_ns, rx_ns) = tokio::sync::mpsc::unbounded_channel();
        tx_ns
            .send(GenerationEvent::Delta(StreamingDelta {
                reasoning_delta: String::new(),
                content_delta: "partial".to_string(),
                tool_calls: Vec::new(),
            }))
            .unwrap();
        drop(tx_ns);

        let resp =
            collect_non_streaming_response(rx_ns, "id-eof-ns".into(), 1, "m".into(), None).await;
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["type"], "server_error");
    }

    #[tokio::test]
    async fn test_sse_client_disconnect_triggers_cancel_on_drop() {
        use crate::config::{EosTokenId, Qwen4TextConfig, RopeParameters};
        use crate::qwen4::model::Qwen4Model;
        use rumlx_core::{ModelCapabilities, ModelKind};
        use std::sync::atomic::Ordering;
        use std::time::Duration;

        let _ = rumlx_mlx::init_embedded_mlx_runtime(None, None);
        let text_config = Qwen4TextConfig {
            hidden_size: 32,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            vocab_size: 64,
            max_position_embeddings: 256,
            rms_norm_eps: 1e-6,
            attention_bias: false,
            tie_word_embeddings: false,
            hc_count: 4,
            hc_lowrank: 16,
            full_attention_interval: 4,
            layer_types: Vec::new(),
            linear_conv_kernel_dim: 4,
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            output_gate_type: "sigmoid".to_string(),
            indexer_n_heads: 2,
            indexer_kv_heads: 1,
            indexer_head_dim: 8,
            indexer_budget: 16,
            indexer_compress_ratio: 4,
            partial_rotary_factor: 0.25,
            rope_parameters: RopeParameters {
                rope_theta: 10_000_000.0,
                partial_rotary_factor: 0.25,
                rope_type: Some("default".to_string()),
                mrope_interleaved: true,
                mrope_section: vec![1, 1, 0],
            },
            num_experts: 4,
            num_experts_per_tok: 2,
            moe_intermediate_size: 16,
            shared_expert_intermediate_size: 16,
            norm_topk_prob: true,
            ple_layer_ids: Vec::new(),
            ple_embed_dim: None,
            ple_conv_kernel_size: 4,
            ngram_size: 3,
            heads_per_ngram: 2,
            ngram_vocab_size_base: 16,
            make_ngram_vocab_size_divisible_by: 16,
            split_ngram_parts: 2,
            seed: 42,
            ple_eos_token_id: None,
            mtp: None,
            mtp_num_hidden_layers: None,
            bos_token_id: Some(62),
            eos_token_id: Some(EosTokenId::Single(63)),
        };
        let cfg = Qwen4MoeConfig {
            model_type: "qwen4_moe".to_string(),
            text_config,
            vision_config: None,
            tie_word_embeddings: false,
            language_model_only: true,
            image_token_id: 248_056,
            video_token_id: 248_057,
            vision_start_token_id: 248_053,
            vision_end_token_id: 248_054,
            eos_token_id: Some(EosTokenId::Single(63)),
        };
        let executor = MlxGpuExecutor::spawn();
        let model = executor
            .run(move || Qwen4Model::new_synthetic("tiny-cancel", cfg, false, false))
            .unwrap();
        let trace = Arc::new(TraceRegistry::new(model.graph_spec.clone()));
        let entry = ModelEntry {
            id: "tiny-cancel".to_string(),
            name: "tiny-cancel".to_string(),
            path: PathBuf::from("/nonexistent/tiny-cancel"),
            kind: ModelKind::Llm,
            arch: ArchitectureId::Qwen4Moe,
            capabilities: ModelCapabilities {
                chat: true,
                ..Default::default()
            },
            disk_bytes: 0,
            default_params: json!({}),
        };
        let base_state = Arc::new(WorkerServerState::new(entry, trace));
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(
            tmp.path().join("tokenizer.json"),
            serde_json::to_string(&json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
                "post_processor": null,
                "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
                "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "vocab": {"a": 0}, "merges": []}
            }))
            .unwrap(),
        )
        .unwrap();
        let tokenizer = Arc::new(Qwen4Tokenizer::from_dir(tmp.path()).unwrap());
        let engine = Arc::new(LlmEngine::new(
            executor,
            model,
            tokenizer,
            LlmEffectiveParams {
                language_only: true,
                max_context: 128,
                mtp_enabled: false,
                ..LlmEffectiveParams::default()
            },
            base_state,
            0,
        ));

        let req_id = "chatcmpl-disconnect-test".to_string();
        let flag = engine.insert_cancel_token_for_test(&req_id);
        let (_tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = build_sse_stream_with_cancel(
            rx,
            req_id.clone(),
            1,
            "tiny-cancel".into(),
            Some(CancelOnDrop::new(Arc::clone(&engine), req_id)),
        );
        // Simulate SSE client disconnect while `_tx` is still open (long prefill / silent phase).
        drop(stream);

        let cancelled = tokio::time::timeout(Duration::from_millis(500), async {
            while !flag.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .is_ok();
        assert!(
            cancelled,
            "dropping SSE stream while rx is open must trigger CancelOnDrop immediately"
        );
    }
}
