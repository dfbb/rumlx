//! OpenAI-compatible HTTP router (`POST /v1/chat/completions`) and worker entrypoint
//! [`run_worker`] for `rumlx-llm` (port `9001`).

use std::convert::Infallible;
use std::path::PathBuf;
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
use rumlx_core::{ArchitectureId, ModelEntry, TraceRegistry};
use rumlx_mlx::MlxGpuExecutor;
use rumlx_server::{WorkerServerState, build_base_router, serve_worker};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::watch;
use uuid::Uuid;

use crate::config::{
    LlmEffectiveParams, LlmFactory, LlmWeightBreakdown, Qwen4MoeConfig,
    plan_runtime_memory_caps_for_breakdown, plan_runtime_memory_caps_for_config,
};
use crate::models::load_llm_model;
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
    #[serde(default, alias = "max_completion_tokens")]
    pub max_tokens: Option<usize>,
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

fn error_response(status: StatusCode, msg: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": msg.into(),
                "type": "invalid_request_error",
            }
        })),
    )
        .into_response()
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

    let sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(0.7).max(0.0),
        top_p: req.top_p.unwrap_or(0.95).clamp(0.0, 1.0),
        top_k: req.top_k.unwrap_or(20),
        min_p: req.min_p.unwrap_or(0.0).clamp(0.0, 1.0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0).max(0.1),
        presence_penalty: req.presence_penalty.unwrap_or(0.0),
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
        repetition_context_size: req.repetition_context_size.unwrap_or(0),
        max_tokens: req.max_tokens.unwrap_or(2048).min(max_context),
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
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, msg),
    };

    if !parsed.raw_images.is_empty() && !engine.has_vision() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "Vision image inputs are not supported when language_only=true or vision_tower is absent",
        );
    }

    let completion_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = unix_timestamp();

    let mut rx = match engine.submit_chat_with_id(completion_id.clone(), parsed).await {
        Ok(rx) => rx,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, msg),
    };

    if stream_mode {
        let sse_stream = build_sse_stream(rx, completion_id, created, model_name);
        Sse::new(sse_stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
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
                    summary = Some(s);
                    break;
                }
                GenerationEvent::Error(err) => {
                    return error_response(StatusCode::INTERNAL_SERVER_ERROR, err);
                }
            }
        }

        let finish_reason = if !tool_calls.is_empty() {
            "tool_calls".to_string()
        } else {
            summary
                .as_ref()
                .map(|s| s.finish_reason.clone())
                .unwrap_or_else(|| "stop".to_string())
        };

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

        let (prompt_tokens, cached_tokens, completion_tokens) = summary
            .as_ref()
            .map(|s| (s.prompt_tokens, s.cached_tokens, s.completion_tokens))
            .unwrap_or((0, 0, 0));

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
}

fn build_sse_stream(
    mut rx: tokio::sync::mpsc::UnboundedReceiver<GenerationEvent>,
    id: String,
    created: u64,
    model: String,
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
        let _ = tx.send(Ok(Event::default().data(init_chunk.to_string())));

        let mut had_tool_calls = false;

        while let Some(ev) = rx.recv().await {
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
                    let finish_reason = if had_tool_calls {
                        "tool_calls".to_string()
                    } else {
                        s.finish_reason
                    };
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
                    let err_chunk = json!({
                        "error": { "message": err, "type": "server_error" }
                    });
                    let _ = tx.send(Ok(Event::default().data(err_chunk.to_string())));
                    let _ = tx.send(Ok(Event::default().data("[DONE]")));
                    return;
                }
            }
        }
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
/// 1. Invokes `rumlx_mlx::init_embedded_mlx_runtime((memory_cap_bytes > 0).then_some(memory_cap_bytes), None)?`
///    as its very first operation before touching any MLX symbol.
/// 2. Computes `ResolvedPleMode` & `MemoryBudget` via [`LlmFactory`] and caps the
///    prefix cache pool strictly inside `memory_cap_bytes`.
/// 3. Loads the model on the dedicated single-thread [`MlxGpuExecutor`] and serves
///    OpenAI + shared observability routes via [`rumlx_server::serve_worker`].
#[allow(clippy::too_many_arguments)]
pub async fn run_worker(
    entry: ModelEntry,
    effective_params: Value,
    host: String,
    port: u16,
    memory_cap_bytes: u64,
    metal_wired_cap_bytes: u64,
    data_dir: PathBuf,
    shutdown_rx: watch::Receiver<bool>,
) -> anyhow::Result<()> {
    // 1. MUST be first MLX call: extract embedded `mlx.metallib` by SHA-256 and inject path.
    //    Never pass `Some(0)` to `mlx_set_memory_limit`, which would evict MLX's Metal buffer cache on every allocation.
    let mem_cap_opt = (memory_cap_bytes > 0).then_some(memory_cap_bytes);
    let metallib_path = rumlx_mlx::init_embedded_mlx_runtime(mem_cap_opt, None)?;
    let hw = rumlx_mlx::probe_hardware_profile()?;
    // Bound MLX free-buffer cache & clamp Metal wired limit to macOS safe ceiling (P0-8).
    let _ = rumlx_mlx::set_cache_limit(hw.total_ram_bytes);
    if metal_wired_cap_bytes > 0 {
        let safe_wired = rumlx_mlx::recommended_safe_wired_limit(hw.total_ram_bytes);
        let target_wired = if safe_wired > 0 {
            metal_wired_cap_bytes.min(safe_wired)
        } else {
            metal_wired_cap_bytes
        };
        let _ = rumlx_mlx::set_wired_limit(target_wired);
    }

    let mut eff = LlmEffectiveParams::from_value(&effective_params)?;
    let (resolved_ple_mode, budget) =
        LlmFactory::new().resolve_ple_mode_and_budget(&entry, &effective_params, &hw)?;

    // Enforce application-level memory hard cap dynamically using actual checkpoint
    // geometry (and safe non-zero Prefix Cache default when `memory_cap_bytes == 0`, P2-6).
    let requested_max_context = eff.max_context;
    let mem_plan = if entry.arch == ArchitectureId::Qwen4Moe
        && let Ok(cfg) = Qwen4MoeConfig::from_model_dir(&entry.path)
    {
        plan_runtime_memory_caps_for_config(
            &mut eff,
            &cfg.text_config,
            budget.resident_weights_bytes,
            memory_cap_bytes,
            Some(&hw),
        )
    } else {
        let breakdown = LlmWeightBreakdown::inspect_entry(&entry);
        plan_runtime_memory_caps_for_breakdown(
            &mut eff,
            &breakdown,
            budget.resident_weights_bytes,
            memory_cap_bytes,
            Some(&hw),
        )
    };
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
