use std::collections::HashMap;
use std::convert::Infallible;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use axum::Json;
use axum::Router;
use axum::body::Body;
use axum::extract::{FromRequest, Multipart, Path as AxumPath, Request, State};
use axum::http::{HeaderName, HeaderValue, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use futures_util::stream;
use image::{ImageBuffer, Rgb};
use rumlx_audio_io::{encode_pcm16_chunk, encode_wav_pcm16};
use rumlx_core::{
    ArchitectureId, GraphEdge, GraphNode, ModelEntry, ModelGraphSpec, ModelKind, ProgressSnapshot,
    TraceRegistry,
};
use rumlx_restore::{
    GeometryPlan, HttpRestoreJobRequest, HttpRestoreProbeRequest, NODE_FFMPEG_DECODE,
    NODE_FFMPEG_ENCODE, NODE_NADIT_3B, NODE_VAE_DECODE, NODE_VAE_ENCODE, ResolutionMode,
    RestoreEffectiveParams, RestoreJobRecord, RestoreJobStatus, StageTimings, compute_geometry,
    resolve_same_dir_output_path,
};
use rumlx_server::{
    WorkerServerState, build_base_router, is_loopback_bind_host, serve_worker,
    serve_worker_loopback_strict,
};
use serde_json::{Value, json};
use tokio::sync::{Mutex as AsyncMutex, watch};

/// Runtime metadata passed to a mock worker process so integration tests can inspect it.
#[derive(Clone)]
pub struct MockWorkerContext {
    pub base: Arc<WorkerServerState>,
    pub params_json: Value,
    pub memory_cap_bytes: u64,
    pub metal_wired_cap_bytes: u64,
    pub data_dir: PathBuf,
}

/// Runs a complete mock worker HTTP server for `kind`, serving OpenAI endpoints,
/// realistic static architecture DAGs, live trace activation/expert updates, progress,
/// cancelation, and strict capability / `ref_text` validations.
#[allow(clippy::too_many_arguments)]
pub async fn run_mock_worker(
    kind: ModelKind,
    entry: ModelEntry,
    params_json: Value,
    host: String,
    port: u16,
    memory_cap_bytes: u64,
    metal_wired_cap_bytes: u64,
    data_dir: PathBuf,
    shutdown_rx: watch::Receiver<bool>,
) -> anyhow::Result<()> {
    let spec = build_mock_graph(kind, &entry);
    let trace = Arc::new(TraceRegistry::new(spec));
    let base = Arc::new(WorkerServerState::new(entry, trace));
    let ctx = Arc::new(MockWorkerContext {
        base: Arc::clone(&base),
        params_json,
        memory_cap_bytes,
        metal_wired_cap_bytes,
        data_dir,
    });

    let modality_router = match kind {
        ModelKind::Llm => Router::new()
            .route("/v1/chat/completions", post(mock_chat_completions))
            .route("/api/mock/params", get(mock_params_handler))
            .with_state(ctx),
        ModelKind::Image => Router::new()
            .route("/v1/images/generations", post(mock_image_generations))
            .route("/api/mock/params", get(mock_params_handler))
            .with_state(ctx),
        ModelKind::Tts => Router::new()
            .route("/v1/audio/speech", post(mock_tts_speech))
            .route("/api/mock/params", get(mock_params_handler))
            .with_state(ctx),
        ModelKind::Asr => Router::new()
            .route("/v1/audio/transcriptions", post(mock_asr_transcriptions))
            .route("/api/mock/params", get(mock_params_handler))
            .with_state(ctx),
        ModelKind::Video => Router::new()
            .route("/v1/videos/generations", post(mock_video_generations))
            .route("/api/mock/params", get(mock_params_handler))
            .with_state(ctx),
        ModelKind::Restore => build_mock_restore_router(ctx),
    };

    let router = build_base_router(base).merge(modality_router);
    if kind == ModelKind::Restore {
        let bind_host = if is_loopback_bind_host(&host) {
            host.trim().to_string()
        } else {
            "127.0.0.1".to_string()
        };
        serve_worker_loopback_strict(&bind_host, port, router, shutdown_rx).await?;
    } else {
        serve_worker(&host, port, router, shutdown_rx).await?;
    }
    Ok(())
}

async fn mock_params_handler(State(ctx): State<Arc<MockWorkerContext>>) -> Json<Value> {
    Json(json!({
        "model_id": ctx.base.entry.id,
        "kind": ctx.base.entry.kind,
        "params": ctx.params_json,
        "memory_cap_bytes": ctx.memory_cap_bytes,
        "metal_wired_cap_bytes": ctx.metal_wired_cap_bytes,
        "data_dir": ctx.data_dir,
    }))
}

/// Builds realistic static DAG specifications per modality (including 40-layer 256-expert Qwen4 LLM).
pub fn build_mock_graph(kind: ModelKind, entry: &ModelEntry) -> ModelGraphSpec {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let mut push_node = |label: String,
                         stage: &str,
                         layer_idx: Option<usize>,
                         layer_type: &str,
                         num_experts: Option<usize>,
                         top_k: Option<usize>| {
        let id = nodes.len();
        nodes.push(GraphNode {
            id,
            label,
            stage: stage.to_string(),
            layer_idx,
            layer_type: layer_type.to_string(),
            num_experts,
            top_k,
        });
        if id > 0 {
            edges.push(GraphEdge {
                from: id - 1,
                to: id,
                label: None,
            });
        }
        id
    };

    match kind {
        ModelKind::Llm => {
            push_node("Token Embed".into(), "embed", None, "embed", None, None);
            push_node(
                "PLE Layer 1 (N-gram)".into(),
                "ple",
                Some(1),
                "ple",
                None,
                None,
            );
            for i in 0..40 {
                let is_full = i % 4 == 3;
                let (ltype, tag) = if is_full {
                    ("full_attn_qsa", "FullAttn QSA")
                } else {
                    ("gated_deltanet", "DeltaNet")
                };
                push_node(
                    format!("Layer {i:02} {tag}"),
                    "decoder",
                    Some(i),
                    ltype,
                    Some(256),
                    Some(8),
                );
            }
            push_node("LM Head".into(), "head", None, "linear", None, None);
            push_node("Hybrid MTP Head".into(), "mtp", None, "mtp", None, None);
        }
        ModelKind::Image => {
            push_node(
                "Qwen3-VL-8B TextEnc".into(),
                "text_encoder",
                None,
                "encoder",
                None,
                None,
            );
            for i in 0..32 {
                push_node(
                    format!("QwenImage21 Block {i:02}"),
                    "transformer",
                    Some(i),
                    "dit_block",
                    None,
                    None,
                );
            }
            push_node("AutoencoderKL VAE".into(), "vae", None, "vae", None, None);
        }
        ModelKind::Tts => {
            push_node(
                "Text Tokenizer".into(),
                "tokenizer",
                None,
                "embed",
                None,
                None,
            );
            for i in 0..24 {
                let is_full = i % 4 == 3;
                let (ltype, tag) = if is_full {
                    ("full_attn", "FullAttn")
                } else {
                    ("gated_deltanet", "DeltaNet")
                };
                push_node(
                    format!("Backbone L{i:02} {tag}"),
                    "backbone",
                    Some(i),
                    ltype,
                    Some(128),
                    Some(4),
                );
            }
            for i in 0..13 {
                let role = if i < 4 { "Shared" } else { "Residual" };
                push_node(
                    format!("Tower L{i:02} {role}"),
                    "tower",
                    Some(i),
                    "tower",
                    None,
                    None,
                );
            }
            push_node(
                "Fish S1 Causal DAC (64f)".into(),
                "codec",
                None,
                "vae",
                None,
                None,
            );
        }
        ModelKind::Asr => {
            push_node(
                "128-bin Log-Mel Frontend".into(),
                "frontend",
                None,
                "frontend",
                None,
                None,
            );
            push_node(
                "8x Subsampling Conv2D".into(),
                "subsampling",
                None,
                "conv",
                None,
                None,
            );
            for i in 0..48 {
                push_node(
                    format!("Conformer Enc L{i:02}"),
                    "encoder",
                    Some(i),
                    "conformer",
                    None,
                    None,
                );
            }
            push_node(
                "Shared 1280→1024 Proj".into(),
                "proj",
                None,
                "linear",
                None,
                None,
            );
            for i in 0..8 {
                push_node(
                    format!("Decoder L{i:02} (8Q/4KV + 8Q/8KV)"),
                    "decoder",
                    Some(i),
                    "decoder",
                    None,
                    None,
                );
            }
            push_node(
                "Word Alignment Head (L8/L24)".into(),
                "alignment",
                None,
                "head",
                None,
                None,
            );
        }
        ModelKind::Video => {
            push_node(
                "Streamed Qwen3-VL-32B TextEnc (50L)".into(),
                "text_encoder",
                None,
                "encoder",
                None,
                None,
            );
            for i in 0..2 {
                push_node(
                    format!("Refiner Block {i:02}"),
                    "refiner",
                    Some(i),
                    "dit_block",
                    None,
                    None,
                );
            }
            for i in 0..50 {
                push_node(
                    format!("MiniMaxH3 DiT L{i:02} (VSA)"),
                    "dit",
                    Some(i),
                    "dit_block",
                    None,
                    None,
                );
            }
            push_node(
                "Video VAE (BF16/FP16)".into(),
                "vae",
                None,
                "vae",
                None,
                None,
            );
            push_node("Audio VAE".into(), "audio_vae", None, "vae", None, None);
            push_node(
                "AVAssetWriter MP4 (H.264+AAC)".into(),
                "muxer",
                None,
                "muxer",
                None,
                None,
            );
        }
        ModelKind::Restore => {
            push_node(
                "FFmpeg Decode".into(),
                "ffmpeg_decode",
                None,
                "media_io",
                None,
                None,
            );
            push_node(
                "3D Causal VAE Encode".into(),
                "vae_encode",
                None,
                "vae",
                None,
                None,
            );
            push_node(
                "NaDiT-3B (32 Blocks)".into(),
                "nadit_3b",
                None,
                "dit",
                None,
                None,
            );
            push_node(
                "3D Causal VAE Decode".into(),
                "vae_decode",
                None,
                "vae",
                None,
                None,
            );
            push_node(
                "FFmpeg Encode".into(),
                "ffmpeg_encode",
                None,
                "media_io",
                None,
                None,
            );
        }
    }

    ModelGraphSpec {
        model_id: entry.id.clone(),
        arch: entry.arch.to_string(),
        nodes,
        edges,
    }
}

/* ==================== 1. Mock LLM ==================== */

async fn mock_chat_completions(
    State(ctx): State<Arc<MockWorkerContext>>,
    Json(body): Json<Value>,
) -> Response {
    let stream_flag = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(&ctx.base.entry.id)
        .to_string();

    let last_user_text = body
        .get("messages")
        .and_then(Value::as_array)
        .and_then(|arr| arr.last())
        .and_then(|m| m.get("content"))
        .and_then(|c| {
            c.as_str().map(str::to_string).or_else(|| {
                c.as_array().map(|parts| {
                    parts
                        .iter()
                        .filter_map(|p| p.get("text").and_then(Value::as_str))
                        .collect::<Vec<_>>()
                        .join(" ")
                })
            })
        })
        .unwrap_or_else(|| "hello".to_string());

    let prompt_tokens = ((last_user_text.len() / 3).max(8)) as u64;
    let reasoning_tokens = vec![
        "正在通过 ",
        "rumlx ",
        "mock ",
        "Qwen4-MoE ",
        "路由 256 专家...",
    ];
    let answer_tokens = vec![
        "你好！",
        "这是 ",
        "rumlx ",
        "Mock LLM Worker ",
        "生成的流式回复。",
        "收到提示词：",
    ];

    if stream_flag {
        let base = Arc::clone(&ctx.base);
        let mut all_chunks: Vec<(bool, String)> = Vec::new();
        for tok in reasoning_tokens {
            all_chunks.push((true, tok.to_string()));
        }
        for tok in answer_tokens {
            all_chunks.push((false, tok.to_string()));
        }
        let preview: String = last_user_text.chars().take(64).collect();
        all_chunks.push((false, format!("「{preview}」")));

        let total_nodes = base.trace.spec().nodes.len();
        let created = chrono::Utc::now().timestamp();
        let started = Instant::now();

        let s = stream::unfold((0usize, all_chunks, false), move |(idx, chunks, done)| {
            let base = Arc::clone(&base);
            let model = model.clone();
            async move {
                if done {
                    return None;
                }
                if idx >= chunks.len() {
                    base.update_stats(|st| {
                        st.requests_completed += 1;
                        st.prompt_tokens += prompt_tokens;
                        st.completion_tokens += chunks.len() as u64;
                        st.total_tokens = st.prompt_tokens + st.completion_tokens;
                        st.decode_tok_s = Some(84.2);
                        st.prefill_tok_s = Some(1420.0);
                        st.ttft_ms = Some(started.elapsed().as_millis().max(12) as f64);
                        st.mtp_acceptance_rate = Some(0.78);
                        st.prefix_cache_hit_rate = Some(0.86);
                    });
                    return Some((
                        Ok::<Event, Infallible>(Event::default().data("[DONE]")),
                        (idx, chunks, true),
                    ));
                }

                tokio::time::sleep(Duration::from_millis(25)).await;
                record_llm_step(&base, total_nodes, idx as u32);
                let (is_reasoning, text) = &chunks[idx];
                let delta = if *is_reasoning {
                    json!({ "reasoning_content": text })
                } else {
                    json!({ "content": text })
                };
                let payload = json!({
                    "id": format!("chatcmpl-mock-{created}"),
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": delta,
                        "finish_reason": Value::Null
                    }]
                });
                let ev = Event::default().data(payload.to_string());
                Some((Ok::<Event, Infallible>(ev), (idx + 1, chunks, false)))
            }
        });

        Sse::new(s)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(10)))
            .into_response()
    } else {
        let total_nodes = ctx.base.trace.spec().nodes.len();
        for step in 0..8u32 {
            record_llm_step(&ctx.base, total_nodes, step);
        }
        ctx.base.update_stats(|st| {
            st.requests_completed += 1;
            st.prompt_tokens += prompt_tokens;
            st.completion_tokens += 16;
            st.total_tokens = st.prompt_tokens + st.completion_tokens;
            st.decode_tok_s = Some(84.2);
            st.prefill_tok_s = Some(1420.0);
            st.ttft_ms = Some(18.0);
            st.mtp_acceptance_rate = Some(0.78);
            st.prefix_cache_hit_rate = Some(0.86);
        });

        Json(json!({
            "id": "chatcmpl-mock-sync",
            "object": "chat.completion",
            "created": chrono::Utc::now().timestamp(),
            "model": model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": format!("Mock LLM reply to: {last_user_text}")
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": 16,
                "total_tokens": prompt_tokens + 16
            }
        }))
        .into_response()
    }
}

fn record_llm_step(base: &WorkerServerState, total_nodes: usize, step: u32) {
    let trace_experts = base.trace.expert_tracing_enabled();
    for node_id in 0..total_nodes {
        base.trace.inc_node(node_id);
        if trace_experts
            && let Some(node) = base.trace.spec().nodes.get(node_id)
            && let Some(num_exp) = node.num_experts
        {
            // Deterministic realistic skewed top-8 expert selection for visualization.
            let k = node.top_k.unwrap_or(8);
            let mut ids = Vec::with_capacity(k);
            for j in 0..k {
                let hot_bias = if j < 3 {
                    (node_id * 7 + j * 37 + 11) % num_exp
                } else {
                    (node_id * 13 + (step as usize) * 19 + j * 29) % num_exp
                };
                ids.push(hot_bias as u32);
            }
            base.trace.record_experts(node_id, &ids);
        }
    }
}

/* ==================== 2. Mock Image ==================== */

async fn mock_image_generations(
    State(ctx): State<Arc<MockWorkerContext>>,
    Json(body): Json<Value>,
) -> Response {
    let steps = body
        .get("steps")
        .and_then(Value::as_u64)
        .unwrap_or(4)
        .clamp(1, 50) as usize;
    let width = body
        .get("width")
        .and_then(Value::as_u64)
        .unwrap_or(256)
        .clamp(64, 512) as u32;
    let height = body
        .get("height")
        .and_then(Value::as_u64)
        .unwrap_or(256)
        .clamp(64, 512) as u32;

    ctx.base.reset_cancel();
    let started = Instant::now();
    ctx.base.trace.inc_node(0); // TextEnc

    for step in 1..=steps {
        if ctx.base.is_cancelled() {
            ctx.base.set_progress(ProgressSnapshot::idle());
            return (
                StatusCode::CONFLICT,
                Json(json!({ "error": { "message": "image generation cancelled" } })),
            )
                .into_response();
        }
        ctx.base.set_progress(ProgressSnapshot::in_progress(
            "denoise",
            step,
            steps,
            Some(format!("DiT 去噪第 {step}/{steps} 步")),
        ));
        for layer in 1..=32 {
            ctx.base.trace.inc_node(layer);
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }

    ctx.base.trace.inc_node(33); // VAE
    ctx.base.set_progress(ProgressSnapshot::idle());

    // Render a pleasant synthetic gradient PNG (64x64 preview scaled cleanly).
    let w = width.min(128);
    let h = height.min(128);
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(w, h, |x, y| {
        let r = ((x * 255) / w.max(1)) as u8;
        let g = ((y * 255) / h.max(1)) as u8;
        let b = 180u8.saturating_sub(((x + y) / 2) as u8 / 2);
        Rgb([r, g, b])
    });
    let mut png_bytes = Vec::new();
    let mut cursor = Cursor::new(&mut png_bytes);
    let _ = img.write_to(&mut cursor, image::ImageFormat::Png);

    let elapsed = started.elapsed().as_secs_f64().max(0.01);
    ctx.base.update_stats(|st| {
        st.requests_completed += 1;
        st.total_images += 1;
        st.last_generation_secs = Some(elapsed);
        st.steps_per_sec = Some(steps as f64 / elapsed);
    });

    Json(json!({
        "created": chrono::Utc::now().timestamp(),
        "data": [{
            "b64_json": BASE64_STD.encode(&png_bytes),
            "revised_prompt": body.get("prompt").and_then(Value::as_str).unwrap_or("")
        }]
    }))
    .into_response()
}

/* ==================== 3. Mock TTS ==================== */

async fn mock_tts_speech(State(ctx): State<Arc<MockWorkerContext>>, req: Request) -> Response {
    let content_type = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();

    let (input_text, has_ref_audio, ref_text, response_format, speed) = if content_type
        .starts_with("multipart/form-data")
    {
        let mut mp = match Multipart::from_request(req, &()).await {
            Ok(m) => m,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": { "message": format!("invalid multipart: {e}") } })),
                )
                    .into_response();
            }
        };
        let mut input = String::new();
        let mut has_audio = false;
        let mut rtext = String::new();
        let mut fmt = "wav".to_string();
        let mut spd: Option<f32> = None;
        while let Ok(Some(field)) = mp.next_field().await {
            let name = field.name().unwrap_or_default().to_string();
            let bytes = field.bytes().await.unwrap_or_default();
            match name.as_str() {
                "input" | "text" => {
                    input = String::from_utf8_lossy(&bytes).to_string();
                }
                "ref_audio" | "reference_audio" | "ref_audio_b64" => {
                    if !bytes.is_empty() {
                        has_audio = true;
                    }
                }
                "ref_text" => {
                    rtext = String::from_utf8_lossy(&bytes).to_string();
                }
                "response_format" => {
                    let s = String::from_utf8_lossy(&bytes).trim().to_ascii_lowercase();
                    if !s.is_empty() {
                        fmt = s;
                    }
                }
                "speed" => {
                    if let Ok(v) = String::from_utf8_lossy(&bytes).trim().parse::<f32>() {
                        spd = Some(v);
                    }
                }
                _ => {}
            }
        }
        (input, has_audio, rtext, fmt, spd)
    } else {
        let body_bytes = match axum::body::to_bytes(req.into_body(), 32 * 1024 * 1024).await {
            Ok(b) => b,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": { "message": format!("failed to read body: {e}") } })),
                )
                    .into_response();
            }
        };
        let val: Value = match serde_json::from_slice(&body_bytes) {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": { "message": format!("invalid JSON: {e}") } })),
                )
                    .into_response();
            }
        };
        let input = val
            .get("input")
            .or_else(|| val.get("text"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let has_audio = val
            .get("ref_audio")
            .or_else(|| val.get("ref_audio_b64"))
            .or_else(|| val.get("reference_audio"))
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        let rtext = val
            .get("ref_text")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let fmt = val
            .get("response_format")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "wav".to_string());
        let spd = val.get("speed").and_then(Value::as_f64).map(|v| v as f32);
        (input, has_audio, rtext, fmt, spd)
    };

    if ctx.base.entry.arch == ArchitectureId::FishDrama3
        && let Some(sp) = speed
        && (sp - 1.0).abs() > 1e-3
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": "Fish Audio Drama 3 does not support speed control (speed must be 1.0)",
                    "code": "unsupported_speed"
                }
            })),
        )
            .into_response();
    }

    if input_text.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": { "message": "input text must not be empty" } })),
        )
            .into_response();
    }

    // Strict Review Focus #4 validation: ref_audio requires non-empty ref_text!
    if has_ref_audio && ref_text.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": "ref_text is required when ref_audio is provided",
                    "code": "missing_ref_text"
                }
            })),
        )
            .into_response();
    }

    let total_nodes = ctx.base.trace.spec().nodes.len();
    for step in 0..4u32 {
        record_llm_step(&ctx.base, total_nodes, step);
    }

    // Synthesize a valid 0.5s 440 Hz sine wave WAV (24 kHz PCM16).
    let sr = 24_000u32;
    let num_samples = (sr / 2) as usize;
    let samples: Vec<f32> = (0..num_samples)
        .map(|i| {
            let t = i as f32 / sr as f32;
            (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.25
        })
        .collect();
    let (payload_bytes, out_content_type) = if response_format == "pcm" {
        (encode_pcm16_chunk(&samples), "audio/pcm")
    } else {
        (encode_wav_pcm16(&samples, sr), "audio/wav")
    };

    ctx.base.update_stats(|st| {
        st.requests_completed += 1;
        st.total_audio_secs += 0.5;
        st.rtf = Some(0.18);
        st.audio_speedup = Some(5.5);
    });

    let mut resp = Response::new(Body::from(payload_bytes));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(out_content_type),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-audio-sample-rate"),
        HeaderValue::from_static("24000"),
    );
    if !ref_text.trim().is_empty()
        && let Ok(val) = HeaderValue::from_str(ref_text.trim())
    {
        resp.headers_mut()
            .insert(HeaderName::from_static("x-mock-ref-text"), val);
    }
    resp
}

/* ==================== 4. Mock ASR ==================== */

async fn mock_asr_transcriptions(
    State(ctx): State<Arc<MockWorkerContext>>,
    mut multipart: Multipart,
) -> Response {
    let mut got_file = false;
    let mut language = "en".to_string();

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or_default().to_string();
        let bytes = field.bytes().await.unwrap_or_default();
        if name == "file" && !bytes.is_empty() {
            got_file = true;
        } else if name == "language"
            && let Ok(s) = std::str::from_utf8(&bytes)
            && !s.trim().is_empty()
            && s.trim() != "auto"
        {
            language = s.trim().to_string();
        }
    }

    if !got_file {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": { "message": "multipart field `file` is required" } })),
        )
            .into_response();
    }

    let total_nodes = ctx.base.trace.spec().nodes.len();
    for node_id in 0..total_nodes {
        ctx.base.trace.inc_node(node_id);
    }

    ctx.base.update_stats(|st| {
        st.requests_completed += 1;
        st.total_audio_secs += 1.0;
        st.rtf = Some(0.04);
        st.audio_speedup = Some(25.0);
    });

    Json(json!({
        "text": "hello world",
        "language": language,
        "duration": 1.0,
        "words": [
            { "word": "hello", "start": 0.0, "end": 0.45 },
            { "word": "world", "start": 0.50, "end": 0.95 }
        ]
    }))
    .into_response()
}

/* ==================== 5. Mock Video ==================== */

async fn mock_video_generations(
    State(ctx): State<Arc<MockWorkerContext>>,
    Json(body): Json<Value>,
) -> Response {
    // Capability gating check matching Review Focus #5.
    let has_ref = body.get("reference_image").is_some_and(|v| !v.is_null())
        || body.get("reference_audio").is_some_and(|v| !v.is_null())
        || body.get("reference_video").is_some_and(|v| !v.is_null());
    if has_ref && !ctx.base.entry.capabilities.ref2va {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": "Unsupported for current checkpoint: ref2va requires transformer_ref",
                    "code": "unsupported_capability"
                }
            })),
        )
            .into_response();
    }

    let has_fl = body.get("first_frame").is_some_and(|v| !v.is_null())
        || body.get("last_frame").is_some_and(|v| !v.is_null());
    if has_fl && !ctx.base.entry.capabilities.fl2va {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": "Unsupported for current checkpoint: fl2va is disabled",
                    "code": "unsupported_capability"
                }
            })),
        )
            .into_response();
    }

    let steps = body
        .get("steps")
        .and_then(Value::as_u64)
        .unwrap_or(4)
        .clamp(1, 20) as usize;
    ctx.base.reset_cancel();
    let started = Instant::now();

    ctx.base.trace.inc_node(0); // TextEnc
    ctx.base.trace.inc_node(1); // Refiner 0
    ctx.base.trace.inc_node(2); // Refiner 1

    for step in 1..=steps {
        if ctx.base.is_cancelled() {
            ctx.base.set_progress(ProgressSnapshot::idle());
            return (
                StatusCode::CONFLICT,
                Json(json!({ "error": { "message": "video generation cancelled" } })),
            )
                .into_response();
        }
        ctx.base.set_progress(ProgressSnapshot::in_progress(
            "dit_denoise",
            step,
            steps,
            Some(format!("FastH3 DiT 去噪第 {step}/{steps} 步")),
        ));
        for layer in 3..53 {
            ctx.base.trace.inc_node(layer);
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }

    for tail_node in 53..ctx.base.trace.spec().nodes.len() {
        ctx.base.trace.inc_node(tail_node);
    }
    ctx.base.set_progress(ProgressSnapshot::idle());

    let elapsed = started.elapsed().as_secs_f64().max(0.01);
    let num_frames = body.get("num_frames").and_then(Value::as_u64).unwrap_or(49);
    ctx.base.update_stats(|st| {
        st.requests_completed += 1;
        st.total_clips += 1;
        st.sec_per_clip = Some(elapsed);
        st.sec_per_dit_step = Some(elapsed / steps as f64);
        st.effective_fps = Some(num_frames as f64 / elapsed);
    });

    // Minimal valid MP4 ftyp header box for mock response.
    let mock_mp4: &[u8] = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom";
    Json(json!({
        "created": chrono::Utc::now().timestamp(),
        "b64_mp4": BASE64_STD.encode(mock_mp4),
        "num_frames": num_frames,
        "steps": steps
    }))
    .into_response()
}

/* ==================== 6. Mock Restore (:9006) ==================== */

struct MockRestoreState {
    ctx: Arc<MockWorkerContext>,
    defaults: RestoreEffectiveParams,
    slot_lock: Arc<AsyncMutex<()>>,
    jobs: Arc<RwLock<HashMap<String, RestoreJobRecord>>>,
    active_cancel: Arc<RwLock<Option<(String, Arc<AtomicBool>)>>>,
    next_id: std::sync::atomic::AtomicU64,
}

pub(crate) fn build_mock_restore_router(ctx: Arc<MockWorkerContext>) -> Router {
    let defaults = RestoreEffectiveParams::from_json(&ctx.params_json, None).unwrap_or_default();
    let active_cancel: Arc<RwLock<Option<(String, Arc<AtomicBool>)>>> = Arc::new(RwLock::new(None));
    let hook_cancel = Arc::clone(&active_cancel);
    ctx.base.register_cancel_hook(Arc::new(move || {
        if let Ok(guard) = hook_cancel.read()
            && let Some((_, ref flag)) = *guard
        {
            flag.store(true, Ordering::SeqCst);
        }
    }));

    let restore_state = Arc::new(MockRestoreState {
        ctx: Arc::clone(&ctx),
        defaults,
        slot_lock: Arc::new(AsyncMutex::new(())),
        jobs: Arc::new(RwLock::new(HashMap::new())),
        active_cancel,
        next_id: std::sync::atomic::AtomicU64::new(1),
    });

    let restore_routes = Router::new()
        .route("/v1/restore/probe", post(mock_restore_probe))
        .route("/v1/restore/jobs", post(mock_restore_create_job))
        .route("/v1/restore/jobs/{id}", get(mock_restore_get_job))
        .route("/v1/restore/jobs/{id}/events", get(mock_restore_job_events))
        .route(
            "/v1/restore/jobs/{id}/cancel",
            post(mock_restore_cancel_job),
        )
        .with_state(restore_state);

    let params_route = Router::new()
        .route("/api/mock/params", get(mock_params_handler))
        .with_state(ctx);

    restore_routes.merge(params_route)
}

async fn mock_restore_probe(
    State(state): State<Arc<MockRestoreState>>,
    Json(req): Json<HttpRestoreProbeRequest>,
) -> Response {
    let trimmed = req.input_path.trim();
    if trimmed.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "invalid_request", "message": "input_path must not be empty" })),
        )
            .into_response();
    }
    let input_path = PathBuf::from(trimmed);
    let out_path = match resolve_same_dir_output_path(&input_path) {
        Ok(p) => p,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": "invalid_input_path", "message": err.to_string() })),
            )
                .into_response();
        }
    };
    let mode = req
        .resolution_mode
        .unwrap_or(state.defaults.resolution_mode);
    let geom = compute_geometry(640, 360, 46, mode).unwrap_or(GeometryPlan {
        orig_w: 640,
        orig_h: 360,
        target_h: 480,
        scaled_w: 852,
        padded_w: 864,
        pad_right: 12,
        orig_frames: 46,
        padded_frames: 49,
    });

    (
        StatusCode::OK,
        Json(json!({
            "input_path": trimmed,
            "output_path": out_path.to_string_lossy(),
            "width": geom.orig_w,
            "height": geom.orig_h,
            "fps": 30.0,
            "fps_expr": "30/1",
            "frame_count": geom.orig_frames,
            "has_audio": true,
            "geometry": geom,
        })),
    )
        .into_response()
}

async fn mock_restore_create_job(
    State(state): State<Arc<MockRestoreState>>,
    Json(req): Json<HttpRestoreJobRequest>,
) -> Response {
    let trimmed = req.input_path.trim();
    if trimmed.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "invalid_request", "message": "input_path must not be empty" })),
        )
            .into_response();
    }

    let params = match req.into_job_params(&state.defaults) {
        Ok(p) => p,
        Err(msg) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": "invalid_params", "message": msg })),
            )
                .into_response();
        }
    };

    let Ok(slot_guard) = Arc::clone(&state.slot_lock).try_lock_owned() else {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({
                "error": "restore_worker_busy",
                "message": "restore worker is already processing an active job",
            })),
        )
            .into_response();
    };

    let input_path = PathBuf::from(trimmed);
    let output_path = match resolve_same_dir_output_path(&input_path) {
        Ok(p) => p,
        Err(err) => {
            drop(slot_guard);
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": "invalid_input_path", "message": err.to_string() })),
            )
                .into_response();
        }
    };

    let seq = state.next_id.fetch_add(1, Ordering::Relaxed);
    let job_id = format!("mock-restore-{seq}");
    let out_str = output_path.to_string_lossy().to_string();
    let cancel_flag = Arc::new(AtomicBool::new(false));

    let record = RestoreJobRecord {
        job_id: job_id.clone(),
        id: job_id.clone(),
        status: RestoreJobStatus::Running,
        stage: "queued".to_string(),
        progress: 0.0,
        message: Some("mock restore queued".to_string()),
        input_path: trimmed.to_string(),
        output_path: out_str.clone(),
        geometry: None,
        timings: None,
        error: None,
    };

    if let Ok(mut jobs) = state.jobs.write() {
        jobs.insert(job_id.clone(), record);
    }
    if let Ok(mut active) = state.active_cancel.write() {
        *active = Some((job_id.clone(), Arc::clone(&cancel_flag)));
    }
    state.ctx.base.reset_cancel();

    let bg_state = Arc::clone(&state);
    let bg_job_id = job_id.clone();
    let resolution_mode = params.resolution_mode;
    let total_steps = params.steps;

    tokio::spawn(async move {
        let _guard = slot_guard;
        let started = Instant::now();
        let stages: [(&str, usize, f32); 5] = [
            ("ffmpeg_decode", NODE_FFMPEG_DECODE, 0.10),
            ("vae_encode", NODE_VAE_ENCODE, 0.25),
            ("nadit_3b", NODE_NADIT_3B, 0.70),
            ("vae_decode", NODE_VAE_DECODE, 0.90),
            ("ffmpeg_encode", NODE_FFMPEG_ENCODE, 0.98),
        ];

        for (idx, (stage_name, node_id, frac)) in stages.iter().enumerate() {
            if cancel_flag.load(Ordering::Relaxed) || bg_state.ctx.base.is_cancelled() {
                if let Ok(mut jobs) = bg_state.jobs.write()
                    && let Some(rec) = jobs.get_mut(&bg_job_id)
                {
                    rec.status = RestoreJobStatus::Cancelled;
                    rec.stage = "cancelled".to_string();
                    rec.message = Some("mock job cancelled".to_string());
                }
                bg_state.ctx.base.set_progress(ProgressSnapshot::idle());
                if let Ok(mut active) = bg_state.active_cancel.write()
                    && active.as_ref().is_some_and(|(id, _)| id == &bg_job_id)
                {
                    *active = None;
                }
                return;
            }
            bg_state.ctx.base.trace.inc_node(*node_id);
            bg_state.ctx.base.set_progress(ProgressSnapshot {
                active: true,
                stage: (*stage_name).to_string(),
                step: idx + 1,
                total_steps: stages.len(),
                fraction: *frac,
                message: Some(format!("mock {stage_name}")),
                elapsed_secs: started.elapsed().as_secs_f64(),
                eta_secs: None,
            });
            if let Ok(mut jobs) = bg_state.jobs.write()
                && let Some(rec) = jobs.get_mut(&bg_job_id)
            {
                rec.stage = (*stage_name).to_string();
                rec.progress = *frac;
                rec.message = Some(format!("mock {stage_name}"));
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        let geom = compute_geometry(640, 360, 46, resolution_mode).unwrap_or(GeometryPlan {
            orig_w: 640,
            orig_h: 360,
            target_h: if resolution_mode == ResolutionMode::P720 {
                720
            } else {
                480
            },
            scaled_w: 852,
            padded_w: 864,
            pad_right: 12,
            orig_frames: 46,
            padded_frames: 49,
        });
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        let timings = StageTimings {
            decode_ms: total_ms * 0.05,
            vae_encode_ms: total_ms * 0.15,
            dit_ms: total_ms * 0.55,
            vae_decode_ms: total_ms * 0.20,
            encode_ms: total_ms * 0.05,
            total_ms,
            peak_memory_bytes: 512 * 1024 * 1024,
            cache_hit_steps: 0,
            total_diffusion_steps: total_steps,
        };

        if let Ok(mut jobs) = bg_state.jobs.write()
            && let Some(rec) = jobs.get_mut(&bg_job_id)
        {
            rec.status = RestoreJobStatus::Completed;
            rec.stage = "completed".to_string();
            rec.progress = 1.0;
            rec.message = Some("mock restoration completed".to_string());
            rec.geometry = Some(geom);
            rec.timings = Some(timings);
        }
        bg_state.ctx.base.set_progress(ProgressSnapshot::idle());
        bg_state.ctx.base.update_stats(|st| {
            st.requests_completed += 1;
        });
        if let Ok(mut active) = bg_state.active_cancel.write()
            && active.as_ref().is_some_and(|(id, _)| id == &bg_job_id)
        {
            *active = None;
        }
    });

    (
        StatusCode::ACCEPTED,
        Json(json!({
            "job_id": job_id,
            "id": job_id,
            "status": "running",
            "stage": "queued",
            "progress": 0.0,
            "output_path": out_str,
        })),
    )
        .into_response()
}

async fn mock_restore_get_job(
    State(state): State<Arc<MockRestoreState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    let rec = state
        .jobs
        .read()
        .ok()
        .and_then(|jobs| jobs.get(&job_id).cloned());
    match rec {
        Some(record) => (StatusCode::OK, Json(record)).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(
                json!({ "error": "job_not_found", "message": format!("job `{job_id}` not found") }),
            ),
        )
            .into_response(),
    }
}

async fn mock_restore_job_events(
    State(state): State<Arc<MockRestoreState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    let rec = state
        .jobs
        .read()
        .ok()
        .and_then(|jobs| jobs.get(&job_id).cloned());
    let Some(record) = rec else {
        return (
            StatusCode::NOT_FOUND,
            Json(
                json!({ "error": "job_not_found", "message": format!("job `{job_id}` not found") }),
            ),
        )
            .into_response();
    };
    let event_name = if record.status.is_terminal() {
        record.status.as_str().to_string()
    } else {
        "progress".to_string()
    };
    let payload = serde_json::to_string(&record).unwrap_or_else(|_| "{}".to_string());
    let event = Event::default().event(event_name).data(payload);
    Sse::new(stream::iter(vec![Ok::<Event, Infallible>(event)]))
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn mock_restore_cancel_job(
    State(state): State<Arc<MockRestoreState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    let rec = state
        .jobs
        .read()
        .ok()
        .and_then(|jobs| jobs.get(&job_id).cloned());
    let Some(record) = rec else {
        return (
            StatusCode::NOT_FOUND,
            Json(
                json!({ "error": "job_not_found", "message": format!("job `{job_id}` not found") }),
            ),
        )
            .into_response();
    };
    if record.status.is_terminal() {
        return (
            StatusCode::OK,
            Json(json!({ "job_id": job_id, "cancelled": false, "status": record.status })),
        )
            .into_response();
    }
    if let Ok(guard) = state.active_cancel.read()
        && let Some((ref active_id, ref flag)) = *guard
        && active_id == &job_id
    {
        flag.store(true, Ordering::SeqCst);
    }
    state.ctx.base.request_cancel();
    (
        StatusCode::OK,
        Json(json!({ "job_id": job_id, "cancelled": true, "status": "cancelling" })),
    )
        .into_response()
}
