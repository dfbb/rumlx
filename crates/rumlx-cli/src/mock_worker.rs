use std::convert::Infallible;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use axum::Json;
use axum::Router;
use axum::extract::{Multipart, Request, State};
use axum::http::{HeaderName, HeaderValue, StatusCode};
use axum::middleware;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use futures_util::stream;
use image::{ImageBuffer, Rgb};
use rumlx_core::{
    GraphEdge, GraphNode, ModelEntry, ModelGraphSpec, ModelKind, ProgressSnapshot,
    TraceRegistry,
};
use rumlx_image::{
    GenerateImageParams, GeneratedImageResult, ImageAdmissionLimits, ImageBackend, ImageError,
    ImageGenerationDefaults, TextEncoderPolicy, build_image_router,
};
use rumlx_restore::{
    GeometryPlan, JobCancelState, NODE_FFMPEG_DECODE, NODE_FFMPEG_ENCODE, NODE_NADIT_3B,
    NODE_VAE_DECODE, NODE_VAE_ENCODE, PipelineError, ResolutionMode, RestoreBackend,
    RestoreEffectiveParams, RestoreJobParams, RestoreProgress, RestoreRouterState,
    RestoreRunResult, StageTimings, VideoProbe, build_restore_routes, compute_geometry,
};
use rumlx_server::{
    WorkerServerState, build_base_router, is_loopback_bind_host, serve_worker,
    serve_worker_loopback_strict,
};
use rumlx_tts::{
    SynthesisStats, TtsBackend, TtsError, TtsRouterState, TtsRuntimeParams, ValidatedSpeechRequest,
    build_tts_router,
};
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, mpsc};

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
pub async fn run_mock_worker(cfg: rumlx_server::WorkerLaunchConfig) -> anyhow::Result<()> {
    let rumlx_server::WorkerLaunchConfig {
        entry,
        effective_params: params_json,
        host,
        port,
        memory_cap_bytes,
        metal_wired_cap_bytes,
        data_dir,
        shutdown_rx,
    } = cfg;
    let kind = entry.kind;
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

    let router = match kind {
        ModelKind::Llm => build_base_router(base).merge(
            Router::new()
                .route("/v1/chat/completions", post(mock_chat_completions))
                .route("/api/mock/params", get(mock_params_handler))
                .with_state(ctx),
        ),
        ModelKind::Image => build_mock_image_router(ctx),
        ModelKind::Tts => build_mock_tts_router(ctx),
        ModelKind::Asr => build_base_router(base).merge(
            Router::new()
                .route("/v1/audio/transcriptions", post(mock_asr_transcriptions))
                .route("/api/mock/params", get(mock_params_handler))
                .with_state(ctx),
        ),
        ModelKind::Video => build_base_router(base).merge(
            Router::new()
                .route("/v1/videos/generations", post(mock_video_generations))
                .route("/api/mock/params", get(mock_params_handler))
                .with_state(ctx),
        ),
        ModelKind::Restore => build_base_router(base).merge(build_mock_restore_router(ctx)),
    };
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
                if idx == chunks.len() {
                    let completion_tokens = chunks.len() as u64;
                    base.update_stats(|st| {
                        st.requests_completed += 1;
                        st.prompt_tokens += prompt_tokens;
                        st.completion_tokens += completion_tokens;
                        st.total_tokens = st.prompt_tokens + st.completion_tokens;
                        st.decode_tok_s = Some(84.2);
                        st.prefill_tok_s = Some(1420.0);
                        st.ttft_ms = Some(started.elapsed().as_millis().max(12) as f64);
                        st.mtp_acceptance_rate = Some(0.78);
                        st.prefix_cache_hit_rate = Some(0.86);
                    });
                    let final_payload = json!({
                        "id": format!("chatcmpl-mock-{created}"),
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": "stop"
                        }],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens
                        }
                    });
                    return Some((
                        Ok::<Event, Infallible>(Event::default().data(final_payload.to_string())),
                        (idx + 1, chunks, false),
                    ));
                }
                if idx > chunks.len() {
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

/// Deterministic mock [`ImageBackend`] adapter plugged directly into `rumlx_image`'s
/// production router (`build_image_router`).
struct MockImageAdapter;

#[async_trait]
impl ImageBackend for MockImageAdapter {
    fn defaults(&self) -> ImageGenerationDefaults {
        ImageGenerationDefaults {
            width: 256,
            height: 256,
            steps: 4,
            guidance: 1.0,
        }
    }

    fn admission_limits(&self) -> ImageAdmissionLimits {
        ImageAdmissionLimits::for_dimensions(TextEncoderPolicy::Resident, 1024, 1024, 1)
    }

    async fn generate(
        &self,
        params: GenerateImageParams,
        state: Arc<WorkerServerState>,
        permit: OwnedSemaphorePermit,
    ) -> (
        Result<GeneratedImageResult, ImageError>,
        Option<OwnedSemaphorePermit>,
    ) {
        let started = Instant::now();
        state.trace.inc_node(0); // TextEnc

        for step in 1..=params.steps {
            if state.is_cancelled() {
                return (
                    Err(ImageError::Cancelled {
                        step,
                        total_steps: params.steps,
                    }),
                    Some(permit),
                );
            }
            state.set_progress(ProgressSnapshot::in_progress(
                "denoise",
                step,
                params.steps,
                Some(format!("DiT 去噪第 {step}/{} 步", params.steps)),
            ));
            for layer in 1..=32 {
                state.trace.inc_node(layer);
            }
            tokio::time::sleep(Duration::from_millis(30)).await;
        }

        state.trace.inc_node(33); // VAE

        // Render a synthetic gradient PNG (capped at 128x128 preview for mock speed).
        let w = params.width.min(128);
        let h = params.height.min(128);
        let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(w, h, |x, y| {
            let r = ((x * 255) / w.max(1)) as u8;
            let g = ((y * 255) / h.max(1)) as u8;
            let b = 180u8.saturating_sub(((x + y) / 2) as u8 / 2);
            Rgb([r, g, b])
        });
        let mut png_bytes = Vec::new();
        let mut cursor = Cursor::new(&mut png_bytes);
        if let Err(err) = img.write_to(&mut cursor, image::ImageFormat::Png) {
            return (
                Err(ImageError::Other(format!("mock PNG encode failed: {err}"))),
                Some(permit),
            );
        }

        let elapsed = started.elapsed().as_secs_f64().max(0.01);
        (
            Ok(GeneratedImageResult {
                png_bytes,
                width: w,
                height: h,
                seed: params.seed,
                steps_executed: params.steps,
                elapsed_secs: elapsed,
                steps_per_sec: params.steps as f64 / elapsed,
                prompt_cache_hit: false,
            }),
            Some(permit),
        )
    }
}

fn build_mock_image_router(ctx: Arc<MockWorkerContext>) -> Router {
    let base = Arc::clone(&ctx.base);
    let backend: Arc<dyn ImageBackend> = Arc::new(MockImageAdapter);
    let params_route = Router::new()
        .route("/api/mock/params", get(mock_params_handler))
        .with_state(ctx);
    build_image_router(base, backend).merge(params_route)
}

/* ==================== 3. Mock TTS ==================== */

/// Deterministic mock [`TtsBackend`] adapter plugged directly into `rumlx_tts`'s
/// production router (`build_tts_router`) so `--mock-workers` exercises real JSON/multipart
/// parsing, `ref_text` validation, `speed == 1.0` gating, and streaming WAV/PCM framing.
struct MockTtsAdapter {
    sample_rate: u32,
    last_ref_text: Arc<std::sync::Mutex<Option<String>>>,
}

impl TtsBackend for MockTtsAdapter {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn synthesize(
        &self,
        req: ValidatedSpeechRequest,
        server_state: Arc<WorkerServerState>,
        chunk_tx: mpsc::UnboundedSender<Result<Vec<f32>, TtsError>>,
    ) -> tokio::task::JoinHandle<Result<SynthesisStats, TtsError>> {
        let sr = self.sample_rate;
        let captured_ref_text = req
            .options
            .references
            .first()
            .map(|r| r.ref_text.trim().to_string())
            .filter(|s| !s.is_empty());
        if let Ok(mut guard) = self.last_ref_text.lock() {
            *guard = captured_ref_text;
        }

        tokio::spawn(async move {
            let total_nodes = server_state.trace.spec().nodes.len();
            for step in 0..4u32 {
                record_llm_step(&server_state, total_nodes, step);
            }

            // Synthesize a valid 0.5s 440 Hz sine wave (24 kHz mono f32 PCM).
            let num_samples = (sr / 2) as usize;
            let samples: Vec<f32> = (0..num_samples)
                .map(|i| {
                    let t = i as f32 / sr as f32;
                    (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.25
                })
                .collect();
            let _ = chunk_tx.send(Ok(samples));

            server_state.update_stats(|st| {
                st.requests_completed += 1;
                st.total_audio_secs += 0.5;
                st.rtf = Some(0.18);
                st.audio_speedup = Some(5.5);
            });

            Ok(SynthesisStats {
                sample_rate: sr,
                total_frames: 1,
                total_samples: num_samples,
                audio_secs: 0.5,
                elapsed_secs: 0.5 / 5.5,
                rtf: 0.18,
                audio_speedup: 5.5,
            })
        })
    }
}

async fn inject_mock_ref_text(
    State(captured): State<Arc<std::sync::Mutex<Option<String>>>>,
    req: Request,
    next: middleware::Next,
) -> Response {
    let is_speech = req.method() == axum::http::Method::POST
        && req.uri().path() == "/v1/audio/speech";
    if is_speech && let Ok(mut guard) = captured.lock() {
        *guard = None;
    }
    let mut resp = next.run(req).await;
    if is_speech
        && resp.status().is_success()
        && let Ok(mut guard) = captured.lock()
        && let Some(ref_text) = guard.take()
        && let Ok(val) = HeaderValue::from_str(&ref_text)
    {
        resp.headers_mut()
            .insert(HeaderName::from_static("x-mock-ref-text"), val);
    }
    resp
}

fn build_mock_tts_router(ctx: Arc<MockWorkerContext>) -> Router {
    let last_ref_text = Arc::new(std::sync::Mutex::new(None));
    let backend: Arc<dyn TtsBackend> = Arc::new(MockTtsAdapter {
        sample_rate: 24_000,
        last_ref_text: Arc::clone(&last_ref_text),
    });
    let defaults = TtsRuntimeParams::from_json(&ctx.params_json);
    let router_state = Arc::new(TtsRouterState::new(
        Arc::clone(&ctx.base),
        backend,
        defaults,
    ));
    let tts_router = build_tts_router(router_state).layer(middleware::from_fn_with_state(
        last_ref_text,
        inject_mock_ref_text,
    ));
    let params_route = Router::new()
        .route("/api/mock/params", get(mock_params_handler))
        .with_state(ctx);
    tts_router.merge(params_route)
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

/// Deterministic mock [`RestoreBackend`] adapter plugged directly into `rumlx_restore`'s
/// production router (`build_restore_routes`) so `--mock-workers` exercises real single-slot
/// locking, `JobStore` eviction, `ActiveRestoreGuard`, and `JobCancelState` cancellation.
struct MockRestoreBackend {
    base: Arc<WorkerServerState>,
}

#[async_trait]
impl RestoreBackend for MockRestoreBackend {
    async fn probe_input(
        &self,
        _input_path: PathBuf,
        mode: ResolutionMode,
    ) -> Result<(VideoProbe, GeometryPlan), PipelineError> {
        let geom = compute_geometry(640, 360, 46, mode).unwrap_or(GeometryPlan {
            orig_w: 640,
            orig_h: 360,
            target_h: if mode == ResolutionMode::P720 { 720 } else { 480 },
            scaled_w: 852,
            padded_w: 864,
            pad_right: 12,
            orig_frames: 46,
            padded_frames: 49,
        });
        let probe = VideoProbe {
            width: geom.orig_w,
            height: geom.orig_h,
            fps_expr: "30/1".to_string(),
            fps_f64: 30.0,
            frame_count: geom.orig_frames,
            has_audio: true,
            video_stream_index: 0,
        };
        Ok((probe, geom))
    }

    async fn run_job(
        &self,
        input_path: PathBuf,
        output_path: PathBuf,
        params: RestoreJobParams,
        cancel_state: Arc<JobCancelState>,
        on_progress: Arc<dyn Fn(RestoreProgress) + Send + Sync>,
    ) -> Result<RestoreRunResult, PipelineError> {
        let started = Instant::now();
        let stages: [(&str, usize, f32); 5] = [
            ("ffmpeg_decode", NODE_FFMPEG_DECODE, 0.10),
            ("vae_encode", NODE_VAE_ENCODE, 0.25),
            ("nadit_3b", NODE_NADIT_3B, 0.70),
            ("vae_decode", NODE_VAE_DECODE, 0.90),
            ("ffmpeg_encode", NODE_FFMPEG_ENCODE, 0.98),
        ];

        for (idx, (stage_name, node_id, frac)) in stages.iter().enumerate() {
            if cancel_state.is_cancelled() {
                return Err(PipelineError::Cancelled);
            }
            self.base.trace.inc_node(*node_id);
            on_progress(RestoreProgress {
                stage: (*stage_name).to_string(),
                step: idx + 1,
                total_steps: stages.len(),
                fraction: *frac,
                message: Some(format!("mock {stage_name}")),
                node_id: Some(*node_id),
            });
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        if !cancel_state.try_begin_commit() {
            return Err(PipelineError::Cancelled);
        }

        let resolution_mode = params.resolution_mode;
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
            total_diffusion_steps: params.steps,
        };

        Ok(RestoreRunResult {
            input_path,
            output_path,
            geometry: geom,
            timings,
        })
    }
}

pub(crate) fn build_mock_restore_router(ctx: Arc<MockWorkerContext>) -> Router {
    let defaults = RestoreEffectiveParams::from_json(&ctx.params_json, None).unwrap_or_default();
    let backend: Arc<dyn RestoreBackend> = Arc::new(MockRestoreBackend {
        base: Arc::clone(&ctx.base),
    });
    let restore_state = Arc::new(RestoreRouterState::new(
        Arc::clone(&ctx.base),
        defaults,
        backend,
    ));

    let params_route = Router::new()
        .route("/api/mock/params", get(mock_params_handler))
        .with_state(ctx);

    build_restore_routes(restore_state).merge(params_route)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rumlx_core::{ArchitectureId, ModelCapabilities};

    #[tokio::test]
    async fn test_mock_llm_stream_emits_terminal_finish_reason_and_usage_before_done() {
        let entry = ModelEntry {
            id: "Mock-Qwen4-Alpha".to_string(),
            name: "Mock-Qwen4-Alpha".to_string(),
            path: PathBuf::from("/nonexistent/mock-qwen4"),
            kind: ModelKind::Llm,
            arch: ArchitectureId::Qwen4Moe,
            capabilities: ModelCapabilities {
                chat: true,
                ..Default::default()
            },
            disk_bytes: 0,
            default_params: json!({}),
        };
        let trace = Arc::new(TraceRegistry::new(build_mock_graph(ModelKind::Llm, &entry)));
        let base = Arc::new(WorkerServerState::new(entry, trace));
        let ctx = Arc::new(MockWorkerContext {
            base,
            params_json: json!({}),
            memory_cap_bytes: 0,
            metal_wired_cap_bytes: 0,
            data_dir: PathBuf::from("/tmp"),
        });

        let resp = mock_chat_completions(
            State(ctx),
            Json(json!({
                "model": "Mock-Qwen4-Alpha",
                "stream": true,
                "messages": [{ "role": "user", "content": "ping" }]
            })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let body = String::from_utf8(bytes.to_vec()).unwrap();
        let data_lines: Vec<&str> = body
            .lines()
            .filter_map(|line| line.strip_prefix("data:").map(str::trim))
            .collect();
        assert!(data_lines.len() >= 2, "expected delta + terminal + [DONE] SSE lines");
        assert_eq!(data_lines.last().copied(), Some("[DONE]"));

        let terminal: Value = serde_json::from_str(data_lines[data_lines.len() - 2]).unwrap();
        assert_eq!(terminal["choices"][0]["finish_reason"], "stop");
        assert_eq!(terminal["choices"][0]["delta"], json!({}));
        let prompt_tokens = terminal["usage"]["prompt_tokens"].as_u64().unwrap();
        let completion_tokens = terminal["usage"]["completion_tokens"].as_u64().unwrap();
        let total_tokens = terminal["usage"]["total_tokens"].as_u64().unwrap();
        assert!(completion_tokens > 0);
        assert_eq!(total_tokens, prompt_tokens + completion_tokens);
    }
}
