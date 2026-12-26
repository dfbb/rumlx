use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;
use rumlx_core::{
    CoreError, GIB, HardwareProfile, MemoryBudget, ModelEntry, ModelFactory, ModelKind,
};
use rumlx_ctl::{CtlError, LogRingBuffer, Supervisor, SupervisorConfig, build_ctl_router};
use serde_json::{Value, json};
use tokio::net::TcpListener;

struct RecordingFactory {
    kind: ModelKind,
    budget: MemoryBudget,
    seen_params: Arc<Mutex<Vec<Value>>>,
    calls: Arc<AtomicUsize>,
}

impl ModelFactory for RecordingFactory {
    fn kind(&self) -> ModelKind {
        self.kind
    }

    fn estimate_budget(
        &self,
        _entry: &ModelEntry,
        params: &Value,
        _hw: &HardwareProfile,
    ) -> Result<MemoryBudget, CoreError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.seen_params.lock().push(params.clone());
        Ok(self.budget)
    }
}

fn create_mock_llm_dir(root: &std::path::Path, name: &str) {
    let dir = root.join(name);
    std::fs::create_dir_all(&dir).expect("mkdir model");
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&json!({
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "vision_config": {}
        }))
        .unwrap(),
    )
    .expect("write config.json");
}

#[test]
fn test_log_ring_buffer_caps_and_stderr_tail() {
    let mut ring = LogRingBuffer::new(5);
    for i in 0..8 {
        ring.push_stdout(&format!("out-{i}"));
    }
    ring.push_stderr("err-1");
    ring.push_stderr("err-2");
    let lines = ring.tail(10);
    assert_eq!(lines.len(), 5);
    assert!(lines.last().unwrap().contains("err-2"));
    assert_eq!(ring.stderr_tail_string(), "err-1\nerr-2");
}

#[tokio::test]
async fn test_supervisor_admission_rejection_and_params_persistence() {
    let models_tmp = tempfile::tempdir().expect("models tmp");
    let data_tmp = tempfile::tempdir().expect("data tmp");
    create_mock_llm_dir(models_tmp.path(), "mock-qwen4-huge");

    let seen_params = Arc::new(Mutex::new(Vec::new()));
    let calls = Arc::new(AtomicUsize::new(0));

    // Deliberately request an impossible 1024 TiB RAM cap so check_admission MUST reject.
    let huge_factory = Arc::new(RecordingFactory {
        kind: ModelKind::Llm,
        budget: MemoryBudget {
            resident_weights_bytes: 512 * GIB,
            runtime_workspace_bytes: 512 * GIB,
            metal_wired_bytes: 512 * GIB,
            hard_ram_cap_bytes: 1024 * GIB,
        },
        seen_params: Arc::clone(&seen_params),
        calls: Arc::clone(&calls),
    });

    let cfg = SupervisorConfig {
        worker_bin: PathBuf::from("/usr/bin/false"),
        host: "127.0.0.1".to_string(),
        serve_port: 19900,
        models_dirs: vec![models_tmp.path().to_path_buf()],
        data_dir: data_tmp.path().to_path_buf(),
        mock_workers: true,
        factories: vec![huge_factory],
    };

    let sup = Supervisor::new(cfg).expect("supervisor new");

    // Persist parameter overrides via update_model_params.
    let updated = sup
        .update_model_params(
            "mock-qwen4-huge",
            json!({ "max_context": 8192, "language_only": true }),
        )
        .expect("update params");
    assert!(!updated.compatible);
    assert_eq!(updated.effective_params["max_context"], 8192);
    assert_eq!(updated.effective_params["language_only"], true);

    // Starting must invoke factory with frozen effective_params and then fail admission.
    seen_params.lock().clear();
    let err = sup
        .start_model("mock-qwen4-huge", Some(json!({ "enable_mtp": false })))
        .await
        .expect_err("1024 GiB budget must be rejected by check_admission");
    assert!(
        matches!(err, CtlError::AdmissionDenied(_)),
        "expected AdmissionDenied, got {err:?}"
    );

    let recorded = seen_params.lock();
    assert_eq!(recorded.len(), 1, "factory must be called once per start");
    assert_eq!(recorded[0]["max_context"], 8192);
    assert_eq!(recorded[0]["language_only"], true);
    assert_eq!(recorded[0]["enable_mtp"], false);
}

#[tokio::test]
async fn test_embedded_web_assets_and_api_routes() {
    let models_tmp = tempfile::tempdir().expect("models tmp");
    let data_tmp = tempfile::tempdir().expect("data tmp");
    create_mock_llm_dir(models_tmp.path(), "mock-qwen4-ui");

    let cfg = SupervisorConfig {
        worker_bin: PathBuf::from("/usr/bin/false"),
        host: "127.0.0.1".to_string(),
        serve_port: 19910,
        models_dirs: vec![models_tmp.path().to_path_buf()],
        data_dir: data_tmp.path().to_path_buf(),
        mock_workers: true,
        factories: Vec::new(),
    };
    let sup = Supervisor::new(cfg).expect("supervisor");
    let router = build_ctl_router(sup);

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // Embedded HTML / CSS / JS assets
    let idx = client.get(format!("{base}/")).send().await.unwrap();
    assert_eq!(idx.status(), 200);
    let html = idx.text().await.unwrap();
    assert!(html.contains("rumlx") && html.contains("/app.js"));

    let js = client.get(format!("{base}/visualizer.js")).send().await.unwrap();
    assert_eq!(js.status(), 200);
    assert!(
        js.headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .contains("javascript")
    );

    // /api/system & /api/models
    let sys: Value = client
        .get(format!("{base}/api/system"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(sys["serve_port"], 19910);
    assert_eq!(sys["mock_workers"], true);
    assert!(sys["total_ram_bytes"].as_u64().unwrap() > 0);
    assert!(sys["param_enums"]["step_cache_mode"].is_array());
    assert!(sys["param_enums"]["ple_mode"].is_array());
    let modalities = sys["modalities"].as_array().expect("modalities array");
    assert_eq!(modalities.len(), 6);
    assert!(
        modalities
            .iter()
            .any(|m| m["kind"] == "restore" && m["port_offset"] == 6 && m["local_only"] == true)
    );

    let models: Value = client
        .get(format!("{base}/api/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models["models"].as_array().unwrap().len(), 1);
    assert_eq!(models["models"][0]["port"], 19911);

    // Unknown API route returns 404 JSON (not HTML fallback)
    let missing = client.get(format!("{base}/api/does-not-exist")).send().await.unwrap();
    assert_eq!(missing.status(), 404);

    // Proxy to stopped worker returns 503
    let stopped_proxy = client
        .get(format!("{base}/proxy/llm/health"))
        .send()
        .await
        .unwrap();
    assert_eq!(stopped_proxy.status(), 503);

    server.abort();
}

#[tokio::test]
async fn test_embedded_web_assets_protocol_fixes() {
    let models_tmp = tempfile::tempdir().expect("models tmp");
    let data_tmp = tempfile::tempdir().expect("data tmp");
    create_mock_llm_dir(models_tmp.path(), "mock-qwen4-ui");

    let cfg = SupervisorConfig {
        worker_bin: PathBuf::from("/usr/bin/false"),
        host: "127.0.0.1".to_string(),
        serve_port: 19920,
        models_dirs: vec![models_tmp.path().to_path_buf()],
        data_dir: data_tmp.path().to_path_buf(),
        mock_workers: true,
        factories: Vec::new(),
    };
    let sup = Supervisor::new(cfg).expect("supervisor");
    let router = build_ctl_router(sup);

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    let html = client.get(format!("{base}/")).send().await.unwrap().text().await.unwrap();
    assert!(
        html.contains(r#"id="vid-fps""#) && html.contains(r#"value="24""#),
        "index.html default video FPS must be 24"
    );
    assert!(
        html.contains(r#"id="img-strength""#) && html.contains(r#"value="0.65""#),
        "index.html default image strength must be 0.65"
    );

    let app_js = client
        .get(format!("{base}/app.js"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(app_js.contains("parseFiniteNumber"));
    assert!(app_js.contains("isFishDrama3"));
    assert!(app_js.contains("wrapPcm16AsWav"));
    assert!(app_js.contains("x-audio-sample-rate"));
    assert!(app_js.contains("applyVideoDefaultsFromModel"));
    assert!(app_js.contains("mic-recording.wav"));
    assert!(
        !app_js.contains("MediaRecorder"),
        "ASR recording must use AudioContext PCM -> 16 kHz WAV instead of MediaRecorder .webm"
    );

    server.abort();
}

#[tokio::test]
async fn test_embedded_web_chat_truncation_and_cancel_guards() {
    let models_tmp = tempfile::tempdir().expect("models tmp");
    let data_tmp = tempfile::tempdir().expect("data tmp");
    create_mock_llm_dir(models_tmp.path(), "mock-qwen4-ui");

    let cfg = SupervisorConfig {
        worker_bin: PathBuf::from("/usr/bin/false"),
        host: "127.0.0.1".to_string(),
        serve_port: 19925,
        models_dirs: vec![models_tmp.path().to_path_buf()],
        data_dir: data_tmp.path().to_path_buf(),
        mock_workers: true,
        factories: Vec::new(),
    };
    let sup = Supervisor::new(cfg).expect("supervisor");
    let router = build_ctl_router(sup);

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    let html = client.get(format!("{base}/")).send().await.unwrap().text().await.unwrap();
    let max_tokens_line = html
        .lines()
        .find(|line| line.contains(r#"id="chat-max-tokens""#))
        .expect("index.html must define #chat-max-tokens");
    assert!(
        max_tokens_line.contains(r#"value="""#) && !max_tokens_line.contains(r#"value="1024""#),
        "chat-max-tokens must default to empty auto value, got: {max_tokens_line}"
    );
    assert!(
        max_tokens_line.contains(r#"max="1048576""#) && !max_tokens_line.contains(r#"max="32768""#),
        "chat-max-tokens max must be 1048576, got: {max_tokens_line}"
    );

    let app_js = client
        .get(format!("{base}/app.js"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        !app_js.contains("parsePositiveNumber(document.getElementById('chat-max-tokens').value, 1024)"),
        "chat-max-tokens must not fall back to 1024"
    );
    assert!(
        app_js.contains("if (explicitMaxTokens !== null)") && app_js.contains("reqBody.max_tokens"),
        "app.js must omit max_tokens when chat-max-tokens is blank"
    );
    assert!(
        app_js.contains("function processChatSsePayload")
            && app_js.contains("function finalizeChatStreamState")
            && app_js.contains("decoder.decode()"),
        "app.js must implement pure SSE helpers and trailing decoder.decode() flush"
    );
    assert!(
        app_js.contains("streamState.finishReason === 'length'")
            && app_js.contains("streamState.finishReason === 'content_filter'")
            && app_js.contains("streamState.finishReason === 'cancelled'")
            && app_js.contains("streamState.streamError")
            && app_js.contains("!streamState.sawDone && !streamState.finishReason")
            && app_js.contains("chat-msg-notice"),
        "app.js must surface finish_reason, chunk.error, and premature EOF via .chat-msg-notice"
    );
    assert!(
        app_js.contains("if (state.chatAbort) return;") && app_js.contains("!e.isComposing"),
        "app.js must guard sendChatMessage overlap and IME composition Enter presses"
    );
    assert!(
        app_js.contains("function stopChatGeneration()")
            && app_js.contains("/proxy/llm/api/cancel/")
            && app_js.contains("'/proxy/llm/api/cancel'"),
        "app.js must send per-request cancel with fallback in stopChatGeneration"
    );

    let styles_css = client
        .get(format!("{base}/styles.css"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        styles_css.contains(".chat-msg-notice"),
        "styles.css must style .chat-msg-notice"
    );

    server.abort();
}

#[tokio::test]
async fn test_supervisor_shutdown_broadcast_wakes_subscribers() {
    let models_tmp = tempfile::tempdir().expect("models tmp");
    let data_tmp = tempfile::tempdir().expect("data tmp");
    let cfg = SupervisorConfig {
        worker_bin: PathBuf::from("/usr/bin/false"),
        host: "127.0.0.1".to_string(),
        serve_port: 19930,
        models_dirs: vec![models_tmp.path().to_path_buf()],
        data_dir: data_tmp.path().to_path_buf(),
        mock_workers: true,
        factories: Vec::new(),
    };
    let sup = Supervisor::new(cfg).expect("supervisor");
    let mut rx = sup.subscribe_shutdown();
    assert!(!*rx.borrow());

    sup.trigger_shutdown();
    rx.changed().await.expect("shutdown broadcast");
    assert!(*rx.borrow());
}
