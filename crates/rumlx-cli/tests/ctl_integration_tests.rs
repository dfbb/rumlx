use std::fs;
use std::net::TcpListener;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU16, Ordering};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use futures_util::StreamExt;
use rumlx_audio_io::encode_wav_pcm16;
use serde_json::{Value, json};
use tempfile::TempDir;

const RUMLX_BIN: &str = env!("CARGO_BIN_EXE_rumlx");
static NEXT_BASE_PORT: AtomicU16 = AtomicU16::new(19200);

/// Finds a contiguous block of 6 free TCP ports (`base..=base+5`) on `127.0.0.1`
/// so parallel integration tests never collide with each other or host services.
fn allocate_port_block() -> u16 {
    loop {
        let candidate = NEXT_BASE_PORT.fetch_add(10, Ordering::SeqCst);
        let mut guards = Vec::with_capacity(6);
        let mut all_free = true;
        for offset in 0..=5 {
            match TcpListener::bind(("127.0.0.1", candidate + offset)) {
                Ok(l) => guards.push(l),
                Err(_) => {
                    all_free = false;
                    break;
                }
            }
        }
        drop(guards);
        if all_free {
            return candidate;
        }
    }
}

/// Creates synthetic local model directories covering all 5 modalities (plus a second LLM
/// for testing same-modality mutual exclusion).
fn populate_mock_models_dir(root: &Path) {
    // 1a. Primary LLM
    let llm1 = root.join("Mock-Qwen4-Alpha");
    fs::create_dir_all(&llm1).unwrap();
    fs::write(
        llm1.join("config.json"),
        serde_json::to_vec_pretty(&json!({
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "vision_config": {}
        }))
        .unwrap(),
    )
    .unwrap();

    // 1b. Second LLM (for 409 Conflict same-kind mutex test)
    let llm2 = root.join("Mock-Qwen4-Beta");
    fs::create_dir_all(&llm2).unwrap();
    fs::write(
        llm2.join("config.json"),
        serde_json::to_vec_pretty(&json!({
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"]
        }))
        .unwrap(),
    )
    .unwrap();

    // 2. Image
    let img = root.join("Mock-Qwen-Image-Turbo");
    fs::create_dir_all(&img).unwrap();
    fs::write(
        img.join("model_index.json"),
        serde_json::to_vec_pretty(&json!({
            "_class_name": "QwenImage21Pipeline",
            "sample_sigmas": [1.0, 0.9, 0.8, 0.7]
        }))
        .unwrap(),
    )
    .unwrap();

    // 3. TTS (Fish Drama 3 — requires ref_text with ref_audio)
    let tts = root.join("Mock-Fish-Drama3");
    fs::create_dir_all(&tts).unwrap();
    fs::write(
        tts.join("config.json"),
        serde_json::to_vec_pretty(&json!({
            "model_type": "fish_drama3",
            "architectures": ["FishOmniModel"]
        }))
        .unwrap(),
    )
    .unwrap();

    // 4. ASR (Cohere Transcribe 2.0)
    let asr = root.join("Mock-Cohere-ASR");
    fs::create_dir_all(&asr).unwrap();
    fs::write(
        asr.join("config.json"),
        serde_json::to_vec_pretty(&json!({
            "model_type": "cohere_asr_v2",
            "architectures": ["CohereAsrV2ForConditionalGeneration"],
            "alignment_head_config": {}
        }))
        .unwrap(),
    )
    .unwrap();

    // 5. Video (FastH3 t2av-only, no transformer_ref)
    let vid = root.join("Mock-FastH3-Video");
    fs::create_dir_all(&vid).unwrap();
    fs::write(
        vid.join("modular_model_index.json"),
        serde_json::to_vec_pretty(&json!({
            "_class_name": "MiniMaxH3Pipeline",
            "transformer": ["diffusers", "MiniMaxH3Transformer3DModel"]
        }))
        .unwrap(),
    )
    .unwrap();
}

struct ServeHarness {
    child: Option<Child>,
    serve_port: u16,
    base_url: String,
    _models_dir: TempDir,
    _data_dir: TempDir,
    client: reqwest::Client,
}

impl ServeHarness {
    async fn start() -> Self {
        let models_dir = tempfile::tempdir().expect("models tempdir");
        let data_dir = tempfile::tempdir().expect("data tempdir");
        populate_mock_models_dir(models_dir.path());

        let serve_port = allocate_port_block();
        let child = Command::new(RUMLX_BIN)
            .arg("serve")
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(serve_port.to_string())
            .arg("--models-dir")
            .arg(models_dir.path())
            .arg("--data-dir")
            .arg(data_dir.path())
            .arg("--mock-workers")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn rumlx serve");

        let base_url = format!("http://127.0.0.1:{serve_port}");
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .build()
            .unwrap();

        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Ok(resp) = client.get(format!("{base_url}/api/system")).send().await
                && resp.status().is_success()
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "rumlx serve did not become ready on {base_url}"
            );
            tokio::time::sleep(Duration::from_millis(40)).await;
        }

        Self {
            child: Some(child),
            serve_port,
            base_url,
            _models_dir: models_dir,
            _data_dir: data_dir,
            client,
        }
    }

    fn kill_supervisor_immediately(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for ServeHarness {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let pid = child.id() as libc::pid_t;
            unsafe {
                libc::kill(pid, libc::SIGTERM);
            }
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                if let Ok(Some(_)) = child.try_wait() {
                    break;
                }
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        }
    }
}

fn process_alive(pid: u32) -> bool {
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    if rc == 0 {
        return true;
    }
    let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
    errno != libc::ESRCH
}

fn make_sample_wav() -> Vec<u8> {
    let samples: Vec<f32> = (0..1600)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i as f32 / 16000.0)).sin() * 0.2)
        .collect();
    encode_wav_pcm16(&samples, 16_000)
}

#[tokio::test]
async fn test_same_kind_mutex_rejects_second_start() {
    let h = ServeHarness::start().await;

    // Persist a custom parameter on Mock-Qwen4-Alpha first to also verify single-freeze --params-json.
    let put_resp = h
        .client
        .put(format!("{}/api/models/Mock-Qwen4-Alpha/params", h.base_url))
        .json(&json!({ "max_context": 16384, "enable_mtp": true }))
        .send()
        .await
        .expect("PUT params");
    assert_eq!(put_resp.status(), 200);

    // 1. Start first LLM -> 200 OK on port serve_port + 1.
    let start1 = h
        .client
        .post(format!("{}/api/models/Mock-Qwen4-Alpha/start", h.base_url))
        .json(&json!({}))
        .send()
        .await
        .expect("start llm alpha");
    assert_eq!(start1.status(), 200);
    let body1: Value = start1.json().await.unwrap();
    assert_eq!(body1["port"], h.serve_port + 1);
    assert_eq!(body1["status"]["state"], "running");

    // Verify frozen effective_params reached the child worker verbatim.
    let mock_params: Value = h
        .client
        .get(format!("{}/proxy/llm/api/mock/params", h.base_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mock_params["params"]["max_context"], 16384);
    assert_eq!(mock_params["params"]["enable_mtp"], true);

    // 2. Attempt starting a second LLM of the same kind -> MUST return 409 Conflict.
    let start2 = h
        .client
        .post(format!("{}/api/models/Mock-Qwen4-Beta/start", h.base_url))
        .json(&json!({}))
        .send()
        .await
        .expect("start llm beta");
    assert_eq!(
        start2.status(),
        409,
        "starting a second LLM while one is running must return 409 Conflict"
    );
    let err_json: Value = start2.json().await.unwrap();
    assert_eq!(err_json["error"]["code"], "kind_already_active");

    // 3. Stop first LLM, then starting second LLM succeeds.
    let stop1 = h
        .client
        .post(format!("{}/api/models/Mock-Qwen4-Alpha/stop", h.base_url))
        .send()
        .await
        .unwrap();
    assert_eq!(stop1.status(), 200);

    let start2_ok = h
        .client
        .post(format!("{}/api/models/Mock-Qwen4-Beta/start", h.base_url))
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(start2_ok.status(), 200);
}

#[tokio::test]
async fn test_crash_isolation_kill_one_worker_others_survive() {
    let h = ServeHarness::start().await;

    // Start mock LLM (+1) and mock Video (+5) simultaneously via self-exec.
    let llm_start: Value = h
        .client
        .post(format!("{}/api/models/Mock-Qwen4-Alpha/start", h.base_url))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(llm_start["status"]["state"], "running");
    let llm_port = llm_start["port"].as_u64().unwrap() as u16;
    assert_eq!(llm_port, h.serve_port + 1);

    let vid_start: Value = h
        .client
        .post(format!("{}/api/models/Mock-FastH3-Video/start", h.base_url))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(vid_start["status"]["state"], "running");
    let vid_pid = vid_start["status"]["pid"].as_u64().unwrap() as u32;
    assert_eq!(vid_start["port"].as_u64().unwrap() as u16, h.serve_port + 5);

    // Verify Video ref2va capability gating works while running (400 when transformer_ref absent).
    let vid_ref_err = h
        .client
        .post(format!(
            "{}/proxy/video/v1/videos/generations",
            h.base_url
        ))
        .json(&json!({ "prompt": "waves", "reference_image": "AAAA" }))
        .send()
        .await
        .unwrap();
    assert_eq!(vid_ref_err.status(), 400);

    // SIGKILL the Video worker process!
    unsafe {
        libc::kill(vid_pid as libc::pid_t, libc::SIGKILL);
    }

    // Control plane MUST detect crash and mark Video `crashed` with signal = 9.
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut crashed_signal = None;
    let mut llm_still_running = false;
    while Instant::now() < deadline {
        let models: Value = h
            .client
            .get(format!("{}/api/models", h.base_url))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let arr = models["models"].as_array().unwrap();
        let vid_entry = arr
            .iter()
            .find(|m| m["id"] == "Mock-FastH3-Video")
            .unwrap();
        let llm_entry = arr
            .iter()
            .find(|m| m["id"] == "Mock-Qwen4-Alpha")
            .unwrap();

        if vid_entry["status"]["state"] == "crashed" {
            crashed_signal = vid_entry["status"]["signal"].as_i64();
            llm_still_running = llm_entry["status"]["state"] == "running";
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    assert_eq!(
        crashed_signal,
        Some(libc::SIGKILL as i64),
        "Video worker must be marked crashed with SIGKILL (9)"
    );
    assert!(
        llm_still_running,
        "LLM worker must remain running when Video worker crashes"
    );

    // Direct LLM /health and proxied LLM /health + streaming SSE chat MUST still succeed!
    let direct_health = h
        .client
        .get(format!("http://127.0.0.1:{llm_port}/health"))
        .send()
        .await
        .expect("direct LLM health");
    assert_eq!(direct_health.status(), 200);

    let proxy_health = h
        .client
        .get(format!("{}/proxy/llm/health", h.base_url))
        .send()
        .await
        .expect("proxy LLM health");
    assert_eq!(proxy_health.status(), 200);

    // Verify 40-layer 256-expert graph + SSE streaming proxy work cleanly on surviving LLM.
    let graph: Value = h
        .client
        .get(format!("{}/proxy/llm/api/graph", h.base_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let moe_nodes = graph["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|n| n["num_experts"] == 256)
        .count();
    assert_eq!(moe_nodes, 40, "mock Qwen4 graph must expose 40 MoE layers");

    let sse_resp = h
        .client
        .post(format!("{}/proxy/llm/v1/chat/completions", h.base_url))
        .json(&json!({
            "model": "Mock-Qwen4-Alpha",
            "stream": true,
            "messages": [{ "role": "user", "content": "ping" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), 200);
    let mut stream = sse_resp.bytes_stream();
    let mut sse_text = String::new();
    while let Some(chunk) = stream.next().await {
        sse_text.push_str(&String::from_utf8_lossy(&chunk.unwrap()));
    }
    assert!(sse_text.contains("data: [DONE]"));

    // Crashed Video logs endpoint remains accessible.
    let logs: Value = h
        .client
        .get(format!(
            "{}/api/models/Mock-FastH3-Video/logs",
            h.base_url
        ))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(logs["status"]["state"], "crashed");
    assert!(!logs["lines"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn test_parent_death_terminates_child_workers() {
    let mut h = ServeHarness::start().await;

    // Start two mock workers (LLM + ASR).
    let llm_start: Value = h
        .client
        .post(format!("{}/api/models/Mock-Qwen4-Alpha/start", h.base_url))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let llm_pid = llm_start["status"]["pid"].as_u64().unwrap() as u32;

    let asr_start: Value = h
        .client
        .post(format!("{}/api/models/Mock-Cohere-ASR/start", h.base_url))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let asr_pid = asr_start["status"]["pid"].as_u64().unwrap() as u32;

    assert!(process_alive(llm_pid));
    assert!(process_alive(asr_pid));

    // Abruptly SIGKILL the supervising `rumlx serve` process!
    let kill_time = Instant::now();
    h.kill_supervisor_immediately();

    // Both child workers MUST self-terminate within 500 ms via pipe EOF + kqueue EVFILT_PROC.
    let deadline = kill_time + Duration::from_millis(500);
    while Instant::now() < deadline {
        if !process_alive(llm_pid) && !process_alive(asr_pid) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }

    let elapsed = kill_time.elapsed();
    let llm_still = process_alive(llm_pid);
    let asr_still = process_alive(asr_pid);

    // Clean up if assertion were ever to fail so no orphan remains.
    if llm_still {
        unsafe { libc::kill(llm_pid as libc::pid_t, libc::SIGKILL) };
    }
    if asr_still {
        unsafe { libc::kill(asr_pid as libc::pid_t, libc::SIGKILL) };
    }

    assert!(
        !llm_still && !asr_still,
        "child workers must exit within 500 ms of parent death (elapsed={elapsed:?}, llm_alive={llm_still}, asr_alive={asr_still})"
    );
    assert!(
        elapsed <= Duration::from_millis(500),
        "child exit took {elapsed:?}, expected <= 500 ms"
    );
}

#[tokio::test]
async fn test_tts_proxy_auto_fills_ref_text_from_asr() {
    // Review Focus #4 (proxy half):
    // 1. Run mock ASR returning "hello world" + mock TTS requiring non-empty ref_text.
    // 2. Submit POST /proxy/tts/v1/audio/speech (both JSON & multipart) with ref_audio and empty ref_text -> 200 OK
    //    and confirm TTS actually received ref_text == "hello world".
    // 3. Stop mock ASR and repeat -> 400 Bad Request with clear message.
    let h = ServeHarness::start().await;

    let asr_start: Value = h
        .client
        .post(format!("{}/api/models/Mock-Cohere-ASR/start", h.base_url))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(asr_start["status"]["state"], "running");

    let tts_start: Value = h
        .client
        .post(format!("{}/api/models/Mock-Fish-Drama3/start", h.base_url))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(tts_start["status"]["state"], "running");
    let tts_port = tts_start["port"].as_u64().unwrap() as u16;

    let wav_bytes = make_sample_wav();
    let wav_b64 = BASE64_STD.encode(&wav_bytes);

    // Sanity check: direct call to TTS worker with ref_audio & empty ref_text MUST fail with 400.
    let direct_fail = h
        .client
        .post(format!("http://127.0.0.1:{tts_port}/v1/audio/speech"))
        .json(&json!({
            "input": "test voice clone",
            "ref_audio": wav_b64,
            "ref_text": ""
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(direct_fail.status(), 400);

    // 1a. JSON request via proxy with ASR running -> auto-fills ref_text == "hello world" -> 200 OK!
    let proxy_json_ok = h
        .client
        .post(format!("{}/proxy/tts/v1/audio/speech", h.base_url))
        .json(&json!({
            "input": "test voice clone via proxy json",
            "ref_audio": wav_b64,
            "ref_text": ""
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(proxy_json_ok.status(), 200);
    assert_eq!(
        proxy_json_ok
            .headers()
            .get("x-mock-ref-text")
            .and_then(|v| v.to_str().ok()),
        Some("hello world")
    );
    assert_eq!(
        proxy_json_ok
            .headers()
            .get("x-rumlx-auto-ref-text")
            .and_then(|v| v.to_str().ok()),
        Some("hello world")
    );
    let audio_bytes = proxy_json_ok.bytes().await.unwrap();
    assert!(audio_bytes.starts_with(b"RIFF"), "expected valid WAV bytes");

    // 1b. Multipart request via proxy with ASR running -> auto-fills ref_text == "hello world" -> 200 OK!
    let mp_form = reqwest::multipart::Form::new()
        .text("input", "test voice clone via proxy multipart")
        .part(
            "ref_audio",
            reqwest::multipart::Part::bytes(wav_bytes.clone())
                .file_name("ref.wav")
                .mime_str("audio/wav")
                .unwrap(),
        );
    let proxy_mp_ok = h
        .client
        .post(format!("{}/proxy/tts/v1/audio/speech", h.base_url))
        .multipart(mp_form)
        .send()
        .await
        .unwrap();
    assert_eq!(proxy_mp_ok.status(), 200);
    assert_eq!(
        proxy_mp_ok
            .headers()
            .get("x-mock-ref-text")
            .and_then(|v| v.to_str().ok()),
        Some("hello world")
    );
    let mp_audio = proxy_mp_ok.bytes().await.unwrap();
    assert!(mp_audio.starts_with(b"RIFF"));

    // 2. Stop mock ASR and repeat both JSON & multipart -> MUST return 400 Bad Request with clear message!
    let stop_asr = h
        .client
        .post(format!("{}/api/models/Mock-Cohere-ASR/stop", h.base_url))
        .send()
        .await
        .unwrap();
    assert_eq!(stop_asr.status(), 200);

    let proxy_json_err = h
        .client
        .post(format!("{}/proxy/tts/v1/audio/speech", h.base_url))
        .json(&json!({
            "input": "test without asr",
            "ref_audio": wav_b64,
            "ref_text": ""
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(proxy_json_err.status(), 400);
    let err_body: Value = proxy_json_err.json().await.unwrap();
    let msg = err_body["error"]["message"].as_str().unwrap_or_default();
    assert!(
        msg.contains("ref_text") && msg.contains("ASR"),
        "400 error message should clearly explain ref_text / ASR requirement, got: {msg}"
    );

    let mp_form_err = reqwest::multipart::Form::new()
        .text("input", "test multipart without asr")
        .part(
            "ref_audio",
            reqwest::multipart::Part::bytes(wav_bytes)
                .file_name("ref.wav")
                .mime_str("audio/wav")
                .unwrap(),
        );
    let proxy_mp_err = h
        .client
        .post(format!("{}/proxy/tts/v1/audio/speech", h.base_url))
        .multipart(mp_form_err)
        .send()
        .await
        .unwrap();
    assert_eq!(proxy_mp_err.status(), 400);
}

#[test]
fn test_doctor_and_models_cli_subcommands() {
    // 1. `rumlx doctor --json`
    let doc_out = Command::new(RUMLX_BIN)
        .args(["doctor", "--json"])
        .output()
        .expect("run rumlx doctor --json");
    assert!(
        doc_out.status.success(),
        "rumlx doctor failed: {}",
        String::from_utf8_lossy(&doc_out.stderr)
    );
    let doc: Value = serde_json::from_slice(&doc_out.stdout).expect("valid doctor json");
    assert!(doc["total_ram_bytes"].as_u64().unwrap() >= 16 * 1024 * 1024 * 1024);
    assert!(doc["metal_wired_limit_bytes"].as_u64().unwrap() > 0);
    let mlx_sha = doc["embedded_metallibs"]["mlx_metallib"]["sha256"]
        .as_str()
        .unwrap();
    let base_sha = doc["embedded_metallibs"]["rumlx_base_metallib"]["sha256"]
        .as_str()
        .unwrap();
    let nax_sha = doc["embedded_metallibs"]["rumlx_nax_metallib"]["sha256"]
        .as_str()
        .unwrap();
    assert_eq!(mlx_sha.len(), 64);
    assert_eq!(base_sha.len(), 64);
    assert_eq!(nax_sha.len(), 64);

    // 2. `rumlx models --models-dir <temp> --json`
    let tmp = tempfile::tempdir().unwrap();
    populate_mock_models_dir(tmp.path());
    let models_out = Command::new(RUMLX_BIN)
        .arg("models")
        .arg("--models-dir")
        .arg(tmp.path())
        .arg("--json")
        .output()
        .expect("run rumlx models --json");
    assert!(
        models_out.status.success(),
        "rumlx models failed: {}",
        String::from_utf8_lossy(&models_out.stderr)
    );
    let list: Value = serde_json::from_slice(&models_out.stdout).expect("valid models json");
    assert_eq!(list.as_array().unwrap().len(), 6);
}

#[tokio::test]
async fn test_sigterm_control_plane_exits_within_2s_with_active_trace_sse() {
    let mut h = ServeHarness::start().await;

    // 1. Start mock LLM worker.
    let llm_start: Value = h
        .client
        .post(format!("{}/api/models/Mock-Qwen4-Alpha/start", h.base_url))
        .json(&json!({}))
        .send()
        .await
        .expect("start LLM")
        .json()
        .await
        .expect("parse LLM start");
    assert_eq!(llm_start["status"]["state"], "running");
    let llm_pid = llm_start["status"]["pid"].as_u64().unwrap() as u32;
    assert!(process_alive(llm_pid));

    // 2. Open long-lived `/proxy/llm/api/trace/stream` SSE connection and read the initial snapshot.
    let sse_client = reqwest::Client::new();
    let sse_resp = sse_client
        .get(format!("{}/proxy/llm/api/trace/stream", h.base_url))
        .send()
        .await
        .expect("connect /proxy/llm/api/trace/stream");
    assert_eq!(sse_resp.status(), 200);
    let mut sse_stream = sse_resp.bytes_stream();
    let first_chunk = tokio::time::timeout(Duration::from_secs(2), sse_stream.next())
        .await
        .expect("timeout waiting for initial SSE frame")
        .expect("SSE stream ended prematurely")
        .expect("SSE chunk error");
    let first_text = String::from_utf8_lossy(&first_chunk);
    assert!(
        first_text.contains("data:") && first_text.contains("snapshot"),
        "expected initial SSE snapshot frame, got: {first_text:?}"
    );

    // 3. Keep `sse_stream` OPEN and send real `SIGTERM` to `rumlx serve`!
    let mut serve_child = h.child.take().expect("serve child");
    let serve_pid = serve_child.id();
    let sigterm_at = Instant::now();
    // SAFETY: sending SIGTERM to our test child `rumlx serve`.
    unsafe {
        libc::kill(serve_pid as libc::pid_t, libc::SIGTERM);
    }

    let deadline = sigterm_at + Duration::from_secs(2);
    let mut serve_status = None;
    while Instant::now() < deadline {
        if let Ok(Some(st)) = serve_child.try_wait() {
            serve_status = Some(st);
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let elapsed = sigterm_at.elapsed();
    if serve_status.is_none() {
        let _ = serve_child.kill();
    }
    let _ = serve_child.wait();
    if process_alive(llm_pid) {
        unsafe { libc::kill(llm_pid as libc::pid_t, libc::SIGKILL) };
    }
    drop(sse_stream);

    assert!(
        serve_status.is_some(),
        "control plane hung on SIGTERM while /proxy/llm/api/trace/stream was open (waited {elapsed:?})"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "control plane SIGTERM with active SSE took {elapsed:?}, expected < 2s"
    );
    assert!(
        !process_alive(llm_pid),
        "LLM worker pid={llm_pid} must also be stopped when control plane exits on SIGTERM"
    );
}

#[tokio::test]
async fn test_mock_tts_pcm_stream_header_and_fish_drama3_speed_validation() {
    let h = ServeHarness::start().await;

    let tts_start: Value = h
        .client
        .post(format!("{}/api/models/Mock-Fish-Drama3/start", h.base_url))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(tts_start["status"]["state"], "running");

    // 1. Non-1.0 speed on FishDrama3 must return 400 unsupported_speed.
    let bad_speed = h
        .client
        .post(format!("{}/proxy/tts/v1/audio/speech", h.base_url))
        .json(&json!({
            "model": "Mock-Fish-Drama3",
            "input": "hello",
            "speed": 1.25,
            "response_format": "wav"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_speed.status(), 400);
    let bad_json: Value = bad_speed.json().await.unwrap();
    assert_eq!(bad_json["error"]["code"], "unsupported_speed");

    // 2. PCM streaming request returns audio/pcm + x-audio-sample-rate + raw PCM16 (no RIFF header).
    let pcm_resp = h
        .client
        .post(format!("{}/proxy/tts/v1/audio/speech", h.base_url))
        .json(&json!({
            "model": "Mock-Fish-Drama3",
            "input": "hello pcm",
            "speed": 1.0,
            "response_format": "pcm",
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(pcm_resp.status(), 200);
    assert_eq!(
        pcm_resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("audio/pcm")
    );
    assert_eq!(
        pcm_resp
            .headers()
            .get("x-audio-sample-rate")
            .and_then(|v| v.to_str().ok()),
        Some("24000")
    );
    let pcm_bytes = pcm_resp.bytes().await.unwrap();
    assert!(!pcm_bytes.is_empty());
    assert_eq!(pcm_bytes.len() % 2, 0);
    assert!(!pcm_bytes.starts_with(b"RIFF"));
}
