//! Integration & unit tests for `rumlx-restore` Task 7:
//! - `HttpRestoreJobRequest` strict `#[serde(deny_unknown_fields)]` (no `output_path` / `overwrite`)
//! - Same-directory non-overwriting output enforcement (`_slp.mp4` -> `_slp_1.mp4`)
//! - Single-slot concurrency mutex (`429 restore_worker_busy`)
//! - Cancellation (`/v1/restore/jobs/{id}/cancel` and `/api/cancel`), progress polling & removed SSE stub
//! - Direct `:9006` strict loopback guard (`403 forbidden_origin`, zero `Access-Control-Allow-Origin`)

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt as _;
use rumlx_core::{ArchitectureId, ModelCapabilities, ModelEntry, ModelKind, TraceRegistry};
use rumlx_restore::{
    GeometryPlan, HttpRestoreJobRequest, PipelineError, RestoreBackend, RestoreEffectiveParams,
    RestoreJobParams, RestoreProgress, RestoreRouterState, RestoreRunResult, StageTimings,
    build_restore_graph_spec, build_restore_router,
};
use rumlx_server::{WorkerServerState, serve_worker_loopback_strict_on_listener};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Notify, watch};
use tower::ServiceExt as _;

fn dummy_model_entry() -> ModelEntry {
    ModelEntry {
        id: "Topaz-StarLightPrecise".to_string(),
        name: "Topaz StarLightPrecise".to_string(),
        path: PathBuf::from("/tmp/Topaz-StarLightPrecise"),
        kind: ModelKind::Restore,
        arch: ArchitectureId::TopazStarLightPrecise,
        capabilities: ModelCapabilities {
            video_restore: true,
            ..Default::default()
        },
        disk_bytes: 0,
        default_params: json!({}),
    }
}

fn make_base_state() -> Arc<WorkerServerState> {
    let entry = dummy_model_entry();
    let spec = build_restore_graph_spec(&entry.id);
    let trace = Arc::new(TraceRegistry::new(spec));
    Arc::new(WorkerServerState::new(entry, trace))
}

fn dummy_run_result(input_path: PathBuf, output_path: PathBuf) -> RestoreRunResult {
    RestoreRunResult {
        input_path,
        output_path,
        geometry: GeometryPlan {
            orig_w: 640,
            orig_h: 360,
            target_h: 480,
            scaled_w: 852,
            padded_w: 864,
            pad_right: 12,
            orig_frames: 9,
            padded_frames: 9,
        },
        timings: StageTimings {
            decode_ms: 10.0,
            vae_encode_ms: 20.0,
            dit_ms: 30.0,
            vae_decode_ms: 15.0,
            encode_ms: 5.0,
            total_ms: 80.0,
            peak_memory_bytes: 1024 * 1024,
            cache_hit_steps: 0,
            total_diffusion_steps: 50,
        },
    }
}

struct BlockingMockBackend {
    started: Arc<Notify>,
    release: Arc<Notify>,
    block_next: Arc<AtomicBool>,
}

impl BlockingMockBackend {
    fn new(block_initially: bool) -> Self {
        Self {
            started: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
            block_next: Arc::new(AtomicBool::new(block_initially)),
        }
    }
}

#[async_trait]
impl RestoreBackend for BlockingMockBackend {
    async fn run_job(
        &self,
        input_path: PathBuf,
        output_path: PathBuf,
        _params: RestoreJobParams,
        cancel_state: Arc<rumlx_restore::JobCancelState>,
        on_progress: Arc<dyn Fn(RestoreProgress) + Send + Sync>,
    ) -> Result<RestoreRunResult, PipelineError> {
        on_progress(RestoreProgress {
            stage: "nadit_3b".to_string(),
            step: 1,
            total_steps: 10,
            fraction: 0.25,
            message: Some("mock diffusion running".to_string()),
            node_id: Some(2),
        });
        self.started.notify_waiters();

        if self.block_next.load(Ordering::SeqCst) {
            loop {
                if cancel_state.is_cancelled() {
                    return Err(PipelineError::Cancelled);
                }
                tokio::select! {
                    () = self.release.notified() => break,
                    () = tokio::time::sleep(Duration::from_millis(15)) => {}
                }
            }
        }

        if cancel_state.is_cancelled() {
            return Err(PipelineError::Cancelled);
        }

        on_progress(RestoreProgress {
            stage: "completed".to_string(),
            step: 10,
            total_steps: 10,
            fraction: 1.0,
            message: Some("mock complete".to_string()),
            node_id: Some(4),
        });
        Ok(dummy_run_result(input_path, output_path))
    }
}

async fn response_json(resp: axum::response::Response) -> (StatusCode, Value) {
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let val = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| json!({ "raw": String::from_utf8_lossy(&bytes) }));
    (status, val)
}

#[test]
fn test_http_restore_request_rejects_output_path_and_overwrite() {
    let with_output_path = r#"{"input_path":"/tmp/a.mp4","output_path":"/etc/evil.mp4"}"#;
    let err = serde_json::from_str::<HttpRestoreJobRequest>(with_output_path)
        .expect_err("output_path must be rejected by deny_unknown_fields");
    assert!(
        err.to_string().contains("unknown field"),
        "unexpected error: {err}"
    );

    let with_overwrite = r#"{"input_path":"/tmp/a.mp4","overwrite":true}"#;
    let err = serde_json::from_str::<HttpRestoreJobRequest>(with_overwrite)
        .expect_err("overwrite must be rejected by deny_unknown_fields");
    assert!(
        err.to_string().contains("unknown field"),
        "unexpected error: {err}"
    );

    let with_unknown = r#"{"input_path":"/tmp/a.mp4","model":"foo"}"#;
    assert!(serde_json::from_str::<HttpRestoreJobRequest>(with_unknown).is_err());

    // Valid Web Studio payload must deserialize cleanly.
    let valid = r#"{
        "input_path": "/tmp/a.mp4",
        "resolution_mode": "720",
        "decoder": "m05",
        "step_cache_mode": "off",
        "steps": 50,
        "cfg_scale": 7.5,
        "cfg_cache": false,
        "seed": 42,
        "noise_scale": 0.25,
        "shared_noise": false
    }"#;
    let parsed = serde_json::from_str::<HttpRestoreJobRequest>(valid)
        .expect("valid web studio payload should deserialize");
    let params = parsed
        .into_job_params(&RestoreEffectiveParams::default())
        .expect("valid params");
    assert_eq!(params.steps, 50);
    assert_eq!(params.decoder, "vae_decoder_m05_bf16.safetensors");
}

#[tokio::test]
async fn test_http_restore_enforces_same_dir_non_overwriting_output() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("clip.mp4");
    let existing = dir.path().join("clip_slp.mp4");
    std::fs::write(&input, b"orig").unwrap();
    std::fs::write(&existing, b"existing_output").unwrap();

    let base = make_base_state();
    let backend = Arc::new(BlockingMockBackend::new(false));
    let state = Arc::new(RestoreRouterState::new(
        Arc::clone(&base),
        RestoreEffectiveParams::default(),
        backend,
    ));
    let app = build_restore_router(state, base);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/restore/jobs")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({ "input_path": input.to_string_lossy() }).to_string(),
        ))
        .unwrap();
    let (status, body) = response_json(app.clone().oneshot(req).await.unwrap()).await;
    assert_eq!(status, StatusCode::ACCEPTED);

    let out_path = PathBuf::from(body["output_path"].as_str().unwrap());
    assert_eq!(out_path.parent(), input.parent());
    assert_eq!(
        out_path.file_name().and_then(|s| s.to_str()),
        Some("clip_slp_1.mp4")
    );
    assert_eq!(std::fs::read(&existing).unwrap(), b"existing_output");
}

#[tokio::test]
async fn test_server_single_slot_returns_429_when_busy() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("sample.mp4");
    std::fs::write(&input, b"dummy").unwrap();

    let base = make_base_state();
    let backend = Arc::new(BlockingMockBackend::new(true));
    let started = Arc::clone(&backend.started);
    let release = Arc::clone(&backend.release);
    let block_next = Arc::clone(&backend.block_next);

    let state = Arc::new(RestoreRouterState::new(
        Arc::clone(&base),
        RestoreEffectiveParams::default(),
        backend,
    ));
    let app = build_restore_router(state, base);

    // Submit job 1 -> 202 Accepted.
    let req1 = Request::builder()
        .method("POST")
        .uri("/v1/restore/jobs")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({ "input_path": input.to_string_lossy() }).to_string(),
        ))
        .unwrap();
    let (status1, body1) = response_json(app.clone().oneshot(req1).await.unwrap()).await;
    assert_eq!(status1, StatusCode::ACCEPTED);
    let job1_id = body1["job_id"].as_str().unwrap().to_string();

    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .expect("job 1 should start");

    // Submit job 2 while job 1 holds slot -> 429 restore_worker_busy.
    let req2 = Request::builder()
        .method("POST")
        .uri("/v1/restore/jobs")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({ "input_path": input.to_string_lossy() }).to_string(),
        ))
        .unwrap();
    let (status2, body2) = response_json(app.clone().oneshot(req2).await.unwrap()).await;
    assert_eq!(status2, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(body2["error"]["code"], "restore_worker_busy");

    // Verify polling endpoint reports running progress and the unused 1-shot SSE stub is gone.
    let poll_running = Request::builder()
        .method("GET")
        .uri(format!("/v1/restore/jobs/{job1_id}"))
        .body(Body::empty())
        .unwrap();
    let (st_run, b_run) = response_json(app.clone().oneshot(poll_running).await.unwrap()).await;
    assert_eq!(st_run, StatusCode::OK);
    assert_eq!(b_run["job_id"], job1_id);
    assert_eq!(b_run["status"], "running");

    let ev_req = Request::builder()
        .method("GET")
        .uri(format!("/v1/restore/jobs/{job1_id}/events"))
        .body(Body::empty())
        .unwrap();
    let ev_resp = app.clone().oneshot(ev_req).await.unwrap();
    assert_eq!(ev_resp.status(), StatusCode::NOT_FOUND);

    // Release job 1 and verify completion.
    block_next.store(false, Ordering::SeqCst);
    release.notify_waiters();

    let mut completed = false;
    for _ in 0..50 {
        let poll = Request::builder()
            .method("GET")
            .uri(format!("/v1/restore/jobs/{job1_id}"))
            .body(Body::empty())
            .unwrap();
        let (st, b) = response_json(app.clone().oneshot(poll).await.unwrap()).await;
        assert_eq!(st, StatusCode::OK);
        if b["status"] == "completed" {
            assert_eq!(b["progress"], 1.0);
            assert!(b["timings"]["total_ms"].as_f64().unwrap() > 0.0);
            completed = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(completed, "job 1 should transition to completed");
}

#[tokio::test]
async fn test_server_cancel_releases_slot_and_allows_next_job() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("cancel_test.mp4");
    std::fs::write(&input, b"dummy").unwrap();

    let base = make_base_state();
    let backend = Arc::new(BlockingMockBackend::new(true));
    let started = Arc::clone(&backend.started);
    let block_next = Arc::clone(&backend.block_next);

    let state = Arc::new(RestoreRouterState::new(
        Arc::clone(&base),
        RestoreEffectiveParams::default(),
        backend,
    ));
    let app = build_restore_router(state, base);

    // Start blocking job 1.
    let req1 = Request::builder()
        .method("POST")
        .uri("/v1/restore/jobs")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({ "input_path": input.to_string_lossy() }).to_string(),
        ))
        .unwrap();
    let (st1, body1) = response_json(app.clone().oneshot(req1).await.unwrap()).await;
    assert_eq!(st1, StatusCode::ACCEPTED);
    let job1_id = body1["job_id"].as_str().unwrap().to_string();

    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .expect("job 1 should start");

    // Cancel job 1 via `/v1/restore/jobs/{id}/cancel`.
    let cancel_req = Request::builder()
        .method("POST")
        .uri(format!("/v1/restore/jobs/{job1_id}/cancel"))
        .body(Body::empty())
        .unwrap();
    let (cst, cbody) = response_json(app.clone().oneshot(cancel_req).await.unwrap()).await;
    assert_eq!(cst, StatusCode::OK);
    assert_eq!(cbody["cancelled"], true);

    let mut cancelled = false;
    for _ in 0..50 {
        let poll = Request::builder()
            .method("GET")
            .uri(format!("/v1/restore/jobs/{job1_id}"))
            .body(Body::empty())
            .unwrap();
        let (_, b) = response_json(app.clone().oneshot(poll).await.unwrap()).await;
        if b["status"] == "cancelled" {
            cancelled = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(cancelled, "job 1 should transition to cancelled");

    // Slot must now be released: submit job 2 -> 202 and completed.
    block_next.store(false, Ordering::SeqCst);
    let req2 = Request::builder()
        .method("POST")
        .uri("/v1/restore/jobs")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({ "input_path": input.to_string_lossy() }).to_string(),
        ))
        .unwrap();
    let (st2, body2) = response_json(app.clone().oneshot(req2).await.unwrap()).await;
    assert_eq!(st2, StatusCode::ACCEPTED);
    let job2_id = body2["job_id"].as_str().unwrap().to_string();

    let mut job2_done = false;
    for _ in 0..50 {
        let poll = Request::builder()
            .method("GET")
            .uri(format!("/v1/restore/jobs/{job2_id}"))
            .body(Body::empty())
            .unwrap();
        let (_, b) = response_json(app.clone().oneshot(poll).await.unwrap()).await;
        if b["status"] == "completed" {
            job2_done = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(job2_done, "job 2 should complete after job 1 cancelled");
}

#[tokio::test]
async fn test_direct_9006_rejects_cross_origin_and_bad_host() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("loopback.mp4");
    std::fs::write(&input, b"dummy").unwrap();

    let base = make_base_state();
    let backend = Arc::new(BlockingMockBackend::new(false));
    let state = Arc::new(RestoreRouterState::new(
        Arc::clone(&base),
        RestoreEffectiveParams::default(),
        backend,
    ));
    let router = build_restore_router(state, base);

    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let port = addr.port();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let server_handle = tokio::spawn(async move {
        serve_worker_loopback_strict_on_listener(listener, router, shutdown_rx).await
    });

    let client = reqwest::Client::new();
    let jobs_url = format!("http://127.0.0.1:{port}/v1/restore/jobs");
    let cancel_url = format!("http://127.0.0.1:{port}/api/cancel");
    let payload = json!({ "input_path": input.to_string_lossy() });

    // 1. Cross-origin `Origin: https://evil.example` on POST /v1/restore/jobs -> 403 forbidden_origin + no ACAO.
    let resp = client
        .post(&jobs_url)
        .header("Origin", "https://evil.example")
        .json(&payload)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::FORBIDDEN);
    assert!(resp.headers().get("access-control-allow-origin").is_none());
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["code"], "forbidden_origin");

    // 2. Cross-origin `Origin: https://evil.example` on POST /api/cancel -> 403 forbidden_origin + no ACAO.
    let resp = client
        .post(&cancel_url)
        .header("Origin", "https://evil.example")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::FORBIDDEN);
    assert!(resp.headers().get("access-control-allow-origin").is_none());
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["code"], "forbidden_origin");

    // 3. `Sec-Fetch-Site: cross-site` -> 403 forbidden_origin + no ACAO.
    let resp = client
        .post(&jobs_url)
        .header("Sec-Fetch-Site", "cross-site")
        .json(&payload)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::FORBIDDEN);
    assert!(resp.headers().get("access-control-allow-origin").is_none());
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["code"], "forbidden_origin");

    // 4. DNS-rebinding `Host: evil.example:<port>` over raw TCP -> 403 forbidden_origin + no ACAO.
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let raw_req = format!(
        "POST /api/cancel HTTP/1.1\r\nHost: evil.example:{port}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(raw_req.as_bytes()).await.unwrap();
    let mut raw_resp = String::new();
    stream.read_to_string(&mut raw_resp).await.unwrap();
    assert!(
        raw_resp.starts_with("HTTP/1.1 403"),
        "expected 403 for bad Host, got: {raw_resp}"
    );
    assert!(
        !raw_resp
            .to_ascii_lowercase()
            .contains("access-control-allow-origin"),
        "must not emit Access-Control-Allow-Origin header: {raw_resp}"
    );
    assert!(raw_resp.contains("forbidden_origin"), "got: {raw_resp}");

    // 5. Clean loopback request with valid Host -> 202 Accepted, still no permissive ACAO header.
    let resp = client.post(&jobs_url).json(&payload).send().await.unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::ACCEPTED);
    assert!(resp.headers().get("access-control-allow-origin").is_none());
    let ok_body: Value = resp.json().await.unwrap();
    assert_eq!(ok_body["status"], "running");

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}
