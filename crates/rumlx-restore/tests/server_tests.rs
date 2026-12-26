//! Server telemetry (`EngineStats`), cross-job cancel isolation, `JobCancelState` commit-phase
//! refusal, `vae_split_size` HTTP validation, and graceful shutdown drain tests.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt as _;
use rumlx_core::{ArchitectureId, ModelCapabilities, ModelEntry, ModelKind, TraceRegistry};
use rumlx_restore::{
    GeometryPlan, JobCancelState, PipelineError, RestoreBackend, RestoreEffectiveParams,
    RestoreJobParams, RestoreProgress, RestoreRouterState, RestoreRunResult, StageTimings,
    build_restore_graph_spec, build_restore_router,
};
use rumlx_server::WorkerServerState;
use serde_json::{Value, json};
use tokio::sync::Notify;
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

fn fixed_run_result(input_path: PathBuf, output_path: PathBuf) -> RestoreRunResult {
    RestoreRunResult {
        input_path,
        output_path,
        geometry: GeometryPlan {
            orig_w: 384,
            orig_h: 288,
            target_h: 480,
            scaled_w: 640,
            padded_w: 640,
            pad_right: 0,
            orig_frames: 46,
            padded_frames: 49,
        },
        timings: StageTimings {
            decode_ms: 100.0,
            vae_encode_ms: 200.0,
            dit_ms: 5000.0,
            vae_decode_ms: 400.0,
            encode_ms: 300.0,
            total_ms: 2000.0, // 2.0s total -> effective_fps = 46 / 2.0 = 23.0
            peak_memory_bytes: 1024 * 1024,
            cache_hit_steps: 10,
            total_diffusion_steps: 50, // 5.0s / 50 = 0.1s/step
        },
    }
}

const MODE_COMPLETE_IMMEDIATELY: u8 = 0;
const MODE_BLOCK_UNTIL_RELEASE: u8 = 1;
const MODE_FAIL_WITH_ERROR: u8 = 2;
const MODE_ENTER_COMMIT_AND_BLOCK: u8 = 3;

struct ControllableMockBackend {
    mode: Arc<AtomicU8>,
    started: Arc<Notify>,
    committing_entered: Arc<Notify>,
    release: Arc<Notify>,
    last_saw_cancel_state: Arc<AtomicBool>,
}

impl ControllableMockBackend {
    fn new(initial_mode: u8) -> Self {
        Self {
            mode: Arc::new(AtomicU8::new(initial_mode)),
            started: Arc::new(Notify::new()),
            committing_entered: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
            last_saw_cancel_state: Arc::new(AtomicBool::new(false)),
        }
    }
}

#[async_trait]
impl RestoreBackend for ControllableMockBackend {
    async fn run_job(
        &self,
        input_path: PathBuf,
        output_path: PathBuf,
        _params: RestoreJobParams,
        cancel_state: Arc<JobCancelState>,
        on_progress: Arc<dyn Fn(RestoreProgress) + Send + Sync>,
    ) -> Result<RestoreRunResult, PipelineError> {
        self.last_saw_cancel_state.store(false, Ordering::SeqCst);
        on_progress(RestoreProgress {
            stage: "nadit_3b".to_string(),
            step: 1,
            total_steps: 50,
            fraction: 0.2,
            message: Some("mock running".to_string()),
            node_id: Some(2),
        });
        self.started.notify_waiters();

        match self.mode.load(Ordering::SeqCst) {
            MODE_COMPLETE_IMMEDIATELY => Ok(fixed_run_result(input_path, output_path)),
            MODE_FAIL_WITH_ERROR => Err(PipelineError::InvalidInput("simulated failure".into())),
            MODE_BLOCK_UNTIL_RELEASE => {
                loop {
                    if cancel_state.is_cancelled() {
                        self.last_saw_cancel_state.store(true, Ordering::SeqCst);
                        return Err(PipelineError::Cancelled);
                    }
                    tokio::select! {
                        () = self.release.notified() => break,
                        () = tokio::time::sleep(Duration::from_millis(15)) => {}
                    }
                }
                if cancel_state.is_cancelled() {
                    self.last_saw_cancel_state.store(true, Ordering::SeqCst);
                    return Err(PipelineError::Cancelled);
                }
                Ok(fixed_run_result(input_path, output_path))
            }
            MODE_ENTER_COMMIT_AND_BLOCK => {
                assert!(
                    cancel_state.try_begin_commit(),
                    "job must transition Running -> Committing"
                );
                self.committing_entered.notify_waiters();
                self.release.notified().await;
                self.last_saw_cancel_state
                    .store(cancel_state.is_cancelled(), Ordering::SeqCst);
                Ok(fixed_run_result(input_path, output_path))
            }
            _ => unreachable!(),
        }
    }
}

async fn response_json(resp: axum::response::Response) -> (StatusCode, Value) {
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let val = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| json!({ "raw": String::from_utf8_lossy(&bytes) }));
    (status, val)
}

async fn poll_until_status(app: &axum::Router, job_id: &str, expected: &str) -> Value {
    for _ in 0..80 {
        let req = Request::builder()
            .method("GET")
            .uri(format!("/v1/restore/jobs/{job_id}"))
            .body(Body::empty())
            .unwrap();
        let (st, body) = response_json(app.clone().oneshot(req).await.unwrap()).await;
        assert_eq!(st, StatusCode::OK);
        if body["status"] == expected {
            return body;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    panic!("job {job_id} did not reach status `{expected}` in time");
}

#[tokio::test]
async fn test_api_stats_tracks_active_completed_timings_and_failures() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("stats_clip.mp4");
    std::fs::write(&input, b"dummy").unwrap();

    let base = make_base_state();
    let backend = Arc::new(ControllableMockBackend::new(MODE_BLOCK_UNTIL_RELEASE));
    let mode = Arc::clone(&backend.mode);
    let started = Arc::clone(&backend.started);
    let release = Arc::clone(&backend.release);

    let state = Arc::new(RestoreRouterState::new(
        Arc::clone(&base),
        RestoreEffectiveParams::default(),
        backend,
    ));
    let app = build_restore_router(state, base);

    // 1. Submit blocking job -> verify `requests_active == 1` while running.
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

    let (sst_active, stats_active) = response_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/api/stats")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(sst_active, StatusCode::OK);
    assert_eq!(stats_active["requests_active"], 1);
    assert_eq!(stats_active["requests_completed"], 0);
    assert_eq!(stats_active["total_clips"], 0);

    // 2. Release job 1 -> verify `/api/stats` reports all restore KPIs.
    release.notify_waiters();
    poll_until_status(&app, &job1_id, "completed").await;
    // Allow RAII guard drop after store update.
    tokio::time::sleep(Duration::from_millis(20)).await;

    let (sst_done, stats_done) = response_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/api/stats")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(sst_done, StatusCode::OK);
    assert_eq!(stats_done["requests_active"], 0);
    assert_eq!(stats_done["requests_completed"], 1);
    assert_eq!(stats_done["total_clips"], 1);
    assert!((stats_done["sec_per_clip"].as_f64().unwrap() - 2.0).abs() < 1e-6);
    assert!((stats_done["sec_per_dit_step"].as_f64().unwrap() - 0.1).abs() < 1e-6);
    assert!((stats_done["effective_fps"].as_f64().unwrap() - 23.0).abs() < 1e-6);

    // 3. Submit a failing job -> verify `requests_active` returns to 0 and failure count increments.
    mode.store(MODE_FAIL_WITH_ERROR, Ordering::SeqCst);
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
    poll_until_status(&app, &job2_id, "failed").await;
    tokio::time::sleep(Duration::from_millis(20)).await;

    let (_, stats_fail) = response_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/api/stats")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(stats_fail["requests_active"], 0);
    assert_eq!(stats_fail["requests_completed"], 1);
    assert_eq!(stats_fail["extra"]["requests_failed"], 1);
}

#[tokio::test]
async fn test_cancel_by_stale_job_id_does_not_cancel_newer_job() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("cross_cancel.mp4");
    std::fs::write(&input, b"dummy").unwrap();

    let base = make_base_state();
    let backend = Arc::new(ControllableMockBackend::new(MODE_COMPLETE_IMMEDIATELY));
    let mode = Arc::clone(&backend.mode);
    let started = Arc::clone(&backend.started);
    let release = Arc::clone(&backend.release);
    let last_saw_cancel = Arc::clone(&backend.last_saw_cancel_state);

    let state = Arc::new(RestoreRouterState::new(
        Arc::clone(&base),
        RestoreEffectiveParams::default(),
        backend,
    ));
    let app = build_restore_router(Arc::clone(&state), base);

    // 1. Submit Job A -> completes immediately.
    let req_a = Request::builder()
        .method("POST")
        .uri("/v1/restore/jobs")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({ "input_path": input.to_string_lossy() }).to_string(),
        ))
        .unwrap();
    let (st_a, body_a) = response_json(app.clone().oneshot(req_a).await.unwrap()).await;
    assert_eq!(st_a, StatusCode::ACCEPTED);
    let job_a = body_a["job_id"].as_str().unwrap().to_string();
    poll_until_status(&app, &job_a, "completed").await;
    state.wait_idle().await;

    // 2. Submit Job B (blocking) -> wait for Job B to start.
    mode.store(MODE_BLOCK_UNTIL_RELEASE, Ordering::SeqCst);
    let req_b = Request::builder()
        .method("POST")
        .uri("/v1/restore/jobs")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({ "input_path": input.to_string_lossy() }).to_string(),
        ))
        .unwrap();
    let (st_b, body_b) = response_json(app.clone().oneshot(req_b).await.unwrap()).await;
    assert_eq!(st_b, StatusCode::ACCEPTED);
    let job_b = body_b["job_id"].as_str().unwrap().to_string();

    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .expect("job B should start");

    // 3. Send stale cancel targeting Job A while Job B is running!
    let cancel_a = Request::builder()
        .method("POST")
        .uri(format!("/v1/restore/jobs/{job_a}/cancel"))
        .body(Body::empty())
        .unwrap();
    let (cst, cbody) = response_json(app.clone().oneshot(cancel_a).await.unwrap()).await;
    assert_eq!(cst, StatusCode::OK);
    assert_eq!(cbody["cancelled"], false);
    assert_eq!(cbody["status"], "completed");

    // Also try an unknown job ID -> 404, must NOT touch Job B.
    let cancel_unknown = Request::builder()
        .method("POST")
        .uri("/v1/restore/jobs/does-not-exist/cancel")
        .body(Body::empty())
        .unwrap();
    let (ust, _) = response_json(app.clone().oneshot(cancel_unknown).await.unwrap()).await;
    assert_eq!(ust, StatusCode::NOT_FOUND);

    // Give Job B a few polling intervals to prove it was NOT cancelled!
    tokio::time::sleep(Duration::from_millis(60)).await;
    let (_, b_status) = response_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(format!("/v1/restore/jobs/{job_b}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(
        b_status["status"], "running",
        "stale cancel for Job A must never cancel Job B"
    );

    // 4. Release Job B -> must complete cleanly with zero cancel flag observed.
    release.notify_waiters();
    poll_until_status(&app, &job_b, "completed").await;
    assert!(!last_saw_cancel.load(Ordering::SeqCst));
}

#[tokio::test]
async fn test_cancel_during_committing_returns_false_finalizing() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("committing_clip.mp4");
    std::fs::write(&input, b"dummy").unwrap();

    let base = make_base_state();
    let backend = Arc::new(ControllableMockBackend::new(MODE_ENTER_COMMIT_AND_BLOCK));
    let committing_entered = Arc::clone(&backend.committing_entered);
    let release = Arc::clone(&backend.release);
    let last_saw_cancel = Arc::clone(&backend.last_saw_cancel_state);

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
    let (st, body) = response_json(app.clone().oneshot(req).await.unwrap()).await;
    assert_eq!(st, StatusCode::ACCEPTED);
    let job_id = body["job_id"].as_str().unwrap().to_string();

    tokio::time::timeout(Duration::from_secs(2), committing_entered.notified())
        .await
        .expect("job should enter COMMITTING state");

    // Attempt to cancel during COMMITTING -> MUST return cancelled: false, status: "finalizing".
    let cancel_req = Request::builder()
        .method("POST")
        .uri(format!("/v1/restore/jobs/{job_id}/cancel"))
        .body(Body::empty())
        .unwrap();
    let (cst, cbody) = response_json(app.clone().oneshot(cancel_req).await.unwrap()).await;
    assert_eq!(cst, StatusCode::OK);
    assert_eq!(cbody["job_id"], job_id);
    assert_eq!(cbody["cancelled"], false);
    assert_eq!(cbody["status"], "finalizing");

    // Release commit -> job finishes as completed and mirror cancel flag stayed false.
    release.notify_waiters();
    poll_until_status(&app, &job_id, "completed").await;
    assert!(
        !last_saw_cancel.load(Ordering::SeqCst),
        "mirror cancel flag must remain false when job is already COMMITTING"
    );
}

#[tokio::test]
async fn test_graceful_shutdown_drain_and_invalid_vae_split_size_http_400() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("shutdown_clip.mp4");
    std::fs::write(&input, b"dummy").unwrap();

    let base = make_base_state();
    let backend = Arc::new(ControllableMockBackend::new(MODE_BLOCK_UNTIL_RELEASE));
    let started = Arc::clone(&backend.started);

    let state = Arc::new(RestoreRouterState::new(
        Arc::clone(&base),
        RestoreEffectiveParams::default(),
        backend,
    ));
    let app = build_restore_router(Arc::clone(&state), base);

    // 1. Invalid vae_split_size (not a multiple of 4) is rejected with HTTP 400.
    let bad_req = Request::builder()
        .method("POST")
        .uri("/v1/restore/jobs")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({ "input_path": input.to_string_lossy(), "vae_split_size": 6 }).to_string(),
        ))
        .unwrap();
    let (bad_st, bad_body) = response_json(app.clone().oneshot(bad_req).await.unwrap()).await;
    assert_eq!(bad_st, StatusCode::BAD_REQUEST);
    assert_eq!(bad_body["error"]["code"], "invalid_params");

    // 2. Active job is cleanly cancelled & drained by `cancel_active_job()` + `wait_idle()`.
    let req = Request::builder()
        .method("POST")
        .uri("/v1/restore/jobs")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({ "input_path": input.to_string_lossy() }).to_string(),
        ))
        .unwrap();
    let (st, body) = response_json(app.clone().oneshot(req).await.unwrap()).await;
    assert_eq!(st, StatusCode::ACCEPTED);
    let job_id = body["job_id"].as_str().unwrap().to_string();

    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .expect("job should start");

    state.cancel_active_job();
    tokio::time::timeout(Duration::from_secs(2), state.wait_idle())
        .await
        .expect("wait_idle should complete promptly after cancel_active_job");

    let rec = poll_until_status(&app, &job_id, "cancelled").await;
    assert_eq!(rec["status"], "cancelled");
}
