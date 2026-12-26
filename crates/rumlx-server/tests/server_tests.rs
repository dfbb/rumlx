use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Bytes;
use axum::extract::Multipart;
use axum::routing::post;
use futures_util::StreamExt;
use rumlx_core::{
    ArchitectureId, GraphEdge, GraphNode, ModelCapabilities, ModelEntry, ModelGraphSpec, ModelKind,
    ProgressSnapshot, TraceRegistry, TraceSnapshot,
};
use rumlx_server::{
    TraceStreamEvent, WorkerServerState, build_base_router, serve_worker_on_listener,
    spawn_parent_watchdog,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::watch;

fn sample_state() -> Arc<WorkerServerState> {
    let entry = ModelEntry {
        id: "qwen4-test-model".to_string(),
        name: "Qwen4-35B-A3B-Uncensored-oQ6e-mtp".to_string(),
        path: PathBuf::from("/Volumes/DFBBDISK/ai/local/models/Qwen4-35B-A3B-Uncensored-oQ6e-mtp"),
        kind: ModelKind::Llm,
        arch: ArchitectureId::Qwen4Moe,
        capabilities: ModelCapabilities {
            chat: true,
            vision_input: true,
            ..Default::default()
        },
        disk_bytes: 45 * 1024 * 1024 * 1024,
        default_params: json!({ "enable_mtp": true }),
    };

    let spec = ModelGraphSpec {
        model_id: entry.id.clone(),
        arch: entry.arch.to_string(),
        nodes: vec![
            GraphNode {
                id: 0,
                label: "Layer 00 DeltaNet + MoE".to_string(),
                stage: "decoder".to_string(),
                layer_idx: Some(0),
                layer_type: "gated_deltanet".to_string(),
                num_experts: Some(256),
                top_k: Some(8),
            },
            GraphNode {
                id: 1,
                label: "LM Head".to_string(),
                stage: "head".to_string(),
                layer_idx: None,
                layer_type: "linear".to_string(),
                num_experts: None,
                top_k: None,
            },
        ],
        edges: vec![GraphEdge {
            from: 0,
            to: 1,
            label: None,
        }],
    };

    Arc::new(WorkerServerState::new(
        entry,
        Arc::new(TraceRegistry::new(spec)),
    ))
}

async fn spawn_test_server(
    router: Router,
) -> (
    String,
    watch::Sender<bool>,
    tokio::task::JoinHandle<Result<(), rumlx_server::ServerError>>,
) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local_addr");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let handle = tokio::spawn(async move { serve_worker_on_listener(listener, router, shutdown_rx).await });
    (format!("http://{addr}"), shutdown_tx, handle)
}

async fn read_next_sse_event(
    stream: &mut (impl futures_util::Stream<Item = Result<Bytes, reqwest::Error>> + Unpin),
    buf: &mut String,
    timeout: Duration,
) -> TraceStreamEvent {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if let Some(event) = extract_sse_data_event(buf) {
            return serde_json::from_str(&event)
                .unwrap_or_else(|e| panic!("invalid SSE JSON `{event}`: {e}"));
        }
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        assert!(
            !remaining.is_zero(),
            "timed out waiting for SSE data event; buffer so far: {buf:?}"
        );
        let next = tokio::time::timeout(remaining, stream.next())
            .await
            .expect("timeout awaiting SSE chunk")
            .expect("SSE stream ended unexpectedly")
            .expect("SSE chunk error");
        buf.push_str(&String::from_utf8_lossy(&next));
    }
}

fn extract_sse_data_event(buf: &mut String) -> Option<String> {
    loop {
        let sep_idx = buf.find("\n\n").or_else(|| buf.find("\r\n\r\n"))?;
        let sep_len = if buf[sep_idx..].starts_with("\r\n\r\n") {
            4
        } else {
            2
        };
        let frame = buf[..sep_idx].to_string();
        buf.drain(..sep_idx + sep_len);

        let mut data_lines = Vec::new();
        for raw_line in frame.lines() {
            let line = raw_line.trim_end_matches('\r');
            if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.strip_prefix(' ').unwrap_or(rest));
            }
        }
        if !data_lines.is_empty() {
            return Some(data_lines.join("\n"));
        }
    }
}

#[tokio::test]
async fn test_base_endpoints_and_capabilities() {
    let state = sample_state();
    let router = build_base_router(Arc::clone(&state));
    let (base_url, shutdown_tx, handle) = spawn_test_server(router).await;
    let client = reqwest::Client::new();

    // 1. GET /health (+ CORS header check)
    let resp = client
        .get(format!("{base_url}/health"))
        .header("origin", "http://127.0.0.1:9000")
        .send()
        .await
        .expect("GET /health");
    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("*")
    );
    let health: Value = resp.json().await.expect("health json");
    assert_eq!(health["status"], "ok");
    assert_eq!(health["model_id"], "qwen4-test-model");
    assert_eq!(health["kind"], "llm");
    assert_eq!(health["sse_subscribers"], 0);

    // 2. GET /v1/models (with capabilities)
    let models: Value = client
        .get(format!("{base_url}/v1/models"))
        .send()
        .await
        .expect("GET /v1/models")
        .json()
        .await
        .expect("models json");
    assert_eq!(models["object"], "list");
    let first = &models["data"][0];
    assert_eq!(first["id"], "qwen4-test-model");
    assert_eq!(first["object"], "model");
    assert_eq!(first["kind"], "llm");
    assert_eq!(first["capabilities"]["chat"], true);
    assert_eq!(first["capabilities"]["vision_input"], true);
    assert_eq!(first["capabilities"]["ref2va"], false);

    // 3. GET /api/stats
    state.update_stats(|s| {
        s.requests_completed = 3;
        s.decode_tok_s = Some(82.5);
        s.total_tokens = 1024;
    });
    let stats: Value = client
        .get(format!("{base_url}/api/stats"))
        .send()
        .await
        .expect("GET /api/stats")
        .json()
        .await
        .expect("stats json");
    assert_eq!(stats["model_id"], "qwen4-test-model");
    assert_eq!(stats["requests_completed"], 3);
    assert_eq!(stats["decode_tok_s"], 82.5);
    assert_eq!(stats["total_tokens"], 1024);

    // 4. GET /api/progress
    state.set_progress(ProgressSnapshot::in_progress(
        "prefill",
        2,
        4,
        Some("chunk 2/4".to_string()),
    ));
    let progress: ProgressSnapshot = client
        .get(format!("{base_url}/api/progress"))
        .send()
        .await
        .expect("GET /api/progress")
        .json()
        .await
        .expect("progress json");
    assert!(progress.active);
    assert_eq!(progress.stage, "prefill");
    assert_eq!(progress.step, 2);
    assert_eq!(progress.total_steps, 4);
    assert!((progress.fraction - 0.5).abs() < 1e-6);

    // 5. GET /api/graph
    let graph: ModelGraphSpec = client
        .get(format!("{base_url}/api/graph"))
        .send()
        .await
        .expect("GET /api/graph")
        .json()
        .await
        .expect("graph json");
    assert_eq!(graph.model_id, "qwen4-test-model");
    assert_eq!(graph.nodes.len(), 2);
    assert_eq!(graph.edges.len(), 1);
    assert_eq!(graph.nodes[0].num_experts, Some(256));

    // 6. GET /api/trace + POST /api/trace/reset
    state.trace.inc_node_by(0, 7);
    state.trace.inc_node(1);
    state.trace.record_experts(0, &[42, 117, 42]);

    let trace: TraceSnapshot = client
        .get(format!("{base_url}/api/trace"))
        .send()
        .await
        .expect("GET /api/trace")
        .json()
        .await
        .expect("trace json");
    assert_eq!(trace.node_counts, vec![7, 1]);
    assert_eq!(trace.expert_counts[&0][42], 2);
    assert_eq!(trace.expert_counts[&0][117], 1);
    assert!(!trace.expert_tracing_enabled);

    let reset: TraceSnapshot = client
        .post(format!("{base_url}/api/trace/reset"))
        .send()
        .await
        .expect("POST /api/trace/reset")
        .json()
        .await
        .expect("reset json");
    assert_eq!(reset.node_counts, vec![0, 0]);
    assert_eq!(reset.expert_counts[&0][42], 0);
    assert_eq!(reset.generation, trace.generation + 1);

    // 7. POST /api/cancel
    assert!(!state.cancel_flag.load(Ordering::SeqCst));
    let cancel: Value = client
        .post(format!("{base_url}/api/cancel"))
        .send()
        .await
        .expect("POST /api/cancel")
        .json()
        .await
        .expect("cancel json");
    assert_eq!(cancel["cancelled"], true);
    assert!(state.cancel_flag.load(Ordering::SeqCst));

    let _ = shutdown_tx.send(true);
    handle.await.expect("join server").expect("clean shutdown");
}

#[tokio::test]
async fn test_trace_stream_sse_toggles_expert_tracing() {
    let state = sample_state();
    let router = build_base_router(Arc::clone(&state));
    let (base_url, shutdown_tx, handle) = spawn_test_server(router).await;
    let client = reqwest::Client::new();

    // Initially disabled with 0 subscribers.
    assert!(!state.trace.expert_tracing_enabled());
    assert_eq!(state.sse_subscribers.load(Ordering::SeqCst), 0);

    // Connect first SSE subscriber.
    let resp1 = client
        .get(format!("{base_url}/api/trace/stream"))
        .send()
        .await
        .expect("connect SSE 1");
    assert_eq!(resp1.status(), 200);
    let content_type = resp1
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    assert!(
        content_type.contains("text/event-stream"),
        "expected text/event-stream, got {content_type}"
    );
    let mut stream1 = resp1.bytes_stream();
    let mut buf1 = String::new();

    let init_ev = read_next_sse_event(&mut stream1, &mut buf1, Duration::from_secs(2)).await;
    assert_eq!(init_ev.kind, "snapshot");
    assert!(init_ev.expert_tracing_enabled);
    assert!(state.trace.expert_tracing_enabled());
    assert_eq!(state.sse_subscribers.load(Ordering::SeqCst), 1);

    // Connect second SSE subscriber concurrently.
    let resp2 = client
        .get(format!("{base_url}/api/trace/stream"))
        .send()
        .await
        .expect("connect SSE 2");
    assert_eq!(resp2.status(), 200);
    let mut stream2 = resp2.bytes_stream();
    let mut buf2 = String::new();
    let _init_ev2 = read_next_sse_event(&mut stream2, &mut buf2, Duration::from_secs(2)).await;
    assert_eq!(state.sse_subscribers.load(Ordering::SeqCst), 2);
    assert!(state.trace.expert_tracing_enabled());

    // Mutate counters and verify incremental delta event arrives at 4 Hz.
    state.trace.inc_node_by(0, 3);
    state.trace.record_experts(0, &[42, 117, 42]);

    let delta_ev = read_next_sse_event(&mut stream1, &mut buf1, Duration::from_secs(2)).await;
    assert_eq!(delta_ev.kind, "delta");
    assert_eq!(delta_ev.node_counts, vec![3, 0]);
    assert_eq!(delta_ev.node_deltas.get(&0), Some(&3));
    assert_eq!(delta_ev.expert_deltas[&0].get(&42), Some(&2));
    assert_eq!(delta_ev.expert_deltas[&0].get(&117), Some(&1));

    // Reset via HTTP and verify SSE emits reset event.
    client
        .post(format!("{base_url}/api/trace/reset"))
        .send()
        .await
        .expect("POST /api/trace/reset");
    let reset_ev = read_next_sse_event(&mut stream1, &mut buf1, Duration::from_secs(2)).await;
    assert_eq!(reset_ev.kind, "reset");
    assert_eq!(reset_ev.node_counts, vec![0, 0]);
    assert_eq!(reset_ev.generation, 1);

    // Disconnect client 1 -> count drops to 1, expert tracing MUST remain enabled.
    drop(stream1);
    let wait_drop_1 = Instant::now();
    while state.sse_subscribers.load(Ordering::SeqCst) != 1 {
        assert!(
            wait_drop_1.elapsed() < Duration::from_secs(2),
            "timed out waiting for subscriber 1 disconnect; count={}",
            state.sse_subscribers.load(Ordering::SeqCst)
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        state.trace.expert_tracing_enabled(),
        "expert tracing must stay enabled while second subscriber is connected"
    );

    // Disconnect client 2 -> count drops to 0, expert tracing MUST auto-disable.
    drop(stream2);
    let wait_drop_2 = Instant::now();
    while state.trace.expert_tracing_enabled() || state.sse_subscribers.load(Ordering::SeqCst) != 0
    {
        assert!(
            wait_drop_2.elapsed() < Duration::from_secs(2),
            "timed out waiting for subscriber 2 disconnect; count={}, tracing={}",
            state.sse_subscribers.load(Ordering::SeqCst),
            state.trace.expert_tracing_enabled()
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert_eq!(state.sse_subscribers.load(Ordering::SeqCst), 0);
    assert!(!state.trace.expert_tracing_enabled());

    let _ = shutdown_tx.send(true);
    handle.await.expect("join server").expect("clean shutdown");
}

#[tokio::test]
async fn test_large_request_body_over_2mib_allowed() {
    let state = sample_state();
    let modality_routes = Router::new()
        .route(
            "/v1/test/upload",
            post(|body: Bytes| async move { axum::Json(json!({ "bytes": body.len() })) }),
        )
        .route(
            "/v1/test/multipart",
            post(|mut multipart: Multipart| async move {
                let mut total = 0usize;
                while let Some(field) = multipart.next_field().await.expect("next_field") {
                    let data = field.bytes().await.expect("field bytes");
                    total += data.len();
                }
                axum::Json(json!({ "bytes": total }))
            }),
        );

    let merged = build_base_router(state).merge(modality_routes);
    let (base_url, shutdown_tx, handle) = spawn_test_server(merged).await;
    let client = reqwest::Client::new();

    // 1. Raw 4 MiB body (> Axum default 2 MiB limit)
    let raw_size = 4 * 1024 * 1024;
    let payload = vec![0x5Au8; raw_size];
    let resp = client
        .post(format!("{base_url}/v1/test/upload"))
        .body(payload)
        .send()
        .await
        .expect("POST 4 MiB raw body");
    assert_eq!(resp.status(), 200);
    let json_body: Value = resp.json().await.expect("upload json");
    assert_eq!(json_body["bytes"], raw_size);

    // 2. Multipart 3 MiB file upload (> Axum default 2 MiB limit)
    let mp_size = 3 * 1024 * 1024;
    let part = reqwest::multipart::Part::bytes(vec![0xA5u8; mp_size])
        .file_name("audio.wav")
        .mime_str("audio/wav")
        .expect("valid mime");
    let form = reqwest::multipart::Form::new().part("file", part);
    let mp_resp = client
        .post(format!("{base_url}/v1/test/multipart"))
        .multipart(form)
        .send()
        .await
        .expect("POST 3 MiB multipart");
    assert_eq!(mp_resp.status(), 200);
    let mp_json: Value = mp_resp.json().await.expect("multipart json");
    assert_eq!(mp_json["bytes"], mp_size);

    let _ = shutdown_tx.send(true);
    handle.await.expect("join server").expect("clean shutdown");
}

#[tokio::test]
async fn test_parent_watchdog_triggers_on_pipe_eof() {
    let mut fds = [-1i32; 2];
    let rc = unsafe { libc::pipe(fds.as_mut_ptr()) };
    assert_eq!(rc, 0, "pipe() failed");
    let read_fd = fds[0];
    let write_fd = fds[1];

    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
    spawn_parent_watchdog(None, Some(read_fd), shutdown_tx);

    // While write end remains open, watchdog must NOT fire.
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(!*shutdown_rx.borrow());

    let start = Instant::now();
    unsafe {
        libc::close(write_fd);
    }

    tokio::time::timeout(Duration::from_millis(100), shutdown_rx.changed())
        .await
        .expect("watchdog must fire within 100 ms of pipe EOF")
        .expect("watch channel should not close before sending true");

    let elapsed = start.elapsed();
    assert!(*shutdown_rx.borrow());
    assert!(
        elapsed < Duration::from_millis(100),
        "watchdog took {:?}, expected < 100ms",
        elapsed
    );

    unsafe {
        libc::close(read_fd);
    }
}

#[cfg(target_os = "macos")]
#[tokio::test]
async fn test_parent_watchdog_triggers_on_process_exit_kqueue() {
    let mut child = std::process::Command::new("/bin/sleep")
        .arg("30")
        .spawn()
        .expect("spawn /bin/sleep");
    let pid = child.id();

    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
    spawn_parent_watchdog(Some(pid), None, shutdown_tx);

    // While child process is alive, watchdog must NOT fire.
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(!*shutdown_rx.borrow());

    let start = Instant::now();
    child.kill().expect("kill child");
    let _ = child.wait();

    tokio::time::timeout(Duration::from_millis(100), shutdown_rx.changed())
        .await
        .expect("kqueue EVFILT_PROC watchdog must fire within 100 ms of process exit")
        .expect("watch channel should send true");

    let elapsed = start.elapsed();
    assert!(*shutdown_rx.borrow());
    assert!(
        elapsed < Duration::from_millis(100),
        "kqueue watchdog took {:?}, expected < 100ms",
        elapsed
    );
}

#[tokio::test]
async fn test_serve_worker_graceful_shutdown_with_active_sse_client() {
    // Bind directly to an ephemeral port with zero TOCTOU race against parallel tests.
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local_addr");

    let state = sample_state();
    let router = build_base_router(Arc::clone(&state));
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let handle =
        tokio::spawn(async move { serve_worker_on_listener(listener, router, shutdown_rx).await });

    let client = reqwest::Client::new();
    let base_url = format!("http://{addr}");

    // Wait until server accepts connections.
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        if client.get(format!("{base_url}/health")).send().await.is_ok() {
            break;
        }
        assert!(Instant::now() < deadline, "server did not become ready");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // Hold an active SSE client open.
    let resp = client
        .get(format!("{base_url}/api/trace/stream"))
        .send()
        .await
        .expect("open SSE");
    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let _ = read_next_sse_event(&mut stream, &mut buf, Duration::from_secs(2)).await;
    assert!(state.trace.expert_tracing_enabled());

    // Signal shutdown while SSE client is still open -> server MUST exit promptly.
    let _ = shutdown_tx.send(true);
    tokio::time::timeout(Duration::from_secs(2), handle)
        .await
        .expect("serve_worker must not hang on active SSE client during shutdown")
        .expect("join task")
        .expect("serve_worker Ok");

    assert_eq!(state.sse_subscribers.load(Ordering::SeqCst), 0);
    assert!(!state.trace.expert_tracing_enabled());
}

#[tokio::test]
async fn test_parent_watchdog_noop_does_not_shutdown_server() {
    let state = sample_state();
    let router = build_base_router(state);
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local_addr");

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    // Watchdog with neither parent_pid nor pipe_fd drops shutdown_tx without sending `true`.
    spawn_parent_watchdog(None, None, shutdown_tx);

    let handle =
        tokio::spawn(async move { serve_worker_on_listener(listener, router, shutdown_rx).await });

    let client = reqwest::Client::new();
    tokio::time::sleep(Duration::from_millis(50)).await;
    let resp = client
        .get(format!("http://{addr}/health"))
        .send()
        .await
        .expect("server must remain alive when watchdog has no parent_pid/pipe_fd");
    assert_eq!(resp.status(), 200);

    handle.abort();
}

#[cfg(target_os = "macos")]
#[tokio::test]
async fn test_parent_watchdog_combined_pid_and_pipe_and_already_dead_pid() {
    // 1. Both parent_pid (alive) and pipe_fd registered in the same kqueue: closing pipe triggers <100ms.
    let mut child = std::process::Command::new("/bin/sleep")
        .arg("30")
        .spawn()
        .expect("spawn /bin/sleep");
    let pid = child.id();

    let mut fds = [-1i32; 2];
    assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
    let (read_fd, write_fd) = (fds[0], fds[1]);

    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
    spawn_parent_watchdog(Some(pid), Some(read_fd), shutdown_tx);

    tokio::time::sleep(Duration::from_millis(25)).await;
    assert!(!*shutdown_rx.borrow());

    let start = Instant::now();
    unsafe {
        libc::close(write_fd);
    }
    tokio::time::timeout(Duration::from_millis(100), shutdown_rx.changed())
        .await
        .expect("combined kqueue watchdog must fire within 100 ms on pipe EOF")
        .expect("watch channel");
    assert!(*shutdown_rx.borrow());
    assert!(start.elapsed() < Duration::from_millis(100));

    unsafe {
        libc::close(read_fd);
    }
    let _ = child.kill();
    let _ = child.wait();

    // 2. Registering an already-exited PID triggers shutdown immediately (ESRCH).
    let (dead_tx, mut dead_rx) = watch::channel(false);
    spawn_parent_watchdog(Some(pid), None, dead_tx);
    tokio::time::timeout(Duration::from_millis(100), async {
        while !*dead_rx.borrow_and_update() {
            dead_rx.changed().await.expect("watch channel");
        }
    })
    .await
    .expect("already-exited PID must trigger immediate shutdown");
}

#[tokio::test]
async fn test_r2_worker_server_cancel_hook_invoked_on_post_cancel() {
    let state = sample_state();
    let hook_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let hook_hits_cb = Arc::clone(&hook_hits);
    state.register_cancel_hook(Arc::new(move || {
        hook_hits_cb.fetch_add(1, Ordering::SeqCst);
    }));

    let router = build_base_router(Arc::clone(&state));
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local_addr");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let handle =
        tokio::spawn(async move { serve_worker_on_listener(listener, router, shutdown_rx).await });

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{addr}/api/cancel"))
        .send()
        .await
        .expect("POST /api/cancel");
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    assert_eq!(hook_hits.load(Ordering::SeqCst), 1);
    assert!(
        state.is_cancelled(),
        "cancel_flag must remain set for single-request worker backward compatibility"
    );

    // Calling request_cancel() a second time invokes the hook again without deadlocking
    state.request_cancel();
    assert_eq!(hook_hits.load(Ordering::SeqCst), 2);

    let _ = shutdown_tx.send(true);
    let _ = handle.await;
}

#[test]
fn test_strict_loopback_header_and_peer_validators() {
    use axum::http::{HeaderMap, HeaderValue, header};
    use rumlx_server::{
        LoopbackRejection, is_loopback_bind_host, validate_loopback_request,
    };
    use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr};

    // Bind-host whitelist: only 127.0.0.1 and ::1.
    assert!(is_loopback_bind_host("127.0.0.1"));
    assert!(is_loopback_bind_host("::1"));
    assert!(!is_loopback_bind_host("0.0.0.0"));
    assert!(!is_loopback_bind_host("::"));
    assert!(!is_loopback_bind_host("192.168.1.50"));
    assert!(!is_loopback_bind_host("localhost"));

    let loopback_v4_ephemeral = SocketAddr::from((Ipv4Addr::LOCALHOST, 54321));
    let loopback_v6_ephemeral = SocketAddr::from((Ipv6Addr::LOCALHOST, 61234));
    let lan_peer = SocketAddr::from(([192, 168, 1, 50], 54321));

    let make_headers = |pairs: &[(&str, &str)]| {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.append(
                axum::http::header::HeaderName::from_bytes(k.as_bytes()).unwrap(),
                HeaderValue::from_str(v).unwrap(),
            );
        }
        h
    };

    // Missing ConnectInfo or non-loopback peer -> LocalOnly.
    let valid_h = make_headers(&[("host", "127.0.0.1:9006")]);
    assert_eq!(
        validate_loopback_request(None, &valid_h, 9006),
        Err(LoopbackRejection::LocalOnly)
    );
    assert_eq!(
        validate_loopback_request(Some(lan_peer), &valid_h, 9006),
        Err(LoopbackRejection::LocalOnly)
    );

    // Valid loopback requests with arbitrary client ephemeral peer.port() pass.
    for host in ["127.0.0.1:9006", "localhost:9006", "[::1]:9006"] {
        let h = make_headers(&[
            ("host", host),
            ("origin", &format!("http://{host}")),
            ("sec-fetch-site", "same-origin"),
        ]);
        assert_eq!(
            validate_loopback_request(Some(loopback_v4_ephemeral), &h, 9006),
            Ok(())
        );
        assert_eq!(
            validate_loopback_request(Some(loopback_v6_ephemeral), &h, 9006),
            Ok(())
        );
    }

    // Sec-Fetch-Site: none is allowed; cross-site / same-site rejected.
    let sfs_none = make_headers(&[("host", "127.0.0.1:9006"), ("sec-fetch-site", "none")]);
    assert_eq!(
        validate_loopback_request(Some(loopback_v4_ephemeral), &sfs_none, 9006),
        Ok(())
    );
    for bad_sfs in ["cross-site", "same-site", ""] {
        let h = make_headers(&[("host", "127.0.0.1:9006"), ("sec-fetch-site", bad_sfs)]);
        assert_eq!(
            validate_loopback_request(Some(loopback_v4_ephemeral), &h, 9006),
            Err(LoopbackRejection::ForbiddenOrigin)
        );
    }

    // DNS rebinding Host or wrong Host port rejected.
    for bad_host in [
        "evil.example:9006",
        "127.0.0.1.evil.example:9006",
        "127.0.0.1:9000",
        "127.0.0.1:54321",
        "127.0.0.1",
        "[::2]:9006",
    ] {
        let h = make_headers(&[("host", bad_host)]);
        assert_eq!(
            validate_loopback_request(Some(loopback_v4_ephemeral), &h, 9006),
            Err(LoopbackRejection::ForbiddenOrigin),
            "bad host `{bad_host}` must be rejected"
        );
    }

    // Missing Host or duplicate Host rejected.
    let empty_h = HeaderMap::new();
    assert_eq!(
        validate_loopback_request(Some(loopback_v4_ephemeral), &empty_h, 9006),
        Err(LoopbackRejection::ForbiddenOrigin)
    );
    let mut dup_host = HeaderMap::new();
    dup_host.append(header::HOST, HeaderValue::from_static("127.0.0.1:9006"));
    dup_host.append(header::HOST, HeaderValue::from_static("127.0.0.1:9006"));
    assert_eq!(
        validate_loopback_request(Some(loopback_v4_ephemeral), &dup_host, 9006),
        Err(LoopbackRejection::ForbiddenOrigin)
    );

    // Null / cross-origin / scheme-mismatch / port-mismatch Origin rejected.
    for bad_origin in [
        "null",
        "https://127.0.0.1:9006",
        "https://evil.example",
        "http://evil.example:9006",
        "http://127.0.0.1:9000",
        "http://127.0.0.1:54321",
        "http://127.0.0.1:9006/",
    ] {
        let h = make_headers(&[("host", "127.0.0.1:9006"), ("origin", bad_origin)]);
        assert_eq!(
            validate_loopback_request(Some(loopback_v4_ephemeral), &h, 9006),
            Err(LoopbackRejection::ForbiddenOrigin),
            "bad origin `{bad_origin}` must be rejected"
        );
    }
}

#[tokio::test]
async fn test_serve_worker_loopback_strict_rejects_non_loopback_bind() {
    let state = sample_state();
    let (_tx, rx) = watch::channel(false);
    for bad_host in ["0.0.0.0", "::", "192.168.1.5", "localhost"] {
        let router = build_base_router(Arc::clone(&state));
        let err = rumlx_server::serve_worker_loopback_strict(bad_host, 0, router, rx.clone())
            .await
            .expect_err("non-loopback bind must be rejected");
        assert!(
            matches!(err, rumlx_server::ServerError::NonLoopbackBind(_)),
            "expected NonLoopbackBind for `{bad_host}`, got {err:?}"
        );
    }
}

#[tokio::test]
async fn test_serve_worker_loopback_strict_on_listener_blocks_cross_origin_and_dns_rebinding() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;

    let state = sample_state();
    let router = build_base_router(Arc::clone(&state)).route(
        "/v1/restore/jobs",
        post(|| async { (axum::http::StatusCode::ACCEPTED, axum::Json(json!({"job_id": "ok"}))) }),
    );
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback ephemeral");
    let addr = listener.local_addr().expect("local_addr");
    let port = addr.port();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let handle = tokio::spawn(async move {
        rumlx_server::serve_worker_loopback_strict_on_listener(listener, router, shutdown_rx).await
    });

    let client = reqwest::Client::new();
    let base_url = format!("http://127.0.0.1:{port}");

    // 1. Clean loopback GET /health & POST /v1/restore/jobs with arbitrary client peer.port() pass
    //    AND include ZERO `Access-Control-Allow-Origin` header.
    let resp = client
        .get(format!("{base_url}/health"))
        .send()
        .await
        .expect("GET /health");
    assert_eq!(resp.status(), 200);
    assert!(
        resp.headers().get("access-control-allow-origin").is_none(),
        "strict loopback worker must NOT mount CorsLayer::permissive()"
    );

    // Same-origin loopback Origin + Sec-Fetch-Site: same-origin passes.
    let ok_job = client
        .post(format!("{base_url}/v1/restore/jobs"))
        .header("origin", format!("http://127.0.0.1:{port}"))
        .header("sec-fetch-site", "same-origin")
        .send()
        .await
        .expect("same-origin POST /v1/restore/jobs");
    assert_eq!(ok_job.status(), 202);
    assert!(ok_job.headers().get("access-control-allow-origin").is_none());

    // 2. Cross-origin Origin on /v1/restore/jobs and /api/cancel -> 403 forbidden_origin, no ACAO.
    for path in ["/v1/restore/jobs", "/api/cancel"] {
        let bad_origin = client
            .post(format!("{base_url}{path}"))
            .header("origin", "https://evil.example")
            .send()
            .await
            .expect("cross-origin POST");
        assert_eq!(bad_origin.status(), 403, "path {path} must reject cross-origin");
        assert!(bad_origin.headers().get("access-control-allow-origin").is_none());
        let body: Value = bad_origin.json().await.expect("error json");
        assert_eq!(body["error"]["code"], "forbidden_origin");

        let null_origin = client
            .post(format!("{base_url}{path}"))
            .header("origin", "null")
            .send()
            .await
            .expect("null origin POST");
        assert_eq!(null_origin.status(), 403);
        assert!(null_origin.headers().get("access-control-allow-origin").is_none());
        let body: Value = null_origin.json().await.expect("error json");
        assert_eq!(body["error"]["code"], "forbidden_origin");

        let bad_sfs = client
            .post(format!("{base_url}{path}"))
            .header("sec-fetch-site", "cross-site")
            .send()
            .await
            .expect("cross-site POST");
        assert_eq!(bad_sfs.status(), 403);
        assert!(bad_sfs.headers().get("access-control-allow-origin").is_none());
        let body: Value = bad_sfs.json().await.expect("error json");
        assert_eq!(body["error"]["code"], "forbidden_origin");
    }
    assert!(
        !state.is_cancelled(),
        "blocked cross-origin POST /api/cancel must NOT invoke cancel handler"
    );

    // 3. Port-mismatched loopback Origin (e.g. :9000 calling :9006 directly) -> 403 forbidden_origin.
    let wrong_port_origin = client
        .post(format!("{base_url}/v1/restore/jobs"))
        .header("origin", format!("http://127.0.0.1:{}", port.wrapping_add(1)))
        .send()
        .await
        .expect("wrong port origin");
    assert_eq!(wrong_port_origin.status(), 403);
    assert!(wrong_port_origin.headers().get("access-control-allow-origin").is_none());
    let body: Value = wrong_port_origin.json().await.expect("error json");
    assert_eq!(body["error"]["code"], "forbidden_origin");

    // 4. Raw TCP DNS-rebinding Host (`Host: evil.example:<port>`) -> 403 forbidden_origin, no ACAO.
    let mut stream = TcpStream::connect(addr).await.expect("raw tcp connect");
    let raw_req = format!(
        "POST /api/cancel HTTP/1.1\r\nHost: evil.example:{port}\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
    );
    stream.write_all(raw_req.as_bytes()).await.unwrap();
    let mut raw_resp = String::new();
    stream.read_to_string(&mut raw_resp).await.unwrap();
    assert!(
        raw_resp.starts_with("HTTP/1.1 403"),
        "DNS-rebinding Host must return 403, got: {raw_resp}"
    );
    assert!(
        !raw_resp
            .to_ascii_lowercase()
            .contains("access-control-allow-origin"),
        "strict loopback response must not contain ACAO: {raw_resp}"
    );
    assert!(
        raw_resp.contains("\"forbidden_origin\""),
        "expected forbidden_origin error code, got: {raw_resp}"
    );
    assert!(
        !state.is_cancelled(),
        "DNS-rebinding POST /api/cancel must NOT trigger cancel"
    );

    // 5. Legitimate loopback POST /api/cancel succeeds.
    let ok_cancel = client
        .post(format!("{base_url}/api/cancel"))
        .send()
        .await
        .expect("clean loopback POST /api/cancel");
    assert_eq!(ok_cancel.status(), 200);
    assert!(state.is_cancelled());

    let _ = shutdown_tx.send(true);
    let _ = handle.await;
}

#[test]
fn test_active_slot_guard_drop_order_and_panic_safety() {
    use rumlx_server::ActiveSlotGuard;

    struct DropOrderProbe {
        state: Arc<WorkerServerState>,
        observed: Arc<std::sync::Mutex<Vec<(u64, bool)>>>,
    }

    impl Drop for DropOrderProbe {
        fn drop(&mut self) {
            let active = self.state.stats_snapshot().requests_active;
            let is_idle = self.state.progress_snapshot() == ProgressSnapshot::idle();
            self.observed.lock().unwrap().push((active, is_idle));
        }
    }

    let state = sample_state();
    let observed = Arc::new(std::sync::Mutex::new(Vec::new()));

    // Normal drop with reset_progress_on_drop = true.
    state.set_progress(ProgressSnapshot {
        active: true,
        stage: "decode".to_string(),
        step: 2,
        total_steps: 4,
        fraction: 0.5,
        message: Some("busy".to_string()),
        elapsed_secs: 1.0,
        eta_secs: Some(1.0),
    });
    {
        let _guard = ActiveSlotGuard::acquire(
            Arc::clone(&state),
            DropOrderProbe {
                state: Arc::clone(&state),
                observed: Arc::clone(&observed),
            },
            true,
        );
        assert_eq!(state.stats_snapshot().requests_active, 1);
    }
    assert_eq!(
        *observed.lock().unwrap(),
        vec![(0, true)],
        "requests_active must decrement and progress must reset BEFORE slot drops"
    );

    // Panic unwind must still decrement and reset progress before releasing the slot.
    state.set_progress(ProgressSnapshot {
        active: true,
        stage: "prefill".to_string(),
        step: 1,
        total_steps: 2,
        fraction: 0.5,
        message: None,
        elapsed_secs: 0.2,
        eta_secs: None,
    });
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = ActiveSlotGuard::acquire(
            Arc::clone(&state),
            DropOrderProbe {
                state: Arc::clone(&state),
                observed: Arc::clone(&observed),
            },
            true,
        );
        assert_eq!(state.stats_snapshot().requests_active, 1);
        panic!("simulated worker panic");
    }));
    assert!(panic_res.is_err());
    assert_eq!(state.stats_snapshot().requests_active, 0);
    assert_eq!(state.progress_snapshot(), ProgressSnapshot::idle());
    assert_eq!(*observed.lock().unwrap(), vec![(0, true), (0, true)]);

    // With reset_progress_on_drop = false, progress stays intact while requests_active still drops first.
    state.set_progress(ProgressSnapshot {
        active: true,
        stage: "keep".to_string(),
        ..Default::default()
    });
    {
        let _guard = ActiveSlotGuard::acquire(
            Arc::clone(&state),
            DropOrderProbe {
                state: Arc::clone(&state),
                observed: Arc::clone(&observed),
            },
            false,
        );
        assert_eq!(state.stats_snapshot().requests_active, 1);
    }
    assert_eq!(
        *observed.lock().unwrap(),
        vec![(0, true), (0, true), (0, false)]
    );
}

#[tokio::test]
async fn test_loopback_rejection_dynamic_port_and_shared_error_envelopes() {
    use axum::body::to_bytes;
    use axum::http::StatusCode;
    use rumlx_server::{
        LoopbackRejection, is_protected_restore_or_fs_path, openai_error_response,
        percent_decode_strict,
    };

    // Dynamic port guidance must interpolate 9123 and never hardcode :9000.
    let local_resp = LoopbackRejection::LocalOnly.into_response_for_port(9123);
    assert_eq!(local_resp.status(), StatusCode::FORBIDDEN);
    let local_bytes = to_bytes(local_resp.into_body(), usize::MAX).await.unwrap();
    let local_json: Value = serde_json::from_slice(&local_bytes).unwrap();
    assert_eq!(local_json["error"]["code"], "local_only");
    assert_eq!(local_json["error"]["type"], "invalid_request_error");
    let msg = local_json["error"]["message"].as_str().unwrap();
    assert!(msg.contains("http://127.0.0.1:9123"), "got: {msg}");
    assert!(!msg.contains(":9000"), "must not hardcode :9000, got: {msg}");

    let origin_resp = LoopbackRejection::ForbiddenOrigin.into_response_for_port(9123);
    assert_eq!(origin_resp.status(), StatusCode::FORBIDDEN);
    let origin_bytes = to_bytes(origin_resp.into_body(), usize::MAX).await.unwrap();
    let origin_json: Value = serde_json::from_slice(&origin_bytes).unwrap();
    assert_eq!(origin_json["error"]["code"], "forbidden_origin");
    assert_eq!(origin_json["error"]["type"], "invalid_request_error");

    // percent_decode_strict
    assert_eq!(percent_decode_strict("fs").unwrap(), "fs");
    assert_eq!(percent_decode_strict("%66s").unwrap(), "fs");
    assert_eq!(percent_decode_strict("video%5frestore").unwrap(), "video_restore");
    assert!(percent_decode_strict("%2").is_err());
    assert!(percent_decode_strict("%zz").is_err());
    assert!(percent_decode_strict("%FF").is_err());

    // is_protected_restore_or_fs_path
    for protected in [
        "/api/fs/list",
        "/api/%66s/video",
        "/api/%zz/list",
        "/proxy/restore/v1/restore/jobs",
        "/proxy/VIDEO_RESTORE/v1/restore/jobs",
        "/proxy/%72estore/health",
        "/%FF/anything",
    ] {
        assert!(
            is_protected_restore_or_fs_path(protected),
            "expected protected: {protected}"
        );
    }
    for public in [
        "/",
        "/api/system",
        "/api/models",
        "/proxy/llm/health",
        "/proxy/video/v1/videos/generations",
    ] {
        assert!(
            !is_protected_restore_or_fs_path(public),
            "expected public: {public}"
        );
    }

    // openai_error_response (with and without code)
    let oai_with_code = openai_error_response(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        Some("bad_param"),
        "invalid step count",
    );
    assert_eq!(oai_with_code.status(), StatusCode::BAD_REQUEST);
    let oai_bytes = to_bytes(oai_with_code.into_body(), usize::MAX).await.unwrap();
    let oai_json: Value = serde_json::from_slice(&oai_bytes).unwrap();
    assert_eq!(
        oai_json,
        json!({
            "error": {
                "message": "invalid step count",
                "type": "invalid_request_error",
                "code": "bad_param",
            }
        })
    );

    let oai_no_code = openai_error_response(
        StatusCode::TOO_MANY_REQUESTS,
        "rate_limit_error",
        None,
        "busy",
    );
    assert_eq!(oai_no_code.status(), StatusCode::TOO_MANY_REQUESTS);
    let oai_nc_bytes = to_bytes(oai_no_code.into_body(), usize::MAX).await.unwrap();
    let oai_nc_json: Value = serde_json::from_slice(&oai_nc_bytes).unwrap();
    assert_eq!(
        oai_nc_json,
        json!({
            "error": {
                "message": "busy",
                "type": "rate_limit_error",
            }
        })
    );
}

