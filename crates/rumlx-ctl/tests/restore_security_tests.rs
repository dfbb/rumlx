use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::{Method, Request, StatusCode, header};
use http_body_util::BodyExt;
use rumlx_core::{
    ArchitectureId, GIB, HardwareProfile, MIB, ModelCapabilities, ModelEntry, ModelFactory,
    ModelKind,
};
use rumlx_ctl::supervisor::{MockModelFactory, fallback_architecture_budget};
use rumlx_ctl::{
    Supervisor, SupervisorConfig, build_ctl_router, serve_control_plane_on_listener,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tower::ServiceExt;

fn build_test_supervisor(
    host: &str,
    serve_port: u16,
) -> (tempfile::TempDir, tempfile::TempDir, Arc<Supervisor>) {
    let models_tmp = tempfile::tempdir().expect("models tmp");
    let data_tmp = tempfile::tempdir().expect("data tmp");
    let cfg = SupervisorConfig {
        worker_bin: PathBuf::from("/usr/bin/false"),
        host: host.to_string(),
        serve_port,
        models_dirs: vec![models_tmp.path().to_path_buf()],
        data_dir: data_tmp.path().to_path_buf(),
        mock_workers: true,
        factories: Vec::new(),
    };
    let sup = Supervisor::new(cfg).expect("supervisor");
    (models_tmp, data_tmp, sup)
}

fn percent_encode_query(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~' | b'/') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

fn build_req(
    method: Method,
    uri: &str,
    peer: Option<SocketAddr>,
    headers: &[(&str, &str)],
) -> Request<Body> {
    let mut builder = Request::builder().method(method).uri(uri);
    for (k, v) in headers {
        builder = builder.header(*k, *v);
    }
    let mut req = builder.body(Body::empty()).expect("build request");
    if let Some(addr) = peer {
        req.extensions_mut().insert(ConnectInfo(addr));
    }
    req
}

async fn read_json_body(resp: axum::response::Response) -> Value {
    let bytes = resp
        .into_body()
        .collect()
        .await
        .expect("collect body")
        .to_bytes();
    serde_json::from_slice(&bytes).expect("valid json body")
}

#[tokio::test]
async fn test_fs_and_restore_proxy_reject_non_loopback_and_missing_connect_info() {
    let (_m, _d, sup) = build_test_supervisor("0.0.0.0", 9000);
    let app = build_ctl_router(sup);

    let non_loopback_v4 = SocketAddr::from(([192, 168, 1, 50], 54321));
    let non_loopback_v6: SocketAddr = "[2001:db8::1]:54321".parse().unwrap();

    let cases: &[(Method, &str)] = &[
        (Method::GET, "/api/fs/list"),
        (Method::GET, "/api/fs/video?path=/tmp/clip.mp4"),
        (Method::POST, "/api/fs/pick-video"),
        (Method::OPTIONS, "/api/fs/list"),
        (Method::GET, "/api/%66s/list"),
        (Method::GET, "/api/%zz/list"),
        (Method::POST, "/proxy/restore/v1/restore/jobs"),
        (Method::POST, "/proxy/video_restore/v1/restore/jobs"),
        (Method::POST, "/proxy/RESTORE/v1/restore/jobs"),
        (Method::POST, "/proxy/%72estore/v1/restore/jobs"),
        (Method::POST, "/proxy/%20restore/v1/restore/jobs"),
        (Method::POST, "/proxy/video%5frestore/v1/restore/jobs"),
        (Method::POST, "/proxy/%FFrestore/v1/restore/jobs"),
        (Method::OPTIONS, "/proxy/restore/v1/restore/jobs"),
    ];

    for (method, uri) in cases {
        for peer in [Some(non_loopback_v4), Some(non_loopback_v6), None] {
            let req = build_req(
                method.clone(),
                uri,
                peer,
                &[
                    ("host", "127.0.0.1:9000"),
                    ("origin", "https://evil.example"),
                ],
            );
            let resp = app.clone().oneshot(req).await.expect("oneshot");
            assert_eq!(
                resp.status(),
                StatusCode::FORBIDDEN,
                "expected 403 local_only for {method} {uri} with peer={peer:?}"
            );
            assert!(
                resp.headers()
                    .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                    .is_none(),
                "must NOT emit Access-Control-Allow-Origin for {method} {uri} with peer={peer:?}"
            );
            let body = read_json_body(resp).await;
            assert_eq!(
                body["error"]["code"], "local_only",
                "expected error=local_only for {method} {uri} with peer={peer:?}, got {body}"
            );
        }
    }

    // Regression check: non-protected routes still work without ConnectInfo (ctl_unit_tests compat).
    let llm_resp = app
        .clone()
        .oneshot(build_req(Method::GET, "/proxy/llm/health", None, &[]))
        .await
        .expect("llm proxy oneshot");
    assert_eq!(llm_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn test_fs_and_restore_proxy_reject_cross_origin_and_dns_rebinding_host() {
    let (_m, _d, sup) = build_test_supervisor("0.0.0.0", 9000);
    let app = build_ctl_router(sup);

    // Ephemeral client port 54321 MUST NEVER be compared against Host/Origin port 9000.
    let loopback_v4 = SocketAddr::from(([127, 0, 0, 1], 54321));
    let loopback_v6: SocketAddr = "[::1]:54321".parse().unwrap();

    let forbidden_cases: Vec<(Method, &str, Vec<(&str, &str)>)> = vec![
        // Cross-origin Origin header across /api/fs and all /proxy/restore variants + OPTIONS preflight
        (
            Method::GET,
            "/api/fs/list",
            vec![("host", "127.0.0.1:9000"), ("origin", "https://evil.example")],
        ),
        (
            Method::POST,
            "/proxy/restore/v1/restore/jobs",
            vec![("host", "127.0.0.1:9000"), ("origin", "https://evil.example")],
        ),
        (
            Method::OPTIONS,
            "/proxy/restore/v1/restore/jobs",
            vec![
                ("host", "127.0.0.1:9000"),
                ("origin", "https://evil.example"),
                ("access-control-request-method", "POST"),
            ],
        ),
        (
            Method::POST,
            "/proxy/RESTORE/v1/restore/jobs",
            vec![("host", "127.0.0.1:9000"), ("origin", "https://evil.example")],
        ),
        (
            Method::POST,
            "/proxy/%72estore/v1/restore/jobs",
            vec![("host", "127.0.0.1:9000"), ("origin", "https://evil.example")],
        ),
        (
            Method::POST,
            "/proxy/video_restore/v1/restore/jobs",
            vec![("host", "127.0.0.1:9000"), ("origin", "https://evil.example")],
        ),
        // Origin: null
        (
            Method::GET,
            "/api/fs/list",
            vec![("host", "127.0.0.1:9000"), ("origin", "null")],
        ),
        (
            Method::POST,
            "/proxy/restore/v1/restore/jobs",
            vec![("host", "127.0.0.1:9000"), ("origin", "null")],
        ),
        // Sec-Fetch-Site: cross-site / same-site
        (
            Method::GET,
            "/api/fs/list",
            vec![("host", "127.0.0.1:9000"), ("sec-fetch-site", "cross-site")],
        ),
        (
            Method::POST,
            "/proxy/restore/v1/restore/jobs",
            vec![("host", "127.0.0.1:9000"), ("sec-fetch-site", "cross-site")],
        ),
        (
            Method::POST,
            "/proxy/restore/v1/restore/jobs",
            vec![("host", "127.0.0.1:9000"), ("sec-fetch-site", "same-site")],
        ),
        // DNS-rebinding Host headers & wrong ports & missing Host
        (
            Method::GET,
            "/api/fs/list",
            vec![("host", "evil.example:9000")],
        ),
        (
            Method::POST,
            "/proxy/restore/v1/restore/jobs",
            vec![("host", "evil.example:9000")],
        ),
        (
            Method::GET,
            "/api/fs/list",
            vec![("host", "127.0.0.1:9001")],
        ),
        (
            Method::GET,
            "/api/fs/list",
            vec![("host", "127.0.0.1:54321")],
        ),
        (Method::GET, "/api/fs/list", vec![]),
        // Origin scheme / port mismatch
        (
            Method::POST,
            "/proxy/restore/v1/restore/jobs",
            vec![("host", "127.0.0.1:9000"), ("origin", "https://127.0.0.1:9000")],
        ),
        (
            Method::POST,
            "/proxy/restore/v1/restore/jobs",
            vec![("host", "127.0.0.1:9000"), ("origin", "http://127.0.0.1:9006")],
        ),
    ];

    for (method, uri, hdrs) in forbidden_cases {
        let req = build_req(method.clone(), uri, Some(loopback_v4), &hdrs);
        let resp = app.clone().oneshot(req).await.expect("oneshot");
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "expected 403 forbidden_origin for {method} {uri} headers={hdrs:?}"
        );
        assert!(
            resp.headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .is_none(),
            "forbidden response must NOT carry ACAO header for {method} {uri}"
        );
        let body = read_json_body(resp).await;
        assert_eq!(
            body["error"]["code"], "forbidden_origin",
            "expected error=forbidden_origin for {method} {uri} headers={hdrs:?}, got {body}"
        );
    }

    // Valid loopback requests with arbitrary client peer.port() == 54321 MUST be accepted!
    let browse_dir = tempfile::tempdir().expect("browse dir");
    let list_uri = format!(
        "/api/fs/list?dir={}",
        percent_encode_query(browse_dir.path().to_str().unwrap())
    );

    let ok_fs_v4 = app
        .clone()
        .oneshot(build_req(
            Method::GET,
            &list_uri,
            Some(loopback_v4),
            &[
                ("host", "127.0.0.1:9000"),
                ("origin", "http://127.0.0.1:9000"),
                ("sec-fetch-site", "same-origin"),
            ],
        ))
        .await
        .expect("valid v4 fs list");
    assert_eq!(ok_fs_v4.status(), StatusCode::OK);
    assert!(
        ok_fs_v4
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none()
    );

    let ok_fs_v6 = app
        .clone()
        .oneshot(build_req(
            Method::GET,
            &list_uri,
            Some(loopback_v6),
            &[
                ("host", "[::1]:9000"),
                ("origin", "http://[::1]:9000"),
                ("sec-fetch-site", "none"),
            ],
        ))
        .await
        .expect("valid v6 fs list");
    assert_eq!(ok_fs_v6.status(), StatusCode::OK);
    assert!(
        ok_fs_v6
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none()
    );

    // Valid loopback request to /proxy/restore/... passes guard and reaches proxy_dispatch
    // (returning 503 worker_unavailable because :9006 is not started, NOT 403).
    let ok_proxy = app
        .clone()
        .oneshot(build_req(
            Method::POST,
            "/proxy/restore/v1/restore/jobs",
            Some(loopback_v4),
            &[
                ("host", "localhost:9000"),
                ("origin", "http://localhost:9000"),
                ("sec-fetch-site", "same-origin"),
            ],
        ))
        .await
        .expect("valid loopback restore proxy");
    assert_eq!(ok_proxy.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(
        ok_proxy
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none()
    );
}

#[tokio::test]
async fn test_fs_list_and_video_reject_traversal_and_non_video() {
    let (_m, _d, sup) = build_test_supervisor("127.0.0.1", 9000);
    let app = build_ctl_router(sup);
    let loopback = SocketAddr::from(([127, 0, 0, 1], 54321));
    let hdrs = [("host", "127.0.0.1:9000")];

    let tmp = tempfile::tempdir().expect("tmp");
    let secret_rs = tmp.path().join("secret.rs");
    std::fs::write(&secret_rs, b"fn main() {}").unwrap();

    // Directory traversal in /api/fs/list -> 400
    let resp_list_trav = app
        .clone()
        .oneshot(build_req(
            Method::GET,
            "/api/fs/list?dir=/tmp/../etc",
            Some(loopback),
            &hdrs,
        ))
        .await
        .unwrap();
    assert_eq!(resp_list_trav.status(), StatusCode::BAD_REQUEST);

    // Passing a regular file to /api/fs/list -> 400
    let list_file_uri = format!(
        "/api/fs/list?dir={}",
        percent_encode_query(secret_rs.to_str().unwrap())
    );
    let resp_list_file = app
        .clone()
        .oneshot(build_req(Method::GET, &list_file_uri, Some(loopback), &hdrs))
        .await
        .unwrap();
    assert_eq!(resp_list_file.status(), StatusCode::BAD_REQUEST);

    // Non-video file to /api/fs/video -> 400
    let video_non_vid_uri = format!(
        "/api/fs/video?path={}",
        percent_encode_query(secret_rs.to_str().unwrap())
    );
    let resp_non_vid = app
        .clone()
        .oneshot(build_req(
            Method::GET,
            &video_non_vid_uri,
            Some(loopback),
            &hdrs,
        ))
        .await
        .unwrap();
    assert_eq!(resp_non_vid.status(), StatusCode::BAD_REQUEST);

    // Non-video path even if nonexistent -> 400
    let resp_tmp_rs = app
        .clone()
        .oneshot(build_req(
            Method::GET,
            "/api/fs/video?path=/tmp/secret.rs",
            Some(loopback),
            &hdrs,
        ))
        .await
        .unwrap();
    assert_eq!(resp_tmp_rs.status(), StatusCode::BAD_REQUEST);

    // Traversal in /api/fs/video -> 400
    let resp_vid_trav = app
        .clone()
        .oneshot(build_req(
            Method::GET,
            "/api/fs/video?path=/tmp/../etc/fake.mp4",
            Some(loopback),
            &hdrs,
        ))
        .await
        .unwrap();
    assert_eq!(resp_vid_trav.status(), StatusCode::BAD_REQUEST);

    // Directory named `.mp4` passed to /api/fs/video -> 400
    let fake_dir = tmp.path().join("folder.mp4");
    std::fs::create_dir(&fake_dir).unwrap();
    let dir_vid_uri = format!(
        "/api/fs/video?path={}",
        percent_encode_query(fake_dir.to_str().unwrap())
    );
    let resp_dir_vid = app
        .clone()
        .oneshot(build_req(Method::GET, &dir_vid_uri, Some(loopback), &hdrs))
        .await
        .unwrap();
    assert_eq!(resp_dir_vid.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_fs_list_and_video_range_206_success() {
    let (_m, _d, sup) = build_test_supervisor("127.0.0.1", 9000);
    let app = build_ctl_router(sup);
    let loopback = SocketAddr::from(([127, 0, 0, 1], 54321));

    let tmp = tempfile::tempdir().expect("tmp");
    let clip_path = tmp.path().join("clip.mp4");
    let payload: Vec<u8> = (0..1024usize).map(|i| (i % 251) as u8).collect();
    std::fs::write(&clip_path, &payload).expect("write clip.mp4");
    std::fs::write(tmp.path().join(".hidden.mp4"), b"hidden").expect("write .hidden.mp4");
    std::fs::write(tmp.path().join("notes.txt"), b"notes").expect("write notes.txt");
    std::fs::create_dir(tmp.path().join("subdir")).expect("mkdir subdir");

    // 1. GET /api/fs/list returns ONLY subdir and clip.mp4
    let list_uri = format!(
        "/api/fs/list?dir={}",
        percent_encode_query(tmp.path().to_str().unwrap())
    );
    let list_resp = app
        .clone()
        .oneshot(build_req(
            Method::GET,
            &list_uri,
            Some(loopback),
            &[("host", "127.0.0.1:9000")],
        ))
        .await
        .expect("fs list");
    assert_eq!(list_resp.status(), StatusCode::OK);
    assert!(
        list_resp
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none()
    );
    let list_json = read_json_body(list_resp).await;
    let entries = list_json["entries"].as_array().expect("entries array");
    assert_eq!(
        entries.len(),
        2,
        "expected ONLY subdir and clip.mp4, got {entries:?}"
    );
    assert_eq!(entries[0]["name"], "subdir");
    assert_eq!(entries[0]["is_dir"], true);
    assert_eq!(entries[1]["name"], "clip.mp4");
    assert_eq!(entries[1]["is_dir"], false);
    assert_eq!(entries[1]["size_bytes"], 1024);

    // 2. GET /api/fs/video with Range: bytes=0-99 -> 206 Partial Content
    let vid_uri = format!(
        "/api/fs/video?path={}",
        percent_encode_query(clip_path.to_str().unwrap())
    );
    let range_resp = app
        .clone()
        .oneshot(build_req(
            Method::GET,
            &vid_uri,
            Some(loopback),
            &[("host", "127.0.0.1:9000"), ("range", "bytes=0-99")],
        ))
        .await
        .expect("video range 206");
    assert_eq!(range_resp.status(), StatusCode::PARTIAL_CONTENT);
    assert_eq!(
        range_resp
            .headers()
            .get(header::ACCEPT_RANGES)
            .and_then(|v| v.to_str().ok()),
        Some("bytes")
    );
    assert_eq!(
        range_resp
            .headers()
            .get(header::CONTENT_RANGE)
            .and_then(|v| v.to_str().ok()),
        Some("bytes 0-99/1024")
    );
    assert_eq!(
        range_resp
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("video/mp4")
    );
    assert_eq!(
        range_resp
            .headers()
            .get(header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok()),
        Some("100")
    );
    assert!(
        range_resp
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none()
    );
    let range_bytes = range_resp
        .into_body()
        .collect()
        .await
        .expect("collect range body")
        .to_bytes();
    assert_eq!(range_bytes.len(), 100);
    assert_eq!(&range_bytes[..], &payload[0..100]);

    // 3. Full file GET /api/fs/video without Range -> 200 OK with full 1024 bytes
    let full_resp = app
        .clone()
        .oneshot(build_req(
            Method::GET,
            &vid_uri,
            Some(loopback),
            &[("host", "127.0.0.1:9000")],
        ))
        .await
        .expect("video full 200");
    assert_eq!(full_resp.status(), StatusCode::OK);
    let full_bytes = full_resp
        .into_body()
        .collect()
        .await
        .expect("collect full body")
        .to_bytes();
    assert_eq!(&full_bytes[..], &payload[..]);

    // 4. Out-of-bounds Range -> 416 Range Not Satisfiable
    let bad_range_resp = app
        .clone()
        .oneshot(build_req(
            Method::GET,
            &vid_uri,
            Some(loopback),
            &[("host", "127.0.0.1:9000"), ("range", "bytes=2000-3000")],
        ))
        .await
        .expect("video bad range");
    assert_eq!(bad_range_resp.status(), StatusCode::RANGE_NOT_SATISFIABLE);
}

#[test]
fn test_supervisor_restore_worker_forces_loopback_bind_and_connect_host() {
    let make_cfg = |host: &str| SupervisorConfig {
        worker_bin: PathBuf::from("/usr/bin/false"),
        host: host.to_string(),
        serve_port: 9000,
        models_dirs: Vec::new(),
        data_dir: PathBuf::from("/tmp"),
        mock_workers: true,
        factories: Vec::new(),
    };

    for (ctrl_host, expected_restore, expected_llm_bind, expected_llm_connect) in [
        ("0.0.0.0", "127.0.0.1", "0.0.0.0", "127.0.0.1"),
        ("192.168.1.10", "127.0.0.1", "192.168.1.10", "192.168.1.10"),
        ("::", "::1", "::", "::1"),
        ("::1", "::1", "::1", "::1"),
        ("127.0.0.1", "127.0.0.1", "127.0.0.1", "127.0.0.1"),
    ] {
        let cfg = make_cfg(ctrl_host);
        assert_eq!(
            cfg.worker_bind_host(ModelKind::Restore),
            expected_restore,
            "restore worker_bind_host mismatch for control host `{ctrl_host}`"
        );
        assert_eq!(
            cfg.local_connect_host_for_kind(ModelKind::Restore),
            expected_restore,
            "restore local_connect_host_for_kind mismatch for control host `{ctrl_host}`"
        );
        assert_eq!(
            cfg.worker_bind_host(ModelKind::Llm),
            expected_llm_bind,
            "llm worker_bind_host must preserve existing behavior for `{ctrl_host}`"
        );
        assert_eq!(
            cfg.local_connect_host_for_kind(ModelKind::Llm),
            expected_llm_connect,
            "llm local_connect_host_for_kind must preserve existing behavior for `{ctrl_host}`"
        );
    }
}

#[test]
fn test_mock_model_factory_and_generic_fallback_budget() {
    let entry = ModelEntry {
        id: "Topaz-StarLightPrecise".to_string(),
        name: "Topaz-StarLightPrecise".to_string(),
        path: PathBuf::from("/tmp/Topaz-StarLightPrecise"),
        kind: ModelKind::Restore,
        arch: ArchitectureId::TopazStarLightPrecise,
        capabilities: ModelCapabilities {
            video_restore: true,
            ..Default::default()
        },
        disk_bytes: 7 * GIB,
        default_params: json!({}),
    };
    let hw_large = HardwareProfile {
        chip_name: "Apple M5 Max".to_string(),
        total_ram_bytes: 128 * GIB,
        metal_wired_limit_bytes: 96 * GIB,
        has_metal4_nax: true,
    };

    // MockModelFactory provides a uniform 128 MiB budget through the ModelFactory seam.
    let mock_factory = MockModelFactory;
    assert!(mock_factory.supports(&entry));
    let mock_budget = mock_factory
        .estimate_budget(&entry, &json!({}), &hw_large)
        .expect("mock budget");
    assert_eq!(mock_budget.resident_weights_bytes, 64 * MIB);
    assert_eq!(mock_budget.hard_ram_cap_bytes, 128 * MIB);

    // Generic fallback estimator stays bounded even for huge or zero-byte unknown checkpoints.
    let generic = fallback_architecture_budget(&entry, &json!({}), &hw_large)
        .expect("generic bounded fallback");
    assert_eq!(generic.resident_weights_bytes, 7 * GIB);
    assert!(generic.hard_ram_cap_bytes >= generic.metal_wired_bytes);

    let huge_unknown = ModelEntry {
        arch: ArchitectureId::Unknown("custom".to_string()),
        disk_bytes: 200 * GIB,
        ..entry
    };
    let capped = fallback_architecture_budget(&huge_unknown, &json!({}), &hw_large)
        .expect("capped unknown fallback");
    assert_eq!(capped.resident_weights_bytes, 32 * GIB);
    assert_eq!(capped.runtime_workspace_bytes, 4 * GIB);
}

#[tokio::test]
async fn test_serve_control_plane_on_listener_uses_bound_port_and_connect_info() {
    let (_m, _d, sup) = build_test_supervisor("127.0.0.1", 9000);
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral listener");
    let addr = listener.local_addr().expect("local_addr");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let handle = tokio::spawn(async move {
        serve_control_plane_on_listener(listener, sup, Some(shutdown_rx)).await
    });

    let tmp = tempfile::tempdir().expect("tmp");
    let client = reqwest::Client::new();
    let base = format!("http://{addr}");
    let list_url = format!(
        "{base}/api/fs/list?dir={}",
        percent_encode_query(tmp.path().to_str().unwrap())
    );

    // Legitimate loopback request using the actual ephemeral bound port succeeds with no ACAO.
    let ok = client.get(&list_url).send().await.expect("GET /api/fs/list");
    assert_eq!(ok.status(), 200);
    assert!(ok.headers().get("access-control-allow-origin").is_none());

    // Cross-origin request over loopback is blocked with 403 forbidden_origin and no ACAO.
    let bad = client
        .get(&list_url)
        .header("origin", "https://evil.example")
        .send()
        .await
        .expect("cross-origin GET /api/fs/list");
    assert_eq!(bad.status(), 403);
    assert!(bad.headers().get("access-control-allow-origin").is_none());
    let bad_json: Value = bad.json().await.expect("error json");
    assert_eq!(bad_json["error"]["code"], "forbidden_origin");

    let _ = shutdown_tx.send(true);
    let res = handle.await.expect("join server");
    assert!(res.is_ok(), "clean shutdown expected: {res:?}");
}

#[tokio::test]
async fn test_non_9000_expected_port_in_local_only_message_and_host_check() {
    let (_m, _d, sup) = build_test_supervisor("0.0.0.0", 9123);
    let app = rumlx_ctl::api::build_ctl_router_with_port(sup, 9123);

    // Non-loopback peer receives dynamic :9123 guidance, never hardcoded :9000.
    let remote = SocketAddr::from(([192, 168, 1, 50], 54321));
    let remote_resp = app
        .clone()
        .oneshot(build_req(
            Method::GET,
            "/api/fs/list",
            Some(remote),
            &[("host", "127.0.0.1:9123")],
        ))
        .await
        .expect("remote fs list");
    assert_eq!(remote_resp.status(), StatusCode::FORBIDDEN);
    let remote_body = read_json_body(remote_resp).await;
    assert_eq!(remote_body["error"]["code"], "local_only");
    let msg = remote_body["error"]["message"].as_str().unwrap();
    assert!(msg.contains("http://127.0.0.1:9123"), "got: {msg}");
    assert!(!msg.contains(":9000"), "must not hardcode :9000, got: {msg}");

    // Host targeting :9000 when bound to :9123 is rejected with 403 forbidden_origin.
    let loopback = SocketAddr::from(([127, 0, 0, 1], 54321));
    let wrong_host_resp = app
        .clone()
        .oneshot(build_req(
            Method::GET,
            "/api/fs/list",
            Some(loopback),
            &[("host", "127.0.0.1:9000")],
        ))
        .await
        .expect("wrong port host");
    assert_eq!(wrong_host_resp.status(), StatusCode::FORBIDDEN);
    let wrong_host_body = read_json_body(wrong_host_resp).await;
    assert_eq!(wrong_host_body["error"]["code"], "forbidden_origin");

    // Host matching :9123 succeeds.
    let tmp = tempfile::tempdir().expect("tmp");
    let uri = format!(
        "/api/fs/list?dir={}",
        percent_encode_query(tmp.path().to_str().unwrap())
    );
    let ok_resp = app
        .oneshot(build_req(
            Method::GET,
            &uri,
            Some(loopback),
            &[("host", "127.0.0.1:9123")],
        ))
        .await
        .expect("matching port host");
    assert_eq!(ok_resp.status(), StatusCode::OK);
}
