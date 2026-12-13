use std::fs;
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tempfile::TempDir;

const RUMLX_BIN: &str = env!("CARGO_BIN_EXE_rumlx");
const REAL_MODELS_DIR: &str = "/Volumes/DFBBDISK/ai/local/models";
const MINIMAL_PATH: &str = "/usr/bin:/bin";

const EXPECTED_BENCHMARK_MODELS: [(&str, &str, &str); 5] = [
    ("Qwen4-35B-A3B-Uncensored-oQ6e-mtp", "llm", "qwen4_moe"),
    ("Qwen-Image-2.1-Turbo", "image", "qwen_image21"),
    ("fish-audio-drama-3-4bit", "tts", "fish_drama3"),
    ("cohere-transcribe-2.0-8bit", "asr", "cohere_asr_v2"),
    (
        "FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree",
        "video",
        "mini_max_h3_fast",
    ),
];

/// Copies ONLY the compiled `rumlx` binary into a fresh empty temporary directory
/// (no sibling `.metallib`, no `target/` directory) and verifies directory isolation.
fn relocate_single_binary() -> (TempDir, PathBuf) {
    let reloc_dir = tempfile::tempdir().expect("create relocated temp dir");
    let dst = reloc_dir.path().join("rumlx");
    fs::copy(RUMLX_BIN, &dst).expect("copy rumlx binary to relocated dir");
    let mut perms = fs::metadata(&dst).expect("stat relocated binary").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&dst, perms).expect("chmod +x relocated binary");

    // Verify zero sibling files (.metallib, target/, etc.) exist in the relocated directory.
    let entries: Vec<String> = fs::read_dir(reloc_dir.path())
        .expect("read relocated dir")
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        entries,
        vec!["rumlx".to_string()],
        "relocated directory must contain ONLY the standalone `rumlx` binary"
    );

    (reloc_dir, dst)
}

/// Builds a `Command` for the relocated binary with a minimal environment (`PATH=/usr/bin:/bin`,
/// no Python/ffmpeg/Homebrew/Cargo variables) rooted inside the empty relocated directory.
fn isolated_command(reloc_bin: &Path, reloc_dir: &Path, home_dir: &Path) -> Command {
    let mut cmd = Command::new(reloc_bin);
    cmd.current_dir(reloc_dir)
        .env_clear()
        .env("PATH", MINIMAL_PATH)
        .env("HOME", home_dir)
        .env("TMPDIR", std::env::temp_dir());
    cmd
}

/// Prefers port `19200` (and `19201..=19205` for workers), falling back to higher non-overlapping
/// 6-port blocks if another parallel test binary currently holds `19200..=19205`.
fn allocate_serve_port_block() -> u16 {
    let mut candidates = vec![19200u16];
    for step in 0..40u16 {
        candidates.push(19400 + step * 10);
    }
    for base in candidates {
        let mut guards = Vec::with_capacity(6);
        let mut all_free = true;
        for offset in 0..=5 {
            match TcpListener::bind(("127.0.0.1", base + offset)) {
                Ok(l) => guards.push(l),
                Err(_) => {
                    all_free = false;
                    break;
                }
            }
        }
        drop(guards);
        if all_free {
            return base;
        }
    }
    panic!("failed to find a free 6-port block for relocated E2E test");
}

fn process_alive(pid: u32) -> bool {
    // SAFETY: signal 0 probes process existence without delivering a signal.
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    if rc == 0 {
        return true;
    }
    let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
    errno != libc::ESRCH
}

fn wait_for_exit(pids: &[u32], timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if pids.iter().all(|&pid| !process_alive(pid)) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    pids.iter().all(|&pid| !process_alive(pid))
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

struct RelocatedServeGuard {
    child: Option<Child>,
}

impl RelocatedServeGuard {
    fn terminate_gracefully(&mut self) {
        if let Some(mut child) = self.child.take() {
            let pid = child.id() as libc::pid_t;
            // SAFETY: send SIGTERM to child process we spawned.
            unsafe {
                libc::kill(pid, libc::SIGTERM);
            }
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Ok(Some(_)) = child.try_wait() {
                    break;
                }
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }

    fn kill_immediately(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for RelocatedServeGuard {
    fn drop(&mut self) {
        self.terminate_gracefully();
    }
}

#[test]
fn test_relocated_binary_doctor_and_models_discovery() {
    let (reloc_dir, reloc_bin) = relocate_single_binary();
    let fake_home = tempfile::tempdir().expect("create isolated HOME");
    let data_dir = tempfile::tempdir().expect("create isolated data dir");

    // 1. `<reloc>/rumlx doctor` (human-readable output)
    let doctor_text = isolated_command(&reloc_bin, reloc_dir.path(), fake_home.path())
        .arg("doctor")
        .output()
        .expect("run relocated rumlx doctor");
    assert!(
        doctor_text.status.success(),
        "relocated `rumlx doctor` failed: {}",
        String::from_utf8_lossy(&doctor_text.stderr)
    );
    let stdout = String::from_utf8_lossy(&doctor_text.stdout);
    assert!(
        stdout.contains("Metal 4 NAX"),
        "doctor output missing Metal 4 NAX line:\n{stdout}"
    );
    assert!(
        stdout.contains("mlx.metallib"),
        "doctor output missing mlx.metallib digest:\n{stdout}"
    );
    assert!(
        stdout.contains("rumlx_base.metallib"),
        "doctor output missing rumlx_base.metallib digest:\n{stdout}"
    );
    assert!(
        stdout.contains("rumlx_nax.metallib"),
        "doctor output missing rumlx_nax.metallib digest:\n{stdout}"
    );

    // 2. `<reloc>/rumlx doctor --json` (exact SHA-256 and NAX verification)
    let doctor_json_out = isolated_command(&reloc_bin, reloc_dir.path(), fake_home.path())
        .args(["doctor", "--json"])
        .output()
        .expect("run relocated rumlx doctor --json");
    assert!(doctor_json_out.status.success());
    let doc: Value = serde_json::from_slice(&doctor_json_out.stdout).expect("valid doctor JSON");

    let chip = doc["chip_name"].as_str().unwrap_or("");
    let has_nax = doc["has_metal4_nax"].as_bool().unwrap_or(false);
    if chip.contains("M5") || chip.contains("M6") {
        assert!(
            has_nax,
            "Apple M5/M6 host ({chip}) must report Metal 4 NAX enabled"
        );
        assert!(
            stdout.contains("ENABLED"),
            "M5/M6 doctor text output must show Metal 4 NAX ENABLED:\n{stdout}"
        );
    }

    let mlx_sha = doc["embedded_metallibs"]["mlx_metallib"]["sha256"]
        .as_str()
        .unwrap_or("");
    let base_sha = doc["embedded_metallibs"]["rumlx_base_metallib"]["sha256"]
        .as_str()
        .unwrap_or("");
    let nax_sha = doc["embedded_metallibs"]["rumlx_nax_metallib"]["sha256"]
        .as_str()
        .unwrap_or("");
    assert!(is_sha256_hex(mlx_sha), "invalid mlx.metallib sha256: {mlx_sha}");
    assert!(
        is_sha256_hex(base_sha),
        "invalid rumlx_base.metallib sha256: {base_sha}"
    );
    assert!(
        is_sha256_hex(nax_sha),
        "invalid rumlx_nax.metallib sha256: {nax_sha}"
    );
    assert!(
        doc["embedded_metallibs"]["rumlx_base_metallib"]["bytes"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );
    assert!(
        doc["embedded_metallibs"]["rumlx_nax_metallib"]["bytes"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );

    // 3. `<reloc>/rumlx models --models-dir /Volumes/DFBBDISK/ai/local/models`
    assert!(
        Path::new(REAL_MODELS_DIR).is_dir(),
        "real benchmark models dir missing at {REAL_MODELS_DIR}"
    );
    let models_text = isolated_command(&reloc_bin, reloc_dir.path(), fake_home.path())
        .args([
            "models",
            "--models-dir",
            REAL_MODELS_DIR,
            "--data-dir",
            data_dir.path().to_str().unwrap(),
        ])
        .output()
        .expect("run relocated rumlx models");
    assert!(
        models_text.status.success(),
        "relocated `rumlx models` failed: {}",
        String::from_utf8_lossy(&models_text.stderr)
    );
    let models_stdout = String::from_utf8_lossy(&models_text.stdout);
    assert!(
        models_stdout.contains("NAX:"),
        "models table missing host header:\n{models_stdout}"
    );

    let models_json_out = isolated_command(&reloc_bin, reloc_dir.path(), fake_home.path())
        .args([
            "models",
            "--models-dir",
            REAL_MODELS_DIR,
            "--data-dir",
            data_dir.path().to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run relocated rumlx models --json");
    assert!(models_json_out.status.success());
    let models: Vec<Value> =
        serde_json::from_slice(&models_json_out.stdout).expect("valid models JSON array");

    for (expected_name, expected_kind, expected_arch) in EXPECTED_BENCHMARK_MODELS {
        let found = models
            .iter()
            .find(|m| m["name"].as_str() == Some(expected_name))
            .unwrap_or_else(|| {
                panic!("benchmark model `{expected_name}` was not discovered in {REAL_MODELS_DIR}")
            });
        assert_eq!(
            found["kind"].as_str(),
            Some(expected_kind),
            "model `{expected_name}` classified with wrong kind"
        );
        assert_eq!(
            found["arch"].as_str(),
            Some(expected_arch),
            "model `{expected_name}` classified with wrong arch"
        );
        assert!(
            found["budget"].is_object(),
            "model `{expected_name}` missing factory-estimated runtime budget"
        );
    }
}

#[tokio::test]
async fn test_relocated_binary_serve_lifecycle_isolation_and_zero_orphans() {
    assert!(
        Path::new(REAL_MODELS_DIR).is_dir(),
        "real benchmark models dir missing at {REAL_MODELS_DIR}"
    );

    let (reloc_dir, reloc_bin) = relocate_single_binary();
    let fake_home = tempfile::tempdir().expect("create isolated HOME");
    let data_dir = tempfile::tempdir().expect("create isolated data dir");
    let serve_port = allocate_serve_port_block();
    let base_url = format!("http://127.0.0.1:{serve_port}");

    let child = isolated_command(&reloc_bin, reloc_dir.path(), fake_home.path())
        .args([
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            &serve_port.to_string(),
            "--mock-workers",
            "--models-dir",
            REAL_MODELS_DIR,
            "--data-dir",
            data_dir.path().to_str().unwrap(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn relocated rumlx serve");

    let mut guard = RelocatedServeGuard { child: Some(child) };

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .expect("build HTTP client");

    // Wait for relocated control plane readiness.
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(resp) = client.get(format!("{base_url}/api/system")).send().await
            && resp.status().is_success()
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "relocated `rumlx serve` failed to become ready on {base_url}"
        );
        tokio::time::sleep(Duration::from_millis(40)).await;
    }

    // 1. Verify embedded Web UI (`GET /` and static assets) works with zero external files.
    let ui_resp = client
        .get(format!("{base_url}/"))
        .send()
        .await
        .expect("GET /");
    assert_eq!(ui_resp.status(), 200);
    let ui_html = ui_resp.text().await.expect("read index.html");
    assert!(
        ui_html.contains("rumlx") && ui_html.contains("<html"),
        "GET / did not serve embedded rumlx Web UI"
    );
    for asset in ["/app.js", "/visualizer.js", "/styles.css"] {
        let asset_resp = client
            .get(format!("{base_url}{asset}"))
            .send()
            .await
            .expect("GET embedded asset");
        assert_eq!(asset_resp.status(), 200, "embedded asset {asset} failed");
    }

    // 2. Verify `GET /api/system` telemetry.
    let sys: Value = client
        .get(format!("{base_url}/api/system"))
        .send()
        .await
        .expect("GET /api/system")
        .json()
        .await
        .expect("parse /api/system JSON");
    assert_eq!(sys["serve_port"], serve_port);
    assert_eq!(sys["mock_workers"], true);
    assert!(sys["total_ram_bytes"].as_u64().unwrap_or(0) >= 16 * 1024 * 1024 * 1024);
    assert!(sys["metal_wired_limit_bytes"].as_u64().unwrap_or(0) > 0);

    // 3. Verify `GET /api/models` discovers all 5 benchmark models.
    let models_doc: Value = client
        .get(format!("{base_url}/api/models"))
        .send()
        .await
        .expect("GET /api/models")
        .json()
        .await
        .expect("parse /api/models JSON");
    let models = models_doc["models"]
        .as_array()
        .expect("/api/models must return a `models` array");

    let find_id = |name: &str| -> String {
        models
            .iter()
            .find(|m| m["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("model `{name}` missing from GET /api/models"))["id"]
            .as_str()
            .unwrap()
            .to_string()
    };

    for (name, kind, arch) in EXPECTED_BENCHMARK_MODELS {
        let entry = models
            .iter()
            .find(|m| m["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("model `{name}` missing from GET /api/models"));
        assert_eq!(entry["kind"].as_str(), Some(kind));
        assert_eq!(entry["arch"].as_str(), Some(arch));
    }

    let llm_id = find_id("Qwen4-35B-A3B-Uncensored-oQ6e-mtp");
    let asr_id = find_id("cohere-transcribe-2.0-8bit");
    let video_id = find_id("FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree");

    // 4. Start LLM (+1) and Video (+5), verify start/stop isolation.
    let llm_start: Value = client
        .post(format!("{base_url}/api/models/{llm_id}/start"))
        .json(&json!({}))
        .send()
        .await
        .expect("start LLM")
        .json()
        .await
        .expect("parse LLM start");
    assert_eq!(llm_start["status"]["state"], "running");
    assert_eq!(llm_start["port"], serve_port + 1);
    let llm_pid = llm_start["status"]["pid"].as_u64().unwrap() as u32;
    assert!(process_alive(llm_pid));

    let vid_start: Value = client
        .post(format!("{base_url}/api/models/{video_id}/start"))
        .json(&json!({}))
        .send()
        .await
        .expect("start Video")
        .json()
        .await
        .expect("parse Video start");
    assert_eq!(vid_start["status"]["state"], "running");
    assert_eq!(vid_start["port"], serve_port + 5);
    let vid_pid_1 = vid_start["status"]["pid"].as_u64().unwrap() as u32;
    assert!(process_alive(vid_pid_1));

    // Stop Video cleanly; LLM MUST remain unaffected & healthy.
    let stop_vid = client
        .post(format!("{base_url}/api/models/{video_id}/stop"))
        .send()
        .await
        .expect("stop Video");
    assert_eq!(stop_vid.status(), 200);
    assert!(
        wait_for_exit(&[vid_pid_1], Duration::from_secs(3)),
        "stopped Video worker pid={vid_pid_1} did not exit"
    );
    assert!(process_alive(llm_pid), "stopping Video must not affect LLM");
    assert_eq!(
        client
            .get(format!("{base_url}/proxy/llm/health"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );

    // Restart Video, then SIGKILL it -> Video becomes `crashed (signal=9)`, LLM survives!
    let vid_restart: Value = client
        .post(format!("{base_url}/api/models/{video_id}/start"))
        .json(&json!({}))
        .send()
        .await
        .expect("restart Video")
        .json()
        .await
        .expect("parse Video restart");
    assert_eq!(vid_restart["status"]["state"], "running");
    let vid_pid_2 = vid_restart["status"]["pid"].as_u64().unwrap() as u32;
    assert_ne!(vid_pid_1, vid_pid_2);

    // SAFETY: simulate sudden crash/OOM kill of the Video worker process.
    unsafe {
        libc::kill(vid_pid_2 as libc::pid_t, libc::SIGKILL);
    }

    let crash_deadline = Instant::now() + Duration::from_secs(5);
    let mut saw_crashed = false;
    while Instant::now() < crash_deadline {
        let doc: Value = client
            .get(format!("{base_url}/api/models"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let arr = doc["models"].as_array().unwrap();
        let vid_entry = arr.iter().find(|m| m["id"] == video_id).unwrap();
        let llm_entry = arr.iter().find(|m| m["id"] == llm_id).unwrap();
        if vid_entry["status"]["state"] == "crashed" {
            assert_eq!(vid_entry["status"]["signal"], libc::SIGKILL as i64);
            assert_eq!(llm_entry["status"]["state"], "running");
            saw_crashed = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(40)).await;
    }
    assert!(saw_crashed, "Video crash was not detected by control plane");

    // Surviving LLM must still serve direct & proxied health checks cleanly.
    let direct_llm_health = client
        .get(format!("http://127.0.0.1:{}/health", serve_port + 1))
        .send()
        .await
        .expect("direct LLM health");
    assert_eq!(direct_llm_health.status(), 200);
    let proxy_llm_health = client
        .get(format!("{base_url}/proxy/llm/health"))
        .send()
        .await
        .expect("proxy LLM health");
    assert_eq!(proxy_llm_health.status(), 200);

    // Start ASR (+4) alongside surviving LLM, then kill parent -> zero orphan workers!
    let asr_start: Value = client
        .post(format!("{base_url}/api/models/{asr_id}/start"))
        .json(&json!({}))
        .send()
        .await
        .expect("start ASR")
        .json()
        .await
        .expect("parse ASR start");
    assert_eq!(asr_start["status"]["state"], "running");
    assert_eq!(asr_start["port"], serve_port + 4);
    let asr_pid = asr_start["status"]["pid"].as_u64().unwrap() as u32;
    assert!(process_alive(asr_pid));

    // Terminate parent `rumlx serve` abruptly (SIGKILL) and verify parent-death watchdog reaps all workers!
    guard.kill_immediately();
    let all_dead = wait_for_exit(&[llm_pid, asr_pid], Duration::from_millis(1000));
    if !all_dead {
        for pid in [llm_pid, asr_pid] {
            if process_alive(pid) {
                unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
            }
        }
    }
    assert!(
        all_dead,
        "orphan worker processes survived parent termination (llm_pid={llm_pid}, asr_pid={asr_pid})"
    );
}
