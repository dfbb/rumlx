use std::io::SeekFrom;
use std::path::{Component, Path as FsPath, PathBuf};

use axum::body::Body;
use axum::extract::Query;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use bytes::Bytes;
use futures_util::Stream;
use rumlx_server::{LoopbackRejection, openai_error_response};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncSeekExt};

use crate::api::VerifiedLoopbackRestore;

const ALLOWED_VIDEO_EXTENSIONS: &[&str] = &["mp4", "mov", "mkv", "avi", "webm", "m4v", "ts"];

#[derive(Debug, Default, Deserialize)]
struct FsListQuery {
    #[serde(default)]
    dir: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct FsVideoQuery {
    #[serde(default)]
    path: String,
}

#[derive(Debug, Serialize)]
struct FsListEntry {
    name: String,
    path: String,
    is_dir: bool,
    size_bytes: Option<u64>,
}

/// Builds the local-only `/api/fs/*` router. Must be mounted outside `CorsLayer::permissive()`
/// and behind the control-plane loopback guard middleware.
pub(crate) fn fs_router() -> Router {
    Router::new()
        .route("/api/fs/pick-video", post(fs_pick_video_handler))
        .route("/api/fs/list", get(fs_list_handler))
        .route("/api/fs/video", get(fs_video_handler))
}

fn bad_fs_request_response(code: &'static str, message: impl Into<String>) -> Response {
    openai_error_response(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        Some(code),
        message,
    )
}

/// `POST /api/fs/pick-video` — invokes macOS Finder file picker via `osascript`.
async fn fs_pick_video_handler(verified: Option<Extension<VerifiedLoopbackRestore>>) -> Response {
    if verified.is_none() {
        return LoopbackRejection::LocalOnly.into_response();
    }

    let script =
        r#"POSIX path of (choose file of type {"public.movie"} with prompt "选择要修复的本地视频")"#;
    let output = tokio::process::Command::new("osascript")
        .arg("-e")
        .arg(script)
        .stdin(std::process::Stdio::null())
        .output()
        .await;

    match output {
        Err(err) => openai_error_response(
            StatusCode::CONFLICT,
            "server_error",
            Some("gui_unavailable"),
            format!("macOS Finder picker unavailable: {err}"),
        ),
        Ok(out) if out.status.success() => {
            let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if path.is_empty() {
                (StatusCode::OK, Json(json!({ "cancelled": true }))).into_response()
            } else {
                (StatusCode::OK, Json(json!({ "path": path }))).into_response()
            }
        }
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            let lower = stderr.to_ascii_lowercase();
            if is_gui_unavailable_stderr(&lower) {
                openai_error_response(
                    StatusCode::CONFLICT,
                    "server_error",
                    Some("gui_unavailable"),
                    if stderr.is_empty() {
                        "GUI Finder session is unavailable (headless environment)".to_string()
                    } else {
                        stderr
                    },
                )
            } else if lower.contains("-128")
                || lower.contains("user canceled")
                || lower.contains("user cancelled")
                || out.status.code() == Some(1)
            {
                (StatusCode::OK, Json(json!({ "cancelled": true }))).into_response()
            } else {
                openai_error_response(
                    StatusCode::CONFLICT,
                    "server_error",
                    Some("gui_unavailable"),
                    if stderr.is_empty() {
                        format!("osascript exited with status {}", out.status)
                    } else {
                        stderr
                    },
                )
            }
        }
    }
}

fn is_gui_unavailable_stderr(lower: &str) -> bool {
    lower.contains("no user interaction allowed")
        || lower.contains("-1713")
        || lower.contains("windowserver")
        || lower.contains("kcgerror")
        || lower.contains("connection invalid")
        || lower.contains("not allowed to send apple events")
        || lower.contains("-10810")
        || lower.contains("cannot connect")
        || lower.contains("no gui")
}

/// `GET /api/fs/list?dir=<path>` — lists subdirectories and allowed video files (skipping dotfiles).
async fn fs_list_handler(
    verified: Option<Extension<VerifiedLoopbackRestore>>,
    Query(query): Query<FsListQuery>,
) -> Response {
    if verified.is_none() {
        return LoopbackRejection::LocalOnly.into_response();
    }

    let requested_dir = match query.dir.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => {
            if contains_parent_dir_component(raw) {
                return bad_fs_request_response(
                    "invalid_path",
                    "directory path must not contain `..` segments",
                );
            }
            let p = FsPath::new(raw);
            if !p.is_absolute() {
                return bad_fs_request_response("invalid_path", "directory path must be absolute");
            }
            p.to_path_buf()
        }
        None => default_browse_dir(),
    };

    match tokio::fs::metadata(&requested_dir).await {
        Ok(m) if m.is_dir() => {}
        Ok(_) => {
            return bad_fs_request_response("invalid_path", "requested path is not a directory");
        }
        Err(err) => {
            return bad_fs_request_response(
                "invalid_path",
                format!("directory is inaccessible: {err}"),
            );
        }
    }

    let canonical_dir = match tokio::fs::canonicalize(&requested_dir).await {
        Ok(p) => p,
        Err(err) => {
            return bad_fs_request_response(
                "invalid_path",
                format!("failed to canonicalize directory: {err}"),
            );
        }
    };

    let mut read_dir = match tokio::fs::read_dir(&canonical_dir).await {
        Ok(rd) => rd,
        Err(err) => {
            return bad_fs_request_response(
                "invalid_path",
                format!("failed to read directory: {err}"),
            );
        }
    };

    let mut entries: Vec<FsListEntry> = Vec::new();
    while let Ok(Some(entry)) = read_dir.next_entry().await {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let path = entry.path();
        let Ok(entry_meta) = tokio::fs::metadata(&path).await else {
            continue;
        };
        if entry_meta.is_dir() {
            entries.push(FsListEntry {
                name,
                path: path.to_string_lossy().into_owned(),
                is_dir: true,
                size_bytes: None,
            });
        } else if entry_meta.is_file() && is_allowed_video_path(&path) {
            entries.push(FsListEntry {
                name,
                path: path.to_string_lossy().into_owned(),
                is_dir: false,
                size_bytes: Some(entry_meta.len()),
            });
        }
    }

    entries.sort_by(|a, b| {
        b.is_dir
            .cmp(&a.is_dir)
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
            .then_with(|| a.name.cmp(&b.name))
    });

    let parent = canonical_dir
        .parent()
        .map(|p| p.to_string_lossy().into_owned());

    Json(json!({
        "dir": canonical_dir.to_string_lossy(),
        "parent": parent,
        "entries": entries,
    }))
    .into_response()
}

fn default_browse_dir() -> PathBuf {
    let volumes = FsPath::new("/Volumes");
    if volumes.is_dir() {
        return volumes.to_path_buf();
    }
    if let Some(home) = std::env::var_os("HOME") {
        let p = PathBuf::from(home);
        if p.is_dir() {
            return p;
        }
    }
    PathBuf::from("/")
}

/// `GET /api/fs/video?path=<abs_path>` — streams an existing regular video file with HTTP `Range` (`206`).
async fn fs_video_handler(
    verified: Option<Extension<VerifiedLoopbackRestore>>,
    Query(query): Query<FsVideoQuery>,
    headers: HeaderMap,
) -> Response {
    if verified.is_none() {
        return LoopbackRejection::LocalOnly.into_response();
    }

    let raw_path = query.path.trim();
    if raw_path.is_empty() || contains_parent_dir_component(raw_path) {
        return bad_fs_request_response(
            "invalid_path",
            "video path must be non-empty and must not contain `..` segments",
        );
    }

    let path = FsPath::new(raw_path);
    if !path.is_absolute() {
        return bad_fs_request_response("invalid_path", "video path must be absolute");
    }
    if !is_allowed_video_path(path) {
        return bad_fs_request_response(
            "invalid_video_path",
            "only video files (.mp4, .mov, .mkv, .avi, .webm, .m4v, .ts) are allowed",
        );
    }

    let canonical = match tokio::fs::canonicalize(path).await {
        Ok(p) => p,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return openai_error_response(
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                Some("not_found"),
                format!("video file not found: {raw_path}"),
            );
        }
        Err(err) => {
            return bad_fs_request_response(
                "invalid_path",
                format!("failed to resolve video path: {err}"),
            );
        }
    };

    // Re-check extension after symlink resolution to prevent `.mp4 -> /etc/passwd` bypasses.
    if !is_allowed_video_path(&canonical) {
        return bad_fs_request_response(
            "invalid_video_path",
            "resolved target does not have an allowed video file extension",
        );
    }

    let meta = match tokio::fs::metadata(&canonical).await {
        Ok(m) if m.is_file() => m,
        Ok(_) => {
            return bad_fs_request_response("invalid_video_path", "path is not a regular file");
        }
        Err(err) => {
            return bad_fs_request_response(
                "invalid_path",
                format!("failed to inspect video file: {err}"),
            );
        }
    };

    let file_len = meta.len();
    let content_type = video_content_type(&canonical);

    let mut file = match tokio::fs::File::open(&canonical).await {
        Ok(f) => f,
        Err(err) => {
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                Some("io_error"),
                format!("failed to open video file: {err}"),
            );
        }
    };

    if let Some(range_val) = headers.get(header::RANGE) {
        let range_str = match range_val.to_str() {
            Ok(s) => s,
            Err(_) => return range_not_satisfiable_response(file_len),
        };
        let Some((start, end)) = parse_byte_range(range_str, file_len) else {
            return range_not_satisfiable_response(file_len);
        };
        let chunk_len = end - start + 1;
        if let Err(err) = file.seek(SeekFrom::Start(start)).await {
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                Some("io_error"),
                format!("failed to seek video file: {err}"),
            );
        }

        let mut resp = Response::new(Body::from_stream(stream_file_range(file, chunk_len)));
        *resp.status_mut() = StatusCode::PARTIAL_CONTENT;
        let resp_headers = resp.headers_mut();
        resp_headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
        resp_headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
        resp_headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        if let Ok(cr) = HeaderValue::from_str(&format!("bytes {start}-{end}/{file_len}")) {
            resp_headers.insert(header::CONTENT_RANGE, cr);
        }
        if let Ok(cl) = HeaderValue::from_str(&chunk_len.to_string()) {
            resp_headers.insert(header::CONTENT_LENGTH, cl);
        }
        return resp;
    }

    let mut resp = Response::new(Body::from_stream(stream_file_range(file, file_len)));
    *resp.status_mut() = StatusCode::OK;
    let resp_headers = resp.headers_mut();
    resp_headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp_headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    resp_headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if let Ok(cl) = HeaderValue::from_str(&file_len.to_string()) {
        resp_headers.insert(header::CONTENT_LENGTH, cl);
    }
    resp
}

fn range_not_satisfiable_response(file_len: u64) -> Response {
    let mut resp = openai_error_response(
        StatusCode::RANGE_NOT_SATISFIABLE,
        "invalid_request_error",
        Some("range_not_satisfiable"),
        "requested byte range is not satisfiable",
    );
    if let Ok(cr) = HeaderValue::from_str(&format!("bytes */{file_len}")) {
        resp.headers_mut().insert(header::CONTENT_RANGE, cr);
    }
    resp.headers_mut()
        .insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    resp
}

fn parse_byte_range(header_val: &str, file_len: u64) -> Option<(u64, u64)> {
    if file_len == 0 {
        return None;
    }
    let trimmed = header_val.trim();
    let Some(prefix) = trimmed.as_bytes().get(..6) else {
        return None;
    };
    if !prefix.eq_ignore_ascii_case(b"bytes=") {
        return None;
    }
    let spec = trimmed[6..].trim();
    if spec.is_empty() || spec.contains(',') {
        return None;
    }
    let (start_s, end_s) = spec.split_once('-')?;
    let start_s = start_s.trim();
    let end_s = end_s.trim();

    if start_s.is_empty() {
        let suffix = end_s.parse::<u64>().ok()?;
        if suffix == 0 {
            return None;
        }
        let start = file_len.saturating_sub(suffix);
        return Some((start, file_len - 1));
    }

    let start = start_s.parse::<u64>().ok()?;
    if start >= file_len {
        return None;
    }
    if end_s.is_empty() {
        return Some((start, file_len - 1));
    }
    let raw_end = end_s.parse::<u64>().ok()?;
    if start > raw_end {
        return None;
    }
    Some((start, raw_end.min(file_len - 1)))
}

fn stream_file_range(
    file: tokio::fs::File,
    remaining: u64,
) -> impl Stream<Item = Result<Bytes, std::io::Error>> {
    const CHUNK_SIZE: usize = 64 * 1024;
    futures_util::stream::try_unfold((file, remaining), |(mut file, rem)| async move {
        if rem == 0 {
            return Ok::<_, std::io::Error>(None);
        }
        let to_read = rem.min(CHUNK_SIZE as u64) as usize;
        let mut buf = vec![0u8; to_read];
        let n = file.read(&mut buf).await?;
        if n == 0 {
            return Ok(None);
        }
        buf.truncate(n);
        Ok(Some((Bytes::from(buf), (file, rem - n as u64))))
    })
}

fn contains_parent_dir_component(raw: &str) -> bool {
    if raw.contains('\0') {
        return true;
    }
    FsPath::new(raw)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
}

fn is_allowed_video_path(path: &FsPath) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            ALLOWED_VIDEO_EXTENSIONS
                .iter()
                .any(|allowed| ext.eq_ignore_ascii_case(allowed))
        })
}

fn video_content_type(path: &FsPath) -> &'static str {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "mp4" | "m4v" => "video/mp4",
        "mov" => "video/quicktime",
        "mkv" => "video/x-matroska",
        "avi" => "video/x-msvideo",
        "webm" => "video/webm",
        "ts" => "video/mp2t",
        _ => "application/octet-stream",
    }
}
