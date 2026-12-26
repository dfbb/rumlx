//! macOS `ffmpeg` / `ffprobe` discovery, probing, symmetric width padding,
//! and streaming video reader/writer for `rumlx-restore`.
//!
//! Strictly enforces the `dfbb/videomod` (`slp26.py`) media I/O invariants:
//! - Reader uses `-fps_mode passthrough -vf scale=<scaled_w>:<target_h>:flags=lanczos,setsar=1 -f rawvideo -pix_fmt rgb24 pipe:1`.
//! - Width padding uses NumPy `mode="symmetric"` (boundary-repeating reflection) on the right edge.
//! - Temporal reflection uses `config::padded_frame_indices(orig_frames)` with a compact tail cache (<= 3 frames).
//! - Writer uses `-vf setsar=1 -frames:v <orig_frames>` (never `-shortest`), only maps input audio when `probe.has_audio == true`,
//!   writes to a same-directory temporary file `.<stem>.rumlx_tmp.<uuid>.mp4`, and commits atomically without
//!   overwriting existing files unless `allow_overwrite == true` (and never overwrites `input`).

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use half::bf16;
use rumlx_mlx::{Dtype, MlxArray, MlxError};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use uuid::Uuid;

use crate::config::{
    GeometryPlan, JobCancelState, RestoreConfigError, atomic_move_no_overwrite,
    padded_frame_indices, paths_refer_to_same_file,
};

/// Environment variable override for the `ffmpeg` binary path.
pub const ENV_RUMLX_FFMPEG: &str = "RUMLX_FFMPEG";
/// Environment variable override for the `ffprobe` binary path.
pub const ENV_RUMLX_FFPROBE: &str = "RUMLX_FFPROBE";

/// Precomputed exact LUT mapping RGB `u8` `[0..=255]` to little-endian BF16 bit patterns
/// of `(v as f32) / 127.5 - 1.0`, matching `slp26.py:2652-2656`.
static RGB_U8_TO_BF16_BITS: LazyLock<[u16; 256]> = LazyLock::new(|| {
    let mut table = [0u16; 256];
    for (idx, slot) in table.iter_mut().enumerate() {
        let normalized = (idx as f32) / 127.5_f32 - 1.0_f32;
        *slot = bf16::from_f32(normalized).to_bits();
    }
    table
});

/// Errors produced by `ffmpeg` / `ffprobe` discovery, probing, or streaming media I/O.
#[derive(Debug, Error)]
pub enum MediaError {
    #[error("required binary `{name}` not found (searched: {searched})")]
    BinaryNotFound { name: String, searched: String },

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("MLX error: {0}")]
    Mlx(#[from] MlxError),

    #[error("configuration error: {0}")]
    Config(#[from] RestoreConfigError),

    #[error("video probe failed: {0}")]
    ProbeFailed(String),

    #[error("ffmpeg ({stage}) failed with exit code {code:?}: {stderr}")]
    FfmpegFailed {
        stage: &'static str,
        code: Option<i32>,
        stderr: String,
    },

    #[error("invalid video geometry: {0}")]
    InvalidDimensions(String),

    #[error("invalid RGB frame buffer length: expected {expected} bytes, got {actual} bytes")]
    InvalidFrameBuffer { expected: usize, actual: usize },

    #[error("video frame count mismatch: expected {expected}, got {actual}")]
    FrameCountMismatch { expected: usize, actual: usize },

    #[error("failed to commit restored output video: {0}")]
    OutputCommitFailed(String),

    #[error("streaming video reader has already been aborted or closed")]
    ReaderClosed,

    #[error("streaming video writer has already been finished or aborted")]
    WriterClosed,

    #[error("media operation cancelled")]
    Cancelled,
}

/// Discovered paths to the `ffmpeg` and `ffprobe` binaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FfmpegBins {
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
}

/// Discovers `ffmpeg` and `ffprobe` executables in priority order:
/// 1. `RUMLX_FFMPEG` / `RUMLX_FFPROBE` environment variables
/// 2. Directories in `PATH`
/// 3. `/opt/homebrew/bin`
/// 4. `/usr/local/bin`
pub fn discover_ffmpeg_bins() -> Result<FfmpegBins, MediaError> {
    let env_ffmpeg = std::env::var_os(ENV_RUMLX_FFMPEG);
    let env_ffprobe = std::env::var_os(ENV_RUMLX_FFPROBE);
    let path_var = std::env::var_os("PATH");

    let ffmpeg = find_binary("ffmpeg", env_ffmpeg.as_deref(), path_var.as_deref())?;
    let ffprobe = find_binary("ffprobe", env_ffprobe.as_deref(), path_var.as_deref())?;
    Ok(FfmpegBins { ffmpeg, ffprobe })
}

fn find_binary(
    default_name: &str,
    explicit_bin_path: Option<&OsStr>,
    path_var: Option<&OsStr>,
) -> Result<PathBuf, MediaError> {
    if let Some(raw) = explicit_bin_path
        && !raw.is_empty()
    {
        let candidate = PathBuf::from(raw);
        let has_separator = candidate.components().count() > 1 || candidate.is_absolute();
        if has_separator {
            if is_executable_file(&candidate) {
                return Ok(candidate);
            }
            return Err(MediaError::BinaryNotFound {
                name: default_name.to_string(),
                searched: format!("explicit binary path `{}`", candidate.display()),
            });
        }
        return search_dirs_for_binary(&candidate.to_string_lossy(), path_var);
    }

    search_dirs_for_binary(default_name, path_var)
}

fn search_dirs_for_binary(bin_name: &str, path_var: Option<&OsStr>) -> Result<PathBuf, MediaError> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();

    if let Some(paths) = path_var {
        for dir in std::env::split_paths(paths) {
            if !dir.as_os_str().is_empty() && seen.insert(dir.clone()) {
                dirs.push(dir);
            }
        }
    }
    for fallback in ["/opt/homebrew/bin", "/usr/local/bin"] {
        let fb = PathBuf::from(fallback);
        if seen.insert(fb.clone()) {
            dirs.push(fb);
        }
    }

    for dir in &dirs {
        let candidate = dir.join(bin_name);
        if is_executable_file(&candidate) {
            return Ok(candidate);
        }
    }

    let searched = dirs
        .iter()
        .map(|d| d.display().to_string())
        .collect::<Vec<_>>()
        .join(":");
    Err(MediaError::BinaryNotFound {
        name: bin_name.to_string(),
        searched,
    })
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        (meta.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Probed metadata of an input video file (display-oriented square-pixel dimensions,
/// exact frame rate expression, frame count, audio presence, and primary video stream index).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoProbe {
    pub width: usize,
    pub height: usize,
    pub fps_expr: String,
    pub fps_f64: f64,
    pub frame_count: usize,
    pub has_audio: bool,
    #[serde(default)]
    pub video_stream_index: usize,
}

/// Probes video dimensions, exact frame rate expression, frame count, primary video stream index,
/// and audio presence.
///
/// Applies non-square `sample_aspect_ratio` and Display Matrix / `tags.rotate` quarter-turn
/// rotation so `width` and `height` reflect true square-pixel display geometry.
/// When container metadata omits `nb_frames` (e.g. `N/A` in MKV/WebM/TS), falls back to
/// exact frame counting via `ffprobe -count_frames`.
pub fn probe_video(bins: &FfmpegBins, input: &Path) -> Result<VideoProbe, MediaError> {
    let never = AtomicBool::new(false);
    probe_video_cancellable(bins, input, &never)
}

/// Like [`probe_video`], polling `cancel` every 20 ms while `ffprobe` runs and immediately
/// killing/reaping the child process with [`MediaError::Cancelled`] if cancelled.
pub fn probe_video_cancellable(
    bins: &FfmpegBins,
    input: &Path,
    cancel: &AtomicBool,
) -> Result<VideoProbe, MediaError> {
    probe_video_with_cancel(bins, input, || cancel.load(Ordering::Acquire))
}

pub(crate) fn probe_video_with_cancel(
    bins: &FfmpegBins,
    input: &Path,
    is_cancelled: impl Fn() -> bool,
) -> Result<VideoProbe, MediaError> {
    if is_cancelled() {
        return Err(MediaError::Cancelled);
    }
    if !input.exists() {
        return Err(MediaError::ProbeFailed(format!(
            "input video does not exist: {}",
            input.display()
        )));
    }

    let mut cmd = Command::new(&bins.ffprobe);
    cmd.arg("-v")
        .arg("error")
        .arg("-print_format")
        .arg("json")
        .arg("-show_streams")
        .arg("-show_format")
        .arg(input);

    let output = run_command_cancellable(&mut cmd, "ffprobe", &is_cancelled)?;

    if !output.status.success() {
        return Err(MediaError::FfmpegFailed {
            stage: "ffprobe",
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }

    let root: Value = serde_json::from_slice(&output.stdout).map_err(|e| {
        MediaError::ProbeFailed(format!("failed to parse ffprobe JSON output: {e}"))
    })?;

    let streams = root
        .get("streams")
        .and_then(Value::as_array)
        .ok_or_else(|| MediaError::ProbeFailed("ffprobe output missing `streams` array".into()))?;

    let video = select_primary_video_stream(streams).ok_or_else(|| {
        MediaError::ProbeFailed(format!("no video stream found in `{}`", input.display()))
    })?;

    let video_stream_index = parse_nonneg_usize(video.get("index")).unwrap_or(0);

    let has_audio = streams
        .iter()
        .any(|s| s.get("codec_type").and_then(Value::as_str) == Some("audio"));

    let coded_w = parse_positive_usize(video.get("width")).ok_or_else(|| {
        MediaError::ProbeFailed(format!("invalid video width in `{}`", input.display()))
    })?;
    let coded_h = parse_positive_usize(video.get("height")).ok_or_else(|| {
        MediaError::ProbeFailed(format!("invalid video height in `{}`", input.display()))
    })?;

    // Apply non-square SAR to coded dimensions to obtain square-pixel display dimensions
    // BEFORE applying any Display Matrix / `tags.rotate` quarter-turn swap.
    let (sq_w, sq_h) = match parse_sample_aspect_ratio(video) {
        Some((sar_num, sar_den)) if sar_num != sar_den => {
            let w = ((coded_w as u128 * sar_num as u128 + (sar_den as u128 / 2)) / sar_den as u128)
                .max(1) as usize;
            (w, coded_h)
        }
        _ => (coded_w, coded_h),
    };

    let rot_deg = parse_stream_rotation_deg(video);
    let quarter_turn = matches!(rot_deg, 45..135 | 225..315);
    let (width, height) = if quarter_turn {
        (sq_h, sq_w)
    } else {
        (sq_w, sq_h)
    };

    let (fps_expr, fps_f64) = video
        .get("r_frame_rate")
        .and_then(Value::as_str)
        .and_then(parse_fps_expr)
        .or_else(|| {
            video
                .get("avg_frame_rate")
                .and_then(Value::as_str)
                .and_then(parse_fps_expr)
        })
        .ok_or_else(|| {
            MediaError::ProbeFailed(format!(
                "unable to determine positive frame rate for `{}`",
                input.display()
            ))
        })?;

    let frame_count = match parse_positive_usize(video.get("nb_frames")) {
        Some(n) => n,
        None => count_video_frames_exact(bins, input, video_stream_index, &is_cancelled)?,
    };

    Ok(VideoProbe {
        width,
        height,
        fps_expr,
        fps_f64,
        frame_count,
        has_audio,
        video_stream_index,
    })
}

fn select_primary_video_stream(streams: &[Value]) -> Option<&Value> {
    let is_video = |s: &&Value| s.get("codec_type").and_then(Value::as_str) == Some("video");
    let is_attached_pic = |s: &Value| {
        s.get("disposition")
            .and_then(|d| d.get("attached_pic"))
            .and_then(Value::as_i64)
            == Some(1)
    };
    let is_default = |s: &Value| {
        s.get("disposition")
            .and_then(|d| d.get("default"))
            .and_then(Value::as_i64)
            == Some(1)
    };

    streams
        .iter()
        .filter(is_video)
        .find(|s| !is_attached_pic(s) && is_default(s))
        .or_else(|| {
            streams
                .iter()
                .filter(is_video)
                .find(|s| !is_attached_pic(s))
        })
        .or_else(|| streams.iter().find(is_video))
}

fn parse_stream_rotation_deg(video: &Value) -> i32 {
    if let Some(side_data) = video.get("side_data_list").and_then(Value::as_array) {
        // Prefer explicit `Display Matrix` entry, falling back to any entry carrying `rotation`.
        let dm = side_data.iter().find(|entry| {
            entry
                .get("side_data_type")
                .and_then(Value::as_str)
                .is_some_and(|t| t.eq_ignore_ascii_case("Display Matrix"))
                && entry.get("rotation").is_some()
        });
        if let Some(angle) = dm.and_then(|e| parse_f64_value(e.get("rotation"))) {
            return (angle.round() as i32).rem_euclid(360);
        }
        for entry in side_data {
            if let Some(angle) = parse_f64_value(entry.get("rotation")) {
                return (angle.round() as i32).rem_euclid(360);
            }
        }
    }

    if let Some(angle) = video
        .get("tags")
        .and_then(|t| t.get("rotate"))
        .and_then(|v| parse_f64_value(Some(v)))
    {
        return (angle.round() as i32).rem_euclid(360);
    }

    0
}

fn parse_f64_value(val: Option<&Value>) -> Option<f64> {
    let v = val?;
    let parsed = match v {
        Value::Number(num) => num.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }?;
    parsed.is_finite().then_some(parsed)
}

fn parse_sample_aspect_ratio(video: &Value) -> Option<(usize, usize)> {
    let raw = video.get("sample_aspect_ratio").and_then(Value::as_str)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("n/a") {
        return None;
    }
    let (num_s, den_s) = trimmed
        .split_once(':')
        .or_else(|| trimmed.split_once('/'))?;
    let num = num_s.trim().parse::<usize>().ok()?;
    let den = den_s.trim().parse::<usize>().ok()?;
    if num == 0 || den == 0 {
        return None;
    }
    Some((num, den))
}

fn count_video_frames_exact(
    bins: &FfmpegBins,
    input: &Path,
    video_stream_index: usize,
    is_cancelled: &impl Fn() -> bool,
) -> Result<usize, MediaError> {
    let stream_selector = video_stream_index.to_string();

    // Pass 1: exact decoded frame count (`-count_frames` -> `nb_read_frames`).
    let mut cmd_frames = Command::new(&bins.ffprobe);
    cmd_frames
        .arg("-v")
        .arg("error")
        .arg("-select_streams")
        .arg(&stream_selector)
        .arg("-count_frames")
        .arg("-show_entries")
        .arg("stream=nb_read_frames")
        .arg("-print_format")
        .arg("json")
        .arg(input);

    let output = run_command_cancellable(&mut cmd_frames, "ffprobe_count_frames", is_cancelled)?;

    if !output.status.success() {
        return Err(MediaError::FfmpegFailed {
            stage: "ffprobe_count_frames",
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }

    if let Ok(root) = serde_json::from_slice::<Value>(&output.stdout)
        && let Some(n) = root
            .get("streams")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|s| parse_positive_usize(s.get("nb_read_frames")))
    {
        return Ok(n);
    }

    // Pass 2: fallback packet count (`-count_packets` -> `nb_read_packets`).
    let mut cmd_packets = Command::new(&bins.ffprobe);
    cmd_packets
        .arg("-v")
        .arg("error")
        .arg("-select_streams")
        .arg(&stream_selector)
        .arg("-count_packets")
        .arg("-show_entries")
        .arg("stream=nb_read_packets")
        .arg("-print_format")
        .arg("json")
        .arg(input);

    let pkt_out = run_command_cancellable(&mut cmd_packets, "ffprobe_count_packets", is_cancelled)?;

    if !pkt_out.status.success() {
        return Err(MediaError::FfmpegFailed {
            stage: "ffprobe_count_packets",
            code: pkt_out.status.code(),
            stderr: String::from_utf8_lossy(&pkt_out.stderr).trim().to_string(),
        });
    }

    if let Ok(root) = serde_json::from_slice::<Value>(&pkt_out.stdout)
        && let Some(n) = root
            .get("streams")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|s| parse_positive_usize(s.get("nb_read_packets")))
    {
        return Ok(n);
    }

    Err(MediaError::ProbeFailed(format!(
        "unable to determine video frame count for `{}`",
        input.display()
    )))
}

fn run_command_cancellable(
    cmd: &mut Command,
    _stage: &'static str,
    is_cancelled: &impl Fn() -> bool,
) -> Result<Output, MediaError> {
    if is_cancelled() {
        return Err(MediaError::Cancelled);
    }

    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    let stdout_handle = child.stdout.take().map(|mut s| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = s.read_to_end(&mut buf);
            buf
        })
    });
    let stderr_handle = child.stderr.take().map(|mut s| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = s.read_to_end(&mut buf);
            buf
        })
    });

    let status = loop {
        if is_cancelled() {
            let _ = child.kill();
            let _ = child.wait();
            if let Some(h) = stdout_handle {
                let _ = h.join();
            }
            if let Some(h) = stderr_handle {
                let _ = h.join();
            }
            return Err(MediaError::Cancelled);
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => thread::sleep(Duration::from_millis(20)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                if let Some(h) = stdout_handle {
                    let _ = h.join();
                }
                if let Some(h) = stderr_handle {
                    let _ = h.join();
                }
                return Err(MediaError::Io(e));
            }
        }
    };

    let stdout = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

fn parse_nonneg_usize(val: Option<&Value>) -> Option<usize> {
    let v = val?;
    match v {
        Value::Number(num) => num.as_u64().and_then(|n| usize::try_from(n).ok()),
        Value::String(s) => s.trim().parse::<usize>().ok(),
        _ => None,
    }
}

fn parse_positive_usize(val: Option<&Value>) -> Option<usize> {
    parse_nonneg_usize(val).filter(|&n| n > 0)
}

fn parse_fps_expr(expr: &str) -> Option<(String, f64)> {
    let trimmed = expr.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("n/a") {
        return None;
    }
    let fps = if let Some((num_s, den_s)) = trimmed.split_once('/') {
        let num = num_s.trim().parse::<f64>().ok()?;
        let den = den_s.trim().parse::<f64>().ok()?;
        if !num.is_finite() || !den.is_finite() || num <= 0.0 || den <= 0.0 {
            return None;
        }
        num / den
    } else {
        trimmed.parse::<f64>().ok()?
    };

    if fps.is_finite() && fps > 0.0 {
        Some((trimmed.to_string(), fps))
    } else {
        None
    }
}

// ============================================================================
// NumPy `mode="symmetric"` right-edge width padding, cropping, and BF16 LUT
// ============================================================================

/// Maps column index `x` onto `0..w` using NumPy `mode="symmetric"` boundary-repeating reflection:
/// period `2 * w` where `0..w` maps to `0..w` and `w..2*w` maps to `w-1..=0`.
#[inline]
fn symmetric_col_index(x: usize, w: usize) -> usize {
    let period = 2 * w;
    let m = x % period;
    if m < w { m } else { period - 1 - m }
}

/// Pads a single packed RGB24 frame (`w * h * 3` bytes) on the right edge to `padded_w`
/// using exact NumPy `mode="symmetric"` semantics (repeating boundary pixels, matching
/// `videomod_mac_slp26.py:2647`).
///
/// For example, `w = 6` (`[0, 1, 2, 3, 4, 5]`) padded to `padded_w = 16` yields columns
/// `[0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3]`.
pub fn pad_width_symmetric_rgb24(frame: &[u8], w: usize, h: usize, padded_w: usize) -> Vec<u8> {
    assert!(w >= 1, "source width must be >= 1, got {w}");
    assert!(
        padded_w >= w,
        "padded_w ({padded_w}) must be >= source width ({w})"
    );
    let expected = w
        .checked_mul(h)
        .and_then(|v| v.checked_mul(3))
        .expect("RGB24 source frame byte size overflow");
    assert_eq!(
        frame.len(),
        expected,
        "source RGB24 frame byte length mismatch (expected {expected}, got {})",
        frame.len()
    );

    let out_bytes = padded_w
        .checked_mul(h)
        .and_then(|v| v.checked_mul(3))
        .expect("RGB24 padded frame byte size overflow");
    let mut out = Vec::with_capacity(out_bytes);
    pad_width_symmetric_rgb24_into(frame, w, h, padded_w, &mut out);
    out
}

fn pad_width_symmetric_rgb24_into(
    frame: &[u8],
    w: usize,
    h: usize,
    padded_w: usize,
    dst: &mut Vec<u8>,
) {
    if padded_w == w {
        dst.extend_from_slice(frame);
        return;
    }

    let pad_right = padded_w - w;
    let pad_src_cols: Vec<usize> = (w..padded_w)
        .map(|x| symmetric_col_index(x, w) * 3)
        .collect();
    let src_row_bytes = w * 3;
    let dst_row_bytes = padded_w * 3;
    let start_len = dst.len();
    dst.resize(start_len + h * dst_row_bytes, 0);
    let out_slice = &mut dst[start_len..];

    for y in 0..h {
        let src_row = &frame[y * src_row_bytes..(y + 1) * src_row_bytes];
        let dst_row = &mut out_slice[y * dst_row_bytes..(y + 1) * dst_row_bytes];
        dst_row[..src_row_bytes].copy_from_slice(src_row);
        for (i, &src_off) in pad_src_cols.iter().enumerate() {
            let dst_off = src_row_bytes + i * 3;
            dst_row[dst_off] = src_row[src_off];
            dst_row[dst_off + 1] = src_row[src_off + 1];
            dst_row[dst_off + 2] = src_row[src_off + 2];
        }
    }
    debug_assert_eq!(pad_src_cols.len(), pad_right);
}

/// Crops a single padded RGB24 frame (`padded_w * h * 3` bytes) back to `0..w` (`w * h * 3` bytes).
pub fn crop_width_rgb24(padded_frame: &[u8], padded_w: usize, h: usize, w: usize) -> Vec<u8> {
    assert!(
        w <= padded_w,
        "crop width ({w}) must be <= padded_w ({padded_w})"
    );
    let expected = padded_w
        .checked_mul(h)
        .and_then(|v| v.checked_mul(3))
        .expect("RGB24 padded frame byte size overflow");
    assert_eq!(
        padded_frame.len(),
        expected,
        "padded RGB24 frame byte length mismatch (expected {expected}, got {})",
        padded_frame.len()
    );

    if w == padded_w {
        return padded_frame.to_vec();
    }

    let mut out = Vec::with_capacity(w * h * 3);
    crop_width_rgb24_into(padded_frame, padded_w, h, w, &mut out);
    out
}

fn crop_width_rgb24_into(
    padded_frame: &[u8],
    padded_w: usize,
    h: usize,
    w: usize,
    dst: &mut Vec<u8>,
) {
    dst.clear();
    if w == padded_w {
        dst.extend_from_slice(padded_frame);
        return;
    }
    let src_row_bytes = padded_w * 3;
    let dst_row_bytes = w * 3;
    dst.reserve(h * dst_row_bytes);
    for y in 0..h {
        let row_start = y * src_row_bytes;
        dst.extend_from_slice(&padded_frame[row_start..row_start + dst_row_bytes]);
    }
}

/// Converts packed RGB24 `u8` bytes into little-endian BF16 bytes normalized to `[-1.0, 1.0]`
/// (`x = rgb_u8 / 127.5 - 1.0`). Output length is strictly `rgb.len() * 2`.
pub fn rgb24_to_bf16_normalized_bytes(rgb: &[u8]) -> Vec<u8> {
    let lut = &*RGB_U8_TO_BF16_BITS;
    let mut out = Vec::with_capacity(rgb.len().saturating_mul(2));
    for &b in rgb {
        out.extend_from_slice(&lut[usize::from(b)].to_le_bytes());
    }
    out
}

/// Converts packed RGB24 frames (`[frames, height, padded_width, 3]`) into a native `NDHWC`
/// `[1, frames, height, padded_width, 3]` `Dtype::BFloat16` [`MlxArray`] normalized to `[-1.0, 1.0]`.
pub fn rgb24_to_bf16_mlx(
    padded_rgb: &[u8],
    frames: usize,
    height: usize,
    padded_width: usize,
) -> Result<MlxArray, MediaError> {
    let expected = frames
        .checked_mul(height)
        .and_then(|v| v.checked_mul(padded_width))
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| MediaError::InvalidDimensions("RGB24 slice byte count overflow".into()))?;
    if padded_rgb.len() != expected {
        return Err(MediaError::InvalidFrameBuffer {
            expected,
            actual: padded_rgb.len(),
        });
    }

    let t = i32::try_from(frames)
        .map_err(|_| MediaError::InvalidDimensions(format!("frames={frames} overflows i32")))?;
    let h = i32::try_from(height)
        .map_err(|_| MediaError::InvalidDimensions(format!("height={height} overflows i32")))?;
    let w = i32::try_from(padded_width).map_err(|_| {
        MediaError::InvalidDimensions(format!("padded_width={padded_width} overflows i32"))
    })?;

    let bf16_bytes = rgb24_to_bf16_normalized_bytes(padded_rgb);
    let arr = MlxArray::from_raw_bytes(&bf16_bytes, &[1, t, h, w, 3], Dtype::BFloat16)?;
    Ok(arr)
}

// ============================================================================
// StreamingVideoReader (ffmpeg decode pipe -> symmetric width pad + tail cache)
// ============================================================================

/// Streams Lanczos-scaled RGB24 frames from `ffmpeg`, applying right-edge NumPy `symmetric`
/// width padding and `4k + 1` temporal reflection using a bounded tail cache (at most 3 frames).
pub struct StreamingVideoReader {
    geom: GeometryPlan,
    frame_indices: Vec<usize>,
    cursor: usize,
    raw_frames_read: usize,
    scaled_frame_bytes: usize,
    padded_frame_bytes: usize,
    raw_frame_buf: Vec<u8>,
    tail_min_idx: usize,
    tail_cache: Vec<Option<Vec<u8>>>,
    child: Option<Child>,
    stdout: Option<ChildStdout>,
    stderr_thread: Option<JoinHandle<String>>,
    cancel: Option<Arc<AtomicBool>>,
    aborted: bool,
}

impl StreamingVideoReader {
    /// Spawns `ffmpeg` to decode and Lanczos-scale `input` into raw `rgb24` frames on `pipe:1`.
    pub fn open(bins: &FfmpegBins, input: &Path, geom: &GeometryPlan) -> Result<Self, MediaError> {
        Self::open_internal(bins, input, geom, None, None)
    }

    /// Spawns `ffmpeg` mapping the exact probed stream (`-map 0:{video_stream_index}`) with
    /// optional cooperative cancellation (`libc::poll` + child kill/reap).
    pub fn open_with_stream(
        bins: &FfmpegBins,
        input: &Path,
        geom: &GeometryPlan,
        video_stream_index: usize,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<Self, MediaError> {
        Self::open_internal(bins, input, geom, Some(video_stream_index), cancel)
    }

    fn open_internal(
        bins: &FfmpegBins,
        input: &Path,
        geom: &GeometryPlan,
        video_stream_index: Option<usize>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<Self, MediaError> {
        if cancel.as_ref().is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err(MediaError::Cancelled);
        }
        validate_geometry(geom)?;
        let frame_indices = padded_frame_indices(geom.orig_frames);
        if frame_indices.len() != geom.padded_frames {
            return Err(MediaError::InvalidDimensions(format!(
                "geometry padded_frames ({}) does not match padded_frame_indices({}) len ({})",
                geom.padded_frames,
                geom.orig_frames,
                frame_indices.len()
            )));
        }

        let scaled_frame_bytes = geom
            .scaled_w
            .checked_mul(geom.target_h)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| MediaError::InvalidDimensions("scaled frame size overflow".into()))?;
        let padded_frame_bytes = geom
            .padded_w
            .checked_mul(geom.target_h)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| MediaError::InvalidDimensions("padded frame size overflow".into()))?;

        // Determine the exact narrow window of source frames needed for temporal reflection.
        // Because `padded_frames - orig_frames <= 3`, `tail_cache` holds at most 3 frames.
        let tail_slice = &frame_indices[geom.orig_frames..];
        let (tail_min_idx, tail_cache_len) = if let (Some(&min_i), Some(&max_i)) =
            (tail_slice.iter().min(), tail_slice.iter().max())
        {
            (min_i, max_i - min_i + 1)
        } else {
            (usize::MAX, 0)
        };

        let mut cmd = Command::new(&bins.ffmpeg);
        cmd.arg("-v").arg("error").arg("-i").arg(input);
        if let Some(stream_idx) = video_stream_index {
            cmd.arg("-map").arg(format!("0:{stream_idx}"));
        }
        // Keep FFmpeg default auto-rotation enabled and normalize output SAR to 1:1.
        let mut child = cmd
            .arg("-fps_mode")
            .arg("passthrough")
            .arg("-vf")
            .arg(format!(
                "scale={}:{}:flags=lanczos,setsar=1",
                geom.scaled_w, geom.target_h
            ))
            .arg("-f")
            .arg("rawvideo")
            .arg("-pix_fmt")
            .arg("rgb24")
            .arg("pipe:1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let stdout = child.stdout.take().ok_or_else(|| {
            let _ = child.kill();
            let _ = child.wait();
            MediaError::ProbeFailed("failed to capture ffmpeg decode stdout".into())
        })?;
        let stderr_thread = child.stderr.take().map(spawn_stderr_drain);

        Ok(Self {
            geom: *geom,
            frame_indices,
            cursor: 0,
            raw_frames_read: 0,
            scaled_frame_bytes,
            padded_frame_bytes,
            raw_frame_buf: vec![0u8; scaled_frame_bytes],
            tail_min_idx,
            tail_cache: vec![None; tail_cache_len],
            child: Some(child),
            stdout: Some(stdout),
            stderr_thread,
            cancel,
            aborted: false,
        })
    }

    /// Returns the geometry plan associated with this reader.
    pub const fn geometry(&self) -> GeometryPlan {
        self.geom
    }

    /// Returns the number of padded frames yielded so far (`0..=geom.padded_frames`).
    pub const fn frames_yielded(&self) -> usize {
        self.cursor
    }

    /// Reads the next slice of up to `count` width-padded RGB24 (`u8`) frames.
    ///
    /// Returns `Ok(None)` once all `geom.padded_frames` frames have been emitted.
    /// Each frame has length `geom.target_h * geom.padded_w * 3` bytes.
    pub fn next_slice_rgb_u8(
        &mut self,
        count: usize,
    ) -> Result<Option<(Vec<u8>, usize)>, MediaError> {
        self.next_slice_rgb_u8_with_cancel(count, || false)
    }

    pub(crate) fn next_slice_rgb_u8_with_cancel(
        &mut self,
        count: usize,
        extra_cancel: impl Fn() -> bool,
    ) -> Result<Option<(Vec<u8>, usize)>, MediaError> {
        if self.aborted {
            return Err(MediaError::ReaderClosed);
        }
        if self
            .cancel
            .as_deref()
            .is_some_and(|c| c.load(Ordering::Acquire))
            || extra_cancel()
        {
            self.abort();
            return Err(MediaError::Cancelled);
        }
        if self.cursor >= self.geom.padded_frames {
            return Ok(None);
        }

        let remaining = self.geom.padded_frames - self.cursor;
        let take = remaining.min(count);
        if take == 0 {
            return Ok(Some((Vec::new(), 0)));
        }

        let out_cap = take
            .checked_mul(self.padded_frame_bytes)
            .ok_or_else(|| MediaError::InvalidDimensions("slice byte capacity overflow".into()))?;
        let mut out = Vec::with_capacity(out_cap);

        for _ in 0..take {
            if self
                .cancel
                .as_deref()
                .is_some_and(|c| c.load(Ordering::Acquire))
                || extra_cancel()
            {
                self.abort();
                return Err(MediaError::Cancelled);
            }

            let out_idx = self.cursor;
            let src_idx = self.frame_indices[out_idx];

            if out_idx < self.geom.orig_frames {
                let read_result = {
                    let stdout = self.stdout.as_mut().ok_or(MediaError::ReaderClosed)?;
                    read_exact_frame_cancellable(
                        stdout,
                        &mut self.raw_frame_buf,
                        self.cancel.as_deref(),
                        &extra_cancel,
                    )
                };
                match read_result {
                    Ok(n) if n == self.scaled_frame_bytes => {}
                    Ok(_) => {
                        let (code, stderr) = self.reap_decode_child();
                        if code.is_some_and(|c| c != 0) {
                            return Err(MediaError::FfmpegFailed {
                                stage: "decode",
                                code,
                                stderr,
                            });
                        }
                        return Err(MediaError::FrameCountMismatch {
                            expected: self.geom.orig_frames,
                            actual: self.raw_frames_read,
                        });
                    }
                    Err(MediaError::Cancelled) => {
                        self.abort();
                        return Err(MediaError::Cancelled);
                    }
                    Err(e) => {
                        let _ = self.reap_decode_child();
                        return Err(e);
                    }
                }

                self.raw_frames_read += 1;
                let frame_start = out.len();
                pad_width_symmetric_rgb24_into(
                    &self.raw_frame_buf,
                    self.geom.scaled_w,
                    self.geom.target_h,
                    self.geom.padded_w,
                    &mut out,
                );

                if src_idx >= self.tail_min_idx {
                    let slot = src_idx - self.tail_min_idx;
                    if slot < self.tail_cache.len() {
                        self.tail_cache[slot] = Some(out[frame_start..].to_vec());
                    }
                }

                if self.raw_frames_read == self.geom.orig_frames {
                    self.finish_decode_child(&extra_cancel)?;
                }
            } else {
                let slot = src_idx.checked_sub(self.tail_min_idx).ok_or(
                    MediaError::FrameCountMismatch {
                        expected: self.geom.orig_frames,
                        actual: self.raw_frames_read,
                    },
                )?;
                let cached = self.tail_cache.get(slot).and_then(Option::as_deref).ok_or(
                    MediaError::FrameCountMismatch {
                        expected: self.geom.orig_frames,
                        actual: self.raw_frames_read,
                    },
                )?;
                out.extend_from_slice(cached);
            }

            self.cursor += 1;
        }

        if self.cursor == self.geom.padded_frames {
            self.tail_cache.clear();
        }

        Ok(Some((out, take)))
    }

    /// Reads the next slice of up to `count` width-padded frames as little-endian BF16 bytes
    /// normalized to `[-1.0, 1.0]` (`x = rgb_u8 / 127.5 - 1.0`).
    ///
    /// Returned byte length is strictly `frames * geom.target_h * geom.padded_w * 3 * 2`.
    pub fn next_slice_rgb_bf16(
        &mut self,
        count: usize,
    ) -> Result<Option<(Vec<u8>, usize)>, MediaError> {
        let Some((rgb, frames)) = self.next_slice_rgb_u8(count)? else {
            return Ok(None);
        };
        Ok(Some((rgb24_to_bf16_normalized_bytes(&rgb), frames)))
    }

    /// Reads the next slice of up to `count` width-padded frames directly into a native `NDHWC`
    /// `[1, T, H, padded_W, 3]` `Dtype::BFloat16` [`MlxArray`] normalized to `[-1.0, 1.0]`.
    pub fn next_slice_rgb_bf16_mlx(
        &mut self,
        count: usize,
    ) -> Result<Option<(MlxArray, usize)>, MediaError> {
        self.next_slice_rgb_bf16_mlx_with_cancel(count, || false)
    }

    pub(crate) fn next_slice_rgb_bf16_mlx_with_cancel(
        &mut self,
        count: usize,
        extra_cancel: impl Fn() -> bool,
    ) -> Result<Option<(MlxArray, usize)>, MediaError> {
        let Some((rgb, frames)) = self.next_slice_rgb_u8_with_cancel(count, extra_cancel)? else {
            return Ok(None);
        };
        let arr = rgb24_to_bf16_mlx(&rgb, frames, self.geom.target_h, self.geom.padded_w)?;
        Ok(Some((arr, frames)))
    }

    /// Aborts decoding immediately, terminating and reaping the `ffmpeg` child process.
    pub fn abort(&mut self) {
        self.aborted = true;
        self.kill_and_reap_child();
        self.tail_cache.clear();
    }

    fn finish_decode_child(&mut self, extra_cancel: &impl Fn() -> bool) -> Result<(), MediaError> {
        if let Some(mut stdout) = self.stdout.take() {
            let mut probe_byte = [0u8; 1];
            loop {
                #[cfg(unix)]
                {
                    use std::os::unix::io::AsRawFd;
                    if let Err(err) = poll_fd_cancellable(
                        stdout.as_raw_fd(),
                        libc::POLLIN,
                        self.cancel.as_deref(),
                        extra_cancel,
                    ) {
                        drop(stdout);
                        self.abort();
                        return Err(err);
                    }
                }
                #[cfg(not(unix))]
                if self
                    .cancel
                    .as_deref()
                    .is_some_and(|c| c.load(Ordering::Acquire))
                    || extra_cancel()
                {
                    drop(stdout);
                    self.abort();
                    return Err(MediaError::Cancelled);
                }

                match stdout.read(&mut probe_byte) {
                    Ok(0) => break,
                    Ok(_) => {
                        drop(stdout);
                        self.kill_and_reap_child();
                        return Err(MediaError::FrameCountMismatch {
                            expected: self.geom.orig_frames,
                            actual: self.geom.orig_frames + 1,
                        });
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) => {
                        drop(stdout);
                        self.kill_and_reap_child();
                        return Err(MediaError::Io(e));
                    }
                }
            }
        }

        if let Some(mut child) = self.child.take() {
            let status = loop {
                if self
                    .cancel
                    .as_deref()
                    .is_some_and(|c| c.load(Ordering::Acquire))
                    || extra_cancel()
                {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = join_stderr_thread(self.stderr_thread.take());
                    self.aborted = true;
                    self.tail_cache.clear();
                    return Err(MediaError::Cancelled);
                }
                match child.try_wait() {
                    Ok(Some(status)) => break status,
                    Ok(None) => thread::sleep(Duration::from_millis(20)),
                    Err(e) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        let _ = join_stderr_thread(self.stderr_thread.take());
                        return Err(MediaError::Io(e));
                    }
                }
            };
            let stderr = join_stderr_thread(self.stderr_thread.take());
            if !status.success() {
                return Err(MediaError::FfmpegFailed {
                    stage: "decode",
                    code: status.code(),
                    stderr,
                });
            }
        } else {
            let _ = join_stderr_thread(self.stderr_thread.take());
        }
        Ok(())
    }

    fn reap_decode_child(&mut self) -> (Option<i32>, String) {
        drop(self.stdout.take());
        let code = if let Some(mut child) = self.child.take() {
            match child.wait() {
                Ok(status) => status.code(),
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    None
                }
            }
        } else {
            None
        };
        let stderr = join_stderr_thread(self.stderr_thread.take());
        (code, stderr)
    }

    fn kill_and_reap_child(&mut self) {
        drop(self.stdout.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let _ = join_stderr_thread(self.stderr_thread.take());
    }
}

impl Drop for StreamingVideoReader {
    fn drop(&mut self) {
        self.kill_and_reap_child();
    }
}

// ============================================================================
// StreamingVideoWriter (crop padded_w -> scaled_w, libx264, atomic commit)
// ============================================================================

/// Streams cropped RGB24 frames into an `ffmpeg` H.264 encoder writing to a same-directory
/// temporary file and commits atomically on [`StreamingVideoWriter::finish`] /
/// [`StreamingVideoWriter::finish_cancellable`].
pub struct StreamingVideoWriter {
    input_path: PathBuf,
    final_output: PathBuf,
    temp_path: PathBuf,
    geom: GeometryPlan,
    allow_overwrite: bool,
    frames_written: usize,
    scaled_frame_bytes: usize,
    padded_frame_bytes: usize,
    crop_buf: Vec<u8>,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    stderr_thread: Option<JoinHandle<String>>,
    cancel: Option<Arc<AtomicBool>>,
    committed: bool,
}

impl StreamingVideoWriter {
    /// Opens a streaming H.264 writer targeting `final_output` (via a same-directory temporary file).
    ///
    /// Always refuses if `final_output` resolves to `input`, even when `allow_overwrite == true`.
    pub fn open(
        bins: &FfmpegBins,
        input: &Path,
        final_output: &Path,
        geom: &GeometryPlan,
        probe: &VideoProbe,
        allow_overwrite: bool,
    ) -> Result<Self, MediaError> {
        Self::open_cancellable(
            bins,
            input,
            final_output,
            geom,
            probe,
            allow_overwrite,
            None,
        )
    }

    /// Like [`Self::open`], supporting cooperative cancellation (`POLLOUT` poll + child kill/reap
    /// + temp-file unlink).
    #[allow(clippy::too_many_arguments)]
    pub fn open_cancellable(
        bins: &FfmpegBins,
        input: &Path,
        final_output: &Path,
        geom: &GeometryPlan,
        probe: &VideoProbe,
        allow_overwrite: bool,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<Self, MediaError> {
        if cancel.as_ref().is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err(MediaError::Cancelled);
        }
        validate_geometry(geom)?;
        if probe.fps_expr.trim().is_empty() || !probe.fps_f64.is_finite() || probe.fps_f64 <= 0.0 {
            return Err(MediaError::ProbeFailed(format!(
                "invalid probed frame rate `{}` ({})",
                probe.fps_expr, probe.fps_f64
            )));
        }
        if final_output.as_os_str().is_empty() {
            return Err(MediaError::Config(RestoreConfigError::InvalidOutputPath {
                path: final_output.to_path_buf(),
                reason: "output path must not be empty".into(),
            }));
        }
        if final_output.is_dir() {
            return Err(MediaError::Config(RestoreConfigError::InvalidOutputPath {
                path: final_output.to_path_buf(),
                reason: "output path is a directory".into(),
            }));
        }
        if paths_refer_to_same_file(input, final_output) {
            return Err(MediaError::Config(RestoreConfigError::OutputMatchesInput {
                path: final_output.to_path_buf(),
            }));
        }

        let stem = final_output
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                MediaError::Config(RestoreConfigError::InvalidOutputPath {
                    path: final_output.to_path_buf(),
                    reason: "output path has no valid file stem".into(),
                })
            })?;
        let parent = match final_output.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        };
        fs::create_dir_all(&parent)?;

        let temp_path = parent.join(format!(".{stem}.rumlx_tmp.{}.mp4", Uuid::new_v4().simple()));

        let scaled_frame_bytes = geom
            .scaled_w
            .checked_mul(geom.target_h)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| MediaError::InvalidDimensions("scaled frame size overflow".into()))?;
        let padded_frame_bytes = geom
            .padded_w
            .checked_mul(geom.target_h)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| MediaError::InvalidDimensions("padded frame size overflow".into()))?;

        let mut cmd = Command::new(&bins.ffmpeg);
        cmd.arg("-y")
            .arg("-v")
            .arg("error")
            .arg("-f")
            .arg("rawvideo")
            .arg("-pix_fmt")
            .arg("rgb24")
            .arg("-s")
            .arg(format!("{}x{}", geom.scaled_w, geom.target_h))
            .arg("-r")
            .arg(probe.fps_expr.trim())
            .arg("-i")
            .arg("pipe:0");

        if probe.has_audio {
            cmd.arg("-i")
                .arg(input)
                .arg("-map")
                .arg("0:v:0")
                .arg("-map")
                .arg("1:a:0")
                .arg("-c:a")
                .arg("copy");
        }

        // Explicit 1:1 SAR on output video stream (and no rotation side-data from audio source).
        cmd.arg("-vf")
            .arg("setsar=1")
            .arg("-frames:v")
            .arg(geom.orig_frames.to_string())
            .arg("-c:v")
            .arg("libx264")
            .arg("-preset")
            .arg("medium")
            .arg("-crf")
            .arg("18")
            .arg("-pix_fmt")
            .arg("yuv420p")
            .arg("-movflags")
            .arg("+faststart")
            .arg(&temp_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn()?;
        let stdin = child.stdin.take().ok_or_else(|| {
            let _ = child.kill();
            let _ = child.wait();
            let _ = fs::remove_file(&temp_path);
            MediaError::OutputCommitFailed("failed to capture ffmpeg encode stdin".into())
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            if let Err(err) = set_fd_nonblocking(stdin.as_raw_fd()) {
                drop(stdin);
                let _ = child.kill();
                let _ = child.wait();
                let _ = fs::remove_file(&temp_path);
                return Err(MediaError::Io(err));
            }
        }
        let stderr_thread = child.stderr.take().map(spawn_stderr_drain);

        Ok(Self {
            input_path: input.to_path_buf(),
            final_output: final_output.to_path_buf(),
            temp_path,
            geom: *geom,
            allow_overwrite,
            frames_written: 0,
            scaled_frame_bytes,
            padded_frame_bytes,
            crop_buf: if geom.padded_w > geom.scaled_w {
                Vec::with_capacity(scaled_frame_bytes)
            } else {
                Vec::new()
            },
            child: Some(child),
            stdin: Some(stdin),
            stderr_thread,
            cancel,
            committed: false,
        })
    }

    /// Returns the path of the same-directory temporary MP4 file being written.
    pub fn temp_path(&self) -> &Path {
        &self.temp_path
    }

    /// Returns the number of unpadded output frames written so far (`0..=geom.orig_frames`).
    pub const fn frames_written(&self) -> usize {
        self.frames_written
    }

    /// Writes up to `frame_count` width-padded RGB24 frames, cropping `padded_w -> scaled_w`
    /// and ignoring any trailing temporal-padding frames once `geom.orig_frames` frames have been
    /// written.
    pub fn write_frames_rgb24(
        &mut self,
        padded_rgb: &[u8],
        frame_count: usize,
    ) -> Result<(), MediaError> {
        self.write_frames_rgb24_with_cancel(padded_rgb, frame_count, || false)
    }

    pub(crate) fn write_frames_rgb24_with_cancel(
        &mut self,
        padded_rgb: &[u8],
        frame_count: usize,
        extra_cancel: impl Fn() -> bool,
    ) -> Result<(), MediaError> {
        if self.stdin.is_none() {
            return Err(MediaError::WriterClosed);
        }
        if self
            .cancel
            .as_deref()
            .is_some_and(|c| c.load(Ordering::Acquire))
            || extra_cancel()
        {
            let _ = self.fail_and_cleanup();
            return Err(MediaError::Cancelled);
        }

        let expected = frame_count
            .checked_mul(self.padded_frame_bytes)
            .ok_or_else(|| {
                MediaError::InvalidDimensions("input RGB buffer size overflow".into())
            })?;
        if padded_rgb.len() != expected {
            return Err(MediaError::InvalidFrameBuffer {
                expected,
                actual: padded_rgb.len(),
            });
        }
        if frame_count == 0 {
            return Ok(());
        }

        let remaining = self.geom.orig_frames.saturating_sub(self.frames_written);
        if remaining == 0 {
            return Ok(());
        }
        let take = remaining.min(frame_count);

        let write_result: Result<(), MediaError> = (|| {
            let stdin = self.stdin.as_mut().expect("checked stdin is Some");
            let cancel_state = self.cancel.as_deref();
            if self.geom.padded_w == self.geom.scaled_w {
                let bytes_to_write = take * self.scaled_frame_bytes;
                write_all_cancellable(
                    stdin,
                    &padded_rgb[..bytes_to_write],
                    cancel_state,
                    &extra_cancel,
                )?;
            } else {
                for f in 0..take {
                    let frame =
                        &padded_rgb[f * self.padded_frame_bytes..(f + 1) * self.padded_frame_bytes];
                    crop_width_rgb24_into(
                        frame,
                        self.geom.padded_w,
                        self.geom.target_h,
                        self.geom.scaled_w,
                        &mut self.crop_buf,
                    );
                    write_all_cancellable(stdin, &self.crop_buf, cancel_state, &extra_cancel)?;
                }
            }
            Ok(())
        })();

        match write_result {
            Ok(()) => {
                self.frames_written += take;
                Ok(())
            }
            Err(MediaError::Cancelled) => {
                let _ = self.fail_and_cleanup();
                Err(MediaError::Cancelled)
            }
            Err(MediaError::Io(io_err)) => {
                let (code, stderr) = self.fail_and_cleanup();
                if code.is_some_and(|c| c != 0) || !stderr.is_empty() {
                    return Err(MediaError::FfmpegFailed {
                        stage: "encode",
                        code,
                        stderr,
                    });
                }
                Err(MediaError::Io(io_err))
            }
            Err(other) => {
                let _ = self.fail_and_cleanup();
                Err(other)
            }
        }
    }

    /// Finalizes `ffmpeg` encoding and atomically commits the output file.
    ///
    /// - When `allow_overwrite == false`, uses strict atomic exclusive move (`renamex_np` /
    ///   `renameat2` / `hard_link` + `unlink`) and automatically retries with `_slp_1.mp4`,
    ///   `_slp_2.mp4`, ... on `ErrorKind::AlreadyExists`.
    /// - When `allow_overwrite == true`, atomically replaces `final_output` via `std::fs::rename`
    ///   (still refusing if `final_output` refers to `input`).
    pub fn finish(self) -> Result<PathBuf, MediaError> {
        let cancel_state = JobCancelState::new();
        self.finish_cancellable(&cancel_state)
    }

    /// Finalizes `ffmpeg` encoding and atomically commits the output file coordinated through
    /// [`JobCancelState`] (`Running -> Cancelling` vs `Running -> Committing`).
    pub fn finish_cancellable(self, cancel_state: &JobCancelState) -> Result<PathBuf, MediaError> {
        self.finish_with_cancel(cancel_state, || false)
    }

    pub(crate) fn finish_with_cancel(
        mut self,
        cancel_state: &JobCancelState,
        extra_cancel: impl Fn() -> bool,
    ) -> Result<PathBuf, MediaError> {
        let writer_cancel = self.cancel.clone();
        let cancelled_now = || {
            cancel_state.is_cancelled()
                || writer_cancel
                    .as_deref()
                    .is_some_and(|c| c.load(Ordering::Acquire))
                || extra_cancel()
        };

        if cancelled_now() {
            let _ = self.fail_and_cleanup();
            return Err(MediaError::Cancelled);
        }

        if self.frames_written != self.geom.orig_frames {
            let actual = self.frames_written;
            let expected = self.geom.orig_frames;
            let _ = self.fail_and_cleanup();
            return Err(MediaError::FrameCountMismatch { expected, actual });
        }

        // 1. Flush and close stdin so ffmpeg finalizes the MP4 container (+faststart).
        if let Some(mut stdin) = self.stdin.take() {
            let _ = stdin.flush();
        }

        // 2. Wait for ffmpeg child via cancellable try_wait() every 20ms.
        let Some(mut child) = self.child.take() else {
            let _ = self.fail_and_cleanup();
            return Err(MediaError::WriterClosed);
        };
        let status = loop {
            if cancelled_now() {
                let _ = child.kill();
                let _ = child.wait();
                let _ = join_stderr_thread(self.stderr_thread.take());
                let _ = fs::remove_file(&self.temp_path);
                return Err(MediaError::Cancelled);
            }
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) => thread::sleep(Duration::from_millis(20)),
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = join_stderr_thread(self.stderr_thread.take());
                    let _ = fs::remove_file(&self.temp_path);
                    return Err(MediaError::Io(e));
                }
            }
        };
        let stderr = join_stderr_thread(self.stderr_thread.take());

        if !status.success() {
            let _ = fs::remove_file(&self.temp_path);
            return Err(MediaError::FfmpegFailed {
                stage: "encode",
                code: status.code(),
                stderr,
            });
        }

        // 3. ONLY after ffmpeg exits 0, atomically transition Running -> Committing.
        if extra_cancel() {
            let _ = cancel_state.request_cancel();
        }
        if !cancel_state.try_begin_commit() {
            let _ = fs::remove_file(&self.temp_path);
            return Err(MediaError::Cancelled);
        }

        // 4. Atomically commit temp_path -> final path.
        let committed_path = if self.allow_overwrite {
            if paths_refer_to_same_file(&self.input_path, &self.final_output) {
                let _ = fs::remove_file(&self.temp_path);
                return Err(MediaError::Config(RestoreConfigError::OutputMatchesInput {
                    path: self.final_output.clone(),
                }));
            }
            if let Err(e) = fs::rename(&self.temp_path, &self.final_output) {
                let _ = fs::remove_file(&self.temp_path);
                return Err(MediaError::Io(e));
            }
            self.final_output.clone()
        } else {
            match self.commit_non_overwriting() {
                Ok(path) => path,
                Err(e) => {
                    let _ = fs::remove_file(&self.temp_path);
                    return Err(e);
                }
            }
        };

        self.committed = true;
        Ok(committed_path)
    }

    /// Aborts encoding, kills the `ffmpeg` child process, and removes the temporary file.
    pub fn abort(mut self) {
        let _ = self.fail_and_cleanup();
    }

    fn commit_non_overwriting(&self) -> Result<PathBuf, MediaError> {
        if !paths_refer_to_same_file(&self.input_path, &self.final_output) {
            match link_temp_no_overwrite(&self.temp_path, &self.final_output) {
                Ok(()) => return Ok(self.final_output.clone()),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
                Err(e) => return Err(MediaError::Io(e)),
            }
        }

        let parent = match self.final_output.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        };
        let ext = self
            .final_output
            .extension()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("mp4");
        let out_stem = self
            .final_output
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| {
                MediaError::OutputCommitFailed(format!(
                    "output path `{}` has no valid file stem",
                    self.final_output.display()
                ))
            })?;

        let (base_stem, start_n) = split_slp_collision_stem(out_stem);
        for offset in 0u64..100_000 {
            let n = start_n.saturating_add(offset);
            let candidate = parent.join(format!("{base_stem}_slp_{n}.{ext}"));
            if paths_refer_to_same_file(&self.input_path, &candidate) {
                continue;
            }
            match link_temp_no_overwrite(&self.temp_path, &candidate) {
                Ok(()) => return Ok(candidate),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(MediaError::Io(e)),
            }
        }

        Err(MediaError::OutputCommitFailed(format!(
            "exhausted unique _slp_N candidates in `{}`",
            parent.display()
        )))
    }

    fn fail_and_cleanup(&mut self) -> (Option<i32>, String) {
        drop(self.stdin.take());
        let code = if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            child.wait().ok().and_then(|s| s.code())
        } else {
            None
        };
        let stderr = join_stderr_thread(self.stderr_thread.take());
        let _ = fs::remove_file(&self.temp_path);
        (code, stderr)
    }
}

impl Drop for StreamingVideoWriter {
    fn drop(&mut self) {
        if !self.committed {
            let _ = self.fail_and_cleanup();
        }
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn validate_geometry(geom: &GeometryPlan) -> Result<(), MediaError> {
    if geom.scaled_w == 0 || geom.target_h == 0 || geom.orig_frames == 0 {
        return Err(MediaError::InvalidDimensions(format!(
            "scaled_w ({}), target_h ({}), and orig_frames ({}) must all be >= 1",
            geom.scaled_w, geom.target_h, geom.orig_frames
        )));
    }
    if geom.padded_w < geom.scaled_w {
        return Err(MediaError::InvalidDimensions(format!(
            "padded_w ({}) must be >= scaled_w ({})",
            geom.padded_w, geom.scaled_w
        )));
    }
    if geom.padded_frames < geom.orig_frames {
        return Err(MediaError::InvalidDimensions(format!(
            "padded_frames ({}) must be >= orig_frames ({})",
            geom.padded_frames, geom.orig_frames
        )));
    }
    Ok(())
}

#[cfg(unix)]
fn set_fd_nonblocking(fd: std::os::unix::io::RawFd) -> std::io::Result<()> {
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let rc = unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) };
    if rc < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(unix)]
fn poll_fd_cancellable(
    fd: std::os::unix::io::RawFd,
    events: libc::c_short,
    cancel_state: Option<&AtomicBool>,
    extra_cancel: &impl Fn() -> bool,
) -> Result<(), MediaError> {
    loop {
        if cancel_state.is_some_and(|c| c.load(Ordering::Acquire)) || extra_cancel() {
            return Err(MediaError::Cancelled);
        }
        let mut pfd = libc::pollfd {
            fd,
            events,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, 50) };
        if rc > 0 {
            return Ok(());
        }
        if rc == 0 {
            continue;
        }
        let err = std::io::Error::last_os_error();
        if err.kind() == ErrorKind::Interrupted {
            continue;
        }
        return Err(MediaError::Io(err));
    }
}

fn read_exact_frame_cancellable(
    reader: &mut ChildStdout,
    buf: &mut [u8],
    cancel_state: Option<&AtomicBool>,
    extra_cancel: &impl Fn() -> bool,
) -> Result<usize, MediaError> {
    let mut filled = 0usize;
    while filled < buf.len() {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            poll_fd_cancellable(reader.as_raw_fd(), libc::POLLIN, cancel_state, extra_cancel)?;
        }
        #[cfg(not(unix))]
        if cancel_state.is_some_and(|c| c.load(Ordering::Acquire)) || extra_cancel() {
            return Err(MediaError::Cancelled);
        }
        match reader.read(&mut buf[filled..]) {
            Ok(0) => return Ok(filled),
            Ok(n) => filled += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(MediaError::Io(e)),
        }
    }
    Ok(filled)
}

fn write_all_cancellable(
    stdin: &mut ChildStdin,
    data: &[u8],
    cancel_state: Option<&AtomicBool>,
    extra_cancel: &impl Fn() -> bool,
) -> Result<(), MediaError> {
    let mut written = 0usize;
    while written < data.len() {
        if cancel_state.is_some_and(|c| c.load(Ordering::Acquire)) || extra_cancel() {
            return Err(MediaError::Cancelled);
        }
        match stdin.write(&data[written..]) {
            Ok(0) => {
                return Err(MediaError::Io(std::io::Error::new(
                    ErrorKind::WriteZero,
                    "failed to write frame bytes to ffmpeg stdin",
                )));
            }
            Ok(n) => written += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                #[cfg(unix)]
                {
                    use std::os::unix::io::AsRawFd;
                    poll_fd_cancellable(
                        stdin.as_raw_fd(),
                        libc::POLLOUT,
                        cancel_state,
                        extra_cancel,
                    )?;
                }
                #[cfg(not(unix))]
                {
                    thread::sleep(Duration::from_millis(10));
                }
            }
            Err(e) => return Err(MediaError::Io(e)),
        }
    }
    Ok(())
}

fn spawn_stderr_drain(mut stderr: ChildStderr) -> JoinHandle<String> {
    thread::spawn(move || {
        let mut buf = String::new();
        let _ = stderr.read_to_string(&mut buf);
        buf.trim().to_string()
    })
}

fn join_stderr_thread(handle: Option<JoinHandle<String>>) -> String {
    handle.and_then(|h| h.join().ok()).unwrap_or_default()
}

fn link_temp_no_overwrite(tmp: &Path, dst: &Path) -> std::io::Result<()> {
    atomic_move_no_overwrite(tmp, dst)
}

fn split_slp_collision_stem(out_stem: &str) -> (&str, u64) {
    if let Some((prefix, num_str)) = out_stem.rsplit_once("_slp_")
        && !prefix.is_empty()
        && let Ok(k) = num_str.parse::<u64>()
    {
        return (prefix, k.saturating_add(1));
    }
    if let Some(prefix) = out_stem.strip_suffix("_slp")
        && !prefix.is_empty()
    {
        return (prefix, 1);
    }
    (out_stem, 1)
}
