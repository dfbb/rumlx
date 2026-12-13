use std::ffi::{CStr, CString, c_char, c_int};
use std::path::Path;

use crate::MetalError;

#[repr(C)]
struct RawMp4Writer {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawMp4ProbeInfo {
    has_video: c_int,
    has_audio: c_int,
    video_codec: [c_char; 16],
    audio_codec: [c_char; 16],
    width: u32,
    height: u32,
    duration_seconds: f64,
}

impl Default for RawMp4ProbeInfo {
    fn default() -> Self {
        Self {
            has_video: 0,
            has_audio: 0,
            video_codec: [0; 16],
            audio_codec: [0; 16],
            width: 0,
            height: 0,
            duration_seconds: 0.0,
        }
    }
}

/// Stream metadata returned by native AVFoundation [`probe_mp4`].
#[derive(Debug, Clone, PartialEq)]
pub struct Mp4ProbeInfo {
    pub has_video: bool,
    pub has_audio: bool,
    pub video_codec: String,
    pub audio_codec: String,
    pub width: u32,
    pub height: u32,
    pub duration_seconds: f64,
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn rumlx_mp4_writer_create(
        path: *const c_char,
        width: u32,
        height: u32,
        fps: f64,
        sample_rate: u32,
        channels: u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut RawMp4Writer;

    fn rumlx_mp4_writer_push_video_rgb24(
        writer: *mut RawMp4Writer,
        pts_idx: u64,
        rgb24: *const u8,
        rgb24_len: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;

    fn rumlx_mp4_writer_push_audio_pcm_f32(
        writer: *mut RawMp4Writer,
        samples: *const f32,
        num_frames: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;

    fn rumlx_mp4_writer_finish(
        writer: *mut RawMp4Writer,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;

    fn rumlx_mp4_writer_destroy(writer: *mut RawMp4Writer);

    fn rumlx_mp4_probe(
        path: *const c_char,
        out: *mut RawMp4ProbeInfo,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;
}

fn cstr_from_buf(buf: &[c_char]) -> String {
    // SAFETY: buffers are zero-initialized and populated with NUL-terminated C strings.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// Native macOS MP4 writer backed by `AVFoundation` (`AVAssetWriter` + `AVAssetWriterInput`),
/// using VideoToolbox hardware H.264 video encoding and AudioToolbox AAC audio encoding.
/// Zero `ffmpeg` or external subprocess dependencies.
pub struct AvMp4Writer {
    raw: *mut RawMp4Writer,
    width: u32,
    height: u32,
    channels: u32,
    finished: bool,
}

// SAFETY: `AvMp4Writer` is exclusively owned (`&mut self` for all writes) and may be moved
// across threads cleanly.
unsafe impl Send for AvMp4Writer {}

impl Drop for AvMp4Writer {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if !self.raw.is_null() {
            // SAFETY: owned pointer created by `rumlx_mp4_writer_create`.
            unsafe { rumlx_mp4_writer_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

impl AvMp4Writer {
    /// Creates an MP4 writer at `path`.
    /// Pass `sample_rate = 0` or `channels = 0` to write a video-only MP4; otherwise encodes
    /// synchronized H.264 video + AAC audio.
    pub fn new(
        path: impl AsRef<Path>,
        width: u32,
        height: u32,
        fps: f64,
        sample_rate: u32,
        channels: u32,
    ) -> Result<Self, MetalError> {
        #[cfg(target_os = "macos")]
        {
            let path_str = path.as_ref().to_str().ok_or_else(|| {
                MetalError::Media(format!("non-UTF-8 output path: {}", path.as_ref().display()))
            })?;
            let c_path = CString::new(path_str)
                .map_err(|_| MetalError::Media("output path contains NUL byte".to_string()))?;
            let mut err = [0 as c_char; 512];
            // SAFETY: valid C string and error buffer.
            let raw = unsafe {
                rumlx_mp4_writer_create(
                    c_path.as_ptr(),
                    width,
                    height,
                    fps,
                    sample_rate,
                    channels,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if raw.is_null() {
                return Err(MetalError::Media(cstr_from_buf(&err)));
            }
            Ok(Self {
                raw,
                width,
                height,
                channels,
                finished: false,
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (path, width, height, fps, sample_rate, channels);
            Err(MetalError::Media(
                "AVAssetWriter is only available on macOS".to_string(),
            ))
        }
    }

    /// Appends one tightly-packed RGB24 video frame (`rgb.len() == width * height * 3`) at frame
    /// index `pts_idx`.
    pub fn push_video_frame_rgb24(&mut self, pts_idx: u64, rgb: &[u8]) -> Result<(), MetalError> {
        if self.finished {
            return Err(MetalError::Media(
                "cannot push video frame after finish()".to_string(),
            ));
        }
        let expected = (self.width as usize) * (self.height as usize) * 3;
        if rgb.len() != expected {
            return Err(MetalError::Media(format!(
                "RGB24 frame len {} != expected {} ({}x{}x3)",
                rgb.len(),
                expected,
                self.width,
                self.height
            )));
        }
        #[cfg(target_os = "macos")]
        {
            let mut err = [0 as c_char; 512];
            // SAFETY: valid writer and byte slice for duration of call.
            let ok = unsafe {
                rumlx_mp4_writer_push_video_rgb24(
                    self.raw,
                    pts_idx,
                    rgb.as_ptr(),
                    rgb.len(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if ok == 0 {
                return Err(MetalError::Media(cstr_from_buf(&err)));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (pts_idx, rgb);
            Err(MetalError::Media("macOS only".to_string()))
        }
    }

    /// Appends interleaved 32-bit float PCM samples (`samples.len()` must be a multiple of `channels`).
    pub fn push_audio_pcm_f32(&mut self, samples: &[f32]) -> Result<(), MetalError> {
        if self.finished {
            return Err(MetalError::Media(
                "cannot push audio samples after finish()".to_string(),
            ));
        }
        if samples.is_empty() {
            return Ok(());
        }
        if self.channels == 0 {
            return Err(MetalError::Media(
                "AvMp4Writer was initialized without an audio track".to_string(),
            ));
        }
        let ch = self.channels as usize;
        if !samples.len().is_multiple_of(ch) {
            return Err(MetalError::Media(format!(
                "interleaved PCM sample count {} is not divisible by channels {ch}",
                samples.len()
            )));
        }
        let num_frames = samples.len() / ch;
        #[cfg(target_os = "macos")]
        {
            let mut err = [0 as c_char; 512];
            // SAFETY: valid writer and sample slice for duration of call.
            let ok = unsafe {
                rumlx_mp4_writer_push_audio_pcm_f32(
                    self.raw,
                    samples.as_ptr(),
                    num_frames,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if ok == 0 {
                return Err(MetalError::Media(cstr_from_buf(&err)));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = num_frames;
            Err(MetalError::Media("macOS only".to_string()))
        }
    }

    /// Finalizes video and audio tracks and flushes the MP4 `moov` atom to disk.
    pub fn finish(mut self) -> Result<(), MetalError> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        #[cfg(target_os = "macos")]
        {
            let mut err = [0 as c_char; 512];
            // SAFETY: valid writer handle.
            let ok = unsafe { rumlx_mp4_writer_finish(self.raw, err.as_mut_ptr(), err.len()) };
            if ok == 0 {
                return Err(MetalError::Media(cstr_from_buf(&err)));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(MetalError::Media("macOS only".to_string()))
        }
    }
}

/// Probes an MP4 file's tracks and codecs using native macOS `AVFoundation` (`AVURLAsset`).
pub fn probe_mp4(path: impl AsRef<Path>) -> Result<Mp4ProbeInfo, MetalError> {
    #[cfg(target_os = "macos")]
    {
        let path_str = path.as_ref().to_str().ok_or_else(|| {
            MetalError::Media(format!("non-UTF-8 path: {}", path.as_ref().display()))
        })?;
        let c_path = CString::new(path_str)
            .map_err(|_| MetalError::Media("path contains NUL byte".to_string()))?;
        let mut raw = RawMp4ProbeInfo::default();
        let mut err = [0 as c_char; 512];
        // SAFETY: valid pointers.
        let ok = unsafe { rumlx_mp4_probe(c_path.as_ptr(), &mut raw, err.as_mut_ptr(), err.len()) };
        if ok == 0 {
            return Err(MetalError::Media(cstr_from_buf(&err)));
        }
        Ok(Mp4ProbeInfo {
            has_video: raw.has_video != 0,
            has_audio: raw.has_audio != 0,
            video_codec: cstr_from_buf(&raw.video_codec),
            audio_codec: cstr_from_buf(&raw.audio_codec),
            width: raw.width,
            height: raw.height,
            duration_seconds: raw.duration_seconds,
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = path;
        Err(MetalError::Media(
            "AVFoundation probe is only available on macOS".to_string(),
        ))
    }
}
