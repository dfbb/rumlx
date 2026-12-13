use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};

use crate::MetalError;
use crate::buffer::MetalBuffer;
use crate::device::MetalContext;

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
    color_primaries: [c_char; 64],
    transfer_function: [c_char; 64],
    ycbcr_matrix: [c_char; 64],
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
            color_primaries: [0; 64],
            transfer_function: [0; 64],
            ycbcr_matrix: [0; 64],
        }
    }
}

/// Stream metadata returned by native AVFoundation [`probe_mp4`], including BT.709 color tags.
#[derive(Debug, Clone, PartialEq)]
pub struct Mp4ProbeInfo {
    pub has_video: bool,
    pub has_audio: bool,
    pub video_codec: String,
    pub audio_codec: String,
    pub width: u32,
    pub height: u32,
    pub duration_seconds: f64,
    pub color_primaries: String,
    pub transfer_function: String,
    pub ycbcr_matrix: String,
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

    fn rumlx_mp4_writer_push_video_nv12(
        writer: *mut RawMp4Writer,
        pts_idx: u64,
        y_plane: *const u8,
        y_stride: usize,
        uv_plane: *const u8,
        uv_stride: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;

    fn rumlx_mp4_writer_push_video_metal_rgb(
        writer: *mut RawMp4Writer,
        metal_device_ptr: *mut c_void,
        mtl_buffer_ptr: *mut c_void,
        frames: u32,
        frame_idx: u32,
        planar_rgb: c_int,
        is_u8: c_int,
        pts_idx: u64,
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
/// configured with full **BT.709** color metadata, high-quality adaptive VBR VideoToolbox H.264
/// (native NV12 IOSurface pool), zero-copy Metal GPU RGB→NV12 via `CVMetalTextureCache`, and
/// 192 kbps stereo AudioToolbox AAC audio. Zero `ffmpeg` or external subprocess dependencies.
pub struct AvMp4Writer {
    raw: *mut RawMp4Writer,
    output_path: PathBuf,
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
    /// synchronized BT.709 H.264 video + 192 kbps AAC audio.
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
            let output_path = path.as_ref().to_path_buf();
            let path_str = output_path.to_str().ok_or_else(|| {
                MetalError::Media(format!("non-UTF-8 output path: {}", output_path.display()))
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
                output_path,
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

    /// Output path this writer streams directly to on disk.
    pub fn output_path(&self) -> &Path {
        &self.output_path
    }

    /// Appends one tightly-packed RGB24 video frame (`rgb.len() == width * height * 3`) at frame
    /// index `pts_idx` (converted directly to BT.709 limited-range NV12).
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

    /// Appends one BT.709 limited-range NV12 video frame directly without RGB→YUV conversion
    /// (`y_plane`: `[height, y_stride]`, `uv_plane`: `[height/2, uv_stride]` interleaved CbCr).
    pub fn push_video_frame_nv12(
        &mut self,
        pts_idx: u64,
        y_plane: &[u8],
        y_stride: usize,
        uv_plane: &[u8],
        uv_stride: usize,
    ) -> Result<(), MetalError> {
        if self.finished {
            return Err(MetalError::Media(
                "cannot push NV12 frame after finish()".to_string(),
            ));
        }
        let w = self.width as usize;
        let h = self.height as usize;
        if y_stride < w || uv_stride < w {
            return Err(MetalError::Media(format!(
                "NV12 stride too small (y_stride={y_stride}, uv_stride={uv_stride}, width={w})"
            )));
        }
        if y_plane.len() < y_stride * h || uv_plane.len() < uv_stride * (h / 2) {
            return Err(MetalError::Media(format!(
                "NV12 plane slice too small (y={}, uv={}, expected >= {} / {})",
                y_plane.len(),
                uv_plane.len(),
                y_stride * h,
                uv_stride * (h / 2)
            )));
        }
        #[cfg(target_os = "macos")]
        {
            let mut err = [0 as c_char; 512];
            // SAFETY: valid writer and slices with verified byte bounds.
            let ok = unsafe {
                rumlx_mp4_writer_push_video_nv12(
                    self.raw,
                    pts_idx,
                    y_plane.as_ptr(),
                    y_stride,
                    uv_plane.as_ptr(),
                    uv_stride,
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
            let _ = (pts_idx, y_plane, y_stride, uv_plane, uv_stride);
            Err(MetalError::Media("macOS only".to_string()))
        }
    }

    /// Zero-copy GPU Metal RGB F32 → IOSurface NV12 conversion via `CVMetalTextureCache` (P0-10).
    ///
    /// - `rgb_buf`: GPU `MetalBuffer` holding either `[3, frames, H, W]` planar F32 in `[0, 1]`
    ///   (`planar_rgb = true`, direct output of [`crate::video_temporal_crossfade_f32`]) or
    ///   `[frames, H, W, 3]` packed F32 (`planar_rgb = false`).
    /// - Eliminates all CPU RGB24 readbacks and RGB→BGRA loops!
    #[allow(clippy::too_many_arguments)]
    pub fn push_video_frame_metal_rgb_f32(
        &mut self,
        ctx: &MetalContext,
        rgb_buf: &MetalBuffer,
        frames: usize,
        frame_idx: usize,
        planar_rgb: bool,
        pts_idx: u64,
    ) -> Result<(), MetalError> {
        self.push_video_frame_metal_rgb_impl(ctx, rgb_buf, frames, frame_idx, planar_rgb, false, pts_idx)
    }

    /// Zero-copy GPU Metal packed RGB24 (`u8`, `[frames, H, W, 3]`) → IOSurface NV12 via `CVMetalTextureCache`.
    pub fn push_video_frame_metal_rgb_u8(
        &mut self,
        ctx: &MetalContext,
        rgb_u8_buf: &MetalBuffer,
        frames: usize,
        frame_idx: usize,
        pts_idx: u64,
    ) -> Result<(), MetalError> {
        self.push_video_frame_metal_rgb_impl(ctx, rgb_u8_buf, frames, frame_idx, false, true, pts_idx)
    }

    #[allow(clippy::too_many_arguments)]
    fn push_video_frame_metal_rgb_impl(
        &mut self,
        ctx: &MetalContext,
        rgb_buf: &MetalBuffer,
        frames: usize,
        frame_idx: usize,
        planar_rgb: bool,
        is_u8: bool,
        pts_idx: u64,
    ) -> Result<(), MetalError> {
        if self.finished {
            return Err(MetalError::Media(
                "cannot push Metal RGB frame after finish()".to_string(),
            ));
        }
        if frames == 0 || frame_idx >= frames {
            return Err(MetalError::InvalidShape(format!(
                "invalid Metal RGB frame_idx {frame_idx} for frames {frames}"
            )));
        }
        let elem = if is_u8 { 1 } else { std::mem::size_of::<f32>() };
        let need = frames * (self.width as usize) * (self.height as usize) * 3 * elem;
        if rgb_buf.capacity_bytes() < need {
            return Err(MetalError::Buffer(format!(
                "Metal RGB buffer too small: {} < {need} bytes",
                rgb_buf.capacity_bytes()
            )));
        }
        #[cfg(target_os = "macos")]
        {
            let mut err = [0 as c_char; 512];
            // SAFETY: valid writer, device handle, and MetalBuffer handle for duration of call.
            let ok = unsafe {
                rumlx_mp4_writer_push_video_metal_rgb(
                    self.raw,
                    ctx.raw_device_ptr(),
                    rgb_buf.raw_ptr(),
                    frames as u32,
                    frame_idx as u32,
                    c_int::from(planar_rgb),
                    c_int::from(is_u8),
                    pts_idx,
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
            let _ = (ctx, rgb_buf, frames, frame_idx, planar_rgb, is_u8, pts_idx);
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

    /// Finalizes video and audio tracks and flushes the MP4 `moov` atom directly to disk
    /// (zero extra RAM copy).
    pub fn finish(mut self) -> Result<(), MetalError> {
        self.finish_inner()
    }

    /// Finalizes the MP4 directly on disk and returns its output [`PathBuf`] without reading
    /// the entire file into RAM (P0-10 streaming direct-to-disk finish).
    pub fn finish_to_path(mut self) -> Result<PathBuf, MetalError> {
        self.finish_inner()?;
        Ok(self.output_path.clone())
    }

    /// Compatibility helper: finalizes the MP4 to disk and reads the resulting file bytes.
    pub fn finish_bytes(mut self) -> Result<Vec<u8>, MetalError> {
        self.finish_inner()?;
        Ok(std::fs::read(&self.output_path)?)
    }

    fn finish_inner(&mut self) -> Result<(), MetalError> {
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

/// Probes an MP4 file's tracks, codecs, and BT.709 color properties using native macOS `AVFoundation`.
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
            color_primaries: cstr_from_buf(&raw.color_primaries),
            transfer_function: cstr_from_buf(&raw.transfer_function),
            ycbcr_matrix: cstr_from_buf(&raw.ycbcr_matrix),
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
