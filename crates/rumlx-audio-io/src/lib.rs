//! Pure-Rust audio decoding, resampling, log-Mel spectrogram frontend, and WAV/PCM encoding.
//!
//! Zero `ffmpeg` and zero Python dependencies:
//! - Decoding (`WAV`, `MP3`, `FLAC`, `M4A`/AAC, `OGG`/Vorbis) via `symphonia`
//! - Arbitrary-ratio high-quality windowed-sinc resampling via `rubato`
//! - 128-bin Slaney log-Mel spectrogram frontend aligned with `cohere_asr_v2` via `rustfft`
//! - Complete WAV and chunked streaming PCM16 encoding

pub mod decode;
pub mod encode;
pub mod mel;
pub mod resample;

use thiserror::Error;

pub use decode::{decode_audio_bytes, decode_audio_file, to_mono};
pub use encode::{
    WavStreamHeader, encode_pcm16_chunk, encode_wav_pcm16, encode_wav_pcm16_with_channels,
};
pub use mel::{MelConfig, compute_log_mel_spectrogram};
pub use resample::resample_mono;

/// Errors produced by `rumlx-audio-io`.
#[derive(Debug, Error)]
pub enum AudioIoError {
    #[error("audio input is empty")]
    EmptyInput,
    #[error("unsupported audio format or codec: {0}")]
    UnsupportedFormat(String),
    #[error("failed to decode audio stream: {0}")]
    Decode(String),
    #[error("audio container has no decodable audio track")]
    NoAudioTrack,
    #[error("invalid sample rate: {0}")]
    InvalidSampleRate(u32),
    #[error("invalid channel count: {0}")]
    InvalidChannels(u16),
    #[error("resampling failed: {0}")]
    Resample(String),
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
}

/// Decoded interleaved floating-point PCM audio buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioBuffer {
    /// Interleaved `f32` PCM samples normalized to approximately `[-1.0, 1.0]`.
    pub samples: Vec<f32>,
    /// Sample rate in Hz (e.g., `16000`, `24000`, `44100`, `48000`).
    pub sample_rate: u32,
    /// Number of interleaved channels (`1` for mono, `2` for stereo, etc.).
    pub channels: u16,
}

impl AudioBuffer {
    /// Number of audio sample frames (samples per channel).
    pub fn num_frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / usize::from(self.channels)
        }
    }

    /// Audio duration in seconds.
    pub fn duration_secs(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.num_frames() as f64 / f64::from(self.sample_rate)
        }
    }

    /// Mix interleaved channels down to a single mono `f32` vector via channel mean.
    pub fn to_mono(&self) -> Vec<f32> {
        decode::to_mono(self)
    }
}

/// Convenience helper: decode audio bytes, mix to mono, and resample to `target_hz`.
pub fn decode_to_mono_resampled(
    bytes: &[u8],
    hint_ext: Option<&str>,
    target_hz: u32,
) -> Result<Vec<f32>, AudioIoError> {
    let decoded = decode_audio_bytes(bytes, hint_ext)?;
    let mono = to_mono(&decoded);
    resample_mono(&mono, decoded.sample_rate, target_hz)
}
