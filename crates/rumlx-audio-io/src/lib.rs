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

pub use decode::{
    decode_audio_bytes, decode_audio_bytes_mono_bounded,
    decode_audio_bytes_mono_bounded_for_target, decode_audio_file,
    decode_audio_vec_mono_bounded_for_target, probe_audio_mono_sample_count_bounded, to_mono,
};
pub use encode::{
    WavStreamHeader, encode_pcm16_chunk, encode_wav_pcm16, encode_wav_pcm16_with_channels,
};
pub use mel::{
    COHERE_LOG_ZERO_GUARD_VALUE, COHERE_PER_FEATURE_NORM_EPS, CohereMelExtractor, CsrMelFilterbank,
    MelConfig, MelFilterSpan, cohere_hann_window, cohere_mel_filterbank_csr,
    cohere_mel_filterbank_f32, compute_log_mel_spectrogram, generate_gaussian_dither,
    matches_cohere_spectral_layout, padded_hann_window, slaney_mel_filterbank_dense_and_csr,
    slaney_mel_filterbank_f32,
};
pub use resample::{
    MonoResampler, ResamplerKind, expected_resampled_len, into_resampled_mono,
    is_rational_fft_fast_path, resample_mono,
};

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
    #[error(
        "audio duration/sample limit exceeded: {actual_samples} mono samples exceeds max {max_samples} (at {sample_rate} Hz)"
    )]
    DurationLimitExceeded {
        actual_samples: usize,
        max_samples: usize,
        sample_rate: u32,
    },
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

/// Convenience helper: decode audio bytes directly to mono and resample to `target_hz`
/// (zero extra copy when the source rate already equals `target_hz`).
pub fn decode_to_mono_resampled(
    bytes: &[u8],
    hint_ext: Option<&str>,
    target_hz: u32,
) -> Result<Vec<f32>, AudioIoError> {
    let (mono, sample_rate) = decode_audio_bytes_mono_bounded(bytes, hint_ext, usize::MAX)?;
    into_resampled_mono(mono, sample_rate, target_hz)
}

/// Default pre-resample raw mono sample cap multiplier applied to `max_target_samples`.
///
/// Gives 48 kHz sources full headroom for 16 kHz / 44.1 kHz target duration budgets while still
/// aborting oversized or ultra-high-rate streams during `symphonia` packet decoding.
pub const DEFAULT_RAW_SAMPLE_CAP_MULTIPLIER: usize = 3;

/// Compute the bounded pre-resample raw mono sample cap for `max_target_samples`.
#[inline]
pub fn raw_sample_cap_for_target(max_target_samples: usize) -> usize {
    max_target_samples
        .saturating_mul(DEFAULT_RAW_SAMPLE_CAP_MULTIPLIER)
        .max(max_target_samples)
}

/// Decode audio bytes directly to mono while enforcing strict sample-count limits at decode time,
/// then resample to `target_hz` (zero extra copy when source rate equals `target_hz`).
///
/// Aborts decoding immediately with [`AudioIoError::DurationLimitExceeded`] if either:
/// - the decoded mono sample count exceeds `max_raw_samples`, or
/// - the projected resampled length at `target_hz` exceeds `max_target_samples`.
pub fn decode_to_mono_resampled_bounded(
    bytes: &[u8],
    hint_ext: Option<&str>,
    target_hz: u32,
    max_target_samples: usize,
    max_raw_samples: usize,
) -> Result<Vec<f32>, AudioIoError> {
    let (mono, sample_rate) = decode_audio_bytes_mono_bounded_for_target(
        bytes,
        hint_ext,
        target_hz,
        max_target_samples,
        max_raw_samples,
    )?;
    into_resampled_mono(mono, sample_rate, target_hz)
}

/// Owned-buffer counterpart of [`decode_to_mono_resampled_bounded`] using
/// [`raw_sample_cap_for_target`] headroom and releasing the encoded input buffer before resampling.
pub fn decode_vec_to_mono_resampled_bounded(
    audio_bytes: Vec<u8>,
    hint_ext: Option<&str>,
    target_sample_rate: u32,
    max_mono_samples: usize,
) -> Result<Vec<f32>, AudioIoError> {
    let max_raw_samples = raw_sample_cap_for_target(max_mono_samples);
    let (mono, sample_rate) = decode_audio_vec_mono_bounded_for_target(
        audio_bytes,
        hint_ext,
        target_sample_rate,
        max_mono_samples,
        max_raw_samples,
    )?;
    into_resampled_mono(mono, sample_rate, target_sample_rate)
}
