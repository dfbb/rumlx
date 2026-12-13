//! Pure-Rust WAV PCM16 and HTTP chunked streaming WAV/PCM16 encoders.

/// Canonical 44-byte PCM16 RIFF/WAVE header builder for streaming TTS responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WavStreamHeader;

impl WavStreamHeader {
    /// Build a 44-byte RIFF/WAVE PCM16 header for unknown-length HTTP chunked streaming.
    ///
    /// Uses `0xFFFF_FFFF` (`u32::MAX`) for both RIFF chunk size and `data` subchunk size
    /// to signal indeterminate/streaming PCM length.
    #[allow(clippy::new_ret_no_self)]
    pub fn new(sample_rate: u32, channels: u16) -> [u8; 44] {
        build_wav_header(sample_rate, channels, u32::MAX, u32::MAX)
    }

    /// Build a 44-byte RIFF/WAVE PCM16 header with a known PCM payload size in bytes.
    pub fn with_data_bytes(sample_rate: u32, channels: u16, data_bytes: u32) -> [u8; 44] {
        let riff_size = data_bytes.saturating_add(36);
        build_wav_header(sample_rate, channels, riff_size, data_bytes)
    }
}

fn build_wav_header(
    sample_rate: u32,
    channels: u16,
    riff_chunk_size: u32,
    data_chunk_size: u32,
) -> [u8; 44] {
    let bits_per_sample: u16 = 16;
    let block_align: u16 = channels.saturating_mul(bits_per_sample / 8);
    let byte_rate: u32 = sample_rate.saturating_mul(u32::from(block_align));

    let mut hdr = [0u8; 44];
    hdr[0..4].copy_from_slice(b"RIFF");
    hdr[4..8].copy_from_slice(&riff_chunk_size.to_le_bytes());
    hdr[8..12].copy_from_slice(b"WAVE");
    hdr[12..16].copy_from_slice(b"fmt ");
    hdr[16..20].copy_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    hdr[20..22].copy_from_slice(&1u16.to_le_bytes()); // AudioFormat = 1 (PCM)
    hdr[22..24].copy_from_slice(&channels.to_le_bytes());
    hdr[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    hdr[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    hdr[32..34].copy_from_slice(&block_align.to_le_bytes());
    hdr[34..36].copy_from_slice(&bits_per_sample.to_le_bytes());
    hdr[36..40].copy_from_slice(b"data");
    hdr[40..44].copy_from_slice(&data_chunk_size.to_le_bytes());
    hdr
}

#[inline]
fn f32_to_pcm16(sample: f32) -> i16 {
    if !sample.is_finite() {
        return 0;
    }
    let clamped = sample.clamp(-1.0, 1.0);
    (clamped * 32767.0_f32).round() as i16
}

/// Convert a slice of `f32` samples (clamped to `[-1.0, 1.0]`) to little-endian signed
/// 16-bit PCM bytes, suitable for streaming directly after [`WavStreamHeader::new`].
pub fn encode_pcm16_chunk(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        out.extend_from_slice(&f32_to_pcm16(s).to_le_bytes());
    }
    out
}

/// Encode mono `f32` samples as a complete RIFF/WAVE PCM16 file in memory.
pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    encode_wav_pcm16_with_channels(samples, sample_rate, 1)
}

/// Encode interleaved `f32` samples with an explicit channel count as a complete
/// RIFF/WAVE PCM16 file in memory.
pub fn encode_wav_pcm16_with_channels(samples: &[f32], sample_rate: u32, channels: u16) -> Vec<u8> {
    let data_bytes = (samples.len().saturating_mul(2)).min(u32::MAX as usize) as u32;
    let header = WavStreamHeader::with_data_bytes(sample_rate, channels, data_bytes);
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(&header);
    for &s in samples {
        out.extend_from_slice(&f32_to_pcm16(s).to_le_bytes());
    }
    out
}
