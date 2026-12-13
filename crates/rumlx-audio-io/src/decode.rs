//! Pure-Rust multi-format audio decoding via `symphonia`.

use std::io::{Cursor, ErrorKind};
use std::path::Path;

use symphonia::core::audio::{SampleBuffer, SignalSpec};
use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::{Hint, ProbeResult};

use crate::{AudioBuffer, AudioIoError};

fn probe_bytes(bytes: &[u8], hint_ext: Option<&str>) -> Result<ProbeResult, SymphoniaError> {
    let cursor = Cursor::new(bytes.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = hint_ext {
        let cleaned = ext.trim().trim_start_matches('.').to_ascii_lowercase();
        if !cleaned.is_empty() {
            hint.with_extension(&cleaned);
        }
    }

    symphonia::default::get_probe().format(
        &hint,
        mss,
        &FormatOptions::default(),
        &MetadataOptions::default(),
    )
}

/// Decode encoded audio bytes (`WAV`, `MP3`, `FLAC`, `M4A`/AAC, `OGG`/Vorbis, etc.)
/// into an interleaved `f32` [`AudioBuffer`].
pub fn decode_audio_bytes(
    bytes: &[u8],
    hint_ext: Option<&str>,
) -> Result<AudioBuffer, AudioIoError> {
    if bytes.is_empty() {
        return Err(AudioIoError::EmptyInput);
    }

    let probed = match probe_bytes(bytes, hint_ext) {
        Ok(res) => res,
        Err(first_err) => {
            if hint_ext.is_some() {
                probe_bytes(bytes, None)
                    .map_err(|_| AudioIoError::UnsupportedFormat(first_err.to_string()))?
            } else {
                return Err(AudioIoError::UnsupportedFormat(first_err.to_string()));
            }
        }
    };

    let mut format = probed.format;
    let track = format
        .default_track()
        .filter(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .or_else(|| {
            format
                .tracks()
                .iter()
                .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        })
        .ok_or(AudioIoError::NoAudioTrack)?;

    let track_id = track.id;
    let mut sample_rate = track.codec_params.sample_rate.unwrap_or(0);
    let mut channels = track
        .codec_params
        .channels
        .map(|c| c.count() as u16)
        .unwrap_or(0);

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| AudioIoError::UnsupportedFormat(e.to_string()))?;

    let mut samples: Vec<f32> = Vec::new();
    let mut sample_buf: Option<(SampleBuffer<f32>, u64, SignalSpec)> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(err)) if err.kind() == ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(err) => return Err(AudioIoError::Decode(err.to_string())),
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(SymphoniaError::IoError(err)) if err.kind() == ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(err) => return Err(AudioIoError::Decode(err.to_string())),
        };

        let spec = *decoded.spec();
        let capacity = decoded.capacity() as u64;

        if sample_rate == 0 {
            sample_rate = spec.rate;
        }
        if channels == 0 {
            channels = spec.channels.count() as u16;
        }

        let needs_alloc = match &sample_buf {
            None => true,
            Some((_, prev_cap, prev_spec)) => capacity > *prev_cap || *prev_spec != spec,
        };
        if needs_alloc {
            sample_buf = Some((SampleBuffer::<f32>::new(capacity, spec), capacity, spec));
        }

        if let Some((buf, _, _)) = sample_buf.as_mut() {
            buf.copy_interleaved_ref(decoded);
            samples.extend_from_slice(buf.samples());
        }
    }

    if sample_rate == 0 {
        return Err(AudioIoError::InvalidSampleRate(sample_rate));
    }
    if channels == 0 {
        return Err(AudioIoError::InvalidChannels(channels));
    }

    Ok(AudioBuffer {
        samples,
        sample_rate,
        channels,
    })
}

/// Read an audio file from disk and decode it via [`decode_audio_bytes`].
pub fn decode_audio_file(path: impl AsRef<Path>) -> Result<AudioBuffer, AudioIoError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path)?;
    let ext = path.extension().and_then(|e| e.to_str());
    decode_audio_bytes(&bytes, ext)
}

/// Mix an interleaved [`AudioBuffer`] down to mono `f32` samples by averaging channels.
pub fn to_mono(buf: &AudioBuffer) -> Vec<f32> {
    let channels = usize::from(buf.channels);
    if channels <= 1 || buf.samples.is_empty() {
        return buf.samples.clone();
    }

    let inv_channels = 1.0_f32 / (channels as f32);
    let mut mono = Vec::with_capacity(buf.samples.len() / channels);
    for frame in buf.samples.chunks_exact(channels) {
        let sum: f32 = frame.iter().copied().sum();
        mono.push(sum * inv_channels);
    }
    mono
}
