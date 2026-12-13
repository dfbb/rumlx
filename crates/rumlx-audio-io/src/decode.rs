//! Pure-Rust multi-format audio decoding via `symphonia`.

use std::io::{self, ErrorKind, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use symphonia::core::audio::{SampleBuffer, SignalSpec};
use symphonia::core::codecs::{CODEC_TYPE_NULL, Decoder, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::{FormatOptions, FormatReader};
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::{Hint, ProbeResult};

use crate::resample::expected_resampled_len;
use crate::{AudioBuffer, AudioIoError};

/// Seekable `MediaSource` backed by a shared byte buffer (`Arc<[u8]>`), avoiding redundant
/// input copies when decoding owned `Vec<u8>` payloads or retrying probe without a format hint.
struct SharedBytesSource {
    data: Arc<[u8]>,
    pos: usize,
}

impl SharedBytesSource {
    fn new(data: Arc<[u8]>) -> Self {
        Self { data, pos: 0 }
    }
}

impl Read for SharedBytesSource {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        let avail = &self.data[self.pos..];
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        self.pos += n;
        Ok(n)
    }
}

impl Seek for SharedBytesSource {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let target: i128 = match pos {
            SeekFrom::Start(offset) => i128::from(offset),
            SeekFrom::End(delta) => (self.data.len() as i128) + i128::from(delta),
            SeekFrom::Current(delta) => (self.pos as i128) + i128::from(delta),
        };
        if target < 0 {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "invalid seek to negative position",
            ));
        }
        let next = usize::try_from(target)
            .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "seek position overflow"))?;
        self.pos = next;
        Ok(next as u64)
    }
}

impl MediaSource for SharedBytesSource {
    fn is_seekable(&self) -> bool {
        true
    }

    fn byte_len(&self) -> Option<u64> {
        Some(self.data.len() as u64)
    }
}

fn probe_shared(data: Arc<[u8]>, hint_ext: Option<&str>) -> Result<ProbeResult, SymphoniaError> {
    let source = SharedBytesSource::new(data);
    let mss = MediaSourceStream::new(Box::new(source), Default::default());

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

struct OpenedAudioTrack {
    format: Box<dyn FormatReader>,
    decoder: Box<dyn Decoder>,
    track_id: u32,
    sample_rate: u32,
    channels: u16,
}

fn open_track(data: Arc<[u8]>, hint_ext: Option<&str>) -> Result<OpenedAudioTrack, AudioIoError> {
    if data.is_empty() {
        return Err(AudioIoError::EmptyInput);
    }

    let probed = match probe_shared(Arc::clone(&data), hint_ext) {
        Ok(res) => res,
        Err(first_err) => {
            if hint_ext.is_some() {
                probe_shared(data, None)
                    .map_err(|_| AudioIoError::UnsupportedFormat(first_err.to_string()))?
            } else {
                return Err(AudioIoError::UnsupportedFormat(first_err.to_string()));
            }
        }
    };

    let format = probed.format;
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
    let sample_rate = track.codec_params.sample_rate.unwrap_or(0);
    let channels = track
        .codec_params
        .channels
        .map(|c| c.count() as u16)
        .unwrap_or(0);

    let decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| AudioIoError::UnsupportedFormat(e.to_string()))?;

    Ok(OpenedAudioTrack {
        format,
        decoder,
        track_id,
        sample_rate,
        channels,
    })
}

/// Decode encoded audio bytes (`WAV`, `MP3`, `FLAC`, `M4A`/AAC, `OGG`/Vorbis, etc.)
/// into an interleaved `f32` [`AudioBuffer`].
pub fn decode_audio_bytes(
    bytes: &[u8],
    hint_ext: Option<&str>,
) -> Result<AudioBuffer, AudioIoError> {
    let mut opened = open_track(Arc::from(bytes), hint_ext)?;

    let mut samples: Vec<f32> = Vec::new();
    let mut sample_buf: Option<(SampleBuffer<f32>, u64, SignalSpec)> = None;

    loop {
        let packet = match opened.format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(err)) if err.kind() == ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) => {
                opened.decoder.reset();
                continue;
            }
            Err(err) => return Err(AudioIoError::Decode(err.to_string())),
        };

        if packet.track_id() != opened.track_id {
            continue;
        }

        let decoded = match opened.decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(SymphoniaError::IoError(err)) if err.kind() == ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) => {
                opened.decoder.reset();
                continue;
            }
            Err(err) => return Err(AudioIoError::Decode(err.to_string())),
        };

        let spec = *decoded.spec();
        let capacity = decoded.capacity() as u64;

        if opened.sample_rate == 0 {
            opened.sample_rate = spec.rate;
        }
        if opened.channels == 0 {
            opened.channels = spec.channels.count() as u16;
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

    if opened.sample_rate == 0 {
        return Err(AudioIoError::InvalidSampleRate(opened.sample_rate));
    }
    if opened.channels == 0 {
        return Err(AudioIoError::InvalidChannels(opened.channels));
    }

    Ok(AudioBuffer {
        samples,
        sample_rate: opened.sample_rate,
        channels: opened.channels,
    })
}

fn decode_mono_bounded_impl(
    data: Arc<[u8]>,
    hint_ext: Option<&str>,
    max_raw_samples: usize,
    target_bound: Option<(u32, usize)>,
    collect_samples: bool,
) -> Result<(Vec<f32>, usize, u32), AudioIoError> {
    if let Some((target_hz, _)) = target_bound
        && target_hz == 0
    {
        return Err(AudioIoError::InvalidSampleRate(0));
    }

    let mut opened = open_track(data, hint_ext)?;
    let mut mono: Vec<f32> = Vec::new();
    let mut total_frames: usize = 0;
    let mut sample_buf: Option<(SampleBuffer<f32>, u64, SignalSpec)> = None;

    loop {
        let packet = match opened.format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(err)) if err.kind() == ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) => {
                opened.decoder.reset();
                continue;
            }
            Err(err) => return Err(AudioIoError::Decode(err.to_string())),
        };

        if packet.track_id() != opened.track_id {
            continue;
        }

        let decoded = match opened.decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(SymphoniaError::IoError(err)) if err.kind() == ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) => {
                opened.decoder.reset();
                continue;
            }
            Err(err) => return Err(AudioIoError::Decode(err.to_string())),
        };

        let spec = *decoded.spec();
        let pkt_frames = decoded.frames();
        let pkt_channels = spec.channels.count();

        if opened.sample_rate == 0 {
            opened.sample_rate = spec.rate;
        }
        if opened.channels == 0 {
            opened.channels = pkt_channels as u16;
        }
        if pkt_channels == 0 {
            return Err(AudioIoError::InvalidChannels(0));
        }

        let effective_sr = if opened.sample_rate > 0 {
            opened.sample_rate
        } else {
            spec.rate
        };

        let new_total = total_frames.saturating_add(pkt_frames);
        if new_total > max_raw_samples {
            return Err(AudioIoError::DurationLimitExceeded {
                actual_samples: new_total,
                max_samples: max_raw_samples,
                sample_rate: effective_sr,
            });
        }
        if let Some((target_hz, max_target_samples)) = target_bound {
            if effective_sr == 0 {
                return Err(AudioIoError::InvalidSampleRate(0));
            }
            let projected_target = expected_resampled_len(new_total, effective_sr, target_hz);
            if projected_target > max_target_samples {
                return Err(AudioIoError::DurationLimitExceeded {
                    actual_samples: projected_target,
                    max_samples: max_target_samples,
                    sample_rate: target_hz,
                });
            }
        }

        if collect_samples && pkt_frames > 0 {
            let capacity = decoded.capacity() as u64;
            let needs_alloc = match &sample_buf {
                None => true,
                Some((_, prev_cap, prev_spec)) => capacity > *prev_cap || *prev_spec != spec,
            };
            if needs_alloc {
                sample_buf = Some((SampleBuffer::<f32>::new(capacity, spec), capacity, spec));
            }

            if let Some((buf, _, _)) = sample_buf.as_mut() {
                buf.copy_interleaved_ref(decoded);
                let interleaved = buf.samples();
                if pkt_channels == 1 {
                    mono.extend_from_slice(interleaved);
                } else {
                    let inv_channels = 1.0_f32 / (pkt_channels as f32);
                    mono.reserve(pkt_frames);
                    for frame in interleaved.chunks_exact(pkt_channels) {
                        let sum: f32 = frame.iter().copied().sum();
                        mono.push(sum * inv_channels);
                    }
                }
            }
        }

        total_frames = new_total;
    }

    if opened.sample_rate == 0 {
        return Err(AudioIoError::InvalidSampleRate(opened.sample_rate));
    }
    if opened.channels == 0 {
        return Err(AudioIoError::InvalidChannels(opened.channels));
    }

    Ok((mono, total_frames, opened.sample_rate))
}

/// Decode encoded audio bytes directly to mono `f32` samples with a strict sample-count bound.
///
/// Each `symphonia` packet is mixed down to mono in-place (avoiding multi-channel + mono
/// duplicate allocations), and decoding aborts immediately with
/// [`AudioIoError::DurationLimitExceeded`] as soon as total mono frames would exceed
/// `max_mono_samples`.
pub fn decode_audio_bytes_mono_bounded(
    bytes: &[u8],
    hint_ext: Option<&str>,
    max_mono_samples: usize,
) -> Result<(Vec<f32>, u32), AudioIoError> {
    let (mono, _, sample_rate) =
        decode_mono_bounded_impl(Arc::from(bytes), hint_ext, max_mono_samples, None, true)?;
    Ok((mono, sample_rate))
}

/// Decode encoded audio bytes directly to mono `f32` samples while enforcing both a raw decoded
/// sample cap (`max_raw_samples`) and a projected resampled sample cap (`max_target_samples` at
/// `target_hz`).
pub fn decode_audio_bytes_mono_bounded_for_target(
    bytes: &[u8],
    hint_ext: Option<&str>,
    target_hz: u32,
    max_target_samples: usize,
    max_raw_samples: usize,
) -> Result<(Vec<f32>, u32), AudioIoError> {
    let (mono, _, sample_rate) = decode_mono_bounded_impl(
        Arc::from(bytes),
        hint_ext,
        max_raw_samples,
        Some((target_hz, max_target_samples)),
        true,
    )?;
    Ok((mono, sample_rate))
}

/// Owned-buffer counterpart of [`decode_audio_bytes_mono_bounded_for_target`] that consumes
/// `bytes: Vec<u8>` without copying the encoded input buffer.
pub fn decode_audio_vec_mono_bounded_for_target(
    bytes: Vec<u8>,
    hint_ext: Option<&str>,
    target_hz: u32,
    max_target_samples: usize,
    max_raw_samples: usize,
) -> Result<(Vec<f32>, u32), AudioIoError> {
    let (mono, _, sample_rate) = decode_mono_bounded_impl(
        Arc::from(bytes),
        hint_ext,
        max_raw_samples,
        Some((target_hz, max_target_samples)),
        true,
    )?;
    Ok((mono, sample_rate))
}

/// Validate and count an encoded audio stream's projected mono samples at `target_hz` without
/// allocating a full sample accumulation buffer.
///
/// Returns `(projected_target_samples, source_sample_rate)` or immediately fails with
/// [`AudioIoError::DurationLimitExceeded`] if either `max_raw_samples` or `max_target_samples`
/// is exceeded.
pub fn probe_audio_mono_sample_count_bounded(
    bytes: &[u8],
    hint_ext: Option<&str>,
    target_hz: u32,
    max_target_samples: usize,
    max_raw_samples: usize,
) -> Result<(usize, u32), AudioIoError> {
    let (_, raw_frames, sample_rate) = decode_mono_bounded_impl(
        Arc::from(bytes),
        hint_ext,
        max_raw_samples,
        Some((target_hz, max_target_samples)),
        false,
    )?;
    let projected = expected_resampled_len(raw_frames, sample_rate, target_hz);
    Ok((projected, sample_rate))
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
