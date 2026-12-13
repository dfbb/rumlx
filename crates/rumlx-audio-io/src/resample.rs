//! High-quality mono sample-rate conversion via `rubato` windowed-sinc interpolation.

use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};

use crate::AudioIoError;

const CHUNK_SIZE: usize = 1024;

/// Compute the exact output sample length produced by [`resample_mono`] for a given
/// input length and sample-rate pair.
pub fn expected_resampled_len(input_len: usize, from_hz: u32, to_hz: u32) -> usize {
    if input_len == 0 || from_hz == 0 || to_hz == 0 {
        return 0;
    }
    if from_hz == to_hz {
        return input_len;
    }
    let expected = ((input_len as u128) * u128::from(to_hz) + (u128::from(from_hz) / 2))
        / u128::from(from_hz);
    (expected.min(usize::MAX as u128) as usize).max(1)
}

/// Resample an owned mono `f32` waveform from `from_hz` to `to_hz`.
///
/// When `from_hz == to_hz` (or `samples` is empty), returns the input `Vec<f32>` directly
/// without allocating or copying.
pub fn into_resampled_mono(
    samples: Vec<f32>,
    from_hz: u32,
    to_hz: u32,
) -> Result<Vec<f32>, AudioIoError> {
    if from_hz == 0 {
        return Err(AudioIoError::InvalidSampleRate(from_hz));
    }
    if to_hz == 0 {
        return Err(AudioIoError::InvalidSampleRate(to_hz));
    }
    if samples.is_empty() || from_hz == to_hz {
        return Ok(samples);
    }
    resample_mono(&samples, from_hz, to_hz)
}

/// Resample a mono `f32` waveform from `from_hz` to `to_hz` using a high-quality
/// Blackman-Harris windowed sinc resampler with exact filter-delay compensation.
///
/// Supports arbitrary rational and non-integer sample-rate ratios across ASR and TTS
/// workflows (e.g., `48000 -> 16000`, `44100 -> 16000`, `24000 -> 16000`,
/// `24000 -> 44100`, `16000 -> 44100`, `48000 -> 44100`).
pub fn resample_mono(
    samples: &[f32],
    from_hz: u32,
    to_hz: u32,
) -> Result<Vec<f32>, AudioIoError> {
    if from_hz == 0 {
        return Err(AudioIoError::InvalidSampleRate(from_hz));
    }
    if to_hz == 0 {
        return Err(AudioIoError::InvalidSampleRate(to_hz));
    }
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    if from_hz == to_hz {
        return Ok(samples.to_vec());
    }

    let ratio = f64::from(to_hz) / f64::from(from_hz);
    let expected_len = expected_resampled_len(samples.len(), from_hz, to_hz);

    let params = SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Cubic,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    };

    let mut resampler = SincFixedIn::<f32>::new(ratio, 2.0, params, CHUNK_SIZE, 1)
        .map_err(|e| AudioIoError::Resample(e.to_string()))?;

    let delay = resampler.output_delay();
    let needed = delay + expected_len;
    let mut out = Vec::with_capacity(needed + resampler.output_frames_max());

    let mut pos = 0usize;
    while pos + CHUNK_SIZE <= samples.len() {
        let chunk = &samples[pos..pos + CHUNK_SIZE];
        let waves = resampler
            .process(&[chunk], None)
            .map_err(|e| AudioIoError::Resample(e.to_string()))?;
        out.extend_from_slice(&waves[0]);
        pos += CHUNK_SIZE;
    }

    if pos < samples.len() {
        let mut tail = [0.0_f32; CHUNK_SIZE];
        let rem = &samples[pos..];
        tail[..rem.len()].copy_from_slice(rem);
        let waves = resampler
            .process(&[&tail[..]], None)
            .map_err(|e| AudioIoError::Resample(e.to_string()))?;
        out.extend_from_slice(&waves[0]);
    }

    let zeros = [0.0_f32; CHUNK_SIZE];
    while out.len() < needed {
        let waves = resampler
            .process(&[&zeros[..]], None)
            .map_err(|e| AudioIoError::Resample(e.to_string()))?;
        if waves[0].is_empty() {
            break;
        }
        out.extend_from_slice(&waves[0]);
    }

    if out.len() <= delay {
        return Ok(vec![0.0_f32; expected_len]);
    }

    let end = (delay + expected_len).min(out.len());
    out.copy_within(delay..end, 0);
    out.truncate(end - delay);
    if out.len() < expected_len {
        out.resize(expected_len, 0.0_f32);
    }
    Ok(out)
}
