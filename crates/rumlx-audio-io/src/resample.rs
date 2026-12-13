//! High-quality mono sample-rate conversion via `rubato`.
//!
//! Uses a zero-allocation `process_into_buffer` streaming loop with reusable input/output
//! buffers and streaming delay compensation:
//! - Rational 7-smooth sample-rate pairs (e.g., `48k->16k`, `44.1k->16k`, `24k->16k`,
//!   `32k->16k`, `16k->44.1k`, `24k->44.1k`, `48k->44.1k`) take the high-throughput
//!   `rubato::FftFixedInOut` overlap-add FFT fast path with Blackman-Harris² anti-aliasing.
//! - Arbitrary non-smooth or extreme ratios automatically fall back to windowed-sinc
//!   `rubato::SincFixedIn` with the same zero-allocation `process_into_buffer` streaming path.

use std::cell::RefCell;
use std::fmt;

use rubato::{
    FftFixedInOut, Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};

use crate::AudioIoError;

const SINC_CHUNK_SIZE: usize = 1024;
const FFT_MIN_SIDE: usize = 256;
const FFT_MAX_SIDE: usize = 4096;
const MAX_CACHED_RESAMPLERS: usize = 8;

/// Underlying resampling algorithm selected for a sample-rate pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResamplerKind {
    /// Pass-through (`from_hz == to_hz`).
    Identity,
    /// Synchronous overlap-add FFT resampler (`rubato::FftFixedInOut`) for rational 7-smooth ratios.
    FftRational,
    /// Asynchronous Blackman-Harris² windowed-sinc resampler (`rubato::SincFixedIn`) for arbitrary ratios.
    Sinc,
}

#[inline]
fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
fn is_seven_smooth(mut n: usize) -> bool {
    if n == 0 {
        return false;
    }
    for p in [2usize, 3, 5, 7] {
        while n.is_multiple_of(p) {
            n /= p;
        }
    }
    n == 1
}

/// Choose an exact even-multiple input chunk size for `FftFixedInOut` when `(from_hz, to_hz)`
/// forms a 7-smooth rational ratio with bounded FFT dimensions and anti-aliasing length
/// `>= FFT_MIN_SIDE` (yielding Blackman-Harris² cutoff `>= 0.947` and exact integer delay
/// `fft_out / 2` with zero half-sample phase shift).
fn rational_fft_chunk_in(from_hz: u32, to_hz: u32) -> Option<usize> {
    if from_hz == 0 || to_hz == 0 || from_hz == to_hz {
        return None;
    }

    let g = gcd_u32(from_hz, to_hz);
    let step_in = (from_hz / g) as usize;
    let step_out = (to_hz / g) as usize;

    if !is_seven_smooth(step_in) || !is_seven_smooth(step_out) {
        return None;
    }

    // Power-of-two even multiplier guarantees both `fft_in` and `fft_out` are even,
    // making `output_delay() = fft_out / 2` exact without half-sample phase shift.
    let mut fft_chunks = 2usize;
    loop {
        let fft_in = fft_chunks.checked_mul(step_in)?;
        let fft_out = fft_chunks.checked_mul(step_out)?;
        if fft_in.max(fft_out) > FFT_MAX_SIDE {
            return None;
        }
        if fft_in.min(fft_out) >= FFT_MIN_SIDE {
            return Some(fft_in);
        }
        fft_chunks = fft_chunks.checked_mul(2)?;
    }
}

/// Returns `true` if `(from_hz, to_hz)` uses the synchronous `FftFixedInOut` rational fast path.
pub fn is_rational_fft_fast_path(from_hz: u32, to_hz: u32) -> bool {
    rational_fft_chunk_in(from_hz, to_hz).is_some()
}

enum ResamplerBackend {
    Identity,
    Fft(Box<FftFixedInOut<f32>>),
    Sinc(Box<SincFixedIn<f32>>),
}

/// Reusable mono audio resampler holding pre-allocated input/output scratch buffers for
/// zero-allocation `process_into_buffer` streaming.
pub struct MonoResampler {
    from_hz: u32,
    to_hz: u32,
    backend: ResamplerBackend,
    in_buf: Vec<f32>,
    out_buf: Vec<f32>,
}

impl fmt::Debug for MonoResampler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MonoResampler")
            .field("from_hz", &self.from_hz)
            .field("to_hz", &self.to_hz)
            .field("kind", &self.kind())
            .field("in_buf_len", &self.in_buf.len())
            .field("out_buf_len", &self.out_buf.len())
            .finish()
    }
}

impl MonoResampler {
    /// Create a new reusable mono resampler from `from_hz` to `to_hz`.
    ///
    /// Automatically chooses [`ResamplerKind::Identity`] when `from_hz == to_hz`,
    /// [`ResamplerKind::FftRational`] (`rubato::FftFixedInOut`) for 7-smooth rational
    /// sample-rate ratios, and [`ResamplerKind::Sinc`] (`rubato::SincFixedIn`) otherwise.
    pub fn new(from_hz: u32, to_hz: u32) -> Result<Self, AudioIoError> {
        if from_hz == 0 {
            return Err(AudioIoError::InvalidSampleRate(from_hz));
        }
        if to_hz == 0 {
            return Err(AudioIoError::InvalidSampleRate(to_hz));
        }
        if from_hz == to_hz {
            return Ok(Self {
                from_hz,
                to_hz,
                backend: ResamplerBackend::Identity,
                in_buf: Vec::new(),
                out_buf: Vec::new(),
            });
        }

        if let Some(chunk_in) = rational_fft_chunk_in(from_hz, to_hz) {
            let resampler = FftFixedInOut::<f32>::new(from_hz as usize, to_hz as usize, chunk_in, 1)
                .map_err(|e| AudioIoError::Resample(e.to_string()))?;
            let in_len = resampler.input_frames_max();
            let out_len = resampler.output_frames_max();
            return Ok(Self {
                from_hz,
                to_hz,
                backend: ResamplerBackend::Fft(Box::new(resampler)),
                in_buf: vec![0.0_f32; in_len],
                out_buf: vec![0.0_f32; out_len],
            });
        }

        Self::new_sinc(from_hz, to_hz)
    }

    /// Create a reusable mono resampler explicitly backed by Blackman-Harris² windowed-sinc
    /// interpolation (`rubato::SincFixedIn`), using zero-allocation `process_into_buffer`.
    pub fn new_sinc(from_hz: u32, to_hz: u32) -> Result<Self, AudioIoError> {
        if from_hz == 0 {
            return Err(AudioIoError::InvalidSampleRate(from_hz));
        }
        if to_hz == 0 {
            return Err(AudioIoError::InvalidSampleRate(to_hz));
        }
        if from_hz == to_hz {
            return Ok(Self {
                from_hz,
                to_hz,
                backend: ResamplerBackend::Identity,
                in_buf: Vec::new(),
                out_buf: Vec::new(),
            });
        }

        let ratio = f64::from(to_hz) / f64::from(from_hz);
        let params = SincInterpolationParameters {
            sinc_len: 256,
            f_cutoff: 0.95,
            interpolation: SincInterpolationType::Cubic,
            oversampling_factor: 128,
            window: WindowFunction::BlackmanHarris2,
        };

        let resampler = SincFixedIn::<f32>::new(ratio, 1.0, params, SINC_CHUNK_SIZE, 1)
            .map_err(|e| AudioIoError::Resample(e.to_string()))?;
        let in_len = resampler.input_frames_max();
        let out_len = resampler.output_frames_max();

        Ok(Self {
            from_hz,
            to_hz,
            backend: ResamplerBackend::Sinc(Box::new(resampler)),
            in_buf: vec![0.0_f32; in_len],
            out_buf: vec![0.0_f32; out_len],
        })
    }

    /// Source sample rate in Hz.
    pub fn from_hz(&self) -> u32 {
        self.from_hz
    }

    /// Target sample rate in Hz.
    pub fn to_hz(&self) -> u32 {
        self.to_hz
    }

    /// Selected underlying resampling backend.
    pub fn kind(&self) -> ResamplerKind {
        match self.backend {
            ResamplerBackend::Identity => ResamplerKind::Identity,
            ResamplerBackend::Fft(_) => ResamplerKind::FftRational,
            ResamplerBackend::Sinc(_) => ResamplerKind::Sinc,
        }
    }

    /// Reset internal filter/overlap state while keeping all pre-allocated buffers intact.
    pub fn reset(&mut self) {
        match &mut self.backend {
            ResamplerBackend::Identity => {}
            ResamplerBackend::Fft(r) => r.reset(),
            ResamplerBackend::Sinc(r) => r.reset(),
        }
    }

    /// Resample `samples` into a newly allocated `Vec<f32>` of exact length
    /// [`expected_resampled_len`], performing zero per-chunk heap allocations.
    pub fn resample(&mut self, samples: &[f32]) -> Result<Vec<f32>, AudioIoError> {
        if samples.is_empty() {
            return Ok(Vec::new());
        }
        let expected_len = expected_resampled_len(samples.len(), self.from_hz, self.to_hz);
        let mut out = Vec::with_capacity(expected_len);
        self.resample_into(samples, &mut out)?;
        Ok(out)
    }

    /// Resample `samples` directly into a caller-provided reusable buffer `out`.
    ///
    /// Performs **zero heap allocations** once `out.capacity() >= expected_resampled_len(...)`.
    pub fn resample_into(
        &mut self,
        samples: &[f32],
        out: &mut Vec<f32>,
    ) -> Result<(), AudioIoError> {
        out.clear();
        if samples.is_empty() {
            return Ok(());
        }
        if matches!(self.backend, ResamplerBackend::Identity) {
            out.extend_from_slice(samples);
            return Ok(());
        }

        let expected_len = expected_resampled_len(samples.len(), self.from_hz, self.to_hz);
        match &mut self.backend {
            ResamplerBackend::Identity => unreachable!(),
            ResamplerBackend::Fft(resampler) => {
                // `FftFixedInOut` emits `fft_size_out / 2` leading ramp-up samples matching
                // `output_delay()` exactly (0-sample phase error).
                let delay = resampler.output_delay();
                process_stream_into(
                    resampler.as_mut(),
                    &mut self.in_buf,
                    &mut self.out_buf,
                    samples,
                    expected_len,
                    delay,
                    out,
                )
            }
            ResamplerBackend::Sinc(resampler) => {
                // `SincFixedIn` initializes `last_index = -(sinc_len / 2)` so frame 0 is already
                // centered at the start of the input waveform (0 leading silent frames; trailing
                // buffered frames are flushed via the zero-padding loop).
                process_stream_into(
                    resampler.as_mut(),
                    &mut self.in_buf,
                    &mut self.out_buf,
                    samples,
                    expected_len,
                    0,
                    out,
                )
            }
        }
    }
}

#[inline]
fn append_trimmed_chunk(
    out: &mut Vec<f32>,
    produced: &mut usize,
    delay: usize,
    expected_len: usize,
    chunk: &[f32],
) {
    let out_frames = chunk.len();
    if out_frames == 0 || out.len() >= expected_len {
        *produced += out_frames;
        return;
    }
    let skip = delay.saturating_sub(*produced);
    if skip < out_frames {
        let remaining = expected_len - out.len();
        let take = (out_frames - skip).min(remaining);
        out.extend_from_slice(&chunk[skip..skip + take]);
    }
    *produced += out_frames;
}

/// Zero-allocation streaming loop using `Resampler::process_into_buffer` with reusable
/// input/output buffers and on-the-fly filter-delay trimming (eliminating both per-chunk
/// `Vec<Vec<f32>>` allocations and post-resample whole-buffer `copy_within`).
fn process_stream_into<R: Resampler<f32>>(
    resampler: &mut R,
    in_buf: &mut [f32],
    out_buf: &mut [f32],
    samples: &[f32],
    expected_len: usize,
    delay: usize,
    out: &mut Vec<f32>,
) -> Result<(), AudioIoError> {
    resampler.reset();
    out.clear();
    if expected_len == 0 {
        return Ok(());
    }
    out.reserve(expected_len);

    let chunk_in = resampler.input_frames_max();
    debug_assert_eq!(in_buf.len(), chunk_in);
    debug_assert!(out_buf.len() >= resampler.output_frames_max());

    let mut produced = 0usize;

    let mut pos = 0usize;
    while pos + chunk_in <= samples.len() {
        let chunk = &samples[pos..pos + chunk_in];
        let (_, out_frames) = resampler
            .process_into_buffer(&[chunk], &mut [&mut out_buf[..]], None)
            .map_err(|e| AudioIoError::Resample(e.to_string()))?;
        append_trimmed_chunk(out, &mut produced, delay, expected_len, &out_buf[..out_frames]);
        pos += chunk_in;
    }

    if pos < samples.len() && out.len() < expected_len {
        let rem = &samples[pos..];
        in_buf[..rem.len()].copy_from_slice(rem);
        in_buf[rem.len()..].fill(0.0_f32);
        let (_, out_frames) = resampler
            .process_into_buffer(&[&in_buf[..]], &mut [&mut out_buf[..]], None)
            .map_err(|e| AudioIoError::Resample(e.to_string()))?;
        append_trimmed_chunk(out, &mut produced, delay, expected_len, &out_buf[..out_frames]);
    }

    if out.len() < expected_len {
        in_buf.fill(0.0_f32);
        while out.len() < expected_len {
            let (_, out_frames) = resampler
                .process_into_buffer(&[&in_buf[..]], &mut [&mut out_buf[..]], None)
                .map_err(|e| AudioIoError::Resample(e.to_string()))?;
            if out_frames == 0 {
                break;
            }
            append_trimmed_chunk(out, &mut produced, delay, expected_len, &out_buf[..out_frames]);
        }
    }

    if out.len() < expected_len {
        out.resize(expected_len, 0.0_f32);
    }

    Ok(())
}

thread_local! {
    /// Small per-thread MRU cache of configured [`MonoResampler`] instances so repeated
    /// calls to [`resample_mono`] reuse pre-built FFT plans/sinc tables and scratch buffers
    /// without cross-thread lock contention.
    static RESAMPLER_CACHE: RefCell<Vec<MonoResampler>> = const { RefCell::new(Vec::new()) };
}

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

/// Resample a mono `f32` waveform from `from_hz` to `to_hz` using a zero-allocation
/// streaming resampler with exact filter-delay compensation.
///
/// Rational 7-smooth sample-rate ratios across ASR and TTS workflows (e.g.,
/// `48000 -> 16000`, `44100 -> 16000`, `24000 -> 16000`, `32000 -> 16000`,
/// `24000 -> 44100`, `16000 -> 44100`, `48000 -> 44100`) run on the high-throughput
/// `rubato::FftFixedInOut` fast path; arbitrary ratios fall back to `rubato::SincFixedIn`.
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

    RESAMPLER_CACHE.with(|cell| {
        if let Ok(mut cache) = cell.try_borrow_mut() {
            if let Some(idx) = cache
                .iter()
                .position(|r| r.from_hz == from_hz && r.to_hz == to_hz)
            {
                let last = cache.len() - 1;
                if idx != last {
                    cache.swap(idx, last);
                }
                return cache[last].resample(samples);
            }

            let mut created = MonoResampler::new(from_hz, to_hz)?;
            let res = created.resample(samples);
            if cache.len() >= MAX_CACHED_RESAMPLERS {
                cache.remove(0);
            }
            cache.push(created);
            res
        } else {
            let mut resampler = MonoResampler::new(from_hz, to_hz)?;
            resampler.resample(samples)
        }
    })
}
