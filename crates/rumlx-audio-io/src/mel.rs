//! 128-bin Slaney log-Mel spectrogram frontend aligned with `cohere_asr_v2`.
//!
//! Reference alignment verified against:
//! - `/Volumes/DFBBDISK/ai/local/models/cohere-transcribe-2.0-8bit/processor_config.json`
//! - `3rd/mlx-audio/mlx_audio/stt/models/cohere_asr/audio.py` (`CohereAudioFrontend`)
//! - `3rd/mlx-audio/mlx_audio/stt/models/cohere_asr/config.py` (`PreprocessorConfig`)
//! - `3rd/mlx-audio/mlx_audio/dsp.py` (`hanning`, `stft`, `mel_filters`)

use std::cell::RefCell;
use std::f64::consts::PI;
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock, TryLockError};

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use serde::{Deserialize, Serialize};

/// Exact NeMo / `CohereAudioFrontend` log zero guard: `2^-24`.
pub const COHERE_LOG_ZERO_GUARD_VALUE: f32 = 1.0 / 16_777_216.0;

/// Exact `CohereAudioFrontend` per-feature normalization epsilon (`DITHER_EPS`).
pub const COHERE_PER_FEATURE_NORM_EPS: f64 = 1e-5;

/// Log-Mel spectrogram frontend configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MelConfig {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub n_mels: usize,
    pub fmin: f32,
    pub fmax: f32,
    pub dither: f32,
    pub preemph: f32,
}

impl MelConfig {
    /// Exact preprocessing configuration for `cohere-transcribe-2.0` (`cohere_asr_v2`).
    ///
    /// Matches `processor_config.json` (`feature_size=128`, `sampling_rate=16000`,
    /// `n_fft=512`, `win_length=400`, `hop_length=160`, `preemphasis=0.97`, `dither=1e-5`).
    pub fn cohere_asr_v2() -> Self {
        Self {
            sample_rate: 16_000,
            n_fft: 512,
            hop_length: 160,
            win_length: 400,
            n_mels: 128,
            fmin: 0.0,
            fmax: 8_000.0,
            dither: 1e-5,
            preemph: 0.97,
        }
    }
}

impl Default for MelConfig {
    fn default() -> Self {
        Self::cohere_asr_v2()
    }
}

/// Deterministic SplitMix64 PRNG for reproducible Gaussian dither without extra RNG deps.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        let mut z = self.0;
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0, 1]` suitable for Box-Muller transform.
    fn next_unit_open0(&mut self) -> f64 {
        // Use upper 53 bits for full f64 mantissa precision, strictly > 0.
        let v = (self.next_u64() >> 11) as f64 + 0.5;
        v / ((1u64 << 53) as f64)
    }

    /// Standard normal pair `(z0, z1)` via Box-Muller transform.
    #[inline]
    fn next_gaussian_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_unit_open0();
        let u2 = self.next_unit_open0();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        let (sin_t, cos_t) = theta.sin_cos();
        (r * cos_t, r * sin_t)
    }
}

/// Generate deterministic Gaussian dither samples matching [`CohereMelExtractor`]'s
/// `SplitMix64` Box-Muller sequence (which seeds with `mono.len() as u64`).
pub fn generate_gaussian_dither(len: usize, dither: f32, seed: u64) -> Vec<f32> {
    let mut out = vec![0.0_f32; len];
    if len == 0 || dither <= 0.0 {
        return out;
    }
    let mut rng = SplitMix64::new(seed);
    let dither_f64 = f64::from(dither);
    let mut i = 0usize;
    while i < len {
        let (g0, g1) = rng.next_gaussian_pair();
        out[i] = (g0 * dither_f64) as f32;
        i += 1;
        if i < len {
            out[i] = (g1 * dither_f64) as f32;
            i += 1;
        }
    }
    out
}

/// Fill `dst` (same length as `mono`) with dithered and pre-emphasized samples in a single pass,
/// preserving bit-exact arithmetic with separate dither followed by in-place pre-emphasis.
fn fill_dither_and_preemph(mono: &[f32], dither: f32, preemph: f32, dst: &mut [f32]) {
    let n = mono.len();
    debug_assert_eq!(dst.len(), n);
    if n == 0 {
        return;
    }

    let apply_preemph = preemph > 0.0 && n > 1;

    if dither > 0.0 {
        let mut rng = SplitMix64::new(n as u64);
        let dither_f64 = f64::from(dither);
        let mut i = 0usize;
        let mut prev = 0.0_f32;
        while i < n {
            let (g0, g1) = rng.next_gaussian_pair();

            let z0 = (g0 * dither_f64) as f32;
            let cur0 = mono[i] + z0;
            dst[i] = if apply_preemph && i > 0 {
                cur0 - preemph * prev
            } else {
                cur0
            };
            prev = cur0;
            i += 1;

            if i < n {
                let z1 = (g1 * dither_f64) as f32;
                let cur1 = mono[i] + z1;
                dst[i] = if apply_preemph {
                    cur1 - preemph * prev
                } else {
                    cur1
                };
                prev = cur1;
                i += 1;
            }
        }
    } else if apply_preemph {
        dst[0] = mono[0];
        let mut prev = mono[0];
        for (&sample, out) in mono.iter().skip(1).zip(dst.iter_mut().skip(1)) {
            *out = sample - preemph * prev;
            prev = sample;
        }
    } else {
        dst.copy_from_slice(mono);
    }
}

/// Build symmetric (`periodic=false`) Hann window of length `win_length`,
/// symmetrically zero-padded to `n_fft` (matching `CohereAudioFrontend._stft_window`).
pub fn padded_hann_window(win_length: usize, n_fft: usize) -> Vec<f32> {
    if n_fft == 0 {
        return Vec::new();
    }
    let win_len = if win_length == 0 {
        n_fft
    } else {
        win_length.min(n_fft)
    };

    let mut padded = vec![0.0_f32; n_fft];
    let left_pad = (n_fft - win_len) / 2;

    if win_len == 1 {
        padded[left_pad] = 1.0;
        return padded;
    }

    let denom = (win_len - 1) as f64;
    for i in 0..win_len {
        let val = 0.5 * (1.0 - (2.0 * PI * (i as f64) / denom).cos());
        padded[left_pad + i] = val as f32;
    }
    padded
}

#[inline]
fn hz_to_mel_slaney(freq: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP; // 15.0
    let logstep = 6.4_f64.ln() / 27.0;

    if freq >= MIN_LOG_HZ {
        MIN_LOG_MEL + (freq / MIN_LOG_HZ).ln() / logstep
    } else {
        freq / F_SP
    }
}

#[inline]
fn mel_to_hz_slaney(mel: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP; // 15.0
    let logstep = 6.4_f64.ln() / 27.0;

    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        mel * F_SP
    }
}

/// Compact CSR span describing a single non-zero triangular Slaney mel filter row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MelFilterSpan {
    pub start_bin: usize,
    pub weight_offset: usize,
    pub len: usize,
}

/// Borrowed compact CSR representation of a Slaney mel filterbank shared by CPU and GPU Mel frontends.
#[derive(Debug, Clone, Copy)]
pub struct CsrMelFilterbank<'a> {
    pub spans: &'a [MelFilterSpan],
    pub weights: &'a [f32],
    pub n_mels: usize,
    pub n_freqs: usize,
}

/// Build both the dense row-major `[n_mels, n_freqs]` Slaney mel filterbank matrix and a
/// compact contiguous CSR representation for fast CPU dot products.
///
/// Matches `mlx_audio.dsp.mel_filters(..., norm="slaney", mel_scale="slaney")`.
fn build_slaney_mel_filterbank_dense_and_csr(
    cfg: &MelConfig,
) -> (Vec<f32>, Vec<MelFilterSpan>, Vec<f32>) {
    if cfg.n_fft == 0 || cfg.n_mels == 0 || cfg.sample_rate == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    let n_freqs = cfg.n_fft / 2 + 1;
    let nyquist = f64::from(cfg.sample_rate / 2);
    let fmin = f64::from(cfg.fmin).max(0.0);
    let fmax = if cfg.fmax > cfg.fmin {
        f64::from(cfg.fmax)
    } else {
        nyquist
    };

    let all_freqs: Vec<f64> = if n_freqs > 1 {
        let step = nyquist / ((n_freqs - 1) as f64);
        (0..n_freqs).map(|k| (k as f64) * step).collect()
    } else {
        vec![0.0]
    };

    let m_min = hz_to_mel_slaney(fmin);
    let m_max = hz_to_mel_slaney(fmax);
    let n_pts = cfg.n_mels + 2;
    let m_step = (m_max - m_min) / ((n_pts - 1) as f64);
    let f_pts: Vec<f64> = (0..n_pts)
        .map(|i| mel_to_hz_slaney(m_min + (i as f64) * m_step))
        .collect();

    let mut dense = vec![0.0_f32; cfg.n_mels * n_freqs];
    let mut spans = Vec::with_capacity(cfg.n_mels);
    let mut csr_weights = Vec::with_capacity(n_freqs * 2);

    for m in 0..cfg.n_mels {
        let f_left = f_pts[m];
        let f_center = f_pts[m + 1];
        let f_right = f_pts[m + 2];

        let left_diff = f_center - f_left;
        let right_diff = f_right - f_center;
        let span = f_right - f_left;
        let enorm = if span > 0.0 { 2.0 / span } else { 0.0 };

        let row_base = m * n_freqs;
        let mut start_bin = n_freqs;
        let mut end_bin = 0usize;

        for (k, &freq) in all_freqs.iter().enumerate() {
            let down = if left_diff > 0.0 {
                (freq - f_left) / left_diff
            } else {
                0.0
            };
            let up = if right_diff > 0.0 {
                (f_right - freq) / right_diff
            } else {
                0.0
            };
            let w = (down.min(up).max(0.0) * enorm) as f32;
            if w > 0.0 {
                if start_bin == n_freqs {
                    start_bin = k;
                }
                end_bin = k + 1;
                dense[row_base + k] = w;
            }
        }

        if start_bin < end_bin {
            let weight_offset = csr_weights.len();
            let slice = &dense[row_base + start_bin..row_base + end_bin];
            csr_weights.extend_from_slice(slice);
            spans.push(MelFilterSpan {
                start_bin,
                weight_offset,
                len: slice.len(),
            });
        } else {
            spans.push(MelFilterSpan {
                start_bin: 0,
                weight_offset: csr_weights.len(),
                len: 0,
            });
        }
    }

    (dense, spans, csr_weights)
}

/// Build the dense row-major `[cfg.n_mels, cfg.n_fft / 2 + 1]` Slaney mel filterbank matrix
/// in `f32`, matching `mlx_audio.dsp.mel_filters(..., norm="slaney", mel_scale="slaney")`.
pub fn slaney_mel_filterbank_f32(cfg: &MelConfig) -> Vec<f32> {
    build_slaney_mel_filterbank_dense_and_csr(cfg).0
}

/// Build both the dense row-major `[cfg.n_mels, cfg.n_fft / 2 + 1]` Slaney mel filterbank
/// and its compact CSR span/weight representation in a single pass.
pub fn slaney_mel_filterbank_dense_and_csr(
    cfg: &MelConfig,
) -> (Vec<f32>, Vec<MelFilterSpan>, Vec<f32>) {
    build_slaney_mel_filterbank_dense_and_csr(cfg)
}

/// Reusable working buffers for zero-reallocation Mel spectrogram extraction.
struct MelWorkBuffers {
    pre_padded: Vec<f32>,
    fft_buf: Vec<Complex<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    power: Vec<f32>,
    bin_mean: Vec<f64>,
    bin_var: Vec<f64>,
}

impl MelWorkBuffers {
    fn new(n_fft: usize, n_freqs: usize, n_mels: usize, scratch_len: usize) -> Self {
        Self {
            pre_padded: Vec::new(),
            fft_buf: vec![Complex::new(0.0_f32, 0.0_f32); n_fft],
            fft_scratch: vec![Complex::new(0.0_f32, 0.0_f32); scratch_len],
            power: vec![0.0_f32; n_freqs],
            bin_mean: vec![0.0_f64; n_mels],
            bin_var: vec![0.0_f64; n_mels],
        }
    }

    fn empty() -> Self {
        Self {
            pre_padded: Vec::new(),
            fft_buf: Vec::new(),
            fft_scratch: Vec::new(),
            power: Vec::new(),
            bin_mean: Vec::new(),
            bin_var: Vec::new(),
        }
    }

    fn ensure_sizes(&mut self, n_fft: usize, n_freqs: usize, n_mels: usize, scratch_len: usize) {
        if self.fft_buf.len() != n_fft {
            self.fft_buf.resize(n_fft, Complex::new(0.0_f32, 0.0_f32));
        }
        if self.fft_scratch.len() != scratch_len {
            self.fft_scratch
                .resize(scratch_len, Complex::new(0.0_f32, 0.0_f32));
        }
        if self.power.len() != n_freqs {
            self.power.resize(n_freqs, 0.0_f32);
        }
        if self.bin_mean.len() != n_mels {
            self.bin_mean.resize(n_mels, 0.0_f64);
        }
        if self.bin_var.len() != n_mels {
            self.bin_var.resize(n_mels, 0.0_f64);
        }
    }
}

thread_local! {
    static FALLBACK_MEL_WORK: RefCell<MelWorkBuffers> = RefCell::new(MelWorkBuffers::empty());
}

static DEFAULT_COHERE_EXTRACTOR: OnceLock<CohereMelExtractor> = OnceLock::new();

#[inline]
fn matches_spectral_layout(a: &MelConfig, b: &MelConfig) -> bool {
    a.sample_rate == b.sample_rate
        && a.n_fft == b.n_fft
        && a.win_length == b.win_length
        && a.n_mels == b.n_mels
        && a.fmin == b.fmin
        && a.fmax == b.fmax
}

/// Reusable log-Mel spectrogram frontend caching the padded Hann window, Slaney mel
/// filterbank (both dense `[n_mels, n_freqs]` and compact CSR), pre-planned `rustfft`
/// forward FFT (`Arc<dyn Fft<f32>>`), and working scratch buffers.
///
/// Eliminates per-chunk window construction, 128-row filterbank allocation, and
/// `FftPlanner::plan_fft_forward` overhead across multi-chunk ASR transcription.
pub struct CohereMelExtractor {
    config: MelConfig,
    window: Vec<f32>,
    win_left_pad: usize,
    active_win_len: usize,
    filterbank_dense: Vec<f32>,
    filterbank_spans: Vec<MelFilterSpan>,
    filterbank_weights: Vec<f32>,
    n_freqs: usize,
    fft: Arc<dyn Fft<f32>>,
    fft_scratch_len: usize,
    work: Mutex<MelWorkBuffers>,
}

impl fmt::Debug for CohereMelExtractor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CohereMelExtractor")
            .field("config", &self.config)
            .field("n_freqs", &self.n_freqs)
            .field("win_left_pad", &self.win_left_pad)
            .field("active_win_len", &self.active_win_len)
            .field("fft_len", &self.fft.len())
            .finish()
    }
}

impl CohereMelExtractor {
    /// Construct a new cached extractor for `config`.
    pub fn new(config: MelConfig) -> Self {
        let n_fft = config.n_fft;
        let n_freqs = if n_fft > 0 { n_fft / 2 + 1 } else { 0 };
        let active_win_len = if n_fft == 0 {
            0
        } else if config.win_length == 0 {
            n_fft
        } else {
            config.win_length.min(n_fft)
        };
        let win_left_pad = if n_fft >= active_win_len {
            (n_fft - active_win_len) / 2
        } else {
            0
        };

        let window = padded_hann_window(config.win_length, n_fft);
        let (filterbank_dense, filterbank_spans, filterbank_weights) =
            build_slaney_mel_filterbank_dense_and_csr(&config);

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n_fft.max(1));
        let fft_scratch_len = fft.get_inplace_scratch_len();
        let work = Mutex::new(MelWorkBuffers::new(
            n_fft,
            n_freqs,
            config.n_mels,
            fft_scratch_len,
        ));

        Self {
            config,
            window,
            win_left_pad,
            active_win_len,
            filterbank_dense,
            filterbank_spans,
            filterbank_weights,
            n_freqs,
            fft,
            fft_scratch_len,
            work,
        }
    }

    /// Construct a new cached extractor with [`MelConfig::cohere_asr_v2`].
    pub fn cohere_asr_v2() -> Self {
        Self::new(MelConfig::cohere_asr_v2())
    }

    /// Access the process-wide `OnceLock`-cached default `cohere_asr_v2` extractor.
    pub fn global_default() -> &'static Self {
        DEFAULT_COHERE_EXTRACTOR.get_or_init(Self::cohere_asr_v2)
    }

    /// Return the underlying [`MelConfig`].
    pub fn config(&self) -> &MelConfig {
        &self.config
    }

    /// Cached symmetrically zero-padded Hann window of length `n_fft` (512 for `cohere_asr_v2`).
    pub fn hann_window(&self) -> &[f32] {
        &self.window
    }

    /// Cached dense row-major `[n_mels, n_freqs]` Slaney mel filterbank (`[128, 257]` for
    /// `cohere_asr_v2`), directly usable for GPU `ops::fft_rfft` + `matmul` Mel frontends.
    pub fn mel_filterbank_f32(&self) -> &[f32] {
        &self.filterbank_dense
    }

    /// Cached compact CSR Slaney mel filterbank spans and weights shared with GPU Metal kernels.
    pub fn mel_filterbank_csr(&self) -> CsrMelFilterbank<'_> {
        CsrMelFilterbank {
            spans: &self.filterbank_spans,
            weights: &self.filterbank_weights,
            n_mels: self.config.n_mels,
            n_freqs: self.n_freqs,
        }
    }

    /// Number of one-sided FFT frequency bins (`n_fft / 2 + 1`).
    pub fn n_freqs(&self) -> usize {
        self.n_freqs
    }

    /// Pre-planned forward FFT instance (`Arc<dyn Fft<f32>>`).
    pub fn fft(&self) -> &Arc<dyn Fft<f32>> {
        &self.fft
    }

    /// Extract per-feature normalized log-Mel spectrogram using shared (`&self`) access.
    ///
    /// Reuses internal working buffers without reallocating when uncontended, and falls back
    /// to reusable thread-local working buffers when called concurrently across threads.
    pub fn extract(&self, mono: &[f32]) -> (Vec<f32>, usize, usize) {
        let mut out = Vec::new();
        let (frames, n_mels) = self.extract_with_params_shared(
            mono,
            self.config.hop_length,
            self.config.dither,
            self.config.preemph,
            &mut out,
        );
        (out, frames, n_mels)
    }

    /// Extract per-feature normalized log-Mel spectrogram using lock-free `&mut self` access.
    pub fn extract_mut(&mut self, mono: &[f32]) -> (Vec<f32>, usize, usize) {
        let mut out = Vec::new();
        let (frames, n_mels) = self.extract_into(mono, &mut out);
        (out, frames, n_mels)
    }

    /// Extract per-feature normalized log-Mel spectrogram directly into a caller-supplied
    /// reusable output buffer `out`, achieving zero heap allocations on steady-state chunks.
    ///
    /// Returns `(frames, n_mels)` with `out.len() == frames * n_mels` stored in row-major
    /// `[frames, n_mels]` order.
    pub fn extract_into(&mut self, mono: &[f32], out: &mut Vec<f32>) -> (usize, usize) {
        let hop_length = self.config.hop_length;
        let dither = self.config.dither;
        let preemph = self.config.preemph;
        let work = self.work.get_mut().unwrap_or_else(|e| e.into_inner());
        Self::extract_core(
            &self.config,
            &self.window,
            self.win_left_pad,
            self.active_win_len,
            &self.filterbank_spans,
            &self.filterbank_weights,
            self.n_freqs,
            &self.fft,
            self.fft_scratch_len,
            mono,
            hop_length,
            dither,
            preemph,
            work,
            out,
        )
    }

    fn extract_with_params_shared(
        &self,
        mono: &[f32],
        hop_length: usize,
        dither: f32,
        preemph: f32,
        out: &mut Vec<f32>,
    ) -> (usize, usize) {
        match self.work.try_lock() {
            Ok(mut guard) => Self::extract_core(
                &self.config,
                &self.window,
                self.win_left_pad,
                self.active_win_len,
                &self.filterbank_spans,
                &self.filterbank_weights,
                self.n_freqs,
                &self.fft,
                self.fft_scratch_len,
                mono,
                hop_length,
                dither,
                preemph,
                &mut guard,
                out,
            ),
            Err(TryLockError::Poisoned(poisoned)) => {
                let mut guard = poisoned.into_inner();
                Self::extract_core(
                    &self.config,
                    &self.window,
                    self.win_left_pad,
                    self.active_win_len,
                    &self.filterbank_spans,
                    &self.filterbank_weights,
                    self.n_freqs,
                    &self.fft,
                    self.fft_scratch_len,
                    mono,
                    hop_length,
                    dither,
                    preemph,
                    &mut guard,
                    out,
                )
            }
            Err(TryLockError::WouldBlock) => FALLBACK_MEL_WORK.with(|cell| {
                if let Ok(mut local) = cell.try_borrow_mut() {
                    Self::extract_core(
                        &self.config,
                        &self.window,
                        self.win_left_pad,
                        self.active_win_len,
                        &self.filterbank_spans,
                        &self.filterbank_weights,
                        self.n_freqs,
                        &self.fft,
                        self.fft_scratch_len,
                        mono,
                        hop_length,
                        dither,
                        preemph,
                        &mut local,
                        out,
                    )
                } else {
                    let mut local = MelWorkBuffers::new(
                        self.config.n_fft,
                        self.n_freqs,
                        self.config.n_mels,
                        self.fft_scratch_len,
                    );
                    Self::extract_core(
                        &self.config,
                        &self.window,
                        self.win_left_pad,
                        self.active_win_len,
                        &self.filterbank_spans,
                        &self.filterbank_weights,
                        self.n_freqs,
                        &self.fft,
                        self.fft_scratch_len,
                        mono,
                        hop_length,
                        dither,
                        preemph,
                        &mut local,
                        out,
                    )
                }
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_core(
        cfg: &MelConfig,
        window: &[f32],
        win_left_pad: usize,
        active_win_len: usize,
        filterbank_spans: &[MelFilterSpan],
        filterbank_weights: &[f32],
        n_freqs: usize,
        fft: &Arc<dyn Fft<f32>>,
        fft_scratch_len: usize,
        mono: &[f32],
        hop_length: usize,
        dither: f32,
        preemph: f32,
        work: &mut MelWorkBuffers,
        out: &mut Vec<f32>,
    ) -> (usize, usize) {
        out.clear();
        if mono.is_empty()
            || cfg.n_fft == 0
            || hop_length == 0
            || cfg.n_mels == 0
            || cfg.sample_rate == 0
        {
            return (0, cfg.n_mels);
        }

        let seq_len = mono.len() / hop_length;
        if seq_len == 0 {
            return (0, cfg.n_mels);
        }

        let n_fft = cfg.n_fft;
        let n_mels = cfg.n_mels;
        let pad = n_fft / 2;
        let pre_len = mono.len();
        let total_padded = pad + pre_len + n_fft;

        work.ensure_sizes(n_fft, n_freqs, n_mels, fft_scratch_len);
        work.pre_padded.resize(total_padded, 0.0_f32);
        work.pre_padded[..pad].fill(0.0_f32);
        work.pre_padded[pad + pre_len..total_padded].fill(0.0_f32);
        fill_dither_and_preemph(
            mono,
            dither,
            preemph,
            &mut work.pre_padded[pad..pad + pre_len],
        );

        let mel_len = n_mels * seq_len;
        out.resize(mel_len, 0.0_f32);
        work.bin_mean.fill(0.0_f64);
        work.bin_var.fill(0.0_f64);

        let active_end = win_left_pad + active_win_len;
        let active_win = &window[win_left_pad..active_end];
        let zero_c = Complex::new(0.0_f32, 0.0_f32);

        for (t, frame_out) in out.chunks_exact_mut(n_mels).enumerate() {
            let frame_start = t * hop_length;
            work.fft_buf[..win_left_pad].fill(zero_c);
            work.fft_buf[active_end..n_fft].fill(zero_c);

            let frame_slice =
                &work.pre_padded[frame_start + win_left_pad..frame_start + active_end];
            for ((&sample, &win_w), slot) in frame_slice
                .iter()
                .zip(active_win.iter())
                .zip(work.fft_buf[win_left_pad..active_end].iter_mut())
            {
                *slot = Complex::new(sample * win_w, 0.0_f32);
            }

            fft.process_with_scratch(&mut work.fft_buf, &mut work.fft_scratch);

            for (p, c) in work.power.iter_mut().zip(work.fft_buf.iter().take(n_freqs)) {
                *p = c.re * c.re + c.im * c.im;
            }

            for ((span, dst), sum_slot) in filterbank_spans
                .iter()
                .zip(frame_out.iter_mut())
                .zip(work.bin_mean.iter_mut())
            {
                let weights = &filterbank_weights[span.weight_offset..span.weight_offset + span.len];
                let power_slice = &work.power[span.start_bin..span.start_bin + span.len];
                let mut acc = 0.0_f32;
                for (&w, &p) in weights.iter().zip(power_slice.iter()) {
                    acc += w * p;
                }
                let log_val = (acc + COHERE_LOG_ZERO_GUARD_VALUE).ln();
                *dst = log_val;
                *sum_slot += f64::from(log_val);
            }
        }

        // Per-feature normalization across valid frames (unbiased std with Bessel correction)
        // directly in contiguous row-major [frames, n_mels] order (eliminates transpose &
        // intermediate [n_mels, frames] buffer).
        let inv_seq_len = 1.0 / (seq_len as f64);
        for mean in work.bin_mean.iter_mut() {
            *mean *= inv_seq_len;
        }

        if seq_len > 1 {
            for frame in out.chunks_exact(n_mels) {
                for ((&v, &mean), var_acc) in frame
                    .iter()
                    .zip(work.bin_mean.iter())
                    .zip(work.bin_var.iter_mut())
                {
                    let d = f64::from(v) - mean;
                    *var_acc += d * d;
                }
            }
            let denom_count = (seq_len - 1) as f64;
            for var in work.bin_var.iter_mut() {
                *var = 1.0 / ((*var / denom_count).sqrt() + COHERE_PER_FEATURE_NORM_EPS);
            }
        } else {
            let inv_eps = 1.0 / COHERE_PER_FEATURE_NORM_EPS;
            work.bin_var.fill(inv_eps);
        }

        for frame in out.chunks_exact_mut(n_mels) {
            for ((slot, &mean), &inv_denom) in frame
                .iter_mut()
                .zip(work.bin_mean.iter())
                .zip(work.bin_var.iter())
            {
                *slot = ((f64::from(*slot) - mean) * inv_denom) as f32;
            }
        }

        (seq_len, n_mels)
    }
}

impl Default for CohereMelExtractor {
    fn default() -> Self {
        Self::cohere_asr_v2()
    }
}

/// Cached 512-point symmetrically zero-padded Hann window (`win_length=400`, `n_fft=512`)
/// for `cohere_asr_v2`, suitable for zero-copy GPU `ops::fft_rfft` frontends.
pub fn cohere_hann_window() -> &'static [f32] {
    CohereMelExtractor::global_default().hann_window()
}

/// Returns `true` when `cfg` matches the standard `cohere_asr_v2` spectral layout
/// (`16kHz`, `n_fft=512`, `win_length=400`, `n_mels=128`, `fmin=0`, `fmax=8000`).
#[inline]
pub fn matches_cohere_spectral_layout(cfg: &MelConfig) -> bool {
    matches_spectral_layout(cfg, CohereMelExtractor::global_default().config())
}

/// Cached dense row-major `[128, 257]` Slaney mel filterbank (`f32`) for `cohere_asr_v2`,
/// suitable for zero-copy GPU `matmul` Mel frontends.
pub fn cohere_mel_filterbank_f32() -> &'static [f32] {
    CohereMelExtractor::global_default().mel_filterbank_f32()
}

/// Cached compact CSR Slaney mel filterbank spans and weights for `cohere_asr_v2`,
/// suitable for zero-copy GPU sparse Metal Mel-Log frontends.
pub fn cohere_mel_filterbank_csr() -> CsrMelFilterbank<'static> {
    CohereMelExtractor::global_default().mel_filterbank_csr()
}

/// Compute per-feature normalized log-Mel spectrogram matching `cohere_asr_v2` preprocessing.
///
/// Internally reuses the process-wide `OnceLock`-cached [`CohereMelExtractor`] whenever
/// `cfg` matches the standard `cohere_asr_v2` spectral layout (`16kHz`, `n_fft=512`,
/// `win_length=400`, `n_mels=128`, `fmin=0`, `fmax=8000`), avoiding repeated window,
/// filterbank, and FFT plan construction.
///
/// Returns `(data, frames, n_mels)` where `data` is stored in row-major `[frames, n_mels]`
/// order (`data[frame * n_mels + mel_bin]`), `frames == mono_16k.len() / cfg.hop_length`,
/// and `data.len() == frames * cfg.n_mels`.
pub fn compute_log_mel_spectrogram(mono_16k: &[f32], cfg: &MelConfig) -> (Vec<f32>, usize, usize) {
    let default_extractor = CohereMelExtractor::global_default();
    if matches_spectral_layout(cfg, default_extractor.config()) {
        let mut out = Vec::new();
        let (frames, n_mels) = default_extractor.extract_with_params_shared(
            mono_16k,
            cfg.hop_length,
            cfg.dither,
            cfg.preemph,
            &mut out,
        );
        return (out, frames, n_mels);
    }

    let mut custom = CohereMelExtractor::new(cfg.clone());
    custom.extract_mut(mono_16k)
}
