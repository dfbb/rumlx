//! 128-bin Slaney log-Mel spectrogram frontend aligned with `cohere_asr_v2`.
//!
//! Reference alignment verified against:
//! - `/Volumes/DFBBDISK/ai/local/models/cohere-transcribe-2.0-8bit/processor_config.json`
//! - `3rd/mlx-audio/mlx_audio/stt/models/cohere_asr/audio.py` (`CohereAudioFrontend`)
//! - `3rd/mlx-audio/mlx_audio/stt/models/cohere_asr/config.py` (`PreprocessorConfig`)
//! - `3rd/mlx-audio/mlx_audio/dsp.py` (`hanning`, `stft`, `mel_filters`)

use std::f64::consts::PI;

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use serde::{Deserialize, Serialize};

/// Exact NeMo / `CohereAudioFrontend` log zero guard: `2^-24`.
const LOG_ZERO_GUARD_VALUE: f32 = 1.0 / 16_777_216.0;

/// Exact `CohereAudioFrontend` per-feature normalization epsilon (`DITHER_EPS`).
const PER_FEATURE_NORM_EPS: f64 = 1e-5;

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
}

fn apply_dither_and_preemph(mono: &[f32], dither: f32, preemph: f32) -> Vec<f32> {
    let n = mono.len();
    let mut x = Vec::with_capacity(n);

    if dither > 0.0 {
        let mut rng = SplitMix64::new(n as u64);
        let dither_f64 = f64::from(dither);
        let mut i = 0usize;
        while i < n {
            let u1 = rng.next_unit_open0();
            let u2 = rng.next_unit_open0();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * PI * u2;
            let z0 = (r * theta.cos() * dither_f64) as f32;
            x.push(mono[i] + z0);
            i += 1;
            if i < n {
                let z1 = (r * theta.sin() * dither_f64) as f32;
                x.push(mono[i] + z1);
                i += 1;
            }
        }
    } else {
        x.extend_from_slice(mono);
    }

    if preemph > 0.0 && n > 1 {
        let mut prev = x[0];
        for sample in x.iter_mut().skip(1) {
            let cur = *sample;
            *sample = cur - preemph * prev;
            prev = cur;
        }
    }

    x
}

/// Build symmetric (`periodic=false`) Hann window of length `win_length`,
/// symmetrically zero-padded to `n_fft` (matching `CohereAudioFrontend._stft_window`).
fn build_padded_hann_window(win_length: usize, n_fft: usize) -> Vec<f32> {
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

/// Sparse representation of a single triangular Slaney mel filter row.
struct MelFilterRow {
    start_bin: usize,
    weights: Vec<f32>,
}

/// Build Slaney-scale, Slaney-area-normalized triangular mel filterbank
/// matching `mlx_audio.dsp.mel_filters(..., norm="slaney", mel_scale="slaney")`.
fn build_slaney_mel_filterbank(cfg: &MelConfig) -> Vec<MelFilterRow> {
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

    let mut rows = Vec::with_capacity(cfg.n_mels);
    for m in 0..cfg.n_mels {
        let f_left = f_pts[m];
        let f_center = f_pts[m + 1];
        let f_right = f_pts[m + 2];

        let left_diff = f_center - f_left;
        let right_diff = f_right - f_center;
        let span = f_right - f_left;
        let enorm = if span > 0.0 { 2.0 / span } else { 0.0 };

        let mut start_bin = n_freqs;
        let mut end_bin = 0usize;
        let mut dense = vec![0.0_f32; n_freqs];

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
                dense[k] = w;
            }
        }

        if start_bin < end_bin {
            rows.push(MelFilterRow {
                start_bin,
                weights: dense[start_bin..end_bin].to_vec(),
            });
        } else {
            rows.push(MelFilterRow {
                start_bin: 0,
                weights: Vec::new(),
            });
        }
    }

    rows
}

/// Compute per-feature normalized log-Mel spectrogram matching `cohere_asr_v2` preprocessing.
///
/// Returns `(data, frames, n_mels)` where `data` is stored in row-major `[frames, n_mels]`
/// order (`data[frame * n_mels + mel_bin]`), `frames == mono_16k.len() / cfg.hop_length`,
/// and `data.len() == frames * cfg.n_mels`.
pub fn compute_log_mel_spectrogram(mono_16k: &[f32], cfg: &MelConfig) -> (Vec<f32>, usize, usize) {
    if mono_16k.is_empty()
        || cfg.n_fft == 0
        || cfg.hop_length == 0
        || cfg.n_mels == 0
        || cfg.sample_rate == 0
    {
        return (Vec::new(), 0, cfg.n_mels);
    }

    let seq_len = mono_16k.len() / cfg.hop_length;
    if seq_len == 0 {
        return (Vec::new(), 0, cfg.n_mels);
    }

    let pre = apply_dither_and_preemph(mono_16k, cfg.dither, cfg.preemph);
    let window = build_padded_hann_window(cfg.win_length, cfg.n_fft);
    let filterbank = build_slaney_mel_filterbank(cfg);

    let pad = cfg.n_fft / 2;
    let n_freqs = cfg.n_fft / 2 + 1;

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(cfg.n_fft);
    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); cfg.n_fft];
    let mut scratch = vec![Complex::new(0.0_f32, 0.0_f32); fft.get_inplace_scratch_len()];
    let mut power = vec![0.0_f32; n_freqs];

    // Feature-major [n_mels, seq_len] for cache-friendly per-feature normalization.
    let mut mel_mt = vec![0.0_f32; cfg.n_mels * seq_len];
    let pre_len = pre.len();

    for t in 0..seq_len {
        let frame_start = t * cfg.hop_length;
        for (k, (&win_w, slot)) in window.iter().zip(fft_buf.iter_mut()).enumerate() {
            let padded_idx = frame_start + k;
            let sample = if padded_idx >= pad && padded_idx < pad + pre_len {
                pre[padded_idx - pad]
            } else {
                0.0_f32
            };
            *slot = Complex::new(sample * win_w, 0.0_f32);
        }

        fft.process_with_scratch(&mut fft_buf, &mut scratch);

        for (p, c) in power.iter_mut().zip(fft_buf.iter().take(n_freqs)) {
            *p = c.re * c.re + c.im * c.im;
        }

        for (m, row) in filterbank.iter().enumerate() {
            let mut acc = 0.0_f32;
            for (offset, &w) in row.weights.iter().enumerate() {
                acc += w * power[row.start_bin + offset];
            }
            mel_mt[m * seq_len + t] = (acc + LOG_ZERO_GUARD_VALUE).ln();
        }
    }

    // Per-feature normalization across valid frames (unbiased std with Bessel correction)
    // and transpose into row-major [frames, n_mels].
    let mut out = vec![0.0_f32; seq_len * cfg.n_mels];
    for m in 0..cfg.n_mels {
        let row = &mel_mt[m * seq_len..(m + 1) * seq_len];
        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / (seq_len as f64);
        let var = if seq_len > 1 {
            row.iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                / ((seq_len - 1) as f64)
        } else {
            0.0
        };
        let denom = var.sqrt() + PER_FEATURE_NORM_EPS;

        for (t, &v) in row.iter().enumerate() {
            out[t * cfg.n_mels + m] = ((f64::from(v) - mean) / denom) as f32;
        }
    }

    (out, seq_len, cfg.n_mels)
}
