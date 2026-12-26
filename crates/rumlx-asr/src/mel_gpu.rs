//! Zero-copy GPU log-Mel spectrogram frontend (`ops::as_strided` + `ops::fft_rfft` + fused
//! exact-FP32 sparse Slaney Mel-Log Metal kernel / `matmul` fallback) aligned with
//! `rumlx_audio_io::CohereMelExtractor` and `CohereAudioFrontend`.
//!
//! Caches the symmetrically padded Hann window (`[n_fft]`) and Slaney Mel filterbank
//! (both compact CSR GPU buffers for exact IEEE-754 FP32 Metal fusion and dense `[n_freqs, n_mels]`
//! fallback) on GPU once at load time, eliminating CPU FFT and host→GPU Mel copies.

use std::sync::OnceLock;

use rumlx_audio_io::{
    COHERE_LOG_ZERO_GUARD_VALUE, COHERE_PER_FEATURE_NORM_EPS, CsrMelFilterbank, MelConfig,
    cohere_hann_window, cohere_mel_filterbank_csr, cohere_mel_filterbank_f32,
    generate_gaussian_dither, matches_cohere_spectral_layout, padded_hann_window,
    slaney_mel_filterbank_dense_and_csr,
};
use rumlx_mlx::{
    Dtype, MetalKernel, MlxArray, TemplateArg, eval, metal_is_available, ops,
};

use crate::config::AsrError;

const FUSED_SPARSE_MEL_LOG_METAL_SOURCE: &str = r#"
    uint m = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    if (m >= uint(N_MELS) || t >= uint(FRAMES)) return;
    int start = fb_starts[m];
    int offset = fb_offsets[m];
    int len = fb_lens[m];
    size_t row_base = (size_t(t) * size_t(N_FREQS) + size_t(start)) * 2u;
    float acc = 0.0f;
    for (int i = 0; i < len; ++i) {
        size_t p = row_base + size_t(i) * 2u;
        float re = spec_f32[p];
        float im = spec_f32[p + 1u];
        acc += fb_weights[offset + i] * (re * re + im * im);
    }
    log_mel[size_t(t) * size_t(N_MELS) + size_t(m)] = metal::precise::log(acc + guard_buf[0]);
"#;

const FUSED_PER_FEATURE_NORM_METAL_SOURCE: &str = r#"
    uint m = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr uint THREADS = 256;
    constexpr uint NSG = 8;

    threadgroup float sg_sum[NSG];

    // Shift by frame-0 value so reductions stay near 0 without catastrophic cancellation
    // (immune to Metal -ffast-math reassociation).
    float base_val = log_mel[size_t(m)];
    float local_sum = 0.0f;
    for (uint t = tid; t < uint(FRAMES); t += THREADS) {
        local_sum += log_mel[size_t(t) * size_t(N_MELS) + size_t(m)] - base_val;
    }
    float s = simd_sum(local_sum);
    if (lane == 0) {
        sg_sum[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_diff = (lane < NSG) ? sg_sum[lane] : 0.0f;
    total_diff = simd_sum(total_diff);
    float mean = base_val + total_diff / float(FRAMES);
    // Barrier before reusing shared `sg_sum` in the variance reduction pass so
    // faster simdgroups cannot overwrite mean partials before slower groups read them.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_denom = 1.0f / eps_buf[0];
    if (FRAMES > 1) {
        float local_sq = 0.0f;
        for (uint t = tid; t < uint(FRAMES); t += THREADS) {
            float d = log_mel[size_t(t) * size_t(N_MELS) + size_t(m)] - mean;
            local_sq += d * d;
        }
        float vs = simd_sum(local_sq);
        if (lane == 0) {
            sg_sum[sg] = vs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total_sq = (lane < NSG) ? sg_sum[lane] : 0.0f;
        total_sq = simd_sum(total_sq);
        float std_val = metal::precise::sqrt(metal::max(total_sq / float(FRAMES - 1), 0.0f));
        inv_denom = 1.0f / (std_val + eps_buf[0]);
    }

    for (uint t = tid; t < uint(FRAMES); t += THREADS) {
        size_t idx = size_t(t) * size_t(N_MELS) + size_t(m);
        normed[idx] = (log_mel[idx] - mean) * inv_denom;
    }
"#;

static SPARSE_MEL_LOG_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();
static PER_FEATURE_NORM_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_per_feature_norm_kernel() -> Result<&'static MetalKernel, AsrError> {
    let entry = PER_FEATURE_NORM_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_asr_per_feature_norm",
            &["log_mel", "eps_buf"],
            &["normed"],
            FUSED_PER_FEATURE_NORM_METAL_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry
        .as_ref()
        .map_err(|msg| AsrError::Mlx(rumlx_mlx::MlxError::CApi(msg.clone())))
}

fn get_sparse_mel_log_kernel() -> Result<&'static MetalKernel, AsrError> {
    let entry = SPARSE_MEL_LOG_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_asr_sparse_mel_log",
            &[
                "spec_f32",
                "fb_starts",
                "fb_offsets",
                "fb_lens",
                "fb_weights",
                "guard_buf",
            ],
            &["log_mel"],
            FUSED_SPARSE_MEL_LOG_METAL_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry
        .as_ref()
        .map_err(|msg| AsrError::Mlx(rumlx_mlx::MlxError::CApi(msg.clone())))
}

/// Cached GPU log-Mel spectrogram extractor powered by `ops::as_strided`, `ops::fft_rfft`,
/// and a fused exact-FP32 sparse Slaney Mel + Log Metal kernel (with dense `matmul` fallback).
#[derive(Debug, Clone)]
pub struct GpuMelFrontend {
    config: MelConfig,
    n_freqs: usize,
    /// Cached padded Hann window `[n_fft]` (Float32).
    window: MlxArray,
    /// Cached transposed dense Slaney Mel filterbank `[n_freqs, n_mels]` (Float32, fallback).
    fb_t: MlxArray,
    /// Compact CSR Slaney filterbank metadata & weights on GPU for exact IEEE-754 FP32 fusion.
    fb_starts: MlxArray,
    fb_offsets: MlxArray,
    fb_lens: MlxArray,
    fb_weights: MlxArray,
    has_csr_weights: bool,
    /// `COHERE_LOG_ZERO_GUARD_VALUE` (`2^-24`) 1-element buffer `[1]` & scalar (Float32).
    guard_buf: MlxArray,
    log_zero_guard: MlxArray,
    /// `COHERE_PER_FEATURE_NORM_EPS` (`1e-5`) 1-element buffer `[1]` & scalar (Float32).
    eps_buf: MlxArray,
    norm_eps: MlxArray,
    /// Optional pre-emphasis scalar (Float32).
    preemph_scalar: Option<MlxArray>,
    /// Scalar `0.0f32` for constant STFT edge padding.
    zero_f32: MlxArray,
}

fn csr_spans_to_gpu_buffers(csr: CsrMelFilterbank<'_>) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let mut starts = Vec::with_capacity(csr.n_mels);
    let mut offsets = Vec::with_capacity(csr.n_mels);
    let mut lens = Vec::with_capacity(csr.n_mels);
    for span in csr.spans {
        if span.len > 0 {
            starts.push(span.start_bin as i32);
            offsets.push(span.weight_offset as i32);
            lens.push(span.len as i32);
        } else {
            starts.push(0);
            offsets.push(0);
            lens.push(0);
        }
    }
    (starts, offsets, lens)
}

impl GpuMelFrontend {
    /// Builds and evaluates GPU-resident Hann window and Slaney Mel filterbank tensors for `config`.
    ///
    /// Reuses process-wide cached dense and CSR filterbank slices from `rumlx_audio_io`
    /// whenever `config` matches the standard `cohere_asr_v2` layout.
    pub fn new(config: MelConfig) -> Result<Self, AsrError> {
        let n_fft = config.n_fft;
        let n_mels = config.n_mels;
        let n_freqs = n_fft / 2 + 1;

        let (window, fb, starts_v, offsets_v, lens_v, fb_weights, has_csr_weights) =
            if matches_cohere_spectral_layout(&config) {
                let w_slice = cohere_hann_window();
                let fb_slice = cohere_mel_filterbank_f32();
                let csr = cohere_mel_filterbank_csr();
                let (starts_v, offsets_v, lens_v) = csr_spans_to_gpu_buffers(csr);
                let has_weights = !csr.weights.is_empty();
                let fb_weights = if has_weights {
                    MlxArray::from_slice_f32(csr.weights, &[csr.weights.len() as i32])?
                } else {
                    MlxArray::zeros(&[1], Dtype::Float32)?
                };
                (
                    MlxArray::from_slice_f32(w_slice, &[n_fft as i32])?,
                    MlxArray::from_slice_f32(fb_slice, &[n_mels as i32, n_freqs as i32])?,
                    starts_v,
                    offsets_v,
                    lens_v,
                    fb_weights,
                    has_weights,
                )
            } else {
                let w_vec = padded_hann_window(config.win_length, n_fft);
                let (fb_vec, spans_v, weights_v) = slaney_mel_filterbank_dense_and_csr(&config);
                let csr = CsrMelFilterbank {
                    spans: &spans_v,
                    weights: &weights_v,
                    n_mels,
                    n_freqs,
                };
                let (starts_v, offsets_v, lens_v) = csr_spans_to_gpu_buffers(csr);
                let has_weights = !weights_v.is_empty();
                let fb_weights = if has_weights {
                    MlxArray::from_slice_f32(&weights_v, &[weights_v.len() as i32])?
                } else {
                    MlxArray::zeros(&[1], Dtype::Float32)?
                };
                (
                    MlxArray::from_slice_f32(&w_vec, &[n_fft as i32])?,
                    MlxArray::from_slice_f32(&fb_vec, &[n_mels as i32, n_freqs as i32])?,
                    starts_v,
                    offsets_v,
                    lens_v,
                    fb_weights,
                    has_weights,
                )
            };

        let fb_starts = MlxArray::from_slice_i32(&starts_v, &[n_mels as i32])?;
        let fb_offsets = MlxArray::from_slice_i32(&offsets_v, &[n_mels as i32])?;
        let fb_lens = MlxArray::from_slice_i32(&lens_v, &[n_mels as i32])?;

        let fb_t = fb.transpose()?.contiguous()?;
        let guard_buf = MlxArray::from_slice_f32(&[COHERE_LOG_ZERO_GUARD_VALUE], &[1])?;
        let log_zero_guard = MlxArray::from_f32(COHERE_LOG_ZERO_GUARD_VALUE);
        let eps_buf = MlxArray::from_slice_f32(&[COHERE_PER_FEATURE_NORM_EPS as f32], &[1])?;
        let norm_eps = MlxArray::from_f32(COHERE_PER_FEATURE_NORM_EPS as f32);
        let preemph_scalar = if config.preemph > 0.0 {
            Some(MlxArray::from_f32(config.preemph))
        } else {
            None
        };
        let zero_f32 = MlxArray::from_f32(0.0);

        let mut to_eval: Vec<&MlxArray> = vec![
            &window,
            &fb_t,
            &fb_starts,
            &fb_offsets,
            &fb_lens,
            &fb_weights,
            &guard_buf,
            &log_zero_guard,
            &eps_buf,
            &norm_eps,
            &zero_f32,
        ];
        if let Some(p) = &preemph_scalar {
            to_eval.push(p);
        }
        eval(&to_eval)?;

        Ok(Self {
            config,
            n_freqs,
            window,
            fb_t,
            fb_starts,
            fb_offsets,
            fb_lens,
            fb_weights,
            has_csr_weights,
            guard_buf,
            log_zero_guard,
            eps_buf,
            norm_eps,
            preemph_scalar,
            zero_f32,
        })
    }

    pub fn cohere_asr_v2() -> Result<Self, AsrError> {
        Self::new(MelConfig::cohere_asr_v2())
    }

    pub fn config(&self) -> &MelConfig {
        &self.config
    }

    /// Extracts per-feature normalized log-Mel features directly on GPU as
    /// `(features_f32: [1, seq_len, n_mels], seq_len)`.
    ///
    /// Returns `Ok(None)` when the waveform is shorter than `hop_length` (`seq_len == 0`).
    pub fn extract(&self, mono: &[f32]) -> Result<Option<(MlxArray, usize)>, AsrError> {
        if mono.is_empty()
            || self.config.n_fft == 0
            || self.config.hop_length == 0
            || self.config.n_mels == 0
            || self.config.sample_rate == 0
        {
            return Ok(None);
        }

        let seq_len = mono.len() / self.config.hop_length;
        if seq_len == 0 {
            return Ok(None);
        }

        let n = mono.len();
        let n_i32 = n as i32;
        let n_fft = self.config.n_fft;
        let hop = self.config.hop_length;
        let n_mels = self.config.n_mels;

        let mut x = MlxArray::from_slice_f32(mono, &[n_i32])?;

        // Deterministic Gaussian dither sharing `rumlx_audio_io::CohereMelExtractor`'s exact
        // `SplitMix64` Box-Muller sequence (`seed = n as u64`) so CPU and GPU Mel match even
        // when `dither > 0.0`.
        if self.config.dither > 0.0 {
            let noise_vec = generate_gaussian_dither(n, self.config.dither, n as u64);
            let noise = MlxArray::from_slice_f32(&noise_vec, &[n_i32])?;
            x = x.add(&noise)?;
        }

        // First-order pre-emphasis filter: y[0] = x[0], y[t] = x[t] - preemph * x[t-1].
        if let Some(preemph) = &self.preemph_scalar
            && n > 1
        {
            let x0 = x.slice_axis(0, 0, 1)?;
            let x_curr = x.slice_axis(0, 1, n_i32)?;
            let x_prev = x.slice_axis(0, 0, n_i32 - 1)?;
            let diff = x_curr.sub(&x_prev.mul(preemph)?)?;
            x = ops::concatenate(&[&x0, &diff], 0)?;
        }

        // Centered zero-padding matching `center=True, pad_mode="constant"` in STFT.
        let pad_left = n_fft / 2;
        let needed_len = (seq_len - 1) * hop + n_fft;
        let pad_right = needed_len.saturating_sub(pad_left + n);
        let padded = ops::pad(
            &x,
            &[0],
            &[pad_left as i32],
            &[pad_right as i32],
            &self.zero_f32,
            "constant",
        )?
        .contiguous()?;

        // Zero-copy strided STFT frame view `[seq_len, n_fft]`.
        let frames = ops::as_strided(
            &padded,
            &[seq_len as i32, n_fft as i32],
            &[hop as i64, 1],
            0,
        )?;
        let windowed = frames.mul(&self.window)?;

        // Real-to-complex FFT `[seq_len, n_freqs]` Complex64 -> fused exact `re^2 + im^2`
        // sparse Slaney Mel filterbank + `log(acc + 2^-24)` in a single Metal kernel (zero
        // `abs`/`square` passes, zero M5 NAX TF32 rounding, skips ~97% zero filter bins).
        let spec = ops::fft_rfft(&windowed, n_fft as i32, -1)?;

        let log_mel = if metal_is_available() && self.has_csr_weights {
            let spec_f32 = ops::view(&spec, Dtype::Float32)?; // [seq_len, n_freqs * 2]
            let kernel = get_sparse_mel_log_kernel()?;
            let n_mels_i32 = n_mels as i32;
            let frames_i32 = seq_len as i32;
            let tg_x = n_mels_i32.clamp(1, 128);
            let grid_x = ((n_mels_i32 + tg_x - 1) / tg_x) * tg_x;
            let out_shape = [frames_i32, n_mels_i32];
            let mut outs = kernel.apply(
                &[
                    &spec_f32,
                    &self.fb_starts,
                    &self.fb_offsets,
                    &self.fb_lens,
                    &self.fb_weights,
                    &self.guard_buf,
                ],
                &[&out_shape],
                &[Dtype::Float32],
                (grid_x, frames_i32, 1),
                (tg_x, 1, 1),
                &[
                    ("FRAMES", TemplateArg::Int(frames_i32)),
                    ("N_MELS", TemplateArg::Int(n_mels_i32)),
                    ("N_FREQS", TemplateArg::Int(self.n_freqs as i32)),
                ],
                None,
                false,
            )?;
            outs.pop().unwrap()
        } else {
            let power = spec.abs()?.square()?;
            let mel = power.matmul(&self.fb_t)?;
            ops::log(&mel.add(&self.log_zero_guard)?)?
        };

        // Per-feature normalization across valid frames with Bessel correction (`seq_len - 1`):
        // single fused Metal kernel with base-shifted reduction (matches f64 precision), with
        // standard MLX op fallback when Metal is unavailable.
        let normed = if metal_is_available() {
            let kernel = get_per_feature_norm_kernel()?;
            let n_mels_i32 = n_mels as i32;
            let frames_i32 = seq_len as i32;
            let out_shape = [frames_i32, n_mels_i32];
            let mut outs = kernel.apply(
                &[&log_mel, &self.eps_buf],
                &[&out_shape],
                &[Dtype::Float32],
                (n_mels_i32 * 256, 1, 1),
                (256, 1, 1),
                &[
                    ("FRAMES", TemplateArg::Int(frames_i32)),
                    ("N_MELS", TemplateArg::Int(n_mels_i32)),
                ],
                None,
                false,
            )?;
            outs.pop().unwrap()
        } else {
            let mean = log_mel.mean_axis(0, true)?;
            let centered = log_mel.sub(&mean)?;
            let std = if seq_len > 1 {
                centered
                    .square()?
                    .sum_axis(0, true)?
                    .div(&MlxArray::from_f32((seq_len - 1) as f32))?
                    .sqrt()?
            } else {
                MlxArray::zeros(&[1, n_mels as i32], Dtype::Float32)?
            };
            centered.div(&std.add(&self.norm_eps)?)?
        };
        let features_f32 = normed.expand_dims(0)?; // [1, seq_len, n_mels]
        Ok(Some((features_f32, seq_len)))
    }

    /// Convenience helper returning flattened row-major `[seq_len, n_mels]` `Vec<f32>`
    /// (for direct numerical parity verification against CPU `compute_log_mel_spectrogram`).
    pub fn extract_to_vec(&self, mono: &[f32]) -> Result<(Vec<f32>, usize, usize), AsrError> {
        let Some((features_f32, seq_len)) = self.extract(mono)? else {
            return Ok((Vec::new(), 0, self.config.n_mels));
        };
        let data = features_f32.to_vec_f32()?;
        Ok((data, seq_len, self.config.n_mels))
    }
}
