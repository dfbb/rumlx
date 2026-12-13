//! Allocation-count and real-machine performance regression tests for `rumlx-audio-io`.
//!
//! Uses a dedicated integration test binary with a single `#[test]` entry point and a
//! counting `#[global_allocator]` so heap allocation counts are exact and free of
//! cross-test noise.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use rumlx_audio_io::{
    CohereMelExtractor, MelConfig, MonoResampler, ResamplerKind, compute_log_mel_spectrogram,
    expected_resampled_len, resample_mono,
};

struct CountingAlloc;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize, f64) {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);
    let t0 = Instant::now();
    let res = f();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    COUNTING.store(false, Ordering::SeqCst);
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    let bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    (res, count, bytes, ms)
}

fn generate_sine(freq_hz: f32, sample_rate: u32, duration_secs: f32, amp: f32) -> Vec<f32> {
    let n = (f64::from(sample_rate) * f64::from(duration_secs)).round() as usize;
    let freq = f64::from(freq_hz);
    let sr = f64::from(sample_rate);
    let amp = f64::from(amp);
    (0..n)
        .map(|i| {
            let t = i as f64 / sr;
            (amp * (2.0 * std::f64::consts::PI * freq * t).sin()) as f32
        })
        .collect()
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

#[test]
fn test_zero_alloc_and_60s_perf_regression() {
    // -------------------------------------------------------------------------
    // 1. CohereMelExtractor: cached 35s chunk extraction & zero-alloc reuse
    // -------------------------------------------------------------------------
    let cfg = MelConfig::cohere_asr_v2();
    let audio_35s = generate_sine(440.0, 16_000, 35.0, 0.5);

    // Warm up global default OnceLock extractor once.
    let (warm_mel, warm_frames, warm_bins) = compute_log_mel_spectrogram(&audio_35s, &cfg);
    assert_eq!((warm_frames, warm_bins), (3500, 128));

    // Steady-state global compute_log_mel_spectrogram over 5x 35s chunks:
    // Only the returned output Vec is allocated per chunk (1 alloc/chunk vs 275 allocs/chunk before).
    let (_, mel_5_allocs, mel_5_bytes, mel_5_ms) = measure_allocs(|| {
        let mut checksum = 0.0_f32;
        for _ in 0..5 {
            let (m, frames, bins) = compute_log_mel_spectrogram(&audio_35s, &cfg);
            assert_eq!((frames, bins), (3500, 128));
            checksum += m[0];
        }
        checksum
    });
    println!(
        "[perf] mel 5x35s (global OnceLock): {mel_5_ms:.2} ms ({:.2} ms/chunk), allocs={mel_5_allocs}, bytes={mel_5_bytes}",
        mel_5_ms / 5.0
    );
    assert!(
        mel_5_allocs <= 5,
        "expected <= 5 allocations across 5x 35s global mel calls (1 output Vec each), got {mel_5_allocs}"
    );

    // Steady-state CohereMelExtractor::extract_into with reused output buffer: 0 heap allocations!
    let mut extractor = CohereMelExtractor::cohere_asr_v2();
    let mut mel_out = Vec::new();
    let (f0, m0) = extractor.extract_into(&audio_35s, &mut mel_out);
    assert_eq!((f0, m0), (3500, 128));
    assert_eq!(mel_out, warm_mel);

    let (_, reuse_allocs, reuse_bytes, reuse_ms) = measure_allocs(|| {
        for _ in 0..5 {
            let (f, m) = extractor.extract_into(&audio_35s, &mut mel_out);
            assert_eq!((f, m), (3500, 128));
        }
    });
    println!(
        "[perf] mel 5x35s (CohereMelExtractor::extract_into): {reuse_ms:.2} ms ({:.2} ms/chunk), allocs={reuse_allocs}, bytes={reuse_bytes}",
        reuse_ms / 5.0
    );
    assert_eq!(
        reuse_allocs, 0,
        "expected 0 heap allocations on warmed CohereMelExtractor::extract_into, got {reuse_allocs}"
    );

    // 100x 1s chunks via global compute_log_mel_spectrogram (previously 27,500 allocs).
    let audio_1s = generate_sine(440.0, 16_000, 1.0, 0.5);
    let (_, mel_100_allocs, mel_100_bytes, mel_100_ms) = measure_allocs(|| {
        let mut checksum = 0.0_f32;
        for _ in 0..100 {
            let (m, _, _) = compute_log_mel_spectrogram(&audio_1s, &cfg);
            checksum += m[0];
        }
        checksum
    });
    println!(
        "[perf] mel 100x1s (global OnceLock): {mel_100_ms:.2} ms ({:.3} ms/chunk), allocs={mel_100_allocs}, bytes={mel_100_bytes}",
        mel_100_ms / 100.0
    );
    assert!(
        mel_100_allocs <= 100,
        "expected <= 100 allocations across 100x 1s mel calls, got {mel_100_allocs}"
    );

    // -------------------------------------------------------------------------
    // 2. 60s 48kHz -> 16kHz resampling: speed, numerical accuracy & zero per-chunk allocs
    // -------------------------------------------------------------------------
    let audio_60s_48k = generate_sine(440.0, 48_000, 60.0, 0.8);
    assert_eq!(audio_60s_48k.len(), 2_880_000);
    let expected_16k_len = expected_resampled_len(audio_60s_48k.len(), 48_000, 16_000);
    assert_eq!(expected_16k_len, 960_000);

    // Cold call (includes one-time FftFixedInOut construction, zero per-chunk allocs).
    let (cold_16k, cold_allocs, cold_bytes, cold_ms) =
        measure_allocs(|| resample_mono(&audio_60s_48k, 48_000, 16_000).unwrap());
    assert_eq!(cold_16k.len(), expected_16k_len);
    println!(
        "[perf] resample 60s 48000->16000 (cold): {cold_ms:.2} ms, allocs={cold_allocs}, bytes={cold_bytes}"
    );
    assert!(
        cold_allocs < 200,
        "expected < 200 total allocations even on cold 60s resample (vs ~6,408 before), got {cold_allocs}"
    );

    // Warm call via resample_mono: only the single output Vec allocation!
    let (warm_16k, warm_allocs, warm_bytes, warm_ms) =
        measure_allocs(|| resample_mono(&audio_60s_48k, 48_000, 16_000).unwrap());
    assert_eq!(warm_16k.len(), expected_16k_len);
    assert_eq!(warm_16k, cold_16k);
    println!(
        "[perf] resample 60s 48000->16000 (warm resample_mono): {warm_ms:.2} ms, allocs={warm_allocs}, bytes={warm_bytes}"
    );
    assert!(
        warm_allocs <= 1,
        "expected <= 1 allocation on warm 60s resample_mono (only output Vec), got {warm_allocs}"
    );

    // Numerical accuracy check on 60s 48kHz -> 16kHz 440 Hz sine (interior region away from FIR edges).
    let expected_rms = 0.8 / 2.0_f32.sqrt();
    let got_rms = rms(&warm_16k[1_000..959_000]);
    assert!(
        (got_rms - expected_rms).abs() < 1e-3,
        "60s 48k->16k RMS mismatch: got {got_rms}, expected {expected_rms}"
    );
    let mut max_sine_err = 0.0_f32;
    for (i, &sample) in warm_16k.iter().enumerate().take(959_000).skip(1_000) {
        let t = i as f64 / 16_000.0;
        let expected = (0.8_f64 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()) as f32;
        max_sine_err = max_sine_err.max((sample - expected).abs());
    }
    println!("[accuracy] 60s 48000->16000 440 Hz sine interior max_abs_err = {max_sine_err:.3e}");
    assert!(
        max_sine_err < 1e-3,
        "60s 48k->16k 440 Hz sine phase/amplitude error too high: {max_sine_err}"
    );

    // Zero-allocation reuse with MonoResampler::resample_into
    let mut resampler_48_16 = MonoResampler::new(48_000, 16_000).unwrap();
    assert_eq!(resampler_48_16.kind(), ResamplerKind::FftRational);
    let mut reusable_out = Vec::with_capacity(expected_16k_len);
    resampler_48_16
        .resample_into(&audio_60s_48k, &mut reusable_out)
        .unwrap();
    assert_eq!(reusable_out, warm_16k);

    let (_, into_allocs, into_bytes, into_ms) = measure_allocs(|| {
        resampler_48_16
            .resample_into(&audio_60s_48k, &mut reusable_out)
            .unwrap();
    });
    println!(
        "[perf] resample 60s 48000->16000 (MonoResampler::resample_into): {into_ms:.2} ms, allocs={into_allocs}, bytes={into_bytes}"
    );
    assert_eq!(
        into_allocs, 0,
        "expected 0 heap allocations on MonoResampler::resample_into, got {into_allocs}"
    );

    // Also verify zero-allocation streaming on the SincFixedIn fallback path!
    let mut sinc_resampler = MonoResampler::new_sinc(48_000, 16_000).unwrap();
    assert_eq!(sinc_resampler.kind(), ResamplerKind::Sinc);
    let mut sinc_out = Vec::with_capacity(expected_16k_len);
    sinc_resampler
        .resample_into(&audio_60s_48k, &mut sinc_out)
        .unwrap();
    assert_eq!(sinc_out.len(), expected_16k_len);

    let (_, sinc_allocs, sinc_bytes, sinc_ms) = measure_allocs(|| {
        sinc_resampler
            .resample_into(&audio_60s_48k, &mut sinc_out)
            .unwrap();
    });
    println!(
        "[perf] resample 60s 48000->16000 (SincFixedIn::resample_into): {sinc_ms:.2} ms, allocs={sinc_allocs}, bytes={sinc_bytes}"
    );
    assert_eq!(
        sinc_allocs, 0,
        "expected 0 heap allocations on SincFixedIn::resample_into, got {sinc_allocs}"
    );

    // Verify SincFixedIn RMS & amplitude match on the 60s 48k->16k interior (note: rubato
    // SincFixedIn has a fixed 1-sample pre-increment offset vs FftFixedInOut's 0-sample offset,
    // so check RMS and 1-sample-aligned waveform parity).
    let sinc_rms = rms(&sinc_out[1_000..959_000]);
    assert!(
        (sinc_rms - expected_rms).abs() < 1e-3,
        "60s 48k->16k Sinc RMS mismatch: got {sinc_rms}, expected {expected_rms}"
    );
    let mut sinc_aligned_err = 0.0_f32;
    for i in 1_000..958_999 {
        sinc_aligned_err = sinc_aligned_err.max((sinc_out[i] - warm_16k[i + 1]).abs());
    }
    println!(
        "[accuracy] 60s 48000->16000 FftRational vs Sinc (1-sample pre-increment aligned) max_abs_err = {sinc_aligned_err:.3e}"
    );
    // Note: rubato SincFixedIn starts at `idx = -sinc_len/2 + t_ratio` with a sub-sample
    // ~1/3-sample offset for 48k->16k (`0.8 * 2π * 440 / 48000 ≈ 0.0461`), whereas
    // FftFixedInOut has 0.000-sample offset (`4.768e-7`).
    assert!(
        sinc_aligned_err < 0.06,
        "Sinc vs FftRational waveform divergence too high: {sinc_aligned_err}"
    );

    // Release-mode throughput sanity gate on Apple Silicon (60s 48k->16k < 100 ms; typically ~6 ms).
    #[cfg(not(debug_assertions))]
    assert!(
        warm_ms < 100.0,
        "60s 48k->16k warm resample took {warm_ms:.2} ms (expected < 100 ms in release)"
    );

    // -------------------------------------------------------------------------
    // 3. Other common rational ASR/TTS rate pairs (60s warm timing + alloc check)
    // -------------------------------------------------------------------------
    for &(from_hz, to_hz) in &[
        (44_100u32, 16_000u32),
        (24_000u32, 16_000u32),
        (32_000u32, 16_000u32),
        (16_000u32, 44_100u32),
        (24_000u32, 44_100u32),
        (48_000u32, 44_100u32),
    ] {
        let sig = generate_sine(440.0, from_hz, 60.0, 0.5);
        // Warm cache
        let _ = resample_mono(&sig, from_hz, to_hz).unwrap();
        let (out, allocs, bytes, ms) =
            measure_allocs(|| resample_mono(&sig, from_hz, to_hz).unwrap());
        assert_eq!(out.len(), expected_resampled_len(sig.len(), from_hz, to_hz));
        println!(
            "[perf] resample 60s {from_hz}->{to_hz} (warm): {ms:.2} ms, out_len={}, allocs={allocs}, bytes={bytes}",
            out.len()
        );
        assert!(
            allocs <= 1,
            "expected <= 1 allocation on warm {from_hz}->{to_hz}, got {allocs}"
        );
    }
}
