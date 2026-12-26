use std::f32::consts::PI;
use std::path::Path;

use rumlx_audio_io::{
    AudioIoError, CohereMelExtractor, MelConfig, MonoResampler, ResamplerKind, WavStreamHeader,
    cohere_hann_window, cohere_mel_filterbank_csr, cohere_mel_filterbank_f32,
    compute_log_mel_spectrogram, decode_audio_bytes, decode_audio_bytes_mono_bounded,
    decode_to_mono_resampled_bounded, decode_vec_to_mono_resampled_bounded, encode_pcm16_chunk,
    encode_wav_pcm16, encode_wav_pcm16_with_channels, expected_resampled_len,
    generate_gaussian_dither, into_resampled_mono, is_rational_fft_fast_path,
    matches_cohere_spectral_layout, padded_hann_window, probe_audio_mono_sample_count_bounded,
    raw_sample_cap_for_target, resample_mono, slaney_mel_filterbank_dense_and_csr,
    slaney_mel_filterbank_f32, to_mono,
};

fn generate_sine(freq_hz: f32, sample_rate: u32, duration_secs: f32, amp: f32) -> Vec<f32> {
    let n = (sample_rate as f32 * duration_secs).round() as usize;
    (0..n)
        .map(|i| {
            let t = i as f32 / sample_rate as f32;
            amp * (2.0 * PI * freq_hz * t).sin()
        })
        .collect()
}

/// Find the dominant frequency in `[min_hz, max_hz]` via exact Goertzel / DFT magnitude scan
/// at `step_hz` resolution (pure Rust, zero external test deps).
fn dominant_frequency_hz(samples: &[f32], sample_rate: u32, min_hz: f32, max_hz: f32) -> f32 {
    let sr = sample_rate as f64;
    let n = samples.len();
    let mut best_freq = min_hz;
    let mut best_power = -1.0_f64;

    // Coarse 1 Hz scan, then fine 0.25 Hz refinement.
    let mut freq = min_hz as f64;
    while freq <= max_hz as f64 {
        let power = dft_bin_power(samples, sr, freq, n);
        if power > best_power {
            best_power = power;
            best_freq = freq as f32;
        }
        freq += 1.0;
    }

    let refine_start = (f64::from(best_freq) - 1.5).max(f64::from(min_hz));
    let refine_end = (f64::from(best_freq) + 1.5).min(f64::from(max_hz));
    let mut f = refine_start;
    while f <= refine_end {
        let power = dft_bin_power(samples, sr, f, n);
        if power > best_power {
            best_power = power;
            best_freq = f as f32;
        }
        f += 0.25;
    }

    best_freq
}

fn dft_bin_power(samples: &[f32], sr: f64, freq_hz: f64, n: usize) -> f64 {
    let omega = 2.0 * std::f64::consts::PI * freq_hz / sr;
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    for (i, &s) in samples.iter().take(n).enumerate() {
        let angle = omega * (i as f64);
        let v = f64::from(s);
        re += v * angle.cos();
        im -= v * angle.sin();
    }
    re * re + im * im
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

#[test]
fn test_wav_roundtrip_and_resample_48k_to_16k() {
    let src_48k = generate_sine(440.0, 48_000, 1.0, 0.8);
    assert_eq!(src_48k.len(), 48_000);

    let wav_bytes = encode_wav_pcm16(&src_48k, 48_000);
    assert_eq!(wav_bytes.len(), 44 + 48_000 * 2);

    // Decode with explicit hint and without hint.
    let decoded = decode_audio_bytes(&wav_bytes, Some("wav")).expect("decode wav with hint");
    let decoded_no_hint = decode_audio_bytes(&wav_bytes, None).expect("decode wav without hint");
    assert_eq!(decoded, decoded_no_hint);
    assert_eq!(decoded.sample_rate, 48_000);
    assert_eq!(decoded.channels, 1);
    assert_eq!(decoded.samples.len(), 48_000);

    let max_err = src_48k
        .iter()
        .zip(decoded.samples.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_err < 1e-4,
        "PCM16 WAV roundtrip max error too high: {max_err}"
    );

    let mono_48k = to_mono(&decoded);
    let resampled_16k = resample_mono(&mono_48k, 48_000, 16_000).expect("resample 48k->16k");
    assert_eq!(resampled_16k.len(), 16_000);

    // Verify RMS preservation (skipping slight edge taper from FIR boundary).
    let inner_rms = rms(&resampled_16k[400..15_600]);
    let expected_rms = 0.8 / 2.0_f32.sqrt();
    assert!(
        (inner_rms - expected_rms).abs() < 0.02,
        "resampled RMS {inner_rms} deviated from expected {expected_rms}"
    );

    // Verify dominant frequency is 440 Hz.
    let peak_hz = dominant_frequency_hz(&resampled_16k, 16_000, 100.0, 2000.0);
    assert!(
        (peak_hz - 440.0).abs() <= 1.0,
        "expected peak ~440 Hz, got {peak_hz} Hz"
    );
}

#[test]
fn test_stereo_wav_decode_and_to_mono() {
    let left = generate_sine(440.0, 16_000, 0.25, 0.6);
    let right = generate_sine(440.0, 16_000, 0.25, 0.2);
    let mut interleaved = Vec::with_capacity(left.len() * 2);
    for (&l, &r) in left.iter().zip(right.iter()) {
        interleaved.push(l);
        interleaved.push(r);
    }

    let wav = encode_wav_pcm16_with_channels(&interleaved, 16_000, 2);
    let decoded = decode_audio_bytes(&wav, Some(".WAV")).expect("decode stereo wav");
    assert_eq!(decoded.sample_rate, 16_000);
    assert_eq!(decoded.channels, 2);
    assert_eq!(decoded.num_frames(), left.len());

    let mono = to_mono(&decoded);
    assert_eq!(mono.len(), left.len());
    for (i, &m) in mono.iter().enumerate() {
        let expected = 0.5 * (left[i] + right[i]);
        assert!(
            (m - expected).abs() < 2e-4,
            "stereo->mono mismatch at {i}: got {m}, expected {expected}"
        );
    }
}

#[test]
fn test_resample_asr_and_tts_rates_and_edge_cases() {
    // Cover TTS (Fish Drama 3: 44.1 kHz) and ASR (Cohere: 16 kHz) rate conversions.
    for &(from_hz, to_hz) in &[
        (24_000u32, 44_100u32),
        (44_100u32, 16_000u32),
        (16_000u32, 44_100u32),
        (48_000u32, 44_100u32),
        (24_000u32, 16_000u32),
    ] {
        let sig = generate_sine(440.0, from_hz, 0.5, 0.7);
        let out = resample_mono(&sig, from_hz, to_hz).expect("resample failed");
        let expected_len = (to_hz / 2) as usize;
        assert_eq!(
            out.len(),
            expected_len,
            "length mismatch for {from_hz}->{to_hz}"
        );
        let peak_hz = dominant_frequency_hz(&out, to_hz, 200.0, 1000.0);
        assert!(
            (peak_hz - 440.0).abs() <= 2.0,
            "frequency mismatch for {from_hz}->{to_hz}: got {peak_hz} Hz"
        );
    }

    // Identity, empty, short, and invalid rate checks.
    let short = vec![0.1_f32; 17];
    assert_eq!(resample_mono(&short, 16_000, 16_000).unwrap(), short);
    assert!(resample_mono(&[], 48_000, 16_000).unwrap().is_empty());
    let short_resampled = resample_mono(&short, 24_000, 44_100).unwrap();
    assert!(!short_resampled.is_empty());
    assert!(short_resampled.iter().all(|v| v.is_finite()));

    assert!(matches!(
        resample_mono(&short, 0, 16_000),
        Err(AudioIoError::InvalidSampleRate(0))
    ));
    assert!(matches!(
        resample_mono(&short, 16_000, 0),
        Err(AudioIoError::InvalidSampleRate(0))
    ));
}

#[test]
fn test_log_mel_128_bins_matches_cohere_shape() {
    let cfg = MelConfig::cohere_asr_v2();
    assert_eq!(cfg.sample_rate, 16_000);
    assert_eq!(cfg.n_fft, 512);
    assert_eq!(cfg.win_length, 400);
    assert_eq!(cfg.hop_length, 160);
    assert_eq!(cfg.n_mels, 128);
    assert_eq!(cfg.fmin, 0.0);
    assert_eq!(cfg.fmax, 8_000.0);
    assert!((cfg.preemph - 0.97).abs() < 1e-6);
    assert!((cfg.dither - 1e-5).abs() < 1e-9);

    // 1.0s chirp across 200 Hz -> 4000 Hz so every mel bin has temporal variance.
    let n = 16_000usize;
    let chirp: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            let phase = 2.0 * PI * (200.0 * t + 1900.0 * t * t);
            0.5 * phase.sin()
        })
        .collect();

    let (mel, frames, n_mels) = compute_log_mel_spectrogram(&chirp, &cfg);
    assert_eq!(frames, 100);
    assert_eq!(n_mels, 128);
    assert_eq!(mel.len(), frames * n_mels);
    assert!(mel.iter().all(|v| v.is_finite()));

    // Check per-feature zero-mean and unit unbiased-std normalization across frames.
    for m in 0..n_mels {
        let mut sum = 0.0_f64;
        for t in 0..frames {
            sum += f64::from(mel[t * n_mels + m]);
        }
        let mean = sum / frames as f64;
        assert!(
            mean.abs() < 1e-4,
            "mel bin {m} mean not zero after normalization: {mean}"
        );

        let mut sq = 0.0_f64;
        for t in 0..frames {
            let d = f64::from(mel[t * n_mels + m]) - mean;
            sq += d * d;
        }
        let std = (sq / (frames - 1) as f64).sqrt();
        assert!(
            (std - 1.0).abs() < 1e-3,
            "mel bin {m} unbiased std not ~1.0: {std}"
        );
    }

    // Silence must stay completely finite for both dither=0 and dither=1e-5.
    let silence = vec![0.0_f32; 16_000];
    let (mel_sil, f_sil, m_sil) = compute_log_mel_spectrogram(&silence, &cfg);
    assert_eq!((f_sil, m_sil), (100, 128));
    assert!(mel_sil.iter().all(|v| v.is_finite()));

    let mut cfg_no_dither = cfg.clone();
    cfg_no_dither.dither = 0.0;
    let (mel_sil_zero, _, _) = compute_log_mel_spectrogram(&silence, &cfg_no_dither);
    assert!(mel_sil_zero.iter().all(|&v| v.is_finite() && v == 0.0));
}

#[test]
fn test_real_en_woman_wav_decode_and_cohere_mel() {
    let wav_path = Path::new(
        "/Volumes/DFBBDISK/ai/local/rumlx/3rd/mlx-audio/examples/voice_prompts/en_woman.wav",
    );
    assert!(
        wav_path.exists(),
        "expected real voice prompt sample at {}",
        wav_path.display()
    );

    let bytes = std::fs::read(wav_path).expect("read en_woman.wav");
    let decoded = decode_audio_bytes(&bytes, Some("wav")).expect("decode en_woman.wav");
    assert_eq!(decoded.sample_rate, 24_000);
    assert_eq!(decoded.channels, 1);
    assert_eq!(decoded.num_frames(), 426_240);

    let mono_24k = to_mono(&decoded);
    assert!(rms(&mono_24k) > 0.01, "en_woman.wav should be non-silent");

    // 1) ASR path: resample 24 kHz -> 16 kHz and compute 128-bin Cohere log-Mel.
    let mono_16k = resample_mono(&mono_24k, decoded.sample_rate, 16_000).expect("resample 24k->16k");
    assert_eq!(mono_16k.len(), 284_160);

    let cfg = MelConfig::cohere_asr_v2();
    let (mel, frames, n_mels) = compute_log_mel_spectrogram(&mono_16k, &cfg);
    assert_eq!(frames, 284_160 / 160); // 1776 frames (~17.76s)
    assert_eq!(n_mels, 128);
    assert_eq!(mel.len(), frames * n_mels);
    assert!(mel.iter().all(|v| v.is_finite()));

    // Verify per-feature normalization on real speech across all 128 mel bins.
    for m in 0..n_mels {
        let mean: f64 = (0..frames)
            .map(|t| f64::from(mel[t * n_mels + m]))
            .sum::<f64>()
            / frames as f64;
        let var: f64 = (0..frames)
            .map(|t| {
                let d = f64::from(mel[t * n_mels + m]) - mean;
                d * d
            })
            .sum::<f64>()
            / (frames - 1) as f64;
        assert!(mean.abs() < 1e-4, "real speech mel bin {m} mean={mean}");
        assert!(
            (var.sqrt() - 1.0).abs() < 1e-3,
            "real speech mel bin {m} std={}",
            var.sqrt()
        );
    }

    // 2) TTS reference cloning path (Fish Drama 3 DAC @ 44.1 kHz): 24 kHz -> 44.1 kHz.
    let mono_44k =
        resample_mono(&mono_24k, decoded.sample_rate, 44_100).expect("resample 24k->44.1k");
    assert_eq!(mono_44k.len(), 783_216);
    assert!(mono_44k.iter().all(|v| v.is_finite()));
    assert!((rms(&mono_44k) - rms(&mono_24k)).abs() < 0.01);
}

#[test]
fn test_wav_stream_header_and_pcm16_chunks() {
    let hdr = WavStreamHeader::new(44_100, 1);
    assert_eq!(&hdr[0..4], b"RIFF");
    assert_eq!(u32::from_le_bytes(hdr[4..8].try_into().unwrap()), u32::MAX);
    assert_eq!(&hdr[8..12], b"WAVE");
    assert_eq!(&hdr[12..16], b"fmt ");
    assert_eq!(u32::from_le_bytes(hdr[16..20].try_into().unwrap()), 16);
    assert_eq!(u16::from_le_bytes(hdr[20..22].try_into().unwrap()), 1); // PCM
    assert_eq!(u16::from_le_bytes(hdr[22..24].try_into().unwrap()), 1); // mono
    assert_eq!(u32::from_le_bytes(hdr[24..28].try_into().unwrap()), 44_100);
    assert_eq!(
        u32::from_le_bytes(hdr[28..32].try_into().unwrap()),
        44_100 * 2
    );
    assert_eq!(u16::from_le_bytes(hdr[32..34].try_into().unwrap()), 2); // block_align
    assert_eq!(u16::from_le_bytes(hdr[34..36].try_into().unwrap()), 16); // bits_per_sample
    assert_eq!(&hdr[36..40], b"data");
    assert_eq!(u32::from_le_bytes(hdr[40..44].try_into().unwrap()), u32::MAX);

    let stereo_hdr = WavStreamHeader::new(24_000, 2);
    assert_eq!(
        u16::from_le_bytes(stereo_hdr[22..24].try_into().unwrap()),
        2
    );
    assert_eq!(
        u32::from_le_bytes(stereo_hdr[24..28].try_into().unwrap()),
        24_000
    );
    assert_eq!(
        u32::from_le_bytes(stereo_hdr[28..32].try_into().unwrap()),
        24_000 * 4
    );
    assert_eq!(
        u16::from_le_bytes(stereo_hdr[32..34].try_into().unwrap()),
        4
    );

    // Test PCM16 chunk clamping and non-finite sanitization.
    let samples = [0.0_f32, 1.0, -1.0, 2.5, -2.5, f32::NAN, f32::INFINITY, 0.5];
    let pcm = encode_pcm16_chunk(&samples);
    assert_eq!(pcm.len(), samples.len() * 2);
    let i16s: Vec<i16> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| i16::from_le_bytes(b))
        .collect();
    assert_eq!(i16s, vec![0, 32767, -32767, 32767, -32767, 0, 0, 16384]);

    // Verify a streamed WAV (WavStreamHeader + multiple encode_pcm16_chunk) is decodable by symphonia.
    let tone = generate_sine(440.0, 24_000, 0.1, 0.5);
    let mut streamed = Vec::new();
    streamed.extend_from_slice(&WavStreamHeader::new(24_000, 1));
    streamed.extend_from_slice(&encode_pcm16_chunk(&tone[..1200]));
    streamed.extend_from_slice(&encode_pcm16_chunk(&tone[1200..]));

    let decoded = decode_audio_bytes(&streamed, Some("wav"))
        .expect("symphonia should decode streaming WAV header + PCM16 chunks");
    assert_eq!(decoded.sample_rate, 24_000);
    assert_eq!(decoded.channels, 1);
    assert_eq!(decoded.samples.len(), tone.len());
}

#[test]
fn test_log_mel_matches_cohere_audio_frontend_numerically() {
    // Verify MelConfig::cohere_asr_v2() matches the real checkpoint processor_config.json.
    let proc_cfg_path =
        Path::new("/Volumes/DFBBDISK/ai/local/models/cohere-transcribe-2.0-8bit/processor_config.json");
    if proc_cfg_path.exists() {
        let raw = std::fs::read_to_string(proc_cfg_path).expect("read processor_config.json");
        let json: serde_json::Value =
            serde_json::from_str(&raw).expect("parse processor_config.json");
        let fe = &json["feature_extractor"];
        let cfg = MelConfig::cohere_asr_v2();
        assert_eq!(cfg.n_mels, fe["feature_size"].as_u64().unwrap() as usize);
        assert_eq!(cfg.sample_rate, fe["sampling_rate"].as_u64().unwrap() as u32);
        assert_eq!(cfg.n_fft, fe["n_fft"].as_u64().unwrap() as usize);
        assert_eq!(cfg.win_length, fe["win_length"].as_u64().unwrap() as usize);
        assert_eq!(cfg.hop_length, fe["hop_length"].as_u64().unwrap() as usize);
        assert!((f64::from(cfg.preemph) - fe["preemphasis"].as_f64().unwrap()).abs() < 1e-6);
        assert!((f64::from(cfg.dither) - fe["dither"].as_f64().unwrap()).abs() < 1e-9);
    }

    // Exact golden values from verbatim CohereAudioFrontend (dither = 0.0) on
    // 0.5s (8000 samples @ 16 kHz) chirp: 0.5 * sin(2*pi*(200*t + 1900*t^2)).
    let n = 8_000usize;
    let chirp: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            0.5 * (2.0 * PI * (200.0 * t + 1900.0 * t * t)).sin()
        })
        .collect();

    let mut cfg = MelConfig::cohere_asr_v2();
    cfg.dither = 0.0;
    let (mel, frames, n_mels) = compute_log_mel_spectrogram(&chirp, &cfg);
    assert_eq!((frames, n_mels), (50, 128));

    let golden = [
        (0usize, 0usize, 5.2245345_f32),
        (0, 10, 2.7055056_f32),
        (10, 20, 1.8904964_f32),
        (25, 42, 1.0048715_f32),
        (25, 64, -0.5976128_f32),
        (49, 100, 4.505_051_f32),
        (49, 127, 4.185_692_f32),
    ];
    for (f, m, expected) in golden {
        let got = mel[f * n_mels + m];
        assert!(
            (got - expected).abs() < 1e-4,
            "CohereAudioFrontend parity mismatch at ({f}, {m}): got {got}, expected {expected}"
        );
    }

    let l2 = mel
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    assert!(
        (l2 - 79.195587).abs() < 1e-3,
        "CohereAudioFrontend parity L2 mismatch: got {l2}"
    );
}

#[test]
fn test_decode_error_handling() {
    assert!(matches!(
        decode_audio_bytes(&[], None),
        Err(AudioIoError::EmptyInput)
    ));
    assert!(matches!(
        decode_audio_bytes(b"not an audio file at all", Some("wav")),
        Err(AudioIoError::UnsupportedFormat(_))
    ));
}

#[test]
fn test_decode_audio_bytes_mono_bounded_in_place_and_enforces_limit() {
    // 1. Mono WAV: bounded decode matches unbounded bit-for-bit at exact limit
    let mono_src = generate_sine(440.0, 16_000, 0.5, 0.7);
    assert_eq!(mono_src.len(), 8_000);
    let mono_wav = encode_wav_pcm16(&mono_src, 16_000);

    let unbounded_mono = to_mono(&decode_audio_bytes(&mono_wav, Some("wav")).unwrap());
    let (bounded_mono, sr) =
        decode_audio_bytes_mono_bounded(&mono_wav, Some("wav"), 8_000).expect("exact limit passes");
    assert_eq!(sr, 16_000);
    assert_eq!(bounded_mono, unbounded_mono);

    let err = decode_audio_bytes_mono_bounded(&mono_wav, Some("wav"), 7_999)
        .expect_err("must reject when mono samples exceed max_mono_samples");
    assert!(
        matches!(
            err,
            AudioIoError::DurationLimitExceeded {
                actual_samples,
                max_samples: 7_999,
                sample_rate: 16_000,
            } if actual_samples > 7_999
        ),
        "unexpected error: {err:?}"
    );

    // 2. Stereo WAV: in-place mono mixdown counts MONO frames (8_000), not interleaved (16_000)
    let left = generate_sine(440.0, 16_000, 0.5, 0.6);
    let right = generate_sine(880.0, 16_000, 0.5, 0.2);
    let mut interleaved = Vec::with_capacity(left.len() * 2);
    for (&l, &r) in left.iter().zip(right.iter()) {
        interleaved.push(l);
        interleaved.push(r);
    }
    let stereo_wav = encode_wav_pcm16_with_channels(&interleaved, 16_000, 2);

    let unbounded_stereo_mono = to_mono(&decode_audio_bytes(&stereo_wav, Some("wav")).unwrap());
    let (bounded_stereo_mono, stereo_sr) =
        decode_audio_bytes_mono_bounded(&stereo_wav, Some("wav"), 8_000)
            .expect("stereo WAV with 8000 frames must pass 8000 mono-sample bound");
    assert_eq!(stereo_sr, 16_000);
    assert_eq!(bounded_stereo_mono, unbounded_stereo_mono);

    let stereo_err = decode_audio_bytes_mono_bounded(&stereo_wav, Some("wav"), 4_000)
        .expect_err("stereo WAV exceeding 4000 mono frames must abort immediately");
    assert!(matches!(
        stereo_err,
        AudioIoError::DurationLimitExceeded {
            max_samples: 4_000,
            sample_rate: 16_000,
            ..
        }
    ));

    // 3. Streaming WAV (u32::MAX RIFF header length): packet-level check accepts actual <= limit
    //    and rejects actual > limit without falsely trusting the header sentinel.
    let tone = generate_sine(440.0, 24_000, 0.1, 0.5);
    assert_eq!(tone.len(), 2_400);
    let mut streamed = Vec::new();
    streamed.extend_from_slice(&WavStreamHeader::new(24_000, 1));
    streamed.extend_from_slice(&encode_pcm16_chunk(&tone));

    let (stream_mono, stream_sr) = decode_audio_bytes_mono_bounded(&streamed, Some("wav"), 2_400)
        .expect("streaming WAV within actual sample bound must succeed");
    assert_eq!(stream_sr, 24_000);
    assert_eq!(stream_mono.len(), 2_400);

    assert!(matches!(
        decode_audio_bytes_mono_bounded(&streamed, Some("wav"), 2_399),
        Err(AudioIoError::DurationLimitExceeded {
            max_samples: 2_399,
            sample_rate: 24_000,
            ..
        })
    ));
}

#[test]
fn test_into_resampled_mono_zero_copy_and_target_bounded_decode() {
    // 1. Zero-copy proof when from_hz == to_hz (exact same allocation pointer & capacity)
    let owned = generate_sine(440.0, 16_000, 0.25, 0.5);
    let orig_ptr = owned.as_ptr();
    let orig_cap = owned.capacity();
    let orig_len = owned.len();

    let same_rate = into_resampled_mono(owned, 16_000, 16_000).expect("identity resample");
    assert_eq!(same_rate.as_ptr(), orig_ptr, "from_hz == to_hz must not reallocate or copy");
    assert_eq!(same_rate.capacity(), orig_cap);
    assert_eq!(same_rate.len(), orig_len);

    // 2. Resampling path matches resample_mono bit-for-bit
    let src_48k = generate_sine(440.0, 48_000, 0.25, 0.5);
    let expected_16k = resample_mono(&src_48k, 48_000, 16_000).unwrap();
    let owned_16k = into_resampled_mono(src_48k, 48_000, 16_000).unwrap();
    assert_eq!(owned_16k, expected_16k);

    // 3. Target-rate bounded decode catches upsampling duration overflow during decode
    //    (2.0s @ 16 kHz = 32,000 raw samples < 44,100 raw, but 88,200 @ 44.1 kHz > 44,100 target!)
    let two_sec_16k = generate_sine(440.0, 16_000, 2.0, 0.4);
    let two_sec_16k_wav = encode_wav_pcm16(&two_sec_16k, 16_000);
    let err = decode_to_mono_resampled_bounded(&two_sec_16k_wav, Some("wav"), 44_100, 44_100, 132_300)
        .expect_err("2.0s @ 16 kHz must be rejected against 1.0s @ 44.1 kHz target cap");
    assert!(matches!(
        err,
        AudioIoError::DurationLimitExceeded {
            max_samples: 44_100,
            sample_rate: 44_100,
            ..
        }
    ));

    // Zero-allocation probe enforces the exact same target duration bound
    assert!(matches!(
        probe_audio_mono_sample_count_bounded(&two_sec_16k_wav, Some("wav"), 44_100, 44_100, 132_300),
        Err(AudioIoError::DurationLimitExceeded {
            max_samples: 44_100,
            sample_rate: 44_100,
            ..
        })
    ));

    // 1.0s @ 48 kHz downsampled to 44.1 kHz (48,000 raw -> 44,100 target) passes 1.0s target cap
    let one_sec_48k = generate_sine(440.0, 48_000, 1.0, 0.4);
    let one_sec_48k_wav = encode_wav_pcm16(&one_sec_48k, 48_000);
    let (probed_len, probed_sr) =
        probe_audio_mono_sample_count_bounded(&one_sec_48k_wav, Some("wav"), 44_100, 44_100, 132_300)
            .expect("1.0s @ 48 kHz must pass 1.0s @ 44.1 kHz target cap");
    assert_eq!((probed_len, probed_sr), (44_100, 48_000));

    let resampled_44k =
        decode_to_mono_resampled_bounded(&one_sec_48k_wav, Some("wav"), 44_100, 44_100, 132_300)
            .expect("1.0s @ 48 kHz bounded decode+resample must succeed");
    assert_eq!(resampled_44k.len(), 44_100);
}

#[test]
fn test_cohere_mel_extractor_parity_exports_and_concurrency() {
    // 1. Verify exported GPU-ready Hann window and Slaney mel filterbank matrices.
    let win = cohere_hann_window();
    assert_eq!(win.len(), 512);
    assert!(std::ptr::eq(
        win.as_ptr(),
        CohereMelExtractor::global_default().hann_window().as_ptr()
    ));
    assert_eq!(win, padded_hann_window(400, 512).as_slice());
    assert!(win[..56].iter().all(|&v| v == 0.0));
    assert!(win[456..].iter().all(|&v| v == 0.0));
    assert!((win[256] - 1.0).abs() < 1e-4, "Hann peak should be ~1.0");
    for i in 0..256 {
        assert!(
            (win[i] - win[511 - i]).abs() < 1e-6,
            "padded Hann window must be symmetric at {i}"
        );
    }

    let fb = cohere_mel_filterbank_f32();
    assert_eq!(fb.len(), 128 * 257);
    assert!(std::ptr::eq(
        fb.as_ptr(),
        CohereMelExtractor::global_default()
            .mel_filterbank_f32()
            .as_ptr()
    ));
    let cfg = MelConfig::cohere_asr_v2();
    assert_eq!(fb, slaney_mel_filterbank_f32(&cfg).as_slice());
    assert!(fb.iter().all(|&v| v.is_finite() && v >= 0.0));
    for m in 0..128 {
        let row_sum: f32 = fb[m * 257..(m + 1) * 257].iter().sum();
        assert!(row_sum > 0.0, "mel bin {m} filterbank row must be non-zero");
    }

    // 2. Verify CohereMelExtractor (extract / extract_mut / extract_into) and global
    //    compute_log_mel_spectrogram match an independent uncached reference implementation
    //    (original pre-optimization algorithm) within < 1e-6 across chirp, silence, and real speech.
    fn reference_uncached_cohere_log_mel(mono_16k: &[f32], cfg: &MelConfig) -> (Vec<f32>, usize, usize) {
        use rustfft::FftPlanner;
        use rustfft::num_complex::Complex;
        use std::f64::consts::PI as PI64;

        let seq_len = mono_16k.len() / cfg.hop_length;
        if seq_len == 0 {
            return (Vec::new(), 0, cfg.n_mels);
        }
        let n = mono_16k.len();
        let mut pre = Vec::with_capacity(n);
        if cfg.dither > 0.0 {
            let mut state = (n as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut next_u = || -> f64 {
                let mut z = state;
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                let v = ((z ^ (z >> 31)) >> 11) as f64 + 0.5;
                v / ((1u64 << 53) as f64)
            };
            let dither_f64 = f64::from(cfg.dither);
            let mut i = 0usize;
            while i < n {
                let u1 = next_u();
                let u2 = next_u();
                let r = (-2.0 * u1.ln()).sqrt();
                let theta = 2.0 * PI64 * u2;
                pre.push(mono_16k[i] + (r * theta.cos() * dither_f64) as f32);
                i += 1;
                if i < n {
                    pre.push(mono_16k[i] + (r * theta.sin() * dither_f64) as f32);
                    i += 1;
                }
            }
        } else {
            pre.extend_from_slice(mono_16k);
        }
        if cfg.preemph > 0.0 && n > 1 {
            let mut prev = pre[0];
            for s in pre.iter_mut().skip(1) {
                let cur = *s;
                *s = cur - cfg.preemph * prev;
                prev = cur;
            }
        }

        let window = padded_hann_window(cfg.win_length, cfg.n_fft);
        let fb_dense = slaney_mel_filterbank_f32(cfg);
        let pad = cfg.n_fft / 2;
        let n_freqs = cfg.n_fft / 2 + 1;
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(cfg.n_fft);
        let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); cfg.n_fft];
        let mut scratch = vec![Complex::new(0.0_f32, 0.0_f32); fft.get_inplace_scratch_len()];
        let mut power = vec![0.0_f32; n_freqs];
        let mut mel_mt = vec![0.0_f32; cfg.n_mels * seq_len];

        for t in 0..seq_len {
            let frame_start = t * cfg.hop_length;
            for (k, (&win_w, slot)) in window.iter().zip(fft_buf.iter_mut()).enumerate() {
                let padded_idx = frame_start + k;
                let sample = if padded_idx >= pad && padded_idx < pad + n {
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
            for m in 0..cfg.n_mels {
                let row = &fb_dense[m * n_freqs..(m + 1) * n_freqs];
                let mut acc = 0.0_f32;
                for (&w, &p) in row.iter().zip(power.iter()) {
                    acc += w * p;
                }
                mel_mt[m * seq_len + t] = (acc + 1.0_f32 / 16_777_216.0).ln();
            }
        }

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
            let denom = var.sqrt() + 1e-5;
            for (t, &v) in row.iter().enumerate() {
                out[t * cfg.n_mels + m] = ((f64::from(v) - mean) / denom) as f32;
            }
        }
        (out, seq_len, cfg.n_mels)
    }

    let chirp: Vec<f32> = (0..16_000usize)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            0.5 * (2.0 * PI * (200.0 * t + 1900.0 * t * t)).sin()
        })
        .collect();

    let (orig_ref_mel, orig_frames, orig_bins) = reference_uncached_cohere_log_mel(&chirp, &cfg);
    let (ref_mel, ref_frames, ref_bins) = compute_log_mel_spectrogram(&chirp, &cfg);
    assert_eq!((ref_frames, ref_bins), (orig_frames, orig_bins));

    let mut extractor = CohereMelExtractor::cohere_asr_v2();
    assert_eq!(extractor.n_freqs(), 257);
    assert_eq!(extractor.fft().len(), 512);

    let (shared_mel, f1, m1) = extractor.extract(&chirp);
    let (mut_mel, f2, m2) = extractor.extract_mut(&chirp);
    let mut into_mel = Vec::new();
    let (f3, m3) = extractor.extract_into(&chirp, &mut into_mel);
    // Second call reusing `into_mel` with a different length verifies proper resize/clear.
    let (f4, m4) = extractor.extract_into(&chirp[..8_000], &mut into_mel);
    assert_eq!((f4, m4), (50, 128));
    assert_eq!(into_mel.len(), 50 * 128);
    let (f5, m5) = extractor.extract_into(&chirp, &mut into_mel);

    assert_eq!((f1, m1), (ref_frames, ref_bins));
    assert_eq!((f2, m2), (ref_frames, ref_bins));
    assert_eq!((f3, m3), (ref_frames, ref_bins));
    assert_eq!((f5, m5), (ref_frames, ref_bins));

    for (label, cand) in [
        ("compute_log_mel_spectrogram", &ref_mel),
        ("extract", &shared_mel),
        ("extract_mut", &mut_mel),
        ("extract_into", &into_mel),
    ] {
        let max_diff = orig_ref_mel
            .iter()
            .zip(cand.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-6,
            "CohereMelExtractor::{label} deviated from uncached reference: max_diff={max_diff}"
        );
    }

    // Also verify dither=0.0 hits the fast layout path and matches the uncached reference < 1e-6.
    let mut cfg_no_dither = cfg.clone();
    cfg_no_dither.dither = 0.0;
    let (orig_nd_mel, _, _) = reference_uncached_cohere_log_mel(&chirp, &cfg_no_dither);
    let (mel_nd_global, _, _) = compute_log_mel_spectrogram(&chirp, &cfg_no_dither);
    let mut ext_nd = CohereMelExtractor::new(cfg_no_dither);
    let (mel_nd_local, _, _) = ext_nd.extract_mut(&chirp);
    let nd_diff = orig_nd_mel
        .iter()
        .zip(mel_nd_global.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(nd_diff < 1e-6, "dither=0 global parity mismatch: {nd_diff}");
    assert_eq!(mel_nd_global, mel_nd_local);

    // Verify real speech (en_woman.wav resampled to 16kHz) matches uncached reference < 1e-6.
    let wav_path = Path::new(
        "/Volumes/DFBBDISK/ai/local/rumlx/3rd/mlx-audio/examples/voice_prompts/en_woman.wav",
    );
    if wav_path.exists() {
        let bytes = std::fs::read(wav_path).expect("read en_woman.wav");
        let decoded = decode_audio_bytes(&bytes, Some("wav")).expect("decode en_woman.wav");
        let mono_16k = resample_mono(&to_mono(&decoded), decoded.sample_rate, 16_000).unwrap();
        let (speech_ref, sf, sm) = reference_uncached_cohere_log_mel(&mono_16k, &cfg);
        let (speech_opt, sf2, sm2) = extractor.extract_mut(&mono_16k);
        assert_eq!((sf, sm), (sf2, sm2));
        let speech_diff = speech_ref
            .iter()
            .zip(speech_opt.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        println!("[parity] en_woman.wav CohereMelExtractor vs uncached reference max_abs_diff = {speech_diff:.3e}");
        assert!(
            speech_diff < 1e-6,
            "real speech CohereMelExtractor diff too high: {speech_diff}"
        );
    }

    // Custom non-default MelConfig works cleanly through both compute_log_mel_spectrogram and CohereMelExtractor.
    let custom_cfg = MelConfig {
        sample_rate: 16_000,
        n_fft: 256,
        hop_length: 80,
        win_length: 200,
        n_mels: 64,
        fmin: 0.0,
        fmax: 8_000.0,
        dither: 0.0,
        preemph: 0.97,
    };
    let (c_fn, cf, cm) = compute_log_mel_spectrogram(&chirp, &custom_cfg);
    let c_ext = CohereMelExtractor::new(custom_cfg);
    let (c_ex, cf2, cm2) = c_ext.extract(&chirp);
    assert_eq!((cf, cm), (200, 64));
    assert_eq!((cf2, cm2), (200, 64));
    assert_eq!(c_fn, c_ex);

    // 3. Multi-threaded contention safety on global OnceLock extractor.
    let chirp_arc = std::sync::Arc::new(chirp);
    let ref_arc = std::sync::Arc::new(ref_mel);
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let input = std::sync::Arc::clone(&chirp_arc);
            let expected = std::sync::Arc::clone(&ref_arc);
            std::thread::spawn(move || {
                for _ in 0..8 {
                    let (got, frames, bins) =
                        CohereMelExtractor::global_default().extract(&input);
                    assert_eq!((frames, bins), (100, 128));
                    let diff = got
                        .iter()
                        .zip(expected.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(diff < 1e-6, "concurrent extract mismatch: {diff}");
                }
            })
        })
        .collect();
    for h in handles {
        h.join().expect("worker thread panicked");
    }
}

#[test]
fn test_rational_fft_fast_path_antialiasing_impulse_and_sinc_fallback() {
    // 1. Verify rational fast-path dispatch table.
    for &(from_hz, to_hz) in &[
        (48_000u32, 16_000u32),
        (44_100, 16_000),
        (24_000, 16_000),
        (32_000, 16_000),
        (16_000, 44_100),
        (24_000, 44_100),
        (48_000, 44_100),
        (44_100, 48_000),
        (22_050, 16_000),
        (8_000, 16_000),
    ] {
        assert!(
            is_rational_fft_fast_path(from_hz, to_hz),
            "expected {from_hz}->{to_hz} to use FftFixedInOut fast path"
        );
        let r = MonoResampler::new(from_hz, to_hz).expect("construct rational resampler");
        assert_eq!(r.kind(), ResamplerKind::FftRational);
        assert_eq!((r.from_hz(), r.to_hz()), (from_hz, to_hz));
    }

    assert!(!is_rational_fft_fast_path(16_000, 16_000));
    assert_eq!(
        MonoResampler::new(16_000, 16_000).unwrap().kind(),
        ResamplerKind::Identity
    );

    assert!(!is_rational_fft_fast_path(44_101, 16_000));
    let mut non_smooth = MonoResampler::new(44_101, 16_000).expect("construct sinc fallback");
    assert_eq!(non_smooth.kind(), ResamplerKind::Sinc);

    // 2. Anti-aliasing quality on 48kHz -> 16kHz:
    //    1 kHz passband tone + 12 kHz stopband tone (would alias to 4 kHz without anti-aliasing).
    let n = 48_000usize;
    let two_tone: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f64 / 48_000.0;
            (0.5 * (2.0 * std::f64::consts::PI * 1_000.0 * t).sin()
                + 0.5 * (2.0 * std::f64::consts::PI * 12_000.0 * t).sin()) as f32
        })
        .collect();
    let down_16k = resample_mono(&two_tone, 48_000, 16_000).expect("48k->16k anti-alias");
    assert_eq!(down_16k.len(), 16_000);

    // Evaluate DFT power on the steady-state interior [1000..15000].
    let interior = &down_16k[1_000..15_000];
    let passband_power = dft_bin_power(interior, 16_000.0, 1_000.0, interior.len());
    let alias_power = dft_bin_power(interior, 16_000.0, 4_000.0, interior.len());
    let rejection_db = 10.0 * (passband_power / alias_power.max(1e-30)).log10();
    println!("[anti-alias] 48k->16k 12kHz->4kHz rejection = {rejection_db:.1} dB");
    assert!(
        rejection_db > 80.0,
        "expected > 80 dB stopband rejection, got {rejection_db:.1} dB"
    );

    // 3. Impulse group-delay alignment check for FftRational and Sinc.
    let mut impulse_48k = vec![0.0_f32; 48_000];
    impulse_48k[24_000] = 1.0;
    let fft_imp = resample_mono(&impulse_48k, 48_000, 16_000).unwrap();
    let fft_peak_idx = fft_imp
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .unwrap()
        .0;
    println!("[impulse] 48k->16k FftRational peak at {fft_peak_idx} (expected 8000)");
    assert_eq!(fft_peak_idx, 8_000);

    let mut sinc_r = MonoResampler::new_sinc(48_000, 16_000).unwrap();
    let sinc_imp = sinc_r.resample(&impulse_48k).unwrap();
    let sinc_peak_idx = sinc_imp
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .unwrap()
        .0;
    println!("[impulse] 48k->16k Sinc peak at {sinc_peak_idx} (expected ~8000)");
    assert!(
        (sinc_peak_idx as isize - 8_000).abs() <= 1,
        "Sinc impulse peak drifted: got {sinc_peak_idx}, expected ~8000"
    );

    // 4. Non-smooth Sinc fallback accuracy check (44101 -> 16000).
    let sig_odd = generate_sine(440.0, 44_101, 0.5, 0.7);
    let out_odd = non_smooth.resample(&sig_odd).expect("44101->16000");
    assert_eq!(
        out_odd.len(),
        expected_resampled_len(sig_odd.len(), 44_101, 16_000)
    );
    assert!(out_odd.iter().all(|v| v.is_finite()));
    let odd_peak = dominant_frequency_hz(&out_odd, 16_000, 200.0, 1_000.0);
    assert!(
        (odd_peak - 440.0).abs() <= 2.0,
        "44101->16000 peak mismatch: got {odd_peak} Hz"
    );

    // 5. Repeated MonoResampler reuse resets state cleanly (no leakage from prior utterance).
    let mut r = MonoResampler::new(48_000, 16_000).unwrap();
    let loud = generate_sine(440.0, 48_000, 0.25, 0.9);
    let silence = vec![0.0_f32; 12_000];
    let first = r.resample(&loud).unwrap();
    let quiet = r.resample(&silence).unwrap();
    let second = r.resample(&loud).unwrap();
    assert!(
        quiet.iter().all(|&v| v == 0.0),
        "resampler leaked non-zero state into subsequent silence"
    );
    assert_eq!(first, second, "resampler output must be deterministic across resets");
}

#[test]
fn test_shared_csr_filterbank_dither_and_vec_bounded_decode() {
    let cfg = MelConfig::cohere_asr_v2();
    assert!(matches_cohere_spectral_layout(&cfg));
    assert!(matches_cohere_spectral_layout(&MelConfig {
        dither: 0.0,
        preemph: 0.0,
        hop_length: 80,
        ..cfg.clone()
    }));
    assert!(!matches_cohere_spectral_layout(&MelConfig {
        n_mels: 80,
        ..cfg.clone()
    }));

    // Cached CSR filterbank matches dense matrix element-for-element.
    let dense = cohere_mel_filterbank_f32();
    let csr = cohere_mel_filterbank_csr();
    assert_eq!(csr.n_mels, 128);
    assert_eq!(csr.n_freqs, 257);
    assert_eq!(csr.spans.len(), 128);
    for (m, span) in csr.spans.iter().enumerate() {
        let mut reconstructed = vec![0.0_f32; csr.n_freqs];
        let slice = &csr.weights[span.weight_offset..span.weight_offset + span.len];
        reconstructed[span.start_bin..span.start_bin + span.len].copy_from_slice(slice);
        assert_eq!(
            &reconstructed[..],
            &dense[m * csr.n_freqs..(m + 1) * csr.n_freqs],
            "CSR filterbank row {m} mismatch"
        );
    }

    let custom_cfg = MelConfig {
        n_mels: 64,
        ..cfg.clone()
    };
    let (custom_dense, custom_spans, custom_weights) =
        slaney_mel_filterbank_dense_and_csr(&custom_cfg);
    assert_eq!(custom_dense, slaney_mel_filterbank_f32(&custom_cfg));
    assert_eq!(custom_spans.len(), 64);
    assert!(!custom_weights.is_empty());

    // Deterministic Gaussian dither contract.
    let d1 = generate_gaussian_dither(256, 1e-5, 256);
    let d2 = generate_gaussian_dither(256, 1e-5, 256);
    assert_eq!(d1, d2);
    assert!(d1.iter().any(|&v| v != 0.0));
    assert!(generate_gaussian_dither(64, 0.0, 64).iter().all(|&v| v == 0.0));

    // Shared raw sample cap and owned bounded decode-and-resample helper.
    assert_eq!(raw_sample_cap_for_target(16_000), 48_000);
    let wav_1s_48k = encode_wav_pcm16(&generate_sine(440.0, 48_000, 1.0, 0.4), 48_000);
    let pcm = decode_vec_to_mono_resampled_bounded(wav_1s_48k, Some("wav"), 16_000, 16_000)
        .expect("1s @ 48 kHz must fit 1s @ 16 kHz owned bounded decode");
    assert_eq!(pcm.len(), 16_000);

    let wav_2s_16k = encode_wav_pcm16(&generate_sine(440.0, 16_000, 2.0, 0.4), 16_000);
    assert!(matches!(
        decode_vec_to_mono_resampled_bounded(wav_2s_16k, Some("wav"), 16_000, 16_000),
        Err(AudioIoError::DurationLimitExceeded {
            max_samples: 16_000,
            sample_rate: 16_000,
            ..
        })
    ));
}
