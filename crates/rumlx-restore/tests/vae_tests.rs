use std::path::Path;
use std::sync::Mutex;

use half::bf16;
use rumlx_mlx::{Dtype, MlxArray, init_embedded_mlx_runtime, ops};
use rumlx_restore::vae::{
    DECODER_EXPECTED_KEY_COUNT, Decoder3D, Downsample3D, ENCODER_EXPECTED_KEY_COUNT, Encoder3D,
    InflatedCausalConv3d, PointwiseConv3d, Upsample3D, VAE_SCALING_FACTOR, VAE_SHIFTING_FACTOR,
    VaeError, VideoAutoencoder3D, expected_decoder_keys, expected_encoder_keys, ndhwc_to_rgb24,
    rgb24_to_ndhwc_bf16,
};

static MLX_TEST_LOCK: Mutex<()> = Mutex::new(());

fn init_test_mlx() -> std::sync::MutexGuard<'static, ()> {
    let guard = MLX_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_embedded_mlx_runtime(None, None).expect("init_embedded_mlx_runtime failed");
    guard
}

fn max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
    let diff = a
        .astype(Dtype::Float32)
        .unwrap()
        .sub(&b.astype(Dtype::Float32).unwrap())
        .unwrap()
        .abs()
        .unwrap()
        .max_all()
        .unwrap();
    diff.item_f32().unwrap()
}

fn psnr_signed_unit(a: &MlxArray, b: &MlxArray) -> f64 {
    let va = a.to_vec_f32().expect("to_vec_f32 a");
    let vb = b.to_vec_f32().expect("to_vec_f32 b");
    assert_eq!(va.len(), vb.len(), "PSNR length mismatch");
    let mut sum_sq = 0.0f64;
    for (&x, &y) in va.iter().zip(vb.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite value in PSNR");
        let d = (x as f64) - (y as f64);
        sum_sq += d * d;
    }
    let mse = sum_sq / (va.len().max(1) as f64);
    if mse <= 1e-12 {
        return 120.0;
    }
    // Range [-1, 1] has peak-to-peak amplitude 2.0 (equivalent to [0, 1] with amplitude 1.0).
    10.0 * (4.0 / mse).log10()
}

fn deterministic_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let mut state: u64 = (seed as u64)
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((state >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0);
        out.push((bits - 0.5) * 2.0 * scale);
    }
    out
}

fn assert_send<T: Send>() {}

#[test]
fn test_causal_conv3d_streaming_equals_full() {
    let _guard = init_test_mlx();
    assert_send::<VideoAutoencoder3D>();
    assert_eq!(VAE_SCALING_FACTOR, 0.9152);
    assert_eq!(VAE_SHIFTING_FACTOR, 0.0);

    // Synthetic InflatedCausalConv3d(C_in=4, C_out=4, k=(3,3,3), stride=(1,1,1), spatial_same=true)
    let w_data = deterministic_vec(4 * 3 * 3 * 3 * 4, 101, 0.25);
    let b_data = vec![0.1f32, -0.2, 0.3, -0.4];
    let x_data = deterministic_vec(9 * 8 * 8 * 4, 202, 1.0);

    let w_f32 = MlxArray::from_slice_f32(&w_data, &[4, 3, 3, 3, 4]).unwrap();
    let b_f32 = MlxArray::from_slice_f32(&b_data, &[4]).unwrap();
    let x_f32 = MlxArray::from_slice_f32(&x_data, &[1, 9, 8, 8, 4]).unwrap();

    let mut conv = InflatedCausalConv3d::from_ndhwc_weights(
        w_f32.clone(),
        Some(b_f32.clone()),
        (1, 1, 1),
        (1, 1, 1),
        1,
        true,
    )
    .unwrap();
    assert_eq!(conv.temporal_context(), 2);
    assert_eq!(conv.cache_size(), 2);

    // Full non-streaming pass
    conv.set_streaming(false);
    let full = conv.forward(&x_f32).unwrap();
    assert_eq!(full.shape(), vec![1, 9, 8, 8, 4]);
    assert!(conv.stream_cache().is_none());

    // Streaming pass in chunks [5, 4]
    conv.set_streaming(true);
    let c0 = x_f32.slice_axis(1, 0, 5).unwrap();
    let c1 = x_f32.slice_axis(1, 5, 9).unwrap();
    let y0 = conv.forward(&c0).unwrap();
    assert_eq!(y0.shape(), vec![1, 5, 8, 8, 4]);
    assert_eq!(
        conv.stream_cache().expect("cache populated").shape(),
        vec![1, 2, 8, 8, 4]
    );
    let y1 = conv.forward(&c1).unwrap();
    assert_eq!(y1.shape(), vec![1, 4, 8, 8, 4]);
    let streamed = ops::concatenate(&[&y0, &y1], 1).unwrap();
    assert_eq!(streamed.shape(), vec![1, 9, 8, 8, 4]);

    let diff_f32 = max_abs_diff(&full, &streamed);
    assert!(
        diff_f32 < 1e-3,
        "F32 streaming vs full max_abs_diff={diff_f32} >= 1e-3"
    );

    // Verify forward_prepadded matches forward on streaming chunks [5, 4]
    conv.set_streaming(true);
    let f0 = c0.slice_axis(1, 0, 1).unwrap();
    let c0_pad = ops::concatenate(&[&f0, &f0, &c0], 1).unwrap();
    let p0 = conv.forward_prepadded(&c0_pad, true).unwrap();
    let cache = conv.stream_cache().expect("prepadded cache").clone();
    let c1_pad = ops::concatenate(&[&cache, &c1], 1).unwrap();
    let p1 = conv.forward_prepadded(&c1_pad, false).unwrap();
    let prepadded = ops::concatenate(&[&p0, &p1], 1).unwrap();
    let diff_pre = max_abs_diff(&full, &prepadded);
    assert!(
        diff_pre < 1e-3,
        "forward_prepadded vs full max_abs_diff={diff_pre} >= 1e-3"
    );

    conv.set_streaming(false);
    assert!(conv.stream_cache().is_none());

    // Also verify BF16 streaming vs full consistency
    let mut conv_bf16 = InflatedCausalConv3d::from_ndhwc_weights(
        w_f32.astype(Dtype::BFloat16).unwrap(),
        Some(b_f32.astype(Dtype::BFloat16).unwrap()),
        (1, 1, 1),
        (1, 1, 1),
        1,
        true,
    )
    .unwrap();
    let x_bf16 = x_f32.astype(Dtype::BFloat16).unwrap();
    let full_bf16 = conv_bf16.forward(&x_bf16).unwrap();
    conv_bf16.set_streaming(true);
    let b0 = conv_bf16
        .forward(&x_bf16.slice_axis(1, 0, 5).unwrap())
        .unwrap();
    let b1 = conv_bf16
        .forward(&x_bf16.slice_axis(1, 5, 9).unwrap())
        .unwrap();
    let streamed_bf16 = ops::concatenate(&[&b0, &b1], 1).unwrap();
    let diff_bf16 = max_abs_diff(&full_bf16, &streamed_bf16);
    assert!(
        diff_bf16 < 1e-3,
        "BF16 streaming vs full max_abs_diff={diff_bf16} >= 1e-3"
    );
}

#[test]
fn test_downsample3d_asymmetric_bottom_right_pad() {
    let _guard = init_test_mlx();

    // 1. Asymmetric 4x4 ramp tensor: values 1..=16
    // With bottom/right-only pad (low=[0,0], high=[1,1]) and all-ones 3x3 kernel, stride 2:
    //   out[0,0] = sum(rows 0..3, cols 0..3) = (1+2+3)+(5+6+7)+(9+10+11) = 54.0
    //   (symmetric (1,1) pad would produce 1+2+5+6 = 14.0!)
    //   out[0,1] = sum(rows 0..3, cols 2..5 with col4=0) = (3+4)+(7+8)+(11+12) = 45.0
    //   out[1,0] = sum(rows 2..5 with row4=0, cols 0..3) = (9+10+11)+(13+14+15) = 72.0
    //   out[1,1] = sum(rows 2..5 with row4=0, cols 2..5 with col4=0) = (11+12)+(15+16) = 54.0
    let ramp: Vec<f32> = (1..=16).map(|v| v as f32).collect();
    let x = MlxArray::from_slice_f32(&ramp, &[1, 1, 4, 4, 1]).unwrap();
    let ones_w = MlxArray::ones(&[1, 1, 3, 3, 1], Dtype::Float32).unwrap();
    let zero_b = MlxArray::zeros(&[1], Dtype::Float32).unwrap();

    // Downsample3D must reject spatial_same=true
    let bad_conv = InflatedCausalConv3d::from_ndhwc_weights(
        ones_w.clone(),
        Some(zero_b.clone()),
        (1, 2, 2),
        (1, 1, 1),
        1,
        true,
    )
    .unwrap();
    assert!(Downsample3D::new(bad_conv, false).is_err());

    let conv = InflatedCausalConv3d::from_ndhwc_weights(
        ones_w,
        Some(zero_b),
        (1, 2, 2),
        (1, 1, 1),
        1,
        false,
    )
    .unwrap();
    let mut down_spatial = Downsample3D::new(conv, false).unwrap();
    let out = down_spatial.forward(&x).unwrap();
    assert_eq!(out.shape(), vec![1, 1, 2, 2, 1]);
    let vals = out.to_vec_f32().unwrap();
    let expected = [54.0f32, 45.0, 72.0, 54.0];
    for (i, (&got, &exp)) in vals.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - exp).abs() < 1e-4,
            "Downsample3D asymmetric pad mismatch at index {i}: got {got}, expected {exp}"
        );
    }

    // 2. Temporal Downsample3D (k=(3,3,3), stride=(2,2,2), spatial_same=false, cache_size=1)
    // Verify streaming chunks [5, 4] exactly match full 9-frame output [1, 5, 3, 3, 2].
    let w_t = MlxArray::from_slice_f32(
        &deterministic_vec(2 * 3 * 3 * 3 * 2, 303, 0.2),
        &[2, 3, 3, 3, 2],
    )
    .unwrap();
    let b_t = MlxArray::from_slice_f32(&[0.05f32, -0.15], &[2]).unwrap();
    let conv_t =
        InflatedCausalConv3d::from_ndhwc_weights(w_t, Some(b_t), (2, 2, 2), (1, 1, 1), 1, false)
            .unwrap();
    assert_eq!(conv_t.cache_size(), 1);
    let mut down_temp = Downsample3D::new(conv_t, true).unwrap();

    let x_vid = MlxArray::from_slice_f32(
        &deterministic_vec(9 * 6 * 6 * 2, 404, 1.0),
        &[1, 9, 6, 6, 2],
    )
    .unwrap();
    down_temp.set_streaming(false);
    let full_t = down_temp.forward(&x_vid).unwrap();
    assert_eq!(full_t.shape(), vec![1, 5, 3, 3, 2]);

    down_temp.set_streaming(true);
    let t0 = down_temp
        .forward(&x_vid.slice_axis(1, 0, 5).unwrap())
        .unwrap();
    assert_eq!(t0.shape(), vec![1, 3, 3, 3, 2]);
    assert_eq!(
        down_temp
            .conv
            .stream_cache()
            .expect("stride-2 cache")
            .shape(),
        vec![1, 1, 7, 7, 2]
    );
    let t1 = down_temp
        .forward(&x_vid.slice_axis(1, 5, 9).unwrap())
        .unwrap();
    assert_eq!(t1.shape(), vec![1, 2, 3, 3, 2]);
    let streamed_t = ops::concatenate(&[&t0, &t1], 1).unwrap();
    let diff = max_abs_diff(&full_t, &streamed_t);
    assert!(
        diff < 1e-3,
        "Temporal Downsample3D streaming vs full diff={diff} >= 1e-3"
    );
}

#[test]
fn test_upsample3d_pixel_shuffle_and_first_chunk_frame_drop() {
    let _guard = init_test_mlx();

    // 1. Streaming shape & equivalence test:
    //    Upsample3D(temporal=true) on [1, 2, 4, 4, 8] -> [1, 3, 8, 8, 8] (drops frame 1),
    //    subsequent streaming chunk [1, 1, 4, 4, 8] -> [1, 2, 8, 8, 8] (no drop).
    let c = 8usize;
    let up_w = MlxArray::from_slice_f32(
        &deterministic_vec((c * 8) * c, 505, 0.2),
        &[(c * 8) as i32, 1, 1, 1, c as i32],
    )
    .unwrap();
    let up_b =
        MlxArray::from_slice_f32(&deterministic_vec(c * 8, 506, 0.1), &[(c * 8) as i32]).unwrap();
    let conv_w = MlxArray::from_slice_f32(
        &deterministic_vec(c * 3 * 3 * 3 * c, 507, 0.15),
        &[c as i32, 3, 3, 3, c as i32],
    )
    .unwrap();
    let conv_b = MlxArray::from_slice_f32(&deterministic_vec(c, 508, 0.1), &[c as i32]).unwrap();

    let upscale_conv = PointwiseConv3d::from_weight(up_w, Some(up_b)).unwrap();
    let conv = InflatedCausalConv3d::from_ndhwc_weights(
        conv_w,
        Some(conv_b),
        (1, 1, 1),
        (1, 1, 1),
        1,
        true,
    )
    .unwrap();
    let mut up = Upsample3D::new(upscale_conv, conv, true).unwrap();

    let x_full = MlxArray::from_slice_f32(
        &deterministic_vec(3 * 4 * 4 * c, 509, 1.0),
        &[1, 3, 4, 4, c as i32],
    )
    .unwrap();

    // Full non-streaming pass: T=3 -> 3*2 - 1 = 5
    up.set_streaming(false);
    let y_full = up.forward(&x_full).unwrap();
    assert_eq!(y_full.shape(), vec![1, 5, 8, 8, 8]);

    // Streaming pass: chunk0 T=2 -> 3, chunk1 T=1 -> 2
    up.set_streaming(true);
    let y0 = up.forward(&x_full.slice_axis(1, 0, 2).unwrap()).unwrap();
    assert_eq!(y0.shape(), vec![1, 3, 8, 8, 8]);
    assert!(up.stream_started());
    let y1 = up.forward(&x_full.slice_axis(1, 2, 3).unwrap()).unwrap();
    assert_eq!(y1.shape(), vec![1, 2, 8, 8, 8]);
    let y_streamed = ops::concatenate(&[&y0, &y1], 1).unwrap();
    let diff = max_abs_diff(&y_full, &y_streamed);
    assert!(
        diff < 1e-3,
        "Upsample3D streaming vs full max_abs_diff={diff} >= 1e-3"
    );

    // Single-frame edge case (T=1, temporal=true): drops frame 1, keeps frame 0 -> T=1
    up.set_streaming(false);
    let x_one = x_full.slice_axis(1, 0, 1).unwrap();
    let y_one = up.forward(&x_one).unwrap();
    assert_eq!(y_one.shape(), vec![1, 1, 8, 8, 8]);

    // Spatial-only Upsample3D(temporal=false): T=2 -> T=2, H*2, W*2
    let up_s_w = MlxArray::from_slice_f32(
        &deterministic_vec((c * 4) * c, 510, 0.2),
        &[(c * 4) as i32, c as i32],
    )
    .unwrap();
    let conv_s_w = MlxArray::from_slice_f32(
        &deterministic_vec(c * 3 * 3 * 3 * c, 511, 0.15),
        &[c as i32, 3, 3, 3, c as i32],
    )
    .unwrap();
    let mut up_spatial = Upsample3D::new(
        PointwiseConv3d::from_weight(up_s_w, None).unwrap(),
        InflatedCausalConv3d::from_ndhwc_weights(conv_s_w, None, (1, 1, 1), (1, 1, 1), 1, true)
            .unwrap(),
        false,
    )
    .unwrap();
    let y_sp = up_spatial
        .forward(&x_full.slice_axis(1, 0, 2).unwrap())
        .unwrap();
    assert_eq!(y_sp.shape(), vec![1, 2, 8, 8, 8]);

    // 2. Exact (2, 2, z, c) pixel-shuffle channel order test matching `videomod_mac_slp26.py:879`:
    //    Channel index cf = (((ih2 * 2) + iw2) * z + iz) * c + ic
    //    maps to output (t_out = it * z + iz, h_out = ih * 2 + ih2, w_out = iw * 2 + iw2, ic).
    let sc = 2usize;
    let sz = 2usize;
    let scf = 4 * sz * sc; // 16

    // upscale_conv adds 100*it (via x[..., 0] = 100*it and weight[:, 0] = 1.0) + cf (via bias = 0..16)
    let mut pw = vec![0.0f32; scf * sc];
    for row in 0..scf {
        pw[row * sc] = 1.0;
    }
    let pb: Vec<f32> = (0..scf).map(|i| i as f32).collect();

    // Identity 3x3x3 causal conv: weight[ch, kt=2, kh=1, kw=1, ch] = 1.0 (selects current frame & center pixel)
    let mut id_w = vec![0.0f32; sc * 3 * 3 * 3 * sc];
    for ch in 0..sc {
        let idx = ((((ch * 3 + 2) * 3 + 1) * 3 + 1) * sc) + ch;
        id_w[idx] = 1.0;
    }

    let mut up_exact = Upsample3D::new(
        PointwiseConv3d::from_weight(
            MlxArray::from_slice_f32(&pw, &[scf as i32, sc as i32]).unwrap(),
            Some(MlxArray::from_slice_f32(&pb, &[scf as i32]).unwrap()),
        )
        .unwrap(),
        InflatedCausalConv3d::from_ndhwc_weights(
            MlxArray::from_slice_f32(&id_w, &[sc as i32, 3, 3, 3, sc as i32]).unwrap(),
            None,
            (1, 1, 1),
            (1, 1, 1),
            1,
            true,
        )
        .unwrap(),
        true,
    )
    .unwrap();

    // Input [1, 2, 1, 1, 2]: frame 0 has x0=0.0, frame 1 has x0=100.0
    let x_probe = MlxArray::from_slice_f32(&[0.0, 0.0, 100.0, 0.0], &[1, 2, 1, 1, 2]).unwrap();
    let y_probe = up_exact.forward(&x_probe).unwrap();
    assert_eq!(y_probe.shape(), vec![1, 3, 2, 2, 2]);
    let got = y_probe.to_vec_f32().unwrap();

    // Surviving (it, iz) pairs after dropping frame index 1 (it=0, iz=1):
    let surviving = [(0usize, 0usize), (1usize, 0usize), (1usize, 1usize)];
    for (out_t, &(it, iz)) in surviving.iter().enumerate() {
        for ih2 in 0..2 {
            for iw2 in 0..2 {
                for ic in 0..sc {
                    let flat_out = ((out_t * 2 + ih2) * 2 + iw2) * sc + ic;
                    let cf = (((ih2 * 2) + iw2) * sz + iz) * sc + ic;
                    let expected_val = (it as f32) * 100.0 + (cf as f32);
                    assert!(
                        (got[flat_out] - expected_val).abs() < 1e-4,
                        "pixel shuffle mismatch at (out_t={out_t}, h={ih2}, w={iw2}, c={ic}): got {}, expected {expected_val}",
                        got[flat_out]
                    );
                }
            }
        }
    }
}

#[test]
fn test_vae_rejects_missing_safetensors_key() {
    let enc_keys = expected_encoder_keys();
    let dec_keys = expected_decoder_keys();
    assert_eq!(enc_keys.len(), ENCODER_EXPECTED_KEY_COUNT);
    assert_eq!(dec_keys.len(), DECODER_EXPECTED_KEY_COUNT);
    assert!(enc_keys.iter().all(|k| !k.contains("quant_conv")));
    assert!(dec_keys.iter().all(|k| !k.contains("post_quant_conv")));
    assert_eq!(
        enc_keys
            .iter()
            .filter(|k| k.starts_with("encoder.mid_block.attentions.0."))
            .count(),
        10
    );
    assert_eq!(
        dec_keys
            .iter()
            .filter(|k| k.starts_with("decoder.mid_block.attentions.0."))
            .count(),
        10
    );

    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Minimal invalid safetensors missing almost all keys -> must fail fast with MissingKey
    let dummy_bf16 = [bf16::from_f32(0.0).to_bits().to_le_bytes()].concat();
    let partial_path = tmp.path().join("partial.safetensors");
    let partial_views = [(
        "encoder.conv_in.bias",
        safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![1], &dummy_bf16)
            .unwrap(),
    )];
    std::fs::write(
        &partial_path,
        safetensors::serialize(partial_views, None).unwrap(),
    )
    .unwrap();

    let enc_err = Encoder3D::load(&partial_path).expect_err("encoder must reject missing keys");
    assert!(
        matches!(enc_err, VaeError::MissingKey { .. }),
        "expected MissingKey for encoder, got {enc_err:?}"
    );
    let dec_err = Decoder3D::load(&partial_path).expect_err("decoder must reject missing keys");
    assert!(
        matches!(dec_err, VaeError::MissingKey { .. }),
        "expected MissingKey for decoder, got {dec_err:?}"
    );

    // 2. All 106 encoder keys + stray `quant_conv.weight` -> must fail fast with UnexpectedKey
    let extra_enc_path = tmp.path().join("extra_encoder.safetensors");
    let mut enc_entries: Vec<(String, safetensors::tensor::TensorView<'_>)> = enc_keys
        .iter()
        .map(|k| {
            (
                k.clone(),
                safetensors::tensor::TensorView::new(
                    safetensors::Dtype::BF16,
                    vec![1],
                    &dummy_bf16,
                )
                .unwrap(),
            )
        })
        .collect();
    enc_entries.push((
        "quant_conv.weight".to_string(),
        safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![1], &dummy_bf16)
            .unwrap(),
    ));
    std::fs::write(
        &extra_enc_path,
        safetensors::serialize(enc_entries, None).unwrap(),
    )
    .unwrap();

    let extra_enc_err =
        Encoder3D::load(&extra_enc_path).expect_err("encoder must reject quant_conv.weight");
    assert!(
        matches!(
            extra_enc_err,
            VaeError::UnexpectedKey { ref key, .. } if key == "quant_conv.weight"
        ),
        "expected UnexpectedKey(quant_conv.weight), got {extra_enc_err:?}"
    );

    // 3. All 144 decoder keys + stray `post_quant_conv.weight` -> must fail fast with UnexpectedKey
    let extra_dec_path = tmp.path().join("extra_decoder.safetensors");
    let mut dec_entries: Vec<(String, safetensors::tensor::TensorView<'_>)> = dec_keys
        .iter()
        .map(|k| {
            (
                k.clone(),
                safetensors::tensor::TensorView::new(
                    safetensors::Dtype::BF16,
                    vec![1],
                    &dummy_bf16,
                )
                .unwrap(),
            )
        })
        .collect();
    dec_entries.push((
        "post_quant_conv.weight".to_string(),
        safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![1], &dummy_bf16)
            .unwrap(),
    ));
    std::fs::write(
        &extra_dec_path,
        safetensors::serialize(dec_entries, None).unwrap(),
    )
    .unwrap();

    let extra_dec_err =
        Decoder3D::load(&extra_dec_path).expect_err("decoder must reject post_quant_conv.weight");
    assert!(
        matches!(
            extra_dec_err,
            VaeError::UnexpectedKey { ref key, .. } if key == "post_quant_conv.weight"
        ),
        "expected UnexpectedKey(post_quant_conv.weight), got {extra_dec_err:?}"
    );

    // 4. ensure_decoder_variant rejects path traversal
    let mut empty_vae = VideoAutoencoder3D::new(None, None);
    let bad_var = empty_vae.ensure_decoder_variant(tmp.path(), "../evil.safetensors");
    assert!(
        matches!(bad_var, Err(VaeError::Config(_))),
        "expected Config error for traversal decoder name, got {bad_var:?}"
    );
}

#[test]
fn test_vae_real_weights_roundtrip_psnr() {
    const MODEL_DIR: &str = "/Volumes/DFBBDISK/ai/local/models/Topaz-StarLightPrecise";
    let model_dir = Path::new(MODEL_DIR);
    if !model_dir.join("vae_encoder_bf16.safetensors").is_file()
        || !model_dir.join("vae_decoder_bf16.safetensors").is_file()
    {
        eprintln!(
            "skipping test_vae_real_weights_roundtrip_psnr: checkpoints not found under {MODEL_DIR}"
        );
        return;
    }

    let _guard = init_test_mlx();
    let mut vae = VideoAutoencoder3D::load(model_dir, None).expect("load real SLP26 VAE");
    assert_eq!(
        vae.loaded_decoder_filename(),
        Some("vae_decoder_bf16.safetensors")
    );

    // Build synthetic 9-frame 128x128 smooth RGB gradient + 16x16 block checkerboard clip in [-1, 1]
    let (frames, h, w) = (9usize, 128usize, 128usize);
    let mut rgb_u8 = vec![0u8; frames * h * w * 3];
    for t in 0..frames {
        let tf = t as f32 / (frames as f32);
        for y in 0..h {
            let yf = y as f32 / ((h - 1) as f32);
            for x in 0..w {
                let xf = x as f32 / ((w - 1) as f32);
                let checker = ((((y + t * 2) / 16) + ((x + t * 2) / 16)) % 2) as f32;
                let r = (0.15 + 0.65 * xf + 0.15 * checker).clamp(0.0, 1.0);
                let g = (0.15 + 0.65 * yf + 0.10 * tf + 0.08 * (1.0 - checker)).clamp(0.0, 1.0);
                let b = (0.20 + 0.50 * (1.0 - xf) * yf + 0.15 * tf).clamp(0.0, 1.0);
                let off = ((t * h + y) * w + x) * 3;
                rgb_u8[off] = (r * 255.0).round() as u8;
                rgb_u8[off + 1] = (g * 255.0).round() as u8;
                rgb_u8[off + 2] = (b * 255.0).round() as u8;
            }
        }
    }

    let clip = rgb24_to_ndhwc_bf16(&rgb_u8, frames, h, w).expect("rgb24_to_ndhwc_bf16");
    assert_eq!(clip.shape(), vec![1, 9, 128, 128, 3]);
    assert_eq!(clip.dtype(), Dtype::BFloat16);

    // 1. Streaming 5+4n encode
    let mut slice_ranges = Vec::new();
    let latent_sliced = vae
        .encode_sliced(frames, 4, |start, end| {
            slice_ranges.push((start, end));
            Ok(clip.slice_axis(1, start as i32, end as i32)?)
        })
        .expect("encode_sliced");
    assert_eq!(slice_ranges, vec![(0, 5), (5, 9)]);
    assert_eq!(latent_sliced.shape(), vec![1, 3, 16, 16, 16]);
    assert_eq!(latent_sliced.dtype(), Dtype::BFloat16);

    // 2. Non-streaming encode equivalence
    let latent_full = vae.encode(&clip).expect("non-streaming encode");
    assert_eq!(latent_full.shape(), vec![1, 3, 16, 16, 16]);
    let enc_psnr = psnr_signed_unit(&latent_full, &latent_sliced);
    assert!(
        enc_psnr >= 40.0,
        "streaming vs non-streaming encode PSNR={enc_psnr:.2} dB < 40 dB"
    );

    // 3. Streaming decode (allow_step2=false -> first_step=2, latent_step=1 -> chunks [2, 1])
    let mut dec_chunks = Vec::new();
    vae.decode_sliced(&latent_sliced, 4, false, |chunk| {
        dec_chunks.push(chunk);
        Ok(())
    })
    .expect("decode_sliced");
    assert_eq!(dec_chunks.len(), 2);
    assert_eq!(dec_chunks[0].shape(), vec![1, 5, 128, 128, 3]);
    assert_eq!(dec_chunks[1].shape(), vec![1, 4, 128, 128, 3]);
    let refs: Vec<&MlxArray> = dec_chunks.iter().collect();
    let recon_sliced = ops::concatenate(&refs, 1).unwrap();
    assert_eq!(recon_sliced.shape(), vec![1, 9, 128, 128, 3]);

    // 4. Non-streaming decode equivalence + roundtrip PSNR >= 28 dB
    let recon_full = vae.decode(&latent_sliced).expect("non-streaming decode");
    assert_eq!(recon_full.shape(), vec![1, 9, 128, 128, 3]);
    let dec_consistency_psnr = psnr_signed_unit(&recon_full, &recon_sliced);
    assert!(
        dec_consistency_psnr >= 40.0,
        "streaming vs non-streaming decode PSNR={dec_consistency_psnr:.2} dB < 40 dB"
    );

    let roundtrip_psnr = psnr_signed_unit(&clip, &recon_sliced);
    assert!(
        roundtrip_psnr >= 28.0,
        "VAE roundtrip PSNR={roundtrip_psnr:.2} dB < 28 dB"
    );

    // 5. Verify allow_step2=true path (on 16x16 latent, first_step=3 decodes all 3 latents in 1 slice)
    let mut step2_chunks = Vec::new();
    vae.decode_sliced(&latent_sliced, 4, true, |chunk| {
        step2_chunks.push(chunk);
        Ok(())
    })
    .expect("decode_sliced allow_step2");
    assert_eq!(step2_chunks.len(), 1);
    assert_eq!(step2_chunks[0].shape(), vec![1, 9, 128, 128, 3]);
    let step2_psnr = psnr_signed_unit(&recon_sliced, &step2_chunks[0]);
    assert!(
        step2_psnr >= 40.0,
        "allow_step2 decode consistency PSNR={step2_psnr:.2} dB < 40 dB"
    );

    // 6. Verify rgb24 conversion + finite guard
    let (decoded_rgb, all_finite) = ndhwc_to_rgb24(&recon_sliced).expect("ndhwc_to_rgb24");
    assert!(all_finite, "decoded VAE frames must be 100% finite");
    assert_eq!(decoded_rgb.len(), frames * h * w * 3);

    // 7. Verify RAII streaming guard resets cleanly on mid-stream error
    let aborted = vae.encode_sliced(frames, 4, |start, end| {
        if start > 0 {
            return Err(VaeError::InvalidInput("simulated cancellation".into()));
        }
        Ok(clip.slice_axis(1, start as i32, end as i32)?)
    });
    assert!(aborted.is_err());
    let latent_after_abort = vae
        .encode_sliced(frames, 4, |start, end| {
            Ok(clip.slice_axis(1, start as i32, end as i32)?)
        })
        .expect("encode_sliced after aborted run must succeed cleanly");
    assert!(
        max_abs_diff(&latent_sliced, &latent_after_abort) < 1e-4,
        "stale streaming cache leaked after error!"
    );

    // 8. Verify ensure_decoder_variant no-op & hot-swap
    vae.ensure_decoder_variant(model_dir, "default")
        .expect("ensure_decoder_variant no-op");
    if model_dir.join("vae_decoder_m05_bf16.safetensors").is_file() {
        vae.ensure_decoder_variant(model_dir, "m05")
            .expect("hot-swap to m05");
        assert_eq!(
            vae.loaded_decoder_filename(),
            Some("vae_decoder_m05_bf16.safetensors")
        );
        vae.ensure_decoder_variant(model_dir, "default")
            .expect("hot-swap back to default");
        assert_eq!(
            vae.loaded_decoder_filename(),
            Some("vae_decoder_bf16.safetensors")
        );
    }
}

#[test]
fn test_vae_rejects_invalid_split_size() {
    let _guard = init_test_mlx();
    let mut vae = VideoAutoencoder3D::new_synthetic_tiny().expect("synthetic tiny VAE");

    let frames = 9usize;
    let clip = MlxArray::from_slice_f32(
        &deterministic_vec(frames * 16 * 16 * 3, 701, 0.8),
        &[1, frames as i32, 16, 16, 3],
    )
    .unwrap()
    .astype(Dtype::BFloat16)
    .unwrap();
    let latent = MlxArray::from_slice_f32(
        &deterministic_vec(3 * 2 * 2 * 16, 702, 0.5),
        &[1, 3, 2, 2, 16],
    )
    .unwrap()
    .astype(Dtype::BFloat16)
    .unwrap();

    for bad_split in [0usize, 1, 2, 3, 5, 6, 7, 9] {
        let enc_res = vae.encode_sliced(frames, bad_split, |s, e| {
            Ok(clip.slice_axis(1, s as i32, e as i32)?)
        });
        assert!(
            matches!(enc_res, Err(VaeError::InvalidInput(_))),
            "expected InvalidInput for encode split_size={bad_split}, got {enc_res:?}"
        );

        let dec_res = vae.decode_sliced(&latent, bad_split, false, |_chunk| Ok(()));
        assert!(
            matches!(dec_res, Err(VaeError::InvalidInput(_))),
            "expected InvalidInput for decode split_size={bad_split}, got {dec_res:?}"
        );
    }

    // Valid multiples of 4 succeed and satisfy expected latent frame count 1 + (T - 1) / 4.
    let z4 = vae
        .encode_sliced(
            frames,
            4,
            |s, e| Ok(clip.slice_axis(1, s as i32, e as i32)?),
        )
        .expect("split_size=4 must succeed");
    assert_eq!(z4.shape(), vec![1, 3, 2, 2, 16]);

    let z8 = vae
        .encode_sliced(
            frames,
            8,
            |s, e| Ok(clip.slice_axis(1, s as i32, e as i32)?),
        )
        .expect("split_size=8 must succeed");
    assert_eq!(z8.shape(), vec![1, 3, 2, 2, 16]);
}

#[test]
fn test_vae_streaming_sessions_parity_and_drop_reset() {
    let _guard = init_test_mlx();
    let mut vae = VideoAutoencoder3D::new_synthetic_tiny().expect("synthetic tiny VAE");

    let frames = 13usize; // 5 + 4 + 4 -> latent frames = 1 + (13 - 1)/4 = 4 (slices 2 + 1 + 1)
    let clip = MlxArray::from_slice_f32(
        &deterministic_vec(frames * 16 * 16 * 3, 801, 0.8),
        &[1, frames as i32, 16, 16, 3],
    )
    .unwrap()
    .astype(Dtype::BFloat16)
    .unwrap();

    // 1. Reference encode_sliced & decode_sliced (split_size=4, allow_step2=false).
    let z_ref = vae
        .encode_sliced(
            frames,
            4,
            |s, e| Ok(clip.slice_axis(1, s as i32, e as i32)?),
        )
        .expect("reference encode_sliced");
    assert_eq!(z_ref.shape(), vec![1, 4, 2, 2, 16]);

    let mut ref_rgb_chunks = Vec::new();
    vae.decode_sliced(&z_ref, 4, false, |chunk| {
        ref_rgb_chunks.push(chunk);
        Ok(())
    })
    .expect("reference decode_sliced");
    let ref_rgb_refs: Vec<&MlxArray> = ref_rgb_chunks.iter().collect();
    let rgb_ref = ops::concatenate(&ref_rgb_refs, 1).unwrap();
    assert_eq!(rgb_ref.shape(), vec![1, frames as i32, 16, 16, 3]);

    // 2. Rolling encode + decode via disjoint start_streaming_sessions(true, true).
    let mut sess_z_chunks = Vec::new();
    let mut sess_rgb_chunks = Vec::new();
    {
        let (mut enc, mut dec) = vae
            .start_streaming_sessions(true, true)
            .expect("start_streaming_sessions");
        for (start, end, expected_lat_t, expected_rgb_t) in
            [(0i32, 5i32, 2i32, 5i32), (5, 9, 1, 4), (9, 13, 1, 4)]
        {
            let rgb_in = clip.slice_axis(1, start, end).unwrap();
            let z_slice = enc.encode_slice(&rgb_in).expect("encode_slice");
            assert_eq!(z_slice.shape(), vec![1, expected_lat_t, 2, 2, 16]);
            let rgb_out = dec.decode_slice(&z_slice).expect("decode_slice");
            assert_eq!(rgb_out.shape(), vec![1, expected_rgb_t, 16, 16, 3]);
            sess_z_chunks.push(z_slice);
            sess_rgb_chunks.push(rgb_out);
        }
    }
    assert!(
        !vae.encoder().unwrap().is_streaming(),
        "VaeEncodeSession::drop must reset encoder streaming=false"
    );
    assert!(
        !vae.decoder().unwrap().is_streaming(),
        "VaeDecodeSession::drop must reset decoder streaming=false"
    );

    let sz_refs: Vec<&MlxArray> = sess_z_chunks.iter().collect();
    let z_sess = ops::concatenate(&sz_refs, 1).unwrap();
    let sr_refs: Vec<&MlxArray> = sess_rgb_chunks.iter().collect();
    let rgb_sess = ops::concatenate(&sr_refs, 1).unwrap();

    assert_eq!(
        z_sess.to_vec_bf16().unwrap(),
        z_ref.to_vec_bf16().unwrap(),
        "start_streaming_sessions encode_slice must be bit-identical to encode_sliced"
    );
    assert_eq!(
        rgb_sess.to_vec_bf16().unwrap(),
        rgb_ref.to_vec_bf16().unwrap(),
        "start_streaming_sessions decode_slice must be bit-identical to decode_sliced"
    );

    // 3. Mid-stream early drop resets caches cleanly so a subsequent run is bit-identical.
    {
        let (mut enc, mut dec) = vae
            .start_streaming_sessions(true, true)
            .expect("mid-stream session");
        let z0 = enc
            .encode_slice(&clip.slice_axis(1, 0, 5).unwrap())
            .expect("partial encode");
        let _r0 = dec.decode_slice(&z0).expect("partial decode");
        // Drop sessions mid-stream without finishing remaining slices!
    }
    assert!(!vae.encoder().unwrap().is_streaming());
    assert!(!vae.decoder().unwrap().is_streaming());

    let mut rerun_z = Vec::new();
    let mut rerun_rgb = Vec::new();
    {
        let (mut enc, mut dec) = vae
            .start_streaming_sessions(true, true)
            .expect("post-drop session");
        for (start, end) in [(0i32, 5i32), (5, 9), (9, 13)] {
            let z_slice = enc
                .encode_slice(&clip.slice_axis(1, start, end).unwrap())
                .expect("post-drop encode_slice");
            let rgb_slice = dec.decode_slice(&z_slice).expect("post-drop decode_slice");
            rerun_z.push(z_slice);
            rerun_rgb.push(rgb_slice);
        }
    }
    let rz_refs: Vec<&MlxArray> = rerun_z.iter().collect();
    let rr_refs: Vec<&MlxArray> = rerun_rgb.iter().collect();
    assert_eq!(
        ops::concatenate(&rz_refs, 1)
            .unwrap()
            .to_vec_bf16()
            .unwrap(),
        z_ref.to_vec_bf16().unwrap(),
        "encoder streaming caches leaked after mid-stream session drop"
    );
    assert_eq!(
        ops::concatenate(&rr_refs, 1)
            .unwrap()
            .to_vec_bf16()
            .unwrap(),
        rgb_ref.to_vec_bf16().unwrap(),
        "decoder streaming caches leaked after mid-stream session drop"
    );

    // 4. Error handling when encoder or decoder is missing must not leak streaming state.
    let mut empty = VideoAutoencoder3D::new(None, None);
    assert!(matches!(
        empty.start_streaming_sessions(true, true),
        Err(VaeError::EncoderNotLoaded)
    ));
    let mut enc_only = VideoAutoencoder3D::new(vae.encoder().cloned(), None);
    assert!(matches!(
        enc_only.start_streaming_sessions(true, true),
        Err(VaeError::DecoderNotLoaded)
    ));
    assert!(
        !enc_only.encoder().unwrap().is_streaming(),
        "failed start_streaming_sessions must not mutate encoder streaming flag"
    );
}
