use std::sync::Mutex;

use half::bf16;
use rumlx_mlx::{Dtype, MlxArray, array, fast, init_embedded_mlx_runtime, ops};
use rumlx_restore::dit::{
    DitOptFlags, RopeCache, run_synthetic_block_cfg_ab, unfused_qkv_qknorm_rope_pack_joint_sdpa,
    unfused_res_gate, unfused_res_gate_rmsnorm_ada, unfused_rms_norm_mod, unfused_swiglu_gu,
    unfused_unpack_sdpa_all_vid,
};
use rumlx_restore::kernels::{
    fused_qkv_qknorm_rope_pack_joint_sdpa_bf16, fused_res_gate_bf16,
    fused_res_gate_rmsnorm_ada_2560_bf16, fused_rmsnorm_ada_2560_bf16, fused_swiglu_gu_bf16,
    ndhwc_groupnorm_silu_causal_pad_bf16, ndhwc_to_rgb24_finite_bf16,
    ndhwc_upsample3d_shuffle_bf16, unpack_sdpa_all_vid_bf16,
};
use rumlx_restore::vae::{
    GroupNorm3D, InflatedCausalConv3d, VaeOptFlags, VideoAutoencoder3D, framewise_norm_silu,
    ndhwc_to_rgb24, ndhwc_to_rgb24_opt,
};

static MLX_TEST_LOCK: Mutex<()> = Mutex::new(());

fn init_test_mlx() -> std::sync::MutexGuard<'static, ()> {
    let guard = MLX_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_embedded_mlx_runtime(None, None).expect("init_embedded_mlx_runtime failed");
    guard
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

fn bf16_array(data: &[f32], shape: &[i32]) -> MlxArray {
    let vals: Vec<bf16> = data.iter().map(|&v| bf16::from_f32(v)).collect();
    MlxArray::from_slice_bf16(&vals, shape).expect("from_slice_bf16")
}

/// Computes peak signal-to-noise ratio (dB) using peak = max(1.0, max(|ref|)).
fn psnr_db(actual: &MlxArray, reference: &MlxArray) -> f64 {
    let va = actual
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec_f32()
        .expect("to_vec_f32 actual");
    let vb = reference
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec_f32()
        .expect("to_vec_f32 reference");
    assert_eq!(va.len(), vb.len(), "PSNR length mismatch");

    let mut sum_sq = 0.0f64;
    let mut peak = 1.0f64;
    for (&a, &b) in va.iter().zip(vb.iter()) {
        assert!(
            a.is_finite() && b.is_finite(),
            "non-finite value in PSNR comparison: actual={a}, ref={b}"
        );
        peak = peak.max((b as f64).abs());
        let d = (a as f64) - (b as f64);
        sum_sq += d * d;
    }
    let mse = sum_sq / (va.len().max(1) as f64);
    if mse <= 1e-12 {
        return 120.0;
    }
    10.0 * ((peak * peak) / mse).log10()
}

#[test]
fn test_fused_rmsnorm_ada_2560_bf16() {
    let _guard = init_test_mlx();
    let n = 17usize;
    let d = 2560usize;

    let x = bf16_array(&deterministic_vec(n * d, 101, 2.0), &[n as i32, d as i32]);
    let scale = bf16_array(&deterministic_vec(d, 102, 1.5), &[d as i32]);
    let shift = bf16_array(&deterministic_vec(d, 103, 0.5), &[d as i32]);

    let actual = fused_rmsnorm_ada_2560_bf16(&x, &scale, &shift).unwrap();
    let reference = fast::rms_norm(&x, None, 1e-5)
        .unwrap()
        .mul(&scale)
        .unwrap()
        .add(&shift)
        .unwrap();

    assert_eq!(actual.shape(), vec![n as i32, d as i32]);
    assert_eq!(actual.dtype(), Dtype::BFloat16);
    let psnr = psnr_db(&actual, &reference);
    assert!(
        psnr >= 50.0,
        "fused_rmsnorm_ada_2560_bf16 PSNR {psnr:.2} dB < 50 dB"
    );
}

#[test]
fn test_fused_res_gate_rmsnorm_ada_2560_bf16() {
    let _guard = init_test_mlx();
    let n = 19usize;
    let d = 2560usize;

    let vid = bf16_array(&deterministic_vec(n * d, 201, 1.5), &[n as i32, d as i32]);
    let yv_proj = bf16_array(&deterministic_vec(n * d, 202, 1.2), &[n as i32, d as i32]);
    let attn_gate = bf16_array(&deterministic_vec(d, 203, 0.8), &[d as i32]);
    let mlp_scale = bf16_array(&deterministic_vec(d, 204, 1.3), &[d as i32]);
    let mlp_shift = bf16_array(&deterministic_vec(d, 205, 0.4), &[d as i32]);

    let (yv, hv2) =
        fused_res_gate_rmsnorm_ada_2560_bf16(&vid, &yv_proj, &attn_gate, &mlp_scale, &mlp_shift)
            .unwrap();

    let yv_ref = vid.add(&attn_gate.mul(&yv_proj).unwrap()).unwrap();
    let hv2_ref = fast::rms_norm(&yv_ref, None, 1e-5)
        .unwrap()
        .mul(&mlp_scale)
        .unwrap()
        .add(&mlp_shift)
        .unwrap();

    assert_eq!(yv.shape(), vec![n as i32, d as i32]);
    assert_eq!(hv2.shape(), vec![n as i32, d as i32]);
    assert_eq!(yv.dtype(), Dtype::BFloat16);
    assert_eq!(hv2.dtype(), Dtype::BFloat16);

    let psnr_yv = psnr_db(&yv, &yv_ref);
    let psnr_hv2 = psnr_db(&hv2, &hv2_ref);
    assert!(
        psnr_yv >= 50.0,
        "fused_res_gate_rmsnorm_ada_2560_bf16 yv PSNR {psnr_yv:.2} dB < 50 dB"
    );
    assert!(
        psnr_hv2 >= 50.0,
        "fused_res_gate_rmsnorm_ada_2560_bf16 hv2 PSNR {psnr_hv2:.2} dB < 50 dB"
    );
}

#[test]
fn test_fused_swiglu_gu_bf16() {
    let _guard = init_test_mlx();
    let n = 13usize;
    let gu_dim = 13824usize;
    let hidden = 6912usize;

    let gu = bf16_array(
        &deterministic_vec(n * gu_dim, 301, 2.5),
        &[n as i32, gu_dim as i32],
    );

    let actual = fused_swiglu_gu_bf16(&gu).unwrap();

    let mut parts = ops::split(&gu, 2, -1).unwrap();
    let up = parts.pop().unwrap();
    let gate = parts.pop().unwrap();
    let reference = ops::silu(&gate).unwrap().mul(&up).unwrap();

    assert_eq!(actual.shape(), vec![n as i32, hidden as i32]);
    assert_eq!(actual.dtype(), Dtype::BFloat16);
    let psnr = psnr_db(&actual, &reference);
    assert!(
        psnr >= 50.0,
        "fused_swiglu_gu_bf16 PSNR {psnr:.2} dB < 50 dB"
    );
}

#[test]
fn test_fused_res_gate_bf16() {
    let _guard = init_test_mlx();
    let n = 23usize;
    let d = 2560usize;

    let yv = bf16_array(&deterministic_vec(n * d, 401, 1.5), &[n as i32, d as i32]);
    let mlp_v = bf16_array(&deterministic_vec(n * d, 402, 1.5), &[n as i32, d as i32]);
    let mlp_gate = bf16_array(&deterministic_vec(d, 403, 0.9), &[d as i32]);

    let actual = fused_res_gate_bf16(&yv, &mlp_v, &mlp_gate).unwrap();
    let reference = yv.add(&mlp_gate.mul(&mlp_v).unwrap()).unwrap();

    assert_eq!(actual.shape(), vec![n as i32, d as i32]);
    assert_eq!(actual.dtype(), Dtype::BFloat16);
    let psnr = psnr_db(&actual, &reference);
    assert!(
        psnr >= 50.0,
        "fused_res_gate_bf16 PSNR {psnr:.2} dB < 50 dB"
    );
}

#[test]
fn test_fused_qkv_qknorm_rope_pack_joint_sdpa_bf16() {
    let _guard = init_test_mlx();
    // Non-multiple-of-4 window counts and lengths
    let n_vid = 37usize;
    let b_win = 3usize;
    let n_tok = 7usize;
    let n_txt = 5usize;
    let heads = 20usize;
    let head_dim = 128usize;

    let qkv_v = bf16_array(
        &deterministic_vec(n_vid * 7680, 501, 1.5),
        &[n_vid as i32, 7680],
    );
    let norm_q = bf16_array(&deterministic_vec(head_dim, 502, 1.2), &[head_dim as i32]);
    let norm_k = bf16_array(&deterministic_vec(head_dim, 503, 1.2), &[head_dim as i32]);

    // Build [N_vid, 64] FP32 cos/sin with trailing pair 63 padded to (1.0, 0.0).
    let mut cos_vec = Vec::with_capacity(n_vid * 64);
    let mut sin_vec = Vec::with_capacity(n_vid * 64);
    for tok in 0..n_vid {
        for p in 0..64 {
            if p == 63 {
                cos_vec.push(1.0f32);
                sin_vec.push(0.0f32);
            } else {
                let angle = ((tok + 1) as f32) * 0.03 * ((p + 1) as f32);
                cos_vec.push(angle.cos());
                sin_vec.push(angle.sin());
            }
        }
    }
    let cos_h = MlxArray::from_slice_f32(&cos_vec, &[n_vid as i32, 64]).unwrap();
    let sin_h = MlxArray::from_slice_f32(&sin_vec, &[n_vid as i32, 64]).unwrap();

    let qt = bf16_array(
        &deterministic_vec(heads * n_txt * head_dim, 504, 1.0),
        &[heads as i32, n_txt as i32, head_dim as i32],
    );
    let kt = bf16_array(
        &deterministic_vec(heads * n_txt * head_dim, 505, 1.0),
        &[heads as i32, n_txt as i32, head_dim as i32],
    );
    let vt = bf16_array(
        &deterministic_vec(heads * n_txt * head_dim, 506, 1.0),
        &[heads as i32, n_txt as i32, head_dim as i32],
    );

    let bucket_ids: Vec<i32> = (0..(b_win * n_tok))
        .map(|i| ((i * 11 + 3) % n_vid) as i32)
        .collect();
    let bucket_indices = MlxArray::from_slice_i32(&bucket_ids, &[(b_win * n_tok) as i32]).unwrap();

    let (q_pack, k_pack, v_pack) = fused_qkv_qknorm_rope_pack_joint_sdpa_bf16(
        &qkv_v,
        &norm_q,
        &norm_k,
        &cos_h,
        &sin_h,
        &qt,
        &kt,
        &vt,
        &bucket_indices,
        b_win,
        n_tok,
        n_txt,
    )
    .unwrap();

    // Eager reference
    let mut parts = ops::split(&qkv_v, 3, -1).unwrap();
    let vv = parts
        .pop()
        .unwrap()
        .reshape(&[n_vid as i32, heads as i32, head_dim as i32])
        .unwrap()
        .swapaxes(0, 1)
        .unwrap();
    let kv = parts
        .pop()
        .unwrap()
        .reshape(&[n_vid as i32, heads as i32, head_dim as i32])
        .unwrap()
        .swapaxes(0, 1)
        .unwrap();
    let qv = parts
        .pop()
        .unwrap()
        .reshape(&[n_vid as i32, heads as i32, head_dim as i32])
        .unwrap()
        .swapaxes(0, 1)
        .unwrap();

    let qv_n = fast::rms_norm(&qv, Some(&norm_q), 1e-5)
        .unwrap()
        .astype(Dtype::Float32)
        .unwrap();
    let kv_n = fast::rms_norm(&kv, Some(&norm_k), 1e-5)
        .unwrap()
        .astype(Dtype::Float32)
        .unwrap();

    let apply_rope = |x: &MlxArray| -> MlxArray {
        let pairs = x.reshape(&[heads as i32, n_vid as i32, 64, 2]).unwrap();
        let mut ab = ops::split(&pairs, 2, -1).unwrap();
        let b = ab.pop().unwrap().squeeze_axis(-1).unwrap();
        let a = ab.pop().unwrap().squeeze_axis(-1).unwrap();
        let c = cos_h.expand_dims(0).unwrap();
        let s = sin_h.expand_dims(0).unwrap();
        let ye = a.mul(&c).unwrap().sub(&b.mul(&s).unwrap()).unwrap();
        let yo = b.mul(&c).unwrap().add(&a.mul(&s).unwrap()).unwrap();
        ops::stack(&[&ye, &yo], -1)
            .unwrap()
            .reshape(&[heads as i32, n_vid as i32, head_dim as i32])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap()
    };

    let qv_r = apply_rope(&qv_n);
    let kv_r = apply_rope(&kv_n);

    let mut q_wins = Vec::with_capacity(b_win);
    let mut k_wins = Vec::with_capacity(b_win);
    let mut v_wins = Vec::with_capacity(b_win);
    for b in 0..b_win {
        let w_idx = bucket_indices
            .slice_axis(0, (b * n_tok) as i32, ((b + 1) * n_tok) as i32)
            .unwrap();
        let qw = ops::take_axis(&qv_r, &w_idx, 1).unwrap();
        let kw = ops::take_axis(&kv_r, &w_idx, 1).unwrap();
        let vw = ops::take_axis(&vv, &w_idx, 1).unwrap();
        q_wins.push(ops::concatenate(&[&qw, &qt], 1).unwrap());
        k_wins.push(ops::concatenate(&[&kw, &kt], 1).unwrap());
        v_wins.push(ops::concatenate(&[&vw, &vt], 1).unwrap());
    }
    let q_refs: Vec<&MlxArray> = q_wins.iter().collect();
    let k_refs: Vec<&MlxArray> = k_wins.iter().collect();
    let v_refs: Vec<&MlxArray> = v_wins.iter().collect();
    let q_ref = ops::stack(&q_refs, 0).unwrap();
    let k_ref = ops::stack(&k_refs, 0).unwrap();
    let v_ref = ops::stack(&v_refs, 0).unwrap();

    let expected_shape = vec![
        b_win as i32,
        heads as i32,
        (n_tok + n_txt) as i32,
        head_dim as i32,
    ];
    assert_eq!(q_pack.shape(), expected_shape);
    assert_eq!(k_pack.shape(), expected_shape);
    assert_eq!(v_pack.shape(), expected_shape);

    let psnr_q = psnr_db(&q_pack, &q_ref);
    let psnr_k = psnr_db(&k_pack, &k_ref);
    let psnr_v = psnr_db(&v_pack, &v_ref);
    assert!(psnr_q >= 50.0, "q_pack PSNR {psnr_q:.2} dB < 50 dB");
    assert!(psnr_k >= 50.0, "k_pack PSNR {psnr_k:.2} dB < 50 dB");
    assert!(psnr_v >= 50.0, "v_pack PSNR {psnr_v:.2} dB < 50 dB");
}

#[test]
fn test_unpack_sdpa_all_vid_bf16() {
    let _guard = init_test_mlx();
    let n_vid = 29usize;
    let heads = 20usize;
    let head_dim = 128usize;

    let packed = bf16_array(
        &deterministic_vec(heads * n_vid * head_dim, 601, 2.0),
        &[heads as i32, n_vid as i32, head_dim as i32],
    );
    // Bijection permutation over 0..29 (gcd(7, 29) = 1).
    let perm: Vec<i32> = (0..n_vid).map(|i| ((i * 7 + 5) % n_vid) as i32).collect();
    let inv_perm = MlxArray::from_slice_i32(&perm, &[n_vid as i32]).unwrap();

    let actual = unpack_sdpa_all_vid_bf16(&packed, &inv_perm, n_vid).unwrap();
    let reference = ops::take_axis(&packed, &inv_perm, 1)
        .unwrap()
        .swapaxes(0, 1)
        .unwrap()
        .reshape(&[n_vid as i32, 2560])
        .unwrap();

    assert_eq!(actual.shape(), vec![n_vid as i32, 2560]);
    assert_eq!(actual.dtype(), Dtype::BFloat16);
    let psnr = psnr_db(&actual, &reference);
    assert!(
        psnr >= 50.0,
        "unpack_sdpa_all_vid_bf16 PSNR {psnr:.2} dB < 50 dB"
    );
}

#[test]
fn test_ndhwc_groupnorm_silu_causal_pad_bf16() {
    let _guard = init_test_mlx();
    let (b, t, h, w, c) = (1usize, 3usize, 7usize, 9usize, 128usize);
    let num_groups = 32usize;
    let eps = 1e-6f32;

    let x = bf16_array(
        &deterministic_vec(b * t * h * w * c, 701, 2.0),
        &[b as i32, t as i32, h as i32, w as i32, c as i32],
    );
    let weight = bf16_array(&deterministic_vec(c, 702, 1.5), &[c as i32]);
    let bias = bf16_array(&deterministic_vec(c, 703, 0.5), &[c as i32]);

    let actual = ndhwc_groupnorm_silu_causal_pad_bf16(&x, &weight, &bias, num_groups, eps).unwrap();
    let gn = GroupNorm3D::new(weight, bias, num_groups, eps).unwrap();
    let reference = framewise_norm_silu(&gn, &x).unwrap();

    assert_eq!(
        actual.shape(),
        vec![b as i32, t as i32, h as i32, w as i32, c as i32]
    );
    assert_eq!(actual.dtype(), Dtype::BFloat16);
    let psnr = psnr_db(&actual, &reference);
    assert!(
        psnr >= 50.0,
        "ndhwc_groupnorm_silu_causal_pad_bf16 PSNR {psnr:.2} dB < 50 dB"
    );
}

#[test]
fn test_ndhwc_upsample3d_shuffle_bf16() {
    let _guard = init_test_mlx();
    let (b, t, h, w, c) = (1usize, 3usize, 5usize, 7usize, 64usize);

    // 1. Temporal + first chunk (drops frame 1: T_out = 3*2 - 1 = 5)
    let x_temp = bf16_array(
        &deterministic_vec(b * t * h * w * c * 8, 801, 2.0),
        &[b as i32, t as i32, h as i32, w as i32, (c * 8) as i32],
    );
    let actual_first = ndhwc_upsample3d_shuffle_bf16(&x_temp, false, true).unwrap();
    let shuffled_full = x_temp
        .reshape(&[b as i32, t as i32, h as i32, w as i32, 2, 2, 2, c as i32])
        .unwrap()
        .transpose_axes(&[0, 1, 6, 2, 4, 3, 5, 7])
        .unwrap()
        .reshape(&[
            b as i32,
            (t * 2) as i32,
            (h * 2) as i32,
            (w * 2) as i32,
            c as i32,
        ])
        .unwrap();
    let f0 = shuffled_full.slice_axis(1, 0, 1).unwrap();
    let rest = shuffled_full.slice_axis(1, 2, (t * 2) as i32).unwrap();
    let ref_first = ops::concatenate(&[&f0, &rest], 1).unwrap();

    assert_eq!(actual_first.shape(), ref_first.shape());
    assert!(psnr_db(&actual_first, &ref_first) >= 50.0);

    // 2. Temporal + subsequent chunk (keeps all frames: T_out = 6)
    let actual_next = ndhwc_upsample3d_shuffle_bf16(&x_temp, false, false).unwrap();
    assert_eq!(actual_next.shape(), shuffled_full.shape());
    assert!(psnr_db(&actual_next, &shuffled_full) >= 50.0);

    // 3. Spatial-only (factor = 4, T_out = 3 even when is_first_chunk = true)
    let x_spat = bf16_array(
        &deterministic_vec(b * t * h * w * c * 4, 802, 2.0),
        &[b as i32, t as i32, h as i32, w as i32, (c * 4) as i32],
    );
    let actual_spat = ndhwc_upsample3d_shuffle_bf16(&x_spat, true, true).unwrap();
    let ref_spat = x_spat
        .reshape(&[b as i32, t as i32, h as i32, w as i32, 2, 2, 1, c as i32])
        .unwrap()
        .transpose_axes(&[0, 1, 6, 2, 4, 3, 5, 7])
        .unwrap()
        .reshape(&[b as i32, t as i32, (h * 2) as i32, (w * 2) as i32, c as i32])
        .unwrap();

    assert_eq!(actual_spat.shape(), ref_spat.shape());
    assert!(psnr_db(&actual_spat, &ref_spat) >= 50.0);
}

#[test]
fn test_ndhwc_to_rgb24_finite_bf16_exact_and_non_finite_flags() {
    let _guard = init_test_mlx();
    let (b, t, h, w) = (1usize, 3usize, 17usize, 19usize);
    let shape = [b as i32, t as i32, h as i32, w as i32, 3];
    let total = b * t * h * w * 3;

    // Values spanning [-1.5, 1.5] to exercise clamping and rounding.
    let finite_vals = deterministic_vec(total, 901, 1.5);
    let x_finite = bf16_array(&finite_vals, &shape);

    let (rgb_arr, non_finite_arr) = ndhwc_to_rgb24_finite_bf16(&x_finite).unwrap();
    array::eval(&[&rgb_arr, &non_finite_arr]).unwrap();
    assert_eq!(rgb_arr.shape(), shape.to_vec());
    assert_eq!(rgb_arr.dtype(), Dtype::UInt8);
    assert_eq!(non_finite_arr.shape(), vec![1]);
    assert_eq!(non_finite_arr.dtype(), Dtype::Bool);

    let kernel_bytes = rgb_arr.to_vec_u8().unwrap();
    let kernel_non_finite = non_finite_arr.item_bool().unwrap();
    let (ref_bytes, ref_all_finite) = ndhwc_to_rgb24(&x_finite).unwrap();

    assert!(
        !kernel_non_finite,
        "expected non_finite=false on finite input"
    );
    assert!(ref_all_finite);
    assert_eq!(kernel_bytes, ref_bytes, "RGB24 bytes must match exactly");

    // Verify VideoAutoencoder3D::set_use_metal_kernels + ndhwc_to_rgb24_opt parity.
    let mut vae = VideoAutoencoder3D::new(None, None);
    assert!(!vae.use_metal_kernels());
    vae.set_use_metal_kernels(true);
    assert!(vae.use_metal_kernels());
    let (opt_bytes, opt_finite) = vae.ndhwc_to_rgb24_bytes(&x_finite).unwrap();
    assert!(opt_finite);
    assert_eq!(opt_bytes, ref_bytes);

    // Non-finite detection: NaN, +Inf, -Inf placed near the tail (multi-threadgroup).
    for (label, bad_val) in [
        ("NaN", f32::NAN),
        ("+Inf", f32::INFINITY),
        ("-Inf", f32::NEG_INFINITY),
    ] {
        let mut vals = finite_vals.clone();
        vals[total - 7] = bad_val;
        let x_bad = bf16_array(&vals, &shape);

        let (_rgb_bad, nf_bad) = ndhwc_to_rgb24_finite_bf16(&x_bad).unwrap();
        array::eval(&[&nf_bad]).unwrap();
        assert!(
            nf_bad.item_bool().unwrap(),
            "expected non_finite=true for {label}"
        );

        let (_bytes_opt, all_fin_opt) = ndhwc_to_rgb24_opt(&x_bad, true).unwrap();
        assert!(
            !all_fin_opt,
            "ndhwc_to_rgb24_opt must report all_finite=false for {label}"
        );
    }
}

#[test]
fn test_conv3d_via_conv2d_matches_conv3d_stride1_and_stride2_streaming() {
    let _guard = init_test_mlx();
    let opt = VaeOptFlags {
        conv3d_via_conv2d: true,
        ..VaeOptFlags::default()
    };

    for (stride, spatial_same, seed) in [((1, 1, 1), true, 901usize), ((2, 2, 2), false, 902usize)]
    {
        let (out_c, kt, kh, kw, in_c) = (16usize, 3usize, 3usize, 3usize, 12usize);
        let w = bf16_array(
            &deterministic_vec(out_c * kt * kh * kw * in_c, seed, 0.25),
            &[out_c as i32, kt as i32, kh as i32, kw as i32, in_c as i32],
        );
        let bias = bf16_array(&deterministic_vec(out_c, seed + 10, 0.1), &[out_c as i32]);

        let mut conv_ref = InflatedCausalConv3d::from_ndhwc_weights(
            w.clone(),
            Some(bias.clone()),
            stride,
            (1, 1, 1),
            1,
            spatial_same,
        )
        .unwrap();
        let mut conv_opt = InflatedCausalConv3d::from_ndhwc_weights(
            w,
            Some(bias),
            stride,
            (1, 1, 1),
            1,
            spatial_same,
        )
        .unwrap();

        // Non-streaming check.
        let x = bf16_array(
            &deterministic_vec(1 * 5 * 9 * 11 * in_c, seed + 20, 1.0),
            &[1, 5, 9, 11, in_c as i32],
        );
        let y_ref = conv_ref.forward(&x).unwrap();
        let y_opt = conv_opt.forward_with_opt(&x, opt).unwrap();
        assert_eq!(y_opt.shape(), y_ref.shape());
        let psnr = psnr_db(&y_opt, &y_ref);
        assert!(
            psnr >= 50.0,
            "stride {stride:?} non-streaming conv3d_via_conv2d PSNR {psnr:.2} dB < 50 dB"
        );

        // Two-chunk streaming check (5 + 4 frames).
        conv_ref.set_streaming(true);
        conv_opt.set_streaming(true);
        let x1 = bf16_array(
            &deterministic_vec(1 * 5 * 9 * 11 * in_c, seed + 30, 1.0),
            &[1, 5, 9, 11, in_c as i32],
        );
        let x2 = bf16_array(
            &deterministic_vec(1 * 4 * 9 * 11 * in_c, seed + 40, 1.0),
            &[1, 4, 9, 11, in_c as i32],
        );
        let y1_ref = conv_ref.forward(&x1).unwrap();
        let y1_opt = conv_opt.forward_with_opt(&x1, opt).unwrap();
        let y2_ref = conv_ref.forward(&x2).unwrap();
        let y2_opt = conv_opt.forward_with_opt(&x2, opt).unwrap();
        assert_eq!(y1_opt.shape(), y1_ref.shape());
        assert_eq!(y2_opt.shape(), y2_ref.shape());
        let p1 = psnr_db(&y1_opt, &y1_ref);
        let p2 = psnr_db(&y2_opt, &y2_ref);
        assert!(
            p1 >= 50.0 && p2 >= 50.0,
            "stride {stride:?} streaming conv3d_via_conv2d PSNR ({p1:.2}, {p2:.2}) dB < 50 dB"
        );
    }
}

#[test]
fn test_conv3d_via_conv2d_bf16_tap_cancellation_counterexample() {
    let _guard = init_test_mlx();
    let opt = VaeOptFlags {
        conv3d_via_conv2d: true,
        ..VaeOptFlags::default()
    };

    // 1. Astra's exact BF16 intra+cross-tap cancellation counterexample for stride.0 == 2:
    //    Tap 0 sums (1024 + 3), tap 1 adds (-1024 + 0), tap 2 adds (0 + 0).
    //    Per-tap BF16 conv2d would round bf16(1024 + 3) -> 1024 and cancel to 0.0!
    //    Delegating stride.0 > 1 to native conv3d preserves FP32 cross-tap accumulation -> 3.0.
    let w_s2 = bf16_array(&[1.0; 6], &[1, 3, 1, 1, 2]);
    let x_s2 = bf16_array(&[1024.0, 3.0, -1024.0, 0.0, 0.0, 0.0], &[1, 3, 1, 1, 2]);

    let mut conv_s2_ref = InflatedCausalConv3d::from_ndhwc_weights(
        w_s2.clone(),
        None,
        (2, 1, 1),
        (1, 1, 1),
        1,
        false,
    )
    .unwrap();
    let mut conv_s2_opt =
        InflatedCausalConv3d::from_ndhwc_weights(w_s2, None, (2, 1, 1), (1, 1, 1), 1, false)
            .unwrap();

    let y_s2_ref = conv_s2_ref.forward(&x_s2).unwrap();
    let y_s2_opt = conv_s2_opt.forward_with_opt(&x_s2, opt).unwrap();
    assert_eq!(y_s2_opt.shape(), vec![1, 2, 1, 1, 1]);
    assert_eq!(
        y_s2_opt.to_vec_bf16().unwrap(),
        y_s2_ref.to_vec_bf16().unwrap(),
        "stride.0==2 conv3d_via_conv2d must be bit-identical to native conv3d"
    );
    let vals_s2 = y_s2_opt
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    assert!(
        (vals_s2[1] - 3.0).abs() < 1e-3,
        "stride.0==2 BF16 cancellation counterexample failed: got {}, expected 3.0 (not 0.0)",
        vals_s2[1]
    );

    // 2. stride.0 == 1 cross-tap BF16 cancellation counterexample:
    //    Taps [1024, 3, -1024]: BF16 tap accumulation yields bf16(bf16(1024+3) - 1024) = 0.0,
    //    whereas FP32 cross-tap accumulation yields bf16(1024 + 3 - 1024) = 3.0.
    let w_s1 = bf16_array(&[1.0; 3], &[1, 3, 1, 1, 1]);
    let x_s1 = bf16_array(&[1024.0, 3.0, -1024.0], &[1, 3, 1, 1, 1]);

    let mut conv_s1_ref = InflatedCausalConv3d::from_ndhwc_weights(
        w_s1.clone(),
        None,
        (1, 1, 1),
        (1, 1, 1),
        1,
        false,
    )
    .unwrap();
    let mut conv_s1_opt =
        InflatedCausalConv3d::from_ndhwc_weights(w_s1, None, (1, 1, 1), (1, 1, 1), 1, false)
            .unwrap();

    let y_s1_ref = conv_s1_ref.forward(&x_s1).unwrap();
    let y_s1_opt = conv_s1_opt.forward_with_opt(&x_s1, opt).unwrap();
    assert_eq!(y_s1_opt.shape(), vec![1, 3, 1, 1, 1]);
    let vals_s1 = y_s1_opt
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    assert!(
        (vals_s1[2] - 3.0).abs() < 1e-3,
        "stride.0==1 FP32 tap accumulation counterexample failed: got {}, expected 3.0 (not 0.0)",
        vals_s1[2]
    );
    assert_eq!(
        y_s1_opt.to_vec_bf16().unwrap(),
        y_s1_ref.to_vec_bf16().unwrap(),
        "stride.0==1 single-channel counterexample must match native conv3d"
    );

    // 3. Random 3x3x3 stride.0 == 1 BF16 conv with bias closely matches native conv3d.
    let (out_c, in_c) = (16usize, 12usize);
    let w_rand = bf16_array(
        &deterministic_vec(out_c * 3 * 3 * 3 * in_c, 955, 0.25),
        &[out_c as i32, 3, 3, 3, in_c as i32],
    );
    let b_rand = bf16_array(&deterministic_vec(out_c, 956, 0.1), &[out_c as i32]);
    let x_rand = bf16_array(
        &deterministic_vec(5 * 9 * 11 * in_c, 957, 1.0),
        &[1, 5, 9, 11, in_c as i32],
    );
    let mut c_ref = InflatedCausalConv3d::from_ndhwc_weights(
        w_rand.clone(),
        Some(b_rand.clone()),
        (1, 1, 1),
        (1, 1, 1),
        1,
        true,
    )
    .unwrap();
    let mut c_opt = InflatedCausalConv3d::from_ndhwc_weights(
        w_rand,
        Some(b_rand),
        (1, 1, 1),
        (1, 1, 1),
        1,
        true,
    )
    .unwrap();
    let yr = c_ref.forward(&x_rand).unwrap();
    let yo = c_opt.forward_with_opt(&x_rand, opt).unwrap();
    let psnr = psnr_db(&yo, &yr);
    assert!(
        psnr >= 55.0,
        "stride.0==1 FP32-accumulated conv3d_via_conv2d PSNR {psnr:.2} dB < 55 dB"
    );
}

#[test]
fn test_nadit_kernels_match_unfused_dit_counterparts() {
    let _guard = init_test_mlx();
    let d = 2560usize;

    // 1. fused_rmsnorm_ada_2560_bf16 vs dit::unfused_rms_norm_mod
    let n1 = 17usize;
    let x1 = bf16_array(
        &deterministic_vec(n1 * d, 1101, 2.0),
        &[n1 as i32, d as i32],
    );
    let sc1 = bf16_array(&deterministic_vec(d, 1102, 1.5), &[d as i32]);
    let sh1 = bf16_array(&deterministic_vec(d, 1103, 0.5), &[d as i32]);
    let k1 = fused_rmsnorm_ada_2560_bf16(&x1, &sc1, &sh1).unwrap();
    let u1 = unfused_rms_norm_mod(&x1, &sc1, &sh1).unwrap();
    assert_eq!(
        k1.to_vec_bf16().unwrap(),
        u1.to_vec_bf16().unwrap(),
        "fused_rmsnorm_ada_2560_bf16 must match unfused_rms_norm_mod bit-identically"
    );

    // 2. fused_res_gate_rmsnorm_ada_2560_bf16 vs dit::unfused_res_gate_rmsnorm_ada
    let n2 = 19usize;
    let vid2 = bf16_array(
        &deterministic_vec(n2 * d, 1201, 1.5),
        &[n2 as i32, d as i32],
    );
    let proj2 = bf16_array(
        &deterministic_vec(n2 * d, 1202, 1.2),
        &[n2 as i32, d as i32],
    );
    let gate2 = bf16_array(&deterministic_vec(d, 1203, 0.8), &[d as i32]);
    let msc2 = bf16_array(&deterministic_vec(d, 1204, 1.3), &[d as i32]);
    let msh2 = bf16_array(&deterministic_vec(d, 1205, 0.4), &[d as i32]);
    let (ky2, kh2) =
        fused_res_gate_rmsnorm_ada_2560_bf16(&vid2, &proj2, &gate2, &msc2, &msh2).unwrap();
    let (uy2, uh2) = unfused_res_gate_rmsnorm_ada(&vid2, &proj2, &gate2, &msc2, &msh2).unwrap();
    assert_eq!(
        ky2.to_vec_bf16().unwrap(),
        uy2.to_vec_bf16().unwrap(),
        "fused_res_gate_rmsnorm_ada_2560_bf16 yv must match unfused bit-identically"
    );
    assert_eq!(
        kh2.to_vec_bf16().unwrap(),
        uh2.to_vec_bf16().unwrap(),
        "fused_res_gate_rmsnorm_ada_2560_bf16 hv2 must match unfused bit-identically"
    );

    // 3. fused_swiglu_gu_bf16 vs dit::unfused_swiglu_gu
    let n3 = 13usize;
    let gu3 = bf16_array(
        &deterministic_vec(n3 * 13824, 1301, 2.5),
        &[n3 as i32, 13824],
    );
    let k3 = fused_swiglu_gu_bf16(&gu3).unwrap();
    let u3 = unfused_swiglu_gu(&gu3).unwrap();
    assert_eq!(
        k3.to_vec_bf16().unwrap(),
        u3.to_vec_bf16().unwrap(),
        "fused_swiglu_gu_bf16 must match unfused_swiglu_gu bit-identically"
    );

    // 4. fused_res_gate_bf16 vs dit::unfused_res_gate
    let n4 = 23usize;
    let yv4 = bf16_array(
        &deterministic_vec(n4 * d, 1401, 1.5),
        &[n4 as i32, d as i32],
    );
    let mlp4 = bf16_array(
        &deterministic_vec(n4 * d, 1402, 1.5),
        &[n4 as i32, d as i32],
    );
    let mg4 = bf16_array(&deterministic_vec(d, 1403, 0.9), &[d as i32]);
    let k4 = fused_res_gate_bf16(&yv4, &mlp4, &mg4).unwrap();
    let u4 = unfused_res_gate(&yv4, &mlp4, &mg4).unwrap();
    assert_eq!(
        k4.to_vec_bf16().unwrap(),
        u4.to_vec_bf16().unwrap(),
        "fused_res_gate_bf16 must match unfused_res_gate bit-identically"
    );

    // 5. fused_qkv_qknorm_rope_pack_joint_sdpa_bf16 vs dit::unfused_qkv_qknorm_rope_pack_joint_sdpa
    let vid_shape = (2usize, 3usize, 4usize);
    let n_vid = vid_shape.0 * vid_shape.1 * vid_shape.2; // 24
    let b_win = 2usize;
    let n_tok = 6usize;
    let n_txt = 5usize;
    let heads = 20usize;
    let head_dim = 128usize;

    let qkv_v = bf16_array(
        &deterministic_vec(n_vid * 7680, 1501, 1.5),
        &[n_vid as i32, 7680],
    );
    let norm_q = bf16_array(&deterministic_vec(head_dim, 1502, 1.2), &[head_dim as i32]);
    let norm_k = bf16_array(&deterministic_vec(head_dim, 1503, 1.2), &[head_dim as i32]);
    let qt = bf16_array(
        &deterministic_vec(heads * n_txt * head_dim, 1504, 1.0),
        &[heads as i32, n_txt as i32, head_dim as i32],
    );
    let kt = bf16_array(
        &deterministic_vec(heads * n_txt * head_dim, 1505, 1.0),
        &[heads as i32, n_txt as i32, head_dim as i32],
    );
    let vt = bf16_array(
        &deterministic_vec(heads * n_txt * head_dim, 1506, 1.0),
        &[heads as i32, n_txt as i32, head_dim as i32],
    );
    let bucket_ids: Vec<i32> = (0..(b_win * n_tok))
        .map(|i| ((i * 7 + 5) % n_vid) as i32)
        .collect();
    let bucket_indices = MlxArray::from_slice_i32(&bucket_ids, &[(b_win * n_tok) as i32]).unwrap();

    let mut rope_cache = RopeCache::new();
    let (cos_h, sin_h) = rope_cache
        .get_or_build_mm_rope_f32_padded(vid_shape, n_txt)
        .unwrap();
    let (kq, kk, kv) = fused_qkv_qknorm_rope_pack_joint_sdpa_bf16(
        &qkv_v,
        &norm_q,
        &norm_k,
        &cos_h,
        &sin_h,
        &qt,
        &kt,
        &vt,
        &bucket_indices,
        b_win,
        n_tok,
        n_txt,
    )
    .unwrap();
    let (uq, uk, uv) = unfused_qkv_qknorm_rope_pack_joint_sdpa(
        &qkv_v,
        &norm_q,
        &norm_k,
        vid_shape,
        &qt,
        &kt,
        &vt,
        &bucket_indices,
        b_win,
        n_tok,
        &mut rope_cache,
    )
    .unwrap();
    assert_eq!(
        kq.to_vec_bf16().unwrap(),
        uq.to_vec_bf16().unwrap(),
        "q_pack must match unfused counterpart bit-identically"
    );
    assert_eq!(
        kk.to_vec_bf16().unwrap(),
        uk.to_vec_bf16().unwrap(),
        "k_pack must match unfused counterpart bit-identically"
    );
    assert_eq!(
        kv.to_vec_bf16().unwrap(),
        uv.to_vec_bf16().unwrap(),
        "v_pack must match unfused counterpart bit-identically"
    );

    // 6. unpack_sdpa_all_vid_bf16 vs dit::unfused_unpack_sdpa_all_vid
    let n6 = 29usize;
    let packed6 = bf16_array(
        &deterministic_vec(heads * n6 * head_dim, 1601, 2.0),
        &[heads as i32, n6 as i32, head_dim as i32],
    );
    let perm6: Vec<i32> = (0..n6).map(|i| ((i * 7 + 5) % n6) as i32).collect();
    let inv_perm6 = MlxArray::from_slice_i32(&perm6, &[n6 as i32]).unwrap();
    let k6 = unpack_sdpa_all_vid_bf16(&packed6, &inv_perm6, n6).unwrap();
    let u6 = unfused_unpack_sdpa_all_vid(&packed6, &inv_perm6, n6).unwrap();
    assert_eq!(
        k6.to_vec_bf16().unwrap(),
        u6.to_vec_bf16().unwrap(),
        "unpack_sdpa_all_vid_bf16 must match unfused_unpack_sdpa_all_vid bit-identically"
    );

    // 7. Full real-width NaDiT block baseline vs Tier 1 (T1-3 + T1-4 Metal kernels) >= 60 dB!
    for share_vid_qkv in [false, true] {
        let tier1_flags = DitOptFlags {
            block0_shared_qkv: share_vid_qkv,
            batched_cfg_vid_gemm: true,
            fused_mlp_gu: true,
            bucketed_window_sdpa: true,
            use_metal_kernels: true,
            cache_txt_in: true,
        };
        let ((b_vp, b_tp, b_vn, b_tn), (t_vp, t_tp, t_vn, t_tn)) =
            run_synthetic_block_cfg_ab((2, 6, 8), 58, 64, share_vid_qkv, &tier1_flags)
                .expect("synthetic real-width NaDiT block A/B must succeed");
        for (label, base, tier1) in [
            ("vid_pos", &b_vp, &t_vp),
            ("txt_pos", &b_tp, &t_tp),
            ("vid_neg", &b_vn, &t_vn),
            ("txt_neg", &b_tn, &t_tn),
        ] {
            let psnr = psnr_db(tier1, base);
            assert!(
                psnr >= 60.0,
                "NaDiT block baseline vs Tier 1 ({label}, share_vid_qkv={share_vid_qkv}) PSNR {psnr:.2} dB < 60 dB"
            );
        }
    }
}

#[test]
fn test_tier1_lossless_block_bit_exact_against_baseline() {
    let _guard = init_test_mlx();
    // 1. Exhaustive check of fused_swiglu_gu_bf16 across ALL finite bf16 gate values!
    let mut all_g = Vec::with_capacity(6912 * 10);
    let mut all_u = Vec::with_capacity(6912 * 10);
    for bits in 0u16..=0xFFFF {
        let v = bf16::from_bits(bits);
        if v.is_finite() {
            all_g.push(v);
            all_u.push(bf16::from_f32(1.25));
        }
    }
    let n_rows = all_g.len().div_ceil(6912);
    all_g.resize(n_rows * 6912, bf16::from_f32(0.0));
    all_u.resize(n_rows * 6912, bf16::from_f32(1.0));
    let mut gu_flat = Vec::with_capacity(n_rows * 13824);
    for r in 0..n_rows {
        gu_flat.extend_from_slice(&all_g[r * 6912..(r + 1) * 6912]);
        gu_flat.extend_from_slice(&all_u[r * 6912..(r + 1) * 6912]);
    }
    let gu = MlxArray::from_slice_bf16(&gu_flat, &[n_rows as i32, 13824]).unwrap();
    let k_sw = fused_swiglu_gu_bf16(&gu).unwrap().to_vec_bf16().unwrap();
    let u_sw = unfused_swiglu_gu(&gu).unwrap().to_vec_bf16().unwrap();
    assert_eq!(
        k_sw, u_sw,
        "fused_swiglu_gu_bf16 must match unfused_swiglu_gu bit-identically for all finite bf16 values"
    );

    // 2. Full Tier 1 default flags (including all 6 Metal kernels & bucketed Swin720p SDPA)
    // must match baseline bit-identically (0 differing BF16 values).
    let tier1_lossless = DitOptFlags {
        block0_shared_qkv: true,
        batched_cfg_vid_gemm: false,
        fused_mlp_gu: true,
        bucketed_window_sdpa: true,
        use_metal_kernels: true,
        cache_txt_in: true,
    };
    let ((b_vp, b_tp, b_vn, b_tn), (t_vp, t_tp, t_vn, t_tn)) =
        run_synthetic_block_cfg_ab((3, 30, 40), 58, 64, true, &tier1_lossless).unwrap();
    for (lbl, b, t) in [
        ("vid_pos", &b_vp, &t_vp),
        ("txt_pos", &b_tp, &t_tp),
        ("vid_neg", &b_vn, &t_vn),
        ("txt_neg", &b_tn, &t_tn),
    ] {
        assert_eq!(
            t.to_vec_bf16().unwrap(),
            b.to_vec_bf16().unwrap(),
            "Tier 1 lossless block output `{lbl}` must be bit-identical to baseline"
        );
    }
}
