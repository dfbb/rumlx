use std::sync::{Mutex, MutexGuard};

use half::bf16;
use rumlx_mlx::{Dtype, MlxArray, init_embedded_mlx_runtime};
use rumlx_restore::dit::{
    DitOptFlags, LinearWeight, NADIT_DIM, NADIT_NUM_BLOCKS, run_synthetic_block_cfg_ab,
    should_quantize_block, should_quantize_block_from,
};
use rumlx_restore::step_cache::{
    CacheDecision, ComputedStepOutputs, ErrorGuardedVelocityCache, FirstBlockCache,
    StepCacheController, TaylorSeerCache, TeaMagCache, build_step_cache,
    standard_protection_window, taylor_extrapolate_array, taylor_extrapolate_scalar,
    velocity_guard_protection_window,
};
use rumlx_restore::{BlockResidency, PrecisionMode, StepCacheMode};

static MLX_TEST_LOCK: Mutex<()> = Mutex::new(());

fn init_test_mlx() -> MutexGuard<'static, ()> {
    let guard = MLX_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_embedded_mlx_runtime(None, None).expect("embedded MLX runtime init must succeed");
    guard
}

fn compute_psnr_f32(reference: &[f32], candidate: &[f32]) -> f64 {
    assert_eq!(reference.len(), candidate.len());
    let mut mse = 0.0_f64;
    let mut max_abs = 0.0_f64;
    for (&r, &c) in reference.iter().zip(candidate.iter()) {
        let diff = (r as f64) - (c as f64);
        mse += diff * diff;
        max_abs = max_abs.max((r as f64).abs());
    }
    mse /= reference.len().max(1) as f64;
    if mse == 0.0 {
        return f64::INFINITY;
    }
    let peak = max_abs.max(1e-6);
    10.0 * ((peak * peak) / mse).log10()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn test_t1_3_batched_cfg_and_fused_mlp_gu_equivalence() {
    let _mlx = init_test_mlx();

    // Test both Block >= 1 (distinct pos/neg video inputs) and Block 0 (shared vid QKV).
    for share_vid_qkv in [false, true] {
        let opt_mlx_flags = DitOptFlags {
            block0_shared_qkv: share_vid_qkv,
            batched_cfg_vid_gemm: true,
            fused_mlp_gu: true,
            bucketed_window_sdpa: true,
            use_metal_kernels: false,
            cache_txt_in: true,
        };

        let ((base_vp, base_tp, base_vn, base_tn), (opt_vp, opt_tp, opt_vn, opt_tn)) =
            run_synthetic_block_cfg_ab((2, 6, 8), 58, 64, share_vid_qkv, &opt_mlx_flags)
                .expect("synthetic block A/B (MLX path) must succeed");

        for (label, base, opt) in [
            ("vid_pos", &base_vp, &opt_vp),
            ("txt_pos", &base_tp, &opt_tp),
            ("vid_neg", &base_vn, &opt_vn),
            ("txt_neg", &base_tn, &opt_tn),
        ] {
            assert_eq!(base.shape(), opt.shape(), "{label} shape mismatch");
            assert_eq!(base.dtype(), Dtype::BFloat16);
            assert_eq!(opt.dtype(), Dtype::BFloat16);

            let bv = base.to_vec_f32().unwrap();
            let ov = opt.to_vec_f32().unwrap();
            let psnr = compute_psnr_f32(&bv, &ov);
            let mad = max_abs_diff(&bv, &ov);
            assert!(
                psnr >= 45.0,
                "T1-3 MLX equivalence failed for {label} (share_vid_qkv={share_vid_qkv}): psnr={psnr:.2} dB, max_abs={mad:.5}"
            );
        }

        // Also validate full T1-3 + T1-4 Metal kernel path equivalence vs baseline.
        let opt_metal_flags = DitOptFlags {
            use_metal_kernels: true,
            ..opt_mlx_flags
        };
        let ((base_vp, base_tp, base_vn, base_tn), (m_vp, m_tp, m_vn, m_tn)) =
            run_synthetic_block_cfg_ab((2, 6, 8), 58, 64, share_vid_qkv, &opt_metal_flags)
                .expect("synthetic block A/B (Metal path) must succeed");

        for (label, base, opt) in [
            ("vid_pos", &base_vp, &m_vp),
            ("txt_pos", &base_tp, &m_tp),
            ("vid_neg", &base_vn, &m_vn),
            ("txt_neg", &base_tn, &m_tn),
        ] {
            let bv = base.to_vec_f32().unwrap();
            let ov = opt.to_vec_f32().unwrap();
            let psnr = compute_psnr_f32(&bv, &ov);
            let mad = max_abs_diff(&bv, &ov);
            assert!(
                psnr >= 45.0,
                "T1-3/T1-4 Metal equivalence failed for {label} (share_vid_qkv={share_vid_qkv}): psnr={psnr:.2} dB, max_abs={mad:.5}"
            );
        }
    }
}

#[test]
fn test_step_cache_enforces_protection_windows_and_max_consec() {
    let _mlx = init_test_mlx();

    let total_steps = 50usize;
    let (std_early, std_late) = standard_protection_window(total_steps);
    assert_eq!(std_early, 10);
    assert_eq!(std_late, 42);

    let (vel_early, vel_late) = velocity_guard_protection_window(total_steps);
    assert_eq!(vel_early, 11);
    assert_eq!(vel_late, 42);

    assert!(build_step_cache(StepCacheMode::Off).is_none());

    let delta_pos = MlxArray::full(&[4, 16], 1.25, Dtype::BFloat16).unwrap();
    let delta_neg = MlxArray::full(&[4, 16], -0.75, Dtype::BFloat16).unwrap();
    let residual_pos = MlxArray::full(&[4, 16], 0.5, Dtype::BFloat16).unwrap();
    let residual_neg = MlxArray::full(&[4, 16], -0.25, Dtype::BFloat16).unwrap();
    let vel_pos = MlxArray::full(&[1, 2, 2, 16], 0.8, Dtype::BFloat16).unwrap();
    let vel_neg = MlxArray::full(&[1, 2, 2, 16], -0.4, Dtype::BFloat16).unwrap();

    let modes: Vec<(&str, Box<dyn StepCacheController>, usize, usize, bool)> = vec![
        (
            "FbCache",
            Box::new(FirstBlockCache::new(0.06, 2)),
            std_early,
            std_late,
            false,
        ),
        (
            "TaylorSeer",
            Box::new(TaylorSeerCache::new(0.08, 2)),
            std_early,
            std_late,
            false,
        ),
        (
            "TeaCache",
            Box::new(TeaMagCache::new_tea(0.08, 2)),
            std_early,
            std_late,
            false,
        ),
        (
            "MagCache",
            Box::new(TeaMagCache::new_mag(0.05, 2)),
            std_early,
            std_late,
            false,
        ),
        (
            "VelocityGuard",
            Box::new(ErrorGuardedVelocityCache::new(0.05, 2)),
            vel_early,
            vel_late,
            true,
        ),
    ];

    for (name, mut ctrl, early_end, late_start, expect_vel) in modes {
        ctrl.on_chunk_start(0);
        let mut consec = 0usize;
        let mut hits = 0usize;

        for step_idx in 0..total_steps {
            let decision = ctrl
                .decide_step(step_idx, total_steps, &delta_pos, Some(&delta_neg))
                .unwrap();
            match decision {
                CacheDecision::Compute => {
                    consec = 0;
                    ctrl.record_computed(
                        step_idx,
                        &ComputedStepOutputs {
                            delta0_pos: &delta_pos,
                            delta0_neg: Some(&delta_neg),
                            residual_pos: &residual_pos,
                            residual_neg: Some(&residual_neg),
                            vel_pos: &vel_pos,
                            vel_neg: Some(&vel_neg),
                        },
                    )
                    .unwrap();
                }
                CacheDecision::ReuseResidual {
                    pos_residual: _,
                    neg_residual,
                } => {
                    assert!(!expect_vel, "{name} should return ReuseVelocity");
                    assert!(neg_residual.is_some(), "{name} must return neg_residual");
                    assert!(
                        step_idx > early_end && step_idx < late_start,
                        "{name} violated protection window at step {step_idx} (early<={early_end}, late>={late_start})"
                    );
                    consec += 1;
                    hits += 1;
                    assert!(
                        consec <= 2,
                        "{name} exceeded max_consec=2 at step {step_idx} (consec={consec})"
                    );
                }
                CacheDecision::ReuseVelocity {
                    pos_vel: _,
                    neg_vel,
                } => {
                    assert!(expect_vel, "{name} should return ReuseResidual");
                    assert!(neg_vel.is_some(), "{name} must return neg_vel");
                    assert!(
                        step_idx > early_end && step_idx < late_start,
                        "{name} violated protection window at step {step_idx} (early<={early_end}, late>={late_start})"
                    );
                    consec += 1;
                    hits += 1;
                    assert!(
                        consec <= 2,
                        "{name} exceeded max_consec=2 at step {step_idx} (consec={consec})"
                    );
                }
            }
        }

        assert!(
            hits > 0,
            "{name} must achieve hits on identical probe deltas"
        );
        let stats = ctrl.stats();
        assert_eq!(stats.hits, hits, "{name} stats.hits mismatch");
        assert_eq!(
            stats.total_steps, total_steps,
            "{name} stats.total_steps mismatch"
        );

        // Independent pos/neg drift check: if neg drifts beyond threshold while pos is identical,
        // controller must refuse to hit and return Compute.
        let drifted_neg = MlxArray::full(&[4, 16], -3.0, Dtype::BFloat16).unwrap();
        let mid_step = early_end + 1;
        ctrl.on_chunk_start(1);
        ctrl.record_computed(
            early_end,
            &ComputedStepOutputs {
                delta0_pos: &delta_pos,
                delta0_neg: Some(&delta_neg),
                residual_pos: &residual_pos,
                residual_neg: Some(&residual_neg),
                vel_pos: &vel_pos,
                vel_neg: Some(&vel_neg),
            },
        )
        .unwrap();
        let dec = ctrl
            .decide_step(mid_step, total_steps, &delta_pos, Some(&drifted_neg))
            .unwrap();
        assert!(
            matches!(dec, CacheDecision::Compute),
            "{name} must not hit when neg branch drifts beyond threshold"
        );
    }
}

#[test]
fn test_taylor_seer_exact_quadratic_extrapolation() {
    let _mlx = init_test_mlx();

    // Exact quadratic: f(t) = 2.5 * t^2 - 7.0 * t + 13.0
    let quad = |t: usize| -> f64 {
        let tf = t as f64;
        2.5 * tf * tf - 7.0 * tf + 13.0
    };

    // 1. Uniform spacing (10, 11, 12) -> 13, 14
    let hist_uniform = vec![(10, quad(10)), (11, quad(11)), (12, quad(12))];
    for target in [13usize, 14usize] {
        let pred = taylor_extrapolate_scalar(&hist_uniform, target);
        let truth = quad(target);
        assert!(
            (pred - truth).abs() < 1e-9,
            "uniform quadratic mismatch at t={target}: pred={pred}, truth={truth}"
        );
    }

    // 2. Non-uniform spacing (10, 12, 15) -> 16, 17
    let hist_nonuniform = vec![(10, quad(10)), (12, quad(12)), (15, quad(15))];
    for target in [16usize, 17usize] {
        let pred = taylor_extrapolate_scalar(&hist_nonuniform, target);
        let truth = quad(target);
        assert!(
            (pred - truth).abs() < 1e-9,
            "non-uniform quadratic mismatch at t={target}: pred={pred}, truth={truth}"
        );
    }

    // 3. Array extrapolation in Float32 for per-element distinct quadratics
    let coeffs: [(f64, f64, f64); 4] = [
        (2.5, -7.0, 13.0),
        (-1.25, 4.0, -2.0),
        (0.5, 0.25, 1.0),
        (0.0, 3.0, -5.0),
    ];
    let eval_vec = |t: usize| -> Vec<f32> {
        let tf = t as f64;
        coeffs
            .iter()
            .map(|&(a, b, c)| (a * tf * tf + b * tf + c) as f32)
            .collect()
    };
    let arr_hist = vec![
        (
            10usize,
            MlxArray::from_slice_f32(&eval_vec(10), &[2, 2]).unwrap(),
        ),
        (
            12usize,
            MlxArray::from_slice_f32(&eval_vec(12), &[2, 2]).unwrap(),
        ),
        (
            15usize,
            MlxArray::from_slice_f32(&eval_vec(15), &[2, 2]).unwrap(),
        ),
    ];
    let pred_arr = taylor_extrapolate_array(&arr_hist, 16).unwrap();
    assert_eq!(pred_arr.shape(), vec![2, 2]);
    assert_eq!(pred_arr.dtype(), Dtype::Float32);
    let pred_vals = pred_arr.to_vec_f32().unwrap();
    let truth_vals = eval_vec(16);
    for (i, (&p, &tr)) in pred_vals.iter().zip(truth_vals.iter()).enumerate() {
        assert!(
            (p - tr).abs() < 1e-3,
            "array quadratic mismatch at elem {i}: pred={p}, truth={tr}"
        );
    }

    // 4. Fallback: 1-point constant & 2-point linear
    assert!((taylor_extrapolate_scalar(&[(10, 42.0)], 11) - 42.0).abs() < 1e-12);
    assert!((taylor_extrapolate_scalar(&[(10, 20.0), (12, 26.0)], 14) - 32.0).abs() < 1e-12);
}

#[test]
fn test_q8_linear_weight_accuracy_and_block01_protected() {
    let _mlx = init_test_mlx();

    // 1. Sensitive-layer protection policy (`T2-5`): Blocks 0 and 1 are ALWAYS BF16.
    for block_idx in 0..NADIT_NUM_BLOCKS {
        assert!(
            !should_quantize_block(block_idx, PrecisionMode::Bf16, BlockResidency::Resident),
            "Bf16 mode must never quantize block {block_idx}"
        );
        assert!(
            !should_quantize_block(block_idx, PrecisionMode::Q8Mixed, BlockResidency::Streaming),
            "Streaming residency must never quantize block {block_idx}"
        );
    }
    assert!(
        !should_quantize_block(0, PrecisionMode::Q8Mixed, BlockResidency::Resident),
        "Block 0 must be protected in BF16"
    );
    assert!(
        !should_quantize_block(1, PrecisionMode::Q8Mixed, BlockResidency::Resident),
        "Block 1 must be protected in BF16"
    );
    for block_idx in 2..NADIT_NUM_BLOCKS {
        assert!(
            should_quantize_block(block_idx, PrecisionMode::Q8Mixed, BlockResidency::Resident),
            "Block {block_idx} must be quantized in Q8Mixed+Resident mode"
        );
    }
    assert!(!should_quantize_block_from(1, PrecisionMode::Q8Mixed, BlockResidency::Resident, 0));
    assert!(should_quantize_block_from(2, PrecisionMode::Q8Mixed, BlockResidency::Resident, 0));
    assert!(!should_quantize_block_from(4, PrecisionMode::Q8Mixed, BlockResidency::Resident, 5));
    assert!(should_quantize_block_from(5, PrecisionMode::Q8Mixed, BlockResidency::Resident, 5));

    // 2. Affine Q8 (`group_size=64, bits=8`) matmul accuracy vs BF16 reference on `[2560, 2560]`
    let out_dim = NADIT_DIM;
    let in_dim = NADIT_DIM;
    let batch = 16usize;

    let mut s = 0x1234_5678_9ABC_DEF0_u64;
    let mut next_bf16 = |scale: f32| -> bf16 {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0;
        bf16::from_f32(u * scale)
    };

    let w_host: Vec<bf16> = (0..(out_dim * in_dim)).map(|_| next_bf16(0.05)).collect();
    let x_host: Vec<bf16> = (0..(batch * in_dim)).map(|_| next_bf16(0.5)).collect();
    let b_host: Vec<bf16> = (0..out_dim).map(|_| next_bf16(0.02)).collect();

    let w_arr = MlxArray::from_slice_bf16(&w_host, &[out_dim as i32, in_dim as i32]).unwrap();
    let x_arr = MlxArray::from_slice_bf16(&x_host, &[batch as i32, in_dim as i32]).unwrap();
    let b_arr = MlxArray::from_slice_bf16(&b_host, &[out_dim as i32]).unwrap();

    let lin_bf16 = LinearWeight::from_bf16(w_arr.clone());
    let lin_q8 = LinearWeight::quantize_q8_affine(&w_arr).unwrap();
    assert!(!lin_bf16.is_q8());
    assert!(lin_q8.is_q8());

    let y_bf16 = lin_bf16.matmul(&x_arr, Some(&b_arr)).unwrap();
    let y_q8 = lin_q8.matmul(&x_arr, Some(&b_arr)).unwrap();

    assert_eq!(y_q8.shape(), vec![batch as i32, out_dim as i32]);
    assert_eq!(y_q8.dtype(), Dtype::BFloat16);

    let ref_vals = y_bf16.to_vec_f32().unwrap();
    let q8_vals = y_q8.to_vec_f32().unwrap();
    let psnr = compute_psnr_f32(&ref_vals, &q8_vals);
    assert!(
        psnr >= 40.0,
        "Q8 affine matmul PSNR too low: {psnr:.2} dB (expected >= 40 dB)"
    );
}
