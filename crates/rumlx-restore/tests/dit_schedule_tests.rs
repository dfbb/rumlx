use std::collections::HashSet;
use std::fs;
use std::sync::{Mutex, MutexGuard};

use half::bf16;
use rumlx_mlx::{Dtype, MlxArray, init_embedded_mlx_runtime, ops};
use rumlx_restore::dit::{
    DenseLinear, DitError, DitOptFlags, LinearWeight, NADIT_DIM, NADIT_HEAD_DIM, NADIT_HEADS,
    NADIT_MLP_HIDDEN, NADIT_NUM_BLOCKS, NaDiT3B, RopeCache, SwiGluWeights, WindowMethod,
    patchify_video, sinusoidal_embedding, unpatchify_video, window_slices,
};
use rumlx_restore::schedule::{
    DEFAULT_NUM_TRAIN_TIMESTEPS, RollingTemporalBlender, blend_temporal_chunks,
    cfg_cache_skip_steps, cfg_combine, cfg_combine_cached, check_step_finite,
    dump_noise_safetensors, euler_v_lerp_step, latent_condition_noise, load_noise_safetensors,
    sample_chunk_noises_bf16, sample_gaussian_bf16, temporal_chunks, temporal_weights,
    timestep_transform, uniform_trailing_timesteps,
};
use rumlx_restore::step_cache::{
    CacheDecision, ComputedStepOutputs, ErrorGuardedVelocityCache, FirstBlockCache,
    StepCacheController, TaylorSeerCache, TeaMagCache,
};
use rumlx_restore::{BlockResidency, PrecisionMode};
use safetensors::tensor::TensorView;

static MLX_TEST_LOCK: Mutex<()> = Mutex::new(());

fn init_test_mlx() -> MutexGuard<'static, ()> {
    let guard = MLX_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_embedded_mlx_runtime(None, None).expect("embedded MLX runtime init must succeed");
    guard
}

#[test]
fn test_schedule_timesteps_transform_and_chunk_blending() {
    let _mlx = init_test_mlx();

    // 1. uniform_trailing_timesteps(1000, 50)
    let ts = uniform_trailing_timesteps(1000, 50);
    assert_eq!(ts.len(), 50);
    assert!((ts[0] - 1000.0).abs() < 1e-4, "first={}", ts[0]);
    assert!((ts[1] - 980.0).abs() < 1e-4, "second={}", ts[1]);
    assert!((ts[49] - 20.0).abs() < 1e-4, "last={}", ts[49]);
    for w in ts.windows(2) {
        assert!(w[0] > w[1], "timesteps must strictly decrease: {w:?}");
    }
    assert!(uniform_trailing_timesteps(1000, 0).is_empty());

    // 2. timestep_transform exact reference values from `slp26.py:1465-1470`
    let tt_vid = timestep_transform(500.0, (9, 90, 120), DEFAULT_NUM_TRAIN_TIMESTEPS);
    assert!(
        (tt_vid - 618.532_17).abs() < 1e-3,
        "video timestep_transform(500, (9,90,120))={tt_vid}"
    );
    let tt_cond = timestep_transform(250.0, (90, 120, 16), DEFAULT_NUM_TRAIN_TIMESTEPS);
    assert!(
        (tt_cond - 430.031_3).abs() < 1e-3,
        "cond timestep_transform(250, (90,120,16))={tt_cond}"
    );
    let tt_img = timestep_transform(500.0, (1, 90, 120), DEFAULT_NUM_TRAIN_TIMESTEPS);
    assert!(
        (tt_img - 705.900_4).abs() < 1e-3,
        "image timestep_transform(500, (1,90,120))={tt_img}"
    );
    assert_eq!(timestep_transform(0.0, (9, 90, 120), 1000.0), 0.0);
    assert!((timestep_transform(1000.0, (9, 90, 120), 1000.0) - 1000.0).abs() < 1e-4);

    // 3. latent_condition_noise exact formula & BF16 dtype preservation
    let shape = [2, 4, 6, 16];
    let cond = MlxArray::full(&shape, 1.5, Dtype::Float32).unwrap();
    let base = MlxArray::full(&shape, 3.0, Dtype::Float32).unwrap();
    let aug = MlxArray::full(&shape, -4.0, Dtype::Float32).unwrap();
    let noisy = latent_condition_noise(&cond, &base, &aug, 0.25).unwrap();
    assert_eq!(noisy.shape(), shape);
    assert_eq!(noisy.dtype(), Dtype::Float32);

    let s = timestep_transform(250.0, (4, 6, 16), 1000.0) / 1000.0;
    let expected = (1.0 - s) * 1.5 + s * (0.1 * 3.0 + 0.05 * (-4.0));
    let noisy_vals = noisy.to_vec_f32().unwrap();
    for &v in &noisy_vals {
        assert!(
            (v - expected).abs() < 1e-5,
            "latent_condition_noise mismatch: got {v}, expected {expected}"
        );
    }

    let cond_bf16 = MlxArray::full(&shape, 2.0, Dtype::BFloat16).unwrap();
    let base_bf16 = MlxArray::full(&shape, 10.0, Dtype::BFloat16).unwrap();
    let aug_bf16 = MlxArray::full(&shape, 20.0, Dtype::BFloat16).unwrap();
    let noisy_bf16 = latent_condition_noise(&cond_bf16, &base_bf16, &aug_bf16, 0.25).unwrap();
    assert_eq!(noisy_bf16.dtype(), Dtype::BFloat16);
    assert!((noisy_bf16.to_vec_f32().unwrap()[0] - 2.0).abs() < 1e-2);

    // 4. cfg_combine, cfg_combine_cached, and euler_v_lerp_step
    let v_neg = MlxArray::full(&[1, 2, 2, 16], 1.0, Dtype::Float32).unwrap();
    let v_pos = MlxArray::full(&[1, 2, 2, 16], 3.0, Dtype::Float32).unwrap();
    let guided = cfg_combine(&v_neg, &v_pos, 7.5).unwrap();
    assert!((guided.to_vec_f32().unwrap()[0] - 16.0).abs() < 1e-5);

    let delta = v_pos.sub(&v_neg).unwrap();
    let guided_cached = cfg_combine_cached(&v_pos, &delta, 7.5).unwrap();
    assert!((guided_cached.to_vec_f32().unwrap()[0] - 16.0).abs() < 1e-5);

    let x_t = MlxArray::full(&[1, 2, 2, 16], 2.0, Dtype::Float32).unwrap();
    let vel = MlxArray::full(&[1, 2, 2, 16], 5.0, Dtype::Float32).unwrap();
    let x_next = euler_v_lerp_step(&x_t, &vel, 1000.0, 980.0, 1000.0).unwrap();
    assert!((x_next.to_vec_f32().unwrap()[0] - 1.9).abs() < 1e-5);
    assert!(check_step_finite(&[&v_pos, &v_neg, &guided, &x_next]).unwrap());

    // 5. temporal_chunks, temporal_weights, and blend_temporal_chunks
    let spans = temporal_chunks(13, 9, 3);
    assert_eq!(spans, vec![(0, 9), (6, 13)]);

    let w_left = temporal_weights(9, 0, 3);
    assert_eq!(w_left.len(), 9);
    for &w in &w_left[..6] {
        assert!((w - 1.0).abs() < 1e-6);
    }
    assert!((w_left[6] - 1.0).abs() < 1e-6);
    assert!((w_left[7] - 0.5).abs() < 1e-6);
    assert!(w_left[8].abs() < 1e-6);

    let w_right = temporal_weights(7, 3, 0);
    assert_eq!(w_right.len(), 7);
    assert!(w_right[0].abs() < 1e-6);
    assert!((w_right[1] - 0.5).abs() < 1e-6);
    assert!((w_right[2] - 1.0).abs() < 1e-6);
    for &w in &w_right[3..] {
        assert!((w - 1.0).abs() < 1e-6);
    }

    // Constant chunks blend to exact same constant
    let c0_const = MlxArray::full(&[9, 2, 2, 4], 3.25, Dtype::BFloat16).unwrap();
    let c1_const = MlxArray::full(&[7, 2, 2, 4], 3.25, Dtype::BFloat16).unwrap();
    let blended_const = blend_temporal_chunks(&[(0, 9, c0_const), (6, 13, c1_const)], 13).unwrap();
    assert_eq!(blended_const.shape(), vec![13, 2, 2, 4]);
    assert_eq!(blended_const.dtype(), Dtype::BFloat16);
    for v in blended_const.to_vec_f32().unwrap() {
        assert!((v - 3.25).abs() < 1e-2, "constant blend drift: {v}");
    }

    // Distinct chunks verify exact cosine ramp midpoint at frame 7
    let c0 = MlxArray::full(&[9, 1, 1, 1], 1.0, Dtype::Float32).unwrap();
    let c1 = MlxArray::full(&[7, 1, 1, 1], 3.0, Dtype::Float32).unwrap();
    let blended = blend_temporal_chunks(&[(0, 9, c0), (6, 13, c1)], 13).unwrap();
    let frames = blended.to_vec_f32().unwrap();
    assert_eq!(frames.len(), 13);
    for &v in &frames[..=6] {
        assert!((v - 1.0).abs() < 1e-5, "frames[..=6] expected 1.0, got {v}");
    }
    assert!(
        (frames[7] - 2.0).abs() < 1e-5,
        "midpoint frame 7 expected 2.0, got {}",
        frames[7]
    );
    for &v in &frames[8..] {
        assert!((v - 3.0).abs() < 1e-5, "frames[8..] expected 3.0, got {v}");
    }
}

#[test]
fn test_rolling_temporal_blender_streaming_eviction_and_equivalence() {
    let _mlx = init_test_mlx();

    let total_t = 20usize;
    let spans = temporal_chunks(total_t, 9, 3);
    assert_eq!(spans, vec![(0, 9), (6, 15), (12, 20)]);

    let make_chunk = |len: usize, base: f32| -> MlxArray {
        let mut data = Vec::with_capacity(len * 2 * 2 * 3);
        for t in 0..len {
            for p in 0..(2 * 2 * 3) {
                data.push(base + (t as f32) * 0.5 + (p as f32) * 0.01);
            }
        }
        MlxArray::from_slice_f32(&data, &[len as i32, 2, 2, 3]).unwrap()
    };
    let c0 = make_chunk(9, 1.0);
    let c1 = make_chunk(9, 10.0);
    let c2 = make_chunk(8, 25.0);

    let full = blend_temporal_chunks(
        &[(0, 9, c0.clone()), (6, 15, c1.clone()), (12, 20, c2.clone())],
        total_t,
    )
    .unwrap();

    let mut blender = RollingTemporalBlender::new(total_t, spans).unwrap();
    let d0 = blender.push_chunk(0, &c0).unwrap();
    assert_eq!(d0.len(), 6);
    assert_eq!(blender.pending_len(), 3);
    assert_eq!(blender.finalized_count(), 6);

    let d1 = blender.push_chunk(1, &c1).unwrap();
    assert_eq!(d1.len(), 6);
    assert_eq!(blender.pending_len(), 3);
    assert_eq!(blender.finalized_count(), 12);

    let d2 = blender.push_chunk(2, &c2).unwrap();
    assert_eq!(d2.len(), 8);
    assert!(blender.is_empty());
    assert_eq!(blender.pending_len(), 0);
    assert_eq!(blender.finalized_count(), total_t);
    blender.finish().unwrap();

    let mut all_frames = Vec::with_capacity(total_t);
    all_frames.extend(d0);
    all_frames.extend(d1);
    all_frames.extend(d2);
    let refs: Vec<&MlxArray> = all_frames.iter().collect();
    let streamed = ops::concatenate(&refs, 0).unwrap();
    assert_eq!(streamed.shape(), full.shape());
    for (a, b) in streamed
        .to_vec_f32()
        .unwrap()
        .into_iter()
        .zip(full.to_vec_f32().unwrap())
    {
        assert!((a - b).abs() < 1e-6, "streamed={a} != full={b}");
    }

    // Error invariants: empty/zero, unordered spans, out-of-order push, shape mismatch, gap, incomplete finish.
    assert!(RollingTemporalBlender::new(0, vec![(0, 1)]).is_err());
    assert!(RollingTemporalBlender::new(4, vec![]).is_err());
    assert!(RollingTemporalBlender::new(10, vec![(4, 8), (0, 5)]).is_err());

    let mut b_err = RollingTemporalBlender::new(10, vec![(0, 6), (4, 10)]).unwrap();
    assert!(b_err.push_chunk(1, &make_chunk(6, 0.0)).is_err());
    let _ = b_err.push_chunk(0, &make_chunk(6, 0.0)).unwrap();
    assert!(b_err.push_chunk(1, &MlxArray::zeros(&[6, 3, 2, 3], Dtype::Float32).unwrap()).is_err());
    assert!(b_err.finish().is_err());

    let mut b_gap = RollingTemporalBlender::new(10, vec![(0, 4), (6, 10)]).unwrap();
    assert!(b_gap.push_chunk(0, &make_chunk(4, 0.0)).is_err());
}

#[test]
fn test_schedule_cfg_cache_skip_steps_and_noise_roundtrip() {
    let _mlx = init_test_mlx();

    // cfg_cache_skip_steps exact parity with `slp26.py:1988-2047`
    let empty = HashSet::new();
    assert!(cfg_cache_skip_steps(7, &empty).is_empty());

    let mut skips_50: Vec<usize> = cfg_cache_skip_steps(50, &empty).into_iter().collect();
    skips_50.sort_unstable();
    assert_eq!(
        skips_50,
        vec![
            10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 31, 33, 34, 36, 37, 39, 40, 42, 43, 45, 46,
            48
        ]
    );

    let skip_both: HashSet<usize> = [
        11, 13, 14, 16, 17, 19, 20, 22, 23, 25, 26, 28, 29, 31, 32, 34, 35, 37, 38, 40, 41,
    ]
    .into_iter()
    .collect();
    let mut skips_with_both: Vec<usize> =
        cfg_cache_skip_steps(50, &skip_both).into_iter().collect();
    skips_with_both.sort_unstable();
    assert_eq!(
        skips_with_both,
        vec![10, 15, 21, 27, 33, 39, 43, 45, 47, 49]
    );

    // Deterministic BF16 Gaussian sampling + safetensors dump/load roundtrip
    let n0_a = sample_gaussian_bf16(&[2, 4, 4, 16], 42, 0).unwrap();
    let n0_b = sample_gaussian_bf16(&[2, 4, 4, 16], 42, 0).unwrap();
    let n1 = sample_gaussian_bf16(&[2, 4, 4, 16], 42, 1).unwrap();
    assert_eq!(n0_a.dtype(), Dtype::BFloat16);
    assert_eq!(n0_a.to_vec_bf16().unwrap(), n0_b.to_vec_bf16().unwrap());
    assert_ne!(n0_a.to_vec_bf16().unwrap(), n1.to_vec_bf16().unwrap());

    let (shared_base, _shared_aug) = sample_chunk_noises_bf16(&[3, 2, 2, 4], 99, true).unwrap();
    let shared_vals = shared_base.to_vec_bf16().unwrap();
    let frame_elems = 2 * 2 * 4;
    assert_eq!(
        &shared_vals[..frame_elems],
        &shared_vals[frame_elems..2 * frame_elems]
    );
    assert_eq!(
        &shared_vals[..frame_elems],
        &shared_vals[2 * frame_elems..3 * frame_elems]
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let noise_path = tmp.path().join("chunk_noise.safetensors");
    let f32_aug = n1.astype(Dtype::Float32).unwrap();
    dump_noise_safetensors(
        &noise_path,
        &[("chunk_0_base", &n0_a), ("chunk_0_aug", &f32_aug)],
    )
    .unwrap();

    let loaded = load_noise_safetensors(&noise_path).unwrap();
    assert_eq!(loaded.len(), 2);
    let loaded_base = loaded.get("chunk_0_base").expect("chunk_0_base");
    let loaded_aug = loaded.get("chunk_0_aug").expect("chunk_0_aug");
    assert_eq!(loaded_base.dtype(), Dtype::BFloat16);
    assert_eq!(loaded_base.shape(), n0_a.shape());
    assert_eq!(
        loaded_base.to_vec_bf16().unwrap(),
        n0_a.to_vec_bf16().unwrap()
    );
    assert_eq!(loaded_aug.dtype(), Dtype::Float32);
    assert_eq!(loaded_aug.shape(), f32_aug.shape());
    assert_eq!(
        loaded_aug.to_vec_f32().unwrap(),
        f32_aug.to_vec_f32().unwrap()
    );
}

#[test]
fn test_window_slices_exact_partition_720p_and_480p() {
    let cases = [
        ((9usize, 45usize, 60usize), WindowMethod::Win720p, 9usize),
        ((9usize, 45usize, 60usize), WindowMethod::Swin720p, 12usize),
        ((9usize, 30usize, 40usize), WindowMethod::Win720p, 4usize),
        ((9usize, 30usize, 40usize), WindowMethod::Swin720p, 9usize),
    ];

    for ((t, h, w), method, expected_windows) in cases {
        let slices = window_slices((t, h, w), method);
        assert_eq!(
            slices.len(),
            expected_windows,
            "window count mismatch for ({t},{h},{w}) {method:?}"
        );

        let total = t * h * w;
        let mut seen = vec![0u32; total];
        let mut covered = 0usize;
        for ws in &slices {
            assert!(!ws.indices.is_empty());
            for &idx in &ws.indices {
                assert!(idx >= 0 && (idx as usize) < total);
                seen[idx as usize] += 1;
                covered += 1;
            }
        }
        assert_eq!(covered, total, "total covered tokens mismatch");
        for (tok, &count) in seen.iter().enumerate() {
            assert_eq!(
                count, 1,
                "token {tok} covered {count} times for ({t},{h},{w}) {method:?}"
            );
        }

        // Verify outer traversal order is strictly W -> H -> T:
        // Decoding each window's minimum (t, y, x) corner must sort strictly by (x, y, t).
        let corners: Vec<(usize, usize, usize)> = slices
            .iter()
            .map(|ws| {
                let first = ws.indices[0] as usize;
                let tt = first / (h * w);
                let rem = first % (h * w);
                let yy = rem / w;
                let xx = rem % w;
                (xx, yy, tt)
            })
            .collect();
        for pair in corners.windows(2) {
            assert!(
                pair[0] < pair[1],
                "window traversal must follow W -> H -> T order: {:?} not < {:?} for ({t},{h},{w}) {method:?}",
                pair[0],
                pair[1]
            );
        }
    }

    // Spot-check exact 720p Win720p first two windows: W=[0..23), H=[0..18) then H=[18..36)
    let win720 = window_slices((9, 45, 60), WindowMethod::Win720p);
    assert_eq!(win720[0].indices[0], 0); // (t=0, y=0, x=0)
    assert_eq!(win720[1].indices[0], (18 * 60) as i32); // (t=0, y=18, x=0) -> H advances first
    assert_eq!(win720[3].indices[0], 23); // (t=0, y=0, x=23) -> W advances after all H bands
}

#[test]
fn test_mm_rope_bf16_angle_rounding_and_preserves_last_two_channels() {
    let _mlx = init_test_mlx();

    let vid_shape = (9usize, 2usize, 2usize);
    let n_tok = vid_shape.0 * vid_shape.1 * vid_shape.2; // 36
    let head_dim = NADIT_HEAD_DIM; // 128

    // Build BF16 [1, 36, 128] q and k where token 32 (t=8, y=0, x=0) has (1.0, 0.0) in pair j=1
    // (channels 2, 3 -> temporal axis pos = txt_len + 8) and sentinel values in channels 126..128.
    let sentinel_126 = bf16::from_f32(1.234_375);
    let sentinel_127 = bf16::from_f32(-5.687_5);
    let mut q_host = vec![bf16::from_f32(0.0); n_tok * head_dim];
    let mut k_host = vec![bf16::from_f32(0.0); n_tok * head_dim];
    for tok in 0..n_tok {
        let base = tok * head_dim;
        q_host[base + 2] = bf16::from_f32(1.0);
        q_host[base + 3] = bf16::from_f32(0.0);
        q_host[base + 126] = sentinel_126;
        q_host[base + 127] = sentinel_127;

        k_host[base + 2] = bf16::from_f32(0.0);
        k_host[base + 3] = bf16::from_f32(1.0);
        k_host[base + 126] = bf16::from_f32(-3.125);
        k_host[base + 127] = bf16::from_f32(7.5);
    }

    let q_in = MlxArray::from_slice_bf16(&q_host, &[1, n_tok as i32, head_dim as i32]).unwrap();
    let k_in = MlxArray::from_slice_bf16(&k_host, &[1, n_tok as i32, head_dim as i32]).unwrap();

    let mut cache = RopeCache::new();
    let (q_pos, k_pos) = cache.apply_mm_rope(&q_in, &k_in, vid_shape, 58).unwrap();
    let (q_neg, k_neg) = cache.apply_mm_rope(&q_in, &k_in, vid_shape, 64).unwrap();

    // Positive (txt_len=58) and negative (txt_len=64) MUST occupy distinct cache entries.
    assert_eq!(cache.mm_cache_len(), 2);
    assert!(cache.contains_mm_key(vid_shape, 58, head_dim));
    assert!(cache.contains_mm_key(vid_shape, 64, head_dim));

    // Exact reference values from `slp26.py:1030,1047-1055`:
    // For t=8, j=1 (inv[1] = 10000^(-1/21)):
    // - txt_len=58: pos_t=66 -> ang_f32=42.566483 -> bf16(ang)=42.5 -> cos=0.088379, sin=-0.996094
    //   (whereas unrounded f32 cos(42.566483) = 0.154362, differing by 0.066!)
    // - txt_len=64: pos_t=72 -> ang_f32=46.436161 -> bf16(ang)=46.5 -> cos=-0.812500, sin=0.585938
    //   (whereas unrounded f32 cos(46.436161) = -0.772690, differing by 0.040!)
    let tok32 = 8 * 2 * 2; // (t=8, y=0, x=0)
    let q_pos_bf16 = q_pos.to_vec_bf16().unwrap();
    let q_neg_bf16 = q_neg.to_vec_bf16().unwrap();
    let k_pos_bf16 = k_pos.to_vec_bf16().unwrap();
    let k_neg_bf16 = k_neg.to_vec_bf16().unwrap();

    let pos_cos = q_pos_bf16[tok32 * head_dim + 2].to_f32();
    let pos_sin = q_pos_bf16[tok32 * head_dim + 3].to_f32();
    assert!(
        (pos_cos - 0.088_378_906).abs() < 1e-3,
        "pos txt_len=58 must round angle to BF16 before cos: got {pos_cos}"
    );
    assert!(
        (pos_cos - 0.154_362).abs() > 0.05,
        "pos txt_len=58 appears to have skipped BF16 angle rounding: got {pos_cos}"
    );
    assert!(
        (pos_sin - (-0.996_093_75)).abs() < 1e-2,
        "pos txt_len=58 sin mismatch: got {pos_sin}"
    );

    let neg_cos = q_neg_bf16[tok32 * head_dim + 2].to_f32();
    let neg_sin = q_neg_bf16[tok32 * head_dim + 3].to_f32();
    assert!(
        (neg_cos - (-0.812_5)).abs() < 1e-3,
        "neg txt_len=64 must round angle to BF16 before cos: got {neg_cos}"
    );
    assert!(
        (neg_cos - (-0.772_690)).abs() > 0.03,
        "neg txt_len=64 appears to have skipped BF16 angle rounding: got {neg_cos}"
    );
    assert!(
        (neg_sin - 0.585_937_5).abs() < 1e-2,
        "neg txt_len=64 sin mismatch: got {neg_sin}"
    );

    // Trailing dims 126..128 must be 100% BIT-IDENTICAL across every token in both q and k.
    for tok in 0..n_tok {
        let base = tok * head_dim;
        assert_eq!(q_pos_bf16[base + 126].to_bits(), sentinel_126.to_bits());
        assert_eq!(q_pos_bf16[base + 127].to_bits(), sentinel_127.to_bits());
        assert_eq!(q_neg_bf16[base + 126].to_bits(), sentinel_126.to_bits());
        assert_eq!(q_neg_bf16[base + 127].to_bits(), sentinel_127.to_bits());
        assert_eq!(
            k_pos_bf16[base + 126].to_bits(),
            k_host[base + 126].to_bits()
        );
        assert_eq!(
            k_pos_bf16[base + 127].to_bits(),
            k_host[base + 127].to_bits()
        );
        assert_eq!(
            k_neg_bf16[base + 126].to_bits(),
            k_host[base + 126].to_bits()
        );
        assert_eq!(
            k_neg_bf16[base + 127].to_bits(),
            k_host[base + 127].to_bits()
        );
    }

    // Text RoPE also caches by (txt_len, head_dim) and leaves dims 126..128 bit-identical.
    let (qt_out, kt_out) = cache.apply_text_rope(&q_in, &k_in).unwrap();
    assert_eq!(cache.text_cache_len(), 1);
    let qt_bf16 = qt_out.to_vec_bf16().unwrap();
    let kt_bf16 = kt_out.to_vec_bf16().unwrap();
    assert_eq!(qt_bf16[126].to_bits(), sentinel_126.to_bits());
    assert_eq!(qt_bf16[127].to_bits(), sentinel_127.to_bits());
    assert_eq!(kt_bf16[126].to_bits(), k_host[126].to_bits());
    assert_eq!(kt_bf16[127].to_bits(), k_host[127].to_bits());
}

#[test]
fn test_dit_rejects_missing_key_and_ignores_stale_manifest() {
    let _mlx = init_test_mlx();

    // Constants sanity check
    assert_eq!(NADIT_DIM, 2560);
    assert_eq!(NADIT_HEADS, 20);
    assert_eq!(NADIT_HEAD_DIM, 128);
    assert_eq!(NADIT_MLP_HIDDEN, 6912);
    assert_eq!(NADIT_NUM_BLOCKS, 32);
    assert_eq!(
        DitOptFlags::default(),
        DitOptFlags {
            block0_shared_qkv: false,
            batched_cfg_vid_gemm: false,
            fused_mlp_gu: false,
            bucketed_window_sdpa: false,
            use_metal_kernels: false,
            cache_txt_in: false,
        }
    );

    // Build a temporary model dir with BOTH a corrupted/stale `block_manifest.json` pointing to
    // `/nonexistent/stale/path` AND a `vid_in.safetensors` missing `proj.bias`.
    let tmp = tempfile::tempdir().expect("tempdir");
    let nadit_dir = tmp.path().join("nadit_blocks_3b");
    let io_dir = nadit_dir.join("io_components");
    fs::create_dir_all(&io_dir).expect("create io_components");

    fs::write(
        nadit_dir.join("block_manifest.json"),
        r#"{
            "blocks_dir": "/nonexistent/stale/path/blocks",
            "io_dir": "/nonexistent/stale/path/io_components",
            "corrupted_field": [1, 2, 3
        "#,
    )
    .expect("write stale block_manifest.json");

    let weight_bytes = vec![0u8; NADIT_DIM * 132 * 2];
    let tv_w = TensorView::new(
        safetensors::Dtype::BF16,
        vec![NADIT_DIM, 132],
        &weight_bytes,
    )
    .expect("TensorView");
    let st_missing_bias =
        safetensors::serialize(vec![("proj.weight", tv_w)], None).expect("serialize");
    fs::write(io_dir.join("vid_in.safetensors"), &st_missing_bias).expect("write vid_in");

    // 1. Root model_dir resolution -> must ignore stale block_manifest.json and report MissingKey
    let err = match NaDiT3B::load(tmp.path(), BlockResidency::Streaming, PrecisionMode::Bf16) {
        Ok(_) => panic!("expected MissingKey error when proj.bias is absent"),
        Err(e) => e,
    };
    match &err {
        DitError::MissingKey { component, key } => {
            assert_eq!(component, "io_components/vid_in.safetensors");
            assert_eq!(key, "proj.bias");
        }
        other => panic!("expected DitError::MissingKey for proj.bias, got {other:?}"),
    }

    // 2. Direct `nadit_blocks_3b` path resolution also ignores stale manifest and reports MissingKey
    let err_direct = match NaDiT3B::load(&nadit_dir, BlockResidency::Resident, PrecisionMode::Bf16)
    {
        Ok(_) => panic!("expected MissingKey error for direct nadit_dir"),
        Err(e) => e,
    };
    assert!(
        matches!(
            err_direct,
            DitError::MissingKey { ref key, .. } if key == "proj.bias"
        ),
        "expected MissingKey(proj.bias), got {err_direct:?}"
    );

    // 3. Adding an unexpected extra key fails fast with DitError::UnexpectedKey
    let bias_bytes = vec![0u8; NADIT_DIM * 2];
    let extra_bytes = vec![0u8; 4 * 2];
    let tv_w2 = TensorView::new(
        safetensors::Dtype::BF16,
        vec![NADIT_DIM, 132],
        &weight_bytes,
    )
    .expect("TensorView");
    let tv_b = TensorView::new(safetensors::Dtype::BF16, vec![NADIT_DIM], &bias_bytes)
        .expect("TensorView");
    let tv_extra =
        TensorView::new(safetensors::Dtype::BF16, vec![4], &extra_bytes).expect("TensorView");
    let st_extra = safetensors::serialize(
        vec![
            ("proj.weight", tv_w2),
            ("proj.bias", tv_b),
            ("bogus.extra", tv_extra),
        ],
        None,
    )
    .expect("serialize");
    fs::write(io_dir.join("vid_in.safetensors"), &st_extra).expect("write vid_in extra");

    let err_extra = match NaDiT3B::load(tmp.path(), BlockResidency::Streaming, PrecisionMode::Bf16)
    {
        Ok(_) => panic!("expected UnexpectedKey error"),
        Err(e) => e,
    };
    assert!(
        matches!(
            err_extra,
            DitError::UnexpectedKey { ref key, .. } if key == "bogus.extra"
        ),
        "expected UnexpectedKey(bogus.extra), got {err_extra:?}"
    );
}

#[test]
fn test_dit_patchify_unpatchify_and_sinusoidal_embedding() {
    let _mlx = init_test_mlx();

    // Verify 2x2 patchify geometry [T=2, H=4, W=6, C=33] -> [12, 132]
    let n_in = 2 * 4 * 6 * 33;
    let in_vals: Vec<f32> = (0..n_in).map(|i| (i % 97) as f32 * 0.25).collect();
    let vid = MlxArray::from_slice_f32(&in_vals, &[2, 4, 6, 33]).unwrap();
    let patches = patchify_video(&vid, (2, 4, 6)).unwrap();
    assert_eq!(patches.shape(), vec![12, 132]);

    // Verify 2x2 unpatchify inverse geometry [12, 64] -> [2, 4, 6, 16]
    let n_out = 2 * 4 * 6 * 16;
    let out_vals: Vec<f32> = (0..n_out).map(|i| i as f32).collect();
    let expected_grid = MlxArray::from_slice_f32(&out_vals, &[2, 4, 6, 16]).unwrap();
    let packed_tokens = expected_grid
        .reshape(&[2, 2, 2, 3, 2, 16])
        .unwrap()
        .transpose_axes(&[0, 1, 3, 2, 4, 5])
        .unwrap()
        .reshape(&[12, 64])
        .unwrap();
    let unpacked = unpatchify_video(&packed_tokens, (2, 4, 6)).unwrap();
    assert_eq!(unpacked.shape(), vec![2, 4, 6, 16]);
    assert_eq!(unpacked.to_vec_f32().unwrap(), out_vals);

    // Verify sinusoidal_embedding places sin first (0..128) and cos second (128..256)
    let emb0 = sinusoidal_embedding(0.0, 256).unwrap();
    assert_eq!(emb0.shape(), vec![1, 256]);
    let v0 = emb0.to_vec_f32().unwrap();
    for &s in &v0[..128] {
        assert!(s.abs() < 1e-6, "sin(0) must be 0, got {s}");
    }
    for &c in &v0[128..] {
        assert!((c - 1.0).abs() < 1e-6, "cos(0) must be 1, got {c}");
    }
}

#[test]
fn test_swiglu_weights_fused_unfused_bit_identical_bf16_and_q8() {
    let _mlx = init_test_mlx();

    let make_bf16 = |shape: &[i32], seed: u64, scale: f32| -> MlxArray {
        let len: usize = shape.iter().map(|&d| d as usize).product();
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut buf = Vec::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0;
            buf.push(bf16::from_f32(u * scale));
        }
        MlxArray::from_slice_bf16(&buf, shape).unwrap()
    };

    // Exact real NaDiT MLP hidden width (6912, divisible by Q8 group size 64) with in_dim = 256.
    let batch = 4i32;
    let in_dim = 256i32;
    let hidden = NADIT_MLP_HIDDEN as i32;

    let x = make_bf16(&[batch, in_dim], 1, 0.5);
    let w_in = make_bf16(&[hidden, in_dim], 2, 0.03);
    let w_gate = make_bf16(&[hidden, in_dim], 3, 0.03);
    let w_out = make_bf16(&[in_dim, hidden], 4, 0.03);
    let w_gu = ops::concatenate(&[&w_gate, &w_in], 0).unwrap();

    let unfused_flags = DitOptFlags {
        fused_mlp_gu: false,
        ..DitOptFlags::default()
    };

    // 1. BF16: SwiGluWeights::Fused with fused_mlp_gu=false matches Unfused bit-identically.
    let mlp_bf16_unfused = SwiGluWeights::Unfused {
        proj_in: DenseLinear::from_bf16(w_in.clone(), None),
        proj_in_gate: DenseLinear::from_bf16(w_gate.clone(), None),
        proj_out: DenseLinear::from_bf16(w_out.clone(), None),
    };
    let mlp_bf16_fused = SwiGluWeights::Fused {
        proj_gu: DenseLinear::from_bf16(w_gu.clone(), None),
        proj_out: DenseLinear::from_bf16(w_out.clone(), None),
    };
    let y_bf16_unfused = mlp_bf16_unfused.forward(&x, &unfused_flags).unwrap();
    let y_bf16_fused = mlp_bf16_fused.forward(&x, &unfused_flags).unwrap();
    assert_eq!(y_bf16_fused.shape(), vec![batch, in_dim]);
    assert_eq!(y_bf16_fused.dtype(), Dtype::BFloat16);
    assert_eq!(
        y_bf16_fused.to_vec_bf16().unwrap(),
        y_bf16_unfused.to_vec_bf16().unwrap(),
        "BF16 SwiGluWeights::Fused(fused_mlp_gu=false) must match Unfused bit-identically"
    );

    // 2. AffineQ8: row-sliced proj_gu matches separately quantized gate/up bit-identically.
    let q8_in = LinearWeight::quantize_q8_affine(&w_in).unwrap();
    let q8_gate = LinearWeight::quantize_q8_affine(&w_gate).unwrap();
    let q8_gu = LinearWeight::quantize_q8_affine(&w_gu).unwrap();

    let mlp_q8_unfused = SwiGluWeights::Unfused {
        proj_in: DenseLinear::new(q8_in, None),
        proj_in_gate: DenseLinear::new(q8_gate, None),
        proj_out: DenseLinear::new(LinearWeight::quantize_q8_affine(&w_out).unwrap(), None),
    };
    let mlp_q8_fused = SwiGluWeights::Fused {
        proj_gu: DenseLinear::new(q8_gu, None),
        proj_out: DenseLinear::new(LinearWeight::quantize_q8_affine(&w_out).unwrap(), None),
    };
    let y_q8_unfused = mlp_q8_unfused.forward(&x, &unfused_flags).unwrap();
    let y_q8_fused = mlp_q8_fused.forward(&x, &unfused_flags).unwrap();
    assert_eq!(y_q8_fused.shape(), vec![batch, in_dim]);
    assert_eq!(y_q8_fused.dtype(), Dtype::BFloat16);
    assert_eq!(
        y_q8_fused.to_vec_bf16().unwrap(),
        y_q8_unfused.to_vec_bf16().unwrap(),
        "AffineQ8 SwiGluWeights::Fused(fused_mlp_gu=false) must match Unfused bit-identically"
    );
}

#[test]
fn test_step_cache_cfg_cache_interleaved_preserves_negative_state() {
    let _mlx = init_test_mlx();

    let total_steps = 50usize;
    let d0_pos = MlxArray::full(&[4, 16], 1.0, Dtype::Float32).unwrap();
    let d0_pos_shifted = MlxArray::full(&[4, 16], 2.0, Dtype::Float32).unwrap();
    let d0_neg = MlxArray::full(&[4, 16], -1.0, Dtype::Float32).unwrap();
    let res_pos = MlxArray::full(&[4, 16], 0.5, Dtype::Float32).unwrap();
    let res_pos2 = MlxArray::full(&[4, 16], 0.75, Dtype::Float32).unwrap();
    let res_neg = MlxArray::full(&[4, 16], -0.25, Dtype::Float32).unwrap();
    let vel_pos = MlxArray::full(&[1, 2, 2, 16], 0.8, Dtype::Float32).unwrap();
    let vel_pos2 = MlxArray::full(&[1, 2, 2, 16], 0.9, Dtype::Float32).unwrap();
    let vel_neg = MlxArray::full(&[1, 2, 2, 16], -0.4, Dtype::Float32).unwrap();

    // 1. Interleaving a positive-only cfg_cache compute step must NOT wipe negative-branch state
    //    across FirstBlockCache, TaylorSeerCache, TeaCache, MagCache, and VelocityGuard.
    let controllers: Vec<(&str, Box<dyn StepCacheController>, bool)> = vec![
        (
            "FirstBlockCache",
            Box::new(FirstBlockCache::new(0.06, 2)),
            false,
        ),
        (
            "TaylorSeerCache",
            Box::new(TaylorSeerCache::new(0.08, 2)),
            false,
        ),
        ("TeaCache", Box::new(TeaMagCache::new_tea(0.08, 2)), false),
        ("MagCache", Box::new(TeaMagCache::new_mag(0.05, 2)), false),
        (
            "VelocityGuard",
            Box::new(ErrorGuardedVelocityCache::new(0.05, 2)),
            true,
        ),
    ];

    for (name, mut ctrl, expect_vel) in controllers {
        ctrl.on_chunk_start(0);

        // Step 10 (protected): full-CFG compute populates both positive and negative cache state.
        let dec10 = ctrl
            .decide_step(10, total_steps, &d0_pos, Some(&d0_neg))
            .unwrap();
        assert!(matches!(dec10, CacheDecision::Compute), "{name} step 10");
        ctrl.record_computed(
            10,
            &ComputedStepOutputs {
                delta0_pos: &d0_pos,
                delta0_neg: Some(&d0_neg),
                residual_pos: &res_pos,
                residual_neg: Some(&res_neg),
                vel_pos: &vel_pos,
                vel_neg: Some(&vel_neg),
            },
        )
        .unwrap();

        // Step 12 (unprotected): positive-only cfg_cache step (delta0_neg=None) forces Compute.
        let dec12 = ctrl
            .decide_step(12, total_steps, &d0_pos_shifted, None)
            .unwrap();
        assert!(matches!(dec12, CacheDecision::Compute), "{name} step 12");
        ctrl.record_computed(
            12,
            &ComputedStepOutputs {
                delta0_pos: &d0_pos_shifted,
                delta0_neg: None,
                residual_pos: &res_pos2,
                residual_neg: None,
                vel_pos: &vel_pos2,
                vel_neg: None,
            },
        )
        .unwrap();

        // Step 13 (unprotected): full-CFG step matching step 12 pos and step 10 neg MUST hit!
        let dec13 = ctrl
            .decide_step(13, total_steps, &d0_pos_shifted, Some(&d0_neg))
            .unwrap();
        match dec13 {
            CacheDecision::ReuseResidual { neg_residual, .. } => {
                assert!(!expect_vel, "{name} expected ReuseVelocity");
                assert!(
                    neg_residual.is_some(),
                    "{name} must preserve and return negative residual after cfg_cache step"
                );
            }
            CacheDecision::ReuseVelocity { neg_vel, .. } => {
                assert!(expect_vel, "{name} expected ReuseResidual");
                assert!(
                    neg_vel.is_some(),
                    "{name} must preserve and return negative velocity after cfg_cache step"
                );
            }
            CacheDecision::Compute => {
                panic!("{name} lost negative-branch state across positive-only cfg_cache step!");
            }
        }
    }

    // 2. TeaCache: positive-only cfg_cache HIT must NOT reset accum_err_neg to 0.0.
    let mut tea = TeaMagCache::new_tea(0.08, 3);
    tea.on_chunk_start(0);
    let neg_100 = MlxArray::full(&[4, 16], 1.00, Dtype::Float32).unwrap();
    let neg_105 = MlxArray::full(&[4, 16], 1.05, Dtype::Float32).unwrap();
    let neg_110 = MlxArray::full(&[4, 16], 1.10, Dtype::Float32).unwrap();
    tea.record_computed(
        10,
        &ComputedStepOutputs {
            delta0_pos: &d0_pos,
            delta0_neg: Some(&neg_100),
            residual_pos: &res_pos,
            residual_neg: Some(&res_neg),
            vel_pos: &vel_pos,
            vel_neg: Some(&vel_neg),
        },
    )
    .unwrap();
    // Step 12: neg drift = 0.05 < 0.08 -> hit, accum_err_neg = 0.05.
    assert!(matches!(
        tea.decide_step(12, total_steps, &d0_pos, Some(&neg_105))
            .unwrap(),
        CacheDecision::ReuseResidual {
            neg_residual: Some(_),
            ..
        }
    ));
    // Step 13: positive-only cfg_cache hit -> must preserve accum_err_neg = 0.05.
    assert!(matches!(
        tea.decide_step(13, total_steps, &d0_pos, None).unwrap(),
        CacheDecision::ReuseResidual {
            neg_residual: None,
            ..
        }
    ));
    // Step 14: additional neg drift = 0.05/1.05 = 0.0476 -> total 0.0976 >= 0.08 -> Compute!
    assert!(
        matches!(
            tea.decide_step(14, total_steps, &d0_pos, Some(&neg_110))
                .unwrap(),
            CacheDecision::Compute
        ),
        "TeaCache must not reset accum_err_neg on positive-only cfg_cache hits"
    );

    // 3. MagCache: positive-only cfg_cache HIT must NOT reset accum_err_neg or prev_mag_neg.
    let mut mag = TeaMagCache::new_mag(0.05, 3);
    mag.on_chunk_start(0);
    let neg_103 = MlxArray::full(&[4, 16], 1.03, Dtype::Float32).unwrap();
    let neg_106 = MlxArray::full(&[4, 16], 1.06, Dtype::Float32).unwrap();
    mag.record_computed(
        10,
        &ComputedStepOutputs {
            delta0_pos: &d0_pos,
            delta0_neg: Some(&neg_100),
            residual_pos: &res_pos,
            residual_neg: Some(&res_neg),
            vel_pos: &vel_pos,
            vel_neg: Some(&vel_neg),
        },
    )
    .unwrap();
    // Step 12: |1.03/1.00 - 1| = 0.03 < 0.05 -> hit, accum_err_neg = 0.03, prev_mag_neg = 1.03.
    assert!(matches!(
        mag.decide_step(12, total_steps, &d0_pos, Some(&neg_103))
            .unwrap(),
        CacheDecision::ReuseResidual {
            neg_residual: Some(_),
            ..
        }
    ));
    // Step 13: positive-only cfg_cache hit -> preserves accum_err_neg and prev_mag_neg.
    assert!(matches!(
        mag.decide_step(13, total_steps, &d0_pos, None).unwrap(),
        CacheDecision::ReuseResidual {
            neg_residual: None,
            ..
        }
    ));
    // Step 14: |1.06/1.03 - 1| = 0.0291 -> total 0.0591 >= 0.05 -> Compute!
    assert!(
        matches!(
            mag.decide_step(14, total_steps, &d0_pos, Some(&neg_106))
                .unwrap(),
            CacheDecision::Compute
        ),
        "MagCache must not reset accum_err_neg / prev_mag_neg on positive-only cfg_cache hits"
    );

    // 4. TaylorSeerCache: positive-only cfg_cache computed step must NOT clear 3-point neg_history.
    let quad = |t: usize| -> f32 {
        let tf = t as f32;
        0.5 * tf * tf - 3.0 * tf + 7.0
    };
    let mut taylor = TaylorSeerCache::new(0.08, 2);
    taylor.on_chunk_start(0);
    for t in [8usize, 9, 10] {
        let r_neg_t = MlxArray::full(&[2, 2], quad(t), Dtype::Float32).unwrap();
        taylor
            .record_computed(
                t,
                &ComputedStepOutputs {
                    delta0_pos: &d0_pos,
                    delta0_neg: Some(&d0_neg),
                    residual_pos: &res_pos,
                    residual_neg: Some(&r_neg_t),
                    vel_pos: &vel_pos,
                    vel_neg: Some(&vel_neg),
                },
            )
            .unwrap();
    }
    // Interleaved positive-only cfg_cache compute step at t=12.
    taylor
        .record_computed(
            12,
            &ComputedStepOutputs {
                delta0_pos: &d0_pos_shifted,
                delta0_neg: None,
                residual_pos: &res_pos2,
                residual_neg: None,
                vel_pos: &vel_pos2,
                vel_neg: None,
            },
        )
        .unwrap();
    // Next full-CFG step at t=13 must extrapolate exact quadratic value quad(13) from [8, 9, 10].
    match taylor
        .decide_step(13, total_steps, &d0_pos_shifted, Some(&d0_neg))
        .unwrap()
    {
        CacheDecision::ReuseResidual {
            neg_residual: Some(nr),
            ..
        } => {
            let expected = quad(13);
            let got = nr.to_vec_f32().unwrap();
            for &v in &got {
                assert!(
                    (v - expected).abs() < 1e-3,
                    "TaylorSeerCache quadratic neg_history corrupted: got {v}, expected {expected}"
                );
            }
        }
        other => panic!("expected ReuseResidual with Some(neg_residual), got {other:?}"),
    }
}
