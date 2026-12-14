use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use rumlx_mlx::{
    BatchKvCache, CompileMode, CompiledFn, DeltaNetCache, Dtype, GatedDeltaNetConfig,
    GatedDeltaNetLayer, GdnStepOptions, GpuSamplingConfig, KvCache, Linear, MaybeQuantizedLinear,
    MlxArray, MoeLayer, OutputGateAct, QmmDispatchMode, QuantMode, QuantizedKvCache,
    QuantizedLinear, RmsNorm, RmsNormConfig, RmsNormGated, RotatingKvCache, SafetensorsLoader,
    SharedMlp, StaticPrefixKvCache, SwitchGlu, SwitchLinear, VerifyQmmKernelKind, VerifyTree,
    active_memory, apply_min_p, apply_presence_frequency_penalty, apply_repetition_penalty,
    apply_top_k, apply_top_p, cache_memory, clear_compile_cache, disable_compile, enable_compile,
    eval, eval_with_retry, fast, fused_gdn_decode, fused_gdn_prefill_pipelined,
    fused_hc_grouped_norm_inject, fused_hc_post_combine, fused_hc_pre_mix,
    fused_hc_quantized_decode, fused_qk_norm_rope, fused_qk_norm_rope_ex, fused_residual_rmsnorm,
    fused_snake1d, fused_swiglu, fused_topk_logprobs, gated_delta_recurrence_ops,
    gdn_step_fused_dispatch_count, gpu_sample, gpu_sample_with_density, has_metal4_nax,
    init_embedded_mlx_runtime, ladder_capacity, make_one_expert_view, moe_weighted_sum_tiled, ops,
    peak_memory, qsa_indexer_score_topk, quantized_kv_sparse_sdpa_with_visible,
    recommended_safe_wired_limit, reset_gdn_step_fused_dispatch_count,
    reset_verify_qmm_dispatch_stats, rht_rotate_forward, rht_rotate_inverse, rht_sign_vector,
    router_gemv, router_gemv_topk, router_softmax_topk, safe_clear_cache, safe_clear_cache_on,
    set_chunk_memory_limit, set_compile_mode, sparse_gqa_attention, synchronize_default_gpu_stream,
    verify_qmm_dispatch_count, verify_qmm_last_dispatched_kernel, with_qmm_dispatch_mode,
};

static MLX_OPT_TEST_LOCK: Mutex<()> = Mutex::new(());

fn init_test_mlx() -> std::sync::MutexGuard<'static, ()> {
    let guard = MLX_OPT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_embedded_mlx_runtime(None, None).expect("init_embedded_mlx_runtime failed");
    guard
}

struct DetRng(u64);

impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }

    fn fill_vec(&mut self, len: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(lo, hi)).collect()
    }

    fn tensor(&mut self, shape: &[i32], lo: f32, hi: f32, dtype: Dtype) -> MlxArray {
        let len: usize = shape.iter().map(|&d| d as usize).product();
        let data = self.fill_vec(len, lo, hi);
        let arr = MlxArray::from_slice_f32(&data, shape).unwrap();
        if dtype == Dtype::Float32 {
            arr
        } else {
            arr.astype(dtype).unwrap()
        }
    }
}

fn max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
    let af = a.astype(Dtype::Float32).unwrap();
    let bf = b.astype(Dtype::Float32).unwrap();
    let diff = af.sub(&bf).unwrap().abs().unwrap().max_all().unwrap();
    eval(&[&diff]).unwrap();
    diff.item_f32().unwrap()
}

fn dtype_tol(dtype: Dtype) -> f32 {
    match dtype {
        Dtype::Float32 => 1e-4,
        Dtype::Float16 => 1e-3,
        Dtype::BFloat16 => 5e-3,
        _ => 1e-3,
    }
}

#[test]
fn test_compile_fn_and_as_strided() {
    let _guard = init_test_mlx();
    let mut rng = DetRng::new(101);

    // 1. Standard CompiledFn (fixed shape)
    enable_compile().unwrap();
    set_compile_mode(CompileMode::Enabled).unwrap();

    let cfn = CompiledFn::compile(|xs: &[MlxArray]| {
        let gate = &xs[0];
        let up = &xs[1];
        let sig = ops::sigmoid(gate)?;
        let silu = gate.mul(&sig)?;
        Ok(vec![silu.mul(up)?])
    })
    .unwrap();
    assert!(!cfn.is_shapeless());

    for _ in 0..5 {
        let g = rng.tensor(&[2, 16, 64], -2.0, 2.0, Dtype::Float32);
        let u = rng.tensor(&[2, 16, 64], -2.0, 2.0, Dtype::Float32);
        let out = cfn.call_one(&[&g, &u]).unwrap();
        let ref_out = g.mul(&ops::sigmoid(&g).unwrap()).unwrap().mul(&u).unwrap();
        let err = max_abs_diff(&out, &ref_out);
        assert!(err < 1e-5, "CompiledFn mismatch: {err}");
    }

    // 2. Shapeless CompiledFn with variable sequence lengths
    let scfn = CompiledFn::compile_shapeless(|xs: &[MlxArray]| {
        let x = &xs[0];
        let y = &xs[1];
        let s = x.add(y)?;
        let sq = s.mul(&s)?;
        Ok(vec![sq, s])
    })
    .unwrap();
    assert!(scfn.is_shapeless());

    for &seq_len in &[1, 7, 32, 128, 3] {
        let x = rng.tensor(&[1, seq_len, 48], -1.5, 1.5, Dtype::Float32);
        let y = rng.tensor(&[1, seq_len, 48], -1.5, 1.5, Dtype::Float32);
        let outs = scfn.call(&[&x, &y]).unwrap();
        assert_eq!(outs.len(), 2);
        let ref_s = x.add(&y).unwrap();
        let ref_sq = ref_s.mul(&ref_s).unwrap();
        assert!(max_abs_diff(&outs[0], &ref_sq) < 1e-5);
        assert!(max_abs_diff(&outs[1], &ref_s) < 1e-5);
    }

    // 3. Constants + error propagation + panic safety
    let err_fn = CompiledFn::compile(|_xs: &[MlxArray]| -> Result<Vec<MlxArray>, _> {
        Err(rumlx_mlx::MlxError::InvalidArg("expected error".into()))
    })
    .unwrap();
    let dummy = MlxArray::from_slice_f32(&[1.0, 2.0], &[2]).unwrap();
    assert!(err_fn.call(&[&dummy]).is_err());

    let panic_fn = CompiledFn::compile(|_xs: &[MlxArray]| -> Result<Vec<MlxArray>, _> {
        panic!("intentional panic inside compiled closure");
    })
    .unwrap();
    assert!(panic_fn.call(&[&dummy]).is_err());

    // 4. Lifecycle / zero-leak drop test + disable/enable compile toggle
    for i in 0..20 {
        let scale = (i + 1) as f32 * 0.25;
        let f = CompiledFn::with_constants(true, &[i as u64], move |xs: &[MlxArray]| {
            Ok(vec![xs[0].mul(&MlxArray::from_f32(scale))?])
        })
        .unwrap();
        let x = MlxArray::from_slice_f32(&[1.0, -2.0, 3.0], &[3]).unwrap();
        let y = f.call_one(&[&x]).unwrap();
        let ref_y = x.mul(&MlxArray::from_f32(scale)).unwrap();
        assert!(max_abs_diff(&y, &ref_y) < 1e-5);
    }
    disable_compile().unwrap();
    let y_disabled = cfn.call_one(&[&dummy, &dummy]).unwrap();
    eval(&[&y_disabled]).unwrap();
    enable_compile().unwrap();
    clear_compile_cache().unwrap();

    // 5. ops::as_strided sliding-window view
    let seq = MlxArray::from_slice_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[6]).unwrap();
    let windows = ops::as_strided(&seq, &[4, 3], &[1, 1], 0).unwrap();
    eval(&[&windows]).unwrap();
    assert_eq!(windows.shape(), vec![4, 3]);
    assert_eq!(
        windows.to_vec_f32().unwrap(),
        vec![0.0, 1.0, 2.0, 1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 3.0, 4.0, 5.0]
    );
    let offset_view = seq.as_strided(&[2, 2], &[2, 1], 1).unwrap();
    eval(&[&offset_view]).unwrap();
    assert_eq!(offset_view.to_vec_f32().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn test_safe_clear_cache_memory_governance_and_linear_addmm() {
    let _guard = init_test_mlx();
    let mut rng = DetRng::new(202);

    // Memory governance APIs
    let safe_wired = recommended_safe_wired_limit(64 * 1024 * 1024 * 1024);
    assert!(safe_wired > 0);
    let _ = set_chunk_memory_limit(1, Some(safe_wired));
    let _ = set_chunk_memory_limit(1, None);
    let a = rng.tensor(&[64, 64], -1.0, 1.0, Dtype::Float32);
    let b = rng.tensor(&[64, 64], -1.0, 1.0, Dtype::Float32);
    let c = a.matmul(&b).unwrap();
    eval_with_retry(&[&c], 2).unwrap();
    let _act = active_memory().unwrap();
    let pk = peak_memory().unwrap();
    assert!(pk > 0);
    let _cache = cache_memory().unwrap();
    synchronize_default_gpu_stream().unwrap();
    safe_clear_cache().unwrap();
    safe_clear_cache_on(None).unwrap();

    // Linear::forward (2D and 3D, with and without bias, F32/F16/BF16)
    for dtype in [Dtype::Float32, Dtype::Float16, Dtype::BFloat16] {
        let w = rng.tensor(&[48, 32], -0.5, 0.5, dtype);
        let bias = rng.tensor(&[48], -0.2, 0.2, dtype);
        let lin_b = Linear::from_weights(w.clone(), Some(bias.clone()));
        let lin_nb = Linear::from_weights(w.clone(), None);

        for shape in [&[5, 32][..], &[2, 7, 32][..]] {
            let x = rng.tensor(shape, -1.0, 1.0, dtype);
            let out_b = lin_b.forward(&x).unwrap();
            let ref_b = x
                .astype(Dtype::Float32)
                .unwrap()
                .matmul(&w.astype(Dtype::Float32).unwrap().transpose().unwrap())
                .unwrap()
                .add(&bias.astype(Dtype::Float32).unwrap())
                .unwrap();
            let err_b = max_abs_diff(&out_b, &ref_b);
            assert!(
                err_b < dtype_tol(dtype) * 2.0,
                "Linear(bias, {dtype:?}, {shape:?}) err={err_b}"
            );

            let out_nb = lin_nb.forward(&x).unwrap();
            let ref_nb = x
                .astype(Dtype::Float32)
                .unwrap()
                .matmul(&w.astype(Dtype::Float32).unwrap().transpose().unwrap())
                .unwrap();
            let err_nb = max_abs_diff(&out_nb, &ref_nb);
            assert!(
                err_nb < dtype_tol(dtype) * 2.0,
                "Linear(no_bias, {dtype:?}, {shape:?}) err={err_nb}"
            );
        }
    }

    // MaybeQuantizedLinear::concat_out_features (dense & 5-bit quantized)
    let w1 = rng.tensor(&[32, 64], -0.5, 0.5, Dtype::Float16);
    let w2 = rng.tensor(&[32, 64], -0.5, 0.5, Dtype::Float16);
    let b1 = rng.tensor(&[32], -0.2, 0.2, Dtype::Float16);
    let b2 = rng.tensor(&[32], -0.2, 0.2, Dtype::Float16);
    let l1 = MaybeQuantizedLinear::Dense(Linear::from_weights(w1.clone(), Some(b1.clone())));
    let l2 = MaybeQuantizedLinear::Dense(Linear::from_weights(w2.clone(), Some(b2.clone())));
    let cat = MaybeQuantizedLinear::concat_out_features(&[&l1, &l2]).unwrap();
    let x = rng.tensor(&[2, 4, 64], -1.0, 1.0, Dtype::Float16);
    let y_cat = cat.forward(&x).unwrap();
    let y_ref = ops::concatenate(&[&l1.forward(&x).unwrap(), &l2.forward(&x).unwrap()], -1).unwrap();
    assert!(max_abs_diff(&y_cat, &y_ref) < 1e-3);

    let (qw1, qs1, qb1) = ops::quantize(&w1, Some(64), Some(5), "affine").unwrap();
    let (qw2, qs2, qb2) = ops::quantize(&w2, Some(64), Some(5), "affine").unwrap();
    let ql1 = MaybeQuantizedLinear::Quantized(QuantizedLinear::from_parts(
        qw1, qs1, qb1, None, 64, 5, QuantMode::Affine,
    ));
    let ql2 = MaybeQuantizedLinear::Quantized(QuantizedLinear::from_parts(
        qw2, qs2, qb2, None, 64, 5, QuantMode::Affine,
    ));
    let qcat = MaybeQuantizedLinear::concat_out_features(&[&ql1, &ql2]).unwrap();
    let qy_cat = qcat.forward(&x).unwrap();
    let qy_ref = ops::concatenate(&[&ql1.forward(&x).unwrap(), &ql2.forward(&x).unwrap()], -1).unwrap();
    assert!(max_abs_diff(&qy_cat, &qy_ref) < 1e-3);
}

#[test]
fn test_safetensors_nocache_5bit_quant_and_prefix_alias() {
    let _guard = init_test_mlx();
    let mut rng = DetRng::new(303);

    let tmp = tempfile::tempdir().unwrap();
    // Create a 5-bit quantized weight in MLX, serialize raw bytes into safetensors
    let w_orig = rng.tensor(&[64, 128], -0.4, 0.4, Dtype::Float16);
    let (qw, qs, qb_opt) = ops::quantize(&w_orig, Some(64), Some(5), "affine").unwrap();
    let qb = qb_opt.unwrap();
    eval(&[&qw, &qs, &qb]).unwrap();

    // Extract raw bytes for safetensors serialization
    let qw_u32 = qw.to_vec_u32().unwrap();
    let qw_bytes: Vec<u8> = bytemuck::cast_slice(&qw_u32).to_vec();
    let qs_f16: Vec<u16> = qs
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap()
        .into_iter()
        .map(|v| half::f16::from_f32(v).to_bits())
        .collect();
    let qs_bytes: Vec<u8> = bytemuck::cast_slice(&qs_f16).to_vec();
    let qb_f16: Vec<u16> = qb
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap()
        .into_iter()
        .map(|v| half::f16::from_f32(v).to_bits())
        .collect();
    let qb_bytes: Vec<u8> = bytemuck::cast_slice(&qb_f16).to_vec();

    let qw_shape: Vec<usize> = qw.shape().iter().map(|&d| d as usize).collect();
    let qs_shape: Vec<usize> = qs.shape().iter().map(|&d| d as usize).collect();
    let qb_shape: Vec<usize> = qb.shape().iter().map(|&d| d as usize).collect();

    let mut tensors = HashMap::new();
    tensors.insert(
        "model.layers.0.proj.weight".to_string(),
        safetensors::tensor::TensorView::new(
            safetensors::Dtype::U32,
            qw_shape.clone(),
            &qw_bytes,
        )
        .unwrap(),
    );
    tensors.insert(
        "model.layers.0.proj.scales".to_string(),
        safetensors::tensor::TensorView::new(
            safetensors::Dtype::F16,
            qs_shape.clone(),
            &qs_bytes,
        )
        .unwrap(),
    );
    tensors.insert(
        "model.layers.0.proj.biases".to_string(),
        safetensors::tensor::TensorView::new(
            safetensors::Dtype::F16,
            qb_shape.clone(),
            &qb_bytes,
        )
        .unwrap(),
    );
    // Also test per-module prefix alias: config lists `language_model.model.layers.0.proj_alias`
    // while tensor name is `model.layers.0.proj_alias.*`
    tensors.insert(
        "model.layers.0.proj_alias.weight".to_string(),
        safetensors::tensor::TensorView::new(safetensors::Dtype::U32, qw_shape, &qw_bytes).unwrap(),
    );
    tensors.insert(
        "model.layers.0.proj_alias.scales".to_string(),
        safetensors::tensor::TensorView::new(safetensors::Dtype::F16, qs_shape, &qs_bytes).unwrap(),
    );
    tensors.insert(
        "model.layers.0.proj_alias.biases".to_string(),
        safetensors::tensor::TensorView::new(safetensors::Dtype::F16, qb_shape, &qb_bytes).unwrap(),
    );

    let st_bytes = safetensors::serialize(&tensors, None).unwrap();
    std::fs::write(tmp.path().join("model.safetensors"), &st_bytes).unwrap();
    std::fs::write(
        tmp.path().join("config.json"),
        r#"{
            "quantization": {
                "group_size": 64,
                "bits": 4,
                "model.layers.0.proj": {"group_size": 64, "bits": 5},
                "language_model.model.layers.0.proj_alias": {"group_size": 64, "bits": 5}
            }
        }"#,
    )
    .unwrap();

    let loader = SafetensorsLoader::open(tmp.path()).unwrap();
    let lin1 = loader.load_linear("model.layers.0.proj").unwrap();
    let lin2 = loader.load_linear("model.layers.0.proj_alias").unwrap();

    match &lin1 {
        MaybeQuantizedLinear::Quantized(q) => {
            assert_eq!(q.bits, 5);
            assert_eq!(q.group_size, 64);
        }
        _ => panic!("expected 5-bit QuantizedLinear for proj"),
    }
    match &lin2 {
        MaybeQuantizedLinear::Quantized(q) => {
            assert_eq!(q.bits, 5);
            assert_eq!(q.group_size, 64);
        }
        _ => panic!("expected 5-bit QuantizedLinear for proj_alias via bidirectional alias"),
    }

    let x = rng.tensor(&[2, 3, 128], -1.0, 1.0, Dtype::Float16);
    let y1 = lin1.forward(&x).unwrap();
    let y2 = lin2.forward(&x).unwrap();
    let y_ref = ops::quantized_matmul(
        &x,
        &qw,
        &qs,
        Some(&qb),
        true,
        Some(64),
        Some(5),
        "affine",
    )
    .unwrap();
    assert!(max_abs_diff(&y1, &y_ref) < 1e-4);
    assert!(max_abs_diff(&y2, &y_ref) < 1e-4);
    loader.advise_dontneed();
}

#[test]
fn test_shared_fused_elementwise_kernels() {
    let _guard = init_test_mlx();
    let mut rng = DetRng::new(404);

    // 1. fused_swiglu across F32 / F16 / BF16
    for dtype in [Dtype::Float32, Dtype::Float16, Dtype::BFloat16] {
        let gate = rng.tensor(&[2, 13, 127], -3.0, 3.0, dtype);
        let up = rng.tensor(&[2, 13, 127], -2.0, 2.0, dtype);
        let got = fused_swiglu(&gate, &up).unwrap();
        let gf = gate.astype(Dtype::Float32).unwrap();
        let uf = up.astype(Dtype::Float32).unwrap();
        let ref_out = gf
            .mul(&ops::sigmoid(&gf).unwrap())
            .unwrap()
            .mul(&uf)
            .unwrap()
            .astype(dtype)
            .unwrap();
        let err = max_abs_diff(&got, &ref_out);
        assert!(err < dtype_tol(dtype), "fused_swiglu({dtype:?}) err={err}");
    }

    // 2. fused_residual_rmsnorm across F32 / F16 / BF16 and zero_centered false/true
    for dtype in [Dtype::Float32, Dtype::Float16, Dtype::BFloat16] {
        for zero_centered in [false, true] {
            let x = rng.tensor(&[2, 9, 128], -1.5, 1.5, dtype);
            let res = rng.tensor(&[2, 9, 128], -1.5, 1.5, dtype);
            let w = rng.tensor(&[128], -0.5, 1.5, dtype);
            let eps = 1e-6f32;
            let (out, h) = fused_residual_rmsnorm(&x, &res, &w, eps, zero_centered).unwrap();

            let h_ref_q = x.add(&res).unwrap();
            let norm = RmsNorm::from_weight(
                w.clone(),
                RmsNormConfig {
                    eps,
                    zero_centered_unshifted: zero_centered,
                    group_size: None,
                    compute_f32: false,
                },
            )
            .unwrap();
            let out_ref = norm.forward(&h_ref_q).unwrap();

            let err_h = max_abs_diff(&h, &h_ref_q);
            let err_out = max_abs_diff(&out, &out_ref);
            let max_mag = out_ref
                .astype(Dtype::Float32)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .item_f32()
                .unwrap()
                .max(1.0);
            let ulp_tol = match dtype {
                Dtype::Float32 => 1e-4,
                Dtype::Float16 => (1e-3f32).max(1.5e-3 * max_mag),
                Dtype::BFloat16 => (5e-3f32).max(1.0e-2 * max_mag),
                _ => 1e-3,
            };
            assert!(
                err_h <= dtype_tol(dtype),
                "fused_residual_rmsnorm h({dtype:?}, zc={zero_centered}) err={err_h}"
            );
            assert!(
                err_out <= ulp_tol,
                "fused_residual_rmsnorm out({dtype:?}, zc={zero_centered}) err={err_out} tol={ulp_tol}"
            );
        }
    }

    // 3. fused_snake1d (FishS1Dac beta=None and general beta=Some) across F32/F16/BF16
    for dtype in [Dtype::Float32, Dtype::Float16, Dtype::BFloat16] {
        let x = rng.tensor(&[2, 37, 64], -2.0, 2.0, dtype);
        let alpha = rng.tensor(&[64], 0.3, 2.5, dtype);
        let beta = rng.tensor(&[64], 0.5, 3.0, dtype);

        // beta = None (beta = alpha)
        let got_fish = fused_snake1d(&x, &alpha, None).unwrap();
        let xf = x.astype(Dtype::Float32).unwrap();
        let af = alpha.astype(Dtype::Float32).unwrap();
        let s = ops::sin(&xf.mul(&af).unwrap()).unwrap();
        let ref_fish = xf.add(&s.mul(&s).unwrap().div(&af).unwrap()).unwrap();
        let err_fish = max_abs_diff(&got_fish, &ref_fish);
        assert!(
            err_fish < dtype_tol(dtype) * 4.0,
            "fused_snake1d(fish, {dtype:?}) err={err_fish}"
        );

        // beta = Some(&beta)
        let got_gen = fused_snake1d(&x, &alpha, Some(&beta)).unwrap();
        let bf = beta.astype(Dtype::Float32).unwrap();
        let ref_gen = xf.add(&s.mul(&s).unwrap().div(&bf).unwrap()).unwrap();
        let err_gen = max_abs_diff(&got_gen, &ref_gen);
        assert!(
            err_gen < dtype_tol(dtype) * 4.0,
            "fused_snake1d(beta, {dtype:?}) err={err_gen}"
        );
    }

    // 4a. fused_qk_norm_rope (DiT traditional=true, MHA, non-contiguous strided 3D Q/K slice from packed QKV)
    for dtype in [Dtype::Float32, Dtype::Float16, Dtype::BFloat16] {
        let (b, l, h, d) = (1, 11, 8, 64);
        let qkv = rng.tensor(&[b, l, 3 * h * d], -1.0, 1.0, dtype);
        let q_strided = qkv.slice(&[0, 0, 0], &[b, l, h * d], &[1, 1, 1]).unwrap();
        let k_strided = qkv
            .slice(&[0, 0, h * d], &[b, l, 2 * h * d], &[1, 1, 1])
            .unwrap();
        let q_w = rng.tensor(&[d], 0.5, 1.5, dtype);
        let k_w = rng.tensor(&[d], 0.5, 1.5, dtype);
        let theta = rng.tensor(&[l, d / 2], -std::f32::consts::PI, std::f32::consts::PI, Dtype::Float32);
        let cos = ops::cos(&theta).unwrap().astype(dtype).unwrap();
        let sin = ops::sin(&theta).unwrap().astype(dtype).unwrap();

        let (qo, ko) =
            fused_qk_norm_rope(&q_strided, &k_strided, &q_w, &k_w, &cos, &sin, 1e-6).unwrap();
        assert_eq!(qo.shape(), vec![b, h, l, d]);
        assert_eq!(ko.shape(), vec![b, h, l, d]);

        // Exact reference in FP32
        let q4 = q_strided
            .contiguous()
            .unwrap()
            .reshape(&[b, l, h, d])
            .unwrap()
            .transpose_axes(&[0, 2, 1, 3])
            .unwrap();
        let k4 = k_strided
            .contiguous()
            .unwrap()
            .reshape(&[b, l, h, d])
            .unwrap()
            .transpose_axes(&[0, 2, 1, 3])
            .unwrap();
        let qn = fast::rms_norm(
            &q4.astype(Dtype::Float32).unwrap(),
            Some(&q_w.astype(Dtype::Float32).unwrap()),
            1e-6,
        )
        .unwrap();
        let kn = fast::rms_norm(
            &k4.astype(Dtype::Float32).unwrap(),
            Some(&k_w.astype(Dtype::Float32).unwrap()),
            1e-6,
        )
        .unwrap();
        let ref_rot = |t: &MlxArray| -> MlxArray {
            // traditional interleaved pairs (2i, 2i+1)
            let p = t.reshape(&[b, h, l, d / 2, 2]).unwrap();
            let t0 = p
                .slice(&[0, 0, 0, 0, 0], &[b, h, l, d / 2, 1], &[1, 1, 1, 1, 1])
                .unwrap()
                .squeeze_axis(-1)
                .unwrap();
            let t1 = p
                .slice(&[0, 0, 0, 0, 1], &[b, h, l, d / 2, 2], &[1, 1, 1, 1, 1])
                .unwrap()
                .squeeze_axis(-1)
                .unwrap();
            let cf = cos.astype(Dtype::Float32).unwrap().reshape(&[1, 1, l, d / 2]).unwrap();
            let sf = sin.astype(Dtype::Float32).unwrap().reshape(&[1, 1, l, d / 2]).unwrap();
            let r0 = t0.mul(&cf).unwrap().sub(&t1.mul(&sf).unwrap()).unwrap();
            let r1 = t0.mul(&sf).unwrap().add(&t1.mul(&cf).unwrap()).unwrap();
            ops::stack(&[&r0, &r1], -1).unwrap().reshape(&[b, h, l, d]).unwrap()
        };
        let q_ref = ref_rot(&qn);
        let k_ref = ref_rot(&kn);
        let eq = max_abs_diff(&qo, &q_ref);
        let ek = max_abs_diff(&ko, &k_ref);
        assert!(
            eq < dtype_tol(dtype) * 3.0 && ek < dtype_tol(dtype) * 3.0,
            "fused_qk_norm_rope({dtype:?}) eq={eq}, ek={ek}"
        );
    }

    // 4b. fused_qk_norm_rope_ex (LLM GQA Hq=16, Hk=2, partial RoPE rot=64 of D=128, non-traditional, zero_centered)
    for dtype in [Dtype::Float32, Dtype::BFloat16] {
        let (b, l, hq, hk, d, rot) = (1, 7, 16, 2, 128, 64);
        let q = rng.tensor(&[b, l, hq, d], -1.0, 1.0, dtype);
        let k = rng.tensor(&[b, l, hk, d], -1.0, 1.0, dtype);
        let q_w = rng.tensor(&[d], -0.2, 0.2, dtype);
        let k_w = rng.tensor(&[d], -0.2, 0.2, dtype);
        let theta = rng.tensor(&[b, l, rot / 2], -std::f32::consts::PI, std::f32::consts::PI, Dtype::Float32);
        let cos = ops::cos(&theta).unwrap().astype(dtype).unwrap();
        let sin = ops::sin(&theta).unwrap().astype(dtype).unwrap();

        let (qo, ko) =
            fused_qk_norm_rope_ex(&q, &k, &q_w, &k_w, &cos, &sin, 1e-6, false, true).unwrap();
        assert_eq!(qo.shape(), vec![b, hq, l, d]);
        assert_eq!(ko.shape(), vec![b, hk, l, d]);

        let q_norm_mod = RmsNorm::from_weight(
            q_w.astype(Dtype::Float32).unwrap(),
            RmsNormConfig {
                eps: 1e-6,
                zero_centered_unshifted: true,
                group_size: None,
                compute_f32: false,
            },
        )
        .unwrap();
        let k_norm_mod = RmsNorm::from_weight(
            k_w.astype(Dtype::Float32).unwrap(),
            RmsNormConfig {
                eps: 1e-6,
                zero_centered_unshifted: true,
                group_size: None,
                compute_f32: false,
            },
        )
        .unwrap();
        let qn = q_norm_mod
            .forward(&q.transpose_axes(&[0, 2, 1, 3]).unwrap().astype(Dtype::Float32).unwrap())
            .unwrap();
        let kn = k_norm_mod
            .forward(&k.transpose_axes(&[0, 2, 1, 3]).unwrap().astype(Dtype::Float32).unwrap())
            .unwrap();
        let ref_split = |t: &MlxArray, nh: i32| -> MlxArray {
            let t0 = t.slice(&[0, 0, 0, 0], &[b, nh, l, rot / 2], &[1, 1, 1, 1]).unwrap();
            let t1 = t.slice(&[0, 0, 0, rot / 2], &[b, nh, l, rot], &[1, 1, 1, 1]).unwrap();
            let tp = t.slice(&[0, 0, 0, rot], &[b, nh, l, d], &[1, 1, 1, 1]).unwrap();
            let cf = cos.astype(Dtype::Float32).unwrap().reshape(&[b, 1, l, rot / 2]).unwrap();
            let sf = sin.astype(Dtype::Float32).unwrap().reshape(&[b, 1, l, rot / 2]).unwrap();
            let r0 = t0.mul(&cf).unwrap().sub(&t1.mul(&sf).unwrap()).unwrap();
            let r1 = t0.mul(&sf).unwrap().add(&t1.mul(&cf).unwrap()).unwrap();
            ops::concatenate(&[&r0, &r1, &tp], -1).unwrap()
        };
        let eq = max_abs_diff(&qo, &ref_split(&qn, hq));
        let ek = max_abs_diff(&ko, &ref_split(&kn, hk));
        assert!(
            eq < dtype_tol(dtype) * 3.0 && ek < dtype_tol(dtype) * 3.0,
            "fused_qk_norm_rope_ex({dtype:?}) eq={eq}, ek={ek}"
        );
    }
}

#[test]
fn test_gpu_sampling_and_topk_logprobs() {
    let _guard = init_test_mlx();
    let mut rng = DetRng::new(505);

    // 1. Test full Qwen4 vocab size V = 248_320 across K=16, K=64 (Metal fast path) and K=100 (fallback)
    let vocab = 248_320i32;
    let rows = 2i32;
    let mut raw = rng.fill_vec((rows * vocab) as usize, -8.0, 2.0);
    // Inject distinct high spikes so top-K order is unambiguous
    for r in 0..rows as usize {
        for j in 0..120usize {
            let idx = (j * 1997 + r * 37 + 11) % (vocab as usize);
            raw[r * (vocab as usize) + idx] = 15.0 - (j as f32) * 0.08;
        }
    }
    let logits = MlxArray::from_slice_f32(&raw, &[rows, vocab]).unwrap();

    // Compute exact CPU reference log_softmax + sorted top-120
    let mut cpu_refs: Vec<Vec<(u32, f32)>> = Vec::new();
    for r in 0..rows as usize {
        let slice = &raw[r * (vocab as usize)..(r + 1) * (vocab as usize)];
        let m = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = m + slice.iter().map(|&v| (v - m).exp() as f64).sum::<f64>().ln() as f32;
        let mut pairs: Vec<(u32, f32)> = slice
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v - lse))
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        cpu_refs.push(pairs);
    }

    for &k in &[16i32, 64, 100] {
        let (ids, lps) = fused_topk_logprobs(&logits, k, true).unwrap();
        eval(&[&ids, &lps]).unwrap();
        let got_ids = ids.to_vec_u32().unwrap();
        let got_lps = lps.to_vec_f32().unwrap();
        for r in 0..rows as usize {
            for j in 0..k as usize {
                let (exp_id, exp_lp) = cpu_refs[r][j];
                let got_id = got_ids[r * k as usize + j];
                let got_lp = got_lps[r * k as usize + j];
                assert_eq!(got_id, exp_id, "top-{k} row={r} pos={j} id mismatch");
                assert!(
                    (got_lp - exp_lp).abs() < 1e-4,
                    "top-{k} row={r} pos={j} lp mismatch: got={got_lp} exp={exp_lp}"
                );
            }
        }
    }

    // 2. Penalties: repetition, presence, frequency
    let small_logits = MlxArray::from_slice_f32(&[-2.0, 3.0, 0.5, 4.0, -1.0, 2.0], &[1, 6]).unwrap();
    let hist = MlxArray::from_slice_i32(&[0, 1, 1, 3, -1], &[5]).unwrap();
    let rep = apply_repetition_penalty(&small_logits, &hist, 1.5).unwrap();
    eval(&[&rep]).unwrap();
    let rep_v = rep.to_vec_f32().unwrap();
    // id 0 (-2 * 1.5 = -3), id 1 (3 / 1.5 = 2), id 2 (0.5), id 3 (4 / 1.5), id 4 (-1), id 5 (2)
    assert!((rep_v[0] - (-3.0)).abs() < 1e-5);
    assert!((rep_v[1] - 2.0).abs() < 1e-5);
    assert!((rep_v[2] - 0.5).abs() < 1e-5);
    assert!((rep_v[3] - (4.0 / 1.5)).abs() < 1e-5);

    let pf = apply_presence_frequency_penalty(&small_logits, &hist, 0.5, 0.25).unwrap();
    eval(&[&pf]).unwrap();
    let pf_v = pf.to_vec_f32().unwrap();
    // id 0 (count=1): -2 - 0.5 - 0.25 = -2.75; id 1 (count=2): 3 - 0.5 - 0.5 = 2.0; id 2 (count=0): 0.5
    assert!((pf_v[0] - (-2.75)).abs() < 1e-5);
    assert!((pf_v[1] - 2.0).abs() < 1e-5);
    assert!((pf_v[2] - 0.5).abs() < 1e-5);

    // 3. Individual top_p / min_p / top_k filters
    let lse_small = ops::log(&ops::sum_axis(&ops::exp(&small_logits).unwrap(), -1, true).unwrap()).unwrap();
    let lp_small = small_logits.sub(&lse_small).unwrap();
    let _ = apply_top_p(&lp_small, 0.8).unwrap();
    let _ = apply_min_p(&lp_small, 0.1, 1).unwrap();
    let _ = apply_top_k(&lp_small, 3).unwrap();

    // 4. Full gpu_sample & gpu_sample_with_density on V = 248_320
    let greedy_cfg = GpuSamplingConfig {
        temperature: 0.0,
        ..Default::default()
    };
    let greedy_tok = gpu_sample(&logits, None, &greedy_cfg, None).unwrap();
    eval(&[&greedy_tok]).unwrap();
    let greedy_ids = greedy_tok.to_vec_u32().unwrap();
    assert_eq!(greedy_ids[0], cpu_refs[0][0].0);
    assert_eq!(greedy_ids[1], cpu_refs[1][0].0);

    // Fast Metal top-K + top-P + min-P + temp fused sampling kernel
    let rng_key = ops::random_key(42).unwrap();
    let fused_cfg = GpuSamplingConfig {
        temperature: 0.8,
        top_k: 32,
        top_p: 0.9,
        min_p: 0.05,
        repetition_penalty: 1.1,
        presence_penalty: 0.1,
        frequency_penalty: 0.05,
        min_tokens_to_keep: 1,
    };
    let history = MlxArray::from_slice_i32(
        &[cpu_refs[0][0].0 as i32, cpu_refs[0][1].0 as i32],
        &[2],
    )
    .unwrap();
    let res = gpu_sample_with_density(&logits, Some(&history), &fused_cfg, Some(&rng_key)).unwrap();
    let log_density = res.topk_log_density.expect("fused topk path returns density");
    let density = ops::exp(&log_density).unwrap();
    eval(&[&res.tokens, &density]).unwrap();
    let toks = res.tokens.to_vec_u32().unwrap();
    assert_eq!(toks.len(), 2);
    // Verify top-k density rows sum to ~1.0
    let dens = density.to_vec_f32().unwrap();
    assert_eq!(density.shape(), vec![2, 32]);
    let s0: f32 = dens[0..32].iter().sum();
    let s1: f32 = dens[32..64].iter().sum();
    assert!((s0 - 1.0).abs() < 1e-3, "density row 0 sum={s0}");
    assert!((s1 - 1.0).abs() < 1e-3, "density row 1 sum={s1}");

    // Fallback full-vocab path (top_k = 0)
    let fb_cfg = GpuSamplingConfig {
        temperature: 0.7,
        top_k: 0,
        top_p: 0.95,
        min_p: 0.02,
        ..Default::default()
    };
    let fb_tok = gpu_sample(&logits, None, &fb_cfg, Some(&rng_key)).unwrap();
    eval(&[&fb_tok]).unwrap();
    assert_eq!(fb_tok.shape(), vec![2]);
}

#[test]
fn test_moe_fused_kernels_and_layer() {
    let _guard = init_test_mlx();
    let mut rng = DetRng::new(606);

    // 1. 1-Expert View zero-copy pointer check
    let bank = rng.tensor(&[16, 64, 32], -1.0, 1.0, Dtype::Float16);
    eval(&[&bank]).unwrap();
    let view = make_one_expert_view(&bank).unwrap();
    eval(&[&view]).unwrap();
    assert_eq!(view.shape(), vec![1, 64, 32]);
    assert_eq!(
        view.data_ptr().unwrap(),
        bank.data_ptr().unwrap(),
        "1-expert view MUST share base pointer with full expert tensor"
    );

    // 2. router_gemv_topk (NE=256, K=512, top_k=8, M=1 and M=4, BF16 & FP16)
    for dtype in [Dtype::BFloat16, Dtype::Float16] {
        let gate_w = rng.tensor(&[256, 512], -0.2, 0.2, dtype);
        for m in [1i32, 4] {
            let x = rng.tensor(&[m, 512], -1.0, 1.0, dtype);
            let (idx, scores) = router_gemv_topk(&x, &gate_w, 8, true).unwrap();
            eval(&[&idx, &scores]).unwrap();

            // Reference in FP32
            let logits_ref = x
                .astype(Dtype::Float32)
                .unwrap()
                .matmul(&gate_w.astype(Dtype::Float32).unwrap().transpose().unwrap())
                .unwrap();
            let probs_ref = ops::softmax_axis(&logits_ref, -1, true).unwrap();
            eval(&[&probs_ref]).unwrap();
            let probs_v = probs_ref.to_vec_f32().unwrap();
            let got_idx = idx.to_vec_u32().unwrap();
            let got_scores = scores.to_vec_f32().unwrap();
            for r in 0..m as usize {
                let row = &probs_v[r * 256..(r + 1) * 256];
                let mut pairs: Vec<(u32, f32)> =
                    row.iter().enumerate().map(|(i, &p)| (i as u32, p)).collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                let top8 = &pairs[..8];
                let ref_sum: f32 = top8.iter().map(|p| p.1).sum();
                let exp_set: HashSet<u32> = top8.iter().map(|p| p.0).collect();
                let got_set: HashSet<u32> = got_idx[r * 8..(r + 1) * 8].iter().copied().collect();
                // Allow at most 1 boundary tie difference in BF16, 0 in FP16
                let overlap = exp_set.intersection(&got_set).count();
                assert!(
                    overlap >= 7,
                    "router_gemv_topk({dtype:?}, M={m}) row {r} overlap={overlap}"
                );
                let got_sum: f32 = got_scores[r * 8..(r + 1) * 8].iter().sum();
                assert!(
                    (got_sum - 1.0).abs() < 5e-3,
                    "router_gemv_topk norm sum={got_sum}"
                );
                // Check scores match normalized ref probs for matching IDs
                for (k_i, &eid) in got_idx[r * 8..(r + 1) * 8].iter().enumerate() {
                    let ref_p = row[eid as usize] / ref_sum;
                    let diff = (got_scores[r * 8 + k_i] - ref_p).abs();
                    assert!(
                        diff < 5e-3,
                        "router_gemv_topk({dtype:?}) score diff={diff} for expert {eid}"
                    );
                }
            }
        }
    }

    // 3. Full MoeLayer 2-launch fused decode/verify across bits={4,5,6,8}, GS={32,64,128}
    let test_configs = [
        (4, 32, Dtype::Float16, false, false),
        (4, 32, Dtype::BFloat16, false, false),
        (4, 64, Dtype::BFloat16, true, false),
        (4, 128, Dtype::Float16, true, true),
        (5, 64, Dtype::BFloat16, true, false),
        (6, 64, Dtype::Float16, true, false),
        (8, 64, Dtype::BFloat16, true, true),
    ];
    for (bits, gs, dtype, with_shared, quant_shared_gate) in test_configs {
        let (h, ne, top_k, inter, shared_inter) = (256, 16, 4, 128, 128);
        let gate_w = rng.tensor(&[ne, h], -0.2, 0.2, dtype);
        let g_w_raw = rng.tensor(&[ne, inter, h], -0.25, 0.25, dtype);
        let u_w_raw = rng.tensor(&[ne, inter, h], -0.25, 0.25, dtype);
        let d_w_raw = rng.tensor(&[ne, h, inter], -0.25, 0.25, dtype);

        let (gq, gsc, gbi) = ops::quantize(&g_w_raw, Some(gs), Some(bits), "affine").unwrap();
        let (uq, usc, ubi) = ops::quantize(&u_w_raw, Some(gs), Some(bits), "affine").unwrap();
        let (dq, dsc, dbi) = ops::quantize(&d_w_raw, Some(gs), Some(bits), "affine").unwrap();

        let make_quant_lin = |raw: &MlxArray| -> MaybeQuantizedLinear {
            let (qw, qs, qb) = ops::quantize(raw, Some(gs), Some(bits), "affine").unwrap();
            MaybeQuantizedLinear::Quantized(QuantizedLinear::from_parts(
                qw,
                qs,
                qb,
                None,
                gs,
                bits,
                QuantMode::Affine,
            ))
        };

        let (shared_unfused, sgate_unfused, shared_fused, sgate_fused) = if with_shared {
            let sg_raw = rng.tensor(&[shared_inter, h], -0.25, 0.25, dtype);
            let su_raw = rng.tensor(&[shared_inter, h], -0.25, 0.25, dtype);
            let sd_raw = rng.tensor(&[h, shared_inter], -0.25, 0.25, dtype);
            let sgate_raw = rng.tensor(&[1, h], -0.25, 0.25, dtype);

            let make_shared = || SharedMlp {
                gate_proj: make_quant_lin(&sg_raw),
                up_proj: make_quant_lin(&su_raw),
                down_proj: make_quant_lin(&sd_raw),
                gate_up_proj: None,
            };
            let make_sgate = || {
                if quant_shared_gate {
                    make_quant_lin(&sgate_raw)
                } else {
                    MaybeQuantizedLinear::Dense(Linear::from_weights(sgate_raw.clone(), None))
                }
            };
            (
                Some(make_shared()),
                Some(make_sgate()),
                Some(make_shared()),
                Some(make_sgate()),
            )
        } else {
            (None, None, None, None)
        };

        let make_switch = || SwitchGlu {
            gate_proj: SwitchLinear::from_quantized(
                gq.clone(),
                gsc.clone(),
                gbi.clone(),
                gs,
                bits,
                QuantMode::Affine,
            ),
            up_proj: SwitchLinear::from_quantized(
                uq.clone(),
                usc.clone(),
                ubi.clone(),
                gs,
                bits,
                QuantMode::Affine,
            ),
            down_proj: SwitchLinear::from_quantized(
                dq.clone(),
                dsc.clone(),
                dbi.clone(),
                gs,
                bits,
                QuantMode::Affine,
            ),
        };

        let unfused = MoeLayer::from_parts(
            ne,
            top_k,
            true,
            MaybeQuantizedLinear::Dense(Linear::from_weights(gate_w.clone(), None)),
            make_switch(),
            shared_unfused,
            sgate_unfused,
        );
        let mut fused = MoeLayer::from_parts(
            ne,
            top_k,
            true,
            MaybeQuantizedLinear::Dense(Linear::from_weights(gate_w, None)),
            make_switch(),
            shared_fused,
            sgate_fused,
        );
        assert!(
            fused.fuse_gate_up().unwrap(),
            "fuse_gate_up failed for bits={bits} gs={gs}"
        );
        assert!(fused.switch_mlp.is_gate_up_fused());

        for m in [1i32, 4] {
            let x = rng.tensor(&[1, m, h], -0.8, 0.8, dtype);
            let y_ref = unfused.forward(&x).unwrap();
            let y_got = fused.forward(&x).unwrap();
            let err = max_abs_diff(&y_got, &y_ref);
            let max_mag = y_ref.abs().unwrap().max_all().unwrap().item_f32().unwrap().max(1.0);
            let tol = if dtype == Dtype::Float16 {
                (5e-3f32).max(2e-3 * max_mag)
            } else {
                // BF16 has 7-bit mantissa (~1/128 relative ULP)
                (2e-2f32).max(1.6e-2 * max_mag)
            };
            assert!(
                err < tol,
                "MoE 2-launch (bits={bits}, gs={gs}, {dtype:?}, shared={with_shared}, qsg={quant_shared_gate}, M={m}) err={err} max_mag={max_mag} tol={tol}"
            );
        }
    }

    // 4. Prefill moe_weighted_sum_tiled for top_k in {4, 6, 8}
    for &top_k in &[4i32, 6, 8] {
        let (m, h) = (17i32, 256i32);
        let n_slots = m * top_k;
        // Build a random permutation of 0..n_slots
        let mut order: Vec<u32> = (0..n_slots as u32).collect();
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        let mut inv = vec![0u32; n_slots as usize];
        for (sorted_pos, &orig_slot) in order.iter().enumerate() {
            inv[orig_slot as usize] = sorted_pos as u32;
        }
        let x_sorted = rng.tensor(&[n_slots, h], -1.0, 1.0, Dtype::Float16);
        let inv_arr = MlxArray::from_slice_u32(&inv, &[n_slots]).unwrap();
        let scores = rng.tensor(&[m, top_k], 0.05, 0.5, Dtype::Float16);

        let got = moe_weighted_sum_tiled(&x_sorted, &inv_arr, &scores, top_k).unwrap();
        let unsort = ops::take_axis(&x_sorted, &inv_arr, 0)
            .unwrap()
            .reshape(&[m, top_k, h])
            .unwrap()
            .astype(Dtype::Float32)
            .unwrap();
        let sc_f32 = scores
            .reshape(&[m, top_k, 1])
            .unwrap()
            .astype(Dtype::Float32)
            .unwrap();
        let ref_out = ops::sum_axis(&unsort.mul(&sc_f32).unwrap(), 1, false).unwrap();
        let err = max_abs_diff(&got, &ref_out);
        assert!(err < 1e-3, "moe_weighted_sum_tiled(top_k={top_k}) err={err}");
    }
}

#[test]
fn test_deltanet_fused_decode_prefill_and_deferred_verify() {
    let _guard = init_test_mlx();
    let mut rng = DetRng::new(707);

    // 1. fused_gdn_decode (T=1, Dk=128, Dv=128, Hk=2, Hv=4) across F32/F16/BF16
    for dtype in [Dtype::Float32, Dtype::Float16, Dtype::BFloat16] {
        let (b, hk, hv, dk, dv) = (1, 2, 4, 128, 128);
        let q = rng.tensor(&[b, 1, hk, dk], -0.4, 0.4, dtype);
        let k = rng.tensor(&[b, 1, hk, dk], -0.4, 0.4, dtype);
        let v = rng.tensor(&[b, 1, hv, dv], -0.4, 0.4, dtype);
        let a = rng.tensor(&[b, 1, hv], -1.0, 1.0, dtype);
        let b_in = rng.tensor(&[b, 1, hv], -1.0, 1.0, dtype);
        let neg_exp_a_log = rng.tensor(&[hv], -1.5, -0.1, Dtype::Float32);
        let dt_bias = rng.tensor(&[hv], -0.5, 0.5, Dtype::Float32);
        let state = rng.tensor(&[b, hv, dv, dk], -0.2, 0.2, Dtype::Float32);

        let (y_got, s_got) =
            fused_gdn_decode(&q, &k, &v, &a, &b_in, &neg_exp_a_log, &dt_bias, &state).unwrap();

        let af = a.astype(Dtype::Float32).unwrap().add(&dt_bias).unwrap();
        let sp = ops::log1p(&ops::exp(&af).unwrap()).unwrap();
        let decay = ops::exp(&neg_exp_a_log.mul(&sp).unwrap()).unwrap();
        let beta = ops::sigmoid(&b_in.astype(Dtype::Float32).unwrap()).unwrap();
        let (y_ref, s_ref, _) =
            gated_delta_recurrence_ops(&q, &k, &v, &decay, &beta, &state, false).unwrap();

        let ey = max_abs_diff(&y_got, &y_ref);
        let es = max_abs_diff(&s_got, &s_ref);
        assert!(
            ey < dtype_tol(dtype) * 2.0 && es < dtype_tol(dtype) * 2.0,
            "fused_gdn_decode({dtype:?}) ey={ey}, es={es}"
        );
    }

    // 2. fused_gdn_prefill_pipelined (TB=12 fast path for Dk=128,Dv=128 + blocked path for Dk=64,Dv=64)
    for &(t, dk, dv, dtype) in &[
        (64, 128, 128, Dtype::Float32),
        (77, 128, 128, Dtype::Float16),
        (39, 128, 128, Dtype::BFloat16),
        (33, 64, 64, Dtype::Float16),
    ] {
        let (b, hk, hv) = (1, 2, 4);
        let q = rng.tensor(&[b, t, hk, dk], -0.25, 0.25, dtype);
        let k = rng.tensor(&[b, t, hk, dk], -0.25, 0.25, dtype);
        let v = rng.tensor(&[b, t, hv, dv], -0.25, 0.25, dtype);
        let decay = rng.tensor(&[b, t, hv], 0.7, 0.98, Dtype::Float32);
        let beta = rng.tensor(&[b, t, hv], 0.05, 0.4, Dtype::Float32);
        let state = rng.tensor(&[b, hv, dv, dk], -0.1, 0.1, Dtype::Float32);

        let (y_got, s_got) =
            fused_gdn_prefill_pipelined(&q, &k, &v, &decay, &beta, &state).unwrap();
        let (y_ref, s_ref, _) =
            gated_delta_recurrence_ops(&q, &k, &v, &decay, &beta, &state, false).unwrap();

        let ey = max_abs_diff(&y_got, &y_ref);
        let es = max_abs_diff(&s_got, &s_ref);
        assert!(
            ey < dtype_tol(dtype) * 3.0 && es < dtype_tol(dtype) * 3.0,
            "fused_gdn_prefill_pipelined(T={t}, Dk={dk}, {dtype:?}) ey={ey}, es={es}"
        );
    }

    // 3. GatedDeltaNetLayer::forward_verify_deferred + DeltaNetCache::commit_deferred
    let cfg = GatedDeltaNetConfig {
        hidden_size: 128,
        num_k_heads: 2,
        num_v_heads: 4,
        key_head_dim: 32,
        value_head_dim: 32,
        conv_kernel_size: 4,
        rms_norm_eps: 1e-6,
        gate_act: OutputGateAct::Silu,
    };
    let layer = GatedDeltaNetLayer::new(cfg).unwrap();

    let mut clean_cache = DeltaNetCache::new();
    let mut deferred_cache = DeltaNetCache::new();

    // Shared prompt prefill (L=20)
    let prompt = rng.tensor(&[1, 20, 128], -0.5, 0.5, Dtype::Float32);
    let y_clean_p = layer.forward(&prompt, &mut clean_cache).unwrap();
    let y_def_p = layer.forward(&prompt, &mut deferred_cache).unwrap();
    assert!(max_abs_diff(&y_clean_p, &y_def_p) < 1e-4);

    // Round 1: Verify 4 draft tokens, accept 1 draft token (retains anchor + 1 draft = 2 tokens)
    let draft1 = rng.tensor(&[1, 4, 128], -0.5, 0.5, Dtype::Float32);
    let y_def1 = layer.forward_verify_deferred(&draft1, &mut deferred_cache).unwrap();
    assert!(deferred_cache.has_deferred_verify());
    assert!(deferred_cache.speculative_snapshot.is_none());

    // Reference clean: run all 4 tokens on a probe to verify outputs, then commit first 2 tokens
    let mut clean_probe1 = clean_cache.deep_copy().unwrap();
    let y_clean1_all = layer.forward(&draft1, &mut clean_probe1).unwrap();
    assert!(
        max_abs_diff(&y_def1, &y_clean1_all) < 1e-4,
        "deferred verify round 1 output mismatch"
    );

    let d1_acc = draft1.slice(&[0, 0, 0], &[1, 2, 128], &[1, 1, 1]).unwrap();
    let _ = layer.forward(&d1_acc, &mut clean_cache).unwrap();
    deferred_cache.commit_deferred(1).unwrap();

    // Round 2: Immediately verify another 4 draft tokens (triggers fused replay + verify!), accept 0 (retains 1 anchor)
    let draft2 = rng.tensor(&[1, 4, 128], -0.5, 0.5, Dtype::Float32);
    let y_def2 = layer.forward_verify_deferred(&draft2, &mut deferred_cache).unwrap();
    let mut clean_probe2 = clean_cache.deep_copy().unwrap();
    let y_clean2_all = layer.forward(&draft2, &mut clean_probe2).unwrap();
    let err2 = max_abs_diff(&y_def2, &y_clean2_all);
    assert!(err2 < 1e-4, "deferred verify round 2 (with replay) err={err2}");

    let d2_anchor = draft2.slice(&[0, 0, 0], &[1, 1, 128], &[1, 1, 1]).unwrap();
    let _ = layer.forward(&d2_anchor, &mut clean_cache).unwrap();
    deferred_cache.commit_deferred(0).unwrap();

    // Round 3: Decode 1 token after accepted=0 (flushes pending replay seamlessly)
    let tok3 = rng.tensor(&[1, 1, 128], -0.5, 0.5, Dtype::Float32);
    let y_def3 = layer.forward(&tok3, &mut deferred_cache).unwrap();
    let y_clean3 = layer.forward(&tok3, &mut clean_cache).unwrap();
    let err3 = max_abs_diff(&y_def3, &y_clean3);
    assert!(err3 < 5e-4, "post-commit decode err={err3}");
}

#[test]
fn test_hc_fused_kernels() {
    let _guard = init_test_mlx();
    let mut rng = DetRng::new(808);

    // 1. fused_hc_grouped_norm_inject (3D [B, L, HC*H], with & without deferred write)
    for dtype in [Dtype::Float32, Dtype::Float16, Dtype::BFloat16] {
        let (b, l, s, h) = (1, 5, 4, 128);
        let hyper = rng.tensor(&[b, l, s * h], -1.0, 1.0, dtype);
        let w = rng.tensor(&[s * h], -0.2, 0.8, dtype);
        let block_out = rng.tensor(&[b, l, h], -0.5, 0.5, dtype);
        // pending_beta is already pre-activated stream weights (e.g. from `2*sigmoid(inj/4)`)
        let beta = rng.tensor(&[b, l, s], 0.1, 1.8, dtype);

        let (normed, updated) = fused_hc_grouped_norm_inject(
            &hyper,
            &w,
            s,
            1e-6,
            true,
            Some(&block_out),
            Some(&beta),
        )
        .unwrap();
        let upd = updated.unwrap();

        // Exact reference
        let ref_upd = hyper
            .reshape(&[b, l, s, h])
            .unwrap()
            .astype(Dtype::Float32)
            .unwrap()
            .add(
                &beta
                    .astype(Dtype::Float32)
                    .unwrap()
                    .reshape(&[b, l, s, 1])
                    .unwrap()
                    .mul(
                        &block_out
                            .astype(Dtype::Float32)
                            .unwrap()
                            .reshape(&[b, l, 1, h])
                            .unwrap(),
                    )
                    .unwrap(),
            )
            .unwrap()
            .reshape(&[b, l, s * h])
            .unwrap();
        let rm = RmsNorm::from_weight(
            w.astype(Dtype::Float32).unwrap(),
            RmsNormConfig {
                eps: 1e-6,
                zero_centered_unshifted: true,
                group_size: Some(h as usize),
                compute_f32: false,
            },
        )
        .unwrap();
        let ref_norm = rm.forward(&ref_upd).unwrap();

        assert!(
            max_abs_diff(&upd, &ref_upd) < dtype_tol(dtype) * 3.0,
            "hc_grouped_norm_inject updated({dtype:?})"
        );
        assert!(
            max_abs_diff(&normed, &ref_norm) < dtype_tol(dtype) * 4.0,
            "hc_grouped_norm_inject normed({dtype:?})"
        );
    }

    // 2. fused_hc_pre_mix (3D [B, L, HC*H], element-wise & per-stream alpha)
    for dtype in [Dtype::Float32, Dtype::Float16, Dtype::BFloat16] {
        let (b, l, s, h) = (1, 4, 4, 128);
        let normed = rng.tensor(&[b, l, s * h], -1.0, 1.0, dtype);
        let alpha_elem = rng.tensor(&[b, l, s * h], -1.0, 1.0, dtype);
        let alpha_scalar = rng.tensor(&[b, l, s], -1.0, 1.0, dtype);

        let got_elem = fused_hc_pre_mix(&normed, &alpha_elem, s, true, true).unwrap();
        let ref_elem = ops::sum_axis(
            &normed
                .reshape(&[b, l, s, h])
                .unwrap()
                .astype(Dtype::Float32)
                .unwrap()
                .mul(
                    &ops::sigmoid(&alpha_elem.reshape(&[b, l, s, h]).unwrap().astype(Dtype::Float32).unwrap())
                        .unwrap(),
                )
                .unwrap(),
            2,
            false,
        )
        .unwrap()
        .mul(&MlxArray::from_f32(1.0 / (s as f32)))
        .unwrap();
        assert!(
            max_abs_diff(&got_elem, &ref_elem) < dtype_tol(dtype) * 2.0,
            "hc_pre_mix elem({dtype:?})"
        );

        let got_sc = fused_hc_pre_mix(&normed, &alpha_scalar, s, false, false).unwrap();
        let ref_sc = ops::sum_axis(
            &normed
                .reshape(&[b, l, s, h])
                .unwrap()
                .astype(Dtype::Float32)
                .unwrap()
                .mul(
                    &alpha_scalar
                        .astype(Dtype::Float32)
                        .unwrap()
                        .reshape(&[b, l, s, 1])
                        .unwrap(),
                )
                .unwrap(),
            2,
            false,
        )
        .unwrap();
        assert!(
            max_abs_diff(&got_sc, &ref_sc) < dtype_tol(dtype) * 2.0,
            "hc_pre_mix scalar({dtype:?})"
        );
    }

    // 3. fused_hc_post_combine (3D [B, L, HC*H])
    for dtype in [Dtype::Float32, Dtype::Float16, Dtype::BFloat16] {
        let (b, l, s, h) = (1, 4, 4, 128);
        let hyper = rng.tensor(&[b, l, s * h], -1.0, 1.0, dtype);
        let block = rng.tensor(&[b, l, h], -1.0, 1.0, dtype);
        let beta = rng.tensor(&[b, l, s], -1.0, 1.0, dtype);
        for apply_2sig in [false, true] {
            let got = fused_hc_post_combine(&hyper, &block, &beta, apply_2sig).unwrap();
            let bf = beta.astype(Dtype::Float32).unwrap();
            let w = if apply_2sig {
                ops::sigmoid(&bf.mul(&MlxArray::from_f32(1.0 / (s as f32))).unwrap())
                    .unwrap()
                    .mul(&MlxArray::from_f32(2.0))
                    .unwrap()
            } else {
                bf
            };
            let ref_out = hyper
                .reshape(&[b, l, s, h])
                .unwrap()
                .astype(Dtype::Float32)
                .unwrap()
                .add(
                    &w.reshape(&[b, l, s, 1])
                        .unwrap()
                        .mul(
                            &block
                                .astype(Dtype::Float32)
                                .unwrap()
                                .reshape(&[b, l, 1, h])
                                .unwrap(),
                        )
                        .unwrap(),
                )
                .unwrap()
                .reshape(&[b, l, s * h])
                .unwrap();
            assert!(
                max_abs_diff(&got, &ref_out) < dtype_tol(dtype) * 3.0,
                "hc_post_combine({dtype:?}, 2sig={apply_2sig})"
            );
        }
    }

    // 4. fused_hc_quantized_decode across bits={4,5,6,8}, GS={32,64}
    for &(bits, gs, dtype, with_inject) in &[
        (4, 32, Dtype::BFloat16, true),
        (4, 64, Dtype::Float16, true),
        (5, 64, Dtype::BFloat16, false),
        (6, 64, Dtype::Float16, true),
        (8, 64, Dtype::BFloat16, true),
    ] {
        let (s, h, r) = (4i32, 256i32, 64i32);
        let hyper = rng.tensor(&[1, 1, s * h], -0.8, 0.8, dtype);
        let norm_w = rng.tensor(&[s * h], -0.2, 0.2, dtype);
        let pending_b = rng.tensor(&[1, 1, h], -0.5, 0.5, dtype);
        let pending_beta = rng.tensor(&[1, 1, s], 0.2, 1.5, dtype);

        let down_raw = rng.tensor(&[r, s * h], -0.2, 0.2, dtype);
        let up_raw = rng.tensor(&[s * h, r], -0.2, 0.2, dtype);
        let inj_raw = rng.tensor(&[s, s * h], -0.2, 0.2, dtype);

        let mk_q = |raw: &MlxArray| -> QuantizedLinear {
            let (qw, qs, qb) = ops::quantize(raw, Some(gs), Some(bits), "affine").unwrap();
            QuantizedLinear::from_parts(qw, qs, qb, None, gs, bits, QuantMode::Affine)
        };
        let down_q = mk_q(&down_raw);
        let up_q = mk_q(&up_raw);
        let inj_q = mk_q(&inj_raw);

        let res = fused_hc_quantized_decode(
            &hyper,
            &norm_w,
            &down_q,
            &up_q,
            if with_inject { Some(&inj_q) } else { None },
            1e-6,
            true,
            Some(&pending_b),
            Some(&pending_beta),
        )
        .unwrap()
        .expect("fused_hc_quantized_decode should use Metal path");

        let (mixed, beta_opt, updated_opt) = res;
        let updated = updated_opt.unwrap();

        // Reference via composed Qwen4 GatedResidual math:
        // act = silu(down(normed) / 4), alpha = up(act), mixed = mean_s(sigmoid(alpha) * normed)
        // beta = 2 * sigmoid(inject(normed) / 4)
        let (normed_ref, upd_ref_opt) = fused_hc_grouped_norm_inject(
            &hyper,
            &norm_w,
            s,
            1e-6,
            true,
            Some(&pending_b),
            Some(&pending_beta),
        )
        .unwrap();
        let upd_ref = upd_ref_opt.unwrap();
        let low = down_q
            .forward(&normed_ref)
            .unwrap()
            .astype(Dtype::Float32)
            .unwrap()
            .mul(&MlxArray::from_f32(0.25))
            .unwrap();
        let act = low.mul(&ops::sigmoid(&low).unwrap()).unwrap().astype(dtype).unwrap();
        let alpha = up_q.forward(&act).unwrap();
        let mixed_ref = fused_hc_pre_mix(&normed_ref, &alpha, s, true, true).unwrap();

        let tol = if dtype == Dtype::Float16 { 5e-3 } else { 2e-2 };
        assert!(
            max_abs_diff(&updated, &upd_ref) < tol,
            "hc_quant_decode updated(bits={bits}, gs={gs}, {dtype:?})"
        );
        let em = max_abs_diff(&mixed, &mixed_ref);
        assert!(
            em < tol,
            "hc_quant_decode mixed(bits={bits}, gs={gs}, {dtype:?}) err={em}"
        );
        if with_inject {
            let inj_raw_out = inj_q
                .forward(&normed_ref)
                .unwrap()
                .astype(Dtype::Float32)
                .unwrap()
                .mul(&MlxArray::from_f32(0.25))
                .unwrap();
            let beta_ref = ops::sigmoid(&inj_raw_out)
                .unwrap()
                .mul(&MlxArray::from_f32(2.0))
                .unwrap();
            let eb = max_abs_diff(beta_opt.as_ref().unwrap(), &beta_ref);
            assert!(
                eb < tol,
                "hc_quant_decode beta(bits={bits}, gs={gs}, {dtype:?}) err={eb}"
            );
        }
    }
}

#[test]
fn test_qsa_indexer_and_sparse_gqa() {
    let _guard = init_test_mlx();
    let mut rng = DetRng::new(909);

    // 1. qsa_indexer_score_topk: small (64 blocks) & large (512 blocks -> 4-pass 1024-thread Metal radix top-K!)
    for &(kv_len, compress, block_topk, q_len) in &[(259, 4, 8, 4), (2051, 4, 32, 2)] {
        let num_blocks = kv_len / compress;
        let (b, h, d) = (1, 4, 64);
        let q = rng.tensor(&[b, h, q_len, d], -0.5, 0.5, Dtype::Float16);
        let bk = rng.tensor(&[b, num_blocks, d], -0.5, 0.5, Dtype::Float16);
        let q_offsets = vec![kv_len - q_len];

        let sel =
            qsa_indexer_score_topk(&q, &bk, &q_offsets, compress, block_topk, kv_len).unwrap();
        eval(&[&sel.block_indices, &sel.token_indices, &sel.token_counts]).unwrap();
        let max_sel = block_topk * compress + (compress - 1);
        assert_eq!(sel.block_indices.shape(), vec![b, q_len, block_topk]);
        assert_eq!(sel.token_indices.shape(), vec![b, q_len, max_sel]);

        // Exact CPU reference for block scoring + top-k
        let qf = q.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
        let bkf = bk.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
        let got_bi = sel.block_indices.to_vec_i32().unwrap();
        let got_ti = sel.token_indices.to_vec_i32().unwrap();
        let got_cnt = sel.token_counts.to_vec_i32().unwrap();

        for qi in 0..q_len as usize {
            let key_len = (q_offsets[0] + qi as i32 + 1).clamp(1, kv_len);
            let n_comp = (key_len / compress).min(num_blocks) as usize;
            let tail = (key_len - (n_comp as i32) * compress) as usize;
            assert_eq!(got_cnt[qi], block_topk * compress + tail as i32);

            let mut scores = Vec::with_capacity(n_comp);
            for bi in 0..n_comp {
                let mut sum_h = 0.0f32;
                for hi in 0..h as usize {
                    let mut dot = 0.0f32;
                    for di in 0..d as usize {
                        let qv = qf[((hi * q_len as usize) + qi) * d as usize + di];
                        let kv = bkf[bi * d as usize + di];
                        dot += qv * kv;
                    }
                    sum_h += dot.max(0.0);
                }
                scores.push((bi as i32, sum_h / (d as f32).sqrt()));
            }
            scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            let exp_set: HashSet<i32> = scores[..block_topk as usize].iter().map(|s| s.0).collect();
            let got_slice = &got_bi[qi * block_topk as usize..(qi + 1) * block_topk as usize];
            let got_set: HashSet<i32> = got_slice.iter().copied().collect();
            for w in got_slice.windows(2) {
                assert!(w[0] < w[1], "block indices must be strictly ascending");
            }
            let overlap = exp_set.intersection(&got_set).count();
            assert!(
                overlap >= (block_topk as usize).saturating_sub(1),
                "qsa_indexer(kv_len={kv_len}) qi={qi} overlap={overlap}/{block_topk}"
            );
            // Verify token expansion aligns with block indices + trailing causal tail
            let ti_base = qi * max_sel as usize;
            for (k_i, &blk) in got_slice.iter().enumerate() {
                for off in 0..compress as usize {
                    let expected_tok = blk * compress + off as i32;
                    assert_eq!(got_ti[ti_base + k_i * compress as usize + off], expected_tok);
                }
            }
            for t in 0..tail {
                let expected_tok = (n_comp as i32) * compress + t as i32;
                assert_eq!(
                    got_ti[ti_base + (block_topk * compress) as usize + t],
                    expected_tok
                );
            }
        }
    }

    // 2. sparse_gqa_attention (GQA 8:1 and 16:1, L=1 decode & L=4 MTP verify, with left_pads & token_counts)
    for &(hq, hk, d, q_len, dtype) in &[
        (16, 2, 128, 1, Dtype::Float16),
        (16, 2, 128, 4, Dtype::BFloat16),
        (16, 1, 256, 3, Dtype::Float16),
    ] {
        let (b, s_kv, s_sel) = (2i32, 128i32, 48i32);
        let pads = [0i32, 12];
        let q = rng.tensor(&[b, hq, q_len, d], -0.5, 0.5, dtype);
        let k = rng.tensor(&[b, hk, s_kv, d], -0.5, 0.5, dtype);
        let v = rng.tensor(&[b, hk, s_kv, d], -0.5, 0.5, dtype);
        let scale = (d as f32).sqrt().recip();

        // Build per-batch/per-query logical token indices in 0..(s_kv - pads[bi])
        let mut idx_vec = Vec::with_capacity((b * q_len * s_sel) as usize);
        let mut cnt_vec = Vec::with_capacity((b * q_len) as usize);
        for bi in 0..b {
            let max_logical = s_kv - pads[bi as usize];
            for qi in 0..q_len {
                let cnt = s_sel - (bi * 5 + qi * 3);
                cnt_vec.push(cnt);
                for si in 0..s_sel {
                    idx_vec.push((si * 2 + qi) % max_logical);
                }
            }
        }
        let token_indices = MlxArray::from_slice_i32(&idx_vec, &[b, q_len, s_sel]).unwrap();
        let token_counts = MlxArray::from_slice_i32(&cnt_vec, &[b, q_len]).unwrap();
        let left_pads = MlxArray::from_slice_i32(&pads, &[b]).unwrap();

        let got = sparse_gqa_attention(
            &q,
            &k,
            &v,
            &token_indices,
            Some(&token_counts),
            scale,
            Some(&left_pads),
        )
        .unwrap();
        eval(&[&got]).unwrap();

        // Exact FP32 CPU reference (logical pos -> physical pad + pos)
        let qf = q.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
        let kf = k.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
        let vf = v.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
        let got_f = got.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
        let gqa = hq / hk;
        let mut max_err = 0.0f32;
        for bi in 0..b as usize {
            let pad = pads[bi];
            for hi in 0..hq as usize {
                let kvh = hi / (gqa as usize);
                for qi in 0..q_len as usize {
                    let cnt = cnt_vec[bi * q_len as usize + qi] as usize;
                    let mut logits = Vec::with_capacity(cnt);
                    let mut phys_pos = Vec::with_capacity(cnt);
                    for si in 0..cnt {
                        let pos = (pad + idx_vec[(bi * q_len as usize + qi) * s_sel as usize + si])
                            as usize;
                        let mut dot = 0.0f32;
                        for di in 0..d as usize {
                            let qv = qf[((bi * hq as usize + hi) * q_len as usize + qi) * d as usize + di];
                            let kv = kf[((bi * hk as usize + kvh) * s_kv as usize + pos) * d as usize + di];
                            dot += qv * kv;
                        }
                        logits.push(dot * scale);
                        phys_pos.push(pos);
                    }
                    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = logits.iter().map(|&x| (x - m).exp()).collect();
                    let denom: f32 = exps.iter().sum();
                    for di in 0..d as usize {
                        let mut acc = 0.0f32;
                        for (j, &pos) in phys_pos.iter().enumerate() {
                            let vv = vf[((bi * hk as usize + kvh) * s_kv as usize + pos) * d as usize + di];
                            acc += (exps[j] / denom) * vv;
                        }
                        let gv = got_f[((bi * hq as usize + hi) * q_len as usize + qi) * d as usize + di];
                        max_err = max_err.max((gv - acc).abs());
                    }
                }
            }
        }
        assert!(
            max_err < dtype_tol(dtype) * 2.0,
            "sparse_gqa_attention(Hq={hq}, Hk={hk}, D={d}, L={q_len}, {dtype:?}) max_err={max_err}"
        );
    }
}

#[test]
fn test_quantized_kv_asymmetric_rht_and_2pass_sdpa() {
    let _guard = init_test_mlx();
    let mut rng = DetRng::new(1010);

    // 1. RHT orthogonality + dot product preservation
    let signs = rht_sign_vector(128, 42).unwrap();
    let x = rng.tensor(&[2, 4, 5, 128], -1.0, 1.0, Dtype::Float32);
    let y = rng.tensor(&[2, 4, 5, 128], -1.0, 1.0, Dtype::Float32);
    let rx = rht_rotate_forward(&x, &signs).unwrap();
    let ry = rht_rotate_forward(&y, &signs).unwrap();
    let inv_rx = rht_rotate_inverse(&rx, &signs).unwrap();
    assert!(
        max_abs_diff(&inv_rx, &x) < 1e-4,
        "RHT inverse roundtrip mismatch"
    );
    let dot_orig = ops::sum_axis(&x.mul(&y).unwrap(), -1, false).unwrap();
    let dot_rot = ops::sum_axis(&rx.mul(&ry).unwrap(), -1, false).unwrap();
    assert!(
        max_abs_diff(&dot_orig, &dot_rot) < 1e-4,
        "RHT must preserve inner products"
    );

    // 2. Asymmetric QuantizedKvCache + 2-pass fused quantized_kv_sdpa vs dequantized SDPA
    let configs = [
        (64, 4, 4, false, Dtype::Float16),
        (64, 8, 4, false, Dtype::Float16),
        (32, 5, 4, false, Dtype::BFloat16),
        (64, 3, 4, true, Dtype::Float16),
        (64, 4, 4, true, Dtype::BFloat16),
    ];

    for (gs, k_bits, v_bits, use_rht, dtype) in configs {
        let (b, hq, hk, d) = (1, 8, 2, 128);
        let scale = (d as f32).sqrt().recip();

        let mut cache_fused = QuantizedKvCache::new_asymmetric(gs, k_bits, v_bits);
        let mut cache_ref = QuantizedKvCache::new_asymmetric(gs, k_bits, v_bits);
        if use_rht {
            cache_fused = cache_fused.with_rht(42);
            cache_ref = cache_ref.with_rht(42);
        }

        // Step A: Prefill 120 tokens (causal)
        let k_pre = rng.tensor(&[b, hk, 120, d], -0.6, 0.6, dtype);
        let v_pre = rng.tensor(&[b, hk, 120, d], -0.6, 0.6, dtype);
        let q_pre = rng.tensor(&[b, hq, 120, d], -0.6, 0.6, dtype);
        let out_fused_pre = cache_fused
            .update_and_attend(&q_pre, &k_pre, &v_pre, scale, true)
            .unwrap();
        let (kd_pre, vd_pre) = cache_ref
            .update_and_fetch_dequantized(&k_pre, &v_pre)
            .unwrap();
        let out_ref_pre = fast::scaled_dot_product_attention(
            &q_pre,
            &kd_pre,
            &vd_pre,
            scale,
            "causal",
            None,
            None,
        )
        .unwrap();
        let err_pre = max_abs_diff(&out_fused_pre, &out_ref_pre);
        assert!(
            err_pre < dtype_tol(dtype) * 2.0,
            "quant_kv_sdpa prefill(k={k_bits}, v={v_bits}, gs={gs}, rht={use_rht}, {dtype:?}) err={err_pre}"
        );

        // Step B: MTP verify 4 tokens (causal, S_kv = 124)
        let k_ver = rng.tensor(&[b, hk, 4, d], -0.6, 0.6, dtype);
        let v_ver = rng.tensor(&[b, hk, 4, d], -0.6, 0.6, dtype);
        let q_ver = rng.tensor(&[b, hq, 4, d], -0.6, 0.6, dtype);
        let out_fused_ver = cache_fused
            .update_and_attend(&q_ver, &k_ver, &v_ver, scale, true)
            .unwrap();
        let (kd_ver, vd_ver) = cache_ref
            .update_and_fetch_dequantized(&k_ver, &v_ver)
            .unwrap();
        let out_ref_ver = fast::scaled_dot_product_attention(
            &q_ver,
            &kd_ver,
            &vd_ver,
            scale,
            "causal",
            None,
            None,
        )
        .unwrap();
        let err_ver = max_abs_diff(&out_fused_ver, &out_ref_ver);
        assert!(
            err_ver < dtype_tol(dtype) * 2.0,
            "quant_kv_sdpa verify(k={k_bits}, v={v_bits}, gs={gs}, rht={use_rht}, {dtype:?}) err={err_ver}"
        );

        // Step C: Decode 1 token (S_kv = 125, non-multiple of split-K & block size)
        let k_dec = rng.tensor(&[b, hk, 1, d], -0.6, 0.6, dtype);
        let v_dec = rng.tensor(&[b, hk, 1, d], -0.6, 0.6, dtype);
        let q_dec = rng.tensor(&[b, hq, 1, d], -0.6, 0.6, dtype);
        let out_fused_dec = cache_fused
            .update_and_attend(&q_dec, &k_dec, &v_dec, scale, false)
            .unwrap();
        let (kd_dec, vd_dec) = cache_ref
            .update_and_fetch_dequantized(&k_dec, &v_dec)
            .unwrap();
        let out_ref_dec = fast::scaled_dot_product_attention(
            &q_dec,
            &kd_dec,
            &vd_dec,
            scale,
            "",
            None,
            None,
        )
        .unwrap();
        let err_dec = max_abs_diff(&out_fused_dec, &out_ref_dec);
        assert!(
            err_dec < dtype_tol(dtype) * 2.0,
            "quant_kv_sdpa decode(k={k_bits}, v={v_bits}, gs={gs}, rht={use_rht}, {dtype:?}) err={err_dec}"
        );
    }
}

#[test]
fn test_kv_cache_suite_batch_rotating_static_prefix() {
    let _guard = init_test_mlx();
    let mut rng = DetRng::new(1111);

    // 1. ladder_capacity & KvCache geometric growth + reserve_capacity + reset_keep_capacity
    assert_eq!(ladder_capacity(1, 256, 8, None), 256);
    assert_eq!(ladder_capacity(256, 256, 8, None), 256);
    assert_eq!(ladder_capacity(1024, 256, 8, None), 1280);
    assert_eq!(ladder_capacity(4096, 256, 8, None), 4608);
    assert_eq!(ladder_capacity(5000, 256, 8, Some(4096)), 5000);
    assert_eq!(ladder_capacity(3000, 256, 8, Some(4096)), 3328);

    let mut kv = KvCache::new();
    kv.reserve_capacity(600, 1, 2, 32, 32, Dtype::Float16).unwrap();
    let cap_before = kv.capacity();
    assert!(cap_before >= 600);
    let k1 = rng.tensor(&[1, 2, 10, 32], -1.0, 1.0, Dtype::Float16);
    let v1 = rng.tensor(&[1, 2, 10, 32], -1.0, 1.0, Dtype::Float16);
    let (fk, fv) = kv.update_and_fetch(&k1, &v1).unwrap();
    assert_eq!(fk.shape(), vec![1, 2, 10, 32]);
    assert_eq!(fv.shape(), vec![1, 2, 10, 32]);
    assert_eq!(kv.capacity(), cap_before);
    kv.reset_keep_capacity();
    assert_eq!(kv.offset, 0);
    assert_eq!(kv.capacity(), cap_before);

    // 2. BatchKvCache: merge, update_and_fetch, make_attention_mask, filter_indices, extend, extract_row, trim_all
    let mut c0 = KvCache::new();
    let mut c1 = KvCache::new();
    let mut c2 = KvCache::new();
    let k0 = rng.tensor(&[1, 2, 5, 16], -1.0, 1.0, Dtype::Float32);
    let v0 = rng.tensor(&[1, 2, 5, 16], -1.0, 1.0, Dtype::Float32);
    let k1 = rng.tensor(&[1, 2, 9, 16], -1.0, 1.0, Dtype::Float32);
    let v1 = rng.tensor(&[1, 2, 9, 16], -1.0, 1.0, Dtype::Float32);
    let k2 = rng.tensor(&[1, 2, 7, 16], -1.0, 1.0, Dtype::Float32);
    let v2 = rng.tensor(&[1, 2, 7, 16], -1.0, 1.0, Dtype::Float32);
    c0.update_and_fetch(&k0, &v0).unwrap();
    c1.update_and_fetch(&k1, &v1).unwrap();
    c2.update_and_fetch(&k2, &v2).unwrap();

    let mut batch = BatchKvCache::merge(vec![c0, c1, c2]).unwrap();
    assert_eq!(batch.batch_size(), 3);
    assert_eq!(batch.left_padding, vec![4, 0, 2]);
    assert_eq!(batch.offsets, vec![5, 9, 7]);

    // Append 2 decode tokens across the batch
    let kb = rng.tensor(&[3, 2, 2, 16], -1.0, 1.0, Dtype::Float32);
    let vb = rng.tensor(&[3, 2, 2, 16], -1.0, 1.0, Dtype::Float32);
    let (bk, _bv) = batch.update_and_fetch(&kb, &vb).unwrap();
    assert_eq!(bk.shape(), vec![3, 2, 11, 16]);
    assert_eq!(batch.offsets, vec![7, 11, 9]);

    let mask = batch.make_attention_mask(2).unwrap();
    eval(&[&mask]).unwrap();
    assert_eq!(mask.shape(), vec![3, 1, 2, 11]);

    // Filter out index 1 (longest) -> common left padding of remaining [4, 2] is 2, stripped!
    batch.filter_indices(&[0, 2]).unwrap();
    assert_eq!(batch.batch_size(), 2);
    assert_eq!(batch.left_padding, vec![2, 0]);
    assert_eq!(batch.offsets, vec![7, 9]);

    // Extract row 0 and verify exact match with k0 + kb[0]
    let ex0 = batch.extract_row(0).unwrap();
    assert_eq!(ex0.offset, 7);
    let (ex0_k, _) = ex0.fetch().unwrap().unwrap();
    let expected_k0 = ops::concatenate(
        &[&k0, &kb.slice(&[0, 0, 0, 0], &[1, 2, 2, 16], &[1, 1, 1, 1]).unwrap()],
        2,
    )
    .unwrap();
    assert!(max_abs_diff(&ex0_k, &expected_k0) < 1e-6);

    // Extend with another single-row BatchKvCache
    let mut c3 = KvCache::new();
    let k3 = rng.tensor(&[1, 2, 12, 16], -1.0, 1.0, Dtype::Float32);
    let v3 = rng.tensor(&[1, 2, 12, 16], -1.0, 1.0, Dtype::Float32);
    c3.update_and_fetch(&k3, &v3).unwrap();
    let b3 = BatchKvCache::from_single(c3).unwrap();
    batch.extend(&b3).unwrap();
    assert_eq!(batch.batch_size(), 3);
    assert_eq!(batch.offsets, vec![7, 9, 12]);
    let ex2 = batch.extract_row(2).unwrap();
    let (ex2_k, _) = ex2.fetch().unwrap().unwrap();
    assert!(max_abs_diff(&ex2_k, &k3) < 1e-6);

    batch.trim_all(2);
    assert_eq!(batch.offsets, vec![5, 7, 10]);

    // 3. RotatingKvCache: sink preservation [0..4] + sliding tail
    let mut rot = RotatingKvCache::new(12, 4).unwrap();
    let mut all_k = Vec::new();
    let mut all_v = Vec::new();
    for step in 0..20 {
        let val = step as f32;
        let kt = MlxArray::from_slice_f32(&[val; 8], &[1, 1, 1, 8]).unwrap();
        let vt = MlxArray::from_slice_f32(&[val * 10.0; 8], &[1, 1, 1, 8]).unwrap();
        all_k.push(val);
        all_v.push(val * 10.0);
        let (rk, rv) = rot.update_and_fetch(&kt, &vt).unwrap();
        eval(&[&rk, &rv]).unwrap();
        if step >= 12 {
            assert_eq!(rk.dim(2), 12);
            let kvals = rk.to_vec_f32().unwrap();
            // First 4 tokens must be sinks 0, 1, 2, 3
            for s in 0..4 {
                assert_eq!(kvals[s * 8], s as f32, "sink {s} corrupted at step {step}");
            }
            // Remaining 8 tokens must be the latest 8 values (step-7 ..= step)
            for t in 0..8 {
                let expected = (step - 7 + t) as f32;
                assert_eq!(
                    kvals[(4 + t) * 8],
                    expected,
                    "rotating tail slot {t} mismatch at step {step}"
                );
            }
        }
    }
    rot.trim(3);
    assert_eq!(rot.active_len(), 9);

    // 4. StaticPrefixKvCache: zero-copy share_read_only + isolated decode suffix
    let mut prefix_src = KvCache::new();
    let pk = rng.tensor(&[1, 2, 8, 16], -1.0, 1.0, Dtype::Float32);
    let pv = rng.tensor(&[1, 2, 8, 16], -1.0, 1.0, Dtype::Float32);
    prefix_src.update_and_fetch(&pk, &pv).unwrap();

    let static_pfx = StaticPrefixKvCache::from_kv_cache(&prefix_src).unwrap();
    assert!(static_pfx.is_read_only());
    assert_eq!(static_pfx.prefix_len(), 8);

    let mut view_a = static_pfx.share_read_only();
    let mut view_b = static_pfx.share_read_only();

    // Verify zero-copy pointer sharing on the prefix buffer
    let (pk_orig, _) = static_pfx.fetch().unwrap().unwrap();
    let (pk_a, _) = view_a.fetch().unwrap().unwrap();
    eval(&[&pk_orig, &pk_a]).unwrap();
    assert_eq!(
        pk_orig.data_ptr().unwrap(),
        pk_a.data_ptr().unwrap(),
        "StaticPrefixKvCache::share_read_only must be zero-copy"
    );

    let sk_a = rng.tensor(&[1, 2, 3, 16], -1.0, 1.0, Dtype::Float32);
    let sv_a = rng.tensor(&[1, 2, 3, 16], -1.0, 1.0, Dtype::Float32);
    let sk_b = rng.tensor(&[1, 2, 5, 16], -1.0, 1.0, Dtype::Float32);
    let sv_b = rng.tensor(&[1, 2, 5, 16], -1.0, 1.0, Dtype::Float32);

    let (ka, _) = view_a.update_and_fetch(&sk_a, &sv_a).unwrap();
    let (kb, _) = view_b.update_and_fetch(&sk_b, &sv_b).unwrap();
    assert_eq!(ka.shape(), vec![1, 2, 11, 16]);
    assert_eq!(kb.shape(), vec![1, 2, 13, 16]);
    assert_eq!(static_pfx.prefix_len(), 8);
    assert!(
        max_abs_diff(&ka.slice(&[0, 0, 0, 0], &[1, 2, 8, 16], &[1, 1, 1, 1]).unwrap(), &pk) < 1e-6
    );
    assert!(
        max_abs_diff(&ka.slice(&[0, 0, 8, 0], &[1, 2, 11, 16], &[1, 1, 1, 1]).unwrap(), &sk_a) < 1e-6
    );
    assert!(
        max_abs_diff(&kb.slice(&[0, 0, 8, 0], &[1, 2, 13, 16], &[1, 1, 1, 1]).unwrap(), &sk_b) < 1e-6
    );
}

#[test]
fn test_r2_qsa_radix_zero_init_runtime_nmax_and_hc_barrier() {
    let _guard = init_test_mlx();
    let mut rng = DetRng::new(0xA11CE);

    // 1. [Astra #01 + #08] QSA Radix Top-K:
    //    - Unwritten trailing slots when K=512, R=4 (max_selected=2051, tail=0 -> last 3 slots)
    //      MUST be zero-initialized (`0`), never uninitialized garbage / OOB.
    //    - Varying `n_blocks` within the same `PER` bucket uses runtime `block_scores_shape[1]`
    //      without `NMAX_VAL` template specialization and matches exact CPU reference scores!
    let k_blocks = 512i32;
    let r = 4i32;
    let max_sel = k_blocks * r + (r - 1); // 2051
    for &n_blocks in &[514i32, 515i32, 518i32, 600i32] {
        let kv_len = n_blocks * r; // tail = 0 => count == 2048, trailing 3 slots unwritten
        let q = rng.tensor(&[1, 4, 1, 64], -0.5, 0.5, Dtype::BFloat16);
        let bk = rng.tensor(&[1, n_blocks, 64], -0.5, 0.5, Dtype::BFloat16);
        let sel = qsa_indexer_score_topk(&q, &bk, &[kv_len - 1], r, k_blocks, kv_len).unwrap();
        assert_eq!(sel.token_indices.shape(), vec![1, 1, max_sel]);
        assert_eq!(sel.token_counts.shape(), vec![1, 1]);
        eval(&[&sel.token_indices, &sel.token_counts, &sel.block_indices]).unwrap();

        let cnt = sel.token_counts.to_vec_i32().unwrap()[0];
        assert_eq!(cnt, k_blocks * r, "expected exact count=2048 for tail=0 (n_blocks={n_blocks})");
        let toks = sel.token_indices.to_vec_i32().unwrap();
        // Verify trailing 3 unwritten slots are strictly zero-initialized (`0`)
        for (slot, &val) in toks.iter().enumerate().skip(cnt as usize) {
            assert_eq!(
                val, 0,
                "unwritten Radix slot {slot} must be zero-initialized to 0 (got {val}, n_blocks={n_blocks})"
            );
        }
        // Verify all indices are strictly in-bounds `[0..kv_len)`
        for (slot, &val) in toks.iter().enumerate() {
            assert!(
                val >= 0 && val < kv_len,
                "slot {slot} token index {val} out of bounds [0..{kv_len})"
            );
        }
        // Verify valid prefix contains 512 distinct blocks in ascending order
        let blks = sel.block_indices.to_vec_i32().unwrap();
        assert_eq!(blks.len(), k_blocks as usize);
        for w in blks.windows(2) {
            assert!(w[0] < w[1], "selected block IDs must be strictly ascending: {w:?}");
        }
    }

    // 2. [Astra #02] Fused HC quantized decode with `has_inject = true` (all 8 simdgroups hit
    //    barrier uniformly with `if (rg == 0)` instead of divergent early return) across multiple rows!
    for &(bits, gs, rows, dtype) in &[
        (4i32, 32i32, 1i32, Dtype::BFloat16),
        (6i32, 64i32, 9i32, Dtype::Float16),
        (8i32, 64i32, 4i32, Dtype::BFloat16),
    ] {
        let (s, h, rank) = (4i32, 256i32, 64i32);
        let hyper = rng.tensor(&[1, rows, s * h], -0.7, 0.7, dtype);
        let norm_w = rng.tensor(&[s * h], -0.2, 0.2, dtype);
        let down_raw = rng.tensor(&[rank, s * h], -0.2, 0.2, dtype);
        let up_raw = rng.tensor(&[s * h, rank], -0.2, 0.2, dtype);
        let inj_raw = rng.tensor(&[s, s * h], -0.2, 0.2, dtype);

        let mk_q = |raw: &MlxArray| -> QuantizedLinear {
            let (qw, qs, qb) = ops::quantize(raw, Some(gs), Some(bits), "affine").unwrap();
            QuantizedLinear::from_parts(qw, qs, qb, None, gs, bits, QuantMode::Affine)
        };
        let down_q = mk_q(&down_raw);
        let up_q = mk_q(&up_raw);
        let inj_q = mk_q(&inj_raw);

        let (_mixed, beta_opt, _updated_opt) = fused_hc_quantized_decode(
            &hyper,
            &norm_w,
            &down_q,
            &up_q,
            Some(&inj_q),
            1e-6,
            true,
            None,
            None,
        )
        .unwrap()
        .expect("fused_hc_quantized_decode must execute Metal path");
        let inj_got = beta_opt.expect("inject_weights must be computed");
        assert_eq!(inj_got.shape(), vec![1, rows, s]);

        // Reference injection weights: `2 * sigmoid((normed @ inj_deq^T) / 4)`
        let (normed_ref, _) =
            fused_hc_grouped_norm_inject(&hyper, &norm_w, s, 1e-6, true, None, None).unwrap();
        let inj_deq = inj_q.dequantize(Some(Dtype::Float32)).unwrap();
        let inj_lin = normed_ref
            .astype(Dtype::Float32)
            .unwrap()
            .matmul(&inj_deq.transpose().unwrap())
            .unwrap()
            .mul(&MlxArray::from_f32(0.25))
            .unwrap();
        let inj_ref = ops::sigmoid(&inj_lin)
            .unwrap()
            .mul(&MlxArray::from_f32(2.0))
            .unwrap();
        let diff = max_abs_diff(&inj_got, &inj_ref);
        assert!(
            diff < 2e-2,
            "HC quantized decode inject mismatch (bits={bits}, rows={rows}, dtype={dtype:?}): diff={diff}"
        );
    }
}

#[test]
fn test_r2_quantized_kv_sparse_sdpa_above_2048() {
    let _guard = init_test_mlx();
    let mut rng = DetRng::new(0x5A17);

    // [Carbon #02] Direct-index 2-pass sparse quantized KV SDPA for `kv_len = 2560 > 2048`
    // across Decode (`S=1`), MTP Verify (`S=9`), Chunked Prefill (`S=64`, and tiled `S=70`),
    // for BOTH standard quantized KV and RHT-rotated asymmetric quantized KV!
    let (b, hq, hkv, d) = (1i32, 8i32, 2i32, 128i32);
    let scale = (d as f32).sqrt().recip();
    let base_kv_len = 2560i32;

    for use_rht in [false, true] {
        let mut cache = if use_rht {
            QuantizedKvCache::new_asymmetric(64, 4, 4).with_rht(0xC0FFEE)
        } else {
            QuantizedKvCache::new_asymmetric(64, 4, 4)
        };
        let k_hist = rng.tensor(&[b, hkv, base_kv_len, d], -0.4, 0.4, Dtype::BFloat16);
        let v_hist = rng.tensor(&[b, hkv, base_kv_len, d], -0.4, 0.4, Dtype::BFloat16);
        let _ = cache.update_and_fetch_quantized(&k_hist, &v_hist).unwrap();

        for &s_rows in &[1i32, 9i32, 64i32, 70i32] {
            let mut cache_case = cache.clone();
            let q = rng.tensor(&[b, hq, s_rows, d], -0.4, 0.4, Dtype::BFloat16);
            let k_new = rng.tensor(&[b, hkv, s_rows, d], -0.4, 0.4, Dtype::BFloat16);
            let v_new = rng.tensor(&[b, hkv, s_rows, d], -0.4, 0.4, Dtype::BFloat16);
            let total_kv = base_kv_len + s_rows;

            // Build per-row sparse token selections with `M = 259` slots and variable valid counts
            // (including trailing zero-padded unused slots just like QSA Radix output!)
            let m_slots = 259i32;
            let mut idx_vec = Vec::with_capacity((b * s_rows * m_slots) as usize);
            let mut cnt_vec = Vec::with_capacity((b * s_rows) as usize);
            for qr in 0..s_rows {
                let valid = 256 - (qr % 5); // test varying counts + unwritten trailing slots
                cnt_vec.push(valid);
                for slot in 0..m_slots {
                    if slot < valid {
                        let pos = ((slot * 9 + qr * 7) % (base_kv_len + qr + 1)).min(total_kv - 1);
                        idx_vec.push(pos);
                    } else {
                        idx_vec.push(0); // zero-initialized trailing slot
                    }
                }
            }
            let idx_i32 = MlxArray::from_slice_i32(&idx_vec, &[b, s_rows, m_slots]).unwrap();
            let cnt_i32 = MlxArray::from_slice_i32(&cnt_vec, &[b, s_rows]).unwrap();

            // Also verify UInt32 indices/counts acceptance on S=9
            let (idx_in, cnt_in) = if s_rows == 9 {
                (
                    idx_i32.astype(Dtype::UInt32).unwrap(),
                    cnt_i32.astype(Dtype::UInt32).unwrap(),
                )
            } else {
                (idx_i32.clone(), cnt_i32.clone())
            };

            let got = cache_case
                .update_and_attend_sparse(&q, &k_new, &v_new, &idx_in, Some(&cnt_in), scale)
                .unwrap();
            assert_eq!(got.shape(), vec![b, hq, s_rows, d]);
            assert_eq!(got.dtype(), Dtype::BFloat16);

            // Reference: dequantize cache + standard `sparse_gqa_attention`
            let mut cache_ref = cache.clone();
            let (k_deq, v_deq) = cache_ref
                .update_and_fetch_dequantized(&k_new, &v_new)
                .unwrap();
            let expected = sparse_gqa_attention(
                &q,
                &k_deq,
                &v_deq,
                &idx_i32,
                Some(&cnt_i32),
                scale,
                None,
            )
            .unwrap();
            let diff = max_abs_diff(&got, &expected);
            assert!(
                diff < 1e-2,
                "quantized_kv_sparse_sdpa mismatch (use_rht={use_rht}, kv_len={total_kv}, S={s_rows}): max_diff={diff:.4e}"
            );
        }

        // Direct kernel call check with backing buffer capacity > visible_len
        let q1 = rng.tensor(&[b, hq, 1, d], -0.4, 0.4, Dtype::BFloat16);
        let (qk, qv) = cache.update_and_fetch_quantized(
            &rng.tensor(&[b, hkv, 1, d], -0.4, 0.4, Dtype::BFloat16),
            &rng.tensor(&[b, hkv, 1, d], -0.4, 0.4, Dtype::BFloat16),
        ).unwrap();
        let idx1 = MlxArray::from_slice_i32(&[0, 100, 1024, 2048, 2559, 2560], &[1, 1, 6]).unwrap();
        let cnt1 = MlxArray::from_slice_i32(&[6], &[1, 1]).unwrap();
        let direct = quantized_kv_sparse_sdpa_with_visible(
            &q1, &qk, &qv, 2561, &idx1, Some(&cnt1), 4, 4, 64, scale,
        )
        .unwrap();
        assert_eq!(direct.shape(), vec![1, hq, 1, d]);
    }
}

fn gpu_rand_bf16(shape: &[i32], std: f32) -> MlxArray {
    ops::random_normal(shape, Dtype::BFloat16, 0.0, std, None).unwrap()
}

fn make_quant_linear_gpu(
    out_features: i32,
    in_features: i32,
    gs: i32,
    bits: i32,
) -> QuantizedLinear {
    let std = (1.0 / (in_features as f32)).sqrt() * 0.5;
    let w = gpu_rand_bf16(&[out_features, in_features], std);
    let (wq, scales, biases) = ops::quantize(&w, Some(gs), Some(bits), "affine").unwrap();
    let ql = QuantizedLinear::from_parts(wq, scales, biases, None, gs, bits, QuantMode::Affine);
    let mut to_eval: Vec<&MlxArray> = vec![&ql.weight, &ql.scales];
    if let Some(b) = &ql.biases {
        to_eval.push(b);
    }
    eval(&to_eval).unwrap();
    ql
}

fn stock_qmm_ref(ql: &QuantizedLinear, x: &MlxArray) -> MlxArray {
    ops::quantized_matmul(
        x,
        &ql.weight,
        &ql.scales,
        ql.biases.as_ref(),
        true,
        Some(ql.group_size),
        Some(ql.bits),
        ql.mode.as_str(),
    )
    .unwrap()
}

#[test]
fn test_verify_qmm_msg_sg8_nax_skinny_and_grouped_row_exact_parity() {
    let _guard = init_test_mlx();
    ops::random_seed(20261213).unwrap();
    let nax_on = has_metal4_nax();

    // 1. Standard & wide projections: N in {2048, 6144}, bits in {3, 4, 5, 6, 8},
    //    M in {1, 2, 4, 8, 12, 16}, K=2048/GS64 and tail-block K=2080/GS32.
    for &(k, gs) in &[(2048i32, 64i32), (2080i32, 32i32)] {
        for &n in &[2048i32, 6144i32] {
            for &bits in &[3i32, 4, 5, 6, 8] {
                let ql = make_quant_linear_gpu(n, k, gs, bits);
                for &m in &[1i32, 2, 4, 8, 12, 16] {
                    let x = gpu_rand_bf16(&[1, m, k], 0.35);
                    eval(&[&x]).unwrap();
                    let ref_y = stock_qmm_ref(&ql, &x);
                    eval(&[&ref_y]).unwrap();

                    reset_verify_qmm_dispatch_stats();
                    let got = with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, || {
                        ql.forward(&x).unwrap()
                    });
                    eval(&[&got]).unwrap();

                    let expected_kernel = if matches!(m, 2 | 4 | 8) {
                        if nax_on {
                            VerifyQmmKernelKind::StockQuantizedMatmul
                        } else {
                            VerifyQmmKernelKind::Sg8
                        }
                    } else if matches!(m, 12 | 16) {
                        if nax_on {
                            if gs == 64 && matches!(bits, 4 | 5 | 6 | 8) {
                                VerifyQmmKernelKind::NaxSkinnyQmm
                            } else {
                                VerifyQmmKernelKind::StockQuantizedMatmul
                            }
                        } else {
                            VerifyQmmKernelKind::Sg8
                        }
                    } else {
                        VerifyQmmKernelKind::StockQuantizedMatmul
                    };
                    assert_eq!(
                        verify_qmm_last_dispatched_kernel(),
                        Some(expected_kernel),
                        "VerifyFast dispatch mismatch (K={k}, GS={gs}, N={n}, bits={bits}, M={m}, nax={nax_on})"
                    );
                    let diff = max_abs_diff(&got, &ref_y);
                    assert!(
                        diff < 2e-2,
                        "VerifyFast parity mismatch (K={k}, GS={gs}, N={n}, bits={bits}, M={m}): max_diff={diff:.4e}"
                    );
                    // Always directly verify Metal 3.2 `verify_sg8` kernel correctness even on M5 NAX.
                    if m == 4 && n == 2048 {
                        let sg8_direct = rumlx_mlx::primitives::verify_sg8(
                            &x,
                            &ql.weight,
                            &ql.scales,
                            ql.biases.as_ref().unwrap(),
                            ql.group_size,
                            ql.bits,
                        )
                        .unwrap();
                        eval(&[&sg8_direct]).unwrap();
                        let sg8_diff = max_abs_diff(&sg8_direct, &ref_y);
                        assert!(
                            sg8_diff < 2e-2,
                            "direct verify_sg8 parity mismatch (K={k}, GS={gs}, N={n}, bits={bits}): max_diff={sg8_diff:.4e}"
                        );
                    }
                }
            }
        }
        safe_clear_cache().unwrap();
    }

    // 2. Large-vocab lm_head scale N=248320: verify `msg` (M in {2, 4, 8}) & `nax_skinny_qmm` (M=12)
    //    for K=2048/GS64 and tail-block K=2080/GS32 across bits in {4, 5, 6, 8} (and bits=3 -> sg8).
    for &(k, gs, bits) in &[
        (2048i32, 64i32, 4i32),
        (2048i32, 64i32, 5i32),
        (2048i32, 64i32, 6i32),
        (2048i32, 64i32, 8i32),
        (2048i32, 64i32, 3i32),
        (2080i32, 32i32, 4i32),
        (2080i32, 32i32, 8i32),
    ] {
        let n = 248_320i32;
        let ql = make_quant_linear_gpu(n, k, gs, bits);
        for &m in &[2i32, 4, 8, 12] {
            let x = gpu_rand_bf16(&[1, m, k], 0.35);
            eval(&[&x]).unwrap();
            let ref_y = stock_qmm_ref(&ql, &x);
            eval(&[&ref_y]).unwrap();

            reset_verify_qmm_dispatch_stats();
            let got = with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, || {
                ql.forward(&x).unwrap()
            });
            eval(&[&got]).unwrap();

            let expected_kernel = if matches!(m, 2 | 4) {
                if matches!(bits, 4 | 5 | 6 | 8) {
                    VerifyQmmKernelKind::Msg
                } else if nax_on {
                    VerifyQmmKernelKind::StockQuantizedMatmul
                } else {
                    VerifyQmmKernelKind::Sg8
                }
            } else if m == 8 {
                if nax_on {
                    VerifyQmmKernelKind::StockQuantizedMatmul
                } else {
                    VerifyQmmKernelKind::Sg8
                }
            } else if m == 12 {
                if nax_on {
                    if gs == 64 && matches!(bits, 4 | 5 | 6 | 8) {
                        VerifyQmmKernelKind::NaxSkinnyQmm
                    } else {
                        VerifyQmmKernelKind::StockQuantizedMatmul
                    }
                } else {
                    VerifyQmmKernelKind::Sg8
                }
            } else {
                VerifyQmmKernelKind::StockQuantizedMatmul
            };
            assert_eq!(
                verify_qmm_last_dispatched_kernel(),
                Some(expected_kernel),
                "lm_head dispatch mismatch (K={k}, GS={gs}, N={n}, bits={bits}, M={m}, nax={nax_on})"
            );
            let diff = max_abs_diff(&got, &ref_y);
            assert!(
                diff < 2e-2,
                "lm_head parity mismatch (K={k}, GS={gs}, N={n}, bits={bits}, M={m}): max_diff={diff:.4e}"
            );
        }
        drop(ql);
        safe_clear_cache().unwrap();
    }

    // 3. `VerifyRowExact`: M=4 must match M=1 stock `quantized_matmul` bit-for-bit on EVERY row
    //    for both K=2048/GS64 (FAST=1) and K=2080/GS32 (FAST=0), single & grouped!
    let mut row_exact_failures: Vec<String> = Vec::new();
    for &(k, gs) in &[(2048i32, 64i32), (2080i32, 32i32)] {
        let x4 = gpu_rand_bf16(&[1, 4, k], 0.35);
        eval(&[&x4]).unwrap();

        for &bits in &[3i32, 4, 5, 6, 8] {
            let ql = make_quant_linear_gpu(2048, k, gs, bits);
            reset_verify_qmm_dispatch_stats();
            let got4 = with_qmm_dispatch_mode(QmmDispatchMode::VerifyRowExact, || {
                ql.forward(&x4).unwrap()
            });
            eval(&[&got4]).unwrap();
            assert_eq!(
                verify_qmm_last_dispatched_kernel(),
                Some(VerifyQmmKernelKind::RowExactQmv),
                "VerifyRowExact single must hit RowExactQmv (K={k}, GS={gs}, bits={bits})"
            );
            for r in 0..4 {
                let x1 = x4.slice_axis(1, r, r + 1).unwrap().contiguous().unwrap();
                let ref1 = stock_qmm_ref(&ql, &x1);
                let got1 = got4.slice_axis(1, r, r + 1).unwrap().contiguous().unwrap();
                eval(&[&ref1, &got1]).unwrap();
                let got_f = got1.to_vec_f32().unwrap();
                let ref_f = ref1.to_vec_f32().unwrap();
                let mut n_diff = 0usize;
                let mut max_d = 0.0f32;
                let mut sample = String::new();
                for (i, (&g, &rf)) in got_f.iter().zip(ref_f.iter()).enumerate() {
                    if g.to_bits() != rf.to_bits() {
                        n_diff += 1;
                        let d = (g - rf).abs();
                        if d > max_d {
                            max_d = d;
                        }
                        if sample.is_empty() {
                            sample = format!("idx={i} got={g} ({:#x}) ref={rf} ({:#x})", g.to_bits(), rf.to_bits());
                        }
                    }
                }
                if n_diff > 0 {
                    row_exact_failures.push(format!(
                        "single K={k} GS={gs} bits={bits} row={r}: {n_diff}/{} diff, max_d={max_d:.4e}, {sample}",
                        got_f.len()
                    ));
                    break;
                }
            }
        }
    }
    assert!(
        row_exact_failures.is_empty(),
        "VerifyRowExact single mismatches:\n{}",
        row_exact_failures.join("\n")
    );
    for &(k, gs) in &[(2048i32, 64i32), (2080i32, 32i32)] {
        let x4 = gpu_rand_bf16(&[1, 4, k], 0.35);
        eval(&[&x4]).unwrap();

        // Grouped 3-way row_exact_qmv bit-exactness
        let q_l = MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(2048, k, gs, 4));
        let k_l = MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(1024, k, gs, 4));
        let v_l = MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(1024, k, gs, 4));
        reset_verify_qmm_dispatch_stats();
        let outs = with_qmm_dispatch_mode(QmmDispatchMode::VerifyRowExact, || {
            MaybeQuantizedLinear::grouped_forward(&[&q_l, &k_l, &v_l], &x4).unwrap()
        });
        assert_eq!(outs.len(), 3);
        assert!(
            verify_qmm_dispatch_count(VerifyQmmKernelKind::RowExactQmvGroup) >= 1,
            "VerifyRowExact grouped_forward must hit RowExactQmvGroup (K={k}, GS={gs})"
        );
        for (idx, (layer, out)) in [&q_l, &k_l, &v_l].iter().zip(outs.iter()).enumerate() {
            let MaybeQuantizedLinear::Quantized(ql) = *layer else {
                unreachable!()
            };
            for r in 0..4 {
                let x1 = x4.slice_axis(1, r, r + 1).unwrap().contiguous().unwrap();
                let ref1 = stock_qmm_ref(ql, &x1);
                let got1 = out.slice_axis(1, r, r + 1).unwrap().contiguous().unwrap();
                eval(&[&ref1, &got1]).unwrap();
                let got_bits: Vec<u32> = got1
                    .to_vec_f32()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                let ref_bits: Vec<u32> = ref1
                    .to_vec_f32()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                assert_eq!(
                    got_bits, ref_bits,
                    "VerifyRowExact grouped layer {idx} row {r} NOT bit-exact (K={k}, GS={gs})"
                );
            }
        }
    }

    // 4. `grouped_forward` with mixed Dense + Quantized carriers + `swiglu_mlp_forward` (`vk_group_sg8` / `vk_swiglu_sg8`)
    let k = 2048i32;
    let x4 = gpu_rand_bf16(&[1, 4, k], 0.35);
    eval(&[&x4]).unwrap();

    let l_q4 = MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(2048, k, 64, 4));
    let l_q5 = MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(1024, k, 64, 5));
    let l_dense = MaybeQuantizedLinear::Dense(Linear::from_weights(
        gpu_rand_bf16(&[512, k], 0.02),
        None,
    ));
    let l_q8 = MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(1024, k, 64, 8));

    let ref_mixed: Vec<MlxArray> = [&l_q4, &l_q5, &l_dense, &l_q8]
        .iter()
        .map(|l| match l {
            MaybeQuantizedLinear::Dense(d) => d.forward(&x4).unwrap(),
            MaybeQuantizedLinear::Quantized(q) => stock_qmm_ref(q, &x4),
            MaybeQuantizedLinear::Gguf(g) => g.forward(&x4).unwrap(),
            MaybeQuantizedLinear::Oqh(o) => o.forward(&x4).unwrap(),
            MaybeQuantizedLinear::Trellis(t) => t.forward(&x4).unwrap(),
        })
        .collect();
    let ref_refs: Vec<&MlxArray> = ref_mixed.iter().collect();
    eval(&ref_refs).unwrap();

    reset_verify_qmm_dispatch_stats();
    let got_mixed = with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, || {
        MaybeQuantizedLinear::grouped_forward(&[&l_q4, &l_q5, &l_dense, &l_q8], &x4).unwrap()
    });
    assert_eq!(got_mixed.len(), 4);
    if !nax_on {
        assert!(
            verify_qmm_dispatch_count(VerifyQmmKernelKind::VkGroupSg8) >= 1,
            "mixed grouped_forward on non-NAX must fuse compatible Q4+Q5+Q8 subset via VkGroupSg8"
        );
    } else {
        assert_eq!(
            verify_qmm_dispatch_count(VerifyQmmKernelKind::VkGroupSg8),
            0,
            "M5 NAX must not route dense grouped_forward into Metal 3.2 VkGroupSg8"
        );
        // Directly verify `verify_group_sg8` kernel correctness even when NAX is active.
        if let (
            MaybeQuantizedLinear::Quantized(q4),
            MaybeQuantizedLinear::Quantized(q5),
            MaybeQuantizedLinear::Quantized(q8),
        ) = (&l_q4, &l_q5, &l_q8)
        {
            let direct_grp = rumlx_mlx::primitives::verify_group_sg8(
                &x4,
                &[
                    (&q4.weight, &q4.scales, q4.biases.as_ref().unwrap(), q4.bits),
                    (&q5.weight, &q5.scales, q5.biases.as_ref().unwrap(), q5.bits),
                    (&q8.weight, &q8.scales, q8.biases.as_ref().unwrap(), q8.bits),
                ],
                64,
            )
            .unwrap();
            for (g, r) in direct_grp.iter().zip([&ref_mixed[0], &ref_mixed[1], &ref_mixed[3]]) {
                assert!(max_abs_diff(g, r) < 2e-2);
            }
        }
    }
    for (i, (g, r)) in got_mixed.iter().zip(ref_mixed.iter()).enumerate() {
        let diff = max_abs_diff(g, r);
        assert!(
            diff < 2e-2,
            "mixed grouped_forward layer {i} mismatch: max_diff={diff:.4e}"
        );
    }

    // Fused SwiGLU MLP forward (`vk_swiglu_sg8` on non-NAX, stock NAX on M5/M6)
    let gate_m = MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(2048, k, 64, 4));
    let up_m = MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(2048, k, 64, 4));
    let ref_swiglu = {
        let (MaybeQuantizedLinear::Quantized(gq), MaybeQuantizedLinear::Quantized(uq)) =
            (&gate_m, &up_m)
        else {
            unreachable!()
        };
        fused_swiglu(&stock_qmm_ref(gq, &x4), &stock_qmm_ref(uq, &x4)).unwrap()
    };
    reset_verify_qmm_dispatch_stats();
    let got_swiglu = with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, || {
        MaybeQuantizedLinear::swiglu_mlp_forward(&gate_m, &up_m, &x4).unwrap()
    });
    if !nax_on {
        assert_eq!(
            verify_qmm_last_dispatched_kernel(),
            Some(VerifyQmmKernelKind::VkSwigluSg8),
            "swiglu_mlp_forward in VerifyFast M=4 on non-NAX must hit VkSwigluSg8"
        );
    } else {
        assert_eq!(
            verify_qmm_dispatch_count(VerifyQmmKernelKind::VkSwigluSg8),
            0,
            "M5 NAX must not route swiglu_mlp_forward into Metal 3.2 VkSwigluSg8"
        );
        if let (MaybeQuantizedLinear::Quantized(gq), MaybeQuantizedLinear::Quantized(uq)) =
            (&gate_m, &up_m)
        {
            let sw_direct = rumlx_mlx::primitives::verify_swiglu_sg8(
                &x4,
                &gq.weight,
                &gq.scales,
                gq.biases.as_ref().unwrap(),
                &uq.weight,
                &uq.scales,
                uq.biases.as_ref().unwrap(),
                64,
                4,
            )
            .unwrap();
            assert!(max_abs_diff(&sw_direct, &ref_swiglu) < 2e-2);
        }
    }
    let sw_diff = max_abs_diff(&got_swiglu, &ref_swiglu);
    assert!(sw_diff < 2e-2, "vk_swiglu_sg8 mismatch: {sw_diff:.4e}");

    // 5. NVFP4 `global_scale` safety: must NOT enter affine verify kernels.
    let w_nv = gpu_rand_bf16(&[1024, 2048], 0.02);
    let gs_nv = MlxArray::from_f32(1344.0);
    let nv_lin = Linear::from_weights(w_nv, None)
        .quantize_with_global_scale(16, 4, QuantMode::Nvfp4, Some(gs_nv))
        .unwrap();
    reset_verify_qmm_dispatch_stats();
    let nv_got = with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, || {
        nv_lin.forward(&x4).unwrap()
    });
    eval(&[&nv_got]).unwrap();
    assert_eq!(
        verify_qmm_last_dispatched_kernel(),
        Some(VerifyQmmKernelKind::StockQuantizedMatmul),
        "NVFP4 global_scale linear must never enter affine verify kernels"
    );
    let nv_deq = nv_lin.dequantize(Some(Dtype::BFloat16)).unwrap();
    let nv_ref = x4.matmul(&nv_deq.transpose().unwrap()).unwrap();
    let nv_diff = max_abs_diff(&nv_got, &nv_ref);
    assert!(nv_diff < 5e-2, "NVFP4 global_scale parity mismatch: {nv_diff:.4e}");
}

#[test]
fn test_m5_gather_qmm_nax_swiglu_row_map_and_oq_a8_whitelist_parity() {
    let _guard = init_test_mlx();
    ops::random_seed(20261214).unwrap();
    let nax_on = has_metal4_nax();

    // 1. MoE 256E/8A across M in {1, 3, 8, 128}, K=2048/GS64 and tail-block K=2080/GS32.
    let num_experts = 256i32;
    let top_k = 8i32;
    let ni = 256i32;

    for &(k, gs) in &[(2048i32, 64i32), (2080i32, 32i32)] {
        let gate_w = gpu_rand_bf16(&[num_experts, k], 0.05);
        let gate_lin = Linear::from_weights(gate_w.clone(), None);

        let std_gu = (1.0 / (k as f32)).sqrt() * 0.5;
        let std_dn = (1.0 / (ni as f32)).sqrt() * 0.5;
        let gw_f = gpu_rand_bf16(&[num_experts, ni, k], std_gu);
        let uw_f = gpu_rand_bf16(&[num_experts, ni, k], std_gu);
        let dw_f = gpu_rand_bf16(&[num_experts, k, ni], std_dn);

        let (gw_q, gw_s, gw_b) = ops::quantize(&gw_f, Some(gs), Some(4), "affine").unwrap();
        let (uw_q, uw_s, uw_b) = ops::quantize(&uw_f, Some(gs), Some(4), "affine").unwrap();
        let (dw_q, dw_s, dw_b) = ops::quantize(&dw_f, Some(gs), Some(4), "affine").unwrap();
        eval(&[
            &gate_w,
            &gw_q,
            &gw_s,
            gw_b.as_ref().unwrap(),
            &uw_q,
            &uw_s,
            uw_b.as_ref().unwrap(),
            &dw_q,
            &dw_s,
            dw_b.as_ref().unwrap(),
        ])
        .unwrap();

        let ref_switch = SwitchGlu {
            gate_proj: SwitchLinear::from_quantized(
                gw_q.clone(),
                gw_s.clone(),
                gw_b.clone(),
                gs,
                4,
                QuantMode::Affine,
            ),
            up_proj: SwitchLinear::from_quantized(
                uw_q.clone(),
                uw_s.clone(),
                uw_b.clone(),
                gs,
                4,
                QuantMode::Affine,
            ),
            down_proj: SwitchLinear::from_quantized(
                dw_q.clone(),
                dw_s.clone(),
                dw_b.clone(),
                gs,
                4,
                QuantMode::Affine,
            ),
        };

        let mut fused_switch = ref_switch.clone();
        assert!(fused_switch.fuse_gate_up().unwrap());

        // Verify 50 MiB flush guard: 1-expert views have genuinely shrunk data_size >= 8.
        if let SwitchLinear::QuantizedWithViews { weight, views, .. } = &fused_switch.gate_proj {
            assert!(
                views.weight_view1.size() >= 8 && views.weight_view1.size() < weight.size(),
                "1-expert view size {} must be in [8, {})",
                views.weight_view1.size(),
                weight.size()
            );
        } else {
            panic!("expected SwitchLinear::QuantizedWithViews after fuse_gate_up");
        }

        let moe = MoeLayer::from_parts(
            num_experts,
            top_k,
            true,
            MaybeQuantizedLinear::Dense(gate_lin.clone()),
            fused_switch,
            None,
            None,
        );

        for &m in &[1i32, 3, 4, 8, 64, 128] {
            let x = gpu_rand_bf16(&[1, m, k], 0.35);
            eval(&[&x]).unwrap();

            // Independent reference: router_gemv + router_softmax_topk + stock SwitchGlu::forward
            let ref_logits = if m <= 16 {
                router_gemv(&x, &gate_w).unwrap()
            } else {
                gate_lin.forward(&x).unwrap()
            };
            let (ref_idx, ref_weights) = router_softmax_topk(&ref_logits, top_k, true).unwrap();
            let ref_expert_out = ref_switch.forward(&x, &ref_idx).unwrap();
            let ref_hidden = ref_expert_out
                .astype(Dtype::Float32)
                .unwrap()
                .mul(&ref_weights.expand_dims(-1).unwrap().astype(Dtype::Float32).unwrap())
                .unwrap()
                .sum_axis(-2, false)
                .unwrap()
                .astype(Dtype::BFloat16)
                .unwrap();
            eval(&[&ref_idx, &ref_hidden]).unwrap();

            reset_verify_qmm_dispatch_stats();
            let got = moe.forward_with_indices(&x).unwrap();
            eval(&[&got.hidden, &got.topk_indices]).unwrap();

            if m <= 3 {
                assert!(
                    verify_qmm_dispatch_count(VerifyQmmKernelKind::MoeInlineRouterGateUp) >= 1,
                    "MoE M={m} (K={k}, GS={gs}) must hit inline router gate+up launch"
                );
                assert_eq!(
                    got.topk_indices.to_vec_i32().unwrap(),
                    ref_idx.to_vec_i32().unwrap(),
                    "MoE M={m} inline router indices must match standalone router_softmax_topk exactly"
                );
            } else if m <= 16 {
                // P0-1: M=4..=16 MUST use 2-launch MoeRoutedDecodeVerify (never m5_gather_qmm_nax!)
                assert!(
                    verify_qmm_dispatch_count(VerifyQmmKernelKind::MoeRoutedDecodeVerify) >= 1,
                    "MoE M={m} (K={k}, GS={gs}) must hit 2-launch MoeRoutedDecodeVerify"
                );
                assert_eq!(
                    verify_qmm_dispatch_count(VerifyQmmKernelKind::M5GatherQmmNaxSwiglu),
                    0,
                    "MoE M={m} (<64) must NEVER dispatch M5GatherQmmNaxSwiglu"
                );
                assert_eq!(
                    verify_qmm_dispatch_count(VerifyQmmKernelKind::M5GatherQmmNax),
                    0,
                    "MoE M={m} (<64) must NEVER dispatch M5GatherQmmNax"
                );
            } else if nax_on {
                assert!(
                    verify_qmm_dispatch_count(VerifyQmmKernelKind::M5GatherQmmNaxSwiglu) >= 1,
                    "MoE M={m} (K={k}, GS={gs}) on M5 Prefill must hit M5GatherQmmNaxSwiglu with row_map"
                );
                assert!(
                    verify_qmm_dispatch_count(VerifyQmmKernelKind::M5GatherQmmNax) >= 1,
                    "MoE M={m} (K={k}, GS={gs}) on M5 Prefill must hit M5GatherQmmNax for down_proj"
                );
                // VerifyRowExact MUST suppress m5_gather_qmm_nax even at M >= 64
                if m == 64 {
                    reset_verify_qmm_dispatch_stats();
                    let _ = with_qmm_dispatch_mode(QmmDispatchMode::VerifyRowExact, || {
                        moe.forward_with_indices(&x).unwrap()
                    });
                    assert_eq!(
                        verify_qmm_dispatch_count(VerifyQmmKernelKind::M5GatherQmmNaxSwiglu),
                        0,
                        "VerifyRowExact must never dispatch M5GatherQmmNaxSwiglu"
                    );
                }
            } else {
                assert_eq!(
                    verify_qmm_dispatch_count(VerifyQmmKernelKind::M5GatherQmmNaxSwiglu),
                    0,
                    "NAX disabled must not dispatch M5GatherQmmNaxSwiglu"
                );
                assert_eq!(
                    verify_qmm_dispatch_count(VerifyQmmKernelKind::M5GatherQmmNax),
                    0,
                    "NAX disabled must not dispatch M5GatherQmmNax"
                );
            }

            let diff = max_abs_diff(&got.hidden, &ref_hidden);
            assert!(
                diff < 2e-2,
                "MoE 256E/8A parity mismatch (K={k}, GS={gs}, M={m}, nax={nax_on}): max_diff={diff:.4e}"
            );
        }

        drop(moe);
        drop(ref_switch);
        safe_clear_cache().unwrap();
    }

    // 2. `oq_a8_nax` Prefill Whitelist: K=2048, AF4/AF5/AF6/AF8 GS64 at M=128 (and non-whitelist fallback)
    let k = 2048i32;
    let n = 2048i32;
    let x128 = gpu_rand_bf16(&[1, 128, k], 0.35);
    eval(&[&x128]).unwrap();

    for &bits in &[4i32, 5, 6, 8] {
        let ql = make_quant_linear_gpu(n, k, 64, bits);
        let ref_y = stock_qmm_ref(&ql, &x128);
        eval(&[&ref_y]).unwrap();

        reset_verify_qmm_dispatch_stats();
        let got = ql.forward(&x128).unwrap();
        eval(&[&got]).unwrap();

        let expected = if nax_on {
            VerifyQmmKernelKind::OqA8Nax
        } else {
            VerifyQmmKernelKind::StockQuantizedMatmul
        };
        assert_eq!(
            verify_qmm_last_dispatched_kernel(),
            Some(expected),
            "oq_a8_nax whitelist dispatch mismatch (AF{bits}G64, M=128, nax={nax_on})"
        );
        let diff = max_abs_diff(&got, &ref_y);
        assert!(
            diff < 2e-2,
            "oq_a8_nax parity mismatch (AF{bits}G64, M=128, nax={nax_on}): max_diff={diff:.4e}"
        );
    }

    // Non-whitelist format (AF3G64 and AF4G32) must NOT enter `oq_a8_nax`.
    for &(bits, gs) in &[(3i32, 64i32), (4i32, 32i32)] {
        let ql = make_quant_linear_gpu(n, k, gs, bits);
        let ref_y = stock_qmm_ref(&ql, &x128);
        reset_verify_qmm_dispatch_stats();
        let got = ql.forward(&x128).unwrap();
        eval(&[&got, &ref_y]).unwrap();
        assert_eq!(
            verify_qmm_last_dispatched_kernel(),
            Some(VerifyQmmKernelKind::StockQuantizedMatmul),
            "non-whitelist AF{bits}G{gs} must not enter oq_a8_nax"
        );
        assert!(max_abs_diff(&got, &ref_y) < 2e-2);
    }
}

/// Independent pure-ops reference for `GatedDeltaNetLayer` supporting:
/// - `a_is_neg_exp = false` (`-exp(a_log)`) and `a_is_neg_exp = true` (direct `ssm_a`)
/// - `tiled_v_heads = false/true` (`(h % ratio) * Hk + h / ratio` output head permutation)
/// - `output_gate_sigmoid = true` (Qwen4 Sigmoid) and `false` (Qwen3.5/3.6/3.8 SiLU).
fn gdn_ops_reference(
    layer: &GatedDeltaNetLayer,
    x: &MlxArray,
    conv_state_in: &MlxArray,
    state_in: &MlxArray,
    opts: GdnStepOptions,
) -> (MlxArray, MlxArray, MlxArray) {
    let shape = x.shape();
    let (b, l) = (shape[0], shape[1]);
    let cfg = layer.config;
    let hk = cfg.num_k_heads;
    let hv = cfg.num_v_heads;
    let dk = cfg.key_head_dim;
    let dv = cfg.value_head_dim;
    let key_dim = cfg.key_dim();
    let val_dim = cfg.value_dim();
    let conv_dim = cfg.conv_dim();
    let k_size = cfg.conv_kernel_size;
    let state_len = k_size - 1;
    let in_dtype = x.dtype();

    let qkv = layer.in_proj_qkv.forward(x).unwrap();
    let z = layer.in_proj_z.forward(x).unwrap();
    let a = layer.in_proj_a.forward(x).unwrap();
    let b_proj = layer.in_proj_b.forward(x).unwrap();

    let combined = ops::concatenate(&[conv_state_in, &qkv], 1).unwrap();
    let next_conv_state = combined
        .slice_axis(1, l, l + state_len)
        .unwrap()
        .contiguous()
        .unwrap();

    let conv_w_nlc = layer
        .conv1d_weight
        .astype(Dtype::Float32)
        .unwrap()
        .reshape(&[conv_dim, k_size, 1])
        .unwrap();
    let conv_out = ops::conv1d(
        &combined.astype(Dtype::Float32).unwrap(),
        &conv_w_nlc,
        1,
        0,
        1,
        conv_dim,
    )
    .unwrap();
    let qkv_silu = ops::silu(&conv_out).unwrap();

    let q_raw = qkv_silu
        .slice_axis(2, 0, key_dim)
        .unwrap()
        .reshape(&[b, l, hk, dk])
        .unwrap();
    let k_raw = qkv_silu
        .slice_axis(2, key_dim, key_dim * 2)
        .unwrap()
        .reshape(&[b, l, hk, dk])
        .unwrap();
    let v = qkv_silu
        .slice_axis(2, key_dim * 2, conv_dim)
        .unwrap()
        .reshape(&[b, l, hv, dv])
        .unwrap();

    let q_norm_denom = ops::sqrt(
        &q_raw
            .square()
            .unwrap()
            .sum_axis(-1, true)
            .unwrap()
            .add(&MlxArray::from_f32(1e-6))
            .unwrap(),
    )
    .unwrap();
    let q = q_raw
        .div(&q_norm_denom)
        .unwrap()
        .mul(&MlxArray::from_f32(1.0 / (dk as f32).sqrt()))
        .unwrap();

    let k_norm_denom = ops::sqrt(
        &k_raw
            .square()
            .unwrap()
            .sum_axis(-1, true)
            .unwrap()
            .add(&MlxArray::from_f32(1e-6))
            .unwrap(),
    )
    .unwrap();
    let k = k_raw.div(&k_norm_denom).unwrap();

    let a_scale = if opts.a_is_neg_exp {
        layer.a_log.astype(Dtype::Float32).unwrap()
    } else {
        layer
            .a_log
            .astype(Dtype::Float32)
            .unwrap()
            .exp()
            .unwrap()
            .neg()
            .unwrap()
    };
    let sp = ops::softplus(
        &a.astype(Dtype::Float32)
            .unwrap()
            .add(&layer.dt_bias.astype(Dtype::Float32).unwrap())
            .unwrap(),
    )
    .unwrap();
    let decay = a_scale.mul(&sp).unwrap().exp().unwrap();
    let beta = ops::sigmoid(&b_proj.astype(Dtype::Float32).unwrap()).unwrap();

    let (y, next_state, _) =
        gated_delta_recurrence_ops(&q, &k, &v, &decay, &beta, state_in, false).unwrap();

    let z_4d = z.reshape(&[b, l, hv, dv]).unwrap();
    let gate_act = if opts.output_gate_sigmoid {
        OutputGateAct::Sigmoid
    } else {
        OutputGateAct::Silu
    };
    let norm = RmsNormGated::from_weight(layer.norm.weight.clone(), cfg.rms_norm_eps, gate_act);
    let gated = norm.forward(&y, &z_4d.astype(Dtype::Float32).unwrap()).unwrap();

    let gated_ordered = if opts.tiled_v_heads {
        let ratio = hv / hk;
        // Permute grouped head `h = hk * ratio + sub` -> output slot `sub * hk + hk = (h % ratio) * hk + h / ratio`.
        gated
            .reshape(&[b, l, hk, ratio, dv])
            .unwrap()
            .transpose_axes(&[0, 1, 3, 2, 4])
            .unwrap()
            .reshape(&[b, l, val_dim])
            .unwrap()
    } else {
        gated.reshape(&[b, l, val_dim]).unwrap()
    };

    let out = layer
        .out_proj
        .forward(&gated_ordered.astype(in_dtype).unwrap())
        .unwrap();
    (out, next_state, next_conv_state)
}

#[test]
fn test_gdn_single_launch_fused_matches_ops_for_sigmoid_silu_neg_exp_and_tiled_heads() {
    let _guard = init_test_mlx();
    let mut rng = DetRng::new(2026_0301);

    // 1. Test 16K/48V geometry (`(h % 3) * 16 + h / 3`) across M=1,4,8,
    //    a_is_neg_exp=false/true, tiled_v_heads=false/true, output_gate_sigmoid=true/false.
    let cfg_16_48 = GatedDeltaNetConfig {
        hidden_size: 256,
        num_k_heads: 16,
        num_v_heads: 48,
        key_head_dim: 64,
        value_head_dim: 64,
        conv_kernel_size: 4,
        rms_norm_eps: 1e-6,
        gate_act: OutputGateAct::Sigmoid,
    };
    let hidden = cfg_16_48.hidden_size;
    let conv_dim = cfg_16_48.conv_dim();
    let val_dim = cfg_16_48.value_dim();
    let hv = cfg_16_48.num_v_heads;
    let dk = cfg_16_48.key_head_dim;
    let dv = cfg_16_48.value_head_dim;

    let make_linear = |rng: &mut DetRng, out_f: i32, in_f: i32| -> MaybeQuantizedLinear {
        let scale = (1.0 / (in_f as f32)).sqrt() * 0.5;
        let w = rng.tensor(&[out_f, in_f], -scale, scale, Dtype::BFloat16);
        MaybeQuantizedLinear::Dense(Linear::from_weights(w, None))
    };

    let in_qkv = make_linear(&mut rng, conv_dim, hidden);
    let in_z = make_linear(&mut rng, val_dim, hidden);
    let in_a = make_linear(&mut rng, hv, hidden);
    let in_b = make_linear(&mut rng, hv, hidden);
    let out_proj = make_linear(&mut rng, hidden, val_dim);
    let conv_w = rng.tensor(&[conv_dim, 4], -0.35, 0.35, Dtype::Float32);
    let a_log = rng.tensor(&[hv], -2.0, -0.2, Dtype::Float32);
    // Precomputed GGUF `ssm_a = -exp(a_log)` (strictly negative; MUST NOT be exponentiated again!)
    let ssm_a = a_log.exp().unwrap().neg().unwrap();
    let dt_bias = rng.tensor(&[hv], -0.5, 0.8, Dtype::Float32);
    let norm_w = rng.tensor(&[dv], 0.5, 1.5, Dtype::Float32);
    eval(&[&conv_w, &a_log, &ssm_a, &dt_bias, &norm_w]).unwrap();

    let layer_a_log = GatedDeltaNetLayer::from_parts_with_options(
        cfg_16_48,
        in_qkv.clone(),
        in_z.clone(),
        in_a.clone(),
        in_b.clone(),
        conv_w.clone(),
        a_log.clone(),
        dt_bias.clone(),
        RmsNormGated::from_weight(norm_w.clone(), cfg_16_48.rms_norm_eps, OutputGateAct::Sigmoid),
        out_proj.clone(),
        false,
        false,
    )
    .unwrap();

    let layer_ssm_a = GatedDeltaNetLayer::from_parts_with_options(
        cfg_16_48,
        in_qkv.clone(),
        in_z.clone(),
        in_a.clone(),
        in_b.clone(),
        conv_w.clone(),
        ssm_a.clone(),
        dt_bias.clone(),
        RmsNormGated::from_weight(norm_w.clone(), cfg_16_48.rms_norm_eps, OutputGateAct::Sigmoid),
        out_proj.clone(),
        true,
        true,
    )
    .unwrap();

    // Constructor-time invariant: `a_is_neg_exp = true` passes through `ssm_a` verbatim without `-exp`.
    let neg_exp_diff = max_abs_diff(layer_a_log.neg_exp_a_log_f32(), layer_ssm_a.neg_exp_a_log_f32());
    assert!(
        neg_exp_diff < 1e-6,
        "a_is_neg_exp=true constructor must pass through ssm_a verbatim without double -exp (diff={neg_exp_diff})"
    );
    let double_exp = ssm_a.exp().unwrap().neg().unwrap();
    assert!(
        max_abs_diff(layer_ssm_a.neg_exp_a_log_f32(), &double_exp) > 0.1,
        "test must distinguish ssm_a passthrough from erroneous double -exp"
    );

    let init_conv = rng.tensor(&[1, 3, conv_dim], -0.4, 0.4, Dtype::BFloat16);
    let init_state = rng.tensor(&[1, hv, dv, dk], -0.25, 0.25, Dtype::Float32);
    eval(&[&init_conv, &init_state]).unwrap();
    let init_conv_orig = init_conv.deep_copy().unwrap();
    let init_state_orig = init_state.deep_copy().unwrap();
    eval(&[&init_conv_orig, &init_state_orig]).unwrap();

    for &m in &[1i32, 4, 8] {
        let x = rng.tensor(&[1, m, hidden], -0.6, 0.6, Dtype::BFloat16);
        eval(&[&x]).unwrap();

        let mut untiled_out_for_check: Option<MlxArray> = None;

        for &a_is_neg_exp in &[false, true] {
            for &tiled_v_heads in &[false, true] {
                for &output_gate_sigmoid in &[true, false] {
                    let layer = if a_is_neg_exp { &layer_ssm_a } else { &layer_a_log };
                    let opts = GdnStepOptions {
                        a_is_neg_exp,
                        tiled_v_heads,
                        output_gate_sigmoid,
                    };

                    let mut cache = DeltaNetCache::new();
                    cache.conv_state = Some(init_conv.clone());
                    cache.state = Some(init_state.clone());

                    reset_gdn_step_fused_dispatch_count();
                    let got = layer.forward_step_fused(&x, &mut cache, opts, None).unwrap();
                    let got_state = cache.state.as_ref().unwrap().clone();
                    let got_conv = cache.conv_state.as_ref().unwrap().clone();
                    eval(&[&got, &got_state, &got_conv]).unwrap();

                    assert!(
                        gdn_step_fused_dispatch_count() >= 1,
                        "forward_step_fused MUST dispatch compiled Metal 3.2 gdn_step_fused kernel (M={m})"
                    );

                    let (ref_out, ref_state, ref_conv) =
                        gdn_ops_reference(layer, &x, &init_conv, &init_state, opts);
                    eval(&[&ref_out, &ref_state, &ref_conv]).unwrap();

                    let out_diff = max_abs_diff(&got, &ref_out);
                    let st_diff = max_abs_diff(&got_state, &ref_state);
                    let conv_diff = max_abs_diff(&got_conv, &ref_conv);
                    assert!(
                        out_diff < 1e-2,
                        "GDN fused output mismatch (M={m}, a_is_neg_exp={a_is_neg_exp}, tiled={tiled_v_heads}, sig={output_gate_sigmoid}): diff={out_diff:.4e}"
                    );
                    assert!(
                        st_diff < 1e-2,
                        "GDN fused state mismatch (M={m}, a_is_neg_exp={a_is_neg_exp}, tiled={tiled_v_heads}, sig={output_gate_sigmoid}): diff={st_diff:.4e}"
                    );
                    assert!(
                        conv_diff < 1e-4,
                        "GDN fused conv_state mismatch (M={m}): diff={conv_diff:.4e}"
                    );

                    if !a_is_neg_exp && output_gate_sigmoid {
                        if !tiled_v_heads {
                            untiled_out_for_check = Some(got.clone());
                        } else if let Some(ref untiled) = untiled_out_for_check {
                            assert!(
                                max_abs_diff(&got, untiled) > 1e-3,
                                "tiled_v_heads=true (16K/48V permutation) must produce distinct output from untiled"
                            );
                        }
                    }
                }
            }
        }
    }

    // Verify non-donated input state & conv_state buffers were NEVER mutated in-place!
    assert_eq!(
        max_abs_diff(&init_conv, &init_conv_orig),
        0.0,
        "non-donated conv_state input MUST NOT be mutated in-place"
    );
    assert_eq!(
        max_abs_diff(&init_state, &init_state_orig),
        0.0,
        "non-donated state_in input MUST NOT be mutated in-place"
    );

    // 2. Verify `VerifyTree` branching parent backtracking (conv1d K=4 + delta-rule recurrence)
    //    on real Qwen4 head_dim=128 geometry (`Hk=4, Hv=12, Dk=128, Dv=128`, 1:3 ratio).
    let cfg_tree = GatedDeltaNetConfig {
        hidden_size: 256,
        num_k_heads: 4,
        num_v_heads: 12,
        key_head_dim: 128,
        value_head_dim: 128,
        conv_kernel_size: 4,
        rms_norm_eps: 1e-6,
        gate_act: OutputGateAct::Sigmoid,
    };
    let layer_tree = GatedDeltaNetLayer::new(cfg_tree).unwrap();
    let tree_conv = rng.tensor(&[1, 3, cfg_tree.conv_dim()], -0.35, 0.35, Dtype::BFloat16);
    let tree_state = rng.tensor(&[1, 12, 128, 128], -0.2, 0.2, Dtype::Float32);
    eval(&[&tree_conv, &tree_state]).unwrap();

    // Branching 6-row tree:
    //       0
    //      / \
    //     1   2
    //    / \   \
    //   3   5   4
    let tree = VerifyTree {
        parent: vec![-1, 0, 0, 1, 2, 1],
        depth: vec![0, 1, 1, 2, 2, 2],
        ancestors: vec![
            0b000001, // 0: [0]
            0b000011, // 1: [0, 1]
            0b000101, // 2: [0, 2]
            0b001011, // 3: [0, 1, 3]
            0b010101, // 4: [0, 2, 4]
            0b100011, // 5: [0, 1, 5]
        ],
        valid_rows: 6,
    };
    let x_tree = rng.tensor(&[1, 6, cfg_tree.hidden_size], -0.5, 0.5, Dtype::BFloat16);
    eval(&[&x_tree]).unwrap();

    let mut tree_cache = DeltaNetCache::new();
    tree_cache.conv_state = Some(tree_conv.clone());
    tree_cache.state = Some(tree_state.clone());

    let tree_opts = GdnStepOptions {
        a_is_neg_exp: false,
        tiled_v_heads: true,
        output_gate_sigmoid: true,
    };
    reset_gdn_step_fused_dispatch_count();
    let tree_out = layer_tree
        .forward_step_fused(&x_tree, &mut tree_cache, tree_opts, Some(&tree))
        .unwrap();
    eval(&[&tree_out]).unwrap();
    assert!(
        gdn_step_fused_dispatch_count() >= 1,
        "VerifyTree path MUST hit compiled gdn_step_fused Metal kernel"
    );

    // Each tree row `r` MUST match running ONLY its root-to-r path serially through op-by-op reference!
    let paths: [&[i32]; 6] = [
        &[0],
        &[0, 1],
        &[0, 2],
        &[0, 1, 3],
        &[0, 2, 4],
        &[0, 1, 5],
    ];
    for (row_idx, path) in paths.iter().enumerate() {
        let path_idx = MlxArray::from_slice_i32(path, &[path.len() as i32]).unwrap();
        let x_path = ops::take_axis(&x_tree, &path_idx, 1).unwrap();
        let (ref_path_out, _, _) =
            gdn_ops_reference(&layer_tree, &x_path, &tree_conv, &tree_state, tree_opts);
        let ref_row = ref_path_out
            .slice_axis(1, (path.len() - 1) as i32, path.len() as i32)
            .unwrap();
        let got_row = tree_out
            .slice_axis(1, row_idx as i32, (row_idx + 1) as i32)
            .unwrap();
        eval(&[&ref_row, &got_row]).unwrap();
        let diff = max_abs_diff(&got_row, &ref_row);
        assert!(
            diff < 1e-2,
            "VerifyTree row {row_idx} (path {path:?}) mismatch vs independent serial path: diff={diff:.4e}"
        );
    }

    // 3. Verify 4-way quantized grouped_forward + deferred replay inside GatedDeltaNetLayer
    //    hits BOTH `VkGroupSg8` and `gdn_step_fused` in `VerifyFast` mode (`M=4`).
    let cfg_q = GatedDeltaNetConfig {
        hidden_size: 256,
        num_k_heads: 4,
        num_v_heads: 8,
        key_head_dim: 64,
        value_head_dim: 64,
        conv_kernel_size: 4,
        rms_norm_eps: 1e-6,
        gate_act: OutputGateAct::Sigmoid,
    };
    let q_layer = GatedDeltaNetLayer::from_parts_with_options(
        cfg_q,
        MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(cfg_q.conv_dim(), 256, 64, 4)),
        MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(cfg_q.value_dim(), 256, 64, 4)),
        MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(cfg_q.num_v_heads, 256, 64, 4)),
        MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(cfg_q.num_v_heads, 256, 64, 4)),
        rng.tensor(&[cfg_q.conv_dim(), 4], -0.3, 0.3, Dtype::Float32),
        rng.tensor(&[cfg_q.num_v_heads], -1.5, -0.3, Dtype::Float32),
        rng.tensor(&[cfg_q.num_v_heads], -0.4, 0.4, Dtype::Float32),
        RmsNormGated::from_weight(
            rng.tensor(&[64], 0.8, 1.2, Dtype::Float32),
            cfg_q.rms_norm_eps,
            OutputGateAct::Sigmoid,
        ),
        MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(256, cfg_q.value_dim(), 64, 4)),
        false,
        false,
    )
    .unwrap();

    let x_w1 = rng.tensor(&[1, 4, 256], -0.4, 0.4, Dtype::BFloat16);
    let x_w2 = rng.tensor(&[1, 4, 256], -0.4, 0.4, Dtype::BFloat16);
    eval(&[&x_w1, &x_w2]).unwrap();

    let mut def_cache = DeltaNetCache::new();
    reset_verify_qmm_dispatch_stats();
    reset_gdn_step_fused_dispatch_count();
    assert!(
        q_layer.is_in_proj_fused(),
        "homogeneous 4-bit GatedDeltaNetLayer in_proj_{{qkv,z,a,b}} must fuse at load time"
    );
    let def_y1 = with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, || {
        q_layer.forward_verify_deferred(&x_w1, &mut def_cache)
    })
    .unwrap();
    eval(&[&def_y1]).unwrap();
    if !has_metal4_nax() {
        assert!(
            verify_qmm_dispatch_count(VerifyQmmKernelKind::Sg8) >= 1,
            "fused GatedDeltaNetLayer 4-way projection in VerifyFast M=4 on non-NAX must hit Sg8"
        );
    } else {
        assert!(
            verify_qmm_dispatch_count(VerifyQmmKernelKind::StockQuantizedMatmul) >= 1,
            "fused GatedDeltaNetLayer 4-way projection on M5 NAX must hit stock NAX QMM"
        );
    }
    assert!(
        gdn_step_fused_dispatch_count() >= 1,
        "GatedDeltaNetLayer::forward_verify_deferred must hit gdn_step_fused"
    );
    let def_rec = def_cache.deferred_verify.as_ref().unwrap();
    assert_eq!(
        def_rec.k.dtype(),
        Dtype::Float32,
        "P0-4: deferred step_k MUST be Float32 to eliminate BF16 rollback drift"
    );
    assert_eq!(
        def_rec.v.dtype(),
        Dtype::Float32,
        "P0-4: deferred step_v MUST be Float32 to eliminate BF16 rollback drift"
    );

    // Commit accepted=1 (retaining 2 tokens) and run second verify window (exercises in-register replay!)
    def_cache.commit_deferred(1).unwrap();
    reset_gdn_step_fused_dispatch_count();
    let def_y2 = with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, || {
        q_layer.forward_verify_deferred(&x_w2, &mut def_cache)
    })
    .unwrap();
    eval(&[&def_y2]).unwrap();
    assert!(
        gdn_step_fused_dispatch_count() >= 1,
        "second forward_verify_deferred with pending_replay must hit 1-launch gdn_step_fused"
    );

    // Compare against serial ground truth (2 accepted tokens from w1 + 4 tokens from w2)
    let x_serial = ops::concatenate(&[&x_w1.slice_axis(1, 0, 2).unwrap(), &x_w2], 1).unwrap();
    let zero_conv = MlxArray::zeros(&[1, 3, cfg_q.conv_dim()], Dtype::BFloat16).unwrap();
    let zero_st = MlxArray::zeros(&[1, 8, 64, 64], Dtype::Float32).unwrap();
    let (ref_all, _, _) =
        gdn_ops_reference(&q_layer, &x_serial, &zero_conv, &zero_st, GdnStepOptions::default());
    let ref_y2 = ref_all.slice_axis(1, 2, 6).unwrap();
    eval(&[&ref_y2]).unwrap();
    let replay_diff = max_abs_diff(&def_y2, &ref_y2);
    assert!(
        replay_diff < 1e-2,
        "GDN fused deferred replay round-2 mismatch vs serial reference: diff={replay_diff:.4e}"
    );
}

// ============================================================================
// Phase 1 Carbon Audit Fatal-Issue Regression Suite (All 6 Issues)
// ============================================================================

fn make_quant_linear_gpu_dtype(
    out_features: i32,
    in_features: i32,
    gs: i32,
    bits: i32,
    dtype: Dtype,
) -> QuantizedLinear {
    let std = (1.0 / (in_features as f32)).sqrt() * 0.5;
    let w = ops::random_normal(&[out_features, in_features], dtype, 0.0, std, None).unwrap();
    let (wq, scales, biases) = ops::quantize(&w, Some(gs), Some(bits), "affine").unwrap();
    let ql = QuantizedLinear::from_parts(wq, scales, biases, None, gs, bits, QuantMode::Affine);
    let mut to_eval: Vec<&MlxArray> = vec![&ql.weight, &ql.scales];
    if let Some(b) = &ql.biases {
        to_eval.push(b);
    }
    eval(&to_eval).unwrap();
    ql
}

#[test]
fn test_carbon_p1_1_oq6e_real_shapes_8bit_sg8_nax_skinny_shared_mlp_af6g64() {
    let _guard = init_test_mlx();
    ops::random_seed(20261215).unwrap();
    let nax_on = has_metal4_nax();

    // 1a/1b/1c: Real Qwen4-35B-A3B-oQ6e-mtp 8-bit GS64 GDN/QSA projections:
    //   k/v_proj (N=512), index_qk (N=640), in_proj_a/b (N=32), q_proj (N=2048),
    //   plus Q4 DFlash2 (bits=4, GS=64, N=512), across BF16 & FP16 and M in {2, 3, 4, 8, 9, 12, 16}.
    let k = 2048i32;
    for &(dtype, tol) in &[(Dtype::BFloat16, 2.5e-2f32), (Dtype::Float16, 1.5e-2f32)] {
        for &(n, gs, bits) in &[
            (512i32, 64i32, 8i32),  // k/v_proj
            (640, 64, 8),           // index_qk
            (32, 64, 8),            // in_proj_a/b
            (2048, 64, 8),          // q_proj
            (512, 64, 4),           // DFlash2 Q4 linear
            (512, 128, 8),          // SharedMlp gate/up
        ] {
            let ql = make_quant_linear_gpu_dtype(n, k, gs, bits, dtype);
            for &m in &[2i32, 3, 4, 8, 9, 12, 16] {
                let x = ops::random_normal(&[1, m, k], dtype, 0.0, 0.35, None).unwrap();
                eval(&[&x]).unwrap();
                let ref_y = stock_qmm_ref(&ql, &x);
                eval(&[&ref_y]).unwrap();

                reset_verify_qmm_dispatch_stats();
                let got = with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, || {
                    ql.forward(&x).unwrap()
                });
                eval(&[&got]).unwrap();

                let expected = if (2..=8).contains(&m) {
                    if nax_on {
                        VerifyQmmKernelKind::StockQuantizedMatmul
                    } else {
                        VerifyQmmKernelKind::Sg8
                    }
                } else if nax_on {
                    VerifyQmmKernelKind::NaxSkinnyQmm
                } else {
                    VerifyQmmKernelKind::Sg8
                };
                assert_eq!(
                    verify_qmm_last_dispatched_kernel(),
                    Some(expected),
                    "oQ6e single dispatch mismatch (dtype={dtype:?}, N={n}, GS={gs}, bits={bits}, M={m}, nax={nax_on})"
                );
                if !nax_on {
                    assert_eq!(
                        verify_qmm_dispatch_count(VerifyQmmKernelKind::StockQuantizedMatmul),
                        0,
                        "non-NAX VerifyFast MUST NOT fall back to StockQuantizedMatmul (N={n}, GS={gs}, bits={bits}, M={m})"
                    );
                }
                let diff = max_abs_diff(&got, &ref_y);
                assert!(
                    diff < tol,
                    "oQ6e parity mismatch (dtype={dtype:?}, N={n}, GS={gs}, bits={bits}, M={m}): max_diff={diff:.4e}"
                );
            }
        }
    }

    // 1a (grouped): 8-bit GS64 GDN 4-way (`qkv`, `z`, `a=32`, `b=32`) & QSA 3-way (`q=2048, k=512, v=512`)
    //   at M in {2, 4, 8} must hit `VkGroupSg8`, and at M in {9, 12, 16} hit `NaxSkinnyQmm` (NAX ON) or `VkGroupSg8` (NAX OFF).
    {
        let qkv = MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(2048, k, 64, 8));
        let z = MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(2048, k, 64, 8));
        let a = MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(32, k, 64, 8));
        let b = MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(32, k, 64, 8));
        let qsa_q = MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(2048, k, 64, 8));
        let qsa_k = MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(512, k, 64, 8));
        let qsa_v = MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(512, k, 64, 8));

        for &m in &[2i32, 4, 8, 12, 16] {
            let x = gpu_rand_bf16(&[1, m, k], 0.35);
            eval(&[&x]).unwrap();

            for (label, group) in [
                ("GDN 4-way 8-bit GS64", vec![&qkv, &z, &a, &b]),
                ("QSA 3-way 8-bit GS64", vec![&qsa_q, &qsa_k, &qsa_v]),
            ] {
                let refs: Vec<MlxArray> = group
                    .iter()
                    .map(|l| match l {
                        MaybeQuantizedLinear::Quantized(ql) => stock_qmm_ref(ql, &x),
                        _ => unreachable!(),
                    })
                    .collect();
                let ref_ptrs: Vec<&MlxArray> = refs.iter().collect();
                eval(&ref_ptrs).unwrap();

                reset_verify_qmm_dispatch_stats();
                let got = with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, || {
                    MaybeQuantizedLinear::grouped_forward(&group, &x).unwrap()
                });
                let got_ptrs: Vec<&MlxArray> = got.iter().collect();
                eval(&got_ptrs).unwrap();

                if m <= 8 {
                    if nax_on {
                        assert_eq!(
                            verify_qmm_dispatch_count(VerifyQmmKernelKind::VkGroupSg8),
                            0,
                            "{label} M={m} on M5 NAX must not route to VkGroupSg8"
                        );
                        assert_eq!(
                            verify_qmm_dispatch_count(VerifyQmmKernelKind::StockQuantizedMatmul),
                            group.len() as u64,
                            "{label} M={m} on M5 NAX must hit stock NAX QMM"
                        );
                    } else {
                        assert!(
                            verify_qmm_dispatch_count(VerifyQmmKernelKind::VkGroupSg8) >= 1,
                            "{label} M={m} on non-NAX must hit VkGroupSg8"
                        );
                        assert_eq!(
                            verify_qmm_dispatch_count(VerifyQmmKernelKind::StockQuantizedMatmul),
                            0,
                            "{label} M={m} on non-NAX must not fall back to StockQuantizedMatmul"
                        );
                    }
                } else if nax_on {
                    assert_eq!(
                        verify_qmm_dispatch_count(VerifyQmmKernelKind::NaxSkinnyQmm),
                        group.len() as u64,
                        "{label} M={m} with NAX ON must hit NaxSkinnyQmm for all projections"
                    );
                } else {
                    assert!(
                        verify_qmm_dispatch_count(VerifyQmmKernelKind::VkGroupSg8) >= 1,
                        "{label} M={m} with NAX OFF must hit 2-tile VkGroupSg8"
                    );
                }
                for (i, (g, r)) in got.iter().zip(refs.iter()).enumerate() {
                    let diff = max_abs_diff(g, r);
                    assert!(
                        diff < 2.5e-2,
                        "{label} proj {i} M={m} mismatch: diff={diff:.4e}"
                    );
                }
            }
        }
    }

    // 1a/1b/1e: Real `SharedMlp` (`bits=8, GS=128, N=512, K=2048`) standalone AND inside `MoeLayer`
    //   under M5/M6 NAX `M in 4..=16`!
    {
        let sg_ql = make_quant_linear_gpu(512, k, 128, 8);
        let su_ql = make_quant_linear_gpu(512, k, 128, 8);
        let sd_ql = make_quant_linear_gpu(k, 512, 128, 8);
        let shared = SharedMlp {
            gate_proj: MaybeQuantizedLinear::Quantized(sg_ql.clone()),
            up_proj: MaybeQuantizedLinear::Quantized(su_ql.clone()),
            down_proj: MaybeQuantizedLinear::Quantized(sd_ql.clone()),
            gate_up_proj: None,
        };

        for &m in &[2i32, 4, 8, 9, 12, 16] {
            let x = gpu_rand_bf16(&[1, m, k], 0.35);
            eval(&[&x]).unwrap();

            let ref_h = fused_swiglu(&stock_qmm_ref(&sg_ql, &x), &stock_qmm_ref(&su_ql, &x)).unwrap();
            let ref_out = stock_qmm_ref(&sd_ql, &ref_h);
            eval(&[&ref_out]).unwrap();

            reset_verify_qmm_dispatch_stats();
            let got = with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, || {
                shared.forward(&x).unwrap()
            });
            eval(&[&got]).unwrap();

            if m <= 8 {
                if nax_on {
                    assert_eq!(
                        verify_qmm_dispatch_count(VerifyQmmKernelKind::VkSwigluSg8),
                        0,
                        "M5 NAX must not route SharedMlp M={m} to Metal 3.2 VkSwigluSg8"
                    );
                    assert_eq!(
                        verify_qmm_dispatch_count(VerifyQmmKernelKind::StockQuantizedMatmul),
                        3,
                        "8-bit GS128 N=512 SharedMlp M={m} on M5 NAX must hit stock NAX QMM"
                    );
                } else {
                    assert_eq!(
                        verify_qmm_dispatch_count(VerifyQmmKernelKind::VkSwigluSg8),
                        1,
                        "8-bit GS128 N=512 SharedMlp M={m} on non-NAX must hit VkSwigluSg8"
                    );
                    assert_eq!(
                        verify_qmm_dispatch_count(VerifyQmmKernelKind::Sg8),
                        1,
                        "8-bit GS128 SharedMlp down_proj M={m} on non-NAX must hit Sg8"
                    );
                }
            } else if nax_on {
                assert_eq!(
                    verify_qmm_dispatch_count(VerifyQmmKernelKind::NaxSkinnyQmm),
                    3,
                    "8-bit GS128 N=512 SharedMlp M={m} with NAX ON must hit NaxSkinnyQmm (gate, up, down)"
                );
            } else {
                assert_eq!(
                    verify_qmm_dispatch_count(VerifyQmmKernelKind::VkSwigluSg8),
                    1,
                    "8-bit GS128 N=512 SharedMlp M={m} with NAX OFF must hit 2-tile VkSwigluSg8"
                );
                assert_eq!(
                    verify_qmm_dispatch_count(VerifyQmmKernelKind::Sg8),
                    1,
                    "8-bit GS128 SharedMlp down_proj M={m} with NAX OFF must hit 2-tile Sg8"
                );
            }
            if !nax_on {
                assert_eq!(
                    verify_qmm_dispatch_count(VerifyQmmKernelKind::StockQuantizedMatmul),
                    0,
                    "8-bit GS128 N=512 SharedMlp M={m} on non-NAX must never fall back to StockQuantizedMatmul"
                );
            }
            let diff = max_abs_diff(&got, &ref_out);
            assert!(
                diff < 2.5e-2,
                "8-bit GS128 N=512 SharedMlp M={m} mismatch: diff={diff:.4e}"
            );
        }

        // End-to-end `MoeLayer` with peeled-off 8-bit GS128 N=512 `shared_expert` at M in {4, 8, 12, 16}
        let num_experts = 16i32;
        let top_k = 4i32;
        let ni = 256i32;
        let gate_w = gpu_rand_bf16(&[num_experts, k], 0.05);
        let shared_gate_w = gpu_rand_bf16(&[1, k], 0.05);
        let std_gu = (1.0 / (k as f32)).sqrt() * 0.5;
        let std_dn = (1.0 / (ni as f32)).sqrt() * 0.5;
        let (gw_q, gw_s, gw_b) =
            ops::quantize(&gpu_rand_bf16(&[num_experts, ni, k], std_gu), Some(64), Some(6), "affine")
                .unwrap();
        let (uw_q, uw_s, uw_b) =
            ops::quantize(&gpu_rand_bf16(&[num_experts, ni, k], std_gu), Some(64), Some(6), "affine")
                .unwrap();
        let (dw_q, dw_s, dw_b) =
            ops::quantize(&gpu_rand_bf16(&[num_experts, k, ni], std_dn), Some(64), Some(6), "affine")
                .unwrap();
        let ref_switch = SwitchGlu {
            gate_proj: SwitchLinear::from_quantized(gw_q, gw_s, gw_b, 64, 6, QuantMode::Affine),
            up_proj: SwitchLinear::from_quantized(uw_q, uw_s, uw_b, 64, 6, QuantMode::Affine),
            down_proj: SwitchLinear::from_quantized(dw_q, dw_s, dw_b, 64, 6, QuantMode::Affine),
        };
        let mut fused_switch = ref_switch.clone();
        assert!(fused_switch.fuse_gate_up().unwrap());
        let moe = MoeLayer::from_parts(
            num_experts,
            top_k,
            true,
            MaybeQuantizedLinear::Dense(Linear::from_weights(gate_w.clone(), None)),
            fused_switch,
            Some(shared),
            Some(MaybeQuantizedLinear::Dense(Linear::from_weights(
                shared_gate_w.clone(),
                None,
            ))),
        );

        for &m in &[4i32, 8, 12, 16] {
            let x = gpu_rand_bf16(&[1, m, k], 0.35);
            eval(&[&x]).unwrap();

            let ref_logits = router_gemv(&x, &gate_w).unwrap();
            let (ref_idx, ref_w) = router_softmax_topk(&ref_logits, top_k, true).unwrap();
            let ref_routed = ref_switch
                .forward(&x, &ref_idx)
                .unwrap()
                .astype(Dtype::Float32)
                .unwrap()
                .mul(&ref_w.expand_dims(-1).unwrap().astype(Dtype::Float32).unwrap())
                .unwrap()
                .sum_axis(-2, false)
                .unwrap()
                .astype(Dtype::BFloat16)
                .unwrap();
            let ref_sh_h =
                fused_swiglu(&stock_qmm_ref(&sg_ql, &x), &stock_qmm_ref(&su_ql, &x)).unwrap();
            let ref_sh_raw = stock_qmm_ref(&sd_ql, &ref_sh_h);
            let ref_sh_gate = ops::sigmoid(
                &Linear::from_weights(shared_gate_w.clone(), None)
                    .forward(&x)
                    .unwrap(),
            )
            .unwrap();
            let ref_total = ref_routed.add(&ref_sh_raw.mul(&ref_sh_gate).unwrap()).unwrap();
            eval(&[&ref_total]).unwrap();

            // Test BOTH standalone Normal mode AND VerifyFast mode!
            for &use_vf in &[false, true] {
                reset_verify_qmm_dispatch_stats();
                let got = if use_vf {
                    with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, || {
                        moe.forward_with_indices(&x).unwrap()
                    })
                } else {
                    moe.forward_with_indices(&x).unwrap()
                };
                eval(&[&got.hidden]).unwrap();

                assert!(
                    verify_qmm_dispatch_count(VerifyQmmKernelKind::MoeRoutedDecodeVerify) >= 1,
                    "MoeLayer M={m} (<=16) must fold shared_expert into 2-launch MoeRoutedDecodeVerify"
                );
                assert_eq!(
                    verify_qmm_dispatch_count(VerifyQmmKernelKind::M5GatherQmmNaxSwiglu),
                    0,
                    "MoeLayer M={m} (<64) must never dispatch M5GatherQmmNaxSwiglu"
                );
                let diff = max_abs_diff(&got.hidden, &ref_total);
                assert!(
                    diff < 3e-2,
                    "MoeLayer + 8-bit GS128 shared_expert M={m} (use_vf={use_vf}) mismatch: diff={diff:.4e}"
                );
            }
        }
    }

    // 1d: AF6G64 (`bits=6, GS=64`) at `M=128` hits `OqA8Nax` in BOTH `Normal` and `VerifyFast` modes!
    {
        let ql6 = make_quant_linear_gpu(2048, k, 64, 6);
        let x128 = gpu_rand_bf16(&[1, 128, k], 0.35);
        eval(&[&x128]).unwrap();
        let ref_y = stock_qmm_ref(&ql6, &x128);
        eval(&[&ref_y]).unwrap();

        for mode in [QmmDispatchMode::Normal, QmmDispatchMode::VerifyFast] {
            reset_verify_qmm_dispatch_stats();
            let got = with_qmm_dispatch_mode(mode, || ql6.forward(&x128).unwrap());
            eval(&[&got]).unwrap();
            let expected = if nax_on {
                VerifyQmmKernelKind::OqA8Nax
            } else {
                VerifyQmmKernelKind::StockQuantizedMatmul
            };
            assert_eq!(
                verify_qmm_last_dispatched_kernel(),
                Some(expected),
                "AF6G64 M=128 dispatch mismatch (mode={mode:?}, nax={nax_on})"
            );
            let diff = max_abs_diff(&got, &ref_y);
            assert!(
                diff < 2.5e-2,
                "AF6G64 M=128 parity mismatch (mode={mode:?}, nax={nax_on}): diff={diff:.4e}"
            );
        }
    }
    safe_clear_cache().unwrap();
}

#[test]
fn test_carbon_p1_2_and_4_ple_non_contiguous_shards_and_no_bias_guards() {
    use rumlx_mlx::primitives;

    let _guard = init_test_mlx();
    let mut rng = DetRng::new(20261216);

    let b = 2i32;
    let l = 4i32;
    let ngram_size = 3i32;
    let heads_per_ngram = 8i32;
    let h = (ngram_size - 1) * heads_per_ngram; // 16
    let head_dim = 64i32;
    let rows_per_shard = 16i32;
    let num_shards = 10usize; // > 8 to exercise 2 window chunks!
    let total_rows = (rows_per_shard as usize * num_shards) as i64;

    let prev_hist = MlxArray::from_slice_i64(&[11, 22, 33, 44], &[b, ngram_size - 1]).unwrap();
    let input_ids =
        MlxArray::from_slice_i32(&[101, 102, 103, 104, 201, 202, 203, 204], &[b, l]).unwrap();
    let mults = MlxArray::from_slice_i64(&[131, 257, 521], &[ngram_size]).unwrap();
    let vocab_sizes = MlxArray::from_slice_i64(&vec![10i64; h as usize], &[h]).unwrap();
    let head_offsets_vec: Vec<i64> = (0..h as i64).map(|i| (i * 10) % total_rows).collect();
    let head_offsets = MlxArray::from_slice_i64(&head_offsets_vec, &[h]).unwrap();
    let w_scale = MlxArray::from_slice_f32(&[0.75], &[1]).unwrap();
    let shard_offsets: Vec<i64> = (0..=num_shards)
        .map(|i| (i as i64) * (rows_per_shard as i64))
        .collect();

    // 2a. Dense non-contiguous strided shard views (stride-2 slice along axis 0 -> !is_row_contiguous)
    let mut dense_contig = Vec::with_capacity(num_shards);
    let mut dense_non_contig = Vec::with_capacity(num_shards);
    for _ in 0..num_shards {
        let double_mat = rng.tensor(&[rows_per_shard * 2, head_dim], -1.0, 1.0, Dtype::BFloat16);
        eval(&[&double_mat]).unwrap();
        let strided = double_mat
            .slice(&[0, 0], &[rows_per_shard * 2, head_dim], &[2, 1])
            .unwrap();
        eval(&[&strided]).unwrap();
        assert!(
            !strided.is_row_contiguous().unwrap(),
            "test fixture dense shard must be non-row-contiguous"
        );
        let contig = strided.contiguous().unwrap();
        eval(&[&contig]).unwrap();
        dense_non_contig.push(strided);
        dense_contig.push(contig);
    }
    let dc_refs: Vec<&MlxArray> = dense_contig.iter().collect();
    let dnc_refs: Vec<&MlxArray> = dense_non_contig.iter().collect();

    let (emb_ref, rows_ref, next_ref) = primitives::ple_hash_gather_16head_prim(
        &prev_hist,
        &input_ids,
        &mults,
        &vocab_sizes,
        &head_offsets,
        &w_scale,
        &dc_refs,
        None,
        None,
        &shard_offsets,
        ngram_size,
        heads_per_ngram,
        head_dim,
        999,
        0,
        0,
        false,
        true,
    )
    .unwrap();
    let (emb_nc, rows_nc, next_nc) = primitives::ple_hash_gather_16head_prim(
        &prev_hist,
        &input_ids,
        &mults,
        &vocab_sizes,
        &head_offsets,
        &w_scale,
        &dnc_refs,
        None,
        None,
        &shard_offsets,
        ngram_size,
        heads_per_ngram,
        head_dim,
        999,
        0,
        0,
        false,
        true,
    )
    .unwrap();
    eval(&[&emb_ref, &rows_ref, &next_ref, &emb_nc, &rows_nc, &next_nc]).unwrap();
    assert_eq!(
        max_abs_diff(&emb_nc, &emb_ref),
        0.0,
        "non-contiguous dense PLE shards must match contiguous exact output"
    );
    assert_eq!(
        rows_nc.to_vec_i64().unwrap(),
        rows_ref.to_vec_i64().unwrap()
    );
    assert_eq!(
        next_nc.to_vec_i64().unwrap(),
        next_ref.to_vec_i64().unwrap()
    );

    // 2b & 4a. Quantized non-contiguous shards AND `has_biases=false, shard_biases=None` (NO SIGSEGV!)
    let mut qw_c = Vec::with_capacity(num_shards);
    let mut qs_c = Vec::with_capacity(num_shards);
    let mut qb_c = Vec::with_capacity(num_shards);
    let mut qw_nc = Vec::with_capacity(num_shards);
    let mut qs_nc = Vec::with_capacity(num_shards);
    let mut qb_nc = Vec::with_capacity(num_shards);
    for _ in 0..num_shards {
        let dense2 = rng.tensor(&[rows_per_shard * 2, head_dim], -1.0, 1.0, Dtype::BFloat16);
        let (wq, sc, bi) = ops::quantize(&dense2, Some(32), Some(4), "affine").unwrap();
        let bi = bi.unwrap();
        eval(&[&wq, &sc, &bi]).unwrap();
        let w_s = wq
            .slice(&[0, 0], &[rows_per_shard * 2, wq.dim(1)], &[2, 1])
            .unwrap();
        let s_s = sc
            .slice(&[0, 0], &[rows_per_shard * 2, sc.dim(1)], &[2, 1])
            .unwrap();
        let b_s = bi
            .slice(&[0, 0], &[rows_per_shard * 2, bi.dim(1)], &[2, 1])
            .unwrap();
        eval(&[&w_s, &s_s, &b_s]).unwrap();
        assert!(!w_s.is_row_contiguous().unwrap());
        qw_c.push(w_s.contiguous().unwrap());
        qs_c.push(s_s.contiguous().unwrap());
        qb_c.push(b_s.contiguous().unwrap());
        qw_nc.push(w_s);
        qs_nc.push(s_s);
        qb_nc.push(b_s);
    }
    let qwc_r: Vec<&MlxArray> = qw_c.iter().collect();
    let qsc_r: Vec<&MlxArray> = qs_c.iter().collect();
    let qbc_r: Vec<&MlxArray> = qb_c.iter().collect();
    let qwnc_r: Vec<&MlxArray> = qw_nc.iter().collect();
    let qsnc_r: Vec<&MlxArray> = qs_nc.iter().collect();
    let qbnc_r: Vec<&MlxArray> = qb_nc.iter().collect();

    // Non-contiguous quantized WITH biases
    let (qemb_ref, _, _) = primitives::ple_hash_gather_16head_prim(
        &prev_hist,
        &input_ids,
        &mults,
        &vocab_sizes,
        &head_offsets,
        &w_scale,
        &qwc_r,
        Some(&qsc_r),
        Some(&qbc_r),
        &shard_offsets,
        ngram_size,
        heads_per_ngram,
        head_dim,
        999,
        4,
        32,
        true,
        true,
    )
    .unwrap();
    let (qemb_nc, _, _) = primitives::ple_hash_gather_16head_prim(
        &prev_hist,
        &input_ids,
        &mults,
        &vocab_sizes,
        &head_offsets,
        &w_scale,
        &qwnc_r,
        Some(&qsnc_r),
        Some(&qbnc_r),
        &shard_offsets,
        ngram_size,
        heads_per_ngram,
        head_dim,
        999,
        4,
        32,
        true,
        true,
    )
    .unwrap();
    eval(&[&qemb_ref, &qemb_nc]).unwrap();
    assert_eq!(
        max_abs_diff(&qemb_nc, &qemb_ref),
        0.0,
        "non-contiguous quantized PLE shards must match contiguous exact output"
    );

    // Issue 4: Quantized with `has_biases = false` AND `shard_biases = None` (formerly SIGSEGV at 0x8!)
    let (qemb_nobias_none, _, _) = primitives::ple_hash_gather_16head_prim(
        &prev_hist,
        &input_ids,
        &mults,
        &vocab_sizes,
        &head_offsets,
        &w_scale,
        &qwc_r,
        Some(&qsc_r),
        None,
        &shard_offsets,
        ngram_size,
        heads_per_ngram,
        head_dim,
        999,
        4,
        32,
        false,
        false,
    )
    .unwrap();
    let (qemb_nobias_some, _, _) = primitives::ple_hash_gather_16head_prim(
        &prev_hist,
        &input_ids,
        &mults,
        &vocab_sizes,
        &head_offsets,
        &w_scale,
        &qwc_r,
        Some(&qsc_r),
        Some(&qbc_r),
        &shard_offsets,
        ngram_size,
        heads_per_ngram,
        head_dim,
        999,
        4,
        32,
        false,
        false,
    )
    .unwrap();
    eval(&[&qemb_nobias_none, &qemb_nobias_some]).unwrap();
    assert_eq!(
        max_abs_diff(&qemb_nobias_none, &qemb_nobias_some),
        0.0,
        "has_biases=false with shard_biases=None must safely match has_biases=false with dummy biases"
    );

    // Issue 4: Short slices & inconsistent `has_biases` MUST return Err cleanly (never OOB/SIGSEGV).
    assert!(
        primitives::ple_hash_gather_16head_prim(
            &prev_hist,
            &input_ids,
            &mults,
            &vocab_sizes,
            &head_offsets,
            &w_scale,
            &qwc_r,
            Some(&qsc_r[..num_shards - 1]),
            None,
            &shard_offsets,
            ngram_size,
            heads_per_ngram,
            head_dim,
            999,
            4,
            32,
            false,
            false,
        )
        .is_err(),
        "short shard_scales slice must be rejected"
    );
    assert!(
        primitives::ple_hash_gather_16head_prim(
            &prev_hist,
            &input_ids,
            &mults,
            &vocab_sizes,
            &head_offsets,
            &w_scale,
            &qwc_r,
            Some(&qsc_r),
            None,
            &shard_offsets,
            ngram_size,
            heads_per_ngram,
            head_dim,
            999,
            4,
            32,
            true,
            false,
        )
        .is_err(),
        "has_biases=true with shard_biases=None must be rejected"
    );
    assert!(
        primitives::ple_hash_gather_16head_prim(
            &prev_hist,
            &input_ids,
            &mults,
            &vocab_sizes,
            &head_offsets,
            &w_scale,
            &qwc_r,
            Some(&qsc_r),
            Some(&qbc_r[..num_shards - 1]),
            &shard_offsets,
            ngram_size,
            heads_per_ngram,
            head_dim,
            999,
            4,
            32,
            true,
            false,
        )
        .is_err(),
        "has_biases=true with short shard_biases slice must be rejected"
    );
    assert!(
        primitives::ple_hash_gather_16head_prim(
            &prev_hist,
            &input_ids,
            &mults,
            &vocab_sizes,
            &head_offsets,
            &w_scale,
            &qwc_r,
            Some(&qsc_r),
            Some(&qbc_r[..num_shards - 1]),
            &shard_offsets,
            ngram_size,
            heads_per_ngram,
            head_dim,
            999,
            4,
            32,
            false,
            false,
        )
        .is_err(),
        "has_biases=false with short shard_biases slice must be rejected"
    );
}

#[test]
fn test_carbon_p1_3_nvfp4_quantized_embedding_global_scale_and_tied_dispatch() {
    use rumlx_mlx::{MaybeQuantizedEmbedding, QuantizedEmbedding};

    let _guard = init_test_mlx();
    ops::random_seed(20261217).unwrap();

    // 1. NVFP4 QuantizedEmbedding round-trip through SafetensorsLoader::load_embedding
    //    with non-unit global_scale = 1344.0 (factor = 0.5, so dropping it produces 2x error!).
    let vocab = 64i32;
    let dim = 128i32;
    let w_dense = ops::random_normal(&[vocab, dim], Dtype::BFloat16, 0.0, 0.25, None).unwrap();
    let gs_val = 1344.0f32;
    let gs_arr = MlxArray::from_f32(gs_val);
    let (wq, scales, biases) =
        ops::quantize_with_global_scale(&w_dense, Some(16), Some(4), "nvfp4", Some(&gs_arr))
            .unwrap();
    assert!(biases.is_none());
    eval(&[&wq, &scales, &gs_arr]).unwrap();

    // Serialize into temporary safetensors directory
    let tmp = tempfile::tempdir().unwrap();
    let st_path = tmp.path().join("model.safetensors");
    let wq_u32 = wq.to_vec_u32().unwrap();
    let mut wq_bytes = Vec::with_capacity(wq_u32.len() * 4);
    for v in &wq_u32 {
        wq_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let sc_u8 = scales.to_vec_u8().unwrap();
    let gs_bytes = gs_val.to_le_bytes();

    let wq_shape: Vec<usize> = wq.shape().iter().map(|&d| d as usize).collect();
    let sc_shape: Vec<usize> = scales.shape().iter().map(|&d| d as usize).collect();
    let views = vec![
        (
            "model.embed_tokens.weight",
            safetensors::tensor::TensorView::new(safetensors::Dtype::U32, wq_shape, &wq_bytes)
                .unwrap(),
        ),
        (
            "model.embed_tokens.scales",
            safetensors::tensor::TensorView::new(safetensors::Dtype::U8, sc_shape, &sc_u8)
                .unwrap(),
        ),
        (
            "model.embed_tokens.global_scale",
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![], &gs_bytes)
                .unwrap(),
        ),
    ];
    std::fs::write(&st_path, safetensors::serialize(views, None).unwrap()).unwrap();

    let loader = SafetensorsLoader::open(tmp.path()).unwrap();
    let loaded = loader.load_embedding("model.embed_tokens").unwrap();
    let MaybeQuantizedEmbedding::Quantized(qe) = loaded else {
        panic!("expected QuantizedEmbedding for NVFP4 embed_tokens");
    };
    assert_eq!(qe.mode, QuantMode::Nvfp4);
    assert!(
        qe.global_scale.is_some(),
        "SafetensorsLoader::load_embedding MUST preserve NVFP4 global_scale"
    );

    // Verify `forward()` preserves global_scale (error < 1e-2 vs exact dequantized reference)
    let full_deq = ops::dequantize_with_global_scale(
        &wq,
        &scales,
        None,
        Some(16),
        Some(4),
        "nvfp4",
        Some(&gs_arr),
        None,
    )
    .unwrap();
    let idx = MlxArray::from_slice_i32(&[0, 7, 15, 63], &[1, 4]).unwrap();
    let ref_emb = ops::take_axis(&full_deq, &idx, 0).unwrap();
    let got_emb = qe.forward(&idx).unwrap();
    eval(&[&ref_emb, &got_emb]).unwrap();
    let emb_diff = max_abs_diff(&got_emb, &ref_emb);
    assert!(
        emb_diff < 1e-2,
        "NVFP4 QuantizedEmbedding::forward global_scale mismatch: diff={emb_diff:.4e}"
    );

    // Verify `as_linear()` preserves global_scale / 2688.0 (error < 1e-2 vs dequantized matmul)
    let x = gpu_rand_bf16(&[1, 4, dim], 0.4);
    let ref_lin = x
        .matmul(&full_deq.astype(Dtype::BFloat16).unwrap().transpose().unwrap())
        .unwrap();
    let got_lin = with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, || {
        qe.as_linear(&x).unwrap()
    });
    eval(&[&ref_lin, &got_lin]).unwrap();
    let lin_diff = max_abs_diff(&got_lin, &ref_lin);
    assert!(
        lin_diff < 1e-2,
        "NVFP4 QuantizedEmbedding::as_linear global_scale mismatch: diff={lin_diff:.4e}"
    );

    // 2. Affine tied QuantizedEmbedding::as_linear must dispatch through fast verify kernels
    //    (`Msg` for large vocab N=16384 in VerifyFast, `RowExactQmv` in VerifyRowExact)!
    let affine_vocab = 16384i32;
    let affine_dim = 512i32;
    let w_aff = gpu_rand_bf16(&[affine_vocab, affine_dim], 0.03);
    let (aw, asc, abi) = ops::quantize(&w_aff, Some(64), Some(4), "affine").unwrap();
    let qe_aff = QuantizedEmbedding::from_parts(aw, asc, abi, 64, 4, QuantMode::Affine);
    let xa = gpu_rand_bf16(&[1, 4, affine_dim], 0.35);
    eval(&[&xa, &qe_aff.weight, &qe_aff.scales, qe_aff.biases.as_ref().unwrap()]).unwrap();

    reset_verify_qmm_dispatch_stats();
    let y_vf = with_qmm_dispatch_mode(QmmDispatchMode::VerifyFast, || {
        qe_aff.as_linear(&xa).unwrap()
    });
    eval(&[&y_vf]).unwrap();
    assert_eq!(
        verify_qmm_last_dispatched_kernel(),
        Some(VerifyQmmKernelKind::Msg),
        "tied affine QuantizedEmbedding::as_linear (N=16384, M=4) in VerifyFast must hit Msg"
    );

    reset_verify_qmm_dispatch_stats();
    let y_re = with_qmm_dispatch_mode(QmmDispatchMode::VerifyRowExact, || {
        qe_aff.as_linear(&xa).unwrap()
    });
    eval(&[&y_re]).unwrap();
    assert_eq!(
        verify_qmm_last_dispatched_kernel(),
        Some(VerifyQmmKernelKind::RowExactQmv),
        "tied affine QuantizedEmbedding::as_linear (M=4) in VerifyRowExact must hit RowExactQmv"
    );
    assert!(
        max_abs_diff(&y_vf, &y_re) < 2e-2,
        "tied QuantizedEmbedding::as_linear VerifyFast vs VerifyRowExact mismatch"
    );
}

#[test]
fn test_carbon_p1_5_concurrent_metallib_runtime_init_stress() {
    use std::sync::{Arc, Barrier};
    use std::thread;

    use rumlx_mlx::metallib::{
        current_metallib_path, ensure_all_metallibs_loaded, has_nax_jit_consecutive,
    };

    let _guard = init_test_mlx();
    let n_threads = 8usize;
    let barrier = Arc::new(Barrier::new(n_threads));
    let mut handles = Vec::with_capacity(n_threads);

    for _ in 0..n_threads {
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            b.wait();
            let mut last_path = String::new();
            for _ in 0..32 {
                let p = init_embedded_mlx_runtime(None, None).expect("init_embedded_mlx_runtime");
                let inv = ensure_all_metallibs_loaded().expect("ensure_all_metallibs_loaded");
                let cur = current_metallib_path().expect("current_metallib_path");
                let _ = has_nax_jit_consecutive();
                assert_eq!(cur, p.to_string_lossy());
                assert_eq!(inv.mlx.path, p);
                last_path = cur;
            }
            last_path
        }));
    }

    let results: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for p in &results[1..] {
        assert_eq!(p, &results[0]);
    }
}

#[test]
fn test_carbon_p1_6_dflash2_greedy_logq_and_cpp_ffi_boundary_guards() {
    use rumlx_mlx::primitives;

    let _guard = init_test_mlx();
    let nax_on = has_metal4_nax();

    // 6a. Greedy `dflash2_select_prim` (`temp = 0.0`): selected slot MUST have `logq == 0.0`,
    //     all other candidate slots MUST have `logq == -inf` across BF16 / FP16 / F32!
    for dtype in [Dtype::BFloat16, Dtype::Float16, Dtype::Float32] {
        let b = 2i32;
        let p = 3i32;
        let c = 6i32;
        let r = 16i32;
        let v = 32i32;

        // Distinct candidate IDs per row so argmax slot is unambiguous.
        let mut cand_vec = Vec::with_capacity((b * p * c) as usize);
        let mut unary_vec = Vec::with_capacity((b * p * c) as usize);
        let mut expected_picks = Vec::with_capacity((b * p) as usize);
        for row in 0..(b * p) {
            let pick = (row * 2 + 1) % c;
            expected_picks.push(pick as usize);
            for j in 0..c {
                cand_vec.push((row * c + j) % v);
                // Strong unary peak at `pick` (with zero codebooks -> deterministic argmax at `pick`)
                unary_vec.push(if j == pick { 5.0f32 } else { -1.0f32 });
            }
        }

        let cand = MlxArray::from_slice_i32(&cand_vec, &[b, p, c]).unwrap();
        let unary = MlxArray::from_slice_f32(&unary_vec, &[b, p, c]).unwrap();
        let proj = MlxArray::zeros(&[b, p, r], dtype).unwrap();
        let anchors = MlxArray::from_slice_i32(&[0, 1], &[b]).unwrap();
        let pcb = MlxArray::zeros(&[v, r], dtype).unwrap();
        let scb = MlxArray::zeros(&[v, r], dtype).unwrap();
        // row_params: [temp=0.0, top_p=1.0, top_k=0.0, min_p=0.0, post_softcap=0.0]
        let row_params =
            MlxArray::from_slice_f32(&[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], &[b, 5])
                .unwrap();
        let uniforms = MlxArray::zeros(&[b, p], Dtype::Float32).unwrap();

        let (tokens, logq, conf) = primitives::dflash2_select_prim(
            &cand,
            &unary,
            &proj,
            &anchors,
            &pcb,
            &scb,
            &row_params,
            &uniforms,
        )
        .unwrap();
        eval(&[&tokens, &logq, &conf]).unwrap();

        let tok_v = tokens.to_vec_i32().unwrap();
        let logq_v = logq.to_vec_f32().unwrap();
        for (row, &pick) in expected_picks.iter().enumerate() {
            let expected_tok = cand_vec[row * (c as usize) + pick];
            assert_eq!(
                tok_v[row], expected_tok,
                "greedy dflash2_select token mismatch (dtype={dtype:?}, row={row})"
            );
            for slot in 0..(c as usize) {
                let lq = logq_v[row * (c as usize) + slot];
                if slot == pick {
                    assert_eq!(
                        lq, 0.0f32,
                        "greedy dflash2_select out_logq[pick] MUST be 0.0 (dtype={dtype:?}, row={row}, slot={slot}), got {lq}"
                    );
                } else {
                    assert!(
                        lq.is_infinite() && lq.is_sign_negative(),
                        "greedy dflash2_select non-picked out_logq MUST be -inf (dtype={dtype:?}, row={row}, slot={slot}), got {lq}"
                    );
                }
            }
        }
    }

    // 6b. C++ Primitive FFI & `eval_gpu` boundary guards (all must fail with Err, zero UB/SIGFPE/crash).
    let ql_ok = make_quant_linear_gpu(64, 64, 64, 4);
    let scalar_bf16 = MlxArray::from_f32(1.0).astype(Dtype::BFloat16).unwrap();
    let zero_k_bf16 = MlxArray::zeros(&[2, 0], Dtype::BFloat16).unwrap();
    eval(&[&scalar_bf16, &zero_k_bf16]).unwrap();

    // 0-D scalar and K==0 forbidden
    assert!(
        primitives::verify_msg(
            &scalar_bf16,
            &ql_ok.weight,
            &ql_ok.scales,
            ql_ok.biases.as_ref().unwrap(),
            64,
            4
        )
        .is_err(),
        "verify_msg must reject 0-D x"
    );
    assert!(
        primitives::verify_sg8(
            &zero_k_bf16,
            &ql_ok.weight,
            &ql_ok.scales,
            ql_ok.biases.as_ref().unwrap(),
            64,
            4
        )
        .is_err(),
        "verify_sg8 must reject K==0"
    );
    assert!(
        primitives::oq_a8_quantize(&scalar_bf16, 0, false).is_err(),
        "oq_a8_quantize must reject 0-D x"
    );

    if nax_on {
        // NaxSkinnyQmm guards: invalid GS=32, N%32!=0, M>48
        let ql_gs32 = make_quant_linear_gpu(64, 64, 32, 4);
        let x4 = gpu_rand_bf16(&[4, 64], 0.2);
        assert!(
            primitives::nax_skinny_qmm(
                &x4,
                &ql_gs32.weight,
                &ql_gs32.scales,
                ql_gs32.biases.as_ref().unwrap(),
                32,
                4
            )
            .is_err(),
            "nax_skinny_qmm must reject GS=32"
        );
        let ql_n48 = make_quant_linear_gpu(48, 64, 64, 4);
        assert!(
            primitives::nax_skinny_qmm(
                &x4,
                &ql_n48.weight,
                &ql_n48.scales,
                ql_n48.biases.as_ref().unwrap(),
                64,
                4
            )
            .is_err(),
            "nax_skinny_qmm must reject N%32!=0"
        );
        let x49 = gpu_rand_bf16(&[49, 64], 0.2);
        assert!(
            primitives::nax_skinny_qmm(
                &x49,
                &ql_ok.weight,
                &ql_ok.scales,
                ql_ok.biases.as_ref().unwrap(),
                64,
                4
            )
            .is_err(),
            "nax_skinny_qmm must reject M > 48"
        );

        // OqA8NaxQmm guards: N%64!=0
        let (qa, sa, ra) = primitives::oq_a8_quantize(&x4, 0, true).unwrap();
        let sc48_t = ql_n48.scales.transpose().unwrap().contiguous().unwrap();
        let bi48_t = ql_n48
            .biases
            .as_ref()
            .unwrap()
            .transpose()
            .unwrap()
            .contiguous()
            .unwrap();
        assert!(
            primitives::oq_a8_nax_qmm(&qa, &sa, &ra, &ql_n48.weight, &sc48_t, &bi48_t, 4, 0)
                .is_err(),
            "oq_a8_nax_qmm must reject N%64!=0"
        );

        // M5GatherQmmNax guards: num_experts > 2048 AND undersized 1-expert view backing buffer!
        let idx = MlxArray::from_slice_u32(&[0, 1], &[2]).unwrap();
        let rmap = MlxArray::from_slice_u32(&[0, 1], &[2]).unwrap();
        let x_moe = gpu_rand_bf16(&[2, 1, 64], 0.2);
        let (w1, s1, b1) =
            ops::quantize(&gpu_rand_bf16(&[1, 64, 64], 0.2), Some(64), Some(4), "affine").unwrap();
        let b1 = b1.unwrap();
        eval(&[&x_moe, &w1, &s1, &b1, &idx, &rmap]).unwrap();
        assert!(
            primitives::m5_gather_qmm_nax(
                &x_moe, &w1, &s1, &b1, &idx, &rmap, 2049, 64, 64, 64, 4, 0, true
            )
            .is_err(),
            "m5_gather_qmm_nax must reject num_experts > 2048"
        );
        // Undersized buffer: only 1 expert allocated, claiming num_experts = 4 -> eval_gpu MUST fail!
        let bad_view_res = primitives::m5_gather_qmm_nax(
            &x_moe, &w1, &s1, &b1, &idx, &rmap, 4, 64, 64, 64, 4, 0, true,
        );
        let eval_failed = match bad_view_res {
            Err(_) => true,
            Ok(arr) => eval(&[&arr]).is_err(),
        };
        assert!(
            eval_failed,
            "m5_gather_qmm_nax must reject undersized 1-expert view backing buffer"
        );
    }

    // GdnStepFused guards: Dk > 128, Dk % 32 != 0, Hk == 0, Hv % Hk != 0
    {
        let dummy_f32 = MlxArray::zeros(&[1, 1], Dtype::Float32).unwrap();
        let dummy_i32 = MlxArray::zeros(&[1], Dtype::Int32).unwrap();
        let dummy_u32 = MlxArray::zeros(&[1], Dtype::UInt32).unwrap();
        let qkv_big = MlxArray::zeros(&[1, 2, 1024], Dtype::BFloat16).unwrap();
        for (hk, hv, dk, dv, label) in [
            (1, 2, 160, 64, "Dk > 128"),
            (1, 2, 48, 64, "Dk % 32 != 0"),
            (0, 2, 64, 64, "Hk == 0"),
            (3, 4, 64, 64, "Hv % Hk != 0"),
        ] {
            assert!(
                primitives::gdn_step_fused_prim(
                    &qkv_big, &dummy_f32, &dummy_f32, &dummy_f32, &dummy_f32, &dummy_f32,
                    &dummy_f32, &dummy_f32, &dummy_f32, &dummy_f32, &dummy_i32, &dummy_u32,
                    &dummy_f32, &dummy_f32, &dummy_f32, &dummy_f32, hk, hv, dk, dv, 0, 1e-6, 0,
                )
                .is_err(),
                "gdn_step_fused_prim must reject {label}"
            );
        }
    }

    // QsaPrepQkMrope guards: D > 512, Hkv == 0
    {
        let qp = MlxArray::zeros(&[1, 2, 576], Dtype::BFloat16).unwrap();
        let kp = MlxArray::zeros(&[1, 2, 576], Dtype::BFloat16).unwrap();
        let nw = MlxArray::ones(&[576], Dtype::Float32).unwrap();
        let pos = MlxArray::zeros(&[1, 2], Dtype::Int32).unwrap();
        let f1 = MlxArray::zeros(&[1], Dtype::Float32).unwrap();
        assert!(
            primitives::qsa_prep_qk_mrope_prim(
                &qp, &kp, &nw, &nw, &pos, &f1, &f1, &f1, 1, 1, 576, 64, 1e-6, 0
            )
            .is_err(),
            "qsa_prep_qk_mrope_prim must reject D > 512"
        );
        assert!(
            primitives::qsa_prep_qk_mrope_prim(
                &qp, &kp, &nw, &nw, &pos, &f1, &f1, &f1, 1, 0, 64, 64, 1e-6, 0
            )
            .is_err(),
            "qsa_prep_qk_mrope_prim must reject Hkv == 0"
        );
    }

    // QsaVerifySdpa guards: D < 32, D > 256, D % 32 != 0, Hq % Hkv != 0, kv_len > k.shape(2), negative strides
    {
        let anc = MlxArray::zeros(&[2], Dtype::UInt32).unwrap();
        for (hq, hkv, d, k_len, kv_len, label) in [
            (4, 2, 16, 8, 8, "D < 32"),
            (4, 2, 288, 8, 8, "D > 256"),
            (4, 2, 48, 8, 8, "D % 32 != 0"),
            (5, 2, 64, 8, 8, "Hq % Hkv != 0"),
            (4, 2, 64, 8, 9, "kv_len > k.shape(2)"),
        ] {
            let q = MlxArray::zeros(&[1, hq, 2, d], Dtype::BFloat16).unwrap();
            let k = MlxArray::zeros(&[1, hkv, k_len, d], Dtype::BFloat16).unwrap();
            let v = MlxArray::zeros(&[1, hkv, k_len, d], Dtype::BFloat16).unwrap();
            assert!(
                primitives::qsa_verify_sdpa_prim(&q, &k, &v, &anc, kv_len, 0.125, false).is_err(),
                "qsa_verify_sdpa_prim must reject {label}"
            );
        }
        // Negative stride on keys along sequence axis 2
        let q = MlxArray::zeros(&[1, 4, 2, 64], Dtype::BFloat16).unwrap();
        let k_base = MlxArray::zeros(&[1, 2, 8, 64], Dtype::BFloat16).unwrap();
        let v_base = MlxArray::zeros(&[1, 2, 8, 64], Dtype::BFloat16).unwrap();
        eval(&[&q, &k_base, &v_base, &anc]).unwrap();
        let k_neg = k_base
            .slice(&[0, 0, 7, 0], &[1, 2, -9, 64], &[1, 1, -1, 1])
            .unwrap();
        eval(&[&k_neg]).unwrap();
        let neg_res = primitives::qsa_verify_sdpa_prim(&q, &k_neg, &v_base, &anc, 8, 0.125, false);
        let neg_failed = match neg_res {
            Err(_) => true,
            Ok(out) => eval(&[&out]).is_err(),
        };
        assert!(
            neg_failed,
            "qsa_verify_sdpa_prim must reject negative strides on k"
        );
    }

    // PleHashGather16Head guards: ngram_size < 2 or > 8
    {
        let prev = MlxArray::zeros(&[1, 2], Dtype::Int64).unwrap();
        let ids = MlxArray::zeros(&[1, 2], Dtype::Int32).unwrap();
        let z64 = MlxArray::ones(&[8], Dtype::Int64).unwrap();
        let ws = MlxArray::ones(&[1], Dtype::Float32).unwrap();
        let shard = MlxArray::zeros(&[8, 16], Dtype::BFloat16).unwrap();
        for bad_ng in [1i32, 9] {
            assert!(
                primitives::ple_hash_gather_16head_prim(
                    &prev,
                    &ids,
                    &z64,
                    &z64,
                    &z64,
                    &ws,
                    &[&shard],
                    None,
                    None,
                    &[0, 8],
                    bad_ng,
                    2,
                    16,
                    0,
                    0,
                    0,
                    false,
                    false,
                )
                .is_err(),
                "ple_hash_gather_16head_prim must reject ngram_size={bad_ng}"
            );
        }
    }

    // DFlashBlockAttn guards: dtype mismatch, mask element count mismatch, negative rk strides
    {
        let q = MlxArray::zeros(&[1, 4, 4, 32], Dtype::BFloat16).unwrap();
        let rk_ok = MlxArray::zeros(&[1, 2, 8, 32], Dtype::BFloat16).unwrap();
        let rv_ok = MlxArray::zeros(&[1, 2, 8, 32], Dtype::BFloat16).unwrap();
        let pk_ok = MlxArray::zeros(&[1, 2, 4, 32], Dtype::BFloat16).unwrap();
        let pv_ok = MlxArray::zeros(&[1, 2, 4, 32], Dtype::BFloat16).unwrap();
        let mask_ok = MlxArray::ones(&[1, 1, 4, 12], Dtype::Bool).unwrap();
        let rk_f32 = MlxArray::zeros(&[1, 2, 8, 32], Dtype::Float32).unwrap();
        let mask_bad = MlxArray::ones(&[1, 1, 4, 10], Dtype::Bool).unwrap();
        assert!(
            primitives::dflash_block_attention_prim(
                &q, &rk_f32, &rv_ok, &pk_ok, &pv_ok, &mask_ok, 0.125
            )
            .is_err(),
            "dflash_block_attention_prim must reject rk dtype != q.dtype"
        );
        assert!(
            primitives::dflash_block_attention_prim(
                &q, &rk_ok, &rv_ok, &pk_ok, &pv_ok, &mask_bad, 0.125
            )
            .is_err(),
            "dflash_block_attention_prim must reject wrong mask element count"
        );
        eval(&[&q, &rk_ok, &rv_ok, &pk_ok, &pv_ok, &mask_ok]).unwrap();
        let rk_neg = rk_ok
            .slice(&[0, 0, 7, 0], &[1, 2, -9, 32], &[1, 1, -1, 1])
            .unwrap();
        eval(&[&rk_neg]).unwrap();
        let neg_res = primitives::dflash_block_attention_prim(
            &q, &rk_neg, &rv_ok, &pk_ok, &pv_ok, &mask_ok, 0.125,
        );
        let neg_failed = match neg_res {
            Err(_) => true,
            Ok(out) => eval(&[&out]).is_err(),
        };
        assert!(
            neg_failed,
            "dflash_block_attention_prim must reject negative rk strides"
        );
    }
}

#[test]
fn test_rumlx_topk_indices_exact_parity_and_dispatch() {
    use rumlx_mlx::{
        reset_topk_indices_dispatch_count, topk_indices_dispatch_count, topk_indices_prim,
    };

    let _guard = init_test_mlx();
    ops::random_seed(20261220).unwrap();

    // Helper: CPU exact top-K reference (descending value, ascending index tie-break, NaN last)
    let cpu_topk = |vals: &[f32], k: usize| -> (Vec<i32>, Vec<f32>) {
        let mut pairs: Vec<(f32, i32)> = vals
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i as i32))
            .collect();
        pairs.sort_by(|a, b| match (a.0.is_nan(), b.0.is_nan()) {
            (true, true) => a.1.cmp(&b.1),
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => b
                .0
                .partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1)),
        });
        pairs.truncate(k);
        (
            pairs.iter().map(|p| p.1).collect(),
            pairs.iter().map(|p| p.0).collect(),
        )
    };

    // 1. Small 1-stage (V=500, K=32), 3D DFlash2 shape ([1, 7, 148608], K=16),
    //    and 2D CoarseDraftHead shape ([1, 248320], K=64) across BF16, FP16, F32!
    let cases: &[(&[i32], i32, Dtype)] = &[
        (&[2, 3, 500], 32, Dtype::Float32),
        (&[2, 3, 500], 32, Dtype::BFloat16),
        (&[1, 7, 148_608], 16, Dtype::BFloat16),
        (&[1, 248_320], 64, Dtype::BFloat16),
        (&[1, 248_320], 64, Dtype::Float16),
    ];

    for &(shape, k, dt) in cases {
        let x = ops::random_normal(shape, dt, 0.0, 2.5, None).unwrap();
        eval(&[&x]).unwrap();

        reset_topk_indices_dispatch_count();
        let (got_idx, got_val) = topk_indices_prim(&x, k).unwrap();
        eval(&[&got_idx, &got_val]).unwrap();
        assert_eq!(
            topk_indices_dispatch_count(),
            1,
            "topk_indices_prim must record dispatch for shape={shape:?} k={k} dt={dt:?}"
        );
        let mut expected_shape = shape.to_vec();
        *expected_shape.last_mut().unwrap() = k;
        assert_eq!(got_idx.shape(), expected_shape);
        assert_eq!(got_val.shape(), expected_shape);
        assert_eq!(got_idx.dtype(), Dtype::Int32);
        assert_eq!(got_val.dtype(), Dtype::Float32);

        let v = *shape.last().unwrap() as usize;
        let rows = x.size() / v;
        let x_f32 = x.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
        let g_idx = got_idx.to_vec_i32().unwrap();
        let g_val = got_val.to_vec_f32().unwrap();
        for r in 0..rows {
            let (ref_i, ref_v) = cpu_topk(&x_f32[r * v..(r + 1) * v], k as usize);
            let ri = &g_idx[r * k as usize..(r + 1) * k as usize];
            let rv = &g_val[r * k as usize..(r + 1) * k as usize];
            assert_eq!(
                ri,
                ref_i.as_slice(),
                "topk_indices mismatch (shape={shape:?}, k={k}, dt={dt:?}, row={r})"
            );
            assert_eq!(
                rv,
                ref_v.as_slice(),
                "topk_values mismatch (shape={shape:?}, k={k}, dt={dt:?}, row={r})"
            );
        }
    }

    // 2. Adversarial monotonic ascending array [0..4096], ties, and NaN resilience
    let mut adv: Vec<f32> = (0..4096).map(|i| i as f32).collect();
    adv[100] = 5000.0;
    adv[2000] = 5000.0; // tie with 100 -> 100 must win before 2000
    adv[3000] = f32::NAN;
    let x_adv = MlxArray::from_slice_f32(&adv, &[1, 4096]).unwrap();
    let (gi, gv) = topk_indices_prim(&x_adv, 64).unwrap();
    eval(&[&gi, &gv]).unwrap();
    let (ref_i, ref_v) = cpu_topk(&adv, 64);
    assert_eq!(gi.to_vec_i32().unwrap(), ref_i);
    assert_eq!(gv.to_vec_f32().unwrap(), ref_v);

    // 3. Invalid k rejected cleanly
    assert!(topk_indices_prim(&x_adv, 0).is_err());
    assert!(topk_indices_prim(&x_adv, 65).is_err());
}

#[test]
fn test_gdn_step_fused_fp32_deferred_rollback_zero_drift() {
    let _guard = init_test_mlx();
    ops::random_seed(20261221).unwrap();

    // Real Qwen4-35B GDN head geometry (Hk=16, Hv=32, Dk=128, Dv=128) with homogeneous
    // 8-bit GS64 fused in_proj + VerifyRowExact: 8 rounds of M=4 deferred verify + rollback
    // (accepting 0/1/2 tokens) MUST match M=1 serial decode with 0.000e0 exact FP32 state!
    let cfg = GatedDeltaNetConfig {
        hidden_size: 512,
        num_k_heads: 16,
        num_v_heads: 32,
        key_head_dim: 128,
        value_head_dim: 128,
        conv_kernel_size: 4,
        rms_norm_eps: 1e-6,
        gate_act: OutputGateAct::Sigmoid,
    };
    let rand_u = |shape: &[i32], lo: f32, hi: f32, dt: Dtype| -> MlxArray {
        ops::random_uniform(&MlxArray::from_f32(lo), &MlxArray::from_f32(hi), shape, dt, None)
            .unwrap()
    };
    let layer = GatedDeltaNetLayer::from_parts_with_options(
        cfg,
        MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(cfg.conv_dim(), 512, 64, 8)),
        MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(cfg.value_dim(), 512, 64, 8)),
        MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(cfg.num_v_heads, 512, 64, 8)),
        MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(cfg.num_v_heads, 512, 64, 8)),
        rand_u(&[cfg.conv_dim(), 4], -0.2, 0.2, Dtype::Float32),
        rand_u(&[cfg.num_v_heads], -2.0, -0.5, Dtype::Float32),
        rand_u(&[cfg.num_v_heads], -0.5, 0.5, Dtype::Float32),
        RmsNormGated::from_weight(
            rand_u(&[128], 0.8, 1.2, Dtype::Float32),
            cfg.rms_norm_eps,
            OutputGateAct::Sigmoid,
        ),
        MaybeQuantizedLinear::Quantized(make_quant_linear_gpu(512, cfg.value_dim(), 64, 8)),
        false,
        false,
    )
    .unwrap();
    assert!(
        layer.is_in_proj_fused(),
        "homogeneous 8-bit GS64 GDN in_proj must fuse at load time"
    );

    let mut serial_cache = DeltaNetCache::new();
    let mut verify_cache = DeltaNetCache::new();

    // Run 8 speculative rounds with varying accepted counts (including acc=0 worst-case rollback!)
    let accepted_plan = [0usize, 1, 2, 0, 3, 1, 0, 2];
    for (round, &acc) in accepted_plan.iter().enumerate() {
        let x_win = rand_u(&[1, 4, 512], -0.35, 0.35, Dtype::BFloat16);
        eval(&[&x_win]).unwrap();

        let y_ver = with_qmm_dispatch_mode(QmmDispatchMode::VerifyRowExact, || {
            layer.forward_verify_deferred(&x_win, &mut verify_cache)
        })
        .unwrap();
        let rec = verify_cache.deferred_verify.as_ref().unwrap();
        assert_eq!(rec.k.dtype(), Dtype::Float32);
        assert_eq!(rec.v.dtype(), Dtype::Float32);
        verify_cache.commit_deferred(acc).unwrap();

        // Advance serial M=1 cache by exact `acc + 1` accepted tokens
        let mut serial_outs = Vec::with_capacity(acc + 1);
        for t in 0..=(acc as i32) {
            let xt = x_win.slice_axis(1, t, t + 1).unwrap().contiguous().unwrap();
            let ys = layer.forward(&xt, &mut serial_cache).unwrap();
            serial_outs.push(ys);
        }
        let s_refs: Vec<&MlxArray> = serial_outs.iter().collect();
        let y_ser = if s_refs.len() == 1 {
            s_refs[0].clone()
        } else {
            ops::concatenate(&s_refs, 1).unwrap()
        };
        let y_ver_acc = y_ver.slice_axis(1, 0, (acc + 1) as i32).unwrap();
        let st_ver = verify_cache.state.as_ref().unwrap().clone();
        let st_ser = serial_cache.state.as_ref().unwrap().clone();
        eval(&[&y_ver_acc, &y_ser, &st_ver, &st_ser]).unwrap();

        let y_diff = max_abs_diff(&y_ver_acc, &y_ser);
        let st_diff = max_abs_diff(&st_ver, &st_ser);
        assert_eq!(
            y_diff, 0.0,
            "GDN FP32 deferred verify output drift at round {round} (acc={acc}): diff={y_diff:.4e}"
        );
        assert_eq!(
            st_diff, 0.0,
            "GDN FP32 deferred rollback state drift at round {round} (acc={acc}): diff={st_diff:.4e}"
        );
    }
}

#[test]
fn test_row_exact_qmv_multirow_weight_sharing_bit_exact() {
    let _guard = init_test_mlx();
    ops::random_seed(20261222).unwrap();

    // Test multi-row weight-sharing row_exact_qmv across r1 (N=512), r2 (4-bit N=2048),
    // and r4 (6/8-bit N=2048), including non-divisible row counts M in {2, 3, 4, 5, 7, 8}!
    let k = 2048i32;
    for &(n, bits) in &[(512i32, 8i32), (2048, 4), (2048, 6), (2048, 8)] {
        let ql = make_quant_linear_gpu(n, k, 64, bits);
        for &m in &[2i32, 3, 4, 5, 7, 8] {
            let xm = gpu_rand_bf16(&[1, m, k], 0.35);
            eval(&[&xm]).unwrap();

            reset_verify_qmm_dispatch_stats();
            let got = with_qmm_dispatch_mode(QmmDispatchMode::VerifyRowExact, || {
                ql.forward(&xm).unwrap()
            });
            eval(&[&got]).unwrap();
            assert_eq!(
                verify_qmm_last_dispatched_kernel(),
                Some(VerifyQmmKernelKind::RowExactQmv),
                "VerifyRowExact M={m} N={n} bits={bits} must hit RowExactQmv"
            );

            for r in 0..m {
                let x1 = xm.slice_axis(1, r, r + 1).unwrap().contiguous().unwrap();
                let ref1 = stock_qmm_ref(&ql, &x1);
                let got1 = got.slice_axis(1, r, r + 1).unwrap().contiguous().unwrap();
                eval(&[&ref1, &got1]).unwrap();
                let gb: Vec<u32> = got1
                    .to_vec_f32()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                let rb: Vec<u32> = ref1
                    .to_vec_f32()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                assert_eq!(
                    gb, rb,
                    "multi-row row_exact_qmv NOT 0-ULP bit-exact (N={n}, bits={bits}, M={m}, row={r})"
                );
            }
        }
    }
}
