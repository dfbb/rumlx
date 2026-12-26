use std::path::Path;
use std::sync::Mutex;

use rumlx_core::{GraphNode, ModelGraphSpec, TraceRegistry};
use rumlx_mlx::kernels::{
    fused_gated_delta_step, fused_gated_delta_step_with_trace, gated_delta_recurrence_ops,
};
use rumlx_mlx::{
    ArraysCache, DeltaNetCache, Dtype, GatedDeltaNetConfig, GatedDeltaNetLayer, KvCache, Linear,
    LinearWeightKind, MaybeQuantizedLinear, MlxArray, MlxGpuExecutor, MoeLayer, OutputGateAct,
    QuantMode, QuantizedKvCache, RmsNorm, RmsNormConfig, RmsNormGated, SafetensorsLoader,
    SwitchGlu, SwitchLinear, clear_cache, current_metallib_path,
    device_recommended_max_working_set_size, embedded_metallib_sha256, eval, fast,
    init_embedded_mlx_runtime, is_nax_available, metal_is_available, ops,
};

static MLX_TEST_LOCK: Mutex<()> = Mutex::new(());

fn init_test_mlx() -> std::sync::MutexGuard<'static, ()> {
    let guard = MLX_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_embedded_mlx_runtime(None, None).expect("init_embedded_mlx_runtime failed");
    guard
}

fn max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
    let diff = a.sub(b).unwrap().abs().unwrap().max_all().unwrap();
    diff.item_f32().unwrap()
}

#[test]
fn test_embedded_metallib_injection_runs_matmul() {
    let _guard = MLX_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // Must be called BEFORE any MLX device/stream/tensor API.
    let extracted = init_embedded_mlx_runtime(None, None).expect("init_embedded_mlx_runtime");

    assert!(
        extracted.is_file(),
        "extracted metallib missing at {}",
        extracted.display()
    );
    let sha = embedded_metallib_sha256();
    assert!(
        extracted.to_string_lossy().contains(&sha),
        "extracted path {} should include sha256 {sha}",
        extracted.display()
    );
    assert!(
        extracted.to_string_lossy().contains("Library/Caches/rumlx/metallib")
            || extracted.to_string_lossy().contains("rumlx/metallib"),
        "unexpected extracted path: {}",
        extracted.display()
    );
    let file_len = std::fs::metadata(&extracted).unwrap().len() as usize;
    assert_eq!(file_len, mlx_sys::MLX_METALLIB_BYTES.len());
    assert_eq!(
        current_metallib_path().unwrap(),
        extracted.to_string_lossy()
    );

    assert!(metal_is_available(), "Metal backend must be available");
    let wired = device_recommended_max_working_set_size();
    assert!(wired > 0, "recommendedMaxWorkingSetSize must be > 0");
    println!(
        "MLX metallib={} ({} bytes), recommendedMaxWorkingSetSize={} GiB, nax_available={}",
        extracted.display(),
        file_len,
        wired / (1024 * 1024 * 1024),
        is_nax_available()
    );

    // Run real GPU matmul: [[1, 2, 3], [4, 5, 6]] @ [[7, 8], [9, 10], [11, 12]]
    let a = MlxArray::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let b = MlxArray::from_slice_f32(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0], &[3, 2]).unwrap();
    let c = a.matmul(&b).unwrap();
    eval(&[&c]).unwrap();
    assert_eq!(c.shape(), vec![2, 2]);
    let vals = c.to_vec_f32().unwrap();
    let expected = [58.0f32, 64.0, 139.0, 154.0];
    for (got, exp) in vals.iter().zip(expected.iter()) {
        assert!(
            (got - exp).abs() < 1e-4,
            "matmul mismatch: got {got}, expected {exp}"
        );
    }

    // Verify atomic extraction into a fresh isolated temporary directory as well
    let tmp = tempfile::tempdir().expect("tempdir");
    let isolated = rumlx_mlx::extract_embedded_metallib_to(tmp.path()).expect("isolated extract");
    assert!(isolated.is_file());
    assert_eq!(
        std::fs::metadata(&isolated).unwrap().len() as usize,
        mlx_sys::MLX_METALLIB_BYTES.len()
    );

    // Verify M5 Max Metal 4 NAX is NOT disabled when running on Apple M5/M6 macOS 26.2+.
    if rumlx_core::read_chip_name().contains("M5") || rumlx_core::read_chip_name().contains("M6") {
        assert!(
            is_nax_available(),
            "Metal 4 NAX must remain enabled on M5/M6 Mac!"
        );
    }
}

#[test]
fn test_rmsnorm_vs_rmsnorm_gated_no_double_plus_one() {
    let _guard = init_test_mlx();

    let x_vals = [1.0f32, -2.0, 3.0, -4.0];
    let x = MlxArray::from_slice_f32(&x_vals, &[1, 4]).unwrap();
    let rms = ((1.0 + 4.0 + 9.0 + 16.0) / 4.0_f32 + 1e-6).sqrt();
    let expected_unit: Vec<f32> = x_vals.iter().map(|v| v / rms).collect();

    // 1. Qwen4 zero_centered_unshifted=true with raw weight 0.0 -> effective scale 1.0
    let w_zero = MlxArray::zeros(&[4], Dtype::Float32).unwrap();
    let qwen4_norm = RmsNorm::from_weight(w_zero, RmsNormConfig::qwen4(1e-6, None)).unwrap();
    let y_qwen4 = qwen4_norm.forward(&x).unwrap().to_vec_f32().unwrap();
    for (got, exp) in y_qwen4.iter().zip(expected_unit.iter()) {
        assert!((got - exp).abs() < 1e-4, "qwen4 zero-centered mismatch: {got} vs {exp}");
    }

    // 2. Fish Drama 3 pre-shifted F32 (zero_centered_unshifted=false, compute_f32=true)
    //    with weight 1.0 -> MUST produce scale 1.0 (NOT 2.0!), preserving BF16 input dtype
    let x_bf16 = x.astype(Dtype::BFloat16).unwrap();
    let w_one = MlxArray::ones(&[4], Dtype::Float32).unwrap();
    let fish_norm =
        RmsNorm::from_weight(w_one.clone(), RmsNormConfig::fish_drama3_f32(1e-6)).unwrap();
    let y_fish_arr = fish_norm.forward(&x_bf16).unwrap();
    assert_eq!(y_fish_arr.dtype(), Dtype::BFloat16);
    let y_fish = y_fish_arr.to_vec_f32().unwrap();
    for (got, exp) in y_fish.iter().zip(expected_unit.iter()) {
        assert!(
            (got - exp).abs() < 2e-2,
            "fish_drama3 pre-shifted norm mismatch (double +1 bug?): got {got}, expected {exp}"
        );
    }

    // 3. Grouped RMSNorm (group_size = Some(2)) normalizes each 2-element group independently
    let x_grp = MlxArray::from_slice_f32(&[3.0, 4.0, 0.0, 2.0], &[1, 4]).unwrap();
    let w_grp_zero = MlxArray::zeros(&[4], Dtype::Float32).unwrap();
    let grp_norm =
        RmsNorm::from_weight(w_grp_zero, RmsNormConfig::qwen4(1e-6, Some(2))).unwrap();
    let y_grp = grp_norm.forward(&x_grp).unwrap().to_vec_f32().unwrap();
    let rms0 = ((9.0 + 16.0) / 2.0_f32 + 1e-6).sqrt();
    let rms1 = ((0.0 + 4.0) / 2.0_f32 + 1e-6).sqrt();
    let exp_grp = [3.0 / rms0, 4.0 / rms0, 0.0 / rms1, 2.0 / rms1];
    for (got, exp) in y_grp.iter().zip(exp_grp.iter()) {
        assert!((got - exp).abs() < 1e-4, "grouped rmsnorm mismatch: {got} vs {exp}");
    }

    // 4. Independent 1-centered RmsNormGated (NEVER +1) for BOTH Sigmoid and Silu
    let z_vals = [0.5f32, -0.5, 1.5, -1.0];
    let z = MlxArray::from_slice_f32(&z_vals, &[1, 4]).unwrap();

    let gated_sig = RmsNormGated::from_weight(w_one.clone(), 1e-6, OutputGateAct::Sigmoid);
    let y_sig = gated_sig.forward(&x, &z).unwrap().to_vec_f32().unwrap();
    for i in 0..4 {
        let sig = 1.0 / (1.0 + (-z_vals[i]).exp());
        let exp = expected_unit[i] * sig;
        assert!(
            (y_sig[i] - exp).abs() < 1e-4,
            "RmsNormGated(Sigmoid) mismatch at {i}: got {}, expected {exp}",
            y_sig[i]
        );
    }

    let gated_silu = RmsNormGated::from_weight(w_one, 1e-6, OutputGateAct::Silu);
    let y_silu = gated_silu.forward(&x, &z).unwrap().to_vec_f32().unwrap();
    for i in 0..4 {
        let silu = z_vals[i] / (1.0 + (-z_vals[i]).exp());
        let exp = expected_unit[i] * silu;
        assert!(
            (y_silu[i] - exp).abs() < 1e-4,
            "RmsNormGated(Silu) mismatch at {i}: got {}, expected {exp}",
            y_silu[i]
        );
    }
}

#[test]
fn test_deltanet_speculative_rollback_matches_clean_prefix() {
    let _guard = init_test_mlx();
    ops::random_seed(1234).unwrap();

    let cfg = GatedDeltaNetConfig {
        hidden_size: 16,
        num_k_heads: 2,
        num_v_heads: 4,
        key_head_dim: 4,
        value_head_dim: 4,
        conv_kernel_size: 4,
        rms_norm_eps: 1e-6,
        gate_act: OutputGateAct::Sigmoid,
    };
    let layer = GatedDeltaNetLayer::new(cfg).unwrap();

    // Input sequence of 6 tokens: prefix [0..2], verify window [2..5] (len 3), next token [4..5]
    let x = ops::random_normal(&[1, 6, 16], Dtype::Float32, 0.0, 1.0, None).unwrap();

    // Clean run on first 4 tokens [0..4]
    let mut clean_cache = DeltaNetCache::new();
    let _y_clean_4 = layer
        .forward(&x.slice_axis(1, 0, 4).unwrap(), &mut clean_cache)
        .unwrap();
    assert_eq!(clean_cache.step, 4);

    // Speculative run: 2 prefix tokens [0..2], then verify window of 3 tokens [2..5],
    // accept `accepted = 1` draft token -> retains 2 + (1 + 1) = 4 tokens!
    let mut spec_cache = DeltaNetCache::new();
    let _y_prefix = layer
        .forward(&x.slice_axis(1, 0, 2).unwrap(), &mut spec_cache)
        .unwrap();
    assert_eq!(spec_cache.step, 2);

    let _y_verify = layer
        .forward_with_snapshot(&x.slice_axis(1, 2, 5).unwrap(), &mut spec_cache, true)
        .unwrap();
    assert_eq!(spec_cache.step, 5);

    spec_cache.rollback(1).unwrap();
    assert_eq!(spec_cache.step, 4);

    let state_diff = max_abs_diff(
        clean_cache.state.as_ref().unwrap(),
        spec_cache.state.as_ref().unwrap(),
    );
    let conv_diff = max_abs_diff(
        clean_cache.conv_state.as_ref().unwrap(),
        spec_cache.conv_state.as_ref().unwrap(),
    );
    assert!(
        state_diff < 1e-4,
        "DeltaNet rollback state mismatch: {state_diff}"
    );
    assert!(
        conv_diff < 1e-4,
        "DeltaNet rollback conv_state mismatch: {conv_diff}"
    );

    // Advance one more token [4..5] on both caches and compare outputs
    let tok5 = x.slice_axis(1, 4, 5).unwrap();
    let y_clean_next = layer.forward(&tok5, &mut clean_cache).unwrap();
    let y_spec_next = layer.forward(&tok5, &mut spec_cache).unwrap();
    let out_diff = max_abs_diff(&y_clean_next, &y_spec_next);
    assert!(
        out_diff < 1e-4,
        "DeltaNet post-rollback output mismatch: {out_diff}"
    );
}

#[test]
fn test_fused_deltanet_metal_kernel_matches_ops_reference() {
    let _guard = init_test_mlx();
    ops::random_seed(2026).unwrap();

    // Dk = 64 (multiple of 32) triggers the custom Metal kernel in kernels/deltanet_step.metal
    let (b, t, hk, hv, dk, dv) = (1, 5, 2, 4, 64, 64);
    let q = ops::random_normal(&[b, t, hk, dk], Dtype::Float32, 0.0, 0.25, None).unwrap();
    let k = ops::random_normal(&[b, t, hk, dk], Dtype::Float32, 0.0, 0.25, None).unwrap();
    let v = ops::random_normal(&[b, t, hv, dv], Dtype::Float32, 0.0, 0.5, None).unwrap();
    let decay = ops::sigmoid(
        &ops::random_normal(&[b, t, hv], Dtype::Float32, 1.5, 0.3, None).unwrap(),
    )
    .unwrap();
    let beta = ops::sigmoid(
        &ops::random_normal(&[b, t, hv], Dtype::Float32, 0.0, 0.5, None).unwrap(),
    )
    .unwrap();
    let state = ops::random_normal(&[b, hv, dv, dk], Dtype::Float32, 0.0, 0.1, None).unwrap();

    let (y_kernel, st_kernel) =
        fused_gated_delta_step(&q, &k, &v, &decay, &beta, &state).unwrap();
    let (y_ops, st_ops, _) =
        gated_delta_recurrence_ops(&q, &k, &v, &decay, &beta, &state, false).unwrap();

    let y_diff = max_abs_diff(&y_kernel, &y_ops);
    let st_diff = max_abs_diff(&st_kernel, &st_ops);
    assert!(y_diff < 1e-4, "fused Metal kernel y diff = {y_diff}");
    assert!(st_diff < 1e-4, "fused Metal kernel state diff = {st_diff}");
}

#[test]
fn test_quant_loader_inspects_real_cohere_mixed_dtypes() {
    let _guard = init_test_mlx();

    let model_path =
        Path::new("/Volumes/DFBBDISK/ai/local/models/cohere-transcribe-2.0-8bit/model.safetensors");
    assert!(
        model_path.is_file(),
        "real test model missing at {}",
        model_path.display()
    );

    let loader = SafetensorsLoader::open(model_path).expect("SafetensorsLoader::open");

    // 1. Encoder depthwise conv weight MUST be detected as dense BF16 (NOT quantized)
    let conv_kind = loader
        .inspect_linear("model.encoder.layers.0.conv.depthwise_conv")
        .expect("inspect conv.depthwise_conv");
    match conv_kind {
        LinearWeightKind::Dense {
            dtype,
            shape,
            has_bias,
        } => {
            assert_eq!(dtype, Dtype::BFloat16);
            assert_eq!(shape, vec![1280, 9, 1]);
            assert!(has_bias);
        }
        other => panic!("expected Dense BF16 for encoder conv weight, got {other:?}"),
    }

    // 2. Encoder attention q_proj MUST be detected as 8-bit affine group_size=64
    let q_proj_kind = loader
        .inspect_linear("model.encoder.layers.0.self_attn.q_proj")
        .expect("inspect self_attn.q_proj");
    match q_proj_kind {
        LinearWeightKind::Quantized {
            bits,
            group_size,
            mode,
            has_biases,
            ..
        } => {
            assert_eq!(bits, 8);
            assert_eq!(group_size, 64);
            assert_eq!(mode, QuantMode::Affine);
            assert!(has_biases);
        }
        other => panic!("expected 8-bit affine Quantized for q_proj, got {other:?}"),
    }

    // 3. Load the real quantized linear and run a forward pass on GPU
    let q_proj = loader
        .load_linear("model.encoder.layers.0.self_attn.q_proj")
        .expect("load q_proj");
    assert!(q_proj.is_quantized());
    assert_eq!(q_proj.in_features(), 1280);
    assert_eq!(q_proj.out_features(), 1280);

    let x = MlxArray::ones(&[1, 4, 1280], Dtype::BFloat16).unwrap();
    let y = q_proj.forward(&x).unwrap();
    eval(&[&y]).unwrap();
    assert_eq!(y.shape(), vec![1, 4, 1280]);
    let vals = y.to_vec_f32().unwrap();
    assert!(vals.iter().all(|v| v.is_finite()));
    clear_cache().unwrap();
}

#[test]
fn test_core_ops_caches_moe_trace_and_gpu_executor() {
    let _guard = init_test_mlx();
    ops::random_seed(77).unwrap();

    // 1. MlxGpuExecutor runs tasks cleanly on its dedicated single GPU thread
    let exec = MlxGpuExecutor::spawn();
    let sum_val = exec
        .run(|| {
            let a = MlxArray::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[4])?;
            let b = a.silu()?.add(&a.gelu()?)?;
            let s = b.sum_axis(0, false)?;
            s.item_f32()
        })
        .unwrap();
    assert!(sum_val.is_finite() && sum_val > 0.0);

    // 2. Conv1d / Conv2d / Conv3d / ConvTranspose1d / FFT roundtrip
    let c1_in = MlxArray::ones(&[1, 8, 4], Dtype::Float32).unwrap();
    let c1_w = MlxArray::ones(&[6, 3, 4], Dtype::Float32).unwrap();
    let c1_out = ops::conv1d(&c1_in, &c1_w, 1, 1, 1, 1).unwrap();
    assert_eq!(c1_out.shape(), vec![1, 8, 6]);

    let c2_in = MlxArray::ones(&[1, 4, 4, 3], Dtype::Float32).unwrap();
    let c2_w = MlxArray::ones(&[5, 3, 3, 3], Dtype::Float32).unwrap();
    let c2_out = ops::conv2d(&c2_in, &c2_w, (1, 1), (1, 1), (1, 1), 1).unwrap();
    assert_eq!(c2_out.shape(), vec![1, 4, 4, 5]);

    let c3_in = MlxArray::ones(&[1, 2, 4, 4, 2], Dtype::Float32).unwrap();
    let c3_w = MlxArray::ones(&[3, 1, 3, 3, 2], Dtype::Float32).unwrap();
    let c3_out = ops::conv3d(&c3_in, &c3_w, (1, 1, 1), (0, 1, 1), (1, 1, 1), 1).unwrap();
    assert_eq!(c3_out.shape(), vec![1, 2, 4, 4, 3]);

    let ct1_in = MlxArray::ones(&[1, 4, 4], Dtype::Float32).unwrap();
    let ct1_w = MlxArray::ones(&[6, 4, 4], Dtype::Float32).unwrap();
    let ct1_out = ops::conv_transpose1d(&ct1_in, &ct1_w, 2, 1, 1, 0, 1).unwrap();
    assert_eq!(ct1_out.shape(), vec![1, 8, 6]);

    let sig = MlxArray::from_slice_f32(&[1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0], &[8]).unwrap();
    let spec = ops::fft_rfft(&sig, 8, -1).unwrap();
    let recon = ops::fft_irfft(&spec, 8, -1).unwrap();
    assert!(max_abs_diff(&sig, &recon) < 1e-4);

    // 3. Fast RoPE + SDPA + KvCache & QuantizedKvCache + ArraysCache
    let q = ops::random_normal(&[1, 4, 3, 64], Dtype::Float32, 0.0, 0.5, None).unwrap();
    let k = ops::random_normal(&[1, 2, 3, 64], Dtype::Float32, 0.0, 0.5, None).unwrap();
    let v = ops::random_normal(&[1, 2, 3, 64], Dtype::Float32, 0.0, 0.5, None).unwrap();
    let q_r = fast::rope(&q, 64, false, Some(10000.0), 1.0, 0, None).unwrap();
    let k_r = fast::rope(&k, 64, false, Some(10000.0), 1.0, 0, None).unwrap();

    let mut kv = KvCache::with_step(8);
    let (k_all, v_all) = kv.update_and_fetch(&k_r, &v).unwrap();
    assert_eq!(kv.offset, 3);
    let attn = fast::scaled_dot_product_attention(
        &q_r,
        &k_all,
        &v_all,
        1.0 / 8.0,
        "causal",
        None,
        None,
    )
    .unwrap();
    assert_eq!(attn.shape(), vec![1, 4, 3, 64]);

    let mut kv_snap = kv.deep_copy().unwrap();
    kv.trim(1);
    assert_eq!(kv.offset, 2);
    assert_eq!(kv_snap.offset, 3);
    kv_snap.reset();
    assert_eq!(kv_snap.offset, 0);

    let mut qkv = QuantizedKvCache::new(64, 8);
    let (qk_deq, qv_deq) = qkv.update_and_fetch_dequantized(&k_r, &v).unwrap();
    assert!(max_abs_diff(&k_r, &qk_deq) < 0.05);
    assert!(max_abs_diff(&v, &qv_deq) < 0.05);

    let mut ac = ArraysCache::new(2);
    ac.set(0, MlxArray::ones(&[2, 2], Dtype::Float32).unwrap())
        .unwrap();
    let ac_copy = ac.deep_copy().unwrap();
    assert_eq!(ac_copy.get(0).unwrap().shape(), vec![2, 2]);

    // 4. QuantizedLinear accuracy vs dense Linear
    let dense = Linear::new(128, 64, true).unwrap();
    let quant = dense.quantize(64, 8, QuantMode::Affine).unwrap();
    let x_lin = ops::random_normal(&[2, 5, 128], Dtype::Float32, 0.0, 0.5, None).unwrap();
    let y_dense = dense.forward(&x_lin).unwrap();
    let y_quant = quant.forward(&x_lin).unwrap();
    assert!(max_abs_diff(&y_dense, &y_quant) < 0.05);

    // 5. MoeLayer (quantized SwitchLinear via gather_qmm) + TraceRegistry post-eval hook
    let num_experts = 8;
    let top_k = 2;
    let d_model = 64;
    let d_inter = 64;
    let w_gate_dense =
        ops::random_normal(&[num_experts, d_inter, d_model], Dtype::Float32, 0.0, 0.1, None)
            .unwrap();
    let (wg_q, wg_s, wg_b) = ops::quantize(&w_gate_dense, Some(64), Some(8), "affine").unwrap();
    let sw = SwitchGlu {
        gate_proj: SwitchLinear::from_quantized(
            wg_q.clone(),
            wg_s.clone(),
            wg_b.clone(),
            64,
            8,
            QuantMode::Affine,
        ),
        up_proj: SwitchLinear::from_quantized(
            wg_q.clone(),
            wg_s.clone(),
            wg_b.clone(),
            64,
            8,
            QuantMode::Affine,
        ),
        down_proj: SwitchLinear::from_quantized(wg_q, wg_s, wg_b, 64, 8, QuantMode::Affine),
    };
    let moe = MoeLayer::from_parts(
        num_experts,
        top_k,
        true,
        MaybeQuantizedLinear::Dense(Linear::new(d_model, num_experts, false).unwrap()),
        sw,
        None,
        None,
    );

    // Batch size enough to trigger sorted gather_qmm path (1 * 40 * 2 = 80 >= 64)
    let x_moe = ops::random_normal(&[1, 40, d_model], Dtype::Float32, 0.0, 0.5, None).unwrap();
    let moe_out = moe.forward_with_indices(&x_moe).unwrap();
    eval(&[&moe_out.hidden, &moe_out.topk_indices]).unwrap();
    assert_eq!(moe_out.hidden.shape(), vec![1, 40, d_model]);

    let spec = ModelGraphSpec {
        model_id: "test-moe".into(),
        arch: "qwen4_moe".into(),
        nodes: vec![GraphNode {
            id: 0,
            label: "Layer 0 MoE".into(),
            stage: "decoder".into(),
            layer_idx: Some(0),
            layer_type: "moe".into(),
            num_experts: Some(num_experts as usize),
            top_k: Some(top_k as usize),
        }],
        edges: vec![],
    };
    let trace = TraceRegistry::new(spec);

    // Tracing OFF -> no counts recorded
    MoeLayer::record_post_eval_experts(&trace, 0, &moe_out.topk_indices).unwrap();
    let snap_off = trace.snapshot();
    assert_eq!(snap_off.expert_counts[&0].iter().sum::<u64>(), 0);

    // Tracing ON -> exact 40 * 2 = 80 expert activations recorded
    trace.set_expert_tracing(true);
    MoeLayer::record_post_eval_experts(&trace, 0, &moe_out.topk_indices).unwrap();
    let snap_on = trace.snapshot();
    assert_eq!(snap_on.expert_counts[&0].iter().sum::<u64>(), 80);
}

#[test]
fn test_fused_deltanet_trace_kernel_and_layer_rollback_precision() {
    let _guard = init_test_mlx();
    ops::random_seed(2027).unwrap();

    // 1. Direct kernel accuracy check vs op-by-op reference for both single-batch Dk=64
    //    and multi-batch Qwen4 head dims (B=2, Dk=128, Dv=128, T=6 <= 8).
    for &(b, t, hk, hv, dk, dv) in &[(1, 4, 2, 4, 64, 64), (2, 6, 2, 4, 128, 128)] {
        let q = ops::random_normal(&[b, t, hk, dk], Dtype::Float32, 0.0, 0.2, None).unwrap();
        let k = ops::random_normal(&[b, t, hk, dk], Dtype::Float32, 0.0, 0.2, None).unwrap();
        let v = ops::random_normal(&[b, t, hv, dv], Dtype::Float32, 0.0, 0.5, None).unwrap();
        let decay = ops::sigmoid(
            &ops::random_normal(&[b, t, hv], Dtype::Float32, 1.5, 0.3, None).unwrap(),
        )
        .unwrap();
        let beta = ops::sigmoid(
            &ops::random_normal(&[b, t, hv], Dtype::Float32, 0.0, 0.5, None).unwrap(),
        )
        .unwrap();
        let state = ops::random_normal(&[b, hv, dv, dk], Dtype::Float32, 0.0, 0.1, None).unwrap();

        let (y_k, st_k, trace_k) =
            fused_gated_delta_step_with_trace(&q, &k, &v, &decay, &beta, &state).unwrap();
        let (y_ops, st_ops, steps_ops) =
            gated_delta_recurrence_ops(&q, &k, &v, &decay, &beta, &state, true).unwrap();

        assert_eq!(trace_k.shape(), vec![b, t, hv, dv, dk]);
        let y_diff = max_abs_diff(&y_k, &y_ops);
        let st_diff = max_abs_diff(&st_k, &st_ops);
        assert!(y_diff < 1e-4, "trace kernel y diff = {y_diff} for shape ({b},{t},{dk})");
        assert!(st_diff < 1e-4, "trace kernel final state diff = {st_diff} for shape ({b},{t},{dk})");

        for (step_idx, ref_st) in steps_ops.iter().enumerate() {
            let got_st = trace_k
                .slice_axis(1, step_idx as i32, (step_idx + 1) as i32)
                .unwrap()
                .squeeze_axis(1)
                .unwrap();
            let diff = max_abs_diff(&got_st, ref_st);
            assert!(
                diff < 1e-4,
                "trace kernel state_trace[{step_idx}] diff = {diff} for shape ({b},{t},{dk})"
            );
        }
    }

    // 2. Full GatedDeltaNetLayer with Dk=64 (multiple of 32) and verify window L=4 (<= 8)
    //    MUST take the fused Metal `state_trace` path and roll back cleanly for ALL accepted in 0..4!
    let cfg = GatedDeltaNetConfig {
        hidden_size: 64,
        num_k_heads: 1,
        num_v_heads: 2,
        key_head_dim: 64,
        value_head_dim: 64,
        conv_kernel_size: 4,
        rms_norm_eps: 1e-6,
        gate_act: OutputGateAct::Sigmoid,
    };
    let layer = GatedDeltaNetLayer::new(cfg).unwrap();
    let x = ops::random_normal(&[1, 8, 64], Dtype::Float32, 0.0, 0.5, None).unwrap();

    for accepted in 0usize..4 {
        let retain_total = 3 + (accepted + 1); // prefix=3 + retained=(accepted+1)
        let mut clean_cache = DeltaNetCache::new();
        let _ = layer
            .forward(&x.slice_axis(1, 0, retain_total as i32).unwrap(), &mut clean_cache)
            .unwrap();

        let mut spec_cache = DeltaNetCache::new();
        let _ = layer
            .forward(&x.slice_axis(1, 0, 3).unwrap(), &mut spec_cache)
            .unwrap();
        let _ = layer
            .forward_with_snapshot(&x.slice_axis(1, 3, 7).unwrap(), &mut spec_cache, true)
            .unwrap();

        assert!(
            spec_cache
                .speculative_snapshot
                .as_ref()
                .and_then(|s| s.state_trace.as_ref())
                .is_some(),
            "capture_snapshot with L=4 <= 8 and Dk=64 must use fused Metal state_trace kernel"
        );

        spec_cache.rollback(accepted).unwrap();
        assert_eq!(spec_cache.step, retain_total as i32);

        let st_diff = max_abs_diff(
            clean_cache.state.as_ref().unwrap(),
            spec_cache.state.as_ref().unwrap(),
        );
        let cv_diff = max_abs_diff(
            clean_cache.conv_state.as_ref().unwrap(),
            spec_cache.conv_state.as_ref().unwrap(),
        );
        assert!(
            st_diff < 1e-4,
            "fused trace rollback (accepted={accepted}) state diff = {st_diff}"
        );
        assert!(
            cv_diff < 1e-4,
            "fused trace rollback (accepted={accepted}) conv diff = {cv_diff}"
        );

        let next_tok = x.slice_axis(1, retain_total as i32, (retain_total + 1) as i32).unwrap();
        let y_clean = layer.forward(&next_tok, &mut clean_cache).unwrap();
        let y_spec = layer.forward(&next_tok, &mut spec_cache).unwrap();
        let out_diff = max_abs_diff(&y_clean, &y_spec);
        assert!(
            out_diff < 1e-4,
            "fused trace post-rollback (accepted={accepted}) output diff = {out_diff}"
        );
    }
}

#[test]
fn test_kv_cache_collect_eval_arrays_and_physical_max_capacity() {
    let _guard = init_test_mlx();

    // 1. KvCache collect_eval_arrays & hard physical capacity enforcement
    let mut kv = KvCache::with_step(16).with_max_capacity(12);
    {
        let mut arrs = Vec::new();
        kv.collect_eval_arrays(&mut arrs);
        assert!(arrs.is_empty());
    }

    let k8 = MlxArray::ones(&[1, 2, 8, 64], Dtype::Float32).unwrap();
    let v8 = MlxArray::ones(&[1, 2, 8, 64], Dtype::Float32).unwrap();
    let _ = kv.update_and_fetch(&k8, &v8).unwrap();
    assert_eq!(kv.offset, 8);
    assert_eq!(kv.capacity(), 12, "allocated buffer must be clamped to max_capacity=12");

    {
        let mut arrs = Vec::new();
        kv.collect_eval_arrays(&mut arrs);
        assert_eq!(arrs.len(), 2);
        eval(&arrs).unwrap();
    }

    // Writing 4 more tokens reaches exact limit 12 -> OK
    let k4 = MlxArray::ones(&[1, 2, 4, 64], Dtype::Float32).unwrap();
    let v4 = MlxArray::ones(&[1, 2, 4, 64], Dtype::Float32).unwrap();
    let _ = kv.update_and_fetch(&k4, &v4).unwrap();
    assert_eq!(kv.offset, 12);

    // Writing 1 more token exceeds max_capacity=12 -> MUST fail before mutating cache
    let k1 = MlxArray::ones(&[1, 2, 1, 64], Dtype::Float32).unwrap();
    let v1 = MlxArray::ones(&[1, 2, 1, 64], Dtype::Float32).unwrap();
    assert!(kv.update_and_fetch(&k1, &v1).is_err());
    assert_eq!(kv.offset, 12);
    assert_eq!(kv.capacity(), 12);

    // 2. QuantizedKvCache collect_eval_arrays & hard physical capacity enforcement
    let mut qkv = QuantizedKvCache::new(64, 4).with_max_capacity(10);
    {
        let mut q_arrs = Vec::new();
        qkv.collect_eval_arrays(&mut q_arrs);
        assert!(q_arrs.is_empty());
    }

    let _ = qkv.update_and_fetch_quantized(&k8, &v8).unwrap();
    assert_eq!(qkv.offset, 8);
    assert_eq!(qkv.capacity(), 10);
    {
        let mut q_arrs = Vec::new();
        qkv.collect_eval_arrays(&mut q_arrs);
        assert_eq!(
            q_arrs.len(),
            6,
            "affine QuantizedKvCache has K/V weight+scales+biases (6 arrays)"
        );
        eval(&q_arrs).unwrap();
    }

    // Writing 4 more tokens (8 + 4 = 12 > 10) -> MUST fail cleanly before writing
    assert!(qkv.update_and_fetch_quantized(&k4, &v4).is_err());
    assert_eq!(qkv.offset, 8);
    assert_eq!(qkv.capacity(), 10);
}

struct EnvRestoreGuard {
    key: &'static str,
    prev: Option<String>,
}

impl EnvRestoreGuard {
    fn set(key: &'static str, val: &str) -> Self {
        let prev = std::env::var(key).ok();
        // SAFETY: serialized by `MLX_TEST_LOCK` in this integration test binary.
        unsafe { std::env::set_var(key, val) };
        Self { key, prev }
    }
}

impl Drop for EnvRestoreGuard {
    fn drop(&mut self) {
        // SAFETY: serialized by `MLX_TEST_LOCK` in this integration test binary.
        unsafe {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

#[test]
fn test_mlx_v0325_nvfp4_mxfp8_global_scale_and_window_sdpa() {
    use rumlx_mlx::{QuantizedLinear, SwitchLinear};

    let _guard = init_test_mlx();
    ops::random_seed(2026).unwrap();

    // 1. QuantMode::Nvfp4 with scalar F32 global_scale (quantize / dequantize / QuantizedLinear)
    let w = ops::random_normal(&[32, 64], Dtype::Float32, 0.0, 0.25, None).unwrap();
    let gs = w.abs().unwrap().max_all().unwrap().astype(Dtype::Float32).unwrap();
    let (w_q, w_s, w_b) = ops::quantize_with_global_scale(
        &w,
        Some(16),
        Some(4),
        QuantMode::Nvfp4.as_str(),
        Some(&gs),
    )
    .unwrap();
    assert!(w_b.is_none(), "nvfp4 must not emit biases");
    assert_eq!(w_s.dtype(), Dtype::UInt8);

    let w_hat = ops::dequantize_with_global_scale(
        &w_q,
        &w_s,
        None,
        Some(16),
        Some(4),
        QuantMode::Nvfp4.as_str(),
        Some(&gs),
        Some(Dtype::Float32),
    )
    .unwrap();
    let x = ops::random_normal(&[4, 64], Dtype::Float32, 0.0, 1.0, None).unwrap();
    let y_ref = x.matmul(&w_hat.transpose().unwrap()).unwrap();

    let ql = QuantizedLinear::from_parts_with_global_scale(
        w_q.clone(),
        w_s.clone(),
        None,
        None,
        Some(gs.clone()),
        16,
        4,
        QuantMode::Nvfp4,
    );
    assert!(ql.global_scale.is_some());
    let y_ql = ql.forward(&x).unwrap();
    let diff_ql = max_abs_diff(&y_ql, &y_ref);
    assert!(
        diff_ql < 1e-2,
        "Nvfp4 QuantizedLinear with global_scale mismatch: max_abs_diff={diff_ql}"
    );

    // 2. [E] F32 gather_qmm_with_global_scale & SwitchLinear::Quantized (no double scaling!)
    let num_experts = 4i32;
    let mut exp_wq = Vec::new();
    let mut exp_ws = Vec::new();
    let mut exp_gs = Vec::new();
    let mut exp_what = Vec::new();
    for e in 0..num_experts {
        let factor = [1.0f32, 2.0, 4.0, 8.0][e as usize];
        let we = ops::random_normal(&[32, 64], Dtype::Float32, 0.0, 0.25 * factor, None).unwrap();
        let gse = we
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .astype(Dtype::Float32)
            .unwrap();
        let (qe, se, _) = ops::quantize_with_global_scale(
            &we,
            Some(16),
            Some(4),
            QuantMode::Nvfp4.as_str(),
            Some(&gse),
        )
        .unwrap();
        let he = ops::dequantize_with_global_scale(
            &qe,
            &se,
            None,
            Some(16),
            Some(4),
            QuantMode::Nvfp4.as_str(),
            Some(&gse),
            Some(Dtype::Float32),
        )
        .unwrap();
        exp_wq.push(qe);
        exp_ws.push(se);
        exp_gs.push(gse);
        exp_what.push(he);
    }
    let wq_refs: Vec<&MlxArray> = exp_wq.iter().collect();
    let ws_refs: Vec<&MlxArray> = exp_ws.iter().collect();
    let gs_refs: Vec<&MlxArray> = exp_gs.iter().collect();
    let wh_refs: Vec<&MlxArray> = exp_what.iter().collect();
    let bank_wq = ops::stack(&wq_refs, 0).unwrap();
    let bank_ws = ops::stack(&ws_refs, 0).unwrap();
    let bank_gs = ops::stack(&gs_refs, 0).unwrap();
    let bank_wh = ops::stack(&wh_refs, 0).unwrap();
    assert_eq!(bank_gs.shape(), vec![num_experts]);

    let x_moe = ops::random_normal(&[3, 1, 64], Dtype::Float32, 0.0, 1.0, None).unwrap();
    let rhs_idx = MlxArray::from_slice_u32(&[3, 0, 2], &[3]).unwrap();
    let y_gqmm = ops::gather_qmm_with_global_scale(
        &x_moe,
        &bank_wq,
        &bank_ws,
        None,
        None,
        Some(&rhs_idx),
        true,
        Some(16),
        Some(4),
        QuantMode::Nvfp4.as_str(),
        Some(&bank_gs),
        false,
    )
    .unwrap();
    let sw = SwitchLinear::from_quantized_with_global_scale(
        bank_wq.clone(),
        bank_ws.clone(),
        None,
        Some(bank_gs.clone()),
        16,
        4,
        QuantMode::Nvfp4,
    );
    let y_sw = sw.apply(&x_moe, &rhs_idx, false).unwrap();

    let gathered_w = ops::take_axis(&bank_wh, &rhs_idx, 0).unwrap();
    let y_moe_ref = x_moe.matmul(&gathered_w.swapaxes(-1, -2).unwrap()).unwrap();
    let diff_gqmm = max_abs_diff(&y_gqmm, &y_moe_ref);
    let diff_sw = max_abs_diff(&y_sw, &y_moe_ref);
    assert!(
        diff_gqmm < 1e-2,
        "gather_qmm_with_global_scale mismatch: max_abs_diff={diff_gqmm}"
    );
    assert!(
        diff_sw < 1e-2,
        "SwitchLinear::Quantized Nvfp4 global_scale mismatch (double scale?): max_abs_diff={diff_sw}"
    );

    // 3. QuantMode::Mxfp8 (gs=32, bits=8, global_scale=None)
    let w_mx = ops::random_normal(&[32, 64], Dtype::Float32, 0.0, 0.5, None).unwrap();
    let (mx_q, mx_s, mx_b) = ops::quantize_with_global_scale(
        &w_mx,
        Some(32),
        Some(8),
        QuantMode::Mxfp8.as_str(),
        None,
    )
    .unwrap();
    assert!(mx_b.is_none());
    let mx_hat = ops::dequantize_with_global_scale(
        &mx_q,
        &mx_s,
        None,
        Some(32),
        Some(8),
        QuantMode::Mxfp8.as_str(),
        None,
        Some(Dtype::Float32),
    )
    .unwrap();
    let ql_mx = QuantizedLinear::from_parts(
        mx_q.clone(),
        mx_s.clone(),
        None,
        None,
        32,
        8,
        QuantMode::Mxfp8,
    );
    assert!(ql_mx.global_scale.is_none());
    let y_mx = ql_mx.forward(&x).unwrap();
    let y_mx_ref = x.matmul(&mx_hat.transpose().unwrap()).unwrap();
    let diff_mx = max_abs_diff(&y_mx, &y_mx_ref);
    assert!(
        diff_mx < 1e-2,
        "Mxfp8 QuantizedLinear mismatch: max_abs_diff={diff_mx}"
    );

    // 4. SafetensorsLoader detection of gs=16 (Nvfp4 + .global_scale) and gs=32,bits=8 (Mxfp8)
    eval(&[&w_q, &w_s, &gs, &mx_q, &mx_s, &bank_wq, &bank_ws, &bank_gs]).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let st_path = tmp.path().join("model.safetensors");
    let cfg_path = tmp.path().join("config.json");
    // Mixed config: default nvfp4 while mx_layer is mxfp8 without per-module override
    std::fs::write(
        &cfg_path,
        r#"{"quantization": {"group_size": 16, "bits": 4, "mode": "nvfp4"}}"#,
    )
    .unwrap();

    let wq_bytes: Vec<u8> = w_q
        .to_vec_u32()
        .unwrap()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let ws_bytes = w_s.to_vec_u8().unwrap();
    let gs_bytes: Vec<u8> = gs
        .reshape(&[1])
        .unwrap()
        .to_vec_f32()
        .unwrap()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mxq_bytes: Vec<u8> = mx_q
        .to_vec_u32()
        .unwrap()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mxs_bytes = mx_s.to_vec_u8().unwrap();
    let bwq_bytes: Vec<u8> = bank_wq
        .to_vec_u32()
        .unwrap()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bws_bytes = bank_ws.to_vec_u8().unwrap();
    let bgs_bytes: Vec<u8> = bank_gs
        .to_vec_f32()
        .unwrap()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    let wq_shape: Vec<usize> = w_q.shape().iter().map(|&d| d as usize).collect();
    let ws_shape: Vec<usize> = w_s.shape().iter().map(|&d| d as usize).collect();
    let mxq_shape: Vec<usize> = mx_q.shape().iter().map(|&d| d as usize).collect();
    let mxs_shape: Vec<usize> = mx_s.shape().iter().map(|&d| d as usize).collect();
    let bwq_shape: Vec<usize> = bank_wq.shape().iter().map(|&d| d as usize).collect();
    let bws_shape: Vec<usize> = bank_ws.shape().iter().map(|&d| d as usize).collect();

    let views = [
        (
            "nv_layer.weight",
            safetensors::tensor::TensorView::new(
                safetensors::Dtype::U32,
                wq_shape,
                &wq_bytes,
            )
            .unwrap(),
        ),
        (
            "nv_layer.scales",
            safetensors::tensor::TensorView::new(
                safetensors::Dtype::U8,
                ws_shape,
                &ws_bytes,
            )
            .unwrap(),
        ),
        (
            "nv_layer.global_scale",
            safetensors::tensor::TensorView::new(
                safetensors::Dtype::F32,
                vec![1],
                &gs_bytes,
            )
            .unwrap(),
        ),
        (
            "mx_layer.weight",
            safetensors::tensor::TensorView::new(
                safetensors::Dtype::U32,
                mxq_shape,
                &mxq_bytes,
            )
            .unwrap(),
        ),
        (
            "mx_layer.scales",
            safetensors::tensor::TensorView::new(
                safetensors::Dtype::U8,
                mxs_shape,
                &mxs_bytes,
            )
            .unwrap(),
        ),
        (
            "moe.experts.weight",
            safetensors::tensor::TensorView::new(
                safetensors::Dtype::U32,
                bwq_shape,
                &bwq_bytes,
            )
            .unwrap(),
        ),
        (
            "moe.experts.scales",
            safetensors::tensor::TensorView::new(
                safetensors::Dtype::U8,
                bws_shape,
                &bws_bytes,
            )
            .unwrap(),
        ),
        (
            "moe.experts.global_scale",
            safetensors::tensor::TensorView::new(
                safetensors::Dtype::F32,
                vec![num_experts as usize],
                &bgs_bytes,
            )
            .unwrap(),
        ),
    ];
    let serialized = safetensors::serialize(views, None).unwrap();
    std::fs::write(&st_path, serialized).unwrap();

    let loader = SafetensorsLoader::open(tmp.path()).unwrap();
    match loader.inspect_linear("nv_layer").unwrap() {
        LinearWeightKind::Quantized {
            bits,
            group_size,
            mode,
            has_biases,
            has_global_scale,
            ..
        } => {
            assert_eq!(bits, 4);
            assert_eq!(group_size, 16);
            assert_eq!(mode, QuantMode::Nvfp4);
            assert!(!has_biases);
            assert!(has_global_scale);
        }
        other => panic!("expected Nvfp4 for nv_layer, got {other:?}"),
    }
    match loader.inspect_linear("mx_layer").unwrap() {
        LinearWeightKind::Quantized {
            bits,
            group_size,
            mode,
            has_biases,
            has_global_scale,
            ..
        } => {
            assert_eq!(bits, 8);
            assert_eq!(group_size, 32);
            assert_eq!(mode, QuantMode::Mxfp8);
            assert!(!has_biases);
            assert!(!has_global_scale);
        }
        other => panic!("expected Mxfp8 for mx_layer, got {other:?}"),
    }

    let loaded_nv = loader.load_linear("nv_layer").unwrap();
    let diff_loaded_nv = max_abs_diff(&loaded_nv.forward(&x).unwrap(), &y_ref);
    assert!(diff_loaded_nv < 1e-2, "loaded nv_layer diff={diff_loaded_nv}");

    let loaded_mx = loader.load_linear("mx_layer").unwrap();
    let diff_loaded_mx = max_abs_diff(&loaded_mx.forward(&x).unwrap(), &y_mx_ref);
    assert!(diff_loaded_mx < 1e-2, "loaded mx_layer diff={diff_loaded_mx}");

    let loaded_sw = loader.load_switch_linear("moe.experts").unwrap();
    let diff_loaded_sw = max_abs_diff(&loaded_sw.apply(&x_moe, &rhs_idx, false).unwrap(), &y_moe_ref);
    assert!(diff_loaded_sw < 1e-2, "loaded SwitchLinear nvfp4 diff={diff_loaded_sw}");

    // 5. fast::scaled_dot_product_attention_ex with window_size = Some(4)
    let (b, h, l, d) = (1i32, 2i32, 12i32, 64i32);
    let q = ops::random_normal(&[b, h, l, d], Dtype::Float32, 0.0, 0.5, None).unwrap();
    let k = ops::random_normal(&[b, h, l, d], Dtype::Float32, 0.0, 0.5, None).unwrap();
    let v = ops::random_normal(&[b, h, l, d], Dtype::Float32, 0.0, 0.5, None).unwrap();
    let scale = (d as f32).powf(-0.5);

    let y_win = fast::scaled_dot_product_attention_ex(
        &q,
        &k,
        &v,
        scale,
        "causal",
        None,
        None,
        Some(4),
        false,
    )
    .unwrap();

    // Reference: explicit causal + sliding window mask (0 <= i - j < 4)
    let mut mask_vals = vec![-1e9f32; (l * l) as usize];
    for i in 0..l {
        for j in 0..l {
            if j <= i && (i - j) < 4 {
                mask_vals[(i * l + j) as usize] = 0.0;
            }
        }
    }
    let mask_arr = MlxArray::from_slice_f32(&mask_vals, &[1, 1, l, l]).unwrap();
    let y_win_ref = fast::scaled_dot_product_attention(
        &q,
        &k,
        &v,
        scale,
        "array",
        Some(&mask_arr),
        None,
    )
    .unwrap();
    let diff_win = max_abs_diff(&y_win, &y_win_ref);
    assert!(
        diff_win < 1e-4,
        "window_size=4 SDPA mismatch: max_abs_diff={diff_win}"
    );
}

#[test]
fn test_mlx_nax_enabled_on_m5_with_macos15_deployment_target_and_disable_override() {
    use rumlx_mlx::{CompiledFn, kernels, metallib, runtime};

    let _guard = init_test_mlx();

    // 1. All 3 embedded metallibs extracted with valid non-empty SHA-256 & exact sizes
    let inv = metallib::ensure_all_metallibs_loaded().expect("ensure_all_metallibs_loaded");
    for art in [&inv.mlx, &inv.rumlx_mlx_base, &inv.rumlx_mlx_nax] {
        assert_eq!(
            art.sha256.len(),
            64,
            "metallib {} sha256 must be 64 hex chars",
            art.name
        );
        assert!(art.bytes > 0, "metallib {} must be non-empty", art.name);
        assert!(
            art.path.is_file(),
            "metallib {} missing at {}",
            art.name,
            art.path.display()
        );
        assert_eq!(
            std::fs::metadata(&art.path).unwrap().len() as usize,
            art.bytes,
            "metallib {} on-disk size mismatch",
            art.name
        );
    }

    // 2. On Apple M5/M6 host: BOTH independent has_metal4_nax() and native is_nax_available() are true
    let chip = rumlx_core::read_chip_name();
    let is_m5_or_newer = chip.contains("M5") || chip.contains("M6");
    if is_m5_or_newer {
        assert!(
            runtime::has_metal4_nax(),
            "independent host Metal 4 NAX probe must be true on {chip}"
        );
        assert!(
            runtime::is_nax_available(),
            "native MLX mlx::core::metal::is_nax_available() must be true on {chip} even with deployment_target=15.0"
        );
    }

    // 3. C++ RumlxMetalPrimitive smoke add on base metallib (including non-contiguous input!)
    let a = MlxArray::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let b = MlxArray::from_slice_f32(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], &[2, 3]).unwrap();
    let a_t = a.transpose().unwrap(); // non-contiguous [3, 2]
    let b_t = b.transpose().unwrap();
    let expected_t = a_t.add(&b_t).unwrap();

    let base_out = kernels::smoke_add_explicit(&a_t, &b_t, false).unwrap();
    assert!(
        max_abs_diff(&base_out, &expected_t) < 1e-6,
        "RumlxMetalPrimitive base smoke_add mismatch"
    );

    if is_m5_or_newer {
        let nax_out = kernels::smoke_add_explicit(&a_t, &b_t, true).unwrap();
        assert!(
            max_abs_diff(&nax_out, &expected_t) < 1e-6,
            "RumlxMetalPrimitive NAX smoke_add mismatch"
        );
    }

    // 4. CompiledFn integration (shapeless=true exercises output_shapes + is_equivalent inside mlx_compile)
    let compiled = CompiledFn::new(true, |inputs: &[MlxArray]| {
        let scaled = inputs[0].mul(&MlxArray::from_f32(2.0))?;
        let sum = kernels::smoke_add(&scaled, &inputs[1])?;
        sum.add(&MlxArray::from_f32(1.0)).map(|y| vec![y])
    })
    .unwrap();
    let c_out = &compiled.call(&[&a, &b]).unwrap()[0];
    let c_ref = a
        .mul(&MlxArray::from_f32(2.0))
        .unwrap()
        .add(&b)
        .unwrap()
        .add(&MlxArray::from_f32(1.0))
        .unwrap();
    assert!(
        max_abs_diff(c_out, &c_ref) < 1e-6,
        "RumlxMetalPrimitive inside CompiledFn mismatch"
    );
    // Re-invoke compiled graph on a different shape to verify shapeless output_shapes()!
    let a2 = MlxArray::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[4, 2]).unwrap();
    let b2 = MlxArray::from_slice_f32(&[8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], &[4, 2]).unwrap();
    let c_out2 = &compiled.call(&[&a2, &b2]).unwrap()[0];
    let c_ref2 = a2
        .mul(&MlxArray::from_f32(2.0))
        .unwrap()
        .add(&b2)
        .unwrap()
        .add(&MlxArray::from_f32(1.0))
        .unwrap();
    assert!(
        max_abs_diff(c_out2, &c_ref2) < 1e-6,
        "RumlxMetalPrimitive shapeless CompiledFn second-shape mismatch"
    );

    // 5. RUMLX_FORCE_DISABLE_NAX=1 override forces has_metal4_nax() == false & safe base fallback
    {
        let _disable_guard = EnvRestoreGuard::set("RUMLX_FORCE_DISABLE_NAX", "1");
        assert!(
            !runtime::has_metal4_nax(),
            "RUMLX_FORCE_DISABLE_NAX=1 must force has_metal4_nax() == false"
        );
        let fallback_out = kernels::smoke_add(&a, &b).unwrap();
        assert!(
            max_abs_diff(&fallback_out, &a.add(&b).unwrap()) < 1e-6,
            "smoke_add fallback under RUMLX_FORCE_DISABLE_NAX=1 mismatch"
        );
    }
    if is_m5_or_newer {
        assert!(
            runtime::has_metal4_nax(),
            "has_metal4_nax() must restore to true after removing RUMLX_FORCE_DISABLE_NAX"
        );
    }
}

#[test]
fn test_inkling2_situ_interleaved_unsigned_expert_bounds_guard() {
    use rumlx_mlx::kernels::inkling2 as models;

    let _guard = init_test_mlx();
    // 3 routes, I = 4 (interleaved width = 8), num_experts = 2
    let w13 = MlxArray::from_slice_f32(
        &[
            1.5, 2.0, -0.5, 1.0, 0.7, 0.8, 1.2, -0.4, // route 0: valid expert 1
            1.5, 2.0, -0.5, 1.0, 0.7, 0.8, 1.2, -0.4, // route 1: -1i32 -> 0xFFFFFFFFu32 (OOB!)
            1.5, 2.0, -0.5, 1.0, 0.7, 0.8, 1.2, -0.4, // route 2: 2u32 == num_experts (OOB!)
        ],
        &[3, 8],
    )
    .unwrap();
    let global_scale = MlxArray::from_slice_f32(&[2688.0, 2688.0], &[2]).unwrap();
    let inds_i32 = MlxArray::from_slice_i32(&[1, -1, 2], &[3]).unwrap();

    let out_i32 = models::inkling2_situ_interleaved(
        &w13,
        Some(&global_scale),
        Some(&inds_i32),
        4.0,
        25.0,
        true,
    )
    .unwrap();
    eval(&[&out_i32]).unwrap();
    let vals = out_i32.to_vec_f32().unwrap();
    assert_eq!(vals.len(), 12);
    // Route 0 (expert 1, scale = 1.0) must be non-zero finite SiTU output.
    assert!(vals[0].is_finite() && vals[0].abs() > 0.1, "route 0 expected non-zero, got {:?}", &vals[0..4]);
    // Routes 1 (-1 -> 0xFFFFFFFF) and 2 (== num_experts) MUST clamp gs = 0.0 -> SiTU(0, 0) == 0.0.
    for (idx, &v) in vals[4..12].iter().enumerate() {
        assert_eq!(
            v, 0.0,
            "OOB expert route element {idx} must be exact 0.0 (no signed int OOB read), got {v}"
        );
    }

    // Also test explicit UInt32 `0xFFFFFFFF` directly.
    let inds_u32 = MlxArray::from_slice_u32(&[0, u32::MAX, 999], &[3]).unwrap();
    let out_u32 = models::inkling2_situ_interleaved(
        &w13,
        Some(&global_scale),
        Some(&inds_u32),
        4.0,
        25.0,
        false,
    )
    .unwrap();
    eval(&[&out_u32]).unwrap();
    let vals_u = out_u32.to_vec_f32().unwrap();
    assert!(vals_u[0].is_finite() && vals_u[0].abs() > 0.1);
    for (idx, &v) in vals_u[4..12].iter().enumerate() {
        assert_eq!(v, 0.0, "U32 u32::MAX/999 route element {idx} must be 0.0, got {v}");
    }
}

#[test]
fn test_safetensors_native_fp8_e4m3_and_e8m0_loading_and_metadata() {
    use safetensors::tensor::{Dtype as StDtype, TensorView};
    use tempfile::TempDir;

    let _guard = init_test_mlx();

    // Direct Dtype::from_safetensors support
    assert_eq!(Dtype::from_safetensors(StDtype::F8_E4M3).unwrap(), Dtype::UInt8);
    assert_eq!(Dtype::from_safetensors(StDtype::F8_E8M0).unwrap(), Dtype::UInt8);

    // Roundtrip through SafetensorsLoader preserving exact bit patterns & raw_dtype metadata
    let tmp = TempDir::new().unwrap();
    let shard_path = tmp.path().join("model.safetensors");
    let e4m3_bytes: Vec<u8> = vec![0x38, 0x3C, 0x40, 0xBC, 0x00, 0x7E, 0xFE, 0x20];
    let e8m0_bytes: Vec<u8> = vec![127, 128, 126, 120];
    let views = vec![
        (
            "layer.weight",
            TensorView::new(StDtype::F8_E4M3, vec![2, 4], &e4m3_bytes).unwrap(),
        ),
        (
            "layer.scales",
            TensorView::new(StDtype::F8_E8M0, vec![2, 2], &e8m0_bytes).unwrap(),
        ),
    ];
    let raw = safetensors::serialize(views, None).unwrap();
    std::fs::write(&shard_path, raw).unwrap();

    let loader = SafetensorsLoader::open(&shard_path).unwrap();
    let w_meta = loader.tensor_meta("layer.weight").unwrap();
    assert_eq!(w_meta.dtype, Dtype::UInt8);
    assert_eq!(w_meta.raw_dtype, StDtype::F8_E4M3);
    assert!(w_meta.is_fp8_e4m3());
    assert!(!w_meta.is_fp8_e8m0());

    let s_meta = loader.tensor_meta("layer.scales").unwrap();
    assert_eq!(s_meta.dtype, Dtype::UInt8);
    assert_eq!(s_meta.raw_dtype, StDtype::F8_E8M0);
    assert!(s_meta.is_fp8_e8m0());
    assert!(!s_meta.is_fp8_e4m3());

    let w_arr = loader.load_tensor("layer.weight").unwrap();
    let s_arr = loader.load_tensor("layer.scales").unwrap();
    eval(&[&w_arr, &s_arr]).unwrap();
    assert_eq!(w_arr.dtype(), Dtype::UInt8);
    assert_eq!(w_arr.shape(), vec![2, 4]);
    assert_eq!(w_arr.to_vec_u8().unwrap(), e4m3_bytes);
    assert_eq!(s_arr.dtype(), Dtype::UInt8);
    assert_eq!(s_arr.shape(), vec![2, 2]);
    assert_eq!(s_arr.to_vec_u8().unwrap(), e8m0_bytes);
}

#[test]
fn test_gpu_sample_with_density_fallback_returns_exact_full_log_density() {
    use rumlx_mlx::kernels::{GpuSamplingConfig, gpu_sample_with_density};

    let _guard = init_test_mlx();
    // Use top_k = 0 to force the general fallback path (lines 904-923) with penalties + top_p + temp.
    let logits = MlxArray::from_slice_f32(&[2.5, 1.2, 0.4, -0.8, -2.0, 0.9, -1.5, 1.8], &[1, 8])
        .unwrap();
    let hist = MlxArray::from_slice_i32(&[0, 7, 0], &[3]).unwrap();
    let cfg = GpuSamplingConfig {
        temperature: 0.7,
        top_k: 0,
        top_p: 0.85,
        min_p: 0.05,
        min_tokens_to_keep: 1,
        repetition_penalty: 1.2,
        presence_penalty: 0.1,
        frequency_penalty: 0.05,
    };
    let key = ops::random_key(42).unwrap();
    let res = gpu_sample_with_density(&logits, Some(&hist), &cfg, Some(&key)).unwrap();
    assert!(res.topk_ids.is_none());
    assert!(res.topk_log_density.is_none());
    let full_ld = res
        .full_log_density
        .expect("fallback stochastic sampling must return exact full_log_density");
    eval(&[&res.tokens, &full_ld]).unwrap();
    assert_eq!(full_ld.shape(), vec![1, 8]);
    let probs = ops::exp(&full_ld).unwrap();
    eval(&[&probs]).unwrap();
    let p_vec = probs.to_vec_f32().unwrap();
    let sum: f32 = p_vec.iter().sum();
    assert!(
        (sum - 1.0).abs() < 1e-5,
        "full_log_density exp must normalize to 1.0, got {sum} ({p_vec:?})"
    );
    let tok = res.tokens.item_u32().unwrap() as usize;
    assert!(
        p_vec[tok] > 0.0,
        "sampled token {tok} must have positive probability under returned full_log_density ({p_vec:?})"
    );
}
