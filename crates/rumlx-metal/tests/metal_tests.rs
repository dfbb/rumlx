use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use half::{bf16, f16};
use rumlx_metal::{
    AvMp4Writer, BASE_METALLIB_BYTES, BufferSlice, Conv2dConfig, DEFAULT_HADAMARD_SEED,
    FragmentLayout, GateResAdalnConfig, GemmEpilogue, GemmOutputDtype, HadamardInputDtype,
    HadamardQuantMode, LoraTensorPatch, MetalBuffer, MetalBufferPool, MetalContext, MetalError,
    NAX_METALLIB_BYTES, PurgeableState, SafetensorsIndex, SsdBlockStreamer, StorageMode,
    StreamerConfig, VsaAttentionDtype, VsaScratch, VsaTilePlan, W8A8NaxTile,
    audio_add_scaled_f32, audio_alias_free_snake_f32, audio_causal_conv1d_im2col_f32,
    audio_clip_f32, audio_conv_transpose1d_col2im_f32, audio_snake_beta_f32, base_metallib_sha256,
    bf16_vae_ops, cast_bf16_to_f16_offset, cast_f32_to_bf16, cast_f32_to_f16_offset,
    causal_gqa_attention_bf16, causal_gqa_attention_f16, fc1_swiglu_hadamard_q8_nax,
    fc1_swiglu_int8, flash_attention_dense_bf16, flash_attention_dense_f16,
    flash_attention_dense_f32, flash_attention_dense_m31, flash_attention_dense_qk8,
    fwht_256_inplace, gate_residual_adaln_hadamard_q8, gated_residual_bf16, gated_residual_f16,
    gated_residual_f32, gelu_approx_bf16, gelu_approx_f16, gelu_approx_f32, gemm_bf16_nax_typed,
    gemm_bf16_nax_typed_sliced, gemm_fp16_mps, gemm_fp16_to_f32_mps, gemm_w4a8_nax,
    gemm_w4a8_nax_typed, gemm_w8a8_nax, gemm_w8a8_nax_splitk, gemm_w8a8_nax_with_tile,
    hadamard_quantize_weights_i8_gpu, hadamard_rotate_quant_i8, hadamard_rotate_weights_bf16_i8,
    hadamard_rotate_weights_i4, hadamard_rotate_weights_i8, hadamard_sign, layernorm_silu_bf16,
    layernorm_silu_f16, layernorm_silu_f32, nax_metallib_sha256, probe_hardware_profile,
    probe_metal_device, probe_mp4, qkv_int8_split_qknorm_rope, qkv_split_rope_vit,
    quantize_qk_int8, quantize_weights_i4_gpu, recommended_split_k, rgb_f32_to_nv12_buf,
    rms_norm_f16, rms_norm_f32_to_bf16, rms_norm_f32_to_f16, rope_f16, rope_f32, swiglu_f16,
    swiglu_f32_to_bf16, swiglu_f32_to_f16, swiglu_split_bf16, swiglu_split_f16,
    swiglu_split_f32_to_bf16, swiglu_split_f32_to_f16, video_blend_tile_f32,
    video_temporal_crossfade_f32, video_unpatchify_bf16, video_unpatchify_f16,
    video_unpatchify_f32, vsa_attention_forward, vsa_attention_forward_bf16,
    vsa_attention_forward_f16, vsa_attention_forward_head_major, vsa_attention_forward_m31,
    vsa_attention_forward_qk8,
};

const GIB: u64 = 1024 * 1024 * 1024;

// Simple deterministic PRNG (xorshift64*) for reproducible tests.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_f32(&mut self) -> f32 {
        // Uniform in [-1.0, 1.0)
        let u = (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32;
        u * 2.0 - 1.0
    }
}

#[test]
fn test_probe_m5_max_detects_metal4_nax() {
    assert!(
        BASE_METALLIB_BYTES.len() > 64 && &BASE_METALLIB_BYTES[..4] == b"MTLB",
        "embedded rumlx_base.metallib must be a valid MTLB archive"
    );
    assert!(
        NAX_METALLIB_BYTES.len() > 64 && &NAX_METALLIB_BYTES[..4] == b"MTLB",
        "embedded rumlx_nax.metallib must be a valid MTLB archive"
    );
    assert_ne!(
        base_metallib_sha256(),
        nax_metallib_sha256(),
        "base and nax metallibs must be independently compiled libraries"
    );

    let info = probe_metal_device().expect("probe_metal_device failed");
    println!(
        "Probed Metal device: name='{}', arch_gen={}, has_metal4_nax={}, working_set={:.2} GiB",
        info.name,
        info.architecture_gen,
        info.has_metal4_nax,
        info.recommended_max_working_set_size as f64 / GIB as f64
    );
    assert!(
        info.has_metal4_nax,
        "expected Metal 4 NAX on M5 Max mac-host, got {info:?}"
    );
    assert!(
        info.architecture_gen >= 10,
        "expected Apple GPU family >= 10 on M5 Max, got {}",
        info.architecture_gen
    );
    assert!(
        info.recommended_max_working_set_size >= 64 * GIB,
        "expected recommendedMaxWorkingSetSize >= 64 GiB, got {}",
        info.recommended_max_working_set_size
    );

    let ctx = MetalContext::new().expect("MetalContext::new failed");
    assert!(ctx.has_metal4_nax());
    assert!(
        ctx.has_nax_library(),
        "rumlx_nax.metallib must be loaded when has_metal4_nax == true"
    );
}

#[test]
fn test_w8a8_nax_and_fp16_gemm_accuracy() {
    let ctx = MetalContext::new().expect("MetalContext::new failed");
    assert!(ctx.has_metal4_nax(), "M5 Max NAX required for W8A8 test");
    let mut stream = ctx.new_stream().expect("new_stream failed");

    let (m, n, k) = (64usize, 5376usize, 5376usize);
    let mut rng = Rng::new(2026_1213);

    // Scale inputs by 1/sqrt(K) so dot products have O(1) variance; inject a few outlier channels
    // to verify Hadamard-256 rotation spreads activation/weight outliers cleanly before INT8 quant.
    let inv_sqrt_k = 1.0f32 / (k as f32).sqrt();
    let mut a_f32 = vec![0.0f32; m * k];
    for row in 0..m {
        for col in 0..k {
            let mut val = rng.next_f32() * inv_sqrt_k;
            if col == 17 || col == 1029 {
                val *= 8.0; // channel outlier
            }
            a_f32[row * k + col] = val;
        }
    }
    let mut w_f32 = vec![0.0f32; n * k];
    for row in 0..n {
        for col in 0..k {
            w_f32[row * k + col] = rng.next_f32() * inv_sqrt_k;
        }
    }

    // Exact f64 CPU reference for sampled rows/cols (plus full reference via straightforward loop;
    // 64 * 5376 * 5376 = 1.85e9 MACs -> sample 16 rows x all 5376 cols or compute all 64 rows fast).
    // Wait: let's compute exact f64 reference for EVERY element across all 64 rows x 5376 cols!
    // In release/debug mode, 1.85e9 ops in debug mode takes ~10s; let's check if debug test runs fast
    // by computing exact f64 reference across ALL 64 rows on a strided/full grid: wait - let's check
    // with 64 rows x 256 deterministic columns covering all tile boundaries (0..128, 128..192, tail)
    // AND full f64 check on all 64 * 5376 elements? Actually in Rust debug mode 64*5376*5376 = 1.85B
    // unoptimized loops could take ~8s; checking 64 rows x 512 columns across every N tile (step 10)
    // is 64*512*5376 = 176M ops (<0.5s even in debug) while still executing the FULL [64, 5376] x [5376, 5376]
    // GEMM on GPU!
    let checked_cols: Vec<usize> = (0..n).step_by(11).chain([0, 127, 128, n - 1]).collect();
    let mut ref_vals = vec![0.0f64; m * checked_cols.len()];
    for r in 0..m {
        let a_row = &a_f32[r * k..(r + 1) * k];
        for (ci, &c) in checked_cols.iter().enumerate() {
            let w_row = &w_f32[c * k..(c + 1) * k];
            let mut acc = 0.0f64;
            for j in 0..k {
                acc += (a_row[j] as f64) * (w_row[j] as f64);
            }
            ref_vals[r * checked_cols.len() + ci] = acc;
        }
    }

    // ---- 1. W8A8 NAX GEMM with Hadamard-256 rotation (weights at load time, activations pre-quant) ----
    let qw = hadamard_rotate_weights_i8(&w_f32, n, k, DEFAULT_HADAMARD_SEED)
        .expect("hadamard_rotate_weights_i8 failed");
    let (w_i8_buf, sw_buf) = qw.upload(&ctx).expect("upload qw failed");

    let a_f32_buf = ctx.buffer_from_slice(&a_f32).expect("upload A failed");
    let a_i8_buf = ctx.alloc_shared(m * k).expect("alloc A_i8 failed");
    let sa_buf = ctx
        .alloc_shared(m * std::mem::size_of::<f32>())
        .expect("alloc sa failed");
    let out_w8a8_buf = ctx
        .alloc_shared(m * n * std::mem::size_of::<f32>())
        .expect("alloc out_w8a8 failed");

    hadamard_rotate_quant_i8(
        &mut stream,
        &a_f32_buf,
        HadamardInputDtype::F32,
        &a_i8_buf,
        &sa_buf,
        m,
        k,
        DEFAULT_HADAMARD_SEED,
        HadamardQuantMode::Plain,
    )
    .expect("hadamard_rotate_quant_i8 failed");

    gemm_w8a8_nax(
        &mut stream,
        &a_i8_buf,
        &sa_buf,
        &w_i8_buf,
        &sw_buf,
        &out_w8a8_buf,
        GemmOutputDtype::F32,
        m,
        n,
        k,
        &GemmEpilogue::default(),
    )
    .expect("gemm_w8a8_nax failed");
    stream.sync().expect("W8A8 NAX stream sync failed");

    let gpu_w8a8 = out_w8a8_buf.as_slice::<f32>().expect("read out_w8a8");
    let mut sq_err_i8 = 0.0f64;
    let mut sq_ref = 0.0f64;
    for r in 0..m {
        for (ci, &c) in checked_cols.iter().enumerate() {
            let got = gpu_w8a8[r * n + c] as f64;
            let expected = ref_vals[r * checked_cols.len() + ci];
            let diff = got - expected;
            sq_err_i8 += diff * diff;
            sq_ref += expected * expected;
        }
    }
    let rel_err_i8 = (sq_err_i8 / sq_ref).sqrt();
    println!("W8A8 NAX [64, 5376] x [5376, 5376] rel_err = {rel_err_i8:.6e}");
    assert!(
        rel_err_i8 < 2e-2,
        "W8A8 NAX rel_err {rel_err_i8:.6e} exceeded 2e-2"
    );

    // ---- 2. FP16 MPS GEMM on the exact same [64, 5376] x [5376, 5376] matrices ----
    let a_f16: Vec<f16> = a_f32.iter().map(|&v| f16::from_f32(v)).collect();
    let w_f16: Vec<f16> = w_f32.iter().map(|&v| f16::from_f32(v)).collect();
    let a_f16_buf = ctx.buffer_from_slice(&a_f16).expect("upload A_f16 failed");
    let w_f16_buf = ctx.buffer_from_slice(&w_f16).expect("upload W_f16 failed");
    let out_f16_buf = ctx
        .alloc_shared(m * n * std::mem::size_of::<f16>())
        .expect("alloc out_f16 failed");

    gemm_fp16_mps(&mut stream, &a_f16_buf, &w_f16_buf, &out_f16_buf, m, n, k, None)
        .expect("gemm_fp16_mps failed");
    stream.sync().expect("FP16 MPS stream sync failed");

    let gpu_f16 = out_f16_buf.as_slice::<f16>().expect("read out_f16");
    let mut sq_err_f16 = 0.0f64;
    for r in 0..m {
        for (ci, &c) in checked_cols.iter().enumerate() {
            let got = gpu_f16[r * n + c].to_f64();
            let expected = ref_vals[r * checked_cols.len() + ci];
            let diff = got - expected;
            sq_err_f16 += diff * diff;
        }
    }
    let rel_err_f16 = (sq_err_f16 / sq_ref).sqrt();
    println!("FP16 MPS [64, 5376] x [5376, 5376] rel_err = {rel_err_f16:.6e}");
    assert!(
        rel_err_f16 < 2e-3,
        "FP16 MPS rel_err {rel_err_f16:.6e} exceeded 2e-3"
    );

    // ---- 3. Bonus check: W8A8 epilogue (bias + LoRA + residual) + W4A8 grouped G=128 ----
    let (sm, sn, sk, rank) = (37usize, 192usize, 512usize, 8usize);
    let mut sa_f32 = vec![0.0f32; sm * sk];
    let mut sw_f32 = vec![0.0f32; sn * sk];
    let mut bias = vec![0.0f32; sn];
    let mut init_res = vec![0.0f32; sm * sn];
    let mut lora_t = vec![0.0f32; sm * rank];
    let mut lora_b = vec![0.0f32; sn * rank];
    for v in &mut sa_f32 {
        *v = rng.next_f32() * 0.1;
    }
    for v in &mut sw_f32 {
        *v = rng.next_f32() * 0.1;
    }
    for v in &mut bias {
        *v = rng.next_f32() * 0.05;
    }
    for v in &mut init_res {
        *v = rng.next_f32() * 0.2;
    }
    for v in &mut lora_t {
        *v = rng.next_f32() * 0.1;
    }
    for v in &mut lora_b {
        *v = rng.next_f32() * 0.1;
    }

    let q_small = hadamard_rotate_weights_i8(&sw_f32, sn, sk, DEFAULT_HADAMARD_SEED).unwrap();
    let (qw_s, sw_s) = q_small.upload(&ctx).unwrap();
    let a_s_buf = ctx.buffer_from_slice(&sa_f32).unwrap();
    let a_s_i8 = ctx.alloc_shared(sm * sk).unwrap();
    let sa_s = ctx.alloc_shared(sm * 4).unwrap();
    let bias_buf = ctx.buffer_from_slice(&bias).unwrap();
    let lt_buf = ctx.buffer_from_slice(&lora_t).unwrap();
    let lb_buf = ctx.buffer_from_slice(&lora_b).unwrap();
    let out_s = ctx.buffer_from_slice(&init_res).unwrap();

    hadamard_rotate_quant_i8(
        &mut stream,
        &a_s_buf,
        HadamardInputDtype::F32,
        &a_s_i8,
        &sa_s,
        sm,
        sk,
        DEFAULT_HADAMARD_SEED,
        HadamardQuantMode::Plain,
    )
    .unwrap();
    gemm_w8a8_nax(
        &mut stream,
        &a_s_i8,
        &sa_s,
        &qw_s,
        &sw_s,
        &out_s,
        GemmOutputDtype::F32,
        sm,
        sn,
        sk,
        &GemmEpilogue {
            bias: Some(&bias_buf),
            residual_add: true,
            gate: None,
            lora: Some((&lt_buf, &lb_buf, rank, 0.5)),
        },
    )
    .unwrap();

    // Also test W4A8 grouped G=128 on [37, 512] x [192, 512]^T
    let q4 = hadamard_rotate_weights_i4(&sw_f32, sn, sk, 128, DEFAULT_HADAMARD_SEED).unwrap();
    let (qw4, sw4) = q4.upload(&ctx).unwrap();
    let out_w4 = ctx.alloc_shared(sm * sn * 4).unwrap();
    gemm_w4a8_nax(
        &mut stream,
        &a_s_i8,
        &sa_s,
        &qw4,
        &sw4,
        &out_w4,
        sm,
        sn,
        sk,
        128,
        &GemmEpilogue::default(),
    )
    .unwrap();
    stream.sync().unwrap();

    let got_s = out_s.as_slice::<f32>().unwrap();
    let got_w4 = out_w4.as_slice::<f32>().unwrap();
    let mut se_epi = 0.0f64;
    let mut sr_epi = 0.0f64;
    let mut se_w4 = 0.0f64;
    let mut sr_w4 = 0.0f64;
    for r in 0..sm {
        for c in 0..sn {
            let mut dot = 0.0f64;
            for j in 0..sk {
                dot += sa_f32[r * sk + j] as f64 * sw_f32[c * sk + j] as f64;
            }
            let mut lr = 0.0f64;
            for j in 0..rank {
                lr += lora_t[r * rank + j] as f64 * lora_b[c * rank + j] as f64;
            }
            let exp_epi = init_res[r * sn + c] as f64 + dot + bias[c] as f64 + 0.5 * lr;
            let d1 = got_s[r * sn + c] as f64 - exp_epi;
            se_epi += d1 * d1;
            sr_epi += exp_epi * exp_epi;

            let d4 = got_w4[r * sn + c] as f64 - dot;
            se_w4 += d4 * d4;
            sr_w4 += dot * dot;
        }
    }
    let rel_epi = (se_epi / sr_epi).sqrt();
    let rel_w4 = (se_w4 / sr_w4).sqrt();
    println!("Unaligned W8A8+bias+LoRA+res rel_err = {rel_epi:.6e}, W4A8-G128 rel_err = {rel_w4:.6e}");
    assert!(rel_epi < 2e-2, "W8A8 epilogue rel_err too high: {rel_epi}");
    assert!(rel_w4 < 1.2e-1, "W4A8-G128 rel_err too high: {rel_w4}");
}

/// Exact CPU f64 VSA reference matching `3rd/mmh3/crates/mmh3-core/src/dit/vsa.rs:180-265`.
#[allow(clippy::too_many_arguments)]
fn cpu_vsa_reference(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    gate: Option<&[f32]>,
    plan: &VsaTilePlan,
    heads: usize,
    dim: usize,
    scale: f32,
    kept: usize,
) -> Vec<f32> {
    let tokens = plan.total_tokens();
    let tiles = plan.num_tiles();
    let at = |t: &[f32], tok: usize, h: usize, d: usize| t[(tok * heads + h) * dim + d] as f64;
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut output = vec![0.0f32; tokens * heads * dim];

    for h in 0..heads {
        let pool = |tensor: &[f32]| -> Vec<Vec<f64>> {
            (0..tiles)
                .map(|tile| {
                    let start = plan.tile_starts[tile] as usize;
                    let len = plan.tile_lengths[tile] as usize;
                    (0..dim)
                        .map(|d| {
                            (start..start + len)
                                .map(|tok| at(tensor, tok, h, d))
                                .sum::<f64>()
                                / len as f64
                        })
                        .collect()
                })
                .collect()
        };
        let (pq, pk, pv) = (pool(query), pool(key), pool(value));

        for (qt, q_tile) in pq.iter().enumerate() {
            let scores: Vec<f64> = pk.iter().map(|k_tile| dot(q_tile, k_tile) * scale as f64).collect();
            let scores_f32: Vec<f32> = scores.iter().map(|&s| s as f32).collect();

            // Dynamic top-K selection preserving prefix full-attention rules.
            let selected: Vec<usize> = if qt < plan.prefix_tiles || kept >= tiles - plan.prefix_tiles {
                (0..tiles).collect()
            } else {
                let mut vid: Vec<usize> = (plan.prefix_tiles..tiles).collect();
                vid.sort_by(|&l, &r| scores_f32[r].total_cmp(&scores_f32[l]).then(l.cmp(&r)));
                vid.truncate(kept);
                vid.sort_unstable();
                (0..plan.prefix_tiles).chain(vid).collect()
            };

            let max_s = scores.iter().copied().fold(f64::MIN, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - max_s).exp()).collect();
            let total_w: f64 = weights.iter().sum();
            let coarse: Vec<f64> = (0..dim)
                .map(|d| {
                    weights
                        .iter()
                        .zip(&pv)
                        .map(|(w, v_tile)| w * v_tile[d])
                        .sum::<f64>()
                        / total_w
                })
                .collect();

            let q_start = plan.tile_starts[qt] as usize;
            let q_len = plan.tile_lengths[qt] as usize;
            for tok in q_start..q_start + q_len {
                let q_row: Vec<f64> = (0..dim).map(|d| at(query, tok, h, d)).collect();
                let keys: Vec<usize> = selected
                    .iter()
                    .flat_map(|&kt| {
                        let ks = plan.tile_starts[kt] as usize;
                        let kl = plan.tile_lengths[kt] as usize;
                        ks..ks + kl
                    })
                    .collect();
                let logits: Vec<f64> = keys
                    .iter()
                    .map(|&other| {
                        let k_row: Vec<f64> = (0..dim).map(|d| at(key, other, h, d)).collect();
                        dot(&q_row, &k_row) * scale as f64
                    })
                    .collect();
                let m = logits.iter().copied().fold(f64::MIN, f64::max);
                let probs: Vec<f64> = logits.iter().map(|l| (l - m).exp()).collect();
                let denom: f64 = probs.iter().sum();
                for d in 0..dim {
                    let mut acc: f64 = keys
                        .iter()
                        .zip(&probs)
                        .map(|(&other, p)| p * at(value, other, h, d))
                        .sum::<f64>()
                        / denom;
                    if let Some(g) = gate {
                        acc += at(g, tok, h, d) * coarse[d];
                    }
                    output[(tok * heads + h) * dim + d] = acc as f32;
                }
            }
        }
    }
    output
}

#[test]
fn test_vsa_kernel_matches_cpu_reference_with_coarse_gate() {
    // Verify dynamic K = ceil((1 - sparsity) * num_video_tiles) across non-120 grids.
    for (n_vid, expected_k) in [(12usize, 2usize), (20, 2), (120, 12), (528, 53)] {
        let lens = vec![64usize; 2 + n_vid];
        let p = VsaTilePlan::from_tile_lengths(2, &lens).unwrap();
        assert_eq!(p.kept_video_tiles(0.9), expected_k);
    }

    // Non-120 tile grid: prefix_tiles = 2 (lengths 64, 18), num_video_tiles = 20 (including edge tiles < 64),
    // sparsity = 0.9 => K = ceil(0.1 * 20) = 2.
    let mut tile_lengths = vec![64usize, 18];
    for t in 0..20 {
        tile_lengths.push(if t % 5 == 4 { 37 } else { 64 });
    }
    let plan = VsaTilePlan::from_tile_lengths(2, &tile_lengths).expect("VsaTilePlan failed");
    assert_eq!(plan.prefix_tiles, 2);
    assert_eq!(plan.num_video_tiles(), 20);
    let sparsity = 0.9f64;
    let kept = plan.kept_video_tiles(sparsity);
    assert_eq!(kept, 2);

    let tokens = plan.total_tokens();
    let heads = 4usize;
    let head_dim = 64usize;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let mut rng = Rng::new(0xBEEF_1234);
    let total = tokens * heads * head_dim;
    let mut q = vec![0.0f32; total];
    let mut k = vec![0.0f32; total];
    let mut v = vec![0.0f32; total];
    let mut g = vec![0.0f32; total];
    for i in 0..total {
        q[i] = rng.next_f32() * 0.8;
        k[i] = rng.next_f32() * 0.8;
        v[i] = rng.next_f32() * 0.8;
        g[i] = rng.next_f32() * 0.5;
    }

    let expected = cpu_vsa_reference(&q, &k, &v, Some(&g), &plan, heads, head_dim, scale, kept);

    let ctx = MetalContext::new().expect("MetalContext::new failed");
    let mut stream = ctx.new_stream().expect("new_stream failed");

    let q_buf = ctx.buffer_from_slice(&q).unwrap();
    let k_buf = ctx.buffer_from_slice(&k).unwrap();
    let v_buf = ctx.buffer_from_slice(&v).unwrap();
    let g_buf = ctx.buffer_from_slice(&g).unwrap();
    let out_buf = ctx.alloc_shared(total * std::mem::size_of::<f32>()).unwrap();

    vsa_attention_forward(
        &mut stream,
        &q_buf,
        &k_buf,
        &v_buf,
        Some(&g_buf),
        &out_buf,
        &plan,
        heads,
        head_dim,
        scale,
        sparsity,
        None,
    )
    .expect("vsa_attention_forward failed");
    stream.sync().expect("VSA sync failed");

    let got = out_buf.as_slice::<f32>().unwrap();
    let mut max_abs_err = 0.0f32;
    for (a, b) in got.iter().zip(expected.iter()) {
        max_abs_err = max_abs_err.max((a - b).abs());
    }
    println!(
        "VSA GPU (f32, 2 prefix + 20 video tiles, K={kept}, with coarse gate) max_abs_err = {max_abs_err:.6e}"
    );
    assert!(
        max_abs_err < 5e-3,
        "VSA GPU max_abs_err {max_abs_err:.6e} exceeded 5e-3"
    );

    // Also verify BF16 VSA forward matches CPU reference accurately.
    let q_bf16: Vec<bf16> = q.iter().map(|&x| bf16::from_f32(x)).collect();
    let k_bf16: Vec<bf16> = k.iter().map(|&x| bf16::from_f32(x)).collect();
    let v_bf16: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
    let g_bf16: Vec<bf16> = g.iter().map(|&x| bf16::from_f32(x)).collect();
    let qb = ctx.buffer_from_slice(&q_bf16).unwrap();
    let kb = ctx.buffer_from_slice(&k_bf16).unwrap();
    let vb = ctx.buffer_from_slice(&v_bf16).unwrap();
    let gb = ctx.buffer_from_slice(&g_bf16).unwrap();
    let out_bf16 = ctx.alloc_shared(total * 2).unwrap();

    vsa_attention_forward_bf16(
        &mut stream,
        &qb,
        &kb,
        &vb,
        Some(&gb),
        &out_bf16,
        &plan,
        heads,
        head_dim,
        scale,
        sparsity,
        None,
    )
    .expect("vsa_attention_forward_bf16 failed");
    stream.sync().unwrap();

    let got_bf16 = out_bf16.as_slice::<bf16>().unwrap();
    let mut max_err_bf16 = 0.0f32;
    for (a, b) in got_bf16.iter().zip(expected.iter()) {
        max_err_bf16 = max_err_bf16.max((a.to_f32() - b).abs());
    }
    println!("VSA GPU (bf16, with coarse gate) max_abs_err = {max_err_bf16:.6e}");
    assert!(
        max_err_bf16 < 2.5e-2,
        "VSA BF16 max_abs_err {max_err_bf16:.6e} too large"
    );

    // Also verify FP16 VSA forward (production FastH3 DiT path) matches CPU reference tightly.
    let q_f16: Vec<f16> = q.iter().map(|&x| f16::from_f32(x)).collect();
    let k_f16: Vec<f16> = k.iter().map(|&x| f16::from_f32(x)).collect();
    let v_f16: Vec<f16> = v.iter().map(|&x| f16::from_f32(x)).collect();
    let g_f16: Vec<f16> = g.iter().map(|&x| f16::from_f32(x)).collect();
    let qh = ctx.buffer_from_slice(&q_f16).unwrap();
    let kh = ctx.buffer_from_slice(&k_f16).unwrap();
    let vh = ctx.buffer_from_slice(&v_f16).unwrap();
    let gh = ctx.buffer_from_slice(&g_f16).unwrap();
    let out_f16 = ctx.alloc_shared(total * 2).unwrap();

    vsa_attention_forward_f16(
        &mut stream,
        &qh,
        &kh,
        &vh,
        Some(&gh),
        &out_f16,
        &plan,
        heads,
        head_dim,
        scale,
        sparsity,
        None,
    )
    .expect("vsa_attention_forward_f16 failed");
    stream.sync().unwrap();

    let got_f16 = out_f16.as_slice::<f16>().unwrap();
    let mut max_err_f16 = 0.0f32;
    for (a, b) in got_f16.iter().zip(expected.iter()) {
        max_err_f16 = max_err_f16.max((a.to_f32() - b).abs());
    }
    println!("VSA GPU (f16, with coarse gate) max_abs_err = {max_err_f16:.6e}");
    assert!(
        max_err_f16 < 5e-3,
        "VSA FP16 max_abs_err {max_err_f16:.6e} exceeded 5e-3"
    );
}

fn cpu_dense_attention_reference(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    tokens: usize,
    heads: usize,
    dim: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens * heads * dim];
    let at = |t: &[f32], tok: usize, h: usize, d: usize| t[(tok * heads + h) * dim + d] as f64;
    for h in 0..heads {
        for qi in 0..tokens {
            let mut logits = vec![0.0f64; tokens];
            let mut max_l = f64::MIN;
            for (ki, slot) in logits.iter_mut().enumerate() {
                let mut dot = 0.0f64;
                for d in 0..dim {
                    dot += at(query, qi, h, d) * at(key, ki, h, d);
                }
                let sc = dot * scale as f64;
                *slot = sc;
                if sc > max_l {
                    max_l = sc;
                }
            }
            let mut denom = 0.0f64;
            for slot in &mut logits {
                *slot = (*slot - max_l).exp();
                denom += *slot;
            }
            for d in 0..dim {
                let mut acc = 0.0f64;
                for (ki, &p) in logits.iter().enumerate() {
                    acc += p * at(value, ki, h, d);
                }
                out[(qi * heads + h) * dim + d] = (acc / denom) as f32;
            }
        }
    }
    out
}

#[test]
fn test_flash_attention_dense_accuracy_d64_d128_d256_and_videovae_perf() {
    let ctx = MetalContext::new().expect("MetalContext::new failed");
    let mut stream = ctx.new_stream().expect("new_stream failed");
    let mut rng = Rng::new(0xCAFE_BABE);

    // Verify all 3 head_dim specializations (D=64 VideoVAE, D=128 DiT/Refiner, D=256 general)
    // with non-multiple-of-64 sequence lengths across F32, F16, and BF16.
    for (tokens, heads, dim) in [(137usize, 4usize, 64usize), (91, 3, 128), (53, 2, 256)] {
        let total = tokens * heads * dim;
        let scale = 1.0f32 / (dim as f32).sqrt();
        let mut q = vec![0.0f32; total];
        let mut k = vec![0.0f32; total];
        let mut v = vec![0.0f32; total];
        for i in 0..total {
            q[i] = rng.next_f32() * 0.7;
            k[i] = rng.next_f32() * 0.7;
            v[i] = rng.next_f32() * 0.7;
        }
        let expected = cpu_dense_attention_reference(&q, &k, &v, tokens, heads, dim, scale);

        // F32
        let q_buf = ctx.buffer_from_slice(&q).unwrap();
        let k_buf = ctx.buffer_from_slice(&k).unwrap();
        let v_buf = ctx.buffer_from_slice(&v).unwrap();
        let out_f32 = ctx.alloc_shared(total * 4).unwrap();
        flash_attention_dense_f32(&mut stream, &q_buf, &k_buf, &v_buf, &out_f32, tokens, heads, dim, scale)
            .expect("flash_attention_dense_f32 failed");

        // F16
        let q_f16: Vec<f16> = q.iter().map(|&x| f16::from_f32(x)).collect();
        let k_f16: Vec<f16> = k.iter().map(|&x| f16::from_f32(x)).collect();
        let v_f16: Vec<f16> = v.iter().map(|&x| f16::from_f32(x)).collect();
        let qh = ctx.buffer_from_slice(&q_f16).unwrap();
        let kh = ctx.buffer_from_slice(&k_f16).unwrap();
        let vh = ctx.buffer_from_slice(&v_f16).unwrap();
        let out_f16 = ctx.alloc_shared(total * 2).unwrap();
        flash_attention_dense_f16(&mut stream, &qh, &kh, &vh, &out_f16, tokens, heads, dim, scale)
            .expect("flash_attention_dense_f16 failed");

        // BF16
        let q_bf16: Vec<bf16> = q.iter().map(|&x| bf16::from_f32(x)).collect();
        let k_bf16: Vec<bf16> = k.iter().map(|&x| bf16::from_f32(x)).collect();
        let v_bf16: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
        let qb = ctx.buffer_from_slice(&q_bf16).unwrap();
        let kb = ctx.buffer_from_slice(&k_bf16).unwrap();
        let vb = ctx.buffer_from_slice(&v_bf16).unwrap();
        let out_bf16 = ctx.alloc_shared(total * 2).unwrap();
        flash_attention_dense_bf16(&mut stream, &qb, &kb, &vb, &out_bf16, tokens, heads, dim, scale)
            .expect("flash_attention_dense_bf16 failed");

        stream.sync().unwrap();

        let err_f32 = out_f32
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .zip(&expected)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        let err_f16 = out_f16
            .as_slice::<f16>()
            .unwrap()
            .iter()
            .zip(&expected)
            .fold(0.0f32, |m, (a, b)| m.max((a.to_f32() - b).abs()));
        let err_bf16 = out_bf16
            .as_slice::<bf16>()
            .unwrap()
            .iter()
            .zip(&expected)
            .fold(0.0f32, |m, (a, b)| m.max((a.to_f32() - b).abs()));

        println!(
            "FlashAttn dense [T={tokens}, H={heads}, D={dim}]: err_f32={err_f32:.3e}, err_f16={err_f16:.3e}, err_bf16={err_bf16:.3e}"
        );
        assert!(err_f32 < 3e-3, "dense F32 err too large for D={dim}: {err_f32}");
        assert!(err_f16 < 3e-3, "dense F16 err too large for D={dim}: {err_f16}");
        assert!(err_bf16 < 2.5e-2, "dense BF16 err too large for D={dim}: {err_bf16}");
    }

    // Also test VSA at head_dim = 128 (FastH3 DiT production shape!)
    {
        let tile_lens = vec![64usize, 19, 64, 64, 41, 64, 64, 33];
        let plan = VsaTilePlan::from_tile_lengths(2, &tile_lens).unwrap();
        let tokens = plan.total_tokens();
        let (heads, dim) = (2usize, 128usize);
        let scale = 1.0f32 / (dim as f32).sqrt();
        let sparsity = 0.67;
        let kept = plan.kept_video_tiles(sparsity);
        let total = tokens * heads * dim;
        let q: Vec<f32> = (0..total).map(|_| rng.next_f32() * 0.6).collect();
        let k: Vec<f32> = (0..total).map(|_| rng.next_f32() * 0.6).collect();
        let v: Vec<f32> = (0..total).map(|_| rng.next_f32() * 0.6).collect();
        let g: Vec<f32> = (0..total).map(|_| rng.next_f32() * 0.4).collect();
        let expected = cpu_vsa_reference(&q, &k, &v, Some(&g), &plan, heads, dim, scale, kept);

        let qh = ctx.buffer_from_slice(&q.iter().map(|&x| f16::from_f32(x)).collect::<Vec<_>>()).unwrap();
        let kh = ctx.buffer_from_slice(&k.iter().map(|&x| f16::from_f32(x)).collect::<Vec<_>>()).unwrap();
        let vh = ctx.buffer_from_slice(&v.iter().map(|&x| f16::from_f32(x)).collect::<Vec<_>>()).unwrap();
        let gh = ctx.buffer_from_slice(&g.iter().map(|&x| f16::from_f32(x)).collect::<Vec<_>>()).unwrap();
        let out_h = ctx.alloc_shared(total * 2).unwrap();
        vsa_attention_forward_f16(&mut stream, &qh, &kh, &vh, Some(&gh), &out_h, &plan, heads, dim, scale, sparsity, None)
            .expect("vsa_attention_forward_f16 D=128 failed");
        stream.sync().unwrap();
        let err = out_h
            .as_slice::<f16>()
            .unwrap()
            .iter()
            .zip(&expected)
            .fold(0.0f32, |m, (a, b)| m.max((a.to_f32() - b).abs()));
        println!("VSA GPU (f16, D=128, K={kept}) max_abs_err = {err:.3e}");
        assert!(err < 5e-3, "VSA F16 D=128 err too large: {err}");
    }

    // Micro-benchmark: VideoVAE tile shape (1797 tokens, 32 heads, D=64) in FP16
    let (v_tok, v_heads, v_dim) = (1797usize, 32usize, 64usize);
    let q_v = ctx.alloc_private(v_tok * v_heads * v_dim * 2).unwrap();
    let k_v = ctx.alloc_private(v_tok * v_heads * v_dim * 2).unwrap();
    let v_v = ctx.alloc_private(v_tok * v_heads * v_dim * 2).unwrap();
    let o_v = ctx.alloc_private(v_tok * v_heads * v_dim * 2).unwrap();
    let scale_v = 1.0f32 / (v_dim as f32).sqrt();
    // Warmup
    flash_attention_dense_f16(&mut stream, &q_v, &k_v, &v_v, &o_v, v_tok, v_heads, v_dim, scale_v).unwrap();
    stream.sync().unwrap();
    let iters = 10usize;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        flash_attention_dense_f16(&mut stream, &q_v, &k_v, &v_v, &o_v, v_tok, v_heads, v_dim, scale_v).unwrap();
    }
    stream.sync().unwrap();
    let ms_per_call = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    println!(
        "FlashAttn dense F16 VideoVAE [T={v_tok}, H={v_heads}, D={v_dim}]: {ms_per_call:.2} ms/call (864 calls est = {:.2} s)",
        ms_per_call * 864.0 / 1000.0
    );

    // Micro-benchmark: FastH3 DiT VSA shape (768x448x49 -> 4 prefix + 120 video tiles, H=56, D=128, sparsity=0.9)
    let mut dit_lens = vec![32usize, 64, 64, 58]; // text + audio prefix
    dit_lens.extend(std::iter::repeat_n(64usize, 120));
    let dit_plan = VsaTilePlan::from_tile_lengths(4, &dit_lens).unwrap();
    let d_tok = dit_plan.total_tokens();
    let (d_heads, d_dim) = (56usize, 128usize);
    let d_scratch = rumlx_metal::VsaScratch::new(&ctx, &dit_plan, d_heads, d_dim).unwrap();
    let q_d = ctx.alloc_private(d_tok * d_heads * d_dim * 2).unwrap();
    let k_d = ctx.alloc_private(d_tok * d_heads * d_dim * 2).unwrap();
    let v_d = ctx.alloc_private(d_tok * d_heads * d_dim * 2).unwrap();
    let g_d = ctx.alloc_private(d_tok * d_heads * d_dim * 2).unwrap();
    let o_d = ctx.alloc_private(d_tok * d_heads * d_dim * 2).unwrap();
    let scale_d = 1.0f32 / (d_dim as f32).sqrt();
    vsa_attention_forward_f16(
        &mut stream,
        &q_d,
        &k_d,
        &v_d,
        Some(&g_d),
        &o_d,
        &dit_plan,
        d_heads,
        d_dim,
        scale_d,
        0.9,
        Some(&d_scratch),
    )
    .unwrap();
    stream.sync().unwrap();
    let t1 = std::time::Instant::now();
    for _ in 0..5 {
        vsa_attention_forward_f16(
            &mut stream,
            &q_d,
            &k_d,
            &v_d,
            Some(&g_d),
            &o_d,
            &dit_plan,
            d_heads,
            d_dim,
            scale_d,
            0.9,
            Some(&d_scratch),
        )
        .unwrap();
    }
    stream.sync().unwrap();
    let dit_ms = t1.elapsed().as_secs_f64() * 1000.0 / 5.0;
    println!(
        "VSA F16 DiT [T={d_tok}, H={d_heads}, D={d_dim}, 120 tiles, sparsity=0.9]: {dit_ms:.2} ms/call (200 calls est = {:.2} s)",
        dit_ms * 200.0 / 1000.0
    );
}

#[test]
fn test_rope_f16_matches_rope_f32() {
    let ctx = MetalContext::new().expect("MetalContext::new failed");
    let mut stream = ctx.new_stream().expect("new_stream failed");
    let mut rng = Rng::new(0x1357_2468);
    let (m, h, d, rot_dim) = (37usize, 8usize, 128usize, 96usize);
    let x: Vec<f32> = (0..m * h * d).map(|_| rng.next_f32() * 1.5).collect();
    let nw: Vec<f32> = (0..d).map(|_| 0.8 + rng.next_f32() * 0.2).collect();
    let cos_tab: Vec<f32> = (0..m * (rot_dim / 2)).map(|i| (i as f32 * 0.1).cos()).collect();
    let sin_tab: Vec<f32> = (0..m * (rot_dim / 2)).map(|i| (i as f32 * 0.1).sin()).collect();

    let x_f32_buf = ctx.buffer_from_slice(&x).unwrap();
    let x_f16: Vec<f16> = x.iter().map(|&v| f16::from_f32(v)).collect();
    let x_f16_buf = ctx.buffer_from_slice(&x_f16).unwrap();
    let nw_buf = ctx.buffer_from_slice(&nw).unwrap();
    let cos_buf = ctx.buffer_from_slice(&cos_tab).unwrap();
    let sin_buf = ctx.buffer_from_slice(&sin_tab).unwrap();
    let out_f32 = ctx.alloc_shared(x.len() * 4).unwrap();
    let out_f16 = ctx.alloc_shared(x.len() * 2).unwrap();

    rope_f32(&mut stream, &x_f32_buf, Some(&nw_buf), &cos_buf, &sin_buf, &out_f32, m, h, d, rot_dim, 1e-5).unwrap();
    rope_f16(&mut stream, &x_f16_buf, Some(&nw_buf), &cos_buf, &sin_buf, &out_f16, m, h, d, rot_dim, 1e-5).unwrap();
    stream.sync().unwrap();

    let err = out_f16
        .as_slice::<f16>()
        .unwrap()
        .iter()
        .zip(out_f32.as_slice::<f32>().unwrap())
        .fold(0.0f32, |mx, (a, b)| mx.max((a.to_f32() - b).abs()));
    assert!(err < 5e-3, "rope_f16 diverged from rope_f32: max_abs_err={err}");
}

#[test]
fn test_av_asset_writer_produces_playable_mp4_with_h264_and_aac() {
    let out_path = Path::new("/tmp/rumlx_test.mp4");
    let _ = fs::remove_file(out_path);

    let width = 320u32;
    let height = 240u32;
    let fps = 24.0f64;
    let num_frames = 12u64; // 0.5 seconds at 24 fps
    let sample_rate = 48_000u32;
    let channels = 2u32;

    let mut writer = AvMp4Writer::new(out_path, width, height, fps, sample_rate, channels)
        .expect("AvMp4Writer::new failed");

    // Push 12 synthetic RGB24 gradient frames.
    let mut rgb = vec![0u8; (width * height * 3) as usize];
    for frame in 0..num_frames {
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 3) as usize;
                rgb[idx] = ((x + frame as u32 * 16) % 256) as u8;
                rgb[idx + 1] = ((y + frame as u32 * 8) % 256) as u8;
                rgb[idx + 2] = ((frame * 20) % 256) as u8;
            }
        }
        writer
            .push_video_frame_rgb24(frame, &rgb)
            .expect("push_video_frame_rgb24 failed");
    }

    // Push 0.5 seconds of 440 Hz stereo sine PCM f32 audio.
    let audio_frames = (sample_rate / 2) as usize;
    let mut pcm = Vec::with_capacity(audio_frames * channels as usize);
    for i in 0..audio_frames {
        let t = i as f32 / sample_rate as f32;
        let s = (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.25;
        pcm.push(s);
        pcm.push(s);
    }
    writer
        .push_audio_pcm_f32(&pcm)
        .expect("push_audio_pcm_f32 failed");
    writer.finish().expect("AvMp4Writer::finish failed");

    // 1. Check file exists, non-empty, starts with ISO BMFF `ftyp` box.
    let raw_bytes = fs::read(out_path).expect("failed to read generated MP4");
    assert!(
        raw_bytes.len() > 1024,
        "MP4 too small: {} bytes",
        raw_bytes.len()
    );
    assert_eq!(
        &raw_bytes[4..8],
        b"ftyp",
        "MP4 must start with `ftyp` box, got {:?}",
        &raw_bytes[..16]
    );

    // 2. Native AVFoundation probe verification.
    let probe = probe_mp4(out_path).expect("native probe_mp4 failed");
    println!("Native AVFoundation probe: {probe:?}");
    assert!(probe.has_video, "expected video stream in MP4");
    assert!(probe.has_audio, "expected audio stream in MP4");
    assert_eq!(probe.video_codec, "avc1", "expected H.264 (avc1) video");
    assert_eq!(probe.audio_codec.trim(), "aac", "expected AAC audio");
    assert_eq!(probe.width, width);
    assert_eq!(probe.height, height);
    assert!(
        probe.duration_seconds >= 0.4,
        "expected duration >= 0.4s, got {}",
        probe.duration_seconds
    );

    // 3. Test-only host ffprobe verification (if installed on mac-host).
    if let Ok(output) = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height",
            "-of",
            "default=noprint_wrappers=1",
            out_path.to_str().unwrap(),
        ])
        .output()
    {
        assert!(
            output.status.success(),
            "ffprobe failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        println!("ffprobe verification:\n{stdout}");
        assert!(stdout.contains("codec_name=h264"), "ffprobe missing h264");
        assert!(stdout.contains("codec_name=aac"), "ffprobe missing aac");
    }
}

#[test]
fn test_av_mp4_writer_interleaved_768x448_49f_32khz_stereo() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out_path = dir.path().join("fasth3_interleaved_test.mp4");

    let width = 768u32;
    let height = 448u32;
    let fps = 24.0f64;
    let num_frames = 49usize; // 2.04s (>1s AVAssetWriter interleaving threshold)
    let sample_rate = 32_000u32;
    let channels = 2usize;
    let target_audio_frames =
        (((num_frames as f64) / fps) * (sample_rate as f64)).round() as usize;

    let mut pcm = Vec::with_capacity(target_audio_frames * channels);
    for i in 0..target_audio_frames {
        let t = i as f32 / sample_rate as f32;
        let s = (2.0 * std::f32::consts::PI * 330.0 * t).sin() * 0.2;
        pcm.push(s);
        pcm.push(s);
    }

    let mut writer = AvMp4Writer::new(&out_path, width, height, fps, sample_rate, channels as u32)
        .expect("AvMp4Writer::new failed");

    let mut rgb = vec![0u8; (width * height * 3) as usize];
    let mut audio_cursor = 0usize;
    for f in 0..num_frames {
        let base = ((f * 5) % 256) as u8;
        rgb.fill(base);
        writer
            .push_video_frame_rgb24(f as u64, &rgb)
            .unwrap_or_else(|e| panic!("push_video_frame_rgb24 failed at frame {f}: {e}"));
        let next_audio = ((f + 1) * target_audio_frames) / num_frames;
        if next_audio > audio_cursor {
            writer
                .push_audio_pcm_f32(&pcm[audio_cursor * channels..next_audio * channels])
                .expect("push_audio_pcm_f32 failed");
            audio_cursor = next_audio;
        }
    }
    if audio_cursor < target_audio_frames {
        writer
            .push_audio_pcm_f32(&pcm[audio_cursor * channels..])
            .expect("push trailing audio failed");
    }
    writer.finish().expect("AvMp4Writer::finish failed");

    let probe = probe_mp4(&out_path).expect("probe_mp4 failed");
    assert!(probe.has_video);
    assert!(probe.has_audio);
    assert_eq!(probe.video_codec, "avc1");
    assert_eq!(probe.audio_codec.trim(), "aac");
    assert_eq!(probe.width, width);
    assert_eq!(probe.height, height);
    assert!(
        probe.duration_seconds >= 1.9,
        "expected >= 1.9s MP4 duration, got {}",
        probe.duration_seconds
    );
}

fn write_synthetic_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut header_map = serde_json::Map::new();
    let mut data_buf = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = data_buf.len() as u64;
        data_buf.extend_from_slice(bytes);
        let end = data_buf.len() as u64;
        header_map.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + data_buf.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&data_buf);
    fs::write(path, file_bytes).unwrap();
}

#[test]
fn test_ssd_block_streamer_double_buffered_textenc_and_fasth3_dit() {
    let ctx = MetalContext::new().expect("MetalContext::new failed");
    let tmp = tempfile::tempdir().expect("tempdir");

    // Create 2 shards simulating 4 FastH3 DiT blocks (with `attn.to_gate_compress.weight`)
    // AND 3 Qwen3-VL TextEnc layers.
    let mut shard0 = Vec::new();
    let mut shard1 = Vec::new();
    let mut expected_bytes: HashMap<String, Vec<u8>> = HashMap::new();

    for b in 0..4usize {
        for suffix in [
            "attn.to_q.weight",
            "attn.to_gate_compress.weight",
            "ff.net.0.proj.weight",
        ] {
            let key = format!("transformer_blocks.{b}.{suffix}");
            let payload: Vec<u8> = (0..1024usize)
                .map(|i| ((b * 31 + i + suffix.len()) % 251) as u8)
                .collect();
            expected_bytes.insert(key.clone(), payload.clone());
            if b < 2 {
                shard0.push((key, "BF16", vec![16, 32], payload));
            } else {
                shard1.push((key, "BF16", vec![16, 32], payload));
            }
        }
    }
    for l in 0..3usize {
        let key = format!("model.language_model.layers.{l}.self_attn.q_proj.weight");
        let payload: Vec<u8> = (0..512usize).map(|i| ((l * 17 + i) % 241) as u8).collect();
        expected_bytes.insert(key.clone(), payload.clone());
        shard0.push((key, "BF16", vec![16, 16], payload));
    }

    let s0_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = shard0
        .iter()
        .map(|(k, dt, sh, b)| (k.as_str(), *dt, sh.clone(), b.clone()))
        .collect();
    let s1_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = shard1
        .iter()
        .map(|(k, dt, sh, b)| (k.as_str(), *dt, sh.clone(), b.clone()))
        .collect();
    let p0 = tmp.path().join("shard-0.safetensors");
    let p1 = tmp.path().join("shard-1.safetensors");
    write_synthetic_safetensors(&p0, &s0_refs);
    write_synthetic_safetensors(&p1, &s1_refs);

    let index = Arc::new(SafetensorsIndex::open_dir(tmp.path()).expect("open_dir failed"));

    // 1. FastH3 2-block DiT streaming (4 blocks -> 2 two-block groups) with dynamic LoRA metadata.
    let dit_blocks = index.fasth3_dit_blocks(2);
    assert_eq!(dit_blocks.len(), 2);
    let mut loras = HashMap::new();
    loras.insert(
        0usize,
        vec![LoraTensorPatch {
            target_tensor: "transformer_blocks.0.attn.to_q.weight".to_string(),
            lora_a_name: "lora_a.0".to_string(),
            lora_b_name: "lora_b.0".to_string(),
            scale: 0.75,
        }],
    );

    let dit_streamer = SsdBlockStreamer::with_lora(&ctx, Arc::clone(&index), dit_blocks, 2, loras)
        .expect("SsdBlockStreamer::with_lora failed");
    dit_streamer.prefetch(0).unwrap();
    for blk in 0..dit_streamer.num_blocks() {
        if blk + 1 < dit_streamer.num_blocks() {
            dit_streamer.prefetch(blk + 1).unwrap();
        }
        let guard = dit_streamer.acquire(blk).unwrap();
        let gate_key = format!("transformer_blocks.{}.attn.to_gate_compress.weight", blk * 2);
        let got = guard.copy_tensor_bytes(&gate_key).unwrap();
        assert_eq!(got, expected_bytes[&gate_key]);
        if blk == 0 {
            guard.with_slot(|_buf, _views, lora_entries| {
                assert_eq!(lora_entries.len(), 1);
                assert_eq!(lora_entries[0].scale, 0.75);
            });
        }
    }

    // 2. Qwen3-VL single-layer TextEnc streaming (3 layers -> 3 blocks, ring_slots = 2).
    let te_blocks = index.qwen3_vl_text_encoder_blocks(Some(3));
    assert_eq!(te_blocks.len(), 3);
    let te_streamer = SsdBlockStreamer::new(&ctx, Arc::clone(&index), te_blocks, 2).unwrap();
    for blk in 0..3 {
        let guard = te_streamer.acquire(blk).unwrap();
        let key = format!("model.language_model.layers.{blk}.self_attn.q_proj.weight");
        assert_eq!(guard.copy_tensor_bytes(&key).unwrap(), expected_bytes[&key]);
    }

    // 3. Header-only inspection of the real FastH3 checkpoint if mounted on disk (zero weight IO).
    let real_dit_dir = Path::new(
        "/Volumes/DFBBDISK/ai/local/models/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree/transformer",
    );
    if real_dit_dir.is_dir() {
        let real_idx = SafetensorsIndex::open_dir(real_dit_dir).expect("open real FastH3 transformer");
        let blocks = real_idx.fasth3_dit_blocks(2);
        assert_eq!(blocks.len(), 25, "expected 50 DiT blocks grouped as 25x2");
        assert!(
            blocks[0]
                .tensor_names
                .iter()
                .any(|n| n == "transformer_blocks.0.attn.to_gate_compress.weight"),
            "block 0 must include attn.to_gate_compress.weight"
        );
    }
}

#[test]
fn test_bf16_vae_ops_accuracy() {
    let ctx = MetalContext::new().expect("MetalContext::new failed");
    let mut stream = ctx.new_stream().expect("new_stream failed");

    // 1. GroupNorm + SiLU on N=1, C=4, H=2, W=2 (spatial=4, groups=2).
    let x_f32: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.25).collect();
    let x_bf16: Vec<bf16> = x_f32.iter().map(|&v| bf16::from_f32(v)).collect();
    let gamma = vec![1.0f32; 4];
    let beta = vec![0.1f32; 4];

    let x_buf = ctx.buffer_from_slice(&x_bf16).unwrap();
    let g_buf = ctx.buffer_from_slice(&gamma).unwrap();
    let b_buf = ctx.buffer_from_slice(&beta).unwrap();
    let gn_out = ctx.alloc_shared(x_bf16.len() * 2).unwrap();

    bf16_vae_ops::group_norm_silu(
        &mut stream,
        &x_buf,
        Some(&g_buf),
        Some(&b_buf),
        &gn_out,
        1,
        4,
        4,
        2,
        1e-5,
        true,
    )
    .unwrap();

    // 2. Conv2D (1x1 identity-like) + Upsample nearest 2x.
    let w_conv: Vec<bf16> = vec![
        bf16::from_f32(1.0),
        bf16::from_f32(0.0),
        bf16::from_f32(0.0),
        bf16::from_f32(0.0),
        bf16::from_f32(0.0),
        bf16::from_f32(1.0),
        bf16::from_f32(0.0),
        bf16::from_f32(0.0),
    ]; // [C_out=2, C_in=4, 1, 1]
    let w_buf = ctx.buffer_from_slice(&w_conv).unwrap();
    let conv_out = ctx.alloc_shared(2 * 2 * 2 * 2).unwrap();
    let cfg = Conv2dConfig {
        n: 1,
        c_in: 4,
        h_in: 2,
        w_in: 2,
        c_out: 2,
        kh: 1,
        kw: 1,
        stride_h: 1,
        stride_w: 1,
        pad_h: 0,
        pad_w: 0,
        silu: false,
    };
    bf16_vae_ops::conv2d(&mut stream, &gn_out, &w_buf, None, &conv_out, &cfg).unwrap();

    let up_out = ctx.alloc_shared(2 * 4 * 4 * 2).unwrap();
    bf16_vae_ops::upsample_nearest(&mut stream, &conv_out, &up_out, 1, 2, 2, 2, 2, 2).unwrap();
    stream.sync().unwrap();

    let gn_got = gn_out.as_slice::<bf16>().unwrap();
    let up_got = up_out.as_slice::<bf16>().unwrap();
    assert_eq!(gn_got.len(), 16);
    assert_eq!(up_got.len(), 32);

    // Check GroupNorm+SiLU against CPU reference on group 0 (first 8 elements).
    let mean0 = x_bf16[0..8].iter().map(|v| v.to_f32()).sum::<f32>() / 8.0;
    let var0 = x_bf16[0..8]
        .iter()
        .map(|v| {
            let d = v.to_f32() - mean0;
            d * d
        })
        .sum::<f32>()
        / 8.0;
    let inv0 = 1.0 / (var0 + 1e-5).sqrt();
    for i in 0..8 {
        let z = (x_bf16[i].to_f32() - mean0) * inv0 + 0.1;
        let expected = z / (1.0 + (-z).exp());
        let diff = (gn_got[i].to_f32() - expected).abs();
        assert!(diff < 2e-2, "GroupNorm+SiLU mismatch at {i}: diff={diff}");
    }
    // Channel 0 pixel (0,0) upsampled 2x2 must replicate gn_got[0].
    assert_eq!(up_got[0], gn_got[0]);
    assert_eq!(up_got[1], gn_got[0]);
    assert_eq!(up_got[4], gn_got[0]);
    assert_eq!(up_got[5], gn_got[0]);
}

/// Regression test for SsdBlockStreamer prefetch eviction race / deadlock (Astra-Sys #5 + Carbon-Sys Critical-2):
/// Verifies that with `ring_slots = 2`:
/// 1. Background IO NEVER evicts a `loaded && !consumed` slot (zero deadlock, zero 2x SSD thrashing).
/// 2. Even if a caller bursts `prefetch(0..N)` or calls `prefetch(i+1)` before `acquire(i)`,
///    each block is loaded from disk AT MOST ONCE per pass.
/// 3. Multi-pass streaming (e.g., 4 DiT denoising steps) works cleanly without stale `consumed` races.
#[test]
fn test_ssd_block_streamer_no_eviction_race_or_thrashing() {
    let ctx = MetalContext::new().expect("MetalContext::new failed");
    let tmp = tempfile::tempdir().expect("tempdir");

    let num_layers = 10usize;
    let mut tensors = Vec::new();
    let mut expected: HashMap<String, Vec<u8>> = HashMap::new();
    for l in 0..num_layers {
        let key = format!("model.language_model.layers.{l}.self_attn.q_proj.weight");
        let payload: Vec<u8> = (0..4096usize).map(|i| ((l * 37 + i) % 251) as u8).collect();
        expected.insert(key.clone(), payload.clone());
        tensors.push((key, "BF16", vec![32, 64], payload));
    }
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(k, dt, sh, b)| (k.as_str(), *dt, sh.clone(), b.clone()))
        .collect();
    let shard = tmp.path().join("shard.safetensors");
    write_synthetic_safetensors(&shard, &refs);

    let index = Arc::new(SafetensorsIndex::open_dir(tmp.path()).expect("open_dir"));
    let blocks = index.qwen3_vl_text_encoder_blocks(Some(num_layers));
    assert_eq!(blocks.len(), num_layers);

    // Case 1: Adversarial prefetch-ahead burst (`prefetch(0..10)` before acquiring anything) with 2 slots.
    let streamer1 = SsdBlockStreamer::new(&ctx, Arc::clone(&index), blocks.clone(), 2).unwrap();
    for l in 0..num_layers {
        streamer1.prefetch(l).unwrap();
    }
    // Give background thread plenty of time to try evicting if the bug still existed!
    std::thread::sleep(std::time::Duration::from_millis(30));
    for l in 0..num_layers {
        let guard = streamer1.acquire(l).unwrap();
        let key = format!("model.language_model.layers.{l}.self_attn.q_proj.weight");
        assert_eq!(guard.copy_tensor_bytes(&key).unwrap(), expected[&key]);
        drop(guard);
    }
    assert_eq!(
        streamer1.blocks_loaded_count(),
        num_layers as u64,
        "expected exactly {num_layers} disk loads (zero 2x eviction thrashing)"
    );

    // Case 2: Old racy order (`prefetch(i+1)` BEFORE `acquire(i)`) with artificial consumer jitter.
    let streamer2 = SsdBlockStreamer::new(&ctx, Arc::clone(&index), blocks.clone(), 2).unwrap();
    streamer2.prefetch(0).unwrap();
    for l in 0..num_layers {
        if l + 1 < num_layers {
            streamer2.prefetch(l + 1).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let guard = streamer2.acquire(l).unwrap();
        let key = format!("model.language_model.layers.{l}.self_attn.q_proj.weight");
        assert_eq!(guard.copy_tensor_bytes(&key).unwrap(), expected[&key]);
        drop(guard);
    }
    assert_eq!(
        streamer2.blocks_loaded_count(),
        num_layers as u64,
        "prefetch-before-acquire must not evict unconsumed blocks"
    );

    // Case 3: Recommended order (`acquire(i)` FIRST, then `prefetch(i+1)`) across 3 repeated passes.
    let streamer3 = SsdBlockStreamer::new(&ctx, Arc::clone(&index), blocks, 2).unwrap();
    for _pass in 0..3 {
        streamer3.prefetch(0).unwrap();
        for l in 0..num_layers {
            let guard = streamer3.acquire(l).unwrap();
            if l + 1 < num_layers {
                streamer3.prefetch(l + 1).unwrap();
            }
            let key = format!("model.language_model.layers.{l}.self_attn.q_proj.weight");
            assert_eq!(guard.copy_tensor_bytes(&key).unwrap(), expected[&key]);
            drop(guard);
        }
    }
    // Because eviction prefers the consumed slot with smallest `loaded_block`, the highest block
    // from pass `p` may remain cached into pass `p+1` (a valid cache hit), so total loads <= 3 * N
    // and strictly >= N (zero 2x eviction thrashing).
    let loads3 = streamer3.blocks_loaded_count();
    assert!(
        loads3 >= num_layers as u64 && loads3 <= (num_layers * 3) as u64,
        "3 passes of {num_layers} blocks should load between {num_layers} and {} times, got {loads3}",
        num_layers * 3
    );
}

// ============================================================================
// Wave A Optimization Verification & M5 Max Micro-Benchmarks
// ============================================================================

#[test]
fn test_fragment_layout_buffer_pool_purgeable_and_mmap_nocopy() {
    let ctx = MetalContext::new().expect("MetalContext::new failed");
    assert!(ctx.has_metal4_nax());
    assert!(ctx.has_nax_library());
    assert_eq!(
        ctx.fragment_layout(),
        FragmentLayout::Consecutive,
        "M5 Max must probe FragmentLayout::Consecutive"
    );

    // 1. MetalBufferPool bucketing, reuse, volatile marking, and purge.
    let pool = MetalBufferPool::new(&ctx, 64 * 1024 * 1024);
    {
        let b1 = pool
            .acquire_pooled(100_000, StorageMode::Shared)
            .expect("acquire_pooled shared 1");
        assert!(b1.capacity_bytes() >= 100_000);
        let b2 = pool
            .acquire_pooled(200_000, StorageMode::Private)
            .expect("acquire_pooled private 1");
        assert!(b2.capacity_bytes() >= 200_000);
    } // returned to pool
    let stats_after_return = pool.stats();
    assert_eq!(stats_after_return.allocations, 2);
    assert_eq!(stats_after_return.pooled_count, 2);

    {
        // Both 100_000 and 105_000 map to the exact same 1/4-octave bucket (114_688 bytes).
        let b1_reuse = pool
            .acquire_pooled(105_000, StorageMode::Shared)
            .expect("acquire_pooled shared 2");
        assert!(b1_reuse.capacity_bytes() >= 105_000);
    }
    let stats_after_hit = pool.stats();
    assert_eq!(stats_after_hit.reuses, 1, "expected pool reuse on same bucket");
    assert_eq!(stats_after_hit.allocations, 2, "must not re-allocate on hit");

    pool.mark_all_volatile();
    {
        // Re-acquiring restores NonVolatile automatically (or re-allocates if OS evicted).
        let mut b = pool
            .acquire_pooled(105_000, StorageMode::Shared)
            .expect("re-acquire after volatile");
        b.as_mut_slice::<u32>().unwrap()[0] = 0xDEAD_BEEF;
        assert_eq!(b.as_slice::<u32>().unwrap()[0], 0xDEAD_BEEF);
    }
    pool.clear();
    assert_eq!(pool.stats().pooled_count, 0);

    // 2. Direct set_purgeable_state on MetalBuffer.
    let buf = ctx.alloc_shared(16384).unwrap();
    let prev = buf.set_purgeable_state(PurgeableState::Volatile);
    assert_eq!(prev, PurgeableState::NonVolatile);
    let prev2 = buf.set_purgeable_state(PurgeableState::NonVolatile);
    assert!(prev2 == PurgeableState::Volatile || prev2 == PurgeableState::Empty);

    // 3. Zero-copy read-only mmap -> MetalBuffer (`new_buffer_mmap_nocopy`) read directly by GPU!
    let tmp = tempfile::tempdir().unwrap();
    let mmap_path = tmp.path().join("weights_mmap.bin");
    let count = 4096usize;
    let src_f32: Vec<f32> = (0..count).map(|i| (i as f32) * 0.01 - 20.0).collect();
    fs::write(&mmap_path, bytemuck::cast_slice(&src_f32)).unwrap();

    let mmap_file = fs::File::open(&mmap_path).unwrap();
    let mut mmap_buf = MetalBuffer::from_mmap_file(&ctx, &mmap_file, count * 4)
        .expect("from_mmap_file failed");
    assert!(mmap_buf.is_read_only());
    assert!(mmap_buf.as_mut_slice::<f32>().is_err(), "read-only mmap must reject mut slice");
    assert_eq!(mmap_buf.as_slice::<f32>().unwrap(), &src_f32[..]);

    // Execute a GPU compute kernel reading directly from the zero-copy mmap buffer.
    let dst_bf16 = ctx.alloc_shared(count * 2).unwrap();
    let mut stream = ctx.new_stream().unwrap();
    cast_f32_to_bf16(&mut stream, &mmap_buf, &dst_bf16, count).unwrap();
    stream.sync().unwrap();
    let got = dst_bf16.as_slice::<bf16>().unwrap();
    for (i, (&g, &e)) in got.iter().zip(src_f32.iter()).enumerate() {
        assert_eq!(g, bf16::from_f32(e), "mmap zero-copy GPU cast mismatch at {i}");
    }
}

#[test]
fn test_ssd_block_streamer_lockfree_overlap_and_gpu_async_release() {
    let ctx = MetalContext::new().expect("MetalContext::new failed");
    let tmp = tempfile::tempdir().unwrap();

    // 6 blocks × 4 tensors × 2 MiB = 48 MiB total -> exercises 8-thread parallel pread + 3-slot ring.
    let num_blocks = 6usize;
    let tensor_bytes = 2 * 1024 * 1024usize;
    let mut tensors = Vec::new();
    let mut checksums = Vec::new();
    for b in 0..num_blocks {
        let mut block_sum = 0u64;
        for t in 0..4 {
            let key = format!("model.language_model.layers.{b}.mlp.w{t}.weight");
            let mut payload = vec![0u8; tensor_bytes];
            for (i, byte) in payload.iter_mut().enumerate() {
                let v = ((b * 131 + t * 17 + i) & 0xFF) as u8;
                *byte = v;
                block_sum = block_sum.wrapping_add(v as u64);
            }
            tensors.push((key, "BF16", vec![1024, 1024], payload));
        }
        checksums.push(block_sum);
    }
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(k, dt, sh, b)| (k.as_str(), *dt, sh.clone(), b.clone()))
        .collect();
    let shard = tmp.path().join("parallel_pread.safetensors");
    write_synthetic_safetensors(&shard, &refs);

    let index = Arc::new(SafetensorsIndex::open_dir(tmp.path()).unwrap());
    let blocks = index.qwen3_vl_text_encoder_blocks(Some(num_blocks));
    assert_eq!(blocks.len(), num_blocks);

    let cfg = StreamerConfig {
        ring_slots: 3,
        io_threads: 8,
        read_chunk_bytes: 1024 * 1024,
        block_loras: HashMap::new(),
    };
    let streamer = SsdBlockStreamer::with_config(&ctx, index, blocks, cfg).unwrap();
    assert_eq!(streamer.num_slots(), 3);
    assert_eq!(streamer.io_threads(), 8);

    // Proof of 100% lock-free overlap: while `with_slot` holds block 0, background IO loads blocks 1 & 2!
    streamer.prefetch(0).unwrap();
    let g0 = streamer.acquire(0).unwrap();
    let overlapped_loads = g0.with_slot(|_buf, _views, _lora| {
        streamer.prefetch(1).unwrap();
        streamer.prefetch(2).unwrap();
        let start = std::time::Instant::now();
        while streamer.blocks_loaded_count() < 3 && start.elapsed().as_millis() < 2000 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        streamer.blocks_loaded_count()
    });
    assert!(
        overlapped_loads >= 3,
        "background IO must complete blocks 1 & 2 WHILE with_slot holds block 0 (got {overlapped_loads})"
    );

    // Test async GPU completion release (`release_after_stream`) with zero host sync inside loop!
    let mut stream = ctx.new_stream().unwrap();
    let scratch_out = ctx.alloc_shared(4096).unwrap();
    cast_f32_to_bf16(&mut stream, g0.buffer(), &scratch_out, 1024).unwrap();
    g0.release_after_stream(&mut stream, true).unwrap();

    // Stream remaining blocks with 3-slot lookahead & verify exact byte integrity + throughput.
    let t0 = std::time::Instant::now();
    for (b, &expected_sum) in checksums.iter().enumerate().take(num_blocks).skip(1) {
        if b + 2 < num_blocks {
            streamer.prefetch(b + 2).unwrap();
        }
        let g = streamer.acquire(b).unwrap();
        let mut sum = 0u64;
        for t in 0..4 {
            let key = format!("model.language_model.layers.{b}.mlp.w{t}.weight");
            let view = g.tensor(&key).unwrap();
            let bytes =
                &g.buffer().as_slice::<u8>().unwrap()[view.byte_offset..view.byte_offset + view.byte_len];
            for &byte in bytes {
                sum = sum.wrapping_add(byte as u64);
            }
        }
        assert_eq!(sum, expected_sum, "block {b} parallel pread checksum mismatch");
        g.release_after_stream(&mut stream, true).unwrap();
    }
    stream.sync().unwrap();
    let dt = t0.elapsed().as_secs_f64();
    let mb = ((num_blocks - 1) * 4 * tensor_bytes) as f64 / (1024.0 * 1024.0);
    println!(
        "SsdBlockStreamer 3-slot 8-thread lock-free pread: {mb:.1} MiB in {:.2} ms ({:.1} MiB/s), overlap_loads={overlapped_loads}",
        dt * 1e3,
        mb / dt
    );
}

#[test]
fn test_gpu_offline_weight_quant_i8_i4_accuracy_and_speedup() {
    let ctx = MetalContext::new().expect("MetalContext::new failed");
    let mut stream = ctx.new_stream().unwrap();
    let mut rng = Rng::new(0x1122_3344);

    // 1. Accuracy check: GPU I8 & I4 (per-row and G=128) vs CPU reference.
    let (n, k) = (256usize, 1024usize);
    let w_f32: Vec<f32> = (0..n * k).map(|_| rng.next_f32() * 1.3).collect();
    let w_bf16: Vec<bf16> = w_f32.iter().map(|&v| bf16::from_f32(v)).collect();

    let cpu_i8 = hadamard_rotate_weights_bf16_i8(&w_bf16, n, k, DEFAULT_HADAMARD_SEED).unwrap();
    let cpu_i4_row = hadamard_rotate_weights_i4(&w_f32, n, k, 0, DEFAULT_HADAMARD_SEED).unwrap();
    let cpu_i4_g128 = hadamard_rotate_weights_i4(&w_f32, n, k, 128, DEFAULT_HADAMARD_SEED).unwrap();

    let w_f32_buf = ctx.buffer_from_slice(&w_f32).unwrap();
    let w_bf16_buf = ctx.buffer_from_slice(&w_bf16).unwrap();
    let out_i8 = ctx.alloc_shared(n * k).unwrap();
    let out_s8 = ctx.alloc_shared(n * 4).unwrap();
    let out_i4_r = ctx.alloc_shared(n * (k / 2)).unwrap();
    let out_s4_r = ctx.alloc_shared(n * 4).unwrap();
    let out_i4_g = ctx.alloc_shared(n * (k / 2)).unwrap();
    let out_s4_g = ctx.alloc_shared((k / 128) * n * 4).unwrap();

    hadamard_quantize_weights_i8_gpu(
        &mut stream,
        &w_bf16_buf,
        HadamardInputDtype::Bf16,
        &out_i8,
        &out_s8,
        n,
        k,
        DEFAULT_HADAMARD_SEED,
    )
    .unwrap();
    quantize_weights_i4_gpu(
        &mut stream,
        &w_f32_buf,
        HadamardInputDtype::F32,
        &out_i4_r,
        &out_s4_r,
        n,
        k,
        0,
        DEFAULT_HADAMARD_SEED,
    )
    .unwrap();
    quantize_weights_i4_gpu(
        &mut stream,
        &w_f32_buf,
        HadamardInputDtype::F32,
        &out_i4_g,
        &out_s4_g,
        n,
        k,
        128,
        DEFAULT_HADAMARD_SEED,
    )
    .unwrap();
    stream.sync().unwrap();

    let gpu_s8 = out_s8.as_slice::<f32>().unwrap();
    let gpu_i8 = out_i8.as_slice::<i8>().unwrap();
    let max_s8_rel = gpu_s8
        .iter()
        .zip(cpu_i8.scales.iter())
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs() / b.abs().max(1e-6)));
    let max_i8_diff = gpu_i8
        .iter()
        .zip(cpu_i8.data.iter())
        .fold(0i32, |m, (&a, &b)| m.max((a as i32 - b as i32).abs()));
    assert!(max_s8_rel < 1e-4, "GPU I8 scale rel diff {max_s8_rel}");
    assert!(max_i8_diff <= 1, "GPU I8 quant diff {max_i8_diff} > 1");

    let gpu_s4_r = out_s4_r.as_slice::<f32>().unwrap();
    let max_s4r_rel = gpu_s4_r
        .iter()
        .zip(cpu_i4_row.scales.iter())
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs() / b.abs().max(1e-6)));
    assert!(max_s4r_rel < 1e-4, "GPU I4 per-row scale rel diff {max_s4r_rel}");

    let gpu_s4_g = out_s4_g.as_slice::<f32>().unwrap();
    let max_s4g_rel = gpu_s4_g
        .iter()
        .zip(cpu_i4_g128.scales.iter())
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs() / b.abs().max(1e-6)));
    assert!(max_s4g_rel < 1e-4, "GPU I4 G128 scale rel diff {max_s4g_rel}");
    let gpu_i4_g = out_i4_g.as_slice::<u8>().unwrap();
    let mut max_nib_diff = 0i32;
    for (&gb, &cb) in gpu_i4_g.iter().zip(cpu_i4_g128.packed.iter()) {
        let g_lo = ((gb as i8) << 4) >> 4;
        let c_lo = ((cb as i8) << 4) >> 4;
        let g_hi = (gb as i8) >> 4;
        let c_hi = (cb as i8) >> 4;
        max_nib_diff = max_nib_diff
            .max((g_lo as i32 - c_lo as i32).abs())
            .max((g_hi as i32 - c_hi as i32).abs());
    }
    assert!(max_nib_diff <= 1, "GPU I4 G128 nibble diff {max_nib_diff} > 1");

    // 2. Micro-benchmark: GPU vs CPU offline quantization on `[4096, 5376]` BF16 weight (~42 MiB).
    let (bn, bk) = (4096usize, 5376usize);
    let bw: Vec<bf16> = (0..bn * bk).map(|i| bf16::from_f32(((i % 97) as f32 - 48.0) * 0.02)).collect();
    let t_cpu0 = std::time::Instant::now();
    let _ = hadamard_rotate_weights_bf16_i8(&bw, bn, bk, DEFAULT_HADAMARD_SEED).unwrap();
    let cpu_ms = t_cpu0.elapsed().as_secs_f64() * 1e3;

    let bw_buf = ctx.buffer_from_slice(&bw).unwrap();
    let bi8 = ctx.alloc_private(bn * bk).unwrap();
    let bs8 = ctx.alloc_private(bn * 4).unwrap();
    // Warmup
    hadamard_quantize_weights_i8_gpu(
        &mut stream,
        &bw_buf,
        HadamardInputDtype::Bf16,
        &bi8,
        &bs8,
        bn,
        bk,
        DEFAULT_HADAMARD_SEED,
    )
    .unwrap();
    stream.sync().unwrap();
    let iters = 5usize;
    let t_gpu0 = std::time::Instant::now();
    for _ in 0..iters {
        hadamard_quantize_weights_i8_gpu(
            &mut stream,
            &bw_buf,
            HadamardInputDtype::Bf16,
            &bi8,
            &bs8,
            bn,
            bk,
            DEFAULT_HADAMARD_SEED,
        )
        .unwrap();
    }
    stream.sync().unwrap();
    let gpu_ms = t_gpu0.elapsed().as_secs_f64() * 1e3 / iters as f64;
    let gb_per_s = ((bn * bk * 2) as f64 / 1e9) / (gpu_ms * 1e-3);
    println!(
        "Offline Weight Hadamard+I8 Quant [4096x5376 BF16]: CPU={cpu_ms:.2} ms vs GPU={gpu_ms:.2} ms ({:.1}x speedup, {gb_per_s:.1} GB/s)",
        cpu_ms / gpu_ms
    );
}

#[test]
fn test_nax_gemm_adaptive_tiles_splitk_lora_w4a8_and_mps_cached_perf() {
    let ctx = MetalContext::new().expect("MetalContext::new failed");
    let mut stream = ctx.new_stream().unwrap();
    let mut rng = Rng::new(0x7777_8888);

    // 1. Accuracy across ALL W8A8 tiles, epilogues, Split-K, W4A8 BF16, BF16 NAX 128x128, and cached MPS F16->F32.
    let (m, n, k) = (133usize, 300usize, 1024usize);
    let a_f32: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 0.6).collect();
    let w_f32: Vec<f32> = (0..n * k).map(|_| rng.next_f32() * 0.6).collect();
    let bias: Vec<f32> = (0..n).map(|_| rng.next_f32() * 0.4).collect();
    let rtype: Vec<u8> = (0..m).map(|i| (i % 3) as u8).collect();
    let gate_tbl: Vec<f32> = (0..3 * n).map(|_| rng.next_f32() * 0.5).collect();
    let init_res: Vec<f32> = (0..m * n).map(|_| rng.next_f32() * 0.3).collect();

    let mut ref_plain = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f64;
            for j in 0..k {
                acc += a_f32[r * k + j] as f64 * w_f32[c * k + j] as f64;
            }
            ref_plain[r * n + c] = acc as f32;
        }
    }

    let a_buf = ctx.buffer_from_slice(&a_f32).unwrap();
    let a_i8 = ctx.alloc_shared(m * k).unwrap();
    let sa = ctx.alloc_shared(m * 4).unwrap();
    hadamard_rotate_quant_i8(
        &mut stream,
        &a_buf,
        HadamardInputDtype::F32,
        &a_i8,
        &sa,
        m,
        k,
        DEFAULT_HADAMARD_SEED,
        HadamardQuantMode::Plain,
    )
    .unwrap();
    let qw = hadamard_rotate_weights_i8(&w_f32, n, k, DEFAULT_HADAMARD_SEED).unwrap();
    let (w_i8, sw) = qw.upload(&ctx).unwrap();
    let bias_buf = ctx.buffer_from_slice(&bias).unwrap();
    let rtype_buf = ctx.buffer_from_slice(&rtype).unwrap();
    let gate_buf = ctx.buffer_from_slice(&gate_tbl).unwrap();

    // Verify every W8A8 tile schedule in Plain mode.
    for tile in [
        W8A8NaxTile::Reg128x128,
        W8A8NaxTile::Tile32x256,
        W8A8NaxTile::Tile64x128,
        W8A8NaxTile::Tile64x256,
        W8A8NaxTile::Tile128x128,
        W8A8NaxTile::Tile128x256,
    ] {
        let out = ctx.alloc_shared(m * n * 4).unwrap();
        gemm_w8a8_nax_with_tile(
            &mut stream,
            &a_i8,
            &sa,
            &w_i8,
            &sw,
            &out,
            GemmOutputDtype::F32,
            m,
            n,
            k,
            &GemmEpilogue::default(),
            tile,
        )
        .unwrap();
        stream.sync().unwrap();
        let got = out.as_slice::<f32>().unwrap();
        let (se, sr) = got.iter().zip(&ref_plain).fold((0.0f64, 0.0f64), |(e, r), (&g, &t)| {
            let d = (g - t) as f64;
            (e + d * d, r + (t as f64) * (t as f64))
        });
        let rel = (se / sr).sqrt();
        assert!(rel < 1.5e-2, "W8A8 tile {tile:?} rel_err too high: {rel}");
    }

    // Verify NAX hardware LoRA across ranks 8, 16, 32 + Gate residual specialized epilogue!
    for rank in [8usize, 16, 32] {
        let lt: Vec<f32> = (0..m * rank).map(|_| rng.next_f32() * 0.3).collect();
        let lb: Vec<f32> = (0..n * rank).map(|_| rng.next_f32() * 0.3).collect();
        let lt_buf = ctx.buffer_from_slice(&lt).unwrap();
        let lb_buf = ctx.buffer_from_slice(&lb).unwrap();
        let out = ctx.buffer_from_slice(&init_res).unwrap();
        gemm_w8a8_nax(
            &mut stream,
            &a_i8,
            &sa,
            &w_i8,
            &sw,
            &out,
            GemmOutputDtype::F32,
            m,
            n,
            k,
            &GemmEpilogue {
                bias: Some(&bias_buf),
                residual_add: true,
                gate: Some((&rtype_buf, &gate_buf, n)),
                lora: Some((&lt_buf, &lb_buf, rank, 0.75)),
            },
        )
        .unwrap();
        stream.sync().unwrap();
        let got = out.as_slice::<f32>().unwrap();
        let mut se = 0.0f64;
        let mut sr = 0.0f64;
        for r in 0..m {
            let rt = rtype[r] as usize;
            for c in 0..n {
                let mut lr = 0.0f64;
                for j in 0..rank {
                    lr += lt[r * rank + j] as f64 * lb[c * rank + j] as f64;
                }
                let val = ref_plain[r * n + c] as f64 + 0.75 * lr + bias[c] as f64;
                let exp = init_res[r * n + c] as f64 + gate_tbl[rt * n + c] as f64 * val;
                let d = got[r * n + c] as f64 - exp;
                se += d * d;
                sr += exp * exp;
            }
        }
        let rel = (se / sr).sqrt();
        assert!(rel < 2e-2, "W8A8 NAX LoRA rank={rank} + gate res rel_err too high: {rel}");
    }

    // Verify Split-K (`k_splits = 4`) with bias + gate residual!
    let k_splits = 4usize;
    let partial = ctx.alloc_private(k_splits * m * n * 4).unwrap();
    let out_sk = ctx.buffer_from_slice(&init_res).unwrap();
    gemm_w8a8_nax_splitk(
        &mut stream,
        &a_i8,
        &sa,
        &w_i8,
        &sw,
        &partial,
        &out_sk,
        GemmOutputDtype::F32,
        m,
        n,
        k,
        k_splits,
        &GemmEpilogue {
            bias: Some(&bias_buf),
            residual_add: true,
            gate: Some((&rtype_buf, &gate_buf, n)),
            lora: None,
        },
    )
    .unwrap();
    stream.sync().unwrap();
    let got_sk = out_sk.as_slice::<f32>().unwrap();
    let mut se_sk = 0.0f64;
    let mut sr_sk = 0.0f64;
    for r in 0..m {
        let rt = rtype[r] as usize;
        for c in 0..n {
            let exp = init_res[r * n + c] as f64
                + gate_tbl[rt * n + c] as f64 * (ref_plain[r * n + c] as f64 + bias[c] as f64);
            let d = got_sk[r * n + c] as f64 - exp;
            se_sk += d * d;
            sr_sk += exp * exp;
        }
    }
    let rel_sk = (se_sk / sr_sk).sqrt();
    assert!(rel_sk < 2e-2, "Split-K W8A8 rel_err too high: {rel_sk}");
    assert_eq!(recommended_split_k(256, 5376, 14336), 4);
    assert_eq!(recommended_split_k(512, 5376, 7168), 2);

    // Verify W4A8 BF16 output + BF16 NAX adaptive 128x128 + cached MPS FP16->F32!
    let q4 = hadamard_rotate_weights_i4(&w_f32, n, k, 128, DEFAULT_HADAMARD_SEED).unwrap();
    let (w4_buf, s4_buf) = q4.upload(&ctx).unwrap();
    let out_w4_bf16 = ctx.alloc_shared(m * n * 2).unwrap();
    gemm_w4a8_nax_typed(
        &mut stream,
        &a_i8,
        &sa,
        &w4_buf,
        &s4_buf,
        &out_w4_bf16,
        GemmOutputDtype::Bf16,
        m,
        n,
        k,
        128,
        &GemmEpilogue::default(),
    )
    .unwrap();

    let a_bf16_buf = ctx
        .buffer_from_slice(&a_f32.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>())
        .unwrap();
    let w_bf16_buf = ctx
        .buffer_from_slice(&w_f32.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>())
        .unwrap();
    let out_bf16_nax = ctx.alloc_shared(m * n * 4).unwrap();
    gemm_bf16_nax_typed(
        &mut stream,
        &a_bf16_buf,
        &w_bf16_buf,
        &out_bf16_nax,
        GemmOutputDtype::F32,
        m,
        n,
        k,
        &GemmEpilogue::default(),
    )
    .unwrap();

    let a_f16_buf = ctx
        .buffer_from_slice(&a_f32.iter().map(|&v| f16::from_f32(v)).collect::<Vec<_>>())
        .unwrap();
    let w_f16_buf = ctx
        .buffer_from_slice(&w_f32.iter().map(|&v| f16::from_f32(v)).collect::<Vec<_>>())
        .unwrap();
    let out_mps_f32 = ctx.alloc_shared(m * n * 4).unwrap();
    gemm_fp16_to_f32_mps(
        &mut stream,
        &a_f16_buf,
        &w_f16_buf,
        &out_mps_f32,
        m,
        n,
        k,
        Some(&bias_buf),
    )
    .unwrap();
    stream.sync().unwrap();

    let rel_w4 = {
        let g = out_w4_bf16.as_slice::<bf16>().unwrap();
        let (se, sr) = g.iter().zip(&ref_plain).fold((0.0f64, 0.0f64), |(e, r), (x, &t)| {
            let d = x.to_f32() as f64 - t as f64;
            (e + d * d, r + (t as f64) * (t as f64))
        });
        (se / sr).sqrt()
    };
    let rel_bf16 = {
        let g = out_bf16_nax.as_slice::<f32>().unwrap();
        let (se, sr) = g.iter().zip(&ref_plain).fold((0.0f64, 0.0f64), |(e, r), (&x, &t)| {
            let d = (x - t) as f64;
            (e + d * d, r + (t as f64) * (t as f64))
        });
        (se / sr).sqrt()
    };
    let rel_mps = {
        let g = out_mps_f32.as_slice::<f32>().unwrap();
        let mut se = 0.0f64;
        let mut sr = 0.0f64;
        for r in 0..m {
            for c in 0..n {
                let exp = ref_plain[r * n + c] as f64 + bias[c] as f64;
                let d = g[r * n + c] as f64 - exp;
                se += d * d;
                sr += exp * exp;
            }
        }
        (se / sr).sqrt()
    };
    assert!(rel_w4 < 1.2e-1, "W4A8 BF16 rel_err {rel_w4}");
    assert!(rel_bf16 < 5e-3, "BF16 NAX 128x128 rel_err {rel_bf16}");
    assert!(rel_mps < 2e-3, "MPS FP16->F32 rel_err {rel_mps}");

    // 2. M5 Max Micro-Benchmarks on real FastH3 DiT shapes!
    let (bm, bn, bk) = (2048usize, 5376usize, 5376usize);
    let ba = ctx.alloc_private(bm * bk).unwrap();
    let bw = ctx.alloc_private(bn * bk).unwrap();
    let bsa = ctx.alloc_private(bm * 4).unwrap();
    let bsw = ctx.alloc_private(bn * 4).unwrap();
    let bout = ctx.alloc_private(bm * bn * 2).unwrap();
    let flops = 2.0 * (bm as f64) * (bn as f64) * (bk as f64);

    for (label, tile) in [
        ("Tile64x128 (4 SG, Legacy)", W8A8NaxTile::Tile64x128),
        ("Tile64x256 (8 SG)", W8A8NaxTile::Tile64x256),
        ("Tile128x128 (8 SG, Auto)", W8A8NaxTile::Tile128x128),
        ("Tile128x256 (16 SG)", W8A8NaxTile::Tile128x256),
        ("Reg128x128 (rumlx_nax::mma)", W8A8NaxTile::Reg128x128),
    ] {
        gemm_w8a8_nax_with_tile(
            &mut stream,
            &ba,
            &bsa,
            &bw,
            &bsw,
            &bout,
            GemmOutputDtype::Bf16,
            bm,
            bn,
            bk,
            &GemmEpilogue::default(),
            tile,
        )
        .unwrap();
        stream.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..8 {
            gemm_w8a8_nax_with_tile(
                &mut stream,
                &ba,
                &bsa,
                &bw,
                &bsw,
                &bout,
                GemmOutputDtype::Bf16,
                bm,
                bn,
                bk,
                &GemmEpilogue::default(),
                tile,
            )
            .unwrap();
        }
        stream.sync().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 8.0;
        let tops = (flops / (ms * 1e-3)) / 1e12;
        println!("M5 Max W8A8 [2048x5376x5376 BF16] {label}: {ms:.2} ms ({tops:.1} TOPS)");
    }

    // FC2 long-K Split-K benchmark (`M=256, N=5376, K=14336`):
    let (sm, sn, sk) = (256usize, 5376usize, 14336usize);
    let sa_fc2 = ctx.alloc_private(sm * sk).unwrap();
    let sw_fc2 = ctx.alloc_private(sn * sk).unwrap();
    let ssa = ctx.alloc_private(sm * 4).unwrap();
    let ssw = ctx.alloc_private(sn * 4).unwrap();
    let sout = ctx.alloc_private(sm * sn * 2).unwrap();
    let spart = ctx.alloc_private(4 * sm * sn * 4).unwrap();
    for &ks in &[1usize, 4usize] {
        gemm_w8a8_nax_splitk(
            &mut stream,
            &sa_fc2,
            &ssa,
            &sw_fc2,
            &ssw,
            &spart,
            &sout,
            GemmOutputDtype::Bf16,
            sm,
            sn,
            sk,
            ks,
            &GemmEpilogue::default(),
        )
        .unwrap();
        stream.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..8 {
            gemm_w8a8_nax_splitk(
                &mut stream,
                &sa_fc2,
                &ssa,
                &sw_fc2,
                &ssw,
                &spart,
                &sout,
                GemmOutputDtype::Bf16,
                sm,
                sn,
                sk,
                ks,
                &GemmEpilogue::default(),
            )
            .unwrap();
        }
        stream.sync().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 8.0;
        let tops = (2.0 * sm as f64 * sn as f64 * sk as f64 / (ms * 1e-3)) / 1e12;
        println!("M5 Max FC2 [256x5376x14336] split_k={ks}: {ms:.2} ms ({tops:.1} TOPS)");
    }
}

#[test]
fn test_dit_3_fused_kernels_accuracy_and_speedup() {
    let ctx = MetalContext::new().expect("MetalContext::new failed");
    let mut stream = ctx.new_stream().unwrap();
    let mut rng = Rng::new(0xABCD_EF01);

    // ------------------------------------------------------------------------
    // (a) `qkv_int8_split_qknorm_rope` (D=128, head_major=true, + gate_compress!)
    // ------------------------------------------------------------------------
    {
        let (m, k, heads, head_dim, rot_dim) = (75usize, 512usize, 4usize, 128usize, 96usize);
        let inner = heads * head_dim;
        let n_total = 4 * inner; // Q | K | V | gate_compress
        let eps = 1e-6f32;

        let act: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 0.5).collect();
        let w_qkv: Vec<f32> = (0..n_total * k).map(|_| rng.next_f32() * 0.4).collect();
        let bias: Vec<f32> = (0..n_total).map(|_| rng.next_f32() * 0.2).collect();
        let qnw: Vec<f32> = (0..head_dim).map(|_| 0.8 + rng.next_f32() * 0.3).collect();
        let knw: Vec<f32> = (0..head_dim).map(|_| 0.8 + rng.next_f32() * 0.3).collect();
        let half_rot = rot_dim / 2;
        let mut cos_tab = vec![0.0f32; m * half_rot];
        let mut sin_tab = vec![0.0f32; m * half_rot];
        for tok in 0..m {
            for i in 0..half_rot {
                let ang = (tok as f32 + 1.0) * (0.01 * (i as f32 + 1.0));
                cos_tab[tok * half_rot + i] = ang.cos();
                sin_tab[tok * half_rot + i] = ang.sin();
            }
        }

        let act_buf = ctx.buffer_from_slice(&act).unwrap();
        let act_i8 = ctx.alloc_shared(m * k).unwrap();
        let sa = ctx.alloc_shared(m * 4).unwrap();
        hadamard_rotate_quant_i8(
            &mut stream,
            &act_buf,
            HadamardInputDtype::F32,
            &act_i8,
            &sa,
            m,
            k,
            DEFAULT_HADAMARD_SEED,
            HadamardQuantMode::Plain,
        )
        .unwrap();
        let qw = hadamard_rotate_weights_i8(&w_qkv, n_total, k, DEFAULT_HADAMARD_SEED).unwrap();
        let (w_i8, sw) = qw.upload(&ctx).unwrap();

        let bias_buf = ctx.buffer_from_slice(&bias).unwrap();
        let qnw_buf = ctx.buffer_from_slice(&qnw).unwrap();
        let knw_buf = ctx.buffer_from_slice(&knw).unwrap();
        let cos_buf = ctx.buffer_from_slice(&cos_tab).unwrap();
        let sin_buf = ctx.buffer_from_slice(&sin_tab).unwrap();
        let q_out = ctx.alloc_shared(m * inner * 4).unwrap();
        let k_out = ctx.alloc_shared(m * inner * 4).unwrap();
        let v_out = ctx.alloc_shared(m * inner * 4).unwrap();
        let g_out = ctx.alloc_shared(m * inner * 4).unwrap();

        qkv_int8_split_qknorm_rope(
            &mut stream,
            &act_i8,
            &sa,
            &w_i8,
            &sw,
            Some(&bias_buf),
            Some(&qnw_buf),
            Some(&knw_buf),
            &cos_buf,
            &sin_buf,
            &q_out,
            &k_out,
            &v_out,
            Some((&g_out, inner)),
            GemmOutputDtype::F32,
            m,
            k,
            heads,
            head_dim,
            rot_dim,
            eps,
            true,
        )
        .unwrap();
        stream.sync().unwrap();

        // CPU reference
        let mut proj = vec![0.0f32; m * n_total];
        for r in 0..m {
            for c in 0..n_total {
                let mut s = bias[c] as f64;
                for j in 0..k {
                    s += act[r * k + j] as f64 * w_qkv[c * k + j] as f64;
                }
                proj[r * n_total + c] = s as f32;
            }
        }
        let mut ref_q = vec![0.0f32; heads * m * head_dim];
        let mut ref_k = vec![0.0f32; heads * m * head_dim];
        let mut ref_v = vec![0.0f32; heads * m * head_dim];
        let mut ref_g = vec![0.0f32; heads * m * head_dim];
        for tok in 0..m {
            for h in 0..heads {
                let out_off = (h * m + tok) * head_dim;
                for (stream_id, (dst, nw_opt)) in [
                    (&mut ref_q, Some(&qnw)),
                    (&mut ref_k, Some(&knw)),
                    (&mut ref_v, None),
                    (&mut ref_g, None),
                ]
                .into_iter()
                .enumerate()
                {
                    let src = &proj[tok * n_total + stream_id * inner + h * head_dim
                        ..tok * n_total + stream_id * inner + (h + 1) * head_dim];
                    if let Some(nw) = nw_opt {
                        let ss: f32 = src.iter().map(|x| x * x).sum::<f32>();
                        let inv = 1.0 / (ss / head_dim as f32 + eps).sqrt();
                        let normed: Vec<f32> = (0..head_dim).map(|d| src[d] * inv * nw[d]).collect();
                        for d in 0..head_dim {
                            dst[out_off + d] = if d < half_rot {
                                normed[d] * cos_tab[tok * half_rot + d]
                                    - normed[d + half_rot] * sin_tab[tok * half_rot + d]
                            } else if d < rot_dim {
                                let i = d - half_rot;
                                normed[d] * cos_tab[tok * half_rot + i]
                                    + normed[i] * sin_tab[tok * half_rot + i]
                            } else {
                                normed[d]
                            };
                        }
                    } else {
                        dst[out_off..out_off + head_dim].copy_from_slice(src);
                    }
                }
            }
        }

        let rel_err = |got: &[f32], exp: &[f32]| -> f64 {
            let (se, sr) = got.iter().zip(exp).fold((0.0f64, 0.0f64), |(e, r), (&a, &b)| {
                let d = (a - b) as f64;
                (e + d * d, r + (b as f64) * (b as f64))
            });
            (se / sr).sqrt()
        };
        let eq = rel_err(q_out.as_slice().unwrap(), &ref_q);
        let ek = rel_err(k_out.as_slice().unwrap(), &ref_k);
        let ev = rel_err(v_out.as_slice().unwrap(), &ref_v);
        let eg = rel_err(g_out.as_slice().unwrap(), &ref_g);
        println!("Fused qkv_int8_split_qknorm_rope (head_major+gate): Q={eq:.3e} K={ek:.3e} V={ev:.3e} Gate={eg:.3e}");
        assert!(eq < 2e-2 && ek < 2e-2 && ev < 2e-2 && eg < 2e-2);
    }

    // ------------------------------------------------------------------------
    // (b) `fc1_swiglu_int8` & `fc1_swiglu_hadamard_q8_nax`
    // ------------------------------------------------------------------------
    {
        let (m, n_half, k) = (96usize, 512usize, 512usize);
        let act: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 0.5).collect();
        let w_fc1: Vec<f32> = (0..2 * n_half * k).map(|_| rng.next_f32() * 0.4).collect();
        let bias: Vec<f32> = (0..2 * n_half).map(|_| rng.next_f32() * 0.2).collect();

        let act_buf = ctx.buffer_from_slice(&act).unwrap();
        let act_i8 = ctx.alloc_shared(m * k).unwrap();
        let sa = ctx.alloc_shared(m * 4).unwrap();
        hadamard_rotate_quant_i8(
            &mut stream,
            &act_buf,
            HadamardInputDtype::F32,
            &act_i8,
            &sa,
            m,
            k,
            DEFAULT_HADAMARD_SEED,
            HadamardQuantMode::Plain,
        )
        .unwrap();
        let qw = hadamard_rotate_weights_i8(&w_fc1, 2 * n_half, k, DEFAULT_HADAMARD_SEED).unwrap();
        let (w_i8, sw) = qw.upload(&ctx).unwrap();
        let bias_buf = ctx.buffer_from_slice(&bias).unwrap();
        let out_swiglu = ctx.alloc_shared(m * n_half * 4).unwrap();

        fc1_swiglu_int8(
            &mut stream,
            &act_i8,
            &sa,
            &w_i8,
            &sw,
            Some(&bias_buf),
            &out_swiglu,
            GemmOutputDtype::F32,
            m,
            n_half,
            k,
        )
        .unwrap();

        // Also test fused FC1+SwiGLU+Hadamard-256 -> INT8 output directly!
        let rot_scratch = ctx.alloc_private(m * n_half * 2).unwrap();
        let amax_scratch = ctx.alloc_private(m * 4).unwrap();
        let fc1_q8 = ctx.alloc_shared(m * n_half).unwrap();
        let fc1_s8 = ctx.alloc_shared(m * 4).unwrap();
        fc1_swiglu_hadamard_q8_nax(
            &mut stream,
            &act_i8,
            &sa,
            &w_i8,
            &sw,
            Some(&bias_buf),
            &rot_scratch,
            &amax_scratch,
            &fc1_q8,
            &fc1_s8,
            m,
            n_half,
            k,
            DEFAULT_HADAMARD_SEED,
            true,
        )
        .unwrap();
        stream.sync().unwrap();

        let mut ref_sw = vec![0.0f32; m * n_half];
        for r in 0..m {
            for c in 0..n_half {
                let mut u = bias[c] as f64;
                let mut g = bias[n_half + c] as f64;
                for j in 0..k {
                    u += act[r * k + j] as f64 * w_fc1[c * k + j] as f64;
                    g += act[r * k + j] as f64 * w_fc1[(n_half + c) * k + j] as f64;
                }
                let silu = g / (1.0 + (-g).exp());
                ref_sw[r * n_half + c] = (u * silu) as f32;
            }
        }
        let got_sw = out_swiglu.as_slice::<f32>().unwrap();
        let (se, sr) = got_sw.iter().zip(&ref_sw).fold((0.0f64, 0.0f64), |(e, r), (&a, &b)| {
            let d = (a - b) as f64;
            (e + d * d, r + (b as f64) * (b as f64))
        });
        let rel_sw = (se / sr).sqrt();
        assert!(rel_sw < 2.5e-2, "fc1_swiglu_int8 rel_err {rel_sw}");

        // Compare dequantized `fc1_q8 * fc1_s8` against Hadamard-rotated `ref_sw`!
        let q8 = fc1_q8.as_slice::<i8>().unwrap();
        let s8 = fc1_s8.as_slice::<f32>().unwrap();
        let mut se_q = 0.0f64;
        let mut sr_q = 0.0f64;
        for r in 0..m {
            let mut row_rot = vec![0.0f32; n_half];
            for blk in (0..n_half).step_by(256) {
                let mut tmp = [0.0f32; 256];
                for i in 0..256 {
                    tmp[i] = ref_sw[r * n_half + blk + i] * hadamard_sign(blk + i, DEFAULT_HADAMARD_SEED);
                }
                fwht_256_inplace(&mut tmp);
                row_rot[blk..blk + 256].copy_from_slice(&tmp);
            }
            for c in 0..n_half {
                let got = q8[r * n_half + c] as f64 * s8[r] as f64;
                let exp = row_rot[c] as f64;
                let d = got - exp;
                se_q += d * d;
                sr_q += exp * exp;
            }
        }
        let rel_q8 = (se_q / sr_q).sqrt();
        println!("Fused fc1_swiglu_int8 rel_err={rel_sw:.3e}, fc1_swiglu_hadamard_q8_nax rel_err={rel_q8:.3e}");
        assert!(rel_q8 < 3e-2, "fc1_swiglu_hadamard_q8_nax rel_err {rel_q8}");
    }

    // ------------------------------------------------------------------------
    // (c) `gate_residual_adaln_hadamard_q8` (Full sublayer boundary fusion!)
    // ------------------------------------------------------------------------
    {
        let (m, k) = (64usize, 1024usize);
        let eps = 1e-6f32;
        let res: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let del: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 0.5).collect();
        let rtype: Vec<u8> = (0..m).map(|i| (i % 2) as u8).collect();
        let gate: Vec<f32> = (0..2 * k).map(|_| rng.next_f32() * 0.7).collect();
        let norm_w: Vec<f32> = (0..k).map(|_| 0.9 + rng.next_f32() * 0.2).collect();
        let mod_tbl: Vec<f32> = (0..2 * 2 * k).map(|_| rng.next_f32() * 0.3).collect();
        let signs: Vec<f32> = (0..k).map(|c| hadamard_sign(c, DEFAULT_HADAMARD_SEED)).collect();

        let res_buf = ctx.buffer_from_slice(&res).unwrap();
        let del_buf = ctx.buffer_from_slice(&del).unwrap();
        let rt_buf = ctx.buffer_from_slice(&rtype).unwrap();
        let gate_buf = ctx.buffer_from_slice(&gate).unwrap();
        let nw_buf = ctx.buffer_from_slice(&norm_w).unwrap();
        let mod_buf = ctx.buffer_from_slice(&mod_tbl).unwrap();
        let signs_buf = ctx.buffer_from_slice(&signs).unwrap();
        let out_res = ctx.alloc_shared(m * k * 4).unwrap();
        let out_norm = ctx.alloc_shared(m * k * 4).unwrap();
        let out_i8 = ctx.alloc_shared(m * k).unwrap();
        let out_sc = ctx.alloc_shared(m * 4).unwrap();

        gate_residual_adaln_hadamard_q8(
            &mut stream,
            HadamardInputDtype::F32,
            &res_buf,
            &out_i8,
            &out_sc,
            m,
            k,
            &GateResAdalnConfig {
                delta: Some(&del_buf),
                gate: Some((&gate_buf, k)),
                out_residual: Some(&out_res),
                norm_w: Some(&nw_buf),
                mod_table: Some((&mod_buf, 2 * k)),
                rtype: Some(&rt_buf),
                signs_buf: Some(&signs_buf),
                out_normed: Some(&out_norm),
                mod_add_one: true,
                seed: 0,
                eps,
            },
        )
        .unwrap();
        stream.sync().unwrap();

        let got_res = out_res.as_slice::<f32>().unwrap();
        let got_norm = out_norm.as_slice::<f32>().unwrap();
        let got_i8 = out_i8.as_slice::<i8>().unwrap();
        let got_sc = out_sc.as_slice::<f32>().unwrap();

        let mut max_res_err = 0.0f32;
        let mut max_norm_err = 0.0f32;
        let mut max_q_diff = 0i32;
        for r in 0..m {
            let rt = rtype[r] as usize;
            let mut h = vec![0.0f32; k];
            let mut ss = 0.0f32;
            for c in 0..k {
                h[c] = res[r * k + c] + gate[rt * k + c] * del[r * k + c];
                max_res_err = max_res_err.max((got_res[r * k + c] - h[c]).abs());
                ss += h[c] * h[c];
            }
            let inv = 1.0 / (ss / k as f32 + eps).sqrt();
            let mut y = vec![0.0f32; k];
            for c in 0..k {
                let sc = 1.0 + mod_tbl[rt * 2 * k + c];
                let sh = mod_tbl[rt * 2 * k + k + c];
                y[c] = h[c] * inv * norm_w[c] * sc + sh;
                max_norm_err = max_norm_err.max((got_norm[r * k + c] - y[c]).abs());
            }
            let mut rot = vec![0.0f32; k];
            for blk in (0..k).step_by(256) {
                let mut tmp = [0.0f32; 256];
                for i in 0..256 {
                    tmp[i] = y[blk + i] * signs[blk + i];
                }
                fwht_256_inplace(&mut tmp);
                rot[blk..blk + 256].copy_from_slice(&tmp);
            }
            let amax = rot.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            assert!((got_sc[r] - scale).abs() / scale < 1e-4);
            for c in 0..k {
                let q_exp = (rot[c] / scale).round().clamp(-127.0, 127.0) as i8;
                max_q_diff = max_q_diff.max((got_i8[r * k + c] as i32 - q_exp as i32).abs());
            }
        }
        println!(
            "Fused gate_residual_adaln_hadamard_q8: res_err={max_res_err:.2e}, norm_err={max_norm_err:.2e}, max_i8_diff={max_q_diff}"
        );
        assert!(max_res_err < 1e-5);
        assert!(max_norm_err < 2e-5);
        assert!(max_q_diff <= 1);
    }

    // ------------------------------------------------------------------------
    // M5 Max Micro-Benchmark: Fused FC1+SwiGLU vs Unfused FC1 + SwiGLU [2048, 14336, 5376]
    // ------------------------------------------------------------------------
    {
        let (bm, bn_half, bk) = (2048usize, 14336usize, 5376usize);
        let a = ctx.alloc_private(bm * bk).unwrap();
        let sa = ctx.alloc_private(bm * 4).unwrap();
        let w = ctx.alloc_private(2 * bn_half * bk).unwrap();
        let sw = ctx.alloc_private(2 * bn_half * 4).unwrap();
        let full_out = ctx.alloc_private(bm * 2 * bn_half * 2).unwrap();
        let sw_out = ctx.alloc_private(bm * bn_half * 2).unwrap();
        let q_out = ctx.alloc_private(bm * bn_half).unwrap();
        let q_sc = ctx.alloc_private(bm * 4).unwrap();
        let amax_sc = ctx.alloc_private(bm * 4).unwrap();

        // Warmup & measure unfused: W8A8 [2048, 28672, 5376] BF16 + HadamardQuant(SwiGLU)
        gemm_w8a8_nax(&mut stream, &a, &sa, &w, &sw, &full_out, GemmOutputDtype::Bf16, bm, 2 * bn_half, bk, &GemmEpilogue::default()).unwrap();
        hadamard_rotate_quant_i8(&mut stream, &full_out, HadamardInputDtype::Bf16, &q_out, &q_sc, bm, bn_half, DEFAULT_HADAMARD_SEED, HadamardQuantMode::SwiGlu).unwrap();
        stream.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..4 {
            gemm_w8a8_nax(&mut stream, &a, &sa, &w, &sw, &full_out, GemmOutputDtype::Bf16, bm, 2 * bn_half, bk, &GemmEpilogue::default()).unwrap();
            hadamard_rotate_quant_i8(&mut stream, &full_out, HadamardInputDtype::Bf16, &q_out, &q_sc, bm, bn_half, DEFAULT_HADAMARD_SEED, HadamardQuantMode::SwiGlu).unwrap();
        }
        stream.sync().unwrap();
        let unfused_ms = t0.elapsed().as_secs_f64() * 1e3 / 4.0;

        // Warmup & measure fused `fc1_swiglu_int8` (BF16) + `fc1_swiglu_hadamard_q8_nax` (direct INT8!)
        fc1_swiglu_int8(&mut stream, &a, &sa, &w, &sw, None, &sw_out, GemmOutputDtype::Bf16, bm, bn_half, bk).unwrap();
        stream.sync().unwrap();
        let t1 = std::time::Instant::now();
        for _ in 0..4 {
            fc1_swiglu_int8(&mut stream, &a, &sa, &w, &sw, None, &sw_out, GemmOutputDtype::Bf16, bm, bn_half, bk).unwrap();
        }
        stream.sync().unwrap();
        let fused_bf16_ms = t1.elapsed().as_secs_f64() * 1e3 / 4.0;

        fc1_swiglu_hadamard_q8_nax(&mut stream, &a, &sa, &w, &sw, None, &sw_out, &amax_sc, &q_out, &q_sc, bm, bn_half, bk, DEFAULT_HADAMARD_SEED, true).unwrap();
        stream.sync().unwrap();
        let t2 = std::time::Instant::now();
        for _ in 0..4 {
            fc1_swiglu_hadamard_q8_nax(&mut stream, &a, &sa, &w, &sw, None, &sw_out, &amax_sc, &q_out, &q_sc, bm, bn_half, bk, DEFAULT_HADAMARD_SEED, true).unwrap();
        }
        stream.sync().unwrap();
        let fused_q8_ms = t2.elapsed().as_secs_f64() * 1e3 / 4.0;

        println!(
            "M5 Max DiT FC1+SwiGLU [2048x14336x5376]: Unfused(W8A8+SwiGLU+WHT+Q8)={unfused_ms:.2} ms | Fused fc1_swiglu_int8={fused_bf16_ms:.2} ms | Fused fc1_swiglu_hadamard_q8={fused_q8_ms:.2} ms"
        );
    }
}

#[test]
fn test_nax_attention_qk8_head_major_and_causal_gqa_perf() {
    let ctx = MetalContext::new().expect("MetalContext::new failed");
    let mut stream = ctx.new_stream().unwrap();
    let mut rng = Rng::new(0x55AA_66BB);

    // 1. Causal GQA Attention accuracy (Qwen3-VL-32B ratio 8:1 -> 16Q / 2KV, D=128, T=97).
    {
        let (tokens, q_heads, kv_heads, head_dim) = (97usize, 16usize, 2usize, 128usize);
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let q: Vec<f32> = (0..tokens * q_heads * head_dim).map(|_| rng.next_f32() * 0.5).collect();
        let k: Vec<f32> = (0..tokens * kv_heads * head_dim).map(|_| rng.next_f32() * 0.5).collect();
        let v: Vec<f32> = (0..tokens * kv_heads * head_dim).map(|_| rng.next_f32() * 0.5).collect();

        let mut expected = vec![0.0f32; tokens * q_heads * head_dim];
        let group = q_heads / kv_heads;
        for h in 0..q_heads {
            let kvh = h / group;
            for qi in 0..tokens {
                let mut scores = vec![0.0f64; qi + 1];
                let mut max_s = f64::NEG_INFINITY;
                for ki in 0..=qi {
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += q[(qi * q_heads + h) * head_dim + d] as f64
                            * k[(ki * kv_heads + kvh) * head_dim + d] as f64;
                    }
                    let s = dot * scale as f64;
                    scores[ki] = s;
                    max_s = max_s.max(s);
                }
                let mut denom = 0.0f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                for d in 0..head_dim {
                    let mut acc = 0.0f64;
                    for ki in 0..=qi {
                        acc += (scores[ki] / denom) * v[(ki * kv_heads + kvh) * head_dim + d] as f64;
                    }
                    expected[(qi * q_heads + h) * head_dim + d] = acc as f32;
                }
            }
        }

        let qh = ctx.buffer_from_slice(&q.iter().map(|&x| f16::from_f32(x)).collect::<Vec<_>>()).unwrap();
        let kh = ctx.buffer_from_slice(&k.iter().map(|&x| f16::from_f32(x)).collect::<Vec<_>>()).unwrap();
        let vh = ctx.buffer_from_slice(&v.iter().map(|&x| f16::from_f32(x)).collect::<Vec<_>>()).unwrap();
        let out_f16 = ctx.alloc_shared(tokens * q_heads * head_dim * 2).unwrap();
        causal_gqa_attention_f16(
            &mut stream, &qh, &kh, &vh, &out_f16, tokens, q_heads, kv_heads, head_dim, scale,
        )
        .unwrap();

        let qb = ctx.buffer_from_slice(&q.iter().map(|&x| bf16::from_f32(x)).collect::<Vec<_>>()).unwrap();
        let kb = ctx.buffer_from_slice(&k.iter().map(|&x| bf16::from_f32(x)).collect::<Vec<_>>()).unwrap();
        let vb = ctx.buffer_from_slice(&v.iter().map(|&x| bf16::from_f32(x)).collect::<Vec<_>>()).unwrap();
        let out_bf16 = ctx.alloc_shared(tokens * q_heads * head_dim * 2).unwrap();
        causal_gqa_attention_bf16(
            &mut stream, &qb, &kb, &vb, &out_bf16, tokens, q_heads, kv_heads, head_dim, scale,
        )
        .unwrap();

        // Also test INT8 QK quantized Causal GQA with 128-pt WHT smoothing!
        let q_i8 = ctx.alloc_private(tokens * q_heads * head_dim).unwrap();
        let k_i8 = ctx.alloc_private(tokens * kv_heads * head_dim).unwrap();
        let q_sc = ctx.alloc_private(tokens * q_heads * 4).unwrap();
        let k_sc = ctx.alloc_private(tokens * kv_heads * 4).unwrap();
        let out_qk8 = ctx.alloc_shared(tokens * q_heads * head_dim * 2).unwrap();
        quantize_qk_int8(&mut stream, &qh, VsaAttentionDtype::F16, &q_i8, &q_sc, tokens, q_heads, head_dim, false, true).unwrap();
        quantize_qk_int8(&mut stream, &kh, VsaAttentionDtype::F16, &k_i8, &k_sc, tokens, kv_heads, head_dim, false, true).unwrap();
        flash_attention_dense_qk8(
            &mut stream, &q_i8, &k_i8, &q_sc, &k_sc, &vh, &out_qk8, VsaAttentionDtype::F16,
            tokens, q_heads, kv_heads, head_dim, scale, true, false,
        )
        .unwrap();
        stream.sync().unwrap();

        let err_f16 = out_f16.as_slice::<f16>().unwrap().iter().zip(&expected).fold(0.0f32, |m, (a, b)| m.max((a.to_f32() - b).abs()));
        let err_bf16 = out_bf16.as_slice::<bf16>().unwrap().iter().zip(&expected).fold(0.0f32, |m, (a, b)| m.max((a.to_f32() - b).abs()));
        let err_qk8 = out_qk8.as_slice::<f16>().unwrap().iter().zip(&expected).fold(0.0f32, |m, (a, b)| m.max((a.to_f32() - b).abs()));
        println!("Causal GQA [T=97, 16Q/2KV, D=128]: err_f16={err_f16:.3e}, err_bf16={err_bf16:.3e}, err_qk8_wht={err_qk8:.3e}");
        assert!(err_f16 < 2e-3);
        assert!(err_bf16 < 1.5e-2);
        assert!(err_qk8 < 2e-2);
    }

    // 2. Head-major VSA & QK8 VSA accuracy check.
    {
        let plan = VsaTilePlan::from_tile_lengths(2, &[64, 21, 64, 64, 39, 64, 64, 29]).unwrap();
        let tokens = plan.total_tokens();
        let (heads, dim) = (4usize, 128usize);
        let scale = 1.0f32 / (dim as f32).sqrt();
        let sparsity = 0.5;
        let kept = plan.kept_video_tiles(sparsity);
        let total = tokens * heads * dim;
        let q: Vec<f32> = (0..total).map(|_| rng.next_f32() * 0.5).collect();
        let k: Vec<f32> = (0..total).map(|_| rng.next_f32() * 0.5).collect();
        let v: Vec<f32> = (0..total).map(|_| rng.next_f32() * 0.5).collect();
        let g: Vec<f32> = (0..total).map(|_| rng.next_f32() * 0.4).collect();
        let expected_tm = cpu_vsa_reference(&q, &k, &v, Some(&g), &plan, heads, dim, scale, kept);

        // Transpose [T, H, D] -> head-major [H, T, D]
        let to_hm = |src: &[f32]| -> Vec<f16> {
            let mut dst = vec![f16::ZERO; total];
            for t in 0..tokens {
                for h in 0..heads {
                    for d in 0..dim {
                        dst[(h * tokens + t) * dim + d] = f16::from_f32(src[(t * heads + h) * dim + d]);
                    }
                }
            }
            dst
        };
        let qhm = ctx.buffer_from_slice(&to_hm(&q)).unwrap();
        let khm = ctx.buffer_from_slice(&to_hm(&k)).unwrap();
        let vhm = ctx.buffer_from_slice(&to_hm(&v)).unwrap();
        let ghm = ctx.buffer_from_slice(&to_hm(&g)).unwrap();
        let out_hm = ctx.alloc_shared(total * 2).unwrap();
        vsa_attention_forward_head_major(
            &mut stream, &qhm, &khm, &vhm, Some(&ghm), &out_hm, &plan, heads, dim, scale,
            sparsity, VsaAttentionDtype::F16, None,
        )
        .unwrap();

        let qi8 = ctx.alloc_private(total).unwrap();
        let ki8 = ctx.alloc_private(total).unwrap();
        let qsc = ctx.alloc_private(tokens * heads * 4).unwrap();
        let ksc = ctx.alloc_private(tokens * heads * 4).unwrap();
        let out_qk8 = ctx.alloc_shared(total * 2).unwrap();
        quantize_qk_int8(&mut stream, &qhm, VsaAttentionDtype::F16, &qi8, &qsc, tokens, heads, dim, true, true).unwrap();
        quantize_qk_int8(&mut stream, &khm, VsaAttentionDtype::F16, &ki8, &ksc, tokens, heads, dim, true, true).unwrap();
        vsa_attention_forward_qk8(
            &mut stream, &qhm, &khm, &qi8, &ki8, &qsc, &ksc, &vhm, Some(&ghm), &out_qk8, &plan,
            heads, dim, scale, sparsity, VsaAttentionDtype::F16, true, None,
        )
        .unwrap();
        stream.sync().unwrap();

        let hm_got = out_hm.as_slice::<f16>().unwrap();
        let qk8_got = out_qk8.as_slice::<f16>().unwrap();
        let mut max_hm = 0.0f32;
        let mut max_qk8 = 0.0f32;
        for t in 0..tokens {
            for h in 0..heads {
                for d in 0..dim {
                    let e = expected_tm[(t * heads + h) * dim + d];
                    let hi = (h * tokens + t) * dim + d;
                    max_hm = max_hm.max((hm_got[hi].to_f32() - e).abs());
                    max_qk8 = max_qk8.max((qk8_got[hi].to_f32() - e).abs());
                }
            }
        }
        println!("Head-major VSA [D=128]: NAX FP16 err={max_hm:.3e}, NAX QK8 err={max_qk8:.3e}");
        assert!(max_hm < 2e-3);
        assert!(max_qk8 < 2e-2);
    }

    // 3. M5 Max Attention A/B Micro-Benchmarks: Metal 3.1 (upgraded) vs Metal 4 NAX vs Metal 4 NAX QK8!
    {
        let (tokens, heads, dim) = (1797usize, 32usize, 64usize);
        let scale = 1.0f32 / (dim as f32).sqrt();
        let n_el = tokens * heads * dim;
        let q = ctx.alloc_private(n_el * 2).unwrap();
        let k = ctx.alloc_private(n_el * 2).unwrap();
        let v = ctx.alloc_private(n_el * 2).unwrap();
        let o = ctx.alloc_private(n_el * 2).unwrap();
        let qi8 = ctx.alloc_private(n_el).unwrap();
        let ki8 = ctx.alloc_private(n_el).unwrap();
        let qsc = ctx.alloc_private(tokens * heads * 4).unwrap();
        let ksc = ctx.alloc_private(tokens * heads * 4).unwrap();

        flash_attention_dense_m31(&mut stream, &q, &k, &v, &o, tokens, heads, dim, scale, VsaAttentionDtype::F16).unwrap();
        stream.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..5 {
            flash_attention_dense_m31(&mut stream, &q, &k, &v, &o, tokens, heads, dim, scale, VsaAttentionDtype::F16).unwrap();
        }
        stream.sync().unwrap();
        let m31_ms = t0.elapsed().as_secs_f64() * 1e3 / 5.0;

        flash_attention_dense_f16(&mut stream, &q, &k, &v, &o, tokens, heads, dim, scale).unwrap();
        stream.sync().unwrap();
        let t1 = std::time::Instant::now();
        for _ in 0..5 {
            flash_attention_dense_f16(&mut stream, &q, &k, &v, &o, tokens, heads, dim, scale).unwrap();
        }
        stream.sync().unwrap();
        let nax_ms = t1.elapsed().as_secs_f64() * 1e3 / 5.0;

        flash_attention_dense_qk8(&mut stream, &qi8, &ki8, &qsc, &ksc, &v, &o, VsaAttentionDtype::F16, tokens, heads, heads, dim, scale, false, false).unwrap();
        stream.sync().unwrap();
        let t2 = std::time::Instant::now();
        for _ in 0..5 {
            flash_attention_dense_qk8(&mut stream, &qi8, &ki8, &qsc, &ksc, &v, &o, VsaAttentionDtype::F16, tokens, heads, heads, dim, scale, false, false).unwrap();
        }
        stream.sync().unwrap();
        let qk8_ms = t2.elapsed().as_secs_f64() * 1e3 / 5.0;
        println!(
            "M5 Max VideoVAE FlashAttn [T=1797, H=32, D=64]: M3.1-direct={m31_ms:.2} ms | NAX-FP16={nax_ms:.2} ms | NAX-QK8={qk8_ms:.2} ms"
        );

        // VSA DiT [T=7898, H=56, D=128]: M3.1 vs NAX FP16 vs NAX QK8 (head-major)
        let mut lens = vec![64usize; 120];
        lens.push(64);
        lens.push(64);
        lens.push(64);
        lens.push(26);
        let plan = VsaTilePlan::from_tile_lengths(4, &lens).unwrap();
        let vt = plan.total_tokens();
        let (vh, vd) = (56usize, 128usize);
        let vn = vt * vh * vd;
        let vq = ctx.alloc_private(vn * 2).unwrap();
        let vk = ctx.alloc_private(vn * 2).unwrap();
        let vv = ctx.alloc_private(vn * 2).unwrap();
        let vg = ctx.alloc_private(vn * 2).unwrap();
        let vo = ctx.alloc_private(vn * 2).unwrap();
        let vqi8 = ctx.alloc_private(vn).unwrap();
        let vki8 = ctx.alloc_private(vn).unwrap();
        let vqsc = ctx.alloc_private(vt * vh * 4).unwrap();
        let vksc = ctx.alloc_private(vt * vh * 4).unwrap();
        let scratch = VsaScratch::new(&ctx, &plan, vh, vd).unwrap();
        let vscale = 1.0f32 / (vd as f32).sqrt();

        vsa_attention_forward_m31(&mut stream, &vq, &vk, &vv, Some(&vg), &vo, &plan, vh, vd, vscale, 0.9, VsaAttentionDtype::F16, Some(&scratch)).unwrap();
        stream.sync().unwrap();
        let tv0 = std::time::Instant::now();
        for _ in 0..3 {
            vsa_attention_forward_m31(&mut stream, &vq, &vk, &vv, Some(&vg), &vo, &plan, vh, vd, vscale, 0.9, VsaAttentionDtype::F16, Some(&scratch)).unwrap();
        }
        stream.sync().unwrap();
        let vm31_ms = tv0.elapsed().as_secs_f64() * 1e3 / 3.0;

        vsa_attention_forward_head_major(&mut stream, &vq, &vk, &vv, Some(&vg), &vo, &plan, vh, vd, vscale, 0.9, VsaAttentionDtype::F16, Some(&scratch)).unwrap();
        stream.sync().unwrap();
        let tv1 = std::time::Instant::now();
        for _ in 0..3 {
            vsa_attention_forward_head_major(&mut stream, &vq, &vk, &vv, Some(&vg), &vo, &plan, vh, vd, vscale, 0.9, VsaAttentionDtype::F16, Some(&scratch)).unwrap();
        }
        stream.sync().unwrap();
        let vnax_hm_ms = tv1.elapsed().as_secs_f64() * 1e3 / 3.0;

        vsa_attention_forward_qk8(&mut stream, &vq, &vk, &vqi8, &vki8, &vqsc, &vksc, &vv, Some(&vg), &vo, &plan, vh, vd, vscale, 0.9, VsaAttentionDtype::F16, true, Some(&scratch)).unwrap();
        stream.sync().unwrap();
        let tv2 = std::time::Instant::now();
        for _ in 0..3 {
            vsa_attention_forward_qk8(&mut stream, &vq, &vk, &vqi8, &vki8, &vqsc, &vksc, &vv, Some(&vg), &vo, &plan, vh, vd, vscale, 0.9, VsaAttentionDtype::F16, true, Some(&scratch)).unwrap();
        }
        stream.sync().unwrap();
        let vqk8_ms = tv2.elapsed().as_secs_f64() * 1e3 / 3.0;
        println!(
            "M5 Max DiT VSA [T={vt}, H=56, D=128]: M3.1-direct={vm31_ms:.2} ms | NAX-FP16-HM={vnax_hm_ms:.2} ms | NAX-QK8-HM={vqk8_ms:.2} ms"
        );

        // TextEncoder Qwen3-VL-32B Causal GQA benchmark [T=512, 64Q/8KV, D=128]
        let (tt, tqh, tkvh, td) = (512usize, 64usize, 8usize, 128usize);
        let tq = ctx.alloc_private(tt * tqh * td * 2).unwrap();
        let tk = ctx.alloc_private(tt * tkvh * td * 2).unwrap();
        let tv = ctx.alloc_private(tt * tkvh * td * 2).unwrap();
        let to = ctx.alloc_private(tt * tqh * td * 2).unwrap();
        causal_gqa_attention_bf16(&mut stream, &tq, &tk, &tv, &to, tt, tqh, tkvh, td, vscale).unwrap();
        stream.sync().unwrap();
        let tg0 = std::time::Instant::now();
        for _ in 0..10 {
            causal_gqa_attention_bf16(&mut stream, &tq, &tk, &tv, &to, tt, tqh, tkvh, td, vscale).unwrap();
        }
        stream.sync().unwrap();
        let gqa_ms = tg0.elapsed().as_secs_f64() * 1e3 / 10.0;
        println!(
            "M5 Max Qwen3-VL-32B Causal GQA [T=512, 64Q/8KV, D=128 BF16]: {gqa_ms:.2} ms/layer (64 layers est = {:.1} ms)",
            gqa_ms * 64.0
        );
    }
}

#[test]
fn test_gpu_audio_vae_video_vae_and_elementwise_ops_accuracy() {
    let ctx = MetalContext::new().expect("MetalContext::new failed");
    let mut stream = ctx.new_stream().unwrap();
    let mut rng = Rng::new(0xCAFE_1357);

    // 1. AudioVAE 12-tap anti-alias SnakeBeta + plain SnakeBeta + causal im2col + col2im + add_scaled + clip.
    {
        let (b, len, ch) = (2usize, 37usize, 16usize);
        let input: Vec<f32> = (0..b * len * ch).map(|_| rng.next_f32() * 1.5).collect();
        let alpha: Vec<f32> = (0..ch).map(|_| rng.next_f32() * 0.5).collect();
        let beta: Vec<f32> = (0..ch).map(|_| rng.next_f32() * 0.5).collect();
        let up_f: Vec<f32> = (0..12).map(|i| 0.05 + 0.01 * i as f32).collect();
        let down_f: Vec<f32> = (0..12).map(|i| 0.12 - 0.008 * i as f32).collect();

        let in_buf = ctx.buffer_from_slice(&input).unwrap();
        let a_buf = ctx.buffer_from_slice(&alpha).unwrap();
        let b_buf = ctx.buffer_from_slice(&beta).unwrap();
        let up_buf = ctx.buffer_from_slice(&up_f).unwrap();
        let dn_buf = ctx.buffer_from_slice(&down_f).unwrap();
        let out_aa = ctx.alloc_shared(input.len() * 4).unwrap();
        let out_plain = ctx.alloc_shared(input.len() * 4).unwrap();

        audio_alias_free_snake_f32(&mut stream, &in_buf, &a_buf, &b_buf, &up_buf, &dn_buf, &out_aa, b, len, ch, true).unwrap();
        audio_snake_beta_f32(&mut stream, &in_buf, &a_buf, &b_buf, &out_plain, b, len, ch, true).unwrap();

        // Causal Conv1d im2col (kernel=5, dilation=2, stride=1, pad_left=8, chunked row_offset=5)
        let (ks, dil, st, pad_l) = (5usize, 2usize, 1usize, 8usize);
        let out_len = len;
        let row_off = 5usize;
        let chunk_rows = b * out_len - row_off;
        let col_buf = ctx.alloc_shared(chunk_rows * ks * ch * 4).unwrap();
        audio_causal_conv1d_im2col_f32(&mut stream, &in_buf, &col_buf, b, len, ch, ks, dil, st, pad_l, out_len, row_off, chunk_rows).unwrap();

        // ConvTranspose1d col2im + bias
        let (ct_in_len, ct_k, ct_st, ct_pad) = (13usize, 8usize, 4usize, 2usize);
        let ct_out_len = (ct_in_len - 1) * ct_st + ct_k - 2 * ct_pad;
        let ct_col: Vec<f32> = (0..b * ct_in_len * ct_k * ch).map(|_| rng.next_f32()).collect();
        let ct_bias: Vec<f32> = (0..ch).map(|_| rng.next_f32() * 0.2).collect();
        let ct_col_buf = ctx.buffer_from_slice(&ct_col).unwrap();
        let ct_bias_buf = ctx.buffer_from_slice(&ct_bias).unwrap();
        let ct_y_buf = ctx.alloc_shared(b * ct_out_len * ch * 4).unwrap();
        audio_conv_transpose1d_col2im_f32(&mut stream, &ct_col_buf, Some(&ct_bias_buf), &ct_y_buf, b, ct_in_len, ct_out_len, ch, ct_k, ct_st, ct_pad).unwrap();

        // audio_add_scaled_f32 + audio_clip_f32
        let sum_buf = ctx.alloc_shared(input.len() * 4).unwrap();
        let clip_buf = ctx.alloc_shared(input.len() * 4).unwrap();
        audio_add_scaled_f32(&mut stream, &in_buf, &out_plain, &sum_buf, input.len(), 0.5, 0.5).unwrap();
        audio_clip_f32(&mut stream, &sum_buf, &clip_buf, input.len(), -0.75, 0.75).unwrap();
        stream.sync().unwrap();

        // CPU reference for 12-tap anti-alias SnakeBeta
        let got_aa = out_aa.as_slice::<f32>().unwrap();
        let mut max_aa_err = 0.0f32;
        for bi in 0..b {
            for t in 0..len {
                for c in 0..ch {
                    let av = alpha[c].exp();
                    let ib = 1.0 / (beta[c].exp() + 1e-9);
                    let mut res = 0.0f32;
                    for dk in 0..12isize {
                        let up_t = ((t as isize) * 2 + dk - 5).clamp(0, (len * 2 - 1) as isize);
                        let raw_t = up_t + 15;
                        let mut up_v = 0.0f32;
                        let mut uk = raw_t & 1;
                        while uk < 12 {
                            let num = raw_t - uk;
                            if num >= 0 {
                                let src_t = ((num >> 1) - 5).clamp(0, (len - 1) as isize) as usize;
                                up_v += input[(bi * len + src_t) * ch + c] * (2.0 * up_f[uk as usize]);
                            }
                            uk += 2;
                        }
                        let s = (av * up_v).sin();
                        res += (up_v + s * s * ib) * down_f[dk as usize];
                    }
                    max_aa_err = max_aa_err.max((got_aa[(bi * len + t) * ch + c] - res).abs());
                }
            }
        }
        assert!(max_aa_err < 2e-5, "audio_alias_free_snake_f32 err {max_aa_err}");

        // Verify causal im2col
        let got_col = col_buf.as_slice::<f32>().unwrap();
        for r in 0..chunk_rows {
            let row = r + row_off;
            let bi = row / out_len;
            let t_out = row % out_len;
            for tap in 0..ks {
                let src_t = (t_out * st + tap * dil) as isize - pad_l as isize;
                for c in 0..ch {
                    let exp = if src_t >= 0 && (src_t as usize) < len {
                        input[(bi * len + src_t as usize) * ch + c]
                    } else {
                        0.0
                    };
                    assert_eq!(got_col[(r * ks + tap) * ch + c], exp);
                }
            }
        }

        // Verify col2im scatter-equivalent gather + bias
        let got_ct = ct_y_buf.as_slice::<f32>().unwrap();
        let mut ref_ct = vec![0.0f32; b * ct_out_len * ch];
        for bi in 0..b {
            for t in 0..ct_out_len {
                for c in 0..ch {
                    ref_ct[(bi * ct_out_len + t) * ch + c] = ct_bias[c];
                }
            }
            for ti in 0..ct_in_len {
                for tap in 0..ct_k {
                    let out_t = (ti * ct_st + tap) as isize - ct_pad as isize;
                    if out_t >= 0 && (out_t as usize) < ct_out_len {
                        for c in 0..ch {
                            ref_ct[(bi * ct_out_len + out_t as usize) * ch + c] +=
                                ct_col[((bi * ct_in_len + ti) * ct_k + tap) * ch + c];
                        }
                    }
                }
            }
        }
        let max_ct_err = got_ct.iter().zip(&ref_ct).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(max_ct_err < 1e-5, "audio_conv_transpose1d_col2im_f32 err {max_ct_err}");

        let got_clip = clip_buf.as_slice::<f32>().unwrap();
        let got_plain = out_plain.as_slice::<f32>().unwrap();
        for i in 0..input.len() {
            let exp = (0.5 * input[i] + 0.5 * got_plain[i]).clamp(-0.75, 0.75);
            assert!((got_clip[i] - exp).abs() < 1e-5);
        }

        // Micro-benchmark 12-tap SnakeBeta on realistic AudioVAE tensor [1, 8000, 128]
        let (bl, bc) = (8000usize, 128usize);
        let b_in = ctx.alloc_private(bl * bc * 4).unwrap();
        let b_out = ctx.alloc_private(bl * bc * 4).unwrap();
        let b_a = ctx.alloc_private(bc * 4).unwrap();
        let b_b = ctx.alloc_private(bc * 4).unwrap();
        audio_alias_free_snake_f32(&mut stream, &b_in, &b_a, &b_b, &up_buf, &dn_buf, &b_out, 1, bl, bc, true).unwrap();
        stream.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            audio_alias_free_snake_f32(&mut stream, &b_in, &b_a, &b_b, &up_buf, &dn_buf, &b_out, 1, bl, bc, true).unwrap();
        }
        stream.sync().unwrap();
        println!(
            "M5 Max AudioVAE GPU 12-tap SnakeBeta [1, 8000, 128]: {:.3} ms/call",
            t0.elapsed().as_secs_f64() * 1e3 / 10.0
        );
    }

    // 2. Elementwise + VideoVAE + TextEncoder GPU ops:
    //    `swiglu_{f16,f32_to_f16,f32_to_bf16}`, `swiglu_split_*`, `gated_residual_*`,
    //    `rms_norm_{f16,f32_to_bf16,f32_to_f16}`, `layernorm_silu_*`, `qkv_split_rope_vit`,
    //    `gelu_approx_*`, `video_unpatchify_*`, `video_blend_tile_f32`, `video_temporal_crossfade_f32`.
    {
        let (rows, cols) = (17usize, 64usize);
        let packed: Vec<f32> = (0..rows * 2 * cols).map(|_| rng.next_f32()).collect();
        let packed_f16: Vec<f16> = packed.iter().map(|&v| f16::from_f32(v)).collect();
        let pf32_buf = ctx.buffer_from_slice(&packed).unwrap();
        let pf16_buf = ctx.buffer_from_slice(&packed_f16).unwrap();
        let sw_f16 = ctx.alloc_shared(rows * cols * 2).unwrap();
        let sw_f32_f16 = ctx.alloc_shared(rows * cols * 2).unwrap();
        let sw_f32_bf16 = ctx.alloc_shared(rows * cols * 2).unwrap();
        swiglu_f16(&mut stream, &pf16_buf, &sw_f16, rows, cols).unwrap();
        swiglu_f32_to_f16(&mut stream, &pf32_buf, &sw_f32_f16, rows, cols).unwrap();
        swiglu_f32_to_bf16(&mut stream, &pf32_buf, &sw_f32_bf16, rows, cols).unwrap();

        // Separate-buffer SwiGLU (Qwen3-VL TextEncoder)
        let n = rows * cols;
        let g_vec: Vec<f32> = (0..n).map(|_| rng.next_f32()).collect();
        let u_vec: Vec<f32> = (0..n).map(|_| rng.next_f32()).collect();
        let gf32 = ctx.buffer_from_slice(&g_vec).unwrap();
        let uf32 = ctx.buffer_from_slice(&u_vec).unwrap();
        let gbf = ctx.buffer_from_slice(&g_vec.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>()).unwrap();
        let ubf = ctx.buffer_from_slice(&u_vec.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>()).unwrap();
        let gf16 = ctx.buffer_from_slice(&g_vec.iter().map(|&v| f16::from_f32(v)).collect::<Vec<_>>()).unwrap();
        let uf16 = ctx.buffer_from_slice(&u_vec.iter().map(|&v| f16::from_f32(v)).collect::<Vec<_>>()).unwrap();
        let s1 = ctx.alloc_shared(n * 2).unwrap();
        let s2 = ctx.alloc_shared(n * 2).unwrap();
        let s3 = ctx.alloc_shared(n * 2).unwrap();
        let s4 = ctx.alloc_shared(n * 2).unwrap();
        swiglu_split_f32_to_bf16(&mut stream, &gf32, &uf32, &s1, n).unwrap();
        swiglu_split_f32_to_f16(&mut stream, &gf32, &uf32, &s2, n).unwrap();
        swiglu_split_bf16(&mut stream, &gbf, &ubf, &s3, n).unwrap();
        swiglu_split_f16(&mut stream, &gf16, &uf16, &s4, n).unwrap();

        // Gated residual + GELU + LayerNorm+SiLU + RMSNorm f16/cast
        let x_f32 = ctx.buffer_from_slice(&g_vec).unwrap();
        let x_bf16 = ctx.buffer_from_slice(&g_vec.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>()).unwrap();
        let x_f16 = ctx.buffer_from_slice(&g_vec.iter().map(|&v| f16::from_f32(v)).collect::<Vec<_>>()).unwrap();
        let gate_v: Vec<f32> = (0..cols).map(|_| 0.4 + rng.next_f32() * 0.2).collect();
        let gate_b = ctx.buffer_from_slice(&gate_v).unwrap();
        gated_residual_f32(&mut stream, &x_f32, &uf32, Some(&gate_b), None, cols, 1.0, rows, cols).unwrap();
        gated_residual_bf16(&mut stream, &x_bf16, &ubf, Some(&gate_b), None, cols, 1.0, rows, cols).unwrap();
        gated_residual_f16(&mut stream, &x_f16, &uf16, Some(&gate_b), None, cols, 1.0, rows, cols).unwrap();

        let gelu32 = ctx.alloc_shared(n * 4).unwrap();
        let gelubf = ctx.alloc_shared(n * 2).unwrap();
        let geluf16 = ctx.alloc_shared(n * 2).unwrap();
        gelu_approx_f32(&mut stream, &gf32, &gelu32, n).unwrap();
        gelu_approx_bf16(&mut stream, &gbf, &gelubf, n).unwrap();
        gelu_approx_f16(&mut stream, &gf16, &geluf16, n).unwrap();

        let ln32 = ctx.alloc_shared(n * 4).unwrap();
        let lnbf = ctx.alloc_shared(n * 2).unwrap();
        let lnf16 = ctx.alloc_shared(n * 2).unwrap();
        layernorm_silu_f32(&mut stream, &gf32, Some(&gate_b), None, &ln32, rows, cols, true, 1e-5).unwrap();
        layernorm_silu_bf16(&mut stream, &gbf, Some(&gate_b), None, &lnbf, rows, cols, true, 1e-5).unwrap();
        layernorm_silu_f16(&mut stream, &gf16, Some(&gate_b), None, &lnf16, rows, cols, true, 1e-5).unwrap();

        let rn16 = ctx.alloc_shared(n * 2).unwrap();
        let rn32bf = ctx.alloc_shared(n * 2).unwrap();
        let rn3216 = ctx.alloc_shared(n * 2).unwrap();
        rms_norm_f16(&mut stream, &gf16, Some(&gate_b), None, &rn16, rows, cols, 1e-6).unwrap();
        rms_norm_f32_to_bf16(&mut stream, &gf32, Some(&gate_b), None, &rn32bf, rows, cols, 1e-6).unwrap();
        rms_norm_f32_to_f16(&mut stream, &gf32, Some(&gate_b), None, &rn3216, rows, cols, 1e-6).unwrap();

        // VideoVAE ViT `qkv_split_rope_vit`
        let (vm, vh, vd) = (9usize, 4usize, 32usize);
        let qkv_raw: Vec<f32> = (0..vm * 3 * vh * vd).map(|_| rng.next_f32()).collect();
        let qkv_buf = ctx.buffer_from_slice(&qkv_raw).unwrap();
        let vcos = ctx.buffer_from_slice(&vec![1.0f32; vm * (vd / 2)]).unwrap();
        let vsin = ctx.buffer_from_slice(&vec![0.0f32; vm * (vd / 2)]).unwrap();
        let vq_out = ctx.alloc_shared(vm * vh * vd * 4).unwrap();
        let vk_out = ctx.alloc_shared(vm * vh * vd * 4).unwrap();
        let vv_out = ctx.alloc_shared(vm * vh * vd * 4).unwrap();
        qkv_split_rope_vit(
            &mut stream, &qkv_buf, None, None, None, &vcos, &vsin,
            &vq_out, &vk_out, &vv_out, VsaAttentionDtype::F32, vm, vh, vd, vd, 1e-6, true,
        )
        .unwrap();

        // VideoVAE unpatchify + tile blend + temporal crossfade
        let (tiles, frames, h, w, pt, ph, pw) = (1usize, 4usize, 16usize, 16usize, 4usize, 16usize, 16usize);
        let pdim = 3 * pt * ph * pw;
        let tok_in: Vec<f32> = (0..pdim).map(|i| (i as f32) * 0.001).collect();
        let tok_f32 = ctx.buffer_from_slice(&tok_in).unwrap();
        let tok_bf16 = ctx.buffer_from_slice(&tok_in.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>()).unwrap();
        let tok_f16 = ctx.buffer_from_slice(&tok_in.iter().map(|&v| f16::from_f32(v)).collect::<Vec<_>>()).unwrap();
        let unp32 = ctx.alloc_shared(pdim * 4).unwrap();
        let unpbf = ctx.alloc_shared(pdim * 4).unwrap();
        let unp16 = ctx.alloc_shared(pdim * 4).unwrap();
        video_unpatchify_f32(&mut stream, &tok_f32, &unp32, tiles, frames, h, w, pt, ph, pw).unwrap();
        video_unpatchify_bf16(&mut stream, &tok_bf16, &unpbf, tiles, frames, h, w, pt, ph, pw).unwrap();
        video_unpatchify_f16(&mut stream, &tok_f16, &unp16, tiles, frames, h, w, pt, ph, pw).unwrap();

        let canvas = ctx.alloc_shared(3 * frames * h * w * 4).unwrap();
        video_blend_tile_f32(&mut stream, &unp32, None, None, &canvas, 3 * frames, h, w, h, w, 0, 0, h, w, 0, 0).unwrap();
        let cf_out = ctx.alloc_shared(3 * frames * h * w * 4).unwrap();
        video_temporal_crossfade_f32(&mut stream, &canvas, None, &cf_out, h * w, frames, frames, 0, frames, 0, 0).unwrap();

        stream.sync().unwrap();

        // Spot-check numerical accuracy of every single op above!
        let sw16_got = sw_f16.as_slice::<f16>().unwrap();
        let sw3216_got = sw_f32_f16.as_slice::<f16>().unwrap();
        let sw32bf_got = sw_f32_bf16.as_slice::<bf16>().unwrap();
        for r in 0..rows {
            for c in 0..cols {
                let val = packed[r * 2 * cols + c];
                let gv = packed[r * 2 * cols + cols + c];
                let exp = val * (gv / (1.0 + (-gv).exp()));
                assert!((sw16_got[r * cols + c].to_f32() - exp).abs() < 3e-3);
                assert!((sw3216_got[r * cols + c].to_f32() - exp).abs() < 2e-3);
                assert!((sw32bf_got[r * cols + c].to_f32() - exp).abs() < 2e-2);
            }
        }
        for i in 0..n {
            let exp_sp = (g_vec[i] / (1.0 + (-g_vec[i]).exp())) * u_vec[i];
            assert!((s1.as_slice::<bf16>().unwrap()[i].to_f32() - exp_sp).abs() < 2e-2);
            assert!((s2.as_slice::<f16>().unwrap()[i].to_f32() - exp_sp).abs() < 2e-3);
            assert!((s3.as_slice::<bf16>().unwrap()[i].to_f32() - exp_sp).abs() < 2e-2);
            assert!((s4.as_slice::<f16>().unwrap()[i].to_f32() - exp_sp).abs() < 3e-3);

            let exp_gr = g_vec[i] + gate_v[i % cols] * u_vec[i];
            assert!((x_f32.as_slice::<f32>().unwrap()[i] - exp_gr).abs() < 1e-5);
            assert!((x_bf16.as_slice::<bf16>().unwrap()[i].to_f32() - exp_gr).abs() < 2e-2);
            assert!((x_f16.as_slice::<f16>().unwrap()[i].to_f32() - exp_gr).abs() < 3e-3);

            let x = g_vec[i];
            let exp_gelu = 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh());
            assert!((gelu32.as_slice::<f32>().unwrap()[i] - exp_gelu).abs() < 1e-5);
            assert!((gelubf.as_slice::<bf16>().unwrap()[i].to_f32() - exp_gelu).abs() < 2e-2);
            assert!((geluf16.as_slice::<f16>().unwrap()[i].to_f32() - exp_gelu).abs() < 3e-3);
        }
        // Check LayerNorm+SiLU row 0 & RMSNorm row 0
        let mean0 = g_vec[0..cols].iter().sum::<f32>() / cols as f32;
        let var0 = g_vec[0..cols].iter().map(|v| (v - mean0) * (v - mean0)).sum::<f32>() / cols as f32;
        let inv_ln = 1.0 / (var0 + 1e-5).sqrt();
        let inv_rn = 1.0 / (g_vec[0..cols].iter().map(|v| v * v).sum::<f32>() / cols as f32 + 1e-6).sqrt();
        for c in 0..cols {
            let z = (g_vec[c] - mean0) * inv_ln * gate_v[c];
            let exp_ln = z / (1.0 + (-z).exp());
            assert!((ln32.as_slice::<f32>().unwrap()[c] - exp_ln).abs() < 2e-5);
            assert!((lnbf.as_slice::<bf16>().unwrap()[c].to_f32() - exp_ln).abs() < 2e-2);
            assert!((lnf16.as_slice::<f16>().unwrap()[c].to_f32() - exp_ln).abs() < 3e-3);

            let exp_rn = g_vec[c] * inv_rn * gate_v[c];
            assert!((rn16.as_slice::<f16>().unwrap()[c].to_f32() - exp_rn).abs() < 3e-3);
            assert!((rn32bf.as_slice::<bf16>().unwrap()[c].to_f32() - exp_rn).abs() < 2e-2);
            assert!((rn3216.as_slice::<f16>().unwrap()[c].to_f32() - exp_rn).abs() < 3e-3);
        }
        // Check `qkv_split_rope_vit` head-major identity (cos=1, sin=0)
        assert_eq!(vq_out.as_slice::<f32>().unwrap()[0], qkv_raw[0]);
        assert_eq!(vk_out.as_slice::<f32>().unwrap()[0], qkv_raw[vh * vd]);
        assert_eq!(vv_out.as_slice::<f32>().unwrap()[0], qkv_raw[2 * vh * vd]);
        // Check unpatchify + crossfade ImageNet denorm [0, 1] clamp
        assert_eq!(unp32.as_slice::<f32>().unwrap()[0], tok_in[0]);
        assert!((unpbf.as_slice::<f32>().unwrap()[0] - tok_in[0]).abs() < 1e-2);
        assert!((unp16.as_slice::<f32>().unwrap()[0] - tok_in[0]).abs() < 1e-3);
        let cf0 = cf_out.as_slice::<f32>().unwrap()[0];
        assert!((cf0 - (tok_in[0] * 0.229 + 0.485).clamp(0.0, 1.0)).abs() < 1e-5);
    }
}

#[test]
fn test_av_mp4_writer_bt709_nv12_and_metal_zero_copy() {
    let ctx = MetalContext::new().expect("MetalContext::new failed");
    let mut stream = ctx.new_stream().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let (width, height, fps, num_frames) = (320u32, 240u32, 24.0f64, 12usize);

    // 1. Direct NV12 push via GPU `rgb_f32_to_nv12_buf` + `finish_to_path` + BT.709 probe verification!
    let plane = (width * height) as usize;
    let mut planar_rgb = vec![0.0f32; 3 * num_frames * plane];
    for f in 0..num_frames {
        for y in 0..height as usize {
            for x in 0..width as usize {
                let idx = f * plane + y * width as usize + x;
                planar_rgb[idx] = ((x + f * 8) % width as usize) as f32 / width as f32;
                planar_rgb[num_frames * plane + idx] = (y as f32) / height as f32;
                planar_rgb[2 * num_frames * plane + idx] = 0.25 + 0.5 * (f as f32 / num_frames as f32);
            }
        }
    }
    let rgb_buf = ctx.buffer_from_slice(&planar_rgb).unwrap();
    let y_buf = ctx.alloc_shared(plane).unwrap();
    let uv_buf = ctx.alloc_shared(plane / 2).unwrap();

    let nv12_path = tmp.path().join("bt709_nv12.mp4");
    let mut w_nv12 = AvMp4Writer::new(&nv12_path, width, height, fps, 0, 0).unwrap();
    for f in 0..num_frames {
        rgb_f32_to_nv12_buf(&mut stream, &rgb_buf, &y_buf, &uv_buf, width as usize, height as usize, num_frames, f, true).unwrap();
        stream.sync().unwrap();
        w_nv12
            .push_video_frame_nv12(
                f as u64,
                y_buf.as_slice::<u8>().unwrap(),
                width as usize,
                uv_buf.as_slice::<u8>().unwrap(),
                width as usize,
            )
            .unwrap();
    }
    let finalized_nv12 = w_nv12.finish_to_path().unwrap();
    assert_eq!(finalized_nv12, nv12_path);
    let p1 = probe_mp4(&finalized_nv12).unwrap();
    assert!(p1.has_video && !p1.has_audio);
    assert_eq!(p1.video_codec, "avc1");
    assert_eq!(p1.color_primaries, "ITU_R_709_2");
    assert_eq!(p1.transfer_function, "ITU_R_709_2");
    assert_eq!(p1.ycbcr_matrix, "ITU_R_709_2");

    // 2. Zero-copy GPU Metal planar F32 RGB -> IOSurface NV12 (`CVMetalTextureCache`) + 32 kHz stereo AAC!
    let metal_path = tmp.path().join("bt709_metal_zerocopy.mp4");
    let mut w_metal = AvMp4Writer::new(&metal_path, width, height, fps, 32000, 2).unwrap();
    let audio_frames = 16000usize; // 0.5s
    let mut pcm = Vec::with_capacity(audio_frames * 2);
    for i in 0..audio_frames {
        let s = (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 32000.0).sin() * 0.2;
        pcm.push(s);
        pcm.push(s);
    }
    for f in 0..num_frames {
        w_metal
            .push_video_frame_metal_rgb_f32(&ctx, &rgb_buf, num_frames, f, true, f as u64)
            .unwrap();
    }
    w_metal.push_audio_pcm_f32(&pcm).unwrap();
    let finalized_metal = w_metal.finish_to_path().unwrap();
    let p2 = probe_mp4(&finalized_metal).unwrap();
    println!("Zero-copy Metal BT.709 MP4 probe: {p2:?}");
    assert!(p2.has_video && p2.has_audio);
    assert_eq!(p2.video_codec, "avc1");
    assert_eq!(p2.audio_codec, "aac ");
    assert_eq!(p2.color_primaries, "ITU_R_709_2");
    assert_eq!(p2.transfer_function, "ITU_R_709_2");
    assert_eq!(p2.ycbcr_matrix, "ITU_R_709_2");

    // 3. Zero-copy GPU Metal packed RGB24 u8 + `finish_bytes` compat check.
    let rgb24_bytes: Vec<u8> = (0..plane * 3).map(|i| (i % 251) as u8).collect();
    let rgb24_buf = ctx.buffer_from_slice(&rgb24_bytes).unwrap();
    let u8_path = tmp.path().join("bt709_metal_u8.mp4");
    let mut w_u8 = AvMp4Writer::new(&u8_path, width, height, fps, 0, 0).unwrap();
    for f in 0..4u64 {
        w_u8.push_video_frame_metal_rgb_u8(&ctx, &rgb24_buf, 1, 0, f).unwrap();
    }
    let mp4_bytes = w_u8.finish_bytes().unwrap();
    assert!(mp4_bytes.len() > 2048);
    assert!(mp4_bytes.windows(4).any(|w| w == b"ftyp"));
    assert!(mp4_bytes.windows(4).any(|w| w == b"moov"));
}

// ============================================================================
// Round-2 Audit Fatal Fix Regression Tests (Metal)
// ============================================================================

/// Regression test for:
/// - R2-1: `SsdBlockStreamer` lease refcount (`active_leases: usize`) preventing async GCD
///   `release_after_stream` / first guard drop from letting background IO overwrite a slot still
///   held by a second re-entrant `acquire`.
/// - R2-4: `read_chunk_bytes < 256 KiB` (e.g. 128 KiB and 64 KiB) on `>= 512 KiB` blocks must not
///   panic with inverted `clamp(min, max)` bounds.
#[test]
fn test_r2_ssd_streamer_reentrant_leases_and_small_read_chunk_bytes() {
    let ctx = MetalContext::new().expect("MetalContext::new");
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Re-entrant `acquire` lease refcounting + `release_after_stream` overlap protection.
    let num_blocks = 6usize;
    let mut tensors = Vec::new();
    let mut expected: HashMap<String, Vec<u8>> = HashMap::new();
    for b in 0..num_blocks {
        let key = format!("model.language_model.layers.{b}.self_attn.q_proj.weight");
        let payload: Vec<u8> = (0..16384usize)
            .map(|i| ((b * 41 + i * 3 + 5) % 251) as u8)
            .collect();
        expected.insert(key.clone(), payload.clone());
        tensors.push((key, "BF16", vec![64, 128], payload));
    }
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(k, dt, sh, b)| (k.as_str(), *dt, sh.clone(), b.clone()))
        .collect();
    write_synthetic_safetensors(&tmp.path().join("lease_test.safetensors"), &refs);
    let index = Arc::new(SafetensorsIndex::open_dir(tmp.path()).expect("open_dir"));
    let blocks = index.qwen3_vl_text_encoder_blocks(Some(num_blocks));

    let streamer = SsdBlockStreamer::new(&ctx, Arc::clone(&index), blocks, 3).unwrap();
    let g1 = streamer.acquire(0).expect("acquire 0 (lease 1)");
    let g2 = streamer.acquire(0).expect("re-entrant acquire 0 (lease 2)");
    assert_eq!(g1.slot_index(), g2.slot_index());
    let key0 = "model.language_model.layers.0.self_attn.q_proj.weight";

    // Queue pressure on all other blocks while dropping `g1` via async GPU completion AND keeping `g2` alive.
    let mut stream = ctx.new_stream().unwrap();
    let dummy_in = ctx.buffer_from_slice(&vec![1.0f32; 256]).unwrap();
    let dummy_out = ctx.alloc_shared(256 * 2).unwrap();
    cast_f32_to_bf16(&mut stream, &dummy_in, &dummy_out, 256).unwrap();
    g1.release_after_stream(&mut stream, true)
        .expect("release_after_stream");
    stream.sync().unwrap();

    // Enqueue blocks 1..6 and wait briefly: background IO MUST NOT evict/overwrite slot 0 while `g2` is held!
    for b in 1..num_blocks {
        streamer.prefetch(b).unwrap();
    }
    std::thread::sleep(std::time::Duration::from_millis(40));
    assert_eq!(
        g2.copy_tensor_bytes(key0).unwrap(),
        expected[key0],
        "slot 0 was overwritten while second active lease `g2` was still alive!"
    );

    // Acquire and drop blocks 1 and 2 to occupy the other 2 slots and try evicting block 0.
    for b in 1..=2 {
        let gb = streamer.acquire(b).unwrap();
        let k = format!("model.language_model.layers.{b}.self_attn.q_proj.weight");
        assert_eq!(gb.copy_tensor_bytes(&k).unwrap(), expected[&k]);
        drop(gb);
    }
    std::thread::sleep(std::time::Duration::from_millis(30));
    assert_eq!(
        g2.copy_tensor_bytes(key0).unwrap(),
        expected[key0],
        "slot 0 must stay intact until final lease drops"
    );
    drop(g2);

    // After all leases drop, remaining blocks load normally.
    for b in 3..num_blocks {
        let gb = streamer.acquire(b).unwrap();
        let k = format!("model.language_model.layers.{b}.self_attn.q_proj.weight");
        assert_eq!(gb.copy_tensor_bytes(&k).unwrap(), expected[&k]);
    }

    // 2. `read_chunk_bytes = 128 KiB` (and `64 KiB`) on a `>= 512 KiB` block must NOT panic!
    let tmp_chunk = tempfile::tempdir().expect("tempdir chunk");
    let big_len = 1_536 * 1024usize; // 1.5 MiB (>= 512 KiB adaptive_chunk threshold)
    let big_payload: Vec<u8> = (0..big_len).map(|i| ((i * 13 + 7) % 251) as u8).collect();
    let big_key = "model.language_model.layers.0.self_attn.q_proj.weight";
    write_synthetic_safetensors(
        &tmp_chunk.path().join("chunk_test.safetensors"),
        &[(big_key, "BF16", vec![768, 1024], big_payload.clone())],
    );
    let big_index = Arc::new(SafetensorsIndex::open_dir(tmp_chunk.path()).expect("open_dir"));
    let big_blocks = big_index.qwen3_vl_text_encoder_blocks(Some(1));

    for chunk_bytes in [128 * 1024usize, 64 * 1024usize] {
        let cfg = StreamerConfig {
            ring_slots: 3,
            io_threads: 4,
            read_chunk_bytes: chunk_bytes,
            block_loras: HashMap::new(),
        };
        let chunk_streamer =
            SsdBlockStreamer::with_config(&ctx, Arc::clone(&big_index), big_blocks.clone(), cfg)
                .expect("with_config small read_chunk_bytes");
        let guard = chunk_streamer
            .acquire(0)
            .expect("acquire with small read_chunk_bytes must not panic or hang");
        assert_eq!(
            guard.copy_tensor_bytes(big_key).unwrap(),
            big_payload,
            "payload mismatch for read_chunk_bytes={chunk_bytes}"
        );
    }
}

/// Regression test for R2-3: `VsaScratch` must validate exact `tile_starts` & `tile_lengths`
/// before reusing cached GPU metadata across plans with identical `(num_tiles, heads, head_dim)`.
#[test]
fn test_r2_vsa_scratch_isolates_different_tile_layouts() {
    let ctx = MetalContext::new().expect("MetalContext::new");
    let heads = 4usize;
    let head_dim = 64usize;

    // Plan A: 4 tiles of 64 tokens (256 tokens total).
    // Plan B: 4 tiles of 16 tokens (64 tokens total) — SAME num_tiles/heads/head_dim!
    let plan_a = VsaTilePlan::from_tile_lengths(1, &[64, 64, 64, 64]).unwrap();
    let plan_b = VsaTilePlan::from_tile_lengths(1, &[16, 16, 16, 16]).unwrap();
    assert_eq!(plan_a.num_tiles(), plan_b.num_tiles());

    let scratch_a = VsaScratch::new(&ctx, &plan_a, heads, head_dim).unwrap();
    assert!(scratch_a.matches_plan(&plan_a, heads, head_dim));
    assert!(
        !scratch_a.matches_plan(&plan_b, heads, head_dim),
        "VsaScratch must reject different tile_starts/tile_lengths even with same num_tiles"
    );

    // Oversized tile count (> 4096) must be rejected cleanly before GPU allocation.
    let too_many_lens = vec![1usize; 4097];
    let oversized_plan = VsaTilePlan::from_tile_lengths(1, &too_many_lens).unwrap();
    assert!(
        VsaScratch::new(&ctx, &oversized_plan, heads, head_dim).is_err(),
        "VsaScratch::new must reject num_tiles > 4096"
    );

    // Run `vsa_attention_forward_f16` for Plan B passing Plan A's scratch (formerly caused GPU OOB read!)
    // and compare bit-for-bit against fresh Plan B scratch (`None`).
    let tokens_b = plan_b.total_tokens();
    let elems_b = tokens_b * heads * head_dim;
    let mut rng = Rng::new(0x5A17_2026);
    let q_f16: Vec<f16> = (0..elems_b).map(|_| f16::from_f32(rng.next_f32() * 0.5)).collect();
    let k_f16: Vec<f16> = (0..elems_b).map(|_| f16::from_f32(rng.next_f32() * 0.5)).collect();
    let v_f16: Vec<f16> = (0..elems_b).map(|_| f16::from_f32(rng.next_f32() * 0.5)).collect();

    let q_buf = ctx.buffer_from_slice(&q_f16).unwrap();
    let k_buf = ctx.buffer_from_slice(&k_f16).unwrap();
    let v_buf = ctx.buffer_from_slice(&v_f16).unwrap();
    let out_mismatched = ctx.alloc_shared(elems_b * 2).unwrap();
    let out_fresh = ctx.alloc_shared(elems_b * 2).unwrap();

    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut stream = ctx.new_stream().unwrap();
    vsa_attention_forward_f16(
        &mut stream,
        &q_buf,
        &k_buf,
        &v_buf,
        None,
        &out_mismatched,
        &plan_b,
        heads,
        head_dim,
        scale,
        0.5,
        Some(&scratch_a),
    )
    .expect("vsa_attention_forward_f16 with mismatched scratch must rebuild metadata");
    vsa_attention_forward_f16(
        &mut stream,
        &q_buf,
        &k_buf,
        &v_buf,
        None,
        &out_fresh,
        &plan_b,
        heads,
        head_dim,
        scale,
        0.5,
        None,
    )
    .expect("vsa_attention_forward_f16 fresh");
    stream.sync().unwrap();

    let got_mismatched = out_mismatched.as_slice::<f16>().unwrap();
    let got_fresh = out_fresh.as_slice::<f16>().unwrap();
    assert_eq!(
        got_mismatched, got_fresh,
        "VSA F16 output with mismatched scratch must exactly match fresh Plan B scratch"
    );

    // Also verify QK8 NAX VSA path isolates mismatched scratch identically.
    if ctx.has_metal4_nax() && ctx.has_nax_library() {
        let q_i8 = ctx.alloc_private(elems_b).unwrap();
        let k_i8 = ctx.alloc_private(elems_b).unwrap();
        let q_scales = ctx.alloc_private(tokens_b * heads * 4).unwrap();
        let k_scales = ctx.alloc_private(tokens_b * heads * 4).unwrap();
        let out_qk8_mis = ctx.alloc_shared(elems_b * 2).unwrap();
        let out_qk8_fresh = ctx.alloc_shared(elems_b * 2).unwrap();

        quantize_qk_int8(
            &mut stream,
            &q_buf,
            VsaAttentionDtype::F16,
            &q_i8,
            &q_scales,
            tokens_b,
            heads,
            head_dim,
            false,
            false,
        )
        .unwrap();
        quantize_qk_int8(
            &mut stream,
            &k_buf,
            VsaAttentionDtype::F16,
            &k_i8,
            &k_scales,
            tokens_b,
            heads,
            head_dim,
            false,
            false,
        )
        .unwrap();
        vsa_attention_forward_qk8(
            &mut stream,
            &q_buf,
            &k_buf,
            &q_i8,
            &k_i8,
            &q_scales,
            &k_scales,
            &v_buf,
            None,
            &out_qk8_mis,
            &plan_b,
            heads,
            head_dim,
            scale,
            0.5,
            VsaAttentionDtype::F16,
            false,
            Some(&scratch_a),
        )
        .expect("vsa_attention_forward_qk8 with mismatched scratch must rebuild metadata");
        vsa_attention_forward_qk8(
            &mut stream,
            &q_buf,
            &k_buf,
            &q_i8,
            &k_i8,
            &q_scales,
            &k_scales,
            &v_buf,
            None,
            &out_qk8_fresh,
            &plan_b,
            heads,
            head_dim,
            scale,
            0.5,
            VsaAttentionDtype::F16,
            false,
            None,
        )
        .expect("vsa_attention_forward_qk8 fresh");
        stream.sync().unwrap();

        assert_eq!(
            out_qk8_mis.as_slice::<f16>().unwrap(),
            out_qk8_fresh.as_slice::<f16>().unwrap(),
            "VSA QK8 output with mismatched scratch must exactly match fresh Plan B scratch"
        );
    }
}

/// Regression test for:
/// - R2-5: `MetalContext` + `default_pool` has zero reference cycle (`strong_count() == 1`) and
///   pool eviction does NOT call `set_purgeable_state(Empty)` on buffers referenced by in-flight GPU work.
/// - R2-6: Multi-threaded concurrent `MPSMatrixMultiplication` encoding on a shared `MetalContext`
///   is synchronized safely without race or numerical corruption.
#[test]
fn test_r2_metal_context_strong_count_pool_eviction_and_concurrent_mps_gemm() {
    let ctx = MetalContext::new().expect("MetalContext::new");

    // 1. Verify no strong reference cycle through `default_pool`.
    {
        let p = ctx.buffer_pool();
        let b = p.acquire_pooled(32 * 1024, StorageMode::Shared).unwrap();
        assert_eq!(ctx.strong_count(), 1);
        drop(b);
        assert_eq!(ctx.strong_count(), 1);
    }

    // 2. Evicting a buffer from a tight pool while an async command buffer is in-flight must NOT
    //    fault the GPU (`CFRelease` waits for CB completion instead of calling `Empty`).
    let tight_pool = MetalBufferPool::new(&ctx, 16 * 1024);
    let mut stream = ctx.new_stream().unwrap();
    let src = ctx.buffer_from_slice(&vec![2.5f32; 4096]).unwrap();
    {
        let b1 = tight_pool.acquire(16 * 1024, StorageMode::Shared).unwrap();
        let b2 = tight_pool.acquire(16 * 1024, StorageMode::Shared).unwrap();
        cast_f32_to_bf16(&mut stream, &src, &b1, 4096).unwrap();
        stream.commit().unwrap();
        // Return b1 then b2 -> returning b2 evicts b1 while GPU may still be finishing CB!
        tight_pool.release(b1);
        tight_pool.release(b2);
    }
    stream.sync().expect("in-flight CB must not fault when pooled buffer is evicted");

    // 3. Multi-threaded concurrent same-shape MPS GEMM on one shared `MetalContext`.
    let m = 64usize;
    let n = 64usize;
    let k = 64usize;
    let mut rng = Rng::new(0xBEEF_1234);
    let a_f16: Vec<f16> = (0..m * k).map(|_| f16::from_f32(rng.next_f32() * 0.25)).collect();
    let b_f16: Vec<f16> = (0..n * k).map(|_| f16::from_f32(rng.next_f32() * 0.25)).collect();

    // CPU reference for `C = A @ B^T`
    let mut ref_c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a_f16[i * k + p].to_f32() * b_f16[j * k + p].to_f32();
            }
            ref_c[i * n + j] = acc;
        }
    }

    let a_buf = Arc::new(ctx.buffer_from_slice(&a_f16).unwrap());
    let b_buf = Arc::new(ctx.buffer_from_slice(&b_f16).unwrap());
    let ref_c = Arc::new(ref_c);

    let mut handles = Vec::new();
    for _ in 0..4 {
        let ctx_t = ctx.clone();
        let a_t = Arc::clone(&a_buf);
        let b_t = Arc::clone(&b_buf);
        let ref_t = Arc::clone(&ref_c);
        handles.push(std::thread::spawn(move || {
            let c_buf = ctx_t.alloc_shared(m * n * 2).unwrap();
            let mut st = ctx_t.new_stream().unwrap();
            for _ in 0..20 {
                gemm_fp16_mps(&mut st, &a_t, &b_t, &c_buf, m, n, k, None)
                    .expect("concurrent gemm_fp16_mps");
            }
            st.sync().expect("concurrent MPS sync");
            let got = c_buf.as_slice::<f16>().unwrap();
            for (idx, (&g, &e)) in got.iter().zip(ref_t.iter()).enumerate() {
                assert!(
                    (g.to_f32() - e).abs() < 2e-2,
                    "concurrent MPS GEMM mismatch at {idx}: got {}, expected {e}",
                    g.to_f32()
                );
            }
        }));
    }
    for h in handles {
        h.join().expect("MPS worker thread panicked");
    }
}

/// Regression test for R2-7: `AvMp4Writer` dual-track pull queue failure must cancel the writer
/// cleanly and strictly balance `dispatch_group` enter/leave without hanging 60s or crashing with
/// `libdispatch` `_dispatch_group_dispose` `SIGILL`.
#[test]
fn test_r2_av_mp4_writer_dual_track_failure_does_not_hang_or_sigill() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mp4_path = tmp.path().join("dual_track_fail.mp4");
    let width = 64u32;
    let height = 64u32;
    let y_plane = vec![128u8; (width * height) as usize];
    let uv_plane = vec![128u8; (width * height / 2) as usize];
    let audio_pcm = vec![0.0f32; 32000 * 2 * 4]; // 4s stereo burst to force pendingAudio backpressure

    let t0 = std::time::Instant::now();
    let mut writer =
        AvMp4Writer::new(&mp4_path, width, height, 24.0, 32000, 2).expect("AvMp4Writer::new");
    let _ = writer.push_audio_pcm_f32(&audio_pcm);
    // Push frames with non-monotonic PTS to force AVAssetWriter video failure cleanly.
    let mut failed_early = false;
    for pts in [0u64, 1, 2, 3, 2, 1, 0] {
        if writer
            .push_video_frame_nv12(pts, &y_plane, width as usize, &uv_plane, width as usize)
            .is_err()
        {
            failed_early = true;
            break;
        }
    }
    let fin_res = writer.finish_to_path();
    let elapsed = t0.elapsed();
    assert!(
        failed_early || fin_res.is_err(),
        "non-monotonic video PTS must trigger a clean AVAssetWriter error"
    );
    assert!(
        elapsed.as_secs() < 15,
        "dual-track failure must fail fast instead of hanging 60s (took {elapsed:?})"
    );
}

#[test]
fn test_sliced_bf16_nax_gemm_and_offset_casts() {
    let ctx = MetalContext::new().expect("MetalContext::new");
    let mut stream = ctx.new_stream().expect("new_stream");
    let mut rng = Rng::new(0x511C_ED01);

    // 1. Byte-offset cast_bf16_to_f16_offset and cast_f32_to_f16_offset
    let count = 313usize;
    let bf16_pad = 128usize; // 256 bytes
    let f32_pad = 64usize; // 256 bytes
    let mut bf16_src = vec![bf16::from_f32(-99.0); bf16_pad];
    let bf16_vals: Vec<bf16> = (0..count).map(|_| bf16::from_f32(rng.next_f32() * 3.0)).collect();
    bf16_src.extend_from_slice(&bf16_vals);
    let bf16_buf = ctx.buffer_from_slice(&bf16_src).expect("upload bf16_src");
    let bf16_out = ctx.alloc_shared(count * 2).expect("alloc bf16_out");
    cast_bf16_to_f16_offset(
        &mut stream,
        BufferSlice::offset(&bf16_buf, bf16_pad * 2),
        &bf16_out,
        count,
    )
    .expect("cast_bf16_to_f16_offset");

    let mut f32_src = vec![-77.0f32; f32_pad];
    let f32_vals: Vec<f32> = (0..count).map(|_| rng.next_f32() * 3.0).collect();
    f32_src.extend_from_slice(&f32_vals);
    let f32_buf = ctx.buffer_from_slice(&f32_src).expect("upload f32_src");
    let f32_out = ctx.alloc_shared(count * 2).expect("alloc f32_out");
    cast_f32_to_f16_offset(
        &mut stream,
        BufferSlice::offset(&f32_buf, f32_pad * 4),
        &f32_out,
        count,
    )
    .expect("cast_f32_to_f16_offset");
    stream.sync().expect("sync offset casts");

    for (i, (&got, &src)) in bf16_out
        .as_slice::<f16>()
        .unwrap()
        .iter()
        .zip(bf16_vals.iter())
        .enumerate()
    {
        assert_eq!(
            got.to_bits(),
            f16::from_f32(src.to_f32()).to_bits(),
            "cast_bf16_to_f16_offset mismatch at {i}"
        );
    }
    for (i, (&got, &src)) in f32_out
        .as_slice::<f16>()
        .unwrap()
        .iter()
        .zip(f32_vals.iter())
        .enumerate()
    {
        assert_eq!(
            got.to_bits(),
            f16::from_f32(src).to_bits(),
            "cast_f32_to_f16_offset mismatch at {i}"
        );
    }

    // Out-of-bounds offset rejection for both offset casts
    let bf16_oob = cast_bf16_to_f16_offset(
        &mut stream,
        BufferSlice::offset(&bf16_buf, bf16_buf.capacity_bytes()),
        &bf16_out,
        count,
    );
    assert!(matches!(bf16_oob, Err(MetalError::Buffer(_))));
    let f32_oob = cast_f32_to_f16_offset(
        &mut stream,
        BufferSlice::offset(&f32_buf, f32_buf.capacity_bytes()),
        &f32_out,
        count,
    );
    assert!(matches!(f32_oob, Err(MetalError::Buffer(_))));

    // 2. Byte-offset gemm_bf16_nax_typed_sliced
    if ctx.has_metal4_nax() && ctx.has_nax_library() {
        let (m, n, k) = (64usize, 128usize, 256usize);
        let a_pad = 128usize; // 256 bytes
        let w_pad = 256usize; // 512 bytes
        let a_vals: Vec<bf16> = (0..m * k)
            .map(|_| bf16::from_f32(rng.next_f32() * 0.125))
            .collect();
        let w_vals: Vec<bf16> = (0..n * k)
            .map(|_| bf16::from_f32(rng.next_f32() * 0.125))
            .collect();
        let mut a_packed = vec![bf16::from_f32(42.0); a_pad];
        a_packed.extend_from_slice(&a_vals);
        let mut w_packed = vec![bf16::from_f32(-42.0); w_pad];
        w_packed.extend_from_slice(&w_vals);

        let a_standalone = ctx.buffer_from_slice(&a_vals).unwrap();
        let w_standalone = ctx.buffer_from_slice(&w_vals).unwrap();
        let a_packed_buf = ctx.buffer_from_slice(&a_packed).unwrap();
        let w_packed_buf = ctx.buffer_from_slice(&w_packed).unwrap();
        let out_ref = ctx.alloc_shared(m * n * 4).unwrap();
        let out_sliced = ctx.alloc_shared(m * n * 4).unwrap();
        let epi = GemmEpilogue::default();

        gemm_bf16_nax_typed(
            &mut stream,
            &a_standalone,
            &w_standalone,
            &out_ref,
            GemmOutputDtype::F32,
            m,
            n,
            k,
            &epi,
        )
        .expect("gemm_bf16_nax_typed");
        gemm_bf16_nax_typed_sliced(
            &mut stream,
            BufferSlice::offset(&a_packed_buf, a_pad * 2),
            BufferSlice::offset(&w_packed_buf, w_pad * 2),
            &out_sliced,
            GemmOutputDtype::F32,
            m,
            n,
            k,
            &epi,
        )
        .expect("gemm_bf16_nax_typed_sliced");
        stream.sync().expect("sync sliced BF16 NAX GEMM");

        let ref_s = out_ref.as_slice::<f32>().unwrap();
        let got_s = out_sliced.as_slice::<f32>().unwrap();
        for (i, (&g, &r)) in got_s.iter().zip(ref_s.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                r.to_bits(),
                "sliced BF16 NAX GEMM diverged from whole-buffer path at {i}: got {g}, ref {r}"
            );
        }

        let gemm_oob = gemm_bf16_nax_typed_sliced(
            &mut stream,
            BufferSlice::whole(&a_standalone),
            BufferSlice::offset(&w_packed_buf, w_packed_buf.capacity_bytes()),
            &out_sliced,
            GemmOutputDtype::F32,
            m,
            n,
            k,
            &epi,
        );
        assert!(matches!(gemm_oob, Err(MetalError::Buffer(_))));
    }
}

#[test]
fn test_force_disable_nax_env_overrides_probes() {
    if std::env::var("RUMLX_FORCE_DISABLE_NAX").as_deref() == Ok("1") {
        let info = probe_metal_device().expect("probe_metal_device failed");
        assert!(
            !info.has_metal4_nax,
            "RUMLX_FORCE_DISABLE_NAX=1 must force has_metal4_nax=false"
        );
        assert_eq!(
            info.fragment_layout,
            FragmentLayout::Unknown,
            "RUMLX_FORCE_DISABLE_NAX=1 must clear fragment_layout"
        );
        let profile = probe_hardware_profile();
        assert!(
            !profile.has_metal4_nax,
            "probe_hardware_profile must respect RUMLX_FORCE_DISABLE_NAX=1"
        );
        let ctx = MetalContext::new().expect("MetalContext::new failed");
        assert!(!ctx.has_metal4_nax());
        assert!(!ctx.has_nax_library());
        let mut stream = ctx.new_stream().expect("new_stream failed");
        let a = ctx
            .buffer_from_slice(&vec![bf16::from_f32(1.0); 16 * 16])
            .unwrap();
        let w = ctx
            .buffer_from_slice(&vec![bf16::from_f32(1.0); 16 * 16])
            .unwrap();
        let out = ctx.alloc_shared(16 * 16 * 4).unwrap();
        let err = gemm_bf16_nax_typed_sliced(
            &mut stream,
            BufferSlice::whole(&a),
            BufferSlice::whole(&w),
            &out,
            GemmOutputDtype::F32,
            16,
            16,
            16,
            &GemmEpilogue::default(),
        );
        assert!(
            matches!(err, Err(MetalError::NaxUnsupported(_))),
            "expected NaxUnsupported under RUMLX_FORCE_DISABLE_NAX=1, got {err:?}"
        );
        return;
    }

    // Run in an isolated child process so parallel tests never race on process env mutation.
    let status = Command::new(std::env::current_exe().expect("current_exe"))
        .env("RUMLX_FORCE_DISABLE_NAX", "1")
        .args([
            "--exact",
            "test_force_disable_nax_env_overrides_probes",
            "--nocapture",
        ])
        .status()
        .expect("spawn RUMLX_FORCE_DISABLE_NAX child test");
    assert!(
        status.success(),
        "RUMLX_FORCE_DISABLE_NAX=1 child probe failed: {status}"
    );
}
