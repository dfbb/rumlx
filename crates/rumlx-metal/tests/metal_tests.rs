use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use half::{bf16, f16};
use rumlx_metal::{
    AvMp4Writer, BASE_METALLIB_BYTES, Conv2dConfig, DEFAULT_HADAMARD_SEED, GemmEpilogue,
    GemmOutputDtype, HadamardInputDtype, HadamardQuantMode, LoraTensorPatch, MetalContext,
    NAX_METALLIB_BYTES, SafetensorsIndex, SsdBlockStreamer, VsaTilePlan, base_metallib_sha256,
    bf16_vae_ops, flash_attention_dense_bf16, flash_attention_dense_f16, flash_attention_dense_f32,
    gemm_fp16_mps, gemm_w4a8_nax, gemm_w8a8_nax, hadamard_rotate_quant_i8,
    hadamard_rotate_weights_i4, hadamard_rotate_weights_i8, nax_metallib_sha256, probe_metal_device,
    probe_mp4, rope_f16, rope_f32, vsa_attention_forward, vsa_attention_forward_bf16,
    vsa_attention_forward_f16,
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
