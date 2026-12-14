//! TDD numerical parity & contract tests for Phase 2 Task 8:
//! - `oQh v1`: Hadamard-rotated row-scale (`bits in {2,3,4,5,6,8}`) + group-affine
//!   (`oqh_scales`/`oqh_biases`, GS128) + `OqhSwitchLinear` + `OqhProducerFusion`
//!   (`_MEMO` `(input_id, block, signs_id)` strict sign isolation, `oqh_norm` skip rules
//!   for `D % 256 != 0 || D > 8192` & Qwen4 4-stream `hc_norm`, `oqh_gnorm` explicit
//!   `GatedNormAct::{SiLU, Sigmoid}` isolation + one-shot `_HANDOFF`, `oqh_act` m0/m2/m3,
//!   FP32 auto-cast).
//! - `oQh v2`: FITQ 16x16 Trellis all 7 codes `T2..T6` (`W in {16,20,24,28,32,40,48}`,
//!   `rot_out = 128`, exact `1/sqrt(rot_in*128)` scaling without double-multiplying unit),
//!   `TrellisLinear` (`M = 1, 4, 16, 64` + `rot_in < 512` & `rot_in = 4096`), `TrellisMoE`
//!   (gated shared expert + SwiGLU + mixed codes + shared 2D `gate_up.tq_isign` vs 3D
//!   `down.tq_isign`), and `TrellisExperts` (`Inkling2` `SiTU(4,25)` without shared expert
//!   & `DeepSeek-V4.1` ungated `down.tq_rscale*2` folding + `swiglu_limit`).

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use half::bf16;
use rumlx_mlx::{
    Dtype, GatedNormAct, Linear, MaybeQuantizedLinear, MlxArray, OqhLinear, OqhProducerFusion,
    OqhSwitchLinear, SafetensorsLoader, TrellisActivation, TrellisCode, TrellisExpertStack,
    TrellisExperts, TrellisLinear, TrellisMoE, eval, has_metal4_nax, init_embedded_mlx_runtime,
    ops, reset_trellis_dispatch_counts, trellis_nax_dispatch_count, trellis_rot_in_for,
    trellis_simd_dispatch_count,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn next_f32_sym(&mut self) -> f32 {
        // Uniform in [-1.0, 1.0)
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

fn rel_max_err(got: &[f32], reference: &[f32]) -> f32 {
    assert_eq!(got.len(), reference.len());
    let mut max_diff = 0.0f32;
    let mut max_ref = 0.0f32;
    for (&a, &b) in got.iter().zip(reference.iter()) {
        assert!(a.is_finite(), "non-finite got value: {a}");
        assert!(b.is_finite(), "non-finite ref value: {b}");
        max_diff = max_diff.max((a - b).abs());
        max_ref = max_ref.max(b.abs());
    }
    if max_ref == 0.0 {
        max_diff
    } else {
        max_diff / max_ref
    }
}

fn rel_err_arrays(got: &MlxArray, reference: &MlxArray) -> f32 {
    let gf = got.astype(Dtype::Float32).unwrap();
    let rf = reference.astype(Dtype::Float32).unwrap();
    eval(&[&gf, &rf]).unwrap();
    let gv = gf.to_vec_f32().unwrap();
    let rv = rf.to_vec_f32().unwrap();
    rel_max_err(&gv, &rv)
}

/// CPU f64 normalized FWHT in blocks of `block` (power of 2).
fn fwht_blocks_f64(data: &mut [f64], block: usize) {
    assert!(block.is_power_of_two() && data.len().is_multiple_of(block));
    let inv_sqrt = 1.0 / (block as f64).sqrt();
    for chunk in data.chunks_exact_mut(block) {
        let mut h = 1usize;
        while h < block {
            let step = h << 1;
            for i in (0..block).step_by(step) {
                for j in 0..h {
                    let a = chunk[i + j];
                    let b = chunk[i + j + h];
                    chunk[i + j] = a + b;
                    chunk[i + j + h] = a - b;
                }
            }
            h <<= 1;
        }
        for v in chunk.iter_mut() {
            *v *= inv_sqrt;
        }
    }
}

fn make_sign_vec_f32(rng: &mut SplitMix64, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_| if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 })
        .collect()
}

fn make_sign_bits_u32(rng: &mut SplitMix64, len: usize) -> Vec<u32> {
    assert_eq!(len % 32, 0);
    (0..(len / 32)).map(|_| rng.next_u32()).collect()
}

fn unpack_sign_bits_f64(bits: &[u32], len: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let bit = (bits[i >> 5] >> (i & 31)) & 1;
        out.push(if bit != 0 { -1.0 } else { 1.0 });
    }
    out
}

/// Packs integer codes `q in [0, 2^bits)` into MLX affine uint32 layout `[rows, k * bits / 32]`.
fn pack_affine_codes_u32(q: &[u32], rows: usize, k: usize, bits: usize) -> Vec<u32> {
    assert_eq!(q.len(), rows * k);
    assert_eq!((k * bits) % 32, 0);
    let words_per_row = (k * bits) / 32;
    let mut out = vec![0u32; rows * words_per_row];
    for r in 0..rows {
        let mut bit_pos = 0usize;
        for c in 0..k {
            let val = q[r * k + c] & ((1u32 << bits) - 1);
            let w_idx = bit_pos / 32;
            let shift = bit_pos % 32;
            out[r * words_per_row + w_idx] |= val << shift;
            if shift + bits > 32 {
                out[r * words_per_row + w_idx + 1] |= val >> (32 - shift);
            }
            bit_pos += bits;
        }
    }
    out
}

/// Builds a synthetic oQh v1 row-scale weight matrix `[n, k]` + exact plain-basis reference `[n, k]` f32.
fn build_oqh_v1_row_scale(
    rng: &mut SplitMix64,
    n: usize,
    k: usize,
    bits: i32,
    block: usize,
    signs_f32: &[f32],
) -> (OqhLinear, Vec<f32>) {
    let levels = (1u32 << bits) - 1;
    let center = (levels as f64) * 0.5;
    let mut q = vec![0u32; n * k];
    for v in &mut q {
        *v = rng.next_u32() % (levels + 1);
    }
    let rscale_f32: Vec<f32> = (0..n)
        .map(|_| {
            let raw = (0.5 + (rng.next_f32_sym() * 0.25 + 0.25)) * 0.04 / (center.max(0.5) as f32);
            bf16::from_f32(raw).to_f32()
        })
        .collect();

    // Exact plain-basis weight: W_plain = H_block(rscale * (q - center)) * signs
    let mut w_rot = vec![0.0f64; n * k];
    for r in 0..n {
        let rs = rscale_f32[r] as f64;
        for c in 0..k {
            w_rot[r * k + c] = ((q[r * k + c] as f64) - center) * rs;
        }
    }
    fwht_blocks_f64(&mut w_rot, block);
    let mut w_plain = vec![0.0f32; n * k];
    for r in 0..n {
        for c in 0..k {
            w_plain[r * k + c] = (w_rot[r * k + c] * (signs_f32[c] as f64)) as f32;
        }
    }

    let packed = pack_affine_codes_u32(&q, n, k, bits as usize);
    let w_arr = MlxArray::from_slice_u32(&packed, &[n as i32, (k * (bits as usize) / 32) as i32])
        .unwrap();
    let rs_arr = MlxArray::from_slice_f32(&rscale_f32, &[n as i32])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let sg_arr = MlxArray::from_slice_f32(signs_f32, &[(k / block) as i32, block as i32])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    eval(&[&w_arr, &rs_arr, &sg_arr]).unwrap();

    let lin = OqhLinear::from_row_scale(w_arr, rs_arr, sg_arr, None, bits).unwrap();
    (lin, w_plain)
}

/// Builds a synthetic Trellis matrix `[n, k]` for any of the 7 FITQ codes + exact f64 reference weight `[n, k]`.
#[allow(clippy::type_complexity)]
fn build_trellis_matrix(
    rng: &mut SplitMix64,
    code: TrellisCode,
    n: usize,
    k: usize,
    isign_opt: Option<&[u32]>,
) -> (TrellisLinear, Vec<f64>, Vec<u32>, Vec<u32>, Vec<f32>, Vec<u32>, Vec<u32>) {
    assert_eq!(n % 128, 0);
    assert_eq!(k % 128, 0);
    let nw = code.words_per_tile() as usize;
    let num_tiles = (n / 16) * (k / 16);
    let fitq_words: Vec<u32> = (0..(num_tiles * nw)).map(|_| rng.next_u32()).collect();

    // Decode exact bytes using FITQ bit-stream specification
    let tile_bytes = code.decode_fitq_tile_bytes(&fitq_words);
    let centre = code.centre() as f64;
    let mut q_mat = vec![0.0f64; n * k];
    for tr in 0..(n / 16) {
        for tc in 0..(k / 16) {
            let t_idx = tr * (k / 16) + tc;
            let base = t_idx * 256;
            for r in 0..16 {
                for c in 0..16 {
                    q_mat[(tr * 16 + r) * k + (tc * 16 + c)] =
                        (tile_bytes[base + r * 16 + c] as f64) - centre;
                }
            }
        }
    }
    let var = q_mat.iter().map(|v| v * v).sum::<f64>() / (q_mat.len() as f64);
    let q_std = var.sqrt().max(1.0);
    // NOTE: rscale ALREADY has code UNIT folded in — never multiply by UNIT again!
    let rscale: Vec<f32> = (0..n)
        .map(|_| {
            let u = 0.75 + 0.5 * (rng.next_f32_sym() * 0.5 + 0.5);
            ((u as f64) * 0.03 / q_std) as f32
        })
        .collect();

    let rot_in = trellis_rot_in_for(k as i32) as usize;
    let isign_bits = match isign_opt {
        Some(s) => s.to_vec(),
        None => make_sign_bits_u32(rng, k),
    };
    let osign_bits = make_sign_bits_u32(rng, n);
    let isign_f64 = unpack_sign_bits_f64(&isign_bits, k);
    let osign_f64 = unpack_sign_bits_f64(&osign_bits, n);

    // Exact reference weight:
    //   W = diag(osign) @ H_128 @ ( (rscale[:, None] * (q - centre)) @ H_rot_in @ diag(isign) )
    let mut w = vec![0.0f64; n * k];
    for r in 0..n {
        let rs = rscale[r] as f64;
        for c in 0..k {
            w[r * k + c] = q_mat[r * k + c] * rs;
        }
    }
    // Right multiply by normalized H_rot_in (row-wise blocks of rot_in) then * isign
    fwht_blocks_f64(&mut w, rot_in);
    for r in 0..n {
        for c in 0..k {
            w[r * k + c] *= isign_f64[c];
        }
    }
    // Left multiply by normalized H_128 (column-wise blocks of 128) then * osign
    let mut col_buf = vec![0.0f64; n];
    for c in 0..k {
        for r in 0..n {
            col_buf[r] = w[r * k + c];
        }
        fwht_blocks_f64(&mut col_buf, 128);
        for r in 0..n {
            w[r * k + c] = col_buf[r] * osign_f64[r];
        }
    }

    let repacked = code.repack_words(&fitq_words, n, k);
    let words_per_row = (k * nw) / 256;
    let tq_words = MlxArray::from_slice_u32(&repacked, &[n as i32, words_per_row as i32]).unwrap();
    let tq_rscale = MlxArray::from_slice_f32(&rscale, &[n as i32]).unwrap();
    let tq_isign =
        MlxArray::from_slice_u32(&isign_bits, &[(k / rot_in) as i32, (rot_in / 32) as i32])
            .unwrap();
    let tq_osign = MlxArray::from_slice_u32(&osign_bits, &[(n / 128) as i32, 4]).unwrap();
    eval(&[&tq_words, &tq_rscale, &tq_isign, &tq_osign]).unwrap();

    let lin = TrellisLinear::from_parts(tq_words, tq_rscale, tq_isign, tq_osign).unwrap();
    (lin, w, repacked, fitq_words, rscale, isign_bits, osign_bits)
}

fn matmul_ref_f64(x: &[f32], w_nk: &[f64], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for o in 0..n {
            let mut acc = 0.0f64;
            for c in 0..k {
                acc += (x[r * k + c] as f64) * w_nk[o * k + c];
            }
            out[r * n + o] = acc as f32;
        }
    }
    out
}

fn act_ref_f64(g: f64, u: f64, act: TrellisActivation) -> f64 {
    match act {
        TrellisActivation::SiLU => (g / (1.0 + (-g).exp())) * u,
        TrellisActivation::ClampedSiLU { limit } => {
            let lim = limit as f64;
            let gc = g.min(lim);
            let uc = u.clamp(-lim, lim);
            (gc / (1.0 + (-gc).exp())) * uc
        }
        TrellisActivation::SiTU { beta, linear_beta } => {
            let b = beta as f64;
            let lb = linear_beta as f64;
            b * (g / b).tanh() / (1.0 + (-g).exp()) * (lb * (u / lb).tanh())
        }
    }
}

#[test]
fn test_oqh_v1_row_scale_group_affine_and_producer_sigmoid_vs_silu_isolation() {
    init_embedded_mlx_runtime(None, None).unwrap();
    OqhProducerFusion::clear_memo();
    OqhProducerFusion::clear_handoff();
    OqhProducerFusion::reset_fusion_stats();

    let mut rng = SplitMix64::new(0x000A_0001);
    let n = 64usize;
    let k = 512usize;
    let block = 256usize;
    let signs_a = make_sign_vec_f32(&mut rng, k);
    let signs_b = make_sign_vec_f32(&mut rng, k);

    // 1. Row-scale oQh v1 across ALL 6 supported bit widths {2, 3, 4, 5, 6, 8}
    let x_vec: Vec<f32> = (0..(16 * k))
        .map(|_| bf16::from_f32(rng.next_f32_sym() * 0.8).to_f32())
        .collect();
    let x_16 = MlxArray::from_slice_f32(&x_vec, &[16, k as i32])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let x_1 = x_16.slice_axis(0, 0, 1).unwrap();
    let x_3 = x_16.slice_axis(0, 0, 3).unwrap();
    eval(&[&x_16, &x_1, &x_3]).unwrap();

    for bits in [2, 3, 4, 5, 6, 8] {
        OqhProducerFusion::clear_memo();
        let (lin, w_plain) = build_oqh_v1_row_scale(&mut rng, n, k, bits, block, &signs_a);
        let w_ref_f64: Vec<f64> = w_plain.iter().map(|&v| v as f64).collect();
        let mut worst_err = 0.0f32;
        for (m, x_in) in [(1usize, &x_1), (3usize, &x_3), (16usize, &x_16)] {
            let y_got = lin.forward(x_in).unwrap();
            let y_ref = matmul_ref_f64(&x_vec[..(m * k)], &w_ref_f64, m, n, k);
            let yf = y_got.astype(Dtype::Float32).unwrap();
            eval(&[&yf]).unwrap();
            let err = rel_max_err(&yf.to_vec_f32().unwrap(), &y_ref);
            worst_err = worst_err.max(err);
            assert!(
                err < 1e-2,
                "oQh v1 row-scale bits={bits} M={m} rel_err={err:.6e} >= 1e-2"
            );
        }
        eprintln!("[oqh_v1] row_scale bits={bits} max_rel_err={worst_err:.6e}");

        // FP32 input auto-cast to BF16/FP16 and back to FP32
        let x_f32 = x_3.astype(Dtype::Float32).unwrap();
        let y_f32 = lin.forward(&x_f32).unwrap();
        assert_eq!(y_f32.dtype(), Dtype::Float32);
        let y_bf16 = lin.forward(&x_3).unwrap();
        let err_fp32 = rel_err_arrays(&y_f32, &y_bf16);
        assert!(
            err_fp32 < 1e-2,
            "oQh v1 FP32 auto-cast bits={bits} err={err_fp32:.6e}"
        );
    }

    // 2. Group-affine oQh v1 (`oqh_scales`/`oqh_biases`, GS128) for bits in {4, 6}
    for bits in [4, 6] {
        OqhProducerFusion::clear_memo();
        let w_dense_vec: Vec<f32> = (0..(n * k)).map(|_| rng.next_f32_sym() * 0.1).collect();
        let mut w_rot_f64: Vec<f64> = w_dense_vec
            .iter()
            .enumerate()
            .map(|(idx, &v)| (v as f64) * (signs_a[idx % k] as f64))
            .collect();
        fwht_blocks_f64(&mut w_rot_f64, block);
        let w_rot_f32: Vec<f32> = w_rot_f64.iter().map(|&v| v as f32).collect();
        let w_rot_arr = MlxArray::from_slice_f32(&w_rot_f32, &[n as i32, k as i32])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        let (wq, sc, bi_opt) = ops::quantize(&w_rot_arr, Some(128), Some(bits), "affine").unwrap();
        let bi = bi_opt.unwrap();
        let sg_arr = MlxArray::from_slice_f32(&signs_a, &[(k / block) as i32, block as i32])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        eval(&[&wq, &sc, &bi, &sg_arr]).unwrap();

        let lin = OqhLinear::from_group_affine(wq, sc, bi, sg_arr, None, bits, 128).unwrap();
        let w_deq = lin.dequantize().unwrap();
        let y_ref = x_16
            .astype(Dtype::Float32)
            .unwrap()
            .matmul(&w_deq.astype(Dtype::Float32).unwrap().transpose().unwrap())
            .unwrap();
        let y_got = lin.forward(&x_16).unwrap();
        let err = rel_err_arrays(&y_got, &y_ref);
        eprintln!("[oqh_v1] group_affine GS128 bits={bits} rel_err={err:.6e}");
        assert!(
            err < 1e-2,
            "oQh v1 group-affine GS128 bits={bits} rel_err={err:.6e} >= 1e-2"
        );
    }

    // 3. OqhSwitchLinear (row-scale 4-bit, 4 experts) + paired gather GEMV
    {
        let e_cnt = 4usize;
        let mut ws = Vec::new();
        let mut rss = Vec::new();
        let mut refs = Vec::new();
        for _ in 0..e_cnt {
            let (l, w_plain) = build_oqh_v1_row_scale(&mut rng, n, k, 4, block, &signs_a);
            ws.push(l.weight.clone());
            match &l.scale {
                rumlx_mlx::OqhScaleKind::RowScale { rscale } => rss.push(rscale.clone()),
                _ => unreachable!(),
            }
            refs.push(w_plain.into_iter().map(|v| v as f64).collect::<Vec<f64>>());
        }
        let w_refs: Vec<&MlxArray> = ws.iter().collect();
        let r_refs: Vec<&MlxArray> = rss.iter().collect();
        let w_stack = ops::stack(&w_refs, 0).unwrap();
        let r_stack = ops::stack(&r_refs, 0).unwrap();
        let sg_arr = MlxArray::from_slice_f32(&signs_a, &[(k / block) as i32, block as i32])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        eval(&[&w_stack, &r_stack, &sg_arr]).unwrap();

        let sw = OqhSwitchLinear::from_row_scale(w_stack, r_stack, sg_arr, 4).unwrap();
        let x_sw = x_1.reshape(&[1, 1, 1, k as i32]).unwrap();
        let idx = MlxArray::from_slice_u32(&[2, 0], &[1, 2]).unwrap();
        let out_sw = sw.apply(&x_sw, &idx, false).unwrap();
        let out_f32 = out_sw.astype(Dtype::Float32).unwrap();
        eval(&[&out_f32]).unwrap();
        let got_vec = out_f32.to_vec_f32().unwrap();
        for (slot, &expert) in [2usize, 0usize].iter().enumerate() {
            let ref_e = matmul_ref_f64(&x_vec[..k], &refs[expert], 1, n, k);
            let err = rel_max_err(&got_vec[(slot * n)..((slot + 1) * n)], &ref_e);
            assert!(err < 1e-2, "OqhSwitchLinear slot={slot} rel_err={err:.6e}");
        }
    }

    // 4. _MEMO strict (input_id, block, signs_id) sign-mismatch rejection!
    {
        OqhProducerFusion::clear_memo();
        OqhProducerFusion::reset_fusion_stats();
        let (lin_a1, _) = build_oqh_v1_row_scale(&mut rng, n, k, 4, block, &signs_a);
        let (lin_a2, _) = build_oqh_v1_row_scale(&mut rng, n, k, 4, block, &signs_a);
        let (lin_b, w_b_plain) = build_oqh_v1_row_scale(&mut rng, n, k, 4, block, &signs_b);
        assert_eq!(lin_a1.signs_id, lin_a2.signs_id);
        assert_ne!(lin_a1.signs_id, lin_b.signs_id);

        let _ = lin_a1.forward(&x_3).unwrap();
        assert_eq!(OqhProducerFusion::memo_hit_count(), 0);
        assert_eq!(OqhProducerFusion::memo_miss_count(), 1);

        // Same input + same block + same signs_id -> MUST hit _MEMO!
        let _ = lin_a2.forward(&x_3).unwrap();
        assert_eq!(OqhProducerFusion::memo_hit_count(), 1);
        assert_eq!(OqhProducerFusion::memo_miss_count(), 1);

        // Same input + same block + DIFFERENT signs_id -> MUST reject reuse & compute accurate output!
        let y_b = lin_b.forward(&x_3).unwrap();
        assert_eq!(OqhProducerFusion::memo_hit_count(), 1);
        assert_eq!(OqhProducerFusion::memo_miss_count(), 2);
        let w_b_f64: Vec<f64> = w_b_plain.iter().map(|&v| v as f64).collect();
        let y_b_ref = matmul_ref_f64(&x_vec[..(3 * k)], &w_b_f64, 3, n, k);
        let yf = y_b.astype(Dtype::Float32).unwrap();
        eval(&[&yf]).unwrap();
        let err = rel_max_err(&yf.to_vec_f32().unwrap(), &y_b_ref);
        assert!(
            err < 1e-2,
            "_MEMO sign-mismatch fallback produced wrong output: err={err:.6e}"
        );
    }

    // 5. oqh_norm producer fusion & skip rules (D % 256 != 0, D > 8192, Qwen4 4-stream hc_norm)
    {
        OqhProducerFusion::clear_memo();
        OqhProducerFusion::reset_fusion_stats();
        let w_norm = MlxArray::from_slice_f32(&vec![1.1f32; k], &[k as i32])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        let sg_norm = MlxArray::from_slice_f32(&signs_a, &[k as i32])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        let sg_id = OqhProducerFusion::compute_signs_id(&sg_norm).unwrap();
        let (plain, rot_opt) =
            OqhProducerFusion::rmsnorm_had_if_eligible(&x_3, &w_norm, &sg_norm, sg_id, 1e-6, false)
                .unwrap();
        let rot = rot_opt.expect("D=512 non-hc_norm must fuse oqh_norm");
        let base_norm = rumlx_mlx::fast::rms_norm(&x_3, Some(&w_norm), 1e-6).unwrap();
        assert!(rel_err_arrays(&plain, &base_norm) < 1e-5);
        // Check rotated output matches CPU FWHT(plain * signs)
        let plain_f32 = plain.astype(Dtype::Float32).unwrap();
        eval(&[&plain_f32]).unwrap();
        let pv = plain_f32.to_vec_f32().unwrap();
        let mut ref_rot: Vec<f64> = pv
            .iter()
            .enumerate()
            .map(|(i, &v)| (v as f64) * (signs_a[i % k] as f64))
            .collect();
        fwht_blocks_f64(&mut ref_rot, 256);
        let ref_rot_f32: Vec<f32> = ref_rot.iter().map(|&v| v as f32).collect();
        let got_rot_f32 = rot.astype(Dtype::Float32).unwrap();
        eval(&[&got_rot_f32]).unwrap();
        assert!(rel_max_err(&got_rot_f32.to_vec_f32().unwrap(), &ref_rot_f32) < 1e-2);

        // Qwen4 4-stream hc_norm MUST skip oqh_norm!
        let (_, skipped_hc) =
            OqhProducerFusion::rmsnorm_had_if_eligible(&x_3, &w_norm, &sg_norm, sg_id, 1e-6, true)
                .unwrap();
        assert!(skipped_hc.is_none(), "Qwen4 4-stream hc_norm must skip oqh_norm");

        // D = 384 (D % 256 != 0) MUST skip oqh_norm!
        let x_384 = MlxArray::zeros(&[2, 384], Dtype::BFloat16).unwrap();
        let w_384 = MlxArray::ones(&[384], Dtype::BFloat16).unwrap();
        let sg_384 = MlxArray::ones(&[384], Dtype::BFloat16).unwrap();
        let (_, skipped_mod) =
            OqhProducerFusion::rmsnorm_had_if_eligible(&x_384, &w_384, &sg_384, 1, 1e-6, false)
                .unwrap();
        assert!(skipped_mod.is_none(), "D=384 (D%256!=0) must skip oqh_norm");

        // D = 8448 (D > 8192) MUST skip oqh_norm!
        let x_big = MlxArray::zeros(&[1, 8448], Dtype::BFloat16).unwrap();
        let w_big = MlxArray::ones(&[8448], Dtype::BFloat16).unwrap();
        let sg_big = MlxArray::ones(&[8448], Dtype::BFloat16).unwrap();
        let (_, skipped_big) =
            OqhProducerFusion::rmsnorm_had_if_eligible(&x_big, &w_big, &sg_big, 2, 1e-6, false)
                .unwrap();
        assert!(skipped_big.is_none(), "D=8448 (D>8192) must skip oqh_norm");
    }

    // 6. oqh_gnorm: explicit GatedNormAct::SiLU (Qwen3.5) vs GatedNormAct::Sigmoid (Qwen4) + one-shot _HANDOFF
    {
        OqhProducerFusion::clear_memo();
        OqhProducerFusion::clear_handoff();
        OqhProducerFusion::reset_fusion_stats();

        let heads = 4usize;
        let head_dim = 128usize;
        let total = heads * head_dim; // 512
        let x_g_vec: Vec<f32> = (0..(2 * total))
            .map(|_| bf16::from_f32(rng.next_f32_sym() * 1.2).to_f32())
            .collect();
        // Use z biased around +2.5 so SiLU(z) = z * sigmoid(z) (~2.3) vs Sigmoid(z) (~0.92) diverge clearly!
        let z_g_vec: Vec<f32> = (0..(2 * total))
            .map(|_| bf16::from_f32(2.5 + rng.next_f32_sym() * 0.5).to_f32())
            .collect();
        let w_g_vec: Vec<f32> = (0..head_dim)
            .map(|_| bf16::from_f32(1.0 + rng.next_f32_sym() * 0.15).to_f32())
            .collect();

        let x_h = MlxArray::from_slice_f32(&x_g_vec, &[2, heads as i32, head_dim as i32])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        let z_h = MlxArray::from_slice_f32(&z_g_vec, &[2, heads as i32, head_dim as i32])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        let w_h = MlxArray::from_slice_f32(&w_g_vec, &[head_dim as i32])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        let sg_h = MlxArray::from_slice_f32(&signs_a, &[(total / block) as i32, block as i32])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        let sg_id = OqhProducerFusion::compute_signs_id(&sg_h).unwrap();

        let norm_ref = rumlx_mlx::fast::rms_norm(&x_h, Some(&w_h), 1e-6)
            .unwrap()
            .astype(Dtype::Float32)
            .unwrap();
        let z_f32 = z_h.astype(Dtype::Float32).unwrap();
        let ref_silu = norm_ref.mul(&ops::silu(&z_f32).unwrap()).unwrap();
        let ref_sigmoid = norm_ref.mul(&ops::sigmoid(&z_f32).unwrap()).unwrap();

        let (rot_silu, plain_silu) = OqhProducerFusion::gnorm_had_with_handoff(
            &x_h,
            &z_h,
            &w_h,
            &sg_h,
            sg_id,
            1e-6,
            block as i32,
            GatedNormAct::SiLU,
            101,
        )
        .unwrap();
        assert!(
            rel_err_arrays(&plain_silu, &ref_silu) < 1e-2,
            "oqh_gnorm SiLU plain mismatch"
        );
        // Verify SiLU and Sigmoid are strictly isolated (cannot cross-match!)
        assert!(
            rel_err_arrays(&plain_silu, &ref_sigmoid) > 0.3,
            "SiLU plain must NOT match Sigmoid reference"
        );

        // One-shot _HANDOFF consumption by out_proj after reshape [2, 4, 128] -> [2, 512]
        let (out_proj_raw, _) = build_oqh_v1_row_scale(&mut rng, n, total, 4, block, &signs_a);
        let out_proj = out_proj_raw.with_handoff_id(101);
        let reshaped = plain_silu.reshape(&[2, total as i32]).unwrap();
        let y_first = out_proj.forward(&reshaped).unwrap();
        assert_eq!(OqhProducerFusion::handoff_hit_count(), 1);
        // Second call with same reshaped input MUST NOT reuse consumed one-shot handoff!
        OqhProducerFusion::clear_memo();
        let y_second = out_proj.forward(&reshaped).unwrap();
        assert_eq!(OqhProducerFusion::handoff_hit_count(), 1);
        assert!(rel_err_arrays(&y_first, &y_second) < 1e-2);

        // Now test Qwen4 Sigmoid path!
        OqhProducerFusion::clear_handoff();
        let (rot_sig, plain_sig) = OqhProducerFusion::gnorm_had_with_handoff(
            &x_h,
            &z_h,
            &w_h,
            &sg_h,
            sg_id,
            1e-6,
            block as i32,
            GatedNormAct::Sigmoid,
            202,
        )
        .unwrap();
        assert!(
            rel_err_arrays(&plain_sig, &ref_sigmoid) < 1e-2,
            "oqh_gnorm Sigmoid plain mismatch"
        );
        assert!(
            rel_err_arrays(&plain_sig, &ref_silu) > 0.3,
            "Sigmoid plain must NOT match SiLU reference"
        );
        // Check rotated Sigmoid matches CPU FWHT(plain_sig * signs_a)
        let ps_f32 = plain_sig.astype(Dtype::Float32).unwrap();
        eval(&[&ps_f32]).unwrap();
        let mut ref_rot_sig: Vec<f64> = ps_f32
            .to_vec_f32()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, &v)| (v as f64) * (signs_a[i % total] as f64))
            .collect();
        fwht_blocks_f64(&mut ref_rot_sig, block);
        let ref_rot_sig_f32: Vec<f32> = ref_rot_sig.iter().map(|&v| v as f32).collect();
        let got_rot_sig = rot_sig.astype(Dtype::Float32).unwrap();
        eval(&[&got_rot_sig, &rot_silu]).unwrap();
        assert!(rel_max_err(&got_rot_sig.to_vec_f32().unwrap(), &ref_rot_sig_f32) < 1e-2);
    }

    // 7. oqh_act (m0 SwiGLU, m2 Clamped SwiGLU, m3 Pure Rotate, split & pair)
    {
        let a_vec: Vec<f32> = (0..(2 * k))
            .map(|_| bf16::from_f32(rng.next_f32_sym() * 6.0).to_f32())
            .collect();
        let b_vec: Vec<f32> = (0..(2 * k))
            .map(|_| bf16::from_f32(rng.next_f32_sym() * 6.0).to_f32())
            .collect();
        let a = MlxArray::from_slice_f32(&a_vec, &[2, k as i32])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        let b = MlxArray::from_slice_f32(&b_vec, &[2, k as i32])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        let ab = ops::concatenate(&[&a, &b], -1).unwrap();
        let sg = MlxArray::from_slice_f32(&signs_a, &[k as i32])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();

        for blk in [128i32, 256i32] {
            // m0: SwiGLU
            let m0_pair = OqhProducerFusion::act_had(&a, &b, &sg, blk, None).unwrap();
            let m0_split = OqhProducerFusion::act_split_had(&ab, &sg, blk, None).unwrap();
            assert!(rel_err_arrays(&m0_pair, &m0_split) < 1e-5);
            let mut ref_m0: Vec<f64> = a_vec
                .iter()
                .zip(b_vec.iter())
                .enumerate()
                .map(|(i, (&av, &bv))| {
                    act_ref_f64(av as f64, bv as f64, TrellisActivation::SiLU)
                        * (signs_a[i % k] as f64)
                })
                .collect();
            fwht_blocks_f64(&mut ref_m0, blk as usize);
            let ref_m0_f32: Vec<f32> = ref_m0.iter().map(|&v| v as f32).collect();
            let got_m0 = m0_pair.astype(Dtype::Float32).unwrap();
            eval(&[&got_m0]).unwrap();
            assert!(rel_max_err(&got_m0.to_vec_f32().unwrap(), &ref_m0_f32) < 1e-2);

            // m2: clamped SwiGLU
            let lim = 4.0f32;
            let m2_pair = OqhProducerFusion::act_had(&a, &b, &sg, blk, Some(lim)).unwrap();
            let m2_split = OqhProducerFusion::act_split_had(&ab, &sg, blk, Some(lim)).unwrap();
            assert!(rel_err_arrays(&m2_pair, &m2_split) < 1e-5);
            let mut ref_m2: Vec<f64> = a_vec
                .iter()
                .zip(b_vec.iter())
                .enumerate()
                .map(|(i, (&av, &bv))| {
                    act_ref_f64(
                        av as f64,
                        bv as f64,
                        TrellisActivation::ClampedSiLU { limit: lim },
                    ) * (signs_a[i % k] as f64)
                })
                .collect();
            fwht_blocks_f64(&mut ref_m2, blk as usize);
            let ref_m2_f32: Vec<f32> = ref_m2.iter().map(|&v| v as f32).collect();
            let got_m2 = m2_pair.astype(Dtype::Float32).unwrap();
            eval(&[&got_m2]).unwrap();
            assert!(rel_max_err(&got_m2.to_vec_f32().unwrap(), &ref_m2_f32) < 1e-2);

            // m3: pure rotation
            let m3 = OqhProducerFusion::rotate(&a, &sg, blk).unwrap();
            let mut ref_m3: Vec<f64> = a_vec
                .iter()
                .enumerate()
                .map(|(i, &av)| (av as f64) * (signs_a[i % k] as f64))
                .collect();
            fwht_blocks_f64(&mut ref_m3, blk as usize);
            let ref_m3_f32: Vec<f32> = ref_m3.iter().map(|&v| v as f32).collect();
            let got_m3 = m3.astype(Dtype::Float32).unwrap();
            eval(&[&got_m3]).unwrap();
            assert!(rel_max_err(&got_m3.to_vec_f32().unwrap(), &ref_m3_f32) < 1e-2);
        }
    }
}

#[test]
fn test_oqh_v2_trellis_all_7_codes_linear_moe_and_trellis_experts_parity() {
    init_embedded_mlx_runtime(None, None).unwrap();
    reset_trellis_dispatch_counts();
    let nax_on = has_metal4_nax();
    let mut rng = SplitMix64::new(0x000A_0002);

    // 1. All 7 FITQ 16x16 Trellis codes T2..T6 across M in {1, 4, 16, 64} + non-512-multiple K=640
    let n = 256usize;
    let k = 512usize;
    let x_64_vec: Vec<f32> = (0..(64 * k))
        .map(|_| bf16::from_f32(rng.next_f32_sym() * 0.7).to_f32())
        .collect();
    let x_64 = MlxArray::from_slice_f32(&x_64_vec, &[64, k as i32])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    eval(&[&x_64]).unwrap();

    let expected_ws = [
        (TrellisCode::T2, 16),
        (TrellisCode::T2p5, 20),
        (TrellisCode::T3, 24),
        (TrellisCode::T3p5, 28),
        (TrellisCode::T4, 32),
        (TrellisCode::T5, 40),
        (TrellisCode::T6, 48),
    ];
    for (code, expected_w) in expected_ws {
        assert_eq!(code.words_per_tile(), expected_w);
        let (lin, w_ref, ..) = build_trellis_matrix(&mut rng, code, n, k, None);
        assert_eq!(lin.code(), code);
        assert_eq!(lin.rot_in(), 512);

        // Verify dequantize_bf16 parity
        let w_deq = lin.dequantize_bf16().unwrap().astype(Dtype::Float32).unwrap();
        eval(&[&w_deq]).unwrap();
        let w_ref_f32: Vec<f32> = w_ref.iter().map(|&v| v as f32).collect();
        let deq_err = rel_max_err(&w_deq.to_vec_f32().unwrap(), &w_ref_f32);
        assert!(
            deq_err < 1e-2,
            "TrellisLinear({code:?}) dequantize rel_err={deq_err:.6e} >= 1e-2"
        );

        let mut worst_m_err = 0.0f32;
        for m in [1usize, 4, 16, 64] {
            let xm = x_64.slice_axis(0, 0, m as i32).unwrap();
            let y_got = lin.forward(&xm).unwrap().astype(Dtype::Float32).unwrap();
            eval(&[&y_got]).unwrap();
            let y_ref = matmul_ref_f64(&x_64_vec[..(m * k)], &w_ref, m, n, k);
            let err = rel_max_err(&y_got.to_vec_f32().unwrap(), &y_ref);
            worst_m_err = worst_m_err.max(err);
            assert!(
                err < 1e-2,
                "TrellisLinear({code:?}) M={m} K={k} rel_err={err:.6e} >= 1e-2"
            );
        }
        eprintln!(
            "[trellis nax={nax_on}] code={code:?} W={expected_w} deq_err={deq_err:.6e} max_gemv_gemm_err={worst_m_err:.6e}"
        );
    }

    // Also test non-512-multiple K=640 (rot_in=128) & K=4096 (rot_in=4096)
    for (k_extra, expected_rot) in [(640usize, 128i32), (4096usize, 4096i32)] {
        assert_eq!(trellis_rot_in_for(k_extra as i32), expected_rot);
        let (lin, w_ref, ..) = build_trellis_matrix(&mut rng, TrellisCode::T4, 128, k_extra, None);
        assert_eq!(lin.rot_in(), expected_rot);
        let xv: Vec<f32> = (0..(16 * k_extra))
            .map(|_| bf16::from_f32(rng.next_f32_sym() * 0.5).to_f32())
            .collect();
        let x_arr = MlxArray::from_slice_f32(&xv, &[16, k_extra as i32])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        for m in [1usize, 4, 16] {
            let xm = x_arr.slice_axis(0, 0, m as i32).unwrap();
            let y_got = lin.forward(&xm).unwrap().astype(Dtype::Float32).unwrap();
            eval(&[&y_got]).unwrap();
            let y_ref = matmul_ref_f64(&xv[..(m * k_extra)], &w_ref, m, 128, k_extra);
            let err = rel_max_err(&y_got.to_vec_f32().unwrap(), &y_ref);
            assert!(
                err < 1e-2,
                "TrellisLinear(T4) K={k_extra} rot_in={expected_rot} M={m} rel_err={err:.6e} >= 1e-2"
            );
        }
    }

    // Helper to build an expert stack:
    //   gate_up: shared 2D tq_isign `[K/rot, rot/32]`
    //   down:    3D tq_isign `[E, K/rot, rot/32]`
    let build_expert_stack = |rng: &mut SplitMix64,
                              code: TrellisCode,
                              num_experts: usize,
                              n_out: usize,
                              k_in: usize,
                              shared_isign: Option<&[u32]>| {
        let mut ws = Vec::new();
        let mut rss = Vec::new();
        let mut oss = Vec::new();
        let mut iss = Vec::new();
        let mut w_refs = Vec::new();
        for _ in 0..num_experts {
            let (lin, w_ref, ..) = build_trellis_matrix(rng, code, n_out, k_in, shared_isign);
            ws.push(lin.tq_words.clone());
            rss.push(lin.tq_rscale.clone());
            oss.push(lin.tq_osign.clone());
            iss.push(lin.tq_isign.clone());
            w_refs.push(w_ref);
        }
        let w_r: Vec<&MlxArray> = ws.iter().collect();
        let r_r: Vec<&MlxArray> = rss.iter().collect();
        let o_r: Vec<&MlxArray> = oss.iter().collect();
        let i_r: Vec<&MlxArray> = iss.iter().collect();
        let words = ops::stack(&w_r, 0).unwrap();
        let rscale = ops::stack(&r_r, 0).unwrap();
        let osign = ops::stack(&o_r, 0).unwrap();
        let isign = if shared_isign.is_some() {
            iss[0].clone() // 2D shared!
        } else {
            ops::stack(&i_r, 0).unwrap() // 3D per-expert!
        };
        eval(&[&words, &rscale, &osign, &isign]).unwrap();
        let stack =
            TrellisExpertStack::from_parts(words, rscale, isign, osign, shared_isign.is_some())
                .unwrap();
        (stack, w_refs)
    };

    // 2. TrellisMoE (gated shared_expert + SwiGLU, mixed routed T3 + shared T4, exact 2D/3D isign)
    {
        let num_experts = 4usize;
        let top_k = 2usize;
        let hidden = 512usize;
        let inter = 256usize;
        let shared_isign = make_sign_bits_u32(&mut rng, hidden);
        let (routed_gu, gu_refs) = build_expert_stack(
            &mut rng,
            TrellisCode::T3,
            num_experts,
            2 * inter,
            hidden,
            Some(&shared_isign),
        );
        let (routed_dn, dn_refs) = build_expert_stack(
            &mut rng,
            TrellisCode::T3,
            num_experts,
            hidden,
            inter,
            None,
        );
        assert_eq!(routed_gu.tq_isign.ndim(), 2, "gate_up.tq_isign must be 2D");
        assert_eq!(routed_dn.tq_isign.ndim(), 3, "down.tq_isign must be 3D");
        assert_eq!(routed_dn.tq_isign.dim(0), num_experts as i32);

        let (sh_gu, sh_gu_ref, ..) = build_trellis_matrix(
            &mut rng,
            TrellisCode::T4,
            2 * inter,
            hidden,
            Some(&shared_isign),
        );
        let (sh_dn, sh_dn_ref, ..) =
            build_trellis_matrix(&mut rng, TrellisCode::T4, hidden, inter, None);

        let sh_gate_vec: Vec<f32> = (0..hidden)
            .map(|_| bf16::from_f32(rng.next_f32_sym() * 0.2).to_f32())
            .collect();
        let sh_gate_w = MlxArray::from_slice_f32(&sh_gate_vec, &[1, hidden as i32])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        let router_vec: Vec<f32> = (0..(num_experts * hidden))
            .map(|_| bf16::from_f32(rng.next_f32_sym() * 0.1).to_f32())
            .collect();
        let router_w =
            MlxArray::from_slice_f32(&router_vec, &[num_experts as i32, hidden as i32])
                .unwrap()
                .astype(Dtype::BFloat16)
                .unwrap();
        eval(&[&sh_gate_w, &router_w]).unwrap();

        let moe = TrellisMoE::from_parts(
            MaybeQuantizedLinear::Dense(Linear::from_weights(router_w, None)),
            MaybeQuantizedLinear::Dense(Linear::from_weights(sh_gate_w, None)),
            routed_gu,
            routed_dn,
            sh_gu,
            sh_dn,
            top_k as i32,
            true,
        )
        .unwrap();

        // Test both decode (M=1, M=4) and prefill (M=68 > 64)
        for m in [1usize, 4, 68] {
            let xm_vec: Vec<f32> = (0..(m * hidden))
                .map(|_| bf16::from_f32(rng.next_f32_sym() * 0.6).to_f32())
                .collect();
            let xm = MlxArray::from_slice_f32(&xm_vec, &[1, m as i32, hidden as i32])
                .unwrap()
                .astype(Dtype::BFloat16)
                .unwrap();
            let inds_vec: Vec<u32> = (0..(m * top_k))
                .map(|i| ((i / top_k + (i % top_k) * 2) % num_experts) as u32)
                .collect();
            let scores_vec: Vec<f32> = (0..(m * top_k))
                .map(|i| if i % 2 == 0 { 0.65 } else { 0.35 })
                .collect();
            let inds = MlxArray::from_slice_u32(&inds_vec, &[1, m as i32, top_k as i32]).unwrap();
            let scores = MlxArray::from_slice_f32(&scores_vec, &[1, m as i32, top_k as i32])
                .unwrap()
                .astype(Dtype::BFloat16)
                .unwrap();

            let y_got = moe
                .forward_routed(&xm, &inds, &scores, None)
                .unwrap()
                .astype(Dtype::Float32)
                .unwrap();
            eval(&[&y_got]).unwrap();

            // Exact CPU f64 reference
            let mut y_ref = vec![0.0f32; m * hidden];
            for r in 0..m {
                let x_row = &xm_vec[(r * hidden)..((r + 1) * hidden)];
                let mut acc = vec![0.0f64; hidden];
                for s in 0..top_k {
                    let e = inds_vec[r * top_k + s] as usize;
                    let wgt = scores_vec[r * top_k + s] as f64;
                    let gu = matmul_ref_f64(x_row, &gu_refs[e], 1, 2 * inter, hidden);
                    let mut h_act = vec![0.0f32; inter];
                    for j in 0..inter {
                        h_act[j] =
                            act_ref_f64(gu[j] as f64, gu[inter + j] as f64, TrellisActivation::SiLU)
                                as f32;
                    }
                    let dn = matmul_ref_f64(&h_act, &dn_refs[e], 1, hidden, inter);
                    for j in 0..hidden {
                        acc[j] += wgt * (dn[j] as f64);
                    }
                }
                // Shared expert with sigmoid gate
                let gl: f64 = x_row
                    .iter()
                    .zip(sh_gate_vec.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                let sh_wgt = 1.0 / (1.0 + (-gl).exp());
                let sh_gu_out = matmul_ref_f64(x_row, &sh_gu_ref, 1, 2 * inter, hidden);
                let mut sh_act = vec![0.0f32; inter];
                for j in 0..inter {
                    sh_act[j] = act_ref_f64(
                        sh_gu_out[j] as f64,
                        sh_gu_out[inter + j] as f64,
                        TrellisActivation::SiLU,
                    ) as f32;
                }
                let sh_dn_out = matmul_ref_f64(&sh_act, &sh_dn_ref, 1, hidden, inter);
                for j in 0..hidden {
                    y_ref[r * hidden + j] = (acc[j] + sh_wgt * (sh_dn_out[j] as f64)) as f32;
                }
            }
            let err = rel_max_err(&y_got.to_vec_f32().unwrap(), &y_ref);
            eprintln!("[trellis nax={nax_on}] TrellisMoE(T3/T4 gated) M={m} rel_err={err:.6e}");
            assert!(
                err < 1e-2,
                "TrellisMoE (gated shared + mixed T3/T4) M={m} rel_err={err:.6e} >= 1e-2"
            );
        }
    }

    // 3. TrellisExperts Mode A: Inkling2 — NO shared_expert, SiTU(beta=4.0, linear_beta=25.0)
    {
        let num_experts = 4usize;
        let top_k = 2usize;
        let hidden = 512usize;
        let inter = 256usize;
        let shared_isign = make_sign_bits_u32(&mut rng, hidden);
        let (routed_gu, gu_refs) = build_expert_stack(
            &mut rng,
            TrellisCode::T4,
            num_experts,
            2 * inter,
            hidden,
            Some(&shared_isign),
        );
        let (routed_dn, dn_refs) = build_expert_stack(
            &mut rng,
            TrellisCode::T4,
            num_experts,
            hidden,
            inter,
            None,
        );
        let act = TrellisActivation::SiTU {
            beta: 4.0,
            linear_beta: 25.0,
        };
        let experts = TrellisExperts::from_parts(routed_gu, routed_dn, act).unwrap();

        for m in [2usize, 68] {
            let xm_vec: Vec<f32> = (0..(m * hidden))
                .map(|_| bf16::from_f32(rng.next_f32_sym() * 2.5).to_f32())
                .collect();
            let xm = MlxArray::from_slice_f32(&xm_vec, &[1, m as i32, hidden as i32])
                .unwrap()
                .astype(Dtype::BFloat16)
                .unwrap();
            let inds_vec: Vec<u32> = (0..(m * top_k))
                .map(|i| ((i / top_k + i % top_k) % num_experts) as u32)
                .collect();
            let scores_vec: Vec<f32> = vec![0.5; m * top_k];
            let inds = MlxArray::from_slice_u32(&inds_vec, &[1, m as i32, top_k as i32]).unwrap();
            let scores = MlxArray::from_slice_f32(&scores_vec, &[1, m as i32, top_k as i32])
                .unwrap()
                .astype(Dtype::BFloat16)
                .unwrap();

            let slots_got = experts
                .forward_slots(&xm, &inds)
                .unwrap()
                .astype(Dtype::Float32)
                .unwrap();
            let wsum_got = experts
                .forward_weighted(&xm, &inds, &scores, None)
                .unwrap()
                .astype(Dtype::Float32)
                .unwrap();
            eval(&[&slots_got, &wsum_got]).unwrap();

            let mut ref_slots = vec![0.0f32; m * top_k * hidden];
            let mut ref_wsum = vec![0.0f32; m * hidden];
            for r in 0..m {
                let x_row = &xm_vec[(r * hidden)..((r + 1) * hidden)];
                for s in 0..top_k {
                    let e = inds_vec[r * top_k + s] as usize;
                    let gu = matmul_ref_f64(x_row, &gu_refs[e], 1, 2 * inter, hidden);
                    let mut h_act = vec![0.0f32; inter];
                    for j in 0..inter {
                        h_act[j] = act_ref_f64(gu[j] as f64, gu[inter + j] as f64, act) as f32;
                    }
                    let dn = matmul_ref_f64(&h_act, &dn_refs[e], 1, hidden, inter);
                    for j in 0..hidden {
                        ref_slots[(r * top_k + s) * hidden + j] = dn[j];
                        ref_wsum[r * hidden + j] += 0.5 * dn[j];
                    }
                }
            }
            let err_slots = rel_max_err(&slots_got.to_vec_f32().unwrap(), &ref_slots);
            let err_wsum = rel_max_err(&wsum_got.to_vec_f32().unwrap(), &ref_wsum);
            eprintln!("[trellis nax={nax_on}] TrellisExperts(Inkling2 SiTU) M={m} slots={err_slots:.6e} wsum={err_wsum:.6e}");
            assert!(
                err_slots < 1e-2 && err_wsum < 1e-2,
                "TrellisExperts Inkling2 SiTU(4,25) M={m} slots={err_slots:.6e} wsum={err_wsum:.6e}"
            );
        }
    }

    // 4. TrellisExperts Mode B: DeepSeek-V4.1 — ungated shared_expert folded via `down.tq_rscale*2` + `swiglu_limit`
    {
        let num_experts = 4usize;
        let top_k = 2usize;
        let hidden = 512usize;
        let inter = 256usize;
        let shared_isign = make_sign_bits_u32(&mut rng, hidden);
        let (routed_gu, gu_refs) = build_expert_stack(
            &mut rng,
            TrellisCode::T4,
            num_experts,
            2 * inter,
            hidden,
            Some(&shared_isign),
        );
        let (routed_dn, dn_refs) = build_expert_stack(
            &mut rng,
            TrellisCode::T4,
            num_experts,
            hidden,
            inter,
            None,
        );
        let (sh_gate, sh_gate_ref, ..) =
            build_trellis_matrix(&mut rng, TrellisCode::T4, inter, hidden, Some(&shared_isign));
        let (sh_up, sh_up_ref, ..) =
            build_trellis_matrix(&mut rng, TrellisCode::T4, inter, hidden, Some(&shared_isign));
        let (sh_dn, sh_dn_ref, ..) =
            build_trellis_matrix(&mut rng, TrellisCode::T4, hidden, inter, None);

        let act = TrellisActivation::ClampedSiLU { limit: 7.0 };
        let experts = TrellisExperts::from_parts(routed_gu, routed_dn, act).unwrap();
        let folded = experts
            .fold_ungated_shared(&sh_gate, &sh_up, &sh_dn, top_k as i32)
            .unwrap()
            .expect("ungated shared expert with matching inter/isign/code must fold");

        for m in [3usize, 68] {
            let xm_vec: Vec<f32> = (0..(m * hidden))
                .map(|_| bf16::from_f32(rng.next_f32_sym() * 4.0).to_f32())
                .collect();
            let xm = MlxArray::from_slice_f32(&xm_vec, &[1, m as i32, hidden as i32])
                .unwrap()
                .astype(Dtype::BFloat16)
                .unwrap();
            let inds_vec: Vec<u32> = (0..(m * top_k))
                .map(|i| ((i / top_k + (i % top_k) * 3) % num_experts) as u32)
                .collect();
            let scores_vec: Vec<f32> = (0..(m * top_k))
                .map(|i| if i % 2 == 0 { 0.7 } else { 0.3 })
                .collect();
            let inds = MlxArray::from_slice_u32(&inds_vec, &[1, m as i32, top_k as i32]).unwrap();
            let scores = MlxArray::from_slice_f32(&scores_vec, &[1, m as i32, top_k as i32])
                .unwrap()
                .astype(Dtype::BFloat16)
                .unwrap();

            let y_got = folded
                .forward(&xm, &inds, &scores, None)
                .unwrap()
                .astype(Dtype::Float32)
                .unwrap();
            eval(&[&y_got]).unwrap();

            let mut y_ref = vec![0.0f32; m * hidden];
            for r in 0..m {
                let x_row = &xm_vec[(r * hidden)..((r + 1) * hidden)];
                let mut acc = vec![0.0f64; hidden];
                for s in 0..top_k {
                    let e = inds_vec[r * top_k + s] as usize;
                    let wgt = scores_vec[r * top_k + s] as f64;
                    let gu = matmul_ref_f64(x_row, &gu_refs[e], 1, 2 * inter, hidden);
                    let mut h_act = vec![0.0f32; inter];
                    for j in 0..inter {
                        h_act[j] = act_ref_f64(gu[j] as f64, gu[inter + j] as f64, act) as f32;
                    }
                    let dn = matmul_ref_f64(&h_act, &dn_refs[e], 1, hidden, inter);
                    for j in 0..hidden {
                        acc[j] += wgt * (dn[j] as f64);
                    }
                }
                // Ungated shared expert (weight = 1.0 exactly via sigmoid(0) * 2.0)
                let sg = matmul_ref_f64(x_row, &sh_gate_ref, 1, inter, hidden);
                let su = matmul_ref_f64(x_row, &sh_up_ref, 1, inter, hidden);
                let mut sh_act = vec![0.0f32; inter];
                for j in 0..inter {
                    sh_act[j] = act_ref_f64(sg[j] as f64, su[j] as f64, act) as f32;
                }
                let sh_dn_out = matmul_ref_f64(&sh_act, &sh_dn_ref, 1, hidden, inter);
                for j in 0..hidden {
                    y_ref[r * hidden + j] = (acc[j] + (sh_dn_out[j] as f64)) as f32;
                }
            }
            let err = rel_max_err(&y_got.to_vec_f32().unwrap(), &y_ref);
            eprintln!("[trellis nax={nax_on}] TrellisExperts(DeepSeek-V4.1 folded+limit) M={m} rel_err={err:.6e}");
            assert!(
                err < 1e-2,
                "TrellisExperts DeepSeek-V4.1 folded ungated shared + swiglu_limit M={m} rel_err={err:.6e} >= 1e-2"
            );
        }
    }

    // Verify dispatch routing: M5+ NAX dispatches Metal 4 NAX; RUMLX_FORCE_DISABLE_NAX=1 dispatches Metal 3.2 SIMD!
    if nax_on {
        assert!(
            trellis_nax_dispatch_count() > 0 && trellis_simd_dispatch_count() == 0,
            "expected NAX Trellis GEMM dispatches on Metal 4 host, got nax={} simd={}",
            trellis_nax_dispatch_count(),
            trellis_simd_dispatch_count()
        );
    } else {
        assert!(
            trellis_simd_dispatch_count() > 0 && trellis_nax_dispatch_count() == 0,
            "expected Metal 3.2 SIMD fallback dispatches when NAX disabled, got nax={} simd={}",
            trellis_nax_dispatch_count(),
            trellis_simd_dispatch_count()
        );
    }
    eprintln!(
        "[trellis nax={nax_on}] dispatch counts: nax={} simd={}",
        trellis_nax_dispatch_count(),
        trellis_simd_dispatch_count()
    );

    // 5. Verify SafetensorsLoader covers `switch_mlp`, `ffn.experts`, and `mlp.experts` paths
    {
        let tmp_dir: PathBuf = std::env::temp_dir().join(format!(
            "rumlx_trellis_paths_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();

        let hidden = 256usize;
        let inter = 128usize;
        let num_experts = 2usize;
        let shared_isign = make_sign_bits_u32(&mut rng, hidden);

        let mut raw_tensors: HashMap<String, (safetensors::Dtype, Vec<usize>, Vec<u8>)> =
            HashMap::new();
        let insert_u32 = |map: &mut HashMap<String, (safetensors::Dtype, Vec<usize>, Vec<u8>)>,
                          name: String,
                          shape: Vec<usize>,
                          data: &[u32]| {
            let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            map.insert(name, (safetensors::Dtype::U32, shape, bytes));
        };
        let insert_f32 = |map: &mut HashMap<String, (safetensors::Dtype, Vec<usize>, Vec<u8>)>,
                          name: String,
                          shape: Vec<usize>,
                          data: &[f32]| {
            let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            map.insert(name, (safetensors::Dtype::F32, shape, bytes));
        };

        for expert_prefix in ["layers.0.mlp.switch_mlp", "layers.1.ffn.experts", "layers.2.mlp.experts"] {
            let mut gu_w = Vec::new();
            let mut gu_r = Vec::new();
            let mut gu_o = Vec::new();
            let mut dn_w = Vec::new();
            let mut dn_r = Vec::new();
            let mut dn_i = Vec::new();
            let mut dn_o = Vec::new();
            for _ in 0..num_experts {
                let (_, _, rep, _, rs, _, os) = build_trellis_matrix(
                    &mut rng,
                    TrellisCode::T4,
                    2 * inter,
                    hidden,
                    Some(&shared_isign),
                );
                gu_w.extend_from_slice(&rep);
                gu_r.extend_from_slice(&rs);
                gu_o.extend_from_slice(&os);

                let (_, _, rep, _, rs, is, os) =
                    build_trellis_matrix(&mut rng, TrellisCode::T4, hidden, inter, None);
                dn_w.extend_from_slice(&rep);
                dn_r.extend_from_slice(&rs);
                dn_i.extend_from_slice(&is);
                dn_o.extend_from_slice(&os);
            }
            let gu_wcols = hidden * 32 / 256;
            let dn_wcols = inter * 32 / 256;
            insert_u32(
                &mut raw_tensors,
                format!("{expert_prefix}.gate_up_proj.tq_words"),
                vec![num_experts, 2 * inter, gu_wcols],
                &gu_w,
            );
            insert_f32(
                &mut raw_tensors,
                format!("{expert_prefix}.gate_up_proj.tq_rscale"),
                vec![num_experts, 2 * inter],
                &gu_r,
            );
            insert_u32(
                &mut raw_tensors,
                format!("{expert_prefix}.gate_up_proj.tq_isign"),
                vec![1, hidden / 32],
                &shared_isign,
            );
            insert_u32(
                &mut raw_tensors,
                format!("{expert_prefix}.gate_up_proj.tq_osign"),
                vec![num_experts, (2 * inter) / 128, 4],
                &gu_o,
            );

            insert_u32(
                &mut raw_tensors,
                format!("{expert_prefix}.down_proj.tq_words"),
                vec![num_experts, hidden, dn_wcols],
                &dn_w,
            );
            insert_f32(
                &mut raw_tensors,
                format!("{expert_prefix}.down_proj.tq_rscale"),
                vec![num_experts, hidden],
                &dn_r,
            );
            insert_u32(
                &mut raw_tensors,
                format!("{expert_prefix}.down_proj.tq_isign"),
                vec![num_experts, 1, inter / 32],
                &dn_i,
            );
            insert_u32(
                &mut raw_tensors,
                format!("{expert_prefix}.down_proj.tq_osign"),
                vec![num_experts, hidden / 128, 4],
                &dn_o,
            );
        }

        let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = raw_tensors
            .iter()
            .map(|(k, (dt, sh, bytes))| {
                (
                    k.clone(),
                    safetensors::tensor::TensorView::new(*dt, sh.clone(), bytes).unwrap(),
                )
            })
            .collect();
        let st_bytes = safetensors::serialize(views, None).unwrap();
        let st_path = tmp_dir.join("model.safetensors");
        fs::write(&st_path, st_bytes).unwrap();

        let loader = SafetensorsLoader::open(&tmp_dir).unwrap();
        for expert_prefix in ["layers.0.mlp.switch_mlp", "layers.1.ffn.experts", "layers.2.mlp.experts"] {
            assert!(
                loader.has_trellis_experts(expert_prefix),
                "loader must detect Trellis experts under '{expert_prefix}'"
            );
            let loaded = loader
                .load_trellis_experts(expert_prefix, TrellisActivation::SiLU)
                .unwrap();
            assert_eq!(loaded.code(), TrellisCode::T4);
        }
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}

#[test]
fn test_p2_carbon_oqh_and_trellis_all_guards_and_fixes() {
    init_embedded_mlx_runtime(None, None).unwrap();
    use rumlx_mlx::{
        LinearWeightKind, oqh_qmv, trellis_moe_act_rotate, trellis_moe_combine,
        trellis_moe_decode_dn, trellis_moe_decode_gu, trellis_moe_gemm, trellis_moe_plan,
    };

    let build_expert_stack = |rng: &mut SplitMix64,
                              code: TrellisCode,
                              num_experts: usize,
                              n_out: usize,
                              k_in: usize,
                              shared_isign: Option<&[u32]>| {
        let mut ws = Vec::new();
        let mut rss = Vec::new();
        let mut oss = Vec::new();
        let mut iss = Vec::new();
        let mut w_refs = Vec::new();
        for _ in 0..num_experts {
            let (lin, w_ref, ..) = build_trellis_matrix(rng, code, n_out, k_in, shared_isign);
            ws.push(lin.tq_words.clone());
            rss.push(lin.tq_rscale.clone());
            oss.push(lin.tq_osign.clone());
            iss.push(lin.tq_isign.clone());
            w_refs.push(w_ref);
        }
        let w_r: Vec<&MlxArray> = ws.iter().collect();
        let r_r: Vec<&MlxArray> = rss.iter().collect();
        let o_r: Vec<&MlxArray> = oss.iter().collect();
        let i_r: Vec<&MlxArray> = iss.iter().collect();
        let words = ops::stack(&w_r, 0).unwrap();
        let rscale = ops::stack(&r_r, 0).unwrap();
        let osign = ops::stack(&o_r, 0).unwrap();
        let isign = if shared_isign.is_some() {
            iss[0].clone()
        } else {
            ops::stack(&i_r, 0).unwrap()
        };
        eval(&[&words, &rscale, &osign, &isign]).unwrap();
        let stack =
            TrellisExpertStack::from_parts(words, rscale, isign, osign, shared_isign.is_some())
                .unwrap();
        (stack, w_refs)
    };

    let mut rng = SplitMix64::new(0xC4B0_9201);

    // ------------------------------------------------------------------------
    // Issue #4 (mlx): TrellisMoE::from_parts validates shared_gu/shared_dn shapes,
    //                 gw_arr.size() == hidden, and shared_gu.tq_isign == routed_gu.tq_isign
    // ------------------------------------------------------------------------
    {
        let num_experts = 2usize;
        let hidden = 256usize;
        let inter = 128usize;
        let isign_a = make_sign_bits_u32(&mut rng, hidden);
        let mut isign_b = isign_a.clone();
        isign_b[0] ^= 0xFFFF_FFFF;

        let (routed_gu, _) =
            build_expert_stack(&mut rng, TrellisCode::T4, num_experts, 2 * inter, hidden, Some(&isign_a));
        let (routed_dn, _) =
            build_expert_stack(&mut rng, TrellisCode::T4, num_experts, hidden, inter, None);
        let (sh_gu_ok, ..) =
            build_trellis_matrix(&mut rng, TrellisCode::T4, 2 * inter, hidden, Some(&isign_a));
        let (sh_dn_ok, ..) =
            build_trellis_matrix(&mut rng, TrellisCode::T4, hidden, inter, None);
        let (sh_gu_bad_inter, ..) =
            build_trellis_matrix(&mut rng, TrellisCode::T4, 2 * (inter * 2), hidden, Some(&isign_a));
        let (sh_dn_bad_inter, ..) =
            build_trellis_matrix(&mut rng, TrellisCode::T4, hidden, inter * 2, None);
        let (sh_gu_bad_isign, ..) =
            build_trellis_matrix(&mut rng, TrellisCode::T4, 2 * inter, hidden, Some(&isign_b));

        let gate_ok = MaybeQuantizedLinear::Dense(Linear::from_weights(
            MlxArray::zeros(&[num_experts as i32, hidden as i32], Dtype::BFloat16).unwrap(),
            None,
        ));
        let sh_gate_ok = MaybeQuantizedLinear::Dense(Linear::from_weights(
            MlxArray::zeros(&[1, hidden as i32], Dtype::BFloat16).unwrap(),
            None,
        ));
        let sh_gate_bad = MaybeQuantizedLinear::Dense(Linear::from_weights(
            MlxArray::zeros(&[1, (hidden / 2) as i32], Dtype::BFloat16).unwrap(),
            None,
        ));

        // Mismatched shared intermediate size -> Err
        assert!(
            TrellisMoE::from_parts(
                gate_ok.clone(),
                sh_gate_ok.clone(),
                routed_gu.clone(),
                routed_dn.clone(),
                sh_gu_bad_inter,
                sh_dn_bad_inter,
                2,
                true,
            )
            .is_err(),
            "TrellisMoE must reject I_shared != I_routed"
        );
        // Mismatched shared_expert_gate size -> Err
        assert!(
            TrellisMoE::from_parts(
                gate_ok.clone(),
                sh_gate_bad,
                routed_gu.clone(),
                routed_dn.clone(),
                sh_gu_ok.clone(),
                sh_dn_ok.clone(),
                2,
                true,
            )
            .is_err(),
            "TrellisMoE must reject gw_arr.size() != hidden"
        );
        // Mismatched shared_gu.tq_isign vs routed_gu.tq_isign -> Err
        assert!(
            TrellisMoE::from_parts(
                gate_ok,
                sh_gate_ok,
                routed_gu,
                routed_dn,
                sh_gu_bad_isign,
                sh_dn_ok,
                2,
                true,
            )
            .is_err(),
            "TrellisMoE must reject shared_gu.tq_isign != routed_gu.tq_isign"
        );
    }

    // ------------------------------------------------------------------------
    // Issue #5: SafetensorsLoader::inspect_linear with E == K / rot_in (2D shared tq_isign)
    // ------------------------------------------------------------------------
    {
        let tmp = tempfile::tempdir().unwrap();
        let mut raw_tensors: HashMap<String, (safetensors::Dtype, Vec<usize>, Vec<u8>)> =
            HashMap::new();
        let add_u32 = |map: &mut HashMap<String, (safetensors::Dtype, Vec<usize>, Vec<u8>)>,
                       name: &str,
                       shape: Vec<usize>| {
            let n: usize = shape.iter().product();
            map.insert(name.into(), (safetensors::Dtype::U32, shape, vec![0u8; n * 4]));
        };
        let add_f32 = |map: &mut HashMap<String, (safetensors::Dtype, Vec<usize>, Vec<u8>)>,
                       name: &str,
                       shape: Vec<usize>| {
            let n: usize = shape.iter().product();
            map.insert(name.into(), (safetensors::Dtype::F32, shape, vec![0u8; n * 4]));
        };

        // Case 1: E=2, K=512, rot_in=256 => K/rot_in == 2 == E, code T2 (W=16 => cols=32).
        // Old bug divided by E=2 -> K'=256 -> W'=32 -> silently misclassified as T4!
        add_u32(&mut raw_tensors, "m.gate_up_proj.tq_words", vec![2, 256, 32]);
        add_f32(&mut raw_tensors, "m.gate_up_proj.tq_rscale", vec![2, 256]);
        add_u32(&mut raw_tensors, "m.gate_up_proj.tq_isign", vec![2, 8]); // 2D [K/rot_in, rot_in/32]
        add_u32(&mut raw_tensors, "m.gate_up_proj.tq_osign", vec![2, 2, 4]);

        // Case 2: 3D per-expert down_proj with E=2, K=256, rot_in=128 => 3D [2, 2, 4], code T3 (W=24 => cols=24)
        add_u32(&mut raw_tensors, "m.down_proj.tq_words", vec![2, 512, 24]);
        add_f32(&mut raw_tensors, "m.down_proj.tq_rscale", vec![2, 512]);
        add_u32(&mut raw_tensors, "m.down_proj.tq_isign", vec![2, 2, 4]); // 3D [E, K/rot_in, rot_in/32]
        add_u32(&mut raw_tensors, "m.down_proj.tq_osign", vec![2, 4, 4]);

        let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = raw_tensors
            .iter()
            .map(|(k, (dt, sh, bytes))| {
                (
                    k.clone(),
                    safetensors::tensor::TensorView::new(*dt, sh.clone(), bytes).unwrap(),
                )
            })
            .collect();
        let st_bytes = safetensors::serialize(views, None).unwrap();
        fs::write(tmp.path().join("model.safetensors"), st_bytes).unwrap();

        let loader = SafetensorsLoader::open(tmp.path()).unwrap();
        assert_eq!(
            loader.inspect_linear("m.gate_up_proj").unwrap(),
            LinearWeightKind::Trellis {
                code: TrellisCode::T2,
                out_features: 256,
                in_features: 512,
                rot_in: 256,
            }
        );
        assert_eq!(
            loader.inspect_linear("m.down_proj").unwrap(),
            LinearWeightKind::Trellis {
                code: TrellisCode::T3,
                out_features: 512,
                in_features: 256,
                rot_in: 128,
            }
        );
    }

    // ------------------------------------------------------------------------
    // Issue #6: TrellisLinear 2D tq_isign self-describing rot_in (< 512 on K=512)
    //           + concat_out_features tq_isign check & 1D/2D osign concat
    // ------------------------------------------------------------------------
    {
        let n = 128usize;
        let k = 512usize;
        let custom_rot_in = 256usize; // K % 512 == 0, but explicit rot_in = 256 < 512!
        let code = TrellisCode::T4;
        let wpt = code.words_per_tile() as usize;
        let tiles_n = n / 16;
        let tiles_k = k / 16;
        let tile_words: Vec<u32> = (0..(tiles_n * tiles_k * wpt)).map(|_| rng.next_u32()).collect();
        let repacked = code.repack_words(&tile_words, n, k);
        let tile_bytes = code.decode_fitq_tile_bytes(&tile_words);
        let centre = code.centre() as f64;
        let rscale: Vec<f32> = (0..n).map(|_| 0.005 + rng.next_f32_sym().abs() * 0.005).collect();
        let isign_a = make_sign_bits_u32(&mut rng, k);
        let mut isign_b = isign_a.clone();
        isign_b[0] ^= 1;
        let osign_a = make_sign_bits_u32(&mut rng, n);
        let osign_b = make_sign_bits_u32(&mut rng, n);

        // Compute exact CPU reference with custom_rot_in = 256:
        // W = diag(osign) @ H_128 @ ((rscale[:, None] * (q - centre)) @ H_256 @ diag(isign))
        let mut w_f64 = vec![0.0f64; n * k];
        for tn in 0..tiles_n {
            for tk in 0..tiles_k {
                let base = (tn * tiles_k + tk) * 256;
                for r in 0..16 {
                    let gr = tn * 16 + r;
                    let rs = rscale[gr] as f64;
                    for c in 0..16 {
                        w_f64[gr * k + (tk * 16 + c)] =
                            ((tile_bytes[base + r * 16 + c] as f64) - centre) * rs;
                    }
                }
            }
        }
        let is_f64 = unpack_sign_bits_f64(&isign_a, k);
        let os_f64 = unpack_sign_bits_f64(&osign_a, n);
        fwht_blocks_f64(&mut w_f64, custom_rot_in);
        for r in 0..n {
            for c in 0..k {
                w_f64[r * k + c] *= is_f64[c];
            }
        }
        let mut col = vec![0.0f64; n];
        for c in 0..k {
            for r in 0..n {
                col[r] = w_f64[r * k + c];
            }
            fwht_blocks_f64(&mut col, 128);
            for r in 0..n {
                w_f64[r * k + c] = col[r] * os_f64[r];
            }
        }

        // 2D tq_isign shape [2, 8] -> rot_in = 256 (NOT 512!)
        let tl_a = TrellisLinear::from_parts(
            MlxArray::from_slice_u32(&repacked, &[n as i32, (k * wpt / 256) as i32]).unwrap(),
            MlxArray::from_slice_f32(&rscale, &[n as i32]).unwrap(),
            MlxArray::from_slice_u32(&isign_a, &[2, 8]).unwrap(),
            MlxArray::from_slice_u32(&osign_a, &[(n / 128) as i32, 4]).unwrap(),
        )
        .unwrap();
        assert_eq!(tl_a.rot_in(), 256);

        // Bad 2D osign (dim(1) != 4) must error
        assert!(
            TrellisLinear::from_parts(
                MlxArray::from_slice_u32(&repacked, &[n as i32, (k * wpt / 256) as i32]).unwrap(),
                MlxArray::from_slice_f32(&rscale, &[n as i32]).unwrap(),
                MlxArray::from_slice_u32(&isign_a, &[2, 8]).unwrap(),
                MlxArray::from_slice_u32(&osign_a, &[2, 2]).unwrap(),
            )
            .is_err(),
            "2D tq_osign with dim(1) != 4 must be rejected"
        );

        // Forward at M=1 (must bypass dense GEMV since K%512==0 && rot_in<512) and M=8
        for m in [1usize, 8] {
            let xv: Vec<f32> = (0..(m * k))
                .map(|_| bf16::from_f32(rng.next_f32_sym() * 2.0).to_f32())
                .collect();
            let x = MlxArray::from_slice_f32(&xv, &[m as i32, k as i32])
                .unwrap()
                .astype(Dtype::BFloat16)
                .unwrap();
            let y_got = tl_a.forward(&x).unwrap().astype(Dtype::Float32).unwrap();
            eval(&[&y_got]).unwrap();
            let y_ref = matmul_ref_f64(&xv, &w_f64, m, n, k);
            let err = rel_max_err(&y_got.to_vec_f32().unwrap(), &y_ref);
            assert!(
                err < 1.5e-2,
                "TrellisLinear custom rot_in=256 (K=512) M={m} mismatch: err={err}"
            );
        }

        // concat_out_features: mismatched tq_isign MUST error
        let tl_diff_isign = TrellisLinear::from_parts(
            MlxArray::from_slice_u32(&repacked, &[n as i32, (k * wpt / 256) as i32]).unwrap(),
            MlxArray::from_slice_f32(&rscale, &[n as i32]).unwrap(),
            MlxArray::from_slice_u32(&isign_b, &[2, 8]).unwrap(),
            MlxArray::from_slice_u32(&osign_b, &[(n / 128) as i32, 4]).unwrap(),
        )
        .unwrap();
        assert!(
            TrellisLinear::concat_out_features(&[&tl_a, &tl_diff_isign]).is_err(),
            "concat_out_features must reject mismatched tq_isign"
        );

        // concat_out_features: same tq_isign + mixed 1D/2D tq_osign MUST succeed and match
        let tl_same_isign_1d_osign = TrellisLinear::from_parts(
            MlxArray::from_slice_u32(&repacked, &[n as i32, (k * wpt / 256) as i32]).unwrap(),
            MlxArray::from_slice_f32(&rscale, &[n as i32]).unwrap(),
            MlxArray::from_slice_u32(&isign_a, &[2, 8]).unwrap(),
            MlxArray::from_slice_u32(&osign_b, &[(n / 32) as i32]).unwrap(), // 1D osign
        )
        .unwrap();
        let cat = TrellisLinear::concat_out_features(&[&tl_a, &tl_same_isign_1d_osign]).unwrap();
        assert_eq!(cat.out_features(), (2 * n) as i32);
        assert_eq!(cat.rot_in(), 256);
        let x2 = MlxArray::ones(&[2, k as i32], Dtype::BFloat16).unwrap();
        let ya = tl_a.forward(&x2).unwrap();
        let yb = tl_same_isign_1d_osign.forward(&x2).unwrap();
        let y_exp = ops::concatenate(&[&ya, &yb], -1).unwrap();
        let y_cat = cat.forward(&x2).unwrap();
        assert!(rel_err_arrays(&y_cat, &y_exp) < 1e-3);
    }

    // ------------------------------------------------------------------------
    // Issue #7: oqh_qmv paired N%4!=0 & K%16!=0 + trellis_moe_* C++ bounds guards
    // ------------------------------------------------------------------------
    {
        let k_ok = 256i32;
        let x_ok = MlxArray::ones(&[1, k_ok], Dtype::BFloat16).unwrap();
        let w_n6 = MlxArray::zeros(&[6, k_ok * 4 / 32], Dtype::UInt32).unwrap();
        let rs_n6 = MlxArray::ones(&[6], Dtype::BFloat16).unwrap();
        // Unpaired N=6 succeeds (CoarseDraftHead arbitrary top_k!)
        let y_unpaired = oqh_qmv(&x_ok, &w_n6, &rs_n6, None, 4).unwrap();
        eval(&[&y_unpaired]).unwrap();
        assert_eq!(y_unpaired.shape(), vec![1, 6]);
        // Paired N=6 (N % 4 != 0) MUST return Err
        assert!(
            oqh_qmv(&x_ok, &w_n6, &rs_n6, Some((&w_n6, &rs_n6)), 4).is_err(),
            "paired oqh_qmv with N%4!=0 must be rejected"
        );
        // K % 16 != 0 (bits=4, cols=1 => K=8) MUST return Err
        let x_k8 = MlxArray::ones(&[1, 8], Dtype::BFloat16).unwrap();
        let w_k8 = MlxArray::zeros(&[4, 1], Dtype::UInt32).unwrap();
        let rs_k8 = MlxArray::ones(&[4], Dtype::BFloat16).unwrap();
        assert!(
            oqh_qmv(&x_k8, &w_k8, &rs_k8, None, 4).is_err(),
            "oqh_qmv with K%16!=0 must be rejected"
        );

        // OqhSwitchLinear::apply_pair with out_features=6 falls back cleanly (no crash)
        let sg_256 = MlxArray::ones(&[1, k_ok], Dtype::BFloat16).unwrap();
        let sw_a = OqhSwitchLinear::from_row_scale(
            MlxArray::zeros(&[2, 6, k_ok * 4 / 32], Dtype::UInt32).unwrap(),
            MlxArray::ones(&[2, 6], Dtype::BFloat16).unwrap(),
            sg_256.clone(),
            4,
        )
        .unwrap();
        let sw_b = OqhSwitchLinear::from_row_scale(
            MlxArray::zeros(&[2, 6, k_ok * 4 / 32], Dtype::UInt32).unwrap(),
            MlxArray::ones(&[2, 6], Dtype::BFloat16).unwrap(),
            sg_256,
            4,
        )
        .unwrap();
        let idx = MlxArray::from_slice_u32(&[0, 1], &[2]).unwrap();
        let y_pair = sw_a.apply_pair(&sw_b, &x_ok, &idx, false).unwrap();
        eval(&[&y_pair]).unwrap();
        assert_eq!(y_pair.shape(), vec![2, 12]);

        // Trellis MoE C++ guards: hidden=0, kr>4096 (4224), num_experts>=1024, bad bm, tiny buffers
        let u32_1 = MlxArray::zeros(&[1], Dtype::UInt32).unwrap();
        let f32_1 = MlxArray::zeros(&[1], Dtype::Float32).unwrap();
        let bf_1 = MlxArray::zeros(&[1], Dtype::BFloat16).unwrap();
        let f16_1 = MlxArray::zeros(&[1], Dtype::Float16).unwrap();
        assert!(
            trellis_moe_decode_gu(
                &u32_1, &f32_1, &u32_1, &u32_1, &u32_1, &bf_1, &u32_1, &bf_1,
                TrellisCode::T4, TrellisCode::T4, 0, 128, 2, 1, false,
            )
            .is_err()
        );
        assert!(
            trellis_moe_decode_gu(
                &u32_1, &f32_1, &u32_1, &u32_1, &u32_1, &bf_1, &u32_1, &bf_1,
                TrellisCode::T4, TrellisCode::T4, 4224, 128, 2, 1, false,
            )
            .is_err()
        );
        assert!(
            trellis_moe_decode_dn(
                &u32_1, &f32_1, &u32_1, &u32_1, &u32_1, &f32_1, &u32_1, &bf_1, None,
                TrellisCode::T4, TrellisCode::T4, 256, 4224, 2, 0, false, true,
                TrellisActivation::SiLU, Dtype::BFloat16,
            )
            .is_err()
        );
        assert!(trellis_moe_plan(&u32_1, &u32_1, 1024, 16, 1, 1).is_err());
        assert!(trellis_moe_plan(&u32_1, &u32_1, 4, 24, 1, 1).is_err());
        assert!(
            trellis_moe_act_rotate(
                &bf_1, &u32_1, &u32_1, &u32_1, 1, 128, 128, 1024, false, TrellisActivation::SiLU,
            )
            .is_err()
        );
        assert!(
            trellis_moe_gemm(
                &u32_1, &u32_1, &f16_1, &f32_1, &f32_1, &f32_1, &u32_1, &u32_1,
                &u32_1, &u32_1, &bf_1, &f32_1, TrellisCode::T4, TrellisCode::T4,
                128, 128, 128, 1024, 1, false, false, 16, 1,
            )
            .is_err()
        );
        assert!(trellis_moe_combine(None, &bf_1, &u32_1, 1, 0, 1, Dtype::BFloat16).is_err());
    }

    // ------------------------------------------------------------------------
    // Issue #8: OqhProducerFusion::handoff_take destroys mismatched stale slot
    // ------------------------------------------------------------------------
    {
        OqhProducerFusion::clear_handoff();
        let hid = 0xDEAD_BEEF_1234u64;
        let signs_id = 42u64;
        let stale = MlxArray::ones(&[1, 256], Dtype::BFloat16).unwrap();
        OqhProducerFusion::handoff_store(hid, 256, signs_id, 256, stale);
        // Mismatched expected_elems must return None AND destroy the slot!
        assert!(OqhProducerFusion::handoff_take(hid, 256, signs_id, 512).is_none());
        // Subsequent call with original matching params must ALSO return None (no stale reuse!)
        assert!(
            OqhProducerFusion::handoff_take(hid, 256, signs_id, 256).is_none(),
            "handoff_take must remove & destroy mismatched stale slot immediately"
        );
    }

    // ------------------------------------------------------------------------
    // Issue #12 (mlx): OqhLinear::GroupAffine with Float16 scales + BFloat16 input
    // ------------------------------------------------------------------------
    {
        let k = 256i32;
        let n = 64i32;
        let signs_f16 = MlxArray::from_slice_f32(&make_sign_vec_f32(&mut rng, k as usize), &[1, k])
            .unwrap()
            .astype(Dtype::Float16)
            .unwrap();
        let w_f16 = MlxArray::from_slice_f32(
            &(0..(n * k) as usize).map(|_| rng.next_f32_sym() * 0.2).collect::<Vec<_>>(),
            &[n, k],
        )
        .unwrap()
        .astype(Dtype::Float16)
        .unwrap();
        let (wq, qs, qb_opt) = ops::quantize(&w_f16, Some(128), Some(4), "affine").unwrap();
        let oqh_f16 =
            OqhLinear::from_group_affine(wq, qs, qb_opt.unwrap(), signs_f16, None, 4, 128).unwrap();
        assert_eq!(oqh_f16.activation_dtype(), Dtype::Float16);

        let x_bf16 = MlxArray::from_slice_f32(
            &(0..(2 * k) as usize).map(|_| rng.next_f32_sym() * 0.5).collect::<Vec<_>>(),
            &[2, k],
        )
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
        let x_f16 = x_bf16.astype(Dtype::Float16).unwrap();

        let y_from_bf = oqh_f16.forward(&x_bf16).unwrap();
        let y_from_fp = oqh_f16.forward(&x_f16).unwrap();
        assert!(
            rel_err_arrays(&y_from_bf, &y_from_fp) < 2e-2,
            "OqhLinear::GroupAffine FP16 with BF16 activation must succeed and match FP16 activation"
        );

        let rows = MlxArray::from_slice_i32(&[0, 5, 17, 63], &[4]).unwrap();
        let x_rot_bf = MlxArray::ones(&[1, k], Dtype::BFloat16).unwrap();
        let y_rescore = oqh_f16.rescore_rotated_rows(&x_rot_bf, &rows).unwrap();
        eval(&[&y_rescore]).unwrap();
        assert_eq!(y_rescore.shape(), vec![1, 4]);
    }
}
