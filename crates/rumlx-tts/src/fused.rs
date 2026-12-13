//! TTS-local fused Metal kernels and `CompiledFn::compile_shapeless` elementwise helpers.
//!
//! Preserves Fish Audio Drama 3's hard numerical invariant:
//! - Backbone and Tower RMSNorm weights are pre-shifted (`1 + w`) in **Float32**
//!   (because BF16 only resolves 1/128 near 1.0). When inputs are BF16/FP16,
//!   [`fused_residual_rmsnorm_preshifted`] keeps the `weight` operand in Float32
//!   inside a single Metal dispatch instead of truncating it to BF16.
//! - For Float32 inputs (such as all Fish S1 DAC blocks and F32 unit tests), it
//!   delegates directly to [`rumlx_mlx::kernels::fused_residual_rmsnorm`].

use std::sync::OnceLock;

use rumlx_mlx::kernels::fused_residual_rmsnorm;
use rumlx_mlx::nn::RmsNorm;
use rumlx_mlx::{
    CompiledFn, Dtype, MetalKernel, MlxArray, MlxError, TemplateArg, metal_is_available, ops,
};

// ============================================================================
// 1. Pre-shifted F32-weight fused residual + RMSNorm
// ============================================================================

const FUSED_RESIDUAL_RMSNORM_F32W_SOURCE: &str = r#"
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr uint THREADS = 256;
    constexpr uint NSG = 8;

    threadgroup float sg_sum[NSG];

    size_t base = size_t(row) * size_t(D);
    float local_sq = 0.0f;
    for (uint i = tid; i < uint(D); i += THREADS) {
        T h_q = T(float(x[base + i]) + float(residual[base + i]));
        h_out[base + i] = h_q;
        float h_qf = float(h_q);
        local_sq += h_qf * h_qf;
    }
    float s = simd_sum(local_sq);
    if (lane == 0) {
        sg_sum[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = (lane < NSG) ? sg_sum[lane] : 0.0f;
    total_sq = simd_sum(total_sq);
    float inv_rms = metal::precise::rsqrt(total_sq / float(D) + eps_buf[0]);

    for (uint i = tid; i < uint(D); i += THREADS) {
        float hv = float(h_out[base + i]);
        float wv = weight_f32[i];
        normed_out[base + i] = T(hv * inv_rms * wv);
    }
"#;

static RESIDUAL_RMSNORM_F32W_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_residual_rmsnorm_f32w_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = RESIDUAL_RMSNORM_F32W_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_tts_fused_residual_rmsnorm_f32w",
            &["x", "residual", "weight_f32", "eps_buf"],
            &["normed_out", "h_out"],
            FUSED_RESIDUAL_RMSNORM_F32W_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Fused residual addition + pre-shifted RMSNorm returning `(normed_out, h_out)` where
/// `h_out = x + residual` and `normed_out = norm(h_out)`.
///
/// - When `x.dtype() == Float32` or `!norm.config.compute_f32`, calls
///   [`rumlx_mlx::kernels::fused_residual_rmsnorm`] directly with `zero_centered = false`.
/// - When `norm.config.compute_f32` and `x` is `BFloat16`/`Float16`, runs a single Metal
///   kernel that keeps `norm.weight` in **Float32** (zero BF16 weight quantization drift
///   around `1 + w` and zero duplicate `+1` shift).
pub(crate) fn fused_residual_rmsnorm_preshifted(
    x: &MlxArray,
    residual: &MlxArray,
    norm: &RmsNorm,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let dtype = x.dtype();
    let res_same = if residual.dtype() == dtype {
        residual.clone()
    } else {
        residual.astype(dtype)?
    };

    // Guard against grouped norms or unshifted zero-centered configs (never used by Drama 3).
    if norm.config.group_size.is_some() || norm.config.zero_centered_unshifted {
        let h = x.add(&res_same)?;
        let out = norm.forward(&h)?;
        return Ok((out, h));
    }

    // Float32 activations (all DAC blocks + F32 tests) or non-F32-norm configs:
    // delegate directly to `rumlx_mlx::kernels::fused_residual_rmsnorm`.
    if dtype == Dtype::Float32 || !norm.config.compute_f32 {
        return fused_residual_rmsnorm(x, &res_same, &norm.weight, norm.config.eps, false);
    }

    let shape = x.shape();
    if shape.is_empty() || shape != res_same.shape() {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_residual_rmsnorm_preshifted shape mismatch: x={shape:?}, residual={:?}",
            res_same.shape()
        )));
    }
    let dim = *shape.last().unwrap();
    let w_flat = norm.weight.flatten(0, -1)?;
    if w_flat.dim(0) != dim {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_residual_rmsnorm_preshifted weight len ({}) != last dim ({dim})",
            w_flat.dim(0)
        )));
    }

    let num_rows: usize = shape[..shape.len() - 1].iter().map(|&d| d as usize).product();
    if num_rows == 0 || dim == 0 {
        let h = x.add(&res_same)?;
        return Ok((h.clone(), h));
    }

    if metal_is_available()
        && matches!(dtype, Dtype::BFloat16 | Dtype::Float16)
        && num_rows <= (i32::MAX / 256) as usize
    {
        let kernel = get_residual_rmsnorm_f32w_kernel()?;
        let w_f32 = if w_flat.dtype() == Dtype::Float32 {
            w_flat
        } else {
            w_flat.astype(Dtype::Float32)?
        };
        let eps_buf = MlxArray::from_slice_f32(&[norm.config.eps], &[1])?;
        let outs = kernel.apply(
            &[x, &res_same, &w_f32, &eps_buf],
            &[&shape, &shape],
            &[dtype, dtype],
            ((num_rows as i32) * 256, 1, 1),
            (256, 1, 1),
            &[("T", TemplateArg::Dtype(dtype)), ("D", TemplateArg::Int(dim))],
            None,
            false,
        )?;
        let mut iter = outs.into_iter();
        let normed_out = iter.next().unwrap();
        let h_out = iter.next().unwrap();
        Ok((normed_out, h_out))
    } else {
        let h = x.add(&res_same)?;
        let out = norm.forward(&h)?;
        Ok((out, h))
    }
}

// ============================================================================
// 2. Shapeless-compiled elementwise micro-graphs (pure math, zero RNG)
// ============================================================================

static ATTN_SIGMOID_GATE_FN: OnceLock<Result<CompiledFn, String>> = OnceLock::new();

fn get_attn_sigmoid_gate_fn() -> Result<&'static CompiledFn, MlxError> {
    let entry = ATTN_SIGMOID_GATE_FN.get_or_init(|| {
        CompiledFn::compile_shapeless(|inputs| {
            let gated = inputs[0].mul(&ops::sigmoid(&inputs[1])?)?;
            Ok(vec![gated])
        })
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Fused `attn_out * sigmoid(gate)` compiled via `CompiledFn::compile_shapeless`.
pub(crate) fn compiled_attn_sigmoid_gate(
    attn_out: &MlxArray,
    gate: &MlxArray,
) -> Result<MlxArray, MlxError> {
    let gate_same = if gate.dtype() == attn_out.dtype() {
        gate.clone()
    } else {
        gate.astype(attn_out.dtype())?
    };
    get_attn_sigmoid_gate_fn()?.call_one(&[attn_out, &gate_same])
}

static LAYER_SCALE_ADD_FN: OnceLock<Result<CompiledFn, String>> = OnceLock::new();

fn get_layer_scale_add_fn() -> Result<&'static CompiledFn, MlxError> {
    let entry = LAYER_SCALE_ADD_FN.get_or_init(|| {
        CompiledFn::compile_shapeless(|inputs| {
            let scaled = inputs[1].mul(&inputs[2])?;
            let out = inputs[0].add(&scaled)?;
            Ok(vec![out])
        })
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Fused `x + y * gamma` compiled via `CompiledFn::compile_shapeless`
/// (used in Fish S1 DAC `ConvNeXtBlock` and `DacTransformerBlock`).
pub(crate) fn compiled_layer_scale_add(
    x: &MlxArray,
    y: &MlxArray,
    gamma: &MlxArray,
) -> Result<MlxArray, MlxError> {
    let dtype = x.dtype();
    let y_same = if y.dtype() == dtype {
        y.clone()
    } else {
        y.astype(dtype)?
    };
    let g_same = if gamma.dtype() == dtype {
        gamma.clone()
    } else {
        gamma.astype(dtype)?
    };
    get_layer_scale_add_fn()?.call_one(&[x, &y_same, &g_same])
}

const DAC_ROPE_METAL_SOURCE: &str = r#"
    uint idx = thread_position_in_grid.x;
    uint total_pairs = uint(B) * uint(SEQ) * uint(H) * uint(HALF);
    if (idx >= total_pairs) return;
    uint p = idx % uint(HALF);
    uint bth = idx / uint(HALF);
    uint t = (bth / uint(H)) % uint(SEQ);
    size_t x_off = size_t(idx) * 2u;
    size_t f_off = size_t(t) * size_t(HALF) + size_t(p);
    float x0 = float(x[x_off]);
    float x1 = float(x[x_off + 1u]);
    float c = f_cos[f_off];
    float s = f_sin[f_off];
    out[x_off] = T(x0 * c - x1 * s);
    out[x_off + 1u] = T(x1 * c + x0 * s);
"#;

static DAC_ROPE_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_dac_rope_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = DAC_ROPE_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_tts_dac_rope",
            &["x", "f_cos", "f_sin"],
            &["out"],
            DAC_ROPE_METAL_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

static ROPE_COMPLEX_FN: OnceLock<Result<CompiledFn, String>> = OnceLock::new();

fn get_rope_complex_fn() -> Result<&'static CompiledFn, MlxError> {
    let entry = ROPE_COMPLEX_FN.get_or_init(|| {
        CompiledFn::compile_shapeless(|inputs| {
            // Pure elementwise complex multiply: [x0, x1, f_cos, f_sin] -> [out0, out1]
            let out0 = inputs[0].mul(&inputs[2])?.sub(&inputs[1].mul(&inputs[3])?)?;
            let out1 = inputs[1].mul(&inputs[2])?.add(&inputs[0].mul(&inputs[3])?)?;
            Ok(vec![out0, out1])
        })
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Fused single-kernel paired-complex RoPE application for Fish S1 DAC attention.
///
/// Expects `x: [B, T, H, D]`, `f_cos: [T, D/2]` (Float32), `f_sin: [T, D/2]` (Float32).
/// Preserves exact checkpoint `freqs_cis` values (including BF16-rounded tables) in 1 Metal launch.
pub(crate) fn compiled_apply_rotary_emb(
    x: &MlxArray,
    f_cos: &MlxArray,
    f_sin: &MlxArray,
) -> Result<MlxArray, MlxError> {
    let orig_dtype = x.dtype();
    let shape = x.shape();
    let (b, t, h, d) = (shape[0], shape[1], shape[2], shape[3]);
    let half = d / 2;
    let total_pairs = (b as usize) * (t as usize) * (h as usize) * (half as usize);
    if total_pairs == 0 {
        return Ok(x.clone());
    }

    if metal_is_available()
        && matches!(orig_dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
        && total_pairs <= i32::MAX as usize
    {
        let cos_2d = f_cos.reshape(&[t, half])?;
        let sin_2d = f_sin.reshape(&[t, half])?;
        let kernel = get_dac_rope_kernel()?;
        let n_i32 = total_pairs as i32;
        let tg = n_i32.clamp(1, 256);
        let grid_x = ((n_i32 + tg - 1) / tg) * tg;
        let mut outs = kernel.apply(
            &[x, &cos_2d, &sin_2d],
            &[&shape],
            &[orig_dtype],
            (grid_x, 1, 1),
            (tg, 1, 1),
            &[
                ("T", TemplateArg::Dtype(orig_dtype)),
                ("B", TemplateArg::Int(b)),
                ("SEQ", TemplateArg::Int(t)),
                ("H", TemplateArg::Int(h)),
                ("HALF", TemplateArg::Int(half)),
            ],
            None,
            false,
        )?;
        return Ok(outs.pop().unwrap());
    }

    // Fallback: shapeless-compiled elementwise complex multiply
    let x_f32 = if orig_dtype == Dtype::Float32 {
        x.clone()
    } else {
        x.astype(Dtype::Float32)?
    };
    let x_pairs = x_f32.reshape(&[b, t, h, half, 2])?;
    let x0 = x_pairs.slice_axis(-1, 0, 1)?.squeeze_axis(-1)?;
    let x1 = x_pairs.slice_axis(-1, 1, 2)?.squeeze_axis(-1)?;
    let cos4 = f_cos.reshape(&[1, t, 1, half])?;
    let sin4 = f_sin.reshape(&[1, t, 1, half])?;
    let mut outs = get_rope_complex_fn()?.call(&[&x0, &x1, &cos4, &sin4])?;
    let out1 = outs.pop().unwrap();
    let out0 = outs.pop().unwrap();
    let stacked = ops::stack(&[&out0, &out1], -1)?.reshape(&[b, t, h, d])?;
    if orig_dtype == Dtype::Float32 {
        Ok(stacked)
    } else {
        stacked.astype(orig_dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rumlx_mlx::nn::RmsNormConfig;

    fn init_mlx() {
        static INIT: OnceLock<()> = OnceLock::new();
        INIT.get_or_init(|| {
            rumlx_mlx::init_embedded_mlx_runtime(None, None).expect("init embedded mlx");
        });
    }

    fn max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
        let va = a.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
        let vb = b.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
        assert_eq!(va.len(), vb.len());
        va.iter()
            .zip(vb.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn test_fused_residual_rmsnorm_preshifted_preserves_bf16_f32_weight_precision() {
        init_mlx();

        let dim = 256i32;
        let x = ops::random_normal(&[2, 5, dim], Dtype::BFloat16, 0.0, 0.8, None).unwrap();
        let r = ops::random_normal(&[2, 5, dim], Dtype::BFloat16, 0.0, 0.8, None).unwrap();
        // Fine perturbations around 1.0 (below BF16's 1/128 = 0.0078125 ULP at 1.0)
        let w_vals: Vec<f32> = (0..dim)
            .map(|i| 1.0 + 0.003 * ((i as f32) * 0.23).sin())
            .collect();
        let w = MlxArray::from_slice_f32(&w_vals, &[dim]).unwrap();
        let norm = RmsNorm::from_weight(w, RmsNormConfig::fish_drama3_f32(1e-6)).unwrap();

        let h_ref = x.add(&r).unwrap();
        let y_ref = norm.forward(&h_ref).unwrap();
        let (y_fused, h_fused) = fused_residual_rmsnorm_preshifted(&x, &r, &norm).unwrap();

        assert_eq!(h_fused.dtype(), Dtype::BFloat16);
        assert_eq!(y_fused.dtype(), Dtype::BFloat16);
        assert_eq!(
            max_abs_diff(&h_ref, &h_fused),
            0.0,
            "BF16 residual output must be bit-identical"
        );
        let diff_bf16 = max_abs_diff(&y_ref, &y_fused);
        assert!(
            diff_bf16 <= 1e-2,
            "BF16 pre-shifted F32-weight fused_residual_rmsnorm drifted: max_diff={diff_bf16}"
        );

        // Also check Float32 path (delegating directly to `rumlx_mlx::kernels::fused_residual_rmsnorm`)
        let xf = x.astype(Dtype::Float32).unwrap();
        let rf = r.astype(Dtype::Float32).unwrap();
        let hf_ref = xf.add(&rf).unwrap();
        let yf_ref = norm.forward(&hf_ref).unwrap();
        let (yf_fused, hf_fused) = fused_residual_rmsnorm_preshifted(&xf, &rf, &norm).unwrap();
        assert!(max_abs_diff(&hf_ref, &hf_fused) < 1e-5);
        assert!(max_abs_diff(&yf_ref, &yf_fused) < 1e-5);
    }

    #[test]
    fn test_compiled_attn_gate_and_layer_scale_add_shapeless_parity() {
        init_mlx();

        // Call with two distinct sequence lengths to prove shapeless polymorphism
        for seq_len in [1i32, 7] {
            let a = ops::random_normal(&[1, seq_len, 64], Dtype::Float32, 0.0, 1.0, None).unwrap();
            let g = ops::random_normal(&[1, seq_len, 64], Dtype::Float32, 0.0, 1.0, None).unwrap();
            let ref_gate = a.mul(&ops::sigmoid(&g).unwrap()).unwrap();
            let got_gate = compiled_attn_sigmoid_gate(&a, &g).unwrap();
            assert!(max_abs_diff(&ref_gate, &got_gate) < 1e-5);

            let gamma = ops::random_normal(&[64], Dtype::Float32, 0.5, 0.2, None).unwrap();
            let ref_ls = a.add(&g.mul(&gamma).unwrap()).unwrap();
            let got_ls = compiled_layer_scale_add(&a, &g, &gamma).unwrap();
            assert!(max_abs_diff(&ref_ls, &got_ls) < 1e-5);
        }
    }
}
