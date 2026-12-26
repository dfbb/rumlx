//! Tier 1 fused Metal kernels for `Topaz-StarLightPrecise` (SLP26):
//! - `T1-4` NaDiT-3B (6 kernels):
//!   1. [`fused_rmsnorm_ada_2560_bf16`]
//!   2. [`fused_res_gate_rmsnorm_ada_2560_bf16`]
//!   3. [`fused_swiglu_gu_bf16`]
//!   4. [`fused_res_gate_bf16`]
//!   5. [`fused_qkv_qknorm_rope_pack_joint_sdpa_bf16`]
//!   6. [`unpack_sdpa_all_vid_bf16`]
//! - `T1-5` native `NDHWC` 3D Causal VAE (3 kernels):
//!   7. [`ndhwc_groupnorm_silu_causal_pad_bf16`]
//!   8. [`ndhwc_upsample3d_shuffle_bf16`]
//!   9. [`ndhwc_to_rgb24_finite_bf16`]
//!
//! All MSL kernels use `int64_t` indexing, write 100% of every allocated output buffer
//! (MLX `MetalKernel::apply` allocates uninitialized output buffers), and cache their
//! compiled [`MetalKernel`] handles in [`OnceLock`] with runtime dimensions passed via
//! tiny `Int64` parameter buffers so zero shader recompilation occurs per call.

use std::sync::OnceLock;

use rumlx_mlx::{Dtype, MetalKernel, MlxArray, MlxError, fast, metal_is_available, ops};

const NADIT_DIM: i32 = 2560;
const NADIT_HEADS: i32 = 20;
const NADIT_HEAD_DIM: i32 = 128;
const NADIT_QKV_DIM: i32 = 7680;
const NADIT_MLP_HIDDEN: i32 = 6912;
const NADIT_MLP_GU_DIM: i32 = 13824;
const NADIT_RMS_NORM_EPS: f32 = 1e-5;

#[inline]
fn ensure_bf16(x: &MlxArray) -> Result<MlxArray, MlxError> {
    if x.dtype() == Dtype::BFloat16 {
        Ok(x.clone())
    } else {
        x.astype(Dtype::BFloat16)
    }
}

#[inline]
fn ensure_f32(x: &MlxArray) -> Result<MlxArray, MlxError> {
    if x.dtype() == Dtype::Float32 {
        Ok(x.clone())
    } else {
        x.astype(Dtype::Float32)
    }
}

#[inline]
fn ensure_i32(x: &MlxArray) -> Result<MlxArray, MlxError> {
    if x.dtype() == Dtype::Int32 {
        Ok(x.clone())
    } else {
        x.astype(Dtype::Int32)
    }
}

#[inline]
fn ensure_1d_bf16(x: &MlxArray, expected_len: i32, name: &str) -> Result<MlxArray, MlxError> {
    let flat = x.flatten(0, -1)?;
    if flat.dim(0) != expected_len {
        return Err(MlxError::ShapeMismatch(format!(
            "{name} expected {expected_len} elements, got shape {:?}",
            x.shape()
        )));
    }
    ensure_bf16(&flat)
}

// ============================================================================
// 1. fused_rmsnorm_ada_2560_bf16
// ============================================================================

const FUSED_RMSNORM_ADA_2560_SRC: &str = r#"
    int64_t row = int64_t(threadgroup_position_in_grid.x);
    int64_t tid = int64_t(thread_position_in_threadgroup.x);
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr int64_t D = 2560;
    constexpr int N_READS = 4;
    constexpr uint SIMD_SIZE = 32;

    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[SIMD_SIZE];

    int64_t base = row * D + tid * N_READS;
    int64_t col0 = tid * N_READS;
    float vals[N_READS];
    float acc = 0.0f;
    for (int i = 0; i < N_READS; ++i) {
        float v = float(x[base + i]);
        vals[i] = v;
        acc += v * v;
    }

    acc = simd_sum(acc);
    if (sg == 0) {
        local_sums[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0) {
        local_sums[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float total = simd_sum(local_sums[lane]);
        if (lane == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(total / float(D) + 1e-5f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = local_inv_mean[0];
    for (int i = 0; i < N_READS; ++i) {
        int64_t col = col0 + i;
        bfloat16_t n_q = bfloat16_t(vals[i] * inv_rms);
        bfloat16_t p_q = bfloat16_t(float(n_q) * float(scale[col]));
        out[base + i] = bfloat16_t(float(p_q) + float(shift[col]));
    }
"#;

static RMSNORM_ADA_2560_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_rmsnorm_ada_2560_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = RMSNORM_ADA_2560_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "slp26_fused_rmsnorm_ada_2560_bf16",
            &["x", "scale", "shift"],
            &["out"],
            FUSED_RMSNORM_ADA_2560_SRC,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Fused RMSNorm (`eps = 1e-5`, FP32 variance) + AdaLN affine (`norm * scale + shift`)
/// for NaDiT-3B `dim = 2560` BF16 activations.
///
/// - `x`: `[N, 2560]` BF16
/// - `scale`, `shift`: `[2560]` BF16
/// - Returns `[N, 2560]` BF16.
pub fn fused_rmsnorm_ada_2560_bf16(
    x: &MlxArray,
    scale: &MlxArray,
    shift: &MlxArray,
) -> Result<MlxArray, MlxError> {
    let shape = x.shape();
    if shape.len() != 2 || shape[1] != NADIT_DIM {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_rmsnorm_ada_2560_bf16 expects x [N, {NADIT_DIM}], got {shape:?}"
        )));
    }
    let x_bf16 = ensure_bf16(x)?;
    let scale_bf16 = ensure_1d_bf16(scale, NADIT_DIM, "scale")?;
    let shift_bf16 = ensure_1d_bf16(shift, NADIT_DIM, "shift")?;

    let n = shape[0];
    if n == 0 {
        return Ok(x_bf16);
    }

    if metal_is_available() && (n as i64) * 640 <= i32::MAX as i64 {
        let kernel = get_rmsnorm_ada_2560_kernel()?;
        let mut outs = kernel.apply(
            &[&x_bf16, &scale_bf16, &shift_bf16],
            &[&[n, NADIT_DIM]],
            &[Dtype::BFloat16],
            (n * 640, 1, 1),
            (640, 1, 1),
            &[],
            None,
            false,
        )?;
        Ok(outs.pop().unwrap())
    } else {
        let normed = fast::rms_norm(&x_bf16, None, NADIT_RMS_NORM_EPS)?;
        normed.mul(&scale_bf16)?.add(&shift_bf16)
    }
}

// ============================================================================
// 2. fused_res_gate_rmsnorm_ada_2560_bf16
// ============================================================================

const FUSED_RES_GATE_RMSNORM_ADA_2560_SRC: &str = r#"
    int64_t row = int64_t(threadgroup_position_in_grid.x);
    int64_t tid = int64_t(thread_position_in_threadgroup.x);
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr int64_t D = 2560;
    constexpr int N_READS = 4;
    constexpr uint SIMD_SIZE = 32;

    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[SIMD_SIZE];

    int64_t base = row * D + tid * N_READS;
    int64_t col0 = tid * N_READS;
    float yv_vals[N_READS];
    float acc = 0.0f;
    for (int i = 0; i < N_READS; ++i) {
        int64_t col = col0 + i;
        bfloat16_t prod = bfloat16_t(float(attn_gate[col]) * float(yv_proj[base + i]));
        bfloat16_t yv_q = bfloat16_t(float(vid[base + i]) + float(prod));
        yv_out[base + i] = yv_q;
        float yv_f = float(yv_q);
        yv_vals[i] = yv_f;
        acc += yv_f * yv_f;
    }

    acc = simd_sum(acc);
    if (sg == 0) {
        local_sums[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0) {
        local_sums[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float total = simd_sum(local_sums[lane]);
        if (lane == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(total / float(D) + 1e-5f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = local_inv_mean[0];
    for (int i = 0; i < N_READS; ++i) {
        int64_t col = col0 + i;
        bfloat16_t n_q = bfloat16_t(yv_vals[i] * inv_rms);
        bfloat16_t p_q = bfloat16_t(float(n_q) * float(mlp_scale[col]));
        hv2_out[base + i] = bfloat16_t(float(p_q) + float(mlp_shift[col]));
    }
"#;

static RES_GATE_RMSNORM_ADA_2560_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_res_gate_rmsnorm_ada_2560_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = RES_GATE_RMSNORM_ADA_2560_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "slp26_fused_res_gate_rmsnorm_ada_2560_bf16",
            &["vid", "yv_proj", "attn_gate", "mlp_scale", "mlp_shift"],
            &["yv_out", "hv2_out"],
            FUSED_RES_GATE_RMSNORM_ADA_2560_SRC,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Fused gated residual + RMSNorm (`eps = 1e-5`, FP32 variance) + AdaLN affine in one pass:
/// `yv = vid + attn_gate * yv_proj`, `hv2 = rms_norm(yv) * mlp_scale + mlp_shift`.
///
/// Returns `(yv, hv2)`, both `[N, 2560]` BF16.
pub fn fused_res_gate_rmsnorm_ada_2560_bf16(
    vid: &MlxArray,
    yv_proj: &MlxArray,
    attn_gate: &MlxArray,
    mlp_scale: &MlxArray,
    mlp_shift: &MlxArray,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let shape = vid.shape();
    if shape.len() != 2 || shape[1] != NADIT_DIM || yv_proj.shape() != shape {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_res_gate_rmsnorm_ada_2560_bf16 expects vid & yv_proj [N, {NADIT_DIM}], got {:?} and {:?}",
            shape,
            yv_proj.shape()
        )));
    }
    let vid_bf16 = ensure_bf16(vid)?;
    let proj_bf16 = ensure_bf16(yv_proj)?;
    let gate_bf16 = ensure_1d_bf16(attn_gate, NADIT_DIM, "attn_gate")?;
    let scale_bf16 = ensure_1d_bf16(mlp_scale, NADIT_DIM, "mlp_scale")?;
    let shift_bf16 = ensure_1d_bf16(mlp_shift, NADIT_DIM, "mlp_shift")?;

    let n = shape[0];
    if n == 0 {
        return Ok((vid_bf16.clone(), vid_bf16));
    }

    if metal_is_available() && (n as i64) * 640 <= i32::MAX as i64 {
        let kernel = get_res_gate_rmsnorm_ada_2560_kernel()?;
        let out_shape = [n, NADIT_DIM];
        let outs = kernel.apply(
            &[&vid_bf16, &proj_bf16, &gate_bf16, &scale_bf16, &shift_bf16],
            &[&out_shape, &out_shape],
            &[Dtype::BFloat16, Dtype::BFloat16],
            (n * 640, 1, 1),
            (640, 1, 1),
            &[],
            None,
            false,
        )?;
        let mut iter = outs.into_iter();
        let yv = iter.next().unwrap();
        let hv2 = iter.next().unwrap();
        Ok((yv, hv2))
    } else {
        let yv = vid_bf16.add(&gate_bf16.mul(&proj_bf16)?)?;
        let normed = fast::rms_norm(&yv, None, NADIT_RMS_NORM_EPS)?;
        let hv2 = normed.mul(&scale_bf16)?.add(&shift_bf16)?;
        Ok((yv, hv2))
    }
}

// ============================================================================
// 3. fused_swiglu_gu_bf16
// ============================================================================

const FUSED_SWIGLU_GU_SRC: &str = r#"
    int64_t col = int64_t(thread_position_in_grid.x);
    int64_t row = int64_t(thread_position_in_grid.y);
    int64_t n_rows = params[0];
    constexpr int64_t H = 6912;
    if (col >= H || row >= n_rows) return;

    int64_t in_base = row * (2 * H);
    bfloat16_t g = gu[in_base + col];
    bfloat16_t u = gu[in_base + H + col];
    bfloat16_t y = bfloat16_t(1) / (bfloat16_t(1) + metal::precise::exp(metal::abs(g)));
    bfloat16_t sig = (g < bfloat16_t(0)) ? y : (bfloat16_t(1) - y);
    bfloat16_t silu_g = bfloat16_t(float(g) * float(sig));
    out[row * H + col] = bfloat16_t(float(silu_g) * float(u));
"#;

static SWIGLU_GU_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_swiglu_gu_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = SWIGLU_GU_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "slp26_fused_swiglu_gu_bf16",
            &["gu", "params"],
            &["out"],
            FUSED_SWIGLU_GU_SRC,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Fused SwiGLU on a concatenated `[gate | up]` tensor `gu: [N, 13824]` BF16 -> `[N, 6912]` BF16
/// (`silu(gate) * up` evaluated in FP32 and cast to BF16).
pub fn fused_swiglu_gu_bf16(gu: &MlxArray) -> Result<MlxArray, MlxError> {
    let shape = gu.shape();
    if shape.len() != 2 || shape[1] != NADIT_MLP_GU_DIM {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_swiglu_gu_bf16 expects gu [N, {NADIT_MLP_GU_DIM}], got {shape:?}"
        )));
    }
    let gu_bf16 = ensure_bf16(gu)?;
    let n = shape[0];
    if n == 0 {
        return MlxArray::zeros(&[0, NADIT_MLP_HIDDEN], Dtype::BFloat16);
    }

    if metal_is_available() {
        let kernel = get_swiglu_gu_kernel()?;
        let params = MlxArray::from_slice_i64(&[n as i64], &[1])?;
        let mut outs = kernel.apply(
            &[&gu_bf16, &params],
            &[&[n, NADIT_MLP_HIDDEN]],
            &[Dtype::BFloat16],
            (NADIT_MLP_HIDDEN, n, 1),
            (256, 1, 1),
            &[],
            None,
            false,
        )?;
        Ok(outs.pop().unwrap())
    } else {
        let mut parts = ops::split(&gu_bf16, 2, -1)?;
        let up = parts.pop().unwrap();
        let gate = parts.pop().unwrap();
        ops::silu(&gate)?.mul(&up)
    }
}

// ============================================================================
// 4. fused_res_gate_bf16
// ============================================================================

const FUSED_RES_GATE_SRC: &str = r#"
    int64_t col = int64_t(thread_position_in_grid.x);
    int64_t row = int64_t(thread_position_in_grid.y);
    int64_t n_rows = params[0];
    constexpr int64_t D = 2560;
    if (col >= D || row >= n_rows) return;

    int64_t idx = row * D + col;
    bfloat16_t prod = bfloat16_t(float(mlp_gate[col]) * float(mlp_v[idx]));
    out[idx] = bfloat16_t(float(yv[idx]) + float(prod));
"#;

static RES_GATE_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_res_gate_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = RES_GATE_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "slp26_fused_res_gate_bf16",
            &["yv", "mlp_v", "mlp_gate", "params"],
            &["out"],
            FUSED_RES_GATE_SRC,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Fused gated residual addition `yv + mlp_gate * mlp_v` -> `[N, 2560]` BF16.
pub fn fused_res_gate_bf16(
    yv: &MlxArray,
    mlp_v: &MlxArray,
    mlp_gate: &MlxArray,
) -> Result<MlxArray, MlxError> {
    let shape = yv.shape();
    if shape.len() != 2 || shape[1] != NADIT_DIM || mlp_v.shape() != shape {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_res_gate_bf16 expects yv & mlp_v [N, {NADIT_DIM}], got {:?} and {:?}",
            shape,
            mlp_v.shape()
        )));
    }
    let yv_bf16 = ensure_bf16(yv)?;
    let mlp_bf16 = ensure_bf16(mlp_v)?;
    let gate_bf16 = ensure_1d_bf16(mlp_gate, NADIT_DIM, "mlp_gate")?;
    let n = shape[0];
    if n == 0 {
        return Ok(yv_bf16);
    }

    if metal_is_available() {
        let kernel = get_res_gate_kernel()?;
        let params = MlxArray::from_slice_i64(&[n as i64], &[1])?;
        let mut outs = kernel.apply(
            &[&yv_bf16, &mlp_bf16, &gate_bf16, &params],
            &[&[n, NADIT_DIM]],
            &[Dtype::BFloat16],
            (NADIT_DIM, n, 1),
            (256, 1, 1),
            &[],
            None,
            false,
        )?;
        Ok(outs.pop().unwrap())
    } else {
        yv_bf16.add(&gate_bf16.mul(&mlp_bf16)?)
    }
}

// ============================================================================
// 5. fused_qkv_qknorm_rope_pack_joint_sdpa_bf16
// ============================================================================

const FUSED_QKV_QKNORM_ROPE_PACK_SRC: &str = r#"
    int64_t tid = int64_t(thread_position_in_threadgroup.x);
    int64_t seq = int64_t(threadgroup_position_in_grid.y);
    int64_t bh  = int64_t(threadgroup_position_in_grid.z);

    int64_t b_win = params[0];
    int64_t n_tok = params[1];
    int64_t n_txt = params[2];
    int64_t total_seq = n_tok + n_txt;

    if (tid >= 32 || seq >= total_seq || bh >= b_win * 20) return;

    int64_t b = bh / 20;
    int64_t h = bh - b * 20;
    int64_t out_base = (bh * total_seq + seq) * 128;
    int64_t d0 = tid * 4;

    if (seq < n_tok) {
        int64_t tok = int64_t(bucket_indices[b * n_tok + seq]);
        int64_t tok_base = tok * 7680;
        int64_t h_off = h * 128;
        int64_t q_base = tok_base + h_off + d0;
        int64_t k_base = tok_base + 2560 + h_off + d0;
        int64_t v_base = tok_base + 5120 + h_off + d0;

        float qv[4];
        float kv[4];
        float q_acc = 0.0f;
        float k_acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
            qv[i] = float(qkv_v[q_base + i]);
            kv[i] = float(qkv_v[k_base + i]);
            q_acc += qv[i] * qv[i];
            k_acc += kv[i] * kv[i];
        }

        float q_sq = simd_sum(q_acc);
        float k_sq = simd_sum(k_acc);
        float q_inv_rms = metal::precise::rsqrt(q_sq / 128.0f + 1e-5f);
        float k_inv_rms = metal::precise::rsqrt(k_sq / 128.0f + 1e-5f);

        bfloat16_t qn[4];
        bfloat16_t kn[4];
        for (int i = 0; i < 4; ++i) {
            bfloat16_t q_norm = bfloat16_t(qv[i] * q_inv_rms);
            bfloat16_t k_norm = bfloat16_t(kv[i] * k_inv_rms);
            qn[i] = bfloat16_t(float(norm_q[d0 + i]) * float(q_norm));
            kn[i] = bfloat16_t(float(norm_k[d0 + i]) * float(k_norm));
        }

        for (int p = 0; p < 2; ++p) {
            int64_t pair_idx = tid * 2 + p;
            int i0 = p * 2;
            int i1 = i0 + 1;
            int64_t rope_idx = tok * 64 + pair_idx;
            if (pair_idx < 63) {
                bfloat16_t c = bfloat16_t(cos_h[rope_idx]);
                bfloat16_t s = bfloat16_t(sin_h[rope_idx]);
                bfloat16_t q_ac = bfloat16_t(float(qn[i0]) * float(c));
                bfloat16_t q_bs = bfloat16_t(float(qn[i1]) * float(s));
                bfloat16_t q_bc = bfloat16_t(float(qn[i1]) * float(c));
                bfloat16_t q_as = bfloat16_t(float(qn[i0]) * float(s));
                q_pack[out_base + d0 + i0] = bfloat16_t(float(q_ac) - float(q_bs));
                q_pack[out_base + d0 + i1] = bfloat16_t(float(q_bc) + float(q_as));

                bfloat16_t k_ac = bfloat16_t(float(kn[i0]) * float(c));
                bfloat16_t k_bs = bfloat16_t(float(kn[i1]) * float(s));
                bfloat16_t k_bc = bfloat16_t(float(kn[i1]) * float(c));
                bfloat16_t k_as = bfloat16_t(float(kn[i0]) * float(s));
                k_pack[out_base + d0 + i0] = bfloat16_t(float(k_ac) - float(k_bs));
                k_pack[out_base + d0 + i1] = bfloat16_t(float(k_bc) + float(k_as));
            } else {
                // Channels 126..128 pass through unchanged (matches apply_rope_half used=126).
                q_pack[out_base + d0 + i0] = qn[i0];
                q_pack[out_base + d0 + i1] = qn[i1];
                k_pack[out_base + d0 + i0] = kn[i0];
                k_pack[out_base + d0 + i1] = kn[i1];
            }
            v_pack[out_base + d0 + i0] = qkv_v[v_base + i0];
            v_pack[out_base + d0 + i1] = qkv_v[v_base + i1];
        }
    } else {
        int64_t t_idx = seq - n_tok;
        int64_t txt_base = (h * n_txt + t_idx) * 128 + d0;
        for (int i = 0; i < 4; ++i) {
            q_pack[out_base + d0 + i] = qt[txt_base + i];
            k_pack[out_base + d0 + i] = kt[txt_base + i];
            v_pack[out_base + d0 + i] = vt[txt_base + i];
        }
    }
"#;

static QKV_QKNORM_ROPE_PACK_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_qkv_qknorm_rope_pack_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = QKV_QKNORM_ROPE_PACK_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "slp26_fused_qkv_qknorm_rope_pack_joint_sdpa_bf16",
            &[
                "qkv_v",
                "norm_q",
                "norm_k",
                "cos_h",
                "sin_h",
                "qt",
                "kt",
                "vt",
                "bucket_indices",
                "params",
            ],
            &["q_pack", "k_pack", "v_pack"],
            FUSED_QKV_QKNORM_ROPE_PACK_SRC,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Fused video QKV split + QK RMSNorm (`eps = 1e-5`, FP32 variance) + 3D RoPE (FP32) +
/// window-bucket gather + joint text append in a single Metal kernel launch.
///
/// - `qkv_v`: `[N_vid, 7680]` BF16
/// - `norm_q`, `norm_k`: `[128]` BF16
/// - `cos_h`, `sin_h`: `[N_vid, 64]` FP32 (trailing pair 63 padded with `1.0 / 0.0`)
/// - `qt`, `kt`, `vt`: `[20, N_txt, 128]` BF16
/// - `bucket_indices`: `[B_win * n_tok]` INT32
/// - Returns `(q_pack, k_pack, v_pack)` each `[B_win, 20, n_tok + n_txt, 128]` BF16.
#[allow(clippy::too_many_arguments)]
pub fn fused_qkv_qknorm_rope_pack_joint_sdpa_bf16(
    qkv_v: &MlxArray,
    norm_q: &MlxArray,
    norm_k: &MlxArray,
    cos_h: &MlxArray,
    sin_h: &MlxArray,
    qt: &MlxArray,
    kt: &MlxArray,
    vt: &MlxArray,
    bucket_indices: &MlxArray,
    b_win: usize,
    n_tok: usize,
    n_txt: usize,
) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
    let qkv_shape = qkv_v.shape();
    if qkv_shape.len() != 2 || qkv_shape[1] != NADIT_QKV_DIM {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_qkv_qknorm_rope_pack_joint_sdpa_bf16 expects qkv_v [N_vid, {NADIT_QKV_DIM}], got {qkv_shape:?}"
        )));
    }
    let n_vid = qkv_shape[0];

    let expected_txt = [NADIT_HEADS, n_txt as i32, NADIT_HEAD_DIM];
    if qt.shape() != expected_txt || kt.shape() != expected_txt || vt.shape() != expected_txt {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_qkv_qknorm_rope_pack_joint_sdpa_bf16 expects qt/kt/vt {expected_txt:?}, got {:?}/{:?}/{:?}",
            qt.shape(),
            kt.shape(),
            vt.shape()
        )));
    }

    let cos_2d = match cos_h.shape().as_slice() {
        [nv, 64] if *nv == n_vid => ensure_f32(cos_h)?,
        [1, nv, 64] if *nv == n_vid => ensure_f32(&cos_h.reshape(&[n_vid, 64])?)?,
        other => {
            return Err(MlxError::ShapeMismatch(format!(
                "fused_qkv_qknorm_rope_pack_joint_sdpa_bf16 expects cos_h [{n_vid}, 64], got {other:?}"
            )));
        }
    };
    let sin_2d = match sin_h.shape().as_slice() {
        [nv, 64] if *nv == n_vid => ensure_f32(sin_h)?,
        [1, nv, 64] if *nv == n_vid => ensure_f32(&sin_h.reshape(&[n_vid, 64])?)?,
        other => {
            return Err(MlxError::ShapeMismatch(format!(
                "fused_qkv_qknorm_rope_pack_joint_sdpa_bf16 expects sin_h [{n_vid}, 64], got {other:?}"
            )));
        }
    };

    let idx_flat = ensure_i32(&bucket_indices.flatten(0, -1)?)?;
    let expected_idx = b_win
        .checked_mul(n_tok)
        .ok_or_else(|| MlxError::InvalidArg("b_win * n_tok overflow".into()))?;
    if idx_flat.size() != expected_idx {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_qkv_qknorm_rope_pack_joint_sdpa_bf16 expects bucket_indices len {expected_idx}, got {}",
            idx_flat.size()
        )));
    }

    let qkv_bf16 = ensure_bf16(qkv_v)?;
    let nq_bf16 = ensure_1d_bf16(norm_q, NADIT_HEAD_DIM, "norm_q")?;
    let nk_bf16 = ensure_1d_bf16(norm_k, NADIT_HEAD_DIM, "norm_k")?;
    let qt_bf16 = ensure_bf16(qt)?;
    let kt_bf16 = ensure_bf16(kt)?;
    let vt_bf16 = ensure_bf16(vt)?;

    let total_seq = n_tok + n_txt;
    let out_shape = [b_win as i32, NADIT_HEADS, total_seq as i32, NADIT_HEAD_DIM];
    if b_win == 0 || total_seq == 0 {
        let z = MlxArray::zeros(&out_shape, Dtype::BFloat16)?;
        return Ok((z.clone(), z.clone(), z));
    }

    if metal_is_available() {
        let kernel = get_qkv_qknorm_rope_pack_kernel()?;
        let params = MlxArray::from_slice_i64(&[b_win as i64, n_tok as i64, n_txt as i64], &[3])?;
        let outs = kernel.apply(
            &[
                &qkv_bf16, &nq_bf16, &nk_bf16, &cos_2d, &sin_2d, &qt_bf16, &kt_bf16, &vt_bf16,
                &idx_flat, &params,
            ],
            &[&out_shape, &out_shape, &out_shape],
            &[Dtype::BFloat16, Dtype::BFloat16, Dtype::BFloat16],
            (32, total_seq as i32, (b_win as i32) * NADIT_HEADS),
            (32, 1, 1),
            &[],
            None,
            false,
        )?;
        let mut iter = outs.into_iter();
        let q_pack = iter.next().unwrap();
        let k_pack = iter.next().unwrap();
        let v_pack = iter.next().unwrap();
        Ok((q_pack, k_pack, v_pack))
    } else {
        // Eager fallback when Metal is unavailable.
        let mut parts = ops::split(&qkv_bf16, 3, -1)?;
        let vv = parts
            .pop()
            .unwrap()
            .reshape(&[n_vid, NADIT_HEADS, NADIT_HEAD_DIM])?
            .swapaxes(0, 1)?;
        let kv = parts
            .pop()
            .unwrap()
            .reshape(&[n_vid, NADIT_HEADS, NADIT_HEAD_DIM])?
            .swapaxes(0, 1)?;
        let qv = parts
            .pop()
            .unwrap()
            .reshape(&[n_vid, NADIT_HEADS, NADIT_HEAD_DIM])?
            .swapaxes(0, 1)?;

        let qv_n = fast::rms_norm(&qv, Some(&nq_bf16), NADIT_RMS_NORM_EPS)?;
        let kv_n = fast::rms_norm(&kv, Some(&nk_bf16), NADIT_RMS_NORM_EPS)?;
        let cos_bf16 = cos_2d.astype(Dtype::BFloat16)?.slice_axis(1, 0, 63)?;
        let sin_bf16 = sin_2d.astype(Dtype::BFloat16)?.slice_axis(1, 0, 63)?;

        let apply_rope_63 = |x: &MlxArray| -> Result<MlxArray, MlxError> {
            let x_rot = ops::slice_axis(x, -1, 0, 126)?;
            let x_pass = ops::slice_axis(x, -1, 126, 128)?;
            let pairs = x_rot.reshape(&[NADIT_HEADS, n_vid, 63, 2])?;
            let mut ab = ops::split(&pairs, 2, -1)?;
            let b = ab.pop().unwrap().squeeze_axis(-1)?;
            let a = ab.pop().unwrap().squeeze_axis(-1)?;
            let c = cos_bf16.expand_dims(0)?;
            let s = sin_bf16.expand_dims(0)?;
            let ye = a.mul(&c)?.sub(&b.mul(&s)?)?;
            let yo = b.mul(&c)?.add(&a.mul(&s)?)?;
            let y_rot = ops::stack(&[&ye, &yo], -1)?.reshape(&[NADIT_HEADS, n_vid, 126])?;
            ops::concatenate(&[&y_rot, &x_pass], -1)
        };

        let qv_r = apply_rope_63(&qv_n)?;
        let kv_r = apply_rope_63(&kv_n)?;

        let mut q_wins = Vec::with_capacity(b_win);
        let mut k_wins = Vec::with_capacity(b_win);
        let mut v_wins = Vec::with_capacity(b_win);
        for b in 0..b_win {
            let start = (b * n_tok) as i32;
            let end = ((b + 1) * n_tok) as i32;
            let w_idx = idx_flat.slice_axis(0, start, end)?;
            let qw = ops::take_axis(&qv_r, &w_idx, 1)?;
            let kw = ops::take_axis(&kv_r, &w_idx, 1)?;
            let vw = ops::take_axis(&vv, &w_idx, 1)?;
            q_wins.push(ops::concatenate(&[&qw, &qt_bf16], 1)?);
            k_wins.push(ops::concatenate(&[&kw, &kt_bf16], 1)?);
            v_wins.push(ops::concatenate(&[&vw, &vt_bf16], 1)?);
        }
        let q_refs: Vec<&MlxArray> = q_wins.iter().collect();
        let k_refs: Vec<&MlxArray> = k_wins.iter().collect();
        let v_refs: Vec<&MlxArray> = v_wins.iter().collect();
        Ok((
            ops::stack(&q_refs, 0)?,
            ops::stack(&k_refs, 0)?,
            ops::stack(&v_refs, 0)?,
        ))
    }
}

// ============================================================================
// 6. unpack_sdpa_all_vid_bf16
// ============================================================================

const UNPACK_SDPA_ALL_VID_SRC: &str = r#"
    int64_t col = int64_t(thread_position_in_grid.x);
    int64_t tok = int64_t(thread_position_in_grid.y);
    int64_t n_vid = params[0];
    constexpr int64_t D = 2560;
    if (col >= D || tok >= n_vid) return;

    int64_t h = col >> 7;
    int64_t d = col & 127;
    int64_t src_pos = int64_t(inv_tok_perm[tok]);
    int64_t src_idx = (h * n_vid + src_pos) * 128 + d;
    out[tok * D + col] = packed_vid[src_idx];
"#;

static UNPACK_SDPA_ALL_VID_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_unpack_sdpa_all_vid_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = UNPACK_SDPA_ALL_VID_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "slp26_unpack_sdpa_all_vid_bf16",
            &["packed_vid", "inv_tok_perm", "params"],
            &["out"],
            UNPACK_SDPA_ALL_VID_SRC,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Unpacks window-concatenated video SDPA output `packed_vid: [20, N_vid, 128]` BF16
/// through `inv_tok_perm: [N_vid]` INT32 and transposes directly into `[N_vid, 2560]` BF16:
/// `out[tok, h * 128 + d] = packed_vid[h, inv_tok_perm[tok], d]`.
pub fn unpack_sdpa_all_vid_bf16(
    packed_vid: &MlxArray,
    inv_tok_perm: &MlxArray,
    n_vid: usize,
) -> Result<MlxArray, MlxError> {
    let expected_packed = [NADIT_HEADS, n_vid as i32, NADIT_HEAD_DIM];
    if packed_vid.shape() != expected_packed {
        return Err(MlxError::ShapeMismatch(format!(
            "unpack_sdpa_all_vid_bf16 expects packed_vid {expected_packed:?}, got {:?}",
            packed_vid.shape()
        )));
    }
    let perm_flat = ensure_i32(&inv_tok_perm.flatten(0, -1)?)?;
    if perm_flat.size() != n_vid {
        return Err(MlxError::ShapeMismatch(format!(
            "unpack_sdpa_all_vid_bf16 expects inv_tok_perm len {n_vid}, got {}",
            perm_flat.size()
        )));
    }
    let packed_bf16 = ensure_bf16(packed_vid)?;
    if n_vid == 0 {
        return MlxArray::zeros(&[0, NADIT_DIM], Dtype::BFloat16);
    }

    if metal_is_available() {
        let kernel = get_unpack_sdpa_all_vid_kernel()?;
        let params = MlxArray::from_slice_i64(&[n_vid as i64], &[1])?;
        let mut outs = kernel.apply(
            &[&packed_bf16, &perm_flat, &params],
            &[&[n_vid as i32, NADIT_DIM]],
            &[Dtype::BFloat16],
            (NADIT_DIM, n_vid as i32, 1),
            (256, 1, 1),
            &[],
            None,
            false,
        )?;
        Ok(outs.pop().unwrap())
    } else {
        ops::take_axis(&packed_bf16, &perm_flat, 1)?
            .swapaxes(0, 1)?
            .reshape(&[n_vid as i32, NADIT_DIM])
    }
}

// ============================================================================
// 7. ndhwc_groupnorm_silu_causal_pad_bf16
// ============================================================================

const NDHWC_GROUPNORM_SILU_SRC: &str = r#"
    int64_t tid = int64_t(thread_position_in_threadgroup.x);
    int64_t g   = int64_t(threadgroup_position_in_grid.y);
    int64_t bt  = int64_t(threadgroup_position_in_grid.z);
    uint lane   = thread_index_in_simdgroup;
    uint sg     = simdgroup_index_in_threadgroup;
    constexpr int64_t THREADS = 256;
    constexpr uint NSG = 8;

    int64_t HW = params[0];
    int64_t C  = params[1];
    int64_t CG = params[2];
    int64_t G  = params[3];
    int64_t BT = params[4];

    if (g >= G || bt >= BT) return;

    threadgroup float sg_mean[NSG];
    threadgroup float sg_var[NSG];

    int64_t group_elems = HW * CG;
    int64_t c_base = g * CG;
    int64_t frame_base = bt * HW * C + c_base;

    float local_sum = 0.0f;
    for (int64_t idx = tid; idx < group_elems; idx += THREADS) {
        int64_t p = idx / CG;
        int64_t lc = idx - p * CG;
        local_sum += float(x[frame_base + p * C + lc]);
    }
    float sm = simd_sum(local_sum);
    if (lane == 0) {
        sg_mean[sg] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sum = (lane < NSG) ? sg_mean[lane] : 0.0f;
    total_sum = simd_sum(total_sum);
    float mean = total_sum / float(group_elems);

    float local_sq = 0.0f;
    for (int64_t idx = tid; idx < group_elems; idx += THREADS) {
        int64_t p = idx / CG;
        int64_t lc = idx - p * CG;
        float diff = float(x[frame_base + p * C + lc]) - mean;
        local_sq += diff * diff;
    }
    float sv = simd_sum(local_sq);
    if (lane == 0) {
        sg_var[sg] = sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = (lane < NSG) ? sg_var[lane] : 0.0f;
    total_sq = simd_sum(total_sq);
    float inv_std = metal::precise::rsqrt(total_sq / float(group_elems) + eps_buf[0]);

    for (int64_t idx = tid; idx < group_elems; idx += THREADS) {
        int64_t p = idx / CG;
        int64_t lc = idx - p * CG;
        int64_t offset = frame_base + p * C + lc;
        int64_t c = c_base + lc;
        float v = (float(x[offset]) - mean) * inv_std * float(weight[c]) + float(bias[c]);
        float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(v)));
        float sig = (v < 0.0f) ? sy : (1.0f - sy);
        out[offset] = bfloat16_t(v * sig);
    }
"#;

static NDHWC_GROUPNORM_SILU_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_ndhwc_groupnorm_silu_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = NDHWC_GROUPNORM_SILU_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "slp26_ndhwc_groupnorm_silu_bf16",
            &["x", "weight", "bias", "eps_buf", "params"],
            &["out"],
            NDHWC_GROUPNORM_SILU_SRC,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Fused framewise `GroupNorm` (FP32 mean/variance) + `SiLU` natively in `NDHWC` `[B, T, H, W, C]`
/// BF16 layout for the 3D Causal VAE.
pub fn ndhwc_groupnorm_silu_causal_pad_bf16(
    x: &MlxArray,
    weight: &MlxArray,
    bias: &MlxArray,
    num_groups: usize,
    eps: f32,
) -> Result<MlxArray, MlxError> {
    let shape = x.shape();
    if shape.len() != 5 {
        return Err(MlxError::ShapeMismatch(format!(
            "ndhwc_groupnorm_silu_causal_pad_bf16 expects 5D NDHWC [B, T, H, W, C], got {shape:?}"
        )));
    }
    let (b, t, h, w, c) = (shape[0], shape[1], shape[2], shape[3], shape[4]);
    if b <= 0 || t <= 0 || h <= 0 || w <= 0 || c <= 0 {
        return Err(MlxError::InvalidArg(format!(
            "ndhwc_groupnorm_silu_causal_pad_bf16 requires positive dimensions, got {shape:?}"
        )));
    }
    if num_groups == 0 || (c as usize) % num_groups != 0 {
        return Err(MlxError::InvalidArg(format!(
            "ndhwc_groupnorm_silu_causal_pad_bf16 channels ({c}) must be divisible by num_groups ({num_groups})"
        )));
    }

    let x_bf16 = ensure_bf16(x)?;
    let w_bf16 = ensure_1d_bf16(weight, c, "weight")?;
    let b_bf16 = ensure_1d_bf16(bias, c, "bias")?;

    let bt = (b as i64) * (t as i64);
    let hw = (h as i64) * (w as i64);
    let cg = (c as i64) / (num_groups as i64);

    if metal_is_available() && bt <= i32::MAX as i64 && num_groups <= i32::MAX as usize {
        let kernel = get_ndhwc_groupnorm_silu_kernel()?;
        let eps_buf = MlxArray::from_slice_f32(&[eps], &[1])?;
        let params = MlxArray::from_slice_i64(&[hw, c as i64, cg, num_groups as i64, bt], &[5])?;
        let mut outs = kernel.apply(
            &[&x_bf16, &w_bf16, &b_bf16, &eps_buf, &params],
            &[&shape],
            &[Dtype::BFloat16],
            (256, num_groups as i32, bt as i32),
            (256, 1, 1),
            &[],
            None,
            false,
        )?;
        Ok(outs.pop().unwrap())
    } else {
        let x_f32 = x_bf16.astype(Dtype::Float32)?;
        let w_f32 = w_bf16.astype(Dtype::Float32)?;
        let b_f32 = b_bf16.astype(Dtype::Float32)?;
        let x_grp = x_f32.reshape(&[bt as i32, hw as i32, num_groups as i32, cg as i32])?;
        let mean = ops::mean_axes(&x_grp, &[1, 3], true)?;
        let diff = x_grp.sub(&mean)?;
        let var = ops::mean_axes(&diff.square()?, &[1, 3], true)?;
        let inv_std = var.add(&MlxArray::from_f32(eps))?.rsqrt()?;
        let normed = diff.mul(&inv_std)?.reshape(&shape)?;
        let affine = normed.mul(&w_f32)?.add(&b_f32)?;
        ops::silu(&affine)?.astype(Dtype::BFloat16)
    }
}

// ============================================================================
// 8. ndhwc_upsample3d_shuffle_bf16
// ============================================================================

const NDHWC_UPSAMPLE3D_SHUFFLE_SRC: &str = r#"
    int64_t ic  = int64_t(thread_position_in_grid.x);
    int64_t pix = int64_t(thread_position_in_grid.y);

    int64_t B       = params[0];
    int64_t T       = params[1];
    int64_t H       = params[2];
    int64_t W       = params[3];
    int64_t C       = params[4];
    int64_t Z       = params[5];
    int64_t T_out   = params[6];
    int64_t drop_f1 = params[7];

    int64_t H2 = H * 2;
    int64_t W2 = W * 2;
    int64_t total_pix = B * T_out * H2 * W2;
    if (ic >= C || pix >= total_pix) return;

    int64_t ow = pix % W2;
    int64_t tmp = pix / W2;
    int64_t oh = tmp % H2;
    tmp /= H2;
    int64_t ot = tmp % T_out;
    int64_t b = tmp / T_out;

    int64_t t_full = (drop_f1 != 0 && ot >= 1) ? (ot + 1) : ot;
    int64_t t_in = (Z == 2) ? (t_full >> 1) : t_full;
    int64_t iz = (Z == 2) ? (t_full & 1) : 0;
    int64_t h_in = oh >> 1;
    int64_t ih2 = oh & 1;
    int64_t w_in = ow >> 1;
    int64_t iw2 = ow & 1;

    int64_t C_full = C * (4 * Z);
    int64_t c_in = (((ih2 * 2 + iw2) * Z) + iz) * C + ic;
    int64_t in_idx = ((((b * T + t_in) * H + h_in) * W + w_in) * C_full) + c_in;
    int64_t out_idx = pix * C + ic;
    out[out_idx] = x[in_idx];
"#;

static NDHWC_UPSAMPLE3D_SHUFFLE_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_ndhwc_upsample3d_shuffle_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = NDHWC_UPSAMPLE3D_SHUFFLE_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "slp26_ndhwc_upsample3d_shuffle_bf16",
            &["x", "params"],
            &["out"],
            NDHWC_UPSAMPLE3D_SHUFFLE_SRC,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Fused native `NDHWC` 3D pixel-shuffle upsample + optional first-chunk frame-1 drop.
///
/// - `x`: `[B, T, H, W, C * factor]` BF16 (`factor = 4` if `spatial_only`, `8` otherwise).
/// - When `!spatial_only && is_first_chunk`, drops frame index 1 (`T_out = T * 2 - 1`).
/// - Otherwise `T_out = T * z` (`z = 1` if `spatial_only`, `2` otherwise).
/// - Returns `[B, T_out, H * 2, W * 2, C]` BF16 with 100% of elements written.
pub fn ndhwc_upsample3d_shuffle_bf16(
    x: &MlxArray,
    spatial_only: bool,
    is_first_chunk: bool,
) -> Result<MlxArray, MlxError> {
    let shape = x.shape();
    if shape.len() != 5 {
        return Err(MlxError::ShapeMismatch(format!(
            "ndhwc_upsample3d_shuffle_bf16 expects 5D NDHWC [B, T, H, W, C_full], got {shape:?}"
        )));
    }
    let (b, t, h, w, c_full) = (shape[0], shape[1], shape[2], shape[3], shape[4]);
    if b <= 0 || t <= 0 || h <= 0 || w <= 0 || c_full <= 0 {
        return Err(MlxError::InvalidArg(format!(
            "ndhwc_upsample3d_shuffle_bf16 requires positive dimensions, got {shape:?}"
        )));
    }
    let z: i32 = if spatial_only { 1 } else { 2 };
    let factor = 4 * z;
    if c_full % factor != 0 {
        return Err(MlxError::InvalidArg(format!(
            "ndhwc_upsample3d_shuffle_bf16 channels ({c_full}) not divisible by {factor}"
        )));
    }
    let c = c_full / factor;
    let drop_f1 = !spatial_only && is_first_chunk;
    let tz = t * z;
    let t_out = if drop_f1 { tz - 1 } else { tz };
    let h2 = h * 2;
    let w2 = w * 2;
    let out_shape = [b, t_out, h2, w2, c];

    let x_bf16 = ensure_bf16(x)?;
    let total_pix = (b as i64) * (t_out as i64) * (h2 as i64) * (w2 as i64);

    if metal_is_available() && total_pix <= i32::MAX as i64 {
        let kernel = get_ndhwc_upsample3d_shuffle_kernel()?;
        let params = MlxArray::from_slice_i64(
            &[
                b as i64,
                t as i64,
                h as i64,
                w as i64,
                c as i64,
                z as i64,
                t_out as i64,
                if drop_f1 { 1 } else { 0 },
            ],
            &[8],
        )?;
        let tg_x = c.clamp(1, 256);
        let grid_x = ((c + tg_x - 1) / tg_x) * tg_x;
        let mut outs = kernel.apply(
            &[&x_bf16, &params],
            &[&out_shape],
            &[Dtype::BFloat16],
            (grid_x, total_pix as i32, 1),
            (tg_x, 1, 1),
            &[],
            None,
            false,
        )?;
        Ok(outs.pop().unwrap())
    } else {
        let shuffled = x_bf16
            .reshape(&[b, t, h, w, 2, 2, z, c])?
            .transpose_axes(&[0, 1, 6, 2, 4, 3, 5, 7])?
            .reshape(&[b, tz, h2, w2, c])?;
        if drop_f1 {
            if tz <= 2 {
                shuffled.slice_axis(1, 0, 1)
            } else {
                let f0 = shuffled.slice_axis(1, 0, 1)?;
                let rest = shuffled.slice_axis(1, 2, tz)?;
                ops::concatenate(&[&f0, &rest], 1)
            }
        } else {
            Ok(shuffled)
        }
    }
}

// ============================================================================
// 9. ndhwc_to_rgb24_finite_bf16
// ============================================================================

const NDHWC_TO_RGB24_FINITE_SRC: &str = r#"
    int64_t total  = params[0];
    int64_t stride = params[1];
    int64_t gid    = int64_t(thread_position_in_grid.x);
    int64_t tg_id  = int64_t(threadgroup_position_in_grid.x);
    uint tid  = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg   = simdgroup_index_in_threadgroup;
    constexpr uint NSG = 8;

    threadgroup uint sg_nf[NSG];

    bool local_nf = false;
    for (int64_t idx = gid; idx < total; idx += stride) {
        float v = float(x[idx]);
        if (!metal::isfinite(v)) {
            local_nf = true;
        }
        float c = metal::isnan(v) ? 0.0f : metal::clamp(v, -1.0f, 1.0f);
        float s = (c + 1.0f) * 127.5f;
        float r = metal::clamp(metal::rint(s), 0.0f, 255.0f);
        rgb_out[idx] = uint8_t(r);
    }

    uint any_sg = simd_sum(local_nf ? 1u : 0u);
    if (lane == 0) {
        sg_nf[sg] = any_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        bool tg_any = false;
        for (uint i = 0; i < NSG; ++i) {
            if (sg_nf[i] != 0u) {
                tg_any = true;
            }
        }
        tg_non_finite[tg_id] = tg_any;
    }
"#;

static NDHWC_TO_RGB24_FINITE_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_ndhwc_to_rgb24_finite_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = NDHWC_TO_RGB24_FINITE_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "slp26_ndhwc_to_rgb24_finite_bf16",
            &["x", "params"],
            &["rgb_out", "tg_non_finite"],
            NDHWC_TO_RGB24_FINITE_SRC,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Converts `NDHWC` RGB BF16 `[B, T, H, W, 3]` in `[-1, 1]` to `UInt8` RGB24 `[B, T, H, W, 3]`
/// (`clamp(-1, 1) -> (x + 1) * 127.5 -> rint -> u8`) AND produces a 1-element `Bool` non-finite
/// flag (`[1]`, `true` iff any input element is NaN or Inf) in a single GPU pass.
pub fn ndhwc_to_rgb24_finite_bf16(x: &MlxArray) -> Result<(MlxArray, MlxArray), MlxError> {
    let shape = x.shape();
    if shape.len() != 5 || shape[4] != 3 {
        return Err(MlxError::ShapeMismatch(format!(
            "ndhwc_to_rgb24_finite_bf16 expects 5D NDHWC [B, T, H, W, 3], got {shape:?}"
        )));
    }
    let x_bf16 = ensure_bf16(x)?;
    let total = x_bf16.size();
    if total == 0 {
        let empty = MlxArray::zeros(&shape, Dtype::UInt8)?;
        let nf = MlxArray::from_slice_bool(&[false], &[1])?;
        return Ok((empty, nf));
    }

    if metal_is_available() {
        let kernel = get_ndhwc_to_rgb24_finite_kernel()?;
        let num_groups = total.div_ceil(256).clamp(1, 256) as i32;
        let stride = (num_groups as i64) * 256;
        let params = MlxArray::from_slice_i64(&[total as i64, stride], &[2])?;
        let flag_shape = [num_groups];
        let outs = kernel.apply(
            &[&x_bf16, &params],
            &[&shape, &flag_shape],
            &[Dtype::UInt8, Dtype::Bool],
            (num_groups * 256, 1, 1),
            (256, 1, 1),
            &[],
            None,
            false,
        )?;
        let mut iter = outs.into_iter();
        let rgb_out = iter.next().unwrap();
        let tg_nf = iter.next().unwrap();
        let non_finite = if num_groups == 1 {
            tg_nf
        } else {
            ops::any(&tg_nf, false)?.reshape(&[1])?
        };
        Ok((rgb_out, non_finite))
    } else {
        let all_finite = ops::all(&ops::isfinite(&x_bf16)?, false)?;
        let non_finite = ops::logical_not(&all_finite)?.reshape(&[1])?;
        let x_f32 = x_bf16.astype(Dtype::Float32)?;
        let neg_one = MlxArray::from_f32(-1.0);
        let pos_one = MlxArray::from_f32(1.0);
        let scale = MlxArray::from_f32(127.5);
        let zero = MlxArray::from_f32(0.0);
        let max_u8 = MlxArray::from_f32(255.0);
        let clamped = ops::clip(&x_f32, Some(&neg_one), Some(&pos_one))?;
        let scaled = clamped.add(&pos_one)?.mul(&scale)?;
        let rounded = ops::round(&scaled, 0)?;
        let byte_f32 = ops::clip(&rounded, Some(&zero), Some(&max_u8))?;
        let rgb_out = byte_f32.astype(Dtype::UInt8)?;
        Ok((rgb_out, non_finite))
    }
}
