//! QSA Lightning Indexer & Direct-Index Sparse GQA Attention Metal kernels (P0-5),
//! aligned with `3rd/omlx/.../qwen4_exp/{qsa_fast.py, qsa_batch_rows.py}`.
//!
//! Eliminates:
//! 1. `[B, H_idx, S, n_blocks]` FP32 indexer score materialization via fused ReLU+Sum+Div scoring
//! 2. CPU/dense top-k via 4-pass 8-bit 1024-threadgroup GPU Radix Top-K (`qsa_indexer_score_topk`)
//! 3. `take_axis` KV gather copies & `[B, 1, S, kv_len]` dense bool masks via direct-index
//!    2-launch online-softmax [`sparse_gqa_attention`] (supporting GQA 1:1..16:1 and MTP `QRows <= 8`).

use std::cell::Cell;
use std::sync::OnceLock;

use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::fast::{self, MetalKernel, TemplateArg};
use crate::metallib::metal_is_available;
use crate::ops;
use crate::primitives::{
    QSA_PREP_FLAG_HAS_GATE, QSA_PREP_FLAG_USE_COS_SIN, qsa_prep_qk_mrope_prim,
    qsa_verify_sdpa_prim,
};

thread_local! {
    static QSA_PREP_FUSED_COUNT: Cell<u64> = const { Cell::new(0) };
    static QSA_VERIFY_SDPA_FUSED_COUNT: Cell<u64> = const { Cell::new(0) };
}

/// Resets the thread-local dispatch counters for `prep_qk_mrope_fused` and `verify_sdpa_fused`.
pub fn reset_qsa_fused_dispatch_counts() {
    QSA_PREP_FUSED_COUNT.with(|c| c.set(0));
    QSA_VERIFY_SDPA_FUSED_COUNT.with(|c| c.set(0));
}

/// Returns how many times `prep_qk_mrope_fused` dispatched the compiled Metal 3.2 primitive.
pub fn qsa_prep_qk_mrope_fused_dispatch_count() -> u64 {
    QSA_PREP_FUSED_COUNT.with(Cell::get)
}

/// Returns how many times `verify_sdpa_fused` dispatched the compiled Metal 3.2 primitive.
pub fn qsa_verify_sdpa_fused_dispatch_count() -> u64 {
    QSA_VERIFY_SDPA_FUSED_COUNT.with(Cell::get)
}

/// RoPE parameterization for [`prep_qk_mrope_fused`].
#[derive(Debug, Clone, Copy)]
pub enum QsaPrepRope<'a> {
    /// 1D NeoX RoPE with constant starting offset (`pos[b, s] = offset + s`).
    Offset { offset: i32, rope_theta: f32 },
    /// 1D NeoX RoPE with explicit per-token positions `[B, S]` (`Int32`),
    /// supporting heterogeneous batched offsets and `VerifyTree` depths (`base + depth[r]`).
    Positions {
        positions: &'a MlxArray,
        rope_theta: f32,
    },
    /// Precomputed 3D interleaved M-RoPE `(cos, sin)` each `[B, S, rotary_dim]`.
    MRope {
        cos: &'a MlxArray,
        sin: &'a MlxArray,
    },
}

/// Fused single-launch QSA Q/K RMSNorm + optional gate split + partial NeoX RoPE /
/// 3D M-RoPE + transpose `[B, S, H, D] -> [B, H, S, D]` (`metal/base/gdn_qsa_fused.metal`).
///
/// - `q_proj_out`: `[B, S, n_heads * 2 * head_dim]` when `q_has_gate == true`
///   (Qwen4 interleaved Q + gate), or `[B, S, n_heads * head_dim]` when `false`.
/// - `k_proj_out`: `[B, S, n_kv_heads * head_dim]`.
/// - `q_norm_weight`, `k_norm_weight`: `[head_dim]` effective RMSNorm weights (already `+1`-folded).
///
/// Returns `(queries [B, n_heads, S, head_dim], keys [B, n_kv_heads, S, head_dim], gate Option<[B, S, n_heads * head_dim]>)`.
#[allow(non_snake_case, clippy::too_many_arguments)]
pub fn prep_qk_mrope_fused(
    q_proj_out: &MlxArray,
    k_proj_out: &MlxArray,
    q_norm_weight: &MlxArray,
    k_norm_weight: &MlxArray,
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    rotary_dim: i32,
    rms_norm_eps: f32,
    q_has_gate: bool,
    rope: QsaPrepRope<'_>,
) -> Result<(MlxArray, MlxArray, Option<MlxArray>), MlxError> {
    let q_sh = q_proj_out.shape();
    let k_sh = k_proj_out.shape();
    if q_sh.len() != 3 || k_sh.len() != 3 || q_sh[0] != k_sh[0] || q_sh[1] != k_sh[1] {
        return Err(MlxError::ShapeMismatch(format!(
            "prep_qk_mrope_fused expects 3D q_proj={q_sh:?}, k_proj={k_sh:?}"
        )));
    }
    let (B, S) = (q_sh[0], q_sh[1]);
    let dtype = q_proj_out.dtype();

    if metal_is_available()
        && head_dim > 0
        && head_dim <= 512
        && rotary_dim >= 0
        && rotary_dim <= head_dim
        && rotary_dim % 2 == 0
        && matches!(dtype, Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32)
    {
        let k_c = if k_proj_out.dtype() == dtype {
            k_proj_out.clone()
        } else {
            k_proj_out.astype(dtype)?
        };
        let qn_f32 = if q_norm_weight.dtype() == Dtype::Float32 {
            q_norm_weight.clone()
        } else {
            q_norm_weight.astype(Dtype::Float32)?
        };
        let kn_f32 = if k_norm_weight.dtype() == Dtype::Float32 {
            k_norm_weight.clone()
        } else {
            k_norm_weight.astype(Dtype::Float32)?
        };

        let mut flags = if q_has_gate {
            QSA_PREP_FLAG_HAS_GATE
        } else {
            0u32
        };

        let (positions, inv_freq, cos_buf, sin_buf) = match rope {
            QsaPrepRope::Offset { offset, rope_theta } => {
                let mut pos_vals = Vec::with_capacity((B * S) as usize);
                for _ in 0..B {
                    for s in 0..S {
                        pos_vals.push(offset + s);
                    }
                }
                let pos_arr = MlxArray::from_slice_i32(&pos_vals, &[B, S])?;
                let half_rot = (rotary_dim / 2).max(1);
                let inv_vals: Vec<f32> = (0..half_rot)
                    .map(|i| {
                        let exp = (2 * i) as f64 / (rotary_dim.max(2) as f64);
                        (1.0 / (rope_theta as f64).powf(exp)) as f32
                    })
                    .collect();
                let inv_arr = MlxArray::from_slice_f32(&inv_vals, &[half_rot])?;
                let dummy = MlxArray::zeros(&[1], Dtype::Float32)?;
                (pos_arr, inv_arr, dummy.clone(), dummy)
            }
            QsaPrepRope::Positions {
                positions,
                rope_theta,
            } => {
                let pos_arr = positions.astype(Dtype::Int32)?.reshape(&[B, S])?;
                let half_rot = (rotary_dim / 2).max(1);
                let inv_vals: Vec<f32> = (0..half_rot)
                    .map(|i| {
                        let exp = (2 * i) as f64 / (rotary_dim.max(2) as f64);
                        (1.0 / (rope_theta as f64).powf(exp)) as f32
                    })
                    .collect();
                let inv_arr = MlxArray::from_slice_f32(&inv_vals, &[half_rot])?;
                let dummy = MlxArray::zeros(&[1], Dtype::Float32)?;
                (pos_arr, inv_arr, dummy.clone(), dummy)
            }
            QsaPrepRope::MRope { cos, sin } => {
                flags |= QSA_PREP_FLAG_USE_COS_SIN;
                let cos_f32 = if cos.dtype() == Dtype::Float32 {
                    cos.clone()
                } else {
                    cos.astype(Dtype::Float32)?
                };
                let sin_f32 = if sin.dtype() == Dtype::Float32 {
                    sin.clone()
                } else {
                    sin.astype(Dtype::Float32)?
                };
                let dummy_i = MlxArray::zeros(&[1], Dtype::Int32)?;
                let dummy_f = MlxArray::zeros(&[1], Dtype::Float32)?;
                (dummy_i, dummy_f, cos_f32, sin_f32)
            }
        };

        let res = qsa_prep_qk_mrope_prim(
            q_proj_out,
            &k_c,
            &qn_f32,
            &kn_f32,
            &positions,
            &inv_freq,
            &cos_buf,
            &sin_buf,
            n_heads,
            n_kv_heads,
            head_dim,
            rotary_dim,
            rms_norm_eps,
            flags,
        )?;
        QSA_PREP_FUSED_COUNT.with(|c| c.set(c.get() + 1));
        return Ok(res);
    }

    // Reference MLX ops fallback (e.g. non-Metal or D > 512)
    let (q_raw, gate_opt) = if q_has_gate {
        let qg = q_proj_out.reshape(&[B, S, n_heads, head_dim * 2])?;
        let qr = qg.slice_axis(3, 0, head_dim)?;
        let g = qg
            .slice_axis(3, head_dim, head_dim * 2)?
            .reshape(&[B, S, n_heads * head_dim])?;
        (qr, Some(g))
    } else {
        (q_proj_out.reshape(&[B, S, n_heads, head_dim])?, None)
    };
    let k_raw = k_proj_out.reshape(&[B, S, n_kv_heads, head_dim])?;
    let qn_w = q_norm_weight.astype(dtype)?;
    let kn_w = k_norm_weight.astype(dtype)?;
    let q_n = fast::rms_norm(&q_raw, Some(&qn_w), rms_norm_eps)?.transpose_axes(&[0, 2, 1, 3])?;
    let k_n = fast::rms_norm(&k_raw, Some(&kn_w), rms_norm_eps)?.transpose_axes(&[0, 2, 1, 3])?;

    let apply_cos_sin = |x: &MlxArray, cos: &MlxArray, sin: &MlxArray| -> Result<MlxArray, MlxError> {
        let orig_dt = x.dtype();
        let xf = x.astype(Dtype::Float32)?;
        let cos_b = cos.astype(Dtype::Float32)?.reshape(&[B, 1, S, rotary_dim])?;
        let sin_b = sin.astype(Dtype::Float32)?.reshape(&[B, 1, S, rotary_dim])?;
        let parts = ops::split_sections(&xf, &[rotary_dim], -1)?;
        let xr = &parts[0];
        let half = ops::split(xr, 2, -1)?;
        let rot_half = ops::concatenate(&[&half[1].neg()?, &half[0]], -1)?;
        let x_rot = xr.mul(&cos_b)?.add(&rot_half.mul(&sin_b)?)?;
        if rotary_dim == head_dim {
            x_rot.astype(orig_dt)
        } else {
            ops::concatenate(&[&x_rot, &parts[1]], -1)?.astype(orig_dt)
        }
    };

    let (q_rot, k_rot) = match rope {
        QsaPrepRope::Offset { offset, rope_theta } => (
            fast::rope(&q_n, rotary_dim, false, Some(rope_theta), 1.0, offset, None)?,
            fast::rope(&k_n, rotary_dim, false, Some(rope_theta), 1.0, offset, None)?,
        ),
        QsaPrepRope::Positions {
            positions,
            rope_theta,
        } => {
            let half_rot = rotary_dim / 2;
            let inv_vals: Vec<f32> = (0..half_rot)
                .map(|i| {
                    let exp = (2 * i) as f64 / (rotary_dim as f64);
                    (1.0 / (rope_theta as f64).powf(exp)) as f32
                })
                .collect();
            let inv = MlxArray::from_slice_f32(&inv_vals, &[1, 1, half_rot])?;
            let pos = positions.astype(Dtype::Float32)?.reshape(&[B, S, 1])?;
            let half_ang = pos.mul(&inv)?;
            let ang = ops::concatenate(&[&half_ang, &half_ang], -1)?;
            let c = ops::cos(&ang)?;
            let sn = ops::sin(&ang)?;
            (apply_cos_sin(&q_n, &c, &sn)?, apply_cos_sin(&k_n, &c, &sn)?)
        }
        QsaPrepRope::MRope { cos, sin } => {
            (apply_cos_sin(&q_n, cos, sin)?, apply_cos_sin(&k_n, cos, sin)?)
        }
    };
    Ok((q_rot, k_rot, gate_opt))
}

/// Zero-copy Metal 3.2 QSA verify SDPA (`metal/base/gdn_qsa_fused.metal`),
/// reading strided KV cache buffers `[B, Hkv, kv_cap, D]` directly without dense
/// causal mask allocation or KV copies, and supporting native 32-bit `VerifyTree`
/// `ancestors_mask` sibling masking.
///
/// - `queries`: `[B, Hq, S, D]` (`F16` / `BF16` / `F32`)
/// - `keys`, `values`: `[B, Hkv, kv_cap, D]` (`kv_len <= kv_cap`)
/// - `kv_len`: visible KV length (`prefix_len + S`)
/// - `scale`: attention scale (`1 / sqrt(D)`)
/// - `ancestors_mask`: optional `[S]` (`UInt32` or `Int32`) 32-bit ancestor bitmask per
///   verify row (`bit k == 1` iff verify row `k` is an ancestor of or equal to row `r`).
#[allow(non_snake_case)]
pub fn verify_sdpa_fused(
    queries: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    kv_len: i32,
    scale: f32,
    ancestors_mask: Option<&MlxArray>,
) -> Result<MlxArray, MlxError> {
    let q_sh = queries.shape();
    let k_sh = keys.shape();
    let v_sh = values.shape();
    if q_sh.len() != 4 || k_sh.len() != 4 || v_sh.len() != 4 {
        return Err(MlxError::ShapeMismatch(format!(
            "verify_sdpa_fused expects 4D q={q_sh:?}, k={k_sh:?}, v={v_sh:?}"
        )));
    }
    let (B, Hq, S, D) = (q_sh[0], q_sh[1], q_sh[2], q_sh[3]);
    let Hkv = k_sh[1];
    if k_sh[0] != B || k_sh[3] != D || v_sh != k_sh || Hq % Hkv != 0 || kv_len > k_sh[2] {
        return Err(MlxError::ShapeMismatch(format!(
            "verify_sdpa_fused incompatible shapes q={q_sh:?}, k={k_sh:?}, v={v_sh:?}, kv_len={kv_len}"
        )));
    }
    let dtype = queries.dtype();
    if B == 0 || S == 0 || kv_len <= 0 {
        return MlxArray::zeros(&[B, Hq, S, D], dtype);
    }

    if metal_is_available()
        && (32..=256).contains(&D)
        && D % 32 == 0
        && matches!(dtype, Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32)
    {
        let k_same = if keys.dtype() == dtype {
            keys.clone()
        } else {
            keys.astype(dtype)?
        };
        let v_same = if values.dtype() == dtype {
            values.clone()
        } else {
            values.astype(dtype)?
        };
        let (anc_u32, use_anc) = match ancestors_mask {
            Some(m) => (m.astype(Dtype::UInt32)?.reshape(&[S])?, true),
            None => (MlxArray::zeros(&[1], Dtype::UInt32)?, false),
        };
        let out = qsa_verify_sdpa_prim(
            queries, &k_same, &v_same, &anc_u32, kv_len, scale, use_anc,
        )?;
        QSA_VERIFY_SDPA_FUSED_COUNT.with(|c| c.set(c.get() + 1));
        return Ok(out);
    }

    // Reference fallback for tiny D < 32 or non-Metal
    let k_vis = if keys.dim(2) == kv_len {
        keys.clone()
    } else {
        keys.slice_axis(2, 0, kv_len)?
    };
    let v_vis = if values.dim(2) == kv_len {
        values.clone()
    } else {
        values.slice_axis(2, 0, kv_len)?
    };
    let prefix = (kv_len - S).max(0);
    if let Some(anc) = ancestors_mask {
        let anc_u32: Vec<u32> = anc
            .astype(Dtype::UInt32)?
            .reshape(&[S])?
            .to_vec_u32()?;
        let mut mask_vals = vec![false; (S * kv_len) as usize];
        for r in 0..S as usize {
            for j in 0..kv_len as usize {
                if (j as i32) < prefix {
                    mask_vals[r * kv_len as usize + j] = true;
                } else {
                    let rel = j - prefix as usize;
                    mask_vals[r * kv_len as usize + j] =
                        rel < 32 && ((anc_u32[r] >> rel) & 1) != 0;
                }
            }
        }
        let mask = MlxArray::from_slice_bool(&mask_vals, &[1, 1, S, kv_len])?;
        fast::scaled_dot_product_attention(queries, &k_vis, &v_vis, scale, "array", Some(&mask), None)
    } else if S == 1 {
        fast::scaled_dot_product_attention(queries, &k_vis, &v_vis, scale, "", None, None)
    } else if prefix == 0 {
        fast::scaled_dot_product_attention(queries, &k_vis, &v_vis, scale, "causal", None, None)
    } else {
        let q_pos = MlxArray::arange(prefix as f64, (prefix + S) as f64, 1.0, Dtype::Int32)?
            .reshape(&[1, 1, S, 1])?;
        let k_pos = MlxArray::arange(0.0, kv_len as f64, 1.0, Dtype::Int32)?
            .reshape(&[1, 1, 1, kv_len])?;
        let mask = ops::less_equal(&k_pos, &q_pos)?;
        fast::scaled_dot_product_attention(queries, &k_vis, &v_vis, scale, "array", Some(&mask), None)
    }
}

// ============================================================================
// 1. QSA Indexer Block Scoring + 4-Pass GPU Radix Top-K Selection
// ============================================================================

const QSA_INDEXER_SCORE_SOURCE: &str = r#"
    // q: [B, H, L, D], block_keys: [B, NMAX, D], meta: [NMAX, n_complete per row (B*L)]
    const uint lane = thread_index_in_simdgroup;
    const uint NMAX = uint(meta[0]);
    const uint j = threadgroup_position_in_grid.x * uint(SIMDS) + simdgroup_index_in_threadgroup;
    if (j >= NMAX) return;

    constexpr int PER = D / 32;
    const float div = divisor[0];
    for (int b = 0; b < B; ++b) {
        float k[PER];
        const auto kp = block_keys + (size_t(b) * NMAX + size_t(j)) * uint(D) + lane * uint(PER);
        for (int t = 0; t < PER; ++t) k[t] = float(kp[t]);

        for (int l = 0; l < L; ++l) {
            const int r = b * L + l;
            if (j >= uint(meta[1 + r])) {
                if (lane == 0) out[size_t(r) * NMAX + j] = -INFINITY;
                continue;
            }
            float total = 0.0f;
            for (int h = 0; h < H; ++h) {
                const auto qp = q + (((size_t(b) * uint(H) + uint(h)) * uint(L) + uint(l)) * uint(D)) + lane * uint(PER);
                float acc = 0.0f;
                for (int t = 0; t < PER; ++t) acc = fma(float(qp[t]), k[t], acc);
                for (ushort sn = 16; sn >= 1; sn >>= 1) acc += simd_shuffle_down(acc, sn);
                total += (metal::isnan(acc) ? acc : (acc > 0.0f ? acc : 0.0f));
            }
            if (lane == 0) {
                out[size_t(r) * NMAX + j] = metal::precise::divide(total, div);
            }
        }
    }
"#;

const QSA_RADIX_TOPK_HEADER: &str = r#"
inline uint qsa_order_key(float score) {
    if (score <= 0.0f && !metal::isnan(score)) return 0u;
    return metal::isnan(score) ? 0xFFFFFFFFu : as_type<uint>(score);
}
"#;

const QSA_RADIX_TOPK_SOURCE: &str = r#"
    // block_scores: [rows, NMAX] FP32
    // meta: [MAX_TOKS, (n_complete, key_len) for each row]
    constexpr uint TG = 1024u;
    const uint row = threadgroup_position_in_grid.y;
    const uint NMAX = uint(block_scores_shape[1]);
    const uint max_toks = uint(meta[0]);
    const uint n = uint(meta[1 + row * 2]);
    const uint key_len = uint(meta[2 + row * 2]);
    const uint tail = key_len - n * uint(R);

    const auto scores = block_scores + size_t(row) * NMAX;
    device int* toks = tokens + size_t(row) * max_toks;
    device int* blks = block_ids + size_t(row) * uint(K);

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    // Fast path when all complete blocks fit within K: select every token 0..key_len
    if (n <= uint(K)) {
        for (uint t = tid; t < key_len && t < max_toks; t += TG) {
            toks[t] = int(t);
        }
        for (uint t = tid; t < uint(K); t += TG) {
            blks[t] = (t < n) ? int(t) : -1;
        }
        if (tid == 0) {
            counts[row] = int(min(key_len, max_toks));
        }
        return;
    }

    threadgroup atomic_uint hist[256];
    threadgroup uint decided[2];
    threadgroup uint sg_counts[PER][TG / 32u];

    uint keys[PER];
    for (uint j = 0; j < uint(PER); ++j) {
        const uint e = j * TG + tid;
        keys[j] = (e < n) ? qsa_order_key(scores[e]) : 0u;
    }

    // 4-pass 8-bit MSB radix select for K-th largest key
    uint prefix = 0u;
    uint remaining = uint(K);
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - 8u * pass;
        if (tid < 256u) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < uint(PER); ++j) {
            const uint e = j * TG + tid;
            if (e < n && (pass == 0u || (keys[j] >> (shift + 8u)) == prefix)) {
                atomic_fetch_add_explicit(&hist[(keys[j] >> shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint c8[8];
            uint owned = 0u;
            for (uint j = 0u; j < 8u; ++j) {
                c8[j] = atomic_load_explicit(&hist[8u * lane + j], memory_order_relaxed);
                owned += c8[j];
            }
            const uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);
            if (above < remaining && remaining <= above + owned) {
                uint acc = above;
                for (int j = 7; j >= 0; --j) {
                    if (acc + c8[j] >= remaining) {
                        decided[0] = (prefix << 8u) | (8u * lane + uint(j));
                        decided[1] = remaining - acc;
                        break;
                    }
                    acc += c8[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = decided[0];
        remaining = decided[1];
    }

    const uint threshold = prefix;
    const uint skip =
        atomic_load_explicit(&hist[threshold & 255u], memory_order_relaxed) - remaining;

    uint hits = 0u;
    if (skip == 0u) {
        for (uint j = 0u; j < uint(PER); ++j) {
            hits |= uint(j * TG + tid < n && keys[j] >= threshold) << j;
        }
    } else {
        uint ties = 0u;
        for (uint j = 0u; j < uint(PER); ++j) {
            const uint tie = uint(j * TG + tid < n && keys[j] == threshold);
            ties |= tie << j;
            const uint simd_ties = simd_sum(tie);
            if (lane == 0u) sg_counts[j][sg] = simd_ties;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint carry = 0u;
        for (uint j = 0u; j < uint(PER); ++j) {
            const uint v = sg_counts[j][lane];
            const uint before = simd_shuffle(simd_prefix_exclusive_sum(v), sg);
            const uint tie = (ties >> j) & 1u;
            const uint rank = carry + before + simd_prefix_exclusive_sum(tie);
            hits |= uint(j * TG + tid < n && (keys[j] > threshold || (tie != 0u && rank >= skip))) << j;
            carry += simd_sum(v);
        }
    }

    if (skip != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0u; j < uint(PER); ++j) {
        const uint simd_hits = simd_sum((hits >> j) & 1u);
        if (lane == 0u) sg_counts[j][sg] = simd_hits;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint carry = 0u;
    for (uint j = 0u; j < uint(PER); ++j) {
        const uint v = sg_counts[j][lane];
        const uint before = simd_shuffle(simd_prefix_exclusive_sum(v), sg);
        const uint hit = (hits >> j) & 1u;
        const uint rank = carry + before + simd_prefix_exclusive_sum(hit);
        if (hit != 0u) {
            const uint e = j * TG + tid;
            blks[rank] = int(e);
            for (uint r = 0u; r < uint(R); ++r) {
                toks[rank * uint(R) + r] = int(e * uint(R) + r);
            }
        }
        carry += simd_sum(v);
    }
    if (tid < tail) {
        toks[uint(K) * uint(R) + tid] = int(n * uint(R) + tid);
    }
    if (tid == 0u) {
        counts[row] = int(uint(K) * uint(R) + tail);
    }
"#;

static QSA_SCORE_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();
static QSA_RADIX_TOPK_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_qsa_score_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = QSA_SCORE_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_qsa_indexer_block_score",
            &["q", "block_keys", "meta", "divisor"],
            &["out"],
            QSA_INDEXER_SCORE_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_qsa_radix_topk_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = QSA_RADIX_TOPK_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_qsa_radix_topk_select",
            &["block_scores", "meta"],
            &["tokens", "counts", "block_ids"],
            QSA_RADIX_TOPK_SOURCE,
            QSA_RADIX_TOPK_HEADER,
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Output of [`qsa_indexer_score_topk`]: directly feeds [`sparse_gqa_attention`]
/// with zero intermediate gather copies or dense masks.
#[derive(Debug, Clone)]
pub struct QsaTopkSelection {
    /// Selected KV token positions `[B, S, max_selected]` (`Int32`, ascending per row,
    /// followed by trailing causal tail tokens; entries past `token_counts` are ignored).
    pub token_indices: MlxArray,
    /// Valid selected token count `[B, S]` (`Int32`) per query row.
    pub token_counts: MlxArray,
    /// Selected compressed block IDs `[B, S, block_topk]` (`Int32`, `-1` if unused).
    pub block_indices: MlxArray,
}

/// Fused QSA Lightning Indexer block scoring + GPU 4-pass Radix Top-K block selection.
///
/// - `q`: `[B, H_idx, S, D_idx]` (`F16`/`BF16`/`F32`, post-norm & post-RoPE)
/// - `block_keys`: `[B, n_blocks, D_idx]` (compressed block keys)
/// - `q_offsets`: per-batch starting token position `&[i32]` of length `B`
/// - `compress_ratio`: tokens per compressed block (typically `4`)
/// - `block_topk`: number of complete blocks to select (typically `512`)
/// - `kv_len`: total visible KV length (clamps per-row `key_len`)
#[allow(non_snake_case)]
pub fn qsa_indexer_score_topk(
    q: &MlxArray,
    block_keys: &MlxArray,
    q_offsets: &[i32],
    compress_ratio: i32,
    block_topk: i32,
    kv_len: i32,
) -> Result<QsaTopkSelection, MlxError> {
    let q_shape = q.shape();
    let bk_shape = block_keys.shape();
    if q_shape.len() != 4 || bk_shape.len() != 3 {
        return Err(MlxError::ShapeMismatch(format!(
            "qsa_indexer_score_topk expects q=[B,H,S,D] and block_keys=[B,n_blocks,D], got q={q_shape:?}, bk={bk_shape:?}"
        )));
    }
    let (B, H, S, D) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let n_blocks = bk_shape[1];
    if bk_shape[0] != B || bk_shape[2] != D || q_offsets.len() != B as usize {
        return Err(MlxError::ShapeMismatch(format!(
            "qsa_indexer_score_topk mismatched dims: q={q_shape:?}, bk={bk_shape:?}, offsets={}",
            q_offsets.len()
        )));
    }
    if compress_ratio <= 0 || block_topk <= 0 {
        return Err(MlxError::InvalidArg(format!(
            "qsa_indexer_score_topk requires positive compress_ratio ({compress_ratio}) and block_topk ({block_topk})"
        )));
    }

    let rows = (B * S) as usize;
    let max_selected = block_topk * compress_ratio + (compress_ratio - 1);

    let mut score_meta = Vec::with_capacity(1 + rows);
    score_meta.push(n_blocks);
    let mut select_meta = Vec::with_capacity(1 + rows * 2);
    select_meta.push(max_selected);
    for &off in q_offsets {
        for l in 0..S {
            let key_len = (off + l + 1).clamp(1, kv_len);
            let n_comp = (key_len / compress_ratio).min(n_blocks);
            score_meta.push(n_comp);
            select_meta.push(n_comp);
            select_meta.push(key_len);
        }
    }

    let per = (n_blocks.max(1) as usize).div_ceil(1024);
    let use_metal_score = metal_is_available()
        && D >= 32
        && D % 32 == 0
        && matches!(q.dtype(), Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
        && matches!(
            block_keys.dtype(),
            Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32
        );

    let block_scores = if use_metal_score && n_blocks > 0 {
        let score_kernel = get_qsa_score_kernel()?;
        let meta_arr = MlxArray::from_slice_i32(&score_meta, &[score_meta.len() as i32])?;
        let div_arr = MlxArray::from_slice_f32(&[(D as f32).sqrt()], &[1])?;
        let simds = 8i32;
        let tgs_x = (n_blocks + simds - 1) / simds;
        let mut outs = score_kernel.apply(
            &[q, block_keys, &meta_arr, &div_arr],
            &[&[B * S, n_blocks]],
            &[Dtype::Float32],
            (tgs_x * simds * 32, 1, 1),
            (simds * 32, 1, 1),
            &[
                ("Q", TemplateArg::Dtype(q.dtype())),
                ("T", TemplateArg::Dtype(block_keys.dtype())),
                ("B", TemplateArg::Int(B)),
                ("H", TemplateArg::Int(H)),
                ("L", TemplateArg::Int(S)),
                ("D", TemplateArg::Int(D)),
                ("SIMDS", TemplateArg::Int(simds)),
            ],
            None,
            false,
        )?;
        outs.pop().unwrap()
    } else if n_blocks > 0 {
        let q_f32 = q.astype(Dtype::Float32)?;
        let bk_t = block_keys
            .astype(Dtype::Float32)?
            .expand_dims(1)?
            .transpose_axes(&[0, 1, 3, 2])?;
        let raw = q_f32.matmul(&bk_t)?; // [B, H, S, n_blocks]
        let zero = MlxArray::from_f32(0.0);
        let inv_sqrt_d = MlxArray::from_f32(1.0 / (D as f32).sqrt());
        let s = ops::maximum(&raw, &zero)?
            .sum_axis(1, false)?
            .mul(&inv_sqrt_d)?
            .reshape(&[B * S, n_blocks])?;
        let n_comp_arr = MlxArray::from_slice_i32(&score_meta[1..], &[B * S, 1])?;
        let cols = MlxArray::arange(0.0, n_blocks as f64, 1.0, Dtype::Int32)?
            .reshape(&[1, n_blocks])?;
        ops::where_cond(&ops::less(&cols, &n_comp_arr)?, &s, &MlxArray::from_f32(f32::NEG_INFINITY))?
    } else {
        MlxArray::zeros(&[B * S, 0], Dtype::Float32)?
    };

    if metal_is_available() && per <= 32 && n_blocks > 0 {
        let select_kernel = get_qsa_radix_topk_kernel()?;
        let meta_arr = MlxArray::from_slice_i32(&select_meta, &[select_meta.len() as i32])?;
        let outs = select_kernel.apply(
            &[&block_scores, &meta_arr],
            &[&[B * S, max_selected], &[B * S], &[B * S, block_topk]],
            &[Dtype::Int32, Dtype::Int32, Dtype::Int32],
            (1024, B * S, 1),
            (1024, 1, 1),
            &[
                ("K", TemplateArg::Int(block_topk)),
                ("R", TemplateArg::Int(compress_ratio)),
                ("PER", TemplateArg::Int(per as i32)),
            ],
            Some(0.0),
            false,
        )?;
        let mut iter = outs.into_iter();
        let tokens = iter.next().unwrap().reshape(&[B, S, max_selected])?;
        let counts = iter.next().unwrap().reshape(&[B, S])?;
        let block_ids = iter.next().unwrap().reshape(&[B, S, block_topk])?;
        return Ok(QsaTopkSelection {
            token_indices: tokens,
            token_counts: counts,
            block_indices: block_ids,
        });
    }

    // Pure-GPU fallback for n_blocks == 0 or n_blocks > 32768
    let k_eff = block_topk.min(n_blocks);
    let top_blks = if k_eff > 0 && k_eff < n_blocks {
        let part = ops::argpartition_axis(&block_scores.neg()?, k_eff - 1, -1)?;
        ops::sort_axis(&part.slice_axis(1, 0, k_eff)?.astype(Dtype::Int32)?, -1)?
    } else if k_eff > 0 {
        let ar = MlxArray::arange(0.0, k_eff as f64, 1.0, Dtype::Int32)?.reshape(&[1, k_eff])?;
        ops::broadcast_to(&ar, &[B * S, k_eff])?
    } else {
        MlxArray::zeros(&[B * S, 0], Dtype::Int32)?
    };
    let n_comp_vec: Vec<i32> = (0..rows).map(|r| select_meta[1 + r * 2]).collect();
    let key_len_vec: Vec<i32> = (0..rows).map(|r| select_meta[2 + r * 2]).collect();
    let counts_vec: Vec<i32> = n_comp_vec
        .iter()
        .zip(key_len_vec.iter())
        .map(|(&nc, &kl)| {
            let tail = kl - nc * compress_ratio;
            (nc.min(block_topk) * compress_ratio + tail).min(max_selected)
        })
        .collect();
    let tail_blk = MlxArray::from_slice_i32(&n_comp_vec, &[B * S, 1])?;
    let all_blks = if k_eff > 0 {
        ops::concatenate(&[&top_blks, &tail_blk], -1)?
    } else {
        tail_blk
    };
    let r_offs = MlxArray::arange(0.0, compress_ratio as f64, 1.0, Dtype::Int32)?
        .reshape(&[1, 1, compress_ratio])?;
    let tok_full = all_blks
        .expand_dims(-1)?
        .mul(&MlxArray::from_i32(compress_ratio))?
        .add(&r_offs)?
        .reshape(&[B * S, -1])?;
    let tok_clamped = ops::minimum(&tok_full, &MlxArray::from_i32((kv_len - 1).max(0)))?;
    let actual_w = tok_clamped.dim(1);
    let token_indices = if actual_w >= max_selected {
        tok_clamped.slice_axis(1, 0, max_selected)?
    } else {
        let pad = MlxArray::zeros(&[B * S, max_selected - actual_w], Dtype::Int32)?;
        ops::concatenate(&[&tok_clamped, &pad], 1)?
    }
    .reshape(&[B, S, max_selected])?;
    let token_counts = MlxArray::from_slice_i32(&counts_vec, &[B, S])?;
    let block_indices = if k_eff == block_topk {
        top_blks.reshape(&[B, S, block_topk])?
    } else {
        let pad = MlxArray::full(&[B * S, block_topk - k_eff], -1.0, Dtype::Int32)?;
        ops::concatenate(&[&top_blks, &pad], 1)?.reshape(&[B, S, block_topk])?
    };
    Ok(QsaTopkSelection {
        token_indices,
        token_counts,
        block_indices,
    })
}

// ============================================================================
// 2. Direct-Index 2-Launch Sparse GQA Attention (`sparse_gqa_attention`)
// ============================================================================

const SPARSE_GQA_ATTEND_SOURCE: &str = r#"
    // Grid: (Hkv * GQA_CHUNKS, B * L, PARTS), Threadgroup: (32, GQA_TG, 1)
    // Stages TT selected K/V tokens directly from KV cache into TG memory once
    // and shares them across GQA_TG query heads with online softmax.
    constexpr int PD = D / 32;
    threadgroup T ks[TT * D];
    threadgroup T vs[TT * D];

    const int gx = int(threadgroup_position_in_grid.x);
    const int kvh = gx / GQA_CHUNKS;
    const int gqa_chunk = gx % GQA_CHUNKS;
    const int row = int(threadgroup_position_in_grid.y);
    const int part = int(threadgroup_position_in_grid.z);
    const int b = row / L;
    const int l = row - b * L;
    const int g_local = int(simdgroup_index_in_threadgroup);
    const int g = gqa_chunk * GQA_TG + g_local;
    const int lane = int(thread_index_in_simdgroup);
    const int tid = g_local * 32 + lane;
    const int nthreads = 32 * GQA_TG;
    const bool valid_head = (g < GQA);
    const int head = kvh * GQA + g;

    const int count = counts[row];
    const int per_part = (count + PARTS - 1) / PARTS;
    const int t0 = part * per_part;
    const int t1 = min(count, t0 + per_part);
    const float sc = scale_buf[0];

    float q_reg[PD];
    if (valid_head) {
        for (int i = 0; i < PD; ++i) {
            q_reg[i] = sc * float(queries[
                size_t(b) * queries_strides[0]
                + size_t(head) * queries_strides[1]
                + size_t(l) * queries_strides[2]
                + size_t(lane * PD + i) * queries_strides[3]]);
        }
    } else {
        for (int i = 0; i < PD; ++i) q_reg[i] = 0.0f;
    }

    float m = -INFINITY;
    float s = 0.0f;
    float o[PD];
    for (int i = 0; i < PD; ++i) o[i] = 0.0f;

    const auto tl = tokens + size_t(row) * size_t(MAX_TOKS);
    const long pad_b = long(pads[b]);
    const auto kbase = keys + size_t(b) * keys_strides[0]
        + size_t(kvh) * keys_strides[1] + size_t(pad_b) * keys_strides[2];
    const auto vbase = values + size_t(b) * values_strides[0]
        + size_t(kvh) * values_strides[1] + size_t(pad_b) * values_strides[2];

    for (int base = t0; base < t1; base += TT) {
        const int nt = min(TT, t1 - base);
        for (int e = tid; e < nt * D; e += nthreads) {
            const int j = e / D;
            const int d = e - j * D;
            const size_t tok = size_t(tl[base + j]);
            ks[e] = kbase[tok * keys_strides[2] + size_t(d) * keys_strides[3]];
            vs[e] = vbase[tok * values_strides[2] + size_t(d) * values_strides[3]];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_head) {
            float scs[TT];
            float cm = m;
            for (int j = 0; j < nt; ++j) {
                float dot = 0.0f;
                for (int i = 0; i < PD; ++i) {
                    dot = fma(q_reg[i], float(ks[j * D + lane * PD + i]), dot);
                }
                scs[j] = simd_sum(dot);
                cm = max(cm, scs[j]);
            }
            const float f = (m == -INFINITY) ? 0.0f : metal::fast::exp(m - cm);
            s *= f;
            for (int i = 0; i < PD; ++i) o[i] *= f;
            for (int j = 0; j < nt; ++j) {
                const float ex = metal::fast::exp(scs[j] - cm);
                s += ex;
                for (int i = 0; i < PD; ++i) {
                    o[i] = fma(ex, float(vs[j * D + lane * PD + i]), o[i]);
                }
            }
            m = cm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_head) {
        const size_t slot = (size_t(row) * uint(HEADS) + uint(head)) * uint(PARTS) + uint(part);
        if (lane == 0) {
            pm[slot] = m;
            ps[slot] = s;
        }
        for (int i = 0; i < PD; ++i) {
            po[slot * uint(D) + uint(lane * PD + i)] = o[i];
        }
    }
"#;

const SPARSE_GQA_COMBINE_SOURCE: &str = r#"
    // Grid: (B * L * HEADS * 32, 1, 1), TG: (32, 1, 1) -> out: [B, HEADS, L, D]
    constexpr int PD = D / 32;
    const int rh = int(threadgroup_position_in_grid.x);
    const int row = rh / HEADS;
    const int head = rh - row * HEADS;
    const int b = row / L;
    const int l = row - b * L;
    const int lane = int(thread_index_in_simdgroup);

    float m = -INFINITY;
    for (int p = 0; p < PARTS; ++p) {
        m = max(m, pm[size_t(rh) * PARTS + p]);
    }
    float s = 0.0f;
    float o[PD];
    for (int i = 0; i < PD; ++i) o[i] = 0.0f;
    for (int p = 0; p < PARTS; ++p) {
        const float mp = pm[size_t(rh) * PARTS + p];
        const float f = (mp == -INFINITY) ? 0.0f : metal::fast::exp(mp - m);
        s += f * ps[size_t(rh) * PARTS + p];
        for (int i = 0; i < PD; ++i) {
            o[i] += f * po[(size_t(rh) * PARTS + p) * uint(D) + uint(lane * PD + i)];
        }
    }
    const float inv = (s == 0.0f) ? 0.0f : (1.0f / s);
    const size_t out_base = (((size_t(b) * uint(HEADS) + uint(head)) * uint(L) + uint(l)) * uint(D));
    for (int i = 0; i < PD; ++i) {
        out[out_base + uint(lane * PD + i)] = static_cast<T>(o[i] * inv);
    }
"#;

static SPARSE_GQA_ATTEND_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();
static SPARSE_GQA_COMBINE_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_sparse_gqa_attend_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = SPARSE_GQA_ATTEND_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_sparse_gqa_attend",
            &["queries", "keys", "values", "tokens", "counts", "pads", "scale_buf"],
            &["po", "ps", "pm"],
            SPARSE_GQA_ATTEND_SOURCE,
            "",
            false, // reads strided KV cache directly without copying!
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_sparse_gqa_combine_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = SPARSE_GQA_COMBINE_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_sparse_gqa_combine",
            &["po", "ps", "pm"],
            &["out"],
            SPARSE_GQA_COMBINE_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Direct-index 2-launch Sparse GQA Attention kernel: indexes `keys`/`values`
/// directly via `token_indices` without any gather copy or dense boolean mask.
///
/// - `queries`: `[B, Hq, L, D]` (`F16`/`BF16`/`F32`, supports decode `L=1`, MTP verify `L<=8`, and prefill)
/// - `keys`, `values`: `[B, Hkv, kv_cap, D]` (`Hq % Hkv == 0`, supports GQA 1:1..16:1+)
/// - `token_indices`: `[B, L, M]` (`Int32`, selected KV positions per query row)
/// - `token_counts`: optional `[B, L]` (`Int32`) valid count per row (`None` => all `M` valid)
/// - `scale`: attention scale (`1 / sqrt(D)`)
/// - `left_pads`: optional `[B]` (`Int32`) left-padding offset per sequence for `BatchKvCache`
///
/// Returns `[B, Hq, L, D]` in `queries.dtype()`.
#[allow(non_snake_case)]
pub fn sparse_gqa_attention(
    queries: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    token_indices: &MlxArray,
    token_counts: Option<&MlxArray>,
    scale: f32,
    left_pads: Option<&MlxArray>,
) -> Result<MlxArray, MlxError> {
    let q_shape = queries.shape();
    let k_shape = keys.shape();
    let t_shape = token_indices.shape();
    if q_shape.len() != 4 || k_shape.len() != 4 || t_shape.len() != 3 {
        return Err(MlxError::ShapeMismatch(format!(
            "sparse_gqa_attention expects q=[B,Hq,L,D], k=[B,Hkv,T,D], idx=[B,L,M], got q={q_shape:?}, k={k_shape:?}, idx={t_shape:?}"
        )));
    }
    let (B, Hq, L, D) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let Hkv = k_shape[1];
    let M = t_shape[2];
    if k_shape[0] != B || k_shape[3] != D || Hq % Hkv != 0 || t_shape[0] != B || t_shape[1] != L {
        return Err(MlxError::ShapeMismatch(format!(
            "sparse_gqa_attention incompatible shapes: q={q_shape:?}, k={k_shape:?}, idx={t_shape:?}"
        )));
    }
    let gqa = Hq / Hkv;
    let dtype = queries.dtype();
    if B == 0 || L == 0 || M == 0 {
        return MlxArray::zeros(&[B, Hq, L, D], dtype);
    }

    let counts_arr = match token_counts {
        Some(c) => c.astype(Dtype::Int32)?.reshape(&[B * L])?,
        None => MlxArray::full(&[B * L], M as f32, Dtype::Int32)?,
    };
    let pads_arr = match left_pads {
        Some(p) => p.astype(Dtype::Int32)?.reshape(&[B])?,
        None => MlxArray::zeros(&[B], Dtype::Int32)?,
    };

    if metal_is_available()
        && D >= 32
        && D % 32 == 0
        && D <= 256
        && matches!(dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
    {
        let k_same = if keys.dtype() == dtype {
            keys.clone()
        } else {
            keys.astype(dtype)?
        };
        let v_same = if values.dtype() == dtype {
            values.clone()
        } else {
            values.astype(dtype)?
        };
        let tok_i32 = token_indices.astype(Dtype::Int32)?.contiguous()?;
        let counts_c = counts_arr.contiguous()?;
        let pads_c = pads_arr.contiguous()?;
        let scale_buf = MlxArray::from_slice_f32(&[scale], &[1])?;

        let parts = if M >= 256 {
            16
        } else if M >= 64 {
            8
        } else if M >= 16 {
            4
        } else {
            1
        };
        let tt = if dtype == Dtype::Float32 && D > 128 {
            4
        } else {
            8
        };
        let gqa_tg = gqa.min(16);
        let gqa_chunks = (gqa + gqa_tg - 1) / gqa_tg;
        let rows = B * L;

        let attend_k = get_sparse_gqa_attend_kernel()?;
        let p_outs = attend_k.apply(
            &[
                queries, &k_same, &v_same, &tok_i32, &counts_c, &pads_c, &scale_buf,
            ],
            &[
                &[rows * Hq, parts, D],
                &[rows * Hq, parts],
                &[rows * Hq, parts],
            ],
            &[Dtype::Float32, Dtype::Float32, Dtype::Float32],
            (Hkv * gqa_chunks * 32, rows * gqa_tg, parts),
            (32, gqa_tg, 1),
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("D", TemplateArg::Int(D)),
                ("L", TemplateArg::Int(L)),
                ("HEADS", TemplateArg::Int(Hq)),
                ("GQA", TemplateArg::Int(gqa)),
                ("GQA_TG", TemplateArg::Int(gqa_tg)),
                ("GQA_CHUNKS", TemplateArg::Int(gqa_chunks)),
                ("PARTS", TemplateArg::Int(parts)),
                ("TT", TemplateArg::Int(tt)),
                ("MAX_TOKS", TemplateArg::Int(M)),
            ],
            None,
            false,
        )?;
        let po = &p_outs[0];
        let ps = &p_outs[1];
        let pm = &p_outs[2];

        let combine_k = get_sparse_gqa_combine_kernel()?;
        let mut final_outs = combine_k.apply(
            &[po, ps, pm],
            &[&[B, Hq, L, D]],
            &[dtype],
            (rows * Hq * 32, 1, 1),
            (32, 1, 1),
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("D", TemplateArg::Int(D)),
                ("L", TemplateArg::Int(L)),
                ("HEADS", TemplateArg::Int(Hq)),
                ("PARTS", TemplateArg::Int(parts)),
            ],
            None,
            false,
        )?;
        return Ok(final_outs.pop().unwrap());
    }

    // Reference fallback for tiny D < 32 or non-Metal
    let kv_cap = k_shape[2];
    let pos_idx = MlxArray::arange(0.0, M as f64, 1.0, Dtype::Int32)?.reshape(&[1, 1, M])?;
    let valid_mask = ops::less(&pos_idx, &counts_arr.reshape(&[B, L, 1])?)?;
    let adj_tok = token_indices
        .astype(Dtype::Int32)?
        .add(&pads_arr.reshape(&[B, 1, 1])?)?;
    let safe_tok = ops::minimum(
        &ops::maximum(&adj_tok, &MlxArray::from_i32(0))?,
        &MlxArray::from_i32((kv_cap - 1).max(0)),
    )?;

    let mut batch_outs = Vec::with_capacity(B as usize);
    for b in 0..B {
        let mut row_outs = Vec::with_capacity(L as usize);
        for l in 0..L {
            let idx_row = safe_tok
                .slice_axis(0, b, b + 1)?
                .squeeze_axis(0)?
                .slice_axis(0, l, l + 1)?
                .squeeze_axis(0)?; // [M]
            let mask_row = valid_mask
                .slice_axis(0, b, b + 1)?
                .slice_axis(1, l, l + 1)?
                .reshape(&[1, 1, 1, M])?;
            let kb = keys.slice_axis(0, b, b + 1)?; // [1, Hkv, kv_cap, D]
            let vb = values.slice_axis(0, b, b + 1)?;
            let k_sel = ops::take_axis(&kb, &idx_row, 2)?; // [1, Hkv, M, D]
            let v_sel = ops::take_axis(&vb, &idx_row, 2)?;
            let q_row = queries.slice_axis(0, b, b + 1)?.slice_axis(2, l, l + 1)?; // [1, Hq, 1, D]
            let o_row = crate::fast::scaled_dot_product_attention(
                &q_row,
                &k_sel,
                &v_sel,
                scale,
                "array",
                Some(&mask_row),
                None,
            )?;
            row_outs.push(o_row);
        }
        let r_refs: Vec<&MlxArray> = row_outs.iter().collect();
        batch_outs.push(ops::concatenate(&r_refs, 2)?);
    }
    let b_refs: Vec<&MlxArray> = batch_outs.iter().collect();
    ops::concatenate(&b_refs, 0)
}
