//! High-performance Gated DeltaNet Metal kernels (P0-4 / Audio #5):
//! - [`fused_gdn_decode`]: single-launch decode integrating `decay = exp(neg_exp_a_log * softplus(a + dt_bias))`,
//!   `beta = sigmoid(b)`, state recurrence update, and output (`InT ∈ {F16, BF16, F32}`).
//! - [`fused_gdn_prefill_pipelined`]: software-pipelined TG-staged prefill kernel (`TB=12`,
//!   128t/TG, 4-step `q·S` reduce-scatter for `Dk=128`) and blocked-sequential TG-staged
//!   fallback (`TB=16/32`) eliminating O(L) unbuffered DRAM traffic (`3rd/omlx/.../gated_delta.py`).
//! - [`fused_gdn_replay_state`] & [`fused_gdn_verify_with_replay`]: MTP verify with deferred
//!   state commit and in-register replay, eliminating 300-480 MB/verify `state_trace` writes.

use std::cell::Cell;
use std::sync::OnceLock;

use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::fast::{MetalKernel, TemplateArg};
use crate::kernels::VerifyTree;
use crate::metallib::metal_is_available;
use crate::ops;
use crate::primitives::{
    GDN_FUSED_FLAG_DEFERRED, GDN_FUSED_FLAG_IS_TREE, GDN_FUSED_FLAG_SIGMOID_GATE,
    GDN_FUSED_FLAG_TILED_V_HEADS, GdnStepFusedOutputs, gdn_step_fused_prim,
};

thread_local! {
    static GDN_STEP_FUSED_DISPATCH_COUNT: Cell<u64> = const { Cell::new(0) };
}

/// Resets the thread-local dispatch counter for the single-launch Metal 3.2
/// `rumlx_gdn_step_fused_*` primitive.
pub fn reset_gdn_step_fused_dispatch_count() {
    GDN_STEP_FUSED_DISPATCH_COUNT.with(|c| c.set(0));
}

/// Returns how many times the compiled `rumlx_gdn_step_fused_*` primitive was
/// dispatched on the current thread since the last reset.
pub fn gdn_step_fused_dispatch_count() -> u64 {
    GDN_STEP_FUSED_DISPATCH_COUNT.with(Cell::get)
}

/// Dispatches the offline-compiled Metal 3.2 single-launch fused GDN step
/// (`metal/base/gdn_qsa_fused.metal` in `rumlx_mlx_base.metallib`), fusing:
/// `conv1d(K=4, linear or VerifyTree parent backtrack) + SiLU + Q/K/V split +
/// L2 norm + decay + beta + optional pending replay + delta-rule recurrence +
/// 1-centered RmsNormGated (Sigmoid or SiLU) + optional `tiled_v_heads` output
/// permutation `(h % ratio) * Hk + h / ratio`.
///
/// Never mutates any non-donated input buffer.
#[allow(non_snake_case, clippy::too_many_arguments)]
pub fn fused_gdn_step_single_launch(
    qkv: &MlxArray,
    z: &MlxArray,
    a: &MlxArray,
    b: &MlxArray,
    conv_w_f32: &MlxArray,
    conv_state_in: &MlxArray,
    a_scale_f32: &MlxArray,
    dt_bias_f32: &MlxArray,
    norm_w_f32: &MlxArray,
    state_in_f32: &MlxArray,
    num_k_heads: i32,
    num_v_heads: i32,
    key_head_dim: i32,
    value_head_dim: i32,
    rms_norm_eps: f32,
    output_gate_sigmoid: bool,
    tiled_v_heads: bool,
    deferred: bool,
    tree: Option<&VerifyTree>,
    pending_replay: Option<(&MlxArray, &MlxArray, &MlxArray, &MlxArray, i32)>,
) -> Result<GdnStepFusedOutputs, MlxError> {
    let qkv_shape = qkv.shape();
    if qkv_shape.len() != 3 {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_gdn_step_single_launch expects 3D qkv [B, L, conv_dim], got {qkv_shape:?}"
        )));
    }
    let L = qkv_shape[1];
    let in_dtype = qkv.dtype();
    if !matches!(in_dtype, Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32) {
        return Err(MlxError::InvalidArg(format!(
            "fused_gdn_step_single_launch unsupported dtype {in_dtype:?}"
        )));
    }
    if L <= 0 || L > 16 || (L > 8 && in_dtype == Dtype::Float32) {
        return Err(MlxError::InvalidArg(format!(
            "fused_gdn_step_single_launch unsupported L={L} for dtype {in_dtype:?}"
        )));
    }
    if key_head_dim <= 0
        || key_head_dim > 128
        || key_head_dim % 32 != 0
        || value_head_dim <= 0
        || value_head_dim > 128
        || value_head_dim % 32 != 0
        || num_v_heads % num_k_heads != 0
    {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_gdn_step_single_launch unsupported head geometry Hk={num_k_heads}, Hv={num_v_heads}, Dk={key_head_dim}, Dv={value_head_dim}"
        )));
    }

    let z_c = if z.dtype() == in_dtype {
        z.clone()
    } else {
        z.astype(in_dtype)?
    };
    let a_c = if a.dtype() == in_dtype {
        a.clone()
    } else {
        a.astype(in_dtype)?
    };
    let b_c = if b.dtype() == in_dtype {
        b.clone()
    } else {
        b.astype(in_dtype)?
    };
    let csi_c = if conv_state_in.dtype() == in_dtype {
        conv_state_in.clone()
    } else {
        conv_state_in.astype(in_dtype)?
    };
    let conv_w_c = if conv_w_f32.dtype() == Dtype::Float32 {
        conv_w_f32.clone()
    } else {
        conv_w_f32.astype(Dtype::Float32)?
    };
    let a_sc_c = if a_scale_f32.dtype() == Dtype::Float32 {
        a_scale_f32.clone()
    } else {
        a_scale_f32.astype(Dtype::Float32)?
    };
    let dt_c = if dt_bias_f32.dtype() == Dtype::Float32 {
        dt_bias_f32.clone()
    } else {
        dt_bias_f32.astype(Dtype::Float32)?
    };
    let nw_c = if norm_w_f32.dtype() == Dtype::Float32 {
        norm_w_f32.clone()
    } else {
        norm_w_f32.astype(Dtype::Float32)?
    };
    let st_c = if state_in_f32.dtype() == Dtype::Float32 {
        state_in_f32.clone()
    } else {
        state_in_f32.astype(Dtype::Float32)?
    };

    let (is_tree, parent_vec, anc_vec): (bool, Vec<i32>, Vec<u32>) = match tree {
        Some(t) => {
            t.validate(L as usize)?;
            let is_non_linear = !t.is_linear_chain();
            let mut p = t.parent[..t.valid_rows].to_vec();
            let mut a_m = t.ancestors[..t.valid_rows].to_vec();
            while p.len() < L as usize {
                let r = p.len();
                p.push(if r == 0 { -1 } else { (r - 1) as i32 });
                a_m.push(if r >= 31 { u32::MAX } else { (1u32 << (r + 1)) - 1 });
            }
            (is_non_linear, p, a_m)
        }
        None => {
            let chain = VerifyTree::chain(L as usize);
            (false, chain.parent, chain.ancestors)
        }
    };
    let tree_parent_arr = MlxArray::from_slice_i32(&parent_vec, &[L])?;
    let anc_u32_arr = MlxArray::from_slice_u32(&anc_vec, &[L])?;

    let (prev_k, prev_v, prev_decay, prev_beta, keep_steps) = match pending_replay {
        Some((pk, pv, pd, pb, keep)) if keep > 0 => (
            if pk.dtype() == in_dtype {
                pk.clone()
            } else {
                pk.astype(in_dtype)?
            },
            if pv.dtype() == in_dtype {
                pv.clone()
            } else {
                pv.astype(in_dtype)?
            },
            if pd.dtype() == Dtype::Float32 {
                pd.clone()
            } else {
                pd.astype(Dtype::Float32)?
            },
            if pb.dtype() == Dtype::Float32 {
                pb.clone()
            } else {
                pb.astype(Dtype::Float32)?
            },
            keep.min(pk.dim(1)),
        ),
        _ => {
            let dummy_t = MlxArray::zeros(&[1], in_dtype)?;
            let dummy_f = MlxArray::zeros(&[1], Dtype::Float32)?;
            (dummy_t.clone(), dummy_t, dummy_f.clone(), dummy_f, 0)
        }
    };

    let mut flags = 0u32;
    if output_gate_sigmoid {
        flags |= GDN_FUSED_FLAG_SIGMOID_GATE;
    }
    if tiled_v_heads {
        flags |= GDN_FUSED_FLAG_TILED_V_HEADS;
    }
    if is_tree {
        flags |= GDN_FUSED_FLAG_IS_TREE;
    }
    if deferred {
        flags |= GDN_FUSED_FLAG_DEFERRED;
    }

    let out = gdn_step_fused_prim(
        qkv,
        &z_c,
        &a_c,
        &b_c,
        &conv_w_c,
        &csi_c,
        &a_sc_c,
        &dt_c,
        &nw_c,
        &st_c,
        &tree_parent_arr,
        &anc_u32_arr,
        &prev_k,
        &prev_v,
        &prev_decay,
        &prev_beta,
        num_k_heads,
        num_v_heads,
        key_head_dim,
        value_head_dim,
        keep_steps,
        rms_norm_eps,
        flags,
    )?;
    GDN_STEP_FUSED_DISPATCH_COUNT.with(|c| c.set(c.get() + 1));
    Ok(out)
}

// ============================================================================
// Shared decay / beta helpers (precise softplus & overflow-safe sigmoid)
// ============================================================================

const GDN_DECAY_HEADER: &str = r#"
inline float gdn_softplus_f32(float x) {
    float hi = (x > 0.0f) ? x : 0.0f;
    float neg_abs = -metal::abs(x);
    float e = metal::precise::exp(neg_abs);
    float xp1 = 1.0f + e;
    float l1p = (xp1 == 1.0f) ? e : (e * metal::precise::log(xp1) / (xp1 - 1.0f));
    return hi + l1p;
}

inline float gdn_decay_f32(float a_val, float dt_bias_val, float neg_exp_a_log) {
    float sp = gdn_softplus_f32(a_val + dt_bias_val);
    return metal::precise::exp(neg_exp_a_log * sp);
}

inline float gdn_beta_f32(float b_val) {
    float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(b_val)));
    return (b_val < 0.0f) ? sy : (1.0f - sy);
}
"#;

// ============================================================================
// 1. Single-Launch Decode: `fused_gdn_decode` (decay + beta + recurrence + y)
// ============================================================================

const FUSED_GDN_DECODE_SOURCE: &str = r#"
    constexpr int NK = Dk / 32;
    const uint lane = thread_position_in_threadgroup.x;
    const uint n = thread_position_in_grid.z;
    const uint b_idx = n / uint(Hv);
    const uint hv = n % uint(Hv);
    const uint hk = hv / uint(Hv / Hk);
    const uint dv = thread_position_in_grid.y;

    const device float* s_in = state_in + ((size_t)n * uint(Dv) + dv) * uint(Dk) + lane * uint(NK);
    device float* s_out = state_out + ((size_t)n * uint(Dv) + dv) * uint(Dk) + lane * uint(NK);

    float st[NK];
    for (int i = 0; i < NK; ++i) {
        st[i] = s_in[i];
    }

    const size_t gate_idx = (size_t)b_idx * uint(Hv) + hv;
    const float gt = gdn_decay_f32(float(a[gate_idx]), float(dt_bias[hv]), float(neg_exp_a_log[hv]));
    const float bt = gdn_beta_f32(float(b[gate_idx]));

    const device InT* kp = k + ((size_t)b_idx * uint(Hk) + hk) * uint(Dk) + lane * uint(NK);
    const device InT* qp = q + ((size_t)b_idx * uint(Hk) + hk) * uint(Dk) + lane * uint(NK);

    float kv_mem = 0.0f;
    float kv[NK];
    for (int i = 0; i < NK; ++i) {
        kv[i] = float(kp[i]);
        st[i] *= gt;
        kv_mem += st[i] * kv[i];
    }
    kv_mem = simd_sum(kv_mem);

    const float v_val = float(v[((size_t)b_idx * uint(Hv) + hv) * uint(Dv) + dv]);
    const float delta = (v_val - kv_mem) * bt;

    float out = 0.0f;
    for (int i = 0; i < NK; ++i) {
        st[i] += kv[i] * delta;
        out += st[i] * float(qp[i]);
        s_out[i] = st[i];
    }
    out = simd_sum(out);

    if (lane == 0) {
        y[((size_t)b_idx * uint(Hv) + hv) * uint(Dv) + dv] = static_cast<InT>(out);
    }
"#;

static GDN_DECODE_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_gdn_decode_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = GDN_DECODE_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_fused_gdn_decode",
            &[
                "q",
                "k",
                "v",
                "a",
                "b",
                "neg_exp_a_log",
                "dt_bias",
                "state_in",
            ],
            &["y", "state_out"],
            FUSED_GDN_DECODE_SOURCE,
            GDN_DECAY_HEADER,
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Single-launch Gated DeltaNet decode step (`T = 1`) integrating decay computation
/// (`exp(neg_exp_a_log * softplus(a + dt_bias))`), `beta = sigmoid(b)`, associative
/// state update, and output projection in ONE Metal dispatch.
///
/// Shapes:
/// - `q`, `k`: `[B, 1, Hk, Dk]` (`F16`/`BF16`/`F32`)
/// - `v`: `[B, 1, Hv, Dv]` (`q.dtype()`)
/// - `a`, `b`: `[B, 1, Hv]` (raw pre-activation gate projections)
/// - `neg_exp_a_log`, `dt_bias`: `[Hv]` (`Float32`, precomputed at load time)
/// - `state`: `[B, Hv, Dv, Dk]` (`Float32`)
///
/// Returns `(y: [B, 1, Hv, Dv], new_state: [B, Hv, Dv, Dk])`.
#[allow(non_snake_case, clippy::too_many_arguments)]
pub fn fused_gdn_decode(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    a: &MlxArray,
    b: &MlxArray,
    neg_exp_a_log: &MlxArray,
    dt_bias: &MlxArray,
    state: &MlxArray,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let q_shape = q.shape();
    let v_shape = v.shape();
    if q_shape.len() != 4 || v_shape.len() != 4 || q_shape[1] != 1 {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_gdn_decode expects [B, 1, H, D], got q={q_shape:?}, v={v_shape:?}"
        )));
    }
    let (B, Hk, Dk) = (q_shape[0], q_shape[2], q_shape[3]);
    let (Hv, Dv) = (v_shape[2], v_shape[3]);
    let in_dtype = q.dtype();

    if Dk >= 32
        && Dk % 32 == 0
        && Hv % Hk == 0
        && metal_is_available()
        && matches!(in_dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
    {
        let kernel = get_gdn_decode_kernel()?;
        let k_c = if k.dtype() == in_dtype {
            k.clone()
        } else {
            k.astype(in_dtype)?
        };
        let v_c = if v.dtype() == in_dtype {
            v.clone()
        } else {
            v.astype(in_dtype)?
        };
        let a_f32 = a.astype(Dtype::Float32)?;
        let b_f32 = b.astype(Dtype::Float32)?;
        let neg_a_f32 = neg_exp_a_log.astype(Dtype::Float32)?;
        let dt_f32 = dt_bias.astype(Dtype::Float32)?;
        let st_f32 = state.astype(Dtype::Float32)?;
        let tg_y = Dv.clamp(1, 4);

        let outs = kernel.apply(
            &[q, &k_c, &v_c, &a_f32, &b_f32, &neg_a_f32, &dt_f32, &st_f32],
            &[&[B, 1, Hv, Dv], &[B, Hv, Dv, Dk]],
            &[in_dtype, Dtype::Float32],
            (32, Dv, B * Hv),
            (32, tg_y, 1),
            &[
                ("InT", TemplateArg::Dtype(in_dtype)),
                ("Dk", TemplateArg::Int(Dk)),
                ("Dv", TemplateArg::Int(Dv)),
                ("Hk", TemplateArg::Int(Hk)),
                ("Hv", TemplateArg::Int(Hv)),
            ],
            None,
            false,
        )?;
        let mut iter = outs.into_iter();
        return Ok((iter.next().unwrap(), iter.next().unwrap()));
    }

    // Fallback for tiny test shapes (`Dk < 32`)
    let a_f32 = a.astype(Dtype::Float32)?;
    let dt_f32 = dt_bias.astype(Dtype::Float32)?;
    let neg_a_f32 = neg_exp_a_log.astype(Dtype::Float32)?;
    let decay = neg_a_f32.mul(&ops::softplus(&a_f32.add(&dt_f32)?)?)?.exp()?;
    let beta = ops::sigmoid(&b.astype(Dtype::Float32)?)?;
    crate::kernels::fused_gated_delta_step(q, k, v, &decay, &beta, state)
}

// ============================================================================
// 2. Software-Pipelined & Blocked-Sequential Prefill Metal Kernels
// ============================================================================

/// Generates the unrolled software-pipelined `TB=12` prefill kernel body for
/// `Dk == 128, Dv % 16 == 0` (`3rd/omlx/omlx/custom_kernels/attention/gated_delta.py:625-859`).
fn build_pipelined_prefill_source() -> String {
    const TB: usize = 12;
    let load_vec = |arr: &str, dst: &str, t: &str| -> String {
        let mut s = String::new();
        for i in 0..4 {
            s.push_str(&format!(
                "{dst}[{i}] = float4(*(const threadgroup vec<InT, 4>*)(&{arr}[{t}][4 * (seg + 8 * {i})]));\n"
            ));
        }
        s
    };
    let reduce_q = |t: &str| -> String {
        format!(
            "{{\nfloat yq = pq_prev;\nyq += simd_shuffle_down(yq, 4);\nyq += simd_shuffle_down(yq, 2);\nyq += simd_shuffle_down(yq, 1);\nif (seg == 0) y_s[{t}][rg] = static_cast<InT>(yq);\n}}\n"
        )
    };
    let reduce_q4 = |s0: usize| -> String {
        format!(
            "{{\n\
const bool qb2 = (seg & 4) != 0, qb1 = (seg & 2) != 0;\n\
float qa = qb2 ? pq4[2] : pq4[0];\n\
float qb = qb2 ? pq4[3] : pq4[1];\n\
qa += simd_shuffle_xor(qb2 ? pq4[0] : pq4[2], 4);\n\
qb += simd_shuffle_xor(qb2 ? pq4[1] : pq4[3], 4);\n\
float qx = qb1 ? qb : qa;\n\
qx += simd_shuffle_xor(qb1 ? qa : qb, 2);\n\
qx += simd_shuffle_xor(qx, 1);\n\
if ((seg & 1) == 0) y_s[{s0} + (qb2 ? 2 : 0) + (qb1 ? 1 : 0)][rg] = static_cast<InT>(qx);\n\
}}\n"
        )
    };
    let pipe_step = |t_expr: &str, load_next_cond: Option<&str>, reduce_prev_mode: Option<usize>| -> String {
        let nxt = format!(
            "{}g_next = g_s[({t_expr}) + 1]; b_next = b_s[({t_expr}) + 1]; v_next = v_s[({t_expr}) + 1][rg];\n",
            load_vec("k_s", "k_next", &format!("({t_expr}) + 1"))
        );
        let mut code = String::from("{\nfloat4 kc[4];\nfor (int i = 0; i < 4; ++i) kc[i] = k_next[i];\nconst float gc = g_next, bc = b_next, vc = v_next;\n");
        if let Some(cond) = load_next_cond {
            if cond == "true" {
                code.push_str(&nxt);
            } else {
                code.push_str(&format!("if ({cond}) {{\n{nxt}}}\n"));
            }
        }
        code.push_str(
            "float2 a2 = 0.0f;\n\
for (int i = 0; i < 4; ++i) {\n\
    st[i] = st[i] * gc;\n\
    a2 = fma(st[i].xy, kc[i].xy, a2);\n\
    a2 = fma(st[i].zw, kc[i].zw, a2);\n\
}\n",
        );
        match reduce_prev_mode {
            None => {
                code.push_str(&format!("if (({t_expr}) > 0) {}", reduce_q(&format!("({t_expr}) - 1"))));
            }
            Some(s0) if s0 < TB => {
                code.push_str(&reduce_q4(s0));
            }
            Some(_) => {}
        }
        code.push_str("float p = a2.x + a2.y;\np += simd_shuffle_xor(p, 4);\np += simd_shuffle_xor(p, 2);\np += simd_shuffle_xor(p, 1);\nfloat4 qc[4];\n");
        code.push_str(&load_vec("q_s", "qc", t_expr));
        code.push_str(
            "const float delta = (vc - p) * bc;\n\
float2 o2 = 0.0f;\n\
for (int i = 0; i < 4; ++i) {\n\
    st[i] = fma(kc[i], float4(delta), st[i]);\n\
    o2 = fma(st[i].xy, qc[i].xy, o2);\n\
    o2 = fma(st[i].zw, qc[i].zw, o2);\n\
}\n",
        );
        if reduce_prev_mode.is_none() {
            code.push_str("pq_prev = o2.x + o2.y;\n}\n");
        } else {
            let slot = t_expr.parse::<usize>().unwrap() % 4;
            code.push_str(&format!("pq4[{slot}] = o2.x + o2.y;\n}}\n"));
        }
        code
    };

    let mut full_block = String::new();
    for t in 0..TB {
        let t_str = t.to_string();
        let load_cond = if t + 1 < TB { Some("true") } else { None };
        let red_mode = if t > 0 && t % 4 == 0 {
            Some(t - 4)
        } else {
            Some(TB) // sentinel: no reduce this step
        };
        full_block.push_str(&pipe_step(&t_str, load_cond, red_mode));
    }
    full_block.push_str(&reduce_q4(TB - 4));

    let tail_block = format!(
        "for (int t = 0; t < tt; ++t) {}{}",
        pipe_step("t", Some("t + 1 < tt"), None),
        reduce_q("tt - 1")
    );
    let first_operands = format!(
        "{}g_next = g_s[0]; b_next = b_s[0]; v_next = v_s[0][rg];\n",
        load_vec("k_s", "k_next", "0")
    );

    format!(
        r#"
    constexpr int TB = {TB};
    constexpr int DB = 16;
    constexpr int NT = 128;
    const int tid = thread_position_in_threadgroup.x;
    const int hv = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const int hk = hv / (Hv / Hk);
    const int dv0 = threadgroup_position_in_grid.x * DB;
    const int rg = tid / 8;
    const int seg = tid % 8;
    const int T = T_arr[0];

    threadgroup InT k_s[TB][Dk];
    threadgroup InT q_s[TB][Dk];
    threadgroup float v_s[TB][DB];
    threadgroup float g_s[TB];
    threadgroup float b_s[TB];
    threadgroup InT y_s[TB][DB];

    const size_t krow = (size_t)Hk * Dk;
    const size_t vrow = (size_t)Hv * Dv;
    const device InT* k_base = k + ((size_t)b * T * Hk + hk) * Dk;
    const device InT* q_base = q + ((size_t)b * T * Hk + hk) * Dk;
    const device InT* v_base = v + ((size_t)b * T * Hv + hv) * Dv + dv0;
    device InT* y_base = y + ((size_t)b * T * Hv + hv) * Dv + dv0;

    float4 st[4];
    {{
        const device float4* S_in = (const device float4*)(
            state_in + (((size_t)b * Hv + hv) * Dv + dv0 + rg) * Dk);
        for (int i = 0; i < 4; ++i) st[i] = S_in[seg + 8 * i];
    }}

    constexpr int KQ4 = TB * Dk / 4;
    constexpr int NKQ = (KQ4 + NT - 1) / NT;
    constexpr int V4 = TB * DB / 4;
    constexpr int NV = (V4 + NT - 1) / NT;
    vec<InT, 4> pk[NKQ];
    vec<InT, 4> pq[NKQ];
    vec<InT, 4> pv[NV];
    float pg = 0.0f, pb = 0.0f;
#define RUMLX_GDN_PIPE_FETCH(T0N) {{ \
        const int ttn = min(TB, T - (T0N)); \
        for (int j = 0; j < NKQ; ++j) {{ \
            const int p = tid + j * NT; \
            if (p < ttn * (Dk / 4)) {{ \
                const int r = p / (Dk / 4), c4 = p % (Dk / 4); \
                const size_t off = (size_t)((T0N) + r) * krow + 4 * c4; \
                pk[j] = *(const device vec<InT, 4>*)(k_base + off); \
                pq[j] = *(const device vec<InT, 4>*)(q_base + off); \
            }} \
        }} \
        for (int j = 0; j < NV; ++j) {{ \
            const int p = tid + j * NT; \
            if (p < ttn * (DB / 4)) {{ \
                const int r = p / (DB / 4), c4 = p % (DB / 4); \
                pv[j] = *(const device vec<InT, 4>*)(v_base + (size_t)((T0N) + r) * vrow + 4 * c4); \
            }} \
        }} \
        if (tid < ttn) {{ \
            pg = g[((size_t)b * T + (T0N) + tid) * Hv + hv]; \
            pb = beta[((size_t)b * T + (T0N) + tid) * Hv + hv]; \
        }} \
    }}
    RUMLX_GDN_PIPE_FETCH(0)

    float4 k_next[4];
    float g_next = 0.0f, b_next = 0.0f, v_next = 0.0f;
    float pq_prev = 0.0f;
    float pq4[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    for (int t0 = 0; t0 < T; t0 += TB) {{
        const int tt = min(TB, T - t0);
        for (int j = 0; j < NKQ; ++j) {{
            const int p = tid + j * NT;
            if (p < tt * (Dk / 4)) {{
                const int r = p / (Dk / 4), c4 = p % (Dk / 4);
                *(threadgroup vec<InT, 4>*)(&k_s[r][4 * c4]) = pk[j];
                *(threadgroup vec<InT, 4>*)(&q_s[r][4 * c4]) = pq[j];
            }}
        }}
        for (int j = 0; j < NV; ++j) {{
            const int p = tid + j * NT;
            if (p < tt * (DB / 4)) {{
                const int r = p / (DB / 4), c4 = p % (DB / 4);
                *(threadgroup float4*)(&v_s[r][4 * c4]) = float4(pv[j]);
            }}
        }}
        if (tid < tt) {{
            g_s[tid] = pg;
            b_s[tid] = pb;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t0 + TB < T) RUMLX_GDN_PIPE_FETCH(t0 + TB)
{first_operands}
        if (tt == TB) {{
{full_block}
        }} else {{
{tail_block}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int p = tid; p < tt * (DB / 4); p += NT) {{
            const int r = p / (DB / 4), c4 = p % (DB / 4);
            *(device vec<InT, 4>*)(y_base + (size_t)(t0 + r) * vrow + 4 * c4) =
                *(threadgroup vec<InT, 4>*)(&y_s[r][4 * c4]);
        }}
    }}
#undef RUMLX_GDN_PIPE_FETCH

    {{
        device float4* S_out = (device float4*)(
            state_out + (((size_t)b * Hv + hv) * Dv + dv0 + rg) * Dk);
        for (int i = 0; i < 4; ++i) S_out[seg + 8 * i] = st[i];
    }}
"#
    )
}

const BLOCKED_SEQ_PREFILL_SOURCE: &str = r#"
    constexpr int DB = 32;
    const int tid = thread_position_in_threadgroup.x;
    const int hv = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const int hk = hv / (Hv / Hk);
    const int dv0 = threadgroup_position_in_grid.x * DB;
    const int dv = tid / 8;
    const int seg = tid % 8;
    const int T = T_arr[0];
    constexpr int N_SEG = Dk / 8;
    const int d0 = seg * N_SEG;

    threadgroup InT k_s[TB][Dk];
    threadgroup InT q_s[TB][Dk];
    threadgroup InT v_s[TB][DB];
    threadgroup float g_s[TB];
    threadgroup float b_s[TB];

    const device InT* k_base = k + ((size_t)b * T * Hk + hk) * Dk;
    const device InT* q_base = q + ((size_t)b * T * Hk + hk) * Dk;
    const device InT* v_base = v + ((size_t)b * T * Hv + hv) * Dv + dv0;
    device InT* y_base = y + ((size_t)b * T * Hv + hv) * Dv + dv0;
    const size_t krow = (size_t)Hk * Dk;
    const size_t vrow = (size_t)Hv * Dv;

    float st[N_SEG];
    {
        const device float* S_in = state_in + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0;
        for (int i = 0; i < N_SEG; ++i) st[i] = S_in[i];
    }

    for (int t0 = 0; t0 < T; t0 += TB) {
        const int tt = min(TB, T - t0);
        for (int p = tid; p < tt * Dk; p += 256) {
            const int r = p / Dk, d = p % Dk;
            k_s[r][d] = k_base[(size_t)(t0 + r) * krow + d];
            q_s[r][d] = q_base[(size_t)(t0 + r) * krow + d];
        }
        for (int p = tid; p < tt * DB; p += 256) {
            const int r = p / DB, d = p % DB;
            v_s[r][d] = v_base[(size_t)(t0 + r) * vrow + d];
        }
        for (int p = tid; p < tt; p += 256) {
            g_s[p] = g[((size_t)b * T + t0 + p) * Hv + hv];
            b_s[p] = beta[((size_t)b * T + t0 + p) * Hv + hv];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int t = 0; t < tt; ++t) {
            const float gt = g_s[t];
            const float bt = b_s[t];
            float p_dot = 0.0f;
            float kf[N_SEG];
            for (int i = 0; i < N_SEG; ++i) {
                kf[i] = float(k_s[t][d0 + i]);
                st[i] *= gt;
                p_dot += st[i] * kf[i];
            }
            p_dot += simd_shuffle_xor(p_dot, 4);
            p_dot += simd_shuffle_xor(p_dot, 2);
            p_dot += simd_shuffle_xor(p_dot, 1);
            const float delta = (float(v_s[t][dv]) - p_dot) * bt;

            float out = 0.0f;
            for (int i = 0; i < N_SEG; ++i) {
                st[i] += kf[i] * delta;
                out += st[i] * float(q_s[t][d0 + i]);
            }
            out += simd_shuffle_xor(out, 4);
            out += simd_shuffle_xor(out, 2);
            out += simd_shuffle_xor(out, 1);
            if (seg == 0) {
                y_base[(size_t)(t0 + t) * vrow + dv] = static_cast<InT>(out);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    {
        device float* S_out = state_out + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0;
        for (int i = 0; i < N_SEG; ++i) S_out[i] = st[i];
    }
"#;

static GDN_PIPELINED_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();
static GDN_BLOCKED_SEQ_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_gdn_pipelined_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = GDN_PIPELINED_KERNEL.get_or_init(|| {
        let src = build_pipelined_prefill_source();
        MetalKernel::new(
            "rumlx_gdn_pipelined_tb12",
            &["q", "k", "v", "g", "beta", "state_in", "T_arr"],
            &["y", "state_out"],
            &src,
            "using namespace metal;\n",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_gdn_blocked_seq_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = GDN_BLOCKED_SEQ_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_gdn_blocked_seq",
            &["q", "k", "v", "g", "beta", "state_in", "T_arr"],
            &["y", "state_out"],
            BLOCKED_SEQ_PREFILL_SOURCE,
            "using namespace metal;\n",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Software-pipelined / TG-staged chunked Gated DeltaNet prefill kernel.
///
/// - For `Dk == 128 && Dv % 16 == 0`: runs the 128-thread/TG software-pipelined
///   `TB=12` kernel (`rumlx_gdn_pipelined_tb12`) with register prefetch and 4-step
///   `q·S` reduce-scatter overlapping decay/FMA.
/// - For other `Dk % 32 == 0 && Dv % 32 == 0 && Dk <= 256`: runs the 256-thread/TG
///   TG-staged blocked-sequential kernel (`TB=16` for F32, `TB=32` for F16/BF16).
/// - Falls back to [`crate::kernels::fused_gated_delta_step`] for other shapes.
#[allow(non_snake_case)]
pub fn fused_gdn_prefill_pipelined(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    decay: &MlxArray,
    beta: &MlxArray,
    state: &MlxArray,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let q_shape = q.shape();
    let v_shape = v.shape();
    if q_shape.len() != 4 || v_shape.len() != 4 {
        return Err(MlxError::ShapeMismatch(format!(
            "fused_gdn_prefill_pipelined expects 4D q={q_shape:?}, v={v_shape:?}"
        )));
    }
    let (B, T, Hk, Dk) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let (Hv, Dv) = (v_shape[2], v_shape[3]);
    let in_dtype = q.dtype();

    if T == 0 {
        return Ok((MlxArray::zeros(&[B, 0, Hv, Dv], in_dtype)?, state.clone()));
    }

    if metal_is_available()
        && Hv % Hk == 0
        && matches!(in_dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
    {
        let k_c = if k.dtype() == in_dtype {
            k.clone()
        } else {
            k.astype(in_dtype)?
        };
        let v_c = if v.dtype() == in_dtype {
            v.clone()
        } else {
            v.astype(in_dtype)?
        };
        let g_f32 = decay.astype(Dtype::Float32)?;
        let b_f32 = beta.astype(Dtype::Float32)?;
        let st_f32 = state.astype(Dtype::Float32)?;
        let t_arr = MlxArray::from_slice_i32(&[T], &[1])?;

        if Dk == 128 && Dv % 16 == 0 {
            let kernel = get_gdn_pipelined_kernel()?;
            let outs = kernel.apply(
                &[q, &k_c, &v_c, &g_f32, &b_f32, &st_f32, &t_arr],
                &[&[B, T, Hv, Dv], &[B, Hv, Dv, Dk]],
                &[in_dtype, Dtype::Float32],
                (128 * (Dv / 16), Hv, B),
                (128, 1, 1),
                &[
                    ("InT", TemplateArg::Dtype(in_dtype)),
                    ("Dk", TemplateArg::Int(Dk)),
                    ("Dv", TemplateArg::Int(Dv)),
                    ("Hk", TemplateArg::Int(Hk)),
                    ("Hv", TemplateArg::Int(Hv)),
                ],
                None,
                false,
            )?;
            let mut iter = outs.into_iter();
            return Ok((iter.next().unwrap(), iter.next().unwrap()));
        }

        if Dk >= 32 && Dk % 32 == 0 && Dk <= 256 && Dv % 32 == 0 {
            let tb = if in_dtype == Dtype::Float32 { 16 } else { 32 };
            let kernel = get_gdn_blocked_seq_kernel()?;
            let outs = kernel.apply(
                &[q, &k_c, &v_c, &g_f32, &b_f32, &st_f32, &t_arr],
                &[&[B, T, Hv, Dv], &[B, Hv, Dv, Dk]],
                &[in_dtype, Dtype::Float32],
                (256 * (Dv / 32), Hv, B),
                (256, 1, 1),
                &[
                    ("InT", TemplateArg::Dtype(in_dtype)),
                    ("TB", TemplateArg::Int(tb)),
                    ("Dk", TemplateArg::Int(Dk)),
                    ("Dv", TemplateArg::Int(Dv)),
                    ("Hk", TemplateArg::Int(Hk)),
                    ("Hv", TemplateArg::Int(Hv)),
                ],
                None,
                false,
            )?;
            let mut iter = outs.into_iter();
            return Ok((iter.next().unwrap(), iter.next().unwrap()));
        }
    }

    crate::kernels::fused_gated_delta_step(q, k, v, decay, beta, state)
}

// ============================================================================
// 3. MTP Verify Deferred State Replay & Fused Replay+Verify Kernels
// ============================================================================

const GDN_REPLAY_STATE_SOURCE: &str = r#"
    constexpr int NK = Dk / 32;
    const uint lane = thread_position_in_threadgroup.x;
    const uint n = thread_position_in_grid.z;
    const uint b_idx = n / uint(Hv);
    const uint hv = n % uint(Hv);
    const uint hk = hv / uint(Hv / Hk);
    const uint dv = thread_position_in_grid.y;
    const int keep = keep_arr[0];
    const int P = P_arr[0];

    const device float* s_in = state_in + ((size_t)n * uint(Dv) + dv) * uint(Dk) + lane * uint(NK);
    device float* s_out = state_out + ((size_t)n * uint(Dv) + dv) * uint(Dk) + lane * uint(NK);
    float st[NK];
    for (int i = 0; i < NK; ++i) st[i] = s_in[i];

    for (int t = 0; t < keep; ++t) {
        const float gt = float(decay[((size_t)b_idx * P + t) * Hv + hv]);
        const float bt = float(beta[((size_t)b_idx * P + t) * Hv + hv]);
        const device InT* kp = k + (((size_t)b_idx * P + t) * Hk + hk) * Dk + lane * NK;
        float kv_mem = 0.0f;
        float kv[NK];
        for (int i = 0; i < NK; ++i) {
            kv[i] = float(kp[i]);
            st[i] *= gt;
            kv_mem += st[i] * kv[i];
        }
        kv_mem = simd_sum(kv_mem);
        const float v_val = float(v[(((size_t)b_idx * P + t) * Hv + hv) * Dv + dv]);
        const float delta = (v_val - kv_mem) * bt;
        for (int i = 0; i < NK; ++i) {
            st[i] += kv[i] * delta;
        }
    }
    for (int i = 0; i < NK; ++i) s_out[i] = st[i];
"#;

const GDN_VERIFY_WITH_REPLAY_SOURCE: &str = r#"
    constexpr int NK = Dk / 32;
    const uint lane = thread_position_in_threadgroup.x;
    const uint n = thread_position_in_grid.z;
    const uint b_idx = n / uint(Hv);
    const uint hv = n % uint(Hv);
    const uint hk = hv / uint(Hv / Hk);
    const uint dv = thread_position_in_grid.y;
    const int keep = meta[0];
    const int P = meta[1];
    const int T = meta[2];

    const device float* s_in = state_in + ((size_t)n * uint(Dv) + dv) * uint(Dk) + lane * uint(NK);
    device float* s_committed = committed_state + ((size_t)n * uint(Dv) + dv) * uint(Dk) + lane * uint(NK);
    float st[NK];
    for (int i = 0; i < NK; ++i) st[i] = s_in[i];

    // 1. In-register replay of previously accepted verify steps
    for (int t = 0; t < keep; ++t) {
        const float gt = float(p_decay[((size_t)b_idx * P + t) * Hv + hv]);
        const float bt = float(p_beta[((size_t)b_idx * P + t) * Hv + hv]);
        const device InT* kp = p_k + (((size_t)b_idx * P + t) * Hk + hk) * Dk + lane * NK;
        float kv_mem = 0.0f;
        float kv[NK];
        for (int i = 0; i < NK; ++i) {
            kv[i] = float(kp[i]);
            st[i] *= gt;
            kv_mem += st[i] * kv[i];
        }
        kv_mem = simd_sum(kv_mem);
        const float v_val = float(p_v[(((size_t)b_idx * P + t) * Hv + hv) * Dv + dv]);
        const float delta = (v_val - kv_mem) * bt;
        for (int i = 0; i < NK; ++i) {
            st[i] += kv[i] * delta;
        }
    }
    // Persist the committed base state for the new verify window (no trace needed!)
    for (int i = 0; i < NK; ++i) s_committed[i] = st[i];

    // 2. Run new verify window in registers without writing per-step state_trace
    for (int t = 0; t < T; ++t) {
        const float gt = float(decay[((size_t)b_idx * T + t) * Hv + hv]);
        const float bt = float(beta[((size_t)b_idx * T + t) * Hv + hv]);
        const device InT* kp = k + (((size_t)b_idx * T + t) * Hk + hk) * Dk + lane * NK;
        const device InT* qp = q + (((size_t)b_idx * T + t) * Hk + hk) * Dk + lane * NK;
        float kv_mem = 0.0f;
        float kv[NK];
        for (int i = 0; i < NK; ++i) {
            kv[i] = float(kp[i]);
            st[i] *= gt;
            kv_mem += st[i] * kv[i];
        }
        kv_mem = simd_sum(kv_mem);
        const float v_val = float(v[(((size_t)b_idx * T + t) * Hv + hv) * Dv + dv]);
        const float delta = (v_val - kv_mem) * bt;
        float out = 0.0f;
        for (int i = 0; i < NK; ++i) {
            st[i] += kv[i] * delta;
            out += st[i] * float(qp[i]);
        }
        out = simd_sum(out);
        if (lane == 0) {
            y[(((size_t)b_idx * T + t) * Hv + hv) * Dv + dv] = static_cast<InT>(out);
        }
    }
"#;

static GDN_REPLAY_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();
static GDN_VERIFY_REPLAY_KERNEL: OnceLock<Result<MetalKernel, String>> = OnceLock::new();

fn get_gdn_replay_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = GDN_REPLAY_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_gdn_replay_state",
            &["state_in", "k", "v", "decay", "beta", "keep_arr", "P_arr"],
            &["state_out"],
            GDN_REPLAY_STATE_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

fn get_gdn_verify_replay_kernel() -> Result<&'static MetalKernel, MlxError> {
    let entry = GDN_VERIFY_REPLAY_KERNEL.get_or_init(|| {
        MetalKernel::new(
            "rumlx_gdn_verify_with_replay",
            &[
                "state_in", "p_k", "p_v", "p_decay", "p_beta", "q", "k", "v", "decay", "beta",
                "meta",
            ],
            &["y", "committed_state"],
            GDN_VERIFY_WITH_REPLAY_SOURCE,
            "",
            true,
            false,
        )
        .map_err(|e| e.to_string())
    });
    entry.as_ref().map_err(|msg| MlxError::CApi(msg.clone()))
}

/// Replays the first `keep_steps` tokens of `(k, v, decay, beta)` onto `base_state`
/// to materialize the committed DeltaNet recurrent state (used for MTP deferred commit).
#[allow(non_snake_case)]
pub fn fused_gdn_replay_state(
    base_state: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    decay: &MlxArray,
    beta: &MlxArray,
    keep_steps: i32,
) -> Result<MlxArray, MlxError> {
    if keep_steps <= 0 {
        return Ok(base_state.clone());
    }
    let k_shape = k.shape();
    let v_shape = v.shape();
    let (B, P, Hk, Dk) = (k_shape[0], k_shape[1], k_shape[2], k_shape[3]);
    let (Hv, Dv) = (v_shape[2], v_shape[3]);
    let keep = keep_steps.min(P);
    let in_dtype = k.dtype();

    if Dk >= 32
        && Dk % 32 == 0
        && Hv % Hk == 0
        && metal_is_available()
        && matches!(in_dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
    {
        let kernel = get_gdn_replay_kernel()?;
        let v_c = if v.dtype() == in_dtype {
            v.clone()
        } else {
            v.astype(in_dtype)?
        };
        let d_f32 = decay.astype(Dtype::Float32)?;
        let b_f32 = beta.astype(Dtype::Float32)?;
        let st_f32 = base_state.astype(Dtype::Float32)?;
        let keep_arr = MlxArray::from_slice_i32(&[keep], &[1])?;
        let p_arr = MlxArray::from_slice_i32(&[P], &[1])?;
        let tg_y = Dv.clamp(1, 4);
        let mut outs = kernel.apply(
            &[&st_f32, k, &v_c, &d_f32, &b_f32, &keep_arr, &p_arr],
            &[&[B, Hv, Dv, Dk]],
            &[Dtype::Float32],
            (32, Dv, B * Hv),
            (32, tg_y, 1),
            &[
                ("InT", TemplateArg::Dtype(in_dtype)),
                ("Dk", TemplateArg::Int(Dk)),
                ("Dv", TemplateArg::Int(Dv)),
                ("Hk", TemplateArg::Int(Hk)),
                ("Hv", TemplateArg::Int(Hv)),
            ],
            None,
            false,
        )?;
        return Ok(outs.pop().unwrap());
    }

    // Fallback via ops recurrence on prefix slice `0..keep`
    let k_sub = k.slice_axis(1, 0, keep)?;
    let v_sub = v.slice_axis(1, 0, keep)?;
    let d_sub = decay.slice_axis(1, 0, keep)?;
    let b_sub = beta.slice_axis(1, 0, keep)?;
    let q_dummy = MlxArray::zeros(&k_sub.shape(), in_dtype)?;
    let (_, st, _) = crate::kernels::gated_delta_recurrence_ops(
        &q_dummy, &k_sub, &v_sub, &d_sub, &b_sub, base_state, false,
    )?;
    Ok(st)
}

/// Fuses in-register replay of `keep_steps` previously accepted draft tokens with
/// the new verify window `[B, T, ...]`, emitting `(y, committed_state)` WITHOUT
/// allocating or writing any `[B, T, Hv, Dv, Dk]` `state_trace` buffer!
#[allow(non_snake_case, clippy::too_many_arguments)]
pub fn fused_gdn_verify_with_replay(
    base_state: &MlxArray,
    prev_k: &MlxArray,
    prev_v: &MlxArray,
    prev_decay: &MlxArray,
    prev_beta: &MlxArray,
    keep_steps: i32,
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    decay: &MlxArray,
    beta: &MlxArray,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let q_shape = q.shape();
    let v_shape = v.shape();
    let (B, T, Hk, Dk) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let (Hv, Dv) = (v_shape[2], v_shape[3]);
    let P = prev_k.dim(1);
    let in_dtype = q.dtype();

    if Dk >= 32
        && Dk % 32 == 0
        && Hv % Hk == 0
        && metal_is_available()
        && matches!(in_dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
    {
        let kernel = get_gdn_verify_replay_kernel()?;
        let pk_c = prev_k.astype(in_dtype)?;
        let pv_c = prev_v.astype(in_dtype)?;
        let pd_f32 = prev_decay.astype(Dtype::Float32)?;
        let pb_f32 = prev_beta.astype(Dtype::Float32)?;
        let k_c = k.astype(in_dtype)?;
        let v_c = v.astype(in_dtype)?;
        let d_f32 = decay.astype(Dtype::Float32)?;
        let b_f32 = beta.astype(Dtype::Float32)?;
        let st_f32 = base_state.astype(Dtype::Float32)?;
        let meta = MlxArray::from_slice_i32(&[keep_steps.min(P), P, T], &[3])?;
        let tg_y = Dv.clamp(1, 4);

        let outs = kernel.apply(
            &[
                &st_f32, &pk_c, &pv_c, &pd_f32, &pb_f32, q, &k_c, &v_c, &d_f32, &b_f32, &meta,
            ],
            &[&[B, T, Hv, Dv], &[B, Hv, Dv, Dk]],
            &[in_dtype, Dtype::Float32],
            (32, Dv, B * Hv),
            (32, tg_y, 1),
            &[
                ("InT", TemplateArg::Dtype(in_dtype)),
                ("Dk", TemplateArg::Int(Dk)),
                ("Dv", TemplateArg::Int(Dv)),
                ("Hk", TemplateArg::Int(Hk)),
                ("Hv", TemplateArg::Int(Hv)),
            ],
            None,
            false,
        )?;
        let mut iter = outs.into_iter();
        return Ok((iter.next().unwrap(), iter.next().unwrap()));
    }

    // Fallback: replay state then run regular fused step
    let committed = fused_gdn_replay_state(
        base_state, prev_k, prev_v, prev_decay, prev_beta, keep_steps,
    )?;
    let (y, _) = crate::kernels::fused_gated_delta_step(q, k, v, decay, beta, &committed)?;
    Ok((y, committed))
}
