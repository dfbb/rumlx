// Baseline Metal 3.2 fused GDN single-launch step and QSA prep/verify SDPA
// kernels compiled offline into `rumlx_mlx_base.metallib` with
// `-std=metal3.2 -mmacosx-version-min=15.0` (compatible with M1–M6, NAX-free).
//
// Contains:
//   1. `rumlx_gdn_step_fused_l8_{bf16,fp16,f32}` & `_l16_{bf16,fp16}`:
//      Single-launch fused GDN step:
//      conv1d(K=4, linear or VerifyTree parent backtrack) + SiLU + Q/K/V split +
//      L2 norm + decay (`a_scale * softplus(a + dt_bias)`) + beta (`sigmoid(b)`) +
//      in-register pending replay + delta-rule recurrence (linear scan or exact
//      VerifyTree backward transform) + 1-centered RmsNormGated (Sigmoid or SiLU) +
//      optional `tiled_v_heads` output permutation `(h % ratio) * Hk + h / ratio`.
//      Never mutates any non-donated input buffer; zero divergent barriers.
//   2. `rumlx_qsa_prep_qk_mrope_{bf16,fp16,f32}`:
//      Single-launch Q/K RMSNorm + optional gate split + partial NeoX RoPE
//      (1D positions/offset) or 3D M-RoPE (cos/sin) + transpose [B,H,S,D].
//   3. `rumlx_qsa_verify_sdpa_{1pass,pass1,pass2}_{bf16,fp16,f32}`:
//      Zero-copy strided KV cache SDPA with inline causal or 32-bit VerifyTree
//      `ancestors_mask` sibling masking.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// ============================================================================
// Shared Numeric Helpers
// ============================================================================

inline float gdn_sigmoid_f32(float x) {
  float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
  return (x < 0.0f) ? sy : (1.0f - sy);
}

inline float gdn_silu_f32(float x) {
  return x * gdn_sigmoid_f32(x);
}

inline float gdn_softplus_f32(float x) {
  float hi = (x > 0.0f) ? x : 0.0f;
  float e = metal::precise::exp(-metal::abs(x));
  float xp1 = 1.0f + e;
  float l1p = (xp1 == 1.0f) ? e : (e * metal::precise::log(xp1) / (xp1 - 1.0f));
  return hi + l1p;
}

inline float gdn_decay_f32(float a_val, float dt_bias_val, float a_scale) {
  float sp = gdn_softplus_f32(a_val + dt_bias_val);
  return metal::precise::exp(a_scale * sp);
}

// ============================================================================
// 1. Single-Launch Fused GDN Step (`rumlx_gdn_step_fused_*`)
// ============================================================================

constant uint GDN_FLAG_SIGMOID_GATE = 1u << 0;
constant uint GDN_FLAG_TILED_V_HEADS = 1u << 1;
constant uint GDN_FLAG_IS_TREE = 1u << 2;
constant uint GDN_FLAG_DEFERRED = 1u << 3;

struct GdnFusedParams {
  int32_t B;
  int32_t L;
  int32_t Hk;
  int32_t Hv;
  int32_t Dk;
  int32_t Dv;
  int32_t conv_dim;
  int32_t keep_steps;
  int32_t prev_P;
  float rms_norm_eps;
  uint32_t flags;
  uint32_t _pad;
};

template <typename T>
inline float gdn_conv4_silu(
    const device T* tap0,
    const device T* tap1,
    const device T* tap2,
    const device T* tap3,
    const device float* conv_w,
    int ch) {
  const size_t w_off = size_t(ch) * 4u;
  float acc = float(tap0[ch]) * conv_w[w_off + 0u]
            + float(tap1[ch]) * conv_w[w_off + 1u]
            + float(tap2[ch]) * conv_w[w_off + 2u]
            + float(tap3[ch]) * conv_w[w_off + 3u];
  return gdn_silu_f32(acc);
}

template <typename T, typename StoreT, int MAX_L>
struct GdnSharedMem {
  // For MAX_L==8, StoreT==float so z_trans aliases q directly (4 KB).
  // For MAX_L==16 (bf16/fp16), StoreT==T (2 B), so z_trans (8 KB) overlays q+k (4+4 KB).
  union {
    struct {
      StoreT q[MAX_L * 128];
      StoreT k[MAX_L * 128];
    } qk;
    float z_trans[MAX_L * 128];
  } u;
  StoreT v[MAX_L * 128];
  float y[MAX_L * 128];
  float coeffs[MAX_L * MAX_L];
  float decay[MAX_L];
  float beta[MAX_L];
  uint paths[MAX_L];
};

template <typename T, typename StoreT, int MAX_L>
kernel void rumlx_gdn_step_fused_impl(
    const device T* qkv [[buffer(0)]],
    const device T* z [[buffer(1)]],
    const device T* a [[buffer(2)]],
    const device T* b [[buffer(3)]],
    const device float* conv_w [[buffer(4)]],
    const device T* conv_state_in [[buffer(5)]],
    const device float* a_scale [[buffer(6)]],
    const device float* dt_bias [[buffer(7)]],
    const device float* norm_w [[buffer(8)]],
    const device float* state_in [[buffer(9)]],
    const device int* tree_parent [[buffer(10)]],
    const device uint* tree_ancestors [[buffer(11)]],
    const device float* prev_k [[buffer(12)]],
    const device float* prev_v [[buffer(13)]],
    const device float* prev_decay [[buffer(14)]],
    const device float* prev_beta [[buffer(15)]],
    device T* gated_out [[buffer(16)]],
    device float* state_out [[buffer(17)]],
    device T* conv_state_out [[buffer(18)]],
    device float* step_k [[buffer(19)]],
    device float* step_v [[buffer(20)]],
    device float* step_decay [[buffer(21)]],
    device float* step_beta [[buffer(22)]],
    constant GdnFusedParams& params [[buffer(23)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]) {
  const int hv = int(tg_pos.x);
  const int b_idx = int(tg_pos.y);
  const uint lane = lid.x;
  const uint sg = lid.y; // 0..7 (8 simdgroups = 256 threads)

  const int L = params.L;
  const int Hk = params.Hk;
  const int Hv = params.Hv;
  const int Dk = params.Dk;
  const int Dv = params.Dv;
  const int conv_dim = params.conv_dim;
  const int ratio = Hv / Hk;
  const int hk = hv / ratio;
  const bool shared_writer = (hv % ratio) == 0;
  const int nk = Dk / 32;
  const int nv = Dv / 32;

  const bool sigmoid_gate = (params.flags & GDN_FLAG_SIGMOID_GATE) != 0u;
  const bool tiled_v_heads = (params.flags & GDN_FLAG_TILED_V_HEADS) != 0u;
  const bool is_tree = (params.flags & GDN_FLAG_IS_TREE) != 0u;
  const bool deferred = (params.flags & GDN_FLAG_DEFERRED) != 0u;

  const int key_dim = Hk * Dk;
  const int q_ch_off = hk * Dk;
  const int k_ch_off = key_dim + hk * Dk;
  const int v_ch_off = 2 * key_dim + hv * Dv;

  const device T* qkv_b = qkv + size_t(b_idx) * size_t(L) * size_t(conv_dim);
  const device T* c_in_b = conv_state_in + size_t(b_idx) * 3u * size_t(conv_dim);
  device T* c_out_b = conv_state_out + size_t(b_idx) * 3u * size_t(conv_dim);

  threadgroup GdnSharedMem<T, StoreT, MAX_L> sm;

  // --------------------------------------------------------------------------
  // Phase 0: Write updated conv_state_out [B, 3, conv_dim] (non-overlapping)
  // --------------------------------------------------------------------------
  if (sg < 3u) {
    const int s = int(sg);
    const device T* src_row;
    if (is_tree) {
      // Preserve pre-tree committed conv state until accepted path is committed.
      src_row = c_in_b + size_t(s) * size_t(conv_dim);
    } else {
      const int combined_idx = L + s;
      if (combined_idx < 3) {
        src_row = c_in_b + size_t(combined_idx) * size_t(conv_dim);
      } else {
        src_row = qkv_b + size_t(combined_idx - 3) * size_t(conv_dim);
      }
    }
    device T* dst_row = c_out_b + size_t(s) * size_t(conv_dim);
    for (int i = 0; i < nv; ++i) {
      const int ch = v_ch_off + int(lane) * nv + i;
      dst_row[ch] = src_row[ch];
    }
    if (shared_writer) {
      for (int i = 0; i < nk; ++i) {
        const int d = int(lane) * nk + i;
        dst_row[q_ch_off + d] = src_row[q_ch_off + d];
        dst_row[k_ch_off + d] = src_row[k_ch_off + d];
      }
    }
  }

  // --------------------------------------------------------------------------
  // Phase 1: Conv1d(K=4) + SiLU + Q/K L2 Norm + Decay + Beta
  // --------------------------------------------------------------------------
  const float hv_a_scale = a_scale[hv];
  const float hv_dt_bias = dt_bias[hv];
  const float q_extra_scale = metal::precise::rsqrt(float(Dk));

  for (int t = int(sg); t < L; t += 8) {
    const int r3 = t;
    const int r2 = tree_parent[r3];
    const int r1 = (r2 >= 0) ? tree_parent[r2] : -1;
    const int r0 = (r1 >= 0) ? tree_parent[r1] : -1;

    const device T* tap0;
    const device T* tap1;
    const device T* tap2;
    const device T* tap3 = qkv_b + size_t(r3) * size_t(conv_dim);
    if (r2 < 0) {
      tap0 = c_in_b + 0u * size_t(conv_dim);
      tap1 = c_in_b + 1u * size_t(conv_dim);
      tap2 = c_in_b + 2u * size_t(conv_dim);
    } else if (r1 < 0) {
      tap0 = c_in_b + 1u * size_t(conv_dim);
      tap1 = c_in_b + 2u * size_t(conv_dim);
      tap2 = qkv_b + size_t(r2) * size_t(conv_dim);
    } else if (r0 < 0) {
      tap0 = c_in_b + 2u * size_t(conv_dim);
      tap1 = qkv_b + size_t(r1) * size_t(conv_dim);
      tap2 = qkv_b + size_t(r2) * size_t(conv_dim);
    } else {
      tap0 = qkv_b + size_t(r0) * size_t(conv_dim);
      tap1 = qkv_b + size_t(r1) * size_t(conv_dim);
      tap2 = qkv_b + size_t(r2) * size_t(conv_dim);
    }

    float q_raw[4];
    float k_raw[4];
    float q_ss = 0.0f;
    float k_ss = 0.0f;
    for (int i = 0; i < nk; ++i) {
      const int d = int(lane) * nk + i;
      const float qv = gdn_conv4_silu(tap0, tap1, tap2, tap3, conv_w, q_ch_off + d);
      const float kv = gdn_conv4_silu(tap0, tap1, tap2, tap3, conv_w, k_ch_off + d);
      q_raw[i] = qv;
      k_raw[i] = kv;
      q_ss += qv * qv;
      k_ss += kv * kv;
    }
    q_ss = simd_sum(q_ss);
    k_ss = simd_sum(k_ss);
    const float q_inv = metal::precise::rsqrt(q_ss + 1e-6f) * q_extra_scale;
    const float k_inv = metal::precise::rsqrt(k_ss + 1e-6f);

    for (int i = 0; i < nk; ++i) {
      const int d = int(lane) * nk + i;
      const float qn = q_raw[i] * q_inv;
      const float kn = k_raw[i] * k_inv;
      sm.u.qk.q[t * Dk + d] = static_cast<StoreT>(qn);
      sm.u.qk.k[t * Dk + d] = static_cast<StoreT>(kn);
      if (deferred && shared_writer) {
        step_k[(((size_t(b_idx) * size_t(L) + size_t(t)) * size_t(Hk) + size_t(hk)) * size_t(Dk)) + size_t(d)] =
            kn;
      }
    }

    for (int i = 0; i < nv; ++i) {
      const int d = int(lane) * nv + i;
      const float vv = gdn_conv4_silu(tap0, tap1, tap2, tap3, conv_w, v_ch_off + d);
      sm.v[t * Dv + d] = static_cast<StoreT>(vv);
      if (deferred) {
        step_v[(((size_t(b_idx) * size_t(L) + size_t(t)) * size_t(Hv) + size_t(hv)) * size_t(Dv)) + size_t(d)] =
            vv;
      }
    }

    if (lane == 0u) {
      const size_t g_idx = (size_t(b_idx) * size_t(L) + size_t(t)) * size_t(Hv) + size_t(hv);
      const float gt = gdn_decay_f32(float(a[g_idx]), hv_dt_bias, hv_a_scale);
      const float bt = gdn_sigmoid_f32(float(b[g_idx]));
      sm.decay[t] = gt;
      sm.beta[t] = bt;
      sm.paths[t] = tree_ancestors[t];
      if (deferred) {
        step_decay[g_idx] = gt;
        step_beta[g_idx] = bt;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // --------------------------------------------------------------------------
  // Phase 2: Optional VerifyTree Backward Query Transform (`is_tree` is uniform)
  // --------------------------------------------------------------------------
  if (is_tree) {
    float z_saved[2][4];
    float c_saved[2];
    for (int pass = 0; pass < 2; ++pass) {
      const int t = int(sg) + pass * 8;
      c_saved[pass] = 0.0f;
      if (t < L) {
        for (int i = 0; i < nk; ++i) {
          z_saved[pass][i] = float(sm.u.qk.q[t * Dk + int(lane) * nk + i]);
        }
        uint up = sm.paths[t];
        while (up != 0u) {
          const uint row = 31u - clz(up);
          up &= ~(1u << row);
          float dot = 0.0f;
          float kr[4];
          for (int i = 0; i < nk; ++i) {
            kr[i] = float(sm.u.qk.k[int(row) * Dk + int(lane) * nk + i]);
            dot += kr[i] * z_saved[pass][i];
          }
          const float c = sm.beta[row] * simd_sum(dot);
          const float dec = sm.decay[row];
          for (int i = 0; i < nk; ++i) {
            z_saved[pass][i] = dec * (z_saved[pass][i] - c * kr[i]);
          }
          if (lane == row) {
            c_saved[pass] = c;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int pass = 0; pass < 2; ++pass) {
      const int t = int(sg) + pass * 8;
      if (t < L) {
        for (int i = 0; i < nk; ++i) {
          sm.u.z_trans[t * Dk + int(lane) * nk + i] = z_saved[pass][i];
        }
        if (int(lane) < L) {
          sm.coeffs[t * MAX_L + int(lane)] = c_saved[pass];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // --------------------------------------------------------------------------
  // Phase 3: Optional In-Register Replay + Delta-Rule Recurrence
  // --------------------------------------------------------------------------
  const size_t st_head_base = (size_t(b_idx) * size_t(Hv) + size_t(hv)) * size_t(Dv) * size_t(Dk);
  const int keep = params.keep_steps;
  const int prev_P = params.prev_P;

  for (int dv = int(sg); dv < Dv; dv += 8) {
    const size_t row_off = st_head_base + size_t(dv) * size_t(Dk) + size_t(lane) * size_t(nk);
    const device float* s_in = state_in + row_off;
    device float* s_out = state_out + row_off;

    float st[4];
    for (int i = 0; i < nk; ++i) {
      st[i] = s_in[i];
    }

    // 3a. Fold pending accepted tokens in registers before verify window
    for (int pt = 0; pt < keep; ++pt) {
      const size_t pg_idx = (size_t(b_idx) * size_t(prev_P) + size_t(pt)) * size_t(Hv) + size_t(hv);
      const float gt = prev_decay[pg_idx];
      const float bt = prev_beta[pg_idx];
      const device float* kp =
          prev_k + (((size_t(b_idx) * size_t(prev_P) + size_t(pt)) * size_t(Hk) + size_t(hk)) * size_t(Dk))
          + size_t(lane) * size_t(nk);
      float kv_mem = 0.0f;
      float kv_reg[4];
      for (int i = 0; i < nk; ++i) {
        kv_reg[i] = kp[i];
        st[i] *= gt;
        kv_mem += st[i] * kv_reg[i];
      }
      kv_mem = simd_sum(kv_mem);
      const float vv =
          prev_v[(((size_t(b_idx) * size_t(prev_P) + size_t(pt)) * size_t(Hv) + size_t(hv)) * size_t(Dv)) + size_t(dv)];
      const float delta = (vv - kv_mem) * bt;
      for (int i = 0; i < nk; ++i) {
        st[i] += kv_reg[i] * delta;
      }
    }

    if (deferred || is_tree) {
      for (int i = 0; i < nk; ++i) {
        s_out[i] = st[i];
      }
    }

    // 3b. Run current step / verify window / VerifyTree
    if (!is_tree) {
      for (int t = 0; t < L; ++t) {
        const float gt = sm.decay[t];
        const float bt = sm.beta[t];
        float kv_mem = 0.0f;
        float kv_reg[4];
        for (int i = 0; i < nk; ++i) {
          kv_reg[i] = float(sm.u.qk.k[t * Dk + int(lane) * nk + i]);
          st[i] *= gt;
          kv_mem += st[i] * kv_reg[i];
        }
        kv_mem = simd_sum(kv_mem);
        const float delta = (float(sm.v[t * Dv + dv]) - kv_mem) * bt;
        float acc = 0.0f;
        for (int i = 0; i < nk; ++i) {
          st[i] += kv_reg[i] * delta;
          acc += st[i] * float(sm.u.qk.q[t * Dk + int(lane) * nk + i]);
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
          sm.y[t * Dv + dv] = acc;
        }
      }
      if (!deferred) {
        for (int i = 0; i < nk; ++i) {
          s_out[i] = st[i];
        }
      }
    } else {
      for (int t = 0; t < L; ++t) {
        float acc = 0.0f;
        for (int i = 0; i < nk; ++i) {
          acc += st[i] * sm.u.z_trans[t * Dk + int(lane) * nk + i];
        }
        if (int(lane) < L && ((sm.paths[t] >> lane) & 1u) != 0u) {
          acc += sm.coeffs[t * MAX_L + int(lane)] * float(sm.v[int(lane) * Dv + dv]);
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
          sm.y[t * Dv + dv] = acc;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // --------------------------------------------------------------------------
  // Phase 4: 1-Centered RmsNormGated (Sigmoid or SiLU) + Optional tiled_v_heads
  // --------------------------------------------------------------------------
  const int out_hv = tiled_v_heads ? ((hv % ratio) * Hk + (hv / ratio)) : hv;

  for (int t = int(sg); t < L; t += 8) {
    float y_reg[4];
    float ss = 0.0f;
    for (int i = 0; i < nv; ++i) {
      const int d = int(lane) * nv + i;
      const float yv = sm.y[t * Dv + d];
      y_reg[i] = yv;
      ss += yv * yv;
    }
    ss = simd_sum(ss);
    const float inv_rms = metal::precise::rsqrt(ss / float(Dv) + params.rms_norm_eps);

    const device T* z_ptr =
        z + ((size_t(b_idx) * size_t(L) + size_t(t)) * size_t(Hv) + size_t(hv)) * size_t(Dv)
        + size_t(lane) * size_t(nv);
    device T* out_ptr =
        gated_out + ((size_t(b_idx) * size_t(L) + size_t(t)) * size_t(Hv) + size_t(out_hv)) * size_t(Dv)
        + size_t(lane) * size_t(nv);

    for (int i = 0; i < nv; ++i) {
      const int d = int(lane) * nv + i;
      const float normed = (y_reg[i] * inv_rms) * norm_w[d];
      const float zv = float(z_ptr[i]);
      const float gate = sigmoid_gate ? gdn_sigmoid_f32(zv) : gdn_silu_f32(zv);
      out_ptr[i] = static_cast<T>(normed * gate);
    }
  }
}

#define INSTANTIATE_GDN_FUSED(NAME, T, STORET, MAXL)                                         \
  template [[host_name(NAME)]]                                                               \
  kernel void rumlx_gdn_step_fused_impl<T, STORET, MAXL>(                                    \
      const device T*, const device T*, const device T*, const device T*,                    \
      const device float*, const device T*, const device float*, const device float*,        \
      const device float*, const device float*, const device int*, const device uint*,       \
      const device float*, const device float*, const device float*, const device float*,    \
      device T*, device float*, device T*, device float*, device float*, device float*,      \
      device float*, constant GdnFusedParams&, uint2, uint2)

INSTANTIATE_GDN_FUSED("rumlx_gdn_step_fused_l8_bf16", bfloat, float, 8);
INSTANTIATE_GDN_FUSED("rumlx_gdn_step_fused_l8_fp16", half, float, 8);
INSTANTIATE_GDN_FUSED("rumlx_gdn_step_fused_l8_f32", float, float, 8);
INSTANTIATE_GDN_FUSED("rumlx_gdn_step_fused_l16_bf16", bfloat, bfloat, 16);
INSTANTIATE_GDN_FUSED("rumlx_gdn_step_fused_l16_fp16", half, half, 16);

// ============================================================================
// 1b. High-Occupancy Linear GDN 3-Stage Pipeline (FP32 step_k/step_v + 1024-TG Recurrence)
//     Dispatched inside RumlxGdnStepFusedPrimitive::eval_gpu when `!is_tree`:
//       Pass 1 (`rumlx_gdn_lin_prep_*`)      : grid (Hv, L, B), tg (32, 1, 1)
//       Pass 2 (`rumlx_gdn_lin_rec_f32`)     : grid (1, Dv/4, B*Hv), tg (32, 4, 1) -> 4096 simdgroups!
//       Pass 3 (`rumlx_gdn_lin_norm_gate_*`) : grid (Hv, L, B), tg (32, 1, 1)
//     Zero threadgroup memory, zero divergent barriers, exact FP32 Q/K/V/decay/beta,
//     and 0-ULP bit-for-bit identical recurrence between M=1 and M=4 deferred+replay!
// ============================================================================

template <typename T>
kernel void rumlx_gdn_lin_prep_impl(
    const device T* qkv [[buffer(0)]],
    const device T* a [[buffer(1)]],
    const device T* b [[buffer(2)]],
    const device float* conv_w [[buffer(3)]],
    const device T* conv_state_in [[buffer(4)]],
    const device float* a_scale [[buffer(5)]],
    const device float* dt_bias [[buffer(6)]],
    device T* conv_state_out [[buffer(7)]],
    device float* q_out [[buffer(8)]],
    device float* k_out [[buffer(9)]],
    device float* v_out [[buffer(10)]],
    device float* decay_out [[buffer(11)]],
    device float* beta_out [[buffer(12)]],
    constant GdnFusedParams& params [[buffer(13)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int hv = int(tg_pos.x);
  const int t = int(tg_pos.y);
  const int b_idx = int(tg_pos.z);

  const int L = params.L;
  const int Hk = params.Hk;
  const int Hv = params.Hv;
  const int Dk = params.Dk;
  const int Dv = params.Dv;
  const int conv_dim = params.conv_dim;
  const int ratio = Hv / Hk;
  const int hk = hv / ratio;
  const bool shared_writer = (hv % ratio) == 0;
  const int nk = Dk / 32;
  const int nv = Dv / 32;

  const int key_dim = Hk * Dk;
  const int q_ch_off = hk * Dk;
  const int k_ch_off = key_dim + hk * Dk;
  const int v_ch_off = 2 * key_dim + hv * Dv;

  const device T* qkv_b = qkv + size_t(b_idx) * size_t(L) * size_t(conv_dim);
  const device T* c_in_b = conv_state_in + size_t(b_idx) * 3u * size_t(conv_dim);
  device T* c_out_b = conv_state_out + size_t(b_idx) * 3u * size_t(conv_dim);

  // Write updated conv_state_out [B, 3, conv_dim] once per (hv, b_idx) on t == 0.
  if (t == 0) {
    for (int s = 0; s < 3; ++s) {
      const int combined_idx = L + s;
      const device T* src_row = (combined_idx < 3)
          ? (c_in_b + size_t(combined_idx) * size_t(conv_dim))
          : (qkv_b + size_t(combined_idx - 3) * size_t(conv_dim));
      device T* dst_row = c_out_b + size_t(s) * size_t(conv_dim);
      for (int i = 0; i < nv; ++i) {
        const int ch = v_ch_off + int(lane) * nv + i;
        dst_row[ch] = src_row[ch];
      }
      if (shared_writer) {
        for (int i = 0; i < nk; ++i) {
          const int d = int(lane) * nk + i;
          dst_row[q_ch_off + d] = src_row[q_ch_off + d];
          dst_row[k_ch_off + d] = src_row[k_ch_off + d];
        }
      }
    }
  }

  // Linear causal 4-tap pointers for step t
  const device T* tap0 = (t < 3) ? (c_in_b + size_t(t) * size_t(conv_dim))
                                 : (qkv_b + size_t(t - 3) * size_t(conv_dim));
  const device T* tap1 = (t < 2) ? (c_in_b + size_t(t + 1) * size_t(conv_dim))
                                 : (qkv_b + size_t(t - 2) * size_t(conv_dim));
  const device T* tap2 = (t < 1) ? (c_in_b + size_t(2) * size_t(conv_dim))
                                 : (qkv_b + size_t(t - 1) * size_t(conv_dim));
  const device T* tap3 = qkv_b + size_t(t) * size_t(conv_dim);

  if (shared_writer) {
    const float q_extra_scale = metal::precise::rsqrt(float(Dk));
    float q_raw[4];
    float k_raw[4];
    float q_ss = 0.0f;
    float k_ss = 0.0f;
    for (int i = 0; i < nk; ++i) {
      const int d = int(lane) * nk + i;
      const float qv = gdn_conv4_silu(tap0, tap1, tap2, tap3, conv_w, q_ch_off + d);
      const float kv = gdn_conv4_silu(tap0, tap1, tap2, tap3, conv_w, k_ch_off + d);
      q_raw[i] = qv;
      k_raw[i] = kv;
      q_ss += qv * qv;
      k_ss += kv * kv;
    }
    q_ss = simd_sum(q_ss);
    k_ss = simd_sum(k_ss);
    const float q_inv = metal::precise::rsqrt(q_ss + 1e-6f) * q_extra_scale;
    const float k_inv = metal::precise::rsqrt(k_ss + 1e-6f);

    const size_t qk_base =
        (((size_t(b_idx) * size_t(L) + size_t(t)) * size_t(Hk) + size_t(hk)) * size_t(Dk))
        + size_t(lane) * size_t(nk);
    for (int i = 0; i < nk; ++i) {
      q_out[qk_base + size_t(i)] = q_raw[i] * q_inv;
      k_out[qk_base + size_t(i)] = k_raw[i] * k_inv;
    }
  }

  const size_t v_base =
      (((size_t(b_idx) * size_t(L) + size_t(t)) * size_t(Hv) + size_t(hv)) * size_t(Dv))
      + size_t(lane) * size_t(nv);
  for (int i = 0; i < nv; ++i) {
    const int d = int(lane) * nv + i;
    v_out[v_base + size_t(i)] = gdn_conv4_silu(tap0, tap1, tap2, tap3, conv_w, v_ch_off + d);
  }

  if (lane == 0u) {
    const size_t g_idx = (size_t(b_idx) * size_t(L) + size_t(t)) * size_t(Hv) + size_t(hv);
    decay_out[g_idx] = gdn_decay_f32(float(a[g_idx]), dt_bias[hv], a_scale[hv]);
    beta_out[g_idx] = gdn_sigmoid_f32(float(b[g_idx]));
  }
}

template [[host_name("rumlx_gdn_lin_prep_bf16")]]
kernel void rumlx_gdn_lin_prep_impl<bfloat>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device float*, const device bfloat*, const device float*, const device float*,
    device bfloat*, device float*, device float*, device float*, device float*, device float*,
    constant GdnFusedParams&, uint3, uint);

template [[host_name("rumlx_gdn_lin_prep_fp16")]]
kernel void rumlx_gdn_lin_prep_impl<half>(
    const device half*, const device half*, const device half*,
    const device float*, const device half*, const device float*, const device float*,
    device half*, device float*, device float*, device float*, device float*, device float*,
    constant GdnFusedParams&, uint3, uint);

template [[host_name("rumlx_gdn_lin_prep_f32")]]
kernel void rumlx_gdn_lin_prep_impl<float>(
    const device float*, const device float*, const device float*,
    const device float*, const device float*, const device float*, const device float*,
    device float*, device float*, device float*, device float*, device float*, device float*,
    constant GdnFusedParams&, uint3, uint);

kernel void rumlx_gdn_lin_rec_f32(
    const device float* state_in [[buffer(0)]],
    const device float* prev_k [[buffer(1)]],
    const device float* prev_v [[buffer(2)]],
    const device float* prev_decay [[buffer(3)]],
    const device float* prev_beta [[buffer(4)]],
    const device float* q_in [[buffer(5)]],
    const device float* k_in [[buffer(6)]],
    const device float* v_in [[buffer(7)]],
    const device float* decay_in [[buffer(8)]],
    const device float* beta_in [[buffer(9)]],
    device float* state_out [[buffer(10)]],
    device float* y_out [[buffer(11)]],
    constant GdnFusedParams& params [[buffer(12)]],
    uint3 gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int dv = int(gid.y);
  const int n = int(gid.z);
  const int Hv = params.Hv;
  const int Dv = params.Dv;
  if (dv >= Dv) {
    return;
  }
  const int b_idx = n / Hv;
  const int hv = n % Hv;
  const int Hk = params.Hk;
  const int hk = hv / (Hv / Hk);
  const int Dk = params.Dk;
  const int L = params.L;
  const int nk = Dk / 32;
  const int keep = params.keep_steps;
  const int prev_P = params.prev_P;
  const bool deferred = (params.flags & GDN_FLAG_DEFERRED) != 0u;

  const size_t row_off =
      ((size_t(n) * size_t(Dv) + size_t(dv)) * size_t(Dk)) + size_t(lane) * size_t(nk);
  const device float* s_in = state_in + row_off;
  device float* s_out = state_out + row_off;

  float st[4];
  for (int i = 0; i < nk; ++i) {
    st[i] = s_in[i];
  }

  // 1. Fold pending accepted tokens in registers in exact FP32
  for (int pt = 0; pt < keep; ++pt) {
    const size_t pg_idx = (size_t(b_idx) * size_t(prev_P) + size_t(pt)) * size_t(Hv) + size_t(hv);
    const float gt = prev_decay[pg_idx];
    const float bt = prev_beta[pg_idx];
    const device float* kp =
        prev_k + (((size_t(b_idx) * size_t(prev_P) + size_t(pt)) * size_t(Hk) + size_t(hk)) * size_t(Dk))
        + size_t(lane) * size_t(nk);
    float kv_mem = 0.0f;
    float kv_reg[4];
    for (int i = 0; i < nk; ++i) {
      kv_reg[i] = kp[i];
      st[i] *= gt;
      kv_mem += st[i] * kv_reg[i];
    }
    kv_mem = simd_sum(kv_mem);
    const float vv =
        prev_v[(((size_t(b_idx) * size_t(prev_P) + size_t(pt)) * size_t(Hv) + size_t(hv)) * size_t(Dv)) + size_t(dv)];
    const float delta = (vv - kv_mem) * bt;
    for (int i = 0; i < nk; ++i) {
      st[i] += kv_reg[i] * delta;
    }
  }

  if (deferred) {
    for (int i = 0; i < nk; ++i) {
      s_out[i] = st[i];
    }
  }

  // 2. Run current linear step / verify window in exact FP32
  for (int t = 0; t < L; ++t) {
    const size_t g_idx = (size_t(b_idx) * size_t(L) + size_t(t)) * size_t(Hv) + size_t(hv);
    const float gt = decay_in[g_idx];
    const float bt = beta_in[g_idx];
    const size_t qk_off =
        (((size_t(b_idx) * size_t(L) + size_t(t)) * size_t(Hk) + size_t(hk)) * size_t(Dk))
        + size_t(lane) * size_t(nk);
    const device float* kp = k_in + qk_off;
    const device float* qp = q_in + qk_off;
    float kv_mem = 0.0f;
    float kv_reg[4];
    for (int i = 0; i < nk; ++i) {
      kv_reg[i] = kp[i];
      st[i] *= gt;
      kv_mem += st[i] * kv_reg[i];
    }
    kv_mem = simd_sum(kv_mem);
    const size_t vy_idx =
        (((size_t(b_idx) * size_t(L) + size_t(t)) * size_t(Hv) + size_t(hv)) * size_t(Dv)) + size_t(dv);
    const float delta = (v_in[vy_idx] - kv_mem) * bt;
    float acc = 0.0f;
    for (int i = 0; i < nk; ++i) {
      st[i] += kv_reg[i] * delta;
      acc += st[i] * qp[i];
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
      y_out[vy_idx] = acc;
    }
  }

  if (!deferred) {
    for (int i = 0; i < nk; ++i) {
      s_out[i] = st[i];
    }
  }
}

template <typename T>
kernel void rumlx_gdn_lin_norm_gate_impl(
    const device float* y_in [[buffer(0)]],
    const device T* z [[buffer(1)]],
    const device float* norm_w [[buffer(2)]],
    device T* gated_out [[buffer(3)]],
    constant GdnFusedParams& params [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int hv = int(tg_pos.x);
  const int t = int(tg_pos.y);
  const int b_idx = int(tg_pos.z);

  const int L = params.L;
  const int Hk = params.Hk;
  const int Hv = params.Hv;
  const int Dv = params.Dv;
  const int nv = Dv / 32;
  const int ratio = Hv / Hk;
  const bool sigmoid_gate = (params.flags & GDN_FLAG_SIGMOID_GATE) != 0u;
  const bool tiled_v_heads = (params.flags & GDN_FLAG_TILED_V_HEADS) != 0u;
  const int out_hv = tiled_v_heads ? ((hv % ratio) * Hk + (hv / ratio)) : hv;

  const size_t in_off =
      ((size_t(b_idx) * size_t(L) + size_t(t)) * size_t(Hv) + size_t(hv)) * size_t(Dv)
      + size_t(lane) * size_t(nv);
  const device float* yp = y_in + in_off;
  const device T* zp = z + in_off;
  device T* out_ptr =
      gated_out + ((size_t(b_idx) * size_t(L) + size_t(t)) * size_t(Hv) + size_t(out_hv)) * size_t(Dv)
      + size_t(lane) * size_t(nv);

  float y_reg[4];
  float ss = 0.0f;
  for (int i = 0; i < nv; ++i) {
    const float yv = yp[i];
    y_reg[i] = yv;
    ss += yv * yv;
  }
  ss = simd_sum(ss);
  const float inv_rms = metal::precise::rsqrt(ss / float(Dv) + params.rms_norm_eps);

  for (int i = 0; i < nv; ++i) {
    const int d = int(lane) * nv + i;
    const float normed = (y_reg[i] * inv_rms) * norm_w[d];
    const float zv = float(zp[i]);
    const float gate = sigmoid_gate ? gdn_sigmoid_f32(zv) : gdn_silu_f32(zv);
    out_ptr[i] = static_cast<T>(normed * gate);
  }
}

template [[host_name("rumlx_gdn_lin_norm_gate_bf16")]]
kernel void rumlx_gdn_lin_norm_gate_impl<bfloat>(
    const device float*, const device bfloat*, const device float*, device bfloat*,
    constant GdnFusedParams&, uint3, uint);

template [[host_name("rumlx_gdn_lin_norm_gate_fp16")]]
kernel void rumlx_gdn_lin_norm_gate_impl<half>(
    const device float*, const device half*, const device float*, device half*,
    constant GdnFusedParams&, uint3, uint);

template [[host_name("rumlx_gdn_lin_norm_gate_f32")]]
kernel void rumlx_gdn_lin_norm_gate_impl<float>(
    const device float*, const device float*, const device float*, device float*,
    constant GdnFusedParams&, uint3, uint);

// ============================================================================
// 2. QSA Fused Q/K RMSNorm + Gate Split + Partial RoPE / 3D M-RoPE + Transpose
// ============================================================================

constant uint QSA_PREP_FLAG_HAS_GATE = 1u << 0;
constant uint QSA_PREP_FLAG_USE_COS_SIN = 1u << 1;

struct QsaPrepParams {
  int32_t B;
  int32_t S;
  int32_t Hq;
  int32_t Hkv;
  int32_t D;
  int32_t rotary_dim;
  float rms_norm_eps;
  uint32_t flags;
};

template <typename T>
kernel void rumlx_qsa_prep_qk_mrope_impl(
    const device T* q_proj [[buffer(0)]],
    const device T* k_proj [[buffer(1)]],
    const device float* q_norm_w [[buffer(2)]],
    const device float* k_norm_w [[buffer(3)]],
    const device int* positions [[buffer(4)]],
    const device float* inv_freq [[buffer(5)]],
    const device float* cos_buf [[buffer(6)]],
    const device float* sin_buf [[buffer(7)]],
    device T* q_out [[buffer(8)]],
    device T* k_out [[buffer(9)]],
    device T* gate_out [[buffer(10)]],
    constant QsaPrepParams& params [[buffer(11)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 lid3 [[thread_position_in_threadgroup]]) {
  const uint lid = lid3.x;
  const int h = int(tg_pos.x);
  const int s = int(tg_pos.y);
  const int b = int(tg_pos.z);

  const int S = params.S;
  const int Hq = params.Hq;
  const int Hkv = params.Hkv;
  const int D = params.D;
  const int rot = params.rotary_dim;
  const bool is_q = (h < Hq);
  const bool has_gate = (params.flags & QSA_PREP_FLAG_HAS_GATE) != 0u;
  const bool use_cos_sin = (params.flags & QSA_PREP_FLAG_USE_COS_SIN) != 0u;

  const uint lane = lid & 31u;
  const uint sg = lid >> 5; // 0 or 1 (64 threads total)

  threadgroup float tg_sums[2];
  threadgroup float tg_inv_rms;
  threadgroup float tg_normed[512];

  const device T* src;
  if (is_q) {
    if (has_gate) {
      src = q_proj + ((size_t(b) * size_t(S) + size_t(s)) * size_t(Hq) + size_t(h)) * size_t(2 * D);
      device T* g_dst =
          gate_out + ((size_t(b) * size_t(S) + size_t(s)) * size_t(Hq) + size_t(h)) * size_t(D);
      for (int d = int(lid); d < D; d += 64) {
        g_dst[d] = src[D + d];
      }
    } else {
      src = q_proj + ((size_t(b) * size_t(S) + size_t(s)) * size_t(Hq) + size_t(h)) * size_t(D);
    }
  } else {
    const int kh = h - Hq;
    src = k_proj + ((size_t(b) * size_t(S) + size_t(s)) * size_t(Hkv) + size_t(kh)) * size_t(D);
  }

  float ss = 0.0f;
  for (int d = int(lid); d < D; d += 64) {
    const float v = float(src[d]);
    tg_normed[d] = v;
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0u) {
    tg_sums[sg] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0u) {
    const float total = tg_sums[0] + tg_sums[1];
    tg_inv_rms = metal::precise::rsqrt(total / float(D) + params.rms_norm_eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_rms = tg_inv_rms;
  const device float* nw = is_q ? q_norm_w : k_norm_w;
  for (int d = int(lid); d < D; d += 64) {
    const T normed_t = static_cast<T>(tg_normed[d] * inv_rms) * static_cast<T>(nw[d]);
    tg_normed[d] = float(normed_t);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device T* dst = is_q
      ? (q_out + ((size_t(b) * size_t(Hq) + size_t(h)) * size_t(S) + size_t(s)) * size_t(D))
      : (k_out + ((size_t(b) * size_t(Hkv) + size_t(h - Hq)) * size_t(S) + size_t(s)) * size_t(D));

  const int half_rot = rot / 2;
  const size_t bs_idx = size_t(b) * size_t(S) + size_t(s);
  const float pos_f = use_cos_sin ? 0.0f : float(positions[bs_idx]);

  for (int i = int(lid); i < half_rot; i += 64) {
    float c;
    float sn;
    if (use_cos_sin) {
      const size_t cs_off = bs_idx * size_t(rot) + size_t(i);
      c = cos_buf[cs_off];
      sn = sin_buf[cs_off];
    } else {
      const float angle = pos_f * inv_freq[i];
      c = metal::precise::cos(angle);
      sn = metal::precise::sin(angle);
    }
    const float x0 = tg_normed[i];
    const float x1 = tg_normed[i + half_rot];
    dst[i] = static_cast<T>(x0 * c - x1 * sn);
    dst[i + half_rot] = static_cast<T>(x1 * c + x0 * sn);
  }
  for (int d = rot + int(lid); d < D; d += 64) {
    dst[d] = static_cast<T>(tg_normed[d]);
  }
}

#define INSTANTIATE_QSA_PREP(NAME, T)                                                        \
  template [[host_name(NAME)]]                                                               \
  kernel void rumlx_qsa_prep_qk_mrope_impl<T>(                                               \
      const device T*, const device T*, const device float*, const device float*,            \
      const device int*, const device float*, const device float*, const device float*,      \
      device T*, device T*, device T*, constant QsaPrepParams&, uint3, uint3)

INSTANTIATE_QSA_PREP("rumlx_qsa_prep_qk_mrope_bf16", bfloat);
INSTANTIATE_QSA_PREP("rumlx_qsa_prep_qk_mrope_fp16", half);
INSTANTIATE_QSA_PREP("rumlx_qsa_prep_qk_mrope_f32", float);

// ============================================================================
// 3. QSA Zero-Copy Verify SDPA (1-Pass & 2-Pass, Causal or VerifyTree Ancestors)
// ============================================================================

struct QsaVerifySdpaParams {
  int32_t B;
  int32_t Hq;
  int32_t Hkv;
  int32_t S;
  int32_t D;
  int32_t kv_len;
  int32_t prefix_len;
  int32_t parts;
  float scale;
  uint32_t use_ancestors_mask;
  int64_t k_s0;
  int64_t k_s1;
  int64_t k_s2;
  int64_t v_s0;
  int64_t v_s1;
  int64_t v_s2;
};

template <typename T>
kernel void rumlx_qsa_verify_sdpa_1pass_impl(
    const device T* queries [[buffer(0)]],
    const device T* keys [[buffer(1)]],
    const device T* values [[buffer(2)]],
    const device uint* ancestors [[buffer(3)]],
    device T* out [[buffer(4)]],
    constant QsaVerifySdpaParams& p [[buffer(5)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
  const int hq = int(tg_pos.x);
  const int r = int(tg_pos.y);
  const int b = int(tg_pos.z);
  const uint lane = lid.x;
  const uint sg = lid.y; // 0..3 (4 simdgroups = 128 threads)

  const int D = p.D;
  const int ept = D / 32;
  const int gqa = p.Hq / p.Hkv;
  const int hkv = hq / gqa;
  const int kv_len = p.kv_len;
  const int prefix_len = p.prefix_len;
  const bool use_anc = p.use_ancestors_mask != 0u;
  const uint mask_r = use_anc ? ancestors[r] : 0u;

  const device T* q_ptr =
      queries + (((size_t(b) * size_t(p.Hq) + size_t(hq)) * size_t(p.S) + size_t(r)) * size_t(D))
      + size_t(lane) * size_t(ept);

  float q_reg[8];
  float o_reg[8];
  for (int e = 0; e < ept; ++e) {
    q_reg[e] = float(q_ptr[e]) * p.scale;
    o_reg[e] = 0.0f;
  }

  const device T* k_base = keys + int64_t(b) * p.k_s0 + int64_t(hkv) * p.k_s1 + int64_t(lane) * int64_t(ept);
  const device T* v_base = values + int64_t(b) * p.v_s0 + int64_t(hkv) * p.v_s1 + int64_t(lane) * int64_t(ept);

  const int chunk = (kv_len + 3) / 4;
  const int j0 = int(sg) * chunk;
  const int j1 = min(kv_len, j0 + chunk);

  float m = -INFINITY;
  float s = 0.0f;

  for (int j = j0; j < j1; ++j) {
    if (j >= prefix_len) {
      const int rel = j - prefix_len;
      if (use_anc) {
        if (rel >= 32 || ((mask_r >> uint(rel)) & 1u) == 0u) {
          continue;
        }
      } else if (rel > r) {
        continue;
      }
    }
    const device T* kp = k_base + int64_t(j) * p.k_s2;
    float dot = 0.0f;
    for (int e = 0; e < ept; ++e) {
      dot = fma(q_reg[e], float(kp[e]), dot);
    }
    const float score = simd_sum(dot);
    const float new_m = max(m, score);
    const float alpha = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - new_m);
    const float pv = metal::precise::exp(score - new_m);
    s = s * alpha + pv;
    const device T* vp = v_base + int64_t(j) * p.v_s2;
    for (int e = 0; e < ept; ++e) {
      o_reg[e] = fma(pv, float(vp[e]), o_reg[e] * alpha);
    }
    m = new_m;
  }

  threadgroup float tg_m[4];
  threadgroup float tg_s[4];
  threadgroup float tg_o[4 * 256];

  if (lane == 0u) {
    tg_m[sg] = m;
    tg_s[sg] = s;
  }
  for (int e = 0; e < ept; ++e) {
    tg_o[int(sg) * D + int(lane) * ept + e] = o_reg[e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
    float gs = 0.0f;
    float go[8];
    for (int e = 0; e < ept; ++e) {
      go[e] = 0.0f;
    }
    for (int k = 0; k < 4; ++k) {
      const float mk = tg_m[k];
      const float f = (mk == -INFINITY) ? 0.0f : metal::precise::exp(mk - gm);
      gs += f * tg_s[k];
      for (int e = 0; e < ept; ++e) {
        go[e] += f * tg_o[k * D + int(lane) * ept + e];
      }
    }
    const float inv = (gs == 0.0f) ? 0.0f : (1.0f / gs);
    device T* out_ptr =
        out + (((size_t(b) * size_t(p.Hq) + size_t(hq)) * size_t(p.S) + size_t(r)) * size_t(D))
        + size_t(lane) * size_t(ept);
    for (int e = 0; e < ept; ++e) {
      out_ptr[e] = static_cast<T>(go[e] * inv);
    }
  }
}

template <typename T>
kernel void rumlx_qsa_verify_sdpa_pass1_impl(
    const device T* queries [[buffer(0)]],
    const device T* keys [[buffer(1)]],
    const device T* values [[buffer(2)]],
    const device uint* ancestors [[buffer(3)]],
    device float* po [[buffer(4)]],
    device float* ps [[buffer(5)]],
    device float* pm [[buffer(6)]],
    constant QsaVerifySdpaParams& p [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 lid3 [[thread_position_in_threadgroup]]) {
  const uint lane = lid3.x;
  const int hq = int(tg_pos.x);
  const int rp = int(tg_pos.y);
  const int b = int(tg_pos.z);
  const int r = rp / p.parts;
  const int part = rp - r * p.parts;

  const int D = p.D;
  const int ept = D / 32;
  const int gqa = p.Hq / p.Hkv;
  const int hkv = hq / gqa;
  const int kv_len = p.kv_len;
  const int prefix_len = p.prefix_len;
  const bool use_anc = p.use_ancestors_mask != 0u;
  const uint mask_r = use_anc ? ancestors[r] : 0u;

  const device T* q_ptr =
      queries + (((size_t(b) * size_t(p.Hq) + size_t(hq)) * size_t(p.S) + size_t(r)) * size_t(D))
      + size_t(lane) * size_t(ept);

  float q_reg[8];
  float o_reg[8];
  for (int e = 0; e < ept; ++e) {
    q_reg[e] = float(q_ptr[e]) * p.scale;
    o_reg[e] = 0.0f;
  }

  const device T* k_base = keys + int64_t(b) * p.k_s0 + int64_t(hkv) * p.k_s1 + int64_t(lane) * int64_t(ept);
  const device T* v_base = values + int64_t(b) * p.v_s0 + int64_t(hkv) * p.v_s1 + int64_t(lane) * int64_t(ept);

  const int chunk = (kv_len + p.parts - 1) / p.parts;
  const int j0 = part * chunk;
  const int j1 = min(kv_len, j0 + chunk);

  float m = -INFINITY;
  float s = 0.0f;

  for (int j = j0; j < j1; ++j) {
    if (j >= prefix_len) {
      const int rel = j - prefix_len;
      if (use_anc) {
        if (rel >= 32 || ((mask_r >> uint(rel)) & 1u) == 0u) {
          continue;
        }
      } else if (rel > r) {
        continue;
      }
    }
    const device T* kp = k_base + int64_t(j) * p.k_s2;
    float dot = 0.0f;
    for (int e = 0; e < ept; ++e) {
      dot = fma(q_reg[e], float(kp[e]), dot);
    }
    const float score = simd_sum(dot);
    const float new_m = max(m, score);
    const float alpha = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - new_m);
    const float pv = metal::precise::exp(score - new_m);
    s = s * alpha + pv;
    const device T* vp = v_base + int64_t(j) * p.v_s2;
    for (int e = 0; e < ept; ++e) {
      o_reg[e] = fma(pv, float(vp[e]), o_reg[e] * alpha);
    }
    m = new_m;
  }

  const size_t slot = (((size_t(b) * size_t(p.Hq) + size_t(hq)) * size_t(p.S) + size_t(r)) * size_t(p.parts))
      + size_t(part);
  if (lane == 0u) {
    pm[slot] = m;
    ps[slot] = s;
  }
  device float* po_ptr = po + slot * size_t(D) + size_t(lane) * size_t(ept);
  for (int e = 0; e < ept; ++e) {
    po_ptr[e] = o_reg[e];
  }
}

template <typename T>
kernel void rumlx_qsa_verify_sdpa_pass2_impl(
    const device float* po [[buffer(0)]],
    const device float* ps [[buffer(1)]],
    const device float* pm [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant QsaVerifySdpaParams& p [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 lid3 [[thread_position_in_threadgroup]]) {
  const uint lane = lid3.x;
  const int hq = int(tg_pos.x);
  const int r = int(tg_pos.y);
  const int b = int(tg_pos.z);

  const int D = p.D;
  const int ept = D / 32;
  const int parts = p.parts;
  const size_t base_slot =
      ((size_t(b) * size_t(p.Hq) + size_t(hq)) * size_t(p.S) + size_t(r)) * size_t(parts);

  float gm = -INFINITY;
  for (int k = 0; k < parts; ++k) {
    gm = max(gm, pm[base_slot + size_t(k)]);
  }
  float gs = 0.0f;
  float go[8];
  for (int e = 0; e < ept; ++e) {
    go[e] = 0.0f;
  }
  for (int k = 0; k < parts; ++k) {
    const float mk = pm[base_slot + size_t(k)];
    const float f = (mk == -INFINITY) ? 0.0f : metal::precise::exp(mk - gm);
    gs += f * ps[base_slot + size_t(k)];
    const device float* po_ptr = po + (base_slot + size_t(k)) * size_t(D) + size_t(lane) * size_t(ept);
    for (int e = 0; e < ept; ++e) {
      go[e] += f * po_ptr[e];
    }
  }
  const float inv = (gs == 0.0f) ? 0.0f : (1.0f / gs);
  device T* out_ptr =
      out + (((size_t(b) * size_t(p.Hq) + size_t(hq)) * size_t(p.S) + size_t(r)) * size_t(D))
      + size_t(lane) * size_t(ept);
  for (int e = 0; e < ept; ++e) {
    out_ptr[e] = static_cast<T>(go[e] * inv);
  }
}

#define INSTANTIATE_QSA_SDPA(SUF, T)                                                         \
  template [[host_name("rumlx_qsa_verify_sdpa_1pass_" #SUF)]]                                \
  kernel void rumlx_qsa_verify_sdpa_1pass_impl<T>(                                           \
      const device T*, const device T*, const device T*, const device uint*,                 \
      device T*, constant QsaVerifySdpaParams&, uint3, uint3);                               \
  template [[host_name("rumlx_qsa_verify_sdpa_pass1_" #SUF)]]                                \
  kernel void rumlx_qsa_verify_sdpa_pass1_impl<T>(                                           \
      const device T*, const device T*, const device T*, const device uint*,                 \
      device float*, device float*, device float*, constant QsaVerifySdpaParams&,            \
      uint3, uint3);                                                                         \
  template [[host_name("rumlx_qsa_verify_sdpa_pass2_" #SUF)]]                                \
  kernel void rumlx_qsa_verify_sdpa_pass2_impl<T>(                                           \
      const device float*, const device float*, const device float*,                         \
      device T*, constant QsaVerifySdpaParams&, uint3, uint3)

INSTANTIATE_QSA_SDPA(bf16, bfloat);
INSTANTIATE_QSA_SDPA(fp16, half);
INSTANTIATE_QSA_SDPA(f32, float);
