// Baseline Metal 3.2 Inkling-2-Mini kernels compiled offline into
// `rumlx_mlx_base.metallib` with `-std=metal3.2 -mmacosx-version-min=15.0`
// (compatible with Apple Silicon M1–M6, NAX-free):
//
//   1. `rumlx_inkling2_short_conv_{bf16,fp16,f32}[_f32out]`:
//      Causal depthwise short convolution (K<=8, e.g. K=4) with weight-dtype
//      rounding before residual add, `scale = 1/sqrt(K+1)`, optional FP32
//      external residual add, and full FP32 padded window `xp` `[B, L+K-1, C]`
//      for O(1) speculative verify state rollback.
//   2. `rumlx_inkling2_dynamic_conv_{bf16,fp16,f32}[_f32out]`:
//      Full-attention K/V causal depthwise convolution with static + per-token
//      per-head dynamic taps (`static_w[lag] + dyn[head, lag]`, lag 0 = current)
//      and FP32 padded window `xp` for O(1) rollback.
//   3. `rumlx_inkling2_qkv_post_{bf16,fp16,f32}`:
//      Fused Q/R learned scale + L2 norm clipping, K L2 norm clipping,
//      V weightless unit-RMSNorm, and optional long-context log-tau scaling.
//   4. `rumlx_inkling2_banded_sink_attn_{bf16,fp16,f32}`:
//      No-RoPE GQA attention with `rel_extent` backward-distance relative bias,
//      per-query zero-value sink logit, and optional sliding window. Row-exact
//      between L=1 decode and L>1 speculative verify with zero O(L*S) mask.
//   5. `rumlx_inkling2_route_topk`:
//      FP32 `sigmoid(logits) + router_bias` strictly for Top-K selection,
//      aggregating UNBIASED `sigmoid(logits)[inds]` normalized * `route_scale`.
//   6. `rumlx_inkling2_situ_interleaved_{bf16,fp16,f32}`:
//      Interleaved (Safetensors `w13`) or split-half (GGUF `ffn_gate_up_exps`)
//      `SiTU(gcap, ucap)` activation with optional NVFP4 `global_scale / 2688.0`
//      applied STRICTLY BEFORE softcapping.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// ============================================================================
// 1. Causal Short Convolution + Rollback Padded Window (`xp`)
// ============================================================================

struct Inkling2ShortConvParams {
  int32_t B;
  int32_t L;
  int32_t C;
  int32_t K;
  float scale;
  int32_t has_residual;
  int32_t _pad0;
  int32_t _pad1;
};

template <typename T, typename OutT>
kernel void rumlx_inkling2_short_conv_impl(
    const device T* x [[buffer(0)]],
    const device T* w [[buffer(1)]],
    const device float* state [[buffer(2)]],
    const device float* residual [[buffer(3)]],
    device OutT* out [[buffer(4)]],
    device float* xp [[buffer(5)]],
    constant Inkling2ShortConvParams& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x);
  const int y = int(gid.y);
  const int b = int(gid.z);
  const int P = p.K - 1;
  if (c >= p.C || y >= (P + p.L) || b >= p.B) {
    return;
  }

  const size_t state_stride_b = size_t(P) * size_t(p.C);
  const size_t x_stride_b = size_t(p.L) * size_t(p.C);
  const device float* srow = state + size_t(b) * state_stride_b + size_t(c);
  const device T* xrow = x + size_t(b) * x_stride_b + size_t(c);

  auto read_padded = [&](int idx) -> float {
    return (idx < P) ? srow[size_t(idx) * size_t(p.C)]
                     : float(xrow[size_t(idx - P) * size_t(p.C)]);
  };

  const float own = read_padded(y);
  xp[(size_t(b) * size_t(P + p.L) + size_t(y)) * size_t(p.C) + size_t(c)] = own;
  if (y < P) {
    return;
  }

  const int t = y - P;
  const device T* wrow = w + size_t(c) * size_t(p.K);
  float acc = float(wrow[0]) * read_padded(t);
  for (int j = 1; j < p.K; ++j) {
    const float term = float(wrow[j]) * read_padded(t + j);
    acc = acc + term;
  }
  // Round depthwise conv output to weight dtype before residual add, matching reference.
  const float conv = float(T(acc));
  const float res = (conv + own) * p.scale;
  float v = float(T(res));
  if (p.has_residual != 0) {
    const size_t ridx = (size_t(b) * size_t(p.L) + size_t(t)) * size_t(p.C) + size_t(c);
    v = residual[ridx] + v;
  }
  out[(size_t(b) * size_t(p.L) + size_t(t)) * size_t(p.C) + size_t(c)] = OutT(v);
}

#define INST_SHORT_CONV(SUFFIX, T, OUTT)                                                      \
  template [[host_name("rumlx_inkling2_short_conv_" #SUFFIX)]]                                \
  kernel void rumlx_inkling2_short_conv_impl<T, OUTT>(                                        \
      const device T*, const device T*, const device float*, const device float*,             \
      device OUTT*, device float*, constant Inkling2ShortConvParams&, uint3);

INST_SHORT_CONV(bf16, bfloat, bfloat)
INST_SHORT_CONV(bf16_f32out, bfloat, float)
INST_SHORT_CONV(fp16, half, half)
INST_SHORT_CONV(fp16_f32out, half, float)
INST_SHORT_CONV(f32, float, float)

// ============================================================================
// 2. Dynamic Causal Short Convolution (Full-Attention K/V) + Rollback Window
// ============================================================================

struct Inkling2DynamicConvParams {
  int32_t B;
  int32_t L;
  int32_t C;
  int32_t K;
  int32_t H;
  float scale;
};

template <typename T, typename OutT>
kernel void rumlx_inkling2_dynamic_conv_impl(
    const device T* x [[buffer(0)]],
    const device T* dyn [[buffer(1)]],
    const device T* static_w [[buffer(2)]],
    const device float* state [[buffer(3)]],
    device OutT* out [[buffer(4)]],
    device float* xp [[buffer(5)]],
    constant Inkling2DynamicConvParams& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x);
  const int y = int(gid.y);
  const int b = int(gid.z);
  const int P = p.K - 1;
  if (c >= p.C || y >= (P + p.L) || b >= p.B) {
    return;
  }

  const size_t state_stride_b = size_t(P) * size_t(p.C);
  const size_t x_stride_b = size_t(p.L) * size_t(p.C);
  const device float* srow = state + size_t(b) * state_stride_b + size_t(c);
  const device T* xrow = x + size_t(b) * x_stride_b + size_t(c);

  auto read_padded = [&](int idx) -> float {
    return (idx < P) ? srow[size_t(idx) * size_t(p.C)]
                     : float(xrow[size_t(idx - P) * size_t(p.C)]);
  };

  const float own = read_padded(y);
  xp[(size_t(b) * size_t(P + p.L) + size_t(y)) * size_t(p.C) + size_t(c)] = own;
  if (y < P) {
    return;
  }

  const int t = y - P;
  const int head_dim = p.C / p.H;
  const int head = c / head_dim;
  const device T* drow =
      dyn + ((size_t(b) * size_t(p.L) + size_t(t)) * size_t(p.H) + size_t(head)) * size_t(p.K);

  float acc = 0.0f;
  for (int lag = 0; lag < p.K; ++lag) {
    const float sw = float(static_w[size_t(lag) * size_t(p.C) + size_t(c)]);
    const float tap = sw + float(drow[lag]);
    const float term = read_padded(y - lag) * tap;
    acc = (lag == 0) ? term : (acc + term);
  }
  const float o = (acc + own) * p.scale;
  out[(size_t(b) * size_t(p.L) + size_t(t)) * size_t(p.C) + size_t(c)] = OutT(float(T(o)));
}

#define INST_DYNAMIC_CONV(SUFFIX, T, OUTT)                                                    \
  template [[host_name("rumlx_inkling2_dynamic_conv_" #SUFFIX)]]                              \
  kernel void rumlx_inkling2_dynamic_conv_impl<T, OUTT>(                                      \
      const device T*, const device T*, const device T*, const device float*,                 \
      device OUTT*, device float*, constant Inkling2DynamicConvParams&, uint3);

INST_DYNAMIC_CONV(bf16, bfloat, bfloat)
INST_DYNAMIC_CONV(bf16_f32out, bfloat, float)
INST_DYNAMIC_CONV(fp16, half, half)
INST_DYNAMIC_CONV(fp16_f32out, half, float)
INST_DYNAMIC_CONV(f32, float, float)

// ============================================================================
// 3. Fused Q/K/V/R Post-Projection (Scale + L2 Clip + V Unit-RMS + Log-Tau)
// ============================================================================

struct Inkling2QkvPostParams {
  int32_t B;
  int32_t L;
  int32_t HQ;
  int32_t HKV;
  int32_t D;
  int32_t R;
  float qk_clip;
  float r_clip;
  int32_t has_tau;
  int32_t _pad0;
};

template <typename T>
kernel void rumlx_inkling2_qkv_post_impl(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device float* v [[buffer(2)]],
    const device T* r [[buffer(3)]],
    const device T* q_scale [[buffer(4)]],
    const device T* r_scale [[buffer(5)]],
    const device float* tau [[buffer(6)]],
    device T* qo [[buffer(7)]],
    device T* ko [[buffer(8)]],
    device T* vo [[buffer(9)]],
    device T* ro [[buffer(10)]],
    constant Inkling2QkvPostParams& p [[buffer(11)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int task = int(tg_pos.x);
  const int row = int(tg_pos.y);
  const int total_rows = p.B * p.L;
  if (row >= total_rows) {
    return;
  }

  const float tau_v = (p.has_tau != 0) ? tau[row] : 1.0f;

  if (task < p.HQ + p.HKV) {
    const bool is_q = (task < p.HQ);
    const int head = is_q ? task : (task - p.HQ);
    const int heads = is_q ? p.HQ : p.HKV;
    const size_t base = (size_t(row) * size_t(heads) + size_t(head)) * size_t(p.D);
    const size_t sbase = size_t(head) * size_t(p.D);

    float acc = 0.0f;
    for (int d = int(lane); d < p.D; d += 32) {
      float x = is_q ? (float(q[base + size_t(d)]) * float(q_scale[sbase + size_t(d)]))
                     : float(k[base + size_t(d)]);
      acc += x * x;
    }
    const float norm = metal::precise::sqrt(simd_sum(acc));
    const float f = metal::min(p.qk_clip / (norm + 1e-6f), 1.0f);
    device T* dst = (is_q ? qo : ko) + base;
    for (int d = int(lane); d < p.D; d += 32) {
      float x = is_q ? (float(q[base + size_t(d)]) * float(q_scale[sbase + size_t(d)]))
                     : float(k[base + size_t(d)]);
      T o = T(x * f);
      if (p.has_tau != 0 && is_q) {
        o = T(float(o) * tau_v);
      }
      dst[d] = o;
    }
  } else if (task < p.HQ + 2 * p.HKV) {
    const int head = task - p.HQ - p.HKV;
    const size_t base = (size_t(row) * size_t(p.HKV) + size_t(head)) * size_t(p.D);
    float acc = 0.0f;
    for (int d = int(lane); d < p.D; d += 32) {
      const float xv = v[base + size_t(d)];
      acc = metal::fma(xv, xv, acc);
    }
    const float inv = metal::precise::rsqrt(simd_sum(acc) / float(p.D) + 1e-6f);
    device T* dst = vo + base;
    for (int d = int(lane); d < p.D; d += 32) {
      dst[d] = T(v[base + size_t(d)] * inv);
    }
  } else {
    const int head = (task - p.HQ - 2 * p.HKV) * 32 + int(lane);
    if (head >= p.HQ) {
      return;
    }
    const size_t base = (size_t(row) * size_t(p.HQ) + size_t(head)) * size_t(p.R);
    const size_t sbase = size_t(head) * size_t(p.R);
    float acc = 0.0f;
    for (int j = 0; j < p.R; ++j) {
      const float x = float(r[base + size_t(j)]) * float(r_scale[sbase + size_t(j)]);
      acc += x * x;
    }
    const float norm = metal::precise::sqrt(acc);
    const float f = metal::min(p.r_clip / (norm + 1e-6f), 1.0f);
    device T* dst = ro + base;
    for (int j = 0; j < p.R; ++j) {
      const float x = float(r[base + size_t(j)]) * float(r_scale[sbase + size_t(j)]);
      T o = T(x * f);
      if (p.has_tau != 0) {
        o = T(float(o) * tau_v);
      }
      dst[j] = o;
    }
  }
}

template [[host_name("rumlx_inkling2_qkv_post_bf16")]]
kernel void rumlx_inkling2_qkv_post_impl<bfloat>(
    const device bfloat*, const device bfloat*, const device float*, const device bfloat*,
    const device bfloat*, const device bfloat*, const device float*,
    device bfloat*, device bfloat*, device bfloat*, device bfloat*,
    constant Inkling2QkvPostParams&, uint2, uint);

template [[host_name("rumlx_inkling2_qkv_post_fp16")]]
kernel void rumlx_inkling2_qkv_post_impl<half>(
    const device half*, const device half*, const device float*, const device half*,
    const device half*, const device half*, const device float*,
    device half*, device half*, device half*, device half*,
    constant Inkling2QkvPostParams&, uint2, uint);

template [[host_name("rumlx_inkling2_qkv_post_f32")]]
kernel void rumlx_inkling2_qkv_post_impl<float>(
    const device float*, const device float*, const device float*, const device float*,
    const device float*, const device float*, const device float*,
    device float*, device float*, device float*, device float*,
    constant Inkling2QkvPostParams&, uint2, uint);

// ============================================================================
// 4. No-RoPE Relative-Bias Banded Attention with Per-Query Sink Logit
// ============================================================================

struct Inkling2BandedAttnParams {
  int32_t B;
  int32_t HQ;
  int32_t HKV;
  int32_t L;
  int32_t S;
  int32_t D;
  int32_t R;
  int32_t window; // 0 = full causal, >0 = sliding window
  float scale;
  int32_t blocks;
  int32_t gqa_tg;
  int32_t gqa_chunks;
  int64_t q_stride_b;
  int64_t q_stride_h;
  int64_t q_stride_l;
  int64_t k_stride_b;
  int64_t k_stride_h;
  int64_t k_stride_s;
  int64_t v_stride_b;
  int64_t v_stride_h;
  int64_t v_stride_s;
};

template <typename T>
kernel void rumlx_inkling2_banded_sink_attn_p1_impl(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device T* v [[buffer(2)]],
    const device T* rel [[buffer(3)]],
    const device T* sink [[buffer(4)]],
    device float* partials [[buffer(5)]],
    device float* maxs [[buffer(6)]],
    device float* sums [[buffer(7)]],
    constant Inkling2BandedAttnParams& p [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
  constexpr int TK = 4;
  constexpr uint MAX_D = 256u;
  constexpr uint MAX_PER = MAX_D / 32u;
  constexpr float FINITE_MIN = -3.402823466e+38f;

  const int gqa = p.HQ / p.HKV;
  const int kv_head = int(tg_pos.x) / p.gqa_chunks;
  const int g_chunk = int(tg_pos.x) % p.gqa_chunks;
  const int g_in_kv = g_chunk * p.gqa_tg + int(lid.y);
  const int b = int(tg_pos.y);
  const int block = int(tg_pos.z) / p.L;
  const int row = int(tg_pos.z) % p.L;
  if (kv_head >= p.HKV || g_in_kv >= gqa || b >= p.B || block >= p.blocks || row >= p.L) {
    return;
  }
  const int qh = kv_head * gqa + g_in_kv;
  const uint lane = lid.x;
  const uint D = uint(p.D);
  const uint n_per = (D + 31u) / 32u;
  const uint d_base = lane * n_per;

  const size_t o_row = (size_t(b) * size_t(p.HQ) + size_t(qh)) * size_t(p.L) + size_t(row);
  device float* p_out = partials + (o_row * size_t(p.blocks) + size_t(block)) * size_t(D);

  const int a_row = p.S - p.L + row;
  if (a_row < 0) {
    if (lane == 0u) {
      maxs[o_row * size_t(p.blocks) + size_t(block)] = FINITE_MIN;
      sums[o_row * size_t(p.blocks) + size_t(block)] = 0.0f;
    }
    for (uint j = 0u; j < n_per; ++j) {
      if (d_base + j < D) {
        p_out[d_base + j] = 0.0f;
      }
    }
    return;
  }

  const int lo = (p.window > 0 && a_row >= p.window) ? (a_row - p.window + 1) : 0;
  const int n_keys = a_row - lo + 1;

  const device T* qp = q + size_t(b) * size_t(p.q_stride_b) +
      size_t(qh) * size_t(p.q_stride_h) + size_t(row) * size_t(p.q_stride_l);
  float qv[MAX_PER];
  float acc[MAX_PER];
  for (uint j = 0u; j < n_per; ++j) {
    const uint d = d_base + j;
    qv[j] = (d < D) ? (float(qp[d]) * p.scale) : 0.0f;
    acc[j] = 0.0f;
  }

  const device T* kb = k + size_t(b) * size_t(p.k_stride_b) +
      size_t(kv_head) * size_t(p.k_stride_h) + size_t(lo + block) * size_t(p.k_stride_s);
  const device T* vb = v + size_t(b) * size_t(p.v_stride_b) +
      size_t(kv_head) * size_t(p.v_stride_h) + size_t(lo + block) * size_t(p.v_stride_s);
  const size_t k_step = size_t(p.blocks) * size_t(p.k_stride_s);
  const size_t v_step = size_t(p.blocks) * size_t(p.v_stride_s);

  const device T* relp =
      rel + ((size_t(b) * size_t(p.L) + size_t(row)) * size_t(p.HQ) + size_t(qh)) * size_t(p.R);
  float best = FINITE_MIN;
  float sum = 0.0f;
  if (block == 0) {
    best = float(sink[(size_t(b) * size_t(p.L) + size_t(row)) * size_t(p.HQ) + size_t(qh)]);
    sum = 1.0f;
  }

  int i = block;
  if (D % 32u == 0u) {
    const device T* k_cur = kb + d_base;
    const device T* v_cur = vb + d_base;
    for (; i + (TK - 1) * p.blocks < n_keys; i += TK * p.blocks) {
      T k_reg[TK][MAX_PER];
      T v_reg[TK][MAX_PER];
#pragma clang loop unroll(full)
      for (int t = 0; t < TK; ++t) {
        const device T* kp = k_cur + size_t(t) * k_step;
        for (uint j = 0u; j < n_per; ++j) {
          k_reg[t][j] = kp[j];
        }
      }
#pragma clang loop unroll(full)
      for (int t = 0; t < TK; ++t) {
        const device T* vp = v_cur + size_t(t) * v_step;
        for (uint j = 0u; j < n_per; ++j) {
          v_reg[t][j] = vp[j];
        }
      }
#pragma clang loop unroll(full)
      for (int t = 0; t < TK; ++t) {
        const int ii = i + t * p.blocks;
        const int dist = n_keys - 1 - ii;
        const float bias = (dist < p.R) ? float(relp[dist]) : 0.0f;
        float dot = 0.0f;
        for (uint j = 0u; j < n_per; ++j) {
          dot = metal::fma(qv[j], float(k_reg[t][j]), dot);
        }
        const float score = simd_sum(dot) + bias;
        const float new_max = max(best, score);
        const float factor = metal::fast::exp(best - new_max);
        const float exp_score = metal::fast::exp(score - new_max);
        best = new_max;
        sum = sum * factor + exp_score;
        for (uint j = 0u; j < n_per; ++j) {
          acc[j] = metal::fma(acc[j], factor, exp_score * float(v_reg[t][j]));
        }
      }
      k_cur += size_t(TK) * k_step;
      v_cur += size_t(TK) * v_step;
    }
    for (; i < n_keys; i += p.blocks) {
      const int dist = n_keys - 1 - i;
      const float bias = (dist < p.R) ? float(relp[dist]) : 0.0f;
      float dot = 0.0f;
      for (uint j = 0u; j < n_per; ++j) {
        dot = metal::fma(qv[j], float(k_cur[j]), dot);
      }
      const float score = simd_sum(dot) + bias;
      const float new_max = max(best, score);
      const float factor = metal::fast::exp(best - new_max);
      const float exp_score = metal::fast::exp(score - new_max);
      best = new_max;
      sum = sum * factor + exp_score;
      for (uint j = 0u; j < n_per; ++j) {
        acc[j] = metal::fma(acc[j], factor, exp_score * float(v_cur[j]));
      }
      k_cur += k_step;
      v_cur += v_step;
    }
  } else {
    const device T* k_cur = kb;
    const device T* v_cur = vb;
    for (; i < n_keys; i += p.blocks) {
      const int dist = n_keys - 1 - i;
      const float bias = (dist < p.R) ? float(relp[dist]) : 0.0f;
      float dot = 0.0f;
      for (uint j = 0u; j < n_per; ++j) {
        const uint d = d_base + j;
        if (d < D) {
          dot = metal::fma(qv[j], float(k_cur[d]), dot);
        }
      }
      const float score = simd_sum(dot) + bias;
      const float new_max = max(best, score);
      const float factor = metal::fast::exp(best - new_max);
      const float exp_score = metal::fast::exp(score - new_max);
      best = new_max;
      sum = sum * factor + exp_score;
      for (uint j = 0u; j < n_per; ++j) {
        const uint d = d_base + j;
        if (d < D) {
          acc[j] = metal::fma(acc[j], factor, exp_score * float(v_cur[d]));
        }
      }
      k_cur += k_step;
      v_cur += v_step;
    }
  }

  if (lane == 0u) {
    maxs[o_row * size_t(p.blocks) + size_t(block)] = best;
    sums[o_row * size_t(p.blocks) + size_t(block)] = sum;
  }
  for (uint j = 0u; j < n_per; ++j) {
    const uint d = d_base + j;
    if (d < D) {
      p_out[d] = acc[j];
    }
  }
}

// Shared-row Pass 1 for multi-row speculative verify (`L >= 2`, `window == 0 || S <= window`,
// `D % 32 == 0 && D <= 128`). Each simdgroup carries `RPS` query rows and reads each K/V token
// ONCE for all `RPS` rows while preserving exact 1-row `p1` per-block arithmetic (0-ULP parity).
template <typename T, int RPS>
kernel void rumlx_inkling2_banded_sink_attn_p1_shared_impl(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device T* v [[buffer(2)]],
    const device T* rel [[buffer(3)]],
    const device T* sink [[buffer(4)]],
    device float* partials [[buffer(5)]],
    device float* maxs [[buffer(6)]],
    device float* sums [[buffer(7)]],
    constant Inkling2BandedAttnParams& p [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
  constexpr uint MAX_PER = 4u; // D <= 128 -> n_per <= 4
  constexpr float FINITE_MIN = -3.402823466e+38f;

  const int gqa = p.HQ / p.HKV;
  const int kv_head = int(tg_pos.x) / p.gqa_chunks;
  const int g_chunk = int(tg_pos.x) % p.gqa_chunks;
  const int g_in_kv = g_chunk * p.gqa_tg + int(lid.y);
  const int b = int(tg_pos.y);
  const int groups = (p.L + RPS - 1) / RPS;
  const int block = int(tg_pos.z) / groups;
  const int grp = int(tg_pos.z) % groups;
  const int base_row = grp * RPS;
  const int count = min(RPS, p.L - base_row);
  if (kv_head >= p.HKV || g_in_kv >= gqa || b >= p.B || block >= p.blocks || count <= 0) {
    return;
  }

  const int qh = kv_head * gqa + g_in_kv;
  const uint lane = lid.x;
  const uint D = uint(p.D);
  const uint n_per = D >> 5u;
  const uint d_base = lane * n_per;

  float qv[RPS][MAX_PER];
  float acc[RPS][MAX_PER];
  float best[RPS];
  float sum[RPS];
  int n_keys[RPS];
  const device T* relp[RPS];

#pragma clang loop unroll(full)
  for (int r = 0; r < RPS; ++r) {
    const int row = min(base_row + r, p.L - 1);
    const device T* qp = q + size_t(b) * size_t(p.q_stride_b) +
        size_t(qh) * size_t(p.q_stride_h) + size_t(row) * size_t(p.q_stride_l) + d_base;
    for (uint j = 0u; j < n_per; ++j) {
      qv[r][j] = float(qp[j]) * p.scale;
      acc[r][j] = 0.0f;
    }
    const int a_row = p.S - p.L + row;
    n_keys[r] = (r < count && a_row >= 0) ? (a_row + 1) : 0;
    relp[r] = rel + ((size_t(b) * size_t(p.L) + size_t(row)) * size_t(p.HQ) + size_t(qh)) * size_t(p.R);
    best[r] = FINITE_MIN;
    sum[r] = 0.0f;
    if (block == 0 && r < count && a_row >= 0) {
      best[r] = float(sink[(size_t(b) * size_t(p.L) + size_t(row)) * size_t(p.HQ) + size_t(qh)]);
      sum[r] = 1.0f;
    }
  }

  const int n_max = n_keys[count - 1];
  const device T* k_cur = k + size_t(b) * size_t(p.k_stride_b) +
      size_t(kv_head) * size_t(p.k_stride_h) + size_t(block) * size_t(p.k_stride_s) + d_base;
  const device T* v_cur = v + size_t(b) * size_t(p.v_stride_b) +
      size_t(kv_head) * size_t(p.v_stride_h) + size_t(block) * size_t(p.v_stride_s) + d_base;
  const size_t k_step = size_t(p.blocks) * size_t(p.k_stride_s);
  const size_t v_step = size_t(p.blocks) * size_t(p.v_stride_s);

  for (int i = block; i < n_max; i += p.blocks) {
    T kr[MAX_PER];
    T vr[MAX_PER];
    for (uint j = 0u; j < n_per; ++j) {
      kr[j] = k_cur[j];
      vr[j] = v_cur[j];
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < RPS; ++r) {
      if (i < n_keys[r]) {
        const int dist = n_keys[r] - 1 - i;
        const float bias = (dist < p.R) ? float(relp[r][dist]) : 0.0f;
        float dot = 0.0f;
        for (uint j = 0u; j < n_per; ++j) {
          dot = metal::fma(qv[r][j], float(kr[j]), dot);
        }
        const float score = simd_sum(dot) + bias;
        const float new_max = max(best[r], score);
        const float factor = metal::fast::exp(best[r] - new_max);
        const float exp_score = metal::fast::exp(score - new_max);
        best[r] = new_max;
        sum[r] = sum[r] * factor + exp_score;
        for (uint j = 0u; j < n_per; ++j) {
          acc[r][j] = metal::fma(acc[r][j], factor, exp_score * float(vr[j]));
        }
      }
    }
    k_cur += k_step;
    v_cur += v_step;
  }

  for (int r = 0; r < count; ++r) {
    const int row = base_row + r;
    const size_t o_row = (size_t(b) * size_t(p.HQ) + size_t(qh)) * size_t(p.L) + size_t(row);
    if (lane == 0u) {
      maxs[o_row * size_t(p.blocks) + size_t(block)] = best[r];
      sums[o_row * size_t(p.blocks) + size_t(block)] = sum[r];
    }
    device float* p_out = partials + (o_row * size_t(p.blocks) + size_t(block)) * size_t(D);
    for (uint j = 0u; j < n_per; ++j) {
      p_out[d_base + j] = acc[r][j];
    }
  }
}

template <typename T>
kernel void rumlx_inkling2_banded_sink_attn_p2_impl(
    const device float* partials [[buffer(0)]],
    const device float* maxs [[buffer(1)]],
    const device float* sums [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant Inkling2BandedAttnParams& p [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
  constexpr uint MAX_D = 256u;
  constexpr uint MAX_PER = MAX_D / 32u;
  constexpr float FINITE_MIN = -3.402823466e+38f;

  const int h = int(tg_pos.x);
  const int row = int(tg_pos.y);
  const int b = int(tg_pos.z);
  if (h >= p.HQ || row >= p.L || b >= p.B) {
    return;
  }

  const uint lane = lid.x;
  const uint D = uint(p.D);
  const uint n_per = (D + 31u) / 32u;
  const uint d_base = lane * n_per;
  const size_t o_row = (size_t(b) * size_t(p.HQ) + size_t(h)) * size_t(p.L) + size_t(row);
  const size_t blk_base = o_row * size_t(p.blocks);

  const float m = (int(lane) < p.blocks) ? maxs[blk_base + size_t(lane)] : FINITE_MIN;
  const float s = (int(lane) < p.blocks) ? sums[blk_base + size_t(lane)] : 0.0f;
  const float g_max = simd_max(m);
  const float w = (int(lane) < p.blocks && s > 0.0f) ? metal::fast::exp(m - g_max) : 0.0f;
  const float g_sum = simd_sum(s * w);
  const float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

  float acc[MAX_PER];
  for (uint j = 0u; j < n_per; ++j) {
    acc[j] = 0.0f;
  }
  const device float* p_row = partials + blk_base * size_t(D);
  for (int blk = 0; blk < p.blocks; ++blk) {
    const float wb = simd_shuffle(w, ushort(blk));
    if (wb != 0.0f) {
      const device float* pb = p_row + size_t(blk) * size_t(D);
      for (uint j = 0u; j < n_per; ++j) {
        const uint d = d_base + j;
        if (d < D) {
          acc[j] = metal::fma(pb[d], wb, acc[j]);
        }
      }
    }
  }

  device T* op = out + o_row * size_t(D);
  for (uint j = 0u; j < n_per; ++j) {
    const uint d = d_base + j;
    if (d < D) {
      op[d] = T(acc[j] * inv);
    }
  }
}

#define INST_BANDED_ATTN(TNAME, T)                                                            \
  template [[host_name("rumlx_inkling2_banded_sink_attn_p1_" #TNAME)]]                        \
  kernel void rumlx_inkling2_banded_sink_attn_p1_impl<T>(                                     \
      const device T*, const device T*, const device T*, const device T*, const device T*,    \
      device float*, device float*, device float*, constant Inkling2BandedAttnParams&,        \
      uint3, uint3);                                                                          \
  template [[host_name("rumlx_inkling2_banded_sink_attn_p1_shared_r2_" #TNAME)]]              \
  kernel void rumlx_inkling2_banded_sink_attn_p1_shared_impl<T, 2>(                           \
      const device T*, const device T*, const device T*, const device T*, const device T*,    \
      device float*, device float*, device float*, constant Inkling2BandedAttnParams&,        \
      uint3, uint3);                                                                          \
  template [[host_name("rumlx_inkling2_banded_sink_attn_p1_shared_r4_" #TNAME)]]              \
  kernel void rumlx_inkling2_banded_sink_attn_p1_shared_impl<T, 4>(                           \
      const device T*, const device T*, const device T*, const device T*, const device T*,    \
      device float*, device float*, device float*, constant Inkling2BandedAttnParams&,        \
      uint3, uint3);                                                                          \
  template [[host_name("rumlx_inkling2_banded_sink_attn_p2_" #TNAME)]]                        \
  kernel void rumlx_inkling2_banded_sink_attn_p2_impl<T>(                                     \
      const device float*, const device float*, const device float*, device T*,               \
      constant Inkling2BandedAttnParams&, uint3, uint3);

INST_BANDED_ATTN(bf16, bfloat)
INST_BANDED_ATTN(fp16, half)
INST_BANDED_ATTN(f32, float)

// ============================================================================
// 5. FP32 Unbiased Sigmoid MoE Router (`sigmoid + bias` select, unbiased weight)
// ============================================================================

struct Inkling2RouteParams {
  int32_t N;
  int32_t E;
  int32_t K;
  float route_scale;
};

kernel void rumlx_inkling2_route_topk(
    const device float* logits [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device uint32_t* inds [[buffer(2)]],
    device float* weights [[buffer(3)]],
    constant Inkling2RouteParams& p [[buffer(4)]],
    uint tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint MAX_PER = 16u; // Up to 512 experts
  constexpr uint MAX_K = 16u;

  const uint row = tg_pos;
  if (int(row) >= p.N) {
    return;
  }

  const uint E = uint(p.E);
  const uint K = uint(p.K);
  const uint per = (E + 31u) / 32u;

  float sc[MAX_PER];
  float key[MAX_PER];
  for (uint j = 0u; j < per; ++j) {
    const uint e = lane + 32u * j;
    if (e < E) {
      const float s = 1.0f / (1.0f + metal::precise::exp(-logits[size_t(row) * size_t(E) + size_t(e)]));
      sc[j] = s;
      key[j] = s + bias[e];
    } else {
      sc[j] = 0.0f;
      key[j] = -INFINITY;
    }
  }

  float picked[MAX_K];
  uint32_t chosen[MAX_K];
  float total = 0.0f;

  for (uint k = 0u; k < K; ++k) {
    float best = -INFINITY;
    uint bj = 0u;
    for (uint j = 0u; j < per; ++j) {
      if (key[j] > best) {
        best = key[j];
        bj = j;
      }
    }
    const float top = simd_max(best);
    const uint mine = (best == top && top > -INFINITY) ? (lane + 32u * bj) : 0xFFFFFFFFu;
    const uint win = simd_min(mine);
    const float s = (win < E && lane == (win & 31u)) ? sc[win >> 5u] : 0.0f;
    const float s_unbiased = simd_sum(s);
    if (win < E && lane == (win & 31u)) {
      key[win >> 5u] = -INFINITY;
    }
    picked[k] = s_unbiased;
    chosen[k] = (win < E) ? win : 0u;
    total += s_unbiased;
  }

  if (lane == 0u) {
    const float norm = p.route_scale / (total + 1e-20f);
    for (uint k = 0u; k < K; ++k) {
      inds[size_t(row) * size_t(K) + size_t(k)] = chosen[k];
      weights[size_t(row) * size_t(K) + size_t(k)] = picked[k] * norm;
    }
  }
}

// ============================================================================
// 6. Interleaved / Split-Half `w13` `SiTU(gcap, ucap)` with Pre-Softcap NVFP4 Scale
// ============================================================================

struct Inkling2SituParams {
  int32_t N_routes;
  int32_t I;
  float gcap;
  float ucap;
  float inv_denom;
  int32_t has_global_scale;
  int32_t is_interleaved;
  int32_t num_experts;
};

template <typename T>
kernel void rumlx_inkling2_situ_interleaved_impl(
    const device T* w13_out [[buffer(0)]],
    const device float* global_scale [[buffer(1)]],
    const device uint32_t* expert_inds [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant Inkling2SituParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int i = int(gid.x);
  const int r = int(gid.y);
  if (i >= p.I || r >= p.N_routes) {
    return;
  }

  const size_t row_base = size_t(r) * size_t(2 * p.I);
  float g;
  float u;
  if (p.is_interleaved != 0) {
    g = float(w13_out[row_base + size_t(2 * i)]);
    u = float(w13_out[row_base + size_t(2 * i + 1)]);
  } else {
    g = float(w13_out[row_base + size_t(i)]);
    u = float(w13_out[row_base + size_t(p.I + i)]);
  }

  if (p.has_global_scale != 0) {
    const uint32_t e = expert_inds[r];
    const float gs =
        (p.num_experts > 0 && e < uint(p.num_experts)) ? global_scale[e] : 0.0f;
    const float s = gs * p.inv_denom;
    g *= s;
    u *= s;
  }

  const float gate_cap = metal::precise::tanh(g / p.gcap) * p.gcap;
  const float sig = 1.0f / (1.0f + metal::precise::exp(-g));
  const float up_cap = metal::precise::tanh(u / p.ucap) * p.ucap;
  out[size_t(r) * size_t(p.I) + size_t(i)] = T(gate_cap * sig * up_cap);
}

template [[host_name("rumlx_inkling2_situ_interleaved_bf16")]]
kernel void rumlx_inkling2_situ_interleaved_impl<bfloat>(
    const device bfloat*, const device float*, const device uint32_t*,
    device bfloat*, constant Inkling2SituParams&, uint2);

template [[host_name("rumlx_inkling2_situ_interleaved_fp16")]]
kernel void rumlx_inkling2_situ_interleaved_impl<half>(
    const device half*, const device float*, const device uint32_t*,
    device half*, constant Inkling2SituParams&, uint2);

template [[host_name("rumlx_inkling2_situ_interleaved_f32")]]
kernel void rumlx_inkling2_situ_interleaved_impl<float>(
    const device float*, const device float*, const device uint32_t*,
    device float*, constant Inkling2SituParams&, uint2);

// ============================================================================
// 7. Fused Attention-Residuals + Unit-RMS + Optional Output RMSNorm & Cast
// ============================================================================

struct Inkling2AttnResParams {
  int32_t rows;
  int32_t H;
  int32_t Q;
  int32_t num_blocks; // 0..=6
  int32_t nw;         // 1 or Q when has_norm != 0
  int32_t has_norm;
  int32_t want_f32;
  int32_t want_pn;
  float scale;
  float unit_eps;
  float norm_eps;
  int32_t skip_partial_norm;
};

template <typename InT, typename OutT>
kernel void rumlx_inkling2_attn_res_fused_impl(
    const device InT* partial [[buffer(0)]],
    const device float* query [[buffer(1)]],
    const device float* norm_w [[buffer(2)]],
    const device float* b0 [[buffer(3)]],
    const device float* b1 [[buffer(4)]],
    const device float* b2 [[buffer(5)]],
    const device float* b3 [[buffer(6)]],
    const device float* b4 [[buffer(7)]],
    const device float* b5 [[buffer(8)]],
    device OutT* out [[buffer(9)]],
    device float* out_f32 [[buffer(10)]],
    device float* out_pn [[buffer(11)]],
    constant Inkling2AttnResParams& p [[buffer(12)]],
    uint tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  constexpr uint TG = 256u;
  constexpr uint NSG = TG / 32u; // 8
  constexpr int MAX_SRC = 7;
  constexpr int MAX_Q = 4;
  constexpr int MAX_SLOTS = 16; // H <= 4096

  const int row = int(tg_pos);
  if (row >= p.rows) {
    return;
  }
  const uint lane = tid & 31u;
  const uint sg = tid >> 5u;
  const uint H = uint(p.H);
  const int Q = p.Q;
  const int nb = p.num_blocks;
  const int NS = nb + 1;
  const size_t base = size_t(row) * size_t(H);

  threadgroup float ps[4096];
  threadgroup float tg_sum[NSG];
  threadgroup float tg_red[MAX_SRC * MAX_Q][NSG];

  // Pass 1: unit-RMS of `partial` into shared `ps[0..H)` (or direct load when already unit-RMS).
  if (p.skip_partial_norm != 0) {
    for (uint h = tid; h < H; h += TG) {
      const float pv = float(partial[base + size_t(h)]);
      ps[h] = pv;
      if (p.want_pn != 0) {
        out_pn[base + size_t(h)] = pv;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    float sq = 0.0f;
    for (uint h = tid; h < H; h += TG) {
      const float v = float(partial[base + size_t(h)]);
      ps[h] = v;
      sq = metal::fma(v, v, sq);
    }
    const float sg_sq = simd_sum(sq);
    if (lane == 0u) {
      tg_sum[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sq = 0.0f;
    for (uint s = 0u; s < NSG; ++s) {
      tot_sq += tg_sum[s];
    }
    const float inv_u = metal::precise::rsqrt(tot_sq / float(H) + p.unit_eps);
    for (uint h = tid; h < H; h += TG) {
      const float pv = ps[h] * inv_u;
      ps[h] = pv;
      if (p.want_pn != 0) {
        out_pn[base + size_t(h)] = pv;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto load_src = [&](int s, uint h) -> float {
    if (s == nb) {
      return ps[h];
    }
    switch (s) {
      case 0: return b0[base + size_t(h)];
      case 1: return b1[base + size_t(h)];
      case 2: return b2[base + size_t(h)];
      case 3: return b3[base + size_t(h)];
      case 4: return b4[base + size_t(h)];
      default: return b5[base + size_t(h)];
    }
  };

  // Pass 2: dot products `src[s] . query[q]` + softmax over `s = 0..NS-1`.
  float dots[MAX_SRC * MAX_Q];
  for (int i = 0; i < NS * Q; ++i) {
    dots[i] = 0.0f;
  }
  for (uint h = tid; h < H; h += TG) {
    float sv[MAX_SRC];
    for (int s = 0; s < NS; ++s) {
      sv[s] = load_src(s, h);
    }
    for (int q = 0; q < Q; ++q) {
      const float qv = query[size_t(q) * size_t(H) + size_t(h)];
      for (int s = 0; s < NS; ++s) {
        dots[s * Q + q] = metal::fma(sv[s], qv, dots[s * Q + q]);
      }
    }
  }
  for (int i = 0; i < NS * Q; ++i) {
    const float v = simd_sum(dots[i]);
    if (lane == 0u) {
      tg_red[i][sg] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float w[MAX_SRC * MAX_Q];
  for (int i = 0; i < NS * Q; ++i) {
    float t = 0.0f;
    for (uint s = 0u; s < NSG; ++s) {
      t += tg_red[i][s];
    }
    w[i] = t * p.scale;
  }
  for (int q = 0; q < Q; ++q) {
    float mx = -INFINITY;
    for (int s = 0; s < NS; ++s) {
      mx = max(mx, w[s * Q + q]);
    }
    float z = 0.0f;
    for (int s = 0; s < NS; ++s) {
      const float e = metal::precise::exp(w[s * Q + q] - mx);
      w[s * Q + q] = e;
      z += e;
    }
    const float inv_z = 1.0f / z;
    for (int s = 0; s < NS; ++s) {
      w[s * Q + q] *= inv_z;
    }
  }

  // Pass 3: weighted mixture + optional RMSNorm & cast.
  if (p.has_norm == 0) {
    // Output shape `[rows, Q, H]` (same as `[B, L, Q, H]`)
    for (uint h = tid; h < H; h += TG) {
      float sv[MAX_SRC];
      for (int s = 0; s < NS; ++s) {
        sv[s] = load_src(s, h);
      }
      for (int q = 0; q < Q; ++q) {
        float m = 0.0f;
        for (int s = 0; s < NS; ++s) {
          m = metal::fma(w[s * Q + q], sv[s], m);
        }
        out[(size_t(row) * size_t(Q) + size_t(q)) * size_t(H) + size_t(h)] = OutT(m);
      }
    }
  } else {
    // Output shape `[Q, rows, H]` (same as `[Q, B, L, H]`) so each query slice is contiguous.
    for (int q = 0; q < Q; ++q) {
      float mv[MAX_SLOTS];
      float sq_m = 0.0f;
      int slot = 0;
      for (uint h = tid; h < H; h += TG, ++slot) {
        float m = 0.0f;
        for (int s = 0; s < NS; ++s) {
          m = metal::fma(w[s * Q + q], load_src(s, h), m);
        }
        mv[slot] = m;
        sq_m = metal::fma(m, m, sq_m);
      }
      const float sg_sqm = simd_sum(sq_m);
      if (lane == 0u) {
        tg_sum[sg] = sg_sqm;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float tot_sqm = 0.0f;
      for (uint s = 0u; s < NSG; ++s) {
        tot_sqm += tg_sum[s];
      }
      const float inv_m = metal::precise::rsqrt(tot_sqm / float(H) + p.norm_eps);
      const int wq = (p.nw > 1) ? q : 0;
      slot = 0;
      for (uint h = tid; h < H; h += TG, ++slot) {
        const OutT o = OutT(mv[slot] * inv_m * norm_w[size_t(wq) * size_t(H) + size_t(h)]);
        const size_t dst =
            (size_t(q) * size_t(p.rows) + size_t(row)) * size_t(H) + size_t(h);
        out[dst] = o;
        if (p.want_f32 != 0) {
          out_f32[dst] = float(o);
        }
      }
      if (q + 1 < Q) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

#define INST_ATTN_RES(SUFFIX, INT, OUTT)                                                      \
  template [[host_name("rumlx_inkling2_attn_res_fused_" #SUFFIX)]]                            \
  kernel void rumlx_inkling2_attn_res_fused_impl<INT, OUTT>(                                  \
      const device INT*, const device float*, const device float*,                            \
      const device float*, const device float*, const device float*,                          \
      const device float*, const device float*, const device float*,                          \
      device OUTT*, device float*, device float*, constant Inkling2AttnResParams&, uint, uint);

INST_ATTN_RES(bf16_bf16, bfloat, bfloat)
INST_ATTN_RES(bf16_f32, bfloat, float)
INST_ATTN_RES(f32_bf16, float, bfloat)
INST_ATTN_RES(f32_f32, float, float)
INST_ATTN_RES(fp16_fp16, half, half)
INST_ATTN_RES(fp16_f32, half, float)
INST_ATTN_RES(f32_fp16, float, half)

// ============================================================================
// 8. Fused BF16 Loop Controller (`down_bf16`, `gates_bf16`, `loop_out`)
// ============================================================================

struct Inkling2LoopDownParams {
  int32_t rows;
  int32_t H;
  int32_t R;
  int32_t n;
  int32_t m0;
  int32_t xq_multi;
  float unit_eps;
  int32_t _pad0;
};

kernel void rumlx_inkling2_loop_down_bf16(
    const device float* mixed [[buffer(0)]],
    const device float* messages [[buffer(1)]],
    const device bfloat* down_t [[buffer(2)]],
    device float* low [[buffer(3)]],
    constant Inkling2LoopDownParams& p [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint TG = 128u;
  constexpr uint NSG = 4u;
  constexpr int MAX_STEPS = 8; // H <= 4096 => VECS <= 1024 => <= 8 steps of 128

  const uint r = tg_pos.x;
  const uint i = tg_pos.y;
  const uint row = tg_pos.z;
  if (int(r) >= p.R || int(i) >= p.n || int(row) >= p.rows) {
    return;
  }
  const uint lane = tid & 31u;
  const uint sg = tid >> 5u;
  const uint H = uint(p.H);
  const uint VECS = H >> 2u;

  const size_t x_off = (p.xq_multi != 0 ? (size_t(row) * 3u + size_t(i)) : size_t(row)) * size_t(H);
  const size_t m_off = (size_t(row) * 4u + size_t(p.m0) + size_t(i)) * size_t(H);
  const device float4* xp = reinterpret_cast<const device float4*>(mixed + x_off);
  const device float4* mp = reinterpret_cast<const device float4*>(messages + m_off);

  const size_t d_base = (size_t(i) * 2u * size_t(p.R) + size_t(r)) * size_t(H);
  const device uint2* dxp = reinterpret_cast<const device uint2*>(down_t + d_base);
  const device uint2* dmp =
      reinterpret_cast<const device uint2*>(down_t + d_base + size_t(p.R) * size_t(H));

  float4 xv[MAX_STEPS];
  float4 mv[MAX_STEPS];
  float sx = 0.0f;
  float sm = 0.0f;
  int step = 0;
  for (uint idx = tid; idx < VECS; idx += TG, ++step) {
    const float4 xw = xp[idx];
    const float4 mw = mp[idx];
    xv[step] = xw;
    mv[step] = mw;
    sx = metal::fma(xw.x, xw.x, sx);
    sx = metal::fma(xw.y, xw.y, sx);
    sx = metal::fma(xw.z, xw.z, sx);
    sx = metal::fma(xw.w, xw.w, sx);
    sm = metal::fma(mw.x, mw.x, sm);
    sm = metal::fma(mw.y, mw.y, sm);
    sm = metal::fma(mw.z, mw.z, sm);
    sm = metal::fma(mw.w, mw.w, sm);
  }

  threadgroup float sgs[8];
  const float ssx = simd_sum(sx);
  const float ssm = simd_sum(sm);
  if (lane == 0u) {
    sgs[sg] = ssx;
    sgs[4u + sg] = ssm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_x =
      metal::precise::rsqrt((sgs[0] + sgs[1] + sgs[2] + sgs[3]) / float(H) + p.unit_eps);
  const float inv_m =
      metal::precise::rsqrt((sgs[4] + sgs[5] + sgs[6] + sgs[7]) / float(H) + p.unit_eps);

  float acc = 0.0f;
  step = 0;
  for (uint idx = tid; idx < VECS; idx += TG, ++step) {
    const float4 xw = xv[step];
    const float4 mw = mv[step];
    const uint2 dx = dxp[idx];
    const uint2 dm = dmp[idx];
    acc = metal::fma(float(bfloat(xw.x * inv_x)), as_type<float>(dx.x << 16u), acc);
    acc = metal::fma(float(bfloat(xw.y * inv_x)), as_type<float>(dx.x & 0xFFFF0000u), acc);
    acc = metal::fma(float(bfloat(xw.z * inv_x)), as_type<float>(dx.y << 16u), acc);
    acc = metal::fma(float(bfloat(xw.w * inv_x)), as_type<float>(dx.y & 0xFFFF0000u), acc);
    acc = metal::fma(float(bfloat(mw.x * inv_m)), as_type<float>(dm.x << 16u), acc);
    acc = metal::fma(float(bfloat(mw.y * inv_m)), as_type<float>(dm.x & 0xFFFF0000u), acc);
    acc = metal::fma(float(bfloat(mw.z * inv_m)), as_type<float>(dm.y << 16u), acc);
    acc = metal::fma(float(bfloat(mw.w * inv_m)), as_type<float>(dm.y & 0xFFFF0000u), acc);
  }
  const float sa = simd_sum(acc);
  threadgroup float sgs_a[NSG];
  if (lane == 0u) {
    sgs_a[sg] = sa;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    low[(size_t(i) * size_t(p.rows) + size_t(row)) * size_t(p.R) + size_t(r)] =
        float(bfloat(sgs_a[0] + sgs_a[1] + sgs_a[2] + sgs_a[3]));
  }
}

struct Inkling2LoopGatesParams {
  int32_t rows;
  int32_t H;
  int32_t R;
  int32_t n;
};

kernel void rumlx_inkling2_loop_gates_bf16(
    const device float* low [[buffer(0)]],
    const device bfloat* gf_t [[buffer(1)]],
    device float* gates [[buffer(2)]],
    constant Inkling2LoopGatesParams& p [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint COLS_PER_SG = 4u;
  const uint lane = tid & 31u;
  const uint sg = tid >> 5u;
  const uint h0 = (tg_pos.x * 4u + sg) * COLS_PER_SG;
  const uint n_idx = tg_pos.y;
  const uint row = tg_pos.z;
  if (int(n_idx) >= p.n || int(row) >= p.rows) {
    return;
  }

  const uint R_WORDS = uint(p.R) >> 1u;
  const size_t nr = size_t(n_idx) * size_t(p.rows) + size_t(row);
  const device uint* gfp =
      reinterpret_cast<const device uint*>(gf_t + size_t(n_idx) * size_t(p.H) * 2u * size_t(p.R));
  const device float* lrow = low + nr * size_t(p.R);

  for (uint c = 0u; c < COLS_PER_SG; ++c) {
    const uint h = h0 + c;
    if (int(h) >= p.H) {
      break;
    }
    const size_t gbase = size_t(h) * 2u * size_t(R_WORDS);
    float g_acc = 0.0f;
    float f_acc = 0.0f;
    for (uint r_idx = lane; r_idx < R_WORDS; r_idx += 32u) {
      const float l0 = lrow[r_idx * 2u];
      const float l1 = lrow[r_idx * 2u + 1u];
      const uint g_word = gfp[gbase + size_t(r_idx)];
      const uint f_word = gfp[gbase + size_t(R_WORDS) + size_t(r_idx)];
      g_acc = metal::fma(l0, as_type<float>(g_word << 16u), g_acc);
      g_acc = metal::fma(l1, as_type<float>(g_word & 0xFFFF0000u), g_acc);
      f_acc = metal::fma(l0, as_type<float>(f_word << 16u), f_acc);
      f_acc = metal::fma(l1, as_type<float>(f_word & 0xFFFF0000u), f_acc);
    }
    g_acc = simd_sum(g_acc);
    f_acc = simd_sum(f_acc);
    if (lane == 0u) {
      gates[nr * size_t(2 * p.H) + size_t(h)] = g_acc;
      gates[nr * size_t(2 * p.H) + size_t(p.H) + size_t(h)] = f_acc;
    }
  }
}

struct Inkling2LoopOutParams {
  int32_t rows;
  int32_t H;
  int32_t n;
  int32_t m0;
  int32_t xq_multi;
  int32_t nw;
  int32_t want_f32;
  float norm_eps;
};

template <typename OutT>
kernel void rumlx_inkling2_loop_out_impl(
    const device float* gates [[buffer(0)]],
    const device float* mixed [[buffer(1)]],
    const device float* messages [[buffer(2)]],
    const device float* norm_w [[buffer(3)]],
    device OutT* out [[buffer(4)]],
    device float* out_f32 [[buffer(5)]],
    constant Inkling2LoopOutParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint TG = 256u;
  constexpr uint NSG = 8u;
  constexpr int MAX_SLOTS = 16;

  const int row = int(tg_pos.x);
  const int i = int(tg_pos.y);
  if (row >= p.rows || i >= p.n) {
    return;
  }
  const uint lane = tid & 31u;
  const uint sg = tid >> 5u;
  const uint H = uint(p.H);

  const size_t nr = size_t(i) * size_t(p.rows) + size_t(row);
  const size_t g_off = nr * size_t(2 * p.H);
  const size_t x_off = (p.xq_multi != 0 ? (size_t(row) * 3u + size_t(i)) : size_t(row)) * size_t(H);
  const size_t m_off = (size_t(row) * 4u + size_t(p.m0) + size_t(i)) * size_t(H);

  float yv[MAX_SLOTS];
  float sq = 0.0f;
  int slot = 0;
  for (uint h = tid; h < H; h += TG, ++slot) {
    const float g = metal::precise::tanh(gates[g_off + size_t(h)]);
    const float f = metal::precise::tanh(gates[g_off + size_t(H) + size_t(h)]);
    const float y = (1.0f - f) * mixed[x_off + size_t(h)] + g * messages[m_off + size_t(h)];
    yv[slot] = y;
    sq = metal::fma(y, y, sq);
  }

  threadgroup float tg_sum[NSG];
  const float sg_sq = simd_sum(sq);
  if (lane == 0u) {
    tg_sum[sg] = sg_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint s = 0u; s < NSG; ++s) {
    tot += tg_sum[s];
  }
  const float inv = metal::precise::rsqrt(tot / float(H) + p.norm_eps);
  const int wq = (p.nw > 1) ? i : 0;

  slot = 0;
  for (uint h = tid; h < H; h += TG, ++slot) {
    const OutT o = OutT(yv[slot] * inv * norm_w[size_t(wq) * size_t(H) + size_t(h)]);
    const size_t dst = nr * size_t(H) + size_t(h);
    out[dst] = o;
    if (p.want_f32 != 0) {
      out_f32[dst] = float(o);
    }
  }
}

template [[host_name("rumlx_inkling2_loop_out_bf16")]]
kernel void rumlx_inkling2_loop_out_impl<bfloat>(
    const device float*, const device float*, const device float*, const device float*,
    device bfloat*, device float*, constant Inkling2LoopOutParams&, uint2, uint);
template [[host_name("rumlx_inkling2_loop_out_fp16")]]
kernel void rumlx_inkling2_loop_out_impl<half>(
    const device float*, const device float*, const device float*, const device float*,
    device half*, device float*, constant Inkling2LoopOutParams&, uint2, uint);
template [[host_name("rumlx_inkling2_loop_out_f32")]]
kernel void rumlx_inkling2_loop_out_impl<float>(
    const device float*, const device float*, const device float*, const device float*,
    device float*, device float*, constant Inkling2LoopOutParams&, uint2, uint);

// ============================================================================
// 9. Fused Output Gate (`attended [B,HQ,L,D] * sigmoid(gate [B,L,HQ*D])`)
// ============================================================================

struct Inkling2OutputGateParams {
  int32_t B;
  int32_t HQ;
  int32_t L;
  int32_t D;
};

template <typename T>
kernel void rumlx_inkling2_output_gate_impl(
    const device T* attended [[buffer(0)]],
    const device T* gate [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant Inkling2OutputGateParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x);
  const int t = int(gid.y);
  const int b = int(gid.z);
  const int DQ = p.HQ * p.D;
  if (c >= DQ || t >= p.L || b >= p.B) {
    return;
  }
  const int h = c / p.D;
  const int d = c - h * p.D;
  const size_t a_idx =
      ((size_t(b) * size_t(p.HQ) + size_t(h)) * size_t(p.L) + size_t(t)) * size_t(p.D) + size_t(d);
  const size_t g_idx = (size_t(b) * size_t(p.L) + size_t(t)) * size_t(DQ) + size_t(c);
  const float av = float(attended[a_idx]);
  const float gv = float(gate[g_idx]);
  const float sig = 1.0f / (1.0f + metal::precise::exp(-gv));
  out[g_idx] = T(av * sig);
}

template [[host_name("rumlx_inkling2_output_gate_bf16")]]
kernel void rumlx_inkling2_output_gate_impl<bfloat>(
    const device bfloat*, const device bfloat*, device bfloat*,
    constant Inkling2OutputGateParams&, uint3);
template [[host_name("rumlx_inkling2_output_gate_fp16")]]
kernel void rumlx_inkling2_output_gate_impl<half>(
    const device half*, const device half*, device half*,
    constant Inkling2OutputGateParams&, uint3);
template [[host_name("rumlx_inkling2_output_gate_f32")]]
kernel void rumlx_inkling2_output_gate_impl<float>(
    const device float*, const device float*, device float*,
    constant Inkling2OutputGateParams&, uint3);

// ============================================================================
// 10. Row-Exact FP32 MoE Router GEMV (`x [N, H] @ w^T [H, E]`)
// ============================================================================

struct Inkling2RouterGemvParams {
  int32_t N;
  int32_t E;
  int32_t H;
  int32_t _pad0;
};

kernel void rumlx_inkling2_router_gemv(
    const device float* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant Inkling2RouterGemvParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]) {
  const int e = int(tg_pos.x) * 4 + int(lid.y);
  const int row = int(tg_pos.y);
  if (e >= p.E || row >= p.N) {
    return;
  }
  const uint lane = lid.x;
  const device float* xr = x + size_t(row) * size_t(p.H);
  const device float* wr = w + size_t(e) * size_t(p.H);

  float acc = 0.0f;
  const int h4 = p.H & ~3;
  const device float4* x4 = reinterpret_cast<const device float4*>(xr);
  const device float4* w4 = reinterpret_cast<const device float4*>(wr);
  const int n4 = h4 >> 2;
  for (int i = int(lane); i < n4; i += 32) {
    const float4 xv = x4[i];
    const float4 wv = w4[i];
    acc = metal::fma(xv.x, wv.x, acc);
    acc = metal::fma(xv.y, wv.y, acc);
    acc = metal::fma(xv.z, wv.z, acc);
    acc = metal::fma(xv.w, wv.w, acc);
  }
  for (int i = h4 + int(lane); i < p.H; i += 32) {
    acc = metal::fma(xr[i], wr[i], acc);
  }
  const float tot = simd_sum(acc);
  if (lane == 0u) {
    logits[size_t(row) * size_t(p.E) + size_t(e)] = tot;
  }
}

// ============================================================================
// 11. Fused MoE Weighted Combine + Optional NVFP4 Scale + Causal Short Conv
// ============================================================================

struct Inkling2MoeShortConvParams {
  int32_t B;
  int32_t L;
  int32_t C;
  int32_t K_conv;
  int32_t K_exp;
  int32_t has_gs;
  int32_t num_experts;
  float conv_scale;
  float inv_denom;
  int32_t _pad0;
};

template <typename T>
kernel void rumlx_inkling2_moe_short_conv_impl(
    const device T* z [[buffer(0)]],
    const device float* weights [[buffer(1)]],
    const device float* gscale [[buffer(2)]],
    const device uint32_t* inds [[buffer(3)]],
    const device T* w [[buffer(4)]],
    const device float* state [[buffer(5)]],
    const device float* residual [[buffer(6)]],
    device T* out [[buffer(7)]],
    device float* xp [[buffer(8)]],
    constant Inkling2MoeShortConvParams& p [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x);
  const int y = int(gid.y);
  const int b = int(gid.z);
  const int P = p.K_conv - 1;
  if (c >= p.C || y >= (P + p.L) || b >= p.B) {
    return;
  }

  const size_t state_stride_b = size_t(P) * size_t(p.C);
  const device float* srow = state + size_t(b) * state_stride_b + size_t(c);

  auto read_padded = [&](int idx) -> float {
    if (idx < P) {
      return srow[size_t(idx) * size_t(p.C)];
    }
    const int tok = idx - P;
    const size_t row = size_t(b) * size_t(p.L) + size_t(tok);
    const device T* zrow = z + row * size_t(p.K_exp) * size_t(p.C) + size_t(c);
    const device float* wts = weights + row * size_t(p.K_exp);
    const device uint32_t* erow = inds + row * size_t(p.K_exp);
    float sum = 0.0f;
    for (int e = 0; e < p.K_exp; ++e) {
      float wt = wts[e];
      if (p.has_gs != 0) {
        const uint32_t eid = erow[e];
        const float gs = (p.num_experts > 0 && eid < uint(p.num_experts)) ? gscale[eid] : 0.0f;
        wt *= gs * p.inv_denom;
      }
      sum += float(zrow[size_t(e) * size_t(p.C)]) * wt;
    }
    return float(T(sum));
  };

  const float own = read_padded(y);
  xp[(size_t(b) * size_t(P + p.L) + size_t(y)) * size_t(p.C) + size_t(c)] = own;
  if (y < P) {
    return;
  }

  const int t = y - P;
  const device T* wrow = w + size_t(c) * size_t(p.K_conv);
  float acc = float(wrow[0]) * ((p.K_conv == 1) ? own : read_padded(t));
  for (int j = 1; j < p.K_conv; ++j) {
    const float val = (j == P) ? own : read_padded(t + j);
    acc = acc + float(wrow[j]) * val;
  }
  const float conv = float(T(acc));
  const float res = (conv + own) * p.conv_scale;
  const float v = residual[(size_t(b) * size_t(p.L) + size_t(t)) * size_t(p.C) + size_t(c)] +
                  float(T(res));
  out[(size_t(b) * size_t(p.L) + size_t(t)) * size_t(p.C) + size_t(c)] = T(v);
}

template [[host_name("rumlx_inkling2_moe_short_conv_bf16")]]
kernel void rumlx_inkling2_moe_short_conv_impl<bfloat>(
    const device bfloat*, const device float*, const device float*, const device uint32_t*,
    const device bfloat*, const device float*, const device float*, device bfloat*, device float*,
    constant Inkling2MoeShortConvParams&, uint3);
template [[host_name("rumlx_inkling2_moe_short_conv_fp16")]]
kernel void rumlx_inkling2_moe_short_conv_impl<half>(
    const device half*, const device float*, const device float*, const device uint32_t*,
    const device half*, const device float*, const device float*, device half*, device float*,
    constant Inkling2MoeShortConvParams&, uint3);
template [[host_name("rumlx_inkling2_moe_short_conv_f32")]]
kernel void rumlx_inkling2_moe_short_conv_impl<float>(
    const device float*, const device float*, const device float*, const device uint32_t*,
    const device float*, const device float*, const device float*, device float*, device float*,
    constant Inkling2MoeShortConvParams&, uint3);

// ============================================================================
// 12. Expert-Sorted Zero-Spill NVFP4 / MXFP8 MoE GEMV + Fused Interleaved SiTU
//     (1-expert view 50MB flush bypass + half4 SIMD decode + L2 expert locality)
// ============================================================================

inline float ink2_fp4_value(uint bits) {
  half converted = as_type<half>(ushort((bits & 7u) << 9u));
  converted *= half(16384.0h);
  return float((bits & 8u) ? -converted : converted);
}

inline float4 ink2_fp4_x4(uint16_t bits16) {
  const ushort4 nib = ushort4(
      bits16 & 15u, (bits16 >> 4u) & 15u, (bits16 >> 8u) & 15u, (bits16 >> 12u) & 15u);
  const ushort4 sign = (nib & 8u) << 12u;
  const ushort4 mag = (nib & 7u) << 9u;
  return float4(as_type<half4>(mag | sign) * half(16384.0h));
}

inline float ink2_fp8_value(uint bits) {
  const uint16_t v = uint16_t(bits & 127u);
  const uint16_t sign_bit = uint16_t(((bits >> 7u) & 1u) << 15u);
  const uint16_t u = uint16_t((v << 7u) | (((v + 1u) >> 7u) << 14u) | sign_bit);
  const half converted = as_type<half>(u);
  return float(converted * half(256.0h));
}

inline float4 ink2_fp8_x4(uint32_t wword) {
  const ushort4 b = ushort4(
      wword & 255u, (wword >> 8u) & 255u, (wword >> 16u) & 255u, (wword >> 24u) & 255u);
  const ushort4 v = b & 127u;
  const ushort4 sign = (b & 128u) << 8u;
  const ushort4 u = (v << 7u) | (((v + 1u) >> 7u) << 14u) | sign;
  return float4(as_type<half4>(u) * half(256.0h));
}

inline float ink2_e8m0_value(uint8_t bits) {
  return as_type<float>(
      bits == 0 ? 0x400000u : (bits == 0xFF ? 0x7FC00000u : (uint(bits) << 23u)));
}

struct Inkling2ExpertScanParams {
  int32_t n_pairs;
  int32_t num_experts;
};

// Single-threadgroup counting sort emitting `order[0..n_pairs)` grouped by expert ID
// so pairs sharing an expert run back-to-back on the same N-tile (L1/L2 hit, zero spill!).
kernel void rumlx_inkling2_expert_sort(
    const device uint32_t* rhs [[buffer(0)]],
    device uint32_t* order [[buffer(1)]],
    constant Inkling2ExpertScanParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint TG = 128u;
  threadgroup uint32_t tg_rhs[256];
  threadgroup uint32_t tg_cnt[512];
  threadgroup uint32_t tg_off[512];

  for (uint i = tid; i < uint(p.n_pairs); i += TG) {
    tg_rhs[i] = rhs[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = tid; e < uint(p.num_experts); e += TG) {
    uint32_t cnt = 0u;
    for (uint i = 0u; i < uint(p.n_pairs); ++i) {
      if (tg_rhs[i] == e) {
        ++cnt;
      }
    }
    tg_cnt[e] = cnt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint32_t sum = 0u;
    for (int e = 0; e < p.num_experts; ++e) {
      tg_off[e] = sum;
      sum += tg_cnt[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = tid; e < uint(p.num_experts); e += TG) {
    if (tg_cnt[e] == 0u) {
      continue;
    }
    uint32_t pos = tg_off[e];
    for (uint i = 0u; i < uint(p.n_pairs); ++i) {
      if (tg_rhs[i] == e) {
        order[pos++] = i;
      }
    }
  }
}

struct Inkling2FpExpertsParams {
  int32_t K;
  int32_t N;
  int32_t E;
  int32_t lhs_div;
  int32_t n_pairs;
  int32_t has_gs;
  int32_t apply_scale_in_out;
  float gcap;
  float ucap;
  float inv_denom;
};

template <typename T, int BITS, int FUSED_SITU, int SORTED>
kernel void rumlx_inkling2_fp_experts_impl(
    const device T* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device uint8_t* scales [[buffer(2)]],
    const device float* gscale [[buffer(3)]],
    const device uint32_t* rhs [[buffer(4)]],
    const device uint32_t* order [[buffer(5)]],
    device T* y [[buffer(6)]],
    constant Inkling2FpExpertsParams& p [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
  constexpr int SIMD_SIZE = 32;
  constexpr int GS = (BITS == 4) ? 16 : 32;
  constexpr int VPT = (BITS == 4) ? 8 : 4;
  constexpr int BYTES_PER_THREAD = 4;
  constexpr int BLOCK_SIZE = VPT * SIMD_SIZE; // 256 for NVFP4, 128 for MXFP8
  constexpr int SCALE_STEP = GS / VPT;        // 2 for NVFP4, 8 for MXFP8
  constexpr int RPS = 4;
  constexpr int BN = 8;

  const uint lane = lid.x;
  const uint sg = lid.y;
  const int pair = SORTED ? int(order[tg_pos.y]) : int(tg_pos.z);
  const int tile = SORTED ? int(tg_pos.z) : int(tg_pos.y);
  const int out_row = tile * BN + int(sg) * RPS;
  if (pair >= p.n_pairs || out_row >= p.N) {
    return;
  }

  const uint32_t expert = rhs[pair];
  const size_t in_vec_size_w = size_t(p.K) * size_t(BITS) / 8u;
  const size_t in_vec_size_g = size_t(p.K) / size_t(GS);
  const device uint8_t* ws = w +
      size_t(expert) * size_t(p.N) * in_vec_size_w +
      size_t(out_row) * in_vec_size_w +
      size_t(lane) * size_t(BYTES_PER_THREAD);
  const device uint8_t* sc = scales +
      size_t(expert) * size_t(p.N) * in_vec_size_g +
      size_t(out_row) * in_vec_size_g +
      size_t(int(lane) / SCALE_STEP);
  const device T* xp = x + size_t(uint32_t(pair) / uint32_t(p.lhs_div)) * size_t(p.K) +
      size_t(lane) * size_t(VPT);

  float result[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};

  int k = 0;
  for (; k + BLOCK_SIZE <= p.K; k += BLOCK_SIZE) {
    float4 x0, x1;
    if constexpr (BITS == 4) {
      x0 = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
      x1 = float4(float(xp[4]), float(xp[5]), float(xp[6]), float(xp[7]));
    } else {
      x0 = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
      x1 = float4(0.0f);
    }

#pragma clang loop unroll(full)
    for (int r = 0; r < RPS; ++r) {
      const uint32_t wword = *reinterpret_cast<const device uint32_t*>(ws + size_t(r) * in_vec_size_w);
      const float s = (BITS == 4)
          ? ink2_fp8_value(sc[size_t(r) * in_vec_size_g])
          : ink2_e8m0_value(sc[size_t(r) * in_vec_size_g]);
      float dot_v;
      if constexpr (BITS == 4) {
        const float4 w0 = ink2_fp4_x4(uint16_t(wword & 0xFFFFu));
        const float4 w1 = ink2_fp4_x4(uint16_t(wword >> 16u));
        dot_v = dot(x0, w0) + dot(x1, w1);
      } else {
        const float4 w0 = ink2_fp8_x4(wword);
        dot_v = dot(x0, w0);
      }
      result[r] = metal::fma(s, dot_v, result[r]);
    }
    ws += size_t(BLOCK_SIZE * BITS / 8);
    sc += size_t(BLOCK_SIZE / GS);
    xp += BLOCK_SIZE;
  }

  const int rem = clamp(p.K - k - int(lane) * VPT, 0, VPT);
  if (rem == VPT) {
    // Fast word-aligned partial-block tail (e.g. w2 K=1152: lanes 0..15 hit rem==8!).
    float4 x0, x1;
    if constexpr (BITS == 4) {
      x0 = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
      x1 = float4(float(xp[4]), float(xp[5]), float(xp[6]), float(xp[7]));
    } else {
      x0 = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
      x1 = float4(0.0f);
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < RPS; ++r) {
      const uint32_t wword = *reinterpret_cast<const device uint32_t*>(ws + size_t(r) * in_vec_size_w);
      const float s = (BITS == 4)
          ? ink2_fp8_value(sc[size_t(r) * in_vec_size_g])
          : ink2_e8m0_value(sc[size_t(r) * in_vec_size_g]);
      float dot_v;
      if constexpr (BITS == 4) {
        const float4 w0 = ink2_fp4_x4(uint16_t(wword & 0xFFFFu));
        const float4 w1 = ink2_fp4_x4(uint16_t(wword >> 16u));
        dot_v = dot(x0, w0) + dot(x1, w1);
      } else {
        const float4 w0 = ink2_fp8_x4(wword);
        dot_v = dot(x0, w0);
      }
      result[r] = metal::fma(s, dot_v, result[r]);
    }
  } else if (rem > 0) {
    float x_reg[VPT];
    for (int j = 0; j < rem; ++j) {
      x_reg[j] = float(xp[j]);
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < RPS; ++r) {
      const device uint8_t* wl = ws + size_t(r) * in_vec_size_w;
      const float s = (BITS == 4)
          ? ink2_fp8_value(sc[size_t(r) * in_vec_size_g])
          : ink2_e8m0_value(sc[size_t(r) * in_vec_size_g]);
      float dot_v = 0.0f;
      if constexpr (BITS == 4) {
        for (int j = 0; j < rem; j += 2) {
          const uint8_t b = wl[j >> 1];
          dot_v += x_reg[j] * ink2_fp4_value(b);
          if (j + 1 < rem) {
            dot_v += x_reg[j + 1] * ink2_fp4_value(b >> 4u);
          }
        }
      } else {
        for (int j = 0; j < rem; ++j) {
          dot_v += x_reg[j] * ink2_fp8_value(wl[j]);
        }
      }
      result[r] = metal::fma(s, dot_v, result[r]);
    }
  }

  const float gs_scale =
      (p.has_gs != 0 && int(expert) < p.E) ? (gscale[expert] * p.inv_denom) : 1.0f;

  float vr[RPS];
#pragma clang loop unroll(full)
  for (int r = 0; r < RPS; ++r) {
    vr[r] = simd_sum(result[r]);
  }
  if (lane == 0u) {
    if constexpr (FUSED_SITU != 0) {
      const int half_n = p.N >> 1;
      const int half_row = out_row >> 1;
      for (int q = 0; q < 2; ++q) {
        const float g = vr[2 * q] * gs_scale;
        const float u = vr[2 * q + 1] * gs_scale;
        const float g_cap = metal::precise::tanh(g / p.gcap) * p.gcap;
        const float sig = 1.0f / (1.0f + metal::precise::exp(-g));
        const float u_cap = metal::precise::tanh(u / p.ucap) * p.ucap;
        y[size_t(pair) * size_t(half_n) + size_t(half_row + q)] = T(g_cap * sig * u_cap);
      }
    } else {
      const float out_sc = (p.apply_scale_in_out != 0) ? gs_scale : 1.0f;
      device T* dst = y + size_t(pair) * size_t(p.N) + size_t(out_row);
#pragma clang loop unroll(full)
      for (int r = 0; r < RPS; ++r) {
        dst[r] = T(vr[r] * out_sc);
      }
    }
  }
}

#define INST_FP_EXPERTS(TNAME, T, BITS, SITU, SRT)                                            \
  template [[host_name("rumlx_inkling2_fp_experts_" #TNAME "_b" #BITS "_s" #SITU "_g" #SRT)]] \
  kernel void rumlx_inkling2_fp_experts_impl<T, BITS, SITU, SRT>(                             \
      const device T*, const device uint8_t*, const device uint8_t*, const device float*,     \
      const device uint32_t*, const device uint32_t*, device T*,                              \
      constant Inkling2FpExpertsParams&, uint3, uint3);

#define INST_FP_EXPERTS_ALL(TNAME, T)   \
  INST_FP_EXPERTS(TNAME, T, 4, 0, 0)    \
  INST_FP_EXPERTS(TNAME, T, 4, 0, 1)    \
  INST_FP_EXPERTS(TNAME, T, 4, 1, 0)    \
  INST_FP_EXPERTS(TNAME, T, 4, 1, 1)    \
  INST_FP_EXPERTS(TNAME, T, 8, 0, 0)    \
  INST_FP_EXPERTS(TNAME, T, 8, 0, 1)    \
  INST_FP_EXPERTS(TNAME, T, 8, 1, 0)    \
  INST_FP_EXPERTS(TNAME, T, 8, 1, 1)

INST_FP_EXPERTS_ALL(bf16, bfloat)
INST_FP_EXPERTS_ALL(fp16, half)
