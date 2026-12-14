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
  int32_t _pad0;
};

template <typename T>
kernel void rumlx_inkling2_banded_sink_attn_impl(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device T* v [[buffer(2)]],
    const device T* rel [[buffer(3)]],
    const device T* sink [[buffer(4)]],
    device T* out [[buffer(5)]],
    constant Inkling2BandedAttnParams& p [[buffer(6)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
  constexpr uint STRIPES = 4u;
  constexpr uint MAX_D = 256u;
  constexpr uint MAX_PER = MAX_D / 32u;

  const int h = int(tg_pos.x);
  const int row = int(tg_pos.y);
  const int b = int(tg_pos.z);
  if (h >= p.HQ || row >= p.L || b >= p.B) {
    return;
  }

  const uint lane = lid.x; // 0..31
  const uint sg = lid.y;   // 0..STRIPES-1
  const int hk = h / (p.HQ / p.HKV);
  const uint D = uint(p.D);
  const uint n_per = (D + 31u) / 32u;

  const size_t q_off = ((size_t(b) * size_t(p.HQ) + size_t(h)) * size_t(p.L) + size_t(row)) * size_t(D);
  const device T* qp = q + q_off;
  device T* op = out + q_off;

  const int a_row = p.S - p.L + row;
  if (a_row < 0) {
    if (sg == 0u) {
      for (uint i = 0u; i < n_per; ++i) {
        const uint d = lane + i * 32u;
        if (d < D) {
          op[d] = T(0.0f);
        }
      }
    }
    return;
  }
  const int lo = (p.window > 0 && a_row >= p.window) ? (a_row - p.window + 1) : 0;

  float qv[MAX_PER];
  float acc[MAX_PER];
  for (uint i = 0u; i < n_per; ++i) {
    const uint d = lane + i * 32u;
    qv[i] = (d < D) ? (float(qp[d]) * p.scale) : 0.0f;
    acc[i] = 0.0f;
  }

  const size_t kv_base = (size_t(b) * size_t(p.HKV) + size_t(hk)) * size_t(p.S) * size_t(D);
  const device T* kb = k + kv_base;
  const device T* vb = v + kv_base;
  const device T* relp =
      rel + ((size_t(b) * size_t(p.L) + size_t(row)) * size_t(p.HQ) + size_t(h)) * size_t(p.R);
  const float sink_logit = float(sink[(size_t(b) * size_t(p.L) + size_t(row)) * size_t(p.HQ) + size_t(h)]);

  float best = -INFINITY;
  float sum = 0.0f;

  for (int j = lo + int(sg); j <= a_row; j += int(STRIPES)) {
    const device T* kp = kb + size_t(j) * size_t(D);
    const device T* vp = vb + size_t(j) * size_t(D);
    float part = 0.0f;
    for (uint i = 0u; i < n_per; ++i) {
      const uint d = lane + i * 32u;
      if (d < D) {
        part += qv[i] * float(kp[d]);
      }
    }
    const int dist = a_row - j;
    const float bias = (dist < p.R) ? float(relp[dist]) : 0.0f;
    const float score = simd_sum(part) + bias;

    if (score > best) {
      const float keep = (sum > 0.0f) ? metal::precise::exp(best - score) : 0.0f;
      sum = sum * keep + 1.0f;
      for (uint i = 0u; i < n_per; ++i) {
        const uint d = lane + i * 32u;
        if (d < D) {
          acc[i] = acc[i] * keep + float(vp[d]);
        }
      }
      best = score;
    } else {
      const float wt = metal::precise::exp(score - best);
      sum += wt;
      for (uint i = 0u; i < n_per; ++i) {
        const uint d = lane + i * 32u;
        if (d < D) {
          acc[i] += wt * float(vp[d]);
        }
      }
    }
  }

  threadgroup float tg_acc[STRIPES * MAX_D];
  threadgroup float tg_best[STRIPES];
  threadgroup float tg_sum[STRIPES];

  if (lane == 0u) {
    tg_best[sg] = best;
    tg_sum[sg] = sum;
  }
  for (uint i = 0u; i < n_per; ++i) {
    const uint d = lane + i * 32u;
    if (d < D) {
      tg_acc[sg * MAX_D + d] = acc[i];
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float g_best = sink_logit;
    for (uint s = 0u; s < STRIPES; ++s) {
      if (tg_sum[s] > 0.0f) {
        g_best = max(g_best, tg_best[s]);
      }
    }
    // Zero-value sink row contributes `exp(sink_logit - g_best)` to denominator and 0 to numerator.
    float g_sum = metal::precise::exp(sink_logit - g_best);
    float scales[STRIPES];
    for (uint s = 0u; s < STRIPES; ++s) {
      if (tg_sum[s] > 0.0f) {
        scales[s] = metal::precise::exp(tg_best[s] - g_best);
        g_sum += tg_sum[s] * scales[s];
      } else {
        scales[s] = 0.0f;
      }
    }
    const float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    for (uint i = 0u; i < n_per; ++i) {
      const uint d = lane + i * 32u;
      if (d < D) {
        float val = 0.0f;
        for (uint s = 0u; s < STRIPES; ++s) {
          val += tg_acc[s * MAX_D + d] * scales[s];
        }
        op[d] = T(val * inv);
      }
    }
  }
}

template [[host_name("rumlx_inkling2_banded_sink_attn_bf16")]]
kernel void rumlx_inkling2_banded_sink_attn_impl<bfloat>(
    const device bfloat*, const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, device bfloat*, constant Inkling2BandedAttnParams&, uint3, uint3);

template [[host_name("rumlx_inkling2_banded_sink_attn_fp16")]]
kernel void rumlx_inkling2_banded_sink_attn_impl<half>(
    const device half*, const device half*, const device half*, const device half*,
    const device half*, device half*, constant Inkling2BandedAttnParams&, uint3, uint3);

template [[host_name("rumlx_inkling2_banded_sink_attn_f32")]]
kernel void rumlx_inkling2_banded_sink_attn_impl<float>(
    const device float*, const device float*, const device float*, const device float*,
    const device float*, device float*, constant Inkling2BandedAttnParams&, uint3, uint3);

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
