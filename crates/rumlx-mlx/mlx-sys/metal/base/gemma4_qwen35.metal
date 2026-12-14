// Metal 3.2 (`minos=15.0`, M1–M6 compatible) kernels for Gemma 4 & Qwen3.5/3.6/3.8:
// 1. `rumlx_gemma4_moe_router_topk_{bf16,fp16,f32}`: bit-identical fused Top-K router +
//    softmax over kept logits + per_expert_scale product (3rd/omlx/.../gemma4_moe_decode.py).
// 2. `rumlx_gemma4_moe_combine_{bf16,fp16,f32}`: bit-identical fused weighted expert sum
//    `(weights[..., None] * routed).sum(-2)` with exact activation-dtype rounding per step.
// 3. `rumlx_gemma4_logit_softcap_{bf16,fp16,f32}`: fused `tanh(x / softcap) * softcap`.
// 4. `rumlx_gemma4_geglu_{bf16,fp16,f32}`: fused `gelu_approx(gate) * up`.

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// 1. Gemma 4 Fused MoE Router Top-K (`gemma4_moe_decode.py::_ROUTER_SOURCE`)
// ============================================================================

struct Gemma4MoeRouterParams {
  int32_t rows;
  int32_t E;
  int32_t K;
  int32_t _pad0;
};

template <typename T>
kernel void rumlx_gemma4_moe_router_topk_impl(
    const device T* scores [[buffer(0)]],
    const device T* expert_scale [[buffer(1)]],
    device uint32_t* indices [[buffer(2)]],
    device T* weights [[buffer(3)]],
    constant Gemma4MoeRouterParams& p [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int TG = 128;
  constexpr int NSG = TG / 32;
  constexpr int MAX_E = 1024;
  constexpr int MAX_K = 8;

  const uint t = lid.x;
  const uint r = tg_pos.y;
  if (r >= uint(p.rows) || p.E <= 0 || p.E > MAX_E || p.K <= 0 || p.K > MAX_K || p.K > p.E) {
    return;
  }

  threadgroup float logit[MAX_E];
  threadgroup float red_v[NSG];
  threadgroup int red_i[NSG];
  threadgroup int sel[MAX_K];
  threadgroup float sel_v[MAX_K];

  const size_t row_off = size_t(r) * size_t(p.E);
  for (int e = int(t); e < p.E; e += TG) {
    logit[e] = float(scores[row_off + size_t(e)]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 0; k < p.K; ++k) {
    float bv = -INFINITY;
    int bi = -1;
    for (int e = int(t); e < p.E; e += TG) {
      const float v = logit[e];
      if (v >= bv) {
        bv = v;
        bi = e;
      }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_xor(bv, off);
      const int oi = simd_shuffle_xor(bi, off);
      if (ov > bv || (ov == bv && oi > bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      red_v[sg] = bv;
      red_i[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      bv = (lane < uint(NSG)) ? red_v[lane] : -INFINITY;
      bi = (lane < uint(NSG)) ? red_i[lane] : -1;
      for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const int oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi > bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (lane == 0) {
        // NaN logits never win a comparison: keep index in bounds.
        bi = (bi < 0) ? 0 : bi;
        sel[k] = bi;
        sel_v[k] = bv;
        logit[bi] = -INFINITY;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (t == 0) {
    // Stock order: ascending in (logit, index), i.e., reverse selection order.
    // Stock softmax: (x - max) and exp rounded to T, two four-wide partial sums
    // accumulated in T, lanes added, reciprocal rounded to T, scaled by
    // per_expert_scale and rounded again.
    const float m = sel_v[0];
    T ex[MAX_K];
    for (int j = 0; j < p.K; ++j) {
      const T diff = static_cast<T>(sel_v[p.K - 1 - j] - m);
      ex[j] = static_cast<T>(metal::fast::exp(float(diff)));
    }
    T lane_sum[2] = {static_cast<T>(0.0f), static_cast<T>(0.0f)};
    for (int j = 0; j < p.K; ++j) {
      lane_sum[j / 4] = static_cast<T>(float(lane_sum[j / 4]) + float(ex[j]));
    }
    const T total = static_cast<T>(float(lane_sum[0]) + float(lane_sum[1]));
    const T inv = static_cast<T>(1.0f / float(total));
    const size_t out_off = size_t(r) * size_t(p.K);
    for (int j = 0; j < p.K; ++j) {
      const int e = sel[p.K - 1 - j];
      const T prob = static_cast<T>(float(ex[j]) * float(inv));
      indices[out_off + size_t(j)] = uint32_t(e);
      weights[out_off + size_t(j)] = static_cast<T>(float(prob) * float(expert_scale[e]));
    }
  }
}

template [[host_name("rumlx_gemma4_moe_router_topk_bf16")]]
kernel void rumlx_gemma4_moe_router_topk_impl<bfloat>(
    const device bfloat*, const device bfloat*, device uint32_t*, device bfloat*,
    constant Gemma4MoeRouterParams&, uint3, uint3, uint, uint);

template [[host_name("rumlx_gemma4_moe_router_topk_fp16")]]
kernel void rumlx_gemma4_moe_router_topk_impl<half>(
    const device half*, const device half*, device uint32_t*, device half*,
    constant Gemma4MoeRouterParams&, uint3, uint3, uint, uint);

template [[host_name("rumlx_gemma4_moe_router_topk_f32")]]
kernel void rumlx_gemma4_moe_router_topk_impl<float>(
    const device float*, const device float*, device uint32_t*, device float*,
    constant Gemma4MoeRouterParams&, uint3, uint3, uint, uint);

// ============================================================================
// 2. Gemma 4 Fused MoE Combine (`gemma4_moe_decode.py::_COMBINE_SOURCE`)
// ============================================================================

struct Gemma4MoeCombineParams {
  int32_t rows;
  int32_t K;
  int32_t D;
  int32_t _pad0;
};

template <typename T>
kernel void rumlx_gemma4_moe_combine_impl(
    const device T* routed [[buffer(0)]],
    const device T* weights [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant Gemma4MoeCombineParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint d = gid.x;
  const uint r = gid.y;
  if (d >= uint(p.D) || r >= uint(p.rows)) {
    return;
  }
  T acc = static_cast<T>(0.0f);
  const size_t w_base = size_t(r) * size_t(p.K);
  for (int k = 0; k < p.K; ++k) {
    const size_t idx = (w_base + size_t(k)) * size_t(p.D) + size_t(d);
    const T product = static_cast<T>(float(weights[w_base + size_t(k)]) * float(routed[idx]));
    acc = static_cast<T>(float(acc) + float(product));
  }
  out[size_t(r) * size_t(p.D) + size_t(d)] = acc;
}

template [[host_name("rumlx_gemma4_moe_combine_bf16")]]
kernel void rumlx_gemma4_moe_combine_impl<bfloat>(
    const device bfloat*, const device bfloat*, device bfloat*,
    constant Gemma4MoeCombineParams&, uint2);

template [[host_name("rumlx_gemma4_moe_combine_fp16")]]
kernel void rumlx_gemma4_moe_combine_impl<half>(
    const device half*, const device half*, device half*,
    constant Gemma4MoeCombineParams&, uint2);

template [[host_name("rumlx_gemma4_moe_combine_f32")]]
kernel void rumlx_gemma4_moe_combine_impl<float>(
    const device float*, const device float*, device float*,
    constant Gemma4MoeCombineParams&, uint2);

// ============================================================================
// 3. Gemma 4 Fused Logit Softcap (`tanh(x / softcap) * softcap`)
// ============================================================================

struct Gemma4SoftcapParams {
  uint64_t n;
  float softcap;
  float inv_softcap;
};

template <typename T>
kernel void rumlx_gemma4_logit_softcap_impl(
    const device T* x [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant Gemma4SoftcapParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const uint64_t i = uint64_t(gid);
  if (i >= p.n) {
    return;
  }
  const float v = float(x[i]) * p.inv_softcap;
  out[i] = static_cast<T>(metal::precise::tanh(v) * p.softcap);
}

template [[host_name("rumlx_gemma4_logit_softcap_bf16")]]
kernel void rumlx_gemma4_logit_softcap_impl<bfloat>(
    const device bfloat*, device bfloat*, constant Gemma4SoftcapParams&, uint);

template [[host_name("rumlx_gemma4_logit_softcap_fp16")]]
kernel void rumlx_gemma4_logit_softcap_impl<half>(
    const device half*, device half*, constant Gemma4SoftcapParams&, uint);

template [[host_name("rumlx_gemma4_logit_softcap_f32")]]
kernel void rumlx_gemma4_logit_softcap_impl<float>(
    const device float*, device float*, constant Gemma4SoftcapParams&, uint);

// ============================================================================
// 4. Gemma 4 Fused GeGLU (`gelu_approx(gate) * up`)
// ============================================================================

struct Gemma4GegluParams {
  uint64_t n;
};

template <typename T>
kernel void rumlx_gemma4_geglu_impl(
    const device T* gate [[buffer(0)]],
    const device T* up [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant Gemma4GegluParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const uint64_t i = uint64_t(gid);
  if (i >= p.n) {
    return;
  }
  const float g = float(gate[i]);
  const float u = float(up[i]);
  // Exact PyTorch / MLX `gelu_approx`: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  const float inner = kSqrt2OverPi * (g + 0.044715f * g * g * g);
  const float gelu_g = 0.5f * g * (1.0f + metal::precise::tanh(inner));
  out[i] = static_cast<T>(gelu_g * u);
}

template [[host_name("rumlx_gemma4_geglu_bf16")]]
kernel void rumlx_gemma4_geglu_impl<bfloat>(
    const device bfloat*, const device bfloat*, device bfloat*,
    constant Gemma4GegluParams&, uint);

template [[host_name("rumlx_gemma4_geglu_fp16")]]
kernel void rumlx_gemma4_geglu_impl<half>(
    const device half*, const device half*, device half*,
    constant Gemma4GegluParams&, uint);

template [[host_name("rumlx_gemma4_geglu_f32")]]
kernel void rumlx_gemma4_geglu_impl<float>(
    const device float*, const device float*, device float*,
    constant Gemma4GegluParams&, uint);
