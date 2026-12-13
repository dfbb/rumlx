// Metal 4.0 NAX on-the-fly GGUF linear GEMM kernels compiled offline into
// `rumlx_mlx_nax.metallib` (`-std=metal4.0 -mmacosx-version-min=26.2`, M5/M6 ONLY).
//
// IRON RULE: Strictly uses PLURAL `execution_simdgroups<N>` (NEVER singular
// `execution_simdgroup`) for offline `.air -> .metallib` compilation.
//
// INT8 Prefill Whitelist: `rumlx_gguf_staged_nax_int8_*` ONLY accepts formats
// `{Q8_0, AF4G64, AF5G64, AF8G64}`. All other formats (IQ3_XXS, IQ4_NL, Q4_K,
// Q5_K, Q6_K, IQ2_S, IQ3_S, BF16, MXFP4, NVFP4, ...) stay strictly on the
// exact BF16/FP16 dequantized `rumlx_gguf_staged_nax_m{16,32}_*` path.

#pragma clang fp reassociate(off)
#include "gguf_quant_formats.h"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant uint kGgufFmt [[function_constant(0)]];
constant bool kHasBias [[function_constant(1)]];

// ============================================================================
// 1. Exact BF16/FP16 Dequantized Staged NAX Tile (`execution_simdgroups<4>`)
//    Tile: TM x 64 x 32 (TM in {16, 32}), 4 simdgroups (128 threads)
// ============================================================================

template <ushort TM, typename StageActT>
struct GgufStagedNaxShared {
  half2 table[kQuantPairTableEntries];
  StageActT a_stage[TM * 32];
  half b_stage[64 * 32];
};

template <ushort TM, typename ActT, typename StageActT>
inline void rumlx_gguf_staged_nax_impl(
    device const ActT* input,
    device const uchar* w0,
    device const uchar* w1,
    device const uchar* meta,
    device const ActT* bias,
    device ActT* output,
    constant RumlxGgufLinearParams& p,
    uint2 tg,
    uint tid,
    threadgroup GgufStagedNaxShared<TM, StageActT>& shared) {
  const uint n0 = tg.x * 64u;
  const uint m0 = tg.y * uint(TM);
  if (n0 >= p.output_size || m0 >= p.rows) {
    return;
  }
  const uint live_rows = min(uint(TM), p.rows - m0);
  const uint K = p.input_size;
  const uint N = p.output_size;
  const uint groups = K / 32u;

  tensor<threadgroup StageActT, dextents<int, 2>, tensor_inline> tA(
      shared.a_stage, dextents<int, 2>{32, int(TM)}, array<int, 2>{1, 32});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB(
      shared.b_stage, dextents<int, 2>{32, 64}, array<int, 2>{1, 32});

  constexpr auto desc = matmul2d_descriptor(
      int(TM), 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  constexpr uint a_elems = uint(TM) * 32u;
  constexpr uint a_iters = a_elems / 128u;

  quant_format_switch(kGgufFmt, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, 128u);

    const uint units = groups / F::MetaGroups;
    const uint plane_tile = n0 / QUANT_TILE_ROWS;
    const uint plane_col = tid;
    device const uchar* tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_col) * F::P0;
    device const uchar* tw1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_col) * F::P1;
    device const uchar* tmeta =
        meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_col) * F::MetaBytes;

    for (uint g = 0u; g < groups; ++g) {
#pragma unroll
      for (uint it = 0u; it < a_iters; ++it) {
        const uint idx = tid + it * 128u;
        const uint r = idx >> 5;
        const uint k = idx & 31u;
        StageActT v = StageActT(0.0f);
        if (r < live_rows) {
          v = StageActT(float(input[ulong(m0 + r) * K + ulong(g) * 32u + k]));
        }
        shared.a_stage[idx] = v;
      }

      if (tid < 64u) {
        typename F::Payload pw = F::load(
            tw0 + ulong(g) * QUANT_TILE_ROWS * F::P0,
            tw1 + ulong(g) * QUANT_TILE_ROWS * F::P1);
        typename F::Meta pm =
            F::loadMeta(tmeta + ulong(g / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
        dequant32<F, (TM >= 32)>(
            pw, pm, ushort(g % F::MetaGroups), shared.table, shared.b_stage + tid * 32u);
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(tA, tB, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  });

#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) {
      continue;
    }
    const auto idx = acc.get_multidimensional_index(i);
    const uint col = uint(idx[0]);
    const uint row = uint(idx[1]);
    if (row < live_rows && (n0 + col) < N) {
      float v = float(acc[i]);
      if (kHasBias) {
        v += float(bias[n0 + col]);
      }
      output[ulong(m0 + row) * N + (n0 + col)] = ActT(v);
    }
  }
}

#define DEFINE_GGUF_STAGED_NAX_KERNEL(NAME, TM, ACT_T, STAGE_T)                \
  kernel void NAME(                                                            \
      device const ACT_T* input [[buffer(0)]],                                 \
      device const uchar* w0 [[buffer(1)]],                                    \
      device const uchar* w1 [[buffer(2)]],                                    \
      device const uchar* meta [[buffer(3)]],                                  \
      device const ACT_T* bias [[buffer(4)]],                                  \
      device ACT_T* output [[buffer(5)]],                                      \
      constant RumlxGgufLinearParams& p [[buffer(6)]],                         \
      uint2 tg [[threadgroup_position_in_grid]],                               \
      uint tid [[thread_index_in_threadgroup]]) {                              \
    threadgroup GgufStagedNaxShared<TM, STAGE_T> shared;                       \
    rumlx_gguf_staged_nax_impl<TM, ACT_T, STAGE_T>(                            \
        input, w0, w1, meta, bias, output, p, tg, tid, shared);                \
  }

DEFINE_GGUF_STAGED_NAX_KERNEL(rumlx_gguf_staged_nax_m16_bf16, 16, bfloat, bfloat)
DEFINE_GGUF_STAGED_NAX_KERNEL(rumlx_gguf_staged_nax_m16_fp16, 16, half, half)
DEFINE_GGUF_STAGED_NAX_KERNEL(rumlx_gguf_staged_nax_m16_f32, 16, float, half)
DEFINE_GGUF_STAGED_NAX_KERNEL(rumlx_gguf_staged_nax_m32_bf16, 32, bfloat, bfloat)
DEFINE_GGUF_STAGED_NAX_KERNEL(rumlx_gguf_staged_nax_m32_fp16, 32, half, half)
DEFINE_GGUF_STAGED_NAX_KERNEL(rumlx_gguf_staged_nax_m32_f32, 32, float, half)
#undef DEFINE_GGUF_STAGED_NAX_KERNEL

// ============================================================================
// 2. INT8 Prefill Whitelist NAX Tile (`execution_simdgroups<4>`)
//    Strictly limited to `{GGUF_FMT_Q80, GGUF_FMT_AF4G64, GGUF_FMT_AF5G64, GGUF_FMT_AF8G64}`
// ============================================================================

struct GgufInt8NaxShared {
  int8_t a_q[32 * 32];
  int8_t b_q[64 * 32];
  float a_scale[32];
  float a_sum[32];
  float b_scale[64];
  float b_bias[64];
};

template <typename ActT>
inline void rumlx_gguf_staged_nax_int8_impl(
    device const ActT* input,
    device const uchar* w0,
    device const uchar* w1,
    device const uchar* meta,
    device const ActT* bias,
    device ActT* output,
    constant RumlxGgufLinearParams& p,
    uint2 tg,
    uint tid,
    threadgroup GgufInt8NaxShared& shared) {
  const uint n0 = tg.x * 64u;
  const uint m0 = tg.y * 32u;
  if (n0 >= p.output_size || m0 >= p.rows) {
    return;
  }
  const uint live_rows = min(32u, p.rows - m0);
  const uint K = p.input_size;
  const uint N = p.output_size;
  const uint groups = K / 32u;

  tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> tA(
      shared.a_q, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
  tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> tB(
      shared.b_q, dextents<int, 2>{32, 64}, array<int, 2>{1, 32});

  constexpr auto desc_i32 = matmul2d_descriptor(
      32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_i32, execution_simdgroups<4>> op_i32;
  auto acc_i32 =
      op_i32.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();

  // Mirror cooperative tensor geometry in FP32 registers (compile-time fixed capacity).
  constexpr ushort kCap = 32;
  float acc_f[kCap];
#pragma unroll
  for (ushort i = 0; i < kCap; ++i) {
    acc_f[i] = 0.0f;
  }

  const uint plane_tile = n0 / QUANT_TILE_ROWS;
  const uint plane_col = tid;
  const bool is_affine = (kGgufFmt == GGUF_FMT_AF4G64 || kGgufFmt == GGUF_FMT_AF5G64 ||
                          kGgufFmt == GGUF_FMT_AF8G64);

  for (uint g = 0u; g < groups; ++g) {
    // 1. Dynamically quantize 32 rows x 32 inputs into threadgroup int8_t A_q.
    //    Threads 0..31 each quantize 1 complete row of 32 activations (32 elements/thread).
    if (tid < 32u) {
      const uint r = tid;
      if (r < live_rows) {
        device const ActT* row_in = input + ulong(m0 + r) * K + ulong(g) * 32u;
        float vals[32];
        float max_abs = 0.0f;
#pragma unroll
        for (uint k = 0u; k < 32u; ++k) {
          const float v = float(row_in[k]);
          vals[k] = v;
          max_abs = max(max_abs, fabs(v));
        }
        const float sc = max_abs > 0.0f ? (max_abs / 127.0f) : 0.0f;
        const float inv = max_abs > 0.0f ? (127.0f / max_abs) : 0.0f;
        int sum_q = 0;
#pragma unroll
        for (uint k = 0u; k < 32u; ++k) {
          const int q = clamp(int(rint(vals[k] * inv)), -127, 127);
          shared.a_q[r * 32u + k] = int8_t(q);
          sum_q += q;
        }
        shared.a_scale[r] = sc;
        shared.a_sum[r] = sc * float(sum_q);
      } else {
#pragma unroll
        for (uint k = 0u; k < 32u; ++k) {
          shared.a_q[r * 32u + k] = int8_t(0);
        }
        shared.a_scale[r] = 0.0f;
        shared.a_sum[r] = 0.0f;
      }
    }

    // 2. Threads 0..63 unpack integer weight codes directly into threadgroup int8_t B_q[64][32].
    if (tid < 64u) {
      threadgroup int8_t* dst = shared.b_q + tid * 32u;
      if (kGgufFmt == GGUF_FMT_Q80) {
        const ulong rec = (ulong(plane_tile) * groups + g) * QUANT_TILE_ROWS + plane_col;
        typename FmtQ80::Payload pw = FmtQ80::load(w0 + rec * FmtQ80::P0, w1);
        typename FmtQ80::Meta pm = FmtQ80::loadMeta(meta + rec * FmtQ80::MetaBytes);
        shared.b_scale[tid] = float(as_type<half>(pm));
        shared.b_bias[tid] = 0.0f;
#pragma unroll
        for (ushort c = 0; c < 4; ++c) {
          const uint2 v = FmtQ80::values(FmtQ80::chunk(pw, c));
          *((threadgroup char4*)(dst + 4 * c)) = as_type<char4>(v.x);
          *((threadgroup char4*)(dst + 16 + 4 * c)) = as_type<char4>(v.y);
        }
      } else if (kGgufFmt == GGUF_FMT_AF4G64) {
        const uint units = groups / FmtAF4G64::MetaGroups;
        const ulong rec = (ulong(plane_tile) * groups + g) * QUANT_TILE_ROWS + plane_col;
        const ulong mrec =
            (ulong(plane_tile) * units + (g / FmtAF4G64::MetaGroups)) * QUANT_TILE_ROWS + plane_col;
        typename FmtAF4G64::Payload pw = FmtAF4G64::load(w0 + rec * FmtAF4G64::P0, w1);
        const QuantCoef kc = FmtAF4G64::coef(FmtAF4G64::loadMeta(meta + mrec * FmtAF4G64::MetaBytes), 0);
        shared.b_scale[tid] = kc.s.x;
        shared.b_bias[tid] = kc.m.x;
#pragma unroll
        for (ushort c = 0; c < 4; ++c) {
          const uint4 p4 = FmtAF4G64::codes(FmtAF4G64::chunk(pw, c));
          dst[4 * c + 0] = int8_t(p4.x & 0xFu);
          dst[4 * c + 1] = int8_t((p4.x >> 16) & 0xFu);
          dst[4 * c + 2] = int8_t(p4.y & 0xFu);
          dst[4 * c + 3] = int8_t((p4.y >> 16) & 0xFu);
          dst[16 + 4 * c + 0] = int8_t(p4.z & 0xFu);
          dst[16 + 4 * c + 1] = int8_t((p4.z >> 16) & 0xFu);
          dst[16 + 4 * c + 2] = int8_t(p4.w & 0xFu);
          dst[16 + 4 * c + 3] = int8_t((p4.w >> 16) & 0xFu);
        }
      } else if (kGgufFmt == GGUF_FMT_AF5G64) {
        const uint units = groups / FmtAF5G64::MetaGroups;
        const ulong rec = (ulong(plane_tile) * groups + g) * QUANT_TILE_ROWS + plane_col;
        const ulong mrec =
            (ulong(plane_tile) * units + (g / FmtAF5G64::MetaGroups)) * QUANT_TILE_ROWS + plane_col;
        typename FmtAF5G64::Payload pw =
            FmtAF5G64::load(w0 + rec * FmtAF5G64::P0, w1 + rec * FmtAF5G64::P1);
        const QuantCoef kc = FmtAF5G64::coef(FmtAF5G64::loadMeta(meta + mrec * FmtAF5G64::MetaBytes), 0);
        shared.b_scale[tid] = kc.s.x;
        shared.b_bias[tid] = kc.m.x;
#pragma unroll
        for (ushort c = 0; c < 4; ++c) {
          const uint4 p4 = FmtAF5G64::codes(FmtAF5G64::chunk(pw, c));
          dst[4 * c + 0] = int8_t(p4.x & 0x1Fu);
          dst[4 * c + 1] = int8_t((p4.x >> 16) & 0x1Fu);
          dst[4 * c + 2] = int8_t(p4.y & 0x1Fu);
          dst[4 * c + 3] = int8_t((p4.y >> 16) & 0x1Fu);
          dst[16 + 4 * c + 0] = int8_t(p4.z & 0x1Fu);
          dst[16 + 4 * c + 1] = int8_t((p4.z >> 16) & 0x1Fu);
          dst[16 + 4 * c + 2] = int8_t(p4.w & 0x1Fu);
          dst[16 + 4 * c + 3] = int8_t((p4.w >> 16) & 0x1Fu);
        }
      } else { // GGUF_FMT_AF8G64 (unsigned 8-bit shifted by -128 -> int8_t)
        const uint units = groups / FmtAF8G64::MetaGroups;
        const ulong rec = (ulong(plane_tile) * groups + g) * QUANT_TILE_ROWS + plane_col;
        const ulong mrec =
            (ulong(plane_tile) * units + (g / FmtAF8G64::MetaGroups)) * QUANT_TILE_ROWS + plane_col;
        typename FmtAF8G64::Payload pw = FmtAF8G64::load(w0 + rec * FmtAF8G64::P0, w1);
        const QuantCoef kc = FmtAF8G64::coef(FmtAF8G64::loadMeta(meta + mrec * FmtAF8G64::MetaBytes), 0);
        shared.b_scale[tid] = kc.s.x;
        shared.b_bias[tid] = fma(128.0f, kc.s.x, kc.m.x);
#pragma unroll
        for (ushort c = 0; c < 4; ++c) {
          const uint2 v = FmtAF8G64::chunk(pw, c);
          *((threadgroup char4*)(dst + 4 * c)) = as_type<char4>(v.x ^ 0x80808080u);
          *((threadgroup char4*)(dst + 16 + 4 * c)) = as_type<char4>(v.y ^ 0x80808080u);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_i32.run(tA, tB, acc_i32);

    const ushort cap = min(ushort(acc_i32.get_capacity()), kCap);
#pragma unroll
    for (ushort i = 0; i < cap; ++i) {
      if (!acc_i32.is_valid_element(i)) {
        continue;
      }
      const auto idx = acc_i32.get_multidimensional_index(i);
      const uint col = uint(idx[0]);
      const uint row = uint(idx[1]);
      float contrib = (shared.a_scale[row] * shared.b_scale[col]) * float(acc_i32[i]);
      if (is_affine) {
        contrib = fma(shared.b_bias[col], shared.a_sum[row], contrib);
      }
      acc_f[i] += contrib;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const ushort cap = min(ushort(acc_i32.get_capacity()), kCap);
#pragma unroll
  for (ushort i = 0; i < cap; ++i) {
    if (!acc_i32.is_valid_element(i)) {
      continue;
    }
    const auto idx = acc_i32.get_multidimensional_index(i);
    const uint col = uint(idx[0]);
    const uint row = uint(idx[1]);
    if (row < live_rows && (n0 + col) < N) {
      float v = acc_f[i];
      if (kHasBias) {
        v += float(bias[n0 + col]);
      }
      output[ulong(m0 + row) * N + (n0 + col)] = ActT(v);
    }
  }
}

#define DEFINE_GGUF_STAGED_NAX_INT8_KERNEL(SUFFIX, ACT_T)                      \
  kernel void rumlx_gguf_staged_nax_int8_##SUFFIX(                             \
      device const ACT_T* input [[buffer(0)]],                                 \
      device const uchar* w0 [[buffer(1)]],                                    \
      device const uchar* w1 [[buffer(2)]],                                    \
      device const uchar* meta [[buffer(3)]],                                  \
      device const ACT_T* bias [[buffer(4)]],                                  \
      device ACT_T* output [[buffer(5)]],                                      \
      constant RumlxGgufLinearParams& p [[buffer(6)]],                         \
      uint2 tg [[threadgroup_position_in_grid]],                               \
      uint tid [[thread_index_in_threadgroup]]) {                              \
    threadgroup GgufInt8NaxShared shared;                                      \
    rumlx_gguf_staged_nax_int8_impl<ACT_T>(                                    \
        input, w0, w1, meta, bias, output, p, tg, tid, shared);                \
  }

DEFINE_GGUF_STAGED_NAX_INT8_KERNEL(bf16, bfloat)
DEFINE_GGUF_STAGED_NAX_INT8_KERNEL(fp16, half)
DEFINE_GGUF_STAGED_NAX_INT8_KERNEL(f32, float)
#undef DEFINE_GGUF_STAGED_NAX_INT8_KERNEL
