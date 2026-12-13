// Runtime-JIT Metal 4.0 NAX INT8-activation mixed-bit GEMM (`oq_a8_nax`)
// covering the prefill whitelist:
//   - AF4G64 (`BITS=4`), AF5G64 (`BITS=5`), AF6G64 (`BITS=6`): v8 register-decoded
//     INT8 x INT8 -> INT32 NAX matmul2d with GS64 affine FP32 correction
//   - AF8G64 (`BITS=8`): centered-byte Q8 W8A8 NAX matmul2d reading checkpoint
//     `[N, K/64]` metadata directly with zero unpacked copies
//
// IMPORTANT: Uses singular `metal::execution_simdgroup` register-level
// `mpp::tensor_ops::matmul2d` and MUST ONLY be compiled online via
// `MTLDevice::newLibraryWithSource:` (never offline into `.metallib`).

#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

#ifndef RUMLX_T
#define RUMLX_T bfloat
#endif
#ifndef RUMLX_BITS
#define RUMLX_BITS 4
#endif
#ifndef RUMLX_ACT_MODE
#define RUMLX_ACT_MODE 0
#endif
#ifndef RUMLX_WM
#define RUMLX_WM 2
#endif
#ifndef RUMLX_WN
#define RUMLX_WN 2
#endif

#define RUMLX_UNROLL _Pragma("clang loop unroll(full)")

namespace rumlx_oq_a8 {

static constant constexpr int kGroupSize = 64;
static constant constexpr int kFragM = 16;
static constant constexpr int kFragN = 32;
static constant constexpr int kFragK = 16;
static constant constexpr int kElemsPerFrag = 8;
static constant constexpr int kDestElems = 2 * kElemsPerFrag;
static constant constexpr int kStepsPerGroup = kGroupSize / kFragK; // 4
static constant constexpr uint32_t kCenter = 0x80808080u;

constexpr int oq_group_words(int bits) {
  return (kGroupSize * bits) / 32;
}

inline short2 nax_coord() {
  const ushort lid = __metal_get_thread_index_in_simdgroup(ushort());
  const short qid = lid >> 2;
  const short fm = ((qid & 4) | ((lid >> 1) & 3));
  const short fn = ((qid & 2) | (lid & 1)) * 4;
  return short2{fn, fm};
}

template <int OFF, int BITS>
inline int8_t oq_window_code(uint3 w) {
  constexpr int wi = OFF >> 5;
  constexpr int sh = OFF & 31;
  const uint32_t lo = (wi == 0) ? w.x : ((wi == 1) ? w.y : w.z);
  if constexpr (sh <= 32 - BITS) {
    return static_cast<int8_t>(metal::extract_bits(lo, sh, BITS));
  } else {
    const uint32_t hi = (wi == 0) ? w.y : w.z;
    return static_cast<int8_t>(((lo >> sh) | (hi << (32 - sh))) & ((1u << BITS) - 1u));
  }
}

} // namespace rumlx_oq_a8

kernel void rumlx_oq_a8_qmm_t_nax(
    const device int8_t* qa [[buffer(0)]],
    const device float* sa [[buffer(1)]],
    const device short* ra [[buffer(2)]],
    const device uint32_t* w [[buffer(3)]],
    const device RUMLX_T* scales [[buffer(4)]],
    const device RUMLX_T* biases [[buffer(5)]],
    device RUMLX_T* out [[buffer(6)]],
    constant int& K [[buffer(7)]],
    constant int& N [[buffer(8)]],
    constant int& M [[buffer(9)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
  using T = RUMLX_T;
  constexpr int BITS = RUMLX_BITS;
  constexpr int ACT_MODE = RUMLX_ACT_MODE;
  constexpr int WM = RUMLX_WM;
  constexpr int WN = RUMLX_WN;
  constexpr int words = rumlx_oq_a8::oq_group_words(BITS);

  const int groups = K / rumlx_oq_a8::kGroupSize;
  const int sg_m = int(simd_gid) % WM;
  const int sg_n = int(simd_gid) / WM;
  const short2 coord = rumlx_oq_a8::nax_coord();

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      rumlx_oq_a8::kFragM,
      rumlx_oq_a8::kFragN,
      rumlx_oq_a8::kFragK,
      false,
      true,
      false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_set = mpp::tensor_ops::matmul2d_descriptor(
      rumlx_oq_a8::kFragM,
      rumlx_oq_a8::kFragN,
      rumlx_oq_a8::kFragK,
      false,
      true,
      false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);

  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  mpp::tensor_ops::matmul2d<desc_set, metal::execution_simdgroup> op_set;

  auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = op.template get_destination_cooperative_tensor<
      decltype(ct_a), decltype(ct_b), int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<
      decltype(ct_a), decltype(ct_b), int32_t>();

  float Cf[2][rumlx_oq_a8::kDestElems];
  RUMLX_UNROLL
  for (int i = 0; i < 2; ++i) {
    RUMLX_UNROLL
    for (int e = 0; e < rumlx_oq_a8::kDestElems; ++e) {
      Cf[i][e] = 0.0f;
    }
  }

  if constexpr (BITS == 8) {
    // Q8 W8A8: weights are left A (32 weight rows = 2x16), tokens are right B (32 tokens).
    constexpr int BM = rumlx_oq_a8::kFragN * WM;
    constexpr int BN = 2 * rumlx_oq_a8::kFragM * WN;
    const int tok_base = int(tid.y) * BM + sg_m * rumlx_oq_a8::kFragN;
    const int n_base = int(tid.x) * BN + sg_n * (2 * rumlx_oq_a8::kFragM);

    const int y = int(coord.y);
    const int x = int(coord.x);
    const int cx = x >> 2;

    const int n_lane = n_base + y;
    const device uint32_t* wbase = w + size_t(n_lane) * size_t(groups) * words;
    const size_t w_row = size_t(groups) * words;
    const size_t w_stride8 = 8 * w_row;
    const size_t w_stride16 = rumlx_oq_a8::kFragM * w_row;

    const device T* srow = scales + size_t(n_lane) * size_t(groups);
    const device T* brow = biases + size_t(n_lane) * size_t(groups);
    const size_t meta_stride8 = size_t(8) * size_t(groups);
    const size_t meta_stride16 = size_t(16) * size_t(groups);
    const bool vec_ok = (M & 3) == 0;

    for (int g = 0; g < groups; ++g) {
      uint4 wg[4];
      RUMLX_UNROLL
      for (int q = 0; q < 4; ++q) {
        const device uint32_t* wr =
            wbase + size_t(q & 1) * w_stride8 + size_t(q >> 1) * w_stride16 + size_t(g) * words;
        wg[q] = reinterpret_cast<const device uint4*>(wr)[cx];
      }

      RUMLX_UNROLL
      for (int t = 0; t < rumlx_oq_a8::kStepsPerGroup; ++t) {
        RUMLX_UNROLL
        for (int q = 0; q < 4; ++q) {
          const int base = (q >> 1) * rumlx_oq_a8::kElemsPerFrag + (q & 1) * 4;
          const int m = min(tok_base + y + (q & 1) * 8 + (q >> 1) * 16, M - 1);
          const char4 quad = as_type<char4>(*reinterpret_cast<const device uint32_t*>(
              qa + size_t(m) * size_t(K) + size_t(g) * rumlx_oq_a8::kGroupSize +
              size_t(cx) * 16 + size_t(t) * 4));
          ct_b[base + 0] = quad.x;
          ct_b[base + 1] = quad.y;
          ct_b[base + 2] = quad.z;
          ct_b[base + 3] = quad.w;
        }
        RUMLX_UNROLL
        for (int i = 0; i < 2; ++i) {
          RUMLX_UNROLL
          for (int r = 0; r < 2; ++r) {
            const char4 quad = as_type<char4>(wg[i * 2 + r][t] ^ rumlx_oq_a8::kCenter);
            ct_a[r * 4 + 0] = quad.x;
            ct_a[r * 4 + 1] = quad.y;
            ct_a[r * 4 + 2] = quad.z;
            ct_a[r * 4 + 3] = quad.w;
          }
          if (t == 0) {
            if (i == 0) op_set.run(ct_a, ct_b, acc0);
            else op_set.run(ct_a, ct_b, acc1);
          } else {
            if (i == 0) op.run(ct_a, ct_b, acc0);
            else op.run(ct_a, ct_b, acc1);
          }
        }
      }

      const device short* rrow = ra + size_t(g) * size_t(M);
      float r_g[2][4];
      float r_c[2][4];
      RUMLX_UNROLL
      for (int h = 0; h < 2; ++h) {
        const int t0 = tok_base + h * rumlx_oq_a8::kFragM + x;
        if (vec_ok) {
          const short4 v = *reinterpret_cast<const device short4*>(rrow + min(t0, M - 4));
          RUMLX_UNROLL
          for (int c = 0; c < 4; ++c) r_g[h][c] = float(v[c]);
        } else {
          RUMLX_UNROLL
          for (int c = 0; c < 4; ++c) r_g[h][c] = float(rrow[min(t0 + c, M - 1)]);
        }
        RUMLX_UNROLL
        for (int c = 0; c < 4; ++c) r_c[h][c] = 128.0f * r_g[h][c];
      }

      float swv[2][2];
      float bwv[2][2];
      RUMLX_UNROLL
      for (int i = 0; i < 2; ++i) {
        RUMLX_UNROLL
        for (int r = 0; r < 2; ++r) {
          const size_t off = size_t(r) * meta_stride8 + size_t(i) * meta_stride16;
          swv[i][r] = float(srow[off + g]);
          bwv[i][r] = float(brow[off + g]);
        }
      }

      if constexpr (ACT_MODE == 0) {
        RUMLX_UNROLL
        for (int e = 0; e < rumlx_oq_a8::kDestElems; ++e) {
          const int h = e >> 3;
          const int r = (e & 7) >> 2;
          const int c = e & 3;
          Cf[0][e] = metal::fma(
              swv[0][r], float(acc0[e]) + r_c[h][c], metal::fma(bwv[0][r], r_g[h][c], Cf[0][e]));
          Cf[1][e] = metal::fma(
              swv[1][r], float(acc1[e]) + r_c[h][c], metal::fma(bwv[1][r], r_g[h][c], Cf[1][e]));
        }
      } else {
        const device float* arow = sa + size_t(g) * size_t(M);
        float s_g[2][4];
        RUMLX_UNROLL
        for (int h = 0; h < 2; ++h) {
          const int t0 = tok_base + h * rumlx_oq_a8::kFragM + x;
          if (vec_ok) {
            const float4 v = *reinterpret_cast<const device float4*>(arow + min(t0, M - 4));
            RUMLX_UNROLL
            for (int c = 0; c < 4; ++c) s_g[h][c] = v[c];
          } else {
            RUMLX_UNROLL
            for (int c = 0; c < 4; ++c) s_g[h][c] = arow[min(t0 + c, M - 1)];
          }
        }
        RUMLX_UNROLL
        for (int e = 0; e < rumlx_oq_a8::kDestElems; ++e) {
          const int h = e >> 3;
          const int r = (e & 7) >> 2;
          const int c = e & 3;
          Cf[0][e] = metal::fma(
              s_g[h][c],
              metal::fma(swv[0][r], float(acc0[e]) + r_c[h][c], bwv[0][r] * r_g[h][c]),
              Cf[0][e]);
          Cf[1][e] = metal::fma(
              s_g[h][c],
              metal::fma(swv[1][r], float(acc1[e]) + r_c[h][c], bwv[1][r] * r_g[h][c]),
              Cf[1][e]);
        }
      }
    }

    RUMLX_UNROLL
    for (int i = 0; i < 2; ++i) {
      RUMLX_UNROLL
      for (int e = 0; e < rumlx_oq_a8::kDestElems; ++e) {
        const int h = e >> 3;
        const int r = (e & 7) >> 2;
        const int c = e & 3;
        const int m = tok_base + h * rumlx_oq_a8::kFragM + x + c;
        if (m < M) {
          const int n = n_base + i * rumlx_oq_a8::kFragM + y + r * 8;
          const float v = (ACT_MODE == 0) ? (sa[m] * Cf[i][e]) : Cf[i][e];
          out[size_t(m) * size_t(N) + size_t(n)] = static_cast<T>(v);
        }
      }
    }
  } else {
    // Q4/Q5/Q6 v8: tokens are left A (32 tokens = 2x16), weights are right B (32 weight rows).
    constexpr int TM = 2;
    constexpr int BM = TM * rumlx_oq_a8::kFragM * WM;
    constexpr int BN = rumlx_oq_a8::kFragN * WN;
    const int row_base = int(tid.y) * BM + sg_m * (TM * rumlx_oq_a8::kFragM);
    const int col_base = int(tid.x) * BN + sg_n * rumlx_oq_a8::kFragN;

    const int n_run0 = col_base + int(coord.x);
    const int m_base = row_base + int(coord.y);
    const int n_lane = col_base + int(coord.y);
    const device uint32_t* wbase = w + size_t(n_lane) * size_t(groups) * words;
    const size_t w_row = size_t(groups) * words;
    const size_t w_stride8 = 8 * w_row;
    const size_t w_stride16 = rumlx_oq_a8::kFragM * w_row;
    const int cx = int(coord.x) >> 2;

    for (int g = 0; g < groups; ++g) {
      uint2 wg[4];
      uint3 wq[4];
      const int w5_bit = (BITS == 4) ? 0 : (16 * BITS * cx);
      const int w5_word = w5_bit >> 5;
      const int w5_sh = w5_bit & 31;

      RUMLX_UNROLL
      for (int q = 0; q < 4; ++q) {
        const device uint32_t* wr =
            wbase + size_t(q & 1) * w_stride8 + size_t(q >> 1) * w_stride16 + size_t(g) * words;
        if constexpr (BITS == 4) {
          wg[q] = reinterpret_cast<const device uint2*>(wr)[cx];
        } else {
          const uint32_t a0 = wr[w5_word];
          const uint32_t a1 = wr[w5_word + 1];
          const uint32_t a2 = wr[w5_word + 2];
          wq[q].x = (a0 >> w5_sh) | ((a1 << (31 - w5_sh)) << 1);
          wq[q].y = (a1 >> w5_sh) | ((a2 << (31 - w5_sh)) << 1);
          wq[q].z = a2 >> w5_sh;
        }
      }

      RUMLX_UNROLL
      for (int t = 0; t < rumlx_oq_a8::kStepsPerGroup; ++t) {
        RUMLX_UNROLL
        for (int q = 0; q < 4; ++q) {
          const int base = (q >> 1) * rumlx_oq_a8::kElemsPerFrag + (q & 1) * 4;
          if constexpr (BITS == 4) {
            const uint32_t word = wg[q][t >> 1];
            const char4 quad = as_type<char4>(((t & 1) ? (word >> 4) : word) & 0x0f0f0f0fu);
            ct_b[base + 0] = quad.x;
            ct_b[base + 1] = quad.y;
            ct_b[base + 2] = quad.z;
            ct_b[base + 3] = quad.w;
          } else {
            const uint3 wv = wq[q];
            if (t == 0) {
              ct_b[base + 0] = rumlx_oq_a8::oq_window_code<BITS * 0, BITS>(wv);
              ct_b[base + 1] = rumlx_oq_a8::oq_window_code<BITS * 2, BITS>(wv);
              ct_b[base + 2] = rumlx_oq_a8::oq_window_code<BITS * 4, BITS>(wv);
              ct_b[base + 3] = rumlx_oq_a8::oq_window_code<BITS * 6, BITS>(wv);
            } else if (t == 1) {
              ct_b[base + 0] = rumlx_oq_a8::oq_window_code<BITS * 1, BITS>(wv);
              ct_b[base + 1] = rumlx_oq_a8::oq_window_code<BITS * 3, BITS>(wv);
              ct_b[base + 2] = rumlx_oq_a8::oq_window_code<BITS * 5, BITS>(wv);
              ct_b[base + 3] = rumlx_oq_a8::oq_window_code<BITS * 7, BITS>(wv);
            } else if (t == 2) {
              ct_b[base + 0] = rumlx_oq_a8::oq_window_code<BITS * 8, BITS>(wv);
              ct_b[base + 1] = rumlx_oq_a8::oq_window_code<BITS * 10, BITS>(wv);
              ct_b[base + 2] = rumlx_oq_a8::oq_window_code<BITS * 12, BITS>(wv);
              ct_b[base + 3] = rumlx_oq_a8::oq_window_code<BITS * 14, BITS>(wv);
            } else {
              ct_b[base + 0] = rumlx_oq_a8::oq_window_code<BITS * 9, BITS>(wv);
              ct_b[base + 1] = rumlx_oq_a8::oq_window_code<BITS * 11, BITS>(wv);
              ct_b[base + 2] = rumlx_oq_a8::oq_window_code<BITS * 13, BITS>(wv);
              ct_b[base + 3] = rumlx_oq_a8::oq_window_code<BITS * 15, BITS>(wv);
            }
          }
        }

        RUMLX_UNROLL
        for (int hf = 0; hf < 2; ++hf) {
          RUMLX_UNROLL
          for (int r = 0; r < 2; ++r) {
            const int m = min(m_base + hf * rumlx_oq_a8::kFragM + r * 8, M - 1);
            const char4 quad = as_type<char4>(*reinterpret_cast<const device uint32_t*>(
                qa + size_t(m) * size_t(K) + size_t(g) * rumlx_oq_a8::kGroupSize +
                size_t(cx) * 16 + size_t(t) * 4));
            ct_a[r * 4 + 0] = quad.x;
            ct_a[r * 4 + 1] = quad.y;
            ct_a[r * 4 + 2] = quad.z;
            ct_a[r * 4 + 3] = quad.w;
          }
          if (t == 0) {
            if (hf == 0) op_set.run(ct_a, ct_b, acc0);
            else op_set.run(ct_a, ct_b, acc1);
          } else {
            if (hf == 0) op.run(ct_a, ct_b, acc0);
            else op.run(ct_a, ct_b, acc1);
          }
        }
      }

      const device T* srow = scales + size_t(g) * size_t(N);
      const device T* brow = biases + size_t(g) * size_t(N);
      const device short* rrow = ra + size_t(g) * size_t(M);

      vec<T, 4> sv[2];
      vec<T, 4> bv[2];
      RUMLX_UNROLL
      for (int h = 0; h < 2; ++h) {
        const int n0 = n_run0 + h * rumlx_oq_a8::kFragM;
        sv[h] = *reinterpret_cast<const device vec<T, 4>*>(srow + n0);
        bv[h] = *reinterpret_cast<const device vec<T, 4>*>(brow + n0);
      }

      float r_g[TM][2];
      RUMLX_UNROLL
      for (int i = 0; i < TM; ++i) {
        RUMLX_UNROLL
        for (int r = 0; r < 2; ++r) {
          const int m = min(m_base + i * rumlx_oq_a8::kFragM + r * 8, M - 1);
          r_g[i][r] = float(rrow[m]);
        }
      }

      if constexpr (ACT_MODE == 0) {
        RUMLX_UNROLL
        for (int e = 0; e < rumlx_oq_a8::kDestElems; ++e) {
          const int r = (e & 7) >> 2;
          const float swc = float(sv[e >> 3][e & 3]);
          const float bwc = float(bv[e >> 3][e & 3]);
          Cf[0][e] = metal::fma(swc, float(acc0[e]), metal::fma(bwc, r_g[0][r], Cf[0][e]));
          Cf[1][e] = metal::fma(swc, float(acc1[e]), metal::fma(bwc, r_g[1][r], Cf[1][e]));
        }
      } else {
        const device float* arow = sa + size_t(g) * size_t(M);
        float s_g[TM][2];
        RUMLX_UNROLL
        for (int i = 0; i < TM; ++i) {
          RUMLX_UNROLL
          for (int r = 0; r < 2; ++r) {
            const int m = min(m_base + i * rumlx_oq_a8::kFragM + r * 8, M - 1);
            s_g[i][r] = arow[m];
          }
        }
        RUMLX_UNROLL
        for (int e = 0; e < rumlx_oq_a8::kDestElems; ++e) {
          const int r = (e & 7) >> 2;
          const float swc = float(sv[e >> 3][e & 3]);
          const float bwc = float(bv[e >> 3][e & 3]);
          Cf[0][e] = metal::fma(
              s_g[0][r], metal::fma(swc, float(acc0[e]), bwc * r_g[0][r]), Cf[0][e]);
          Cf[1][e] = metal::fma(
              s_g[1][r], metal::fma(swc, float(acc1[e]), bwc * r_g[1][r]), Cf[1][e]);
        }
      }
    }

    RUMLX_UNROLL
    for (int i = 0; i < TM; ++i) {
      RUMLX_UNROLL
      for (int e = 0; e < rumlx_oq_a8::kDestElems; ++e) {
        const int ee = e & 7;
        const int r = ee >> 2;
        const int m = row_base + i * rumlx_oq_a8::kFragM + int(coord.y) + r * 8;
        if (m < M) {
          const int n = col_base + (e >> 3) * rumlx_oq_a8::kFragM + int(coord.x) + (ee & 3);
          const float v = (ACT_MODE == 0) ? (sa[m] * Cf[i][e]) : Cf[i][e];
          out[size_t(m) * size_t(N) + size_t(n)] = static_cast<T>(v);
        }
      }
    }
  }
}
