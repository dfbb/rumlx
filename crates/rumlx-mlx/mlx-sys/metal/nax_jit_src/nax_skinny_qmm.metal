// Runtime-JIT Metal 4.0 NAX skinny quantized matmul (`M in 9..=48`, GS64/GS128,
// 4/5/6/8-bit affine, `N >= 32`, `N % 32 == 0`, `K % GS == 0`, `K % 64 == 0`).
//
// IMPORTANT: Uses singular `metal::execution_simdgroup` register-level
// `mpp::tensor_ops::matmul2d` and therefore MUST ONLY be compiled online via
// `MTLDevice::newLibraryWithSource:` (never offline into `.metallib`).
//
// Specialized via preprocessor macros supplied in `MTL::CompileOptions`:
//   RUMLX_T    : bfloat | half
//   RUMLX_BITS : 4 | 5 | 6 | 8
//   RUMLX_GS   : 64 | 128
//   RUMLX_RF   : 1 | 2 | 3   (ceil(M / 16))
//   RUMLX_S    : 2 | 4 | 8   (simdgroups per threadgroup splitting K)

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

#ifndef RUMLX_T
#define RUMLX_T bfloat
#endif
#ifndef RUMLX_BITS
#define RUMLX_BITS 4
#endif
#ifndef RUMLX_GS
#define RUMLX_GS 64
#endif
#ifndef RUMLX_RF
#define RUMLX_RF 1
#endif
#ifndef RUMLX_S
#define RUMLX_S 4
#endif

namespace rumlx_nax {

struct BaseNAXFrag {
  static constant constexpr const short kElemsPerFrag = 8;

  template <typename U>
  using dtype_frag_t = metal::vec<U, kElemsPerFrag>;

  static inline short2 get_coord() {
    const ushort lid = __metal_get_thread_index_in_simdgroup(ushort());
    const short qid = lid >> 2;
    const short fm = ((qid & 4) | ((lid >> 1) & 3));
    const short fn = ((qid & 2) | (lid & 1)) * 4;
    return short2{fn, fm};
  }

  template <typename CType, typename AType, typename BType>
  static inline void mma_nt(
      thread dtype_frag_t<CType>& Cn0,
      thread dtype_frag_t<CType>& Cn1,
      const thread dtype_frag_t<AType>& A,
      const thread dtype_frag_t<BType>& Bn0,
      const thread dtype_frag_t<BType>& Bn1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16,
        32,
        16,
        false,
        true,
        true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;

    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<AType, BType, CType>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<AType, BType, CType>();
    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        CType>();

#pragma clang loop unroll(full)
    for (short i = 0; i < kElemsPerFrag; ++i) {
      ct_a[i] = A[i];
      ct_b[i] = Bn0[i];
      ct_b[kElemsPerFrag + i] = Bn1[i];
      ct_c[i] = Cn0[i];
      ct_c[kElemsPerFrag + i] = Cn1[i];
    }

    gemm_op.run(ct_a, ct_b, ct_c);

#pragma clang loop unroll(full)
    for (short i = 0; i < kElemsPerFrag; ++i) {
      Cn0[i] = ct_c[i];
      Cn1[i] = ct_c[kElemsPerFrag + i];
    }
  }
};

} // namespace rumlx_nax

kernel void rumlx_nax_skinny_qmm(
    const device RUMLX_T* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device RUMLX_T* sc [[buffer(2)]],
    const device RUMLX_T* bi [[buffer(3)]],
    device RUMLX_T* y [[buffer(4)]],
    constant int& M [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& K [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_u [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using T = RUMLX_T;
  using Frag = rumlx_nax::BaseNAXFrag;
  constexpr int BITS = RUMLX_BITS;
  constexpr int GS = RUMLX_GS;
  constexpr int GS_BLK_SHIFT = (GS == 128) ? 1 : 0;
  constexpr int RF = RUMLX_RF;
  constexpr int S = RUMLX_S;
  constexpr int WORDS = (2 * BITS + 3) / 4;
  constexpr uint MASK = (1u << BITS) - 1u;

  const int k_blocks = K >> 6;
  const int groups = K / GS;
  const int sg = int(sg_u);
  const short2 coord = Frag::get_coord();
  const int fm = int(coord.y);
  const int fn = int(coord.x);
  const int q4 = fn >> 2;
  const int n0 = int(tgid.x) * 32;
  if (n0 >= N) {
    return;
  }

  const size_t w_row_bytes = (size_t(K) * size_t(BITS)) >> 3;
  const device uchar* w_u8 = reinterpret_cast<const device uchar*>(w);

  const device uchar* wrow[2][2];
  const device T* srow[2][2];
  const device T* brow[2][2];
#pragma clang loop unroll(full)
  for (int f = 0; f < 2; ++f) {
#pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
      const size_t n = size_t(min(n0 + 16 * f + fm + 8 * i, N - 1));
      wrow[f][i] = w_u8 + n * w_row_bytes + size_t(2 * BITS * q4);
      srow[f][i] = sc + n * size_t(groups);
      brow[f][i] = bi + n * size_t(groups);
    }
  }

  const device T* xrow[RF][2];
#pragma clang loop unroll(full)
  for (int t = 0; t < RF; ++t) {
#pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
      const size_t r = size_t(min(16 * t + fm + 8 * i, M - 1));
      xrow[t][i] = x + r * size_t(K) + size_t(16 * q4);
    }
  }

  Frag::dtype_frag_t<float> acc[RF][2];
#pragma clang loop unroll(full)
  for (int t = 0; t < RF; ++t) {
    acc[t][0] = Frag::dtype_frag_t<float>(0);
    acc[t][1] = Frag::dtype_frag_t<float>(0);
  }

  for (int kb = sg; kb < k_blocks; kb += S) {
    const int g = kb >> GS_BLK_SHIFT;
    uint wv[2][2][WORDS];
    float s[2][2];
    float b[2][2];
#pragma clang loop unroll(full)
    for (int f = 0; f < 2; ++f) {
#pragma clang loop unroll(full)
      for (int i = 0; i < 2; ++i) {
        const device uchar* p = wrow[f][i] + size_t(kb) * size_t(8 * BITS);
        if constexpr (BITS == 4) {
          const uint2 v = *reinterpret_cast<const device uint2*>(p);
          wv[f][i][0] = v.x;
          wv[f][i][1] = v.y;
        } else if constexpr (BITS == 8) {
          const uint4 v = *reinterpret_cast<const device uint4*>(p);
          wv[f][i][0] = v.x;
          wv[f][i][1] = v.y;
          wv[f][i][2] = v.z;
          wv[f][i][3] = v.w;
        } else if constexpr (BITS == 6) {
          const device uint* up = reinterpret_cast<const device uint*>(p);
#pragma clang loop unroll(full)
          for (int h = 0; h < WORDS; ++h) {
            wv[f][i][h] = up[h];
          }
        } else {
          // 5-bit: 10 bytes at an even byte offset.
          const device ushort* hp = reinterpret_cast<const device ushort*>(p);
#pragma clang loop unroll(full)
          for (int h = 0; h < WORDS; ++h) {
            const uint lo = hp[2 * h];
            const uint hi = (2 * h + 1 < 5) ? uint(hp[2 * h + 1]) : 0u;
            wv[f][i][h] = lo | (hi << 16);
          }
        }
        s[f][i] = float(srow[f][i][g]);
        b[f][i] = float(brow[f][i][g]);
      }
    }

#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      Frag::dtype_frag_t<T> A[RF];
#pragma clang loop unroll(full)
      for (int t = 0; t < RF; ++t) {
#pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
          const vec<T, 4> xv =
              *reinterpret_cast<const device vec<T, 4>*>(xrow[t][i] + size_t(64 * kb + 4 * j));
#pragma clang loop unroll(full)
          for (int c = 0; c < 4; ++c) {
            A[t][4 * i + c] = xv[c];
          }
        }
      }

      Frag::dtype_frag_t<T> B[2];
#pragma clang loop unroll(full)
      for (int f = 0; f < 2; ++f) {
#pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
#pragma clang loop unroll(full)
          for (int c = 0; c < 4; ++c) {
            const int bit = BITS * (4 * j + c);
            const int word = bit >> 5;
            const int sh = bit & 31;
            uint v = wv[f][i][word] >> sh;
            if (sh + BITS > 32) {
              v |= wv[f][i][word + 1] << (32 - sh);
            }
            const float q = float(v & MASK);
            B[f][4 * i + c] = static_cast<T>(metal::fma(s[f][i], q, b[f][i]));
          }
        }
      }

#pragma clang loop unroll(full)
      for (int t = 0; t < RF; ++t) {
        Frag::mma_nt(acc[t][0], acc[t][1], A[t], B[0], B[1]);
      }
    }
  }

  threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
#pragma clang loop unroll(full)
  for (int t = 0; t < RF; ++t) {
    if constexpr (S > 1) {
      if (sg > 0) {
#pragma clang loop unroll(full)
        for (int f = 0; f < 2; ++f) {
#pragma clang loop unroll(full)
          for (int e = 0; e < 8; ++e) {
            red[(((sg - 1) * 2 + f) * 8 + e) * 32 + int(lane)] = acc[t][f][e];
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0) {
        for (int o = 0; o < S - 1; ++o) {
#pragma clang loop unroll(full)
          for (int f = 0; f < 2; ++f) {
#pragma clang loop unroll(full)
            for (int e = 0; e < 8; ++e) {
              acc[t][f][e] += red[((o * 2 + f) * 8 + e) * 32 + int(lane)];
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0) {
#pragma clang loop unroll(full)
      for (int i = 0; i < 2; ++i) {
        const int r = 16 * t + fm + 8 * i;
        if (r < M) {
          device T* yp = y + size_t(r) * size_t(N) + size_t(n0 + fn);
#pragma clang loop unroll(full)
          for (int f = 0; f < 2; ++f) {
#pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) {
              if (n0 + fn + 16 * f + c < N) {
                yp[16 * f + c] = static_cast<T>(acc[t][f][4 * i + c]);
              }
            }
          }
        }
      }
    }
  }
}
