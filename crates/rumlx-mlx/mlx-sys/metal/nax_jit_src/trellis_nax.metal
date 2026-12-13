// Metal 4.0 NAX runtime-JIT FITQ 16x16 Trellis GEMM kernels (M5+ ONLY).
//
// Strictly uses PLURAL `execution_simdgroups<4>` with `mpp::tensor_ops::matmul2d`
// and runtime `set_bytes` parameters `(N, K, NE, TOPK, ...)` — NEVER compile-time
// JIT explosion by layer dimensions!
//
// Preprocessor macros supplied at JIT time (tiny fixed set):
//   RUMLX_TRELLIS_CODE        : 0..6 (T2, T2p5, T3, T3p5, T4, T5, T6)
//   RUMLX_TRELLIS_SHARED_CODE : 0..6 (for MoE mixed routed/shared code)
//   RUMLX_TRELLIS_BM          : 16 | 32
//
// Seamlessly falls back to Metal 3.2 `trellis_v2.metal` whenever `!has_metal4_nax()`
// or `RUMLX_FORCE_DISABLE_NAX=1`.

#pragma clang fp reassociate(off)
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#ifndef RUMLX_TRELLIS_CODE
#define RUMLX_TRELLIS_CODE 4
#endif
#ifndef RUMLX_TRELLIS_SHARED_CODE
#define RUMLX_TRELLIS_SHARED_CODE RUMLX_TRELLIS_CODE
#endif
#ifndef RUMLX_TRELLIS_BM
#define RUMLX_TRELLIS_BM 32
#endif

#define TRELLIS_NAX_BWORDG(tp, i, gw) \
  (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])

constant uint kNaxSyavK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
constant uint kNaxStepK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint kNaxStepK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

template <int CODE>
inline constexpr int nax_trellis_w() {
  return (CODE == 0) ? 16
       : (CODE == 1) ? 20
       : (CODE == 2) ? 24
       : (CODE == 3) ? 28
       : (CODE == 4) ? 32
       : (CODE == 5) ? 40
                     : 48;
}

template <int CODE>
__attribute__((always_inline)) inline uint nax_trellis_quad_d(
    int ql,
    uint pv,
    uint4 c,
    thread const uint* e) {
  if (CODE <= 2) {
    constexpr int KS = (CODE == 0) ? 8 : (CODE == 1) ? 10 : 12;
    const uint words[8] = {
        pv, c.x, c.y, c.z, c.w, (CODE >= 1) ? e[0] : 0u, (CODE >= 2) ? e[1] : 0u, 0u};
    const int st = KS * (ql + 1);
    const int i0 = st >> 5;
    const int r = st & 31;
    const uint win = (r == 0) ? words[i0] : ((words[i0] << uint(r)) | (words[i0 + 1] >> uint(32 - r)));
    const uint r1 = win * kNaxSyavK[ql & 3];
    return (r1 & 0x87878787u) * 0x11u + r1;
  } else {
    constexpr int F = (CODE <= 4) ? 2 : (CODE == 5) ? 3 : 4;
    constexpr int KS = (CODE == 3) ? 6 : 8;
    constexpr int LBITS = (CODE == 3) ? 24 : 32;
    constexpr int NN = (CODE == 3) ? 2 : 3;
    constexpr uint SC = (CODE <= 4) ? 1u : 4u;
    constexpr uint DELTA = (CODE <= 4) ? 4u : (CODE == 5) ? 7u : 3u;
    constexpr int NF = 2 * F;

    const uint fine_words[8] = {
        c.x,
        c.y,
        c.z,
        c.w,
        (NF > 4) ? e[0] : 0u,
        (NF > 5) ? e[1] : 0u,
        (NF > 6) ? e[2] : 0u,
        (NF > 7) ? e[3] : 0u,
    };
    const uint coarse[8] = {
        pv,
        e[NF - 4 + 0],
        e[NF - 4 + 1],
        e[NF - 4 + 2],
        (KS >= 8) ? e[NF - 4 + 3] : 0u,
        0u,
        0u,
        0u,
    };
    const int st = KS * (ql + 1);
    const int i0 = st >> 5;
    const int r = st & 31;
    uint xw = (r == 0) ? coarse[i0] : ((coarse[i0] << uint(r)) | (coarse[i0 + 1] >> uint(32 - r)));
    if (LBITS < 32) {
      xw &= 0x00FFFFFFu;
    }
    const int p = ql & 3;
    const uint ak = xw * kNaxStepK0[p];
    uint cval = ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu);
    if (NN == 3) {
      const uint bk = xw * kNaxStepK1[p];
      cval += (bk & 0x0F0F0F0Fu);
    }
    if (F == 2) {
      const uint fw = fine_words[ql >> 2];
      const int sh = 2 * (ql & 3);
      uint fine4;
      if (sh == 0) {
        fine4 = (fw << 2u) & 0x0C0C0C0Cu;
      } else if (sh == 2) {
        fine4 = fw & 0x0C0C0C0Cu;
      } else if (sh == 4) {
        fine4 = (fw >> 2u) & 0x0C0C0C0Cu;
      } else {
        fine4 = (fw >> 4u) & 0x0C0C0C0Cu;
      }
      return cval + fine4;
    } else if (F == 4) {
      const uint fw = fine_words[ql >> 1];
      const uint fine = (ql & 1) ? ((fw >> 4u) & 0x0F0F0F0Fu) : (fw & 0x0F0F0F0Fu);
      return cval * SC + fine * DELTA;
    } else {
      const int g8 = ql >> 3;
      const int sl = ql & 7;
      const uint b0 = fine_words[3 * g8 + 0];
      const uint b1 = fine_words[3 * g8 + 1];
      const uint b2 = fine_words[3 * g8 + 2];
      uint fine;
      switch (sl) {
        case 0: fine = b0 & 0x07070707u; break;
        case 1: fine = (b0 >> 3u) & 0x07070707u; break;
        case 2: fine = b1 & 0x07070707u; break;
        case 3: fine = (b1 >> 3u) & 0x07070707u; break;
        case 4: fine = b2 & 0x07070707u; break;
        case 5: fine = (b2 >> 3u) & 0x07070707u; break;
        case 6: fine = ((b0 >> 6u) & 0x03030303u) | ((b1 >> 4u) & 0x04040404u); break;
        default: fine = ((b1 >> 7u) & 0x01010101u) | ((b2 >> 5u) & 0x06060606u); break;
      }
      return cval * SC + fine * DELTA;
    }
  }
}

template <int CODE>
__attribute__((always_inline)) inline void nax_group_store_halves(
    int h,
    uint pv,
    uint4 c,
    thread const uint* e,
    threadgroup half* o,
    int row_stride) {
  if (h == 0) {
#pragma clang loop unroll(full)
    for (int ql = 0; ql < 8; ++ql) {
      const int f = ql >> 2;
      const int i = 4 * (ql & 3);
      const uint d = nax_trellis_quad_d<CODE>(ql, pv, c, e);
      *reinterpret_cast<threadgroup half4*>(o + f * row_stride + i) = half4(as_type<uchar4>(d));
    }
  } else {
#pragma clang loop unroll(full)
    for (int ql = 8; ql < 16; ++ql) {
      const int f = (ql >> 2) - 2;
      const int i = 4 * (ql & 3);
      const uint d = nax_trellis_quad_d<CODE>(ql, pv, c, e);
      *reinterpret_cast<threadgroup half4*>(o + f * row_stride + i) = half4(as_type<uchar4>(d));
    }
  }
}

inline uint nax_f2bf(float f) {
  const uint u = as_type<uint>(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return (u >> 16) | 0x40u;
  }
  return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

inline void nax_fwht128_simd(thread float* z, uint lane) {
  float a, b;
  a = z[0]; b = z[1]; z[0] = a + b; z[1] = a - b;
  a = z[2]; b = z[3]; z[2] = a + b; z[3] = a - b;
  a = z[0]; b = z[2]; z[0] = a + b; z[2] = a - b;
  a = z[1]; b = z[3]; z[1] = a + b; z[3] = a - b;
#pragma clang loop unroll(full)
  for (uint dl = 1u; dl < 32u; dl <<= 1) {
    const bool up = (lane & dl) != 0u;
#pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) {
      const float y = simd_shuffle_xor(z[q], dl);
      z[q] = up ? (y - z[q]) : (z[q] + y);
    }
  }
}

struct RumlxTrellisGemmParams {
  int M;
  int N;
  int K;
  int S;
  int REM;
  int XG;
  int NBLK_M;
  int NBLK_N;
  float centre;
  int _pad;
};

struct RumlxTrellisMoeGemmParams {
  int N;
  int K;
  int NE;
  int TOPK1;
  int HAS_SH;
  int DN;
  int REM;
  int XG;
  float centre;
  float centre_sh;
};

// ============================================================================
// 1. Dense Trellis GEMM (`execution_simdgroups<4>`, BM in {16, 32}, BN=128, BK=32)
// ============================================================================

struct TrellisNaxShared {
  union {
    struct {
      half a_stage[RUMLX_TRELLIS_BM * 32];
      half b_stage[128 * 32];
    } ab;
    float c_stage[RUMLX_TRELLIS_BM * 128];
  } u;
  float xsr_t[RUMLX_TRELLIS_BM];
  int lastf;
};

kernel void rumlx_trellis_dense_gemm_nax(
    const device uint* w [[buffer(0)]],
    const device half* x [[buffer(1)]],
    const device float* xsum [[buffer(2)]],
    const device float* rs [[buffer(3)]],
    const device uint* osign [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    device float* scratch [[buffer(6)]],
    constant RumlxTrellisGemmParams& p [[buffer(7)]],
    uint lid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  constexpr int BM = RUMLX_TRELLIS_BM;
  constexpr int BN = 128;
  constexpr int BK = 32;
  constexpr int W = nax_trellis_w<RUMLX_TRELLIS_CODE>();
  constexpr int W4 = W / 4;
  constexpr int NB = W4 - 4;
  constexpr uint a_iters = (uint(BM) * 32u) / 128u;

  threadgroup TrellisNaxShared sh;

  const int N = p.N;
  const int K = p.K;
  const int S = p.S;
  const int REM = p.REM;
  const int XG = p.XG;
  const int y_row = int(tgid.y) * BM;
  const int y_col = int(tgid.x) * BN;
  const int split = int(tgid.z);
  const int kbeg = split * (K / S);
  const int kend = kbeg + (K / S);
  const int MV = p.M - y_row;
  if (MV <= 0) {
    return;
  }
  const int live_rows = min(BM, MV);

  const int dh = int(sgid) >> 1;
  const int item = (int(sgid) & 1) * 32 + int(slid);
  const int dtr = item >> 3;
  const int dtc = (item >> 2) & 1;
  const int dg = item & 3;
  const int R = y_col / 16 + dtr;

  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA(
      sh.u.ab.a_stage, dextents<int, 2>{BK, BM}, array<int, 2>{1, BK});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB(
      sh.u.ab.b_stage, dextents<int, 2>{BK, BN}, array<int, 2>{1, BK});

  constexpr auto desc = matmul2d_descriptor(
      BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  for (int k = kbeg; k < kend; k += BK) {
#pragma unroll
    for (uint it = 0u; it < a_iters; ++it) {
      const uint idx = lid + it * 128u;
      const int r = int(idx >> 5);
      const int kk = int(idx & 31u);
      sh.u.ab.a_stage[idx] =
          (r < live_rows) ? x[size_t(y_row + r) * size_t(K) + size_t(k + kk)] : half(0.0f);
    }

    const int C = k / 16 + dtc;
    const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
    const device uint4* tp = reinterpret_cast<const device uint4*>(w) +
        size_t(R) * size_t(K / 16) * size_t(W4) + size_t(C >> 5) * size_t(W4 * 32) + size_t(C & 31);
    const uint4 c = tp[dg * gw];
    const uint pv = NB > 0 ? TRELLIS_NAX_BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw)
                           : tp[((dg + 3) & 3) * gw].w;
    uint e[8];
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      e[i] = (i < NB) ? TRELLIS_NAX_BWORDG(tp, NB * dg + i, gw) : 0u;
    }
    nax_group_store_halves<RUMLX_TRELLIS_CODE>(
        dh, pv, c, e, sh.u.ab.b_stage + (16 * dtr + 4 * dg + 2 * dh) * BK + 16 * dtc, BK);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tA, tB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (int(lid) < BM) {
    float t = 0.0f;
    if (int(lid) < live_rows) {
      const device float* xp = xsum + size_t(y_row + int(lid)) * size_t(K / XG);
      for (int bb = kbeg / XG; bb < kend / XG; ++bb) {
        t += xp[bb];
      }
    }
    sh.xsr_t[lid] = t * p.centre;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) {
      continue;
    }
    const auto coord = acc.get_multidimensional_index(i);
    const uint col = uint(coord[0]);
    const uint row = uint(coord[1]);
    sh.u.c_stage[row * uint(BN) + col] = float(acc[i]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int tile = int(tgid.y) * p.NBLK_N + int(tgid.x);
  device float* slp =
      scratch + ((p.NBLK_N * p.NBLK_M + 3) / 4 * 4) + (size_t(tile) * size_t(S)) * size_t(BM * BN);
  const uint sb = (osign[(y_col >> 5) + (int(slid) >> 3)] >> uint((4 * int(slid)) & 31)) & 15u;

  for (int rr = 0; rr < BM / 4; ++rr) {
    const int row = int(sgid) * (BM / 4) + rr;
    if (row >= live_rows) {
      break;
    }
    const float4 v = *reinterpret_cast<threadgroup float4*>(sh.u.c_stage + row * BN + 4 * int(slid));
    const float xr = sh.xsr_t[row];
    float z[4] = {
        (v.x - xr) * rs[y_col + 4 * int(slid) + 0],
        (v.y - xr) * rs[y_col + 4 * int(slid) + 1],
        (v.z - xr) * rs[y_col + 4 * int(slid) + 2],
        (v.w - xr) * rs[y_col + 4 * int(slid) + 3],
    };
    nax_fwht128_simd(z, slid);
#pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) {
      z[q] = ((sb >> uint(q)) & 1u) ? -z[q] : z[q];
    }
    if (S > 1) {
      device coherent(device) float4* sc4 = reinterpret_cast<device coherent(device) float4*>(
          slp + size_t(split) * size_t(BM * BN) + size_t(row * BN + 4 * int(slid)));
      *sc4 = float4(z[0], z[1], z[2], z[3]);
    } else {
      device uint* o = reinterpret_cast<device uint*>(
          y + size_t(y_row + row) * size_t(N) + size_t(y_col + 4 * int(slid)));
      o[0] = nax_f2bf(z[0]) | (nax_f2bf(z[1]) << 16);
      o[1] = nax_f2bf(z[2]) | (nax_f2bf(z[3]) << 16);
    }
  }

  if (S > 1) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (lid == 0u) {
      const uint old = atomic_fetch_add_explicit(
          reinterpret_cast<device atomic_uint*>(scratch) + tile, 1u, memory_order_relaxed);
      sh.lastf = (old == uint(S - 1)) ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sh.lastf == 0) {
      return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (int rr = 0; rr < BM / 4; ++rr) {
      const int row = int(sgid) * (BM / 4) + rr;
      if (row >= live_rows) {
        break;
      }
      float4 a = float4(0.0f);
      for (int s2 = 0; s2 < S; ++s2) {
        a += *reinterpret_cast<device coherent(device) float4*>(
            slp + size_t(s2) * size_t(BM * BN) + size_t(row * BN + 4 * int(slid)));
      }
      device uint* o = reinterpret_cast<device uint*>(
          y + size_t(y_row + row) * size_t(N) + size_t(y_col + 4 * int(slid)));
      o[0] = nax_f2bf(a.x) | (nax_f2bf(a.y) << 16);
      o[1] = nax_f2bf(a.z) | (nax_f2bf(a.w) << 16);
    }
  }
}

// ============================================================================
// 2. MoE Gather Trellis GEMM (`execution_simdgroups<4>`, runtime N, K, NE, TOPK1)
// ============================================================================

template <int CODE, int BM, typename AccT>
inline void nax_moe_k_loop(
    const device uint4* wb,
    const device half* x,
    const device uint* order,
    threadgroup TrellisNaxShared& sh,
    thread AccT& acc,
    int K,
    int REM,
    int R,
    int start,
    int len,
    int DN,
    int TOPK1,
    int dtr,
    int dtc,
    int dg,
    int dh,
    uint lid) {
  constexpr int BN = 128;
  constexpr int BK = 32;
  constexpr int W = nax_trellis_w<CODE>();
  constexpr int W4 = W / 4;
  constexpr int NB = W4 - 4;
  constexpr uint a_iters = (uint(BM) * 32u) / 128u;

  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA(
      sh.u.ab.a_stage, dextents<int, 2>{BK, BM}, array<int, 2>{1, BK});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB(
      sh.u.ab.b_stage, dextents<int, 2>{BK, BN}, array<int, 2>{1, BK});
  constexpr auto desc = matmul2d_descriptor(
      BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  for (int k = 0; k < K; k += BK) {
#pragma unroll
    for (uint it = 0u; it < a_iters; ++it) {
      const uint idx = lid + it * 128u;
      const int r = int(idx >> 5);
      const int kk = int(idx & 31u);
      half val = half(0.0f);
      if (r < len) {
        const int pr = start + r;
        const int xrow = (DN != 0) ? pr : (int(order[pr]) / TOPK1);
        val = x[size_t(xrow) * size_t(K) + size_t(k + kk)];
      }
      sh.u.ab.a_stage[idx] = val;
    }

    const int C = k / 16 + dtc;
    const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
    const device uint4* tp =
        wb + size_t(R) * size_t(K / 16) * size_t(W4) + size_t(C >> 5) * size_t(W4 * 32) + size_t(C & 31);
    const uint4 c = tp[dg * gw];
    const uint pv = NB > 0 ? TRELLIS_NAX_BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw)
                           : tp[((dg + 3) & 3) * gw].w;
    uint e[8];
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      e[i] = (i < NB) ? TRELLIS_NAX_BWORDG(tp, NB * dg + i, gw) : 0u;
    }
    nax_group_store_halves<CODE>(
        dh, pv, c, e, sh.u.ab.b_stage + (16 * dtr + 4 * dg + 2 * dh) * BK + 16 * dtc, BK);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tA, tB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void rumlx_trellis_moe_gemm_nax(
    const device uint* w [[buffer(0)]],
    const device uint* wsh [[buffer(1)]],
    const device half* x [[buffer(2)]],
    const device float* xsum [[buffer(3)]],
    const device float* rs [[buffer(4)]],
    const device float* rssh [[buffer(5)]],
    const device uint* os [[buffer(6)]],
    const device uint* ossh [[buffer(7)]],
    const device uint* tiles [[buffer(8)]],
    const device uint* order [[buffer(9)]],
    const device bfloat* scores [[buffer(10)]],
    const device float* sgl [[buffer(11)]],
    device bfloat* y [[buffer(12)]],
    constant RumlxTrellisMoeGemmParams& p [[buffer(13)]],
    uint lid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr int BM = RUMLX_TRELLIS_BM;
  constexpr int BN = 128;
  constexpr int BK = 32;
  constexpr int W4_ROUTED = nax_trellis_w<RUMLX_TRELLIS_CODE>() / 4;

  threadgroup TrellisNaxShared sh;

  const uint4 tt = reinterpret_cast<const device uint4*>(tiles)[tgid.y];
  const int len = int(tt.z);
  if (len == 0) {
    return;
  }
  const int ex = int(tt.x);
  const int start = int(tt.y);
  const bool is_sh = (p.HAS_SH != 0) && (ex == p.NE);
  const int N = p.N;
  const int K = p.K;
  const int TOPK1 = p.TOPK1;
  const int DN = p.DN;
  const int REM = p.REM;
  const int XG = p.XG;
  const int y_col = int(tgid.x) * BN;

  const int dh = int(sgid) >> 1;
  const int item = (int(sgid) & 1) * 32 + int(slid);
  const int dtr = item >> 3;
  const int dtc = (item >> 2) & 1;
  const int dg = item & 3;
  const int R = y_col / 16 + dtr;

  const device uint4* wb = is_sh
      ? reinterpret_cast<const device uint4*>(wsh)
      : (reinterpret_cast<const device uint4*>(w) +
         size_t(ex) * (size_t(N / 16) * size_t(K / 16) * size_t(W4_ROUTED)));
  const device float* rsp = is_sh ? rssh : (rs + size_t(ex) * size_t(N));
  const device uint* osp = is_sh ? ossh : (os + size_t(ex) * size_t(N / 32));

  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA(
      sh.u.ab.a_stage, dextents<int, 2>{BK, BM}, array<int, 2>{1, BK});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB(
      sh.u.ab.b_stage, dextents<int, 2>{BK, BN}, array<int, 2>{1, BK});
  constexpr auto desc = matmul2d_descriptor(
      BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  if (is_sh) {
    nax_moe_k_loop<RUMLX_TRELLIS_SHARED_CODE, BM>(
        wb, x, order, sh, acc, K, REM, R, start, len, DN, TOPK1, dtr, dtc, dg, dh, lid);
  } else {
    nax_moe_k_loop<RUMLX_TRELLIS_CODE, BM>(
        wb, x, order, sh, acc, K, REM, R, start, len, DN, TOPK1, dtr, dtc, dg, dh, lid);
  }

  const float cen = is_sh ? p.centre_sh : p.centre;
  if (int(lid) < BM) {
    float t = 0.0f;
    if (int(lid) < len) {
      const int pr = (DN != 0) ? (start + int(lid)) : (int(order[start + int(lid)]) / TOPK1);
      const device float* xp = xsum + size_t(pr) * size_t(K / XG);
      for (int bb = 0; bb < K / XG; ++bb) {
        t += xp[bb];
      }
    }
    sh.xsr_t[lid] = t * cen;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) {
      continue;
    }
    const auto coord = acc.get_multidimensional_index(i);
    const uint col = uint(coord[0]);
    const uint row = uint(coord[1]);
    sh.u.c_stage[row * uint(BN) + col] = float(acc[i]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sb = (osp[(y_col >> 5) + (int(slid) >> 3)] >> uint((4 * int(slid)) & 31)) & 15u;
  for (int rr = 0; rr < BM / 4; ++rr) {
    const int row = int(sgid) * (BM / 4) + rr;
    if (row >= len) {
      break;
    }
    const float4 v = *reinterpret_cast<threadgroup float4*>(sh.u.c_stage + row * BN + 4 * int(slid));
    const float xr = sh.xsr_t[row];
    float z[4] = {
        (v.x - xr) * rsp[y_col + 4 * int(slid) + 0],
        (v.y - xr) * rsp[y_col + 4 * int(slid) + 1],
        (v.z - xr) * rsp[y_col + 4 * int(slid) + 2],
        (v.w - xr) * rsp[y_col + 4 * int(slid) + 3],
    };
    nax_fwht128_simd(z, slid);
    const int p_idx = start + row;
    float wgt = 1.0f;
    if (DN != 0) {
      const int o = int(order[p_idx]);
      const int t = o / TOPK1;
      const int j = o % TOPK1;
      wgt = (p.HAS_SH != 0 && j == TOPK1 - 1)
          ? (1.0f / (1.0f + metal::precise::exp(-sgl[t])))
          : float(scores[t * (TOPK1 - p.HAS_SH) + j]);
    }
#pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) {
      z[q] = (((sb >> uint(q)) & 1u) ? -z[q] : z[q]) * wgt;
    }
    device uint* o = reinterpret_cast<device uint*>(
        y + size_t(p_idx) * size_t(N) + size_t(y_col + 4 * int(slid)));
    o[0] = nax_f2bf(z[0]) | (nax_f2bf(z[1]) << 16);
    o[1] = nax_f2bf(z[2]) | (nax_f2bf(z[3]) << 16);
  }
}
