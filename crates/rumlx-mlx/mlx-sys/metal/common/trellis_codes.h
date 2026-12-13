// Shared FITQ 16x16 Trellis code definitions, bit-stream decoders, FWHT helpers,
// and runtime parameter structs (used by `metal/base/trellis_v2.metal`).
//
// Format & constants: FITQ FORMAT.md sections 6-7 & `3rd/omlx/omlx/custom_kernels/trellis/codes.py`.
// All 7 codes:
//   0: t2   (SyAv, W=16, KS=8,  centre=32347/256)
//   1: t2p5 (SyAv, W=20, KS=10, centre=32347/256)
//   2: t3   (SyAv, W=24, KS=12, centre=32347/256)
//   3: t3p5 (Step, W=28, L=24, KS=6, F=2, NN=2, SC=1, DELTA=4, centre=21.0)
//   4: t4   (Step, W=32, L=32, KS=8, F=2, NN=3, SC=1, DELTA=4, centre=28.5)
//   5: t5   (Step, W=40, L=32, KS=8, F=3, NN=3, SC=4, DELTA=7, centre=114.5)
//   6: t6   (Step, W=48, L=32, KS=8, F=4, NN=3, SC=4, DELTA=3, centre=112.5)

#ifndef RUMLX_TRELLIS_CODES_H
#define RUMLX_TRELLIS_CODES_H

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

#define TRELLIS_BWORDG(tp, i, gw) \
  (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])

constant uint kTrellisSyavK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
constant uint kTrellisStepK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint kTrellisStepK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

template <int CODE>
inline constexpr int trellis_words_per_tile() {
  return (CODE == 0) ? 16
       : (CODE == 1) ? 20
       : (CODE == 2) ? 24
       : (CODE == 3) ? 28
       : (CODE == 4) ? 32
       : (CODE == 5) ? 40
                     : 48;
}

template <int CODE>
inline constexpr float trellis_centre() {
  return (CODE <= 2) ? (32347.0f / 256.0f)
       : (CODE == 3) ? 21.0f
       : (CODE == 4) ? 28.5f
       : (CODE == 5) ? 114.5f
                     : 112.5f;
}

// Decodes 4 bytes `d` for quad `ql` (0..15) of a 4-row group.
template <int CODE>
__attribute__((always_inline)) inline uint trellis_quad_d(
    int ql,
    uint pv,
    uint4 c,
    thread const uint* e) {
  if (CODE <= 2) {
    // SyAv family: t2 (KS=8), t2p5 (KS=10), t3 (KS=12)
    constexpr int KS = (CODE == 0) ? 8 : (CODE == 1) ? 10 : 12;
    const uint words[8] = {
        pv, c.x, c.y, c.z, c.w, (CODE >= 1) ? e[0] : 0u, (CODE >= 2) ? e[1] : 0u, 0u};
    const int st = KS * (ql + 1);
    const int i0 = st >> 5;
    const int r = st & 31;
    const uint win = (r == 0) ? words[i0] : ((words[i0] << uint(r)) | (words[i0 + 1] >> uint(32 - r)));
    const uint r1 = win * kTrellisSyavK[ql & 3];
    return (r1 & 0x87878787u) * 0x11u + r1;
  } else {
    // Step (split) family: t3p5 (3), t4 (4), t5 (5), t6 (6)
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
    const uint ak = xw * kTrellisStepK0[p];
    uint cval = ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu);
    if (NN == 3) {
      const uint bk = xw * kTrellisStepK1[p];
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
__attribute__((always_inline)) inline void trellis_group_fma_1(
    uint pv,
    uint4 c,
    thread const uint* e,
    thread const float* xv,
    thread float* a) {
#pragma clang loop unroll(full)
  for (int ql = 0; ql < 16; ++ql) {
    const int f = ql >> 2;
    const int i = 4 * (ql & 3);
    const uint d = trellis_quad_d<CODE>(ql, pv, c, e);
    const half2 lo = as_type<half2>(d & 0x00FF00FFu);
    const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu);
    a[f] = fma(xv[i + 0], float(lo.x), a[f]);
    a[f] = fma(xv[i + 1], float(hi.x), a[f]);
    a[f] = fma(xv[i + 2], float(lo.y), a[f]);
    a[f] = fma(xv[i + 3], float(hi.y), a[f]);
  }
}

template <int CODE, int MT>
__attribute__((always_inline)) inline void trellis_group_fma_m(
    uint pv,
    uint4 c,
    thread const uint* e,
    thread const half* xv,
    thread float* a) {
#pragma clang loop unroll(full)
  for (int ql = 0; ql < 16; ++ql) {
    const int f = ql >> 2;
    const int i = 4 * (ql & 3);
    const uint d = trellis_quad_d<CODE>(ql, pv, c, e);
    const half2 lo = as_type<half2>(d & 0x00FF00FFu);
    const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu);
#pragma clang loop unroll(full)
    for (int t = 0; t < MT; ++t) {
      const int xb = t * 16 + i;
      const int ai = t * 4 + f;
      a[ai] = fma(float(xv[xb + 0]), float(lo.x), a[ai]);
      a[ai] = fma(float(xv[xb + 1]), float(hi.x), a[ai]);
      a[ai] = fma(float(xv[xb + 2]), float(lo.y), a[ai]);
      a[ai] = fma(float(xv[xb + 3]), float(hi.y), a[ai]);
    }
  }
}

template <int CODE>
__attribute__((always_inline)) inline void trellis_group_store_halves(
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
      const uint d = trellis_quad_d<CODE>(ql, pv, c, e);
      *reinterpret_cast<threadgroup half4*>(o + f * row_stride + i) = half4(as_type<uchar4>(d));
    }
  } else {
#pragma clang loop unroll(full)
    for (int ql = 8; ql < 16; ++ql) {
      const int f = (ql >> 2) - 2;
      const int i = 4 * (ql & 3);
      const uint d = trellis_quad_d<CODE>(ql, pv, c, e);
      *reinterpret_cast<threadgroup half4*>(o + f * row_stride + i) = half4(as_type<uchar4>(d));
    }
  }
}

template <int CODE>
__attribute__((always_inline)) inline void trellis_group_store_whole(
    uint pv,
    uint4 c,
    thread const uint* e,
    threadgroup half* o,
    int row_stride) {
#pragma clang loop unroll(full)
  for (int ql = 0; ql < 16; ++ql) {
    const int f = ql >> 2;
    const int i = 4 * (ql & 3);
    const uint d = trellis_quad_d<CODE>(ql, pv, c, e);
    *reinterpret_cast<threadgroup half4*>(o + f * row_stride + i) = half4(as_type<uchar4>(d));
  }
}

inline void trellis_fwht16(thread float* v) {
#pragma clang loop unroll(full)
  for (int h = 1; h < 16; h <<= 1) {
#pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i) {
      if ((i & h) == 0) {
        const float a = v[i];
        const float b = v[i + h];
        v[i] = a + b;
        v[i + h] = a - b;
      }
    }
  }
}

inline uint trellis_f2bf(float f) {
  const uint u = as_type<uint>(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return (u >> 16) | 0x40u;
  }
  return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

inline void trellis_fwht128_simd(thread float* z, uint lane) {
  float a, b;
  a = z[0]; b = z[1]; z[0] = a + b; z[1] = a - b;
  a = z[2]; b = z[3]; z[2] = a + b; z[3] = a - b;
  a = z[0]; b = z[2]; z[0] = a + b; z[2] = a - b;
  a = z[1]; b = z[3]; z[1] = a + b; z[3] = a - b;
#pragma clang loop unroll(full)
  for (uint dl = 1; dl < 32u; dl <<= 1) {
    const bool up = (lane & dl) != 0u;
#pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) {
      const float y = simd_shuffle_xor(z[q], dl);
      z[q] = up ? (y - z[q]) : (z[q] + y);
    }
  }
}

// Runtime MoE activation:
//   0 = SiLU:        silu(g) * u
//   1 = ClampedSiLU: silu(min(g, p0)) * clamp(u, -p0, p0)
//   2 = SiTU:        p0 * tanh(g / p0) / (1 + exp(-g)) * (p1 * tanh(u / p1))
inline float trellis_act(float g, float u, int act_kind, float p0, float p1) {
  if (act_kind == 0) {
    return (g / (1.0f + metal::precise::exp(-g))) * u;
  } else if (act_kind == 1) {
    const float gc = metal::min(g, p0);
    const float uc = metal::clamp(u, -p0, p0);
    return (gc / (1.0f + metal::precise::exp(-gc))) * uc;
  } else {
    return (p0 * metal::precise::tanh(g / p0) / (1.0f + metal::precise::exp(-g))) *
           (p1 * metal::precise::tanh(u / p1));
  }
}

// Runtime parameter structs passed via `set_bytes` (zero layer-dimension JIT!)
struct RumlxTrellisDenseGemvParams {
  int N;
  int K;
  int KR;
  int ROT;
  int REM;
  int NSPLIT;
  int NBLK4;
  int MI;
};

struct RumlxTrellisRotateParams {
  int M;
  int mp;
  int K;
  int ROT;
  int XG;
  int _pad;
};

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

struct RumlxTrellisExpandParams {
  int N;
  int K;
  int ROT;
  int REM;
};

struct RumlxTrellisMoeDecodeParams {
  int M;
  int N;
  int K;
  int KR;
  int ROT;
  int REM;
  int NSPLIT;
  int NE;
  int TOPK;
  int NSEL;
  int HAS_SH;
  int HAS_RES;
  int NSPG;
  int ACT_KIND;
  float ACT_P0;
  float ACT_P1;
  float centre;
  float centre_sh;
};

struct RumlxTrellisMoePlanParams {
  uint P;
  uint TMAX;
  int NE;
  int BM;
};

struct RumlxTrellisMoeActRotParams {
  int P;
  int K;
  int ROT;
  int NE;
  int HAS_SH;
  int ACT_KIND;
  float ACT_P0;
  float ACT_P1;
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

struct RumlxTrellisMoeCombineParams {
  int M;
  int N;
  int TOPK1;
  int HAS_RES;
};

#endif // RUMLX_TRELLIS_CODES_H
