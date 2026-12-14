// Baseline Metal 3.2 oQh v2 FITQ 16x16 Trellis kernels compiled offline into
// `rumlx_mlx_base.metallib` with `-std=metal3.2 -mmacosx-version-min=15.0`
// (universal Apple Silicon M1-M6, and seamless fallback when `!has_metal4_nax()`
// or `RUMLX_FORCE_DISABLE_NAX=1`).
//
// ZERO compile-time layer-dimension JIT explosion: all layer/MoE dimensions
// `(N, K, NE, TOPK, ROT, ...)` are passed at runtime via `set_bytes` structs!
// Function constants specialize ONLY over the 7 fixed FITQ codes `0..6` (and tiny
// enum modes like `MT in 1..4`, `dn_mode in 0..2`, `out_dtype in 0..2`).

#pragma clang fp reassociate(off)
#include "trellis_codes.h"
#include <metal_simdgroup_matrix>

using namespace metal;

constant int kTrellisCode [[function_constant(0)]];
constant int kTrellisSharedCode [[function_constant(1)]];
constant int kTrellisMt [[function_constant(2)]];
constant int kTrellisMoeDnMode [[function_constant(3)]];
constant int kTrellisOutDtype [[function_constant(4)]];

// ============================================================================
// 0. Zero-init helper for split-K / atomic reduction counters (no host sync)
// ============================================================================

kernel void rumlx_trellis_zero_u32(
    device uint* buf [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid < count) {
    buf[gid] = 0u;
  }
}

// ============================================================================
// 1. Dense Decode GEMV (`M in 1..=4`, runtime N, K, KR, ROT, REM, NSPLIT)
// ============================================================================

template <int CODE, int MT>
inline void trellis_dense_gemv_impl(
    const device uint* w,
    const device bfloat* x,
    const device uint* isign,
    const device uint* osign,
    const device float* rs,
    device bfloat* y,
    device float* scratch,
    constant RumlxTrellisDenseGemvParams& p,
    uint tid,
    uint lane,
    uint sg,
    int tg,
    threadgroup float* xs,
    threadgroup half* xh,
    threadgroup float* zp,
    threadgroup float* xsum_t) {
  constexpr int T = 256;
  constexpr int TR = 8;
  constexpr int ROWS = 128;
  constexpr int W = trellis_words_per_tile<CODE>();
  constexpr int W4 = W / 4;
  constexpr int NB = W4 - 4;
  constexpr float CENTRE = trellis_centre<CODE>();

  const int N = p.N;
  const int K = p.K;
  const int KR = p.KR;
  const int ROT = p.ROT;
  const int REM = p.REM;
  const int NSPLIT = p.NSPLIT;
  const int NBLK4 = p.NBLK4;
  const int MI = p.MI;

  const int blk = tg / NSPLIT;
  const int split = tg % NSPLIT;
  const int k0 = split * KR;
  const int rbase = (k0 / ROT) * ROT;
  const int kh = (k0 - rbase) / KR;
  const int tr = int(sg);
  const int R = blk * TR + tr;
  const device uint4* tbase = reinterpret_cast<const device uint4*>(w) +
      size_t(R) * size_t(K / 16) * size_t(W4) + size_t(k0 >> 9) * size_t(W4 * 32) + lane;

  // Prefetch first group
  const int gw0 = (REM > 0 && MI == 1) ? REM : 32;
  const bool live0 = (gw0 == 32) || (int(lane) < REM);
  uint4 cn = live0 ? tbase[0] : uint4(0u);
  uint pn = !live0 ? 0u : (NB > 0 ? TRELLIS_BWORDG(tbase, 4 * NB - 1, gw0) : tbase[3 * gw0].w);
  uint en[8];
#pragma clang loop unroll(full)
  for (int i = 0; i < 8; ++i) {
    en[i] = (live0 && i < NB) ? TRELLIS_BWORDG(tbase, i, gw0) : 0u;
  }

  // Input rotation (both ROT >= 512 Kronecker split and ROT < 512 small block)
  if (ROT >= 512) {
    const int PPT = KR / 256; // 2, 4, or 8
    const int NSB = ROT / KR;
    const int M8 = KR / 8;
    const int jl = (int(tid) >> 5) * M8 + int(lane) * PPT;
    for (int mt = 0; mt < MT; ++mt) {
      const device uint16_t* xm = reinterpret_cast<const device uint16_t*>(x) + size_t(mt) * size_t(K);
      float u[8];
      for (int r = 0; r < PPT; ++r) {
        u[r] = 0.0f;
      }
      for (int sb = 0; sb < NSB; ++sb) {
        const int j0 = rbase + sb * KR + jl;
        const uint sbits = isign[j0 >> 5] >> uint(j0 & 31);
        const uint nb = popcount(uint(kh & sb)) & 1u;
        const device uint* xp = reinterpret_cast<const device uint*>(xm + j0);
        for (int r2 = 0; r2 < PPT / 2; ++r2) {
          const uint pk = xp[r2];
          const float v0 = as_type<float>(pk << 16);
          const float v1 = as_type<float>(pk & 0xFFFF0000u);
          u[2 * r2] += (((sbits >> uint(2 * r2)) & 1u) ^ nb) ? -v0 : v0;
          u[2 * r2 + 1] += (((sbits >> uint(2 * r2 + 1)) & 1u) ^ nb) ? -v1 : v1;
        }
      }
      if (tid == 0u) {
        xsum_t[mt] = float(KR) * u[0];
      }
      for (int h = 1; h < PPT; h <<= 1) {
        for (int r = 0; r < PPT; ++r) {
          if ((r & h) == 0) {
            const float a = u[r];
            const float b = u[r + h];
            u[r] = a + b;
            u[r + h] = a - b;
          }
        }
      }
#pragma clang loop unroll(full)
      for (uint dl = 1u; dl < 32u; dl <<= 1) {
        const bool up = (lane & dl) != 0u;
        for (int r = 0; r < PPT; ++r) {
          const float yv = simd_shuffle_xor(u[r], dl);
          u[r] = up ? (yv - u[r]) : (u[r] + yv);
        }
      }
      for (int r = 0; r < PPT; ++r) {
        xs[jl + r] = u[r];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int m = int(tid); m < M8; m += T) {
        float o[8];
#pragma clang loop unroll(full)
        for (int g = 0; g < 8; ++g) {
          o[g] = xs[g * M8 + m];
        }
#pragma clang loop unroll(full)
        for (int h = 1; h < 8; h <<= 1) {
#pragma clang loop unroll(full)
          for (int g = 0; g < 8; ++g) {
            if ((g & h) == 0) {
              const float a = o[g];
              const float b = o[g + h];
              o[g] = a + b;
              o[g + h] = a - b;
            }
          }
        }
#pragma clang loop unroll(full)
        for (int g = 0; g < 8; ++g) {
          xh[mt * KR + g * M8 + m] = half(o[g] * (1.0f / 64.0f));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    // ROT < 512 (128 or 256)
    const int VPL = ROT / 32; // 4 or 8
    for (int mt = 0; mt < MT; ++mt) {
      const device uint16_t* xm = reinterpret_cast<const device uint16_t*>(x) + size_t(mt) * size_t(K);
      float part = 0.0f;
      for (int b = int(sg); b < KR / ROT; b += T / 32) {
        const int j0 = b * ROT + int(lane) * VPL;
        const uint sbits = isign[j0 >> 5] >> uint(j0 & 31);
        float u[8];
        for (int r = 0; r < VPL; ++r) {
          const float v = as_type<float>(uint(xm[j0 + r]) << 16);
          u[r] = ((sbits >> uint(r)) & 1u) ? -v : v;
        }
        part += float(ROT) * u[0];
        for (int h = 1; h < VPL; h <<= 1) {
          for (int r = 0; r < VPL; ++r) {
            if ((r & h) == 0) {
              const float a = u[r];
              const float b2 = u[r + h];
              u[r] = a + b2;
              u[r + h] = a - b2;
            }
          }
        }
#pragma clang loop unroll(full)
        for (uint dl = 1u; dl < 32u; dl <<= 1) {
          const bool up = (lane & dl) != 0u;
          for (int r = 0; r < VPL; ++r) {
            const float yv = simd_shuffle_xor(u[r], dl);
            u[r] = up ? (yv - u[r]) : (u[r] + yv);
          }
        }
        for (int r = 0; r < VPL; ++r) {
          xh[mt * KR + j0 + r] = half(u[r] * (1.0f / 64.0f));
        }
      }
      if (lane == 0u) {
        xs[sg] = part;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) {
        float t = 0.0f;
        for (int q = 0; q < T / 32; ++q) {
          t += xs[q];
        }
        xsum_t[mt] = t;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Main tile decode + FMA loop
  float a4[MT * 4];
#pragma clang loop unroll(full)
  for (int i = 0; i < MT * 4; ++i) {
    a4[i] = 0.0f;
  }
  const bool g4 = (lane & 16u) != 0u;
  const bool g3 = (lane & 8u) != 0u;

  for (int it = 0; it < 4 * MI; ++it) {
    const int g = it / MI;
    const int m = it % MI;
    const uint4 c = cn;
    const uint pv = pn;
    uint e[8];
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      e[i] = en[i];
    }
    if (it + 1 < 4 * MI) {
      const int g1 = (it + 1) / MI;
      const int m1 = (it + 1) % MI;
      const int gw = (REM > 0 && m1 == MI - 1) ? REM : 32;
      const bool live1 = (gw == 32) || (int(lane) < REM);
      const device uint4* tp = tbase + size_t(m1) * size_t(W4 * 32);
      cn = live1 ? tp[g1 * gw] : uint4(0u);
      pn = !live1 ? 0u
          : (NB > 0 ? TRELLIS_BWORDG(tp, g1 == 0 ? 4 * NB - 1 : NB * g1 - 1, gw)
                    : tp[((g1 + 3) & 3) * gw].w);
#pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) {
        en[i] = (live1 && i < NB) ? TRELLIS_BWORDG(tp, NB * g1 + i, gw) : 0u;
      }
    }

    if (REM == 0 || m != MI - 1 || int(lane) < REM) {
      const int cc = 32 * m + int(lane);
      if (MT == 1) {
        const threadgroup uint4* xq = reinterpret_cast<const threadgroup uint4*>(xh + 16 * cc);
        const uint4 h0 = xq[0];
        const uint4 h1 = xq[1];
        const uint hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
        float xv[16];
#pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
          const half2 hv = as_type<half2>(hw[j]);
          xv[2 * j] = float(hv.x);
          xv[2 * j + 1] = float(hv.y);
        }
        trellis_group_fma_1<CODE>(pv, c, e, xv, a4);
      } else {
        half xv[MT * 16];
#pragma clang loop unroll(full)
        for (int mt = 0; mt < MT; ++mt) {
          const threadgroup uint4* xq =
              reinterpret_cast<const threadgroup uint4*>(xh + mt * KR + 16 * cc);
          const uint4 h0 = xq[0];
          const uint4 h1 = xq[1];
          const uint hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma clang loop unroll(full)
          for (int j = 0; j < 8; ++j) {
            const half2 hv = as_type<half2>(hw[j]);
            xv[mt * 16 + 2 * j] = hv.x;
            xv[mt * 16 + 2 * j + 1] = hv.y;
          }
        }
        trellis_group_fma_m<CODE, MT>(pv, c, e, xv, a4);
      }
    }

    if (m == MI - 1) {
#pragma clang loop unroll(full)
      for (int mt = 0; mt < MT; ++mt) {
        const int acc_off = mt * 4;
        float r2[2];
#pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
          const float sd = g4 ? a4[acc_off + i] : a4[acc_off + i + 2];
          const float kp = g4 ? a4[acc_off + i + 2] : a4[acc_off + i];
          r2[i] = kp + simd_shuffle_xor(sd, 16);
        }
        float r1 = (g3 ? r2[1] : r2[0]) + simd_shuffle_xor(g3 ? r2[0] : r2[1], 8);
        r1 += simd_shuffle_xor(r1, 4);
        r1 += simd_shuffle_xor(r1, 2);
        r1 += simd_shuffle_xor(r1, 1);
        if ((lane & 7u) == 0u) {
          zp[mt * ROWS + tr * 16 + 4 * g + int((lane >> 3) & 3u)] = r1;
        }
        a4[acc_off + 0] = 0.0f;
        a4[acc_off + 1] = 0.0f;
        a4[acc_off + 2] = 0.0f;
        a4[acc_off + 3] = 0.0f;
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) {
    return;
  }
  const int rb = 4 * int(lane);
  float z[MT * 4];
#pragma clang loop unroll(full)
  for (int mt = 0; mt < MT; ++mt) {
#pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) {
      z[mt * 4 + q] = 64.0f * zp[mt * ROWS + rb + q] * 16777216.0f - CENTRE * xsum_t[mt];
    }
  }

  if (NSPLIT > 1) {
    device coherent(device) float4* slc = reinterpret_cast<device coherent(device) float4*>(
        scratch + NBLK4 + (size_t(blk) * size_t(NSPLIT)) * size_t(MT * ROWS) + rb);
    device atomic_uint* ct = reinterpret_cast<device atomic_uint*>(scratch);
#pragma clang loop unroll(full)
    for (int mt = 0; mt < MT; ++mt) {
      slc[(size_t(split) * size_t(MT) + size_t(mt)) * 32u] =
          float4(z[mt * 4], z[mt * 4 + 1], z[mt * 4 + 2], z[mt * 4 + 3]);
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    simdgroup_barrier(mem_flags::mem_device);
    uint old = 0u;
    if (lane == 0u) {
      old = atomic_fetch_add_explicit(ct + blk, 1u, memory_order_relaxed);
    }
    old = simd_broadcast(old, 0);
    if (old != uint(NSPLIT - 1)) {
      return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#pragma clang loop unroll(full)
    for (int mt = 0; mt < MT; ++mt) {
      float4 acc = float4(0.0f);
      for (int s2 = 0; s2 < NSPLIT; ++s2) {
        acc += slc[(size_t(s2) * size_t(MT) + size_t(mt)) * 32u];
      }
      z[mt * 4 + 0] = acc.x;
      z[mt * 4 + 1] = acc.y;
      z[mt * 4 + 2] = acc.z;
      z[mt * 4 + 3] = acc.w;
    }
  }

  const int row0 = blk * ROWS + rb;
  const uint sbo = (osign[row0 >> 5] >> uint(row0 & 31)) & 15u;
#pragma clang loop unroll(full)
  for (int mt = 0; mt < MT; ++mt) {
    float zz[4];
#pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) {
      zz[q] = z[mt * 4 + q] * rs[row0 + q];
    }
    trellis_fwht128_simd(zz, lane);
#pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) {
      zz[q] = ((sbo >> uint(q)) & 1u) ? -zz[q] : zz[q];
    }
    device uint* o = reinterpret_cast<device uint*>(y + size_t(mt) * size_t(N) + size_t(row0));
    o[0] = trellis_f2bf(zz[0]) | (trellis_f2bf(zz[1]) << 16);
    o[1] = trellis_f2bf(zz[2]) | (trellis_f2bf(zz[3]) << 16);
  }
}

kernel void rumlx_trellis_dense_gemv(
    const device uint* w [[buffer(0)]],
    const device bfloat* x [[buffer(1)]],
    const device uint* isign [[buffer(2)]],
    const device uint* osign [[buffer(3)]],
    const device float* rs [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    device float* scratch [[buffer(6)]],
    constant RumlxTrellisDenseGemvParams& p [[buffer(7)]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  threadgroup float xs[2048];
  threadgroup half xh[4 * 2560];
  threadgroup float zp[4 * 128];
  threadgroup float xsum_t[4];
#define DISPATCH_GEMV_CODE(MT_V)                                                             \
  switch (kTrellisCode) {                                                                    \
    case 0: trellis_dense_gemv_impl<0, MT_V>(w, x, isign, osign, rs, y, scratch, p, tid, lane, sg, int(tg), xs, xh, zp, xsum_t); break; \
    case 1: trellis_dense_gemv_impl<1, MT_V>(w, x, isign, osign, rs, y, scratch, p, tid, lane, sg, int(tg), xs, xh, zp, xsum_t); break; \
    case 2: trellis_dense_gemv_impl<2, MT_V>(w, x, isign, osign, rs, y, scratch, p, tid, lane, sg, int(tg), xs, xh, zp, xsum_t); break; \
    case 3: trellis_dense_gemv_impl<3, MT_V>(w, x, isign, osign, rs, y, scratch, p, tid, lane, sg, int(tg), xs, xh, zp, xsum_t); break; \
    case 4: trellis_dense_gemv_impl<4, MT_V>(w, x, isign, osign, rs, y, scratch, p, tid, lane, sg, int(tg), xs, xh, zp, xsum_t); break; \
    case 5: trellis_dense_gemv_impl<5, MT_V>(w, x, isign, osign, rs, y, scratch, p, tid, lane, sg, int(tg), xs, xh, zp, xsum_t); break; \
    default: trellis_dense_gemv_impl<6, MT_V>(w, x, isign, osign, rs, y, scratch, p, tid, lane, sg, int(tg), xs, xh, zp, xsum_t); break; \
  }
  if (kTrellisMt == 1) {
    DISPATCH_GEMV_CODE(1)
  } else if (kTrellisMt == 2) {
    DISPATCH_GEMV_CODE(2)
  } else if (kTrellisMt == 3) {
    DISPATCH_GEMV_CODE(3)
  } else {
    DISPATCH_GEMV_CODE(4)
  }
#undef DISPATCH_GEMV_CODE
}

// ============================================================================
// 2. Input Rotation for Prefill GEMM (`x [M, K] bf16 -> xr [mp, K] fp16, xsum [mp, K/XG] f32`)
// ============================================================================

kernel void rumlx_trellis_rotate(
    const device uint16_t* x [[buffer(0)]],
    const device uint* isign [[buffer(1)]],
    device half* y [[buffer(2)]],
    device float* xsumo [[buffer(3)]],
    constant RumlxTrellisRotateParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  const int m = int(tgid.x);
  const int b = int(tgid.y);
  const int K = p.K;
  const int ROT = p.ROT;
  const int T = ROT / 16;
  const int rb = b * ROT;
  device half* om = y + size_t(m) * size_t(K) + size_t(rb);

  if (m >= p.M) {
    for (int i = int(tid); i < ROT; i += T) {
      om[i] = half(0.0f);
    }
    if (ROT >= 512) {
      const int G = ROT / 512;
      if (int(tid) < G) {
        xsumo[size_t(m) * size_t(K / 512) + size_t(b * G + int(tid))] = 0.0f;
      }
    } else if (tid == 0u) {
      xsumo[size_t(m) * size_t(K / ROT) + size_t(b)] = 0.0f;
    }
    return;
  }

  const device uint16_t* xm = x + size_t(m) * size_t(K) + size_t(rb);
  float v[16];
  const device uint4* xp = reinterpret_cast<const device uint4*>(xm + tid * 16u);
  const uint4 p0 = xp[0];
  const uint4 p1 = xp[1];
  const uint pw[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
  const uint sbits = (isign[(rb + int(tid) * 16) >> 5] >> ((tid & 1u) * 16u)) & 0xFFFFu;
#pragma clang loop unroll(full)
  for (int j = 0; j < 8; ++j) {
    v[2 * j] = as_type<float>((pw[j] & 0xFFFFu) << 16);
    v[2 * j + 1] = as_type<float>(pw[j] & 0xFFFF0000u);
  }
#pragma clang loop unroll(full)
  for (int j = 0; j < 16; ++j) {
    v[j] = ((sbits >> uint(j)) & 1u) ? -v[j] : v[j];
  }
  trellis_fwht16(v);

  if (ROT >= 512) {
    threadgroup float xs[4096];
    threadgroup float csum[8][8];
    const int G = ROT / 512; // 1, 2, 4, or 8
#pragma clang loop unroll(full)
    for (uint dl = 1u; dl < 32u; dl <<= 1) {
      const bool up = (lane & dl) != 0u;
#pragma clang loop unroll(full)
      for (int j = 0; j < 16; ++j) {
        const float t = simd_shuffle_xor(v[j], dl);
        v[j] = up ? (t - v[j]) : (v[j] + t);
      }
    }
#pragma clang loop unroll(full)
    for (int j = 0; j < 16; ++j) {
      xs[tid * 16u + uint(j)] = v[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = rsqrt(float(ROT));
    float gs[8];
    for (int g = 0; g < G; ++g) {
      gs[g] = 0.0f;
    }
    for (int idx = int(tid); idx < 512; idx += T) {
      float o[8];
      for (int g = 0; g < G; ++g) {
        o[g] = xs[g * 512 + idx];
      }
      for (int h = 1; h < G; h <<= 1) {
        for (int g = 0; g < G; ++g) {
          if ((g & h) == 0) {
            const float a = o[g];
            const float c = o[g + h];
            o[g] = a + c;
            o[g + h] = a - c;
          }
        }
      }
      for (int g = 0; g < G; ++g) {
        const half hv = half(o[g] * sc);
        om[g * 512 + idx] = hv;
        gs[g] += float(hv);
      }
    }
    for (int g = 0; g < G; ++g) {
      const float t = simd_sum(gs[g]);
      if (lane == 0u) {
        csum[sg][g] = t;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < G) {
      float t = 0.0f;
      for (int q = 0; q < T / 32; ++q) {
        t += csum[q][tid];
      }
      xsumo[size_t(m) * size_t(K / 512) + size_t(b * G + int(tid))] = t;
    }
  } else {
    for (uint dl = 1u; dl < uint(T); dl <<= 1) {
      const bool up = (tid & dl) != 0u;
#pragma clang loop unroll(full)
      for (int j = 0; j < 16; ++j) {
        const float t = simd_shuffle_xor(v[j], dl);
        v[j] = up ? (t - v[j]) : (v[j] + t);
      }
    }
    const float sc = rsqrt(float(ROT));
    float s = 0.0f;
#pragma clang loop unroll(full)
    for (int j = 0; j < 16; ++j) {
      const half hv = half(v[j] * sc);
      om[tid * 16u + uint(j)] = hv;
      s += float(hv);
    }
    for (uint dl = 1u; dl < uint(T); dl <<= 1) {
      s += simd_shuffle_xor(s, dl);
    }
    if (tid == 0u) {
      xsumo[size_t(m) * size_t(K / ROT) + size_t(b)] = s;
    }
  }
}

// ============================================================================
// 3. Metal 3.2 Dense Prefill GEMM (`simdgroup_half8x8`, BM=32, BN=128, BK=32)
// ============================================================================

template <int CODE>
inline void trellis_dense_gemm_simd_impl(
    const device uint* w,
    const device half* x,
    const device float* xsum,
    const device float* rs,
    const device uint* osign,
    device bfloat* y,
    device float* scratch,
    constant RumlxTrellisGemmParams& p,
    uint lid,
    uint sgid,
    uint slid,
    uint3 tgid,
    threadgroup float* smem,
    threadgroup float* xsr_t) {
  constexpr int BM = 32;
  constexpr int BN = 128;
  constexpr int BK = 32;
  constexpr int BKP = BK + 8;
  constexpr int W = trellis_words_per_tile<CODE>();
  constexpr int W4 = W / 4;
  constexpr int NB = W4 - 4;

  threadgroup half* Ws = reinterpret_cast<threadgroup half*>(smem);
  threadgroup half* As = Ws + BN * BKP;
  threadgroup float* Cs = smem;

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

  const int dh = int(sgid) >> 1;
  const int item = (int(sgid) & 1) * 32 + int(slid);
  const int dtr = item >> 3;
  const int dtc = (item >> 2) & 1;
  const int dg = item & 3;
  const int R = y_col / 16 + dtr;
  const int tn = 32 * int(sgid);
  const int ar = int(lid) >> 2;
  const int ac = (int(lid) & 3) * 8;
  const device half* xg = x + size_t(y_row + ar) * size_t(K) + size_t(ac);

  simdgroup_float8x8 Cf[4][4];
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      Cf[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  for (int k = kbeg; k < kend; k += BK) {
    const int C = k / 16 + dtc;
    const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
    const device uint4* tp = reinterpret_cast<const device uint4*>(w) +
        size_t(R) * size_t(K / 16) * size_t(W4) + size_t(C >> 5) * size_t(W4 * 32) + size_t(C & 31);
    const uint4 c = tp[dg * gw];
    const uint pv = NB > 0 ? TRELLIS_BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw)
                           : tp[((dg + 3) & 3) * gw].w;
    uint e[8];
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      e[i] = (i < NB) ? TRELLIS_BWORDG(tp, NB * dg + i, gw) : 0u;
    }
    const uint4 av = *reinterpret_cast<const device uint4*>(xg + k);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    trellis_group_store_halves<CODE>(dh, pv, c, e, Ws + (16 * dtr + 4 * dg + 2 * dh) * BKP + 16 * dtc, BKP);
    *reinterpret_cast<threadgroup uint4*>(As + ar * BKP + ac) = av;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (int kk = 0; kk < BK; kk += 8) {
      simdgroup_half8x8 Af[4];
      simdgroup_half8x8 Bf[4];
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) {
        simdgroup_load(Af[i], As + (i * 8) * BKP + kk, BKP);
      }
#pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        simdgroup_load(Bf[j], Ws + (tn + j * 8) * BKP + kk, BKP, ulong2(0, 0), true);
      }
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) {
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          simdgroup_multiply_accumulate(Cf[i][j], Af[i], Bf[j], Cf[i][j]);
        }
      }
    }
  }

  const float cen = p.centre;
  const int tile = int(tgid.y) * p.NBLK_N + int(tgid.x);
  if (int(lid) < BM) {
    float t = 0.0f;
    if (int(lid) < MV) {
      const device float* xp = xsum + size_t(y_row + int(lid)) * size_t(K / XG);
      for (int bb = kbeg / XG; bb < kend / XG; ++bb) {
        t += xp[bb];
      }
    }
    xsr_t[lid] = t * cen;
  }

  device float* slp =
      scratch + ((p.NBLK_N * p.NBLK_M + 3) / 4 * 4) + (size_t(tile) * size_t(S)) * size_t(BM * BN);

  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      simdgroup_store(Cf[i][j], Cs + (i * 8) * BN + tn + j * 8, BN);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sb = (osign[(y_col >> 5) + (int(slid) >> 3)] >> uint((4 * int(slid)) & 31)) & 15u;
  for (int rr = 0; rr < 8; ++rr) {
    const int row = int(sgid) * 8 + rr;
    if (row >= MV) {
      break;
    }
    const float4 v = *reinterpret_cast<threadgroup float4*>(Cs + row * BN + 4 * int(slid));
    const float xr = xsr_t[row];
    float z[4] = {
        (v.x - xr) * rs[y_col + 4 * int(slid) + 0],
        (v.y - xr) * rs[y_col + 4 * int(slid) + 1],
        (v.z - xr) * rs[y_col + 4 * int(slid) + 2],
        (v.w - xr) * rs[y_col + 4 * int(slid) + 3],
    };
    trellis_fwht128_simd(z, slid);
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
      o[0] = trellis_f2bf(z[0]) | (trellis_f2bf(z[1]) << 16);
      o[1] = trellis_f2bf(z[2]) | (trellis_f2bf(z[3]) << 16);
    }
  }

  if (S > 1) {
    threadgroup int* lastf = reinterpret_cast<threadgroup int*>(smem);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (lid == 0u) {
      const uint old = atomic_fetch_add_explicit(
          reinterpret_cast<device atomic_uint*>(scratch) + tile, 1u, memory_order_relaxed);
      lastf[0] = (old == uint(S - 1)) ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lastf[0] == 0) {
      return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (int rr = 0; rr < 8; ++rr) {
      const int row = int(sgid) * 8 + rr;
      if (row >= MV) {
        break;
      }
      float4 a = float4(0.0f);
      for (int s2 = 0; s2 < S; ++s2) {
        a += *reinterpret_cast<device coherent(device) float4*>(
            slp + size_t(s2) * size_t(BM * BN) + size_t(row * BN + 4 * int(slid)));
      }
      device uint* o = reinterpret_cast<device uint*>(
          y + size_t(y_row + row) * size_t(N) + size_t(y_col + 4 * int(slid)));
      o[0] = trellis_f2bf(a.x) | (trellis_f2bf(a.y) << 16);
      o[1] = trellis_f2bf(a.z) | (trellis_f2bf(a.w) << 16);
    }
  }
}

kernel void rumlx_trellis_dense_gemm_simd(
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
  threadgroup float smem[32 * 128];
  threadgroup float xsr_t[32];
  switch (kTrellisCode) {
    case 0: trellis_dense_gemm_simd_impl<0>(w, x, xsum, rs, osign, y, scratch, p, lid, sgid, slid, tgid, smem, xsr_t); break;
    case 1: trellis_dense_gemm_simd_impl<1>(w, x, xsum, rs, osign, y, scratch, p, lid, sgid, slid, tgid, smem, xsr_t); break;
    case 2: trellis_dense_gemm_simd_impl<2>(w, x, xsum, rs, osign, y, scratch, p, lid, sgid, slid, tgid, smem, xsr_t); break;
    case 3: trellis_dense_gemm_simd_impl<3>(w, x, xsum, rs, osign, y, scratch, p, lid, sgid, slid, tgid, smem, xsr_t); break;
    case 4: trellis_dense_gemm_simd_impl<4>(w, x, xsum, rs, osign, y, scratch, p, lid, sgid, slid, tgid, smem, xsr_t); break;
    case 5: trellis_dense_gemm_simd_impl<5>(w, x, xsum, rs, osign, y, scratch, p, lid, sgid, slid, tgid, smem, xsr_t); break;
    default: trellis_dense_gemm_simd_impl<6>(w, x, xsum, rs, osign, y, scratch, p, lid, sgid, slid, tgid, smem, xsr_t); break;
  }
}

// ============================================================================
// 4. Dense Expand + Unrotate (`[N, K]` -> decoded BF16 weight matrix)
// ============================================================================

template <int CODE>
inline void trellis_expand_impl(
    const device uint* w,
    const device float* rs,
    const device uint* osign,
    device half* y,
    constant RumlxTrellisExpandParams& p,
    uint lid,
    uint sg,
    uint lane,
    uint3 tgid,
    threadgroup half* Ws) {
  constexpr int BN = 128;
  constexpr int BK = 64;
  constexpr int BKP = BK + 8;
  constexpr int W = trellis_words_per_tile<CODE>();
  constexpr int W4 = W / 4;
  constexpr int NB = W4 - 4;
  constexpr float CENTRE = trellis_centre<CODE>();

  const int K = p.K;
  const int REM = p.REM;
  const int y_col = int(tgid.y) * BN;
  const int k = int(tgid.z) * BK;
  const int dtr = int(lid) >> 4;
  const int dtc = (int(lid) >> 2) & 3;
  const int dg = int(lid) & 3;
  const int R = y_col / 16 + dtr;
  const int C = k / 16 + dtc;
  const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
  const device uint4* tp = reinterpret_cast<const device uint4*>(w) +
      size_t(R) * size_t(K / 16) * size_t(W4) + size_t(C >> 5) * size_t(W4 * 32) + size_t(C & 31);
  const uint4 c = tp[dg * gw];
  const uint pv = NB > 0 ? TRELLIS_BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw)
                         : tp[((dg + 3) & 3) * gw].w;
  uint e[8];
#pragma clang loop unroll(full)
  for (int i = 0; i < 8; ++i) {
    e[i] = (i < NB) ? TRELLIS_BWORDG(tp, NB * dg + i, gw) : 0u;
  }
  trellis_group_store_whole<CODE>(pv, c, e, Ws + (16 * dtr + 4 * dg) * BKP + 16 * dtc, BKP);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int n0 = y_col + 4 * int(lane);
  const float r4[4] = {rs[n0], rs[n0 + 1], rs[n0 + 2], rs[n0 + 3]};
  const uint sb = (osign[(y_col >> 5) + (int(lane) >> 3)] >> uint((4 * int(lane)) & 31)) & 15u;
  float z[16][4];
#pragma clang loop unroll(full)
  for (int cc = 0; cc < 16; ++cc) {
    const int col = int(sg) * 16 + cc;
#pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) {
      z[cc][q] = (float(Ws[(4 * int(lane) + q) * BKP + col]) - CENTRE) * r4[q];
    }
    trellis_fwht128_simd(z[cc], lane);
#pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) {
      z[cc][q] = ((sb >> uint(q)) & 1u) ? -z[cc][q] : z[cc][q];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (int cc = 0; cc < 16; ++cc) {
#pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) {
      Ws[(4 * int(lane) + q) * BKP + int(sg) * 16 + cc] = half(z[cc][q]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const threadgroup uint4* src = reinterpret_cast<const threadgroup uint4*>(Ws + int(lid) * BKP);
  device uint4* dst =
      reinterpret_cast<device uint4*>(y + size_t(y_col + int(lid)) * size_t(K) + size_t(k));
#pragma clang loop unroll(full)
  for (int j = 0; j < BK / 8; ++j) {
    dst[j] = src[j];
  }
}

kernel void rumlx_trellis_expand(
    const device uint* w [[buffer(0)]],
    const device float* rs [[buffer(1)]],
    const device uint* osign [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant RumlxTrellisExpandParams& p [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  threadgroup half Ws[128 * 72];
  switch (kTrellisCode) {
    case 0: trellis_expand_impl<0>(w, rs, osign, y, p, lid, sg, lane, tgid, Ws); break;
    case 1: trellis_expand_impl<1>(w, rs, osign, y, p, lid, sg, lane, tgid, Ws); break;
    case 2: trellis_expand_impl<2>(w, rs, osign, y, p, lid, sg, lane, tgid, Ws); break;
    case 3: trellis_expand_impl<3>(w, rs, osign, y, p, lid, sg, lane, tgid, Ws); break;
    case 4: trellis_expand_impl<4>(w, rs, osign, y, p, lid, sg, lane, tgid, Ws); break;
    case 5: trellis_expand_impl<5>(w, rs, osign, y, p, lid, sg, lane, tgid, Ws); break;
    default: trellis_expand_impl<6>(w, rs, osign, y, p, lid, sg, lane, tgid, Ws); break;
  }
}

kernel void rumlx_trellis_unrotate(
    const device half* x [[buffer(0)]],
    const device uint* isign [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant RumlxTrellisExpandParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  const int K = p.K;
  const int ROT = p.ROT;
  const int T = ROT / 16;
  const int n = int(tgid.x);
  const int rb = int(tgid.y) * ROT;
  const device half4* xp =
      reinterpret_cast<const device half4*>(x + size_t(n) * size_t(K) + size_t(rb) + tid * 16u);
  float v[16];
#pragma clang loop unroll(full)
  for (int j = 0; j < 4; ++j) {
    const half4 hv = xp[j];
    v[4 * j + 0] = hv.x;
    v[4 * j + 1] = hv.y;
    v[4 * j + 2] = hv.z;
    v[4 * j + 3] = hv.w;
  }
  trellis_fwht16(v);
  const float sc = rsqrt(float(ROT));
  if (ROT >= 512) {
    threadgroup float xs[4096];
    const int G = ROT / 512;
#pragma clang loop unroll(full)
    for (uint dl = 1u; dl < 32u; dl <<= 1) {
      const bool up = (lane & dl) != 0u;
#pragma clang loop unroll(full)
      for (int j = 0; j < 16; ++j) {
        const float t = simd_shuffle_xor(v[j], dl);
        v[j] = up ? (t - v[j]) : (v[j] + t);
      }
    }
#pragma clang loop unroll(full)
    for (int j = 0; j < 16; ++j) {
      xs[tid * 16u + uint(j)] = v[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device bfloat* om = y + size_t(n) * size_t(K) + size_t(rb);
    for (int idx = int(tid); idx < 512; idx += T) {
      float o[8];
      for (int g = 0; g < G; ++g) {
        o[g] = xs[g * 512 + idx];
      }
      for (int h = 1; h < G; h <<= 1) {
        for (int g = 0; g < G; ++g) {
          if ((g & h) == 0) {
            const float a = o[g];
            const float c = o[g + h];
            o[g] = a + c;
            o[g + h] = a - c;
          }
        }
      }
      for (int g = 0; g < G; ++g) {
        const int col = rb + g * 512 + idx;
        const bool neg = ((isign[col >> 5] >> uint(col & 31)) & 1u) != 0u;
        om[g * 512 + idx] = bfloat(neg ? (-o[g] * sc) : (o[g] * sc));
      }
    }
  } else {
    for (uint dl = 1u; dl < uint(T); dl <<= 1) {
      const bool up = (tid & dl) != 0u;
#pragma clang loop unroll(full)
      for (int j = 0; j < 16; ++j) {
        const float t = simd_shuffle_xor(v[j], dl);
        v[j] = up ? (t - v[j]) : (v[j] + t);
      }
    }
    const uint sbits = (isign[(rb + int(tid) * 16) >> 5] >> ((tid & 1u) * 16u)) & 0xFFFFu;
    device bfloat* om = y + size_t(n) * size_t(K) + size_t(rb) + tid * 16u;
#pragma clang loop unroll(full)
    for (int j = 0; j < 16; ++j) {
      const bool neg = ((sbits >> uint(j)) & 1u) != 0u;
      om[j] = bfloat(neg ? (-v[j] * sc) : (v[j] * sc));
    }
  }
}

// ============================================================================
// 5. MoE Decode Gate+Up (`M <= 64`, optional gated/folded shared expert)
// ============================================================================

template <int CODE>
inline void trellis_moe_main_1(
    const device uint4* tbase,
    threadgroup const half* xh,
    threadgroup float* zp,
    int MI,
    int REM,
    int tr,
    uint lane) {
  constexpr int W = trellis_words_per_tile<CODE>();
  constexpr int W4 = W / 4;
  constexpr int NB = W4 - 4;

  const int gw0 = (REM > 0 && MI == 1) ? REM : 32;
  const bool live0 = (gw0 == 32) || (int(lane) < REM);
  uint4 cn = live0 ? tbase[0] : uint4(0u);
  uint pn = !live0 ? 0u : (NB > 0 ? TRELLIS_BWORDG(tbase, 4 * NB - 1, gw0) : tbase[3 * gw0].w);
  uint en[8];
#pragma clang loop unroll(full)
  for (int i = 0; i < 8; ++i) {
    en[i] = (live0 && i < NB) ? TRELLIS_BWORDG(tbase, i, gw0) : 0u;
  }

  float a4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const bool g4 = (lane & 16u) != 0u;
  const bool g3 = (lane & 8u) != 0u;

  for (int it = 0; it < 4 * MI; ++it) {
    const int g = it / MI;
    const int m = it % MI;
    const uint4 c = cn;
    const uint pv = pn;
    uint e[8];
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      e[i] = en[i];
    }
    if (it + 1 < 4 * MI) {
      const int g1 = (it + 1) / MI;
      const int m1 = (it + 1) % MI;
      const int gw = (REM > 0 && m1 == MI - 1) ? REM : 32;
      const bool live1 = (gw == 32) || (int(lane) < REM);
      const device uint4* tp = tbase + size_t(m1) * size_t(W4 * 32);
      cn = live1 ? tp[g1 * gw] : uint4(0u);
      pn = !live1 ? 0u
          : (NB > 0 ? TRELLIS_BWORDG(tp, g1 == 0 ? 4 * NB - 1 : NB * g1 - 1, gw)
                    : tp[((g1 + 3) & 3) * gw].w);
#pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) {
        en[i] = (live1 && i < NB) ? TRELLIS_BWORDG(tp, NB * g1 + i, gw) : 0u;
      }
    }
    if (REM == 0 || m != MI - 1 || int(lane) < REM) {
      const threadgroup uint4* xq =
          reinterpret_cast<const threadgroup uint4*>(xh + 16 * (32 * m + int(lane)));
      const uint4 h0 = xq[0];
      const uint4 h1 = xq[1];
      const uint hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
      float xv[16];
#pragma clang loop unroll(full)
      for (int j = 0; j < 8; ++j) {
        const half2 hv = as_type<half2>(hw[j]);
        xv[2 * j] = float(hv.x);
        xv[2 * j + 1] = float(hv.y);
      }
      trellis_group_fma_1<CODE>(pv, c, e, xv, a4);
    }
    if (m == MI - 1) {
      float r2[2];
#pragma clang loop unroll(full)
      for (int i = 0; i < 2; ++i) {
        const float sd = g4 ? a4[i] : a4[i + 2];
        const float kp = g4 ? a4[i + 2] : a4[i];
        r2[i] = kp + simd_shuffle_xor(sd, 16);
      }
      float r1 = (g3 ? r2[1] : r2[0]) + simd_shuffle_xor(g3 ? r2[0] : r2[1], 8);
      r1 += simd_shuffle_xor(r1, 4);
      r1 += simd_shuffle_xor(r1, 2);
      r1 += simd_shuffle_xor(r1, 1);
      if ((lane & 7u) == 0u) {
        zp[tr * 16 + 4 * g + int((lane >> 3) & 3u)] = r1;
      }
      a4[0] = 0.0f;
      a4[1] = 0.0f;
      a4[2] = 0.0f;
      a4[3] = 0.0f;
    }
  }
}

inline void trellis_moe_dispatch_main(
    int code,
    const device uint4* tbase,
    threadgroup const half* xh,
    threadgroup float* zp,
    int MI,
    int REM,
    int tr,
    uint lane) {
  switch (code) {
    case 0: trellis_moe_main_1<0>(tbase, xh, zp, MI, REM, tr, lane); break;
    case 1: trellis_moe_main_1<1>(tbase, xh, zp, MI, REM, tr, lane); break;
    case 2: trellis_moe_main_1<2>(tbase, xh, zp, MI, REM, tr, lane); break;
    case 3: trellis_moe_main_1<3>(tbase, xh, zp, MI, REM, tr, lane); break;
    case 4: trellis_moe_main_1<4>(tbase, xh, zp, MI, REM, tr, lane); break;
    case 5: trellis_moe_main_1<5>(tbase, xh, zp, MI, REM, tr, lane); break;
    default: trellis_moe_main_1<6>(tbase, xh, zp, MI, REM, tr, lane); break;
  }
}

inline int trellis_w4_of(int code) {
  switch (code) {
    case 0: return 4;
    case 1: return 5;
    case 2: return 6;
    case 3: return 7;
    case 4: return 8;
    case 5: return 10;
    default: return 12;
  }
}

kernel void rumlx_trellis_moe_decode_gu(
    const device uint* w [[buffer(0)]],
    const device float* rs [[buffer(1)]],
    const device uint* os [[buffer(2)]],
    const device uint* wsh [[buffer(3)]],
    const device uint* isg [[buffer(4)]],
    const device bfloat* x [[buffer(5)]],
    const device uint* idx [[buffer(6)]],
    const device bfloat* gw [[buffer(7)]],
    device float* y [[buffer(8)]],
    constant RumlxTrellisMoeDecodeParams& p [[buffer(9)]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg_u [[threadgroup_position_in_grid]]) {
  constexpr int T = 256;
  constexpr int TR = 8;
  constexpr int ROWS = 128;

  threadgroup float xs[2048];
  threadgroup half xh[4096];
  threadgroup float zp[ROWS];
  threadgroup float xsum_t;

  const int M = p.M;
  const int N = p.N;
  const int K = p.K;
  const int KR = p.KR;
  const int ROT = p.ROT;
  const int REM = p.REM;
  const int NSPLIT = p.NSPLIT;
  const int NE = p.NE;
  const int TOPK = p.TOPK;
  const int NSEL = p.NSEL;
  const int HAS_SH = p.HAS_SH;
  const int NBLK = N / ROWS;
  const int MI = (KR + 511) / 512;

  int tg = int(tg_u);
  if (HAS_SH != 0) {
    if (tg < M) {
      const device bfloat* xr = x + size_t(tg) * size_t(K);
      float acc = 0.0f;
      for (int k = int(tid); k < K; k += T) {
        acc += float(xr[k]) * float(gw[k]);
      }
      acc = simd_sum(acc);
      if (lane == 0u) {
        zp[sg] = acc;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) {
        float t = 0.0f;
        for (int i = 0; i < T / 32; ++i) {
          t += zp[i];
        }
        y[size_t(M) * size_t(NSEL) * size_t(NSPLIT) * size_t(N) + size_t(tg)] = t;
      }
      return;
    }
    tg -= M;
  }

  const int row = tg % M;
  const int rest0 = tg / M;
  const int split = rest0 % NSPLIT;
  const int rest = rest0 / NSPLIT;
  const int blk = rest % NBLK;
  const int s = rest / NBLK;
  const bool sh = (HAS_SH != 0) && (s == NSEL - 1);
  const uint e = sh ? 0u : idx[row * TOPK + s];
  const int active_code = sh ? kTrellisSharedCode : kTrellisCode;
  const int W4_routed = trellis_w4_of(kTrellisCode);
  const int W4_act = trellis_w4_of(active_code);
  const device uint4* wp =
      reinterpret_cast<const device uint4*>(sh ? wsh : w) +
      size_t(e) * (size_t(N / 16) * size_t(K / 16) * size_t(W4_routed));
  const uint ei = sh ? uint(NE) : e;
  const device float* rsp = rs + size_t(ei) * size_t(N);
  const device uint* osp = os + size_t(ei) * size_t(N / 32);
  const device bfloat* xp0 = x + size_t(row) * size_t(K);

  const int k0 = split * KR;
  const int rbase = (k0 / ROT) * ROT;
  const int kh = (k0 - rbase) / KR;
  const int tr = int(sg);
  const int R = blk * TR + tr;
  const device uint4* tbase =
      wp + size_t(R) * size_t(K / 16) * size_t(W4_act) + size_t(k0 >> 9) * size_t(W4_act * 32) + lane;

  // Input rotation of x[row] with shared 2D isg
  if (ROT >= 512) {
    const int PPT = KR / 256;
    const int NSB = ROT / KR;
    const int M8 = KR / 8;
    const int jl = (int(tid) >> 5) * M8 + int(lane) * PPT;
    float u[8];
    for (int r = 0; r < PPT; ++r) {
      u[r] = 0.0f;
    }
    for (int sb = 0; sb < NSB; ++sb) {
      const int j0 = rbase + sb * KR + jl;
      const uint sbits = isg[j0 >> 5] >> uint(j0 & 31);
      const uint nb = popcount(uint(kh & sb)) & 1u;
      const device uint* xq = reinterpret_cast<const device uint*>(xp0 + j0);
      for (int r2 = 0; r2 < PPT / 2; ++r2) {
        const uint pk = xq[r2];
        const float v0 = as_type<float>(pk << 16);
        const float v1 = as_type<float>(pk & 0xFFFF0000u);
        u[2 * r2] += (((sbits >> uint(2 * r2)) & 1u) ^ nb) ? -v0 : v0;
        u[2 * r2 + 1] += (((sbits >> uint(2 * r2 + 1)) & 1u) ^ nb) ? -v1 : v1;
      }
    }
    if (tid == 0u) {
      xsum_t = float(KR) * u[0];
    }
    for (int hh = 1; hh < PPT; hh <<= 1) {
      for (int r = 0; r < PPT; ++r) {
        if ((r & hh) == 0) {
          const float a = u[r];
          const float b = u[r + hh];
          u[r] = a + b;
          u[r + hh] = a - b;
        }
      }
    }
#pragma clang loop unroll(full)
    for (uint dl = 1u; dl < 32u; dl <<= 1) {
      const bool up = (lane & dl) != 0u;
      for (int r = 0; r < PPT; ++r) {
        const float y2 = simd_shuffle_xor(u[r], dl);
        u[r] = up ? (y2 - u[r]) : (u[r] + y2);
      }
    }
    for (int r = 0; r < PPT; ++r) {
      xs[jl + r] = u[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int m = int(tid); m < M8; m += T) {
      float o[8];
#pragma clang loop unroll(full)
      for (int g = 0; g < 8; ++g) {
        o[g] = xs[g * M8 + m];
      }
#pragma clang loop unroll(full)
      for (int hh = 1; hh < 8; hh <<= 1) {
#pragma clang loop unroll(full)
        for (int g = 0; g < 8; ++g) {
          if ((g & hh) == 0) {
            const float a = o[g];
            const float b = o[g + hh];
            o[g] = a + b;
            o[g + hh] = a - b;
          }
        }
      }
#pragma clang loop unroll(full)
      for (int g = 0; g < 8; ++g) {
        xh[g * M8 + m] = half(o[g] * (1.0f / 64.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    const int VPL = ROT / 32;
    float part = 0.0f;
    for (int b = int(sg); b < KR / ROT; b += T / 32) {
      const int j0 = rbase + b * ROT + int(lane) * VPL;
      const uint sbits = isg[j0 >> 5] >> uint(j0 & 31);
      float u[8];
      for (int r = 0; r < VPL; ++r) {
        const float hv = float(xp0[j0 + r]);
        u[r] = ((sbits >> uint(r)) & 1u) ? -hv : hv;
      }
      part += float(ROT) * u[0];
      for (int hh = 1; hh < VPL; hh <<= 1) {
        for (int r = 0; r < VPL; ++r) {
          if ((r & hh) == 0) {
            const float a = u[r];
            const float c2 = u[r + hh];
            u[r] = a + c2;
            u[r + hh] = a - c2;
          }
        }
      }
#pragma clang loop unroll(full)
      for (uint dl = 1u; dl < 32u; dl <<= 1) {
        const bool up = (lane & dl) != 0u;
        for (int r = 0; r < VPL; ++r) {
          const float y2 = simd_shuffle_xor(u[r], dl);
          u[r] = up ? (y2 - u[r]) : (u[r] + y2);
        }
      }
      for (int r = 0; r < VPL; ++r) {
        xh[j0 - rbase + r] = half(u[r] * (1.0f / 64.0f));
      }
    }
    if (lane == 0u) {
      xs[sg] = part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float t = 0.0f;
      for (int q = 0; q < T / 32; ++q) {
        t += xs[q];
      }
      xsum_t = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  trellis_moe_dispatch_main(active_code, tbase, xh, zp, MI, REM, tr, lane);

  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float centre = sh ? p.centre_sh : p.centre;
  if (sg != 0u) {
    return;
  }
  const int rb = 4 * int(lane);
  const int row0 = blk * ROWS + rb;
  float z[4];
#pragma clang loop unroll(full)
  for (int q = 0; q < 4; ++q) {
    z[q] = (64.0f * zp[rb + q] * 16777216.0f - centre * xsum_t) * rsp[row0 + q];
  }
  trellis_fwht128_simd(z, lane);
  const uint sbb = (osp[row0 >> 5] >> uint(row0 & 31)) & 15u;
#pragma clang loop unroll(full)
  for (int q = 0; q < 4; ++q) {
    z[q] = ((sbb >> uint(q)) & 1u) ? -z[q] : z[q];
  }
  *reinterpret_cast<device float4*>(
      y + ((size_t(row) * size_t(NSEL) + size_t(s)) * size_t(NSPLIT) + size_t(split)) * size_t(N) +
      size_t(row0)) = float4(z[0], z[1], z[2], z[3]);
}

// ============================================================================
// 6. MoE Decode Down (`M <= 64`, SiLU / ClampedSiLU / SiTU, slots / parts / sum)
// ============================================================================

kernel void rumlx_trellis_moe_decode_dn(
    const device uint* w [[buffer(0)]],
    const device float* rs [[buffer(1)]],
    const device uint* os [[buffer(2)]],
    const device uint* isx [[buffer(3)]],
    const device uint* wsh [[buffer(4)]],
    const device float* h [[buffer(5)]],
    const device uint* idx [[buffer(6)]],
    const device bfloat* scores [[buffer(7)]],
    const device uchar* res_raw [[buffer(8)]],
    device uchar* y_raw [[buffer(9)]],
    device float* scratch [[buffer(10)]],
    constant RumlxTrellisMoeDecodeParams& p [[buffer(11)]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg_u [[threadgroup_position_in_grid]]) {
  constexpr int T = 256;
  constexpr int TR = 8;
  constexpr int ROWS = 128;

  threadgroup float xs[2048];
  threadgroup half xh[4096];
  threadgroup float zp[ROWS];
  threadgroup float xsum_t;

  const int M = p.M;
  const int N = p.N;
  const int K = p.K;
  const int KR = p.KR;
  const int ROT = p.ROT;
  const int REM = p.REM;
  const int NSPLIT = p.NSPLIT;
  const int NE = p.NE;
  const int TOPK = p.TOPK;
  const int NSEL = p.NSEL;
  const int HAS_SH = p.HAS_SH;
  const int HAS_RES = p.HAS_RES;
  const int NSPG = p.NSPG;
  const int NBLK = N / ROWS;
  const int MI = (KR + 511) / 512;

  const int tg = int(tg_u);
  const int row = tg % M;
  const int rest0 = tg / M;
  const int split = rest0 % NSPLIT;
  const int rest = rest0 / NSPLIT;
  const int blk = rest % NBLK;
  const int s = rest / NBLK;
  const bool sh = (HAS_SH != 0) && (s == NSEL - 1);
  const uint e = sh ? 0u : idx[row * TOPK + s];
  const int active_code = sh ? kTrellisSharedCode : kTrellisCode;
  const int W4_routed = trellis_w4_of(kTrellisCode);
  const int W4_act = trellis_w4_of(active_code);
  const device uint4* wp =
      reinterpret_cast<const device uint4*>(sh ? wsh : w) +
      size_t(e) * (size_t(N / 16) * size_t(K / 16) * size_t(W4_routed));
  const uint ei = sh ? uint(NE) : e;
  const device float* rsp = rs + size_t(ei) * size_t(N);
  const device uint* osp = os + size_t(ei) * size_t(N / 32);
  const device uint* isp = isx + size_t(ei) * size_t(K / 32);
  const device float* hp = h + (size_t(row) * size_t(NSEL) + size_t(s)) * size_t(NSPG) * size_t(2 * K);

  const int k0 = split * KR;
  const int rbase = (k0 / ROT) * ROT;
  const int kh = (k0 - rbase) / KR;
  const int tr = int(sg);
  const int R = blk * TR + tr;
  const device uint4* tbase =
      wp + size_t(R) * size_t(K / 16) * size_t(W4_act) + size_t(k0 >> 9) * size_t(W4_act * 32) + lane;

  if (ROT >= 512) {
    const int PPT = KR / 256;
    const int NSB = ROT / KR;
    const int M8 = KR / 8;
    const int jl = (int(tid) >> 5) * M8 + int(lane) * PPT;
    float u[8];
    for (int r = 0; r < PPT; ++r) {
      u[r] = 0.0f;
    }
    for (int sb = 0; sb < NSB; ++sb) {
      const int j0 = rbase + sb * KR + jl;
      const uint sbits = isp[j0 >> 5] >> uint(j0 & 31);
      const uint nb = popcount(uint(kh & sb)) & 1u;
      for (int r = 0; r < PPT; ++r) {
        float g = 0.0f;
        float uu = 0.0f;
        for (int sp = 0; sp < NSPG; ++sp) {
          g += hp[size_t(sp) * size_t(2 * K) + size_t(j0 + r)];
          uu += hp[size_t(sp) * size_t(2 * K) + size_t(K + j0 + r)];
        }
        const float hv = trellis_act(g, uu, p.ACT_KIND, p.ACT_P0, p.ACT_P1);
        u[r] += (((sbits >> uint(r)) & 1u) ^ nb) ? -hv : hv;
      }
    }
    if (tid == 0u) {
      xsum_t = float(KR) * u[0];
    }
    for (int hh = 1; hh < PPT; hh <<= 1) {
      for (int r = 0; r < PPT; ++r) {
        if ((r & hh) == 0) {
          const float a = u[r];
          const float b = u[r + hh];
          u[r] = a + b;
          u[r + hh] = a - b;
        }
      }
    }
#pragma clang loop unroll(full)
    for (uint dl = 1u; dl < 32u; dl <<= 1) {
      const bool up = (lane & dl) != 0u;
      for (int r = 0; r < PPT; ++r) {
        const float y2 = simd_shuffle_xor(u[r], dl);
        u[r] = up ? (y2 - u[r]) : (u[r] + y2);
      }
    }
    for (int r = 0; r < PPT; ++r) {
      xs[jl + r] = u[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int m = int(tid); m < M8; m += T) {
      float o[8];
#pragma clang loop unroll(full)
      for (int g = 0; g < 8; ++g) {
        o[g] = xs[g * M8 + m];
      }
#pragma clang loop unroll(full)
      for (int hh = 1; hh < 8; hh <<= 1) {
#pragma clang loop unroll(full)
        for (int g = 0; g < 8; ++g) {
          if ((g & hh) == 0) {
            const float a = o[g];
            const float b = o[g + hh];
            o[g] = a + b;
            o[g + hh] = a - b;
          }
        }
      }
#pragma clang loop unroll(full)
      for (int g = 0; g < 8; ++g) {
        xh[g * M8 + m] = half(o[g] * (1.0f / 64.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    const int VPL = ROT / 32;
    float part = 0.0f;
    for (int b = int(sg); b < KR / ROT; b += T / 32) {
      const int j0 = rbase + b * ROT + int(lane) * VPL;
      const uint sbits = isp[j0 >> 5] >> uint(j0 & 31);
      float u[8];
      for (int r = 0; r < VPL; ++r) {
        float g = 0.0f;
        float uu = 0.0f;
        for (int sp = 0; sp < NSPG; ++sp) {
          g += hp[size_t(sp) * size_t(2 * K) + size_t(j0 + r)];
          uu += hp[size_t(sp) * size_t(2 * K) + size_t(K + j0 + r)];
        }
        const float hv = trellis_act(g, uu, p.ACT_KIND, p.ACT_P0, p.ACT_P1);
        u[r] = ((sbits >> uint(r)) & 1u) ? -hv : hv;
      }
      part += float(ROT) * u[0];
      for (int hh = 1; hh < VPL; hh <<= 1) {
        for (int r = 0; r < VPL; ++r) {
          if ((r & hh) == 0) {
            const float a = u[r];
            const float c2 = u[r + hh];
            u[r] = a + c2;
            u[r + hh] = a - c2;
          }
        }
      }
#pragma clang loop unroll(full)
      for (uint dl = 1u; dl < 32u; dl <<= 1) {
        const bool up = (lane & dl) != 0u;
        for (int r = 0; r < VPL; ++r) {
          const float y2 = simd_shuffle_xor(u[r], dl);
          u[r] = up ? (y2 - u[r]) : (u[r] + y2);
        }
      }
      for (int r = 0; r < VPL; ++r) {
        xh[j0 - rbase + r] = half(u[r] * (1.0f / 64.0f));
      }
    }
    if (lane == 0u) {
      xs[sg] = part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float t = 0.0f;
      for (int q = 0; q < T / 32; ++q) {
        t += xs[q];
      }
      xsum_t = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  trellis_moe_dispatch_main(active_code, tbase, xh, zp, MI, REM, tr, lane);

  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float centre = sh ? p.centre_sh : p.centre;
  if (sg != 0u) {
    return;
  }
  const int rb = 4 * int(lane);
  const int row0 = blk * ROWS + rb;
  float z[4];
#pragma clang loop unroll(full)
  for (int q = 0; q < 4; ++q) {
    z[q] = (64.0f * zp[rb + q] * 16777216.0f - centre * xsum_t) * rsp[row0 + q];
  }
  trellis_fwht128_simd(z, lane);
  const uint sbb = (osp[row0 >> 5] >> uint(row0 & 31)) & 15u;

  float wgt;
  if (sh) {
    const float gl = h[size_t(M) * size_t(NSEL) * size_t(NSPG) * size_t(2 * K) + size_t(row)];
    wgt = 1.0f / (1.0f + metal::precise::exp(-gl));
  } else {
    wgt = float(scores[row * TOPK + s]);
  }
#pragma clang loop unroll(full)
  for (int q = 0; q < 4; ++q) {
    z[q] = (((sbb >> uint(q)) & 1u) ? -z[q] : z[q]) * wgt;
  }

  if (kTrellisMoeDnMode == 0) {
    device bfloat* y_bf = reinterpret_cast<device bfloat*>(y_raw);
    *reinterpret_cast<device bfloat4*>(
        y_bf + (size_t(row) * size_t(NSEL) + size_t(s)) * size_t(N) + size_t(row0)) =
        bfloat4(float4(z[0], z[1], z[2], z[3]));
  } else if (kTrellisMoeDnMode == 1) {
    device float* y_f32 = reinterpret_cast<device float*>(y_raw);
    *reinterpret_cast<device float4*>(
        y_f32 + ((size_t(row) * size_t(NSEL) + size_t(s)) * size_t(NSPLIT) + size_t(split)) * size_t(N) +
        size_t(row0)) = float4(z[0], z[1], z[2], z[3]);
  } else {
    float4 v = float4(z[0], z[1], z[2], z[3]);
    if (NSPLIT == 1) {
      v = float4(bfloat4(v));
    }
    device coherent(device) float4* parts =
        reinterpret_cast<device coherent(device) float4*>(scratch + ((M * NBLK + 3) & ~3));
    const size_t prow = size_t(row) * size_t(NSEL) * size_t(NSPLIT);
    parts[((prow + size_t(s * NSPLIT + split)) * size_t(N) + size_t(row0)) / 4u] = v;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    simdgroup_barrier(mem_flags::mem_device);
    uint old = 0u;
    if (lane == 0u) {
      old = atomic_fetch_add_explicit(
          reinterpret_cast<device atomic_uint*>(scratch) + row * NBLK + blk, 1u,
          memory_order_relaxed);
    }
    old = simd_broadcast(old, 0);
    if (old != uint(NSEL * NSPLIT - 1)) {
      return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const size_t o = size_t(row) * size_t(N) + size_t(row0);
    float4 a = float4(0.0f);
    if (HAS_RES != 0) {
      if (kTrellisOutDtype == 0) {
        const device bfloat* r = reinterpret_cast<const device bfloat*>(res_raw);
        a = float4(float(r[o]), float(r[o + 1]), float(r[o + 2]), float(r[o + 3]));
      } else if (kTrellisOutDtype == 1) {
        const device half* r = reinterpret_cast<const device half*>(res_raw);
        a = float4(float(r[o]), float(r[o + 1]), float(r[o + 2]), float(r[o + 3]));
      } else {
        const device float* r = reinterpret_cast<const device float*>(res_raw);
        a = float4(r[o], r[o + 1], r[o + 2], r[o + 3]);
      }
    }
    for (int j = 0; j < NSEL * NSPLIT; ++j) {
      a += parts[((prow + size_t(j)) * size_t(N) + size_t(row0)) / 4u];
    }
    if (kTrellisOutDtype == 0) {
      device bfloat* y_bf = reinterpret_cast<device bfloat*>(y_raw);
      y_bf[o + 0] = bfloat(a.x);
      y_bf[o + 1] = bfloat(a.y);
      y_bf[o + 2] = bfloat(a.z);
      y_bf[o + 3] = bfloat(a.w);
    } else if (kTrellisOutDtype == 1) {
      device half* y_fp = reinterpret_cast<device half*>(y_raw);
      y_fp[o + 0] = half(a.x);
      y_fp[o + 1] = half(a.y);
      y_fp[o + 2] = half(a.z);
      y_fp[o + 3] = half(a.w);
    } else {
      device float* y_f32 = reinterpret_cast<device float*>(y_raw);
      y_f32[o + 0] = a.x;
      y_f32[o + 1] = a.y;
      y_f32[o + 2] = a.z;
      y_f32[o + 3] = a.w;
    }
  }
}

// ============================================================================
// 7. MoE Prefill Helpers: Plan, Act+Rotate, Metal 3.2 Gather GEMM, Combine
// ============================================================================

kernel void rumlx_trellis_moe_plan(
    const device uint* order [[buffer(0)]],
    const device uint* flat [[buffer(1)]],
    device uint* tiles [[buffer(2)]],
    device uint* inv [[buffer(3)]],
    constant RumlxTrellisMoePlanParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup uint scan[1024];
  const uint P = p.P;
  const uint TMAX = p.TMAX;
  const int NE = p.NE;
  const uint BM = uint(p.BM);
  const int e = int(tid);

  uint lo = 0u;
  uint cnt = 0u;
  if (e <= NE) {
    uint a = 0u, b = P;
    while (a < b) {
      const uint mid = (a + b) >> 1;
      if (int(flat[order[mid]]) < e) {
        a = mid + 1u;
      } else {
        b = mid;
      }
    }
    lo = a;
    uint a2 = a, b2 = P;
    while (a2 < b2) {
      const uint mid = (a2 + b2) >> 1;
      if (int(flat[order[mid]]) <= e) {
        a2 = mid + 1u;
      } else {
        b2 = mid;
      }
    }
    cnt = a2 - a;
  }
  const uint n = (cnt + BM - 1u) / BM;
  scan[tid] = n;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint d = 1u; d < 1024u; d <<= 1) {
    const uint v = (tid >= d) ? scan[tid - d] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    scan[tid] += v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint off = scan[tid] - n;
  const uint total = scan[1023];
  for (uint j = 0u; j < n; ++j) {
    const uint t = off + j;
    if (t < TMAX) {
      tiles[4u * t + 0u] = uint(e);
      tiles[4u * t + 1u] = lo + j * BM;
      tiles[4u * t + 2u] = min(BM, cnt - j * BM);
      tiles[4u * t + 3u] = 0u;
    }
  }
  for (uint t = total + tid; t < TMAX; t += 1024u) {
    tiles[4u * t + 0u] = 0u;
    tiles[4u * t + 1u] = 0u;
    tiles[4u * t + 2u] = 0u;
    tiles[4u * t + 3u] = 0u;
  }
  for (uint idx_p = tid; idx_p < P; idx_p += 1024u) {
    inv[order[idx_p]] = idx_p;
  }
}

kernel void rumlx_trellis_moe_act_rotate(
    const device bfloat* gu [[buffer(0)]],
    const device uint* order [[buffer(1)]],
    const device uint* flat [[buffer(2)]],
    const device uint* isx [[buffer(3)]],
    device half* y [[buffer(4)]],
    device float* xsumo [[buffer(5)]],
    constant RumlxTrellisMoeActRotParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  const int m = int(tgid.x);
  const int b = int(tgid.y);
  const int K = p.K;
  const int ROT = p.ROT;
  const int T = ROT / 16;
  const int rb = b * ROT;
  if (m >= p.P) {
    return;
  }
  const int ex = int(flat[order[m]]);
  const device uint* isp = isx + size_t(ex) * size_t(K / 32);
  const device bfloat* gp = gu + size_t(m) * size_t(2 * K) + size_t(rb) + tid * 16u;
  device half* om = y + size_t(m) * size_t(K) + size_t(rb);
  const uint sbits = (isp[(rb + int(tid) * 16) >> 5] >> ((tid & 1u) * 16u)) & 0xFFFFu;
  float v[16];
#pragma clang loop unroll(full)
  for (int j = 0; j < 16; ++j) {
    const float hv = trellis_act(float(gp[j]), float(gp[K + j]), p.ACT_KIND, p.ACT_P0, p.ACT_P1);
    v[j] = ((sbits >> uint(j)) & 1u) ? -hv : hv;
  }
  trellis_fwht16(v);

  if (ROT >= 512) {
    threadgroup float xs[4096];
    threadgroup float csum[8][8];
    const int G = ROT / 512;
#pragma clang loop unroll(full)
    for (uint dl = 1u; dl < 32u; dl <<= 1) {
      const bool up = (lane & dl) != 0u;
#pragma clang loop unroll(full)
      for (int j = 0; j < 16; ++j) {
        const float t = simd_shuffle_xor(v[j], dl);
        v[j] = up ? (t - v[j]) : (v[j] + t);
      }
    }
#pragma clang loop unroll(full)
    for (int j = 0; j < 16; ++j) {
      xs[tid * 16u + uint(j)] = v[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = rsqrt(float(ROT));
    float gs[8];
    for (int g = 0; g < G; ++g) {
      gs[g] = 0.0f;
    }
    for (int idx = int(tid); idx < 512; idx += T) {
      float o[8];
      for (int g = 0; g < G; ++g) {
        o[g] = xs[g * 512 + idx];
      }
      for (int h = 1; h < G; h <<= 1) {
        for (int g = 0; g < G; ++g) {
          if ((g & h) == 0) {
            const float a = o[g];
            const float c = o[g + h];
            o[g] = a + c;
            o[g + h] = a - c;
          }
        }
      }
      for (int g = 0; g < G; ++g) {
        const half hv = half(o[g] * sc);
        om[g * 512 + idx] = hv;
        gs[g] += float(hv);
      }
    }
    for (int g = 0; g < G; ++g) {
      const float t = simd_sum(gs[g]);
      if (lane == 0u) {
        csum[sg][g] = t;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < G) {
      float t = 0.0f;
      for (int q = 0; q < T / 32; ++q) {
        t += csum[q][tid];
      }
      xsumo[size_t(m) * size_t(K / 512) + size_t(b * G + int(tid))] = t;
    }
  } else {
    for (uint dl = 1u; dl < uint(T); dl <<= 1) {
      const bool up = (tid & dl) != 0u;
#pragma clang loop unroll(full)
      for (int j = 0; j < 16; ++j) {
        const float t = simd_shuffle_xor(v[j], dl);
        v[j] = up ? (t - v[j]) : (v[j] + t);
      }
    }
    const float sc = rsqrt(float(ROT));
    float s = 0.0f;
#pragma clang loop unroll(full)
    for (int j = 0; j < 16; ++j) {
      const half hv = half(v[j] * sc);
      om[tid * 16u + uint(j)] = hv;
      s += float(hv);
    }
    for (uint dl = 1u; dl < uint(T); dl <<= 1) {
      s += simd_shuffle_xor(s, dl);
    }
    if (tid == 0u) {
      xsumo[size_t(m) * size_t(K / ROT) + size_t(b)] = s;
    }
  }
}

template <int CODE>
inline void trellis_moe_gemm_simd_loop(
    const device uint4* wb,
    const device half* xg,
    threadgroup half* Ws,
    threadgroup half* As,
    thread simdgroup_float8x8 (&Cf)[2][4],
    int K,
    int REM,
    int R,
    int dtr,
    int dtc,
    int dg,
    int dh,
    int tn,
    int ar,
    int ac) {
  constexpr int BK = 32;
  constexpr int BKP = BK + 8;
  constexpr int W = trellis_words_per_tile<CODE>();
  constexpr int W4 = W / 4;
  constexpr int NB = W4 - 4;

  for (int k = 0; k < K; k += BK) {
    const int C = k / 16 + dtc;
    const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
    const device uint4* tp =
        wb + size_t(R) * size_t(K / 16) * size_t(W4) + size_t(C >> 5) * size_t(W4 * 32) + size_t(C & 31);
    const uint4 c = tp[dg * gw];
    const uint pv = NB > 0 ? TRELLIS_BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw)
                           : tp[((dg + 3) & 3) * gw].w;
    uint e[8];
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      e[i] = (i < NB) ? TRELLIS_BWORDG(tp, NB * dg + i, gw) : 0u;
    }
    const uint2 a2 = *reinterpret_cast<const device uint2*>(xg + k);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    trellis_group_store_halves<CODE>(dh, pv, c, e, Ws + (16 * dtr + 4 * dg + 2 * dh) * BKP + 16 * dtc, BKP);
    *reinterpret_cast<threadgroup uint2*>(As + ar * BKP + ac) = a2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (int kk = 0; kk < BK; kk += 8) {
      simdgroup_half8x8 Af[2];
      simdgroup_half8x8 Bf[4];
#pragma clang loop unroll(full)
      for (int i = 0; i < 2; ++i) {
        simdgroup_load(Af[i], As + (i * 8) * BKP + kk, BKP);
      }
#pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        simdgroup_load(Bf[j], Ws + (tn + j * 8) * BKP + kk, BKP, ulong2(0, 0), true);
      }
#pragma clang loop unroll(full)
      for (int i = 0; i < 2; ++i) {
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          simdgroup_multiply_accumulate(Cf[i][j], Af[i], Bf[j], Cf[i][j]);
        }
      }
    }
  }
}

kernel void rumlx_trellis_moe_gemm_simd(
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
  constexpr int BM = 16;
  constexpr int BN = 128;
  constexpr int BK = 32;
  constexpr int BKP = BK + 8;

  threadgroup float smem[32 * BN];
  threadgroup half* Ws = reinterpret_cast<threadgroup half*>(smem);
  threadgroup half* As = Ws + BN * BKP;
  threadgroup float* Cs = smem;
  threadgroup float xsr_t[BM];

  const uint4 tt = reinterpret_cast<const device uint4*>(tiles)[tgid.y];
  const int len = int(tt.z);
  if (len == 0) {
    return;
  }
  const int ex = int(tt.x);
  const int start = int(tt.y);
  const bool sh = (p.HAS_SH != 0) && (ex == p.NE);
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
  const int tn = 32 * int(sgid);
  const int ar = int(lid) / 8;
  const int ac = (int(lid) % 8) * 4;
  const int prow = start + min(ar, len - 1);
  const int xrow = (DN != 0) ? prow : (int(order[prow]) / TOPK1);
  const device half* xg = x + size_t(xrow) * size_t(K) + size_t(ac);

  const int W4_routed = trellis_w4_of(kTrellisCode);
  const device uint4* wb = sh
      ? reinterpret_cast<const device uint4*>(wsh)
      : (reinterpret_cast<const device uint4*>(w) +
         size_t(ex) * (size_t(N / 16) * size_t(K / 16) * size_t(W4_routed)));
  const device float* rsp = sh ? rssh : (rs + size_t(ex) * size_t(N));
  const device uint* osp = sh ? ossh : (os + size_t(ex) * size_t(N / 32));

  simdgroup_float8x8 Cf[2][4];
#pragma clang loop unroll(full)
  for (int i = 0; i < 2; ++i) {
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      Cf[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const int active_code = sh ? kTrellisSharedCode : kTrellisCode;
  switch (active_code) {
    case 0: trellis_moe_gemm_simd_loop<0>(wb, xg, Ws, As, Cf, K, REM, R, dtr, dtc, dg, dh, tn, ar, ac); break;
    case 1: trellis_moe_gemm_simd_loop<1>(wb, xg, Ws, As, Cf, K, REM, R, dtr, dtc, dg, dh, tn, ar, ac); break;
    case 2: trellis_moe_gemm_simd_loop<2>(wb, xg, Ws, As, Cf, K, REM, R, dtr, dtc, dg, dh, tn, ar, ac); break;
    case 3: trellis_moe_gemm_simd_loop<3>(wb, xg, Ws, As, Cf, K, REM, R, dtr, dtc, dg, dh, tn, ar, ac); break;
    case 4: trellis_moe_gemm_simd_loop<4>(wb, xg, Ws, As, Cf, K, REM, R, dtr, dtc, dg, dh, tn, ar, ac); break;
    case 5: trellis_moe_gemm_simd_loop<5>(wb, xg, Ws, As, Cf, K, REM, R, dtr, dtc, dg, dh, tn, ar, ac); break;
    default: trellis_moe_gemm_simd_loop<6>(wb, xg, Ws, As, Cf, K, REM, R, dtr, dtc, dg, dh, tn, ar, ac); break;
  }

  const float cen = sh ? p.centre_sh : p.centre;
  if (int(lid) < BM) {
    const int pr = start + min(int(lid), len - 1);
    float t = 0.0f;
    const device float* xp =
        xsum + size_t((DN != 0) ? pr : (int(order[pr]) / TOPK1)) * size_t(K / XG);
    for (int bb = 0; bb < K / XG; ++bb) {
      t += xp[bb];
    }
    xsr_t[lid] = t * cen;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (int i = 0; i < 2; ++i) {
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      simdgroup_store(Cf[i][j], Cs + (i * 8) * BN + tn + j * 8, BN);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sb = (osp[(y_col >> 5) + (int(slid) >> 3)] >> uint((4 * int(slid)) & 31)) & 15u;
  for (int rr = 0; rr < BM / 4; ++rr) {
    const int row = int(sgid) * (BM / 4) + rr;
    const float4 v = *reinterpret_cast<threadgroup float4*>(Cs + row * BN + 4 * int(slid));
    const float xr = xsr_t[row];
    float z[4] = {
        (v.x - xr) * rsp[y_col + 4 * int(slid) + 0],
        (v.y - xr) * rsp[y_col + 4 * int(slid) + 1],
        (v.z - xr) * rsp[y_col + 4 * int(slid) + 2],
        (v.w - xr) * rsp[y_col + 4 * int(slid) + 3],
    };
    trellis_fwht128_simd(z, slid);
    if (row >= len) {
      continue;
    }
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
    o[0] = trellis_f2bf(z[0]) | (trellis_f2bf(z[1]) << 16);
    o[1] = trellis_f2bf(z[2]) | (trellis_f2bf(z[3]) << 16);
  }
}

kernel void rumlx_trellis_moe_combine(
    const device uchar* res_raw [[buffer(0)]],
    const device bfloat* c [[buffer(1)]],
    const device uint* inv [[buffer(2)]],
    device uchar* y_raw [[buffer(3)]],
    constant RumlxTrellisMoeCombineParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  const size_t total4 = (size_t(p.M) * size_t(p.N)) / 4u;
  if (size_t(gid) >= total4) {
    return;
  }
  const size_t i = size_t(gid) * 4u;
  const size_t t = i / size_t(p.N);
  const size_t j = i % size_t(p.N);
  float4 a = float4(0.0f);
  if (p.HAS_RES != 0) {
    if (kTrellisOutDtype == 0) {
      const device bfloat* r = reinterpret_cast<const device bfloat*>(res_raw);
      a = float4(float(r[i]), float(r[i + 1]), float(r[i + 2]), float(r[i + 3]));
    } else if (kTrellisOutDtype == 1) {
      const device half* r = reinterpret_cast<const device half*>(res_raw);
      a = float4(float(r[i]), float(r[i + 1]), float(r[i + 2]), float(r[i + 3]));
    } else {
      const device float* r = reinterpret_cast<const device float*>(res_raw);
      a = float4(r[i], r[i + 1], r[i + 2], r[i + 3]);
    }
  }
  for (int k = 0; k < p.TOPK1; ++k) {
    a += float4(*reinterpret_cast<const device bfloat4*>(
        c + size_t(inv[t * size_t(p.TOPK1) + size_t(k)]) * size_t(p.N) + j));
  }
  if (kTrellisOutDtype == 0) {
    device bfloat* y = reinterpret_cast<device bfloat*>(y_raw);
    y[i + 0] = bfloat(a.x);
    y[i + 1] = bfloat(a.y);
    y[i + 2] = bfloat(a.z);
    y[i + 3] = bfloat(a.w);
  } else if (kTrellisOutDtype == 1) {
    device half* y = reinterpret_cast<device half*>(y_raw);
    y[i + 0] = half(a.x);
    y[i + 1] = half(a.y);
    y[i + 2] = half(a.z);
    y[i + 3] = half(a.w);
  } else {
    device float* y = reinterpret_cast<device float*>(y_raw);
    y[i + 0] = a.x;
    y[i + 1] = a.y;
    y[i + 2] = a.z;
    y[i + 3] = a.w;
  }
}
