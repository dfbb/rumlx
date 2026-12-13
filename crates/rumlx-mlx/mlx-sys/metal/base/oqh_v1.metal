// Baseline Metal 3.2 oQh v1 kernels compiled offline into `rumlx_mlx_base.metallib`
// with `-std=metal3.2 -mmacosx-version-min=15.0` (universal Apple Silicon M1-M6).
//
// Ported from `3rd/omlx/omlx/custom_kernels/oqh/csrc/oqh.metal` with explicit
// `GatedNormAct` specialization (`0 = SiLU` for Qwen3.5, `1 = Sigmoid` for Qwen4)
// so Qwen4 Sigmoid gating and Qwen3.5 SiLU gating can never cross-wire.
//
// Contains:
//   1. `rumlx_oqh_qmv_{fp16,bf16}`         : Row-scale QMV (`bits in {2,3,4,5,6,8}`, `R in {1,4,8}`, optional pair)
//   2. `rumlx_oqh_gather_qmv_{fp16,bf16}`  : Routed-expert gather QMV (`shared_x in {0,1}`, optional pair)
//   3. `rumlx_oqh_act_{fp16,bf16}`         : Producer SwiGLU (`m0`), clamped SwiGLU (`m2`), pure rotate (`m3`), split/pair
//   4. `rumlx_oqh_gnorm_{fp16,bf16,f32_fp16,f32_bf16}` : Per-head 128 gated RMSNorm (SiLU or Sigmoid) + block FWHT
//   5. `rumlx_oqh_norm_{fp16,bf16}`        : Row RMSNorm + 256-wide block FWHT (`D % 256 == 0 && D <= 8192`)

#pragma clang fp reassociate(off)
#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

constant int kOqhBits [[function_constant(0)]];
constant bool kOqhGather [[function_constant(1)]];
constant bool kOqhSharedX [[function_constant(2)]];
constant bool kOqhPair [[function_constant(3)]];
constant int kOqhR [[function_constant(4)]];
constant int kOqhBlk [[function_constant(5)]];
constant int kOqhMode [[function_constant(6)]];
constant bool kOqhSplit [[function_constant(7)]];
constant int kOqhGnormAct [[function_constant(8)]];

struct RumlxOqhQmvParams {
  int in_vec_size;
  int out_vec_size;
  int n_rows;
  int _pad;
};

struct RumlxOqhActParams {
  int L;
  float lim;
};

struct RumlxOqhNormParams {
  int D;
  float eps;
};

// ============================================================================
// 1. MLX Affine Bit Unpacking & Dot Product for bits in {2, 3, 4, 5, 6, 8}
// ============================================================================

template <int BITS>
inline float oqh_qdot(const device uint8_t* wl, const thread float* x) {
  float acc = 0.0f;
  if (BITS == 2) {
    // 1 pack of 4 bytes = 16 values
    const uint p = *reinterpret_cast<const device uint32_t*>(wl);
#pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i) {
      acc = fma(float((p >> (2 * i)) & 3u), x[i], acc);
    }
  } else if (BITS == 3) {
    // 2 packs of 3 bytes = 16 values
#pragma clang loop unroll(full)
    for (int pk = 0; pk < 2; ++pk) {
      const uint b0 = wl[pk * 3 + 0];
      const uint b1 = wl[pk * 3 + 1];
      const uint b2 = wl[pk * 3 + 2];
      const int o = pk * 8;
      acc = fma(float(b0 & 7u), x[o + 0], acc);
      acc = fma(float((b0 >> 3) & 7u), x[o + 1], acc);
      acc = fma(float(((b0 >> 6) | (b1 << 2)) & 7u), x[o + 2], acc);
      acc = fma(float((b1 >> 1) & 7u), x[o + 3], acc);
      acc = fma(float((b1 >> 4) & 7u), x[o + 4], acc);
      acc = fma(float(((b1 >> 7) | (b2 << 1)) & 7u), x[o + 5], acc);
      acc = fma(float((b2 >> 2) & 7u), x[o + 6], acc);
      acc = fma(float((b2 >> 5) & 7u), x[o + 7], acc);
    }
  } else if (BITS == 4) {
    // 2 packs of 4 bytes = 16 values
    const device uint32_t* wp = reinterpret_cast<const device uint32_t*>(wl);
    const uint p0 = wp[0];
    const uint p1 = wp[1];
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      acc = fma(float((p0 >> (4 * i)) & 0xFu), x[i], acc);
      acc = fma(float((p1 >> (4 * i)) & 0xFu), x[8 + i], acc);
    }
  } else if (BITS == 5) {
    // 2 packs of 5 bytes = 16 values
#pragma clang loop unroll(full)
    for (int pk = 0; pk < 2; ++pk) {
      const uint b0 = wl[pk * 5 + 0];
      const uint b1 = wl[pk * 5 + 1];
      const uint b2 = wl[pk * 5 + 2];
      const uint b3 = wl[pk * 5 + 3];
      const uint b4 = wl[pk * 5 + 4];
      const int o = pk * 8;
      acc = fma(float(b0 & 0x1Fu), x[o + 0], acc);
      acc = fma(float(((b0 >> 5) | (b1 << 3)) & 0x1Fu), x[o + 1], acc);
      acc = fma(float((b1 >> 2) & 0x1Fu), x[o + 2], acc);
      acc = fma(float(((b1 >> 7) | (b2 << 1)) & 0x1Fu), x[o + 3], acc);
      acc = fma(float(((b2 >> 4) | (b3 << 4)) & 0x1Fu), x[o + 4], acc);
      acc = fma(float((b3 >> 1) & 0x1Fu), x[o + 5], acc);
      acc = fma(float(((b3 >> 6) | (b4 << 2)) & 0x1Fu), x[o + 6], acc);
      acc = fma(float((b4 >> 3) & 0x1Fu), x[o + 7], acc);
    }
  } else if (BITS == 6) {
    // 2 packs of 3 bytes = 8 values
#pragma clang loop unroll(full)
    for (int pk = 0; pk < 2; ++pk) {
      const uint b0 = wl[pk * 3 + 0];
      const uint b1 = wl[pk * 3 + 1];
      const uint b2 = wl[pk * 3 + 2];
      const int o = pk * 4;
      acc = fma(float(b0 & 0x3Fu), x[o + 0], acc);
      acc = fma(float(((b0 >> 6) | (b1 << 2)) & 0x3Fu), x[o + 1], acc);
      acc = fma(float(((b1 >> 4) | (b2 << 4)) & 0x3Fu), x[o + 2], acc);
      acc = fma(float((b2 >> 2) & 0x3Fu), x[o + 3], acc);
    }
  } else {
    // BITS == 8: 2 packs of 4 bytes = 8 values
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      acc = fma(float(wl[i]), x[i], acc);
    }
  }
  return acc;
}

template <int BITS>
inline constexpr int oqh_pack_factor() {
  return (BITS == 2) ? 16 : (BITS == 3 || BITS == 4 || BITS == 5) ? 8 : 4;
}

template <int BITS>
inline constexpr int oqh_bytes_per_pack() {
  return (BITS == 3 || BITS == 6) ? 3 : (BITS == 5) ? 5 : 4;
}

template <int BITS>
inline constexpr int oqh_packs_per_thread() {
  return (BITS <= 2) ? 1 : 2;
}

template <typename T, int BITS, int R_MAX>
inline void oqh_qmv_core(
    const device uint32_t* w,
    const device T* rscale,
    const device uint32_t* w_b,
    const device T* rscale_b,
    const device T* x,
    device T* y,
    const device uint32_t* indices,
    constant RumlxOqhQmvParams& p,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int packs_per_thread = oqh_packs_per_thread<BITS>();
  constexpr int pack_factor = oqh_pack_factor<BITS>();
  constexpr int bytes_per_pack = oqh_bytes_per_pack<BITS>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * 32;
  constexpr int results_per_simdgroup = 4;
  constexpr float center = 0.5f * float((1 << BITS) - 1);

  const int in_vec_size = p.in_vec_size;
  const int out_vec_size = p.out_vec_size;
  const int n_rows = p.n_rows;
  const size_t in_vec_size_w = size_t(in_vec_size) * size_t(bytes_per_pack) / size_t(pack_factor);

  const int out_row = int(tid.y) * 8 + int(simd_gid) * results_per_simdgroup;
  const int y_cols = kOqhPair ? (2 * out_vec_size) : out_vec_size;
  int w_row = out_row;
  if (kOqhPair && out_row >= out_vec_size) {
    w = w_b;
    rscale = rscale_b;
    w_row -= out_vec_size;
  }
  if (w_row >= out_vec_size) {
    return;
  }

  const device uint8_t* ws = reinterpret_cast<const device uint8_t*>(w);
  int xrow = int(tid.x) * R_MAX;
  int yrow = int(tid.x) * R_MAX;
  if (kOqhGather) {
    const size_t e = size_t(indices[tid.z]);
    ws += e * size_t(out_vec_size) * in_vec_size_w;
    rscale += e * size_t(out_vec_size);
    xrow = kOqhSharedX ? 0 : int(tid.z);
    yrow = int(tid.z);
  }

  const int nr = kOqhGather ? 1 : min(R_MAX, n_rows - xrow);
  if (nr <= 0) {
    return;
  }

  ws += size_t(w_row) * in_vec_size_w + size_t(simd_lid) * size_t(packs_per_thread * bytes_per_pack);
  x += size_t(xrow) * size_t(in_vec_size) + size_t(simd_lid) * size_t(values_per_thread);
  y += size_t(yrow) * size_t(y_cols) + size_t(out_row);

  thread float x_thread[values_per_thread];
  thread float result[R_MAX][results_per_simdgroup];
  thread float xsum[R_MAX];
#pragma clang loop unroll(full)
  for (int r = 0; r < R_MAX; ++r) {
    xsum[r] = 0.0f;
#pragma clang loop unroll(full)
    for (int row = 0; row < results_per_simdgroup; ++row) {
      result[r][row] = 0.0f;
    }
  }

  const int aligned_end = (in_vec_size / block_size) * block_size;
  for (int k = 0; k < aligned_end; k += block_size) {
    for (int r = 0; r < R_MAX && r < nr; ++r) {
      const device T* xr = x + size_t(r) * size_t(in_vec_size);
      float s = 0.0f;
#pragma clang loop unroll(full)
      for (int i = 0; i < values_per_thread; ++i) {
        const float xv = float(xr[i]);
        x_thread[i] = xv;
        s += xv;
      }
      xsum[r] += s;
#pragma clang loop unroll(full)
      for (int row = 0; row < results_per_simdgroup; ++row) {
        if (w_row + row < out_vec_size) {
          result[r][row] += oqh_qdot<BITS>(ws + size_t(row) * in_vec_size_w, x_thread);
        }
      }
    }
    ws += size_t(block_size) * size_t(bytes_per_pack) / size_t(pack_factor);
    x += block_size;
  }

  if (aligned_end < in_vec_size &&
      aligned_end + int(simd_lid) * values_per_thread < in_vec_size) {
    for (int r = 0; r < R_MAX && r < nr; ++r) {
      const device T* xr = x + size_t(r) * size_t(in_vec_size);
      float s = 0.0f;
#pragma clang loop unroll(full)
      for (int i = 0; i < values_per_thread; ++i) {
        const float xv = float(xr[i]);
        x_thread[i] = xv;
        s += xv;
      }
      xsum[r] += s;
#pragma clang loop unroll(full)
      for (int row = 0; row < results_per_simdgroup; ++row) {
        if (w_row + row < out_vec_size) {
          result[r][row] += oqh_qdot<BITS>(ws + size_t(row) * in_vec_size_w, x_thread);
        }
      }
    }
  }

  for (int r = 0; r < R_MAX && r < nr; ++r) {
#pragma clang loop unroll(full)
    for (int row = 0; row < results_per_simdgroup; ++row) {
      const float v = simd_sum(result[r][row] - center * xsum[r]);
      if (simd_lid == 0u && w_row + row < out_vec_size) {
        y[size_t(r) * size_t(y_cols) + size_t(row)] = static_cast<T>(v * float(rscale[w_row + row]));
      }
    }
  }
}

template <typename T>
inline void oqh_qmv_dispatch(
    const device uint32_t* w,
    const device T* rscale,
    const device uint32_t* w_b,
    const device T* rscale_b,
    const device T* x,
    device T* y,
    const device uint32_t* indices,
    constant RumlxOqhQmvParams& p,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
#define DISPATCH_BITS(R_VAL)                                                                       \
  switch (kOqhBits) {                                                                              \
    case 2: oqh_qmv_core<T, 2, R_VAL>(w, rscale, w_b, rscale_b, x, y, indices, p, tid, simd_gid, simd_lid); break; \
    case 3: oqh_qmv_core<T, 3, R_VAL>(w, rscale, w_b, rscale_b, x, y, indices, p, tid, simd_gid, simd_lid); break; \
    case 4: oqh_qmv_core<T, 4, R_VAL>(w, rscale, w_b, rscale_b, x, y, indices, p, tid, simd_gid, simd_lid); break; \
    case 5: oqh_qmv_core<T, 5, R_VAL>(w, rscale, w_b, rscale_b, x, y, indices, p, tid, simd_gid, simd_lid); break; \
    case 6: oqh_qmv_core<T, 6, R_VAL>(w, rscale, w_b, rscale_b, x, y, indices, p, tid, simd_gid, simd_lid); break; \
    default: oqh_qmv_core<T, 8, R_VAL>(w, rscale, w_b, rscale_b, x, y, indices, p, tid, simd_gid, simd_lid); break; \
  }
  if (kOqhGather || kOqhR == 1) {
    DISPATCH_BITS(1)
  } else if (kOqhR == 4) {
    DISPATCH_BITS(4)
  } else {
    DISPATCH_BITS(8)
  }
#undef DISPATCH_BITS
}

#define DEFINE_OQH_QMV_KERNELS(SFX, T)                                        \
  kernel void rumlx_oqh_qmv_##SFX(                                            \
      const device uint32_t* w [[buffer(0)]],                                 \
      const device T* rscale [[buffer(1)]],                                   \
      const device T* x [[buffer(2)]],                                        \
      device T* y [[buffer(3)]],                                              \
      const device uint32_t* w_b [[buffer(4)]],                               \
      const device T* rscale_b [[buffer(5)]],                                 \
      const device uint32_t* indices [[buffer(6)]],                           \
      constant RumlxOqhQmvParams& p [[buffer(7)]],                            \
      uint3 tid [[threadgroup_position_in_grid]],                             \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]]) {                          \
    oqh_qmv_dispatch<T>(w, rscale, w_b, rscale_b, x, y, indices, p, tid, simd_gid, simd_lid); \
  }

DEFINE_OQH_QMV_KERNELS(fp16, half)
DEFINE_OQH_QMV_KERNELS(bf16, bfloat)
#undef DEFINE_OQH_QMV_KERNELS

// ============================================================================
// 2. Block Producer FWHT Helpers (128 or 256)
// ============================================================================

inline void oqh_bfly4(thread float* v) {
  const float a0 = v[0] + v[1];
  const float a1 = v[0] - v[1];
  const float a2 = v[2] + v[3];
  const float a3 = v[2] - v[3];
  v[0] = a0 + a2;
  v[1] = a1 + a3;
  v[2] = a0 - a2;
  v[3] = a1 - a3;
}

template <int BLK>
inline void oqh_fwht4(thread float* v, threadgroup float* sh, uint tid, uint lane) {
  oqh_bfly4(v);
  for (ushort s = 1; s < 32 && int(s) * 4 < BLK; s <<= 1) {
    const bool up = (lane & s) != 0u;
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const float p = simd_shuffle_xor(v[j], s);
      v[j] = up ? (p - v[j]) : (v[j] + p);
    }
  }
  if (BLK == 256) {
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      sh[tid * 4u + uint(j)] = v[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const uint e = tid * 4u + uint(j);
      const float p = sh[e ^ 128u];
      v[j] = (e & 128u) ? (p - v[j]) : (v[j] + p);
    }
  }
}

// ============================================================================
// 3. oqh_act: SwiGLU (m0), Clamped SwiGLU (m2), Pure Rotation (m3), Split/Pair
// ============================================================================

template <typename T>
inline void oqh_act_impl(
    const device T* a,
    const device T* b,
    const device T* sg,
    device T* out,
    constant RumlxOqhActParams& p,
    uint tid,
    uint tg,
    uint lane,
    threadgroup float* sh) {
  const int blk = kOqhBlk;
  const int L = p.L;
  const float lim = p.lim;
  const int blocks_per_row = L / blk;
  const size_t base = size_t(tg) * size_t(blk) + size_t(tid) * 4u;
  const int col = (int(tg) % blocks_per_row) * blk + int(tid) * 4;
  const size_t abase = kOqhSplit
      ? size_t(int(tg) / blocks_per_row) * size_t(2 * L) + size_t(col)
      : base;
  const size_t bbase = kOqhSplit ? (abase + size_t(L)) : base;

  float v[4];
#pragma clang loop unroll(full)
  for (int j = 0; j < 4; ++j) {
    const float av = float(a[abase + size_t(j)]);
    float f;
    if (kOqhMode == 0) {
      f = (av / (1.0f + metal::exp(-av))) * float(b[bbase + size_t(j)]);
    } else if (kOqhMode == 2) {
      const float g = metal::min(av, lim);
      f = (g / (1.0f + metal::exp(-g))) * metal::clamp(float(b[bbase + size_t(j)]), -lim, lim);
    } else {
      f = av;
    }
    v[j] = f * float(sg[col + j]);
  }
  if (blk == 256) {
    oqh_fwht4<256>(v, sh, tid, lane);
  } else {
    oqh_fwht4<128>(v, sh, tid, lane);
  }
  const float scale = metal::precise::rsqrt(float(blk));
#pragma clang loop unroll(full)
  for (int j = 0; j < 4; ++j) {
    out[base + size_t(j)] = static_cast<T>(v[j] * scale);
  }
}

#define DEFINE_OQH_ACT_KERNEL(SFX, T)                                         \
  kernel void rumlx_oqh_act_##SFX(                                            \
      const device T* a [[buffer(0)]],                                        \
      const device T* b [[buffer(1)]],                                        \
      const device T* sg [[buffer(2)]],                                       \
      device T* out [[buffer(3)]],                                            \
      constant RumlxOqhActParams& p [[buffer(4)]],                            \
      uint tid [[thread_position_in_threadgroup]],                            \
      uint tg [[threadgroup_position_in_grid]],                               \
      uint lane [[thread_index_in_simdgroup]]) {                              \
    threadgroup float sh[256];                                                \
    oqh_act_impl<T>(a, b, sg, out, p, tid, tg, lane, sh);                     \
  }

DEFINE_OQH_ACT_KERNEL(fp16, half)
DEFINE_OQH_ACT_KERNEL(bf16, bfloat)
#undef DEFINE_OQH_ACT_KERNEL

// ============================================================================
// 4. oqh_gnorm: Per-head (128) Gated RMSNorm + Block FWHT
//    Explicitly distinguishes:
//      kOqhGnormAct == 0 -> Qwen3.5 SiLU gating:    n * (z / (1 + exp(-z)))
//      kOqhGnormAct == 1 -> Qwen4   Sigmoid gating: n * (1 / (1 + exp(-z)))
// ============================================================================

template <typename Tin, typename T>
inline void oqh_gnorm_impl(
    const device Tin* x,
    const device T* z,
    const device T* w,
    const device T* sg,
    device T* out,
    device T* plain,
    constant RumlxOqhNormParams& p,
    uint tid,
    uint tg,
    uint lane,
    threadgroup float* sh) {
  const int blk = kOqhBlk;
  const int L = p.D;
  const float eps = p.eps;
  const size_t base = size_t(tg) * size_t(blk) + size_t(tid) * 4u;
  const int col = (int(tg) % (L / blk)) * blk + int(tid) * 4;

  float v[4];
  float ss = 0.0f;
#pragma clang loop unroll(full)
  for (int j = 0; j < 4; ++j) {
    v[j] = float(x[base + size_t(j)]);
    ss += v[j] * v[j];
  }
  ss = simd_sum(ss);
  const float inv = metal::precise::rsqrt(ss / 128.0f + eps);
#pragma clang loop unroll(full)
  for (int j = 0; j < 4; ++j) {
    const float zv = float(z[base + size_t(j)]);
    const float n = float(static_cast<Tin>(v[j] * inv * float(w[(col + j) % 128])));
    const float gate_val = (kOqhGnormAct == 1)
        ? (1.0f / (1.0f + metal::exp(-zv)))
        : (zv / (1.0f + metal::exp(-zv)));
    const float g = n * gate_val;
    plain[base + size_t(j)] = static_cast<T>(g);
    v[j] = g * float(sg[col + j]);
  }
  if (blk == 256) {
    oqh_fwht4<256>(v, sh, tid, lane);
  } else {
    oqh_fwht4<128>(v, sh, tid, lane);
  }
  const float scale = metal::precise::rsqrt(float(blk));
#pragma clang loop unroll(full)
  for (int j = 0; j < 4; ++j) {
    out[base + size_t(j)] = static_cast<T>(v[j] * scale);
  }
}

#define DEFINE_OQH_GNORM_KERNEL(SFX, TIN, T)                                  \
  kernel void rumlx_oqh_gnorm_##SFX(                                          \
      const device TIN* x [[buffer(0)]],                                      \
      const device T* z [[buffer(1)]],                                        \
      const device T* w [[buffer(2)]],                                        \
      const device T* sg [[buffer(3)]],                                       \
      device T* out [[buffer(4)]],                                            \
      device T* plain [[buffer(5)]],                                          \
      constant RumlxOqhNormParams& p [[buffer(6)]],                           \
      uint tid [[thread_position_in_threadgroup]],                            \
      uint tg [[threadgroup_position_in_grid]],                               \
      uint lane [[thread_index_in_simdgroup]]) {                              \
    threadgroup float sh[256];                                                \
    oqh_gnorm_impl<TIN, T>(x, z, w, sg, out, plain, p, tid, tg, lane, sh);    \
  }

DEFINE_OQH_GNORM_KERNEL(fp16_fp16, half, half)
DEFINE_OQH_GNORM_KERNEL(bf16_bf16, bfloat, bfloat)
DEFINE_OQH_GNORM_KERNEL(f32_fp16, float, half)
DEFINE_OQH_GNORM_KERNEL(f32_bf16, float, bfloat)
#undef DEFINE_OQH_GNORM_KERNEL

// ============================================================================
// 5. oqh_norm: Row RMSNorm + 256-wide Block FWHT (D % 256 == 0, D <= 8192)
// ============================================================================

inline void oqh_fwht256_simd(thread float* v, uint lane) {
  for (int h = 1; h < 8; h <<= 1) {
    for (int i = 0; i < 8; ++i) {
      if ((i & h) == 0) {
        const float a = v[i];
        const float b = v[i + h];
        v[i] = a + b;
        v[i + h] = a - b;
      }
    }
  }
  for (ushort st = 1; st < 32; st <<= 1) {
    const bool up = (lane & st) != 0u;
    for (int i = 0; i < 8; ++i) {
      const float p = simd_shuffle_xor(v[i], st);
      v[i] = up ? (p - v[i]) : (v[i] + p);
    }
  }
}

inline float oqh_row_sum(float v, threadgroup float* red, uint lane, uint sgid, uint nsg) {
  v = simd_sum(v);
  if (lane == 0u) {
    red[sgid] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = (lane < nsg) ? red[lane] : 0.0f;
  t = simd_sum(t);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}

template <typename T>
inline void oqh_norm_impl(
    const device T* x,
    const device T* w,
    const device T* sg,
    device T* out,
    device T* plain,
    constant RumlxOqhNormParams& p,
    uint tid,
    uint row,
    uint lane,
    uint sgid,
    uint nsg,
    threadgroup float* red) {
  const int D = p.D;
  const float eps = p.eps;
  const size_t base = size_t(row) * size_t(D) + size_t(tid) * 8u;
  float v[8];
  float ss = 0.0f;
#pragma clang loop unroll(full)
  for (int i = 0; i < 8; ++i) {
    v[i] = float(x[base + size_t(i)]);
    ss += v[i] * v[i];
  }
  const float inv = metal::precise::rsqrt(oqh_row_sum(ss, red, lane, sgid, nsg) / float(D) + eps);
#pragma clang loop unroll(full)
  for (int i = 0; i < 8; ++i) {
    const int e = int(tid) * 8 + i;
    const T pv = w[e] * static_cast<T>(v[i] * inv);
    plain[base + size_t(i)] = pv;
    v[i] = float(pv) * float(sg[e]);
  }
  oqh_fwht256_simd(v, lane);
  const float scale = metal::precise::rsqrt(256.0f);
#pragma clang loop unroll(full)
  for (int i = 0; i < 8; ++i) {
    out[base + size_t(i)] = static_cast<T>(v[i] * scale);
  }
}

#define DEFINE_OQH_NORM_KERNEL(SFX, T)                                        \
  kernel void rumlx_oqh_norm_##SFX(                                           \
      const device T* x [[buffer(0)]],                                        \
      const device T* w [[buffer(1)]],                                        \
      const device T* sg [[buffer(2)]],                                       \
      device T* out [[buffer(3)]],                                            \
      device T* plain [[buffer(4)]],                                          \
      constant RumlxOqhNormParams& p [[buffer(5)]],                           \
      uint tid [[thread_position_in_threadgroup]],                            \
      uint row [[threadgroup_position_in_grid]],                              \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint sgid [[simdgroup_index_in_threadgroup]],                           \
      uint nsg [[simdgroups_per_threadgroup]]) {                              \
    threadgroup float red[32];                                                \
    oqh_norm_impl<T>(x, w, sg, out, plain, p, tid, row, lane, sgid, nsg, red); \
  }

DEFINE_OQH_NORM_KERNEL(fp16, half)
DEFINE_OQH_NORM_KERNEL(bf16, bfloat)
#undef DEFINE_OQH_NORM_KERNEL
