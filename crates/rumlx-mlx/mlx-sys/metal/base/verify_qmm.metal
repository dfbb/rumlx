// Baseline Metal 3.2 verify-shape QMM, row-exact QMV, and oQ A8 Stage-A
// kernels compiled offline into `rumlx_mlx_base.metallib` with
// `-std=metal3.2 -mmacosx-version-min=15.0` (compatible with M1–M6).
//
// Contains:
//   1. `rumlx_vk_msg_*`        : 8-simdgroup barrier-free lm_head QMM (N>=16384, M=2..8, 4/5/6/8-bit)
//   2. `rumlx_vk_sg8_*`        : register `128+q` (2..6-bit) & direct uchar->T (8-bit) simdgroup_matrix QMM (M=2..8, 2/3/4/5/6/8-bit)
//   3. `rumlx_vk_swiglu_sg8_*` : fused gate+up+SwiGLU single-launch MLP (2/3/4/5/6/8-bit)
//   4. `rumlx_vk_group_sg8_*`  : 2/3/4-way grouped multi-projection single-launch (mixed 2/3/4/5/6/8-bit)
//   5. `rumlx_row_exact_qmv_*` : bit-exact M=1 qmv_fast/qmv arithmetic (single + 2/3/4-way grouped)
//   6. `rumlx_oq_a8_quantize_*`: single-launch INT8 Stage-A activation quantizer (natural + v8 perm)

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

// ============================================================================
// 1. `msg` kernel — Large-vocab lm_head (N >= 16384, M in 2..=8, 4/5/6/8-bit)
// ============================================================================

template <int BITS>
inline void msg_decode8(
    const device uint8_t* row_u8,
    int pack,
    thread uint (&q)[8]) {
  if (BITS == 4) {
    uint32_t p = reinterpret_cast<const device uint32_t*>(row_u8)[pack];
#pragma clang loop unroll(full)
    for (int ki = 0; ki < 8; ++ki) {
      q[ki] = (p >> (ki * 4)) & 0xFu;
    }
  } else if (BITS == 8) {
    const device uint32_t* wp = reinterpret_cast<const device uint32_t*>(row_u8) + pack * 2;
    uint32_t p0 = wp[0];
    uint32_t p1 = wp[1];
#pragma clang loop unroll(full)
    for (int ki = 0; ki < 4; ++ki) {
      q[ki] = (p0 >> (ki * 8)) & 0xFFu;
      q[ki + 4] = (p1 >> (ki * 8)) & 0xFFu;
    }
  } else if (BITS == 5) {
    const device uint8_t* wb = row_u8 + size_t(pack) * 5;
    uint b0 = wb[0], b1 = wb[1], b2 = wb[2], b3 = wb[3], b4 = wb[4];
    q[0] = b0 & 0x1Fu;
    q[1] = ((b0 >> 5) | (b1 << 3)) & 0x1Fu;
    q[2] = (b1 >> 2) & 0x1Fu;
    q[3] = ((b1 >> 7) | (b2 << 1)) & 0x1Fu;
    q[4] = ((b2 >> 4) | (b3 << 4)) & 0x1Fu;
    q[5] = (b3 >> 1) & 0x1Fu;
    q[6] = ((b3 >> 6) | (b4 << 2)) & 0x1Fu;
    q[7] = (b4 >> 3) & 0x1Fu;
  } else if (BITS == 6) {
    const device uint8_t* wb = row_u8 + size_t(pack) * 6;
    uint b0 = wb[0], b1 = wb[1], b2 = wb[2];
    uint b3 = wb[3], b4 = wb[4], b5 = wb[5];
    q[0] = b0 & 0x3Fu;
    q[1] = ((b0 >> 6) | (b1 << 2)) & 0x3Fu;
    q[2] = ((b1 >> 4) | (b2 << 4)) & 0x3Fu;
    q[3] = (b2 >> 2) & 0x3Fu;
    q[4] = b3 & 0x3Fu;
    q[5] = ((b3 >> 6) | (b4 << 2)) & 0x3Fu;
    q[6] = ((b4 >> 4) | (b5 << 4)) & 0x3Fu;
    q[7] = (b5 >> 2) & 0x3Fu;
  }
}

template <typename T, int BITS, int M_MAX>
kernel void rumlx_vk_msg_impl(
    const device T* x [[buffer(0)]],
    const device uint32_t* w_q [[buffer(1)]],
    const device T* scales [[buffer(2)]],
    const device T* biases [[buffer(3)]],
    device T* y [[buffer(4)]],
    constant int& M [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& K [[buffer(7)]],
    constant int& gs_shift [[buffer(8)]],
    uint tg_n [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NSG = 8;
  const int n0 = (int(tg_n) * NSG + int(sg)) * 4;
  if (n0 >= N) {
    return;
  }
  const int valid_n = min(4, N - n0);
  const int k_by_p = K >> 3;
  const int k_by_gs = K >> gs_shift;
  const size_t row_bytes = (size_t(K) * size_t(BITS)) >> 3;
  const device uint8_t* w_u8 = reinterpret_cast<const device uint8_t*>(w_q);

  const device uint8_t* wr[4];
  const device T* sr[4];
  const device T* br[4];
#pragma clang loop unroll(full)
  for (int j = 0; j < 4; ++j) {
    size_t col = size_t(min(n0 + j, N - 1));
    wr[j] = w_u8 + col * row_bytes;
    sr[j] = scales + col * size_t(k_by_gs);
    br[j] = biases + col * size_t(k_by_gs);
  }

  float acc[4 * M_MAX];
#pragma clang loop unroll(full)
  for (int i = 0; i < 4 * M_MAX; ++i) {
    acc[i] = 0.0f;
  }

  using Vec8 = vec<T, 8>;
  const device Vec8* xv = reinterpret_cast<const device Vec8*>(x);

  for (int pack = int(lane); pack < k_by_p; pack += 32) {
    const int k_base = pack << 3;
    const int gi = k_base >> gs_shift;

    Vec8 v[M_MAX];
#pragma clang loop unroll(full)
    for (int r = 0; r < M_MAX; ++r) {
      int rr = min(r, M - 1);
      v[r] = xv[size_t(rr) * size_t(k_by_p) + size_t(pack)];
    }

#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      uint q[8];
      msg_decode8<BITS>(wr[j], pack, q);
      float sj = float(sr[j][gi]);
      float bj = float(br[j][gi]);
#pragma clang loop unroll(full)
      for (int ki = 0; ki < 8; ++ki) {
        float wj = float(q[ki]) * sj + bj;
#pragma clang loop unroll(full)
        for (int r = 0; r < M_MAX; ++r) {
          acc[j * M_MAX + r] += float(v[r][ki]) * wj;
        }
      }
    }
  }

#pragma clang loop unroll(full)
  for (int i = 0; i < 4 * M_MAX; ++i) {
    acc[i] = simd_sum(acc[i]);
  }

  if (lane == 0) {
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      if (j < valid_n) {
#pragma clang loop unroll(full)
        for (int r = 0; r < M_MAX; ++r) {
          if (r < M) {
            y[size_t(r) * size_t(N) + size_t(n0 + j)] = static_cast<T>(acc[j * M_MAX + r]);
          }
        }
      }
    }
  }
}

#define INSTANTIATE_MSG(TNAME, T, BITS, M_MAX)                                 \
  template [[host_name("rumlx_vk_msg_" #TNAME "_q" #BITS "_m" #M_MAX)]]        \
  kernel void rumlx_vk_msg_impl<T, BITS, M_MAX>(                               \
      const device T*, const device uint32_t*, const device T*,                \
      const device T*, device T*, constant int&, constant int&, constant int&, \
      constant int&, uint, uint, uint)

#define INSTANTIATE_MSG_BITS(TNAME, T, BITS) \
  INSTANTIATE_MSG(TNAME, T, BITS, 4);        \
  INSTANTIATE_MSG(TNAME, T, BITS, 8)

#define INSTANTIATE_MSG_TYPE(TNAME, T) \
  INSTANTIATE_MSG_BITS(TNAME, T, 4);   \
  INSTANTIATE_MSG_BITS(TNAME, T, 5);   \
  INSTANTIATE_MSG_BITS(TNAME, T, 6);   \
  INSTANTIATE_MSG_BITS(TNAME, T, 8)

INSTANTIATE_MSG_TYPE(bf16, bfloat);
INSTANTIATE_MSG_TYPE(fp16, half);

// ============================================================================
// 2. `sg8`, `vk_swiglu_sg8`, `vk_group_sg8` — Register `128+q` simdgroup_matrix
// ============================================================================

template <typename T>
inline uint sg8_encode_128_plus_q(uint pair);

template <>
inline uint sg8_encode_128_plus_q<bfloat>(uint pair) {
  return pair | 0x43004300u;
}

template <>
inline uint sg8_encode_128_plus_q<half>(uint pair) {
  return (pair << 3) | 0x58005800u;
}

template <int BITS>
inline void sg8_load_words(const device uchar* wg, int qd, uint fn, thread uint* wds) {
  if (BITS == 4) {
    wds[0] = reinterpret_cast<const device uint*>(wg + qd * 16)[fn >> 1];
  } else if (BITS == 8) {
    const uint2 v = reinterpret_cast<const device uint2*>(wg + qd * 32)[fn >> 1];
    wds[0] = v.x;
    wds[1] = v.y;
  } else {
    const device uint* wp = reinterpret_cast<const device uint*>(wg + qd * 4 * BITS);
    uint at = (fn >> 1) * uint(BITS);
    ulong v = ulong(wp[at >> 2]);
    if ((at & 3u) * 8u + 8u * uint(BITS) > 32u) {
      v |= ulong(wp[(at >> 2) + 1u]) << 32;
    }
    v >>= (at & 3u) * 8u;
    wds[0] = uint(v);
    wds[1] = uint(v >> (4 * BITS));
  }
}

template <typename T, int BITS>
inline uint sg8_operand_pair(const thread uint* wds, int j) {
  if (BITS == 4) {
    uint pair = (wds[0] >> (4 * j)) & 0x000F000Fu;
    return sg8_encode_128_plus_q<T>(pair);
  } else {
    constexpr uint MASK = (1u << BITS) - 1u;
    uint pair = ((wds[0] >> (BITS * j)) & MASK) | (((wds[1] >> (BITS * j)) & MASK) << 16);
    return sg8_encode_128_plus_q<T>(pair);
  }
}

template <typename T, int BITS>
inline void sg8_fill_a_matrix(
    const thread uint* wds,
    int j,
    thread simdgroup_matrix<T, 8, 8>& a) {
  if (BITS == 8) {
    // Direct exact uchar -> T conversion (bfloat16/half represent all integers
    // 0..=255 bit-exactly; never use the 7-bit-mantissa 0x4300 offset trick).
    const uchar q0 = uchar((wds[0] >> (8 * j)) & 0xFFu);
    const uchar q1 = uchar((wds[1] >> (8 * j)) & 0xFFu);
    a.thread_elements()[0] = static_cast<T>(q0);
    a.thread_elements()[1] = static_cast<T>(q1);
  } else {
    uint pair = sg8_operand_pair<T, BITS>(wds, j);
    a.thread_elements()[0] = as_type<T>(ushort(pair));
    a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
  }
}

inline void sg8_load_words_dyn(const device uchar* wg, int qd, uint fn, int bits, thread uint* wds) {
  if (bits == 4) {
    wds[0] = reinterpret_cast<const device uint*>(wg + qd * 16)[fn >> 1];
    wds[1] = 0u;
  } else if (bits == 8) {
    const uint2 v = reinterpret_cast<const device uint2*>(wg + qd * 32)[fn >> 1];
    wds[0] = v.x;
    wds[1] = v.y;
  } else {
    const device uint* wp = reinterpret_cast<const device uint*>(wg + qd * 4 * bits);
    uint at = (fn >> 1) * uint(bits);
    ulong v = ulong(wp[at >> 2]);
    if ((at & 3u) * 8u + 8u * uint(bits) > 32u) {
      v |= ulong(wp[(at >> 2) + 1u]) << 32;
    }
    v >>= (at & 3u) * 8u;
    wds[0] = uint(v);
    wds[1] = uint(v >> (4 * bits));
  }
}

template <typename T>
inline uint sg8_operand_pair_dyn(const thread uint* wds, int j, int bits) {
  if (bits == 4) {
    uint pair = (wds[0] >> (4 * j)) & 0x000F000Fu;
    return sg8_encode_128_plus_q<T>(pair);
  }
  uint mask = (1u << bits) - 1u;
  uint pair = ((wds[0] >> (bits * j)) & mask) | (((wds[1] >> (bits * j)) & mask) << 16);
  return sg8_encode_128_plus_q<T>(pair);
}

template <typename T>
inline void sg8_fill_a_matrix_dyn(
    const thread uint* wds,
    int j,
    int bits,
    thread simdgroup_matrix<T, 8, 8>& a) {
  if (bits == 8) {
    const uchar q0 = uchar((wds[0] >> (8 * j)) & 0xFFu);
    const uchar q1 = uchar((wds[1] >> (8 * j)) & 0xFFu);
    a.thread_elements()[0] = static_cast<T>(q0);
    a.thread_elements()[1] = static_cast<T>(q1);
  } else {
    uint pair = sg8_operand_pair_dyn<T>(wds, j, bits);
    a.thread_elements()[0] = as_type<T>(ushort(pair));
    a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
  }
}

// Single-projection `sg8` kernel (handles arbitrary K % GS == 0 via strided g loop).
template <typename T, int BITS, int NSG, int CT>
kernel void rumlx_vk_sg8_impl(
    const device T* x [[buffer(0)]],
    const device uint32_t* w_q [[buffer(1)]],
    const device T* scales [[buffer(2)]],
    const device T* biases [[buffer(3)]],
    device T* y [[buffer(4)]],
    constant int& M [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& K [[buffer(7)]],
    constant int& GS [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5;
  const uint lane = tid & 31u;
  const uint qid = lane >> 2;
  const uint fm = (qid & 4u) | ((lane >> 1) & 3u);
  const uint fn = ((qid & 2u) << 1) | ((lane & 1u) << 1);

  const int groups = K / GS;
  const int qd_count = GS >> 5;
  const int wb = (GS * BITS) >> 3;
  const size_t row_bytes = (size_t(K) * size_t(BITS)) >> 3;
  const int nbase = int(tgid.y) * 8 * CT;
  const bool r0 = int(fn) < M;
  const bool r1 = int(fn) + 1 < M;

  const uint kx = (fm >> 1) * 8u + (fm & 1u) * 4u;
  const device T* x0 = x + size_t(min(int(fn), M - 1)) * size_t(K) + kx;
  const device T* x1 = x + size_t(min(int(fn) + 1, M - 1)) * size_t(K) + kx;
  const device uchar* w_u8 = reinterpret_cast<const device uchar*>(w_q);

  float2 out[CT];
#pragma clang loop unroll(full)
  for (int c = 0; c < CT; ++c) {
    out[c] = float2(0.0f);
  }

  for (int g = int(sg); g < groups; g += NSG) {
    simdgroup_matrix<float, 8, 8> acc[CT];
#pragma clang loop unroll(full)
    for (int c = 0; c < CT; ++c) {
      acc[c] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float2 xsum = float2(0.0f);

    for (int qd = 0; qd < qd_count; ++qd) {
      const int kq = g * GS + qd * 32;
      vec<T, 4> va = *reinterpret_cast<const device vec<T, 4>*>(x0 + kq);
      vec<T, 4> vb = *reinterpret_cast<const device vec<T, 4>*>(x1 + kq);
#pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        xsum += float2(float(va[j]), float(vb[j]));
      }
#pragma clang loop unroll(full)
      for (int c = 0; c < CT; ++c) {
        int n = min(nbase + c * 8 + int(fm), N - 1);
        const device uchar* wg = w_u8 + size_t(n) * row_bytes + size_t(g) * size_t(wb);
        uint wds[2];
        sg8_load_words<BITS>(wg, qd, fn, wds);
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          simdgroup_matrix<T, 8, 8> a, b;
          sg8_fill_a_matrix<T, BITS>(wds, j, a);
          b.thread_elements()[0] = va[j];
          b.thread_elements()[1] = vb[j];
          simdgroup_multiply_accumulate(acc[c], a, b, acc[c]);
        }
      }
    }

    xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
    xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
    xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));

#pragma clang loop unroll(full)
    for (int c = 0; c < CT; ++c) {
      size_t n = size_t(min(nbase + c * 8 + int(fm), N - 1));
      float s = float(scales[n * size_t(groups) + size_t(g)]);
      float bias = float(biases[n * size_t(groups) + size_t(g)]);
      float2 a2 = float2(acc[c].thread_elements()[0], acc[c].thread_elements()[1]);
      float bias_eff = (BITS == 8) ? bias : (bias - 128.0f * s);
      out[c] += s * a2 + bias_eff * xsum;
    }
  }

  threadgroup float2 part[NSG * CT * 32];
#pragma clang loop unroll(full)
  for (int c = 0; c < CT; ++c) {
    part[(c * NSG + int(sg)) * 32 + int(lane)] = out[c];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0) {
#pragma clang loop unroll(full)
    for (int c = 0; c < CT; ++c) {
      int n = nbase + c * 8 + int(fm);
      if (n < N) {
        float2 t = float2(0.0f);
#pragma clang loop unroll(full)
        for (int i = 0; i < NSG; ++i) {
          t += part[(c * NSG + i) * 32 + int(lane)];
        }
        if (r0) y[size_t(fn) * size_t(N) + size_t(n)] = static_cast<T>(t.x);
        if (r1) y[size_t(fn + 1) * size_t(N) + size_t(n)] = static_cast<T>(t.y);
      }
    }
  }
}

#define INSTANTIATE_SG8(TNAME, T, BITS, NSG, CT)                               \
  template [[host_name("rumlx_vk_sg8_" #TNAME "_q" #BITS "_nsg" #NSG "_ct" #CT)]] \
  kernel void rumlx_vk_sg8_impl<T, BITS, NSG, CT>(                             \
      const device T*, const device uint32_t*, const device T*,                \
      const device T*, device T*, constant int&, constant int&, constant int&, \
      constant int&, uint3, uint)

#define INSTANTIATE_SG8_BITS(TNAME, T, BITS) \
  INSTANTIATE_SG8(TNAME, T, BITS, 8, 1);     \
  INSTANTIATE_SG8(TNAME, T, BITS, 4, 4)

#define INSTANTIATE_SG8_TYPE(TNAME, T) \
  INSTANTIATE_SG8_BITS(TNAME, T, 2);   \
  INSTANTIATE_SG8_BITS(TNAME, T, 3);   \
  INSTANTIATE_SG8_BITS(TNAME, T, 4);   \
  INSTANTIATE_SG8_BITS(TNAME, T, 5);   \
  INSTANTIATE_SG8_BITS(TNAME, T, 6);   \
  INSTANTIATE_SG8_BITS(TNAME, T, 8)

INSTANTIATE_SG8_TYPE(bf16, bfloat);
INSTANTIATE_SG8_TYPE(fp16, half);

// Fused gate + up + SwiGLU `sg8` kernel (`silu(T(gate)) * T(up)` in 1 launch).
template <typename T, int BITS>
kernel void rumlx_vk_swiglu_sg8_impl(
    const device T* x [[buffer(0)]],
    const device uint32_t* wg_q [[buffer(1)]],
    const device T* sg_scales [[buffer(2)]],
    const device T* bg_biases [[buffer(3)]],
    const device uint32_t* wu_q [[buffer(4)]],
    const device T* su_scales [[buffer(5)]],
    const device T* bu_biases [[buffer(6)]],
    device T* y [[buffer(7)]],
    constant int& M [[buffer(8)]],
    constant int& N [[buffer(9)]],
    constant int& K [[buffer(10)]],
    constant int& GS [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr int NSG = 8;
  const uint sg = tid >> 5;
  const uint lane = tid & 31u;
  const uint qid = lane >> 2;
  const uint fm = (qid & 4u) | ((lane >> 1) & 3u);
  const uint fn = ((qid & 2u) << 1) | ((lane & 1u) << 1);

  const int groups = K / GS;
  const int qd_count = GS >> 5;
  const int wb = (GS * BITS) >> 3;
  const size_t row_bytes = (size_t(K) * size_t(BITS)) >> 3;
  const int n = int(tgid.y) * 8 + int(fm);
  const int n_safe = min(n, N - 1);
  const bool r0 = int(fn) < M;
  const bool r1 = int(fn) + 1 < M;

  const uint kx = (fm >> 1) * 8u + (fm & 1u) * 4u;
  const device T* x0 = x + size_t(min(int(fn), M - 1)) * size_t(K) + kx;
  const device T* x1 = x + size_t(min(int(fn) + 1, M - 1)) * size_t(K) + kx;
  const device uchar* wg_u8 = reinterpret_cast<const device uchar*>(wg_q) + size_t(n_safe) * row_bytes;
  const device uchar* wu_u8 = reinterpret_cast<const device uchar*>(wu_q) + size_t(n_safe) * row_bytes;

  float2 out_g = float2(0.0f);
  float2 out_u = float2(0.0f);

  for (int g = int(sg); g < groups; g += NSG) {
    simdgroup_matrix<float, 8, 8> acc_g = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u = simdgroup_matrix<float, 8, 8>(0.0f);
    float2 xsum = float2(0.0f);

    for (int qd = 0; qd < qd_count; ++qd) {
      const int kq = g * GS + qd * 32;
      vec<T, 4> va = *reinterpret_cast<const device vec<T, 4>*>(x0 + kq);
      vec<T, 4> vb = *reinterpret_cast<const device vec<T, 4>*>(x1 + kq);
#pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        xsum += float2(float(va[j]), float(vb[j]));
      }
      uint wds_g[2], wds_u[2];
      sg8_load_words<BITS>(wg_u8 + size_t(g) * size_t(wb), qd, fn, wds_g);
      sg8_load_words<BITS>(wu_u8 + size_t(g) * size_t(wb), qd, fn, wds_u);
#pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        simdgroup_matrix<T, 8, 8> ag, au, b;
        b.thread_elements()[0] = va[j];
        b.thread_elements()[1] = vb[j];
        sg8_fill_a_matrix<T, BITS>(wds_g, j, ag);
        simdgroup_multiply_accumulate(acc_g, ag, b, acc_g);
        sg8_fill_a_matrix<T, BITS>(wds_u, j, au);
        simdgroup_multiply_accumulate(acc_u, au, b, acc_u);
      }
    }

    xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
    xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
    xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));

    size_t meta_idx = size_t(n_safe) * size_t(groups) + size_t(g);
    float s_g = float(sg_scales[meta_idx]);
    float b_g = float(bg_biases[meta_idx]);
    float2 ag2 = float2(acc_g.thread_elements()[0], acc_g.thread_elements()[1]);
    float bg_eff = (BITS == 8) ? b_g : (b_g - 128.0f * s_g);
    out_g += s_g * ag2 + bg_eff * xsum;

    float s_u = float(su_scales[meta_idx]);
    float b_u = float(bu_biases[meta_idx]);
    float2 au2 = float2(acc_u.thread_elements()[0], acc_u.thread_elements()[1]);
    float bu_eff = (BITS == 8) ? b_u : (b_u - 128.0f * s_u);
    out_u += s_u * au2 + bu_eff * xsum;
  }

  threadgroup float2 part[2 * NSG * 32];
  part[int(sg) * 32 + int(lane)] = out_g;
  part[(NSG + int(sg)) * 32 + int(lane)] = out_u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0 && n < N) {
    float2 tg = float2(0.0f);
    float2 tu = float2(0.0f);
#pragma clang loop unroll(full)
    for (int i = 0; i < NSG; ++i) {
      tg += part[i * 32 + int(lane)];
      tu += part[(NSG + i) * 32 + int(lane)];
    }
    float2 g2 = float2(static_cast<T>(tg.x), static_cast<T>(tg.y));
    float2 u2 = float2(static_cast<T>(tu.x), static_cast<T>(tu.y));
    float2 v = g2 / (1.0f + exp(-g2)) * u2;
    if (r0) y[size_t(fn) * size_t(N) + size_t(n)] = static_cast<T>(v.x);
    if (r1) y[size_t(fn + 1) * size_t(N) + size_t(n)] = static_cast<T>(v.y);
  }
}

#define INSTANTIATE_SWIGLU_SG8(TNAME, T, BITS)                                 \
  template [[host_name("rumlx_vk_swiglu_sg8_" #TNAME "_q" #BITS)]]             \
  kernel void rumlx_vk_swiglu_sg8_impl<T, BITS>(                               \
      const device T*, const device uint32_t*, const device T*,                \
      const device T*, const device uint32_t*, const device T*,                \
      const device T*, device T*, constant int&, constant int&, constant int&, \
      constant int&, uint3, uint)

#define INSTANTIATE_SWIGLU_SG8_TYPE(TNAME, T) \
  INSTANTIATE_SWIGLU_SG8(TNAME, T, 2);        \
  INSTANTIATE_SWIGLU_SG8(TNAME, T, 3);        \
  INSTANTIATE_SWIGLU_SG8(TNAME, T, 4);        \
  INSTANTIATE_SWIGLU_SG8(TNAME, T, 5);        \
  INSTANTIATE_SWIGLU_SG8(TNAME, T, 6);        \
  INSTANTIATE_SWIGLU_SG8(TNAME, T, 8)

INSTANTIATE_SWIGLU_SG8_TYPE(bf16, bfloat);
INSTANTIATE_SWIGLU_SG8_TYPE(fp16, half);

// Grouped multi-projection `vk_group_sg8` (2, 3, or 4 projections in 1 launch,
// supporting mixed bit widths in {2, 3, 4, 5, 6} with shared GS).
struct GroupSg8Params {
  int M;
  int K;
  int GS;
  int count;
  int tile_end[4];
  int n_out[4];
  int bits[4];
};

template <typename T>
inline void vk_group_sg8_run(
    const device T* x,
    const device uchar* wbase,
    const device T* sp,
    const device T* bp,
    device T* yp,
    threadgroup float2* part,
    int n_out,
    int n,
    int wbits,
    int M,
    int K,
    int GS,
    uint tid) {
  constexpr int NSG = 8;
  const uint sg = tid >> 5;
  const uint lane = tid & 31u;
  const uint qid = lane >> 2;
  const uint fm = (qid & 4u) | ((lane >> 1) & 3u);
  const uint fn = ((qid & 2u) << 1) | ((lane & 1u) << 1);

  const int groups = K / GS;
  const int qd_count = GS >> 5;
  const int wb = (GS * wbits) >> 3;
  const size_t row_bytes = (size_t(K) * size_t(wbits)) >> 3;
  const int n_safe = min(n, n_out - 1);
  const bool r0 = int(fn) < M;
  const bool r1 = int(fn) + 1 < M;

  const uint kx = (fm >> 1) * 8u + (fm & 1u) * 4u;
  const device T* x0 = x + size_t(min(int(fn), M - 1)) * size_t(K) + kx;
  const device T* x1 = x + size_t(min(int(fn) + 1, M - 1)) * size_t(K) + kx;

  float2 out = float2(0.0f);
  for (int g = int(sg); g < groups; g += NSG) {
    simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
    float2 xsum = float2(0.0f);
    const device uchar* wg = wbase + size_t(n_safe) * row_bytes + size_t(g) * size_t(wb);
    for (int qd = 0; qd < qd_count; ++qd) {
      const int kq = g * GS + qd * 32;
      uint wds[2];
      sg8_load_words_dyn(wg, qd, fn, wbits, wds);
      vec<T, 4> va = *reinterpret_cast<const device vec<T, 4>*>(x0 + kq);
      vec<T, 4> vb = *reinterpret_cast<const device vec<T, 4>*>(x1 + kq);
#pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        xsum += float2(float(va[j]), float(vb[j]));
        simdgroup_matrix<T, 8, 8> a, b;
        sg8_fill_a_matrix_dyn<T>(wds, j, wbits, a);
        b.thread_elements()[0] = va[j];
        b.thread_elements()[1] = vb[j];
        simdgroup_multiply_accumulate(acc, a, b, acc);
      }
    }
    xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
    xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
    xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));

    float s = float(sp[size_t(n_safe) * size_t(groups) + size_t(g)]);
    float bias = float(bp[size_t(n_safe) * size_t(groups) + size_t(g)]);
    float2 a2 = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
    float bias_eff = (wbits == 8) ? bias : (bias - 128.0f * s);
    out += s * a2 + bias_eff * xsum;
  }

  part[int(sg) * 32 + int(lane)] = out;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0 && n < n_out) {
    float2 t = float2(0.0f);
#pragma clang loop unroll(full)
    for (int i = 0; i < NSG; ++i) {
      t += part[i * 32 + int(lane)];
    }
    if (r0) yp[size_t(fn) * size_t(n_out) + size_t(n)] = static_cast<T>(t.x);
    if (r1) yp[size_t(fn + 1) * size_t(n_out) + size_t(n)] = static_cast<T>(t.y);
  }
}

template <typename T>
kernel void rumlx_vk_group_sg8_4_impl(
    const device T* x [[buffer(0)]],
    const device uint32_t* w0 [[buffer(1)]],
    const device T* s0 [[buffer(2)]],
    const device T* b0 [[buffer(3)]],
    const device uint32_t* w1 [[buffer(4)]],
    const device T* s1 [[buffer(5)]],
    const device T* b1 [[buffer(6)]],
    const device uint32_t* w2 [[buffer(7)]],
    const device T* s2 [[buffer(8)]],
    const device T* b2 [[buffer(9)]],
    const device uint32_t* w3 [[buffer(10)]],
    const device T* s3 [[buffer(11)]],
    const device T* b3 [[buffer(12)]],
    device T* y0 [[buffer(13)]],
    device T* y1 [[buffer(14)]],
    device T* y2 [[buffer(15)]],
    device T* y3 [[buffer(16)]],
    constant GroupSg8Params& p [[buffer(17)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float2 part[8 * 32];
  const uint lane = tid & 31u;
  const uint qid = lane >> 2;
  const uint fm = (qid & 4u) | ((lane >> 1) & 3u);
  const int tile = int(tgid.y);

  const device uchar* wbase;
  const device T* sp;
  const device T* bp;
  device T* yp;
  int n_out, n, wbits;

  if (tile < p.tile_end[0]) {
    wbase = reinterpret_cast<const device uchar*>(w0);
    sp = s0; bp = b0; yp = y0;
    n_out = p.n_out[0]; wbits = p.bits[0];
    n = tile * 8 + int(fm);
  } else if (tile < p.tile_end[1]) {
    wbase = reinterpret_cast<const device uchar*>(w1);
    sp = s1; bp = b1; yp = y1;
    n_out = p.n_out[1]; wbits = p.bits[1];
    n = (tile - p.tile_end[0]) * 8 + int(fm);
  } else if (p.count >= 3 && tile < p.tile_end[2]) {
    wbase = reinterpret_cast<const device uchar*>(w2);
    sp = s2; bp = b2; yp = y2;
    n_out = p.n_out[2]; wbits = p.bits[2];
    n = (tile - p.tile_end[1]) * 8 + int(fm);
  } else if (p.count >= 4 && tile < p.tile_end[3]) {
    wbase = reinterpret_cast<const device uchar*>(w3);
    sp = s3; bp = b3; yp = y3;
    n_out = p.n_out[3]; wbits = p.bits[3];
    n = (tile - p.tile_end[2]) * 8 + int(fm);
  } else {
    return;
  }

  vk_group_sg8_run<T>(x, wbase, sp, bp, yp, part, n_out, n, wbits, p.M, p.K, p.GS, tid);
}

template [[host_name("rumlx_vk_group_sg8_bf16")]]
kernel void rumlx_vk_group_sg8_4_impl<bfloat>(
    const device bfloat*, const device uint32_t*, const device bfloat*, const device bfloat*,
    const device uint32_t*, const device bfloat*, const device bfloat*,
    const device uint32_t*, const device bfloat*, const device bfloat*,
    const device uint32_t*, const device bfloat*, const device bfloat*,
    device bfloat*, device bfloat*, device bfloat*, device bfloat*,
    constant GroupSg8Params&, uint3, uint);

template [[host_name("rumlx_vk_group_sg8_fp16")]]
kernel void rumlx_vk_group_sg8_4_impl<half>(
    const device half*, const device uint32_t*, const device half*, const device half*,
    const device uint32_t*, const device half*, const device half*,
    const device uint32_t*, const device half*, const device half*,
    const device uint32_t*, const device half*, const device half*,
    device half*, device half*, device half*, device half*,
    constant GroupSg8Params&, uint3, uint);

// ============================================================================
// 3. `row_exact_qmv` — Bit-exact M=1 MLX v0.32.5 qmv_fast / qmv arithmetic
//    (single + 2/3/4-way grouped in one Metal launch)
// ============================================================================

template <int BITS>
constexpr int re_pack_factor() {
  return (BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : (32 / BITS));
}

template <int BITS>
constexpr int re_bytes_per_pack() {
  return ((BITS & (BITS - 1)) == 0) ? 4 : (BITS == 5 ? 5 : 3);
}

// Verbatim transcription of MLX v0.32.5 `mlx/backend/metal/kernels/quantized.h`
// `load_vector` / `load_vector_safe` with explicit `float(x[i])` promotion so
// offline Metal 3.2 (`-fno-fast-math`) matches MLX JIT's bit-exact FP32 sum.
template <typename T, int VPT, int BITS>
inline float re_load_vector(const device T* x, thread float* x_thread) {
  float sum = 0.0f;
  if (BITS == 2) {
    for (int i = 0; i < VPT; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  } else if (BITS == 3) {
    for (int i = 0; i < VPT; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  } else if (BITS == 4) {
    for (int i = 0; i < VPT; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  } else if (BITS == 5) {
    for (int i = 0; i < VPT; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  } else if (BITS == 6) {
    for (int i = 0; i < VPT; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  } else if (BITS == 8) {
    for (int i = 0; i < VPT; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }
  return sum;
}

template <typename T, int VPT, int BITS>
inline float re_load_vector_safe(const device T* x, thread float* x_thread, int N) {
  float sum = 0.0f;
  if (BITS == 2) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  } else if (BITS == 3) {
    for (int i = 0; i < N; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  } else if (BITS == 4) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  } else if (BITS == 5) {
    for (int i = 0; i < N; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  } else if (BITS == 6) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  } else if (BITS == 8) {
    for (int i = 0; i < N; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }
  for (int i = N; i < VPT; i++) {
    x_thread[i] = 0.0f;
  }
  return sum;
}

template <int VPT, int BITS>
inline float re_qdot_n(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum,
    int N) {
  float accum = 0.0f;
  if (BITS == 2) {
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  } else if (BITS == 3) {
    for (int i = 0; i < (N / 8); i++) {
      const thread float* xt = x_thread + 8 * i;
      const device uint8_t* wp = w + 3 * i;
      accum += (wp[0] & 0x07) * xt[0];
      accum += (wp[0] & 0x38) * xt[1];
      accum += (wp[0] & 0xc0) * xt[2];
      accum += (wp[1] & 0x01) * (xt[2] * 256.0f);
      accum += (wp[1] & 0x0e) * xt[3];
      accum += (wp[1] & 0x70) * xt[4];
      accum += (wp[1] & 0x80) * xt[5];
      accum += (wp[2] & 0x03) * (xt[5] * 256.0f);
      accum += (wp[2] & 0x1c) * xt[6];
      accum += (wp[2] & 0xe0) * xt[7];
    }
  } else if (BITS == 4) {
    const device uint16_t* ws = reinterpret_cast<const device uint16_t*>(w);
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  } else if (BITS == 5) {
    for (int i = 0; i < (N / 8); i++) {
      const thread float* xt = x_thread + 8 * i;
      const device uint8_t* wp = w + 5 * i;
      accum += (wp[0] & 0x1f) * xt[0];
      accum += (wp[0] & 0xe0) * xt[1];
      accum += (wp[1] & 0x03) * (xt[1] * 256.0f);
      accum += (wp[1] & 0x7c) * xt[2];
      accum += (wp[1] & 0x80) * xt[3];
      accum += (wp[2] & 0x0f) * (xt[3] * 256.0f);
      accum += (wp[2] & 0xf0) * xt[4];
      accum += (wp[3] & 0x01) * (xt[4] * 256.0f);
      accum += (wp[3] & 0x3e) * xt[5];
      accum += (wp[3] & 0xc0) * xt[6];
      accum += (wp[4] & 0x07) * (xt[6] * 256.0f);
      accum += (wp[4] & 0xf8) * xt[7];
    }
  } else if (BITS == 6) {
    for (int i = 0; i < (N / 4); i++) {
      const thread float* xt = x_thread + 4 * i;
      const device uint8_t* wp = w + 3 * i;
      accum += (wp[0] & 0x3f) * xt[0];
      accum += (wp[0] & 0xc0) * xt[1];
      accum += (wp[1] & 0x0f) * (xt[1] * 256.0f);
      accum += (wp[1] & 0xf0) * xt[2];
      accum += (wp[2] & 0x03) * (xt[2] * 256.0f);
      accum += (wp[2] & 0xfc) * xt[3];
    }
  } else if (BITS == 8) {
    for (int i = 0; i < N; i++) {
      accum += x_thread[i] * w[i];
    }
  }
  return scale * accum + sum * bias;
}

template <int VPT, int BITS>
constexpr int re_w_terms() {
  return (BITS == 3) ? (10 * VPT / 8)
       : ((BITS == 5) ? (12 * VPT / 8)
       : ((BITS == 6) ? (6 * VPT / 4) : VPT));
}

template <int VPT, int BITS>
inline void re_decode_w(const device uint8_t* w, thread float* wq) {
  if (BITS == 2) {
    for (int i = 0; i < (VPT / 4); i++) {
      wq[4 * i] = float(w[i] & 0x03);
      wq[4 * i + 1] = float(w[i] & 0x0c);
      wq[4 * i + 2] = float(w[i] & 0x30);
      wq[4 * i + 3] = float(w[i] & 0xc0);
    }
  } else if (BITS == 3) {
    for (int i = 0; i < (VPT / 8); i++) {
      const device uint8_t* wb = w + 3 * i;
      thread float* wv = wq + 10 * i;
      wv[0] = float(wb[0] & 0x07);
      wv[1] = float(wb[0] & 0x38);
      wv[2] = float(wb[0] & 0xc0);
      wv[3] = float(wb[1] & 0x01);
      wv[4] = float(wb[1] & 0x0e);
      wv[5] = float(wb[1] & 0x70);
      wv[6] = float(wb[1] & 0x80);
      wv[7] = float(wb[2] & 0x03);
      wv[8] = float(wb[2] & 0x1c);
      wv[9] = float(wb[2] & 0xe0);
    }
  } else if (BITS == 4) {
    const device uint16_t* ws = reinterpret_cast<const device uint16_t*>(w);
    for (int i = 0; i < (VPT / 4); i++) {
      wq[4 * i] = float(ws[i] & 0x000f);
      wq[4 * i + 1] = float(ws[i] & 0x00f0);
      wq[4 * i + 2] = float(ws[i] & 0x0f00);
      wq[4 * i + 3] = float(ws[i] & 0xf000);
    }
  } else if (BITS == 5) {
    for (int i = 0; i < (VPT / 8); i++) {
      const device uint8_t* wb = w + 5 * i;
      thread float* wv = wq + 12 * i;
      wv[0] = float(wb[0] & 0x1f);
      wv[1] = float(wb[0] & 0xe0);
      wv[2] = float(wb[1] & 0x03);
      wv[3] = float(wb[1] & 0x7c);
      wv[4] = float(wb[1] & 0x80);
      wv[5] = float(wb[2] & 0x0f);
      wv[6] = float(wb[2] & 0xf0);
      wv[7] = float(wb[3] & 0x01);
      wv[8] = float(wb[3] & 0x3e);
      wv[9] = float(wb[3] & 0xc0);
      wv[10] = float(wb[4] & 0x07);
      wv[11] = float(wb[4] & 0xf8);
    }
  } else if (BITS == 6) {
    for (int i = 0; i < (VPT / 4); i++) {
      const device uint8_t* wb = w + 3 * i;
      thread float* wv = wq + 6 * i;
      wv[0] = float(wb[0] & 0x3f);
      wv[1] = float(wb[0] & 0xc0);
      wv[2] = float(wb[1] & 0x0f);
      wv[3] = float(wb[1] & 0xf0);
      wv[4] = float(wb[2] & 0x03);
      wv[5] = float(wb[2] & 0xfc);
    }
  } else if (BITS == 8) {
    for (int i = 0; i < VPT; i++) {
      wq[i] = float(w[i]);
    }
  }
}

template <int VPT, int BITS>
inline float re_wdot(const thread float* wq, const thread float* x_thread) {
  float accum = 0.0f;
  if (BITS == 2) {
    for (int i = 0; i < (VPT / 4); i++) {
      accum +=
          (x_thread[4 * i] * wq[4 * i] +
           x_thread[4 * i + 1] * wq[4 * i + 1] +
           x_thread[4 * i + 2] * wq[4 * i + 2] +
           x_thread[4 * i + 3] * wq[4 * i + 3]);
    }
  } else if (BITS == 3) {
    for (int i = 0; i < (VPT / 8); i++) {
      const thread float* xt = x_thread + 8 * i;
      const thread float* wv = wq + 10 * i;
      accum += wv[0] * xt[0];
      accum += wv[1] * xt[1];
      accum += wv[2] * xt[2];
      accum += wv[3] * (xt[2] * 256.0f);
      accum += wv[4] * xt[3];
      accum += wv[5] * xt[4];
      accum += wv[6] * xt[5];
      accum += wv[7] * (xt[5] * 256.0f);
      accum += wv[8] * xt[6];
      accum += wv[9] * xt[7];
    }
  } else if (BITS == 4) {
    for (int i = 0; i < (VPT / 4); i++) {
      accum +=
          (x_thread[4 * i] * wq[4 * i] +
           x_thread[4 * i + 1] * wq[4 * i + 1] +
           x_thread[4 * i + 2] * wq[4 * i + 2] +
           x_thread[4 * i + 3] * wq[4 * i + 3]);
    }
  } else if (BITS == 5) {
    for (int i = 0; i < (VPT / 8); i++) {
      const thread float* xt = x_thread + 8 * i;
      const thread float* wv = wq + 12 * i;
      accum += wv[0] * xt[0];
      accum += wv[1] * xt[1];
      accum += wv[2] * (xt[1] * 256.0f);
      accum += wv[3] * xt[2];
      accum += wv[4] * xt[3];
      accum += wv[5] * (xt[3] * 256.0f);
      accum += wv[6] * xt[4];
      accum += wv[7] * (xt[4] * 256.0f);
      accum += wv[8] * xt[5];
      accum += wv[9] * xt[6];
      accum += wv[10] * (xt[6] * 256.0f);
      accum += wv[11] * xt[7];
    }
  } else if (BITS == 6) {
    for (int i = 0; i < (VPT / 4); i++) {
      const thread float* xt = x_thread + 4 * i;
      const thread float* wv = wq + 6 * i;
      accum += wv[0] * xt[0];
      accum += wv[1] * xt[1];
      accum += wv[2] * (xt[1] * 256.0f);
      accum += wv[3] * xt[2];
      accum += wv[4] * (xt[2] * 256.0f);
      accum += wv[5] * xt[3];
    }
  } else if (BITS == 8) {
    for (int i = 0; i < VPT; i++) {
      accum += x_thread[i] * wq[i];
    }
  }
  return accum;
}

template <typename T, int BITS, int FAST, int ROWS_BATCH>
inline void row_exact_tile_run(
    const device T* x,
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    device T* y,
    int M,
    int K,
    int N_OUT,
    int GS,
    int tile,
    int row0,
    uint simd_gid,
    uint simd_lid) {
  constexpr int RPS = 4;
  constexpr int PF = re_pack_factor<BITS>();
  constexpr int BP = re_bytes_per_pack<BITS>();
  constexpr int PPT = (FAST && BITS > 2) ? 2 : 1;
  constexpr int VPT = PF * PPT;
  constexpr int W_TERMS = re_w_terms<VPT, BITS>();
  constexpr int BLOCK_SIZE = VPT * 32;

  const int scale_step = GS / VPT;
  const size_t in_vec_size_w = size_t(K) * size_t(BP) / size_t(PF);
  const size_t in_vec_size_g = size_t(K / GS);
  const int out_row = tile * (2 * RPS) + int(simd_gid) * RPS;
  if (out_row >= N_OUT) {
    return;
  }
  const int valid = min(RPS, N_OUT - out_row);
  const int active_rows = min(ROWS_BATCH, M - row0);

  const device uint8_t* ws = reinterpret_cast<const device uint8_t*>(w) +
      size_t(out_row) * in_vec_size_w + size_t(simd_lid) * size_t(PPT * BP);
  const device T* sc = scales + size_t(out_row) * in_vec_size_g + size_t(int(simd_lid) / scale_step);
  const device T* bs = biases + size_t(out_row) * in_vec_size_g + size_t(int(simd_lid) / scale_step);
  const device T* xp = x + size_t(row0) * size_t(K) + size_t(simd_lid) * size_t(VPT);

  float result[ROWS_BATCH][RPS];
#pragma clang loop unroll(full)
  for (int i = 0; i < ROWS_BATCH; ++i) {
#pragma clang loop unroll(full)
    for (int r = 0; r < RPS; ++r) {
      result[i][r] = 0.0f;
    }
  }

  int k = 0;
  const int full_limit = FAST ? K : (K - BLOCK_SIZE);
  for (; k < full_limit; k += BLOCK_SIZE) {
    float xs[ROWS_BATCH][VPT];
    float sums[ROWS_BATCH];
#pragma clang loop unroll(full)
    for (int i = 0; i < ROWS_BATCH; ++i) {
      if (i < active_rows) {
        sums[i] = re_load_vector<T, VPT, BITS>(xp + size_t(i) * size_t(K), xs[i]);
      }
    }
    for (int r = 0; r < valid; ++r) {
      float wq[W_TERMS];
      re_decode_w<VPT, BITS>(ws + size_t(r) * in_vec_size_w, wq);
      const float s = float(sc[size_t(r) * in_vec_size_g]);
      const float b = float(bs[size_t(r) * in_vec_size_g]);
#pragma clang loop unroll(full)
      for (int i = 0; i < ROWS_BATCH; ++i) {
        if (i < active_rows) {
          result[i][r] += s * re_wdot<VPT, BITS>(wq, xs[i]) + sums[i] * b;
        }
      }
    }
    ws += size_t(BLOCK_SIZE * BP / PF);
    sc += size_t(BLOCK_SIZE / GS);
    bs += size_t(BLOCK_SIZE / GS);
    xp += BLOCK_SIZE;
  }

  if (!FAST) {
    const int remaining = clamp(int(K - k - int(simd_lid) * VPT), 0, VPT);
    if (remaining > 0) {
      for (int i = 0; i < active_rows; ++i) {
        float x_thread[VPT];
        const float sum = re_load_vector_safe<T, VPT, BITS>(
            xp + size_t(i) * size_t(K), x_thread, remaining);
        for (int r = 0; r < valid; ++r) {
          const device uint8_t* wl = ws + size_t(r) * in_vec_size_w;
          const float s = float(sc[size_t(r) * in_vec_size_g]);
          const float b = float(bs[size_t(r) * in_vec_size_g]);
          result[i][r] += re_qdot_n<VPT, BITS>(wl, x_thread, s, b, sum, remaining);
        }
      }
    }
  }

#pragma clang loop unroll(full)
  for (int i = 0; i < ROWS_BATCH; ++i) {
    if (i < active_rows) {
      for (int r = 0; r < valid; ++r) {
        const float v = simd_sum(result[i][r]);
        if (simd_lid == 0) {
          y[size_t(row0 + i) * size_t(N_OUT) + size_t(out_row + r)] = static_cast<T>(v);
        }
      }
    }
  }
}

struct RowExactParams {
  int M;
  int K;
  int GS;
  int count;
  int tile_end[4];
  int n_out[4];
};

template <typename T, int BITS, int FAST, int ROWS_BATCH>
kernel void rumlx_row_exact_qmv_4_impl(
    const device T* x [[buffer(0)]],
    const device uint32_t* w0 [[buffer(1)]],
    const device T* s0 [[buffer(2)]],
    const device T* b0 [[buffer(3)]],
    const device uint32_t* w1 [[buffer(4)]],
    const device T* s1 [[buffer(5)]],
    const device T* b1 [[buffer(6)]],
    const device uint32_t* w2 [[buffer(7)]],
    const device T* s2 [[buffer(8)]],
    const device T* b2 [[buffer(9)]],
    const device uint32_t* w3 [[buffer(10)]],
    const device T* s3 [[buffer(11)]],
    const device T* b3 [[buffer(12)]],
    device T* y0 [[buffer(13)]],
    device T* y1 [[buffer(14)]],
    device T* y2 [[buffer(15)]],
    device T* y3 [[buffer(16)]],
    constant RowExactParams& p [[buffer(17)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int row0 = int(tgid.y) * ROWS_BATCH;
  const int tile = int(tgid.z);
  if (row0 >= p.M) {
    return;
  }

  if (tile < p.tile_end[0]) {
    row_exact_tile_run<T, BITS, FAST, ROWS_BATCH>(
        x, w0, s0, b0, y0, p.M, p.K, p.n_out[0], p.GS, tile, row0, simd_gid, simd_lid);
  } else if (p.count >= 2 && tile < p.tile_end[1]) {
    row_exact_tile_run<T, BITS, FAST, ROWS_BATCH>(
        x, w1, s1, b1, y1, p.M, p.K, p.n_out[1], p.GS, tile - p.tile_end[0], row0, simd_gid, simd_lid);
  } else if (p.count >= 3 && tile < p.tile_end[2]) {
    row_exact_tile_run<T, BITS, FAST, ROWS_BATCH>(
        x, w2, s2, b2, y2, p.M, p.K, p.n_out[2], p.GS, tile - p.tile_end[1], row0, simd_gid, simd_lid);
  } else if (p.count >= 4 && tile < p.tile_end[3]) {
    row_exact_tile_run<T, BITS, FAST, ROWS_BATCH>(
        x, w3, s3, b3, y3, p.M, p.K, p.n_out[3], p.GS, tile - p.tile_end[2], row0, simd_gid, simd_lid);
  }
}

template <typename T>
inline void row_exact_tile_run_q8f1_r8(
    const device T* x,
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    device T* y,
    int M,
    int K,
    int N_OUT,
    int GS,
    int tile,
    int row0,
    uint simd_gid,
    uint simd_lid) {
  // 4 simdgroups x 2 output rows = 8 output rows/tile, 8 input rows/TG (`T xs[8][8]` = 32 regs).
  // Reads quantized weights ONCE for M=5..8 with zero register spill and 0-ULP parity vs q8_f1_r1.
  constexpr int RPS = 2;
  constexpr int VPT = 8;
  constexpr int BLOCK_SIZE = 256;
  constexpr int ROWS_BATCH = 8;

  const int scale_step = GS / VPT;
  const size_t in_vec_size_w = size_t(K);
  const size_t in_vec_size_g = size_t(K / GS);
  const int out_row = tile * 8 + int(simd_gid) * RPS;
  if (out_row >= N_OUT) {
    return;
  }
  const int valid = min(RPS, N_OUT - out_row);
  const int active_rows = min(ROWS_BATCH, M - row0);

  const device uint8_t* ws = reinterpret_cast<const device uint8_t*>(w) +
      size_t(out_row) * in_vec_size_w + size_t(simd_lid) * size_t(VPT);
  const device T* sc = scales + size_t(out_row) * in_vec_size_g + size_t(int(simd_lid) / scale_step);
  const device T* bs = biases + size_t(out_row) * in_vec_size_g + size_t(int(simd_lid) / scale_step);
  const device T* xp = x + size_t(row0) * size_t(K) + size_t(simd_lid) * size_t(VPT);

  float result[ROWS_BATCH][RPS];
#pragma clang loop unroll(full)
  for (int i = 0; i < ROWS_BATCH; ++i) {
    result[i][0] = 0.0f;
    result[i][1] = 0.0f;
  }

  for (int k = 0; k < K; k += BLOCK_SIZE) {
    T xs[ROWS_BATCH][VPT];
    float sums[ROWS_BATCH];
#pragma clang loop unroll(full)
    for (int i = 0; i < ROWS_BATCH; ++i) {
      if (i < active_rows) {
        const device T* xi = xp + size_t(i) * size_t(K);
        float s_acc = 0.0f;
#pragma clang loop unroll(full)
        for (int j = 0; j < VPT; ++j) {
          const T v = xi[j];
          xs[i][j] = v;
          s_acc += float(v);
        }
        sums[i] = s_acc;
      }
    }
    for (int r = 0; r < valid; ++r) {
      const uint2 w2 = *reinterpret_cast<const device uint2*>(ws + size_t(r) * in_vec_size_w);
      const float w0 = float(w2.x & 0xFFu);
      const float w1 = float((w2.x >> 8u) & 0xFFu);
      const float w2f = float((w2.x >> 16u) & 0xFFu);
      const float w3 = float((w2.x >> 24u) & 0xFFu);
      const float w4 = float(w2.y & 0xFFu);
      const float w5 = float((w2.y >> 8u) & 0xFFu);
      const float w6 = float((w2.y >> 16u) & 0xFFu);
      const float w7 = float((w2.y >> 24u) & 0xFFu);
      const float s = float(sc[size_t(r) * in_vec_size_g]);
      const float b = float(bs[size_t(r) * in_vec_size_g]);
#pragma clang loop unroll(full)
      for (int i = 0; i < ROWS_BATCH; ++i) {
        if (i < active_rows) {
          float accum = 0.0f;
          accum += float(xs[i][0]) * w0;
          accum += float(xs[i][1]) * w1;
          accum += float(xs[i][2]) * w2f;
          accum += float(xs[i][3]) * w3;
          accum += float(xs[i][4]) * w4;
          accum += float(xs[i][5]) * w5;
          accum += float(xs[i][6]) * w6;
          accum += float(xs[i][7]) * w7;
          result[i][r] += s * accum + sums[i] * b;
        }
      }
    }
    ws += size_t(BLOCK_SIZE);
    sc += size_t(BLOCK_SIZE / GS);
    bs += size_t(BLOCK_SIZE / GS);
    xp += BLOCK_SIZE;
  }

#pragma clang loop unroll(full)
  for (int i = 0; i < ROWS_BATCH; ++i) {
    if (i < active_rows) {
      for (int r = 0; r < valid; ++r) {
        const float v = simd_sum(result[i][r]);
        if (simd_lid == 0) {
          y[size_t(row0 + i) * size_t(N_OUT) + size_t(out_row + r)] = static_cast<T>(v);
        }
      }
    }
  }
}

template <typename T>
kernel void rumlx_row_exact_qmv_4_q8f1_r8_impl(
    const device T* x [[buffer(0)]],
    const device uint32_t* w0 [[buffer(1)]],
    const device T* s0 [[buffer(2)]],
    const device T* b0 [[buffer(3)]],
    const device uint32_t* w1 [[buffer(4)]],
    const device T* s1 [[buffer(5)]],
    const device T* b1 [[buffer(6)]],
    const device uint32_t* w2 [[buffer(7)]],
    const device T* s2 [[buffer(8)]],
    const device T* b2 [[buffer(9)]],
    const device uint32_t* w3 [[buffer(10)]],
    const device T* s3 [[buffer(11)]],
    const device T* b3 [[buffer(12)]],
    device T* y0 [[buffer(13)]],
    device T* y1 [[buffer(14)]],
    device T* y2 [[buffer(15)]],
    device T* y3 [[buffer(16)]],
    constant RowExactParams& p [[buffer(17)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int row0 = int(tgid.y) * 8;
  const int tile = int(tgid.z);
  if (row0 >= p.M) {
    return;
  }

  if (tile < p.tile_end[0]) {
    row_exact_tile_run_q8f1_r8<T>(
        x, w0, s0, b0, y0, p.M, p.K, p.n_out[0], p.GS, tile, row0, simd_gid, simd_lid);
  } else if (p.count >= 2 && tile < p.tile_end[1]) {
    row_exact_tile_run_q8f1_r8<T>(
        x, w1, s1, b1, y1, p.M, p.K, p.n_out[1], p.GS, tile - p.tile_end[0], row0, simd_gid, simd_lid);
  } else if (p.count >= 3 && tile < p.tile_end[2]) {
    row_exact_tile_run_q8f1_r8<T>(
        x, w2, s2, b2, y2, p.M, p.K, p.n_out[2], p.GS, tile - p.tile_end[1], row0, simd_gid, simd_lid);
  } else if (p.count >= 4 && tile < p.tile_end[3]) {
    row_exact_tile_run_q8f1_r8<T>(
        x, w3, s3, b3, y3, p.M, p.K, p.n_out[3], p.GS, tile - p.tile_end[2], row0, simd_gid, simd_lid);
  }
}

#define INSTANTIATE_ROW_EXACT(TNAME, T, BITS, FAST, RB)                                    \
  template [[host_name("rumlx_row_exact_qmv_" #TNAME "_q" #BITS "_f" #FAST "_r" #RB)]]     \
  kernel void rumlx_row_exact_qmv_4_impl<T, BITS, FAST, RB>(                               \
      const device T*, const device uint32_t*, const device T*, const device T*,           \
      const device uint32_t*, const device T*, const device T*,                            \
      const device uint32_t*, const device T*, const device T*,                            \
      const device uint32_t*, const device T*, const device T*,                            \
      device T*, device T*, device T*, device T*,                                          \
      constant RowExactParams&, uint3, uint, uint)

#define INSTANTIATE_ROW_EXACT_R12(TNAME, T, BITS, FAST) \
  INSTANTIATE_ROW_EXACT(TNAME, T, BITS, FAST, 1);       \
  INSTANTIATE_ROW_EXACT(TNAME, T, BITS, FAST, 2)

#define INSTANTIATE_ROW_EXACT_R124(TNAME, T, BITS, FAST) \
  INSTANTIATE_ROW_EXACT(TNAME, T, BITS, FAST, 1);        \
  INSTANTIATE_ROW_EXACT(TNAME, T, BITS, FAST, 2);        \
  INSTANTIATE_ROW_EXACT(TNAME, T, BITS, FAST, 4)

#define INSTANTIATE_ROW_EXACT_TYPE(TNAME, T)  \
  INSTANTIATE_ROW_EXACT_R12(TNAME, T, 2, 0);  \
  INSTANTIATE_ROW_EXACT_R12(TNAME, T, 2, 1);  \
  INSTANTIATE_ROW_EXACT_R124(TNAME, T, 3, 0); \
  INSTANTIATE_ROW_EXACT_R12(TNAME, T, 3, 1);  \
  INSTANTIATE_ROW_EXACT_R124(TNAME, T, 4, 0); \
  INSTANTIATE_ROW_EXACT_R12(TNAME, T, 4, 1);  \
  INSTANTIATE_ROW_EXACT_R124(TNAME, T, 5, 0); \
  INSTANTIATE_ROW_EXACT_R12(TNAME, T, 5, 1);  \
  INSTANTIATE_ROW_EXACT_R124(TNAME, T, 6, 0); \
  INSTANTIATE_ROW_EXACT_R124(TNAME, T, 6, 1); \
  INSTANTIATE_ROW_EXACT_R124(TNAME, T, 8, 0); \
  INSTANTIATE_ROW_EXACT_R124(TNAME, T, 8, 1); \
  template [[host_name("rumlx_row_exact_qmv_" #TNAME "_q8_f1_r8")]] \
  kernel void rumlx_row_exact_qmv_4_q8f1_r8_impl<T>( \
      const device T*, const device uint32_t*, const device T*, const device T*, \
      const device uint32_t*, const device T*, const device T*, \
      const device uint32_t*, const device T*, const device T*, \
      const device uint32_t*, const device T*, const device T*, \
      device T*, device T*, device T*, device T*, \
      constant RowExactParams&, uint3, uint, uint)

INSTANTIATE_ROW_EXACT_TYPE(bf16, bfloat);
INSTANTIATE_ROW_EXACT_TYPE(fp16, half);

// ============================================================================
// 4. `oq_a8_quantize` — Single-launch Stage-A INT8 activation quantizer
//    Directly emits natural or v8-permuted `qa`, group-major `ra`, and `sa`.
// ============================================================================

inline int oq_v8_perm(int idx) {
  int c = idx >> 4;
  int hi = (idx >> 3) & 1;
  int j = (idx >> 1) & 3;
  int p = idx & 1;
  return (c << 4) | (hi << 3) | (p << 2) | j;
}

template <typename T, int ACT_MODE, int V8_PERM>
kernel void rumlx_oq_a8_quantize_impl(
    const device T* x [[buffer(0)]],
    device int8_t* qa [[buffer(1)]],
    device float* sa [[buffer(2)]],
    device short* ra [[buffer(3)]],
    constant int& M [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int kGroupSize = 64;
  constexpr int kQuantSimdgroups = 8;
  const int row = int(tgid);
  if (row >= M) {
    return;
  }
  const int groups = K / kGroupSize;

  const device T* xr = x + size_t(row) * size_t(K);
  device int8_t* qr = qa + size_t(row) * size_t(K);

  threadgroup float partial_amax[kQuantSimdgroups];
  float row_inv_scale = 0.0f;

  if (ACT_MODE == 0) {
    float amax = 0.0f;
    for (int g = int(simd_gid); g < groups; g += kQuantSimdgroups) {
      const int base = g * kGroupSize + int(simd_lid);
      amax = max(amax, abs(float(xr[base])));
      amax = max(amax, abs(float(xr[base + 32])));
    }
    amax = simd_max(amax);
    if (simd_lid == 0) {
      partial_amax[simd_gid] = amax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_amax = 0.0f;
#pragma clang loop unroll(full)
    for (int i = 0; i < kQuantSimdgroups; ++i) {
      row_amax = max(row_amax, partial_amax[i]);
    }
    row_inv_scale = row_amax > 0.0f ? (127.0f / row_amax) : 0.0f;
    if (simd_gid == 0 && simd_lid == 0) {
      sa[row] = row_amax > 0.0f ? (row_amax / 127.0f) : 0.0f;
    }
  }

  for (int g = int(simd_gid); g < groups; g += kQuantSimdgroups) {
    const int base = g * kGroupSize + int(simd_lid);
    const float x0 = float(xr[base]);
    const float x1 = float(xr[base + 32]);

    float inv_scale;
    if (ACT_MODE == 0) {
      inv_scale = row_inv_scale;
    } else {
      float amax = max(abs(x0), abs(x1));
      amax = simd_max(amax);
      inv_scale = amax > 0.0f ? (127.0f / amax) : 0.0f;
      if (simd_lid == 0) {
        // Group-major [groups, M] layout directly consumed by NAX GEMM
        sa[size_t(g) * size_t(M) + size_t(row)] =
            amax > 0.0f ? (amax / 127.0f) : 0.0f;
      }
    }

    const int q0 = int(clamp(rint(x0 * inv_scale), -127.0f, 127.0f));
    const int q1 = int(clamp(rint(x1 * inv_scale), -127.0f, 127.0f));

    if (V8_PERM != 0) {
      qr[g * kGroupSize + oq_v8_perm(int(simd_lid))] = int8_t(q0);
      qr[g * kGroupSize + oq_v8_perm(int(simd_lid) + 32)] = int8_t(q1);
    } else {
      qr[base] = int8_t(q0);
      qr[base + 32] = int8_t(q1);
    }

    const int group_sum = simd_sum(q0 + q1);
    if (simd_lid == 0) {
      // Group-major [groups, M] layout directly consumed by NAX GEMM
      ra[size_t(g) * size_t(M) + size_t(row)] = short(group_sum);
    }
  }
}

#define INSTANTIATE_OQ_A8_QUANT(TNAME, T, AM, V8)                               \
  template [[host_name("rumlx_oq_a8_quantize_" #TNAME "_am" #AM "_v8_" #V8)]]   \
  kernel void rumlx_oq_a8_quantize_impl<T, AM, V8>(                             \
      const device T*, device int8_t*, device float*, device short*,            \
      constant int&, constant int&, uint, uint, uint)

INSTANTIATE_OQ_A8_QUANT(bf16, bfloat, 0, 0);
INSTANTIATE_OQ_A8_QUANT(bf16, bfloat, 0, 1);
INSTANTIATE_OQ_A8_QUANT(bf16, bfloat, 1, 0);
INSTANTIATE_OQ_A8_QUANT(bf16, bfloat, 1, 1);
INSTANTIATE_OQ_A8_QUANT(fp16, half, 0, 0);
INSTANTIATE_OQ_A8_QUANT(fp16, half, 0, 1);
INSTANTIATE_OQ_A8_QUANT(fp16, half, 1, 0);
INSTANTIATE_OQ_A8_QUANT(fp16, half, 1, 1);
