// Metal 3.2 GGUF real-time compute kernels compiled offline into
// `rumlx_mlx_base.metallib` (`-std=metal3.2 -mmacosx-version-min=15.0`,
// universal Apple Silicon M1-M6):
//   1. `rumlx_gguf_column_{bf16,fp16,f32}`: register-resident GEMV/2-row decode (M=1..=2)
//   2. `rumlx_gguf_sgmatrix_{bf16,fp16,f32}`: universal Metal 3.2 simdgroup_matrix GEMM
//      (M=3..=8 and M1-M4 / RUMLX_FORCE_DISABLE_NAX fallback for any M >= 1)
//   3. `rumlx_moe_gguf_tile_scan` + `rumlx_moe_gguf_base_{bf16,fp16,f32}`:
//      16-row single-expert MoE tile scanner & Metal 3.2 fallback with 1-expert views
//   4. `rumlx_gguf_embed_gather_{bf16,fp16,f32}`: on-the-fly native GGML row gather
//      (IQ3_S, IQ4_NL, Q6_K, Q8_0, IQ2_S, IQ3_XXS, Q4_K, Q5_K, MXFP4, NVFP4, BF16, ...)

#pragma clang fp reassociate(off)
#include "gguf_quant_formats.h"
#include <metal_stdlib>
using namespace metal;

// Distinct function constant indices across this translation unit so each kernel
// only specializes on the constants it references.
constant uint kGgufFmt [[function_constant(0)]];
constant bool kHasBias [[function_constant(1)]];
constant bool kUseRowMap [[function_constant(2)]];
constant uint kEmbedGgmlType [[function_constant(3)]];

// ============================================================================
// 1. `gguf_column`: M = 1..=2 Register-Resident Column GEMV (8 simdgroups x 32 cols)
// ============================================================================

constant constexpr uint kGgufColumnRows = 2u;
constant constexpr uint kGgufColumnCols = 32u;
constant constexpr uint kGgufColumnSplits = 8u;
constant constexpr uint kGgufColumnThreads = kGgufColumnSplits * 32u;

struct GgufColumnShared {
  half2 table[kQuantPairTableEntries];
  float parts[kGgufColumnSplits][kGgufColumnRows][kGgufColumnCols];
};

template <typename ActT>
inline void rumlx_gguf_column_impl(
    device const ActT* input,
    device const uchar* w0,
    device const uchar* w1,
    device const uchar* meta,
    device const ActT* bias,
    device ActT* output,
    constant RumlxGgufLinearParams& p,
    uint tg_x,
    uint sg,
    uint lane,
    threadgroup GgufColumnShared& shared) {
  const uint tid = sg * 32u + lane;
  const uint K = p.input_size;
  const uint N = p.output_size;
  const uint rows = min(p.rows, kGgufColumnRows);
  const uint groups = K / 32u;
  const uint first = (sg * groups) / kGgufColumnSplits;
  const uint last = ((sg + 1u) * groups) / kGgufColumnSplits;
  const uint col = tg_x * kGgufColumnCols + lane;

  float sums[kGgufColumnRows];
  quant_format_switch(kGgufFmt, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, kGgufColumnThreads);
    if (col < N) {
      rumlx_column_dot_rows<F, ActT, kGgufColumnRows>(
          [&](uint r) { return input + ulong(r) * K; },
          rows,
          K,
          w0,
          w1,
          meta,
          col,
          first,
          last,
          shared.table,
          sums);
    } else {
      sums[0] = 0.0f;
      sums[1] = 0.0f;
    }
  });

#pragma unroll
  for (uint r = 0u; r < kGgufColumnRows; ++r) {
    shared.parts[sg][r][lane] = sums[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg != 0u || col >= N) {
    return;
  }
  const float bval = kHasBias ? float(bias[col]) : 0.0f;
#pragma unroll
  for (uint r = 0u; r < kGgufColumnRows; ++r) {
    if (r >= rows) {
      break;
    }
    float total = 0.0f;
#pragma unroll
    for (uint s = 0u; s < kGgufColumnSplits; ++s) {
      total += shared.parts[s][r][lane];
    }
    output[ulong(r) * N + col] = ActT(total + bval);
  }
}

#define DEFINE_GGUF_COLUMN_KERNEL(SUFFIX, ACT_T)                               \
  kernel void rumlx_gguf_column_##SUFFIX(                                      \
      device const ACT_T* input [[buffer(0)]],                                 \
      device const uchar* w0 [[buffer(1)]],                                    \
      device const uchar* w1 [[buffer(2)]],                                    \
      device const uchar* meta [[buffer(3)]],                                  \
      device const ACT_T* bias [[buffer(4)]],                                  \
      device ACT_T* output [[buffer(5)]],                                      \
      constant RumlxGgufLinearParams& p [[buffer(6)]],                         \
      uint tg_x [[threadgroup_position_in_grid]],                              \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint lane [[thread_index_in_simdgroup]]) {                               \
    threadgroup GgufColumnShared shared;                                       \
    rumlx_gguf_column_impl<ACT_T>(                                             \
        input, w0, w1, meta, bias, output, p, tg_x, sg, lane, shared);         \
  }

DEFINE_GGUF_COLUMN_KERNEL(bf16, bfloat)
DEFINE_GGUF_COLUMN_KERNEL(fp16, half)
DEFINE_GGUF_COLUMN_KERNEL(f32, float)
#undef DEFINE_GGUF_COLUMN_KERNEL

// ============================================================================
// 2. `gguf_sgmatrix`: Universal Metal 3.2 `simdgroup_matrix<half, 8, 8>` GEMM
//    BM=16, BN=64 (1 MDGG plane tile), BK=32, 4 simdgroups (128 threads)
// ============================================================================

struct GgufSgMatrixShared {
  half2 table[kQuantPairTableEntries];
  half a_stage[16 * 32];
  half b_stage[64 * 32];
  float c_stage[16 * 64];
};

template <class F, typename ActT, class RowAt>
inline void rumlx_sgmatrix_tile_rows(
    RowAt row_at,
    uint live_rows,
    uint input_size,
    uint n0,
    device const uchar* w0,
    device const uchar* w1,
    device const uchar* meta,
    uint tid,
    uint sg,
    threadgroup GgufSgMatrixShared& shared) {
  const uint groups = input_size / 32u;
  const uint units = groups / F::MetaGroups;
  const uint plane_tile = n0 / QUANT_TILE_ROWS;
  const uint plane_col = tid; // 0..63 for threads < 64
  device const uchar* tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_col) * F::P0;
  device const uchar* tw1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_col) * F::P1;
  device const uchar* tmeta =
      meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_col) * F::MetaBytes;

  simdgroup_matrix<float, 8, 8> acc[2][2];
#pragma unroll
  for (ushort rm = 0; rm < 2; ++rm) {
#pragma unroll
    for (ushort rn = 0; rn < 2; ++rn) {
      acc[rm][rn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const bool two_m_tiles = live_rows > 8u;
  for (uint g = 0u; g < groups; ++g) {
    // All 128 threads load A_stage[16][32] (4 elements per thread).
#pragma unroll
    for (uint it = 0u; it < 4u; ++it) {
      const uint idx = tid + it * 128u;
      const uint r = idx >> 5;
      const uint k = idx & 31u;
      half val = half(0.0h);
      if (r < live_rows) {
        val = half(float(row_at(r)[ulong(g) * 32u + k]));
      }
      shared.a_stage[idx] = val;
    }

    // Threads 0..63 dequantize column `n0 + tid` of group `g` into B_stage[tid][0..31].
    if (tid < 64u) {
      typename F::Payload pw = F::load(
          tw0 + ulong(g) * QUANT_TILE_ROWS * F::P0,
          tw1 + ulong(g) * QUANT_TILE_ROWS * F::P1);
      typename F::Meta pm =
          F::loadMeta(tmeta + ulong(g / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
      dequant32<F>(pw, pm, ushort(g % F::MetaGroups), shared.table, shared.b_stage + tid * 32u);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint ks = 0u; ks < 32u; ks += 8u) {
      simdgroup_matrix<half, 8, 8> sB0, sB1;
      simdgroup_load(sB0, shared.b_stage + (sg * 16u + 0u) * 32u + ks, 32, ulong2(0, 0), true);
      simdgroup_load(sB1, shared.b_stage + (sg * 16u + 8u) * 32u + ks, 32, ulong2(0, 0), true);

      simdgroup_matrix<half, 8, 8> sA0;
      simdgroup_load(sA0, shared.a_stage + 0u * 32u + ks, 32, ulong2(0, 0), false);
      simdgroup_multiply_accumulate(acc[0][0], sA0, sB0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], sA0, sB1, acc[0][1]);

      if (two_m_tiles) {
        simdgroup_matrix<half, 8, 8> sA1;
        simdgroup_load(sA1, shared.a_stage + 8u * 32u + ks, 32, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(acc[1][0], sA1, sB0, acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], sA1, sB1, acc[1][1]);
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc[0][0], shared.c_stage + 0u * 64u + sg * 16u + 0u, 64);
  simdgroup_store(acc[0][1], shared.c_stage + 0u * 64u + sg * 16u + 8u, 64);
  if (two_m_tiles) {
    simdgroup_store(acc[1][0], shared.c_stage + 8u * 64u + sg * 16u + 0u, 64);
    simdgroup_store(acc[1][1], shared.c_stage + 8u * 64u + sg * 16u + 8u, 64);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename ActT>
inline void rumlx_gguf_sgmatrix_impl(
    device const ActT* input,
    device const uchar* w0,
    device const uchar* w1,
    device const uchar* meta,
    device const ActT* bias,
    device ActT* output,
    constant RumlxGgufLinearParams& p,
    uint2 tg,
    uint tid,
    uint sg,
    threadgroup GgufSgMatrixShared& shared) {
  const uint n0 = tg.x * 64u;
  const uint m0 = tg.y * 16u;
  if (n0 >= p.output_size || m0 >= p.rows) {
    return;
  }
  const uint live_rows = min(16u, p.rows - m0);
  const uint K = p.input_size;
  const uint N = p.output_size;

  quant_format_switch(kGgufFmt, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, 128u);
    rumlx_sgmatrix_tile_rows<F, ActT>(
        [&](uint r) { return input + ulong(m0 + r) * K; },
        live_rows,
        K,
        n0,
        w0,
        w1,
        meta,
        tid,
        sg,
        shared);
  });

#pragma unroll
  for (uint it = 0u; it < 8u; ++it) {
    const uint idx = tid + it * 128u;
    const uint r = idx >> 6;
    const uint c = idx & 63u;
    if (r < live_rows && (n0 + c) < N) {
      float v = shared.c_stage[idx];
      if (kHasBias) {
        v += float(bias[n0 + c]);
      }
      output[ulong(m0 + r) * N + (n0 + c)] = ActT(v);
    }
  }
}

#define DEFINE_GGUF_SGMATRIX_KERNEL(SUFFIX, ACT_T)                             \
  kernel void rumlx_gguf_sgmatrix_##SUFFIX(                                    \
      device const ACT_T* input [[buffer(0)]],                                 \
      device const uchar* w0 [[buffer(1)]],                                    \
      device const uchar* w1 [[buffer(2)]],                                    \
      device const uchar* meta [[buffer(3)]],                                  \
      device const ACT_T* bias [[buffer(4)]],                                  \
      device ACT_T* output [[buffer(5)]],                                      \
      constant RumlxGgufLinearParams& p [[buffer(6)]],                         \
      uint2 tg [[threadgroup_position_in_grid]],                               \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint sg [[simdgroup_index_in_threadgroup]]) {                            \
    threadgroup GgufSgMatrixShared shared;                                     \
    rumlx_gguf_sgmatrix_impl<ACT_T>(                                           \
        input, w0, w1, meta, bias, output, p, tg, tid, sg, shared);            \
  }

DEFINE_GGUF_SGMATRIX_KERNEL(bf16, bfloat)
DEFINE_GGUF_SGMATRIX_KERNEL(fp16, half)
DEFINE_GGUF_SGMATRIX_KERNEL(f32, float)
#undef DEFINE_GGUF_SGMATRIX_KERNEL

// ============================================================================
// 3. MoE 16-Row Single-Expert Tile Scanner & Metal 3.2 `moe_gguf_base` Fallback
// ============================================================================

kernel void rumlx_moe_gguf_tile_scan(
    device const uint* sorted_indices [[buffer(0)]],
    device RumlxMoeGgufTileDesc* tiles [[buffer(1)]],
    device uint* tile_count [[buffer(2)]],
    constant RumlxMoeGgufScanParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid != 0u) {
    return;
  }
  uint count = 0u;
  uint pos = 0u;
  const uint M = p.m_sorted;
  const uint tile_m = max(1u, p.tile_m);
  while (pos < M) {
    const uint raw_expert = sorted_indices[pos];
    const uint expert = (raw_expert < p.num_experts) ? raw_expert : 0xFFFFFFFFu;
    uint end = pos + 1u;
    while (end < M && (end - pos) < tile_m) {
      const uint next_raw = sorted_indices[end];
      const uint next_expert = (next_raw < p.num_experts) ? next_raw : 0xFFFFFFFFu;
      if (next_expert != expert) {
        break;
      }
      ++end;
    }
    if (count < p.max_tiles) {
      RumlxMoeGgufTileDesc d;
      d.first_row = pos;
      d.rows = end - pos;
      d.expert = expert;
      d._pad = 0u;
      tiles[count] = d;
      ++count;
    }
    pos = end;
  }
  tile_count[0] = count;
}

template <typename ActT>
inline void rumlx_moe_gguf_base_impl(
    device const ActT* input,
    device const uchar* p0_view,
    device const uchar* p1_view,
    device const uchar* meta_view,
    device const RumlxMoeGgufTileDesc* tiles,
    device const uint* tile_count,
    device const uint* row_map,
    device ActT* output,
    constant RumlxMoeGgufParams& p,
    uint2 tg,
    uint tid,
    uint sg,
    uint lane,
    threadgroup GgufSgMatrixShared& shared) {
  if (tg.y >= tile_count[0]) {
    return;
  }
  const RumlxMoeGgufTileDesc desc = tiles[tg.y];
  const uint n0 = tg.x * 64u;
  const uint live_rows = min(desc.rows, 16u);
  const uint K = p.input_size;
  const uint N = p.output_size;
  if (live_rows == 0u || n0 >= N) {
    return;
  }
  if (desc.expert >= p.num_experts) {
#pragma unroll
    for (uint it = 0u; it < 8u; ++it) {
      const uint idx = tid + it * 128u;
      const uint r = idx >> 6;
      const uint c = idx & 63u;
      if (r < live_rows && (n0 + c) < N) {
        output[ulong(desc.first_row + r) * N + (n0 + c)] = ActT(0.0f);
      }
    }
    return;
  }

  device const uchar* ew0 = p0_view + ulong(desc.expert) * p.expert_stride_p0;
  device const uchar* ew1 = p1_view + ulong(desc.expert) * p.expert_stride_p1;
  device const uchar* emeta = meta_view + ulong(desc.expert) * p.expert_stride_meta;

  const auto row_ptr = [&](uint r) -> device const ActT* {
    const uint src_r = kUseRowMap ? row_map[desc.first_row + r] : (desc.first_row + r);
    const uint clamped = min(src_r, p.x_rows - 1u);
    return input + ulong(clamped) * K;
  };

  if (live_rows <= 2u) {
    // Fast 2-half x 2-partition register column dot (4 simdgroups over 64 cols).
    const uint half_idx = sg & 1u;
    const uint part_idx = sg >> 1;
    const uint col = n0 + half_idx * 32u + lane;
    const uint groups = K / 32u;
    const uint first = (part_idx * groups) / 2u;
    const uint last = ((part_idx + 1u) * groups) / 2u;
    float sums[2];
    quant_format_switch(kGgufFmt, [&](auto f) {
      typedef decltype(f) F;
      quant_pair_table<F>(shared.table, tid, 128u);
      rumlx_column_dot_rows<F, ActT, 2>(
          row_ptr, live_rows, K, ew0, ew1, emeta, col, first, last, shared.table, sums);
    });
    // Reuse c_stage[part_idx * 128 + r * 64 + half_idx * 32 + lane] for 2-part reduce.
    shared.c_stage[part_idx * 128u + 0u * 64u + half_idx * 32u + lane] = sums[0];
    shared.c_stage[part_idx * 128u + 1u * 64u + half_idx * 32u + lane] = sums[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part_idx == 0u && col < N) {
      for (uint r = 0u; r < live_rows; ++r) {
        const float v = shared.c_stage[0u * 128u + r * 64u + half_idx * 32u + lane] +
                        shared.c_stage[1u * 128u + r * 64u + half_idx * 32u + lane];
        output[ulong(desc.first_row + r) * N + col] = ActT(v);
      }
    }
    return;
  }

  quant_format_switch(kGgufFmt, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, 128u);
    rumlx_sgmatrix_tile_rows<F, ActT>(
        row_ptr, live_rows, K, n0, ew0, ew1, emeta, tid, sg, shared);
  });

#pragma unroll
  for (uint it = 0u; it < 8u; ++it) {
    const uint idx = tid + it * 128u;
    const uint r = idx >> 6;
    const uint c = idx & 63u;
    if (r < live_rows && (n0 + c) < N) {
      output[ulong(desc.first_row + r) * N + (n0 + c)] = ActT(shared.c_stage[idx]);
    }
  }
}

#define DEFINE_MOE_GGUF_BASE_KERNEL(SUFFIX, ACT_T)                             \
  kernel void rumlx_moe_gguf_base_##SUFFIX(                                    \
      device const ACT_T* input [[buffer(0)]],                                 \
      device const uchar* p0_view [[buffer(1)]],                               \
      device const uchar* p1_view [[buffer(2)]],                               \
      device const uchar* meta_view [[buffer(3)]],                             \
      device const RumlxMoeGgufTileDesc* tiles [[buffer(4)]],                  \
      device const uint* tile_count [[buffer(5)]],                             \
      device const uint* row_map [[buffer(6)]],                                \
      device ACT_T* output [[buffer(7)]],                                      \
      constant RumlxMoeGgufParams& p [[buffer(8)]],                            \
      uint2 tg [[threadgroup_position_in_grid]],                               \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint lane [[thread_index_in_simdgroup]]) {                               \
    threadgroup GgufSgMatrixShared shared;                                     \
    rumlx_moe_gguf_base_impl<ACT_T>(                                           \
        input,                                                                 \
        p0_view,                                                               \
        p1_view,                                                               \
        meta_view,                                                             \
        tiles,                                                                 \
        tile_count,                                                            \
        row_map,                                                               \
        output,                                                                \
        p,                                                                     \
        tg,                                                                    \
        tid,                                                                   \
        sg,                                                                    \
        lane,                                                                  \
        shared);                                                               \
  }

DEFINE_MOE_GGUF_BASE_KERNEL(bf16, bfloat)
DEFINE_MOE_GGUF_BASE_KERNEL(fp16, half)
DEFINE_MOE_GGUF_BASE_KERNEL(f32, float)
#undef DEFINE_MOE_GGUF_BASE_KERNEL

// ============================================================================
// 4. `gguf_embed_gather`: Native GGML Raw Row Dequantize + Gather
//    Matches `dequantize_ggml_row_f32` and `3rd/splash/.../gguf_embedding_formats.h`.
// ============================================================================

inline ushort rumlx_raw_u16(device const uchar* blk, uint at) {
  return ushort(blk[at]) | (ushort(blk[at + 1u]) << 8);
}

inline half rumlx_raw_half(device const uchar* blk, uint at) {
  return as_type<half>(rumlx_raw_u16(blk, at));
}

inline uint rumlx_raw_u32(device const uchar* blk, uint at) {
  return uint(rumlx_raw_u16(blk, at)) | (uint(rumlx_raw_u16(blk, at + 2u)) << 16);
}

inline uchar rumlx_raw_k2_code(device const uchar* qs, uint l) {
  return (qs[32u * (l / 128u) + (l % 32u)] >> (2u * ((l % 128u) / 32u))) & 3u;
}

inline float rumlx_raw_grid_val(device const uchar* blk, uint s, float unit, uint mag, bool neg) {
  return float(rumlx_raw_half(blk, 0u)) * (0.5f + float(s)) * unit * float(mag) *
         (neg ? -1.0f : 1.0f);
}

inline float rumlx_raw_iq1_val(half d, uint s, uint idx, uint k, bool neg) {
  const int grid = int((kIQ1SGrid[idx] >> (8u * (k % 4u) + 4u * (k / 4u))) & 15u) - 1;
  return float(d) * float(1u + 2u * s) * (float(grid) + (neg ? -0.125f : 0.125f));
}

inline float rumlx_decode_e4m3_f32(uchar bits) {
  const uint sign = (bits >> 7) & 1u;
  const uint exp = (bits >> 3) & 0xFu;
  const uint mant = bits & 0x7u;
  if (exp == 0xFu && mant == 7u) {
    return 0.0f;
  }
  float val;
  if (exp == 0u) {
    val = float(mant) * (1.0f / 512.0f);
  } else {
    val = (1.0f + float(mant) * 0.125f) * ldexp(1.0f, int(exp) - 7);
  }
  return sign ? -val : val;
}

inline float rumlx_decode_native_ggml_elem(device const uchar* row, uint dim, uint ggml_type) {
  switch (ggml_type) {
    case 0u: { // F32
      return as_type<float>(rumlx_raw_u32(row, dim * 4u));
    }
    case 1u: { // F16
      return float(rumlx_raw_half(row, dim * 2u));
    }
    case 30u: { // BF16
      return float(as_type<bfloat>(rumlx_raw_u16(row, dim * 2u)));
    }
    case 2u: { // Q4_0 (32 elems, 18B)
      device const uchar* blk = row + ulong(dim / 32u) * 18u;
      const uint l = dim % 32u;
      const uint q = (blk[2u + (l % 16u)] >> (4u * (l / 16u))) & 15u;
      return float(int(q) - 8) * float(rumlx_raw_half(blk, 0u));
    }
    case 3u: { // Q4_1 (32 elems, 20B)
      device const uchar* blk = row + ulong(dim / 32u) * 20u;
      const uint l = dim % 32u;
      const uint q = (blk[4u + (l % 16u)] >> (4u * (l / 16u))) & 15u;
      return fma(float(q), float(rumlx_raw_half(blk, 0u)), float(rumlx_raw_half(blk, 2u)));
    }
    case 6u: { // Q5_0 (32 elems, 22B)
      device const uchar* blk = row + ulong(dim / 32u) * 22u;
      const uint l = dim % 32u;
      uint q = (blk[6u + (l % 16u)] >> (4u * (l / 16u))) & 15u;
      q |= ((blk[2u + l / 8u] >> (l % 8u)) & 1u) << 4;
      return float(int(q) - 16) * float(rumlx_raw_half(blk, 0u));
    }
    case 7u: { // Q5_1 (32 elems, 24B)
      device const uchar* blk = row + ulong(dim / 32u) * 24u;
      const uint l = dim % 32u;
      uint q = (blk[8u + (l % 16u)] >> (4u * (l / 16u))) & 15u;
      q |= ((blk[4u + l / 8u] >> (l % 8u)) & 1u) << 4;
      return fma(float(q), float(rumlx_raw_half(blk, 0u)), float(rumlx_raw_half(blk, 2u)));
    }
    case 8u: { // Q8_0 (32 elems, 34B)
      device const uchar* blk = row + ulong(dim / 32u) * 34u;
      return float(rumlx_raw_half(blk, 0u)) * float(as_type<char>(blk[2u + (dim % 32u)]));
    }
    case 10u: { // Q2_K (256 elems, 84B)
      device const uchar* blk = row + ulong(dim / 256u) * 84u;
      const uint l = dim % 256u;
      const uchar q = rumlx_raw_k2_code(blk + 16u, l);
      const uchar sc = blk[l / 16u];
      return fma(
          float(rumlx_raw_half(blk, 80u)) * float(sc & 0xFu),
          float(q),
          -(float(rumlx_raw_half(blk, 82u)) * float(sc >> 4)));
    }
    case 11u: { // Q3_K (256 elems, 110B)
      device const uchar* blk = row + ulong(dim / 256u) * 110u;
      const uint l = dim % 256u;
      const uint n = l / 128u, j = (l % 128u) / 32u, pos = l % 32u, is = l / 16u;
      const uchar q = rumlx_raw_k2_code(blk + 32u, l);
      const uchar h = (blk[pos] >> (4u * n + j)) & 1u;
      const uchar sc = (is < 8u ? (blk[96u + is] & 0xFu) : (blk[96u + is - 8u] >> 4)) |
                       (((blk[96u + 8u + (is % 4u)] >> (2u * (is / 4u))) & 3u) << 4);
      return float(rumlx_raw_half(blk, 108u)) * float(int(sc) - 32) * float(int(q) - (h ? 0 : 4));
    }
    case 12u: { // Q4_K (256 elems, 144B)
      device const uchar* blk = row + ulong(dim / 256u) * 144u;
      const uint j = (dim % 256u) / 32u, l = dim % 32u;
      device const uchar* sc = blk + 4u;
      uchar s, m;
      if (j < 4u) {
        s = sc[j] & 63u;
        m = sc[j + 4u] & 63u;
      } else {
        s = (sc[j + 4u] & 0xFu) | ((sc[j - 4u] >> 6) << 4);
        m = (sc[j + 4u] >> 4) | ((sc[j] >> 6) << 4);
      }
      const uchar q = (blk[16u + (j / 2u) * 32u + l] >> ((j % 2u) * 4u)) & 15u;
      return fma(
          float(rumlx_raw_half(blk, 0u)) * float(s),
          float(q),
          -(float(rumlx_raw_half(blk, 2u)) * float(m)));
    }
    case 13u: { // Q5_K (256 elems, 176B)
      device const uchar* blk = row + ulong(dim / 256u) * 176u;
      const uint j = (dim % 256u) / 32u, l = dim % 32u;
      device const uchar* sc = blk + 4u;
      uchar s, m;
      if (j < 4u) {
        s = sc[j] & 63u;
        m = sc[j + 4u] & 63u;
      } else {
        s = (sc[j + 4u] & 0xFu) | ((sc[j - 4u] >> 6) << 4);
        m = (sc[j + 4u] >> 4) | ((sc[j] >> 6) << 4);
      }
      uchar q = (blk[48u + (j / 2u) * 32u + l] >> ((j % 2u) * 4u)) & 15u;
      q |= ((blk[16u + l] >> j) & 1u) << 4;
      return fma(
          float(rumlx_raw_half(blk, 0u)) * float(s),
          float(q),
          -(float(rumlx_raw_half(blk, 2u)) * float(m)));
    }
    case 14u: { // Q6_K (256 elems, 210B)
      device const uchar* blk = row + ulong(dim / 256u) * 210u;
      const uint l = dim % 256u, n = l / 128u, r = l % 128u, quarter = r / 32u, pos = r % 32u;
      const uchar lo = (blk[n * 64u + (quarter & 1u) * 32u + pos] >> ((quarter >> 1) * 4u)) & 15u;
      const uchar hi = (blk[128u + n * 32u + pos] >> (2u * quarter)) & 3u;
      const char sc = as_type<char>(blk[192u + n * 8u + 2u * quarter + pos / 16u]);
      return float(rumlx_raw_half(blk, 208u)) * float(sc) * float(int(lo | (hi << 4)) - 32);
    }
    case 16u: { // IQ2_XXS (256 elems, 66B)
      device const uchar* blk = row + ulong(dim / 256u) * 66u;
      const uint j = (dim % 256u) / 32u, e = (dim % 32u) / 8u, k = dim % 8u;
      const uint aux = rumlx_raw_u32(blk, 2u + 8u * j + 4u);
      const uint signs = quant_signs7((aux >> (7u * e)) & 127u);
      const uint mag = uint(kIQ2XXSGrid[blk[2u + 8u * j + e]] >> (8u * k)) & 0xFFu;
      return rumlx_raw_grid_val(blk, aux >> 28, 0.25f, mag, ((signs >> k) & 1u) != 0u);
    }
    case 17u: { // IQ2_XS (256 elems, 74B)
      device const uchar* blk = row + ulong(dim / 256u) * 74u;
      const uint j = (dim % 256u) / 32u, e = (dim % 32u) / 8u, k = dim % 8u;
      const uint entry = rumlx_raw_u16(blk, 2u + 8u * j + 2u * e);
      const uint s = (blk[66u + j] >> (4u * (e / 2u))) & 15u;
      const uint mag = uint(kIQ2XSGrid[entry & 511u] >> (8u * k)) & 0xFFu;
      return rumlx_raw_grid_val(blk, s, 0.25f, mag, ((quant_signs7(entry >> 9) >> k) & 1u) != 0u);
    }
    case 18u: { // IQ3_XXS (256 elems, 98B)
      device const uchar* blk = row + ulong(dim / 256u) * 98u;
      const uint j = (dim % 256u) / 32u, l = dim % 32u;
      const uint aux = rumlx_raw_u32(blk, 66u + 4u * j);
      const uint mag = (kIQ3XXSGrid[blk[2u + 8u * j + l / 4u]] >> (8u * (l % 4u))) & 0xFFu;
      const uint signs = quant_signs7((aux >> (7u * (l / 8u))) & 127u);
      return rumlx_raw_grid_val(blk, aux >> 28, 0.5f, mag, ((signs >> (l % 8u)) & 1u) != 0u);
    }
    case 19u: { // IQ1_S (256 elems, 50B)
      device const uchar* blk = row + ulong(dim / 256u) * 50u;
      const uint j = (dim % 256u) / 32u, e = (dim % 32u) / 8u, k = dim % 8u;
      const uint qh = rumlx_raw_u16(blk, 34u + 2u * j);
      const uint idx = blk[2u + 4u * j + e] | (((qh >> (3u * e)) & 7u) << 8);
      return rumlx_raw_iq1_val(rumlx_raw_half(blk, 0u), (qh >> 12) & 7u, idx, k, ((qh >> 15) & 1u) != 0u);
    }
    case 20u: { // IQ4_NL (32 elems, 18B)
      device const uchar* blk = row + ulong(dim / 32u) * 18u;
      const uint l = dim % 32u;
      const uchar q = (blk[2u + (l % 16u)] >> (4u * (l / 16u))) & 15u;
      return float(rumlx_raw_half(blk, 0u)) * float(kIQ4NLValues[q]);
    }
    case 21u: { // IQ3_S (256 elems, 110B)
      device const uchar* blk = row + ulong(dim / 256u) * 110u;
      const uint j = (dim % 256u) / 32u, l = dim % 32u;
      const uint idx = blk[2u + 8u * j + l / 4u] | (((blk[66u + j] >> (l / 4u)) & 1u) << 8);
      const uint mag = (kIQ3SGrid[idx] >> (8u * (l % 4u))) & 0xFFu;
      const uint s = (blk[106u + j / 2u] >> (4u * (j % 2u))) & 15u;
      const float sign = ((blk[74u + 4u * j + l / 8u] >> (l % 8u)) & 1u) ? -1.0f : 1.0f;
      return float(rumlx_raw_half(blk, 0u)) * float(1u + 2u * s) * float(mag) * sign;
    }
    case 22u: { // IQ2_S (256 elems, 82B)
      device const uchar* blk = row + ulong(dim / 256u) * 82u;
      const uint j = (dim % 256u) / 32u, e = (dim % 32u) / 8u, k = dim % 8u;
      const uint idx = blk[2u + 4u * j + e] | (((uint(blk[66u + j]) >> (2u * e)) & 3u) << 8);
      const uint s = (blk[74u + j] >> (4u * (e / 2u))) & 15u;
      const uint mag = uint(kIQ2SGrid[idx] >> (8u * k)) & 0xFFu;
      return rumlx_raw_grid_val(blk, s, 0.25f, mag, ((blk[34u + 4u * j + e] >> k) & 1u) != 0u);
    }
    case 23u: { // IQ4_XS (256 elems, 136B)
      device const uchar* blk = row + ulong(dim / 256u) * 136u;
      const uint j = (dim % 256u) / 32u, l = dim % 32u;
      const uint high = rumlx_raw_u16(blk, 2u);
      const int ls = int((blk[4u + j / 2u] >> (4u * (j % 2u))) & 15u) |
                     int(((high >> (2u * j)) & 3u) << 4);
      const uchar q = (blk[8u + 16u * j + (l % 16u)] >> (4u * (l / 16u))) & 15u;
      return float(rumlx_raw_half(blk, 0u)) * float(ls - 32) * float(kIQ4NLValues[q]);
    }
    case 29u: { // IQ1_M (256 elems, 56B)
      device const uchar* blk = row + ulong(dim / 256u) * 56u;
      const uint j = (dim % 256u) / 32u, e = (dim % 32u) / 8u, k = dim % 8u;
      const ushort d = (rumlx_raw_u16(blk, 48u) >> 12) |
                       ((rumlx_raw_u16(blk, 50u) >> 8) & 0x00F0u) |
                       ((rumlx_raw_u16(blk, 52u) >> 4) & 0x0F00u) |
                       (rumlx_raw_u16(blk, 54u) & 0xF000u);
      const uint s = (rumlx_raw_u16(blk, 48u + 2u * (j / 2u)) >> (6u * (j % 2u) + 3u * (e / 2u))) & 7u;
      const uint h = blk[32u + 2u * j + e / 2u] >> (4u * (e % 2u));
      const uint idx = blk[4u * j + e] | ((h & 7u) << 8);
      return rumlx_raw_iq1_val(as_type<half>(d), s, idx, k, (h & 8u) != 0u);
    }
    case 39u: { // MXFP4 (32 elems, 17B)
      device const uchar* blk = row + ulong(dim / 32u) * 17u;
      const uint l = dim % 32u, e = blk[0];
      const uchar q = (blk[1u + (l % 16u)] >> (4u * (l / 16u))) & 15u;
      const float scale = as_type<float>(e < 2u ? (0x00200000u << e) : ((e - 1u) << 23));
      return float(kFP4Values[q]) * scale;
    }
    case 40u: { // Native llama.cpp block_nvfp4 (64 elems, 36B: 4 UE4M3 scales + 32B split-half nibbles)
      device const uchar* blk = row + ulong(dim / 64u) * 36u;
      const uint l = dim % 64u;
      const uint s = l / 16u;
      const uint sub = l % 16u;
      const uchar raw_sc = blk[s];
      const uchar sc_byte = (raw_sc == 0x7Fu) ? 0u : (raw_sc & 0x7Fu);
      const float e4m3 = rumlx_decode_e4m3_f32(sc_byte);
      const uchar packed = blk[4u + 8u * s + (sub % 8u)];
      const uchar code = (sub < 8u) ? (packed & 0xFu) : (packed >> 4);
      return (0.5f * e4m3) * float(kFP4Values[code]);
    }
    case 42u: { // Q2_0 (64 elems, 18B)
      device const uchar* blk = row + ulong(dim / 64u) * 18u;
      const uint l = dim % 64u;
      const uchar q = (blk[2u + l / 4u] >> (2u * (l % 4u))) & 3u;
      return float(int(q) - 1) * float(rumlx_raw_half(blk, 0u));
    }
    case 142u: { // PQ2_0 (128 elems, 34B)
      device const uchar* blk = row + ulong(dim / 128u) * 34u;
      const uint l = dim % 128u;
      const uchar q = (blk[2u + l / 4u] >> (2u * (l % 4u))) & 3u;
      return float(int(q) - 1) * float(rumlx_raw_half(blk, 0u));
    }
    default:
      return 0.0f;
  }
}

template <typename OutT>
inline void rumlx_gguf_embed_gather_impl(
    device const uint* tokens,
    device const uchar* table,
    device OutT* output,
    constant RumlxGgufEmbedParams& p,
    uint index) {
  const ulong total = ulong(p.rows) * ulong(p.embed_dim);
  if (ulong(index) >= total) {
    return;
  }
  const uint row = index / p.embed_dim;
  const uint dim = index % p.embed_dim;
  uint tok = tokens[row];
  if (tok >= p.vocab_size) {
    tok = 0u;
  }
  device const uchar* row_ptr = table + ulong(tok) * ulong(p.row_bytes);
  output[index] = OutT(rumlx_decode_native_ggml_elem(row_ptr, dim, kEmbedGgmlType));
}

#define DEFINE_GGUF_EMBED_GATHER_KERNEL(SUFFIX, OUT_T)                         \
  kernel void rumlx_gguf_embed_gather_##SUFFIX(                                \
      device const uint* tokens [[buffer(0)]],                                 \
      device const uchar* table [[buffer(1)]],                                 \
      device OUT_T* output [[buffer(2)]],                                      \
      constant RumlxGgufEmbedParams& p [[buffer(3)]],                          \
      uint index [[thread_position_in_grid]]) {                                \
    rumlx_gguf_embed_gather_impl<OUT_T>(tokens, table, output, p, index);      \
  }

DEFINE_GGUF_EMBED_GATHER_KERNEL(bf16, bfloat)
DEFINE_GGUF_EMBED_GATHER_KERNEL(fp16, half)
DEFINE_GGUF_EMBED_GATHER_KERNEL(f32, float)
#undef DEFINE_GGUF_EMBED_GATHER_KERNEL
