// Metal 4.0 NAX segmented 16-row single-expert GGUF MoE kernel compiled offline
// into `rumlx_mlx_nax.metallib` (`-std=metal4.0 -mmacosx-version-min=26.2`, M5/M6 ONLY).
//
// IRON RULE: Strictly uses PLURAL `execution_simdgroups<4>` (NEVER singular
// `execution_simdgroup`) for offline `.air -> .metallib` compilation.
// Binds zero-copy 1-expert views (`GgufOneExpertViews`) to shrink MLX `data_size()`
// and bypass MLX's 50 MiB command-buffer auto-flush cap on 512-expert banks.

#pragma clang fp reassociate(off)
#include "gguf_quant_formats.h"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant uint kGgufFmt [[function_constant(0)]];
constant bool kUseRowMap [[function_constant(2)]];

template <typename StageActT>
struct MoeGgufNaxShared {
  half2 table[kQuantPairTableEntries];
  StageActT a_stage[16 * 32];
  half b_stage[64 * 32];
  float col_parts[2 * 2 * 64];
};

template <typename ActT, typename StageActT>
inline void rumlx_moe_gguf_nax_impl(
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
    threadgroup MoeGgufNaxShared<StageActT>& shared) {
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
  const uint groups = K / 32u;

  device const uchar* ew0 = p0_view + ulong(desc.expert) * p.expert_stride_p0;
  device const uchar* ew1 = p1_view + ulong(desc.expert) * p.expert_stride_p1;
  device const uchar* emeta = meta_view + ulong(desc.expert) * p.expert_stride_meta;

  const auto row_ptr = [&](uint r) -> device const ActT* {
    const uint src_r = kUseRowMap ? row_map[desc.first_row + r] : (desc.first_row + r);
    const uint clamped = min(src_r, p.x_rows - 1u);
    return input + ulong(clamped) * K;
  };

  // Uniform branch across the entire threadgroup: 1..=2 live rows run the
  // register-resident column tile (matching Splash `moe_gguf_expert_tile.h`);
  // 3..=16 live rows run the Metal 4.0 NAX 16x64x32 `execution_simdgroups<4>` matmul2d.
  if (live_rows <= 2u) {
    const uint half_idx = sg & 1u;
    const uint part_idx = sg >> 1;
    const uint col = n0 + half_idx * 32u + lane;
    const uint first = (part_idx * groups) / 2u;
    const uint last = ((part_idx + 1u) * groups) / 2u;
    float sums[2];
    quant_format_switch(kGgufFmt, [&](auto f) {
      typedef decltype(f) F;
      quant_pair_table<F>(shared.table, tid, 128u);
      rumlx_column_dot_rows<F, ActT, 2>(
          row_ptr, live_rows, K, ew0, ew1, emeta, col, first, last, shared.table, sums);
    });
    shared.col_parts[part_idx * 128u + 0u * 64u + half_idx * 32u + lane] = sums[0];
    shared.col_parts[part_idx * 128u + 1u * 64u + half_idx * 32u + lane] = sums[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part_idx == 0u && col < N) {
      for (uint r = 0u; r < live_rows; ++r) {
        const float v = shared.col_parts[0u * 128u + r * 64u + half_idx * 32u + lane] +
                        shared.col_parts[1u * 128u + r * 64u + half_idx * 32u + lane];
        output[ulong(desc.first_row + r) * N + col] = ActT(v);
      }
    }
    return;
  }

  tensor<threadgroup StageActT, dextents<int, 2>, tensor_inline> tA(
      shared.a_stage, dextents<int, 2>{32, 16}, array<int, 2>{1, 32});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB(
      shared.b_stage, dextents<int, 2>{32, 64}, array<int, 2>{1, 32});

  constexpr auto mat_desc = matmul2d_descriptor(
      16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<mat_desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  quant_format_switch(kGgufFmt, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, 128u);

    const uint units = groups / F::MetaGroups;
    const uint plane_tile = n0 / QUANT_TILE_ROWS;
    const uint plane_col = tid;
    device const uchar* tw0 = ew0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_col) * F::P0;
    device const uchar* tw1 = ew1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_col) * F::P1;
    device const uchar* tmeta =
        emeta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_col) * F::MetaBytes;

    for (uint g = 0u; g < groups; ++g) {
#pragma unroll
      for (uint it = 0u; it < 4u; ++it) {
        const uint idx = tid + it * 128u;
        const uint r = idx >> 5;
        const uint k = idx & 31u;
        StageActT v = StageActT(0.0f);
        if (r < live_rows) {
          v = StageActT(float(row_ptr(r)[ulong(g) * 32u + k]));
        }
        shared.a_stage[idx] = v;
      }

      if (tid < 64u) {
        typename F::Payload pw = F::load(
            tw0 + ulong(g) * QUANT_TILE_ROWS * F::P0,
            tw1 + ulong(g) * QUANT_TILE_ROWS * F::P1);
        typename F::Meta pm =
            F::loadMeta(tmeta + ulong(g / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
        dequant32<F>(pw, pm, ushort(g % F::MetaGroups), shared.table, shared.b_stage + tid * 32u);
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
      output[ulong(desc.first_row + row) * N + (n0 + col)] = ActT(float(acc[i]));
    }
  }
}

#define DEFINE_MOE_GGUF_NAX_KERNEL(SUFFIX, ACT_T, STAGE_T)                     \
  kernel void rumlx_moe_gguf_nax_##SUFFIX(                                     \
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
    threadgroup MoeGgufNaxShared<STAGE_T> shared;                              \
    rumlx_moe_gguf_nax_impl<ACT_T, STAGE_T>(                                   \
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

DEFINE_MOE_GGUF_NAX_KERNEL(bf16, bfloat, bfloat)
DEFINE_MOE_GGUF_NAX_KERNEL(fp16, half, half)
DEFINE_MOE_GGUF_NAX_KERNEL(f32, float, half)
#undef DEFINE_MOE_GGUF_NAX_KERNEL
