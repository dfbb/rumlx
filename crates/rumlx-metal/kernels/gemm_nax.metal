// Metal 4 NAX & `mpp::tensor_ops` Matrix Multiplication Kernels (`rumlx_nax.metallib`).
// Compiled with `-std=metal4.0 -mmacosx-version-min=26.0` and loaded dynamically whenever the
// runtime FragmentLayout probe succeeds (Apple M5/M6 Consecutive or M1-M4 macOS 26+ Pairs).
//
// Computes C[m, n] = sum_k A[m, k] * W[n, k] (A is [M, K] row-major, W is [N, K] row-major).
//
// HARD ARCHITECTURAL INVARIANT:
//   - Hadamard-256 rotation is NEVER executed in this GEMM epilogue.
//   - Weights are rotated along K at load/conversion time (`hadamard_rotate_weights_i8` / GPU quant).
//   - Activations are rotated along K immediately BEFORE per-row INT8 quantization.
//
// Upgrades included:
//   1. Register-fragment 128x128 NAX INT8 GEMM via `rumlx_nax::mma` (8 SG, K=256 unroll_count(4),
//      zero-bounds-check interior path, Morton 4x4 walk, Consecutive & Pairs layouts).
//   2. Adaptive shape-specialized cooperative tiles: 32x256 (4 SG), 64x256 (8 SG),
//      128x128 (8 SG), 128x256 (16 SG) with `local_scales` threadgroup cache & Morton 4x4 walk.
//   3. Split-K W8A8 NAX GEMM (`32x256` / `64x128`) + `split_k_reduce_{f32,bf16,f16}` for long-K
//      FastH3 layers (`fc2 K=14336`, `out_proj K=7168`).
//   4. Compile-time epilogue specialization (Plain / Bias / GateResidual / LoRA) eliminating
//      per-element runtime branches.
//   5. NAX matrix-unit LoRA epilogue (`matmul2d` / `rumlx_nax::mma` FP32) replacing scalar loops.
//   6. W4A8 grouped `float4` scale caching + typed `{f32, bf16, f16}` outputs.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include "nax.h"
#include "params.h"

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int NAX_TM = 64;
constant constexpr int NAX_TN = 128;
constant constexpr int NAX_NSG = 4;

// Compile-time epilogue specialization modes (eliminates per-element branches on hot paths).
constant constexpr int EPI_PLAIN = 0;
constant constexpr int EPI_BIAS = 1;
constant constexpr int EPI_GATE_RES = 2;
constant constexpr int EPI_GENERAL = 3;

static inline int2 morton_tile_origin(uint3 tgid, uint3 tgs, int tm, int tn) {
    const uint code = tgid.y * tgs.x + tgid.x;
    const uint2 tile = rumlx_nax::morton_decode_compact(code, tgs.y, tgs.x);
    return int2(int(tile.y) * tn, int(tile.x) * tm);
}

template <typename OutT, int EPI_MODE>
static inline void epilogue_store_specialized(float v,
                                              int m,
                                              int n,
                                              device OutT *out,
                                              device const float *bias,
                                              device const uchar *rtype,
                                              device const float *gate,
                                              constant RumlxGemmParams &p) {
    device OutT *dst = out + size_t(m) * size_t(p.c_stride) + size_t(n);
    if constexpr (EPI_MODE == EPI_PLAIN) {
        *dst = OutT(v);
    } else if constexpr (EPI_MODE == EPI_BIAS) {
        *dst = OutT(v + bias[n]);
    } else if constexpr (EPI_MODE == EPI_GATE_RES) {
        if (p.has_bias) {
            v += bias[n];
        }
        if (p.has_gate) {
            const uint rt = uint(rtype[m]);
            v *= gate[size_t(rt) * size_t(p.g_stride) + size_t(n)];
        }
        *dst = OutT(float(*dst) + v);
    } else {
        if (p.has_bias) {
            v += bias[n];
        }
        if (p.has_residual) {
            if (p.has_gate) {
                const uint rt = uint(rtype[m]);
                v *= gate[size_t(rt) * size_t(p.g_stride) + size_t(n)];
            }
            *dst = OutT(float(*dst) + v);
        } else {
            *dst = OutT(v);
        }
    }
}

// ============================================================================
// 2. Adaptive Multi-Tile Cooperative-Tensor W8A8 NAX GEMM
//    Shapes: 32x256 (4 SG), 64x128 (4 SG compat), 64x256 (8 SG),
//            128x128 (8 SG), 128x256 (16 SG)
//    Features: Morton 4x4 walk + `local_scales` TG cache + NAX LoRA epilogue
//    (Register-fragment 128x128 `rumlx_nax::mma` kernels live in `gemm_nax_reg.metal`.)
// ============================================================================

template <typename OutT, int TM, int TN, int NSG, int EPI_MODE>
static inline void gemm_w8a8_tile_impl(device int8_t *a,
                                       device int8_t *w,
                                       device const float *sw,
                                       device const float *sa,
                                       device OutT *out,
                                       device const float *bias,
                                       device const uchar *rtype,
                                       device const float *gate,
                                       device const float *lora_t,
                                       device const float *lora_b,
                                       constant RumlxGemmParams &p,
                                       threadgroup float *local_sa,
                                       threadgroup float *local_sw,
                                       uint3 tgid,
                                       uint3 tgs,
                                       ushort tid) {
    const int2 origin = morton_tile_origin(tgid, tgs, TM, TN);
    const int n0 = origin.x;
    const int m0 = origin.y;
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr uint THREADS = NSG * 32u;
    for (uint i = tid; i < uint(TM); i += THREADS) {
        const int gm = m0 + int(i);
        local_sa[i] = (gm < p.M) ? sa[gm] : 0.0f;
    }
    for (uint i = tid; i < uint(TN); i += THREADS) {
        const int gn = n0 + int(i);
        local_sw[i] = (gn < p.N) ? sw[gn] : 0.0f;
    }

    array<int, 2> a_str = {1, p.a_stride};
    array<int, 2> w_str = {1, p.w_stride};
    tensor<device int8_t, dextents<int, 2>, tensor_inline> A(
        a, dextents<int, 2>(p.K, p.M), a_str);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> W(
        w, dextents<int, 2>(p.K, p.N), w_str);

    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA = A.slice(0, m0);
    auto tW = W.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), int32_t>();
    op.run(tA, tW, acc);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (EPI_MODE == EPI_GENERAL) {
        if (p.has_lora && p.lora_rank > 0) {
            // Compute LoRA term LT[M, R] @ LB[N, R]^T on the NAX matrix units in FP32!
            array<int, 2> lt_str = {1, p.lora_t_stride};
            array<int, 2> lb_str = {1, p.lora_b_stride};
            tensor<device float, dextents<int, 2>, tensor_inline> LT(
                const_cast<device float *>(lora_t), dextents<int, 2>(p.lora_rank, p.M), lt_str);
            tensor<device float, dextents<int, 2>, tensor_inline> LB(
                const_cast<device float *>(lora_b), dextents<int, 2>(p.lora_rank, p.N), lb_str);
            constexpr auto ldesc = matmul2d_descriptor(
                TM, TN, static_cast<int>(dynamic_extent), false, true, true,
                matmul2d_descriptor::mode::multiply);
            matmul2d<ldesc, execution_simdgroups<NSG>> lop;
            auto tLT = LT.slice(0, m0);
            auto tLB = LB.slice(0, n0);
            auto low = lop.template get_destination_cooperative_tensor<decltype(tLT), decltype(tLB), float>();
            lop.run(tLT, tLB, low);

#pragma clang loop unroll(full)
            for (ushort i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const int ln = int(idx[0]);
                const int lm = int(idx[1]);
                const int n = n0 + ln;
                const int m = m0 + lm;
                if (m >= p.M || n >= p.N) continue;
                const float v = fma(low[i], p.lora_scale,
                                    float(acc[i]) * local_sa[lm] * local_sw[ln]);
                epilogue_store_specialized<OutT, EPI_GENERAL>(v, m, n, out, bias, rtype, gate, p);
            }
            return;
        }
    }

#pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int ln = int(idx[0]);
        const int lm = int(idx[1]);
        const int n = n0 + ln;
        const int m = m0 + lm;
        if (m >= p.M || n >= p.N) continue;
        const float v = float(acc[i]) * local_sa[lm] * local_sw[ln];
        epilogue_store_specialized<OutT, EPI_MODE>(v, m, n, out, bias, rtype, gate, p);
    }
}

#define DEFINE_W8A8_TILE_KERNEL(NAME, OUT_T, TM, TN, NSG, EPI)                                     \
    kernel void NAME(device int8_t *a [[buffer(0)]],                                               \
                     device int8_t *w [[buffer(1)]],                                               \
                     device const float *sw [[buffer(2)]],                                         \
                     device const float *sa [[buffer(3)]],                                         \
                     device OUT_T *out [[buffer(4)]],                                              \
                     device const float *bias [[buffer(5)]],                                       \
                     device const uchar *rtype [[buffer(6)]],                                      \
                     device const float *gate [[buffer(7)]],                                       \
                     device const float *lora_t [[buffer(8)]],                                     \
                     device const float *lora_b [[buffer(9)]],                                     \
                     constant RumlxGemmParams &p [[buffer(10)]],                                   \
                     uint3 tgid [[threadgroup_position_in_grid]],                                  \
                     uint3 tgs [[threadgroups_per_grid]],                                          \
                     ushort tid [[thread_index_in_threadgroup]]) {                                 \
        threadgroup float local_sa[TM];                                                            \
        threadgroup float local_sw[TN];                                                            \
        gemm_w8a8_tile_impl<OUT_T, TM, TN, NSG, EPI>(                                              \
            a, w, sw, sa, out, bias, rtype, gate, lora_t, lora_b, p,                               \
            local_sa, local_sw, tgid, tgs, tid);                                                   \
    }

// Backward-compatible 64x128 general entry points + compile-time specialized 64x128 (M5 Max ~100 TOPS peak!)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_f32,  float,  64, 128, 4, EPI_GENERAL)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_f16,  half,   64, 128, 4, EPI_GENERAL)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_bf16, bfloat, 64, 128, 4, EPI_GENERAL)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t64x128_plain_f32,  float,  64, 128, 4, EPI_PLAIN)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t64x128_bias_f32,   float,  64, 128, 4, EPI_BIAS)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t64x128_gate_f32,   float,  64, 128, 4, EPI_GATE_RES)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t64x128_plain_bf16, bfloat, 64, 128, 4, EPI_PLAIN)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t64x128_bias_bf16,  bfloat, 64, 128, 4, EPI_BIAS)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t64x128_gate_bf16,  bfloat, 64, 128, 4, EPI_GATE_RES)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t64x128_plain_f16,  half,   64, 128, 4, EPI_PLAIN)

// 32x256 (4 SG) — optimal for narrow M / small batches
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t32x256_plain_f32,   float,  32, 256, 4, EPI_PLAIN)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t32x256_bias_f32,    float,  32, 256, 4, EPI_BIAS)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t32x256_gate_f32,    float,  32, 256, 4, EPI_GATE_RES)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t32x256_gen_f32,     float,  32, 256, 4, EPI_GENERAL)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t32x256_plain_bf16,  bfloat, 32, 256, 4, EPI_PLAIN)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t32x256_bias_bf16,   bfloat, 32, 256, 4, EPI_BIAS)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t32x256_gate_bf16,   bfloat, 32, 256, 4, EPI_GATE_RES)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t32x256_gen_bf16,    bfloat, 32, 256, 4, EPI_GENERAL)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t32x256_plain_f16,   half,   32, 256, 4, EPI_PLAIN)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t32x256_gen_f16,     half,   32, 256, 4, EPI_GENERAL)

// 64x256 (8 SG) — optimal for wide-N projections (`qkv`, `fc1`)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t64x256_plain_f32,   float,  64, 256, 8, EPI_PLAIN)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t64x256_bias_f32,    float,  64, 256, 8, EPI_BIAS)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t64x256_gate_f32,    float,  64, 256, 8, EPI_GATE_RES)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t64x256_gen_f32,     float,  64, 256, 8, EPI_GENERAL)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t64x256_plain_bf16,  bfloat, 64, 256, 8, EPI_PLAIN)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t64x256_bias_bf16,   bfloat, 64, 256, 8, EPI_BIAS)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t64x256_gate_bf16,   bfloat, 64, 256, 8, EPI_GATE_RES)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t64x256_gen_bf16,    bfloat, 64, 256, 8, EPI_GENERAL)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t64x256_plain_f16,   half,   64, 256, 8, EPI_PLAIN)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t64x256_gen_f16,     half,   64, 256, 8, EPI_GENERAL)

// 128x128 (8 SG) — balanced square tile
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x128_plain_f32,  float,  128, 128, 8, EPI_PLAIN)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x128_bias_f32,   float,  128, 128, 8, EPI_BIAS)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x128_gate_f32,   float,  128, 128, 8, EPI_GATE_RES)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x128_gen_f32,    float,  128, 128, 8, EPI_GENERAL)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x128_plain_bf16, bfloat, 128, 128, 8, EPI_PLAIN)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x128_bias_bf16,  bfloat, 128, 128, 8, EPI_BIAS)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x128_gate_bf16,  bfloat, 128, 128, 8, EPI_GATE_RES)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x128_gen_bf16,   bfloat, 128, 128, 8, EPI_GENERAL)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x128_plain_f16,  half,   128, 128, 8, EPI_PLAIN)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x128_gen_f16,    half,   128, 128, 8, EPI_GENERAL)

// 128x256 (16 SG) — maximum NAX compute density for large M, N, K
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x256_plain_f32,  float,  128, 256, 16, EPI_PLAIN)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x256_bias_f32,   float,  128, 256, 16, EPI_BIAS)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x256_gate_f32,   float,  128, 256, 16, EPI_GATE_RES)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x256_gen_f32,    float,  128, 256, 16, EPI_GENERAL)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x256_plain_bf16, bfloat, 128, 256, 16, EPI_PLAIN)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x256_bias_bf16,  bfloat, 128, 256, 16, EPI_BIAS)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x256_gate_bf16,  bfloat, 128, 256, 16, EPI_GATE_RES)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x256_gen_bf16,   bfloat, 128, 256, 16, EPI_GENERAL)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x256_plain_f16,  half,   128, 256, 16, EPI_PLAIN)
DEFINE_W8A8_TILE_KERNEL(gemm_w8a8_nax_t128x256_gen_f16,    half,   128, 256, 16, EPI_GENERAL)

// ============================================================================
// 3. Split-K W8A8 NAX GEMM + `split_k_reduce_{f32,bf16,f16}`
//    Targets long-K FastH3 layers: `fc2 (K=14336)` & `out_proj (K=7168)`.
// ============================================================================

template <int TM, int TN, int NSG>
static inline void gemm_w8a8_splitk_impl(device int8_t *a,
                                         device int8_t *w,
                                         device float *partial,
                                         constant RumlxSplitKGemmParams &p,
                                         uint3 tgid,
                                         uint3 tgs) {
    const int split_idx = int(tgid.z);
    if (split_idx >= p.k_splits) return;

    const int k_start = split_idx * p.k_per_split;
    if (k_start >= p.K) return;
    const int k_len = min(p.k_per_split, p.K - k_start);

    const uint code = tgid.y * tgs.x + tgid.x;
    const uint2 tile = rumlx_nax::morton_decode_compact(code, tgs.y, tgs.x);
    const int n0 = int(tile.y) * TN;
    const int m0 = int(tile.x) * TM;
    if (m0 >= p.M || n0 >= p.N) return;

    array<int, 2> a_str = {1, p.a_stride};
    array<int, 2> w_str = {1, p.w_stride};
    tensor<device int8_t, dextents<int, 2>, tensor_inline> A(
        a + k_start, dextents<int, 2>(k_len, p.M), a_str);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> W(
        w + k_start, dextents<int, 2>(k_len, p.N), w_str);

    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA = A.slice(0, m0);
    auto tW = W.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), int32_t>();
    op.run(tA, tW, acc);

    device float *dst_split = partial + size_t(split_idx) * size_t(p.M) * size_t(p.N);
#pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + int(idx[0]);
        const int m = m0 + int(idx[1]);
        if (m < p.M && n < p.N) {
            dst_split[size_t(m) * size_t(p.N) + size_t(n)] = float(acc[i]);
        }
    }
}

kernel void gemm_w8a8_nax_splitk_t32x256(device int8_t *a [[buffer(0)]],
                                         device int8_t *w [[buffer(1)]],
                                         device float *partial [[buffer(2)]],
                                         constant RumlxSplitKGemmParams &p [[buffer(3)]],
                                         uint3 tgid [[threadgroup_position_in_grid]],
                                         uint3 tgs [[threadgroups_per_grid]]) {
    gemm_w8a8_splitk_impl<32, 256, 4>(a, w, partial, p, tgid, tgs);
}

kernel void gemm_w8a8_nax_splitk_t64x128(device int8_t *a [[buffer(0)]],
                                         device int8_t *w [[buffer(1)]],
                                         device float *partial [[buffer(2)]],
                                         constant RumlxSplitKGemmParams &p [[buffer(3)]],
                                         uint3 tgid [[threadgroup_position_in_grid]],
                                         uint3 tgs [[threadgroups_per_grid]]) {
    gemm_w8a8_splitk_impl<64, 128, 4>(a, w, partial, p, tgid, tgs);
}

template <typename OutT>
static inline void split_k_reduce_impl(device const float *partial,
                                       device const float *sw,
                                       device const float *sa,
                                       device OutT *out,
                                       device const float *bias,
                                       device const uchar *rtype,
                                       device const float *gate,
                                       constant RumlxSplitKReduceParams &p,
                                       uint2 gid) {
    const int n = int(gid.x);
    const int m = int(gid.y);
    if (n >= p.N || m >= p.M) return;

    const size_t plane = size_t(p.M) * size_t(p.N);
    const size_t elem = size_t(m) * size_t(p.N) + size_t(n);
    float sum = 0.0f;
    for (int s = 0; s < p.k_splits; ++s) {
        sum += partial[size_t(s) * plane + elem];
    }
    if (p.apply_scales) {
        sum *= sa[m] * sw[n];
    }
    if (p.has_bias) {
        sum += bias[n];
    }
    device OutT *dst = out + size_t(m) * size_t(p.c_stride) + size_t(n);
    if (p.has_residual) {
        if (p.has_gate) {
            const uint rt = uint(rtype[m]);
            sum *= gate[size_t(rt) * size_t(p.g_stride) + size_t(n)];
        }
        *dst = OutT(float(*dst) + sum);
    } else {
        *dst = OutT(sum);
    }
}

kernel void split_k_reduce_f32(device const float *partial [[buffer(0)]],
                               device const float *sw [[buffer(1)]],
                               device const float *sa [[buffer(2)]],
                               device float *out [[buffer(3)]],
                               device const float *bias [[buffer(4)]],
                               device const uchar *rtype [[buffer(5)]],
                               device const float *gate [[buffer(6)]],
                               constant RumlxSplitKReduceParams &p [[buffer(7)]],
                               uint2 gid [[thread_position_in_grid]]) {
    split_k_reduce_impl<float>(partial, sw, sa, out, bias, rtype, gate, p, gid);
}

kernel void split_k_reduce_bf16(device const float *partial [[buffer(0)]],
                                device const float *sw [[buffer(1)]],
                                device const float *sa [[buffer(2)]],
                                device bfloat *out [[buffer(3)]],
                                device const float *bias [[buffer(4)]],
                                device const uchar *rtype [[buffer(5)]],
                                device const float *gate [[buffer(6)]],
                                constant RumlxSplitKReduceParams &p [[buffer(7)]],
                                uint2 gid [[thread_position_in_grid]]) {
    split_k_reduce_impl<bfloat>(partial, sw, sa, out, bias, rtype, gate, p, gid);
}

kernel void split_k_reduce_f16(device const float *partial [[buffer(0)]],
                               device const float *sw [[buffer(1)]],
                               device const float *sa [[buffer(2)]],
                               device half *out [[buffer(3)]],
                               device const float *bias [[buffer(4)]],
                               device const uchar *rtype [[buffer(5)]],
                               device const float *gate [[buffer(6)]],
                               constant RumlxSplitKReduceParams &p [[buffer(7)]],
                               uint2 gid [[thread_position_in_grid]]) {
    split_k_reduce_impl<half>(partial, sw, sa, out, bias, rtype, gate, p, gid);
}

// ============================================================================
// 4. W4A8 NAX GEMM (Per-Row & Grouped G=128 with `float4` Local Scale Cache,
//    Morton 4x4 walk, NAX LoRA epilogue, and `{f32, bf16, f16}` outputs)
// ============================================================================

template <typename OutT>
static inline void gemm_w4a8_nax_impl(device int8_t *a,
                                      device uchar *w,
                                      device const float *sw,
                                      device const float *sa,
                                      device OutT *out,
                                      device const float *bias,
                                      device const uchar *rtype,
                                      device const float *gate,
                                      device const float *lora_t,
                                      device const float *lora_b,
                                      constant RumlxGemmParams &p,
                                      threadgroup float *local_sa,
                                      threadgroup float *local_sw,
                                      uint3 tgid,
                                      uint3 tgs,
                                      ushort tid) {
    const int2 origin = morton_tile_origin(tgid, tgs, NAX_TM, NAX_TN);
    const int n0 = origin.x;
    const int m0 = origin.y;
    if (m0 >= p.M || n0 >= p.N) return;

    if (tid < NAX_TM) {
        const int gm = m0 + int(tid);
        local_sa[tid] = (gm < p.M) ? sa[gm] : 0.0f;
    }

#if defined(__HAVE_INT4B_FORMAT_TYPE__)
    array<int, 2> a_str = {1, p.a_stride};
    array<int, 2> w_str = {1, p.w_stride};
    tensor<device int8_t, dextents<int, 2>, tensor_inline> A(
        a, dextents<int, 2>(p.K, p.M), a_str);
    tensor<device int4b_format, dextents<int, 2>, tensor_inline> W(
        w, dextents<int, 2>(p.K, p.N), w_str);

    constexpr auto desc_g = matmul2d_descriptor(
        NAX_TM, NAX_TN, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_full = matmul2d_descriptor(
        NAX_TM, NAX_TN, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);

    if (p.groups > 1) {
        constexpr int G = 128;
        matmul2d<desc_g, execution_simdgroups<NAX_NSG>> op;
        auto tA0 = A.slice<G, NAX_TM>(0, m0);
        auto tW0 = W.slice<G, NAX_TN>(0, n0);
        auto part = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), int32_t>();
        auto acc = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
#pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }
        const bool aligned_n = (n0 + NAX_TN <= p.N) && ((n0 & 3) == 0);
        for (int g = 0; g < p.groups; ++g) {
            const device float *sg = sw + size_t(g) * size_t(p.N);
            if (aligned_n && tid < (NAX_TN / 4)) {
                ((threadgroup float4 *)local_sw)[tid] = *(const device float4 *)(sg + n0 + int(tid) * 4);
            } else if (!aligned_n && tid < NAX_TN) {
                const int gn = n0 + int(tid);
                local_sw[tid] = (gn < p.N) ? sg[gn] : 0.0f;
            }
            auto tA = A.slice<G, NAX_TM>(g * G, m0);
            auto tW = W.slice<G, NAX_TN>(g * G, n0);
            op.run(tA, tW, part);
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (ushort i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                acc[i] = fma(float(part[i]), local_sw[uint(idx[0])], acc[i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (p.has_lora && p.lora_rank > 0) {
            array<int, 2> lt_str = {1, p.lora_t_stride};
            array<int, 2> lb_str = {1, p.lora_b_stride};
            tensor<device float, dextents<int, 2>, tensor_inline> LT(
                const_cast<device float *>(lora_t), dextents<int, 2>(p.lora_rank, p.M), lt_str);
            tensor<device float, dextents<int, 2>, tensor_inline> LB(
                const_cast<device float *>(lora_b), dextents<int, 2>(p.lora_rank, p.N), lb_str);
            matmul2d<desc_full, execution_simdgroups<NAX_NSG>> lop;
            auto tLT = LT.slice(0, m0);
            auto tLB = LB.slice(0, n0);
            auto low = lop.template get_destination_cooperative_tensor<decltype(tLT), decltype(tLB), float>();
            lop.run(tLT, tLB, low);
#pragma clang loop unroll(full)
            for (ushort i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const int n = n0 + int(idx[0]);
                const int m = m0 + int(idx[1]);
                if (m >= p.M || n >= p.N) continue;
                const float v = fma(low[i], p.lora_scale, acc[i] * local_sa[uint(idx[1])]);
                epilogue_store_specialized<OutT, EPI_GENERAL>(v, m, n, out, bias, rtype, gate, p);
            }
            return;
        }

#pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m >= p.M || n >= p.N) continue;
            const float v = acc[i] * local_sa[uint(idx[1])];
            epilogue_store_specialized<OutT, EPI_GENERAL>(v, m, n, out, bias, rtype, gate, p);
        }
    } else {
        if (tid < NAX_TN) {
            const int gn = n0 + int(tid);
            local_sw[tid] = (gn < p.N) ? sw[gn] : 0.0f;
        }
        matmul2d<desc_full, execution_simdgroups<NAX_NSG>> op;
        auto tA = A.slice(0, m0);
        auto tW = W.slice(0, n0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), int32_t>();
        op.run(tA, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (p.has_lora && p.lora_rank > 0) {
            array<int, 2> lt_str = {1, p.lora_t_stride};
            array<int, 2> lb_str = {1, p.lora_b_stride};
            tensor<device float, dextents<int, 2>, tensor_inline> LT(
                const_cast<device float *>(lora_t), dextents<int, 2>(p.lora_rank, p.M), lt_str);
            tensor<device float, dextents<int, 2>, tensor_inline> LB(
                const_cast<device float *>(lora_b), dextents<int, 2>(p.lora_rank, p.N), lb_str);
            matmul2d<desc_full, execution_simdgroups<NAX_NSG>> lop;
            auto tLT = LT.slice(0, m0);
            auto tLB = LB.slice(0, n0);
            auto low = lop.template get_destination_cooperative_tensor<decltype(tLT), decltype(tLB), float>();
            lop.run(tLT, tLB, low);
#pragma clang loop unroll(full)
            for (ushort i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const int n = n0 + int(idx[0]);
                const int m = m0 + int(idx[1]);
                if (m >= p.M || n >= p.N) continue;
                const float v = fma(low[i], p.lora_scale,
                                    float(acc[i]) * local_sa[uint(idx[1])] * local_sw[uint(idx[0])]);
                epilogue_store_specialized<OutT, EPI_GENERAL>(v, m, n, out, bias, rtype, gate, p);
            }
            return;
        }

#pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m >= p.M || n >= p.N) continue;
            const float v = float(acc[i]) * local_sa[uint(idx[1])] * local_sw[uint(idx[0])];
            epilogue_store_specialized<OutT, EPI_GENERAL>(v, m, n, out, bias, rtype, gate, p);
        }
    }
#else
    constexpr int BK = 128;
    threadgroup int8_t w_tg[NAX_TN * BK];

    array<int, 2> a_str = {1, p.a_stride};
    array<int, 2> w_tg_str = {1, BK};
    tensor<device int8_t, dextents<int, 2>, tensor_inline> A(
        a, dextents<int, 2>(p.K, p.M), a_str);
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> Wtg(
        w_tg, dextents<int, 2>(BK, NAX_TN), w_tg_str);

    constexpr auto desc = matmul2d_descriptor(
        NAX_TM, NAX_TN, BK, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NAX_NSG>> op;

    auto tA0 = A.slice<BK, NAX_TM>(0, m0);
    auto tW0 = Wtg.slice<BK, NAX_TN>(0, 0);
    auto part = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), int32_t>();
    auto acc = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
#pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const int n_chunks = (p.K + BK - 1) / BK;
    const int packed_stride = p.w_stride / 2;
    for (int g = 0; g < n_chunks; ++g) {
        const int k0 = g * BK;
        for (int idx = int(tid); idx < NAX_TN * (BK / 2); idx += NAX_NSG * 32) {
            const int rn = idx / (BK / 2);
            const int kb = idx % (BK / 2);
            const int gn = n0 + rn;
            const int gk = k0 + kb * 2;
            int8_t lo = 0, hi = 0;
            if (gn < p.N && gk < p.K) {
                const uchar packed = w[size_t(gn) * size_t(packed_stride) + size_t(gk / 2)];
                int l = int(packed & 0x0Fu);
                int h = int(packed >> 4);
                lo = int8_t(l >= 8 ? l - 16 : l);
                hi = (gk + 1 < p.K) ? int8_t(h >= 8 ? h - 16 : h) : int8_t(0);
            }
            w_tg[rn * BK + kb * 2] = lo;
            w_tg[rn * BK + kb * 2 + 1] = hi;
        }
        if (p.groups > 1 && tid < NAX_TN) {
            const int gn = n0 + int(tid);
            local_sw[tid] = (gn < p.N) ? sw[size_t(g) * size_t(p.N) + size_t(gn)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = A.slice<BK, NAX_TM>(k0, m0);
        op.run(tA, tW0, part);
        if (p.groups > 1) {
#pragma clang loop unroll(full)
            for (ushort i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                acc[i] = fma(float(part[i]), local_sw[uint(idx[0])], acc[i]);
            }
        } else {
#pragma clang loop unroll(full)
            for (ushort i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) acc[i] += float(part[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.groups <= 1 && tid < NAX_TN) {
        const int gn = n0 + int(tid);
        local_sw[tid] = (gn < p.N) ? sw[gn] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.has_lora && p.lora_rank > 0) {
        array<int, 2> lt_str = {1, p.lora_t_stride};
        array<int, 2> lb_str = {1, p.lora_b_stride};
        tensor<device float, dextents<int, 2>, tensor_inline> LT(
            const_cast<device float *>(lora_t), dextents<int, 2>(p.lora_rank, p.M), lt_str);
        tensor<device float, dextents<int, 2>, tensor_inline> LB(
            const_cast<device float *>(lora_b), dextents<int, 2>(p.lora_rank, p.N), lb_str);
        constexpr auto ldesc = matmul2d_descriptor(
            NAX_TM, NAX_TN, static_cast<int>(dynamic_extent), false, true, true,
            matmul2d_descriptor::mode::multiply);
        matmul2d<ldesc, execution_simdgroups<NAX_NSG>> lop;
        auto tLT = LT.slice(0, m0);
        auto tLB = LB.slice(0, n0);
        auto low = lop.get_destination_cooperative_tensor<decltype(tLT), decltype(tLB), float>();
        lop.run(tLT, tLB, low);
#pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m >= p.M || n >= p.N) continue;
            const float base_v = (p.groups > 1)
                                     ? (acc[i] * local_sa[uint(idx[1])])
                                     : (acc[i] * local_sa[uint(idx[1])] * local_sw[uint(idx[0])]);
            const float v = fma(low[i], p.lora_scale, base_v);
            epilogue_store_specialized<OutT, EPI_GENERAL>(v, m, n, out, bias, rtype, gate, p);
        }
        return;
    }

#pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + int(idx[0]);
        const int m = m0 + int(idx[1]);
        if (m >= p.M || n >= p.N) continue;
        const float v = (p.groups > 1)
                            ? (acc[i] * local_sa[uint(idx[1])])
                            : (acc[i] * local_sa[uint(idx[1])] * local_sw[uint(idx[0])]);
        epilogue_store_specialized<OutT, EPI_GENERAL>(v, m, n, out, bias, rtype, gate, p);
    }
#endif
}

#define DEFINE_W4A8_KERNEL(NAME, OUT_T)                                                            \
    kernel void NAME(device int8_t *a [[buffer(0)]],                                               \
                     device uchar *w [[buffer(1)]],                                                \
                     device const float *sw [[buffer(2)]],                                         \
                     device const float *sa [[buffer(3)]],                                         \
                     device OUT_T *out [[buffer(4)]],                                              \
                     device const float *bias [[buffer(5)]],                                       \
                     device const uchar *rtype [[buffer(6)]],                                      \
                     device const float *gate [[buffer(7)]],                                       \
                     device const float *lora_t [[buffer(8)]],                                     \
                     device const float *lora_b [[buffer(9)]],                                     \
                     constant RumlxGemmParams &p [[buffer(10)]],                                   \
                     uint3 tgid [[threadgroup_position_in_grid]],                                  \
                     uint3 tgs [[threadgroups_per_grid]],                                          \
                     ushort tid [[thread_index_in_threadgroup]]) {                                 \
        threadgroup float local_sa[NAX_TM];                                                        \
        threadgroup float local_sw[NAX_TN];                                                        \
        gemm_w4a8_nax_impl<OUT_T>(                                                                 \
            a, w, sw, sa, out, bias, rtype, gate, lora_t, lora_b, p,                               \
            local_sa, local_sw, tgid, tgs, tid);                                                   \
    }

DEFINE_W4A8_KERNEL(gemm_w4a8_nax_f32,  float)
DEFINE_W4A8_KERNEL(gemm_w4a8_nax_bf16, bfloat)
DEFINE_W4A8_KERNEL(gemm_w4a8_nax_f16,  half)

// ============================================================================
// 5. BF16 NAX GEMM (Morton 4x4 walk + Adaptive Tiles + NAX LoRA + Specialized Epilogues)
// ============================================================================

template <typename OutT, int TM, int TN, int NSG, int EPI_MODE>
static inline void gemm_bf16_tile_impl(device bfloat *a,
                                       device bfloat *w,
                                       device OutT *out,
                                       device const float *bias,
                                       device const uchar *rtype,
                                       device const float *gate,
                                       device const float *lora_t,
                                       device const float *lora_b,
                                       constant RumlxGemmParams &p,
                                       uint3 tgid,
                                       uint3 tgs) {
    const int2 origin = morton_tile_origin(tgid, tgs, TM, TN);
    const int n0 = origin.x;
    const int m0 = origin.y;
    if (m0 >= p.M || n0 >= p.N) return;

    array<int, 2> a_str = {1, p.a_stride};
    array<int, 2> w_str = {1, p.w_stride};
    tensor<device bfloat, dextents<int, 2>, tensor_inline> A(
        a, dextents<int, 2>(p.K, p.M), a_str);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> W(
        w, dextents<int, 2>(p.K, p.N), w_str);

    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA = A.slice(0, m0);
    auto tW = W.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    op.run(tA, tW, acc);

    if constexpr (EPI_MODE == EPI_GENERAL) {
        if (p.has_lora && p.lora_rank > 0) {
            array<int, 2> lt_str = {1, p.lora_t_stride};
            array<int, 2> lb_str = {1, p.lora_b_stride};
            tensor<device float, dextents<int, 2>, tensor_inline> LT(
                const_cast<device float *>(lora_t), dextents<int, 2>(p.lora_rank, p.M), lt_str);
            tensor<device float, dextents<int, 2>, tensor_inline> LB(
                const_cast<device float *>(lora_b), dextents<int, 2>(p.lora_rank, p.N), lb_str);
            matmul2d<desc, execution_simdgroups<NSG>> lop;
            auto tLT = LT.slice(0, m0);
            auto tLB = LB.slice(0, n0);
            auto low = lop.template get_destination_cooperative_tensor<decltype(tLT), decltype(tLB), float>();
            lop.run(tLT, tLB, low);
#pragma clang loop unroll(full)
            for (ushort i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const int n = n0 + int(idx[0]);
                const int m = m0 + int(idx[1]);
                if (m >= p.M || n >= p.N) continue;
                const float v = fma(low[i], p.lora_scale, acc[i]);
                epilogue_store_specialized<OutT, EPI_GENERAL>(v, m, n, out, bias, rtype, gate, p);
            }
            return;
        }
    }

#pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + int(idx[0]);
        const int m = m0 + int(idx[1]);
        if (m >= p.M || n >= p.N) continue;
        epilogue_store_specialized<OutT, EPI_MODE>(acc[i], m, n, out, bias, rtype, gate, p);
    }
}

#define DEFINE_BF16_TILE_KERNEL(NAME, OUT_T, TM, TN, NSG, EPI)                                     \
    kernel void NAME(device bfloat *a [[buffer(0)]],                                               \
                     device bfloat *w [[buffer(1)]],                                               \
                     device OUT_T *out [[buffer(2)]],                                              \
                     device const float *bias [[buffer(3)]],                                       \
                     device const uchar *rtype [[buffer(4)]],                                      \
                     device const float *gate [[buffer(5)]],                                       \
                     device const float *lora_t [[buffer(6)]],                                     \
                     device const float *lora_b [[buffer(7)]],                                     \
                     constant RumlxGemmParams &p [[buffer(8)]],                                    \
                     uint3 tgid [[threadgroup_position_in_grid]],                                  \
                     uint3 tgs [[threadgroups_per_grid]]) {                                        \
        gemm_bf16_tile_impl<OUT_T, TM, TN, NSG, EPI>(                                              \
            a, w, out, bias, rtype, gate, lora_t, lora_b, p, tgid, tgs);                           \
    }

// Backward-compatible 64x128 entry points (called directly by `rumlx-video/src/modulation.rs`!)
DEFINE_BF16_TILE_KERNEL(gemm_bf16_nax_f32,  float,  64, 128, 4, EPI_GENERAL)
DEFINE_BF16_TILE_KERNEL(gemm_bf16_nax_f16,  half,   64, 128, 4, EPI_GENERAL)
DEFINE_BF16_TILE_KERNEL(gemm_bf16_nax_bf16, bfloat, 64, 128, 4, EPI_GENERAL)

// Adaptive larger BF16 tiles for DiT / VideoVAE / TextEncoder
DEFINE_BF16_TILE_KERNEL(gemm_bf16_nax_t128x128_plain_f32,  float,  128, 128, 8, EPI_PLAIN)
DEFINE_BF16_TILE_KERNEL(gemm_bf16_nax_t128x128_gen_f32,    float,  128, 128, 8, EPI_GENERAL)
DEFINE_BF16_TILE_KERNEL(gemm_bf16_nax_t128x128_plain_bf16, bfloat, 128, 128, 8, EPI_PLAIN)
DEFINE_BF16_TILE_KERNEL(gemm_bf16_nax_t128x128_gen_bf16,   bfloat, 128, 128, 8, EPI_GENERAL)
DEFINE_BF16_TILE_KERNEL(gemm_bf16_nax_t128x128_plain_f16,  half,   128, 128, 8, EPI_PLAIN)
DEFINE_BF16_TILE_KERNEL(gemm_bf16_nax_t128x128_gen_f16,    half,   128, 128, 8, EPI_GENERAL)

DEFINE_BF16_TILE_KERNEL(gemm_bf16_nax_t64x256_plain_f32,   float,   64, 256, 8, EPI_PLAIN)
DEFINE_BF16_TILE_KERNEL(gemm_bf16_nax_t64x256_gen_f32,     float,   64, 256, 8, EPI_GENERAL)
DEFINE_BF16_TILE_KERNEL(gemm_bf16_nax_t64x256_plain_bf16,  bfloat,  64, 256, 8, EPI_PLAIN)
DEFINE_BF16_TILE_KERNEL(gemm_bf16_nax_t64x256_gen_bf16,    bfloat,  64, 256, 8, EPI_GENERAL)
