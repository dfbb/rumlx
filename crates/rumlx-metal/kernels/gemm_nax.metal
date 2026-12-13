// Metal 4 NAX Matrix Multiplication Kernels (`rumlx_nax.metallib`).
// Compiled with `-std=metal4.0 -mmacosx-version-min=26.0` and loaded ONLY when
// `has_metal4_nax == true` (Apple M5/M6+ with Metal 4 Neural Accelerators).
//
// Computes C[m, n] = sum_k A[m, k] * W[n, k] (A is [M, K] row-major, W is [N, K] row-major).
//
// HARD ARCHITECTURAL INVARIANT:
//   - Hadamard-256 rotation is NEVER executed in this GEMM epilogue.
//   - Weights are rotated along K at load/conversion time (`hadamard_rotate_weights_i8`).
//   - Activations are rotated along K immediately BEFORE per-row INT8 quantization in the
//     producing kernel (`hadamard_rotate_quant_i8` / `rms_norm_mod_hadamard_quant_i8`).
//   - This epilogue performs ONLY dequantization scaling (`sa[m] * sw[n]`), optional bias,
//     optional LoRA low-rank accumulation, and optional gated residual addition.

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
constant constexpr int NAX_SWZ = 4;

static inline int2 swizzle_tile(uint3 tgid, uint3 tgs) {
    const int nt = int(tgs.x);
    const int mt = int(tgs.y);
    const int t = int(tgid.y) * nt + int(tgid.x);
    const int band = t / (NAX_SWZ * nt);
    const int rows = min(NAX_SWZ, mt - band * NAX_SWZ);
    const int in_band = t - band * NAX_SWZ * nt;
    const int m_tile = band * NAX_SWZ + (in_band % rows);
    const int n_tile = in_band / rows;
    return int2(n_tile * NAX_TN, m_tile * NAX_TM);
}

template <typename OutT>
static inline void epilogue_store_scalar(float v,
                                         int m,
                                         int n,
                                         device OutT *out,
                                         device const float *bias,
                                         device const uchar *rtype,
                                         device const float *gate,
                                         device const float *lora_t,
                                         device const float *lora_b,
                                         constant RumlxGemmParams &p) {
    if (p.has_bias) {
        v += bias[n];
    }
    if (p.has_lora && p.lora_rank > 0) {
        const device float *lt = lora_t + size_t(m) * size_t(p.lora_t_stride);
        const device float *lb = lora_b + size_t(n) * size_t(p.lora_b_stride);
        float lr_acc = 0.0f;
        for (int r = 0; r < p.lora_rank; ++r) {
            lr_acc = fma(lt[r], lb[r], lr_acc);
        }
        v += lr_acc * p.lora_scale;
    }
    device OutT *dst = out + size_t(m) * size_t(p.c_stride) + size_t(n);
    if (p.has_residual) {
        float scaled = v;
        if (p.has_gate) {
            const uint rt = uint(rtype[m]);
            scaled *= gate[size_t(rt) * size_t(p.g_stride) + size_t(n)];
        }
        *dst = OutT(float(*dst) + scaled);
    } else {
        *dst = OutT(v);
    }
}

template <typename OutT>
static inline void gemm_w8a8_nax_impl(device int8_t *a,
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
                                      uint3 tgid,
                                      uint3 tgs) {
    const int2 origin = swizzle_tile(tgid, tgs);
    const int n0 = origin.x;
    const int m0 = origin.y;
    if (m0 >= p.M || n0 >= p.N) return;

    array<int, 2> a_str = {1, p.a_stride};
    array<int, 2> w_str = {1, p.w_stride};
    tensor<device int8_t, dextents<int, 2>, tensor_inline> A(
        a, dextents<int, 2>(p.K, p.M), a_str);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> W(
        w, dextents<int, 2>(p.K, p.N), w_str);

    constexpr auto desc = matmul2d_descriptor(
        NAX_TM,
        NAX_TN,
        static_cast<int>(dynamic_extent),
        false,
        true,
        true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NAX_NSG>> op;

    auto tA = A.slice(0, m0);
    auto tW = W.slice(0, n0);
    auto acc = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), int32_t>();
    op.run(tA, tW, acc);

#pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i); // {col, row} in tile
        const int n = n0 + int(idx[0]);
        const int m = m0 + int(idx[1]);
        if (m >= p.M || n >= p.N) continue;
        const float v = float(acc[i]) * sa[m] * sw[n];
        epilogue_store_scalar(v, m, n, out, bias, rtype, gate, lora_t, lora_b, p);
    }
}

kernel void gemm_w8a8_nax_f32(device int8_t *a [[buffer(0)]],
                              device int8_t *w [[buffer(1)]],
                              device const float *sw [[buffer(2)]],
                              device const float *sa [[buffer(3)]],
                              device float *out [[buffer(4)]],
                              device const float *bias [[buffer(5)]],
                              device const uchar *rtype [[buffer(6)]],
                              device const float *gate [[buffer(7)]],
                              device const float *lora_t [[buffer(8)]],
                              device const float *lora_b [[buffer(9)]],
                              constant RumlxGemmParams &p [[buffer(10)]],
                              uint3 tgid [[threadgroup_position_in_grid]],
                              uint3 tgs [[threadgroups_per_grid]]) {
    gemm_w8a8_nax_impl<float>(a, w, sw, sa, out, bias, rtype, gate, lora_t, lora_b, p, tgid, tgs);
}

kernel void gemm_w8a8_nax_f16(device int8_t *a [[buffer(0)]],
                              device int8_t *w [[buffer(1)]],
                              device const float *sw [[buffer(2)]],
                              device const float *sa [[buffer(3)]],
                              device half *out [[buffer(4)]],
                              device const float *bias [[buffer(5)]],
                              device const uchar *rtype [[buffer(6)]],
                              device const float *gate [[buffer(7)]],
                              device const float *lora_t [[buffer(8)]],
                              device const float *lora_b [[buffer(9)]],
                              constant RumlxGemmParams &p [[buffer(10)]],
                              uint3 tgid [[threadgroup_position_in_grid]],
                              uint3 tgs [[threadgroups_per_grid]]) {
    gemm_w8a8_nax_impl<half>(a, w, sw, sa, out, bias, rtype, gate, lora_t, lora_b, p, tgid, tgs);
}

kernel void gemm_w8a8_nax_bf16(device int8_t *a [[buffer(0)]],
                               device int8_t *w [[buffer(1)]],
                               device const float *sw [[buffer(2)]],
                               device const float *sa [[buffer(3)]],
                               device bfloat *out [[buffer(4)]],
                               device const float *bias [[buffer(5)]],
                               device const uchar *rtype [[buffer(6)]],
                               device const float *gate [[buffer(7)]],
                               device const float *lora_t [[buffer(8)]],
                               device const float *lora_b [[buffer(9)]],
                               constant RumlxGemmParams &p [[buffer(10)]],
                               uint3 tgid [[threadgroup_position_in_grid]],
                               uint3 tgs [[threadgroups_per_grid]]) {
    gemm_w8a8_nax_impl<bfloat>(a, w, sw, sa, out, bias, rtype, gate, lora_t, lora_b, p, tgid, tgs);
}

// W4A8 NAX GEMM: packed signed 4-bit weights (two nibbles per byte, even k in low nibble,
// range -8..7) multiplied against dynamic per-row INT8 activations.
// Supports both per-row weight scales (`p.groups <= 1`, sw[N]) and grouped scales
// (`p.groups = K / 128`, sw[groups][N]).
kernel void gemm_w4a8_nax_f32(device int8_t *a [[buffer(0)]],
                              device uchar *w [[buffer(1)]],
                              device const float *sw [[buffer(2)]],
                              device const float *sa [[buffer(3)]],
                              device float *out [[buffer(4)]],
                              device const float *bias [[buffer(5)]],
                              device const uchar *rtype [[buffer(6)]],
                              device const float *gate [[buffer(7)]],
                              device const float *lora_t [[buffer(8)]],
                              device const float *lora_b [[buffer(9)]],
                              constant RumlxGemmParams &p [[buffer(10)]],
                              uint3 tgid [[threadgroup_position_in_grid]],
                              uint3 tgs [[threadgroups_per_grid]],
                              ushort tid [[thread_index_in_threadgroup]]) {
    const int2 origin = swizzle_tile(tgid, tgs);
    const int n0 = origin.x;
    const int m0 = origin.y;
    if (m0 >= p.M || n0 >= p.N) return;

#if defined(__HAVE_INT4B_FORMAT_TYPE__)
    array<int, 2> a_str = {1, p.a_stride};
    array<int, 2> w_str = {1, p.w_stride};
    tensor<device int8_t, dextents<int, 2>, tensor_inline> A(
        a, dextents<int, 2>(p.K, p.M), a_str);
    tensor<device int4b_format, dextents<int, 2>, tensor_inline> W(
        w, dextents<int, 2>(p.K, p.N), w_str);

    if (p.groups > 1) {
        constexpr int G = 128;
        constexpr auto desc = matmul2d_descriptor(
            NAX_TM, NAX_TN, G, false, true, true, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<NAX_NSG>> op;
        auto tA0 = A.slice<G, NAX_TM>(0, m0);
        auto tW0 = W.slice<G, NAX_TN>(0, n0);
        auto part = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), int32_t>();
        auto acc = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
#pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }
        for (int g = 0; g < p.groups; ++g) {
            auto tA = A.slice<G, NAX_TM>(g * G, m0);
            auto tW = W.slice<G, NAX_TN>(g * G, n0);
            op.run(tA, tW, part);
            const device float *sg = sw + size_t(g) * size_t(p.N);
#pragma clang loop unroll(full)
            for (ushort i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const int n = n0 + int(idx[0]);
                if (n < p.N) {
                    acc[i] += float(part[i]) * sg[n];
                }
            }
        }
#pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m >= p.M || n >= p.N) continue;
            const float v = acc[i] * sa[m];
            epilogue_store_scalar(v, m, n, out, bias, rtype, gate, lora_t, lora_b, p);
        }
    } else {
        constexpr auto desc = matmul2d_descriptor(
            NAX_TM, NAX_TN, static_cast<int>(dynamic_extent), false, true, true,
            matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<NAX_NSG>> op;
        auto tA = A.slice(0, m0);
        auto tW = W.slice(0, n0);
        auto acc = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), int32_t>();
        op.run(tA, tW, acc);
#pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m >= p.M || n >= p.N) continue;
            const float v = float(acc[i]) * sa[m] * sw[n];
            epilogue_store_scalar(v, m, n, out, bias, rtype, gate, lora_t, lora_b, p);
        }
    }
#else
    // Fallback when Metal 4.0 toolchain does not expose `int4b_format`:
    // unpack 128-element chunks of W into threadgroup int8_t and invoke NAX int8 matmul2d.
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
        // 128 threads unpack NAX_TN * (BK / 2) = 128 * 64 = 8192 bytes (64 bytes/thread).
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
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = A.slice<BK, NAX_TM>(k0, m0);
        op.run(tA, tW0, part);
        if (p.groups > 1) {
            const device float *sg = sw + size_t(g) * size_t(p.N);
#pragma clang loop unroll(full)
            for (ushort i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const int n = n0 + int(idx[0]);
                if (n < p.N) acc[i] += float(part[i]) * sg[n];
            }
        } else {
#pragma clang loop unroll(full)
            for (ushort i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) acc[i] += float(part[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + int(idx[0]);
        const int m = m0 + int(idx[1]);
        if (m >= p.M || n >= p.N) continue;
        const float v = (p.groups > 1) ? (acc[i] * sa[m]) : (acc[i] * sa[m] * sw[n]);
        epilogue_store_scalar(v, m, n, out, bias, rtype, gate, lora_t, lora_b, p);
    }
#endif
}

// BF16 NAX GEMM (M5/M6 high-throughput BF16 path for DiT / VAE / TextEnc layers).
template <typename OutT>
static inline void gemm_bf16_nax_impl(device bfloat *a,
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
    const int2 origin = swizzle_tile(tgid, tgs);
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
        NAX_TM, NAX_TN, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NAX_NSG>> op;

    auto tA = A.slice(0, m0);
    auto tW = W.slice(0, n0);
    auto acc = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    op.run(tA, tW, acc);

#pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + int(idx[0]);
        const int m = m0 + int(idx[1]);
        if (m >= p.M || n >= p.N) continue;
        epilogue_store_scalar(acc[i], m, n, out, bias, rtype, gate, lora_t, lora_b, p);
    }
}

kernel void gemm_bf16_nax_f32(device bfloat *a [[buffer(0)]],
                              device bfloat *w [[buffer(1)]],
                              device float *out [[buffer(2)]],
                              device const float *bias [[buffer(3)]],
                              device const uchar *rtype [[buffer(4)]],
                              device const float *gate [[buffer(5)]],
                              device const float *lora_t [[buffer(6)]],
                              device const float *lora_b [[buffer(7)]],
                              constant RumlxGemmParams &p [[buffer(8)]],
                              uint3 tgid [[threadgroup_position_in_grid]],
                              uint3 tgs [[threadgroups_per_grid]]) {
    gemm_bf16_nax_impl<float>(a, w, out, bias, rtype, gate, lora_t, lora_b, p, tgid, tgs);
}

kernel void gemm_bf16_nax_f16(device bfloat *a [[buffer(0)]],
                              device bfloat *w [[buffer(1)]],
                              device half *out [[buffer(2)]],
                              device const float *bias [[buffer(3)]],
                              device const uchar *rtype [[buffer(4)]],
                              device const float *gate [[buffer(5)]],
                              device const float *lora_t [[buffer(6)]],
                              device const float *lora_b [[buffer(7)]],
                              constant RumlxGemmParams &p [[buffer(8)]],
                              uint3 tgid [[threadgroup_position_in_grid]],
                              uint3 tgs [[threadgroups_per_grid]]) {
    gemm_bf16_nax_impl<half>(a, w, out, bias, rtype, gate, lora_t, lora_b, p, tgid, tgs);
}

kernel void gemm_bf16_nax_bf16(device bfloat *a [[buffer(0)]],
                               device bfloat *w [[buffer(1)]],
                               device bfloat *out [[buffer(2)]],
                               device const float *bias [[buffer(3)]],
                               device const uchar *rtype [[buffer(4)]],
                               device const float *gate [[buffer(5)]],
                               device const float *lora_t [[buffer(6)]],
                               device const float *lora_b [[buffer(7)]],
                               constant RumlxGemmParams &p [[buffer(8)]],
                               uint3 tgid [[threadgroup_position_in_grid]],
                               uint3 tgs [[threadgroups_per_grid]]) {
    gemm_bf16_nax_impl<bfloat>(a, w, out, bias, rtype, gate, lora_t, lora_b, p, tgid, tgs);
}
