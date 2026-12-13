// Metal 4 NAX Cross-Operator Fused DiT Kernels (`rumlx_nax.metallib`).
// Compiled with `-std=metal4.0 -mmacosx-version-min=26.0`.
//
// Implements the 2 NAX-backed DiT fused kernels (the 3rd, `gate_residual_adaln_hadamard_q8`,
// lives in `ops_vae.metal` so it works identically on M1-M6):
//   1. `qkv_int8_split_qknorm_rope_{bf16,f16,f32}_d{64,128}`:
//        Single read of `act_i8 [M, K]` against concatenated `[Q | K | V (| gate_compress)]`,
//        fusing NAX INT8 projection + split + per-head Q/K RMSNorm + 3D RoPE directly into
//        head-major (`[H, M, D]`) or token-major (`[M, H, D]`) output with ZERO global round-trip!
//   2. `fc1_swiglu_int8_{bf16,f16,f32}` & `fc1_swiglu_hadamard_q8_nax`:
//        Fuses FC1 `[up | gate]` NAX INT8 projection + register-resident SwiGLU (eliminating
//        `[M, 28672]` BF16 writeback/reread!), plus optional fused 256-pt Radix-4 Sylvester WHT
//        and row-amax tracking for direct INT8 output to FC2.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include "nax.h"
#include "params.h"

using namespace metal;
using namespace mpp::tensor_ops;

static inline float silu_f32_nax(float x) {
    return x / (1.0f + exp(-x));
}

static inline float hadamard_sign_nax(uint c, uint seed) {
    if (seed == 0u) return 1.0f;
    uint h = (c + 1u) * 0x2545F491u ^ seed;
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    return (h & 1u) ? -1.0f : 1.0f;
}

static inline uint float_to_ordered_u32(float v) {
    const uint bits = as_type<uint>(v);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Radix-4 Sylvester 256-point orthonormal Walsh-Hadamard transform (bit-exact with fwht_256_inplace).
// Each of the 32 SIMD lanes owns 8 contiguous channels `lane * 8 + 0..7`.
static inline void fwht256_radix4_simd(thread float *v, ushort lane) {
    // Stage 1: bits [1:0] (local radix-4)
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; k += 4) {
        const float a0 = v[k] + v[k + 1], a1 = v[k] - v[k + 1];
        const float b0 = v[k + 2] + v[k + 3], b1 = v[k + 2] - v[k + 3];
        v[k + 0] = a0 + b0;
        v[k + 1] = a1 + b1;
        v[k + 2] = a0 - b0;
        v[k + 3] = a1 - b1;
    }
    // Stage 2: bit 2 (local) + bit 3 (lane ^ 1)
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[j + 4];
        v[j] = a + b;
        v[j + 4] = a - b;
    }
    const bool hi1 = (lane & 1u) != 0u;
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
        const float other = simd_shuffle_xor(v[i], ushort(1));
        v[i] = hi1 ? (other - v[i]) : (v[i] + other);
    }
    // Stage 3: bits [5:4] = (lane >> 1) & 3 (radix-4 across lanes xor 2, 4, 6)
    {
        const uint d = (uint(lane) >> 1) & 3u;
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            const float own = v[i];
            const float p1 = simd_shuffle_xor(own, ushort(2));
            const float p2 = simd_shuffle_xor(own, ushort(4));
            const float p3 = simd_shuffle_xor(own, ushort(6));
            const float s0 = (d == 0u || d == 3u) ? own : -own;
            const float s1 = (d == 0u || d == 1u) ? p1 : -p1;
            const float s2 = (d == 0u || d == 2u) ? p2 : -p2;
            v[i] = (s0 + s1) + (s2 + p3);
        }
    }
    // Stage 4: bits [7:6] = (lane >> 3) & 3 (radix-4 across lanes xor 8, 16, 24)
    {
        const uint d = (uint(lane) >> 3) & 3u;
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            const float own = v[i];
            const float p1 = simd_shuffle_xor(own, ushort(8));
            const float p2 = simd_shuffle_xor(own, ushort(16));
            const float p3 = simd_shuffle_xor(own, ushort(24));
            const float s0 = (d == 0u || d == 3u) ? own : -own;
            const float s1 = (d == 0u || d == 1u) ? p1 : -p1;
            const float s2 = (d == 0u || d == 2u) ? p2 : -p2;
            v[i] = ((s0 + s1) + (s2 + p3)) * 0.0625f;
        }
    }
}

// ============================================================================
// 1. Fused `qkv_int8_split_qknorm_rope` (D = 64 or 128, optional gate_compress)
//    Grid: (num_col_tiles, ceil(M / 64), 1), threadsPerThreadgroup = (128, 1, 1) [4 SG]
//    Where `num_col_tiles = 3 * heads + (has_gate_out ? ceil(gate_dim / D) : 0)`.
//    Weight W layout: [Q(H*D) | K(H*D) | V(H*D) (| gate_compress(gate_dim)), K].
// ============================================================================

template <typename OutT, int TM, int D>
static inline void qkv_int8_split_qknorm_rope_impl(device int8_t *act_i8,
                                                   device int8_t *w_qkv_i8,
                                                   device const float *sw,
                                                   device const float *sa,
                                                   device const float *bias,
                                                   device const float *q_norm_w,
                                                   device const float *k_norm_w,
                                                   device const float *cos_tab,
                                                   device const float *sin_tab,
                                                   device OutT *q_out,
                                                   device OutT *k_out,
                                                   device OutT *v_out,
                                                   device OutT *gate_out,
                                                   constant RumlxQkvRopeFusedParams &p,
                                                   threadgroup float *tile_buf,
                                                   threadgroup float *local_sa,
                                                   threadgroup float *local_sw,
                                                   threadgroup float *local_bias,
                                                   uint3 tgid,
                                                   uint3 tgs,
                                                   ushort tid,
                                                   ushort sg,
                                                   ushort lane) {
    constexpr int NSG = 4;

    const uint code = tgid.y * tgs.x + tgid.x;
    const uint2 tile = rumlx_nax::morton_decode_compact(code, tgs.y, tgs.x);
    const int m0 = int(tile.x) * TM;
    const int col_tile = int(tile.y);
    const int n0 = col_tile * D;
    const int total_n = 3 * p.heads * D + (p.has_gate_out ? p.gate_dim : 0);
    if (m0 >= p.M || n0 >= total_n) return;

    if (tid < TM) {
        const int gm = m0 + int(tid);
        local_sa[tid] = (gm < p.M) ? sa[gm] : 0.0f;
    }
    if (tid < D) {
        const int gn = n0 + int(tid);
        local_sw[tid] = (gn < total_n) ? sw[gn] : 0.0f;
        local_bias[tid] = (p.has_bias && gn < total_n) ? bias[gn] : 0.0f;
    }

    array<int, 2> a_str = {1, p.K};
    array<int, 2> w_str = {1, p.K};
    tensor<device int8_t, dextents<int, 2>, tensor_inline> A(
        act_i8, dextents<int, 2>(p.K, p.M), a_str);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> W(
        w_qkv_i8, dextents<int, 2>(p.K, total_n), w_str);

    constexpr auto desc = matmul2d_descriptor(
        TM, D, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA = A.slice(0, m0);
    auto tW = W.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), int32_t>();
    op.run(tA, tW, acc);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage dequantized (+ bias) tile into threadgroup memory (`64 * D` floats: 16 KiB or 32 KiB).
#pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int ln = int(idx[0]);
        const int lm = int(idx[1]);
        tile_buf[lm * D + ln] = fma(float(acc[i]), local_sa[lm] * local_sw[ln], local_bias[ln]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int qkv_tiles = 3 * p.heads;
    const int valid_rows = min(TM, p.M - m0);
    const int half_rot = p.rot_dim / 2;

    if (col_tile < qkv_tiles) {
        const int stream_id = col_tile / p.heads; // 0 = Q, 1 = K, 2 = V
        const int head = col_tile - stream_id * p.heads;
        device OutT *dst_base = (stream_id == 0) ? q_out : ((stream_id == 1) ? k_out : v_out);
        const device float *nw = (stream_id == 0) ? q_norm_w : k_norm_w;

        // Each of the 4 SIMD groups processes 16 rows of this 64-row tile.
        constexpr int ELEMS = D / 32; // 2 for D=64, 4 for D=128
        for (int lm = int(sg); lm < valid_rows; lm += NSG) {
            const int gm = m0 + lm;
            const threadgroup float *row = tile_buf + lm * D;

            float vals[ELEMS];
            float ss = 0.0f;
#pragma clang loop unroll(full)
            for (int e = 0; e < ELEMS; ++e) {
                const int d = int(lane) + e * 32;
                const float x = row[d];
                vals[e] = x;
                ss = fma(x, x, ss);
            }

            if (stream_id < 2 && p.has_qk_norm) {
                const float inv = rsqrt(simd_sum(ss) / float(D) + p.eps);
#pragma clang loop unroll(full)
                for (int e = 0; e < ELEMS; ++e) {
                    const int d = int(lane) + e * 32;
                    vals[e] = vals[e] * inv * nw[d];
                }
            }

            // Write normalized values back to this row's TG slot so RoPE partner reads are fast.
            if (stream_id < 2 && half_rot > 0) {
                if (p.has_qk_norm) {
#pragma clang loop unroll(full)
                    for (int e = 0; e < ELEMS; ++e) {
                        const int d = int(lane) + e * 32;
                        tile_buf[lm * D + d] = vals[e];
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                const device float *cs = cos_tab + size_t(gm) * size_t(half_rot);
                const device float *sn = sin_tab + size_t(gm) * size_t(half_rot);
#pragma clang loop unroll(full)
                for (int e = 0; e < ELEMS; ++e) {
                    const int d = int(lane) + e * 32;
                    if (d < half_rot) {
                        const float partner = tile_buf[lm * D + d + half_rot];
                        vals[e] = vals[e] * cs[d] - partner * sn[d];
                    } else if (d < p.rot_dim) {
                        const int k = d - half_rot;
                        const float partner = tile_buf[lm * D + k];
                        vals[e] = vals[e] * cs[k] + partner * sn[k];
                    }
                }
            }

            // Write final Q, K, or V directly in head-major `[H, M, D]` or token-major `[M, H, D]`.
            const size_t row_off = p.head_major
                                       ? (size_t(head) * size_t(p.M) + size_t(gm)) * size_t(D)
                                       : (size_t(gm) * size_t(p.heads) + size_t(head)) * size_t(D);
#pragma clang loop unroll(full)
            for (int e = 0; e < ELEMS; ++e) {
                const int d = int(lane) + e * 32;
                dst_base[row_off + size_t(d)] = OutT(vals[e]);
            }
        }
    } else if (p.has_gate_out) {
        // 4th fused stream: `gate_compress` projection `[M, gate_dim]` (or head-major `[H, M, D]`).
        const int gate_col0 = n0 - 3 * p.heads * D;
        const int gate_head = col_tile - qkv_tiles;
        constexpr int ELEMS = D / 32;
        for (int lm = int(sg); lm < valid_rows; lm += NSG) {
            const int gm = m0 + lm;
            const threadgroup float *row = tile_buf + lm * D;
#pragma clang loop unroll(full)
            for (int e = 0; e < ELEMS; ++e) {
                const int d = int(lane) + e * 32;
                const int gc = gate_col0 + d;
                if (gc < p.gate_dim) {
                    const size_t out_idx =
                        (p.head_major && p.gate_dim == p.heads * D)
                            ? ((size_t(gate_head) * size_t(p.M) + size_t(gm)) * size_t(D) + size_t(d))
                            : (size_t(gm) * size_t(p.gate_dim) + size_t(gc));
                    gate_out[out_idx] = OutT(row[d]);
                }
            }
        }
    }
}

#define DEFINE_QKV_ROPE_KERNEL(NAME, OUT_T, TM, D)                                                 \
    [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                  \
        device int8_t *act_i8 [[buffer(0)]],                                                       \
        device int8_t *w_qkv_i8 [[buffer(1)]],                                                     \
        device const float *sw [[buffer(2)]],                                                      \
        device const float *sa [[buffer(3)]],                                                      \
        device const float *bias [[buffer(4)]],                                                    \
        device const float *q_norm_w [[buffer(5)]],                                                \
        device const float *k_norm_w [[buffer(6)]],                                                \
        device const float *cos_tab [[buffer(7)]],                                                 \
        device const float *sin_tab [[buffer(8)]],                                                 \
        device OUT_T *q_out [[buffer(9)]],                                                         \
        device OUT_T *k_out [[buffer(10)]],                                                        \
        device OUT_T *v_out [[buffer(11)]],                                                        \
        device OUT_T *gate_out [[buffer(12)]],                                                     \
        constant RumlxQkvRopeFusedParams &p [[buffer(13)]],                                        \
        uint3 tgid [[threadgroup_position_in_grid]],                                               \
        uint3 tgs [[threadgroups_per_grid]],                                                       \
        ushort tid [[thread_index_in_threadgroup]],                                                \
        ushort sg [[simdgroup_index_in_threadgroup]],                                              \
        ushort lane [[thread_index_in_simdgroup]]) {                                               \
        threadgroup float tile_buf[TM * D];                                                        \
        threadgroup float local_sa[TM];                                                            \
        threadgroup float local_sw[D];                                                             \
        threadgroup float local_bias[D];                                                           \
        qkv_int8_split_qknorm_rope_impl<OUT_T, TM, D>(                                             \
            act_i8, w_qkv_i8, sw, sa, bias, q_norm_w, k_norm_w, cos_tab, sin_tab,                  \
            q_out, k_out, v_out, gate_out, p,                                                      \
            tile_buf, local_sa, local_sw, local_bias, tgid, tgs, tid, sg, lane);                   \
    }

DEFINE_QKV_ROPE_KERNEL(qkv_int8_split_qknorm_rope_bf16_d64,  bfloat, 64,  64)
DEFINE_QKV_ROPE_KERNEL(qkv_int8_split_qknorm_rope_bf16_d128, bfloat, 32, 128)
DEFINE_QKV_ROPE_KERNEL(qkv_int8_split_qknorm_rope_f16_d64,   half,   64,  64)
DEFINE_QKV_ROPE_KERNEL(qkv_int8_split_qknorm_rope_f16_d128,  half,   32, 128)
DEFINE_QKV_ROPE_KERNEL(qkv_int8_split_qknorm_rope_f32_d64,   float,  64,  64)
DEFINE_QKV_ROPE_KERNEL(qkv_int8_split_qknorm_rope_f32_d128,  float,  32, 128)

// ============================================================================
// 2. Fused `fc1_swiglu_int8`: Register-resident FC1 [up | gate] + SwiGLU!
//    Eliminates materializing `[M, 2 * N_half]` (`[S, 28672]`) to global memory.
//    Supports `up` in `[0..N_half)` and `gate` in `[N_half..2*N_half)` (`up * silu(gate)`).
// ============================================================================

template <typename OutT>
static inline void fc1_swiglu_int8_impl(device int8_t *act_i8,
                                        device int8_t *w_fc1_i8,
                                        device const float *sw,
                                        device const float *sa,
                                        device const float *bias,
                                        device OutT *out,
                                        constant RumlxFc1SwigluParams &p,
                                        threadgroup float *local_sa,
                                        threadgroup float *local_sw_up,
                                        threadgroup float *local_sw_gate,
                                        uint3 tgid,
                                        uint3 tgs,
                                        ushort tid) {
    constexpr int TM = 128;
    constexpr int TN = 128;
    constexpr int NSG = 8;

    const uint code = tgid.y * tgs.x + tgid.x;
    const uint2 tile = rumlx_nax::morton_decode_compact(code, tgs.y, tgs.x);
    const int m0 = int(tile.x) * TM;
    const int n0 = int(tile.y) * TN;
    if (m0 >= p.M || n0 >= p.N_half) return;

    if (tid < TM) {
        const int gm = m0 + int(tid);
        local_sa[tid] = (gm < p.M) ? sa[gm] : 0.0f;
    }
    if (tid < TN) {
        const int gn = n0 + int(tid);
        local_sw_up[tid] = (gn < p.N_half) ? sw[gn] : 0.0f;
        local_sw_gate[tid] = (gn < p.N_half) ? sw[p.N_half + gn] : 0.0f;
    }

    array<int, 2> a_str = {1, p.a_stride};
    array<int, 2> w_str = {1, p.w_stride};
    tensor<device int8_t, dextents<int, 2>, tensor_inline> A(
        act_i8, dextents<int, 2>(p.K, p.M), a_str);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> W(
        w_fc1_i8, dextents<int, 2>(p.K, 2 * p.N_half), w_str);

    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    // Pass 1: UP half `[0 .. N_half)` held entirely in thread-private registers (zero TG spill!).
    thread float up_reg[64];
    {
        auto tA = A.slice(0, m0);
        auto tW = W.slice(0, n0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), int32_t>();
        op.run(tA, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int ln = int(idx[0]);
            const int lm = int(idx[1]);
            float v = float(acc[i]) * local_sa[lm] * local_sw_up[ln];
            if (p.has_bias && (n0 + ln) < p.N_half) {
                v += bias[n0 + ln];
            }
            up_reg[i] = v;
        }
    }

    // Pass 2: GATE half `[N_half .. 2*N_half)` with identical cooperative element mapping.
    {
        auto tA = A.slice(0, m0);
        auto tW = W.slice(0, p.N_half + n0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), int32_t>();
        op.run(tA, tW, acc);
#pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int ln = int(idx[0]);
            const int lm = int(idx[1]);
            const int m = m0 + lm;
            const int n = n0 + ln;
            if (m >= p.M || n >= p.N_half) continue;
            float g = float(acc[i]) * local_sa[lm] * local_sw_gate[ln];
            if (p.has_bias) {
                g += bias[p.N_half + n];
            }
            out[size_t(m) * size_t(p.c_stride) + size_t(n)] = OutT(up_reg[i] * silu_f32_nax(g));
        }
    }
}

#define DEFINE_FC1_SWIGLU_KERNEL(NAME, OUT_T)                                                      \
    [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                                  \
        device int8_t *act_i8 [[buffer(0)]],                                                       \
        device int8_t *w_fc1_i8 [[buffer(1)]],                                                     \
        device const float *sw [[buffer(2)]],                                                      \
        device const float *sa [[buffer(3)]],                                                      \
        device const float *bias [[buffer(4)]],                                                    \
        device OUT_T *out [[buffer(5)]],                                                           \
        constant RumlxFc1SwigluParams &p [[buffer(6)]],                                            \
        uint3 tgid [[threadgroup_position_in_grid]],                                               \
        uint3 tgs [[threadgroups_per_grid]],                                                       \
        ushort tid [[thread_index_in_threadgroup]]) {                                              \
        threadgroup float local_sa[128];                                                           \
        threadgroup float local_sw_up[128];                                                        \
        threadgroup float local_sw_gate[128];                                                      \
        fc1_swiglu_int8_impl<OUT_T>(                                                               \
            act_i8, w_fc1_i8, sw, sa, bias, out, p,                                                \
            local_sa, local_sw_up, local_sw_gate, tgid, tgs, tid);                                 \
    }

DEFINE_FC1_SWIGLU_KERNEL(fc1_swiglu_int8_bf16, bfloat)
DEFINE_FC1_SWIGLU_KERNEL(fc1_swiglu_int8_f16,  half)
DEFINE_FC1_SWIGLU_KERNEL(fc1_swiglu_int8_f32,  float)

// ============================================================================
// 2b. Fused `fc1_swiglu_hadamard_stage1_nax` (TM=32, TN=256, 4 SG = 128 threads)
//     Computes FC1 [up | gate] + SwiGLU + sign + 256-pt Radix-4 Sylvester WHT in
//     one pass, writes rotated `rot_bf16 [M, N_half]` and atomically tracks
//     `row_amax_u32 [M]`. Paired with `quantize_rotated_bf16_to_i8` (streaming
//     memcpy-speed pass) to emit exact per-row INT8 activations for FC2 without
//     EVER writing `[M, 28672]` or running a separate Hadamard pass!
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(128)]] void fc1_swiglu_hadamard_stage1_nax(
    device int8_t *act_i8 [[buffer(0)]],
    device int8_t *w_fc1_i8 [[buffer(1)]],
    device const float *sw [[buffer(2)]],
    device const float *sa [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device bfloat *rot_bf16 [[buffer(5)]],
    device atomic_uint *row_amax_u32 [[buffer(6)]],
    constant RumlxFc1SwigluParams &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 32;
    constexpr int TN = 256; // Exact 256-point Hadamard block! (bfloat tile_buf = 16 KiB < 32 KiB)
    constexpr int NSG = 4;

    const uint code = tgid.y * tgs.x + tgid.x;
    const uint2 tile = rumlx_nax::morton_decode_compact(code, tgs.y, tgs.x);
    const int m0 = int(tile.x) * TM;
    const int n0 = int(tile.y) * TN;
    if (m0 >= p.M || n0 >= p.N_half) return;

    threadgroup bfloat tile_buf[TM * TN]; // 32 * 256 * 2 = 16 KiB (2x compute reuse + high occupancy!)
    threadgroup float local_sa[TM];
    threadgroup float local_sw_up[TN];
    threadgroup float local_sw_gate[TN];

    if (tid < TM) {
        const int gm = m0 + int(tid);
        local_sa[tid] = (gm < p.M) ? sa[gm] : 0.0f;
    }
    for (int i = int(tid); i < TN; i += 128) {
        const int gn = n0 + i;
        local_sw_up[i] = (gn < p.N_half) ? sw[gn] : 0.0f;
        local_sw_gate[i] = (gn < p.N_half) ? sw[p.N_half + gn] : 0.0f;
    }

    array<int, 2> a_str = {1, p.a_stride};
    array<int, 2> w_str = {1, p.w_stride};
    tensor<device int8_t, dextents<int, 2>, tensor_inline> A(
        act_i8, dextents<int, 2>(p.K, p.M), a_str);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> W(
        w_fc1_i8, dextents<int, 2>(p.K, 2 * p.N_half), w_str);

    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    // Pass 1: UP into thread-private registers (32 * 256 / 128 = 64 elements/thread).
    thread float up_reg[64];
    {
        auto tA = A.slice(0, m0);
        auto tW = W.slice(0, n0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), int32_t>();
        op.run(tA, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int ln = int(idx[0]);
            const int lm = int(idx[1]);
            float v = float(acc[i]) * local_sa[lm] * local_sw_up[ln];
            if (p.has_bias && (n0 + ln) < p.N_half) v += bias[n0 + ln];
            up_reg[i] = v;
        }
    }

    // Pass 2: GATE + SwiGLU + random Hadamard sign -> tile_buf[32][256]
    {
        auto tA = A.slice(0, m0);
        auto tW = W.slice(0, p.N_half + n0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), int32_t>();
        op.run(tA, tW, acc);
#pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int ln = int(idx[0]);
            const int lm = int(idx[1]);
            float g = float(acc[i]) * local_sa[lm] * local_sw_gate[ln];
            if (p.has_bias && (n0 + ln) < p.N_half) g += bias[p.N_half + n0 + ln];
            const float val = up_reg[i] * silu_f32_nax(g);
            tile_buf[lm * TN + ln] = bfloat(
                p.apply_hadamard ? (val * hadamard_sign_nax(uint(n0 + ln), p.hadamard_seed)) : val);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 3: Radix-4 Sylvester 256-pt WHT per row (4 SG handle 32 rows -> 8 rows/SG),
    // write rotated BF16 & atomically update per-row global max.
    const int valid_rows = min(TM, p.M - m0);
    for (int lm = int(sg); lm < valid_rows; lm += NSG) {
        const int gm = m0 + lm;
        float v[8];
        const int base = int(lane) * 8;
        const threadgroup bfloat *src_row = tile_buf + lm * TN + base;
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            v[i] = float(src_row[i]);
        }

        if (p.apply_hadamard) {
            fwht256_radix4_simd(v, lane);
        }

        float local_max = 0.0f;
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            local_max = max(local_max, fabs(v[i]));
        }
        const float row_max = simd_max(local_max);
        if (lane == 0) {
            atomic_fetch_max_explicit(&row_amax_u32[gm], float_to_ordered_u32(row_max),
                                      memory_order_relaxed);
        }
        device bfloat *dst = rot_bf16 + size_t(gm) * size_t(p.c_stride) + size_t(n0 + base);
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            dst[i] = bfloat(v[i]);
        }
    }
}

// Companion streaming pass: reads rotated BF16 + atomic row_amax_u32, writes exact INT8 + scales.
kernel void quantize_rotated_bf16_to_i8(device const bfloat *rot_bf16 [[buffer(0)]],
                                        device const uint *row_amax_u32 [[buffer(1)]],
                                        device char *out_i8 [[buffer(2)]],
                                        device float *scales [[buffer(3)]],
                                        constant RumlxElemParams &p [[buffer(4)]],
                                        uint2 gid [[thread_position_in_grid]]) {
    const uint c4 = gid.x; // 4 elements per thread
    const uint m = gid.y;
    const uint c = c4 * 4u;
    if (m >= p.rows || c >= p.cols) return;

    const uint ordered = row_amax_u32[m];
    const uint raw_bits = (ordered & 0x80000000u) ? (ordered & 0x7FFFFFFFu) : ~ordered;
    const float amax = as_type<float>(raw_bits);
    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv = 1.0f / scale;
    if (c4 == 0u) {
        scales[m] = scale;
    }

    const size_t base = size_t(m) * size_t(p.stride) + size_t(c);
    char4 q;
    q.x = char(clamp(rint(float(rot_bf16[base + 0u]) * inv), -127.0f, 127.0f));
    q.y = (c + 1u < p.cols) ? char(clamp(rint(float(rot_bf16[base + 1u]) * inv), -127.0f, 127.0f)) : char(0);
    q.z = (c + 2u < p.cols) ? char(clamp(rint(float(rot_bf16[base + 2u]) * inv), -127.0f, 127.0f)) : char(0);
    q.w = (c + 3u < p.cols) ? char(clamp(rint(float(rot_bf16[base + 3u]) * inv), -127.0f, 127.0f)) : char(0);
    *(device char4 *)(out_i8 + size_t(m) * size_t(p.cols) + size_t(c)) = q;
}
