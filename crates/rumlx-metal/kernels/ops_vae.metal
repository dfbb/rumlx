// Universal Metal 3.1 compute kernels (`rumlx_base.metallib`, -std=metal3.1 -mmacosx-version-min=15.0).
// Compatible across ALL Apple Silicon Macs (M1-M6).
//
// Includes:
//   - Hadamard-256 randomized rotation + per-row dynamic INT8 quantization (`hadamard_rotate_quant_i8_*`)
//     applied strictly on activations BEFORE quantization (never in GEMM epilogue!)
//   - RMSNorm (+ optional AdaLN modulation), RoPE (+ optional QK-RMSNorm), SwiGLU
//   - Precision casts (BF16 <-> F32, F16 <-> F32), bias add, gated residual add
//   - BF16 & F32 VAE primitives: GroupNorm+SiLU, Conv2D, Causal Conv3D, Nearest Upsample 2x, SiLU

#include <metal_stdlib>
#include "params.h"

using namespace metal;

constant constexpr uint HADAMARD_RB = 256u;
constant constexpr uint HQ_NSG = 8u;
constant constexpr uint HQ_MAXB = 8u; // single-pass register fast path up to K = 8 * 8 * 256 = 16384

static inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

static inline ushort f32_to_bf16(float v) {
    uint u = as_type<uint>(v);
    uint lsb = (u >> 16) & 1u;
    return ushort((u + 0x7FFFu + lsb) >> 16);
}

static inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

// Deterministic randomized +/-1 sign for channel `c` and `seed`.
// Matches `rumlx_metal::kernels::hadamard_sign(c, seed)` bit-for-bit on CPU!
// When `seed == 0`, returns +1.0f (pure Sylvester Walsh-Hadamard).
static inline float hadamard_sign(uint c, uint seed) {
    if (seed == 0u) return 1.0f;
    uint h = (c + 1u) * 0x2545F491u ^ seed;
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    return (h & 1u) ? -1.0f : 1.0f;
}

static inline void fwht8(thread float *v) {
#pragma clang loop unroll(full)
    for (int s = 1; s < 8; s <<= 1) {
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            if ((i & s) == 0) {
                const float a = v[i];
                const float b = v[i + s];
                v[i] = a + b;
                v[i + s] = a - b;
            }
        }
    }
}

// Orthonormal 256-point Walsh-Hadamard transform (scaled by 1/16) across 32 SIMD lanes x 8 floats.
static inline void fwht256_simd(thread float *v, ushort lane) {
    fwht8(v);
#pragma clang loop unroll(full)
    for (ushort s = 1; s < 32; s <<= 1) {
        const bool hi = (lane & s) != 0;
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            const float other = simd_shuffle_xor(v[i], s);
            v[i] = hi ? (other - v[i]) : (v[i] + other);
        }
    }
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
        v[i] *= 0.0625f;
    }
}

template <uint NG>
static inline float tg_sum(float v, threadgroup float *tmp, ushort sg, ushort lane) {
    v = simd_sum(v);
    if (lane == 0) tmp[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.0f;
#pragma clang loop unroll(full)
    for (uint i = 0; i < NG; ++i) r += tmp[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

template <uint NG>
static inline float tg_max(float v, threadgroup float *tmp, ushort sg, ushort lane) {
    v = simd_max(v);
    if (lane == 0) tmp[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.0f;
#pragma clang loop unroll(full)
    for (uint i = 0; i < NG; ++i) r = max(r, tmp[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

static inline char quant_i8_clamp(float val, float inv_scale) {
    const float q = clamp(rint(val * inv_scale), -127.0f, 127.0f);
    return char(q);
}

// ============================================================================
// Hadamard-256 rotation + per-row dynamic INT8 quantization (producing kernel)
// One threadgroup of 256 threads (8 SIMD-groups) per row m in 0..M.
//   mode == 0: plain input [M, K]
//   mode == 1: SwiGLU input [M, 2*K] where [0..K) is value and [K..2*K) is gate
//   mode == 2: RMSNorm + AdaLN modulation (mod[rtype[m], 2*K] = [scale', shift])
// ============================================================================

template <typename InT, bool IsBf16>
static inline float read_input_f32(device const InT *row, uint c) {
    return float(row[c]);
}

template <>
inline float read_input_f32<ushort, true>(device const ushort *row, uint c) {
    return bf16_to_f32(row[c]);
}

template <typename InT, bool IsBf16>
static inline void hadamard_rotate_quant_i8_core(device const InT *row,
                                                 device const float *mod,
                                                 device const uchar *rtype,
                                                 device char *out_i8,
                                                 device float *scales,
                                                 constant RumlxHadamardQuantParams &p,
                                                 threadgroup float *tmp,
                                                 uint m,
                                                 ushort sg,
                                                 ushort lane) {
    const uint nb = p.K / HADAMARD_RB;
    device char *dst_row = out_i8 + size_t(m) * size_t(p.out_stride);
    const device float *md = (p.mode == 2u) ? (mod + size_t(rtype[m]) * size_t(p.mod_stride)) : nullptr;

    float inv_rms = 1.0f;
    if (p.mode == 2u) {
        float ss = 0.0f;
        for (uint blk = uint(sg); blk < nb; blk += HQ_NSG) {
            const uint base = blk * HADAMARD_RB + uint(lane) * 8u;
#pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; ++i) {
                const float x = read_input_f32<InT, IsBf16>(row, base + i);
                ss = fma(x, x, ss);
            }
        }
        inv_rms = rsqrt(tg_sum<HQ_NSG>(ss, tmp, sg, lane) / float(p.K) + p.eps);
    }

    if (nb <= HQ_NSG * HQ_MAXB) {
        // Fast single-pass register path (covers K <= 16384: 256, 5376, 7168, 14336, ...).
        float v[HQ_MAXB][8];
        float amax = 0.0f;
        for (uint b = 0; b < HQ_MAXB; ++b) {
            const uint blk = uint(sg) + b * HQ_NSG;
            if (blk < nb) {
                const uint base = blk * HADAMARD_RB + uint(lane) * 8u;
#pragma clang loop unroll(full)
                for (uint i = 0; i < 8u; ++i) {
                    const uint c = base + i;
                    float val = read_input_f32<InT, IsBf16>(row, c);
                    if (p.mode == 1u) {
                        val *= silu_f32(read_input_f32<InT, IsBf16>(row, p.K + c));
                    } else if (p.mode == 2u) {
                        val = val * inv_rms * md[c] + md[p.K + c];
                    }
                    v[b][i] = val * hadamard_sign(c, p.seed);
                }
                fwht256_simd(v[b], lane);
#pragma clang loop unroll(full)
                for (uint i = 0; i < 8u; ++i) {
                    amax = max(amax, fabs(v[b][i]));
                }
            }
        }
        amax = tg_max<HQ_NSG>(amax, tmp, sg, lane);
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv_scale = 1.0f / scale;
        for (uint b = 0; b < HQ_MAXB; ++b) {
            const uint blk = uint(sg) + b * HQ_NSG;
            if (blk < nb) {
                const uint base = blk * HADAMARD_RB + uint(lane) * 8u;
                char4 lo, hi;
                lo.x = quant_i8_clamp(v[b][0], inv_scale);
                lo.y = quant_i8_clamp(v[b][1], inv_scale);
                lo.z = quant_i8_clamp(v[b][2], inv_scale);
                lo.w = quant_i8_clamp(v[b][3], inv_scale);
                hi.x = quant_i8_clamp(v[b][4], inv_scale);
                hi.y = quant_i8_clamp(v[b][5], inv_scale);
                hi.z = quant_i8_clamp(v[b][6], inv_scale);
                hi.w = quant_i8_clamp(v[b][7], inv_scale);
                device char4 *dst4 = (device char4 *)(dst_row + base);
                dst4[0] = lo;
                dst4[1] = hi;
            }
        }
        if (sg == 0 && lane == 0) scales[m] = scale;
    } else {
        // General 2-pass path for arbitrary large K > 16384.
        float amax = 0.0f;
        for (uint blk = uint(sg); blk < nb; blk += HQ_NSG) {
            float v[8];
            const uint base = blk * HADAMARD_RB + uint(lane) * 8u;
#pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; ++i) {
                const uint c = base + i;
                float val = read_input_f32<InT, IsBf16>(row, c);
                if (p.mode == 1u) {
                    val *= silu_f32(read_input_f32<InT, IsBf16>(row, p.K + c));
                } else if (p.mode == 2u) {
                    val = val * inv_rms * md[c] + md[p.K + c];
                }
                v[i] = val * hadamard_sign(c, p.seed);
            }
            fwht256_simd(v, lane);
#pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; ++i) amax = max(amax, fabs(v[i]));
        }
        amax = tg_max<HQ_NSG>(amax, tmp, sg, lane);
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv_scale = 1.0f / scale;
        for (uint blk = uint(sg); blk < nb; blk += HQ_NSG) {
            float v[8];
            const uint base = blk * HADAMARD_RB + uint(lane) * 8u;
#pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; ++i) {
                const uint c = base + i;
                float val = read_input_f32<InT, IsBf16>(row, c);
                if (p.mode == 1u) {
                    val *= silu_f32(read_input_f32<InT, IsBf16>(row, p.K + c));
                } else if (p.mode == 2u) {
                    val = val * inv_rms * md[c] + md[p.K + c];
                }
                v[i] = val * hadamard_sign(c, p.seed);
            }
            fwht256_simd(v, lane);
            char4 lo, hi;
            lo.x = quant_i8_clamp(v[0], inv_scale);
            lo.y = quant_i8_clamp(v[1], inv_scale);
            lo.z = quant_i8_clamp(v[2], inv_scale);
            lo.w = quant_i8_clamp(v[3], inv_scale);
            hi.x = quant_i8_clamp(v[4], inv_scale);
            hi.y = quant_i8_clamp(v[5], inv_scale);
            hi.z = quant_i8_clamp(v[6], inv_scale);
            hi.w = quant_i8_clamp(v[7], inv_scale);
            device char4 *dst4 = (device char4 *)(dst_row + base);
            dst4[0] = lo;
            dst4[1] = hi;
        }
        if (sg == 0 && lane == 0) scales[m] = scale;
    }
}

kernel void hadamard_rotate_quant_i8_f32(device const float *input [[buffer(0)]],
                                         device const float *mod [[buffer(1)]],
                                         device const uchar *rtype [[buffer(2)]],
                                         device char *out_i8 [[buffer(3)]],
                                         device float *scales [[buffer(4)]],
                                         constant RumlxHadamardQuantParams &p [[buffer(5)]],
                                         uint m [[threadgroup_position_in_grid]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[HQ_NSG];
    if (m >= p.M) return;
    const device float *row = input + size_t(m) * size_t(p.in_stride);
    hadamard_rotate_quant_i8_core<float, false>(
        row, mod, rtype, out_i8, scales, p, tmp, m, sg, lane);
}

kernel void hadamard_rotate_quant_i8_bf16(device const ushort *input [[buffer(0)]],
                                          device const float *mod [[buffer(1)]],
                                          device const uchar *rtype [[buffer(2)]],
                                          device char *out_i8 [[buffer(3)]],
                                          device float *scales [[buffer(4)]],
                                          constant RumlxHadamardQuantParams &p [[buffer(5)]],
                                          uint m [[threadgroup_position_in_grid]],
                                          ushort sg [[simdgroup_index_in_threadgroup]],
                                          ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[HQ_NSG];
    if (m >= p.M) return;
    const device ushort *row = input + size_t(m) * size_t(p.in_stride);
    hadamard_rotate_quant_i8_core<ushort, true>(
        row, mod, rtype, out_i8, scales, p, tmp, m, sg, lane);
}

kernel void hadamard_rotate_quant_i8_f16(device const half *input [[buffer(0)]],
                                         device const float *mod [[buffer(1)]],
                                         device const uchar *rtype [[buffer(2)]],
                                         device char *out_i8 [[buffer(3)]],
                                         device float *scales [[buffer(4)]],
                                         constant RumlxHadamardQuantParams &p [[buffer(5)]],
                                         uint m [[threadgroup_position_in_grid]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[HQ_NSG];
    if (m >= p.M) return;
    const device half *row = input + size_t(m) * size_t(p.in_stride);
    hadamard_rotate_quant_i8_core<half, false>(
        row, mod, rtype, out_i8, scales, p, tmp, m, sg, lane);
}

// ============================================================================
// Core transformer operators: RMSNorm, RoPE, SwiGLU, bias, residual, casts
// ============================================================================

kernel void rms_norm_f32(device const float *x [[buffer(0)]],
                         device const float *weight [[buffer(1)]],
                         device const float *mod [[buffer(2)]],
                         device const uchar *rtype [[buffer(3)]],
                         device float *out [[buffer(4)]],
                         constant RumlxRmsNormParams &p [[buffer(5)]],
                         uint m [[threadgroup_position_in_grid]],
                         ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    if (m >= p.M) return;
    threadgroup float tmp[HQ_NSG];
    const device float *row = x + size_t(m) * size_t(p.x_stride);
    device float *dst = out + size_t(m) * size_t(p.out_stride);
    float ss = 0.0f;
    for (uint c = tid; c < p.D; c += HQ_NSG * 32u) {
        const float v = row[c];
        ss = fma(v, v, ss);
    }
    const float inv = rsqrt(tg_sum<HQ_NSG>(ss, tmp, sg, lane) / float(p.D) + p.eps);
    const device float *md = p.has_mod ? (mod + size_t(rtype[m]) * size_t(p.mod_stride)) : nullptr;
    for (uint c = tid; c < p.D; c += HQ_NSG * 32u) {
        float v = row[c] * inv;
        if (p.has_weight) v *= weight[c];
        if (p.has_mod) v = v * (1.0f + md[c]) + md[p.D + c];
        dst[c] = v;
    }
}

kernel void rms_norm_bf16(device const ushort *x [[buffer(0)]],
                          device const float *weight [[buffer(1)]],
                          device const float *mod [[buffer(2)]],
                          device const uchar *rtype [[buffer(3)]],
                          device ushort *out [[buffer(4)]],
                          constant RumlxRmsNormParams &p [[buffer(5)]],
                          uint m [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    if (m >= p.M) return;
    threadgroup float tmp[HQ_NSG];
    const device ushort *row = x + size_t(m) * size_t(p.x_stride);
    device ushort *dst = out + size_t(m) * size_t(p.out_stride);
    float ss = 0.0f;
    for (uint c = tid; c < p.D; c += HQ_NSG * 32u) {
        const float v = bf16_to_f32(row[c]);
        ss = fma(v, v, ss);
    }
    const float inv = rsqrt(tg_sum<HQ_NSG>(ss, tmp, sg, lane) / float(p.D) + p.eps);
    const device float *md = p.has_mod ? (mod + size_t(rtype[m]) * size_t(p.mod_stride)) : nullptr;
    for (uint c = tid; c < p.D; c += HQ_NSG * 32u) {
        float v = bf16_to_f32(row[c]) * inv;
        if (p.has_weight) v *= weight[c];
        if (p.has_mod) v = v * (1.0f + md[c]) + md[p.D + c];
        dst[c] = f32_to_bf16(v);
    }
}

// Per-head RoPE (+ optional per-head RMSNorm) on [M, H, D] f32.
// cos_tab / sin_tab have shape [M, rot_dim / 2] (rotate pairs (i, i + rot_dim/2)).
kernel void rope_f32(device const float *input [[buffer(0)]],
                     device const float *norm_w [[buffer(1)]],
                     device const float *cos_tab [[buffer(2)]],
                     device const float *sin_tab [[buffer(3)]],
                     device float *output [[buffer(4)]],
                     constant RumlxRopeParams &p [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    const uint m = tg.x;
    const uint h = tg.y;
    if (m >= p.M || h >= p.H) return;

    const device float *src = input + size_t(m) * size_t(p.in_stride) + size_t(h) * size_t(p.D);
    device float *dst = output + size_t(m) * size_t(p.out_stride) + size_t(h) * size_t(p.D);

    float inv = 1.0f;
    if (p.qk_norm) {
        float ss = 0.0f;
        for (uint d = lane; d < p.D; d += 32u) {
            const float x = src[d];
            ss = fma(x, x, ss);
        }
        inv = rsqrt(simd_sum(ss) / float(p.D) + p.eps);
    }

    const uint half_rot = p.rot_dim / 2u;
    const device float *cs = cos_tab + size_t(m) * size_t(half_rot);
    const device float *sn = sin_tab + size_t(m) * size_t(half_rot);

    for (uint d = lane; d < p.D; d += 32u) {
        float v = src[d];
        if (p.qk_norm) v = v * inv * norm_w[d];
        if (d < half_rot) {
            float partner = src[d + half_rot];
            if (p.qk_norm) partner = partner * inv * norm_w[d + half_rot];
            dst[d] = v * cs[d] - partner * sn[d];
        } else if (d < p.rot_dim) {
            const uint k = d - half_rot;
            float partner = src[k];
            if (p.qk_norm) partner = partner * inv * norm_w[k];
            dst[d] = v * cs[k] + partner * sn[k];
        } else {
            dst[d] = v;
        }
    }
}

// Per-head RoPE (+ optional per-head RMSNorm) on [M, H, D] FP16 (FP32 internal math).
kernel void rope_f16(device const half *input [[buffer(0)]],
                     device const float *norm_w [[buffer(1)]],
                     device const float *cos_tab [[buffer(2)]],
                     device const float *sin_tab [[buffer(3)]],
                     device half *output [[buffer(4)]],
                     constant RumlxRopeParams &p [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    const uint m = tg.x;
    const uint h = tg.y;
    if (m >= p.M || h >= p.H) return;

    const device half *src = input + size_t(m) * size_t(p.in_stride) + size_t(h) * size_t(p.D);
    device half *dst = output + size_t(m) * size_t(p.out_stride) + size_t(h) * size_t(p.D);

    float inv = 1.0f;
    if (p.qk_norm) {
        float ss = 0.0f;
        for (uint d = lane; d < p.D; d += 32u) {
            const float x = float(src[d]);
            ss = fma(x, x, ss);
        }
        inv = rsqrt(simd_sum(ss) / float(p.D) + p.eps);
    }

    const uint half_rot = p.rot_dim / 2u;
    const device float *cs = cos_tab + size_t(m) * size_t(half_rot);
    const device float *sn = sin_tab + size_t(m) * size_t(half_rot);

    for (uint d = lane; d < p.D; d += 32u) {
        float v = float(src[d]);
        if (p.qk_norm) v = v * inv * norm_w[d];
        float out_v;
        if (d < half_rot) {
            float partner = float(src[d + half_rot]);
            if (p.qk_norm) partner = partner * inv * norm_w[d + half_rot];
            out_v = v * cs[d] - partner * sn[d];
        } else if (d < p.rot_dim) {
            const uint k = d - half_rot;
            float partner = float(src[k]);
            if (p.qk_norm) partner = partner * inv * norm_w[k];
            out_v = v * cs[k] + partner * sn[k];
        } else {
            out_v = v;
        }
        dst[d] = half(clamp(out_v, -65504.0f, 65504.0f));
    }
}

// Per-head RoPE (+ optional per-head RMSNorm) on [M, H, D] BF16 (FP32 internal math).
kernel void rope_bf16(device const ushort *input [[buffer(0)]],
                      device const float *norm_w [[buffer(1)]],
                      device const float *cos_tab [[buffer(2)]],
                      device const float *sin_tab [[buffer(3)]],
                      device ushort *output [[buffer(4)]],
                      constant RumlxRopeParams &p [[buffer(5)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint m = tg.x;
    const uint h = tg.y;
    if (m >= p.M || h >= p.H) return;

    const device ushort *src = input + size_t(m) * size_t(p.in_stride) + size_t(h) * size_t(p.D);
    device ushort *dst = output + size_t(m) * size_t(p.out_stride) + size_t(h) * size_t(p.D);

    float inv = 1.0f;
    if (p.qk_norm) {
        float ss = 0.0f;
        for (uint d = lane; d < p.D; d += 32u) {
            const float x = bf16_to_f32(src[d]);
            ss = fma(x, x, ss);
        }
        inv = rsqrt(simd_sum(ss) / float(p.D) + p.eps);
    }

    const uint half_rot = p.rot_dim / 2u;
    const device float *cs = cos_tab + size_t(m) * size_t(half_rot);
    const device float *sn = sin_tab + size_t(m) * size_t(half_rot);

    for (uint d = lane; d < p.D; d += 32u) {
        float v = bf16_to_f32(src[d]);
        if (p.qk_norm) v = v * inv * norm_w[d];
        float out_v;
        if (d < half_rot) {
            float partner = bf16_to_f32(src[d + half_rot]);
            if (p.qk_norm) partner = partner * inv * norm_w[d + half_rot];
            out_v = v * cs[d] - partner * sn[d];
        } else if (d < p.rot_dim) {
            const uint k = d - half_rot;
            float partner = bf16_to_f32(src[k]);
            if (p.qk_norm) partner = partner * inv * norm_w[k];
            out_v = v * cs[k] + partner * sn[k];
        } else {
            out_v = v;
        }
        dst[d] = f32_to_bf16(out_v);
    }
}

kernel void swiglu_f32(device const float *input [[buffer(0)]],
                       device float *output [[buffer(1)]],
                       constant RumlxElemParams &p [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x;
    const uint m = gid.y;
    if (j >= p.cols || m >= p.rows) return;
    const device float *row = input + size_t(m) * size_t(2u * p.cols);
    output[size_t(m) * size_t(p.cols) + size_t(j)] = row[j] * silu_f32(row[p.cols + j]);
}

kernel void swiglu_bf16(device const ushort *input [[buffer(0)]],
                        device ushort *output [[buffer(1)]],
                        constant RumlxElemParams &p [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x;
    const uint m = gid.y;
    if (j >= p.cols || m >= p.rows) return;
    const device ushort *row = input + size_t(m) * size_t(2u * p.cols);
    const float val = bf16_to_f32(row[j]);
    const float g = bf16_to_f32(row[p.cols + j]);
    output[size_t(m) * size_t(p.cols) + size_t(j)] = f32_to_bf16(val * silu_f32(g));
}

kernel void add_bias_f16(device half *x [[buffer(0)]],
                         device const half *bias [[buffer(1)]],
                         constant RumlxElemParams &p [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= p.cols || row >= p.rows) return;
    const size_t idx = size_t(row) * size_t(p.stride) + size_t(col);
    x[idx] = half(float(x[idx]) + float(bias[col]));
}

kernel void add_bias_f32(device float *x [[buffer(0)]],
                         device const float *bias [[buffer(1)]],
                         constant RumlxElemParams &p [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= p.cols || row >= p.rows) return;
    const size_t idx = size_t(row) * size_t(p.stride) + size_t(col);
    x[idx] += bias[col];
}

kernel void cast_bf16_to_f32(device const ushort *src [[buffer(0)]],
                             device float *dst [[buffer(1)]],
                             constant RumlxElemParams &p [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) dst[gid] = bf16_to_f32(src[gid]);
}

kernel void cast_f32_to_bf16(device const float *src [[buffer(0)]],
                             device ushort *dst [[buffer(1)]],
                             constant RumlxElemParams &p [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) dst[gid] = f32_to_bf16(src[gid]);
}

kernel void cast_f32_to_f16(device const float *src [[buffer(0)]],
                            device half *dst [[buffer(1)]],
                            constant RumlxElemParams &p [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) dst[gid] = half(src[gid]);
}

kernel void cast_f16_to_f32(device const half *src [[buffer(0)]],
                            device float *dst [[buffer(1)]],
                            constant RumlxElemParams &p [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) dst[gid] = float(src[gid]);
}

kernel void cast_f16_to_bf16(device const half *src [[buffer(0)]],
                             device ushort *dst [[buffer(1)]],
                             constant RumlxElemParams &p [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) dst[gid] = f32_to_bf16(float(src[gid]));
}

kernel void cast_bf16_to_f16(device const ushort *src [[buffer(0)]],
                             device half *dst [[buffer(1)]],
                             constant RumlxElemParams &p [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) dst[gid] = half(clamp(bf16_to_f32(src[gid]), -65504.0f, 65504.0f));
}

// ============================================================================
// BF16 & F32 VAE Operators (`bf16_vae_ops`):
//   NCHW / NCTHW layout matching PyTorch/Diffusers Video & Audio VAE checkpoints.
// ============================================================================

kernel void vae_silu_bf16(device const ushort *src [[buffer(0)]],
                          device ushort *dst [[buffer(1)]],
                          constant RumlxElemParams &p [[buffer(2)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) dst[gid] = f32_to_bf16(silu_f32(bf16_to_f32(src[gid])));
}

kernel void vae_add_bf16(device const ushort *a [[buffer(0)]],
                         device const ushort *b [[buffer(1)]],
                         device ushort *dst [[buffer(2)]],
                         constant RumlxElemParams &p [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) {
        dst[gid] = f32_to_bf16(p.alpha * bf16_to_f32(a[gid]) + p.beta * bf16_to_f32(b[gid]));
    }
}

// GroupNorm + optional SiLU on NCHW (or NCTHW with spatial = T*H*W) BF16 tensor.
// One threadgroup of 256 threads per (batch n = tg.y, group g = tg.x).
kernel void vae_group_norm_silu_bf16(device const ushort *x [[buffer(0)]],
                                     device const float *gamma [[buffer(1)]],
                                     device const float *beta [[buffer(2)]],
                                     device ushort *out [[buffer(3)]],
                                     constant RumlxGroupNormParams &p [[buffer(4)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     ushort tid [[thread_index_in_threadgroup]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    const uint g = tg.x;
    const uint n = tg.y;
    if (g >= p.groups || n >= p.N) return;

    threadgroup float tmp[HQ_NSG];
    const uint c_per_g = p.C / p.groups;
    const uint c0 = g * c_per_g;
    const size_t group_elems = size_t(c_per_g) * size_t(p.spatial);
    const size_t base = (size_t(n) * size_t(p.C) + size_t(c0)) * size_t(p.spatial);

    float sum = 0.0f;
    for (size_t i = tid; i < group_elems; i += HQ_NSG * 32u) {
        sum += bf16_to_f32(x[base + i]);
    }
    const float mean = tg_sum<HQ_NSG>(sum, tmp, sg, lane) / float(group_elems);

    float sq = 0.0f;
    for (size_t i = tid; i < group_elems; i += HQ_NSG * 32u) {
        const float d = bf16_to_f32(x[base + i]) - mean;
        sq = fma(d, d, sq);
    }
    const float inv_std = rsqrt(tg_sum<HQ_NSG>(sq, tmp, sg, lane) / float(group_elems) + p.eps);

    for (size_t i = tid; i < group_elems; i += HQ_NSG * 32u) {
        const uint ch = c0 + uint(i / size_t(p.spatial));
        float v = (bf16_to_f32(x[base + i]) - mean) * inv_std;
        if (p.has_affine) {
            v = v * gamma[ch] + beta[ch];
        }
        if (p.silu) {
            v = silu_f32(v);
        }
        out[base + i] = f32_to_bf16(v);
    }
}

// General NCHW BF16 2D convolution (weights [C_out, C_in, kh, kw] BF16, bias [C_out] f32).
// Grid: (W_out, H_out, N * C_out).
kernel void vae_conv2d_bf16(device const ushort *x [[buffer(0)]],
                            device const ushort *w [[buffer(1)]],
                            device const float *bias [[buffer(2)]],
                            device ushort *out [[buffer(3)]],
                            constant RumlxConv2dParams &p [[buffer(4)]],
                            uint3 gid [[thread_position_in_grid]]) {
    const uint ox = gid.x;
    const uint oy = gid.y;
    const uint nc = gid.z;
    if (ox >= p.W_out || oy >= p.H_out || nc >= p.N * p.C_out) return;

    const uint n = nc / p.C_out;
    const uint co = nc % p.C_out;

    float acc = p.has_bias ? bias[co] : 0.0f;
    const size_t x_batch = size_t(n) * size_t(p.C_in) * size_t(p.H_in) * size_t(p.W_in);
    const size_t w_co = size_t(co) * size_t(p.C_in) * size_t(p.kh) * size_t(p.kw);

    for (uint ci = 0; ci < p.C_in; ++ci) {
        const size_t x_ch = x_batch + size_t(ci) * size_t(p.H_in) * size_t(p.W_in);
        const size_t w_ch = w_co + size_t(ci) * size_t(p.kh) * size_t(p.kw);
        for (uint ky = 0; ky < p.kh; ++ky) {
            const int iy = int(oy * p.stride_h + ky) - int(p.pad_h);
            if (iy < 0 || iy >= int(p.H_in)) continue;
            for (uint kx = 0; kx < p.kw; ++kx) {
                const int ix = int(ox * p.stride_w + kx) - int(p.pad_w);
                if (ix < 0 || ix >= int(p.W_in)) continue;
                const float xv = bf16_to_f32(x[x_ch + size_t(iy) * size_t(p.W_in) + size_t(ix)]);
                const float wv = bf16_to_f32(w[w_ch + size_t(ky) * size_t(p.kw) + size_t(kx)]);
                acc = fma(xv, wv, acc);
            }
        }
    }
    if (p.silu) acc = silu_f32(acc);
    const size_t out_idx = (size_t(nc) * size_t(p.H_out) + size_t(oy)) * size_t(p.W_out) + size_t(ox);
    out[out_idx] = f32_to_bf16(acc);
}

// General NCTHW BF16 3D convolution (supports causal temporal padding via pad_t).
// Grid: (W_out, H_out, N * C_out * T_out).
kernel void vae_conv3d_bf16(device const ushort *x [[buffer(0)]],
                            device const ushort *w [[buffer(1)]],
                            device const float *bias [[buffer(2)]],
                            device ushort *out [[buffer(3)]],
                            constant RumlxConv3dParams &p [[buffer(4)]],
                            uint3 gid [[thread_position_in_grid]]) {
    const uint ox = gid.x;
    const uint oy = gid.y;
    const uint nct = gid.z;
    const uint total_nct = p.N * p.C_out * p.T_out;
    if (ox >= p.W_out || oy >= p.H_out || nct >= total_nct) return;

    const uint ot = nct % p.T_out;
    const uint nc = nct / p.T_out;
    const uint n = nc / p.C_out;
    const uint co = nc % p.C_out;

    float acc = p.has_bias ? bias[co] : 0.0f;
    const size_t x_hw = size_t(p.H_in) * size_t(p.W_in);
    const size_t x_thw = size_t(p.T_in) * x_hw;
    const size_t x_batch = size_t(n) * size_t(p.C_in) * x_thw;
    const size_t w_spatial = size_t(p.kh) * size_t(p.kw);
    const size_t w_k3 = size_t(p.kt) * w_spatial;
    const size_t w_co = size_t(co) * size_t(p.C_in) * w_k3;

    for (uint ci = 0; ci < p.C_in; ++ci) {
        const size_t x_ch = x_batch + size_t(ci) * x_thw;
        const size_t w_ch = w_co + size_t(ci) * w_k3;
        for (uint kt = 0; kt < p.kt; ++kt) {
            const int it = int(ot * p.stride_t + kt) - int(p.pad_t);
            if (it < 0 || it >= int(p.T_in)) continue;
            const size_t x_t = x_ch + size_t(it) * x_hw;
            const size_t w_t = w_ch + size_t(kt) * w_spatial;
            for (uint ky = 0; ky < p.kh; ++ky) {
                const int iy = int(oy * p.stride_h + ky) - int(p.pad_h);
                if (iy < 0 || iy >= int(p.H_in)) continue;
                for (uint kx = 0; kx < p.kw; ++kx) {
                    const int ix = int(ox * p.stride_w + kx) - int(p.pad_w);
                    if (ix < 0 || ix >= int(p.W_in)) continue;
                    const float xv = bf16_to_f32(x[x_t + size_t(iy) * size_t(p.W_in) + size_t(ix)]);
                    const float wv = bf16_to_f32(w[w_t + size_t(ky) * size_t(p.kw) + size_t(kx)]);
                    acc = fma(xv, wv, acc);
                }
            }
        }
    }
    if (p.silu) acc = silu_f32(acc);
    const size_t out_idx = (size_t(nct) * size_t(p.H_out) + size_t(oy)) * size_t(p.W_out) + size_t(ox);
    out[out_idx] = f32_to_bf16(acc);
}

// Nearest-neighbor spatial upsample on NCHW BF16.
// Grid: (W_in * scale_w, H_in * scale_h, N * C).
kernel void vae_upsample_nearest_bf16(device const ushort *x [[buffer(0)]],
                                      device ushort *out [[buffer(1)]],
                                      constant RumlxUpsampleParams &p [[buffer(2)]],
                                      uint3 gid [[thread_position_in_grid]]) {
    const uint W_out = p.W_in * p.scale_w;
    const uint H_out = p.H_in * p.scale_h;
    if (gid.x >= W_out || gid.y >= H_out || gid.z >= p.N * p.C) return;
    const uint ix = gid.x / p.scale_w;
    const uint iy = gid.y / p.scale_h;
    const size_t src_idx = (size_t(gid.z) * size_t(p.H_in) + size_t(iy)) * size_t(p.W_in) + size_t(ix);
    const size_t dst_idx = (size_t(gid.z) * size_t(H_out) + size_t(gid.y)) * size_t(W_out) + size_t(gid.x);
    out[dst_idx] = x[src_idx];
}
