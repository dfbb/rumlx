// Universal Metal 3.1 compute kernels (`rumlx_base.metallib`, -std=metal3.1 -mmacosx-version-min=15.0).
// Compatible across ALL Apple Silicon Macs (M1-M6).
//
// Includes:
//   - Radix-4 Sylvester 256-pt Hadamard rotation + per-row dynamic INT8 quantization
//     (`hadamard_rotate_quant_i8_*`, `gate_residual_adaln_hadamard_q8_*`)
//   - GPU Offline Weight Quantization (`hadamard_quantize_weights_i8_*`, `hadamard_quantize_weights_i4_*`)
//   - Q/K 64-pt & 128-pt WHT + INT8 quantization for INT8 QK Attention (`quantize_qk_int8_*`)
//   - RMSNorm (`f32/bf16/f16` + fused F32->BF16/F16), LayerNorm+SiLU (`f32/bf16/f16`)
//   - RoPE (`f32/f16/bf16`), TextEncoder fused QK-Norm+RoPE, VideoVAE ViT fused QKV-Split+RoPE
//   - SwiGLU (`f32/bf16/f16`, cross-dtype `f32->f16/bf16`, split gate/up), GELU, Gated Residual, ScaleAdd
//   - AudioVAE Full-GPU operators: 12-tap Alias-Free SnakeBeta, SnakeBeta, Causal Conv1d im2col,
//     ConvTranspose1d gather col2im, AddScaled, Clip
//   - VideoVAE Full-GPU post-processing: Unpatchify, Tile Blend, Temporal Crossfade -> RGB8
//   - Precision casts (BF16/F16/F32), RGB->NV12 BT.709 buffer conversion, and `bf16_vae_ops`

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

static inline half f32_to_f16_clamped(float v) {
    return half(clamp(v, -65504.0f, 65504.0f));
}

static inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

static inline float gelu_approx_f32(float x) {
    const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh(inner));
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

// Orthonormal Radix-4 Sylvester 256-point Walsh-Hadamard transform (scaled by 1/16) across
// 32 SIMD lanes x 8 contiguous floats (`idx = lane * 8 + i`).
// Bit-exact with `fwht_256_inplace` and half the SIMD shuffle stages of Radix-2!
static inline void fwht256_simd(thread float *v, ushort lane) {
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

// Orthonormal 128-point Sylvester WHT across 32 SIMD lanes x 4 floats (`idx = lane * 4 + i`).
static inline void fwht128_simd(thread float *v, ushort lane) {
    // Local 4-pt WHT (bits [1:0])
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float b0 = v[2] + v[3], b1 = v[2] - v[3];
    v[0] = a0 + b0;
    v[1] = a1 + b1;
    v[2] = a0 - b0;
    v[3] = a1 - b1;
    // Cross-lane 32-pt WHT (bits [6:2])
#pragma clang loop unroll(full)
    for (ushort s = 1; s < 32; s <<= 1) {
        const bool hi = (lane & s) != 0;
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const float other = simd_shuffle_xor(v[i], s);
            v[i] = hi ? (other - v[i]) : (v[i] + other);
        }
    }
    const float inv = rsqrt(128.0f);
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) v[i] *= inv;
}

// Orthonormal 64-point Sylvester WHT across 32 SIMD lanes x 2 floats (`idx = lane * 2 + i`).
static inline void fwht64_simd(thread float *v, ushort lane) {
    const float a = v[0], b = v[1];
    v[0] = a + b;
    v[1] = a - b;
#pragma clang loop unroll(full)
    for (ushort s = 1; s < 32; s <<= 1) {
        const bool hi = (lane & s) != 0;
#pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const float other = simd_shuffle_xor(v[i], s);
            v[i] = hi ? (other - v[i]) : (v[i] + other);
        }
    }
    v[0] *= 0.125f;
    v[1] *= 0.125f;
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

static inline uchar quant_i4_nibble(float val, float inv_scale) {
    const int q = int(clamp(rint(val * inv_scale), -8.0f, 7.0f));
    return uchar(q & 0x0F);
}

template <typename InT, bool IsBf16>
static inline float read_input_f32(device const InT *row, uint c) {
    return float(row[c]);
}

template <>
inline float read_input_f32<ushort, true>(device const ushort *row, uint c) {
    return bf16_to_f32(row[c]);
}

template <typename OutT, bool IsBf16>
static inline void write_output_f32(device OutT *row, uint c, float v) {
    row[c] = OutT(v);
}

template <>
inline void write_output_f32<half, false>(device half *row, uint c, float v) {
    row[c] = f32_to_f16_clamped(v);
}

template <>
inline void write_output_f32<ushort, true>(device ushort *row, uint c, float v) {
    row[c] = f32_to_bf16(v);
}

// ============================================================================
// 1. Hadamard-256 rotation + per-row dynamic INT8 quantization (producing kernel)
// ============================================================================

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
    hadamard_rotate_quant_i8_core<float, false>(row, mod, rtype, out_i8, scales, p, tmp, m, sg, lane);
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
    hadamard_rotate_quant_i8_core<ushort, true>(row, mod, rtype, out_i8, scales, p, tmp, m, sg, lane);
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
    hadamard_rotate_quant_i8_core<half, false>(row, mod, rtype, out_i8, scales, p, tmp, m, sg, lane);
}

// ============================================================================
// 2. DiT Cross-Sublayer Fused Kernel #3: `gate_residual_adaln_hadamard_q8`
//    Single-pass register-resident fusion of:
//      1) `h = residual + gate[rtype[m]] * delta` (+ optional writeback to `out_residual`)
//      2) RMSNorm(h, eps) * norm_w
//      3) AdaLN modulation (`scale * y + shift`, with pre-folded random signs or `signs_buf`)
//         + optional `out_normed` write for LoRA X@A
//      4) Radix-4 Sylvester 256-pt WHT + per-row INT8 quantization -> `out_i8` + `scales`!
// ============================================================================

template <typename IoT, bool IsBf16>
static inline void gate_residual_adaln_hadamard_q8_core(device const IoT *residual,
                                                        device const IoT *delta,
                                                        device const float *gate,
                                                        device const float *norm_w,
                                                        device const float *mod,
                                                        device const uchar *rtype,
                                                        device const float *signs_buf,
                                                        device IoT *out_residual,
                                                        device float *out_normed,
                                                        device char *out_i8,
                                                        device float *scales,
                                                        constant RumlxGateResAdalnQuantParams &p,
                                                        threadgroup float *tmp,
                                                        uint m,
                                                        ushort sg,
                                                        ushort lane) {
    const uint nb = p.K / HADAMARD_RB;
    const uint fl = p.flags;
    const bool has_delta = (fl & 1u) != 0u;
    const bool has_gate = (fl & 2u) != 0u;
    const bool write_res = (fl & 4u) != 0u;
    const bool has_nw = (fl & 8u) != 0u;
    const bool has_mod = (fl & 16u) != 0u;
    const bool write_norm = (fl & 32u) != 0u;
    const bool use_signs_buf = (fl & 64u) != 0u;
    const bool mod_add_one = (fl & 128u) != 0u;

    const size_t x_off = size_t(m) * size_t(p.x_stride);
    const device IoT *res_row = residual + x_off;
    const device IoT *del_row = delta + x_off;
    device IoT *out_res_row = out_residual + x_off;
    device float *out_norm_row = out_normed + size_t(m) * size_t(p.K);
    device char *dst_row = out_i8 + size_t(m) * size_t(p.out_stride);

    const uint rt = (has_gate || has_mod) ? uint(rtype[m]) : 0u;
    const device float *gt_row = has_gate ? (gate + size_t(rt) * size_t(p.gate_stride)) : nullptr;
    const device float *md_row = has_mod ? (mod + size_t(rt) * size_t(p.mod_stride)) : nullptr;

    // Single-pass register-resident path (covers all DiT hidden sizes up to K=16384).
    if (nb <= HQ_NSG * HQ_MAXB) {
        float v[HQ_MAXB][8];
        float ss = 0.0f;
        for (uint b = 0; b < HQ_MAXB; ++b) {
            const uint blk = uint(sg) + b * HQ_NSG;
            if (blk < nb) {
                const uint base = blk * HADAMARD_RB + uint(lane) * 8u;
#pragma clang loop unroll(full)
                for (uint i = 0; i < 8u; ++i) {
                    const uint c = base + i;
                    float h = read_input_f32<IoT, IsBf16>(res_row, c);
                    if (has_delta) {
                        float d = read_input_f32<IoT, IsBf16>(del_row, c);
                        if (has_gate) d *= gt_row[c];
                        h += d;
                        if (write_res) {
                            write_output_f32<IoT, IsBf16>(out_res_row, c, h);
                        }
                    }
                    v[b][i] = h;
                    ss = fma(h, h, ss);
                }
            }
        }
        const float inv_rms = rsqrt(tg_sum<HQ_NSG>(ss, tmp, sg, lane) / float(p.K) + p.eps);

        float amax = 0.0f;
        for (uint b = 0; b < HQ_MAXB; ++b) {
            const uint blk = uint(sg) + b * HQ_NSG;
            if (blk < nb) {
                const uint base = blk * HADAMARD_RB + uint(lane) * 8u;
#pragma clang loop unroll(full)
                for (uint i = 0; i < 8u; ++i) {
                    const uint c = base + i;
                    float y = v[b][i] * inv_rms;
                    if (has_nw) y *= norm_w[c];
                    if (has_mod) {
                        const float sc = mod_add_one ? (1.0f + md_row[c]) : md_row[c];
                        y = fma(y, sc, md_row[p.K + c]);
                    }
                    if (write_norm) {
                        out_norm_row[c] = y;
                    }
                    if (use_signs_buf) {
                        y *= signs_buf[c];
                    } else if (p.seed != 0u) {
                        y *= hadamard_sign(c, p.seed);
                    }
                    v[b][i] = y;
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
        // Fallback for K > 16384.
        float ss = 0.0f;
        for (uint blk = uint(sg); blk < nb; blk += HQ_NSG) {
            const uint base = blk * HADAMARD_RB + uint(lane) * 8u;
            for (uint i = 0; i < 8u; ++i) {
                const uint c = base + i;
                float h = read_input_f32<IoT, IsBf16>(res_row, c);
                if (has_delta) {
                    float d = read_input_f32<IoT, IsBf16>(del_row, c);
                    if (has_gate) d *= gt_row[c];
                    h += d;
                    if (write_res) write_output_f32<IoT, IsBf16>(out_res_row, c, h);
                }
                ss = fma(h, h, ss);
            }
        }
        const float inv_rms = rsqrt(tg_sum<HQ_NSG>(ss, tmp, sg, lane) / float(p.K) + p.eps);
        float amax = 0.0f;
        for (uint blk = uint(sg); blk < nb; blk += HQ_NSG) {
            float v[8];
            const uint base = blk * HADAMARD_RB + uint(lane) * 8u;
            for (uint i = 0; i < 8u; ++i) {
                const uint c = base + i;
                float h = (has_delta && write_res)
                              ? read_input_f32<IoT, IsBf16>(out_res_row, c)
                              : (read_input_f32<IoT, IsBf16>(res_row, c) +
                                 (has_delta ? read_input_f32<IoT, IsBf16>(del_row, c) * (has_gate ? gt_row[c] : 1.0f) : 0.0f));
                float y = h * inv_rms;
                if (has_nw) y *= norm_w[c];
                if (has_mod) {
                    const float sc = mod_add_one ? (1.0f + md_row[c]) : md_row[c];
                    y = fma(y, sc, md_row[p.K + c]);
                }
                if (write_norm) out_norm_row[c] = y;
                if (use_signs_buf) y *= signs_buf[c];
                else if (p.seed != 0u) y *= hadamard_sign(c, p.seed);
                v[i] = y;
            }
            fwht256_simd(v, lane);
            for (uint i = 0; i < 8u; ++i) amax = max(amax, fabs(v[i]));
        }
        amax = tg_max<HQ_NSG>(amax, tmp, sg, lane);
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv_scale = 1.0f / scale;
        for (uint blk = uint(sg); blk < nb; blk += HQ_NSG) {
            float v[8];
            const uint base = blk * HADAMARD_RB + uint(lane) * 8u;
            for (uint i = 0; i < 8u; ++i) {
                const uint c = base + i;
                float h = (has_delta && write_res)
                              ? read_input_f32<IoT, IsBf16>(out_res_row, c)
                              : (read_input_f32<IoT, IsBf16>(res_row, c) +
                                 (has_delta ? read_input_f32<IoT, IsBf16>(del_row, c) * (has_gate ? gt_row[c] : 1.0f) : 0.0f));
                float y = h * inv_rms;
                if (has_nw) y *= norm_w[c];
                if (has_mod) {
                    const float sc = mod_add_one ? (1.0f + md_row[c]) : md_row[c];
                    y = fma(y, sc, md_row[p.K + c]);
                }
                if (use_signs_buf) y *= signs_buf[c];
                else if (p.seed != 0u) y *= hadamard_sign(c, p.seed);
                v[i] = y;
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

#define DEFINE_GATE_RES_ADALN_Q8(NAME, IOT, IS_BF16)                                               \
    kernel void NAME(device const IOT *residual [[buffer(0)]],                                     \
                     device const IOT *delta [[buffer(1)]],                                        \
                     device const float *gate [[buffer(2)]],                                       \
                     device const float *norm_w [[buffer(3)]],                                     \
                     device const float *mod [[buffer(4)]],                                        \
                     device const uchar *rtype [[buffer(5)]],                                      \
                     device const float *signs_buf [[buffer(6)]],                                  \
                     device IOT *out_residual [[buffer(7)]],                                       \
                     device float *out_normed [[buffer(8)]],                                       \
                     device char *out_i8 [[buffer(9)]],                                            \
                     device float *scales [[buffer(10)]],                                          \
                     constant RumlxGateResAdalnQuantParams &p [[buffer(11)]],                      \
                     uint m [[threadgroup_position_in_grid]],                                      \
                     ushort sg [[simdgroup_index_in_threadgroup]],                                 \
                     ushort lane [[thread_index_in_simdgroup]]) {                                  \
        threadgroup float tmp[HQ_NSG];                                                             \
        if (m >= p.M) return;                                                                      \
        gate_residual_adaln_hadamard_q8_core<IOT, IS_BF16>(                                        \
            residual, delta, gate, norm_w, mod, rtype, signs_buf,                                  \
            out_residual, out_normed, out_i8, scales, p, tmp, m, sg, lane);                        \
    }

DEFINE_GATE_RES_ADALN_Q8(gate_residual_adaln_hadamard_q8_f32,  float,  false)
DEFINE_GATE_RES_ADALN_Q8(gate_residual_adaln_hadamard_q8_bf16, ushort, true)
DEFINE_GATE_RES_ADALN_Q8(gate_residual_adaln_hadamard_q8_f16,  half,   false)

// ============================================================================
// 3. GPU Offline Weight Quantization: Hadamard-256 + Per-Row INT8 / Grouped INT4
//    Replaces 20-40s single-core CPU quantization of 40 GB weights at cold start!
// ============================================================================

template <typename InT, bool IsBf16>
static inline void hadamard_quantize_weights_i8_core(device const InT *weights,
                                                     device char *out_i8,
                                                     device float *scales,
                                                     constant RumlxWeightQuantParams &p,
                                                     threadgroup float *tmp,
                                                     uint n,
                                                     ushort sg,
                                                     ushort lane) {
    const uint nb = p.K / HADAMARD_RB;
    const device InT *row = weights + size_t(n) * size_t(p.in_stride);
    device char *dst_row = out_i8 + size_t(n) * size_t(p.out_stride);

    if (nb <= HQ_NSG * HQ_MAXB) {
        float v[HQ_MAXB][8];
        float amax = 0.0f;
        for (uint b = 0; b < HQ_MAXB; ++b) {
            const uint blk = uint(sg) + b * HQ_NSG;
            if (blk < nb) {
                const uint base = blk * HADAMARD_RB + uint(lane) * 8u;
#pragma clang loop unroll(full)
                for (uint i = 0; i < 8u; ++i) {
                    const uint c = base + i;
                    v[b][i] = read_input_f32<InT, IsBf16>(row, c) * hadamard_sign(c, p.seed);
                }
                fwht256_simd(v[b], lane);
#pragma clang loop unroll(full)
                for (uint i = 0; i < 8u; ++i) amax = max(amax, fabs(v[b][i]));
            }
        }
        amax = tg_max<HQ_NSG>(amax, tmp, sg, lane);
        const float scale = max(amax / 127.0f, 1e-12f);
        const float inv = 1.0f / scale;
        for (uint b = 0; b < HQ_MAXB; ++b) {
            const uint blk = uint(sg) + b * HQ_NSG;
            if (blk < nb) {
                const uint base = blk * HADAMARD_RB + uint(lane) * 8u;
                char4 lo, hi;
                lo.x = quant_i8_clamp(v[b][0], inv);
                lo.y = quant_i8_clamp(v[b][1], inv);
                lo.z = quant_i8_clamp(v[b][2], inv);
                lo.w = quant_i8_clamp(v[b][3], inv);
                hi.x = quant_i8_clamp(v[b][4], inv);
                hi.y = quant_i8_clamp(v[b][5], inv);
                hi.z = quant_i8_clamp(v[b][6], inv);
                hi.w = quant_i8_clamp(v[b][7], inv);
                device char4 *dst4 = (device char4 *)(dst_row + base);
                dst4[0] = lo;
                dst4[1] = hi;
            }
        }
        if (sg == 0 && lane == 0) scales[n] = scale;
    } else {
        float amax = 0.0f;
        for (uint blk = uint(sg); blk < nb; blk += HQ_NSG) {
            float v[8];
            const uint base = blk * HADAMARD_RB + uint(lane) * 8u;
            for (uint i = 0; i < 8u; ++i) {
                const uint c = base + i;
                v[i] = read_input_f32<InT, IsBf16>(row, c) * hadamard_sign(c, p.seed);
            }
            fwht256_simd(v, lane);
            for (uint i = 0; i < 8u; ++i) amax = max(amax, fabs(v[i]));
        }
        amax = tg_max<HQ_NSG>(amax, tmp, sg, lane);
        const float scale = max(amax / 127.0f, 1e-12f);
        const float inv = 1.0f / scale;
        for (uint blk = uint(sg); blk < nb; blk += HQ_NSG) {
            float v[8];
            const uint base = blk * HADAMARD_RB + uint(lane) * 8u;
            for (uint i = 0; i < 8u; ++i) {
                const uint c = base + i;
                v[i] = read_input_f32<InT, IsBf16>(row, c) * hadamard_sign(c, p.seed);
            }
            fwht256_simd(v, lane);
            char4 lo, hi;
            lo.x = quant_i8_clamp(v[0], inv);
            lo.y = quant_i8_clamp(v[1], inv);
            lo.z = quant_i8_clamp(v[2], inv);
            lo.w = quant_i8_clamp(v[3], inv);
            hi.x = quant_i8_clamp(v[4], inv);
            hi.y = quant_i8_clamp(v[5], inv);
            hi.z = quant_i8_clamp(v[6], inv);
            hi.w = quant_i8_clamp(v[7], inv);
            device char4 *dst4 = (device char4 *)(dst_row + base);
            dst4[0] = lo;
            dst4[1] = hi;
        }
        if (sg == 0 && lane == 0) scales[n] = scale;
    }
}

#define DEFINE_WEIGHT_QUANT_I8(NAME, INT, IS_BF16)                                                 \
    kernel void NAME(device const INT *weights [[buffer(0)]],                                      \
                     device char *out_i8 [[buffer(1)]],                                            \
                     device float *scales [[buffer(2)]],                                           \
                     constant RumlxWeightQuantParams &p [[buffer(3)]],                             \
                     uint n [[threadgroup_position_in_grid]],                                      \
                     ushort sg [[simdgroup_index_in_threadgroup]],                                 \
                     ushort lane [[thread_index_in_simdgroup]]) {                                  \
        threadgroup float tmp[HQ_NSG];                                                             \
        if (n >= p.N) return;                                                                      \
        hadamard_quantize_weights_i8_core<INT, IS_BF16>(weights, out_i8, scales, p, tmp, n, sg, lane); \
    }

DEFINE_WEIGHT_QUANT_I8(hadamard_quantize_weights_i8_f32,  float,  false)
DEFINE_WEIGHT_QUANT_I8(hadamard_quantize_weights_i8_bf16, ushort, true)
DEFINE_WEIGHT_QUANT_I8(hadamard_quantize_weights_i8_f16,  half,   false)

// GPU Offline Weight Quantization to packed signed INT4 (-8..7, two nibbles per byte, even k low).
// Supports `group_size == 0` (per-row scales `[N]`) or `group_size == 128` (group-major `[K/128, N]`).
template <typename InT, bool IsBf16>
static inline void hadamard_quantize_weights_i4_core(device const InT *weights,
                                                     device uchar *out_packed,
                                                     device float *scales,
                                                     constant RumlxWeightQuantParams &p,
                                                     threadgroup float *tmp,
                                                     uint n,
                                                     ushort sg,
                                                     ushort lane) {
    const uint nb = p.K / HADAMARD_RB;
    const device InT *row = weights + size_t(n) * size_t(p.in_stride);
    device uchar *dst_row = out_packed + size_t(n) * size_t(p.out_stride / 2u);

    if (p.group_size == 128u) {
        // Each 256-pt Hadamard block splits cleanly into two 128-element groups:
        // lanes 0..15 own group 2*blk, lanes 16..31 own group 2*blk + 1!
        for (uint blk = uint(sg); blk < nb; blk += HQ_NSG) {
            float v[8];
            const uint base = blk * HADAMARD_RB + uint(lane) * 8u;
#pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; ++i) {
                const uint c = base + i;
                v[i] = read_input_f32<InT, IsBf16>(row, c) * hadamard_sign(c, p.seed);
            }
            fwht256_simd(v, lane);
            float local_max = 0.0f;
#pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; ++i) local_max = max(local_max, fabs(v[i]));
            // Reduce within each half-warp (16 lanes = 128 elements).
            local_max = max(local_max, simd_shuffle_xor(local_max, ushort(1)));
            local_max = max(local_max, simd_shuffle_xor(local_max, ushort(2)));
            local_max = max(local_max, simd_shuffle_xor(local_max, ushort(4)));
            local_max = max(local_max, simd_shuffle_xor(local_max, ushort(8)));
            const float g_scale = max(local_max / 7.0f, 1e-12f);
            const float inv = 1.0f / g_scale;
            const uint g_idx = blk * 2u + (lane >= 16u ? 1u : 0u);
            if ((lane & 15u) == 0u) {
                scales[size_t(g_idx) * size_t(p.N) + size_t(n)] = g_scale;
            }
            uchar4 packed4;
            packed4.x = quant_i4_nibble(v[0], inv) | (quant_i4_nibble(v[1], inv) << 4);
            packed4.y = quant_i4_nibble(v[2], inv) | (quant_i4_nibble(v[3], inv) << 4);
            packed4.z = quant_i4_nibble(v[4], inv) | (quant_i4_nibble(v[5], inv) << 4);
            packed4.w = quant_i4_nibble(v[6], inv) | (quant_i4_nibble(v[7], inv) << 4);
            *(device uchar4 *)(dst_row + base / 2u) = packed4;
        }
    } else {
        // Per-row INT4 scaling (`scales[N]`).
        float amax = 0.0f;
        for (uint blk = uint(sg); blk < nb; blk += HQ_NSG) {
            float v[8];
            const uint base = blk * HADAMARD_RB + uint(lane) * 8u;
            for (uint i = 0; i < 8u; ++i) {
                const uint c = base + i;
                v[i] = read_input_f32<InT, IsBf16>(row, c) * hadamard_sign(c, p.seed);
            }
            fwht256_simd(v, lane);
            for (uint i = 0; i < 8u; ++i) amax = max(amax, fabs(v[i]));
        }
        amax = tg_max<HQ_NSG>(amax, tmp, sg, lane);
        const float scale = max(amax / 7.0f, 1e-12f);
        const float inv = 1.0f / scale;
        for (uint blk = uint(sg); blk < nb; blk += HQ_NSG) {
            float v[8];
            const uint base = blk * HADAMARD_RB + uint(lane) * 8u;
            for (uint i = 0; i < 8u; ++i) {
                const uint c = base + i;
                v[i] = read_input_f32<InT, IsBf16>(row, c) * hadamard_sign(c, p.seed);
            }
            fwht256_simd(v, lane);
            uchar4 packed4;
            packed4.x = quant_i4_nibble(v[0], inv) | (quant_i4_nibble(v[1], inv) << 4);
            packed4.y = quant_i4_nibble(v[2], inv) | (quant_i4_nibble(v[3], inv) << 4);
            packed4.z = quant_i4_nibble(v[4], inv) | (quant_i4_nibble(v[5], inv) << 4);
            packed4.w = quant_i4_nibble(v[6], inv) | (quant_i4_nibble(v[7], inv) << 4);
            *(device uchar4 *)(dst_row + base / 2u) = packed4;
        }
        if (sg == 0 && lane == 0) scales[n] = scale;
    }
}

#define DEFINE_WEIGHT_QUANT_I4(NAME, INT, IS_BF16)                                                 \
    kernel void NAME(device const INT *weights [[buffer(0)]],                                      \
                     device uchar *out_packed [[buffer(1)]],                                       \
                     device float *scales [[buffer(2)]],                                           \
                     constant RumlxWeightQuantParams &p [[buffer(3)]],                             \
                     uint n [[threadgroup_position_in_grid]],                                      \
                     ushort sg [[simdgroup_index_in_threadgroup]],                                 \
                     ushort lane [[thread_index_in_simdgroup]]) {                                  \
        threadgroup float tmp[HQ_NSG];                                                             \
        if (n >= p.N) return;                                                                      \
        hadamard_quantize_weights_i4_core<INT, IS_BF16>(weights, out_packed, scales, p, tmp, n, sg, lane); \
    }

DEFINE_WEIGHT_QUANT_I4(hadamard_quantize_weights_i4_f32,  float,  false)
DEFINE_WEIGHT_QUANT_I4(hadamard_quantize_weights_i4_bf16, ushort, true)
DEFINE_WEIGHT_QUANT_I4(hadamard_quantize_weights_i4_f16,  half,   false)

// ============================================================================
// 4. Q/K WHT + Per-Token-Head INT8 Quantization (for INT8 QK NAX Attention)
//    Grid: (tokens, heads, 1), threadsPerThreadgroup: (32, 1, 1) [1 SIMD group]
// ============================================================================

template <typename InT, bool IsBf16>
static inline void quantize_qk_int8_core(device const InT *src,
                                         device char *out_i8,
                                         device float *out_scales,
                                         constant RumlxQkQuantParams &p,
                                         uint2 tg,
                                         ushort lane) {
    const uint tok = tg.x;
    const uint h = tg.y;
    if (tok >= p.tokens || h >= p.heads) return;

    const size_t row_off = p.head_major
                               ? (size_t(h) * size_t(p.tokens) + size_t(tok)) * size_t(p.head_dim)
                               : (size_t(tok) * size_t(p.heads) + size_t(h)) * size_t(p.head_dim);
    const size_t scale_idx = p.head_major
                                 ? (size_t(h) * size_t(p.tokens) + size_t(tok))
                                 : (size_t(tok) * size_t(p.heads) + size_t(h));
    const device InT *in_row = src + row_off;
    device char *dst_row = out_i8 + row_off;

    if (p.head_dim == 128u) {
        float v[4];
        const uint base = uint(lane) * 4u;
#pragma clang loop unroll(full)
        for (uint i = 0; i < 4u; ++i) v[i] = read_input_f32<InT, IsBf16>(in_row, base + i);
        if (p.apply_wht) fwht128_simd(v, lane);
        float amax = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
        amax = simd_max(amax);
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = 1.0f / scale;
        char4 q;
        q.x = quant_i8_clamp(v[0], inv);
        q.y = quant_i8_clamp(v[1], inv);
        q.z = quant_i8_clamp(v[2], inv);
        q.w = quant_i8_clamp(v[3], inv);
        *(device char4 *)(dst_row + base) = q;
        if (lane == 0u) out_scales[scale_idx] = scale;
    } else if (p.head_dim == 64u) {
        float v[2];
        const uint base = uint(lane) * 2u;
        v[0] = read_input_f32<InT, IsBf16>(in_row, base);
        v[1] = read_input_f32<InT, IsBf16>(in_row, base + 1u);
        if (p.apply_wht) fwht64_simd(v, lane);
        float amax = simd_max(max(fabs(v[0]), fabs(v[1])));
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = 1.0f / scale;
        dst_row[base] = quant_i8_clamp(v[0], inv);
        dst_row[base + 1u] = quant_i8_clamp(v[1], inv);
        if (lane == 0u) out_scales[scale_idx] = scale;
    } else {
        float amax = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            amax = max(amax, fabs(read_input_f32<InT, IsBf16>(in_row, d)));
        }
        amax = simd_max(amax);
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = 1.0f / scale;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            dst_row[d] = quant_i8_clamp(read_input_f32<InT, IsBf16>(in_row, d), inv);
        }
        if (lane == 0u) out_scales[scale_idx] = scale;
    }
}

kernel void quantize_qk_int8_f32(device const float *src [[buffer(0)]],
                                 device char *out_i8 [[buffer(1)]],
                                 device float *out_scales [[buffer(2)]],
                                 constant RumlxQkQuantParams &p [[buffer(3)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    quantize_qk_int8_core<float, false>(src, out_i8, out_scales, p, tg, lane);
}

kernel void quantize_qk_int8_bf16(device const ushort *src [[buffer(0)]],
                                  device char *out_i8 [[buffer(1)]],
                                  device float *out_scales [[buffer(2)]],
                                  constant RumlxQkQuantParams &p [[buffer(3)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    quantize_qk_int8_core<ushort, true>(src, out_i8, out_scales, p, tg, lane);
}

kernel void quantize_qk_int8_f16(device const half *src [[buffer(0)]],
                                 device char *out_i8 [[buffer(1)]],
                                 device float *out_scales [[buffer(2)]],
                                 constant RumlxQkQuantParams &p [[buffer(3)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    quantize_qk_int8_core<half, false>(src, out_i8, out_scales, p, tg, lane);
}

// Utility: zero-fill u32 buffer on GPU (used to clear atomic row_amax_u32 without host sync).
kernel void zero_u32_buffer(device uint *buf [[buffer(0)]],
                            constant RumlxElemParams &p [[buffer(1)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) buf[gid] = 0u;
}

// ============================================================================
// 5. Core Transformer Operators: RMSNorm (f32/bf16/f16 + fused casts),
//    LayerNorm (+ SiLU), RoPE, SwiGLU (f32/bf16/f16 + cross-dtype + split),
//    Gated Residual, ScaleAdd, GELU, Casts
// ============================================================================

template <typename InT, bool InBf16, typename OutT, bool OutBf16>
static inline void rms_norm_core(device const InT *x,
                                 device const float *weight,
                                 device const float *mod,
                                 device const uchar *rtype,
                                 device OutT *out,
                                 constant RumlxRmsNormParams &p,
                                 threadgroup float *tmp,
                                 uint m,
                                 ushort tid,
                                 ushort sg,
                                 ushort lane) {
    const device InT *row = x + size_t(m) * size_t(p.x_stride);
    device OutT *dst = out + size_t(m) * size_t(p.out_stride);
    float ss = 0.0f;
    for (uint c = tid; c < p.D; c += HQ_NSG * 32u) {
        const float v = read_input_f32<InT, InBf16>(row, c);
        ss = fma(v, v, ss);
    }
    const float inv = rsqrt(tg_sum<HQ_NSG>(ss, tmp, sg, lane) / float(p.D) + p.eps);
    const device float *md = p.has_mod ? (mod + size_t(rtype[m]) * size_t(p.mod_stride)) : nullptr;
    for (uint c = tid; c < p.D; c += HQ_NSG * 32u) {
        float v = read_input_f32<InT, InBf16>(row, c) * inv;
        if (p.has_weight) v *= weight[c];
        if (p.has_mod) v = v * (1.0f + md[c]) + md[p.D + c];
        write_output_f32<OutT, OutBf16>(dst, c, v);
    }
}

#define DEFINE_RMS_NORM(NAME, INT, IN_BF16, OUTT, OUT_BF16)                                        \
    kernel void NAME(device const INT *x [[buffer(0)]],                                            \
                     device const float *weight [[buffer(1)]],                                     \
                     device const float *mod [[buffer(2)]],                                        \
                     device const uchar *rtype [[buffer(3)]],                                      \
                     device OUTT *out [[buffer(4)]],                                               \
                     constant RumlxRmsNormParams &p [[buffer(5)]],                                 \
                     uint m [[threadgroup_position_in_grid]],                                      \
                     ushort tid [[thread_index_in_threadgroup]],                                   \
                     ushort sg [[simdgroup_index_in_threadgroup]],                                 \
                     ushort lane [[thread_index_in_simdgroup]]) {                                  \
        if (m >= p.M) return;                                                                      \
        threadgroup float tmp[HQ_NSG];                                                             \
        rms_norm_core<INT, IN_BF16, OUTT, OUT_BF16>(x, weight, mod, rtype, out, p, tmp, m, tid, sg, lane); \
    }

DEFINE_RMS_NORM(rms_norm_f32,          float,  false, float,  false)
DEFINE_RMS_NORM(rms_norm_bf16,         ushort, true,  ushort, true)
DEFINE_RMS_NORM(rms_norm_f16,          half,   false, half,   false)
DEFINE_RMS_NORM(rms_norm_f32_to_bf16,  float,  false, ushort, true)
DEFINE_RMS_NORM(rms_norm_f32_to_f16,   float,  false, half,   false)

// LayerNorm + optional affine (gamma, beta) + optional SiLU (for VideoVAE ViT!).
template <typename IoT, bool IsBf16>
static inline void layernorm_silu_core(device const IoT *x,
                                       device const float *weight,
                                       device const float *bias,
                                       device IoT *out,
                                       constant RumlxLayerNormParams &p,
                                       threadgroup float *tmp,
                                       uint m,
                                       ushort tid,
                                       ushort sg,
                                       ushort lane) {
    const device IoT *row = x + size_t(m) * size_t(p.x_stride);
    device IoT *dst = out + size_t(m) * size_t(p.out_stride);
    float sum = 0.0f;
    for (uint c = tid; c < p.D; c += HQ_NSG * 32u) {
        sum += read_input_f32<IoT, IsBf16>(row, c);
    }
    const float mean = tg_sum<HQ_NSG>(sum, tmp, sg, lane) / float(p.D);
    float sq = 0.0f;
    for (uint c = tid; c < p.D; c += HQ_NSG * 32u) {
        const float d = read_input_f32<IoT, IsBf16>(row, c) - mean;
        sq = fma(d, d, sq);
    }
    const float inv = rsqrt(tg_sum<HQ_NSG>(sq, tmp, sg, lane) / float(p.D) + p.eps);
    for (uint c = tid; c < p.D; c += HQ_NSG * 32u) {
        float v = (read_input_f32<IoT, IsBf16>(row, c) - mean) * inv;
        if (p.has_weight) v *= weight[c];
        if (p.has_bias) v += bias[c];
        if (p.silu) v = silu_f32(v);
        write_output_f32<IoT, IsBf16>(dst, c, v);
    }
}

#define DEFINE_LAYERNORM_SILU(NAME, IOT, IS_BF16)                                                  \
    kernel void NAME(device const IOT *x [[buffer(0)]],                                            \
                     device const float *weight [[buffer(1)]],                                     \
                     device const float *bias [[buffer(2)]],                                       \
                     device IOT *out [[buffer(3)]],                                                \
                     constant RumlxLayerNormParams &p [[buffer(4)]],                               \
                     uint m [[threadgroup_position_in_grid]],                                      \
                     ushort tid [[thread_index_in_threadgroup]],                                   \
                     ushort sg [[simdgroup_index_in_threadgroup]],                                 \
                     ushort lane [[thread_index_in_simdgroup]]) {                                  \
        if (m >= p.M) return;                                                                      \
        threadgroup float tmp[HQ_NSG];                                                             \
        layernorm_silu_core<IOT, IS_BF16>(x, weight, bias, out, p, tmp, m, tid, sg, lane);         \
    }

DEFINE_LAYERNORM_SILU(layernorm_silu_f32,  float,  false)
DEFINE_LAYERNORM_SILU(layernorm_silu_bf16, ushort, true)
DEFINE_LAYERNORM_SILU(layernorm_silu_f16,  half,   false)

// Per-head RoPE (+ optional per-head RMSNorm) on [M, H, D].
template <typename IoT, bool IsBf16>
static inline void rope_core(device const IoT *input,
                             device const float *norm_w,
                             device const float *cos_tab,
                             device const float *sin_tab,
                             device IoT *output,
                             constant RumlxRopeParams &p,
                             uint2 tg,
                             ushort lane) {
    const uint m = tg.x;
    const uint h = tg.y;
    if (m >= p.M || h >= p.H) return;

    const device IoT *src = input + size_t(m) * size_t(p.in_stride) + size_t(h) * size_t(p.D);
    device IoT *dst = output + size_t(m) * size_t(p.out_stride) + size_t(h) * size_t(p.D);

    float inv = 1.0f;
    if (p.qk_norm) {
        float ss = 0.0f;
        for (uint d = lane; d < p.D; d += 32u) {
            const float x = read_input_f32<IoT, IsBf16>(src, d);
            ss = fma(x, x, ss);
        }
        inv = rsqrt(simd_sum(ss) / float(p.D) + p.eps);
    }

    const uint half_rot = p.rot_dim / 2u;
    const device float *cs = cos_tab + size_t(m) * size_t(half_rot);
    const device float *sn = sin_tab + size_t(m) * size_t(half_rot);

    for (uint d = lane; d < p.D; d += 32u) {
        float v = read_input_f32<IoT, IsBf16>(src, d);
        if (p.qk_norm) v = v * inv * norm_w[d];
        float out_v;
        if (d < half_rot) {
            float partner = read_input_f32<IoT, IsBf16>(src, d + half_rot);
            if (p.qk_norm) partner = partner * inv * norm_w[d + half_rot];
            out_v = v * cs[d] - partner * sn[d];
        } else if (d < p.rot_dim) {
            const uint k = d - half_rot;
            float partner = read_input_f32<IoT, IsBf16>(src, k);
            if (p.qk_norm) partner = partner * inv * norm_w[k];
            out_v = v * cs[k] + partner * sn[k];
        } else {
            out_v = v;
        }
        write_output_f32<IoT, IsBf16>(dst, d, out_v);
    }
}

kernel void rope_f32(device const float *input [[buffer(0)]],
                     device const float *norm_w [[buffer(1)]],
                     device const float *cos_tab [[buffer(2)]],
                     device const float *sin_tab [[buffer(3)]],
                     device float *output [[buffer(4)]],
                     constant RumlxRopeParams &p [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    rope_core<float, false>(input, norm_w, cos_tab, sin_tab, output, p, tg, lane);
}

kernel void rope_f16(device const half *input [[buffer(0)]],
                     device const float *norm_w [[buffer(1)]],
                     device const float *cos_tab [[buffer(2)]],
                     device const float *sin_tab [[buffer(3)]],
                     device half *output [[buffer(4)]],
                     constant RumlxRopeParams &p [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    rope_core<half, false>(input, norm_w, cos_tab, sin_tab, output, p, tg, lane);
}

kernel void rope_bf16(device const ushort *input [[buffer(0)]],
                      device const float *norm_w [[buffer(1)]],
                      device const float *cos_tab [[buffer(2)]],
                      device const float *sin_tab [[buffer(3)]],
                      device ushort *output [[buffer(4)]],
                      constant RumlxRopeParams &p [[buffer(5)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    rope_core<ushort, true>(input, norm_w, cos_tab, sin_tab, output, p, tg, lane);
}

// VideoVAE ViT fused QKV split + optional bias + optional Q/K RMSNorm + RoPE!
// Input `qkv` is `[M, 3 * H * D]` (packed `[Q(H*D) | K(H*D) | V(H*D)]`).
// Grid: (M, 3 * H, 1), threadsPerThreadgroup: (32, 1, 1) [1 SIMD group per (token, head, stream)].
template <typename IoT, bool IsBf16>
static inline void qkv_split_rope_vit_core(device const IoT *qkv,
                                           device const float *bias,
                                           device const float *q_norm_w,
                                           device const float *k_norm_w,
                                           device const float *cos_tab,
                                           device const float *sin_tab,
                                           device IoT *q_out,
                                           device IoT *k_out,
                                           device IoT *v_out,
                                           constant RumlxVitQkvSplitRopeParams &p,
                                           uint2 tg,
                                           ushort lane) {
    const uint m = tg.x;
    const uint sh = tg.y;
    if (m >= p.M || sh >= 3u * p.H) return;

    const uint stream_id = sh / p.H; // 0 = Q, 1 = K, 2 = V
    const uint head = sh - stream_id * p.H;
    const uint inner = p.H * p.D;
    const uint col_off = stream_id * inner + head * p.D;
    const device IoT *src = qkv + size_t(m) * size_t(3u * inner) + size_t(col_off);
    const device float *b_ptr = p.has_bias ? (bias + col_off) : nullptr;
    device IoT *dst_base = (stream_id == 0u) ? q_out : ((stream_id == 1u) ? k_out : v_out);
    device IoT *dst = dst_base + (p.head_major
                                      ? (size_t(head) * size_t(p.M) + size_t(m)) * size_t(p.D)
                                      : (size_t(m) * size_t(p.H) + size_t(head)) * size_t(p.D));

    if (stream_id == 2u) {
        for (uint d = lane; d < p.D; d += 32u) {
            float v = read_input_f32<IoT, IsBf16>(src, d);
            if (p.has_bias) v += b_ptr[d];
            write_output_f32<IoT, IsBf16>(dst, d, v);
        }
        return;
    }

    const device float *nw = (stream_id == 0u) ? q_norm_w : k_norm_w;
    float inv = 1.0f;
    if (p.qk_norm) {
        float ss = 0.0f;
        for (uint d = lane; d < p.D; d += 32u) {
            float v = read_input_f32<IoT, IsBf16>(src, d);
            if (p.has_bias) v += b_ptr[d];
            ss = fma(v, v, ss);
        }
        inv = rsqrt(simd_sum(ss) / float(p.D) + p.eps);
    }

    const uint half_rot = p.rot_dim / 2u;
    const device float *cs = cos_tab + size_t(m) * size_t(half_rot);
    const device float *sn = sin_tab + size_t(m) * size_t(half_rot);

    for (uint d = lane; d < p.D; d += 32u) {
        float v = read_input_f32<IoT, IsBf16>(src, d);
        if (p.has_bias) v += b_ptr[d];
        if (p.qk_norm) v = v * inv * nw[d];

        float out_v;
        if (d < half_rot) {
            float partner = read_input_f32<IoT, IsBf16>(src, d + half_rot);
            if (p.has_bias) partner += b_ptr[d + half_rot];
            if (p.qk_norm) partner = partner * inv * nw[d + half_rot];
            out_v = v * cs[d] - partner * sn[d];
        } else if (d < p.rot_dim) {
            const uint k = d - half_rot;
            float partner = read_input_f32<IoT, IsBf16>(src, k);
            if (p.has_bias) partner += b_ptr[k];
            if (p.qk_norm) partner = partner * inv * nw[k];
            out_v = v * cs[k] + partner * sn[k];
        } else {
            out_v = v;
        }
        write_output_f32<IoT, IsBf16>(dst, d, out_v);
    }
}

#define DEFINE_VIT_QKV_SPLIT_ROPE(NAME, IOT, IS_BF16)                                              \
    kernel void NAME(device const IOT *qkv [[buffer(0)]],                                          \
                     device const float *bias [[buffer(1)]],                                       \
                     device const float *q_norm_w [[buffer(2)]],                                   \
                     device const float *k_norm_w [[buffer(3)]],                                   \
                     device const float *cos_tab [[buffer(4)]],                                    \
                     device const float *sin_tab [[buffer(5)]],                                    \
                     device IOT *q_out [[buffer(6)]],                                              \
                     device IOT *k_out [[buffer(7)]],                                              \
                     device IOT *v_out [[buffer(8)]],                                              \
                     constant RumlxVitQkvSplitRopeParams &p [[buffer(9)]],                         \
                     uint2 tg [[threadgroup_position_in_grid]],                                    \
                     ushort lane [[thread_index_in_simdgroup]]) {                                  \
        qkv_split_rope_vit_core<IOT, IS_BF16>(                                                     \
            qkv, bias, q_norm_w, k_norm_w, cos_tab, sin_tab, q_out, k_out, v_out, p, tg, lane);    \
    }

DEFINE_VIT_QKV_SPLIT_ROPE(qkv_split_rope_vit_bf16, ushort, true)
DEFINE_VIT_QKV_SPLIT_ROPE(qkv_split_rope_vit_f16,  half,   false)
DEFINE_VIT_QKV_SPLIT_ROPE(qkv_split_rope_vit_f32,  float,  false)

// SwiGLU kernels: packed `[val(cols) | gate(cols)] -> val * silu(gate)`
kernel void swiglu_f32(device const float *input [[buffer(0)]],
                       device float *output [[buffer(1)]],
                       constant RumlxElemParams &p [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, m = gid.y;
    if (j >= p.cols || m >= p.rows) return;
    const device float *row = input + size_t(m) * size_t(2u * p.cols);
    output[size_t(m) * size_t(p.cols) + size_t(j)] = row[j] * silu_f32(row[p.cols + j]);
}

kernel void swiglu_bf16(device const ushort *input [[buffer(0)]],
                        device ushort *output [[buffer(1)]],
                        constant RumlxElemParams &p [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, m = gid.y;
    if (j >= p.cols || m >= p.rows) return;
    const device ushort *row = input + size_t(m) * size_t(2u * p.cols);
    const float val = bf16_to_f32(row[j]);
    const float g = bf16_to_f32(row[p.cols + j]);
    output[size_t(m) * size_t(p.cols) + size_t(j)] = f32_to_bf16(val * silu_f32(g));
}

kernel void swiglu_f16(device const half *input [[buffer(0)]],
                       device half *output [[buffer(1)]],
                       constant RumlxElemParams &p [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, m = gid.y;
    if (j >= p.cols || m >= p.rows) return;
    const device half *row = input + size_t(m) * size_t(2u * p.cols);
    const float val = float(row[j]);
    const float g = float(row[p.cols + j]);
    output[size_t(m) * size_t(p.cols) + size_t(j)] = f32_to_f16_clamped(val * silu_f32(g));
}

kernel void swiglu_f32_to_f16(device const float *input [[buffer(0)]],
                              device half *output [[buffer(1)]],
                              constant RumlxElemParams &p [[buffer(2)]],
                              uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, m = gid.y;
    if (j >= p.cols || m >= p.rows) return;
    const device float *row = input + size_t(m) * size_t(2u * p.cols);
    output[size_t(m) * size_t(p.cols) + size_t(j)] = f32_to_f16_clamped(row[j] * silu_f32(row[p.cols + j]));
}

kernel void swiglu_f32_to_bf16(device const float *input [[buffer(0)]],
                               device ushort *output [[buffer(1)]],
                               constant RumlxElemParams &p [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, m = gid.y;
    if (j >= p.cols || m >= p.rows) return;
    const device float *row = input + size_t(m) * size_t(2u * p.cols);
    output[size_t(m) * size_t(p.cols) + size_t(j)] = f32_to_bf16(row[j] * silu_f32(row[p.cols + j]));
}

// Separate-buffer SwiGLU `silu(gate) * up` (used by Qwen3-VL TextEncoder MLP!).
kernel void swiglu_split_f32_to_bf16(device const float *gate [[buffer(0)]],
                                     device const float *up [[buffer(1)]],
                                     device ushort *out [[buffer(2)]],
                                     constant RumlxElemParams &p [[buffer(3)]],
                                     uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) out[gid] = f32_to_bf16(silu_f32(gate[gid]) * up[gid]);
}

kernel void swiglu_split_f32_to_f16(device const float *gate [[buffer(0)]],
                                    device const float *up [[buffer(1)]],
                                    device half *out [[buffer(2)]],
                                    constant RumlxElemParams &p [[buffer(3)]],
                                    uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) out[gid] = f32_to_f16_clamped(silu_f32(gate[gid]) * up[gid]);
}

kernel void swiglu_split_bf16(device const ushort *gate [[buffer(0)]],
                              device const ushort *up [[buffer(1)]],
                              device ushort *out [[buffer(2)]],
                              constant RumlxElemParams &p [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) out[gid] = f32_to_bf16(silu_f32(bf16_to_f32(gate[gid])) * bf16_to_f32(up[gid]));
}

kernel void swiglu_split_f16(device const half *gate [[buffer(0)]],
                             device const half *up [[buffer(1)]],
                             device half *out [[buffer(2)]],
                             constant RumlxElemParams &p [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) out[gid] = f32_to_f16_clamped(silu_f32(float(gate[gid])) * float(up[gid]));
}

// GELU approx (tanh) for VideoVAE / ViT FFN blocks
kernel void gelu_approx_f32_kernel(device const float *src [[buffer(0)]],
                                   device float *dst [[buffer(1)]],
                                   constant RumlxElemParams &p [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) dst[gid] = gelu_approx_f32(src[gid]);
}

kernel void gelu_approx_bf16_kernel(device const ushort *src [[buffer(0)]],
                                    device ushort *dst [[buffer(1)]],
                                    constant RumlxElemParams &p [[buffer(2)]],
                                    uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) dst[gid] = f32_to_bf16(gelu_approx_f32(bf16_to_f32(src[gid])));
}

kernel void gelu_approx_f16_kernel(device const half *src [[buffer(0)]],
                                   device half *dst [[buffer(1)]],
                                   constant RumlxElemParams &p [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) dst[gid] = f32_to_f16_clamped(gelu_approx_f32(float(src[gid])));
}

// Gated Residual Addition: `x[m, d] += (has_gate ? gate[(has_rtype ? rtype[m] : 0), d] : alpha) * y[m, d]`
// Eliminates `gated_residual_add_cpu` and `scale_add_cpu` CPU fallbacks in MPS/streamed/VideoVAE!
template <typename IoT, bool IsBf16>
static inline void gated_residual_core(device IoT *x,
                                       device const IoT *y,
                                       device const float *gate,
                                       device const uchar *rtype,
                                       constant RumlxGatedResidualParams &p,
                                       uint2 gid) {
    const uint d = gid.x;
    const uint m = gid.y;
    if (d >= p.D || m >= p.M) return;
    float g = p.alpha;
    if (p.has_gate) {
        const uint rt = p.has_rtype ? uint(rtype[m]) : 0u;
        g = gate[size_t(rt) * size_t(p.g_stride) + size_t(d)];
    }
    device IoT *x_row = x + size_t(m) * size_t(p.x_stride);
    const device IoT *y_row = y + size_t(m) * size_t(p.y_stride);
    const float cur = read_input_f32<IoT, IsBf16>(x_row, d);
    const float add = read_input_f32<IoT, IsBf16>(y_row, d);
    write_output_f32<IoT, IsBf16>(x_row, d, fma(g, add, cur));
}

kernel void gated_residual_f32(device float *x [[buffer(0)]],
                               device const float *y [[buffer(1)]],
                               device const float *gate [[buffer(2)]],
                               device const uchar *rtype [[buffer(3)]],
                               constant RumlxGatedResidualParams &p [[buffer(4)]],
                               uint2 gid [[thread_position_in_grid]]) {
    gated_residual_core<float, false>(x, y, gate, rtype, p, gid);
}

kernel void gated_residual_bf16(device ushort *x [[buffer(0)]],
                                device const ushort *y [[buffer(1)]],
                                device const float *gate [[buffer(2)]],
                                device const uchar *rtype [[buffer(3)]],
                                constant RumlxGatedResidualParams &p [[buffer(4)]],
                                uint2 gid [[thread_position_in_grid]]) {
    gated_residual_core<ushort, true>(x, y, gate, rtype, p, gid);
}

kernel void gated_residual_f16(device half *x [[buffer(0)]],
                               device const half *y [[buffer(1)]],
                               device const float *gate [[buffer(2)]],
                               device const uchar *rtype [[buffer(3)]],
                               constant RumlxGatedResidualParams &p [[buffer(4)]],
                               uint2 gid [[thread_position_in_grid]]) {
    gated_residual_core<half, false>(x, y, gate, rtype, p, gid);
}

kernel void add_bias_f16(device half *x [[buffer(0)]],
                         device const half *bias [[buffer(1)]],
                         constant RumlxElemParams &p [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x, row = gid.y;
    if (col >= p.cols || row >= p.rows) return;
    const size_t idx = size_t(row) * size_t(p.stride) + size_t(col);
    x[idx] = f32_to_f16_clamped(float(x[idx]) + float(bias[col]));
}

kernel void add_bias_f32(device float *x [[buffer(0)]],
                         device const float *bias [[buffer(1)]],
                         constant RumlxElemParams &p [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x, row = gid.y;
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
    if (gid < p.count) dst[gid] = f32_to_f16_clamped(src[gid]);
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
    if (gid < p.count) dst[gid] = f32_to_f16_clamped(bf16_to_f32(src[gid]));
}

// ============================================================================
// 6. Full-GPU AudioVAE Operators (BigVGAN 32 kHz Stereo Decoder — P0-5)
//    Layout: [batch, length, channels] (matches `crates/rumlx-video/src/audio_vae.rs`).
// ============================================================================

// Fused BigVGAN 12-tap anti-alias 2x upsample -> SnakeBeta -> 2x downsample.
// Bit-for-bit identical to `inf/h3-metal/h3_shaders.metal:836-875` & `audio_vae.rs:657-729`.
// Grid: (channels, length, batch).
kernel void audio_alias_free_snake_f32(device const float *input [[buffer(0)]],
                                       device const float *alpha_param [[buffer(1)]],
                                       device const float *beta_param [[buffer(2)]],
                                       device const float *up_filter [[buffer(3)]],
                                       device const float *down_filter [[buffer(4)]],
                                       device float *output [[buffer(5)]],
                                       constant RumlxAudioSnakeParams &p [[buffer(6)]],
                                       uint3 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    if (c >= p.channels || t >= p.length || b >= p.batch) return;

    const float alpha = p.log_params ? exp(alpha_param[c]) : alpha_param[c];
    const float inv_beta = p.log_params ? (1.0f / (exp(beta_param[c]) + 1e-9f)) : beta_param[c];
    const int max_t = int(p.length) - 1;
    const int max_up_t = int(p.length * 2u) - 1;
    const size_t b_base = size_t(b) * size_t(p.length);

    float result = 0.0f;
#pragma clang loop unroll(full)
    for (int down_k = 0; down_k < 12; ++down_k) {
        const int up_t = clamp(int(t * 2u) + down_k - 5, 0, max_up_t);
        const int raw_t = up_t + 15;
        float upsampled = 0.0f;
        for (int up_k = (raw_t & 1); up_k < 12; up_k += 2) {
            const int num = raw_t - up_k;
            if (num < 0) continue;
            const int src_t = clamp((num >> 1) - 5, 0, max_t);
            const size_t src_idx = (b_base + size_t(src_t)) * size_t(p.channels) + size_t(c);
            upsampled = fma(input[src_idx], 2.0f * up_filter[up_k], upsampled);
        }
        const float sine = sin(alpha * upsampled);
        const float activated = fma(sine * sine, inv_beta, upsampled);
        result = fma(activated, down_filter[down_k], result);
    }
    output[(b_base + size_t(t)) * size_t(p.channels) + size_t(c)] = result;
}

// General non-antialiased SnakeBeta: `x + sin^2(alpha * x) * inv_beta`.
kernel void audio_snake_beta_f32(device const float *input [[buffer(0)]],
                                 device const float *alpha_param [[buffer(1)]],
                                 device const float *beta_param [[buffer(2)]],
                                 device float *output [[buffer(3)]],
                                 constant RumlxAudioSnakeParams &p [[buffer(4)]],
                                 uint gid [[thread_position_in_grid]]) {
    const uint total = p.batch * p.length * p.channels;
    if (gid >= total) return;
    const uint c = gid % p.channels;
    const float alpha = p.log_params ? exp(alpha_param[c]) : alpha_param[c];
    const float inv_beta = p.log_params ? (1.0f / (exp(beta_param[c]) + 1e-9f)) : beta_param[c];
    const float x = input[gid];
    const float s = sin(alpha * x);
    output[gid] = fma(s * s, inv_beta, x);
}

// GPU Conv1d im2col supporting arbitrary padding (causal left-pad or symmetric), dilation, stride,
// and `row_offset` (enabling 64 MiB chunked im2col for long waveforms without OOM!).
// Input: `[batch, length, channels]`. Output: `[rows, kernel_size * channels]`.
kernel void audio_causal_conv1d_im2col_f32(device const float *x [[buffer(0)]],
                                           device float *col [[buffer(1)]],
                                           constant RumlxAudioIm2ColParams &p [[buffer(2)]],
                                           uint gid [[thread_position_in_grid]]) {
    if (gid >= p.total_elems) return;
    const uint k_dim = p.kernel_size * p.channels;
    const uint row = gid / k_dim + p.row_offset;
    const uint in_row = gid - (gid / k_dim) * k_dim;
    const uint tap = in_row / p.channels;
    const uint c = in_row - tap * p.channels;
    const uint b = row / p.out_len;
    const uint t_out = row - b * p.out_len;
    const int src_t = int(t_out * p.stride + tap * p.dilation) - int(p.pad_left);
    if (b < p.batch && src_t >= 0 && src_t < int(p.length)) {
        col[gid] = x[(size_t(b) * size_t(p.length) + size_t(src_t)) * size_t(p.channels) + size_t(c)];
    } else {
        col[gid] = 0.0f;
    }
}

// GPU ConvTranspose1d gather-based col2im + bias (zero atomics!).
// Input `col`: `[batch * in_len, kernel_size * channels]`.
// Output `y`:  `[batch, out_len, channels]`.
kernel void audio_conv_transpose1d_col2im_f32(device const float *col [[buffer(0)]],
                                              device const float *bias [[buffer(1)]],
                                              device float *y [[buffer(2)]],
                                              constant RumlxAudioCol2ImParams &p [[buffer(3)]],
                                              uint gid [[thread_position_in_grid]]) {
    if (gid >= p.total_elems) return;
    const uint c = gid % p.channels;
    const uint rem = gid / p.channels;
    const uint t_out = rem % p.out_len;
    const uint b = rem / p.out_len;
    if (b >= p.batch) return;

    float sum = p.has_bias ? bias[c] : 0.0f;
    const int shifted_base = int(t_out) + int(p.padding);
    const int first_tap = shifted_base % int(p.stride);
    const size_t k_dim = size_t(p.kernel_size) * size_t(p.channels);
    for (int tap = first_tap; tap < int(p.kernel_size); tap += int(p.stride)) {
        const int num = shifted_base - tap;
        if (num < 0) break;
        const uint t_in = uint(num) / p.stride;
        if (t_in < p.in_len) {
            const size_t col_idx =
                (size_t(b) * size_t(p.in_len) + size_t(t_in)) * k_dim +
                size_t(tap) * size_t(p.channels) + size_t(c);
            sum += col[col_idx];
        }
    }
    y[gid] = sum;
}

kernel void audio_add_scaled_f32(device const float *a [[buffer(0)]],
                                 device const float *b [[buffer(1)]],
                                 device float *dst [[buffer(2)]],
                                 constant RumlxElemParams &p [[buffer(3)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) dst[gid] = p.alpha * a[gid] + p.beta * b[gid];
}

kernel void audio_clip_f32(device const float *src [[buffer(0)]],
                           device float *dst [[buffer(1)]],
                           constant RumlxElemParams &p [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) dst[gid] = clamp(src[gid], p.alpha, p.beta);
}

// ============================================================================
// 7. Full-GPU VideoVAE Post-Processing (Unpatchify, Tile Blend, Crossfade -> RGB8)
// ============================================================================

// Unpatchifies ViT tokens `[tiles * tokens, 3 * pt * ph * pw]` into `[tiles, 3, frames, H, W]`.
template <typename IoT, bool IsBf16>
static inline void video_unpatchify_core(device const IoT *x,
                                         device float *y,
                                         constant RumlxVideoUnpatchParams &p,
                                         uint gid) {
    if (gid >= p.total_elems) return;
    const uint col = gid % p.width;
    const uint row = (gid / p.width) % p.height;
    const uint t = (gid / (p.width * p.height)) % p.frames;
    const uint c = (gid / (p.width * p.height * p.frames)) % 3u;
    const uint tile = gid / (p.width * p.height * p.frames * 3u);
    const uint ph_grid = p.height / p.patch_h;
    const uint pw_grid = p.width / p.patch_w;
    const uint token = ((t / p.patch_frames) * ph_grid + (row / p.patch_h)) * pw_grid + (col / p.patch_w);
    const uint patch_spatial = p.patch_h * p.patch_w;
    const uint patch_dim = 3u * p.patch_frames * patch_spatial;
    const uint feat = (c * p.patch_frames + (t % p.patch_frames)) * patch_spatial +
                      (row % p.patch_h) * p.patch_w + (col % p.patch_w);
    const size_t src_idx = size_t(token * p.tiles + tile) * size_t(patch_dim) + size_t(feat);
    y[gid] = read_input_f32<IoT, IsBf16>(x + src_idx, 0u);
}

kernel void video_unpatchify_f32(device const float *x [[buffer(0)]],
                                 device float *y [[buffer(1)]],
                                 constant RumlxVideoUnpatchParams &p [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
    video_unpatchify_core<float, false>(x, y, p, gid);
}

kernel void video_unpatchify_bf16(device const ushort *x [[buffer(0)]],
                                  device float *y [[buffer(1)]],
                                  constant RumlxVideoUnpatchParams &p [[buffer(2)]],
                                  uint gid [[thread_position_in_grid]]) {
    video_unpatchify_core<ushort, true>(x, y, p, gid);
}

kernel void video_unpatchify_f16(device const half *x [[buffer(0)]],
                                 device float *y [[buffer(1)]],
                                 constant RumlxVideoUnpatchParams &p [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
    video_unpatchify_core<half, false>(x, y, p, gid);
}

// Spatial tile linear feather blending (matches `3rd/mmh3/crates/mmh3-metal/kernels/ops.metal:559-581`).
kernel void video_blend_tile_f32(device const float *tile [[buffer(0)]],
                                 device const float *above [[buffer(1)]],
                                 device const float *left [[buffer(2)]],
                                 device float *canvas [[buffer(3)]],
                                 constant RumlxVideoBlendTileParams &p [[buffer(4)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= p.total_elems) return;
    const uint x = gid % p.keep_w;
    const uint y = (gid / p.keep_w) % p.keep_h;
    const uint ct = gid / (p.keep_w * p.keep_h);
    float val = tile[(size_t(ct) * size_t(p.tile_h) + size_t(y)) * size_t(p.tile_w) + size_t(x)];
    if (p.ov_top > 0u && y < p.ov_top) {
        const float b = float(y) / float(p.ov_top);
        const float a_val = above[(size_t(ct) * size_t(p.tile_h) + size_t(p.tile_h - p.ov_top + y)) * size_t(p.tile_w) + size_t(x)];
        val = mix(a_val, val, b);
    }
    if (p.ov_left > 0u && x < p.ov_left) {
        const float b = float(x) / float(p.ov_left);
        const float l_val = left[(size_t(ct) * size_t(p.tile_h) + size_t(y)) * size_t(p.tile_w) + size_t(p.tile_w - p.ov_left + x)];
        val = mix(l_val, val, b);
    }
    canvas[(size_t(ct) * size_t(p.canvas_h) + size_t(p.dst_y + y)) * size_t(p.canvas_w) + size_t(p.dst_x + x)] = val;
}

// Temporal crossfade + ImageNet denorm + clamp to [0, 1] planar RGB f32 (or direct RGB24 u8).
kernel void video_temporal_crossfade_f32(device const float *canvas [[buffer(0)]],
                                         device const float *tail [[buffer(1)]],
                                         device float *out [[buffer(2)]],
                                         constant RumlxVideoCrossfadeParams &p [[buffer(3)]],
                                         uint gid [[thread_position_in_grid]]) {
    if (gid >= p.total_elems) return;
    const uint pixel = gid % p.plane_hw;
    const uint f = (gid / p.plane_hw) % p.copy_frames;
    const uint c = gid / (p.plane_hw * p.copy_frames);
    float val = canvas[(size_t(c) * size_t(p.src_frames) + size_t(p.src_offset + f)) * size_t(p.plane_hw) + size_t(pixel)];
    if (p.has_tail != 0u && f < p.tail_frames && p.tail_frames > 0u) {
        const float b = float(f) / float(p.tail_frames);
        const float t_val = tail[(size_t(c) * size_t(p.tail_frames) + size_t(f)) * size_t(p.plane_hw) + size_t(pixel)];
        val = mix(t_val, val, b);
    }
    const float scale[3] = {0.229f, 0.224f, 0.225f};
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    out[(size_t(c) * size_t(p.dst_frames) + size_t(p.dst_offset + f)) * size_t(p.plane_hw) + size_t(pixel)] =
        clamp(fma(val, scale[c], mean[c]), 0.0f, 1.0f);
}

// ============================================================================
// 8. GPU BT.709 Limited-Range RGB -> NV12 (Buffer Output)
//    Grid: (width / 2, height / 2, 1) — each thread writes 2x2 Y pixels + 1 UV pair.
// ============================================================================

static inline float bt709_luma(float3 rgb) {
    return 0.2126f * rgb.r + 0.7152f * rgb.g + 0.0722f * rgb.b;
}

static inline uchar quant_u8(float v) {
    return uchar(clamp(floor(v + 0.5f), 0.0f, 255.0f));
}

kernel void rgb_f32_to_nv12_buf(device const float *rgb [[buffer(0)]],
                                device uchar *y_plane [[buffer(1)]],
                                device uchar *uv_plane [[buffer(2)]],
                                constant RumlxNv12Params &p [[buffer(3)]],
                                uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.width / 2u || gid.y >= p.height / 2u) return;
    const size_t plane_hw = size_t(p.width) * size_t(p.height);
    const size_t stride = size_t(p.frames) * plane_hw;
    const size_t frame_off = size_t(p.frame_idx) * plane_hw;
    float3 sum = float3(0.0f);

#pragma clang loop unroll(full)
    for (uint dy = 0; dy < 2u; ++dy) {
#pragma clang loop unroll(full)
        for (uint dx = 0; dx < 2u; ++dx) {
            const uint px = gid.x * 2u + dx;
            const uint py = gid.y * 2u + dy;
            const size_t pix = size_t(py) * size_t(p.width) + size_t(px);
            float3 c;
            if (p.planar_rgb) {
                const size_t idx = frame_off + pix;
                c = float3(rgb[idx], rgb[idx + stride], rgb[idx + 2u * stride]);
            } else {
                const size_t idx = (frame_off + pix) * 3u;
                c = float3(rgb[idx], rgb[idx + 1u], rgb[idx + 2u]);
            }
            c = clamp(c, 0.0f, 1.0f);
            y_plane[pix] = quant_u8(16.0f + 219.0f * bt709_luma(c));
            sum += c;
        }
    }
    const float3 avg = sum * 0.25f;
    const float yy = bt709_luma(avg);
    const float cb = (avg.b - yy) / (2.0f * (1.0f - 0.0722f));
    const float cr = (avg.r - yy) / (2.0f * (1.0f - 0.2126f));
    const size_t uv_idx = (size_t(gid.y) * size_t(p.width / 2u) + size_t(gid.x)) * 2u;
    uv_plane[uv_idx + 0u] = quant_u8(128.0f + 224.0f * cb);
    uv_plane[uv_idx + 1u] = quant_u8(128.0f + 224.0f * cr);
}

kernel void rgb_u8_to_nv12_buf(device const uchar *rgb24 [[buffer(0)]],
                               device uchar *y_plane [[buffer(1)]],
                               device uchar *uv_plane [[buffer(2)]],
                               constant RumlxNv12Params &p [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.width / 2u || gid.y >= p.height / 2u) return;
    const float inv255 = 1.0f / 255.0f;
    float3 sum = float3(0.0f);
#pragma clang loop unroll(full)
    for (uint dy = 0; dy < 2u; ++dy) {
#pragma clang loop unroll(full)
        for (uint dx = 0; dx < 2u; ++dx) {
            const uint px = gid.x * 2u + dx;
            const uint py = gid.y * 2u + dy;
            const size_t pix = size_t(py) * size_t(p.width) + size_t(px);
            const size_t idx = pix * 3u;
            const float3 c = float3(float(rgb24[idx]), float(rgb24[idx + 1u]), float(rgb24[idx + 2u])) * inv255;
            y_plane[pix] = quant_u8(16.0f + 219.0f * bt709_luma(c));
            sum += c;
        }
    }
    const float3 avg = sum * 0.25f;
    const float yy = bt709_luma(avg);
    const float cb = (avg.b - yy) / (2.0f * (1.0f - 0.0722f));
    const float cr = (avg.r - yy) / (2.0f * (1.0f - 0.2126f));
    const size_t uv_idx = (size_t(gid.y) * size_t(p.width / 2u) + size_t(gid.x)) * 2u;
    uv_plane[uv_idx + 0u] = quant_u8(128.0f + 224.0f * cb);
    uv_plane[uv_idx + 1u] = quant_u8(128.0f + 224.0f * cr);
}

// ============================================================================
// 9. BF16 & F32 VAE Operators (`bf16_vae_ops`, backward-compatible)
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
        if (p.has_affine) v = v * gamma[ch] + beta[ch];
        if (p.silu) v = silu_f32(v);
        out[base + i] = f32_to_bf16(v);
    }
}

kernel void vae_conv2d_bf16(device const ushort *x [[buffer(0)]],
                            device const ushort *w [[buffer(1)]],
                            device const float *bias [[buffer(2)]],
                            device ushort *out [[buffer(3)]],
                            constant RumlxConv2dParams &p [[buffer(4)]],
                            uint3 gid [[thread_position_in_grid]]) {
    const uint ox = gid.x, oy = gid.y, nc = gid.z;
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
    out[(size_t(nc) * size_t(p.H_out) + size_t(oy)) * size_t(p.W_out) + size_t(ox)] = f32_to_bf16(acc);
}

kernel void vae_conv3d_bf16(device const ushort *x [[buffer(0)]],
                            device const ushort *w [[buffer(1)]],
                            device const float *bias [[buffer(2)]],
                            device ushort *out [[buffer(3)]],
                            constant RumlxConv3dParams &p [[buffer(4)]],
                            uint3 gid [[thread_position_in_grid]]) {
    const uint ox = gid.x, oy = gid.y, nct = gid.z;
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
    out[(size_t(nct) * size_t(p.H_out) + size_t(oy)) * size_t(p.W_out) + size_t(ox)] = f32_to_bf16(acc);
}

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
