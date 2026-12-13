// Metal 4 NAX Register-Fragment Attention Kernels (`rumlx_nax.metallib`, -std=metal4.0).
// Accelerates Dense FlashAttention (VideoVAE D=64, Refiner D=128), Causal GQA Attention
// (Qwen3-VL-32B 64Q/8KV D=128), VSA Fine Sparse Attention (FastH3 DiT D=128), AND
// INT8 QK Quantized NAX Attention (2x hardware QK^T throughput on M5/M6)!
//
// Features:
//   - Direct register-fragment 16x32x16 NAX MMA (`rumlx_nax::mma`) for both QK^T and PV.
//   - Zero 8x8 diagonal matmul scaling: direct per-element register multiply (`o[d][0..4] *= f0`).
//   - `fast::exp2` + `scale_log2`, skipping output rescale whenever running max doesn't move.
//   - Supports BOTH Consecutive (`PAIRS=false`, M5/M6) and Pairs (`PAIRS=true`, M1-M4 macOS 26+).
//   - Supports BOTH token-major `[T, H, D]` and head-major `[H, T, D]` layouts.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include "nax.h"
#include "params.h"

using namespace metal;

template <typename IoT>
static inline half nax_load_half(device const IoT *ptr, size_t idx) {
    return half(clamp(float(ptr[idx]), -65504.0f, 65504.0f));
}

template <>
inline half nax_load_half<half>(device const half *ptr, size_t idx) {
    return ptr[idx];
}

template <typename IoT>
static inline void nax_store_f32(device IoT *ptr, size_t idx, float v) {
    ptr[idx] = IoT(v);
}

template <>
inline void nax_store_f32<half>(device half *ptr, size_t idx, float v) {
    ptr[idx] = half(clamp(v, -65504.0f, 65504.0f));
}

// ============================================================================
// Core NAX Attention Step (FP16 QK^T + FP16 PV, FP32 online softmax & O accum)
//   WM = 4 SIMD-groups (128 threads, BQ = 64 query rows per threadgroup).
//   BK = 32 keys per block (DF = D / 16, KF = BK / 16 = 2).
//   TG memory: ks[32 * (D+8)] + vs[32 * (D+8)] = 9.0 KiB (D=64) or 17.0 KiB (D=128) —
//   high occupancy (2+ TGs per GPU core) & zero bank conflicts!
// ============================================================================

template <typename IoT, uint D, uint BK, bool PAIRS, bool CAUSAL>
static inline void nax_attn_step_fp16(device const IoT *key,
                                      device const IoT *value,
                                      size_t kv_row_stride,
                                      size_t kv_hd_off,
                                      float scale_log2,
                                      int q_row_sg,
                                      int k_base,
                                      int chunk_len,
                                      bool active,
                                      short2 sc,
                                      thread rumlx_nax::frag<half> (&qf)[D / 16u],
                                      thread rumlx_nax::frag<float> (&o)[D / 16u],
                                      thread float &m0,
                                      thread float &m1,
                                      thread float &l0,
                                      thread float &l1,
                                      threadgroup half *ks,
                                      threadgroup half *vs,
                                      ushort tid) {
    constexpr uint DF = D / 16u;
    constexpr uint KF = BK / 16u;
    constexpr uint LDK = D + 8u;
    constexpr uint THREADS = 128u; // 4 SIMD groups

    // Cooperative coalesced load of K and V tiles into threadgroup memory.
    for (uint idx = uint(tid); idx < BK * D; idx += THREADS) {
        const uint r = idx / D;
        const uint c = idx - r * D;
        half kv = half(0.0h);
        half vv = half(0.0h);
        if (int(r) < chunk_len) {
            const size_t base = size_t(k_base + int(r)) * kv_row_stride + kv_hd_off + size_t(c);
            kv = nax_load_half<IoT>(key, base);
            vv = nax_load_half<IoT>(value, base);
        }
        ks[r * LDK + c] = kv;
        vs[r * LDK + c] = vv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
        rumlx_nax::frag<float> s[KF];
#pragma clang loop unroll(full)
        for (short j = 0; j < short(KF); ++j) s[j] = 0.0f;

        // 1. QK^T via 16x32x16 NAX MMA
#pragma clang loop unroll(full)
        for (short j = 0; j < short(KF); j += 2) {
#pragma clang loop unroll(full)
            for (short d = 0; d < short(DF); ++d) {
                rumlx_nax::frag<half> k0, k1;
                rumlx_nax::load_tg<PAIRS, true>(k0, ks + (j * 16) * LDK + d * 16, LDK, sc);
                rumlx_nax::load_tg<PAIRS, true>(k1, ks + (j * 16 + 16) * LDK + d * 16, LDK, sc);
                rumlx_nax::mma<float, half, half, false, true, PAIRS>(s[j], s[j + 1], qf[d], k0, k1);
            }
        }

        // 2. Apply scale_log2 + bounds/causal mask
        const bool edge = (chunk_len < int(BK)) || CAUSAL;
        const int row0 = q_row_sg + int(sc.y);
        const int row1 = row0 + 8;
#pragma clang loop unroll(full)
        for (short j = 0; j < short(KF); ++j) {
#pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) {
                float v = s[j][e] * scale_log2;
                if (edge) {
                    const int key_local = j * 16 + int(sc.x) + int(rumlx_nax::fragment_column<PAIRS>(e & 3));
                    bool masked = key_local >= chunk_len;
                    if constexpr (CAUSAL) {
                        const int k_global = k_base + key_local;
                        masked = masked || (k_global > ((e < 4) ? row0 : row1));
                    }
                    if (masked) v = -INFINITY;
                }
                s[j][e] = v;
            }
        }

        // 3. Online softmax with `fast::exp2` + register-only output rescaling!
        float n0 = m0, n1 = m1;
#pragma clang loop unroll(full)
        for (short j = 0; j < short(KF); ++j) {
            rumlx_nax::row_max(s[j], n0, n1);
        }

#pragma clang loop unroll(full)
        for (short j = 0; j < short(KF); ++j) {
#pragma clang loop unroll(full)
            for (short e = 0; e < 4; ++e) {
                s[j][e] = (n0 > -INFINITY && s[j][e] > -INFINITY) ? fast::exp2(s[j][e] - n0) : 0.0f;
            }
#pragma clang loop unroll(full)
            for (short e = 4; e < 8; ++e) {
                s[j][e] = (n1 > -INFINITY && s[j][e] > -INFINITY) ? fast::exp2(s[j][e] - n1) : 0.0f;
            }
        }

        const float f0 = (m0 == -INFINITY) ? 0.0f : ((n0 == m0) ? 1.0f : fast::exp2(m0 - n0));
        const float f1 = (m1 == -INFINITY) ? 0.0f : ((n1 == m1) ? 1.0f : fast::exp2(m1 - n1));
        m0 = n0;
        m1 = n1;
        l0 *= f0;
        l1 *= f1;
#pragma clang loop unroll(full)
        for (short j = 0; j < short(KF); ++j) {
            rumlx_nax::row_sum(s[j], l0, l1);
        }

        if (simd_any(f0 != 1.0f || f1 != 1.0f)) {
#pragma clang loop unroll(full)
            for (short d = 0; d < short(DF); ++d) {
#pragma clang loop unroll(full)
                for (short e = 0; e < 4; ++e) o[d][e] *= f0;
#pragma clang loop unroll(full)
                for (short e = 4; e < 8; ++e) o[d][e] *= f1;
            }
        }

        // 4. PV via 16x32x16 NAX MMA (PVORDER=1: outer over d, inner over j!)
        rumlx_nax::frag<half> ph[KF];
#pragma clang loop unroll(full)
        for (short j = 0; j < short(KF); ++j) ph[j] = rumlx_nax::frag<half>(s[j]);

#pragma clang loop unroll(full)
        for (short d = 0; d < short(DF); d += 2) {
#pragma clang loop unroll(full)
            for (short j = 0; j < short(KF); ++j) {
                rumlx_nax::frag<half> v0, v1;
                rumlx_nax::load_tg<PAIRS, false>(v0, vs + (j * 16) * LDK + d * 16, LDK, sc);
                rumlx_nax::load_tg<PAIRS, false>(v1, vs + (j * 16) * LDK + d * 16 + 16, LDK, sc);
                rumlx_nax::mma<float, half, half, false, false, PAIRS>(o[d], o[d + 1], ph[j], v0, v1);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ============================================================================
// Core NAX Attention Step (INT8 QK^T -> INT32 + FP16 PV, 2x QK^T hardware peak!)
// ============================================================================

template <typename IoT, uint D, uint BK, bool PAIRS, bool CAUSAL>
static inline void nax_attn_step_qk8(device const int8_t *k_i8,
                                     device const float *k_scales,
                                     device const IoT *value,
                                     size_t kv_row_stride,
                                     size_t kv_hd_off,
                                     size_t ksc_row_stride,
                                     size_t ksc_hd_off,
                                     float qsc0_log2,
                                     float qsc1_log2,
                                     int q_row_sg,
                                     int k_base,
                                     int chunk_len,
                                     bool active,
                                     short2 sc,
                                     thread rumlx_nax::frag<int8_t> (&qf)[D / 16u],
                                     thread rumlx_nax::frag<float> (&o)[D / 16u],
                                     thread float &m0,
                                     thread float &m1,
                                     thread float &l0,
                                     thread float &l1,
                                     threadgroup int8_t *ks_i8,
                                     threadgroup float *ksc_tg,
                                     threadgroup half *vs,
                                     ushort tid) {
    constexpr uint DF = D / 16u;
    constexpr uint KF = BK / 16u;
    constexpr uint LDQK = D + 16u;
    constexpr uint LDK = D + 8u;
    constexpr uint THREADS = 128u;

    for (uint idx = uint(tid); idx < BK * D; idx += THREADS) {
        const uint r = idx / D;
        const uint c = idx - r * D;
        int8_t kv = 0;
        half vv = half(0.0h);
        if (int(r) < chunk_len) {
            const size_t base = size_t(k_base + int(r)) * kv_row_stride + kv_hd_off + size_t(c);
            kv = k_i8[base];
            vv = nax_load_half<IoT>(value, base);
        }
        ks_i8[r * LDQK + c] = kv;
        vs[r * LDK + c] = vv;
    }
    if (tid < BK) {
        ksc_tg[tid] = (int(tid) < chunk_len)
                          ? k_scales[size_t(k_base + int(tid)) * ksc_row_stride + ksc_hd_off]
                          : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
        rumlx_nax::frag<int> si[KF];
#pragma clang loop unroll(full)
        for (short j = 0; j < short(KF); ++j) si[j] = 0;

#pragma clang loop unroll(full)
        for (short j = 0; j < short(KF); j += 2) {
#pragma clang loop unroll(full)
            for (short d = 0; d < short(DF); ++d) {
                rumlx_nax::frag<int8_t> k0, k1;
                rumlx_nax::load_tg<PAIRS, true>(k0, ks_i8 + (j * 16) * LDQK + d * 16, LDQK, sc);
                rumlx_nax::load_tg<PAIRS, true>(k1, ks_i8 + (j * 16 + 16) * LDQK + d * 16, LDQK, sc);
                rumlx_nax::mma<int, int8_t, int8_t, false, true, PAIRS>(si[j], si[j + 1], qf[d], k0, k1);
            }
        }

        const bool edge = (chunk_len < int(BK)) || CAUSAL;
        const int row0 = q_row_sg + int(sc.y);
        const int row1 = row0 + 8;
        rumlx_nax::frag<float> s[KF];
#pragma clang loop unroll(full)
        for (short j = 0; j < short(KF); ++j) {
#pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) {
                const int key_local = j * 16 + int(sc.x) + int(rumlx_nax::fragment_column<PAIRS>(e & 3));
                const float qsc = (e < 4) ? qsc0_log2 : qsc1_log2;
                float v = float(si[j][e]) * (qsc * ksc_tg[key_local]);
                if (edge) {
                    bool masked = key_local >= chunk_len;
                    if constexpr (CAUSAL) {
                        const int k_global = k_base + key_local;
                        masked = masked || (k_global > ((e < 4) ? row0 : row1));
                    }
                    if (masked) v = -INFINITY;
                }
                s[j][e] = v;
            }
        }

        float n0 = m0, n1 = m1;
#pragma clang loop unroll(full)
        for (short j = 0; j < short(KF); ++j) rumlx_nax::row_max(s[j], n0, n1);

#pragma clang loop unroll(full)
        for (short j = 0; j < short(KF); ++j) {
#pragma clang loop unroll(full)
            for (short e = 0; e < 4; ++e) {
                s[j][e] = (n0 > -INFINITY && s[j][e] > -INFINITY) ? fast::exp2(s[j][e] - n0) : 0.0f;
            }
#pragma clang loop unroll(full)
            for (short e = 4; e < 8; ++e) {
                s[j][e] = (n1 > -INFINITY && s[j][e] > -INFINITY) ? fast::exp2(s[j][e] - n1) : 0.0f;
            }
        }

        const float f0 = (m0 == -INFINITY) ? 0.0f : ((n0 == m0) ? 1.0f : fast::exp2(m0 - n0));
        const float f1 = (m1 == -INFINITY) ? 0.0f : ((n1 == m1) ? 1.0f : fast::exp2(m1 - n1));
        m0 = n0;
        m1 = n1;
        l0 *= f0;
        l1 *= f1;
#pragma clang loop unroll(full)
        for (short j = 0; j < short(KF); ++j) rumlx_nax::row_sum(s[j], l0, l1);

        if (simd_any(f0 != 1.0f || f1 != 1.0f)) {
#pragma clang loop unroll(full)
            for (short d = 0; d < short(DF); ++d) {
#pragma clang loop unroll(full)
                for (short e = 0; e < 4; ++e) o[d][e] *= f0;
#pragma clang loop unroll(full)
                for (short e = 4; e < 8; ++e) o[d][e] *= f1;
            }
        }

        rumlx_nax::frag<half> ph[KF];
#pragma clang loop unroll(full)
        for (short j = 0; j < short(KF); ++j) ph[j] = rumlx_nax::frag<half>(s[j]);

#pragma clang loop unroll(full)
        for (short d = 0; d < short(DF); d += 2) {
#pragma clang loop unroll(full)
            for (short j = 0; j < short(KF); ++j) {
                rumlx_nax::frag<half> v0, v1;
                rumlx_nax::load_tg<PAIRS, false>(v0, vs + (j * 16) * LDK + d * 16, LDK, sc);
                rumlx_nax::load_tg<PAIRS, false>(v1, vs + (j * 16) * LDK + d * 16 + 16, LDK, sc);
                rumlx_nax::mma<float, half, half, false, false, PAIRS>(o[d], o[d + 1], ph[j], v0, v1);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Helper to store normalized O (+ optional VSA coarse gate broadcast).
template <typename IoT, uint D, bool PAIRS, bool HAS_COARSE>
static inline void nax_attn_store(device const IoT *gate,
                                  device const float *coarse_out,
                                  device IoT *output,
                                  size_t q_row_stride,
                                  size_t q_hd_off,
                                  size_t coarse_base,
                                  int q_row_sg,
                                  int q_valid_sg,
                                  uint has_gate,
                                  short2 sc,
                                  thread rumlx_nax::frag<float> (&o)[D / 16u],
                                  float l0,
                                  float l1) {
    constexpr uint DF = D / 16u;
    const float r0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float r1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

#pragma clang loop unroll(full)
    for (short d = 0; d < short(DF); ++d) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r_local = int(sc.y) + i * 8;
            if (r_local >= q_valid_sg) continue;
            const float inv = (i == 0) ? r0 : r1;
            const size_t row_off = size_t(q_row_sg + r_local) * q_row_stride + q_hd_off;
#pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                const int col = d * 16 + int(sc.x) + int(rumlx_nax::fragment_column<PAIRS>(j));
                float val = o[d][i * 4 + j] * inv;
                if constexpr (HAS_COARSE) {
                    if (has_gate != 0u) {
                        val = fma(float(gate[row_off + size_t(col)]),
                                  coarse_out[coarse_base + size_t(col)], val);
                    }
                }
                nax_store_f32<IoT>(output, row_off + size_t(col), val);
            }
        }
    }
}

// ============================================================================
// 1. Dense / Causal GQA NAX FlashAttention (`D = 64` or `128`)
//    Grid: (ceil(tokens / 64), q_heads, 1), threadsPerThreadgroup: (128, 1, 1)
// ============================================================================

template <typename IoT, uint D, uint BK, bool PAIRS>
static inline void flash_attn_nax_core(device const IoT *query,
                                       device const IoT *key,
                                       device const IoT *value,
                                       device IoT *output,
                                       constant RumlxAttnNaxParams &p,
                                       threadgroup half *ks,
                                       threadgroup half *vs,
                                       uint2 tg,
                                       ushort tid,
                                       ushort sg) {
    constexpr uint BQ = 64u;
    constexpr uint DF = D / 16u;
    const uint q_tile_base = tg.x * BQ;
    const uint q_head = tg.y;
    if (q_tile_base >= p.tokens || q_head >= p.q_heads) return;

    const uint gqa_group = p.q_heads / max(p.kv_heads, 1u);
    const uint kv_head = q_head / max(gqa_group, 1u);
    const size_t q_row_stride = p.head_major ? size_t(D) : size_t(p.q_heads) * size_t(D);
    const size_t q_hd_off = p.head_major ? size_t(q_head) * size_t(p.tokens) * size_t(D)
                                         : size_t(q_head) * size_t(D);
    const size_t kv_row_stride = p.head_major ? size_t(D) : size_t(p.kv_heads) * size_t(D);
    const size_t kv_hd_off = p.head_major ? size_t(kv_head) * size_t(p.tokens) * size_t(D)
                                          : size_t(kv_head) * size_t(D);

    const int q_row_sg = int(q_tile_base + uint(sg) * 16u);
    const int q_valid_sg = max(0, min(16, int(p.tokens) - q_row_sg));
    const bool active = q_valid_sg > 0;
    const short2 sc = rumlx_nax::coord<PAIRS>();

    rumlx_nax::frag<half> qf[DF];
    rumlx_nax::frag<float> o[DF];
    if (active) {
        const device IoT *q_sg_ptr = query + size_t(q_row_sg) * q_row_stride + q_hd_off;
#pragma clang loop unroll(full)
        for (short d = 0; d < short(DF); ++d) {
            qf[d] = rumlx_nax::load_block<PAIRS, true, false, half, IoT>(
                q_sg_ptr + d * 16, int(q_row_stride), q_valid_sg, 16, sc);
            o[d] = 0.0f;
        }
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    const uint k_limit = p.causal ? min(p.tokens, q_tile_base + BQ) : p.tokens;
    if (p.causal) {
        for (uint kb = 0; kb < k_limit; kb += BK) {
            const int chunk_len = int(min(BK, k_limit - kb));
            nax_attn_step_fp16<IoT, D, BK, PAIRS, true>(
                key, value, kv_row_stride, kv_hd_off, p.scale_log2, q_row_sg, int(kb), chunk_len,
                active, sc, qf, o, m0, m1, l0, l1, ks, vs, tid);
        }
    } else {
        for (uint kb = 0; kb < k_limit; kb += BK) {
            const int chunk_len = int(min(BK, k_limit - kb));
            nax_attn_step_fp16<IoT, D, BK, PAIRS, false>(
                key, value, kv_row_stride, kv_hd_off, p.scale_log2, q_row_sg, int(kb), chunk_len,
                active, sc, qf, o, m0, m1, l0, l1, ks, vs, tid);
        }
    }

    if (active) {
        nax_attn_store<IoT, D, PAIRS, false>(
            output, nullptr, output, q_row_stride, q_hd_off, 0u, q_row_sg, q_valid_sg, 0u, sc, o, l0, l1);
    }
}

// ============================================================================
// 2. VSA Fine Sparse NAX Attention + Coarse Broadcast Gate (`D = 64` or `128`)
//    Grid: (ceil(max_tile_len / 64), num_tiles, heads), threadsPerThreadgroup: (128, 1, 1)
// ============================================================================

template <typename IoT, uint D, uint BK, bool PAIRS>
static inline void vsa_fine_nax_core(device const IoT *query,
                                     device const IoT *key,
                                     device const IoT *value,
                                     device const IoT *gate,
                                     device const float *coarse_out,
                                     device const uint *tile_starts,
                                     device const uint *tile_lengths,
                                     device const uint *selected_tiles,
                                     device IoT *output,
                                     constant RumlxAttnNaxParams &p,
                                     threadgroup half *ks,
                                     threadgroup half *vs,
                                     uint3 tg,
                                     ushort tid,
                                     ushort sg) {
    constexpr uint BQ = 64u;
    constexpr uint DF = D / 16u;
    const uint qt = tg.y;
    const uint head = tg.z;
    if (qt >= p.num_tiles || head >= p.q_heads) return;

    const uint q_start = tile_starts[qt];
    const uint q_len = tile_lengths[qt];
    const uint local_base = tg.x * BQ;
    if (local_base >= q_len) return;

    const uint q_tile_base = q_start + local_base;
    const uint q_tile_valid = min(BQ, q_len - local_base);
    const size_t row_stride = p.head_major ? size_t(D) : size_t(p.q_heads) * size_t(D);
    const size_t hd_off = p.head_major ? size_t(head) * size_t(p.tokens) * size_t(D)
                                       : size_t(head) * size_t(D);

    const int q_row_sg = int(q_tile_base + uint(sg) * 16u);
    const int q_valid_sg = max(0, min(16, int(q_tile_valid) - int(uint(sg) * 16u)));
    const bool active = q_valid_sg > 0;
    const short2 sc = rumlx_nax::coord<PAIRS>();

    rumlx_nax::frag<half> qf[DF];
    rumlx_nax::frag<float> o[DF];
    if (active) {
        const device IoT *q_sg_ptr = query + size_t(q_row_sg) * row_stride + hd_off;
#pragma clang loop unroll(full)
        for (short d = 0; d < short(DF); ++d) {
            qf[d] = rumlx_nax::load_block<PAIRS, true, false, half, IoT>(
                q_sg_ptr + d * 16, int(row_stride), q_valid_sg, 16, sc);
            o[d] = 0.0f;
        }
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    const device uint *list = selected_tiles +
                              (size_t(head) * size_t(p.num_tiles) + size_t(qt)) * size_t(p.num_tiles + 1u);
    const uint sel_count = list[0];

    for (uint it = 0; it < sel_count; ++it) {
        const uint kt = list[1u + it];
        const uint k_start = tile_starts[kt];
        const uint k_len = tile_lengths[kt];
        for (uint ko = 0; ko < k_len; ko += BK) {
            const int chunk_len = int(min(BK, k_len - ko));
            nax_attn_step_fp16<IoT, D, BK, PAIRS, false>(
                key, value, row_stride, hd_off, p.scale_log2, q_row_sg, int(k_start + ko),
                chunk_len, active, sc, qf, o, m0, m1, l0, l1, ks, vs, tid);
        }
    }

    if (active) {
        const size_t coarse_base = (size_t(qt) * size_t(p.q_heads) + size_t(head)) * size_t(D);
        nax_attn_store<IoT, D, PAIRS, true>(
            gate, coarse_out, output, row_stride, hd_off, coarse_base, q_row_sg, q_valid_sg,
            p.has_gate, sc, o, l0, l1);
    }
}

// ============================================================================
// 3. INT8 QK Quantized Dense & VSA NAX Attention (`D = 64` or `128`)
// ============================================================================

template <typename IoT, uint D, uint BK, bool PAIRS>
static inline void flash_attn_nax_qk8_core(device const int8_t *q_i8,
                                           device const int8_t *k_i8,
                                           device const float *q_scales,
                                           device const float *k_scales,
                                           device const IoT *value,
                                           device IoT *output,
                                           constant RumlxAttnNaxParams &p,
                                           threadgroup int8_t *ks_i8,
                                           threadgroup float *ksc_tg,
                                           threadgroup half *vs,
                                           uint2 tg,
                                           ushort tid,
                                           ushort sg) {
    constexpr uint BQ = 64u;
    constexpr uint DF = D / 16u;
    const uint q_tile_base = tg.x * BQ;
    const uint q_head = tg.y;
    if (q_tile_base >= p.tokens || q_head >= p.q_heads) return;

    const uint gqa_group = p.q_heads / max(p.kv_heads, 1u);
    const uint kv_head = q_head / max(gqa_group, 1u);
    const size_t q_row_stride = p.head_major ? size_t(D) : size_t(p.q_heads) * size_t(D);
    const size_t q_hd_off = p.head_major ? size_t(q_head) * size_t(p.tokens) * size_t(D)
                                         : size_t(q_head) * size_t(D);
    const size_t kv_row_stride = p.head_major ? size_t(D) : size_t(p.kv_heads) * size_t(D);
    const size_t kv_hd_off = p.head_major ? size_t(kv_head) * size_t(p.tokens) * size_t(D)
                                          : size_t(kv_head) * size_t(D);
    const size_t qsc_row_stride = p.head_major ? 1u : size_t(p.q_heads);
    const size_t qsc_hd_off = p.head_major ? size_t(q_head) * size_t(p.tokens) : size_t(q_head);
    const size_t ksc_row_stride = p.head_major ? 1u : size_t(p.kv_heads);
    const size_t ksc_hd_off = p.head_major ? size_t(kv_head) * size_t(p.tokens) : size_t(kv_head);

    const int q_row_sg = int(q_tile_base + uint(sg) * 16u);
    const int q_valid_sg = max(0, min(16, int(p.tokens) - q_row_sg));
    const bool active = q_valid_sg > 0;
    const short2 sc = rumlx_nax::coord<PAIRS>();

    rumlx_nax::frag<int8_t> qf[DF];
    rumlx_nax::frag<float> o[DF];
    float qsc0_log2 = 0.0f, qsc1_log2 = 0.0f;
    if (active) {
        const device int8_t *q_sg_ptr = q_i8 + size_t(q_row_sg) * q_row_stride + q_hd_off;
#pragma clang loop unroll(full)
        for (short d = 0; d < short(DF); ++d) {
            qf[d] = rumlx_nax::load_block<PAIRS, true, false, int8_t, int8_t>(
                q_sg_ptr + d * 16, int(q_row_stride), q_valid_sg, 16, sc);
            o[d] = 0.0f;
        }
        qsc0_log2 = (int(sc.y) < q_valid_sg)
                        ? (q_scales[size_t(q_row_sg + int(sc.y)) * qsc_row_stride + qsc_hd_off] * p.scale_log2)
                        : 0.0f;
        qsc1_log2 = (int(sc.y) + 8 < q_valid_sg)
                        ? (q_scales[size_t(q_row_sg + int(sc.y) + 8) * qsc_row_stride + qsc_hd_off] * p.scale_log2)
                        : 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    const uint k_limit = p.causal ? min(p.tokens, q_tile_base + BQ) : p.tokens;
    if (p.causal) {
        for (uint kb = 0; kb < k_limit; kb += BK) {
            const int chunk_len = int(min(BK, k_limit - kb));
            nax_attn_step_qk8<IoT, D, BK, PAIRS, true>(
                k_i8, k_scales, value, kv_row_stride, kv_hd_off, ksc_row_stride, ksc_hd_off,
                qsc0_log2, qsc1_log2, q_row_sg, int(kb), chunk_len, active, sc,
                qf, o, m0, m1, l0, l1, ks_i8, ksc_tg, vs, tid);
        }
    } else {
        for (uint kb = 0; kb < k_limit; kb += BK) {
            const int chunk_len = int(min(BK, k_limit - kb));
            nax_attn_step_qk8<IoT, D, BK, PAIRS, false>(
                k_i8, k_scales, value, kv_row_stride, kv_hd_off, ksc_row_stride, ksc_hd_off,
                qsc0_log2, qsc1_log2, q_row_sg, int(kb), chunk_len, active, sc,
                qf, o, m0, m1, l0, l1, ks_i8, ksc_tg, vs, tid);
        }
    }

    if (active) {
        nax_attn_store<IoT, D, PAIRS, false>(
            output, nullptr, output, q_row_stride, q_hd_off, 0u, q_row_sg, q_valid_sg, 0u, sc, o, l0, l1);
    }
}

template <typename IoT, uint D, uint BK, bool PAIRS>
static inline void vsa_fine_nax_qk8_core(device const int8_t *q_i8,
                                         device const int8_t *k_i8,
                                         device const float *q_scales,
                                         device const float *k_scales,
                                         device const IoT *value,
                                         device const IoT *gate,
                                         device const float *coarse_out,
                                         device const uint *tile_starts,
                                         device const uint *tile_lengths,
                                         device const uint *selected_tiles,
                                         device IoT *output,
                                         constant RumlxAttnNaxParams &p,
                                         threadgroup int8_t *ks_i8,
                                         threadgroup float *ksc_tg,
                                         threadgroup half *vs,
                                         uint3 tg,
                                         ushort tid,
                                         ushort sg) {
    constexpr uint BQ = 64u;
    constexpr uint DF = D / 16u;
    const uint qt = tg.y;
    const uint head = tg.z;
    if (qt >= p.num_tiles || head >= p.q_heads) return;

    const uint q_start = tile_starts[qt];
    const uint q_len = tile_lengths[qt];
    const uint local_base = tg.x * BQ;
    if (local_base >= q_len) return;

    const uint q_tile_base = q_start + local_base;
    const uint q_tile_valid = min(BQ, q_len - local_base);
    const size_t row_stride = p.head_major ? size_t(D) : size_t(p.q_heads) * size_t(D);
    const size_t hd_off = p.head_major ? size_t(head) * size_t(p.tokens) * size_t(D)
                                       : size_t(head) * size_t(D);
    const size_t sc_row_stride = p.head_major ? 1u : size_t(p.q_heads);
    const size_t sc_hd_off = p.head_major ? size_t(head) * size_t(p.tokens) : size_t(head);

    const int q_row_sg = int(q_tile_base + uint(sg) * 16u);
    const int q_valid_sg = max(0, min(16, int(q_tile_valid) - int(uint(sg) * 16u)));
    const bool active = q_valid_sg > 0;
    const short2 sc = rumlx_nax::coord<PAIRS>();

    rumlx_nax::frag<int8_t> qf[DF];
    rumlx_nax::frag<float> o[DF];
    float qsc0_log2 = 0.0f, qsc1_log2 = 0.0f;
    if (active) {
        const device int8_t *q_sg_ptr = q_i8 + size_t(q_row_sg) * row_stride + hd_off;
#pragma clang loop unroll(full)
        for (short d = 0; d < short(DF); ++d) {
            qf[d] = rumlx_nax::load_block<PAIRS, true, false, int8_t, int8_t>(
                q_sg_ptr + d * 16, int(row_stride), q_valid_sg, 16, sc);
            o[d] = 0.0f;
        }
        qsc0_log2 = (int(sc.y) < q_valid_sg)
                        ? (q_scales[size_t(q_row_sg + int(sc.y)) * sc_row_stride + sc_hd_off] * p.scale_log2)
                        : 0.0f;
        qsc1_log2 = (int(sc.y) + 8 < q_valid_sg)
                        ? (q_scales[size_t(q_row_sg + int(sc.y) + 8) * sc_row_stride + sc_hd_off] * p.scale_log2)
                        : 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    const device uint *list = selected_tiles +
                              (size_t(head) * size_t(p.num_tiles) + size_t(qt)) * size_t(p.num_tiles + 1u);
    const uint sel_count = list[0];

    for (uint it = 0; it < sel_count; ++it) {
        const uint kt = list[1u + it];
        const uint k_start = tile_starts[kt];
        const uint k_len = tile_lengths[kt];
        for (uint ko = 0; ko < k_len; ko += BK) {
            const int chunk_len = int(min(BK, k_len - ko));
            nax_attn_step_qk8<IoT, D, BK, PAIRS, false>(
                k_i8, k_scales, value, row_stride, hd_off, sc_row_stride, sc_hd_off,
                qsc0_log2, qsc1_log2, q_row_sg, int(k_start + ko), chunk_len, active, sc,
                qf, o, m0, m1, l0, l1, ks_i8, ksc_tg, vs, tid);
        }
    }

    if (active) {
        const size_t coarse_base = (size_t(qt) * size_t(p.q_heads) + size_t(head)) * size_t(D);
        nax_attn_store<IoT, D, PAIRS, true>(
            gate, coarse_out, output, row_stride, hd_off, coarse_base, q_row_sg, q_valid_sg,
            p.has_gate, sc, o, l0, l1);
    }
}

// ============================================================================
// Concrete Metal 4 NAX Attention Entry Points — compiled via `newLibraryWithSource:` with
// `RUMLX_FRAG_PAIRS = 0` (M5/M6 Consecutive) or `1` (M1-M4 macOS 26+ Pairs).
// ============================================================================

#ifndef RUMLX_FRAG_PAIRS
#define RUMLX_FRAG_PAIRS 0
#endif

constant constexpr bool ATTN_PAIRS = (RUMLX_FRAG_PAIRS != 0);

#define DEFINE_FLASH_NAX_KERNEL(NAME, IOT, D, BK)                                                  \
    [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                  \
        device const IOT *query [[buffer(0)]],                                                     \
        device const IOT *key [[buffer(1)]],                                                       \
        device const IOT *value [[buffer(2)]],                                                     \
        device IOT *output [[buffer(3)]],                                                          \
        constant RumlxAttnNaxParams &p [[buffer(4)]],                                              \
        uint2 tg [[threadgroup_position_in_grid]],                                                 \
        ushort tid [[thread_index_in_threadgroup]],                                                \
        ushort sg [[simdgroup_index_in_threadgroup]]) {                                            \
        threadgroup half ks[BK * (D + 8u)];                                                        \
        threadgroup half vs[BK * (D + 8u)];                                                        \
        flash_attn_nax_core<IOT, D, BK, ATTN_PAIRS>(query, key, value, output, p, ks, vs, tg, tid, sg); \
    }

#define DEFINE_VSA_NAX_KERNEL(NAME, IOT, D, BK)                                                    \
    [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                  \
        device const IOT *query [[buffer(0)]],                                                     \
        device const IOT *key [[buffer(1)]],                                                       \
        device const IOT *value [[buffer(2)]],                                                     \
        device const IOT *gate [[buffer(3)]],                                                      \
        device const float *coarse_out [[buffer(4)]],                                              \
        device const uint *tile_starts [[buffer(5)]],                                              \
        device const uint *tile_lengths [[buffer(6)]],                                             \
        device const uint *selected_tiles [[buffer(7)]],                                           \
        device IOT *output [[buffer(8)]],                                                          \
        constant RumlxAttnNaxParams &p [[buffer(9)]],                                              \
        uint3 tg [[threadgroup_position_in_grid]],                                                 \
        ushort tid [[thread_index_in_threadgroup]],                                                \
        ushort sg [[simdgroup_index_in_threadgroup]]) {                                            \
        threadgroup half ks[BK * (D + 8u)];                                                        \
        threadgroup half vs[BK * (D + 8u)];                                                        \
        vsa_fine_nax_core<IOT, D, BK, ATTN_PAIRS>(                                                 \
            query, key, value, gate, coarse_out, tile_starts, tile_lengths, selected_tiles,        \
            output, p, ks, vs, tg, tid, sg);                                                       \
    }

#define DEFINE_FLASH_QK8_KERNEL(NAME, IOT, D, BK)                                                  \
    [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                  \
        device const int8_t *q_i8 [[buffer(0)]],                                                   \
        device const int8_t *k_i8 [[buffer(1)]],                                                   \
        device const float *q_scales [[buffer(2)]],                                                \
        device const float *k_scales [[buffer(3)]],                                                \
        device const IOT *value [[buffer(4)]],                                                     \
        device IOT *output [[buffer(5)]],                                                          \
        constant RumlxAttnNaxParams &p [[buffer(6)]],                                              \
        uint2 tg [[threadgroup_position_in_grid]],                                                 \
        ushort tid [[thread_index_in_threadgroup]],                                                \
        ushort sg [[simdgroup_index_in_threadgroup]]) {                                            \
        threadgroup int8_t ks_i8[BK * (D + 16u)];                                                  \
        threadgroup float ksc_tg[BK];                                                              \
        threadgroup half vs[BK * (D + 8u)];                                                        \
        flash_attn_nax_qk8_core<IOT, D, BK, ATTN_PAIRS>(                                           \
            q_i8, k_i8, q_scales, k_scales, value, output, p, ks_i8, ksc_tg, vs, tg, tid, sg);     \
    }

#define DEFINE_VSA_QK8_KERNEL(NAME, IOT, D, BK)                                                    \
    [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                  \
        device const int8_t *q_i8 [[buffer(0)]],                                                   \
        device const int8_t *k_i8 [[buffer(1)]],                                                   \
        device const float *q_scales [[buffer(2)]],                                                \
        device const float *k_scales [[buffer(3)]],                                                \
        device const IOT *value [[buffer(4)]],                                                     \
        device const IOT *gate [[buffer(5)]],                                                      \
        device const float *coarse_out [[buffer(6)]],                                              \
        device const uint *tile_starts [[buffer(7)]],                                              \
        device const uint *tile_lengths [[buffer(8)]],                                             \
        device const uint *selected_tiles [[buffer(9)]],                                           \
        device IOT *output [[buffer(10)]],                                                         \
        constant RumlxAttnNaxParams &p [[buffer(11)]],                                             \
        uint3 tg [[threadgroup_position_in_grid]],                                                 \
        ushort tid [[thread_index_in_threadgroup]],                                                \
        ushort sg [[simdgroup_index_in_threadgroup]]) {                                            \
        threadgroup int8_t ks_i8[BK * (D + 16u)];                                                  \
        threadgroup float ksc_tg[BK];                                                              \
        threadgroup half vs[BK * (D + 8u)];                                                        \
        vsa_fine_nax_qk8_core<IOT, D, BK, ATTN_PAIRS>(                                             \
            q_i8, k_i8, q_scales, k_scales, value, gate, coarse_out, tile_starts, tile_lengths,    \
            selected_tiles, output, p, ks_i8, ksc_tg, vs, tg, tid, sg);                            \
    }

// Dense & Causal GQA FlashAttention (BK=64 for D=64, BK=32 for D=128)
DEFINE_FLASH_NAX_KERNEL(flash_attn_dense_nax_f16_d64,   half,   64u,  64u)
DEFINE_FLASH_NAX_KERNEL(flash_attn_dense_nax_f16_d128,  half,  128u,  32u)
DEFINE_FLASH_NAX_KERNEL(flash_attn_dense_nax_bf16_d64,  bfloat, 64u,  64u)
DEFINE_FLASH_NAX_KERNEL(flash_attn_dense_nax_bf16_d128, bfloat,128u,  32u)
DEFINE_FLASH_NAX_KERNEL(flash_attn_dense_nax_f32_d64,   float,  64u,  64u)
DEFINE_FLASH_NAX_KERNEL(flash_attn_dense_nax_f32_d128,  float, 128u,  32u)

// VSA Fine Sparse Attention
DEFINE_VSA_NAX_KERNEL(vsa_fine_nax_f16_d64,   half,   64u, 64u)
DEFINE_VSA_NAX_KERNEL(vsa_fine_nax_f16_d128,  half,  128u, 32u)
DEFINE_VSA_NAX_KERNEL(vsa_fine_nax_bf16_d64,  bfloat, 64u, 64u)
DEFINE_VSA_NAX_KERNEL(vsa_fine_nax_bf16_d128, bfloat,128u, 32u)
DEFINE_VSA_NAX_KERNEL(vsa_fine_nax_f32_d64,   float,  64u, 64u)
DEFINE_VSA_NAX_KERNEL(vsa_fine_nax_f32_d128,  float, 128u, 32u)

// INT8 QK Quantized Dense & VSA NAX Attention (BK=32 for D=128 -> 13.6 KiB TG for 2x occupancy!)
DEFINE_FLASH_QK8_KERNEL(flash_attn_dense_nax_qk8_f16_d64,   half,   64u, 64u)
DEFINE_FLASH_QK8_KERNEL(flash_attn_dense_nax_qk8_f16_d128,  half,  128u, 32u)
DEFINE_FLASH_QK8_KERNEL(flash_attn_dense_nax_qk8_bf16_d64,  bfloat, 64u, 64u)
DEFINE_FLASH_QK8_KERNEL(flash_attn_dense_nax_qk8_bf16_d128, bfloat,128u, 32u)
DEFINE_FLASH_QK8_KERNEL(flash_attn_dense_nax_qk8_f32_d64,   float,  64u, 64u)
DEFINE_FLASH_QK8_KERNEL(flash_attn_dense_nax_qk8_f32_d128,  float, 128u, 32u)

DEFINE_VSA_QK8_KERNEL(vsa_fine_nax_qk8_f16_d64,   half,   64u, 64u)
DEFINE_VSA_QK8_KERNEL(vsa_fine_nax_qk8_f16_d128,  half,  128u, 32u)
DEFINE_VSA_QK8_KERNEL(vsa_fine_nax_qk8_bf16_d64,  bfloat, 64u, 64u)
DEFINE_VSA_QK8_KERNEL(vsa_fine_nax_qk8_bf16_d128, bfloat,128u, 32u)
DEFINE_VSA_QK8_KERNEL(vsa_fine_nax_qk8_f32_d64,   float,  64u, 64u)
DEFINE_VSA_QK8_KERNEL(vsa_fine_nax_qk8_f32_d128,  float, 128u, 32u)
