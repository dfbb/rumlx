// Video Sparse Attention (VSA), Dense FlashAttention & Causal GQA Attention kernels
// compiled into `rumlx_base.metallib` (-std=metal3.1, compatible across ALL Apple Silicon M1-M6).
//
// Upgrades included (P0-2 & P0-6):
//   1. Eliminates the 8x8 diagonal matrix-multiply scaling defect in `flash_attn_step_kv_chunk`:
//      uses direct register `simdgroup_float8x8::thread_elements()` row scaling + `fast::exp2`
//      with `scale_log2` (zero TG round-trip, zero 16x FP32 MMA overhead!).
//   2. Replaces O(T_video^2) nested selection loop in `vsa_coarse_select` with 32-bit bit-by-bit
//      Radix Top-K (`ordered_bits` + `simd_prefix_exclusive_sum`, O(32 * T / 256))!
//   3. Vectorizes `vsa_pool_qkv_{f32,f16,bf16}` with 4-wide loads (`float4`/`half4`/`ushort4`).
//   4. Adds full-GPU Causal GQA Attention (`causal_gqa_attn_{f16,bf16,f32}_d{64,128,256}`) for
//      Qwen3-VL-32B TextEncoder (64Q / 8KV GQA + causal mask + upper-triangle skip).

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "params.h"

using namespace metal;

constant constexpr float LOG2E_F = 1.4426950408889634f;

static inline float bf16_bits_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

static inline ushort f32_to_bf16_bits(float v) {
    uint u = as_type<uint>(v);
    uint lsb = (u >> 16) & 1u;
    return ushort((u + 0x7FFFu + lsb) >> 16);
}

static inline half f32_to_half_clamped(float v) {
    return half(clamp(v, -65504.0f, 65504.0f));
}

static inline uint ordered_bits_f32(float value) {
    const uint bits = as_type<uint>(value);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// IO precision helpers: IoMode 0 = float, 1 = half (FP16), 2 = ushort (BF16).
template <typename IoT, int IoMode>
static inline float io_load_f32(device const IoT *ptr, size_t idx) {
    return float(ptr[idx]);
}

template <>
inline float io_load_f32<ushort, 2>(device const ushort *ptr, size_t idx) {
    return bf16_bits_to_f32(ptr[idx]);
}

template <typename IoT, int IoMode>
static inline float4 io_load_f32x4(device const IoT *ptr, size_t idx) {
    return float4(*(device const vec<IoT, 4> *)(ptr + idx));
}

template <>
inline float4 io_load_f32x4<ushort, 2>(device const ushort *ptr, size_t idx) {
    const ushort4 raw = *(device const ushort4 *)(ptr + idx);
    return float4(bf16_bits_to_f32(raw.x), bf16_bits_to_f32(raw.y),
                  bf16_bits_to_f32(raw.z), bf16_bits_to_f32(raw.w));
}

template <typename IoT, int IoMode>
static inline half io_load_half(device const IoT *ptr, size_t idx) {
    return f32_to_half_clamped(float(ptr[idx]));
}

template <>
inline half io_load_half<half, 1>(device const half *ptr, size_t idx) {
    return ptr[idx];
}

template <>
inline half io_load_half<ushort, 2>(device const ushort *ptr, size_t idx) {
    return f32_to_half_clamped(bf16_bits_to_f32(ptr[idx]));
}

template <typename IoT, int IoMode>
static inline void io_store_f32(device IoT *ptr, size_t idx, float v) {
    ptr[idx] = IoT(v);
}

template <>
inline void io_store_f32<half, 1>(device half *ptr, size_t idx, float v) {
    ptr[idx] = f32_to_half_clamped(v);
}

template <>
inline void io_store_f32<ushort, 2>(device ushort *ptr, size_t idx, float v) {
    ptr[idx] = f32_to_bf16_bits(v);
}

// ============================================================================
// Stage 1: Vectorized Tile Mean-Pooling for Q, K, V (`vsa_pool_qkv_{f32,f16,bf16}`)
// Grid: (ceil(head_dim / 4), heads, num_tiles) when head_dim % 4 == 0,
//       or (head_dim, heads, num_tiles) via scalar fallback.
// Actually supports grid.x = ceil(head_dim / 4) for vectorized 4-wide path!
// ============================================================================

template <typename IoT, int IoMode, bool HEAD_MAJOR>
static inline void vsa_pool_qkv_vec4_impl(device const IoT *query,
                                          device const IoT *key,
                                          device const IoT *value,
                                          device const uint *tile_starts,
                                          device const uint *tile_lengths,
                                          device float *pooled,
                                          constant RumlxVsaParams &p,
                                          uint3 gid) {
    const uint d0 = gid.x * 4u;
    const uint h = gid.y;
    const uint t = gid.z;
    if (d0 >= p.head_dim || h >= p.heads || t >= p.num_tiles) return;

    const uint start = tile_starts[t];
    const uint len = tile_lengths[t];
    const size_t stride = HEAD_MAJOR ? size_t(p.head_dim) : size_t(p.heads) * size_t(p.head_dim);
    const size_t hd_off = HEAD_MAJOR
                              ? (size_t(h) * size_t(p.tokens) * size_t(p.head_dim) + size_t(d0))
                              : (size_t(h) * size_t(p.head_dim) + size_t(d0));
    const float inv = (len > 0u) ? (1.0f / float(len)) : 0.0f;
    const size_t plane = size_t(p.num_tiles) * size_t(p.heads) * size_t(p.head_dim);
    const size_t out_idx = (size_t(t) * size_t(p.heads) + size_t(h)) * size_t(p.head_dim) + size_t(d0);

    if (d0 + 4u <= p.head_dim && ((p.head_dim & 3u) == 0u)) {
        float4 qs = float4(0.0f), ks = float4(0.0f), vs = float4(0.0f);
        for (uint i = 0; i < len; ++i) {
            const size_t idx = size_t(start + i) * stride + hd_off;
            qs += io_load_f32x4<IoT, IoMode>(query, idx);
            ks += io_load_f32x4<IoT, IoMode>(key, idx);
            vs += io_load_f32x4<IoT, IoMode>(value, idx);
        }
        *(device float4 *)(pooled + out_idx) = qs * inv;
        *(device float4 *)(pooled + plane + out_idx) = ks * inv;
        *(device float4 *)(pooled + 2u * plane + out_idx) = vs * inv;
    } else {
        for (uint k = 0; k < 4u && (d0 + k) < p.head_dim; ++k) {
            float qs = 0.0f, ks = 0.0f, vs = 0.0f;
            for (uint i = 0; i < len; ++i) {
                const size_t idx = size_t(start + i) * stride + hd_off + size_t(k);
                qs += io_load_f32<IoT, IoMode>(query, idx);
                ks += io_load_f32<IoT, IoMode>(key, idx);
                vs += io_load_f32<IoT, IoMode>(value, idx);
            }
            pooled[out_idx + k] = qs * inv;
            pooled[plane + out_idx + k] = ks * inv;
            pooled[2u * plane + out_idx + k] = vs * inv;
        }
    }
}

kernel void vsa_pool_qkv_f32(device const float *query [[buffer(0)]],
                             device const float *key [[buffer(1)]],
                             device const float *value [[buffer(2)]],
                             device const uint *tile_starts [[buffer(3)]],
                             device const uint *tile_lengths [[buffer(4)]],
                             device float *pooled [[buffer(5)]],
                             constant RumlxVsaParams &p [[buffer(6)]],
                             uint3 gid [[thread_position_in_grid]]) {
    vsa_pool_qkv_vec4_impl<float, 0, false>(query, key, value, tile_starts, tile_lengths, pooled, p, gid);
}

kernel void vsa_pool_qkv_f16(device const half *query [[buffer(0)]],
                             device const half *key [[buffer(1)]],
                             device const half *value [[buffer(2)]],
                             device const uint *tile_starts [[buffer(3)]],
                             device const uint *tile_lengths [[buffer(4)]],
                             device float *pooled [[buffer(5)]],
                             constant RumlxVsaParams &p [[buffer(6)]],
                             uint3 gid [[thread_position_in_grid]]) {
    vsa_pool_qkv_vec4_impl<half, 1, false>(query, key, value, tile_starts, tile_lengths, pooled, p, gid);
}

kernel void vsa_pool_qkv_bf16(device const ushort *query [[buffer(0)]],
                              device const ushort *key [[buffer(1)]],
                              device const ushort *value [[buffer(2)]],
                              device const uint *tile_starts [[buffer(3)]],
                              device const uint *tile_lengths [[buffer(4)]],
                              device float *pooled [[buffer(5)]],
                              constant RumlxVsaParams &p [[buffer(6)]],
                              uint3 gid [[thread_position_in_grid]]) {
    vsa_pool_qkv_vec4_impl<ushort, 2, false>(query, key, value, tile_starts, tile_lengths, pooled, p, gid);
}

kernel void vsa_pool_qkv_hm_f32(device const float *query [[buffer(0)]],
                                device const float *key [[buffer(1)]],
                                device const float *value [[buffer(2)]],
                                device const uint *tile_starts [[buffer(3)]],
                                device const uint *tile_lengths [[buffer(4)]],
                                device float *pooled [[buffer(5)]],
                                constant RumlxVsaParams &p [[buffer(6)]],
                                uint3 gid [[thread_position_in_grid]]) {
    vsa_pool_qkv_vec4_impl<float, 0, true>(query, key, value, tile_starts, tile_lengths, pooled, p, gid);
}

kernel void vsa_pool_qkv_hm_f16(device const half *query [[buffer(0)]],
                                device const half *key [[buffer(1)]],
                                device const half *value [[buffer(2)]],
                                device const uint *tile_starts [[buffer(3)]],
                                device const uint *tile_lengths [[buffer(4)]],
                                device float *pooled [[buffer(5)]],
                                constant RumlxVsaParams &p [[buffer(6)]],
                                uint3 gid [[thread_position_in_grid]]) {
    vsa_pool_qkv_vec4_impl<half, 1, true>(query, key, value, tile_starts, tile_lengths, pooled, p, gid);
}

kernel void vsa_pool_qkv_hm_bf16(device const ushort *query [[buffer(0)]],
                                 device const ushort *key [[buffer(1)]],
                                 device const ushort *value [[buffer(2)]],
                                 device const uint *tile_starts [[buffer(3)]],
                                 device const uint *tile_lengths [[buffer(4)]],
                                 device float *pooled [[buffer(5)]],
                                 constant RumlxVsaParams &p [[buffer(6)]],
                                 uint3 gid [[thread_position_in_grid]]) {
    vsa_pool_qkv_vec4_impl<ushort, 2, true>(query, key, value, tile_starts, tile_lengths, pooled, p, gid);
}

// ============================================================================
// Stage 2: Coarse Tile Attention + O(32 * T / 256) 32-bit Radix Top-K Selection
// One threadgroup of 256 threads (8 SIMD-groups) per (head = group.x, qt = group.y).
// Threadgroup memory buffer(0): float scores[num_tiles].
// ============================================================================

static inline uint tg_sum_u32_8sg(uint v, threadgroup uint *scratch, ushort sg, ushort lane) {
    v = simd_sum(v);
    if (lane == 0) scratch[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = 0u;
    if (sg == 0) {
        total = simd_sum((lane < 8u) ? scratch[lane] : 0u);
        if (lane == 0) scratch[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}

static inline float tg_max_f32_8sg(float v, threadgroup float *scratch, ushort sg, ushort lane) {
    v = simd_max(v);
    if (lane == 0) scratch[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float r = simd_max((lane < 8u) ? scratch[lane] : -INFINITY);
        if (lane == 0) scratch[0] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}

static inline float tg_sum_f32_8sg(float v, threadgroup float *scratch, ushort sg, ushort lane) {
    v = simd_sum(v);
    if (lane == 0) scratch[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float r = simd_sum((lane < 8u) ? scratch[lane] : 0.0f);
        if (lane == 0) scratch[0] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}

kernel void vsa_coarse_select(device const float *pooled [[buffer(0)]],
                              device const uint *tile_lengths [[buffer(1)]],
                              device float *coarse_out [[buffer(2)]],
                              device uint *selected_tiles [[buffer(3)]],
                              constant RumlxVsaParams &p [[buffer(4)]],
                              threadgroup float *scores [[threadgroup(0)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              ushort local_id [[thread_index_in_threadgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]],
                              uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const uint head = group.x;
    const uint qt = group.y;
    if (head >= p.heads || qt >= p.num_tiles) return;

    const size_t stride = size_t(p.heads) * size_t(p.head_dim);
    const size_t plane = size_t(p.num_tiles) * stride;
    const device float *qp = pooled + (size_t(qt) * size_t(p.heads) + size_t(head)) * size_t(p.head_dim);
    const device float *kp = pooled + plane;
    const device float *vp = pooled + 2u * plane;

    threadgroup float f_scratch[8];
    threadgroup uint u_scratch[8];
    threadgroup float q_shared[256];

    for (uint d = local_id; d < p.head_dim; d += tg_size) {
        q_shared[d] = qp[d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2a. Vectorized S_coarse[qt, kt] = dot(Q_pool[qt], K_pool[kt]) * scale.
    float local_max = -INFINITY;
    const bool vec4_ok = ((p.head_dim & 3u) == 0u);
    for (uint kt = local_id; kt < p.num_tiles; kt += tg_size) {
        float sc = -INFINITY;
        if (tile_lengths[kt] > 0u) {
            const device float *k_row = kp + size_t(kt) * stride + size_t(head) * size_t(p.head_dim);
            float acc = 0.0f;
            if (vec4_ok) {
                float4 acc4 = float4(0.0f);
                const uint d4 = p.head_dim >> 2;
                const threadgroup float4 *q4 = (const threadgroup float4 *)q_shared;
                const device float4 *k4 = (const device float4 *)k_row;
                for (uint i = 0; i < d4; ++i) {
                    acc4 = fma(q4[i], k4[i], acc4);
                }
                acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
            } else {
                for (uint d = 0; d < p.head_dim; ++d) {
                    acc = fma(q_shared[d], k_row[d], acc);
                }
            }
            sc = acc * p.scale;
        }
        scores[kt] = sc;
        local_max = max(local_max, sc);
    }
    const float max_score = tg_max_f32_8sg(local_max, f_scratch, sg, lane);

    // 2b. O(32 * T / 256) 32-bit Radix Bit-by-Bit Top-K Selection!
    // Exact deterministic tie-breaking (lower tile index wins) with prefix tiles preserved first.
    device uint *list = selected_tiles +
                        (size_t(head) * size_t(p.num_tiles) + size_t(qt)) * size_t(p.num_tiles + 1u);
    const uint video_tiles = p.num_tiles - p.prefix_tiles;
    const uint kept = min(p.kept_video_tiles, video_tiles);
    const bool dense = (qt < p.prefix_tiles) || (kept >= video_tiles);

    if (dense) {
        for (uint kt = local_id; kt < p.num_tiles; kt += tg_size) {
            list[1u + kt] = kt;
        }
        if (local_id == 0u) {
            list[0] = p.num_tiles;
        }
    } else {
        // Find the `kept`-th largest ordered-bit key across `[prefix_tiles, num_tiles)`.
        uint threshold = 0u;
        uint ties = kept;
        for (int bit = 31; bit >= 0; --bit) {
            const uint high_mask = (bit == 31) ? 0u : (~0u << (bit + 1));
            uint ones = 0u;
            for (uint kt = p.prefix_tiles + local_id; kt < p.num_tiles; kt += tg_size) {
                const uint bits = ordered_bits_f32(scores[kt]);
                if (((bits & high_mask) == threshold) && (((bits >> bit) & 1u) != 0u)) {
                    ones += 1u;
                }
            }
            const uint total = tg_sum_u32_8sg(ones, u_scratch, sg, lane);
            if (total >= ties) {
                threshold |= (1u << bit);
            } else {
                ties -= total;
            }
        }

        // Compact selected tiles using SIMD-0 prefix exclusive sum (preserves lower tile ties).
        if (sg == 0u) {
            uint count = 0u;
            uint seen_ties = 0u;
            for (uint base = 0u; base < p.num_tiles; base += 32u) {
                const uint kt = base + uint(lane);
                const bool in_range = kt < p.num_tiles;
                const bool is_video = in_range && (kt >= p.prefix_tiles);
                const uint bits = is_video ? ordered_bits_f32(scores[kt]) : 0u;
                const uint is_tie = uint(is_video && (bits == threshold));
                const uint tie_rank = seen_ties + simd_prefix_exclusive_sum(is_tie);
                seen_ties += simd_sum(is_tie);
                const uint take = uint(in_range && (!is_video || (bits > threshold) ||
                                                    (is_tie != 0u && tie_rank < ties)));
                const uint out_pos = count + simd_prefix_exclusive_sum(take);
                if (take != 0u) {
                    list[1u + out_pos] = kt;
                }
                count += simd_sum(take);
            }
            if (lane == 0u) {
                list[0] = count;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2c. Softmax(S_coarse) * V_pool -> coarse_out[qt, head, d].
    float local_sum = 0.0f;
    for (uint kt = local_id; kt < p.num_tiles; kt += tg_size) {
        const float w = (scores[kt] == -INFINITY) ? 0.0f : fast::exp2((scores[kt] - max_score) * LOG2E_F);
        scores[kt] = w;
        local_sum += w;
    }
    const float denom = tg_sum_f32_8sg(local_sum, f_scratch, sg, lane);
    const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    device float *out_row = coarse_out + (size_t(qt) * size_t(p.heads) + size_t(head)) * size_t(p.head_dim);
    for (uint d = local_id; d < p.head_dim; d += tg_size) {
        float acc = 0.0f;
        const size_t v_hd = size_t(head) * size_t(p.head_dim) + size_t(d);
        for (uint kt = 0; kt < p.num_tiles; ++kt) {
            acc = fma(scores[kt], vp[size_t(kt) * stride + v_hd], acc);
        }
        out_row[d] = acc * inv_denom;
    }
}

// ============================================================================
// Shared Upgraded Metal 3.1 `simdgroup_matrix` FlashAttention Core
//   - Direct register scaling via `o_frag[dt].thread_elements()` (ZERO 8x8 matmul!)
//   - `fast::exp2` + `scale_log2`
//   - Supports bidirectional, causal (`CAUSAL`), GQA (`kv_stride`, `kv_hd_off`),
//     and arbitrary token-major / head-major strides!
// ============================================================================

template <typename IoT, int IoMode, uint D_MAX, uint NSG, bool DUAL_KV, bool CAUSAL>
static inline void flash_attn_step_kv_chunk(device const IoT *key,
                                            device const IoT *value,
                                            size_t kv_row_stride,
                                            size_t kv_hd_off,
                                            uint head_dim,
                                            float scale_log2,
                                            uint q_row_base,
                                            uint k_base_tok,
                                            uint chunk_len,
                                            bool sg_active,
                                            thread simdgroup_half8x8 (&q_frag)[D_MAX / 8u],
                                            thread simdgroup_float8x8 (&o_frag)[D_MAX / 8u],
                                            thread float (&m_row)[8],
                                            thread float (&l_row)[8],
                                            threadgroup half *kv_buf,
                                            threadgroup float *sp_buf,
                                            ushort tid,
                                            ushort sg,
                                            ushort lane) {
    constexpr uint D_TILES = D_MAX / 8u;
    constexpr uint D_STRIDE = D_MAX + 8u;
    constexpr uint THREADS = NSG * 32u;

    threadgroup half *k_tg = kv_buf;
    threadgroup half *v_tg = DUAL_KV ? (kv_buf + 32u * D_STRIDE) : kv_buf;

    // 1. Cooperative coalesced load of K tile (and V tile when DUAL_KV) into threadgroup memory.
    for (uint idx = uint(tid); idx < 32u * D_MAX; idx += THREADS) {
        const uint kr = idx / D_MAX;
        const uint d = idx % D_MAX;
        half kv = half(0.0h);
        half vv = half(0.0h);
        if (kr < chunk_len && d < head_dim) {
            const size_t base = size_t(k_base_tok + kr) * kv_row_stride + kv_hd_off + size_t(d);
            kv = io_load_half<IoT, IoMode>(key, base);
            if (DUAL_KV) {
                vv = io_load_half<IoT, IoMode>(value, base);
            }
        }
        k_tg[kr * D_STRIDE + d] = kv;
        if (DUAL_KV) {
            v_tg[kr * D_STRIDE + d] = vv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Compute S = Q * K^T ([8, 32] FP32) and online softmax per SIMD-group.
    simdgroup_half8x8 p_frag[4];
    float row_alpha[8];
    bool all_one = true;

    if (sg_active) {
        simdgroup_float8x8 s_frag[4];
#pragma clang loop unroll(full)
        for (uint kb = 0; kb < 4u; ++kb) {
            s_frag[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

#pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) {
#pragma clang loop unroll(full)
            for (uint kb = 0; kb < 4u; ++kb) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, k_tg + (kb * 8u) * D_STRIDE + dt * 8u, D_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_frag[kb], q_frag[dt], k_frag, s_frag[kb]);
            }
        }

        threadgroup float *s_sg = sp_buf + uint(sg) * (8u * 32u);
#pragma clang loop unroll(full)
        for (uint kb = 0; kb < 4u; ++kb) {
            simdgroup_store(s_frag[kb], s_sg + kb * 8u, 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_tok = k_base_tok + uint(lane);
        const uint q_sg_base = q_row_base + uint(sg) * 8u;
        float sc_reg[8];
#pragma clang loop unroll(full)
        for (uint r = 0; r < 8u; ++r) {
            bool valid = uint(lane) < chunk_len;
            if (CAUSAL) {
                valid = valid && (k_tok <= q_sg_base + r);
            }
            sc_reg[r] = valid ? (s_sg[r * 32u + uint(lane)] * scale_log2) : -INFINITY;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup half *p_sg = (threadgroup half *)s_sg;
#pragma clang loop unroll(full)
        for (uint r = 0; r < 8u; ++r) {
            const float row_max = simd_max(sc_reg[r]);
            const float m_prev = m_row[r];
            const float m_new = max(m_prev, row_max);
            const float alpha = (m_prev == -INFINITY) ? 0.0f
                              : ((m_new == m_prev) ? 1.0f : fast::exp2(m_prev - m_new));
            const float prob = (sc_reg[r] > -INFINITY && m_new > -INFINITY)
                                   ? fast::exp2(sc_reg[r] - m_new)
                                   : 0.0f;
            const float row_sum = simd_sum(prob);
            l_row[r] = fma(l_row[r], alpha, row_sum);
            m_row[r] = m_new;
            row_alpha[r] = alpha;
            if (alpha != 1.0f) all_one = false;
            p_sg[r * 32u + uint(lane)] = half(prob);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (uint kb = 0; kb < 4u; ++kb) {
            simdgroup_load(p_frag[kb], p_sg + kb * 8u, 32u);
        }
    }

    // 3. For single-buffered D_MAX = 256, load V tile after all SIMD-groups finish reading K tile.
    if (!DUAL_KV) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = uint(tid); idx < 32u * D_MAX; idx += THREADS) {
            const uint kr = idx / D_MAX;
            const uint d = idx % D_MAX;
            half vv = half(0.0h);
            if (kr < chunk_len && d < head_dim) {
                const size_t base = size_t(k_base_tok + kr) * kv_row_stride + kv_hd_off + size_t(d);
                vv = io_load_half<IoT, IoMode>(value, base);
            }
            v_tg[kr * D_STRIDE + d] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Direct register rescaling of `o_frag` + hardware `simdgroup_matrix` P * V!
    //    Apple Silicon `simdgroup_float8x8`: both `thread_elements()[0]` and `[1]` belong to
    //    row `my_row = ((lane & 16) >> 2) | ((lane >> 1) & 3)` — verified on hardware!
    if (sg_active) {
        if (!all_one) {
            const uint my_row = ((uint(lane) & 16u) >> 2) | ((uint(lane) >> 1) & 3u);
            const float a = row_alpha[my_row];
#pragma clang loop unroll(full)
            for (uint dt = 0; dt < D_TILES; ++dt) {
                o_frag[dt].thread_elements()[0] *= a;
                o_frag[dt].thread_elements()[1] *= a;
            }
        }
#pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) {
#pragma clang loop unroll(full)
            for (uint kb = 0; kb < 4u; ++kb) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, v_tg + (kb * 8u) * D_STRIDE + dt * 8u, D_STRIDE);
                simdgroup_multiply_accumulate(o_frag[dt], p_frag[kb], v_frag, o_frag[dt]);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename IoT, int IoMode, uint D_MAX, uint NSG, bool HAS_GATE>
static inline void flash_attn_epilogue(device const IoT *gate,
                                       device const float *coarse_out,
                                       device IoT *output,
                                       size_t q_row_stride,
                                       size_t q_hd_off,
                                       size_t coarse_base,
                                       uint head_dim,
                                       uint q_row_base,
                                       uint q_valid_rows,
                                       uint has_gate,
                                       bool sg_active,
                                       thread simdgroup_float8x8 (&o_frag)[D_MAX / 8u],
                                       thread float (&l_row)[8],
                                       threadgroup float *sp_buf,
                                       ushort sg,
                                       ushort lane) {
    if (!sg_active) return;

    constexpr uint D_TILES = D_MAX / 8u;
    threadgroup float *s_sg = sp_buf + uint(sg) * (8u * 32u);
    float inv_l[8];
#pragma clang loop unroll(full)
    for (uint r = 0; r < 8u; ++r) {
        inv_l[r] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
    }

    for (uint dt_base = 0; dt_base < D_TILES; dt_base += 4u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(o_frag[dt_base + j], s_sg + j * 8u, 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint d = dt_base * 8u + uint(lane);
        if (d < head_dim) {
            const float c_val = (HAS_GATE && has_gate != 0u) ? coarse_out[coarse_base + size_t(d)] : 0.0f;
#pragma clang loop unroll(full)
            for (uint r = 0; r < 8u; ++r) {
                const uint q_local = uint(sg) * 8u + r;
                if (q_local < q_valid_rows) {
                    const size_t out_idx = size_t(q_row_base + q_local) * q_row_stride + q_hd_off + size_t(d);
                    float val = s_sg[r * 32u + uint(lane)] * inv_l[r];
                    if (HAS_GATE && has_gate != 0u) {
                        val = fma(io_load_f32<IoT, IoMode>(gate, out_idx), c_val, val);
                    }
                    io_store_f32<IoT, IoMode>(output, out_idx, val);
                }
            }
        }
    }
}

template <typename IoT, int IoMode, uint D_MAX, uint NSG>
static inline void flash_attn_load_q(device const IoT *query,
                                     size_t q_row_stride,
                                     size_t q_hd_off,
                                     uint head_dim,
                                     uint q_row_base,
                                     uint q_valid_rows,
                                     bool sg_active,
                                     thread simdgroup_half8x8 (&q_frag)[D_MAX / 8u],
                                     thread simdgroup_float8x8 (&o_frag)[D_MAX / 8u],
                                     thread float (&m_row)[8],
                                     thread float (&l_row)[8],
                                     threadgroup half *kv_buf,
                                     ushort tid,
                                     ushort sg) {
    constexpr uint BQ = NSG * 8u;
    constexpr uint D_TILES = D_MAX / 8u;
    constexpr uint D_STRIDE = D_MAX + 8u;
    constexpr uint THREADS = NSG * 32u;

    for (uint idx = uint(tid); idx < BQ * D_MAX; idx += THREADS) {
        const uint r = idx / D_MAX;
        const uint d = idx % D_MAX;
        half val = half(0.0h);
        if (r < q_valid_rows && d < head_dim) {
            val = io_load_half<IoT, IoMode>(query, size_t(q_row_base + r) * q_row_stride + q_hd_off + size_t(d));
        }
        kv_buf[r * D_STRIDE + d] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
#pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) {
            simdgroup_load(q_frag[dt], kv_buf + (uint(sg) * 8u) * D_STRIDE + dt * 8u, D_STRIDE);
            o_frag[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
#pragma clang loop unroll(full)
        for (uint r = 0; r < 8u; ++r) {
            m_row[r] = -INFINITY;
            l_row[r] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ============================================================================
// Independent Dense FlashAttention (Metal 3.1 fallback)
// ============================================================================

template <typename IoT, int IoMode, uint D_MAX, uint NSG, bool DUAL_KV>
static inline void flash_attn_dense_core(device const IoT *query,
                                         device const IoT *key,
                                         device const IoT *value,
                                         device IoT *output,
                                         constant RumlxFlashAttnParams &p,
                                         threadgroup half *kv_buf,
                                         threadgroup float *sp_buf,
                                         uint2 tg,
                                         ushort tid,
                                         ushort sg,
                                         ushort lane) {
    constexpr uint BQ = NSG * 8u;
    const uint q_row_base = tg.x * BQ;
    const uint head = tg.y;
    if (q_row_base >= p.tokens || head >= p.heads) return;

    const uint q_valid_rows = min(BQ, p.tokens - q_row_base);
    const size_t stride = size_t(p.heads) * size_t(p.head_dim);
    const size_t hd_off = size_t(head) * size_t(p.head_dim);
    const bool sg_active = (uint(sg) * 8u < q_valid_rows);
    const float scale_log2 = p.scale * LOG2E_F;

    simdgroup_half8x8 q_frag[D_MAX / 8u];
    simdgroup_float8x8 o_frag[D_MAX / 8u];
    float m_row[8];
    float l_row[8];

    flash_attn_load_q<IoT, IoMode, D_MAX, NSG>(
        query, stride, hd_off, p.head_dim, q_row_base, q_valid_rows, sg_active,
        q_frag, o_frag, m_row, l_row, kv_buf, tid, sg);

    for (uint ko = 0; ko < p.tokens; ko += 32u) {
        const uint chunk_len = min(32u, p.tokens - ko);
        flash_attn_step_kv_chunk<IoT, IoMode, D_MAX, NSG, DUAL_KV, false>(
            key, value, stride, hd_off, p.head_dim, scale_log2, q_row_base, ko, chunk_len, sg_active,
            q_frag, o_frag, m_row, l_row, kv_buf, sp_buf, tid, sg, lane);
    }

    flash_attn_epilogue<IoT, IoMode, D_MAX, NSG, false>(
        output, nullptr, output, stride, hd_off, 0u, p.head_dim, q_row_base, q_valid_rows, 0u,
        sg_active, o_frag, l_row, sp_buf, sg, lane);
}

// ============================================================================
// Causal GQA FlashAttention (for Qwen3-VL-32B TextEncoder: 64Q / 8KV GQA!)
// Grid: (ceil(tokens / BQ), q_heads, 1), threadsPerThreadgroup: (NSG * 32, 1, 1)
// ============================================================================

template <typename IoT, int IoMode, uint D_MAX, uint NSG, bool DUAL_KV>
static inline void causal_gqa_core(device const IoT *query,
                                   device const IoT *key,
                                   device const IoT *value,
                                   device IoT *output,
                                   constant RumlxAttnNaxParams &p,
                                   threadgroup half *kv_buf,
                                   threadgroup float *sp_buf,
                                   uint2 tg,
                                   ushort tid,
                                   ushort sg,
                                   ushort lane) {
    constexpr uint BQ = NSG * 8u;
    const uint q_row_base = tg.x * BQ;
    const uint q_head = tg.y;
    if (q_row_base >= p.tokens || q_head >= p.q_heads) return;

    const uint gqa_group = p.q_heads / max(p.kv_heads, 1u);
    const uint kv_head = q_head / max(gqa_group, 1u);
    const uint q_valid_rows = min(BQ, p.tokens - q_row_base);
    const size_t q_row_stride = p.head_major ? size_t(p.head_dim) : size_t(p.q_heads) * size_t(p.head_dim);
    const size_t q_hd_off = p.head_major ? size_t(q_head) * size_t(p.tokens) * size_t(p.head_dim)
                                         : size_t(q_head) * size_t(p.head_dim);
    const size_t kv_row_stride = p.head_major ? size_t(p.head_dim) : size_t(p.kv_heads) * size_t(p.head_dim);
    const size_t kv_hd_off = p.head_major ? size_t(kv_head) * size_t(p.tokens) * size_t(p.head_dim)
                                          : size_t(kv_head) * size_t(p.head_dim);
    const bool sg_active = (uint(sg) * 8u < q_valid_rows);

    simdgroup_half8x8 q_frag[D_MAX / 8u];
    simdgroup_float8x8 o_frag[D_MAX / 8u];
    float m_row[8];
    float l_row[8];

    flash_attn_load_q<IoT, IoMode, D_MAX, NSG>(
        query, q_row_stride, q_hd_off, p.head_dim, q_row_base, q_valid_rows, sg_active,
        q_frag, o_frag, m_row, l_row, kv_buf, tid, sg);

    const uint k_limit = p.causal ? min(p.tokens, q_row_base + q_valid_rows) : p.tokens;
    if (p.causal) {
        for (uint ko = 0; ko < k_limit; ko += 32u) {
            const uint chunk_len = min(32u, k_limit - ko);
            flash_attn_step_kv_chunk<IoT, IoMode, D_MAX, NSG, DUAL_KV, true>(
                key, value, kv_row_stride, kv_hd_off, p.head_dim, p.scale_log2, q_row_base, ko,
                chunk_len, sg_active, q_frag, o_frag, m_row, l_row, kv_buf, sp_buf, tid, sg, lane);
        }
    } else {
        for (uint ko = 0; ko < k_limit; ko += 32u) {
            const uint chunk_len = min(32u, k_limit - ko);
            flash_attn_step_kv_chunk<IoT, IoMode, D_MAX, NSG, DUAL_KV, false>(
                key, value, kv_row_stride, kv_hd_off, p.head_dim, p.scale_log2, q_row_base, ko,
                chunk_len, sg_active, q_frag, o_frag, m_row, l_row, kv_buf, sp_buf, tid, sg, lane);
        }
    }

    flash_attn_epilogue<IoT, IoMode, D_MAX, NSG, false>(
        output, nullptr, output, q_row_stride, q_hd_off, 0u, p.head_dim, q_row_base, q_valid_rows,
        0u, sg_active, o_frag, l_row, sp_buf, sg, lane);
}

// ============================================================================
// Stage 3: Tiled MMA VSA Fine Sparse Attention + Coarse Broadcast Gating (Metal 3.1)
// ============================================================================

template <typename IoT, int IoMode, uint D_MAX, uint NSG, bool DUAL_KV>
static inline void vsa_fine_fuse_core(device const IoT *query,
                                      device const IoT *key,
                                      device const IoT *value,
                                      device const IoT *gate,
                                      device const float *coarse_out,
                                      device const uint *tile_starts,
                                      device const uint *tile_lengths,
                                      device const uint *selected_tiles,
                                      device IoT *output,
                                      constant RumlxVsaParams &p,
                                      threadgroup half *kv_buf,
                                      threadgroup float *sp_buf,
                                      uint3 tg,
                                      ushort tid,
                                      ushort sg,
                                      ushort lane) {
    constexpr uint BQ = NSG * 8u;
    const uint qt = tg.y;
    const uint head = tg.z;
    if (qt >= p.num_tiles || head >= p.heads) return;

    const uint q_start = tile_starts[qt];
    const uint q_len = tile_lengths[qt];
    const uint local_base = tg.x * BQ;
    if (local_base >= q_len) return;

    const uint q_row_base = q_start + local_base;
    const uint q_valid_rows = min(BQ, q_len - local_base);
    const size_t stride = size_t(p.heads) * size_t(p.head_dim);
    const size_t hd_off = size_t(head) * size_t(p.head_dim);
    const bool sg_active = (uint(sg) * 8u < q_valid_rows);
    const float scale_log2 = p.scale * LOG2E_F;

    simdgroup_half8x8 q_frag[D_MAX / 8u];
    simdgroup_float8x8 o_frag[D_MAX / 8u];
    float m_row[8];
    float l_row[8];

    flash_attn_load_q<IoT, IoMode, D_MAX, NSG>(
        query, stride, hd_off, p.head_dim, q_row_base, q_valid_rows, sg_active,
        q_frag, o_frag, m_row, l_row, kv_buf, tid, sg);

    const device uint *list = selected_tiles +
                              (size_t(head) * size_t(p.num_tiles) + size_t(qt)) * size_t(p.num_tiles + 1u);
    const uint sel_count = list[0];

    for (uint it = 0; it < sel_count; ++it) {
        const uint kt = list[1u + it];
        const uint k_start = tile_starts[kt];
        const uint k_len = tile_lengths[kt];
        for (uint ko = 0; ko < k_len; ko += 32u) {
            const uint chunk_len = min(32u, k_len - ko);
            flash_attn_step_kv_chunk<IoT, IoMode, D_MAX, NSG, DUAL_KV, false>(
                key, value, stride, hd_off, p.head_dim, scale_log2, q_row_base, k_start + ko,
                chunk_len, sg_active, q_frag, o_frag, m_row, l_row, kv_buf, sp_buf, tid, sg, lane);
        }
    }

    const size_t coarse_base = (size_t(qt) * size_t(p.heads) + size_t(head)) * size_t(p.head_dim);
    flash_attn_epilogue<IoT, IoMode, D_MAX, NSG, true>(
        gate, coarse_out, output, stride, hd_off, coarse_base, p.head_dim, q_row_base, q_valid_rows,
        p.has_gate, sg_active, o_frag, l_row, sp_buf, sg, lane);
}

// ============================================================================
// Concrete Metal 3.1 Kernel Entry Points
// ============================================================================

#define DEFINE_FLASH_DENSE_KERNEL(NAME, IOT, IOMODE, DMAX, NSG, DUAL_KV, KV_ELEMS)                 \
    kernel void NAME(device const IOT *query [[buffer(0)]],                                        \
                     device const IOT *key [[buffer(1)]],                                          \
                     device const IOT *value [[buffer(2)]],                                        \
                     device IOT *output [[buffer(3)]],                                             \
                     constant RumlxFlashAttnParams &p [[buffer(4)]],                               \
                     uint2 tg [[threadgroup_position_in_grid]],                                    \
                     ushort tid [[thread_index_in_threadgroup]],                                   \
                     ushort sg [[simdgroup_index_in_threadgroup]],                                 \
                     ushort lane [[thread_index_in_simdgroup]]) {                                  \
        threadgroup half kv_buf[KV_ELEMS];                                                         \
        threadgroup float sp_buf[NSG * 8u * 32u];                                                  \
        flash_attn_dense_core<IOT, IOMODE, DMAX, NSG, DUAL_KV>(                                    \
            query, key, value, output, p, kv_buf, sp_buf, tg, tid, sg, lane);                      \
    }

#define DEFINE_CAUSAL_GQA_KERNEL(NAME, IOT, IOMODE, DMAX, NSG, DUAL_KV, KV_ELEMS)                  \
    kernel void NAME(device const IOT *query [[buffer(0)]],                                        \
                     device const IOT *key [[buffer(1)]],                                          \
                     device const IOT *value [[buffer(2)]],                                        \
                     device IOT *output [[buffer(3)]],                                             \
                     constant RumlxAttnNaxParams &p [[buffer(4)]],                                 \
                     uint2 tg [[threadgroup_position_in_grid]],                                    \
                     ushort tid [[thread_index_in_threadgroup]],                                   \
                     ushort sg [[simdgroup_index_in_threadgroup]],                                 \
                     ushort lane [[thread_index_in_simdgroup]]) {                                  \
        threadgroup half kv_buf[KV_ELEMS];                                                         \
        threadgroup float sp_buf[NSG * 8u * 32u];                                                  \
        causal_gqa_core<IOT, IOMODE, DMAX, NSG, DUAL_KV>(                                          \
            query, key, value, output, p, kv_buf, sp_buf, tg, tid, sg, lane);                      \
    }

#define DEFINE_VSA_FINE_KERNEL(NAME, IOT, IOMODE, DMAX, NSG, DUAL_KV, KV_ELEMS)                    \
    kernel void NAME(device const IOT *query [[buffer(0)]],                                        \
                     device const IOT *key [[buffer(1)]],                                          \
                     device const IOT *value [[buffer(2)]],                                        \
                     device const IOT *gate [[buffer(3)]],                                         \
                     device const float *coarse_out [[buffer(4)]],                                 \
                     device const uint *tile_starts [[buffer(5)]],                                 \
                     device const uint *tile_lengths [[buffer(6)]],                                \
                     device const uint *selected_tiles [[buffer(7)]],                              \
                     device IOT *output [[buffer(8)]],                                             \
                     constant RumlxVsaParams &p [[buffer(9)]],                                     \
                     uint3 tg [[threadgroup_position_in_grid]],                                    \
                     ushort tid [[thread_index_in_threadgroup]],                                   \
                     ushort sg [[simdgroup_index_in_threadgroup]],                                 \
                     ushort lane [[thread_index_in_simdgroup]]) {                                  \
        threadgroup half kv_buf[KV_ELEMS];                                                         \
        threadgroup float sp_buf[NSG * 8u * 32u];                                                  \
        vsa_fine_fuse_core<IOT, IOMODE, DMAX, NSG, DUAL_KV>(                                       \
            query, key, value, gate, coarse_out, tile_starts, tile_lengths, selected_tiles,        \
            output, p, kv_buf, sp_buf, tg, tid, sg, lane);                                         \
    }

DEFINE_FLASH_DENSE_KERNEL(flash_attn_dense_f16_d64,   half,   1,  64u, 8u, true,  64u *  72u)
DEFINE_FLASH_DENSE_KERNEL(flash_attn_dense_f16_d128,  half,   1, 128u, 8u, true,  64u * 136u)
DEFINE_FLASH_DENSE_KERNEL(flash_attn_dense_f16_d256,  half,   1, 256u, 4u, false, 32u * 264u)

DEFINE_FLASH_DENSE_KERNEL(flash_attn_dense_bf16_d64,  ushort, 2,  64u, 8u, true,  64u *  72u)
DEFINE_FLASH_DENSE_KERNEL(flash_attn_dense_bf16_d128, ushort, 2, 128u, 8u, true,  64u * 136u)
DEFINE_FLASH_DENSE_KERNEL(flash_attn_dense_bf16_d256, ushort, 2, 256u, 4u, false, 32u * 264u)

DEFINE_FLASH_DENSE_KERNEL(flash_attn_dense_f32_d64,   float,  0,  64u, 8u, true,  64u *  72u)
DEFINE_FLASH_DENSE_KERNEL(flash_attn_dense_f32_d128,  float,  0, 128u, 8u, true,  64u * 136u)
DEFINE_FLASH_DENSE_KERNEL(flash_attn_dense_f32_d256,  float,  0, 256u, 4u, false, 32u * 264u)

DEFINE_CAUSAL_GQA_KERNEL(causal_gqa_attn_f16_d64,   half,   1,  64u, 8u, true,  64u *  72u)
DEFINE_CAUSAL_GQA_KERNEL(causal_gqa_attn_f16_d128,  half,   1, 128u, 8u, true,  64u * 136u)
DEFINE_CAUSAL_GQA_KERNEL(causal_gqa_attn_f16_d256,  half,   1, 256u, 4u, false, 32u * 264u)

DEFINE_CAUSAL_GQA_KERNEL(causal_gqa_attn_bf16_d64,  ushort, 2,  64u, 8u, true,  64u *  72u)
DEFINE_CAUSAL_GQA_KERNEL(causal_gqa_attn_bf16_d128, ushort, 2, 128u, 8u, true,  64u * 136u)
DEFINE_CAUSAL_GQA_KERNEL(causal_gqa_attn_bf16_d256, ushort, 2, 256u, 4u, false, 32u * 264u)

DEFINE_CAUSAL_GQA_KERNEL(causal_gqa_attn_f32_d64,   float,  0,  64u, 8u, true,  64u *  72u)
DEFINE_CAUSAL_GQA_KERNEL(causal_gqa_attn_f32_d128,  float,  0, 128u, 8u, true,  64u * 136u)
DEFINE_CAUSAL_GQA_KERNEL(causal_gqa_attn_f32_d256,  float,  0, 256u, 4u, false, 32u * 264u)

DEFINE_VSA_FINE_KERNEL(vsa_fine_fuse_f16_d64,   half,   1,  64u, 8u, true,  64u *  72u)
DEFINE_VSA_FINE_KERNEL(vsa_fine_fuse_f16_d128,  half,   1, 128u, 8u, true,  64u * 136u)
DEFINE_VSA_FINE_KERNEL(vsa_fine_fuse_f16_d256,  half,   1, 256u, 4u, false, 32u * 264u)

DEFINE_VSA_FINE_KERNEL(vsa_fine_fuse_bf16_d64,  ushort, 2,  64u, 8u, true,  64u *  72u)
DEFINE_VSA_FINE_KERNEL(vsa_fine_fuse_bf16_d128, ushort, 2, 128u, 8u, true,  64u * 136u)
DEFINE_VSA_FINE_KERNEL(vsa_fine_fuse_bf16_d256, ushort, 2, 256u, 4u, false, 32u * 264u)

DEFINE_VSA_FINE_KERNEL(vsa_fine_fuse_f32_d64,   float,  0,  64u, 8u, true,  64u *  72u)
DEFINE_VSA_FINE_KERNEL(vsa_fine_fuse_f32_d128,  float,  0, 128u, 8u, true,  64u * 136u)
DEFINE_VSA_FINE_KERNEL(vsa_fine_fuse_f32_d256,  float,  0, 256u, 4u, false, 32u * 264u)
