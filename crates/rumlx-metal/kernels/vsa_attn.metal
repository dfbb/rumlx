// Video Sparse Attention (VSA) & Dense FlashAttention kernels compiled into
// `rumlx_base.metallib` (-std=metal3.1, compatible across ALL Apple Silicon Macs M1-M6).
//
// Features:
//   - Independent Dense FlashAttention (`flash_attn_dense_{f16,bf16,f32}_d{64,128,256}`) for
//     VideoVAE (864 dense calls) & Token Refiner, completely bypassing VSA tile pooling and
//     coarse selection.
//   - Tiled threadgroup KV caching (`BK = 32`, `BQ = 64` for D <= 128, `BQ = 32` for D <= 256)
//     + hardware-accelerated `simdgroup_matrix` (`simdgroup_half8x8` MMA with FP32
//     `simdgroup_float8x8` accumulation) for BOTH Dense FlashAttention and VSA Fine Attention!
//   - Exact mathematical alignment with `3rd/mmh3/crates/mmh3-core/src/dit/vsa.rs:195-265`:
//       1. Tile pooling (`vsa_pool_qkv_{f32,f16,bf16}`)
//       2. Coarse block attention & deterministic dynamic-K selection (`vsa_coarse_select`)
//       3. Token-level tiled MMA fine sparse attention + coarse broadcast gating
//          (`vsa_fine_fuse_{f32,f16,bf16}_d{64,128,256}`).

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "params.h"

using namespace metal;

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
// Stage 1: Tile mean-pooling for Q, K, V (`vsa_pool_qkv_{f32,f16,bf16}`)
// ============================================================================

template <typename IoT, int IoMode>
static inline void vsa_pool_qkv_impl(device const IoT *query,
                                     device const IoT *key,
                                     device const IoT *value,
                                     device const uint *tile_starts,
                                     device const uint *tile_lengths,
                                     device float *pooled,
                                     constant RumlxVsaParams &p,
                                     uint3 gid) {
    const uint d = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    if (d >= p.head_dim || h >= p.heads || t >= p.num_tiles) return;

    const uint start = tile_starts[t];
    const uint len = tile_lengths[t];
    float qs = 0.0f, ks = 0.0f, vs = 0.0f;
    const uint stride = p.heads * p.head_dim;
    const uint hd_off = h * p.head_dim + d;
    for (uint i = 0; i < len; ++i) {
        const size_t idx = size_t(start + i) * size_t(stride) + size_t(hd_off);
        qs += io_load_f32<IoT, IoMode>(query, idx);
        ks += io_load_f32<IoT, IoMode>(key, idx);
        vs += io_load_f32<IoT, IoMode>(value, idx);
    }
    const float inv = (len > 0u) ? (1.0f / float(len)) : 0.0f;
    const size_t plane = size_t(p.num_tiles) * size_t(p.heads) * size_t(p.head_dim);
    const size_t out_idx = (size_t(t) * size_t(p.heads) + size_t(h)) * size_t(p.head_dim) + size_t(d);
    pooled[out_idx] = qs * inv;
    pooled[plane + out_idx] = ks * inv;
    pooled[2 * plane + out_idx] = vs * inv;
}

kernel void vsa_pool_qkv_f32(device const float *query [[buffer(0)]],
                             device const float *key [[buffer(1)]],
                             device const float *value [[buffer(2)]],
                             device const uint *tile_starts [[buffer(3)]],
                             device const uint *tile_lengths [[buffer(4)]],
                             device float *pooled [[buffer(5)]],
                             constant RumlxVsaParams &p [[buffer(6)]],
                             uint3 gid [[thread_position_in_grid]]) {
    vsa_pool_qkv_impl<float, 0>(query, key, value, tile_starts, tile_lengths, pooled, p, gid);
}

kernel void vsa_pool_qkv_f16(device const half *query [[buffer(0)]],
                             device const half *key [[buffer(1)]],
                             device const half *value [[buffer(2)]],
                             device const uint *tile_starts [[buffer(3)]],
                             device const uint *tile_lengths [[buffer(4)]],
                             device float *pooled [[buffer(5)]],
                             constant RumlxVsaParams &p [[buffer(6)]],
                             uint3 gid [[thread_position_in_grid]]) {
    vsa_pool_qkv_impl<half, 1>(query, key, value, tile_starts, tile_lengths, pooled, p, gid);
}

kernel void vsa_pool_qkv_bf16(device const ushort *query [[buffer(0)]],
                              device const ushort *key [[buffer(1)]],
                              device const ushort *value [[buffer(2)]],
                              device const uint *tile_starts [[buffer(3)]],
                              device const uint *tile_lengths [[buffer(4)]],
                              device float *pooled [[buffer(5)]],
                              constant RumlxVsaParams &p [[buffer(6)]],
                              uint3 gid [[thread_position_in_grid]]) {
    vsa_pool_qkv_impl<ushort, 2>(query, key, value, tile_starts, tile_lengths, pooled, p, gid);
}

// ============================================================================
// Stage 2: Coarse tile-level attention + deterministic dynamic-K selection
// ============================================================================

// One threadgroup per (head = group.x, query_tile = group.y), threadsPerThreadgroup = 128.
// Threadgroup memory buffer(0): float scores[num_tiles].
kernel void vsa_coarse_select(device const float *pooled [[buffer(0)]],
                              device const uint *tile_lengths [[buffer(1)]],
                              device float *coarse_out [[buffer(2)]],
                              device uint *selected_tiles [[buffer(3)]],
                              constant RumlxVsaParams &p [[buffer(4)]],
                              threadgroup float *scores [[threadgroup(0)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint local_id [[thread_index_in_threadgroup]],
                              uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const uint head = group.x;
    const uint qt = group.y;
    if (head >= p.heads || qt >= p.num_tiles) return;

    const size_t stride = size_t(p.heads) * size_t(p.head_dim);
    const size_t plane = size_t(p.num_tiles) * stride;
    const device float *qp = pooled + (size_t(qt) * size_t(p.heads) + size_t(head)) * size_t(p.head_dim);
    const device float *kp = pooled + plane;
    const device float *vp = pooled + 2 * plane;

    threadgroup float reduce[256];

    // 2a. Compute S_coarse[qt, kt] = dot(Q_pool[qt], K_pool[kt]) * scale.
    float local_max = -INFINITY;
    for (uint kt = local_id; kt < p.num_tiles; kt += tg_size) {
        float sc = -INFINITY;
        if (tile_lengths[kt] > 0u) {
            const device float *k_row = kp + size_t(kt) * stride + size_t(head) * size_t(p.head_dim);
            float acc = 0.0f;
            for (uint d = 0; d < p.head_dim; ++d) {
                acc = fma(qp[d], k_row[d], acc);
            }
            sc = acc * p.scale;
        }
        scores[kt] = sc;
        local_max = max(local_max, sc);
    }
    reduce[local_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = tg_size / 2; w > 0; w >>= 1) {
        if (local_id < w) {
            reduce[local_id] = max(reduce[local_id], reduce[local_id + w]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float max_score = reduce[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2b. Dynamic-K block selection:
    // Row layout in selected_tiles: [count, t_0, t_1, ...] with stride (num_tiles + 1).
    device uint *list = selected_tiles +
                        (size_t(head) * size_t(p.num_tiles) + size_t(qt)) * size_t(p.num_tiles + 1u);
    const uint video_tiles = p.num_tiles - p.prefix_tiles;
    const uint kept = min(p.kept_video_tiles, video_tiles);

    if (qt < p.prefix_tiles || kept >= video_tiles) {
        for (uint kt = local_id; kt < p.num_tiles; kt += tg_size) {
            list[1u + kt] = kt;
        }
        if (local_id == 0u) {
            list[0] = p.num_tiles;
        }
    } else {
        for (uint kt = local_id; kt < p.prefix_tiles; kt += tg_size) {
            list[1u + kt] = kt;
        }
        for (uint kt = p.prefix_tiles + local_id; kt < p.num_tiles; kt += tg_size) {
            const float sc = scores[kt];
            uint rank = 0u;
            for (uint other = p.prefix_tiles; other < p.num_tiles; ++other) {
                const float o = scores[other];
                if (o > sc || (o == sc && other < kt)) {
                    rank += 1u;
                }
            }
            if (rank < kept) {
                list[1u + p.prefix_tiles + rank] = kt;
            }
        }
        if (local_id == 0u) {
            list[0] = p.prefix_tiles + kept;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2c. Softmax(S_coarse) * V_pool -> coarse_out[qt, head, d].
    float local_sum = 0.0f;
    for (uint kt = local_id; kt < p.num_tiles; kt += tg_size) {
        const float w = (scores[kt] == -INFINITY) ? 0.0f : exp(scores[kt] - max_score);
        scores[kt] = w;
        local_sum += w;
    }
    reduce[local_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = tg_size / 2; w > 0; w >>= 1) {
        if (local_id < w) {
            reduce[local_id] += reduce[local_id + w];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float denom = reduce[0];
    const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    device float *out_row = coarse_out + (size_t(qt) * size_t(p.heads) + size_t(head)) * size_t(p.head_dim);
    for (uint d = local_id; d < p.head_dim; d += tg_size) {
        float acc = 0.0f;
        for (uint kt = 0; kt < p.num_tiles; ++kt) {
            acc = fma(scores[kt], vp[size_t(kt) * stride + size_t(head) * size_t(p.head_dim) + size_t(d)], acc);
        }
        out_row[d] = acc * inv_denom;
    }
}

// ============================================================================
// Shared Tiled `simdgroup_matrix` FlashAttention Core (`BK = 32`, FP16 MMA + FP32 Acc)
// ============================================================================
//
// - For D_MAX = 64 or 128: NSG = 8 (256 threads), BQ = 64, BK = 32, dual K/V TG cache.
//   Threadgroup memory:
//     D_MAX =  64: 64*72*2  + 8*8*32*4 = 17,408 B (17.0 KB)
//     D_MAX = 128: 64*136*2 + 8*8*32*4 = 25,600 B (25.0 KB)
// - For D_MAX = 256: NSG = 4 (128 threads), BQ = 32, BK = 32, shared K/V TG cache.
//   Threadgroup memory:
//     D_MAX = 256: 32*264*2 + 4*8*32*4 = 20,992 B (20.5 KB)

template <typename IoT, int IoMode, uint D_MAX, uint NSG, bool DUAL_KV>
static inline void flash_attn_step_kv_chunk(device const IoT *key,
                                            device const IoT *value,
                                            size_t stride,
                                            size_t hd_off,
                                            uint head_dim,
                                            float scale,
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
            const size_t base = size_t(k_base_tok + kr) * stride + hd_off + size_t(d);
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
    bool all_zero_alpha = true;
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

        // Read all 8 score rows for column `lane` into registers before aliasing `s_sg` as `half p_sg`.
        float sc_reg[8];
#pragma clang loop unroll(full)
        for (uint r = 0; r < 8u; ++r) {
            sc_reg[r] = (uint(lane) < chunk_len) ? (s_sg[r * 32u + uint(lane)] * scale) : -INFINITY;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup half *p_sg = (threadgroup half *)s_sg;
#pragma clang loop unroll(full)
        for (uint r = 0; r < 8u; ++r) {
            const float row_max = simd_max(sc_reg[r]);
            const float m_prev = m_row[r];
            const float m_new = max(m_prev, row_max);
            const float alpha = (m_prev == -INFINITY) ? 0.0f : exp(m_prev - m_new);
            const float prob = (uint(lane) < chunk_len && m_new > -INFINITY) ? exp(sc_reg[r] - m_new) : 0.0f;
            const float row_sum = simd_sum(prob);
            l_row[r] = l_row[r] * alpha + row_sum;
            m_row[r] = m_new;
            row_alpha[r] = alpha;
            if (alpha != 0.0f) all_zero_alpha = false;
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
                const size_t base = size_t(k_base_tok + kr) * stride + hd_off + size_t(d);
                vv = io_load_half<IoT, IoMode>(value, base);
            }
            v_tg[kr * D_STRIDE + d] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Accumulate O = diag(alpha) * O + P * V in FP32 via hardware simdgroup_matrix.
    if (sg_active) {
        if (all_zero_alpha || all_one) {
#pragma clang loop unroll(full)
            for (uint dt = 0; dt < D_TILES; ++dt) {
#pragma clang loop unroll(full)
                for (uint kb = 0; kb < 4u; ++kb) {
                    simdgroup_half8x8 v_frag;
                    simdgroup_load(v_frag, v_tg + (kb * 8u) * D_STRIDE + dt * 8u, D_STRIDE);
                    simdgroup_multiply_accumulate(o_frag[dt], p_frag[kb], v_frag, o_frag[dt]);
                }
            }
        } else {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float *s_sg = sp_buf + uint(sg) * (8u * 32u);
            const uint i0 = uint(lane);
            const uint i1 = uint(lane) + 32u;
            const uint r0 = i0 >> 3u, c0 = i0 & 7u;
            const uint r1 = i1 >> 3u, c1 = i1 & 7u;
            s_sg[i0] = (r0 == c0) ? row_alpha[r0] : 0.0f;
            s_sg[i1] = (r1 == c1) ? row_alpha[r1] : 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 alpha_mat;
            simdgroup_load(alpha_mat, s_sg, 8u);

#pragma clang loop unroll(full)
            for (uint dt = 0; dt < D_TILES; ++dt) {
                simdgroup_float8x8 pv = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma clang loop unroll(full)
                for (uint kb = 0; kb < 4u; ++kb) {
                    simdgroup_half8x8 v_frag;
                    simdgroup_load(v_frag, v_tg + (kb * 8u) * D_STRIDE + dt * 8u, D_STRIDE);
                    simdgroup_multiply_accumulate(pv, p_frag[kb], v_frag, pv);
                }
                simdgroup_float8x8 scaled;
                simdgroup_multiply_accumulate(scaled, alpha_mat, o_frag[dt], pv);
                o_frag[dt] = scaled;
            }
        }
    }

    // Ensure all SIMD-groups finish reading k_tg/v_tg before the next chunk overwrites kv_buf.
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename IoT, int IoMode, uint D_MAX, uint NSG, bool HAS_GATE>
static inline void flash_attn_epilogue(device const IoT *gate,
                                       device const float *coarse_out,
                                       device IoT *output,
                                       size_t stride,
                                       size_t hd_off,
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
                    const size_t out_idx = size_t(q_row_base + q_local) * stride + hd_off + size_t(d);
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
                                     size_t stride,
                                     size_t hd_off,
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
            val = io_load_half<IoT, IoMode>(query, size_t(q_row_base + r) * stride + hd_off + size_t(d));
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
// Independent Dense FlashAttention (for VideoVAE & Token Refiner)
// Grid: (ceil(tokens / BQ), heads, 1), threadsPerThreadgroup: (NSG * 32, 1, 1)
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

    simdgroup_half8x8 q_frag[D_MAX / 8u];
    simdgroup_float8x8 o_frag[D_MAX / 8u];
    float m_row[8];
    float l_row[8];

    flash_attn_load_q<IoT, IoMode, D_MAX, NSG>(
        query, stride, hd_off, p.head_dim, q_row_base, q_valid_rows, sg_active,
        q_frag, o_frag, m_row, l_row, kv_buf, tid, sg);

    for (uint ko = 0; ko < p.tokens; ko += 32u) {
        const uint chunk_len = min(32u, p.tokens - ko);
        flash_attn_step_kv_chunk<IoT, IoMode, D_MAX, NSG, DUAL_KV>(
            key, value, stride, hd_off, p.head_dim, p.scale, ko, chunk_len, sg_active,
            q_frag, o_frag, m_row, l_row, kv_buf, sp_buf, tid, sg, lane);
    }

    flash_attn_epilogue<IoT, IoMode, D_MAX, NSG, false>(
        output, nullptr, output, stride, hd_off, 0u, p.head_dim, q_row_base, q_valid_rows, 0u,
        sg_active, o_frag, l_row, sp_buf, sg, lane);
}

// ============================================================================
// Stage 3: Tiled MMA VSA Fine Sparse Attention + Coarse Broadcast Gating
// Grid: (ceil(max_tile_len / BQ), num_tiles, heads), threadsPerThreadgroup: (NSG * 32, 1, 1)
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
            flash_attn_step_kv_chunk<IoT, IoMode, D_MAX, NSG, DUAL_KV>(
                key, value, stride, hd_off, p.head_dim, p.scale, k_start + ko, chunk_len, sg_active,
                q_frag, o_frag, m_row, l_row, kv_buf, sp_buf, tid, sg, lane);
        }
    }

    const size_t coarse_base = (size_t(qt) * size_t(p.heads) + size_t(head)) * size_t(p.head_dim);
    flash_attn_epilogue<IoT, IoMode, D_MAX, NSG, true>(
        gate, coarse_out, output, stride, hd_off, coarse_base, p.head_dim, q_row_base, q_valid_rows,
        p.has_gate, sg_active, o_frag, l_row, sp_buf, sg, lane);
}

// ============================================================================
// Concrete Kernel Entry Points (D_MAX = 64, 128, 256 x {f16, bf16, f32})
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

// Dense FlashAttention (VideoVAE D=64, Refiner D=128, general D<=256)
DEFINE_FLASH_DENSE_KERNEL(flash_attn_dense_f16_d64,   half,   1,  64u, 8u, true,  64u *  72u)
DEFINE_FLASH_DENSE_KERNEL(flash_attn_dense_f16_d128,  half,   1, 128u, 8u, true,  64u * 136u)
DEFINE_FLASH_DENSE_KERNEL(flash_attn_dense_f16_d256,  half,   1, 256u, 4u, false, 32u * 264u)

DEFINE_FLASH_DENSE_KERNEL(flash_attn_dense_bf16_d64,  ushort, 2,  64u, 8u, true,  64u *  72u)
DEFINE_FLASH_DENSE_KERNEL(flash_attn_dense_bf16_d128, ushort, 2, 128u, 8u, true,  64u * 136u)
DEFINE_FLASH_DENSE_KERNEL(flash_attn_dense_bf16_d256, ushort, 2, 256u, 4u, false, 32u * 264u)

DEFINE_FLASH_DENSE_KERNEL(flash_attn_dense_f32_d64,   float,  0,  64u, 8u, true,  64u *  72u)
DEFINE_FLASH_DENSE_KERNEL(flash_attn_dense_f32_d128,  float,  0, 128u, 8u, true,  64u * 136u)
DEFINE_FLASH_DENSE_KERNEL(flash_attn_dense_f32_d256,  float,  0, 256u, 4u, false, 32u * 264u)

// VSA Fine Sparse Attention + Coarse Broadcast Gating
DEFINE_VSA_FINE_KERNEL(vsa_fine_fuse_f16_d64,   half,   1,  64u, 8u, true,  64u *  72u)
DEFINE_VSA_FINE_KERNEL(vsa_fine_fuse_f16_d128,  half,   1, 128u, 8u, true,  64u * 136u)
DEFINE_VSA_FINE_KERNEL(vsa_fine_fuse_f16_d256,  half,   1, 256u, 4u, false, 32u * 264u)

DEFINE_VSA_FINE_KERNEL(vsa_fine_fuse_bf16_d64,  ushort, 2,  64u, 8u, true,  64u *  72u)
DEFINE_VSA_FINE_KERNEL(vsa_fine_fuse_bf16_d128, ushort, 2, 128u, 8u, true,  64u * 136u)
DEFINE_VSA_FINE_KERNEL(vsa_fine_fuse_bf16_d256, ushort, 2, 256u, 4u, false, 32u * 264u)

DEFINE_VSA_FINE_KERNEL(vsa_fine_fuse_f32_d64,   float,  0,  64u, 8u, true,  64u *  72u)
DEFINE_VSA_FINE_KERNEL(vsa_fine_fuse_f32_d128,  float,  0, 128u, 8u, true,  64u * 136u)
DEFINE_VSA_FINE_KERNEL(vsa_fine_fuse_f32_d256,  float,  0, 256u, 4u, false, 32u * 264u)
