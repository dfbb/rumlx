// Video Sparse Attention (VSA) kernels compiled into `rumlx_base.metallib` (-std=metal3.1).
// Compatible across ALL Apple Silicon Macs (M1-M6).
//
// Exact mathematical alignment with `3rd/mmh3/crates/mmh3-core/src/dit/vsa.rs:195-265`:
//   1. Tile pooling (`vsa_pool_qkv_*`): simultaneously mean-pools Q, K, V over each tile's
//      exact token span `[tile_starts[t], tile_starts[t] + tile_lengths[t])` -> Q_pool, K_pool, V_pool.
//   2. Coarse block attention & dynamic-K selection (`vsa_coarse_select`):
//      - S_coarse[qt, kt] = dot(Q_pool[qt], K_pool[kt]) * scale  (f32)
//      - Dynamic selection per query tile:
//          * Prefix query tiles (`qt < prefix_tiles`) attend to ALL tiles `0..num_tiles`.
//          * Video query tiles attend to ALL prefix tiles `0..prefix_tiles` PLUS the top-K
//            video key tiles (`K = kept_video_tiles = ceil((1 - sparsity) * num_video_tiles)`),
//            ranked deterministically by `(score desc, tile_index asc)`.
//      - Coarse output: `coarse[qt, h, d] = sum_kt softmax(S_coarse[qt, kt]) * V_pool[kt, h, d]`.
//   3. Fine sparse attention + coarse broadcast gating (`vsa_fine_fuse_*`):
//      - Token-level online softmax attention over the selected tiles for each query token.
//      - If `has_gate != 0`, adds `gate[token, h, d] * coarse[query_tile, h, d]` before storing.

#include <metal_stdlib>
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

// Stage 1 (f32): Simultaneously mean-pool Q, K, V over each tile.
// pooled layout: [3][num_tiles][heads][head_dim] float.
kernel void vsa_pool_qkv_f32(device const float *query [[buffer(0)]],
                             device const float *key [[buffer(1)]],
                             device const float *value [[buffer(2)]],
                             device const uint *tile_starts [[buffer(3)]],
                             device const uint *tile_lengths [[buffer(4)]],
                             device float *pooled [[buffer(5)]],
                             constant RumlxVsaParams &p [[buffer(6)]],
                             uint3 gid [[thread_position_in_grid]]) {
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
        qs += query[idx];
        ks += key[idx];
        vs += value[idx];
    }
    const float inv = (len > 0u) ? (1.0f / float(len)) : 0.0f;
    const size_t plane = size_t(p.num_tiles) * size_t(p.heads) * size_t(p.head_dim);
    const size_t out_idx = (size_t(t) * size_t(p.heads) + size_t(h)) * size_t(p.head_dim) + size_t(d);
    pooled[out_idx] = qs * inv;
    pooled[plane + out_idx] = ks * inv;
    pooled[2 * plane + out_idx] = vs * inv;
}

// Stage 1 (bf16): Simultaneously mean-pool BF16 Q, K, V into f32 pooled buffers.
kernel void vsa_pool_qkv_bf16(device const ushort *query [[buffer(0)]],
                              device const ushort *key [[buffer(1)]],
                              device const ushort *value [[buffer(2)]],
                              device const uint *tile_starts [[buffer(3)]],
                              device const uint *tile_lengths [[buffer(4)]],
                              device float *pooled [[buffer(5)]],
                              constant RumlxVsaParams &p [[buffer(6)]],
                              uint3 gid [[thread_position_in_grid]]) {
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
        qs += bf16_bits_to_f32(query[idx]);
        ks += bf16_bits_to_f32(key[idx]);
        vs += bf16_bits_to_f32(value[idx]);
    }
    const float inv = (len > 0u) ? (1.0f / float(len)) : 0.0f;
    const size_t plane = size_t(p.num_tiles) * size_t(p.heads) * size_t(p.head_dim);
    const size_t out_idx = (size_t(t) * size_t(p.heads) + size_t(h)) * size_t(p.head_dim) + size_t(d);
    pooled[out_idx] = qs * inv;
    pooled[plane + out_idx] = ks * inv;
    pooled[2 * plane + out_idx] = vs * inv;
}

// Stage 2: Coarse tile-level attention softmax(Q_pool K_pool^T * scale) * V_pool
// AND dynamic-K top-k tile selection preserving prefix full-attention rules.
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

// Stage 3 (f32): Token-level fine sparse attention over selected tiles + fused coarse gating.
// One threadgroup of 128 threads (4 SIMD-groups) handles 4 query tokens of (query_tile, head).
// Grid: (16, num_tiles, heads) where 16 * 4 = 64 covers max VSA tile size of 64 tokens.
// Supports arbitrary head_dim <= 256 (up to 8 registers per SIMD lane).
kernel void vsa_fine_fuse_f32(device const float *query [[buffer(0)]],
                              device const float *key [[buffer(1)]],
                              device const float *value [[buffer(2)]],
                              device const float *gate [[buffer(3)]],
                              device const float *coarse_out [[buffer(4)]],
                              device const uint *tile_starts [[buffer(5)]],
                              device const uint *tile_lengths [[buffer(6)]],
                              device const uint *selected_tiles [[buffer(7)]],
                              device float *output [[buffer(8)]],
                              constant RumlxVsaParams &p [[buffer(9)]],
                              uint3 tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    const uint qt = tg.y;
    const uint head = tg.z;
    if (qt >= p.num_tiles || head >= p.heads) return;

    const uint q_start = tile_starts[qt];
    const uint q_len = tile_lengths[qt];
    const uint local_tok = tg.x * 4u + uint(sg);
    if (local_tok >= q_len) return;

    const uint token = q_start + local_tok;
    const size_t stride = size_t(p.heads) * size_t(p.head_dim);
    const size_t hd_off = size_t(head) * size_t(p.head_dim);
    const size_t q_base = size_t(token) * stride + hd_off;

    constexpr uint MAX_PER = 8u; // supports head_dim up to 256
    const uint per = (p.head_dim + 31u) / 32u;

    float q_reg[MAX_PER];
    float o_reg[MAX_PER];
    for (uint i = 0; i < per; ++i) {
        const uint d = uint(lane) + i * 32u;
        q_reg[i] = (d < p.head_dim) ? query[q_base + d] : 0.0f;
        o_reg[i] = 0.0f;
    }

    const device uint *list = selected_tiles +
                              (size_t(head) * size_t(p.num_tiles) + size_t(qt)) * size_t(p.num_tiles + 1u);
    const uint sel_count = list[0];

    float m = -INFINITY;
    float l = 0.0f;

    for (uint it = 0; it < sel_count; ++it) {
        const uint kt = list[1u + it];
        const uint k_start = tile_starts[kt];
        const uint k_len = tile_lengths[kt];
        for (uint ki = 0; ki < k_len; ++ki) {
            const size_t k_base = size_t(k_start + ki) * stride + hd_off;
            float partial = 0.0f;
            for (uint i = 0; i < per; ++i) {
                const uint d = uint(lane) + i * 32u;
                if (d < p.head_dim) {
                    partial = fma(q_reg[i], key[k_base + d], partial);
                }
            }
            const float score = simd_sum(partial) * p.scale;
            const float m_new = max(m, score);
            const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
            const float prob = exp(score - m_new);
            l = l * alpha + prob;
            m = m_new;
            for (uint i = 0; i < per; ++i) {
                const uint d = uint(lane) + i * 32u;
                if (d < p.head_dim) {
                    o_reg[i] = fma(prob, value[k_base + d], o_reg[i] * alpha);
                }
            }
        }
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const size_t coarse_base = (size_t(qt) * size_t(p.heads) + size_t(head)) * size_t(p.head_dim);
    for (uint i = 0; i < per; ++i) {
        const uint d = uint(lane) + i * 32u;
        if (d < p.head_dim) {
            float val = o_reg[i] * inv_l;
            if (p.has_gate) {
                val = fma(gate[q_base + d], coarse_out[coarse_base + d], val);
            }
            output[q_base + d] = val;
        }
    }
}

// Stage 3 (bf16): Token-level fine sparse attention + coarse broadcast gating for BF16 tensors.
kernel void vsa_fine_fuse_bf16(device const ushort *query [[buffer(0)]],
                               device const ushort *key [[buffer(1)]],
                               device const ushort *value [[buffer(2)]],
                               device const ushort *gate [[buffer(3)]],
                               device const float *coarse_out [[buffer(4)]],
                               device const uint *tile_starts [[buffer(5)]],
                               device const uint *tile_lengths [[buffer(6)]],
                               device const uint *selected_tiles [[buffer(7)]],
                               device ushort *output [[buffer(8)]],
                               constant RumlxVsaParams &p [[buffer(9)]],
                               uint3 tg [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    const uint qt = tg.y;
    const uint head = tg.z;
    if (qt >= p.num_tiles || head >= p.heads) return;

    const uint q_start = tile_starts[qt];
    const uint q_len = tile_lengths[qt];
    const uint local_tok = tg.x * 4u + uint(sg);
    if (local_tok >= q_len) return;

    const uint token = q_start + local_tok;
    const size_t stride = size_t(p.heads) * size_t(p.head_dim);
    const size_t hd_off = size_t(head) * size_t(p.head_dim);
    const size_t q_base = size_t(token) * stride + hd_off;

    constexpr uint MAX_PER = 8u;
    const uint per = (p.head_dim + 31u) / 32u;

    float q_reg[MAX_PER];
    float o_reg[MAX_PER];
    for (uint i = 0; i < per; ++i) {
        const uint d = uint(lane) + i * 32u;
        q_reg[i] = (d < p.head_dim) ? bf16_bits_to_f32(query[q_base + d]) : 0.0f;
        o_reg[i] = 0.0f;
    }

    const device uint *list = selected_tiles +
                              (size_t(head) * size_t(p.num_tiles) + size_t(qt)) * size_t(p.num_tiles + 1u);
    const uint sel_count = list[0];

    float m = -INFINITY;
    float l = 0.0f;

    for (uint it = 0; it < sel_count; ++it) {
        const uint kt = list[1u + it];
        const uint k_start = tile_starts[kt];
        const uint k_len = tile_lengths[kt];
        for (uint ki = 0; ki < k_len; ++ki) {
            const size_t k_base = size_t(k_start + ki) * stride + hd_off;
            float partial = 0.0f;
            for (uint i = 0; i < per; ++i) {
                const uint d = uint(lane) + i * 32u;
                if (d < p.head_dim) {
                    partial = fma(q_reg[i], bf16_bits_to_f32(key[k_base + d]), partial);
                }
            }
            const float score = simd_sum(partial) * p.scale;
            const float m_new = max(m, score);
            const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
            const float prob = exp(score - m_new);
            l = l * alpha + prob;
            m = m_new;
            for (uint i = 0; i < per; ++i) {
                const uint d = uint(lane) + i * 32u;
                if (d < p.head_dim) {
                    o_reg[i] = fma(prob, bf16_bits_to_f32(value[k_base + d]), o_reg[i] * alpha);
                }
            }
        }
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const size_t coarse_base = (size_t(qt) * size_t(p.heads) + size_t(head)) * size_t(p.head_dim);
    for (uint i = 0; i < per; ++i) {
        const uint d = uint(lane) + i * 32u;
        if (d < p.head_dim) {
            float val = o_reg[i] * inv_l;
            if (p.has_gate) {
                val = fma(bf16_bits_to_f32(gate[q_base + d]), coarse_out[coarse_base + d], val);
            }
            output[q_base + d] = f32_to_bf16_bits(val);
        }
    }
}
