// Metal 4 Neural Accelerator (NAX) & `mpp::tensor_ops` register-fragment helpers.
// Compiled exclusively into `rumlx_nax.metallib` with `-std=metal4.0 -mmacosx-version-min=26.0`
// and loaded at runtime ONLY when the dynamic FragmentLayout probe succeeds (M5/M6 Consecutive
// or M1-M4 macOS 26+ Pairs).
#ifndef RUMLX_NAX_H
#define RUMLX_NAX_H

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

namespace rumlx_nax {

template <typename T>
using frag = vec<T, 8>;

// Compact 4x4 Morton tile walk for optimal L2 cache reuse across both GEMM and fused kernels.
inline uint compact_morton_even_bits(uint x) {
    x &= 0x55555555u;
    x = (x | (x >> 1)) & 0x33333333u;
    x = (x | (x >> 2)) & 0x0F0F0F0Fu;
    x = (x | (x >> 4)) & 0x00FF00FFu;
    x = (x | (x >> 8)) & 0x0000FFFFu;
    return x;
}

inline uint2 morton_decode_compact4(uint code, uint row_tiles) {
    const uint groups_per_col_blk = row_tiles * 4u;
    const uint col_blk = code / groups_per_col_blk;
    const uint local = code - col_blk * groups_per_col_blk;
    const uint full_rows = row_tiles & ~3u;
    const uint full_groups = full_rows * 4u;
    if (local < full_groups) {
        const uint row_blk = local >> 4;
        const uint2 tile = uint2(compact_morton_even_bits(local & 15u),
                                 compact_morton_even_bits((local & 15u) >> 1));
        return uint2(row_blk * 4u + tile.x, col_blk * 4u + tile.y);
    }
    const uint tail_rows = row_tiles - full_rows;
    const uint tail = local - full_groups;
    return uint2(full_rows + tail % tail_rows, col_blk * 4u + tail / tail_rows);
}

// Returns `(m_tile, n_tile)` in compact 4x4 Morton order without launching empty tiles.
inline uint2 morton_decode_compact(uint code, uint row_tiles, uint col_tiles) {
    const uint full_cols = col_tiles & ~3u;
    const uint full_groups = row_tiles * full_cols;
    if (code < full_groups) {
        return morton_decode_compact4(code, row_tiles);
    }
    const uint tail_cols = col_tiles - full_cols;
    const uint tail = code - full_groups;
    return uint2(tail / tail_cols, full_cols + tail % tail_cols);
}

// (column, row) of the first element this SIMD lane owns within a 16x16 cooperative tile.
// PAIRS == false: M5/M6 Consecutive layout (cols c..c+3).
// PAIRS == true:  M1-M4 macOS 26 Pairs layout (cols c, c+1, c+8, c+9).
template <bool PAIRS = false>
inline short2 coord() {
    const ushort lane = __metal_get_thread_index_in_simdgroup(ushort());
    const short row = short(((lane & 16u) >> 2) | ((lane >> 1) & 3u));
    if constexpr (PAIRS) {
        const short col = short((lane & 1u) * 2u + ((lane >> 3) & 1u) * 4u);
        return short2{col, row};
    } else {
        const short col = short((lane & 1u) * 4u + ((lane >> 3) & 1u) * 8u);
        return short2{col, row};
    }
}

template <bool PAIRS = false>
constexpr short fragment_column(short j) {
    return PAIRS ? short((j & 1) + (j >> 1) * 8) : j;
}

template <bool PAIRS = false>
constexpr short fragment_of(short i) {
    return PAIRS ? short((i >> 2) & 1) : short(i >> 3);
}

template <bool PAIRS = false>
constexpr short element_of(short i) {
    return PAIRS ? short(((i >> 3) << 2) | (i & 3)) : short(i & 7);
}

template <bool PAIRS = false, bool CHECK = true, bool RIGHT = false, typename U, typename T>
inline frag<U> load_block(const device T *src, int ld, int rows, int depth, short2 sc) {
    frag<U> out;
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const int r = sc.y + i * 8;
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            const short col = fragment_column<PAIRS>(j);
            if constexpr (RIGHT && PAIRS) {
                const bool ok = !CHECK || (sc.x + col < rows && r < depth);
                out[i * 4 + j] = ok ? static_cast<U>(src[size_t(sc.x + col) * size_t(ld) + size_t(r)]) : U(0);
            } else {
                const bool ok = !CHECK || (r < rows && sc.x + col < depth);
                out[i * 4 + j] = ok ? static_cast<U>(src[size_t(r) * size_t(ld) + size_t(sc.x + col)]) : U(0);
            }
        }
    }
    return out;
}

template <bool PAIRS = false, typename T, typename U>
inline void load_rows(thread frag<T> &f, const device U *src, int ld, short2 sc, int rows) {
    f = load_block<PAIRS, true, false, T, U>(src, ld, rows, 16, sc);
}

template <bool PAIRS = false, bool RIGHT = false, typename T, typename U>
inline void load_tg(thread frag<T> &f, const threadgroup U *src, int ld, short2 sc) {
    if constexpr (!PAIRS) {
        src += sc.y * ld + sc.x;
#pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const vec<U, 4> v = *(const threadgroup vec<U, 4> *)(src + i * 8 * ld);
#pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                f[i * 4 + j] = static_cast<T>(v[j]);
            }
        }
    } else {
#pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = sc.y + i * 8;
#pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                const short col = fragment_column<true>(j);
                if constexpr (RIGHT) {
                    f[i * 4 + j] = static_cast<T>(src[(sc.x + col) * ld + r]);
                } else {
                    f[i * 4 + j] = static_cast<T>(src[r * ld + sc.x + col]);
                }
            }
        }
    }
}

template <bool PAIRS = false, typename T, typename U>
inline void store_rows(const thread frag<T> &f, device U *dst, int ld, short2 sc, int rows) {
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        if (sc.y + i * 8 < rows) {
            device U *row = dst + size_t(sc.y + i * 8) * size_t(ld);
#pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                row[sc.x + fragment_column<PAIRS>(j)] = static_cast<U>(f[i * 4 + j]);
            }
        }
    }
}

// 16x32x16 SIMD-group NAX multiply-accumulate: [c0 c1] += a * [b0 b1].
// Supports both M5/M6 Consecutive (PAIRS=false) and M1-M4 macOS 26 Pairs (PAIRS=true).
template <typename CT, typename AT, typename BT, bool TA, bool TB, bool PAIRS = false>
inline void mma(thread frag<CT> &c0,
                thread frag<CT> &c1,
                const thread frag<AT> &a,
                const thread frag<BT> &b0,
                const thread frag<BT> &b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, TA, TB, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<AT, BT, CT>();
    auto cb = op.template get_right_input_cooperative_tensor<AT, BT, CT>();
    auto cc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ca)>,
        metal::remove_addrspace_t<decltype(cb)>,
        CT>();
#pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        ca[i] = a[i];
    }
    if constexpr (!PAIRS) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            cb[i] = b0[i];
            cb[8 + i] = b1[i];
            cc[i] = c0[i];
            cc[8 + i] = c1[i];
        }
        op.run(ca, cb, cc);
#pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            c0[i] = cc[i];
            c1[i] = cc[8 + i];
        }
    } else {
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) {
            const short e = element_of<true>(i);
            cb[i] = fragment_of<true>(i) ? b1[e] : b0[e];
            cc[i] = fragment_of<true>(i) ? c1[e] : c0[e];
        }
        op.run(ca, cb, cc);
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) {
            if (fragment_of<true>(i)) {
                c1[element_of<true>(i)] = cc[i];
            } else {
                c0[element_of<true>(i)] = cc[i];
            }
        }
    }
}

// Per-row reduction across the 4 SIMD lanes sharing each row (lanes differ in bits 0 and 3
// on both Consecutive and Pairs layouts).
inline void row_max(const thread frag<float> &f, thread float &m0, thread float &m1) {
    float a = max(max(f[0], f[1]), max(f[2], f[3]));
    float b = max(max(f[4], f[5]), max(f[6], f[7]));
    a = max(a, simd_shuffle_xor(a, ushort(1)));
    a = max(a, simd_shuffle_xor(a, ushort(8)));
    b = max(b, simd_shuffle_xor(b, ushort(1)));
    b = max(b, simd_shuffle_xor(b, ushort(8)));
    m0 = max(m0, a);
    m1 = max(m1, b);
}

inline void row_sum(const thread frag<float> &f, thread float &l0, thread float &l1) {
    float a = (f[0] + f[1]) + (f[2] + f[3]);
    float b = (f[4] + f[5]) + (f[6] + f[7]);
    a += simd_shuffle_xor(a, ushort(1));
    a += simd_shuffle_xor(a, ushort(8));
    b += simd_shuffle_xor(b, ushort(1));
    b += simd_shuffle_xor(b, ushort(8));
    l0 += a;
    l1 += b;
}

} // namespace rumlx_nax

#endif // RUMLX_NAX_H
