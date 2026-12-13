// Metal 3.2 GGUF native-row -> MDGG0001 three-plane weight repacker
// (`plane0`, `plane1`, `meta`), offline-compiled into `rumlx_mlx_base.metallib`
// for universal Apple Silicon M1-M6 execution.
//
// Format IDs, lane-owned chunk slot permutation (`quant_slot`), and three-plane
// tile geometry (`QUANT_TILE_ROWS = 64`) match Splash's Apache-2.0
// `metal/abi/QuantFormat.h` and `metal/kernels/shared/gguf_repack.metal`.

#pragma clang fp reassociate(off)
#include <metal_stdlib>
using namespace metal;

#define QUANT_TILE_ROWS 64u

// Format IDs matching `QuantFormat.h` verbatim.
#define GGUF_FMT_Q4K 0u
#define GGUF_FMT_IQ4XS 1u
#define GGUF_FMT_IQ4NL 2u
#define GGUF_FMT_Q5K 3u
#define GGUF_FMT_Q6K 4u
#define GGUF_FMT_Q3K 5u
#define GGUF_FMT_Q80 6u
#define GGUF_FMT_IQ3S 7u
#define GGUF_FMT_Q2K 8u
#define GGUF_FMT_IQ3XXS 9u
#define GGUF_FMT_IQ2XXS 10u
#define GGUF_FMT_IQ2XS 11u
#define GGUF_FMT_IQ2S 12u
#define GGUF_FMT_IQ1S 13u
#define GGUF_FMT_IQ1M 14u
#define GGUF_FMT_Q40 15u
#define GGUF_FMT_Q41 16u
#define GGUF_FMT_MXFP4 17u
#define GGUF_FMT_PQ20 18u
#define GGUF_FMT_AF2G32 19u
#define GGUF_FMT_AF2G64 20u
#define GGUF_FMT_AF2G128 21u
#define GGUF_FMT_AF3G32 22u
#define GGUF_FMT_AF3G64 23u
#define GGUF_FMT_AF3G128 24u
#define GGUF_FMT_AF4G32 25u
#define GGUF_FMT_AF4G64 26u
#define GGUF_FMT_AF4G128 27u
#define GGUF_FMT_AF5G32 28u
#define GGUF_FMT_AF5G64 29u
#define GGUF_FMT_AF5G128 30u
#define GGUF_FMT_AF6G32 31u
#define GGUF_FMT_AF6G64 32u
#define GGUF_FMT_AF6G128 33u
#define GGUF_FMT_AF8G32 34u
#define GGUF_FMT_AF8G64 35u
#define GGUF_FMT_AF8G128 36u
#define GGUF_FMT_NVFP4 37u
#define GGUF_FMT_FP8 38u
#define GGUF_FMT_Q50 39u
#define GGUF_FMT_Q51 40u
#define GGUF_FMT_BF16 41u
#define GGUF_FMT_F16 42u
#define GGUF_FMT_Q20 43u
#define GGUF_FMT_NVFP464 44u
#define GGUF_FMT_MXFP8 45u
#define GGUF_FMT_BF1664 46u
#define GGUF_FMT_F1664 47u
#define GGUF_FMT_FP8128 48u
#define GGUF_FMT_ZP4G32 49u
#define GGUF_FMT_ZP4G64 50u
#define GGUF_FMT_ZP4G128 51u
#define GGUF_FMT_ZP8G32 52u
#define GGUF_FMT_ZP8G64 53u
#define GGUF_FMT_ZP8G128 54u
#define GGUF_FMT_COUNT 55u

#define QUANT_AFFINE_TYPE(bits, group) (0x4D4C0000u | ((bits) << 8) | (group))
#define QUANT_ZERO_POINT_TYPE(bits, group) (0x5A500000u | ((bits) << 8) | (group))
#define QUANT_NVFP4_TYPE 0x4E564634u
#define QUANT_FP8_TYPE 0x46503845u
#define QUANT_NVFP464_TYPE 0x4E563634u
#define QUANT_MXFP8_TYPE 0x4D584638u
#define QUANT_FP8128_TYPE 0x46503842u
#define QUANT_BF1664_TYPE 0x42463634u
#define QUANT_F1664_TYPE 0x46313634u

struct RumlxQuantFormatDesc {
    uint32_t ggml_type;
    uint32_t block_elements;
    uint32_t block_bytes;
    uint32_t plane0_bytes;
    uint32_t plane1_bytes;
    uint32_t meta_bytes;
    uint32_t meta_groups;
};

constant constexpr RumlxQuantFormatDesc kRumlxQuantFormats[GGUF_FMT_COUNT] = {
    {12, 256, 144, 16, 0, 16, 8},                     // 0: Q4_K
    {23, 256, 136, 16, 0, 8, 8},                      // 1: IQ4_XS
    {20, 32, 18, 16, 0, 2, 1},                        // 2: IQ4_NL
    {13, 256, 176, 16, 4, 16, 8},                     // 3: Q5_K
    {14, 256, 210, 16, 8, 20, 8},                     // 4: Q6_K
    {11, 256, 110, 8, 4, 16, 8},                      // 5: Q3_K
    {8, 32, 34, 32, 0, 2, 1},                         // 6: Q8_0
    {21, 256, 110, 16, 0, 2, 8},                      // 7: IQ3_S
    {10, 256, 84, 8, 0, 20, 8},                       // 8: Q2_K
    {18, 256, 98, 8, 4, 2, 8},                        // 9: IQ3_XXS
    {16, 256, 66, 8, 0, 2, 8},                        // 10: IQ2_XXS
    {17, 256, 74, 8, 1, 2, 8},                        // 11: IQ2_XS
    {22, 256, 82, 8, 2, 2, 8},                        // 12: IQ2_S
    {19, 256, 50, 4, 2, 2, 8},                        // 13: IQ1_S
    {29, 256, 56, 4, 2, 8, 8},                        // 14: IQ1_M
    {2, 32, 18, 16, 0, 2, 1},                         // 15: Q4_0
    {3, 32, 20, 16, 0, 4, 1},                         // 16: Q4_1
    {39, 32, 17, 16, 0, 1, 1},                        // 17: MXFP4
    {142, 128, 34, 8, 0, 2, 4},                       // 18: PQ2_0
    {QUANT_AFFINE_TYPE(2, 32), 32, 12, 8, 0, 4, 1},   // 19: AF2G32
    {QUANT_AFFINE_TYPE(2, 64), 64, 20, 8, 0, 4, 2},   // 20: AF2G64
    {QUANT_AFFINE_TYPE(2, 128), 128, 36, 8, 0, 4, 4}, // 21: AF2G128
    {QUANT_AFFINE_TYPE(3, 32), 32, 16, 8, 4, 4, 1},   // 22: AF3G32
    {QUANT_AFFINE_TYPE(3, 64), 64, 28, 8, 4, 4, 2},   // 23: AF3G64
    {QUANT_AFFINE_TYPE(3, 128), 128, 52, 8, 4, 4, 4}, // 24: AF3G128
    {QUANT_AFFINE_TYPE(4, 32), 32, 20, 16, 0, 4, 1},  // 25: AF4G32
    {QUANT_AFFINE_TYPE(4, 64), 64, 36, 16, 0, 4, 2},  // 26: AF4G64
    {QUANT_AFFINE_TYPE(4, 128), 128, 68, 16, 0, 4, 4},// 27: AF4G128
    {QUANT_AFFINE_TYPE(5, 32), 32, 24, 16, 4, 4, 1},  // 28: AF5G32
    {QUANT_AFFINE_TYPE(5, 64), 64, 44, 16, 4, 4, 2},  // 29: AF5G64
    {QUANT_AFFINE_TYPE(5, 128), 128, 84, 16, 4, 4, 4},// 30: AF5G128
    {QUANT_AFFINE_TYPE(6, 32), 32, 28, 16, 8, 4, 1},  // 31: AF6G32
    {QUANT_AFFINE_TYPE(6, 64), 64, 52, 16, 8, 4, 2},  // 32: AF6G64
    {QUANT_AFFINE_TYPE(6, 128), 128, 100, 16, 8, 4, 4},// 33: AF6G128
    {QUANT_AFFINE_TYPE(8, 32), 32, 36, 32, 0, 4, 1},  // 34: AF8G32
    {QUANT_AFFINE_TYPE(8, 64), 64, 68, 32, 0, 4, 2},  // 35: AF8G64
    {QUANT_AFFINE_TYPE(8, 128), 128, 132, 32, 0, 4, 4},// 36: AF8G128
    {QUANT_NVFP4_TYPE, 256, 148, 16, 0, 20, 8},       // 37: NVFP4
    {QUANT_FP8_TYPE, 256, 260, 32, 0, 4, 8},          // 38: FP8
    {6, 32, 22, 16, 4, 2, 1},                         // 39: Q5_0
    {7, 32, 24, 16, 4, 4, 1},                         // 40: Q5_1
    {30, 256, 512, 64, 0, 4, 8},                      // 41: BF16
    {1, 256, 512, 64, 0, 4, 8},                       // 42: F16
    {42, 64, 18, 8, 0, 2, 2},                         // 43: Q2_0
    {QUANT_NVFP464_TYPE, 64, 40, 16, 0, 8, 2},        // 44: NVFP4_64
    {QUANT_MXFP8_TYPE, 32, 33, 32, 0, 1, 1},          // 45: MXFP8
    {QUANT_BF1664_TYPE, 64, 128, 64, 0, 4, 2},        // 46: BF16_64
    {QUANT_F1664_TYPE, 64, 128, 64, 0, 4, 2},         // 47: F16_64
    {QUANT_FP8128_TYPE, 128, 132, 32, 0, 4, 4},       // 48: FP8_128
    {QUANT_ZERO_POINT_TYPE(4, 32), 32, 20, 16, 0, 4, 1}, // 49: ZP4G32
    {QUANT_ZERO_POINT_TYPE(4, 64), 64, 36, 16, 0, 4, 2}, // 50: ZP4G64
    {QUANT_ZERO_POINT_TYPE(4, 128), 128, 68, 16, 0, 4, 4},// 51: ZP4G128
    {QUANT_ZERO_POINT_TYPE(8, 32), 32, 36, 32, 0, 4, 1}, // 52: ZP8G32
    {QUANT_ZERO_POINT_TYPE(8, 64), 64, 68, 32, 0, 4, 2}, // 53: ZP8G64
    {QUANT_ZERO_POINT_TYPE(8, 128), 128, 132, 32, 0, 4, 4},// 54: ZP8G128
};

struct RumlxGgufRepackParams {
    uint32_t rows;          // multiple of QUANT_TILE_ROWS (64)
    uint32_t input_size;    // K (multiple of 32 and block_elements)
    uint32_t fmt;           // GGUF_FMT_*
    uint32_t src_row_bytes; // bytes per native staged row
};

static inline bool rumlx_quant_affine_format(uint fmt) {
    return fmt >= GGUF_FMT_AF2G32 && fmt <= GGUF_FMT_AF8G128;
}

static inline bool rumlx_quant_zero_point_format(uint fmt) {
    return fmt >= GGUF_FMT_ZP4G32 && fmt <= GGUF_FMT_ZP8G128;
}

static inline uint rumlx_quant_affine_bits(uint fmt) {
    return (kRumlxQuantFormats[fmt].ggml_type >> 8) & 0xFFu;
}

static inline uint rumlx_quant_slot(uint e) {
    return 8u * ((e >> 2) & 3u) + 4u * (e >> 4) + (e & 3u);
}

static inline ulong rumlx_quant_tile_index(uint row, uint block, uint blocks) {
    return (ulong(row / QUANT_TILE_ROWS) * blocks + block) * QUANT_TILE_ROWS +
           (row % QUANT_TILE_ROWS);
}

static inline uint rumlx_gguf_bit_word(thread const uchar* slots, uint bits, uint w) {
    const uint per = 32u / bits;
    uint word = 0u;
    for (uint i = 0; i < per; ++i) {
        word |= uint(slots[w * per + i]) << (bits * i);
    }
    return word;
}

static inline void rumlx_gguf_store_bits(thread const uchar* slots, uint bits, device uchar* dst) {
    for (uint w = 0; w < bits; ++w) {
        ((device uint*)dst)[w] = rumlx_gguf_bit_word(slots, bits, w);
    }
}

static inline void rumlx_gguf_store_pairs(thread const uchar* slots, device uchar* dst) {
    for (uint c = 0; c < 4u; ++c) {
        uint word = 0u;
        for (uint i = 0; i < 8u; ++i) {
            word |= uint(slots[8u * c + i]) << ((i & 1u) * 16u + 4u * (i >> 1));
        }
        ((device uint*)dst)[c] = word;
    }
}

static inline void rumlx_gguf_copy_native(
    device const uchar* blk,
    uint j,
    constant RumlxQuantFormatDesc& f,
    uint at0,
    uint at1,
    uint atMeta,
    device uchar* out0,
    device uchar* out1,
    device uchar* meta) {
    for (uint i = 0; i < f.plane0_bytes; ++i) {
        out0[i] = blk[at0 + f.plane0_bytes * j + i];
    }
    for (uint i = 0; i < f.plane1_bytes; ++i) {
        out1[i] = blk[at1 + f.plane1_bytes * j + i];
    }
    if (j == 0u) {
        for (uint i = 0; i < f.meta_bytes; ++i) {
            meta[i] = blk[atMeta + i];
        }
    }
}

static inline uint rumlx_gguf_nibble_pairs(uint x) {
    return (x & 0xFu) | ((x >> 12) & 0xF0u) | ((x << 8) & 0xF0000u) | ((x >> 4) & 0xF00000u);
}

static inline void rumlx_gguf_repack_k_words(
    device const uchar* blk,
    uint qs_at,
    bool fifth,
    uint j,
    device uchar* out0,
    device uchar* out1,
    device uchar* meta) {
    device const uint* qs = (device const uint*)(blk + qs_at + (j / 2u) * 32u);
    uint4 pairs;
    for (uint c = 0; c < 4u; ++c) {
        pairs[c] = rumlx_gguf_nibble_pairs((qs[c] >> (4u * (j % 2u))) & 0x0F0F0F0Fu) |
                   (rumlx_gguf_nibble_pairs((qs[4u + c] >> (4u * (j % 2u))) & 0x0F0F0F0Fu) << 8);
    }
    *(device uint4*)out0 = pairs;
    if (fifth) {
        device const uint* qh = (device const uint*)(blk + 16u);
        uint bits = 0u;
        for (uint k = 0; k < 8u; ++k) {
            bits |= (((((qh[k] >> j) & 0x01010101u) * 0x204081u) >> 21) & 0xFu)
                    << (8u * (k % 4u) + 4u * (k / 4u));
        }
        *(device uint*)out1 = bits;
    }
    device const uint* head = (device const uint*)blk;
    if (j == 0u) {
        *(device uint4*)meta = uint4(head[0], head[1], head[2], head[3]);
    }
}

static inline void rumlx_gguf_repack_affine_codes(
    device const uchar* codes,
    uint fmt,
    uint j,
    device uchar* out0,
    device uchar* out1) {
    const uint bits = rumlx_quant_affine_bits(fmt);
    const uint low = (bits == 8u) ? 8u : (bits <= 3u ? 2u : 4u);
    uchar lo[32], hi[32];
    for (uint e = 0; e < 32u; ++e) {
        const uint at = (32u * j + e) * bits;
        const uint shift = at % 8u;
        const uint word =
            uint(codes[at / 8u]) | (shift + bits > 8u ? (uint(codes[at / 8u + 1u]) << 8) : 0u);
        const uint code = (word >> shift) & ((1u << bits) - 1u);
        lo[rumlx_quant_slot(e)] = uchar(code & ((1u << low) - 1u));
        hi[rumlx_quant_slot(e)] = uchar(code >> low);
    }
    if (low == 4u) {
        rumlx_gguf_store_pairs(lo, out0);
    } else {
        rumlx_gguf_store_bits(lo, low, out0);
    }
    if (bits != low) {
        rumlx_gguf_store_bits(hi, bits - low, out1);
    }
}

static inline void rumlx_gguf_repack_nibbles(
    device const uchar* codes,
    uint j,
    device uchar* out0) {
    uchar lo[32];
    for (uint e = 0; e < 32u; ++e) {
        lo[rumlx_quant_slot(e)] = (codes[16u * j + e / 2u] >> (4u * (e % 2u))) & 15u;
    }
    rumlx_gguf_store_bits(lo, 4u, out0);
}

static inline void rumlx_gguf_repack_group(
    device const uchar* row,
    uint fmt,
    uint G,
    uint n,
    uint g,
    device uchar* plane0,
    device uchar* plane1,
    device uchar* meta_plane) {
    constant RumlxQuantFormatDesc& f = kRumlxQuantFormats[fmt];
    const uint b = g / f.meta_groups;
    const uint j = g % f.meta_groups;
    device const uchar* blk = row + ulong(b) * f.block_bytes;
    device uchar* out0 = plane0 + rumlx_quant_tile_index(n, g, G) * f.plane0_bytes;
    device uchar* out1 =
        (f.plane1_bytes > 0u) ? (plane1 + rumlx_quant_tile_index(n, g, G) * f.plane1_bytes)
                              : plane1;
    device uchar* meta =
        meta_plane + rumlx_quant_tile_index(n, b, G / f.meta_groups) * f.meta_bytes;

    uchar lo[32], hi[32];
    if (rumlx_quant_affine_format(fmt) || rumlx_quant_zero_point_format(fmt)) {
        rumlx_gguf_repack_affine_codes(blk + 4u, fmt, j, out0, out1);
        if (j == 0u) {
            for (uint i = 0; i < 4u; ++i) {
                meta[i] = blk[i];
            }
        }
        return;
    }

    switch (fmt) {
        case GGUF_FMT_Q4K:
            rumlx_gguf_repack_k_words(blk, 16u, false, j, out0, out1, meta);
            break;
        case GGUF_FMT_Q5K:
            rumlx_gguf_repack_k_words(blk, 48u, true, j, out0, out1, meta);
            break;
        case GGUF_FMT_IQ4XS: {
            for (uint l = 0; l < 16u; ++l) {
                const uchar q = blk[8u + 16u * j + l];
                lo[rumlx_quant_slot(l)] = q & 15u;
                lo[rumlx_quant_slot(16u + l)] = q >> 4;
            }
            rumlx_gguf_store_bits(lo, 4u, out0);
            if (j == 0u) {
                for (uint i = 0; i < 8u; ++i) {
                    meta[i] = blk[i];
                }
            }
            break;
        }
        case GGUF_FMT_Q6K: {
            const uint hb = j / 4u;
            const uint quarter = j % 4u;
            for (uint e = 0; e < 32u; ++e) {
                lo[rumlx_quant_slot(e)] =
                    (blk[64u * hb + 32u * (quarter & 1u) + e] >> (4u * (quarter >> 1))) & 15u;
                hi[rumlx_quant_slot(e)] = (blk[128u + 32u * hb + e] >> (2u * quarter)) & 3u;
            }
            rumlx_gguf_store_pairs(lo, out0);
            rumlx_gguf_store_bits(hi, 2u, out1);
            if (j == 0u) {
                for (uint i = 0; i < 16u; ++i) {
                    meta[i] = blk[192u + i];
                }
                meta[16] = blk[208];
                meta[17] = blk[209];
                meta[18] = 0u;
                meta[19] = 0u;
            }
            break;
        }
        case GGUF_FMT_Q3K: {
            const uint hb = j / 4u;
            const uint jj = j % 4u;
            for (uint e = 0; e < 32u; ++e) {
                lo[rumlx_quant_slot(e)] = (blk[32u + 32u * hb + e] >> (2u * jj)) & 3u;
                hi[rumlx_quant_slot(e)] = (blk[e] >> j) & 1u;
            }
            rumlx_gguf_store_bits(lo, 2u, out0);
            rumlx_gguf_store_bits(hi, 1u, out1);
            if (j == 0u) {
                meta[0] = blk[108];
                meta[1] = blk[109];
                meta[2] = 0u;
                meta[3] = 0u;
                for (uint i = 0; i < 12u; ++i) {
                    meta[4u + i] = blk[96u + i];
                }
            }
            break;
        }
        case GGUF_FMT_Q80: {
            for (uint e = 0; e < 32u; ++e) {
                lo[rumlx_quant_slot(e)] = blk[2u + e];
            }
            rumlx_gguf_store_bits(lo, 8u, out0);
            meta[0] = blk[0];
            meta[1] = blk[1];
            break;
        }
        case GGUF_FMT_Q2K: {
            for (uint e = 0; e < 32u; ++e) {
                lo[rumlx_quant_slot(e)] =
                    (blk[16u + 32u * (j / 4u) + e] >> (2u * (j % 4u))) & 3u;
            }
            rumlx_gguf_store_bits(lo, 2u, out0);
            if (j == 0u) {
                for (uint i = 0; i < 4u; ++i) {
                    meta[i] = blk[80u + i];
                }
                for (uint i = 0; i < 16u; ++i) {
                    meta[4u + i] = blk[i];
                }
            }
            break;
        }
        case GGUF_FMT_PQ20:
        case GGUF_FMT_Q20: {
            device const ushort* qs = (device const ushort*)(blk + 2u + 8u * j);
            const uint q0 = qs[0], q1 = qs[1], q2 = qs[2], q3 = qs[3];
            *(device uint2*)out0 = uint2(
                (q0 & 0xFFu) | ((q2 & 0xFFu) << 8) | ((q0 >> 8) << 16) | ((q2 >> 8) << 24),
                (q1 & 0xFFu) | ((q3 & 0xFFu) << 8) | ((q1 >> 8) << 16) | ((q3 >> 8) << 24));
            if (j == 0u) {
                *(device ushort*)meta = *(device const ushort*)blk;
            }
            break;
        }
        case GGUF_FMT_IQ4NL:
        case GGUF_FMT_Q40:
        case GGUF_FMT_Q41:
        case GGUF_FMT_MXFP4: {
            for (uint l = 0; l < 16u; ++l) {
                const uchar q = blk[f.meta_bytes + l];
                lo[rumlx_quant_slot(l)] = q & 15u;
                lo[rumlx_quant_slot(16u + l)] = q >> 4;
            }
            if (fmt == GGUF_FMT_Q40 || fmt == GGUF_FMT_Q41) {
                rumlx_gguf_store_pairs(lo, out0);
            } else {
                rumlx_gguf_store_bits(lo, 4u, out0);
            }
            for (uint i = 0; i < f.meta_bytes; ++i) {
                meta[i] = blk[i];
            }
            break;
        }
        case GGUF_FMT_Q50:
        case GGUF_FMT_Q51: {
            device const uchar* qh = blk + f.meta_bytes;
            device const uchar* qs = qh + 4u;
            for (uint l = 0; l < 16u; ++l) {
                lo[rumlx_quant_slot(l)] = qs[l] & 15u;
                lo[rumlx_quant_slot(16u + l)] = qs[l] >> 4;
            }
            for (uint e = 0; e < 32u; ++e) {
                hi[rumlx_quant_slot(e)] = (qh[e / 8u] >> (e % 8u)) & 1u;
            }
            rumlx_gguf_store_pairs(lo, out0);
            rumlx_gguf_store_bits(hi, 1u, out1);
            for (uint i = 0; i < f.meta_bytes; ++i) {
                meta[i] = blk[i];
            }
            break;
        }
        case GGUF_FMT_NVFP4:
        case GGUF_FMT_NVFP464: {
            rumlx_gguf_repack_nibbles(blk + f.meta_bytes, j, out0);
            if (j == 0u) {
                for (uint i = 0; i < f.meta_bytes; ++i) {
                    meta[i] = blk[i];
                }
            }
            break;
        }
        case GGUF_FMT_FP8:
        case GGUF_FMT_FP8128:
        case GGUF_FMT_MXFP8: {
            for (uint e = 0; e < 32u; ++e) {
                lo[rumlx_quant_slot(e)] = blk[f.meta_bytes + 32u * j + e];
            }
            rumlx_gguf_store_bits(lo, 8u, out0);
            if (j == 0u) {
                for (uint i = 0; i < f.meta_bytes; ++i) {
                    meta[i] = blk[i];
                }
            }
            break;
        }
        case GGUF_FMT_BF16:
        case GGUF_FMT_F16:
        case GGUF_FMT_BF1664:
        case GGUF_FMT_F1664: {
            device const ushort* values = (device const ushort*)blk + 32u * j;
            for (uint e = 0; e < 32u; ++e) {
                ((device ushort*)out0)[rumlx_quant_slot(e)] = values[e];
            }
            if (j == 0u) {
                *((device float*)meta) = 1.0f;
            }
            break;
        }
        case GGUF_FMT_IQ3XXS:
        case GGUF_FMT_IQ2XXS:
        case GGUF_FMT_IQ2XS:
            rumlx_gguf_copy_native(blk, j, f, 2u, 66u, 0u, out0, out1, meta);
            break;
        case GGUF_FMT_IQ1S:
            rumlx_gguf_copy_native(blk, j, f, 2u, 34u, 0u, out0, out1, meta);
            break;
        case GGUF_FMT_IQ1M:
            rumlx_gguf_copy_native(blk, j, f, 0u, 32u, 48u, out0, out1, meta);
            break;
        case GGUF_FMT_IQ2S: {
            for (uint i = 0; i < 4u; ++i) {
                out0[i] = blk[2u + 4u * j + i];
                out0[4u + i] = blk[34u + 4u * j + i];
            }
            out1[0] = blk[66u + j];
            out1[1] = blk[74u + j];
            if (j == 0u) {
                meta[0] = blk[0];
                meta[1] = blk[1];
            }
            break;
        }
        case GGUF_FMT_IQ3S:
        default: {
            device const uchar* qs = blk + 2u + 8u * j;
            device const uchar* signs = blk + 74u + 4u * j;
            const uint qh = blk[66u + j];
            const uint scale = (blk[106u + j / 2u] >> (4u * (j % 2u))) & 15u;
            for (uint e = 0; e < 32u; ++e) {
                hi[rumlx_quant_slot(e)] = (signs[e / 8u] >> (e % 8u)) & 1u;
            }
            const uint sign = rumlx_gguf_bit_word(hi, 1u, 0u);
            for (uint c = 0; c < 4u; ++c) {
                ((device uint*)out0)[c] = uint(qs[c]) | (uint(qs[4u + c]) << 8) |
                                          (((sign >> (8u * c)) & 0xFFu) << 16) |
                                          (((qh >> c) & 1u) << 24) |
                                          (((qh >> (4u + c)) & 1u) << 25) |
                                          (scale << 26);
            }
            if (j == 0u) {
                meta[0] = blk[0];
                meta[1] = blk[1];
            }
            break;
        }
    }
}

kernel void rumlx_gguf_repack(
    device const uchar* src [[buffer(0)]],
    device uchar* plane0 [[buffer(1)]],
    device uchar* plane1 [[buffer(2)]],
    device uchar* meta [[buffer(3)]],
    constant RumlxGgufRepackParams& p [[buffer(4)]],
    uint t [[thread_position_in_grid]]) {
    const uint G = p.input_size / 32u;
    if (p.fmt >= GGUF_FMT_COUNT || t >= p.rows * G) {
        return;
    }
    const uint n = t / G;
    const uint g = t % G;
    rumlx_gguf_repack_group(
        src + ulong(n) * ulong(p.src_row_bytes),
        p.fmt,
        G,
        n,
        g,
        plane0,
        plane1,
        meta);
}
