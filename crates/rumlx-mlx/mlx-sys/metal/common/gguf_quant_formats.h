// Shared Metal 3.2+ GGUF MDGG0001 format descriptors, per-format decoders,
// and chunk/32-group dequantization helpers for both `rumlx_mlx_base.metallib`
// (Metal 3.2, M1-M6) and `rumlx_mlx_nax.metallib` (Metal 4.0, M5/M6).
//
// Format IDs, lane-owned chunk slot ordering (`quant_slot`), and three-plane
// tile geometry (`QUANT_TILE_ROWS = 64`) match `gguf_repack.metal` and
// Splash's Apache-2.0 `metal/abi/QuantFormat.h` + `kernels/common/quant_formats.h`
// + `kernels/common/gguf_staged.h`.
//
// Includers MUST set `#pragma clang fp reassociate(off)` before including.

#pragma once

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc++17-extensions"
#endif

#include "gguf_quant_tables.h"
#include <metal_stdlib>
using namespace metal;

#ifndef QUANT_TILE_ROWS
#define QUANT_TILE_ROWS 64u
#endif

// Format IDs matching `QuantFormat.h` and `gguf_repack.metal` verbatim.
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
#define QUANT_ZERO_POINT_BITS 0x1FFu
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

constant constexpr RumlxQuantFormatDesc kQuantFormats[GGUF_FMT_COUNT] = {
    {12, 256, 144, 16, 0, 16, 8},                         // 0: Q4_K
    {23, 256, 136, 16, 0, 8, 8},                          // 1: IQ4_XS
    {20, 32, 18, 16, 0, 2, 1},                            // 2: IQ4_NL
    {13, 256, 176, 16, 4, 16, 8},                         // 3: Q5_K
    {14, 256, 210, 16, 8, 20, 8},                         // 4: Q6_K
    {11, 256, 110, 8, 4, 16, 8},                          // 5: Q3_K
    {8, 32, 34, 32, 0, 2, 1},                             // 6: Q8_0
    {21, 256, 110, 16, 0, 2, 8},                          // 7: IQ3_S
    {10, 256, 84, 8, 0, 20, 8},                           // 8: Q2_K
    {18, 256, 98, 8, 4, 2, 8},                            // 9: IQ3_XXS
    {16, 256, 66, 8, 0, 2, 8},                            // 10: IQ2_XXS
    {17, 256, 74, 8, 1, 2, 8},                            // 11: IQ2_XS
    {22, 256, 82, 8, 2, 2, 8},                            // 12: IQ2_S
    {19, 256, 50, 4, 2, 2, 8},                            // 13: IQ1_S
    {29, 256, 56, 4, 2, 8, 8},                            // 14: IQ1_M
    {2, 32, 18, 16, 0, 2, 1},                             // 15: Q4_0
    {3, 32, 20, 16, 0, 4, 1},                             // 16: Q4_1
    {39, 32, 17, 16, 0, 1, 1},                            // 17: MXFP4
    {142, 128, 34, 8, 0, 2, 4},                           // 18: PQ2_0
    {QUANT_AFFINE_TYPE(2, 32), 32, 12, 8, 0, 4, 1},       // 19: AF2G32
    {QUANT_AFFINE_TYPE(2, 64), 64, 20, 8, 0, 4, 2},       // 20: AF2G64
    {QUANT_AFFINE_TYPE(2, 128), 128, 36, 8, 0, 4, 4},     // 21: AF2G128
    {QUANT_AFFINE_TYPE(3, 32), 32, 16, 8, 4, 4, 1},       // 22: AF3G32
    {QUANT_AFFINE_TYPE(3, 64), 64, 28, 8, 4, 4, 2},       // 23: AF3G64
    {QUANT_AFFINE_TYPE(3, 128), 128, 52, 8, 4, 4, 4},     // 24: AF3G128
    {QUANT_AFFINE_TYPE(4, 32), 32, 20, 16, 0, 4, 1},      // 25: AF4G32
    {QUANT_AFFINE_TYPE(4, 64), 64, 36, 16, 0, 4, 2},      // 26: AF4G64
    {QUANT_AFFINE_TYPE(4, 128), 128, 68, 16, 0, 4, 4},    // 27: AF4G128
    {QUANT_AFFINE_TYPE(5, 32), 32, 24, 16, 4, 4, 1},      // 28: AF5G32
    {QUANT_AFFINE_TYPE(5, 64), 64, 44, 16, 4, 4, 2},      // 29: AF5G64
    {QUANT_AFFINE_TYPE(5, 128), 128, 84, 16, 4, 4, 4},    // 30: AF5G128
    {QUANT_AFFINE_TYPE(6, 32), 32, 28, 16, 8, 4, 1},      // 31: AF6G32
    {QUANT_AFFINE_TYPE(6, 64), 64, 52, 16, 8, 4, 2},      // 32: AF6G64
    {QUANT_AFFINE_TYPE(6, 128), 128, 100, 16, 8, 4, 4},   // 33: AF6G128
    {QUANT_AFFINE_TYPE(8, 32), 32, 36, 32, 0, 4, 1},      // 34: AF8G32
    {QUANT_AFFINE_TYPE(8, 64), 64, 68, 32, 0, 4, 2},      // 35: AF8G64
    {QUANT_AFFINE_TYPE(8, 128), 128, 132, 32, 0, 4, 4},   // 36: AF8G128
    {QUANT_NVFP4_TYPE, 256, 148, 16, 0, 20, 8},           // 37: NVFP4
    {QUANT_FP8_TYPE, 256, 260, 32, 0, 4, 8},              // 38: FP8
    {6, 32, 22, 16, 4, 2, 1},                             // 39: Q5_0
    {7, 32, 24, 16, 4, 4, 1},                             // 40: Q5_1
    {30, 256, 512, 64, 0, 4, 8},                          // 41: BF16
    {1, 256, 512, 64, 0, 4, 8},                           // 42: F16
    {42, 64, 18, 8, 0, 2, 2},                             // 43: Q2_0
    {QUANT_NVFP464_TYPE, 64, 40, 16, 0, 8, 2},            // 44: NVFP4_64
    {QUANT_MXFP8_TYPE, 32, 33, 32, 0, 1, 1},              // 45: MXFP8
    {QUANT_BF1664_TYPE, 64, 128, 64, 0, 4, 2},            // 46: BF16_64
    {QUANT_F1664_TYPE, 64, 128, 64, 0, 4, 2},             // 47: F16_64
    {QUANT_FP8128_TYPE, 128, 132, 32, 0, 4, 4},           // 48: FP8_128
    {QUANT_ZERO_POINT_TYPE(4, 32), 32, 20, 16, 0, 4, 1},  // 49: ZP4G32
    {QUANT_ZERO_POINT_TYPE(4, 64), 64, 36, 16, 0, 4, 2},  // 50: ZP4G64
    {QUANT_ZERO_POINT_TYPE(4, 128), 128, 68, 16, 0, 4, 4},// 51: ZP4G128
    {QUANT_ZERO_POINT_TYPE(8, 32), 32, 36, 32, 0, 4, 1},  // 52: ZP8G32
    {QUANT_ZERO_POINT_TYPE(8, 64), 64, 68, 32, 0, 4, 2},  // 53: ZP8G64
    {QUANT_ZERO_POINT_TYPE(8, 128), 128, 132, 32, 0, 4, 4},// 54: ZP8G128
};

inline constexpr uint32_t quant_affine_format_of(uint32_t bits, uint32_t group) {
  const uint32_t row = bits <= 6 ? bits - 2 : 5;
  const uint32_t col = group == 32 ? 0 : group == 64 ? 1 : 2;
  return GGUF_FMT_AF2G32 + row * 3 + col;
}

inline constexpr uint32_t quant_zero_point_format_of(uint32_t bits, uint32_t group) {
  const uint32_t row = bits == 4 ? 0 : 1;
  const uint32_t col = group == 32 ? 0 : group == 64 ? 1 : 2;
  return GGUF_FMT_ZP4G32 + row * 3 + col;
}

enum QuantKind : ushort {
  QuantLinear,
  QuantCodebook,
  QuantInt8,
  QuantGrid,
  QuantFloat8,
  QuantFloat16,
};

inline half2 quant_e4m3_pair(uint pair) {
  return as_type<half2>(((pair & 0x007F007Fu) << 7) | ((pair & 0x00800080u) << 8));
}

inline half4 quant_e4m3_word(uint word) {
  const half2 even = quant_e4m3_pair(word & 0x00FF00FFu);
  const half2 odd = quant_e4m3_pair((word >> 8) & 0x00FF00FFu);
  return half4(even.x, odd.x, even.y, odd.y);
}

inline float quant_mxfp8_scale(uint e) {
  return as_type<float>(min(e + 8u, 255u) << 23);
}

struct QuantCoef {
  float2 s;
  float2 m = float2(0.0f);
};

#define RUMLX_QUANT_FORMAT(F, K, Z, G, InChunk)                                          \
  enum : uint {                                                                          \
    Id = F,                                                                              \
    P0 = kQuantFormats[F].plane0_bytes,                                                  \
    P1 = kQuantFormats[F].plane1_bytes,                                                  \
    MetaBytes = kQuantFormats[F].meta_bytes                                              \
  };                                                                                     \
  enum : ushort { MetaGroups = kQuantFormats[F].meta_groups, Zero = Z, Group = G };      \
  static constexpr constant QuantKind Kind = K;                                          \
  static constexpr constant bool ScaleInChunk = InChunk

constant constexpr uint kQuantPairTableEntries = 256u;

template <class F, class T>
inline bool quant_pair_entries(threadgroup T* table, uint thread_index, uint threads) {
  if constexpr (F::Kind == QuantCodebook) {
    for (uint i = thread_index; i < kQuantPairTableEntries; i += threads) {
      table[i] = T(float2(F::value(i & 15u), F::value(i >> 4)));
    }
  }
  return F::Kind == QuantCodebook;
}

template <class F, class T>
inline void quant_pair_table(threadgroup T* table, uint thread_index, uint threads) {
  if constexpr (F::Kind == QuantCodebook) {
    quant_pair_entries<F>(table, thread_index, threads);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

inline uint4 quant_nibble_pairs(uint word) {
  return (uint4(word) >> uint4(0, 4, 8, 12)) & 0x000F000Fu;
}

inline uint quant_spread1(uint bits) {
  return (bits & 0x5555u) | ((bits & 0xAAAAu) << 15);
}

inline uint quant_spread2(uint bits) {
  return (bits & 0x3333u) | ((bits & 0xCCCCu) << 14);
}

inline QuantCoef quant_k4_coef(uint4 hdr, ushort j) {
  uint sc, m;
  if (j < 4u) {
    const uint sh = 8u * j;
    sc = (hdr.y >> sh) & 63u;
    m = (hdr.z >> sh) & 63u;
  } else {
    const uint sh = 8u * (j - 4u), w = hdr.w >> sh;
    sc = (w & 0xFu) | ((((hdr.y >> sh) >> 6) & 3u) << 4);
    m = ((w >> 4) & 0xFu) | ((((hdr.z >> sh) >> 6) & 3u) << 4);
  }
  const half d = as_type<half>(ushort(hdr.x & 0xFFFFu));
  const half dmin = as_type<half>(ushort(hdr.x >> 16));
  return {float2(float(d) * float(sc)), float2(-float(dmin) * float(m))};
}

inline uint quant_scale_pair(packed_uint4 bytes, ushort j) {
  const uint word = j < 2u ? bytes.x : (j < 4u ? bytes.y : (j < 6u ? bytes.z : bytes.w));
  return word >> (16u * (j & 1u));
}

inline uint quant_signs7(uint index) {
  return index | ((popcount(index) & 1u) << 7);
}

inline uint quant_chunk_signs7(uint word, ushort c) {
  const uint l = 7u * (c >> 1), h = 4u * (c & 1u);
  return ((quant_signs7((word >> l) & 127u) >> h) & 0xFu) |
         (((quant_signs7((word >> (l + 14u)) & 127u) >> h) & 0xFu) << 4);
}

inline uint2 quant_grid8(uint64_t a, uint64_t b, uint h) {
  return h ? uint2(as_type<uint2>(a).y, as_type<uint2>(b).y)
           : uint2(as_type<uint2>(a).x, as_type<uint2>(b).x);
}

inline QuantCoef quant_iq2_coef(ushort d, uint scales) {
  const float s = float(as_type<half>(d));
  return {float2(
      s * float(1u + 2u * (scales & 0xFu)) * 0.125f,
      s * float(1u + 2u * ((scales >> 4) & 0xFu)) * 0.125f)};
}

inline uint2 quant_byte_pairs(uint v) {
  return uint2(
      (v & 0xFFu) | ((v & 0xFF00u) << 8),
      ((v >> 16) & 0xFFu) | ((v >> 8) & 0xFF0000u));
}

inline uint4 quant_iq1_codes(uint q) {
  const uint h = 4u * ((q >> 22) & 1u);
  const uint2 lo = quant_byte_pairs((kIQ1SGrid[q & 0x7FFu] >> h) & 0x0F0F0F0Fu);
  const uint2 hi = quant_byte_pairs((kIQ1SGrid[(q >> 11) & 0x7FFu] >> h) & 0x0F0F0F0Fu);
  const uint2 delta = select(uint2(0x00020002u), uint2(0u), bool2((q >> 23) & 1u, (q >> 24) & 1u));
  return uint4((lo << 3) | delta.x, (hi << 3) | delta.y);
}

// ============================================================================
// Per-Format Decoders (exact mirror of 3rd/splash/kernels/common/quant_formats.h)
// ============================================================================

struct FmtQ4K {
  RUMLX_QUANT_FORMAT(GGUF_FMT_Q4K, QuantLinear, 0, 32, false);
  struct Payload { uint4 a; };
  typedef uint Chunk;
  typedef uint4 Meta;
  static Payload load(device const uchar* p0, device const uchar*) { return {*((device const uint4*)p0)}; }
  static Meta loadMeta(device const uchar* m) { return *((device const uint4*)m); }
  static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
  static uint4 codes(Chunk q) { return quant_nibble_pairs(q); }
  static QuantCoef coef(Meta hdr, ushort j) { return quant_k4_coef(hdr, j); }
};

struct FmtQ5K {
  RUMLX_QUANT_FORMAT(GGUF_FMT_Q5K, QuantLinear, 0, 32, false);
  struct Payload { uint4 a; uint b; };
  typedef uint2 Chunk;
  typedef uint4 Meta;
  static Payload load(device const uchar* p0, device const uchar* p1) {
    return {*((device const uint4*)p0), *((device const uint*)p1)};
  }
  static Meta loadMeta(device const uchar* m) { return *((device const uint4*)m); }
  static Chunk chunk(Payload w, ushort c) {
    return uint2(w.a[c], quant_spread1(w.b >> (16u * (c >> 1))) >> (8u * (c & 1u)));
  }
  static uint4 codes(Chunk q) {
    return quant_nibble_pairs(q.x) | (((uint4(q.y) >> uint4(0, 2, 4, 6)) & 0x00010001u) << 4);
  }
  static QuantCoef coef(Meta hdr, ushort j) { return quant_k4_coef(hdr, j); }
};

struct FmtQ6K {
  RUMLX_QUANT_FORMAT(GGUF_FMT_Q6K, QuantLinear, 32, 16, false);
  struct Payload { uint4 a; uint2 b; };
  typedef uint2 Chunk;
  struct Meta { packed_uint4 sc; uint d; };
  static Payload load(device const uchar* p0, device const uchar* p1) {
    return {*((device const uint4*)p0), *((device const uint2*)p1)};
  }
  static Meta loadMeta(device const uchar* m) {
    Meta r;
    r.sc = *((device const packed_uint4*)m);
    r.d = *((device const uint*)(m + 16));
    return r;
  }
  static Chunk chunk(Payload w, ushort c) {
    return uint2(w.a[c], quant_spread2(w.b[c >> 1] >> (16u * (c & 1u))));
  }
  static uint4 codes(Chunk q) {
    return quant_nibble_pairs(q.x) | (((uint4(q.y) >> uint4(0, 4, 8, 12)) & 0x00030003u) << 4);
  }
  static QuantCoef coef(Meta mt, ushort j) {
    const float d = float(as_type<half>(ushort(mt.d & 0xFFFFu)));
    const uint pair = quant_scale_pair(mt.sc, j);
    return {float2(d * float(as_type<char>(uchar(pair & 0xFFu))), d * float(as_type<char>(uchar(pair >> 8))))};
  }
};

struct FmtQ3K {
  RUMLX_QUANT_FORMAT(GGUF_FMT_Q3K, QuantLinear, 4, 16, false);
  struct Payload { uint2 a; uint b; };
  typedef uint2 Chunk;
  typedef uint4 Meta;
  static Payload load(device const uchar* p0, device const uchar* p1) {
    return {*((device const uint2*)p0), *((device const uint*)p1)};
  }
  static Meta loadMeta(device const uchar* m) { return *((device const uint4*)m); }
  static Chunk chunk(Payload w, ushort c) {
    return uint2(
        quant_spread2(w.a[c >> 1] >> (16u * (c & 1u))),
        quant_spread1(w.b >> (16u * (c >> 1))) >> (8u * (c & 1u)));
  }
  static uint4 codes(Chunk q) {
    return ((uint4(q.x) >> uint4(0, 4, 8, 12)) & 0x00030003u) |
           (((uint4(q.y) >> uint4(0, 2, 4, 6)) & 0x00010001u) << 2);
  }
  static QuantCoef coef(Meta mt, ushort j) {
    const float d = float(as_type<half>(ushort(mt.x & 0xFFFFu)));
    const uint t0 = mt.y, t1 = mt.z, t2 = mt.w;
    uint aux;
    switch (j >> 1) {
      case 0: aux = (t0 & 0x0f0f0f0fu) | (((t2 >> 0) & 0x03030303u) << 4); break;
      case 1: aux = (t1 & 0x0f0f0f0fu) | (((t2 >> 2) & 0x03030303u) << 4); break;
      case 2: aux = ((t0 >> 4) & 0x0f0f0f0fu) | (((t2 >> 4) & 0x03030303u) << 4); break;
      default: aux = ((t1 >> 4) & 0x0f0f0f0fu) | (((t2 >> 6) & 0x03030303u) << 4); break;
    }
    const uint pair = aux >> (16u * (j & 1u));
    return {float2(d * float(int(pair & 0xFFu) - 32), d * float(int((pair >> 8) & 0xFFu) - 32))};
  }
};

struct FmtIQ4XS {
  RUMLX_QUANT_FORMAT(GGUF_FMT_IQ4XS, QuantCodebook, 0, 32, false);
  struct Payload { uint4 a; };
  typedef uint Chunk;
  typedef uint2 Meta;
  typedef float Scale;
  static half value(uint i) { return half(kIQ4NLValues[i]); }
  static Payload load(device const uchar* p0, device const uchar*) { return {*((device const uint4*)p0)}; }
  static Meta loadMeta(device const uchar* m) { return *((device const uint2*)m); }
  static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
  static uint indices(Chunk q) { return q; }
  static QuantCoef coef(Meta mt, ushort j) {
    const half d = as_type<half>(ushort(mt.x & 0xFFFFu));
    const uint sh = mt.x >> 16;
    const int ls = int((mt.y >> (4u * j)) & 0xFu) | int(((sh >> (2u * j)) & 3u) << 4);
    return {float2(float(d) * float(ls - 32))};
  }
};

struct FmtIQ4NL {
  RUMLX_QUANT_FORMAT(GGUF_FMT_IQ4NL, QuantCodebook, 0, 32, false);
  struct Payload { uint4 a; };
  typedef uint Chunk;
  typedef ushort Meta;
  typedef half Scale;
  static half value(uint i) { return half(kIQ4NLValues[i]); }
  static Payload load(device const uchar* p0, device const uchar*) { return {*((device const uint4*)p0)}; }
  static Meta loadMeta(device const uchar* m) { return *((device const ushort*)m); }
  static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
  static uint indices(Chunk q) { return q; }
  static QuantCoef coef(Meta mt, ushort) { return {float2(float(as_type<half>(mt)))}; }
};

struct FmtQ80 {
  RUMLX_QUANT_FORMAT(GGUF_FMT_Q80, QuantInt8, 0, 32, false);
  struct Payload { uint4 a; uint4 b; };
  typedef uint2 Chunk;
  typedef ushort Meta;
  typedef half Scale;
  static Payload load(device const uchar* p0, device const uchar*) {
    return {*((device const uint4*)p0), *((device const uint4*)(p0 + 16))};
  }
  static Meta loadMeta(device const uchar* m) { return *((device const ushort*)m); }
  static Chunk chunk(Payload w, ushort c) {
    const uint4 h = c < 2u ? w.a : w.b;
    return (c & 1u) ? h.zw : h.xy;
  }
  static uint2 values(Chunk q) { return q; }
  static QuantCoef coef(Meta mt, ushort) { return {float2(float(as_type<half>(mt)))}; }
};

struct FmtIQ3S {
  RUMLX_QUANT_FORMAT(GGUF_FMT_IQ3S, QuantGrid, 0, 32, true);
  struct Payload { uint4 a; };
  typedef uint Chunk;
  typedef ushort Meta;
  static Payload load(device const uchar* p0, device const uchar*) { return {*((device const uint4*)p0)}; }
  static Meta loadMeta(device const uchar* m) { return *((device const ushort*)m); }
  static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
  static uint2 grid(Chunk q) {
    return uint2(
        kIQ3SGrid[(q & 0xFFu) | ((q >> 16) & 0x100u)],
        kIQ3SGrid[((q >> 8) & 0xFFu) | ((q >> 17) & 0x100u)]);
  }
  static uint signs(Chunk q) { return (q >> 16) & 0xFFu; }
  static QuantCoef coef(Meta mt, Chunk q) {
    return {float2(float(as_type<half>(mt)) * float(1u + 2u * ((q >> 26) & 0xFu)))};
  }
};

struct FmtQ2K {
  RUMLX_QUANT_FORMAT(GGUF_FMT_Q2K, QuantLinear, 0, 16, false);
  struct Payload { uint2 a; };
  typedef uint Chunk;
  struct Meta { uint dm; packed_uint4 sc; };
  static Payload load(device const uchar* p0, device const uchar*) { return {*((device const uint2*)p0)}; }
  static Meta loadMeta(device const uchar* m) {
    Meta r;
    r.dm = *((device const uint*)m);
    r.sc = *((device const packed_uint4*)(m + 4));
    return r;
  }
  static Chunk chunk(Payload w, ushort c) { return quant_spread2(w.a[c >> 1] >> (16u * (c & 1u))); }
  static uint4 codes(Chunk q) { return (uint4(q) >> uint4(0, 4, 8, 12)) & 0x00030003u; }
  static QuantCoef coef(Meta mt, ushort j) {
    const float d = float(as_type<half>(ushort(mt.dm & 0xFFFFu)));
    const float dmin = float(as_type<half>(ushort(mt.dm >> 16)));
    const uint pair = quant_scale_pair(mt.sc, j);
    return {
        float2(d * float(pair & 0xFu), d * float((pair >> 8) & 0xFu)),
        float2(-dmin * float((pair >> 4) & 0xFu), -dmin * float((pair >> 12) & 0xFu))};
  }
};

struct FmtIQ3XXS {
  RUMLX_QUANT_FORMAT(GGUF_FMT_IQ3XXS, QuantGrid, 0, 32, true);
  struct Payload { uint2 a; uint b; };
  typedef uint Chunk;
  typedef ushort Meta;
  static Payload load(device const uchar* p0, device const uchar* p1) {
    return {*((device const uint2*)p0), *((device const uint*)p1)};
  }
  static Meta loadMeta(device const uchar* m) { return *((device const ushort*)m); }
  static Chunk chunk(Payload w, ushort c) {
    return ((w.a.x >> (8u * c)) & 0xFFu) | (((w.a.y >> (8u * c)) & 0xFFu) << 8) |
           (quant_chunk_signs7(w.b, c) << 16) | ((w.b >> 28) << 26);
  }
  static uint2 grid(Chunk q) { return uint2(kIQ3XXSGrid[q & 0xFFu], kIQ3XXSGrid[(q >> 8) & 0xFFu]); }
  static uint signs(Chunk q) { return (q >> 16) & 0xFFu; }
  static QuantCoef coef(Meta mt, Chunk q) {
    return {float2(float(as_type<half>(mt)) * float(1u + 2u * ((q >> 26) & 0xFu)) * 0.25f)};
  }
};

struct FmtIQ2XXS {
  RUMLX_QUANT_FORMAT(GGUF_FMT_IQ2XXS, QuantGrid, 0, 32, true);
  struct Payload { uint2 a; };
  typedef uint Chunk;
  typedef ushort Meta;
  static Payload load(device const uchar* p0, device const uchar*) { return {*((device const uint2*)p0)}; }
  static Meta loadMeta(device const uchar* m) { return *((device const ushort*)m); }
  static Chunk chunk(Payload w, ushort c) {
    const uint l = 8u * (c >> 1);
    return ((w.a.x >> l) & 0xFFu) | (((w.a.x >> (l + 16u)) & 0xFFu) << 8) |
           (quant_chunk_signs7(w.a.y, c) << 16) | (uint(c & 1u) << 24) | (w.a.y & 0xF0000000u);
  }
  static uint2 grid(Chunk q) {
    return quant_grid8(kIQ2XXSGrid[q & 0xFFu], kIQ2XXSGrid[(q >> 8) & 0xFFu], (q >> 24) & 1u);
  }
  static uint signs(Chunk q) { return (q >> 16) & 0xFFu; }
  static QuantCoef coef(Meta mt, Chunk q) { return quant_iq2_coef(mt, (q >> 28) * 0x11u); }
};

struct FmtIQ2XS {
  RUMLX_QUANT_FORMAT(GGUF_FMT_IQ2XS, QuantGrid, 0, 16, true);
  struct Payload { uint2 a; uchar b; };
  typedef uint2 Chunk;
  typedef ushort Meta;
  static Payload load(device const uchar* p0, device const uchar* p1) {
    return {*((device const uint2*)p0), *p1};
  }
  static Meta loadMeta(device const uchar* m) { return *((device const ushort*)m); }
  static Chunk chunk(Payload w, ushort c) {
    const uint l = 16u * (c >> 1), h = 4u * (c & 1u);
    const uint e0 = (w.a.x >> l) & 0xFFFFu, e1 = (w.a.y >> l) & 0xFFFFu;
    const uint signs = ((quant_signs7(e0 >> 9) >> h) & 0xFu) |
                       (((quant_signs7(e1 >> 9) >> h) & 0xFu) << 4);
    return uint2((e0 & 511u) | ((e1 & 511u) << 16), signs | (uint(w.b) << 8) | (uint(c & 1u) << 16));
  }
  static uint2 grid(Chunk q) {
    return quant_grid8(kIQ2XSGrid[q.x & 0xFFFFu], kIQ2XSGrid[q.x >> 16], (q.y >> 16) & 1u);
  }
  static uint signs(Chunk q) { return q.y & 0xFFu; }
  static QuantCoef coef(Meta mt, Chunk q) { return quant_iq2_coef(mt, q.y >> 8); }
};

struct FmtIQ2S {
  RUMLX_QUANT_FORMAT(GGUF_FMT_IQ2S, QuantGrid, 0, 16, true);
  struct Payload { uint2 a; ushort b; };
  typedef uint2 Chunk;
  typedef ushort Meta;
  static Payload load(device const uchar* p0, device const uchar* p1) {
    return {*((device const uint2*)p0), *((device const ushort*)p1)};
  }
  static Meta loadMeta(device const uchar* m) { return *((device const ushort*)m); }
  static Chunk chunk(Payload w, ushort c) {
    const uint l = c >> 1, h = 4u * (c & 1u), qh = w.b;
    const uint i0 = ((w.a.x >> (8u * l)) & 0xFFu) | (((qh >> (2u * l)) & 3u) << 8);
    const uint i1 = ((w.a.x >> (8u * l + 16u)) & 0xFFu) | (((qh >> (2u * l + 4u)) & 3u) << 8);
    const uint signs = ((w.a.y >> (8u * l + h)) & 0xFu) |
                       (((w.a.y >> (8u * l + 16u + h)) & 0xFu) << 4);
    return uint2(i0 | (i1 << 16), signs | ((qh >> 8) << 8) | (uint(c & 1u) << 16));
  }
  static uint2 grid(Chunk q) {
    return quant_grid8(kIQ2SGrid[q.x & 0xFFFFu], kIQ2SGrid[q.x >> 16], (q.y >> 16) & 1u);
  }
  static uint signs(Chunk q) { return q.y & 0xFFu; }
  static QuantCoef coef(Meta mt, Chunk q) { return quant_iq2_coef(mt, q.y >> 8); }
};

struct FmtIQ1S {
  RUMLX_QUANT_FORMAT(GGUF_FMT_IQ1S, QuantLinear, 9, 32, true);
  struct Payload { uint a; ushort b; };
  typedef uint Chunk;
  typedef ushort Meta;
  static Payload load(device const uchar* p0, device const uchar* p1) {
    return {*((device const uint*)p0), *((device const ushort*)p1)};
  }
  static Meta loadMeta(device const uchar* m) { return *((device const ushort*)m); }
  static Chunk chunk(Payload w, ushort c) {
    const uint l = c >> 1, qh = w.b;
    const uint i0 = ((w.a >> (8u * l)) & 0xFFu) | (((qh >> (3u * l)) & 7u) << 8);
    const uint i1 = ((w.a >> (8u * l + 16u)) & 0xFFu) | (((qh >> (3u * l + 6u)) & 7u) << 8);
    return i0 | (i1 << 11) | (uint(c & 1u) << 22) | ((((qh >> 15) & 1u) * 3u) << 23) |
           (((qh >> 12) & 7u) << 25);
  }
  static uint4 codes(Chunk q) { return quant_iq1_codes(q); }
  static QuantCoef coef(Meta mt, Chunk q) {
    return {float2(float(as_type<half>(mt)) * float(2u * ((q >> 25) & 7u) + 1u) * 0.125f)};
  }
};

struct FmtIQ1M {
  RUMLX_QUANT_FORMAT(GGUF_FMT_IQ1M, QuantLinear, 9, 16, false);
  struct Payload { uint a; ushort b; };
  typedef uint Chunk;
  typedef uint2 Meta;
  static Payload load(device const uchar* p0, device const uchar* p1) {
    return {*((device const uint*)p0), *((device const ushort*)p1)};
  }
  static Meta loadMeta(device const uchar* m) { return *((device const uint2*)m); }
  static Chunk chunk(Payload w, ushort c) {
    const uint l = c >> 1, qh = w.b;
    const uint i0 = ((w.a >> (8u * l)) & 0xFFu) | (((qh >> (4u * l)) & 7u) << 8);
    const uint i1 = ((w.a >> (8u * l + 16u)) & 0xFFu) | (((qh >> (4u * l + 8u)) & 7u) << 8);
    return i0 | (i1 << 11) | (uint(c & 1u) << 22) | (((qh >> (4u * l + 3u)) & 1u) << 23) |
           (((qh >> (4u * l + 11u)) & 1u) << 24);
  }
  static uint4 codes(Chunk q) { return quant_iq1_codes(q); }
  static QuantCoef coef(Meta mt, ushort j) {
    const uint d = ((mt.x >> 12) & 0xFu) | ((mt.x >> 24) & 0xF0u) |
                   ((mt.y >> 4) & 0xF00u) | ((mt.y >> 16) & 0xF000u);
    const uint scales = (j < 4u ? mt.x : mt.y) >> (16u * ((j >> 1) & 1u) + 6u * (j & 1u));
    const float s = float(as_type<half>(ushort(d)));
    return {float2(
        s * float(2u * (scales & 7u) + 1u) * 0.125f,
        s * float(2u * ((scales >> 3) & 7u) + 1u) * 0.125f)};
  }
};

struct FmtQ40 {
  RUMLX_QUANT_FORMAT(GGUF_FMT_Q40, QuantLinear, 8, 32, false);
  struct Payload { uint4 a; };
  typedef uint Chunk;
  typedef ushort Meta;
  static Payload load(device const uchar* p0, device const uchar*) { return {*((device const uint4*)p0)}; }
  static Meta loadMeta(device const uchar* m) { return *((device const ushort*)m); }
  static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
  static uint4 codes(Chunk q) { return quant_nibble_pairs(q); }
  static QuantCoef coef(Meta mt, ushort) { return {float2(float(as_type<half>(mt)))}; }
};

struct FmtQ41 {
  RUMLX_QUANT_FORMAT(GGUF_FMT_Q41, QuantLinear, 0, 32, false);
  struct Payload { uint4 a; };
  typedef uint Chunk;
  typedef uint Meta;
  static Payload load(device const uchar* p0, device const uchar*) { return {*((device const uint4*)p0)}; }
  static Meta loadMeta(device const uchar* m) { return *((device const uint*)m); }
  static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
  static uint4 codes(Chunk q) { return quant_nibble_pairs(q); }
  static QuantCoef coef(Meta mt, ushort) {
    return {
        float2(float(as_type<half>(ushort(mt & 0xFFFFu)))),
        float2(float(as_type<half>(ushort(mt >> 16))))};
  }
};

template <uint F, class Scales>
struct FmtQ5 {
  RUMLX_QUANT_FORMAT(F, QuantLinear, 2 * Scales::Zero, 32, false);
  typedef FmtQ5K::Payload Payload;
  typedef FmtQ5K::Chunk Chunk;
  typedef typename Scales::Meta Meta;
  static Payload load(device const uchar* p0, device const uchar* p1) { return FmtQ5K::load(p0, p1); }
  static Meta loadMeta(device const uchar* m) { return Scales::loadMeta(m); }
  static Chunk chunk(Payload w, ushort c) { return FmtQ5K::chunk(w, c); }
  static uint4 codes(Chunk q) { return FmtQ5K::codes(q); }
  static QuantCoef coef(Meta mt, ushort j) { return Scales::coef(mt, j); }
};
typedef FmtQ5<GGUF_FMT_Q50, FmtQ40> FmtQ50;
typedef FmtQ5<GGUF_FMT_Q51, FmtQ41> FmtQ51;

struct FmtMXFP4 {
  RUMLX_QUANT_FORMAT(GGUF_FMT_MXFP4, QuantCodebook, 0, 32, false);
  struct Payload { uint4 a; };
  typedef uint Chunk;
  typedef uchar Meta;
  typedef float Scale;
  static half value(uint i) { return half(kFP4Values[i]); }
  static Payload load(device const uchar* p0, device const uchar*) { return {*((device const uint4*)p0)}; }
  static Meta loadMeta(device const uchar* m) { return *m; }
  static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
  static uint indices(Chunk q) { return q; }
  static QuantCoef coef(Meta e, ushort) {
    return {float2(as_type<float>(e < 2u ? (0x00200000u << e) : (uint(e - 1u) << 23)))};
  }
};

struct FmtNVFP4 {
  RUMLX_QUANT_FORMAT(GGUF_FMT_NVFP4, QuantCodebook, 0, 16, false);
  struct Payload { uint4 a; };
  typedef uint Chunk;
  struct Meta { packed_uint4 sc; float g; };
  typedef float Scale;
  static half value(uint i) { return half(kFP4Values[i]); }
  static Payload load(device const uchar* p0, device const uchar*) { return {*((device const uint4*)p0)}; }
  static Meta loadMeta(device const uchar* m) {
    Meta r;
    r.sc = *((device const packed_uint4*)m);
    r.g = *((device const float*)(m + 16));
    return r;
  }
  static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
  static uint indices(Chunk q) { return q; }
  static QuantCoef coef(Meta mt, ushort j) {
    const uint pair = quant_scale_pair(mt.sc, j);
    return {float2(quant_e4m3_pair(quant_byte_pairs(pair).x)) * (128.0f * mt.g)};
  }
};

struct FmtNVFP464 {
  RUMLX_QUANT_FORMAT(GGUF_FMT_NVFP464, QuantCodebook, 0, 16, false);
  struct Payload { uint4 a; };
  typedef uint Chunk;
  struct Meta { uint sc; float g; };
  typedef float Scale;
  static half value(uint i) { return half(kFP4Values[i]); }
  static Payload load(device const uchar* p0, device const uchar*) { return {*((device const uint4*)p0)}; }
  static Meta loadMeta(device const uchar* m) {
    Meta r;
    r.sc = *((device const uint*)m);
    r.g = *((device const float*)(m + 4));
    return r;
  }
  static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
  static uint indices(Chunk q) { return q; }
  static QuantCoef coef(Meta mt, ushort j) {
    const uint pair = mt.sc >> (16u * (j & 1u));
    return {float2(quant_e4m3_pair(quant_byte_pairs(pair).x)) * (128.0f * mt.g)};
  }
};

template <uint F>
struct FmtFloat8 {
  RUMLX_QUANT_FORMAT(F, QuantFloat8, 0, 32 * MetaGroups, false);
  struct Payload { uint4 a; uint4 b; };
  typedef uint2 Chunk;
  typedef float Meta;
  static Payload load(device const uchar* p0, device const uchar*) {
    return {*((device const uint4*)p0), *((device const uint4*)(p0 + 16))};
  }
  static Meta loadMeta(device const uchar* m) { return *((device const float*)m); }
  static Chunk chunk(Payload w, ushort c) {
    const uint4 h = c < 2u ? w.a : w.b;
    return (c & 1u) ? h.zw : h.xy;
  }
  static uint2 values(Chunk q) { return q; }
  static QuantCoef coef(Meta g, ushort) { return {float2(256.0f * g)}; }
};
typedef FmtFloat8<GGUF_FMT_FP8> FmtFP8;
typedef FmtFloat8<GGUF_FMT_FP8128> FmtFP8128;

struct FmtMXFP8 {
  RUMLX_QUANT_FORMAT(GGUF_FMT_MXFP8, QuantFloat8, 0, 32, false);
  typedef FmtFP8::Payload Payload;
  typedef FmtFP8::Chunk Chunk;
  typedef uchar Meta;
  static Payload load(device const uchar* p0, device const uchar* p1) { return FmtFP8::load(p0, p1); }
  static Meta loadMeta(device const uchar* m) { return *m; }
  static Chunk chunk(Payload w, ushort c) { return FmtFP8::chunk(w, c); }
  static uint2 values(Chunk q) { return q; }
  static QuantCoef coef(Meta e, ushort) { return {float2(quant_mxfp8_scale(e))}; }
};

template <uint F, class V>
struct FmtFloat16 {
  RUMLX_QUANT_FORMAT(F, QuantFloat16, 0, 32 * MetaGroups, false);
  typedef V Value;
  struct Payload { uint4 a, b, c, d; };
  typedef uint4 Chunk;
  typedef float Meta;
  static Payload load(device const uchar* p0, device const uchar*) {
    device const uint4* w = (device const uint4*)p0;
    return {w[0], w[1], w[2], w[3]};
  }
  static Meta loadMeta(device const uchar* m) { return *((device const float*)m); }
  static Chunk chunk(Payload w, ushort c) { return c < 2u ? (c ? w.b : w.a) : (c == 2u ? w.c : w.d); }
  static uint4 values(Chunk q) { return q; }
  static QuantCoef coef(Meta g, ushort) { return {float2(g)}; }
};
typedef FmtFloat16<GGUF_FMT_BF16, bfloat> FmtBF16;
typedef FmtFloat16<GGUF_FMT_F16, half> FmtF16;
typedef FmtFloat16<GGUF_FMT_BF1664, bfloat> FmtBF1664;
typedef FmtFloat16<GGUF_FMT_F1664, half> FmtF1664;

template <uint F>
struct FmtTwoBit {
  RUMLX_QUANT_FORMAT(F, QuantLinear, 1, 32 * MetaGroups, false);
  struct Payload { uint2 a; };
  typedef uint Chunk;
  typedef ushort Meta;
  static Payload load(device const uchar* p0, device const uchar*) { return {*((device const uint2*)p0)}; }
  static Meta loadMeta(device const uchar* m) { return *((device const ushort*)m); }
  static Chunk chunk(Payload w, ushort c) { return quant_spread2(w.a[c >> 1] >> (16u * (c & 1u))); }
  static uint4 codes(Chunk q) { return (uint4(q) >> uint4(0, 4, 8, 12)) & 0x00030003u; }
  static QuantCoef coef(Meta mt, ushort) { return {float2(float(as_type<half>(mt)))}; }
};
typedef FmtTwoBit<GGUF_FMT_PQ20> FmtPQ20;
typedef FmtTwoBit<GGUF_FMT_Q20> FmtQ20;

template <uint Bits> struct AffinePlanes;
template <> struct AffinePlanes<2> { typedef FmtQ2K F; };
template <> struct AffinePlanes<3> { typedef FmtQ3K F; };
template <> struct AffinePlanes<4> { typedef FmtQ4K F; };
template <> struct AffinePlanes<5> { typedef FmtQ5K F; };
template <> struct AffinePlanes<6> { typedef FmtQ6K F; };
template <> struct AffinePlanes<8> { typedef FmtQ80 F; };

template <uint Bits, uint Groups>
struct FmtAffine {
  typedef typename AffinePlanes<Bits>::F Planes;
  RUMLX_QUANT_FORMAT(quant_affine_format_of(Bits, 32u * Groups), QuantLinear, 0, 32 * MetaGroups, false);
  typedef typename Planes::Payload Payload;
  typedef typename Planes::Chunk Chunk;
  typedef uint Meta;
  static Payload load(device const uchar* p0, device const uchar* p1) { return Planes::load(p0, p1); }
  static Meta loadMeta(device const uchar* m) { return *((device const uint*)m); }
  static Chunk chunk(Payload w, ushort c) { return Planes::chunk(w, c); }
  static uint4 codes(Chunk q) {
    if constexpr (Bits == 8u) {
      return uint4(quant_byte_pairs(q.x), quant_byte_pairs(q.y));
    } else {
      return Planes::codes(q);
    }
  }
  static QuantCoef coef(Meta mt, ushort) {
    return {
        float2(float(as_type<bfloat>(ushort(mt & 0xFFFFu)))),
        float2(float(as_type<bfloat>(ushort(mt >> 16))))};
  }
};

template <uint Bits, uint Groups>
struct FmtZeroPoint {
  typedef FmtAffine<Bits, Groups> Codes;
  RUMLX_QUANT_FORMAT(quant_zero_point_format_of(Bits, 32u * Groups), QuantLinear, 0, 32 * MetaGroups, false);
  typedef typename Codes::Payload Payload;
  typedef typename Codes::Chunk Chunk;
  typedef uint Meta;
  static Payload load(device const uchar* p0, device const uchar* p1) { return Codes::load(p0, p1); }
  static Meta loadMeta(device const uchar* m) { return *((device const uint*)m); }
  static Chunk chunk(Payload w, ushort c) { return Codes::chunk(w, c); }
  static uint4 codes(Chunk q) { return Codes::codes(q); }
  static QuantCoef coef(Meta mt, ushort) {
    const float s = as_type<float>(mt & ~QUANT_ZERO_POINT_BITS);
    return {float2(s), float2(-s * float(mt & QUANT_ZERO_POINT_BITS))};
  }
};

template <class F> struct QuantWideCodes { static constexpr constant bool value = false; };
template <uint Groups> struct QuantWideCodes<FmtAffine<8, Groups>> { static constexpr constant bool value = true; };
template <uint Groups> struct QuantWideCodes<FmtZeroPoint<8, Groups>> { static constexpr constant bool value = true; };

#define RUMLX_QUANT_AFFINE_GROUPS(B) \
  typedef FmtAffine<B, 1> FmtAF##B##G32; typedef FmtAffine<B, 2> FmtAF##B##G64; typedef FmtAffine<B, 4> FmtAF##B##G128;
RUMLX_QUANT_AFFINE_GROUPS(2)
RUMLX_QUANT_AFFINE_GROUPS(3)
RUMLX_QUANT_AFFINE_GROUPS(4)
RUMLX_QUANT_AFFINE_GROUPS(5)
RUMLX_QUANT_AFFINE_GROUPS(6)
RUMLX_QUANT_AFFINE_GROUPS(8)
#undef RUMLX_QUANT_AFFINE_GROUPS

#define RUMLX_QUANT_ZP_GROUPS(B) \
  typedef FmtZeroPoint<B, 1> FmtZP##B##G32; typedef FmtZeroPoint<B, 2> FmtZP##B##G64; typedef FmtZeroPoint<B, 4> FmtZP##B##G128;
RUMLX_QUANT_ZP_GROUPS(4)
RUMLX_QUANT_ZP_GROUPS(8)
#undef RUMLX_QUANT_ZP_GROUPS

#undef RUMLX_QUANT_FORMAT

#define RUMLX_QUANT_FORMATS(X)                                                                                    \
  X(FmtQ4K) X(FmtIQ4XS) X(FmtIQ4NL) X(FmtQ5K) X(FmtQ6K) X(FmtQ3K) X(FmtQ80) X(FmtIQ3S) X(FmtQ2K) X(FmtIQ3XXS)     \
  X(FmtIQ2XXS) X(FmtIQ2XS) X(FmtIQ2S) X(FmtIQ1S) X(FmtIQ1M) X(FmtQ40) X(FmtQ41) X(FmtMXFP4) X(FmtPQ20)            \
  X(FmtAF2G32) X(FmtAF2G64) X(FmtAF2G128) X(FmtAF3G32) X(FmtAF3G64) X(FmtAF3G128)                                 \
  X(FmtAF4G32) X(FmtAF4G64) X(FmtAF4G128) X(FmtAF5G32) X(FmtAF5G64) X(FmtAF5G128)                                 \
  X(FmtAF6G32) X(FmtAF6G64) X(FmtAF6G128) X(FmtAF8G32) X(FmtAF8G64) X(FmtAF8G128)                                 \
  X(FmtNVFP4) X(FmtFP8) X(FmtQ50) X(FmtQ51) X(FmtBF16) X(FmtF16) X(FmtQ20) X(FmtNVFP464) X(FmtMXFP8)              \
  X(FmtBF1664) X(FmtF1664) X(FmtFP8128)                                                                           \
  X(FmtZP4G32) X(FmtZP4G64) X(FmtZP4G128) X(FmtZP8G32) X(FmtZP8G64) X(FmtZP8G128)

#define RUMLX_QUANT_FORMAT_CASE(F) case F::Id: body(F()); break;
template <class Body>
inline void quant_format_switch(uint format, Body body) {
  switch (format) {
    default:
      RUMLX_QUANT_FORMATS(RUMLX_QUANT_FORMAT_CASE)
  }
}
#undef RUMLX_QUANT_FORMAT_CASE

// ============================================================================
// Group-of-32 Dequantizers (exact match with 3rd/splash/kernels/common/gguf_staged.h)
// ============================================================================

template <class F>
inline half2 staged_linear(uint pair, float s, float m) {
  const float2 code = float2(as_type<half2>(pair | 0x64006400u) - half2(half(1024 + F::Zero)));
  if constexpr (F::Zero) {
    return half2(code * s);
  } else {
    return half2(fma(code, float2(s), float2(m)));
  }
}

template <class F, bool WideDirect = false>
inline void dequant_chunk(
    typename F::Chunk q,
    QuantCoef k,
    threadgroup const half2* tl,
    thread half4& lo,
    thread half4& hi) {
  if constexpr (F::Kind == QuantLinear) {
    if constexpr (WideDirect && QuantWideCodes<F>::value) {
      lo = half4(fma(float4(as_type<uchar4>(q.x)), float4(k.s.x), float4(k.m.x)));
      hi = half4(fma(float4(as_type<uchar4>(q.y)), float4(k.s.y), float4(k.m.y)));
    } else {
      const uint4 p = F::codes(q);
      lo = half4(staged_linear<F>(p.x, k.s.x, k.m.x), staged_linear<F>(p.y, k.s.x, k.m.x));
      hi = half4(staged_linear<F>(p.z, k.s.y, k.m.y), staged_linear<F>(p.w, k.s.y, k.m.y));
    }
  } else if constexpr (F::Kind == QuantCodebook) {
    typedef typename F::Scale S;
    const uchar4 b = as_type<uchar4>(F::indices(q));
    lo = half4(half2(vec<S, 2>(tl[b.x]) * S(k.s.x)), half2(vec<S, 2>(tl[b.y]) * S(k.s.x)));
    hi = half4(half2(vec<S, 2>(tl[b.z]) * S(k.s.y)), half2(vec<S, 2>(tl[b.w]) * S(k.s.y)));
  } else if constexpr (F::Kind == QuantInt8) {
    typedef typename F::Scale S;
    const uint2 v = F::values(q);
    lo = half4(vec<S, 4>(as_type<char4>(v.x)) * S(k.s.x));
    hi = half4(vec<S, 4>(as_type<char4>(v.y)) * S(k.s.y));
  } else if constexpr (F::Kind == QuantFloat8) {
    const uint2 v = F::values(q);
    lo = half4(float4(quant_e4m3_word(v.x)) * k.s.x);
    hi = half4(float4(quant_e4m3_word(v.y)) * k.s.y);
  } else if constexpr (F::Kind == QuantFloat16) {
    typedef vec<typename F::Value, 2> V2;
    const uint4 v = F::values(q);
    lo = half4(float4(float2(as_type<V2>(v.x)), float2(as_type<V2>(v.y))) * k.s.x);
    hi = half4(float4(float2(as_type<V2>(v.z)), float2(as_type<V2>(v.w))) * k.s.y);
  } else {
    const uint2 g = F::grid(q);
    const uint s = F::signs(q);
    lo = half4(float4(as_type<uchar4>(g.x)) * k.s.x);
    hi = half4(float4(as_type<uchar4>(g.y)) * k.s.y);
    lo = select(lo, -lo, bool4(s & 1u, s & 2u, s & 4u, s & 8u));
    hi = select(hi, -hi, bool4(s & 16u, s & 32u, s & 64u, s & 128u));
  }
}

template <class F, bool WideDirect = false, class Sink>
inline void dequant32_chunks(
    typename F::Payload w,
    typename F::Meta meta,
    ushort j,
    threadgroup const half2* tl,
    Sink sink) {
  QuantCoef k;
  if constexpr (F::ScaleInChunk) {
    k = F::coef(meta, F::chunk(w, 0));
  } else {
    k = F::coef(meta, j);
  }
#pragma unroll
  for (ushort c = 0; c < 4; ++c) {
    half4 lo, hi;
    dequant_chunk<F, WideDirect>(F::chunk(w, c), k, tl, lo, hi);
    sink(c, lo, hi);
  }
}

template <class F, bool WideDirect = false>
inline void dequant32(
    typename F::Payload w,
    typename F::Meta meta,
    ushort j,
    threadgroup const half2* tl,
    threadgroup half* dst) {
  dequant32_chunks<F, WideDirect>(
      w,
      meta,
      j,
      tl,
      [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
        *((threadgroup half4*)(dst + 4 * c)) = lo;
        *((threadgroup half4*)(dst + 16 + 4 * c)) = hi;
      });
}

// Register-resident column dot product for 1..=Rows rows over K-groups [g_begin, g_end).
// Safe when g_begin >= g_end (zeroes sums cleanly without OOB loads).
template <class F, class ActT, ushort Rows, class RowAt>
inline void rumlx_column_dot_rows(
    RowAt row_at,
    uint rows,
    uint input_size,
    device const uchar* w0,
    device const uchar* w1,
    device const uchar* meta,
    uint column,
    uint g_begin,
    uint g_end,
    threadgroup const half2* tl,
    thread float (&sums)[Rows]) {
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    sums[r] = 0.0f;
  }
  if (g_begin >= g_end) {
    return;
  }
  const uint groups = input_size / 32u;
  const uint units = groups / F::MetaGroups;
  const uint plane_tile = column / QUANT_TILE_ROWS;
  const uint plane_row = column % QUANT_TILE_ROWS;
  device const uchar* tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device const uchar* tw1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device const uchar* tmeta =
      meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;

  typename F::Payload w = F::load(
      tw0 + ulong(g_begin) * QUANT_TILE_ROWS * F::P0,
      tw1 + ulong(g_begin) * QUANT_TILE_ROWS * F::P1);
  typename F::Meta m =
      F::loadMeta(tmeta + ulong(g_begin / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);

  for (uint g = g_begin; g < g_end; ++g) {
    half4 v[8];
    dequant32_chunks<F>(
        w,
        m,
        ushort(g % F::MetaGroups),
        tl,
        [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
          v[c] = lo;
          v[4 + c] = hi;
        });
    if (g + 1u < g_end) {
      w = F::load(
          tw0 + ulong(g + 1u) * QUANT_TILE_ROWS * F::P0,
          tw1 + ulong(g + 1u) * QUANT_TILE_ROWS * F::P1);
      if ((g + 1u) / F::MetaGroups != g / F::MetaGroups) {
        m = F::loadMeta(
            tmeta + ulong((g + 1u) / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
      }
    }
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= rows) {
        break;
      }
      device const ActT* xr = row_at(r) + ulong(g) * 32u;
      float sum = 0.0f;
#pragma unroll
      for (ushort i = 0; i < 8; ++i) {
        const float4 xv = float4(
            float(xr[4 * i + 0]),
            float(xr[4 * i + 1]),
            float(xr[4 * i + 2]),
            float(xr[4 * i + 3]));
        const float4 wv = float4(v[i]);
        sum = sum + wv.x * xv.x;
        sum = sum + wv.y * xv.y;
        sum = sum + wv.z * xv.z;
        sum = sum + wv.w * xv.w;
      }
      sums[r] += sum;
    }
  }
}

// Shared parameter structs for GGUF compute kernels.
struct RumlxGgufLinearParams {
  uint32_t rows;
  uint32_t input_size;
  uint32_t output_size;
  uint32_t _pad;
};

struct RumlxMoeGgufTileDesc {
  uint32_t first_row;
  uint32_t rows;
  uint32_t expert;
  uint32_t _pad;
};

struct RumlxMoeGgufScanParams {
  uint32_t m_sorted;
  uint32_t num_experts;
  uint32_t tile_m;
  uint32_t max_tiles;
};

struct RumlxMoeGgufParams {
  uint32_t m_sorted;
  uint32_t num_experts;
  uint32_t input_size;
  uint32_t output_size;
  uint64_t expert_stride_p0;
  uint64_t expert_stride_p1;
  uint64_t expert_stride_meta;
  uint32_t x_rows;
  uint32_t _pad;
};

struct RumlxGgufEmbedParams {
  uint32_t rows;
  uint32_t vocab_size;
  uint32_t embed_dim;
  uint32_t row_bytes;
};

#if defined(__clang__)
#pragma clang diagnostic pop
#endif
