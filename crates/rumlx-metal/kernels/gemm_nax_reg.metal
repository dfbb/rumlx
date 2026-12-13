// Metal 4 NAX Register-Fragment 128x128 W8A8 GEMM (`rumlx_nax::mma`).
// Compiled via `newLibraryWithSource:` with `MTLLanguageVersion4_0`, `MTLMathModeSafe`, and
// `RUMLX_FRAG_PAIRS = 0` (M5/M6 Consecutive) or `1` (M1-M4 macOS 26+ Pairs) so Apple's live
// device backend lowers `execution_simdgroup` cooperative tensors identically to the runtime probe.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include "nax.h"
#include "params.h"

using namespace metal;
using namespace mpp::tensor_ops;

#ifndef RUMLX_FRAG_PAIRS
#define RUMLX_FRAG_PAIRS 0
#endif

constant constexpr bool REG_PAIRS = (RUMLX_FRAG_PAIRS != 0);
constant constexpr int REG_EPI_PLAIN = 0;
constant constexpr int REG_EPI_BIAS = 1;
constant constexpr int REG_EPI_GATE_RES = 2;
constant constexpr int REG_EPI_GENERAL = 3;

constant constexpr int REG_TILE = 128;
constant constexpr int REG_DEPTH = 256;
constant constexpr int REG_SG_ROWS = 64;
constant constexpr int REG_SG_COLS = 32;
constant constexpr int REG_FRAG_M = REG_SG_ROWS / 16; // 4
constant constexpr int REG_FRAG_N = REG_SG_COLS / 16; // 2

static inline int2 reg_morton_tile_origin(uint3 tgid, uint3 tgs, int tm, int tn) {
    const uint code = tgid.y * tgs.x + tgid.x;
    const uint2 tile = rumlx_nax::morton_decode_compact(code, tgs.y, tgs.x);
    return int2(int(tile.y) * tn, int(tile.x) * tm);
}

template <typename OutT, int EPI_MODE>
static inline void reg_epilogue_store(float v,
                                      int m,
                                      int n,
                                      device OutT *out,
                                      device const float *bias,
                                      device const uchar *rtype,
                                      device const float *gate,
                                      constant RumlxGemmParams &p) {
    device OutT *dst = out + size_t(m) * size_t(p.c_stride) + size_t(n);
    if constexpr (EPI_MODE == REG_EPI_PLAIN) {
        *dst = OutT(v);
    } else if constexpr (EPI_MODE == REG_EPI_BIAS) {
        *dst = OutT(v + bias[n]);
    } else if constexpr (EPI_MODE == REG_EPI_GATE_RES) {
        if (p.has_bias) {
            v += bias[n];
        }
        if (p.has_gate) {
            const uint rt = uint(rtype[m]);
            v *= gate[size_t(rt) * size_t(p.g_stride) + size_t(n)];
        }
        *dst = OutT(float(*dst) + v);
    } else {
        if (p.has_bias) {
            v += bias[n];
        }
        if (p.has_residual) {
            if (p.has_gate) {
                const uint rt = uint(rtype[m]);
                v *= gate[size_t(rt) * size_t(p.g_stride) + size_t(n)];
            }
            *dst = OutT(float(*dst) + v);
        } else {
            *dst = OutT(v);
        }
    }
}

template <bool PAIRS, bool CHECK>
static inline void reg_int8_k_range(thread rumlx_nax::frag<int> (&acc)[REG_FRAG_M][REG_FRAG_N],
                                    device const int8_t *a,
                                    device const int8_t *w,
                                    int a_stride,
                                    int w_stride,
                                    int rows,
                                    int cols,
                                    int k_begin,
                                    int k_end,
                                    int K_total,
                                    short2 sc) {
    for (int k = k_begin; k < k_end; k += 16) {
        rumlx_nax::frag<int8_t> lf[REG_FRAG_M];
        rumlx_nax::frag<int8_t> rf[REG_FRAG_N];
#pragma clang loop unroll(full)
        for (short m = 0; m < REG_FRAG_M; ++m) {
            lf[m] = rumlx_nax::load_block<PAIRS, CHECK, false, int8_t>(
                a + size_t(m * 16) * size_t(a_stride) + size_t(k),
                a_stride, rows - m * 16, K_total - k, sc);
        }
#pragma clang loop unroll(full)
        for (short n = 0; n < REG_FRAG_N; ++n) {
            rf[n] = rumlx_nax::load_block<PAIRS, CHECK, true, int8_t>(
                w + size_t(n * 16) * size_t(w_stride) + size_t(k),
                w_stride, cols - n * 16, K_total - k, sc);
        }
#pragma clang loop unroll(full)
        for (short m = 0; m < REG_FRAG_M; ++m) {
            rumlx_nax::mma<int, int8_t, int8_t, false, true, PAIRS>(
                acc[m][0], acc[m][1], lf[m], rf[0], rf[1]);
        }
    }
}

template <bool PAIRS>
static inline void reg_int8_whole_depth(thread rumlx_nax::frag<int> (&acc)[REG_FRAG_M][REG_FRAG_N],
                                        device const int8_t *a,
                                        device const int8_t *w,
                                        int a_stride,
                                        int w_stride,
                                        short2 sc) {
#pragma clang loop unroll_count(4)
    for (int k = 0; k < REG_DEPTH; k += 16) {
        rumlx_nax::frag<int8_t> lf[REG_FRAG_M];
        rumlx_nax::frag<int8_t> rf[REG_FRAG_N];
#pragma clang loop unroll(full)
        for (short m = 0; m < REG_FRAG_M; ++m) {
            lf[m] = rumlx_nax::load_block<PAIRS, false, false, int8_t>(
                a + size_t(m * 16) * size_t(a_stride) + size_t(k),
                a_stride, 0, 0, sc);
        }
#pragma clang loop unroll(full)
        for (short n = 0; n < REG_FRAG_N; ++n) {
            rf[n] = rumlx_nax::load_block<PAIRS, false, true, int8_t>(
                w + size_t(n * 16) * size_t(w_stride) + size_t(k),
                w_stride, 0, 0, sc);
        }
#pragma clang loop unroll(full)
        for (short m = 0; m < REG_FRAG_M; ++m) {
            rumlx_nax::mma<int, int8_t, int8_t, false, true, PAIRS>(
                acc[m][0], acc[m][1], lf[m], rf[0], rf[1]);
        }
    }
}

// NAX matrix-unit FP32 LoRA accumulation: result += (lora_t * lora_b^T) * lora_scale.
template <bool PAIRS, bool CHECK>
static inline void reg_lora_accumulate(thread rumlx_nax::frag<float> (&res)[REG_FRAG_M][REG_FRAG_N],
                                       device const float *lora_t,
                                       device const float *lora_b,
                                       int rank,
                                       int lt_stride,
                                       int lb_stride,
                                       int row,
                                       int col,
                                       int rows,
                                       int cols,
                                       float lora_scale,
                                       short2 sc) {
    rumlx_nax::frag<float> low[REG_FRAG_M][REG_FRAG_N];
#pragma clang loop unroll(full)
    for (short m = 0; m < REG_FRAG_M; ++m) {
#pragma clang loop unroll(full)
        for (short n = 0; n < REG_FRAG_N; ++n) {
            low[m][n] = 0.0f;
        }
    }
    const device float *lt_base = lora_t + size_t(max(row, 0)) * size_t(lt_stride);
    const device float *lb_base = lora_b + size_t(max(col, 0)) * size_t(lb_stride);
    for (int k = 0; k < rank; k += 16) {
        rumlx_nax::frag<float> df[REG_FRAG_M];
        rumlx_nax::frag<float> uf[REG_FRAG_N];
#pragma clang loop unroll(full)
        for (short m = 0; m < REG_FRAG_M; ++m) {
            df[m] = rumlx_nax::load_block<PAIRS, CHECK, false, float>(
                lt_base + size_t(m * 16) * size_t(lt_stride) + size_t(k),
                lt_stride, rows - m * 16, rank - k, sc);
        }
#pragma clang loop unroll(full)
        for (short n = 0; n < REG_FRAG_N; ++n) {
            uf[n] = rumlx_nax::load_block<PAIRS, CHECK, true, float>(
                lb_base + size_t(n * 16) * size_t(lb_stride) + size_t(k),
                lb_stride, cols - n * 16, rank - k, sc);
        }
#pragma clang loop unroll(full)
        for (short m = 0; m < REG_FRAG_M; ++m) {
            rumlx_nax::mma<float, float, float, false, true, PAIRS>(
                low[m][0], low[m][1], df[m], uf[0], uf[1]);
        }
    }
#pragma clang loop unroll(full)
    for (short m = 0; m < REG_FRAG_M; ++m) {
#pragma clang loop unroll(full)
        for (short n = 0; n < REG_FRAG_N; ++n) {
#pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) {
                res[m][n][e] = fma(low[m][n][e], lora_scale, res[m][n][e]);
            }
        }
    }
}

template <typename OutT, bool PAIRS, int EPI_MODE>
static inline void gemm_w8a8_reg128x128_impl(device const int8_t *a,
                                             device const int8_t *w,
                                             device const float *sw,
                                             device const float *sa,
                                             device OutT *out,
                                             device const float *bias,
                                             device const uchar *rtype,
                                             device const float *gate,
                                             device const float *lora_t,
                                             device const float *lora_b,
                                             constant RumlxGemmParams &p,
                                             threadgroup float *local_sa,
                                             threadgroup float *local_sw,
                                             uint3 tgid,
                                             uint3 tgs,
                                             ushort tid,
                                             ushort sg) {
    const int2 origin = reg_morton_tile_origin(tgid, tgs, REG_TILE, REG_TILE);
    const int n0 = origin.x;
    const int m0 = origin.y;

    const bool inside = (p.M >= REG_SG_ROWS && p.N >= REG_SG_COLS && (p.K % REG_DEPTH) == 0);
    const int own_row = m0 + int(sg / 4u) * REG_SG_ROWS;
    const int own_col = n0 + int(sg % 4u) * REG_SG_COLS;
    const int row = inside ? min(own_row, p.M - REG_SG_ROWS) : own_row;
    const int col = inside ? min(own_col, p.N - REG_SG_COLS) : own_col;
    const int rows = p.M - row;
    const int cols = p.N - col;
    const short2 sc = rumlx_nax::coord<PAIRS>();

    if (tid < REG_TILE) {
        const int gm = m0 + int(tid);
        const int gn = n0 + int(tid);
        local_sa[tid] = (gm < p.M) ? sa[gm] : 0.0f;
        local_sw[tid] = (gn < p.N) ? sw[gn] : 0.0f;
    }

    rumlx_nax::frag<int> acc[REG_FRAG_M][REG_FRAG_N];
#pragma clang loop unroll(full)
    for (short m = 0; m < REG_FRAG_M; ++m) {
#pragma clang loop unroll(full)
        for (short n = 0; n < REG_FRAG_N; ++n) {
            acc[m][n] = 0;
        }
    }

    const bool whole = inside || (rows >= REG_SG_ROWS && cols >= REG_SG_COLS && (p.K % 16) == 0);
    const device int8_t *a_base = a + size_t(max(row, 0)) * size_t(p.a_stride);
    const device int8_t *w_base = w + size_t(max(col, 0)) * size_t(p.w_stride);

    for (int depth = 0; depth < p.K; depth += REG_DEPTH) {
        threadgroup_barrier(mem_flags::mem_none);
        if (inside) {
            reg_int8_whole_depth<PAIRS>(acc, a_base + depth, w_base + depth, p.a_stride, p.w_stride, sc);
        } else {
            const int end = min(depth + REG_DEPTH, p.K);
            if (whole) {
                reg_int8_k_range<PAIRS, false>(acc, a_base, w_base, p.a_stride, p.w_stride,
                                               rows, cols, depth, end, p.K, sc);
            } else {
                reg_int8_k_range<PAIRS, true>(acc, a_base, w_base, p.a_stride, p.w_stride,
                                              rows, cols, depth, end, p.K, sc);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    rumlx_nax::frag<float> res[REG_FRAG_M][REG_FRAG_N];
#pragma clang loop unroll(full)
    for (short m = 0; m < REG_FRAG_M; ++m) {
#pragma clang loop unroll(full)
        for (short n = 0; n < REG_FRAG_N; ++n) {
#pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int r = row + m * 16 + sc.y + i * 8;
                const float r_sc = (r >= m0 && r < m0 + REG_TILE)
                                       ? local_sa[r - m0]
                                       : ((r < p.M) ? sa[r] : 0.0f);
#pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const int c = col + n * 16 + sc.x + rumlx_nax::fragment_column<PAIRS>(j);
                    const float c_sc = (c >= n0 && c < n0 + REG_TILE)
                                           ? local_sw[c - n0]
                                           : ((c < p.N) ? sw[c] : 0.0f);
                    res[m][n][i * 4 + j] = float(acc[m][n][i * 4 + j]) * r_sc * c_sc;
                }
            }
        }
    }

    if constexpr (EPI_MODE == REG_EPI_GENERAL) {
        if (p.has_lora && p.lora_rank > 0) {
            if (whole && (p.lora_rank % 16) == 0) {
                reg_lora_accumulate<PAIRS, false>(res, lora_t, lora_b, p.lora_rank,
                                                  p.lora_t_stride, p.lora_b_stride,
                                                  row, col, rows, cols, p.lora_scale, sc);
            } else {
                reg_lora_accumulate<PAIRS, true>(res, lora_t, lora_b, p.lora_rank,
                                                 p.lora_t_stride, p.lora_b_stride,
                                                 row, col, rows, cols, p.lora_scale, sc);
            }
        }
    }

#pragma clang loop unroll(full)
    for (short m = 0; m < REG_FRAG_M; ++m) {
#pragma clang loop unroll(full)
        for (short n = 0; n < REG_FRAG_N; ++n) {
#pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int r = row + m * 16 + sc.y + i * 8;
#pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const int c = col + n * 16 + sc.x + rumlx_nax::fragment_column<PAIRS>(j);
                    if (r >= own_row && r < p.M && c >= own_col && c < p.N) {
                        reg_epilogue_store<OutT, EPI_MODE>(
                            res[m][n][i * 4 + j], r, c, out, bias, rtype, gate, p);
                    }
                }
            }
        }
    }
}

#define DEFINE_REG128_KERNEL(NAME, OUT_T, EPI)                                                     \
    [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                                  \
        device const int8_t *a [[buffer(0)]],                                                      \
        device const int8_t *w [[buffer(1)]],                                                      \
        device const float *sw [[buffer(2)]],                                                      \
        device const float *sa [[buffer(3)]],                                                      \
        device OUT_T *out [[buffer(4)]],                                                           \
        device const float *bias [[buffer(5)]],                                                    \
        device const uchar *rtype [[buffer(6)]],                                                   \
        device const float *gate [[buffer(7)]],                                                    \
        device const float *lora_t [[buffer(8)]],                                                  \
        device const float *lora_b [[buffer(9)]],                                                  \
        constant RumlxGemmParams &p [[buffer(10)]],                                                \
        uint3 tgid [[threadgroup_position_in_grid]],                                               \
        uint3 tgs [[threadgroups_per_grid]],                                                       \
        ushort tid [[thread_index_in_threadgroup]],                                                \
        ushort sg [[simdgroup_index_in_threadgroup]]) {                                            \
        threadgroup float local_sa[REG_TILE];                                                      \
        threadgroup float local_sw[REG_TILE];                                                      \
        gemm_w8a8_reg128x128_impl<OUT_T, REG_PAIRS, EPI>(                                          \
            a, w, sw, sa, out, bias, rtype, gate, lora_t, lora_b, p,                               \
            local_sa, local_sw, tgid, tgs, tid, sg);                                               \
    }

DEFINE_REG128_KERNEL(gemm_w8a8_nax_reg128x128_plain_f32,   float,  REG_EPI_PLAIN)
DEFINE_REG128_KERNEL(gemm_w8a8_nax_reg128x128_bias_f32,    float,  REG_EPI_BIAS)
DEFINE_REG128_KERNEL(gemm_w8a8_nax_reg128x128_gate_f32,    float,  REG_EPI_GATE_RES)
DEFINE_REG128_KERNEL(gemm_w8a8_nax_reg128x128_gen_f32,     float,  REG_EPI_GENERAL)

DEFINE_REG128_KERNEL(gemm_w8a8_nax_reg128x128_plain_bf16,  bfloat, REG_EPI_PLAIN)
DEFINE_REG128_KERNEL(gemm_w8a8_nax_reg128x128_bias_bf16,   bfloat, REG_EPI_BIAS)
DEFINE_REG128_KERNEL(gemm_w8a8_nax_reg128x128_gate_bf16,   bfloat, REG_EPI_GATE_RES)
DEFINE_REG128_KERNEL(gemm_w8a8_nax_reg128x128_gen_bf16,    bfloat, REG_EPI_GENERAL)

DEFINE_REG128_KERNEL(gemm_w8a8_nax_reg128x128_plain_f16,   half,   REG_EPI_PLAIN)
DEFINE_REG128_KERNEL(gemm_w8a8_nax_reg128x128_bias_f16,    half,   REG_EPI_BIAS)
DEFINE_REG128_KERNEL(gemm_w8a8_nax_reg128x128_gate_f16,    half,   REG_EPI_GATE_RES)
DEFINE_REG128_KERNEL(gemm_w8a8_nax_reg128x128_gen_f16,     half,   REG_EPI_GENERAL)
