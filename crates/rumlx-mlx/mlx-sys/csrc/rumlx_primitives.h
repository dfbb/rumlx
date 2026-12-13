#ifndef RUMLX_PRIMITIVES_H
#define RUMLX_PRIMITIVES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "mlx/c/array.h"
#include "mlx/c/stream.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Registers the extracted cache directories containing `rumlx_mlx_base.metallib`
 * and `rumlx_mlx_nax.metallib`. Must be called before dispatching custom
 * `RumlxMetalPrimitive` operations.
 *
 * Returns 0 on success, non-zero on error.
 */
int rumlx_primitives_set_metallib_dirs(
    const char* base_dir,
    const char* nax_dir);

/**
 * Eagerly loads a registered metallib (`"rumlx_mlx_base"` or `"rumlx_mlx_nax"`)
 * into MLX's Metal device library cache via `d.get_library(name, cache_dir)`.
 *
 * Returns 0 on success, non-zero on error.
 */
int rumlx_primitives_preload_library(const char* lib_name);

/**
 * Registers the embedded Metal 4.0 NAX runtime-JIT shader sources
 * (`nax_skinny_qmm.metal`, `m5_gather_qmm_nax.metal`, `oq_a8_nax.metal`).
 * Only invoked when `has_metal4_nax()` is true.
 *
 * Returns 0 on success, non-zero on error.
 */
int rumlx_primitives_set_nax_jit_sources(
    const char* nax_skinny_src,
    size_t nax_skinny_len,
    const char* m5_gather_src,
    size_t m5_gather_len,
    const char* oq_a8_src,
    size_t oq_a8_len);

/**
 * Dynamically probes Metal 4 `mpp::tensor_ops` `FragmentLayout` on MLX's live
 * Metal GPU device (cached once per device).
 *
 * Returns:
 *   0 = Unknown / unavailable
 *   1 = Consecutive (Apple M5/M6 NAX native)
 *   2 = Pairs (M1–M4 macOS 26+)
 */
uint32_t rumlx_primitives_probe_nax_fragment_layout(void);

/**
 * Smoke-test `RumlxMetalPrimitive`: computes elementwise `a + b` (float32).
 */
int rumlx_prim_smoke_add(
    mlx_array* res,
    const mlx_array a,
    const mlx_array b,
    bool use_nax,
    const mlx_stream s);

/**
 * Metal 3.2 `msg` verify QMM (`N >= 16384`, `M in 2..=8`, 4/5/6/8-bit affine).
 */
int rumlx_prim_verify_msg(
    mlx_array* res,
    const mlx_array x,
    const mlx_array w,
    const mlx_array scales,
    const mlx_array biases,
    int group_size,
    int bits,
    const mlx_stream s);

/**
 * Metal 3.2 `sg8` register `128+q` verify QMM (`M in 1..=8`, 2..=6-bit affine).
 */
int rumlx_prim_verify_sg8(
    mlx_array* res,
    const mlx_array x,
    const mlx_array w,
    const mlx_array scales,
    const mlx_array biases,
    int group_size,
    int bits,
    const mlx_stream s);

/**
 * Metal 3.2 `vk_swiglu_sg8` fused gate+up+SwiGLU `128+q` single-launch MLP.
 */
int rumlx_prim_verify_swiglu_sg8(
    mlx_array* res,
    const mlx_array x,
    const mlx_array wg,
    const mlx_array sg,
    const mlx_array bg,
    const mlx_array wu,
    const mlx_array su,
    const mlx_array bu,
    int group_size,
    int bits,
    const mlx_stream s);

/**
 * Metal 3.2 `vk_group_sg8` 2/3/4-way grouped multi-projection single launch
 * supporting mixed bit widths in `{2, 3, 4, 5, 6}` with shared `group_size`.
 * `out_res[0..count]` must be valid `mlx_array` handles.
 */
int rumlx_prim_verify_group_sg8(
    mlx_array* out_res,
    int count,
    const mlx_array x,
    const mlx_array* ws,
    const mlx_array* ss,
    const mlx_array* bs,
    const int* bits_arr,
    int group_size,
    const mlx_stream s);

/**
 * Metal 3.2 `row_exact_qmv` single or 2/3/4-way grouped bit-exact M=1
 * MLX v0.32.5 `qmv_fast` / `qmv` arithmetic.
 * `out_res[0..count]` must be valid `mlx_array` handles.
 */
int rumlx_prim_row_exact_qmv(
    mlx_array* out_res,
    int count,
    const mlx_array x,
    const mlx_array* ws,
    const mlx_array* ss,
    const mlx_array* bs,
    int group_size,
    int bits,
    bool fast_layout,
    const mlx_stream s);

/**
 * Metal 3.2 Stage-A INT8 activation quantizer for `oq_a8_nax`:
 * produces `(qa [..., K] int8, sa [M] or [K/64, M] f32, ra [K/64, M] int16)`.
 */
int rumlx_prim_oq_a8_quantize(
    mlx_array* out_qa,
    mlx_array* out_sa,
    mlx_array* out_ra,
    const mlx_array x,
    int act_mode,
    bool v8_permute,
    const mlx_stream s);

/**
 * Metal 4.0 NAX runtime-JIT `nax_skinny_qmm` (`M in 9..=48`, 4/5/6/8-bit GS64).
 */
int rumlx_prim_nax_skinny_qmm(
    mlx_array* res,
    const mlx_array x,
    const mlx_array w,
    const mlx_array scales,
    const mlx_array biases,
    int bits,
    const mlx_stream s);

/**
 * Metal 4.0 NAX runtime-JIT `oq_a8_nax` INT8-activation GEMM (AF4/5/6/8G64).
 */
int rumlx_prim_oq_a8_nax_qmm(
    mlx_array* res,
    const mlx_array qa,
    const mlx_array sa,
    const mlx_array ra,
    const mlx_array w,
    const mlx_array scales,
    const mlx_array biases,
    int bits,
    int act_mode,
    const mlx_stream s);

/**
 * Metal 4.0 NAX runtime-JIT `m5_gather_qmm_nax` segmented single-expert MoE
 * gather QMM with optional fused SwiGLU epilogue (`epi = 1`) and zero-copy
 * `row_map` (`use_row_map = true`), binding 1-expert views to avoid MLX's
 * 50 MiB command buffer auto-flush.
 */
int rumlx_prim_m5_gather_qmm_nax(
    mlx_array* res,
    const mlx_array x,
    const mlx_array w_view,
    const mlx_array scales_view,
    const mlx_array biases_view,
    const mlx_array sorted_indices,
    const mlx_array row_map,
    int num_experts,
    int n_out,
    int k_in,
    int group_size,
    int bits,
    int epi,
    bool use_row_map,
    const mlx_stream s);

#ifdef __cplusplus
}
#endif

#endif // RUMLX_PRIMITIVES_H
