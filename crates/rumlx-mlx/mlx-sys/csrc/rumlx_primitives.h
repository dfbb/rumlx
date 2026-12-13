#ifndef RUMLX_PRIMITIVES_H
#define RUMLX_PRIMITIVES_H

#include <stdbool.h>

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
 * Smoke-test `RumlxMetalPrimitive`: computes elementwise `a + b` (float32) using
 * either `rumlx_mlx_nax.metallib` (`use_nax = true`) or `rumlx_mlx_base.metallib`
 * (`use_nax = false`). Supports entering `mlx_compile` (`CompiledFn`).
 *
 * Returns 0 on success, non-zero on error.
 */
int rumlx_prim_smoke_add(
    mlx_array* res,
    const mlx_array a,
    const mlx_array b,
    bool use_nax,
    const mlx_stream s);

#ifdef __cplusplus
}
#endif

#endif // RUMLX_PRIMITIVES_H
