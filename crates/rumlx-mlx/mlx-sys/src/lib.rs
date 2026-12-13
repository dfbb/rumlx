#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(dead_code)]
#![allow(clippy::all)]

use std::os::raw::{c_char, c_int};

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));

/// Embedded `mlx.metallib` built alongside `libmlx.a`.
///
/// Exported directly from `mlx-sys` because `cargo:rustc-env` variables are
/// package-local. `rumlx-mlx::init_embedded_mlx_runtime` extracts these bytes
/// atomically by SHA-256 and injects the path via [`rumlx_mlx_set_metallib_path`].
pub const MLX_METALLIB_BYTES: &[u8] = include_bytes!(env!("RUMLX_MLX_METALLIB_PATH"));

/// Embedded baseline Metal 3.2 custom MLX shader library (`rumlx_mlx_base.metallib`),
/// compiled with `-std=metal3.2 -mmacosx-version-min=15.0` (M1–M6 compatible).
pub const RUMLX_MLX_BASE_METALLIB_BYTES: &[u8] =
    include_bytes!(env!("RUMLX_MLX_BASE_METALLIB_PATH"));

/// Embedded Metal 4.0 NAX custom MLX shader library (`rumlx_mlx_nax.metallib`),
/// compiled with `-std=metal4.0 -mmacosx-version-min=26.2` (loaded only on M5/M6 macOS 26.2+).
pub const RUMLX_MLX_NAX_METALLIB_BYTES: &[u8] =
    include_bytes!(env!("RUMLX_MLX_NAX_METALLIB_PATH"));

unsafe extern "C" {
    /// Overrides MLX's default `mlx.metallib` search path.
    ///
    /// MUST be called before any other MLX API call (including device/stream queries).
    /// Returns `0` on success, non-zero on error.
    pub fn rumlx_mlx_set_metallib_path(path: *const c_char) -> c_int;

    /// Copies the currently configured MLX metallib override path into `buf`.
    /// Returns `0` on success, non-zero on error.
    pub fn rumlx_mlx_get_metallib_path(buf: *mut c_char, buf_len: usize) -> c_int;

    /// Returns `true` when MLX's native `mlx::core::metal::is_nax_available()`
    /// reports NAX acceleration is enabled and supported.
    pub fn mlx_metal_is_nax_available() -> bool;

    /// Backwards-compatible alias for [`mlx_metal_is_nax_available`].
    pub fn rumlx_mlx_is_nax_available() -> bool;

    /// Independent host Metal 4 NAX probe (`macOS >= 26.2` + `GPUFamilyMetal4` +
    /// `GPUFamilyApple10`), decoupled from MLX compile-time macros.
    pub fn rumlx_host_has_metal4_nax() -> bool;

    /// Registers the cache directories containing extracted `rumlx_mlx_base.metallib`
    /// and `rumlx_mlx_nax.metallib` for `RumlxMetalPrimitive` lookups.
    pub fn rumlx_primitives_set_metallib_dirs(
        base_dir: *const c_char,
        nax_dir: *const c_char,
    ) -> c_int;

    /// Preloads `"rumlx_mlx_base"` or `"rumlx_mlx_nax"` into MLX's Metal device library cache.
    pub fn rumlx_primitives_preload_library(lib_name: *const c_char) -> c_int;

    /// Smoke-test `RumlxMetalPrimitive` computing `a + b` (float32).
    pub fn rumlx_prim_smoke_add(
        res: *mut mlx_array,
        a: mlx_array,
        b: mlx_array,
        use_nax: bool,
        s: mlx_stream,
    ) -> c_int;
}
