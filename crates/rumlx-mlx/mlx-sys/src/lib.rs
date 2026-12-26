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

/// Embedded Metal 4.0 NAX runtime-JIT shader sources (singular `execution_simdgroup`
/// kernels compiled online via `newLibraryWithSource:`, never placed in offline `metal/nax/`).
pub const RUMLX_NAX_SKINNY_QMM_METAL_SRC: &str =
    include_str!("../metal/nax_jit_src/nax_skinny_qmm.metal");
pub const RUMLX_M5_GATHER_QMM_NAX_METAL_SRC: &str =
    include_str!("../metal/nax_jit_src/m5_gather_qmm_nax.metal");
pub const RUMLX_OQ_A8_NAX_METAL_SRC: &str =
    include_str!("../metal/nax_jit_src/oq_a8_nax.metal");
/// Embedded Metal 4.0 NAX runtime-JIT shader source for oQh v2 Trellis (`execution_simdgroups<4>`).
pub const RUMLX_TRELLIS_NAX_METAL_SRC: &str =
    include_str!("../metal/nax_jit_src/trellis_nax.metal");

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
}
