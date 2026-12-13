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

unsafe extern "C" {
    /// Overrides MLX's default `mlx.metallib` search path.
    ///
    /// MUST be called before any other MLX API call (including device/stream queries).
    /// Returns `0` on success, non-zero on error.
    pub fn rumlx_mlx_set_metallib_path(path: *const c_char) -> c_int;

    /// Copies the currently configured MLX metallib override path into `buf`.
    /// Returns `0` on success, non-zero on error.
    pub fn rumlx_mlx_get_metallib_path(buf: *mut c_char, buf_len: usize) -> c_int;

    /// Returns `true` when MLX Metal 4 NAX acceleration is enabled and supported
    /// by the host GPU and macOS version.
    pub fn rumlx_mlx_is_nax_available() -> bool;
}
