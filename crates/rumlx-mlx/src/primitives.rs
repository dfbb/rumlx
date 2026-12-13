//! Safe Rust bindings for custom C++ `RumlxMetalPrimitive` operations backed by
//! the embedded `rumlx_mlx_base.metallib` (Metal 3.2, M1–M6) and
//! `rumlx_mlx_nax.metallib` (Metal 4.0 NAX, M5/M6 macOS 26.2+).

use crate::array::{MlxArray, default_gpu_stream};
use crate::error::{MlxError, check_status, clear_last_error};
use crate::metallib::ensure_all_metallibs_loaded;
use crate::runtime::has_metal4_nax;

/// Smoke-test custom `RumlxMetalPrimitive`: computes elementwise `a + b` (F32)
/// automatically selecting `rumlx_mlx_nax.metallib` on M5/M6 (unless disabled
/// via `RUMLX_FORCE_DISABLE_NAX=1`) and `rumlx_mlx_base.metallib` otherwise.
///
/// Participates cleanly in MLX lazy graphs and `CompiledFn`.
pub fn smoke_add(a: &MlxArray, b: &MlxArray) -> Result<MlxArray, MlxError> {
    smoke_add_explicit(a, b, has_metal4_nax())
}

/// Smoke-test custom `RumlxMetalPrimitive` with explicit base vs NAX metallib selection.
///
/// Fails cleanly if `use_nax == true` when Metal 4 NAX is unavailable or disabled.
pub fn smoke_add_explicit(
    a: &MlxArray,
    b: &MlxArray,
    use_nax: bool,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    if use_nax && !has_metal4_nax() {
        return Err(MlxError::InvalidArg(
            "smoke_add_explicit(use_nax=true) requested while Metal 4 NAX is unavailable or disabled"
                .into(),
        ));
    }

    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    // SAFETY: `a`, `b`, and `default_gpu_stream()` are valid MLX C handles and
    // `res` is a valid out-pointer.
    let rc = unsafe {
        mlx_sys::rumlx_prim_smoke_add(&mut res, a.raw(), b.raw(), use_nax, default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "rumlx_prim_smoke_add") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}
