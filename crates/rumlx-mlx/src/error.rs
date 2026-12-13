use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::Once;

use thiserror::Error;

/// Unified error type for all `rumlx-mlx` operations.
#[derive(Debug, Error)]
pub enum MlxError {
    #[error("MLX C API error: {0}")]
    CApi(String),

    #[error("invalid argument: {0}")]
    InvalidArg(String),

    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),

    #[error("dtype mismatch: expected {expected}, got {actual}")]
    DtypeMismatch { expected: String, actual: String },

    #[error("metallib initialization failed: {0}")]
    Metallib(String),

    #[error("safetensors load error: {0}")]
    Safetensors(String),

    #[error("GPU executor channel closed")]
    ExecutorClosed,

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("core error: {0}")]
    Core(#[from] rumlx_core::CoreError),
}

thread_local! {
    static LAST_MLX_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
}

static ERROR_HANDLER_INIT: Once = Once::new();

unsafe extern "C" fn rumlx_mlx_error_callback(msg: *const c_char, _data: *mut c_void) {
    let text = if msg.is_null() {
        "unknown MLX error (null message)".to_string()
    } else {
        // SAFETY: `mlx-c` passes a valid NUL-terminated C string.
        unsafe { CStr::from_ptr(msg) }
            .to_string_lossy()
            .into_owned()
    };
    LAST_MLX_ERROR.with(|slot| {
        *slot.borrow_mut() = Some(text);
    });
}

/// Installs a non-aborting error handler on `mlx-c` so C++ exceptions are
/// surfaced as [`MlxError::CApi`] instead of terminating the process.
///
/// Safe to call before `rumlx_mlx_set_metallib_path` because `mlx_set_error_handler`
/// only updates a static function pointer and does not touch Metal or MLX devices.
pub(crate) fn ensure_error_handler_installed() {
    ERROR_HANDLER_INIT.call_once(|| {
        // SAFETY: Valid function pointer and null user data/dtor.
        unsafe {
            mlx_sys::mlx_set_error_handler(
                Some(rumlx_mlx_error_callback),
                std::ptr::null_mut(),
                None,
            );
        }
    });
}

/// Clears any stale thread-local MLX error before invoking an FFI call.
#[inline]
pub(crate) fn clear_last_error() {
    LAST_MLX_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

/// Takes the last error message recorded by `rumlx_mlx_error_callback` on the
/// current thread, if any.
#[inline]
pub(crate) fn take_last_error() -> Option<String> {
    LAST_MLX_ERROR.with(|slot| slot.borrow_mut().take())
}

/// Converts a `mlx-c` status code (`0` = ok, non-zero = error) into [`Result`].
#[inline]
pub(crate) fn check_status(code: c_int, op: &str) -> Result<(), MlxError> {
    if code == 0 {
        Ok(())
    } else {
        let detail = take_last_error().unwrap_or_else(|| format!("status code {code}"));
        Err(MlxError::CApi(format!("{op}: {detail}")))
    }
}
