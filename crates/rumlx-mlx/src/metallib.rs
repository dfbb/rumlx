use std::ffi::{CStr, CString};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use sha2::{Digest, Sha256};
use tracing::{debug, info};

use crate::array::{set_cache_limit, set_memory_limit};
use crate::error::{MlxError, check_status, clear_last_error, ensure_error_handler_installed};

static INITIALIZED_METALLIB_PATH: OnceLock<PathBuf> = OnceLock::new();

/// Computes the lowercase hex SHA-256 digest of the embedded `mlx.metallib` bytes.
pub fn embedded_metallib_sha256() -> String {
    let mut hasher = Sha256::new();
    hasher.update(mlx_sys::MLX_METALLIB_BYTES);
    hex::encode(hasher.finalize())
}

/// Returns the default cache root `~/Library/Caches/rumlx/metallib`.
pub fn default_metallib_cache_dir() -> PathBuf {
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return PathBuf::from(home)
            .join("Library")
            .join("Caches")
            .join("rumlx")
            .join("metallib");
    }
    std::env::temp_dir().join("rumlx").join("metallib")
}

/// Atomically extracts the embedded `mlx.metallib` into
/// `<cache_root>/<sha256>/mlx.metallib` if missing or size-mismatched.
pub fn extract_embedded_metallib_to(cache_root: &Path) -> Result<PathBuf, MlxError> {
    let bytes = mlx_sys::MLX_METALLIB_BYTES;
    if bytes.is_empty() {
        return Err(MlxError::Metallib(
            "embedded MLX_METALLIB_BYTES is empty".into(),
        ));
    }

    let sha256 = embedded_metallib_sha256();
    let dir = cache_root.join(&sha256);
    let target = dir.join("mlx.metallib");

    // Fast path: already extracted with matching byte length.
    if let Ok(meta) = fs::metadata(&target)
        && meta.is_file()
        && meta.len() == bytes.len() as u64
    {
        return Ok(target);
    }

    fs::create_dir_all(&dir)?;

    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = dir.join(format!(".mlx.metallib.tmp.{pid}.{nanos}"));

    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }

    match fs::rename(&tmp, &target) {
        Ok(()) => Ok(target),
        Err(rename_err) => {
            let _ = fs::remove_file(&tmp);
            // Another worker process may have won the race and atomically placed the file.
            if let Ok(meta) = fs::metadata(&target)
                && meta.is_file()
                && meta.len() == bytes.len() as u64
            {
                Ok(target)
            } else {
                Err(MlxError::Metallib(format!(
                    "atomic rename to {} failed: {rename_err}",
                    target.display()
                )))
            }
        }
    }
}

/// Initializes the embedded MLX runtime for a standalone single-binary process.
///
/// 1. Atomically extracts `mlx_sys::MLX_METALLIB_BYTES` by SHA-256 to
///    `~/Library/Caches/rumlx/metallib/<sha256>/mlx.metallib`.
/// 2. Installs the non-aborting MLX C error handler.
/// 3. Calls `rumlx_mlx_set_metallib_path` BEFORE any MLX device/stream/tensor API.
/// 4. Optionally applies advisory `mlx_set_memory_limit` and `mlx_set_cache_limit`.
///
/// Safe to call multiple times (metallib extraction + path injection runs once,
/// while optional memory/cache limits are applied on every call).
pub fn init_embedded_mlx_runtime(
    memory_cap_bytes: Option<u64>,
    cache_cap_bytes: Option<u64>,
) -> Result<PathBuf, MlxError> {
    ensure_error_handler_installed();

    let path = if let Some(existing) = INITIALIZED_METALLIB_PATH.get() {
        existing.clone()
    } else {
        let cache_root = default_metallib_cache_dir();
        let extracted = extract_embedded_metallib_to(&cache_root)?;
        let c_path = CString::new(extracted.to_string_lossy().as_bytes()).map_err(|e| {
            MlxError::Metallib(format!(
                "metallib path {} contains interior NUL: {e}",
                extracted.display()
            ))
        })?;

        clear_last_error();
        // SAFETY: `c_path` is a valid NUL-terminated UTF-8 filesystem path.
        let rc = unsafe { mlx_sys::rumlx_mlx_set_metallib_path(c_path.as_ptr()) };
        check_status(rc, "rumlx_mlx_set_metallib_path")?;

        info!(
            metallib = %extracted.display(),
            bytes = mlx_sys::MLX_METALLIB_BYTES.len(),
            "Initialized embedded MLX metallib runtime"
        );
        let _ = INITIALIZED_METALLIB_PATH.set(extracted.clone());
        extracted
    };

    if let Some(mem_cap) = memory_cap_bytes {
        let prev = set_memory_limit(mem_cap)?;
        debug!(memory_cap_bytes = mem_cap, prev_limit = prev, "Set MLX advisory memory limit");
    }
    if let Some(cache_cap) = cache_cap_bytes {
        let prev = set_cache_limit(cache_cap)?;
        debug!(cache_cap_bytes = cache_cap, prev_limit = prev, "Set MLX cache limit");
    }

    Ok(path)
}

/// Returns the override path currently registered with MLX's Metal backend.
pub fn current_metallib_path() -> Result<String, MlxError> {
    let mut buf = vec![0u8; 4096];
    // SAFETY: `buf` is valid writable memory of length 4096.
    let rc = unsafe { mlx_sys::rumlx_mlx_get_metallib_path(buf.as_mut_ptr().cast(), buf.len()) };
    check_status(rc, "rumlx_mlx_get_metallib_path")?;
    let cstr = unsafe { CStr::from_ptr(buf.as_ptr().cast()) };
    Ok(cstr.to_string_lossy().into_owned())
}

/// Returns `true` when the Metal backend is available in MLX.
pub fn metal_is_available() -> bool {
    ensure_error_handler_installed();
    let mut avail = false;
    // SAFETY: `avail` is a valid mutable bool pointer.
    let rc = unsafe { mlx_sys::mlx_metal_is_available(&mut avail) };
    rc == 0 && avail
}

/// Returns `true` when MLX Metal 4 NAX acceleration is enabled and available on
/// this Apple Silicon GPU and macOS version.
pub fn is_nax_available() -> bool {
    // SAFETY: Pure C++ query returning bool.
    unsafe { mlx_sys::rumlx_mlx_is_nax_available() }
}
