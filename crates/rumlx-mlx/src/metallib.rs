use std::ffi::{CStr, CString};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use sha2::{Digest, Sha256};
use tracing::{debug, info};

use crate::array::{set_cache_limit, set_memory_limit};
use crate::error::{MlxError, check_status, clear_last_error, ensure_error_handler_installed};

/// Embedded `mlx.metallib` built alongside `libmlx.a`.
pub const MLX_METALLIB_BYTES: &[u8] = mlx_sys::MLX_METALLIB_BYTES;

/// Embedded Metal 3.2 custom MLX shader library (`rumlx_mlx_base.metallib`, macOS 15.0+).
pub const RUMLX_MLX_BASE_METALLIB_BYTES: &[u8] = mlx_sys::RUMLX_MLX_BASE_METALLIB_BYTES;

/// Embedded Metal 4.0 NAX custom MLX shader library (`rumlx_mlx_nax.metallib`, macOS 26.2+).
pub const RUMLX_MLX_NAX_METALLIB_BYTES: &[u8] = mlx_sys::RUMLX_MLX_NAX_METALLIB_BYTES;

static INIT_MTX: Mutex<()> = Mutex::new(());
static INITIALIZED_METALLIB_PATH: OnceLock<PathBuf> = OnceLock::new();
static METALLIB_INVENTORY: OnceLock<MetallibInventory> = OnceLock::new();
static NAX_JIT_CONSECUTIVE: OnceLock<bool> = OnceLock::new();

/// Extracted on-disk metadata for a single embedded `.metallib` artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetallibArtifact {
    pub name: String,
    pub path: PathBuf,
    pub cache_dir: PathBuf,
    pub sha256: String,
    pub bytes: usize,
}

/// Complete inventory of all three embedded MLX-side `.metallib` libraries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetallibInventory {
    pub mlx: MetallibArtifact,
    pub rumlx_mlx_base: MetallibArtifact,
    pub rumlx_mlx_nax: MetallibArtifact,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Computes the lowercase hex SHA-256 digest of the embedded `mlx.metallib` bytes.
pub fn embedded_metallib_sha256() -> String {
    sha256_hex(MLX_METALLIB_BYTES)
}

/// Computes the lowercase hex SHA-256 digest of the embedded `rumlx_mlx_base.metallib` bytes.
pub fn embedded_mlx_base_metallib_sha256() -> String {
    sha256_hex(RUMLX_MLX_BASE_METALLIB_BYTES)
}

/// Computes the lowercase hex SHA-256 digest of the embedded `rumlx_mlx_nax.metallib` bytes.
pub fn embedded_mlx_nax_metallib_sha256() -> String {
    sha256_hex(RUMLX_MLX_NAX_METALLIB_BYTES)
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

/// Atomically extracts an embedded metallib byte slice into
/// `<cache_root>/<sha256>/<filename>` if missing or size-mismatched.
fn extract_named_metallib_to(
    cache_root: &Path,
    filename: &str,
    bytes: &[u8],
) -> Result<MetallibArtifact, MlxError> {
    if bytes.is_empty() {
        return Err(MlxError::Metallib(format!(
            "embedded {filename} bytes are empty"
        )));
    }

    let sha256 = sha256_hex(bytes);
    let dir = cache_root.join(&sha256);
    let target = dir.join(filename);

    // Fast path: already extracted with matching byte length.
    if let Ok(meta) = fs::metadata(&target)
        && meta.is_file()
        && meta.len() == bytes.len() as u64
    {
        return Ok(MetallibArtifact {
            name: filename.to_string(),
            path: target,
            cache_dir: dir,
            sha256,
            bytes: bytes.len(),
        });
    }

    fs::create_dir_all(&dir)?;

    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = dir.join(format!(".{filename}.tmp.{pid}.{nanos}"));

    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }

    match fs::rename(&tmp, &target) {
        Ok(()) => Ok(MetallibArtifact {
            name: filename.to_string(),
            path: target,
            cache_dir: dir,
            sha256,
            bytes: bytes.len(),
        }),
        Err(rename_err) => {
            let _ = fs::remove_file(&tmp);
            // Another worker process may have won the race and atomically placed the file.
            if let Ok(meta) = fs::metadata(&target)
                && meta.is_file()
                && meta.len() == bytes.len() as u64
            {
                Ok(MetallibArtifact {
                    name: filename.to_string(),
                    path: target,
                    cache_dir: dir,
                    sha256,
                    bytes: bytes.len(),
                })
            } else {
                Err(MlxError::Metallib(format!(
                    "atomic rename to {} failed: {rename_err}",
                    target.display()
                )))
            }
        }
    }
}

/// Atomically extracts the embedded `mlx.metallib` into
/// `<cache_root>/<sha256>/mlx.metallib` if missing or size-mismatched.
pub fn extract_embedded_metallib_to(cache_root: &Path) -> Result<PathBuf, MlxError> {
    extract_named_metallib_to(cache_root, "mlx.metallib", MLX_METALLIB_BYTES).map(|a| a.path)
}

/// Atomically extracts all three embedded MLX-side metallibs into `cache_root`.
pub fn extract_all_metallibs_to(cache_root: &Path) -> Result<MetallibInventory, MlxError> {
    let mlx = extract_named_metallib_to(cache_root, "mlx.metallib", MLX_METALLIB_BYTES)?;
    let rumlx_mlx_base = extract_named_metallib_to(
        cache_root,
        "rumlx_mlx_base.metallib",
        RUMLX_MLX_BASE_METALLIB_BYTES,
    )?;
    let rumlx_mlx_nax = extract_named_metallib_to(
        cache_root,
        "rumlx_mlx_nax.metallib",
        RUMLX_MLX_NAX_METALLIB_BYTES,
    )?;
    Ok(MetallibInventory {
        mlx,
        rumlx_mlx_base,
        rumlx_mlx_nax,
    })
}

fn init_embedded_mlx_runtime_locked() -> Result<PathBuf, MlxError> {
    if let Some(existing) = INITIALIZED_METALLIB_PATH.get() {
        return Ok(existing.clone());
    }

    let cache_root = default_metallib_cache_dir();
    let extracted = extract_embedded_metallib_to(&cache_root)?;
    let c_path = CString::new(extracted.to_string_lossy().as_bytes()).map_err(|e| {
        MlxError::Metallib(format!(
            "metallib path {} contains interior NUL: {e}",
            extracted.display()
        ))
    })?;

    clear_last_error();
    // SAFETY: `c_path` is a valid NUL-terminated UTF-8 filesystem path,
    // and `INIT_MTX` serializes slow-path initialization against concurrent callers.
    let rc = unsafe { mlx_sys::rumlx_mlx_set_metallib_path(c_path.as_ptr()) };
    check_status(rc, "rumlx_mlx_set_metallib_path")?;

    info!(
        metallib = %extracted.display(),
        bytes = MLX_METALLIB_BYTES.len(),
        "Initialized embedded MLX metallib runtime"
    );
    let _ = INITIALIZED_METALLIB_PATH.set(extracted.clone());
    Ok(extracted)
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
        let _guard = INIT_MTX.lock().unwrap_or_else(|e| e.into_inner());
        init_embedded_mlx_runtime_locked()?
    };

    if let Some(mem_cap) = memory_cap_bytes
        && mem_cap > 0
    {
        let prev = set_memory_limit(mem_cap)?;
        debug!(
            memory_cap_bytes = mem_cap,
            prev_limit = prev,
            "Set MLX advisory memory limit"
        );
    }
    if let Some(cache_cap) = cache_cap_bytes
        && cache_cap > 0
    {
        let prev = set_cache_limit(cache_cap)?;
        debug!(
            cache_cap_bytes = cache_cap,
            prev_limit = prev,
            "Set MLX cache limit"
        );
    }

    Ok(path)
}

/// Atomically extracts `mlx.metallib`, `rumlx_mlx_base.metallib`, and
/// `rumlx_mlx_nax.metallib` by SHA-256, registers custom metallib directories
/// with the C++ `RumlxMetalPrimitive` bridge, and preloads `rumlx_mlx_base`
/// (plus `rumlx_mlx_nax` only when [`crate::runtime::has_metal4_nax`] is `true`).
pub fn ensure_all_metallibs_loaded() -> Result<MetallibInventory, MlxError> {
    if let Some(inv) = METALLIB_INVENTORY.get() {
        return Ok(inv.clone());
    }

    let _guard = INIT_MTX.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(inv) = METALLIB_INVENTORY.get() {
        return Ok(inv.clone());
    }

    ensure_error_handler_installed();
    // Ensure `mlx.metallib` path override is registered BEFORE touching MLX Metal device.
    let _ = init_embedded_mlx_runtime_locked()?;

    let cache_root = default_metallib_cache_dir();
    let inv = extract_all_metallibs_to(&cache_root)?;

    let c_base_dir = CString::new(inv.rumlx_mlx_base.cache_dir.to_string_lossy().as_bytes())
        .map_err(|e| MlxError::Metallib(format!("base metallib dir contains NUL: {e}")))?;
    let c_nax_dir = CString::new(inv.rumlx_mlx_nax.cache_dir.to_string_lossy().as_bytes())
        .map_err(|e| MlxError::Metallib(format!("nax metallib dir contains NUL: {e}")))?;

    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_primitives_set_metallib_dirs(c_base_dir.as_ptr(), c_nax_dir.as_ptr())
    };
    check_status(rc, "rumlx_primitives_set_metallib_dirs")?;

    let c_base_name = CString::new("rumlx_mlx_base").unwrap();
    clear_last_error();
    let rc = unsafe { mlx_sys::rumlx_primitives_preload_library(c_base_name.as_ptr()) };
    check_status(rc, "rumlx_primitives_preload_library(rumlx_mlx_base)")?;

    if crate::runtime::has_metal4_nax() {
        let c_nax_name = CString::new("rumlx_mlx_nax").unwrap();
        clear_last_error();
        let rc = unsafe { mlx_sys::rumlx_primitives_preload_library(c_nax_name.as_ptr()) };
        check_status(rc, "rumlx_primitives_preload_library(rumlx_mlx_nax)")?;

        // Register embedded Metal 4.0 NAX runtime-JIT sources (singular
        // `execution_simdgroup` kernels) and run the live `FragmentLayout` probe once.
        let skinny = mlx_sys::RUMLX_NAX_SKINNY_QMM_METAL_SRC.as_bytes();
        let gather = mlx_sys::RUMLX_M5_GATHER_QMM_NAX_METAL_SRC.as_bytes();
        let oq_a8 = mlx_sys::RUMLX_OQ_A8_NAX_METAL_SRC.as_bytes();
        clear_last_error();
        let rc = unsafe {
            mlx_sys::rumlx_primitives_set_nax_jit_sources(
                skinny.as_ptr().cast(),
                skinny.len(),
                gather.as_ptr().cast(),
                gather.len(),
                oq_a8.as_ptr().cast(),
                oq_a8.len(),
            )
        };
        check_status(rc, "rumlx_primitives_set_nax_jit_sources")?;

        let trellis_nax = mlx_sys::RUMLX_TRELLIS_NAX_METAL_SRC.as_bytes();
        clear_last_error();
        let rc = unsafe {
            mlx_sys::rumlx_primitives_set_trellis_nax_jit_source(
                trellis_nax.as_ptr().cast(),
                trellis_nax.len(),
            )
        };
        check_status(rc, "rumlx_primitives_set_trellis_nax_jit_source")?;

        let layout = unsafe { mlx_sys::rumlx_primitives_probe_nax_fragment_layout() };
        let _ = NAX_JIT_CONSECUTIVE.set(layout == 1);
    }

    info!(
        mlx_sha256 = %inv.mlx.sha256,
        base_sha256 = %inv.rumlx_mlx_base.sha256,
        nax_sha256 = %inv.rumlx_mlx_nax.sha256,
        nax_preloaded = crate::runtime::has_metal4_nax(),
        nax_jit_consecutive = NAX_JIT_CONSECUTIVE.get().copied().unwrap_or(false),
        "Loaded embedded MLX and rumlx custom metallib inventory"
    );

    let _ = METALLIB_INVENTORY.set(inv.clone());
    Ok(inv)
}

/// Returns `true` when Metal 4.0 NAX runtime-JIT (`execution_simdgroup`) kernels
/// are available on this host (`has_metal4_nax() == true` and the live
/// `FragmentLayout` probe verified M5/M6 `Consecutive` layout).
///
/// Under `RUMLX_FORCE_DISABLE_NAX=1`, this returns `false` immediately without
/// touching Metal 4 NAX JIT compilation or probing.
pub fn has_nax_jit_consecutive() -> bool {
    if !crate::runtime::has_metal4_nax() {
        return false;
    }
    if let Some(&ok) = NAX_JIT_CONSECUTIVE.get() {
        return ok;
    }
    if ensure_all_metallibs_loaded().is_err() {
        return false;
    }
    NAX_JIT_CONSECUTIVE.get().copied().unwrap_or(false)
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

/// Returns `true` when MLX's native `mlx::core::metal::is_nax_available()` reports
/// Metal 4 NAX acceleration is enabled and available on this Apple Silicon GPU and macOS version.
pub fn is_nax_available() -> bool {
    // SAFETY: Pure C++ query returning bool.
    unsafe { mlx_sys::mlx_metal_is_nax_available() }
}
