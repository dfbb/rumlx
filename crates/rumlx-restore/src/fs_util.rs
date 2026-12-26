//! Low-level atomic filesystem commit helpers for `rumlx-restore`.

use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::Path;

use uuid::Uuid;

/// Strictly atomic, non-overwriting move of `tmp` to `dst`.
///
/// - On macOS: invokes `renamex_np(..., RENAME_EXCL)` and falls back to `hard_link` + `unlink`
///   only when `renamex_np` is unsupported (`ENOTSUP` / `EOPNOTSUPP` / `ENOSYS` / `EINVAL`).
/// - On Linux: invokes `renameat2(..., RENAME_NOREPLACE)` and falls back to `hard_link` +
///   `unlink` only when `renameat2` is unsupported (`ENOSYS` / `EINVAL` / `EOPNOTSUPP`).
/// - Maps `EEXIST` to [`ErrorKind::AlreadyExists`] without removing `tmp` (so callers such as
///   `_slp_N` collision retry can try another destination name).
/// - NEVER falls back to non-atomic `create_new` + copy: if neither exclusive atomic rename
///   nor hard-link is supported, cleans up `tmp` and returns [`ErrorKind::Unsupported`].
pub fn atomic_move_no_overwrite(tmp: &Path, dst: &Path) -> std::io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        const RENAME_EXCL: libc::c_uint = 0x0000_0004;
        unsafe extern "C" {
            fn renamex_np(
                from: *const libc::c_char,
                to: *const libc::c_char,
                flags: libc::c_uint,
            ) -> libc::c_int;
        }

        let c_tmp = CString::new(tmp.as_os_str().as_bytes()).map_err(|_| {
            std::io::Error::new(ErrorKind::InvalidInput, "temp path contains interior NUL")
        })?;
        let c_dst = CString::new(dst.as_os_str().as_bytes()).map_err(|_| {
            std::io::Error::new(
                ErrorKind::InvalidInput,
                "destination path contains interior NUL",
            )
        })?;

        let rc = unsafe { renamex_np(c_tmp.as_ptr(), c_dst.as_ptr(), RENAME_EXCL) };
        if rc == 0 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        match err.raw_os_error() {
            Some(libc::EEXIST) => Err(std::io::Error::new(ErrorKind::AlreadyExists, err)),
            Some(libc::ENOTSUP | libc::EOPNOTSUPP | libc::ENOSYS | libc::EINVAL) => {
                hard_link_move_no_overwrite(tmp, dst)
            }
            _ => Err(err),
        }
    }

    #[cfg(target_os = "linux")]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        const RENAME_NOREPLACE: libc::c_uint = 1;
        let c_tmp = CString::new(tmp.as_os_str().as_bytes()).map_err(|_| {
            std::io::Error::new(ErrorKind::InvalidInput, "temp path contains interior NUL")
        })?;
        let c_dst = CString::new(dst.as_os_str().as_bytes()).map_err(|_| {
            std::io::Error::new(
                ErrorKind::InvalidInput,
                "destination path contains interior NUL",
            )
        })?;

        let rc = unsafe {
            libc::syscall(
                libc::SYS_renameat2,
                libc::AT_FDCWD,
                c_tmp.as_ptr(),
                libc::AT_FDCWD,
                c_dst.as_ptr(),
                RENAME_NOREPLACE,
            )
        };
        if rc == 0 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        match err.raw_os_error() {
            Some(libc::EEXIST) => Err(std::io::Error::new(ErrorKind::AlreadyExists, err)),
            Some(libc::ENOSYS | libc::EINVAL | libc::EOPNOTSUPP) => {
                hard_link_move_no_overwrite(tmp, dst)
            }
            _ => Err(err),
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        hard_link_move_no_overwrite(tmp, dst)
    }
}

fn hard_link_move_no_overwrite(tmp: &Path, dst: &Path) -> std::io::Result<()> {
    match fs::hard_link(tmp, dst) {
        Ok(()) => {
            let _ = fs::remove_file(tmp);
            Ok(())
        }
        Err(e) if e.kind() == ErrorKind::AlreadyExists => Err(e),
        Err(e) if is_unsupported_atomic_err(&e) => {
            let _ = fs::remove_file(tmp);
            Err(std::io::Error::new(
                ErrorKind::Unsupported,
                format!(
                    "atomic non-overwriting commit is unsupported on target filesystem for `{}`: {e}",
                    dst.display()
                ),
            ))
        }
        Err(e) => Err(e),
    }
}

fn is_unsupported_atomic_err(err: &std::io::Error) -> bool {
    if err.kind() == ErrorKind::Unsupported {
        return true;
    }
    #[cfg(target_os = "macos")]
    {
        matches!(
            err.raw_os_error(),
            Some(libc::ENOTSUP | libc::EOPNOTSUPP | libc::ENOSYS)
        )
    }
    #[cfg(target_os = "linux")]
    {
        matches!(err.raw_os_error(), Some(libc::EOPNOTSUPP | libc::ENOSYS))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        false
    }
}

/// Atomically writes `data` to `path` via a same-directory temporary file and atomic commit.
///
/// - When `allow_overwrite == true`, commits via `fs::rename` (replacing `path` atomically).
/// - When `allow_overwrite == false`, commits via [`atomic_move_no_overwrite`], returning
///   [`ErrorKind::AlreadyExists`] if `path` already exists without clobbering it.
/// - Always cleans up the temporary file on any failure.
pub fn write_bytes_atomic(path: &Path, data: &[u8], allow_overwrite: bool) -> std::io::Result<()> {
    if path.as_os_str().is_empty() {
        return Err(std::io::Error::new(
            ErrorKind::InvalidInput,
            "target path must not be empty",
        ));
    }
    if path.is_dir() {
        return Err(std::io::Error::new(
            ErrorKind::InvalidInput,
            format!("target path `{}` is a directory", path.display()),
        ));
    }

    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)?;

    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("artifact");
    let tmp_path = parent.join(format!(
        ".{file_name}.rumlx_tmp.{}",
        Uuid::new_v4().simple()
    ));

    let write_res: std::io::Result<()> = (|| {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        f.write_all(data)?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    let commit_res = if allow_overwrite {
        fs::rename(&tmp_path, path)
    } else {
        atomic_move_no_overwrite(&tmp_path, path)
    };

    if let Err(err) = commit_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    Ok(())
}
