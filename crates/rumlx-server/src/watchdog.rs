use tokio::sync::watch;

/// Spawns a background parent-death watchdog that signals `shutdown_tx.send(true)`
/// within 100 ms when the supervising parent process exits.
///
/// On macOS, uses a single `kqueue` instance monitoring:
/// - `pipe_fd`: anonymous parent-death pipe (`EVFILT_READ` / `EV_EOF`)
/// - `parent_pid`: kernel process exit notification (`EVFILT_PROC` / `NOTE_EXIT`)
///
/// If both `parent_pid` and `pipe_fd` are `None`, no watchdog thread is spawned.
pub fn spawn_parent_watchdog(
    parent_pid: Option<u32>,
    pipe_fd: Option<i32>,
    shutdown_tx: watch::Sender<bool>,
) {
    if parent_pid.is_none() && pipe_fd.is_none() {
        return;
    }

    let dup_pipe_fd = match pipe_fd {
        Some(fd) => match dup_cloexec(fd) {
            Ok(dup) => Some(dup),
            Err(err) => {
                tracing::warn!(
                    fd,
                    error = %err,
                    "parent watchdog pipe fd invalid or already closed; triggering shutdown"
                );
                let _ = shutdown_tx.send(true);
                return;
            }
        },
        None => None,
    };

    let builder = std::thread::Builder::new().name("rumlx-parent-watchdog".to_string());
    if let Err(err) = builder.spawn(move || {
        run_watchdog_loop(parent_pid, dup_pipe_fd, shutdown_tx);
    }) {
        tracing::error!(error = %err, "failed to spawn parent watchdog thread");
        if let Some(fd) = dup_pipe_fd {
            unsafe {
                libc::close(fd);
            }
        }
    }
}

struct OwnedRawFd(libc::c_int);

impl Drop for OwnedRawFd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            unsafe {
                libc::close(self.0);
            }
        }
    }
}

fn dup_cloexec(fd: i32) -> std::io::Result<i32> {
    if fd < 0 {
        return Err(std::io::Error::from_raw_os_error(libc::EBADF));
    }
    let dup_fd = unsafe { libc::dup(fd) };
    if dup_fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let rc = unsafe { libc::fcntl(dup_fd, libc::F_SETFD, libc::FD_CLOEXEC) };
    if rc < 0 {
        let err = std::io::Error::last_os_error();
        unsafe {
            libc::close(dup_fd);
        }
        return Err(err);
    }
    Ok(dup_fd)
}

#[cfg(target_os = "macos")]
fn run_watchdog_loop(
    parent_pid: Option<u32>,
    pipe_fd: Option<i32>,
    shutdown_tx: watch::Sender<bool>,
) {
    let _pipe_guard = pipe_fd.map(OwnedRawFd);

    let kq_raw = unsafe { libc::kqueue() };
    if kq_raw < 0 {
        tracing::error!(
            error = %std::io::Error::last_os_error(),
            "kqueue() failed in parent watchdog"
        );
        return;
    }
    let kq = OwnedRawFd(kq_raw);
    let _ = unsafe { libc::fcntl(kq.0, libc::F_SETFD, libc::FD_CLOEXEC) };

    let mut active_filters = 0usize;

    if let Some(pid) = parent_pid
        && pid > 0
    {
        let change = libc::kevent {
            ident: pid as libc::uintptr_t,
            filter: libc::EVFILT_PROC,
            flags: libc::EV_ADD | libc::EV_ENABLE | libc::EV_ONESHOT | libc::EV_RECEIPT,
            fflags: libc::NOTE_EXIT,
            data: 0,
            udata: std::ptr::null_mut(),
        };
        match register_kevent(kq.0, &change) {
            Ok(()) => {
                active_filters += 1;
            }
            Err(errno) if errno == libc::ESRCH => {
                tracing::info!(
                    pid,
                    "parent process already exited prior to kqueue registration; triggering shutdown"
                );
                let _ = shutdown_tx.send(true);
                return;
            }
            Err(errno) => {
                tracing::warn!(
                    pid,
                    errno,
                    error = %std::io::Error::from_raw_os_error(errno),
                    "failed to register kqueue EVFILT_PROC for parent pid"
                );
            }
        }
    }

    if let Some(fd) = pipe_fd {
        let change = libc::kevent {
            ident: fd as libc::uintptr_t,
            filter: libc::EVFILT_READ,
            flags: libc::EV_ADD | libc::EV_ENABLE | libc::EV_RECEIPT,
            fflags: 0,
            data: 0,
            udata: std::ptr::null_mut(),
        };
        match register_kevent(kq.0, &change) {
            Ok(()) => {
                active_filters += 1;
            }
            Err(errno) if errno == libc::EBADF || errno == libc::EPIPE => {
                tracing::info!(
                    fd,
                    errno,
                    "parent watchdog pipe closed prior to kqueue registration; triggering shutdown"
                );
                let _ = shutdown_tx.send(true);
                return;
            }
            Err(errno) => {
                tracing::warn!(
                    fd,
                    errno,
                    error = %std::io::Error::from_raw_os_error(errno),
                    "failed to register kqueue EVFILT_READ for watchdog pipe"
                );
            }
        }
    }

    if active_filters == 0 {
        return;
    }

    let mut events = [unsafe { std::mem::zeroed::<libc::kevent>() }; 4];
    let timeout = libc::timespec {
        tv_sec: 0,
        tv_nsec: 50_000_000, // 50 ms wake interval to detect shutdown_tx drop cleanly
    };

    loop {
        if shutdown_tx.is_closed() || *shutdown_tx.borrow() {
            break;
        }

        let n = unsafe {
            libc::kevent(
                kq.0,
                std::ptr::null(),
                0,
                events.as_mut_ptr(),
                events.len() as libc::c_int,
                &timeout,
            )
        };

        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            tracing::warn!(error = %err, "kevent wait failed in parent watchdog");
            break;
        }

        if n == 0 {
            continue;
        }

        let mut should_shutdown = false;
        for ev in &events[..n as usize] {
            let ident = ev.ident;
            let filter = ev.filter;
            let flags = ev.flags;
            let fflags = ev.fflags;
            let data = ev.data;

            if filter == libc::EVFILT_PROC && (fflags & libc::NOTE_EXIT) != 0 {
                tracing::info!(
                    pid = ident,
                    "parent process exited (kqueue EVFILT_PROC NOTE_EXIT); triggering shutdown"
                );
                should_shutdown = true;
            } else if filter == libc::EVFILT_READ
                && let Some(fd) = pipe_fd
                && ident == fd as libc::uintptr_t
                && pipe_reached_eof_kqueue(fd, flags, data)
            {
                tracing::info!(
                    fd,
                    "parent watchdog pipe reached EOF; triggering shutdown"
                );
                should_shutdown = true;
            }
        }

        if should_shutdown {
            let _ = shutdown_tx.send(true);
            break;
        }
    }
}

#[cfg(target_os = "macos")]
fn register_kevent(kq: libc::c_int, change: &libc::kevent) -> Result<(), libc::c_int> {
    let mut receipt = unsafe { std::mem::zeroed::<libc::kevent>() };
    let zero_timeout = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    let n = unsafe { libc::kevent(kq, change, 1, &mut receipt, 1, &zero_timeout) };
    if n < 0 {
        return Err(std::io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EINVAL));
    }
    let receipt_flags = receipt.flags;
    let receipt_data = receipt.data;
    if n > 0 && (receipt_flags & libc::EV_ERROR) != 0 && receipt_data != 0 {
        return Err(receipt_data as libc::c_int);
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn pipe_reached_eof_kqueue(fd: i32, flags: u16, data: libc::intptr_t) -> bool {
    if (flags & libc::EV_EOF) != 0 {
        return true;
    }

    if data > 0 {
        let mut buf = [0u8; 256];
        let to_read = (data as usize).min(buf.len());
        let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), to_read) };
        if n == 0 {
            return true;
        }
        if n < 0 {
            let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            if errno != libc::EINTR && errno != libc::EAGAIN {
                return true;
            }
        }
    }

    false
}

#[cfg(not(target_os = "macos"))]
fn run_watchdog_loop(
    parent_pid: Option<u32>,
    pipe_fd: Option<i32>,
    shutdown_tx: watch::Sender<bool>,
) {
    let _pipe_guard = pipe_fd.map(OwnedRawFd);

    loop {
        if shutdown_tx.is_closed() || *shutdown_tx.borrow() {
            break;
        }

        if let Some(pid) = parent_pid
            && pid > 0
        {
            let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
            if rc < 0 {
                let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                if errno == libc::ESRCH {
                    tracing::info!(pid, "parent process exited; triggering shutdown");
                    let _ = shutdown_tx.send(true);
                    break;
                }
            }
        }

        if let Some(fd) = pipe_fd {
            let mut pfd = libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            };
            let n = unsafe { libc::poll(&mut pfd, 1, 25) };
            if n > 0 {
                if (pfd.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)) != 0 {
                    tracing::info!(fd, "parent watchdog pipe closed; triggering shutdown");
                    let _ = shutdown_tx.send(true);
                    break;
                }
                if (pfd.revents & libc::POLLIN) != 0 {
                    let mut buf = [0u8; 256];
                    let r = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
                    if r <= 0 {
                        tracing::info!(fd, "parent watchdog pipe EOF; triggering shutdown");
                        let _ = shutdown_tx.send(true);
                        break;
                    }
                }
            }
        } else {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    }
}
