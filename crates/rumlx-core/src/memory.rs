use std::fs::File;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::model_kind::ModelKind;

pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = 1024 * 1024 * 1024;

/// Advisory hint on macOS disabling XNU Unified Buffer Cache (UBC) page retention for `file`.
///
/// Prevents streaming multi-gigabyte model shards from polluting the OS page cache and
/// evicting resident GPU/Metal weights during repeated inference runs.
pub fn set_fd_nocache(file: &File) {
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: `file.as_raw_fd()` is a valid open file descriptor and `F_NOCACHE` takes an int flag.
        unsafe {
            let _ = libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1 as libc::c_int);
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = file;
    }
}

/// Static hardware profile probed at control-plane or worker startup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub chip_name: String,
    pub total_ram_bytes: u64,
    pub metal_wired_limit_bytes: u64,
    pub has_metal4_nax: bool,
}

/// Point-in-time unified memory & Metal wired limit snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemorySnapshot {
    pub total_ram_bytes: u64,
    pub effective_available_bytes: u64,
    pub metal_wired_limit_bytes: u64,
}

/// Runtime memory budget estimated by a modality's `ModelFactory`.
///
/// Must reflect actual resident runtime weights and workspaces — never raw
/// on-disk `.safetensors` directory size.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryBudget {
    pub resident_weights_bytes: u64,
    pub runtime_workspace_bytes: u64,
    pub metal_wired_bytes: u64,
    pub hard_ram_cap_bytes: u64,
}

/// Currently starting or running worker allocation tracked by the supervisor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveAllocation {
    pub kind: ModelKind,
    pub is_starting: bool,
    pub budget: MemoryBudget,
    pub current_rss_bytes: u64,
}

/// Platform-independent projection of XNU `vm_statistics64_data_t` for
/// deterministic unit testing and macOS Mach memory accounting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MachVmStats {
    pub free_count: u64,
    pub active_count: u64,
    pub inactive_count: u64,
    pub wire_count: u64,
    pub speculative_count: u64,
    pub purgeable_count: u64,
    pub external_page_count: u64,
    pub internal_page_count: u64,
    pub compressor_page_count: u64,
    pub page_size: u64,
}

/// Structured rejection reasons returned by [`check_admission`].
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum AdmissionError {
    #[error(
        "total committed RAM budget exceeded: required {required_bytes} bytes (incl. {safety_margin_bytes} safety margin) > total {total_ram_bytes} bytes"
    )]
    TotalBudgetExceeded {
        required_bytes: u64,
        total_ram_bytes: u64,
        safety_margin_bytes: u64,
    },

    #[error(
        "insufficient available RAM: required {required_bytes} bytes (unspent_running={unspent_running_bytes}, starting_committed={starting_committed_bytes}, margin={safety_margin_bytes}) > available {available_bytes} bytes"
    )]
    InsufficientAvailableRam {
        required_bytes: u64,
        available_bytes: u64,
        unspent_running_bytes: u64,
        starting_committed_bytes: u64,
        safety_margin_bytes: u64,
    },

    #[error(
        "Metal wired working set limit exceeded: required {required_bytes} bytes > 90% cap {limit_bytes} bytes"
    )]
    MetalWiredLimitExceeded {
        required_bytes: u64,
        limit_bytes: u64,
    },
}

/// Safety margin kept free for macOS and background apps:
/// - `>= 64 GiB` hosts: `8 GiB`
/// - `< 64 GiB` hosts: `min(4 GiB, 15% of total_ram_bytes)`
pub fn safety_margin_bytes(total_ram_bytes: u64) -> u64 {
    if total_ram_bytes >= 64 * GIB {
        8 * GIB
    } else {
        let fifteen_pct = ((total_ram_bytes as u128) * 15 / 100) as u64;
        fifteen_pct.min(4 * GIB)
    }
}

/// Maximum safe Metal wired working set (`0.90 * metal_wired_limit_bytes`).
pub fn metal_wired_cap_bytes(metal_wired_limit_bytes: u64) -> u64 {
    ((metal_wired_limit_bytes as u128) * 90 / 100) as u64
}

/// Computes effective available unified memory from XNU `vm_statistics64` counts.
///
/// XNU `free_count` already includes `speculative_count`, so `speculative_count`
/// MUST NEVER be added on top of `free_count`. Clean external file-backed pages
/// sitting in the active queue (e.g. after reading large model shards) are
/// added only for the portion not already counted in `inactive + speculative`,
/// bounded by `total_ram - wired - compressor - internal_active`.
pub fn compute_effective_available_bytes(stats: &MachVmStats, total_ram_bytes: u64) -> u64 {
    // free_count already includes speculative_count in XNU HOST_VM_INFO64.
    let base_reclaimable_pages = stats
        .free_count
        .saturating_add(stats.inactive_count)
        .saturating_add(stats.purgeable_count);

    // Clean file-backed pages sitting in active_count (not already in inactive/speculative).
    let extra_active_external_pages = stats
        .external_page_count
        .saturating_sub(stats.inactive_count.saturating_add(stats.speculative_count))
        .min(stats.active_count);

    let reclaimable_bytes = base_reclaimable_pages
        .saturating_add(extra_active_external_pages)
        .saturating_mul(stats.page_size);

    if total_ram_bytes == 0 {
        return reclaimable_bytes;
    }

    let wired_bytes = stats.wire_count.saturating_mul(stats.page_size);
    let compressor_bytes = stats.compressor_page_count.saturating_mul(stats.page_size);
    let internal_non_purgeable = stats
        .internal_page_count
        .saturating_sub(stats.purgeable_count);
    let active_non_external = stats
        .active_count
        .saturating_sub(extra_active_external_pages);
    let internal_active_bytes = internal_non_purgeable
        .min(active_non_external)
        .saturating_mul(stats.page_size);

    let headroom_cap = total_ram_bytes
        .saturating_sub(wired_bytes)
        .saturating_sub(compressor_bytes)
        .saturating_sub(internal_active_bytes);

    reclaimable_bytes.min(headroom_cap)
}

/// Validates whether a candidate worker can safely start alongside `active`
/// workers given the current [`MemorySnapshot`].
///
/// Enforces all three hard invariants:
/// 1. `sum(active.hard_ram_cap) + candidate.hard_ram_cap + safety_margin <= total_ram`
/// 2. `candidate.hard_ram_cap + starting_committed + unspent_running + safety_margin <= effective_available`
/// 3. `sum(active.metal_wired) + candidate.metal_wired <= 0.90 * metal_wired_limit`
pub fn check_admission(
    candidate: &MemoryBudget,
    active: &[ActiveAllocation],
    snap: &MemorySnapshot,
) -> Result<(), AdmissionError> {
    let margin = safety_margin_bytes(snap.total_ram_bytes);

    let mut active_total_cap: u64 = 0;
    let mut starting_committed: u64 = 0;
    let mut unspent_running: u64 = 0;
    let mut active_wired: u64 = 0;

    for alloc in active {
        active_total_cap = active_total_cap.saturating_add(alloc.budget.hard_ram_cap_bytes);
        active_wired = active_wired.saturating_add(alloc.budget.metal_wired_bytes);
        if alloc.is_starting {
            starting_committed = starting_committed.saturating_add(alloc.budget.hard_ram_cap_bytes);
        } else {
            let unspent = alloc
                .budget
                .hard_ram_cap_bytes
                .saturating_sub(alloc.current_rss_bytes);
            unspent_running = unspent_running.saturating_add(unspent);
        }
    }

    // 1. Total physical RAM cap
    let total_required = active_total_cap
        .saturating_add(candidate.hard_ram_cap_bytes)
        .saturating_add(margin);
    if total_required > snap.total_ram_bytes {
        return Err(AdmissionError::TotalBudgetExceeded {
            required_bytes: total_required,
            total_ram_bytes: snap.total_ram_bytes,
            safety_margin_bytes: margin,
        });
    }

    // 2. Effective available RAM (including unmaterialized running-worker peak growth)
    let avail_required = candidate
        .hard_ram_cap_bytes
        .saturating_add(starting_committed)
        .saturating_add(unspent_running)
        .saturating_add(margin);
    if avail_required > snap.effective_available_bytes {
        return Err(AdmissionError::InsufficientAvailableRam {
            required_bytes: avail_required,
            available_bytes: snap.effective_available_bytes,
            unspent_running_bytes: unspent_running,
            starting_committed_bytes: starting_committed,
            safety_margin_bytes: margin,
        });
    }

    // 3. Metal GPU wired working set cap (90% of recommendedMaxWorkingSetSize)
    let wired_required = active_wired.saturating_add(candidate.metal_wired_bytes);
    let wired_limit = metal_wired_cap_bytes(snap.metal_wired_limit_bytes);
    if wired_required > wired_limit {
        return Err(AdmissionError::MetalWiredLimitExceeded {
            required_bytes: wired_required,
            limit_bytes: wired_limit,
        });
    }

    Ok(())
}

#[cfg(target_os = "macos")]
mod platform {
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::ptr;

    use crate::memory::{MachVmStats, MemorySnapshot, compute_effective_available_bytes};
    use crate::model_kind::CoreError;

    const HOST_VM_INFO64: i32 = 4;
    const KERN_SUCCESS: i32 = 0;
    const MACH_PORT_NULL: u32 = 0;
    const RUSAGE_INFO_V4: libc::c_int = 4;

    /// Exact ABI layout of XNU `struct vm_statistics64` through REV1 (`HOST_VM_INFO64_REV1_COUNT`).
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VmStatistics64Rev1 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }

    /// Exact ABI layout of macOS `struct rusage_info_v4` (`<sys/resource.h>`).
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RusageInfoV4 {
        ri_uuid: [u8; 16],
        ri_user_time: u64,
        ri_system_time: u64,
        ri_pkg_idle_wkups: u64,
        ri_interrupt_wkups: u64,
        ri_pageins: u64,
        ri_wired_size: u64,
        ri_resident_size: u64,
        ri_phys_footprint: u64,
        ri_proc_start_abstime: u64,
        ri_proc_exit_abstime: u64,
        ri_child_user_time: u64,
        ri_child_system_time: u64,
        ri_child_pkg_idle_wkups: u64,
        ri_child_interrupt_wkups: u64,
        ri_child_pageins: u64,
        ri_child_elapsed_abstime: u64,
        ri_diskio_bytesread: u64,
        ri_diskio_byteswritten: u64,
        ri_cpu_time_qos_default: u64,
        ri_cpu_time_qos_maintenance: u64,
        ri_cpu_time_qos_background: u64,
        ri_cpu_time_qos_utility: u64,
        ri_cpu_time_qos_legacy: u64,
        ri_cpu_time_qos_user_initiated: u64,
        ri_cpu_time_qos_user_interactive: u64,
        ri_billed_system_time: u64,
        ri_serviced_system_time: u64,
        ri_logical_writes: u64,
        ri_lifetime_max_phys_footprint: u64,
        ri_instructions: u64,
        ri_cycles: u64,
        ri_billed_energy: u64,
        ri_serviced_energy: u64,
        ri_interval_max_phys_footprint: u64,
        ri_runnable_time: u64,
    }

    unsafe extern "C" {
        static mach_task_self_: u32;
        fn mach_host_self() -> u32;
        fn mach_port_deallocate(task: u32, name: u32) -> i32;
        fn host_page_size(host: u32, out_page_size: *mut usize) -> i32;
        fn host_statistics64(
            host_priv: u32,
            flavor: i32,
            host_info64_out: *mut i32,
            host_info64_out_cnt: *mut u32,
        ) -> i32;
        fn proc_pid_rusage(
            pid: libc::c_int,
            flavor: libc::c_int,
            buffer: *mut c_void,
        ) -> libc::c_int;
    }

    /// RAII guard that releases an owned Mach port send right via `mach_port_deallocate`
    /// across normal returns and all early error paths.
    struct OwnedMachPort(u32);

    impl OwnedMachPort {
        fn host_self() -> Self {
            // SAFETY: `mach_host_self()` returns a send right for the host name port
            // in the current task's IPC space (or `MACH_PORT_NULL` on failure).
            Self(unsafe { mach_host_self() })
        }

        fn raw(&self) -> u32 {
            self.0
        }
    }

    impl Drop for OwnedMachPort {
        fn drop(&mut self) {
            if self.0 != MACH_PORT_NULL {
                // SAFETY: `self.0` is an owned send right in `mach_task_self_` acquired
                // from `mach_host_self()`; deallocating it releases exactly one send right.
                unsafe {
                    let _ = mach_port_deallocate(mach_task_self_, self.0);
                }
            }
        }
    }

    /// Reads total physical unified RAM via `sysctlbyname("hw.memsize")`.
    pub fn read_total_ram_bytes() -> Result<u64, CoreError> {
        let mut memsize: u64 = 0;
        let mut size = size_of::<u64>();
        let rc = unsafe {
            libc::sysctlbyname(
                c"hw.memsize".as_ptr(),
                (&mut memsize as *mut u64).cast::<c_void>(),
                &mut size,
                ptr::null_mut(),
                0,
            )
        };
        if rc != 0 || size != size_of::<u64>() {
            return Err(CoreError::System(format!(
                "sysctlbyname(hw.memsize) failed with rc={rc}"
            )));
        }
        Ok(memsize)
    }

    /// Reads the macOS CPU / Apple Silicon chip brand string via `sysctlbyname`.
    pub fn read_chip_name() -> String {
        let mut buf = [0u8; 256];
        let mut size = buf.len();
        let rc = unsafe {
            libc::sysctlbyname(
                c"machdep.cpu.brand_string".as_ptr(),
                buf.as_mut_ptr().cast::<c_void>(),
                &mut size,
                ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && size > 0 {
            let end = buf[..size].iter().position(|&b| b == 0).unwrap_or(size);
            if let Ok(s) = std::str::from_utf8(&buf[..end]) {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    return trimmed.to_string();
                }
            }
        }
        "Apple Silicon".to_string()
    }

    /// Reads raw XNU `HOST_VM_INFO64` statistics and Mach VM page size.
    pub fn read_mach_vm_stats() -> Result<MachVmStats, CoreError> {
        let host = OwnedMachPort::host_self();
        if host.raw() == MACH_PORT_NULL {
            return Err(CoreError::System(
                "mach_host_self returned MACH_PORT_NULL".to_string(),
            ));
        }

        let mut page_size: usize = 0;
        let ps_rc = unsafe { host_page_size(host.raw(), &mut page_size) };
        if ps_rc != KERN_SUCCESS || page_size == 0 {
            return Err(CoreError::System(format!(
                "host_page_size failed with kern_return_t={ps_rc}"
            )));
        }

        let mut raw: VmStatistics64Rev1 = unsafe { zeroed() };
        let mut count = (size_of::<VmStatistics64Rev1>() / size_of::<i32>()) as u32;
        let rc = unsafe {
            host_statistics64(
                host.raw(),
                HOST_VM_INFO64,
                (&mut raw as *mut VmStatistics64Rev1).cast::<i32>(),
                &mut count,
            )
        };
        if rc != KERN_SUCCESS {
            return Err(CoreError::System(format!(
                "host_statistics64(HOST_VM_INFO64) failed with kern_return_t={rc}"
            )));
        }

        Ok(MachVmStats {
            free_count: u64::from(raw.free_count),
            active_count: u64::from(raw.active_count),
            inactive_count: u64::from(raw.inactive_count),
            wire_count: u64::from(raw.wire_count),
            speculative_count: u64::from(raw.speculative_count),
            purgeable_count: u64::from(raw.purgeable_count),
            external_page_count: u64::from(raw.external_page_count),
            internal_page_count: u64::from(raw.internal_page_count),
            compressor_page_count: u64::from(raw.compressor_page_count),
            page_size: page_size as u64,
        })
    }

    /// Reads a live macOS unified memory snapshot combining `hw.memsize`,
    /// `HOST_VM_INFO64`, and the supplied `metal_wired_limit_bytes`.
    pub fn read_memory_snapshot(metal_wired_limit_bytes: u64) -> Result<MemorySnapshot, CoreError> {
        let total_ram_bytes = read_total_ram_bytes()?;
        let stats = read_mach_vm_stats()?;
        let effective_available_bytes = compute_effective_available_bytes(&stats, total_ram_bytes);
        Ok(MemorySnapshot {
            total_ram_bytes,
            effective_available_bytes,
            metal_wired_limit_bytes,
        })
    }

    /// Reads a process's physical memory footprint (`ri_phys_footprint`, falling
    /// back to `ri_resident_size`) via `proc_pid_rusage(RUSAGE_INFO_V4)`.
    pub fn read_process_rss_bytes(pid: u32) -> Option<u64> {
        let pid_i32 = i32::try_from(pid).ok()?;
        let mut info: RusageInfoV4 = unsafe { zeroed() };
        let rc = unsafe {
            proc_pid_rusage(
                pid_i32,
                RUSAGE_INFO_V4,
                (&mut info as *mut RusageInfoV4).cast::<c_void>(),
            )
        };
        if rc != 0 {
            return None;
        }
        if info.ri_phys_footprint > 0 {
            Some(info.ri_phys_footprint)
        } else if info.ri_resident_size > 0 {
            Some(info.ri_resident_size)
        } else {
            None
        }
    }

    /// Reads a process's lifetime peak physical memory footprint
    /// (`ri_lifetime_max_phys_footprint`, falling back to `ri_phys_footprint`)
    /// via `proc_pid_rusage(RUSAGE_INFO_V4)`. On Apple Silicon this includes
    /// Metal GPU / IOAccelerator unified memory buffers, unlike POSIX `ru_maxrss`.
    pub fn read_process_peak_footprint_bytes(pid: u32) -> Option<u64> {
        let pid_i32 = i32::try_from(pid).ok()?;
        let mut info: RusageInfoV4 = unsafe { zeroed() };
        let rc = unsafe {
            proc_pid_rusage(
                pid_i32,
                RUSAGE_INFO_V4,
                (&mut info as *mut RusageInfoV4).cast::<c_void>(),
            )
        };
        if rc != 0 {
            return None;
        }
        if info.ri_lifetime_max_phys_footprint > 0 {
            Some(info.ri_lifetime_max_phys_footprint)
        } else if info.ri_phys_footprint > 0 {
            Some(info.ri_phys_footprint)
        } else if info.ri_resident_size > 0 {
            Some(info.ri_resident_size)
        } else {
            None
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod platform {
    use crate::memory::{MachVmStats, MemorySnapshot};
    use crate::model_kind::CoreError;

    pub fn read_total_ram_bytes() -> Result<u64, CoreError> {
        Err(CoreError::System(
            "read_total_ram_bytes is only supported on macOS".to_string(),
        ))
    }

    pub fn read_chip_name() -> String {
        "Unknown".to_string()
    }

    pub fn read_mach_vm_stats() -> Result<MachVmStats, CoreError> {
        Err(CoreError::System(
            "read_mach_vm_stats is only supported on macOS".to_string(),
        ))
    }

    pub fn read_memory_snapshot(_metal_wired_limit_bytes: u64) -> Result<MemorySnapshot, CoreError> {
        Err(CoreError::System(
            "read_memory_snapshot is only supported on macOS".to_string(),
        ))
    }

    pub fn read_process_rss_bytes(_pid: u32) -> Option<u64> {
        None
    }

    pub fn read_process_peak_footprint_bytes(_pid: u32) -> Option<u64> {
        None
    }
}

pub use platform::{
    read_chip_name, read_mach_vm_stats, read_memory_snapshot, read_process_peak_footprint_bytes,
    read_process_rss_bytes, read_total_ram_bytes,
};

#[cfg(all(test, target_os = "macos"))]
mod macos_mach_port_tests {
    use super::platform::read_mach_vm_stats;

    const MACH_PORT_RIGHT_SEND: u32 = 0;
    const KERN_SUCCESS: i32 = 0;

    unsafe extern "C" {
        static mach_task_self_: u32;
        fn mach_host_self() -> u32;
        fn mach_port_deallocate(task: u32, name: u32) -> i32;
        fn mach_port_get_refs(task: u32, name: u32, right: u32, refs: *mut u32) -> i32;
    }

    struct TestHostPort(u32);

    impl Drop for TestHostPort {
        fn drop(&mut self) {
            if self.0 != 0 {
                unsafe {
                    let _ = mach_port_deallocate(mach_task_self_, self.0);
                }
            }
        }
    }

    fn host_send_refs(host: u32) -> u32 {
        let mut refs: u32 = 0;
        let rc = unsafe { mach_port_get_refs(mach_task_self_, host, MACH_PORT_RIGHT_SEND, &mut refs) };
        assert_eq!(rc, KERN_SUCCESS, "mach_port_get_refs failed with rc={rc}");
        refs
    }

    #[test]
    fn test_read_mach_vm_stats_releases_host_port_send_right() {
        let host = TestHostPort(unsafe { mach_host_self() });
        assert_ne!(host.0, 0);

        // Warm up once, then verify repeated calls do not monotonically leak send rights.
        let _ = read_mach_vm_stats().expect("warmup read_mach_vm_stats");
        let refs_before = host_send_refs(host.0);

        for _ in 0..256 {
            let stats = read_mach_vm_stats().expect("read_mach_vm_stats");
            assert!(stats.page_size > 0);
        }

        let refs_after = host_send_refs(host.0);
        assert_eq!(
            refs_after, refs_before,
            "mach_host_self() send right leaked across 256 calls (before={refs_before}, after={refs_after})"
        );
    }
}
