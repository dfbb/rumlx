//! Zero-GPU core contracts for `rumlx`:
//! modality routing, model auto-discovery, Mach/Metal memory admission control,
//! zero-overhead static DAG & MoE expert tracing, configuration persistence,
//! and worker/factory traits.

pub mod config;
pub mod discovery;
pub mod engine;
pub mod gguf_meta;
pub mod memory;
pub mod model_kind;
pub mod trace;

pub use config::{
    DEFAULT_TEXT_MAX_CONTEXT, ModelsToml, PersistedState, StateStore, TOPAZ_SLP_DEFAULT_DECODER,
    TOPAZ_SLP_DEFAULT_STEP_CACHE, arch_default_params, collect_scan_dirs, hardware_default_params,
    load_models_toml, merge_params, param_enums_schema,
};
pub use discovery::{
    DiscoveryRejection, ModelEntry, ModelInspection, discover_models, inspect_model_dir,
    inspect_model_dir_with_reason,
};
pub use engine::{EngineStats, ModelFactory, ProgressSnapshot, WorkerEngine, WorkerStatus};
pub use gguf_meta::{
    GgmlType, GgufMetadataIndex, GgufModelFiles, GgufShardInfo, GgufSubIndex, GgufTensorClass,
    GgufTensorInfo, GgufValue, classify_tensor, discover_gguf_models, parse_split_filename,
};
pub use memory::{
    ActiveAllocation, AdmissionError, GIB, HardwareProfile, MIB, MachVmStats, MemoryBudget,
    MemorySnapshot, check_admission, compute_effective_available_bytes, metal_wired_cap_bytes,
    read_chip_name, read_mach_vm_stats, read_memory_snapshot, read_process_peak_footprint_bytes,
    read_process_rss_bytes, read_total_ram_bytes, safety_margin_bytes, set_fd_nocache,
};
pub use model_kind::{
    ArchitectureId, CoreError, ModalityMetadata, ModelCapabilities, ModelKind,
};
pub use trace::{GraphEdge, GraphNode, ModelGraphSpec, TraceRegistry, TraceSnapshot};

/// Returns `true` when `RUMLX_FORCE_DISABLE_NAX` requests disabling Metal 4 NAX kernels.
pub fn is_nax_force_disabled() -> bool {
    std::env::var("RUMLX_FORCE_DISABLE_NAX")
        .ok()
        .is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}
