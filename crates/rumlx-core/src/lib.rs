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

pub use config::{PersistedState, StateStore, hardware_default_params, merge_params};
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
    read_process_rss_bytes, read_total_ram_bytes, safety_margin_bytes,
};
pub use model_kind::{ArchitectureId, CoreError, ModelCapabilities, ModelKind};
pub use trace::{GraphEdge, GraphNode, ModelGraphSpec, TraceRegistry, TraceSnapshot};
