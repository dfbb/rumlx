//! `RestoreFactory` admission budgeting and 5-node static DAG specification for `rumlx-restore`.

use rumlx_core::{
    ArchitectureId, CoreError, GIB, GraphEdge, GraphNode, HardwareProfile, MemoryBudget,
    ModelEntry, ModelFactory, ModelGraphSpec, ModelKind,
};
use serde_json::Value;

use crate::config::{
    BlockResidency, NODE_FFMPEG_DECODE, NODE_FFMPEG_ENCODE, NODE_NADIT_3B, NODE_VAE_DECODE,
    NODE_VAE_ENCODE, PrecisionMode, ResolutionMode, RestoreEffectiveParams,
};

/// Computes a realistic, resolution-aware admission [`MemoryBudget`] for
/// `Topaz-StarLightPrecise` (`rumlx-restore`).
pub fn estimate_restore_budget(
    residency: BlockResidency,
    precision: PrecisionMode,
    resolution_mode: ResolutionMode,
    total_ram_bytes: u64,
) -> MemoryBudget {
    let weights = match (residency, precision) {
        (BlockResidency::Streaming, _) => (1.2 * GIB as f64) as u64,
        (BlockResidency::Resident, PrecisionMode::Q8Mixed) => (4.3 * GIB as f64) as u64,
        (BlockResidency::Resident, PrecisionMode::Bf16) => (7.0 * GIB as f64) as u64,
    };

    let target_is_720 = match resolution_mode {
        ResolutionMode::P720 => true,
        ResolutionMode::P480 => false,
        ResolutionMode::Auto => total_ram_bytes >= 48 * GIB,
    };

    let workspace = if target_is_720 {
        (24.0 * GIB as f64) as u64
    } else if residency == BlockResidency::Streaming && total_ram_bytes <= 16 * GIB {
        (9.5 * GIB as f64) as u64
    } else {
        (11.0 * GIB as f64) as u64
    };

    let hard_ram_cap_bytes = weights + workspace;

    let metal_wired_bytes = if target_is_720 {
        match (residency, precision) {
            (BlockResidency::Streaming, _) => (22.5 * GIB as f64) as u64,
            (BlockResidency::Resident, PrecisionMode::Q8Mixed) => (26.0 * GIB as f64) as u64,
            (BlockResidency::Resident, PrecisionMode::Bf16) => (28.5 * GIB as f64) as u64,
        }
    } else {
        match (residency, precision) {
            (BlockResidency::Streaming, _) if total_ram_bytes <= 16 * GIB => {
                (10.0 * GIB as f64) as u64
            }
            (BlockResidency::Streaming, _) => (11.0 * GIB as f64) as u64,
            (BlockResidency::Resident, PrecisionMode::Q8Mixed) => (13.5 * GIB as f64) as u64,
            (BlockResidency::Resident, PrecisionMode::Bf16) => (16.0 * GIB as f64) as u64,
        }
    };

    MemoryBudget {
        resident_weights_bytes: weights,
        runtime_workspace_bytes: workspace,
        metal_wired_bytes,
        hard_ram_cap_bytes,
    }
}

/// [`ModelFactory`] implementation for `ModelKind::Restore` (`Topaz-StarLightPrecise`).
#[derive(Debug, Clone, Copy, Default)]
pub struct RestoreFactory;

impl ModelFactory for RestoreFactory {
    fn kind(&self) -> ModelKind {
        ModelKind::Restore
    }

    fn estimate_budget(
        &self,
        entry: &ModelEntry,
        params: &Value,
        hw: &HardwareProfile,
    ) -> Result<MemoryBudget, CoreError> {
        if entry.kind != ModelKind::Restore {
            return Err(CoreError::InvalidConfig(format!(
                "RestoreFactory does not support model kind `{}`",
                entry.kind
            )));
        }

        let effective = RestoreEffectiveParams::from_json(params, Some(hw))
            .map_err(|e| CoreError::InvalidConfig(e.to_string()))?;

        Ok(estimate_restore_budget(
            effective.block_residency,
            effective.effective_precision(),
            effective.resolution_mode,
            hw.total_ram_bytes,
        ))
    }
}

/// Builds the 5-node static DAG specification for `Topaz-StarLightPrecise` (`GET /api/graph`):
/// `ffmpeg_decode` -> `vae_encode` -> `nadit_3b` -> `vae_decode` -> `ffmpeg_encode`.
pub fn build_restore_graph_spec(model_id: &str) -> ModelGraphSpec {
    let nodes = vec![
        GraphNode {
            id: NODE_FFMPEG_DECODE,
            label: "FFmpeg Decode".into(),
            stage: "ffmpeg_decode".into(),
            layer_idx: None,
            layer_type: "media_io".into(),
            num_experts: None,
            top_k: None,
        },
        GraphNode {
            id: NODE_VAE_ENCODE,
            label: "3D Causal VAE Encode".into(),
            stage: "vae_encode".into(),
            layer_idx: None,
            layer_type: "vae".into(),
            num_experts: None,
            top_k: None,
        },
        GraphNode {
            id: NODE_NADIT_3B,
            label: "NaDiT-3B (32 Blocks)".into(),
            stage: "nadit_3b".into(),
            layer_idx: None,
            layer_type: "dit".into(),
            num_experts: None,
            top_k: None,
        },
        GraphNode {
            id: NODE_VAE_DECODE,
            label: "3D Causal VAE Decode".into(),
            stage: "vae_decode".into(),
            layer_idx: None,
            layer_type: "vae".into(),
            num_experts: None,
            top_k: None,
        },
        GraphNode {
            id: NODE_FFMPEG_ENCODE,
            label: "FFmpeg Encode".into(),
            stage: "ffmpeg_encode".into(),
            layer_idx: None,
            layer_type: "media_io".into(),
            num_experts: None,
            top_k: None,
        },
    ];

    let edges = vec![
        GraphEdge {
            from: NODE_FFMPEG_DECODE,
            to: NODE_VAE_ENCODE,
            label: Some("RGB24 -> BF16 NDHWC".into()),
        },
        GraphEdge {
            from: NODE_VAE_ENCODE,
            to: NODE_NADIT_3B,
            label: Some("Latent [1, T_lat, H/8, W/8, 16]".into()),
        },
        GraphEdge {
            from: NODE_NADIT_3B,
            to: NODE_VAE_DECODE,
            label: Some("Denoised Latent".into()),
        },
        GraphEdge {
            from: NODE_VAE_DECODE,
            to: NODE_FFMPEG_ENCODE,
            label: Some("BF16 NDHWC -> RGB24".into()),
        },
    ];

    ModelGraphSpec {
        model_id: model_id.to_string(),
        arch: ArchitectureId::TopazStarLightPrecise.as_str().to_string(),
        nodes,
        edges,
    }
}
