use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::discovery::ModelEntry;
use crate::memory::{HardwareProfile, MemoryBudget};
use crate::model_kind::{CoreError, ModelKind};
use crate::trace::{ModelGraphSpec, TraceRegistry};

/// Runtime throughput and cumulative usage metrics exposed by `GET /api/stats`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EngineStats {
    pub model_id: String,
    pub kind: Option<ModelKind>,
    pub requests_completed: u64,
    pub requests_active: u64,

    // LLM throughput metrics
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_tok_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_tok_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<f64>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp_acceptance_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefix_cache_hit_rate: Option<f64>,

    // Image metrics
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps_per_sec: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_generation_secs: Option<f64>,
    pub total_images: u64,

    // TTS / ASR metrics
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rtf: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_speedup: Option<f64>,
    pub total_audio_secs: f64,

    // Video metrics
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sec_per_clip: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sec_per_dit_step: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effective_fps: Option<f64>,
    pub total_clips: u64,

    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

/// Long-running job progress snapshot exposed by `GET /api/progress`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProgressSnapshot {
    pub active: bool,
    pub stage: String,
    pub step: usize,
    pub total_steps: usize,
    pub fraction: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    pub elapsed_secs: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eta_secs: Option<f64>,
}

impl ProgressSnapshot {
    pub fn idle() -> Self {
        Self::default()
    }

    pub fn in_progress(
        stage: impl Into<String>,
        step: usize,
        total_steps: usize,
        message: Option<String>,
    ) -> Self {
        let fraction = if total_steps > 0 {
            (step as f32 / total_steps as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self {
            active: true,
            stage: stage.into(),
            step,
            total_steps,
            fraction,
            message,
            elapsed_secs: 0.0,
            eta_secs: None,
        }
    }
}

/// Lifecycle state tracked by the control plane for each model/modality slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "lowercase")]
pub enum WorkerStatus {
    Stopped,
    Starting {
        pid: u32,
        port: u16,
    },
    Running {
        pid: u32,
        port: u16,
    },
    Crashed {
        exit_code: Option<i32>,
        signal: Option<i32>,
        stderr_tail: String,
    },
}

/// Modality-specific factory responsible for accurate runtime memory budget
/// estimation prior to spawning a worker process.
pub trait ModelFactory: Send + Sync {
    /// Modality handled by this factory.
    fn kind(&self) -> ModelKind;

    /// Returns whether this factory can instantiate `entry`.
    fn supports(&self, entry: &ModelEntry) -> bool {
        entry.kind == self.kind()
    }

    /// Computes exact runtime RAM & Metal wired budgets for `entry` under the
    /// frozen `effective_params` JSON and current [`HardwareProfile`].
    fn estimate_budget(
        &self,
        entry: &ModelEntry,
        params: &Value,
        hw: &HardwareProfile,
    ) -> Result<MemoryBudget, CoreError>;
}

/// Shared lifecycle & observability interface implemented by modality worker engines.
#[async_trait]
pub trait WorkerEngine: Send + Sync {
    fn kind(&self) -> ModelKind;
    fn entry(&self) -> &ModelEntry;
    fn graph_spec(&self) -> &ModelGraphSpec;
    fn trace_registry(&self) -> Arc<TraceRegistry>;
    fn stats(&self) -> EngineStats;

    fn progress(&self) -> ProgressSnapshot {
        ProgressSnapshot::idle()
    }

    fn cancel(&self) {}

    async fn health_check(&self) -> Result<(), CoreError> {
        Ok(())
    }

    async fn shutdown(&self) -> Result<(), CoreError> {
        Ok(())
    }
}
