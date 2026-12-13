use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

/// Single static node in a model's execution DAG (served by `GET /api/graph`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphNode {
    pub id: usize,
    pub label: String,
    pub stage: String,
    pub layer_idx: Option<usize>,
    pub layer_type: String,
    pub num_experts: Option<usize>,
    pub top_k: Option<usize>,
}

/// Directed data-flow edge between two [`GraphNode`]s.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphEdge {
    pub from: usize,
    pub to: usize,
    pub label: Option<String>,
}

/// Immutable static model architecture graph generated once at model load.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelGraphSpec {
    pub model_id: String,
    pub arch: String,
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<GraphEdge>,
}

/// Point-in-time snapshot of node activation and MoE expert histograms.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceSnapshot {
    pub node_counts: Vec<u64>,
    pub expert_counts: BTreeMap<usize, Vec<u64>>,
    pub expert_tracing_enabled: bool,
    pub generation: u64,
}

/// Zero-overhead CPU-only activation and MoE expert histogram registry.
///
/// Hot-path operations (`inc_node`, `record_experts`) perform lock-free
/// `Ordering::Relaxed` atomic increments into contiguous slices with zero GPU
/// synchronization barriers and zero per-layer timing overhead.
pub struct TraceRegistry {
    spec: ModelGraphSpec,
    node_counts: Box<[AtomicU64]>,
    expert_counts: Box<[Option<Box<[AtomicU64]>>]>,
    expert_tracing: AtomicBool,
    generation: AtomicU64,
}

impl TraceRegistry {
    /// Builds a counter registry sized to `spec.nodes`.
    ///
    /// Expert tracing defaults to `false` until an SSE monitor attaches.
    pub fn new(spec: ModelGraphSpec) -> Self {
        let len = spec
            .nodes
            .iter()
            .map(|n| n.id.saturating_add(1))
            .max()
            .unwrap_or(0);

        let node_counts: Box<[AtomicU64]> = (0..len).map(|_| AtomicU64::new(0)).collect();
        let mut expert_slots: Vec<Option<Box<[AtomicU64]>>> = (0..len).map(|_| None).collect();

        for node in &spec.nodes {
            if let Some(num_experts) = node.num_experts
                && num_experts > 0
            {
                let hist: Box<[AtomicU64]> =
                    (0..num_experts).map(|_| AtomicU64::new(0)).collect();
                expert_slots[node.id] = Some(hist);
            }
        }

        Self {
            spec,
            node_counts,
            expert_counts: expert_slots.into_boxed_slice(),
            expert_tracing: AtomicBool::new(false),
            generation: AtomicU64::new(0),
        }
    }

    /// Returns the immutable static architecture specification.
    pub fn spec(&self) -> &ModelGraphSpec {
        &self.spec
    }

    /// Increments the activation count of `node_id` by 1 (`Ordering::Relaxed`).
    #[inline]
    pub fn inc_node(&self, node_id: usize) {
        if let Some(counter) = self.node_counts.get(node_id) {
            counter.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Increments the activation count of `node_id` by `delta` (`Ordering::Relaxed`).
    #[inline]
    pub fn inc_node_by(&self, node_id: usize, delta: u64) {
        if let Some(counter) = self.node_counts.get(node_id) {
            counter.fetch_add(delta, Ordering::Relaxed);
        }
    }

    /// Records post-eval CPU top-k expert indices into the MoE histogram for `node_id`.
    ///
    /// Callers in GPU hot paths should gate device-to-host readback behind
    /// [`Self::expert_tracing_enabled`] so no readback occurs when unmonitored.
    #[inline]
    pub fn record_experts(&self, node_id: usize, expert_ids: &[u32]) {
        if let Some(Some(hist)) = self.expert_counts.get(node_id) {
            for &expert_id in expert_ids {
                if let Some(slot) = hist.get(expert_id as usize) {
                    slot.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    /// Enables or disables MoE expert readback tracing (toggled by SSE subscribers).
    #[inline]
    pub fn set_expert_tracing(&self, enabled: bool) {
        self.expert_tracing.store(enabled, Ordering::Relaxed);
    }

    /// Returns whether MoE expert tracing is currently active.
    #[inline]
    pub fn expert_tracing_enabled(&self) -> bool {
        self.expert_tracing.load(Ordering::Relaxed)
    }

    /// Captures a JSON-serializable snapshot of all counters.
    pub fn snapshot(&self) -> TraceSnapshot {
        let node_counts = self
            .node_counts
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .collect();

        let mut expert_counts = BTreeMap::new();
        for (node_id, slot) in self.expert_counts.iter().enumerate() {
            if let Some(hist) = slot {
                let counts = hist.iter().map(|c| c.load(Ordering::Relaxed)).collect();
                expert_counts.insert(node_id, counts);
            }
        }

        TraceSnapshot {
            node_counts,
            expert_counts,
            expert_tracing_enabled: self.expert_tracing_enabled(),
            generation: self.generation.load(Ordering::Relaxed),
        }
    }

    /// Resets all node and MoE expert counters to zero and advances `generation`.
    pub fn reset(&self) {
        for counter in self.node_counts.iter() {
            counter.store(0, Ordering::Relaxed);
        }
        for slot in self.expert_counts.iter().flatten() {
            for counter in slot.iter() {
                counter.store(0, Ordering::Relaxed);
            }
        }
        self.generation.fetch_add(1, Ordering::Relaxed);
    }
}
