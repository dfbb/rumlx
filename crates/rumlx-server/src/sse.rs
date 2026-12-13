use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use axum::Extension;
use axum::extract::State;
use axum::response::Sse;
use axum::response::sse::{Event, KeepAlive};
use futures_util::stream::{self, Stream};
use parking_lot::Mutex;
use rumlx_core::{EngineStats, TraceSnapshot};
use serde::{Deserialize, Serialize};
use tokio::sync::watch;
use tokio::time::{Interval, MissedTickBehavior};

use crate::ShutdownToken;
use crate::routes::WorkerServerState;

/// Push cadence for `GET /api/trace/stream` (4 Hz).
pub const TRACE_STREAM_HZ: u64 = 4;

/// Tick interval corresponding to [`TRACE_STREAM_HZ`] (250 ms).
pub const TRACE_STREAM_INTERVAL: Duration = Duration::from_millis(250);

/// Serializes subscriber count transitions with `TraceRegistry::set_expert_tracing`
/// so concurrent connects/disconnects can never leave the tracing flag out of sync.
static SSE_TOGGLE_LOCK: Mutex<()> = Mutex::new(());

/// RAII drop guard maintaining the active `/api/trace/stream` subscriber count.
///
/// Enables `state.trace.set_expert_tracing(true)` when subscriber count transitions
/// above zero and disables it automatically when the last subscriber drops.
pub struct SseSubscriberGuard {
    state: Arc<WorkerServerState>,
}

impl SseSubscriberGuard {
    /// Increments `state.sse_subscribers` and activates MoE expert tracing.
    pub fn acquire(state: Arc<WorkerServerState>) -> Self {
        let _lock = SSE_TOGGLE_LOCK.lock();
        let next = state.sse_subscribers.fetch_add(1, Ordering::SeqCst) + 1;
        state.trace.set_expert_tracing(next > 0);
        tracing::debug!(subscribers = next, "SSE trace subscriber attached");
        Self { state }
    }

    /// Returns the guarded worker state.
    pub fn state(&self) -> &Arc<WorkerServerState> {
        &self.state
    }
}

impl Drop for SseSubscriberGuard {
    fn drop(&mut self) {
        let _lock = SSE_TOGGLE_LOCK.lock();
        let current = self.state.sse_subscribers.load(Ordering::SeqCst);
        let next = current.saturating_sub(1);
        self.state.sse_subscribers.store(next, Ordering::SeqCst);
        self.state.trace.set_expert_tracing(next > 0);
        tracing::debug!(subscribers = next, "SSE trace subscriber detached");
    }
}

/// JSON payload pushed over `GET /api/trace/stream`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceStreamEvent {
    /// `"snapshot"` on initial connect, `"delta"` on incremental ticks, or `"reset"` after `/api/trace/reset`.
    pub kind: String,
    /// Monotonic reset counter from [`rumlx_core::TraceRegistry`].
    pub generation: u64,
    /// Whether MoE expert readback tracing is active.
    pub expert_tracing_enabled: bool,
    /// Full cumulative node activation counts.
    pub node_counts: Vec<u64>,
    /// Incremental per-node count deltas since the previous event (`node_id -> delta`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub node_deltas: BTreeMap<usize, u64>,
    /// Full MoE expert histograms populated on `"snapshot"` and `"reset"` events.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub expert_counts: BTreeMap<usize, Vec<u64>>,
    /// Sparse MoE expert deltas populated on `"delta"` events (`node_id -> { expert_id -> delta }`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub expert_deltas: BTreeMap<usize, BTreeMap<usize, u64>>,
    /// Latest runtime throughput metrics.
    pub stats: EngineStats,
}

impl TraceStreamEvent {
    fn from_snapshot(kind: &str, snap: &TraceSnapshot, stats: EngineStats) -> Self {
        Self {
            kind: kind.to_string(),
            generation: snap.generation,
            expert_tracing_enabled: snap.expert_tracing_enabled,
            node_counts: snap.node_counts.clone(),
            node_deltas: BTreeMap::new(),
            expert_counts: snap.expert_counts.clone(),
            expert_deltas: BTreeMap::new(),
            stats,
        }
    }

    fn from_delta(
        snap: &TraceSnapshot,
        node_deltas: BTreeMap<usize, u64>,
        expert_deltas: BTreeMap<usize, BTreeMap<usize, u64>>,
        stats: EngineStats,
    ) -> Self {
        Self {
            kind: "delta".to_string(),
            generation: snap.generation,
            expert_tracing_enabled: snap.expert_tracing_enabled,
            node_counts: snap.node_counts.clone(),
            node_deltas,
            expert_counts: BTreeMap::new(),
            expert_deltas,
            stats,
        }
    }
}

struct TraceStreamState {
    guard: SseSubscriberGuard,
    interval: Interval,
    last_trace: Option<TraceSnapshot>,
    last_stats: Option<EngineStats>,
    shutdown: Option<watch::Receiver<bool>>,
}

/// Axum handler for `GET /api/trace/stream`.
pub(crate) async fn trace_stream_handler(
    State(state): State<Arc<WorkerServerState>>,
    shutdown: Option<Extension<ShutdownToken>>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    // Acquire guard synchronously before returning response headers so
    // `expert_tracing_enabled()` is guaranteed true by the time the client connects.
    let guard = SseSubscriberGuard::acquire(state);

    let mut interval = tokio::time::interval(TRACE_STREAM_INTERVAL);
    interval.set_missed_tick_behavior(MissedTickBehavior::Skip);

    let initial_state = TraceStreamState {
        guard,
        interval,
        last_trace: None,
        last_stats: None,
        shutdown: shutdown.map(|Extension(token)| token.0),
    };

    let stream = stream::unfold(initial_state, |mut st| async move {
        if is_shutdown(&st.shutdown) {
            return None;
        }

        // First yield: emit an immediate baseline snapshot.
        if st.last_trace.is_none() {
            let snap = st.guard.state().trace.snapshot();
            let stats = st.guard.state().stats_snapshot();
            let payload = TraceStreamEvent::from_snapshot("snapshot", &snap, stats.clone());
            st.last_trace = Some(snap);
            st.last_stats = Some(stats);
            st.interval.reset();

            let data = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string());
            return Some((Ok::<Event, Infallible>(Event::default().data(data)), st));
        }

        // Subsequent yields: sample at 4 Hz and serialize ONLY when counters or stats change.
        loop {
            if wait_tick_or_shutdown(&mut st.interval, &mut st.shutdown).await {
                return None;
            }

            let cur_trace = st.guard.state().trace.snapshot();
            let cur_stats = st.guard.state().stats_snapshot();

            let prev_trace = st.last_trace.as_ref();
            let reset_occurred = prev_trace.is_some_and(|p| p.generation != cur_trace.generation);

            if reset_occurred {
                let payload = TraceStreamEvent::from_snapshot("reset", &cur_trace, cur_stats.clone());
                st.last_trace = Some(cur_trace);
                st.last_stats = Some(cur_stats);
                let data = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string());
                return Some((Ok::<Event, Infallible>(Event::default().data(data)), st));
            }

            let (node_deltas, expert_deltas) = match prev_trace {
                Some(prev) => compute_deltas(prev, &cur_trace),
                None => (BTreeMap::new(), BTreeMap::new()),
            };
            let stats_changed = st.last_stats.as_ref() != Some(&cur_stats);

            if !node_deltas.is_empty() || !expert_deltas.is_empty() || stats_changed {
                let payload = TraceStreamEvent::from_delta(
                    &cur_trace,
                    node_deltas,
                    expert_deltas,
                    cur_stats.clone(),
                );
                st.last_trace = Some(cur_trace);
                st.last_stats = Some(cur_stats);
                let data = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string());
                return Some((Ok::<Event, Infallible>(Event::default().data(data)), st));
            }
        }
    });

    Sse::new(stream).keep_alive(
        KeepAlive::new()
            .interval(TRACE_STREAM_INTERVAL)
            .text("keep-alive"),
    )
}

fn is_shutdown(shutdown: &Option<watch::Receiver<bool>>) -> bool {
    shutdown.as_ref().is_some_and(|rx| *rx.borrow())
}

async fn wait_tick_or_shutdown(
    interval: &mut Interval,
    shutdown: &mut Option<watch::Receiver<bool>>,
) -> bool {
    loop {
        let Some(rx) = shutdown.as_mut() else {
            interval.tick().await;
            return false;
        };

        if *rx.borrow_and_update() {
            return true;
        }

        enum Step {
            Shutdown,
            SenderClosed,
            Tick,
            ChangedFalse,
        }

        let step = tokio::select! {
            biased;
            res = rx.changed() => {
                match res {
                    Ok(()) => {
                        if *rx.borrow() {
                            Step::Shutdown
                        } else {
                            Step::ChangedFalse
                        }
                    }
                    Err(_) => {
                        if *rx.borrow() {
                            Step::Shutdown
                        } else {
                            Step::SenderClosed
                        }
                    }
                }
            }
            _ = interval.tick() => Step::Tick,
        };

        match step {
            Step::Shutdown => return true,
            Step::Tick => return false,
            Step::ChangedFalse => continue,
            Step::SenderClosed => {
                *shutdown = None;
                interval.tick().await;
                return false;
            }
        }
    }
}

fn compute_deltas(
    prev: &TraceSnapshot,
    cur: &TraceSnapshot,
) -> (BTreeMap<usize, u64>, BTreeMap<usize, BTreeMap<usize, u64>>) {
    let mut node_deltas = BTreeMap::new();
    for (id, &val) in cur.node_counts.iter().enumerate() {
        let before = prev.node_counts.get(id).copied().unwrap_or(0);
        if val > before {
            node_deltas.insert(id, val - before);
        }
    }

    let mut expert_deltas = BTreeMap::new();
    for (&node_id, cur_hist) in &cur.expert_counts {
        let prev_hist = prev.expert_counts.get(&node_id);
        let mut per_node = BTreeMap::new();
        for (expert_id, &val) in cur_hist.iter().enumerate() {
            let before = prev_hist
                .and_then(|hist| hist.get(expert_id))
                .copied()
                .unwrap_or(0);
            if val > before {
                per_node.insert(expert_id, val - before);
            }
        }
        if !per_node.is_empty() {
            expert_deltas.insert(node_id, per_node);
        }
    }

    (node_deltas, expert_deltas)
}
