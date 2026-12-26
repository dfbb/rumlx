//! Adaptive draft-depth control (`DepthController`), zero-leak `StopSequenceMatcher`,
//! and prefill/decode `DecodeFairnessGate`.

#[allow(unused_imports)]
use super::*;

// ============================================================================
// 2. Adaptive DepthController (P1-5 + generic cost-model policy)
// ============================================================================

#[derive(Debug, Clone)]
enum DepthPolicy {
    /// EWMA acceptance-rate policy with low-acceptance parking cooldown (Qwen4 MTP).
    Ewma {
        ewma_accept_rate: f64,
        zero_streak: usize,
        parked_rounds_remaining: usize,
        park_cooldown: usize,
    },
    /// Per-position conditional acceptance + measured round-latency cost model
    /// (`E[tokens(d)] / T(d)`) for generic speculative models (DSpark / Inkling Small MTP).
    CostModel {
        cond_p: Vec<f64>,
        cost_ms: Vec<f64>,
        samples: Vec<u32>,
        rounds: usize,
        last_full_accept: bool,
    },
}

/// Unified adaptive speculative draft depth controller.
///
/// - [`Self::new`] constructs the EWMA + low-acceptance parking policy mirroring
///   `3rd/omlx/omlx/mlx_lm_mtp/batch_generator.py`.
/// - [`Self::new_generic`] constructs the per-position conditional acceptance + measured
///   round-cost policy inspired by `3rd/omlx/omlx/speculative/dflash/depth.py`.
#[derive(Debug, Clone)]
pub struct DepthController {
    max_draft: usize,
    current_depth: usize,
    policy: DepthPolicy,
}

impl DepthController {
    pub fn new(max_draft: usize) -> Self {
        let m = max_draft.clamp(1, 8);
        Self {
            max_draft: m,
            current_depth: m,
            policy: DepthPolicy::Ewma {
                ewma_accept_rate: 0.65,
                zero_streak: 0,
                parked_rounds_remaining: 0,
                park_cooldown: 8,
            },
        }
    }

    /// Constructs a generic cost-model depth controller maximizing `E[tokens(d)] / T(d)`.
    pub fn new_generic(max_draft: usize) -> Self {
        let m = max_draft.clamp(1, 16);
        let default_priors = [0.65, 0.58, 0.52, 0.48, 0.44, 0.40, 0.36, 0.32];
        let mut cond_p = Vec::with_capacity(m);
        for j in 0..m {
            cond_p.push(default_priors[j.min(default_priors.len() - 1)]);
        }
        Self {
            max_draft: m,
            current_depth: m,
            policy: DepthPolicy::CostModel {
                cond_p,
                cost_ms: vec![0.0; m + 1],
                samples: vec![0; m + 1],
                rounds: 0,
                last_full_accept: false,
            },
        }
    }

    pub fn is_parked(&self) -> bool {
        matches!(
            self.policy,
            DepthPolicy::Ewma {
                parked_rounds_remaining,
                ..
            } if parked_rounds_remaining > 0
        )
    }

    pub fn ewma_accept_rate(&self) -> f64 {
        match &self.policy {
            DepthPolicy::Ewma {
                ewma_accept_rate, ..
            } => *ewma_accept_rate,
            DepthPolicy::CostModel { cond_p, .. } => cond_p.first().copied().unwrap_or(0.0),
        }
    }

    /// Returns `0` while parked (caller performs 1-token standard decode and calls
    /// [`Self::tick_parked`]); otherwise returns `1..=max_draft`.
    pub fn recommended_depth(&self) -> usize {
        self.recommended_depth_limited(self.max_draft)
    }

    /// Returns the recommended draft depth capped to `limit`.
    pub fn recommended_depth_limited(&self, limit: usize) -> usize {
        match &self.policy {
            DepthPolicy::Ewma {
                parked_rounds_remaining,
                ..
            } => {
                if *parked_rounds_remaining > 0 || limit == 0 {
                    0
                } else {
                    self.current_depth.clamp(1, self.max_draft).min(limit)
                }
            }
            DepthPolicy::CostModel {
                cond_p,
                cost_ms,
                samples,
                rounds,
                last_full_accept,
            } => {
                let max_d = self.max_draft.min(limit);
                if max_d <= 1 || *rounds == 0 {
                    return max_d;
                }
                let mut unit_ms = 1.0f64;
                for d in 1..=self.max_draft {
                    if samples[d] > 0 && cost_ms[d] > 0.0 {
                        unit_ms = cost_ms[d] / (1.0 + 0.25 * (d as f64));
                        break;
                    }
                }
                let mut best_d = 1usize;
                let mut best_tps = -1.0f64;
                let mut survival = 1.0f64;
                let mut expected = 1.0f64;
                for d in 1..=max_d {
                    survival *= cond_p[d - 1];
                    expected += survival;
                    let t_ms = if samples[d] > 0 && cost_ms[d] > 0.0 {
                        cost_ms[d]
                    } else {
                        unit_ms * (1.0 + 0.25 * (d as f64))
                    };
                    let tps = expected / t_ms.max(1e-3);
                    if tps > best_tps {
                        best_tps = tps;
                        best_d = d;
                    }
                }
                if *last_full_accept && best_d < max_d {
                    return (best_d + 1).min(max_d);
                }
                if rounds.is_multiple_of(12) && best_d < max_d && samples[best_d + 1] == 0 {
                    return (best_d + 1).min(max_d);
                }
                best_d
            }
        }
    }

    /// Advances parked cooldown by 1 single-token decode step; re-enables probing at depth 1
    /// once cooldown expires.
    pub fn tick_parked(&mut self) {
        if let DepthPolicy::Ewma {
            zero_streak,
            parked_rounds_remaining,
            ..
        } = &mut self.policy
            && *parked_rounds_remaining > 0
        {
            *parked_rounds_remaining -= 1;
            if *parked_rounds_remaining == 0 {
                self.current_depth = 1;
                *zero_streak = 0;
            }
        }
    }

    /// Updates depth policy after observing one speculative round (`drafted` proposed, `accepted` kept).
    pub fn record_round(&mut self, drafted: usize, accepted: usize) {
        self.record_round_timed(drafted, accepted, 0.0);
    }

    /// Updates depth policy with measured round latency `cycle_ms` (used by [`Self::new_generic`]).
    pub fn record_round_timed(&mut self, drafted: usize, accepted: usize, cycle_ms: f64) {
        if drafted == 0 {
            return;
        }
        match &mut self.policy {
            DepthPolicy::Ewma {
                ewma_accept_rate,
                zero_streak,
                parked_rounds_remaining,
                park_cooldown,
            } => {
                let rate = (accepted as f64) / (drafted as f64);
                *ewma_accept_rate = 0.75 * *ewma_accept_rate + 0.25 * rate;

                if accepted == 0 {
                    *zero_streak += 1;
                    if *zero_streak >= 6 && self.current_depth <= 1 {
                        *parked_rounds_remaining = *park_cooldown;
                    } else if *zero_streak >= 3 && self.current_depth > 1 {
                        self.current_depth = (self.current_depth / 2).max(1);
                    }
                } else {
                    *zero_streak = 0;
                    if (accepted == drafted || *ewma_accept_rate >= 0.70)
                        && self.current_depth < self.max_draft
                    {
                        self.current_depth = (self.current_depth + 1).min(self.max_draft);
                    } else if *ewma_accept_rate < 0.30 && self.current_depth > 1 {
                        self.current_depth = (self.current_depth - 1).max(1);
                    }
                }
            }
            DepthPolicy::CostModel {
                cond_p,
                cost_ms,
                samples,
                rounds,
                last_full_accept,
            } => {
                if drafted > self.max_draft {
                    return;
                }
                *rounds += 1;
                let alpha_p = 0.25;
                for j in 0..accepted.min(self.max_draft) {
                    cond_p[j] = (1.0 - alpha_p) * cond_p[j] + alpha_p * 1.0;
                }
                if accepted < drafted && accepted < self.max_draft {
                    cond_p[accepted] *= 1.0 - alpha_p;
                }
                *last_full_accept = accepted >= drafted;
                if cycle_ms > 0.0 {
                    let n = samples[drafted];
                    if n == 0 {
                        cost_ms[drafted] = cycle_ms;
                    } else {
                        let w = (1.0 / ((n + 1) as f64)).max(0.20);
                        cost_ms[drafted] = (1.0 - w) * cost_ms[drafted] + w * cycle_ms;
                    }
                    samples[drafted] = n.saturating_add(1);
                }
            }
        }
    }
}

// `ContextCopy` (upgraded to `ContextCopy-15` in `crate::speculative::context_copy`)
// is re-exported above for backward compatibility.

// ============================================================================
// 3. Zero-Leak StopSequenceMatcher (P2-8) & DecodeFairnessGate (P1-11)
// ============================================================================

/// Bounded tail-window stop-sequence matcher (P2-8).
///
/// Holds at most `max_stop_len - 1` trailing bytes (char-boundary aligned) so that:
/// 1. A matched stop sequence is truncated strictly BEFORE the stop string and NEVER leaked
///    into downstream SSE deltas — even when the stop string spans multiple BPE tokens.
/// 2. Internal buffer size is strictly `O(max_stop_len)` instead of growing unboundedly over
///    long generations.
#[derive(Debug, Clone)]
pub struct StopSequenceMatcher {
    stop_sequences: Vec<String>,
    max_stop_len: usize,
    pending: String,
    stopped: bool,
}

impl StopSequenceMatcher {
    pub fn new(stop_sequences: Vec<String>) -> Self {
        let filtered: Vec<String> = stop_sequences
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        let max_stop_len = filtered.iter().map(String::len).max().unwrap_or(0);
        Self {
            stop_sequences: filtered,
            max_stop_len,
            pending: String::new(),
            stopped: false,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.stop_sequences.is_empty()
    }

    /// Pushes decoded text `chunk`, returning `(safe_text_to_emit, matched_stop)`.
    pub fn push(&mut self, chunk: &str) -> (String, bool) {
        if self.stopped {
            return (String::new(), true);
        }
        if self.stop_sequences.is_empty() {
            return (chunk.to_string(), false);
        }
        if chunk.is_empty() {
            return (String::new(), false);
        }
        self.pending.push_str(chunk);

        // Find the earliest match across all configured stop sequences.
        let mut earliest: Option<usize> = None;
        for stop in &self.stop_sequences {
            if let Some(pos) = self.pending.find(stop.as_str()) {
                earliest = Some(match earliest {
                    Some(prev) => prev.min(pos),
                    None => pos,
                });
            }
        }
        if let Some(hit_idx) = earliest {
            let safe = self.pending[..hit_idx].to_string();
            self.pending.clear();
            self.stopped = true;
            return (safe, true);
        }

        // Hold ONLY the longest tail suffix (`<= max_stop_len - 1`) that could begin a stop string.
        let mut hold = 0usize;
        let max_hold = self.pending.len().min(self.max_stop_len.saturating_sub(1));
        for stop in &self.stop_sequences {
            let cap = max_hold.min(stop.len().saturating_sub(1));
            for sz in (1..=cap).rev() {
                if self.pending.is_char_boundary(self.pending.len() - sz)
                    && stop.starts_with(&self.pending[self.pending.len() - sz..])
                {
                    hold = hold.max(sz);
                    break;
                }
            }
        }
        let emit_len = self.pending.len() - hold;
        if emit_len == 0 {
            return (String::new(), false);
        }
        let safe = self.pending[..emit_len].to_string();
        self.pending.drain(..emit_len);
        (safe, false)
    }

    /// Flushes any held tail bytes at EOS (if no stop sequence matched).
    pub fn finish(&mut self) -> String {
        if self.stopped {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

/// Debt-based Decode Fairness scheduler gate (P1-11, mirroring `forward_fairness.py`).
///
/// Prevents long chunked prefills from starving active decode streams while avoiding
/// starvation of incoming prefills under steady decode load.
#[derive(Debug, Clone)]
pub struct DecodeFairnessGate {
    prefill_debt_ms: f64,
    last_decode_at: Option<Instant>,
    stall_target_ms: f64,
    fair_share: f64,
}

impl Default for DecodeFairnessGate {
    fn default() -> Self {
        Self::new(500.0, 0.5)
    }
}

impl DecodeFairnessGate {
    pub fn new(stall_target_ms: f64, fair_share: f64) -> Self {
        Self {
            prefill_debt_ms: 0.0,
            last_decode_at: None,
            stall_target_ms: stall_target_ms.max(10.0),
            fair_share: fair_share.clamp(0.1, 0.9),
        }
    }

    pub fn prefill_debt_ms(&self) -> f64 {
        self.prefill_debt_ms
    }

    /// Returns `true` if the next GPU tick should run a decode step rather than a prefill chunk.
    pub fn should_prefer_decode(&self, has_running: bool, has_prefill: bool) -> bool {
        if !has_running {
            return false;
        }
        if !has_prefill {
            return true;
        }
        if let Some(last) = self.last_decode_at
            && last.elapsed().as_secs_f64() * 1000.0 >= self.stall_target_ms
        {
            return true;
        }
        self.prefill_debt_ms > 0.0
    }

    pub fn record_prefill(&mut self, elapsed_ms: f64) {
        self.prefill_debt_ms += elapsed_ms.max(0.0) * self.fair_share;
    }

    pub fn record_decode(&mut self, elapsed_ms: f64) {
        let credit = elapsed_ms.max(0.0) * (1.0 - self.fair_share);
        self.prefill_debt_ms = (self.prefill_debt_ms - credit).max(0.0);
        self.last_decode_at = Some(Instant::now());
    }
}

