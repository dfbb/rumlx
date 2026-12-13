//! Measured `tok/ms` [`BatchPolicy`] and cross-cohort [`ParkMemory`] for Lightning MTP.
//!
//! Aligned 1-to-1 with `3rd/omlx/omlx/patches/mlx_lm_mtp/batch_policy.py`:
//! - Calibrates ordinary batched decode baseline `score(0)` in `tok/ms` (2 warmup + 3 measured).
//! - Measures pooled conditional prefix acceptance and per-depth cycle cost in `tok/ms`.
//! - Automatically parks MTP after **4 consecutive clear losses (`score(best) < 0.9 * score(0)`)**
//!   or **16 marginal losses (`score(best) <= 1.03 * score(0)`)**.
//! - [`ParkMemory`] remembers parking verdicts across cohort reshapes on a single model clock
//!   with exponential backoff `128..=4096` decode steps, clearing contradicted verdicts once
//!   MTP holds up for 32 measured decisions.

use std::collections::{HashMap, VecDeque};

/// Clear-loss fraction of ordinary decode throughput (`tok/ms`) triggering fast park after 4 steps.
pub const CLEAR_LOSS_THRESHOLD: f64 = 0.9;
/// Marginal-loss threshold (`<= 1.03x` ordinary decode for 16 consecutive steps).
pub const MARGINAL_LOSS_THRESHOLD: f64 = 1.03;
/// Initial per-position acceptance probability prior.
pub const PRIOR_ACCEPTANCE: f64 = 0.8;
/// Minimum exponential backoff cooldown steps when parking MTP (`128`).
pub const PARK_COOLDOWN_MIN: usize = 128;
/// Maximum exponential backoff cooldown steps when parking MTP (`4096`).
pub const PARK_COOLDOWN_MAX: usize = 4096;
/// Clear-loss consecutive streak required to park immediately.
pub const CLEAR_LOSS_STREAK_LIMIT: usize = 4;
/// Marginal-loss consecutive streak required to park.
pub const MARGINAL_LOSS_STREAK_LIMIT: usize = 16;
/// Measured MTP decisions without parking required to retire prior park verdicts.
pub const HELD_UP_DECISIONS: usize = 32;

fn median_f64(values: &VecDeque<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = values.iter().copied().collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

/// Whole-cohort adaptive draft depth and auto-parking controller for Lightning MTP.
#[derive(Debug, Clone)]
pub struct BatchPolicy {
    uids: Vec<u64>,
    max_depth: usize,
    cur: usize,
    fixed: bool,
    standard: VecDeque<f64>,
    standard_warmup: usize,
    costs: HashMap<usize, VecDeque<f64>>,
    acceptance: Vec<f64>,
    reached: Vec<usize>,
    losing: usize,
    clear_losing: usize,
    cooldown: usize,
    remaining: usize,
    decisions: usize,
    elapsed_ms: f64,
    last_probe_ms: f64,
    last_seen: HashMap<usize, f64>,
}

impl BatchPolicy {
    pub fn new(uids: Vec<u64>, max_depth: usize, fixed: bool) -> Self {
        let max_depth = max_depth.max(1);
        Self {
            uids,
            max_depth,
            cur: max_depth,
            fixed,
            standard: VecDeque::with_capacity(8),
            standard_warmup: 2,
            costs: HashMap::new(),
            acceptance: vec![PRIOR_ACCEPTANCE; max_depth],
            reached: vec![0; max_depth],
            losing: 0,
            clear_losing: 0,
            cooldown: PARK_COOLDOWN_MIN,
            remaining: 0,
            decisions: 0,
            elapsed_ms: 0.0,
            last_probe_ms: 0.0,
            last_seen: HashMap::new(),
        }
    }

    pub fn uids(&self) -> &[u64] {
        &self.uids
    }

    pub fn batch_rows(&self) -> usize {
        self.uids.len()
    }

    pub fn cur_depth(&self) -> usize {
        self.cur
    }

    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    pub fn is_fixed(&self) -> bool {
        self.fixed
    }

    pub fn remaining_park_steps(&self) -> usize {
        self.remaining
    }

    pub fn cooldown(&self) -> usize {
        self.cooldown
    }

    pub fn clear_losing_streak(&self) -> usize {
        self.clear_losing
    }

    pub fn losing_streak(&self) -> usize {
        self.losing
    }

    /// Returns `true` when the cohort should run an ordinary (non-MTP) decode step
    /// either to calibrate `score(0)` or while parked during cooldown.
    pub fn needs_standard(&self) -> bool {
        if self.fixed {
            return false;
        }
        self.standard_warmup > 0 || self.standard.len() < 3 || self.remaining > 0
    }

    /// Records the measured cycle wall time (ms) of an ordinary batched decode step.
    pub fn observe_standard(&mut self, milliseconds: Option<f64>) {
        if let Some(ms) = milliseconds {
            if self.standard_warmup > 0 {
                self.standard_warmup -= 1;
            } else {
                if self.standard.len() == 8 {
                    self.standard.pop_front();
                }
                self.standard.push_back(ms.max(1e-6));
            }
        }
        if self.remaining > 0 {
            self.remaining -= 1;
            if self.remaining == 0 {
                self.costs.clear();
                self.last_seen.clear();
                self.acceptance = vec![PRIOR_ACCEPTANCE; self.max_depth];
                self.reached = vec![0; self.max_depth];
                self.cur = self.max_depth;
                self.losing = 0;
                self.clear_losing = 0;
            }
        }
    }

    /// Expected whole-batch throughput in `tok/ms` for `depth` (`0` = ordinary decode).
    pub fn score(&self, depth: usize) -> f64 {
        let rows = self.uids.len().max(1) as f64;
        if depth == 0 {
            if self.standard.is_empty() {
                return 0.0;
            }
            return rows / median_f64(&self.standard);
        }
        let Some(costs) = self.costs.get(&depth) else {
            return 0.0;
        };
        if costs.is_empty() {
            return 0.0;
        }
        let mut expected = 1.0;
        let mut reach = 1.0;
        for &p in self.acceptance.iter().take(depth) {
            reach *= p;
            expected += reach;
        }
        rows * expected / median_f64(costs)
    }

    /// Updates pooled acceptance statistics and cycle timing for an MTP verify round.
    pub fn observe_mtp(
        &mut self,
        depth: usize,
        accepted: &[usize],
        milliseconds: Option<f64>,
        stable: bool,
    ) {
        let depth_clamped = depth.min(self.max_depth);
        for pos in 0..depth_clamped {
            let reached = accepted.iter().filter(|&&c| c >= pos).count();
            if reached == 0 {
                break;
            }
            let passed = accepted.iter().filter(|&&c| c > pos).count();
            let rate = (passed as f64) / (reached as f64);
            self.reached[pos] += 1;
            let weight = (1.0 / (self.reached[pos] + 1) as f64).max(0.08);
            self.acceptance[pos] += weight * (rate - self.acceptance[pos]);
        }

        let Some(ms) = milliseconds else {
            return;
        };
        if self.fixed {
            return;
        }
        self.elapsed_ms += ms;
        if !stable || depth_clamped == 0 {
            return;
        }

        let entry = self
            .costs
            .entry(depth_clamped)
            .or_insert_with(|| VecDeque::with_capacity(8));
        if entry.len() == 8 {
            entry.pop_front();
        }
        entry.push_back(ms.max(1e-6));
        self.last_seen.insert(depth_clamped, self.elapsed_ms);

        // Sweep uncalibrated depths from max_depth down to 1 until each has 3 samples.
        for d in (1..=self.max_depth).rev() {
            if self.costs.get(&d).map_or(0, VecDeque::len) < 3 {
                self.cur = d;
                return;
            }
        }

        self.decisions += 1;
        let mut best = 1usize;
        let mut best_score = self.score(1);
        for d in 2..=self.max_depth {
            let sc = self.score(d);
            if sc > best_score {
                best = d;
                best_score = sc;
            }
        }
        if best_score > self.score(self.cur) * MARGINAL_LOSS_THRESHOLD {
            self.cur = best;
        }

        let std_score = self.score(0);
        if best_score <= std_score * MARGINAL_LOSS_THRESHOLD {
            self.losing += 1;
        } else {
            self.losing = 0;
        }
        if best_score < std_score * CLEAR_LOSS_THRESHOLD {
            self.clear_losing += 1;
        } else {
            self.clear_losing = 0;
        }

        // Periodically refresh stale alternative depths.
        if self.elapsed_ms - self.last_probe_ms >= 1000.0
            && let Some((&rival, &seen_at)) = self
                .last_seen
                .iter()
                .min_by(|a, b| a.1.total_cmp(b.1))
        {
            let stale = self.elapsed_ms - seen_at;
            if rival != self.cur && (self.score(rival) * 1.15 >= best_score || stale >= 5000.0) {
                self.cur = rival;
                self.last_probe_ms = self.elapsed_ms;
            }
        }
    }

    /// Returns `true` when MTP should be parked and fall back to ordinary decode.
    pub fn should_park(&self) -> bool {
        !self.fixed
            && (self.losing >= MARGINAL_LOSS_STREAK_LIMIT
                || self.clear_losing >= CLEAR_LOSS_STREAK_LIMIT)
    }

    /// Parks MTP for `self.cooldown` steps and doubles `self.cooldown` up to `4096`.
    pub fn park(&mut self) {
        let cd = self.cooldown;
        self.start_parked(cd, None);
        self.standard_warmup = 2;
        self.losing = 0;
        self.clear_losing = 0;
    }

    /// Enters parked state for `cooldown` decode steps with optional explicit `next_cooldown`.
    pub fn start_parked(&mut self, cooldown: usize, next_cooldown: Option<usize>) {
        self.remaining = cooldown;
        self.cooldown = next_cooldown
            .unwrap_or_else(|| cooldown.saturating_mul(2).min(PARK_COOLDOWN_MAX))
            .clamp(PARK_COOLDOWN_MIN, PARK_COOLDOWN_MAX);
        self.decisions = 0;
    }

    /// Whether MTP held up long enough in this cohort to clear prior park verdicts.
    pub fn held_up(&self) -> bool {
        !self.fixed && self.decisions >= HELD_UP_DECISIONS
    }
}

/// Model-scoped parking verdict memory that outlives individual cohorts with exponential
/// backoff `128..=4096`.
#[derive(Debug, Clone, Default)]
pub struct ParkMemory {
    clock: u64,
    /// `row_count -> (park_until_clock, next_cooldown_steps)`
    verdicts: HashMap<usize, (u64, usize)>,
}

impl ParkMemory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clock(&self) -> u64 {
        self.clock
    }

    /// Advances the model-wide decode clock by 1 batched step (ordinary or MTP).
    pub fn tick(&mut self) {
        self.clock = self.clock.saturating_add(1);
    }

    /// Seeds a newly created cohort policy from any applicable parking verdict at `k <= rows`.
    pub fn seed(&self, policy: &mut BatchPolicy) {
        if policy.is_fixed() {
            return;
        }
        let rows = policy.batch_rows();
        let mut max_until: Option<u64> = None;
        let mut max_cooldown: Option<usize> = None;
        for (&k, &(until, next_cd)) in &self.verdicts {
            if k <= rows {
                max_until = Some(max_until.map_or(until, |u| u.max(until)));
                max_cooldown = Some(max_cooldown.map_or(next_cd, |c| c.max(next_cd)));
            }
        }
        let (Some(until), Some(cooldown)) = (max_until, max_cooldown) else {
            return;
        };
        if until > self.clock {
            policy.start_parked((until - self.clock) as usize, Some(cooldown));
        } else {
            policy.cooldown = cooldown.clamp(PARK_COOLDOWN_MIN, PARK_COOLDOWN_MAX);
        }
    }

    /// Records a parking verdict after `policy.park()` was called.
    pub fn record_park(&mut self, policy: &BatchPolicy) {
        self.verdicts.insert(
            policy.batch_rows(),
            (
                self.clock.saturating_add(policy.remaining_park_steps() as u64),
                policy.cooldown(),
            ),
        );
    }

    /// Clears contradicted verdicts at `k <= rows` when a cohort retires after holding up.
    pub fn record_retired(&mut self, policy: &BatchPolicy) {
        if policy.held_up() {
            let rows = policy.batch_rows();
            self.verdicts.retain(|&k, _| k > rows);
        }
    }
}
