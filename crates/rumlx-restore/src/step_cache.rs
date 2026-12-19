//! Tier 2 diffusion step-cache controllers for 3B NaDiT (`T2-1..T2-4`):
//!
//! - `T2-1` [`FirstBlockCache`] (`StepCacheMode::FbCache`): Block 0 residual delta relative L1
//!   gate with protected early/late windows and `max_consec <= 2`.
//! - `T2-2` [`TaylorSeerCache`] (`StepCacheMode::TaylorSeer`): Block 0 probe gate + 2nd-order
//!   finite-difference Taylor/Lagrange polynomial extrapolation of the Blocks `1..32` residual.
//! - `T2-3` [`TeaMagCache`] (`StepCacheMode::TeaCache` / `StepCacheMode::MagCache`): cumulative
//!   relative L1 drift (`TeaCache`) or magnitude-ratio decay (`MagCache`) gate.
//! - `T2-4` [`ErrorGuardedVelocityCache`] (`StepCacheMode::VelocityGuard`): `dfbb/videomod@a8d541a`
//!   protected-zone schedule gated by runtime Block 0 probe error, reusing final velocity directly
//!   while enforcing full CFG on every computed step (`cfg_cache = false`).

use rumlx_mlx::{Dtype, MlxArray, ops};

use crate::config::StepCacheMode;
use crate::dit::DitError;

/// Default relative-L1 threshold for `FirstBlockCache` (`RUMLX_RESTORE_FB_THRESH`).
pub const DEFAULT_FB_THRESH: f32 = 0.06;
/// Default relative-L1 threshold for `TaylorSeerCache` (`RUMLX_RESTORE_TAYLOR_THRESH`).
pub const DEFAULT_TAYLOR_THRESH: f32 = 0.08;
/// Default cumulative relative-L1 threshold for `TeaCache` (`RUMLX_RESTORE_TEA_THRESH`).
pub const DEFAULT_TEA_THRESH: f32 = 0.08;
/// Default cumulative magnitude-ratio threshold for `MagCache` (`RUMLX_RESTORE_MAG_THRESH`).
pub const DEFAULT_MAG_THRESH: f32 = 0.05;
/// Default relative-L1 probe threshold for `ErrorGuardedVelocityCache` (`RUMLX_RESTORE_VEL_THRESH`).
pub const DEFAULT_VEL_THRESH: f32 = 0.05;
/// Maximum consecutive cached steps permitted across all Tier 2 controllers.
pub const DEFAULT_MAX_CONSEC: usize = 2;

/// Action returned by [`StepCacheController::decide_step`] after evaluating Block 0.
#[derive(Debug)]
pub enum CacheDecision {
    /// Run Blocks `1..32` and `finish_output` normally.
    Compute,
    /// Skip Blocks `1..32`, add cached/extrapolated residual to Block 0 output, then run
    /// `finish_output`.
    ReuseResidual {
        pos_residual: MlxArray,
        neg_residual: Option<MlxArray>,
    },
    /// Skip Blocks `1..32` and `finish_output`, returning cached unpatchified velocity directly.
    ReuseVelocity {
        pos_vel: MlxArray,
        neg_vel: Option<MlxArray>,
    },
}

/// Cumulative hit/step counters tracked by a [`StepCacheController`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StepCacheStats {
    pub hits: usize,
    pub total_steps: usize,
}

/// Strategy interface for Tier 2 diffusion step-caching controllers.
pub trait StepCacheController: Send {
    /// Resets per-chunk cached activations and consecutive-hit counters at the start of a new
    /// temporal chunk while preserving cumulative [`StepCacheStats`].
    fn on_chunk_start(&mut self, chunk_idx: usize);

    /// Decides whether the current diffusion step can skip Blocks `1..32` based on Block 0's
    /// residual delta `delta0 = vid_after_b0 - vid_init`.
    fn decide_step(
        &mut self,
        step_idx: usize,
        total_steps: usize,
        delta0_pos: &MlxArray,
        delta0_neg: Option<&MlxArray>,
    ) -> Result<CacheDecision, DitError>;

    /// Records activations from a fully computed diffusion step (`Blocks 0..32` + `finish_output`).
    #[allow(clippy::too_many_arguments)]
    fn record_computed(
        &mut self,
        step_idx: usize,
        delta0_pos: &MlxArray,
        delta0_neg: Option<&MlxArray>,
        residual_pos: &MlxArray,
        residual_neg: Option<&MlxArray>,
        vel_pos: &MlxArray,
        vel_neg: Option<&MlxArray>,
    ) -> Result<(), DitError>;

    /// Returns cumulative hit and total-step statistics.
    fn stats(&self) -> StepCacheStats;
}

/// Builds the [`StepCacheController`] corresponding to `mode` (`None` for [`StepCacheMode::Off`]).
pub fn build_step_cache(mode: StepCacheMode) -> Option<Box<dyn StepCacheController>> {
    match mode {
        StepCacheMode::Off => None,
        StepCacheMode::FbCache => Some(Box::new(FirstBlockCache::from_env())),
        StepCacheMode::TaylorSeer => Some(Box::new(TaylorSeerCache::from_env())),
        StepCacheMode::TeaCache => Some(Box::new(TeaMagCache::new_tea_from_env())),
        StepCacheMode::MagCache => Some(Box::new(TeaMagCache::new_mag_from_env())),
        StepCacheMode::VelocityGuard => Some(Box::new(ErrorGuardedVelocityCache::from_env())),
    }
}

/// Computes `(early_end, late_start)` protection boundaries for residual-reuse controllers
/// (`FirstBlockCache`, `TaylorSeerCache`, `TeaMagCache`).
///
/// For `total_steps == 50`: `early_end = 10` (`step_idx <= 10` protected) and `late_start = 42`
/// (`step_idx >= 42` protected). Scales proportionally for other step counts.
pub fn standard_protection_window(total_steps: usize) -> (usize, usize) {
    if total_steps <= 2 {
        return (total_steps, 0);
    }
    let early_end = ((total_steps as f64) * 0.20).round() as usize;
    let tail_len = (((total_steps as f64) * 0.16).round() as usize).max(1);
    let late_start = total_steps.saturating_sub(tail_len);
    (early_end, late_start)
}

/// Computes `(early_end, tail_start)` protection boundaries for [`ErrorGuardedVelocityCache`]
/// matching `dfbb/videomod@a8d541a`:
/// - `warmup = max(3, steps / 5)`
/// - `early_end = warmup + 1` (steps `0..=early_end` protected)
/// - `tail_start = max(early_end + 2, steps - max(3, round(steps * 0.15)))`
pub fn velocity_guard_protection_window(total_steps: usize) -> (usize, usize) {
    let warmup = (total_steps / 5).max(3);
    let early_end = warmup + 1;
    let tail_len = (((total_steps as f64) * 0.15).round() as usize).max(3);
    let tail_start = total_steps.saturating_sub(tail_len).max(early_end + 2);
    (early_end, tail_start)
}

#[inline]
fn is_protected(step_idx: usize, early_end: usize, late_start: usize) -> bool {
    step_idx <= early_end || step_idx >= late_start
}

fn env_f32(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(default)
}

/// Relative L1 distance `mean(|curr - prev|) / (mean(|prev|) + 1e-6)` evaluated in FP32.
pub fn relative_l1(curr: &MlxArray, prev: &MlxArray) -> Result<f32, DitError> {
    let c32 = if curr.dtype() == Dtype::Float32 {
        curr.clone()
    } else {
        curr.astype(Dtype::Float32)?
    };
    let p32 = if prev.dtype() == Dtype::Float32 {
        prev.clone()
    } else {
        prev.astype(Dtype::Float32)?
    };
    let num = ops::mean(&c32.sub(&p32)?.abs()?, false)?;
    let denom = ops::mean(&p32.abs()?, false)?.add(&MlxArray::from_f32(1e-6))?;
    let ratio = num.div(&denom)?;
    Ok(ratio.item_f32()?)
}

fn mean_abs_f32(x: &MlxArray) -> Result<f32, DitError> {
    let x32 = if x.dtype() == Dtype::Float32 {
        x.clone()
    } else {
        x.astype(Dtype::Float32)?
    };
    let m = ops::mean(&x32.abs()?, false)?;
    Ok(m.item_f32()?)
}

/// Computes exact Lagrange / Newton-Taylor polynomial extrapolation weights for `target_t`
/// given up to 3 strictly increasing sample coordinates `points` (`len` in `1..=3`).
///
/// - 1 point: 0th-order constant `[1.0]`
/// - 2 points: 1st-order linear extrapolation
/// - 3 points: 2nd-order quadratic extrapolation (exact for any `a*t^2 + b*t + c`)
pub fn taylor_extrapolate_weights(points: &[f64], target_t: f64) -> Vec<f64> {
    match points {
        [] => Vec::new(),
        [_] => vec![1.0],
        [t0, t1] => {
            let denom = t1 - t0;
            if denom.abs() < 1e-12 {
                return vec![0.0, 1.0];
            }
            let w0 = (target_t - t1) / (t0 - t1);
            let w1 = (target_t - t0) / (t1 - t0);
            vec![w0, w1]
        }
        [.., t0, t1, t2] => {
            let d0 = (t0 - t1) * (t0 - t2);
            let d1 = (t1 - t0) * (t1 - t2);
            let d2 = (t2 - t0) * (t2 - t1);
            if d0.abs() < 1e-12 || d1.abs() < 1e-12 || d2.abs() < 1e-12 {
                return vec![0.0, 0.0, 1.0];
            }
            let w0 = ((target_t - t1) * (target_t - t2)) / d0;
            let w1 = ((target_t - t0) * (target_t - t2)) / d1;
            let w2 = ((target_t - t0) * (target_t - t1)) / d2;
            vec![w0, w1, w2]
        }
    }
}

/// Pure scalar 2nd-order finite-difference Taylor extrapolation over up to the last 3
/// `(step_idx, value)` samples. Exact for any quadratic polynomial `f(t) = a*t^2 + b*t + c`.
pub fn taylor_extrapolate_scalar(history: &[(usize, f64)], target_step: usize) -> f64 {
    if history.is_empty() {
        return 0.0;
    }
    let slice = if history.len() > 3 {
        &history[history.len() - 3..]
    } else {
        history
    };
    let pts: Vec<f64> = slice.iter().map(|&(s, _)| s as f64).collect();
    let weights = taylor_extrapolate_weights(&pts, target_step as f64);
    slice
        .iter()
        .zip(weights.iter())
        .map(|(&(_, v), &w)| v * w)
        .sum()
}

/// Evaluates 2nd-order finite-difference Taylor extrapolation on up to the last 3 `(step_idx, array)`
/// samples in FP32, casting back to the most recent sample's dtype.
pub fn taylor_extrapolate_array(
    history: &[(usize, MlxArray)],
    target_step: usize,
) -> Result<MlxArray, DitError> {
    if history.is_empty() {
        return Err(DitError::InvalidArg(
            "taylor_extrapolate_array requires non-empty history".into(),
        ));
    }
    let slice = if history.len() > 3 {
        &history[history.len() - 3..]
    } else {
        history
    };
    let out_dtype = slice.last().expect("non-empty").1.dtype();
    if slice.len() == 1 {
        return Ok(slice[0].1.clone());
    }
    let pts: Vec<f64> = slice.iter().map(|&(s, _)| s as f64).collect();
    let weights = taylor_extrapolate_weights(&pts, target_step as f64);

    let mut acc: Option<MlxArray> = None;
    for ((_, arr), &w) in slice.iter().zip(weights.iter()) {
        let a32 = if arr.dtype() == Dtype::Float32 {
            arr.clone()
        } else {
            arr.astype(Dtype::Float32)?
        };
        let term = a32.mul(&MlxArray::from_f32(w as f32))?;
        acc = Some(match acc {
            None => term,
            Some(prev) => prev.add(&term)?,
        });
    }
    let res = acc.expect("slice is non-empty");
    if out_dtype == Dtype::Float32 {
        Ok(res)
    } else {
        Ok(res.astype(out_dtype)?)
    }
}

/// `T2-1`: First-Block Cache (`StepCacheMode::FbCache`).
pub struct FirstBlockCache {
    threshold: f32,
    max_consec: usize,
    consec_hits: usize,
    prev_delta0_pos: Option<MlxArray>,
    prev_delta0_neg: Option<MlxArray>,
    cached_residual_pos: Option<MlxArray>,
    cached_residual_neg: Option<MlxArray>,
    stats: StepCacheStats,
}

impl FirstBlockCache {
    pub fn new(threshold: f32, max_consec: usize) -> Self {
        Self {
            threshold,
            max_consec,
            consec_hits: 0,
            prev_delta0_pos: None,
            prev_delta0_neg: None,
            cached_residual_pos: None,
            cached_residual_neg: None,
            stats: StepCacheStats::default(),
        }
    }

    pub fn from_env() -> Self {
        Self::new(
            env_f32("RUMLX_RESTORE_FB_THRESH", DEFAULT_FB_THRESH),
            DEFAULT_MAX_CONSEC,
        )
    }
}

impl StepCacheController for FirstBlockCache {
    fn on_chunk_start(&mut self, _chunk_idx: usize) {
        self.consec_hits = 0;
        self.prev_delta0_pos = None;
        self.prev_delta0_neg = None;
        self.cached_residual_pos = None;
        self.cached_residual_neg = None;
    }

    fn decide_step(
        &mut self,
        step_idx: usize,
        total_steps: usize,
        delta0_pos: &MlxArray,
        delta0_neg: Option<&MlxArray>,
    ) -> Result<CacheDecision, DitError> {
        self.stats.total_steps += 1;
        let (early_end, late_start) = standard_protection_window(total_steps);
        if is_protected(step_idx, early_end, late_start) || self.consec_hits >= self.max_consec {
            return Ok(CacheDecision::Compute);
        }

        let (Some(prev_pos), Some(res_pos)) = (&self.prev_delta0_pos, &self.cached_residual_pos)
        else {
            return Ok(CacheDecision::Compute);
        };

        let pos_err = relative_l1(delta0_pos, prev_pos)?;
        if pos_err >= self.threshold {
            return Ok(CacheDecision::Compute);
        }

        let neg_res = if let Some(d0_neg) = delta0_neg {
            let (Some(prev_neg), Some(res_neg)) =
                (&self.prev_delta0_neg, &self.cached_residual_neg)
            else {
                return Ok(CacheDecision::Compute);
            };
            let neg_err = relative_l1(d0_neg, prev_neg)?;
            if neg_err >= self.threshold {
                return Ok(CacheDecision::Compute);
            }
            Some(res_neg.clone())
        } else {
            None
        };

        self.consec_hits += 1;
        self.stats.hits += 1;
        Ok(CacheDecision::ReuseResidual {
            pos_residual: res_pos.clone(),
            neg_residual: neg_res,
        })
    }

    fn record_computed(
        &mut self,
        _step_idx: usize,
        delta0_pos: &MlxArray,
        delta0_neg: Option<&MlxArray>,
        residual_pos: &MlxArray,
        residual_neg: Option<&MlxArray>,
        _vel_pos: &MlxArray,
        _vel_neg: Option<&MlxArray>,
    ) -> Result<(), DitError> {
        self.consec_hits = 0;
        self.prev_delta0_pos = Some(delta0_pos.clone());
        self.prev_delta0_neg = delta0_neg.cloned();
        self.cached_residual_pos = Some(residual_pos.clone());
        self.cached_residual_neg = residual_neg.cloned();
        Ok(())
    }

    fn stats(&self) -> StepCacheStats {
        self.stats
    }
}

/// `T2-2`: TaylorSeer Cache (`StepCacheMode::TaylorSeer`).
pub struct TaylorSeerCache {
    threshold: f32,
    max_consec: usize,
    consec_hits: usize,
    prev_delta0_pos: Option<MlxArray>,
    prev_delta0_neg: Option<MlxArray>,
    pos_history: Vec<(usize, MlxArray)>,
    neg_history: Vec<(usize, MlxArray)>,
    stats: StepCacheStats,
}

impl TaylorSeerCache {
    pub fn new(threshold: f32, max_consec: usize) -> Self {
        Self {
            threshold,
            max_consec,
            consec_hits: 0,
            prev_delta0_pos: None,
            prev_delta0_neg: None,
            pos_history: Vec::with_capacity(3),
            neg_history: Vec::with_capacity(3),
            stats: StepCacheStats::default(),
        }
    }

    pub fn from_env() -> Self {
        Self::new(
            env_f32("RUMLX_RESTORE_TAYLOR_THRESH", DEFAULT_TAYLOR_THRESH),
            DEFAULT_MAX_CONSEC,
        )
    }
}

impl StepCacheController for TaylorSeerCache {
    fn on_chunk_start(&mut self, _chunk_idx: usize) {
        self.consec_hits = 0;
        self.prev_delta0_pos = None;
        self.prev_delta0_neg = None;
        self.pos_history.clear();
        self.neg_history.clear();
    }

    fn decide_step(
        &mut self,
        step_idx: usize,
        total_steps: usize,
        delta0_pos: &MlxArray,
        delta0_neg: Option<&MlxArray>,
    ) -> Result<CacheDecision, DitError> {
        self.stats.total_steps += 1;
        let (early_end, late_start) = standard_protection_window(total_steps);
        if is_protected(step_idx, early_end, late_start) || self.consec_hits >= self.max_consec {
            return Ok(CacheDecision::Compute);
        }

        let Some(prev_pos) = &self.prev_delta0_pos else {
            return Ok(CacheDecision::Compute);
        };
        if self.pos_history.is_empty() {
            return Ok(CacheDecision::Compute);
        }

        let pos_err = relative_l1(delta0_pos, prev_pos)?;
        if pos_err >= self.threshold {
            return Ok(CacheDecision::Compute);
        }

        let neg_res = if let Some(d0_neg) = delta0_neg {
            let Some(prev_neg) = &self.prev_delta0_neg else {
                return Ok(CacheDecision::Compute);
            };
            if self.neg_history.is_empty() {
                return Ok(CacheDecision::Compute);
            }
            let neg_err = relative_l1(d0_neg, prev_neg)?;
            if neg_err >= self.threshold {
                return Ok(CacheDecision::Compute);
            }
            Some(taylor_extrapolate_array(&self.neg_history, step_idx)?)
        } else {
            None
        };

        let pos_res = taylor_extrapolate_array(&self.pos_history, step_idx)?;
        self.consec_hits += 1;
        self.stats.hits += 1;
        Ok(CacheDecision::ReuseResidual {
            pos_residual: pos_res,
            neg_residual: neg_res,
        })
    }

    fn record_computed(
        &mut self,
        step_idx: usize,
        delta0_pos: &MlxArray,
        delta0_neg: Option<&MlxArray>,
        residual_pos: &MlxArray,
        residual_neg: Option<&MlxArray>,
        _vel_pos: &MlxArray,
        _vel_neg: Option<&MlxArray>,
    ) -> Result<(), DitError> {
        self.consec_hits = 0;
        self.prev_delta0_pos = Some(delta0_pos.clone());
        self.prev_delta0_neg = delta0_neg.cloned();

        if self.pos_history.len() == 3 {
            self.pos_history.remove(0);
        }
        self.pos_history.push((step_idx, residual_pos.clone()));

        if let Some(rn) = residual_neg {
            if self.neg_history.len() == 3 {
                self.neg_history.remove(0);
            }
            self.neg_history.push((step_idx, rn.clone()));
        } else {
            self.neg_history.clear();
        }
        Ok(())
    }

    fn stats(&self) -> StepCacheStats {
        self.stats
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DriftMetric {
    TeaCumulativeL1,
    MagRatioDecay,
}

/// `T2-3`: TeaCache (`StepCacheMode::TeaCache`) and MagCache (`StepCacheMode::MagCache`).
pub struct TeaMagCache {
    metric: DriftMetric,
    threshold: f32,
    max_consec: usize,
    consec_hits: usize,
    accum_err_pos: f32,
    accum_err_neg: f32,
    prev_delta0_pos: Option<MlxArray>,
    prev_delta0_neg: Option<MlxArray>,
    prev_mag_pos: Option<f32>,
    prev_mag_neg: Option<f32>,
    cached_residual_pos: Option<MlxArray>,
    cached_residual_neg: Option<MlxArray>,
    stats: StepCacheStats,
}

impl TeaMagCache {
    pub fn new_tea(threshold: f32, max_consec: usize) -> Self {
        Self::new(DriftMetric::TeaCumulativeL1, threshold, max_consec)
    }

    pub fn new_mag(threshold: f32, max_consec: usize) -> Self {
        Self::new(DriftMetric::MagRatioDecay, threshold, max_consec)
    }

    pub fn new_tea_from_env() -> Self {
        Self::new_tea(
            env_f32("RUMLX_RESTORE_TEA_THRESH", DEFAULT_TEA_THRESH),
            DEFAULT_MAX_CONSEC,
        )
    }

    pub fn new_mag_from_env() -> Self {
        Self::new_mag(
            env_f32("RUMLX_RESTORE_MAG_THRESH", DEFAULT_MAG_THRESH),
            DEFAULT_MAX_CONSEC,
        )
    }

    fn new(metric: DriftMetric, threshold: f32, max_consec: usize) -> Self {
        Self {
            metric,
            threshold,
            max_consec,
            consec_hits: 0,
            accum_err_pos: 0.0,
            accum_err_neg: 0.0,
            prev_delta0_pos: None,
            prev_delta0_neg: None,
            prev_mag_pos: None,
            prev_mag_neg: None,
            cached_residual_pos: None,
            cached_residual_neg: None,
            stats: StepCacheStats::default(),
        }
    }

    fn step_drift(
        &self,
        curr: &MlxArray,
        prev: &MlxArray,
        prev_mag: Option<f32>,
    ) -> Result<(f32, f32), DitError> {
        match self.metric {
            DriftMetric::TeaCumulativeL1 => {
                let err = relative_l1(curr, prev)?;
                Ok((err, 0.0))
            }
            DriftMetric::MagRatioDecay => {
                let cur_mag = mean_abs_f32(curr)?;
                let base_mag = match prev_mag {
                    Some(m) => m,
                    None => mean_abs_f32(prev)?,
                };
                let ratio = cur_mag / (base_mag + 1e-6);
                let err = (ratio - 1.0).abs();
                Ok((err, cur_mag))
            }
        }
    }
}

impl StepCacheController for TeaMagCache {
    fn on_chunk_start(&mut self, _chunk_idx: usize) {
        self.consec_hits = 0;
        self.accum_err_pos = 0.0;
        self.accum_err_neg = 0.0;
        self.prev_delta0_pos = None;
        self.prev_delta0_neg = None;
        self.prev_mag_pos = None;
        self.prev_mag_neg = None;
        self.cached_residual_pos = None;
        self.cached_residual_neg = None;
    }

    fn decide_step(
        &mut self,
        step_idx: usize,
        total_steps: usize,
        delta0_pos: &MlxArray,
        delta0_neg: Option<&MlxArray>,
    ) -> Result<CacheDecision, DitError> {
        self.stats.total_steps += 1;
        let (early_end, late_start) = standard_protection_window(total_steps);
        if is_protected(step_idx, early_end, late_start) || self.consec_hits >= self.max_consec {
            return Ok(CacheDecision::Compute);
        }

        let (Some(prev_pos), Some(res_pos)) = (&self.prev_delta0_pos, &self.cached_residual_pos)
        else {
            return Ok(CacheDecision::Compute);
        };

        let (pos_step_err, pos_mag) = self.step_drift(delta0_pos, prev_pos, self.prev_mag_pos)?;
        let next_accum_pos = self.accum_err_pos + pos_step_err;
        if next_accum_pos >= self.threshold {
            return Ok(CacheDecision::Compute);
        }

        let (neg_res, next_accum_neg, neg_mag) = if let Some(d0_neg) = delta0_neg {
            let (Some(prev_neg), Some(res_neg)) =
                (&self.prev_delta0_neg, &self.cached_residual_neg)
            else {
                return Ok(CacheDecision::Compute);
            };
            let (neg_step_err, nmag) = self.step_drift(d0_neg, prev_neg, self.prev_mag_neg)?;
            let accum_n = self.accum_err_neg + neg_step_err;
            if accum_n >= self.threshold {
                return Ok(CacheDecision::Compute);
            }
            (Some(res_neg.clone()), accum_n, Some(nmag))
        } else {
            (None, 0.0, None)
        };

        self.accum_err_pos = next_accum_pos;
        self.accum_err_neg = next_accum_neg;
        self.prev_delta0_pos = Some(delta0_pos.clone());
        if let Some(d0_neg) = delta0_neg {
            self.prev_delta0_neg = Some(d0_neg.clone());
        }
        if self.metric == DriftMetric::MagRatioDecay {
            self.prev_mag_pos = Some(pos_mag);
            self.prev_mag_neg = neg_mag;
        }
        self.consec_hits += 1;
        self.stats.hits += 1;
        Ok(CacheDecision::ReuseResidual {
            pos_residual: res_pos.clone(),
            neg_residual: neg_res,
        })
    }

    fn record_computed(
        &mut self,
        _step_idx: usize,
        delta0_pos: &MlxArray,
        delta0_neg: Option<&MlxArray>,
        residual_pos: &MlxArray,
        residual_neg: Option<&MlxArray>,
        _vel_pos: &MlxArray,
        _vel_neg: Option<&MlxArray>,
    ) -> Result<(), DitError> {
        self.consec_hits = 0;
        self.accum_err_pos = 0.0;
        self.accum_err_neg = 0.0;
        self.prev_delta0_pos = Some(delta0_pos.clone());
        self.prev_delta0_neg = delta0_neg.cloned();
        if self.metric == DriftMetric::MagRatioDecay {
            self.prev_mag_pos = Some(mean_abs_f32(delta0_pos)?);
            self.prev_mag_neg = match delta0_neg {
                Some(d) => Some(mean_abs_f32(d)?),
                None => None,
            };
        }
        self.cached_residual_pos = Some(residual_pos.clone());
        self.cached_residual_neg = residual_neg.cloned();
        Ok(())
    }

    fn stats(&self) -> StepCacheStats {
        self.stats
    }
}

/// `T2-4`: Error-Guarded Velocity Cache (`StepCacheMode::VelocityGuard`).
pub struct ErrorGuardedVelocityCache {
    threshold: f32,
    max_consec: usize,
    consec_hits: usize,
    prev_delta0_pos: Option<MlxArray>,
    prev_delta0_neg: Option<MlxArray>,
    cached_vel_pos: Option<MlxArray>,
    cached_vel_neg: Option<MlxArray>,
    stats: StepCacheStats,
}

impl ErrorGuardedVelocityCache {
    pub fn new(threshold: f32, max_consec: usize) -> Self {
        Self {
            threshold,
            max_consec,
            consec_hits: 0,
            prev_delta0_pos: None,
            prev_delta0_neg: None,
            cached_vel_pos: None,
            cached_vel_neg: None,
            stats: StepCacheStats::default(),
        }
    }

    pub fn from_env() -> Self {
        Self::new(
            env_f32("RUMLX_RESTORE_VEL_THRESH", DEFAULT_VEL_THRESH),
            DEFAULT_MAX_CONSEC,
        )
    }
}

impl StepCacheController for ErrorGuardedVelocityCache {
    fn on_chunk_start(&mut self, _chunk_idx: usize) {
        self.consec_hits = 0;
        self.prev_delta0_pos = None;
        self.prev_delta0_neg = None;
        self.cached_vel_pos = None;
        self.cached_vel_neg = None;
    }

    fn decide_step(
        &mut self,
        step_idx: usize,
        total_steps: usize,
        delta0_pos: &MlxArray,
        delta0_neg: Option<&MlxArray>,
    ) -> Result<CacheDecision, DitError> {
        self.stats.total_steps += 1;
        let (early_end, tail_start) = velocity_guard_protection_window(total_steps);
        if is_protected(step_idx, early_end, tail_start) || self.consec_hits >= self.max_consec {
            return Ok(CacheDecision::Compute);
        }

        let (Some(prev_pos), Some(vel_pos)) = (&self.prev_delta0_pos, &self.cached_vel_pos) else {
            return Ok(CacheDecision::Compute);
        };

        let pos_err = relative_l1(delta0_pos, prev_pos)?;
        if pos_err >= self.threshold {
            return Ok(CacheDecision::Compute);
        }

        let neg_vel = if let Some(d0_neg) = delta0_neg {
            let (Some(prev_neg), Some(v_neg)) = (&self.prev_delta0_neg, &self.cached_vel_neg)
            else {
                return Ok(CacheDecision::Compute);
            };
            let neg_err = relative_l1(d0_neg, prev_neg)?;
            if neg_err >= self.threshold {
                return Ok(CacheDecision::Compute);
            }
            Some(v_neg.clone())
        } else {
            None
        };

        self.consec_hits += 1;
        self.stats.hits += 1;
        Ok(CacheDecision::ReuseVelocity {
            pos_vel: vel_pos.clone(),
            neg_vel,
        })
    }

    fn record_computed(
        &mut self,
        _step_idx: usize,
        delta0_pos: &MlxArray,
        delta0_neg: Option<&MlxArray>,
        _residual_pos: &MlxArray,
        _residual_neg: Option<&MlxArray>,
        vel_pos: &MlxArray,
        vel_neg: Option<&MlxArray>,
    ) -> Result<(), DitError> {
        self.consec_hits = 0;
        self.prev_delta0_pos = Some(delta0_pos.clone());
        self.prev_delta0_neg = delta0_neg.cloned();
        self.cached_vel_pos = Some(vel_pos.clone());
        self.cached_vel_neg = vel_neg.cloned();
        Ok(())
    }

    fn stats(&self) -> StepCacheStats {
        self.stats
    }
}
