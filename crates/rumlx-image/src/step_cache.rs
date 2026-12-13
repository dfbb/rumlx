//! Step-skipping acceleration caches for long-step diffusion denoising:
//! - [`FirstBlockStepCache`] (FBCache residual change-rate skipping, ported from
//!   `3rd/mflux/src/mflux/models/qwen21/model/qwen21_transformer/qwen_image21_transformer.py:7-50`)
//! - [`TeaStepCache`] (TeaCache timestep-embedding L2 schedule skipping, ported from
//!   `3rd/mflux/src/mflux/models/common/step_cache/step_cache.py:11-131`)
//!
//! By default, step caching is disabled for short/Turbo runs (`steps <= 8`) and activates
//! for long runs (`steps >= 12`) or whenever `step_cache_threshold` / `step_cache_ratio` is
//! explicitly provided.

use std::collections::HashSet;

use rumlx_mlx::{Dtype, MlxArray, MlxError, ops};

use crate::config::ImageError;

/// Default relative-L1 threshold for [`FirstBlockStepCache`] (matching `mflux` `0.12`).
pub const DEFAULT_FBCACHE_THRESHOLD: f32 = 0.12;

/// Minimum active step count before automatic step caching activates.
pub const STEP_CACHE_AUTO_MIN_STEPS: usize = 12;

/// Minimum active step count for [`TeaStepCache`] schedule selection (`step_cache.py:49`).
pub const TEACACHE_MIN_STEPS: usize = 10;

/// Default protected fraction at the start and end of denoising (`10%`, `step_cache.py:50`).
pub const TEACACHE_PROTECTED_FRACTION: f64 = 0.1;

/// Resolved runtime step-cache policy for a single denoising run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StepCachePolicy {
    Disabled,
    /// First-Block residual change-rate skipping (runs block 0, skips blocks `1..L` when
    /// accumulated relative L1 change stays below `threshold`).
    FirstBlock { threshold: f32 },
    /// TeaCache schedule-level whole-step output reuse for the smallest `ratio` fraction of steps.
    TeaCache { ratio: f32 },
}

impl StepCachePolicy {
    /// Resolves the step-cache policy for a run:
    /// - Explicit `step_cache_ratio` in `(0, 1)` enables `TeaCache` (if `active_steps >= 10`).
    /// - Explicit `step_cache_threshold`:
    ///   - `Some(t)` with `t <= 0.0` explicitly disables caching;
    ///   - `Some(t)` with `t > 0.0` enables `FirstBlock { threshold: t }`.
    /// - Otherwise (neither explicitly set):
    ///   - Disabled for Turbo models or `active_steps <= 8` (`< 12`);
    ///   - Auto-enabled with `FirstBlock { threshold: 0.12 }` for non-Turbo `active_steps >= 12`.
    pub fn resolve(
        active_steps: usize,
        is_turbo: bool,
        explicit_threshold: Option<f32>,
        explicit_ratio: Option<f32>,
    ) -> Result<Self, ImageError> {
        if let Some(ratio) = explicit_ratio {
            if !ratio.is_finite() || ratio <= 0.0 || ratio >= 1.0 {
                return Err(ImageError::InvalidRequest(format!(
                    "step_cache_ratio must be finite and within (0.0, 1.0), got {ratio}"
                )));
            }
            if active_steps < TEACACHE_MIN_STEPS {
                return Ok(Self::Disabled);
            }
            return Ok(Self::TeaCache { ratio });
        }

        if let Some(threshold) = explicit_threshold {
            if !threshold.is_finite() || threshold < 0.0 {
                return Err(ImageError::InvalidRequest(format!(
                    "step_cache_threshold must be finite and >= 0.0, got {threshold}"
                )));
            }
            if threshold == 0.0 || active_steps < 2 {
                return Ok(Self::Disabled);
            }
            return Ok(Self::FirstBlock { threshold });
        }

        if is_turbo || active_steps < STEP_CACHE_AUTO_MIN_STEPS {
            Ok(Self::Disabled)
        } else {
            Ok(Self::FirstBlock {
                threshold: DEFAULT_FBCACHE_THRESHOLD,
            })
        }
    }
}

/// First-Block residual change-rate cache (FBCache) for `QwenImage21Transformer`.
///
/// After executing transformer block 0 to produce `signal`, tracks the accumulated
/// relative L1 drift `mean(|signal - prev_signal|) / (mean(|signal|) + 1e-6)`. While the
/// accumulator stays below `threshold`, blocks `1..num_layers` are skipped and their residual
/// is linearly extrapolated from the last two full evaluations (`residual + k * slope`).
/// `norm_out` and `proj_out` always execute with the current step's timestep modulation.
pub struct FirstBlockStepCache {
    threshold: f32,
    hidden: Option<MlxArray>,
    prev_signal: Option<MlxArray>,
    accumulated: f32,
    residual: Option<MlxArray>,
    residual_slope: Option<MlxArray>,
    steps_since_store: usize,
    skipped_steps: usize,
    full_steps: usize,
}

impl FirstBlockStepCache {
    pub fn new(threshold: f32) -> Self {
        Self {
            threshold: threshold.max(0.0),
            hidden: None,
            prev_signal: None,
            accumulated: 0.0,
            residual: None,
            residual_slope: None,
            steps_since_store: 0,
            skipped_steps: 0,
            full_steps: 0,
        }
    }

    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    pub fn skipped_steps(&self) -> usize {
        self.skipped_steps
    }

    pub fn full_steps(&self) -> usize {
        self.full_steps
    }

    /// Evaluates whether blocks `1..num_layers` can be skipped given block 0's output `signal`.
    ///
    /// When `Ok(Some(extrapolated_hidden))` is returned, callers skip blocks `1..num_layers`
    /// and pass `extrapolated_hidden` straight into `norm_out` + `proj_out`.
    pub fn try_skip(&mut self, signal: &MlxArray) -> Result<Option<MlxArray>, MlxError> {
        let (Some(prev_sig), Some(prev_res)) = (&self.prev_signal, &self.residual) else {
            return Ok(None);
        };
        if self.threshold <= 0.0 {
            return Ok(None);
        }

        self.steps_since_store += 1;
        let sig_f32 = signal.astype(Dtype::Float32)?;
        let prev_f32 = prev_sig.astype(Dtype::Float32)?;
        let diff_mean = ops::mean(&ops::abs(&sig_f32.sub(&prev_f32)?)?, false)?;
        let sig_mean = ops::mean(&ops::abs(&sig_f32)?, false)?;
        let rel_l1 = diff_mean.item_f32()? / (sig_mean.item_f32()? + 1e-6);
        self.accumulated += rel_l1;

        if self.accumulated < self.threshold {
            let mut residual = prev_res.clone();
            if let Some(ref slope) = self.residual_slope {
                let k = MlxArray::from_f32(self.steps_since_store as f32);
                residual = residual.add(&slope.mul(&k)?)?;
            }
            let extrapolated = sig_f32.add(&residual)?.astype(signal.dtype())?;
            self.hidden = Some(extrapolated.clone());
            self.skipped_steps += 1;
            return Ok(Some(extrapolated));
        }

        self.accumulated = 0.0;
        Ok(None)
    }

    /// Records the full-pass output `hidden` (after the final transformer block) and the
    /// corresponding block-0 output `signal`.
    pub fn store(&mut self, hidden: &MlxArray, signal: &MlxArray) -> Result<(), MlxError> {
        let residual = hidden
            .astype(Dtype::Float32)?
            .sub(&signal.astype(Dtype::Float32)?)?;
        if let Some(ref prev_res) = self.residual
            && self.steps_since_store > 0
        {
            let inv = MlxArray::from_f32(1.0 / self.steps_since_store as f32);
            self.residual_slope = Some(residual.sub(prev_res)?.mul(&inv)?);
        } else {
            self.residual_slope = None;
        }
        self.residual = Some(residual);
        self.steps_since_store = 0;
        self.hidden = Some(hidden.clone());
        self.prev_signal = Some(signal.clone());
        self.full_steps += 1;
        Ok(())
    }
}

/// Schedule-level TeaCache step reuse (`3rd/mflux/src/mflux/models/common/step_cache/step_cache.py`).
///
/// Pre-selects the `ratio`-fraction of active steps with the smallest adjacent signal L2
/// distance (using `time_text_embed(sigmas)` when available, or raw `sigmas`), while
/// protecting the first and last `protected_fraction` (default `10%`) of steps.
pub struct TeaStepCache {
    skip_steps: HashSet<usize>,
    previous: Option<MlxArray>,
    skipped_steps: usize,
}

impl TeaStepCache {
    pub fn disabled() -> Self {
        Self {
            skip_steps: HashSet::new(),
            previous: None,
            skipped_steps: 0,
        }
    }

    /// Builds a `TeaStepCache` from per-step signal vectors of shape `[active_steps, D]`
    /// (e.g. precomputed `time_text_embed(sigmas)` or `[active_steps, 1]` raw sigmas).
    pub fn from_signals(
        step_indices: &[usize],
        signals: &MlxArray,
        ratio: f32,
        protected_fraction: Option<f64>,
    ) -> Result<Self, ImageError> {
        if !ratio.is_finite() || ratio <= 0.0 || ratio >= 1.0 {
            return Err(ImageError::InvalidRequest(format!(
                "step_cache_ratio must be finite and within (0.0, 1.0), got {ratio}"
            )));
        }
        let prot_frac = protected_fraction.unwrap_or(TEACACHE_PROTECTED_FRACTION);
        if !prot_frac.is_finite() || !(0.0..=0.5).contains(&prot_frac) {
            return Err(ImageError::InvalidRequest(format!(
                "protected_fraction must be within [0.0, 0.5], got {prot_frac}"
            )));
        }
        let total = step_indices.len();
        if total < TEACACHE_MIN_STEPS || (prot_frac - 0.5).abs() < 1e-12 {
            return Ok(Self::disabled());
        }

        let flat = signals
            .astype(Dtype::Float32)?
            .reshape(&[total as i32, -1])?;
        let head = flat.slice_axis(0, 0, (total - 1) as i32)?;
        let tail = flat.slice_axis(0, 1, total as i32)?;
        let diff = tail.sub(&head)?;
        let l2 = ops::sqrt(&ops::sum_axis(&ops::square(&diff)?, -1, false)?)?;
        let l2_vals = l2.to_vec_f32()?;

        // Index i compares step i with step i-1; index 0 has distance +inf (never skipped).
        let mut distances = Vec::with_capacity(total);
        distances.push(f32::INFINITY);
        distances.extend_from_slice(&l2_vals);

        let protected = ((total as f64) * prot_frac + 1e-9) as usize;
        let start = protected.max(1);
        let end = total.saturating_sub(protected);
        if start >= end {
            return Ok(Self::disabled());
        }

        let mut eligible: Vec<usize> = (start..end).collect();
        eligible.sort_by(|&a, &b| {
            distances[a]
                .partial_cmp(&distances[b])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });

        let count = ((ratio as f64 * total as f64).round() as usize).min(eligible.len());
        let skip_steps: HashSet<usize> = eligible
            .into_iter()
            .take(count)
            .map(|local_i| step_indices[local_i])
            .collect();

        Ok(Self {
            skip_steps,
            previous: None,
            skipped_steps: 0,
        })
    }

    pub fn is_active(&self) -> bool {
        !self.skip_steps.is_empty()
    }

    pub fn skip_steps(&self) -> &HashSet<usize> {
        &self.skip_steps
    }

    pub fn skipped_steps(&self) -> usize {
        self.skipped_steps
    }

    /// Returns the cached previous model output if `step_idx` is scheduled to skip.
    pub fn reuse(&mut self, step_idx: usize) -> Option<MlxArray> {
        if self.skip_steps.contains(&step_idx)
            && let Some(ref prev) = self.previous
        {
            self.skipped_steps += 1;
            return Some(prev.clone());
        }
        None
    }

    /// Stores the latest computed noise prediction for reuse on subsequent skipped steps.
    pub fn store(&mut self, output: MlxArray) {
        self.previous = Some(output);
    }
}
