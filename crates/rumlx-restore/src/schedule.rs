//! Flow-matching schedule, `timestep_transform`, latent condition noise, CFG combination,
//! Euler velocity lerp step, temporal chunking/blending, deterministic BF16 Gaussian noise
//! generation, and safetensors noise dump/load utilities for Topaz StarLightPrecise (SLP26).
//!
//! All mathematical formulas strictly mirror `dfbb/videomod@a8d541a` (`videomod_mac_slp26.py`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::Path;

use rumlx_mlx::{Dtype, MlxArray, MlxError, ops};
use safetensors::SafeTensors;
use safetensors::tensor::TensorView;
use thiserror::Error;

/// Default number of discrete diffusion training timesteps (`T = 1000.0`).
pub const DEFAULT_NUM_TRAIN_TIMESTEPS: f32 = 1000.0;

/// Errors returned by diffusion schedule, blending, and noise I/O operations.
#[derive(Debug, Error)]
pub enum ScheduleError {
    #[error("invalid schedule argument: {0}")]
    InvalidArg(String),

    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),

    #[error("safetensors error: {0}")]
    Safetensors(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("MLX error: {0}")]
    Mlx(#[from] MlxError),
}

/// Generates `steps` uniformly spaced trailing timesteps from `num_train_timesteps` down to
/// `num_train_timesteps / steps` (strictly matching `slp26.py:1461-1464` with `shift = 1.0`).
///
/// For `num_train_timesteps = 1000, steps = 50`, yields `[1000.0, 980.0, ..., 20.0]`.
/// Returns an empty `Vec` if `steps == 0`.
pub fn uniform_trailing_timesteps(num_train_timesteps: usize, steps: usize) -> Vec<f32> {
    if steps == 0 {
        return Vec::new();
    }
    let cap = num_train_timesteps as f32;
    let denom = steps as f32;
    (0..steps)
        .map(|i| {
            let u = ((steps - i) as f32) / denom;
            cap * u
        })
        .collect()
}

/// Resolution- and frame-count-dependent flow-matching timestep shift (`slp26.py:1465-1470`).
///
/// - `shape = (t, h, w)` (for diffusion steps: chunk latent `(T, H, W)`; for `latent_condition_noise`:
///   spatial + channel `(H, W, 16)` matching `condition.shape[1:]`).
/// - `frames = (t - 1) * 4 + 1`, `hp = h * 8`, `wp = w * 8`.
/// - Uses `video_shift` when `frames > 1` else `image_shift`.
pub fn timestep_transform(t: f32, shape: (usize, usize, usize), num_train_timesteps: f32) -> f32 {
    let (t_dim, h_dim, w_dim) = shape;
    let frames = (t_dim as f64 - 1.0) * 4.0 + 1.0;
    let hp = (h_dim as f64) * 8.0;
    let wp = (w_dim as f64) * 8.0;
    let image_shift = hp * wp * 2.237_955_729_166_666_7e-6 + 0.853_333_333_333_333_3;
    let video_shift = frames * hp * wp * 3.048_613_929_385_321e-8 + 0.926_076_233_883_807_3;
    let shift = if frames > 1.0 {
        video_shift
    } else {
        image_shift
    };
    let cap = num_train_timesteps as f64;
    if cap == 0.0 {
        return 0.0;
    }
    let u = (t as f64) / cap;
    (cap * shift * u / (1.0 + (shift - 1.0) * u)) as f32
}

/// Applies StarLightPrecise SR condition noise augmentation (`slp26.py:1472-1477`).
///
/// Expects `cond`, `base_noise`, and `aug_noise` to share 4D `THWC` shape `[T, H, W, C]`
/// (typically `C = 16`). Computes:
/// - `strength = timestep_transform(noise_scale * 1000.0, (H, W, C), 1000.0) / 1000.0`
/// - `out = (1.0 - strength) * cond + strength * (0.1 * base_noise + 0.05 * aug_noise)`
///
/// Linear combination runs in `Float32` and returns the same dtype as `cond` (e.g. `BFloat16`).
pub fn latent_condition_noise(
    cond: &MlxArray,
    base_noise: &MlxArray,
    aug_noise: &MlxArray,
    noise_scale: f32,
) -> Result<MlxArray, ScheduleError> {
    let cond_shape = cond.shape();
    if cond_shape.len() != 4 {
        return Err(ScheduleError::ShapeMismatch(format!(
            "latent_condition_noise expects 4D THWC condition tensor, got shape {cond_shape:?}"
        )));
    }
    if base_noise.shape() != cond_shape {
        return Err(ScheduleError::ShapeMismatch(format!(
            "base_noise shape {:?} does not match cond shape {cond_shape:?}",
            base_noise.shape()
        )));
    }
    if aug_noise.shape() != cond_shape {
        return Err(ScheduleError::ShapeMismatch(format!(
            "aug_noise shape {:?} does not match cond shape {cond_shape:?}",
            aug_noise.shape()
        )));
    }

    let h = usize::try_from(cond_shape[1]).map_err(|_| {
        ScheduleError::InvalidArg(format!("negative H dimension in {cond_shape:?}"))
    })?;
    let w = usize::try_from(cond_shape[2]).map_err(|_| {
        ScheduleError::InvalidArg(format!("negative W dimension in {cond_shape:?}"))
    })?;
    let c = usize::try_from(cond_shape[3]).map_err(|_| {
        ScheduleError::InvalidArg(format!("negative C dimension in {cond_shape:?}"))
    })?;

    let strength = timestep_transform(noise_scale * 1000.0, (h, w, c), 1000.0) / 1000.0;
    let out_dtype = cond.dtype();

    let cond_f32 = to_f32(cond)?;
    let base_f32 = to_f32(base_noise)?;
    let aug_f32 = to_f32(aug_noise)?;

    let s_cond = MlxArray::from_f32(1.0 - strength);
    let s_noise = MlxArray::from_f32(strength);
    let c_base = MlxArray::from_f32(0.1);
    let c_aug = MlxArray::from_f32(0.05);

    let noise_mix = base_f32.mul(&c_base)?.add(&aug_f32.mul(&c_aug)?)?;
    let out_f32 = cond_f32.mul(&s_cond)?.add(&noise_mix.mul(&s_noise)?)?;
    cast_from_f32(&out_f32, out_dtype)
}

/// Classifier-free guidance linear combination (`slp26.py:1471`):
/// `v_neg + cfg_scale * (v_pos - v_neg)`.
///
/// Computes in `Float32` and returns `v_pos.dtype()`.
pub fn cfg_combine(
    v_neg: &MlxArray,
    v_pos: &MlxArray,
    cfg_scale: f32,
) -> Result<MlxArray, ScheduleError> {
    if v_neg.shape() != v_pos.shape() {
        return Err(ScheduleError::ShapeMismatch(format!(
            "cfg_combine shape mismatch: v_neg {:?} vs v_pos {:?}",
            v_neg.shape(),
            v_pos.shape()
        )));
    }
    let out_dtype = v_pos.dtype();
    let neg_f32 = to_f32(v_neg)?;
    let pos_f32 = to_f32(v_pos)?;
    let delta = pos_f32.sub(&neg_f32)?;
    let scale = MlxArray::from_f32(cfg_scale);
    let guided_f32 = neg_f32.add(&delta.mul(&scale)?)?;
    cast_from_f32(&guided_f32, out_dtype)
}

/// CFG combination when reusing a cached `(v_pos - v_neg)` delta under opt-in `--cfg-cache`
/// (`slp26.py:2181`): `v_pos + (cfg_scale - 1.0) * cfg_delta`.
pub fn cfg_combine_cached(
    v_pos: &MlxArray,
    cfg_delta: &MlxArray,
    cfg_scale: f32,
) -> Result<MlxArray, ScheduleError> {
    if v_pos.shape() != cfg_delta.shape() {
        return Err(ScheduleError::ShapeMismatch(format!(
            "cfg_combine_cached shape mismatch: v_pos {:?} vs cfg_delta {:?}",
            v_pos.shape(),
            cfg_delta.shape()
        )));
    }
    let out_dtype = v_pos.dtype();
    let pos_f32 = to_f32(v_pos)?;
    let delta_f32 = to_f32(cfg_delta)?;
    let scale = MlxArray::from_f32(cfg_scale - 1.0);
    let guided_f32 = pos_f32.add(&delta_f32.mul(&scale)?)?;
    cast_from_f32(&guided_f32, out_dtype)
}

/// Flow-matching Euler velocity lerp step (`slp26.py:1478`):
/// `x_{next} = x_t + ((next_t - t) / num_train_timesteps) * v`.
///
/// Computes in `Float32` to avoid BF16 scalar truncation of `dt = (next_t - t) / T` and
/// returns `x_t.dtype()`.
pub fn euler_v_lerp_step(
    x_t: &MlxArray,
    v: &MlxArray,
    t: f32,
    next_t: f32,
    num_train_timesteps: f32,
) -> Result<MlxArray, ScheduleError> {
    if !num_train_timesteps.is_finite() || num_train_timesteps <= 0.0 {
        return Err(ScheduleError::InvalidArg(format!(
            "num_train_timesteps must be finite and > 0, got {num_train_timesteps}"
        )));
    }
    if x_t.shape() != v.shape() {
        return Err(ScheduleError::ShapeMismatch(format!(
            "euler_v_lerp_step shape mismatch: x_t {:?} vs v {:?}",
            x_t.shape(),
            v.shape()
        )));
    }
    let out_dtype = x_t.dtype();
    let dt = ((next_t as f64 - t as f64) / (num_train_timesteps as f64)) as f32;
    let x_f32 = to_f32(x_t)?;
    let v_f32 = to_f32(v)?;
    let dt_arr = MlxArray::from_f32(dt);
    let next_f32 = x_f32.add(&v_f32.mul(&dt_arr)?)?;
    cast_from_f32(&next_f32, out_dtype)
}

/// Splits a latent timeline of length `total_t` into overlapping `(start, end)` chunks
/// (`slp26.py:1875-1893`).
///
/// Panics if `chunk_size == 0` or `overlap >= chunk_size`.
pub fn temporal_chunks(total_t: usize, chunk_size: usize, overlap: usize) -> Vec<(usize, usize)> {
    assert!(chunk_size > 0, "chunk_size must be > 0");
    assert!(
        overlap < chunk_size,
        "overlap ({overlap}) must be < chunk_size ({chunk_size})"
    );
    if total_t == 0 {
        return Vec::new();
    }
    let step = chunk_size - overlap;
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < total_t {
        let end = total_t.min(start + chunk_size);
        chunks.push((start, end));
        if end == total_t {
            break;
        }
        start += step;
    }
    chunks
}

/// Cosine-ramp temporal blending weights for a single chunk (`slp26.py:1936-1954`).
///
/// - Starts as all `1.0` of length `length`.
/// - When `left_ramp = min(left_overlap, length) > 1`, multiplies the prefix `0..left_ramp`
///   by `0.5 - 0.5 * cos(linspace(0, pi, left_ramp))`.
/// - When `right_ramp = min(right_overlap, length) > 1`, multiplies the suffix
///   `(length - right_ramp)..length` by the reversed ramp (`linspace(pi, 0, right_ramp)`).
pub fn temporal_weights(length: usize, left_overlap: usize, right_overlap: usize) -> Vec<f32> {
    let mut weights = vec![1.0f32; length];
    let left_ramp = left_overlap.min(length);
    if left_ramp > 1 {
        let denom = (left_ramp - 1) as f64;
        for (i, slot) in weights.iter_mut().take(left_ramp).enumerate() {
            let theta = std::f64::consts::PI * (i as f64) / denom;
            let ramp = (0.5 - 0.5 * theta.cos()) as f32;
            *slot *= ramp;
        }
    }
    let right_ramp = right_overlap.min(length);
    if right_ramp > 1 {
        let denom = (right_ramp - 1) as f64;
        let offset = length - right_ramp;
        for i in 0..right_ramp {
            let rev_i = right_ramp - 1 - i;
            let theta = std::f64::consts::PI * (rev_i as f64) / denom;
            let ramp = (0.5 - 0.5 * theta.cos()) as f32;
            weights[offset + i] *= ramp;
        }
    }
    weights
}

/// Streaming `O(chunk_size)` FP32 cosine-ramp temporal blender for overlapping 4D `THWC` chunks.
///
/// Shared by [`blend_temporal_chunks`] and `RestorePipeline` so offline tests and live streaming
/// execution traverse the exact same overlap weighting, accumulation, and eviction logic.
pub struct RollingTemporalBlender {
    total_t: usize,
    chunks: Vec<(usize, usize)>,
    chunks_pushed: usize,
    blend_start: usize,
    finalized_count: usize,
    acc: VecDeque<MlxArray>,
    wsum: VecDeque<f32>,
    out_dtype: Option<Dtype>,
    frame_spatial: Option<(i32, i32, i32)>,
}

impl RollingTemporalBlender {
    /// Creates a new rolling blender for `total_t` latent frames partitioned into ordered spans.
    pub fn new(total_t: usize, chunks: Vec<(usize, usize)>) -> Result<Self, ScheduleError> {
        if chunks.is_empty() {
            return Err(ScheduleError::InvalidArg(
                "RollingTemporalBlender requires at least one chunk".into(),
            ));
        }
        if total_t == 0 {
            return Err(ScheduleError::InvalidArg(
                "RollingTemporalBlender requires total_t > 0".into(),
            ));
        }
        let mut prev_start = 0usize;
        for (idx, &(start, end)) in chunks.iter().enumerate() {
            if start >= end || end > total_t {
                return Err(ScheduleError::InvalidArg(format!(
                    "invalid chunk {idx} span ({start}, {end}) for total_t={total_t}"
                )));
            }
            if idx > 0 && start < prev_start {
                return Err(ScheduleError::InvalidArg(format!(
                    "chunks must be ordered by start index (chunk {idx} start {start} < prev {prev_start})"
                )));
            }
            prev_start = start;
        }
        Ok(Self {
            total_t,
            chunks,
            chunks_pushed: 0,
            blend_start: 0,
            finalized_count: 0,
            acc: VecDeque::new(),
            wsum: VecDeque::new(),
            out_dtype: None,
            frame_spatial: None,
        })
    }

    /// Accumulates `chunk_thwc` for `chunk_idx` using cosine-ramp overlap weights and drains
    /// every finalized `[1, H, W, C]` frame that no subsequent chunk can modify.
    pub fn push_chunk(
        &mut self,
        chunk_idx: usize,
        chunk_thwc: &MlxArray,
    ) -> Result<Vec<MlxArray>, ScheduleError> {
        if chunk_idx != self.chunks_pushed || chunk_idx >= self.chunks.len() {
            return Err(ScheduleError::InvalidArg(format!(
                "out-of-sequence chunk_idx {chunk_idx} (expected {}, total {})",
                self.chunks_pushed,
                self.chunks.len()
            )));
        }
        let (c_start, c_end) = self.chunks[chunk_idx];
        let c_len = c_end - c_start;
        let shape = chunk_thwc.shape();
        if shape.len() != 4 {
            return Err(ScheduleError::ShapeMismatch(format!(
                "RollingTemporalBlender expects 4D THWC tensors, got shape {shape:?}"
            )));
        }
        let (h, w, c) = match self.frame_spatial {
            Some(spatial) => spatial,
            None => {
                let spatial = (shape[1], shape[2], shape[3]);
                self.frame_spatial = Some(spatial);
                self.out_dtype = Some(chunk_thwc.dtype());
                spatial
            }
        };
        let expected_shape = [c_len as i32, h, w, c];
        if shape.as_slice() != expected_shape.as_slice() {
            return Err(ScheduleError::ShapeMismatch(format!(
                "chunk {chunk_idx} shape {shape:?} does not match expected {expected_shape:?}"
            )));
        }
        let out_dtype = self.out_dtype.expect("out_dtype initialized with spatial");

        let left_overlap = if chunk_idx > 0 {
            self.chunks[chunk_idx - 1].1.saturating_sub(c_start)
        } else {
            0
        };
        let right_overlap = if chunk_idx + 1 < self.chunks.len() {
            c_end.saturating_sub(self.chunks[chunk_idx + 1].0)
        } else {
            0
        };
        let weights = temporal_weights(c_len, left_overlap, right_overlap);

        for (local_i, &weight) in weights.iter().enumerate() {
            let t = c_start + local_i;
            let offset = t.checked_sub(self.blend_start).ok_or_else(|| {
                ScheduleError::InvalidArg(format!(
                    "rolling blend index underflow: t={t}, blend_start={}",
                    self.blend_start
                ))
            })?;
            let frame = chunk_thwc.slice_axis(0, local_i as i32, (local_i + 1) as i32)?;
            let frame_f32 = to_f32(&frame)?;
            let weighted = frame_f32.mul(&MlxArray::from_f32(weight))?;

            if offset < self.acc.len() {
                self.acc[offset] = self.acc[offset].add(&weighted)?;
                self.wsum[offset] += weight;
            } else if offset == self.acc.len() {
                self.acc.push_back(weighted);
                self.wsum.push_back(weight);
            } else {
                return Err(ScheduleError::InvalidArg(format!(
                    "non-contiguous rolling blend offset {offset} (len={})",
                    self.acc.len()
                )));
            }
        }

        let is_last_chunk = chunk_idx + 1 == self.chunks.len();
        let finalized_end = if is_last_chunk {
            self.total_t
        } else {
            self.chunks[chunk_idx + 1].0
        };
        let finalize_count = finalized_end.saturating_sub(self.blend_start);
        let mut finalized = Vec::with_capacity(finalize_count);
        for _ in 0..finalize_count {
            let acc = self.acc.pop_front().ok_or_else(|| {
                ScheduleError::InvalidArg("rolling blend accumulator underflow".into())
            })?;
            let wsum = self.wsum.pop_front().ok_or_else(|| {
                ScheduleError::InvalidArg("rolling blend weight underflow".into())
            })?;
            let denom = MlxArray::from_f32(wsum.max(f32::EPSILON));
            let frame = cast_from_f32(&acc.div(&denom)?, out_dtype)?.contiguous()?;
            finalized.push(frame);
        }
        self.blend_start = finalized_end;
        self.chunks_pushed += 1;
        self.finalized_count += finalized.len();
        Ok(finalized)
    }

    /// Evaluates any unfinalized overlap accumulator tensors so upstream chunk tensors can be freed.
    pub fn eval_pending(&self) -> Result<(), ScheduleError> {
        if !self.acc.is_empty() {
            let refs: Vec<&MlxArray> = self.acc.iter().collect();
            rumlx_mlx::eval(&refs)?;
        }
        Ok(())
    }

    /// Returns the number of unfinalized overlap frames currently held in the rolling window.
    pub fn pending_len(&self) -> usize {
        self.acc.len()
    }

    /// Returns `true` when no unfinalized overlap frames remain buffered.
    pub fn is_empty(&self) -> bool {
        self.acc.is_empty()
    }

    /// Returns the total number of finalized frames drained so far.
    pub fn finalized_count(&self) -> usize {
        self.finalized_count
    }

    /// Verifies all scheduled chunks were pushed and all `total_t` frames were drained.
    pub fn finish(self) -> Result<(), ScheduleError> {
        if self.chunks_pushed != self.chunks.len()
            || !self.acc.is_empty()
            || self.finalized_count != self.total_t
        {
            return Err(ScheduleError::InvalidArg(format!(
                "rolling blend incomplete: chunks={}/{}, finalized={}/{}, pending={}",
                self.chunks_pushed,
                self.chunks.len(),
                self.finalized_count,
                self.total_t,
                self.acc.len()
            )));
        }
        Ok(())
    }
}

/// Merges overlapping 4D `THWC` chunk outputs along temporal axis `0` using cosine-ramp weights
/// (`slp26.py:1957-1985`).
///
/// Left/right overlap widths are inferred directly from adjacent chunk spans `(start, end)`.
/// Executes through [`RollingTemporalBlender`] so tests and streaming inference share one path.
pub fn blend_temporal_chunks(
    chunks: &[(usize, usize, MlxArray)],
    total_t: usize,
) -> Result<MlxArray, ScheduleError> {
    let spans: Vec<(usize, usize)> = chunks.iter().map(|(s, e, _)| (*s, *e)).collect();
    if chunks.is_empty() {
        return Err(ScheduleError::InvalidArg(
            "blend_temporal_chunks requires at least one chunk".into(),
        ));
    }
    if total_t == 0 {
        return Err(ScheduleError::InvalidArg(
            "blend_temporal_chunks requires total_t > 0".into(),
        ));
    }
    let first_shape = chunks[0].2.shape();
    if first_shape.len() != 4 {
        return Err(ScheduleError::ShapeMismatch(format!(
            "blend_temporal_chunks expects 4D THWC tensors, got shape {first_shape:?}"
        )));
    }
    if chunks.len() == 1 && chunks[0].0 == 0 && chunks[0].1 == total_t {
        if first_shape[0] as usize != total_t {
            return Err(ScheduleError::ShapeMismatch(format!(
                "chunk 0 shape {first_shape:?} does not match total_t={total_t}"
            )));
        }
        return Ok(chunks[0].2.clone());
    }

    let mut blender = RollingTemporalBlender::new(total_t, spans)?;
    let mut frames = Vec::with_capacity(total_t);
    for (idx, (_, _, arr)) in chunks.iter().enumerate() {
        frames.extend(blender.push_chunk(idx, arr)?);
    }
    blender.finish()?;
    let refs: Vec<&MlxArray> = frames.iter().collect();
    Ok(ops::concatenate(&refs, 0)?)
}

/// Computes negative-branch skip indices for opt-in user parameter `--cfg-cache`
/// (`slp26.py:1988-2047`).
///
/// Note: `--cfg-cache` is a user speed/quality tradeoff parameter (off by default) and is NOT
/// enabled during lossless optimization benchmarks.
pub fn cfg_cache_skip_steps(steps: usize, skip_both: &HashSet<usize>) -> HashSet<usize> {
    if steps < 8 {
        return HashSet::new();
    }
    let warmup = 3usize.max(steps / 5);

    if skip_both.is_empty() {
        let late_start = ((steps as f64) * 0.6) as usize;
        let mut skips = HashSet::new();
        let mut since_full = 0usize;
        for idx in warmup..(steps - 1) {
            let max_consec = if idx >= late_start { 2 } else { 1 };
            if since_full < max_consec {
                skips.insert(idx);
                since_full += 1;
            } else {
                since_full = 0;
            }
        }
        return skips;
    }

    let early_end = warmup + 1;
    let tail_keep = 3usize.max(((steps as f64) * 0.15).round_ties_even() as usize);
    let tail_start = (early_end + 2).max(steps.saturating_sub(tail_keep));
    let tail_len = steps.saturating_sub(tail_start);

    let computed: Vec<usize> = (0..steps).filter(|idx| !skip_both.contains(idx)).collect();
    if computed.len() <= warmup {
        return HashSet::new();
    }

    let last_computed = *computed.last().unwrap();
    let mut skip_neg = HashSet::new();
    for (offset, &idx) in computed[warmup..].iter().enumerate() {
        if idx < tail_start {
            if offset % 2 == 0 {
                skip_neg.insert(idx);
            }
        } else if tail_len <= 4 || offset % 2 == 0 || idx == last_computed {
            skip_neg.insert(idx);
        }
    }
    skip_neg
}

/// Generates deterministic standard-normal `N(0, 1)` Gaussian noise cast to `Dtype::BFloat16`.
///
/// Uses MLX's explicit `random_key` derived via SplitMix64 mixing of `(seed, draw_index)` and
/// samples in `Float32` before casting to `BFloat16` to avoid tail quantization bias.
/// Per-chunk sampling resets `seed` and draws `draw_index = 0` (`base_noise`) then
/// `draw_index = 1` (`aug_noise`), matching `slp26.py:2087,2256`.
pub fn sample_gaussian_bf16(
    shape: &[i32],
    seed: u64,
    draw_index: u64,
) -> Result<MlxArray, ScheduleError> {
    if shape.is_empty() || shape.iter().any(|&d| d <= 0) {
        return Err(ScheduleError::InvalidArg(format!(
            "sample_gaussian_bf16 requires non-empty positive shape, got {shape:?}"
        )));
    }
    let key = ops::random_key(derive_noise_seed(seed, draw_index))?;
    let f32_noise = ops::random_normal(shape, Dtype::Float32, 0.0, 1.0, Some(&key))?;
    Ok(f32_noise.astype(Dtype::BFloat16)?)
}

/// Samples a temporal chunk's `(base_noise, aug_noise)` pair in `Dtype::BFloat16` by resetting
/// the PRNG to `seed` (drawing `draw_index = 0` then `draw_index = 1`).
///
/// When `shared_noise` is `true`, draws `[1, H, W, C]` and broadcasts along axis `0` to
/// `[T, H, W, C]` matching `slp26.py:2088-2106`.
pub fn sample_chunk_noises_bf16(
    shape: &[i32],
    seed: u64,
    shared_noise: bool,
) -> Result<(MlxArray, MlxArray), ScheduleError> {
    if shape.len() != 4 || shape.iter().any(|&d| d <= 0) {
        return Err(ScheduleError::InvalidArg(format!(
            "sample_chunk_noises_bf16 expects 4D positive THWC shape, got {shape:?}"
        )));
    }
    if shared_noise {
        let single_frame = [1, shape[1], shape[2], shape[3]];
        let base_1 = sample_gaussian_bf16(&single_frame, seed, 0)?;
        let aug_1 = sample_gaussian_bf16(&single_frame, seed, 1)?;
        let base = ops::broadcast_to(&base_1, shape)?.contiguous()?;
        let aug = ops::broadcast_to(&aug_1, shape)?.contiguous()?;
        Ok((base, aug))
    } else {
        let base = sample_gaussian_bf16(shape, seed, 0)?;
        let aug = sample_gaussian_bf16(shape, seed, 1)?;
        Ok((base, aug))
    }
}

/// Single-scalar GPU finite guard (`slp26.py:2190-2204`): reduces `isfinite(a).all()` across all
/// provided tensors on GPU and synchronizes only 1 boolean scalar (also serving as step-level
/// command-queue backpressure).
pub fn check_step_finite(arrays: &[&MlxArray]) -> Result<bool, ScheduleError> {
    if arrays.is_empty() {
        return Ok(true);
    }
    let mut combined: Option<MlxArray> = None;
    for arr in arrays {
        let ok = ops::all(&ops::isfinite(arr)?, false)?;
        combined = Some(match combined {
            None => ok,
            Some(prev) => ops::logical_and(&prev, &ok)?,
        });
    }
    Ok(combined.unwrap().item_bool()?)
}

/// Serializes named noise tensors (e.g. `chunk_{i}_base`, `chunk_{i}_aug`) to a `.safetensors`
/// file in pure Rust using atomic temporary-file commit (`allow_overwrite = true`), supporting
/// `BFloat16`, `Float32`, `Float16`, `Int32`, `Int64`, and `UInt8`.
pub fn dump_noise_safetensors(
    path: &Path,
    tensors: &[(&str, &MlxArray)],
) -> Result<(), ScheduleError> {
    dump_noise_safetensors_checked(path, tensors, true)
}

/// Serializes named noise tensors (e.g. `chunk_{i}_base`, `chunk_{i}_aug`) to a `.safetensors`
/// file atomically via [`crate::config::write_bytes_atomic`].
///
/// When `allow_overwrite == false`, commits exclusively without overwriting an existing file
/// (returning `ScheduleError::Io` with `ErrorKind::AlreadyExists` on collision).
pub fn dump_noise_safetensors_checked(
    path: &Path,
    tensors: &[(&str, &MlxArray)],
    allow_overwrite: bool,
) -> Result<(), ScheduleError> {
    struct OwnedTensor {
        name: String,
        dtype: safetensors::Dtype,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    let mut owned = Vec::with_capacity(tensors.len());
    for &(name, arr) in tensors {
        let shape: Vec<usize> = arr
            .shape()
            .into_iter()
            .map(|d| {
                usize::try_from(d).map_err(|_| {
                    ScheduleError::InvalidArg(format!("tensor `{name}` has negative dimension {d}"))
                })
            })
            .collect::<Result<_, _>>()?;

        let (st_dtype, bytes) = match arr.dtype() {
            Dtype::BFloat16 => {
                let vals = arr.to_vec_bf16()?;
                (
                    safetensors::Dtype::BF16,
                    bytemuck::cast_slice::<_, u8>(&vals).to_vec(),
                )
            }
            Dtype::Float32 => {
                let vals = arr.to_vec_f32()?;
                (
                    safetensors::Dtype::F32,
                    bytemuck::cast_slice::<_, u8>(&vals).to_vec(),
                )
            }
            Dtype::Float16 => {
                let vals = arr.to_vec_f16()?;
                (
                    safetensors::Dtype::F16,
                    bytemuck::cast_slice::<_, u8>(&vals).to_vec(),
                )
            }
            Dtype::Int32 => {
                let vals = arr.to_vec_i32()?;
                (
                    safetensors::Dtype::I32,
                    bytemuck::cast_slice::<_, u8>(&vals).to_vec(),
                )
            }
            Dtype::Int64 => {
                let vals = arr.to_vec_i64()?;
                (
                    safetensors::Dtype::I64,
                    bytemuck::cast_slice::<_, u8>(&vals).to_vec(),
                )
            }
            Dtype::UInt8 => (safetensors::Dtype::U8, arr.to_vec_u8()?),
            other => {
                return Err(ScheduleError::Safetensors(format!(
                    "unsupported noise tensor dtype for `{name}`: {other}"
                )));
            }
        };

        owned.push(OwnedTensor {
            name: name.to_string(),
            dtype: st_dtype,
            shape,
            bytes,
        });
    }

    let mut views: Vec<(&str, TensorView<'_>)> = Vec::with_capacity(owned.len());
    for item in &owned {
        let tv = TensorView::new(item.dtype, item.shape.clone(), &item.bytes).map_err(|e| {
            ScheduleError::Safetensors(format!(
                "failed to build TensorView for `{}`: {e}",
                item.name
            ))
        })?;
        views.push((item.name.as_str(), tv));
    }

    let serialized = safetensors::serialize(views, None)
        .map_err(|e| ScheduleError::Safetensors(format!("safetensors serialize failed: {e}")))?;

    crate::config::write_bytes_atomic(path, &serialized, allow_overwrite)?;
    Ok(())
}

/// Loads all tensors from a `.safetensors` noise dump (e.g. `chunk_{i}_base` / `chunk_{i}_aug`)
/// into a `HashMap<String, MlxArray>` preserving exact dtypes (BF16/FP32/etc.) and shapes.
pub fn load_noise_safetensors(path: &Path) -> Result<HashMap<String, MlxArray>, ScheduleError> {
    let raw = fs::read(path)?;
    let st = SafeTensors::deserialize(&raw).map_err(|e| {
        ScheduleError::Safetensors(format!(
            "failed to deserialize safetensors `{}`: {e}",
            path.display()
        ))
    })?;

    let names = st.names();
    let mut out = HashMap::with_capacity(names.len());
    for name in names {
        let tv = st.tensor(name).map_err(|e| {
            ScheduleError::Safetensors(format!(
                "failed to read tensor `{name}` from `{}`: {e}",
                path.display()
            ))
        })?;
        let dtype = Dtype::from_safetensors(tv.dtype())?;
        let shape: Vec<i32> = tv
            .shape()
            .iter()
            .map(|&d| {
                i32::try_from(d).map_err(|_| {
                    ScheduleError::Safetensors(format!(
                        "tensor `{name}` dimension {d} exceeds i32::MAX"
                    ))
                })
            })
            .collect::<Result<_, _>>()?;
        let arr = MlxArray::from_raw_bytes(tv.data(), &shape, dtype)?;
        out.insert(name.to_string(), arr);
    }
    Ok(out)
}

#[inline]
fn derive_noise_seed(seed: u64, draw_index: u64) -> u64 {
    let mut x = seed.wrapping_add(draw_index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn to_f32(arr: &MlxArray) -> Result<MlxArray, ScheduleError> {
    if arr.dtype() == Dtype::Float32 {
        Ok(arr.clone())
    } else {
        Ok(arr.astype(Dtype::Float32)?)
    }
}

#[inline]
fn cast_from_f32(arr_f32: &MlxArray, target: Dtype) -> Result<MlxArray, ScheduleError> {
    if target == Dtype::Float32 {
        Ok(arr_f32.clone())
    } else {
        Ok(arr_f32.astype(target)?)
    }
}
