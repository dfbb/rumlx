use std::fs;
use std::path::Path;

use rumlx_mlx::{Dtype, MlxArray, MlxError};

use crate::config::{ImageError, ModelIndexConfig, SchedulerConfig};

/// Canonical 8-node Turbo sigma schedule shipped in `Qwen-Image-2.1-Turbo/model_index.json`
/// (`3rd/mflux/src/mflux/models/qwen21/model/qwen21_scheduler.py:94`).
pub const QWEN21_TURBO_SAMPLE_SIGMAS: [f32; 8] = [
    1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568,
];

/// Flow-Matching Euler Discrete Scheduler aligned with `mflux`'s `Qwen21TurboScheduler`
/// (`3rd/mflux/src/mflux/models/qwen21/model/qwen21_scheduler.py:94-106, 169-172`).
#[derive(Debug, Clone)]
pub struct FlowMatchEulerDiscreteScheduler {
    pub num_inference_steps: usize,
    pub sigmas: Vec<f32>,
    pub shift: f32,
    pub is_turbo: bool,
}

impl FlowMatchEulerDiscreteScheduler {
    /// Builds a scheduler from `model_index.json` (using `sample_sigmas` when present)
    /// and `scheduler/scheduler_config.json`.
    pub fn from_model_dir(
        model_dir: impl AsRef<Path>,
        num_inference_steps: usize,
        image_seq_len: Option<usize>,
    ) -> Result<Self, ImageError> {
        let dir = model_dir.as_ref();
        let index_bytes = fs::read(dir.join("model_index.json"))?;
        let model_index: ModelIndexConfig = serde_json::from_slice(&index_bytes)?;
        let sched_cfg: SchedulerConfig =
            fs::read(dir.join("scheduler").join("scheduler_config.json"))
                .ok()
                .and_then(|b| serde_json::from_slice(&b).ok())
                .unwrap_or_default();
        Ok(Self::new(
            model_index.sample_sigmas.as_deref(),
            &sched_cfg,
            num_inference_steps,
            image_seq_len,
        ))
    }

    /// Constructs the sigma schedule for `num_inference_steps`.
    ///
    /// When `sample_sigmas` is present (e.g., `Qwen-Image-2.1-Turbo`'s 8 nodes):
    /// 1. Appends terminal `0.0` (`N + 1` nodes, e.g., 9 nodes for Turbo).
    /// 2. If `steps == sample_sigmas.len()`, returns those nodes verbatim.
    /// 3. Otherwise linearly interpolates `steps + 1` evenly spaced points along `[0.0, 1.0]`,
    ///    producing `[1.0, 0.95418, 0.89508, 0.704534, 0.0]` for 4-step Turbo (`shift = 1.0`).
    pub fn new(
        sample_sigmas: Option<&[f32]>,
        config: &SchedulerConfig,
        num_inference_steps: usize,
        image_seq_len: Option<usize>,
    ) -> Self {
        let steps = num_inference_steps.max(1);
        if let Some(raw_nodes) = sample_sigmas
            && !raw_nodes.is_empty()
        {
            let sigmas = interpolate_sample_sigmas(raw_nodes, steps);
            return Self {
                num_inference_steps: steps,
                sigmas,
                shift: config.shift,
                is_turbo: true,
            };
        }

        // Base (non-Turbo) Qwen-Image-2.1 linear flow-matching schedule with optional time shift.
        let mut sigmas = Vec::with_capacity(steps + 1);
        let mu = if config.use_dynamic_shifting {
            let seq = image_seq_len.unwrap_or(config.base_image_seq_len) as f32;
            let x1 = config.base_image_seq_len as f32;
            let x2 = config.max_image_seq_len as f32;
            let m = (config.max_shift - config.base_shift) / (x2 - x1).max(1.0);
            let b = config.base_shift - m * x1;
            Some((m * seq + b).clamp(config.base_shift, config.max_shift))
        } else {
            None
        };

        for i in 0..steps {
            let t = 1.0 - (i as f32) / (steps as f32);
            let s = if let Some(mu_val) = mu {
                let e = mu_val.exp();
                e / (e + (1.0 / t - 1.0))
            } else if (config.shift - 1.0).abs() > 1e-6 {
                (config.shift * t) / (1.0 + (config.shift - 1.0) * t)
            } else {
                t
            };
            sigmas.push(s);
        }
        sigmas.push(0.0);

        if let Some(terminal) = config.shift_terminal
            && terminal > 0.0
            && steps > 0
        {
            let last = sigmas[steps - 1];
            let one_minus_z = 1.0 - last;
            if one_minus_z > 1e-6 {
                let scale = one_minus_z / (1.0 - terminal);
                for s in &mut sigmas[..steps] {
                    *s = 1.0 - (1.0 - *s) / scale;
                }
            }
        }

        Self {
            num_inference_steps: steps,
            sigmas,
            shift: config.shift,
            is_turbo: false,
        }
    }

    /// Convenience constructor for `Qwen-Image-2.1-Turbo` with default 8-node `sample_sigmas`.
    pub fn qwen21_turbo(num_inference_steps: usize) -> Self {
        Self::new(
            Some(&QWEN21_TURBO_SAMPLE_SIGMAS),
            &SchedulerConfig::default(),
            num_inference_steps,
            None,
        )
    }

    /// Computes the starting denoising step index for img2img (`strength` = repaint intensity).
    ///
    /// Aligns with `qwen_image_21_edit.py` and the Web UI "重绘强度" control:
    /// - `None` or `Some(1.0)`: 100% full repaint from pure noise (`init_step = 0`, skip ratio `0.0`).
    /// - Smaller `strength` (e.g. `0.25` at 4 steps): lighter edit, skipping the first
    ///   `1.0 - strength` fraction of the schedule (`init_step = 3` at 4 steps).
    /// - Clamped to `0..num_inference_steps` so at least 1 denoising step always executes.
    pub fn init_time_step(&self, image_strength: Option<f32>) -> usize {
        let Some(raw) = image_strength else {
            return 0;
        };
        if !raw.is_finite() || self.num_inference_steps <= 1 {
            return 0;
        }
        let strength = raw.clamp(0.0, 1.0);
        if strength >= 1.0 {
            return 0;
        }
        let skip_ratio = 1.0 - strength;
        let idx = ((self.num_inference_steps as f32) * skip_ratio).round() as usize;
        idx.min(self.num_inference_steps - 1)
    }

    /// Returns the sigma value at step index `t` (`0..=num_inference_steps`).
    #[inline]
    pub fn sigma_at(&self, step_idx: usize) -> f32 {
        self.sigmas[step_idx]
    }

    /// Linear flow-matching interpolation for img2img: `(1 - sigma) * clean + sigma * noise`.
    pub fn add_noise(
        &self,
        clean_latents: &MlxArray,
        noise: &MlxArray,
        init_step: usize,
    ) -> Result<MlxArray, MlxError> {
        let sigma = self.sigma_at(init_step);
        let orig_dtype = clean_latents.dtype();
        let clean_f32 = clean_latents.astype(Dtype::Float32)?;
        let noise_f32 = noise.astype(Dtype::Float32)?;
        let one_minus_sigma = MlxArray::from_f32(1.0 - sigma);
        let sigma_arr = MlxArray::from_f32(sigma);
        let blended = clean_f32
            .mul(&one_minus_sigma)?
            .add(&noise_f32.mul(&sigma_arr)?)?;
        blended.astype(orig_dtype)
    }

    /// First-order Euler flow-matching update in float32, cast back to `latents.dtype()`
    /// (`qwen21_scheduler.py:169-172`).
    pub fn step(
        &self,
        noise_pred: &MlxArray,
        step_idx: usize,
        latents: &MlxArray,
    ) -> Result<MlxArray, MlxError> {
        let dt = self.sigmas[step_idx + 1] - self.sigmas[step_idx];
        let orig_dtype = latents.dtype();
        let lat_f32 = latents.astype(Dtype::Float32)?;
        let noise_f32 = noise_pred.astype(Dtype::Float32)?;
        let dt_arr = MlxArray::from_f32(dt);
        let updated = lat_f32.add(&noise_f32.mul(&dt_arr)?)?;
        updated.astype(orig_dtype)
    }
}

/// Exact port of `Qwen21TurboScheduler.__init__` (`qwen21_scheduler.py:99-106`):
/// appends terminal `0.0` to `sample_sigmas` and linearly interpolates `steps + 1` nodes.
pub fn interpolate_sample_sigmas(sample_sigmas: &[f32], steps: usize) -> Vec<f32> {
    let mut nodes = Vec::with_capacity(sample_sigmas.len() + 1);
    nodes.extend_from_slice(sample_sigmas);
    nodes.push(0.0);

    if steps == sample_sigmas.len() {
        return nodes;
    }

    let n_nodes = nodes.len();
    let max_idx = (n_nodes - 1) as f64;
    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let u = (i as f64) / (steps as f64);
        let pos = u * max_idx;
        let lo = (pos.floor() as usize).min(n_nodes - 1);
        let hi = (lo + 1).min(n_nodes - 1);
        let frac = (pos - (lo as f64)) as f32;
        let val = if lo == hi || frac <= 0.0 {
            nodes[lo]
        } else {
            nodes[lo] + (nodes[hi] - nodes[lo]) * frac
        };
        out.push(val);
    }
    out
}
