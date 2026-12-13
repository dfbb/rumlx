use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use rumlx_core::{ProgressSnapshot, TraceRegistry};
use rumlx_mlx::{Dtype, MlxArray, async_eval, ops, safe_clear_cache};
use rumlx_server::WorkerServerState;
use tracing::{info, warn};

use crate::config::{
    GRAPH_NODE_TEXT_ENCODER, GRAPH_NODE_TRANSFORMER_FIRST, ImageError, ImageRuntimeOptions,
    QwenImage21Config, TextEncoderPolicy, TurboGuidancePolicy,
};
use crate::lora::LoraBank;
use crate::scheduler::{FlowMatchEulerDiscreteScheduler, cfg_end_cutoff};
use crate::step_cache::{FirstBlockStepCache, StepCachePolicy, TeaStepCache};
use crate::text_encoder::Qwen21TextEncoder;
use crate::transformer::QwenImage21Transformer;
use crate::vae::{
    AutoencoderKLQwenImage21, decode_image_bytes_to_rgb_tensor, encode_rgb_tensor_to_png,
    encode_rgba_tensor_to_png,
};

/// Normalized image generation request parameters for [`QwenImage21Pipeline`].
#[derive(Debug, Clone)]
pub struct GenerateImageParams {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub seed: u64,
    pub guidance: f32,
    pub image_bytes: Option<Vec<u8>>,
    pub image_strength: Option<f32>,
    /// Optional fraction of leading steps to execute CFG (`(0.0, 1.0]`, e.g. `0.5` skips CFG on the second half).
    pub cfg_end: Option<f32>,
    /// Optional FBCache relative-L1 threshold (`Some(0.0)` disables; `None` uses default policy).
    pub step_cache_threshold: Option<f32>,
    /// Optional TeaCache schedule reuse ratio in `(0.0, 1.0)`.
    pub step_cache_ratio: Option<f32>,
    /// When `true`, preserves the 4th VAE channel and encodes an RGBA transparent PNG.
    pub output_rgba: bool,
}

impl Default for GenerateImageParams {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative_prompt: None,
            width: 1024,
            height: 1024,
            steps: 8,
            seed: 0,
            guidance: 1.0,
            image_bytes: None,
            image_strength: None,
            cfg_end: None,
            step_cache_threshold: None,
            step_cache_ratio: None,
            output_rgba: false,
        }
    }
}

/// Output produced by [`QwenImage21Pipeline::generate`].
#[derive(Debug, Clone)]
pub struct GeneratedImageResult {
    pub png_bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub seed: u64,
    pub steps_executed: usize,
    pub elapsed_secs: f64,
    pub steps_per_sec: f64,
    pub prompt_cache_hit: bool,
}

/// Resolves whether True CFG executes and returns the normalized negative prompt text.
///
/// Aligns with `3rd/mflux/.../qwen_image_21_edit.py:132-133, 166` and `prompt_encoder.py:13`:
/// - `guidance < 1.0` or non-finite returns `InvalidRequest`.
/// - `guidance == 1.0` disables CFG (`Ok(None)`).
/// - On Turbo checkpoints (`is_turbo == true`), `guidance > 1.0` follows [`TurboGuidancePolicy`]:
///   - `Reject`: returns `InvalidRequest`;
///   - `WarnAndDisable`: logs a warning and disables CFG (`Ok(None)`);
///   - `WarnAndAllow`: logs a warning and proceeds with CFG when `negative_prompt` is `Some`.
/// - When `guidance > 1.0` and `negative_prompt` is `Some(raw)` — **including `Some("")` or
///   whitespace-only strings** — enables unconditional CFG by mapping empty strings to `" "`
///   instead of silently turning CFG off.
pub fn resolve_cfg_negative_prompt(
    is_turbo: bool,
    guidance: f32,
    negative_prompt: Option<&str>,
    policy: TurboGuidancePolicy,
) -> Result<Option<String>, ImageError> {
    if !guidance.is_finite() || guidance < 1.0 {
        return Err(ImageError::InvalidRequest(format!(
            "guidance must be finite and >= 1.0, got {guidance}"
        )));
    }
    if guidance <= 1.0 {
        return Ok(None);
    }

    if is_turbo {
        match policy {
            TurboGuidancePolicy::Reject => {
                return Err(ImageError::InvalidRequest(format!(
                    "Qwen-Image-2.1-Turbo runs without CFG (expected guidance = 1.0, got {guidance})"
                )));
            }
            TurboGuidancePolicy::WarnAndDisable => {
                warn!(
                    guidance,
                    "Qwen-Image-2.1-Turbo is distilled for guidance=1.0; disabling CFG per turbo_guidance_policy=warn_and_disable"
                );
                return Ok(None);
            }
            TurboGuidancePolicy::WarnAndAllow => {
                warn!(
                    guidance,
                    "Qwen-Image-2.1-Turbo is distilled for guidance=1.0; proceeding with CFG because turbo_guidance_policy=warn_and_allow"
                );
            }
        }
    }

    let Some(raw) = negative_prompt else {
        return Ok(None);
    };
    let normalized = if raw.trim().is_empty() {
        " ".to_string()
    } else {
        raw.to_string()
    };
    Ok(Some(normalized))
}

/// Full native MLX `QwenImage21Pipeline` (`Qwen3-VL-8B` TextEnc + 32-layer DiT + `AutoencoderKLQwenImage21`).
pub struct QwenImage21Pipeline {
    pub config: QwenImage21Config,
    pub options: ImageRuntimeOptions,
    pub text_encoder: Qwen21TextEncoder,
    pub transformer: QwenImage21Transformer,
    pub vae: AutoencoderKLQwenImage21,
    pub trace: Arc<TraceRegistry>,
}

impl QwenImage21Pipeline {
    /// Loads all components of a `Qwen-Image-2.1` checkpoint using lazy shard-by-shard
    /// DiT quantization, packed QKV/SwiGLU, optional offline LoRA baking, consistent-dtype VAE,
    /// and hardware-adaptive BF16 TextEncoder residency.
    pub fn load(
        model_dir: impl AsRef<Path>,
        options: ImageRuntimeOptions,
        trace: Arc<TraceRegistry>,
    ) -> Result<Self, ImageError> {
        let dir = model_dir.as_ref();
        let config = QwenImage21Config::load_from_dir(dir)?;
        let lora_bank = LoraBank::load(&options.lora_specs)?;

        info!(
            model_dir = %dir.display(),
            is_turbo = config.is_turbo(),
            quantize = ?options.quantize,
            compute_precision = options.compute_precision.as_str(),
            vae_precision = options.vae_precision.as_str(),
            apply_final_norm = options.apply_final_norm,
            text_encoder_policy = options.text_encoder_policy.as_str(),
            low_memory_vae = options.low_memory_vae,
            lora_count = lora_bank.len(),
            compile_graphs = options.compile_graphs,
            "loading QwenImage21Pipeline"
        );

        let text_encoder = Qwen21TextEncoder::load_with_options(
            dir,
            config.text_encoder.clone(),
            options.text_encoder_policy,
            options.prompt_cache_capacity,
            options.apply_final_norm,
        )?;
        let transformer = QwenImage21Transformer::load_with_options(
            dir,
            config.transformer.clone(),
            options.quantize,
            options.compute_precision,
            &lora_bank,
            options.compile_graphs,
        )?;
        let vae = AutoencoderKLQwenImage21::load_with_dtype(
            dir,
            config.vae.clone(),
            options.low_memory_vae,
            options.vae_precision.dtype(),
        )?;
        if options.text_encoder_policy != TextEncoderPolicy::Resident {
            let _ = safe_clear_cache();
        }

        Ok(Self {
            config,
            options,
            text_encoder,
            transformer,
            vae,
            trace,
        })
    }

    /// Runs text-to-image or image-to-image generation with:
    /// - Single-pass `batch=2` CFG prompt encoding on SSD streaming cache misses
    /// - Precomputed full-schedule AdaLN modulations & `CompiledFn` DiT execution
    /// - `batch=2` merged CFG DiT forward & optional `cfg_end` truncation
    /// - Optional `StepCache` (FBCache / TeaCache) for long-step runs
    /// - `async_eval` pipelined denoising loop (overlapping CPU graph build with GPU execution)
    /// - Immediate pre-VAE `text_kv_cache` release + `safe_clear_cache()`
    /// - GPU-side `UInt8` RGB or RGBA transparent PNG encoding
    pub fn generate(
        &mut self,
        params: &GenerateImageParams,
        server_state: Option<&WorkerServerState>,
        cancel_flag: Option<&AtomicBool>,
    ) -> Result<GeneratedImageResult, ImageError> {
        let started = Instant::now();
        let spatial_scale = self.config.vae.scale_factor_spatial.max(16) as u32;
        // Align spatial dimensions to multiples of 32 (`qwen_image21_latent_creator.py:25-26`).
        let dim_align = spatial_scale.max(32);
        let width = (params.width.max(64) / dim_align) * dim_align;
        let height = (params.height.max(64) / dim_align) * dim_align;
        let steps = params.steps.max(1);
        let latent_h = (height / spatial_scale) as usize;
        let latent_w = (width / spatial_scale) as usize;
        let num_img_tokens = (latent_h * latent_w) as i32;
        let z_dim = self.config.transformer.in_channels as i32;

        let is_cancelled = || -> bool {
            cancel_flag.is_some_and(|f| f.load(Ordering::Acquire))
                || server_state.is_some_and(WorkerServerState::is_cancelled)
        };

        let update_progress = |stage: &str, step: usize, total_steps: usize, msg: Option<String>| {
            if let Some(st) = server_state {
                let mut snap = ProgressSnapshot::in_progress(stage, step, total_steps, msg);
                snap.elapsed_secs = started.elapsed().as_secs_f64();
                if step > 0 && step < total_steps {
                    let rate = snap.elapsed_secs / step as f64;
                    snap.eta_secs = Some(rate * (total_steps - step) as f64);
                }
                st.set_progress(snap);
            }
        };

        if is_cancelled() {
            return Err(ImageError::Cancelled {
                step: 0,
                total_steps: steps,
            });
        }

        // Resolve CFG mode (fixes silent empty-string negative_prompt disable & Turbo guidance handling).
        let cfg_neg_prompt = resolve_cfg_negative_prompt(
            self.config.is_turbo(),
            params.guidance,
            params.negative_prompt.as_deref(),
            self.options.turbo_guidance_policy,
        )?;

        // 1. Prompt encoding (batches [pos, neg] misses into ONE streaming pass to halve disk I/O).
        update_progress(
            "encoding_prompt",
            0,
            steps,
            Some("Encoding prompt with Qwen3-VL-8B".to_string()),
        );
        let (pos_embed, cache_hit, neg_embed) = if let Some(ref neg_text) = cfg_neg_prompt {
            let ((pos, pos_hit), (neg, neg_hit)) =
                self.text_encoder.encode_prompt_pair(&params.prompt, neg_text)?;
            if !pos_hit || !neg_hit {
                self.trace.inc_node(GRAPH_NODE_TEXT_ENCODER);
            }
            (pos, pos_hit, Some(neg))
        } else {
            let (pos, pos_hit) = self.text_encoder.encode_prompt(&params.prompt)?;
            if !pos_hit {
                self.trace.inc_node(GRAPH_NODE_TEXT_ENCODER);
            }
            (pos, pos_hit, None)
        };

        if is_cancelled() {
            return Err(ImageError::Cancelled {
                step: 0,
                total_steps: steps,
            });
        }

        // 2. Scheduler & initial latents (txt2img noise or img2img interpolated latents).
        let scheduler = FlowMatchEulerDiscreteScheduler::new(
            self.config.model_index.sample_sigmas.as_deref(),
            &self.config.scheduler,
            steps,
            Some(latent_h * latent_w),
        );

        let rng_key = ops::random_key(params.seed)?;
        let pure_noise = ops::random_normal(
            &[1, num_img_tokens, z_dim],
            Dtype::Float32,
            0.0,
            1.0,
            Some(&rng_key),
        )?
        .astype(Dtype::BFloat16)?;

        let (init_step, mut latents) = if let Some(ref img_bytes) = params.image_bytes {
            update_progress(
                "encoding_init_image",
                0,
                steps,
                Some("Encoding init image for img2img".to_string()),
            );
            let rgb_in = decode_image_bytes_to_rgb_tensor(img_bytes, width, height)?;
            let clean = self.vae.encode_to_packed(&rgb_in)?;
            let strength = params.image_strength.or(Some(0.65));
            let start_step = scheduler.init_time_step(strength);
            let blended = if start_step == 0 {
                pure_noise
            } else {
                scheduler.add_noise(&clean, &pure_noise, start_step)?
            };
            (start_step, blended)
        } else {
            (0, pure_noise)
        };
        latents.eval()?;

        // 3. Precompute all active step AdaLN modulations, CFG batch=2 KV bundle, cfg_end, and StepCache.
        let active_steps = steps.saturating_sub(init_step).max(1);
        let active_step_indices: Vec<usize> = (init_step..steps).collect();
        let active_sigmas: Vec<f32> = active_step_indices
            .iter()
            .map(|&idx| scheduler.sigma_at(idx))
            .collect();
        let (step_tembs, step_mods) = self.transformer.precompute_step_modulations(&active_sigmas)?;

        let effective_cfg_end = params.cfg_end.or(self.options.cfg_end);
        let cfg_active_steps = cfg_end_cutoff(active_steps, effective_cfg_end)?;
        let cfg_cutoff_step = init_step + cfg_active_steps;

        let cfg_batch = if let Some(ref neg) = neg_embed {
            Some(self.transformer.prepare_cfg_batch(
                &pos_embed.prompt_embeds,
                pos_embed.generation_id,
                &neg.prompt_embeds,
                neg.generation_id,
                latent_h,
                latent_w,
            )?)
        } else {
            None
        };

        let step_cache_policy = StepCachePolicy::resolve(
            active_steps,
            self.config.is_turbo(),
            params.step_cache_threshold.or(self.options.step_cache_threshold),
            params.step_cache_ratio.or(self.options.step_cache_ratio),
        )?;

        let mut tea_cache = match step_cache_policy {
            StepCachePolicy::TeaCache { ratio } => {
                TeaStepCache::from_signals(&active_step_indices, &step_tembs, ratio, None)?
            }
            _ => TeaStepCache::disabled(),
        };
        let mut fb_cache_cfg = match step_cache_policy {
            StepCachePolicy::FirstBlock { threshold } if cfg_batch.is_some() => {
                Some(FirstBlockStepCache::new(threshold))
            }
            _ => None,
        };
        let mut fb_cache_single = match step_cache_policy {
            StepCachePolicy::FirstBlock { threshold } => Some(FirstBlockStepCache::new(threshold)),
            _ => None,
        };

        // 4. Pipelined `async_eval` denoising loop (overlaps next-step graph build with current-step GPU execution).
        let denoise_start = Instant::now();
        let mut executed = 0usize;
        let mut prev_latents: Option<MlxArray> = None;

        for (local_idx, &step_idx) in active_step_indices.iter().enumerate() {
            if is_cancelled() {
                if let Some(prev) = prev_latents.take() {
                    let _ = prev.eval();
                }
                return Err(ImageError::Cancelled {
                    step: executed,
                    total_steps: active_steps,
                });
            }

            update_progress(
                "denoising",
                executed,
                active_steps,
                Some(format!("Denoising step {}/{active_steps}", executed + 1)),
            );

            let mods = &step_mods[local_idx];
            let run_cfg_this_step = cfg_batch.is_some() && step_idx < cfg_cutoff_step;

            let noise_pred = if let Some(cached_noise) = tea_cache.reuse(step_idx) {
                cached_noise
            } else {
                let pred = if run_cfg_this_step {
                    let batch = cfg_batch.as_ref().expect("cfg_batch present");
                    let (pred_pos, pred_neg) = self.transformer.forward_step_cfg_batched(
                        &latents,
                        batch,
                        mods,
                        Some(&self.trace),
                        fb_cache_cfg.as_mut(),
                    )?;
                    let g = MlxArray::from_f32(params.guidance);
                    let pos_f32 = pred_pos.astype(Dtype::Float32)?;
                    let neg_f32 = pred_neg.astype(Dtype::Float32)?;
                    neg_f32
                        .add(&pos_f32.sub(&neg_f32)?.mul(&g)?)?
                        .astype(Dtype::BFloat16)?
                } else {
                    self.transformer.forward_step_prepared(
                        &latents,
                        &pos_embed.prompt_embeds,
                        pos_embed.generation_id,
                        mods,
                        latent_h,
                        latent_w,
                        Some(&self.trace),
                        fb_cache_single.as_mut(),
                    )?
                };
                if tea_cache.is_active() {
                    tea_cache.store(pred.clone());
                }
                pred
            };

            let next_latents = scheduler.step(&noise_pred, step_idx, &latents)?;
            // Schedule GPU work asynchronously; wait on previous step only (<=2 steps in flight).
            async_eval(&[&next_latents])?;
            if let Some(prev) = prev_latents.take() {
                prev.eval()?;
            }
            prev_latents = Some(next_latents.clone());
            latents = next_latents;
            executed += 1;
        }

        // Drain the final in-flight denoising step before releasing caches and entering VAE decode.
        if let Some(prev) = prev_latents.take() {
            prev.eval()?;
        }

        let denoise_secs = denoise_start.elapsed().as_secs_f64().max(1e-6);

        // Immediately release DiT text K/V caches & transient denoising buffers before VAE decode
        // so peak VRAM does not stack ~320 MiB+ of 32-layer K/V on top of VAE activations.
        drop(cfg_batch);
        drop(step_mods);
        drop(step_tembs);
        drop(fb_cache_cfg);
        drop(fb_cache_single);
        drop(tea_cache);
        self.transformer.clear_text_cache();
        let _ = safe_clear_cache();

        if is_cancelled() {
            return Err(ImageError::Cancelled {
                step: executed,
                total_steps: active_steps,
            });
        }

        // 5. VAE decode + GPU-side uint8 PNG encoding (RGB or RGBA transparent).
        update_progress(
            "decoding_vae",
            active_steps,
            active_steps,
            Some("Decoding latents with AutoencoderKLQwenImage21".to_string()),
        );
        self.trace
            .inc_node(GRAPH_NODE_TRANSFORMER_FIRST + self.config.transformer.num_layers);
        let (png_bytes, out_w, out_h) = if params.output_rgba {
            let decoded_rgba = self.vae.decode_packed_rgba(&latents, height, width)?;
            encode_rgba_tensor_to_png(&decoded_rgba)?
        } else {
            let decoded_rgb = self.vae.decode_packed(&latents, height, width)?;
            encode_rgb_tensor_to_png(&decoded_rgb)?
        };

        if self.options.text_encoder_policy != TextEncoderPolicy::Resident {
            let _ = safe_clear_cache();
        }

        let elapsed_secs = started.elapsed().as_secs_f64();
        let steps_per_sec = executed as f64 / denoise_secs;

        Ok(GeneratedImageResult {
            png_bytes,
            width: out_w,
            height: out_h,
            seed: params.seed,
            steps_executed: executed,
            elapsed_secs,
            steps_per_sec,
            prompt_cache_hit: cache_hit,
        })
    }
}
