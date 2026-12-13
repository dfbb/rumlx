use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use rumlx_core::{ProgressSnapshot, TraceRegistry};
use rumlx_mlx::{Dtype, MlxArray, clear_cache, ops};
use rumlx_server::WorkerServerState;
use tracing::info;

use crate::config::{
    GRAPH_NODE_TEXT_ENCODER, GRAPH_NODE_TRANSFORMER_FIRST, ImageError, ImageRuntimeOptions,
    QwenImage21Config, TextEncoderPolicy,
};
use crate::scheduler::FlowMatchEulerDiscreteScheduler;
use crate::text_encoder::Qwen21TextEncoder;
use crate::transformer::QwenImage21Transformer;
use crate::vae::{
    AutoencoderKLQwenImage21, decode_image_bytes_to_rgb_tensor, encode_rgb_tensor_to_png,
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
    /// DiT quantization and hardware-adaptive BF16 TextEncoder residency.
    pub fn load(
        model_dir: impl AsRef<Path>,
        options: ImageRuntimeOptions,
        trace: Arc<TraceRegistry>,
    ) -> Result<Self, ImageError> {
        let dir = model_dir.as_ref();
        let config = QwenImage21Config::load_from_dir(dir)?;

        info!(
            model_dir = %dir.display(),
            is_turbo = config.is_turbo(),
            quantize = ?options.quantize,
            text_encoder_policy = options.text_encoder_policy.as_str(),
            low_memory_vae = options.low_memory_vae,
            "loading QwenImage21Pipeline"
        );

        let text_encoder = Qwen21TextEncoder::load(
            dir,
            config.text_encoder.clone(),
            options.text_encoder_policy,
            options.prompt_cache_capacity,
        )?;
        let transformer =
            QwenImage21Transformer::load(dir, config.transformer.clone(), options.quantize)?;
        let vae = AutoencoderKLQwenImage21::load(dir, config.vae.clone(), options.low_memory_vae)?;
        if options.text_encoder_policy != TextEncoderPolicy::Resident {
            let _ = clear_cache();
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

    /// Runs text-to-image or image-to-image generation with inter-step cancellation checks,
    /// `/api/progress` updates, and zero-overhead CPU layer counters.
    pub fn generate(
        &mut self,
        params: &GenerateImageParams,
        server_state: Option<&WorkerServerState>,
        cancel_flag: Option<&AtomicBool>,
    ) -> Result<GeneratedImageResult, ImageError> {
        let started = Instant::now();
        let spatial_scale = self.config.vae.scale_factor_spatial.max(16) as u32;
        let width = (params.width.max(64) / spatial_scale) * spatial_scale;
        let height = (params.height.max(64) / spatial_scale) * spatial_scale;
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

        // 1. Prompt encoding (with LRU cache; skip TextEnc trace count on hit).
        update_progress(
            "encoding_prompt",
            0,
            steps,
            Some("Encoding prompt with Qwen3-VL-8B".to_string()),
        );
        let (pos_embed, cache_hit) = self.text_encoder.encode_prompt(&params.prompt)?;
        if !cache_hit {
            self.trace.inc_node(GRAPH_NODE_TEXT_ENCODER);
        }

        let do_true_cfg = params.guidance > 1.0
            && params
                .negative_prompt
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty());
        let neg_embed = if do_true_cfg {
            let neg_text = params.negative_prompt.as_deref().unwrap_or("");
            let (neg, neg_hit) = self.text_encoder.encode_prompt(neg_text)?;
            if !neg_hit {
                self.trace.inc_node(GRAPH_NODE_TEXT_ENCODER);
            }
            Some(neg)
        } else {
            None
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

        // 3. Denoising loop with per-step boundary cancel check.
        let active_steps = steps.saturating_sub(init_step).max(1);
        let denoise_start = Instant::now();
        let mut executed = 0usize;

        for step_idx in init_step..steps {
            if is_cancelled() {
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

            let sigma = scheduler.sigma_at(step_idx);
            let mut noise_pred = self.transformer.forward_step(
                &latents,
                &pos_embed.prompt_embeds,
                pos_embed.generation_id,
                sigma,
                latent_h,
                latent_w,
                Some(&self.trace),
            )?;

            if let Some(ref neg) = neg_embed {
                let noise_neg = self.transformer.forward_step(
                    &latents,
                    &neg.prompt_embeds,
                    neg.generation_id,
                    sigma,
                    latent_h,
                    latent_w,
                    None,
                )?;
                let g = MlxArray::from_f32(params.guidance);
                let pred_f32 = noise_pred.astype(Dtype::Float32)?;
                let neg_f32 = noise_neg.astype(Dtype::Float32)?;
                let guided = neg_f32.add(&pred_f32.sub(&neg_f32)?.mul(&g)?)?;
                noise_pred = guided.astype(Dtype::BFloat16)?;
            }

            latents = scheduler.step(&noise_pred, step_idx, &latents)?;
            latents.eval()?;
            executed += 1;
        }

        let denoise_secs = denoise_start.elapsed().as_secs_f64().max(1e-6);

        if is_cancelled() {
            return Err(ImageError::Cancelled {
                step: executed,
                total_steps: active_steps,
            });
        }

        // 4. VAE decode + PNG encoding.
        update_progress(
            "decoding_vae",
            active_steps,
            active_steps,
            Some("Decoding latents with AutoencoderKLQwenImage21".to_string()),
        );
        self.trace
            .inc_node(GRAPH_NODE_TRANSFORMER_FIRST + self.config.transformer.num_layers);
        let decoded_rgb = self.vae.decode_packed(&latents, height, width)?;
        let (png_bytes, out_w, out_h) = encode_rgb_tensor_to_png(&decoded_rgb)?;

        if self.options.text_encoder_policy != TextEncoderPolicy::Resident {
            let _ = clear_cache();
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
