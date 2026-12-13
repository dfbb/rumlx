use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

static MLX_LEGACY_TEST_LOCK: Mutex<()> = Mutex::new(());

fn init_legacy_test_mlx() -> MutexGuard<'static, ()> {
    let guard = MLX_LEGACY_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    init_embedded_mlx_runtime(None, None).expect("init embedded MLX runtime");
    guard
}
use std::time::{Duration, Instant};

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use http_body_util::BodyExt;
use rumlx_core::{
    ArchitectureId, GIB, HardwareProfile, MIB, MemorySnapshot, ModelCapabilities, ModelEntry,
    ModelFactory, ModelKind, ProgressSnapshot, TraceRegistry, check_admission,
};
use rumlx_image::{
    FlowMatchEulerDiscreteScheduler, GRAPH_NODE_TEXT_ENCODER, GRAPH_NODE_TRANSFORMER_FIRST,
    GenerateImageParams, GeneratedImageResult, ImageAdmissionLimits, ImageBackend, ImageError,
    ImageFactory, ImageGenerationDefaults, ImageRuntimeOptions, PromptEmbeddingCache,
    QuantizeOption, Qwen21Rope, Qwen21TextEncoder, QwenImage21Config, QwenImage21Pipeline,
    TextEncoderPolicy, apply_qwen21_rope, build_image_graph_spec, build_image_router,
    build_image_router_with_limits, decode_image_bytes_to_rgb_tensor, encode_rgb_tensor_to_png,
    estimate_image_workspace_bytes, format_qwen21_prompt, select_text_encoder_policy_for_ram,
};
use rumlx_mlx::{Dtype, MlxArray, SafetensorsLoader, init_embedded_mlx_runtime};
use rumlx_server::WorkerServerState;
use serde_json::{Value, json};
use tokio::sync::{Notify, OwnedSemaphorePermit};
use tower::ServiceExt;

const MODEL_DIR: &str = "/Volumes/DFBBDISK/ai/local/models/Qwen-Image-2.1-Turbo";

fn sample_image_entry() -> ModelEntry {
    ModelEntry {
        id: "qwen-image-2-1-turbo".to_string(),
        name: "Qwen-Image-2.1-Turbo".to_string(),
        path: PathBuf::from(MODEL_DIR),
        kind: ModelKind::Image,
        arch: ArchitectureId::QwenImage21,
        capabilities: ModelCapabilities {
            txt2img: true,
            img2img: true,
            ..Default::default()
        },
        // Intentional 31 GiB on-disk footprint to verify runtime budget NEVER copies disk_bytes.
        disk_bytes: 31 * GIB,
        default_params: json!({
            "quantize": 4,
            "steps": 4,
            "guidance": 1.0,
            "width": 1024,
            "height": 1024,
            "is_turbo": true,
        }),
    }
}

fn hw_profile(total_ram_gib: u64, wired_limit_mib: u64) -> HardwareProfile {
    HardwareProfile {
        chip_name: format!("Apple Silicon ({total_ram_gib} GB)"),
        total_ram_bytes: total_ram_gib * GIB,
        metal_wired_limit_bytes: wired_limit_mib * 1024 * 1024,
        has_metal4_nax: true,
    }
}

#[test]
fn test_image_budget_selects_text_enc_policy_by_ram() {
    let factory = ImageFactory::new();
    let entry = sample_image_entry();
    assert_eq!(factory.kind(), ModelKind::Image);
    assert!(factory.supports(&entry));

    // Direct RAM threshold verification
    assert_eq!(
        select_text_encoder_policy_for_ram(128 * GIB),
        TextEncoderPolicy::Resident
    );
    assert_eq!(
        select_text_encoder_policy_for_ram(48 * GIB),
        TextEncoderPolicy::Resident
    );
    assert_eq!(
        select_text_encoder_policy_for_ram(36 * GIB),
        TextEncoderPolicy::UnloadAfterEncode
    );
    assert_eq!(
        select_text_encoder_policy_for_ram(32 * GIB),
        TextEncoderPolicy::UnloadAfterEncode
    );
    assert_eq!(
        select_text_encoder_policy_for_ram(24 * GIB),
        TextEncoderPolicy::SsdLayerStream
    );
    assert_eq!(
        select_text_encoder_policy_for_ram(16 * GIB),
        TextEncoderPolicy::SsdLayerStream
    );

    let params_q4 = json!({"quantize": 4, "width": 1024, "height": 1024});
    let params_q8 = json!({"quantize": 8, "width": 1024, "height": 1024});
    let params_bf16 = json!({"quantize": "none", "width": 1024, "height": 1024});

    // 1. 128 GB Mac -> Resident unquantized TextEnc + lazy Q4 DiT
    let hw_128 = hw_profile(128, 96 * 1024);
    let plan_128 = factory
        .plan_budget(&entry, &params_q4, &hw_128)
        .expect("128 GB plan");
    assert_eq!(plan_128.text_encoder_policy, TextEncoderPolicy::Resident);
    assert!(plan_128.text_encoder_skip_quantization);
    assert_eq!(plan_128.quantize, QuantizeOption::Q4);
    assert_eq!(
        plan_128.budget.resident_weights_bytes,
        plan_128.dit_bytes + plan_128.vae_bytes + plan_128.text_encoder_resident_bytes
    );
    assert!(
        plan_128.budget.resident_weights_bytes < entry.disk_bytes,
        "runtime Q4 resident weights ({}) must be strictly smaller than 31 GiB disk size",
        plan_128.budget.resident_weights_bytes
    );
    let snap_128 = MemorySnapshot {
        total_ram_bytes: hw_128.total_ram_bytes,
        effective_available_bytes: 110 * GIB,
        metal_wired_limit_bytes: hw_128.metal_wired_limit_bytes,
    };
    check_admission(&plan_128.budget, &[], &snap_128).expect("128 GB admission passes");

    // Verify Q4 < Q8 < BF16 DiT runtime weight budgets
    let budget_q8 = factory
        .estimate_budget(&entry, &params_q8, &hw_128)
        .expect("q8 budget");
    let budget_bf16 = factory
        .estimate_budget(&entry, &params_bf16, &hw_128)
        .expect("bf16 budget");
    assert!(plan_128.budget.resident_weights_bytes < budget_q8.resident_weights_bytes);
    assert!(budget_q8.resident_weights_bytes < budget_bf16.resident_weights_bytes);

    // 2. 32 GB Mac -> UnloadAfterEncode (resident DiT+VAE + streamed BF16 TextEnc working set;
    //    strictly additive, never `.max()`).
    let hw_32 = hw_profile(32, 24 * 1024);
    let plan_32 = factory
        .plan_budget(&entry, &params_q4, &hw_32)
        .expect("32 GB Q4 plan");
    let plan_32_q8 = factory
        .plan_budget(&entry, &params_q8, &hw_32)
        .expect("32 GB Q8 plan");
    let plan_32_bf16 = factory
        .plan_budget(&entry, &params_bf16, &hw_32)
        .expect("32 GB BF16 plan");
    assert_eq!(
        plan_32.text_encoder_policy,
        TextEncoderPolicy::UnloadAfterEncode
    );
    assert!(plan_32.text_encoder_skip_quantization);
    // Verify strict additive peak simultaneous weights (`dit + vae + text_enc_transient`)
    for plan in [&plan_32, &plan_32_q8, &plan_32_bf16] {
        assert!(plan.text_encoder_resident_bytes > 0);
        assert_eq!(
            plan.budget.resident_weights_bytes,
            plan.dit_bytes + plan.vae_bytes + plan.text_encoder_resident_bytes,
            "UnloadAfterEncode must sum resident DiT+VAE + transient TextEnc working set (never .max())"
        );
    }
    assert!(plan_32.budget.resident_weights_bytes < plan_32_q8.budget.resident_weights_bytes);
    assert!(plan_32_q8.budget.resident_weights_bytes < plan_32_bf16.budget.resident_weights_bytes);
    assert!(
        plan_32_bf16.budget.resident_weights_bytes > 14_300 * MIB,
        "BF16 DiT+VAE (~14.3 GiB) + streamed TextEnc must honestly exceed 14.3 GiB"
    );
    assert!(plan_32.budget.hard_ram_cap_bytes < plan_128.budget.hard_ram_cap_bytes);

    let snap_32 = MemorySnapshot {
        total_ram_bytes: hw_32.total_ram_bytes,
        effective_available_bytes: 26 * GIB,
        metal_wired_limit_bytes: hw_32.metal_wired_limit_bytes,
    };
    check_admission(&plan_32.budget, &[], &snap_32).expect("32 GB Q4 admission passes");
    check_admission(&plan_32_q8.budget, &[], &snap_32).expect("32 GB Q8 admission passes");
    check_admission(&plan_32_bf16.budget, &[], &snap_32)
        .expect("32 GB BF16 DiT + streamed TextEnc fits within 21.6 GiB wired cap");

    // Forcing full resident 15.8 GiB BF16 TextEnc on 32 GB (stacking with resident DiT+VAE)
    // must strictly fail admission (both BF16 DiT and Q4 DiT exceed 21.6 GiB wired cap).
    let params_32_forced_resident_bf16 = json!({
        "quantize": "none",
        "text_encoder_policy": "resident",
        "width": 1024,
        "height": 1024
    });
    let plan_32_forced_resident_bf16 = factory
        .plan_budget(&entry, &params_32_forced_resident_bf16, &hw_32)
        .expect("32 GB forced resident BF16 plan");
    assert!(
        check_admission(&plan_32_forced_resident_bf16.budget, &[], &snap_32).is_err(),
        "32 GB Mac must reject full BF16 DiT + full resident BF16 TextEnc stacking"
    );
    let params_32_forced_resident_q4 = json!({
        "quantize": 4,
        "text_encoder_policy": "resident",
        "width": 1024,
        "height": 1024
    });
    let plan_32_forced_resident_q4 = factory
        .plan_budget(&entry, &params_32_forced_resident_q4, &hw_32)
        .expect("32 GB forced resident Q4 plan");
    assert!(
        check_admission(&plan_32_forced_resident_q4.budget, &[], &snap_32).is_err(),
        "32 GB Mac must reject Q4 DiT + full resident BF16 TextEnc stacking"
    );

    // 3. 16 GB Mac -> SsdLayerStream (1-layer TextEnc streaming + Q4 DiT fits within ~11.5 GiB wired limit)
    let hw_16 = hw_profile(16, 11_776); // 11.5 GiB Metal wired limit
    let plan_16 = factory
        .plan_budget(&entry, &params_q4, &hw_16)
        .expect("16 GB plan");
    assert_eq!(
        plan_16.text_encoder_policy,
        TextEncoderPolicy::SsdLayerStream
    );
    assert!(plan_16.text_encoder_skip_quantization);
    assert_eq!(
        plan_16.budget.resident_weights_bytes,
        plan_16.dit_bytes + plan_16.vae_bytes + plan_16.text_encoder_resident_bytes
    );
    assert_eq!(plan_16.admitted_max_pixels, 1024 * 1024);
    assert_eq!(plan_16.admitted_workspace_bytes, 1_280 * MIB);
    assert!(
        estimate_image_workspace_bytes(TextEncoderPolicy::SsdLayerStream, 4096, 4096) > 1_536 * MIB,
        "4096x4096 workspace must significantly exceed low-memory 1,280 MiB / 1,536 MiB budget"
    );
    assert!(plan_16.budget.metal_wired_bytes < plan_32.budget.metal_wired_bytes);
    let snap_16 = MemorySnapshot {
        total_ram_bytes: hw_16.total_ram_bytes,
        effective_available_bytes: 12 * GIB,
        metal_wired_limit_bytes: hw_16.metal_wired_limit_bytes,
    };
    check_admission(&plan_16.budget, &[], &snap_16).expect("16 GB Q4 + SsdLayerStream passes");

    // Q8 and unquantized BF16 DiT on 16 GB must honestly fail admission (wired limit exceeded)
    let budget_16_q8 = factory
        .estimate_budget(&entry, &params_q8, &hw_16)
        .expect("16 GB q8 budget");
    assert!(
        check_admission(&budget_16_q8, &[], &snap_16).is_err(),
        "16 GB Mac must reject Q8 DiT exceeding 90% wired cap"
    );
    let budget_16_bf16 = factory
        .estimate_budget(&entry, &params_bf16, &hw_16)
        .expect("16 GB bf16 budget");
    assert!(
        check_admission(&budget_16_bf16, &[], &snap_16).is_err(),
        "16 GB Mac must reject unquantized BF16 DiT"
    );
}

#[test]
fn test_qwen21_flow_match_4step_sigmas_and_3axis_rope() {
    let _mlx_guard = init_legacy_test_mlx();

    // Load exact 8-node sample_sigmas from local checkpoint when present, or default Turbo table.
    let sched_4 = if PathBuf::from(MODEL_DIR).join("model_index.json").is_file() {
        FlowMatchEulerDiscreteScheduler::from_model_dir(MODEL_DIR, 4, Some(4096))
            .expect("load scheduler from model_index.json")
    } else {
        FlowMatchEulerDiscreteScheduler::qwen21_turbo(4)
    };

    assert!(sched_4.is_turbo);
    assert!((sched_4.shift - 1.0).abs() < 1e-6);

    let expected_4step = [1.0f32, 0.95418, 0.89508, 0.704534, 0.0];
    assert_eq!(sched_4.sigmas.len(), expected_4step.len());
    for (idx, (&actual, &expected)) in sched_4.sigmas.iter().zip(&expected_4step).enumerate() {
        assert!(
            (actual - expected).abs() < 1e-6,
            "sigma[{idx}] mismatch: got {actual}, expected {expected}"
        );
    }

    // Also verify 8-step preserves all 8 saved nodes + terminal 0.0
    let sched_8 = FlowMatchEulerDiscreteScheduler::qwen21_turbo(8);
    assert_eq!(sched_8.sigmas.len(), 9);
    assert!((sched_8.sigmas[0] - 1.0).abs() < 1e-6);
    assert!((sched_8.sigmas[7] - 0.414568).abs() < 1e-6);
    assert!((sched_8.sigmas[8] - 0.0).abs() < 1e-6);

    // Verify Euler step arithmetic: next = latents + (sigma[t+1] - sigma[t]) * noise
    let lat = MlxArray::ones(&[1, 4, 64], Dtype::BFloat16).unwrap();
    let noise = MlxArray::full(&[1, 4, 64], 2.0, Dtype::BFloat16).unwrap();
    let next = sched_4.step(&noise, 0, &lat).unwrap();
    let vals = next.to_vec_f32().unwrap();
    let expected_val = 1.0 + (0.95418 - 1.0) * 2.0;
    assert!((vals[0] - expected_val).abs() < 1e-2);

    // Verify 3-axis RoPE [16, 56, 56] shapes and norm preservation
    let rope = Qwen21Rope::new(10_000.0, [16, 56, 56]);
    assert_eq!(rope.half_head_dim(), 64);

    let text_len = 24usize;
    let latent_h = 32usize; // 512 / 16
    let latent_w = 32usize; // 512 / 16
    let seq_len = text_len + latent_h * latent_w;

    let (cos, sin) = rope
        .compute_cos_sin(text_len, latent_h, latent_w)
        .expect("compute 3-axis RoPE");
    assert_eq!(cos.shape(), vec![seq_len as i32, 64]);
    assert_eq!(sin.shape(), vec![seq_len as i32, 64]);
    assert_eq!(cos.dtype(), Dtype::Float32);

    // cos^2 + sin^2 == 1 everywhere
    let c_vec = cos.to_vec_f32().unwrap();
    let s_vec = sin.to_vec_f32().unwrap();
    for i in [0, 63, text_len * 64, (seq_len - 1) * 64 + 35] {
        let unit = c_vec[i] * c_vec[i] + s_vec[i] * s_vec[i];
        assert!(
            (unit - 1.0).abs() < 1e-5,
            "RoPE trig identity failed at {i}: cos^2+sin^2={unit}"
        );
    }

    // Apply RoPE to [1, seq_len, 32, 128] BF16 query tensor
    let q = MlxArray::ones(&[1, seq_len as i32, 32, 128], Dtype::BFloat16).unwrap();
    let q_rot = apply_qwen21_rope(&q, &cos, &sin).expect("apply 3-axis RoPE");
    assert_eq!(q_rot.shape(), vec![1, seq_len as i32, 32, 128]);
    assert_eq!(q_rot.dtype(), Dtype::BFloat16);
}

#[test]
fn test_prompt_lru_cache_hits_and_eviction() {
    let mut cache: PromptEmbeddingCache<Vec<f32>> = PromptEmbeddingCache::new(2);
    assert_eq!(cache.hit_rate(), None);

    assert!(cache.get("cyberpunk cat").is_none());
    assert_eq!(cache.misses(), 1);
    assert_eq!(cache.hits(), 0);

    cache.insert("cyberpunk cat", vec![1.0, 2.0]);
    assert_eq!(cache.get("cyberpunk cat"), Some(vec![1.0, 2.0]));
    assert_eq!(cache.hits(), 1);
    assert_eq!(cache.misses(), 1);
    assert_eq!(cache.hit_rate(), Some(0.5));

    // Insert second & third prompts; first prompt was recently touched, so second gets evicted if we touch first again.
    cache.insert("mountain sunrise", vec![3.0, 4.0]);
    let _ = cache.get("cyberpunk cat"); // promotes "cyberpunk cat"
    cache.insert("neon city", vec![5.0, 6.0]); // evicts "mountain sunrise"

    assert_eq!(cache.len(), 2);
    assert!(cache.contains("cyberpunk cat"));
    assert!(cache.contains("neon city"));
    assert!(!cache.contains("mountain sunrise"));
}

#[test]
fn test_png_codec_roundtrip_and_img2img_strength() {
    let _mlx_guard = init_legacy_test_mlx();

    // Create a colorful 32x32 RGB gradient in [-1, 1]
    let (h, w) = (32usize, 32usize);
    let mut data = Vec::with_capacity(h * w * 3);
    for y in 0..h {
        for x in 0..w {
            data.push((x as f32 / (w - 1) as f32) * 2.0 - 1.0);
            data.push((y as f32 / (h - 1) as f32) * 2.0 - 1.0);
            data.push(0.25);
        }
    }
    let rgb = MlxArray::from_slice_f32(&data, &[1, h as i32, w as i32, 3]).unwrap();
    let (png_bytes, out_w, out_h) = encode_rgb_tensor_to_png(&rgb).expect("encode png");
    assert_eq!((out_w, out_h), (32, 32));
    assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");

    let decoded = decode_image_bytes_to_rgb_tensor(&png_bytes, 32, 32).expect("decode png");
    assert_eq!(decoded.shape(), vec![1, 32, 32, 3]);
    let decoded_vals = decoded.to_vec_f32().unwrap();
    let max_err = data
        .iter()
        .zip(&decoded_vals)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 0.02, "PNG quantization roundtrip error too high: {max_err}");

    // Verify img2img init_time_step repaint strength semantics (aligned with qwen_image_21_edit.py):
    // strength = 1.0 -> 100% full repaint (init_step = 0),
    // strength = 0.25 (4 steps) -> light edit skipping first 3 steps (init_step = 3).
    let sched = FlowMatchEulerDiscreteScheduler::qwen21_turbo(4);
    assert_eq!(sched.init_time_step(None), 0);
    assert_eq!(sched.init_time_step(Some(1.0)), 0);
    assert_eq!(sched.init_time_step(Some(0.75)), 1);
    assert_eq!(sched.init_time_step(Some(0.65)), 1);
    assert_eq!(sched.init_time_step(Some(0.5)), 2);
    assert_eq!(sched.init_time_step(Some(0.25)), 3);
    assert_eq!(sched.init_time_step(Some(0.05)), 3);
    assert_eq!(sched.init_time_step(Some(0.0)), 3); // always leaves >= 1 step

    let sched_8 = FlowMatchEulerDiscreteScheduler::qwen21_turbo(8);
    assert_eq!(sched_8.init_time_step(Some(1.0)), 0);
    assert_eq!(sched_8.init_time_step(Some(0.5)), 4);
    assert_eq!(sched_8.init_time_step(Some(0.25)), 6);

    let sched_1 = FlowMatchEulerDiscreteScheduler::qwen21_turbo(1);
    assert_eq!(sched_1.init_time_step(Some(0.25)), 0);
}

struct MockStepBackend {
    step_delay: Duration,
    steps_executed: Arc<AtomicUsize>,
    step_entered_notify: Option<Arc<Notify>>,
}

#[async_trait]
impl ImageBackend for MockStepBackend {
    fn defaults(&self) -> ImageGenerationDefaults {
        ImageGenerationDefaults {
            width: 512,
            height: 512,
            steps: 4,
            guidance: 1.0,
        }
    }

    async fn generate(
        &self,
        params: GenerateImageParams,
        state: Arc<WorkerServerState>,
        permit: OwnedSemaphorePermit,
    ) -> (
        Result<GeneratedImageResult, ImageError>,
        Option<OwnedSemaphorePermit>,
    ) {
        let start = Instant::now();
        state.trace.inc_node(GRAPH_NODE_TEXT_ENCODER);

        for step in 0..params.steps {
            if state.is_cancelled() {
                return (
                    Err(ImageError::Cancelled {
                        step,
                        total_steps: params.steps,
                    }),
                    Some(permit),
                );
            }
            state.set_progress(ProgressSnapshot::in_progress(
                "denoising",
                step,
                params.steps,
                Some(format!("step {}/{}", step + 1, params.steps)),
            ));
            for layer in 0..32 {
                state.trace.inc_node(GRAPH_NODE_TRANSFORMER_FIRST + layer);
            }
            self.steps_executed.fetch_add(1, Ordering::SeqCst);
            if let Some(ref notify) = self.step_entered_notify {
                notify.notify_waiters();
            }
            if !self.step_delay.is_zero() {
                tokio::time::sleep(self.step_delay).await;
            }
        }

        if state.is_cancelled() {
            return (
                Err(ImageError::Cancelled {
                    step: params.steps,
                    total_steps: params.steps,
                }),
                Some(permit),
            );
        }

        state.trace.inc_node(GRAPH_NODE_TRANSFORMER_FIRST + 32);

        // Build a valid 16x16 PNG
        let mut img = image::RgbImage::new(16, 16);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = image::Rgb([(x * 16) as u8, (y * 16) as u8, 128]);
        }
        let mut buf = std::io::Cursor::new(Vec::new());
        img.write_to(&mut buf, image::ImageFormat::Png).unwrap();

        let elapsed = start.elapsed().as_secs_f64().max(1e-6);
        (
            Ok(GeneratedImageResult {
                png_bytes: buf.into_inner(),
                width: params.width,
                height: params.height,
                seed: params.seed,
                steps_executed: params.steps,
                elapsed_secs: elapsed,
                steps_per_sec: params.steps as f64 / elapsed,
                prompt_cache_hit: false,
            }),
            Some(permit),
        )
    }
}

#[tokio::test]
async fn test_image_router_generation_trace_and_inter_step_cancel() {
    let entry = sample_image_entry();
    let spec = build_image_graph_spec(&entry.id, 32);
    assert_eq!(spec.nodes.len(), 34); // TextEnc + 32 blocks + VAE
    assert_eq!(spec.edges.len(), 33);

    let trace = Arc::new(TraceRegistry::new(spec));
    let server_state = Arc::new(WorkerServerState::new(entry, Arc::clone(&trace)));
    let steps_counter = Arc::new(AtomicUsize::new(0));

    // 1. Normal generation: verify b64_json PNG, /api/stats, /api/trace (32 layers × 4 steps)
    let backend: Arc<dyn ImageBackend> = Arc::new(MockStepBackend {
        step_delay: Duration::ZERO,
        steps_executed: Arc::clone(&steps_counter),
        step_entered_notify: None,
    });
    let app = build_image_router(Arc::clone(&server_state), backend);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/images/generations")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "prompt": "a golden retriever in autumn sunlight",
                "size": "512x512",
                "steps": 4,
                "seed": 42
            })
            .to_string(),
        ))
        .unwrap();

    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let json_resp: Value = serde_json::from_slice(&body).unwrap();
    let b64 = json_resp["data"][0]["b64_json"]
        .as_str()
        .expect("b64_json present");
    let png = BASE64_STANDARD.decode(b64).expect("valid base64");
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

    // Verify /api/stats
    let stats_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/stats")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(stats_resp.status(), StatusCode::OK);
    let stats_val: Value =
        serde_json::from_slice(&stats_resp.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    assert_eq!(stats_val["total_images"], 1);
    assert!(stats_val["steps_per_sec"].as_f64().unwrap() > 0.0);

    // Verify /api/trace: 32 layers × 4 steps
    let snap = trace.snapshot();
    assert_eq!(snap.node_counts[GRAPH_NODE_TEXT_ENCODER], 1);
    for layer in 0..32 {
        assert_eq!(
            snap.node_counts[GRAPH_NODE_TRANSFORMER_FIRST + layer],
            4,
            "layer {layer} must be activated 4 times"
        );
    }
    assert_eq!(snap.node_counts[GRAPH_NODE_TRANSFORMER_FIRST + 32], 1);

    // 2. Inter-step cancellation via POST /api/cancel
    let cancel_steps = Arc::new(AtomicUsize::new(0));
    let notify = Arc::new(Notify::new());
    let slow_backend: Arc<dyn ImageBackend> = Arc::new(MockStepBackend {
        step_delay: Duration::from_millis(80),
        steps_executed: Arc::clone(&cancel_steps),
        step_entered_notify: Some(Arc::clone(&notify)),
    });
    let cancel_app = build_image_router(Arc::clone(&server_state), slow_backend);
    let gen_app = cancel_app.clone();

    let gen_task = tokio::spawn(async move {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/images/generations")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({
                    "prompt": "slow cancel test",
                    "width": 512,
                    "height": 512,
                    "steps": 8,
                    "seed": 7
                })
                .to_string(),
            ))
            .unwrap();
        gen_app.oneshot(req).await.unwrap()
    });

    // Wait until step 0 starts, then issue POST /api/cancel
    notify.notified().await;
    let cancel_resp = cancel_app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/cancel")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cancel_resp.status(), StatusCode::OK);

    let gen_resp = gen_task.await.unwrap();
    assert_eq!(gen_resp.status().as_u16(), 499);
    let executed = cancel_steps.load(Ordering::SeqCst);
    assert!(
        executed < 8,
        "inter-step cancellation must stop before all 8 steps finish (executed={executed})"
    );
    assert!(!server_state.progress_snapshot().active);
}

#[tokio::test]
async fn test_image_router_rejects_resolution_and_workspace_over_admitted_limits() {
    let entry = sample_image_entry();
    let factory = ImageFactory::new();
    let hw_16 = hw_profile(16, 11_776);
    let frozen_params = json!({"quantize": 4, "width": 1024, "height": 1024});
    let plan = factory
        .plan_budget(&entry, &frozen_params, &hw_16)
        .expect("16 GB plan");
    assert_eq!(plan.admitted_max_pixels, 1024 * 1024);
    assert_eq!(plan.admitted_workspace_bytes, 1_280 * MIB);

    let limits = ImageAdmissionLimits::from_budget_plan(&plan, plan.budget.metal_wired_bytes, 1);
    let spec = build_image_graph_spec(&entry.id, 32);
    let trace = Arc::new(TraceRegistry::new(spec));
    let server_state = Arc::new(WorkerServerState::new(entry, trace));
    let calls = Arc::new(AtomicUsize::new(0));
    let backend: Arc<dyn ImageBackend> = Arc::new(MockStepBackend {
        step_delay: Duration::ZERO,
        steps_executed: Arc::clone(&calls),
        step_entered_notify: None,
    });
    let app = build_image_router_with_limits(Arc::clone(&server_state), backend, limits);

    // 1. Within admitted 1024x1024 (1,280 MiB workspace) -> 200 OK
    let ok_req = Request::builder()
        .method("POST")
        .uri("/v1/images/generations")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "prompt": "admitted size",
                "width": 1024,
                "height": 1024,
                "steps": 1
            })
            .to_string(),
        ))
        .unwrap();
    let ok_resp = app.clone().oneshot(ok_req).await.unwrap();
    assert_eq!(ok_resp.status(), StatusCode::OK);
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // 2. 4096x4096 requires >> 1,280 MiB workspace -> 400 Bad Request without calling backend
    let huge_req = Request::builder()
        .method("POST")
        .uri("/v1/images/generations")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "prompt": "oversized 4096",
                "width": 4096,
                "height": 4096,
                "steps": 1
            })
            .to_string(),
        ))
        .unwrap();
    let huge_resp = app.clone().oneshot(huge_req).await.unwrap();
    assert_eq!(huge_resp.status(), StatusCode::BAD_REQUEST);
    let huge_body: Value = serde_json::from_slice(
        &huge_resp.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    assert!(
        huge_body["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("workspace"),
        "error message should mention workspace limit: {huge_body}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // 3. 1536x1024 exceeds admitted 1024x1024 pixel/workspace cap -> 400 Bad Request
    let over_pixels_req = Request::builder()
        .method("POST")
        .uri("/v1/images/generations")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "prompt": "slightly over cap",
                "size": "1536x1024",
                "steps": 1
            })
            .to_string(),
        ))
        .unwrap();
    let over_pixels_resp = app.clone().oneshot(over_pixels_req).await.unwrap();
    assert_eq!(over_pixels_resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // 4. Even with relaxed pixel limit, tight admitted_workspace_bytes still blocks 4096x4096
    let workspace_only_limits = ImageAdmissionLimits {
        text_encoder_policy: TextEncoderPolicy::SsdLayerStream,
        admitted_max_pixels: 4096 * 4096,
        admitted_workspace_bytes: 1_280 * MIB,
        max_in_flight: 1,
    };
    let ws_backend: Arc<dyn ImageBackend> = Arc::new(MockStepBackend {
        step_delay: Duration::ZERO,
        steps_executed: Arc::clone(&calls),
        step_entered_notify: None,
    });
    let ws_app = build_image_router_with_limits(server_state, ws_backend, workspace_only_limits);
    let ws_req = Request::builder()
        .method("POST")
        .uri("/v1/images/generations")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "prompt": "workspace cap check",
                "width": 4096,
                "height": 4096,
                "steps": 1
            })
            .to_string(),
        ))
        .unwrap();
    let ws_resp = ws_app.oneshot(ws_req).await.unwrap();
    assert_eq!(ws_resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

struct BlockingPermitBackend {
    blocking_started: Arc<Notify>,
    blocking_finished: Arc<Notify>,
    release_rx: Arc<parking_lot::Mutex<Option<std::sync::mpsc::Receiver<()>>>>,
    hold_first_call: Arc<std::sync::atomic::AtomicBool>,
}

#[async_trait]
impl ImageBackend for BlockingPermitBackend {
    fn defaults(&self) -> ImageGenerationDefaults {
        ImageGenerationDefaults {
            width: 512,
            height: 512,
            steps: 1,
            guidance: 1.0,
        }
    }

    async fn generate(
        &self,
        params: GenerateImageParams,
        _state: Arc<WorkerServerState>,
        permit: OwnedSemaphorePermit,
    ) -> (
        Result<GeneratedImageResult, ImageError>,
        Option<OwnedSemaphorePermit>,
    ) {
        let should_block = self.hold_first_call.swap(false, Ordering::SeqCst);
        if !should_block {
            let mut img = image::RgbImage::new(16, 16);
            for px in img.pixels_mut() {
                *px = image::Rgb([64, 128, 192]);
            }
            let mut buf = std::io::Cursor::new(Vec::new());
            img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
            return (
                Ok(GeneratedImageResult {
                    png_bytes: buf.into_inner(),
                    width: params.width,
                    height: params.height,
                    seed: params.seed,
                    steps_executed: params.steps,
                    elapsed_secs: 0.001,
                    steps_per_sec: 1000.0,
                    prompt_cache_hit: false,
                }),
                Some(permit),
            );
        }

        let started = Arc::clone(&self.blocking_started);
        let finished = Arc::clone(&self.blocking_finished);
        let rx = self
            .release_rx
            .lock()
            .take()
            .expect("release receiver available for first call");

        let handle = tokio::task::spawn_blocking(move || {
            started.notify_one();
            let _ = rx.recv();
            let mut img = image::RgbImage::new(16, 16);
            for px in img.pixels_mut() {
                *px = image::Rgb([12, 34, 56]);
            }
            let mut buf = std::io::Cursor::new(Vec::new());
            img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
            let out = GeneratedImageResult {
                png_bytes: buf.into_inner(),
                width: params.width,
                height: params.height,
                seed: params.seed,
                steps_executed: params.steps,
                elapsed_secs: 0.01,
                steps_per_sec: 100.0,
                prompt_cache_hit: false,
            };
            // Drop permit inside blocking task only after GPU work finishes.
            drop(permit);
            finished.notify_one();
            Ok(out)
        });

        match handle.await {
            Ok(res) => (res, None),
            Err(e) => (Err(ImageError::Other(e.to_string())), None),
        }
    }
}

#[tokio::test]
async fn test_image_router_enforces_bounded_concurrency_429_and_holds_permit_on_disconnect() {
    let entry = sample_image_entry();
    let spec = build_image_graph_spec(&entry.id, 32);
    let trace = Arc::new(TraceRegistry::new(spec));
    let server_state = Arc::new(WorkerServerState::new(entry, trace));

    let started = Arc::new(Notify::new());
    let finished = Arc::new(Notify::new());
    let (release_tx, release_rx) = std::sync::mpsc::channel();

    let backend: Arc<dyn ImageBackend> = Arc::new(BlockingPermitBackend {
        blocking_started: Arc::clone(&started),
        blocking_finished: Arc::clone(&finished),
        release_rx: Arc::new(parking_lot::Mutex::new(Some(release_rx))),
        hold_first_call: Arc::new(std::sync::atomic::AtomicBool::new(true)),
    });
    let limits = ImageAdmissionLimits::for_dimensions(
        TextEncoderPolicy::SsdLayerStream,
        512,
        512,
        1,
    );
    let app = build_image_router_with_limits(server_state, backend, limits);

    let make_req = |prompt: &str| {
        Request::builder()
            .method("POST")
            .uri("/v1/images/generations")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({
                    "prompt": prompt,
                    "width": 512,
                    "height": 512,
                    "steps": 1
                })
                .to_string(),
            ))
            .unwrap()
    };

    // 1. Start request 1 and wait until blocking GPU task owns the semaphore permit.
    let app_for_req1 = app.clone();
    let req1_task = tokio::spawn(async move { app_for_req1.oneshot(make_req("first")).await });
    started.notified().await;

    // 2. Concurrent request 2 while request 1 is active -> immediate 429 Too Many Requests.
    let resp2 = app.clone().oneshot(make_req("second")).await.unwrap();
    assert_eq!(resp2.status(), StatusCode::TOO_MANY_REQUESTS);

    // 3. Simulate client disconnect by aborting request 1's HTTP future; permit must stay
    //    held inside spawn_blocking until GPU work actually finishes.
    req1_task.abort();
    let _ = req1_task.await;
    tokio::time::sleep(Duration::from_millis(30)).await;

    let resp3 = app.clone().oneshot(make_req("third-after-disconnect")).await.unwrap();
    assert_eq!(
        resp3.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "client disconnect must not release semaphore permit while blocking GPU task is running"
    );

    // 4. Release the blocking GPU task; once it drops the permit, a new request succeeds.
    release_tx.send(()).expect("release blocking GPU task");
    finished.notified().await;
    tokio::time::sleep(Duration::from_millis(10)).await;

    let resp4 = app.oneshot(make_req("fourth-after-completion")).await.unwrap();
    assert_eq!(resp4.status(), StatusCode::OK);
}

#[test]
fn test_checkpoint_configs_and_safetensors_key_alignment() {
    let model_path = PathBuf::from(MODEL_DIR);
    if !model_path.join("model_index.json").is_file() {
        return;
    }

    let cfg = QwenImage21Config::load_from_dir(&model_path).expect("parse QwenImage21Config");
    assert!(cfg.is_turbo());
    assert_eq!(cfg.transformer.num_layers, 32);
    assert_eq!(cfg.transformer.num_attention_heads, 32);
    assert_eq!(cfg.transformer.attention_head_dim, 128);
    assert_eq!(cfg.transformer.axes_dims_rope, [16, 56, 56]);
    assert!(cfg.transformer.causal_condition);
    assert_eq!(cfg.transformer.in_channels, 64);
    assert_eq!(cfg.transformer.out_channels, 64);
    assert_eq!(cfg.vae.z_dim, 64);
    assert_eq!(cfg.vae.latents_mean.len(), 64);
    assert_eq!(cfg.vae.latents_std.len(), 64);
    assert_eq!(cfg.text_encoder.num_hidden_layers, 36);
    assert_eq!(cfg.text_encoder.hidden_size, 4096);

    // Zero-GPU header inspection of all 3 safetensors components
    let te_stream = Qwen21TextEncoder::load(
        &model_path,
        cfg.text_encoder.clone(),
        TextEncoderPolicy::SsdLayerStream,
        4,
    )
    .expect("open SsdLayerStream text encoder");
    assert_eq!(te_stream.policy(), TextEncoderPolicy::SsdLayerStream);
    let formatted = format_qwen21_prompt("hello world");
    assert!(formatted.contains("Comprehend and analyze the provided prompt."));
    let token_ids = te_stream.tokenize_prompt("hello world").expect("tokenize");
    assert!(token_ids.len() > 10);

    // Verify all 32 DiT blocks + projections exist in transformer shards
    let dit_loader =
        SafetensorsLoader::open(model_path.join("transformer")).expect("open transformer headers");
    for key in [
        "img_in.weight",
        "proj_out.weight",
        "modulation.1.weight",
        "norm_out.linear.weight",
        "txt_in.text_norm.weight",
        "txt_in.in_layer.weight",
        "txt_in.out_layer.weight",
        "time_text_embed.timestep_embedder.linear_1.weight",
        "time_text_embed.timestep_embedder.linear_2.weight",
    ] {
        assert!(dit_loader.contains(key), "missing transformer key: {key}");
    }
    for layer in 0..32 {
        for suffix in [
            "attn.to_q.weight",
            "attn.to_k.weight",
            "attn.to_v.weight",
            "attn.to_out.0.weight",
            "attn.norm_q.weight",
            "attn.norm_k.weight",
            "img_mlp.gate_layer.weight",
            "img_mlp.proj.weight",
            "img_mlp.out.weight",
        ] {
            let key = format!("transformer_blocks.{layer}.{suffix}");
            assert!(dit_loader.contains(&key), "missing DiT key: {key}");
        }
    }

    // Verify VAE encoder/decoder keys exist in vae shard
    let vae_loader = SafetensorsLoader::open(model_path.join("vae")).expect("open vae headers");
    for key in [
        "quant_conv.weight",
        "post_quant_conv.weight",
        "encoder.conv_in.weight",
        "encoder.conv_out.weight",
        "decoder.conv_in.weight",
        "decoder.conv_out.weight",
        "decoder.mid_block.attentions.0.to_qkv.weight",
        "decoder.up_blocks.0.upsampler.resample.1.weight",
        "decoder.up_blocks.4.resnets.2.conv2.weight",
        "decoder.norm_out.gamma",
    ] {
        assert!(vae_loader.contains(key), "missing VAE key: {key}");
    }
}

#[test]
#[ignore = "Real Qwen-Image-2.1-Turbo 512x512 4-step generation (run serially in Wave 4)"]
fn test_qwen_image21_turbo_real_generation() {
    let model_path = PathBuf::from(MODEL_DIR);
    assert!(
        model_path.join("model_index.json").is_file(),
        "Qwen-Image-2.1-Turbo checkpoint missing at {MODEL_DIR}"
    );

    let _mlx_guard = init_legacy_test_mlx();
    let hw = rumlx_mlx::probe_hardware_profile().expect("probe hardware");
    let entry = sample_image_entry();
    let params_json = json!({
        "quantize": 4,
        "steps": 4,
        "guidance": 1.0,
        "width": 512,
        "height": 512,
    });
    let options = ImageRuntimeOptions::from_params(&params_json, &hw, true).expect("options");
    let graph_spec = build_image_graph_spec(&entry.id, 32);
    let trace = Arc::new(TraceRegistry::new(graph_spec));

    let mut pipeline =
        QwenImage21Pipeline::load(&model_path, options, Arc::clone(&trace)).expect("load pipeline");

    let req = GenerateImageParams {
        prompt: "A red ceramic teapot on a wooden table in warm morning sunlight, studio photo"
            .to_string(),
        negative_prompt: None,
        width: 512,
        height: 512,
        steps: 4,
        seed: 42,
        guidance: 1.0,
        image_bytes: None,
        image_strength: None,
        ..Default::default()
    };

    // Run 1: cold prompt encode + 4 denoising steps + VAE decode
    let run1 = pipeline.generate(&req, None, None).expect("run 1");
    assert!(!run1.prompt_cache_hit);
    assert_eq!((run1.width, run1.height), (512, 512));
    assert_eq!(&run1.png_bytes[..8], b"\x89PNG\r\n\x1a\n");

    // Verify valid non-blank PNG (pixel stddev > 5.0)
    let img = image::load_from_memory(&run1.png_bytes)
        .expect("decode generated PNG")
        .to_rgb8();
    let raw = img.as_raw();
    let mean = raw.iter().map(|&b| b as f64).sum::<f64>() / raw.len() as f64;
    let var = raw
        .iter()
        .map(|&b| {
            let d = b as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / raw.len() as f64;
    let stddev = var.sqrt();
    assert!(
        stddev > 5.0,
        "generated PNG appears blank/collapsed (pixel stddev={stddev:.2})"
    );

    // Check /api/trace counts after Run 1: 32 layers × 4 steps
    let snap1 = trace.snapshot();
    assert_eq!(snap1.node_counts[GRAPH_NODE_TEXT_ENCODER], 1);
    for layer in 0..32 {
        assert_eq!(snap1.node_counts[GRAPH_NODE_TRANSFORMER_FIRST + layer], 4);
    }
    assert_eq!(snap1.node_counts[GRAPH_NODE_TRANSFORMER_FIRST + 32], 1);

    // Run 2: same prompt hits LRU cache and runs faster
    let run2 = pipeline.generate(&req, None, None).expect("run 2");
    assert!(run2.prompt_cache_hit, "second run must hit prompt LRU cache");
    assert!(
        run2.elapsed_secs < run1.elapsed_secs,
        "cached second run ({:.2}s) should be faster than cold first run ({:.2}s)",
        run2.elapsed_secs,
        run1.elapsed_secs
    );
    let snap2 = trace.snapshot();
    assert_eq!(
        snap2.node_counts[GRAPH_NODE_TEXT_ENCODER], 1,
        "cached prompt must skip text encoder"
    );
    for layer in 0..32 {
        assert_eq!(snap2.node_counts[GRAPH_NODE_TRANSFORMER_FIRST + layer], 8);
    }
}
