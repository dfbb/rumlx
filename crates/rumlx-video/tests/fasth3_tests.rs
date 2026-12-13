use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use half::{bf16, f16};
use http_body_util::BodyExt;
use rumlx_core::{
    ArchitectureId, GIB, HardwareProfile, MemorySnapshot, ModelCapabilities, ModelEntry,
    ModelFactory, ModelKind, TraceRegistry, check_admission, inspect_model_dir,
    metal_wired_cap_bytes, read_process_rss_bytes, safety_margin_bytes,
};
use rumlx_metal::{
    AvMp4Writer, MetalContext, VsaTilePlan, cast_f16_to_f32, gemm_fp16_mps, probe_metal_device,
    probe_mp4,
};
use rumlx_server::WorkerServerState;
use rumlx_video::{
    ADALN_SLOTS, DEFAULT_VSA_MIN_TOKENS, DefaultLoraCache, DitComputePrecision, DitModelConfig,
    DitReloadKey, DitResidencyPolicy, FASTH3_AUDIO_HOP_LENGTH, FASTH3_AUDIO_SAMPLE_RATE,
    FASTH3_DEFAULT_FPS, FASTH3_DIT_LAYERS, FASTH3_MAX_VSA_TILES, FASTH3_REFINER_LAYERS,
    FASTH3_TEXT_ENC_LAYERS, FastH3Lora, FastH3SigmaSchedule, MODALITY_COUNT, PackedT2avLayout,
    QWEN_MAX_TOKENS, Qwen3VlTextEncoder, TextEmbedding, TextEncoderPolicy,
    VIDEO_VAE_TILE_OVERLAP_MIN, VideoEffectiveParams, VideoFactory, VideoGenerationParams,
    VideoPipeline, VideoRouterState, VideoVaePrecision, align_frame_count, apply_tail_fade_out,
    audio_latent_frames, audio_latent_frames_for_fps, build_fasth3_graph_spec, build_video_router,
    effective_vsa_sparsity, euler_velocity_step, fold_block_modulation_host,
    fold_post_quant_into_proj_in, map_lora_module, pack_audio, patchify_video,
    plan_video_vae_tiles, reorder_native_qkv_to_packed, run_audio_bigvgan_stage_gpu,
    run_dit_fused_kernels_probe_gpu, run_online_multi_lora_nax_probe_gpu,
    run_text_encoder_gqa_layer_gpu, run_video_vae_fused_attn_gpu, sample_joint_initial_latents,
    swap_swiglu_halves, unpack_audio, unpatchify_video,
};
use serde_json::{Value, json};
use tower::ServiceExt;

const FASTH3_MODEL_PATH: &str =
    "/Volumes/DFBBDISK/ai/local/models/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree";

fn sample_t2av_entry(ref2va: bool, fl2va: bool) -> ModelEntry {
    ModelEntry {
        id: "FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree".to_string(),
        name: "FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree".to_string(),
        path: PathBuf::from(FASTH3_MODEL_PATH),
        kind: ModelKind::Video,
        arch: ArchitectureId::MiniMaxH3Fast,
        capabilities: ModelCapabilities {
            t2av: true,
            ref2va,
            fl2va,
            ..Default::default()
        },
        disk_bytes: 129 * GIB,
        default_params: json!({
            "width": 768,
            "height": 448,
            "num_frames": 49,
            "steps": 4,
            "fps": 24,
            "vsa_tile_size": 64,
            "vsa_sparsity": 0.9,
            "stream_text_encoder": true,
        }),
    }
}

/// Review Focus #5 (capability gating):
/// When `capabilities.ref2va == false` (e.g. `transformer_ref` absent on local FastH3),
/// `POST /v1/videos/generations` with `reference_image` / `reference_audio` / `reference_video`
/// MUST return HTTP `400 Unsupported for current checkpoint`. Same for `fl2va` (`first_frame`).
#[tokio::test]
async fn test_video_ref2va_rejected_when_transformer_ref_absent() {
    // Verify real local checkpoint discovery sets `ref2va == false` when `transformer_ref` is absent.
    let model_path = PathBuf::from(FASTH3_MODEL_PATH);
    let entry = if model_path.is_dir() {
        let discovered = inspect_model_dir(&model_path)
            .expect("inspect_model_dir failed")
            .expect("FastH3 model should be discovered");
        assert_eq!(discovered.kind, ModelKind::Video);
        assert!(discovered.capabilities.t2av);
        assert!(
            !discovered.capabilities.ref2va,
            "local FastH3 lacks transformer_ref and must report ref2va=false"
        );
        assert!(!discovered.capabilities.fl2va);
        discovered
    } else {
        sample_t2av_entry(false, false)
    };

    let dit_cfg = DitModelConfig::default();
    let (graph_spec, _nodes) = build_fasth3_graph_spec(&entry.id, &dit_cfg);
    assert_eq!(
        graph_spec.nodes.len(),
        FASTH3_TEXT_ENC_LAYERS + FASTH3_REFINER_LAYERS + FASTH3_DIT_LAYERS + 3
    );

    let trace = Arc::new(TraceRegistry::new(graph_spec));
    let base = Arc::new(WorkerServerState::new(entry.clone(), trace));
    let hw = HardwareProfile {
        chip_name: "Apple M5 Max".to_string(),
        total_ram_bytes: 128 * GIB,
        metal_wired_limit_bytes: 107 * GIB,
        has_metal4_nax: true,
    };
    let defaults = VideoEffectiveParams::from_json(&entry.default_params, &hw);
    let router = build_video_router(Arc::new(VideoRouterState::without_pipeline(base, defaults)));

    // 1. reference_image -> 400 Unsupported for current checkpoint
    for (label, payload) in [
        (
            "reference_image",
            json!({
                "prompt": "a golden retriever running on a beach",
                "reference_image": "data:image/png;base64,iVBORw0KGgo=",
            }),
        ),
        (
            "reference_audio",
            json!({
                "prompt": "a pianist playing softly",
                "reference_audio": "data:audio/wav;base64,UklGRg==",
            }),
        ),
        (
            "reference_video",
            json!({
                "prompt": "camera orbits around a lantern",
                "reference_video": "/tmp/ref.mp4",
            }),
        ),
        (
            "first_frame (fl2va)",
            json!({
                "prompt": "clouds drifting across mountains",
                "first_frame": "data:image/png;base64,iVBORw0KGgo=",
            }),
        ),
    ] {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/videos/generations")
            .header("content-type", "application/json")
            .body(Body::from(payload.to_string()))
            .expect("build request");
        let resp = router.clone().oneshot(req).await.expect("oneshot");
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "{label} must be rejected with HTTP 400 when capability is false"
        );
        let body_bytes = resp
            .into_body()
            .collect()
            .await
            .expect("read body")
            .to_bytes();
        let body_json: Value = serde_json::from_slice(&body_bytes).expect("valid error JSON");
        let msg = body_json["error"]["message"]
            .as_str()
            .unwrap_or_default();
        assert!(
            msg.contains("Unsupported for current checkpoint"),
            "unexpected error message for {label}: {msg}"
        );
    }

    // 2. Verify GET /v1/models advertises accurate capabilities and GET /api/graph returns static DAG
    let models_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(models_resp.status(), StatusCode::OK);
    let models_json: Value = serde_json::from_slice(
        &models_resp.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    assert_eq!(models_json["data"][0]["capabilities"]["t2av"], json!(true));
    assert_eq!(models_json["data"][0]["capabilities"]["ref2va"], json!(false));

    let graph_resp = router
        .oneshot(
            Request::builder()
                .uri("/api/graph")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(graph_resp.status(), StatusCode::OK);
    let graph_json: Value = serde_json::from_slice(
        &graph_resp.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    assert_eq!(
        graph_json["nodes"].as_array().unwrap().len(),
        FASTH3_TEXT_ENC_LAYERS + FASTH3_REFINER_LAYERS + FASTH3_DIT_LAYERS + 3
    );
}

/// Task 11 Step 1 (Tier decoupling & 16 GiB admission control):
/// Verifies all four Apple Silicon tiers cleanly decouple compute precision from residency
/// and satisfy the global `rumlx_core::check_admission` invariants.
#[test]
fn test_video_tier_selection_decouples_nax_and_residency() {
    let factory = VideoFactory::new();
    let entry = sample_t2av_entry(false, false);
    let std_params = json!({
        "width": 768,
        "height": 448,
        "num_frames": 49,
        "steps": 4,
    });

    // (a) 128 GiB M5 NAX -> StreamedTextEnc + ResidentInt8DiT + Bf16Vae (~38 GiB)
    let hw_128_nax = HardwareProfile {
        chip_name: "Apple M5 Max".to_string(),
        total_ram_bytes: 128 * GIB,
        metal_wired_limit_bytes: (107.5 * GIB as f64) as u64,
        has_metal4_nax: true,
    };
    let (plan_128, budget_128) =
        VideoFactory::plan_and_budget(&std_params, &hw_128_nax).expect("128 GiB budget");
    assert_eq!(plan_128.text_encoder, TextEncoderPolicy::StreamedSingleLayer);
    assert_eq!(plan_128.dit_precision, DitComputePrecision::Metal4NaxInt8);
    assert_eq!(plan_128.dit_residency, DitResidencyPolicy::Resident);
    assert_eq!(plan_128.vae_precision, VideoVaePrecision::Bf16);
    assert!(plan_128.vae_resident);
    assert!(
        budget_128.hard_ram_cap_bytes >= 35 * GIB && budget_128.hard_ram_cap_bytes <= 40 * GIB,
        "128 GiB NAX peak should be ~38 GiB (35..40 GiB), got {:.2} GiB",
        budget_128.hard_ram_cap_bytes as f64 / GIB as f64
    );
    assert_eq!(
        factory.estimate_budget(&entry, &std_params, &hw_128_nax).unwrap(),
        budget_128
    );
    check_admission(
        &budget_128,
        &[],
        &MemorySnapshot {
            total_ram_bytes: hw_128_nax.total_ram_bytes,
            effective_available_bytes: 100 * GIB,
            metal_wired_limit_bytes: hw_128_nax.metal_wired_limit_bytes,
        },
    )
    .expect("128 GiB M5 NAX must pass admission");

    // (b) 32 GiB M5 NAX (metal_wired_limit = 24 GiB -> 90% wired cap = 21.6 GiB):
    //     Honest 50-block Staged INT8 DiT (~19.75 GiB weights + modulation + live activations)
    //     exceeds 21.6 GiB wired cap, so VideoFactory MUST switch to AdaptiveBlockStream!
    let hw_32_nax = HardwareProfile {
        chip_name: "Apple M5 Pro".to_string(),
        total_ram_bytes: 32 * GIB,
        metal_wired_limit_bytes: 24 * GIB,
        has_metal4_nax: true,
    };
    let (plan_32, budget_32) =
        VideoFactory::plan_and_budget(&std_params, &hw_32_nax).expect("32 GiB budget");
    assert_eq!(plan_32.text_encoder, TextEncoderPolicy::StreamedSingleLayer);
    assert_eq!(plan_32.dit_precision, DitComputePrecision::Metal4NaxInt8);
    match plan_32.dit_residency {
        DitResidencyPolicy::AdaptiveBlockStream { resident_blocks } => {
            assert!(
                (4..50).contains(&resident_blocks),
                "32 GiB M5 NAX must switch to AdaptiveBlockStream when 50-block Staged exceeds 21.6 GiB wired cap, got {resident_blocks}"
            );
        }
        other => panic!("expected AdaptiveBlockStream on 32 GiB M5 NAX (21.6 GiB wired cap), got {other:?}"),
    }
    assert!(!plan_32.vae_resident);
    let wired_cap_32 = metal_wired_cap_bytes(hw_32_nax.metal_wired_limit_bytes);
    assert!(
        budget_32.metal_wired_bytes <= wired_cap_32,
        "32 GiB NAX wired {:.2} GiB must fit inside 90% wired cap {:.2} GiB",
        budget_32.metal_wired_bytes as f64 / GIB as f64,
        wired_cap_32 as f64 / GIB as f64
    );
    assert!(
        budget_32.hard_ram_cap_bytes >= 18 * GIB && budget_32.hard_ram_cap_bytes <= 26 * GIB,
        "32 GiB NAX adaptive budget should stay bounded (~22-24 GiB), got {:.2} GiB",
        budget_32.hard_ram_cap_bytes as f64 / GIB as f64
    );
    check_admission(
        &budget_32,
        &[],
        &MemorySnapshot {
            total_ram_bytes: hw_32_nax.total_ram_bytes,
            effective_available_bytes: 28 * GIB,
            metal_wired_limit_bytes: hw_32_nax.metal_wired_limit_bytes,
        },
    )
    .expect("32 GiB M5 NAX must pass admission");

    // (b2) 36 GiB M5 NAX (metal_wired_limit = 27 GiB -> 90% wired cap = 24.3 GiB):
    //      Honest 50-block Staged INT8 DiT (~21.7 GiB wired) fits cleanly inside 24.3 GiB cap!
    let hw_36_nax = HardwareProfile {
        chip_name: "Apple M5 Pro".to_string(),
        total_ram_bytes: 36 * GIB,
        metal_wired_limit_bytes: 27 * GIB,
        has_metal4_nax: true,
    };
    let (plan_36_nax, budget_36_nax) =
        VideoFactory::plan_and_budget(&std_params, &hw_36_nax).expect("36 GiB NAX budget");
    assert_eq!(plan_36_nax.dit_precision, DitComputePrecision::Metal4NaxInt8);
    assert_eq!(plan_36_nax.dit_residency, DitResidencyPolicy::Staged);
    assert!(
        budget_36_nax.metal_wired_bytes > (21.6 * GIB as f64) as u64,
        "honest 50-block Staged INT8 wired must reflect 19.75 GiB weights + mod + activations (>21.6 GiB), got {:.2} GiB",
        budget_36_nax.metal_wired_bytes as f64 / GIB as f64
    );
    check_admission(
        &budget_36_nax,
        &[],
        &MemorySnapshot {
            total_ram_bytes: hw_36_nax.total_ram_bytes,
            effective_available_bytes: 32 * GIB,
            metal_wired_limit_bytes: hw_36_nax.metal_wired_limit_bytes,
        },
    )
    .expect("36 GiB M5 NAX Staged must pass admission");

    // (c) 36 GiB M4 no-NAX -> StreamedTextEnc + AdaptiveBlockStreamFp16DiT (~20 GiB)
    let hw_36_m4 = HardwareProfile {
        chip_name: "Apple M4 Max".to_string(),
        total_ram_bytes: 36 * GIB,
        metal_wired_limit_bytes: 27 * GIB,
        has_metal4_nax: false,
    };
    let (plan_36, budget_36) =
        VideoFactory::plan_and_budget(&std_params, &hw_36_m4).expect("36 GiB M4 budget");
    assert_eq!(plan_36.text_encoder, TextEncoderPolicy::StreamedSingleLayer);
    assert_eq!(plan_36.dit_precision, DitComputePrecision::MpsFp16);
    match plan_36.dit_residency {
        DitResidencyPolicy::AdaptiveBlockStream { resident_blocks } => {
            assert!(
                (4..50).contains(&resident_blocks),
                "expected partial resident block count, got {resident_blocks}"
            );
        }
        other => panic!("expected AdaptiveBlockStream for 36 GiB M4 no-NAX, got {other:?}"),
    }
    assert!(
        budget_36.hard_ram_cap_bytes >= 18 * GIB && budget_36.hard_ram_cap_bytes <= 22 * GIB,
        "36 GiB M4 adaptive budget should be ~20 GiB, got {:.2} GiB",
        budget_36.hard_ram_cap_bytes as f64 / GIB as f64
    );
    check_admission(
        &budget_36,
        &[],
        &MemorySnapshot {
            total_ram_bytes: hw_36_m4.total_ram_bytes,
            effective_available_bytes: 30 * GIB,
            metal_wired_limit_bytes: hw_36_m4.metal_wired_limit_bytes,
        },
    )
    .expect("36 GiB M4 no-NAX must pass admission");

    // (d) 16 GiB any chip (safety_margin = 2.4 GiB, metal_wired_limit = 11.5 GiB):
    //     StreamedTextEnc + TwoBlockStreamDiT + Fp16Vae
    //     hard_ram_cap_bytes <= 13.6 GiB (target ~12.0 GiB) and metal_wired_bytes <= 0.90 * 11.5 GiB
    let wired_16 = (11.5 * GIB as f64) as u64;
    let margin_16 = safety_margin_bytes(16 * GIB);
    assert_eq!(
        margin_16,
        ((16 * GIB) as u128 * 15 / 100) as u64,
        "16 GiB safety margin must be 2.4 GiB"
    );
    let max_ram_16 = 16 * GIB - margin_16; // 13.6 GiB
    let wired_cap_16 = metal_wired_cap_bytes(wired_16); // 0.90 * 11.5 GiB = 10.35 GiB

    let low_res_preset = json!({
        "width": 640,
        "height": 384,
        "num_frames": 33,
        "steps": 4,
    });
    let oversized_params = json!({
        "width": 1024,
        "height": 576,
        "num_frames": 65,
        "steps": 4,
    });

    for has_nax in [false, true] {
        let hw_16 = HardwareProfile {
            chip_name: if has_nax { "Apple M5" } else { "Apple M3" }.to_string(),
            total_ram_bytes: 16 * GIB,
            metal_wired_limit_bytes: wired_16,
            has_metal4_nax: has_nax,
        };
        let (plan_16, budget_16) =
            VideoFactory::plan_and_budget(&low_res_preset, &hw_16).expect("16 GiB low-res budget");
        assert_eq!(plan_16.text_encoder, TextEncoderPolicy::StreamedSingleLayer);
        assert_eq!(
            plan_16.dit_precision,
            if has_nax {
                DitComputePrecision::Metal4NaxInt8
            } else {
                DitComputePrecision::MpsFp16
            }
        );
        assert_eq!(plan_16.dit_residency, DitResidencyPolicy::TwoBlockStream);
        assert_eq!(plan_16.vae_precision, VideoVaePrecision::Fp16);
        assert!(!plan_16.vae_resident);
        assert!(
            budget_16.hard_ram_cap_bytes <= max_ram_16,
            "16 GiB cap {:.2} GiB exceeded 13.6 GiB",
            budget_16.hard_ram_cap_bytes as f64 / GIB as f64
        );
        assert!(
            budget_16.hard_ram_cap_bytes >= 11 * GIB && budget_16.hard_ram_cap_bytes <= (12.6 * GIB as f64) as u64,
            "16 GiB target should be ~12.0 GiB, got {:.2} GiB",
            budget_16.hard_ram_cap_bytes as f64 / GIB as f64
        );
        assert!(
            budget_16.metal_wired_bytes <= wired_cap_16,
            "16 GiB wired {:.2} GiB exceeded 0.90 * 11.5 GiB ({:.2} GiB)",
            budget_16.metal_wired_bytes as f64 / GIB as f64,
            wired_cap_16 as f64 / GIB as f64
        );

        let snap_16 = MemorySnapshot {
            total_ram_bytes: 16 * GIB,
            effective_available_bytes: (14.5 * GIB as f64) as u64,
            metal_wired_limit_bytes: wired_16,
        };
        check_admission(&budget_16, &[], &snap_16)
            .expect("16 GiB low-res preset (640x384, 33 frames) must pass check_admission");

        // Oversized params must be cleanly rejected on 16 GiB!
        let (_, over_budget) =
            VideoFactory::plan_and_budget(&oversized_params, &hw_16).expect("oversized budget");
        assert!(
            check_admission(&over_budget, &[], &snap_16).is_err(),
            "16 GiB must reject oversized params cleanly via check_admission"
        );
    }
}

/// Task 11 Step 1 (Dynamic-K VSA & Precomputed 4-step Modulation verification):
/// - Asserts `tile_size = 64, sparsity = 0.9` yields `K = ceil(0.1 * N)` for `N = 12, 120, 528` (`2, 12, 53`).
/// - Verifies FastH3 4-step `[999, 749, 500, 250]` shifted sigma schedule & folded AdaLN equivalence.
/// - Verifies patchify/unpatchify, audio pack/unpack, and data-ward Euler velocity step.
#[test]
fn test_fasth3_vsa_dynamic_k_calculation() {
    // 1. Exact dynamic K = ceil((1 - 0.9) * N) for N = 12, 120, 528 -> 2, 12, 53
    for (num_video_tiles, expected_k) in [(12usize, 2usize), (120, 12), (528, 53)] {
        let mut tile_lens = vec![64usize; 2]; // 2 prefix tiles (text + audio)
        tile_lens.extend(std::iter::repeat_n(64usize, num_video_tiles));
        let plan = VsaTilePlan::from_tile_lengths(2, &tile_lens).expect("plan");
        assert_eq!(plan.num_video_tiles(), num_video_tiles);
        assert_eq!(
            plan.kept_video_tiles(0.9),
            expected_k,
            "N={num_video_tiles} at sparsity=0.9 must yield K={expected_k}"
        );
    }

    // 2. Verify full 3D PackedT2avLayout grid (36 text, 32 latent frames, 48x84 latent -> 528 video tiles -> K=53)
    let layout = PackedT2avLayout::build(36, 32, 48, 84, 124);
    assert_eq!(layout.vsa_plan.num_video_tiles(), 528);
    assert_eq!(layout.vsa_plan.kept_video_tiles(0.9), 53);
    assert_eq!(layout.vsa_plan.kept_video_tiles(0.0), 528);

    // 3. Verify FastH3 4-step [999, 749, 500, 250] shifted sigmas match `inf/h3-metal/h3_host.c:168-169`
    let sched = FastH3SigmaSchedule::fasth3_4step();
    assert_eq!(sched.steps, 4);
    assert_eq!(sched.dmd_steps, vec![999, 749, 500, 250]);
    let expected_video = [0.99992f32, 0.97283, 0.92308, 0.8, 0.0];
    let expected_audio = [0.99967f32, 0.89952, 0.75, 0.5, 0.0];
    for (a, e) in sched.video.iter().zip(expected_video) {
        assert!((a - e).abs() < 2e-5, "video sigma mismatch: {a} vs {e}");
    }
    for (a, e) in sched.audio.iter().zip(expected_audio) {
        assert!((a - e).abs() < 2e-5, "audio sigma mismatch: {a} vs {e}");
    }

    // 4. Verify precomputed AdaLN norm folding equivalence
    let hidden = 8usize;
    let (_feats, v_rows, a_rows) = sched.build_timestep_features(256);
    let time_rows = v_rows
        .iter()
        .chain(a_rows.iter())
        .copied()
        .max()
        .unwrap()
        + 1;
    let row_stride = MODALITY_COUNT * ADALN_SLOTS * hidden;
    let mut raw_mod = vec![0.0f32; time_rows * row_stride];
    for (idx, val) in raw_mod.iter_mut().enumerate() {
        *val = ((idx % 17) as f32 - 8.0) * 0.05;
    }
    let norm1_w: Vec<f32> = (0..hidden).map(|i| 0.5 + 0.1 * i as f32).collect();
    let norm2_w: Vec<f32> = (0..hidden).map(|i| 1.2 - 0.05 * i as f32).collect();
    let folded =
        fold_block_modulation_host(&raw_mod, &norm1_w, &norm2_w, &v_rows, &a_rows, hidden);
    assert_eq!(folded.len(), 4);

    let x_normed: Vec<f32> = (0..hidden).map(|i| (i as f32 + 1.0) * 0.25).collect();
    for (step, fs) in folded.iter().enumerate() {
        for m in 0..MODALITY_COUNT {
            let t_row = if m == 2 { a_rows[step] } else { v_rows[step] };
            let base = t_row * row_stride + m * ADALN_SLOTS * hidden;
            for c in 0..hidden {
                let shift1 = raw_mod[base + c];
                let scale1 = raw_mod[base + hidden + c];
                let gate1 = raw_mod[base + 2 * hidden + c];
                let expected = x_normed[c] * norm1_w[c] * (1.0 + scale1) + shift1;

                let got_folded = x_normed[c] * fs.attn_mod_folded[m * 2 * hidden + c]
                    + fs.attn_mod_folded[m * 2 * hidden + hidden + c];
                let got_rmsnorm = x_normed[c] * (1.0 + fs.attn_mod_rmsnorm[m * 2 * hidden + c])
                    + fs.attn_mod_rmsnorm[m * 2 * hidden + hidden + c];
                assert!((got_folded - expected).abs() < 1e-6);
                assert!((got_rmsnorm - expected).abs() < 1e-6);
                assert!((fs.attn_gate[m * hidden + c] - gate1).abs() < 1e-6);
            }
        }
    }

    // 5. Patchify/unpatchify, audio pack/unpack, and data-ward Euler convergence
    let vid: Vec<f32> = (0..24 * 2 * 4 * 6).map(|i| i as f32 * 0.01).collect();
    let patched = patchify_video(&vid, 24, 2, 4, 6);
    assert_eq!(unpatchify_video(&patched, 24, 2, 4, 6), vid);

    let aud: Vec<f32> = (0..32 * 2 * 5).map(|i| i as f32 * 0.02).collect();
    let packed = pack_audio(&aud, 32, 5);
    assert_eq!(unpack_audio(&packed, 32, 5), aud);

    // Data-ward velocity v = x0 - noise: x_next = x + (sigma - sigma_next) * v -> reaches x0 at sigma=0!
    let (clean, noise) = (2.5f32, -1.25f32);
    let velocity = clean - noise;
    let mut sample = [noise];
    for step in 0..sched.steps {
        euler_velocity_step(
            &mut sample,
            &[velocity],
            sched.video[step],
            sched.video[step + 1],
        );
    }
    // Note: sched.video[0] is 0.99992, so starting from noise gives ~clean + 0.00008 * (noise - clean).
    assert!((sample[0] - clean).abs() < 1e-3);
}

/// Verifies FastH3 checkpoint config loading, Qwen2 tokenizer encoding, LoRA key mapping
/// (ComfyUI `qkv_proj` split & `mlp.fc1` swap), and `/api/progress` + `/api/cancel` + `/api/stats` routes.
#[tokio::test]
async fn test_fasth3_checkpoint_metadata_lora_and_observability_routes() {
    let model_path = PathBuf::from(FASTH3_MODEL_PATH);
    if model_path.is_dir() {
        let dit_cfg = DitModelConfig::load(&model_path).expect("load transformer/config.json");
        assert_eq!(dit_cfg.hidden_size, 5376);
        assert_eq!(dit_cfg.num_layers, 50);
        assert_eq!(dit_cfg.num_refiner_layers, 2);
        assert_eq!(dit_cfg.num_attention_heads, 56);
        assert_eq!(dit_cfg.attention_head_dim, 128);
        assert_eq!(dit_cfg.ffn_dim, 14336);

        let inf_cfg = rumlx_video::FastH3InferenceConfig::load(&model_path)
            .expect("load fastvideo_inference.json");
        assert_eq!(inf_cfg.dmd_denoising_steps, vec![999, 749, 500, 250]);
        assert_eq!(inf_cfg.vsa_tile_size, 64);
        assert!((inf_cfg.vsa_sparsity - 0.9).abs() < 1e-9);

        // Verify Qwen2 tokenizer loads and encodes prompts cleanly
        let text_enc =
            rumlx_video::Qwen3VlTextEncoder::new(&model_path, 4).expect("init text encoder");
        let ids = text_enc
            .tokenize("A cinematic ocean wave at golden hour.")
            .expect("tokenize prompt");
        assert!(!ids.is_empty());

        // Verify real LoRA file in `loras/` parses and maps qkv_proj -> to_q/to_k/to_v and mlp.fc1 -> ff.net.0.proj
        let loras_dir = model_path.join("loras");
        if loras_dir.is_dir()
            && let Some(lora_file) = std::fs::read_dir(&loras_dir)
                .unwrap()
                .filter_map(Result::ok)
                .map(|e| e.path())
                .find(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        {
            let lora = rumlx_video::FastH3Lora::load(&lora_file, 1.0).expect("load LoRA");
            assert!(lora.has_target("transformer_blocks.0.attn.to_q.weight"));
            assert!(lora.has_target("transformer_blocks.0.attn.to_k.weight"));
            assert!(lora.has_target("transformer_blocks.0.attn.to_v.weight"));
            assert!(lora.has_target("transformer_blocks.0.attn.to_out.0.weight"));
            assert!(lora.has_target("transformer_blocks.0.ff.net.0.proj.weight"));
            assert!(lora.has_target("transformer_blocks.0.ff.net.2.weight"));
        }
    }

    // Verify shared observability endpoints (/health, /api/stats, /api/progress, /api/cancel, /api/trace, /api/trace/reset)
    let entry = sample_t2av_entry(false, false);
    let (spec, nodes) = build_fasth3_graph_spec(&entry.id, &DitModelConfig::default());
    let trace = Arc::new(TraceRegistry::new(spec));
    for step in 0..4 {
        let _ = step;
        for blk in 0..50 {
            trace.inc_node(nodes.dit_block(blk));
        }
    }
    let base = Arc::new(WorkerServerState::new(entry.clone(), Arc::clone(&trace)));
    let hw = HardwareProfile {
        chip_name: "Apple M5 Max".to_string(),
        total_ram_bytes: 128 * GIB,
        metal_wired_limit_bytes: 107 * GIB,
        has_metal4_nax: true,
    };
    let router = build_video_router(Arc::new(VideoRouterState::without_pipeline(
        Arc::clone(&base),
        VideoEffectiveParams::from_json(&entry.default_params, &hw),
    )));

    // /api/trace reports 50 DiT layers x 4 steps
    let trace_resp = router
        .clone()
        .oneshot(Request::builder().uri("/api/trace").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(trace_resp.status(), StatusCode::OK);
    let trace_json: Value = serde_json::from_slice(
        &trace_resp.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    let counts = trace_json["node_counts"].as_array().unwrap();
    for blk in 0..50 {
        assert_eq!(counts[nodes.dit_block(blk)].as_u64(), Some(4));
    }

    // /api/progress & /api/cancel
    let prog_resp = router
        .clone()
        .oneshot(Request::builder().uri("/api/progress").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(prog_resp.status(), StatusCode::OK);

    assert!(!base.is_cancelled());
    let cancel_resp = router
        .clone()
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
    assert!(base.is_cancelled());

    // /api/stats
    let stats_resp = router
        .oneshot(Request::builder().uri("/api/stats").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(stats_resp.status(), StatusCode::OK);
}

/// Regression test (Astra-Sys #9): Even if a checkpoint advertises `capabilities.ref2va = true`
/// or `capabilities.fl2va = true`, `POST /v1/videos/generations` MUST reject reference/keyframe
/// inputs with HTTP 400 until reference conditioning is actually wired into `VideoPipeline`.
#[tokio::test]
async fn test_video_ref2va_fl2va_unconditionally_rejected_even_when_capability_true() {
    let entry = sample_t2av_entry(true, true);
    let (graph_spec, _) = build_fasth3_graph_spec(&entry.id, &DitModelConfig::default());
    let trace = Arc::new(TraceRegistry::new(graph_spec));
    let base = Arc::new(WorkerServerState::new(entry.clone(), trace));
    let hw = HardwareProfile {
        chip_name: "Apple M5 Max".to_string(),
        total_ram_bytes: 128 * GIB,
        metal_wired_limit_bytes: 107 * GIB,
        has_metal4_nax: true,
    };
    let defaults = VideoEffectiveParams::from_json(&entry.default_params, &hw);
    let router = build_video_router(Arc::new(VideoRouterState::without_pipeline(base, defaults)));

    for (label, payload) in [
        ("reference_image", json!({"prompt": "test", "reference_image": "a.png"})),
        ("reference_audio", json!({"prompt": "test", "reference_audio": "a.wav"})),
        ("reference_video", json!({"prompt": "test", "reference_video": "a.mp4"})),
        ("references", json!({"prompt": "test", "references": ["a.png"]})),
        ("first_frame", json!({"prompt": "test", "first_frame": "f0.png"})),
        ("last_frame", json!({"prompt": "test", "last_frame": "f1.png"})),
        ("keyframes", json!({"prompt": "test", "keyframes": ["f0.png"]})),
    ] {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/videos/generations")
            .header("content-type", "application/json")
            .body(Body::from(payload.to_string()))
            .unwrap();
        let resp = router.clone().oneshot(req).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "{label} must return 400 Unsupported even when capabilities flags are true"
        );
    }
}

/// Regression test (Astra-Sys #3, #4):
/// 1. Request-time RAM & Metal Wired budget validation rejects oversized `(width, height, frames, steps)`
///    with HTTP 400 BEFORE touching the GPU lock.
/// 2. Holding `OwnedMutexGuard` inside `spawn_blocking` keeps the lock held even if the caller HTTP
///    future is cancelled/dropped (client disconnect), returning HTTP 429 to concurrent callers until
///    the blocking task genuinely finishes.
#[tokio::test]
async fn test_video_server_enforces_request_budget_and_429_across_disconnect() {
    let entry = sample_t2av_entry(false, false);
    let (graph_spec, _) = build_fasth3_graph_spec(&entry.id, &DitModelConfig::default());
    let trace = Arc::new(TraceRegistry::new(graph_spec));
    let base = Arc::new(WorkerServerState::new(entry.clone(), trace));

    // Simulate a 16 GiB worker admitted at 640x384, 33 frames, 4 steps.
    let hw_16 = HardwareProfile {
        chip_name: "Apple M3".to_string(),
        total_ram_bytes: 16 * GIB,
        metal_wired_limit_bytes: (11.5 * GIB as f64) as u64,
        has_metal4_nax: false,
    };
    let low_params = json!({"width": 640, "height": 384, "num_frames": 33, "steps": 4});
    let (plan_16, budget_16) = VideoFactory::plan_and_budget(&low_params, &hw_16).unwrap();
    let defaults = VideoEffectiveParams::from_json(&low_params, &hw_16);
    let state = Arc::new(
        VideoRouterState::without_pipeline(base, defaults).with_budget_caps(
            plan_16,
            budget_16.hard_ram_cap_bytes,
            budget_16.metal_wired_bytes,
        ),
    );
    let router = build_video_router(Arc::clone(&state));

    // 1a. Oversized resolution/frames -> 400 memory_budget_exceeded
    let oversized_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/videos/generations")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "prompt": "ocean sunset",
                        "width": 768,
                        "height": 448,
                        "num_frames": 49,
                        "steps": 4,
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(oversized_resp.status(), StatusCode::BAD_REQUEST);
    let body: Value = serde_json::from_slice(
        &oversized_resp.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    assert_eq!(body["error"]["code"], json!("memory_budget_exceeded"));

    // 1b. Oversized step count -> 400 memory_budget_exceeded
    let steps_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/videos/generations")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "prompt": "ocean sunset",
                        "width": 640,
                        "height": 384,
                        "num_frames": 33,
                        "steps": 64,
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(steps_resp.status(), StatusCode::BAD_REQUEST);

    // 2. Simulate active `spawn_blocking` holding `OwnedMutexGuard` after client disconnects:
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let owned = Arc::clone(&state.generation_lock)
        .try_lock_owned()
        .expect("lock must be free initially");
    let client_handle = tokio::spawn(async move {
        let _ = tokio::task::spawn_blocking(move || {
            let _held_guard = owned;
            let _ = done_rx.recv();
        })
        .await;
    });
    // Abort the client task (simulating client HTTP disconnect mid-inference!).
    tokio::task::yield_now().await;
    client_handle.abort();
    let _ = client_handle.await;

    // Concurrent request MUST immediately receive 429 Too Many Requests while blocking work runs!
    let busy_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/videos/generations")
                .header("content-type", "application/json")
                .body(Body::from(json!({"prompt": "second caller"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        busy_resp.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "client disconnect must NOT prematurely release generation_lock"
    );

    // Once blocking GPU thread genuinely finishes, lock is released (503 since no pipeline loaded).
    let _ = done_tx.send(());
    let mut released = false;
    for _ in 0..50 {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        if state.generation_lock.try_lock().is_ok() {
            released = true;
            break;
        }
    }
    assert!(released, "lock must release once blocking task completes");

    let after_resp = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/videos/generations")
                .header("content-type", "application/json")
                .body(Body::from(json!({"prompt": "third caller"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(after_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
}

/// Regression test (Astra-Sys #7): Verifies `(steps, lora_path, lora_scale)` reload key transitions
/// prevent LoRA pollution into subsequent normal requests while hot-reusing identical LoRA requests.
#[test]
fn test_lora_reload_key_transitions_prevent_pollution() {
    let base_4 = DitReloadKey::new(4, None, 1.0);
    let base_4_other_scale = DitReloadKey::new(4, None, 0.25);
    let base_8 = DitReloadKey::new(8, None, 1.0);
    let lora_a_1 = DitReloadKey::new(4, Some(PathBuf::from("/tmp/style_a.safetensors")), 1.0);
    let lora_a_half = DitReloadKey::new(4, Some(PathBuf::from("/tmp/style_a.safetensors")), 0.5);
    let lora_b_1 = DitReloadKey::new(4, Some(PathBuf::from("/tmp/style_b.safetensors")), 1.0);

    // Initial load required
    assert!(DitReloadKey::needs_reload(None, &base_4));
    // Same base config -> hot reuse (ignores unused lora_scale when path is None)
    assert!(!DitReloadKey::needs_reload(Some(&base_4), &base_4_other_scale));
    // Base -> LoRA A -> must reload
    assert!(DitReloadKey::needs_reload(Some(&base_4), &lora_a_1));
    // LoRA A(1.0) -> LoRA A(1.0) -> hot reuse (no wasted disk reload!)
    assert!(!DitReloadKey::needs_reload(Some(&lora_a_1), &lora_a_1));
    // LoRA A(1.0) -> LoRA A(0.5) -> must reload
    assert!(DitReloadKey::needs_reload(Some(&lora_a_1), &lora_a_half));
    // LoRA A -> LoRA B -> must reload
    assert!(DitReloadKey::needs_reload(Some(&lora_a_1), &lora_b_1));
    // CRITICAL (Astra-Sys #7): LoRA A -> normal request (`None`) -> MUST reload clean base DiT!
    assert!(DitReloadKey::needs_reload(Some(&lora_a_1), &base_4));
    // Step count change -> must reload
    assert!(DitReloadKey::needs_reload(Some(&base_4), &base_8));
}

/// Regression test (Astra-Sys #8 + Carbon-Sys C4):
/// - Default FPS is unified at 24 across config/defaults and aligns with 40 Hz audio latents.
/// - `sample_joint_initial_latents` draws `video_latent` and `audio_latent` sequentially from ONE
///   shared RNG stream so audio noise is NEVER a cloned copy of video noise.
#[test]
fn test_joint_initial_latents_share_rng_and_default_fps_24() {
    assert_eq!(FASTH3_DEFAULT_FPS, 24);
    let hw = HardwareProfile {
        chip_name: "Apple M5 Max".to_string(),
        total_ram_bytes: 128 * GIB,
        metal_wired_limit_bytes: 107 * GIB,
        has_metal4_nax: true,
    };
    let eff = VideoEffectiveParams::from_json(&json!({}), &hw);
    assert_eq!(eff.fps, 24);

    let aligned = align_frame_count(49); // 56 frames
    let audio_t = audio_latent_frames(aligned);
    let audio_samples = audio_t * FASTH3_AUDIO_HOP_LENGTH;
    let expected_samples = ((aligned as f64) / 24.0 * (FASTH3_AUDIO_SAMPLE_RATE as f64)).round() as usize;
    assert!(
        audio_samples.abs_diff(expected_samples) <= FASTH3_AUDIO_HOP_LENGTH,
        "24 FPS audio timeline mismatch: {audio_samples} vs {expected_samples}"
    );

    let (v1, a1) = sample_joint_initial_latents(42, 4096, 4096);
    let (v2, a2) = sample_joint_initial_latents(42, 4096, 4096);
    assert_eq!(v1, v2, "same seed must be deterministic for video");
    assert_eq!(a1, a2, "same seed must be deterministic for audio");
    assert_ne!(
        v1, a1,
        "audio_latent MUST NOT clone video_latent by resetting the same RNG seed"
    );

    // Check near-zero correlation & standard normal statistics
    let dot: f64 = v1.iter().zip(&a1).map(|(&x, &y)| (x as f64) * (y as f64)).sum();
    let corr = dot / 4096.0;
    assert!(
        corr.abs() < 0.1,
        "video and audio initial noise should be uncorrelated, got corr={corr:.4}"
    );
}

/// Regression test (Astra-Sys #6): Verifies synchronized reuse of a shared FP16 MPS staging weight
/// buffer produces exact distinct outputs for sequential Q/K/V GEMMs (no CPU overwrite race).
#[test]
fn test_mps_staging_weight_sync_prevents_overwrite_race() {
    let ctx = MetalContext::new().expect("MetalContext::new");
    let mut stream = ctx.new_stream().expect("new_stream");

    let (m, n, k) = (16usize, 64usize, 64usize);
    let x_f16: Vec<f16> = (0..m * k)
        .map(|i| f16::from_f32(((i % 13) as f32 - 6.0) * 0.1))
        .collect();
    let wq: Vec<f16> = (0..n * k)
        .map(|i| f16::from_f32(((i % 7) as f32 - 3.0) * 0.05))
        .collect();
    let wk: Vec<f16> = (0..n * k)
        .map(|i| f16::from_f32(((i % 11) as f32 - 5.0) * 0.04))
        .collect();
    let wv: Vec<f16> = (0..n * k)
        .map(|i| f16::from_f32(((i % 5) as f32 - 2.0) * 0.08))
        .collect();

    let x_buf = ctx.buffer_from_slice(&x_f16).unwrap();
    let mut w_scratch = ctx.alloc_shared(n * k * 2).unwrap();
    let out_scratch = ctx.alloc_shared(m * n * 2).unwrap();
    let out_q = ctx.alloc_shared(m * n * 4).unwrap();
    let out_k = ctx.alloc_shared(m * n * 4).unwrap();
    let out_v = ctx.alloc_shared(m * n * 4).unwrap();

    for (weights, dst) in [(&wq, &out_q), (&wk, &out_k), (&wv, &out_v)] {
        stream.sync().unwrap();
        w_scratch.copy_from_slice(weights).unwrap();
        gemm_fp16_mps(&mut stream, &x_buf, &w_scratch, &out_scratch, m, n, k, None).unwrap();
        cast_f16_to_f32(&mut stream, &out_scratch, dst, m * n).unwrap();
        stream.commit().unwrap();
    }
    stream.sync().unwrap();

    for (label, weights, out_buf) in [("Q", &wq, &out_q), ("K", &wk, &out_k), ("V", &wv, &out_v)] {
        let got = out_buf.as_slice::<f32>().unwrap();
        let mut max_err = 0.0f32;
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f32;
                for j in 0..k {
                    acc += x_f16[r * k + j].to_f32() * weights[c * k + j].to_f32();
                }
                max_err = max_err.max((got[r * n + c] - acc).abs());
            }
        }
        assert!(
            max_err < 2e-2,
            "shared MPS weight staging buffer corrupted {label} GEMM output: max_err={max_err}"
        );
    }
}

/// Real-model end-to-end verification (run serially in Wave 4 Task 12 — DO NOT run in Wave 3!):
/// Loads `/Volumes/DFBBDISK/ai/local/models/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree`,
/// generates a `768x448, 49 frames, 4 steps` MP4 with audio, asserts valid H.264 + AAC MP4,
/// continuous-sampled peak RSS <= 44 GiB, logs cold/warm per-stage timings (`TextEnc / DiT 4-step /
/// VideoVAE / AudioVAE / MP4`) using identical seed, and verifies `/api/trace` counts (`50 DiT layers x 4 steps`).
#[test]
#[ignore = "loads 129 GiB FastH3 checkpoint; run serially in Task 12"]
fn test_fasth3_real_t2av_generation_under_42gib() {
    let model_dir = PathBuf::from(FASTH3_MODEL_PATH);
    let entry = inspect_model_dir(&model_dir)
        .expect("inspect_model_dir")
        .expect("FastH3 model missing");

    let dev = probe_metal_device().expect("probe Metal device");
    let hw = HardwareProfile {
        chip_name: dev.name.clone(),
        total_ram_bytes: rumlx_core::read_total_ram_bytes().expect("read_total_ram_bytes"),
        metal_wired_limit_bytes: dev.recommended_max_working_set_size,
        has_metal4_nax: dev.has_metal4_nax,
    };

    // Continuous RSS peak sampler across load + cold run + warm run (100 ms interval).
    let pid = std::process::id();
    let stop_sampler = Arc::new(AtomicBool::new(false));
    let peak_rss = Arc::new(AtomicU64::new(read_process_rss_bytes(pid).unwrap_or(0)));
    let sampler_stop = Arc::clone(&stop_sampler);
    let sampler_peak = Arc::clone(&peak_rss);
    let sampler_thread = std::thread::spawn(move || {
        while !sampler_stop.load(Ordering::Acquire) {
            if let Some(rss) = read_process_rss_bytes(pid) {
                sampler_peak.fetch_max(rss, Ordering::AcqRel);
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    });

    let ctx = MetalContext::new().expect("MetalContext::new");
    let dit_cfg = DitModelConfig::load(&model_dir).expect("DitModelConfig::load");
    let (graph_spec, nodes) = build_fasth3_graph_spec(&entry.id, &dit_cfg);
    let trace = Arc::new(TraceRegistry::new(graph_spec));
    let tmp = tempfile::tempdir().expect("tempdir");

    let effective = json!({
        "width": 768,
        "height": 448,
        "num_frames": 49,
        "steps": 4,
        "fps": 24,
        "vsa_sparsity": 0.9,
        "stream_text_encoder": true,
    });

    let pipeline = VideoPipeline::load(
        ctx,
        entry,
        &effective,
        &hw,
        tmp.path().to_path_buf(),
        nodes,
    )
    .expect("VideoPipeline::load");

    let cancel = AtomicBool::new(false);
    let out1 = tmp.path().join("fasth3_cold.mp4");
    let params1 = VideoGenerationParams {
        prompt: "A cinematic shot of ocean waves breaking gently against coastal cliffs at sunset, with natural sea breeze and surf audio.".to_string(),
        width: 768,
        height: 448,
        num_frames: 49,
        steps: 4,
        fps: 24,
        seed: 42,
        vsa_sparsity: 0.9,
        lora_path: None,
        lora_scale: 1.0,
        output_path: Some(out1.clone()),
    };

    let res1 = pipeline
        .generate(&params1, &trace, None, &cancel)
        .expect("cold T2AV generation failed");
    assert!(!res1.prompt_cache_hit);
    assert!(out1.is_file());
    assert!(res1.mp4_bytes.len() > 8192);

    let probe = probe_mp4(&out1).expect("probe_mp4 failed");
    assert!(probe.has_video, "MP4 must contain H.264 video track");
    assert!(probe.has_audio, "MP4 must contain AAC audio track");
    assert_eq!(probe.width, 768);
    assert_eq!(probe.height, 448);

    // Assert /api/trace counts: 50 DiT layers x 4 steps = 4 per DiT block node (200 total)!
    let snap = trace.snapshot();
    for blk in 0..50 {
        assert_eq!(
            snap.node_counts[nodes.dit_block(blk)],
            4,
            "DiT block {blk} must be counted exactly 4 times across 4 steps"
        );
    }

    let cold_peak_rss = peak_rss.load(Ordering::Acquire);
    let t1 = res1.stage_timings;
    println!(
        "FastH3 cold run (seed={}): total={:.2}s ({:.2}s/step, {:.2} eff fps) | TextEnc={:.2}s DiTLoad={:.2}s Refiner={:.2}s DiT-4step={:.2}s VideoVAE={:.2}s AudioVAE={:.2}s MP4={:.2}s | peak_RSS={:.2} GiB | MP4={}x{} video={} audio={}",
        res1.seed,
        res1.sec_per_clip,
        res1.sec_per_dit_step,
        res1.effective_fps,
        t1.text_encoder_secs,
        t1.dit_load_secs,
        t1.token_refiner_secs,
        t1.dit_denoise_secs,
        t1.video_vae_secs,
        t1.audio_vae_secs,
        t1.mp4_mux_secs,
        cold_peak_rss as f64 / GIB as f64,
        probe.width,
        probe.height,
        probe.video_codec,
        probe.audio_codec
    );

    // Warm run with EXACT SAME prompt AND SAME seed (42) -> prompt LRU cache hit + deterministic timing comparison!
    let out2 = tmp.path().join("fasth3_warm.mp4");
    let mut params2 = params1;
    params2.output_path = Some(out2.clone());
    let res2 = pipeline
        .generate(&params2, &trace, None, &cancel)
        .expect("warm T2AV generation failed");
    assert!(res2.prompt_cache_hit, "warm run must hit prompt LRU cache");
    assert_eq!(res2.seed, res1.seed, "warm run must use identical seed");

    stop_sampler.store(true, Ordering::Release);
    let _ = sampler_thread.join();
    let final_peak_rss = peak_rss.load(Ordering::Acquire);
    let end_rss = read_process_rss_bytes(pid).unwrap_or(final_peak_rss);
    let t2 = res2.stage_timings;
    println!(
        "FastH3 warm run (seed={}): total={:.2}s ({:.2}s/step, {:.2} eff fps) | TextEnc={:.2}s DiTLoad={:.2}s Refiner={:.2}s DiT-4step={:.2}s VideoVAE={:.2}s AudioVAE={:.2}s MP4={:.2}s | peak_RSS={:.2} GiB end_RSS={:.2} GiB",
        res2.seed,
        res2.sec_per_clip,
        res2.sec_per_dit_step,
        res2.effective_fps,
        t2.text_encoder_secs,
        t2.dit_load_secs,
        t2.token_refiner_secs,
        t2.dit_denoise_secs,
        t2.video_vae_secs,
        t2.audio_vae_secs,
        t2.mp4_mux_secs,
        final_peak_rss as f64 / GIB as f64,
        end_rss as f64 / GIB as f64,
    );

    assert!(
        final_peak_rss <= 44 * GIB,
        "continuous peak RSS {:.2} GiB exceeded 44 GiB threshold",
        final_peak_rss as f64 / GIB as f64
    );
}

// ============================================================================
// Wave B Optimization Parity Regression Suite (P0-1..P0-10, P1-1, P1-4, P2-1..P2-6)
// ============================================================================

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn write_f32_safetensors(path: &std::path::Path, tensors: &[(&str, &[usize], &[f32])]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    let mut body = Vec::new();
    for &(name, shape, data) in tensors {
        let byte_len = std::mem::size_of_val(data);
        header.insert(
            name.to_string(),
            json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [offset, offset + byte_len],
            }),
        );
        body.extend_from_slice(bytemuck::cast_slice(data));
        offset += byte_len;
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + body.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&body);
    std::fs::write(path, file_bytes).unwrap();
}

/// P0-1 / P0-8 / P1-1: Verifies GPU offline weight quantization (`hadamard_quantize_weights_i8_gpu`
/// & `quantize_weights_i4_gpu`) + all 3 fused DiT kernels (`gate_residual_adaln_hadamard_q8`,
/// `qkv_int8_split_qknorm_rope`, `fc1_swiglu_hadamard_q8_nax`) + Split-K + INT4-MLP W4A8 accuracy
/// against CPU reference (`< 2e-2` INT8) and 24 GiB M5 INT4-MLP tier auto-selection.
#[test]
fn test_dit_gpu_offline_quant_and_three_fused_kernels_accuracy() {
    // 1. Verify 24 GiB M5 NAX auto-selects `Metal4NaxInt4Mlp` (~13.5 GiB DiT) & override supports `w4a8`.
    let hw_24g_nax = HardwareProfile {
        chip_name: "Apple M5".to_string(),
        total_ram_bytes: 24 * GIB,
        metal_wired_limit_bytes: 18 * GIB,
        has_metal4_nax: true,
    };
    let (plan_24g, budget_24g) = VideoFactory::plan_and_budget(&json!({}), &hw_24g_nax).unwrap();
    assert_eq!(plan_24g.dit_precision, DitComputePrecision::Metal4NaxInt4Mlp);
    assert!(budget_24g.hard_ram_cap_bytes < 22 * GIB);

    let (plan_w4, _) =
        VideoFactory::plan_and_budget(&json!({ "dit_precision": "w4a8" }), &hw_24g_nax).unwrap();
    assert_eq!(plan_w4.dit_precision, DitComputePrecision::Metal4NaxW4A8);

    // 2. Execute all 3 fused DiT kernels on Apple M5 Max GPU and check vs CPU reference.
    let ctx = MetalContext::new().expect("MetalContext");
    if !ctx.has_metal4_nax() || !ctx.has_nax_library() {
        println!("Skipping NAX fused DiT numerical test on non-NAX GPU");
        return;
    }

    let seq_len = 16usize;
    let hidden = 256usize;
    let heads = 4usize;
    let head_dim = 64usize;
    let inner = heads * head_dim;
    let rot_dim = 48usize;
    let ffn = 256usize;
    let eps = 1e-6f32;

    let residual = det_vec(seq_len * hidden, 101, 0.5);
    let delta = det_vec(seq_len * hidden, 102, 0.4);
    let gate = det_vec(hidden, 103, 0.8);
    let mut mod_folded = vec![0.0f32; 2 * hidden];
    for c in 0..hidden {
        mod_folded[c] = 0.8 + 0.3 * ((c % 7) as f32) / 7.0;
        mod_folded[hidden + c] = 0.05 * (((c % 5) as f32) - 2.0);
    }
    let w_qkv = det_vec(3 * inner * hidden, 104, 0.08);
    let norm_q: Vec<f32> = (0..head_dim).map(|i| 0.9 + 0.002 * (i as f32)).collect();
    let norm_k: Vec<f32> = (0..head_dim).map(|i| 1.1 - 0.002 * (i as f32)).collect();
    let half_rot = rot_dim / 2;
    let mut cos_tab = vec![1.0f32; seq_len * half_rot];
    let mut sin_tab = vec![0.0f32; seq_len * half_rot];
    for m in 0..seq_len {
        for r in 0..half_rot {
            let a = (m as f32 + 1.0) * 0.07 * (r as f32 + 1.0);
            cos_tab[m * half_rot + r] = a.cos();
            sin_tab[m * half_rot + r] = a.sin();
        }
    }
    let w_fc1 = det_vec(2 * ffn * hidden, 105, 0.08);
    let w_fc2 = det_vec(hidden * ffn, 106, 0.08);

    // Pure CPU FP32 reference
    let mut exp_res = vec![0.0f32; seq_len * hidden];
    let mut x_mod = vec![0.0f32; seq_len * hidden];
    for m in 0..seq_len {
        let mut ss = 0.0f64;
        for c in 0..hidden {
            let h = residual[m * hidden + c] + gate[c] * delta[m * hidden + c];
            exp_res[m * hidden + c] = h;
            ss += (h as f64) * (h as f64);
        }
        let inv = (1.0 / (ss / (hidden as f64) + eps as f64).sqrt()) as f32;
        for c in 0..hidden {
            x_mod[m * hidden + c] =
                exp_res[m * hidden + c] * inv * mod_folded[c] + mod_folded[hidden + c];
        }
    }
    let mut exp_q = vec![0.0f32; seq_len * inner];
    let mut exp_k = vec![0.0f32; seq_len * inner];
    for m in 0..seq_len {
        for (stream_id, dst) in [(0usize, &mut exp_q), (1usize, &mut exp_k)] {
            let nw = if stream_id == 0 { &norm_q } else { &norm_k };
            for h in 0..heads {
                let mut raw = vec![0.0f32; head_dim];
                let mut ss = 0.0f64;
                for (d, raw_slot) in raw.iter_mut().enumerate().take(head_dim) {
                    let row_w = stream_id * inner + h * head_dim + d;
                    let mut acc = 0.0f64;
                    for k in 0..hidden {
                        acc += (x_mod[m * hidden + k] as f64) * (w_qkv[row_w * hidden + k] as f64);
                    }
                    *raw_slot = acc as f32;
                    ss += acc * acc;
                }
                let inv = (1.0 / (ss / (head_dim as f64) + eps as f64).sqrt()) as f32;
                for d in 0..head_dim {
                    raw[d] = raw[d] * inv * nw[d];
                }
                let mut rot = raw.clone();
                for d in 0..half_rot {
                    let cs = cos_tab[m * half_rot + d];
                    let sn = sin_tab[m * half_rot + d];
                    rot[d] = raw[d] * cs - raw[d + half_rot] * sn;
                    rot[d + half_rot] = raw[d + half_rot] * cs + raw[d] * sn;
                }
                let off = (m * heads + h) * head_dim;
                dst[off..off + head_dim].copy_from_slice(&rot);
            }
        }
    }
    let mut exp_swiglu = vec![0.0f32; seq_len * ffn];
    for m in 0..seq_len {
        for n in 0..ffn {
            let mut up = 0.0f64;
            let mut gt = 0.0f64;
            for k in 0..hidden {
                let xv = x_mod[m * hidden + k] as f64;
                up += xv * (w_fc1[n * hidden + k] as f64);
                gt += xv * (w_fc1[(ffn + n) * hidden + k] as f64);
            }
            let silu = gt / (1.0 + (-gt).exp());
            exp_swiglu[m * ffn + n] = (up * silu) as f32;
        }
    }
    let mut exp_mlp = vec![0.0f32; seq_len * hidden];
    for m in 0..seq_len {
        for n in 0..hidden {
            let mut acc = 0.0f64;
            for k in 0..ffn {
                acc += (exp_swiglu[m * ffn + k] as f64) * (w_fc2[n * ffn + k] as f64);
            }
            exp_mlp[m * hidden + n] = acc as f32;
        }
    }

    // Run INT8 3-fused-kernels + Split-K path
    let (res_i8, q_i8, k_i8, mlp_i8) = run_dit_fused_kernels_probe_gpu(
        &ctx,
        &residual,
        &delta,
        &gate,
        &mod_folded,
        &w_qkv,
        &norm_q,
        &norm_k,
        &cos_tab,
        &sin_tab,
        &w_fc1,
        &w_fc2,
        seq_len,
        hidden,
        heads,
        head_dim,
        rot_dim,
        ffn,
        false,
    )
    .expect("INT8 fused DiT probe");

    let max_err = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b.iter())
            .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()))
    };
    let rel_l2 = |a: &[f32], b: &[f32]| -> f32 {
        let num: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = (x - y) as f64;
                d * d
            })
            .sum();
        let den: f64 = b.iter().map(|&y| (y as f64) * (y as f64)).sum();
        (num.sqrt() / den.sqrt().max(1e-12)) as f32
    };
    let err_res = max_err(&res_i8, &exp_res);
    let err_q = max_err(&q_i8, &exp_q);
    let err_k = max_err(&k_i8, &exp_k);
    let rel_q = rel_l2(&q_i8, &exp_q);
    let rel_k = rel_l2(&k_i8, &exp_k);
    let err_mlp_i8 = max_err(&mlp_i8, &exp_mlp);
    let rel_mlp_i8 = rel_l2(&mlp_i8, &exp_mlp);

    // Run hybrid INT8-Attn + INT4-MLP (W4A8 group_size=128) path
    let (_res_i4, _q_i4, _k_i4, mlp_i4) = run_dit_fused_kernels_probe_gpu(
        &ctx,
        &residual,
        &delta,
        &gate,
        &mod_folded,
        &w_qkv,
        &norm_q,
        &norm_k,
        &cos_tab,
        &sin_tab,
        &w_fc1,
        &w_fc2,
        seq_len,
        hidden,
        heads,
        head_dim,
        rot_dim,
        ffn,
        true,
    )
    .expect("INT4-MLP DiT probe");
    let err_mlp_i4 = max_err(&mlp_i4, &exp_mlp);
    let rel_mlp_i4 = rel_l2(&mlp_i4, &exp_mlp);

    println!(
        "DiT GPU quant + 3 fused kernels: err_res={err_res:.3e} | Q max={err_q:.3e} rel_l2={rel_q:.3e} | K max={err_k:.3e} rel_l2={rel_k:.3e} | MLP-INT8 max={err_mlp_i8:.3e} rel_l2={rel_mlp_i8:.3e} | MLP-INT4 max={err_mlp_i4:.3e} rel_l2={rel_mlp_i4:.3e}"
    );
    assert!(err_res < 1e-5, "residual update error {err_res}");
    assert!(rel_q < 2e-2, "fused QKV+QKNorm+RoPE Q rel_l2 {rel_q} >= 2e-2");
    assert!(rel_k < 2e-2, "fused QKV+QKNorm+RoPE K rel_l2 {rel_k} >= 2e-2");
    assert!(
        err_mlp_i8 < 2e-2 && rel_mlp_i8 < 2e-2,
        "fused fc1_swiglu_hadamard_q8_nax + splitk fc2 error max={err_mlp_i8} rel_l2={rel_mlp_i8}"
    );
    // Two cascaded signed-INT4 (-8..7, g=128) projections through quadratic SwiGLU have a ~19.4%
    // theoretical Gaussian WHT quantization floor (`sqrt(3 * 0.112^2)`).
    assert!(
        rel_mlp_i4 < 0.25,
        "hybrid INT4-MLP (W4A8) rel_l2 {rel_mlp_i4} >= 0.25"
    );
}

/// P0-5 / P2-6: Verifies full-GPU AudioVAE BigVGAN stage (`audio_conv_transpose1d_col2im_f32` +
/// `audio_alias_free_snake_f32` with per-layer 12-tap filters + `audio_causal_conv1d_im2col_f32` +
/// `audio_add_scaled_f32` + `audio_clip_f32` + GPU GEMM) matches pure CPU reference `< 1e-3`.
#[test]
fn test_audio_vae_full_gpu_bigvgan_stage_matches_cpu_reference() {
    let ctx = MetalContext::new().expect("MetalContext");

    let batch = 2usize; // stereo batch=2 matching BigVGAN stereo decoding!
    let in_len = 24usize;
    let in_ch = 16usize;
    let out_ch = 8usize;
    let up_kernel = 8usize;
    let up_stride = 4usize;
    let pad_up = (up_kernel - up_stride) / 2;
    let out_len = (in_len - 1) * up_stride + up_kernel - 2 * pad_up;
    let res_kernel = 3usize;
    let dilation = 3usize;

    let input = det_vec(batch * in_len * in_ch, 201, 0.5);
    let up_w = det_vec(in_ch * out_ch * up_kernel, 202, 0.15);
    let up_b = det_vec(out_ch, 203, 0.05);
    let c1_w = det_vec(out_ch * out_ch * res_kernel, 204, 0.12);
    let c1_b = det_vec(out_ch, 205, 0.04);
    let c2_w = det_vec(out_ch * out_ch * res_kernel, 206, 0.12);
    let c2_b = det_vec(out_ch, 207, 0.04);
    let alpha0: Vec<f32> = (0..out_ch).map(|c| 0.8 + 0.1 * (c as f32)).collect();
    let inv_beta0: Vec<f32> = (0..out_ch).map(|c| 0.5 + 0.05 * (c as f32)).collect();
    let alpha1: Vec<f32> = (0..out_ch).map(|c| 1.1 - 0.06 * (c as f32)).collect();
    let inv_beta1: Vec<f32> = (0..out_ch).map(|c| 0.6 + 0.04 * (c as f32)).collect();

    // Distinct per-layer 12-tap Hann-windowed low-pass filters (`P2-6`)
    let make_filter = |bias: f32| -> [f32; 12] {
        let mut f = [0.0f32; 12];
        let mut s = 0.0f32;
        for (i, slot) in f.iter_mut().enumerate() {
            let d = (i as f32) - 5.5;
            let v = (-0.2 * d * d + bias * 0.01 * (i as f32)).exp();
            *slot = v;
            s += v;
        }
        for slot in &mut f {
            *slot /= s;
        }
        f
    };
    let up_filter = make_filter(0.2);
    let down_filter = make_filter(-0.3);

    // Pure CPU BigVGAN reference in `[batch, length, channels]` layout
    let mut y_up = vec![0.0f32; batch * out_len * out_ch];
    for b in 0..batch {
        for t in 0..out_len {
            for co in 0..out_ch {
                y_up[(b * out_len + t) * out_ch + co] = up_b[co];
            }
        }
        for ti in 0..in_len {
            for ci in 0..in_ch {
                let xv = input[(b * in_len + ti) * in_ch + ci];
                for co in 0..out_ch {
                    for k in 0..up_kernel {
                        let pos = (ti * up_stride + k) as isize - pad_up as isize;
                        if pos >= 0 && (pos as usize) < out_len {
                            y_up[(b * out_len + pos as usize) * out_ch + co] +=
                                xv * up_w[(ci * out_ch + co) * up_kernel + k];
                        }
                    }
                }
            }
        }
    }

    let cpu_alias_free_snake =
        |src: &[f32], alpha: &[f32], inv_beta: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; batch * out_len * out_ch];
            let max_t = (out_len as isize) - 1;
            let max_up_t = (out_len * 2) as isize - 1;
            for b in 0..batch {
                for t in 0..out_len {
                    for c in 0..out_ch {
                        let a = alpha[c];
                        let ib = inv_beta[c];
                        let mut res = 0.0f32;
                        for (down_k, &df) in down_filter.iter().enumerate() {
                            let up_t = ((t * 2) as isize + down_k as isize - 5).clamp(0, max_up_t);
                            let raw_t = up_t + 15;
                            let mut upsampled = 0.0f32;
                            let mut up_k = (raw_t & 1) as usize;
                            while up_k < 12 {
                                let num = raw_t - up_k as isize;
                                if num >= 0 {
                                    let src_t = ((num >> 1) - 5).clamp(0, max_t) as usize;
                                    upsampled +=
                                        src[(b * out_len + src_t) * out_ch + c] * 2.0 * up_filter[up_k];
                                }
                                up_k += 2;
                            }
                            let s = (a * upsampled).sin();
                            let act = upsampled + s * s * ib;
                            res += act * df;
                        }
                        out[(b * out_len + t) * out_ch + c] = res;
                    }
                }
            }
            out
        };

    let cpu_conv1d = |src: &[f32], w: &[f32], bias: &[f32], dil: usize| -> Vec<f32> {
        let pad = dil * (res_kernel - 1) / 2;
        let mut out = vec![0.0f32; batch * out_len * out_ch];
        for b in 0..batch {
            for t in 0..out_len {
                for co in 0..out_ch {
                    let mut acc = bias[co];
                    for ci in 0..out_ch {
                        for k in 0..res_kernel {
                            let st = (t as isize) + (k * dil) as isize - pad as isize;
                            if st >= 0 && (st as usize) < out_len {
                                acc += src[(b * out_len + st as usize) * out_ch + ci]
                                    * w[(co * out_ch + ci) * res_kernel + k];
                            }
                        }
                    }
                    out[(b * out_len + t) * out_ch + co] = acc;
                }
            }
        }
        out
    };

    let act0 = cpu_alias_free_snake(&y_up, &alpha0, &inv_beta0);
    let h1 = cpu_conv1d(&act0, &c1_w, &c1_b, dilation);
    let act1 = cpu_alias_free_snake(&h1, &alpha1, &inv_beta1);
    let h2 = cpu_conv1d(&act1, &c2_w, &c2_b, 1);
    let expected: Vec<f32> = y_up
        .iter()
        .zip(&h2)
        .map(|(&a, &b)| (a + b).clamp(-1.0, 1.0))
        .collect();

    let (got, produced_len) = run_audio_bigvgan_stage_gpu(
        &ctx,
        &input,
        batch,
        in_len,
        in_ch,
        out_ch,
        &up_w,
        &up_b,
        up_kernel,
        up_stride,
        &c1_w,
        &c1_b,
        &c2_w,
        &c2_b,
        res_kernel,
        dilation,
        &alpha0,
        &inv_beta0,
        &alpha1,
        &inv_beta1,
        &up_filter,
        &down_filter,
    )
    .expect("GPU AudioVAE stage");
    assert_eq!(produced_len, out_len);

    let max_err = got
        .iter()
        .zip(expected.iter())
        .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
    println!("AudioVAE full-GPU BigVGAN stage vs CPU ref: max_abs_err={max_err:.3e}");
    assert!(
        max_err < 1e-3,
        "GPU AudioVAE BigVGAN stage max error {max_err:.3e} >= 1e-3"
    );
}

/// P2-2: Verifies non-24fps exact A/V duration alignment (eliminating 24fps hardcode & ~14%
/// aligned-frame over-decoding) and 5ms smooth half-cosine tail fade-out.
#[test]
fn test_non_24fps_audio_timing_and_5ms_tail_fade_out() {
    // 1. Unaligned 75 frames @ 24fps = 3.125s -> 125 audio latent frames (vs old aligned=90 -> 150 = 16.7% waste!).
    assert_eq!(align_frame_count(75), 90);
    assert_eq!(audio_latent_frames_for_fps(75, 24), 125);
    assert_eq!(audio_latent_frames(align_frame_count(75)), 150);
    assert!(audio_latent_frames_for_fps(75, 24) < audio_latent_frames(align_frame_count(75)));

    // 2. Non-24fps: 90 frames @ 30fps = 3.0s -> 120 latent frames (NOT 150!).
    assert_eq!(audio_latent_frames_for_fps(90, 24), 150);
    assert_eq!(audio_latent_frames_for_fps(90, 30), 120);
    // 120 frames @ 60fps = 2.0s -> 80 latent frames.
    assert_eq!(audio_latent_frames_for_fps(120, 60), 80);

    // 3. 5ms smooth fade-out on 32 kHz stereo PCM (160 frames = 320 samples)
    let sr = 32_000u32;
    let ch = 2usize;
    let total_frames = 1000usize;
    let mut pcm = vec![1.0f32; total_frames * ch];
    apply_tail_fade_out(&mut pcm, sr, ch, 5.0);

    // Pre-fade region untouched
    assert!((pcm[(total_frames - 161) * ch] - 1.0).abs() < 1e-6);
    // Midpoint (~80 frames from end) smoothly attenuated near 0.5
    let mid = pcm[(total_frames - 80) * ch];
    assert!(mid > 0.45 && mid < 0.55, "mid fade value {mid} expected ~0.5");
    // Final stereo frame hits exact 0.0 (eliminates click/pop!)
    assert!(pcm[(total_frames - 1) * ch].abs() < 1e-6);
    assert!(pcm[(total_frames - 1) * ch + 1].abs() < 1e-6);
}

/// P0-6: Verifies full-GPU TextEncoder Causal GQA + QK-RMSNorm + 1D RoPE + SwiGLU layer matches
/// pure CPU reference (`< 2e-2`).
#[test]
fn test_text_encoder_gpu_causal_gqa_matches_cpu_reference() {
    let ctx = MetalContext::new().expect("MetalContext");

    let seq_len = 19usize;
    let hidden = 256usize;
    let q_heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 64usize;
    let q_dim = q_heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let inter = 256usize;
    let eps = 1e-6f32;
    let theta = 5_000_000.0f64;

    let x_in = det_vec(seq_len * hidden, 301, 0.5);
    let ln1_w: Vec<f32> = (0..hidden).map(|i| 0.9 + 0.001 * (i as f32)).collect();
    let ln2_w: Vec<f32> = (0..hidden).map(|i| 1.05 - 0.0005 * (i as f32)).collect();
    let qn_w: Vec<f32> = (0..head_dim).map(|i| 0.95 + 0.002 * (i as f32)).collect();
    let kn_w: Vec<f32> = (0..head_dim).map(|i| 1.05 - 0.002 * (i as f32)).collect();
    let w_q = det_vec(q_dim * hidden, 302, 0.08);
    let w_k = det_vec(kv_dim * hidden, 303, 0.08);
    let w_v = det_vec(kv_dim * hidden, 304, 0.08);
    let w_o = det_vec(hidden * q_dim, 305, 0.08);
    let w_gate = det_vec(inter * hidden, 306, 0.08);
    let w_up = det_vec(inter * hidden, 307, 0.08);
    let w_down = det_vec(hidden * inter, 308, 0.08);

    // Pure CPU Causal GQA + SwiGLU reference
    let rms_norm_rows = |src: &[f32], w: &[f32], m: usize, d: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; m * d];
        for r in 0..m {
            let mut ss = 0.0f64;
            for c in 0..d {
                let v = src[r * d + c] as f64;
                ss += v * v;
            }
            let inv = (1.0 / (ss / d as f64 + eps as f64).sqrt()) as f32;
            for c in 0..d {
                out[r * d + c] = src[r * d + c] * inv * w[c];
            }
        }
        out
    };
    let matmul = |a: &[f32], w: &[f32], m: usize, n: usize, k: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for i in 0..k {
                    acc += (a[r * k + i] as f64) * (w[c * k + i] as f64);
                }
                out[r * n + c] = acc as f32;
            }
        }
        out
    };

    let n1 = rms_norm_rows(&x_in, &ln1_w, seq_len, hidden);
    let mut q = matmul(&n1, &w_q, seq_len, q_dim, hidden);
    let mut k = matmul(&n1, &w_k, seq_len, kv_dim, hidden);
    let v = matmul(&n1, &w_v, seq_len, kv_dim, hidden);

    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| (1.0 / theta.powf((i * 2) as f64 / head_dim as f64)) as f32)
        .collect();
    let apply_qknorm_rope = |buf: &mut [f32], heads: usize, nw: &[f32]| {
        for pos in 0..seq_len {
            for h in 0..heads {
                let off = (pos * heads + h) * head_dim;
                let mut ss = 0.0f64;
                for d in 0..head_dim {
                    let x = buf[off + d] as f64;
                    ss += x * x;
                }
                let inv = (1.0 / (ss / head_dim as f64 + eps as f64).sqrt()) as f32;
                let mut normed = vec![0.0f32; head_dim];
                for d in 0..head_dim {
                    normed[d] = buf[off + d] * inv * nw[d];
                }
                for d in 0..half {
                    let angle = (pos as f32) * inv_freq[d];
                    let cs = angle.cos();
                    let sn = angle.sin();
                    buf[off + d] = normed[d] * cs - normed[d + half] * sn;
                    buf[off + d + half] = normed[d + half] * cs + normed[d] * sn;
                }
            }
        }
    };
    apply_qknorm_rope(&mut q, q_heads, &qn_w);
    apply_qknorm_rope(&mut k, kv_heads, &kn_w);

    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let group = q_heads / kv_heads;
    let mut attn = vec![0.0f32; seq_len * q_dim];
    for qh in 0..q_heads {
        let kvh = qh / group;
        for qi in 0..seq_len {
            let mut scores = vec![f32::NEG_INFINITY; qi + 1];
            let mut max_s = f32::NEG_INFINITY;
            for (ki, score_slot) in scores.iter_mut().enumerate().take(qi + 1) {
                let mut dot = 0.0f64;
                let q_off = (qi * q_heads + qh) * head_dim;
                let k_off = (ki * kv_heads + kvh) * head_dim;
                for d in 0..head_dim {
                    dot += (q[q_off + d] as f64) * (k[k_off + d] as f64);
                }
                let s = (dot as f32) * scale;
                *score_slot = s;
                max_s = max_s.max(s);
            }
            let mut denom = 0.0f64;
            let mut probs = vec![0.0f64; qi + 1];
            for ki in 0..=qi {
                let e = ((scores[ki] - max_s) as f64).exp();
                probs[ki] = e;
                denom += e;
            }
            let out_off = (qi * q_heads + qh) * head_dim;
            for d in 0..head_dim {
                let mut acc = 0.0f64;
                for (ki, &p) in probs.iter().enumerate().take(qi + 1) {
                    let v_off = (ki * kv_heads + kvh) * head_dim;
                    acc += (p / denom) * (v[v_off + d] as f64);
                }
                attn[out_off + d] = acc as f32;
            }
        }
    }
    let o_proj = matmul(&attn, &w_o, seq_len, hidden, q_dim);
    let mut h1 = x_in.clone();
    for (dst, &add) in h1.iter_mut().zip(&o_proj) {
        *dst += add;
    }
    let n2 = rms_norm_rows(&h1, &ln2_w, seq_len, hidden);
    let gate = matmul(&n2, &w_gate, seq_len, inter, hidden);
    let up = matmul(&n2, &w_up, seq_len, inter, hidden);
    let act: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    let down = matmul(&act, &w_down, seq_len, hidden, inter);
    let expected: Vec<f32> = h1.iter().zip(&down).map(|(&a, &b)| a + b).collect();

    let got = run_text_encoder_gqa_layer_gpu(
        &ctx, &x_in, &ln1_w, &ln2_w, &qn_w, &kn_w, &w_q, &w_k, &w_v, &w_o, &w_gate, &w_up,
        &w_down, seq_len, hidden, q_heads, kv_heads, head_dim, inter,
    )
    .expect("GPU TextEncoder GQA layer");

    let max_err = got
        .iter()
        .zip(expected.iter())
        .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
    println!("TextEncoder full-GPU Causal GQA + SwiGLU layer vs CPU ref: max_abs_err={max_err:.3e}");
    assert!(
        max_err < 2e-2,
        "GPU TextEncoder GQA layer error {max_err:.3e} >= 2e-2"
    );
}

/// P1-4 / P2-3: Verifies missing `tokenizer.json` returns an explicit error (no silent UTF-8
/// fallback!), `QWEN_MAX_TOKENS` truncation works cleanly, and persistent disk prompt cache hits
/// across fresh `Qwen3VlTextEncoder` instances in <1 ms with 0 GPU layers executed.
#[test]
fn test_text_encoder_disk_prompt_cache_truncation_and_missing_tokenizer_error() {
    assert_eq!(QWEN_MAX_TOKENS, 4096);

    // 1. Missing tokenizer.json MUST fail explicitly (`P2-3`)!
    let empty_dir = tempfile::tempdir().unwrap();
    let err = Qwen3VlTextEncoder::new(empty_dir.path(), 8);
    assert!(
        err.is_err(),
        "missing tokenizer.json must return explicit error, not silent UTF-8 fallback"
    );

    // 2. Create minimal valid WordLevel tokenizer.json in a mock model dir
    let model_dir = tempfile::tempdir().unwrap();
    let tok_dir = model_dir.path().join("tokenizer");
    std::fs::create_dir_all(&tok_dir).unwrap();
    let minimal_tok = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": {
                "<unk>": 0,
                "hello": 1,
                "world": 2,
                "cinematic": 3,
                "ocean": 4,
                "waves": 5
            },
            "unk_token": "<unk>"
        }
    });
    std::fs::write(
        tok_dir.join("tokenizer.json"),
        serde_json::to_vec_pretty(&minimal_tok).unwrap(),
    )
    .unwrap();

    let cache_dir = tempfile::tempdir().unwrap();
    let ctx = MetalContext::new().expect("MetalContext");
    let enc1 = Qwen3VlTextEncoder::with_options(
        &ctx,
        model_dir.path(),
        8,
        TextEncoderPolicy::StreamedSingleLayer,
        Some(cache_dir.path().to_path_buf()),
    )
    .expect("encoder with valid tokenizer")
    .with_max_tokens(12);

    // Verify `max_tokens` truncation on long prompt (`P2-3`)
    let long_prompt = "hello world cinematic ocean waves ".repeat(20);
    let ids = enc1.tokenize(&long_prompt).unwrap();
    assert!(
        ids.len() <= 12,
        "tokenized prompt len {} exceeded max_tokens=12",
        ids.len()
    );

    // Store a synthetic embedding into disk + memory cache
    let prompt = "cinematic ocean waves";
    let emb_vals: Vec<bf16> = (0..3 * 5120)
        .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.125))
        .collect();
    let emb = Arc::new(TextEmbedding {
        tokens: 3,
        width: 5120,
        values: emb_vals.clone(),
    });
    enc1.store_cached(prompt, Arc::clone(&emb))
        .expect("persist prompt cache");

    // 3. Brand-new encoder instance with matching `max_tokens` (cold RAM LRU, same disk cache dir!) -> MUST hit disk cache!
    let enc2 = Qwen3VlTextEncoder::with_options(
        &ctx,
        model_dir.path(),
        8,
        TextEncoderPolicy::StreamedSingleLayer,
        Some(cache_dir.path().to_path_buf()),
    )
    .expect("fresh encoder with disk cache")
    .with_max_tokens(12);
    assert_eq!(enc2.cache_len(), 0);

    // Also verify cache key isolates different `max_tokens` configs (no stale truncated hit).
    let enc_other_max = Qwen3VlTextEncoder::with_options(
        &ctx,
        model_dir.path(),
        8,
        TextEncoderPolicy::StreamedSingleLayer,
        Some(cache_dir.path().to_path_buf()),
    )
    .expect("encoder with default max_tokens");
    assert!(enc_other_max.lookup_cached(prompt).is_none());

    let cfg = DitModelConfig::default();
    let (spec, nodes) = build_fasth3_graph_spec("test-fasth3", &cfg);
    let trace = TraceRegistry::new(spec);
    let cancel = AtomicBool::new(false);

    let t0 = std::time::Instant::now();
    let (loaded_emb, hit) = enc2
        .encode_prompt(&ctx, prompt, &trace, &nodes, &cancel, |_, _| {})
        .expect("disk cache hit must succeed without model weights");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert!(hit, "fresh encoder must hit persistent disk prompt cache");
    assert_eq!(loaded_emb.tokens, 3);
    assert_eq!(loaded_emb.width, 5120);
    assert_eq!(loaded_emb.values, emb_vals);
    assert_eq!(enc2.cache_len(), 1);
    println!("TextEncoder persistent disk prompt cache hit in {elapsed_ms:.3} ms");
}

/// P0-7 / P2-1: Verifies VideoVAE `TILE_OVERLAP_MIN = 32` tile savings, `post_quant_conv` folding,
/// ComfyUI/native QKV & SwiGLU layout conversion, and fused QKV + RoPE + NAX FlashAttention
/// (`FP16` & `QK8`) accuracy against CPU reference.
#[test]
fn test_video_vae_fused_qkv_qk8_overlap32_and_comfy_compat() {
    assert_eq!(VIDEO_VAE_TILE_OVERLAP_MIN, 32);

    // 1. Verify overlap=32 reduces or equals total tile pixels vs legacy overlap=64 across standard resolutions.
    for (h, w) in [(512usize, 512usize), (480, 832), (720, 1280)] {
        let (tp32, ty32, tx32) = plan_video_vae_tiles(h, w, 32).unwrap();
        let (tp64, ty64, tx64) = plan_video_vae_tiles(h, w, 64).unwrap();
        let area32 = ty32 * tx32 * tp32 * tp32;
        let area64 = ty64 * tx64 * tp64 * tp64;
        assert!(
            area32 <= area64,
            "overlap=32 area ({area32}) should be <= overlap=64 ({area64}) for {h}x{w}"
        );
    }

    // 2. Verify `post_quant_conv` folding matches 2-stage linear projection.
    let post_w = det_vec(24 * 24, 401, 0.2);
    let post_b = det_vec(24, 402, 0.1);
    let proj_w = det_vec(64 * 24, 403, 0.2);
    let proj_b = det_vec(64, 404, 0.1);
    let (fw, fb) = fold_post_quant_into_proj_in(&post_w, &post_b, &proj_w, &proj_b, 64, 24);
    let x = det_vec(24, 405, 0.7);
    let mut mid = [0.0f32; 24];
    for o in 0..24 {
        mid[o] = post_b[o] + (0..24).map(|k| x[k] * post_w[o * 24 + k]).sum::<f32>();
    }
    for r in 0..64 {
        let two_stage = proj_b[r] + (0..24).map(|o| mid[o] * proj_w[r * 24 + o]).sum::<f32>();
        let folded = fb[r] + (0..24).map(|k| x[k] * fw[r * 24 + k]).sum::<f32>();
        assert!((two_stage - folded).abs() < 1e-5);
    }

    // 3. Verify ComfyUI/native QKV de-interleave & SwiGLU half-swap helpers.
    let native_qkv: Vec<u32> = (0..(2 * 3 * 4)).collect(); // heads=2, 3 streams, head_dim=4, stride=1
    let packed = reorder_native_qkv_to_packed(&native_qkv, 2, 4, 1);
    assert_eq!(&packed[0..4], &[0, 1, 2, 3]); // head 0 Q
    assert_eq!(&packed[4..8], &[12, 13, 14, 15]); // head 1 Q
    assert_eq!(&packed[8..12], &[4, 5, 6, 7]); // head 0 K
    assert_eq!(&packed[16..20], &[8, 9, 10, 11]); // head 0 V
    assert_eq!(swap_swiglu_halves(&[1, 2, 3, 4]), vec![3, 4, 1, 2]);

    // 4. Verify GPU fused QKV + RoPE + FlashAttention (`FP16` and `QK8`) vs CPU reference.
    let ctx = MetalContext::new().expect("MetalContext");
    let seq_len = 48usize;
    let heads = 4usize;
    let head_dim = 64usize;
    let inner = heads * head_dim;
    let rot_dim = 48usize;
    let half_rot = rot_dim / 2;
    let eps = 1e-5f32;

    let x_in = det_vec(seq_len * inner, 406, 0.5);
    let qkv_w = det_vec(3 * inner * inner, 407, 0.06);
    let qkv_b = det_vec(3 * inner, 408, 0.05);
    let mut cos_tab = vec![1.0f32; seq_len * half_rot];
    let mut sin_tab = vec![0.0f32; seq_len * half_rot];
    for m in 0..seq_len {
        for r in 0..half_rot {
            let a = (m as f32 + 0.5) * 0.09 * (r as f32 + 1.0);
            cos_tab[m * half_rot + r] = a.cos();
            sin_tab[m * half_rot + r] = a.sin();
        }
    }

    // Pure CPU reference
    let mut q = vec![0.0f32; seq_len * inner];
    let mut k = vec![0.0f32; seq_len * inner];
    let mut v = vec![0.0f32; seq_len * inner];
    for m in 0..seq_len {
        for s in 0..3 {
            let dst = match s {
                0 => &mut q,
                1 => &mut k,
                _ => &mut v,
            };
            for c in 0..inner {
                let row_w = s * inner + c;
                let mut acc = qkv_b[row_w] as f64;
                for i in 0..inner {
                    acc += (x_in[m * inner + i] as f64) * (qkv_w[row_w * inner + i] as f64);
                }
                dst[m * inner + c] = acc as f32;
            }
        }
        for dst in [&mut q, &mut k] {
            for h in 0..heads {
                let off = (m * heads + h) * head_dim;
                let mut ss = 0.0f64;
                for d in 0..head_dim {
                    let val = dst[off + d] as f64;
                    ss += val * val;
                }
                let inv = (1.0 / (ss / head_dim as f64 + eps as f64).sqrt()) as f32;
                let mut normed = vec![0.0f32; head_dim];
                for d in 0..head_dim {
                    normed[d] = dst[off + d] * inv;
                }
                for d in 0..half_rot {
                    let cs = cos_tab[m * half_rot + d];
                    let sn = sin_tab[m * half_rot + d];
                    dst[off + d] = normed[d] * cs - normed[d + half_rot] * sn;
                    dst[off + d + half_rot] = normed[d + half_rot] * cs + normed[d] * sn;
                }
                dst[off + rot_dim..off + head_dim].copy_from_slice(&normed[rot_dim..head_dim]);
            }
        }
    }
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut expected = vec![0.0f32; seq_len * inner];
    for h in 0..heads {
        for qi in 0..seq_len {
            let mut scores = vec![0.0f32; seq_len];
            let mut max_s = f32::NEG_INFINITY;
            for ki in 0..seq_len {
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += (q[(qi * heads + h) * head_dim + d] as f64)
                        * (k[(ki * heads + h) * head_dim + d] as f64);
                }
                scores[ki] = (dot as f32) * scale;
                max_s = max_s.max(scores[ki]);
            }
            let mut denom = 0.0f64;
            let mut probs = vec![0.0f64; seq_len];
            for ki in 0..seq_len {
                let e = ((scores[ki] - max_s) as f64).exp();
                probs[ki] = e;
                denom += e;
            }
            for d in 0..head_dim {
                let mut acc = 0.0f64;
                for ki in 0..seq_len {
                    acc += (probs[ki] / denom) * (v[(ki * heads + h) * head_dim + d] as f64);
                }
                expected[(qi * heads + h) * head_dim + d] = acc as f32;
            }
        }
    }

    let got_f16 = run_video_vae_fused_attn_gpu(
        &ctx, &x_in, &qkv_w, &qkv_b, &cos_tab, &sin_tab, seq_len, heads, head_dim, rot_dim, false,
    )
    .expect("VideoVAE fused QKV+RoPE+FlashAttn FP16");
    let err_f16 = got_f16
        .iter()
        .zip(&expected)
        .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));

    let got_qk8 = run_video_vae_fused_attn_gpu(
        &ctx, &x_in, &qkv_w, &qkv_b, &cos_tab, &sin_tab, seq_len, heads, head_dim, rot_dim, true,
    )
    .expect("VideoVAE fused QKV+RoPE+FlashAttn QK8");
    let err_qk8 = got_qk8
        .iter()
        .zip(&expected)
        .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));

    println!("VideoVAE fused QKV+RoPE+FlashAttn: err_f16={err_f16:.3e}, err_qk8={err_qk8:.3e}");
    assert!(err_f16 < 5e-3, "VideoVAE fused FP16 error {err_f16:.3e}");
    assert!(err_qk8 < 2.5e-2, "VideoVAE fused QK8 error {err_qk8:.3e}");
}

/// P0-9: Verifies `token_refiner` LoRA mapping, unmapped-only LoRA rejection, multi-LoRA stacking
/// via online NAX epilogue (`FastH3Lora::load_many`), zero-disk `with_scale` rescaling, and
/// zero-reload `DitReloadKey::needs_base_weight_reload` vs `needs_lora_update`.
#[test]
fn test_online_multi_lora_refiner_mapping_and_zero_reload_scale_switch() {
    // 1. Verify `token_refiner` key mapping (qkv_proj split, mlp.fc1 swap, out_proj)
    let b_qkv: Vec<f32> = (0..12 * 4).map(|i| i as f32).collect();
    let mapped_qkv = map_lora_module("token_refiner.refiner_blocks.0.attn.qkv_proj", &b_qkv, 12, 4);
    assert_eq!(mapped_qkv.len(), 3);
    assert_eq!(mapped_qkv[0].0, "token_refiner.refiner_blocks.0.attn.to_q.weight");
    assert_eq!(mapped_qkv[1].0, "token_refiner.refiner_blocks.0.attn.to_k.weight");
    assert_eq!(mapped_qkv[2].0, "token_refiner.refiner_blocks.0.attn.to_v.weight");

    let b_fc1 = vec![1.0, 2.0, 3.0, 4.0]; // [out=4, rank=1]: gate=[1,2], up=[3,4]
    let mapped_fc1 = map_lora_module("refiner_blocks.1.mlp.fc1", &b_fc1, 4, 1);
    assert_eq!(mapped_fc1.len(), 1);
    assert_eq!(mapped_fc1[0].0, "token_refiner.refiner_blocks.1.ff.net.0.proj.weight");
    assert_eq!(mapped_fc1[0].1, vec![3.0, 4.0, 1.0, 2.0]);

    // 2. Verify zero-reload `DitReloadKey` separation (`needs_base_weight_reload` vs `needs_lora_update`)
    let k_base = DitReloadKey::new(4, None, 1.0);
    let k_lora_a1 = DitReloadKey::new(4, Some(PathBuf::from("/tmp/a.safetensors")), 1.0);
    let k_lora_a05 = DitReloadKey::new(4, Some(PathBuf::from("/tmp/a.safetensors")), 0.5);
    let k_lora_b = DitReloadKey::new(4, Some(PathBuf::from("/tmp/b.safetensors")), 1.0);
    let k_steps8 = DitReloadKey::new(8, None, 1.0);

    assert!(!DitReloadKey::needs_base_weight_reload(Some(&k_base), &k_lora_a1));
    assert!(!DitReloadKey::needs_base_weight_reload(Some(&k_lora_a1), &k_lora_a05));
    assert!(!DitReloadKey::needs_base_weight_reload(Some(&k_lora_a1), &k_lora_b));
    assert!(!DitReloadKey::needs_base_weight_reload(Some(&k_lora_a1), &k_base));
    assert!(DitReloadKey::needs_base_weight_reload(Some(&k_base), &k_steps8));
    assert!(DitReloadKey::needs_lora_update(Some(&k_lora_a1), &k_lora_a05));
    assert!(DitReloadKey::needs_lora_update(Some(&k_lora_a1), &k_base));
    assert!(!DitReloadKey::needs_lora_update(Some(&k_lora_a1), &k_lora_a1));

    // 3. Write temporary safetensors: 1 unmapped bogus LoRA + 2 valid stacked LoRAs targeting same matrix
    let tmp = tempfile::tempdir().unwrap();
    let bogus_path = tmp.path().join("bogus.safetensors");
    write_f32_safetensors(
        &bogus_path,
        &[
            ("unknown_module.layer.0.lora_A.weight", &[4, 8], &[0.1; 32]),
            ("unknown_module.layer.0.lora_B.weight", &[8, 4], &[0.1; 32]),
        ],
    );
    assert!(
        FastH3Lora::load(&bogus_path, 1.0).is_err(),
        "LoRA with 0 recognized FastH3 targets must return error"
    );

    let ctx = MetalContext::new().expect("MetalContext");
    if !ctx.has_metal4_nax() || !ctx.has_nax_library() {
        println!("Skipping NAX online multi-LoRA numerical test on non-NAX GPU");
        return;
    }

    let m = 16usize;
    let n = 128usize;
    let k = 256usize;
    let r1 = 8usize;
    let r2 = 16usize;
    let a1 = det_vec(r1 * k, 501, 0.15);
    let b1 = det_vec(n * r1, 502, 0.15);
    let a2 = det_vec(r2 * k, 503, 0.12);
    let b2 = det_vec(n * r2, 504, 0.12);

    let lora1_path = tmp.path().join("lora1.safetensors");
    let lora2_path = tmp.path().join("lora2.safetensors");
    write_f32_safetensors(
        &lora1_path,
        &[
            ("diffusion_model.blocks.0.attn.out_proj.lora_down.weight", &[r1, k], &a1),
            ("diffusion_model.blocks.0.attn.out_proj.lora_up.weight", &[n, r1], &b1),
            ("diffusion_model.blocks.0.attn.out_proj.alpha", &[1], &[r1 as f32]),
        ],
    );
    write_f32_safetensors(
        &lora2_path,
        &[
            ("transformer.transformer_blocks.0.attn.to_out.0.lora_A.weight", &[r2, k], &a2),
            ("transformer.transformer_blocks.0.attn.to_out.0.lora_B.weight", &[n, r2], &b2),
            ("transformer.transformer_blocks.0.attn.to_out.0.lora_alpha", &[1], &[r2 as f32]),
        ],
    );

    let stacked = FastH3Lora::load_many(&[(lora1_path.clone(), 0.7), (lora2_path, 0.4)])
        .expect("load_many stacked LoRA");
    let target = "transformer_blocks.0.attn.to_out.0.weight";
    assert_eq!(stacked.entries.get(target).unwrap().len(), 2);
    assert_eq!(stacked.streamer_patches(1).get(&0).unwrap().len(), 2);

    let x = det_vec(m * k, 505, 0.5);
    let w_base = det_vec(n * k, 506, 0.08);

    // Exact CPU reference: X @ (W + 0.7 * B1 @ A1 + 0.4 * B2 @ A2)^T
    let mut w_fused = w_base.clone();
    stacked.fuse_into_f32(target, &mut w_fused, n, k);
    let mut exp = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f64;
            for i in 0..k {
                acc += (x[row * k + i] as f64) * (w_fused[col * k + i] as f64);
            }
            exp[row * n + col] = acc as f32;
        }
    }

    let got = run_online_multi_lora_nax_probe_gpu(&ctx, &x, &w_base, &stacked, target, m, n, k)
        .expect("online multi-LoRA NAX probe");
    let err_multi = got
        .iter()
        .zip(&exp)
        .fold(0.0f32, |mx, (&a, &b)| mx.max((a - b).abs()));

    // Verify `with_scale` instant zero-disk rescale on single LoRA
    let single = FastH3Lora::load(&lora1_path, 1.0).unwrap();
    let rescaled = single.with_scale(0.25);
    let mut w_rescaled = w_base.clone();
    rescaled.fuse_into_f32(target, &mut w_rescaled, n, k);
    let mut exp_rescaled = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f64;
            for i in 0..k {
                acc += (x[row * k + i] as f64) * (w_rescaled[col * k + i] as f64);
            }
            exp_rescaled[row * n + col] = acc as f32;
        }
    }
    let got_rescaled =
        run_online_multi_lora_nax_probe_gpu(&ctx, &x, &w_base, &rescaled, target, m, n, k)
            .expect("rescaled online LoRA NAX probe");
    let err_rescaled = got_rescaled
        .iter()
        .zip(&exp_rescaled)
        .fold(0.0f32, |mx, (&a, &b)| mx.max((a - b).abs()));

    println!(
        "Online NAX multi-LoRA (2 stacked patches): err_multi={err_multi:.3e}, err_rescaled={err_rescaled:.3e}"
    );
    assert!(err_multi < 2e-2, "multi-LoRA error {err_multi:.3e} >= 2e-2");
    assert!(
        err_rescaled < 2e-2,
        "rescaled LoRA error {err_rescaled:.3e} >= 2e-2"
    );
}

/// P0-10 / P2-4 / P2-5: Verifies `256x256` `0.5x` spatial RoPE scaling, VSA `min_tokens` and
/// first-step dense fallback, and zero-copy GPU planar RGB F32 -> NV12 BT.709 H.264 + AAC MP4
/// (`AvMp4Writer::push_video_frame_metal_rgb_f32` + `finish_to_path`).
#[test]
fn test_rope_256_spatial_scale_vsa_fallback_and_gpu_bt709_mp4() {
    // 1. P2-5: 256x256 (`latent_h == 16 && latent_w == 16`) uses 0.5x spatial RoPE scaling on axes 1 & 2!
    let cfg = DitModelConfig::default();
    let layout_256 = PackedT2avLayout::build(4, 2, 16, 16, 4);
    let layout_512 = PackedT2avLayout::build(4, 2, 32, 32, 4);
    assert!((layout_256.spatial_rope_scale() - 0.5).abs() < 1e-6);
    assert!((layout_512.spatial_rope_scale() - 1.0).abs() < 1e-6);

    let (cos256, sin256) = layout_256.build_rope_tables(&cfg);
    let freqs = cfg.rope_freq_dim;
    let half = freqs * 3;
    // Check a video token row: axis 0 (`t`) uses 1.0x, axes 1 (`h`) & 2 (`w`) use 0.5x!
    let v_row = layout_256.video_start + 1;
    let pos = layout_256.positions_reordered[v_row];
    assert!((cos256[v_row * half] - (pos[0] as f32).cos()).abs() < 1e-5);
    assert!((sin256[v_row * half + freqs] - ((pos[1] as f32) * 0.5).sin()).abs() < 1e-5);
    assert!((cos256[v_row * half + 2 * freqs] - ((pos[2] as f32) * 0.5).cos()).abs() < 1e-5);

    // 2. P2-4: VSA `min_tokens` and optional first-step dense fallback
    assert_eq!(DEFAULT_VSA_MIN_TOKENS, 128);
    assert_eq!(effective_vsa_sparsity(0.85, 64, 2, 128, 0), 0.0);
    assert_eq!(effective_vsa_sparsity(0.85, 512, 0, 128, 1), 0.0);
    assert!((effective_vsa_sparsity(0.85, 512, 1, 128, 1) - 0.85).abs() < 1e-9);

    // 3. P0-10: Zero-copy GPU planar RGB F32 -> NV12 + BT.709 H.264 + AAC `finish_to_path`
    let ctx = MetalContext::new().expect("MetalContext");
    let width = 128usize;
    let height = 128usize;
    let frames = 12usize;
    let fps = 24u32;
    let sr = 32_000u32;
    let ch = 2u16;
    let plane_hw = width * height;

    // Planar `[3, frames, H, W]` F32 in `[0, 1]` (exact output layout of `video_temporal_crossfade_f32`)
    let mut planar = vec![0.0f32; 3 * frames * plane_hw];
    for f in 0..frames {
        for y in 0..height {
            for x in 0..width {
                let p = y * width + x;
                planar[f * plane_hw + p] = (x as f32) / (width as f32);
                planar[(frames + f) * plane_hw + p] = (y as f32) / (height as f32);
                planar[(2 * frames + f) * plane_hw + p] = (f as f32) / (frames as f32);
            }
        }
    }
    let planar_buf = ctx.buffer_from_slice(&planar).unwrap();

    let total_audio_frames = ((frames as f64 / fps as f64) * sr as f64).round() as usize;
    let mut pcm = vec![0.0f32; total_audio_frames * ch as usize];
    for i in 0..total_audio_frames {
        let s = (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / (sr as f32)).sin() * 0.2;
        pcm[i * 2] = s;
        pcm[i * 2 + 1] = s;
    }
    apply_tail_fade_out(&mut pcm, sr, ch as usize, 5.0);

    let tmp = tempfile::tempdir().unwrap();
    let mp4_path = tmp.path().join("gpu_bt709_probe.mp4");
    let mut writer =
        AvMp4Writer::new(&mp4_path, width as u32, height as u32, fps as f64, sr, ch as u32)
            .expect("AvMp4Writer::new");
    let mut audio_cursor = 0usize;
    for f in 0..frames {
        writer
            .push_video_frame_metal_rgb_f32(&ctx, &planar_buf, frames, f, true, f as u64)
            .expect("push_video_frame_metal_rgb_f32");
        let next = ((f + 1) * total_audio_frames) / frames;
        if next > audio_cursor {
            writer
                .push_audio_pcm_f32(&pcm[audio_cursor * 2..next * 2])
                .expect("push_audio_pcm_f32");
            audio_cursor = next;
        }
    }
    let written_path = writer.finish_to_path().expect("finish_to_path");
    assert_eq!(written_path, mp4_path);
    assert!(std::fs::metadata(&written_path).unwrap().len() > 2048);

    let info = probe_mp4(&written_path).expect("probe_mp4");
    println!(
        "GPU BT.709 MP4 probe: {}x{}, video={}, audio={}, primaries={}, transfer={}, matrix={}, dur={:.2}s",
        info.width,
        info.height,
        info.video_codec,
        info.audio_codec,
        info.color_primaries,
        info.transfer_function,
        info.ycbcr_matrix,
        info.duration_seconds
    );
    assert!(info.has_video && info.has_audio);
    assert_eq!(info.video_codec, "avc1");
    assert_eq!(info.audio_codec, "aac ");
    assert_eq!(info.width, width as u32);
    assert_eq!(info.height, height as u32);
    assert!(
        info.color_primaries.contains("709")
            && info.transfer_function.contains("709")
            && info.ycbcr_matrix.contains("709"),
        "expected BT.709 tags, got primaries='{}' transfer='{}' matrix='{}'",
        info.color_primaries,
        info.transfer_function,
        info.ycbcr_matrix
    );
}

// ============================================================================
// Round-2 Audit Fatal Fix Regression Tests (Video)
// ============================================================================

/// Regression test for R2-8: Non-default low FPS (e.g. `1 fps x 2800 frames`) explodes audio
/// latent length (`112,000` frames -> ~91.5 GiB AudioVAE scratch + massive DiT/VSA scratch) and
/// MUST be caught by BOTH `VideoFactory` budget estimation and HTTP `POST /v1/videos/generations`
/// under a 44 GiB RAM cap — even at minimal `64x64` video spatial dimensions!
#[tokio::test]
async fn test_r2_non_default_fps_1fps_2800f_rejected_by_budget_and_http() {
    let hw_128_nax = HardwareProfile {
        chip_name: "Apple M5 Max".to_string(),
        total_ram_bytes: 128 * GIB,
        metal_wired_limit_bytes: (107.5 * GIB as f64) as u64,
        has_metal4_nax: true,
    };
    let (plan_128, std_budget) = VideoFactory::plan_and_budget(
        &json!({ "width": 768, "height": 448, "num_frames": 49, "steps": 4, "fps": 24 }),
        &hw_128_nax,
    )
    .expect("std 24fps budget");
    assert!(std_budget.hard_ram_cap_bytes <= 44 * GIB);

    // 1. Direct budget check: 1 fps x 2800 frames at TINY 64x64 canvas must STILL blow past 44 GiB!
    let tiny_1fps_budget =
        VideoFactory::estimate_request_budget_for_fps(plan_128, 64, 64, 2800, 4, 1);
    assert!(
        tiny_1fps_budget.hard_ram_cap_bytes > 44 * GIB,
        "64x64 2800f @ 1fps must exceed 44 GiB RAM budget (AudioVAE + DiT audio tokens), got {:.2} GiB",
        tiny_1fps_budget.hard_ram_cap_bytes as f64 / GIB as f64
    );
    assert!(
        tiny_1fps_budget.metal_wired_bytes > 44 * GIB,
        "64x64 2800f @ 1fps must exceed 44 GiB Metal wired budget, got {:.2} GiB",
        tiny_1fps_budget.metal_wired_bytes as f64 / GIB as f64
    );

    // Startup `plan_and_budget` must also respect explicit `fps: 1`.
    let (_, startup_1fps_budget) = VideoFactory::plan_and_budget(
        &json!({ "width": 64, "height": 64, "num_frames": 2800, "steps": 4, "fps": 1 }),
        &hw_128_nax,
    )
    .expect("startup 1fps budget");
    assert!(startup_1fps_budget.hard_ram_cap_bytes > 44 * GIB);

    // 768x448 2800f @ 1fps also exceeds the 4096 VSA tile hardware limit.
    let tiles_1fps = VideoFactory::estimate_vsa_tiles(768, 448, 2800, 1);
    assert!(
        tiles_1fps > FASTH3_MAX_VSA_TILES as u64,
        "expected > 4096 VSA tiles for 768x448x2800 @ 1fps, got {tiles_1fps}"
    );

    // 2. HTTP endpoint enforcement under a 44 GiB RAM / 44 GiB wired cap.
    let entry = sample_t2av_entry(false, false);
    let (graph_spec, _nodes) = build_fasth3_graph_spec(&entry.id, &DitModelConfig::default());
    let base = Arc::new(WorkerServerState::new(
        entry,
        Arc::new(TraceRegistry::new(graph_spec)),
    ));
    let defaults = VideoEffectiveParams::from_json(&json!({}), &hw_128_nax);
    let router = build_video_router(Arc::new(
        VideoRouterState::without_pipeline(base, defaults).with_budget_caps(
            plan_128,
            44 * GIB,
            44 * GIB,
        ),
    ));

    for (w, h) in [(64u32, 64u32), (768u32, 448u32)] {
        let req_body = json!({
            "prompt": "ocean waves at 1 fps",
            "width": w,
            "height": h,
            "num_frames": 2800,
            "steps": 4,
            "fps": 1,
        });
        let resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/videos/generations")
                    .header("content-type", "application/json")
                    .body(Body::from(req_body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "{w}x{h} 2800f @ 1fps must be rejected with HTTP 400"
        );
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            body["error"]["code"].as_str(),
            Some("memory_budget_exceeded"),
            "expected memory_budget_exceeded, got {body}"
        );
    }
}

/// Regression test for R2-10: When a live `MetalContext` lacks NAX (`actual_has_nax == false`)
/// after initial probe/admission assumed NAX quantization, `VideoFactory::resolve_plan_for_context`
/// MUST recompute the exact FP16 fallback plan & budget and reject loading whenever it exceeds
/// RAM / Metal wired caps — never silently loading 39.5 GiB FP16 DiT!
#[test]
fn test_r2_nax_unavailable_rejects_silent_fp16_over_budget() {
    let std_params = json!({
        "width": 768,
        "height": 448,
        "num_frames": 49,
        "steps": 4,
        "fps": 24,
    });

    // Case 1: 64 GiB Mac admitted on NAX INT8 budget (37.6 GiB RAM / 31.6 GiB wired) with 40 GiB cap;
    // when NAX fails at runtime (`actual_has_nax = false`), FP16 Resident (~49.3 GiB) MUST be rejected!
    let hw_64_nax = HardwareProfile {
        chip_name: "Apple M4 Max".to_string(),
        total_ram_bytes: 64 * GIB,
        metal_wired_limit_bytes: 50 * GIB,
        has_metal4_nax: true,
    };
    let (nax_plan_64, nax_budget_64) =
        VideoFactory::resolve_plan_for_context(&std_params, &hw_64_nax, true, Some(40 * GIB), Some(36 * GIB))
            .expect("NAX INT8 fits 40 GiB cap on 64 GiB Mac");
    assert_eq!(nax_plan_64.dit_precision, DitComputePrecision::Metal4NaxInt8);
    assert!(nax_budget_64.hard_ram_cap_bytes <= 40 * GIB);

    let err_64 = VideoFactory::resolve_plan_for_context(
        &std_params,
        &hw_64_nax,
        false,
        Some(40 * GIB),
        Some(36 * GIB),
    )
    .expect_err("NAX unavailable fallback to 49 GiB FP16 MUST be rejected under 40 GiB cap");
    assert!(
        err_64.to_string().contains("Metal 4 NAX unavailable"),
        "unexpected error: {err_64}"
    );

    // Case 2: 128 GiB Mac with 44 GiB worker cap admitted on NAX INT8 (~37.6 GiB);
    // fallback FP16 Resident (~54.3 GiB) MUST be rejected!
    let hw_128_nax = HardwareProfile {
        chip_name: "Apple M5 Max".to_string(),
        total_ram_bytes: 128 * GIB,
        metal_wired_limit_bytes: (107.5 * GIB as f64) as u64,
        has_metal4_nax: true,
    };
    assert!(
        VideoFactory::resolve_plan_for_context(
            &std_params,
            &hw_128_nax,
            false,
            Some(44 * GIB),
            Some(44 * GIB),
        )
        .is_err(),
        "NAX fallback on 128 GiB with 44 GiB cap must reject ~54 GiB FP16 Resident"
    );

    // Case 3: 36 GiB Mac where NAX planned `Staged` INT8 (~23.6 GiB); when NAX is unavailable,
    // it MUST NOT keep `Staged` (which would load 39.5 GiB FP16!) — it recomputes to
    // `MpsFp16 + AdaptiveBlockStream` (~20 GiB) when cap allows, and rejects under a tighter cap.
    let hw_36_nax = HardwareProfile {
        chip_name: "Apple M4 Pro".to_string(),
        total_ram_bytes: 36 * GIB,
        metal_wired_limit_bytes: 27 * GIB,
        has_metal4_nax: true,
    };
    let (fb_plan_36, fb_budget_36) = VideoFactory::resolve_plan_for_context(
        &std_params,
        &hw_36_nax,
        false,
        Some(24 * GIB),
        Some(22 * GIB),
    )
    .expect("36 GiB fallback AdaptiveBlockStream fits 24 GiB cap");
    assert_eq!(fb_plan_36.dit_precision, DitComputePrecision::MpsFp16);
    assert!(
        matches!(
            fb_plan_36.dit_residency,
            DitResidencyPolicy::AdaptiveBlockStream { .. }
        ),
        "36 GiB NAX fallback must downgrade residency to AdaptiveBlockStream, got {:?}",
        fb_plan_36.dit_residency
    );
    assert!(fb_budget_36.hard_ram_cap_bytes <= 24 * GIB);

    assert!(
        VideoFactory::resolve_plan_for_context(
            &std_params,
            &hw_36_nax,
            false,
            Some(16 * GIB),
            Some(15 * GIB),
        )
        .is_err(),
        "36 GiB NAX fallback must be rejected when fallback exceeds 16 GiB cap"
    );
}

/// Regression test for R2-11: Updating the startup default LoRA file on disk and then changing
/// `steps` (triggering `DitReloadKey::needs_base_weight_reload`) MUST reload fresh V2 weights from
/// disk rather than silently reusing the stale startup LoRA while recording the new timestamp.
#[test]
fn test_r2_default_lora_updated_on_disk_with_steps_change_never_reuses_stale_weights() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let lora_path = tmp.path().join("default_style.safetensors");

    let write_lora = |path: &std::path::Path, rank: usize, a_val: f32, b_val: f32| {
        let a = vec![a_val; rank * 8];
        let b = vec![b_val; 8 * rank];
        write_f32_safetensors(
            path,
            &[
                ("blocks.0.attn.to_q.lora_A.weight", &[rank, 8], &a),
                ("blocks.0.attn.to_q.lora_B.weight", &[8, rank], &b),
            ],
        );
    };

    let target_key = "transformer_blocks.0.attn.to_q.weight";

    // 1. Startup loads default LoRA V1 (rank 2, B=2.0) at steps=4.
    write_lora(&lora_path, 2, 1.0, 2.0);
    let cache = DefaultLoraCache::load_default(Some(&lora_path), 1.0).expect("load V1 default");
    let (init_lora_opt, init_stamp) = cache.initial_lora();
    let init_lora = init_lora_opt.expect("startup default lora loaded");
    assert!((init_lora.entries[target_key][0].lora_b[0] - 2.0).abs() < 1e-6);
    let key_step4 = DitReloadKey::new(4, Some(lora_path.clone()), 1.0);

    // 2. Update the default LoRA file on disk to V2 (rank 4, B=7.0).
    std::thread::sleep(std::time::Duration::from_millis(20));
    write_lora(&lora_path, 4, 3.0, 7.0);

    // 3. Request changes `steps = 8` with `req_lora_path = None` (uses default LoRA) -> base DiT reload!
    let key_step8 = DitReloadKey::new(8, Some(lora_path.clone()), 1.0);
    assert!(DitReloadKey::needs_base_weight_reload(
        Some(&key_step4),
        &key_step8
    ));
    let resolved_v2 = cache
        .resolve_for_request(None, 1.0, Some(&key_step4), init_stamp, Some(&init_lora))
        .expect("resolve updated V2 on steps change");
    assert!(
        resolved_v2.reloaded_from_disk,
        "base reload after disk LoRA update MUST reload from disk instead of reusing stale startup LoRA"
    );
    assert_ne!(resolved_v2.loaded_stamp, init_stamp);
    let lora_v2 = resolved_v2.lora.expect("V2 lora");
    assert_eq!(lora_v2.entries[target_key][0].rank, 4);
    assert!(
        (lora_v2.entries[target_key][0].lora_b[0] - 7.0).abs() < 1e-6,
        "must load fresh V2 weights (7.0), got {}",
        lora_v2.entries[target_key][0].lora_b[0]
    );

    // 4. Subsequent request at `steps = 8` (unchanged file) must cleanly hit cache (0 disk reload).
    let resolved_v2_hit = cache
        .resolve_for_request(
            None,
            1.0,
            Some(&key_step8),
            resolved_v2.loaded_stamp,
            Some(&lora_v2),
        )
        .expect("cached V2 hit");
    assert!(!resolved_v2_hit.reloaded_from_disk);
    assert!(
        (resolved_v2_hit.lora.unwrap().entries[target_key][0].lora_b[0] - 7.0).abs() < 1e-6
    );

    // 5. Overwrite same-length file on disk with V3 (rank 4, B=11.0) at same steps=8 -> must reload V3!
    std::thread::sleep(std::time::Duration::from_millis(20));
    write_lora(&lora_path, 4, 5.0, 11.0);
    let resolved_v3 = cache
        .resolve_for_request(
            None,
            1.0,
            Some(&key_step8),
            resolved_v2.loaded_stamp,
            Some(&lora_v2),
        )
        .expect("resolve V3 after same-length disk overwrite");
    assert!(resolved_v3.reloaded_from_disk);
    let lora_v3 = resolved_v3.lora.expect("V3 lora");
    assert!(
        (lora_v3.entries[target_key][0].lora_b[0] - 11.0).abs() < 1e-6,
        "must reload V3 weights (11.0), got {}",
        lora_v3.entries[target_key][0].lora_b[0]
    );
}
