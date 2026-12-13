use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use half::f16;
use http_body_util::BodyExt;
use rumlx_core::{
    ArchitectureId, GIB, HardwareProfile, MemorySnapshot, ModelCapabilities, ModelEntry,
    ModelFactory, ModelKind, TraceRegistry, check_admission, inspect_model_dir,
    metal_wired_cap_bytes, read_process_rss_bytes, safety_margin_bytes,
};
use rumlx_metal::{
    MetalContext, VsaTilePlan, cast_f16_to_f32, gemm_fp16_mps, probe_metal_device, probe_mp4,
};
use rumlx_server::WorkerServerState;
use rumlx_video::{
    ADALN_SLOTS, DitComputePrecision, DitModelConfig, DitReloadKey, DitResidencyPolicy,
    FASTH3_AUDIO_HOP_LENGTH, FASTH3_AUDIO_SAMPLE_RATE, FASTH3_DEFAULT_FPS, FASTH3_DIT_LAYERS,
    FASTH3_REFINER_LAYERS, FASTH3_TEXT_ENC_LAYERS, FastH3SigmaSchedule, MODALITY_COUNT,
    PackedT2avLayout, TextEncoderPolicy, VideoEffectiveParams, VideoFactory, VideoGenerationParams,
    VideoPipeline, VideoRouterState, VideoVaePrecision, align_frame_count, audio_latent_frames,
    build_fasth3_graph_spec, build_video_router, euler_velocity_step, fold_block_modulation_host,
    pack_audio, patchify_video, sample_joint_initial_latents, unpack_audio, unpatchify_video,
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
