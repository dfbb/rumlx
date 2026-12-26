use std::path::PathBuf;
use std::str::FromStr;

use rumlx_core::{
    ActiveAllocation, AdmissionError, ArchitectureId, DiscoveryRejection, GIB, GraphEdge,
    GraphNode, HardwareProfile, MachVmStats, MemoryBudget, MemorySnapshot, ModelGraphSpec,
    ModelInspection, ModelKind, PersistedState, StateStore, TraceRegistry, check_admission,
    compute_effective_available_bytes, discover_models, hardware_default_params, inspect_model_dir,
    inspect_model_dir_with_reason, merge_params, metal_wired_cap_bytes, safety_margin_bytes,
};

#[test]
fn test_mach_vm_stats_no_double_count_speculative() {
    let stats = MachVmStats {
        free_count: 1000,
        speculative_count: 400,
        inactive_count: 500,
        purgeable_count: 100,
        page_size: 16384,
        ..Default::default()
    };
    let available = compute_effective_available_bytes(&stats, 64 * GIB);
    let expected = (1000 + 500 + 100) * 16384;
    let double_counted = (1000 + 400 + 500 + 100) * 16384;

    assert_eq!(available, expected);
    assert_ne!(available, double_counted);

    // Also verify clean active file-backed cache is accounted for without exceeding headroom.
    let file_cache_stats = MachVmStats {
        free_count: 100_000,
        speculative_count: 20_000,
        active_count: 5_000_000,
        inactive_count: 500_000,
        purgeable_count: 10_000,
        wire_count: 1_000_000,
        compressor_page_count: 200_000,
        external_page_count: 4_500_000,
        internal_page_count: 1_500_000,
        page_size: 16384,
    };
    let total_128g = 128 * GIB;
    let file_avail = compute_effective_available_bytes(&file_cache_stats, total_128g);
    let base_only = (100_000 + 500_000 + 10_000) * 16384;
    assert!(
        file_avail > base_only,
        "clean active file cache should increase effective available bytes"
    );
    assert!(file_avail <= total_128g);
}

#[test]
fn test_admission_rejects_unmaterialized_running_peak() {
    // Review Focus #1:
    // 64 GiB host, effective_available = 23 GiB, running Worker A (hard_ram_cap = 32 GiB,
    // current_rss = 12 GiB -> unspent = 20 GiB), candidate Worker B (hard_ram_cap = 10 GiB),
    // safety_margin = 8 GiB -> 20 + 10 + 8 = 38 GiB > 23 GiB -> MUST reject.
    let snap = MemorySnapshot {
        total_ram_bytes: 64 * GIB,
        effective_available_bytes: 23 * GIB,
        metal_wired_limit_bytes: 48 * GIB,
    };
    let active = vec![ActiveAllocation {
        kind: ModelKind::Llm,
        is_starting: false,
        budget: MemoryBudget {
            resident_weights_bytes: 24 * GIB,
            runtime_workspace_bytes: 8 * GIB,
            metal_wired_bytes: 20 * GIB,
            hard_ram_cap_bytes: 32 * GIB,
        },
        current_rss_bytes: 12 * GIB,
    }];
    let candidate = MemoryBudget {
        resident_weights_bytes: 6 * GIB,
        runtime_workspace_bytes: 4 * GIB,
        metal_wired_bytes: 8 * GIB,
        hard_ram_cap_bytes: 10 * GIB,
    };

    let err = check_admission(&candidate, &active, &snap)
        .expect_err("must reject when unspent_running + candidate + margin > available");
    match err {
        AdmissionError::InsufficientAvailableRam {
            required_bytes,
            available_bytes,
            unspent_running_bytes,
            starting_committed_bytes,
            safety_margin_bytes: margin,
        } => {
            assert_eq!(unspent_running_bytes, 20 * GIB);
            assert_eq!(starting_committed_bytes, 0);
            assert_eq!(margin, 8 * GIB);
            assert_eq!(required_bytes, 38 * GIB);
            assert_eq!(available_bytes, 23 * GIB);
        }
        other => panic!("expected InsufficientAvailableRam, got {other:?}"),
    }

    // With sufficient available RAM (38 GiB), the exact same candidate succeeds.
    let roomy_snap = MemorySnapshot {
        effective_available_bytes: 38 * GIB,
        ..snap
    };
    check_admission(&candidate, &active, &roomy_snap)
        .expect("should admit when effective_available covers unspent + candidate + margin");
}

#[test]
fn test_admission_rejects_metal_wired_overflow() {
    // 64 GiB host (metal_wired_limit = 48 GiB -> 90% cap = 43.2 GiB),
    // active wired 36 GiB + candidate 10 GiB = 46 GiB > 43.2 GiB -> MUST reject.
    let snap = MemorySnapshot {
        total_ram_bytes: 64 * GIB,
        effective_available_bytes: 56 * GIB,
        metal_wired_limit_bytes: 48 * GIB,
    };
    let active = vec![ActiveAllocation {
        kind: ModelKind::Llm,
        is_starting: false,
        budget: MemoryBudget {
            resident_weights_bytes: 32 * GIB,
            runtime_workspace_bytes: 4 * GIB,
            metal_wired_bytes: 36 * GIB,
            hard_ram_cap_bytes: 36 * GIB,
        },
        current_rss_bytes: 36 * GIB,
    }];
    let candidate = MemoryBudget {
        resident_weights_bytes: 8 * GIB,
        runtime_workspace_bytes: 2 * GIB,
        metal_wired_bytes: 10 * GIB,
        hard_ram_cap_bytes: 10 * GIB,
    };

    let err = check_admission(&candidate, &active, &snap)
        .expect_err("must reject when active wired + candidate wired > 0.90 * metal_wired_limit");
    match err {
        AdmissionError::MetalWiredLimitExceeded {
            required_bytes,
            limit_bytes,
        } => {
            assert_eq!(required_bytes, 46 * GIB);
            assert_eq!(limit_bytes, metal_wired_cap_bytes(48 * GIB));
        }
        other => panic!("expected MetalWiredLimitExceeded, got {other:?}"),
    }
}

#[test]
fn test_discovery_real_five_models() {
    let models_dir = PathBuf::from("/Volumes/DFBBDISK/ai/local/models");
    let entries = discover_models(&[models_dir]).expect("discover_models should succeed");
    for e in &entries {
        println!(
            "discovered: id={} kind={} arch={} disk={:.2} GiB caps={:?}",
            e.id,
            e.kind,
            e.arch,
            e.disk_bytes as f64 / GIB as f64,
            e.capabilities
        );
    }

    let find = |name: &str| {
        entries
            .iter()
            .find(|e| e.name == name)
            .unwrap_or_else(|| panic!("missing expected model `{name}` in discovered: {entries:#?}"))
    };

    // 1. Qwen4-35B-A3B-Uncensored-oQ6e-mtp (LLM)
    let llm = find("Qwen4-35B-A3B-Uncensored-oQ6e-mtp");
    assert_eq!(llm.kind, ModelKind::Llm);
    assert_eq!(llm.arch, ArchitectureId::Qwen4Moe);
    assert!(llm.capabilities.chat);
    assert!(llm.capabilities.vision_input);
    assert!(llm.disk_bytes > 0);

    // 2. Qwen-Image-2.1-Turbo (Image)
    let image = find("Qwen-Image-2.1-Turbo");
    assert_eq!(image.kind, ModelKind::Image);
    assert_eq!(image.arch, ArchitectureId::QwenImage21);
    assert!(image.capabilities.txt2img);
    assert!(image.capabilities.img2img);
    assert!(image.disk_bytes > 0);

    // 3. fish-audio-drama-3-4bit (TTS)
    let tts = find("fish-audio-drama-3-4bit");
    assert_eq!(tts.kind, ModelKind::Tts);
    assert_eq!(tts.arch, ArchitectureId::FishDrama3);
    assert!(tts.capabilities.tts);
    assert!(tts.capabilities.voice_clone_requires_ref_text);
    assert!(tts.disk_bytes > 0);

    // 4. cohere-transcribe-2.0-8bit (ASR)
    let asr = find("cohere-transcribe-2.0-8bit");
    assert_eq!(asr.kind, ModelKind::Asr);
    assert_eq!(asr.arch, ArchitectureId::CohereAsrV2);
    assert!(asr.capabilities.asr);
    assert!(asr.capabilities.word_timestamps);
    assert!(asr.disk_bytes > 0);

    // 5. FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree (Video)
    let video = find("FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree");
    assert_eq!(video.kind, ModelKind::Video);
    assert_eq!(video.arch, ArchitectureId::MiniMaxH3Fast);
    assert!(video.capabilities.t2av);
    assert!(!video.capabilities.ref2va);
    assert!(!video.capabilities.fl2va);
    assert_eq!(video.default_params["fps"], 24);
    assert!(video.disk_bytes > 0);
}

#[test]
fn test_video_discovery_defaults_24fps_and_disables_unimplemented_ref_capabilities() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let model_dir = tmp.path().join("Synthetic-FastH3-WithRef");
    std::fs::create_dir_all(model_dir.join("transformer_ref")).expect("mkdir transformer_ref");
    std::fs::write(
        model_dir.join("modular_model_index.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "_class_name": "MiniMaxH3Pipeline",
            "transformer": ["diffusers", "MiniMaxH3Transformer3DModel"]
        }))
        .unwrap(),
    )
    .expect("write modular_model_index.json");
    std::fs::write(
        model_dir.join("fastvideo_inference.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "task": "fl2va",
            "dmd_denoising_steps": [1000, 750, 500, 250],
            "vsa_tile_size": 64,
            "vsa_sparsity": 0.9
        }))
        .unwrap(),
    )
    .expect("write fastvideo_inference.json");

    let entry = inspect_model_dir(&model_dir)
        .expect("inspect_model_dir")
        .expect("should recognize MiniMaxH3 video directory");
    assert_eq!(entry.kind, ModelKind::Video);
    assert_eq!(entry.arch, ArchitectureId::MiniMaxH3Fast);
    assert!(entry.capabilities.t2av);
    assert!(
        !entry.capabilities.ref2va,
        "ref2va must remain disabled until reference conditioning pipeline is implemented"
    );
    assert!(
        !entry.capabilities.fl2va,
        "fl2va must remain disabled until reference conditioning pipeline is implemented"
    );
    assert_eq!(entry.default_params["fps"], 24);

    // Hardware-adaptive defaults must preserve 24 FPS and clamp low-RAM dimensions.
    let low_ram_hw = HardwareProfile {
        chip_name: "Apple M3".into(),
        total_ram_bytes: 16 * GIB,
        metal_wired_limit_bytes: 12 * GIB,
        has_metal4_nax: false,
    };
    let low_params = hardware_default_params(&entry, &low_ram_hw);
    assert_eq!(low_params["width"], 640);
    assert_eq!(low_params["height"], 384);
    assert_eq!(low_params["num_frames"], 33);
    assert_eq!(low_params["fps"], 24);

    let high_ram_hw = HardwareProfile {
        chip_name: "Apple M5 Max".into(),
        total_ram_bytes: 64 * GIB,
        metal_wired_limit_bytes: 48 * GIB,
        has_metal4_nax: true,
    };
    let high_params = hardware_default_params(&entry, &high_ram_hw);
    assert_eq!(high_params["width"], 768);
    assert_eq!(high_params["height"], 448);
    assert_eq!(high_params["num_frames"], 49);
    assert_eq!(high_params["fps"], 24);
}

#[test]
fn test_trace_registry_counts_and_reset() {
    let spec = ModelGraphSpec {
        model_id: "qwen4-test".into(),
        arch: "qwen4_moe".into(),
        nodes: vec![
            GraphNode {
                id: 0,
                label: "Layer 00 DeltaNet + MoE".into(),
                stage: "decoder".into(),
                layer_idx: Some(0),
                layer_type: "gated_deltanet".into(),
                num_experts: Some(256),
                top_k: Some(8),
            },
            GraphNode {
                id: 1,
                label: "LM Head".into(),
                stage: "head".into(),
                layer_idx: None,
                layer_type: "linear".into(),
                num_experts: None,
                top_k: None,
            },
        ],
        edges: vec![GraphEdge {
            from: 0,
            to: 1,
            label: None,
        }],
    };

    let registry = TraceRegistry::new(spec);
    assert!(!registry.expert_tracing_enabled());
    registry.set_expert_tracing(true);
    assert!(registry.expert_tracing_enabled());

    for _ in 0..10 {
        registry.inc_node(0);
    }
    registry.inc_node(1);
    registry.record_experts(0, &[42, 117, 42]);

    let snap = registry.snapshot();
    assert_eq!(snap.node_counts[0], 10);
    assert_eq!(snap.node_counts[1], 1);
    let experts = snap.expert_counts.get(&0).expect("node 0 expert histogram");
    assert_eq!(experts.len(), 256);
    assert_eq!(experts[42], 2);
    assert_eq!(experts[117], 1);
    assert_eq!(experts[0], 0);
    assert!(snap.expert_tracing_enabled);

    registry.reset();
    let after = registry.snapshot();
    assert!(after.node_counts.iter().all(|&c| c == 0));
    assert!(
        after
            .expert_counts
            .values()
            .all(|v| v.iter().all(|&c| c == 0))
    );
    assert!(after.generation > snap.generation);
}

#[test]
fn test_model_kind_ports_and_parsing() {
    assert_eq!(ModelKind::Llm.port_offset(), 1);
    assert_eq!(ModelKind::Image.port_offset(), 2);
    assert_eq!(ModelKind::Tts.port_offset(), 3);
    assert_eq!(ModelKind::Asr.port_offset(), 4);
    assert_eq!(ModelKind::Video.port_offset(), 5);

    assert_eq!(ModelKind::Llm.default_port(), 9001);
    assert_eq!(ModelKind::Video.default_port(), 9005);

    assert_eq!(ModelKind::Llm.port_for_serve(19000), 19001);
    assert_eq!(ModelKind::Video.port_for_serve(19000), 19005);

    for kind in ModelKind::ALL {
        assert_eq!(ModelKind::from_str(kind.as_str()).unwrap(), kind);
    }
    assert!(ModelKind::from_str("unknown").is_err());
}

#[test]
fn test_admission_total_budget_starting_and_16gb_margin() {
    // 16 GiB host: safety margin = min(4 GiB, 15% of 16 GiB) = 2.4 GiB
    let total_16g = 16 * GIB;
    let margin_16g = safety_margin_bytes(total_16g);
    assert_eq!(margin_16g, ((total_16g as u128) * 15 / 100) as u64);

    let snap_16g = MemorySnapshot {
        total_ram_bytes: total_16g,
        effective_available_bytes: total_16g,
        metal_wired_limit_bytes: (11.5 * (GIB as f64)) as u64,
    };
    let ok_budget = MemoryBudget {
        resident_weights_bytes: 8 * GIB,
        runtime_workspace_bytes: 4 * GIB,
        metal_wired_bytes: 10 * GIB,
        hard_ram_cap_bytes: 12 * GIB,
    };
    check_admission(&ok_budget, &[], &snap_16g).expect("12 GiB fits in 16 GiB with 2.4 GiB margin");

    let too_big = MemoryBudget {
        hard_ram_cap_bytes: 14 * GIB,
        ..ok_budget
    };
    let err = check_admission(&too_big, &[], &snap_16g)
        .expect_err("14 GiB + 2.4 GiB > 16 GiB must fail");
    assert!(matches!(err, AdmissionError::TotalBudgetExceeded { .. }));

    // Starting worker counts full hard_ram_cap_bytes even if RSS is still 0.
    let snap_64g = MemorySnapshot {
        total_ram_bytes: 64 * GIB,
        effective_available_bytes: 30 * GIB,
        metal_wired_limit_bytes: 48 * GIB,
    };
    let starting = vec![ActiveAllocation {
        kind: ModelKind::Image,
        is_starting: true,
        budget: MemoryBudget {
            resident_weights_bytes: 12 * GIB,
            runtime_workspace_bytes: 4 * GIB,
            metal_wired_bytes: 14 * GIB,
            hard_ram_cap_bytes: 16 * GIB,
        },
        current_rss_bytes: 0,
    }];
    let candidate = MemoryBudget {
        resident_weights_bytes: 6 * GIB,
        runtime_workspace_bytes: 2 * GIB,
        metal_wired_bytes: 8 * GIB,
        hard_ram_cap_bytes: 8 * GIB,
    };
    // 16 (starting) + 8 (candidate) + 8 (margin) = 32 GiB > 30 GiB available
    let err = check_admission(&candidate, &starting, &snap_64g).expect_err("starting committed");
    match err {
        AdmissionError::InsufficientAvailableRam {
            starting_committed_bytes,
            unspent_running_bytes,
            ..
        } => {
            assert_eq!(starting_committed_bytes, 16 * GIB);
            assert_eq!(unspent_running_bytes, 0);
        }
        other => panic!("expected InsufficientAvailableRam, got {other:?}"),
    }
}

#[test]
fn test_state_store_roundtrip_and_param_merge() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let store = StateStore::from_data_dir(tmp.path());

    // Missing file returns default empty state.
    let empty = store.load().expect("load missing");
    assert_eq!(empty, PersistedState::default());

    let mut state = PersistedState::default();
    state.model_params.insert(
        "Qwen4-35B-A3B-Uncensored-oQ6e-mtp".into(),
        serde_json::json!({ "language_only": true, "max_context": 16384 }),
    );
    store.save(&state).expect("save");
    let loaded = store.load().expect("reload");
    assert_eq!(loaded, state);

    let defaults =
        serde_json::json!({ "language_only": false, "max_context": 262_144, "enable_mtp": true });
    let merged = merge_params(
        &defaults,
        loaded.model_params.get("Qwen4-35B-A3B-Uncensored-oQ6e-mtp"),
    );
    assert_eq!(merged["language_only"], true);
    assert_eq!(merged["max_context"], 16384);
    assert_eq!(merged["enable_mtp"], true);
}

#[cfg(target_os = "macos")]
#[test]
fn test_macos_live_memory_snapshot_and_process_rss() {
    let snap = rumlx_core::read_memory_snapshot(96 * GIB).expect("read_memory_snapshot");
    assert!(snap.total_ram_bytes >= 16 * GIB);
    assert!(snap.effective_available_bytes > 0);
    assert!(snap.effective_available_bytes <= snap.total_ram_bytes);
    assert_eq!(snap.metal_wired_limit_bytes, 96 * GIB);

    let rss = rumlx_core::read_process_rss_bytes(std::process::id());
    let rss_bytes = rss.expect("read_process_rss_bytes should succeed for self");
    println!(
        "macOS live telemetry: chip={} total={:.2} GiB avail={:.2} GiB self_rss={:.2} MiB",
        rumlx_core::read_chip_name(),
        snap.total_ram_bytes as f64 / GIB as f64,
        snap.effective_available_bytes as f64 / GIB as f64,
        rss_bytes as f64 / (1024.0 * 1024.0),
    );
    assert!(rss_bytes > 0, "self RSS must be > 0");
    assert!(rss_bytes < 4 * GIB, "test process RSS should be reasonable");
}

#[test]
fn test_discovery_v2_real_all_local_models_2level_gguf_and_drafter_filter() {
    // 1. Scan real local models directory `/Volumes/DFBBDISK/ai/local/models`.
    let models_dir = PathBuf::from("/Volumes/DFBBDISK/ai/local/models");
    let entries =
        discover_models(std::slice::from_ref(&models_dir)).expect("discover_models should succeed");

    let find = |name: &str| {
        entries
            .iter()
            .find(|e| e.name == name)
            .unwrap_or_else(|| {
                panic!("missing expected model `{name}` in discovered: {entries:#?}")
            })
    };

    // Assert all 4 real LLMs are precisely recognized:
    let qwen4 = find("Qwen4-35B-A3B-Uncensored-oQ6e-mtp");
    assert_eq!(qwen4.kind, ModelKind::Llm);
    assert_eq!(qwen4.arch, ArchitectureId::Qwen4Moe);
    assert!(qwen4.capabilities.chat);
    assert!(qwen4.capabilities.vision_input);
    assert_eq!(qwen4.default_params["max_context"], 262_144);

    let flash_next = find("Qwen3.8-Flash-Next-Uncensored-GGUF");
    assert_eq!(flash_next.kind, ModelKind::Llm);
    assert_eq!(flash_next.arch, ArchitectureId::Qwen4Moe);
    assert!(flash_next.capabilities.chat);
    assert!(flash_next.capabilities.vision_input);
    assert_eq!(flash_next.default_params["is_gguf"], true);
    assert_eq!(flash_next.default_params["has_ssd_streaming_ple"], true);
    assert_eq!(flash_next.default_params["max_context"], 262_144);

    let inkling2 = find("Inkling-2-Mini-Uncensored-MLX-oQ8");
    assert_eq!(inkling2.kind, ModelKind::Llm);
    assert_eq!(inkling2.arch, ArchitectureId::Inkling2Loop);
    assert!(inkling2.capabilities.chat);
    assert!(inkling2.capabilities.vision_input);
    assert_eq!(inkling2.default_params["max_context"], 262_144);
    let quant_modes = inkling2.default_params["quantization_summary"]["modes"]
        .as_array()
        .expect("inkling2 quantization_summary.modes");
    let mode_strs: Vec<&str> = quant_modes.iter().filter_map(|v| v.as_str()).collect();
    assert!(mode_strs.contains(&"affine"));
    assert!(mode_strs.contains(&"nvfp4"));
    assert!(mode_strs.contains(&"mxfp8"));

    let hy_mt3 = find("Hy-MT3-30B-A3B-abliterated-MLX");
    assert_eq!(hy_mt3.kind, ModelKind::Llm);
    assert_eq!(hy_mt3.arch, ArchitectureId::Glm4MoeHyV3);
    assert!(hy_mt3.capabilities.chat);
    assert_eq!(hy_mt3.default_params["max_context"], 262_144);
    assert!(
        hy_mt3
            .path
            .ends_with("Hy-MT3-30B-A3B-abliterated-MLX/Hy-MT3-30B-A3B-abliterated-MLX-22GB"),
        "Hy-MT3 must point to 2-level weights subdir, got {}",
        hy_mt3.path.display()
    );
    assert!(hy_mt3.disk_bytes > 0);

    // Direct 2-level container inspection must also resolve to the nested weights subdir.
    let hy_direct = inspect_model_dir(&models_dir.join("Hy-MT3-30B-A3B-abliterated-MLX"))
        .expect("inspect_model_dir on 2-level container")
        .expect("Hy-MT3 container must resolve");
    assert_eq!(hy_direct.arch, ArchitectureId::Glm4MoeHyV3);
    assert_eq!(hy_direct.path, hy_mt3.path);

    // Assert all non-LLM modalities in real directory are precisely recognized:
    assert_eq!(find("Qwen-Image-2.1").arch, ArchitectureId::QwenImage21);
    assert_eq!(find("Qwen-Image-2.1-Turbo").arch, ArchitectureId::QwenImage21);
    assert_eq!(find("fish-audio-drama-3-4bit").arch, ArchitectureId::FishDrama3);
    assert_eq!(find("cohere-transcribe-2.0-8bit").arch, ArchitectureId::CohereAsrV2);
    assert_eq!(
        find("FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree").arch,
        ArchitectureId::MiniMaxH3Fast
    );

    // Assert exact LLM count = 4 and DFlash2 drafter subdir is NEVER listed as a standalone model.
    let llm_count = entries.iter().filter(|e| e.kind == ModelKind::Llm).count();
    assert_eq!(llm_count, 4, "expected exactly 4 LLMs, got {entries:#?}");
    assert!(
        !entries.iter().any(|e| {
            e.name.to_ascii_lowercase().contains("dflash")
                || e.id.to_ascii_lowercase().contains("dflash")
                || e.path.to_string_lossy().to_ascii_lowercase().contains("dflash")
        }),
        "Qwen4-35B-A3B-DFlash2 drafter subdirectory must NEVER be listed as an independent model"
    );

    // Direct inspection of the real DFlash2 drafter directory must return DraftOrAuxiliary rejection.
    let dflash_dir = models_dir
        .join("Qwen4-35B-A3B-Uncensored-oQ6e-mtp")
        .join("Qwen4-35B-A3B-DFlash2");
    assert!(
        inspect_model_dir(&dflash_dir)
            .expect("inspect_model_dir on drafter")
            .is_none()
    );
    match inspect_model_dir_with_reason(&dflash_dir).expect("inspect with reason on drafter") {
        ModelInspection::Rejected(DiscoveryRejection::DraftOrAuxiliary { reason }) => {
            assert!(!reason.is_empty());
        }
        other => panic!("expected DraftOrAuxiliary rejection for DFlash2 dir, got {other:?}"),
    }

    // 2. Synthetic tests: modern 7 families + oQh metadata + text_config.model_type + rejections.
    let tmp = tempfile::tempdir().expect("tempdir");
    let write_cfg = |rel: &str, val: serde_json::Value| {
        let dir = tmp.path().join(rel);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&val).unwrap(),
        )
        .unwrap();
        dir
    };

    // Modern architectures accepted
    let qwen35_dir = write_cfg(
        "Synth-Qwen35-MoE-oQh2",
        serde_json::json!({
            "model_type": "qwen3_5_moe",
            "text_config": { "model_type": "qwen3_5_moe_text", "num_hidden_layers": 40 },
            "omlx_oqh": { "version": 2 },
            "quantization": { "bits": 4, "group_size": 64, "mode": "affine" }
        }),
    );
    let qwen3_next_dir = write_cfg(
        "Synth-Qwen3-Next",
        serde_json::json!({
            "text_config": { "model_type": "qwen3_next", "num_hidden_layers": 36 }
        }),
    );
    let inkling_small_dir = write_cfg(
        "Synth-Inkling-Small",
        serde_json::json!({
            "model_type": "inkling_mm_model",
            "vision_config": {}
        }),
    );
    let gemma4_dir = write_cfg(
        "Synth-Gemma4-26B",
        serde_json::json!({
            "model_type": "gemma4_unified",
            "text_config": { "model_type": "gemma4_text", "num_hidden_layers": 30 }
        }),
    );
    let ds_flash_dir = write_cfg(
        "Synth-DeepSeek-V41-Flash-Q4",
        serde_json::json!({
            "model_type": "deepseek_v41",
            "num_hidden_layers": 32,
            "hidden_size": 3072,
            "n_routed_experts": 128,
            "moe_intermediate_size": 768,
            "quantization": { "bits": 4, "group_size": 64, "mode": "affine" }
        }),
    );

    // Draft / auxiliary directories rejected
    let aux_mtp = write_cfg(
        "Synth-Model_mtp",
        serde_json::json!({ "model_type": "qwen4_moe" }),
    );
    let aux_asst = write_cfg(
        "Synth-Gemma4_assistant",
        serde_json::json!({ "model_type": "gemma4_assistant" }),
    );
    let aux_tok = write_cfg(
        "tokenizer-compat",
        serde_json::json!({ "model_type": "qwen4_moe" }),
    );

    // Legacy architectures explicitly rejected
    let legacy_cases = [
        ("Legacy-Qwen2", "qwen2"),
        ("Legacy-Qwen2-MoE", "qwen2_moe"),
        ("Legacy-Qwen3", "qwen3"),
        ("Legacy-Qwen3-MoE", "qwen3_moe"),
        ("Legacy-DeepSeek-V3", "deepseek_v3"),
        ("Legacy-Gemma3", "gemma3"),
    ];
    let mut legacy_dirs = Vec::new();
    for (dir_name, mt) in legacy_cases {
        legacy_dirs.push((
            mt,
            write_cfg(dir_name, serde_json::json!({ "model_type": mt })),
        ));
    }

    // Oversized non-Flash DeepSeek-V4.1 explicitly rejected
    let giant_ds_dir = write_cfg(
        "Giant-DeepSeek-V41-Full",
        serde_json::json!({
            "model_type": "deepseek_v41",
            "num_hidden_layers": 61,
            "hidden_size": 7168,
            "n_routed_experts": 256,
            "moe_intermediate_size": 2048
        }),
    );

    // Verify accepted synthetic entries
    let q35 = inspect_model_dir(&qwen35_dir).unwrap().expect("qwen3_5_moe");
    assert_eq!(q35.arch, ArchitectureId::Qwen35);
    assert_eq!(q35.default_params["oqh_version"], 2);
    assert_eq!(q35.default_params["max_context"], 262_144);
    let q3_next = inspect_model_dir(&qwen3_next_dir).unwrap().unwrap();
    assert_eq!(q3_next.arch, ArchitectureId::Qwen35);
    assert_eq!(q3_next.default_params["max_context"], 262_144);
    let ink_small = inspect_model_dir(&inkling_small_dir).unwrap().unwrap();
    assert_eq!(ink_small.arch, ArchitectureId::InklingSmall);
    assert_eq!(ink_small.default_params["max_context"], 262_144);
    let g4 = inspect_model_dir(&gemma4_dir).unwrap().unwrap();
    assert_eq!(g4.arch, ArchitectureId::Gemma4);
    assert_eq!(g4.default_params["max_context"], 262_144);
    let dsf = inspect_model_dir(&ds_flash_dir).unwrap().unwrap();
    assert_eq!(dsf.arch, ArchitectureId::DeepSeekV41Flash);
    assert_eq!(dsf.default_params["max_context"], 262_144);

    // Verify draft/aux rejections
    for d in [&aux_mtp, &aux_asst, &aux_tok] {
        assert!(inspect_model_dir(d).unwrap().is_none());
        assert!(matches!(
            inspect_model_dir_with_reason(d).unwrap(),
            ModelInspection::Rejected(DiscoveryRejection::DraftOrAuxiliary { .. })
        ));
    }

    // Verify legacy rejections
    for (mt, d) in &legacy_dirs {
        assert!(inspect_model_dir(d).unwrap().is_none());
        match inspect_model_dir_with_reason(d).unwrap() {
            ModelInspection::Rejected(DiscoveryRejection::LegacyArchitecture {
                model_type,
                reason,
            }) => {
                assert_eq!(model_type, *mt);
                assert!(!reason.is_empty());
            }
            other => panic!("expected LegacyArchitecture rejection for {mt}, got {other:?}"),
        }
    }

    // Verify oversized non-Flash DeepSeek-V4.1 rejection
    assert!(inspect_model_dir(&giant_ds_dir).unwrap().is_none());
    match inspect_model_dir_with_reason(&giant_ds_dir).unwrap() {
        ModelInspection::Rejected(DiscoveryRejection::OversizedNonSingleMachine {
            model_type,
            reason,
        }) => {
            assert_eq!(model_type, "deepseek_v41");
            assert!(reason.contains("40") || reason.to_ascii_lowercase().contains("flash"));
        }
        other => panic!("expected OversizedNonSingleMachine rejection, got {other:?}"),
    }

    // `discover_models` over the synthetic tempdir must return ONLY the 5 valid modern entries.
    let synth_entries = discover_models(&[tmp.path().to_path_buf()]).unwrap();
    assert_eq!(
        synth_entries.len(),
        5,
        "only the 5 valid modern checkpoints should be discovered, got: {synth_entries:#?}"
    );

    // 3. Synthetic single-file GGUF checks: modern `qwen35moe` accepted, legacy `qwen3` &
    //    oversized non-Flash `deepseek_v41` (`block_count = 61`) explicitly rejected.
    let gguf_tmp = tempfile::tempdir().expect("gguf tempdir");
    let write_min_gguf = |filename: &str, arch: &str, block_count: Option<u32>| {
        let path = gguf_tmp.path().join(filename);
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // v3
        buf.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
        let kv_cnt: u64 = if block_count.is_some() { 2 } else { 1 };
        buf.extend_from_slice(&kv_cnt.to_le_bytes());
        // KV 0: general.architecture (string = type 8)
        let k0 = "general.architecture";
        buf.extend_from_slice(&(k0.len() as u64).to_le_bytes());
        buf.extend_from_slice(k0.as_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(arch.len() as u64).to_le_bytes());
        buf.extend_from_slice(arch.as_bytes());
        if let Some(bc) = block_count {
            let k1 = format!("{arch}.block_count");
            buf.extend_from_slice(&(k1.len() as u64).to_le_bytes());
            buf.extend_from_slice(k1.as_bytes());
            buf.extend_from_slice(&4u32.to_le_bytes()); // uint32
            buf.extend_from_slice(&bc.to_le_bytes());
        }
        std::fs::write(&path, &buf).unwrap();
        path
    };

    let gguf_q35 = write_min_gguf("Qwen35-MoE-Q4.gguf", "qwen35moe", Some(40));
    let gguf_legacy_q3 = write_min_gguf("Legacy-Qwen3-Q4.gguf", "qwen3", Some(32));
    let gguf_giant_ds = write_min_gguf("Giant-DSV41-Full.gguf", "deepseek_v41", Some(61));

    let q35_entry = inspect_model_dir(&gguf_q35).unwrap().expect("qwen35moe gguf");
    assert_eq!(q35_entry.arch, ArchitectureId::Qwen35);
    assert_eq!(q35_entry.default_params["is_gguf"], true);
    assert_eq!(q35_entry.default_params["max_context"], 262_144);

    assert!(inspect_model_dir(&gguf_legacy_q3).unwrap().is_none());
    assert!(matches!(
        inspect_model_dir_with_reason(&gguf_legacy_q3).unwrap(),
        ModelInspection::Rejected(DiscoveryRejection::LegacyArchitecture { .. })
    ));

    assert!(inspect_model_dir(&gguf_giant_ds).unwrap().is_none());
    assert!(matches!(
        inspect_model_dir_with_reason(&gguf_giant_ds).unwrap(),
        ModelInspection::Rejected(DiscoveryRejection::OversizedNonSingleMachine { .. })
    ));

    let gguf_discovered = discover_models(&[gguf_tmp.path().to_path_buf()]).unwrap();
    assert_eq!(gguf_discovered.len(), 1);
    assert_eq!(gguf_discovered[0].arch, ArchitectureId::Qwen35);
}

#[test]
fn test_pass_a_discovery_gguf_whitelist_deepseek_543b_and_honest_vision() {
    use serde_json::json;
    use std::fs;

    let tmp = tempfile::tempdir().expect("pass_a discovery tempdir");

    // 1. Real 40L x 5120 x 384E x 2304 (543.6B) quantized DeepSeek-V4.1-Flash MUST be admitted;
    //    >560B and unquantized 543.6B BF16 MUST be rejected.
    let ds_543b_q = tmp.path().join("DeepSeek-V4.1-Flash-543B-Q4");
    fs::create_dir_all(&ds_543b_q).unwrap();
    fs::write(
        ds_543b_q.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "model_type": "deepseek_v41",
            "num_hidden_layers": 40,
            "hidden_size": 5120,
            "n_routed_experts": 384,
            "moe_intermediate_size": 2304,
            "quantization": {"bits": 4, "group_size": 64, "mode": "affine"}
        }))
        .unwrap(),
    )
    .unwrap();
    let e_543b = inspect_model_dir(&ds_543b_q)
        .unwrap()
        .expect("real 543.6B quantized DeepSeek-V4.1 Flash must be recognized");
    assert_eq!(e_543b.arch, ArchitectureId::DeepSeekV41Flash);
    assert!(!e_543b.capabilities.vision_input);

    let ds_543b_bf16 = tmp.path().join("DeepSeek-V4.1-Flash-543B-BF16");
    fs::create_dir_all(&ds_543b_bf16).unwrap();
    fs::write(
        ds_543b_bf16.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "model_type": "deepseek_v41",
            "num_hidden_layers": 40,
            "hidden_size": 5120,
            "n_routed_experts": 384,
            "moe_intermediate_size": 2304
        }))
        .unwrap(),
    )
    .unwrap();
    assert!(matches!(
        inspect_model_dir_with_reason(&ds_543b_bf16).unwrap(),
        ModelInspection::Rejected(DiscoveryRejection::OversizedNonSingleMachine { .. })
    ));

    let ds_over_560b = tmp.path().join("DeepSeek-V4.1-Over560B");
    fs::create_dir_all(&ds_over_560b).unwrap();
    fs::write(
        ds_over_560b.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "model_type": "deepseek_v41",
            "num_hidden_layers": 40,
            "hidden_size": 5120,
            "n_routed_experts": 400,
            "moe_intermediate_size": 2400,
            "quantization": {"bits": 4, "group_size": 64, "mode": "affine"}
        }))
        .unwrap(),
    )
    .unwrap();
    assert!(matches!(
        inspect_model_dir_with_reason(&ds_over_560b).unwrap(),
        ModelInspection::Rejected(DiscoveryRejection::OversizedNonSingleMachine { .. })
    ));

    // 2. Honest `vision_input`: Qwen4 & Inkling2 with `vision_config` => true;
    //    Qwen3.5 / InklingSmall / Gemma4 with `vision_config` => false until wired!
    for (dir_name, mt, expect_vis) in [
        ("Qwen4-VL", "qwen4_moe", true),
        ("Inkling2-VL", "inkling2_loop", true),
        ("Qwen35-VL", "qwen3_5", false),
        ("InklingSmall-VL", "inkling", false),
        ("Gemma4-VL", "gemma4", false),
    ] {
        let d = tmp.path().join(dir_name);
        fs::create_dir_all(&d).unwrap();
        fs::write(
            d.join("config.json"),
            serde_json::to_string_pretty(&json!({
                "model_type": mt,
                "vision_config": {"hidden_size": 1024}
            }))
            .unwrap(),
        )
        .unwrap();
        let entry = inspect_model_dir(&d).unwrap().expect(dir_name);
        assert_eq!(
            entry.capabilities.vision_input, expect_vis,
            "vision_input mismatch for {dir_name} ({mt})"
        );
    }

    // 3. GGUF carrier whitelist: ONLY Qwen4Moe, Inkling2Loop, Qwen35 accepted;
    //    InklingSmall / Glm4MoeHyV3 / Gemma4 / valid-size DeepSeekV41Flash rejected!
    let write_min_gguf = |filename: &str, arch: &str, block_count: u32| {
        let path = tmp.path().join(filename);
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        let k0 = "general.architecture";
        buf.extend_from_slice(&(k0.len() as u64).to_le_bytes());
        buf.extend_from_slice(k0.as_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(arch.len() as u64).to_le_bytes());
        buf.extend_from_slice(arch.as_bytes());
        let k1 = format!("{arch}.block_count");
        buf.extend_from_slice(&(k1.len() as u64).to_le_bytes());
        buf.extend_from_slice(k1.as_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&block_count.to_le_bytes());
        fs::write(&path, &buf).unwrap();
        path
    };

    for (fname, arch, expected_arch) in [
        ("ok-qwen4.gguf", "qwen4exp", ArchitectureId::Qwen4Moe),
        ("ok-qwen35.gguf", "qwen35moe", ArchitectureId::Qwen35),
        ("ok-inkling2.gguf", "inkling2_loop", ArchitectureId::Inkling2Loop),
    ] {
        let p = write_min_gguf(fname, arch, 24);
        let entry = inspect_model_dir(&p).unwrap().expect(fname);
        assert_eq!(entry.arch, expected_arch);
        assert_eq!(entry.default_params["max_context"], 262_144, "GGUF {fname}");
    }

    for (fname, arch) in [
        ("rej-inkling-small.gguf", "inkling_small"),
        ("rej-glm4moe.gguf", "glm4_moe"),
        ("rej-hyv3.gguf", "hy_v3"),
        ("rej-gemma4.gguf", "gemma4"),
        ("rej-deepseek-v41.gguf", "deepseek_v41"),
    ] {
        let p = write_min_gguf(fname, arch, 32);
        let insp = inspect_model_dir_with_reason(&p).unwrap();
        assert!(
            matches!(insp, ModelInspection::Rejected(DiscoveryRejection::Unrecognized { ref reason }) if reason.contains("GGUF")),
            "unsupported GGUF `{fname}` ({arch}) must be rejected, got {insp:?}"
        );
    }
}

#[test]
fn test_model_kind_restore_contract() {
    assert_eq!(ModelKind::ALL.len(), 6);
    assert_eq!(ModelKind::Restore.port_offset(), 6);
    assert_eq!(ModelKind::Restore.default_port(), 9006);
    assert_eq!(ModelKind::Restore.port_for_serve(19000), 19006);
    assert_eq!(ModelKind::Restore.as_str(), "restore");
    assert_eq!("restore".parse::<ModelKind>().unwrap(), ModelKind::Restore);
    assert_eq!(
        "video_restore".parse::<ModelKind>().unwrap(),
        ModelKind::Restore
    );
    assert_eq!(
        ArchitectureId::TopazStarLightPrecise.as_str(),
        "topaz_starlight_precise"
    );

    // Backwards-compatible ModelCapabilities deserialization when `video_restore` is omitted.
    let legacy_caps: rumlx_core::ModelCapabilities = serde_json::from_value(serde_json::json!({
        "chat": true,
        "vision_input": false,
        "txt2img": false,
        "img2img": false,
        "tts": false,
        "voice_clone_requires_ref_text": false,
        "asr": false,
        "word_timestamps": false,
        "t2av": false,
        "fl2va": false,
        "ref2va": false
    }))
    .expect("legacy ModelCapabilities JSON should deserialize without video_restore");
    assert!(legacy_caps.chat);
    assert!(!legacy_caps.video_restore);
}

#[test]
fn test_discover_topaz_starlight_precise_shallow_no_recurse() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let slp_dir = tmp.path().join("Topaz-StarLightPrecise");
    std::fs::create_dir_all(slp_dir.join("nadit_blocks_3b/blocks")).unwrap();
    std::fs::create_dir_all(slp_dir.join("nadit_blocks_3b/io_components")).unwrap();

    for rel in [
        "nadit_blocks_3b/blocks/block_0000.safetensors",
        "nadit_blocks_3b/io_components/vid_in.safetensors",
        "vae_encoder_bf16.safetensors",
        "vae_decoder_bf16.safetensors",
        "pos_emb.pt",
        "neg_emb.pt",
    ] {
        std::fs::write(slp_dir.join(rel), b"stub").unwrap();
    }

    // Plant a decoy config.json inside nadit_blocks_3b/ to ensure level-1 match never recurses.
    std::fs::write(
        slp_dir.join("nadit_blocks_3b/config.json"),
        serde_json::to_vec(&serde_json::json!({ "model_type": "qwen4_moe" })).unwrap(),
    )
    .unwrap();

    let entries = discover_models(&[tmp.path().to_path_buf()]).expect("discover_models");
    assert_eq!(entries.len(), 1, "must discover exactly 1 entry: {entries:#?}");
    let entry = &entries[0];
    assert_eq!(entry.name, "Topaz-StarLightPrecise");
    assert_eq!(entry.kind, ModelKind::Restore);
    assert_eq!(entry.arch, ArchitectureId::TopazStarLightPrecise);
    assert!(entry.capabilities.video_restore);
    assert!(entry.disk_bytes > 0);
}

#[test]
fn test_hardware_default_params_topaz_slp() {
    let entry = rumlx_core::ModelEntry {
        id: "Topaz-StarLightPrecise".into(),
        name: "Topaz-StarLightPrecise".into(),
        path: PathBuf::from("/Volumes/DFBBDISK/ai/local/models/Topaz-StarLightPrecise"),
        kind: ModelKind::Restore,
        arch: ArchitectureId::TopazStarLightPrecise,
        capabilities: rumlx_core::ModelCapabilities {
            video_restore: true,
            ..Default::default()
        },
        disk_bytes: 7 * GIB,
        default_params: serde_json::json!({}),
    };

    let hw_128g = HardwareProfile {
        chip_name: "Apple M5 Max".into(),
        total_ram_bytes: 128 * GIB,
        metal_wired_limit_bytes: 96 * GIB,
        has_metal4_nax: true,
    };
    let params_128 = hardware_default_params(&entry, &hw_128g);
    assert_eq!(params_128["block_residency"], "resident");
    assert_eq!(params_128["precision"], "bf16");
    assert_eq!(params_128["resolution_mode"], "auto");
    assert_eq!(params_128["decoder"], "vae_decoder_bf16.safetensors");
    assert_eq!(params_128["step_cache_mode"], "tea_cache");
    assert_eq!(params_128["steps"], 50);
    assert_eq!(params_128["cfg_scale"], 7.5);
    assert_eq!(params_128["cfg_cache"], false);
    assert_eq!(params_128["noise_scale"], 0.25);
    assert_eq!(params_128["seed"], 42);
    assert_eq!(params_128["shared_noise"], false);
    assert_eq!(params_128["chunk_size"], 9);
    assert_eq!(params_128["overlap"], 3);
    assert_eq!(params_128["vae_split_size"], 4);

    let hw_16g = HardwareProfile {
        chip_name: "Apple M3".into(),
        total_ram_bytes: 16 * GIB,
        metal_wired_limit_bytes: 12 * GIB,
        has_metal4_nax: false,
    };
    let params_16 = hardware_default_params(&entry, &hw_16g);
    assert_eq!(params_16["block_residency"], "streaming");
    assert_eq!(params_16["precision"], "bf16");
    assert_eq!(params_16["steps"], 50);
    assert_eq!(params_16["cfg_scale"], 7.5);
    assert_eq!(params_16["cfg_cache"], false);
}

#[test]
fn test_hardware_default_params_all_modern_llm_default_to_256k() {
    use rumlx_core::{ModelCapabilities, ModelEntry};

    assert_eq!(rumlx_core::DEFAULT_TEXT_MAX_CONTEXT, 262_144);

    let hw_128g = HardwareProfile {
        chip_name: "Apple M5 Max".into(),
        total_ram_bytes: 128 * GIB,
        metal_wired_limit_bytes: 108 * GIB,
        has_metal4_nax: true,
    };
    let hw_16g = HardwareProfile {
        chip_name: "Apple M3".into(),
        total_ram_bytes: 16 * GIB,
        metal_wired_limit_bytes: 12 * GIB,
        has_metal4_nax: false,
    };

    for arch in ArchitectureId::all_modern_llm() {
        let empty_entry = ModelEntry {
            id: format!("synth-empty-{}", arch.as_str()),
            name: format!("synth-empty-{}", arch.as_str()),
            path: PathBuf::from(format!("/nonexistent/synth-empty-{}", arch.as_str())),
            kind: ModelKind::Llm,
            arch: arch.clone(),
            capabilities: ModelCapabilities {
                chat: true,
                ..Default::default()
            },
            disk_bytes: 18 * GIB,
            default_params: serde_json::json!({}),
        };

        for (label, hw) in [("128G", &hw_128g), ("16G", &hw_16g)] {
            let params = hardware_default_params(&empty_entry, hw);
            assert_eq!(
                params["max_context"], 262_144,
                "{arch:?} on {label} must default empty default_params max_context to 262_144"
            );
        }

        let explicit_entry = ModelEntry {
            default_params: serde_json::json!({ "max_context": 65536 }),
            ..empty_entry
        };
        for (label, hw) in [("128G", &hw_128g), ("16G", &hw_16g)] {
            let params = hardware_default_params(&explicit_entry, hw);
            assert_eq!(
                params["max_context"], 65536,
                "{arch:?} on {label} must preserve explicit max_context override"
            );
        }
    }
}

#[test]
fn test_arch_default_params_all_12_architectures_and_unknown() {
    use rumlx_core::{
        DEFAULT_TEXT_MAX_CONTEXT, TOPAZ_SLP_DEFAULT_DECODER, TOPAZ_SLP_DEFAULT_STEP_CACHE,
        arch_default_params,
    };

    let cases: &[(ArchitectureId, &[(&str, serde_json::Value)])] = &[
        (
            ArchitectureId::Qwen4Moe,
            &[
                ("max_context", serde_json::json!(DEFAULT_TEXT_MAX_CONTEXT)),
                ("ple_mode", serde_json::json!("ssd")),
                ("kv_cache_bits", serde_json::json!(8)),
                ("dflash_enabled", serde_json::json!(true)),
            ],
        ),
        (
            ArchitectureId::Qwen35,
            &[
                ("max_context", serde_json::json!(DEFAULT_TEXT_MAX_CONTEXT)),
                ("kv_cache_bits", serde_json::Value::Null),
            ],
        ),
        (
            ArchitectureId::Inkling2Loop,
            &[("max_context", serde_json::json!(DEFAULT_TEXT_MAX_CONTEXT))],
        ),
        (
            ArchitectureId::InklingSmall,
            &[("max_context", serde_json::json!(DEFAULT_TEXT_MAX_CONTEXT))],
        ),
        (
            ArchitectureId::Glm4MoeHyV3,
            &[("max_context", serde_json::json!(DEFAULT_TEXT_MAX_CONTEXT))],
        ),
        (
            ArchitectureId::Gemma4,
            &[("max_context", serde_json::json!(DEFAULT_TEXT_MAX_CONTEXT))],
        ),
        (
            ArchitectureId::DeepSeekV41Flash,
            &[
                ("max_context", serde_json::json!(DEFAULT_TEXT_MAX_CONTEXT)),
                ("engram_mode", serde_json::json!("ssd")),
            ],
        ),
        (
            ArchitectureId::QwenImage21,
            &[
                ("width", serde_json::json!(1024)),
                ("height", serde_json::json!(1024)),
                ("steps", serde_json::json!(40)),
                ("text_encoder_policy", serde_json::json!("unload_after_encode")),
            ],
        ),
        (
            ArchitectureId::FishDrama3,
            &[
                ("temperature", serde_json::json!(0.8)),
                ("max_new_tokens", serde_json::json!(2048)),
            ],
        ),
        (
            ArchitectureId::CohereAsrV2,
            &[
                ("language", serde_json::json!("auto")),
                ("word_timestamps", serde_json::json!(true)),
            ],
        ),
        (
            ArchitectureId::MiniMaxH3Fast,
            &[
                ("width", serde_json::json!(1280)),
                ("height", serde_json::json!(720)),
                ("num_frames", serde_json::json!(81)),
                ("residency", serde_json::json!("adaptive_block_stream")),
            ],
        ),
        (
            ArchitectureId::TopazStarLightPrecise,
            &[
                ("block_residency", serde_json::json!("resident")),
                ("precision", serde_json::json!("bf16")),
                ("decoder", serde_json::json!(TOPAZ_SLP_DEFAULT_DECODER)),
                ("step_cache_mode", serde_json::json!(TOPAZ_SLP_DEFAULT_STEP_CACHE)),
                ("steps", serde_json::json!(50)),
                ("cfg_scale", serde_json::json!(7.5)),
            ],
        ),
    ];

    assert_eq!(cases.len(), 12);
    for (arch, expected_fields) in cases {
        let params = arch_default_params(arch);
        assert!(params.is_object(), "{arch:?} defaults must be a JSON object");
        for (key, expected_val) in *expected_fields {
            assert_eq!(
                &params[*key], expected_val,
                "{arch:?} field `{key}` mismatch"
            );
        }
    }

    assert_eq!(
        arch_default_params(&ArchitectureId::Unknown("custom_arch".to_string())),
        serde_json::json!({})
    );
}

#[test]
fn test_model_kind_metadata_all_six_kinds() {
    let cases = [
        (
            ModelKind::Llm,
            "LLM",
            "LLM",
            1,
            9001,
            ArchitectureId::Qwen4Moe,
            "/v1/chat/completions",
            false,
        ),
        (
            ModelKind::Image,
            "Image",
            "IMG",
            2,
            9002,
            ArchitectureId::QwenImage21,
            "/v1/images/generations",
            false,
        ),
        (
            ModelKind::Tts,
            "TTS",
            "TTS",
            3,
            9003,
            ArchitectureId::FishDrama3,
            "/v1/audio/speech",
            false,
        ),
        (
            ModelKind::Asr,
            "ASR",
            "ASR",
            4,
            9004,
            ArchitectureId::CohereAsrV2,
            "/v1/audio/transcriptions",
            false,
        ),
        (
            ModelKind::Video,
            "Video",
            "VID",
            5,
            9005,
            ArchitectureId::MiniMaxH3Fast,
            "/v1/videos/generations",
            false,
        ),
        (
            ModelKind::Restore,
            "Restore",
            "SLP",
            6,
            9006,
            ArchitectureId::TopazStarLightPrecise,
            "/v1/restore/jobs",
            true,
        ),
    ];

    assert_eq!(ModelKind::ALL.len(), cases.len());
    for (kind, label, badge, offset, default_port, arch, endpoint, local_only) in cases {
        let meta = kind.metadata();
        assert_eq!(meta.kind, kind);
        assert_eq!(meta.label, label);
        assert_eq!(meta.badge, badge);
        assert_eq!(meta.port_offset, offset);
        assert_eq!(meta.default_port, default_port);
        assert_eq!(meta.default_arch, arch);
        assert_eq!(meta.primary_endpoint, endpoint);
        assert_eq!(meta.local_only, local_only);
    }
}

#[test]
fn test_param_enums_schema_contains_canonical_keys() {
    use rumlx_core::param_enums_schema;

    let schema = param_enums_schema();
    let obj = schema.as_object().expect("param_enums_schema must be object");
    for key in [
        "ple_mode",
        "engram_mode",
        "kv_cache_bits",
        "text_encoder_policy",
        "compute_mode",
        "residency",
        "block_residency",
        "precision",
        "resolution_mode",
        "decoder",
        "step_cache_mode",
    ] {
        let arr = obj
            .get(key)
            .and_then(|v| v.as_array())
            .unwrap_or_else(|| panic!("missing array enum key `{key}`"));
        assert!(!arr.is_empty(), "enum key `{key}` must be non-empty");
    }
    assert!(obj["step_cache_mode"].as_array().unwrap().contains(&serde_json::json!("tea_cache")));
    assert!(obj["kv_cache_bits"].as_array().unwrap().contains(&serde_json::json!(8)));
}

#[test]
fn test_load_models_toml_and_collect_scan_dirs_precedence() {
    use rumlx_core::{ModelsToml, collect_scan_dirs, load_models_toml};

    let tmp = tempfile::tempdir().expect("tempdir");

    // Missing file returns default.
    assert_eq!(load_models_toml(tmp.path()), ModelsToml::default());

    // Invalid TOML returns default without panicking.
    let toml_path = tmp.path().join("models.toml");
    std::fs::write(&toml_path, "models_dirs = [unclosed").unwrap();
    assert_eq!(load_models_toml(tmp.path()), ModelsToml::default());

    // Valid TOML parses dirs, aliases, and params.
    std::fs::write(
        &toml_path,
        r#"
models_dirs = ["/toml/dir-a", "/shared/dir"]

[aliases]
fast = "mock-fast"

[params.mock-fast]
steps = 12
"#,
    )
    .unwrap();
    let parsed = load_models_toml(tmp.path());
    assert_eq!(
        parsed.models_dirs,
        vec![PathBuf::from("/toml/dir-a"), PathBuf::from("/shared/dir")]
    );
    assert_eq!(parsed.aliases.get("fast").map(String::as_str), Some("mock-fast"));
    assert_eq!(parsed.params["mock-fast"]["steps"], 12);

    // Precedence: cli_dirs -> persisted.models_dirs -> toml_cfg.models_dirs, deduplicated.
    let cli_dirs = vec![PathBuf::from("/cli/dir"), PathBuf::from("/shared/dir")];
    let persisted = PersistedState {
        models_dirs: vec![
            PathBuf::from("/persisted/dir"),
            PathBuf::from("/cli/dir"),
            PathBuf::from("/toml/dir-a"),
        ],
        ..Default::default()
    };
    let merged = collect_scan_dirs(&cli_dirs, &persisted, &parsed);
    assert_eq!(
        merged,
        vec![
            PathBuf::from("/cli/dir"),
            PathBuf::from("/shared/dir"),
            PathBuf::from("/persisted/dir"),
            PathBuf::from("/toml/dir-a"),
        ]
    );
}
