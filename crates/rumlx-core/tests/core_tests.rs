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

    let defaults = serde_json::json!({ "language_only": false, "max_context": 32768, "enable_mtp": true });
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

    let flash_next = find("Qwen3.8-Flash-Next-Uncensored-GGUF");
    assert_eq!(flash_next.kind, ModelKind::Llm);
    assert_eq!(flash_next.arch, ArchitectureId::Qwen4Moe);
    assert!(flash_next.capabilities.chat);
    assert!(flash_next.capabilities.vision_input);
    assert_eq!(flash_next.default_params["is_gguf"], true);
    assert_eq!(flash_next.default_params["has_ssd_streaming_ple"], true);

    let inkling2 = find("Inkling-2-Mini-Uncensored-MLX-oQ8");
    assert_eq!(inkling2.kind, ModelKind::Llm);
    assert_eq!(inkling2.arch, ArchitectureId::Inkling2Loop);
    assert!(inkling2.capabilities.chat);
    assert!(inkling2.capabilities.vision_input);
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
    assert_eq!(
        inspect_model_dir(&qwen3_next_dir).unwrap().unwrap().arch,
        ArchitectureId::Qwen35
    );
    assert_eq!(
        inspect_model_dir(&inkling_small_dir).unwrap().unwrap().arch,
        ArchitectureId::InklingSmall
    );
    assert_eq!(
        inspect_model_dir(&gemma4_dir).unwrap().unwrap().arch,
        ArchitectureId::Gemma4
    );
    assert_eq!(
        inspect_model_dir(&ds_flash_dir).unwrap().unwrap().arch,
        ArchitectureId::DeepSeekV41Flash
    );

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
