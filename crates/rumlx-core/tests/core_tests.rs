use std::path::PathBuf;
use std::str::FromStr;

use rumlx_core::{
    ActiveAllocation, AdmissionError, ArchitectureId, GIB, GraphEdge, GraphNode, HardwareProfile,
    MachVmStats, MemoryBudget, MemorySnapshot, ModelGraphSpec, ModelKind, PersistedState,
    StateStore, TraceRegistry, check_admission, compute_effective_available_bytes, discover_models,
    hardware_default_params, inspect_model_dir, merge_params, metal_wired_cap_bytes,
    safety_margin_bytes,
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
