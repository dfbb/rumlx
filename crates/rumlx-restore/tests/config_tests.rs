use std::fs;
use std::path::PathBuf;

use rumlx_core::{
    ArchitectureId, GIB, HardwareProfile, ModelCapabilities, ModelEntry, ModelFactory, ModelKind,
};
use rumlx_restore::{
    BlockResidency, DEFAULT_DECODER_FILENAME, OptProfile, PrecisionMode, ResolutionMode,
    RestoreConfigError, RestoreEffectiveParams, RestoreFactory, StepCacheMode,
    build_restore_graph_spec, compute_geometry, effective_decode_latent_step,
    normalize_decoder_filename, padded_frame_indices, resolve_cli_output_path,
    resolve_same_dir_output_path,
};
use serde_json::json;

#[test]
fn test_geometry_auto_480_720_and_odd_dims() {
    // 384x288 Auto -> 480p, 640x480, no right padding
    let g1 = compute_geometry(384, 288, 46, ResolutionMode::Auto).expect("384x288 Auto");
    assert_eq!(g1.orig_w, 384);
    assert_eq!(g1.orig_h, 288);
    assert_eq!(g1.target_h, 480);
    assert_eq!(g1.scaled_w, 640);
    assert_eq!(g1.padded_w, 640);
    assert_eq!(g1.pad_right, 0);
    assert_eq!(g1.orig_frames, 46);
    assert_eq!(g1.padded_frames, 49);

    // 384x288 P720 -> 720p, 960x720, no right padding
    let g2 = compute_geometry(384, 288, 46, ResolutionMode::P720).expect("384x288 P720");
    assert_eq!(g2.target_h, 720);
    assert_eq!(g2.scaled_w, 960);
    assert_eq!(g2.padded_w, 960);
    assert_eq!(g2.pad_right, 0);

    // 854x480 Auto -> 480p, scaled_w=854, padded_w=864, pad_right=10
    let g3 = compute_geometry(854, 480, 10, ResolutionMode::Auto).expect("854x480 Auto");
    assert_eq!(g3.target_h, 480);
    assert_eq!(g3.scaled_w, 854);
    assert_eq!(g3.padded_w, 864);
    assert_eq!(g3.pad_right, 10);

    // 854x481 Auto -> 720p, scaled_w=1278, padded_w=1280, pad_right=2
    let g4 = compute_geometry(854, 481, 10, ResolutionMode::Auto).expect("854x481 Auto");
    assert_eq!(g4.target_h, 720);
    assert_eq!(g4.scaled_w, 1278);
    assert_eq!(g4.padded_w, 1280);
    assert_eq!(g4.pad_right, 2);

    // 1x1000 P480 -> clamped to even >= 2, padded_w=16, pad_right=14
    let g5 = compute_geometry(1, 1000, 1, ResolutionMode::P480).expect("1x1000 P480");
    assert_eq!(g5.target_h, 480);
    assert_eq!(g5.scaled_w, 2);
    assert_eq!(g5.padded_w, 16);
    assert_eq!(g5.pad_right, 14);
    assert_eq!(g5.padded_frames, 1);

    // Zero dimensions or zero frames must fail fast.
    assert!(compute_geometry(0, 480, 10, ResolutionMode::Auto).is_err());
    assert!(compute_geometry(640, 0, 10, ResolutionMode::Auto).is_err());
    assert!(compute_geometry(640, 480, 0, ResolutionMode::Auto).is_err());
}

#[test]
fn test_padded_frame_indices_edge_cases() {
    assert_eq!(padded_frame_indices(0), Vec::<usize>::new());
    assert_eq!(padded_frame_indices(1), vec![0]);
    assert_eq!(padded_frame_indices(2), vec![0, 1, 1, 1, 1]);
    assert_eq!(padded_frame_indices(3), vec![0, 1, 2, 1, 0]);
    assert_eq!(padded_frame_indices(4), vec![0, 1, 2, 3, 2]);
    assert_eq!(padded_frame_indices(5), vec![0, 1, 2, 3, 4]);

    let idx_46 = padded_frame_indices(46);
    assert_eq!(idx_46.len(), 49);
    assert_eq!(&idx_46[..46], &(0..46).collect::<Vec<_>>()[..]);
    assert_eq!(&idx_46[44..], &[44, 45, 44, 43, 42]);

    let idx_92 = padded_frame_indices(92);
    assert_eq!(idx_92.len(), 93);
    assert_eq!(&idx_92[..92], &(0..92).collect::<Vec<_>>()[..]);
    assert_eq!(&idx_92[90..], &[90, 91, 90]);
}

#[test]
fn test_effective_decode_latent_step_2gib_guard() {
    // 960x720 -> z_h=90, z_w=120: 11*128*720*960*2 = 1_946_419_200 < 2^31 - 64 MiB
    assert_eq!(effective_decode_latent_step(4, 90, 120, false), (1, 2));
    assert_eq!(effective_decode_latent_step(4, 90, 120, true), (2, 3));

    // Ultra-wide 2160x720 -> z_h=90, z_w=270: exceeds 2 GiB - 64 MiB guard -> capped to (1, 2)
    assert_eq!(effective_decode_latent_step(4, 90, 270, true), (1, 2));

    // Zero spatial dims fall back safely to base_step.
    assert_eq!(effective_decode_latent_step(4, 0, 120, true), (1, 2));
    assert_eq!(effective_decode_latent_step(4, 90, 0, true), (1, 2));

    // Larger split_size uses base_step = split_size / 4.
    assert_eq!(effective_decode_latent_step(8, 90, 120, false), (2, 3));
}

#[test]
fn test_safe_output_path_collision_and_never_overwrite_input() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let input = tmp.path().join("test.mp4");
    fs::write(&input, b"source-video").unwrap();

    // First auto output: test_slp.mp4
    let out0 = resolve_same_dir_output_path(&input).expect("first output");
    assert_eq!(out0, tmp.path().join("test_slp.mp4"));

    // Existing test_slp.mp4 -> auto-number to test_slp_1.mp4
    fs::write(&out0, b"first-run").unwrap();
    let out1 = resolve_same_dir_output_path(&input).expect("second output");
    assert_eq!(out1, tmp.path().join("test_slp_1.mp4"));

    // Existing test_slp_1.mp4 -> auto-number to test_slp_2.mp4
    fs::write(&out1, b"second-run").unwrap();
    let out2 = resolve_same_dir_output_path(&input).expect("third output");
    assert_eq!(out2, tmp.path().join("test_slp_2.mp4"));

    // CLI output MUST NEVER overwrite input even when overwrite == true.
    let err = resolve_cli_output_path(&input, Some(&input), true)
        .expect_err("must reject output == input even with overwrite=true");
    assert!(
        matches!(err, RestoreConfigError::OutputMatchesInput { .. }),
        "expected OutputMatchesInput, got {err:?}"
    );

    // Dot-segment alias pointing to input must also be rejected.
    let dot_alias = tmp.path().join(".").join("test.mp4");
    let err_alias = resolve_cli_output_path(&input, Some(&dot_alias), true)
        .expect_err("must reject normalized alias of input");
    assert!(matches!(
        err_alias,
        RestoreConfigError::OutputMatchesInput { .. }
    ));

    // Explicit existing non-input output fails when overwrite=false, succeeds when overwrite=true.
    let err_exists = resolve_cli_output_path(&input, Some(&out0), false)
        .expect_err("must reject existing explicit output without --overwrite");
    assert!(matches!(
        err_exists,
        RestoreConfigError::OutputAlreadyExists { .. }
    ));

    let ok_overwrite = resolve_cli_output_path(&input, Some(&out0), true)
        .expect("explicit non-input output with --overwrite should succeed");
    assert_eq!(ok_overwrite, out0);

    // Default CLI output without --overwrite auto-numbers just like same-dir resolver.
    let cli_default = resolve_cli_output_path(&input, None, false).expect("cli default");
    assert_eq!(cli_default, out2);
}

#[test]
fn test_restore_factory_budget_tiers() {
    let factory = RestoreFactory;
    assert_eq!(factory.kind(), ModelKind::Restore);

    let entry = ModelEntry {
        id: "Topaz-StarLightPrecise".into(),
        name: "Topaz-StarLightPrecise".into(),
        path: PathBuf::from("/Volumes/DFBBDISK/ai/local/models/Topaz-StarLightPrecise"),
        kind: ModelKind::Restore,
        arch: ArchitectureId::TopazStarLightPrecise,
        capabilities: ModelCapabilities {
            video_restore: true,
            ..Default::default()
        },
        disk_bytes: 7 * GIB,
        default_params: json!({}),
    };
    assert!(factory.supports(&entry));

    let hw_128g = HardwareProfile {
        chip_name: "Apple M5 Max".into(),
        total_ram_bytes: 128 * GIB,
        metal_wired_limit_bytes: 96 * GIB,
        has_metal4_nax: true,
    };
    let hw_16g = HardwareProfile {
        chip_name: "Apple M3".into(),
        total_ram_bytes: 16 * GIB,
        metal_wired_limit_bytes: 12 * GIB,
        has_metal4_nax: false,
    };

    // 1. BF16 resident (7.0 / 5.0 / 10.5 / 12.0 GiB)
    let bf16_res = factory
        .estimate_budget(
            &entry,
            &json!({ "block_residency": "resident", "precision": "bf16" }),
            &hw_128g,
        )
        .expect("bf16 resident budget");
    assert_eq!(bf16_res.resident_weights_bytes, (7.0 * GIB as f64) as u64);
    assert_eq!(bf16_res.runtime_workspace_bytes, (5.0 * GIB as f64) as u64);
    assert_eq!(bf16_res.metal_wired_bytes, (10.5 * GIB as f64) as u64);
    assert_eq!(bf16_res.hard_ram_cap_bytes, (12.0 * GIB as f64) as u64);

    // 2. Q8 mixed resident (4.3 / 5.0 / 8.0 / 9.5 GiB)
    let q8_res = factory
        .estimate_budget(
            &entry,
            &json!({ "block_residency": "resident", "precision": "q8_mixed" }),
            &hw_128g,
        )
        .expect("q8 resident budget");
    assert_eq!(q8_res.resident_weights_bytes, (4.3 * GIB as f64) as u64);
    assert_eq!(q8_res.runtime_workspace_bytes, (5.0 * GIB as f64) as u64);
    assert_eq!(q8_res.metal_wired_bytes, (8.0 * GIB as f64) as u64);
    assert_eq!(q8_res.hard_ram_cap_bytes, (9.5 * GIB as f64) as u64);

    // 3. BF16 streaming (1.2 / 4.8 / 5.0 / 6.0 GiB), auto-selected on 16 GiB host
    let bf16_stream = factory
        .estimate_budget(&entry, &json!({}), &hw_16g)
        .expect("bf16 streaming budget");
    assert_eq!(
        bf16_stream.resident_weights_bytes,
        (1.2 * GIB as f64) as u64
    );
    assert_eq!(
        bf16_stream.runtime_workspace_bytes,
        (4.8 * GIB as f64) as u64
    );
    assert_eq!(bf16_stream.metal_wired_bytes, (5.0 * GIB as f64) as u64);
    assert_eq!(bf16_stream.hard_ram_cap_bytes, (6.0 * GIB as f64) as u64);

    // Streaming mode forces BF16 even if precision="q8_mixed" was requested.
    let eff_stream = RestoreEffectiveParams::from_json(
        &json!({ "block_residency": "streaming", "precision": "q8_mixed" }),
        Some(&hw_16g),
    )
    .expect("effective params");
    assert_eq!(eff_stream.block_residency, BlockResidency::Streaming);
    assert_eq!(eff_stream.effective_precision(), PrecisionMode::Bf16);
    assert_eq!(eff_stream.decoder, DEFAULT_DECODER_FILENAME);
    assert_eq!(eff_stream.step_cache_mode, StepCacheMode::TeaCache);
    assert_eq!(OptProfile::default(), OptProfile::Baseline);

    // Decoder normalization rejects path traversal and accepts aliases.
    assert_eq!(
        normalize_decoder_filename("m05").unwrap(),
        "vae_decoder_m05_bf16.safetensors"
    );
    assert_eq!(
        normalize_decoder_filename("m10").unwrap(),
        "vae_decoder_m10_bf16.safetensors"
    );
    assert!(normalize_decoder_filename("../evil.safetensors").is_err());

    // 5-node restore DAG spec check.
    let spec = build_restore_graph_spec("Topaz-StarLightPrecise");
    assert_eq!(spec.model_id, "Topaz-StarLightPrecise");
    assert_eq!(spec.arch, "topaz_starlight_precise");
    assert_eq!(spec.nodes.len(), 5);
    assert_eq!(spec.edges.len(), 4);
    let stages: Vec<&str> = spec.nodes.iter().map(|n| n.stage.as_str()).collect();
    assert_eq!(
        stages,
        vec![
            "ffmpeg_decode",
            "vae_encode",
            "nadit_3b",
            "vae_decode",
            "ffmpeg_encode"
        ]
    );
}
