use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;

use rumlx_core::{
    ArchitectureId, GIB, HardwareProfile, ModelCapabilities, ModelEntry, ModelFactory, ModelKind,
};
use rumlx_restore::{
    BlockResidency, DEFAULT_DECODER_FILENAME, DEFAULT_FB_THRESH, DEFAULT_MAG_THRESH,
    DEFAULT_Q8_START_BLOCK, DEFAULT_TAYLOR_THRESH, DEFAULT_TEA_THRESH, DEFAULT_VEL_THRESH,
    JobCancelState, OptProfile, PipelineError, PrecisionMode, ResolutionMode, RestoreConfigError,
    RestoreEffectiveParams, RestoreFactory, RestoreJobParams, RestoreOptOverrides, RestorePolicy,
    StepCacheMode, build_restore_graph_spec, check_job_memory_budget, compute_geometry,
    default_step_cache_for_profile, effective_decode_latent_step, estimate_restore_budget,
    normalize_decoder_filename, padded_frame_indices, paths_refer_to_same_file,
    profile_for_step_cache, resolve_cli_output_path, resolve_same_dir_output_path,
    resolve_step_cache_for_profile, validate_profile_and_cache, write_bytes_atomic,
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

    let make_hw = |ram_gib: u64, wired_gib: u64| HardwareProfile {
        chip_name: format!("Apple Silicon {ram_gib}G"),
        total_ram_bytes: ram_gib * GIB,
        metal_wired_limit_bytes: wired_gib * GIB,
        has_metal4_nax: ram_gib >= 64,
    };

    let hw_16g = make_hw(16, 12);
    let hw_24g = make_hw(24, 18);
    let hw_36g = make_hw(36, 27);
    let hw_48g = make_hw(48, 36);
    let hw_128g = make_hw(128, 96);

    // 1. 16 GiB host: Auto -> Streaming + 480p (weights 1.2, workspace 9.5, wired 10.0, cap 10.7 GiB)
    let b16 = factory
        .estimate_budget(&entry, &json!({}), &hw_16g)
        .expect("16G auto budget");
    assert_eq!(b16.resident_weights_bytes, (1.2 * GIB as f64) as u64);
    assert_eq!(b16.runtime_workspace_bytes, (9.5 * GIB as f64) as u64);
    assert_eq!(b16.metal_wired_bytes, (10.0 * GIB as f64) as u64);
    assert_eq!(
        b16.hard_ram_cap_bytes,
        b16.resident_weights_bytes + b16.runtime_workspace_bytes
    );

    // 2. 24 GiB host: Auto -> Resident BF16 + 480p (weights 7.0, workspace 11.0, wired 16.0, cap 18.0 GiB)
    let b24 = factory
        .estimate_budget(&entry, &json!({}), &hw_24g)
        .expect("24G auto budget");
    assert_eq!(b24.resident_weights_bytes, (7.0 * GIB as f64) as u64);
    assert_eq!(b24.runtime_workspace_bytes, (11.0 * GIB as f64) as u64);
    assert_eq!(b24.metal_wired_bytes, (16.0 * GIB as f64) as u64);
    assert_eq!(
        b24.hard_ram_cap_bytes,
        b24.resident_weights_bytes + b24.runtime_workspace_bytes
    );

    // 2b. 24 GiB host with Q8Mixed + 480p (weights 4.3, workspace 11.0, wired 13.5, cap 15.3 GiB)
    let b24_q8 = factory
        .estimate_budget(&entry, &json!({ "precision": "q8_mixed" }), &hw_24g)
        .expect("24G q8 budget");
    assert_eq!(b24_q8.resident_weights_bytes, (4.3 * GIB as f64) as u64);
    assert_eq!(b24_q8.runtime_workspace_bytes, (11.0 * GIB as f64) as u64);
    assert_eq!(b24_q8.metal_wired_bytes, (13.5 * GIB as f64) as u64);
    assert_eq!(
        b24_q8.hard_ram_cap_bytes,
        b24_q8.resident_weights_bytes + b24_q8.runtime_workspace_bytes
    );

    // 2c. 24 GiB host with explicit Streaming + 480p (> 16 GiB uses 11.0 workspace & 11.0 wired)
    let b24_stream = factory
        .estimate_budget(&entry, &json!({ "block_residency": "streaming" }), &hw_24g)
        .expect("24G streaming budget");
    assert_eq!(b24_stream.resident_weights_bytes, (1.2 * GIB as f64) as u64);
    assert_eq!(
        b24_stream.runtime_workspace_bytes,
        (11.0 * GIB as f64) as u64
    );
    assert_eq!(b24_stream.metal_wired_bytes, (11.0 * GIB as f64) as u64);
    assert_eq!(
        b24_stream.hard_ram_cap_bytes,
        b24_stream.resident_weights_bytes + b24_stream.runtime_workspace_bytes
    );

    // 3. 36 GiB host: Auto -> Resident BF16 + 480p (< 48 GiB); explicit 720p escalates to 24.0 workspace
    let b36_auto = factory
        .estimate_budget(&entry, &json!({}), &hw_36g)
        .expect("36G auto budget");
    assert_eq!(b36_auto.runtime_workspace_bytes, (11.0 * GIB as f64) as u64);
    assert_eq!(b36_auto.metal_wired_bytes, (16.0 * GIB as f64) as u64);

    let b36_720 = factory
        .estimate_budget(&entry, &json!({ "resolution_mode": "720" }), &hw_36g)
        .expect("36G 720p budget");
    assert_eq!(b36_720.resident_weights_bytes, (7.0 * GIB as f64) as u64);
    assert_eq!(b36_720.runtime_workspace_bytes, (24.0 * GIB as f64) as u64);
    assert_eq!(b36_720.metal_wired_bytes, (28.5 * GIB as f64) as u64);
    assert_eq!(
        b36_720.hard_ram_cap_bytes,
        b36_720.resident_weights_bytes + b36_720.runtime_workspace_bytes
    );

    // 4. 48 GiB host: Auto -> target_is_720 = true (>= 48 GiB)
    let b48 = factory
        .estimate_budget(&entry, &json!({}), &hw_48g)
        .expect("48G auto budget");
    assert_eq!(b48.resident_weights_bytes, (7.0 * GIB as f64) as u64);
    assert_eq!(b48.runtime_workspace_bytes, (24.0 * GIB as f64) as u64);
    assert_eq!(b48.metal_wired_bytes, (28.5 * GIB as f64) as u64);
    assert_eq!(
        b48.hard_ram_cap_bytes,
        b48.resident_weights_bytes + b48.runtime_workspace_bytes
    );

    // 5. 128 GiB host: BF16 / Q8Mixed / Streaming 720p + explicit 480p
    let bf16_res = factory
        .estimate_budget(
            &entry,
            &json!({ "block_residency": "resident", "precision": "bf16" }),
            &hw_128g,
        )
        .expect("128G bf16 resident budget");
    assert_eq!(bf16_res.resident_weights_bytes, (7.0 * GIB as f64) as u64);
    assert_eq!(bf16_res.runtime_workspace_bytes, (24.0 * GIB as f64) as u64);
    assert_eq!(bf16_res.metal_wired_bytes, (28.5 * GIB as f64) as u64);
    assert_eq!(
        bf16_res.hard_ram_cap_bytes,
        bf16_res.resident_weights_bytes + bf16_res.runtime_workspace_bytes
    );

    let q8_res = factory
        .estimate_budget(
            &entry,
            &json!({ "block_residency": "resident", "precision": "q8_mixed" }),
            &hw_128g,
        )
        .expect("128G q8 resident budget");
    assert_eq!(q8_res.resident_weights_bytes, (4.3 * GIB as f64) as u64);
    assert_eq!(q8_res.runtime_workspace_bytes, (24.0 * GIB as f64) as u64);
    assert_eq!(q8_res.metal_wired_bytes, (26.0 * GIB as f64) as u64);
    assert_eq!(
        q8_res.hard_ram_cap_bytes,
        q8_res.resident_weights_bytes + q8_res.runtime_workspace_bytes
    );

    let stream_720 = estimate_restore_budget(
        BlockResidency::Streaming,
        PrecisionMode::Bf16,
        ResolutionMode::P720,
        128 * GIB,
    );
    assert_eq!(stream_720.resident_weights_bytes, (1.2 * GIB as f64) as u64);
    assert_eq!(
        stream_720.runtime_workspace_bytes,
        (24.0 * GIB as f64) as u64
    );
    assert_eq!(stream_720.metal_wired_bytes, (22.5 * GIB as f64) as u64);
    assert_eq!(
        stream_720.hard_ram_cap_bytes,
        stream_720.resident_weights_bytes + stream_720.runtime_workspace_bytes
    );

    let bf16_480 = factory
        .estimate_budget(&entry, &json!({ "resolution_mode": "480" }), &hw_128g)
        .expect("128G explicit 480p budget");
    assert_eq!(bf16_480.runtime_workspace_bytes, (11.0 * GIB as f64) as u64);
    assert_eq!(bf16_480.metal_wired_bytes, (16.0 * GIB as f64) as u64);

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
    assert_eq!(OptProfile::default(), OptProfile::Tier2);
    assert_eq!(StepCacheMode::default(), StepCacheMode::TeaCache);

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

#[test]
fn test_vae_split_size_and_opt_profile_validation() {
    // Reject all values < 4 or not divisible by 4 in both effective & job params.
    for bad in [0usize, 1, 2, 3, 5, 6, 7, 10] {
        let mut eff = RestoreEffectiveParams::default();
        eff.vae_split_size = bad;
        let err = eff.validate().expect_err(&format!(
            "effective params must reject vae_split_size={bad}"
        ));
        assert!(
            matches!(err, RestoreConfigError::InvalidParam { ref name, .. } if name == "vae_split_size"),
            "unexpected error for vae_split_size={bad}: {err:?}"
        );

        let mut job = RestoreJobParams::default();
        job.vae_split_size = bad;
        let jerr = job
            .validate()
            .expect_err(&format!("job params must reject vae_split_size={bad}"));
        assert!(
            matches!(jerr, RestoreConfigError::InvalidParam { ref name, .. } if name == "vae_split_size"),
            "unexpected job error for vae_split_size={bad}: {jerr:?}"
        );
    }

    // Accept valid multiples of 4 >= 4.
    for good in [4usize, 8, 12, 16] {
        let mut eff = RestoreEffectiveParams::default();
        eff.vae_split_size = good;
        eff.validate().expect(&format!(
            "effective params must accept vae_split_size={good}"
        ));

        let mut job = RestoreJobParams::default();
        job.vae_split_size = good;
        job.validate()
            .expect(&format!("job params must accept vae_split_size={good}"));
    }

    // Profile -> default step cache helper.
    assert_eq!(
        default_step_cache_for_profile(OptProfile::Baseline),
        StepCacheMode::Off
    );
    assert_eq!(
        default_step_cache_for_profile(OptProfile::Tier1),
        StepCacheMode::Off
    );
    assert_eq!(
        default_step_cache_for_profile(OptProfile::Tier2),
        StepCacheMode::TeaCache
    );

    // RestoreJobParams::from_effective sets Tier1 when step_cache_mode == Off, Tier2 otherwise.
    let mut eff_off = RestoreEffectiveParams::default();
    eff_off.step_cache_mode = StepCacheMode::Off;
    let job_off = RestoreJobParams::from_effective(&eff_off);
    assert_eq!(job_off.opt_profile, OptProfile::Tier1);
    assert_eq!(job_off.step_cache_mode, StepCacheMode::Off);
    job_off.validate().expect("tier1 + off must validate");

    let job_tea = RestoreJobParams::from_effective(&RestoreEffectiveParams::default());
    assert_eq!(job_tea.opt_profile, OptProfile::Tier2);
    assert_eq!(job_tea.step_cache_mode, StepCacheMode::TeaCache);
    job_tea.validate().expect("tier2 + tea_cache must validate");

    // Non-Tier2 profiles MUST reject non-Off step_cache_mode.
    for prof in [OptProfile::Baseline, OptProfile::Tier1] {
        let mut bad_job = RestoreJobParams::default();
        bad_job.opt_profile = prof;
        bad_job.step_cache_mode = StepCacheMode::TeaCache;
        let err = bad_job
            .validate()
            .expect_err(&format!("{prof} + tea_cache must be rejected"));
        assert!(matches!(
            err,
            RestoreConfigError::InvalidParam { ref name, .. } if name == "step_cache_mode"
        ));

        bad_job.step_cache_mode = StepCacheMode::Off;
        bad_job
            .validate()
            .expect(&format!("{prof} + off must validate"));
    }

    // Unified profile <-> step-cache resolution helpers.
    assert_eq!(profile_for_step_cache(StepCacheMode::Off), OptProfile::Tier1);
    assert_eq!(
        profile_for_step_cache(StepCacheMode::TeaCache),
        OptProfile::Tier2
    );
    assert_eq!(
        resolve_step_cache_for_profile(OptProfile::Baseline, None).unwrap(),
        StepCacheMode::Off
    );
    assert_eq!(
        resolve_step_cache_for_profile(OptProfile::Tier1, None).unwrap(),
        StepCacheMode::Off
    );
    assert_eq!(
        resolve_step_cache_for_profile(OptProfile::Tier2, None).unwrap(),
        StepCacheMode::TeaCache
    );
    assert_eq!(
        resolve_step_cache_for_profile(OptProfile::Tier2, Some(StepCacheMode::MagCache)).unwrap(),
        StepCacheMode::MagCache
    );
    assert!(resolve_step_cache_for_profile(OptProfile::Tier1, Some(StepCacheMode::TeaCache)).is_err());
    assert!(validate_profile_and_cache(OptProfile::Baseline, StepCacheMode::FbCache).is_err());
    assert!(validate_profile_and_cache(OptProfile::Tier1, StepCacheMode::Off).is_ok());
}

#[test]
fn test_restore_policy_validation_and_env_override_injection() {
    use std::collections::HashMap;

    // RestoreEffectiveParams::validate catches invalid decoder path traversal directly.
    let mut bad_eff = RestoreEffectiveParams::default();
    bad_eff.decoder = "../evil.safetensors".to_string();
    assert!(matches!(
        bad_eff.validate(),
        Err(RestoreConfigError::InvalidParam { ref name, .. }) if name == "decoder"
    ));

    // to_effective <-> from_effective preserves all shared fields.
    let mut job = RestoreJobParams::default();
    job.resolution_mode = ResolutionMode::P720;
    job.decoder = "m05".to_string();
    job.steps = 30;
    job.cfg_scale = 5.0;
    job.cfg_cache = true;
    job.noise_scale = 0.4;
    job.seed = 99;
    job.shared_noise = true;
    job.chunk_size = 12;
    job.overlap = 4;
    job.vae_split_size = 8;
    job.step_cache_mode = StepCacheMode::VelocityGuard;
    let derived_eff = job.to_effective(BlockResidency::Streaming, PrecisionMode::Q8Mixed);
    let roundtrip = RestoreJobParams::from_effective(&derived_eff);
    assert_eq!(roundtrip.resolution_mode, job.resolution_mode);
    assert_eq!(roundtrip.decoder, job.decoder);
    assert_eq!(roundtrip.steps, job.steps);
    assert_eq!(roundtrip.step_cache_mode, StepCacheMode::VelocityGuard);
    assert_eq!(roundtrip.opt_profile, OptProfile::Tier2);

    // Default empty lookup yields verified lossless Tier 1 / Tier 2 defaults.
    let default_ov = RestoreOptOverrides::from_env_lookup(|_| None);
    assert_eq!(default_ov.q8_start_block, DEFAULT_Q8_START_BLOCK);
    let t = default_ov.step_cache_thresholds;
    assert_eq!(t.fb, DEFAULT_FB_THRESH);
    assert_eq!(t.taylor, DEFAULT_TAYLOR_THRESH);
    assert_eq!(t.tea, DEFAULT_TEA_THRESH);
    assert_eq!(t.mag, DEFAULT_MAG_THRESH);
    assert_eq!(t.vel, DEFAULT_VEL_THRESH);

    let base_dit = default_ov.resolve_dit_opt_flags(OptProfile::Baseline);
    assert!(!base_dit.block0_shared_qkv && !base_dit.use_metal_kernels);
    let t2_dit = default_ov.resolve_dit_opt_flags(OptProfile::Tier2);
    assert!(t2_dit.block0_shared_qkv);
    assert!(!t2_dit.batched_cfg_vid_gemm);
    assert!(t2_dit.fused_mlp_gu);
    assert!(t2_dit.bucketed_window_sdpa);
    assert!(t2_dit.use_metal_kernels);
    assert!(t2_dit.cache_txt_in);
    let (enc_def, dec_def) = default_ov.resolve_vae_opt_flags(OptProfile::Tier2);
    assert!(!enc_def.conv3d_via_conv2d && !dec_def.conv3d_via_conv2d);
    assert!(!enc_def.fused_groupnorm_silu_pad && !dec_def.fused_groupnorm_silu_pad);
    assert!(!default_ov.resolve_decode_step2(OptProfile::Tier2));

    // Pure injected env lookup (zero global env mutation).
    let env: HashMap<&str, &str> = HashMap::from([
        ("RUMLX_RESTORE_T1_BATCH_CFG", "1"),
        ("RUMLX_RESTORE_T1_KERNELS", "0"),
        ("RUMLX_RESTORE_T1_VAE_KERNELS", "1"),
        ("RUMLX_RESTORE_T1_CONV2D_DECOMP", "1"),
        ("RUMLX_RESTORE_T1_ENC_CONV2D", "0"),
        ("RUMLX_RESTORE_T1_DECODE_STEP2", "1"),
        ("RUMLX_RESTORE_Q8_START_BLOCK", "6"),
        ("RUMLX_RESTORE_TEA_THRESH", "0.12"),
        ("RUMLX_RESTORE_MAG_THRESH", "-1.0"),
        ("RUMLX_RESTORE_VEL_THRESH", "nan"),
    ]);
    let policy = RestorePolicy::resolve_with_env(&derived_eff, &job, |k| {
        env.get(k).map(|v| (*v).to_string())
    })
    .expect("policy resolves cleanly");
    assert_eq!(policy.job.decoder, "vae_decoder_m05_bf16.safetensors");
    assert_eq!(policy.effective_precision(), PrecisionMode::Bf16);
    assert!(!policy.effective_cfg_cache());
    let dit = policy.dit_opt_flags();
    assert!(dit.batched_cfg_vid_gemm);
    assert!(!dit.use_metal_kernels);
    let (enc, dec) = policy.vae_opt_flags();
    assert!(enc.fused_groupnorm_silu_pad && dec.fused_groupnorm_silu_pad);
    assert!(!enc.conv3d_via_conv2d);
    assert!(dec.conv3d_via_conv2d);
    assert!(policy.decode_step2());
    assert_eq!(policy.q8_start_block(), 6);
    assert!((policy.step_cache_thresholds().tea - 0.12).abs() < 1e-6);
    assert_eq!(policy.step_cache_thresholds().mag, DEFAULT_MAG_THRESH);
    assert_eq!(policy.step_cache_thresholds().vel, DEFAULT_VEL_THRESH);

    // Q8 start block clamps < 2 to 2 and respects custom >= 2 on Q8Mixed + Resident.
    let res_q8_eff = job.to_effective(BlockResidency::Resident, PrecisionMode::Q8Mixed);
    let clamped = RestorePolicy::resolve_with_env(&res_q8_eff, &job, |k| {
        (k == "RUMLX_RESTORE_Q8_START_BLOCK").then(|| "0".to_string())
    })
    .unwrap();
    assert_eq!(clamped.q8_start_block(), 2);
    assert!(!clamped.should_quantize_block(1));
    assert!(clamped.should_quantize_block(2));
    let custom = RestorePolicy::resolve_with_env(&res_q8_eff, &job, |k| {
        (k == "RUMLX_RESTORE_Q8_START_BLOCK").then(|| "6".to_string())
    })
    .unwrap();
    assert!(!custom.should_quantize_block(5));
    assert!(custom.should_quantize_block(6));
}

#[test]
fn test_hardlink_same_file_detection_and_write_bytes_atomic() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let orig = tmp.path().join("source.mp4");
    fs::write(&orig, b"original-video-bytes").unwrap();

    // Hard-link alias pointing to the exact same inode must be caught!
    let hardlink = tmp.path().join("alias_hardlink.mp4");
    fs::hard_link(&orig, &hardlink).expect("create hard link");
    assert!(
        paths_refer_to_same_file(&orig, &hardlink),
        "hard link to same inode must be detected as same file"
    );
    let err = resolve_cli_output_path(&orig, Some(&hardlink), true)
        .expect_err("must reject overwriting input via hard-link alias even with overwrite=true");
    assert!(matches!(err, RestoreConfigError::OutputMatchesInput { .. }));

    // Symlink alias must also be caught.
    #[cfg(unix)]
    {
        let symlink = tmp.path().join("alias_symlink.mp4");
        std::os::unix::fs::symlink(&orig, &symlink).expect("create symlink");
        assert!(paths_refer_to_same_file(&orig, &symlink));
    }

    // Separate file must not match.
    let other = tmp.path().join("other.mp4");
    fs::write(&other, b"other-bytes").unwrap();
    assert!(!paths_refer_to_same_file(&orig, &other));

    // write_bytes_atomic: fresh creation succeeds with allow_overwrite=false.
    let target = tmp.path().join("atomic.bin");
    write_bytes_atomic(&target, b"v1", false).expect("fresh atomic write");
    assert_eq!(fs::read(&target).unwrap(), b"v1");

    // Existing file fails atomically with AlreadyExists when allow_overwrite=false,
    // preserving existing bytes and leaving no temp files behind.
    let err = write_bytes_atomic(&target, b"v2-should-fail", false)
        .expect_err("allow_overwrite=false must reject existing target");
    assert_eq!(err.kind(), ErrorKind::AlreadyExists);
    assert_eq!(fs::read(&target).unwrap(), b"v1");
    let leftover_tmps: Vec<_> = fs::read_dir(tmp.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".rumlx_tmp."))
        .collect();
    assert!(
        leftover_tmps.is_empty(),
        "no leftover temp files should remain: {leftover_tmps:?}"
    );

    // allow_overwrite=true atomically replaces existing file.
    write_bytes_atomic(&target, b"v2-replaced", true).expect("atomic overwrite");
    assert_eq!(fs::read(&target).unwrap(), b"v2-replaced");
}

#[test]
fn test_job_cancel_state_and_preflight_memory_budget() {
    // 1. Running -> Cancelling blocks subsequent try_begin_commit.
    let st1 = JobCancelState::new();
    assert!(!st1.is_cancelled());
    assert!(!st1.is_committing());
    assert!(st1.request_cancel());
    assert!(st1.is_cancelled());
    assert!(!st1.is_committing());
    assert!(st1.request_cancel(), "idempotent cancel returns true");
    assert!(!st1.try_begin_commit(), "cancelled job cannot commit");
    assert!(st1.is_cancelled());

    // 2. Running -> Committing blocks subsequent request_cancel.
    let st2 = JobCancelState::new();
    assert!(st2.try_begin_commit());
    assert!(st2.is_committing());
    assert!(!st2.is_cancelled());
    assert!(!st2.request_cancel(), "committing job refuses cancel");
    assert!(st2.is_committing());
    assert!(!st2.is_cancelled());

    // 3. Pre-flight job memory check: 16G worker admitted for 480p rejects 720p job.
    let b16 = estimate_restore_budget(
        BlockResidency::Streaming,
        PrecisionMode::Bf16,
        ResolutionMode::Auto,
        16 * GIB,
    );
    check_job_memory_budget(
        BlockResidency::Streaming,
        PrecisionMode::Bf16,
        480,
        b16.hard_ram_cap_bytes,
        16 * GIB,
    )
    .expect("16G streaming worker accepts 480p job");

    let err_720 = check_job_memory_budget(
        BlockResidency::Streaming,
        PrecisionMode::Bf16,
        720,
        b16.hard_ram_cap_bytes,
        16 * GIB,
    )
    .expect_err("16G 480p-admitted worker must reject 720p job before Metal OOM");
    assert!(matches!(
        err_720,
        PipelineError::InsufficientMemory {
            required_bytes,
            available_bytes,
            target_height: 720
        } if required_bytes > available_bytes && available_bytes == b16.hard_ram_cap_bytes
    ));

    // 24G worker admitted for 480p (18.0 GiB) accepts 480p and rejects 720p (31.0 GiB).
    let b24 = estimate_restore_budget(
        BlockResidency::Resident,
        PrecisionMode::Bf16,
        ResolutionMode::Auto,
        24 * GIB,
    );
    check_job_memory_budget(
        BlockResidency::Resident,
        PrecisionMode::Bf16,
        480,
        b24.hard_ram_cap_bytes,
        24 * GIB,
    )
    .expect("24G resident worker accepts 480p");
    assert!(matches!(
        check_job_memory_budget(
            BlockResidency::Resident,
            PrecisionMode::Bf16,
            720,
            b24.hard_ram_cap_bytes,
            24 * GIB,
        ),
        Err(PipelineError::InsufficientMemory {
            target_height: 720,
            ..
        })
    ));

    // 48G worker admitted for 720p (31.0 GiB) accepts both 480p and 720p.
    let b48 = estimate_restore_budget(
        BlockResidency::Resident,
        PrecisionMode::Bf16,
        ResolutionMode::Auto,
        48 * GIB,
    );
    check_job_memory_budget(
        BlockResidency::Resident,
        PrecisionMode::Bf16,
        720,
        b48.hard_ram_cap_bytes,
        48 * GIB,
    )
    .expect("48G resident worker accepts 720p");

    // Cap == 0 disables the check (e.g., direct CLI run without supervisor cap).
    check_job_memory_budget(
        BlockResidency::Streaming,
        PrecisionMode::Bf16,
        720,
        0,
        16 * GIB,
    )
    .expect("cap=0 disables check");
}
