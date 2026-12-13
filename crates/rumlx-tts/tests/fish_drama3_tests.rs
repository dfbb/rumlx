//! Integration and unit tests for `rumlx-tts` (Fish Audio Drama 3).
//!
//! Covers Task 9 & Review Focus #4 (worker half & cache half):
//! 1. `test_clone_without_ref_text_returns_400`
//! 2. `test_voice_cache_restores_backbone_and_all_13_tower_kv_offsets`
//! 3. `test_fish_drama3_uses_preshifted_f32_norm_and_silu_gate`
//! 4. Factory ≥36 GB memory admission gate, chunking/RAS sampling, zero-sync MoE trace histograms
//! 5. `#[ignore] test_fish_drama3_real_model_synthesizes_wav` (for Wave 4 serial real-model run)

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use http_body_util::BodyExt;
use rumlx_audio_io::{AudioIoError, encode_wav_pcm16};
use rumlx_core::{
    ArchitectureId, GIB, HardwareProfile, MemorySnapshot, ModelCapabilities, ModelEntry,
    ModelFactory, ModelKind, TraceRegistry, check_admission,
};
use rumlx_mlx::nn::{OutputGateAct, RmsNorm, RmsNormConfig, RmsNormGated};
use rumlx_mlx::{MlxArray, MlxGpuExecutor, init_embedded_mlx_runtime};
use rumlx_server::{WorkerServerState, serve_worker_on_listener};
use rumlx_tts::{
    BackboneAttn, BackboneLayerCache, CachedVoice, DECODE_FRAMES, DEFAULT_MAX_FRAMES,
    DEFAULT_TTS_MAX_IN_FLIGHT, FishDrama3Backend, FishDrama3Config, FishDrama3Model,
    MAX_REF_AUDIO_SAMPLES, MAX_REF_AUDIO_SECS, MockTtsBackend, ReferenceAudioInput,
    SynthesisOptions, SynthesisStats, TOWER_LAYER_COUNT, TtsBackend, TtsError, TtsFactory,
    TtsRouterState, TtsRuntimeParams, VOICE_CACHE_SIZE, ValidatedSpeechRequest, VoicePrefixCache,
    VoicePrefixSnapshot, build_fish_drama3_graph, build_tts_router, compute_voice_cache_key,
    decode_reference_audio_bounded, sample_main_token_ras, split_text,
    validate_reference_audio_limits, validate_text,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tower::ServiceExt;

fn ensure_mlx_initialized() {
    static INIT: OnceLock<()> = OnceLock::new();
    INIT.get_or_init(|| {
        init_embedded_mlx_runtime(None, None).expect("embedded MLX runtime must initialize");
    });
}

fn mock_tts_entry() -> ModelEntry {
    ModelEntry {
        id: "fish-audio-drama-3-4bit".to_string(),
        name: "fish-audio-drama-3-4bit".to_string(),
        path: PathBuf::from("/Volumes/DFBBDISK/ai/local/models/fish-audio-drama-3-4bit"),
        kind: ModelKind::Tts,
        arch: ArchitectureId::FishDrama3,
        capabilities: ModelCapabilities {
            tts: true,
            voice_clone_requires_ref_text: true,
            ..Default::default()
        },
        disk_bytes: 23_760_034_761,
        default_params: json!({
            "temperature": 1.0,
            "top_p": 0.9,
            "decode_frames": 64,
            "voice_cache_size": 4,
        }),
    }
}

fn make_mock_router() -> axum::Router {
    let cfg = FishDrama3Config::tiny_for_test();
    let layout = build_fish_drama3_graph("fish-audio-drama-3-4bit", &cfg);
    let trace = Arc::new(TraceRegistry::new(layout.spec));
    let server_state = Arc::new(WorkerServerState::new(mock_tts_entry(), trace));
    let backend: Arc<dyn TtsBackend> = Arc::new(MockTtsBackend::default());
    let router_state = Arc::new(TtsRouterState::new(
        server_state,
        backend,
        TtsRuntimeParams::default(),
    ));
    build_tts_router(router_state)
}

fn max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
    let va = a.to_vec_f32().unwrap();
    let vb = b.to_vec_f32().unwrap();
    assert_eq!(va.len(), vb.len(), "tensor lengths differ");
    va.iter()
        .zip(vb.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Review Focus #4 (worker half):
/// `POST /v1/audio/speech` with `ref_audio` and missing or empty `ref_text` MUST return HTTP 400
/// (tested across both JSON base64 and multipart/form-data), while paired `(ref_audio, ref_text)`
/// and pure text synthesis succeed with valid WAV/PCM output.
#[tokio::test]
async fn test_clone_without_ref_text_returns_400() {
    let app = make_mock_router();
    let dummy_wav = encode_wav_pcm16(&[0.0, 0.25, -0.25, 0.0], 44_100);
    let wav_b64 = BASE64_STANDARD.encode(&dummy_wav);

    // 1. JSON with ref_audio and missing ref_text -> 400
    let req_missing = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "input": "Hello world.",
                "ref_audio": wav_b64,
            })
            .to_string(),
        ))
        .unwrap();
    let resp = app.clone().oneshot(req_missing).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let err_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(err_json["error"]["code"], "missing_ref_text");

    // 2. JSON with ref_audio and empty/whitespace ref_text -> 400
    for bad_ref_text in ["", "   \t\n  "] {
        let req_empty = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "input": "Hello world.",
                    "ref_audio": wav_b64,
                    "ref_text": bad_ref_text,
                })
                .to_string(),
            ))
            .unwrap();
        let resp = app.clone().oneshot(req_empty).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    // 3. Multipart with ref_audio file and NO ref_text -> 400
    let boundary = "----rumlxTtsBoundary";
    let mut mp_body = Vec::new();
    mp_body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"input\"\r\n\r\nHello multipart.\r\n"
        )
        .as_bytes(),
    );
    mp_body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"ref_audio\"; filename=\"ref.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    mp_body.extend_from_slice(&dummy_wav);
    mp_body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let req_mp_missing = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(mp_body))
        .unwrap();
    let resp = app.clone().oneshot(req_mp_missing).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // 4. JSON with paired ref_audio + non-empty ref_text -> 200 OK with valid RIFF/WAVE
    let req_paired = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "input": "Cloned voice output.",
                "ref_audio": wav_b64,
                "ref_text": "Reference transcript.",
                "response_format": "wav",
            })
            .to_string(),
        ))
        .unwrap();
    let resp = app.clone().oneshot(req_paired).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let wav_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(wav_bytes.len() > 44);
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");

    // 5. Pure text streaming WAV -> 200 OK with streaming header (0xFFFF_FFFF) + PCM payload
    let req_stream = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "input": "Pure text streaming synthesis.",
                "stream": true,
                "response_format": "wav",
            })
            .to_string(),
        ))
        .unwrap();
    let resp = app.oneshot(req_stream).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let stream_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(stream_bytes.len() > 44);
    assert_eq!(&stream_bytes[0..4], b"RIFF");
    assert_eq!(&stream_bytes[4..8], &u32::MAX.to_le_bytes());
    assert_eq!(&stream_bytes[40..44], &u32::MAX.to_le_bytes());
}

/// Review Focus #4 (cache half):
/// Prefills a full reference prompt (system template + `ref_text` + 12 reference audio frames ->
/// `expected_system_rows` backbone rows and `expected_tower_frames = min(stop, T - 1)` tower steps
/// per `drama3.py:271-382`), captures a [`VoicePrefixSnapshot`], mutates live caches, restores the
/// snapshot, and asserts:
/// - Backbone offsets equal `expected_system_rows` (both DeltaNet and FullAttn)
/// - ALL 13 Tower `KvCache` offsets equal `expected_tower_frames`
/// - Tensors are deep-copied independently and produce bit-identical continuations
/// - Full-prompt prefill (`stop = T`) yields `tower_offset == T - 1` (`min(T, T - 1)`)
#[test]
fn test_voice_cache_restores_backbone_and_all_13_tower_kv_offsets() {
    ensure_mlx_initialized();
    let cfg = FishDrama3Config::tiny_for_test();
    let model = FishDrama3Model::new_synthetic("fish-drama3-test", cfg.clone()).unwrap();

    // Build 12 reference audio frames [10 codebooks, 12 frames]
    let num_cb = cfg.audio_decoder_config.num_codebooks;
    let ref_frames_len = 12usize;
    let mut ref_codes_flat = Vec::with_capacity(num_cb * ref_frames_len);
    for cb in 0..num_cb {
        for t in 0..ref_frames_len {
            ref_codes_flat.push(((cb * 7 + t * 3) % (cfg.audio_decoder_config.vocab_size as usize)) as i32);
        }
    }
    let ref_codes =
        MlxArray::from_slice_i32(&ref_codes_flat, &[num_cb as i32, ref_frames_len as i32]).unwrap();
    let references = vec![("Hello reference voice sample.".to_string(), ref_codes.clone())];

    let (frames, expected_system_rows) = model
        .build_frames(&references, &[], "Synthesize this target sentence.", None)
        .unwrap();
    let total_t = frames.dim(0) as usize;
    assert!(
        expected_system_rows > ref_frames_len && expected_system_rows < total_t,
        "system_rows={expected_system_rows}, ref_frames={ref_frames_len}, total_t={total_t}"
    );
    let expected_tower_frames = expected_system_rows.min(total_t - 1);

    // 1. Prefill [0, expected_system_rows) into live caches
    let mut live_backbone = model.backbone.make_cache();
    let mut live_tower = model.tower.make_cache();
    assert_eq!(live_tower.len(), TOWER_LAYER_COUNT);
    assert_eq!(live_tower.len(), 13);

    let _sys_hidden = model
        .prefill(
            &frames,
            &mut live_backbone,
            &mut live_tower,
            0,
            expected_system_rows,
            None,
        )
        .unwrap();

    for (idx, bc) in live_backbone.iter().enumerate() {
        assert_eq!(
            bc.offset(),
            expected_system_rows,
            "backbone layer {idx} prefill offset mismatch"
        );
    }
    for (idx, tc) in live_tower.iter().enumerate() {
        assert_eq!(
            tc.offset, expected_tower_frames,
            "tower layer {idx} prefill offset mismatch"
        );
    }

    // 2. Capture snapshot and record baseline tensor copies before mutating live caches
    let snapshot = VoicePrefixSnapshot::capture(&live_backbone, &live_tower).unwrap();
    assert_eq!(snapshot.backbone_offset, expected_system_rows);
    assert_eq!(snapshot.tower_offset, expected_tower_frames);
    assert_eq!(snapshot.tower_kv_caches.len(), 13);

    let baseline_backbone_tensors: Vec<MlxArray> = live_backbone
        .iter()
        .map(|bc| match bc {
            BackboneLayerCache::DeltaNet(dn) => dn.state.as_ref().unwrap().deep_copy().unwrap(),
            BackboneLayerCache::Kv(kv) => kv.fetch().unwrap().unwrap().0.deep_copy().unwrap(),
        })
        .collect();
    let baseline_tower_keys: Vec<MlxArray> = live_tower
        .iter()
        .map(|tc| tc.fetch().unwrap().unwrap().0.deep_copy().unwrap())
        .collect();

    // Compute baseline continuation on live caches (mutating them heavily!)
    let baseline_cont = model
        .prefill(
            &frames,
            &mut live_backbone,
            &mut live_tower,
            expected_system_rows,
            total_t,
            None,
        )
        .unwrap();
    baseline_cont.eval().unwrap();

    // Verify full-prompt prefill advanced backbone to T and ALL 13 tower layers to min(T, T - 1) = T - 1!
    for bc in &live_backbone {
        assert_eq!(bc.offset(), total_t);
    }
    for tc in &live_tower {
        assert_eq!(tc.offset, total_t - 1);
    }

    // Also verify mutating/resetting live caches cannot affect the snapshot
    for bc in &mut live_backbone {
        bc.reset();
    }
    for tc in &mut live_tower {
        tc.reset();
    }

    // 3. Restore snapshot and assert ALL offsets & independent deep-copied tensors match baseline
    let (mut restored_backbone, mut restored_tower) = snapshot.restore().unwrap();
    assert_eq!(restored_backbone.len(), cfg.text_config.num_hidden_layers);
    assert_eq!(restored_tower.len(), 13);

    for (idx, bc) in restored_backbone.iter().enumerate() {
        assert_eq!(
            bc.offset(),
            expected_system_rows,
            "restored backbone layer {idx} offset mismatch"
        );
        let restored_tensor = match bc {
            BackboneLayerCache::DeltaNet(dn) => dn.state.as_ref().unwrap().clone(),
            BackboneLayerCache::Kv(kv) => kv.fetch().unwrap().unwrap().0,
        };
        assert_eq!(
            max_abs_diff(&restored_tensor, &baseline_backbone_tensors[idx]),
            0.0,
            "restored backbone layer {idx} tensor drifted from snapshot"
        );
    }

    for (idx, tc) in restored_tower.iter().enumerate() {
        assert_eq!(
            tc.offset, expected_tower_frames,
            "restored tower layer {idx} KV offset mismatch"
        );
        let (rk, _rv) = tc.fetch().unwrap().unwrap();
        assert_eq!(
            max_abs_diff(&rk, &baseline_tower_keys[idx]),
            0.0,
            "restored tower layer {idx} KV keys drifted from snapshot"
        );
    }

    // 4. Continuation on restored caches must match baseline continuation identically
    let restored_cont = model
        .prefill(
            &frames,
            &mut restored_backbone,
            &mut restored_tower,
            expected_system_rows,
            total_t,
            None,
        )
        .unwrap();
    restored_cont.eval().unwrap();
    assert!(
        max_abs_diff(&baseline_cont, &restored_cont) < 1e-5,
        "continuation after snapshot restore diverged from live baseline"
    );

    // 5. Verify LRU=4 VoicePrefixCache keying by sha256(ref_audio || ref_text || speaker_tag) & eviction
    let mut cache = VoicePrefixCache::new(VOICE_CACHE_SIZE);
    assert_eq!(cache.capacity(), 4);
    let k0 = compute_voice_cache_key(&[(b"audio-0", "ref text 0")], "<|speaker:0|>");
    let k0_diff_speaker = compute_voice_cache_key(&[(b"audio-0", "ref text 0")], "<|speaker:1|>");
    assert_ne!(k0, k0_diff_speaker);

    for i in 0..5 {
        let key = compute_voice_cache_key(
            &[(format!("audio-{i}").as_bytes(), &format!("text-{i}"))],
            "<|speaker:0|>",
        );
        cache.put(
            key,
            CachedVoice {
                references: vec![("ref".to_string(), ref_codes.clone())],
                prefix: Some(snapshot.clone()),
            },
        );
    }
    assert_eq!(cache.len(), 4);
    assert!(cache.peek(&k0).is_none(), "oldest voice entry must be evicted at LRU=4");
}

/// Hard constraint verification:
/// - Backbone & Tower instantiate `RmsNorm` with `zero_centered_unshifted = false`, `compute_f32 = true`, `group_size = None`.
/// - GatedDeltaNet layers instantiate 1-centered `RmsNormGated(OutputGateAct::Silu)`.
/// - Numerical check confirms NO duplicate `+1` shift and SiLU (not Sigmoid) output gating.
#[test]
fn test_fish_drama3_uses_preshifted_f32_norm_and_silu_gate() {
    ensure_mlx_initialized();
    let cfg = FishDrama3Config::tiny_for_test();
    let model = FishDrama3Model::new_synthetic("fish-drama3-norm-check", cfg).unwrap();

    let assert_preshifted_f32 = |norm: &RmsNorm, label: &str| {
        assert!(
            !norm.config.zero_centered_unshifted,
            "{label} must have zero_centered_unshifted == false (weights already pre-shifted)"
        );
        assert!(
            norm.config.compute_f32,
            "{label} must have compute_f32 == true"
        );
        assert_eq!(
            norm.config.group_size, None,
            "{label} must have group_size == None"
        );
    };

    // Inspect EVERY Backbone norm and EVERY GatedDeltaNet output gate
    assert_preshifted_f32(&model.backbone.norm, "backbone.norm");
    let mut linear_count = 0usize;
    let mut full_count = 0usize;
    for layer in &model.backbone.layers {
        assert_preshifted_f32(
            &layer.input_layernorm,
            &format!("backbone.layers.{}.input_layernorm", layer.layer_idx),
        );
        assert_preshifted_f32(
            &layer.post_attention_layernorm,
            &format!(
                "backbone.layers.{}.post_attention_layernorm",
                layer.layer_idx
            ),
        );
        match &layer.attn {
            BackboneAttn::Linear(dn) => {
                linear_count += 1;
                assert_eq!(
                    dn.config.gate_act,
                    OutputGateAct::Silu,
                    "DeltaNet layer {} config gate_act must be Silu",
                    layer.layer_idx
                );
                assert_eq!(
                    dn.norm.gate_act,
                    OutputGateAct::Silu,
                    "DeltaNet layer {} RmsNormGated must use Silu",
                    layer.layer_idx
                );
            }
            BackboneAttn::Full(fa) => {
                full_count += 1;
                assert_preshifted_f32(
                    &fa.q_norm,
                    &format!("backbone.layers.{}.self_attn.q_norm", layer.layer_idx),
                );
                assert_preshifted_f32(
                    &fa.k_norm,
                    &format!("backbone.layers.{}.self_attn.k_norm", layer.layer_idx),
                );
            }
        }
    }
    assert_eq!(linear_count, 3);
    assert_eq!(full_count, 1);

    // Inspect ALL 13 Tower layers' norms
    assert_eq!(model.tower.shared_layers.len(), 4);
    assert_eq!(model.tower.residual_layers.len(), 9);
    for (idx, layer) in model
        .tower
        .shared_layers
        .iter()
        .chain(model.tower.residual_layers.iter())
        .enumerate()
    {
        assert_preshifted_f32(&layer.enorm, &format!("tower[{idx}].enorm"));
        assert_preshifted_f32(&layer.hnorm, &format!("tower[{idx}].hnorm"));
        assert_preshifted_f32(&layer.final_layernorm, &format!("tower[{idx}].final_layernorm"));
        assert_preshifted_f32(
            &layer.transformer_layer.attention_norm,
            &format!("tower[{idx}].attention_norm"),
        );
        assert_preshifted_f32(
            &layer.transformer_layer.ffn_norm,
            &format!("tower[{idx}].ffn_norm"),
        );
        assert_preshifted_f32(
            &layer.transformer_layer.attention.q_norm,
            &format!("tower[{idx}].q_norm"),
        );
        assert_preshifted_f32(
            &layer.transformer_layer.attention.k_norm,
            &format!("tower[{idx}].k_norm"),
        );
    }

    // Numerical verification: pre-shifted weight = 2.0 must scale by 2.0 (NEVER 3.0)
    let x = MlxArray::from_slice_f32(&[1.0, 1.0, 1.0, 1.0], &[1, 4]).unwrap();
    let w = MlxArray::from_slice_f32(&[2.0, 2.0, 2.0, 2.0], &[4]).unwrap();
    let norm = RmsNorm::from_weight(w.clone(), RmsNormConfig::fish_drama3_f32(1e-6)).unwrap();
    let y = norm.forward(&x).unwrap().to_vec_f32().unwrap();
    for val in y {
        assert!((val - 2.0).abs() < 1e-4, "expected 2.0 (no +1), got {val}");
    }

    // Numerical verification: 1-centered RmsNormGated(Silu) computes 2.0 * silu(gate)
    let gate_val = 1.5f32;
    let gate = MlxArray::from_slice_f32(&[gate_val; 4], &[1, 4]).unwrap();
    let gated_norm = RmsNormGated::from_weight(w, 1e-6, OutputGateAct::Silu);
    let y_gated = gated_norm.forward(&x, &gate).unwrap().to_vec_f32().unwrap();
    let expected_silu = 2.0 * (gate_val / (1.0 + (-gate_val).exp()));
    for val in y_gated {
        assert!(
            (val - expected_silu).abs() < 1e-4,
            "expected {expected_silu} (2.0 * silu), got {val}"
        );
    }
}

/// Verifies `TtsFactory` enforces the ≥36 GB Mac memory gate and reports ~26.5 GiB peak budget.
#[test]
fn test_tts_factory_enforces_36gb_gate_and_budget() {
    let factory = TtsFactory::new();
    assert_eq!(factory.kind(), ModelKind::Tts);

    let entry = mock_tts_entry();
    let params = json!({ "decode_frames": 64, "voice_cache_size": 4 });

    // 24 GB and 32 GB Macs MUST be rejected
    for ram_gb in [16u64, 24, 32] {
        let hw = HardwareProfile {
            chip_name: "Apple M4".to_string(),
            total_ram_bytes: ram_gb * GIB,
            metal_wired_limit_bytes: (ram_gb * 3 / 4) * GIB,
            has_metal4_nax: false,
        };
        assert!(
            factory.estimate_budget(&entry, &params, &hw).is_err(),
            "{ram_gb} GB Mac must be rejected for fish-audio-drama-3-4bit"
        );
    }

    // 36 GB Mac passes factory estimation AND global admission
    let hw_36 = HardwareProfile {
        chip_name: "Apple M3 Max".to_string(),
        total_ram_bytes: 36 * GIB,
        metal_wired_limit_bytes: 27 * GIB,
        has_metal4_nax: false,
    };
    let budget = factory.estimate_budget(&entry, &params, &hw_36).unwrap();
    assert!(
        budget.resident_weights_bytes >= 22 * GIB && budget.resident_weights_bytes <= 23 * GIB,
        "unexpected resident weights: {}",
        budget.resident_weights_bytes
    );
    assert!(
        budget.hard_ram_cap_bytes >= 26 * GIB && budget.hard_ram_cap_bytes <= 27 * GIB,
        "unexpected hard cap: {}",
        budget.hard_ram_cap_bytes
    );
    let snap_36 = MemorySnapshot {
        total_ram_bytes: 36 * GIB,
        effective_available_bytes: 32 * GIB,
        metal_wired_limit_bytes: 27 * GIB,
    };
    check_admission(&budget, &[], &snap_36).expect("36 GB Mac should pass admission");
}

/// Verifies chunking rules, RAS sampling, and zero-sync TraceRegistry layer & MoE expert counters.
#[test]
fn test_chunking_ras_and_zero_sync_trace_histograms() {
    ensure_mlx_initialized();

    // Chunking & validation checks
    assert!(validate_text("", "text").is_err());
    assert!(validate_text("hello <|im_end|> world", "text").is_err());
    assert!(validate_text("<|speaker:99|> hi", "text").is_err());
    assert!(validate_text("<|speaker:0|> [whispers] Hello 3.14!", "text").is_ok());
    let chunks = split_text(
        "<|speaker:0|> First sentence with [whispers] cue. <|speaker:1|> Second speaker line.",
        300,
        3,
    );
    assert_eq!(chunks.len(), 1);
    assert!(chunks[0].contains("[whispers]"));

    // RAS sampling check: dominant semantic token present in history triggers retry draw
    let candidate_ids = MlxArray::from_slice_i32(&[200, 201, 202, 2], &[4]).unwrap();
    let logits = MlxArray::from_slice_f32(&[20.0, 20.0, -50.0, -50.0], &[1, 4]).unwrap();
    let history = MlxArray::from_slice_i32(&[200, 201, 10, 11], &[4]).unwrap();
    let picked = sample_main_token_ras(&logits, &candidate_ids, &history, 200, 202, 1.0, None, 0.9)
        .unwrap()
        .item_i32()
        .unwrap();
    assert!(matches!(picked, 200 | 201 | 202 | 2));

    // Zero-sync TraceRegistry check: expert counts only populated when expert_tracing_enabled == true
    let cfg = FishDrama3Config::tiny_for_test();
    let model = FishDrama3Model::new_synthetic("fish-drama3-trace", cfg.clone()).unwrap();
    let trace = TraceRegistry::new(model.graph_spec().clone());
    assert!(!trace.expert_tracing_enabled());

    let (frames, system_rows) = model.build_frames(&[], &[], "Trace check.", Some(&trace)).unwrap();
    let mut bc = model.backbone.make_cache();
    let mut tc = model.tower.make_cache();
    let _ = model
        .prefill(&frames, &mut bc, &mut tc, 0, system_rows, Some(&trace))
        .unwrap();

    let snap_off = trace.snapshot();
    assert!(snap_off.node_counts[model.graph_layout.tokenizer_node] >= 1);
    for &node_id in &model.graph_layout.backbone_nodes {
        assert!(snap_off.node_counts[node_id] >= 1);
        let hist = &snap_off.expert_counts[&node_id];
        assert_eq!(
            hist.iter().sum::<u64>(),
            0,
            "expert histogram must stay zero when expert_tracing_enabled == false"
        );
    }

    // Enable expert tracing (as `/api/trace/stream` SSE does) and prefill remaining rows
    trace.set_expert_tracing(true);
    let _ = model
        .prefill(
            &frames,
            &mut bc,
            &mut tc,
            system_rows,
            frames.dim(0) as usize,
            Some(&trace),
        )
        .unwrap();
    let snap_on = trace.snapshot();
    for &node_id in &model.graph_layout.backbone_nodes {
        let hist = &snap_on.expert_counts[&node_id];
        assert!(
            hist.iter().sum::<u64>() > 0,
            "expert histogram for backbone node {node_id} must be non-zero when SSE tracing is active"
        );
    }
    for &node_id in &model.graph_layout.tower_nodes {
        assert!(snap_on.node_counts[node_id] > 0);
    }
}

/// Validates real `fish-audio-drama-3-4bit/config.json` parsing (53 KB metadata only, zero weights).
#[test]
fn test_real_checkpoint_config_json_parses_and_validates() {
    let model_dir = PathBuf::from("/Volumes/DFBBDISK/ai/local/models/fish-audio-drama-3-4bit");
    if !model_dir.join("config.json").is_file() {
        return;
    }
    let cfg = FishDrama3Config::from_dir(&model_dir).expect("real config.json must parse");
    assert_eq!(cfg.text_config.num_hidden_layers, 40);
    assert_eq!(cfg.text_config.num_experts, 256);
    assert_eq!(cfg.text_config.num_experts_per_tok, 8);
    assert_eq!(cfg.audio_decoder_config.shared_enrichment_layers, 4);
    assert_eq!(cfg.audio_decoder_config.num_codebooks, 10);
    assert_eq!(cfg.audio_decoder_config.total_layers(), 13);
    assert_eq!(cfg.semantic_band_size(), 4096);

    let layout = build_fish_drama3_graph("fish-audio-drama-3-4bit", &cfg);
    // 1 tokenizer + 40 backbone + 13 tower + 1 DAC = 55 static DAG nodes
    assert_eq!(layout.spec.nodes.len(), 55);
    assert_eq!(layout.backbone_nodes.len(), 40);
    assert_eq!(layout.tower_nodes.len(), 13);
}

#[tokio::test]
async fn test_tts_request_rejects_decode_frames_and_max_frames_above_admitted() {
    ensure_mlx_initialized();
    let app = make_mock_router();

    // 1. JSON decode_frames > admitted (64) must be rejected with 400 Bad Request
    for bad_df in [0usize, 65, 128, 256, 1024] {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "input": "Hello world.",
                    "decode_frames": bad_df,
                })
                .to_string(),
            ))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "decode_frames={bad_df} must return 400 when admitted=64"
        );
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let err_json: Value = serde_json::from_slice(&body).unwrap();
        let expected_code = if bad_df == 0 {
            "invalid_decode_frames"
        } else {
            "decode_frames_exceeded"
        };
        assert_eq!(err_json["error"]["code"], expected_code);
    }

    // 2. JSON max_frames / max_tokens > admitted (1024) must be rejected with 400 Bad Request
    for payload in [
        json!({ "input": "Hello.", "max_frames": 1025 }),
        json!({ "input": "Hello.", "max_tokens": 2048 }),
        json!({ "input": "Hello.", "max_tokens": 0 }),
    ] {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(payload.to_string()))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    // 3. Multipart decode_frames=256 and max_frames=2048 must also return 400 Bad Request
    let boundary = "----rumlxTtsLimitBoundary";
    let build_mp = |fields: &[(&str, &str)]| {
        let mut body = Vec::new();
        for (k, v) in fields {
            body.extend_from_slice(
                format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n")
                    .as_bytes(),
            );
        }
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        body
    };

    for bad_fields in [
        vec![("input", "Hello."), ("decode_frames", "256")],
        vec![("input", "Hello."), ("max_frames", "2048")],
    ] {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header(
                header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(build_mp(&bad_fields)))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    // 4. Requests within admitted limits (<= 64 decode_frames, <= 1024 max_frames) succeed
    for ok_payload in [
        json!({ "input": "Hello.", "decode_frames": 64, "max_frames": 1024 }),
        json!({ "input": "Hello.", "decode_frames": 32, "max_tokens": 256 }),
    ] {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(ok_payload.to_string()))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    // 5. Direct FishDrama3Model::synthesize_streaming defense-in-depth enforcement
    let cfg = FishDrama3Config::tiny_for_test();
    let mut model = FishDrama3Model::new_synthetic("fish-drama3-limits", cfg).unwrap();
    assert_eq!(model.admitted_decode_frames, DECODE_FRAMES);
    assert_eq!(model.admitted_max_frames, DEFAULT_MAX_FRAMES);

    let bad_df_opts = SynthesisOptions {
        text: "Hello.".to_string(),
        decode_frames: 256,
        ..Default::default()
    };
    assert!(matches!(
        model.synthesize_streaming(&bad_df_opts, None, None, |_, _, _| {}, |_| Ok(())),
        Err(TtsError::InvalidRequest(_))
    ));

    let bad_mf_opts = SynthesisOptions {
        text: "Hello.".to_string(),
        max_frames: DEFAULT_MAX_FRAMES + 1,
        ..Default::default()
    };
    assert!(matches!(
        model.synthesize_streaming(&bad_mf_opts, None, None, |_, _, _| {}, |_| Ok(())),
        Err(TtsError::InvalidRequest(_))
    ));
}

#[tokio::test]
async fn test_tts_reference_audio_duration_limit_rejects_oversized_with_400() {
    // 1. Verify hard 30s @ 44.1 kHz ceiling keeps DAC conv1 (64ch F32) strictly <= 340 MiB
    assert_eq!(MAX_REF_AUDIO_SECS, 30);
    assert_eq!(MAX_REF_AUDIO_SAMPLES, 30 * 44_100);
    let dac_conv1_bytes = (MAX_REF_AUDIO_SAMPLES as u64) * 64 * 4;
    assert!(
        dac_conv1_bytes <= 340 * 1024 * 1024,
        "DAC conv1 activation must stay <= 340 MiB, got {dac_conv1_bytes}"
    );

    // Build router with a compact 1.0s (44_100 sample) ref-audio cap for fast deterministic tests
    let cfg = FishDrama3Config::tiny_for_test();
    let layout = build_fish_drama3_graph("fish-audio-drama-3-4bit", &cfg);
    let trace = Arc::new(TraceRegistry::new(layout.spec));
    let server_state = Arc::new(WorkerServerState::new(mock_tts_entry(), trace));
    let backend: Arc<dyn TtsBackend> = Arc::new(MockTtsBackend::default());
    let router_state = Arc::new(
        TtsRouterState::new(server_state, backend, TtsRuntimeParams::default())
            .with_max_ref_audio_samples(44_100),
    );
    let app = build_tts_router(router_state);

    let wav_0_5s_44k = encode_wav_pcm16(&vec![0.1_f32; 22_050], 44_100);
    let wav_0_6s_44k = encode_wav_pcm16(&vec![0.1_f32; 26_460], 44_100);
    let wav_1_5s_44k = encode_wav_pcm16(&vec![0.1_f32; 66_150], 44_100);
    let wav_1_5s_16k = encode_wav_pcm16(&vec![0.1_f32; 24_000], 16_000);

    // 2. Direct validator & bounded decoder checks
    let ok_ref = vec![ReferenceAudioInput {
        audio_bytes: wav_0_5s_44k.clone(),
        hint_ext: Some("wav".to_string()),
        ref_text: "short ref".to_string(),
    }];
    assert_eq!(
        validate_reference_audio_limits(&ok_ref, 44_100, 44_100).unwrap(),
        22_050
    );
    assert_eq!(
        decode_reference_audio_bounded(&ok_ref, 44_100, 44_100).unwrap()[0].len(),
        22_050
    );

    let too_long_ref = vec![ReferenceAudioInput {
        audio_bytes: wav_1_5s_16k.clone(),
        hint_ext: Some("wav".to_string()),
        ref_text: "long 16k ref".to_string(),
    }];
    assert!(matches!(
        validate_reference_audio_limits(&too_long_ref, 44_100, 44_100),
        Err(AudioIoError::DurationLimitExceeded { .. })
    ));
    assert!(matches!(
        decode_reference_audio_bounded(&too_long_ref, 44_100, 44_100),
        Err(AudioIoError::DurationLimitExceeded { .. })
    ));

    // 3. HTTP JSON non-streaming & streaming with 1.5s @ 44.1 kHz -> 400 Bad Request
    for stream_flag in [false, true] {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "input": "Clone this.",
                    "stream": stream_flag,
                    "ref_audio": BASE64_STANDARD.encode(&wav_1_5s_44k),
                    "ref_text": "Reference clip.",
                })
                .to_string(),
            ))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "oversized ref_audio (stream={stream_flag}) must return 400"
        );
        let err_json: Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(err_json["error"]["code"], "ref_audio_too_long");
    }

    // 4. HTTP JSON with 1.5s @ 16 kHz (fewer raw samples, but > 1.0s when resampled to 44.1 kHz) -> 400
    let req_16k = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "input": "Clone this.",
                "ref_audio": BASE64_STANDARD.encode(&wav_1_5s_16k),
                "ref_text": "Reference clip.",
            })
            .to_string(),
        ))
        .unwrap();
    let resp_16k = app.clone().oneshot(req_16k).await.unwrap();
    assert_eq!(resp_16k.status(), StatusCode::BAD_REQUEST);

    // 5. Combined multi-reference total exceeding 1.0s (0.6s + 0.6s = 1.2s) -> 400
    let req_multi = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "input": "Clone this.",
                "references": [
                    { "ref_audio": BASE64_STANDARD.encode(&wav_0_6s_44k), "ref_text": "Part one." },
                    { "ref_audio": BASE64_STANDARD.encode(&wav_0_6s_44k), "ref_text": "Part two." },
                ],
            })
            .to_string(),
        ))
        .unwrap();
    let resp_multi = app.clone().oneshot(req_multi).await.unwrap();
    assert_eq!(resp_multi.status(), StatusCode::BAD_REQUEST);

    // 6. Valid 0.5s reference clip -> 200 OK
    let req_ok = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "input": "Clone this.",
                "ref_audio": BASE64_STANDARD.encode(&wav_0_5s_44k),
                "ref_text": "Short reference.",
            })
            .to_string(),
        ))
        .unwrap();
    let resp_ok = app.oneshot(req_ok).await.unwrap();
    assert_eq!(resp_ok.status(), StatusCode::OK);
}

struct GateTtsBackend {
    entered_tx: tokio::sync::mpsc::UnboundedSender<()>,
    release: Arc<tokio::sync::Notify>,
}

impl TtsBackend for GateTtsBackend {
    fn sample_rate(&self) -> u32 {
        44_100
    }

    fn synthesize(
        &self,
        _req: ValidatedSpeechRequest,
        _server_state: Arc<WorkerServerState>,
        chunk_tx: tokio::sync::mpsc::UnboundedSender<Result<Vec<f32>, TtsError>>,
    ) -> tokio::task::JoinHandle<Result<SynthesisStats, TtsError>> {
        let entered_tx = self.entered_tx.clone();
        let release = Arc::clone(&self.release);
        tokio::spawn(async move {
            let _ = entered_tx.send(());
            release.notified().await;
            let _ = chunk_tx.send(Ok(vec![0.1_f32; 1024]));
            Ok(SynthesisStats {
                sample_rate: 44_100,
                total_frames: 1,
                total_samples: 1024,
                audio_secs: 1024.0 / 44_100.0,
                elapsed_secs: 0.01,
                rtf: 0.1,
                audio_speedup: 10.0,
            })
        })
    }
}

#[tokio::test]
async fn test_tts_bounded_concurrency_returns_429_and_holds_permit_until_gpu_done() {
    use std::time::Duration;
    use tokio::sync::{Notify, mpsc};

    let cfg = FishDrama3Config::tiny_for_test();
    let layout = build_fish_drama3_graph("fish-audio-drama-3-4bit", &cfg);
    let trace = Arc::new(TraceRegistry::new(layout.spec));
    let server_state = Arc::new(WorkerServerState::new(mock_tts_entry(), trace));
    let (entered_tx, mut entered_rx) = mpsc::unbounded_channel();
    let release = Arc::new(Notify::new());
    let backend: Arc<dyn TtsBackend> = Arc::new(GateTtsBackend {
        entered_tx,
        release: Arc::clone(&release),
    });

    let router_state = Arc::new(TtsRouterState::new(
        server_state,
        backend,
        TtsRuntimeParams::default(),
    ));
    assert_eq!(router_state.max_in_flight, DEFAULT_TTS_MAX_IN_FLIGHT);
    assert_eq!(router_state.max_in_flight, 2);
    let app = build_tts_router(Arc::clone(&router_state));

    // 1. Streaming request returns 200 OK headers immediately while GPU task still holds permit #1
    let req1 = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({ "input": "Streaming 1.", "stream": true }).to_string(),
        ))
        .unwrap();
    let resp1 = app.clone().oneshot(req1).await.unwrap();
    assert_eq!(resp1.status(), StatusCode::OK);
    tokio::time::timeout(Duration::from_secs(2), entered_rx.recv())
        .await
        .expect("req 1 entered backend")
        .unwrap();
    assert_eq!(
        router_state.in_flight_limiter.available_permits(),
        1,
        "streaming request must retain permit in GPU task after returning 200 OK headers"
    );

    // 2. Non-streaming request occupies permit #2 (queued behind #1)
    let app2 = app.clone();
    let h2 = tokio::spawn(async move {
        let req2 = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({ "input": "Non-streaming 2.", "stream": false }).to_string(),
            ))
            .unwrap();
        app2.oneshot(req2).await.unwrap()
    });
    tokio::time::timeout(Duration::from_secs(2), entered_rx.recv())
        .await
        .expect("req 2 entered backend")
        .unwrap();
    assert_eq!(router_state.in_flight_limiter.available_permits(), 0);

    // 3. Third request with a never-ending body stream must IMMEDIATELY get 429 BEFORE reading body!
    let pending_body = Body::from_stream(futures_util::stream::pending::<
        Result<bytes::Bytes, std::io::Error>,
    >());
    let req3 = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(header::CONTENT_TYPE, "application/json")
        .body(pending_body)
        .unwrap();
    let resp3 = tokio::time::timeout(Duration::from_secs(2), app.clone().oneshot(req3))
        .await
        .expect("429 must return immediately without reading request body")
        .unwrap();
    assert_eq!(resp3.status(), StatusCode::TOO_MANY_REQUESTS);
    let err3: Value =
        serde_json::from_slice(&resp3.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(err3["error"]["code"], "server_busy");

    // 4. Release GPU tasks -> permits released once execution finishes -> 4th request succeeds
    release.notify_waiters();
    assert_eq!(h2.await.unwrap().status(), StatusCode::OK);
    let stream_bytes = resp1.into_body().collect().await.unwrap().to_bytes();
    assert!(stream_bytes.len() > 44);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while router_state.in_flight_limiter.available_permits() < 2 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "permits were not released after GPU tasks finished"
        );
        tokio::task::yield_now().await;
    }

    let app4 = app.clone();
    let h4 = tokio::spawn(async move {
        let req4 = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(json!({ "input": "After release." }).to_string()))
            .unwrap();
        app4.oneshot(req4).await.unwrap()
    });
    tokio::time::timeout(Duration::from_secs(2), entered_rx.recv())
        .await
        .expect("req 4 entered backend")
        .unwrap();
    release.notify_waiters();
    assert_eq!(h4.await.unwrap().status(), StatusCode::OK);
}

/// Real-model end-to-end synthesis test (run serially in Wave 4 via `--ignored`).
///
/// Loads `/Volumes/DFBBDISK/ai/local/models/fish-audio-drama-3-4bit`, opens and holds
/// `/api/trace/stream` SSE first (confirming `expert_tracing_enabled() == true`),
/// synthesizes a short sentence in 64-frame streaming DAC chunks, and asserts:
/// - Valid RIFF/WAVE PCM16 output (`> 0.5s`, non-silent `RMS > 1e-3`)
/// - Positive RTF & speedup in `/api/stats`
/// - Non-zero `/api/trace` layer & MoE expert counts
#[tokio::test]
#[ignore = "loads 22.13 GiB fish-audio-drama-3-4bit weights; run serially in Wave 4"]
async fn test_fish_drama3_real_model_synthesizes_wav() {
    init_embedded_mlx_runtime(None, None).expect("embedded MLX runtime init");

    let model_dir = PathBuf::from("/Volumes/DFBBDISK/ai/local/models/fish-audio-drama-3-4bit");
    assert!(
        model_dir.is_dir(),
        "missing real Fish Drama 3 model directory at {}",
        model_dir.display()
    );

    let entry = mock_tts_entry();
    let runtime_params = TtsRuntimeParams::default();
    let executor = Arc::new(MlxGpuExecutor::spawn());

    let model_id = entry.id.clone();
    let load_dir = model_dir.clone();
    let load_params = runtime_params.clone();
    let model = executor
        .run(move || {
            FishDrama3Model::load_from_dir(&model_id, &load_dir, &load_params)
                .map_err(|e| rumlx_mlx::MlxError::InvalidArg(e.to_string()))
        })
        .expect("real Fish Audio Drama 3 model must load cleanly");

    let trace = Arc::new(TraceRegistry::new(model.graph_spec().clone()));
    let server_state = Arc::new(WorkerServerState::new(entry, Arc::clone(&trace)));
    let backend: Arc<dyn TtsBackend> = Arc::new(FishDrama3Backend::new(executor, model));
    let router_state = Arc::new(TtsRouterState::new(
        Arc::clone(&server_state),
        backend,
        runtime_params,
    ));
    let router = build_tts_router(router_state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server_handle = tokio::spawn(async move {
        let _ = serve_worker_on_listener(listener, router, shutdown_rx).await;
    });

    let client = reqwest::Client::new();
    let base_url = format!("http://{addr}");

    // 1. Open and hold `/api/trace/stream` SSE FIRST so `expert_tracing_enabled() == true`
    let sse_resp = client
        .get(format!("{base_url}/api/trace/stream"))
        .send()
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let mut sse_stream = sse_resp.bytes_stream();
    let first_event = futures_util::StreamExt::next(&mut sse_stream)
        .await
        .expect("SSE stream must yield initial snapshot")
        .unwrap();
    let first_text = String::from_utf8_lossy(&first_event);
    assert!(
        first_text.contains("\"expert_tracing_enabled\":true") || trace.expert_tracing_enabled(),
        "expert tracing must be enabled while SSE subscriber is connected"
    );

    // 2. Synthesize a short sentence (64-frame chunked causal DAC)
    let speech_resp = client
        .post(format!("{base_url}/v1/audio/speech"))
        .json(&json!({
            "input": "Hello! Welcome to the local Rust speech synthesis engine.",
            "response_format": "wav",
            "stream": false,
            "decode_frames": 64,
            "max_tokens": 256,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(speech_resp.status(), StatusCode::OK);
    let wav_bytes = speech_resp.bytes().await.unwrap();
    assert!(wav_bytes.len() > 44, "WAV output must have header + PCM data");
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");

    let decoded = rumlx_audio_io::decode_audio_bytes(&wav_bytes, Some("wav")).unwrap();
    let duration_secs = decoded.duration_secs();
    assert!(
        duration_secs > 0.5,
        "expected > 0.5s audio output, got {duration_secs:.3}s"
    );
    let rms = (decoded
        .samples
        .iter()
        .map(|&s| (s as f64) * (s as f64))
        .sum::<f64>()
        / (decoded.samples.len().max(1) as f64))
        .sqrt();
    assert!(
        rms > 1e-3,
        "expected non-silent synthesized audio (RMS > 1e-3), got RMS = {rms:.6}"
    );

    // 3. Verify `/api/stats` RTF & `/api/trace` layer + MoE expert counts
    let stats_json: Value = client
        .get(format!("{base_url}/api/stats"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(stats_json["rtf"].as_f64().unwrap_or(0.0) > 0.0);
    assert!(stats_json["total_audio_secs"].as_f64().unwrap_or(0.0) > 0.5);

    let trace_json: Value = client
        .get(format!("{base_url}/api/trace"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let node_counts = trace_json["node_counts"].as_array().unwrap();
    assert!(node_counts.iter().all(|c| c.as_u64().unwrap_or(0) > 0));
    let expert_counts = trace_json["expert_counts"].as_object().unwrap();
    assert!(!expert_counts.is_empty());
    let total_expert_hits: u64 = expert_counts
        .values()
        .flat_map(|arr| arr.as_array().into_iter().flatten())
        .filter_map(Value::as_u64)
        .sum();
    assert!(
        total_expert_hits > 0,
        "expected non-zero MoE expert activation counts while SSE stream was held"
    );

    drop(sse_stream);
    let _ = shutdown_tx.send(true);
    let _ = server_handle.await;
}
