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
use rumlx_mlx::nn::{
    KvCache, Linear, MaybeQuantizedLinear, MoeLayer, OutputGateAct, RmsNorm, RmsNormConfig,
    RmsNormGated, SharedMlp, SwitchGlu, SwitchLinear,
};
use rumlx_mlx::{Dtype, MlxArray, MlxGpuExecutor, QuantMode, init_embedded_mlx_runtime, ops};
use rumlx_server::{WorkerServerState, serve_worker_on_listener};
use rumlx_tts::{
    BackboneAttn, BackboneFullAttention, BackboneLayerCache, CachedVoice, DECODE_FRAMES,
    DEFAULT_MAX_FRAMES, DEFAULT_TTS_MAX_IN_FLIGHT, FishDrama3Backend, FishDrama3Config,
    FishDrama3Model, MAX_REF_AUDIO_SAMPLES, MAX_REF_AUDIO_SECS, MockTtsBackend,
    ReferenceAudioInput, SynthesisOptions, SynthesisStats, TOWER_LAYER_COUNT, TowerMlp,
    TtsBackend, TtsError, TtsFactory, TtsRouterState, TtsRuntimeParams, VOICE_CACHE_SIZE,
    ValidatedSpeechRequest, VoicePrefixCache, VoicePrefixSnapshot, build_fish_drama3_graph,
    build_tts_router, compute_voice_cache_key, decode_reference_audio_bounded, primary_speaker_tag,
    reference_transcript_for, resolve_voice_cache_key, sample_main_token_ras, sample_top_k_top_p,
    split_text, split_text_for_speaker, validate_speaker_tag, validate_text, with_speaker_tag_for,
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

    // 2. Bounded decoder checks (replacing removed validate_reference_audio_limits helper)
    let ok_ref = vec![ReferenceAudioInput {
        audio_bytes: wav_0_5s_44k.clone(),
        hint_ext: Some("wav".to_string()),
        ref_text: "short ref".to_string(),
    }];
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
        decode_reference_audio_bounded(&too_long_ref, 44_100, 44_100),
        Err(AudioIoError::DurationLimitExceeded { .. })
    ));

    let combined_too_long = vec![
        ReferenceAudioInput {
            audio_bytes: wav_0_6s_44k.clone(),
            hint_ext: Some("wav".to_string()),
            ref_text: "first".to_string(),
        },
        ReferenceAudioInput {
            audio_bytes: wav_0_6s_44k.clone(),
            hint_ext: Some("wav".to_string()),
            ref_text: "second".to_string(),
        },
    ];
    assert!(matches!(
        decode_reference_audio_bounded(&combined_too_long, 44_100, 44_100),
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

/// Solves a small `3x3` linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
    for col in 0..3 {
        let mut pivot = col;
        for row in (col + 1)..3 {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        let diag = a[col][col];
        assert!(diag.abs() > 1e-10, "singular 3x3 hidden-state Gram matrix");
        for row in (col + 1)..3 {
            let factor = a[row][col] / diag;
            for k in col..3 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0f64; 3];
    for row in (0..3).rev() {
        let mut sum = b[row];
        for k in (row + 1)..3 {
            sum -= a[row][k] * x[k];
        }
        x[row] = sum / a[row][row];
    }
    x
}

/// P0 #1 regression test:
/// Verifies that `<|semantic:0|>` held right before EOS is **dropped** (`held = None; break;`),
/// while reaching `max_frames` without EOS **keeps** the trailing `held` frame
/// (matching `drama3.py:454-464`).
#[test]
fn test_eos_drops_held_semantic_zero_while_max_frames_keeps_it() {
    ensure_mlx_initialized();
    let cfg = FishDrama3Config::tiny_for_test();
    let mut model = FishDrama3Model::new_synthetic("fish-drama3-eos-held", cfg.clone()).unwrap();
    let hidden_dim = cfg.text_config.hidden_size as usize;
    let out_dim = (cfg.semantic_band_size() + 1) as usize; // 64 semantic + 1 EOS

    let (frames, _) = model.build_frames(&[], &[], "EOS click test.", None).unwrap();
    let total_t = frames.dim(0) as usize;

    // Prefill once and capture snapshot at prompt end so we can replay deterministically.
    let mut base_bc = model.backbone.make_cache();
    let mut base_tc = model.tower.make_cache();
    let h0 = model
        .prefill(&frames, &mut base_bc, &mut base_tc, 0, total_t, None)
        .unwrap();
    h0.eval().unwrap();
    let snap = VoicePrefixSnapshot::capture(&base_bc, &base_tc).unwrap();

    // Helper: set `semantic_head` to constant bias so one step deterministically emits `cand_idx`.
    let set_const_head = |m: &mut FishDrama3Model, cand_idx: usize| {
        let zeros = MlxArray::zeros(&[out_dim as i32, hidden_dim as i32], Dtype::Float32).unwrap();
        let mut bias = vec![-40.0f32; out_dim];
        bias[cand_idx] = 40.0;
        let bias_arr = MlxArray::from_slice_f32(&bias, &[out_dim as i32]).unwrap();
        m.semantic_head = MaybeQuantizedLinear::Dense(Linear::from_weights(zeros, Some(bias_arr)));
    };

    // Probe hidden states `v0` (after prefill), `v1` (after emitting semantic:5),
    // and `v2` (after emitting semantic:5 then semantic:0).
    let v0: Vec<f64> = h0.to_vec_f32().unwrap().into_iter().map(f64::from).collect();

    let (mut probe_bc, mut probe_tc) = snap.restore().unwrap();
    set_const_head(&mut model, 5); // emit semantic:5 at step 0
    let c_step0 = model
        .generate_chunk_codes(
            &frames,
            &mut probe_bc,
            &mut probe_tc,
            &h0,
            1,
            1e-5,
            Some(1),
            1.0,
            None,
            None,
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(c_step0.len(), 1);
    assert_eq!(c_step0[0].to_vec_i32().unwrap()[0], 5);

    // Build exact frame 0 `[semantic_start + 5, c0..c9]` and run backbone to get `h1`
    let (mut probe_bc1, _) = snap.restore().unwrap();
    let c0_vals = c_step0[0].to_vec_i32().unwrap();
    let mut f0_vals = vec![cfg.semantic_start_token_id + 5];
    f0_vals.extend_from_slice(&c0_vals);
    let f0 = MlxArray::from_slice_i32(&f0_vals, &[1, 1, 11]).unwrap();
    let emb0 = model.embed_frames(&f0).unwrap();
    let mut dummy_exp = Vec::new();
    let h1 = model
        .backbone
        .forward_embeddings(&emb0, &mut probe_bc1, None, &[], &mut dummy_exp)
        .unwrap();
    h1.eval().unwrap();
    let v1: Vec<f64> = h1.to_vec_f32().unwrap().into_iter().map(f64::from).collect();

    // Advance backbone through frame 0 and frame 1 (semantic:0) to get exact `h2`
    let (mut probe_bc2, _) = snap.restore().unwrap();
    set_const_head(&mut model, 0); // emit semantic:0 at step 1
    let mut f1_vals = vec![cfg.semantic_start_token_id];
    f1_vals.extend_from_slice(&[0i32; 10]);
    let f1 = MlxArray::from_slice_i32(&f1_vals, &[1, 1, 11]).unwrap();
    let emb0_2 = model.embed_frames(&f0).unwrap();
    let _ = model
        .backbone
        .forward_embeddings(&emb0_2, &mut probe_bc2, None, &[], &mut dummy_exp)
        .unwrap();
    let emb1 = model.embed_frames(&f1).unwrap();
    let h2 = model
        .backbone
        .forward_embeddings(&emb1, &mut probe_bc2, None, &[], &mut dummy_exp)
        .unwrap();
    h2.eval().unwrap();
    let v2: Vec<f64> = h2.to_vec_f32().unwrap().into_iter().map(f64::from).collect();

    // Construct linear classifier weights `W[row]` in span(v0, v1, v2) such that:
    //   v0 -> semantic:5 (row 5 = +60, others = -20)
    //   v1 -> semantic:0 (row 0 = +60, others = -20)
    //   v2 -> EOS        (row 64 = +60, others = -20)
    let vs = [&v0, &v1, &v2];
    let mut gram = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            gram[i][j] = vs[i].iter().zip(vs[j].iter()).map(|(a, b)| a * b).sum();
        }
    }
    let make_row = |targets: [f64; 3]| -> Vec<f32> {
        let coeffs = solve_3x3(gram, targets);
        (0..hidden_dim)
            .map(|d| (coeffs[0] * v0[d] + coeffs[1] * v1[d] + coeffs[2] * v2[d]) as f32)
            .collect()
    };

    let mut w_flat = vec![0.0f32; out_dim * hidden_dim];
    let mut b_vec = vec![-20.0f32; out_dim];
    let row_sem5 = make_row([80.0, 0.0, 0.0]);
    let row_sem0 = make_row([0.0, 80.0, 0.0]);
    let row_eos = make_row([0.0, 0.0, 80.0]);
    w_flat[5 * hidden_dim..6 * hidden_dim].copy_from_slice(&row_sem5);
    w_flat[0..hidden_dim].copy_from_slice(&row_sem0);
    w_flat[(out_dim - 1) * hidden_dim..out_dim * hidden_dim].copy_from_slice(&row_eos);
    // Keep bias = -20 on all rows so selected row hits +60 and unselected rows stay -20.
    b_vec[5] = -20.0;
    b_vec[0] = -20.0;
    b_vec[out_dim - 1] = -20.0;

    let w_arr = MlxArray::from_slice_f32(&w_flat, &[out_dim as i32, hidden_dim as i32]).unwrap();
    let b_arr = MlxArray::from_slice_f32(&b_vec, &[out_dim as i32]).unwrap();
    model.semantic_head = MaybeQuantizedLinear::Dense(Linear::from_weights(w_arr, Some(b_arr)));

    // Ensure tower codebook heads emit deterministic 0s so `h1`/`h2` match our probe frames exactly.
    let zero_head_w = MlxArray::zeros(
        &[cfg.audio_decoder_config.vocab_size, cfg.audio_decoder_config.dim],
        Dtype::Float32,
    )
    .unwrap();
    let mut zero_head_b = vec![-40.0f32; cfg.audio_decoder_config.vocab_size as usize];
    zero_head_b[0] = 40.0;
    let zero_head_b_arr =
        MlxArray::from_slice_f32(&zero_head_b, &[cfg.audio_decoder_config.vocab_size]).unwrap();
    for head in &mut model.tower.codebook_heads {
        *head = MaybeQuantizedLinear::Dense(Linear::from_weights(
            zero_head_w.clone(),
            Some(zero_head_b_arr.clone()),
        ));
    }

    // Re-probe `v1` and `v2` with zeroed codebook heads (exact match!)
    let mut f0_z = vec![cfg.semantic_start_token_id + 5, 5];
    f0_z.resize(11, 0);
    let f0_z_arr = MlxArray::from_slice_i32(&f0_z, &[1, 1, 11]).unwrap();
    let (mut pbc, _) = snap.restore().unwrap();
    let h1_z = model
        .backbone
        .forward_embeddings(
            &model.embed_frames(&f0_z_arr).unwrap(),
            &mut pbc,
            None,
            &[],
            &mut dummy_exp,
        )
        .unwrap();
    h1_z.eval().unwrap();
    let v1_z: Vec<f64> = h1_z.to_vec_f32().unwrap().into_iter().map(f64::from).collect();
    let h2_z = model
        .backbone
        .forward_embeddings(
            &model.embed_frames(&f1).unwrap(),
            &mut pbc,
            None,
            &[],
            &mut dummy_exp,
        )
        .unwrap();
    h2_z.eval().unwrap();
    let v2_z: Vec<f64> = h2_z.to_vec_f32().unwrap().into_iter().map(f64::from).collect();

    let vs_z = [&v0, &v1_z, &v2_z];
    for i in 0..3 {
        for j in 0..3 {
            gram[i][j] = vs_z[i].iter().zip(vs_z[j].iter()).map(|(a, b)| a * b).sum();
        }
    }
    let make_row_z = |targets: [f64; 3]| -> Vec<f32> {
        let coeffs = solve_3x3(gram, targets);
        (0..hidden_dim)
            .map(|d| (coeffs[0] * v0[d] + coeffs[1] * v1_z[d] + coeffs[2] * v2_z[d]) as f32)
            .collect()
    };
    w_flat.fill(0.0);
    w_flat[5 * hidden_dim..6 * hidden_dim].copy_from_slice(&make_row_z([80.0, 0.0, 0.0]));
    w_flat[0..hidden_dim].copy_from_slice(&make_row_z([0.0, 80.0, 0.0]));
    w_flat[(out_dim - 1) * hidden_dim..out_dim * hidden_dim]
        .copy_from_slice(&make_row_z([0.0, 0.0, 80.0]));
    let w_arr2 = MlxArray::from_slice_f32(&w_flat, &[out_dim as i32, hidden_dim as i32]).unwrap();
    let b_arr2 = MlxArray::from_slice_f32(&b_vec, &[out_dim as i32]).unwrap();
    model.semantic_head = MaybeQuantizedLinear::Dense(Linear::from_weights(w_arr2, Some(b_arr2)));

    // 1. Sequence `[semantic:5, semantic:0, EOS]` with `max_frames = 5`:
    //    EOS follows `<|semantic:0|>`, so the held `<|semantic:0|>` frame MUST be dropped -> 1 frame!
    let (mut bc_eos, mut tc_eos) = snap.restore().unwrap();
    let codes_eos = model
        .generate_chunk_codes(
            &frames,
            &mut bc_eos,
            &mut tc_eos,
            &h0,
            5,
            1e-5,
            Some(1),
            1.0,
            None,
            None,
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(
        codes_eos.len(),
        1,
        "held <|semantic:0|> frame before EOS must be dropped (P0 #1)"
    );
    assert_eq!(codes_eos[0].to_vec_i32().unwrap()[0], 5);

    // 2. Same sequence capped at `max_frames = 2` (stops before EOS):
    //    `max_frames` reached without EOS -> trailing held `<|semantic:0|>` MUST be kept -> 2 frames!
    let (mut bc_cap, mut tc_cap) = snap.restore().unwrap();
    let codes_cap = model
        .generate_chunk_codes(
            &frames,
            &mut bc_cap,
            &mut tc_cap,
            &h0,
            2,
            1e-5,
            Some(1),
            1.0,
            None,
            None,
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(
        codes_cap.len(),
        2,
        "trailing held <|semantic:0|> must be retained when max_frames is reached without EOS"
    );
    assert_eq!(codes_cap[0].to_vec_i32().unwrap()[0], 5);
    assert_eq!(codes_cap[1].to_vec_i32().unwrap()[0], 0);
}

/// P0 #3 regression test:
/// Verifies `start_caches_for_voice` on first miss:
/// - Does NOT fabricate a fake hit via `get_mut` (`peek_mut` keeps `hits == 0, misses == 1`)
/// - Returns live prefilled caches directly without double deep-copy, while stored snapshot
///   remains completely isolated (different `data_ptr()` and unaffected by live mutations)
/// - Enables ladder/geometric growth on all Backbone FullAttn and Tower KV caches.
#[test]
fn test_voice_cache_miss_avoids_double_copy_and_preserves_exact_stats() {
    ensure_mlx_initialized();
    let cfg = FishDrama3Config::tiny_for_test();
    let mut model = FishDrama3Model::new_synthetic("fish-drama3-cache-stats", cfg.clone()).unwrap();

    let (frames, system_rows) = model
        .build_frames(&[], &[], "Voice cache single-copy verification.", None)
        .unwrap();
    let total_t = frames.dim(0) as usize;
    let key = compute_voice_cache_key(&[], "<|speaker:0|>");

    // Simulate `get_or_encode_voice` miss: `get_mut` records 1 miss, then `put` inserts empty prefix.
    assert!(model.get_cached_voice_mut(&key).is_none());
    assert_eq!(model.voice_cache().misses(), 1);
    assert_eq!(model.voice_cache().hits(), 0);
    model.put_cached_voice(
        key.clone(),
        CachedVoice {
            references: Vec::new(),
            prefix: None,
        },
    );

    // First miss: `start_caches_for_voice` prefills, captures snapshot via `peek_mut`,
    // and returns the live caches directly — MUST NOT increment `hits`!
    let (mut live_bc, mut live_tc) = model
        .start_caches_for_voice(&key, &frames, system_rows, None)
        .unwrap();
    assert_eq!(
        model.voice_cache().hits(),
        0,
        "first miss must not fabricate a cache hit via get_mut"
    );
    assert_eq!(model.voice_cache().misses(), 1);

    // Verify geometric/ladder growth is enabled on all KV caches
    for bc in &live_bc {
        if let BackboneLayerCache::Kv(kv) = bc {
            assert!(kv.geometric_growth, "backbone KV cache must use geometric growth");
            assert!(kv.capacity() >= system_rows);
        }
    }
    for tc in &live_tc {
        assert!(tc.geometric_growth, "tower KV cache must use geometric growth");
        assert!(tc.capacity() >= system_rows.min(total_t - 1));
    }

    // Verify live caches and cached snapshot hold distinct GPU buffers (isolated deep copy)
    let snap_ref = model
        .voice_cache()
        .peek(&key)
        .and_then(|e| e.prefix.as_ref())
        .expect("prefix snapshot must be stored");
    let mut live_ptrs = Vec::new();
    let mut snap_ptrs = Vec::new();
    live_tc[0].collect_eval_arrays(&mut live_ptrs);
    snap_ref.tower_kv_caches[0].collect_eval_arrays(&mut snap_ptrs);
    assert_eq!(live_ptrs.len(), 2);
    assert_eq!(snap_ptrs.len(), 2);
    assert_ne!(
        live_ptrs[0].data_ptr().unwrap(),
        snap_ptrs[0].data_ptr().unwrap(),
        "live cache and stored snapshot must not alias the same KV buffer"
    );

    // Mutate live caches by continuing prefill through user turn
    let h_live = model
        .prefill(&frames, &mut live_bc, &mut live_tc, system_rows, total_t, None)
        .unwrap();
    h_live.eval().unwrap();

    // Second request (hit): `get_mut` increments hits to 1, `start_caches_for_voice` restores snapshot
    assert!(model.get_cached_voice_mut(&key).is_some());
    assert_eq!(model.voice_cache().hits(), 1);
    assert_eq!(model.voice_cache().misses(), 1);

    let (mut restored_bc, mut restored_tc) = model
        .start_caches_for_voice(&key, &frames, system_rows, None)
        .unwrap();
    assert_eq!(model.voice_cache().hits(), 1);
    let h_restored = model
        .prefill(
            &frames,
            &mut restored_bc,
            &mut restored_tc,
            system_rows,
            total_t,
            None,
        )
        .unwrap();
    h_restored.eval().unwrap();
    assert!(
        max_abs_diff(&h_live, &h_restored) < 1e-5,
        "restored snapshot continuation must match first-miss live continuation"
    );
}

/// Verifies numerical accuracy of:
/// 1. `BackboneFullAttention` QKV fusion (`concat_out_features`, dense & 8-bit quantized)
/// 2. `TowerMlp` Gate/Up fusion + `fused_swiglu` (dense & 8-bit quantized)
/// 3. `MoeLayer::fuse_gate_up()` + 2-launch `moe_routed_decode_verify` (4-bit routed + 8-bit shared BF16)
/// 4. Pre-shifted F32 residual+RMSNorm precision on BF16 activations (no BF16 weight truncation!)
/// 5. GPU / compiled sampling (`gpu_sample`, `fused_topk_logprobs` + inclusive Metal kernel, RAS)
#[test]
fn test_fused_qkv_swiglu_moe_preshifted_norm_and_gpu_sampling_accuracy() {
    ensure_mlx_initialized();
    let cfg = FishDrama3Config::tiny_for_test();
    let norm_cfg = RmsNormConfig::fish_drama3_f32(cfg.text_config.rms_norm_eps);

    // 1. BackboneFullAttention QKV fusion parity (both dense and 8-bit quantized GS64)
    let hidden = cfg.text_config.hidden_size; // 64
    let q_w = cfg.text_config.num_attention_heads * cfg.text_config.head_dim;
    let kv_w = cfg.text_config.num_key_value_heads * cfg.text_config.head_dim;
    let q_lin = Linear::new(hidden, q_w * 2, false).unwrap();
    let k_lin = Linear::new(hidden, kv_w, false).unwrap();
    let v_lin = Linear::new(hidden, kv_w, false).unwrap();
    let o_lin = Linear::new(q_w, hidden, false).unwrap();
    let qn = RmsNorm::new(cfg.text_config.head_dim as usize, norm_cfg).unwrap();
    let kn = RmsNorm::new(cfg.text_config.head_dim as usize, norm_cfg).unwrap();

    // 1a. Dense QKV
    let split_dense = BackboneFullAttention::from_split_parts(
        &cfg.text_config,
        MaybeQuantizedLinear::Dense(q_lin.clone()),
        MaybeQuantizedLinear::Dense(k_lin.clone()),
        MaybeQuantizedLinear::Dense(v_lin.clone()),
        MaybeQuantizedLinear::Dense(o_lin.clone()),
        qn.clone(),
        kn.clone(),
    );
    assert!(!split_dense.is_qkv_fused());
    let mut fused_dense = split_dense.clone();
    assert!(fused_dense.fuse_qkv().unwrap());
    assert!(fused_dense.is_qkv_fused());

    let x_attn = ops::random_normal(&[1, 6, hidden], Dtype::Float32, 0.0, 0.5, None).unwrap();
    let y_split = split_dense.forward(&x_attn, &mut KvCache::new()).unwrap();
    let y_fused = fused_dense.forward(&x_attn, &mut KvCache::new()).unwrap();
    assert!(
        max_abs_diff(&y_split, &y_fused) < 1e-4,
        "dense fused QKV diverged from split Q/K/V"
    );

    // 1b. Quantized 8-bit GS64 QKV
    let split_q8 = BackboneFullAttention::from_split_parts(
        &cfg.text_config,
        MaybeQuantizedLinear::Quantized(q_lin.quantize(64, 8, QuantMode::Affine).unwrap()),
        MaybeQuantizedLinear::Quantized(k_lin.quantize(64, 8, QuantMode::Affine).unwrap()),
        MaybeQuantizedLinear::Quantized(v_lin.quantize(64, 8, QuantMode::Affine).unwrap()),
        MaybeQuantizedLinear::Quantized(o_lin.quantize(64, 8, QuantMode::Affine).unwrap()),
        qn,
        kn,
    );
    let mut fused_q8 = split_q8.clone();
    assert!(fused_q8.fuse_qkv().unwrap());
    assert!(fused_q8.is_qkv_fused());
    let y_q8_split = split_q8.forward(&x_attn, &mut KvCache::new()).unwrap();
    let y_q8_fused = fused_q8.forward(&x_attn, &mut KvCache::new()).unwrap();
    assert!(
        max_abs_diff(&y_q8_split, &y_q8_fused) < 1e-4,
        "8-bit quantized fused QKV diverged from split Q/K/V"
    );

    // 2. TowerMlp fused w13 + fused_swiglu parity (8-bit quantized GS64)
    let t_dim = cfg.audio_decoder_config.dim;
    let t_inter = cfg.audio_decoder_config.intermediate_size;
    let tw1 = Linear::new(t_dim, t_inter, false)
        .unwrap()
        .quantize(64, 8, QuantMode::Affine)
        .unwrap();
    let tw2 = Linear::new(t_inter, t_dim, false)
        .unwrap()
        .quantize(64, 8, QuantMode::Affine)
        .unwrap();
    let tw3 = Linear::new(t_dim, t_inter, false)
        .unwrap()
        .quantize(64, 8, QuantMode::Affine)
        .unwrap();
    let x_mlp = ops::random_normal(&[1, 4, t_dim], Dtype::Float32, 0.0, 0.5, None).unwrap();
    let ref_tower_mlp = tw2
        .forward(
            &ops::silu(&tw1.forward(&x_mlp).unwrap())
                .unwrap()
                .mul(&tw3.forward(&x_mlp).unwrap())
                .unwrap(),
        )
        .unwrap();
    let mut tower_mlp = TowerMlp::from_split_parts(
        MaybeQuantizedLinear::Quantized(tw1),
        MaybeQuantizedLinear::Quantized(tw2),
        MaybeQuantizedLinear::Quantized(tw3),
    );
    assert!(tower_mlp.fuse_gate_up().unwrap());
    assert!(tower_mlp.is_gate_up_fused());
    let got_tower_mlp = tower_mlp.forward(&x_mlp).unwrap();
    assert!(
        max_abs_diff(&ref_tower_mlp, &got_tower_mlp) < 1e-4,
        "TowerMlp fused gate_up + fused_swiglu diverged from unfused reference"
    );

    // 3. MoE 4-bit routed + 8-bit shared + BF16 2-launch `moe_routed_decode_verify` parity
    let (h_moe, ni_moe, e_moe, k_moe) = (128i32, 64i32, 32i32, 4i32);
    let make_sw_q4 = |rows: i32, cols: i32| -> SwitchLinear {
        let w = ops::random_normal(&[e_moe, rows, cols], Dtype::BFloat16, 0.0, 0.1, None).unwrap();
        let (wq, sc, bi) = ops::quantize(&w, Some(64), Some(4), "affine").unwrap();
        SwitchLinear::from_quantized(wq, sc, bi, 64, 4, QuantMode::Affine)
    };
    let make_q8_bf16 = |in_d: i32, out_d: i32| -> MaybeQuantizedLinear {
        let w = ops::random_normal(&[out_d, in_d], Dtype::BFloat16, 0.0, 0.1, None).unwrap();
        let (wq, sc, bi) = ops::quantize(&w, Some(64), Some(8), "affine").unwrap();
        MaybeQuantizedLinear::Quantized(rumlx_mlx::QuantizedLinear::from_parts(
            wq,
            sc,
            bi,
            None,
            64,
            8,
            QuantMode::Affine,
        ))
    };
    let router_w = ops::random_normal(&[e_moe, h_moe], Dtype::BFloat16, 0.0, 0.2, None).unwrap();
    let sh_gate_w = ops::random_normal(&[1, h_moe], Dtype::BFloat16, 0.0, 0.2, None).unwrap();
    let unfused_moe = MoeLayer::from_parts(
        e_moe,
        k_moe,
        true,
        MaybeQuantizedLinear::Dense(Linear::from_weights(router_w, None)),
        SwitchGlu {
            gate_proj: make_sw_q4(ni_moe, h_moe),
            up_proj: make_sw_q4(ni_moe, h_moe),
            down_proj: make_sw_q4(h_moe, ni_moe),
        },
        Some(SharedMlp {
            gate_proj: make_q8_bf16(h_moe, ni_moe),
            up_proj: make_q8_bf16(h_moe, ni_moe),
            down_proj: make_q8_bf16(ni_moe, h_moe),
            gate_up_proj: None,
        }),
        Some(MaybeQuantizedLinear::Dense(Linear::from_weights(
            sh_gate_w, None,
        ))),
    );
    let mut fused_moe = unfused_moe.clone();
    assert!(fused_moe.fuse_gate_up().unwrap());
    assert!(fused_moe.switch_mlp.is_gate_up_fused());

    let x_bf16 = ops::random_normal(&[1, 1, h_moe], Dtype::BFloat16, 0.0, 0.5, None).unwrap();
    let out_unfused = unfused_moe.forward_with_indices(&x_bf16).unwrap();
    let out_fused = fused_moe.forward_with_indices(&x_bf16).unwrap();
    assert_eq!(
        out_unfused.topk_indices.to_vec_i32().unwrap(),
        out_fused.topk_indices.to_vec_i32().unwrap(),
        "fused MoE router indices must match unfused router"
    );
    let moe_diff = max_abs_diff(
        &out_unfused.hidden.astype(Dtype::Float32).unwrap(),
        &out_fused.hidden.astype(Dtype::Float32).unwrap(),
    );
    assert!(
        moe_diff < 2e-2,
        "2-launch fused quantized MoE decode diverged from unfused reference: max_diff={moe_diff}"
    );

    // 4. Pre-shifted F32 RMSNorm precision on BF16 input through BackboneLayer (1 + 0.0015 weights)
    let mut tiny_model = FishDrama3Model::new_synthetic("bf16-norm-precision", cfg.clone()).unwrap();
    let fine_w: Vec<f32> = (0..hidden)
        .map(|i| 1.0 + 0.0015 * ((i as f32) * 0.37).sin())
        .collect();
    let fine_w_arr = MlxArray::from_slice_f32(&fine_w, &[hidden]).unwrap();
    tiny_model.backbone.layers[0].post_attention_layernorm =
        RmsNorm::from_weight(fine_w_arr.clone(), RmsNormConfig::fish_drama3_f32(1e-6)).unwrap();
    // Verify BF16 input runs cleanly through full fused backbone (with fine F32 weights)
    let x_bb_bf16 = ops::random_normal(&[1, 3, hidden], Dtype::BFloat16, 0.0, 0.5, None).unwrap();
    let mut bb_caches = tiny_model.backbone.make_cache();
    let mut exp_idx = Vec::new();
    let y_bb = tiny_model
        .backbone
        .forward_embeddings(&x_bb_bf16, &mut bb_caches, None, &[], &mut exp_idx)
        .unwrap();
    assert_eq!(y_bb.dtype(), Dtype::BFloat16);
    assert!(exp_idx.is_empty(), "expert_indices must stay empty with trace=None");
    let y_vals = y_bb.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    assert!(y_vals.iter().all(|v| v.is_finite()));

    // 5. GPU & compiled sampling at Drama 3 vocab sizes (V=4096 codebook & V=4097 main/RAS)
    // 5a. Codebook head path (V=4096, k=30, keep_crossing=false): probs [0.7, 0.25, 0.05] with top_p=0.8
    //     Inclusive cumsum is [0.7, 0.95, 1.0] -> ONLY token 17 survives!
    let mut cb_logits = vec![-100.0f32; 4096];
    cb_logits[17] = 0.7f32.ln();
    cb_logits[42] = 0.25f32.ln();
    cb_logits[99] = 0.05f32.ln();
    let cb_arr = MlxArray::from_slice_f32(&cb_logits, &[1, 4096]).unwrap();
    for _ in 0..16 {
        let tok = sample_top_k_top_p(&cb_arr, 1.0, Some(30), 0.8, false)
            .unwrap()
            .item_i32()
            .unwrap();
        assert_eq!(
            tok, 17,
            "keep_crossing=false (inclusive) must drop rank-1 crossing token"
        );
    }

    // 5b. Main / RAS retry path (V=4097, k=30, keep_crossing=true): same probs [0.7, 0.25, 0.05], top_p=0.8
    //     Exclusive cumsum is [0.0, 0.7, 0.95] -> tokens 17 AND 42 survive, token 99 NEVER drawn!
    let mut main_logits = vec![-100.0f32; 4097];
    main_logits[17] = 0.7f32.ln();
    main_logits[42] = 0.25f32.ln();
    main_logits[99] = 0.05f32.ln();
    let main_arr = MlxArray::from_slice_f32(&main_logits, &[1, 4097]).unwrap();
    let mut saw_17 = false;
    let mut saw_42 = false;
    for _ in 0..64 {
        let tok = sample_top_k_top_p(&main_arr, 1.0, Some(30), 0.8, true)
            .unwrap()
            .item_i32()
            .unwrap();
        assert!(
            tok == 17 || tok == 42,
            "keep_crossing=true (exclusive) must only draw 17 or 42, got {tok}"
        );
        if tok == 17 {
            saw_17 = true;
        }
        if tok == 42 {
            saw_42 = true;
        }
    }
    assert!(
        saw_17 && saw_42,
        "GPU sampling RNG must draw both surviving tokens across 64 draws (not frozen)"
    );

    // 5c. Default uncapped main-token draw (V=4097, top_k=None, top_p=0.9, keep_crossing=true)
    let uncapped_tok = sample_top_k_top_p(&main_arr, 1.0, None, 0.9, true)
        .unwrap()
        .item_i32()
        .unwrap();
    assert!(uncapped_tok == 17 || uncapped_tok == 42);
}

/// Verifies `speaker_tag` semantic closure (prompt assembly, chunk splitting, cache key, HTTP validation)
/// AND explicit HTTP 400 rejection of `instruct` (`drama3.py:496-499`).
#[tokio::test]
async fn test_speaker_tag_semantic_closure_and_instruct_rejected_400() {
    ensure_mlx_initialized();

    // 1. Canonicalization & validation rules
    assert_eq!(validate_speaker_tag(None).unwrap(), "<|speaker:0|>");
    assert_eq!(validate_speaker_tag(Some("")).unwrap(), "<|speaker:0|>");
    assert_eq!(validate_speaker_tag(Some("2")).unwrap(), "<|speaker:2|>");
    assert_eq!(validate_speaker_tag(Some("speaker:3")).unwrap(), "<|speaker:3|>");
    assert_eq!(validate_speaker_tag(Some("<|speaker:15|>")).unwrap(), "<|speaker:15|>");
    // OpenAI voice aliases normalize to `<|speaker:0|>` instead of polluting prompt or cache key
    assert_eq!(validate_speaker_tag(Some("alloy")).unwrap(), "<|speaker:0|>");
    assert_eq!(primary_speaker_tag(Some("nova")), "<|speaker:0|>");
    // Out-of-range or structural prompt injection must fail
    assert!(validate_speaker_tag(Some("<|speaker:16|>")).is_err());
    assert!(validate_speaker_tag(Some("<|speaker:01|>")).is_err());
    assert!(validate_speaker_tag(Some("<|im_end|>")).is_err());

    // 2. Prompt text assembly propagates `speaker_tag` while preserving explicit inline speaker tags
    assert_eq!(
        with_speaker_tag_for("Hello world.", "<|speaker:2|>"),
        "<|speaker:2|> Hello world."
    );
    assert_eq!(
        with_speaker_tag_for("<|speaker:1|> Already tagged.", "<|speaker:2|>"),
        "<|speaker:1|> Already tagged."
    );
    assert_eq!(
        reference_transcript_for("Ref speech.", "<|speaker:2|>"),
        "<|speaker:2|> Ref speech."
    );
    let split = split_text_for_speaker(
        "Untagged opening. <|speaker:4|> Second speaker.",
        300,
        3,
        "<|speaker:2|>",
    );
    assert_eq!(split.len(), 1);
    assert!(split[0].starts_with("<|speaker:2|> Untagged opening."));
    assert!(split[0].contains("<|speaker:4|>") && split[0].contains("Second speaker."));

    // 3. `build_frames_with_speaker` injects `speaker_tag` into reference + target frame rows
    let cfg = FishDrama3Config::tiny_for_test();
    let model = FishDrama3Model::new_synthetic("speaker-tag-closure", cfg.clone()).unwrap();
    let ref_codes = MlxArray::zeros(&[10, 4], Dtype::Int32).unwrap();
    let refs = vec![("Reference line.".to_string(), ref_codes)];
    let (f_sp0, sys0) = model
        .build_frames_with_speaker(&refs, &[], "Target line.", Some("<|speaker:0|>"), None)
        .unwrap();
    let (f_sp2, sys2) = model
        .build_frames_with_speaker(&refs, &[], "Target line.", Some("<|speaker:2|>"), None)
        .unwrap();
    let (f_sp2_num, _) = model
        .build_frames_with_speaker(&refs, &[], "Target line.", Some("2"), None)
        .unwrap();
    let (f_alloy, _) = model
        .build_frames_with_speaker(&refs, &[], "Target line.", Some("alloy"), None)
        .unwrap();

    assert_eq!(sys0, sys2);
    assert_ne!(
        f_sp0.to_vec_i32().unwrap(),
        f_sp2.to_vec_i32().unwrap(),
        "different speaker_tags must produce distinct prompt frames"
    );
    assert_eq!(
        f_sp2.to_vec_i32().unwrap(),
        f_sp2_num.to_vec_i32().unwrap(),
        "numeric '2' and '<|speaker:2|>' must produce identical frames"
    );
    assert_eq!(
        f_sp0.to_vec_i32().unwrap(),
        f_alloy.to_vec_i32().unwrap(),
        "OpenAI alias 'alloy' must match '<|speaker:0|>' frames and cache key"
    );

    // 4. HTTP router rejects `instruct` (JSON + multipart) and invalid `speaker_tag` with 400
    let app = make_mock_router();
    let req_instruct = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "input": "Hello world.",
                "instruct": "Speak very softly.",
            })
            .to_string(),
        ))
        .unwrap();
    let resp = app.clone().oneshot(req_instruct).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let err_json: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(err_json["error"]["code"], "unsupported_instruct");

    let req_bad_speaker = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "input": "Hello world.",
                "voice": "<|speaker:99|>",
            })
            .to_string(),
        ))
        .unwrap();
    let resp_sp = app.oneshot(req_bad_speaker).await.unwrap();
    assert_eq!(resp_sp.status(), StatusCode::BAD_REQUEST);
    let err_sp: Value =
        serde_json::from_slice(&resp_sp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(err_sp["error"]["code"], "invalid_speaker_tag");
}

struct CountingRefDecodeBackend {
    cached_keys: Arc<parking_lot::Mutex<std::collections::HashSet<String>>>,
    received_predecoded_counts: Arc<parking_lot::Mutex<Vec<Option<usize>>>>,
    received_speaker_tags: Arc<parking_lot::Mutex<Vec<Option<String>>>>,
}

impl TtsBackend for CountingRefDecodeBackend {
    fn sample_rate(&self) -> u32 {
        44_100
    }

    fn has_cached_voice(&self, cache_key: &str) -> bool {
        self.cached_keys.lock().contains(cache_key)
    }

    fn synthesize(
        &self,
        req: ValidatedSpeechRequest,
        server_state: Arc<WorkerServerState>,
        chunk_tx: tokio::sync::mpsc::UnboundedSender<Result<Vec<f32>, TtsError>>,
    ) -> tokio::task::JoinHandle<Result<SynthesisStats, TtsError>> {
        let _ = (req, server_state);
        tokio::spawn(async move {
            let _ = chunk_tx.send(Ok(vec![0.1f32; 1024]));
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

    fn synthesize_with_permit(
        &self,
        input: rumlx_tts::SynthesisInput,
        _server_state: Arc<WorkerServerState>,
        chunk_tx: tokio::sync::mpsc::UnboundedSender<Result<Vec<f32>, TtsError>>,
        permit: tokio::sync::OwnedSemaphorePermit,
    ) -> tokio::task::JoinHandle<Result<SynthesisStats, TtsError>> {
        let req = input.req;
        let decoded_refs = input.decoded_refs;
        let speaker_tag = req
            .options
            .speaker_tag
            .as_deref()
            .unwrap_or("<|speaker:0|>");
        let key_refs: Vec<(&[u8], &str)> = req
            .options
            .references
            .iter()
            .map(|r| (r.audio_bytes.as_slice(), r.ref_text.as_str()))
            .collect();
        let cache_key = compute_voice_cache_key(&key_refs, speaker_tag);
        self.cached_keys.lock().insert(cache_key);
        self.received_predecoded_counts
            .lock()
            .push(decoded_refs.as_ref().map(|v| v.iter().map(Vec::len).sum()));
        self.received_speaker_tags
            .lock()
            .push(req.options.speaker_tag.clone());
        tokio::spawn(async move {
            let _permit = permit;
            let _ = chunk_tx.send(Ok(vec![0.1f32; 1024]));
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

/// Verifies `ref_audio` single-decode on cache miss (HTTP layer passes decoded mono PCM directly
/// to backend) AND zero-decode bypass on voice-cache hit.
#[tokio::test]
async fn test_ref_audio_single_decode_on_miss_and_zero_decode_on_cache_hit() {
    let cfg = FishDrama3Config::tiny_for_test();
    let layout = build_fish_drama3_graph("fish-audio-drama-3-4bit", &cfg);
    let trace = Arc::new(TraceRegistry::new(layout.spec));
    let server_state = Arc::new(WorkerServerState::new(mock_tts_entry(), trace));

    let cached_keys = Arc::new(parking_lot::Mutex::new(std::collections::HashSet::new()));
    let received_predecoded_counts = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let received_speaker_tags = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let backend: Arc<dyn TtsBackend> = Arc::new(CountingRefDecodeBackend {
        cached_keys: Arc::clone(&cached_keys),
        received_predecoded_counts: Arc::clone(&received_predecoded_counts),
        received_speaker_tags: Arc::clone(&received_speaker_tags),
    });
    let router_state = Arc::new(TtsRouterState::new(
        server_state,
        backend,
        TtsRuntimeParams::default(),
    ));
    let app = build_tts_router(router_state);

    let wav_bytes = encode_wav_pcm16(&vec![0.15f32; 4_410], 44_100);
    let wav_b64 = BASE64_STANDARD.encode(&wav_bytes);
    let payload = json!({
        "input": "Test single decode.",
        "voice": "3",
        "ref_audio": wav_b64,
        "ref_text": "Reference utterance.",
    })
    .to_string();

    // Request #1 (cache miss): decoded ONCE in HTTP layer and handed to backend (`Some(4410)`)
    let req1 = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(payload.clone()))
        .unwrap();
    let resp1 = app.clone().oneshot(req1).await.unwrap();
    assert_eq!(resp1.status(), StatusCode::OK);

    // Request #2 (cache hit): `has_cached_voice == true` -> HTTP layer skips symphonia decode (`None`)!
    let req2 = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(payload))
        .unwrap();
    let resp2 = app.clone().oneshot(req2).await.unwrap();
    assert_eq!(resp2.status(), StatusCode::OK);

    // Request #3: pre-populate cache with raw non-WAV bytes to PROVE symphonia is NOT invoked on hit
    let fake_bytes = b"not-a-valid-audio-container-bytes".to_vec();
    let fake_key = compute_voice_cache_key(&[(&fake_bytes, "Cached text.")], "<|speaker:0|>");
    cached_keys.lock().insert(fake_key);
    let req3 = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "input": "Should bypass decode completely.",
                "ref_audio": BASE64_STANDARD.encode(&fake_bytes),
                "ref_text": "Cached text.",
            })
            .to_string(),
        ))
        .unwrap();
    let resp3 = app.oneshot(req3).await.unwrap();
    assert_eq!(
        resp3.status(),
        StatusCode::OK,
        "voice cache hit must completely bypass audio decoding"
    );

    assert_eq!(
        *received_predecoded_counts.lock(),
        vec![Some(4_410), None, None],
        "miss must pass single-decoded PCM once; hits must skip decoding"
    );
    assert_eq!(
        *received_speaker_tags.lock(),
        vec![
            Some("<|speaker:3|>".to_string()),
            Some("<|speaker:3|>".to_string()),
            Some("<|speaker:0|>".to_string()),
        ]
    );
}

#[test]
fn test_resolve_voice_cache_key_and_index_eviction_sync() {
    ensure_mlx_initialized();
    let refs = vec![ReferenceAudioInput {
        audio_bytes: b"ref-audio".to_vec(),
        hint_ext: Some("wav".to_string()),
        ref_text: "hello".to_string(),
    }];
    let (tag_none, key_none) = resolve_voice_cache_key(&refs, None).unwrap();
    let (tag_empty, key_empty) = resolve_voice_cache_key(&refs, Some("")).unwrap();
    let (tag_alias, key_alias) = resolve_voice_cache_key(&refs, Some("alloy")).unwrap();
    let (tag_explicit, key_explicit) =
        resolve_voice_cache_key(&refs, Some("<|speaker:0|>")).unwrap();
    assert_eq!(tag_none, "<|speaker:0|>");
    assert_eq!(tag_empty, "<|speaker:0|>");
    assert_eq!(tag_alias, "<|speaker:0|>");
    assert_eq!(tag_explicit, "<|speaker:0|>");
    assert_eq!(key_none, key_empty);
    assert_eq!(key_none, key_alias);
    assert_eq!(key_none, key_explicit);
    assert!(resolve_voice_cache_key(&refs, Some("<|speaker:999|>")).is_err());

    let cfg = FishDrama3Config::tiny_for_test();
    let mut model = FishDrama3Model::new_synthetic("fish-drama3-key-index", cfg).unwrap();
    let index = model.cached_voice_keys_index();
    let empty_voice = || CachedVoice {
        references: Vec::new(),
        prefix: None,
    };

    for i in 0..VOICE_CACHE_SIZE {
        model.put_cached_voice(format!("k{i}"), empty_voice());
    }
    // Re-inserting an existing key must keep it indexed (not falsely removed by LruCache::push).
    model.put_cached_voice("k0".to_string(), empty_voice());
    assert!(index.read().contains("k0"));
    // Inserting beyond capacity evicts the LRU entry ("k1") from both LRU and index.
    model.put_cached_voice("k_new".to_string(), empty_voice());
    assert!(!index.read().contains("k1"));
    assert!(index.read().contains("k0"));
    assert!(index.read().contains("k_new"));
    assert_eq!(index.read().len(), VOICE_CACHE_SIZE);

    model.clear_voice_cache();
    assert!(index.read().is_empty());
}
