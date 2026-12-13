//! Unit tests and real-weight integration test (`#[ignore]`) for `rumlx-asr`.

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use http_body_util::BodyExt;
use rumlx_asr::{
    ASR_RUNTIME_WORKSPACE_BYTES, AsrBackend, AsrError, AsrFactory, AsrServerDefaults,
    CohereAsrConfig, CohereAsrModel, CohereDecoder, ConformerEncoder,
    DEFAULT_ENERGY_WINDOW_SAMPLES, DEFAULT_MAX_AUDIO_MONO_SAMPLES, DecoderConfig, EncoderConfig,
    TranscribeOptions, TranscriptSegment, TranscriptionOutput, WordAligner, WordTimestamp,
    build_asr_graph_spec, build_asr_router, build_prompt_tokens, ctc_spans,
    decode_and_resample_asr_audio, format_prompt_string, join_segment_texts,
    max_mono_samples_for_workspace, place_word_boundaries, plan_audio_chunks,
};
use rumlx_audio_io::{AudioIoError, encode_wav_pcm16};
use rumlx_core::{
    ArchitectureId, GIB, HardwareProfile, MemorySnapshot, ModelCapabilities, ModelEntry,
    ModelFactory, ModelKind, TraceRegistry, check_admission,
};
use rumlx_mlx::{Dtype, MlxArray, SafetensorsLoader, eval, init_embedded_mlx_runtime, ops};
use rumlx_server::WorkerServerState;
use serde_json::{Value, json};
use tower::ServiceExt;

const REAL_MODEL_DIR: &str = "/Volumes/DFBBDISK/ai/local/models/cohere-transcribe-2.0-8bit";
const REAL_AUDIO_SAMPLE: &str =
    "/Volumes/DFBBDISK/ai/local/rumlx/3rd/mlx-audio/examples/voice_prompts/en_woman.wav";

fn sample_model_entry(word_timestamps: bool) -> ModelEntry {
    ModelEntry {
        id: "cohere-transcribe-2-0-8bit".to_string(),
        name: "cohere-transcribe-2.0-8bit".to_string(),
        path: PathBuf::from(REAL_MODEL_DIR),
        kind: ModelKind::Asr,
        arch: ArchitectureId::CohereAsrV2,
        capabilities: ModelCapabilities {
            asr: true,
            word_timestamps,
            ..Default::default()
        },
        disk_bytes: 2_567_665_059,
        default_params: json!({
            "language": "auto",
            "transcript_mode": "clean",
            "word_timestamps": false,
        }),
    }
}

#[test]
fn test_cohere_decoder_distinguishes_self_gqa_and_cross_mha() {
    init_embedded_mlx_runtime(None, None).expect("embedded MLX runtime init must succeed");

    // Exact Cohere Transcribe 2.0 decoder dimensions (using compact vocab for fast unit test).
    let dec_cfg = DecoderConfig {
        vocab_size: 512,
        ..Default::default()
    };
    assert_eq!(dec_cfg.hidden_size, 1024);
    assert_eq!(dec_cfg.num_hidden_layers, 8);
    assert_eq!(dec_cfg.num_attention_heads, 8);
    assert_eq!(dec_cfg.num_key_value_heads, 4);
    assert_eq!(dec_cfg.head_dim, 128);
    assert_eq!(dec_cfg.encoder_hidden_size, 1280);
    assert_eq!(dec_cfg.self_kv_dim(), 512);
    assert_eq!(dec_cfg.cross_kv_dim(), 1024);

    let decoder = CohereDecoder::new_synthetic(&dec_cfg, true).expect("synthetic decoder");

    // Verify shared 1280 -> 1024 encoder bridge projection
    assert_eq!(decoder.proj.in_features(), 1280);
    assert_eq!(decoder.proj.out_features(), 1024);
    assert_eq!(decoder.layers.len(), 8);

    // Verify EVERY decoder layer strictly separates 8Q/4KV Self-Attn (512) vs 8Q/8KV Cross-Attn (1024)
    for (idx, layer) in decoder.layers.iter().enumerate() {
        assert_eq!(layer.self_attn.num_heads, 8, "layer {idx} self Q heads");
        assert_eq!(layer.self_attn.num_kv_heads, 4, "layer {idx} self KV heads");
        assert_eq!(layer.self_attn.q_proj.out_features(), 1024);
        assert_eq!(layer.self_attn.k_proj.out_features(), 512);
        assert_eq!(layer.self_attn.v_proj.out_features(), 512);
        assert!(layer.self_attn.rope_theta.is_some());

        assert_eq!(layer.encoder_attn.num_heads, 8, "layer {idx} cross Q heads");
        assert_eq!(layer.encoder_attn.num_kv_heads, 8, "layer {idx} cross KV heads");
        assert_eq!(layer.encoder_attn.q_proj.out_features(), 1024);
        assert_eq!(layer.encoder_attn.k_proj.out_features(), 1024);
        assert_eq!(layer.encoder_attn.v_proj.out_features(), 1024);
        assert!(layer.encoder_attn.rope_theta.is_none());
    }

    let full_cfg = CohereAsrConfig {
        vocab_size: dec_cfg.vocab_size,
        decoder_config: dec_cfg.clone(),
        ..Default::default()
    };
    let (graph_spec, graph_nodes) = build_asr_graph_spec("synthetic-cohere", &full_cfg);
    let trace = TraceRegistry::new(graph_spec);

    // 1. Project synthetic encoder hidden states [B=1, T_enc=16, 1280] -> memory [1, 16, 1024]
    //    and precompute/cache all 8 layers' Cross-Attention K/V ([1, 8, 16, 128]).
    let enc_hidden = ops::random_normal(&[1, 16, 1280], Dtype::Float32, 0.0, 0.05, None)
        .expect("random encoder hidden");
    let (memory, mut cache) = decoder
        .project_and_cache_cross_kv(&enc_hidden, Some((&trace, &graph_nodes)))
        .expect("project_and_cache_cross_kv");
    memory.eval().expect("eval memory");
    assert_eq!(memory.shape(), vec![1, 16, 1024]);
    assert!(cache.all_cross_cached());
    for (idx, lc) in cache.layers.iter().enumerate() {
        let (k, v) = lc.cross_kv.as_ref().expect("cross_kv populated");
        assert_eq!(k.shape(), vec![1, 8, 16, 128], "layer {idx} cross K shape");
        assert_eq!(v.shape(), vec![1, 8, 16, 128], "layer {idx} cross V shape");
    }

    // 2. Prompt prefill pass (6 prompt tokens)
    let prompt_ids = MlxArray::from_slice_i32(&[1, 2, 3, 4, 5, 6], &[1, 6]).expect("prompt ids");
    let logits_prefill = decoder
        .forward_logits(&prompt_ids, Some(&memory), None, &mut cache, Some((&trace, &graph_nodes)))
        .expect("prefill logits");
    logits_prefill.eval().expect("eval prefill logits");
    assert_eq!(logits_prefill.shape(), vec![1, 6, 512]);
    assert_eq!(cache.self_offset(), 6);
    for (idx, lc) in cache.layers.iter().enumerate() {
        let (sk, sv) = lc.self_kv.fetch().expect("fetch self kv").expect("non-empty");
        assert_eq!(sk.shape(), vec![1, 4, 6, 128], "layer {idx} self GQA K shape");
        assert_eq!(sv.shape(), vec![1, 4, 6, 128], "layer {idx} self GQA V shape");
    }

    // 3. Incremental 1-token autoregressive decode passing memory = None (proving cached Cross-KV reuse!)
    let next_id = MlxArray::from_slice_i32(&[7], &[1, 1]).expect("next token");
    let logits_step = decoder
        .forward_logits(&next_id, None, None, &mut cache, Some((&trace, &graph_nodes)))
        .expect("step logits reusing cached cross KV");
    logits_step.eval().expect("eval step logits");
    assert_eq!(logits_step.shape(), vec![1, 1, 512]);
    assert_eq!(cache.self_offset(), 7);

    // 4. Verify zero-overhead CPU trace counts
    let snap = trace.snapshot();
    assert_eq!(snap.node_counts[graph_nodes.encoder_proj], 1);
    for &dec_node in &graph_nodes.decoder_layers {
        assert_eq!(snap.node_counts[dec_node], 2);
    }
    assert_eq!(snap.node_counts[graph_nodes.lm_head], 2);
}

#[test]
fn test_conformer_encoder_bf16_subsampler_and_capture() {
    init_embedded_mlx_runtime(None, None).expect("embedded MLX runtime init must succeed");

    let enc_cfg = EncoderConfig {
        hidden_size: 64,
        num_hidden_layers: 3,
        num_attention_heads: 4,
        intermediate_size: 128,
        conv_kernel_size: 9,
        subsampling_factor: 8,
        subsampling_conv_channels: 16,
        subsampling_conv_kernel_size: 3,
        subsampling_conv_stride: 2,
        num_mel_bins: 128,
        ..EncoderConfig::default()
    };

    let encoder = ConformerEncoder::new_synthetic(&enc_cfg, Dtype::BFloat16)
        .expect("synthetic BF16 conformer encoder");
    assert_eq!(encoder.input_dtype(), Dtype::BFloat16);

    // Batch of 2 with different valid mel lengths to exercise boolean attention masking
    let features = ops::random_normal(&[2, 40, 128], Dtype::BFloat16, 0.0, 0.1, None)
        .expect("random mel features");
    let out = encoder
        .forward(&features, &[40, 24], &[0, 2], None)
        .expect("conformer forward");
    out.hidden.eval().expect("eval encoder output");

    // 40 -> 20 -> 10 -> 5; 24 -> 12 -> 6 -> 3
    assert_eq!(out.hidden.shape(), vec![2, 5, 64]);
    assert_eq!(out.hidden.dtype(), Dtype::BFloat16);
    assert_eq!(out.lengths, vec![5, 3]);
    assert!(out.attn_mask.is_some());
    assert!(out.captured_states.contains_key(&0));
    assert!(out.captured_states.contains_key(&2));
}

#[test]
fn test_long_audio_chunking_prompt_tokens_and_alignment_dp() {
    // 1. Quiet-boundary chunking on a 75s synthetic 16 kHz waveform
    let sr = 16_000usize;
    let total_samples = 75 * sr;
    let mut waveform = vec![0.5_f32; total_samples];
    // Insert a distinct silence valley from 32.0s to 32.5s inside the [30s..35s] search band
    for sample in &mut waveform[32 * sr..(32 * sr + sr / 2)] {
        *sample = 0.0;
    }

    let chunks = plan_audio_chunks(&waveform, sr as u32, 35, 5, DEFAULT_ENERGY_WINDOW_SAMPLES);
    assert!(chunks.len() >= 3, "75s audio must split into >=3 chunks, got {chunks:?}");
    // First split must land right inside the quiet valley [32.0s..32.5s]
    assert!(
        chunks[0].1 >= 32 * sr && chunks[0].1 <= 32 * sr + sr / 2,
        "expected split inside quiet valley, got sample {}",
        chunks[0].1
    );
    // Contiguous full coverage
    assert_eq!(chunks[0].0, 0);
    assert_eq!(chunks.last().unwrap().1, total_samples);
    for pair in chunks.windows(2) {
        assert_eq!(pair[0].1, pair[1].0);
    }

    // Short audio <= 35s stays as a single chunk
    let short = vec![0.1_f32; 10 * sr];
    let short_chunks = plan_audio_chunks(&short, sr as u32, 35, 5, DEFAULT_ENERGY_WINDOW_SAMPLES);
    assert_eq!(short_chunks, vec![(0, 10 * sr)]);

    // 2. Prompt string construction & validation
    assert_eq!(
        format_prompt_string("en", "verbatim").unwrap(),
        "<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|en|>"
    );
    assert_eq!(
        format_prompt_string("auto", "clean").unwrap(),
        "<|startofcontext|><|startoftranscript|><|pnc|><|clean|><|unklang|>"
    );
    assert!(format_prompt_string("xx_invalid", "clean").is_err());
    assert!(format_prompt_string("en", "raw_invalid").is_err());

    // 3. Segment text joining (space vs CJK no-space)
    let en_segs = vec![
        TranscriptSegment {
            id: 0,
            start: 0.0,
            end: 3.0,
            text: "Hello".into(),
            words: vec![],
        },
        TranscriptSegment {
            id: 1,
            start: 3.0,
            end: 6.0,
            text: "world.".into(),
            words: vec![],
        },
    ];
    assert_eq!(join_segment_texts(&en_segs, "en"), "Hello world.");

    let zh_segs = vec![
        TranscriptSegment {
            id: 0,
            start: 0.0,
            end: 2.0,
            text: "你好".into(),
            words: vec![],
        },
        TranscriptSegment {
            id: 1,
            start: 2.0,
            end: 4.0,
            text: "世界".into(),
            words: vec![],
        },
    ];
    assert_eq!(join_segment_texts(&zh_segs, "auto"), "你好世界");

    // 4. Verify exact prompt token IDs & 14964 CTC vocab against local checkpoint tokenizer.json
    let tok_path = PathBuf::from(REAL_MODEL_DIR).join("tokenizer.json");
    if tok_path.is_file() {
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path).expect("load tokenizer.json");
        let ids = build_prompt_tokens(&tokenizer, 13_764, "en", "verbatim").expect("prompt tokens");
        assert_eq!(ids, vec![13_764, 7, 4, 5, 221, 62]);

        let ids_auto_clean =
            build_prompt_tokens(&tokenizer, 13_764, "auto", "clean").expect("auto clean tokens");
        assert_eq!(ids_auto_clean, vec![13_764, 7, 4, 5, 222, 21]);

        let aligner = WordAligner::from_tokenizer(&tokenizer).expect("build CTC aligner");
        assert_eq!(
            aligner.ctc_vocab_len(),
            14_964,
            "CTC vocab + blank must equal 14965 matching word_timestamp_head.8"
        );
    }

    // 5. Pure-Rust Viterbi CTC spans + word-boundary DP
    // 6 frames, 4 classes (labels 0,1,2; blank=3), sequence [1, 2]
    let mut logits = vec![-10.0_f32; 6 * 4];
    logits[3] = 5.0; // frame 0: blank
    logits[4 + 1] = 5.0; // frame 1: label 1
    logits[8 + 1] = 5.0; // frame 2: label 1
    logits[12 + 3] = 5.0; // frame 3: blank
    logits[16 + 2] = 5.0; // frame 4: label 2
    logits[20 + 3] = 5.0; // frame 5: blank
    let spans = ctc_spans(&logits, 6, 4, &[1, 2], 3, 1).expect("ctc_spans");
    assert_eq!(spans, vec![(1, 3), (4, 5)]);

    let mut start_scores = vec![-5.0_f64; 50];
    let mut end_scores = vec![-5.0_f64; 50];
    start_scores[8] = 0.0;
    end_scores[20] = 0.0;
    start_scores[25] = 0.0;
    end_scores[40] = 0.0;
    let bounds = place_word_boundaries(
        &start_scores,
        &end_scores,
        &[(10.0, 18.0), (26.0, 38.0)],
        10.0,
        0.05,
        6,
    )
    .expect("place_word_boundaries");
    assert_eq!(bounds, vec![(8, 20), (25, 40)]);
}

#[test]
fn test_asr_factory_budget_admitted_on_16gb_mac() {
    let factory = AsrFactory::new();
    assert_eq!(factory.kind(), ModelKind::Asr);

    let entry = sample_model_entry(true);
    assert!(factory.supports(&entry));

    let hw_16g = HardwareProfile {
        chip_name: "Apple M2".to_string(),
        total_ram_bytes: 16 * GIB,
        metal_wired_limit_bytes: (11_500 * 1024 * 1024),
        has_metal4_nax: false,
    };

    let budget = factory
        .estimate_budget(&entry, &json!({}), &hw_16g)
        .expect("estimate_budget");
    let gib = budget.hard_ram_cap_bytes as f64 / (GIB as f64);
    assert!(
        (2.4..=3.2).contains(&gib),
        "expected ~2.8 GiB budget for cohere-transcribe-2.0-8bit, got {gib:.2} GiB"
    );

    let snap_16g = MemorySnapshot {
        total_ram_bytes: 16 * GIB,
        effective_available_bytes: 10 * GIB,
        metal_wired_limit_bytes: hw_16g.metal_wired_limit_bytes,
    };
    check_admission(&budget, &[], &snap_16g)
        .expect("cohere-transcribe-2.0-8bit must pass admission on 16 GiB Mac");
}

struct MockAsrBackend {
    supports_word_timestamps: bool,
    defaults: AsrServerDefaults,
}

#[async_trait]
impl AsrBackend for MockAsrBackend {
    async fn transcribe(
        &self,
        audio_bytes: Vec<u8>,
        hint_ext: Option<String>,
        opts: TranscribeOptions,
        base_state: Arc<WorkerServerState>,
    ) -> Result<TranscriptionOutput, AsrError> {
        let mono_16k = decode_and_resample_asr_audio(
            &audio_bytes,
            hint_ext.as_deref(),
            16_000,
            self.defaults.max_audio_samples,
        )?;
        let duration_secs = mono_16k.len() as f64 / 16_000.0;

        // Simulate layer trace increments without GPU
        for node in &base_state.trace.spec().nodes {
            base_state.trace.inc_node(node.id);
        }

        let words = if opts.word_timestamps {
            vec![
                WordTimestamp {
                    word: "hello".to_string(),
                    start: 0.1,
                    end: 0.45,
                },
                WordTimestamp {
                    word: "world".to_string(),
                    start: 0.5,
                    end: 0.9,
                },
            ]
        } else {
            vec![]
        };

        Ok(TranscriptionOutput {
            text: "hello world".to_string(),
            language: opts.language,
            transcript_mode: opts.transcript_mode,
            duration_secs,
            elapsed_secs: 0.05,
            rtf: 0.05 / duration_secs.max(0.001),
            audio_speedup: duration_secs / 0.05,
            prompt_tokens: 6,
            generation_tokens: 2,
            segments: vec![TranscriptSegment {
                id: 0,
                start: 0.0,
                end: duration_secs,
                text: "hello world".to_string(),
                words: words.clone(),
            }],
            words,
        })
    }

    fn supports_word_timestamps(&self) -> bool {
        self.supports_word_timestamps
    }

    fn defaults(&self) -> &AsrServerDefaults {
        &self.defaults
    }
}

fn build_multipart_body(boundary: &str, file: Option<(&str, &[u8])>, fields: &[(&str, &str)]) -> Vec<u8> {
    let mut body = Vec::new();
    if let Some((filename, bytes)) = file {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: audio/wav\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(bytes);
        body.extend_from_slice(b"\r\n");
    }
    for (k, v) in fields {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    body
}

#[tokio::test]
async fn test_http_audio_transcriptions_router_and_validation() {
    let cfg = CohereAsrConfig::default();
    let (graph_spec, _) = build_asr_graph_spec("cohere-transcribe-2-0-8bit", &cfg);
    let trace = Arc::new(TraceRegistry::new(graph_spec));
    let entry = sample_model_entry(true);
    let base_state = Arc::new(WorkerServerState::new(entry, trace));
    let backend: Arc<dyn AsrBackend> = Arc::new(MockAsrBackend {
        supports_word_timestamps: true,
        defaults: AsrServerDefaults::default(),
    });
    let app = build_asr_router(backend, Arc::clone(&base_state));

    // Generate valid 1-second 16 kHz mono WAV in memory
    let wav = encode_wav_pcm16(&vec![0.0_f32; 16_000], 16_000);
    let boundary = "rumlxboundary123";

    // 1. Check /health and /api/graph from merged rumlx_server::build_base_router
    let health_resp = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(health_resp.status(), StatusCode::OK);

    let graph_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/graph")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(graph_resp.status(), StatusCode::OK);
    let graph_json: Value =
        serde_json::from_slice(&graph_resp.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    let enc_nodes = graph_json["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|n| n["layer_type"] == "conformer_encoder")
        .count();
    let dec_nodes = graph_json["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|n| n["layer_type"] == "transformer_decoder")
        .count();
    assert_eq!(enc_nodes, 48);
    assert_eq!(dec_nodes, 8);

    // 2. POST /v1/audio/transcriptions (verbose_json + verbatim + word timestamps)
    let payload = build_multipart_body(
        boundary,
        Some(("sample.wav", &wav)),
        &[
            ("language", "en"),
            ("transcript_mode", "verbatim"),
            ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "word"),
        ],
    );
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["text"], "hello world");
    assert_eq!(body["language"], "en");
    assert_eq!(body["transcript_mode"], "verbatim");
    assert_eq!(body["words"].as_array().unwrap().len(), 2);
    assert_eq!(body["segments"].as_array().unwrap().len(), 1);

    // 3. POST /v1/audio/transcriptions with response_format=srt
    let srt_payload = build_multipart_body(
        boundary,
        Some(("sample.wav", &wav)),
        &[("response_format", "srt")],
    );
    let srt_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(srt_payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(srt_resp.status(), StatusCode::OK);
    let srt_text = String::from_utf8(
        srt_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(srt_text.contains("00:00:00,000 --> 00:00:01,000"));
    assert!(srt_text.contains("hello world"));

    // 4. Verify /api/stats updated with RTF, audio_speedup, total_audio_secs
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
    let stats: Value =
        serde_json::from_slice(&stats_resp.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    assert_eq!(stats["requests_completed"], 2);
    assert!(stats["rtf"].as_f64().unwrap() > 0.0);
    assert!(stats["audio_speedup"].as_f64().unwrap() > 0.0);
    assert!((stats["total_audio_secs"].as_f64().unwrap() - 2.0).abs() < 1e-3);

    // 5. Validation error: invalid transcript_mode -> 400
    let bad_mode_payload = build_multipart_body(
        boundary,
        Some(("sample.wav", &wav)),
        &[("transcript_mode", "not_a_mode")],
    );
    let bad_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(bad_mode_payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_resp.status(), StatusCode::BAD_REQUEST);

    // 6. Validation error: missing file -> 400
    let missing_file_payload = build_multipart_body(boundary, None, &[("language", "en")]);
    let missing_resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(missing_file_payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_resp.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_asr_bounded_audio_decode_rejects_oversized_with_413() {
    // 1. Verify workspace-derived ceiling keeps decoded mono f32 well below 420 MiB workspace
    let workspace_max = max_mono_samples_for_workspace(ASR_RUNTIME_WORKSPACE_BYTES);
    assert_eq!(workspace_max, DEFAULT_MAX_AUDIO_MONO_SAMPLES);
    assert_eq!(workspace_max, 30 * 60 * 16_000);
    assert!(
        (workspace_max as u64) * 4 < ASR_RUNTIME_WORKSPACE_BYTES / 3,
        "decoded mono audio buffer ceiling must stay far below 420 MiB workspace"
    );

    // 2. Direct decode helper rejects oversized 16 kHz and 48 kHz WAVs during decode
    let wav_1s_16k = encode_wav_pcm16(&vec![0.1_f32; 16_000], 16_000);
    let wav_2s_16k = encode_wav_pcm16(&vec![0.1_f32; 32_000], 16_000);
    let wav_1s_48k = encode_wav_pcm16(&vec![0.1_f32; 48_000], 48_000);

    let ok_1s = decode_and_resample_asr_audio(&wav_1s_16k, Some("wav"), 16_000, 16_000)
        .expect("1s @ 16 kHz within 16_000-sample bound must succeed");
    assert_eq!(ok_1s.len(), 16_000);

    assert!(matches!(
        decode_and_resample_asr_audio(&wav_2s_16k, Some("wav"), 16_000, 16_000),
        Err(AsrError::AudioIo(AudioIoError::DurationLimitExceeded { .. }))
    ));
    assert!(matches!(
        decode_and_resample_asr_audio(&wav_1s_48k, Some("wav"), 16_000, 16_000),
        Err(AsrError::AudioIo(AudioIoError::DurationLimitExceeded { .. }))
    ));

    // 3. HTTP endpoint rejects oversized audio with 413 Payload Too Large
    let cfg = CohereAsrConfig::default();
    let (graph_spec, _) = build_asr_graph_spec("cohere-transcribe-2-0-8bit", &cfg);
    let trace = Arc::new(TraceRegistry::new(graph_spec));
    let base_state = Arc::new(WorkerServerState::new(sample_model_entry(false), trace));
    let defaults = AsrServerDefaults {
        max_audio_samples: 16_000,
        ..Default::default()
    };
    let backend: Arc<dyn AsrBackend> = Arc::new(MockAsrBackend {
        supports_word_timestamps: false,
        defaults,
    });
    let app = build_asr_router(backend, base_state);
    let boundary = "rumlxAsrLimit";

    let ok_body = build_multipart_body(boundary, Some(("ok.wav", &wav_1s_16k)), &[]);
    let ok_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(ok_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ok_resp.status(), StatusCode::OK);

    let big_body = build_multipart_body(boundary, Some(("too_long.wav", &wav_2s_16k)), &[]);
    let big_resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(big_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(big_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let err_json: Value =
        serde_json::from_slice(&big_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(err_json["error"]["type"], "audio_duration_exceeded");
}

struct GateAsrBackend {
    defaults: AsrServerDefaults,
    entered_tx: tokio::sync::mpsc::UnboundedSender<()>,
    release: Arc<tokio::sync::Notify>,
}

#[async_trait]
impl AsrBackend for GateAsrBackend {
    async fn transcribe(
        &self,
        _audio_bytes: Vec<u8>,
        _hint_ext: Option<String>,
        opts: TranscribeOptions,
        _base_state: Arc<WorkerServerState>,
    ) -> Result<TranscriptionOutput, AsrError> {
        let _ = self.entered_tx.send(());
        self.release.notified().await;
        Ok(TranscriptionOutput {
            text: "gated ok".to_string(),
            language: opts.language,
            transcript_mode: opts.transcript_mode,
            duration_secs: 0.5,
            elapsed_secs: 0.01,
            rtf: 0.02,
            audio_speedup: 50.0,
            prompt_tokens: 6,
            generation_tokens: 2,
            segments: vec![],
            words: vec![],
        })
    }

    fn supports_word_timestamps(&self) -> bool {
        false
    }

    fn defaults(&self) -> &AsrServerDefaults {
        &self.defaults
    }
}

#[tokio::test]
async fn test_asr_bounded_concurrency_returns_429_before_reading_body() {
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::{Notify, mpsc, watch};

    let cfg = CohereAsrConfig::default();
    let (graph_spec, _) = build_asr_graph_spec("cohere-transcribe-2-0-8bit", &cfg);
    let trace = Arc::new(TraceRegistry::new(graph_spec));
    let base_state = Arc::new(WorkerServerState::new(sample_model_entry(false), trace));
    let (entered_tx, mut entered_rx) = mpsc::unbounded_channel();
    let release = Arc::new(Notify::new());
    let defaults = AsrServerDefaults::default();
    assert_eq!(defaults.max_in_flight, 2);

    let backend: Arc<dyn AsrBackend> = Arc::new(GateAsrBackend {
        defaults,
        entered_tx,
        release: Arc::clone(&release),
    });
    let app = build_asr_router(backend, base_state);

    // Mount the same router (sharing the same Arc<Semaphore>) on an ephemeral TCP listener
    // so we can prove 429 triggers BEFORE reading a single byte of an incomplete 1 MiB body.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server_app = app.clone();
    let server_task = tokio::spawn(async move {
        let _ = rumlx_server::serve_worker_on_listener(listener, server_app, shutdown_rx).await;
    });

    let wav = encode_wav_pcm16(&vec![0.0_f32; 8_000], 16_000);
    let boundary = "rumlxAsr429";
    let make_req = || {
        let body = build_multipart_body(boundary, Some(("a.wav", &wav)), &[]);
        Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header(
                header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(body))
            .unwrap()
    };

    // Occupy both in-flight permits (1 running + 1 queued)
    let app1 = app.clone();
    let req1 = make_req();
    let h1 = tokio::spawn(async move { app1.oneshot(req1).await.unwrap() });
    let app2 = app.clone();
    let req2 = make_req();
    let h2 = tokio::spawn(async move { app2.oneshot(req2).await.unwrap() });

    tokio::time::timeout(Duration::from_secs(2), entered_rx.recv())
        .await
        .expect("req 1 entered")
        .unwrap();
    tokio::time::timeout(Duration::from_secs(2), entered_rx.recv())
        .await
        .expect("req 2 entered")
        .unwrap();

    // 3a. Raw TCP request declaring a 1 MiB body without sending ANY body bytes must
    //     immediately get HTTP 429 Too Many Requests before reading the multipart body!
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let raw_headers = format!(
        "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: 1048576\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(raw_headers.as_bytes()).await.unwrap();

    let mut resp_buf = vec![0u8; 4096];
    let n = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut resp_buf))
        .await
        .expect("429 response must arrive immediately without waiting for body bytes")
        .unwrap();
    let resp_str = String::from_utf8_lossy(&resp_buf[..n]);
    assert!(
        resp_str.starts_with("HTTP/1.1 429"),
        "expected HTTP/1.1 429 Too Many Requests, got: {resp_str}"
    );
    assert!(resp_str.contains("server_busy"), "unexpected 429 body: {resp_str}");

    // 3b. Direct oneshot request also returns 429 immediately while saturated
    let resp3 = app.clone().oneshot(make_req()).await.unwrap();
    assert_eq!(resp3.status(), StatusCode::TOO_MANY_REQUESTS);

    // Release in-flight tasks -> both finish 200 OK and release permits
    release.notify_waiters();
    assert_eq!(h1.await.unwrap().status(), StatusCode::OK);
    assert_eq!(h2.await.unwrap().status(), StatusCode::OK);

    // 4. Subsequent request succeeds once permits are released
    let app4 = app.clone();
    let req4 = make_req();
    let h4 = tokio::spawn(async move { app4.oneshot(req4).await.unwrap() });
    tokio::time::timeout(Duration::from_secs(2), entered_rx.recv())
        .await
        .expect("req 4 entered")
        .unwrap();
    release.notify_waiters();
    assert_eq!(h4.await.unwrap().status(), StatusCode::OK);

    let _ = shutdown_tx.send(true);
    let _ = server_task.await;
}

/// Real-model end-to-end integration test (run serially in Wave 4 Task 12 via `--ignored`).
///
/// Loads `/Volumes/DFBBDISK/ai/local/models/cohere-transcribe-2.0-8bit`, verifies BF16
/// convolutions + 8-bit affine linears load cleanly, transcribes `en_woman.wav`, and
/// asserts non-empty transcript text, RTF stats, and non-zero `/api/trace` counts on
/// all 48 Conformer encoder layers + all 8 Transformer decoder layers.
#[test]
#[ignore = "real 2.5 GiB 8-bit model weight test; run serially in Wave 4"]
fn test_cohere_8bit_real_weights_load_and_transcribe() {
    init_embedded_mlx_runtime(Some(4 * GIB), None).expect("embedded MLX runtime init");

    let model_dir = PathBuf::from(REAL_MODEL_DIR);
    assert!(
        model_dir.is_dir(),
        "real checkpoint dir missing: {}",
        model_dir.display()
    );

    // Verify mixed-precision tensor types directly via SafetensorsLoader
    let loader = SafetensorsLoader::open(&model_dir).expect("open safetensors");
    assert_eq!(
        loader
            .tensor_meta("model.encoder.subsampler.layers.0.weight")
            .unwrap()
            .dtype,
        Dtype::BFloat16
    );
    assert_eq!(
        loader
            .tensor_meta("model.encoder.layers.0.conv.depthwise_conv.weight")
            .unwrap()
            .dtype,
        Dtype::BFloat16
    );
    assert!(loader.is_quantized_prefix("model.decoder.layers.0.self_attn.k_proj"));
    assert!(loader.is_quantized_prefix("model.decoder.layers.0.encoder_attn.k_proj"));

    let model = CohereAsrModel::load(&model_dir, "cohere-transcribe-2-0-8bit")
        .expect("load real cohere-transcribe-2.0-8bit");
    assert_eq!(model.encoder.layers.len(), 48);
    assert_eq!(model.decoder.layers.len(), 8);
    assert_eq!(model.encoder.input_dtype(), Dtype::BFloat16);
    assert!(model.supports_word_timestamps());

    let trace = TraceRegistry::new(model.graph_spec.clone());
    let wav_bytes = std::fs::read(REAL_AUDIO_SAMPLE).expect("read en_woman.wav");
    let opts = TranscribeOptions {
        language: "en".to_string(),
        transcript_mode: "clean".to_string(),
        max_tokens: 512,
        word_timestamps: true,
    };

    let output = model
        .transcribe_bytes(&wav_bytes, Some("wav"), &opts, Some(&trace), None, None)
        .expect("real transcription must succeed");

    println!(
        "Cohere ASR transcript ({:.2}s audio in {:.2}s, RTF={:.3}, {:.1}x realtime): {}",
        output.duration_secs, output.elapsed_secs, output.rtf, output.audio_speedup, output.text
    );
    assert!(!output.text.trim().is_empty(), "transcript must be non-empty");
    assert!(output.duration_secs > 1.0);
    assert!(output.rtf > 0.0 && output.rtf.is_finite());
    assert!(output.audio_speedup > 0.0 && output.audio_speedup.is_finite());
    assert!(!output.words.is_empty(), "word timestamps must be populated");

    // Verify zero-overhead CPU trace counts on all 48 encoder + 8 decoder layers
    let snap = trace.snapshot();
    assert!(snap.node_counts[model.graph_nodes.mel_frontend] >= 1);
    assert!(snap.node_counts[model.graph_nodes.subsampler] >= 1);
    assert_eq!(model.graph_nodes.encoder_layers.len(), 48);
    for (i, &node_id) in model.graph_nodes.encoder_layers.iter().enumerate() {
        assert!(
            snap.node_counts[node_id] >= 1,
            "encoder layer {i} count must be >= 1"
        );
    }
    assert!(snap.node_counts[model.graph_nodes.encoder_proj] >= 1);
    assert_eq!(model.graph_nodes.decoder_layers.len(), 8);
    for (j, &node_id) in model.graph_nodes.decoder_layers.iter().enumerate() {
        assert!(
            snap.node_counts[node_id] >= 1,
            "decoder layer {j} count must be >= 1"
        );
    }
    assert!(snap.node_counts[model.graph_nodes.lm_head] >= 1);
    if let Some(ts_id) = model.graph_nodes.word_timestamp_head {
        assert!(snap.node_counts[ts_id] >= 1);
    }
    if let Some(bd_id) = model.graph_nodes.word_boundary_head {
        assert!(snap.node_counts[bd_id] >= 1);
    }

    // Ensure final eval works cleanly without leaks
    let dummy = MlxArray::from_f32(1.0);
    eval(&[&dummy]).expect("post-transcription MLX eval");
}
