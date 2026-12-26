//! Unit tests and real-weight integration test (`#[ignore]`) for `rumlx-asr`.

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use http_body_util::BodyExt;
use rumlx_asr::{
    ASR_RUNTIME_WORKSPACE_BYTES, AsrBackend, AsrError, AsrFactory, AsrServerDefaults,
    CohereAsrConfig, CohereAsrModel, CohereDecoder, ConformerConvolution, ConformerEncoder,
    ConformerSelfAttention, DEFAULT_DECODE_SYNC_INTERVAL, DEFAULT_ENERGY_WINDOW_SAMPLES,
    DEFAULT_MAX_AUDIO_MONO_SAMPLES, DEFAULT_TRANSCRIPT_MODE, DecoderAttention, DecoderConfig,
    EncoderConfig, GpuMelFrontend, ProcessorSettings, SwiGluFeedForward, TranscribeOptions,
    TranscriptSegment, TranscriptionOutput, WordAligner, WordTimestamp, WordTimestampHead,
    build_asr_graph_spec, build_asr_router, build_prompt_tokens, compute_effective_workspace,
    ctc_spans, decode_and_resample_asr_audio, estimate_cohere_asr_budget, format_prompt_string,
    greedy_decode_batch,
    greedy_decode_single, join_segment_texts, max_mono_samples_for_workspace,
    place_word_boundaries, plan_audio_chunks, resolve_decode_batch_size,
};
use rumlx_audio_io::{
    AudioIoError, CohereMelExtractor, MelConfig, compute_log_mel_spectrogram, encode_wav_pcm16,
};
use rumlx_core::{
    ArchitectureId, GIB, HardwareProfile, MemorySnapshot, ModelCapabilities, ModelEntry,
    ModelFactory, ModelKind, TraceRegistry, check_admission,
};
use rumlx_mlx::{
    Dtype, Linear, MaybeQuantizedLinear, MlxArray, QuantMode, RmsNorm, RmsNormConfig,
    SafetensorsLoader, eval, init_embedded_mlx_runtime, ops,
};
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
    // and applies load-time QKV (self) and KV (cross) projection fusion.
    for (idx, layer) in decoder.layers.iter().enumerate() {
        assert_eq!(layer.self_attn.num_heads, 8, "layer {idx} self Q heads");
        assert_eq!(layer.self_attn.num_kv_heads, 4, "layer {idx} self KV heads");
        assert_eq!(layer.self_attn.q_out_features(), 1024);
        assert_eq!(layer.self_attn.k_out_features(), 512);
        assert_eq!(layer.self_attn.v_out_features(), 512);
        assert!(layer.self_attn.is_fused(), "layer {idx} self QKV should be fused");
        assert!(layer.self_attn.rope_theta.is_some());

        assert_eq!(layer.encoder_attn.num_heads, 8, "layer {idx} cross Q heads");
        assert_eq!(layer.encoder_attn.num_kv_heads, 8, "layer {idx} cross KV heads");
        assert_eq!(layer.encoder_attn.q_out_features(), 1024);
        assert_eq!(layer.encoder_attn.k_out_features(), 1024);
        assert_eq!(layer.encoder_attn.v_out_features(), 1024);
        assert!(layer.encoder_attn.is_fused(), "layer {idx} cross KV should be fused");
        assert!(layer.encoder_attn.rope_theta.is_none());
        assert!(layer.mlp.is_fused(), "layer {idx} MLP gate+up should be fused");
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

    // 2. Direct decode helper allows 48 kHz audio up to full target duration (`max_raw_samples = max_mono_samples * 3`)
    //    while still rejecting oversized 16 kHz / 48 kHz streams and ultra-high-rate 96 kHz streams during decode.
    let wav_1s_16k = encode_wav_pcm16(&vec![0.1_f32; 16_000], 16_000);
    let wav_2s_16k = encode_wav_pcm16(&vec![0.1_f32; 32_000], 16_000);
    let wav_1s_48k = encode_wav_pcm16(&vec![0.1_f32; 48_000], 48_000);
    let wav_2s_48k = encode_wav_pcm16(&vec![0.1_f32; 96_000], 48_000);
    let wav_1s_96k = encode_wav_pcm16(&vec![0.1_f32; 96_000], 96_000);

    let ok_1s = decode_and_resample_asr_audio(&wav_1s_16k, Some("wav"), 16_000, 16_000)
        .expect("1s @ 16 kHz within 16_000-sample bound must succeed");
    assert_eq!(ok_1s.len(), 16_000);

    // P0 fix verification: 1s @ 48 kHz (48_000 raw samples -> 16_000 target samples) MUST succeed!
    let ok_1s_48k = decode_and_resample_asr_audio(&wav_1s_48k, Some("wav"), 16_000, 16_000)
        .expect("1s @ 48 kHz resampled to 16 kHz within 1s bound must succeed");
    assert!((ok_1s_48k.len() as isize - 16_000).abs() <= 16);

    assert!(matches!(
        decode_and_resample_asr_audio(&wav_2s_16k, Some("wav"), 16_000, 16_000),
        Err(AsrError::AudioIo(AudioIoError::DurationLimitExceeded { .. }))
    ));
    assert!(matches!(
        decode_and_resample_asr_audio(&wav_2s_48k, Some("wav"), 16_000, 16_000),
        Err(AsrError::AudioIo(AudioIoError::DurationLimitExceeded { .. }))
    ));
    assert!(matches!(
        decode_and_resample_asr_audio(&wav_1s_96k, Some("wav"), 16_000, 16_000),
        Err(AsrError::AudioIo(AudioIoError::DurationLimitExceeded { .. }))
    ));

    // Verify unified default transcript_mode matches `cohere_asr_v2.py` & `processor_config.json` ("verbatim").
    assert_eq!(DEFAULT_TRANSCRIPT_MODE, "verbatim");
    assert_eq!(TranscribeOptions::default().transcript_mode, "verbatim");
    assert_eq!(AsrServerDefaults::default().transcript_mode, "verbatim");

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

fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch: {} vs {}", a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn quantize_linear_8bit(lin: &Linear) -> MaybeQuantizedLinear {
    let w_bf16 = lin.weight.astype(Dtype::BFloat16).expect("bf16 weight");
    let b_bf16 = lin
        .bias
        .as_ref()
        .map(|b| b.astype(Dtype::BFloat16).expect("bf16 bias"));
    let dense_bf16 = Linear::from_weights(w_bf16, b_bf16);
    let q = dense_bf16
        .quantize(64, 8, QuantMode::Affine)
        .expect("8-bit gs=64 affine quantize");
    MaybeQuantizedLinear::Quantized(q)
}

#[test]
fn test_qkv_gate_up_fusion_and_bn_folding_numerical_parity() {
    init_embedded_mlx_runtime(None, None).expect("embedded MLX runtime init");

    // 1. ConformerSelfAttention QKV fusion (Dense F32 + 8-bit Affine gs=64 BF16)
    let enc_cfg = EncoderConfig {
        hidden_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 256,
        conv_kernel_size: 9,
        ..EncoderConfig::default()
    };
    let x_f32 = ops::random_normal(&[2, 17, 128], Dtype::Float32, 0.0, 0.25, None).expect("x_f32");
    let x_bf16 = x_f32.astype(Dtype::BFloat16).expect("x_bf16");

    let mut enc_attn_dense =
        ConformerSelfAttention::new_synthetic_unfused(&enc_cfg).expect("unfused dense enc attn");
    assert!(!enc_attn_dense.is_fused());
    let y_unfused_dense = enc_attn_dense
        .forward(&x_f32, None)
        .expect("unfused dense forward")
        .to_vec_f32()
        .expect("vec");
    assert!(enc_attn_dense.fuse().expect("fuse dense"));
    assert!(enc_attn_dense.is_fused());
    let y_fused_dense = enc_attn_dense
        .forward(&x_f32, None)
        .expect("fused dense forward")
        .to_vec_f32()
        .expect("vec");
    let diff_enc_dense = max_abs_diff_f32(&y_unfused_dense, &y_fused_dense);
    assert!(
        diff_enc_dense < 1e-4,
        "ConformerSelfAttention Dense QKV fusion diff {diff_enc_dense:.3e} >= 1e-4"
    );

    // 8-bit Quantized gs=64 ConformerSelfAttention QKV fusion
    let norm_cfg = RmsNormConfig::standard(enc_cfg.rms_norm_eps);
    let q_l = Linear::new(128, 128, false).unwrap();
    let k_l = Linear::new(128, 128, false).unwrap();
    let v_l = Linear::new(128, 128, false).unwrap();
    let o_l = Linear::new(128, 128, true).unwrap();
    let mut enc_attn_q8 = ConformerSelfAttention::from_separate(
        quantize_linear_8bit(&q_l),
        quantize_linear_8bit(&k_l),
        quantize_linear_8bit(&v_l),
        quantize_linear_8bit(&o_l),
        Some(RmsNorm::new(32, norm_cfg).unwrap()),
        Some(RmsNorm::new(32, norm_cfg).unwrap()),
        4,
        32,
        10_000.0,
    );
    let y_unfused_q8 = enc_attn_q8
        .forward(&x_bf16, None)
        .unwrap()
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    assert!(enc_attn_q8.fuse().unwrap());
    assert!(enc_attn_q8.is_fused());
    let y_fused_q8 = enc_attn_q8
        .forward(&x_bf16, None)
        .unwrap()
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let diff_enc_q8 = max_abs_diff_f32(&y_unfused_q8, &y_fused_q8);
    assert!(
        diff_enc_q8 < 1e-3,
        "ConformerSelfAttention 8-bit QKV fusion diff {diff_enc_q8:.3e} >= 1e-3"
    );

    // 2. SwiGluFeedForward Gate+Up fusion + fused_swiglu (Dense F32 & 8-bit Quantized gs=64 BF16)
    let g_l = Linear::new(128, 256, true).unwrap();
    let u_l = Linear::new(128, 256, true).unwrap();
    let d_l = Linear::new(256, 128, true).unwrap();
    // Reference unfused ops::silu(gate) * up
    let ref_swiglu = d_l
        .forward(&ops::silu(&g_l.forward(&x_f32).unwrap()).unwrap().mul(&u_l.forward(&x_f32).unwrap()).unwrap())
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let mut ff_dense = SwiGluFeedForward::from_separate(
        MaybeQuantizedLinear::Dense(g_l.clone()),
        MaybeQuantizedLinear::Dense(u_l.clone()),
        MaybeQuantizedLinear::Dense(d_l.clone()),
    );
    assert!(ff_dense.fuse().unwrap());
    assert!(ff_dense.is_fused());
    let y_ff_dense = ff_dense.forward(&x_f32).unwrap().to_vec_f32().unwrap();
    let diff_ff_dense = max_abs_diff_f32(&ref_swiglu, &y_ff_dense);
    assert!(
        diff_ff_dense < 1e-4,
        "SwiGluFeedForward Dense Gate+Up + fused_swiglu diff {diff_ff_dense:.3e} >= 1e-4"
    );

    let mut ff_q8 = SwiGluFeedForward::from_separate(
        quantize_linear_8bit(&g_l),
        quantize_linear_8bit(&u_l),
        quantize_linear_8bit(&d_l),
    );
    let y_ff_q8_unfused = ff_q8
        .forward(&x_bf16)
        .unwrap()
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    assert!(ff_q8.fuse().unwrap());
    assert!(ff_q8.is_fused());
    let y_ff_q8_fused = ff_q8
        .forward(&x_bf16)
        .unwrap()
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let diff_ff_q8 = max_abs_diff_f32(&y_ff_q8_unfused, &y_ff_q8_fused);
    assert!(
        diff_ff_q8 < 1e-3,
        "SwiGluFeedForward 8-bit Gate+Up fusion diff {diff_ff_q8:.3e} >= 1e-3"
    );

    // 3. DecoderAttention 8-bit QKV (8Q/4KV GQA Self) and KV (8Q/8KV MHA Cross) fusion
    let q_self = Linear::new(128, 128, false).unwrap();
    let k_self = Linear::new(128, 64, false).unwrap();
    let v_self = Linear::new(128, 64, false).unwrap();
    let o_self = Linear::new(128, 128, false).unwrap();
    let mut dec_self_q8 = DecoderAttention::from_separate(
        quantize_linear_8bit(&q_self),
        quantize_linear_8bit(&k_self),
        quantize_linear_8bit(&v_self),
        quantize_linear_8bit(&o_self),
        RmsNorm::new(32, norm_cfg).unwrap(),
        RmsNorm::new(32, norm_cfg).unwrap(),
        4,
        2,
        32,
        false,
        Some(10_000.0),
    );
    let mut cache_u = rumlx_mlx::KvCache::new();
    let y_dec_self_u = dec_self_q8
        .forward_self(&x_bf16, &mut cache_u, true)
        .unwrap()
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    assert!(dec_self_q8.fuse().unwrap());
    assert!(dec_self_q8.is_fused());
    let mut cache_f = rumlx_mlx::KvCache::new();
    let y_dec_self_f = dec_self_q8
        .forward_self(&x_bf16, &mut cache_f, true)
        .unwrap()
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let diff_dec_self = max_abs_diff_f32(&y_dec_self_u, &y_dec_self_f);
    assert!(
        diff_dec_self < 1e-3,
        "DecoderAttention Self 8-bit QKV fusion diff {diff_dec_self:.3e} >= 1e-3"
    );

    let q_cross = Linear::new(128, 128, false).unwrap();
    let k_cross = Linear::new(128, 128, false).unwrap();
    let v_cross = Linear::new(128, 128, false).unwrap();
    let o_cross = Linear::new(128, 128, false).unwrap();
    let mut dec_cross_q8 = DecoderAttention::from_separate(
        quantize_linear_8bit(&q_cross),
        quantize_linear_8bit(&k_cross),
        quantize_linear_8bit(&v_cross),
        quantize_linear_8bit(&o_cross),
        RmsNorm::new(32, norm_cfg).unwrap(),
        RmsNorm::new(32, norm_cfg).unwrap(),
        4,
        4,
        32,
        true,
        None,
    );
    let (ku, vu) = dec_cross_q8.precompute_cross_kv(&x_bf16).unwrap();
    let ku_v = ku.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    let vu_v = vu.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    assert!(dec_cross_q8.fuse().unwrap());
    assert!(dec_cross_q8.is_fused());
    let (kf, vf) = dec_cross_q8.precompute_cross_kv(&x_bf16).unwrap();
    let kf_v = kf.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    let vf_v = vf.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    assert!(max_abs_diff_f32(&ku_v, &kf_v) < 1e-3);
    assert!(max_abs_diff_f32(&vu_v, &vf_v) < 1e-3);

    // 4. ConformerConvolution BatchNorm1d folding into depthwise_conv (F32 & BF16) + k=1 matmul
    let bn_w = ops::random_uniform(
        &MlxArray::from_f32(0.5),
        &MlxArray::from_f32(2.0),
        &[128],
        Dtype::Float32,
        None,
    )
    .unwrap();
    let bn_b = ops::random_normal(&[128], Dtype::Float32, 0.0, 0.3, None).unwrap();
    let bn_rm = ops::random_normal(&[128], Dtype::Float32, 0.0, 0.2, None).unwrap();
    let bn_rv = ops::random_uniform(
        &MlxArray::from_f32(0.25),
        &MlxArray::from_f32(2.5),
        &[128],
        Dtype::Float32,
        None,
    )
    .unwrap();

    // Float32 exactness
    let mut conv_f32 = ConformerConvolution::new_synthetic_with_bn(
        &enc_cfg,
        Dtype::Float32,
        &bn_w,
        &bn_b,
        &bn_rm,
        &bn_rv,
    )
    .unwrap();
    assert!(!conv_f32.is_bn_folded());
    let y_bn_unfolded_f32 = conv_f32.forward(&x_f32, None).unwrap().to_vec_f32().unwrap();
    conv_f32.fold_batch_norm().unwrap();
    assert!(conv_f32.is_bn_folded());
    let y_bn_folded_f32 = conv_f32.forward(&x_f32, None).unwrap().to_vec_f32().unwrap();
    let diff_bn_f32 = max_abs_diff_f32(&y_bn_unfolded_f32, &y_bn_folded_f32);
    assert!(
        diff_bn_f32 < 1e-4,
        "ConformerConvolution F32 BN folding diff {diff_bn_f32:.3e} >= 1e-4"
    );

    // BFloat16 precision: realistic normalized activations (std=0.05 -> output ~0.1, 1 BF16 ULP ~7.8e-4)
    let x_bf16_norm = ops::random_normal(&[2, 17, 128], Dtype::Float32, 0.0, 0.05, None)
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let mut conv_bf16 = ConformerConvolution::new_synthetic_with_bn(
        &enc_cfg,
        Dtype::BFloat16,
        &bn_w,
        &bn_b,
        &bn_rm,
        &bn_rv,
    )
    .unwrap();
    let y_bn_unfolded_bf16 = conv_bf16
        .forward(&x_bf16_norm, None)
        .unwrap()
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    conv_bf16.fold_batch_norm().unwrap();
    assert!(conv_bf16.is_bn_folded());
    let y_bn_folded_bf16 = conv_bf16
        .forward(&x_bf16_norm, None)
        .unwrap()
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let diff_bn_bf16 = max_abs_diff_f32(&y_bn_unfolded_bf16, &y_bn_folded_bf16);
    let mean_bn_bf16: f64 = y_bn_unfolded_bf16
        .iter()
        .zip(y_bn_folded_bf16.iter())
        .map(|(a, b)| f64::from((a - b).abs()))
        .sum::<f64>()
        / (y_bn_unfolded_bf16.len() as f64);
    assert!(
        mean_bn_bf16 < 1e-3 && diff_bn_bf16 < 1.6e-2,
        "ConformerConvolution BF16 BN folding diff max={diff_bn_bf16:.3e}, mean={mean_bn_bf16:.3e}"
    );

    // 5. Verify ConformerEncoder chained fused_residual_rmsnorm + fused_qk_norm_rope_ex matches
    //    standalone layer-by-layer execution.
    let enc_f32 = ConformerEncoder::new_synthetic(&enc_cfg, Dtype::Float32).unwrap();
    let feats_enc = ops::random_normal(&[1, 32, 128], Dtype::Float32, 0.0, 0.2, None).unwrap();
    let chained_out = enc_f32.forward(&feats_enc, &[32], &[0, 1], None).unwrap();
    let (mut x_ref, _) = enc_f32.subsampler.forward(&feats_enc, &[32]).unwrap();
    for (i, layer) in enc_f32.layers.iter().enumerate() {
        x_ref = layer.forward(&x_ref, None, None).unwrap();
        let cap = chained_out.captured_states.get(&i).expect("captured state");
        let cap_diff = max_abs_diff_f32(&x_ref.to_vec_f32().unwrap(), &cap.to_vec_f32().unwrap());
        assert!(
            cap_diff < 5e-4,
            "ConformerEncoder layer {i} chained fused state diverged from standalone: {cap_diff:.3e}"
        );
    }
    let ref_hidden = enc_f32.out_norm.forward(&x_ref).unwrap();
    let enc_chain_diff = max_abs_diff_f32(
        &ref_hidden.to_vec_f32().unwrap(),
        &chained_out.hidden.to_vec_f32().unwrap(),
    );
    assert!(
        enc_chain_diff < 5e-4,
        "ConformerEncoder chained fused out_norm diverged from standalone: {enc_chain_diff:.3e}"
    );

    println!(
        "Fusion & BN-fold parity PASS: enc_qkv(F32={diff_enc_dense:.2e}, Q8={diff_enc_q8:.2e}), swiglu(F32={diff_ff_dense:.2e}, Q8={diff_ff_q8:.2e}), dec_self_q8={diff_dec_self:.2e}, bn_fold(F32={diff_bn_f32:.2e}, BF16_mean={mean_bn_bf16:.2e}, BF16_max={diff_bn_bf16:.2e}), enc_chain={enc_chain_diff:.2e}"
    );
}

#[test]
fn test_prefill_last_row_lm_head_and_async_16_step_decode_exact_parity() {
    init_embedded_mlx_runtime(None, None).expect("embedded MLX runtime init");

    let dec_cfg = DecoderConfig {
        vocab_size: 96,
        hidden_size: 128,
        num_hidden_layers: 4,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 32,
        intermediate_size: 256,
        encoder_hidden_size: 128,
        eos_token_id: 3,
        ..DecoderConfig::default()
    };
    let mut decoder = CohereDecoder::new_synthetic(&dec_cfg, true).expect("synthetic decoder");
    // Scale tied embedding weights to realistic trained-model logit spread (~[-3, +3]) so greedy
    // argmax margins stay well above Apple Silicon M5 NAX M>1 vs M=1 hardware rounding (~1e-3).
    if let rumlx_mlx::MaybeQuantizedEmbedding::Dense(ref mut emb) = decoder.embed_tokens {
        emb.weight = emb.weight.mul(&MlxArray::from_f32(15.0)).unwrap();
        emb.weight.eval().unwrap();
    }
    decoder.eval_weights().unwrap();
    let enc_key = ops::random_key(42).unwrap();
    let enc_hidden =
        ops::random_normal(&[1, 16, 128], Dtype::Float32, 0.0, 0.3, Some(&enc_key)).unwrap();
    let prompt_i32 = vec![10, 7, 4, 5, 22, 62];
    let prompt_arr = MlxArray::from_slice_i32(&prompt_i32, &[1, prompt_i32.len() as i32]).unwrap();

    // 1. Prefill last-row LM head (`forward_last_logits`) must match full `forward_logits[:, -1:, :]`
    //    AND populate identical KV cache state.
    let (mem_full, mut cache_full) = decoder
        .project_and_cache_cross_kv(&enc_hidden, None)
        .unwrap();
    let full_logits = decoder
        .forward_logits(&prompt_arr, Some(&mem_full), None, &mut cache_full, None)
        .unwrap();
    let full_last = full_logits
        .slice_axis(1, prompt_i32.len() as i32 - 1, prompt_i32.len() as i32)
        .unwrap()
        .to_vec_f32()
        .unwrap();

    let (mem_opt, mut cache_opt) = decoder
        .project_and_cache_cross_kv(&enc_hidden, None)
        .unwrap();
    let opt_last_arr = decoder
        .forward_last_logits(&prompt_arr, Some(&mem_opt), None, &mut cache_opt, None)
        .unwrap();
    assert_eq!(opt_last_arr.shape(), vec![1, 1, 96]);
    let opt_last = opt_last_arr.to_vec_f32().unwrap();
    // Verify identical self_kv cache state across all layers and exact prefill argmax match
    // (small ~5e-4 float diff between M=6 NAX GEMM and M=1 FP32 GEMV on Apple M5 Max is expected).
    for layer_idx in 0..decoder.layers.len() {
        let (sk_f, sv_f) = cache_full.layers[layer_idx].self_kv.fetch().unwrap().unwrap();
        let (sk_o, sv_o) = cache_opt.layers[layer_idx].self_kv.fetch().unwrap().unwrap();
        assert!(
            max_abs_diff_f32(&sk_f.to_vec_f32().unwrap(), &sk_o.to_vec_f32().unwrap()) < 1e-6,
            "layer {layer_idx} self_kv K diverged"
        );
        assert!(
            max_abs_diff_f32(&sv_f.to_vec_f32().unwrap(), &sv_o.to_vec_f32().unwrap()) < 1e-6,
            "layer {layer_idx} self_kv V diverged"
        );
    }
    let diff_last = max_abs_diff_f32(&full_last, &opt_last);
    let max_logit_mag = full_last.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
    assert!(
        diff_last / max_logit_mag < 3e-3,
        "forward_last_logits relative diff diverged from forward_logits[:, -1:, :]: abs={diff_last:.3e}, rel={:.3e}",
        diff_last / max_logit_mag
    );
    let argmax_full = full_last
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let argmax_opt = opt_last
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(
        argmax_full, argmax_opt,
        "forward_last_logits argmax must match forward_logits[:, -1:, :]"
    );
    assert_eq!(cache_full.self_offset(), cache_opt.self_offset());

    // Subsequent step after prefill must also match identically
    let next_tok = MlxArray::from_slice_i32(&[12], &[1, 1]).unwrap();
    let step_full = decoder
        .forward_logits(&next_tok, None, None, &mut cache_full, None)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let step_opt = decoder
        .forward_last_logits(&next_tok, None, None, &mut cache_opt, None)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    assert!(max_abs_diff_f32(&step_full, &step_opt) < 1e-5);

    // 2. Async 16-step greedy decode vs synchronous token-by-token decode:
    //    test budget=1, budget=40 (crossing multiple 16-step windows), early EOS, and mid-stream EOS!
    let (mem_base, _) = decoder
        .project_and_cache_cross_kv(&enc_hidden, None)
        .unwrap();
    mem_base.eval().unwrap();

    // First discover the deterministic 40-token trajectory without EOS (eos=9999 out of vocab)
    let mut c_ref_no_eos = decoder.make_cache();
    for (l, lc) in decoder.layers.iter().zip(c_ref_no_eos.layers.iter_mut()) {
        lc.cross_kv = Some(l.encoder_attn.precompute_cross_kv(&mem_base).unwrap());
    }
    let traj = greedy_decode_single(
        &decoder,
        &mem_base,
        None,
        &mut c_ref_no_eos,
        &prompt_i32,
        9999,
        40,
        1,
        None,
        None,
    )
    .unwrap();
    assert_eq!(traj.len(), 40);

    // Test cases:
    // - eos = 9999 (no EOS -> runs full budget 40)
    // - eos = traj[4] (early EOS inside first 16-step window!)
    // - eos = traj[21] (mid-stream EOS crossing the step-16 sync boundary!)
    // - eos = traj[0] (immediate EOS at prefill!)
    let test_eos_cases = [
        (9999u32, 40usize),
        (traj[0], 40usize),
        (traj[4], 40usize),
        (traj[21], 40usize),
        (9999u32, 1usize),
    ];

    for (eos_id, budget) in test_eos_cases {
        let mut cache_sync = decoder.make_cache();
        let mut cache_async = decoder.make_cache();
        for i in 0..decoder.layers.len() {
            let kv = decoder.layers[i]
                .encoder_attn
                .precompute_cross_kv(&mem_base)
                .unwrap();
            cache_sync.layers[i].cross_kv = Some((kv.0.clone(), kv.1.clone()));
            cache_async.layers[i].cross_kv = Some(kv);
        }

        let seq_sync = greedy_decode_single(
            &decoder,
            &mem_base,
            None,
            &mut cache_sync,
            &prompt_i32,
            eos_id,
            budget,
            1,
            None,
            None,
        )
        .unwrap();
        let seq_async = greedy_decode_single(
            &decoder,
            &mem_base,
            None,
            &mut cache_async,
            &prompt_i32,
            eos_id,
            budget,
            DEFAULT_DECODE_SYNC_INTERVAL,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            seq_sync, seq_async,
            "async 16-step decode diverged from token-by-token sync decode (eos={eos_id}, budget={budget})"
        );
    }
    println!(
        "Prefill last-row LM head (diff={diff_last:.2e}) & async 16-step decode 100% parity PASS"
    );
}

#[test]
fn test_multi_chunk_batched_decode_exact_parity_with_serial() {
    init_embedded_mlx_runtime(None, None).expect("embedded MLX runtime init");

    // Verify workspace-aware batch sizing
    assert_eq!(resolve_decode_batch_size(1, false, ASR_RUNTIME_WORKSPACE_BYTES), 1);
    assert_eq!(resolve_decode_batch_size(12, false, ASR_RUNTIME_WORKSPACE_BYTES), 8);
    assert_eq!(resolve_decode_batch_size(12, true, ASR_RUNTIME_WORKSPACE_BYTES), 4);
    assert_eq!(resolve_decode_batch_size(3, false, ASR_RUNTIME_WORKSPACE_BYTES), 3);

    // 1. Variable-length 4-chunk batched decode (`BatchKvCache`, right-padded memory + mask,
    //    `sync_interval = 16`, heterogeneous EOS lengths) vs 4 independent serial B=1 decodes.
    let dec_cfg = DecoderConfig {
        vocab_size: 80,
        hidden_size: 128,
        num_hidden_layers: 3,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 32,
        intermediate_size: 256,
        encoder_hidden_size: 128,
        eos_token_id: 3,
        ..DecoderConfig::default()
    };
    let mut decoder = CohereDecoder::new_synthetic(&dec_cfg, true).expect("synthetic decoder");
    // Give synthetic embeddings realistic trained-model token selectivity (dominant subset of
    // tokens with clear cosine separation) so greedy argmax margins exceed Apple Silicon M5 NAX
    // batched GEMM vs B=1 GEMV hardware rounding (~1e-3), preventing random-weight near-ties.
    if let rumlx_mlx::MaybeQuantizedEmbedding::Dense(ref mut emb) = decoder.embed_tokens {
        let mut scale_vec = vec![1.0_f32; dec_cfg.vocab_size];
        for (i, s) in scale_vec.iter_mut().enumerate() {
            if i % 7 == 0 {
                *s = 12.0 + (i % 5) as f32;
            }
        }
        let s_arr = MlxArray::from_slice_f32(&scale_vec, &[dec_cfg.vocab_size as i32, 1]).unwrap();
        emb.weight = emb.weight.mul(&s_arr).unwrap();
        emb.weight.eval().unwrap();
    }
    decoder.eval_weights().unwrap();
    let prompt_i32 = vec![10, 7, 4, 5, 22, 62];
    let lengths = [20i32, 14, 10, 16];
    let max_t = *lengths.iter().max().unwrap();

    // Generate 4 distinct variable-length encoder hidden states with strong contrast so
    // each chunk produces a distinct deterministic trajectory.
    let mut single_memories = Vec::with_capacity(lengths.len());
    let mut padded_memories = Vec::with_capacity(lengths.len());
    let zero_f32 = MlxArray::from_f32(0.0);

    for (idx, &len) in lengths.iter().enumerate() {
        let key = ops::random_key((idx as u64) + 100).unwrap();
        let h = ops::random_normal(
            &[1, len, 128],
            Dtype::Float32,
            (idx as f32 - 1.5) * 0.4,
            0.6,
            Some(&key),
        )
        .unwrap();
        let mem = decoder.proj.forward(&h).unwrap();
        mem.eval().unwrap();
        let pad_right = max_t - len;
        let mem_padded = if pad_right > 0 {
            ops::pad(&mem, &[1], &[0], &[pad_right], &zero_f32, "constant").unwrap()
        } else {
            mem.clone()
        };
        single_memories.push(mem);
        padded_memories.push(mem_padded);
    }

    // Run serial B=1 baseline (sync_interval=1) for each chunk without EOS first to find an
    // EOS token that terminates SOME chunks early while others continue!
    let mut probe_seqs = Vec::new();
    for mem in &single_memories {
        let mut cache = decoder.make_cache();
        for (l, lc) in decoder.layers.iter().zip(cache.layers.iter_mut()) {
            lc.cross_kv = Some(l.encoder_attn.precompute_cross_kv(mem).unwrap());
        }
        probe_seqs.push(
            greedy_decode_single(
                &decoder,
                mem,
                None,
                &mut cache,
                &prompt_i32,
                9999,
                36,
                1,
                None,
                None,
            )
            .unwrap(),
        );
    }

    // Pick a token that appears at step 6 of chunk 0 as our EOS so chunk 0 stops early while
    // other chunks run longer (testing per-chunk independent EOS masking + truncation!).
    let chosen_eos = probe_seqs[0][6];
    let mut serial_seqs = Vec::with_capacity(lengths.len());
    for mem in &single_memories {
        let mut cache = decoder.make_cache();
        for (l, lc) in decoder.layers.iter().zip(cache.layers.iter_mut()) {
            lc.cross_kv = Some(l.encoder_attn.precompute_cross_kv(mem).unwrap());
        }
        serial_seqs.push(
            greedy_decode_single(
                &decoder,
                mem,
                None,
                &mut cache,
                &prompt_i32,
                chosen_eos,
                36,
                1,
                None,
                None,
            )
            .unwrap(),
        );
    }

    // Build batched right-padded memory + [B, 1, 1, max_t] boolean cross-attention mask
    let pad_refs: Vec<&MlxArray> = padded_memories.iter().collect();
    let batch_memory = ops::concatenate(&pad_refs, 0).unwrap();
    let arange = MlxArray::arange(0.0, max_t as f64, 1.0, Dtype::Int32)
        .unwrap()
        .reshape(&[1, max_t])
        .unwrap();
    let lens_arr = MlxArray::from_slice_i32(&lengths, &[lengths.len() as i32, 1]).unwrap();
    let batch_mask = ops::less(&arange, &lens_arr)
        .unwrap()
        .reshape(&[lengths.len() as i32, 1, 1, max_t])
        .unwrap();
    let mut batch_cache = decoder
        .cache_cross_kv_from_memory_batch(&batch_memory)
        .unwrap();
    {
        let mut to_eval: Vec<&MlxArray> = vec![&batch_memory];
        batch_cache.collect_cross_kv_eval_arrays(&mut to_eval);
        eval(&to_eval).unwrap();
    }

    let batched_seqs = greedy_decode_batch(
        &decoder,
        &batch_memory,
        Some(&batch_mask),
        &mut batch_cache,
        &prompt_i32,
        chosen_eos,
        36,
        DEFAULT_DECODE_SYNC_INTERVAL,
        None,
        None,
    )
    .unwrap();

    assert_eq!(batched_seqs.len(), serial_seqs.len());
    for (idx, (ser, bat)) in serial_seqs.iter().zip(batched_seqs.iter()).enumerate() {
        assert_eq!(
            ser, bat,
            "chunk {idx} (len={}) batched decode diverged from serial B=1 decode",
            lengths[idx]
        );
    }

    // 2. End-to-end synthetic CohereAsrModel multi-chunk transcription (3 chunks exercising
    //    plan_audio_chunks + length sorting + GpuMelFrontend + background CPU CohereMelExtractor +
    //    BatchKvCache batched decode + safe_clear_cache + chronological segment ordering).
    let tok_path = PathBuf::from(REAL_MODEL_DIR).join("tokenizer.json");
    if tok_path.is_file() {
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path).unwrap();
        let vocab_size = tokenizer.get_vocab_size(true);
        let enc_cfg = EncoderConfig {
            hidden_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            intermediate_size: 128,
            conv_kernel_size: 5,
            subsampling_factor: 8,
            subsampling_conv_channels: 8,
            subsampling_conv_kernel_size: 3,
            subsampling_conv_stride: 2,
            num_mel_bins: 128,
            ..EncoderConfig::default()
        };
        let full_dec_cfg = DecoderConfig {
            vocab_size,
            hidden_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            intermediate_size: 128,
            encoder_hidden_size: 64,
            ..DecoderConfig::default()
        };
        let asr_cfg = CohereAsrConfig {
            vocab_size,
            encoder_config: enc_cfg.clone(),
            decoder_config: full_dec_cfg.clone(),
            alignment_head_config: None,
            ..CohereAsrConfig::default()
        };
        let processor = ProcessorSettings {
            max_audio_clip_secs: 2,
            overlap_chunk_secs: 1,
            dither: 0.0, // deterministic parity between GPU & CPU Mel
            ..ProcessorSettings::default()
        };
        let encoder = ConformerEncoder::new_synthetic(&enc_cfg, Dtype::Float32).unwrap();
        let mut small_dec = CohereDecoder::new_synthetic(&full_dec_cfg, true).unwrap();
        // Realistic trained-model selectivity across 16,384 vocab in tiny 64D synthetic space
        // (avoids 16,384 random Gaussian unit vectors colliding within 1e-3 in 64D).
        if let rumlx_mlx::MaybeQuantizedEmbedding::Dense(ref mut emb) = small_dec.embed_tokens {
            let mut scale_vec = vec![0.25_f32; vocab_size];
            for (rank, tok_id) in (300..312).enumerate() {
                if tok_id < vocab_size {
                    scale_vec[tok_id] = 10.0 + (rank as f32) * 1.5;
                }
            }
            let s_arr = MlxArray::from_slice_f32(&scale_vec, &[vocab_size as i32, 1]).unwrap();
            emb.weight = emb.weight.mul(&s_arr).unwrap();
            emb.weight.eval().unwrap();
        }
        small_dec.eval_weights().unwrap();
        let model = CohereAsrModel::from_parts(
            "synthetic-e2e-batch",
            asr_cfg,
            processor.clone(),
            encoder,
            small_dec,
            None,
            tokenizer,
            None,
        )
        .unwrap();
        assert_eq!(model.runtime_workspace_bytes, ASR_RUNTIME_WORKSPACE_BYTES);
        let narrowed = model.with_runtime_workspace_bytes(192 * 1024 * 1024);
        assert_eq!(narrowed.runtime_workspace_bytes, 192 * 1024 * 1024);
        assert_eq!(
            resolve_decode_batch_size(8, false, narrowed.runtime_workspace_bytes),
            2
        );
        let model = narrowed.with_runtime_workspace_bytes(ASR_RUNTIME_WORKSPACE_BYTES);

        // 5 seconds @ 16 kHz -> splits into 3 chunks under `max_audio_clip_secs=2`
        let sr = 16_000usize;
        let waveform: Vec<f32> = (0..5 * sr)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 300.0 * (i as f32) / (sr as f32)).sin())
            .collect();
        let planned = plan_audio_chunks(&waveform, sr as u32, 2, 1, DEFAULT_ENERGY_WINDOW_SAMPLES);
        assert!(planned.len() >= 3, "expected >=3 chunks, got {}", planned.len());

        let opts = TranscribeOptions {
            language: "en".to_string(),
            transcript_mode: "verbatim".to_string(),
            max_tokens: 12,
            word_timestamps: false,
        };
        let trace = TraceRegistry::new(model.graph_spec.clone());
        let batched_out = model
            .transcribe_mono_16k(&waveform, &opts, Some(&trace), None, None)
            .unwrap();
        assert_eq!(batched_out.segments.len(), planned.len());

        // Transcribe each chunk independently via single-chunk path and assert 100% parity!
        for (i, &(s, e)) in planned.iter().enumerate() {
            let single_out = model
                .transcribe_mono_16k(&waveform[s..e], &opts, None, None, None)
                .unwrap();
            assert_eq!(batched_out.segments[i].id, i);
            assert_eq!(
                batched_out.segments[i].text, single_out.segments[0].text,
                "end-to-end chunk {i} text mismatch between multi-chunk batch and single-chunk"
            );
            assert!((batched_out.segments[i].start - (s as f64 / sr as f64)).abs() < 1e-6);
            assert!((batched_out.segments[i].end - (e as f64 / sr as f64)).abs() < 1e-6);
        }
        let snap = trace.snapshot();
        assert_eq!(snap.node_counts[model.graph_nodes.mel_frontend], planned.len() as u64);
        assert_eq!(snap.node_counts[model.graph_nodes.subsampler], planned.len() as u64);
    }

    println!(
        "Multi-chunk Batched Decode (B=4, variable lengths={lengths:?}, eos={chosen_eos}) 100% parity PASS"
    );
}

#[test]
fn test_l8_ctc_sparse_projection_150x_exact_parity_and_o_t_spans() {
    init_embedded_mlx_runtime(None, None).expect("embedded MLX runtime init");

    // 1. Full Cohere v2 L8 CTC head dimensions: 14,965 classes × 1,280 hidden
    let full_vocab = 14_965usize;
    let hidden_size = 1280usize;
    let t_enc = 48usize;
    let head = WordTimestampHead::new_synthetic(8, full_vocab, hidden_size, true)
        .expect("synthetic 14965x1280 WordTimestampHead");
    let enc_l8 = ops::random_normal(
        &[1, t_enc as i32, hidden_size as i32],
        Dtype::BFloat16,
        0.0,
        0.4,
        None,
    )
    .unwrap();

    // Select 64 unique labels + blank (14,964) -> >200x compute & transfer reduction!
    let mut unique_indices: Vec<i32> = (0..64).map(|i| (i * 227) % (full_vocab as i32 - 1)).collect();
    unique_indices.push((full_vocab - 1) as i32); // blank

    let full_logits_arr = head.forward(&enc_l8).unwrap();
    let sparse_logits_arr = head.forward_subset(&enc_l8, &unique_indices).unwrap();
    eval(&[&full_logits_arr, &sparse_logits_arr]).unwrap();

    assert_eq!(full_logits_arr.shape(), vec![1, t_enc as i32, full_vocab as i32]);
    assert_eq!(
        sparse_logits_arr.shape(),
        vec![1, t_enc as i32, unique_indices.len() as i32]
    );

    let full_vec = full_logits_arr.to_vec_f32().unwrap();
    let sparse_vec = sparse_logits_arr.to_vec_f32().unwrap();
    let k = unique_indices.len();

    // Verify 100% logit AND log-prob parity for every active class at every frame!
    let mut max_logit_diff = 0.0_f32;
    let mut max_logprob_diff = 0.0_f32;
    for t in 0..t_enc {
        let full_row = &full_vec[t * full_vocab..(t + 1) * full_vocab];
        let sparse_row = &sparse_vec[t * k..(t + 1) * k];
        let full_blank = full_row[full_vocab - 1];
        let sparse_blank = sparse_row[k - 1];
        for (j, &orig_idx) in unique_indices.iter().enumerate() {
            let f_val = full_row[orig_idx as usize];
            let s_val = sparse_row[j];
            max_logit_diff = max_logit_diff.max((f_val - s_val).abs());
            // Since Viterbi depends on `log_p(c) - log_p(blank) = logit(c) - logit(blank)`:
            max_logprob_diff =
                max_logprob_diff.max(((f_val - full_blank) - (s_val - sparse_blank)).abs());
        }
    }
    assert!(
        max_logit_diff < 1e-4,
        "L8 CTC sparse vs full logit diff {max_logit_diff:.3e} >= 1e-4"
    );
    assert!(
        max_logprob_diff < 1e-4,
        "L8 CTC sparse vs full log-prob diff {max_logprob_diff:.3e} >= 1e-4"
    );

    // 2. End-to-end WordAligner full 14,965-class vs sparse subset word timestamps 100% parity!
    let tok_path = PathBuf::from(REAL_MODEL_DIR).join("tokenizer.json");
    if tok_path.is_file() {
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path).unwrap();
        let aligner = WordAligner::from_tokenizer(&tokenizer).unwrap();
        assert_eq!(aligner.ctc_vocab_len() + 1, full_vocab);

        let text = "Hello world, testing sparse CTC word timestamp alignment!";
        let plan = aligner
            .prepare_plan(&tokenizer, text, "en")
            .unwrap()
            .expect("non-empty alignment plan");
        assert!(
            plan.compact_num_classes() < 64,
            "expected compact unique labels << 14965, got {}",
            plan.compact_num_classes()
        );

        let sparse_for_text = head
            .forward_subset(&enc_l8, &plan.unique_class_indices)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let mel_len = t_enc * 8;
        let bd_logits: Vec<f32> = (0..mel_len * 2)
            .map(|i| ((i as f32) * 0.13).sin() * 2.0)
            .collect();
        let settings = ProcessorSettings::default();

        let words_full = aligner
            .align(
                &tokenizer,
                text,
                "en",
                &full_vec,
                full_vocab,
                &bd_logits,
                mel_len,
                1.25,
                &settings,
            )
            .unwrap();
        let words_sparse = aligner
            .align_with_plan(&plan, &sparse_for_text, &bd_logits, mel_len, 1.25, &settings)
            .unwrap();
        assert!(!words_full.is_empty());
        assert_eq!(
            words_full, words_sparse,
            "sparse L8 CTC alignment must produce 100% identical WordTimestamps as full 14,965-class alignment"
        );
    }

    // 3. Single-pass O(T) ctc_spans verification (split=1 and split=2 with adjacent duplicate labels)
    let mut dup_logits = vec![-10.0_f32; 4 * 5];
    // 4 frames, split=2 -> 8 sub-steps, labels [2, 2, 1], blank=4
    dup_logits[2] = 5.0; // frame 0: label 2
    dup_logits[5 + 4] = 5.0; // frame 1: blank (separates duplicate 2, 2)
    dup_logits[10 + 2] = 5.0; // frame 2: label 2
    dup_logits[15 + 1] = 5.0; // frame 3: label 1
    let spans_split2 = ctc_spans(&dup_logits, 4, 5, &[2, 2, 1], 4, 2).expect("split=2 spans");
    assert_eq!(spans_split2.len(), 3);
    assert!(spans_split2[0].1 <= spans_split2[1].0);
    assert!(spans_split2[1].1 <= spans_split2[2].0);

    // Verify full-vocab vs sparse-vocab ctc_spans on 438-frame sequence directly
    let mut big_full = vec![-5.0_f32; 438 * 256];
    let seq_labels = [11usize, 47, 47, 193, 5, 200];
    let big_blank = 255usize;
    for t in 0..438 {
        big_full[t * 256 + big_blank] = 1.0;
    }
    for (idx, &lbl) in seq_labels.iter().enumerate() {
        let f = 20 + idx * 50;
        big_full[f * 256 + lbl] = 6.0;
        big_full[(f + 1) * 256 + lbl] = 6.0;
    }
    let full_spans = ctc_spans(&big_full, 438, 256, &seq_labels, big_blank, 1).unwrap();
    // Gather compact [11, 47, 193, 5, 200, 255]
    let compact_map = [11usize, 47, 193, 5, 200, 255];
    let compact_seq = [0usize, 1, 1, 2, 3, 4];
    let mut big_sparse = Vec::with_capacity(438 * compact_map.len());
    for t in 0..438 {
        for &c in &compact_map {
            big_sparse.push(big_full[t * 256 + c]);
        }
    }
    let sparse_spans = ctc_spans(&big_sparse, 438, compact_map.len(), &compact_seq, 5, 1).unwrap();
    assert_eq!(full_spans, sparse_spans);

    println!(
        "L8 CTC 150x sparse projection (14965 -> {k} classes, logit_diff={max_logit_diff:.2e}, logprob_diff={max_logprob_diff:.2e}) & O(T) spans PASS"
    );
}

#[test]
fn test_gpu_mel_frontend_parity_with_cpu_and_35s_perf() {
    init_embedded_mlx_runtime(None, None).expect("embedded MLX runtime init");

    // Deterministic dither=0 comparison against CPU `compute_log_mel_spectrogram` & `CohereMelExtractor`
    let cfg_nodither = MelConfig {
        dither: 0.0,
        ..MelConfig::cohere_asr_v2()
    };
    let gpu_mel = GpuMelFrontend::new(cfg_nodither.clone()).expect("GpuMelFrontend");
    let cpu_extractor = CohereMelExtractor::new(cfg_nodither.clone());

    // 1. Amplitude-modulated broadband speech-like waveform (5s @ 16 kHz, 3 Hz syllabic envelope)
    let sr = 16_000usize;
    let n = 5 * sr;
    let mut state: u64 = 0x1234_5678_9ABC_DEF0;
    let speech_like: Vec<f32> = (0..n)
        .map(|i| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let noise = (((state >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.15;
            let t = (i as f32) / (sr as f32);
            let env = 0.55 + 0.45 * (2.0 * std::f32::consts::PI * 3.0 * t).sin();
            let f1 = 220.0 * (2.0 * std::f32::consts::PI * t);
            let f2 = 880.0 * (2.0 * std::f32::consts::PI * t);
            let f3 = 2400.0 * (2.0 * std::f32::consts::PI * t);
            env * (0.25 * f1.sin() + 0.15 * f2.sin() + 0.08 * f3.sin() + noise)
        })
        .collect();

    let (cpu_vec, cpu_frames, cpu_mels) = compute_log_mel_spectrogram(&speech_like, &cfg_nodither);
    let (ext_vec, ext_frames, ext_mels) = cpu_extractor.extract(&speech_like);
    let (gpu_vec, gpu_frames, gpu_mels) = gpu_mel
        .extract_to_vec(&speech_like)
        .expect("gpu mel speech-like");

    assert_eq!(gpu_frames, cpu_frames);
    assert_eq!(gpu_mels, cpu_mels);
    assert_eq!(ext_frames, cpu_frames);
    assert_eq!(ext_mels, cpu_mels);

    let diff_synth = max_abs_diff_f32(&cpu_vec, &gpu_vec);
    assert!(
        diff_synth < 1e-4,
        "GPU Mel vs CPU Mel broadband speech-like max_abs_diff {diff_synth:.3e} >= 1e-4"
    );
    assert_eq!(max_abs_diff_f32(&cpu_vec, &ext_vec), 0.0);

    // 2. Edge cases: sub-frame empty & single-frame waveform
    assert!(gpu_mel.extract(&vec![0.1_f32; 100]).unwrap().is_none());
    let one_frame_wav = vec![0.2_f32; 160];
    let (cpu_1, f1_c, _) = compute_log_mel_spectrogram(&one_frame_wav, &cfg_nodither);
    let (gpu_1, f1_g, _) = gpu_mel.extract_to_vec(&one_frame_wav).unwrap();
    assert_eq!(f1_c, 1);
    assert_eq!(f1_g, 1);
    assert!(max_abs_diff_f32(&cpu_1, &gpu_1) < 1e-4);

    // 3. Real speech sample `en_woman.wav` parity (< 1e-4 max error across all 1420x128 bins!)
    let wav_path = PathBuf::from(REAL_AUDIO_SAMPLE);
    let mut diff_speech = 0.0_f32;
    if wav_path.is_file() {
        let wav_bytes = std::fs::read(&wav_path).unwrap();
        let mono_16k =
            decode_and_resample_asr_audio(&wav_bytes, Some("wav"), 16_000, DEFAULT_MAX_AUDIO_MONO_SAMPLES)
                .unwrap();
        let (cpu_s, fc, _) = compute_log_mel_spectrogram(&mono_16k, &cfg_nodither);
        let (gpu_s, fg, _) = gpu_mel.extract_to_vec(&mono_16k).unwrap();
        assert_eq!(fc, fg);
        diff_speech = max_abs_diff_f32(&cpu_s, &gpu_s);
        assert!(
            diff_speech < 1e-4,
            "GPU Mel vs CPU Mel real speech max_abs_diff {diff_speech:.3e} >= 1e-4"
        );
    }

    // 4. Default cohere_asr_v2 (with non-zero dither=1e-5) parity + 35s chunk timing check
    let default_cfg = MelConfig::cohere_asr_v2();
    assert!(default_cfg.dither > 0.0);
    let gpu_default = GpuMelFrontend::cohere_asr_v2().expect("default GpuMelFrontend");
    let (cpu_dither, fc_d, _) = compute_log_mel_spectrogram(&speech_like, &default_cfg);
    let (gpu_dither, fg_d, _) = gpu_default
        .extract_to_vec(&speech_like)
        .expect("gpu mel with default dither=1e-5");
    assert_eq!(fc_d, fg_d);
    let diff_dither = max_abs_diff_f32(&cpu_dither, &gpu_dither);
    assert!(
        diff_dither < 1e-4,
        "GPU Mel vs CPU Mel with default dither=1e-5 max_abs_diff {diff_dither:.3e} >= 1e-4"
    );

    let wav_35s: Vec<f32> = (0..35 * sr)
        .map(|i| 0.2 * ((i as f32) * 0.05).sin())
        .collect();
    // Warmup
    let (warm, warm_len) = gpu_default.extract(&wav_35s).unwrap().unwrap();
    warm.eval().unwrap();
    assert_eq!(warm_len, 3500);
    assert_eq!(warm.shape(), vec![1, 3500, 128]);

    let t0 = std::time::Instant::now();
    let (feat, _) = gpu_default.extract(&wav_35s).unwrap().unwrap();
    feat.eval().unwrap();
    let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = std::time::Instant::now();
    let _ = CohereMelExtractor::global_default().extract(&wav_35s);
    let cpu_ms = t1.elapsed().as_secs_f64() * 1000.0;

    println!(
        "GPU Mel parity PASS (synth_diff={diff_synth:.2e}, dither_diff={diff_dither:.2e}, speech_diff={diff_speech:.2e}; 35s chunk: GPU={gpu_ms:.2}ms vs CPU={cpu_ms:.2}ms)"
    );
}

#[test]
fn test_compute_effective_workspace_monotonic() {
    let budget = estimate_cohere_asr_budget(&sample_model_entry(false));
    let r = budget.resident_weights_bytes;
    let w = budget.runtime_workspace_bytes;
    assert!(r > 0 && w > 0);

    let uncapped = compute_effective_workspace(0, &budget);
    let below = compute_effective_workspace(r - 1, &budget);
    let eq = compute_effective_workspace(r, &budget);
    let plus1 = compute_effective_workspace(r + 1, &budget);
    let over = compute_effective_workspace(r + w + 1024, &budget);

    assert_eq!(uncapped, w);
    assert_eq!(below, 0);
    assert_eq!(eq, 0);
    assert_eq!(plus1, 1);
    assert_eq!(over, w);
    assert!(below <= eq && eq <= plus1 && plus1 <= over);
}
