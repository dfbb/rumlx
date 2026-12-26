//! TDD tests for omitted `max_tokens`, `BatchQwen4Cache` budget demotion, and
//! `SamplingParams::default()` bounds (`#11` Section 2 A1/A3).

use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use rumlx_core::{
    ArchitectureId, ModelCapabilities, ModelEntry, ModelKind, TraceRegistry,
};
use rumlx_llm::{
    ChatGenerationRequest, ChatMessage, ChatOptions, EosTokenId, GenerationEvent,
    LlmEffectiveParams, LlmEngine, Qwen4Model, Qwen4MoeConfig, Qwen4TextConfig, Qwen4Tokenizer,
    RopeParameters, SamplingParams,
};
use rumlx_mlx::{MlxGpuExecutor, ops};
use rumlx_server::WorkerServerState;
use serde_json::json;

fn mlx_lock() -> std::sync::MutexGuard<'static, ()> {
    static INIT: OnceLock<()> = OnceLock::new();
    static LOCK: Mutex<()> = Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    INIT.get_or_init(|| {
        rumlx_mlx::init_embedded_mlx_runtime(None, None)
            .expect("embedded MLX metallib runtime initialization must succeed");
    });
    guard
}

fn synthetic_entry() -> ModelEntry {
    ModelEntry {
        id: "tiny-qwen4-batch-demote".to_string(),
        name: "tiny-qwen4-batch-demote".to_string(),
        path: PathBuf::from("/nonexistent/tiny-qwen4-batch-demote"),
        kind: ModelKind::Llm,
        arch: ArchitectureId::Qwen4Moe,
        capabilities: ModelCapabilities {
            chat: true,
            ..Default::default()
        },
        disk_bytes: 0,
        default_params: json!({}),
    }
}

fn tiny_qwen4_config(indexer_budget: i32) -> Qwen4MoeConfig {
    let text_config = Qwen4TextConfig {
        hidden_size: 32,
        num_hidden_layers: 4,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        vocab_size: 300,
        max_position_embeddings: 2048,
        rms_norm_eps: 1e-6,
        attention_bias: false,
        tie_word_embeddings: false,
        hc_count: 4,
        hc_lowrank: 16,
        full_attention_interval: 4,
        layer_types: Vec::new(),
        linear_conv_kernel_dim: 4,
        linear_num_key_heads: 2,
        linear_num_value_heads: 4,
        linear_key_head_dim: 8,
        linear_value_head_dim: 8,
        output_gate_type: "sigmoid".to_string(),
        indexer_n_heads: 2,
        indexer_kv_heads: 1,
        indexer_head_dim: 8,
        indexer_budget,
        indexer_compress_ratio: 4,
        partial_rotary_factor: 0.25,
        rope_parameters: RopeParameters {
            rope_theta: 10_000_000.0,
            partial_rotary_factor: 0.25,
            rope_type: Some("default".to_string()),
            mrope_interleaved: true,
            mrope_section: vec![1, 1, 0],
        },
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: 16,
        shared_expert_intermediate_size: 16,
        norm_topk_prob: true,
        ple_layer_ids: Vec::new(),
        ple_embed_dim: None,
        ple_conv_kernel_size: 4,
        ngram_size: 3,
        heads_per_ngram: 2,
        ngram_vocab_size_base: 16,
        make_ngram_vocab_size_divisible_by: 16,
        split_ngram_parts: 2,
        seed: 42,
        ple_eos_token_id: None,
        mtp: None,
        mtp_num_hidden_layers: None,
        bos_token_id: Some(298),
        eos_token_id: Some(EosTokenId::Single(299)),
    };

    Qwen4MoeConfig {
        model_type: "qwen4_moe".to_string(),
        text_config,
        vision_config: None,
        tie_word_embeddings: false,
        language_model_only: true,
        image_token_id: 248_056,
        video_token_id: 248_057,
        vision_start_token_id: 248_053,
        vision_end_token_id: 248_054,
        eos_token_id: Some(EosTokenId::Single(299)),
    }
}

fn build_byte_tokenizer() -> Arc<Qwen4Tokenizer> {
    let mut ranks = std::collections::HashMap::new();
    for b in 0u8..=255 {
        ranks.insert(vec![b], b as u32);
    }
    let mut specials = std::collections::HashMap::new();
    specials.insert("<|endoftext|>".to_string(), 256);
    specials.insert("<|im_end|>".to_string(), 257);
    specials.insert("<|im_start|>".to_string(), 258);
    specials.insert("<think>".to_string(), 259);
    specials.insert("</think>".to_string(), 260);
    Arc::new(Qwen4Tokenizer::Tiktoken(Box::new(
        rumlx_llm::TiktokenBpe::from_parts(ranks, specials).unwrap(),
    )))
}

#[tokio::test]
async fn test_batch_qwen4_joins_with_omitted_max_tokens_and_demotes_at_indexer_budget() {
    let _guard = mlx_lock();
    assert_eq!(SamplingParams::default().max_tokens, usize::MAX);

    let indexer_budget = 72usize;
    let target_deltas = 24usize;
    let cfg = tiny_qwen4_config(indexer_budget as i32);
    let tok = build_byte_tokenizer();
    let exec = MlxGpuExecutor::spawn();
    let model = exec
        .run(move || {
            ops::random_seed(77)?;
            Qwen4Model::new_synthetic("tiny-qwen4-batch-demote", cfg, false, false)
        })
        .unwrap();
    let trace = Arc::new(TraceRegistry::new(model.graph_spec.clone()));
    let base = Arc::new(WorkerServerState::new(synthetic_entry(), trace));
    let engine = Arc::new(LlmEngine::new(
        exec,
        model,
        tok,
        LlmEffectiveParams {
            language_only: true,
            mtp_enabled: false,
            dflash_enabled: false,
            max_context: 327_680,
            max_concurrent_requests: 4,
            ..Default::default()
        },
        base,
        0,
    ));

    let make_req = |prompt: &str| ChatGenerationRequest {
        messages: vec![ChatMessage::user(prompt)],
        raw_images: Vec::new(),
        tools: Vec::new(),
        chat_options: ChatOptions {
            enable_thinking: Some(false),
            ..Default::default()
        },
        sampling: SamplingParams {
            temperature: 0.0,
            seed: Some(12),
            stop_token_ids: vec![299],
            ..SamplingParams::default()
        },
    };

    let rx_a = engine
        .submit_chat_with_id("omitted-a".into(), make_req("a"))
        .await
        .unwrap();
    let rx_b = engine
        .submit_chat_with_id("omitted-b".into(), make_req("b"))
        .await
        .unwrap();

    let run_until_past_budget = |id: String,
                                 mut rx: tokio::sync::mpsc::UnboundedReceiver<GenerationEvent>,
                                 eng: Arc<LlmEngine>| async move {
        let mut deltas = 0usize;
        let mut cancelled = false;
        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Delta(_) => {
                    deltas += 1;
                    // Cross `indexer_budget = 72` comfortably given `prompt_tokens = 63`.
                    if !cancelled && deltas >= target_deltas {
                        cancelled = eng.cancel_request(&id);
                    }
                }
                GenerationEvent::Finished(s) => return s,
                GenerationEvent::Error(e) => panic!("{id} failed during batch/demote: {e}"),
            }
        }
        panic!("{id} closed without Finished event");
    };

    let (fin_a, fin_b) = tokio::join!(
        run_until_past_budget("omitted-a".into(), rx_a, Arc::clone(&engine)),
        run_until_past_budget("omitted-b".into(), rx_b, Arc::clone(&engine)),
    );

    assert!(
        fin_a.prompt_tokens < indexer_budget && fin_b.prompt_tokens < indexer_budget,
        "test setup requires prompt_tokens ({}, {}) < indexer_budget ({indexer_budget})",
        fin_a.prompt_tokens,
        fin_b.prompt_tokens
    );
    assert!(
        engine.batch_decode_steps() > 0,
        "requests with SamplingParams::default() and max_context=327680 must join BatchQwen4Cache (prompt_tokens={}, {})",
        fin_a.prompt_tokens,
        fin_b.prompt_tokens
    );
    for (label, fin) in [("a", fin_a), ("b", fin_b)] {
        assert_eq!(
            fin.finish_reason, "cancelled",
            "request {label} must continue past indexer_budget until explicitly cancelled"
        );
        assert!(
            fin.completion_tokens >= target_deltas,
            "request {label} stopped too early: completion_tokens={}",
            fin.completion_tokens
        );
        assert!(
            fin.prompt_tokens + fin.completion_tokens > indexer_budget,
            "request {label} must advance past indexer_budget ({indexer_budget}): prompt={}, completion={}",
            fin.prompt_tokens,
            fin.completion_tokens
        );
    }
}
