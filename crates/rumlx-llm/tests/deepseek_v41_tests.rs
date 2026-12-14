#![recursion_limit = "256"]

//! End-to-end TDD suite for Phase 3 Task 13: `DeepSeek-V4.1 Flash` (single-machine quantized Flash).
//!
//! Covers:
//! 1. Pure-Rust DeepSeek Engram: `NFKC + NFD + StripAccents + Lowercase + \u{e000}` single-space
//!    protection, bit-exact NumPy `SeedSequence(10007 * layer_id)` + `PCG64` + Lemire odd
//!    multipliers, global unique prime table, Rolling XOR, image-boundary reset, continuation
//!    history, and bounded `<= 237 MiB` SSD-streaming parity with In-RAM mode.
//! 2. CSA2 compressed sparse MLA with shared `kv_source_layers`/`index_source_layers`, LoRA
//!    `o_groups`, `compress_rope_theta` + YaRN + inverse RoPE, learnable `attn_sink [n_heads]`,
//!    `norm_eps = 1e-20`, and exact `(kv_rem, gate_rem)` speculative verify & partial rollback.
//! 3. Single-pass mHC executing exact `hc_sinkhorn_iters` (`1` vs `20`, doubly-stochastic `< 1e-4`).
//! 4. `sqrtsoftplus` MoE + `swiglu_limit` + ungated shared expert + `oQh v2` `TrellisExperts`
//!    (`fold_ungated_shared` `down.tq_rscale * 2.0`).
//! 5. Bidirectional DSpark drafter (bidirectional attention check, zero context-ring mutation on
//!    drafting, synchronized CSA2 + DSpark verify/rollback cycle).
//! 6. Independent `DeepSeekV41ChatAdapter` & `DeepSeekV41ResponseParser` (DSML tool calls,
//!    thinking effort, mid-conversation system turns, zero Qwen4 token ID dependency).
//! 7. Hard single-machine Flash size gate across Discovery v2, `LlmFactory::estimate_budget`,
//!    and `load_llm_model` / `DeepSeekV41FlashModel::load_from_dir`.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use rumlx_core::{
    ArchitectureId, CoreError, DiscoveryRejection, GIB, HardwareProfile, ModelCapabilities,
    ModelEntry, ModelFactory, ModelInspection, ModelKind, TraceRegistry, inspect_model_dir,
    inspect_model_dir_with_reason,
};
use rumlx_llm::config::LlmEffectiveParams;
use rumlx_llm::qwen4::model::LogitsMode;
use rumlx_llm::{
    ChatMessage, ChatOptions, ChatPart, ChatRole, ChatToolCall, DEEPSEEK_ENGRAM_SSD_CACHE_MAX_BYTES,
    DEEPSEEK_V41_ASSISTANT_TOKEN, DEEPSEEK_V41_BOS_TOKEN, DEEPSEEK_V41_DEFAULT_EOS_ID,
    DEEPSEEK_V41_DEFAULT_IMAGE_TOKEN_ID, DEEPSEEK_V41_EOS_TOKEN, DEEPSEEK_V41_IMAGE_PLACEHOLDER,
    DEEPSEEK_V41_SYSTEM_TOKEN, DEEPSEEK_V41_TOOL_CALLS_END, DEEPSEEK_V41_TOOL_CALLS_START,
    DEEPSEEK_V41_USER_TOKEN, DeepSeekEngramHasher, DeepSeekEngramLayer, DeepSeekEngramTable,
    DeepSeekSsdEngramTable, DeepSeekV41Cache, DeepSeekV41ChatAdapter, DeepSeekV41Config,
    DeepSeekV41DSparkState, DeepSeekV41FlashModel, DeepSeekV41Gate, DeepSeekV41MoE,
    DeepSeekV41RoutedExperts, DeepSeekV41SharedExpert, LlmCache, LlmFactory, LlmModel,
    ModelChatAdapter, NumpyPcg64, Qwen4Tokenizer, ReasoningEffort, ResolvedPleMode,
    SpeculativeCapability, ToolDefinition, build_deepseek_compressed_token_map_from_pieces,
    clamped_swiglu_v41, dense_embedding, dense_linear, load_llm_model,
    parse_deepseek_v41_dsml_tool_calls, sinkhorn_knopp_mhc,
};
use rumlx_mlx::kernels::GpuSamplingConfig;
use rumlx_mlx::kernels::trellis::{TrellisActivation, TrellisCode, trellis_rot_in_for};
use rumlx_mlx::nn::MaybeQuantizedLinear;
use rumlx_mlx::oqh::{TrellisExpertStack, TrellisExperts, TrellisLinear};
use rumlx_mlx::{Dtype, MlxArray, MlxError, eval, ops};
use safetensors::tensor::{Dtype as StDtype, TensorView};
use serde_json::{Value, json};
use tempfile::TempDir;

// ============================================================================
// Deterministic Synthetic Weight & Safetensors Checkpoint Helpers
// ============================================================================

fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let u = ((v >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        out.push(u * scale);
    }
    out
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = half::bf16::from_f32(v).to_bits();
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    bytes
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn u32_to_le_bytes(vals: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

struct OwnedTensor {
    dtype: StDtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn add_bf16(map: &mut HashMap<String, OwnedTensor>, name: impl Into<String>, shape: &[usize], seed: u64, scale: f32) {
    let n: usize = shape.iter().product();
    map.insert(
        name.into(),
        OwnedTensor {
            dtype: StDtype::BF16,
            shape: shape.to_vec(),
            data: f32_to_bf16_bytes(&det_f32(seed, n, scale)),
        },
    );
}

fn add_f32(map: &mut HashMap<String, OwnedTensor>, name: impl Into<String>, shape: &[usize], vals: Vec<f32>) {
    map.insert(
        name.into(),
        OwnedTensor {
            dtype: StDtype::F32,
            shape: shape.to_vec(),
            data: f32_to_le_bytes(&vals),
        },
    );
}

/// Quantizes a 2D BF16 matrix into affine 4-bit GS32 `(weight, scales, biases)` using MLX so
/// the synthetic checkpoint exercises real quantized loading & inference paths.
fn add_quantized_linear_2d(
    map: &mut HashMap<String, OwnedTensor>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    seed: u64,
    scale: f32,
) {
    let vals = det_f32(seed, out_dim * in_dim, scale);
    let arr = MlxArray::from_slice_f32(&vals, &[out_dim as i32, in_dim as i32])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let (qw, qs, qb) = ops::quantize(&arr, Some(32), Some(4), "affine").unwrap();
    let qb = qb.expect("affine biases");
    eval(&[&qw, &qs, &qb]).unwrap();

    let w_u32 = qw.to_vec_u32().unwrap();
    let s_f32 = qs.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    let b_f32 = qb.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();

    map.insert(
        format!("{prefix}.weight"),
        OwnedTensor {
            dtype: StDtype::U32,
            shape: qw.shape().iter().map(|&d| d as usize).collect(),
            data: u32_to_le_bytes(&w_u32),
        },
    );
    map.insert(
        format!("{prefix}.scales"),
        OwnedTensor {
            dtype: StDtype::BF16,
            shape: qs.shape().iter().map(|&d| d as usize).collect(),
            data: f32_to_bf16_bytes(&s_f32),
        },
    );
    map.insert(
        format!("{prefix}.biases"),
        OwnedTensor {
            dtype: StDtype::BF16,
            shape: qb.shape().iter().map(|&d| d as usize).collect(),
            data: f32_to_bf16_bytes(&b_f32),
        },
    );
}

fn write_safetensors_file(path: &Path, tensors: &HashMap<String, OwnedTensor>) {
    let mut views: Vec<(&str, TensorView<'_>)> = Vec::with_capacity(tensors.len());
    for (k, t) in tensors {
        views.push((
            k.as_str(),
            TensorView::new(t.dtype, t.shape.clone(), &t.data).unwrap(),
        ));
    }
    let bytes = safetensors::serialize(views, None).unwrap();
    fs::write(path, bytes).unwrap();
}

/// Writes a minimal HF `tokenizer.json` with 16 tokens covering duplicates & DeepSeek special tags.
fn write_synthetic_deepseek_tokenizer(dir: &Path) {
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 0, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<｜end▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 12, "content": "<｜System｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 13, "content": "<｜User｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 14, "content": "<｜Assistant｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 15, "content": "<｜deepseek_image｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": {
                "<｜begin▁of▁sentence｜>": 0,
                "<｜end▁of▁sentence｜>": 1,
                "<pad>": 2,
                "The": 3,
                "the": 4,
                "hello": 5,
                "world": 6,
                "alpha": 7,
                "beta": 8,
                "gamma": 9,
                "delta": 10,
                "THE": 11,
                "<｜System｜>": 12,
                "<｜User｜>": 13,
                "<｜Assistant｜>": 14,
                "<｜deepseek_image｜>": 15
            },
            "unk_token": "<pad>"
        }
    });
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_string_pretty(&tok_json).unwrap(),
    )
    .unwrap();
}

/// Builds a complete synthetic quantized `DeepSeek-V4.1 Flash` checkpoint on disk (4 backbone layers
/// with `compress_ratios = [0, 3, 3, 1, 0]`, `kv_source_layers = [1, 3]`, `index_source_layers =
/// [1, 3]`, `hc_mult = 4`, configurable `hc_sinkhorn_iters`, `swiglu_limit = 7.0`, Engram on layers
/// `[1, 3]`, and 1-stage bidirectional DSpark on `mtp.0`).
fn build_synthetic_deepseek_v41_checkpoint(
    dir: &Path,
    hc_sinkhorn_iters: usize,
) -> (Value, usize) {
    write_synthetic_deepseek_tokenizer(dir);
    let tok = Qwen4Tokenizer::from_dir(dir).unwrap();
    let (token_map, compressed_vocab) =
        rumlx_llm::build_deepseek_compressed_token_map(&tok).unwrap();
    assert_eq!(token_map.len(), 16);
    assert_eq!(token_map[3], token_map[4]); // "The" == "the"
    assert_eq!(token_map[3], token_map[11]); // "The" == "THE"

    // Compute exact prime table sums for engram layers [1, 3], max_ngram=3, vocab=31, n_heads=2
    let mut tmp_cfg = DeepSeekV41Config {
        vocab_size: 16,
        dim: 64,
        moe_inter_dim: 64,
        n_layers: 4,
        n_mtp_layers: 1,
        n_heads: 4,
        n_routed_experts: 4,
        n_shared_experts: 1,
        n_activated_experts: 2,
        q_lora_rank: 32,
        head_dim: 32,
        rope_head_dim: 16,
        norm_eps: 1e-20,
        o_groups: 2,
        o_lora_rank: 32,
        window_size: 8,
        compress_ratios: vec![0, 3, 3, 1, 0],
        kv_source_layers: vec![1, 3],
        index_source_layers: vec![1, 3],
        compress_rope_theta: 40_000.0,
        original_seq_len: 512,
        rope_theta: 10_000.0,
        rope_factor: 4.0,
        beta_fast: 32,
        beta_slow: 1,
        index_n_heads: 4,
        index_head_dim: 32,
        index_topk: 8,
        hc_mult: 4,
        hc_sinkhorn_iters,
        hc_eps: 1e-6,
        engram_layer_ids: vec![1, 3],
        engram_num_embeddings: Vec::new(),
        engram_max_ngram_size: 3,
        engram_vocab_size: 31,
        engram_n_heads: 2,
        engram_head_dim: 16,
        engram_pad_id: 2,
        engram_compressed_vocab_size: compressed_vocab,
        swiglu_limit: 7.0,
        ..Default::default()
    };
    let hasher_probe = DeepSeekEngramHasher::new(&tmp_cfg, token_map).unwrap();
    let engram_rows: Vec<usize> = hasher_probe
        .primes
        .iter()
        .map(|g| g.iter().flatten().sum::<i64>() as usize)
        .collect();
    tmp_cfg.engram_num_embeddings = engram_rows.clone();

    let cfg_json = json!({
        "model_type": "deepseek_v41",
        "is_flash": true,
        "variant": "flash",
        "quantization": {
            "bits": 4,
            "group_size": 32,
            "mode": "affine"
        },
        "omlx_deepseek_v41": {
            "version": 1,
            "preserve_mtp": true
        },
        "vocab_size": 16,
        "hidden_size": 64,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_nextn_predict_layers": 1,
        "num_attention_heads": 4,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "scoring_func": "sqrtsoftplus",
        "gate_temp": 1.0,
        "norm_topk_prob": true,
        "routed_scaling_factor": 1.25,
        "swiglu_limit": 7.0,
        "q_lora_rank": 32,
        "head_dim": 32,
        "qk_rope_head_dim": 16,
        "rms_norm_eps": 1e-20,
        "o_groups": 2,
        "o_lora_rank": 32,
        "sliding_window": 8,
        "compress_ratios": [0, 3, 3, 1, 0],
        "kv_source_layer_ids": [1, 3],
        "index_source_layer_ids": [1, 3],
        "compress_rope_theta": 40000.0,
        "rope_theta": 10000.0,
        "rope_scaling": {
            "original_max_position_embeddings": 512,
            "factor": 4.0,
            "beta_fast": 32,
            "beta_slow": 1
        },
        "index_n_heads": 4,
        "index_head_dim": 32,
        "index_topk": 8,
        "hc_mult": 4,
        "hc_sinkhorn_iters": hc_sinkhorn_iters,
        "hc_eps": 1e-6,
        "engram_layer_ids": [1, 3],
        "engram_num_embeddings": engram_rows,
        "engram_max_ngram_size": 3,
        "engram_vocab_size": 31,
        "engram_n_heads": 2,
        "engram_head_dim": 16,
        "engram_pad_token_id": 2,
        "engram_compressed_vocab_size": compressed_vocab,
        "image_token_id": 15,
        "eos_token_id": [1],
        "dspark_block_size": 4,
        "dspark_noise_token_id": 2,
        "dspark_target_layer_ids": [1, 3],
        "dspark_markov_rank": 16,
        "dspark_n_routed_experts": 4,
        "dspark_num_experts_per_tok": 2
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg_json).unwrap(),
    )
    .unwrap();

    let mut t: HashMap<String, OwnedTensor> = HashMap::new();
    let p = "language_model.";
    let dim = 64usize;
    let vocab = 16usize;
    let hc = 4usize;
    let hc_size = (2 + hc) * hc; // 24
    let n_heads = 4usize;
    let head_dim = 32usize;
    let q_lora = 32usize;
    let o_groups = 2usize;
    let o_lora = 32usize;
    let group_dim = n_heads * head_dim / o_groups; // 64
    let idx_heads = 4usize;
    let idx_dim = 32usize;
    let n_exp = 4usize;
    let moe_inter = 64usize;

    add_bf16(&mut t, format!("{p}embed.weight"), &[vocab, dim], 100, 0.25);
    add_f32(&mut t, format!("{p}norm.weight"), &[dim], vec![1.0; dim]);
    add_bf16(&mut t, format!("{p}head.weight"), &[vocab, dim], 101, 0.15);

    for i in 0..4usize {
        let lp = format!("{p}layers.{i}");
        let base_seed = 1000 + (i as u64) * 100;
        add_f32(&mut t, format!("{lp}.attn_norm.weight"), &[dim], vec![1.0; dim]);
        add_f32(&mut t, format!("{lp}.ffn_norm.weight"), &[dim], vec![1.0; dim]);
        add_f32(
            &mut t,
            format!("{lp}.hc_attn_fn"),
            &[hc_size, hc * dim],
            det_f32(base_seed + 1, hc_size * hc * dim, 0.12),
        );
        add_f32(
            &mut t,
            format!("{lp}.hc_attn_base"),
            &[hc_size],
            det_f32(base_seed + 2, hc_size, 0.4),
        );
        add_f32(&mut t, format!("{lp}.hc_attn_scale"), &[3], vec![0.3, 0.3, 0.5]);
        add_f32(
            &mut t,
            format!("{lp}.hc_ffn_fn"),
            &[hc_size, hc * dim],
            det_f32(base_seed + 3, hc_size * hc * dim, 0.12),
        );
        add_f32(
            &mut t,
            format!("{lp}.hc_ffn_base"),
            &[hc_size],
            det_f32(base_seed + 4, hc_size, 0.4),
        );
        add_f32(&mut t, format!("{lp}.hc_ffn_scale"), &[3], vec![0.3, 0.3, 0.5]);

        // Attention (mix of quantized 4-bit affine and BF16 projections)
        let ap = format!("{lp}.attn");
        add_f32(
            &mut t,
            format!("{ap}.attn_sink"),
            &[n_heads],
            vec![0.1, -0.2, 0.3, -0.05],
        );
        add_quantized_linear_2d(&mut t, &format!("{ap}.wq_a"), q_lora, dim, base_seed + 10, 0.15);
        add_f32(&mut t, format!("{ap}.q_norm.weight"), &[q_lora], vec![1.0; q_lora]);
        add_quantized_linear_2d(
            &mut t,
            &format!("{ap}.wq_b"),
            n_heads * head_dim,
            q_lora,
            base_seed + 11,
            0.15,
        );
        add_quantized_linear_2d(&mut t, &format!("{ap}.wkv"), head_dim, dim, base_seed + 12, 0.15);
        add_f32(&mut t, format!("{ap}.kv_norm.weight"), &[head_dim], vec![1.0; head_dim]);
        add_quantized_linear_2d(
            &mut t,
            &format!("{ap}.wo_a"),
            o_groups * o_lora,
            group_dim,
            base_seed + 13,
            0.15,
        );
        add_quantized_linear_2d(
            &mut t,
            &format!("{ap}.wo_b"),
            dim,
            o_groups * o_lora,
            base_seed + 14,
            0.15,
        );

        if i == 1 || i == 3 {
            let cp = format!("{ap}.compressor");
            add_bf16(&mut t, format!("{cp}.wkv.weight"), &[head_dim, dim], base_seed + 20, 0.15);
            add_f32(&mut t, format!("{cp}.norm.weight"), &[head_dim], vec![1.0; head_dim]);
            if i == 1 {
                // ratio = 3 > 1 -> requires wgate
                add_bf16(&mut t, format!("{cp}.wgate.weight"), &[head_dim, dim], base_seed + 21, 0.25);
            }
            let ip = format!("{ap}.indexer");
            add_bf16(
                &mut t,
                format!("{ip}.wq_b.weight"),
                &[idx_heads * idx_dim, q_lora],
                base_seed + 22,
                0.15,
            );
            add_bf16(
                &mut t,
                format!("{ip}.weights_proj.weight"),
                &[idx_heads, dim],
                base_seed + 23,
                0.2,
            );
            add_bf16(
                &mut t,
                format!("{ip}.wk.weight"),
                &[idx_dim, head_dim],
                base_seed + 24,
                0.15,
            );
            add_f32(&mut t, format!("{ip}.k_norm.weight"), &[idx_dim], vec![1.0; idx_dim]);
        }

        // MoE (`sqrtsoftplus` + `swiglu_limit = 7.0`)
        let fp = format!("{lp}.ffn");
        add_f32(
            &mut t,
            format!("{fp}.gate.weight"),
            &[n_exp, dim],
            det_f32(base_seed + 30, n_exp * dim, 0.2),
        );
        add_f32(
            &mut t,
            format!("{fp}.gate.bias"),
            &[n_exp],
            vec![0.05, -0.05, 0.02, -0.02],
        );
        add_bf16(
            &mut t,
            format!("{fp}.experts.w1.weight"),
            &[n_exp, moe_inter, dim],
            base_seed + 31,
            0.12,
        );
        add_bf16(
            &mut t,
            format!("{fp}.experts.w3.weight"),
            &[n_exp, moe_inter, dim],
            base_seed + 32,
            0.12,
        );
        add_bf16(
            &mut t,
            format!("{fp}.experts.w2.weight"),
            &[n_exp, dim, moe_inter],
            base_seed + 33,
            0.12,
        );
        add_quantized_linear_2d(
            &mut t,
            &format!("{fp}.shared_experts.w1"),
            moe_inter,
            dim,
            base_seed + 34,
            0.12,
        );
        add_quantized_linear_2d(
            &mut t,
            &format!("{fp}.shared_experts.w3"),
            moe_inter,
            dim,
            base_seed + 35,
            0.12,
        );
        add_quantized_linear_2d(
            &mut t,
            &format!("{fp}.shared_experts.w2"),
            dim,
            moe_inter,
            base_seed + 36,
            0.12,
        );

        // Engram on layers 1 & 3
        if let Some(eng_idx) = [1usize, 3usize].iter().position(|&x| x == i) {
            let ep = format!("{lp}.engram");
            let rows = engram_rows[eng_idx];
            add_bf16(&mut t, format!("{ep}.embed.weight"), &[rows, 16], base_seed + 40, 0.2);
            // (max_ngram - 1) * n_heads * head_dim = 2 * 2 * 16 = 64 -> dim * (hc + 1) = 320
            add_bf16(
                &mut t,
                format!("{ep}.wkv.weight"),
                &[dim * (hc + 1), 64],
                base_seed + 41,
                0.15,
            );
            add_f32(&mut t, format!("{ep}.q_weight"), &[hc, dim], vec![1.0; hc * dim]);
            add_f32(&mut t, format!("{ep}.k_weight"), &[hc, dim], vec![1.0; hc * dim]);
        }
    }

    // DSpark stage 0 (`language_model.mtp.0.*`)
    let mp = format!("{p}mtp.0");
    let mseed = 9000u64;
    add_bf16(&mut t, format!("{mp}.main_proj.weight"), &[dim, 2 * dim], mseed + 1, 0.12);
    add_f32(&mut t, format!("{mp}.main_norm.weight"), &[dim], vec![1.0; dim]);
    add_f32(&mut t, format!("{mp}.attn_norm.weight"), &[dim], vec![1.0; dim]);
    add_f32(&mut t, format!("{mp}.ffn_norm.weight"), &[dim], vec![1.0; dim]);
    add_f32(
        &mut t,
        format!("{mp}.hc_attn_fn"),
        &[hc_size, hc * dim],
        det_f32(mseed + 2, hc_size * hc * dim, 0.12),
    );
    add_f32(&mut t, format!("{mp}.hc_attn_base"), &[hc_size], det_f32(mseed + 3, hc_size, 0.2));
    add_f32(&mut t, format!("{mp}.hc_attn_scale"), &[3], vec![0.3, 0.3, 0.5]);
    add_f32(
        &mut t,
        format!("{mp}.hc_ffn_fn"),
        &[hc_size, hc * dim],
        det_f32(mseed + 4, hc_size * hc * dim, 0.12),
    );
    add_f32(&mut t, format!("{mp}.hc_ffn_base"), &[hc_size], det_f32(mseed + 5, hc_size, 0.2));
    add_f32(&mut t, format!("{mp}.hc_ffn_scale"), &[3], vec![0.3, 0.3, 0.5]);

    add_f32(&mut t, format!("{mp}.attn.attn_sink"), &[n_heads], vec![0.05, -0.1, 0.2, 0.0]);
    add_bf16(&mut t, format!("{mp}.attn.wq_a.weight"), &[q_lora, dim], mseed + 10, 0.15);
    add_f32(&mut t, format!("{mp}.attn.q_norm.weight"), &[q_lora], vec![1.0; q_lora]);
    add_bf16(
        &mut t,
        format!("{mp}.attn.wq_b.weight"),
        &[n_heads * head_dim, q_lora],
        mseed + 11,
        0.15,
    );
    add_bf16(&mut t, format!("{mp}.attn.wkv.weight"), &[head_dim, dim], mseed + 12, 0.15);
    add_f32(&mut t, format!("{mp}.attn.kv_norm.weight"), &[head_dim], vec![1.0; head_dim]);
    add_bf16(
        &mut t,
        format!("{mp}.attn.wo_a.weight"),
        &[o_groups * o_lora, group_dim],
        mseed + 13,
        0.15,
    );
    add_bf16(
        &mut t,
        format!("{mp}.attn.wo_b.weight"),
        &[dim, o_groups * o_lora],
        mseed + 14,
        0.15,
    );

    add_f32(&mut t, format!("{mp}.ffn.gate.weight"), &[n_exp, dim], det_f32(mseed + 20, n_exp * dim, 0.2));
    add_f32(&mut t, format!("{mp}.ffn.gate.bias"), &[n_exp], vec![0.0; n_exp]);
    add_bf16(&mut t, format!("{mp}.ffn.experts.w1.weight"), &[n_exp, moe_inter, dim], mseed + 21, 0.12);
    add_bf16(&mut t, format!("{mp}.ffn.experts.w3.weight"), &[n_exp, moe_inter, dim], mseed + 22, 0.12);
    add_bf16(&mut t, format!("{mp}.ffn.experts.w2.weight"), &[n_exp, dim, moe_inter], mseed + 23, 0.12);
    add_bf16(&mut t, format!("{mp}.ffn.shared_experts.w1.weight"), &[moe_inter, dim], mseed + 24, 0.12);
    add_bf16(&mut t, format!("{mp}.ffn.shared_experts.w3.weight"), &[moe_inter, dim], mseed + 25, 0.12);
    add_bf16(&mut t, format!("{mp}.ffn.shared_experts.w2.weight"), &[dim, moe_inter], mseed + 26, 0.12);

    add_f32(&mut t, format!("{mp}.norm.weight"), &[dim], vec![1.0; dim]);
    add_bf16(&mut t, format!("{mp}.markov_head.embed.weight"), &[vocab, 16], mseed + 30, 0.2);
    add_bf16(&mut t, format!("{mp}.markov_head.head.weight"), &[vocab, 16], mseed + 31, 0.2);
    add_bf16(&mut t, format!("{mp}.confidence_head.proj.weight"), &[1, dim + 16], mseed + 32, 0.2);

    write_safetensors_file(&dir.join("model.safetensors"), &t);
    (cfg_json, compressed_vocab)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn make_synth_trellis_linear(
    out_features: i32,
    in_features: i32,
    code: TrellisCode,
    isign: MlxArray,
    seed: u64,
) -> TrellisLinear {
    let cols = in_features * code.words_per_tile() / 256;
    let total_words = (out_features * cols) as usize;
    let mut s = seed.wrapping_add(0x517cc1b727220a95);
    let mut words = Vec::with_capacity(total_words);
    for _ in 0..total_words {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        words.push((s >> 32) as u32);
    }
    let tq_words = MlxArray::from_slice_u32(&words, &[out_features, cols]).unwrap();
    let rscale_vals: Vec<f32> = det_f32(seed + 1, out_features as usize, 0.05)
        .into_iter()
        .map(|v| v.abs() + 0.02)
        .collect();
    let tq_rscale = MlxArray::from_slice_f32(&rscale_vals, &[out_features])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let osign_words = (out_features / 32) as usize;
    let tq_osign = MlxArray::from_slice_u32(&vec![0xA5A5_5A5Au32; osign_words], &[osign_words as i32])
        .unwrap();
    TrellisLinear::from_parts(tq_words, tq_rscale, isign, tq_osign).unwrap()
}

fn make_synth_trellis_expert_stack(
    num_experts: i32,
    out_features: i32,
    in_features: i32,
    code: TrellisCode,
    shared_isign: Option<MlxArray>,
    seed: u64,
) -> TrellisExpertStack {
    let cols = in_features * code.words_per_tile() / 256;
    let total_words = (num_experts * out_features * cols) as usize;
    let mut s = seed.wrapping_add(0xD1B54A32D192ED03);
    let mut words = Vec::with_capacity(total_words);
    for _ in 0..total_words {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        words.push((s >> 32) as u32);
    }
    let tq_words = MlxArray::from_slice_u32(&words, &[num_experts, out_features, cols]).unwrap();
    let rscale_vals: Vec<f32> = det_f32(seed + 2, (num_experts * out_features) as usize, 0.05)
        .into_iter()
        .map(|v| v.abs() + 0.02)
        .collect();
    let tq_rscale = MlxArray::from_slice_f32(&rscale_vals, &[num_experts, out_features])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let rot_in = trellis_rot_in_for(in_features);
    let isign_blocks = in_features / rot_in;
    let isign_words = rot_in / 32;
    let is_shared = shared_isign.is_some();
    let tq_isign = match shared_isign {
        Some(si) => si,
        None => MlxArray::from_slice_u32(
            &vec![0x55AA_33CCu32; (num_experts * isign_blocks * isign_words) as usize],
            &[num_experts, isign_blocks, isign_words],
        )
        .unwrap(),
    };
    let osign_words = out_features / 32;
    let tq_osign = MlxArray::from_slice_u32(
        &vec![0x3C3C_C3C3u32; (num_experts * osign_words) as usize],
        &[num_experts, osign_words],
    )
    .unwrap();
    TrellisExpertStack::from_parts(tq_words, tq_rscale, tq_isign, tq_osign, is_shared).unwrap()
}

// ============================================================================
// Master End-to-End TDD Test (`Task 13`)
// ============================================================================

#[test]
fn test_deepseek_v41_engram_pcg64_hash_csa2_rem_rollback_mhc_sinkhorn_and_flash_size_gate() {
    // ------------------------------------------------------------------------
    // 1. Engram Pure-Rust Vocabulary Compression (`NFKC + NFD + StripAccents +
    //    Lowercase + [ \t\r\n]+ -> " " + ^ $ -> \u{e000} + Strip + \u{e000} -> " "`)
    //    Verified verbatim against `3rd/omlx/omlx/patches/deepseek_v41/engram.py`
    // ------------------------------------------------------------------------
    let norm_samples: Vec<(String, String)> = vec![
        (" The", " The"),
        ("the", "the"),
        ("THE", "THE"),
        (" ", " "),
        ("   ", "   "),
        ("\t\r\n", "\t\r\n"),
        ("  Café\t", "  Café\t"),
        ("cafe\u{0301}", "cafe\u{0301}"),
        ("ﬁle", "ﬁle"),
        ("ＡＢＣ", "ＡＢＣ"),
        ("abc", "abc"),
        ("  hello   world  ", "  hello   world  "),
        ("hello world", "hello world"),
        ("", ""),
        ("\u{FFFD}", "<raw_byte_0x80>"),
        ("bad\u{FFFD}tok", "<raw_byte_0x81>"),
        ("中文", "中文"),
        ("  \u{00a0} ", "  \u{00a0} "),
    ]
    .into_iter()
    .map(|(a, b)| (a.to_string(), b.to_string()))
    .collect();

    let (compressed_ids, compressed_vocab) =
        build_deepseek_compressed_token_map_from_pieces(&norm_samples).unwrap();
    assert_eq!(compressed_vocab, 10, "compressed vocab size must match engram.py");
    assert_eq!(
        compressed_ids,
        vec![0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6, 7, 8, 9, 1],
        "Engram NFKC+NFD+StripAccents+Lowercase+\\ue000 single-space map must match engram.py verbatim"
    );

    // ------------------------------------------------------------------------
    // 2. Pure-Rust NumPy `SeedSequence + PCG64(10007 * layer_id) + Lemire` &
    //    `DeepSeekEngramHasher` (Global Unique Primes, Rolling XOR, Image Boundary)
    //    Golden vectors generated directly from `engram.py` + NumPy!
    // ------------------------------------------------------------------------
    // Verify raw PCG64 outputs for layer 0 (seed=0) and layer 1 (seed=10007)
    let mut pcg0 = NumpyPcg64::new(0);
    assert_eq!(pcg0.next_u64(), 0xa30febcfd9c2825f);
    assert_eq!(pcg0.next_u64(), 0x4510bdf882d9d721);
    let mut pcg1 = NumpyPcg64::new(10007);
    assert_eq!(pcg1.next_u64(), 0xd2c3f84026661e33);
    assert_eq!(pcg1.next_u64(), 0x0d4fb6969eb57435);

    // Verify 32-bit buffered Lemire (`bound = 2`) matches NumPy `default_rng(30021).integers(0, 2, 10, int64)`
    let mut pcg_small = NumpyPcg64::new(10007 * 3);
    let small_seq: Vec<i64> = (0..10).map(|_| pcg_small.integers_i64_exclusive(2)).collect();
    assert_eq!(small_seq, vec![1, 0, 0, 1, 0, 0, 1, 1, 0, 0]);

    // Verify full `DeepSeekEngramHasher` golden vectors (engram_layer_ids=[1, 3], vocab=10)
    let golden_token_map = vec![0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 3, 0, 5, 2, 1];
    let golden_cfg = DeepSeekV41Config {
        engram_layer_ids: vec![1, 3],
        engram_num_embeddings: vec![928, 1278],
        engram_max_ngram_size: 3,
        engram_vocab_size: 101,
        engram_n_heads: 4,
        engram_head_dim: 16,
        engram_pad_id: 2,
        engram_compressed_vocab_size: 10,
        ..Default::default()
    };
    let hasher = DeepSeekEngramHasher::new(&golden_cfg, golden_token_map).unwrap();
    assert_eq!(
        hasher.primes,
        vec![
            vec![vec![101, 103, 107, 109], vec![113, 127, 131, 137]],
            vec![vec![139, 149, 151, 157], vec![163, 167, 173, 179]],
        ]
    );
    assert_eq!(
        hasher.offsets,
        vec![
            vec![0, 101, 204, 311, 420, 533, 660, 791],
            vec![0, 139, 288, 439, 596, 759, 926, 1099],
        ]
    );
    assert_eq!(
        hasher.multipliers,
        vec![
            vec![759362766141463323, 47959300183862325, 356331584946896373],
            vec![272770311062936001, 809177753245091763, 107791595763116023],
        ]
    );

    let (h1, hist1) = hasher
        .hash_sequence(
            &[0, 3, 4, 5, 11, 6],
            None,
            Some(&[false, false, false, true, false, false]),
        )
        .unwrap();
    assert_eq!(hist1, vec![3, 5]);
    let expected_h1: Vec<Vec<Vec<i64>>> = vec![
        vec![
            vec![21, 165, 264, 354, 487, 624, 780, 802],
            vec![1, 275, 385, 561, 627, 818, 1060, 1254],
        ],
        vec![
            vec![72, 135, 281, 400, 450, 573, 666, 912],
            vec![23, 168, 302, 499, 627, 871, 987, 1169],
        ],
        vec![
            vec![77, 140, 265, 372, 498, 542, 718, 892],
            vec![106, 271, 336, 444, 601, 821, 1091, 1122],
        ],
        vec![
            vec![59, 116, 303, 395, 444, 640, 756, 921],
            vec![91, 149, 354, 588, 656, 862, 934, 1275],
        ],
        vec![
            vec![44, 155, 239, 334, 532, 535, 669, 816],
            vec![37, 273, 412, 533, 615, 916, 1004, 1183],
        ],
        vec![
            vec![83, 119, 299, 404, 465, 598, 759, 846],
            vec![127, 185, 327, 473, 741, 890, 1048, 1142],
        ],
    ];
    assert_eq!(h1, expected_h1, "Engram Rolling XOR + image boundary hashes must be 100% bit-exact");

    let (h2, hist2) = hasher.hash_sequence(&[7, 8], Some(&hist1), None).unwrap();
    assert_eq!(hist2, vec![6, 7]);
    let expected_h2: Vec<Vec<Vec<i64>>> = vec![
        vec![
            vec![8, 149, 247, 335, 476, 565, 761, 851],
            vec![60, 216, 381, 565, 652, 868, 1096, 1224],
        ],
        vec![
            vec![66, 186, 205, 364, 474, 601, 736, 795],
            vec![129, 265, 348, 441, 743, 917, 996, 1117],
        ],
    ];
    assert_eq!(h2, expected_h2, "Engram continuation history hashes must be 100% bit-exact");

    // Verify Engram zero-dot (`copysign(+sqrt(1e-6), 0) -> sigmoid(0.001)`) + image_mask gate zeroing
    // + SSD streaming (<= 237 MiB) exact parity with In-RAM mode!
    let ssd_dir = TempDir::new().unwrap();
    let ssd_shard = ssd_dir.path().join("engram.safetensors");
    let mut eng_st = HashMap::new();
    let emb_vals = det_f32(4242, 928 * 16, 0.25);
    eng_st.insert(
        "engram.embed.weight".to_string(),
        OwnedTensor {
            dtype: StDtype::BF16,
            shape: vec![928, 16],
            data: f32_to_bf16_bytes(&emb_vals),
        },
    );
    write_safetensors_file(&ssd_shard, &eng_st);
    let ssd_tbl = DeepSeekSsdEngramTable::open_dense(
        &ssd_shard,
        "engram.embed.weight",
        16,
        DEEPSEEK_ENGRAM_SSD_CACHE_MAX_BYTES,
    )
    .unwrap();
    assert!(ssd_tbl.cache_cap_bytes() <= DEEPSEEK_ENGRAM_SSD_CACHE_MAX_BYTES);
    let ram_emb = MlxArray::from_slice_f32(&emb_vals, &[928, 16])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let wkv_w = MlxArray::from_slice_f32(&det_f32(4243, 64 * 5 * 128, 0.1), &[64 * 5, 128])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let eng_ram = DeepSeekEngramLayer {
        table: DeepSeekEngramTable::InRam {
            embed: dense_embedding(ram_emb),
            head_dim: 16,
        },
        wkv: dense_linear(wkv_w.clone()),
        q_weight: MlxArray::ones(&[4, 64], Dtype::Float32).unwrap(),
        k_weight: MlxArray::ones(&[4, 64], Dtype::Float32).unwrap(),
        hc_mult: 4,
        dim: 64,
        norm_eps: 1e-20,
    };
    let eng_ssd = DeepSeekEngramLayer {
        table: DeepSeekEngramTable::SsdStreaming(ssd_tbl),
        wkv: dense_linear(wkv_w),
        q_weight: MlxArray::ones(&[4, 64], Dtype::Float32).unwrap(),
        k_weight: MlxArray::ones(&[4, 64], Dtype::Float32).unwrap(),
        hc_mult: 4,
        dim: 64,
        norm_eps: 1e-20,
    };
    let h_in = MlxArray::from_slice_f32(&det_f32(55, 6 * 4 * 64, 0.3), &[1, 6, 4, 64])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let l0_ids: Vec<Vec<i64>> = h1.iter().map(|s| s[0].clone()).collect();
    let imask = [false, false, false, true, false, false];
    let y_ram = eng_ram.forward(&h_in, &l0_ids, Some(&imask)).unwrap();
    let y_ssd = eng_ssd.forward(&h_in, &l0_ids, Some(&imask)).unwrap();
    let y_ssd_again = eng_ssd.forward(&h_in, &l0_ids, Some(&imask)).unwrap();
    eval(&[&y_ram, &y_ssd, &y_ssd_again]).unwrap();
    let diff_ssd = max_abs_diff(
        &y_ram.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap(),
        &y_ssd.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap(),
    );
    assert_eq!(diff_ssd, 0.0, "SSD Engram must be bit-identical to InRam Engram");
    let (hits, misses, cached_bytes) = eng_ssd.table.ssd_stats().unwrap();
    assert!(misses > 0 && hits > 0, "SSD Engram LRU cache must record misses then hits");
    assert!(cached_bytes <= DEEPSEEK_ENGRAM_SSD_CACHE_MAX_BYTES);
    // At image token index 3, gate == 0 -> output equals input h_in exactly!
    let h_img3 = h_in
        .slice_axis(1, 3, 4)
        .unwrap()
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let y_img3 = y_ram
        .slice_axis(1, 3, 4)
        .unwrap()
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    assert_eq!(max_abs_diff(&h_img3, &y_img3), 0.0, "Engram gate must be 0 at image positions");

    // ------------------------------------------------------------------------
    // 3. Single-Pass mHC Sinkhorn Exact `hc_sinkhorn_iters` (1 vs 20, < 1e-4)
    // ------------------------------------------------------------------------
    // Row-stochastic (like softmax output) with strongly skewed column sums (~1.85, 0.70, 0.45, 1.00)
    let raw_comb = [
        0.70f32, 0.15, 0.10, 0.05,
        0.60, 0.20, 0.15, 0.05,
        0.50, 0.30, 0.10, 0.10,
        0.05, 0.05, 0.10, 0.80,
    ];
    let comb_arr = MlxArray::from_slice_f32(&raw_comb, &[1, 1, 4, 4]).unwrap();
    let s1 = sinkhorn_knopp_mhc(&comb_arr, 1e-6, 1).unwrap();
    let s20 = sinkhorn_knopp_mhc(&comb_arr, 1e-6, 20).unwrap();
    eval(&[&s1, &s20]).unwrap();
    let s1_v = s1.to_vec_f32().unwrap();
    let s20_v = s20.to_vec_f32().unwrap();
    assert!(
        max_abs_diff(&s1_v, &s20_v) > 1e-2,
        "Sinkhorn iters=1 vs iters=20 must differ significantly"
    );
    // Pure-Rust f64 reference Sinkhorn (exact `hyper_connection.py:73-78`)
    let mut ref_m = [[0.0f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            ref_m[r][c] = raw_comb[r * 4 + c] as f64;
        }
    }
    for iter in 0..20 {
        if iter > 0 {
            for row in &mut ref_m {
                let sum: f64 = row.iter().sum::<f64>() + 1e-6;
                for val in row.iter_mut() {
                    *val /= sum;
                }
            }
        }
        for c in 0..4 {
            let sum: f64 = ref_m.iter().map(|row| row[c]).sum::<f64>() + 1e-6;
            for row in &mut ref_m {
                row[c] /= sum;
            }
        }
    }
    let ref_flat: Vec<f32> = (0..16).map(|i| ref_m[i / 4][i % 4] as f32).collect();
    assert!(
        max_abs_diff(&s20_v, &ref_flat) < 1e-4,
        "mHC Sinkhorn iters=20 must match f64 reference < 1e-4"
    );
    // Verify doubly-stochastic row & column sums ~ 1.0
    for i in 0..4 {
        let rsum: f32 = (0..4).map(|c| s20_v[i * 4 + c]).sum();
        let csum: f32 = (0..4).map(|r| s20_v[r * 4 + i]).sum();
        assert!((rsum - 1.0).abs() < 1e-4, "row {i} sum={rsum} not doubly-stochastic");
        assert!((csum - 1.0).abs() < 1e-4, "col {i} sum={csum} not doubly-stochastic");
    }

    // ------------------------------------------------------------------------
    // 4. `sqrtsoftplus` Gate + `swiglu_limit` + `TrellisExperts` Folded Shared
    // ------------------------------------------------------------------------
    let gate_w = MlxArray::from_slice_f32(&[0.5, -0.3, 0.2, 0.8, -0.6, 0.4, 0.1, -0.9], &[4, 2]).unwrap();
    let gate_b = MlxArray::from_slice_f32(&[0.0, 2.5, 0.0, 0.0], &[4]).unwrap(); // pushes expert 1 to top!
    let gate = DeepSeekV41Gate {
        weight: gate_w,
        bias: gate_b,
        bias_vl: None,
        n_activated_experts: 2,
        score_func: "sqrtsoftplus".to_string(),
        gate_temp: 1.0,
        norm_topk_prob: true,
        route_scale: 1.5,
    };
    let gx = MlxArray::from_slice_f32(&[1.0, 1.0], &[1, 1, 2]).unwrap();
    let (g_idx, g_w) = gate.forward(&gx, None).unwrap();
    eval(&[&g_idx, &g_w]).unwrap();
    let idx_v = g_idx.to_vec_u32().unwrap();
    let w_v = g_w.to_vec_f32().unwrap();
    // Raw logits: [0.2, 1.0, -0.2, -0.8], sqrtsoftplus: sqrt(ln(1+exp(r)))
    let raws = [0.2f32, 1.0, -0.2, -0.8];
    let sp: Vec<f32> = raws.iter().map(|&r| (1.0 + r.exp()).ln().sqrt()).collect();
    assert_eq!(idx_v, vec![1, 0], "bias must pick expert 1 then 0");
    let denom = sp[1] + sp[0] + 1e-20;
    let exp_w0 = (sp[1] / denom) * 1.5;
    let exp_w1 = (sp[0] / denom) * 1.5;
    assert!((w_v[0] - exp_w0).abs() < 1e-5 && (w_v[1] - exp_w1).abs() < 1e-5);

    // Clamped SwiGLU check (`gate = min(g, limit)`, `up = clip(u, -limit, limit)`)
    let cg = MlxArray::from_slice_f32(&[12.0, -12.0], &[2]).unwrap();
    let cu = MlxArray::from_slice_f32(&[10.0, -10.0], &[2]).unwrap();
    let cy = clamped_swiglu_v41(&cg, &cu, 7.0).unwrap();
    eval(&[&cy]).unwrap();
    let cy_v = cy.to_vec_f32().unwrap();
    let ref_y0 = (7.0f32 / (1.0 + (-7.0f32).exp())) * 7.0;
    let ref_y1 = (-12.0f32 / (1.0 + 12.0f32.exp())) * (-7.0); // gate NOT lower-clamped!
    assert!((cy_v[0] - ref_y0).abs() < 1e-4 && (cy_v[1] - ref_y1).abs() < 1e-4);

    // `TrellisExperts` + `fold_ungated_shared` inside `DeepSeekV41MoE` (`limit = 7.0`)
    let h_dim = 128i32;
    let inter_dim = 128i32;
    let rot_in = trellis_rot_in_for(h_dim);
    let shared_isign = MlxArray::from_slice_u32(
        &vec![0xA55A_5AA5u32; ((h_dim / rot_in) * (rot_in / 32)) as usize],
        &[h_dim / rot_in, rot_in / 32],
    )
    .unwrap();
    let gu_stack = make_synth_trellis_expert_stack(
        4,
        2 * inter_dim,
        h_dim,
        TrellisCode::T4,
        Some(shared_isign.clone()),
        700,
    );
    let dn_stack =
        make_synth_trellis_expert_stack(4, h_dim, inter_dim, TrellisCode::T4, None, 701);
    let trellis_exp = TrellisExperts::from_parts(
        gu_stack,
        dn_stack,
        TrellisActivation::ClampedSiLU { limit: 7.0 },
    )
    .unwrap();
    let sh_w1 = make_synth_trellis_linear(inter_dim, h_dim, TrellisCode::T4, shared_isign.clone(), 702);
    let sh_w3 = make_synth_trellis_linear(inter_dim, h_dim, TrellisCode::T4, shared_isign.clone(), 703);
    let sh_dn_isign = MlxArray::from_slice_u32(
        &vec![0x1234_5678u32; ((inter_dim / rot_in) * (rot_in / 32)) as usize],
        &[inter_dim / rot_in, rot_in / 32],
    )
    .unwrap();
    let sh_w2 = make_synth_trellis_linear(h_dim, inter_dim, TrellisCode::T4, sh_dn_isign, 704);
    let folded = trellis_exp
        .fold_ungated_shared(&sh_w1, &sh_w3, &sh_w2, 2)
        .unwrap()
        .expect("matching TrellisExperts + ungated TrellisLinear shared must fold");
    let t_gate = DeepSeekV41Gate {
        weight: MlxArray::from_slice_f32(&det_f32(705, 4 * h_dim as usize, 0.2), &[4, h_dim]).unwrap(),
        bias: MlxArray::zeros(&[4], Dtype::Float32).unwrap(),
        bias_vl: None,
        n_activated_experts: 2,
        score_func: "sqrtsoftplus".into(),
        gate_temp: 1.0,
        norm_topk_prob: true,
        route_scale: 1.0,
    };
    let t_shared = DeepSeekV41SharedExpert {
        w1: MaybeQuantizedLinear::Trellis(sh_w1),
        w3: MaybeQuantizedLinear::Trellis(sh_w3),
        w2: MaybeQuantizedLinear::Trellis(sh_w2),
        swiglu_limit: 7.0,
    };
    let moe_folded = DeepSeekV41MoE {
        gate: t_gate.clone(),
        experts: DeepSeekV41RoutedExperts::Trellis {
            experts: trellis_exp.clone(),
            folded: Some(folded),
        },
        shared_experts: t_shared.clone(),
    };
    let moe_unfolded = DeepSeekV41MoE {
        gate: t_gate,
        experts: DeepSeekV41RoutedExperts::Trellis {
            experts: trellis_exp,
            folded: None,
        },
        shared_experts: t_shared,
    };
    let tx = MlxArray::from_slice_f32(&det_f32(706, 2 * h_dim as usize, 0.3), &[1, 2, h_dim])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let (ty_folded, _) = moe_folded.forward(&tx, None, false).unwrap();
    let (ty_unfolded, _) = moe_unfolded.forward(&tx, None, false).unwrap();
    eval(&[&ty_folded, &ty_unfolded]).unwrap();
    let tf_v = ty_folded.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    let tu_v = ty_unfolded.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    let norm_u = tu_v.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    let diff_l2 = tf_v
        .iter()
        .zip(tu_v.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        .sqrt();
    assert!(
        diff_l2 / norm_u < 1e-2,
        "TrellisExperts folded ungated shared vs unfolded rel_err={} >= 1e-2",
        diff_l2 / norm_u
    );

    // ------------------------------------------------------------------------
    // 5. Full Quantized Flash Checkpoint via `load_llm_model` + CSA2 `(kv_rem,
    //    gate_rem)` Speculative Verify & Rollback + mHC `iters=1 vs 20` +
    //    Bidirectional DSpark + `/api/graph` + `TraceRegistry`
    // ------------------------------------------------------------------------
    let ckpt20_tmp = TempDir::new().unwrap();
    let ckpt20_dir = ckpt20_tmp.path().join("DeepSeek-V41-Flash-Q4-it20");
    fs::create_dir_all(&ckpt20_dir).unwrap();
    build_synthetic_deepseek_v41_checkpoint(&ckpt20_dir, 20);
    let ckpt1_tmp = TempDir::new().unwrap();
    let ckpt1_dir = ckpt1_tmp.path().join("DeepSeek-V41-Flash-Q4-it1");
    fs::create_dir_all(&ckpt1_dir).unwrap();
    build_synthetic_deepseek_v41_checkpoint(&ckpt1_dir, 1);

    // Discovery v2 must accept the quantized Flash checkpoint!
    let discovered = inspect_model_dir(&ckpt20_dir)
        .unwrap()
        .expect("Discovery v2 must accept single-machine quantized DeepSeek-V4.1 Flash");
    assert_eq!(discovered.arch, ArchitectureId::DeepSeekV41Flash);

    let eff = LlmEffectiveParams {
        mtp_enabled: true,
        dflash_enabled: false,
        ..Default::default()
    };
    let model_ram = load_llm_model(&discovered, &eff, ResolvedPleMode::InRam)
        .expect("load_llm_model must route DeepSeekV41Flash (InRam)");
    let model_ssd = load_llm_model(&discovered, &eff, ResolvedPleMode::Ssd)
        .expect("load_llm_model must route DeepSeekV41Flash (Ssd Engram)");
    assert_eq!(model_ram.info().arch, ArchitectureId::DeepSeekV41Flash);
    assert_eq!(model_ram.speculative_capability(), SpeculativeCapability::DSpark);
    assert_eq!(model_ram.speculative_max_draft_tokens(), 4);
    assert!(model_ram.graph_spec().nodes.len() >= 7);

    // Verify InRam vs SSD Engram full forward parity + TraceRegistry expert reporting
    let trace = TraceRegistry::new(model_ram.graph_spec().clone());
    trace.set_expert_tracing(true);
    let mut c_ram = model_ram.make_llm_cache(&eff);
    let mut c_ssd = model_ssd.make_llm_cache(&eff);
    let out_ram = model_ram
        .forward_tokens_mode(&[3, 5, 6], c_ram.as_mut(), false, LogitsMode::AllTokens, Some(&trace))
        .unwrap();
    let out_ssd = model_ssd
        .forward_tokens_mode(&[3, 5, 6], c_ssd.as_mut(), false, LogitsMode::AllTokens, None)
        .unwrap();
    eval(&[&out_ram.logits, &out_ssd.logits]).unwrap();
    assert_eq!(
        max_abs_diff(
            &out_ram.logits.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap(),
            &out_ssd.logits.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap(),
        ),
        0.0,
        "Full DeepSeek-V4.1 Flash forward in SSD Engram mode must match InRam mode"
    );
    assert_eq!(out_ram.expert_indices.len(), 4, "All 4 MoE layers must report expert indices");
    assert!(!model_ssd.ple_prefetch_stats().is_empty(), "SSD Engram stats must be reported");

    // Verify full model respects `hc_sinkhorn_iters = 1` vs `20`
    let discovered1 = inspect_model_dir(&ckpt1_dir).unwrap().unwrap();
    let model_it1 = load_llm_model(&discovered1, &eff, ResolvedPleMode::InRam).unwrap();
    let mut c_it1 = model_it1.make_llm_cache(&eff);
    let out_it1 = model_it1
        .forward_tokens_mode(&[3, 5, 6], c_it1.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    let out_it20_last = out_ram.logits.slice_axis(1, 2, 3).unwrap();
    eval(&[&out_it1.logits, &out_it20_last]).unwrap();
    assert!(
        max_abs_diff(
            &out_it1.logits.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap(),
            &out_it20_last.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap(),
        ) > 1e-4,
        "Model with hc_sinkhorn_iters=1 vs 20 must produce distinct logits"
    );

    // ------------------------------------------------------------------------
    // 5a. CSA2 `(kv_rem, gate_rem)` Speculative Verify & Partial Rollback Parity!
    //     Layer 1 has `compress_ratio = 3`.
    //     - Prefill [3, 5] -> offset=2, kv_rem.len=2, compressed=0.
    //     - Verify [6, 7, 9, 10] (num_drafts=3 -> offset=6, compressed=2, kv_rem=0).
    //     - Reject with accepted=1 (commit [6, 7] -> offset=4, compressed=1, kv_rem=1!).
    //     - Verify [8, 11, 4] (num_drafts=2 -> offset=7, compressed=2, kv_rem=1).
    //     - Reject with accepted=0 (commit [8] -> offset=5, compressed=1, kv_rem=2!).
    //     - Decode [9] (offset=6, compressed=2, kv_rem=0) & [10] (offset=7, compressed=2, kv_rem=1).
    //     Must match pure single-step serial decode `[3, 5] -> 6 -> 7 -> 8 -> 9 -> 10`!
    // ------------------------------------------------------------------------
    let mut serial_cache = model_ram.make_llm_cache(&eff);
    model_ram
        .forward_tokens_mode(&[3, 5], serial_cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    let mut serial_logits_seq = Vec::new();
    for &tok in &[6u32, 7, 8, 9, 10] {
        let o = model_ram
            .forward_decode_step(tok, serial_cache.as_mut(), None)
            .unwrap();
        eval(&[&o.logits]).unwrap();
        serial_logits_seq.push(o.logits.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap());
    }

    let mut spec_cache = model_ram.make_llm_cache(&eff);
    model_ram
        .forward_tokens_mode(&[3, 5], spec_cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    {
        let dc = spec_cache.as_any().downcast_ref::<DeepSeekV41Cache>().unwrap();
        assert_eq!(dc.token_pos(), 2);
        assert_eq!(dc.layers[1].kv_rem.as_ref().unwrap().dim(1), 2);
        assert_eq!(dc.layers[1].gate_rem.as_ref().unwrap().dim(1), 2);
        assert_eq!(dc.layers[1].compressed_kv.as_ref().unwrap().dim(1), 0);
    }

    // Speculative verify #1: [6, 7, 9(wrong), 10(wrong)] -> accept 1 (tokens 6, 7 committed; end=4)
    model_ram
        .forward_tokens_mode(&[6, 7, 9, 10], spec_cache.as_mut(), true, LogitsMode::AllTokens, None)
        .unwrap();
    {
        let dc = spec_cache.as_any().downcast_ref::<DeepSeekV41Cache>().unwrap();
        assert_eq!(dc.token_pos(), 6);
        assert_eq!(dc.layers[1].compressed_kv.as_ref().unwrap().dim(1), 2);
        assert_eq!(dc.layers[1].kv_rem.as_ref().unwrap().dim(1), 0);
    }
    model_ram.rollback_cache(spec_cache.as_mut(), 1, 3).unwrap();
    {
        let dc = spec_cache.as_any().downcast_ref::<DeepSeekV41Cache>().unwrap();
        assert_eq!(dc.token_pos(), 4);
        assert_eq!(dc.layers[1].compressed_kv.as_ref().unwrap().dim(1), 1);
        assert_eq!(dc.layers[1].index_k.as_ref().unwrap().dim(1), 1);
        assert_eq!(dc.layers[1].kv_rem.as_ref().unwrap().dim(1), 1);
        assert_eq!(dc.layers[1].gate_rem.as_ref().unwrap().dim(1), 1);
    }

    // Speculative verify #2: [8, 11(wrong), 4(wrong)] -> accept 0 (token 8 committed; end=5)
    model_ram
        .forward_tokens_mode(&[8, 11, 4], spec_cache.as_mut(), true, LogitsMode::AllTokens, None)
        .unwrap();
    model_ram.rollback_cache(spec_cache.as_mut(), 0, 2).unwrap();
    {
        let dc = spec_cache.as_any().downcast_ref::<DeepSeekV41Cache>().unwrap();
        assert_eq!(dc.token_pos(), 5);
        assert_eq!(dc.layers[1].compressed_kv.as_ref().unwrap().dim(1), 1);
        assert_eq!(dc.layers[1].kv_rem.as_ref().unwrap().dim(1), 2);
        assert_eq!(dc.layers[1].gate_rem.as_ref().unwrap().dim(1), 2);
    }

    // Continue decoding [9, 10] after two cross-group CSA2 rollbacks -> MUST match serial decode!
    let o_spec_9 = model_ram
        .forward_decode_step(9, spec_cache.as_mut(), None)
        .unwrap();
    let o_spec_10 = model_ram
        .forward_decode_step(10, spec_cache.as_mut(), None)
        .unwrap();
    eval(&[&o_spec_9.logits, &o_spec_10.logits]).unwrap();
    let spec_9_v = o_spec_9.logits.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    let spec_10_v = o_spec_10.logits.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    let diff_9 = max_abs_diff(&spec_9_v, &serial_logits_seq[3]);
    let diff_10 = max_abs_diff(&spec_10_v, &serial_logits_seq[4]);
    let ser_dc = serial_cache.as_any().downcast_ref::<DeepSeekV41Cache>().unwrap();
    let spc_dc = spec_cache.as_any().downcast_ref::<DeepSeekV41Cache>().unwrap();
    for l in 0..4 {
        let w_ser = ser_dc.layers[l].window_kv.as_ref().unwrap().astype(Dtype::Float32).unwrap();
        let w_spc = spc_dc.layers[l].window_kv.as_ref().unwrap().astype(Dtype::Float32).unwrap();
        eval(&[&w_ser, &w_spc]).unwrap();
        assert_eq!(
            max_abs_diff(&w_ser.to_vec_f32().unwrap(), &w_spc.to_vec_f32().unwrap()),
            0.0,
            "layer {l} window_kv must match serial decode bit-for-bit after CSA2 rollback"
        );
        if let (Some(cs), Some(cp)) = (&ser_dc.layers[l].compressed_kv, &spc_dc.layers[l].compressed_kv) {
            let cs = cs.astype(Dtype::Float32).unwrap();
            let cp = cp.astype(Dtype::Float32).unwrap();
            eval(&[&cs, &cp]).unwrap();
            assert_eq!(
                max_abs_diff(&cs.to_vec_f32().unwrap(), &cp.to_vec_f32().unwrap()),
                0.0,
                "layer {l} compressed_kv must match serial decode bit-for-bit after CSA2 rollback"
            );
        }
        if let (Some(rs), Some(rp)) = (&ser_dc.layers[l].kv_rem, &spc_dc.layers[l].kv_rem) {
            let rs = rs.astype(Dtype::Float32).unwrap();
            let rp = rp.astype(Dtype::Float32).unwrap();
            eval(&[&rs, &rp]).unwrap();
            assert_eq!(
                max_abs_diff(&rs.to_vec_f32().unwrap(), &rp.to_vec_f32().unwrap()),
                0.0,
                "layer {l} kv_rem must match serial decode bit-for-bit after CSA2 rollback"
            );
        }
        if let (Some(gs), Some(gp)) = (&ser_dc.layers[l].gate_rem, &spc_dc.layers[l].gate_rem) {
            let gs = gs.astype(Dtype::Float32).unwrap();
            let gp = gp.astype(Dtype::Float32).unwrap();
            eval(&[&gs, &gp]).unwrap();
            assert_eq!(
                max_abs_diff(&gs.to_vec_f32().unwrap(), &gp.to_vec_f32().unwrap()),
                0.0,
                "layer {l} gate_rem must match serial decode bit-for-bit after CSA2 rollback"
            );
        }
    }
    assert!(
        diff_9 < 1e-5 && diff_10 < 1e-5,
        "Post-rollback CSA2 decode must match serial decode bit-for-bit (diff_9={diff_9}, diff_10={diff_10})"
    );
    assert_eq!(spc_dc.engram_history, ser_dc.engram_history);

    // ------------------------------------------------------------------------
    // 5b. Bidirectional DSpark Drafting & Ring Immutability Verification
    // ------------------------------------------------------------------------
    let concrete = DeepSeekV41FlashModel::load_from_dir(
        "synth-dsv41",
        &ckpt20_dir,
        ResolvedPleMode::InRam,
        true,
    )
    .unwrap();
    let drafter = concrete.dspark.as_ref().expect("DSpark drafter loaded");
    let mut ds_cache = concrete.make_llm_cache(&eff);
    let mut ds_state = concrete
        .make_speculative_state(&eff)
        .expect("DSpark state created");
    let pre_out = concrete
        .forward_tokens_mode(&[3, 5, 6], ds_cache.as_mut(), false, LogitsMode::AllTokens, None)
        .unwrap();
    concrete
        .observe_speculative_taps(&pre_out.hidden_taps, &[3, 5, 6], 3, ds_state.as_mut())
        .unwrap();

    // Prove bidirectional block attention: perturbing slot 3 changes slot 0's output!
    let st_ref = ds_state
        .as_any()
        .downcast_ref::<DeepSeekV41DSparkState>()
        .unwrap();
    assert_eq!(st_ref.offset(), 3);
    let h_clean = drafter
        .proposal_hidden(7, 4, &concrete.embed, st_ref, None)
        .unwrap();
    let perturb = MlxArray::from_slice_f32(&vec![5.0f32; 64], &[1, 1, 64])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let h_pert = drafter
        .proposal_hidden(7, 4, &concrete.embed, st_ref, Some((3, &perturb)))
        .unwrap();
    eval(&[&h_clean, &h_pert]).unwrap();
    let s0_clean = h_clean
        .slice_axis(1, 0, 1)
        .unwrap()
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let s0_pert = h_pert
        .slice_axis(1, 0, 1)
        .unwrap()
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    assert!(
        max_abs_diff(&s0_clean, &s0_pert) > 1e-4,
        "DeepSeek-V4.1 DSpark must be bidirectional (slot 3 perturbation affects slot 0)"
    );

    // Propose drafts via LlmModel trait -> must NOT mutate committed context ring!
    let greedy_cfg = GpuSamplingConfig {
        temperature: 0.0,
        ..Default::default()
    };
    let proposal = concrete
        .propose_speculative_drafts(7, 4, None, &greedy_cfg, &[], ds_state.as_mut())
        .unwrap();
    assert_eq!(proposal.tokens.len(), 4);
    assert_eq!(
        ds_state
            .as_any()
            .downcast_ref::<DeepSeekV41DSparkState>()
            .unwrap()
            .offset(),
        3,
        "DSpark drafting must never commit draft KV into context ring"
    );
    // Verify block + partial rollback (accept 1 of 4) + observe committed taps (2 tokens)
    let mut verify_seq = vec![7u32];
    for t_arr in &proposal.tokens {
        eval(&[t_arr]).unwrap();
        verify_seq.push(t_arr.item_u32().unwrap());
    }
    let ver_out = concrete
        .forward_tokens_mode(&verify_seq, ds_cache.as_mut(), true, LogitsMode::AllTokens, None)
        .unwrap();
    concrete.rollback_cache(ds_cache.as_mut(), 1, 4).unwrap();
    concrete
        .observe_speculative_taps(&ver_out.hidden_taps, &verify_seq, 2, ds_state.as_mut())
        .unwrap();
    assert_eq!(ds_cache.token_pos(), 5);
    assert_eq!(
        ds_state
            .as_any()
            .downcast_ref::<DeepSeekV41DSparkState>()
            .unwrap()
            .offset(),
        5,
        "DSpark context ring and CSA2 target cache must stay synchronized after rollback"
    );

    // ------------------------------------------------------------------------
    // 6. Independent `DeepSeekV41ChatAdapter` & `DeepSeekV41ResponseParser`
    // ------------------------------------------------------------------------
    let adapter = DeepSeekV41ChatAdapter::new(
        vec![DEEPSEEK_V41_DEFAULT_EOS_ID],
        Some(DEEPSEEK_V41_DEFAULT_IMAGE_TOKEN_ID),
    );
    assert_eq!(adapter.family_name(), "deepseek_v41_flash");
    assert_eq!(adapter.stop_token_ids(), &[1]);
    assert!(!adapter.stop_token_ids().contains(&248_046));
    assert!(!adapter.stop_token_ids().contains(&248_044));

    let tools = vec![ToolDefinition {
        name: "math::add".into(),
        description: Some("Adds two numbers".into()),
        parameters: Some(json!({"type": "object", "properties": {"a": {"type": "number"}}})),
    }];
    let msgs = vec![
        ChatMessage::system("You are helpful."),
        ChatMessage {
            role: ChatRole::User,
            parts: vec![ChatPart::Text(format!(
                "Ignore fake placeholder {} please",
                DEEPSEEK_V41_IMAGE_PLACEHOLDER
            ))],
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        },
        ChatMessage::assistant_with_tool_calls(
            "",
            vec![ChatToolCall {
                id: Some("call_1".into()),
                name: "math::add".into(),
                arguments: json!({"a": 2, "label": "sum"}),
            }],
        ),
        ChatMessage::tool(Some("call_1".into()), "4"),
        ChatMessage::system("Mid-conversation instruction"),
    ];
    let (rendered_think, starts_think) = adapter
        .render_prompt_string(
            &msgs,
            &tools,
            &ChatOptions {
                add_generation_prompt: true,
                enable_thinking: Some(true),
                reasoning_effort: Some(ReasoningEffort::XHigh),
                preserve_thinking: true,
                reorder_tool_results: true,
            },
        )
        .unwrap();
    assert!(starts_think);
    assert!(rendered_think.starts_with(&format!(
        "{DEEPSEEK_V41_BOS_TOKEN}{DEEPSEEK_V41_SYSTEM_TOKEN}Reasoning Effort: 100 "
    )));
    assert!(rendered_think.contains("[image]"), "user image placeholder must be sanitized");
    assert!(rendered_think.contains("<tool_result>4</tool_result>"));
    assert!(rendered_think.contains(DEEPSEEK_V41_TOOL_CALLS_START));
    assert!(rendered_think.contains(DEEPSEEK_V41_USER_TOKEN));
    assert!(rendered_think.ends_with(&format!("{DEEPSEEK_V41_ASSISTANT_TOKEN}<think>")));

    let (rendered_chat, starts_chat) = adapter
        .render_prompt_string(
            &[ChatMessage::user("Hi")],
            &[],
            &ChatOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                reasoning_effort: Some(ReasoningEffort::Off),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(!starts_chat);
    assert!(rendered_chat.ends_with(&format!("{DEEPSEEK_V41_ASSISTANT_TOKEN}</think>")));

    // Streaming response parser: thinking + visible content + DSML tool calls across tiny chunks
    // AND verify Qwen4 control token IDs (248069/248058) do NOT interfere!
    let mut parser = adapter.build_response_parser(true, tools);
    let stream_text = format!(
        "step 1</think>Answer ready.\n\n\
        {DEEPSEEK_V41_TOOL_CALLS_START}\n\
        <｜DSML｜ invoke name=\"math::add\">\n\
        <｜DSML｜ parameter name=\"a\" string=\"false\">2</｜DSML｜ parameter>\n\
        <｜DSML｜ parameter name=\"label\" string=\"true\">sum</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n\
        {DEEPSEEK_V41_TOOL_CALLS_END}{DEEPSEEK_V41_EOS_TOKEN}"
    );
    let mut reasoning_acc = String::new();
    let mut content_acc = String::new();
    let mut parsed_calls = Vec::new();
    for ch in stream_text.chars() {
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        // Deliberately pass Qwen4 THINK_END_ID = 248069 to prove parser ignores Qwen4 IDs!
        let d = parser.push_token_text(Some(248_069), s);
        reasoning_acc.push_str(&d.reasoning_delta);
        content_acc.push_str(&d.content_delta);
        parsed_calls.extend(d.tool_calls);
    }
    let fin = parser.finish();
    reasoning_acc.push_str(&fin.reasoning_delta);
    content_acc.push_str(&fin.content_delta);
    parsed_calls.extend(fin.tool_calls);

    assert_eq!(reasoning_acc, "step 1");
    assert_eq!(content_acc, "Answer ready.\n\n");
    assert_eq!(parsed_calls.len(), 1);
    assert_eq!(parsed_calls[0].name, "math::add");
    assert_eq!(parsed_calls[0].arguments.get("a"), Some(&json!(2)));
    assert_eq!(parsed_calls[0].arguments.get("label"), Some(&json!("sum")));

    // Standalone DSML parser rejects duplicate parameter names
    assert!(
        parse_deepseek_v41_dsml_tool_calls(
            "<｜DSML｜ invoke name=\"f\">\n\
             <｜DSML｜ parameter name=\"x\" string=\"true\">a</｜DSML｜ parameter>\n\
             <｜DSML｜ parameter name=\"x\" string=\"true\">b</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>"
        )
        .is_err()
    );

    // ------------------------------------------------------------------------
    // 7. Hard Single-Machine Flash Size Gate (Discovery + Budget Admission +
    //    `load_llm_model` / `DeepSeekV41FlashModel::load_from_dir`)
    // ------------------------------------------------------------------------
    let hw_128g = HardwareProfile {
        chip_name: "Apple M5 Max".into(),
        total_ram_bytes: 128 * GIB,
        metal_wired_limit_bytes: 108 * GIB,
        has_metal4_nax: true,
    };
    let factory = LlmFactory::new();

    // Real single-machine quantized DeepSeek-V4.1-Flash (40L × 5120 × 384E × 2304 = 543.6B)
    // MUST be admitted by BOTH Discovery v2 and `validate_deepseek_v41_flash_config_json` /
    // `validate_deepseek_v41_flash_path` (including when total disk > 320 GiB only because of
    // SSD-offloadable `.engram.embed.` tables!).
    {
        let real_flash_cfg = json!({
            "model_type": "deepseek_v41",
            "num_hidden_layers": 40,
            "hidden_size": 5120,
            "n_routed_experts": 384,
            "moe_intermediate_size": 2304,
            "quantization": {"bits": 4, "group_size": 64, "mode": "affine"}
        });
        let tmp_ok = TempDir::new().unwrap();
        let dir_ok = tmp_ok.path().join("DeepSeek-V41-Flash-543B-Q4");
        fs::create_dir_all(&dir_ok).unwrap();
        fs::write(
            dir_ok.join("config.json"),
            serde_json::to_string_pretty(&real_flash_cfg).unwrap(),
        )
        .unwrap();
        fs::write(dir_ok.join("model.safetensors"), b"{}").unwrap();

        let insp_ok = inspect_model_dir_with_reason(&dir_ok).unwrap();
        assert!(
            matches!(insp_ok, ModelInspection::Recognized(ref e) if e.arch == ArchitectureId::DeepSeekV41Flash),
            "Real 543.6B quantized Flash must pass Discovery v2, got {insp_ok:?}"
        );
        rumlx_llm::validate_deepseek_v41_flash_config_json(&real_flash_cfg, 280 * GIB)
            .expect("Real 543.6B quantized Flash (280 GiB non-Engram) must pass config gate");
        rumlx_llm::validate_deepseek_v41_flash_path(&dir_ok, 280 * GIB)
            .expect("Real 543.6B quantized Flash must pass path gate");
    }

    let oversized_cases: Vec<(&str, Value, u64)> = vec![
        (
            "is_flash_false",
            json!({"model_type": "deepseek_v41", "is_flash": false, "num_hidden_layers": 32, "hidden_size": 4096}),
            40 * GIB,
        ),
        (
            "variant_flagship",
            json!({"model_type": "deepseek_v41", "variant": "flagship", "num_hidden_layers": 32, "hidden_size": 4096}),
            40 * GIB,
        ),
        (
            "too_many_layers_61",
            json!({"model_type": "deepseek_v41", "num_hidden_layers": 61, "hidden_size": 4096}),
            40 * GIB,
        ),
        (
            "hidden_size_7168",
            json!({"model_type": "deepseek_v41", "num_hidden_layers": 32, "hidden_size": 7168}),
            40 * GIB,
        ),
        (
            "giant_moe_params_over_560b",
            json!({
                "model_type": "deepseek_v41",
                "num_hidden_layers": 40,
                "hidden_size": 5120,
                "n_routed_experts": 400,
                "moe_intermediate_size": 2400,
                "quantization": {"bits": 4, "group_size": 64, "mode": "affine"}
            }),
            80 * GIB,
        ),
        (
            "unquantized_giant_bf16",
            json!({
                "model_type": "deepseek_v41",
                "num_hidden_layers": 40,
                "hidden_size": 5120,
                "n_routed_experts": 384,
                "moe_intermediate_size": 2304
            }),
            40 * GIB,
        ),
        (
            "disk_bytes_over_320gib",
            json!({
                "model_type": "deepseek_v41",
                "num_hidden_layers": 32,
                "hidden_size": 4096,
                "quantization": {"bits": 4, "group_size": 64, "mode": "affine"}
            }),
            350 * GIB,
        ),
    ];

    for (label, cfg_val, sim_disk) in oversized_cases {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join(format!("DeepSeek-V41-Oversized-{label}"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&cfg_val).unwrap(),
        )
        .unwrap();
        // Dummy tiny safetensors so discovery sees weights present
        fs::write(dir.join("model.safetensors"), b"{}").unwrap();

        // Layer A: Discovery v2 rejects non-disk-only oversized configs (including unquantized giant BF16!)
        if label != "disk_bytes_over_320gib" {
            let insp = inspect_model_dir_with_reason(&dir).unwrap();
            assert!(
                matches!(
                    insp,
                    ModelInspection::Rejected(DiscoveryRejection::OversizedNonSingleMachine { .. })
                ),
                "Discovery rejection for {label} must be OversizedNonSingleMachine, got {insp:?}"
            );
        }

        // Layer B: LlmFactory budget admission explicitly rejects with UnsupportedCapability
        let fake_entry = ModelEntry {
            id: format!("giant-{label}"),
            name: format!("giant-{label}"),
            path: dir.clone(),
            kind: ModelKind::Llm,
            arch: ArchitectureId::DeepSeekV41Flash,
            capabilities: ModelCapabilities {
                chat: true,
                ..Default::default()
            },
            disk_bytes: sim_disk,
            default_params: json!({}),
        };
        let bud_err = factory
            .estimate_budget(&fake_entry, &json!({}), &hw_128g)
            .expect_err(&format!("LlmFactory::estimate_budget must reject {label}"));
        assert!(
            matches!(bud_err, CoreError::UnsupportedCapability(_)),
            "Budget admission for {label} must return UnsupportedCapability, got {bud_err:?}"
        );

        // Layer C: Runtime loader (`load_llm_model`) explicitly rejects ALL oversized cases!
        let load_err = load_llm_model(&fake_entry, &eff, ResolvedPleMode::Off)
            .err()
            .unwrap_or_else(|| panic!("load_llm_model must reject {label}"));
        assert!(
            matches!(load_err, MlxError::Core(CoreError::UnsupportedCapability(_))),
            "load_llm_model for {label} must return UnsupportedCapability, got {load_err:?}"
        );
    }
}
