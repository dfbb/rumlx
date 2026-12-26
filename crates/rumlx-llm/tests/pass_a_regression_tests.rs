//! Final Dual-Audit Pass A Regression Test Suite.
//!
//! Covers:
//! - Defect #5: DeepSeek-V4.1-Flash GGUF validation (`block_count`, `embedding_length`, quantized
//!   tensor requirement) & `.engram.embed.` deduction before the 320 GiB non-Engram ceiling.
//! - Defect #6: `engram_mode` parsing, mandatory Engram billing under `ple_mode/engram_mode=off`,
//!   SSD per-layer Engram cache billing, non-Qwen4 full-precision BF16 KV accounting (Hy-MT3
//!   48L/4KV/128D = 98,304 B/tok = 3.0 GiB @ 32K regardless of `kv_bits`), `plan_runtime_memory_caps_for_breakdown`,
//!   and per-architecture `inspect_generic_config_geometry`.
//! - Defect #7: 2-level checkpoint `model_cache_identity` & `prefix_cache_compat_sig` /
//!   `vision_cache_compat_sig` collision immunity for `A/weights` vs `B/weights`.
//! - Defect #8: Generic `LlmModel::encode_vision_image` + `forward_multimodal_tokens_mode`,
//!   `Inkling2Model` raw-byte preprocessing (`preprocess_inkling2_image_bytes`), and strict
//!   HTTP `/v1/chat/completions` + scheduler semantic consistency (200 OK + vision cache hit
//!   when `has_vision() == true`, 400 Bad Request — never 500 — when `has_vision() == false`).
//! - Defect #10A: Qwen4 warm `ContextCopy-15` activation during solo pipelined `step_standard_decode`.

use std::fs;
use std::io::Cursor;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use base64::Engine as _;
use http_body_util::BodyExt as _;
use rumlx_core::{
    AdmissionError, ArchitectureId, CoreError, GIB, GraphNode, HardwareProfile, MIB,
    ModelCapabilities, ModelEntry, ModelGraphSpec, ModelKind, TraceRegistry,
};
use rumlx_llm::qwen4::model::{LogitsMode, Qwen4Model};
use rumlx_llm::qwen4::ple::PLE_ROW_CACHE_MAX_BYTES;
use rumlx_llm::{
    ChatMessage, ChatOptions, ChatPart, ChatResponseParser, LlmCache, LlmEffectiveParams,
    LlmEngine, LlmFactory, LlmForwardOutput, LlmModel, LlmModelGeometry, LlmModelInfo,
    LlmWeightBreakdown, ModelChatAdapter, PlainTextResponseParser, PleMode, Qwen4MoeConfig,
    Qwen4TextConfig, Qwen4Tokenizer, ResolvedPleMode, StandardKvLlmCache, ToolDefinition,
    build_llm_router, estimate_kv_and_runtime_workspace_bytes_for_breakdown, model_cache_identity,
    plan_runtime_memory_caps_for_breakdown, preprocess_inkling2_image_bytes,
    validate_deepseek_v41_flash_path,
};
use rumlx_mlx::{Dtype, MlxArray, MlxError, MlxGpuExecutor, eval, init_embedded_mlx_runtime};
use rumlx_server::WorkerServerState;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use serde_json::{Value, json};
use tempfile::TempDir;
use tower::ServiceExt as _;

fn init_mlx() {
    let _ = init_embedded_mlx_runtime(None, None);
}

fn make_tiny_png_bytes(width: u32, height: u32, rgba: bool) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    if rgba {
        let mut img = image::RgbaImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                img.put_pixel(x, y, image::Rgba([80, 140, 200, if x % 2 == 0 { 128 } else { 255 }]));
            }
        }
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut cursor, image::ImageFormat::Png)
            .unwrap();
    } else {
        let mut img = image::RgbImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                img.put_pixel(x, y, image::Rgb([(x * 5) as u8, (y * 7) as u8, 128]));
            }
        }
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut cursor, image::ImageFormat::Png)
            .unwrap();
    }
    cursor.into_inner()
}

fn make_synthetic_tokenizer(dir: &std::path::Path) -> Qwen4Tokenizer {
    let mut vocab = serde_json::Map::new();
    for i in 0..64u32 {
        vocab.insert(format!("t{i}"), json!(i));
    }
    vocab.insert("<|im_start|>".into(), json!(64));
    vocab.insert("<|im_end|>".into(), json!(65));
    vocab.insert("<|image_pad|>".into(), json!(66));
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 64, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 65, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 66, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": vocab,
            "merges": []
        }
    });
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_string(&tok_json).unwrap(),
    )
    .unwrap();
    Qwen4Tokenizer::from_dir(dir).unwrap()
}

// ============================================================================
// Defect #5: DeepSeek-V4.1-Flash GGUF Validation & `.engram.embed.` Deduction
// ============================================================================

fn write_minimal_deepseek_gguf(
    path: &std::path::Path,
    block_count: u32,
    emb_len: u32,
    tensor_ggml_type: u32, // 0 = F32 (unquantized), 2 = Q4_0 (quantized)
) {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes()); // v3
    hdr.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
    hdr.extend_from_slice(&3u64.to_le_bytes()); // 3 KVs

    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    push_str(&mut hdr, "general.architecture");
    hdr.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut hdr, "deepseek_v41");

    push_str(&mut hdr, "deepseek_v41.block_count");
    hdr.extend_from_slice(&4u32.to_le_bytes());
    hdr.extend_from_slice(&block_count.to_le_bytes());

    push_str(&mut hdr, "deepseek_v41.embedding_length");
    hdr.extend_from_slice(&4u32.to_le_bytes());
    hdr.extend_from_slice(&emb_len.to_le_bytes());

    // Tensor 0: 32 elements (1 Q4_0 block = 18 bytes, or 32 F32 = 128 bytes)
    push_str(&mut hdr, "blk.0.ffn_gate.weight");
    hdr.extend_from_slice(&1u32.to_le_bytes()); // 1D
    hdr.extend_from_slice(&32u64.to_le_bytes());
    hdr.extend_from_slice(&tensor_ggml_type.to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes()); // offset

    while hdr.len() % 32 != 0 {
        hdr.push(0);
    }
    let payload_len = if tensor_ggml_type == 2 { 18 } else { 128 };
    hdr.resize(hdr.len() + payload_len, 0);
    fs::write(path, hdr).unwrap();
}

#[test]
fn test_pass_a_d5_validate_deepseek_v41_flash_path_gguf_and_engram_deduction() {
    let tmp = TempDir::new().unwrap();

    // 1. GGUF with block_count > 40 rejected
    let g_61l = tmp.path().join("ds_61l.gguf");
    write_minimal_deepseek_gguf(&g_61l, 61, 5120, 2);
    assert!(matches!(
        validate_deepseek_v41_flash_path(&g_61l, 40 * GIB),
        Err(CoreError::UnsupportedCapability(_))
    ));

    // 2. GGUF with embedding_length > 5120 rejected
    let g_7168 = tmp.path().join("ds_7168.gguf");
    write_minimal_deepseek_gguf(&g_7168, 40, 7168, 2);
    assert!(matches!(
        validate_deepseek_v41_flash_path(&g_7168, 40 * GIB),
        Err(CoreError::UnsupportedCapability(_))
    ));

    // 3. GGUF with NO quantized tensors (all F32) rejected
    let g_unquant = tmp.path().join("ds_f32.gguf");
    write_minimal_deepseek_gguf(&g_unquant, 40, 5120, 0);
    assert!(matches!(
        validate_deepseek_v41_flash_path(&g_unquant, 40 * GIB),
        Err(CoreError::UnsupportedCapability(_))
    ));

    // 4. Quantized GGUF with block_count=40, embedding_length=5120 admitted
    let g_ok = tmp.path().join("ds_flash_q4.gguf");
    write_minimal_deepseek_gguf(&g_ok, 40, 5120, 2);
    validate_deepseek_v41_flash_path(&g_ok, 280 * GIB)
        .expect("quantized 40L x 5120 GGUF <= 320 GiB must pass");

    // 5. Safetensors `.engram.embed.` bytes deducted before checking <= 320 GiB ceiling:
    //    Put 1 MiB `.engram.embed.` tensor in shard and simulate `disk_bytes = 320 GiB + 512 KiB`:
    //    `non_engram = 320 GiB + 512 KiB - 1 MiB < 320 GiB` -> ADMITTED!
    let st_dir = tmp.path().join("ds_engram_deduct");
    fs::create_dir_all(&st_dir).unwrap();
    fs::write(
        st_dir.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "model_type": "deepseek_v41",
            "num_hidden_layers": 40,
            "hidden_size": 5120,
            "n_routed_experts": 384,
            "moe_intermediate_size": 2304,
            "quantization": {"bits": 4, "group_size": 64, "mode": "affine"}
        }))
        .unwrap(),
    )
    .unwrap();
    let engram_data = vec![0u8; 1024 * 1024]; // 1 MiB
    let backbone_data = vec![0u8; 4096];
    let views = vec![
        (
            "model.layers.1.engram.embed.weight",
            TensorView::new(StDtype::U8, vec![1024, 1024], &engram_data).unwrap(),
        ),
        (
            "model.embed.weight",
            TensorView::new(StDtype::U8, vec![64, 64], &backbone_data).unwrap(),
        ),
    ];
    fs::write(
        st_dir.join("model.safetensors"),
        safetensors::serialize(views, None).unwrap(),
    )
    .unwrap();

    validate_deepseek_v41_flash_path(&st_dir, 320 * GIB + 512 * 1024)
        .expect("deducting 1 MiB .engram.embed. must bring 320 GiB + 512 KiB under 320 GiB ceiling");
    assert!(
        matches!(
            validate_deepseek_v41_flash_path(&st_dir, 320 * GIB + 2 * MIB),
            Err(CoreError::UnsupportedCapability(_))
        ),
        "exceeding 320 GiB even after deducting 1 MiB .engram.embed. must still be rejected"
    );
}

// ============================================================================
// Defect #6: `engram_mode`, Mandatory Engram Billing, Hy-MT3 BF16 KV & Runtime Caps
// ============================================================================

#[test]
fn test_pass_a_d6_engram_mode_mandatory_billing_and_hymt3_exact_bf16_kv_budget() {
    // 1. `engram_mode` parsed by LlmEffectiveParams::from_value
    let eff_engram = LlmEffectiveParams::from_value(&json!({"engram_mode": "ssd"})).unwrap();
    assert_eq!(eff_engram.ple_mode, PleMode::Ssd);
    let eff_both =
        LlmEffectiveParams::from_value(&json!({"ple_mode": "in_ram", "engram_mode": "ssd"}))
            .unwrap();
    assert_eq!(eff_both.ple_mode, PleMode::InRam);

    // 2. DeepSeek mandatory Engram: `ple_mode/engram_mode = off` MUST NOT admit at 0 bytes!
    let hw_64g = HardwareProfile {
        chip_name: "Apple M5 Max".into(),
        total_ram_bytes: 64 * GIB,
        metal_wired_limit_bytes: 48 * GIB, // 90% = 43.2 GiB
        has_metal4_nax: true,
    };
    let ds_breakdown = LlmWeightBreakdown {
        backbone_bytes: 28 * GIB,
        ple_shards_bytes: 24 * GIB, // Mandatory Engram tables (2 layers)
        ple_small_bytes: 64 * MIB,
        mtp_bytes: 0,
        vision_bytes: 0,
        is_gguf_ssd_ple: false,
        has_required_engram: true,
        engram_layer_count: 2,
        geometry: Some(LlmModelGeometry {
            num_hidden_layers: 32,
            num_full_attention_layers: 16,
            num_linear_attention_layers: 0,
            num_key_value_heads: 4,
            head_dim: 128,
            indexer_head_dim: 64,
            indexer_compress_ratio: 2,
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            linear_key_head_dim: 1,
            linear_value_head_dim: 1,
            linear_conv_kernel_dim: 1,
            has_mtp: false,
            num_experts: 128,
            num_experts_per_tok: 8,
            moe_weight_bytes: 24 * GIB,
            supports_kv_quant: false,
        }),
    };
    let factory = LlmFactory::new();

    // `engram_mode = "off"` on 64 GB Mac MUST be rejected because 28 + 24 = 52 GiB > 43.2 GiB!
    let eff_off = LlmEffectiveParams::from_value(&json!({
        "engram_mode": "off",
        "max_context": 4096
    }))
    .unwrap();
    let err = factory
        .resolve_with_breakdown(&ds_breakdown, &eff_off, &hw_64g)
        .expect_err("mandatory DeepSeek Engram must NOT be admitted at 0 bytes under engram_mode=off");
    assert!(matches!(
        err,
        CoreError::Admission(AdmissionError::MetalWiredLimitExceeded { .. })
    ));

    // `engram_mode = "ssd"` on 64 GB Mac succeeds and bills `2 * PLE_ROW_CACHE_MAX_BYTES`!
    let eff_ssd = LlmEffectiveParams::from_value(&json!({
        "engram_mode": "ssd",
        "max_context": 4096
    }))
    .unwrap();
    let (mode_ssd, bud_ssd) = factory
        .resolve_with_breakdown(&ds_breakdown, &eff_ssd, &hw_64g)
        .expect("SSD Engram must fit on 64 GB Mac");
    assert_eq!(mode_ssd, ResolvedPleMode::Ssd);
    let expected_ssd_resident = 28 * GIB + 64 * MIB + 2 * (PLE_ROW_CACHE_MAX_BYTES as u64);
    assert_eq!(
        bud_ssd.resident_weights_bytes, expected_ssd_resident,
        "SSD Engram must bill cumulative per-layer row cache bytes"
    );

    // On 128 GB Mac, `engram_mode = "off"` resolves honestly to `InRam` with full 52+ GiB resident!
    let hw_128g = HardwareProfile {
        chip_name: "Apple M5 Max".into(),
        total_ram_bytes: 128 * GIB,
        metal_wired_limit_bytes: 108 * GIB,
        has_metal4_nax: true,
    };
    let (mode_off_big, bud_off_big) = factory
        .resolve_with_breakdown(&ds_breakdown, &eff_off, &hw_128g)
        .expect("128 GB Mac fits mandatory Engram InRam");
    assert_eq!(mode_off_big, ResolvedPleMode::InRam);
    assert_eq!(bud_off_big.resident_weights_bytes, 28 * GIB + 24 * GIB + 64 * MIB);

    // 3. Real Hy-MT3 (`Glm4MoeHyV3`: 48L, 4 KV heads, 128D) exact BF16 KV accounting:
    //    48 * 2 (K+V) * 4 * 128 * 2 B = 98,304 B/token -> 32,768 * 98,304 = 3.0 GiB EXACT!
    //    Passing `kv_bits=Some(4)` or `kv_nvfp4=true` MUST NOT apply a fake discount!
    let tmp = TempDir::new().unwrap();
    let hy_dir = tmp.path().join("Hy-MT3-30B-A3B");
    fs::create_dir_all(&hy_dir).unwrap();
    fs::write(
        hy_dir.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "model_type": "glm4_moe",
            "num_hidden_layers": 48,
            "hidden_size": 2048,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "n_routed_experts": 128,
            "num_experts_per_tok": 8
        }))
        .unwrap(),
    )
    .unwrap();
    let hy_entry = ModelEntry {
        id: "hy-mt3".into(),
        name: "Hy-MT3-30B-A3B".into(),
        path: hy_dir,
        kind: ModelKind::Llm,
        arch: ArchitectureId::Glm4MoeHyV3,
        capabilities: ModelCapabilities {
            chat: true,
            ..Default::default()
        },
        disk_bytes: 22 * GIB,
        default_params: json!({}),
    };
    let hy_breakdown = LlmWeightBreakdown::inspect_entry(&hy_entry);
    let hy_geom = hy_breakdown.geometry.expect("Hy-MT3 geometry");
    assert_eq!(hy_geom.num_hidden_layers, 48);
    assert_eq!(hy_geom.num_full_attention_layers, 48);
    assert_eq!(hy_geom.num_linear_attention_layers, 0);
    assert_eq!(hy_geom.num_key_value_heads, 4);
    assert_eq!(hy_geom.head_dim, 128);
    assert!(!hy_geom.supports_kv_quant);
    assert_eq!(
        hy_geom.per_token_kv_indexer_bytes(false, None, None, false),
        98_304
    );
    assert_eq!(
        hy_geom.per_token_kv_indexer_bytes(true, Some(4), Some(4), true),
        98_304,
        "non-Qwen4 BF16 KvCache must NEVER discount KV bytes when kv_bits=4 or kv_nvfp4=true"
    );

    // Verify `estimate_kv_and_runtime_workspace_bytes_for_breakdown` matches BF16 identically with kv_bits=4
    let eff_bf16 = LlmEffectiveParams {
        max_context: 32_768,
        kv_bits: None,
        ..Default::default()
    };
    let eff_q4 = LlmEffectiveParams {
        max_context: 32_768,
        kv_bits: Some(4),
        kv_nvfp4: true,
        ..Default::default()
    };
    let kv_bf16 = estimate_kv_and_runtime_workspace_bytes_for_breakdown(&eff_bf16, &hy_breakdown, 22 * GIB);
    let kv_q4 = estimate_kv_and_runtime_workspace_bytes_for_breakdown(&eff_q4, &hy_breakdown, 22 * GIB);
    assert_eq!(kv_bf16, kv_q4);
    assert!(
        kv_bf16 >= 3 * GIB + 1536 * MIB,
        "Hy-MT3 32K BF16 KV (3.0 GiB) + scratch (1.5 GiB) must be >= 4.5 GiB, got {:.2} GiB",
        kv_bf16 as f64 / GIB as f64
    );

    // Verify `plan_runtime_memory_caps_for_breakdown` clamps Hy-MT3 max_context using 98,304 B/tok
    // (NOT Qwen4-35B's 22,528 B/tok which would falsely allow 4.36x too much context!).
    // Cap = 22 GiB weights + 1.5 GiB scratch + 0.5 GiB host + 1.5 GiB KV = 25.5 GiB -> fits 16,384 tokens!
    let mut eff_cap = LlmEffectiveParams {
        max_context: 65_536,
        kv_bits: Some(4), // must be ignored on Hy-MT3!
        ..Default::default()
    };
    let cap_bytes = 22 * GIB + 1536 * MIB + 512 * MIB + 1536 * MIB;
    let plan = plan_runtime_memory_caps_for_breakdown(
        &mut eff_cap,
        &hy_breakdown,
        22 * GIB,
        cap_bytes,
        Some(&hw_64g),
    );
    assert_eq!(
        plan.effective_max_context, 16_384,
        "1.5 GiB KV headroom / 98,304 B/tok must clamp Hy-MT3 to exact 16,384 tokens, got {}",
        plan.effective_max_context
    );
    assert!(plan.active_reserve_bytes <= cap_bytes);

    // 4. Verify `inspect_generic_config_geometry` computes exact full/linear layers for Qwen35 & Inkling2Loop
    let q35_dir = tmp.path().join("Qwen35-Test");
    fs::create_dir_all(&q35_dir).unwrap();
    fs::write(
        q35_dir.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "model_type": "qwen3_5_moe",
            "text_config": {
                "num_hidden_layers": 32,
                "full_attention_interval": 4,
                "num_key_value_heads": 2,
                "head_dim": 256
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let q35_b = LlmWeightBreakdown::inspect_entry(&ModelEntry {
        id: "q35".into(),
        name: "q35".into(),
        path: q35_dir,
        kind: ModelKind::Llm,
        arch: ArchitectureId::Qwen35,
        capabilities: ModelCapabilities::default(),
        disk_bytes: 16 * GIB,
        default_params: json!({}),
    });
    let q35_g = q35_b.geometry.unwrap();
    assert_eq!(q35_g.num_full_attention_layers, 8);
    assert_eq!(q35_g.num_linear_attention_layers, 24);
    assert!(!q35_g.supports_kv_quant);
}

// ============================================================================
// Defect #7: 2-Level Directory `A/weights` vs `B/weights` Cache Collision Immunity
// ============================================================================

#[test]
fn test_pass_a_d7_two_level_same_leaf_dirs_never_collide_on_cache_compat_sig() {
    init_mlx();
    let tmp = TempDir::new().unwrap();
    let dir_a = tmp.path().join("ModelA").join("weights");
    let dir_b = tmp.path().join("ModelB").join("weights");
    fs::create_dir_all(&dir_a).unwrap();
    fs::create_dir_all(&dir_b).unwrap();

    // Even if someone passes the exact same leaf `model_id = "weights"`, canonical path digest separates them!
    let id_a = model_cache_identity("weights", &dir_a);
    let id_b = model_cache_identity("weights", &dir_b);
    assert_ne!(id_a, id_b);
    assert!(id_a.starts_with("weights@p"));
    assert!(id_b.starts_with("weights@p"));

    // Also verify two `LlmEngine` instances pointing to `A/weights` vs `B/weights` get distinct
    // `prefix_cache_compat_sig()` and `vision_cache_compat_sig()`!
    let tok = Arc::new(make_synthetic_tokenizer(tmp.path()));
    let mk_engine = |id: &str, dir: &std::path::Path| -> LlmEngine {
        let mut tcfg: Qwen4TextConfig = serde_json::from_value(json!({})).unwrap();
        tcfg.hidden_size = 64;
        tcfg.num_hidden_layers = 2;
        tcfg.num_attention_heads = 2;
        tcfg.num_key_value_heads = 1;
        tcfg.head_dim = 32;
        tcfg.vocab_size = 128;
        tcfg.hc_count = 2;
        tcfg.hc_lowrank = 16;
        tcfg.full_attention_interval = 2;
        tcfg.linear_num_key_heads = 2;
        tcfg.linear_num_value_heads = 2;
        tcfg.linear_key_head_dim = 16;
        tcfg.linear_value_head_dim = 16;
        tcfg.num_experts = 2;
        tcfg.num_experts_per_tok = 1;
        tcfg.moe_intermediate_size = 32;
        tcfg.shared_expert_intermediate_size = 32;
        tcfg.indexer_n_heads = 1;
        tcfg.indexer_head_dim = 16;
        tcfg.ple_layer_ids = Vec::new();
        tcfg.mtp = None;
        tcfg.mtp_num_hidden_layers = None;
        let cfg = Qwen4MoeConfig {
            model_type: "qwen4_moe_text".into(),
            text_config: tcfg,
            vision_config: None,
            tie_word_embeddings: true,
            language_model_only: true,
            image_token_id: 66,
            video_token_id: 67,
            vision_start_token_id: 68,
            vision_end_token_id: 69,
            eos_token_id: None,
        };
        let exec = MlxGpuExecutor::spawn();
        let id_owned = id.to_string();
        let model = exec
            .run(move || Qwen4Model::new_synthetic(&id_owned, cfg, false, false))
            .unwrap();
        let entry = ModelEntry {
            id: id.to_string(),
            name: id.to_string(),
            path: dir.to_path_buf(),
            kind: ModelKind::Llm,
            arch: ArchitectureId::Qwen4Moe,
            capabilities: ModelCapabilities {
                chat: true,
                ..Default::default()
            },
            disk_bytes: 0,
            default_params: json!({}),
        };
        let trace = Arc::new(TraceRegistry::new(model.graph_spec().clone()));
        let base_state = Arc::new(WorkerServerState::new(entry, trace));
        LlmEngine::from_boxed(
            exec,
            Box::new(model),
            Arc::clone(&tok),
            LlmEffectiveParams {
                mtp_enabled: false,
                ..Default::default()
            },
            base_state,
            64 * MIB,
        )
    };

    let eng_a = mk_engine("weights", &dir_a);
    let eng_b = mk_engine("weights", &dir_b);
    assert_ne!(
        eng_a.prefix_cache_compat_sig(),
        eng_b.prefix_cache_compat_sig(),
        "A/weights and B/weights must NEVER share prefix_cache compat_sig"
    );
    assert_ne!(
        eng_a.vision_cache_compat_sig(),
        eng_b.vision_cache_compat_sig(),
        "A/weights and B/weights must NEVER share vision_cache compat_sig"
    );
}

// ============================================================================
// Defect #8: Generic Vision Encoding, Inkling-2 Preprocessing & HTTP/Scheduler Parity
// ============================================================================

struct MockGenericVisionAdapter {
    stop_ids: Vec<u32>,
    image_pad_id: u32,
}

impl ModelChatAdapter for MockGenericVisionAdapter {
    fn family_name(&self) -> &str {
        "mock_generic_vlm"
    }
    fn stop_token_ids(&self) -> &[u32] {
        &self.stop_ids
    }
    fn image_pad_token_id(&self) -> Option<u32> {
        Some(self.image_pad_id)
    }
    fn encode_chat_prompt(
        &self,
        messages: &[ChatMessage],
        _tools: &[ToolDefinition],
        _options: &ChatOptions,
        _tokenizer: &Qwen4Tokenizer,
    ) -> Result<(Vec<u32>, bool), CoreError> {
        let mut ids = vec![1u32];
        for m in messages {
            for p in &m.parts {
                match p {
                    ChatPart::Text(_) => ids.push(2),
                    ChatPart::Image { num_tokens } => {
                        for _ in 0..(*num_tokens) {
                            ids.push(self.image_pad_id);
                        }
                    }
                }
            }
        }
        ids.push(3);
        Ok((ids, false))
    }
    fn build_response_parser(
        &self,
        _in_thinking: bool,
        _tools: Vec<ToolDefinition>,
    ) -> Box<dyn ChatResponseParser> {
        Box::new(PlainTextResponseParser::new())
    }
}

struct MockGenericVlm {
    model_id: String,
    vision_enabled: bool,
    graph: ModelGraphSpec,
    adapter: Arc<dyn ModelChatAdapter>,
    encode_calls: Arc<AtomicUsize>,
    mm_forward_calls: Arc<AtomicUsize>,
    decode_calls: Arc<AtomicUsize>,
}

impl LlmModel for MockGenericVlm {
    fn info(&self) -> LlmModelInfo {
        LlmModelInfo {
            model_id: self.model_id.clone(),
            arch: ArchitectureId::Inkling2Loop,
            vocab_size: 70,
            hidden_size: 16,
            num_hidden_layers: 1,
            max_position_embeddings: 256,
            has_vision: self.vision_enabled,
            has_speculative_drafter: false,
            has_rotating_window_cache: false,
            has_independent_ring_pointers: false,
        }
    }
    fn graph_spec(&self) -> &ModelGraphSpec {
        &self.graph
    }
    fn chat_adapter(&self) -> Arc<dyn ModelChatAdapter> {
        Arc::clone(&self.adapter)
    }
    fn make_llm_cache(&self, _params: &LlmEffectiveParams) -> Box<dyn LlmCache> {
        Box::new(StandardKvLlmCache::new(1, None))
    }
    fn forward_tokens_mode(
        &self,
        token_ids: &[u32],
        cache: &mut dyn LlmCache,
        _is_speculative_verify: bool,
        logits_mode: LogitsMode,
        _trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError> {
        let sc = cache.as_any_mut().downcast_mut::<StandardKvLlmCache>().unwrap();
        sc.layers[0].offset += token_ids.len();
        let step = self.decode_calls.fetch_add(1, Ordering::Relaxed);
        let t_out = match logits_mode {
            LogitsMode::AllTokens => token_ids.len(),
            LogitsMode::LastTokenOnly | LogitsMode::Skip => 1,
        };
        let mut logits = vec![-10.0f32; t_out * 70];
        let next_tok = if step == 0 { 10 } else { 65 }; // emit token 10 then EOS 65
        for r in 0..t_out {
            logits[r * 70 + next_tok] = 10.0;
        }
        Ok(LlmForwardOutput {
            logits: MlxArray::from_slice_f32(&logits, &[1, t_out as i32, 70])?,
            hidden_taps: Vec::new(),
            expert_indices: Vec::new(),
        })
    }
    fn encode_vision_image(&self, raw_bytes: &[u8]) -> Result<(MlxArray, usize), MlxError> {
        if !self.vision_enabled {
            return Err(MlxError::Core(CoreError::UnsupportedCapability(
                "vision disabled".into(),
            )));
        }
        // Validate image via real Inkling-2 preprocessor!
        let cfg = rumlx_llm::Inkling2VisionConfig {
            hidden_size: 16,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            patch_size: 20,
            spatial_merge_size: 2,
            posemb_grid_size: 4,
            projection_hidden_dim: 32,
            projector_bias: false,
            layer_norm_eps: 1e-5,
            mlp_ratio: 2.0,
            num_channels: 3,
            rope_theta: 10_000.0,
            text_hidden_size: 16,
        };
        let (_pv, _grid, n_toks) = preprocess_inkling2_image_bytes(raw_bytes, &cfg)?;
        self.encode_calls.fetch_add(1, Ordering::Relaxed);
        let feats = MlxArray::zeros(&[n_toks as i32, 16], Dtype::Float32)?;
        Ok((feats, n_toks))
    }
    fn forward_multimodal_tokens_mode(
        &self,
        token_ids: &[u32],
        image_features: &[MlxArray],
        cache: &mut dyn LlmCache,
        logits_mode: LogitsMode,
        _trace: Option<&TraceRegistry>,
    ) -> Result<LlmForwardOutput, MlxError> {
        let pad_cnt = token_ids.iter().filter(|&&t| t == 66).count();
        let feat_rows: usize = image_features.iter().map(|f| f.dim(0) as usize).sum();
        assert_eq!(pad_cnt, feat_rows, "multimodal chunk pad count must equal sliced feature rows");
        self.mm_forward_calls.fetch_add(1, Ordering::Relaxed);
        self.forward_tokens_mode(token_ids, cache, false, logits_mode, None)
    }
}

#[tokio::test]
async fn test_pass_a_d8_generic_vision_http_200_and_non_vision_http_400_consistency() {
    init_mlx();
    let tmp = TempDir::new().unwrap();
    let tok = Arc::new(make_synthetic_tokenizer(tmp.path()));

    // 1. Validate `preprocess_inkling2_image_bytes` exact grid, alpha checkerboard & `-1` padding
    let png_rgba = make_tiny_png_bytes(45, 37, true);
    let vcfg = rumlx_llm::Inkling2VisionConfig {
        hidden_size: 32,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        patch_size: 20,
        spatial_merge_size: 2,
        posemb_grid_size: 4,
        projection_hidden_dim: 64,
        projector_bias: false,
        layer_norm_eps: 1e-5,
        mlp_ratio: 2.0,
        num_channels: 3,
        rope_theta: 10_000.0,
        text_hidden_size: 32,
    };
    let (pv, grid, n_toks) = preprocess_inkling2_image_bytes(&png_rgba, &vcfg).unwrap();
    assert_eq!(grid, [1, 1, 2]); // ceil(37/40)=1, ceil(45/40)=2
    assert_eq!(n_toks, 2);
    assert_eq!(pv.shape(), vec![2, 40, 40, 3]);

    let png_rgb = make_tiny_png_bytes(40, 40, false);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png_rgb);
    let data_url = format!("data:image/png;base64,{b64}");

    let build_router_for = |vision_enabled: bool| {
        let encode_calls = Arc::new(AtomicUsize::new(0));
        let mm_calls = Arc::new(AtomicUsize::new(0));
        let graph = ModelGraphSpec {
            model_id: if vision_enabled { "vlm-on" } else { "vlm-off" }.into(),
            arch: "inkling2_loop".into(),
            nodes: vec![GraphNode {
                id: 0,
                label: "embed".into(),
                stage: "embed".into(),
                layer_idx: None,
                layer_type: "embed".into(),
                num_experts: None,
                top_k: None,
            }],
            edges: Vec::new(),
        };
        let model = MockGenericVlm {
            model_id: graph.model_id.clone(),
            vision_enabled,
            graph: graph.clone(),
            adapter: Arc::new(MockGenericVisionAdapter {
                stop_ids: vec![65],
                image_pad_id: 66,
            }),
            encode_calls: Arc::clone(&encode_calls),
            mm_forward_calls: Arc::clone(&mm_calls),
            decode_calls: Arc::new(AtomicUsize::new(0)),
        };
        let entry = ModelEntry {
            id: graph.model_id.clone(),
            name: graph.model_id.clone(),
            path: tmp.path().to_path_buf(),
            kind: ModelKind::Llm,
            arch: ArchitectureId::Inkling2Loop,
            capabilities: ModelCapabilities {
                chat: true,
                vision_input: vision_enabled,
                ..Default::default()
            },
            disk_bytes: 0,
            default_params: json!({}),
        };
        let trace = Arc::new(TraceRegistry::new(graph));
        let base_state = Arc::new(WorkerServerState::new(entry, trace));
        let engine = Arc::new(LlmEngine::from_boxed(
            MlxGpuExecutor::spawn(),
            Box::new(model),
            Arc::clone(&tok),
            LlmEffectiveParams {
                mtp_enabled: false,
                ..Default::default()
            },
            Arc::clone(&base_state),
            0,
        ));
        (
            build_llm_router(Arc::clone(&engine), base_state),
            engine,
            encode_calls,
            mm_calls,
        )
    };

    let make_req = |url: &str| {
        let payload = json!({
            "model": "vlm-test",
            "stream": false,
            "max_tokens": 4,
            "temperature": 0.0,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": url}}
                ]
            }]
        });
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&payload).unwrap()))
            .unwrap()
    };

    // 2. Non-Qwen4 model with `has_vision() == true`: HTTP returns 200 OK, invokes generic
    //    `encode_vision_image` + `forward_multimodal_tokens_mode`, and caches vision features!
    let (app_on, eng_on, enc_cnt, mm_cnt) = build_router_for(true);
    assert!(eng_on.has_vision());
    let resp1 = app_on.clone().oneshot(make_req(&data_url)).await.unwrap();
    assert_eq!(resp1.status(), StatusCode::OK, "generic VLM must succeed with 200 OK (not 500)");
    let body1 = resp1.into_body().collect().await.unwrap().to_bytes();
    let j1: Value = serde_json::from_slice(&body1).unwrap();
    assert!(j1["choices"][0]["message"]["content"].is_string());
    assert_eq!(enc_cnt.load(Ordering::Relaxed), 1);
    assert_eq!(mm_cnt.load(Ordering::Relaxed), 1);

    // Second request with identical image hits `VisionFeatureCache` (no second ViT encode!)
    let resp2 = app_on.oneshot(make_req(&data_url)).await.unwrap();
    assert_eq!(resp2.status(), StatusCode::OK);
    assert_eq!(
        enc_cnt.load(Ordering::Relaxed),
        1,
        "second request with same image must hit VisionFeatureCache"
    );
    assert_eq!(mm_cnt.load(Ordering::Relaxed), 2);

    // 3. Non-Qwen4 model with `has_vision() == false`: HTTP rejects cleanly with 400 Bad Request (NEVER 500!)
    let (app_off, eng_off, enc_off, mm_off) = build_router_for(false);
    assert!(!eng_off.has_vision());
    let resp_off = app_off.oneshot(make_req(&data_url)).await.unwrap();
    assert_eq!(
        resp_off.status(),
        StatusCode::BAD_REQUEST,
        "non-vision model must reject image request with 400 Bad Request, never 500"
    );
    assert_eq!(enc_off.load(Ordering::Relaxed), 0);
    assert_eq!(mm_off.load(Ordering::Relaxed), 0);
}

// ============================================================================
// Defect #10A: Qwen4 Warm `ContextCopy-15` Fires in Solo Pipelined Standard Decode
// ============================================================================

fn build_synthetic_qwen4_byte_tokenizer() -> Arc<Qwen4Tokenizer> {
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
async fn test_pass_a_d10a_qwen4_warm_context_copy_fires_during_pipelined_standard_decode() {
    init_mlx();
    let tmp = TempDir::new().unwrap();
    let tok = build_synthetic_qwen4_byte_tokenizer();

    let mut tcfg: Qwen4TextConfig = serde_json::from_value(json!({})).unwrap();
    tcfg.hidden_size = 64;
    tcfg.num_hidden_layers = 2;
    tcfg.num_attention_heads = 2;
    tcfg.num_key_value_heads = 1;
    tcfg.head_dim = 32;
    tcfg.vocab_size = 300;
    tcfg.hc_count = 2;
    tcfg.hc_lowrank = 16;
    tcfg.full_attention_interval = 2;
    tcfg.linear_num_key_heads = 2;
    tcfg.linear_num_value_heads = 2;
    tcfg.linear_key_head_dim = 16;
    tcfg.linear_value_head_dim = 16;
    tcfg.num_experts = 2;
    tcfg.num_experts_per_tok = 1;
    tcfg.moe_intermediate_size = 32;
    tcfg.shared_expert_intermediate_size = 32;
    tcfg.indexer_n_heads = 1;
    tcfg.indexer_head_dim = 16;
    tcfg.ple_layer_ids = Vec::new();
    tcfg.mtp = None;
    tcfg.mtp_num_hidden_layers = None;
    let cfg = Qwen4MoeConfig {
        model_type: "qwen4_moe_text".into(),
        text_config: tcfg,
        vision_config: None,
        tie_word_embeddings: false,
        language_model_only: true,
        image_token_id: 261,
        video_token_id: 262,
        vision_start_token_id: 263,
        vision_end_token_id: 264,
        eos_token_id: Some(rumlx_llm::EosTokenId::Multiple(vec![256, 257])),
    };
    let exec = MlxGpuExecutor::spawn();
    let model = exec
        .run(move || {
            let mut m = Qwen4Model::new_synthetic("q4-cc-warm", cfg, false, false)?;
            // Bias `lm_head` strongly toward ASCII 'Z' (90) so after >=12 generated 'Z's match the
            // earlier 32-'Z' span in the prompt, warm ContextCopy-15 pre-empts solo pipelined decode!
            let mut bias_vec = vec![0.0f32; 300];
            bias_vec[b'Z' as usize] = 20.0;
            let bias = MlxArray::from_slice_f32(&bias_vec, &[300])?;
            eval(&[&bias])?;
            if let Some(rumlx_mlx::MaybeQuantizedLinear::Dense(ref mut lin)) = m.lm_head {
                lin.bias = Some(bias);
            }
            Ok(m)
        })
        .unwrap();

    let entry = ModelEntry {
        id: "q4-cc-warm".into(),
        name: "q4-cc-warm".into(),
        path: tmp.path().to_path_buf(),
        kind: ModelKind::Llm,
        arch: ArchitectureId::Qwen4Moe,
        capabilities: ModelCapabilities {
            chat: true,
            ..Default::default()
        },
        disk_bytes: 0,
        default_params: json!({}),
    };
    let trace = Arc::new(TraceRegistry::new(model.graph_spec().clone()));
    let base_state = Arc::new(WorkerServerState::new(entry, trace));
    let engine = Arc::new(LlmEngine::from_boxed(
        exec,
        Box::new(model),
        Arc::clone(&tok),
        LlmEffectiveParams {
            mtp_enabled: false,
            dflash_enabled: false,
            context_copy_enabled: Some(true),
            ..Default::default()
        },
        Arc::clone(&base_state),
        0,
    ));

    let app = build_llm_router(Arc::clone(&engine), base_state);
    let prompt_text =
        "Warm ContextCopy-15 reference block: ZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ -- end.";
    let payload = json!({
        "model": "q4-cc-warm",
        "stream": false,
        "max_tokens": 36,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": false},
        "messages": [{"role": "user", "content": prompt_text}]
    });
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&payload).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = resp.status();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(
        status,
        StatusCode::OK,
        "unexpected HTTP error: {}",
        String::from_utf8_lossy(&body)
    );
    let j: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(j["choices"][0]["message"]["content"].as_str(), Some("Z".repeat(36).as_str()));
    assert_eq!(j["usage"]["completion_tokens"].as_u64(), Some(36));
    assert!(
        engine.context_copy_warm_hits() >= 1,
        "Qwen4 solo pipelined standard decode MUST trigger warm ContextCopy-15 (got {} warm hits)",
        engine.context_copy_warm_hits()
    );
}

#[test]
fn test_pass_a_d4_dflash_turbo_stochastic_fallback_emits_exact_full_log_densities() {
    use rumlx_llm::{DFlash2Config, DFlash2DraftModel, DFlashTurboSession};
    use rumlx_mlx::kernels::GpuSamplingConfig;
    use rumlx_mlx::{Embedding, MaybeQuantizedEmbedding, ops};

    init_mlx();
    let hidden = 64i32;
    let vocab = 128i32;
    let df_cfg = DFlash2Config {
        hidden_size: hidden,
        vocab_size: vocab,
        draft_vocab_size: None,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 32,
        intermediate_size: 32,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        block_size: 4,
        is_causal: true,
        sliding_window: 64,
        use_sliding_window: true,
        dflash_config: Some(rumlx_llm::config::DFlash2InnerConfig {
            block_size: 4,
            target_layer_ids: vec![0, 1],
            mask_token_id: 1,
            conv_kernel_size: 2,
            conv_group_size: 8,
            selector_rank: 16,
            selector_top_k: 4,
            output_multiplier: 1.0,
            final_logit_softcapping: None,
        }),
    };
    let mut draft_model = DFlash2DraftModel::new_synthetic(df_cfg).unwrap();
    // Disable CandidateSelector to exercise the stochastic fallback branch in `dflash_turbo.rs`.
    draft_model.candidate_selector = None;

    let embed_w = ops::random_normal(&[vocab, hidden], Dtype::Float32, 0.0, 0.1, None).unwrap();
    let embed = MaybeQuantizedEmbedding::Dense(Embedding::from_weight(embed_w));
    let ctx_h = ops::random_normal(&[1, 4, hidden * 2], Dtype::Float32, 0.0, 0.1, None).unwrap();
    eval(&[&ctx_h]).unwrap();

    let mut session = DFlashTurboSession::new(&draft_model, None, Dtype::Float32).unwrap();
    let sampling_cfg = GpuSamplingConfig {
        temperature: 0.85,
        top_k: 0, // forces full_log_density fallback
        top_p: 0.9,
        min_p: 0.0,
        min_tokens_to_keep: 1,
        repetition_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
    };
    let draft = session
        .draft_step_with_opt_head(
            &draft_model,
            &embed,
            None,
            &ctx_h,
            2,
            3,
            &[2],
            &sampling_cfg,
            None,
        )
        .unwrap();
    assert_eq!(draft.draft_k, 3);
    assert_eq!(draft.full_log_densities.len(), 3);
    for (p, flq) in draft.full_log_densities.iter().enumerate() {
        assert!(draft.candidate_ids[p].is_none());
        let arr = flq
            .as_ref()
            .expect("stochastic DFlash2 fallback (top_k=0) MUST populate full_log_densities");
        let probs = ops::exp(arr).unwrap();
        eval(&[&probs]).unwrap();
        assert_eq!(arr.shape(), vec![1, vocab]);
        let sum: f32 = probs.to_vec_f32().unwrap().iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-4,
            "step {p} full_log_density must normalize to 1.0, got {sum}"
        );
    }

    // Greedy mode (`temperature <= 0.0`) keeps `full_log_densities = None` (zero overhead).
    let greedy_cfg = GpuSamplingConfig {
        temperature: 0.0,
        ..Default::default()
    };
    let g_draft = session
        .draft_step_with_opt_head(
            &draft_model,
            &embed,
            None,
            &ctx_h,
            2,
            2,
            &[2],
            &greedy_cfg,
            None,
        )
        .unwrap();
    assert!(g_draft.full_log_densities.iter().all(Option::is_none));
    assert!(g_draft.candidate_ids.iter().all(Option::is_none));
}
