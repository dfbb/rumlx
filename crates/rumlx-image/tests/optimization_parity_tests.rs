//! Comprehensive numerical parity and regression tests for `rumlx-image` Wave B optimizations
//! and inference boundary fixes (Audit Parts II & III).

use std::collections::BTreeMap;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use image::{ColorType, ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
use rumlx_core::{
    ArchitectureId, GIB, HardwareProfile, ModelCapabilities, ModelEntry, ModelKind, TraceRegistry,
};
use rumlx_image::{
    ComputePrecision, FirstBlockStepCache, FlowMatchEulerDiscreteScheduler, GenerateImageParams,
    GeneratedImageResult, ImageBackend, ImageError, ImageFactory, ImageGenerationDefaults,
    ImageRuntimeOptions, LoraBank, LoraSpec, QWEN21_TURBO_DEFAULT_STEPS, QuantizeOption,
    Qwen21Rope, Qwen21TextEncoder, QwenImage21Transformer, SchedulerConfig, StepCachePolicy,
    TeaStepCache, TextEncoderConfig, TextEncoderPolicy, TransformerConfig, TurboGuidancePolicy,
    apply_qwen21_rope, bake_lora_into_linear, build_image_graph_spec, build_image_router,
    cfg_end_cutoff, composite_alpha_over_white, decode_image_bytes_to_rgb_tensor,
    decode_oriented_image, encode_image_tensor_to_png, encode_nhwc_tiled,
    encode_rgba_tensor_to_png, gated_residual, normalize_image_dimension,
    quantize_image_tensor_to_u8, resolve_cfg_negative_prompt, vae_conv_norm_smoke_step,
};
use rumlx_mlx::{
    Dtype, Linear, MaybeQuantizedLinear, MlxArray, QuantMode, RmsNorm, RmsNormConfig,
    SafetensorsLoader, fast, fused_qk_norm_rope, fused_swiglu, init_embedded_mlx_runtime, ops,
};
use rumlx_server::WorkerServerState;
use serde_json::json;
use tokio::sync::OwnedSemaphorePermit;
use tower::ServiceExt;

/// Serializes MLX GPU graph / compile / cache-clear calls across parallel Rust test threads.
static MLX_IMAGE_TEST_LOCK: Mutex<()> = Mutex::new(());

fn init_test_mlx() -> MutexGuard<'static, ()> {
    let guard = MLX_IMAGE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    init_embedded_mlx_runtime(None, None).expect("init embedded MLX runtime");
    guard
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("rumlx_image_opt_test_{tag}_{pid}_{id}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Deterministic pseudo-random float generator in `[-scale, scale]` for reproducible tests.
fn det_f32_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32); // [0, 1)
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn diff_stats(a: &MlxArray, b: &MlxArray) -> (f32, f32) {
    assert_eq!(a.shape(), b.shape(), "shape mismatch: {:?} vs {:?}", a.shape(), b.shape());
    let av = a.to_vec_f32().expect("to_vec_f32 a");
    let bv = b.to_vec_f32().expect("to_vec_f32 b");
    let mut max_d = 0.0f32;
    let mut sum_d = 0.0f64;
    for (x, y) in av.iter().zip(bv.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite value: {x} vs {y}");
        let d = (x - y).abs();
        if d > max_d {
            max_d = d;
        }
        sum_d += d as f64;
    }
    let mean_d = if av.is_empty() {
        0.0
    } else {
        (sum_d / av.len() as f64) as f32
    };
    (max_d, mean_d)
}

fn max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
    diff_stats(a, b).0
}

/// Pure-Rust minimal safetensors file writer (F32 / BF16 tensors) for synthetic checkpoint tests.
fn write_safetensors_file(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut header = BTreeMap::new();
    let mut offset = 0usize;
    for (name, dtype, shape, bytes) in tensors {
        let end = offset + bytes.len();
        header.insert(
            (*name).to_string(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }
    let header_bytes = serde_json::to_vec(&header).expect("serialize safetensors header");
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + offset);
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    for (_, _, _, bytes) in tensors {
        file_bytes.extend_from_slice(bytes);
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(path, file_bytes).expect("write safetensors");
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = v.to_bits();
        // Round-to-nearest-even to BF16
        let rounding = 0x7FFF + ((bits >> 16) & 1);
        let bf16_bits = ((bits.wrapping_add(rounding)) >> 16) as u16;
        out.extend_from_slice(&bf16_bits.to_le_bytes());
    }
    out
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn push_bf16_tensor(
    tensors: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
    seed: &mut u64,
    name: String,
    shape: Vec<usize>,
    scale: f32,
) {
    *seed += 1;
    let len: usize = shape.iter().product();
    let bytes = f32_to_bf16_bytes(&det_f32_vec(len, *seed, scale));
    tensors.push((name, "BF16", shape, bytes));
}

/// Builds a compact, realistic 2-layer synthetic `QwenImage21Transformer` safetensors file
/// (`num_layers=2, heads=4, head_dim=64, inner_dim=256, in_channels=16, context_in_dim=64`).
fn build_synthetic_dit_checkpoint(dir: &Path) -> (PathBuf, TransformerConfig) {
    let cfg = TransformerConfig {
        in_channels: 16,
        out_channels: 16,
        num_layers: 2,
        attention_head_dim: 64,
        num_attention_heads: 4,
        context_in_dim: 64,
        mlp_ratio: 2,
        axes_dims_rope: [8, 28, 28],
        causal_condition: true,
        eps: 1e-6,
        patch_size: 1,
    };
    let inner = cfg.inner_dim(); // 256
    let mlp_dim = inner * cfg.mlp_ratio; // 512
    let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut seed = 100u64;

    // Time text embedder (256 -> inner -> inner)
    push_bf16_tensor(
        &mut tensors,
        &mut seed,
        "time_text_embed.timestep_embedder.linear_1.weight".into(),
        vec![inner, 256],
        0.04,
    );
    push_bf16_tensor(
        &mut tensors,
        &mut seed,
        "time_text_embed.timestep_embedder.linear_1.bias".into(),
        vec![inner],
        0.01,
    );
    push_bf16_tensor(
        &mut tensors,
        &mut seed,
        "time_text_embed.timestep_embedder.linear_2.weight".into(),
        vec![inner, inner],
        0.04,
    );
    push_bf16_tensor(
        &mut tensors,
        &mut seed,
        "time_text_embed.timestep_embedder.linear_2.bias".into(),
        vec![inner],
        0.01,
    );

    // Text projection
    push_bf16_tensor(
        &mut tensors,
        &mut seed,
        "txt_in.text_norm.weight".into(),
        vec![cfg.context_in_dim],
        0.05,
    );
    push_bf16_tensor(
        &mut tensors,
        &mut seed,
        "txt_in.in_layer.weight".into(),
        vec![inner, cfg.context_in_dim],
        0.04,
    );
    push_bf16_tensor(
        &mut tensors,
        &mut seed,
        "txt_in.out_layer.weight".into(),
        vec![inner, inner],
        0.04,
    );

    // Input/output & shared modulation
    push_bf16_tensor(&mut tensors, &mut seed, "img_in.weight".into(), vec![inner, cfg.in_channels], 0.05);
    push_bf16_tensor(&mut tensors, &mut seed, "modulation.1.weight".into(), vec![4 * inner, inner], 0.03);
    push_bf16_tensor(&mut tensors, &mut seed, "norm_out.linear.weight".into(), vec![inner, inner], 0.03);
    push_bf16_tensor(&mut tensors, &mut seed, "proj_out.weight".into(), vec![cfg.out_channels, inner], 0.04);

    for layer in 0..cfg.num_layers {
        let p = format!("transformer_blocks.{layer}");
        for proj in ["to_q", "to_k", "to_v", "to_out.0"] {
            push_bf16_tensor(
                &mut tensors,
                &mut seed,
                format!("{p}.attn.{proj}.weight"),
                vec![inner, inner],
                0.04,
            );
        }
        // Standard 1-centered RMSNorm weights near 1.0
        let nq: Vec<f32> = det_f32_vec(cfg.attention_head_dim, seed + 11, 0.05)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        let nk: Vec<f32> = det_f32_vec(cfg.attention_head_dim, seed + 12, 0.05)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        seed += 20;
        tensors.push((
            format!("{p}.attn.norm_q.weight"),
            "BF16",
            vec![cfg.attention_head_dim],
            f32_to_bf16_bytes(&nq),
        ));
        tensors.push((
            format!("{p}.attn.norm_k.weight"),
            "BF16",
            vec![cfg.attention_head_dim],
            f32_to_bf16_bytes(&nk),
        ));

        push_bf16_tensor(
            &mut tensors,
            &mut seed,
            format!("{p}.img_mlp.gate_layer.weight"),
            vec![mlp_dim, inner],
            0.04,
        );
        push_bf16_tensor(
            &mut tensors,
            &mut seed,
            format!("{p}.img_mlp.proj.weight"),
            vec![mlp_dim, inner],
            0.04,
        );
        push_bf16_tensor(
            &mut tensors,
            &mut seed,
            format!("{p}.img_mlp.out.weight"),
            vec![inner, mlp_dim],
            0.04,
        );
    }

    let st_path = dir.join("transformer").join("model.safetensors");
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(n, dt, s, b)| (n.as_str(), *dt, s.clone(), b.clone()))
        .collect();
    write_safetensors_file(&st_path, &refs);
    (st_path, cfg)
}

/// Builds a compact synthetic 2-layer Qwen3-VL text encoder checkpoint + minimal WordLevel tokenizer.
fn build_synthetic_text_encoder_dir(dir: &Path) -> TextEncoderConfig {
    let cfg = TextEncoderConfig {
        vocab_size: 128,
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
        max_position_embeddings: 512,
    };

    // Minimal HuggingFace WordLevel tokenizer.json that handles all system/user/prompt tokens deterministically.
    let vocab_words = [
        "<unk>",
        "<|im_start|>",
        "system",
        "Comprehend",
        "and",
        "analyze",
        "the",
        "provided",
        "prompt.",
        "<|im_end|>",
        "user",
        "assistant",
        "red",
        "cat",
        "blue",
        "dog",
        "on",
        "sunny",
        "wooden",
        "table",
        "with",
        "warm",
        "morning",
        "light",
        "blurry",
        "low",
        "quality",
        "noise",
    ];
    let mut vocab = serde_json::Map::new();
    for (idx, w) in vocab_words.iter().enumerate() {
        vocab.insert((*w).to_string(), json!(idx));
    }
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    let proc_dir = dir.join("processor");
    fs::create_dir_all(&proc_dir).expect("create processor dir");
    fs::write(
        proc_dir.join("tokenizer.json"),
        serde_json::to_vec_pretty(&tok_json).unwrap(),
    )
    .expect("write tokenizer.json");

    let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut seed = 500u64;

    let prefix = "model.language_model.";
    push_bf16_tensor(
        &mut tensors,
        &mut seed,
        format!("{prefix}embed_tokens.weight"),
        vec![cfg.vocab_size, cfg.hidden_size],
        0.15,
    );
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    for l in 0..cfg.num_hidden_layers {
        let lp = format!("{prefix}layers.{l}");
        let ones_h: Vec<f32> = vec![1.0; cfg.hidden_size];
        let ones_d: Vec<f32> = vec![1.0; cfg.head_dim];
        tensors.push((
            format!("{lp}.input_layernorm.weight"),
            "BF16",
            vec![cfg.hidden_size],
            f32_to_bf16_bytes(&ones_h),
        ));
        tensors.push((
            format!("{lp}.post_attention_layernorm.weight"),
            "BF16",
            vec![cfg.hidden_size],
            f32_to_bf16_bytes(&ones_h),
        ));
        push_bf16_tensor(
            &mut tensors,
            &mut seed,
            format!("{lp}.self_attn.q_proj.weight"),
            vec![q_dim, cfg.hidden_size],
            0.08,
        );
        push_bf16_tensor(
            &mut tensors,
            &mut seed,
            format!("{lp}.self_attn.k_proj.weight"),
            vec![kv_dim, cfg.hidden_size],
            0.08,
        );
        push_bf16_tensor(
            &mut tensors,
            &mut seed,
            format!("{lp}.self_attn.v_proj.weight"),
            vec![kv_dim, cfg.hidden_size],
            0.08,
        );
        push_bf16_tensor(
            &mut tensors,
            &mut seed,
            format!("{lp}.self_attn.o_proj.weight"),
            vec![cfg.hidden_size, q_dim],
            0.08,
        );
        tensors.push((
            format!("{lp}.self_attn.q_norm.weight"),
            "BF16",
            vec![cfg.head_dim],
            f32_to_bf16_bytes(&ones_d),
        ));
        tensors.push((
            format!("{lp}.self_attn.k_norm.weight"),
            "BF16",
            vec![cfg.head_dim],
            f32_to_bf16_bytes(&ones_d),
        ));
        push_bf16_tensor(
            &mut tensors,
            &mut seed,
            format!("{lp}.mlp.gate_proj.weight"),
            vec![cfg.intermediate_size, cfg.hidden_size],
            0.08,
        );
        push_bf16_tensor(
            &mut tensors,
            &mut seed,
            format!("{lp}.mlp.up_proj.weight"),
            vec![cfg.intermediate_size, cfg.hidden_size],
            0.08,
        );
        push_bf16_tensor(
            &mut tensors,
            &mut seed,
            format!("{lp}.mlp.down_proj.weight"),
            vec![cfg.hidden_size, cfg.intermediate_size],
            0.08,
        );
    }
    // Deliberately non-unit final norm weight (3.0) so `apply_final_norm` true vs false is unmistakable.
    tensors.push((
        format!("{prefix}norm.weight"),
        "BF16",
        vec![cfg.hidden_size],
        f32_to_bf16_bytes(&vec![3.0f32; cfg.hidden_size]),
    ));

    let st_path = dir.join("text_encoder").join("model.safetensors");
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(n, dt, s, b)| (n.as_str(), *dt, s.clone(), b.clone()))
        .collect();
    write_safetensors_file(&st_path, &refs);
    cfg
}

/// Builds a minimal big-endian TIFF block containing a single IFD0 Orientation tag (`0x0112`).
fn make_exif_tiff_orientation(orientation: u16) -> Vec<u8> {
    let mut tiff = Vec::new();
    tiff.extend_from_slice(b"MM"); // big-endian
    tiff.extend_from_slice(&42u16.to_be_bytes());
    tiff.extend_from_slice(&8u32.to_be_bytes()); // IFD0 offset = 8
    tiff.extend_from_slice(&1u16.to_be_bytes()); // 1 IFD entry
    // Entry: tag=0x0112, type=3 (SHORT), count=1, value=orientation (padded to 4 bytes)
    tiff.extend_from_slice(&0x0112u16.to_be_bytes());
    tiff.extend_from_slice(&3u16.to_be_bytes());
    tiff.extend_from_slice(&1u32.to_be_bytes());
    tiff.extend_from_slice(&orientation.to_be_bytes());
    tiff.extend_from_slice(&0u16.to_be_bytes());
    tiff.extend_from_slice(&0u32.to_be_bytes()); // next IFD offset = 0
    tiff
}

/// Injects an EXIF APP1 segment right after the JPEG SOI (`0xFF 0xD8`) marker.
fn inject_jpeg_exif_orientation(jpeg: &[u8], orientation: u16) -> Vec<u8> {
    assert!(jpeg.len() >= 2 && jpeg[0] == 0xFF && jpeg[1] == 0xD8);
    let tiff = make_exif_tiff_orientation(orientation);
    let payload_len = 6 + tiff.len(); // "Exif\0\0" + tiff
    let seg_len = (payload_len + 2) as u16;
    let mut out = Vec::with_capacity(jpeg.len() + 4 + payload_len);
    out.extend_from_slice(&jpeg[..2]);
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(&seg_len.to_be_bytes());
    out.extend_from_slice(b"Exif\0\0");
    out.extend_from_slice(&tiff);
    out.extend_from_slice(&jpeg[2..]);
    out
}

/// Standard PNG CRC32 for injecting an `eXIf` chunk.
fn png_crc32(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in chunk_type.iter().chain(data.iter()) {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

/// Injects a PNG `eXIf` chunk right after the `IHDR` chunk.
fn inject_png_exif_orientation(png: &[u8], orientation: u16) -> Vec<u8> {
    assert!(png.len() >= 33 && &png[..8] == b"\x89PNG\r\n\x1a\n");
    let ihdr_len = u32::from_be_bytes([png[8], png[9], png[10], png[11]]) as usize;
    let insert_at = 8 + 4 + 4 + ihdr_len + 4;
    let tiff = make_exif_tiff_orientation(orientation);
    let crc = png_crc32(b"eXIf", &tiff);
    let mut out = Vec::with_capacity(png.len() + 12 + tiff.len());
    out.extend_from_slice(&png[..insert_at]);
    out.extend_from_slice(&(tiff.len() as u32).to_be_bytes());
    out.extend_from_slice(b"eXIf");
    out.extend_from_slice(&tiff);
    out.extend_from_slice(&crc.to_be_bytes());
    out.extend_from_slice(&png[insert_at..]);
    out
}

// ============================================================================
// 1. Fused QKV, Fused SwiGLU, and Fused QK-Norm + RoPE parity (< 1e-3)
// ============================================================================

#[test]
fn test_fused_qkv_swiglu_and_qk_norm_rope_numerical_parity() {
    let _mlx_guard = init_test_mlx();

    let (b, l, h, d) = (2i32, 19i32, 4i32, 64i32);
    let inner = h * d;
    let mlp_dim = 512i32;

    let x_f32 = MlxArray::from_slice_f32(
        &det_f32_vec((b * l * inner) as usize, 1, 0.5),
        &[b, l, inner],
    )
    .unwrap();
    let x_bf16 = x_f32.astype(Dtype::BFloat16).unwrap();

    // Separate dense Q/K/V vs Packed QKV + fused_qk_norm_rope
    let mk_lin = |out_d: i32, in_d: i32, seed: u64| {
        let w = MlxArray::from_slice_f32(&det_f32_vec((out_d * in_d) as usize, seed, 0.08), &[out_d, in_d])
            .unwrap()
            .astype(Dtype::BFloat16)
            .unwrap();
        MaybeQuantizedLinear::Dense(Linear::from_weights(w, None))
    };
    let to_q = mk_lin(inner, inner, 10);
    let to_k = mk_lin(inner, inner, 11);
    let to_v = mk_lin(inner, inner, 12);
    let qkv_packed = MaybeQuantizedLinear::concat_out_features(&[&to_q, &to_k, &to_v]).unwrap();

    let wq = MlxArray::from_slice_f32(
        &det_f32_vec(d as usize, 20, 0.1).into_iter().map(|v| 1.0 + v).collect::<Vec<_>>(),
        &[d],
    )
    .unwrap()
    .astype(Dtype::BFloat16)
    .unwrap();
    let wk = MlxArray::from_slice_f32(
        &det_f32_vec(d as usize, 21, 0.1).into_iter().map(|v| 1.0 + v).collect::<Vec<_>>(),
        &[d],
    )
    .unwrap()
    .astype(Dtype::BFloat16)
    .unwrap();

    let rope = Qwen21Rope::new(10_000.0, [8, 28, 28]);
    let (cos, sin) = rope.compute_cos_sin(3, 4, 4).unwrap(); // seq_len = 19

    // Reference unfused path
    let norm_q = RmsNorm::from_weight(wq.clone(), RmsNormConfig::standard(1e-6)).unwrap();
    let norm_k = RmsNorm::from_weight(wk.clone(), RmsNormConfig::standard(1e-6)).unwrap();
    let q_ref = to_q.forward(&x_bf16).unwrap().reshape(&[b, l, h, d]).unwrap();
    let k_ref = to_k.forward(&x_bf16).unwrap().reshape(&[b, l, h, d]).unwrap();
    let v_ref = to_v
        .forward(&x_bf16)
        .unwrap()
        .reshape(&[b, l, h, d])
        .unwrap()
        .transpose_axes(&[0, 2, 1, 3])
        .unwrap();
    let q_ref = apply_qwen21_rope(&norm_q.forward(&q_ref).unwrap(), &cos, &sin)
        .unwrap()
        .transpose_axes(&[0, 2, 1, 3])
        .unwrap();
    let k_ref = apply_qwen21_rope(&norm_k.forward(&k_ref).unwrap(), &cos, &sin)
        .unwrap()
        .transpose_axes(&[0, 2, 1, 3])
        .unwrap();

    // Fused packed QKV + fused_qk_norm_rope path
    let qkv = qkv_packed.forward(&x_bf16).unwrap();
    let q_slice = qkv.slice_axis(2, 0, inner).unwrap();
    let k_slice = qkv.slice_axis(2, inner, 2 * inner).unwrap();
    let v_slice = qkv.slice_axis(2, 2 * inner, 3 * inner).unwrap();
    let (q_fused, k_fused) = fused_qk_norm_rope(&q_slice, &k_slice, &wq, &wk, &cos, &sin, 1e-6).unwrap();
    let v_fused = v_slice
        .reshape(&[b, l, h, d])
        .unwrap()
        .transpose_axes(&[0, 2, 1, 3])
        .unwrap();

    // In BF16 (mantissa = 7 bits -> 1 ULP = 2^-7 at 1.0, 2^-5 = 0.03125 at 4.0), the unfused
    // path double-rounds (norm -> BF16 -> RoPE -> BF16) while `fused_qk_norm_rope` keeps
    // norm->RoPE in FP32 and rounds once (<= 1 BF16 ULP max, mean ~ 0.0014).
    let (q_bf16_max, q_bf16_mean) = diff_stats(&q_ref, &q_fused);
    let (k_bf16_max, k_bf16_mean) = diff_stats(&k_ref, &k_fused);
    let (v_bf16_max, _) = diff_stats(&v_ref, &v_fused);
    assert!(
        q_bf16_max <= 0.04 && k_bf16_max <= 0.04 && q_bf16_mean < 2e-3 && k_bf16_mean < 2e-3 && v_bf16_max < 1e-3,
        "BF16 packed QKV + fused_qk_norm_rope diff too large: q=(max={q_bf16_max}, mean={q_bf16_mean}), k=(max={k_bf16_max}, mean={k_bf16_mean}), v={v_bf16_max}"
    );

    // Float32 exact numerical parity (< 1e-3)
    let q_slice_f32 = q_slice.astype(Dtype::Float32).unwrap();
    let k_slice_f32 = k_slice.astype(Dtype::Float32).unwrap();
    let wq_f32 = wq.astype(Dtype::Float32).unwrap();
    let wk_f32 = wk.astype(Dtype::Float32).unwrap();
    let (qf32_fused, kf32_fused) =
        fused_qk_norm_rope(&q_slice_f32, &k_slice_f32, &wq_f32, &wk_f32, &cos, &sin, 1e-6).unwrap();
    let qf32_ref = apply_qwen21_rope(
        &fast::rms_norm(&q_slice_f32.reshape(&[b, l, h, d]).unwrap(), Some(&wq_f32), 1e-6).unwrap(),
        &cos,
        &sin,
    )
    .unwrap()
    .transpose_axes(&[0, 2, 1, 3])
    .unwrap();
    let kf32_ref = apply_qwen21_rope(
        &fast::rms_norm(&k_slice_f32.reshape(&[b, l, h, d]).unwrap(), Some(&wk_f32), 1e-6).unwrap(),
        &cos,
        &sin,
    )
    .unwrap()
    .transpose_axes(&[0, 2, 1, 3])
    .unwrap();
    let q_f32_diff = max_abs_diff(&qf32_ref, &qf32_fused);
    let k_f32_diff = max_abs_diff(&kf32_ref, &kf32_fused);
    assert!(
        q_f32_diff < 1e-3 && k_f32_diff < 1e-3,
        "F32 fused_qk_norm_rope diff exceeded 1e-3: q={q_f32_diff}, k={k_f32_diff}"
    );

    // Packed QKV for Quantized (Q4 & Q6 & Q8) matches separate quantized_matmul (< 1e-3)
    for bits in [4, 6, 8] {
        let q_ql = match &to_q {
            MaybeQuantizedLinear::Dense(d) => MaybeQuantizedLinear::Quantized(d.quantize(64, bits, QuantMode::Affine).unwrap()),
            _ => unreachable!(),
        };
        let k_ql = match &to_k {
            MaybeQuantizedLinear::Dense(d) => MaybeQuantizedLinear::Quantized(d.quantize(64, bits, QuantMode::Affine).unwrap()),
            _ => unreachable!(),
        };
        let v_ql = match &to_v {
            MaybeQuantizedLinear::Dense(d) => MaybeQuantizedLinear::Quantized(d.quantize(64, bits, QuantMode::Affine).unwrap()),
            _ => unreachable!(),
        };
        let packed_ql = MaybeQuantizedLinear::concat_out_features(&[&q_ql, &k_ql, &v_ql]).unwrap();
        let ref_cat = ops::concatenate(
            &[
                &q_ql.forward(&x_bf16).unwrap(),
                &k_ql.forward(&x_bf16).unwrap(),
                &v_ql.forward(&x_bf16).unwrap(),
            ],
            -1,
        )
        .unwrap();
        let packed_out = packed_ql.forward(&x_bf16).unwrap();
        let diff = max_abs_diff(&ref_cat, &packed_out);
        assert!(diff < 1e-3, "Q{bits} packed QKV mismatch: {diff}");
    }

    // Packed Gate+Up + fused_swiglu vs separate gate/up + ops::silu(gate) * up (< 1e-3)
    let gate_lin = mk_lin(mlp_dim, inner, 30);
    let up_lin = mk_lin(mlp_dim, inner, 31);
    let gate_up_packed = MaybeQuantizedLinear::concat_out_features(&[&gate_lin, &up_lin]).unwrap();

    let ref_sw = ops::silu(&gate_lin.forward(&x_f32).unwrap())
        .unwrap()
        .mul(&up_lin.forward(&x_f32).unwrap())
        .unwrap();
    let gu = gate_up_packed.forward(&x_f32).unwrap();
    let fused_sw = fused_swiglu(
        &gu.slice_axis(2, 0, mlp_dim).unwrap(),
        &gu.slice_axis(2, mlp_dim, mlp_dim * 2).unwrap(),
    )
    .unwrap();
    let sw_diff = max_abs_diff(&ref_sw, &fused_sw);
    assert!(sw_diff < 1e-3, "packed gate_up + fused_swiglu F32 diff exceeded 1e-3: {sw_diff}");
}

// ============================================================================
// 2. VAE BF16/F32 unified dtype, GPU u8 PNG, RGBA output, EXIF, Alpha, Tiled Encode
// ============================================================================

#[test]
fn test_vae_unified_dtype_no_redundant_cast_and_gpu_u8_rgba_tiling() {
    let _mlx_guard = init_test_mlx();

    // 1. Unified BF16 & F32 Conv2d + ChannelNorm (zero hot-path weight cast)
    let x = MlxArray::from_slice_f32(&det_f32_vec(8 * 8 * 4, 41, 0.7), &[1, 8, 8, 4]).unwrap();
    let w_bf16 = MlxArray::from_slice_f32(&det_f32_vec(4 * 3 * 3 * 4, 42, 0.2), &[4, 3, 3, 4])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let b_bf16 = MlxArray::from_slice_f32(&det_f32_vec(4, 43, 0.05), &[4])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let gamma_bf16 = MlxArray::from_slice_f32(&[1.0, 1.1, 0.9, 1.05], &[4])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();

    let (out_bf16, w_dt_bf16, h_dt_bf16) =
        vae_conv_norm_smoke_step(&x, &w_bf16, &b_bf16, &gamma_bf16, Dtype::BFloat16).unwrap();
    assert_eq!(w_dt_bf16, Dtype::BFloat16);
    assert_eq!(h_dt_bf16, Dtype::BFloat16);
    assert_eq!(out_bf16.dtype(), Dtype::BFloat16);

    let (out_f32, w_dt_f32, h_dt_f32) =
        vae_conv_norm_smoke_step(&x, &w_bf16, &b_bf16, &gamma_bf16, Dtype::Float32).unwrap();
    assert_eq!(w_dt_f32, Dtype::Float32);
    assert_eq!(h_dt_f32, Dtype::Float32);
    assert_eq!(out_f32.dtype(), Dtype::Float32);

    let vae_dtype_diff = max_abs_diff(&out_bf16, &out_f32);
    assert!(vae_dtype_diff < 5e-2, "BF16 vs F32 VAE conv+norm diff too large: {vae_dtype_diff}");

    // 2. GPU UInt8 quantization accuracy
    let sample = MlxArray::from_slice_f32(&[-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5], &[1, 1, 7, 1]).unwrap();
    let u8_vals = quantize_image_tensor_to_u8(&sample).unwrap();
    assert_eq!(u8_vals[0], 0);
    assert_eq!(u8_vals[1], 0);
    assert_eq!(u8_vals[2], 64);
    assert!((u8_vals[3] as i32 - 128).abs() <= 1);
    assert_eq!(u8_vals[4], 191);
    assert_eq!(u8_vals[5], 255);
    assert_eq!(u8_vals[6], 255);

    // 3. RGBA transparent PNG output preservation
    let mut rgba_data = vec![0.0f32; 8 * 8 * 4];
    for y in 0..8 {
        for x in 0..8 {
            let idx = (y * 8 + x) * 4;
            rgba_data[idx] = 1.0; // R = 255
            rgba_data[idx + 1] = -1.0; // G = 0
            rgba_data[idx + 2] = 0.0; // B = 128
            rgba_data[idx + 3] = if x < 4 { -1.0 } else { 1.0 }; // left transparent, right opaque
        }
    }
    let rgba_arr = MlxArray::from_slice_f32(&rgba_data, &[1, 8, 8, 4]).unwrap();
    let (png_bytes, pw, ph) = encode_rgba_tensor_to_png(&rgba_arr).unwrap();
    assert_eq!((pw, ph), (8, 8));
    let decoded_img = image::load_from_memory(&png_bytes).unwrap();
    assert_eq!(decoded_img.color(), ColorType::Rgba8);
    let rgba_img = decoded_img.to_rgba8();
    assert_eq!(rgba_img.get_pixel(0, 0)[3], 0);
    assert_eq!(rgba_img.get_pixel(7, 0)[3], 255);
    assert_eq!(rgba_img.get_pixel(7, 0)[0], 255);
    assert_eq!(rgba_img.get_pixel(7, 0)[1], 0);

    // Auto-dispatch encode_image_tensor_to_png works for 4-channel RGBA too
    let (png_auto, _, _) = encode_image_tensor_to_png(&rgba_arr).unwrap();
    assert_eq!(image::load_from_memory(&png_auto).unwrap().color(), ColorType::Rgba8);

    // 4. Cosine-blended tiled VAE encode matches untiled encode on shift-invariant 4x downsampler
    let img = MlxArray::from_slice_f32(&det_f32_vec(128 * 128 * 4, 77, 0.8), &[1, 128, 128, 4]).unwrap();
    let downsample_4x = |tile: &MlxArray| {
        let s = tile.shape();
        let (b, h, w, c) = (s[0], s[1], s[2], s[3]);
        // Exact 4x4 block average -> [b, h/4, w/4, c]
        let reshaped = tile.reshape(&[b, h / 4, 4, w / 4, 4, c])?;
        ops::mean_axes(&reshaped, &[2, 4], false)
    };
    let untiled = downsample_4x(&img).unwrap();
    let tiled = encode_nhwc_tiled(&img, 4, 4, (64, 64), (16, 16), downsample_4x).unwrap();
    let tile_diff = max_abs_diff(&untiled, &tiled);
    assert!(tile_diff < 1e-4, "tiled VAE encode seam error too high: {tile_diff}");
}

#[test]
fn test_exif_orientation_alpha_white_composite_and_32px_alignment() {
    let _mlx_guard = init_test_mlx();

    // 1. Resolution 32-pixel alignment
    assert_eq!(normalize_image_dimension(1024), 1024);
    assert_eq!(normalize_image_dimension(1000), 992);
    assert_eq!(normalize_image_dimension(500), 480);
    assert_eq!(normalize_image_dimension(64), 64);
    assert_eq!(normalize_image_dimension(16), 64);
    assert_eq!(normalize_image_dimension(5000), 4096);

    // 2. EXIF Orientation correction (JPEG Orientation=6 [90 CW] & PNG eXIf Orientation=8 [270 CW])
    // Create a 32x16 landscape source where the left half is pure red and the right half is pure blue.
    let mut raw_img = RgbImage::new(32, 16);
    for y in 0..16 {
        for x in 0..32 {
            raw_img.put_pixel(x, y, if x < 16 { Rgb([250, 10, 10]) } else { Rgb([10, 10, 250]) });
        }
    }
    let mut jpeg_buf = Cursor::new(Vec::new());
    raw_img.write_to(&mut jpeg_buf, ImageFormat::Jpeg).unwrap();
    let jpeg_rot6 = inject_jpeg_exif_orientation(&jpeg_buf.into_inner(), 6);
    let oriented_jpeg = decode_oriented_image(&jpeg_rot6).unwrap();
    // 90 deg CW rotates 32x16 -> 16x32, with red on top half (y < 16) and blue on bottom half (y >= 16)!
    assert_eq!((oriented_jpeg.width(), oriented_jpeg.height()), (16, 32));
    let j_rgb = oriented_jpeg.to_rgb8();
    assert!(j_rgb.get_pixel(8, 4)[0] > 200 && j_rgb.get_pixel(8, 4)[2] < 60, "top should be red");
    assert!(j_rgb.get_pixel(8, 28)[2] > 200 && j_rgb.get_pixel(8, 28)[0] < 60, "bottom should be blue");

    // PNG with eXIf Orientation=8 (270 CW / 90 CCW): 32x16 -> 16x32, blue on top, red on bottom!
    let mut png_buf = Cursor::new(Vec::new());
    raw_img.write_to(&mut png_buf, ImageFormat::Png).unwrap();
    let png_rot8 = inject_png_exif_orientation(&png_buf.into_inner(), 8);
    let oriented_png = decode_oriented_image(&png_rot8).unwrap();
    assert_eq!((oriented_png.width(), oriented_png.height()), (16, 32));
    let p_rgb = oriented_png.to_rgb8();
    assert_eq!(p_rgb.get_pixel(8, 4), &Rgb([10, 10, 250]), "top should be blue after 270 CW");
    assert_eq!(p_rgb.get_pixel(8, 28), &Rgb([250, 10, 10]), "bottom should be red after 270 CW");

    // 3. Alpha channel white-background compositing (prevents garbage RGB under alpha==0)
    let mut rgba = RgbaImage::new(4, 1);
    rgba.put_pixel(0, 0, Rgba([255, 0, 255, 0])); // fully transparent garbage magenta -> MUST become white
    rgba.put_pixel(1, 0, Rgba([0, 0, 0, 128])); // 50% black over white -> ~127 gray
    rgba.put_pixel(2, 0, Rgba([10, 20, 30, 255])); // opaque -> exact identity
    rgba.put_pixel(3, 0, Rgba([200, 100, 50, 0])); // fully transparent garbage -> MUST become white

    let comp = composite_alpha_over_white(&image::DynamicImage::ImageRgba8(rgba.clone()));
    assert_eq!(comp.get_pixel(0, 0), &Rgb([255, 255, 255]));
    assert!((comp.get_pixel(1, 0)[0] as i32 - 127).abs() <= 1);
    assert_eq!(comp.get_pixel(2, 0), &Rgb([10, 20, 30]));
    assert_eq!(comp.get_pixel(3, 0), &Rgb([255, 255, 255]));

    // End-to-end PNG bytes -> decode_image_bytes_to_rgb_tensor
    let mut alpha_png = Cursor::new(Vec::new());
    rgba.write_to(&mut alpha_png, ImageFormat::Png).unwrap();
    let tensor = decode_image_bytes_to_rgb_tensor(&alpha_png.into_inner(), 4, 1).unwrap();
    let vals = tensor.to_vec_f32().unwrap();
    // Pixel 0 is pure white -> [+1.0, +1.0, +1.0]
    assert!((vals[0] - 1.0).abs() < 1e-5 && (vals[1] - 1.0).abs() < 1e-5 && (vals[2] - 1.0).abs() < 1e-5);
    // Pixel 2 is (10, 20, 30) -> (c / 255 * 2 - 1)
    assert!((vals[6] - (10.0 / 255.0 * 2.0 - 1.0)).abs() < 1e-4);
}

// ============================================================================
// 3. Base `mu` unclamped high-res extrapolation, Compiled Euler step, Empty negative CFG, cfg_end
// ============================================================================

#[test]
fn test_base_mu_high_res_extrapolation_compiled_euler_and_cfg_policies() {
    let _mlx_guard = init_test_mlx();

    // 1. Base model dynamic shifting `mu` extrapolates linearly beyond max_image_seq_len (NO clamp!)
    let sched_cfg = SchedulerConfig {
        num_train_timesteps: 1000,
        shift: 1.0,
        use_dynamic_shifting: true,
        base_shift: 0.5,
        max_shift: 0.9,
        base_image_seq_len: 256,
        max_image_seq_len: 8192,
        shift_terminal: None,
    };
    let seq_2048 = 128 * 128; // 2048x2048 -> 16384 tokens (> 8192)
    let sched_hi = FlowMatchEulerDiscreteScheduler::new(None, &sched_cfg, 10, Some(seq_2048));
    let m = (0.9f32 - 0.5f32) / (8192.0f32 - 256.0f32);
    let b = 0.5f32 - m * 256.0f32;
    let mu_unclamped = m * (seq_2048 as f32) + b;
    assert!(mu_unclamped > 1.3, "expected mu > 1.3 at 2048^2, got {mu_unclamped}");
    // Step 5 has t = 0.5 -> s = exp(mu) / (exp(mu) + 1)
    let expected_s5 = mu_unclamped.exp() / (mu_unclamped.exp() + 1.0);
    let clamped_s5 = 0.9f32.exp() / (0.9f32.exp() + 1.0);
    assert!(
        (sched_hi.sigmas[5] - expected_s5).abs() < 1e-6,
        "2048^2 sigma[5]={} != unclamped {expected_s5}",
        sched_hi.sigmas[5]
    );
    assert!(
        (sched_hi.sigmas[5] - clamped_s5).abs() > 0.05,
        "2048^2 sigma[5] should strictly differ from clamped shift"
    );

    // Low-res seq < 256 extrapolates below base_shift=0.5 too
    let sched_lo = FlowMatchEulerDiscreteScheduler::new(None, &sched_cfg, 10, Some(64));
    let mu_lo = m * 64.0 + b;
    let expected_lo5 = mu_lo.exp() / (mu_lo.exp() + 1.0);
    assert!((sched_lo.sigmas[5] - expected_lo5).abs() < 1e-6);

    // 2. Compiled Euler step matches uncompiled across shapes and dtypes (shapeless=true)
    for (shape, dt) in [
        (vec![1, 16, 64], Dtype::BFloat16),
        (vec![1, 24, 64], Dtype::Float16),
        (vec![2, 12, 32], Dtype::Float32),
    ] {
        let n: usize = shape.iter().map(|&v| v as usize).product();
        let lat = MlxArray::from_slice_f32(&det_f32_vec(n, 81, 1.0), &shape)
            .unwrap()
            .astype(dt)
            .unwrap();
        let noise = MlxArray::from_slice_f32(&det_f32_vec(n, 82, 0.5), &shape)
            .unwrap()
            .astype(dt)
            .unwrap();
        let compiled_out = sched_hi.step(&noise, 2, &lat).unwrap();
        let eager_out = sched_hi.step_uncompiled(&noise, 2, &lat).unwrap();
        assert_eq!(compiled_out.dtype(), dt);
        assert!(max_abs_diff(&compiled_out, &eager_out) < 1e-5);
    }

    // 3. Empty negative_prompt enables unconditional CFG (mapped to " ") + Turbo guidance policies
    assert_eq!(
        resolve_cfg_negative_prompt(false, 4.0, Some(""), TurboGuidancePolicy::WarnAndAllow).unwrap(),
        Some(" ".to_string())
    );
    assert_eq!(
        resolve_cfg_negative_prompt(false, 4.0, Some("   "), TurboGuidancePolicy::WarnAndAllow).unwrap(),
        Some(" ".to_string())
    );
    assert_eq!(
        resolve_cfg_negative_prompt(false, 4.0, Some("blurry"), TurboGuidancePolicy::WarnAndAllow).unwrap(),
        Some("blurry".to_string())
    );
    assert_eq!(
        resolve_cfg_negative_prompt(false, 4.0, None, TurboGuidancePolicy::WarnAndAllow).unwrap(),
        None
    );
    assert_eq!(
        resolve_cfg_negative_prompt(false, 1.0, Some(""), TurboGuidancePolicy::WarnAndAllow).unwrap(),
        None
    );
    assert_eq!(
        resolve_cfg_negative_prompt(true, 4.0, Some(""), TurboGuidancePolicy::WarnAndAllow).unwrap(),
        Some(" ".to_string())
    );
    assert_eq!(
        resolve_cfg_negative_prompt(true, 4.0, Some(""), TurboGuidancePolicy::WarnAndDisable).unwrap(),
        None
    );
    assert!(
        resolve_cfg_negative_prompt(true, 4.0, Some(""), TurboGuidancePolicy::Reject).is_err()
    );
    assert_eq!(
        resolve_cfg_negative_prompt(true, 1.0, None, TurboGuidancePolicy::Reject).unwrap(),
        None
    );

    // 4. cfg_end truncation
    assert_eq!(cfg_end_cutoff(28, None).unwrap(), 28);
    assert_eq!(cfg_end_cutoff(28, Some(0.5)).unwrap(), 14);
    assert_eq!(cfg_end_cutoff(4, Some(0.1)).unwrap(), 1);
    assert_eq!(cfg_end_cutoff(10, Some(1.0)).unwrap(), 10);
    assert!(cfg_end_cutoff(10, Some(0.0)).is_err());
    assert!(cfg_end_cutoff(10, Some(1.2)).is_err());

    // 5. Turbo default steps & ComputePrecision / QuantizeOption RAM auto-selection
    let hw_m5_128 = HardwareProfile {
        chip_name: "Apple M5 Max".into(),
        total_ram_bytes: 128 * GIB,
        metal_wired_limit_bytes: 96 * GIB,
        has_metal4_nax: true,
    };
    let hw_m1_16 = HardwareProfile {
        chip_name: "Apple M1 Pro".into(),
        total_ram_bytes: 16 * GIB,
        metal_wired_limit_bytes: 11 * GIB,
        has_metal4_nax: false,
    };
    let hw_m3_24 = HardwareProfile {
        chip_name: "Apple M3".into(),
        total_ram_bytes: 24 * GIB,
        metal_wired_limit_bytes: 18 * GIB,
        has_metal4_nax: false,
    };
    let hw_m3_36 = HardwareProfile {
        chip_name: "Apple M3 Max".into(),
        total_ram_bytes: 36 * GIB,
        metal_wired_limit_bytes: 27 * GIB,
        has_metal4_nax: false,
    };

    assert_eq!(QuantizeOption::resolve(&hw_m1_16, &json!({"quantize": "auto"})).unwrap(), QuantizeOption::Q4);
    assert_eq!(QuantizeOption::resolve(&hw_m3_24, &json!({"quantize": "auto"})).unwrap(), QuantizeOption::Q6);
    assert_eq!(QuantizeOption::resolve(&hw_m3_36, &json!({"quantize": "auto"})).unwrap(), QuantizeOption::Q8);
    assert_eq!(QuantizeOption::resolve(&hw_m5_128, &json!({"quantize": "auto"})).unwrap(), QuantizeOption::None);
    assert_eq!(ComputePrecision::for_hardware(&hw_m1_16), ComputePrecision::Fp16);
    assert_eq!(ComputePrecision::for_hardware(&hw_m5_128), ComputePrecision::Bf16);

    let opts_turbo = ImageRuntimeOptions::from_params(&json!({}), &hw_m5_128, true).unwrap();
    assert_eq!(opts_turbo.default_steps, QWEN21_TURBO_DEFAULT_STEPS);
    assert!(!opts_turbo.apply_final_norm, "official pre-final-norm default must be false");

    // Verify Q4 < Q6 < Q8 < BF16 budget ordering
    let entry = ModelEntry {
        id: "qwen21".into(),
        name: "Qwen21".into(),
        path: PathBuf::from("/tmp/dummy"),
        kind: ModelKind::Image,
        arch: ArchitectureId::QwenImage21,
        capabilities: ModelCapabilities::default(),
        disk_bytes: 31 * GIB,
        default_params: json!({}),
    };
    let factory = ImageFactory::new();
    let b4 = factory.plan_budget(&entry, &json!({"quantize": 4}), &hw_m5_128).unwrap();
    let b6 = factory.plan_budget(&entry, &json!({"quantize": 6}), &hw_m5_128).unwrap();
    let b8 = factory.plan_budget(&entry, &json!({"quantize": 8}), &hw_m5_128).unwrap();
    let bbf = factory.plan_budget(&entry, &json!({"quantize": "none"}), &hw_m5_128).unwrap();
    assert!(b4.dit_bytes < b6.dit_bytes && b6.dit_bytes < b8.dit_bytes && b8.dit_bytes < bbf.dit_bytes);
}

// ============================================================================
// 4. DiT Full End-to-End Synthetic Verification:
//    RoPE LUT, AdaLN Precompute, CompiledFn + Resolution Switch, CFG batch=2 + Padding Mask,
//    StepCache (FBCache & TeaCache), ComputePrecision FP16, and LoRA Offline Baking
// ============================================================================

#[test]
fn test_dit_rope_lut_compile_cfg_batched_mask_stepcache_fp16_and_lora() {
    let _mlx_guard = init_test_mlx();

    // 1. RoPE GPU LUT matches exact analytic computation (< 1e-6)
    let rope = Qwen21Rope::new(10_000.0, [16, 56, 56]);
    for (t_len, lh, lw) in [(5, 4, 4), (17, 7, 9), (32, 16, 12)] {
        let (c_lut, s_lut) = rope.compute_cos_sin(t_len, lh, lw).unwrap();
        let (c_ana, s_ana) = rope.compute_cos_sin_analytic(t_len, lh, lw).unwrap();
        assert!(max_abs_diff(&c_lut, &c_ana) < 1e-6);
        assert!(max_abs_diff(&s_lut, &s_ana) < 1e-6);
    }

    // 2. Compiled gated_residual parity
    let gx = MlxArray::from_slice_f32(&det_f32_vec(2 * 16 * 32, 91, 1.0), &[2, 16, 32]).unwrap();
    let gg = MlxArray::from_slice_f32(&det_f32_vec(32, 92, 0.8), &[1, 1, 32]).unwrap();
    let gy = MlxArray::from_slice_f32(&det_f32_vec(2 * 16 * 32, 93, 0.5), &[2, 16, 32]).unwrap();
    let gr_compiled = gated_residual(&gx, &gg, &gy).unwrap();
    let gr_ref = gx.add(&ops::tanh(&gg).unwrap().mul(&gy).unwrap()).unwrap();
    assert!(max_abs_diff(&gr_compiled, &gr_ref) < 1e-5);

    // Build synthetic 2-layer DiT checkpoint
    let tmp = TempDirGuard::new("dit");
    let (_, cfg) = build_synthetic_dit_checkpoint(tmp.path());
    let loader = SafetensorsLoader::open(tmp.path().join("transformer")).unwrap();

    let mut dit_compiled = QwenImage21Transformer::load_from_loader(
        &loader,
        cfg.clone(),
        QuantizeOption::None,
        ComputePrecision::Bf16,
        &LoraBank::empty(),
        true,
    )
    .unwrap();
    assert!(dit_compiled.has_packed_projections());

    let mut dit_eager = QwenImage21Transformer::load_from_loader(
        &loader,
        cfg.clone(),
        QuantizeOption::None,
        ComputePrecision::Bf16,
        &LoraBank::empty(),
        false,
    )
    .unwrap();

    let lat_4x4 = MlxArray::from_slice_f32(&det_f32_vec(16 * 16, 201, 0.7), &[1, 16, 16])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let enc_pos = MlxArray::from_slice_f32(&det_f32_vec(7 * 64, 202, 0.5), &[1, 7, 64])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let enc_neg = MlxArray::from_slice_f32(&det_f32_vec(3 * 64, 203, 0.5), &[1, 3, 64])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();

    // 3. CompiledFn forward matches eager forward (< 1e-3) + safe resolution switching
    let out_compiled_4x4 = dit_compiled
        .forward_step(&lat_4x4, &enc_pos, 1, 0.85, 4, 4, None)
        .unwrap();
    let out_eager_4x4 = dit_eager
        .forward_step(&lat_4x4, &enc_pos, 1, 0.85, 4, 4, None)
        .unwrap();
    let diff_4x4 = max_abs_diff(&out_compiled_4x4, &out_eager_4x4);
    assert!(diff_4x4 < 1e-3, "CompiledFn vs eager DiT diff: {diff_4x4}");
    assert_eq!(dit_compiled.compiled_graph_count(), 1);

    // Switch resolution to 6x4 (24 tokens) and different text_len=3 — must compile separate key cleanly!
    let lat_6x4 = MlxArray::from_slice_f32(&det_f32_vec(24 * 16, 204, 0.7), &[1, 24, 16])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let out_compiled_6x4 = dit_compiled
        .forward_step(&lat_6x4, &enc_neg, 2, 0.65, 6, 4, None)
        .unwrap();
    let out_eager_6x4 = dit_eager
        .forward_step(&lat_6x4, &enc_neg, 2, 0.65, 6, 4, None)
        .unwrap();
    assert!(max_abs_diff(&out_compiled_6x4, &out_eager_6x4) < 1e-3);
    assert_eq!(dit_compiled.compiled_graph_count(), 2);

    // Independent geometry cache reuses (7, 4, 4) across different prompt_gen_id!
    let geom_before = dit_compiled.geometry_cache_len();
    let _ = dit_compiled
        .forward_step(&lat_4x4, &enc_pos, 999, 0.85, 4, 4, None)
        .unwrap();
    assert_eq!(dit_compiled.geometry_cache_len(), geom_before);

    // 4. Precomputed AdaLN schedule (M=4 batched GEMM) matches single-step (M=1 GEMV) within 1 BF16 ULP
    let sigmas = [0.95f32, 0.75, 0.45, 0.20];
    let (tembs, mods) = dit_compiled.precompute_step_modulations(&sigmas).unwrap();
    assert_eq!(tembs.shape(), vec![4, cfg.inner_dim() as i32]);
    let out_prep = dit_compiled
        .forward_step_prepared(&lat_4x4, &enc_pos, 1, &mods[1], 4, 4, None, None)
        .unwrap();
    let out_direct = dit_compiled
        .forward_step(&lat_4x4, &enc_pos, 1, sigmas[1], 4, 4, None)
        .unwrap();
    let (prep_max, prep_mean) = diff_stats(&out_prep, &out_direct);
    assert!(
        prep_max <= 0.008 && prep_mean < 1e-3,
        "precompute_step_modulations vs single-step diff: max={prep_max}, mean={prep_mean}"
    );

    // 5. CFG batch=2 merged forward with mismatched prompt lengths (T_pos=7 vs T_neg=3)
    //    matches two separate B=1 forward_step calls (< 1e-3)!
    let ref_pos = dit_eager
        .forward_step(&lat_4x4, &enc_pos, 10, sigmas[0], 4, 4, None)
        .unwrap();
    let ref_neg = dit_eager
        .forward_step(&lat_4x4, &enc_neg, 11, sigmas[0], 4, 4, None)
        .unwrap();

    let cfg_batch = dit_compiled
        .prepare_cfg_batch(&enc_pos, 10, &enc_neg, 11, 4, 4)
        .unwrap();
    assert!(cfg_batch.attn_mask_b2.is_some(), "mismatched T_pos/T_neg must create key-padding mask");
    let (batched_pos, batched_neg) = dit_compiled
        .forward_step_cfg_batched(&lat_4x4, &cfg_batch, &mods[0], None, None)
        .unwrap();
    let (cfg_pos_max, cfg_pos_mean) = diff_stats(&ref_pos, &batched_pos);
    let (cfg_neg_max, cfg_neg_mean) = diff_stats(&ref_neg, &batched_neg);
    assert!(
        cfg_pos_max <= 0.008 && cfg_neg_max <= 0.008 && cfg_pos_mean < 1e-3 && cfg_neg_mean < 1e-3,
        "CFG batch=2 BF16 mismatch vs separate B=1: pos=(max={cfg_pos_max}, mean={cfg_pos_mean}), neg=(max={cfg_neg_max}, mean={cfg_neg_mean})"
    );

    // Also verify F32 precision CFG batch=2 parity strictly < 1e-3
    let mut dit_f32 = QwenImage21Transformer::load_from_loader(
        &loader,
        cfg.clone(),
        QuantizeOption::None,
        ComputePrecision::F32,
        &LoraBank::empty(),
        true,
    )
    .unwrap();
    let f32_mods = dit_f32.prepare_single_step_modulation(sigmas[0]).unwrap();
    let f32_ref_pos = dit_f32
        .forward_step_prepared(&lat_4x4, &enc_pos, 10, &f32_mods, 4, 4, None, None)
        .unwrap();
    let f32_ref_neg = dit_f32
        .forward_step_prepared(&lat_4x4, &enc_neg, 11, &f32_mods, 4, 4, None, None)
        .unwrap();
    let f32_cfg = dit_f32
        .prepare_cfg_batch(&enc_pos, 10, &enc_neg, 11, 4, 4)
        .unwrap();
    let (f32_b_pos, f32_b_neg) = dit_f32
        .forward_step_cfg_batched(&lat_4x4, &f32_cfg, &f32_mods, None, None)
        .unwrap();
    let f32_pos_d = max_abs_diff(&f32_ref_pos, &f32_b_pos);
    let f32_neg_d = max_abs_diff(&f32_ref_neg, &f32_b_neg);
    assert!(
        f32_pos_d < 1e-3 && f32_neg_d < 1e-3,
        "CFG batch=2 F32 mismatch vs separate B=1: pos={f32_pos_d}, neg={f32_neg_d}"
    );

    // 6. Padding mask (`encoder_hidden_states_mask`) completely isolates masked trailing tokens
    let valid_part = MlxArray::from_slice_f32(&det_f32_vec(4 * 64, 210, 0.5), &[1, 4, 64])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let garbage_a = MlxArray::full(&[1, 2, 64], 50.0, Dtype::BFloat16).unwrap();
    let garbage_b = MlxArray::full(&[1, 2, 64], -75.0, Dtype::BFloat16).unwrap();
    let padded_a = ops::concatenate(&[&valid_part, &garbage_a], 1).unwrap();
    let padded_b = ops::concatenate(&[&valid_part, &garbage_b], 1).unwrap();
    let mask = MlxArray::from_slice_i32(&[1, 1, 1, 1, 0, 0], &[1, 6]).unwrap();

    let masked_a = dit_compiled
        .forward_step_with_mask(&lat_4x4, &padded_a, Some(&mask), 20, 0.8, 4, 4, None)
        .unwrap();
    let masked_b = dit_compiled
        .forward_step_with_mask(&lat_4x4, &padded_b, Some(&mask), 21, 0.8, 4, 4, None)
        .unwrap();
    let pad_leak = max_abs_diff(&masked_a, &masked_b);
    assert!(
        pad_leak < 1e-4,
        "masked padding tokens leaked into DiT output: max_diff={pad_leak}"
    );

    // 7. StepCache (FBCache & TeaCache) triggering + policy resolution
    assert_eq!(StepCachePolicy::resolve(4, true, None, None).unwrap(), StepCachePolicy::Disabled);
    assert_eq!(StepCachePolicy::resolve(8, true, None, None).unwrap(), StepCachePolicy::Disabled);
    assert_eq!(StepCachePolicy::resolve(8, false, None, None).unwrap(), StepCachePolicy::Disabled);
    assert_eq!(
        StepCachePolicy::resolve(12, false, None, None).unwrap(),
        StepCachePolicy::FirstBlock { threshold: 0.12 }
    );
    assert_eq!(
        StepCachePolicy::resolve(20, false, Some(0.0), None).unwrap(),
        StepCachePolicy::Disabled
    );
    assert_eq!(
        StepCachePolicy::resolve(4, true, Some(0.25), None).unwrap(),
        StepCachePolicy::FirstBlock { threshold: 0.25 }
    );

    // Trigger FBCache on synthetic 2-layer DiT with small step drift
    let trace = TraceRegistry::new(build_image_graph_spec("synth", 2));
    let mut fb = FirstBlockStepCache::new(0.5);
    let lat_near = lat_4x4
        .add(&MlxArray::full(&[1, 16, 16], 0.002, Dtype::BFloat16).unwrap())
        .unwrap();
    let _s0 = dit_compiled
        .forward_step_prepared(&lat_4x4, &enc_pos, 1, &mods[0], 4, 4, Some(&trace), Some(&mut fb))
        .unwrap();
    let _s1 = dit_compiled
        .forward_step_prepared(&lat_near, &enc_pos, 1, &mods[0], 4, 4, Some(&trace), Some(&mut fb))
        .unwrap();
    assert_eq!(fb.full_steps(), 1);
    assert_eq!(fb.skipped_steps(), 1, "FBCache must skip block 1 on tiny drift");
    let snap = trace.snapshot();
    assert_eq!(snap.node_counts[1], 2, "block 0 runs on both steps");
    assert_eq!(snap.node_counts[2], 1, "block 1 skipped on step 2");

    // TeaCache protects first/last 10% and skips exact count of interior steps
    let tea_indices: Vec<usize> = (0..20).collect();
    let tea_sigmas: Vec<f32> = (0..20).map(|i| 1.0 - (i as f32) / 20.0).collect();
    let (tea_tembs, _) = dit_compiled.precompute_step_modulations(&tea_sigmas).unwrap();
    let mut tea = TeaStepCache::from_signals(&tea_indices, &tea_tembs, 0.25, None).unwrap();
    assert!(tea.is_active());
    assert_eq!(tea.skip_steps().len(), 5);
    assert!(!tea.skip_steps().contains(&0) && !tea.skip_steps().contains(&1));
    assert!(!tea.skip_steps().contains(&18) && !tea.skip_steps().contains(&19));
    tea.store(out_compiled_4x4.clone());
    let first_skip = *tea.skip_steps().iter().min().unwrap();
    assert!(tea.reuse(first_skip).is_some());
    assert_eq!(tea.skipped_steps(), 1);

    // 8. ComputePrecision::Fp16 (M1/M2 fast path) + overflow guard clipping
    let overflow_in = MlxArray::from_slice_f32(&[-1e9, 0.5, 1e9], &[3])
        .unwrap()
        .astype(Dtype::Float16)
        .unwrap();
    let safe_bf16 = ComputePrecision::Fp16
        .to_stream(&overflow_in, Dtype::BFloat16)
        .unwrap();
    assert_eq!(safe_bf16.dtype(), Dtype::BFloat16);
    for v in safe_bf16.to_vec_f32().unwrap() {
        assert!(v.is_finite(), "FP16->BF16 to_stream must clamp inf to finite +/-65504");
    }

    let mut dit_fp16 = QwenImage21Transformer::load_from_loader(
        &loader,
        cfg.clone(),
        QuantizeOption::Q4,
        ComputePrecision::Fp16,
        &LoraBank::empty(),
        true,
    )
    .unwrap();
    let out_fp16 = dit_fp16
        .forward_step(&lat_4x4, &enc_pos, 1, 0.85, 4, 4, None)
        .unwrap();
    assert_eq!(out_fp16.dtype(), Dtype::BFloat16);
    for v in out_fp16.to_vec_f32().unwrap() {
        assert!(v.is_finite());
    }

    // 9. LoRA offline loading & baking (including `transformer.` prefix, `.alpha`, fused `gate_up`, and `.diff`)
    let rank = 4usize;
    let inner = cfg.inner_dim();
    let mlp_dim = inner * cfg.mlp_ratio;
    let lora_a_q = det_f32_vec(rank * inner, 301, 0.2);
    let lora_b_q = det_f32_vec(inner * rank, 302, 0.2);
    let lora_a_gu = det_f32_vec(rank * inner, 303, 0.15);
    let lora_b_gu = det_f32_vec((2 * mlp_dim) * rank, 304, 0.15);
    let norm_diff = det_f32_vec(cfg.attention_head_dim, 305, 0.1);
    let alpha_val = [8.0f32]; // alpha/rank = 8/4 = 2.0

    let lora_path = tmp.path().join("test_lora.safetensors");
    write_safetensors_file(
        &lora_path,
        &[
            (
                "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
                "F32",
                vec![rank, inner],
                f32_bytes(&lora_a_q),
            ),
            (
                "transformer.transformer_blocks.0.attn.to_q.lora_B.weight",
                "F32",
                vec![inner, rank],
                f32_bytes(&lora_b_q),
            ),
            (
                "transformer.transformer_blocks.0.attn.to_q.alpha",
                "F32",
                vec![1],
                f32_bytes(&alpha_val),
            ),
            (
                "diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_down.weight",
                "F32",
                vec![rank, inner],
                f32_bytes(&lora_a_gu),
            ),
            (
                "diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_up.weight",
                "F32",
                vec![2 * mlp_dim, rank],
                f32_bytes(&lora_b_gu),
            ),
            (
                "transformer_blocks.0.attn.norm_q.diff",
                "F32",
                vec![cfg.attention_head_dim],
                f32_bytes(&norm_diff),
            ),
        ],
    );

    let lora_bank = LoraBank::load(&[LoraSpec::new(&lora_path, 0.75)]).unwrap();
    assert_eq!(lora_bank.len(), 1);
    let mut dit_lora = QwenImage21Transformer::load_from_loader(
        &loader,
        cfg.clone(),
        QuantizeOption::None,
        ComputePrecision::Bf16,
        &lora_bank,
        true,
    )
    .unwrap();
    let out_with_lora = dit_lora
        .forward_step(&lat_4x4, &enc_pos, 1, 0.85, 4, 4, None)
        .unwrap();
    let lora_delta_effect = max_abs_diff(&out_compiled_4x4, &out_with_lora);
    assert!(
        lora_delta_effect > 1e-3,
        "baked LoRA must measurably change DiT output (got diff={lora_delta_effect})"
    );

    // Direct bake_lora_into_linear accuracy check on Dense and Quantized linear layers
    let w_orig = MlxArray::from_slice_f32(&det_f32_vec(64 * 64, 310, 0.2), &[64, 64]).unwrap();
    let x_lin = MlxArray::from_slice_f32(&det_f32_vec(4 * 64, 311, 0.5), &[4, 64]).unwrap();
    let la = MlxArray::from_slice_f32(&det_f32_vec(4 * 64, 312, 0.1), &[4, 64]).unwrap();
    let lb = MlxArray::from_slice_f32(&det_f32_vec(64 * 4, 313, 0.1), &[64, 4]).unwrap();
    let dense_lin = MaybeQuantizedLinear::Dense(Linear::from_weights(w_orig.clone(), None));
    let baked = bake_lora_into_linear(&dense_lin, &la, &lb, 0.5, Some(8.0)).unwrap();
    let y_baked = baked.forward(&x_lin).unwrap();
    // Reference: x @ W^T + (x @ A^T) @ B^T * (0.5 * 8 / 4)
    let y_ref = dense_lin
        .forward(&x_lin)
        .unwrap()
        .add(
            &x_lin
                .matmul(&la.transpose().unwrap())
                .unwrap()
                .matmul(&lb.transpose().unwrap())
                .unwrap()
                .mul(&MlxArray::from_f32(1.0))
                .unwrap(),
        )
        .unwrap();
    let bake_diff = max_abs_diff(&y_baked, &y_ref);
    assert!(bake_diff < 1e-3, "bake_lora_into_linear dense diff too large: {bake_diff}");

    // Also verify bake_lora_into_linear on a QuantizedLinear (Q8)
    let q8_lin = MaybeQuantizedLinear::Quantized(
        Linear::from_weights(w_orig.astype(Dtype::BFloat16).unwrap(), None)
            .quantize(64, 8, QuantMode::Affine)
            .unwrap(),
    );
    let q8_baked = bake_lora_into_linear(&q8_lin, &la, &lb, 0.5, Some(8.0)).unwrap();
    let y_q8_baked = q8_baked.forward(&x_lin.astype(Dtype::BFloat16).unwrap()).unwrap();
    let q8_bake_diff = max_abs_diff(&y_q8_baked, &y_ref);
    assert!(q8_bake_diff < 5e-2, "bake_lora_into_linear Q8 diff too large: {q8_bake_diff}");

    // Also verify clear_text_cache releases cached K/V cleanly
    assert!(dit_compiled.text_cache_len() > 0);
    dit_compiled.clear_text_cache();
    assert_eq!(dit_compiled.text_cache_len(), 0);
}

// ============================================================================
// 5. TextEncoder: `apply_final_norm`, SSD Background Prefetch Overlap, & Single-Pass Batch=2 CFG
// ============================================================================

#[test]
fn test_text_encoder_apply_final_norm_ssd_prefetch_and_single_pass_cfg_batch2() {
    let _mlx_guard = init_test_mlx();

    let tmp = TempDirGuard::new("text_enc");
    let cfg = build_synthetic_text_encoder_dir(tmp.path());

    // 1. Resident vs UnloadAfterEncode (SSD background prefetch + async_eval) parity
    let mut te_resident = Qwen21TextEncoder::load_with_options(
        tmp.path(),
        cfg.clone(),
        TextEncoderPolicy::Resident,
        8,
        false,
    )
    .unwrap();
    let mut te_stream = Qwen21TextEncoder::load_with_options(
        tmp.path(),
        cfg.clone(),
        TextEncoderPolicy::UnloadAfterEncode,
        8,
        false,
    )
    .unwrap();
    assert!(!te_resident.apply_final_norm());
    assert!(!te_stream.apply_final_norm());

    let p_short = "red cat";
    let p_long = "blue dog on sunny wooden table with warm morning light";

    let (res_short, _) = te_resident.encode_prompt(p_short).unwrap();
    let (res_long, _) = te_resident.encode_prompt(p_long).unwrap();
    assert!(res_long.seq_len > res_short.seq_len, "prompts must have different lengths");

    // 2. CFG pair on UnloadAfterEncode packs BOTH cache misses into ONE batch=2 streaming disk scan!
    assert_eq!(te_stream.stream_passes(), 0);
    let ((st_short, hit_s), (st_long, hit_l)) =
        te_stream.encode_prompt_pair(p_short, p_long).unwrap();
    assert!(!hit_s && !hit_l);
    assert_eq!(
        te_stream.stream_passes(),
        1,
        "CFG [pos, neg] misses must execute in a SINGLE batch=2 disk pass (not 2!)"
    );

    let diff_short = max_abs_diff(&res_short.prompt_embeds, &st_short.prompt_embeds);
    let diff_long = max_abs_diff(&res_long.prompt_embeds, &st_long.prompt_embeds);
    assert!(
        diff_short < 1e-2 && diff_long < 1e-2,
        "batched SSD stream mismatch vs Resident B=1: short={diff_short}, long={diff_long}"
    );

    // Second call hits LRU cache -> 0 additional stream passes
    let ((_, hit2_s), (_, hit2_l)) = te_stream.encode_prompt_pair(p_short, p_long).unwrap();
    assert!(hit2_s && hit2_l);
    assert_eq!(te_stream.stream_passes(), 1);

    // 3. `apply_final_norm` switch clears cache and matches final norm scaling
    te_resident.set_apply_final_norm(true);
    assert!(te_resident.apply_final_norm());
    let (res_normed, hit_after_toggle) = te_resident.encode_prompt(p_short).unwrap();
    assert!(!hit_after_toggle, "toggling apply_final_norm must invalidate cached embeddings");
    let norm_toggle_diff = max_abs_diff(&res_short.prompt_embeds, &res_normed.prompt_embeds);
    assert!(
        norm_toggle_diff > 0.5,
        "apply_final_norm=true (weight=3.0) must clearly differ from pre-final-norm (diff={norm_toggle_diff})"
    );

    // Verify streamed SsdLayerStream with apply_final_norm=true matches Resident apply_final_norm=true
    let mut te_ssd_normed = Qwen21TextEncoder::load_with_options(
        tmp.path(),
        cfg,
        TextEncoderPolicy::SsdLayerStream,
        4,
        true,
    )
    .unwrap();
    let (ssd_normed, _) = te_ssd_normed.encode_prompt(p_short).unwrap();
    let diff_normed = max_abs_diff(&res_normed.prompt_embeds, &ssd_normed.prompt_embeds);
    assert!(
        diff_normed < 1e-2,
        "SsdLayerStream apply_final_norm=true mismatch vs Resident: {diff_normed}"
    );
}

// ============================================================================
// 6. Server HTTP parameter passthrough & validation (cfg_end, step_cache, output_rgba)
// ============================================================================

struct CaptureParamsBackend {
    captured: Arc<Mutex<Vec<GenerateImageParams>>>,
}

#[async_trait]
impl ImageBackend for CaptureParamsBackend {
    fn defaults(&self) -> ImageGenerationDefaults {
        ImageGenerationDefaults {
            width: 512,
            height: 512,
            steps: 8,
            guidance: 1.0,
        }
    }

    async fn generate(
        &self,
        params: GenerateImageParams,
        _state: Arc<WorkerServerState>,
        permit: OwnedSemaphorePermit,
    ) -> (
        Result<GeneratedImageResult, ImageError>,
        Option<OwnedSemaphorePermit>,
    ) {
        self.captured
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(params.clone());
        let img = RgbImage::new(8, 8);
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png).unwrap();
        (
            Ok(GeneratedImageResult {
                png_bytes: buf.into_inner(),
                width: params.width,
                height: params.height,
                seed: params.seed,
                steps_executed: params.steps,
                elapsed_secs: 0.001,
                steps_per_sec: 1000.0,
                prompt_cache_hit: false,
            }),
            Some(permit),
        )
    }
}

#[tokio::test]
async fn test_server_accepts_and_validates_cfg_end_step_cache_and_rgba_params() {
    let entry = ModelEntry {
        id: "qwen21".into(),
        name: "Qwen21".into(),
        path: PathBuf::from("/tmp/dummy"),
        kind: ModelKind::Image,
        arch: ArchitectureId::QwenImage21,
        capabilities: ModelCapabilities::default(),
        disk_bytes: 31 * GIB,
        default_params: json!({}),
    };
    let trace = Arc::new(TraceRegistry::new(build_image_graph_spec(&entry.id, 32)));
    let server_state = Arc::new(WorkerServerState::new(entry, trace));
    let captured = Arc::new(Mutex::new(Vec::new()));
    let backend: Arc<dyn ImageBackend> = Arc::new(CaptureParamsBackend {
        captured: Arc::clone(&captured),
    });
    let app = build_image_router(server_state, backend);

    // Valid request with empty negative_prompt, cfg_end, step_cache_threshold, output_rgba
    let ok_req = Request::builder()
        .method("POST")
        .uri("/v1/images/generations")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "prompt": "transparent sticker of a fox",
                "negative_prompt": "",
                "width": 512,
                "height": 512,
                "steps": 12,
                "guidance": 4.0,
                "cfg_end": 0.5,
                "step_cache_threshold": 0.12,
                "output_rgba": true
            })
            .to_string(),
        ))
        .unwrap();
    let ok_resp = app.clone().oneshot(ok_req).await.unwrap();
    assert_eq!(ok_resp.status(), StatusCode::OK);
    {
        let recorded = captured.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].negative_prompt.as_deref(), Some(""));
        assert_eq!(recorded[0].cfg_end, Some(0.5));
        assert_eq!(recorded[0].step_cache_threshold, Some(0.12));
        assert!(recorded[0].output_rgba);
    }

    // Invalid cfg_end = 0.0 -> 400 Bad Request
    let bad_cfg_end = Request::builder()
        .method("POST")
        .uri("/v1/images/generations")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({"prompt": "x", "width": 512, "height": 512, "cfg_end": 0.0}).to_string(),
        ))
        .unwrap();
    assert_eq!(
        app.clone().oneshot(bad_cfg_end).await.unwrap().status(),
        StatusCode::BAD_REQUEST
    );

    // Invalid step_cache_ratio = 1.0 -> 400 Bad Request
    let bad_ratio = Request::builder()
        .method("POST")
        .uri("/v1/images/generations")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({"prompt": "x", "width": 512, "height": 512, "step_cache_ratio": 1.0}).to_string(),
        ))
        .unwrap();
    assert_eq!(
        app.oneshot(bad_ratio).await.unwrap().status(),
        StatusCode::BAD_REQUEST
    );
}
