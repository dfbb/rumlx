//! Final Carbon + Astra dual-audit Pass B regression suite covering all 10 fatal defect fixes:
//! 1. Stochastic draft density `[1, V]` shape alignment, strict `temperature <= 0.0` Greedy gate,
//!    exact `res.full_log_density` propagation (with penalties/top_p/min_p/temperature), and
//!    `InklingSmall` 8-head MTP cascading `step_hist`.
//! 2. `InklingSmall` raw checkpoint `attn.rel_logits_proj.proj` key loading (trunk + MTP).
//! 3. `InklingSmall` 8-head MTP long-prompt (>64 tok) `base` anchor + 0-accept exact rollback +
//!    cache-gap reset.
//! 4. `InklingSmall` 3D MLX `shared_experts` flattening (`shared_experts_to_dense`), NVFP4
//!    `global_scale`, `oQh v2` Trellis (`SafetensorsLoader::load_linear`), and `hf_quant_config.json`
//!    fallback.
//! 5. `Qwen35` quantized GGUF `token_embd.weight` (`RawEmbedRows`) + `with_tied_linear` output.
//! 6. `Qwen35` production 1M YaRN wiring (`models/mod.rs`), fused GGUF (`attn_qkv_gate`,
//!    `ssm_beta_alpha`, `ffn_gate_up_exps`), per-expert quantized MoE stacking (Affine & NVFP4
//!    `global_scale`), Base VLM `language_model.` prefix + missing `lm_head` fallback, and
//!    Trellis/ModelOpt MTP detection.
//! 7. `Gemma4ChatAdapter` mandatory `<bos>` (`id=2`) + non-thinking empty
//!    `<|channel>thought\n<channel|>` suppression block.
//! 8. `Gemma4` missing same-type donor rejection, `store_logical_into_ring` wrapped snapshot-less
//!    rollback (`keep < w`), and request-private `Gemma4Cache::latest_shared_kv` isolation.
//! 9. `DeepSeek-V4.1` NVFP4 `global_scale` in `extract_wo_a_weight_3d`, unified per-table
//!    `omlx_deepseek_v41.engram_tables` manifest / external shards / `global_scale` / `inspect_linear`
//!    across RAM & SSD Engram backends + Pass A memory billing consistency, and Trellis DSpark probe.
//! 10. `DeepSeek-V4.1` image-masked speculative verify partial rollback bit-exact Engram history
//!     parity with serial decode.

#![recursion_limit = "256"]

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use half::{bf16, f16};
use rumlx_core::{ArchitectureId, HardwareProfile, ModelCapabilities, ModelEntry, ModelKind};
use rumlx_llm::{
    ChatMessage, ChatOptions, DEEPSEEK_ENGRAM_SSD_CACHE_MAX_BYTES, DeepSeekV41Cache,
    DeepSeekV41FlashModel, GEMMA4_DEFAULT_BOS_ID, Gemma4AssistantState, Gemma4Cache,
    Gemma4ChatAdapter, Gemma4Config, Gemma4Model, Gemma4SlidingRingCache, GenericDraftDensity,
    HiddenTap, HiddenTapKind, Inkling2DSparkConfig, Inkling2DSparkDrafter, InklingSmallModel,
    InklingSmallMtpState, LlmEffectiveParams, LlmFactory, LlmModel, LlmWeightBreakdown,
    LogitsMode, ModelChatAdapter, PLE_ROW_CACHE_MAX_BYTES, PleMode, Qwen4Tokenizer, Qwen35Model,
    ResolvedPleMode, SpeculativeCapability, build_draft_step_history, extract_wo_a_weight_3d,
    load_hf_quant_config_fallback, load_llm_model, sample_generic_draft_step,
    shared_experts_to_dense_tensor,
};
use rumlx_mlx::kernels::trellis::{TrellisCode, trellis_rot_in_for};
use rumlx_mlx::kernels::{GpuSamplingConfig, gpu_sample_with_density};
use rumlx_mlx::nn::{
    Embedding, Linear, MaybeQuantizedEmbedding, MaybeQuantizedLinear, QuantizedLinear, RmsNorm,
    RmsNormConfig,
};
use rumlx_mlx::{Dtype, MlxArray, QuantMode, eval, ops};
use safetensors::tensor::{Dtype as StDtype, TensorView};
use serde_json::json;
use tempfile::TempDir;

// ============================================================================
// Shared deterministic tensor & serialization helpers
// ============================================================================

fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / ((1u32 << 31) as f32) - 0.5;
        out.push(u * 2.0 * scale);
    }
    out
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    out
}

fn u32_to_le_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            if x.is_infinite() && y.is_infinite() && x.is_sign_positive() == y.is_sign_positive() {
                0.0
            } else {
                (x - y).abs()
            }
        })
        .fold(0.0f32, f32::max)
}

fn max_abs_diff_arr(a: &MlxArray, b: &MlxArray) -> f32 {
    let af = a.astype(Dtype::Float32).unwrap();
    let bf = b.astype(Dtype::Float32).unwrap();
    eval(&[&af, &bf]).unwrap();
    max_abs_diff_f32(&af.to_vec_f32().unwrap(), &bf.to_vec_f32().unwrap())
}

struct OwnedTensor {
    dtype: StDtype,
    shape: Vec<usize>,
    data: Vec<u8>,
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

fn add_bf16(
    map: &mut HashMap<String, OwnedTensor>,
    name: impl Into<String>,
    shape: &[usize],
    seed: u64,
    scale: f32,
) {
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

fn add_f32(
    map: &mut HashMap<String, OwnedTensor>,
    name: impl Into<String>,
    shape: &[usize],
    vals: Vec<f32>,
) {
    map.insert(
        name.into(),
        OwnedTensor {
            dtype: StDtype::F32,
            shape: shape.to_vec(),
            data: f32_to_le_bytes(&vals),
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn add_affine_quant_2d(
    map: &mut HashMap<String, OwnedTensor>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    bits: i32,
    group_size: i32,
    seed: u64,
    scale: f32,
) {
    let vals = det_f32(seed, out_dim * in_dim, scale);
    let arr = MlxArray::from_slice_f32(&vals, &[out_dim as i32, in_dim as i32])
        .unwrap()
        .astype(Dtype::BFloat16)
        .unwrap();
    let (qw, qs, qb) = ops::quantize(&arr, Some(group_size), Some(bits), "affine").unwrap();
    let qb = qb.expect("affine biases");
    eval(&[&qw, &qs, &qb]).unwrap();
    map.insert(
        format!("{prefix}.weight"),
        OwnedTensor {
            dtype: StDtype::U32,
            shape: qw.shape().iter().map(|&d| d as usize).collect(),
            data: u32_to_le_bytes(&qw.to_vec_u32().unwrap()),
        },
    );
    map.insert(
        format!("{prefix}.scales"),
        OwnedTensor {
            dtype: StDtype::BF16,
            shape: qs.shape().iter().map(|&d| d as usize).collect(),
            data: f32_to_bf16_bytes(&qs.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap()),
        },
    );
    map.insert(
        format!("{prefix}.biases"),
        OwnedTensor {
            dtype: StDtype::BF16,
            shape: qb.shape().iter().map(|&d| d as usize).collect(),
            data: f32_to_bf16_bytes(&qb.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap()),
        },
    );
}

fn add_nvfp4_quant_2d(
    map: &mut HashMap<String, OwnedTensor>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    global_scale_val: f32,
    seed: u64,
    scale: f32,
) {
    let vals = det_f32(seed, out_dim * in_dim, scale);
    let arr = MlxArray::from_slice_f32(&vals, &[out_dim as i32, in_dim as i32]).unwrap();
    let gs = MlxArray::from_f32(global_scale_val);
    let (qw, qs, _) =
        ops::quantize_with_global_scale(&arr, Some(16), Some(4), "nvfp4", Some(&gs)).unwrap();
    eval(&[&qw, &qs]).unwrap();
    map.insert(
        format!("{prefix}.weight"),
        OwnedTensor {
            dtype: StDtype::U32,
            shape: qw.shape().iter().map(|&d| d as usize).collect(),
            data: u32_to_le_bytes(&qw.to_vec_u32().unwrap()),
        },
    );
    map.insert(
        format!("{prefix}.scales"),
        OwnedTensor {
            dtype: StDtype::U8,
            shape: qs.shape().iter().map(|&d| d as usize).collect(),
            data: qs.to_vec_u8().unwrap(),
        },
    );
    map.insert(
        format!("{prefix}.global_scale"),
        OwnedTensor {
            dtype: StDtype::F32,
            shape: vec![1],
            data: f32_to_le_bytes(&[global_scale_val]),
        },
    );
}

fn add_trellis_linear(
    map: &mut HashMap<String, OwnedTensor>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    seed: u64,
) {
    let code = TrellisCode::T4;
    let cols = (in_dim * code.words_per_tile() as usize) / 256;
    let total_words = out_dim * cols;
    let mut s = seed.wrapping_add(0x517cc1b727220a95);
    let mut words = Vec::with_capacity(total_words);
    for _ in 0..total_words {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        words.push((s >> 32) as u32);
    }
    let rscales: Vec<f32> = det_f32(seed + 1, out_dim, 0.05)
        .into_iter()
        .map(|v| v.abs() + 0.02)
        .collect();
    let rot_in = trellis_rot_in_for(in_dim as i32) as usize;
    let n_blocks = in_dim / rot_in;
    let block_words = rot_in / 32;
    let osign_words = out_dim / 32;

    map.insert(
        format!("{prefix}.tq_words"),
        OwnedTensor {
            dtype: StDtype::U32,
            shape: vec![out_dim, cols],
            data: u32_to_le_bytes(&words),
        },
    );
    map.insert(
        format!("{prefix}.tq_rscale"),
        OwnedTensor {
            dtype: StDtype::BF16,
            shape: vec![out_dim],
            data: f32_to_bf16_bytes(&rscales),
        },
    );
    map.insert(
        format!("{prefix}.tq_isign"),
        OwnedTensor {
            dtype: StDtype::U32,
            shape: vec![n_blocks, block_words],
            data: u32_to_le_bytes(&vec![0x55AA_33CCu32; n_blocks * block_words]),
        },
    );
    map.insert(
        format!("{prefix}.tq_osign"),
        OwnedTensor {
            dtype: StDtype::U32,
            shape: vec![osign_words],
            data: u32_to_le_bytes(&vec![0xA5A5_5A5Au32; osign_words]),
        },
    );
}

fn encode_q8_0(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for chunk in vals.as_chunks::<32>().0 {
        let max_abs = chunk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d = if max_abs == 0.0 { 0.0 } else { max_abs / 127.0 };
        let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
        for &v in chunk {
            let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

fn gguf_put_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn gguf_kv_str(k: &str, v: &str) -> Vec<u8> {
    let mut b = Vec::new();
    gguf_put_str(&mut b, k);
    b.extend_from_slice(&8u32.to_le_bytes());
    gguf_put_str(&mut b, v);
    b
}

fn gguf_kv_u32(k: &str, v: u32) -> Vec<u8> {
    let mut b = Vec::new();
    gguf_put_str(&mut b, k);
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&v.to_le_bytes());
    b
}

fn gguf_kv_f32(k: &str, v: f32) -> Vec<u8> {
    let mut b = Vec::new();
    gguf_put_str(&mut b, k);
    b.extend_from_slice(&6u32.to_le_bytes());
    b.extend_from_slice(&v.to_le_bytes());
    b
}

fn write_gguf_raw(path: &Path, kvs: &[Vec<u8>], tensors: &[(&str, Vec<u64>, u32, Vec<u8>)]) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for kv in kvs {
        buf.extend_from_slice(kv);
    }
    let align = 32u64;
    let mut cur_off = 0u64;
    let mut offs = Vec::with_capacity(tensors.len());
    for (_, _, _, data) in tensors {
        offs.push(cur_off);
        cur_off = (cur_off + data.len() as u64).div_ceil(align) * align;
    }
    for ((name, dims, gtype, _), &off) in tensors.iter().zip(offs.iter()) {
        gguf_put_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&gtype.to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
    }
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    for (_, _, _, data) in tensors {
        buf.extend_from_slice(data);
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
    }
    fs::write(path, buf).unwrap();
}

// ============================================================================
// Item 1: Full-model stochastic draft density + `[1, V]` shape + InklingSmall cascade step_hist
// ============================================================================

#[test]
fn test_pass_b_item1_stochastic_draft_density_shape_and_penalties() {
    let vocab = 64i32;
    let raw_logits = det_f32(101, vocab as usize, 2.5);
    let logits_1_1_v = MlxArray::from_slice_f32(&raw_logits, &[1, 1, vocab]).unwrap();
    let logits_1_v = logits_1_1_v.reshape(&[1, vocab]).unwrap();
    let hist = MlxArray::from_slice_i32(&[3, 7, 7, 12], &[4]).unwrap();
    let rk = ops::random_key(777).unwrap();

    // 1a. Only temperature <= 0.0 returns Greedy.
    let cfg_greedy = GpuSamplingConfig {
        temperature: 0.0,
        ..GpuSamplingConfig::default()
    };
    let (_, d_greedy) = sample_generic_draft_step(&logits_1_1_v, None, &cfg_greedy, None).unwrap();
    assert!(matches!(d_greedy, GenericDraftDensity::Greedy));

    // Tiny positive temperature (1e-6) must NOT fall back to Greedy!
    let cfg_tiny_temp = GpuSamplingConfig {
        temperature: 1e-6,
        top_k: 0,
        top_p: 1.0,
        ..GpuSamplingConfig::default()
    };
    let (_, d_tiny) =
        sample_generic_draft_step(&logits_1_1_v, None, &cfg_tiny_temp, Some(&rk)).unwrap();
    match d_tiny {
        GenericDraftDensity::Full { log_density } => assert_eq!(log_density.shape(), vec![1, vocab]),
        other => panic!("temperature=1e-6 must yield Full density, got {other:?}"),
    }

    // 1b. Fused Top-K must reshape `[1, 1, V]` -> `[1, V]` so topk_ids & log_density are `[1, K]`!
    let cfg_topk = GpuSamplingConfig {
        temperature: 0.7,
        top_k: 8,
        top_p: 0.9,
        ..GpuSamplingConfig::default()
    };
    let (_, d_topk) =
        sample_generic_draft_step(&logits_1_1_v, Some(&hist), &cfg_topk, Some(&rk)).unwrap();
    match d_topk {
        GenericDraftDensity::TopK { ids, log_density } => {
            assert_eq!(ids.shape(), vec![1, 8]);
            assert_eq!(log_density.shape(), vec![1, 8]);
        }
        GenericDraftDensity::Full { log_density } => {
            assert_eq!(log_density.shape(), vec![1, vocab]);
        }
        GenericDraftDensity::Greedy => panic!("stochastic sampling must never return Greedy"),
    }

    // 1c. Stochastic fallback (`top_k = 0, top_p = 0.8` + penalties) MUST use exact
    //     `GpuSampleResult::full_log_density` (NOT raw logits / missing penalties / Greedy)!
    let cfg_full_pen = GpuSamplingConfig {
        temperature: 0.75,
        top_k: 0,
        top_p: 0.8,
        min_p: 0.0,
        repetition_penalty: 1.5,
        presence_penalty: 0.6,
        frequency_penalty: 0.4,
        min_tokens_to_keep: 1,
    };
    let (tok_full, d_full) =
        sample_generic_draft_step(&logits_1_1_v, Some(&hist), &cfg_full_pen, Some(&rk)).unwrap();
    let ref_res = gpu_sample_with_density(&logits_1_v, Some(&hist), &cfg_full_pen, Some(&rk))
        .unwrap();
    let ref_ld = ref_res.full_log_density.expect("expected full_log_density");
    match d_full {
        GenericDraftDensity::Full { log_density } => {
            assert_eq!(log_density.shape(), vec![1, vocab]);
            assert_eq!(max_abs_diff_arr(&log_density, &ref_ld), 0.0);
            let probs = ops::exp(&log_density).unwrap();
            let sum_p = probs.sum_axis(-1, false).unwrap();
            eval(&[&sum_p, &tok_full]).unwrap();
            let s = sum_p.to_vec_f32().unwrap()[0];
            assert!((s - 1.0).abs() < 1e-4, "normalized probs must sum to 1, got {s}");
            // Must differ materially from unpenalized raw log-softmax!
            let raw_lse = ops::logsumexp_axis(&logits_1_v, -1, true).unwrap();
            let raw_ld = logits_1_v.sub(&raw_lse).unwrap();
            assert!(
                max_abs_diff_arr(&log_density, &raw_ld) > 0.2,
                "full_log_density must include penalties, top_p truncation, and temperature scaling"
            );
        }
        other => panic!("expected Full density for top_k=0/top_p=0.8, got {other:?}"),
    }

    // 1d. InklingSmall 8-head MTP cascade: `temperature > 0, top_k = 0, top_p = 0.8` + penalties
    //     must emit Full `[1, V]` densities AND append prior drafts `tokens[0..j]` into `step_hist`!
    let ink_model = InklingSmallModel::new_synthetic_with_8head_mtp().unwrap();
    let eff = LlmEffectiveParams {
        mtp_enabled: true,
        ..LlmEffectiveParams::default()
    };
    let mut ink_cache = ink_model.make_llm_cache(&eff);
    let mut ink_st = ink_model.make_speculative_state(&eff).unwrap();
    let prompt = [3u32, 5, 8, 11, 14, 17];
    let pre = ink_model
        .forward_tokens_mode(&prompt, ink_cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    ink_model
        .observe_speculative_taps(&pre.hidden_taps, &prompt, prompt.len(), ink_st.as_mut())
        .unwrap();
    let keys: Vec<MlxArray> = (0..4).map(|i| ops::random_key(900 + i).unwrap()).collect();
    let out = ink_model
        .propose_speculative_drafts(19, 4, Some(&hist), &cfg_full_pen, &keys, ink_st.as_mut())
        .unwrap();
    assert_eq!(out.tokens.len(), 4);
    assert_eq!(out.densities.len(), 4);
    for (j, d) in out.densities.iter().enumerate() {
        match d {
            GenericDraftDensity::Full { log_density } => {
                assert_eq!(log_density.shape(), vec![1, 64], "step {j} shape");
                let sum_p = ops::exp(log_density).unwrap().sum_axis(-1, false).unwrap();
                eval(&[&sum_p]).unwrap();
                let s = sum_p.to_vec_f32().unwrap()[0];
                assert!((s - 1.0).abs() < 1e-3, "step {j} prob sum {s}");
            }
            other => panic!("InklingSmall step {j} must emit Full density, got {other:?}"),
        }
    }
    // Verify `build_draft_step_history` appends prior drafts accurately.
    let step_hist_2 = build_draft_step_history(Some(&hist), &out.tokens[..2], &cfg_full_pen)
        .unwrap()
        .expect("step_hist when penalties active");
    eval(&[&step_hist_2]).unwrap();
    assert_eq!(step_hist_2.shape(), vec![6]);

    // 1e. Inkling2 DSpark drafter stochastic fallback emits exact Full `[1, V]` (not raw logits).
    let dcfg = Inkling2DSparkConfig {
        hidden_size: 32,
        intermediate_size: 48,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 16,
        num_hidden_layers: 1,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        local_layer_ids: Vec::new(),
        sliding_window: 64,
        block_size: 4,
        markov_rank: 8,
        vocab_size: 64,
        unpadded_vocab_size: 64,
        final_logit_softcapping: 0.0,
        target_layer_ids: vec![0, 1],
    };
    let emb = MaybeQuantizedEmbedding::Dense(Embedding::from_weight(
        MlxArray::from_slice_f32(&det_f32(301, 64 * 32, 0.2), &[64, 32]).unwrap(),
    ));
    let emb_norm =
        RmsNorm::from_weight(MlxArray::ones(&[32], Dtype::Float32).unwrap(), RmsNormConfig::standard(1e-6))
            .unwrap();
    let lm_head = MaybeQuantizedLinear::Dense(Linear::from_weights(
        MlxArray::from_slice_f32(&det_f32(302, 64 * 32, 0.2), &[64, 32]).unwrap(),
        None,
    ));
    let dspark = Inkling2DSparkDrafter::new_synthetic(dcfg, emb, emb_norm, lm_head).unwrap();
    let mut sess = dspark.make_session();
    let tap0 = HiddenTap {
        kind: HiddenTapKind::AttnResVisit,
        source_index: Some(0),
        tensor: MlxArray::from_slice_f32(&det_f32(303, 4 * 32, 0.2), &[1, 4, 32]).unwrap(),
    };
    let tap1 = HiddenTap {
        kind: HiddenTapKind::PostFinalNorm,
        source_index: Some(1),
        tensor: MlxArray::from_slice_f32(&det_f32(304, 4 * 32, 0.2), &[1, 4, 32]).unwrap(),
    };
    dspark.ingest_taps(&[tap0, tap1], 4, &mut sess).unwrap();
    let ds_out = dspark
        .propose_drafts(5, 3, Some(&hist), &cfg_full_pen, &keys[..3], &sess)
        .unwrap();
    assert_eq!(ds_out.densities.len(), 3);
    for (j, d) in ds_out.densities.iter().enumerate() {
        match d {
            GenericDraftDensity::Full { log_density } => {
                assert_eq!(log_density.shape(), vec![1, 64], "DSpark step {j} shape");
                let sum_p = ops::exp(log_density).unwrap().sum_axis(-1, false).unwrap();
                eval(&[&sum_p]).unwrap();
                assert!((sum_p.to_vec_f32().unwrap()[0] - 1.0).abs() < 1e-3);
            }
            other => panic!("DSpark step {j} must emit Full density, got {other:?}"),
        }
    }
}

// ============================================================================
// Items 2 & 4: InklingSmall raw `attn.rel_logits_proj.proj`, 3D shared_experts,
//              NVFP4 `global_scale`, `oQh v2` Trellis, & `hf_quant_config.json`
// ============================================================================

fn write_inkling_small_dir(
    dir: &Path,
    use_raw_rel_proj_dot_proj: bool,
    use_trellis_qkvr_and_nvfp4_gs: Option<f32>,
    use_3d_quant_shared: bool,
) {
    let h = 128usize;
    let vocab = 64usize;
    let head_dim = 16usize;
    let n_heads = 8usize;
    let n_kv = 4usize;
    let d_rel = 4usize;
    let rel_extent = 16usize;
    let sliding = 8usize;
    let k_conv = 4usize;
    let inter_dense = 128usize;
    let inter_moe = 32usize;
    let n_routed = 4usize;
    let top_k = 2usize;
    let n_shared = 2usize;
    let dq = n_heads * head_dim; // 128
    let dk = n_kv * head_dim; // 64
    let dr = n_heads * d_rel; // 32

    let cfg = json!({
        "model_type": "inkling",
        "text_config": {
            "model_type": "inkling",
            "hidden_size": h,
            "num_hidden_layers": 2,
            "vocab_size": vocab,
            "unpadded_vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "use_embed_norm": true,
            "logits_mup_width_multiplier": 1.0,
            "max_position_embeddings": 256,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv,
            "head_dim": head_dim,
            "swa_num_attention_heads": n_heads,
            "swa_num_key_value_heads": n_kv,
            "swa_head_dim": head_dim,
            "sliding_window_size": sliding,
            "d_rel": d_rel,
            "rel_extent": rel_extent,
            "sconv_kernel_size": k_conv,
            "dense_intermediate_size": inter_dense,
            "intermediate_size": inter_moe,
            "n_routed_experts": n_routed,
            "num_experts_per_tok": top_k,
            "n_shared_experts": n_shared,
            "route_scale": 1.0,
            "dense_mlp_idx": 1,
            "local_layer_ids": [0],
            "mtp_num_hidden_layers": 1,
            "mtp_local_layer_ids": [0]
        },
        "eos_token_id": [2]
    });
    fs::write(dir.join("config.json"), serde_json::to_string_pretty(&cfg).unwrap()).unwrap();

    if use_trellis_qkvr_and_nvfp4_gs.is_some() || use_3d_quant_shared {
        let hf_q = json!({
            "quantization": {
                "quant_algo": "NVFP4"
            }
        });
        fs::write(
            dir.join("hf_quant_config.json"),
            serde_json::to_string_pretty(&hf_q).unwrap(),
        )
        .unwrap();
    }

    let mut t: HashMap<String, OwnedTensor> = HashMap::new();
    let p_base = if use_raw_rel_proj_dot_proj {
        "model.llm"
    } else {
        "language_model.model"
    };
    if use_raw_rel_proj_dot_proj {
        add_bf16(&mut t, "model.llm.embed.weight", &[vocab, h], 1, 0.2);
    } else {
        add_bf16(&mut t, "language_model.model.embed_tokens.weight", &[vocab, h], 1, 0.2);
    }
    add_f32(&mut t, format!("{p_base}.embed_norm.weight"), &[h], vec![1.0; h]);
    add_f32(&mut t, format!("{p_base}.norm.weight"), &[h], vec![1.0; h]);

    let add_layer = |t: &mut HashMap<String, OwnedTensor>,
                     lp: &str,
                     is_sliding: bool,
                     is_dense: bool,
                     seed: u64,
                     allow_trellis: bool| {
        let re = if is_sliding { sliding } else { rel_extent };
        if allow_trellis && let Some(o_gs) = use_trellis_qkvr_and_nvfp4_gs {
            // Note: dq+dk+dk+dr = 144 -> not divisible by 32? Wait: 64+32+32+16 = 144,
            // split Q (64x64) uses Trellis (`out=64, in=64`, both multiples of 32!),
            // and `o_proj` uses NVFP4 with explicit `global_scale = o_gs`!
            add_trellis_linear(t, &format!("{lp}.self_attn.q_proj"), dq, h, seed + 1);
            add_bf16(t, format!("{lp}.self_attn.k_proj.weight"), &[dk, h], seed + 2, 0.15);
            add_bf16(t, format!("{lp}.self_attn.v_proj.weight"), &[dk, h], seed + 3, 0.15);
            add_bf16(t, format!("{lp}.self_attn.r_proj.weight"), &[dr, h], seed + 4, 0.15);
            add_nvfp4_quant_2d(t, &format!("{lp}.self_attn.o_proj"), h, dq, o_gs, seed + 5, 0.2);
        } else {
            add_bf16(t, format!("{lp}.attn.wq_du.weight"), &[dq, h], seed + 1, 0.15);
            add_bf16(t, format!("{lp}.attn.wk_dv.weight"), &[dk, h], seed + 2, 0.15);
            add_bf16(t, format!("{lp}.attn.wv_dv.weight"), &[dk, h], seed + 3, 0.15);
            add_bf16(t, format!("{lp}.attn.wr_du.weight"), &[dr, h], seed + 4, 0.15);
            add_bf16(t, format!("{lp}.attn.wo_ud.weight"), &[h, dq], seed + 5, 0.15);
        }
        add_bf16(t, format!("{lp}.attn.k_sconv.weight"), &[dk, k_conv], seed + 6, 0.1);
        add_bf16(t, format!("{lp}.attn.v_sconv.weight"), &[dk, k_conv], seed + 7, 0.1);
        add_f32(t, format!("{lp}.attn.q_norm.weight"), &[head_dim], vec![1.0; head_dim]);
        add_f32(t, format!("{lp}.attn.k_norm.weight"), &[head_dim], vec![1.0; head_dim]);
        let rel_key = if use_raw_rel_proj_dot_proj {
            format!("{lp}.attn.rel_logits_proj.proj")
        } else {
            format!("{lp}.attn.rel_logits_proj")
        };
        add_bf16(t, rel_key, &[d_rel, re], seed + 8, 0.1);
        add_f32(t, format!("{lp}.attn_norm.weight"), &[h], vec![1.0; h]);
        add_f32(t, format!("{lp}.mlp_norm.weight"), &[h], vec![1.0; h]);
        add_bf16(t, format!("{lp}.attn_sconv.weight"), &[h, k_conv], seed + 9, 0.1);
        add_bf16(t, format!("{lp}.mlp_sconv.weight"), &[h, k_conv], seed + 10, 0.1);

        if is_dense {
            add_bf16(t, format!("{lp}.mlp.gate_proj.weight"), &[inter_dense, h], seed + 11, 0.15);
            add_bf16(t, format!("{lp}.mlp.up_proj.weight"), &[inter_dense, h], seed + 12, 0.15);
            add_bf16(t, format!("{lp}.mlp.down_proj.weight"), &[h, inter_dense], seed + 13, 0.15);
        } else {
            add_bf16(t, format!("{lp}.mlp.gate.weight"), &[n_routed + n_shared, h], seed + 14, 0.15);
            add_f32(t, format!("{lp}.mlp.gate.bias"), &[n_routed], vec![0.0; n_routed]);
            add_bf16(t, format!("{lp}.mlp.switch_mlp.gate_proj.weight"), &[n_routed, inter_moe, h], seed + 15, 0.12);
            add_bf16(t, format!("{lp}.mlp.switch_mlp.up_proj.weight"), &[n_routed, inter_moe, h], seed + 16, 0.12);
            add_bf16(t, format!("{lp}.mlp.switch_mlp.down_proj.weight"), &[n_routed, h, inter_moe], seed + 17, 0.12);
            if use_3d_quant_shared {
                // 3D MLX quantized NVFP4 shared_experts (`[S=2, I, H/8]` + scales `[S=2, I, H/16]` + global_scale)!
                let mut g_ws = Vec::new();
                let mut g_ss = Vec::new();
                let mut u_ws = Vec::new();
                let mut u_ss = Vec::new();
                let mut d_ws = Vec::new();
                let mut d_ss = Vec::new();
                let gs = MlxArray::from_f32(1.5);
                for s_idx in 0..n_shared {
                    let gw = MlxArray::from_slice_f32(&det_f32(seed + 20 + s_idx as u64, inter_moe * h, 0.15), &[inter_moe as i32, h as i32]).unwrap();
                    let (q, sc, _) = ops::quantize_with_global_scale(&gw, Some(16), Some(4), "nvfp4", Some(&gs)).unwrap();
                    g_ws.push(q);
                    g_ss.push(sc);
                    let uw = MlxArray::from_slice_f32(&det_f32(seed + 30 + s_idx as u64, inter_moe * h, 0.15), &[inter_moe as i32, h as i32]).unwrap();
                    let (q, sc, _) = ops::quantize_with_global_scale(&uw, Some(16), Some(4), "nvfp4", Some(&gs)).unwrap();
                    u_ws.push(q);
                    u_ss.push(sc);
                    let dw = MlxArray::from_slice_f32(&det_f32(seed + 40 + s_idx as u64, h * inter_moe, 0.15), &[h as i32, inter_moe as i32]).unwrap();
                    let (q, sc, _) = ops::quantize_with_global_scale(&dw, Some(16), Some(4), "nvfp4", Some(&gs)).unwrap();
                    d_ws.push(q);
                    d_ss.push(sc);
                }
                let stack_u32 = |vs: &[MlxArray]| -> OwnedTensor {
                    let refs: Vec<&MlxArray> = vs.iter().collect();
                    let st = ops::stack(&refs, 0).unwrap();
                    eval(&[&st]).unwrap();
                    OwnedTensor {
                        dtype: StDtype::U32,
                        shape: st.shape().iter().map(|&d| d as usize).collect(),
                        data: u32_to_le_bytes(&st.to_vec_u32().unwrap()),
                    }
                };
                let stack_u8 = |vs: &[MlxArray]| -> OwnedTensor {
                    let refs: Vec<&MlxArray> = vs.iter().collect();
                    let st = ops::stack(&refs, 0).unwrap();
                    eval(&[&st]).unwrap();
                    OwnedTensor {
                        dtype: StDtype::U8,
                        shape: st.shape().iter().map(|&d| d as usize).collect(),
                        data: st.to_vec_u8().unwrap(),
                    }
                };
                t.insert(format!("{lp}.mlp.shared_experts.gate_proj.weight"), stack_u32(&g_ws));
                t.insert(format!("{lp}.mlp.shared_experts.gate_proj.scales"), stack_u8(&g_ss));
                t.insert(format!("{lp}.mlp.shared_experts.gate_proj.global_scale"), OwnedTensor { dtype: StDtype::F32, shape: vec![1], data: f32_to_le_bytes(&[1.5]) });
                t.insert(format!("{lp}.mlp.shared_experts.up_proj.weight"), stack_u32(&u_ws));
                t.insert(format!("{lp}.mlp.shared_experts.up_proj.scales"), stack_u8(&u_ss));
                t.insert(format!("{lp}.mlp.shared_experts.up_proj.global_scale"), OwnedTensor { dtype: StDtype::F32, shape: vec![1], data: f32_to_le_bytes(&[1.5]) });
                t.insert(format!("{lp}.mlp.shared_experts.down_proj.weight"), stack_u32(&d_ws));
                t.insert(format!("{lp}.mlp.shared_experts.down_proj.scales"), stack_u8(&d_ss));
                t.insert(format!("{lp}.mlp.shared_experts.down_proj.global_scale"), OwnedTensor { dtype: StDtype::F32, shape: vec![1], data: f32_to_le_bytes(&[1.5]) });
            } else {
                add_bf16(t, format!("{lp}.mlp.shared_experts.gate_proj.weight"), &[n_shared * inter_moe, h], seed + 18, 0.12);
                add_bf16(t, format!("{lp}.mlp.shared_experts.up_proj.weight"), &[n_shared * inter_moe, h], seed + 19, 0.12);
                add_bf16(t, format!("{lp}.mlp.shared_experts.down_proj.weight"), &[h, n_shared * inter_moe], seed + 20, 0.12);
            }
        }
    };

    add_layer(&mut t, &format!("{p_base}.layers.0"), true, true, 100, true);
    add_layer(&mut t, &format!("{p_base}.layers.1"), false, false, 200, false);

    // MTP block 0
    let mp = if use_raw_rel_proj_dot_proj {
        "model.mtp.layers.0"
    } else {
        "language_model.mtp.blocks.0"
    };
    add_f32(&mut t, format!("{mp}.embed_norm.weight"), &[h], vec![1.0; h]);
    add_f32(&mut t, format!("{mp}.hidden_norm.weight"), &[h], vec![1.0; h]);
    add_bf16(&mut t, format!("{mp}.input_proj.weight"), &[h, 2 * h], 300, 0.12);
    add_layer(&mut t, &format!("{mp}.transformer_block"), true, true, 400, false);

    write_safetensors_file(&dir.join("model.safetensors"), &t);
}

#[test]
fn test_pass_b_item2_inkling_small_raw_rel_logits_proj_key() {
    let dir_raw = TempDir::new().unwrap();
    write_inkling_small_dir(dir_raw.path(), true, None, false);
    let m_raw = InklingSmallModel::load_from_dir("ink-raw", dir_raw.path(), true, true)
        .expect("load raw attn.rel_logits_proj.proj");
    assert_eq!(m_raw.mtp_num_heads(), 1);
    let mut cache = m_raw.make_llm_cache(&LlmEffectiveParams::default());
    let out = m_raw
        .forward_tokens_mode(&[1, 2, 3], cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    eval(&[&out.logits]).unwrap();
    assert_eq!(out.logits.shape(), vec![1, 1, 64]);

    // Converted `attn.rel_logits_proj` layout remains supported.
    let dir_conv = TempDir::new().unwrap();
    write_inkling_small_dir(dir_conv.path(), false, None, false);
    let m_conv = InklingSmallModel::load_from_dir("ink-conv", dir_conv.path(), true, true)
        .expect("load converted attn.rel_logits_proj");
    assert_eq!(m_conv.mtp_num_heads(), 1);
}

#[test]
fn test_pass_b_item3_inkling_small_128tok_mtp_base_anchor_and_zero_accept_rollback() {
    let model = InklingSmallModel::new_synthetic_with_8head_mtp().unwrap();
    let eff = LlmEffectiveParams {
        mtp_enabled: true,
        ..LlmEffectiveParams::default()
    };
    let greedy = GpuSamplingConfig {
        temperature: 0.0,
        ..GpuSamplingConfig::default()
    };

    // 1. 128-token prompt (> MTP_RING_CAP = 64) triggers initial truncation to window [64..128).
    let prompt: Vec<u32> = (0..128).map(|i| ((i * 7 + 3) % 58) as u32).collect();
    let mut cache = model.make_llm_cache(&eff);
    let mut st_box = model.make_speculative_state(&eff).unwrap();
    let pre_out = model
        .forward_tokens_mode(&prompt, cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    model
        .observe_speculative_taps(&pre_out.hidden_taps, &prompt, prompt.len(), st_box.as_mut())
        .unwrap();

    let anchor0 = 15u32;
    let r1 = model
        .propose_speculative_drafts(anchor0, 8, None, &greedy, &[], st_box.as_mut())
        .unwrap();
    assert_eq!(r1.tokens.len(), 8);
    {
        let st = st_box.as_any().downcast_ref::<InklingSmallMtpState>().unwrap();
        assert_eq!(st.frontier(), 128);
        assert_eq!(st.base(), &[64; 8], "truncated first fold must anchor base to w0=64");
        assert_eq!(st.offsets(), vec![64; 8]);
    }

    // 2. Simulate 0 accepted drafts on Round 1 (`accepted = 0` out of 8).
    let mut draft_ids = Vec::with_capacity(8);
    for t in &r1.tokens {
        eval(&[t]).unwrap();
        draft_ids.push(t.item_u32().unwrap());
    }
    let mut verify_seq = vec![anchor0];
    verify_seq.extend_from_slice(&draft_ids);
    let ver_out = model
        .forward_tokens_mode(&verify_seq, cache.as_mut(), true, LogitsMode::AllTokens, None)
        .unwrap();
    model.rollback_cache(cache.as_mut(), 0, 8).unwrap();
    model
        .observe_speculative_taps(&ver_out.hidden_taps, &verify_seq, 1, st_box.as_mut())
        .unwrap();

    let bonus_tok = 27u32;
    let r2 = model
        .propose_speculative_drafts(bonus_tok, 8, None, &greedy, &[], st_box.as_mut())
        .unwrap();
    let mut r2_ids = Vec::with_capacity(8);
    for t in &r2.tokens {
        eval(&[t]).unwrap();
        r2_ids.push(t.item_u32().unwrap());
    }
    {
        let st = st_box.as_any().downcast_ref::<InklingSmallMtpState>().unwrap();
        assert_eq!(st.frontier(), 129);
        assert_eq!(st.base(), &[64; 8]);
        assert_eq!(st.offsets(), vec![65; 8], "base + offset must equal frontier=129 after 0-accept trim+refold");
    }

    // 3. Independent serial reference: prefill prompt + anchor0 -> observe committed taps -> propose at bonus_tok.
    let mut ref_cache = model.make_llm_cache(&eff);
    let mut ref_st_box = model.make_speculative_state(&eff).unwrap();
    let mut full_committed = prompt.clone();
    full_committed.push(anchor0);
    let ref_pre = model
        .forward_tokens_mode(&full_committed, ref_cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    model
        .observe_speculative_taps(
            &ref_pre.hidden_taps,
            &full_committed,
            full_committed.len(),
            ref_st_box.as_mut(),
        )
        .unwrap();
    let ref_r2 = model
        .propose_speculative_drafts(bonus_tok, 8, None, &greedy, &[], ref_st_box.as_mut())
        .unwrap();
    let mut ref_ids = Vec::with_capacity(8);
    for t in &ref_r2.tokens {
        eval(&[t]).unwrap();
        ref_ids.push(t.item_u32().unwrap());
    }
    assert_eq!(
        r2_ids, ref_ids,
        "128-token 0-accept rolled-back 8-head MTP drafts must match clean reference"
    );

    // 4. Exercise cache-gap (`base + offset < w0`) reset: run 70 steps with draft_k=1 so heads 1..8
    //    fall behind `w0`, then re-enable `draft_k=8` and verify clean re-anchor.
    let mut cur_tok = bonus_tok;
    for step in 0..70u32 {
        let out = model
            .forward_tokens_mode(&[cur_tok], cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
            .unwrap();
        model
            .observe_speculative_taps(&out.hidden_taps, &[cur_tok], 1, st_box.as_mut())
            .unwrap();
        cur_tok = (step * 5 + 1) % 58;
        let _ = model
            .propose_speculative_drafts(cur_tok, 1, None, &greedy, &[], st_box.as_mut())
            .unwrap();
    }
    let out_gap = model
        .forward_tokens_mode(&[cur_tok], cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    model
        .observe_speculative_taps(&out_gap.hidden_taps, &[cur_tok], 1, st_box.as_mut())
        .unwrap();
    let r_gap = model
        .propose_speculative_drafts(4, 8, None, &greedy, &[], st_box.as_mut())
        .unwrap();
    assert_eq!(r_gap.tokens.len(), 8);
    let st = st_box.as_any().downcast_ref::<InklingSmallMtpState>().unwrap();
    for j in 0..8 {
        assert_eq!(
            st.base()[j] + st.offsets()[j],
            st.frontier(),
            "head {j} must re-anchor cleanly with base+offset==frontier after cache gap"
        );
    }
}

#[test]
fn test_pass_b_item4_inkling_small_3d_shared_experts_global_scale_trellis_hf_quant() {
    // 4a. Unit test `shared_experts_to_dense_tensor` shapes & transpose order.
    let g_3d = MlxArray::from_slice_f32(&(0..2 * 4 * 3).map(|x| x as f32).collect::<Vec<_>>(), &[2, 4, 3]).unwrap();
    let g_2d = shared_experts_to_dense_tensor(g_3d, false).unwrap();
    assert_eq!(g_2d.shape(), vec![8, 3]);
    let d_3d = MlxArray::from_slice_f32(&(0..2 * 5 * 3).map(|x| x as f32).collect::<Vec<_>>(), &[2, 5, 3]).unwrap();
    let d_2d = shared_experts_to_dense_tensor(d_3d.clone(), true).unwrap();
    assert_eq!(d_2d.shape(), vec![5, 6]);
    eval(&[&d_2d]).unwrap();
    let d_vals = d_2d.to_vec_f32().unwrap();
    // Row 0 of `d_2d` must be `[expert0_row0 (0,1,2), expert1_row0 (15,16,17)]`.
    assert_eq!(&d_vals[0..6], &[0.0, 1.0, 2.0, 15.0, 16.0, 17.0]);

    // 4b. Full on-disk checkpoint: `hf_quant_config.json` NVFP4 fallback, `oQh v2` Trellis `q_proj`,
    //     NVFP4 `global_scale` on `o_proj`, and 3D MLX quantized `shared_experts`.
    let dir_gs1 = TempDir::new().unwrap();
    write_inkling_small_dir(dir_gs1.path(), true, Some(1.0), true);
    let fallback_meta = load_hf_quant_config_fallback(dir_gs1.path()).expect("NVFP4 fallback meta");
    assert_eq!(fallback_meta.default_bits, 4);
    assert_eq!(fallback_meta.default_group_size, 16);
    assert_eq!(fallback_meta.default_mode, QuantMode::Nvfp4);

    let m1 = InklingSmallModel::load_from_dir("ink-gs1", dir_gs1.path(), true, true)
        .expect("load InklingSmall with Trellis + NVFP4 global_scale + 3D quantized shared_experts");
    assert_eq!(m1.config.quant_meta.as_ref().unwrap().default_mode, QuantMode::Nvfp4);
    let mut c1 = m1.make_llm_cache(&LlmEffectiveParams::default());
    let out1 = m1
        .forward_tokens_mode(&[1, 4, 7], c1.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    eval(&[&out1.logits]).unwrap();
    assert_eq!(out1.logits.shape(), vec![1, 1, 64]);

    // Change `o_proj.global_scale` from 1.0 -> 3.5; outputs must change materially (proving global_scale is applied!).
    let dir_gs35 = TempDir::new().unwrap();
    write_inkling_small_dir(dir_gs35.path(), true, Some(3.5), true);
    let m35 = InklingSmallModel::load_from_dir("ink-gs35", dir_gs35.path(), true, true).unwrap();
    let mut c35 = m35.make_llm_cache(&LlmEffectiveParams::default());
    let out35 = m35
        .forward_tokens_mode(&[1, 4, 7], c35.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    let diff = max_abs_diff_arr(&out1.logits, &out35.logits);
    assert!(
        diff > 1e-3,
        "changing NVFP4 global_scale on InklingSmall linear must change logits (diff={diff})"
    );
}

// ============================================================================
// Items 5 & 6: Qwen35 quantized GGUF RawEmbedRows + tied output, 1M YaRN wiring,
//              fused GGUF (`attn_qkv_gate`, `ssm_beta_alpha`, `ffn_gate_up_exps`),
//              per-expert quantized MoE, Base VLM `language_model.` / missing `lm_head`,
//              and Trellis/ModelOpt MTP detection
// ============================================================================

fn write_qwen35_gguf(path: &Path, is_moe: bool, fused_gguf: bool, quant_embed_tied: bool) {
    let arch = if is_moe { "qwen35moe" } else { "qwen35" };
    let hidden = 64usize;
    let vocab = 64usize;
    let hk = 2usize;
    let hv = 4usize;
    let dk = 16usize;
    let dv = 16usize;
    let key_rows = 2 * hk * dk; // 64
    let val_rows = hv * dv; // 64
    let conv_dim = key_rows + val_rows; // 128
    let conv_k = 4usize;
    let n_heads = 2usize;
    let n_kv = 2usize;
    let head_dim = 32usize;
    let inter = 64usize;
    let n_exp = 4usize;
    let top_k = 2usize;

    let mut kvs = vec![
        gguf_kv_str("general.architecture", arch),
        gguf_kv_u32(&format!("{arch}.block_count"), 2),
        gguf_kv_u32(&format!("{arch}.embedding_length"), hidden as u32),
        gguf_kv_u32(&format!("{arch}.feed_forward_length"), inter as u32),
        gguf_kv_u32(&format!("{arch}.context_length"), 262_144),
        gguf_kv_u32(&format!("{arch}.attention.head_count"), n_heads as u32),
        gguf_kv_u32(&format!("{arch}.attention.head_count_kv"), n_kv as u32),
        gguf_kv_u32(&format!("{arch}.attention.key_length"), head_dim as u32),
        gguf_kv_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6),
        gguf_kv_f32(&format!("{arch}.rope.freq_base"), 10_000_000.0),
        gguf_kv_u32(&format!("{arch}.rope.dimension_count"), 16),
        gguf_kv_u32(&format!("{arch}.full_attention_interval"), 2),
        gguf_kv_u32(&format!("{arch}.ssm.conv_kernel"), conv_k as u32),
        gguf_kv_u32(&format!("{arch}.ssm.state_size"), dk as u32),
        gguf_kv_u32(&format!("{arch}.ssm.group_count"), hk as u32),
        gguf_kv_u32(&format!("{arch}.ssm.time_step_rank"), hv as u32),
        gguf_kv_u32(&format!("{arch}.ssm.inner_size"), val_rows as u32),
    ];
    if is_moe {
        kvs.push(gguf_kv_u32(&format!("{arch}.expert_count"), n_exp as u32));
        kvs.push(gguf_kv_u32(&format!("{arch}.expert_used_count"), top_k as u32));
        kvs.push(gguf_kv_u32(&format!("{arch}.expert_feed_forward_length"), inter as u32));
    }

    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let emb_vals = det_f32(500, vocab * hidden, 0.2);
    if quant_embed_tied {
        // GGML type 8 = Q8_0 -> classified as `GgufTensorClass::RawEmbedRows`!
        tensors.push((
            "token_embd.weight".into(),
            vec![hidden as u64, vocab as u64],
            8,
            encode_q8_0(&emb_vals),
        ));
    } else {
        tensors.push((
            "token_embd.weight".into(),
            vec![hidden as u64, vocab as u64],
            0,
            f32_to_le_bytes(&emb_vals),
        ));
        tensors.push((
            "output.weight".into(),
            vec![hidden as u64, vocab as u64],
            0,
            f32_to_le_bytes(&det_f32(501, vocab * hidden, 0.2)),
        ));
    }
    tensors.push((
        "output_norm.weight".into(),
        vec![hidden as u64],
        0,
        f32_to_le_bytes(&vec![1.0; hidden]),
    ));

    // Layer 0: LinearAttention (GDN)
    tensors.push(("blk.0.attn_norm.weight".into(), vec![hidden as u64], 0, f32_to_le_bytes(&vec![1.0; hidden])));
    tensors.push(("blk.0.post_attention_norm.weight".into(), vec![hidden as u64], 0, f32_to_le_bytes(&vec![1.0; hidden])));
    let qkv_vals = det_f32(510, conv_dim * hidden, 0.15);
    let gate_vals = det_f32(511, val_rows * hidden, 0.15);
    let beta_vals = det_f32(512, hv * hidden, 0.15);
    let alpha_vals = det_f32(513, hv * hidden, 0.15);
    if fused_gguf {
        let mut qkv_gate = qkv_vals.clone();
        qkv_gate.extend_from_slice(&gate_vals);
        tensors.push((
            "blk.0.attn_qkv_gate.weight".into(),
            vec![hidden as u64, (conv_dim + val_rows) as u64],
            8, // Q8_0 -> exercises `load_mdgg_linear_row_range_permuted`!
            encode_q8_0(&qkv_gate),
        ));
        // `llama.cpp` SSM_BETA_ALPHA_CAT: beta FIRST [0..hv), alpha SECOND [hv..2*hv)!
        let mut ba = beta_vals.clone();
        ba.extend_from_slice(&alpha_vals);
        tensors.push((
            "blk.0.ssm_beta_alpha.weight".into(),
            vec![hidden as u64, (2 * hv) as u64],
            0,
            f32_to_le_bytes(&ba),
        ));
    } else {
        tensors.push(("blk.0.attn_qkv.weight".into(), vec![hidden as u64, conv_dim as u64], 8, encode_q8_0(&qkv_vals)));
        tensors.push(("blk.0.attn_gate.weight".into(), vec![hidden as u64, val_rows as u64], 8, encode_q8_0(&gate_vals)));
        tensors.push(("blk.0.ssm_alpha.weight".into(), vec![hidden as u64, hv as u64], 0, f32_to_le_bytes(&alpha_vals)));
        tensors.push(("blk.0.ssm_beta.weight".into(), vec![hidden as u64, hv as u64], 0, f32_to_le_bytes(&beta_vals)));
    }
    tensors.push(("blk.0.ssm_conv1d.weight".into(), vec![conv_k as u64, conv_dim as u64], 0, f32_to_le_bytes(&det_f32(514, conv_dim * conv_k, 0.1))));
    tensors.push(("blk.0.ssm_a".into(), vec![hv as u64], 0, f32_to_le_bytes(&vec![-0.5; hv])));
    tensors.push(("blk.0.ssm_dt.bias".into(), vec![hv as u64], 0, f32_to_le_bytes(&vec![0.1; hv])));
    tensors.push(("blk.0.ssm_norm.weight".into(), vec![dv as u64], 0, f32_to_le_bytes(&vec![1.0; dv])));
    tensors.push(("blk.0.ssm_out.weight".into(), vec![val_rows as u64, hidden as u64], 8, encode_q8_0(&det_f32(515, hidden * val_rows, 0.15))));

    // Layer 1: FullAttention
    tensors.push(("blk.1.attn_norm.weight".into(), vec![hidden as u64], 0, f32_to_le_bytes(&vec![1.0; hidden])));
    tensors.push(("blk.1.post_attention_norm.weight".into(), vec![hidden as u64], 0, f32_to_le_bytes(&vec![1.0; hidden])));
    tensors.push(("blk.1.attn_q.weight".into(), vec![hidden as u64, (2 * n_heads * head_dim) as u64], 8, encode_q8_0(&det_f32(520, 2 * n_heads * head_dim * hidden, 0.15))));
    tensors.push(("blk.1.attn_k.weight".into(), vec![hidden as u64, (n_kv * head_dim) as u64], 8, encode_q8_0(&det_f32(521, n_kv * head_dim * hidden, 0.15))));
    tensors.push(("blk.1.attn_v.weight".into(), vec![hidden as u64, (n_kv * head_dim) as u64], 8, encode_q8_0(&det_f32(522, n_kv * head_dim * hidden, 0.15))));
    tensors.push(("blk.1.attn_output.weight".into(), vec![(n_heads * head_dim) as u64, hidden as u64], 8, encode_q8_0(&det_f32(523, hidden * n_heads * head_dim, 0.15))));
    tensors.push(("blk.1.attn_q_norm.weight".into(), vec![head_dim as u64], 0, f32_to_le_bytes(&vec![1.0; head_dim])));
    tensors.push(("blk.1.attn_k_norm.weight".into(), vec![head_dim as u64], 0, f32_to_le_bytes(&vec![1.0; head_dim])));

    // FFNs for layers 0 & 1
    for l in 0..2usize {
        let seed_base = 530 + (l as u64) * 20;
        if is_moe {
            tensors.push((format!("blk.{l}.ffn_gate_inp.weight"), vec![hidden as u64, n_exp as u64], 0, f32_to_le_bytes(&det_f32(seed_base, n_exp * hidden, 0.2))));
            let g_exps = det_f32(seed_base + 1, n_exp * inter * hidden, 0.12);
            let u_exps = det_f32(seed_base + 2, n_exp * inter * hidden, 0.12);
            let d_exps = det_f32(seed_base + 3, n_exp * hidden * inter, 0.12);
            if fused_gguf {
                let mut gu_exps = Vec::with_capacity(n_exp * 2 * inter * hidden);
                for e in 0..n_exp {
                    let gs = e * inter * hidden;
                    gu_exps.extend_from_slice(&g_exps[gs..gs + inter * hidden]);
                    gu_exps.extend_from_slice(&u_exps[gs..gs + inter * hidden]);
                }
                tensors.push((
                    format!("blk.{l}.ffn_gate_up_exps.weight"),
                    vec![hidden as u64, (2 * inter) as u64, n_exp as u64],
                    8,
                    encode_q8_0(&gu_exps),
                ));
            } else {
                tensors.push((format!("blk.{l}.ffn_gate_exps.weight"), vec![hidden as u64, inter as u64, n_exp as u64], 8, encode_q8_0(&g_exps)));
                tensors.push((format!("blk.{l}.ffn_up_exps.weight"), vec![hidden as u64, inter as u64, n_exp as u64], 8, encode_q8_0(&u_exps)));
            }
            tensors.push((format!("blk.{l}.ffn_down_exps.weight"), vec![inter as u64, hidden as u64, n_exp as u64], 8, encode_q8_0(&d_exps)));
        } else {
            tensors.push((format!("blk.{l}.ffn_gate.weight"), vec![hidden as u64, inter as u64], 8, encode_q8_0(&det_f32(seed_base + 1, inter * hidden, 0.12))));
            tensors.push((format!("blk.{l}.ffn_up.weight"), vec![hidden as u64, inter as u64], 8, encode_q8_0(&det_f32(seed_base + 2, inter * hidden, 0.12))));
            tensors.push((format!("blk.{l}.ffn_down.weight"), vec![inter as u64, hidden as u64], 8, encode_q8_0(&det_f32(seed_base + 3, hidden * inter, 0.12))));
        }
    }

    let refs: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = tensors
        .into_iter()
        .map(|(n, d, t, p)| (Box::leak(n.into_boxed_str()) as &str, d, t, p))
        .collect();
    write_gguf_raw(path, &kvs, &refs);
}

#[test]
fn test_pass_b_item5_qwen35_quantized_gguf_raw_embed_rows_and_tied_output() {
    let dir = TempDir::new().unwrap();
    let gguf_path = dir.path().join("qwen35_q8_tied.gguf");
    write_qwen35_gguf(&gguf_path, false, false, true);

    let model = Qwen35Model::load_from_gguf("q35-q8-tied", &gguf_path)
        .expect("load quantized Q8_0 GGUF with RawEmbedRows and tied output");
    assert!(
        matches!(model.embed_tokens, MaybeQuantizedEmbedding::Gguf(ref ge) if ge.tied_linear.is_some()),
        "quantized tied token_embd.weight must attach tied_linear via with_tied_linear"
    );
    assert!(model.lm_head.is_none());

    let mut cache = model.make_llm_cache(&LlmEffectiveParams::default());
    let out = model
        .forward_tokens_mode(&[1, 5, 9], cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .expect("forward pass through quantized GGUF RawEmbedRows + tied output");
    eval(&[&out.logits]).unwrap();
    assert_eq!(out.logits.shape(), vec![1, 1, 64]);
    let vals = out.logits.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    assert!(vals.iter().all(|v| v.is_finite()), "logits must be finite");
}

#[test]
fn test_pass_b_item6_qwen35_yarn_1m_fused_gguf_per_expert_quant_vlm_and_trellis_mtp() {
    let dir = TempDir::new().unwrap();

    // 6a. Fused GGUF (`attn_qkv_gate`, `ssm_beta_alpha`, `ffn_gate_up_exps`) parity vs split GGUF
    //     + production 1M YaRN wiring via `load_llm_model`.
    let split_path = dir.path().join("q35_moe_split.gguf");
    let fused_path = dir.path().join("q35_moe_fused.gguf");
    write_qwen35_gguf(&split_path, true, false, false);
    write_qwen35_gguf(&fused_path, true, true, false);

    let m_split = Qwen35Model::load_from_gguf("q35-split", &split_path).unwrap();
    let m_fused = Qwen35Model::load_from_gguf("q35-fused", &fused_path).unwrap();
    let mut c_split = m_split.make_llm_cache(&LlmEffectiveParams::default());
    let mut c_fused = m_fused.make_llm_cache(&LlmEffectiveParams::default());
    let o_split = m_split
        .forward_tokens_mode(&[2, 7, 13, 19], c_split.as_mut(), false, LogitsMode::AllTokens, None)
        .unwrap();
    let o_fused = m_fused
        .forward_tokens_mode(&[2, 7, 13, 19], c_fused.as_mut(), false, LogitsMode::AllTokens, None)
        .unwrap();
    let diff_fused = max_abs_diff_arr(&o_split.logits, &o_fused.logits);
    assert!(
        diff_fused < 1e-3,
        "fused GGUF (attn_qkv_gate + ssm_beta_alpha + ffn_gate_up_exps) must match split GGUF (diff={diff_fused})"
    );

    // Production 1M YaRN wiring through `models::load_llm_model`
    let entry = ModelEntry {
        id: "q35-yarn-1m".into(),
        name: "q35-yarn-1m".into(),
        path: fused_path.clone(),
        kind: ModelKind::Llm,
        arch: ArchitectureId::Qwen35,
        capabilities: ModelCapabilities::default(),
        disk_bytes: fs::metadata(&fused_path).unwrap().len(),
        default_params: json!({}),
    };
    let params_1m = LlmEffectiveParams {
        max_context: 1_048_576,
        ..LlmEffectiveParams::default()
    };
    let boxed_1m = load_llm_model(&entry, &params_1m, ResolvedPleMode::Off).unwrap();
    assert_eq!(boxed_1m.info().max_position_embeddings, 1_048_576);
    let m_1m = Qwen35Model::load_from_gguf_with_context("q35-1m", &fused_path, Some(1_048_576)).unwrap();
    let yarn = m_1m.config.yarn.expect("1M max_context must activate static YaRN");
    assert!((yarn.factor - 4.0).abs() < 1e-5);
    assert_eq!(yarn.original_max_position_embeddings, 262_144);

    // 6b-6e. Safetensors: per-expert quantized MoE (NVFP4 with global_scale + Affine),
    //        Base VLM `language_model.` prefix + missing `lm_head` fallback to `embed_tokens`,
    //        explicit YaRN preservation, AND `oQh v2` Trellis + ModelOpt MTP detection!
    let st_dir = dir.path().join("q35_vlm_per_expert_trellis");
    fs::create_dir_all(&st_dir).unwrap();
    let h = 128usize;
    let vocab = 64usize;
    let n_exp = 2usize;
    let inter = 128usize;
    let cfg_vlm = json!({
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": h,
            "vocab_size": vocab,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "head_dim": 32,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "max_position_embeddings": 262144,
            "rope_parameters": {
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.5,
                "rope_type": "yarn",
                "factor": 2.0,
                "original_max_position_embeddings": 131072
            },
            "layer_types": ["full_attention"],
            "num_experts": n_exp,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": inter,
            "decoder_sparse_step": 1,
            "mtp_num_hidden_layers": 1
        }
    });
    fs::write(
        st_dir.join("config.json"),
        serde_json::to_string_pretty(&cfg_vlm).unwrap(),
    )
    .unwrap();
    let mut t: HashMap<String, OwnedTensor> = HashMap::new();
    // Base VLM flat `language_model.` prefix and intentionally NO `lm_head`!
    add_bf16(&mut t, "language_model.embed_tokens.weight", &[vocab, h], 601, 0.2);
    add_f32(&mut t, "language_model.norm.weight", &[h], vec![1.0; h]);
    let lp = "language_model.layers.0";
    add_f32(&mut t, format!("{lp}.input_layernorm.weight"), &[h], vec![1.0; h]);
    add_f32(&mut t, format!("{lp}.post_attention_layernorm.weight"), &[h], vec![1.0; h]);
    add_bf16(&mut t, format!("{lp}.self_attn.q_proj.weight"), &[2 * 4 * 32, h], 602, 0.15);
    add_bf16(&mut t, format!("{lp}.self_attn.k_proj.weight"), &[4 * 32, h], 603, 0.15);
    add_bf16(&mut t, format!("{lp}.self_attn.v_proj.weight"), &[4 * 32, h], 604, 0.15);
    add_bf16(&mut t, format!("{lp}.self_attn.o_proj.weight"), &[h, 4 * 32], 605, 0.15);
    add_f32(&mut t, format!("{lp}.self_attn.q_norm.weight"), &[32], vec![1.0; 32]);
    add_f32(&mut t, format!("{lp}.self_attn.k_norm.weight"), &[32], vec![1.0; 32]);
    add_bf16(&mut t, format!("{lp}.mlp.gate.weight"), &[n_exp, h], 606, 0.15);
    // Per-expert NVFP4 quantized experts with distinct `global_scale`!
    for e in 0..n_exp {
        let ep = format!("{lp}.mlp.experts.{e}");
        let gs = 1.5 + e as f32;
        add_nvfp4_quant_2d(&mut t, &format!("{ep}.gate_proj"), inter, h, gs, 610 + e as u64, 0.15);
        add_nvfp4_quant_2d(&mut t, &format!("{ep}.up_proj"), inter, h, gs, 620 + e as u64, 0.15);
        add_nvfp4_quant_2d(&mut t, &format!("{ep}.down_proj"), h, inter, gs, 630 + e as u64, 0.15);
    }
    // MTP with `oQh v2` Trellis `language_model.mtp.fc` (NO `.weight` key!)
    let mp = "language_model.mtp";
    add_f32(&mut t, format!("{mp}.pre_fc_norm_hidden.weight"), &[h], vec![1.0; h]);
    add_f32(&mut t, format!("{mp}.pre_fc_norm_embedding.weight"), &[h], vec![1.0; h]);
    add_trellis_linear(&mut t, &format!("{mp}.fc"), h, 2 * h, 640);
    add_f32(&mut t, format!("{mp}.norm.weight"), &[h], vec![1.0; h]);
    let mlp = format!("{mp}.layers.0");
    add_f32(&mut t, format!("{mlp}.input_layernorm.weight"), &[h], vec![1.0; h]);
    add_f32(&mut t, format!("{mlp}.post_attention_layernorm.weight"), &[h], vec![1.0; h]);
    add_bf16(&mut t, format!("{mlp}.self_attn.q_proj.weight"), &[2 * 4 * 32, h], 641, 0.15);
    add_bf16(&mut t, format!("{mlp}.self_attn.k_proj.weight"), &[4 * 32, h], 642, 0.15);
    add_bf16(&mut t, format!("{mlp}.self_attn.v_proj.weight"), &[4 * 32, h], 643, 0.15);
    add_bf16(&mut t, format!("{mlp}.self_attn.o_proj.weight"), &[h, 4 * 32], 644, 0.15);
    add_f32(&mut t, format!("{mlp}.self_attn.q_norm.weight"), &[32], vec![1.0; 32]);
    add_f32(&mut t, format!("{mlp}.self_attn.k_norm.weight"), &[32], vec![1.0; 32]);
    add_bf16(&mut t, format!("{mlp}.mlp.gate_proj.weight"), &[inter, h], 645, 0.15);
    add_bf16(&mut t, format!("{mlp}.mlp.up_proj.weight"), &[inter, h], 646, 0.15);
    add_bf16(&mut t, format!("{mlp}.mlp.down_proj.weight"), &[h, inter], 647, 0.15);
    write_safetensors_file(&st_dir.join("model.safetensors"), &t);

    let m_vlm = Qwen35Model::load_from_dir_with_context(
        "q35-vlm",
        &st_dir,
        true,
        true,
        false,
        Some(1_048_576),
    )
    .expect("load Base VLM Qwen3.5 with per-expert NVFP4 MoE, missing lm_head, and Trellis MTP");
    // Checkpoint-declared YaRN factor=2.0 must be preserved (not overwritten to 4.0).
    assert!((m_vlm.config.yarn.unwrap().factor - 2.0).abs() < 1e-5);
    assert!(m_vlm.lm_head.is_none(), "missing lm_head must fall back cleanly to embed_tokens");
    assert!(m_vlm.mtp.is_some(), "Trellis MTP must be detected via loader.has_linear");

    let mut c_vlm = m_vlm.make_llm_cache(&LlmEffectiveParams::default());
    let out_vlm = m_vlm
        .forward_tokens_mode(&[1, 3, 5], c_vlm.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    eval(&[&out_vlm.logits]).unwrap();
    assert_eq!(out_vlm.logits.shape(), vec![1, 1, 64]);

    // Verify Qwen3.5 MTP stochastic fallback (`top_k=0, top_p=0.8` + penalties) produces `[1, V]` Full density!
    let eff_mtp = LlmEffectiveParams {
        mtp_enabled: true,
        ..LlmEffectiveParams::default()
    };
    let mut q35_st = m_vlm.make_speculative_state(&eff_mtp).unwrap();
    m_vlm
        .observe_speculative_taps(&out_vlm.hidden_taps, &[1, 3, 5], 3, q35_st.as_mut())
        .unwrap();
    let stoch_cfg = GpuSamplingConfig {
        temperature: 0.75,
        top_k: 0,
        top_p: 0.8,
        repetition_penalty: 1.4,
        presence_penalty: 0.4,
        ..GpuSamplingConfig::default()
    };
    let q35_hist = MlxArray::from_slice_i32(&[1, 3, 5], &[3]).unwrap();
    let q35_keys: Vec<MlxArray> = (0..3).map(|i| ops::random_key(6100 + i).unwrap()).collect();
    let q35_prop = m_vlm
        .propose_speculative_drafts(7, 3, Some(&q35_hist), &stoch_cfg, &q35_keys, q35_st.as_mut())
        .unwrap();
    assert_eq!(q35_prop.densities.len(), 3);
    for d in &q35_prop.densities {
        match d {
            GenericDraftDensity::Full { log_density } => assert_eq!(log_density.shape(), vec![1, 64]),
            other => panic!("Qwen35 MTP stochastic fallback must emit Full [1,V], got {other:?}"),
        }
    }

    // Also verify ModelOpt `weight_packed` MTP detection + per-expert Affine quantization.
    let st_opt_dir = dir.path().join("q35_modelopt_mtp");
    fs::create_dir_all(&st_opt_dir).unwrap();
    fs::write(
        st_opt_dir.join("config.json"),
        serde_json::to_string_pretty(&cfg_vlm).unwrap(),
    )
    .unwrap();
    // Replace Trellis `mtp.fc` with ModelOpt `weight_packed` + per-expert 4-bit Affine experts.
    for suf in ["tq_words", "tq_rscale", "tq_isign", "tq_osign"] {
        t.remove(&format!("{mp}.fc.{suf}"));
    }
    let fc_dense = MlxArray::from_slice_f32(&det_f32(650, h * 2 * h, 0.15), &[h as i32, (2 * h) as i32]).unwrap();
    let (fc_q, fc_s, _) = ops::quantize(&fc_dense, Some(16), Some(4), "nvfp4").unwrap();
    eval(&[&fc_q, &fc_s]).unwrap();
    let fc_u8 = ops::view(&fc_q, Dtype::UInt8).unwrap();
    eval(&[&fc_u8]).unwrap();
    t.insert(
        format!("{mp}.fc.weight_packed"),
        OwnedTensor {
            dtype: StDtype::U8,
            shape: fc_u8.shape().iter().map(|&d| d as usize).collect(),
            data: fc_u8.to_vec_u8().unwrap(),
        },
    );
    t.insert(
        format!("{mp}.fc.weight_scale"),
        OwnedTensor {
            dtype: StDtype::U8,
            shape: fc_s.shape().iter().map(|&d| d as usize).collect(),
            data: fc_s.to_vec_u8().unwrap(),
        },
    );
    t.insert(
        format!("{mp}.fc.weight_global_scale"),
        OwnedTensor {
            dtype: StDtype::F32,
            shape: vec![1],
            data: f32_to_le_bytes(&[1.0]),
        },
    );
    for e in 0..n_exp {
        let ep = format!("{lp}.mlp.experts.{e}");
        for p in ["gate_proj", "up_proj", "down_proj"] {
            t.remove(&format!("{ep}.{p}.global_scale"));
        }
        add_affine_quant_2d(&mut t, &format!("{ep}.gate_proj"), inter, h, 4, 32, 660 + e as u64, 0.15);
        add_affine_quant_2d(&mut t, &format!("{ep}.up_proj"), inter, h, 4, 32, 670 + e as u64, 0.15);
        add_affine_quant_2d(&mut t, &format!("{ep}.down_proj"), h, inter, 4, 32, 680 + e as u64, 0.15);
    }
    write_safetensors_file(&st_opt_dir.join("model.safetensors"), &t);
    let m_opt = Qwen35Model::load_from_dir("q35-opt", &st_opt_dir, true, true, false)
        .expect("load Qwen3.5 with ModelOpt weight_packed MTP & per-expert Affine MoE");
    assert!(m_opt.mtp.is_some(), "ModelOpt weight_packed MTP must be detected");
}

// ============================================================================
// Item 7: Gemma4ChatAdapter mandatory `<bos>` (id=2) + non-thinking suppression
// ============================================================================

fn build_gemma4_test_tokenizer(include_bos: bool, custom_bos_id: Option<u32>) -> Qwen4Tokenizer {
    let mut vocab = serde_json::Map::new();
    let mut added = Vec::new();
    let mut push = |tok: &str, id: u32, special: bool| {
        vocab.insert(tok.to_string(), json!(id));
        if special {
            added.push(json!({
                "id": id,
                "content": tok,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }));
        }
    };
    push("<pad>", 0, true);
    push("<eos>", 1, true);
    if include_bos {
        push("<bos>", custom_bos_id.unwrap_or(2), true);
    }
    push("<unk>", 3, true);
    push("<|turn>", 105, true);
    push("<turn|>", 106, true);
    push("<|channel>", 107, true);
    push("<channel|>", 108, true);
    let mut nid = 10u32;
    for s in ["user", "model", "thought", "Hello", "\n", " "] {
        push(s, nid, false);
        nid += 1;
    }
    for c in 'a'..='z' {
        let s = c.to_string();
        if !vocab.contains_key(&s) {
            vocab.insert(s, json!(nid));
            nid += 1;
        }
    }
    for c in 'A'..='Z' {
        let s = c.to_string();
        if !vocab.contains_key(&s) {
            vocab.insert(s, json!(nid));
            nid += 1;
        }
    }
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "vocab": vocab,
            "merges": []
        }
    });
    let dir = TempDir::new().unwrap();
    fs::write(
        dir.path().join("tokenizer.json"),
        serde_json::to_vec(&tok_json).unwrap(),
    )
    .unwrap();
    Qwen4Tokenizer::from_dir(dir.path()).unwrap()
}

#[test]
fn test_pass_b_item7_gemma4_chat_adapter_bos_and_non_thinking_suppression() {
    let tok = build_gemma4_test_tokenizer(true, Some(2));
    let adapter = Gemma4ChatAdapter::default();
    let ch_open = tok.token_to_id("<|channel>").unwrap();
    let ch_close = tok.token_to_id("<channel|>").unwrap();

    // Non-thinking default (`enable_thinking: None`)
    let (ids_def, in_think_def) = adapter
        .encode_chat_prompt(&[ChatMessage::user("Hello")], &[], &ChatOptions::default(), &tok)
        .unwrap();
    assert_eq!(ids_def[0], 2, "Gemma4 prompt must start with <bos> (id=2)");
    assert!(!in_think_def);
    assert!(ids_def.contains(&ch_open));
    assert_eq!(
        ids_def.last().copied(),
        Some(ch_close),
        "non-thinking prompt must end with `<|channel>thought\\n<channel|>`"
    );

    // Explicit non-thinking (`enable_thinking: Some(false)`)
    let (ids_no_think, in_think_no) = adapter
        .encode_chat_prompt(
            &[ChatMessage::user("Hello")],
            &[],
            &ChatOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                ..ChatOptions::default()
            },
            &tok,
        )
        .unwrap();
    assert_eq!(ids_no_think, ids_def);
    assert!(!in_think_no);

    // Explicit thinking (`enable_thinking: Some(true)`): opens `<|channel>thought\n` WITHOUT closing `<channel|>`
    let (ids_think, in_think_yes) = adapter
        .encode_chat_prompt(
            &[ChatMessage::user("Hello")],
            &[],
            &ChatOptions {
                add_generation_prompt: true,
                enable_thinking: Some(true),
                ..ChatOptions::default()
            },
            &tok,
        )
        .unwrap();
    assert_eq!(ids_think[0], 2);
    assert!(in_think_yes);
    assert!(ids_think.contains(&ch_open));
    assert!(!ids_think.contains(&ch_close));

    // `add_generation_prompt: false` still prepends `<bos>` without channel block
    let (ids_nogen, in_think_nogen) = adapter
        .encode_chat_prompt(
            &[ChatMessage::user("Hello")],
            &[],
            &ChatOptions {
                add_generation_prompt: false,
                ..ChatOptions::default()
            },
            &tok,
        )
        .unwrap();
    assert_eq!(ids_nogen[0], 2);
    assert!(!in_think_nogen);
    assert!(!ids_nogen.contains(&ch_open));

    // Missing `<bos>` in tokenizer falls back to `GEMMA4_DEFAULT_BOS_ID` (2).
    let tok_no_bos = build_gemma4_test_tokenizer(false, None);
    let (ids_fb, _) = adapter
        .encode_chat_prompt(&[ChatMessage::user("Hello")], &[], &ChatOptions::default(), &tok_no_bos)
        .unwrap();
    assert_eq!(ids_fb[0], GEMMA4_DEFAULT_BOS_ID);
}

// ============================================================================
// Item 8: Gemma4 missing same-type donor error, wrapped snapshot-less ring rollback,
//         and request-private `Gemma4Cache::latest_shared_kv` isolation
// ============================================================================

fn write_minimal_gemma4_dir(dir: &Path, layer_types: &[&str], num_kv_shared: usize, with_asst: bool) {
    let vocab = 64usize;
    let hidden = 32usize;
    let inter = 48usize;
    let n_heads = 2usize;
    let n_kv = 2usize;
    let head_dim = 16usize;
    let global_head_dim = 32usize;
    let sliding_window = 6usize;

    let mut text_cfg = json!({
        "model_type": "gemma4_text",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layer_types.len(),
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "global_head_dim": global_head_dim,
        "num_kv_shared_layers": num_kv_shared,
        "hidden_size_per_layer_input": 0,
        "sliding_window": sliding_window,
        "layer_types": layer_types,
        "attention_k_eq_v": false,
        "use_double_wide_mlp": false,
        "enable_moe_block": false,
        "rms_norm_eps": 1e-6,
        "final_logit_softcapping": 30.0,
        "tie_word_embeddings": true,
        "max_position_embeddings": 1024,
        "eos_token_id": [1, 106]
    });
    if with_asst {
        text_cfg["mtp_assistant_config"] = json!({
            "model_type": "gemma4_assistant",
            "backbone_hidden_size": hidden,
            "block_size": 4,
            "text_config": {
                "hidden_size": 16,
                "num_hidden_layers": 2,
                "intermediate_size": 24,
                "num_attention_heads": n_heads,
                "head_dim": head_dim,
                "global_head_dim": global_head_dim,
                "num_key_value_heads": n_kv,
                "sliding_window": sliding_window,
                "layer_types": ["sliding_attention", "full_attention"],
                "rms_norm_eps": 1e-6
            }
        });
    }
    let root = json!({ "model_type": "gemma4", "text_config": text_cfg });
    fs::write(dir.join("config.json"), serde_json::to_string_pretty(&root).unwrap()).unwrap();

    let mut t: HashMap<String, OwnedTensor> = HashMap::new();
    let p = "language_model.model";
    add_bf16(&mut t, format!("{p}.embed_tokens.weight"), &[vocab, hidden], 800, 0.2);
    add_f32(&mut t, format!("{p}.norm.weight"), &[hidden], vec![1.0; hidden]);
    let first_shared = layer_types.len().saturating_sub(num_kv_shared);
    for (l, &lt) in layer_types.iter().enumerate() {
        let lp = format!("{p}.layers.{l}");
        let is_full = lt == "full_attention";
        let hd = if is_full { global_head_dim } else { head_dim };
        let seed = 810 + (l as u64) * 20;
        add_f32(&mut t, format!("{lp}.input_layernorm.weight"), &[hidden], vec![1.0; hidden]);
        add_f32(&mut t, format!("{lp}.post_attention_layernorm.weight"), &[hidden], vec![1.0; hidden]);
        add_f32(&mut t, format!("{lp}.pre_feedforward_layernorm.weight"), &[hidden], vec![1.0; hidden]);
        add_f32(&mut t, format!("{lp}.post_feedforward_layernorm.weight"), &[hidden], vec![1.0; hidden]);
        add_bf16(&mut t, format!("{lp}.self_attn.q_proj.weight"), &[n_heads * hd, hidden], seed + 1, 0.15);
        add_f32(&mut t, format!("{lp}.self_attn.q_norm.weight"), &[hd], vec![1.0; hd]);
        if l < first_shared {
            add_bf16(&mut t, format!("{lp}.self_attn.k_proj.weight"), &[n_kv * hd, hidden], seed + 2, 0.15);
            add_f32(&mut t, format!("{lp}.self_attn.k_norm.weight"), &[hd], vec![1.0; hd]);
            add_bf16(&mut t, format!("{lp}.self_attn.v_proj.weight"), &[n_kv * hd, hidden], seed + 3, 0.15);
        }
        add_bf16(&mut t, format!("{lp}.self_attn.o_proj.weight"), &[hidden, n_heads * hd], seed + 4, 0.15);
        add_bf16(&mut t, format!("{lp}.mlp.gate_proj.weight"), &[inter, hidden], seed + 5, 0.15);
        add_bf16(&mut t, format!("{lp}.mlp.up_proj.weight"), &[inter, hidden], seed + 6, 0.15);
        add_bf16(&mut t, format!("{lp}.mlp.down_proj.weight"), &[hidden, inter], seed + 7, 0.15);
        add_f32(&mut t, format!("{lp}.layer_scalar"), &[1], vec![1.0]);
    }
    if with_asst {
        let ap = "language_model.mtp";
        add_bf16(&mut t, format!("{ap}.pre_projection.weight"), &[16, 2 * hidden], 890, 0.15);
        add_bf16(&mut t, format!("{ap}.post_projection.weight"), &[hidden, 16], 891, 0.15);
        add_f32(&mut t, format!("{ap}.model.norm.weight"), &[16], vec![1.0; 16]);
        for (l, &lt) in ["sliding_attention", "full_attention"].iter().enumerate() {
            let lp = format!("{ap}.model.layers.{l}");
            let hd = if lt == "full_attention" { global_head_dim } else { head_dim };
            let seed = 900 + (l as u64) * 10;
            add_f32(&mut t, format!("{lp}.input_layernorm.weight"), &[16], vec![1.0; 16]);
            add_f32(&mut t, format!("{lp}.post_attention_layernorm.weight"), &[16], vec![1.0; 16]);
            add_f32(&mut t, format!("{lp}.pre_feedforward_layernorm.weight"), &[16], vec![1.0; 16]);
            add_f32(&mut t, format!("{lp}.post_feedforward_layernorm.weight"), &[16], vec![1.0; 16]);
            add_bf16(&mut t, format!("{lp}.self_attn.q_proj.weight"), &[n_heads * hd, 16], seed + 1, 0.15);
            add_f32(&mut t, format!("{lp}.self_attn.q_norm.weight"), &[hd], vec![1.0; hd]);
            add_bf16(&mut t, format!("{lp}.self_attn.o_proj.weight"), &[16, n_heads * hd], seed + 2, 0.15);
            add_bf16(&mut t, format!("{lp}.mlp.gate_proj.weight"), &[24, 16], seed + 3, 0.15);
            add_bf16(&mut t, format!("{lp}.mlp.up_proj.weight"), &[24, 16], seed + 4, 0.15);
            add_bf16(&mut t, format!("{lp}.mlp.down_proj.weight"), &[16, 24], seed + 5, 0.15);
            add_f32(&mut t, format!("{lp}.layer_scalar"), &[1], vec![1.0]);
        }
    }
    write_safetensors_file(&dir.join("model.safetensors"), &t);
}

#[test]
fn test_pass_b_item8_gemma4_donor_validation_ring_rollback_and_cache_isolation() {
    // 8a. Missing same-type non-shared donor must return Err (never OOB panic on `gcache.slots`).
    let bad_dir = TempDir::new().unwrap();
    write_minimal_gemma4_dir(
        bad_dir.path(),
        &["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        2,
        false,
    );
    let bad_cfg = Gemma4Config::from_model_dir(bad_dir.path()).unwrap();
    assert!(
        bad_cfg.donor_layer_map().is_err(),
        "shared full_attention layer without non-shared full_attention donor must error"
    );
    assert!(
        Gemma4Model::load_from_dir("g4-bad-donor", bad_dir.path(), true, false).is_err(),
        "Gemma4Model::load_from_dir must reject missing same-type donor"
    );

    // 8b. `store_logical_into_ring`: wrapped ring (`offset = 10 > w = 6`) snapshot-less rollback
    //     by 3 tokens leaves `keep = 3 < w = 6` with `new_offset = 7 > w = 6`.
    let mut ring = Gemma4SlidingRingCache::new(6);
    for t in 0..10u32 {
        let k = MlxArray::from_slice_f32(&[t as f32, (t * 10) as f32], &[1, 1, 1, 2]).unwrap();
        let v = MlxArray::from_slice_f32(&[(t + 100) as f32, (t + 200) as f32], &[1, 1, 1, 2]).unwrap();
        let _ = ring.update_and_fetch(&k, &v, false).unwrap();
    }
    assert!(ring.is_wrapped());
    assert_eq!(ring.offset, 10);
    assert_eq!(ring.stored_len(), 6);
    // Snapshot-less rollback of 3 tokens (`accepted=0, num_drafts=3` -> `trim_n=3`, `keep=3 < w=6`, `new_offset=7`).
    ring.rollback_speculative(0, 3)
        .expect("wrapped snapshot-less rollback must not panic or OOB");
    assert_eq!(ring.stored_len(), 3);
    assert_eq!(ring.write_ptr(), 3);
    assert!(!ring.is_wrapped());
    assert_eq!(ring.offset, 7);
    let (lk, lv) = ring.to_logical_kv().unwrap().unwrap();
    eval(&[&lk, &lv]).unwrap();
    assert_eq!(lk.to_vec_f32().unwrap(), vec![4.0, 40.0, 5.0, 50.0, 6.0, 60.0]);
    assert_eq!(lv.to_vec_f32().unwrap(), vec![104.0, 204.0, 105.0, 205.0, 106.0, 206.0]);

    // 8c. Request-private `Gemma4Cache::latest_shared_kv` isolation under interleaved requests!
    let ok_dir = TempDir::new().unwrap();
    write_minimal_gemma4_dir(ok_dir.path(), &["sliding_attention", "full_attention"], 0, true);
    let model = Gemma4Model::load_from_dir("g4-iso", ok_dir.path(), true, true).unwrap();
    let eff = LlmEffectiveParams {
        mtp_enabled: true,
        ..LlmEffectiveParams::default()
    };
    let mut cache_a = model.make_llm_cache(&eff);
    let mut cache_b = model.make_llm_cache(&eff);
    let mut state_a = model.make_speculative_state(&eff).unwrap();
    let mut state_b = model.make_speculative_state(&eff).unwrap();

    let prompt_a = [2u32, 5, 9]; // len = 3
    let prompt_b = [10u32, 11, 12, 13, 14, 15, 16]; // len = 7

    // Interleave forward A, then forward B (previously B clobbered model-global latest_shared_kv!),
    // then observe taps for A and B!
    let out_a = model
        .forward_tokens_mode(&prompt_a, cache_a.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    let out_b = model
        .forward_tokens_mode(&prompt_b, cache_b.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();

    // Verify caches themselves hold their own isolated `latest_shared_kv`.
    assert_eq!(
        cache_a.as_any().downcast_ref::<Gemma4Cache>().unwrap().latest_shared_kv.as_ref().unwrap().valid_len,
        3
    );
    assert_eq!(
        cache_b.as_any().downcast_ref::<Gemma4Cache>().unwrap().latest_shared_kv.as_ref().unwrap().valid_len,
        7
    );

    model
        .observe_speculative_taps_with_cache(
            &out_a.hidden_taps,
            &prompt_a,
            prompt_a.len(),
            cache_a.as_ref(),
            state_a.as_mut(),
        )
        .unwrap();
    model
        .observe_speculative_taps_with_cache(
            &out_b.hidden_taps,
            &prompt_b,
            prompt_b.len(),
            cache_b.as_ref(),
            state_b.as_mut(),
        )
        .unwrap();
    let sa = state_a.as_any().downcast_ref::<Gemma4AssistantState>().unwrap();
    let sb = state_b.as_any().downcast_ref::<Gemma4AssistantState>().unwrap();
    assert_eq!(sa.shared_kv.as_ref().unwrap().valid_len, 3);
    assert_eq!(sb.shared_kv.as_ref().unwrap().valid_len, 7);

    // Compare Request A's assistant drafts against a solo Request A run (must be bit-identical!).
    let greedy = GpuSamplingConfig {
        temperature: 0.0,
        ..GpuSamplingConfig::default()
    };
    let drafts_a_interleaved = model
        .propose_speculative_drafts(18, 3, None, &greedy, &[], state_a.as_mut())
        .unwrap();
    let mut cache_solo = model.make_llm_cache(&eff);
    let mut state_solo = model.make_speculative_state(&eff).unwrap();
    let out_solo = model
        .forward_tokens_mode(&prompt_a, cache_solo.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    model
        .observe_speculative_taps_with_cache(
            &out_solo.hidden_taps,
            &prompt_a,
            prompt_a.len(),
            cache_solo.as_ref(),
            state_solo.as_mut(),
        )
        .unwrap();
    let drafts_a_solo = model
        .propose_speculative_drafts(18, 3, None, &greedy, &[], state_solo.as_mut())
        .unwrap();
    for (ti, ts) in drafts_a_interleaved.tokens.iter().zip(drafts_a_solo.tokens.iter()) {
        eval(&[ti, ts]).unwrap();
        assert_eq!(ti.item_u32().unwrap(), ts.item_u32().unwrap());
    }

    // Verify Gemma 4 assistant stochastic fallback (`top_k=0, top_p=0.8` + penalties) emits Full `[1, V]`!
    let stoch_cfg = GpuSamplingConfig {
        temperature: 0.75,
        top_k: 0,
        top_p: 0.8,
        repetition_penalty: 1.4,
        presence_penalty: 0.4,
        ..GpuSamplingConfig::default()
    };
    let g4_hist = MlxArray::from_slice_i32(&[2, 5, 9], &[3]).unwrap();
    let g4_keys: Vec<MlxArray> = (0..3).map(|i| ops::random_key(8100 + i).unwrap()).collect();
    let g4_stoch = model
        .propose_speculative_drafts(18, 3, Some(&g4_hist), &stoch_cfg, &g4_keys, state_a.as_mut())
        .unwrap();
    assert_eq!(g4_stoch.densities.len(), 3);
    for d in &g4_stoch.densities {
        match d {
            GenericDraftDensity::Full { log_density } => assert_eq!(log_density.shape(), vec![1, 64]),
            other => panic!("Gemma4 assistant stochastic fallback must emit Full [1,V], got {other:?}"),
        }
    }
}

// ============================================================================
// Items 9 & 10: DeepSeek-V4.1 `wo_a` NVFP4 global_scale, manifest/external Engram
//               RAM & SSD + memory accounting, Trellis DSpark probe, and image-mask
//               speculative verify rollback bit-exact Engram history parity
// ============================================================================

fn write_deepseek_tokenizer(dir: &Path) {
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 0, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<｜end▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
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
                "foo": 12,
                "bar": 13,
                "baz": 14,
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

fn build_deepseek_v41_dir(
    dir: &Path,
    use_external_manifest_engram: bool,
    use_trellis_dspark_wq_a: bool,
) -> usize {
    write_deepseek_tokenizer(dir);
    let tok = Qwen4Tokenizer::from_dir(dir).unwrap();
    let (_, compressed_vocab) = rumlx_llm::build_deepseek_compressed_token_map(&tok).unwrap();

    let vocab = 16usize;
    let dim = 128usize;
    let n_heads = 4usize;
    let head_dim = 32usize;
    let rope_head_dim = 16usize;
    let q_lora = 128usize;
    let o_groups = 2usize;
    let o_lora = 16usize;
    let group_dim = (n_heads * head_dim) / o_groups; // 64
    let idx_heads = 2usize;
    let idx_dim = 32usize;
    let moe_inter = 32usize;
    let n_exp = 4usize;
    let n_act = 2usize;
    let hc = 4usize;
    let hc_size = hc * (hc + 2);
    // Engram: max_ngram_size=3, n_heads=2, vocab_size=200, head_dim=32 (so GS32 affine & GS16 NVFP4 fit cleanly!)
    let eng_head_dim = 32usize;
    let engram_rows = [890usize, 964usize];

    let mut engram_tables_json = serde_json::Map::new();
    if use_external_manifest_engram {
        engram_tables_json.insert(
            "language_model.layers.1.engram.embed".into(),
            json!({
                "weight_key": "ext_l1_engram.weight",
                "weight_file": "ext_engram_l1.safetensors",
                "scale_key": "ext_l1_engram.scales",
                "scale_file": "ext_engram_l1.safetensors",
                "bias_key": "ext_l1_engram.biases",
                "bias_file": "ext_engram_l1.safetensors",
                "bits": 4,
                "group_size": 32,
                "mode": "affine"
            }),
        );
        engram_tables_json.insert(
            "language_model.layers.3.engram.embed".into(),
            json!({
                "weight_key": "ext_l3_engram.weight",
                "weight_file": "ext_engram_l3.safetensors",
                "scale_key": "ext_l3_engram.scales",
                "scale_file": "ext_engram_l3.safetensors",
                "global_scale_key": "ext_l3_engram.global_scale",
                "global_scale_file": "ext_engram_l3.safetensors",
                "bits": 4,
                "group_size": 16,
                "mode": "nvfp4"
            }),
        );
    }

    let cfg_json = json!({
        "model_type": "deepseek_v41",
        "is_flash": true,
        "variant": "flash",
        // Intentionally set global quantization to 8-bit GS64 so we prove Engram uses per-table manifest
        // (4-bit GS32 & NVFP4 GS16) rather than global defaults!
        "quantization": { "bits": 8, "group_size": 64, "mode": "affine" },
        "omlx_deepseek_v41": {
            "preserve_mtp": true,
            "engram_tables": engram_tables_json
        },
        "text_config": {
            "model_type": "deepseek_v41",
            "max_position_embeddings": 1024,
            "vocab_size": vocab,
            "hidden_size": dim,
            "moe_intermediate_size": moe_inter,
            "num_hidden_layers": 4,
            "num_nextn_predict_layers": 1,
            "num_attention_heads": n_heads,
            "n_routed_experts": n_exp,
            "n_shared_experts": 1,
            "num_experts_per_tok": n_act,
            "scoring_func": "sqrtsoftplus",
            "gate_temp": 1.0,
            "norm_topk_prob": true,
            "routed_scaling_factor": 1.0,
            "swiglu_limit": 7.0,
            "q_lora_rank": q_lora,
            "head_dim": head_dim,
            "qk_rope_head_dim": rope_head_dim,
            "rms_norm_eps": 1e-20,
            "o_groups": o_groups,
            "o_lora_rank": o_lora,
            "sliding_window": 4,
            "compress_ratios": [0, 3, 3, 1, 0],
            "kv_source_layer_ids": [1, 3],
            "index_source_layer_ids": [1, 3],
            "compress_rope_theta": 40000.0,
            "original_seq_len": 0,
            "rope_theta": 10000.0,
            "rope_factor": 1.0,
            "beta_fast": 32,
            "beta_slow": 1,
            "index_n_heads": idx_heads,
            "index_head_dim": idx_dim,
            "index_topk": 4,
            "candidate_source_layer_id": -1,
            "hc_mult": hc,
            "hc_sinkhorn_iters": 4,
            "hc_eps": 1e-6,
            "engram_layer_ids": [1, 3],
            "engram_num_embeddings": engram_rows,
            "engram_max_ngram_size": 3,
            "engram_vocab_size": 200,
            "engram_n_heads": 2,
            "engram_head_dim": eng_head_dim,
            "engram_pad_token_id": 2,
            "engram_compressed_vocab_size": compressed_vocab,
            "dspark_block_size": 3,
            "dspark_noise_token_id": 2,
            "dspark_target_layer_ids": [0, 2],
            "dspark_markov_rank": 16,
            "dspark_n_routed_experts": n_exp,
            "dspark_num_experts_per_tok": n_act,
            "eos_token_id": [1],
            "image_token_id": 15
        }
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg_json).unwrap(),
    )
    .unwrap();

    let mut t: HashMap<String, OwnedTensor> = HashMap::new();
    let p = "language_model.";
    add_bf16(&mut t, format!("{p}embed.weight"), &[vocab, dim], 1, 0.25);
    add_f32(&mut t, format!("{p}norm.weight"), &[dim], vec![1.0; dim]);
    add_bf16(&mut t, format!("{p}head.weight"), &[vocab, dim], 2, 0.2);

    for i in 0..4usize {
        let lp = format!("{p}layers.{i}");
        let s = 1000 + (i as u64) * 100;
        add_f32(&mut t, format!("{lp}.attn_norm.weight"), &[dim], vec![1.0; dim]);
        add_f32(&mut t, format!("{lp}.ffn_norm.weight"), &[dim], vec![1.0; dim]);
        add_f32(&mut t, format!("{lp}.hc_attn_fn"), &[hc_size, hc * dim], det_f32(s + 1, hc_size * hc * dim, 0.1));
        add_f32(&mut t, format!("{lp}.hc_attn_base"), &[hc_size], det_f32(s + 2, hc_size, 0.2));
        add_f32(&mut t, format!("{lp}.hc_attn_scale"), &[3], vec![0.3, 0.3, 0.5]);
        add_f32(&mut t, format!("{lp}.hc_ffn_fn"), &[hc_size, hc * dim], det_f32(s + 3, hc_size * hc * dim, 0.1));
        add_f32(&mut t, format!("{lp}.hc_ffn_base"), &[hc_size], det_f32(s + 4, hc_size, 0.2));
        add_f32(&mut t, format!("{lp}.hc_ffn_scale"), &[3], vec![0.3, 0.3, 0.5]);

        let ap = format!("{lp}.attn");
        add_f32(&mut t, format!("{ap}.attn_sink"), &[n_heads], vec![0.05, -0.1, 0.2, 0.0]);
        add_bf16(&mut t, format!("{ap}.wq_a.weight"), &[q_lora, dim], s + 10, 0.15);
        add_f32(&mut t, format!("{ap}.q_norm.weight"), &[q_lora], vec![1.0; q_lora]);
        add_bf16(&mut t, format!("{ap}.wq_b.weight"), &[n_heads * head_dim, q_lora], s + 11, 0.15);
        add_bf16(&mut t, format!("{ap}.wkv.weight"), &[head_dim, dim], s + 12, 0.15);
        add_f32(&mut t, format!("{ap}.kv_norm.weight"), &[head_dim], vec![1.0; head_dim]);
        add_bf16(&mut t, format!("{ap}.wo_a.weight"), &[o_groups * o_lora, group_dim], s + 13, 0.15);
        add_bf16(&mut t, format!("{ap}.wo_b.weight"), &[dim, o_groups * o_lora], s + 14, 0.15);
        if i == 1 || i == 3 {
            let cp = format!("{ap}.compressor");
            add_bf16(&mut t, format!("{cp}.wkv.weight"), &[head_dim, dim], s + 15, 0.15);
            add_f32(&mut t, format!("{cp}.norm.weight"), &[head_dim], vec![1.0; head_dim]);
            if i == 1 {
                add_bf16(&mut t, format!("{cp}.wgate.weight"), &[head_dim, dim], s + 16, 0.25);
            }
            add_bf16(&mut t, format!("{ap}.indexer.wk.weight"), &[idx_dim, head_dim], s + 17, 0.15);
            add_f32(&mut t, format!("{ap}.indexer.k_norm.weight"), &[idx_dim], vec![1.0; idx_dim]);
            add_bf16(&mut t, format!("{ap}.indexer.wq_b.weight"), &[idx_heads * idx_dim, q_lora], s + 18, 0.15);
            add_bf16(&mut t, format!("{ap}.indexer.weights_proj.weight"), &[idx_heads, dim], s + 19, 0.15);
        } else if i == 2 {
            add_bf16(&mut t, format!("{ap}.indexer.wq_b.weight"), &[idx_heads * idx_dim, q_lora], s + 18, 0.15);
            add_bf16(&mut t, format!("{ap}.indexer.weights_proj.weight"), &[idx_heads, dim], s + 19, 0.15);
        }

        let fp = format!("{lp}.ffn");
        add_f32(&mut t, format!("{fp}.gate.weight"), &[n_exp, dim], det_f32(s + 20, n_exp * dim, 0.2));
        add_f32(&mut t, format!("{fp}.gate.bias"), &[n_exp], vec![0.0; n_exp]);
        add_bf16(&mut t, format!("{fp}.experts.w1.weight"), &[n_exp, moe_inter, dim], s + 21, 0.12);
        add_bf16(&mut t, format!("{fp}.experts.w3.weight"), &[n_exp, moe_inter, dim], s + 22, 0.12);
        add_bf16(&mut t, format!("{fp}.experts.w2.weight"), &[n_exp, dim, moe_inter], s + 23, 0.12);
        add_bf16(&mut t, format!("{fp}.shared_experts.w1.weight"), &[moe_inter, dim], s + 24, 0.12);
        add_bf16(&mut t, format!("{fp}.shared_experts.w3.weight"), &[moe_inter, dim], s + 25, 0.12);
        add_bf16(&mut t, format!("{fp}.shared_experts.w2.weight"), &[dim, moe_inter], s + 26, 0.12);

        if let Some(eng_idx) = [1usize, 3usize].iter().position(|&x| x == i) {
            let ep = format!("{lp}.engram");
            let rows = engram_rows[eng_idx];
            if use_external_manifest_engram {
                let mut ext: HashMap<String, OwnedTensor> = HashMap::new();
                if i == 1 {
                    add_affine_quant_2d(&mut ext, "ext_l1_engram", rows, eng_head_dim, 4, 32, s + 40, 0.25);
                    write_safetensors_file(&dir.join("ext_engram_l1.safetensors"), &ext);
                } else {
                    add_nvfp4_quant_2d(&mut ext, "ext_l3_engram", rows, eng_head_dim, 3.25, s + 40, 0.25);
                    write_safetensors_file(&dir.join("ext_engram_l3.safetensors"), &ext);
                }
            } else {
                add_bf16(&mut t, format!("{ep}.embed.weight"), &[rows, eng_head_dim], s + 40, 0.25);
            }
            add_bf16(&mut t, format!("{ep}.wkv.weight"), &[dim * (hc + 1), 4 * eng_head_dim], s + 41, 0.15);
            add_f32(&mut t, format!("{ep}.q_weight"), &[hc, dim], vec![1.0; hc * dim]);
            add_f32(&mut t, format!("{ep}.k_weight"), &[hc, dim], vec![1.0; hc * dim]);
        }
    }

    // DSpark stage 0 (`language_model.mtp.0.*`)
    let mp = format!("{p}mtp.0");
    let ms = 9000u64;
    add_bf16(&mut t, format!("{mp}.main_proj.weight"), &[dim, 2 * dim], ms + 1, 0.12);
    add_f32(&mut t, format!("{mp}.main_norm.weight"), &[dim], vec![1.0; dim]);
    add_f32(&mut t, format!("{mp}.attn_norm.weight"), &[dim], vec![1.0; dim]);
    add_f32(&mut t, format!("{mp}.ffn_norm.weight"), &[dim], vec![1.0; dim]);
    add_f32(&mut t, format!("{mp}.hc_attn_fn"), &[hc_size, hc * dim], det_f32(ms + 2, hc_size * hc * dim, 0.12));
    add_f32(&mut t, format!("{mp}.hc_attn_base"), &[hc_size], det_f32(ms + 3, hc_size, 0.2));
    add_f32(&mut t, format!("{mp}.hc_attn_scale"), &[3], vec![0.3, 0.3, 0.5]);
    add_f32(&mut t, format!("{mp}.hc_ffn_fn"), &[hc_size, hc * dim], det_f32(ms + 4, hc_size * hc * dim, 0.12));
    add_f32(&mut t, format!("{mp}.hc_ffn_base"), &[hc_size], det_f32(ms + 5, hc_size, 0.2));
    add_f32(&mut t, format!("{mp}.hc_ffn_scale"), &[3], vec![0.3, 0.3, 0.5]);
    add_f32(&mut t, format!("{mp}.attn.attn_sink"), &[n_heads], vec![0.05, -0.1, 0.2, 0.0]);
    if use_trellis_dspark_wq_a {
        // Trellis `oQh v2` `wq_a` (NO `.weight` key!)
        add_trellis_linear(&mut t, &format!("{mp}.attn.wq_a"), q_lora, dim, ms + 10);
    } else {
        add_bf16(&mut t, format!("{mp}.attn.wq_a.weight"), &[q_lora, dim], ms + 10, 0.15);
    }
    add_f32(&mut t, format!("{mp}.attn.q_norm.weight"), &[q_lora], vec![1.0; q_lora]);
    add_bf16(&mut t, format!("{mp}.attn.wq_b.weight"), &[n_heads * head_dim, q_lora], ms + 11, 0.15);
    add_bf16(&mut t, format!("{mp}.attn.wkv.weight"), &[head_dim, dim], ms + 12, 0.15);
    add_f32(&mut t, format!("{mp}.attn.kv_norm.weight"), &[head_dim], vec![1.0; head_dim]);
    add_bf16(&mut t, format!("{mp}.attn.wo_a.weight"), &[o_groups * o_lora, group_dim], ms + 13, 0.15);
    add_bf16(&mut t, format!("{mp}.attn.wo_b.weight"), &[dim, o_groups * o_lora], ms + 14, 0.15);
    add_f32(&mut t, format!("{mp}.ffn.gate.weight"), &[n_exp, dim], det_f32(ms + 20, n_exp * dim, 0.2));
    add_f32(&mut t, format!("{mp}.ffn.gate.bias"), &[n_exp], vec![0.0; n_exp]);
    add_bf16(&mut t, format!("{mp}.ffn.experts.w1.weight"), &[n_exp, moe_inter, dim], ms + 21, 0.12);
    add_bf16(&mut t, format!("{mp}.ffn.experts.w3.weight"), &[n_exp, moe_inter, dim], ms + 22, 0.12);
    add_bf16(&mut t, format!("{mp}.ffn.experts.w2.weight"), &[n_exp, dim, moe_inter], ms + 23, 0.12);
    add_bf16(&mut t, format!("{mp}.ffn.shared_experts.w1.weight"), &[moe_inter, dim], ms + 24, 0.12);
    add_bf16(&mut t, format!("{mp}.ffn.shared_experts.w3.weight"), &[moe_inter, dim], ms + 25, 0.12);
    add_bf16(&mut t, format!("{mp}.ffn.shared_experts.w2.weight"), &[dim, moe_inter], ms + 26, 0.12);
    add_f32(&mut t, format!("{mp}.norm.weight"), &[dim], vec![1.0; dim]);
    add_bf16(&mut t, format!("{mp}.markov_head.embed.weight"), &[vocab, 16], ms + 30, 0.2);
    add_bf16(&mut t, format!("{mp}.markov_head.head.weight"), &[vocab, 16], ms + 31, 0.2);
    add_bf16(&mut t, format!("{mp}.confidence_head.proj.weight"), &[1, dim + 16], ms + 32, 0.2);

    write_safetensors_file(&dir.join("model.safetensors"), &t);
    // Write `model.safetensors.index.json` containing ONLY `model.safetensors` (deliberately
    // omitting the external Engram shards so we test external manifest shard discovery!).
    let mut weight_map = serde_json::Map::new();
    for k in t.keys() {
        weight_map.insert(k.clone(), json!("model.safetensors"));
    }
    let idx = json!({ "metadata": {}, "weight_map": weight_map });
    fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&idx).unwrap(),
    )
    .unwrap();
    compressed_vocab
}

#[test]
fn test_pass_b_item9_deepseek_v41_wo_a_global_scale_manifest_engram_and_trellis_dspark() {
    // 9a. `extract_wo_a_weight_3d` must apply NVFP4 `global_scale` via `dequantize_with_global_scale`.
    let w_f32 = MlxArray::from_slice_f32(&det_f32(901, 32 * 64, 0.4), &[32, 64]).unwrap();
    let gs = MlxArray::from_f32(4.0);
    let (qw, qs, _) =
        ops::quantize_with_global_scale(&w_f32, Some(16), Some(4), "nvfp4", Some(&gs)).unwrap();
    let wo_a = MaybeQuantizedLinear::Quantized(QuantizedLinear::from_parts_with_global_scale(
        qw.clone(),
        qs.clone(),
        None,
        None,
        Some(gs.clone()),
        16,
        4,
        QuantMode::Nvfp4,
    ));
    let w3d = extract_wo_a_weight_3d(&wo_a, 2, 16).unwrap();
    let w3d_ref = ops::dequantize_with_global_scale(
        &qw,
        &qs,
        None,
        Some(16),
        Some(4),
        "nvfp4",
        Some(&gs),
        Some(Dtype::BFloat16),
    )
    .unwrap()
    .reshape(&[2, 16, 64])
    .unwrap();
    assert_eq!(max_abs_diff_arr(&w3d, &w3d_ref), 0.0);
    let w3d_unscaled =
        ops::dequantize(&qw, &qs, None, Some(16), Some(4), "nvfp4", Some(Dtype::BFloat16))
            .unwrap()
            .reshape(&[2, 16, 64])
            .unwrap();
    assert!(
        max_abs_diff_arr(&w3d, &w3d_unscaled) > 0.1,
        "wo_a NVFP4 global_scale=4.0 must not match unscaled dequantize"
    );

    // 9b & 9c. External manifest Engram (4-bit GS32 Affine + NVFP4 GS16 global_scale=3.25)
    //          across BOTH RAM & SSD backends + Pass A memory accounting + Trellis DSpark probe!
    let dir = TempDir::new().unwrap();
    build_deepseek_v41_dir(dir.path(), true, true);

    // Check Pass A + Pass B external Engram memory accounting consistency via `LlmWeightBreakdown`.
    let entry = ModelEntry {
        id: "ds-v41-manifest".into(),
        name: "ds-v41-manifest".into(),
        path: dir.path().to_path_buf(),
        kind: ModelKind::Llm,
        arch: ArchitectureId::DeepSeekV41Flash,
        capabilities: ModelCapabilities::default(),
        disk_bytes: 0,
        default_params: json!({}),
    };
    let breakdown = LlmWeightBreakdown::inspect_entry(&entry);
    assert!(breakdown.has_required_engram);
    assert_eq!(breakdown.engram_layer_count, 2, "must count both external manifest Engram tables");
    assert!(breakdown.ple_shards_bytes > 0, "must bill external manifest Engram shards");
    let hw = HardwareProfile {
        chip_name: "Apple M5 Max".into(),
        total_ram_bytes: 64 * 1024 * 1024 * 1024,
        metal_wired_limit_bytes: 48 * 1024 * 1024 * 1024,
        has_metal4_nax: true,
    };
    let eff_ssd = LlmEffectiveParams {
        ple_mode: PleMode::Ssd,
        ..LlmEffectiveParams::default()
    };
    let (res_mode, budget) = LlmFactory::new()
        .resolve_with_breakdown(&breakdown, &eff_ssd, &hw)
        .unwrap();
    assert_eq!(res_mode, ResolvedPleMode::Ssd);
    assert!(
        budget.resident_weights_bytes >= 2 * (PLE_ROW_CACHE_MAX_BYTES as u64),
        "SSD Engram billing must include 2 * 237 MiB per-layer cache caps"
    );

    // Load under BOTH RAM & SSD modes with Trellis DSpark enabled!
    let m_ram = DeepSeekV41FlashModel::load_from_dir(
        "ds-ram",
        dir.path(),
        ResolvedPleMode::InRam,
        true,
    )
    .expect("load DeepSeek-V4.1 InRam manifest Engram + Trellis DSpark");
    let m_ssd = DeepSeekV41FlashModel::load_from_dir(
        "ds-ssd",
        dir.path(),
        ResolvedPleMode::Ssd,
        true,
    )
    .expect("load DeepSeek-V4.1 SSD manifest Engram + Trellis DSpark");

    assert_eq!(m_ram.speculative_capability(), SpeculativeCapability::DSpark);
    assert_eq!(m_ssd.speculative_capability(), SpeculativeCapability::DSpark);

    let mut c_ram = DeepSeekV41Cache::new(&m_ram.config);
    let mut c_ssd = DeepSeekV41Cache::new(&m_ssd.config);
    let toks = [3u32, 5, 6, 7, 8];
    let o_ram = m_ram
        .forward_with_image_mask(&toks, None, &mut c_ram, false, LogitsMode::AllTokens, None)
        .unwrap();
    let o_ssd = m_ssd
        .forward_with_image_mask(&toks, None, &mut c_ssd, false, LogitsMode::AllTokens, None)
        .unwrap();
    let diff = max_abs_diff_arr(&o_ram.logits, &o_ssd.logits);
    assert_eq!(
        diff, 0.0,
        "4-bit GS32 + NVFP4 global_scale manifest Engram RAM & SSD must be bit-identical (diff={diff})"
    );
    // Verify SSD Engram cache cap stays <= DEEPSEEK_ENGRAM_SSD_CACHE_MAX_BYTES and recorded misses.
    let (_, misses, cached) = m_ssd.layers[1].engram.as_ref().unwrap().table.ssd_stats().unwrap();
    assert!(misses > 0 && cached <= DEEPSEEK_ENGRAM_SSD_CACHE_MAX_BYTES);

    // Verify Trellis DSpark actually drafts tokens end-to-end.
    let eff = LlmEffectiveParams {
        mtp_enabled: true,
        ..LlmEffectiveParams::default()
    };
    let mut ds_st = m_ram.make_speculative_state(&eff).unwrap();
    m_ram
        .observe_speculative_taps(&o_ram.hidden_taps, &toks, toks.len(), ds_st.as_mut())
        .unwrap();
    let greedy = GpuSamplingConfig {
        temperature: 0.0,
        ..GpuSamplingConfig::default()
    };
    let prop = m_ram
        .propose_speculative_drafts(9, 3, None, &greedy, &[], ds_st.as_mut())
        .unwrap();
    assert_eq!(prop.tokens.len(), 3);

    // Also verify DeepSeek-V4.1 DSpark stochastic fallback (`top_k=0, top_p=0.8` + penalties) emits Full `[1, V]`!
    let stoch_cfg = GpuSamplingConfig {
        temperature: 0.75,
        top_k: 0,
        top_p: 0.8,
        repetition_penalty: 1.4,
        presence_penalty: 0.4,
        ..GpuSamplingConfig::default()
    };
    let ds_hist = MlxArray::from_slice_i32(&[3, 5, 6], &[3]).unwrap();
    let ds_keys: Vec<MlxArray> = (0..3).map(|i| ops::random_key(9100 + i).unwrap()).collect();
    let prop_stoch = m_ram
        .propose_speculative_drafts(9, 3, Some(&ds_hist), &stoch_cfg, &ds_keys, ds_st.as_mut())
        .unwrap();
    assert_eq!(prop_stoch.densities.len(), 3);
    for d in &prop_stoch.densities {
        match d {
            GenericDraftDensity::Full { log_density } => assert_eq!(log_density.shape(), vec![1, 16]),
            other => panic!("DeepSeek-V4.1 DSpark stochastic fallback must emit Full [1,V], got {other:?}"),
        }
    }
}

#[test]
fn test_pass_b_item10_deepseek_v41_image_mask_speculative_rollback_parity() {
    let dir = TempDir::new().unwrap();
    build_deepseek_v41_dir(dir.path(), false, false);
    let model = DeepSeekV41FlashModel::load_from_dir(
        "ds-img-rb",
        dir.path(),
        ResolvedPleMode::InRam,
        false,
    )
    .unwrap();

    // Common prefill `[3, 5, 6]`
    let prefix = [3u32, 5, 6];
    let mut spec_cache = DeepSeekV41Cache::new(&model.config);
    let mut serial_cache = DeepSeekV41Cache::new(&model.config);
    let _ = model
        .forward_with_image_mask(&prefix, None, &mut spec_cache, false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    let _ = model
        .forward_with_image_mask(&prefix, None, &mut serial_cache, false, LogitsMode::LastTokenOnly, None)
        .unwrap();

    // Speculative verify block `[7, 15(IMAGE), 8, 9]` with `image_mask = [false, true, false, false]`,
    // then partial accept `accepted = 1` out of 3 drafts (committed `[7, 15(IMAGE)]`, rejecting `[8, 9]`).
    let verify_toks = [7u32, 15, 8, 9];
    let verify_mask = [false, true, false, false];
    let _ = model
        .forward_with_image_mask(
            &verify_toks,
            Some(&verify_mask),
            &mut spec_cache,
            true,
            LogitsMode::AllTokens,
            None,
        )
        .unwrap();
    spec_cache
        .rollback_speculative(1, 3, model.engram_hasher.as_ref())
        .unwrap();

    // Serial reference executes ONLY the committed prefix `[7] -> [15]` one token at a time
    // with `image_mask = [false]` then `[true]`.
    let _ = model
        .forward_with_image_mask(
            &[7u32],
            Some(&[false]),
            &mut serial_cache,
            false,
            LogitsMode::LastTokenOnly,
            None,
        )
        .unwrap();
    let _ = model
        .forward_with_image_mask(
            &[15u32],
            Some(&[true]),
            &mut serial_cache,
            false,
            LogitsMode::LastTokenOnly,
            None,
        )
        .unwrap();

    // Engram history MUST preserve `-1` barrier at the accepted image position (index 1)!
    assert_eq!(
        spec_cache.engram_history, serial_cache.engram_history,
        "partial rollback with image_mask must preserve `-1` barrier in Engram history"
    );
    assert_eq!(
        *spec_cache.engram_history.last().unwrap(),
        -1,
        "accepted image token at tail of committed prefix must record -1 in engram_history"
    );

    // Next decode token `[10]` must produce 100% bit-identical logits between rolled-back and serial!
    let next_spec = model
        .forward_with_image_mask(&[10u32], None, &mut spec_cache, false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    let next_serial = model
        .forward_with_image_mask(&[10u32], None, &mut serial_cache, false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    let diff = max_abs_diff_arr(&next_spec.logits, &next_serial.logits);
    assert_eq!(
        diff, 0.0,
        "post-rollback decode after image-masked verify must be 100% bit-identical to serial (diff={diff})"
    );
}
