//! Comprehensive TDD parity tests for Phase 3 Task 12:
//! - `Qwen3.5/3.6/3.8` + `Qwen3-Next` (`in_proj_qkvz`/`in_proj_ba` per-key-head split,
//!   3:1 SiLU-GDN — strictly distinct from Qwen4 Sigmoid — `head_dim=256` SDPA, YaRN 1M,
//!   ModelOpt FP8/NVFP4 mixed quantization & Qwen3.8 block-FP8, GGUF `qwen35`/`qwen35moe`,
//!   nested ViT remapping, Lightning MTP + rollback, `TraceRegistry`, `Qwen35ChatAdapter`).
//! - `Gemma 4` (`gemma4`/`gemma4_unified` dense & 26B-A4B MoE 128E/8A,
//!   `num_kv_shared_layers == 0` vs `> 0` donor KV mapping, `gemma4_moe_decode` fused
//!   Metal router & combine bit-exact/high-precision parity, vision/audio helpers,
//!   stateless 4-layer `Gemma4AssistantDrafter` consuming `PostFinalNorm` with constant
//!   query position `valid_len - 1` and logical-time rotating ring rollback on rejection,
//!   `TraceRegistry`, `Gemma4ChatAdapter`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use rumlx_core::{ArchitectureId, ModelCapabilities, ModelEntry, ModelKind, TraceRegistry};
use rumlx_llm::{
    ChatGenerationRequest, ChatMessage, ChatOptions, Gemma4Cache, Gemma4ChatAdapter,
    Gemma4LayerCache, Gemma4Model, Gemma4SharedKvSlice, GenerationEvent, GenericPrefixCachePool,
    HiddenTapKind, LlmCache, LlmEffectiveParams, LlmEngine, LlmModel, LogitsMode, ModelChatAdapter,
    Qwen4Tokenizer, Qwen35ChatAdapter, Qwen35Linear, Qwen35Model, SamplingParams,
    SpeculativeCapability, StandardKvLlmCache, compute_proportional_rope_freqs,
    compute_yarn_rope_freqs, dequantize_qwen38_block_fp8, gemma4_audio_encoder_rows,
    gemma4_compact_audio_rows, split_qwen3_next_qkvz_ba, strip_gemma4_prior_assistant_markup,
};
use rumlx_mlx::kernels::GpuSamplingConfig;
use rumlx_mlx::kernels::gemma4::{
    gemma4_geglu, gemma4_logit_softcap, gemma4_moe_combine, gemma4_moe_router_topk,
};
use rumlx_mlx::{Dtype, MlxArray, MlxGpuExecutor, SafetensorsLoader, eval, ops};
use rumlx_server::WorkerServerState;
use safetensors::tensor::{Dtype as SafeDtype, TensorView};
use serde_json::json;

// ============================================================================
// Shared Synthetic Checkpoint, GGUF Writer & Reference Helpers
// ============================================================================

fn build_synthetic_tokenizer(extra_special: &[&str]) -> Qwen4Tokenizer {
    let mut vocab: Vec<(String, u32)> = Vec::new();
    let mut id = 0u32;
    let base_tokens = [
        "<pad>",
        "<eos>",
        "<bos>",
        "<unk>",
        "Hello",
        " ",
        "world",
        "!",
        "user",
        "system",
        "assistant",
        "model",
        "\n",
        "The",
        "answer",
        "is",
        "42",
        "weather",
        "sunny",
        "{",
        "}",
        ":",
        "\"",
        ",",
    ];
    for t in base_tokens {
        vocab.push((t.to_string(), id));
        id += 1;
    }
    for c in 'a'..='z' {
        vocab.push((c.to_string(), id));
        id += 1;
    }
    for c in 'A'..='Z' {
        vocab.push((c.to_string(), id));
        id += 1;
    }
    for c in '0'..='9' {
        vocab.push((c.to_string(), id));
        id += 1;
    }
    for sym in [
        ".", "?", "-", "_", "/", "<", ">", "|", "(", ")", "[", "]", "=", "\\",
    ] {
        vocab.push((sym.to_string(), id));
        id += 1;
    }
    for &sp in extra_special {
        if !vocab.iter().any(|(k, _)| k == sp) {
            vocab.push((sp.to_string(), id));
            id += 1;
        }
    }

    let mut vocab_map = serde_json::Map::new();
    for (k, v) in &vocab {
        vocab_map.insert(k.clone(), json!(v));
    }
    let added_tokens: Vec<_> = extra_special
        .iter()
        .filter_map(|&sp| {
            vocab.iter().find(|(k, _)| k == sp).map(|(_, vid)| {
                json!({
                    "id": vid,
                    "content": sp,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                })
            })
        })
        .collect();

    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": "<unk>",
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": vocab_map,
            "merges": []
        }
    });

    let dir = std::env::temp_dir().join(format!(
        "rumlx_t12_tok_{}_{}",
        std::process::id(),
        extra_special.len()
    ));
    let _ = fs::create_dir_all(&dir);
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&tok_json).unwrap(),
    )
    .unwrap();
    let tok = Qwen4Tokenizer::from_dir(&dir).expect("build synthetic tokenizer");
    let _ = fs::remove_dir_all(&dir);
    tok
}

fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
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
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

struct TensorBag {
    entries: Vec<(String, SafeDtype, Vec<usize>, Vec<u8>)>,
    raw_f32: HashMap<String, Vec<f32>>,
    seed: u64,
}

impl TensorBag {
    fn new(seed: u64) -> Self {
        Self {
            entries: Vec::new(),
            raw_f32: HashMap::new(),
            seed,
        }
    }

    fn push_f32(&mut self, name: impl Into<String>, shape: Vec<usize>, scale: f32) {
        self.seed += 1;
        let name = name.into();
        let n: usize = shape.iter().product();
        let vals = det_vec(self.seed, n, scale);
        let bytes = f32_to_le_bytes(&vals);
        self.raw_f32.insert(name.clone(), vals);
        self.entries.push((name, SafeDtype::F32, shape, bytes));
    }

    fn push_ones(&mut self, name: impl Into<String>, shape: Vec<usize>) {
        let name = name.into();
        let n: usize = shape.iter().product();
        let vals = vec![1.0f32; n];
        let bytes = f32_to_le_bytes(&vals);
        self.raw_f32.insert(name.clone(), vals);
        self.entries.push((name, SafeDtype::F32, shape, bytes));
    }

    fn push_raw(&mut self, name: impl Into<String>, dt: SafeDtype, shape: Vec<usize>, data: Vec<u8>) {
        self.entries.push((name.into(), dt, shape, data));
    }

    fn save(&self, path: &Path) {
        let mut views: Vec<(&str, TensorView<'_>)> = Vec::with_capacity(self.entries.len());
        for (name, dt, shape, data) in &self.entries {
            views.push((
                name.as_str(),
                TensorView::new(*dt, shape.clone(), data.as_slice()).unwrap(),
            ));
        }
        let bytes = safetensors::serialize(views, None).unwrap();
        fs::write(path, bytes).unwrap();
    }
}

fn max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
    let af = a.astype(Dtype::Float32).unwrap();
    let bf = b.astype(Dtype::Float32).unwrap();
    eval(&[&af, &bf]).unwrap();
    let va = af.to_vec_f32().unwrap();
    let vb = bf.to_vec_f32().unwrap();
    assert_eq!(va.len(), vb.len(), "max_abs_diff length mismatch");
    va.iter()
        .zip(vb.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn cosine_sim_and_argmax_eq(a: &MlxArray, b: &MlxArray) -> (f64, bool) {
    let af = a.astype(Dtype::Float32).unwrap();
    let bf = b.astype(Dtype::Float32).unwrap();
    eval(&[&af, &bf]).unwrap();
    let va = af.to_vec_f32().unwrap();
    let vb = bf.to_vec_f32().unwrap();
    assert_eq!(va.len(), vb.len());
    let dot: f64 = va.iter().zip(vb.iter()).map(|(&x, &y)| (x as f64) * (y as f64)).sum();
    let na: f64 = va.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    let nb: f64 = vb.iter().map(|&y| (y as f64) * (y as f64)).sum::<f64>().sqrt();
    let arg_a = va
        .iter()
        .enumerate()
        .max_by(|(_, x), (_, y)| x.total_cmp(y))
        .map(|(i, _)| i);
    let arg_b = vb
        .iter()
        .enumerate()
        .max_by(|(_, x), (_, y)| x.total_cmp(y))
        .map(|(i, _)| i);
    (dot / (na * nb).max(1e-12), arg_a == arg_b)
}

/// Independent FP32 reference for Qwen3-Next `fix_query_key_value_ordering`
/// (`3rd/mlx-audio/mlx_audio/lm/models/qwen3_next.py:215-236`).
#[allow(clippy::too_many_arguments)]
fn ref_qwen3_next_split_qkvz_ba(
    mixed_qkvz: &[f32],
    mixed_ba: &[f32],
    b_sz: usize,
    s_len: usize,
    nk: usize,
    dn: usize,
    nv: usize,
    dv: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let ratio = nv / nk;
    let group_qkvz = 2 * dn + 2 * ratio * dv;
    let group_ba = 2 * ratio;
    let key_dim = nk * dn;
    let val_dim = nv * dv;
    let conv_dim = 2 * key_dim + val_dim;

    let mut qkv_out = vec![0.0f32; b_sz * s_len * conv_dim];
    let mut z_out = vec![0.0f32; b_sz * s_len * val_dim];
    let mut a_out = vec![0.0f32; b_sz * s_len * nv];
    let mut b_out = vec![0.0f32; b_sz * s_len * nv];

    for b in 0..b_sz {
        for s in 0..s_len {
            let row = b * s_len + s;
            let qkv_base = row * conv_dim;
            let z_base = row * val_dim;
            let ab_base = row * nv;
            for kh in 0..nk {
                let src_qkvz = (row * nk + kh) * group_qkvz;
                for d in 0..dn {
                    qkv_out[qkv_base + kh * dn + d] = mixed_qkvz[src_qkvz + d];
                    qkv_out[qkv_base + key_dim + kh * dn + d] = mixed_qkvz[src_qkvz + dn + d];
                }
                let v_len = ratio * dv;
                for i in 0..v_len {
                    qkv_out[qkv_base + 2 * key_dim + kh * v_len + i] =
                        mixed_qkvz[src_qkvz + 2 * dn + i];
                    z_out[z_base + kh * v_len + i] = mixed_qkvz[src_qkvz + 2 * dn + v_len + i];
                }
                let src_ba = (row * nk + kh) * group_ba;
                for r in 0..ratio {
                    b_out[ab_base + kh * ratio + r] = mixed_ba[src_ba + r];
                    a_out[ab_base + kh * ratio + r] = mixed_ba[src_ba + ratio + r];
                }
            }
        }
    }
    (qkv_out, z_out, a_out, b_out)
}

/// Pure-CPU FP32 independent reference forward for the synthetic 4-layer Qwen3.5 dense model
/// (3 SiLU-GDN layers + 1 gated FullAttn layer with partial RoPE, matching `qwen3_5.py` verbatim).
#[allow(clippy::too_many_arguments)]
fn ref_qwen35_dense_forward_f32(
    weights: &HashMap<String, Vec<f32>>,
    tokens: &[u32],
    hidden: usize,
    inter: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    nk: usize,
    nv: usize,
    dk: usize,
    dv: usize,
    conv_k: usize,
    rope_theta: f32,
) -> Vec<f32> {
    let seq = tokens.len();
    let eps = 1e-6f32;
    let rms_norm = |x: &[f32], w: &[f32], d: usize| -> Vec<f32> {
        let rows = x.len() / d;
        let mut out = vec![0.0f32; x.len()];
        for r in 0..rows {
            let sl = &x[r * d..(r + 1) * d];
            let ms = sl.iter().map(|v| v * v).sum::<f32>() / (d as f32);
            let inv = 1.0 / (ms + eps).sqrt();
            for j in 0..d {
                out[r * d + j] = sl[j] * inv * w[j];
            }
        }
        out
    };
    let matmul_nt = |x: &[f32], w: &[f32], m: usize, k: usize, n: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += x[i * k + p] * w[j * k + p];
                }
                out[i * n + j] = acc;
            }
        }
        out
    };
    let silu = |v: f32| -> f32 { v / (1.0 + (-v).exp()) };
    let sigmoid = |v: f32| -> f32 { 1.0 / (1.0 + (-v).exp()) };

    let emb = &weights["model.embed_tokens.weight"];
    let mut h = vec![0.0f32; seq * hidden];
    for (t, &tid) in tokens.iter().enumerate() {
        let off = (tid as usize) * hidden;
        h[t * hidden..(t + 1) * hidden].copy_from_slice(&emb[off..off + hidden]);
    }

    let key_dim = nk * dk;
    let val_dim = nv * dv;
    let conv_dim = 2 * key_dim + val_dim;
    let rotary_dim = head_dim / 4; // partial_rotary_factor = 0.25

    for l in 0..4usize {
        let p = format!("model.layers.{l}");
        let h_in = rms_norm(&h, &weights[&format!("{p}.input_layernorm.weight")], hidden);
        let mixer_out = if (l + 1) % 4 != 0 {
            // SiLU-GDN
            let qkv = matmul_nt(&h_in, &weights[&format!("{p}.linear_attn.in_proj_qkv.weight")], seq, hidden, conv_dim);
            let z = matmul_nt(&h_in, &weights[&format!("{p}.linear_attn.in_proj_z.weight")], seq, hidden, val_dim);
            let a = matmul_nt(&h_in, &weights[&format!("{p}.linear_attn.in_proj_a.weight")], seq, hidden, nv);
            let b = matmul_nt(&h_in, &weights[&format!("{p}.linear_attn.in_proj_b.weight")], seq, hidden, nv);
            let conv_w = &weights[&format!("{p}.linear_attn.conv1d.weight")]; // [conv_dim, conv_k]
            let mut conv_out = vec![0.0f32; seq * conv_dim];
            for t in 0..seq {
                for c in 0..conv_dim {
                    let mut acc = 0.0f32;
                    for k_i in 0..conv_k {
                        let back = (conv_k - 1) - k_i;
                        if t >= back {
                            acc += qkv[(t - back) * conv_dim + c] * conv_w[c * conv_k + k_i];
                        }
                    }
                    conv_out[t * conv_dim + c] = silu(acc);
                }
            }
            let a_log = &weights[&format!("{p}.linear_attn.A_log")];
            let dt_bias = &weights[&format!("{p}.linear_attn.dt_bias")];
            let gnorm_w = &weights[&format!("{p}.linear_attn.norm.weight")];
            let mut state = vec![0.0f32; nv * dv * dk];
            let mut y_flat = vec![0.0f32; seq * val_dim];
            let ratio = nv / nk;
            for t in 0..seq {
                let row = &conv_out[t * conv_dim..(t + 1) * conv_dim];
                for hv in 0..nv {
                    let hk = hv / ratio;
                    let q_raw = &row[hk * dk..(hk + 1) * dk];
                    let k_raw = &row[key_dim + hk * dk..key_dim + (hk + 1) * dk];
                    let v_raw = &row[2 * key_dim + hv * dv..2 * key_dim + (hv + 1) * dv];
                    let qn = (q_raw.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
                    let kn = (k_raw.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
                    let q_scale = 1.0 / (dk as f32).sqrt();
                    let q_vec: Vec<f32> = q_raw.iter().map(|x| x / qn * q_scale).collect();
                    let k_vec: Vec<f32> = k_raw.iter().map(|x| x / kn).collect();

                    let sp = (a[t * nv + hv] + dt_bias[hv]).exp().ln_1p();
                    let decay = (-a_log[hv].exp() * sp).exp();
                    let beta = sigmoid(b[t * nv + hv]);

                    let st_off = hv * dv * dk;
                    for d_v in 0..dv {
                        let mut kv_mem = 0.0f32;
                        for d_k in 0..dk {
                            state[st_off + d_v * dk + d_k] *= decay;
                            kv_mem += state[st_off + d_v * dk + d_k] * k_vec[d_k];
                        }
                        let delta = (v_raw[d_v] - kv_mem) * beta;
                        let mut y_v = 0.0f32;
                        for d_k in 0..dk {
                            state[st_off + d_v * dk + d_k] += delta * k_vec[d_k];
                            y_v += state[st_off + d_v * dk + d_k] * q_vec[d_k];
                        }
                        y_flat[t * val_dim + hv * dv + d_v] = y_v;
                    }
                    // Independent 1-centered RMSNorm * SiLU(z)
                    let y_sl = &mut y_flat[t * val_dim + hv * dv..t * val_dim + (hv + 1) * dv];
                    let ms = y_sl.iter().map(|x| x * x).sum::<f32>() / (dv as f32);
                    let inv = 1.0 / (ms + eps).sqrt();
                    for d_v in 0..dv {
                        let zv = z[t * val_dim + hv * dv + d_v];
                        y_sl[d_v] = y_sl[d_v] * inv * gnorm_w[d_v] * silu(zv);
                    }
                }
            }
            matmul_nt(
                &y_flat,
                &weights[&format!("{p}.linear_attn.out_proj.weight")],
                seq,
                val_dim,
                hidden,
            )
        } else {
            // FullAttn with gated Q, Q/K RMSNorm, partial RoPE (non-traditional)
            let qg = matmul_nt(&h_in, &weights[&format!("{p}.self_attn.q_proj.weight")], seq, hidden, n_heads * head_dim * 2);
            let k_raw = matmul_nt(&h_in, &weights[&format!("{p}.self_attn.k_proj.weight")], seq, hidden, n_kv_heads * head_dim);
            let v_raw = matmul_nt(&h_in, &weights[&format!("{p}.self_attn.v_proj.weight")], seq, hidden, n_kv_heads * head_dim);
            let qn_w = &weights[&format!("{p}.self_attn.q_norm.weight")];
            let kn_w = &weights[&format!("{p}.self_attn.k_norm.weight")];

            let mut q = vec![0.0f32; seq * n_heads * head_dim];
            let mut gate = vec![0.0f32; seq * n_heads * head_dim];
            for t in 0..seq {
                for hd_i in 0..n_heads {
                    let src = (t * n_heads + hd_i) * (head_dim * 2);
                    let dst = (t * n_heads + hd_i) * head_dim;
                    q[dst..dst + head_dim].copy_from_slice(&qg[src..src + head_dim]);
                    gate[dst..dst + head_dim].copy_from_slice(&qg[src + head_dim..src + 2 * head_dim]);
                }
            }
            q = rms_norm(&q, qn_w, head_dim);
            let mut k = rms_norm(&k_raw, kn_w, head_dim);
            let apply_rope = |arr: &mut [f32], heads: usize| {
                let half = rotary_dim / 2;
                for t in 0..seq {
                    for hd_i in 0..heads {
                        let base = (t * heads + hd_i) * head_dim;
                        for j in 0..half {
                            let inv_f = 1.0 / rope_theta.powf((2 * j) as f32 / (rotary_dim as f32));
                            let ang = (t as f32) * inv_f;
                            let (s_v, c_v) = ang.sin_cos();
                            let x0 = arr[base + j];
                            let x1 = arr[base + j + half];
                            arr[base + j] = x0 * c_v - x1 * s_v;
                            arr[base + j + half] = x0 * s_v + x1 * c_v;
                        }
                    }
                }
            };
            apply_rope(&mut q, n_heads);
            apply_rope(&mut k, n_kv_heads);

            let scale = (head_dim as f32).powf(-0.5);
            let gqa = n_heads / n_kv_heads;
            let mut attn = vec![0.0f32; seq * n_heads * head_dim];
            for t in 0..seq {
                for hq in 0..n_heads {
                    let hkv = hq / gqa;
                    let q_sl = &q[(t * n_heads + hq) * head_dim..(t * n_heads + hq + 1) * head_dim];
                    let mut scores = vec![0.0f32; t + 1];
                    let mut max_s = f32::NEG_INFINITY;
                    for s_i in 0..=t {
                        let k_sl = &k[(s_i * n_kv_heads + hkv) * head_dim..(s_i * n_kv_heads + hkv + 1) * head_dim];
                        let sc = q_sl.iter().zip(k_sl.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                        scores[s_i] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for sc in &mut scores {
                        *sc = (*sc - max_s).exp();
                        sum_e += *sc;
                    }
                    let dst = &mut attn[(t * n_heads + hq) * head_dim..(t * n_heads + hq + 1) * head_dim];
                    for s_i in 0..=t {
                        let p_w = scores[s_i] / sum_e;
                        let v_sl = &v_raw[(s_i * n_kv_heads + hkv) * head_dim..(s_i * n_kv_heads + hkv + 1) * head_dim];
                        for d in 0..head_dim {
                            dst[d] += p_w * v_sl[d];
                        }
                    }
                }
            }
            for i in 0..attn.len() {
                attn[i] *= sigmoid(gate[i]);
            }
            matmul_nt(&attn, &weights[&format!("{p}.self_attn.o_proj.weight")], seq, n_heads * head_dim, hidden)
        };

        for i in 0..h.len() {
            h[i] += mixer_out[i];
        }
        let ff_in = rms_norm(&h, &weights[&format!("{p}.post_attention_layernorm.weight")], hidden);
        let g = matmul_nt(&ff_in, &weights[&format!("{p}.mlp.gate_proj.weight")], seq, hidden, inter);
        let u = matmul_nt(&ff_in, &weights[&format!("{p}.mlp.up_proj.weight")], seq, hidden, inter);
        let act: Vec<f32> = g.iter().zip(u.iter()).map(|(&a, &b)| silu(a) * b).collect();
        let ff = matmul_nt(&act, &weights[&format!("{p}.mlp.down_proj.weight")], seq, inter, hidden);
        for i in 0..h.len() {
            h[i] += ff[i];
        }
    }

    let normed = rms_norm(&h, &weights["model.norm.weight"], hidden);
    let lm_w = &weights["lm_head.weight"];
    let vocab = lm_w.len() / hidden;
    matmul_nt(&normed, lm_w, seq, hidden, vocab)
}

/// Writes a synthetic Qwen3.5 / Qwen3.5-MoE / Qwen3-Next safetensors checkpoint.
fn write_synthetic_qwen35_dir(
    dir: &Path,
    model_type: &str,
    num_experts: usize,
    use_qwen3_next_fused_proj: bool,
    with_mtp: bool,
    with_nested_visual: bool,
    with_yarn: bool,
) -> HashMap<String, Vec<f32>> {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir).unwrap();

    let vocab = 64usize;
    let hidden = 32usize;
    let inter = 48usize;
    let moe_inter = 24usize;
    let shared_inter = 24usize;
    let num_layers = 4usize; // 3 SiLU-GDN + 1 FullAttn (3:1 hybrid)
    let n_heads = 2usize;
    let n_kv_heads = 1usize;
    let head_dim = 16usize;
    let nk = 2usize;
    let nv = 4usize;
    let dk = 8usize;
    let dv = 8usize;
    let conv_k = 4usize;
    let key_dim = nk * dk;
    let val_dim = nv * dv;
    let conv_dim = 2 * key_dim + val_dim;

    let rope_params = if with_yarn {
        json!({
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 262144,
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 0.0
        })
    } else {
        json!({
            "type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25
        })
    };

    let text_cfg = json!({
        "model_type": model_type,
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": if with_yarn { 1048576 } else { 262144 },
        "full_attention_interval": 4,
        "linear_num_key_heads": nk,
        "linear_num_value_heads": nv,
        "linear_key_head_dim": dk,
        "linear_value_head_dim": dv,
        "linear_conv_kernel_dim": conv_k,
        "num_experts": num_experts,
        "num_experts_per_tok": if num_experts > 0 { 2 } else { 0 },
        "decoder_sparse_step": 1,
        "moe_intermediate_size": moe_inter,
        "shared_expert_intermediate_size": if num_experts > 0 { shared_inter } else { 0 },
        "norm_topk_prob": true,
        "tie_word_embeddings": false,
        "rope_parameters": rope_params,
        "mtp_num_hidden_layers": if with_mtp { 1 } else { 0 },
        "eos_token_id": [1, 20]
    });

    let mut root_cfg = json!({
        "model_type": model_type,
        "text_config": text_cfg,
        "eos_token_id": [1, 20]
    });
    if with_nested_visual {
        root_cfg["vision_config"] = json!({
            "model_type": "qwen3_5_vision",
            "hidden_size": 16,
            "out_hidden_size": hidden,
            "depth": 1,
            "num_heads": 2,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3
        });
    }
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&root_cfg).unwrap(),
    )
    .unwrap();

    let mut bag = TensorBag::new(100);
    bag.push_f32("model.embed_tokens.weight", vec![vocab, hidden], 0.15);
    bag.push_ones("model.norm.weight", vec![hidden]);
    bag.push_f32("lm_head.weight", vec![vocab, hidden], 0.12);

    for l in 0..num_layers {
        let p = format!("model.layers.{l}");
        bag.push_ones(format!("{p}.input_layernorm.weight"), vec![hidden]);
        bag.push_ones(format!("{p}.post_attention_layernorm.weight"), vec![hidden]);

        if (l + 1) % 4 != 0 {
            if use_qwen3_next_fused_proj {
                bag.push_f32(
                    format!("{p}.linear_attn.in_proj_qkvz.weight"),
                    vec![2 * key_dim + 2 * val_dim, hidden],
                    0.12,
                );
                bag.push_f32(
                    format!("{p}.linear_attn.in_proj_ba.weight"),
                    vec![2 * nv, hidden],
                    0.12,
                );
            } else {
                bag.push_f32(
                    format!("{p}.linear_attn.in_proj_qkv.weight"),
                    vec![conv_dim, hidden],
                    0.12,
                );
                bag.push_f32(
                    format!("{p}.linear_attn.in_proj_z.weight"),
                    vec![val_dim, hidden],
                    0.12,
                );
                bag.push_f32(
                    format!("{p}.linear_attn.in_proj_a.weight"),
                    vec![nv, hidden],
                    0.12,
                );
                bag.push_f32(
                    format!("{p}.linear_attn.in_proj_b.weight"),
                    vec![nv, hidden],
                    0.12,
                );
            }
            bag.push_f32(
                format!("{p}.linear_attn.conv1d.weight"),
                vec![conv_dim, conv_k, 1],
                0.2,
            );
            bag.push_f32(format!("{p}.linear_attn.A_log"), vec![nv], 0.2);
            bag.push_f32(format!("{p}.linear_attn.dt_bias"), vec![nv], 0.2);
            bag.push_ones(format!("{p}.linear_attn.norm.weight"), vec![dv]);
            bag.push_f32(
                format!("{p}.linear_attn.out_proj.weight"),
                vec![hidden, val_dim],
                0.12,
            );
        } else {
            bag.push_f32(
                format!("{p}.self_attn.q_proj.weight"),
                vec![n_heads * head_dim * 2, hidden],
                0.12,
            );
            bag.push_f32(
                format!("{p}.self_attn.k_proj.weight"),
                vec![n_kv_heads * head_dim, hidden],
                0.12,
            );
            bag.push_f32(
                format!("{p}.self_attn.v_proj.weight"),
                vec![n_kv_heads * head_dim, hidden],
                0.12,
            );
            bag.push_f32(
                format!("{p}.self_attn.o_proj.weight"),
                vec![hidden, n_heads * head_dim],
                0.12,
            );
            bag.push_ones(format!("{p}.self_attn.q_norm.weight"), vec![head_dim]);
            bag.push_ones(format!("{p}.self_attn.k_norm.weight"), vec![head_dim]);
        }

        if num_experts > 0 {
            bag.push_f32(format!("{p}.mlp.gate.weight"), vec![num_experts, hidden], 0.15);
            bag.push_f32(
                format!("{p}.mlp.switch_mlp.gate_proj.weight"),
                vec![num_experts, moe_inter, hidden],
                0.12,
            );
            bag.push_f32(
                format!("{p}.mlp.switch_mlp.up_proj.weight"),
                vec![num_experts, moe_inter, hidden],
                0.12,
            );
            bag.push_f32(
                format!("{p}.mlp.switch_mlp.down_proj.weight"),
                vec![num_experts, hidden, moe_inter],
                0.12,
            );
            bag.push_f32(
                format!("{p}.mlp.shared_expert.gate_proj.weight"),
                vec![shared_inter, hidden],
                0.12,
            );
            bag.push_f32(
                format!("{p}.mlp.shared_expert.up_proj.weight"),
                vec![shared_inter, hidden],
                0.12,
            );
            bag.push_f32(
                format!("{p}.mlp.shared_expert.down_proj.weight"),
                vec![hidden, shared_inter],
                0.12,
            );
            bag.push_f32(
                format!("{p}.mlp.shared_expert_gate.weight"),
                vec![1, hidden],
                0.15,
            );
        } else {
            bag.push_f32(format!("{p}.mlp.gate_proj.weight"), vec![inter, hidden], 0.12);
            bag.push_f32(format!("{p}.mlp.up_proj.weight"), vec![inter, hidden], 0.12);
            bag.push_f32(format!("{p}.mlp.down_proj.weight"), vec![hidden, inter], 0.12);
        }
    }

    if with_mtp {
        bag.push_ones("mtp.pre_fc_norm_hidden.weight", vec![hidden]);
        bag.push_ones("mtp.pre_fc_norm_embedding.weight", vec![hidden]);
        bag.push_f32("mtp.fc.weight", vec![hidden, hidden * 2], 0.1);
        bag.push_ones("mtp.norm.weight", vec![hidden]);
        let mp = "mtp.layers.0";
        bag.push_ones(format!("{mp}.input_layernorm.weight"), vec![hidden]);
        bag.push_ones(format!("{mp}.post_attention_layernorm.weight"), vec![hidden]);
        bag.push_f32(
            format!("{mp}.self_attn.q_proj.weight"),
            vec![n_heads * head_dim * 2, hidden],
            0.12,
        );
        bag.push_f32(
            format!("{mp}.self_attn.k_proj.weight"),
            vec![n_kv_heads * head_dim, hidden],
            0.12,
        );
        bag.push_f32(
            format!("{mp}.self_attn.v_proj.weight"),
            vec![n_kv_heads * head_dim, hidden],
            0.12,
        );
        bag.push_f32(
            format!("{mp}.self_attn.o_proj.weight"),
            vec![hidden, n_heads * head_dim],
            0.12,
        );
        bag.push_ones(format!("{mp}.self_attn.q_norm.weight"), vec![head_dim]);
        bag.push_ones(format!("{mp}.self_attn.k_norm.weight"), vec![head_dim]);
        if num_experts > 0 {
            bag.push_f32(format!("{mp}.mlp.gate.weight"), vec![num_experts, hidden], 0.15);
            bag.push_f32(
                format!("{mp}.mlp.switch_mlp.gate_proj.weight"),
                vec![num_experts, moe_inter, hidden],
                0.12,
            );
            bag.push_f32(
                format!("{mp}.mlp.switch_mlp.up_proj.weight"),
                vec![num_experts, moe_inter, hidden],
                0.12,
            );
            bag.push_f32(
                format!("{mp}.mlp.switch_mlp.down_proj.weight"),
                vec![num_experts, hidden, moe_inter],
                0.12,
            );
            bag.push_f32(
                format!("{mp}.mlp.shared_expert.gate_proj.weight"),
                vec![shared_inter, hidden],
                0.12,
            );
            bag.push_f32(
                format!("{mp}.mlp.shared_expert.up_proj.weight"),
                vec![shared_inter, hidden],
                0.12,
            );
            bag.push_f32(
                format!("{mp}.mlp.shared_expert.down_proj.weight"),
                vec![hidden, shared_inter],
                0.12,
            );
            bag.push_f32(
                format!("{mp}.mlp.shared_expert_gate.weight"),
                vec![1, hidden],
                0.15,
            );
        } else {
            bag.push_f32(format!("{mp}.mlp.gate_proj.weight"), vec![inter, hidden], 0.12);
            bag.push_f32(format!("{mp}.mlp.up_proj.weight"), vec![inter, hidden], 0.12);
            bag.push_f32(format!("{mp}.mlp.down_proj.weight"), vec![hidden, inter], 0.12);
        }
    }

    if with_nested_visual {
        // Qwen3.6 nested visual layout (`model.language_model.visual.*`)
        bag.push_f32(
            "model.language_model.visual.patch_embed.proj.weight",
            vec![16, 3, 2, 2, 2],
            0.1,
        );
        bag.push_f32(
            "model.language_model.visual.merger.linear_fc2.weight",
            vec![hidden, 16],
            0.1,
        );
    }

    bag.save(&dir.join("model.safetensors"));
    bag.raw_f32
}

/// Minimal GGUF v3 writer for synthetic `qwen35` / `qwen35moe` F32 round-trip verification.
fn write_synthetic_qwen35_gguf(path: &Path, is_moe: bool) {
    const GGUF_MAGIC: u32 = 0x4655_4747;
    const GGUF_VERSION: u32 = 3;
    const GGUF_TYPE_UINT32: u32 = 4;
    const GGUF_TYPE_FLOAT32: u32 = 6;
    const GGUF_TYPE_STRING: u32 = 8;
    const GGML_TYPE_F32: u32 = 0;

    let arch = if is_moe { "qwen35moe" } else { "qwen35" };
    let vocab = 32usize;
    let hidden = 32usize;
    let inter = 48usize;
    let moe_inter = 16usize;
    let num_layers = 4usize;
    let n_heads = 2usize;
    let n_kv_heads = 1usize;
    let head_dim = 16usize;
    let nk = 2usize;
    let nv = 4usize;
    let dk = 8usize;
    let dv = 8usize;
    let conv_k = 4usize;
    let key_dim = nk * dk;
    let val_dim = nv * dv;
    let conv_dim = 2 * key_dim + val_dim;
    let num_experts = 4usize;

    enum MetaVal {
        Str(String),
        U32(u32),
        F32(f32),
    }
    let mut kv: Vec<(String, MetaVal)> = vec![
        ("general.architecture".into(), MetaVal::Str(arch.into())),
        (format!("{arch}.embedding_length"), MetaVal::U32(hidden as u32)),
        (format!("{arch}.block_count"), MetaVal::U32(num_layers as u32)),
        (format!("{arch}.feed_forward_length"), MetaVal::U32(inter as u32)),
        (format!("{arch}.attention.head_count"), MetaVal::U32(n_heads as u32)),
        (format!("{arch}.attention.head_count_kv"), MetaVal::U32(n_kv_heads as u32)),
        (format!("{arch}.attention.key_length"), MetaVal::U32(head_dim as u32)),
        (format!("{arch}.attention.layer_norm_rms_epsilon"), MetaVal::F32(1e-6)),
        (format!("{arch}.context_length"), MetaVal::U32(262144)),
        (format!("{arch}.full_attention_interval"), MetaVal::U32(4)),
        (format!("{arch}.rope.freq_base"), MetaVal::F32(10_000_000.0)),
        (format!("{arch}.rope.dimension_count"), MetaVal::U32(4)),
        (format!("{arch}.ssm.conv_kernel"), MetaVal::U32(conv_k as u32)),
        (format!("{arch}.ssm.group_count"), MetaVal::U32(nk as u32)),
        (format!("{arch}.ssm.state_size"), MetaVal::U32(dk as u32)),
        (format!("{arch}.ssm.time_step_rank"), MetaVal::U32(nv as u32)),
        (format!("{arch}.ssm.inner_size"), MetaVal::U32(val_dim as u32)),
        ("tokenizer.ggml.eos_token_id".into(), MetaVal::U32(1)),
    ];
    if is_moe {
        kv.push((format!("{arch}.expert_count"), MetaVal::U32(num_experts as u32)));
        kv.push((format!("{arch}.expert_used_count"), MetaVal::U32(2)));
        kv.push((format!("{arch}.expert_feed_forward_length"), MetaVal::U32(moe_inter as u32)));
        kv.push((format!("{arch}.expert_shared_feed_forward_length"), MetaVal::U32(moe_inter as u32)));
    }

    // GGUF tensor dims are stored innermost-first (ne[0] = cols, ne[1] = rows, ne[2] = experts).
    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let mut seed = 900u64;
    let mut add_t = |name: String, gguf_dims: Vec<u64>, scale: f32, constant: Option<f32>| {
        seed += 1;
        let n: usize = gguf_dims.iter().map(|&d| d as usize).product();
        let vals = if let Some(c) = constant {
            vec![c; n]
        } else {
            det_vec(seed, n, scale)
        };
        tensors.push((name, gguf_dims, vals));
    };

    add_t("token_embd.weight".into(), vec![hidden as u64, vocab as u64], 0.15, None);
    add_t("output_norm.weight".into(), vec![hidden as u64], 1.0, Some(1.0));
    add_t("output.weight".into(), vec![hidden as u64, vocab as u64], 0.12, None);

    for l in 0..num_layers {
        let p = format!("blk.{l}");
        add_t(format!("{p}.attn_norm.weight"), vec![hidden as u64], 1.0, Some(1.0));
        add_t(format!("{p}.post_attention_norm.weight"), vec![hidden as u64], 1.0, Some(1.0));
        if (l + 1) % 4 != 0 {
            add_t(format!("{p}.attn_qkv.weight"), vec![hidden as u64, conv_dim as u64], 0.1, None);
            add_t(format!("{p}.attn_gate.weight"), vec![hidden as u64, val_dim as u64], 0.1, None);
            add_t(format!("{p}.ssm_alpha.weight"), vec![hidden as u64, nv as u64], 0.1, None);
            add_t(format!("{p}.ssm_beta.weight"), vec![hidden as u64, nv as u64], 0.1, None);
            add_t(format!("{p}.ssm_conv1d.weight"), vec![conv_k as u64, conv_dim as u64], 0.2, None);
            // `ssm_a` stores precomputed `-exp(A_log)` (negative values).
            add_t(format!("{p}.ssm_a"), vec![nv as u64], 0.0, Some(-0.5));
            add_t(format!("{p}.ssm_dt.bias"), vec![nv as u64], 0.1, None);
            add_t(format!("{p}.ssm_norm.weight"), vec![dv as u64], 1.0, Some(1.0));
            add_t(format!("{p}.ssm_out.weight"), vec![val_dim as u64, hidden as u64], 0.1, None);
        } else {
            add_t(format!("{p}.attn_q.weight"), vec![hidden as u64, (n_heads * head_dim * 2) as u64], 0.1, None);
            add_t(format!("{p}.attn_k.weight"), vec![hidden as u64, (n_kv_heads * head_dim) as u64], 0.1, None);
            add_t(format!("{p}.attn_v.weight"), vec![hidden as u64, (n_kv_heads * head_dim) as u64], 0.1, None);
            add_t(format!("{p}.attn_q_norm.weight"), vec![head_dim as u64], 1.0, Some(1.0));
            add_t(format!("{p}.attn_k_norm.weight"), vec![head_dim as u64], 1.0, Some(1.0));
            add_t(format!("{p}.attn_output.weight"), vec![(n_heads * head_dim) as u64, hidden as u64], 0.1, None);
        }
        if is_moe {
            add_t(format!("{p}.ffn_gate_inp.weight"), vec![hidden as u64, num_experts as u64], 0.1, None);
            add_t(format!("{p}.ffn_gate_exps.weight"), vec![hidden as u64, moe_inter as u64, num_experts as u64], 0.1, None);
            add_t(format!("{p}.ffn_up_exps.weight"), vec![hidden as u64, moe_inter as u64, num_experts as u64], 0.1, None);
            add_t(format!("{p}.ffn_down_exps.weight"), vec![moe_inter as u64, hidden as u64, num_experts as u64], 0.1, None);
            add_t(format!("{p}.ffn_gate_shexp.weight"), vec![hidden as u64, moe_inter as u64], 0.1, None);
            add_t(format!("{p}.ffn_up_shexp.weight"), vec![hidden as u64, moe_inter as u64], 0.1, None);
            add_t(format!("{p}.ffn_down_shexp.weight"), vec![moe_inter as u64, hidden as u64], 0.1, None);
            add_t(format!("{p}.ffn_gate_inp_shexp.weight"), vec![hidden as u64], 0.1, None);
        } else {
            add_t(format!("{p}.ffn_gate.weight"), vec![hidden as u64, inter as u64], 0.1, None);
            add_t(format!("{p}.ffn_up.weight"), vec![hidden as u64, inter as u64], 0.1, None);
            add_t(format!("{p}.ffn_down.weight"), vec![inter as u64, hidden as u64], 0.1, None);
        }
    }

    let mut buf = Vec::new();
    let write_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(kv.len() as u64).to_le_bytes());

    for (k, v) in &kv {
        write_str(&mut buf, k);
        match v {
            MetaVal::Str(s) => {
                buf.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
                write_str(&mut buf, s);
            }
            MetaVal::U32(u) => {
                buf.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
                buf.extend_from_slice(&u.to_le_bytes());
            }
            MetaVal::F32(f) => {
                buf.extend_from_slice(&GGUF_TYPE_FLOAT32.to_le_bytes());
                buf.extend_from_slice(&f.to_le_bytes());
            }
        }
    }

    let mut cur_offset = 0u64;
    let align = 32u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for (name, dims, vals) in &tensors {
        write_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
        buf.extend_from_slice(&cur_offset.to_le_bytes());
        offsets.push(cur_offset);
        let nbytes = (vals.len() * 4) as u64;
        cur_offset = (cur_offset + nbytes).div_ceil(align) * align;
    }

    let pad = (buf.len() as u64).div_ceil(align) * align - (buf.len() as u64);
    buf.resize(buf.len() + pad as usize, 0);
    let data_base = buf.len();
    buf.resize(data_base + cur_offset as usize, 0);
    for ((_, _, vals), &off) in tensors.iter().zip(offsets.iter()) {
        let start = data_base + off as usize;
        let bytes = f32_to_le_bytes(vals);
        buf[start..start + bytes.len()].copy_from_slice(&bytes);
    }
    fs::write(path, buf).unwrap();
}

/// Writes a synthetic Gemma 4 checkpoint (dense E2B/E4B with `num_kv_shared_layers > 0`,
/// or MoE 26B-A4B with `num_kv_shared_layers == 0`), plus optional 4-layer stateless
/// `gemma4_assistant` head merged under `language_model.mtp.*`.
fn write_synthetic_gemma4_dir(
    dir: &Path,
    model_type: &str,
    enable_moe: bool,
    num_kv_shared_layers: usize,
    sliding_window: usize,
    with_assistant: bool,
) {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir).unwrap();

    let vocab = 64usize;
    let hidden = 32usize;
    let inter = 48usize;
    let num_layers = 4usize; // [sliding, full, sliding, full]
    let n_heads = 2usize;
    let n_kv_heads = 2usize;
    let n_global_kv_heads = 1usize;
    let head_dim = 16usize;
    let global_head_dim = 32usize;
    let num_experts = if enable_moe { 16usize } else { 0 };
    let top_k = if enable_moe { 4usize } else { 0 };
    let moe_inter = 16usize;
    let pli_dim = if num_kv_shared_layers > 0 { 8usize } else { 0usize };
    let use_k_eq_v = num_kv_shared_layers == 0;
    let use_double_wide = num_kv_shared_layers > 0;
    let layer_types = vec![
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
    ];

    let mut text_cfg = json!({
        "model_type": "gemma4_text",
        "vocab_size": vocab,
        "vocab_size_per_layer_input": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "num_global_key_value_heads": n_global_kv_heads,
        "head_dim": head_dim,
        "global_head_dim": global_head_dim,
        "num_kv_shared_layers": num_kv_shared_layers,
        "hidden_size_per_layer_input": pli_dim,
        "sliding_window": sliding_window,
        "sliding_window_pattern": 2,
        "layer_types": layer_types,
        "attention_k_eq_v": use_k_eq_v,
        "use_double_wide_mlp": use_double_wide,
        "enable_moe_block": enable_moe,
        "num_experts": if enable_moe { json!(num_experts) } else { json!(null) },
        "top_k_experts": if enable_moe { json!(top_k) } else { json!(null) },
        "moe_intermediate_size": if enable_moe { json!(moe_inter) } else { json!(null) },
        "rms_norm_eps": 1e-6,
        "final_logit_softcapping": 30.0,
        "tie_word_embeddings": true,
        "max_position_embeddings": 131072,
        "eos_token_id": [1, 106],
        "rope_parameters": {
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
                "rope_type": "proportional"
            },
            "sliding_attention": {
                "partial_rotary_factor": 1.0,
                "rope_theta": 10000.0,
                "rope_type": "default"
            }
        }
    });

    let asst_hidden = 16usize;
    let asst_inter = 24usize;
    let asst_layers = 4usize;
    let asst_layer_types = vec![
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ];
    if with_assistant {
        let asst_cfg = json!({
            "model_type": if model_type == "gemma4_unified" { "gemma4_unified_assistant" } else { "gemma4_assistant" },
            "backbone_hidden_size": hidden,
            "tie_word_embeddings": true,
            "use_ordered_embeddings": false,
            "block_size": 4,
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": asst_hidden,
                "num_hidden_layers": asst_layers,
                "intermediate_size": asst_inter,
                "num_attention_heads": n_heads,
                "head_dim": head_dim,
                "global_head_dim": global_head_dim,
                "num_key_value_heads": n_kv_heads,
                "num_global_key_value_heads": n_global_kv_heads,
                "num_kv_shared_layers": asst_layers,
                "vocab_size": vocab,
                "sliding_window": sliding_window,
                "sliding_window_pattern": 4,
                "layer_types": asst_layer_types,
                "attention_k_eq_v": use_k_eq_v,
                "hidden_size_per_layer_input": 0,
                "use_double_wide_mlp": false,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "full_attention": {
                        "partial_rotary_factor": 0.25,
                        "rope_theta": 1000000.0,
                        "rope_type": "proportional"
                    },
                    "sliding_attention": {
                        "partial_rotary_factor": 1.0,
                        "rope_theta": 10000.0,
                        "rope_type": "default"
                    }
                }
            }
        });
        text_cfg["mtp_assistant_config"] = asst_cfg;
        text_cfg["mtp_num_hidden_layers"] = json!(asst_layers);
    }

    let root_cfg = json!({
        "model_type": model_type,
        "text_config": text_cfg,
        "eos_token_id": [1, 106]
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&root_cfg).unwrap(),
    )
    .unwrap();

    let mut bag = TensorBag::new(500);
    bag.push_f32("language_model.model.embed_tokens.weight", vec![vocab, hidden], 0.1);
    bag.push_ones("language_model.model.norm.weight", vec![hidden]);

    if pli_dim > 0 {
        bag.push_f32(
            "language_model.model.embed_tokens_per_layer.weight",
            vec![vocab, num_layers * pli_dim],
            0.08,
        );
        bag.push_f32(
            "language_model.model.per_layer_model_projection.weight",
            vec![num_layers * pli_dim, hidden],
            0.08,
        );
        bag.push_ones(
            "language_model.model.per_layer_projection_norm.weight",
            vec![pli_dim],
        );
    }

    let first_kv_shared = num_layers - num_kv_shared_layers;
    for (l, &lt) in layer_types.iter().enumerate().take(num_layers) {
        let p = format!("language_model.model.layers.{l}");
        let is_sliding = lt == "sliding_attention";
        let hd = if is_sliding { head_dim } else { global_head_dim };
        let kvh = if !is_sliding && use_k_eq_v {
            n_global_kv_heads
        } else {
            n_kv_heads
        };
        let has_kv = l < first_kv_shared;
        let eff_inter = if use_double_wide && l >= first_kv_shared && first_kv_shared > 0 {
            inter * 2
        } else {
            inter
        };

        bag.push_ones(format!("{p}.input_layernorm.weight"), vec![hidden]);
        bag.push_ones(format!("{p}.post_attention_layernorm.weight"), vec![hidden]);
        bag.push_ones(format!("{p}.pre_feedforward_layernorm.weight"), vec![hidden]);
        bag.push_ones(format!("{p}.post_feedforward_layernorm.weight"), vec![hidden]);
        bag.push_ones(format!("{p}.layer_scalar"), vec![1]);

        bag.push_f32(format!("{p}.self_attn.q_proj.weight"), vec![n_heads * hd, hidden], 0.1);
        bag.push_ones(format!("{p}.self_attn.q_norm.weight"), vec![hd]);
        if has_kv {
            bag.push_f32(format!("{p}.self_attn.k_proj.weight"), vec![kvh * hd, hidden], 0.1);
            bag.push_ones(format!("{p}.self_attn.k_norm.weight"), vec![hd]);
            if !(use_k_eq_v && !is_sliding) {
                bag.push_f32(format!("{p}.self_attn.v_proj.weight"), vec![kvh * hd, hidden], 0.1);
            }
        }
        bag.push_f32(format!("{p}.self_attn.o_proj.weight"), vec![hidden, n_heads * hd], 0.1);

        bag.push_f32(format!("{p}.mlp.gate_proj.weight"), vec![eff_inter, hidden], 0.1);
        bag.push_f32(format!("{p}.mlp.up_proj.weight"), vec![eff_inter, hidden], 0.1);
        bag.push_f32(format!("{p}.mlp.down_proj.weight"), vec![hidden, eff_inter], 0.1);

        if enable_moe {
            bag.push_ones(format!("{p}.post_feedforward_layernorm_1.weight"), vec![hidden]);
            bag.push_ones(format!("{p}.pre_feedforward_layernorm_2.weight"), vec![hidden]);
            bag.push_ones(format!("{p}.post_feedforward_layernorm_2.weight"), vec![hidden]);
            bag.push_f32(format!("{p}.router.proj.weight"), vec![num_experts, hidden], 0.15);
            bag.push_ones(format!("{p}.router.scale"), vec![hidden]);
            bag.push_f32(format!("{p}.router.per_expert_scale"), vec![num_experts], 0.5);
            bag.push_f32(
                format!("{p}.experts.switch_glu.gate_proj.weight"),
                vec![num_experts, moe_inter, hidden],
                0.1,
            );
            bag.push_f32(
                format!("{p}.experts.switch_glu.up_proj.weight"),
                vec![num_experts, moe_inter, hidden],
                0.1,
            );
            bag.push_f32(
                format!("{p}.experts.switch_glu.down_proj.weight"),
                vec![num_experts, hidden, moe_inter],
                0.1,
            );
        }

        if pli_dim > 0 {
            bag.push_f32(format!("{p}.per_layer_input_gate.weight"), vec![pli_dim, hidden], 0.1);
            bag.push_f32(format!("{p}.per_layer_projection.weight"), vec![hidden, pli_dim], 0.1);
            bag.push_ones(format!("{p}.post_per_layer_input_norm.weight"), vec![hidden]);
        }
    }

    if with_assistant {
        let mp = "language_model.mtp";
        bag.push_f32(format!("{mp}.pre_projection.weight"), vec![asst_hidden, hidden * 2], 0.1);
        bag.push_f32(format!("{mp}.post_projection.weight"), vec![hidden, asst_hidden], 0.1);
        bag.push_ones(format!("{mp}.model.norm.weight"), vec![asst_hidden]);
        for (l, &lt) in asst_layer_types.iter().enumerate().take(asst_layers) {
            let lp = format!("{mp}.model.layers.{l}");
            let is_sliding = lt == "sliding_attention";
            let hd = if is_sliding { head_dim } else { global_head_dim };
            bag.push_ones(format!("{lp}.input_layernorm.weight"), vec![asst_hidden]);
            bag.push_ones(format!("{lp}.post_attention_layernorm.weight"), vec![asst_hidden]);
            bag.push_ones(format!("{lp}.pre_feedforward_layernorm.weight"), vec![asst_hidden]);
            bag.push_ones(format!("{lp}.post_feedforward_layernorm.weight"), vec![asst_hidden]);
            bag.push_ones(format!("{lp}.layer_scalar"), vec![1]);
            bag.push_f32(
                format!("{lp}.self_attn.q_proj.weight"),
                vec![n_heads * hd, asst_hidden],
                0.1,
            );
            bag.push_ones(format!("{lp}.self_attn.q_norm.weight"), vec![hd]);
            bag.push_f32(
                format!("{lp}.self_attn.o_proj.weight"),
                vec![asst_hidden, n_heads * hd],
                0.1,
            );
            bag.push_f32(format!("{lp}.mlp.gate_proj.weight"), vec![asst_inter, asst_hidden], 0.1);
            bag.push_f32(format!("{lp}.mlp.up_proj.weight"), vec![asst_inter, asst_hidden], 0.1);
            bag.push_f32(format!("{lp}.mlp.down_proj.weight"), vec![asst_hidden, asst_inter], 0.1);
        }
    }

    bag.save(&dir.join("model.safetensors"));
}

// ============================================================================
// Test 1: Qwen3.5 Dense, Qwen3.5 MoE, Qwen3-Next (in_proj_qkvz + in_proj_ba),
//         YaRN 1M, ModelOpt FP8/NVFP4, GGUF qwen35/qwen35moe, Nested ViT,
//         Qwen35ChatAdapter, Lightning MTP + Rollback
// ============================================================================

#[test]
fn test_qwen35_dense_moe_and_qwen3_next_qkvz_ba_split_parity() {
    // 1. Exact per-key-head split parity for Qwen3-Next `in_proj_qkvz` & `in_proj_ba`
    let (b_sz, s_len, nk, dn, nv, dv) = (1usize, 3usize, 2usize, 8usize, 6usize, 8usize);
    let qkvz_dim = 2 * nk * dn + 2 * nv * dv;
    let ba_dim = 2 * nv;
    let mixed_qkvz_vec = det_vec(11, b_sz * s_len * qkvz_dim, 1.0);
    let mixed_ba_vec = det_vec(22, b_sz * s_len * ba_dim, 1.0);
    let mixed_qkvz = MlxArray::from_slice_f32(
        &mixed_qkvz_vec,
        &[b_sz as i32, s_len as i32, qkvz_dim as i32],
    )
    .unwrap();
    let mixed_ba = MlxArray::from_slice_f32(
        &mixed_ba_vec,
        &[b_sz as i32, s_len as i32, ba_dim as i32],
    )
    .unwrap();

    let (qkv, z, a, b) = split_qwen3_next_qkvz_ba(
        &mixed_qkvz,
        &mixed_ba,
        nk as i32,
        dn as i32,
        nv as i32,
        dv as i32,
    )
    .expect("qwen3_next split");
    let (ref_qkv, ref_z, ref_a, ref_b) =
        ref_qwen3_next_split_qkvz_ba(&mixed_qkvz_vec, &mixed_ba_vec, b_sz, s_len, nk, dn, nv, dv);
    let conv_dim = (2 * nk * dn + nv * dv) as i32;
    let val_dim = (nv * dv) as i32;
    assert!(
        max_abs_diff(&qkv, &MlxArray::from_slice_f32(&ref_qkv, &[1, 3, conv_dim]).unwrap()) < 1e-6
    );
    assert!(
        max_abs_diff(&z, &MlxArray::from_slice_f32(&ref_z, &[1, 3, val_dim]).unwrap()) < 1e-6
    );
    assert!(
        max_abs_diff(&a, &MlxArray::from_slice_f32(&ref_a, &[1, 3, nv as i32]).unwrap()) < 1e-6
    );
    assert!(
        max_abs_diff(&b, &MlxArray::from_slice_f32(&ref_b, &[1, 3, nv as i32]).unwrap()) < 1e-6
    );

    // 2. YaRN 1M RoPE frequencies & mscale formula parity
    let (yarn_freqs, mscale) =
        compute_yarn_rope_freqs(64, 10_000_000.0, 4.0, 262_144, 32.0, 1.0, 1.0, 0.0);
    assert_eq!(yarn_freqs.len(), 32);
    let expected_mscale = 0.1 * 4.0f32.ln() + 1.0;
    assert!((mscale - expected_mscale).abs() < 1e-5);
    assert!(yarn_freqs.iter().all(|v| v.is_finite() && *v > 0.0));

    // 3. Synthetic `qwen3_5` dense (independent FP32 reference parity < 1e-2 + nested ViT + Lightning MTP)
    let tmp_root = std::env::temp_dir().join(format!("rumlx_t12_qwen35_{}", std::process::id()));
    let dense_dir = tmp_root.join("dense");
    let dense_raw = write_synthetic_qwen35_dir(&dense_dir, "qwen3_5", 0, false, true, true, false);

    let dense_model = Qwen35Model::load_from_path("qwen35-dense-syn", &dense_dir, false, true, false)
        .expect("load synthetic qwen3_5 dense");
    assert_eq!(dense_model.info().arch, ArchitectureId::Qwen35);
    assert!(dense_model.vision.is_some(), "Qwen3.6 nested visual weights must be detected");
    assert!(
        !dense_model.has_vision(),
        "Qwen3.5 must honestly report has_vision()==false until raw-byte preprocessing is wired"
    );
    assert_eq!(dense_model.speculative_capability(), SpeculativeCapability::Mtp);
    assert!(dense_model.supported_hidden_taps().contains(&HiddenTapKind::PreFinalNorm));

    // Independent pure-CPU FP32 reference forward (explicitly uses SiLU-GDN, NOT Qwen4 Sigmoid!)
    let prompt = [4u32, 6, 8, 10];
    let ref_logits_vec = ref_qwen35_dense_forward_f32(
        &dense_raw,
        &prompt,
        32,
        48,
        2,
        1,
        16,
        2,
        4,
        8,
        8,
        4,
        10_000_000.0,
    );
    let ref_logits = MlxArray::from_slice_f32(&ref_logits_vec, &[1, 4, 64]).unwrap();

    let mut ref_cache = dense_model.make_llm_cache(&LlmEffectiveParams::default());
    let mut spec_cache = dense_model.make_llm_cache(&LlmEffectiveParams::default());
    let prefill_ref = dense_model
        .forward_tokens_mode(&prompt, ref_cache.as_mut(), false, LogitsMode::AllTokens, None)
        .unwrap();
    let dense_ref_diff = max_abs_diff(&prefill_ref.logits, &ref_logits);
    println!("[qwen35] dense SiLU-GDN vs independent CPU FP32 ref max_abs_diff = {dense_ref_diff:.6e}");
    assert!(
        dense_ref_diff < 1e-2,
        "Qwen3.5 dense forward vs independent SiLU-GDN FP32 reference diff={dense_ref_diff}"
    );

    let prefill_spec = dense_model
        .forward_tokens_mode(&prompt, spec_cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();

    // Exercise full LlmModel generic MTP draft proposal (`make_speculative_state` + `observe_speculative_taps` + `propose_speculative_drafts`)
    let mut mtp_state = dense_model
        .make_speculative_state(&LlmEffectiveParams {
            mtp_enabled: true,
            ..LlmEffectiveParams::default()
        })
        .expect("qwen35 mtp state");
    dense_model
        .observe_speculative_taps(&prefill_spec.hidden_taps, &prompt, prompt.len(), mtp_state.as_mut())
        .unwrap();
    let draft_out = dense_model
        .propose_speculative_drafts(11, 3, None, &GpuSamplingConfig::default(), &[], mtp_state.as_mut())
        .expect("propose qwen35 mtp drafts");
    assert_eq!(draft_out.tokens.len(), 3);

    // Reference: step anchor=11, then accepted draft=12, then next token=15
    let _ = dense_model
        .forward_tokens_mode(&[11], ref_cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    let _ = dense_model
        .forward_tokens_mode(&[12], ref_cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    let ref_next = dense_model
        .forward_tokens_mode(&[15], ref_cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();

    // Speculative verify window `[11, 12, 13, 14]` (anchor=11, 3 drafts), accept 1 draft (keep 11,12), reject 2
    let verify_out = dense_model
        .forward_tokens_mode(
            &[11, 12, 13, 14],
            spec_cache.as_mut(),
            true,
            LogitsMode::AllTokens,
            None,
        )
        .unwrap();
    assert_eq!(verify_out.logits.shape(), vec![1, 4, 64]);
    dense_model
        .rollback_cache(spec_cache.as_mut(), 1, 3)
        .expect("rollback qwen35 cache");
    assert_eq!(spec_cache.token_pos(), 6);
    let spec_next = dense_model
        .forward_tokens_mode(&[15], spec_cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    let rollback_diff = max_abs_diff(&ref_next.logits, &spec_next.logits);
    println!("[qwen35] Lightning MTP post-rollback vs serial decode max_abs_diff = {rollback_diff:.6e}");
    assert!(
        rollback_diff < 1e-2,
        "Qwen3.5 Lightning MTP rollback mismatch vs serial decode: {rollback_diff}"
    );

    // 4. Synthetic `qwen3_5_moe` vs `qwen3_next` (same logical weights, fused `in_proj_qkvz`/`in_proj_ba` vs split 4!)
    let next_dir = tmp_root.join("qwen3_next");
    let next_raw = write_synthetic_qwen35_dir(&next_dir, "qwen3_next", 4, true, false, false, true);
    let moe_dir = tmp_root.join("qwen3_5_moe_equiv");
    let _ = fs::remove_dir_all(&moe_dir);
    fs::create_dir_all(&moe_dir).unwrap();
    let mut cfg_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(next_dir.join("config.json")).unwrap()).unwrap();
    cfg_val["model_type"] = json!("qwen3_5_moe");
    cfg_val["text_config"]["model_type"] = json!("qwen3_5_moe");
    fs::write(
        moe_dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg_val).unwrap(),
    )
    .unwrap();

    let (hidden, nk_m, nv_m, dk_m, dv_m) = (32usize, 2usize, 4usize, 8usize, 8usize);
    let ratio_m = nv_m / nk_m;
    let mut equiv_bag = TensorBag::new(0);
    let src_bytes = fs::read(next_dir.join("model.safetensors")).unwrap();
    let st = safetensors::SafeTensors::deserialize(&src_bytes).unwrap();
    for (k, view) in st.tensors() {
        if k.ends_with(".linear_attn.in_proj_qkvz.weight") {
            let prefix = k.trim_end_matches(".in_proj_qkvz.weight");
            let w = &next_raw[&k];
            let g_rows = 2 * dk_m + 2 * ratio_m * dv_m;
            let (mut w_q, mut w_k, mut w_v, mut w_z) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for kh in 0..nk_m {
                let base = kh * g_rows;
                for r in 0..dk_m {
                    w_q.extend_from_slice(&w[(base + r) * hidden..(base + r + 1) * hidden]);
                }
                for r in dk_m..2 * dk_m {
                    w_k.extend_from_slice(&w[(base + r) * hidden..(base + r + 1) * hidden]);
                }
                let vr = ratio_m * dv_m;
                for r in 2 * dk_m..2 * dk_m + vr {
                    w_v.extend_from_slice(&w[(base + r) * hidden..(base + r + 1) * hidden]);
                }
                for r in 2 * dk_m + vr..2 * dk_m + 2 * vr {
                    w_z.extend_from_slice(&w[(base + r) * hidden..(base + r + 1) * hidden]);
                }
            }
            let mut w_qkv = Vec::new();
            w_qkv.extend_from_slice(&w_q);
            w_qkv.extend_from_slice(&w_k);
            w_qkv.extend_from_slice(&w_v);
            equiv_bag.push_raw(
                format!("{prefix}.in_proj_qkv.weight"),
                SafeDtype::F32,
                vec![2 * nk_m * dk_m + nv_m * dv_m, hidden],
                f32_to_le_bytes(&w_qkv),
            );
            equiv_bag.push_raw(
                format!("{prefix}.in_proj_z.weight"),
                SafeDtype::F32,
                vec![nv_m * dv_m, hidden],
                f32_to_le_bytes(&w_z),
            );
        } else if k.ends_with(".linear_attn.in_proj_ba.weight") {
            let prefix = k.trim_end_matches(".in_proj_ba.weight");
            let w = &next_raw[&k];
            let g_rows = 2 * ratio_m;
            let (mut w_b, mut w_a) = (Vec::new(), Vec::new());
            for kh in 0..nk_m {
                let base = kh * g_rows;
                for r in 0..ratio_m {
                    w_b.extend_from_slice(&w[(base + r) * hidden..(base + r + 1) * hidden]);
                }
                for r in ratio_m..2 * ratio_m {
                    w_a.extend_from_slice(&w[(base + r) * hidden..(base + r + 1) * hidden]);
                }
            }
            equiv_bag.push_raw(
                format!("{prefix}.in_proj_b.weight"),
                SafeDtype::F32,
                vec![nv_m, hidden],
                f32_to_le_bytes(&w_b),
            );
            equiv_bag.push_raw(
                format!("{prefix}.in_proj_a.weight"),
                SafeDtype::F32,
                vec![nv_m, hidden],
                f32_to_le_bytes(&w_a),
            );
        } else {
            equiv_bag.push_raw(k, view.dtype(), view.shape().to_vec(), view.data().to_vec());
        }
    }
    equiv_bag.save(&moe_dir.join("model.safetensors"));

    let next_model = Qwen35Model::load_from_path("qwen3-next-syn", &next_dir, true, false, false)
        .expect("load synthetic qwen3_next");
    let moe_model = Qwen35Model::load_from_path("qwen35-moe-syn", &moe_dir, true, false, false)
        .expect("load synthetic qwen3_5_moe");

    let trace = TraceRegistry::new(next_model.graph_spec().clone());
    trace.set_expert_tracing(true);
    let mut c_next = next_model.make_llm_cache(&LlmEffectiveParams::default());
    let mut c_moe = moe_model.make_llm_cache(&LlmEffectiveParams::default());
    let out_next = next_model
        .forward_tokens_mode(&[4, 6, 8, 10], c_next.as_mut(), false, LogitsMode::AllTokens, Some(&trace))
        .unwrap();
    let out_moe = moe_model
        .forward_tokens_mode(&[4, 6, 8, 10], c_moe.as_mut(), false, LogitsMode::AllTokens, None)
        .unwrap();
    let next_vs_moe_diff = max_abs_diff(&out_next.logits, &out_moe.logits);
    println!("[qwen35] Qwen3-Next (in_proj_qkvz/ba split) vs Qwen3.5-MoE max_abs_diff = {next_vs_moe_diff:.6e}");
    assert!(
        next_vs_moe_diff < 1e-4,
        "Qwen3-Next in_proj_qkvz/in_proj_ba split parity diff too high: {next_vs_moe_diff}"
    );
    assert_eq!(out_next.expert_indices.len(), 4, "all 4 MoE layers must emit expert trace");

    // 5. ModelOpt mixed FP8/NVFP4 + Qwen3.8 128x128 block-FP8 verification
    //    E4M3FN byte 0x38 == 1.0f32 (exp=7, mant=0 -> 1.0 * 2^0 = 1.0)
    let fp8_dir = tmp_root.join("modelopt");
    fs::create_dir_all(&fp8_dir).unwrap();
    let mut mo_bag = TensorBag::new(700);
    // 5a. ModelOpt channel-FP8: weight [4, 32] all 1.0 (0x38), weight_scale [4] = [0.5, 1.0, 2.0, 4.0]
    mo_bag.push_raw("fp8_chan.weight", SafeDtype::U8, vec![4, 32], vec![0x38u8; 4 * 32]);
    mo_bag.push_raw(
        "fp8_chan.weight_scale",
        SafeDtype::F32,
        vec![4],
        f32_to_le_bytes(&[0.5, 1.0, 2.0, 4.0]),
    );
    // 5b. ModelOpt NVFP4: weight_packed [4, 16] (in_features=32, 2 nibbles/byte -> 16 bytes),
    //     E2M1 0x2 = 1.0 -> byte 0x22 = (1.0, 1.0); E4M3 scale 0x38 = 1.0; weight_global_scale = 2.0
    mo_bag.push_raw("nvfp4_proj.weight_packed", SafeDtype::U8, vec![4, 16], vec![0x22u8; 4 * 16]);
    mo_bag.push_raw("nvfp4_proj.weight_scale", SafeDtype::U8, vec![4, 2], vec![0x38u8; 4 * 2]);
    mo_bag.push_raw(
        "nvfp4_proj.weight_global_scale",
        SafeDtype::F32,
        vec![1],
        f32_to_le_bytes(&[2.0]),
    );
    mo_bag.save(&fp8_dir.join("model.safetensors"));

    let mo_loader = SafetensorsLoader::open(&fp8_dir).unwrap();
    let fp8_lin = Qwen35Linear::load_from_safetensors(&mo_loader, "fp8_chan", false).unwrap();
    let nvfp4_lin = Qwen35Linear::load_from_safetensors(&mo_loader, "nvfp4_proj", false).unwrap();
    let ones_x = MlxArray::ones(&[1, 32], Dtype::BFloat16).unwrap();
    let y_fp8 = fp8_lin.forward(&ones_x).unwrap().astype(Dtype::Float32).unwrap();
    let y_nv4 = nvfp4_lin.forward(&ones_x).unwrap().astype(Dtype::Float32).unwrap();
    eval(&[&y_fp8, &y_nv4]).unwrap();
    assert_eq!(y_fp8.to_vec_f32().unwrap(), vec![16.0, 32.0, 64.0, 128.0]);
    assert_eq!(y_nv4.to_vec_f32().unwrap(), vec![16.0, 16.0, 16.0, 16.0]);

    // 5c. Qwen3.8 128x128 block-FP8 dequantization parity
    let blk_w = MlxArray::from_slice_u8(&vec![0x38u8; 130 * 129], &[130, 129]).unwrap();
    let blk_s = MlxArray::from_slice_f32(&[0.5, 1.0, 2.0, 4.0], &[2, 2]).unwrap();
    let blk_out = dequantize_qwen38_block_fp8(&blk_w, &blk_s, Dtype::Float32).unwrap();
    eval(&[&blk_out]).unwrap();
    let bv = blk_out.to_vec_f32().unwrap();
    assert_eq!(bv[0], 0.5);
    assert_eq!(bv[128], 1.0);
    assert_eq!(bv[128 * 129], 2.0);
    assert_eq!(bv[128 * 129 + 128], 4.0);

    // 6. GGUF `qwen35` (dense) & `qwen35moe` (MoE) round-trip forward verification
    let gguf_dense = tmp_root.join("syn_qwen35.gguf");
    let gguf_moe = tmp_root.join("syn_qwen35moe.gguf");
    write_synthetic_qwen35_gguf(&gguf_dense, false);
    write_synthetic_qwen35_gguf(&gguf_moe, true);
    let m_gd = Qwen35Model::load_from_path("gguf-qwen35", &gguf_dense, true, false, false)
        .expect("load synthetic GGUF qwen35");
    let m_gm = Qwen35Model::load_from_path("gguf-qwen35moe", &gguf_moe, true, false, false)
        .expect("load synthetic GGUF qwen35moe");
    let mut c_gd = m_gd.make_llm_cache(&LlmEffectiveParams::default());
    let mut c_gm = m_gm.make_llm_cache(&LlmEffectiveParams::default());
    let o_gd = m_gd
        .forward_tokens_mode(&[1, 2, 3], c_gd.as_mut(), false, LogitsMode::AllTokens, None)
        .unwrap();
    let o_gm = m_gm
        .forward_tokens_mode(&[1, 2, 3], c_gm.as_mut(), false, LogitsMode::AllTokens, None)
        .unwrap();
    eval(&[&o_gd.logits, &o_gm.logits]).unwrap();
    assert_eq!(o_gd.logits.shape(), vec![1, 3, 32]);
    assert_eq!(o_gm.logits.shape(), vec![1, 3, 32]);
    assert!(o_gd.logits.to_vec_f32().unwrap().iter().all(|v| v.is_finite()));
    assert!(o_gm.logits.to_vec_f32().unwrap().iter().all(|v| v.is_finite()));

    // 7. Qwen35ChatAdapter (independent stop IDs, `<think>` / `<tool_call>` parsing, no Qwen4 hardcoded IDs)
    let tok = build_synthetic_tokenizer(&[
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ]);
    let adapter = Qwen35ChatAdapter::new(vec![1, 20], None);
    assert_eq!(adapter.family_name(), "qwen3_5");
    assert_eq!(adapter.stop_token_ids(), &[1, 20]);
    let (ids, in_think) = adapter
        .encode_chat_prompt(
            &[ChatMessage::user("Hello")],
            &[],
            &ChatOptions::default(),
            &tok,
        )
        .expect("encode qwen35 prompt");
    assert!(!ids.is_empty());
    let mut parser = adapter.build_response_parser(in_think, Vec::new());
    let d1 = parser.push("<think>plan</think>Hello world<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>");
    let d2 = parser.finish();
    let reasoning = format!("{}{}", d1.reasoning_delta, d2.reasoning_delta);
    let content = format!("{}{}", d1.content_delta, d2.content_delta);
    let mut tcs = d1.tool_calls;
    tcs.extend(d2.tool_calls);
    assert!(reasoning.contains("plan"), "reasoning={reasoning:?}");
    assert!(content.contains("Hello world"), "content={content:?}");
    assert_eq!(tcs.len(), 1);
    assert_eq!(tcs[0].name, "f");

    let _ = fs::remove_dir_all(&tmp_root);
}

// ============================================================================
// Test 2: Gemma 4 Donor vs Non-Donor KV Sharing, `gemma4_moe_decode` Fused
//         Metal Kernel Parity, `Gemma4ChatAdapter`, & Stateless 4-Layer
//         `Gemma4AssistantDrafter` Logical-Time Rotating Ring Rollback
// ============================================================================

#[test]
fn test_gemma4_donor_vs_non_donor_moe_fusion_and_stateless_assistant_logical_ring_rollback() {
    // 1. `gemma4_moe_decode` Metal kernels (`router_topk` + `combine` + `softcap` + `geglu`)
    //    verified against independent MLX reference (including ties across 128 experts!).
    for &dt in &[Dtype::BFloat16, Dtype::Float16] {
        let rows = 3i32;
        let num_experts = 128i32;
        let top_k = 8usize;
        let dim = 64i32;
        let mut tied = det_vec(77, (rows * num_experts) as usize, 2.5);
        tied[5] = 2.0;
        tied[133 % num_experts as usize] = 2.0;
        let scores = MlxArray::from_slice_f32(&tied, &[rows, num_experts])
            .unwrap()
            .astype(dt)
            .unwrap();
        let escale =
            MlxArray::from_slice_f32(&det_vec(88, num_experts as usize, 1.5), &[num_experts])
                .unwrap()
                .astype(dt)
                .unwrap();

        let (fused_idx, fused_w) =
            gemma4_moe_router_topk(&scores, &escale, top_k).expect("fused gemma4 router");

        // Independent MLX stock reference: argpartition(..., -K)[..., -K:], softmax, * escale[idx]
        let ref_idx = ops::argpartition_axis(&scores, -(top_k as i32), -1)
            .unwrap()
            .slice_axis(-1, num_experts - top_k as i32, num_experts)
            .unwrap()
            .astype(Dtype::UInt32)
            .unwrap();
        let gathered =
            ops::take_along_axis(&scores, &ref_idx.astype(Dtype::Int32).unwrap(), -1).unwrap();
        let ref_probs = ops::softmax_axis(&gathered, -1, false).unwrap();
        let escale_g = ops::take_axis(&escale, &ref_idx.flatten(0, -1).unwrap(), 0)
            .unwrap()
            .reshape(&[rows, top_k as i32])
            .unwrap();
        let ref_w = ref_probs.mul(&escale_g).unwrap();

        eval(&[&fused_idx, &fused_w, &ref_idx, &ref_w]).unwrap();
        assert_eq!(fused_idx.to_vec_u32().unwrap(), ref_idx.to_vec_u32().unwrap());
        let rw_diff = max_abs_diff(&fused_w, &ref_w);
        assert!(rw_diff < 1e-3, "gemma4_moe_router_topk diff={rw_diff} for {dt:?}");

        // Fused combine kernel parity
        let routed = MlxArray::from_slice_f32(
            &det_vec(99, (rows as usize) * top_k * (dim as usize), 0.7),
            &[rows, top_k as i32, dim],
        )
        .unwrap()
        .astype(dt)
        .unwrap();
        let fused_out = gemma4_moe_combine(&routed, &fused_w).expect("fused gemma4 combine");
        let ref_out = routed
            .mul(&fused_w.reshape(&[rows, top_k as i32, 1]).unwrap())
            .unwrap()
            .sum_axis(1, false)
            .unwrap();
        let comb_diff = max_abs_diff(&fused_out, &ref_out);
        println!(
            "[gemma4] {dt:?} fused MoE kernel parity: router_topk={rw_diff:.6e}, combine={comb_diff:.6e} (indices bit-exact)"
        );
        assert!(comb_diff < 1e-3, "gemma4_moe_combine diff={comb_diff} for {dt:?}");

        // Fused softcap & GeGLU helper kernel parity
        let sc_in = MlxArray::from_slice_f32(&det_vec(101, 64, 20.0), &[2, 32])
            .unwrap()
            .astype(dt)
            .unwrap();
        let sc_fused = gemma4_logit_softcap(&sc_in, 30.0).unwrap();
        let sc_ref = ops::tanh(
            &sc_in
                .astype(Dtype::Float32)
                .unwrap()
                .div(&MlxArray::from_f32(30.0))
                .unwrap(),
        )
        .unwrap()
        .mul(&MlxArray::from_f32(30.0))
        .unwrap()
        .astype(dt)
        .unwrap();
        assert!(max_abs_diff(&sc_fused, &sc_ref) < 5e-2);

        let g_in = MlxArray::from_slice_f32(&det_vec(102, 64, 1.0), &[2, 32])
            .unwrap()
            .astype(dt)
            .unwrap();
        let u_in = MlxArray::from_slice_f32(&det_vec(103, 64, 1.0), &[2, 32])
            .unwrap()
            .astype(dt)
            .unwrap();
        let geglu_fused = gemma4_geglu(&g_in, &u_in).unwrap();
        let geglu_ref = ops::gelu_approx(&g_in).unwrap().mul(&u_in).unwrap();
        assert!(max_abs_diff(&geglu_fused, &geglu_ref) < 2e-2);
    }

    // 2. ProportionalRoPE & audio encoder row arithmetic + padding compaction checks
    let prop_freqs = compute_proportional_rope_freqs(32, 8, 1_000_000.0, 1.0);
    assert_eq!(prop_freqs.len(), 16);
    assert!(prop_freqs[..4].iter().all(|v| v.is_finite() && *v >= 1.0));
    assert!(prop_freqs[4..].iter().all(|v| v.is_infinite() && v.is_sign_positive()));
    assert_eq!(gemma4_audio_encoder_rows(400, 160, 16000), 25);
    let audio_enc = MlxArray::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 3, 2]).unwrap();
    let compact = gemma4_compact_audio_rows(&audio_enc, &[false, true, false]).unwrap();
    eval(&[&compact]).unwrap();
    assert_eq!(compact.shape(), vec![1, 2, 2]);
    assert_eq!(compact.to_vec_f32().unwrap(), vec![1.0, 2.0, 5.0, 6.0]);

    // 3. Direct unit check of logical-time rotating ring un-rotate + tail trim:
    //    Ring capacity W=6, after 8 tokens logical order is [2,3,4,5,6,7], stored rotated
    //    with write_ptr=2 as physical slots [6,7,2,3,4,5]. Rejecting 2 tail tokens MUST
    //    yield logical [2,3,4,5] (NOT physical [6,7,2,3]!).
    let phys_k = MlxArray::from_slice_f32(&[6.0, 7.0, 2.0, 3.0, 4.0, 5.0], &[1, 1, 6, 1]).unwrap();
    let phys_v = phys_k.clone();
    let slice = Gemma4SharedKvSlice {
        keys: phys_k,
        values: phys_v,
        ring_write_ptr: 2,
        is_wrapped: true,
        logical_len: 8,
        window_size: Some(6),
    };
    let trimmed = slice.trim_logical_tail(2).expect("trim rotated ring tail");
    eval(&[&trimmed.keys]).unwrap();
    assert_eq!(trimmed.keys.to_vec_f32().unwrap(), vec![2.0, 3.0, 4.0, 5.0]);
    assert_eq!(trimmed.logical_len, 6);

    // 4. Donor (`num_kv_shared_layers = 2`, E2B/E4B) vs Non-Donor (`num_kv_shared_layers = 0`, 26B MoE)
    let tmp_root = std::env::temp_dir().join(format!("rumlx_t12_gemma4_{}", std::process::id()));
    let donor_dir = tmp_root.join("gemma4_donor_e2b");
    let moe_dir = tmp_root.join("gemma4_moe_26b");
    write_synthetic_gemma4_dir(&donor_dir, "gemma4", false, 2, 6, false);
    write_synthetic_gemma4_dir(&moe_dir, "gemma4_unified", true, 0, 6, true);

    let donor_model = Gemma4Model::load_from_dir("gemma4-e2b-syn", &donor_dir, true, false)
        .expect("load gemma4 donor model");
    assert_eq!(donor_model.info().arch, ArchitectureId::Gemma4);
    assert_eq!(donor_model.donor_layer_map(), &[None, None, Some(0), Some(1)]);
    let mut donor_cache = donor_model.make_llm_cache(&LlmEffectiveParams::default());
    assert_eq!(
        donor_cache.as_any().downcast_ref::<Gemma4Cache>().unwrap().num_kv_slots(),
        2,
        "E2B/E4B donor model must only allocate KV slots for non-shared layers"
    );
    let donor_out = donor_model
        .forward_tokens_mode(&[4, 6, 8, 10], donor_cache.as_mut(), false, LogitsMode::AllTokens, None)
        .unwrap();
    assert_eq!(donor_out.logits.shape(), vec![1, 4, 64]);
    // Verify donor cache offsets are strictly 4 (shared layers 2 & 3 NEVER double-wrote donor slots!).
    assert_eq!(donor_cache.token_pos(), 4);
    let donor_step = donor_model
        .forward_tokens_mode(&[12], donor_cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    assert_eq!(donor_cache.token_pos(), 5);
    eval(&[&donor_step.logits]).unwrap();
    assert!(donor_step.logits.to_vec_f32().unwrap().iter().all(|v| v.is_finite()));

    // Non-donor 26B-A4B MoE + 4-layer Stateless Assistant Drafter
    let moe_model = Gemma4Model::load_from_dir("gemma4-26b-syn", &moe_dir, true, true)
        .expect("load gemma4 26B MoE + assistant");
    assert_eq!(moe_model.donor_layer_map(), &[None, None, None, None]);
    assert_eq!(
        moe_model.speculative_capability(),
        SpeculativeCapability::StatelessAssistant
    );
    assert_eq!(moe_model.supported_hidden_taps(), &[HiddenTapKind::PostFinalNorm]);
    let mut moe_cache_ref = moe_model.make_llm_cache(&LlmEffectiveParams::default());
    let mut moe_cache_spec = moe_model.make_llm_cache(&LlmEffectiveParams::default());
    assert_eq!(
        moe_cache_ref.as_any().downcast_ref::<Gemma4Cache>().unwrap().num_kv_slots(),
        4,
        "26B/31B non-donor model must allocate KV slots for all 4 layers"
    );

    let g4_trace = TraceRegistry::new(moe_model.graph_spec().clone());
    g4_trace.set_expert_tracing(true);

    // Prefill past sliding_window=6 so the rotating ring has ALREADY WRAPPED (8 tokens > 6)!
    let prompt_wrap = [4u32, 5, 6, 7, 8, 9, 10, 11];
    let _ = moe_model
        .forward_tokens_mode(&prompt_wrap, moe_cache_ref.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    let spec_pre = moe_model
        .forward_tokens_mode(
            &prompt_wrap,
            moe_cache_spec.as_mut(),
            false,
            LogitsMode::LastTokenOnly,
            Some(&g4_trace),
        )
        .unwrap();
    assert_eq!(spec_pre.expert_indices.len(), 4, "all 4 Gemma4 MoE layers must emit expert trace");

    // Reference serial decode: anchor=12, accepted=13 (total committed=10, ring wrapped past 6!)
    let _ = moe_model
        .forward_tokens_mode(&[12], moe_cache_ref.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    let ref_t13 = moe_model
        .forward_tokens_mode(&[13], moe_cache_ref.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    let ref_post_norm = ref_t13
        .hidden_taps
        .iter()
        .find(|t| t.kind == HiddenTapKind::PostFinalNorm)
        .expect("Gemma4 must emit PostFinalNorm tap")
        .tensor
        .clone();
    let ref_shared_kv = moe_cache_ref
        .as_any()
        .downcast_ref::<Gemma4Cache>()
        .unwrap()
        .shared_kv_bank()
        .expect("ref shared kv bank");

    // Speculative verify of `[12, 13, 21, 22]` (anchor=12 + 3 drafts), accept 1 draft (keep 12,13), reject 2 (21,22)!
    let verify_out = moe_model
        .forward_tokens_mode(
            &[12, 13, 21, 22],
            moe_cache_spec.as_mut(),
            true,
            LogitsMode::AllTokens,
            None,
        )
        .unwrap();
    let verify_post_norm = verify_out
        .hidden_taps
        .iter()
        .find(|t| t.kind == HiddenTapKind::PostFinalNorm)
        .unwrap()
        .tensor
        .slice_axis(1, 1, 2)
        .unwrap();

    moe_model
        .rollback_cache(moe_cache_spec.as_mut(), 1, 3)
        .expect("rollback gemma4 rotating ring cache");
    assert_eq!(moe_cache_spec.token_pos(), 10);
    assert_eq!(moe_cache_ref.token_pos(), 10);

    // Verify surviving wrapped-and-evicted prefill ring slots (logical pos 0..4, tokens 4..7)
    // are restored BIT-EXACTLY (0.0) by logical-time rotating ring rollback!
    let c_ref_g4 = moe_cache_ref.as_any().downcast_ref::<Gemma4Cache>().unwrap();
    let c_spec_g4 = moe_cache_spec.as_any().downcast_ref::<Gemma4Cache>().unwrap();
    if let (
        rumlx_llm::Gemma4LayerCache::Sliding(sr0),
        rumlx_llm::Gemma4LayerCache::Sliding(ss0),
    ) = (&c_ref_g4.slots[0], &c_spec_g4.slots[0])
    {
        let (kr, vr) = sr0.to_logical_kv().unwrap().unwrap();
        let (ks, vs) = ss0.to_logical_kv().unwrap().unwrap();
        let evicted_k_diff = max_abs_diff(
            &kr.slice_axis(2, 0, 4).unwrap(),
            &ks.slice_axis(2, 0, 4).unwrap(),
        );
        let evicted_v_diff = max_abs_diff(
            &vr.slice_axis(2, 0, 4).unwrap(),
            &vs.slice_axis(2, 0, 4).unwrap(),
        );
        println!(
            "[gemma4] wrapped-ring evicted slots 0..4 logical restoration diff: K={evicted_k_diff:.6e}, V={evicted_v_diff:.6e}"
        );
        assert_eq!(evicted_k_diff, 0.0, "evicted wrapped ring K slots must restore bit-exact");
        assert_eq!(evicted_v_diff, 0.0, "evicted wrapped ring V slots must restore bit-exact");
    }

    // 4a. Verify stateless 4-layer assistant drafter output after logical-time ring rollback
    //     matches single-step non-speculative assistant output strictly!
    let spec_shared_kv = moe_cache_spec
        .as_any()
        .downcast_ref::<Gemma4Cache>()
        .unwrap()
        .shared_kv_bank()
        .expect("spec post-rollback shared kv bank");
    assert_eq!(spec_shared_kv.valid_len, 10);
    assert_eq!(spec_shared_kv.query_position(), 9); // constant valid_len - 1!

    let (ref_asst_h, ref_asst_logits) = moe_model
        .run_assistant_step(&ref_post_norm, 14, &ref_shared_kv)
        .expect("ref assistant step");
    let (spec_asst_h, spec_asst_logits) = moe_model
        .run_assistant_step(&verify_post_norm, 14, &spec_shared_kv)
        .expect("spec assistant step after logical ring rollback");
    let asst_logit_diff = max_abs_diff(&ref_asst_logits, &spec_asst_logits);
    let asst_h_diff = max_abs_diff(&ref_asst_h, &spec_asst_h);
    println!(
        "[gemma4] assistant post-rollback diff: logits={asst_logit_diff:.6e}, h={asst_h_diff:.6e}"
    );
    assert!(
        asst_logit_diff < 1e-3 && asst_h_diff < 1e-3,
        "Gemma 4 assistant logical-time ring rollback mismatch: logit_diff={asst_logit_diff}, h_diff={asst_h_diff}"
    );

    // Also verify end-to-end LlmModel generic speculative drafting via `observe_speculative_taps` + `propose_speculative_drafts`!
    let mut asst_state = moe_model
        .make_speculative_state(&LlmEffectiveParams {
            mtp_enabled: true,
            ..LlmEffectiveParams::default()
        })
        .expect("gemma4 assistant state");
    moe_model
        .observe_speculative_taps_with_cache(
            &verify_out.hidden_taps,
            &[12, 13, 21, 22],
            2,
            moe_cache_spec.as_ref(),
            asst_state.as_mut(),
        )
        .unwrap();
    let g4_drafts = moe_model
        .propose_speculative_drafts(14, 3, None, &GpuSamplingConfig::default(), &[], asst_state.as_mut())
        .expect("gemma4 propose drafts");
    assert_eq!(g4_drafts.tokens.len(), 3);

    // 4b. Verify subsequent backbone decode step after rejection matches serial decode strictly!
    //     (Allowing ~1-2e-3 M5 Max NAX M=4 batch verify vs M=1 GEMV rounding, while asserting
    //      max_abs_diff < 5e-3, cosine > 0.99999, and exact argmax agreement!)
    let ref_next = moe_model
        .forward_tokens_mode(&[14], moe_cache_ref.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    let spec_next = moe_model
        .forward_tokens_mode(&[14], moe_cache_spec.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    let backbone_diff = max_abs_diff(&ref_next.logits, &spec_next.logits);
    let (backbone_cos, argmax_eq) = cosine_sim_and_argmax_eq(&ref_next.logits, &spec_next.logits);
    println!(
        "[gemma4] backbone post-rollback vs serial decode: max_abs_diff={backbone_diff:.6e}, cos={backbone_cos:.8}, argmax_eq={argmax_eq}"
    );
    assert!(
        backbone_diff < 5e-3 && backbone_cos > 0.99999 && argmax_eq,
        "Gemma 4 backbone post-rollback decode mismatch vs serial decode: diff={backbone_diff}, cos={backbone_cos}, argmax_eq={argmax_eq}"
    );

    // 5. Gemma4ChatAdapter (`<|turn>` / `<turn|>` / `<eos>` / `<|channel>thought\n...<channel|>` / no Qwen4 Thinking deadlock)
    assert_eq!(
        strip_gemma4_prior_assistant_markup("<|channel>thought\nsecret<channel|>Hi<tool_call|>"),
        "Hi"
    );
    let g4_tok = build_synthetic_tokenizer(&[
        "<|turn>",
        "<turn|>",
        "<|channel>",
        "<channel|>",
        "<|tool_call>",
        "<tool_call|>",
        "<|tool_response>",
        "<tool_response|>",
    ]);
    let g4_adapter = Gemma4ChatAdapter::new(vec![1, 106], None);
    assert_eq!(g4_adapter.family_name(), "gemma4");
    assert_eq!(g4_adapter.stop_token_ids(), &[1, 106]);
    let (g4_ids, g4_in_think) = g4_adapter
        .encode_chat_prompt(
            &[ChatMessage::user("Hello")],
            &[],
            &ChatOptions::default(),
            &g4_tok,
        )
        .expect("encode gemma4 prompt");
    assert!(!g4_ids.is_empty());
    assert_eq!(g4_ids[0], g4_tok.token_to_id("<bos>").unwrap_or(2));
    assert!(!g4_in_think, "Gemma 4 must not enter Qwen4 Thinking deadlock by default");
    let ch_open = g4_tok.token_to_id("<|channel>").unwrap();
    let ch_close = g4_tok.token_to_id("<channel|>").unwrap();
    assert!(
        g4_ids.contains(&ch_open) && g4_ids.last().copied() == Some(ch_close),
        "non-thinking Gemma 4 prompt must end with empty `<|channel>thought\\n<channel|>` suppression block"
    );
    let mut g4_parser = g4_adapter.build_response_parser(g4_in_think, Vec::new());
    let gd1 = g4_parser.push("<|channel>thought\nstep 1<channel|>The answer is 42<turn|>");
    let gd2 = g4_parser.finish();
    let g4_reasoning = format!("{}{}", gd1.reasoning_delta, gd2.reasoning_delta);
    let g4_content = format!("{}{}", gd1.content_delta, gd2.content_delta);
    assert!(g4_reasoning.contains("step 1"), "g4_reasoning={g4_reasoning:?}");
    assert!(g4_content.contains("The answer is 42"), "g4_content={g4_content:?}");
    assert!(!g4_content.contains("<turn|>"), "turn marker leaked: {g4_content:?}");
    assert!(!g4_content.contains("<channel|>"), "channel marker leaked: {g4_content:?}");

    let _ = fs::remove_dir_all(&tmp_root);
}

// ============================================================================
// Test 3: Wave 3 `PrefixSnapshot` & `GenericPrefixCachePool` Parity + Engine Reuse
// ============================================================================

fn build_compact_qwen35_tokenizer() -> Qwen4Tokenizer {
    // Strictly <= 64 tokens so every encoded token ID fits inside `write_synthetic_qwen35_dir`'s
    // vocab_size = 64.
    let mut vocab: Vec<(String, u32)> = Vec::new();
    let mut id = 0u32;
    let specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"];
    let base = [
        "<pad>", "<eos>", "<bos>", "<unk>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
        "user", "system", "assistant", "\n", " ", "<", ">", "|", "_", "-",
    ];
    for t in base {
        vocab.push((t.to_string(), id));
        id += 1;
    }
    for c in 'a'..='z' {
        vocab.push((c.to_string(), id));
        id += 1;
    }
    for c in '0'..='9' {
        vocab.push((c.to_string(), id));
        id += 1;
    }
    assert!(vocab.len() <= 64, "compact vocab must fit vocab_size=64");

    let mut vocab_map = serde_json::Map::new();
    for (k, v) in &vocab {
        vocab_map.insert(k.clone(), json!(v));
    }
    let added_tokens: Vec<_> = specials
        .iter()
        .filter_map(|&sp| {
            vocab.iter().find(|(k, _)| k == sp).map(|(_, vid)| {
                json!({
                    "id": vid,
                    "content": sp,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                })
            })
        })
        .collect();
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": "<unk>",
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": vocab_map,
            "merges": []
        }
    });
    let dir = std::env::temp_dir().join(format!("rumlx_w3_compact_tok_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&tok_json).unwrap(),
    )
    .unwrap();
    let tok = Qwen4Tokenizer::from_dir(&dir).expect("build compact qwen35 tokenizer");
    let _ = fs::remove_dir_all(&dir);
    tok
}

#[test]
fn test_qwen35_prefix_snapshot_pool_roundtrip_and_logits_parity() {
    let tmp_root = std::env::temp_dir().join(format!("rumlx_w3_prefix_qwen35_{}", std::process::id()));
    let model_dir = tmp_root.join("dense");
    write_synthetic_qwen35_dir(&model_dir, "qwen3_5", 0, false, false, false, false);

    let model = Qwen35Model::load_from_path("qwen35-prefix-syn", &model_dir, true, false, false)
        .expect("load synthetic qwen3_5");
    let prefix = [4u32, 5, 6, 7, 8, 9, 10, 11];
    let suffix = [12u32, 13, 14, 15];
    let mut full = Vec::with_capacity(prefix.len() + suffix.len());
    full.extend_from_slice(&prefix);
    full.extend_from_slice(&suffix);

    let mut src_cache = model.make_llm_cache(&LlmEffectiveParams::default());
    let _ = model
        .forward_tokens_mode(&prefix, src_cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    assert_eq!(src_cache.token_pos(), prefix.len());

    let mut pool = GenericPrefixCachePool::new(16 * 1024 * 1024);
    assert!(
        pool.insert_from_cache(prefix.to_vec(), src_cache.as_ref())
            .expect("insert qwen35 snapshot")
    );

    // Mutate source cache after capture to verify deep-copy isolation across GDN + FullAttn.
    let _ = model
        .forward_tokens_mode(&[63], src_cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
        .unwrap();
    assert_eq!(src_cache.token_pos(), prefix.len() + 1);

    let mut dst_cache = model.make_llm_cache(&LlmEffectiveParams::default());
    let matched = pool
        .match_and_restore(&full, dst_cache.as_mut())
        .expect("restore qwen35 snapshot");
    assert_eq!(matched, prefix.len());
    assert_eq!(dst_cache.token_pos(), prefix.len());

    let dst_out = model
        .forward_tokens_mode(&suffix, dst_cache.as_mut(), false, LogitsMode::AllTokens, None)
        .unwrap();

    let mut ref_cache = model.make_llm_cache(&LlmEffectiveParams::default());
    let ref_out = model
        .forward_tokens_mode(&full, ref_cache.as_mut(), false, LogitsMode::AllTokens, None)
        .unwrap();
    let ref_tail = ref_out
        .logits
        .slice_axis(1, prefix.len() as i32, full.len() as i32)
        .unwrap();
    eval(&[&dst_out.logits, &ref_tail]).unwrap();
    let diff = max_abs_diff(&dst_out.logits, &ref_tail);
    assert!(
        diff < 1e-4,
        "qwen35 prefix restore logits mismatch vs full forward: max_abs_diff={diff}"
    );

    // Incompatible snapshot type must be rejected cleanly.
    let mut std_cache = StandardKvLlmCache::new(4, Some(64));
    let k = MlxArray::zeros(&[1, 1, 2, 8], Dtype::Float32).unwrap();
    let v = MlxArray::zeros(&[1, 1, 2, 8], Dtype::Float32).unwrap();
    for layer in &mut std_cache.layers {
        let _ = layer.update_and_fetch(&k, &v).unwrap();
    }
    let wrong_snap = std_cache.capture_prefix_snapshot().unwrap().unwrap();
    assert!(!dst_cache.restore_prefix_snapshot(wrong_snap.as_ref()).unwrap());

    let stats = pool.stats();
    assert_eq!(stats.lookups, 1);
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.total_prompt_tokens, full.len() as u64);
    assert_eq!(stats.cached_prefix_tokens, prefix.len() as u64);
    assert_eq!(stats.entry_count, 1);
    assert!(stats.current_bytes > 0);

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn test_gemma4_prefix_snapshot_pool_roundtrip_with_sliding_wrap_parity() {
    let tmp_root = std::env::temp_dir().join(format!("rumlx_w3_prefix_gemma4_{}", std::process::id()));
    let prefix = [4u32, 5, 6, 7, 8, 9, 10]; // length 7 > sliding_window 4 -> ring wraps
    let suffix = [11u32, 12, 13];
    let mut full = Vec::with_capacity(prefix.len() + suffix.len());
    full.extend_from_slice(&prefix);
    full.extend_from_slice(&suffix);

    for (subdir, model_type, enable_moe, num_kv_shared_layers) in [
        ("donor_wrap", "gemma4", false, 2usize),
        ("moe_wrap", "gemma4_unified", true, 0usize),
    ] {
        let model_dir = tmp_root.join(subdir);
        write_synthetic_gemma4_dir(&model_dir, model_type, enable_moe, num_kv_shared_layers, 4, false);
        let model = Gemma4Model::load_from_dir(subdir, &model_dir, true, false)
            .expect("load synthetic gemma4");

        let mut src_cache = model.make_llm_cache(&LlmEffectiveParams::default());
        let _ = model
            .forward_tokens_mode(&prefix, src_cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
            .unwrap();
        let src_wp = match &src_cache.as_any().downcast_ref::<Gemma4Cache>().unwrap().slots[0] {
            Gemma4LayerCache::Sliding(ring) => {
                assert!(ring.is_wrapped(), "{subdir}: sliding ring must have wrapped");
                ring.write_ptr()
            }
            _ => panic!("{subdir}: expected sliding layer at slot 0"),
        };

        let mut pool = GenericPrefixCachePool::new(16 * 1024 * 1024);
        assert!(
            pool.insert_from_cache(prefix.to_vec(), src_cache.as_ref())
                .expect("insert gemma4 snapshot")
        );

        // Mutate source cache after capture to verify deep-copy isolation.
        let _ = model
            .forward_tokens_mode(&[63], src_cache.as_mut(), false, LogitsMode::LastTokenOnly, None)
            .unwrap();

        let mut dst_cache = model.make_llm_cache(&LlmEffectiveParams::default());
        let matched = pool
            .match_and_restore(&full, dst_cache.as_mut())
            .expect("restore gemma4 snapshot");
        assert_eq!(matched, prefix.len(), "{subdir}");
        assert_eq!(dst_cache.token_pos(), prefix.len(), "{subdir}");
        {
            let gcache = dst_cache.as_any().downcast_ref::<Gemma4Cache>().unwrap();
            assert!(
                gcache.latest_shared_kv.is_some(),
                "{subdir}: latest_shared_kv must be recomputed on restore"
            );
            match &gcache.slots[0] {
                Gemma4LayerCache::Sliding(ring) => {
                    assert!(ring.is_wrapped(), "{subdir}: restored ring must remain wrapped");
                    assert_eq!(ring.write_ptr(), src_wp, "{subdir}: ring write_ptr mismatch");
                }
                _ => panic!("{subdir}: expected sliding layer at slot 0"),
            }
        }

        let dst_out = model
            .forward_tokens_mode(&suffix, dst_cache.as_mut(), false, LogitsMode::AllTokens, None)
            .unwrap();
        let mut ref_cache = model.make_llm_cache(&LlmEffectiveParams::default());
        let ref_out = model
            .forward_tokens_mode(&full, ref_cache.as_mut(), false, LogitsMode::AllTokens, None)
            .unwrap();
        let ref_tail = ref_out
            .logits
            .slice_axis(1, prefix.len() as i32, full.len() as i32)
            .unwrap();
        eval(&[&dst_out.logits, &ref_tail]).unwrap();
        let diff = max_abs_diff(&dst_out.logits, &ref_tail);
        assert!(
            diff < 1e-4,
            "{subdir}: gemma4 wrapped prefix restore logits mismatch: max_abs_diff={diff}"
        );

        let stats = pool.stats();
        assert_eq!(stats.lookups, 1, "{subdir}");
        assert_eq!(stats.hits, 1, "{subdir}");
        assert_eq!(stats.total_prompt_tokens, full.len() as u64, "{subdir}");
        assert_eq!(stats.cached_prefix_tokens, prefix.len() as u64, "{subdir}");
        assert_eq!(stats.entry_count, 1, "{subdir}");
        assert!(stats.current_bytes > 0, "{subdir}");
    }

    let _ = fs::remove_dir_all(&tmp_root);
}

#[tokio::test]
async fn test_llm_engine_generic_prefix_cache_multi_turn_reuse() {
    let tmp_root = std::env::temp_dir().join(format!("rumlx_w3_engine_prefix_{}", std::process::id()));
    let model_dir = tmp_root.join("qwen35");
    write_synthetic_qwen35_dir(&model_dir, "qwen3_5", 0, false, false, false, false);
    let tokenizer = Arc::new(build_compact_qwen35_tokenizer());

    let build_engine = |prefix_cache_max_bytes: u64| {
        let executor = MlxGpuExecutor::spawn();
        let dir_clone = model_dir.clone();
        let model = executor
            .run(move || {
                Qwen35Model::load_from_path("qwen35-engine-prefix", &dir_clone, true, false, false)
            })
            .expect("load qwen35 on executor");
        let trace = Arc::new(TraceRegistry::new(model.graph_spec().clone()));
        let entry = ModelEntry {
            id: "qwen35-engine-prefix".to_string(),
            name: "Qwen3.5 Engine Prefix Synthetic".to_string(),
            path: model_dir.clone(),
            kind: ModelKind::Llm,
            arch: ArchitectureId::Qwen35,
            capabilities: ModelCapabilities {
                chat: true,
                ..Default::default()
            },
            disk_bytes: 0,
            default_params: json!({
                "language_only": true,
                "max_context": 128,
                "mtp_enabled": false,
                "max_concurrent_requests": 1
            }),
        };
        let base_state = Arc::new(WorkerServerState::new(entry, trace));
        let eff = LlmEffectiveParams {
            language_only: true,
            max_context: 128,
            mtp_enabled: false,
            prefill_chunk_size: 64,
            ..LlmEffectiveParams::default()
        };
        Arc::new(LlmEngine::new(
            executor,
            model,
            Arc::clone(&tokenizer),
            eff,
            base_state,
            prefix_cache_max_bytes,
        ))
    };

    let make_req = |messages: Vec<ChatMessage>| ChatGenerationRequest {
        messages,
        raw_images: Vec::new(),
        tools: Vec::new(),
        chat_options: ChatOptions {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
            ..Default::default()
        },
        sampling: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            max_tokens: 4,
            seed: Some(7),
            stop_token_ids: vec![1, 5],
            stop_sequences: Vec::new(),
            ..Default::default()
        },
    };

    async fn run_one(engine: &Arc<LlmEngine>, req: ChatGenerationRequest) -> (String, String, usize) {
        let mut rx = engine.submit_chat(req).await.expect("submit_chat");
        let mut text = String::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Delta(d) => text.push_str(&d.content_delta),
                GenerationEvent::Finished(s) => {
                    return (text, s.finish_reason, s.completion_tokens);
                }
                GenerationEvent::Error(err) => panic!("generation failed: {err}"),
            }
        }
        panic!("stream ended without Finished event");
    }

    let engine_cached = build_engine(8 * 1024 * 1024);
    let engine_uncached = build_engine(0);

    let turn1 = vec![ChatMessage::user("abcdef")];
    let (r1_cached, r1_c_reason, r1_c_toks) = run_one(&engine_cached, make_req(turn1.clone())).await;
    let (r1_uncached, r1_u_reason, r1_u_toks) = run_one(&engine_uncached, make_req(turn1)).await;
    assert_eq!(r1_cached, r1_uncached);
    assert_eq!(r1_c_reason, r1_u_reason);
    assert_eq!(r1_c_toks, r1_u_toks);

    let assistant_reply = if !r1_cached.is_empty() {
        r1_cached.clone()
    } else {
        "xy".to_string()
    };
    let turn2 = vec![
        ChatMessage::user("abcdef"),
        ChatMessage::assistant(assistant_reply),
        ChatMessage::user("g"),
    ];
    let (r2_cached, r2_c_reason, r2_c_toks) = run_one(&engine_cached, make_req(turn2.clone())).await;
    let (r2_uncached, r2_u_reason, r2_u_toks) = run_one(&engine_uncached, make_req(turn2)).await;
    assert_eq!(r2_cached, r2_uncached, "cached multi-turn greedy text must match uncached");
    assert_eq!(r2_c_reason, r2_u_reason);
    assert_eq!(r2_c_toks, r2_u_toks);

    let stats_cached = engine_cached.prefix_cache_stats();
    let stats_uncached = engine_uncached.prefix_cache_stats();
    assert!(
        stats_cached.hits >= 1,
        "expected >= 1 generic prefix cache hit, got {stats_cached:?}"
    );
    assert!(
        stats_cached.cached_prefix_tokens > 0,
        "expected cached_prefix_tokens > 0, got {stats_cached:?}"
    );
    assert_eq!(stats_uncached.hits, 0);

    let _ = fs::remove_dir_all(&tmp_root);
}

#[tokio::test]
async fn test_qwen35_mtp_prefix_cache_hit_skips_empty_mtp_state() {
    let tmp_root = std::env::temp_dir().join(format!(
        "rumlx_c1_qwen35_mtp_prefix_{}",
        std::process::id()
    ));
    let model_dir = tmp_root.join("qwen35_mtp");
    write_synthetic_qwen35_dir(&model_dir, "qwen3_5", 0, false, true, false, false);
    let tokenizer = Arc::new(build_compact_qwen35_tokenizer());

    let build_engine = |prefix_cache_max_bytes: u64| {
        let executor = MlxGpuExecutor::spawn();
        let dir_clone = model_dir.clone();
        let model = executor
            .run(move || {
                Qwen35Model::load_from_path("qwen35-mtp-prefix", &dir_clone, true, true, false)
            })
            .expect("load qwen35 mtp on executor");
        let trace = Arc::new(TraceRegistry::new(model.graph_spec().clone()));
        let entry = ModelEntry {
            id: "qwen35-mtp-prefix".to_string(),
            name: "Qwen3.5 MTP Prefix Synthetic".to_string(),
            path: model_dir.clone(),
            kind: ModelKind::Llm,
            arch: ArchitectureId::Qwen35,
            capabilities: ModelCapabilities {
                chat: true,
                ..Default::default()
            },
            disk_bytes: 0,
            default_params: json!({
                "language_only": true,
                "max_context": 128,
                "mtp_enabled": true,
                "max_concurrent_requests": 1
            }),
        };
        let base_state = Arc::new(WorkerServerState::new(entry, trace));
        let eff = LlmEffectiveParams {
            language_only: true,
            max_context: 128,
            mtp_enabled: true,
            prefill_chunk_size: 64,
            ..LlmEffectiveParams::default()
        };
        Arc::new(LlmEngine::new(
            executor,
            model,
            Arc::clone(&tokenizer),
            eff,
            base_state,
            prefix_cache_max_bytes,
        ))
    };

    let make_req = |messages: Vec<ChatMessage>| ChatGenerationRequest {
        messages,
        raw_images: Vec::new(),
        tools: Vec::new(),
        chat_options: ChatOptions {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
            ..Default::default()
        },
        sampling: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            max_tokens: 4,
            seed: Some(7),
            stop_token_ids: vec![1, 5],
            stop_sequences: Vec::new(),
            ..Default::default()
        },
    };

    async fn run_one(engine: &Arc<LlmEngine>, req: ChatGenerationRequest) -> (String, usize, u64) {
        let mut rx = engine.submit_chat(req).await.expect("submit_chat");
        let mut text = String::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Delta(d) => text.push_str(&d.content_delta),
                GenerationEvent::Finished(s) => {
                    return (text, s.cached_tokens, s.mtp_drafted);
                }
                GenerationEvent::Error(err) => panic!("generation failed: {err}"),
            }
        }
        panic!("stream ended without Finished event");
    }

    let engine_cached = build_engine(8 * 1024 * 1024);
    let engine_uncached = build_engine(0);

    let turn1 = vec![ChatMessage::user("abcdef")];
    let (r1_cached, _, _) = run_one(&engine_cached, make_req(turn1.clone())).await;
    let _ = run_one(&engine_uncached, make_req(turn1)).await;

    let assistant_reply = if !r1_cached.is_empty() {
        r1_cached
    } else {
        "xy".to_string()
    };
    let turn2 = vec![
        ChatMessage::user("abcdef"),
        ChatMessage::assistant(assistant_reply),
        ChatMessage::user("g"),
    ];
    let (r2_cached, r2_cached_tokens, r2_mtp_drafted) =
        run_one(&engine_cached, make_req(turn2.clone())).await;
    let (r2_uncached, _, _) = run_one(&engine_uncached, make_req(turn2)).await;
    assert!(
        r2_cached_tokens > 0,
        "expected Qwen3.5 MTP turn2 to hit generic prefix cache"
    );
    assert_eq!(
        r2_mtp_drafted, 0,
        "prefix cache hit without MTP snapshot must NOT attach empty Qwen35MtpState"
    );
    assert_eq!(
        r2_cached, r2_uncached,
        "Qwen3.5 MTP prefix cache hit output must match uncached output"
    );

    let _ = fs::remove_dir_all(&tmp_root);
}
