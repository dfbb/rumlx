//! Streamed 50-layer Qwen3-VL-32B TextEncoder with double-buffered SSD prefetching
//! and prompt condition embedding LRU cache.
//!
//! Never holds more than 2 single-layer streaming slots (~1.82 GiB) in unified memory,
//! releasing all TextEncoder buffers as soon as the compact `[T, 5120]` BF16 condition
//! embedding is produced and cached.

use std::fs::File;
use std::num::NonZeroUsize;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use half::{bf16, f16};
use lru::LruCache;
use parking_lot::Mutex;
use rumlx_core::TraceRegistry;
use rumlx_metal::{
    GemmEpilogue, MetalBuffer, MetalCommandStream, MetalContext, MetalError, SafetensorsIndex,
    SsdBlockStreamer, cast_f16_to_f32, cast_f32_to_bf16, cast_f32_to_f16, gemm_fp16_mps,
    rms_norm_f32, rope_f32, set_fd_nocache,
};
use tokenizers::Tokenizer;

use crate::config::{FASTH3_TEXT_ENC_LAYERS, VideoGraphNodes};
use crate::modulation::{bytes_to_f16, bytes_to_f32, gemm_bf16_nax_with_weight_offset, view_map};

const QWEN_HIDDEN: usize = 5120;
const QWEN_INTERMEDIATE: usize = 25600;
const QWEN_Q_HEADS: usize = 64;
const QWEN_KV_HEADS: usize = 8;
const QWEN_HEAD_DIM: usize = 128;
const QWEN_Q_DIM: usize = QWEN_Q_HEADS * QWEN_HEAD_DIM; // 8192
const QWEN_KV_DIM: usize = QWEN_KV_HEADS * QWEN_HEAD_DIM; // 1024
const QWEN_ROPE_HALF: usize = QWEN_HEAD_DIM / 2; // 64
const QWEN_RMS_EPS: f32 = 1e-6;
const QWEN_ROPE_THETA: f64 = 5_000_000.0;
const QWEN_PAD_TOKEN_ID: u32 = 151_643;

/// Compact prompt conditioning embedding output from layer 50 of Qwen3-VL-32B.
#[derive(Debug, Clone)]
pub struct TextEmbedding {
    pub tokens: usize,
    pub width: usize,
    pub values: Vec<bf16>,
}

/// Streamed Qwen3-VL-32B TextEncoder with LRU prompt embedding cache.
pub struct Qwen3VlTextEncoder {
    model_dir: PathBuf,
    tokenizer: Option<Tokenizer>,
    cache: Mutex<LruCache<String, Arc<TextEmbedding>>>,
    num_layers: usize,
}

impl Qwen3VlTextEncoder {
    pub fn new(model_dir: impl AsRef<Path>, cache_capacity: usize) -> Result<Self, MetalError> {
        let model_dir = model_dir.as_ref().to_path_buf();
        let tok_path = model_dir.join("tokenizer/tokenizer.json");
        let tokenizer = if tok_path.is_file() {
            Some(Tokenizer::from_file(&tok_path).map_err(|e| {
                MetalError::Streaming(format!(
                    "failed to load tokenizer {}: {e}",
                    tok_path.display()
                ))
            })?)
        } else {
            None
        };

        let cap = NonZeroUsize::new(cache_capacity.max(1)).expect("non-zero cache capacity");
        Ok(Self {
            model_dir,
            tokenizer,
            cache: Mutex::new(LruCache::new(cap)),
            num_layers: FASTH3_TEXT_ENC_LAYERS,
        })
    }

    /// Encodes `prompt` into `[T, 5120]` BF16 hidden states after 50 layers of Qwen3-VL-32B.
    ///
    /// Returns `(embedding, cache_hit)`. On a cache miss, streams all 50 layers through a
    /// 2-slot double-buffered [`SsdBlockStreamer`] and releases all streaming GPU buffers
    /// before returning.
    pub fn encode_prompt(
        &self,
        ctx: &MetalContext,
        prompt: &str,
        trace: &TraceRegistry,
        nodes: &VideoGraphNodes,
        cancel_flag: &AtomicBool,
        mut on_layer_done: impl FnMut(usize, usize),
    ) -> Result<(Arc<TextEmbedding>, bool), MetalError> {
        if let Some(hit) = self.cache.lock().get(prompt).cloned() {
            on_layer_done(self.num_layers, self.num_layers);
            return Ok((hit, true));
        }

        let token_ids = self.tokenize(prompt)?;
        let seq_len = token_ids.len();

        let text_enc_dir = self.model_dir.join("text_encoder");
        let index = Arc::new(SafetensorsIndex::open_dir(&text_enc_dir)?);

        // 1. Sparse embedding lookup: read ONLY the `seq_len` rows from disk (avoids 1.55 GiB table load).
        let init_hidden_f32 = read_sparse_embeddings(&index, &token_ids)?;

        // 2. Precompute 1D split-half RoPE tables [seq_len, 64] (theta = 5_000_000).
        let (rope_cos, rope_sin) = build_qwen_rope_tables(seq_len);
        let rope_cos_buf = ctx.buffer_from_slice(&rope_cos)?;
        let rope_sin_buf = ctx.buffer_from_slice(&rope_sin)?;

        // 3. Allocate reusable activation buffers (all < 20 MiB for typical prompts).
        let mut hidden_f32 = ctx.buffer_from_slice(&init_hidden_f32)?;
        let norm_f32 = ctx.alloc_shared(seq_len * QWEN_HIDDEN * 4)?;
        let norm_lowp = ctx.alloc_shared(seq_len * QWEN_HIDDEN * 2)?;
        let q_raw = ctx.alloc_shared(seq_len * QWEN_Q_DIM * 4)?;
        let k_raw = ctx.alloc_shared(seq_len * QWEN_KV_DIM * 4)?;
        let v_raw = ctx.alloc_shared(seq_len * QWEN_KV_DIM * 4)?;
        let q_rot = ctx.alloc_shared(seq_len * QWEN_Q_DIM * 4)?;
        let k_rot = ctx.alloc_shared(seq_len * QWEN_KV_DIM * 4)?;
        let mut attn_out_lowp = ctx.alloc_shared(seq_len * QWEN_Q_DIM * 2)?;
        let gate_f32 = ctx.alloc_shared(seq_len * QWEN_INTERMEDIATE * 4)?;
        let up_f32 = ctx.alloc_shared(seq_len * QWEN_INTERMEDIATE * 4)?;
        let mut mlp_act_lowp = ctx.alloc_shared(seq_len * QWEN_INTERMEDIATE * 2)?;

        let use_nax = ctx.has_metal4_nax() && ctx.has_nax_library();
        // On M1–M4 without NAX, allocate one reusable F16 weight scratch buffer (~256 MiB max)
        // and one F16 output scratch buffer.
        let mut mps_w_f16 = if !use_nax {
            Some(ctx.alloc_shared(QWEN_INTERMEDIATE * QWEN_HIDDEN * 2)?)
        } else {
            None
        };
        let mps_out_f16 = if !use_nax {
            Some(ctx.alloc_shared(seq_len * QWEN_INTERMEDIATE * 2)?)
        } else {
            None
        };
        let mps_branch_f32 = if !use_nax {
            Some(ctx.alloc_shared(seq_len * QWEN_HIDDEN * 4)?)
        } else {
            None
        };

        // 4. Launch double-buffered single-layer SSD streamer (2 slots ~ 1.82 GiB total).
        let blocks = index.qwen3_vl_text_encoder_blocks(Some(self.num_layers));
        if blocks.len() < self.num_layers {
            return Err(MetalError::Streaming(format!(
                "expected {} Qwen3-VL layers in {}, found {}",
                self.num_layers,
                text_enc_dir.display(),
                blocks.len()
            )));
        }
        let streamer = SsdBlockStreamer::new(ctx, Arc::clone(&index), blocks, 2)?;
        streamer.prefetch(0)?;

        let mut stream = ctx.new_stream()?;
        let mut attn_scratch = vec![0.0f32; seq_len * QWEN_Q_DIM];

        for layer in 0..self.num_layers {
            if cancel_flag.load(Ordering::Acquire) {
                return Err(MetalError::Kernel(
                    "cancelled during TextEncoder streaming".to_string(),
                ));
            }
            let guard = streamer.acquire(layer)?;
            if layer + 1 < self.num_layers {
                streamer.prefetch(layer + 1)?;
            }
            trace.inc_node(nodes.text_layer(layer));

            let prefix = format!("model.language_model.layers.{layer}.");
            let in_norm_w = read_view_f32(&guard, &format!("{prefix}input_layernorm.weight"))?;
            let q_norm_w = read_view_f32(&guard, &format!("{prefix}self_attn.q_norm.weight"))?;
            let k_norm_w = read_view_f32(&guard, &format!("{prefix}self_attn.k_norm.weight"))?;
            let post_norm_w =
                read_view_f32(&guard, &format!("{prefix}post_attention_layernorm.weight"))?;

            let in_norm_buf = ctx.buffer_from_slice(&in_norm_w)?;
            let q_norm_buf = ctx.buffer_from_slice(&q_norm_w)?;
            let k_norm_buf = ctx.buffer_from_slice(&k_norm_w)?;
            let post_norm_buf = ctx.buffer_from_slice(&post_norm_w)?;

            // Input RMSNorm + cast to BF16 (NAX) or F16 (MPS)
            rms_norm_f32(
                &mut stream,
                &hidden_f32,
                Some(&in_norm_buf),
                None,
                &norm_f32,
                seq_len,
                QWEN_HIDDEN,
                QWEN_RMS_EPS,
            )?;
            if use_nax {
                cast_f32_to_bf16(&mut stream, &norm_f32, &norm_lowp, seq_len * QWEN_HIDDEN)?;
            } else {
                cast_f32_to_f16(&mut stream, &norm_f32, &norm_lowp, seq_len * QWEN_HIDDEN)?;
            }

            // Q, K, V projections directly from the streamed slot buffer!
            let q_name = format!("{prefix}self_attn.q_proj.weight");
            let k_name = format!("{prefix}self_attn.k_proj.weight");
            let v_name = format!("{prefix}self_attn.v_proj.weight");
            let o_name = format!("{prefix}self_attn.o_proj.weight");
            let gate_name = format!("{prefix}mlp.gate_proj.weight");
            let up_name = format!("{prefix}mlp.up_proj.weight");
            let down_name = format!("{prefix}mlp.down_proj.weight");

            guard.with_slot(|slot_buf, views, _| -> Result<(), MetalError> {
                let vmap = view_map(views);
                run_streamed_linear(
                    &mut stream,
                    use_nax,
                    &norm_lowp,
                    slot_buf,
                    &vmap,
                    &q_name,
                    &q_raw,
                    seq_len,
                    QWEN_Q_DIM,
                    QWEN_HIDDEN,
                    false,
                    mps_w_f16.as_mut(),
                    mps_out_f16.as_ref(),
                )?;
                run_streamed_linear(
                    &mut stream,
                    use_nax,
                    &norm_lowp,
                    slot_buf,
                    &vmap,
                    &k_name,
                    &k_raw,
                    seq_len,
                    QWEN_KV_DIM,
                    QWEN_HIDDEN,
                    false,
                    mps_w_f16.as_mut(),
                    mps_out_f16.as_ref(),
                )?;
                run_streamed_linear(
                    &mut stream,
                    use_nax,
                    &norm_lowp,
                    slot_buf,
                    &vmap,
                    &v_name,
                    &v_raw,
                    seq_len,
                    QWEN_KV_DIM,
                    QWEN_HIDDEN,
                    false,
                    mps_w_f16.as_mut(),
                    mps_out_f16.as_ref(),
                )?;
                Ok(())
            })?;

            // Per-head QK RMSNorm + 1D split-half RoPE
            rope_f32(
                &mut stream,
                &q_raw,
                Some(&q_norm_buf),
                &rope_cos_buf,
                &rope_sin_buf,
                &q_rot,
                seq_len,
                QWEN_Q_HEADS,
                QWEN_HEAD_DIM,
                QWEN_HEAD_DIM,
                QWEN_RMS_EPS,
            )?;
            rope_f32(
                &mut stream,
                &k_raw,
                Some(&k_norm_buf),
                &rope_cos_buf,
                &rope_sin_buf,
                &k_rot,
                seq_len,
                QWEN_KV_HEADS,
                QWEN_HEAD_DIM,
                QWEN_HEAD_DIM,
                QWEN_RMS_EPS,
            )?;
            stream.sync()?;

            // Causal GQA over prompt tokens on unified memory (sub-millisecond for prompt lengths).
            causal_gqa_f32(
                q_rot.as_slice::<f32>()?,
                k_rot.as_slice::<f32>()?,
                v_raw.as_slice::<f32>()?,
                &mut attn_scratch,
                seq_len,
                QWEN_Q_HEADS,
                QWEN_KV_HEADS,
                QWEN_HEAD_DIM,
            );
            if use_nax {
                let dst = attn_out_lowp.as_mut_slice::<bf16>()?;
                for (d, &s) in dst.iter_mut().zip(attn_scratch.iter()) {
                    *d = bf16::from_f32(s);
                }
            } else {
                let dst = attn_out_lowp.as_mut_slice::<f16>()?;
                for (d, &s) in dst.iter_mut().zip(attn_scratch.iter()) {
                    *d = f16::from_f32(s);
                }
            }

            // O projection + residual add into hidden_f32
            if use_nax {
                guard.with_slot(|slot_buf, views, _| -> Result<(), MetalError> {
                    let vmap = view_map(views);
                    run_streamed_linear(
                        &mut stream,
                        true,
                        &attn_out_lowp,
                        slot_buf,
                        &vmap,
                        &o_name,
                        &hidden_f32,
                        seq_len,
                        QWEN_HIDDEN,
                        QWEN_Q_DIM,
                        true,
                        None,
                        None,
                    )
                })?;
            } else {
                let branch = mps_branch_f32.as_ref().expect("mps_branch_f32");
                guard.with_slot(|slot_buf, views, _| -> Result<(), MetalError> {
                    let vmap = view_map(views);
                    run_streamed_linear(
                        &mut stream,
                        false,
                        &attn_out_lowp,
                        slot_buf,
                        &vmap,
                        &o_name,
                        branch,
                        seq_len,
                        QWEN_HIDDEN,
                        QWEN_Q_DIM,
                        false,
                        mps_w_f16.as_mut(),
                        mps_out_f16.as_ref(),
                    )
                })?;
                stream.sync()?;
                add_inplace_f32(hidden_f32.as_mut_slice::<f32>()?, branch.as_slice::<f32>()?);
            }

            // Post-attention RMSNorm -> MLP gate_proj + up_proj
            rms_norm_f32(
                &mut stream,
                &hidden_f32,
                Some(&post_norm_buf),
                None,
                &norm_f32,
                seq_len,
                QWEN_HIDDEN,
                QWEN_RMS_EPS,
            )?;
            if use_nax {
                cast_f32_to_bf16(&mut stream, &norm_f32, &norm_lowp, seq_len * QWEN_HIDDEN)?;
            } else {
                cast_f32_to_f16(&mut stream, &norm_f32, &norm_lowp, seq_len * QWEN_HIDDEN)?;
            }

            guard.with_slot(|slot_buf, views, _| -> Result<(), MetalError> {
                let vmap = view_map(views);
                run_streamed_linear(
                    &mut stream,
                    use_nax,
                    &norm_lowp,
                    slot_buf,
                    &vmap,
                    &gate_name,
                    &gate_f32,
                    seq_len,
                    QWEN_INTERMEDIATE,
                    QWEN_HIDDEN,
                    false,
                    mps_w_f16.as_mut(),
                    mps_out_f16.as_ref(),
                )?;
                run_streamed_linear(
                    &mut stream,
                    use_nax,
                    &norm_lowp,
                    slot_buf,
                    &vmap,
                    &up_name,
                    &up_f32,
                    seq_len,
                    QWEN_INTERMEDIATE,
                    QWEN_HIDDEN,
                    false,
                    mps_w_f16.as_mut(),
                    mps_out_f16.as_ref(),
                )
            })?;
            stream.sync()?;

            // Fused SwiGLU: silu(gate) * up -> lowp
            let g_slice = gate_f32.as_slice::<f32>()?;
            let u_slice = up_f32.as_slice::<f32>()?;
            if use_nax {
                let dst = mlp_act_lowp.as_mut_slice::<bf16>()?;
                for i in 0..dst.len() {
                    let g = g_slice[i];
                    dst[i] = bf16::from_f32((g / (1.0 + (-g).exp())) * u_slice[i]);
                }
            } else {
                let dst = mlp_act_lowp.as_mut_slice::<f16>()?;
                for i in 0..dst.len() {
                    let g = g_slice[i];
                    dst[i] = f16::from_f32((g / (1.0 + (-g).exp())) * u_slice[i]);
                }
            }

            // MLP down_proj + residual add into hidden_f32
            if use_nax {
                guard.with_slot(|slot_buf, views, _| -> Result<(), MetalError> {
                    let vmap = view_map(views);
                    run_streamed_linear(
                        &mut stream,
                        true,
                        &mlp_act_lowp,
                        slot_buf,
                        &vmap,
                        &down_name,
                        &hidden_f32,
                        seq_len,
                        QWEN_HIDDEN,
                        QWEN_INTERMEDIATE,
                        true,
                        None,
                        None,
                    )
                })?;
                stream.sync()?;
            } else {
                let branch = mps_branch_f32.as_ref().expect("mps_branch_f32");
                guard.with_slot(|slot_buf, views, _| -> Result<(), MetalError> {
                    let vmap = view_map(views);
                    run_streamed_linear(
                        &mut stream,
                        false,
                        &mlp_act_lowp,
                        slot_buf,
                        &vmap,
                        &down_name,
                        branch,
                        seq_len,
                        QWEN_HIDDEN,
                        QWEN_INTERMEDIATE,
                        false,
                        mps_w_f16.as_mut(),
                        mps_out_f16.as_ref(),
                    )
                })?;
                stream.sync()?;
                add_inplace_f32(hidden_f32.as_mut_slice::<f32>()?, branch.as_slice::<f32>()?);
            }

            drop(guard);
            on_layer_done(layer + 1, self.num_layers);
        }

        // Release streamer immediately so all ~1.82 GiB of TextEncoder buffers are freed!
        drop(streamer);

        let final_f32 = hidden_f32.as_slice::<f32>()?;
        let values: Vec<bf16> = final_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let emb = Arc::new(TextEmbedding {
            tokens: seq_len,
            width: QWEN_HIDDEN,
            values,
        });
        self.cache.lock().put(prompt.to_string(), Arc::clone(&emb));
        Ok((emb, false))
    }

    /// Tokenizes a prompt using the checkpoint's Qwen2 BPE tokenizer.
    pub fn tokenize(&self, prompt: &str) -> Result<Vec<u32>, MetalError> {
        if let Some(tok) = &self.tokenizer {
            let enc = tok
                .encode(prompt, false)
                .map_err(|e| MetalError::Streaming(format!("tokenizer encode failed: {e}")))?;
            let mut ids = enc.get_ids().to_vec();
            if ids.is_empty() {
                ids.push(QWEN_PAD_TOKEN_ID);
            }
            Ok(ids)
        } else {
            let mut ids: Vec<u32> = prompt
                .bytes()
                .map(|b| (b as u32) + 1)
                .take(128)
                .collect();
            if ids.is_empty() {
                ids.push(QWEN_PAD_TOKEN_ID);
            }
            Ok(ids)
        }
    }

    pub fn cache_len(&self) -> usize {
        self.cache.lock().len()
    }
}

fn read_sparse_embeddings(
    index: &SafetensorsIndex,
    token_ids: &[u32],
) -> Result<Vec<f32>, MetalError> {
    let entry = index
        .get("model.language_model.embed_tokens.weight")
        .ok_or_else(|| {
            MetalError::Streaming("missing model.language_model.embed_tokens.weight".to_string())
        })?;
    let vocab = *entry.shape.first().unwrap_or(&0);
    let width = *entry.shape.get(1).unwrap_or(&0);
    if width != QWEN_HIDDEN {
        return Err(MetalError::InvalidShape(format!(
            "unexpected embed_tokens width {width}, expected {QWEN_HIDDEN}"
        )));
    }
    let shard_path = &index.shard_paths()[entry.shard_idx];
    let file = File::open(shard_path)?;
    set_fd_nocache(&file);
    let row_bytes = width * 2; // BF16
    let mut row_raw = vec![0u8; row_bytes];
    let mut out = vec![0.0f32; token_ids.len() * width];

    for (pos, &tid) in token_ids.iter().enumerate() {
        let tid_usize = tid as usize;
        if tid_usize >= vocab {
            return Err(MetalError::InvalidShape(format!(
                "token id {tid} out of vocab range {vocab}"
            )));
        }
        let off = entry.file_offset + (tid_usize as u64) * (row_bytes as u64);
        file.read_exact_at(&mut row_raw, off)?;
        let bf16s = bytemuck::cast_slice::<u8, bf16>(&row_raw);
        let dst = &mut out[pos * width..(pos + 1) * width];
        for (d, &s) in dst.iter_mut().zip(bf16s.iter()) {
            *d = s.to_f32();
        }
    }
    Ok(out)
}

fn build_qwen_rope_tables(seq_len: usize) -> (Vec<f32>, Vec<f32>) {
    let mut inv_freq = [0.0f32; QWEN_ROPE_HALF];
    for (i, slot) in inv_freq.iter_mut().enumerate() {
        *slot = (1.0 / QWEN_ROPE_THETA.powf((i * 2) as f64 / QWEN_HEAD_DIM as f64)) as f32;
    }
    let mut cos_tab = vec![0.0f32; seq_len * QWEN_ROPE_HALF];
    let mut sin_tab = vec![0.0f32; seq_len * QWEN_ROPE_HALF];
    for pos in 0..seq_len {
        let p = pos as f32;
        for i in 0..QWEN_ROPE_HALF {
            let angle = p * inv_freq[i];
            cos_tab[pos * QWEN_ROPE_HALF + i] = angle.cos();
            sin_tab[pos * QWEN_ROPE_HALF + i] = angle.sin();
        }
    }
    (cos_tab, sin_tab)
}

fn read_view_f32(
    guard: &rumlx_metal::StreamedBlockGuard,
    name: &str,
) -> Result<Vec<f32>, MetalError> {
    let view = guard
        .tensor(name)
        .ok_or_else(|| MetalError::Streaming(format!("tensor '{name}' missing from block")))?;
    let bytes = guard.copy_tensor_bytes(name)?;
    bytes_to_f32(&bytes, view.dtype, name)
}

#[allow(clippy::too_many_arguments)]
fn run_streamed_linear(
    stream: &mut MetalCommandStream,
    use_nax: bool,
    a_lowp: &MetalBuffer,
    slot_buf: &MetalBuffer,
    vmap: &std::collections::HashMap<&str, &rumlx_metal::StreamedTensorView>,
    weight_name: &str,
    out_f32: &MetalBuffer,
    m: usize,
    n: usize,
    k: usize,
    residual_add: bool,
    mps_w_f16: Option<&mut MetalBuffer>,
    mps_out_f16: Option<&MetalBuffer>,
) -> Result<(), MetalError> {
    let view = vmap
        .get(weight_name)
        .ok_or_else(|| MetalError::Streaming(format!("missing streamed tensor '{weight_name}'")))?;
    if use_nax {
        gemm_bf16_nax_with_weight_offset(
            stream,
            a_lowp,
            slot_buf,
            view.byte_offset,
            out_f32,
            m,
            n,
            k,
            &GemmEpilogue {
                residual_add,
                ..Default::default()
            },
        )
    } else {
        let w_scratch = mps_w_f16.expect("mps_w_f16 scratch");
        let out_scratch = mps_out_f16.expect("mps_out_f16 scratch");
        let raw = &slot_buf.as_bytes()?[view.byte_offset..view.byte_offset + view.byte_len];
        let f16_data = bytes_to_f16(raw, view.dtype, weight_name)?;
        // Synchronize before CPU overwrites the shared FP16 weight staging buffer so no prior
        // uncommitted MPS GEMM can observe overwritten weights (Astra-Sys #6).
        stream.sync()?;
        w_scratch.copy_from_slice(&f16_data)?;
        gemm_fp16_mps(stream, a_lowp, w_scratch, out_scratch, m, n, k, None)?;
        cast_f16_to_f32(stream, out_scratch, out_f32, m * n)?;
        stream.commit()
    }
}

#[allow(clippy::too_many_arguments)]
fn causal_gqa_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    seq_len: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) {
    let group_size = q_heads / kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let q_stride = q_heads * head_dim;
    let kv_stride = kv_heads * head_dim;
    let mut scores = vec![0.0f32; seq_len];

    for qt in 0..seq_len {
        for qh in 0..q_heads {
            let kvh = qh / group_size;
            let q_off = qt * q_stride + qh * head_dim;
            let q_vec = &q[q_off..q_off + head_dim];

            let mut max_sc = f32::NEG_INFINITY;
            for (kt, score_slot) in scores.iter_mut().enumerate().take(qt + 1) {
                let k_off = kt * kv_stride + kvh * head_dim;
                let k_vec = &k[k_off..k_off + head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_vec[d] * k_vec[d];
                }
                let sc = dot * scale;
                *score_slot = sc;
                if sc > max_sc {
                    max_sc = sc;
                }
            }

            let mut sum = 0.0f32;
            for sc in &mut scores[..=qt] {
                let w = (*sc - max_sc).exp();
                *sc = w;
                sum += w;
            }
            let inv_sum = 1.0 / sum;

            let o_vec = &mut out[q_off..q_off + head_dim];
            o_vec.fill(0.0);
            for (kt, &w) in scores[..=qt].iter().enumerate() {
                let prob = w * inv_sum;
                let v_off = kt * kv_stride + kvh * head_dim;
                let v_vec = &v[v_off..v_off + head_dim];
                for d in 0..head_dim {
                    o_vec[d] += prob * v_vec[d];
                }
            }
        }
    }
}

fn add_inplace_f32(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}
