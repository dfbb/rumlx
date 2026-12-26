//! Full-GPU 50-layer Qwen3-VL-32B TextEncoder with:
//! - Lock-free 3-slot 8-thread concurrent `SsdBlockStreamer` + async completion slot release (P0-6)
//! - Full-GPU `causal_gqa_attention_*`, `swiglu_split_*`, `rms_norm_f32_to_*`, `rope_*`, and
//!   GPU BF16->F16 weight cast / `gemm_fp16_to_f32_mps` (ZERO per-layer `stream.sync()`, P0-6)
//! - True [`TextEncoderPolicy::Resident`] mode (loads all 50 layers onto GPU when requested on >=96 GiB, P1-4)
//! - Persistent disk + RAM LRU prompt embedding cache (`data_dir/video_prompt_cache/`, P1-4)
//! - Strict `tokenizer.json` loading (no silent UTF-8 fallback) & `QWEN_MAX_TOKENS` truncation (P2-3)

use std::fs::{self, File};
use std::io::Write;
use std::num::NonZeroUsize;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::UNIX_EPOCH;

use half::{bf16, f16};
use lru::LruCache;
use parking_lot::Mutex;
use rumlx_core::TraceRegistry;
use rumlx_metal::{
    BufferSlice, GemmEpilogue, GemmOutputDtype, MetalBuffer, MetalCommandStream, MetalContext,
    MetalError,
    SafetensorsIndex, SsdBlockStreamer, StorageMode, StreamerConfig, causal_gqa_attention_bf16,
    causal_gqa_attention_f16, gated_residual_f32, gemm_bf16_nax_typed, gemm_bf16_nax_typed_sliced,
    gemm_fp16_mps,
    gemm_fp16_to_f32_mps, rms_norm_f32_to_bf16, rms_norm_f32_to_f16, rope_bf16, rope_f16,
    set_fd_nocache, swiglu_split_bf16, swiglu_split_f16,
};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;
use uuid::Uuid;

use crate::config::{FASTH3_TEXT_ENC_LAYERS, TextEncoderPolicy, VideoGraphNodes};
use crate::modulation::{
    cast_slot_slice_to_f16_gpu, read_tensor_as_bf16,
    read_tensor_as_f16, read_tensor_as_f32, view_map,
};

const QWEN_HIDDEN: usize = 5120;
const QWEN_INTERMEDIATE: usize = 25600;
const QWEN_Q_HEADS: usize = 64;
const QWEN_KV_HEADS: usize = 8;
const QWEN_HEAD_DIM: usize = 128;
const QWEN_Q_DIM: usize = QWEN_Q_HEADS * QWEN_HEAD_DIM; // 8192
const QWEN_KV_DIM: usize = QWEN_KV_HEADS * QWEN_HEAD_DIM; // 1024
const QWEN_RMS_EPS: f32 = 1e-6;
const QWEN_ROPE_THETA: f64 = 5_000_000.0;
const QWEN_PAD_TOKEN_ID: u32 = 151_643;

/// Maximum prompt token length matching `3rd/h3metal/h3metal/pipeline.py:20,83` (P2-3).
pub const QWEN_MAX_TOKENS: usize = 4096;

const PROMPT_CACHE_MAGIC: &[u8; 12] = b"RMLXPROMPT01";

/// Compact prompt conditioning embedding output from layer 50 of Qwen3-VL-32B.
#[derive(Debug, Clone, PartialEq)]
pub struct TextEmbedding {
    pub tokens: usize,
    pub width: usize,
    pub values: Vec<bf16>,
}

struct TextLayerNormsGpu {
    in_norm: MetalBuffer,
    q_norm: MetalBuffer,
    k_norm: MetalBuffer,
    post_norm: MetalBuffer,
}

struct ResidentTextLayer {
    norms: TextLayerNormsGpu,
    w_q: MetalBuffer,
    w_k: MetalBuffer,
    w_v: MetalBuffer,
    w_o: MetalBuffer,
    w_gate: MetalBuffer,
    w_up: MetalBuffer,
    w_down: MetalBuffer,
}

struct ResidentTextWeights {
    use_nax: bool,
    index: Arc<SafetensorsIndex>,
    layers: Vec<ResidentTextLayer>,
}

/// Qwen3-VL-32B TextEncoder supporting both lock-free 3-slot 8-thread SSD streaming and
/// true GPU-resident execution ([`TextEncoderPolicy::Resident`]), backed by RAM LRU +
/// persistent disk prompt caching.
pub struct Qwen3VlTextEncoder {
    model_dir: PathBuf,
    model_fingerprint: String,
    tokenizer: Tokenizer,
    cache: Mutex<LruCache<String, Arc<TextEmbedding>>>,
    disk_cache_dir: Option<PathBuf>,
    policy: TextEncoderPolicy,
    resident: Option<ResidentTextWeights>,
    num_layers: usize,
    max_tokens: usize,
}

impl Qwen3VlTextEncoder {
    /// Creates a streamed Qwen3-VL TextEncoder with in-memory LRU prompt cache.
    /// Returns an error if `tokenizer/tokenizer.json` (or `tokenizer.json`) is missing (P2-3).
    pub fn new(model_dir: impl AsRef<Path>, cache_capacity: usize) -> Result<Self, MetalError> {
        Self::new_inner(
            None,
            model_dir.as_ref(),
            cache_capacity,
            TextEncoderPolicy::StreamedSingleLayer,
            None,
        )
    }

    /// Creates a Qwen3-VL TextEncoder with explicit [`TextEncoderPolicy`] (`StreamedSingleLayer`
    /// or true GPU [`TextEncoderPolicy::Resident`]) and optional persistent disk cache directory
    /// (e.g., `data_dir/video_prompt_cache`, P1-4).
    pub fn with_options(
        ctx: &MetalContext,
        model_dir: impl AsRef<Path>,
        cache_capacity: usize,
        policy: TextEncoderPolicy,
        disk_cache_dir: Option<PathBuf>,
    ) -> Result<Self, MetalError> {
        Self::new_inner(
            Some(ctx),
            model_dir.as_ref(),
            cache_capacity,
            policy,
            disk_cache_dir,
        )
    }

    fn new_inner(
        ctx: Option<&MetalContext>,
        model_dir: &Path,
        cache_capacity: usize,
        policy: TextEncoderPolicy,
        disk_cache_dir: Option<PathBuf>,
    ) -> Result<Self, MetalError> {
        let model_dir = model_dir.to_path_buf();
        let tok_path = resolve_tokenizer_path(&model_dir)?;
        let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
            MetalError::Streaming(format!(
                "failed to load tokenizer {}: {e}",
                tok_path.display()
            ))
        })?;

        if let Some(ref dir) = disk_cache_dir {
            fs::create_dir_all(dir)?;
        }

        let num_layers = FASTH3_TEXT_ENC_LAYERS;
        let model_fingerprint = compute_model_fingerprint(&model_dir);

        let resident = if policy == TextEncoderPolicy::Resident {
            let ctx = ctx.ok_or_else(|| {
                MetalError::Device(
                    "TextEncoderPolicy::Resident requires a MetalContext".to_string(),
                )
            })?;
            Some(load_resident_text_weights(ctx, &model_dir, num_layers)?)
        } else {
            None
        };

        let cap = NonZeroUsize::new(cache_capacity.max(1)).expect("non-zero cache capacity");
        Ok(Self {
            model_dir,
            model_fingerprint,
            tokenizer,
            cache: Mutex::new(LruCache::new(cap)),
            disk_cache_dir,
            policy,
            resident,
            num_layers,
            max_tokens: QWEN_MAX_TOKENS,
        })
    }

    /// Overrides the maximum token truncation cap (defaults to [`QWEN_MAX_TOKENS`]).
    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = max_tokens.max(1);
        self
    }

    pub fn policy(&self) -> TextEncoderPolicy {
        self.policy
    }

    pub fn is_resident(&self) -> bool {
        self.resident.is_some()
    }

    pub fn disk_cache_dir(&self) -> Option<&Path> {
        self.disk_cache_dir.as_deref()
    }

    /// Checks RAM LRU and persistent disk prompt cache without running the model.
    pub fn lookup_cached(&self, prompt: &str) -> Option<Arc<TextEmbedding>> {
        if let Some(hit) = self.cache.lock().get(prompt).cloned() {
            return Some(hit);
        }
        if let Some(ref dir) = self.disk_cache_dir {
            let path = self.disk_cache_path(dir, prompt);
            if let Ok(Some(emb)) = read_disk_prompt_cache(&path) {
                let arc = Arc::new(emb);
                self.cache.lock().put(prompt.to_string(), Arc::clone(&arc));
                return Some(arc);
            }
        }
        None
    }

    /// Inserts an embedding into both the in-memory LRU cache and persistent disk cache (if configured).
    pub fn store_cached(&self, prompt: &str, emb: Arc<TextEmbedding>) -> Result<(), MetalError> {
        if let Some(ref dir) = self.disk_cache_dir {
            let path = self.disk_cache_path(dir, prompt);
            write_disk_prompt_cache(&path, &emb)?;
        }
        self.cache.lock().put(prompt.to_string(), emb);
        Ok(())
    }

    fn disk_cache_path(&self, dir: &Path, prompt: &str) -> PathBuf {
        let mut hasher = Sha256::new();
        hasher.update(self.model_fingerprint.as_bytes());
        hasher.update(b"\0");
        hasher.update((self.num_layers as u64).to_le_bytes());
        hasher.update(b"\0");
        hasher.update((self.max_tokens as u64).to_le_bytes());
        hasher.update(b"\0");
        hasher.update(prompt.as_bytes());
        let key = hex::encode(hasher.finalize());
        dir.join(format!("{key}.bin"))
    }

    /// Encodes `prompt` into `[T, 5120]` BF16 hidden states after 50 layers of Qwen3-VL-32B.
    ///
    /// Returns `(embedding, cache_hit)`.
    /// - Checks RAM LRU -> persistent disk cache (`0 ms` GPU skip on warm/cross-restart hits).
    /// - On miss: runs all 50 layers on GPU via either [`TextEncoderPolicy::Resident`] or
    ///   lock-free 3-slot 8-thread `SsdBlockStreamer` with async GPU completion slot release
    ///   and ZERO per-layer `stream.sync()`.
    pub fn encode_prompt(
        &self,
        ctx: &MetalContext,
        prompt: &str,
        trace: &TraceRegistry,
        nodes: &VideoGraphNodes,
        cancel_flag: &AtomicBool,
        mut on_layer_done: impl FnMut(usize, usize),
    ) -> Result<(Arc<TextEmbedding>, bool), MetalError> {
        if let Some(hit) = self.lookup_cached(prompt) {
            on_layer_done(self.num_layers, self.num_layers);
            return Ok((hit, true));
        }

        let token_ids = self.tokenize(prompt)?;
        let seq_len = token_ids.len();

        let index = if let Some(ref res) = self.resident {
            Arc::clone(&res.index)
        } else {
            Arc::new(SafetensorsIndex::open_dir(&self.model_dir.join("text_encoder"))?)
        };

        // 1. Sparse embedding lookup: read ONLY the `seq_len` rows from disk (avoids 1.55 GiB load).
        let init_hidden_f32 = read_sparse_embeddings(&index, &token_ids)?;

        // 2. Precompute 1D split-half RoPE tables [seq_len, 64] (theta = 5_000_000).
        let (rope_cos, rope_sin) = build_qwen_rope_tables(seq_len);
        let rope_cos_buf = ctx.buffer_from_slice(&rope_cos)?;
        let rope_sin_buf = ctx.buffer_from_slice(&rope_sin)?;

        // 3. Acquire reusable GPU activation buffers from `MetalBufferPool`!
        let pool = ctx.buffer_pool();
        let mut hidden_f32 = pool.acquire_pooled(seq_len * QWEN_HIDDEN * 4, StorageMode::Shared)?;
        hidden_f32.copy_from_slice(&init_hidden_f32)?;

        let norm_lowp = pool.acquire_pooled(seq_len * QWEN_HIDDEN * 2, StorageMode::Private)?;
        let q_raw_lowp = pool.acquire_pooled(seq_len * QWEN_Q_DIM * 2, StorageMode::Private)?;
        let k_raw_lowp = pool.acquire_pooled(seq_len * QWEN_KV_DIM * 2, StorageMode::Private)?;
        let v_raw_lowp = pool.acquire_pooled(seq_len * QWEN_KV_DIM * 2, StorageMode::Private)?;
        let q_rot_lowp = pool.acquire_pooled(seq_len * QWEN_Q_DIM * 2, StorageMode::Private)?;
        let k_rot_lowp = pool.acquire_pooled(seq_len * QWEN_KV_DIM * 2, StorageMode::Private)?;
        let attn_out_lowp = pool.acquire_pooled(seq_len * QWEN_Q_DIM * 2, StorageMode::Private)?;
        let gate_lowp = pool.acquire_pooled(seq_len * QWEN_INTERMEDIATE * 2, StorageMode::Private)?;
        let up_lowp = pool.acquire_pooled(seq_len * QWEN_INTERMEDIATE * 2, StorageMode::Private)?;
        let mlp_act_lowp =
            pool.acquire_pooled(seq_len * QWEN_INTERMEDIATE * 2, StorageMode::Private)?;

        let use_nax = self
            .resident
            .as_ref()
            .map(|r| r.use_nax)
            .unwrap_or_else(|| ctx.has_metal4_nax() && ctx.has_nax_library());
        let branch_f32 = if !use_nax {
            Some(pool.acquire_pooled(seq_len * QWEN_HIDDEN * 4, StorageMode::Private)?)
        } else {
            None
        };
        // Acquire streamed MPS weight scratch BEFORE `stream` so early cancellation / `?` return
        // always drops (and GPU-syncs) `stream` before returning `mps_w_f16` to `MetalBufferPool`.
        let mut mps_w_f16 = if self.resident.is_none() && !use_nax {
            Some(pool.acquire_pooled(QWEN_INTERMEDIATE * QWEN_HIDDEN * 2, StorageMode::Shared)?)
        } else {
            None
        };

        let attn_scale = 1.0f32 / (QWEN_HEAD_DIM as f32).sqrt();
        let mut stream = ctx.new_stream()?;

        if let Some(ref res) = self.resident {
            // TRUE RESIDENT PATH (P1-4): ZERO disk streaming, ZERO per-layer sync!
            for (layer, lw) in res.layers.iter().enumerate() {
                if cancel_flag.load(Ordering::Acquire) {
                    return Err(MetalError::Kernel(
                        "cancelled during resident TextEncoder execution".to_string(),
                    ));
                }
                trace.inc_node(nodes.text_layer(layer));

                if use_nax {
                    rms_norm_f32_to_bf16(
                        &mut stream,
                        &hidden_f32,
                        Some(&lw.norms.in_norm),
                        None,
                        &norm_lowp,
                        seq_len,
                        QWEN_HIDDEN,
                        QWEN_RMS_EPS,
                    )?;
                    let plain = GemmEpilogue::default();
                    gemm_bf16_nax_typed(
                        &mut stream,
                        &norm_lowp,
                        &lw.w_q,
                        &q_raw_lowp,
                        GemmOutputDtype::Bf16,
                        seq_len,
                        QWEN_Q_DIM,
                        QWEN_HIDDEN,
                        &plain,
                    )?;
                    gemm_bf16_nax_typed(
                        &mut stream,
                        &norm_lowp,
                        &lw.w_k,
                        &k_raw_lowp,
                        GemmOutputDtype::Bf16,
                        seq_len,
                        QWEN_KV_DIM,
                        QWEN_HIDDEN,
                        &plain,
                    )?;
                    gemm_bf16_nax_typed(
                        &mut stream,
                        &norm_lowp,
                        &lw.w_v,
                        &v_raw_lowp,
                        GemmOutputDtype::Bf16,
                        seq_len,
                        QWEN_KV_DIM,
                        QWEN_HIDDEN,
                        &plain,
                    )?;
                    rope_bf16(
                        &mut stream,
                        &q_raw_lowp,
                        Some(&lw.norms.q_norm),
                        &rope_cos_buf,
                        &rope_sin_buf,
                        &q_rot_lowp,
                        seq_len,
                        QWEN_Q_HEADS,
                        QWEN_HEAD_DIM,
                        QWEN_HEAD_DIM,
                        QWEN_RMS_EPS,
                    )?;
                    rope_bf16(
                        &mut stream,
                        &k_raw_lowp,
                        Some(&lw.norms.k_norm),
                        &rope_cos_buf,
                        &rope_sin_buf,
                        &k_rot_lowp,
                        seq_len,
                        QWEN_KV_HEADS,
                        QWEN_HEAD_DIM,
                        QWEN_HEAD_DIM,
                        QWEN_RMS_EPS,
                    )?;
                    causal_gqa_attention_bf16(
                        &mut stream,
                        &q_rot_lowp,
                        &k_rot_lowp,
                        &v_raw_lowp,
                        &attn_out_lowp,
                        seq_len,
                        QWEN_Q_HEADS,
                        QWEN_KV_HEADS,
                        QWEN_HEAD_DIM,
                        attn_scale,
                    )?;
                    let res_epi = GemmEpilogue {
                        residual_add: true,
                        ..Default::default()
                    };
                    gemm_bf16_nax_typed(
                        &mut stream,
                        &attn_out_lowp,
                        &lw.w_o,
                        &hidden_f32,
                        GemmOutputDtype::F32,
                        seq_len,
                        QWEN_HIDDEN,
                        QWEN_Q_DIM,
                        &res_epi,
                    )?;
                    rms_norm_f32_to_bf16(
                        &mut stream,
                        &hidden_f32,
                        Some(&lw.norms.post_norm),
                        None,
                        &norm_lowp,
                        seq_len,
                        QWEN_HIDDEN,
                        QWEN_RMS_EPS,
                    )?;
                    gemm_bf16_nax_typed(
                        &mut stream,
                        &norm_lowp,
                        &lw.w_gate,
                        &gate_lowp,
                        GemmOutputDtype::Bf16,
                        seq_len,
                        QWEN_INTERMEDIATE,
                        QWEN_HIDDEN,
                        &plain,
                    )?;
                    gemm_bf16_nax_typed(
                        &mut stream,
                        &norm_lowp,
                        &lw.w_up,
                        &up_lowp,
                        GemmOutputDtype::Bf16,
                        seq_len,
                        QWEN_INTERMEDIATE,
                        QWEN_HIDDEN,
                        &plain,
                    )?;
                    swiglu_split_bf16(
                        &mut stream,
                        &gate_lowp,
                        &up_lowp,
                        &mlp_act_lowp,
                        seq_len * QWEN_INTERMEDIATE,
                    )?;
                    gemm_bf16_nax_typed(
                        &mut stream,
                        &mlp_act_lowp,
                        &lw.w_down,
                        &hidden_f32,
                        GemmOutputDtype::F32,
                        seq_len,
                        QWEN_HIDDEN,
                        QWEN_INTERMEDIATE,
                        &res_epi,
                    )?;
                } else {
                    let branch = branch_f32.as_ref().expect("branch_f32");
                    rms_norm_f32_to_f16(
                        &mut stream,
                        &hidden_f32,
                        Some(&lw.norms.in_norm),
                        None,
                        &norm_lowp,
                        seq_len,
                        QWEN_HIDDEN,
                        QWEN_RMS_EPS,
                    )?;
                    gemm_fp16_mps(
                        &mut stream,
                        &norm_lowp,
                        &lw.w_q,
                        &q_raw_lowp,
                        seq_len,
                        QWEN_Q_DIM,
                        QWEN_HIDDEN,
                        None,
                    )?;
                    gemm_fp16_mps(
                        &mut stream,
                        &norm_lowp,
                        &lw.w_k,
                        &k_raw_lowp,
                        seq_len,
                        QWEN_KV_DIM,
                        QWEN_HIDDEN,
                        None,
                    )?;
                    gemm_fp16_mps(
                        &mut stream,
                        &norm_lowp,
                        &lw.w_v,
                        &v_raw_lowp,
                        seq_len,
                        QWEN_KV_DIM,
                        QWEN_HIDDEN,
                        None,
                    )?;
                    rope_f16(
                        &mut stream,
                        &q_raw_lowp,
                        Some(&lw.norms.q_norm),
                        &rope_cos_buf,
                        &rope_sin_buf,
                        &q_rot_lowp,
                        seq_len,
                        QWEN_Q_HEADS,
                        QWEN_HEAD_DIM,
                        QWEN_HEAD_DIM,
                        QWEN_RMS_EPS,
                    )?;
                    rope_f16(
                        &mut stream,
                        &k_raw_lowp,
                        Some(&lw.norms.k_norm),
                        &rope_cos_buf,
                        &rope_sin_buf,
                        &k_rot_lowp,
                        seq_len,
                        QWEN_KV_HEADS,
                        QWEN_HEAD_DIM,
                        QWEN_HEAD_DIM,
                        QWEN_RMS_EPS,
                    )?;
                    causal_gqa_attention_f16(
                        &mut stream,
                        &q_rot_lowp,
                        &k_rot_lowp,
                        &v_raw_lowp,
                        &attn_out_lowp,
                        seq_len,
                        QWEN_Q_HEADS,
                        QWEN_KV_HEADS,
                        QWEN_HEAD_DIM,
                        attn_scale,
                    )?;
                    gemm_fp16_to_f32_mps(
                        &mut stream,
                        &attn_out_lowp,
                        &lw.w_o,
                        branch,
                        seq_len,
                        QWEN_HIDDEN,
                        QWEN_Q_DIM,
                        None,
                    )?;
                    gated_residual_f32(
                        &mut stream,
                        &hidden_f32,
                        branch,
                        None,
                        None,
                        0,
                        1.0,
                        seq_len,
                        QWEN_HIDDEN,
                    )?;
                    rms_norm_f32_to_f16(
                        &mut stream,
                        &hidden_f32,
                        Some(&lw.norms.post_norm),
                        None,
                        &norm_lowp,
                        seq_len,
                        QWEN_HIDDEN,
                        QWEN_RMS_EPS,
                    )?;
                    gemm_fp16_mps(
                        &mut stream,
                        &norm_lowp,
                        &lw.w_gate,
                        &gate_lowp,
                        seq_len,
                        QWEN_INTERMEDIATE,
                        QWEN_HIDDEN,
                        None,
                    )?;
                    gemm_fp16_mps(
                        &mut stream,
                        &norm_lowp,
                        &lw.w_up,
                        &up_lowp,
                        seq_len,
                        QWEN_INTERMEDIATE,
                        QWEN_HIDDEN,
                        None,
                    )?;
                    swiglu_split_f16(
                        &mut stream,
                        &gate_lowp,
                        &up_lowp,
                        &mlp_act_lowp,
                        seq_len * QWEN_INTERMEDIATE,
                    )?;
                    gemm_fp16_to_f32_mps(
                        &mut stream,
                        &mlp_act_lowp,
                        &lw.w_down,
                        branch,
                        seq_len,
                        QWEN_HIDDEN,
                        QWEN_INTERMEDIATE,
                        None,
                    )?;
                    gated_residual_f32(
                        &mut stream,
                        &hidden_f32,
                        branch,
                        None,
                        None,
                        0,
                        1.0,
                        seq_len,
                        QWEN_HIDDEN,
                    )?;
                }

                if (layer + 1) % 5 == 0 {
                    stream.commit()?;
                }
                on_layer_done(layer + 1, self.num_layers);
            }
            stream.sync()?;
        } else {
            // STREAMED PATH (P0-6): Lock-free 3-slot 8-thread concurrent `pread` + async GPU completion
            // slot release + preloaded tiny 1D norms (~2.09 MiB) -> ZERO per-layer `stream.sync()`!
            let all_norms = preload_text_encoder_norms(ctx, &index, self.num_layers)?;

            let blocks = index.qwen3_vl_text_encoder_blocks(Some(self.num_layers));
            if blocks.len() < self.num_layers {
                return Err(MetalError::Streaming(format!(
                    "expected {} Qwen3-VL layers in {}, found {}",
                    self.num_layers,
                    self.model_dir.join("text_encoder").display(),
                    blocks.len()
                )));
            }
            let streamer =
                SsdBlockStreamer::with_config(ctx, Arc::clone(&index), blocks, StreamerConfig::default())?;
            streamer.prefetch(0)?;
            if self.num_layers > 1 {
                streamer.prefetch(1)?;
            }

            for (layer, norms) in all_norms.iter().enumerate().take(self.num_layers) {
                if cancel_flag.load(Ordering::Acquire) {
                    return Err(MetalError::Kernel(
                        "cancelled during TextEncoder streaming".to_string(),
                    ));
                }
                let guard = streamer.acquire(layer)?;
                if layer + 1 < self.num_layers {
                    streamer.prefetch(layer + 1)?;
                }
                if layer + 2 < self.num_layers {
                    streamer.prefetch(layer + 2)?;
                }
                trace.inc_node(nodes.text_layer(layer));

                let prefix = format!("model.language_model.layers.{layer}.");
                let q_name = format!("{prefix}self_attn.q_proj.weight");
                let k_name = format!("{prefix}self_attn.k_proj.weight");
                let v_name = format!("{prefix}self_attn.v_proj.weight");
                let o_name = format!("{prefix}self_attn.o_proj.weight");
                let gate_name = format!("{prefix}mlp.gate_proj.weight");
                let up_name = format!("{prefix}mlp.up_proj.weight");
                let down_name = format!("{prefix}mlp.down_proj.weight");

                let slot_buf = guard.buffer();
                let vmap = view_map(guard.tensors());

                // 1. Input RMSNorm -> lowp (BF16 on NAX, F16 on MPS)
                if use_nax {
                    rms_norm_f32_to_bf16(
                        &mut stream,
                        &hidden_f32,
                        Some(&norms.in_norm),
                        None,
                        &norm_lowp,
                        seq_len,
                        QWEN_HIDDEN,
                        QWEN_RMS_EPS,
                    )?;
                } else {
                    rms_norm_f32_to_f16(
                        &mut stream,
                        &hidden_f32,
                        Some(&norms.in_norm),
                        None,
                        &norm_lowp,
                        seq_len,
                        QWEN_HIDDEN,
                        QWEN_RMS_EPS,
                    )?;
                }

                // 2. Q, K, V projections directly from lock-free streamed slot buffer
                run_streamed_linear_lowp(
                    &mut stream,
                    use_nax,
                    &norm_lowp,
                    slot_buf,
                    &vmap,
                    &q_name,
                    &q_raw_lowp,
                    seq_len,
                    QWEN_Q_DIM,
                    QWEN_HIDDEN,
                    mps_w_f16.as_deref_mut(),
                )?;
                run_streamed_linear_lowp(
                    &mut stream,
                    use_nax,
                    &norm_lowp,
                    slot_buf,
                    &vmap,
                    &k_name,
                    &k_raw_lowp,
                    seq_len,
                    QWEN_KV_DIM,
                    QWEN_HIDDEN,
                    mps_w_f16.as_deref_mut(),
                )?;
                run_streamed_linear_lowp(
                    &mut stream,
                    use_nax,
                    &norm_lowp,
                    slot_buf,
                    &vmap,
                    &v_name,
                    &v_raw_lowp,
                    seq_len,
                    QWEN_KV_DIM,
                    QWEN_HIDDEN,
                    mps_w_f16.as_deref_mut(),
                )?;

                // 3. Per-head QK RMSNorm + 1D RoPE + Full-GPU Causal GQA (ZERO CPU sync!)
                if use_nax {
                    rope_bf16(
                        &mut stream,
                        &q_raw_lowp,
                        Some(&norms.q_norm),
                        &rope_cos_buf,
                        &rope_sin_buf,
                        &q_rot_lowp,
                        seq_len,
                        QWEN_Q_HEADS,
                        QWEN_HEAD_DIM,
                        QWEN_HEAD_DIM,
                        QWEN_RMS_EPS,
                    )?;
                    rope_bf16(
                        &mut stream,
                        &k_raw_lowp,
                        Some(&norms.k_norm),
                        &rope_cos_buf,
                        &rope_sin_buf,
                        &k_rot_lowp,
                        seq_len,
                        QWEN_KV_HEADS,
                        QWEN_HEAD_DIM,
                        QWEN_HEAD_DIM,
                        QWEN_RMS_EPS,
                    )?;
                    causal_gqa_attention_bf16(
                        &mut stream,
                        &q_rot_lowp,
                        &k_rot_lowp,
                        &v_raw_lowp,
                        &attn_out_lowp,
                        seq_len,
                        QWEN_Q_HEADS,
                        QWEN_KV_HEADS,
                        QWEN_HEAD_DIM,
                        attn_scale,
                    )?;
                } else {
                    rope_f16(
                        &mut stream,
                        &q_raw_lowp,
                        Some(&norms.q_norm),
                        &rope_cos_buf,
                        &rope_sin_buf,
                        &q_rot_lowp,
                        seq_len,
                        QWEN_Q_HEADS,
                        QWEN_HEAD_DIM,
                        QWEN_HEAD_DIM,
                        QWEN_RMS_EPS,
                    )?;
                    rope_f16(
                        &mut stream,
                        &k_raw_lowp,
                        Some(&norms.k_norm),
                        &rope_cos_buf,
                        &rope_sin_buf,
                        &k_rot_lowp,
                        seq_len,
                        QWEN_KV_HEADS,
                        QWEN_HEAD_DIM,
                        QWEN_HEAD_DIM,
                        QWEN_RMS_EPS,
                    )?;
                    causal_gqa_attention_f16(
                        &mut stream,
                        &q_rot_lowp,
                        &k_rot_lowp,
                        &v_raw_lowp,
                        &attn_out_lowp,
                        seq_len,
                        QWEN_Q_HEADS,
                        QWEN_KV_HEADS,
                        QWEN_HEAD_DIM,
                        attn_scale,
                    )?;
                }

                // 4. O projection + GPU residual add into `hidden_f32`
                run_streamed_linear_residual_f32(
                    &mut stream,
                    use_nax,
                    &attn_out_lowp,
                    slot_buf,
                    &vmap,
                    &o_name,
                    &hidden_f32,
                    seq_len,
                    QWEN_HIDDEN,
                    QWEN_Q_DIM,
                    mps_w_f16.as_deref_mut(),
                    branch_f32.as_deref(),
                )?;

                // 5. Post-attention RMSNorm -> MLP gate_proj + up_proj -> GPU SwiGLU -> down_proj + residual
                if use_nax {
                    rms_norm_f32_to_bf16(
                        &mut stream,
                        &hidden_f32,
                        Some(&norms.post_norm),
                        None,
                        &norm_lowp,
                        seq_len,
                        QWEN_HIDDEN,
                        QWEN_RMS_EPS,
                    )?;
                } else {
                    rms_norm_f32_to_f16(
                        &mut stream,
                        &hidden_f32,
                        Some(&norms.post_norm),
                        None,
                        &norm_lowp,
                        seq_len,
                        QWEN_HIDDEN,
                        QWEN_RMS_EPS,
                    )?;
                }

                run_streamed_linear_lowp(
                    &mut stream,
                    use_nax,
                    &norm_lowp,
                    slot_buf,
                    &vmap,
                    &gate_name,
                    &gate_lowp,
                    seq_len,
                    QWEN_INTERMEDIATE,
                    QWEN_HIDDEN,
                    mps_w_f16.as_deref_mut(),
                )?;
                run_streamed_linear_lowp(
                    &mut stream,
                    use_nax,
                    &norm_lowp,
                    slot_buf,
                    &vmap,
                    &up_name,
                    &up_lowp,
                    seq_len,
                    QWEN_INTERMEDIATE,
                    QWEN_HIDDEN,
                    mps_w_f16.as_deref_mut(),
                )?;

                if use_nax {
                    swiglu_split_bf16(
                        &mut stream,
                        &gate_lowp,
                        &up_lowp,
                        &mlp_act_lowp,
                        seq_len * QWEN_INTERMEDIATE,
                    )?;
                } else {
                    swiglu_split_f16(
                        &mut stream,
                        &gate_lowp,
                        &up_lowp,
                        &mlp_act_lowp,
                        seq_len * QWEN_INTERMEDIATE,
                    )?;
                }

                run_streamed_linear_residual_f32(
                    &mut stream,
                    use_nax,
                    &mlp_act_lowp,
                    slot_buf,
                    &vmap,
                    &down_name,
                    &hidden_f32,
                    seq_len,
                    QWEN_HIDDEN,
                    QWEN_INTERMEDIATE,
                    mps_w_f16.as_deref_mut(),
                    branch_f32.as_deref(),
                )?;

                // Release slot asynchronously via Metal completion handler (ZERO `stream.sync()`!).
                guard.release_after_stream(&mut stream, true)?;
                on_layer_done(layer + 1, self.num_layers);
            }

            // Single final sync after all 50 layers complete; then release streaming ring slots!
            stream.sync()?;
            streamer.mark_idle_slots_volatile();
            drop(streamer);
        }

        let final_f32 = hidden_f32.as_slice::<f32>()?;
        let values: Vec<bf16> = final_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let emb = Arc::new(TextEmbedding {
            tokens: seq_len,
            width: QWEN_HIDDEN,
            values,
        });
        if let Err(err) = self.store_cached(prompt, Arc::clone(&emb)) {
            tracing::warn!(error = %err, "failed to persist prompt embedding to disk cache");
            self.cache.lock().put(prompt.to_string(), Arc::clone(&emb));
        }
        Ok((emb, false))
    }

    /// Tokenizes a prompt using the checkpoint's Qwen2 BPE tokenizer with `max_tokens` truncation (P2-3).
    pub fn tokenize(&self, prompt: &str) -> Result<Vec<u32>, MetalError> {
        let enc = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| MetalError::Streaming(format!("tokenizer encode failed: {e}")))?;
        let mut ids = enc.get_ids().to_vec();
        if ids.len() > self.max_tokens {
            ids.truncate(self.max_tokens);
        }
        if ids.is_empty() {
            ids.push(QWEN_PAD_TOKEN_ID);
        }
        Ok(ids)
    }

    pub fn cache_len(&self) -> usize {
        self.cache.lock().len()
    }
}

fn resolve_tokenizer_path(model_dir: &Path) -> Result<PathBuf, MetalError> {
    let nested = model_dir.join("tokenizer/tokenizer.json");
    if nested.is_file() {
        return Ok(nested);
    }
    let root = model_dir.join("tokenizer.json");
    if root.is_file() {
        return Ok(root);
    }
    Err(MetalError::Streaming(format!(
        "missing required tokenizer.json (checked {} and {}); refusing silent UTF-8 fallback",
        nested.display(),
        root.display()
    )))
}

fn compute_model_fingerprint(model_dir: &Path) -> String {
    let mut hasher = Sha256::new();
    let canon = fs::canonicalize(model_dir).unwrap_or_else(|_| model_dir.to_path_buf());
    hasher.update(canon.to_string_lossy().as_bytes());
    let te_dir = model_dir.join("text_encoder");
    if let Ok(entries) = fs::read_dir(&te_dir) {
        let mut shards: Vec<(String, u64, u64)> = entries
            .filter_map(Result::ok)
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                let meta = e.metadata().ok();
                let len = meta.as_ref().map(|m| m.len()).unwrap_or(0);
                let mtime = meta
                    .and_then(|m| m.modified().ok())
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                (name, len, mtime)
            })
            .collect();
        shards.sort();
        for (name, len, mtime) in shards {
            hasher.update(name.as_bytes());
            hasher.update(len.to_le_bytes());
            hasher.update(mtime.to_le_bytes());
        }
    }
    hex::encode(hasher.finalize())
}

fn write_disk_prompt_cache(path: &Path, emb: &TextEmbedding) -> Result<(), MetalError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = path.with_extension(format!("tmp-{}", Uuid::new_v4()));
    let mut file = File::create(&tmp_path)?;
    file.write_all(PROMPT_CACHE_MAGIC)?;
    file.write_all(&(emb.tokens as u32).to_le_bytes())?;
    file.write_all(&(emb.width as u32).to_le_bytes())?;
    let payload: &[u8] = bytemuck::cast_slice(&emb.values);
    file.write_all(&(payload.len() as u64).to_le_bytes())?;
    file.write_all(payload)?;
    file.sync_all()?;
    drop(file);
    fs::rename(&tmp_path, path)?;
    Ok(())
}

fn read_disk_prompt_cache(path: &Path) -> Result<Option<TextEmbedding>, MetalError> {
    if !path.is_file() {
        return Ok(None);
    }
    let bytes = fs::read(path)?;
    let header_len = PROMPT_CACHE_MAGIC.len() + 4 + 4 + 8;
    if bytes.len() < header_len || &bytes[..12] != PROMPT_CACHE_MAGIC {
        return Ok(None);
    }
    let tokens = u32::from_le_bytes(bytes[12..16].try_into().expect("4 bytes")) as usize;
    let width = u32::from_le_bytes(bytes[16..20].try_into().expect("4 bytes")) as usize;
    let payload_len = u64::from_le_bytes(bytes[20..28].try_into().expect("8 bytes")) as usize;
    if tokens == 0
        || width == 0
        || payload_len != tokens * width * std::mem::size_of::<bf16>()
        || bytes.len() != header_len + payload_len
    {
        return Ok(None);
    }
    let values = bytemuck::cast_slice::<u8, bf16>(&bytes[header_len..]).to_vec();
    Ok(Some(TextEmbedding {
        tokens,
        width,
        values,
    }))
}

fn preload_text_encoder_norms(
    ctx: &MetalContext,
    index: &SafetensorsIndex,
    num_layers: usize,
) -> Result<Vec<TextLayerNormsGpu>, MetalError> {
    let mut norms = Vec::with_capacity(num_layers);
    for layer in 0..num_layers {
        let prefix = format!("model.language_model.layers.{layer}.");
        norms.push(TextLayerNormsGpu {
            in_norm: ctx.buffer_from_slice(&read_tensor_as_f32(
                index,
                &format!("{prefix}input_layernorm.weight"),
            )?)?,
            q_norm: ctx.buffer_from_slice(&read_tensor_as_f32(
                index,
                &format!("{prefix}self_attn.q_norm.weight"),
            )?)?,
            k_norm: ctx.buffer_from_slice(&read_tensor_as_f32(
                index,
                &format!("{prefix}self_attn.k_norm.weight"),
            )?)?,
            post_norm: ctx.buffer_from_slice(&read_tensor_as_f32(
                index,
                &format!("{prefix}post_attention_layernorm.weight"),
            )?)?,
        });
    }
    Ok(norms)
}

fn load_resident_text_weights(
    ctx: &MetalContext,
    model_dir: &Path,
    num_layers: usize,
) -> Result<ResidentTextWeights, MetalError> {
    let text_enc_dir = model_dir.join("text_encoder");
    let index = Arc::new(SafetensorsIndex::open_dir(&text_enc_dir)?);
    let use_nax = ctx.has_metal4_nax() && ctx.has_nax_library();

    let load_w = |name: &str| -> Result<MetalBuffer, MetalError> {
        if use_nax {
            ctx.buffer_from_slice(&read_tensor_as_bf16(&index, name)?)
        } else {
            ctx.buffer_from_slice(&read_tensor_as_f16(&index, name)?)
        }
    };

    let all_norms = preload_text_encoder_norms(ctx, &index, num_layers)?;
    let mut layers = Vec::with_capacity(num_layers);
    for (layer, norms) in all_norms.into_iter().enumerate() {
        let p = format!("model.language_model.layers.{layer}.");
        layers.push(ResidentTextLayer {
            norms,
            w_q: load_w(&format!("{p}self_attn.q_proj.weight"))?,
            w_k: load_w(&format!("{p}self_attn.k_proj.weight"))?,
            w_v: load_w(&format!("{p}self_attn.v_proj.weight"))?,
            w_o: load_w(&format!("{p}self_attn.o_proj.weight"))?,
            w_gate: load_w(&format!("{p}mlp.gate_proj.weight"))?,
            w_up: load_w(&format!("{p}mlp.up_proj.weight"))?,
            w_down: load_w(&format!("{p}mlp.down_proj.weight"))?,
        });
    }
    tracing::info!(
        layers = layers.len(),
        use_nax,
        "loaded GPU-resident Qwen3-VL-32B TextEncoder weights"
    );
    Ok(ResidentTextWeights {
        use_nax,
        index,
        layers,
    })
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
    build_qwen_rope_tables_with_dim(seq_len, QWEN_HEAD_DIM)
}

fn build_qwen_rope_tables_with_dim(seq_len: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut inv_freq = vec![0.0f32; half];
    for (i, slot) in inv_freq.iter_mut().enumerate() {
        *slot = (1.0 / QWEN_ROPE_THETA.powf((i * 2) as f64 / head_dim as f64)) as f32;
    }
    let mut cos_tab = vec![0.0f32; seq_len * half];
    let mut sin_tab = vec![0.0f32; seq_len * half];
    for pos in 0..seq_len {
        let p = pos as f32;
        for i in 0..half {
            let angle = p * inv_freq[i];
            cos_tab[pos * half + i] = angle.cos();
            sin_tab[pos * half + i] = angle.sin();
        }
    }
    (cos_tab, sin_tab)
}

#[allow(clippy::too_many_arguments)]
fn run_streamed_linear_lowp(
    stream: &mut MetalCommandStream,
    use_nax: bool,
    a_lowp: &MetalBuffer,
    slot_buf: &MetalBuffer,
    vmap: &std::collections::HashMap<&str, &rumlx_metal::StreamedTensorView>,
    weight_name: &str,
    out_lowp: &MetalBuffer,
    m: usize,
    n: usize,
    k: usize,
    mps_w_f16: Option<&mut MetalBuffer>,
) -> Result<(), MetalError> {
    let view = vmap
        .get(weight_name)
        .ok_or_else(|| MetalError::Streaming(format!("missing streamed tensor '{weight_name}'")))?;
    if use_nax {
        gemm_bf16_nax_typed_sliced(
            stream,
            BufferSlice::whole(a_lowp),
            BufferSlice::offset(slot_buf, view.byte_offset),
            out_lowp,
            GemmOutputDtype::Bf16,
            m,
            n,
            k,
            &GemmEpilogue::default(),
        )
    } else {
        let w_scratch = mps_w_f16.expect("mps_w_f16 scratch");
        cast_slot_slice_to_f16_gpu(
            stream,
            slot_buf,
            view.byte_offset,
            view.byte_len,
            view.dtype,
            w_scratch,
            n * k,
            weight_name,
        )?;
        gemm_fp16_mps(stream, a_lowp, w_scratch, out_lowp, m, n, k, None)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_streamed_linear_residual_f32(
    stream: &mut MetalCommandStream,
    use_nax: bool,
    a_lowp: &MetalBuffer,
    slot_buf: &MetalBuffer,
    vmap: &std::collections::HashMap<&str, &rumlx_metal::StreamedTensorView>,
    weight_name: &str,
    hidden_f32: &MetalBuffer,
    m: usize,
    n: usize,
    k: usize,
    mps_w_f16: Option<&mut MetalBuffer>,
    branch_f32: Option<&MetalBuffer>,
) -> Result<(), MetalError> {
    let view = vmap
        .get(weight_name)
        .ok_or_else(|| MetalError::Streaming(format!("missing streamed tensor '{weight_name}'")))?;
    if use_nax {
        gemm_bf16_nax_typed_sliced(
            stream,
            BufferSlice::whole(a_lowp),
            BufferSlice::offset(slot_buf, view.byte_offset),
            hidden_f32,
            GemmOutputDtype::F32,
            m,
            n,
            k,
            &GemmEpilogue {
                residual_add: true,
                ..Default::default()
            },
        )
    } else {
        let w_scratch = mps_w_f16.expect("mps_w_f16 scratch");
        let branch = branch_f32.expect("branch_f32 scratch");
        cast_slot_slice_to_f16_gpu(
            stream,
            slot_buf,
            view.byte_offset,
            view.byte_len,
            view.dtype,
            w_scratch,
            n * k,
            weight_name,
        )?;
        gemm_fp16_to_f32_mps(stream, a_lowp, w_scratch, branch, m, n, k, None)?;
        gated_residual_f32(stream, hidden_f32, branch, None, None, 0, 1.0, m, n)
    }
}

/// Executes a single compact Qwen3-VL Causal GQA + SwiGLU Transformer layer on GPU for
/// numerical verification against a CPU reference (`P0-6`).
#[allow(clippy::too_many_arguments)]
pub fn run_text_encoder_gqa_layer_gpu(
    ctx: &MetalContext,
    hidden_f32: &[f32],
    ln1_w: &[f32],
    ln2_w: &[f32],
    qn_w: &[f32],
    kn_w: &[f32],
    w_q: &[f32],
    w_k: &[f32],
    w_v: &[f32],
    w_o: &[f32],
    w_gate: &[f32],
    w_up: &[f32],
    w_down: &[f32],
    seq_len: usize,
    hidden: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    inter: usize,
) -> Result<Vec<f32>, MetalError> {
    let use_nax = ctx.has_metal4_nax() && ctx.has_nax_library();
    let q_dim = q_heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let (rope_cos, rope_sin) = build_qwen_rope_tables_with_dim(seq_len, head_dim);
    let cos_buf = ctx.buffer_from_slice(&rope_cos)?;
    let sin_buf = ctx.buffer_from_slice(&rope_sin)?;
    let ln1_buf = ctx.buffer_from_slice(ln1_w)?;
    let ln2_buf = ctx.buffer_from_slice(ln2_w)?;
    let qn_buf = ctx.buffer_from_slice(qn_w)?;
    let kn_buf = ctx.buffer_from_slice(kn_w)?;

    let to_lowp = |v: &[f32]| -> Result<MetalBuffer, MetalError> {
        if use_nax {
            let b: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
            ctx.buffer_from_slice(&b)
        } else {
            let h: Vec<f16> = v.iter().map(|&x| f16::from_f32(x)).collect();
            ctx.buffer_from_slice(&h)
        }
    };
    let wq_buf = to_lowp(w_q)?;
    let wk_buf = to_lowp(w_k)?;
    let wv_buf = to_lowp(w_v)?;
    let wo_buf = to_lowp(w_o)?;
    let wg_buf = to_lowp(w_gate)?;
    let wu_buf = to_lowp(w_up)?;
    let wd_buf = to_lowp(w_down)?;

    let hidden_buf = ctx.buffer_from_slice(hidden_f32)?;
    let norm_lowp = ctx.alloc_private(seq_len * hidden * 2)?;
    let q_raw = ctx.alloc_private(seq_len * q_dim * 2)?;
    let k_raw = ctx.alloc_private(seq_len * kv_dim * 2)?;
    let v_buf = ctx.alloc_private(seq_len * kv_dim * 2)?;
    let q_rot = ctx.alloc_private(seq_len * q_dim * 2)?;
    let k_rot = ctx.alloc_private(seq_len * kv_dim * 2)?;
    let attn_out = ctx.alloc_private(seq_len * q_dim * 2)?;
    let gate_buf = ctx.alloc_private(seq_len * inter * 2)?;
    let up_buf = ctx.alloc_private(seq_len * inter * 2)?;
    let act_lowp = ctx.alloc_private(seq_len * inter * 2)?;
    let branch_f32 = ctx.alloc_private(seq_len * hidden * 4)?;

    let mut stream = ctx.new_stream()?;
    if use_nax {
        rms_norm_f32_to_bf16(
            &mut stream,
            &hidden_buf,
            Some(&ln1_buf),
            None,
            &norm_lowp,
            seq_len,
            hidden,
            QWEN_RMS_EPS,
        )?;
        gemm_bf16_nax_typed(
            &mut stream,
            &norm_lowp,
            &wq_buf,
            &q_raw,
            GemmOutputDtype::Bf16,
            seq_len,
            q_dim,
            hidden,
            &GemmEpilogue::default(),
        )?;
        gemm_bf16_nax_typed(
            &mut stream,
            &norm_lowp,
            &wk_buf,
            &k_raw,
            GemmOutputDtype::Bf16,
            seq_len,
            kv_dim,
            hidden,
            &GemmEpilogue::default(),
        )?;
        gemm_bf16_nax_typed(
            &mut stream,
            &norm_lowp,
            &wv_buf,
            &v_buf,
            GemmOutputDtype::Bf16,
            seq_len,
            kv_dim,
            hidden,
            &GemmEpilogue::default(),
        )?;
        rope_bf16(
            &mut stream,
            &q_raw,
            Some(&qn_buf),
            &cos_buf,
            &sin_buf,
            &q_rot,
            seq_len,
            q_heads,
            head_dim,
            head_dim,
            QWEN_RMS_EPS,
        )?;
        rope_bf16(
            &mut stream,
            &k_raw,
            Some(&kn_buf),
            &cos_buf,
            &sin_buf,
            &k_rot,
            seq_len,
            kv_heads,
            head_dim,
            head_dim,
            QWEN_RMS_EPS,
        )?;
        causal_gqa_attention_bf16(
            &mut stream,
            &q_rot,
            &k_rot,
            &v_buf,
            &attn_out,
            seq_len,
            q_heads,
            kv_heads,
            head_dim,
            scale,
        )?;
        gemm_bf16_nax_typed(
            &mut stream,
            &attn_out,
            &wo_buf,
            &hidden_buf,
            GemmOutputDtype::F32,
            seq_len,
            hidden,
            q_dim,
            &GemmEpilogue {
                residual_add: true,
                ..Default::default()
            },
        )?;
        rms_norm_f32_to_bf16(
            &mut stream,
            &hidden_buf,
            Some(&ln2_buf),
            None,
            &norm_lowp,
            seq_len,
            hidden,
            QWEN_RMS_EPS,
        )?;
        gemm_bf16_nax_typed(
            &mut stream,
            &norm_lowp,
            &wg_buf,
            &gate_buf,
            GemmOutputDtype::Bf16,
            seq_len,
            inter,
            hidden,
            &GemmEpilogue::default(),
        )?;
        gemm_bf16_nax_typed(
            &mut stream,
            &norm_lowp,
            &wu_buf,
            &up_buf,
            GemmOutputDtype::Bf16,
            seq_len,
            inter,
            hidden,
            &GemmEpilogue::default(),
        )?;
        swiglu_split_bf16(&mut stream, &gate_buf, &up_buf, &act_lowp, seq_len * inter)?;
        gemm_bf16_nax_typed(
            &mut stream,
            &act_lowp,
            &wd_buf,
            &hidden_buf,
            GemmOutputDtype::F32,
            seq_len,
            hidden,
            inter,
            &GemmEpilogue {
                residual_add: true,
                ..Default::default()
            },
        )?;
    } else {
        rms_norm_f32_to_f16(
            &mut stream,
            &hidden_buf,
            Some(&ln1_buf),
            None,
            &norm_lowp,
            seq_len,
            hidden,
            QWEN_RMS_EPS,
        )?;
        gemm_fp16_mps(&mut stream, &norm_lowp, &wq_buf, &q_raw, seq_len, q_dim, hidden, None)?;
        gemm_fp16_mps(&mut stream, &norm_lowp, &wk_buf, &k_raw, seq_len, kv_dim, hidden, None)?;
        gemm_fp16_mps(&mut stream, &norm_lowp, &wv_buf, &v_buf, seq_len, kv_dim, hidden, None)?;
        rope_f16(
            &mut stream,
            &q_raw,
            Some(&qn_buf),
            &cos_buf,
            &sin_buf,
            &q_rot,
            seq_len,
            q_heads,
            head_dim,
            head_dim,
            QWEN_RMS_EPS,
        )?;
        rope_f16(
            &mut stream,
            &k_raw,
            Some(&kn_buf),
            &cos_buf,
            &sin_buf,
            &k_rot,
            seq_len,
            kv_heads,
            head_dim,
            head_dim,
            QWEN_RMS_EPS,
        )?;
        causal_gqa_attention_f16(
            &mut stream,
            &q_rot,
            &k_rot,
            &v_buf,
            &attn_out,
            seq_len,
            q_heads,
            kv_heads,
            head_dim,
            scale,
        )?;
        gemm_fp16_to_f32_mps(&mut stream, &attn_out, &wo_buf, &branch_f32, seq_len, hidden, q_dim, None)?;
        gated_residual_f32(&mut stream, &hidden_buf, &branch_f32, None, None, 0, 1.0, seq_len, hidden)?;
        rms_norm_f32_to_f16(
            &mut stream,
            &hidden_buf,
            Some(&ln2_buf),
            None,
            &norm_lowp,
            seq_len,
            hidden,
            QWEN_RMS_EPS,
        )?;
        gemm_fp16_mps(&mut stream, &norm_lowp, &wg_buf, &gate_buf, seq_len, inter, hidden, None)?;
        gemm_fp16_mps(&mut stream, &norm_lowp, &wu_buf, &up_buf, seq_len, inter, hidden, None)?;
        swiglu_split_f16(&mut stream, &gate_buf, &up_buf, &act_lowp, seq_len * inter)?;
        gemm_fp16_to_f32_mps(&mut stream, &act_lowp, &wd_buf, &branch_f32, seq_len, hidden, inter, None)?;
        gated_residual_f32(&mut stream, &hidden_buf, &branch_f32, None, None, 0, 1.0, seq_len, hidden)?;
    }
    stream.sync()?;
    Ok(hidden_buf.as_slice::<f32>()?.to_vec())
}
