use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
#[cfg(not(unix))]
use std::io::{Seek, SeekFrom};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use lru::LruCache;
use rumlx_mlx::{
    Dtype, Embedding, Linear, MlxArray, MlxError, RmsNorm, RmsNormConfig, SafetensorsLoader,
    async_eval, eval, fast, fused_swiglu, safe_clear_cache,
};
use serde_json::Value;
use tokenizers::Tokenizer;
use tracing::{debug, info};

use crate::config::{ImageError, TextEncoderConfig, TextEncoderPolicy};

/// Fixed system prompt trained into `Qwen-Image-2.1` (`qwen21_prompt_encoder.py:8-13`).
pub const QWEN21_SYSTEM_PROMPT: &str = "Comprehend and analyze the provided prompt.";
pub const QWEN21_SYSTEM_PREFIX: &str =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
pub const QWEN21_MAX_PROMPT_TOKENS: usize = 2048;

/// Formats a raw user prompt into the exact T2I prompt string expected by `Qwen-Image-2.1`.
pub fn format_qwen21_prompt(prompt: &str) -> String {
    let body = if prompt.trim().is_empty() {
        " "
    } else {
        prompt
    };
    format!(
        "{QWEN21_SYSTEM_PREFIX}<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
    )
}

/// Return tuple for [`Qwen21TextEncoder::encode_prompt_pair`]:
/// `((pos_embedding, pos_cache_hit), (neg_embedding, neg_cache_hit))`.
pub type EncodedPromptPair = ((CachedPromptEmbedding, bool), (CachedPromptEmbedding, bool));

/// Cached prompt conditioning tensor (`[1, text_len, 4096]` BF16, materialized).
#[derive(Debug, Clone)]
pub struct CachedPromptEmbedding {
    pub prompt_embeds: MlxArray,
    pub seq_len: usize,
    /// Stable monotonic ID used to invalidate DiT text K/V caches when a prompt changes.
    pub generation_id: u64,
}

/// LRU cache for prompt conditional embeddings with hit/miss telemetry.
pub struct PromptEmbeddingCache<T = CachedPromptEmbedding> {
    cache: LruCache<String, T>,
    hits: u64,
    misses: u64,
    next_id: u64,
}

impl<T: Clone> PromptEmbeddingCache<T> {
    pub fn new(capacity: usize) -> Self {
        let cap = NonZeroUsize::new(capacity.max(1)).expect("capacity >= 1");
        Self {
            cache: LruCache::new(cap),
            hits: 0,
            misses: 0,
            next_id: 1,
        }
    }

    /// Looks up a prompt embedding, updating LRU recency and hit/miss counters.
    pub fn get(&mut self, prompt: &str) -> Option<T> {
        let key = normalize_cache_key(prompt);
        if let Some(val) = self.cache.get(&key) {
            self.hits += 1;
            Some(val.clone())
        } else {
            self.misses += 1;
            None
        }
    }

    /// Peeks without mutating hit/miss stats.
    pub fn contains(&self, prompt: &str) -> bool {
        let key = normalize_cache_key(prompt);
        self.cache.contains(&key)
    }

    /// Inserts an encoded prompt embedding into the LRU cache.
    pub fn insert(&mut self, prompt: &str, value: T) {
        let key = normalize_cache_key(prompt);
        self.cache.put(key, value);
    }

    /// Allocates the next unique cache entry generation ID.
    pub fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    pub fn clear(&mut self) {
        self.cache.clear();
    }

    pub fn len(&self) -> usize {
        self.cache.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    pub fn hit_rate(&self) -> Option<f64> {
        let total = self.hits + self.misses;
        if total == 0 {
            None
        } else {
            Some(self.hits as f64 / total as f64)
        }
    }
}

fn normalize_cache_key(prompt: &str) -> String {
    if prompt.trim().is_empty() {
        " ".to_string()
    } else {
        prompt.to_string()
    }
}

/// Byte offset index for raw file `pread` prefetching in background SSD streaming threads
/// (never touches MLX/Metal C APIs off the GPU thread).
#[derive(Debug, Clone)]
struct RawTensorSpan {
    shard_idx: usize,
    offset: u64,
    len: usize,
    shape: Vec<i32>,
    dtype: Dtype,
}

#[derive(Debug)]
struct ShardByteIndex {
    shard_paths: Vec<PathBuf>,
    spans: HashMap<String, RawTensorSpan>,
}

impl ShardByteIndex {
    fn build(shard_files: &[&Path]) -> Result<Self, ImageError> {
        let mut shard_paths = Vec::with_capacity(shard_files.len());
        let mut spans = HashMap::new();

        for (shard_idx, &path) in shard_files.iter().enumerate() {
            shard_paths.push(path.to_path_buf());
            let mut file = File::open(path)?;
            let mut hdr_len_buf = [0u8; 8];
            file.read_exact(&mut hdr_len_buf)?;
            let hdr_len = u64::from_le_bytes(hdr_len_buf) as usize;
            let mut hdr_bytes = vec![0u8; hdr_len];
            file.read_exact(&mut hdr_bytes)?;
            let header: Value = serde_json::from_slice(&hdr_bytes)?;
            let data_base = 8u64 + hdr_len as u64;

            if let Some(obj) = header.as_object() {
                for (name, meta) in obj {
                    if name == "__metadata__" {
                        continue;
                    }
                    let Some(m) = meta.as_object() else {
                        continue;
                    };
                    let Some(dtype_str) = m.get("dtype").and_then(Value::as_str) else {
                        continue;
                    };
                    let Some(dtype) = parse_safetensors_dtype(dtype_str) else {
                        continue;
                    };
                    let Some(shape_arr) = m.get("shape").and_then(Value::as_array) else {
                        continue;
                    };
                    let Some(offsets_arr) = m.get("data_offsets").and_then(Value::as_array) else {
                        continue;
                    };
                    if offsets_arr.len() != 2 {
                        continue;
                    }
                    let start = offsets_arr[0].as_u64().unwrap_or(0);
                    let end = offsets_arr[1].as_u64().unwrap_or(0);
                    let shape: Vec<i32> = shape_arr
                        .iter()
                        .filter_map(|v| v.as_i64().map(|d| d as i32))
                        .collect();
                    spans.insert(
                        name.clone(),
                        RawTensorSpan {
                            shard_idx,
                            offset: data_base + start,
                            len: end.saturating_sub(start) as usize,
                            shape,
                            dtype,
                        },
                    );
                }
            }
        }

        Ok(Self { shard_paths, spans })
    }

    fn read_tensor_bytes(
        &self,
        files: &[File],
        key: &str,
    ) -> Result<(Vec<u8>, Vec<i32>, Dtype), ImageError> {
        let span = self.spans.get(key).ok_or_else(|| {
            ImageError::Other(format!("safetensors prefetch key not found: `{key}`"))
        })?;
        let mut buf = vec![0u8; span.len];
        read_exact_at_file(&files[span.shard_idx], span.offset, &mut buf)?;
        Ok((buf, span.shape.clone(), span.dtype))
    }
}

fn parse_safetensors_dtype(s: &str) -> Option<Dtype> {
    match s {
        "BF16" => Some(Dtype::BFloat16),
        "F16" => Some(Dtype::Float16),
        "F32" => Some(Dtype::Float32),
        "F64" => Some(Dtype::Float64),
        "I8" => Some(Dtype::Int8),
        "I16" => Some(Dtype::Int16),
        "I32" => Some(Dtype::Int32),
        "I64" => Some(Dtype::Int64),
        "U8" => Some(Dtype::UInt8),
        "U16" => Some(Dtype::UInt16),
        "U32" => Some(Dtype::UInt32),
        "U64" => Some(Dtype::UInt64),
        "BOOL" => Some(Dtype::Bool),
        _ => None,
    }
}

#[cfg(unix)]
fn read_exact_at_file(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    file.read_exact_at(buf, offset)
}

#[cfg(not(unix))]
fn read_exact_at_file(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(buf)
}

/// Raw host bytes prefetched for one `Qwen3VLLayer` on a background SSD I/O thread.
/// Q/K/V and Gate/Up are concatenated directly in host memory so GPU upload creates
/// packed single-GEMM projections with zero extra GPU copy.
struct PrefetchedLayerBytes {
    input_ln: (Vec<u8>, Vec<i32>, Dtype),
    post_ln: (Vec<u8>, Vec<i32>, Dtype),
    qkv: (Vec<u8>, Vec<i32>, Dtype),
    o_proj: (Vec<u8>, Vec<i32>, Dtype),
    q_norm: (Vec<u8>, Vec<i32>, Dtype),
    k_norm: (Vec<u8>, Vec<i32>, Dtype),
    gate_up: (Vec<u8>, Vec<i32>, Dtype),
    down_proj: (Vec<u8>, Vec<i32>, Dtype),
}

impl PrefetchedLayerBytes {
    fn read_layer(
        index: &ShardByteIndex,
        files: &[File],
        prefix: &str,
        layer_idx: usize,
    ) -> Result<Self, ImageError> {
        let lp = format!("{prefix}layers.{layer_idx}");
        let input_ln = index.read_tensor_bytes(files, &format!("{lp}.input_layernorm.weight"))?;
        let post_ln =
            index.read_tensor_bytes(files, &format!("{lp}.post_attention_layernorm.weight"))?;

        let (q_b, q_s, q_dt) =
            index.read_tensor_bytes(files, &format!("{lp}.self_attn.q_proj.weight"))?;
        let (k_b, k_s, k_dt) =
            index.read_tensor_bytes(files, &format!("{lp}.self_attn.k_proj.weight"))?;
        let (v_b, v_s, v_dt) =
            index.read_tensor_bytes(files, &format!("{lp}.self_attn.v_proj.weight"))?;
        if q_dt != k_dt || q_dt != v_dt || q_s.len() != 2 || k_s.len() != 2 || v_s.len() != 2 {
            return Err(ImageError::Other(format!(
                "incompatible Q/K/V tensor metadata in text_encoder layer {layer_idx}"
            )));
        }
        let mut qkv_bytes = Vec::with_capacity(q_b.len() + k_b.len() + v_b.len());
        qkv_bytes.extend_from_slice(&q_b);
        qkv_bytes.extend_from_slice(&k_b);
        qkv_bytes.extend_from_slice(&v_b);
        let qkv_shape = vec![q_s[0] + k_s[0] + v_s[0], q_s[1]];
        drop((q_b, k_b, v_b));

        let o_proj = index.read_tensor_bytes(files, &format!("{lp}.self_attn.o_proj.weight"))?;
        let q_norm = index.read_tensor_bytes(files, &format!("{lp}.self_attn.q_norm.weight"))?;
        let k_norm = index.read_tensor_bytes(files, &format!("{lp}.self_attn.k_norm.weight"))?;

        let (g_b, g_s, g_dt) =
            index.read_tensor_bytes(files, &format!("{lp}.mlp.gate_proj.weight"))?;
        let (u_b, u_s, u_dt) =
            index.read_tensor_bytes(files, &format!("{lp}.mlp.up_proj.weight"))?;
        if g_dt != u_dt || g_s.len() != 2 || u_s.len() != 2 {
            return Err(ImageError::Other(format!(
                "incompatible gate/up tensor metadata in text_encoder layer {layer_idx}"
            )));
        }
        let mut gate_up_bytes = Vec::with_capacity(g_b.len() + u_b.len());
        gate_up_bytes.extend_from_slice(&g_b);
        gate_up_bytes.extend_from_slice(&u_b);
        let gate_up_shape = vec![g_s[0] + u_s[0], g_s[1]];
        drop((g_b, u_b));

        let down_proj = index.read_tensor_bytes(files, &format!("{lp}.mlp.down_proj.weight"))?;

        Ok(Self {
            input_ln,
            post_ln,
            qkv: (qkv_bytes, qkv_shape, q_dt),
            o_proj,
            q_norm,
            k_norm,
            gate_up: (gate_up_bytes, gate_up_shape, g_dt),
            down_proj,
        })
    }
}

/// Single BF16 decoder layer of Qwen3-VL-8B (`text_encoder`) with packed QKV + Gate-Up GEMMs
/// and fused SwiGLU.
struct Qwen3VLLayer {
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    qkv_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    gate_up_proj: Linear,
    down_proj: Linear,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    rope_theta: f32,
}

impl Qwen3VLLayer {
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        layer_idx: usize,
        cfg: &TextEncoderConfig,
    ) -> Result<Self, MlxError> {
        let lp = format!("{prefix}layers.{layer_idx}");
        let norm_cfg = RmsNormConfig {
            eps: cfg.rms_norm_eps,
            zero_centered_unshifted: false,
            group_size: None,
            compute_f32: true,
        };

        let input_layernorm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{lp}.input_layernorm.weight"))?,
            norm_cfg,
        )?;
        let post_attention_layernorm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{lp}.post_attention_layernorm.weight"))?,
            norm_cfg,
        )?;

        let q_proj = Linear::from_weights(
            loader.load_tensor(&format!("{lp}.self_attn.q_proj.weight"))?,
            None,
        );
        let k_proj = Linear::from_weights(
            loader.load_tensor(&format!("{lp}.self_attn.k_proj.weight"))?,
            None,
        );
        let v_proj = Linear::from_weights(
            loader.load_tensor(&format!("{lp}.self_attn.v_proj.weight"))?,
            None,
        );
        let qkv_proj = Linear::concat_out_features(&[&q_proj, &k_proj, &v_proj])?;
        qkv_proj.weight.eval()?;
        drop((q_proj, k_proj, v_proj));

        let o_proj = Linear::from_weights(
            loader.load_tensor(&format!("{lp}.self_attn.o_proj.weight"))?,
            None,
        );

        let q_norm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{lp}.self_attn.q_norm.weight"))?,
            norm_cfg,
        )?;
        let k_norm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{lp}.self_attn.k_norm.weight"))?,
            norm_cfg,
        )?;

        let gate_proj = Linear::from_weights(
            loader.load_tensor(&format!("{lp}.mlp.gate_proj.weight"))?,
            None,
        );
        let up_proj = Linear::from_weights(
            loader.load_tensor(&format!("{lp}.mlp.up_proj.weight"))?,
            None,
        );
        let gate_up_proj = Linear::concat_out_features(&[&gate_proj, &up_proj])?;
        gate_up_proj.weight.eval()?;
        drop((gate_proj, up_proj));

        let down_proj = Linear::from_weights(
            loader.load_tensor(&format!("{lp}.mlp.down_proj.weight"))?,
            None,
        );

        Ok(Self {
            input_layernorm,
            post_attention_layernorm,
            qkv_proj,
            o_proj,
            q_norm,
            k_norm,
            gate_up_proj,
            down_proj,
            num_heads: cfg.num_attention_heads as i32,
            num_kv_heads: cfg.num_key_value_heads as i32,
            head_dim: cfg.head_dim as i32,
            rope_theta: cfg.rope_theta,
        })
    }

    fn from_prefetched(
        prefetched: PrefetchedLayerBytes,
        cfg: &TextEncoderConfig,
    ) -> Result<Self, MlxError> {
        let norm_cfg = RmsNormConfig {
            eps: cfg.rms_norm_eps,
            zero_centered_unshifted: false,
            group_size: None,
            compute_f32: true,
        };
        let to_arr = |(bytes, shape, dtype): (Vec<u8>, Vec<i32>, Dtype)| -> Result<MlxArray, MlxError> {
            MlxArray::from_raw_bytes(&bytes, &shape, dtype)
        };

        let input_layernorm = RmsNorm::from_weight(to_arr(prefetched.input_ln)?, norm_cfg)?;
        let post_attention_layernorm =
            RmsNorm::from_weight(to_arr(prefetched.post_ln)?, norm_cfg)?;
        let qkv_proj = Linear::from_weights(to_arr(prefetched.qkv)?, None);
        let o_proj = Linear::from_weights(to_arr(prefetched.o_proj)?, None);
        let q_norm = RmsNorm::from_weight(to_arr(prefetched.q_norm)?, norm_cfg)?;
        let k_norm = RmsNorm::from_weight(to_arr(prefetched.k_norm)?, norm_cfg)?;
        let gate_up_proj = Linear::from_weights(to_arr(prefetched.gate_up)?, None);
        let down_proj = Linear::from_weights(to_arr(prefetched.down_proj)?, None);

        Ok(Self {
            input_layernorm,
            post_attention_layernorm,
            qkv_proj,
            o_proj,
            q_norm,
            k_norm,
            gate_up_proj,
            down_proj,
            num_heads: cfg.num_attention_heads as i32,
            num_kv_heads: cfg.num_key_value_heads as i32,
            head_dim: cfg.head_dim as i32,
            rope_theta: cfg.rope_theta,
        })
    }

    fn forward(
        &self,
        hidden_states: &MlxArray,
        attn_mask: Option<&MlxArray>,
    ) -> Result<MlxArray, MlxError> {
        let shape = hidden_states.shape();
        let bsz = shape[0];
        let seq_len = shape[1];
        let hidden_dtype = hidden_states.dtype();

        let normed = self.input_layernorm.forward(hidden_states)?;

        // Single packed QKV GEMM
        let qkv = self.qkv_proj.forward(&normed)?;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let q = qkv
            .slice_axis(2, 0, q_dim)?
            .reshape(&[bsz, seq_len, self.num_heads, self.head_dim])?;
        let k = qkv
            .slice_axis(2, q_dim, q_dim + kv_dim)?
            .reshape(&[bsz, seq_len, self.num_kv_heads, self.head_dim])?;
        let v = qkv
            .slice_axis(2, q_dim + kv_dim, q_dim + 2 * kv_dim)?
            .reshape(&[bsz, seq_len, self.num_kv_heads, self.head_dim])?;

        // Per-head Q/K RMSNorm before transpose (matches Qwen3VLAttention).
        let q = self.q_norm.forward(&q)?.transpose_axes(&[0, 2, 1, 3])?;
        let k = self.k_norm.forward(&k)?.transpose_axes(&[0, 2, 1, 3])?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;

        // For text-only inputs, all 3 MRoPE axes share identical [0..seq_len) positions,
        // which reduces identically to standard NeoX (traditional = false) 1D RoPE.
        let q = fast::rope(&q, self.head_dim, false, Some(self.rope_theta), 1.0, 0, None)?;
        let k = fast::rope(&k, self.head_dim, false, Some(self.rope_theta), 1.0, 0, None)?;

        let scale = (self.head_dim as f32).powf(-0.5);
        // Compute causal (+ optional padding) SDPA in float32 (matching `qwen3_vl_attention.py:131-144`).
        let q_f32 = q.astype(Dtype::Float32)?;
        let k_f32 = k.astype(Dtype::Float32)?;
        let v_f32 = v.astype(Dtype::Float32)?;
        let attn_out = if let Some(mask) = attn_mask {
            fast::scaled_dot_product_attention(
                &q_f32,
                &k_f32,
                &v_f32,
                scale,
                "array",
                Some(mask),
                None,
            )?
        } else {
            let mask_mode = if seq_len > 1 { "causal" } else { "" };
            fast::scaled_dot_product_attention(&q_f32, &k_f32, &v_f32, scale, mask_mode, None, None)?
        }
        .astype(hidden_dtype)?;

        let attn_out = attn_out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[bsz, seq_len, q_dim])?;
        let attn_out = self.o_proj.forward(&attn_out)?;

        let h = hidden_states.add(&attn_out)?;

        let normed_mlp = self.post_attention_layernorm.forward(&h)?;
        // Single packed Gate+Up GEMM + fused SwiGLU Metal kernel
        let gate_up = self.gate_up_proj.forward(&normed_mlp)?;
        let mid = gate_up.dim(2) / 2;
        let gate = gate_up.slice_axis(2, 0, mid)?;
        let up = gate_up.slice_axis(2, mid, mid * 2)?;
        let act = fused_swiglu(&gate, &up)?;
        let mlp_out = self.down_proj.forward(&act)?;

        h.add(&mlp_out)
    }
}

struct ResidentTextModel {
    embed_tokens: Embedding,
    layers: Vec<Qwen3VLLayer>,
    norm: RmsNorm,
}

impl ResidentTextModel {
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        cfg: &TextEncoderConfig,
    ) -> Result<Self, MlxError> {
        let embed_weight = loader.load_tensor(&format!("{prefix}embed_tokens.weight"))?;
        let embed_tokens = Embedding::from_weight(embed_weight);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Qwen3VLLayer::load(loader, prefix, i, cfg)?);
        }

        let norm_cfg = RmsNormConfig {
            eps: cfg.rms_norm_eps,
            zero_centered_unshifted: false,
            group_size: None,
            compute_f32: true,
        };
        let norm = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}norm.weight"))?,
            norm_cfg,
        )?;

        Ok(Self {
            embed_tokens,
            layers,
            norm,
        })
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        attn_mask: Option<&MlxArray>,
        apply_final_norm: bool,
    ) -> Result<MlxArray, MlxError> {
        let mut h = self.embed_tokens.forward(input_ids)?;
        for layer in &self.layers {
            h = layer.forward(&h, attn_mask)?;
        }
        if apply_final_norm {
            self.norm.forward(&h)
        } else {
            Ok(h)
        }
    }
}

/// Unquantized BF16 Qwen3-VL-8B prompt encoder (`skip_quantization = true`) supporting:
/// - [`TextEncoderPolicy::Resident`]: all 36 layers stay resident in unified memory (`>= 48 GB`)
/// - [`TextEncoderPolicy::UnloadAfterEncode`]: streams 1 layer at a time with background SSD
///   prefetch + `async_eval` overlap and packs CFG `[pos, neg]` misses into a single `batch=2`
///   disk pass (`32–36 GB`, eliminating 2x 14.1 GiB scans)
/// - [`TextEncoderPolicy::SsdLayerStream`]: layer-by-layer streaming with background prefetch and
///   aggressive cache reclamation (`<= 24 GB`, aligned with `mflux` `Streamer(cycle=False)`)
/// - Explicit `apply_final_norm` switch (defaults to `false` for official Diffusers / ComfyUI
///   pre-final-norm parity; set `true` for legacy `mflux` `text_mode = True` parity)
pub struct Qwen21TextEncoder {
    config: TextEncoderConfig,
    policy: TextEncoderPolicy,
    apply_final_norm: bool,
    weights_dir: PathBuf,
    key_prefix: String,
    tokenizer: Tokenizer,
    system_prefix_len: usize,
    /// Open zero-copy mmap index over `text_encoder/*.safetensors` (does not pin GPU RAM).
    loader: SafetensorsLoader,
    /// Byte-offset index enabling background `pread` prefetching without touching Metal off-thread.
    byte_index: Arc<ShardByteIndex>,
    /// Populated eagerly only when `policy == TextEncoderPolicy::Resident`.
    resident: Option<ResidentTextModel>,
    /// LRU cache of materialized prompt embeddings.
    prompt_cache: PromptEmbeddingCache<CachedPromptEmbedding>,
    /// Number of full streaming passes executed (telemetry for verifying single-pass CFG batching).
    stream_passes: u64,
}

impl Qwen21TextEncoder {
    /// Initializes the tokenizer, opens the mmap safetensors header, and eagerly loads weights
    /// only when `policy == TextEncoderPolicy::Resident`. Uses official Diffusers/ComfyUI
    /// pre-final-norm alignment (`apply_final_norm = false`).
    pub fn load(
        model_dir: impl AsRef<Path>,
        config: TextEncoderConfig,
        policy: TextEncoderPolicy,
        cache_capacity: usize,
    ) -> Result<Self, ImageError> {
        Self::load_with_options(model_dir, config, policy, cache_capacity, false)
    }

    /// Initializes the text encoder with an explicit `apply_final_norm` toggle.
    pub fn load_with_options(
        model_dir: impl AsRef<Path>,
        config: TextEncoderConfig,
        policy: TextEncoderPolicy,
        cache_capacity: usize,
        apply_final_norm: bool,
    ) -> Result<Self, ImageError> {
        let root = model_dir.as_ref();
        let tokenizer_path = root.join("processor").join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|e| {
            ImageError::Tokenizer(format!(
                "failed to load tokenizer at {}: {e}",
                tokenizer_path.display()
            ))
        })?;

        let prefix_encoding = tokenizer
            .encode(QWEN21_SYSTEM_PREFIX, false)
            .map_err(|e| ImageError::Tokenizer(format!("failed to tokenize system prefix: {e}")))?;
        let system_prefix_len = prefix_encoding.len();

        let weights_dir = root.join("text_encoder");
        let loader = SafetensorsLoader::open(&weights_dir)?;
        let shard_files = loader.shard_files();
        let byte_index = Arc::new(ShardByteIndex::build(&shard_files)?);
        let key_prefix = detect_text_encoder_prefix(&loader)?;

        let resident = if policy == TextEncoderPolicy::Resident {
            info!(
                layers = config.num_hidden_layers,
                policy = policy.as_str(),
                apply_final_norm,
                "loading unquantized BF16 Qwen3-VL-8B text encoder (skip_quantization=true)"
            );
            let model = ResidentTextModel::load(&loader, &key_prefix, &config)?;
            Some(model)
        } else {
            info!(
                layers = config.num_hidden_layers,
                policy = policy.as_str(),
                apply_final_norm,
                "initialized lazy/streamed BF16 Qwen3-VL-8B text encoder with background SSD prefetch"
            );
            None
        };

        Ok(Self {
            config,
            policy,
            apply_final_norm,
            weights_dir,
            key_prefix,
            tokenizer,
            system_prefix_len,
            loader,
            byte_index,
            resident,
            prompt_cache: PromptEmbeddingCache::new(cache_capacity),
            stream_passes: 0,
        })
    }

    pub fn policy(&self) -> TextEncoderPolicy {
        self.policy
    }

    pub fn apply_final_norm(&self) -> bool {
        self.apply_final_norm
    }

    /// Toggles final RMSNorm application, clearing cached prompt embeddings if the setting changes.
    pub fn set_apply_final_norm(&mut self, apply_final_norm: bool) {
        if self.apply_final_norm != apply_final_norm {
            self.apply_final_norm = apply_final_norm;
            self.prompt_cache.clear();
        }
    }

    pub fn weights_dir(&self) -> &Path {
        &self.weights_dir
    }

    pub fn cache_hits(&self) -> u64 {
        self.prompt_cache.hits()
    }

    pub fn cache_misses(&self) -> u64 {
        self.prompt_cache.misses()
    }

    pub fn cache_hit_rate(&self) -> Option<f64> {
        self.prompt_cache.hit_rate()
    }

    pub fn stream_passes(&self) -> u64 {
        self.stream_passes
    }

    pub fn clear_cache(&mut self) {
        self.prompt_cache.clear();
    }

    /// Tokenizes a prompt using the exact `Qwen-Image-2.1` T2I template and truncates at 2048 tokens.
    pub fn tokenize_prompt(&self, prompt: &str) -> Result<Vec<i32>, ImageError> {
        let formatted = format_qwen21_prompt(prompt);
        let encoding = self
            .tokenizer
            .encode(formatted, false)
            .map_err(|e| ImageError::Tokenizer(format!("tokenization failed: {e}")))?;
        let mut ids: Vec<i32> = encoding.get_ids().iter().map(|&id| id as i32).collect();
        if ids.len() > QWEN21_MAX_PROMPT_TOKENS {
            ids.truncate(QWEN21_MAX_PROMPT_TOKENS);
        }
        Ok(ids)
    }

    /// Encodes `prompt` into BF16 hidden states `[1, text_len, 4096]` (with system prefix dropped),
    /// returning `(embedding, cache_hit)`.
    pub fn encode_prompt(
        &mut self,
        prompt: &str,
    ) -> Result<(CachedPromptEmbedding, bool), ImageError> {
        let mut results = self.encode_prompts_batch(&[prompt])?;
        Ok(results.pop().expect("single prompt result"))
    }

    /// Encodes a CFG `(positive, negative)` prompt pair, packing both cache misses into a
    /// single `batch=2` pass over the 36 layers so SSD-streamed / `UnloadAfterEncode` runs
    /// scan the 14.1 GiB text encoder weights ONCE instead of twice.
    pub fn encode_prompt_pair(
        &mut self,
        pos_prompt: &str,
        neg_prompt: &str,
    ) -> Result<EncodedPromptPair, ImageError> {
        let mut results = self.encode_prompts_batch(&[pos_prompt, neg_prompt])?;
        let neg = results.pop().expect("neg prompt result");
        let pos = results.pop().expect("pos prompt result");
        Ok((pos, neg))
    }

    /// Encodes a batch of prompts, returning `(CachedPromptEmbedding, cache_hit)` for each input
    /// in order. All unique cache misses are batched into a SINGLE padded forward pass with an
    /// exact causal + key-padding attention mask.
    pub fn encode_prompts_batch(
        &mut self,
        prompts: &[&str],
    ) -> Result<Vec<(CachedPromptEmbedding, bool)>, ImageError> {
        if prompts.is_empty() {
            return Ok(Vec::new());
        }

        let mut outputs: Vec<Option<(CachedPromptEmbedding, bool)>> = vec![None; prompts.len()];
        // Deduplicate unique normalized keys among cache misses.
        let mut unique_misses: Vec<(String, Vec<usize>)> = Vec::new();
        let mut miss_key_to_slot: HashMap<String, usize> = HashMap::new();

        for (idx, &prompt) in prompts.iter().enumerate() {
            let norm_key = normalize_cache_key(prompt);
            if let Some(&slot) = miss_key_to_slot.get(&norm_key) {
                unique_misses[slot].1.push(idx);
                continue;
            }
            if let Some(cached) = self.prompt_cache.get(prompt) {
                debug!(seq_len = cached.seq_len, "prompt embedding LRU cache hit");
                outputs[idx] = Some((cached, true));
            } else {
                let slot = unique_misses.len();
                miss_key_to_slot.insert(norm_key.clone(), slot);
                unique_misses.push((norm_key, vec![idx]));
            }
        }

        if unique_misses.is_empty() {
            return Ok(outputs.into_iter().map(|o| o.unwrap()).collect());
        }

        // Tokenize all unique missed prompts.
        let mut token_lists = Vec::with_capacity(unique_misses.len());
        let mut lengths = Vec::with_capacity(unique_misses.len());
        let mut max_len = 0usize;
        for (prompt_str, _) in &unique_misses {
            let ids = self.tokenize_prompt(prompt_str)?;
            max_len = max_len.max(ids.len());
            lengths.push(ids.len());
            token_lists.push(ids);
        }

        let batch_size = unique_misses.len();
        let mut padded_ids = vec![0i32; batch_size * max_len];
        for (b, ids) in token_lists.iter().enumerate() {
            padded_ids[b * max_len..b * max_len + ids.len()].copy_from_slice(ids);
        }
        let input_ids = MlxArray::from_slice_i32(&padded_ids, &[batch_size as i32, max_len as i32])?;

        // Build causal + key-padding mask whenever batch > 1 and lengths differ (or any pad exists).
        let needs_pad_mask = batch_size > 1 && lengths.iter().any(|&l| l < max_len);
        let attn_mask = if needs_pad_mask {
            Some(build_causal_padding_mask_f32(&lengths, max_len)?)
        } else {
            None
        };

        let hidden = match self.policy {
            TextEncoderPolicy::Resident => {
                if self.resident.is_none() {
                    self.resident = Some(ResidentTextModel::load(
                        &self.loader,
                        &self.key_prefix,
                        &self.config,
                    )?);
                }
                let model = self.resident.as_ref().expect("resident model loaded");
                model.forward(&input_ids, attn_mask.as_ref(), self.apply_final_norm)?
            }
            TextEncoderPolicy::UnloadAfterEncode | TextEncoderPolicy::SsdLayerStream => {
                self.stream_passes += 1;
                self.forward_ssd_stream(&input_ids, attn_mask.as_ref())?
            }
        };

        // Slice each batch item to its unpadded [drop_idx..lengths[b]] window, cast to BF16,
        // and evaluate all results in a single GPU batch.
        let mut embeds_per_miss = Vec::with_capacity(batch_size);
        for (b, &total_len) in lengths.iter().enumerate() {
            let drop_idx = self.system_prefix_len.min(total_len.saturating_sub(1));
            let row = hidden
                .slice_axis(0, b as i32, (b + 1) as i32)?
                .slice_axis(1, drop_idx as i32, total_len as i32)?;
            let prompt_embeds = row.astype(Dtype::BFloat16)?.contiguous()?;
            embeds_per_miss.push((prompt_embeds, total_len.saturating_sub(drop_idx)));
        }

        let eval_refs: Vec<&MlxArray> = embeds_per_miss.iter().map(|(e, _)| e).collect();
        eval(&eval_refs)?;

        if self.policy != TextEncoderPolicy::Resident {
            let _ = safe_clear_cache();
        }

        for ((prompt_str, caller_indices), (prompt_embeds, seq_len)) in
            unique_misses.into_iter().zip(embeds_per_miss)
        {
            let gen_id = self.prompt_cache.alloc_id();
            let entry = CachedPromptEmbedding {
                prompt_embeds,
                seq_len,
                generation_id: gen_id,
            };
            self.prompt_cache.insert(&prompt_str, entry.clone());
            for (pos_in_group, out_idx) in caller_indices.into_iter().enumerate() {
                outputs[out_idx] = Some((entry.clone(), pos_in_group > 0));
            }
        }

        Ok(outputs.into_iter().map(|o| o.unwrap()).collect())
    }

    /// Streams `embed_tokens` + 36 layers (+ optional final `norm`) from safetensors shards
    /// using a background `pread` prefetch thread overlapped with GPU `async_eval`.
    ///
    /// At most 2 layers reside in unified/host memory concurrently (~0.72 GiB vs 15.8 GiB),
    /// while disk I/O for layer `i+1` overlaps with Metal execution of layer `i`.
    fn forward_ssd_stream(
        &self,
        input_ids: &MlxArray,
        attn_mask: Option<&MlxArray>,
    ) -> Result<MlxArray, ImageError> {
        // 1. Token embeddings (immediately materialized and dropped)
        let mut hidden = {
            let embed = Embedding::from_weight(
                self.loader
                    .load_tensor(&format!("{}embed_tokens.weight", self.key_prefix))?,
            );
            let h = embed.forward(input_ids)?;
            h.eval()?;
            h
        };
        let _ = safe_clear_cache();

        let num_layers = self.config.num_hidden_layers;
        if num_layers > 0 {
            let byte_index = Arc::clone(&self.byte_index);
            let key_prefix = self.key_prefix.clone();
            let cfg = &self.config;
            let aggressive_clear = self.policy == TextEncoderPolicy::SsdLayerStream;

            hidden = std::thread::scope(|scope| -> Result<MlxArray, ImageError> {
                // Bounded 1-slot channel keeps at most 1 prefetched layer (~360 MiB) queued.
                let (tx, rx) = mpsc::sync_channel::<Result<PrefetchedLayerBytes, ImageError>>(1);
                let io_index = Arc::clone(&byte_index);
                let io_prefix = key_prefix.clone();

                let io_handle = scope.spawn(move || {
                    let files_res: Result<Vec<File>, std::io::Error> = io_index
                        .shard_paths
                        .iter()
                        .map(File::open)
                        .collect();
                    let files = match files_res {
                        Ok(f) => f,
                        Err(e) => {
                            let _ = tx.send(Err(ImageError::Io(e)));
                            return;
                        }
                    };
                    for layer_idx in 0..num_layers {
                        let res = PrefetchedLayerBytes::read_layer(
                            &io_index,
                            &files,
                            &io_prefix,
                            layer_idx,
                        );
                        let is_err = res.is_err();
                        if tx.send(res).is_err() || is_err {
                            break;
                        }
                    }
                });

                let mut cur_layer = {
                    let raw = rx.recv().map_err(|_| {
                        ImageError::Other("text encoder prefetch thread terminated early".into())
                    })??;
                    Qwen3VLLayer::from_prefetched(raw, cfg)?
                };
                let mut cur_hidden = hidden;

                for layer_idx in 0..num_layers {
                    let out = cur_layer.forward(&cur_hidden, attn_mask)?;
                    // Submit layer `layer_idx` asynchronously so GPU computes while we build layer `layer_idx + 1`.
                    async_eval(&[&out])?;

                    let next_layer = if layer_idx + 1 < num_layers {
                        let raw_next = rx.recv().map_err(|_| {
                            ImageError::Other(format!(
                                "text encoder prefetch channel closed before layer {}",
                                layer_idx + 1
                            ))
                        })??;
                        Some(Qwen3VLLayer::from_prefetched(raw_next, cfg)?)
                    } else {
                        None
                    };

                    // Ensure `layer_idx` finishes before dropping its weights.
                    out.eval()?;
                    drop(cur_layer);
                    cur_hidden = out;

                    if aggressive_clear || (layer_idx + 1) % 2 == 0 {
                        let _ = safe_clear_cache();
                    }

                    if let Some(nl) = next_layer {
                        cur_layer = nl;
                    } else {
                        break;
                    }
                }

                drop(rx);
                let _ = io_handle.join();
                Ok(cur_hidden)
            })?;
        }

        // 3. Optional final RMSNorm (default OFF for official Diffusers/ComfyUI alignment).
        let final_out = if self.apply_final_norm {
            let norm_cfg = RmsNormConfig {
                eps: self.config.rms_norm_eps,
                zero_centered_unshifted: false,
                group_size: None,
                compute_f32: true,
            };
            let norm = RmsNorm::from_weight(
                self.loader
                    .load_tensor(&format!("{}norm.weight", self.key_prefix))?,
                norm_cfg,
            )?;
            let out = norm.forward(&hidden)?;
            out.eval()?;
            out
        } else {
            hidden
        };

        self.loader.advise_dontneed();
        let _ = safe_clear_cache();
        Ok(final_out)
    }
}

/// Builds an additive `[B, 1, max_len, max_len]` `Float32` causal + right-padding mask for
/// batched text encoding.
///
/// Key `k` is visible to query `q` in batch item `b` iff `k <= q && k < lengths[b]`.
/// Since every sequence has `lengths[b] >= 1`, `k = 0` is always visible for every query row,
/// guaranteeing finite softmax denominators even on padded trailing queries.
pub fn build_causal_padding_mask_f32(
    lengths: &[usize],
    max_len: usize,
) -> Result<MlxArray, MlxError> {
    let b = lengths.len();
    let mut mask = vec![f32::NEG_INFINITY; b * max_len * max_len];
    for (bi, &seq_len) in lengths.iter().enumerate() {
        let valid_len = seq_len.max(1).min(max_len);
        let batch_base = bi * max_len * max_len;
        for q in 0..max_len {
            let row_base = batch_base + q * max_len;
            let k_end = (q + 1).min(valid_len);
            for k in 0..k_end {
                mask[row_base + k] = 0.0;
            }
        }
    }
    MlxArray::from_slice_f32(&mask, &[b as i32, 1, max_len as i32, max_len as i32])
}

fn detect_text_encoder_prefix(loader: &SafetensorsLoader) -> Result<String, ImageError> {
    for candidate in ["model.language_model.", "language_model.", ""] {
        if loader.contains(&format!("{candidate}layers.0.input_layernorm.weight")) {
            return Ok(candidate.to_string());
        }
    }
    Err(ImageError::Other(
        "could not locate Qwen3-VL language_model layers in text_encoder safetensors".to_string(),
    ))
}
