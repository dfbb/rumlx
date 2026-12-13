use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use lru::LruCache;
use rumlx_mlx::{
    Dtype, Embedding, Linear, MlxArray, MlxError, RmsNorm, RmsNormConfig, SafetensorsLoader,
    clear_cache, fast, ops,
};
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

/// Single BF16 decoder layer of Qwen3-VL-8B (`text_encoder`).
struct Qwen3VLLayer {
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    gate_proj: Linear,
    up_proj: Linear,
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
        let down_proj = Linear::from_weights(
            loader.load_tensor(&format!("{lp}.mlp.down_proj.weight"))?,
            None,
        );

        Ok(Self {
            input_layernorm,
            post_attention_layernorm,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            gate_proj,
            up_proj,
            down_proj,
            num_heads: cfg.num_attention_heads as i32,
            num_kv_heads: cfg.num_key_value_heads as i32,
            head_dim: cfg.head_dim as i32,
            rope_theta: cfg.rope_theta,
        })
    }

    fn forward(&self, hidden_states: &MlxArray) -> Result<MlxArray, MlxError> {
        let shape = hidden_states.shape();
        let bsz = shape[0];
        let seq_len = shape[1];
        let hidden_dtype = hidden_states.dtype();

        let normed = self.input_layernorm.forward(hidden_states)?;

        let q = self
            .q_proj
            .forward(&normed)?
            .reshape(&[bsz, seq_len, self.num_heads, self.head_dim])?;
        let k = self
            .k_proj
            .forward(&normed)?
            .reshape(&[bsz, seq_len, self.num_kv_heads, self.head_dim])?;
        let v = self
            .v_proj
            .forward(&normed)?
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
        // Compute causal SDPA in float32 (matching `qwen3_vl_attention.py:131-144`).
        let q_f32 = q.astype(Dtype::Float32)?;
        let k_f32 = k.astype(Dtype::Float32)?;
        let v_f32 = v.astype(Dtype::Float32)?;
        let mask_mode = if seq_len > 1 { "causal" } else { "" };
        let attn_out = fast::scaled_dot_product_attention(
            &q_f32, &k_f32, &v_f32, scale, mask_mode, None, None,
        )?
        .astype(hidden_dtype)?;

        let attn_out = attn_out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[bsz, seq_len, self.num_heads * self.head_dim])?;
        let attn_out = self.o_proj.forward(&attn_out)?;

        let h = hidden_states.add(&attn_out)?;

        let normed_mlp = self.post_attention_layernorm.forward(&h)?;
        let gate = ops::silu(&self.gate_proj.forward(&normed_mlp)?)?;
        let up = self.up_proj.forward(&normed_mlp)?;
        let mlp_out = self.down_proj.forward(&gate.mul(&up)?)?;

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

    fn forward(&self, input_ids: &MlxArray) -> Result<MlxArray, MlxError> {
        let mut h = self.embed_tokens.forward(input_ids)?;
        for layer in &self.layers {
            h = layer.forward(&h)?;
        }
        self.norm.forward(&h)
    }
}

/// Unquantized BF16 Qwen3-VL-8B prompt encoder (`skip_quantization = true`) supporting:
/// - [`TextEncoderPolicy::Resident`]: all 36 layers stay resident in unified memory (`>= 48 GB`)
/// - [`TextEncoderPolicy::UnloadAfterEncode`]: streams 1 layer at a time on cache miss and frees/clears MLX cache immediately after encode (`32–36 GB`, avoiding stacking 14.5 GiB BF16 weights on top of resident DiT + VAE)
/// - [`TextEncoderPolicy::SsdLayerStream`]: streams 1 layer at a time from mmap safetensors with tighter workspace/cache caps (`<= 24 GB`, aligned with `mflux` `Streamer(cycle=False)`)
pub struct Qwen21TextEncoder {
    config: TextEncoderConfig,
    policy: TextEncoderPolicy,
    weights_dir: PathBuf,
    key_prefix: String,
    tokenizer: Tokenizer,
    system_prefix_len: usize,
    /// Open zero-copy mmap index over `text_encoder/*.safetensors` (does not pin GPU RAM).
    loader: SafetensorsLoader,
    /// Populated eagerly only when `policy == TextEncoderPolicy::Resident`.
    resident: Option<ResidentTextModel>,
    /// LRU cache of materialized prompt embeddings.
    prompt_cache: PromptEmbeddingCache<CachedPromptEmbedding>,
}

impl Qwen21TextEncoder {
    /// Initializes the tokenizer, opens the mmap safetensors header, and eagerly loads weights
    /// only when `policy == TextEncoderPolicy::Resident`.
    pub fn load(
        model_dir: impl AsRef<Path>,
        config: TextEncoderConfig,
        policy: TextEncoderPolicy,
        cache_capacity: usize,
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
        let key_prefix = detect_text_encoder_prefix(&loader)?;

        let resident = if policy == TextEncoderPolicy::Resident {
            info!(
                layers = config.num_hidden_layers,
                policy = policy.as_str(),
                "loading unquantized BF16 Qwen3-VL-8B text encoder (skip_quantization=true)"
            );
            let model = ResidentTextModel::load(&loader, &key_prefix, &config)?;
            Some(model)
        } else {
            info!(
                layers = config.num_hidden_layers,
                policy = policy.as_str(),
                "initialized lazy/streamed BF16 Qwen3-VL-8B text encoder (0 GPU bytes preloaded)"
            );
            None
        };

        Ok(Self {
            config,
            policy,
            weights_dir,
            key_prefix,
            tokenizer,
            system_prefix_len,
            loader,
            resident,
            prompt_cache: PromptEmbeddingCache::new(cache_capacity),
        })
    }

    pub fn policy(&self) -> TextEncoderPolicy {
        self.policy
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
        if let Some(cached) = self.prompt_cache.get(prompt) {
            debug!(seq_len = cached.seq_len, "prompt embedding LRU cache hit");
            return Ok((cached, true));
        }

        let ids = self.tokenize_prompt(prompt)?;
        let total_len = ids.len();
        let drop_idx = self.system_prefix_len.min(total_len.saturating_sub(1));
        let input_ids = MlxArray::from_slice_i32(&ids, &[1, total_len as i32])?;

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
                model.forward(&input_ids)?
            }
            // Because `QwenImage21Pipeline` keeps DiT + VAE permanently resident across requests,
            // both `UnloadAfterEncode` (32–36 GB) and `SsdLayerStream` (<= 24 GB) stream the BF16
            // text encoder one layer at a time and flush MLX caches immediately afterward so peak
            // simultaneous weight residency stays bounded to `dit + vae + ~1.55 GiB`.
            TextEncoderPolicy::UnloadAfterEncode | TextEncoderPolicy::SsdLayerStream => {
                self.forward_ssd_stream(&input_ids)?
            }
        };

        let sliced = hidden.slice_axis(1, drop_idx as i32, total_len as i32)?;
        let prompt_embeds = sliced.astype(Dtype::BFloat16)?.contiguous()?;
        prompt_embeds.eval()?;

        if self.policy != TextEncoderPolicy::Resident {
            let _ = clear_cache();
        }

        let seq_len = total_len.saturating_sub(drop_idx);
        let gen_id = self.prompt_cache.alloc_id();
        let entry = CachedPromptEmbedding {
            prompt_embeds,
            seq_len,
            generation_id: gen_id,
        };
        self.prompt_cache.insert(prompt, entry.clone());
        Ok((entry, false))
    }

    /// Streams `embed_tokens` + 36 layers + final `norm` one module at a time from mmap
    /// safetensors (`Streamer(cycle=False)` semantics), evaluating and immediately dropping
    /// each layer so unified memory peak stays ~1.5 GiB instead of 15.8 GiB.
    fn forward_ssd_stream(&self, input_ids: &MlxArray) -> Result<MlxArray, MlxError> {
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
        let _ = clear_cache();

        // 2. Layer-by-layer SSD streaming (1 layer active in GPU RAM at any instant)
        for layer_idx in 0..self.config.num_hidden_layers {
            let next_hidden = {
                let layer =
                    Qwen3VLLayer::load(&self.loader, &self.key_prefix, layer_idx, &self.config)?;
                let out = layer.forward(&hidden)?;
                out.eval()?;
                out
            };
            hidden = next_hidden;
            let _ = clear_cache();
        }

        // 3. Final RMSNorm
        let norm_cfg = RmsNormConfig {
            eps: self.config.rms_norm_eps,
            zero_centered_unshifted: false,
            group_size: None,
            compute_f32: true,
        };
        let final_out = {
            let norm = RmsNorm::from_weight(
                self.loader
                    .load_tensor(&format!("{}norm.weight", self.key_prefix))?,
                norm_cfg,
            )?;
            let out = norm.forward(&hidden)?;
            out.eval()?;
            out
        };
        let _ = clear_cache();
        Ok(final_out)
    }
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
