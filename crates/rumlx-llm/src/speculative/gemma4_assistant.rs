//! Stateless 4-layer Gemma 4 Assistant MTP Drafter (`Gemma4AssistantDrafter`).
//!
//! Aligned with:
//! - `3rd/omlx/omlx/patches/mlx_vlm_mtp/gemma4_vlm_runtime.py`
//! - `3rd/omlx/tests/test_gemma4_vlm_mtp_runtime.py`
//! - `3rd/omlx/tests/test_oq_combine.py`
//! - `3rd/mlx-audio/mlx_audio/lm/models/rope_utils.py` (`ProportionalRoPE`)
//!
//! **Key invariants**:
//! 1. **Stateless (`make_mtp_cache == []`)**: every assistant layer has `has_kv = false` and
//!    attends directly over the backbone's last sliding-attention and last full-attention K/V
//!    banks (`Gemma4SharedKvBank`).
//! 2. **Consumes `HiddenTapKind::PostFinalNorm`**: on step 0 takes the backbone's post-final-norm
//!    hidden state `h[:, -1:, :]`, concatenated with `embed_tokens(next_tok) * sqrt(backbone_hidden)`;
//!    on chained steps `1..draft_k` feeds back `head_hidden = post_projection(norm(x))`.
//! 3. **Constant query position `valid_len - 1`**: query RoPE always evaluates at
//!    `max(valid_len - 1, 0)` (the last committed token slot).
//! 4. **Logical-time rotating ring rollback**: `Gemma4SharedKvSlice::trim_logical_tail` first
//!    un-rotates any wrapped sliding ring `[write_ptr..W, 0..write_ptr]` into strict chronological
//!    logical-time order `[oldest..newest]` before slicing off the `rejected` trailing slots.

use std::any::Any;

use rumlx_mlx::metallib::metal_is_available;
use rumlx_mlx::nn::{MaybeQuantizedEmbedding, MaybeQuantizedLinear, RmsNorm, RmsNormConfig};
use rumlx_mlx::kernels::gemma4::gemma4_geglu;
use rumlx_mlx::{Dtype, MlxArray, MlxError, SafetensorsLoader, fast, ops};
use serde_json::Value;

use crate::traits::SpeculativeDraftState;

// ============================================================================
// 1. Gemma 4 Proportional & Default RoPE (`rope_utils.py:200-234`)
// ============================================================================

/// Computes `ProportionalRoPE` frequencies matching
/// `3rd/mlx-audio/mlx_audio/lm/models/rope_utils.py:200-222`:
/// - Rotated half-dims `0..rotated_dims/2`: `factor * base^(2*i / dims)`
/// - Unrotated half-dims `rotated_dims/2..dims/2`: `+inf` (zero angle -> identity)
pub fn compute_proportional_rope_freqs(
    dims: usize,
    rotated_dims: usize,
    base: f32,
    factor: f32,
) -> Vec<f32> {
    let half = dims / 2;
    let rot_half = (rotated_dims.min(dims)) / 2;
    let mut freqs = Vec::with_capacity(half);
    for i in 0..rot_half {
        let exp = (2.0 * (i as f64)) / (dims.max(1) as f64);
        freqs.push((factor as f64 * (base as f64).powf(exp)) as f32);
    }
    freqs.resize(half, f32::INFINITY);
    freqs
}

/// Gemma 4 per-layer RoPE supporting both sliding `"default"` and global `"proportional"` modes.
#[derive(Debug, Clone)]
pub struct Gemma4Rope {
    pub dims: i32,
    pub traditional: bool,
    pub base: f32,
    pub scale: f32,
    pub freqs: Option<MlxArray>,
}

impl Gemma4Rope {
    pub fn new(
        dims: usize,
        rope_type: &str,
        base: f32,
        partial_rotary_factor: f32,
        factor: f32,
        traditional: bool,
    ) -> Result<Self, MlxError> {
        let factor = if factor > 0.0 { factor } else { 1.0 };
        if rope_type.eq_ignore_ascii_case("proportional") {
            let rotated_dims = (((dims as f32) * partial_rotary_factor).round() as usize)
                .clamp(2, dims)
                & !1;
            let freqs = compute_proportional_rope_freqs(dims, rotated_dims, base, factor);
            let freqs_arr = MlxArray::from_slice_f32(&freqs, &[freqs.len() as i32])?;
            Ok(Self {
                dims: dims as i32,
                traditional,
                base,
                scale: 1.0,
                freqs: Some(freqs_arr),
            })
        } else {
            let scale = if rope_type.eq_ignore_ascii_case("linear") {
                1.0 / factor
            } else {
                1.0
            };
            let rot_dims = (((dims as f32) * partial_rotary_factor).round() as usize)
                .clamp(2, dims)
                & !1;
            Ok(Self {
                dims: rot_dims as i32,
                traditional,
                base,
                scale,
                freqs: None,
            })
        }
    }

    pub fn forward(&self, x: &MlxArray, offset: i32) -> Result<MlxArray, MlxError> {
        if let Some(ref freqs) = self.freqs {
            fast::rope(x, self.dims, self.traditional, None, 1.0, offset, Some(freqs))
        } else {
            fast::rope(
                x,
                self.dims,
                self.traditional,
                Some(self.base),
                self.scale,
                offset,
                None,
            )
        }
    }
}

// ============================================================================
// 2. Shared KV Bank & Logical-Time Rotating Ring Trimming
// ============================================================================

/// Single shared K/V bank captured from either the backbone's last sliding-attention layer
/// (rotating ring of capacity `W`) or last full-attention layer (linear KV buffer).
#[derive(Debug, Clone)]
pub struct Gemma4SharedKvSlice {
    /// `[B, H_kv, S_stored, D]`
    pub keys: MlxArray,
    /// `[B, H_kv, S_stored, D]`
    pub values: MlxArray,
    /// Physical next-write index inside the ring when `is_wrapped == true` (otherwise `S_stored`).
    pub ring_write_ptr: usize,
    /// `true` when `keys`/`values` are stored in physical rotated ring order
    /// (`[oldest..newest]` begins at `ring_write_ptr`, wraps through `0..ring_write_ptr`).
    pub is_wrapped: bool,
    /// Total logical sequence length committed up to this snapshot.
    pub logical_len: usize,
    /// Sliding window capacity `Some(W)` for sliding layers, `None` for full attention.
    pub window_size: Option<usize>,
}

impl Gemma4SharedKvSlice {
    /// Returns `(keys, values)` guaranteed to be ordered in strict chronological logical-time
    /// order `[oldest .. newest]`.
    pub fn to_logical_order(&self) -> Result<(MlxArray, MlxArray), MlxError> {
        let stored = self.keys.dim(2) as usize;
        if !self.is_wrapped || self.ring_write_ptr == 0 || self.ring_write_ptr >= stored {
            return Ok((self.keys.clone(), self.values.clone()));
        }
        let wp = self.ring_write_ptr as i32;
        let s = stored as i32;
        let k_old = self.keys.slice_axis(2, wp, s)?;
        let k_new = self.keys.slice_axis(2, 0, wp)?;
        let v_old = self.values.slice_axis(2, wp, s)?;
        let v_new = self.values.slice_axis(2, 0, wp)?;
        let k_log = ops::concatenate(&[&k_old, &k_new], 2)?;
        let v_log = ops::concatenate(&[&v_old, &v_new], 2)?;
        Ok((k_log, v_log))
    }

    /// Trims `rejected` trailing speculative tokens strictly in **logical time order**:
    /// first un-rotates any wrapped sliding ring so `[oldest .. newest]` is contiguous, then
    /// drops the newest `rejected` logical entries from the tail.
    pub fn trim_logical_tail(&self, rejected: usize) -> Result<Self, MlxError> {
        let (k_log, v_log) = self.to_logical_order()?;
        let stored = k_log.dim(2) as usize;
        let keep = stored.saturating_sub(rejected);
        let (k_trim, v_trim) = if keep == stored {
            (k_log, v_log)
        } else {
            (
                k_log.slice_axis(2, 0, keep as i32)?,
                v_log.slice_axis(2, 0, keep as i32)?,
            )
        };
        Ok(Self {
            keys: k_trim,
            values: v_trim,
            ring_write_ptr: keep,
            is_wrapped: false,
            logical_len: self.logical_len.saturating_sub(rejected),
            window_size: self.window_size,
        })
    }
}

/// Combined last-sliding and last-full shared K/V banks consumed by stateless
/// [`Gemma4AssistantDrafter`].
#[derive(Debug, Clone)]
pub struct Gemma4SharedKvBank {
    pub sliding: Option<Gemma4SharedKvSlice>,
    pub full: Option<Gemma4SharedKvSlice>,
    /// Committed logical sequence length of the backbone (`valid_len`).
    pub valid_len: usize,
}

impl Gemma4SharedKvBank {
    /// Constant query position for the stateless assistant head (`max(valid_len - 1, 0)`).
    #[inline]
    pub fn query_position(&self) -> usize {
        self.valid_len.saturating_sub(1)
    }

    /// Trims `rejected` trailing speculative tokens from both sliding (un-rotated logical ring)
    /// and full attention banks.
    pub fn trim_logical_tail(&self, rejected: usize) -> Result<Self, MlxError> {
        if rejected == 0 {
            return Ok(self.clone());
        }
        let sliding = match &self.sliding {
            Some(s) => Some(s.trim_logical_tail(rejected)?),
            None => None,
        };
        let full = match &self.full {
            Some(f) => Some(f.trim_logical_tail(rejected)?),
            None => None,
        };
        Ok(Self {
            sliding,
            full,
            valid_len: self.valid_len.saturating_sub(rejected),
        })
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(ref s) = self.sliding {
            out.push(&s.keys);
            out.push(&s.values);
        }
        if let Some(ref f) = self.full {
            out.push(&f.keys);
            out.push(&f.values);
        }
    }
}

// ============================================================================
// 3. Gemma4AssistantConfig & Stateless 4-Layer Drafter
// ============================================================================

/// Configuration for `gemma4_assistant` / `gemma4_unified_assistant` embedded at
/// `text_config.mtp_assistant_config` or loaded standalone.
#[derive(Debug, Clone)]
pub struct Gemma4AssistantConfig {
    pub model_type: String,
    pub backbone_hidden_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub num_key_value_heads: usize,
    pub num_global_key_value_heads: Option<usize>,
    pub sliding_window: usize,
    pub layer_types: Vec<String>,
    pub rms_norm_eps: f32,
    pub block_size: usize,
    pub rope_traditional: bool,
    pub sliding_rope_theta: f32,
    pub sliding_partial_rotary_factor: f32,
    pub sliding_rope_type: String,
    pub sliding_rope_factor: f32,
    pub global_rope_theta: f32,
    pub global_partial_rotary_factor: f32,
    pub global_rope_type: String,
    pub global_rope_factor: f32,
}

impl Gemma4AssistantConfig {
    pub fn from_json_value(root: &Value, fallback_backbone_hidden: usize) -> Option<Self> {
        let obj = root.as_object()?;
        let tc = obj
            .get("text_config")
            .and_then(Value::as_object)
            .unwrap_or(obj);
        let get_usize = |k: &str, d: usize| -> usize {
            tc.get(k)
                .or_else(|| obj.get(k))
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .unwrap_or(d)
        };
        let get_f32 = |k: &str, d: f32| -> f32 {
            tc.get(k)
                .or_else(|| obj.get(k))
                .and_then(Value::as_f64)
                .map(|v| v as f32)
                .unwrap_or(d)
        };
        let get_bool = |k: &str, d: bool| -> bool {
            tc.get(k)
                .or_else(|| obj.get(k))
                .and_then(Value::as_bool)
                .unwrap_or(d)
        };

        let num_hidden_layers = get_usize("num_hidden_layers", 4);
        if num_hidden_layers == 0 {
            return None;
        }
        let model_type = obj
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or("gemma4_assistant")
            .to_string();
        let backbone_hidden_size = get_usize("backbone_hidden_size", fallback_backbone_hidden);
        let hidden_size = get_usize("hidden_size", 1024);
        let intermediate_size = get_usize("intermediate_size", hidden_size * 4);
        let num_attention_heads = get_usize("num_attention_heads", 8);
        let head_dim = get_usize("head_dim", 256);
        let global_head_dim = get_usize("global_head_dim", 512);
        let num_key_value_heads = get_usize("num_key_value_heads", 2);
        let num_global_key_value_heads = tc
            .get("num_global_key_value_heads")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        let sliding_window = get_usize("sliding_window", 512);
        let sliding_window_pattern = get_usize("sliding_window_pattern", 4).max(1);
        let rms_norm_eps = get_f32("rms_norm_eps", 1e-6);
        let block_size = get_usize("block_size", 4).max(2);
        let rope_traditional = get_bool("rope_traditional", false);

        let layer_types = if let Some(arr) = tc.get("layer_types").and_then(Value::as_array) {
            arr.iter()
                .map(|v| v.as_str().unwrap_or("sliding_attention").to_string())
                .collect()
        } else {
            (0..num_hidden_layers)
                .map(|i| {
                    if (i + 1) % sliding_window_pattern == 0 {
                        "full_attention".to_string()
                    } else {
                        "sliding_attention".to_string()
                    }
                })
                .collect()
        };

        let rope_params = tc.get("rope_parameters").and_then(Value::as_object);
        let parse_rope = |key: &str, def_theta: f32, def_prf: f32, def_type: &str| {
            let sub = rope_params
                .and_then(|rp| rp.get(key))
                .and_then(Value::as_object);
            let theta = sub
                .and_then(|s| s.get("rope_theta").and_then(Value::as_f64))
                .map(|v| v as f32)
                .unwrap_or(def_theta);
            let prf = sub
                .and_then(|s| s.get("partial_rotary_factor").and_then(Value::as_f64))
                .map(|v| v as f32)
                .unwrap_or(def_prf);
            let rtype = sub
                .and_then(|s| {
                    s.get("rope_type")
                        .or_else(|| s.get("type"))
                        .and_then(Value::as_str)
                })
                .unwrap_or(def_type)
                .to_string();
            let factor = sub
                .and_then(|s| s.get("factor").and_then(Value::as_f64))
                .map(|v| v as f32)
                .unwrap_or(1.0);
            (theta, prf, rtype, factor)
        };
        let (sliding_rope_theta, sliding_partial_rotary_factor, sliding_rope_type, sliding_rope_factor) =
            parse_rope("sliding_attention", 10_000.0, 1.0, "default");
        let (global_rope_theta, global_partial_rotary_factor, global_rope_type, global_rope_factor) =
            parse_rope("full_attention", 1_000_000.0, 0.25, "proportional");

        Some(Self {
            model_type,
            backbone_hidden_size,
            hidden_size,
            num_hidden_layers,
            intermediate_size,
            num_attention_heads,
            head_dim,
            global_head_dim,
            num_key_value_heads,
            num_global_key_value_heads,
            sliding_window,
            layer_types,
            rms_norm_eps,
            block_size,
            rope_traditional,
            sliding_rope_theta,
            sliding_partial_rotary_factor,
            sliding_rope_type,
            sliding_rope_factor,
            global_rope_theta,
            global_partial_rotary_factor,
            global_rope_type,
            global_rope_factor,
        })
    }

    pub fn max_draft_tokens(&self) -> usize {
        self.block_size.saturating_sub(1).max(1)
    }
}

#[inline]
fn run_geglu(gate: &MlxArray, up: &MlxArray) -> Result<MlxArray, MlxError> {
    if metal_is_available()
        && matches!(
            gate.dtype(),
            Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32
        )
    {
        gemma4_geglu(gate, up)
    } else {
        ops::gelu_approx(gate)?.mul(up)
    }
}

/// Single stateless decoder layer inside [`Gemma4AssistantDrafter`] (`has_kv = false`).
#[derive(Debug, Clone)]
pub struct Gemma4AssistantLayer {
    pub is_sliding: bool,
    pub num_heads: i32,
    pub head_dim: i32,
    pub input_layernorm: RmsNorm,
    pub post_attention_layernorm: RmsNorm,
    pub pre_feedforward_layernorm: RmsNorm,
    pub post_feedforward_layernorm: RmsNorm,
    pub q_proj: MaybeQuantizedLinear,
    pub q_norm: RmsNorm,
    pub o_proj: MaybeQuantizedLinear,
    pub rope: Gemma4Rope,
    pub gate_proj: MaybeQuantizedLinear,
    pub up_proj: MaybeQuantizedLinear,
    pub down_proj: MaybeQuantizedLinear,
    pub layer_scalar: MlxArray,
}

impl Gemma4AssistantLayer {
    pub fn forward(
        &self,
        x: &MlxArray,
        shared_kv: &Gemma4SharedKvBank,
    ) -> Result<MlxArray, MlxError> {
        let shape = x.shape();
        let (b, l) = (shape[0], shape[1]);
        let kv_slice = if self.is_sliding {
            shared_kv.sliding.as_ref().or(shared_kv.full.as_ref())
        } else {
            shared_kv.full.as_ref().or(shared_kv.sliding.as_ref())
        }
        .ok_or_else(|| {
            MlxError::InvalidArg(
                "Gemma4AssistantLayer requires backbone shared K/V bank (sliding/full)".into(),
            )
        })?;

        let (keys, values) = kv_slice.to_logical_order()?;
        let query_pos = shared_kv.query_position() as i32;

        let residual = x;
        let h = self.input_layernorm.forward(x)?;
        let q = self
            .q_proj
            .forward(&h)?
            .reshape(&[b, l, self.num_heads, self.head_dim])?;
        let q = self.q_norm.forward(&q)?.transpose_axes(&[0, 2, 1, 3])?;
        let q = self.rope.forward(&q, query_pos)?;

        // Match key/value dtype to query if needed.
        let k_use = if keys.dtype() == q.dtype() {
            keys
        } else {
            keys.astype(q.dtype())?
        };
        let v_use = if values.dtype() == q.dtype() {
            values
        } else {
            values.astype(q.dtype())?
        };

        // Gemma 4 uses `scale = 1.0` after `q_norm` and `k_norm`.
        let attn = fast::scaled_dot_product_attention(&q, &k_use, &v_use, 1.0, "", None, None)?;
        let attn = attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, l, self.num_heads * self.head_dim])?;
        let attn_out = self.o_proj.forward(&attn)?;
        let attn_out = self.post_attention_layernorm.forward(&attn_out)?;
        let h = residual.add(&attn_out)?;

        let residual2 = h.clone();
        let ff_in = self.pre_feedforward_layernorm.forward(&h)?;
        let g = self.gate_proj.forward(&ff_in)?;
        let u = self.up_proj.forward(&ff_in)?;
        let act = run_geglu(&g, &u)?;
        let ff = self.down_proj.forward(&act)?;
        let ff = self.post_feedforward_layernorm.forward(&ff)?;
        let out = residual2.add(&ff)?;

        let ls = if self.layer_scalar.dtype() == out.dtype() {
            self.layer_scalar.clone()
        } else {
            self.layer_scalar.astype(out.dtype())?
        };
        out.mul(&ls)
    }
}

/// Stateless 4-layer Gemma 4 Assistant MTP Drafter (`gemma4_vlm_runtime.py`).
#[derive(Debug, Clone)]
pub struct Gemma4AssistantDrafter {
    pub config: Gemma4AssistantConfig,
    pub pre_projection: MaybeQuantizedLinear,
    pub layers: Vec<Gemma4AssistantLayer>,
    pub norm: RmsNorm,
    pub post_projection: MaybeQuantizedLinear,
    pub input_embed_scale: f32,
}

fn load_norm_1c(loader: &SafetensorsLoader, key: &str, eps: f32) -> Result<RmsNorm, MlxError> {
    let w = loader.load_tensor(key)?;
    RmsNorm::from_weight(
        w,
        RmsNormConfig {
            eps,
            zero_centered_unshifted: false,
            group_size: None,
            compute_f32: false,
        },
    )
}

impl Gemma4AssistantDrafter {
    /// Loads a merged (`language_model.mtp.*` / `mtp.*`) or standalone (`""`) Gemma 4
    /// assistant head from `SafetensorsLoader`.
    pub fn load_from_safetensors(
        loader: &SafetensorsLoader,
        prefix: &str,
        config: Gemma4AssistantConfig,
    ) -> Result<Self, MlxError> {
        let p = |suffix: &str| -> String {
            if prefix.is_empty() {
                suffix.to_string()
            } else {
                format!("{prefix}.{suffix}")
            }
        };

        let pre_projection = loader.load_linear(&p("pre_projection"))?;
        let post_projection = loader.load_linear(&p("post_projection"))?;
        let norm = load_norm_1c(loader, &p("model.norm.weight"), config.rms_norm_eps)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for l in 0..config.num_hidden_layers {
            let lp = p(&format!("model.layers.{l}"));
            let is_sliding = config
                .layer_types
                .get(l)
                .map(|s| s == "sliding_attention")
                .unwrap_or(true);
            let head_dim = if is_sliding {
                config.head_dim
            } else {
                config.global_head_dim
            };
            let rope = if is_sliding {
                Gemma4Rope::new(
                    head_dim,
                    &config.sliding_rope_type,
                    config.sliding_rope_theta,
                    config.sliding_partial_rotary_factor,
                    config.sliding_rope_factor,
                    config.rope_traditional,
                )?
            } else {
                Gemma4Rope::new(
                    head_dim,
                    &config.global_rope_type,
                    config.global_rope_theta,
                    config.global_partial_rotary_factor,
                    config.global_rope_factor,
                    config.rope_traditional,
                )?
            };

            let input_layernorm =
                load_norm_1c(loader, &format!("{lp}.input_layernorm.weight"), config.rms_norm_eps)?;
            let post_attention_layernorm = load_norm_1c(
                loader,
                &format!("{lp}.post_attention_layernorm.weight"),
                config.rms_norm_eps,
            )?;
            let pre_feedforward_layernorm = load_norm_1c(
                loader,
                &format!("{lp}.pre_feedforward_layernorm.weight"),
                config.rms_norm_eps,
            )?;
            let post_feedforward_layernorm = load_norm_1c(
                loader,
                &format!("{lp}.post_feedforward_layernorm.weight"),
                config.rms_norm_eps,
            )?;
            let q_proj = loader.load_linear(&format!("{lp}.self_attn.q_proj"))?;
            let q_norm =
                load_norm_1c(loader, &format!("{lp}.self_attn.q_norm.weight"), config.rms_norm_eps)?;
            let o_proj = loader.load_linear(&format!("{lp}.self_attn.o_proj"))?;
            let gate_proj = loader.load_linear(&format!("{lp}.mlp.gate_proj"))?;
            let up_proj = loader.load_linear(&format!("{lp}.mlp.up_proj"))?;
            let down_proj = loader.load_linear(&format!("{lp}.mlp.down_proj"))?;
            let layer_scalar = loader
                .load_tensor_opt(&format!("{lp}.layer_scalar"))?
                .unwrap_or(MlxArray::ones(&[1], Dtype::Float32)?);

            layers.push(Gemma4AssistantLayer {
                is_sliding,
                num_heads: config.num_attention_heads as i32,
                head_dim: head_dim as i32,
                input_layernorm,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                post_feedforward_layernorm,
                q_proj,
                q_norm,
                o_proj,
                rope,
                gate_proj,
                up_proj,
                down_proj,
                layer_scalar,
            });
        }

        let input_embed_scale = (config.backbone_hidden_size as f32).sqrt();
        Ok(Self {
            config,
            pre_projection,
            layers,
            norm,
            post_projection,
            input_embed_scale,
        })
    }

    /// Runs one stateless single-position assistant forward step:
    /// - Consumes `post_norm_hidden[:, -1:, :]` (`HiddenTapKind::PostFinalNorm` on step 0 or
    ///   previous `head_hidden` on chained steps `>= 1`)
    /// - Concatenates `[embed_tokens(next_token_id) * sqrt(backbone_hidden), h]`
    /// - Queries backbone `shared_kv` at constant query position `valid_len - 1`
    /// - Returns `(head_hidden [1, 1, backbone_hidden], logits [1, 1, vocab])`.
    pub fn forward_step<F>(
        &self,
        post_norm_hidden: &MlxArray,
        next_token_id: &MlxArray,
        embed_tokens: &MaybeQuantizedEmbedding,
        lm_head_fn: F,
        shared_kv: &Gemma4SharedKvBank,
    ) -> Result<(MlxArray, MlxArray), MlxError>
    where
        F: FnOnce(&MlxArray) -> Result<MlxArray, MlxError>,
    {
        let seq = post_norm_hidden.dim(1);
        let h = if seq > 1 {
            post_norm_hidden.slice_axis(1, seq - 1, seq)?
        } else {
            post_norm_hidden.clone()
        };
        let ids = if next_token_id.ndim() == 2 && next_token_id.dim(1) > 1 {
            let n = next_token_id.dim(1);
            next_token_id.slice_axis(1, n - 1, n)?
        } else if next_token_id.ndim() == 1 {
            next_token_id.reshape(&[1, 1])?
        } else {
            next_token_id.clone()
        };

        let raw_emb = embed_tokens.forward(&ids)?;
        let scale_arr = MlxArray::from_f32(self.input_embed_scale).astype(raw_emb.dtype())?;
        let tok_emb = raw_emb.mul(&scale_arr)?;
        let tok_emb_t = if tok_emb.dtype() == h.dtype() {
            tok_emb
        } else {
            tok_emb.astype(h.dtype())?
        };

        let fused_in = ops::concatenate(&[&tok_emb_t, &h], -1)?;
        let mut x = self.pre_projection.forward(&fused_in)?;
        for layer in &self.layers {
            x = layer.forward(&x, shared_kv)?;
        }
        let normed = self.norm.forward(&x)?;
        let head_hidden = self.post_projection.forward(&normed)?;
        let logits = lm_head_fn(&head_hidden)?;
        Ok((head_hidden, logits))
    }
}

/// Per-request state container for stateless [`Gemma4AssistantDrafter`] under `LlmModel`
/// generic speculative decoding. Holds NO independent KV cache — only the latest committed
/// `PostFinalNorm` hidden vector and the backbone's post-rollback logical-time shared K/V bank.
#[derive(Debug, Default)]
pub struct Gemma4AssistantState {
    pub last_post_norm_hidden: Option<MlxArray>,
    pub shared_kv: Option<Gemma4SharedKvBank>,
}

impl Gemma4AssistantState {
    pub fn new() -> Self {
        Self::default()
    }
}

impl SpeculativeDraftState for Gemma4AssistantState {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        if let Some(ref h) = self.last_post_norm_hidden {
            out.push(h);
        }
        if let Some(ref bank) = self.shared_kv {
            bank.collect_eval_arrays(out);
        }
    }
}
