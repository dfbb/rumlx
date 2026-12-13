use std::collections::VecDeque;
use std::path::Path;

use rumlx_core::TraceRegistry;
use rumlx_mlx::{
    Dtype, Linear, MaybeQuantizedLinear, MlxArray, MlxError, QuantConfig, QuantizedLinear,
    RmsNorm, RmsNormConfig, SafetensorsLoader, clear_cache, eval, fast, ops,
};
use tracing::{debug, info};

use crate::config::{
    GRAPH_NODE_TRANSFORMER_FIRST, ImageError, QuantizeOption, TransformerConfig,
};

/// 3-axis (frame, height, width) rotary positional embedding for `QwenImage21Transformer2DModel`.
///
/// Aligns with `3rd/mflux/src/mflux/models/qwen21/model/qwen21_transformer/qwen21_rope.py`:
/// - `theta = 10000.0`, `axes_dims_rope = [16, 56, 56]` (sum = 128 = `head_dim`, 64 angle pairs).
/// - Text tokens advance a shared position `0..text_len` on all 3 axes.
/// - Image tokens freeze the frame axis at `text_len` and use a zero-centered 2D grid
///   `[-(h - h/2) .. h/2)` × `[-(w - w/2) .. w/2)` so spatial coordinates do not drift with prompt length.
#[derive(Debug, Clone)]
pub struct Qwen21Rope {
    pub theta: f32,
    pub axes_dim: [usize; 3],
    omegas: [Vec<f32>; 3],
}

impl Qwen21Rope {
    pub fn new(theta: f32, axes_dim: [usize; 3]) -> Self {
        let make_omega = |dim: usize| -> Vec<f32> {
            let half = dim / 2;
            (0..half)
                .map(|k| {
                    let scale = (2 * k) as f32 / (dim as f32);
                    1.0 / theta.powf(scale)
                })
                .collect()
        };
        let omegas = [
            make_omega(axes_dim[0]),
            make_omega(axes_dim[1]),
            make_omega(axes_dim[2]),
        ];
        Self {
            theta,
            axes_dim,
            omegas,
        }
    }

    /// Total half-head dimension (`sum(axes_dim) / 2`, 64 for `[16, 56, 56]`).
    pub const fn half_head_dim(&self) -> usize {
        (self.axes_dim[0] + self.axes_dim[1] + self.axes_dim[2]) / 2
    }

    /// Computes `(cos, sin)` tables of shape `[text_len + img_height * img_width, sum(axes_dim) / 2]`
    /// in `Float32`.
    pub fn compute_cos_sin(
        &self,
        text_len: usize,
        img_height: usize,
        img_width: usize,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let num_img = img_height * img_width;
        let seq_len = text_len + num_img;
        let half_dim = self.half_head_dim();

        let h_start = -((img_height - img_height / 2) as i32);
        let w_start = -((img_width - img_width / 2) as i32);

        let mut cos_buf = vec![0.0f32; seq_len * half_dim];
        let mut sin_buf = vec![0.0f32; seq_len * half_dim];

        let d0 = self.omegas[0].len();
        let d1 = self.omegas[1].len();
        let d2 = self.omegas[2].len();

        // Text positions: shared [0..text_len) across all three axes.
        for pos in 0..text_len {
            let row = pos * half_dim;
            let p = pos as f32;
            for (k, &w) in self.omegas[0].iter().enumerate() {
                let a = p * w;
                cos_buf[row + k] = a.cos();
                sin_buf[row + k] = a.sin();
            }
            for (k, &w) in self.omegas[1].iter().enumerate() {
                let a = p * w;
                cos_buf[row + d0 + k] = a.cos();
                sin_buf[row + d0 + k] = a.sin();
            }
            for (k, &w) in self.omegas[2].iter().enumerate() {
                let a = p * w;
                cos_buf[row + d0 + d1 + k] = a.cos();
                sin_buf[row + d0 + d1 + k] = a.sin();
            }
        }

        // Image positions: frame = text_len, height/width centered around 0.
        let frame_f = text_len as f32;
        let frame_cos: Vec<f32> = self.omegas[0].iter().map(|&w| (frame_f * w).cos()).collect();
        let frame_sin: Vec<f32> = self.omegas[0].iter().map(|&w| (frame_f * w).sin()).collect();

        for ih in 0..img_height {
            let h_pos = (h_start + ih as i32) as f32;
            let h_cos: Vec<f32> = self.omegas[1].iter().map(|&w| (h_pos * w).cos()).collect();
            let h_sin: Vec<f32> = self.omegas[1].iter().map(|&w| (h_pos * w).sin()).collect();

            for iw in 0..img_width {
                let w_pos = (w_start + iw as i32) as f32;
                let seq_idx = text_len + ih * img_width + iw;
                let row = seq_idx * half_dim;

                cos_buf[row..row + d0].copy_from_slice(&frame_cos);
                sin_buf[row..row + d0].copy_from_slice(&frame_sin);
                cos_buf[row + d0..row + d0 + d1].copy_from_slice(&h_cos);
                sin_buf[row + d0..row + d0 + d1].copy_from_slice(&h_sin);

                for (k, &w) in self.omegas[2].iter().enumerate().take(d2) {
                    let a = w_pos * w;
                    cos_buf[row + d0 + d1 + k] = a.cos();
                    sin_buf[row + d0 + d1 + k] = a.sin();
                }
            }
        }

        let shape = [seq_len as i32, half_dim as i32];
        let cos = MlxArray::from_slice_f32(&cos_buf, &shape)?;
        let sin = MlxArray::from_slice_f32(&sin_buf, &shape)?;
        Ok((cos, sin))
    }
}

/// Applies real-form complex-pair rotary embedding (`(2k, 2k+1)` share angle `k`) in float32,
/// matching `Qwen21Attention._apply_rope` (`qwen21_attention.py:231-243`).
///
/// - `x`: `[B, L, H, D]`
/// - `cos`, `sin`: `[L, D/2]` (Float32)
pub fn apply_qwen21_rope(
    x: &MlxArray,
    cos: &MlxArray,
    sin: &MlxArray,
) -> Result<MlxArray, MlxError> {
    let orig_dtype = x.dtype();
    let shape = x.shape();
    let b = shape[0];
    let l = shape[1];
    let h = shape[2];
    let d = shape[3];
    let half = d / 2;

    let x_f32 = x.astype(Dtype::Float32)?.reshape(&[b, l, h, half, 2])?;
    let x_real = x_f32.slice_axis(4, 0, 1)?.squeeze_axis(4)?;
    let x_imag = x_f32.slice_axis(4, 1, 2)?.squeeze_axis(4)?;

    let freqs_cos = cos.reshape(&[1, l, 1, half])?;
    let freqs_sin = sin.reshape(&[1, l, 1, half])?;

    let out_real = x_real.mul(&freqs_cos)?.sub(&x_imag.mul(&freqs_sin)?)?;
    let out_imag = x_real.mul(&freqs_sin)?.add(&x_imag.mul(&freqs_cos)?)?;

    let paired = ops::stack(&[&out_real, &out_imag], -1)?;
    paired.reshape(&[b, l, h, d])?.astype(orig_dtype)
}

/// Sinusoidal timestep projection + 2-layer SiLU MLP (`qwen21_time_text_embed.py`).
struct Qwen21TimeTextEmbed {
    freqs: MlxArray,
    time_factor: f32,
    linear_1: MaybeQuantizedLinear,
    linear_2: MaybeQuantizedLinear,
}

impl Qwen21TimeTextEmbed {
    fn load(loader: &SafetensorsLoader) -> Result<Self, MlxError> {
        let half = 128usize;
        let max_period = 10_000.0f32;
        let freqs_vec: Vec<f32> = (0..half)
            .map(|i| (-max_period.ln() * (i as f32) / (half as f32)).exp())
            .collect();
        let freqs = MlxArray::from_slice_f32(&freqs_vec, &[1, half as i32])?;

        // Keep timestep embedder unquantized for exact modulation accuracy.
        let linear_1 = load_linear_with_quant(
            loader,
            "time_text_embed.timestep_embedder.linear_1",
            None,
        )?;
        let linear_2 = load_linear_with_quant(
            loader,
            "time_text_embed.timestep_embedder.linear_2",
            None,
        )?;

        Ok(Self {
            freqs,
            time_factor: 1000.0,
            linear_1,
            linear_2,
        })
    }

    fn forward(&self, timestep_rows: &MlxArray) -> Result<MlxArray, MlxError> {
        let t_f32 = timestep_rows
            .astype(Dtype::Float32)?
            .reshape(&[timestep_rows.size() as i32, 1])?;
        let args = t_f32
            .mul(&MlxArray::from_f32(self.time_factor))?
            .mul(&self.freqs)?;
        let cos = ops::cos(&args)?;
        let sin = ops::sin(&args)?;
        // Qwen-Image-2.1 places cos in the first half and sin in the second half.
        let proj = ops::concatenate(&[&cos, &sin], -1)?.astype(Dtype::BFloat16)?;
        let h = ops::silu(&self.linear_1.forward(&proj)?)?;
        self.linear_2.forward(&h)
    }
}

/// Text conditioning projection with zero-centered RMSNorm (`qwen21_text_projection.py`).
struct Qwen21TextProjection {
    text_norm: RmsNorm,
    in_layer: MaybeQuantizedLinear,
    out_layer: MaybeQuantizedLinear,
}

impl Qwen21TextProjection {
    fn load(
        loader: &SafetensorsLoader,
        eps: f32,
        quant: Option<QuantConfig>,
    ) -> Result<Self, MlxError> {
        // Checkpoint `txt_in.text_norm.weight` is zero-centered (median ~ -0.82 -> effective ~ 0.18).
        let text_norm = RmsNorm::from_weight(
            loader.load_tensor("txt_in.text_norm.weight")?,
            RmsNormConfig {
                eps,
                zero_centered_unshifted: true,
                group_size: None,
                compute_f32: true,
            },
        )?;
        let in_layer = load_linear_with_quant(loader, "txt_in.in_layer", quant)?;
        let out_layer = load_linear_with_quant(loader, "txt_in.out_layer", quant)?;
        Ok(Self {
            text_norm,
            in_layer,
            out_layer,
        })
    }

    fn forward(&self, encoder_hidden_states: &MlxArray) -> Result<MlxArray, MlxError> {
        let h = self.text_norm.forward(encoder_hidden_states)?;
        let h = self.in_layer.forward(&h)?;
        let h = ops::gelu_approx(&h)?;
        self.out_layer.forward(&h)
    }
}

/// Multi-head self-attention for `QwenImage21TransformerBlock` (`qwen21_attention.py`).
struct Qwen21Attention {
    to_q: MaybeQuantizedLinear,
    to_k: MaybeQuantizedLinear,
    to_v: MaybeQuantizedLinear,
    to_out: MaybeQuantizedLinear,
    norm_q: RmsNorm,
    norm_k: RmsNorm,
    num_heads: i32,
    head_dim: i32,
}

impl Qwen21Attention {
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
        quant: Option<QuantConfig>,
    ) -> Result<Self, MlxError> {
        let to_q = load_linear_with_quant(loader, &format!("{prefix}.to_q"), quant)?;
        let to_k = load_linear_with_quant(loader, &format!("{prefix}.to_k"), quant)?;
        let to_v = load_linear_with_quant(loader, &format!("{prefix}.to_v"), quant)?;
        let to_out = load_linear_with_quant(loader, &format!("{prefix}.to_out.0"), quant)?;

        // Q/K norms in QwenImage21Attention are standard 1-centered RMSNorms (median ~ 1.13).
        let norm_cfg = RmsNormConfig::standard(eps);
        let norm_q = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.norm_q.weight"))?,
            norm_cfg,
        )?;
        let norm_k = RmsNorm::from_weight(
            loader.load_tensor(&format!("{prefix}.norm_k.weight"))?,
            norm_cfg,
        )?;

        Ok(Self {
            to_q,
            to_k,
            to_v,
            to_out,
            norm_q,
            norm_k,
            num_heads: num_heads as i32,
            head_dim: head_dim as i32,
        })
    }

    fn project_qkv(
        &self,
        hidden_states: &MlxArray,
        rope_cos: &MlxArray,
        rope_sin: &MlxArray,
    ) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
        let shape = hidden_states.shape();
        let b = shape[0];
        let l = shape[1];

        let q = self
            .to_q
            .forward(hidden_states)?
            .reshape(&[b, l, self.num_heads, self.head_dim])?;
        let k = self
            .to_k
            .forward(hidden_states)?
            .reshape(&[b, l, self.num_heads, self.head_dim])?;
        let v = self
            .to_v
            .forward(hidden_states)?
            .reshape(&[b, l, self.num_heads, self.head_dim])?;

        let q = self.norm_q.forward(&q)?;
        let k = self.norm_k.forward(&k)?;

        let q = apply_qwen21_rope(&q, rope_cos, rope_sin)?.transpose_axes(&[0, 2, 1, 3])?;
        let k = apply_qwen21_rope(&k, rope_cos, rope_sin)?.transpose_axes(&[0, 2, 1, 3])?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;
        Ok((q, k, v))
    }

    fn unproject(&self, attn_out: &MlxArray) -> Result<MlxArray, MlxError> {
        let shape = attn_out.shape();
        let b = shape[0];
        let l = shape[2];
        let flat = attn_out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, l, self.num_heads * self.head_dim])?;
        self.to_out.forward(&flat)
    }

    /// Causal attention over text tokens only, returning `(out, key_text, value_text)`.
    fn text_attention(
        &self,
        hidden_states: &MlxArray,
        rope_cos: &MlxArray,
        rope_sin: &MlxArray,
    ) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
        let (q, k, v) = self.project_qkv(hidden_states, rope_cos, rope_sin)?;
        let scale = (self.head_dim as f32).powf(-0.5);
        let seq_len = q.dim(2);
        let mask_mode = if seq_len > 1 { "causal" } else { "" };
        let attn = fast::scaled_dot_product_attention(&q, &k, &v, scale, mask_mode, None, None)?;
        let out = self.unproject(&attn)?;
        Ok((out, k.contiguous()?, v.contiguous()?))
    }

    /// Full image-token attention against cached `[text_kv | img_kv]` (`qwen21_attention.py:205-219`).
    fn image_attention(
        &self,
        hidden_states: &MlxArray,
        key_text: &MlxArray,
        value_text: &MlxArray,
        rope_cos: &MlxArray,
        rope_sin: &MlxArray,
    ) -> Result<MlxArray, MlxError> {
        let (q, k_img, v_img) = self.project_qkv(hidden_states, rope_cos, rope_sin)?;
        let k = ops::concatenate(&[key_text, &k_img], 2)?;
        let v = ops::concatenate(&[value_text, &v_img], 2)?;
        let scale = (self.head_dim as f32).powf(-0.5);
        let attn = fast::scaled_dot_product_attention(&q, &k, &v, scale, "", None, None)?;
        self.unproject(&attn)
    }
}

/// SwiGLU feed-forward network (`qwen21_feed_forward.py`).
struct Qwen21SwiGluMlp {
    gate_layer: MaybeQuantizedLinear,
    proj: MaybeQuantizedLinear,
    out: MaybeQuantizedLinear,
}

impl Qwen21SwiGluMlp {
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        quant: Option<QuantConfig>,
    ) -> Result<Self, MlxError> {
        let gate_layer = load_linear_with_quant(loader, &format!("{prefix}.gate_layer"), quant)?;
        let proj = load_linear_with_quant(loader, &format!("{prefix}.proj"), quant)?;
        let out = load_linear_with_quant(loader, &format!("{prefix}.out"), quant)?;
        Ok(Self {
            gate_layer,
            proj,
            out,
        })
    }

    fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let gate = ops::silu(&self.gate_layer.forward(x)?)?;
        let up = self.proj.forward(x)?;
        self.out.forward(&gate.mul(&up)?)
    }
}

/// Borrowed per-block AdaLN modulation scalars (`[1, 1, inner_dim]`).
struct BlockModulation<'a> {
    scale1: &'a MlxArray,
    gate1: &'a MlxArray,
    scale2: &'a MlxArray,
    gate2: &'a MlxArray,
}

/// Single `QwenImage21TransformerBlock` with shared AdaLN modulation (`qwen21_transformer_block.py`).
struct Qwen21TransformerBlock {
    attn: Qwen21Attention,
    img_mlp: Qwen21SwiGluMlp,
    eps: f32,
}

impl Qwen21TransformerBlock {
    fn load(
        loader: &SafetensorsLoader,
        idx: usize,
        cfg: &TransformerConfig,
        quant: Option<QuantConfig>,
    ) -> Result<Self, MlxError> {
        let prefix = format!("transformer_blocks.{idx}");
        let attn = Qwen21Attention::load(
            loader,
            &format!("{prefix}.attn"),
            cfg.num_attention_heads,
            cfg.attention_head_dim,
            cfg.eps,
            quant,
        )?;
        let img_mlp = Qwen21SwiGluMlp::load(loader, &format!("{prefix}.img_mlp"), quant)?;
        Ok(Self {
            attn,
            img_mlp,
            eps: cfg.eps,
        })
    }

    fn text_forward(
        &self,
        hidden_states: &MlxArray,
        mods: &BlockModulation<'_>,
        rope_cos: &MlxArray,
        rope_sin: &MlxArray,
    ) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
        let one = MlxArray::from_f32(1.0).astype(hidden_states.dtype())?;
        let norm1 = fast::layer_norm(hidden_states, None, None, self.eps)?;
        let attn_in = norm1.mul(&one.add(mods.scale1)?)?;
        let (attn_out, key_text, value_text) =
            self.attn.text_attention(&attn_in, rope_cos, rope_sin)?;
        let h = hidden_states.add(&ops::tanh(mods.gate1)?.mul(&attn_out)?)?;

        let norm2 = fast::layer_norm(&h, None, None, self.eps)?;
        let mlp_in = norm2.mul(&one.add(mods.scale2)?)?;
        let mlp_out = self.img_mlp.forward(&mlp_in)?;
        let out = h.add(&ops::tanh(mods.gate2)?.mul(&mlp_out)?)?;
        Ok((out, key_text, value_text))
    }

    fn image_forward(
        &self,
        hidden_states: &MlxArray,
        key_text: &MlxArray,
        value_text: &MlxArray,
        mods: &BlockModulation<'_>,
        rope_cos: &MlxArray,
        rope_sin: &MlxArray,
    ) -> Result<MlxArray, MlxError> {
        let one = MlxArray::from_f32(1.0).astype(hidden_states.dtype())?;
        let norm1 = fast::layer_norm(hidden_states, None, None, self.eps)?;
        let attn_in = norm1.mul(&one.add(mods.scale1)?)?;
        let attn_out =
            self.attn
                .image_attention(&attn_in, key_text, value_text, rope_cos, rope_sin)?;
        let h = hidden_states.add(&ops::tanh(mods.gate1)?.mul(&attn_out)?)?;

        let norm2 = fast::layer_norm(&h, None, None, self.eps)?;
        let mlp_in = norm2.mul(&one.add(mods.scale2)?)?;
        let mlp_out = self.img_mlp.forward(&mlp_in)?;
        h.add(&ops::tanh(mods.gate2)?.mul(&mlp_out)?)
    }
}

/// Cached per-block post-RoPE text K/V prefix (step-independent thanks to `causal_condition = true`).
struct CachedTextPrefix {
    prompt_gen_id: u64,
    geometry: (usize, usize, usize),
    rope_cos_img: MlxArray,
    rope_sin_img: MlxArray,
    text_kvs: Vec<(MlxArray, MlxArray)>,
}

/// Native 32-layer `QwenImage21Transformer2DModel` (`causal_condition = true`, 3-axis RoPE `[16, 56, 56]`).
///
/// Loads `transformer/` safetensors shards lazily and applies MLX affine quantization (`-q 4/-q 8`)
/// layer-by-layer immediately upon reading each weight tensor, dropping raw BF16 buffers before
/// moving to the next tensor so peak load memory stays bounded to the quantized target (~4–7 GiB).
pub struct QwenImage21Transformer {
    pub config: TransformerConfig,
    pub quantize: QuantizeOption,
    pos_embed: Qwen21Rope,
    time_text_embed: Qwen21TimeTextEmbed,
    txt_in: Qwen21TextProjection,
    img_in: MaybeQuantizedLinear,
    modulation: MaybeQuantizedLinear,
    blocks: Vec<Qwen21TransformerBlock>,
    norm_out_linear: MaybeQuantizedLinear,
    proj_out: MaybeQuantizedLinear,
    /// Bounded 2-entry cache for positive & optional negative CFG prompt text K/V prefixes.
    text_kv_cache: VecDeque<CachedTextPrefix>,
}

impl QwenImage21Transformer {
    /// Lazily loads and quantizes `transformer/` shard-by-shard from `model_dir/transformer`.
    pub fn load(
        model_dir: impl AsRef<Path>,
        config: TransformerConfig,
        quantize: QuantizeOption,
    ) -> Result<Self, ImageError> {
        let transformer_dir = model_dir.as_ref().join("transformer");
        let loader = SafetensorsLoader::open(&transformer_dir)?;
        let qcfg = quantize.quant_config();

        info!(
            num_layers = config.num_layers,
            quantize = ?quantize,
            shards = loader.shard_files().len(),
            "loading QwenImage21Transformer2DModel with lazy per-layer in-place quantization"
        );

        let pos_embed = Qwen21Rope::new(10_000.0, config.axes_dims_rope);
        let time_text_embed = Qwen21TimeTextEmbed::load(&loader)?;
        let txt_in = Qwen21TextProjection::load(&loader, config.eps, qcfg)?;

        // Keep input/output & shared modulation projections unquantized (~192 MiB BF16).
        let img_in = load_linear_with_quant(&loader, "img_in", None)?;
        let mod_prefix = if loader.contains("modulation.1.weight") {
            "modulation.1"
        } else {
            "modulation.layers.1"
        };
        let modulation = load_linear_with_quant(&loader, mod_prefix, None)?;

        let mut blocks = Vec::with_capacity(config.num_layers);
        for idx in 0..config.num_layers {
            let block = Qwen21TransformerBlock::load(&loader, idx, &config, qcfg)?;
            blocks.push(block);
            // Release temporary BF16 quantization buffers every 4 blocks so peak stays flat.
            if (idx + 1) % 4 == 0 {
                let _ = clear_cache();
            }
        }

        let norm_out_linear = load_linear_with_quant(&loader, "norm_out.linear", None)?;
        let proj_out = load_linear_with_quant(&loader, "proj_out", None)?;
        let _ = clear_cache();

        info!(
            num_layers = config.num_layers,
            quantize = ?quantize,
            "QwenImage21Transformer2DModel loaded"
        );

        Ok(Self {
            config,
            quantize,
            pos_embed,
            time_text_embed,
            txt_in,
            img_in,
            modulation,
            blocks,
            norm_out_linear,
            proj_out,
            text_kv_cache: VecDeque::with_capacity(2),
        })
    }

    pub fn clear_text_cache(&mut self) {
        self.text_kv_cache.clear();
    }

    /// Executes one denoising step at `sigma`, updating per-block `TraceRegistry` counters
    /// with zero GPU sync barriers.
    ///
    /// - `hidden_states`: `[1, latent_h * latent_w, 64]` BF16
    /// - `encoder_hidden_states`: `[1, text_len, 4096]` BF16
    /// - `prompt_gen_id`: unique ID for caching step-independent text K/V prefix across steps
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step(
        &mut self,
        hidden_states: &MlxArray,
        encoder_hidden_states: &MlxArray,
        prompt_gen_id: u64,
        sigma: f32,
        latent_height: usize,
        latent_width: usize,
        trace: Option<&TraceRegistry>,
    ) -> Result<MlxArray, MlxError> {
        let text_len = encoder_hidden_states.dim(1) as usize;
        let geometry = (text_len, latent_height, latent_width);

        // Locate or build cached per-block text K/V (causal_condition: t = 0 for text).
        let cache_idx = self
            .text_kv_cache
            .iter()
            .position(|c| c.prompt_gen_id == prompt_gen_id && c.geometry == geometry);

        let entry_idx = match cache_idx {
            Some(idx) => idx,
            None => {
                let built = self.build_text_prefix_cache(
                    encoder_hidden_states,
                    prompt_gen_id,
                    text_len,
                    latent_height,
                    latent_width,
                )?;
                if self.text_kv_cache.len() >= 2 {
                    self.text_kv_cache.pop_front();
                }
                self.text_kv_cache.push_back(built);
                self.text_kv_cache.len() - 1
            }
        };

        let cached = &self.text_kv_cache[entry_idx];

        // Compute sampled-t modulation row (row 0 of [sigma, 0.0]).
        let timestep_rows = MlxArray::from_slice_f32(&[sigma, 0.0], &[2])?;
        let temb = self.time_text_embed.forward(&timestep_rows)?;
        let mod_all = self.modulation.forward(&ops::silu(&temb)?)?;
        let mod_chunks = ops::split(&mod_all, 4, -1)?;
        let scale1 = mod_chunks[0].slice_axis(0, 0, 1)?.expand_dims(1)?;
        let gate1 = mod_chunks[1].slice_axis(0, 0, 1)?.expand_dims(1)?;
        let scale2 = mod_chunks[2].slice_axis(0, 0, 1)?.expand_dims(1)?;
        let gate2 = mod_chunks[3].slice_axis(0, 0, 1)?.expand_dims(1)?;

        let mods = BlockModulation {
            scale1: &scale1,
            gate1: &gate1,
            scale2: &scale2,
            gate2: &gate2,
        };

        let mut h = self.img_in.forward(hidden_states)?;
        for (idx, (block, (k_text, v_text))) in
            self.blocks.iter().zip(cached.text_kvs.iter()).enumerate()
        {
            if let Some(tr) = trace {
                tr.inc_node(GRAPH_NODE_TRANSFORMER_FIRST + idx);
            }
            h = block.image_forward(
                &h,
                k_text,
                v_text,
                &mods,
                &cached.rope_cos_img,
                &cached.rope_sin_img,
            )?;
        }

        let norm_scale_all = self.norm_out_linear.forward(&ops::silu(&temb)?)?;
        let norm_scale = norm_scale_all.slice_axis(0, 0, 1)?.expand_dims(1)?;
        let one = MlxArray::from_f32(1.0).astype(h.dtype())?;
        let h_normed = fast::layer_norm(&h, None, None, self.config.eps)?
            .mul(&one.add(&norm_scale)?)?;
        self.proj_out.forward(&h_normed)
    }

    /// Computes step-independent text hidden stream (`t = 0.0`) and per-block post-RoPE K/V once.
    fn build_text_prefix_cache(
        &self,
        encoder_hidden_states: &MlxArray,
        prompt_gen_id: u64,
        text_len: usize,
        latent_height: usize,
        latent_width: usize,
    ) -> Result<CachedTextPrefix, MlxError> {
        debug!(
            text_len,
            latent_height,
            latent_width,
            "building cached text-prefix K/V for causal_condition DiT"
        );
        let (rope_cos, rope_sin) =
            self.pos_embed
                .compute_cos_sin(text_len, latent_height, latent_width)?;
        let total_len = (text_len + latent_height * latent_width) as i32;
        let rope_cos_txt = rope_cos.slice_axis(0, 0, text_len as i32)?;
        let rope_sin_txt = rope_sin.slice_axis(0, 0, text_len as i32)?;
        let rope_cos_img = rope_cos.slice_axis(0, text_len as i32, total_len)?;
        let rope_sin_img = rope_sin.slice_axis(0, text_len as i32, total_len)?;

        // Text tokens always read t = 0.0 modulation row (row 1).
        let timestep_rows = MlxArray::from_slice_f32(&[0.0, 0.0], &[2])?;
        let temb = self.time_text_embed.forward(&timestep_rows)?;
        let mod_all = self.modulation.forward(&ops::silu(&temb)?)?;
        let mod_chunks = ops::split(&mod_all, 4, -1)?;
        let scale1 = mod_chunks[0].slice_axis(0, 1, 2)?.expand_dims(1)?;
        let gate1 = mod_chunks[1].slice_axis(0, 1, 2)?.expand_dims(1)?;
        let scale2 = mod_chunks[2].slice_axis(0, 1, 2)?.expand_dims(1)?;
        let gate2 = mod_chunks[3].slice_axis(0, 1, 2)?.expand_dims(1)?;

        let mods = BlockModulation {
            scale1: &scale1,
            gate1: &gate1,
            scale2: &scale2,
            gate2: &gate2,
        };

        let mut h = self.txt_in.forward(encoder_hidden_states)?;
        let mut text_kvs = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            let (next_h, k_text, v_text) = block.text_forward(
                &h,
                &mods,
                &rope_cos_txt,
                &rope_sin_txt,
            )?;
            h = next_h;
            text_kvs.push((k_text, v_text));
        }

        // Materialize cached K/V + image RoPE tables so lazy graphs are not retained across steps.
        let mut to_eval: Vec<&MlxArray> = Vec::with_capacity(text_kvs.len() * 2 + 2);
        to_eval.push(&rope_cos_img);
        to_eval.push(&rope_sin_img);
        for (k, v) in &text_kvs {
            to_eval.push(k);
            to_eval.push(v);
        }
        eval(&to_eval)?;

        Ok(CachedTextPrefix {
            prompt_gen_id,
            geometry: (text_len, latent_height, latent_width),
            rope_cos_img,
            rope_sin_img,
            text_kvs,
        })
    }
}

/// Loads one linear layer from `SafetensorsLoader`, applying immediate in-place MLX affine
/// quantization and evaluating/dropping the raw BF16 buffer when `quant` is `Some`.
fn load_linear_with_quant(
    loader: &SafetensorsLoader,
    prefix: &str,
    quant: Option<QuantConfig>,
) -> Result<MaybeQuantizedLinear, MlxError> {
    if loader.is_quantized_prefix(prefix) {
        return loader.load_linear(prefix);
    }

    let weight = loader.load_tensor(&format!("{prefix}.weight"))?;
    let bias = loader.load_tensor_opt(&format!("{prefix}.bias"))?;

    if let Some(qcfg) = quant {
        let in_features = weight.dim(1);
        if in_features > 0 && in_features % qcfg.group_size == 0 {
            let w_bf16 = if weight.dtype() == Dtype::BFloat16 {
                weight
            } else {
                weight.astype(Dtype::BFloat16)?
            };
            let (w_q, scales, biases) = ops::quantize(
                &w_bf16,
                Some(qcfg.group_size),
                Some(qcfg.bits),
                qcfg.mode.as_str(),
            )?;
            // Evaluate quantized outputs immediately so the raw BF16 weight buffer can be freed!
            let mut refs: Vec<&MlxArray> = vec![&w_q, &scales];
            if let Some(ref b) = biases {
                refs.push(b);
            }
            if let Some(ref lb) = bias {
                refs.push(lb);
            }
            eval(&refs)?;
            drop(w_bf16);

            return Ok(MaybeQuantizedLinear::Quantized(QuantizedLinear::from_parts(
                w_q,
                scales,
                biases,
                bias,
                qcfg.group_size,
                qcfg.bits,
                qcfg.mode,
            )));
        }
    }

    let w_bf16 = if weight.dtype() == Dtype::BFloat16 {
        weight
    } else {
        weight.astype(Dtype::BFloat16)?
    };
    w_bf16.eval()?;
    if let Some(ref lb) = bias {
        lb.eval()?;
    }
    Ok(MaybeQuantizedLinear::Dense(Linear::from_weights(
        w_bf16, bias,
    )))
}
