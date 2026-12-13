//! `qwen4_moe_vision` — 27-layer ViT encoder, image preprocessing, and 3D interleaved M-RoPE.
//!
//! Only loaded when `effective_params["language_only"] == false` and `vision_tower.*`
//! tensors exist in the checkpoint (0.832 GiB BF16 in `Qwen4-35B-A3B-Uncensored-oQ6e-mtp`).

use image::imageops::FilterType;
use rumlx_mlx::{
    Dtype, GgufArchive, LayerNorm, Linear, MlxArray, MlxError, SafetensorsLoader, fast, ops,
};

use crate::config::{PreprocessorConfig, Qwen4VisionConfig};

pub const VISION_PREFIX: &str = "vision_tower";

// ============================================================================
// 3D Interleaved M-RoPE
// ============================================================================

/// NeoX half-rotation: `cat([-x[..., D/2:], x[..., :D/2]], axis=-1)`.
pub fn rotate_half(x: &MlxArray) -> Result<MlxArray, MlxError> {
    let parts = ops::split(x, 2, -1)?;
    let neg_second = parts[1].neg()?;
    ops::concatenate(&[&neg_second, &parts[0]], -1)
}

/// Builds the per-frequency-pair modality selector schedule (`0=T, 1=H, 2=W`).
pub fn mrope_axis_schedule(mrope_section: [usize; 3], interleaved: bool) -> Vec<usize> {
    let half_dim: usize = mrope_section.iter().sum();
    if !interleaved {
        let mut out = Vec::with_capacity(half_dim);
        out.extend(std::iter::repeat_n(0usize, mrope_section[0]));
        out.extend(std::iter::repeat_n(1usize, mrope_section[1]));
        out.extend(std::iter::repeat_n(2usize, mrope_section[2]));
        return out;
    }
    let mut schedule = vec![0usize; half_dim];
    for (dim, offset) in [(1usize, 1usize), (2usize, 2usize)] {
        let length = (mrope_section[dim] * 3).min(half_dim);
        let mut idx = offset;
        while idx < length {
            schedule[idx] = dim;
            idx += 3;
        }
    }
    schedule
}

/// Output of [`compute_mrope_positions_and_cos_sin`].
#[derive(Debug, Clone)]
pub struct MRopePrefillData {
    /// `[B, L, rotary_dim]` Float32 cosine table.
    pub cos: MlxArray,
    /// `[B, L, rotary_dim]` Float32 sine table.
    pub sin: MlxArray,
    /// Delta added to 1D KV cache offset during subsequent autoregressive decode steps.
    pub mrope_position_delta: i32,
}

/// Computes 3D interleaved M-RoPE `(cos, sin)` and `mrope_position_delta` for a single
/// sequence (`B = 1`) containing text and zero or more image spans (`image_token_id`).
#[allow(clippy::too_many_arguments)]
pub fn compute_mrope_prefill(
    input_ids: &[u32],
    image_token_id: u32,
    image_grids: &[[i32; 3]],
    spatial_merge_size: i32,
    rotary_dim: usize,
    rope_theta: f32,
    mrope_section: [usize; 3],
    interleaved: bool,
) -> Result<MRopePrefillData, MlxError> {
    let seq_len = input_ids.len();
    let mut pos_t = vec![0i32; seq_len];
    let mut pos_h = vec![0i32; seq_len];
    let mut pos_w = vec![0i32; seq_len];

    let mut img_iter = image_grids.iter().copied();
    let mut current_pos: i32 = 0;
    let mut max_pos: i32 = -1;
    let mut idx = 0usize;

    while idx < seq_len {
        let is_img = input_ids[idx] == image_token_id;
        let run_start = idx;
        while idx < seq_len && (input_ids[idx] == image_token_id) == is_img {
            idx += 1;
        }
        let run_len = idx - run_start;
        if !is_img {
            for off in 0..run_len {
                let p = current_pos + off as i32;
                let s = run_start + off;
                pos_t[s] = p;
                pos_h[s] = p;
                pos_w[s] = p;
                max_pos = max_pos.max(p);
            }
            current_pos += run_len as i32;
        } else {
            let grid = img_iter.next().ok_or_else(|| {
                MlxError::InvalidArg("more image_pad runs than image_grids entries".into())
            })?;
            let llm_t = grid[0];
            let llm_h = grid[1] / spatial_merge_size;
            let llm_w = grid[2] / spatial_merge_size;
            let expected = (llm_t * llm_h * llm_w) as usize;
            if run_len != expected {
                return Err(MlxError::ShapeMismatch(format!(
                    "image_pad run length ({run_len}) != grid {grid:?} merged tokens ({expected})"
                )));
            }
            let mut k = 0usize;
            for ti in 0..llm_t {
                for hi in 0..llm_h {
                    for wi in 0..llm_w {
                        let pt = current_pos + ti;
                        let ph = current_pos + hi;
                        let pw = current_pos + wi;
                        let s = run_start + k;
                        pos_t[s] = pt;
                        pos_h[s] = ph;
                        pos_w[s] = pw;
                        max_pos = max_pos.max(pt).max(ph).max(pw);
                        k += 1;
                    }
                }
            }
            current_pos += grid[1].max(grid[2]) / spatial_merge_size;
        }
    }

    let delta = if seq_len == 0 {
        0
    } else {
        max_pos + 1 - seq_len as i32
    };

    let half_dim = rotary_dim / 2;
    let schedule = mrope_axis_schedule(mrope_section, interleaved);
    let inv_freq: Vec<f32> = (0..half_dim)
        .map(|i| {
            let exp = (2 * i) as f64 / (rotary_dim as f64);
            (1.0 / (rope_theta as f64).powf(exp)) as f32
        })
        .collect();

    let mut cos_vals = Vec::with_capacity(seq_len * rotary_dim);
    let mut sin_vals = Vec::with_capacity(seq_len * rotary_dim);
    for s in 0..seq_len {
        let p_axes = [pos_t[s] as f32, pos_h[s] as f32, pos_w[s] as f32];
        let mut half_cos = Vec::with_capacity(half_dim);
        let mut half_sin = Vec::with_capacity(half_dim);
        for (i, &inv) in inv_freq.iter().enumerate() {
            let axis = schedule.get(i).copied().unwrap_or(0);
            let angle = p_axes[axis] * inv;
            half_cos.push(angle.cos());
            half_sin.push(angle.sin());
        }
        cos_vals.extend_from_slice(&half_cos);
        cos_vals.extend_from_slice(&half_cos);
        sin_vals.extend_from_slice(&half_sin);
        sin_vals.extend_from_slice(&half_sin);
    }

    let cos = MlxArray::from_slice_f32(&cos_vals, &[1, seq_len as i32, rotary_dim as i32])?;
    let sin = MlxArray::from_slice_f32(&sin_vals, &[1, seq_len as i32, rotary_dim as i32])?;
    Ok(MRopePrefillData {
        cos,
        sin,
        mrope_position_delta: delta,
    })
}

/// Applies partial or full M-RoPE to `q` (and optionally `k`) of shape `[B, H, L, head_dim]`
/// using `cos, sin` of shape `[B, L, rotary_dim]`.
pub fn apply_partial_mrope(
    q: &MlxArray,
    k: Option<&MlxArray>,
    cos: &MlxArray,
    sin: &MlxArray,
) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
    let cos_shape = cos.shape();
    if cos_shape.len() != 3 {
        return Err(MlxError::ShapeMismatch(format!(
            "apply_partial_mrope expects cos [B, L, rotary_dim], got {cos_shape:?}"
        )));
    }
    let rotary_dim = cos_shape[2];
    let cos_b = cos.reshape(&[cos_shape[0], 1, cos_shape[1], rotary_dim])?;
    let sin_b = sin.reshape(&[cos_shape[0], 1, cos_shape[1], rotary_dim])?;

    let apply_one = |x: &MlxArray| -> Result<MlxArray, MlxError> {
        let orig_dtype = x.dtype();
        let head_dim = *x
            .shape()
            .last()
            .ok_or_else(|| MlxError::ShapeMismatch("M-RoPE cannot apply to scalar".into()))?;
        let x_f32 = x.astype(Dtype::Float32)?;
        if rotary_dim == head_dim {
            let rotated = x_f32
                .mul(&cos_b)?
                .add(&rotate_half(&x_f32)?.mul(&sin_b)?)?;
            return rotated.astype(orig_dtype);
        }
        let split = ops::split_sections(&x_f32, &[rotary_dim], -1)?;
        let x_rope = &split[0];
        let x_pass = &split[1];
        let x_rot = x_rope
            .mul(&cos_b)?
            .add(&rotate_half(x_rope)?.mul(&sin_b)?)?;
        ops::concatenate(&[&x_rot, x_pass], -1)?.astype(orig_dtype)
    };

    let q_rot = apply_one(q)?;
    let k_rot = match k {
        Some(kv) => Some(apply_one(kv)?),
        None => None,
    };
    Ok((q_rot, k_rot))
}

// ============================================================================
// Image Preprocessing (`Qwen2VLImageProcessorFast`)
// ============================================================================

#[derive(Debug)]
pub struct PreprocessedImage {
    pub pixel_values: MlxArray,
    pub grid_thw: [i32; 3],
    pub num_vision_tokens: usize,
}

fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u32,
    max_pixels: u32,
) -> Result<(u32, u32), MlxError> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(MlxError::InvalidArg("invalid zero image dimension".into()));
    }
    let h = height as f64;
    let w = width as f64;
    let f = factor as f64;
    if h.max(w) / h.min(w) > 200.0 {
        return Err(MlxError::InvalidArg(
            "image aspect ratio exceeds maximum 200:1".into(),
        ));
    }
    let mut h_bar = ((h / f).round() as u64).max(1) * (factor as u64);
    let mut w_bar = ((w / f).round() as u64).max(1) * (factor as u64);
    if h_bar * w_bar > max_pixels as u64 {
        let beta = ((h * w) / (max_pixels as f64)).sqrt();
        h_bar = (((h / beta / f).floor() as u64).max(1)) * (factor as u64);
        w_bar = (((w / beta / f).floor() as u64).max(1)) * (factor as u64);
    } else if h_bar * w_bar < min_pixels as u64 {
        let beta = ((min_pixels as f64) / (h * w)).sqrt();
        h_bar = ((h * beta / f).ceil() as u64).max(1) * (factor as u64);
        w_bar = ((w * beta / f).ceil() as u64).max(1) * (factor as u64);
    }
    Ok((h_bar as u32, w_bar as u32))
}

/// Decodes PNG/JPEG/WebP image bytes and patchifies them for [`Qwen4VisionTower`].
pub fn preprocess_image_bytes(
    image_bytes: &[u8],
    cfg: &PreprocessorConfig,
) -> Result<PreprocessedImage, MlxError> {
    let img = image::load_from_memory(image_bytes)
        .map_err(|e| MlxError::InvalidArg(format!("failed to decode image bytes: {e}")))?;
    let (orig_w, orig_h) = (img.width(), img.height());
    let (new_h, new_w) = smart_resize(
        orig_h,
        orig_w,
        cfg.factor(),
        cfg.size.shortest_edge,
        cfg.size.longest_edge,
    )?;
    let resized = if new_h != orig_h || new_w != orig_w {
        img.resize_exact(new_w, new_h, FilterType::CatmullRom)
    } else {
        img
    };
    let rgb = resized.to_rgb8();
    let frame = rgb.as_raw();

    let patch = cfg.patch_size as usize;
    let merge = cfg.merge_size as usize;
    let t_patch = cfg.temporal_patch_size as usize;
    let h = new_h as usize;
    let w = new_w as usize;
    let grid_t = 1usize;
    let grid_h = h / patch;
    let grid_w = w / patch;
    let bh_cnt = grid_h / merge;
    let bw_cnt = grid_w / merge;
    let n_patches = grid_t * grid_h * grid_w;
    let patch_dim = 3 * t_patch * patch * patch;

    let mut out = Vec::with_capacity(n_patches * patch_dim);
    let mean = cfg.image_mean;
    let inv_std = [
        1.0 / cfg.image_std[0],
        1.0 / cfg.image_std[1],
        1.0 / cfg.image_std[2],
    ];

    for bh in 0..bh_cnt {
        for bw in 0..bw_cnt {
            for mh in 0..merge {
                let y0 = (bh * merge + mh) * patch;
                for mw in 0..merge {
                    let x0 = (bw * merge + mw) * patch;
                    for c in 0..3 {
                        let m = mean[c];
                        let s = inv_std[c];
                        for _tp in 0..t_patch {
                            for py in 0..patch {
                                let row_base = (y0 + py) * w * 3;
                                for px in 0..patch {
                                    let byte = frame[row_base + (x0 + px) * 3 + c];
                                    out.push((byte as f32 / 255.0 - m) * s);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let pixel_values = MlxArray::from_slice_f32(&out, &[n_patches as i32, patch_dim as i32])?;
    let grid_thw = [grid_t as i32, grid_h as i32, grid_w as i32];
    let num_vision_tokens = n_patches / (merge * merge);

    Ok(PreprocessedImage {
        pixel_values,
        grid_thw,
        num_vision_tokens,
    })
}

// ============================================================================
// Qwen4VisionTower (27-layer ViT)
// ============================================================================

#[derive(Debug, Clone)]
struct VisionBlock {
    norm1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
    use_tanh_approx: bool,
}

impl VisionBlock {
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        cfg: &Qwen4VisionConfig,
    ) -> Result<Self, MlxError> {
        let load_ln = |p: &str| -> Result<LayerNorm, MlxError> {
            let w = loader.load_tensor(&format!("{p}.weight"))?;
            let b = loader.load_tensor(&format!("{p}.bias"))?;
            Ok(LayerNorm::new(Some(w), Some(b), cfg.layer_norm_eps))
        };
        let load_lin = |p: &str| -> Result<Linear, MlxError> {
            let w = loader.load_tensor(&format!("{p}.weight"))?;
            let b = loader.load_tensor_opt(&format!("{p}.bias"))?;
            Ok(Linear::from_weights(w, b))
        };

        let head_dim = cfg.head_dim();
        let use_tanh_approx = matches!(
            cfg.hidden_act.as_str(),
            "gelu_pytorch_tanh" | "gelu_new" | "gelu_approx"
        );

        Ok(Self {
            norm1: load_ln(&format!("{prefix}.norm1"))?,
            qkv: load_lin(&format!("{prefix}.attn.qkv"))?,
            proj: load_lin(&format!("{prefix}.attn.proj"))?,
            norm2: load_ln(&format!("{prefix}.norm2"))?,
            fc1: load_lin(&format!("{prefix}.mlp.linear_fc1"))?,
            fc2: load_lin(&format!("{prefix}.mlp.linear_fc2"))?,
            num_heads: cfg.num_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            use_tanh_approx,
        })
    }

    fn load_from_gguf(
        archive: &GgufArchive,
        prefix: &str,
        cfg: &Qwen4VisionConfig,
        target_dtype: Dtype,
    ) -> Result<Self, MlxError> {
        let load_cast = |name: &str| -> Result<MlxArray, MlxError> {
            let t = archive.load_mmproj_tensor(name)?;
            if t.dtype() == target_dtype {
                Ok(t)
            } else {
                t.astype(target_dtype)
            }
        };
        let load_cast_opt = |name: &str| -> Result<Option<MlxArray>, MlxError> {
            if archive.index().mmproj_tensor(name).is_some() {
                Ok(Some(load_cast(name)?))
            } else {
                Ok(None)
            }
        };
        let load_ln = |p: &str| -> Result<LayerNorm, MlxError> {
            let w = load_cast(&format!("{p}.weight"))?;
            let b = load_cast(&format!("{p}.bias"))?;
            Ok(LayerNorm::new(Some(w), Some(b), cfg.layer_norm_eps))
        };
        let load_lin = |p: &str| -> Result<Linear, MlxError> {
            let w = load_cast(&format!("{p}.weight"))?;
            let b = load_cast_opt(&format!("{p}.bias"))?;
            Ok(Linear::from_weights(w, b))
        };

        let head_dim = cfg.head_dim();
        let use_tanh_approx = matches!(
            cfg.hidden_act.as_str(),
            "gelu_pytorch_tanh" | "gelu_new" | "gelu_approx"
        );

        Ok(Self {
            norm1: load_ln(&format!("{prefix}.ln1"))?,
            qkv: load_lin(&format!("{prefix}.attn_qkv"))?,
            proj: load_lin(&format!("{prefix}.attn_out"))?,
            norm2: load_ln(&format!("{prefix}.ln2"))?,
            fc1: load_lin(&format!("{prefix}.ffn_up"))?,
            fc2: load_lin(&format!("{prefix}.ffn_down"))?,
            num_heads: cfg.num_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            use_tanh_approx,
        })
    }

    fn forward(
        &self,
        x: &MlxArray,
        cu_seqlens: &[i32],
        cos: &MlxArray,
        sin: &MlxArray,
    ) -> Result<MlxArray, MlxError> {
        let seq_len = x.dim(0);
        let hidden = x.dim(1);

        let n1 = self.norm1.forward(x)?;
        let qkv = self
            .qkv
            .forward(&n1)?
            .reshape(&[seq_len, 3, self.num_heads, self.head_dim])?;
        let parts = ops::split(&qkv, 3, 1)?;
        let q = parts[0].reshape(&[seq_len, self.num_heads, self.head_dim])?;
        let k = parts[1].reshape(&[seq_len, self.num_heads, self.head_dim])?;
        let v = parts[2].reshape(&[seq_len, self.num_heads, self.head_dim])?;

        // 2D axial vision RoPE in F32
        let q_dt = q.dtype();
        let k_dt = k.dtype();
        let q_f32 = q.astype(Dtype::Float32)?;
        let k_f32 = k.astype(Dtype::Float32)?;
        let q_rot = q_f32
            .mul(cos)?
            .add(&rotate_half(&q_f32)?.mul(sin)?)?
            .astype(q_dt)?;
        let k_rot = k_f32
            .mul(cos)?
            .add(&rotate_half(&k_f32)?.mul(sin)?)?
            .astype(k_dt)?;

        let q4 = q_rot
            .reshape(&[1, seq_len, self.num_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k4 = k_rot
            .reshape(&[1, seq_len, self.num_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v4 = v
            .reshape(&[1, seq_len, self.num_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let attn_out = if cu_seqlens.len() <= 2 {
            fast::scaled_dot_product_attention(&q4, &k4, &v4, self.scale, "", None, None)?
        } else {
            let split_pts = &cu_seqlens[1..cu_seqlens.len() - 1];
            let qs = ops::split_sections(&q4, split_pts, 2)?;
            let ks = ops::split_sections(&k4, split_pts, 2)?;
            let vs = ops::split_sections(&v4, split_pts, 2)?;
            let mut segs = Vec::with_capacity(qs.len());
            for ((qi, ki), vi) in qs.iter().zip(ks.iter()).zip(vs.iter()) {
                segs.push(fast::scaled_dot_product_attention(
                    qi, ki, vi, self.scale, "", None, None,
                )?);
            }
            let refs: Vec<&MlxArray> = segs.iter().collect();
            ops::concatenate(&refs, 2)?
        };

        let merged = attn_out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[seq_len, hidden])?;
        let h = x.add(&self.proj.forward(&merged)?)?;

        let n2 = self.norm2.forward(&h)?;
        let mlp_in = self.fc1.forward(&n2)?;
        let dt = mlp_in.dtype();
        let act = if self.use_tanh_approx {
            ops::gelu_approx(&mlp_in)?.astype(dt)?
        } else {
            ops::gelu(&mlp_in)?.astype(dt)?
        };
        let mlp_out = self.fc2.forward(&act)?;
        h.add(&mlp_out)
    }
}

/// Complete 27-layer `qwen4_moe_vision` ViT encoder (`vision_tower.*`).
#[derive(Debug, Clone)]
pub struct Qwen4VisionTower {
    pub config: Qwen4VisionConfig,
    pub preprocessor: PreprocessorConfig,
    patch_weight_flat: MlxArray,
    patch_bias: MlxArray,
    pos_embed: MlxArray,
    rotary_inv_freq: Vec<f32>,
    blocks: Vec<VisionBlock>,
    merger_norm: LayerNorm,
    merger_fc1: Linear,
    merger_fc2: Linear,
}

impl Qwen4VisionTower {
    pub fn load(
        loader: &SafetensorsLoader,
        cfg: Qwen4VisionConfig,
        preprocessor: PreprocessorConfig,
    ) -> Result<Self, MlxError> {
        let raw_patch = loader.load_tensor(&format!("{VISION_PREFIX}.patch_embed.proj.weight"))?;
        let patch_bias = loader.load_tensor(&format!("{VISION_PREFIX}.patch_embed.proj.bias"))?;
        let patch_dim = cfg.patch_dim();
        let mlx_shape = [
            cfg.hidden_size,
            cfg.temporal_patch_size,
            cfg.patch_size,
            cfg.patch_size,
            cfg.in_channels,
        ];
        let patch_weight_flat = if raw_patch.shape().as_slice() == mlx_shape {
            raw_patch
                .transpose_axes(&[0, 4, 1, 2, 3])?
                .reshape(&[cfg.hidden_size, patch_dim])?
        } else {
            raw_patch.reshape(&[cfg.hidden_size, patch_dim])?
        };

        let pos_embed = loader.load_tensor(&format!("{VISION_PREFIX}.pos_embed.weight"))?;

        let head_dim = cfg.head_dim();
        let spatial_dim = (head_dim / 2) as usize;
        let half_spatial = spatial_dim / 2;
        let rotary_inv_freq: Vec<f32> = (0..half_spatial)
            .map(|i| 1.0f32 / cfg.vision_rope_theta.powf((2 * i) as f32 / spatial_dim as f32))
            .collect();

        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            blocks.push(VisionBlock::load(
                loader,
                &format!("{VISION_PREFIX}.blocks.{i}"),
                &cfg,
            )?);
        }

        let merger_norm = LayerNorm::new(
            Some(loader.load_tensor(&format!("{VISION_PREFIX}.merger.norm.weight"))?),
            Some(loader.load_tensor(&format!("{VISION_PREFIX}.merger.norm.bias"))?),
            cfg.layer_norm_eps,
        );
        let merger_fc1 = Linear::from_weights(
            loader.load_tensor(&format!("{VISION_PREFIX}.merger.linear_fc1.weight"))?,
            loader.load_tensor_opt(&format!("{VISION_PREFIX}.merger.linear_fc1.bias"))?,
        );
        let merger_fc2 = Linear::from_weights(
            loader.load_tensor(&format!("{VISION_PREFIX}.merger.linear_fc2.weight"))?,
            loader.load_tensor_opt(&format!("{VISION_PREFIX}.merger.linear_fc2.bias"))?,
        );

        Ok(Self {
            config: cfg,
            preprocessor,
            patch_weight_flat,
            patch_bias,
            pos_embed,
            rotary_inv_freq,
            blocks,
            merger_norm,
            merger_fc1,
            merger_fc2,
        })
    }

    /// Loads `Qwen4VisionTower` from a paired `mmproj-*.gguf` inside `archive`,
    /// concatenating dual-frame `v.patch_embd.weight` + `v.patch_embd.weight.1` along
    /// temporal axis `2` (`[hidden, C, T=2, H, W] -> [hidden, 3*2*H*W]`).
    pub fn load_from_gguf(
        archive: &GgufArchive,
        cfg: Qwen4VisionConfig,
        mut preprocessor: PreprocessorConfig,
    ) -> Result<Self, MlxError> {
        let mm = archive.index().mmproj.as_ref().ok_or_else(|| {
            MlxError::InvalidArg("GGUF archive does not contain an mmproj vision sub-index".into())
        })?;

        // Sync preprocessor geometry from mmproj metadata so image patchification matches exactly.
        preprocessor.patch_size = cfg.patch_size as u32;
        preprocessor.merge_size = cfg.spatial_merge_size as u32;
        preprocessor.temporal_patch_size = cfg.temporal_patch_size as u32;
        if let Some(mean) = mm.kv.get("clip.vision.image_mean").and_then(|v| match v {
            rumlx_core::gguf_meta::GgufValue::Array(items) if items.len() == 3 => Some([
                items[0].as_f64()? as f32,
                items[1].as_f64()? as f32,
                items[2].as_f64()? as f32,
            ]),
            _ => None,
        }) {
            preprocessor.image_mean = mean;
        }
        if let Some(std) = mm.kv.get("clip.vision.image_std").and_then(|v| match v {
            rumlx_core::gguf_meta::GgufValue::Array(items) if items.len() == 3 => Some([
                items[0].as_f64()? as f32,
                items[1].as_f64()? as f32,
                items[2].as_f64()? as f32,
            ]),
            _ => None,
        }) {
            preprocessor.image_std = std;
        }

        // Normalize all vision tower weights to the primary block linear dtype (BF16 on real mmproj).
        let target_dtype = mm
            .tensor("v.blk.0.attn_qkv.weight")
            .map(|t| match t.ggml_type {
                rumlx_core::gguf_meta::GgmlType::BF16 => Dtype::BFloat16,
                rumlx_core::gguf_meta::GgmlType::F16 => Dtype::Float16,
                _ => Dtype::Float32,
            })
            .unwrap_or(Dtype::BFloat16);

        let load_cast = |name: &str| -> Result<MlxArray, MlxError> {
            let t = archive.load_mmproj_tensor(name)?;
            if t.dtype() == target_dtype {
                Ok(t)
            } else {
                t.astype(target_dtype)
            }
        };
        let load_cast_opt = |name: &str| -> Result<Option<MlxArray>, MlxError> {
            if mm.tensor(name).is_some() {
                Ok(Some(load_cast(name)?))
            } else {
                Ok(None)
            }
        };

        // Dual-frame `v.patch_embd.weight` + `v.patch_embd.weight.1`:
        // GGUF dims `[W, H, C, Out]` -> `load_mmproj_tensor` reverses to `[Out, C, H, W]`.
        // Stacking on `axis = 2` produces `[Out, C, T=2, H, W]`, matching `preprocess_image_bytes`'s
        // `(C, T, H, W)` flattened order `[Out, C * T * H * W]` bit-for-bit!
        let f0 = load_cast("v.patch_embd.weight")?;
        let patch_dim = cfg.patch_dim();
        let patch_weight_flat = if mm.tensor("v.patch_embd.weight.1").is_some() {
            let f1 = load_cast("v.patch_embd.weight.1")?;
            let stacked = ops::stack(&[&f0, &f1], 2)?;
            stacked.reshape(&[cfg.hidden_size, patch_dim])?.contiguous()?
        } else {
            f0.reshape(&[cfg.hidden_size, patch_dim])?.contiguous()?
        };
        let patch_bias = load_cast("v.patch_embd.bias")?;
        let pos_embed = load_cast("v.position_embd.weight")?;

        let head_dim = cfg.head_dim();
        let spatial_dim = (head_dim / 2) as usize;
        let half_spatial = spatial_dim / 2;
        let rotary_inv_freq: Vec<f32> = (0..half_spatial)
            .map(|i| 1.0f32 / cfg.vision_rope_theta.powf((2 * i) as f32 / spatial_dim as f32))
            .collect();

        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            blocks.push(VisionBlock::load_from_gguf(
                archive,
                &format!("v.blk.{i}"),
                &cfg,
                target_dtype,
            )?);
        }

        let merger_norm = LayerNorm::new(
            Some(load_cast("v.post_ln.weight")?),
            Some(load_cast("v.post_ln.bias")?),
            cfg.layer_norm_eps,
        );
        let merger_fc1 = Linear::from_weights(
            load_cast("mm.0.weight")?,
            load_cast_opt("mm.0.bias")?,
        );
        let merger_fc2 = Linear::from_weights(
            load_cast("mm.2.weight")?,
            load_cast_opt("mm.2.bias")?,
        );

        Ok(Self {
            config: cfg,
            preprocessor,
            patch_weight_flat,
            patch_bias,
            pos_embed,
            rotary_inv_freq,
            blocks,
            merger_norm,
            merger_fc1,
            merger_fc2,
        })
    }

    /// Encodes concatenated `pixel_values` `[N_patches, 1536]` for `grid_thw` into
    /// merged visual embeddings `[N_patches / 4, out_hidden_size]`.
    pub fn forward(
        &self,
        pixel_values: &MlxArray,
        grid_thw: &[[i32; 3]],
    ) -> Result<MlxArray, MlxError> {
        let dt = self.patch_weight_flat.dtype();
        let px = pixel_values.astype(dt)?;
        let wt = self.patch_weight_flat.transpose()?;
        let mut h = px.matmul(&wt)?.add(&self.patch_bias)?;

        let pos = self.fast_pos_embed_interpolate(grid_thw)?;
        h = h.add(&pos.astype(h.dtype())?)?;

        let (cos, sin) = self.compute_vision_rope_cos_sin(grid_thw)?;
        let mut cu_seqlens = vec![0i32];
        let mut acc = 0i32;
        for &[t, gh, gw] in grid_thw {
            for _ in 0..t {
                acc += gh * gw;
                cu_seqlens.push(acc);
            }
        }

        for block in &self.blocks {
            h = block.forward(&h, &cu_seqlens, &cos, &sin)?;
        }

        // Pre-shuffle PatchMerger
        let merged_dim = self.config.merged_hidden_size();
        let total_elems = h.dim(0) * h.dim(1);
        let n_merged = total_elems / merged_dim;
        let normed = self.merger_norm.forward(&h)?.reshape(&[n_merged, merged_dim])?;
        let m1 = self.merger_fc1.forward(&normed)?;
        let m1_dt = m1.dtype();
        let act = ops::gelu(&m1)?.astype(m1_dt)?;
        self.merger_fc2.forward(&act)
    }

    fn compute_vision_rope_cos_sin(
        &self,
        grid_thw: &[[i32; 3]],
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let merge = self.config.spatial_merge_size;
        let head_dim = self.config.head_dim();
        let half_dim = (head_dim / 2) as usize;
        let full_dim = head_dim as usize;
        let total_tokens: usize = grid_thw.iter().map(|&[t, h, w]| (t * h * w) as usize).sum();
        let mut angles = Vec::with_capacity(total_tokens * full_dim);

        for &[t, h, w] in grid_thw {
            let bh_cnt = h / merge;
            let bw_cnt = w / merge;
            let mut frame_angles = Vec::with_capacity((h * w) as usize * full_dim);
            for bh in 0..bh_cnt {
                for bw in 0..bw_cnt {
                    for mh in 0..merge {
                        let row = (bh * merge + mh) as f32;
                        for mw in 0..merge {
                            let col = (bw * merge + mw) as f32;
                            let start = frame_angles.len();
                            for &f in &self.rotary_inv_freq {
                                frame_angles.push(row * f);
                            }
                            for &f in &self.rotary_inv_freq {
                                frame_angles.push(col * f);
                            }
                            for k in 0..half_dim {
                                let v = frame_angles[start + k];
                                frame_angles.push(v);
                            }
                        }
                    }
                }
            }
            for _ in 0..t {
                angles.extend_from_slice(&frame_angles);
            }
        }
        let arr = MlxArray::from_slice_f32(&angles, &[total_tokens as i32, 1, head_dim])?;
        Ok((ops::cos(&arr)?, ops::sin(&arr)?))
    }

    fn fast_pos_embed_interpolate(&self, grid_thw: &[[i32; 3]]) -> Result<MlxArray, MlxError> {
        let side = self.config.num_grid_per_side();
        let merge = self.config.spatial_merge_size;
        let total_tokens: usize = grid_thw.iter().map(|&[t, h, w]| (t * h * w) as usize).sum();

        let mut idx0 = Vec::with_capacity(total_tokens);
        let mut idx1 = Vec::with_capacity(total_tokens);
        let mut idx2 = Vec::with_capacity(total_tokens);
        let mut idx3 = Vec::with_capacity(total_tokens);
        let mut w0 = Vec::with_capacity(total_tokens);
        let mut w1 = Vec::with_capacity(total_tokens);
        let mut w2 = Vec::with_capacity(total_tokens);
        let mut w3 = Vec::with_capacity(total_tokens);

        let axis_taps = |size: i32| -> Vec<(i32, i32, f32)> {
            (0..size)
                .map(|i| {
                    let src = if size <= 1 {
                        0.0f32
                    } else {
                        (i as f32) * ((side - 1) as f32) / ((size - 1) as f32)
                    };
                    let floor = (src.floor() as i32).clamp(0, side - 1);
                    let ceil = (floor + 1).min(side - 1);
                    let d = src - (floor as f32);
                    (floor, ceil, d)
                })
                .collect()
        };

        for &[t, h, w] in grid_thw {
            let h_taps = axis_taps(h);
            let w_taps = axis_taps(w);
            let bh_cnt = h / merge;
            let bw_cnt = w / merge;
            let frame_len = (h * w) as usize;
            let (mut fi0, mut fi1, mut fi2, mut fi3) = (
                Vec::with_capacity(frame_len),
                Vec::with_capacity(frame_len),
                Vec::with_capacity(frame_len),
                Vec::with_capacity(frame_len),
            );
            let (mut fw0, mut fw1, mut fw2, mut fw3) = (
                Vec::with_capacity(frame_len),
                Vec::with_capacity(frame_len),
                Vec::with_capacity(frame_len),
                Vec::with_capacity(frame_len),
            );

            for bh in 0..bh_cnt {
                for bw in 0..bw_cnt {
                    for mh in 0..merge {
                        let (hf, hc, dh) = h_taps[(bh * merge + mh) as usize];
                        let base_f = hf * side;
                        let base_c = hc * side;
                        for mw in 0..merge {
                            let (wf, wc, dw) = w_taps[(bw * merge + mw) as usize];
                            fi0.push(base_f + wf);
                            fi1.push(base_f + wc);
                            fi2.push(base_c + wf);
                            fi3.push(base_c + wc);
                            fw0.push((1.0 - dh) * (1.0 - dw));
                            fw1.push((1.0 - dh) * dw);
                            fw2.push(dh * (1.0 - dw));
                            fw3.push(dh * dw);
                        }
                    }
                }
            }
            for _ in 0..t {
                idx0.extend_from_slice(&fi0);
                idx1.extend_from_slice(&fi1);
                idx2.extend_from_slice(&fi2);
                idx3.extend_from_slice(&fi3);
                w0.extend_from_slice(&fw0);
                w1.extend_from_slice(&fw1);
                w2.extend_from_slice(&fw2);
                w3.extend_from_slice(&fw3);
            }
        }

        let n = total_tokens as i32;
        let target_dt = self.pos_embed.dtype();
        let table = self.pos_embed.astype(Dtype::Float32)?;
        let gather = |idxs: &[i32], ws: &[f32]| -> Result<MlxArray, MlxError> {
            let i_arr = MlxArray::from_slice_i32(idxs, &[n])?;
            let w_arr = MlxArray::from_slice_f32(ws, &[n, 1])?;
            ops::take_axis(&table, &i_arr, 0)?.mul(&w_arr)
        };

        let g0 = gather(&idx0, &w0)?;
        let g1 = gather(&idx1, &w1)?;
        let g2 = gather(&idx2, &w2)?;
        let g3 = gather(&idx3, &w3)?;
        g0.add(&g1)?.add(&g2)?.add(&g3)?.astype(target_dt)
    }
}
