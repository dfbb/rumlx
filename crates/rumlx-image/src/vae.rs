use std::io::Cursor;
use std::path::Path;

use image::{ImageFormat, RgbImage, imageops::FilterType};
use rumlx_mlx::{Dtype, MlxArray, MlxError, SafetensorsLoader, clear_cache, fast, ops};
use tracing::info;

use crate::config::{ImageError, VaeConfig};

/// 2D convolution layer storing weights in MLX OHWI layout `[out_c, kH, kW, in_c]`.
struct Conv2dLayer {
    weight: MlxArray,
    bias: MlxArray,
    stride: (i32, i32),
    padding: (i32, i32),
}

impl Conv2dLayer {
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        stride: (i32, i32),
        padding: (i32, i32),
    ) -> Result<Self, MlxError> {
        let raw_w = loader.load_tensor(&format!("{prefix}.weight"))?;
        // Diffusers stores OIHW [out_c, in_c, kH, kW]; MLX conv2d expects OHWI [out_c, kH, kW, in_c].
        let weight = if raw_w.ndim() == 4 {
            raw_w.transpose_axes(&[0, 2, 3, 1])?.contiguous()?
        } else {
            raw_w
        };
        let bias = loader.load_tensor(&format!("{prefix}.bias"))?;
        weight.eval()?;
        bias.eval()?;
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
        })
    }

    fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let dt = x.dtype();
        let w = if self.weight.dtype() == dt {
            self.weight.clone()
        } else {
            self.weight.astype(dt)?
        };
        let b = if self.bias.dtype() == dt {
            self.bias.clone()
        } else {
            self.bias.astype(dt)?
        };
        let y = ops::conv2d(x, &w, self.stride, self.padding, (1, 1), 1)?;
        y.add(&b)
    }
}

/// Per-pixel L2 channel RMS norm (`blocks.py:21-36`) in NHWC layout.
struct ChannelNorm {
    gamma: MlxArray,
    scale: f32,
}

impl ChannelNorm {
    fn load(loader: &SafetensorsLoader, prefix: &str, channels: usize) -> Result<Self, MlxError> {
        let key = if loader.contains(&format!("{prefix}.gamma")) {
            format!("{prefix}.gamma")
        } else {
            format!("{prefix}.weight")
        };
        let raw = loader.load_tensor(&key)?;
        let gamma = raw.reshape(&[channels as i32])?.contiguous()?;
        gamma.eval()?;
        Ok(Self {
            gamma,
            scale: (channels as f32).sqrt(),
        })
    }

    fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let dt = x.dtype();
        let val = x.astype(Dtype::Float32)?;
        let sq_sum = ops::sum_axis(&ops::square(&val)?, -1, true)?;
        let eps = MlxArray::from_f32(1e-12);
        let norm = ops::maximum(&ops::sqrt(&sq_sum)?, &eps)?;
        let gamma_f32 = self.gamma.astype(Dtype::Float32)?;
        let out = val
            .div(&norm)?
            .mul(&MlxArray::from_f32(self.scale))?
            .mul(&gamma_f32)?;
        out.astype(dt)
    }
}

struct ResidualBlock {
    norm1: ChannelNorm,
    conv1: Conv2dLayer,
    norm2: ChannelNorm,
    conv2: Conv2dLayer,
    conv_shortcut: Option<Conv2dLayer>,
}

impl ResidualBlock {
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Self, MlxError> {
        let norm1 = ChannelNorm::load(loader, &format!("{prefix}.norm1"), in_dim)?;
        let conv1 = Conv2dLayer::load(loader, &format!("{prefix}.conv1"), (1, 1), (1, 1))?;
        let norm2 = ChannelNorm::load(loader, &format!("{prefix}.norm2"), out_dim)?;
        let conv2 = Conv2dLayer::load(loader, &format!("{prefix}.conv2"), (1, 1), (1, 1))?;
        let conv_shortcut = if in_dim != out_dim {
            Some(Conv2dLayer::load(
                loader,
                &format!("{prefix}.conv_shortcut"),
                (1, 1),
                (0, 0),
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            conv1,
            norm2,
            conv2,
            conv_shortcut,
        })
    }

    fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let shortcut = match &self.conv_shortcut {
            Some(conv) => conv.forward(x)?,
            None => x.clone(),
        };
        let h = self.conv1.forward(&ops::silu(&self.norm1.forward(x)?)?)?;
        let h = self.conv2.forward(&ops::silu(&self.norm2.forward(&h)?)?)?;
        h.add(&shortcut)
    }
}

struct AttentionBlock {
    norm: ChannelNorm,
    to_qkv: Conv2dLayer,
    proj: Conv2dLayer,
    dim: i32,
}

impl AttentionBlock {
    fn load(loader: &SafetensorsLoader, prefix: &str, dim: usize) -> Result<Self, MlxError> {
        let norm = ChannelNorm::load(loader, &format!("{prefix}.norm"), dim)?;
        let to_qkv = Conv2dLayer::load(loader, &format!("{prefix}.to_qkv"), (1, 1), (0, 0))?;
        let proj = Conv2dLayer::load(loader, &format!("{prefix}.proj"), (1, 1), (0, 0))?;
        Ok(Self {
            norm,
            to_qkv,
            proj,
            dim: dim as i32,
        })
    }

    fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let normed = self.norm.forward(x)?;
        let shape = normed.shape();
        let (b, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
        let qkv = self
            .to_qkv
            .forward(&normed)?
            .reshape(&[b, 1, h * w, 3 * c])?;
        let chunks = ops::split(&qkv, 3, -1)?;
        let scale = (self.dim as f32).powf(-0.5);
        let attn = fast::scaled_dot_product_attention(
            &chunks[0], &chunks[1], &chunks[2], scale, "", None, None,
        )?;
        let out = self.proj.forward(&attn.reshape(&[b, h, w, c])?)?;
        out.add(x)
    }
}

struct MidBlock {
    resnet0: ResidualBlock,
    attn: AttentionBlock,
    resnet1: ResidualBlock,
}

impl MidBlock {
    fn load(loader: &SafetensorsLoader, prefix: &str, dim: usize) -> Result<Self, MlxError> {
        let resnet0 = ResidualBlock::load(loader, &format!("{prefix}.resnets.0"), dim, dim)?;
        let attn = AttentionBlock::load(loader, &format!("{prefix}.attentions.0"), dim)?;
        let resnet1 = ResidualBlock::load(loader, &format!("{prefix}.resnets.1"), dim, dim)?;
        Ok(Self {
            resnet0,
            attn,
            resnet1,
        })
    }

    fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let h = self.resnet0.forward(x)?;
        let h = self.attn.forward(&h)?;
        self.resnet1.forward(&h)
    }
}

struct Resample {
    conv: Conv2dLayer,
    up: bool,
}

impl Resample {
    fn load(loader: &SafetensorsLoader, prefix: &str, up: bool) -> Result<Self, MlxError> {
        let conv_prefix = if loader.contains(&format!("{prefix}.resample.1.weight")) {
            format!("{prefix}.resample.1")
        } else {
            format!("{prefix}.conv")
        };
        let (stride, padding) = if up { ((1, 1), (1, 1)) } else { ((2, 2), (0, 0)) };
        let conv = Conv2dLayer::load(loader, &conv_prefix, stride, padding)?;
        Ok(Self { conv, up })
    }

    fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        if self.up {
            let up_h = ops::repeat_axis(x, 2, 1)?;
            let up_hw = ops::repeat_axis(&up_h, 2, 2)?;
            self.conv.forward(&up_hw)
        } else {
            let zero = MlxArray::from_f32(0.0).astype(x.dtype())?;
            let padded = ops::pad(x, &[1, 2], &[0, 0], &[1, 1], &zero, "constant")?;
            self.conv.forward(&padded)
        }
    }
}

/// Parameterless average-pool residual shortcut (`qwen21_avg_down.py`).
struct AvgDownShortcut {
    out_channels: i32,
    factor_t: i32,
    factor_s: i32,
    group_size: i32,
}

impl AvgDownShortcut {
    fn new(in_channels: usize, out_channels: usize, factor_t: usize, factor_s: usize) -> Self {
        let factor = factor_t * factor_s * factor_s;
        let group_size = (in_channels * factor) / out_channels;
        Self {
            out_channels: out_channels as i32,
            factor_t: factor_t as i32,
            factor_s: factor_s as i32,
            group_size: group_size as i32,
        }
    }

    fn forward_nhwc(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let nchw = x.transpose_axes(&[0, 3, 1, 2])?;
        let shape = nchw.shape();
        let (b, c, h, w) = (shape[0], shape[1], shape[2], shape[3]);
        let mut t_arr = nchw.expand_dims(2)?; // [B, C, 1, H, W]
        if self.factor_t == 2 {
            let zero = MlxArray::from_f32(0.0).astype(x.dtype())?;
            t_arr = ops::pad(&t_arr, &[2], &[1], &[0], &zero, "constant")?;
        }
        let hs = self.factor_s;
        let ws = self.factor_s;
        let reshaped = t_arr.reshape(&[b, c, 1, self.factor_t, h / hs, hs, w / ws, ws])?;
        let transposed = reshaped.transpose_axes(&[0, 1, 3, 5, 7, 2, 4, 6])?;
        let grouped =
            transposed.reshape(&[b, self.out_channels, self.group_size, h / hs, w / ws])?;
        let out_nchw = ops::mean_axis(&grouped, 2, false)?;
        out_nchw.transpose_axes(&[0, 2, 3, 1])
    }
}

/// Parameterless nearest-upsample residual shortcut (`qwen21_dup_up.py`).
struct DupUpShortcut {
    out_channels: i32,
    factor_t: i32,
    factor_s: i32,
    repeats: i32,
}

impl DupUpShortcut {
    fn new(in_channels: usize, out_channels: usize, factor_t: usize, factor_s: usize) -> Self {
        let factor = factor_t * factor_s * factor_s;
        let repeats = (out_channels * factor) / in_channels;
        Self {
            out_channels: out_channels as i32,
            factor_t: factor_t as i32,
            factor_s: factor_s as i32,
            repeats: repeats as i32,
        }
    }

    fn forward_nhwc(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let nchw = x.transpose_axes(&[0, 3, 1, 2])?;
        let shape = nchw.shape();
        let (b, h, w) = (shape[0], shape[2], shape[3]);
        let ft = self.factor_t;
        let fs = self.factor_s;
        let rep = ops::repeat_axis(&nchw, self.repeats, 1)?;
        let reshaped = rep.reshape(&[b, self.out_channels, ft, fs, fs, 1, h, w])?;
        let transposed = reshaped.transpose_axes(&[0, 1, 5, 2, 6, 3, 7, 4])?;
        let merged = transposed.reshape(&[b, self.out_channels, ft, h * fs, w * fs])?;
        let last_frame = merged.slice_axis(2, ft - 1, ft)?.squeeze_axis(2)?;
        last_frame.transpose_axes(&[0, 2, 3, 1])
    }
}

struct DownBlock {
    resnets: Vec<ResidualBlock>,
    downsampler: Option<Resample>,
    avg_shortcut: AvgDownShortcut,
}

impl DownBlock {
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        num_res_blocks: usize,
        down: bool,
        temporal: bool,
    ) -> Result<Self, MlxError> {
        let mut resnets = Vec::with_capacity(num_res_blocks);
        for i in 0..num_res_blocks {
            let block_in = if i == 0 { in_dim } else { out_dim };
            resnets.push(ResidualBlock::load(
                loader,
                &format!("{prefix}.resnets.{i}"),
                block_in,
                out_dim,
            )?);
        }
        let downsampler = if down {
            Some(Resample::load(
                loader,
                &format!("{prefix}.downsampler"),
                false,
            )?)
        } else {
            None
        };
        let avg_shortcut = AvgDownShortcut::new(
            in_dim,
            out_dim,
            if temporal { 2 } else { 1 },
            if down { 2 } else { 1 },
        );
        Ok(Self {
            resnets,
            downsampler,
            avg_shortcut,
        })
    }

    fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let shortcut = self.avg_shortcut.forward_nhwc(x)?;
        let mut h = x.clone();
        for res in &self.resnets {
            h = res.forward(&h)?;
        }
        if let Some(down) = &self.downsampler {
            h = down.forward(&h)?;
        }
        h.add(&shortcut)
    }
}

struct UpBlock {
    resnets: Vec<ResidualBlock>,
    upsampler: Option<Resample>,
    dup_shortcut: Option<DupUpShortcut>,
}

impl UpBlock {
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        num_res_blocks: usize,
        up: bool,
        temporal: bool,
    ) -> Result<Self, MlxError> {
        let count = num_res_blocks + 1;
        let mut resnets = Vec::with_capacity(count);
        for i in 0..count {
            let block_in = if i == 0 { in_dim } else { out_dim };
            resnets.push(ResidualBlock::load(
                loader,
                &format!("{prefix}.resnets.{i}"),
                block_in,
                out_dim,
            )?);
        }
        let (upsampler, dup_shortcut) = if up {
            (
                Some(Resample::load(
                    loader,
                    &format!("{prefix}.upsampler"),
                    true,
                )?),
                Some(DupUpShortcut::new(
                    in_dim,
                    out_dim,
                    if temporal { 2 } else { 1 },
                    2,
                )),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            resnets,
            upsampler,
            dup_shortcut,
        })
    }

    fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let original = x;
        let mut h = x.clone();
        for res in &self.resnets {
            h = res.forward(&h)?;
        }
        if let (Some(up), Some(shortcut_fn)) = (&self.upsampler, &self.dup_shortcut) {
            let sc = shortcut_fn.forward_nhwc(original)?;
            h = up.forward(&h)?.add(&sc)?;
        }
        Ok(h)
    }
}

struct VaeEncoder {
    conv_in: Conv2dLayer,
    down_blocks: Vec<DownBlock>,
    mid_block: MidBlock,
    norm_out: ChannelNorm,
    conv_out: Conv2dLayer,
}

impl VaeEncoder {
    fn load(loader: &SafetensorsLoader, cfg: &VaeConfig) -> Result<Self, MlxError> {
        let mut dims = Vec::with_capacity(cfg.dim_mult.len() + 1);
        dims.push(cfg.base_dim);
        for &m in &cfg.dim_mult {
            dims.push(cfg.base_dim * m);
        }

        let conv_in = Conv2dLayer::load(loader, "encoder.conv_in", (1, 1), (1, 1))?;
        let mut down_blocks = Vec::with_capacity(dims.len() - 1);
        for i in 0..(dims.len() - 1) {
            let down = i < dims.len() - 2;
            let temporal = cfg.temperal_downsample.get(i).copied().unwrap_or(false);
            down_blocks.push(DownBlock::load(
                loader,
                &format!("encoder.down_blocks.{i}"),
                dims[i],
                dims[i + 1],
                cfg.num_res_blocks,
                down,
                temporal,
            )?);
        }
        let last_dim = *dims.last().expect("dims non-empty");
        let mid_block = MidBlock::load(loader, "encoder.mid_block", last_dim)?;
        let norm_out = ChannelNorm::load(loader, "encoder.norm_out", last_dim)?;
        let conv_out = Conv2dLayer::load(loader, "encoder.conv_out", (1, 1), (1, 1))?;

        Ok(Self {
            conv_in,
            down_blocks,
            mid_block,
            norm_out,
            conv_out,
        })
    }

    fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let mut h = self.conv_in.forward(x)?;
        for block in &self.down_blocks {
            h = block.forward(&h)?;
            h.eval()?;
        }
        let h = self.mid_block.forward(&h)?;
        let h = ops::silu(&self.norm_out.forward(&h)?)?;
        self.conv_out.forward(&h)
    }
}

struct VaeDecoder {
    conv_in: Conv2dLayer,
    mid_block: MidBlock,
    up_blocks: Vec<UpBlock>,
    norm_out: ChannelNorm,
    conv_out: Conv2dLayer,
}

impl VaeDecoder {
    /// Two-pass row-strip tiling geometry matching `mflux` `Decoder` (`vae.py:70-139`).
    const STRIP_FROM: usize = 2;
    const LOW_ROWS: usize = 16;
    const STRIP_BUDGET: usize = 16_384;

    fn load(loader: &SafetensorsLoader, cfg: &VaeConfig) -> Result<Self, MlxError> {
        let last_mult = *cfg.dim_mult.last().unwrap_or(&8);
        let mut dims = Vec::with_capacity(cfg.dim_mult.len() + 1);
        dims.push(cfg.decoder_base_dim * last_mult);
        for &m in cfg.dim_mult.iter().rev() {
            dims.push(cfg.decoder_base_dim * m);
        }

        let conv_in = Conv2dLayer::load(loader, "decoder.conv_in", (1, 1), (1, 1))?;
        let mid_block = MidBlock::load(loader, "decoder.mid_block", dims[0])?;

        let temporal_rev: Vec<bool> = cfg.temperal_downsample.iter().copied().rev().collect();
        let mut up_blocks = Vec::with_capacity(dims.len() - 1);
        for i in 0..(dims.len() - 1) {
            let up = i < dims.len() - 2;
            let temporal = temporal_rev.get(i).copied().unwrap_or(false);
            up_blocks.push(UpBlock::load(
                loader,
                &format!("decoder.up_blocks.{i}"),
                dims[i],
                dims[i + 1],
                cfg.num_res_blocks,
                up,
                temporal,
            )?);
        }

        let last_dim = *dims.last().expect("dims non-empty");
        let norm_out = ChannelNorm::load(loader, "decoder.norm_out", last_dim)?;
        let conv_out = Conv2dLayer::load(loader, "decoder.conv_out", (1, 1), (1, 1))?;

        Ok(Self {
            conv_in,
            mid_block,
            up_blocks,
            norm_out,
            conv_out,
        })
    }

    fn forward(&self, x: &MlxArray, low_memory_strips: bool) -> Result<MlxArray, MlxError> {
        let h = self.mid_block.forward(&self.conv_in.forward(x)?)?;
        if !low_memory_strips || self.up_blocks.len() <= Self::STRIP_FROM {
            return self.run_up_tail(&h, 0);
        }

        // Pass 1: blocks 0..STRIP_FROM (high channels, low spatial res) in row strips.
        let first = Self::STRIP_FROM;
        let (halo_low, scale_low) = Self::strip_geometry(&self.up_blocks[..first], 0);
        let h = Self::run_in_strips(
            &h,
            Self::LOW_ROWS,
            halo_low,
            scale_low,
            |strip| self.run_blocks(strip, 0, first),
        )?;

        // Pass 2: remaining up_blocks + norm_out + conv_out in row strips.
        let mid_width = h.dim(2) as usize;
        let rows = Self::strip_rows(mid_width);
        let (halo_high, scale_high) = Self::strip_geometry(&self.up_blocks[first..], 1);
        Self::run_in_strips(&h, rows, halo_high, scale_high, |strip| {
            self.run_up_tail(strip, first)
        })
    }

    fn strip_rows(width: usize) -> usize {
        let mut rows = 64usize;
        while rows > 16 && rows * width > Self::STRIP_BUDGET {
            rows /= 2;
        }
        rows
    }

    fn strip_geometry(blocks: &[UpBlock], initial_halo: usize) -> (usize, usize) {
        let mut halo = initial_halo;
        let mut scale = 1usize;
        for block in blocks.iter().rev() {
            if block.upsampler.is_some() {
                halo = halo.div_ceil(2) + 1;
                scale *= 2;
            }
            halo += 2 * block.resnets.len();
        }
        (halo.div_ceil(4) * 4, scale)
    }

    /// Runs `f` over NHWC row strips (axis 1) with halo context, immediately evaluating and
    /// cropping each strip so intermediate full-image tensors are never materialized at once.
    fn run_in_strips<F>(
        x: &MlxArray,
        rows: usize,
        halo: usize,
        scale: usize,
        f: F,
    ) -> Result<MlxArray, MlxError>
    where
        F: Fn(&MlxArray) -> Result<MlxArray, MlxError>,
    {
        x.eval()?;
        let height = x.dim(1) as usize;
        if height <= rows + 2 * halo {
            return f(x);
        }

        let mut strips: Vec<MlxArray> = Vec::new();
        let mut top = 0usize;
        while top < height {
            let bottom = (top + rows).min(height);
            let a = top.saturating_sub(halo);
            let b = (bottom + halo).min(height);
            let chunk = x.slice_axis(1, a as i32, b as i32)?;
            let decoded = f(&chunk)?;
            let crop_start = ((top - a) * scale) as i32;
            let crop_stop = ((bottom - a) * scale) as i32;
            let cropped = decoded.slice_axis(1, crop_start, crop_stop)?.contiguous()?;
            cropped.eval()?;
            strips.push(cropped);
            top = bottom;
        }
        let refs: Vec<&MlxArray> = strips.iter().collect();
        let combined = ops::concatenate(&refs, 1)?;
        combined.eval()?;
        Ok(combined)
    }

    fn run_blocks(&self, x: &MlxArray, start: usize, stop: usize) -> Result<MlxArray, MlxError> {
        let mut h = x.clone();
        for block in &self.up_blocks[start..stop] {
            h = block.forward(&h)?;
            h.eval()?;
        }
        Ok(h)
    }

    fn run_up_tail(&self, x: &MlxArray, start: usize) -> Result<MlxArray, MlxError> {
        let mut h = x.clone();
        for block in &self.up_blocks[start..] {
            h = block.forward(&h)?;
            h.eval()?;
        }
        let h = ops::silu(&self.norm_out.forward(&h)?)?;
        self.conv_out.forward(&h)
    }
}

/// Native `AutoencoderKLQwenImage21` VAE (64-channel residual VAE, 16x spatial factor,
/// row-strip low-memory decoder, RGB <-> RGBA padding matching `mflux` `Qwen21VAE`).
pub struct AutoencoderKLQwenImage21 {
    pub config: VaeConfig,
    pub low_memory_decode: bool,
    encoder: VaeEncoder,
    decoder: VaeDecoder,
    quant_conv: Conv2dLayer,
    post_quant_conv: Conv2dLayer,
    mean: MlxArray,
    std: MlxArray,
}

impl AutoencoderKLQwenImage21 {
    pub fn load(
        model_dir: impl AsRef<Path>,
        config: VaeConfig,
        low_memory_decode: bool,
    ) -> Result<Self, ImageError> {
        let vae_dir = model_dir.as_ref().join("vae");
        let loader = SafetensorsLoader::open(&vae_dir)?;
        info!(
            z_dim = config.z_dim,
            low_memory_decode,
            "loading AutoencoderKLQwenImage21 VAE"
        );

        let encoder = VaeEncoder::load(&loader, &config)?;
        let decoder = VaeDecoder::load(&loader, &config)?;
        let quant_conv = Conv2dLayer::load(&loader, "quant_conv", (1, 1), (0, 0))?;
        let post_quant_conv = Conv2dLayer::load(&loader, "post_quant_conv", (1, 1), (0, 0))?;

        let c = config.z_dim as i32;
        let mean = MlxArray::from_slice_f32(&config.latents_mean, &[1, 1, 1, c])?;
        let std = MlxArray::from_slice_f32(&config.latents_std, &[1, 1, 1, c])?;
        let _ = clear_cache();

        Ok(Self {
            config,
            low_memory_decode,
            encoder,
            decoder,
            quant_conv,
            post_quant_conv,
            mean,
            std,
        })
    }

    /// Decodes packed transformer latents `[1, (H/16)*(W/16), 64]` into RGB tensor
    /// `[1, H, W, 3]` in `[-1.0, 1.0]` (`Float32`).
    pub fn decode_packed(
        &self,
        packed_latents: &MlxArray,
        height: u32,
        width: u32,
    ) -> Result<MlxArray, MlxError> {
        let lh = (height / self.config.scale_factor_spatial as u32) as i32;
        let lw = (width / self.config.scale_factor_spatial as u32) as i32;
        let z_dim = self.config.z_dim as i32;
        let nhwc = packed_latents
            .reshape(&[1, lh, lw, z_dim])?
            .astype(Dtype::Float32)?;
        let denorm = nhwc.mul(&self.std)?.add(&self.mean)?;
        let post = self.post_quant_conv.forward(&denorm)?;
        let rgba = self.decoder.forward(&post, self.low_memory_decode)?;
        // Drop alpha channel (channel 3 carries edit mask, not RGB content).
        let rgb = rgba.slice_axis(3, 0, 3)?;
        let min_v = MlxArray::from_f32(-1.0);
        let max_v = MlxArray::from_f32(1.0);
        ops::clip(&rgb, Some(&min_v), Some(&max_v))
    }

    /// Encodes an RGB image tensor `[1, H, W, 3]` in `[-1.0, 1.0]` (`Float32`) into packed
    /// transformer latents `[1, (H/16)*(W/16), 64]` in `BFloat16`.
    pub fn encode_to_packed(&self, rgb_nhwc: &MlxArray) -> Result<MlxArray, MlxError> {
        let shape = rgb_nhwc.shape();
        let (b, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
        let input = if c == 3 {
            let alpha = MlxArray::ones(&[b, h, w, 1], rgb_nhwc.dtype())?;
            ops::concatenate(&[rgb_nhwc, &alpha], 3)?
        } else {
            rgb_nhwc.clone()
        };
        let encoded = self.encoder.forward(&input.astype(Dtype::Float32)?)?;
        let moments = self.quant_conv.forward(&encoded)?;
        let z_dim = self.config.z_dim as i32;
        let mean_z = moments.slice_axis(3, 0, z_dim)?;
        let norm_z = mean_z.sub(&self.mean)?.div(&self.std)?;
        let z_shape = norm_z.shape();
        let tokens = z_shape[1] * z_shape[2];
        norm_z
            .reshape(&[b, tokens, z_dim])?
            .astype(Dtype::BFloat16)
    }
}

/// Converts a decoded `[-1.0, 1.0]` `[1, H, W, 3]` MLX tensor into PNG bytes via the `image` crate.
pub fn encode_rgb_tensor_to_png(rgb_nhwc: &MlxArray) -> Result<(Vec<u8>, u32, u32), ImageError> {
    let shape = rgb_nhwc.shape();
    if shape.len() != 4 || shape[0] != 1 || shape[3] != 3 {
        return Err(ImageError::ImageCodec(format!(
            "expected [1, H, W, 3] RGB tensor, got {shape:?}"
        )));
    }
    let height = shape[1] as u32;
    let width = shape[2] as u32;

    let zero = MlxArray::from_f32(0.0);
    let one = MlxArray::from_f32(1.0);
    let half = MlxArray::from_f32(0.5);
    let denorm = ops::clip(&rgb_nhwc.astype(Dtype::Float32)?.mul(&half)?.add(&half)?, Some(&zero), Some(&one))?;
    let floats = denorm.to_vec_f32()?;

    let mut pixels = Vec::with_capacity(floats.len());
    for v in floats {
        let byte = (v * 255.0).round().clamp(0.0, 255.0) as u8;
        pixels.push(byte);
    }

    let img = RgbImage::from_raw(width, height, pixels)
        .ok_or_else(|| ImageError::ImageCodec("failed to construct RgbImage from pixel buffer".into()))?;
    let mut out = Cursor::new(Vec::new());
    img.write_to(&mut out, ImageFormat::Png)
        .map_err(|e| ImageError::ImageCodec(format!("PNG encode failed: {e}")))?;
    Ok((out.into_inner(), width, height))
}

/// Decodes user-supplied image bytes (PNG/JPEG/WebP), resizes to `(width, height)`,
/// and converts to a `[-1.0, 1.0]` `[1, H, W, 3]` `Float32` MLX tensor for img2img.
pub fn decode_image_bytes_to_rgb_tensor(
    bytes: &[u8],
    target_width: u32,
    target_height: u32,
) -> Result<MlxArray, ImageError> {
    let dyn_img = image::load_from_memory(bytes)
        .map_err(|e| ImageError::ImageCodec(format!("failed to decode input image: {e}")))?;
    let resized = if dyn_img.width() != target_width || dyn_img.height() != target_height {
        dyn_img.resize_exact(target_width, target_height, FilterType::Lanczos3)
    } else {
        dyn_img
    };
    let rgb = resized.to_rgb8();
    let raw = rgb.as_raw();
    let mut floats = Vec::with_capacity(raw.len());
    for &b in raw {
        floats.push((b as f32 / 255.0) * 2.0 - 1.0);
    }
    Ok(MlxArray::from_slice_f32(
        &floats,
        &[1, target_height as i32, target_width as i32, 3],
    )?)
}
