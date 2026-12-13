use std::io::Cursor;
use std::path::Path;

use image::metadata::Orientation;
use image::{
    DynamicImage, ImageDecoder, ImageFormat, ImageReader, RgbImage, RgbaImage, imageops::FilterType,
};
use rumlx_mlx::{Dtype, MlxArray, MlxError, SafetensorsLoader, fast, ops, safe_clear_cache};
use tracing::info;

use crate::config::{ImageError, VaeConfig};

/// Default VAE tiled encoding spatial tile dimensions (`3rd/mflux/.../vae_tiler.py:16`).
pub const VAE_ENCODE_TILE_SIZE: (usize, usize) = (512, 512);
/// Default VAE tiled encoding spatial overlap (`3rd/mflux/.../vae_tiler.py:17`).
pub const VAE_ENCODE_TILE_OVERLAP: (usize, usize) = (64, 64);

/// 2D convolution layer storing weights in MLX OHWI layout `[out_c, kH, kW, in_c]`
/// pre-cast to a single consistent `compute_dtype` at load time (zero hot-path weight casts).
struct Conv2dLayer {
    weight: MlxArray,
    bias: MlxArray,
    stride: (i32, i32),
    padding: (i32, i32),
    compute_dtype: Dtype,
}

impl Conv2dLayer {
    fn from_ohwi(
        weight: MlxArray,
        bias: MlxArray,
        stride: (i32, i32),
        padding: (i32, i32),
        compute_dtype: Dtype,
    ) -> Result<Self, MlxError> {
        let weight = if weight.dtype() == compute_dtype {
            weight.contiguous()?
        } else {
            weight.astype(compute_dtype)?.contiguous()?
        };
        let bias = if bias.dtype() == compute_dtype {
            bias.contiguous()?
        } else {
            bias.astype(compute_dtype)?.contiguous()?
        };
        weight.eval()?;
        bias.eval()?;
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            compute_dtype,
        })
    }

    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        stride: (i32, i32),
        padding: (i32, i32),
        compute_dtype: Dtype,
    ) -> Result<Self, MlxError> {
        let raw_w = loader.load_tensor(&format!("{prefix}.weight"))?;
        // Diffusers stores OIHW [out_c, in_c, kH, kW]; MLX conv2d expects OHWI [out_c, kH, kW, in_c].
        let weight = if raw_w.ndim() == 4 {
            raw_w.transpose_axes(&[0, 2, 3, 1])?
        } else {
            raw_w
        };
        let bias = loader.load_tensor(&format!("{prefix}.bias"))?;
        Self::from_ohwi(weight, bias, stride, padding, compute_dtype)
    }

    /// Runs 2D convolution without ever re-casting weights.
    ///
    /// When `x.dtype() == self.compute_dtype` (the normal path throughout `VaeEncoder` and
    /// `VaeDecoder`), zero `astype` ops are issued.
    fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let y = if x.dtype() == self.compute_dtype {
            ops::conv2d(x, &self.weight, self.stride, self.padding, (1, 1), 1)?
        } else {
            let x_cast = x.astype(self.compute_dtype)?;
            ops::conv2d(&x_cast, &self.weight, self.stride, self.padding, (1, 1), 1)?
        };
        y.add(&self.bias)
    }
}

/// Per-pixel L2 channel RMS norm (`blocks.py:21-36`) in NHWC layout.
///
/// Pre-casts and pre-scales `gamma * sqrt(channels)` into `Float32` once at load time so
/// hot-path decoding never re-casts `gamma` on every strip.
struct ChannelNorm {
    gamma_scaled_f32: MlxArray,
}

impl ChannelNorm {
    fn from_gamma(gamma: MlxArray, channels: usize) -> Result<Self, MlxError> {
        let scale = MlxArray::from_f32((channels as f32).sqrt());
        let gamma_scaled_f32 = gamma
            .reshape(&[channels as i32])?
            .astype(Dtype::Float32)?
            .mul(&scale)?
            .contiguous()?;
        gamma_scaled_f32.eval()?;
        Ok(Self { gamma_scaled_f32 })
    }

    fn load(loader: &SafetensorsLoader, prefix: &str, channels: usize) -> Result<Self, MlxError> {
        let key = if loader.contains(&format!("{prefix}.gamma")) {
            format!("{prefix}.gamma")
        } else {
            format!("{prefix}.weight")
        };
        let raw = loader.load_tensor(&key)?;
        Self::from_gamma(raw, channels)
    }

    fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let dt = x.dtype();
        let val = if dt == Dtype::Float32 {
            x.clone()
        } else {
            x.astype(Dtype::Float32)?
        };
        let sq_sum = ops::sum_axis(&ops::square(&val)?, -1, true)?;
        let eps = MlxArray::from_f32(1e-12);
        let norm = ops::maximum(&ops::sqrt(&sq_sum)?, &eps)?;
        let out = val.div(&norm)?.mul(&self.gamma_scaled_f32)?;
        if dt == Dtype::Float32 {
            Ok(out)
        } else {
            out.astype(dt)
        }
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
        compute_dtype: Dtype,
    ) -> Result<Self, MlxError> {
        let norm1 = ChannelNorm::load(loader, &format!("{prefix}.norm1"), in_dim)?;
        let conv1 = Conv2dLayer::load(
            loader,
            &format!("{prefix}.conv1"),
            (1, 1),
            (1, 1),
            compute_dtype,
        )?;
        let norm2 = ChannelNorm::load(loader, &format!("{prefix}.norm2"), out_dim)?;
        let conv2 = Conv2dLayer::load(
            loader,
            &format!("{prefix}.conv2"),
            (1, 1),
            (1, 1),
            compute_dtype,
        )?;
        let conv_shortcut = if in_dim != out_dim {
            Some(Conv2dLayer::load(
                loader,
                &format!("{prefix}.conv_shortcut"),
                (1, 1),
                (0, 0),
                compute_dtype,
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
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        dim: usize,
        compute_dtype: Dtype,
    ) -> Result<Self, MlxError> {
        let norm = ChannelNorm::load(loader, &format!("{prefix}.norm"), dim)?;
        let to_qkv = Conv2dLayer::load(
            loader,
            &format!("{prefix}.to_qkv"),
            (1, 1),
            (0, 0),
            compute_dtype,
        )?;
        let proj = Conv2dLayer::load(
            loader,
            &format!("{prefix}.proj"),
            (1, 1),
            (0, 0),
            compute_dtype,
        )?;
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
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        dim: usize,
        compute_dtype: Dtype,
    ) -> Result<Self, MlxError> {
        let resnet0 = ResidualBlock::load(
            loader,
            &format!("{prefix}.resnets.0"),
            dim,
            dim,
            compute_dtype,
        )?;
        let attn = AttentionBlock::load(loader, &format!("{prefix}.attentions.0"), dim, compute_dtype)?;
        let resnet1 = ResidualBlock::load(
            loader,
            &format!("{prefix}.resnets.1"),
            dim,
            dim,
            compute_dtype,
        )?;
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
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        up: bool,
        compute_dtype: Dtype,
    ) -> Result<Self, MlxError> {
        let conv_prefix = if loader.contains(&format!("{prefix}.resample.1.weight")) {
            format!("{prefix}.resample.1")
        } else {
            format!("{prefix}.conv")
        };
        let (stride, padding) = if up { ((1, 1), (1, 1)) } else { ((2, 2), (0, 0)) };
        let conv = Conv2dLayer::load(loader, &conv_prefix, stride, padding, compute_dtype)?;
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
    #[allow(clippy::too_many_arguments)]
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        num_res_blocks: usize,
        down: bool,
        temporal: bool,
        compute_dtype: Dtype,
    ) -> Result<Self, MlxError> {
        let mut resnets = Vec::with_capacity(num_res_blocks);
        for i in 0..num_res_blocks {
            let block_in = if i == 0 { in_dim } else { out_dim };
            resnets.push(ResidualBlock::load(
                loader,
                &format!("{prefix}.resnets.{i}"),
                block_in,
                out_dim,
                compute_dtype,
            )?);
        }
        let downsampler = if down {
            Some(Resample::load(
                loader,
                &format!("{prefix}.downsampler"),
                false,
                compute_dtype,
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
    #[allow(clippy::too_many_arguments)]
    fn load(
        loader: &SafetensorsLoader,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        num_res_blocks: usize,
        up: bool,
        temporal: bool,
        compute_dtype: Dtype,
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
                compute_dtype,
            )?);
        }
        let (upsampler, dup_shortcut) = if up {
            (
                Some(Resample::load(
                    loader,
                    &format!("{prefix}.upsampler"),
                    true,
                    compute_dtype,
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
    fn load(
        loader: &SafetensorsLoader,
        cfg: &VaeConfig,
        compute_dtype: Dtype,
    ) -> Result<Self, MlxError> {
        let mut dims = Vec::with_capacity(cfg.dim_mult.len() + 1);
        dims.push(cfg.base_dim);
        for &m in &cfg.dim_mult {
            dims.push(cfg.base_dim * m);
        }

        let conv_in = Conv2dLayer::load(loader, "encoder.conv_in", (1, 1), (1, 1), compute_dtype)?;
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
                compute_dtype,
            )?);
        }
        let last_dim = *dims.last().expect("dims non-empty");
        let mid_block = MidBlock::load(loader, "encoder.mid_block", last_dim, compute_dtype)?;
        let norm_out = ChannelNorm::load(loader, "encoder.norm_out", last_dim)?;
        let conv_out =
            Conv2dLayer::load(loader, "encoder.conv_out", (1, 1), (1, 1), compute_dtype)?;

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

    fn load(
        loader: &SafetensorsLoader,
        cfg: &VaeConfig,
        compute_dtype: Dtype,
    ) -> Result<Self, MlxError> {
        let last_mult = *cfg.dim_mult.last().unwrap_or(&8);
        let mut dims = Vec::with_capacity(cfg.dim_mult.len() + 1);
        dims.push(cfg.decoder_base_dim * last_mult);
        for &m in cfg.dim_mult.iter().rev() {
            dims.push(cfg.decoder_base_dim * m);
        }

        let conv_in = Conv2dLayer::load(loader, "decoder.conv_in", (1, 1), (1, 1), compute_dtype)?;
        let mid_block = MidBlock::load(loader, "decoder.mid_block", dims[0], compute_dtype)?;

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
                compute_dtype,
            )?);
        }

        let last_dim = *dims.last().expect("dims non-empty");
        let norm_out = ChannelNorm::load(loader, "decoder.norm_out", last_dim)?;
        let conv_out =
            Conv2dLayer::load(loader, "decoder.conv_out", (1, 1), (1, 1), compute_dtype)?;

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

/// Cosine blend ramp of length `n`: `0.5 - 0.5 * cos(pi * t)` for `t in [0, 1]`.
fn cosine_ramp(n: usize) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0.5];
    }
    let denom = (n - 1) as f32;
    (0..n)
        .map(|i| {
            let t = i as f32 / denom;
            0.5 - 0.5 * (t * std::f32::consts::PI).cos()
        })
        .collect()
}

/// NHWC cosine-blended tiled VAE encoder (`3rd/mflux/src/mflux/models/common/vae/vae_tiler.py:11-104`).
///
/// Splits a large `[1, H, W, C_in]` image into overlapping `(tile_h, tile_w)` tiles with
/// `(overlap_h, overlap_w)` cosine-feathered boundaries, invoking `encode_tile_fn` on each
/// tile to produce `[1, tile_lh, tile_lw, latent_channels]`.
pub fn encode_nhwc_tiled<F>(
    image_nhwc: &MlxArray,
    latent_channels: usize,
    spatial_scale: usize,
    tile_size: (usize, usize),
    tile_overlap: (usize, usize),
    mut encode_tile_fn: F,
) -> Result<MlxArray, MlxError>
where
    F: FnMut(&MlxArray) -> Result<MlxArray, MlxError>,
{
    let shape = image_nhwc.shape();
    if shape.len() != 4 {
        return Err(MlxError::ShapeMismatch(format!(
            "encode_nhwc_tiled expects 4D [B, H, W, C], got {shape:?}"
        )));
    }
    let (b, h, w) = (shape[0] as usize, shape[1] as usize, shape[2] as usize);
    let (tile_h, tile_w) = tile_size;
    let (overlap_h, overlap_w) = tile_overlap;

    if b != 1 || (h <= tile_h && w <= tile_w) {
        return encode_tile_fn(image_nhwc);
    }

    let scale = spatial_scale.max(1);
    let lat_tile_h = (tile_h / scale).max(1);
    let lat_tile_w = (tile_w / scale).max(1);
    let lat_ov_h = (overlap_h / scale).min(lat_tile_h.saturating_sub(1));
    let lat_ov_w = (overlap_w / scale).min(lat_tile_w.saturating_sub(1));

    let stride_h = (lat_tile_h.saturating_sub(lat_ov_h)).max(1);
    let stride_w = (lat_tile_w.saturating_sub(lat_ov_w)).max(1);

    let h_lat_total = h.div_ceil(scale);
    let w_lat_total = w.div_ceil(scale);

    let ramp_h = cosine_ramp(lat_ov_h);
    let ramp_w = cosine_ramp(lat_ov_w);

    let mut out_acc = vec![0.0f32; h_lat_total * w_lat_total * latent_channels];
    let mut weight_acc = vec![0.0f32; h_lat_total * w_lat_total];

    let mut y_lat = 0usize;
    while y_lat < h_lat_total {
        let y_lat_end = (y_lat + lat_tile_h).min(h_lat_total);
        if y_lat > 0 && (y_lat_end - y_lat) <= lat_ov_h {
            break;
        }
        let mut x_lat = 0usize;
        while x_lat < w_lat_total {
            let x_lat_end = (x_lat + lat_tile_w).min(w_lat_total);
            if x_lat > 0 && (x_lat_end - x_lat) <= lat_ov_w {
                break;
            }

            let y_px = y_lat * scale;
            let x_px = x_lat * scale;
            let y_px_end = (y_lat_end * scale).min(h);
            let x_px_end = (x_lat_end * scale).min(w);

            let tile_in = image_nhwc
                .slice_axis(1, y_px as i32, y_px_end as i32)?
                .slice_axis(2, x_px as i32, x_px_end as i32)?
                .contiguous()?;
            let enc = encode_tile_fn(&tile_in)?;
            let enc_shape = enc.shape();
            let enc_h = enc_shape[1] as usize;
            let enc_w = enc_shape[2] as usize;
            let enc_c = enc_shape[3] as usize;
            if enc_c != latent_channels {
                return Err(MlxError::ShapeMismatch(format!(
                    "tiled encode tile channels ({enc_c}) != latent_channels ({latent_channels})"
                )));
            }
            let enc_vals = enc.to_vec_f32()?;

            let eff_h = (y_lat_end - y_lat).min(enc_h).min(h_lat_total - y_lat);
            let eff_w = (x_lat_end - x_lat).min(enc_w).min(w_lat_total - x_lat);

            let ov_h = lat_ov_h.min(eff_h.saturating_sub(1));
            let ov_w = lat_ov_w.min(eff_w.saturating_sub(1));

            let mut wh = vec![1.0f32; eff_h];
            let mut ww = vec![1.0f32; eff_w];
            if ov_h > 0 {
                if y_lat > 0 {
                    wh[..ov_h].copy_from_slice(&ramp_h[..ov_h]);
                }
                if y_lat_end < h_lat_total {
                    for i in 0..ov_h {
                        wh[eff_h - ov_h + i] = 1.0 - ramp_h[i];
                    }
                }
            }
            if ov_w > 0 {
                if x_lat > 0 {
                    ww[..ov_w].copy_from_slice(&ramp_w[..ov_w]);
                }
                if x_lat_end < w_lat_total {
                    for i in 0..ov_w {
                        ww[eff_w - ov_w + i] = 1.0 - ramp_w[i];
                    }
                }
            }

            for (dy, &wy) in wh.iter().enumerate().take(eff_h) {
                for (dx, &wx) in ww.iter().enumerate().take(eff_w) {
                    let w2d = wy * wx;
                    let dst_pix = (y_lat + dy) * w_lat_total + (x_lat + dx);
                    weight_acc[dst_pix] += w2d;
                    let src_base = (dy * enc_w + dx) * latent_channels;
                    let dst_base = dst_pix * latent_channels;
                    for c in 0..latent_channels {
                        out_acc[dst_base + c] += enc_vals[src_base + c] * w2d;
                    }
                }
            }

            x_lat += stride_w;
        }
        y_lat += stride_h;
    }

    for (pix_idx, &w_sum) in weight_acc.iter().enumerate() {
        let inv = 1.0 / w_sum.max(1e-6);
        let base = pix_idx * latent_channels;
        for c in 0..latent_channels {
            out_acc[base + c] *= inv;
        }
    }

    MlxArray::from_slice_f32(
        &out_acc,
        &[1, h_lat_total as i32, w_lat_total as i32, latent_channels as i32],
    )
}

/// Native `AutoencoderKLQwenImage21` VAE (64-channel residual VAE, 16x spatial factor,
/// consistent weight/compute dtype eliminating hot-path BF16->F32 casts, row-strip
/// low-memory decoder, cosine-blended tiled encoder, RGB & RGBA output).
pub struct AutoencoderKLQwenImage21 {
    pub config: VaeConfig,
    pub low_memory_decode: bool,
    compute_dtype: Dtype,
    encoder: VaeEncoder,
    decoder: VaeDecoder,
    quant_conv: Conv2dLayer,
    post_quant_conv: Conv2dLayer,
    mean: MlxArray,
    std: MlxArray,
}

impl AutoencoderKLQwenImage21 {
    /// Loads the VAE keeping weights and computation in consistent `BFloat16` (matching
    /// the on-disk BF16 checkpoint with zero hot-path weight casts).
    pub fn load(
        model_dir: impl AsRef<Path>,
        config: VaeConfig,
        low_memory_decode: bool,
    ) -> Result<Self, ImageError> {
        Self::load_with_dtype(model_dir, config, low_memory_decode, Dtype::BFloat16)
    }

    /// Loads the VAE, pre-casting all Conv2d weights/biases and latent statistics once at
    /// load time to `compute_dtype` (`BFloat16`, `Float16`, or `Float32`) so hot-path
    /// encoding/decoding performs zero per-layer or per-strip weight casting.
    pub fn load_with_dtype(
        model_dir: impl AsRef<Path>,
        config: VaeConfig,
        low_memory_decode: bool,
        compute_dtype: Dtype,
    ) -> Result<Self, ImageError> {
        let vae_dir = model_dir.as_ref().join("vae");
        let loader = SafetensorsLoader::open(&vae_dir)?;
        info!(
            z_dim = config.z_dim,
            low_memory_decode,
            compute_dtype = %compute_dtype,
            "loading AutoencoderKLQwenImage21 VAE with unified compute dtype"
        );

        let encoder = VaeEncoder::load(&loader, &config, compute_dtype)?;
        let decoder = VaeDecoder::load(&loader, &config, compute_dtype)?;
        let quant_conv =
            Conv2dLayer::load(&loader, "quant_conv", (1, 1), (0, 0), compute_dtype)?;
        let post_quant_conv =
            Conv2dLayer::load(&loader, "post_quant_conv", (1, 1), (0, 0), compute_dtype)?;

        let c = config.z_dim as i32;
        let mean_f32 = MlxArray::from_slice_f32(&config.latents_mean, &[1, 1, 1, c])?;
        let std_f32 = MlxArray::from_slice_f32(&config.latents_std, &[1, 1, 1, c])?;
        let mean = if compute_dtype == Dtype::Float32 {
            mean_f32
        } else {
            mean_f32.astype(compute_dtype)?
        };
        let std = if compute_dtype == Dtype::Float32 {
            std_f32
        } else {
            std_f32.astype(compute_dtype)?
        };
        mean.eval()?;
        std.eval()?;
        let _ = safe_clear_cache();

        Ok(Self {
            config,
            low_memory_decode,
            compute_dtype,
            encoder,
            decoder,
            quant_conv,
            post_quant_conv,
            mean,
            std,
        })
    }

    pub fn compute_dtype(&self) -> Dtype {
        self.compute_dtype
    }

    /// Decodes packed transformer latents `[1, (H/16)*(W/16), 64]` into full 4-channel RGBA
    /// tensor `[1, H, W, 4]` in `[-1.0, 1.0]` (`compute_dtype`), preserving alpha for
    /// transparent PNG output.
    pub fn decode_packed_rgba(
        &self,
        packed_latents: &MlxArray,
        height: u32,
        width: u32,
    ) -> Result<MlxArray, MlxError> {
        let lh = (height / self.config.scale_factor_spatial as u32) as i32;
        let lw = (width / self.config.scale_factor_spatial as u32) as i32;
        let z_dim = self.config.z_dim as i32;
        let reshaped = packed_latents.reshape(&[1, lh, lw, z_dim])?;
        let nhwc = if reshaped.dtype() == self.compute_dtype {
            reshaped
        } else {
            reshaped.astype(self.compute_dtype)?
        };
        let denorm = nhwc.mul(&self.std)?.add(&self.mean)?;
        let post = self.post_quant_conv.forward(&denorm)?;
        let rgba = self.decoder.forward(&post, self.low_memory_decode)?;
        let min_v = MlxArray::from_f32(-1.0).astype(rgba.dtype())?;
        let max_v = MlxArray::from_f32(1.0).astype(rgba.dtype())?;
        ops::clip(&rgba, Some(&min_v), Some(&max_v))
    }

    /// Decodes packed transformer latents `[1, (H/16)*(W/16), 64]` into RGB tensor
    /// `[1, H, W, 3]` in `[-1.0, 1.0]` (`compute_dtype`).
    pub fn decode_packed(
        &self,
        packed_latents: &MlxArray,
        height: u32,
        width: u32,
    ) -> Result<MlxArray, MlxError> {
        let rgba = self.decode_packed_rgba(packed_latents, height, width)?;
        rgba.slice_axis(3, 0, 3)
    }

    /// Encodes an RGB (`[B, H, W, 3]`) or RGBA (`[B, H, W, 4]`) image tensor in `[-1.0, 1.0]`
    /// into packed transformer latents `[B, (H/16)*(W/16), 64]` in `BFloat16`.
    ///
    /// Automatically uses 512x512 cosine-blended tiled encoding when `low_memory_decode` is
    /// enabled and either dimension exceeds 512 px.
    pub fn encode_to_packed(&self, rgb_or_rgba_nhwc: &MlxArray) -> Result<MlxArray, MlxError> {
        let shape = rgb_or_rgba_nhwc.shape();
        let (b, h, w) = (shape[0] as usize, shape[1] as usize, shape[2] as usize);
        if self.low_memory_decode
            && b == 1
            && (h > VAE_ENCODE_TILE_SIZE.0 || w > VAE_ENCODE_TILE_SIZE.1)
        {
            return self.encode_to_packed_tiled(
                rgb_or_rgba_nhwc,
                VAE_ENCODE_TILE_SIZE,
                VAE_ENCODE_TILE_OVERLAP,
            );
        }
        self.encode_to_packed_direct(rgb_or_rgba_nhwc)
    }

    /// Encodes an RGB/RGBA NHWC tensor in a single untiled forward pass.
    pub fn encode_to_packed_direct(&self, rgb_or_rgba_nhwc: &MlxArray) -> Result<MlxArray, MlxError> {
        let input = self.prepare_encoder_input(rgb_or_rgba_nhwc)?;
        let encoded = self.encoder.forward(&input)?;
        let moments = self.quant_conv.forward(&encoded)?;
        let z_dim = self.config.z_dim as i32;
        let mean_z = moments.slice_axis(3, 0, z_dim)?;
        let norm_z = mean_z.sub(&self.mean)?.div(&self.std)?;
        let z_shape = norm_z.shape();
        let b = z_shape[0];
        let tokens = z_shape[1] * z_shape[2];
        norm_z
            .reshape(&[b, tokens, z_dim])?
            .astype(Dtype::BFloat16)
    }

    /// Encodes an RGB/RGBA NHWC tensor using cosine-feathered spatial tiles to cap peak VRAM
    /// on large img2img inputs (e.g. 1024x1024, 2048x2048).
    pub fn encode_to_packed_tiled(
        &self,
        rgb_or_rgba_nhwc: &MlxArray,
        tile_size: (usize, usize),
        tile_overlap: (usize, usize),
    ) -> Result<MlxArray, MlxError> {
        let input = self.prepare_encoder_input(rgb_or_rgba_nhwc)?;
        let z_dim = self.config.z_dim;
        let scale = self.config.scale_factor_spatial;

        let mean_z = encode_nhwc_tiled(&input, z_dim, scale, tile_size, tile_overlap, |tile| {
            let encoded = self.encoder.forward(tile)?;
            let moments = self.quant_conv.forward(&encoded)?;
            let tile_mean = moments.slice_axis(3, 0, z_dim as i32)?;
            tile_mean.eval()?;
            Ok(tile_mean)
        })?;
        let _ = safe_clear_cache();

        let mean_cast = if mean_z.dtype() == self.compute_dtype {
            mean_z
        } else {
            mean_z.astype(self.compute_dtype)?
        };
        let norm_z = mean_cast.sub(&self.mean)?.div(&self.std)?;
        let z_shape = norm_z.shape();
        let tokens = z_shape[1] * z_shape[2];
        norm_z
            .reshape(&[z_shape[0], tokens, z_dim as i32])?
            .astype(Dtype::BFloat16)
    }

    fn prepare_encoder_input(&self, img_nhwc: &MlxArray) -> Result<MlxArray, MlxError> {
        let shape = img_nhwc.shape();
        let (b, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
        let cast = if img_nhwc.dtype() == self.compute_dtype {
            img_nhwc.clone()
        } else {
            img_nhwc.astype(self.compute_dtype)?
        };
        if c == 3 {
            let alpha = MlxArray::ones(&[b, h, w, 1], self.compute_dtype)?;
            ops::concatenate(&[&cast, &alpha], 3)
        } else {
            Ok(cast)
        }
    }
}

/// Evaluates a tiny standalone Conv2d + ChannelNorm micro-block in `compute_dtype`
/// (exposed for numerical precision & dtype consistency regression tests).
pub fn vae_conv_norm_smoke_step(
    x: &MlxArray,
    weight_ohwi: &MlxArray,
    bias: &MlxArray,
    gamma: &MlxArray,
    compute_dtype: Dtype,
) -> Result<(MlxArray, Dtype, Dtype), MlxError> {
    let channels = bias.dim(0) as usize;
    let conv = Conv2dLayer::from_ohwi(
        weight_ohwi.clone(),
        bias.clone(),
        (1, 1),
        (1, 1),
        compute_dtype,
    )?;
    let norm = ChannelNorm::from_gamma(gamma.clone(), channels)?;
    let x_in = if x.dtype() == compute_dtype {
        x.clone()
    } else {
        x.astype(compute_dtype)?
    };
    let h = conv.forward(&x_in)?;
    let out = norm.forward(&h)?;
    Ok((out, conv.weight.dtype(), h.dtype()))
}

/// Performs GPU-side quantization of a `[-1.0, 1.0]` floating tensor into `[H, W, C]` `u8` bytes:
/// `round(clip(x * 127.5 + 127.5, 0, 255)).astype(UInt8)`, copying only 1 byte/channel back
/// to the host (4x less GPU->CPU transfer than copying `Float32`).
pub fn quantize_image_tensor_to_u8(tensor_nhwc: &MlxArray) -> Result<Vec<u8>, MlxError> {
    let f32_arr = if tensor_nhwc.dtype() == Dtype::Float32 {
        tensor_nhwc.clone()
    } else {
        tensor_nhwc.astype(Dtype::Float32)?
    };
    let scale = MlxArray::from_f32(127.5);
    let zero = MlxArray::from_f32(0.0);
    let max_u8 = MlxArray::from_f32(255.0);
    let scaled = f32_arr.mul(&scale)?.add(&scale)?;
    let clamped = ops::clip(&scaled, Some(&zero), Some(&max_u8))?;
    let rounded = ops::round(&clamped, 0)?;
    let u8_arr = rounded.astype(Dtype::UInt8)?;
    u8_arr.to_vec_u8()
}

/// Converts a decoded `[-1.0, 1.0]` `[1, H, W, 3]` MLX tensor into RGB PNG bytes using GPU
/// `UInt8` quantization.
pub fn encode_rgb_tensor_to_png(rgb_nhwc: &MlxArray) -> Result<(Vec<u8>, u32, u32), ImageError> {
    let shape = rgb_nhwc.shape();
    if shape.len() != 4 || shape[0] != 1 || shape[3] != 3 {
        return Err(ImageError::ImageCodec(format!(
            "expected [1, H, W, 3] RGB tensor, got {shape:?}"
        )));
    }
    let height = shape[1] as u32;
    let width = shape[2] as u32;
    let pixels = quantize_image_tensor_to_u8(rgb_nhwc)?;

    let img = RgbImage::from_raw(width, height, pixels)
        .ok_or_else(|| ImageError::ImageCodec("failed to construct RgbImage from pixel buffer".into()))?;
    let mut out = Cursor::new(Vec::new());
    img.write_to(&mut out, ImageFormat::Png)
        .map_err(|e| ImageError::ImageCodec(format!("PNG encode failed: {e}")))?;
    Ok((out.into_inner(), width, height))
}

/// Converts a decoded `[-1.0, 1.0]` `[1, H, W, 4]` MLX tensor into RGBA transparent PNG bytes
/// using GPU `UInt8` quantization.
pub fn encode_rgba_tensor_to_png(rgba_nhwc: &MlxArray) -> Result<(Vec<u8>, u32, u32), ImageError> {
    let shape = rgba_nhwc.shape();
    if shape.len() != 4 || shape[0] != 1 || shape[3] != 4 {
        return Err(ImageError::ImageCodec(format!(
            "expected [1, H, W, 4] RGBA tensor, got {shape:?}"
        )));
    }
    let height = shape[1] as u32;
    let width = shape[2] as u32;
    let pixels = quantize_image_tensor_to_u8(rgba_nhwc)?;

    let img = RgbaImage::from_raw(width, height, pixels).ok_or_else(|| {
        ImageError::ImageCodec("failed to construct RgbaImage from pixel buffer".into())
    })?;
    let mut out = Cursor::new(Vec::new());
    img.write_to(&mut out, ImageFormat::Png)
        .map_err(|e| ImageError::ImageCodec(format!("RGBA PNG encode failed: {e}")))?;
    Ok((out.into_inner(), width, height))
}

/// Converts a `[1, H, W, 3]` (RGB) or `[1, H, W, 4]` (RGBA) tensor in `[-1.0, 1.0]` into PNG bytes.
pub fn encode_image_tensor_to_png(tensor_nhwc: &MlxArray) -> Result<(Vec<u8>, u32, u32), ImageError> {
    let shape = tensor_nhwc.shape();
    if shape.len() != 4 || shape[0] != 1 {
        return Err(ImageError::ImageCodec(format!(
            "expected [1, H, W, 3|4] image tensor, got {shape:?}"
        )));
    }
    match shape[3] {
        3 => encode_rgb_tensor_to_png(tensor_nhwc),
        4 => encode_rgba_tensor_to_png(tensor_nhwc),
        c => Err(ImageError::ImageCodec(format!(
            "unsupported channel count {c}; expected 3 (RGB) or 4 (RGBA)"
        ))),
    }
}

/// Decodes raw image bytes (PNG/JPEG/WebP) and applies EXIF orientation transposition so
/// rotated phone photos are upright before resizing or encoding (`mflux` `open_oriented`).
pub fn decode_oriented_image(bytes: &[u8]) -> Result<DynamicImage, ImageError> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| ImageError::ImageCodec(format!("failed to sniff input image format: {e}")))?;
    let mut decoder = reader
        .into_decoder()
        .map_err(|e| ImageError::ImageCodec(format!("failed to create image decoder: {e}")))?;
    let mut orientation = decoder
        .orientation()
        .unwrap_or(Orientation::NoTransforms);
    if orientation == Orientation::NoTransforms
        && let Some(parsed) = sniff_exif_orientation_fallback(bytes)
    {
        orientation = parsed;
    }
    let mut dyn_img = DynamicImage::from_decoder(decoder)
        .map_err(|e| ImageError::ImageCodec(format!("failed to decode input image: {e}")))?;
    dyn_img.apply_orientation(orientation);
    Ok(dyn_img)
}

/// Composites an image's alpha channel over opaque white `(255, 255, 255)` before converting
/// to RGB (`3rd/mflux/src/mflux/utils/image_util.py:175-180`).
///
/// Prevents transparent PNGs from exposing undefined garbage RGB under `alpha == 0` pixels.
/// Opaque inputs (`alpha == 255` or no alpha channel) are returned unchanged.
pub fn composite_alpha_over_white(img: &DynamicImage) -> RgbImage {
    if !img.color().has_alpha() {
        return img.to_rgb8();
    }
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut rgb_raw = Vec::with_capacity((w as usize) * (h as usize) * 3);
    for px in rgba.pixels() {
        let a = px[3] as u32;
        if a == 255 {
            rgb_raw.push(px[0]);
            rgb_raw.push(px[1]);
            rgb_raw.push(px[2]);
        } else if a == 0 {
            rgb_raw.push(255);
            rgb_raw.push(255);
            rgb_raw.push(255);
        } else {
            let inv_a = 255 - a;
            rgb_raw.push(((px[0] as u32 * a + 255 * inv_a + 127) / 255) as u8);
            rgb_raw.push(((px[1] as u32 * a + 255 * inv_a + 127) / 255) as u8);
            rgb_raw.push(((px[2] as u32 * a + 255 * inv_a + 127) / 255) as u8);
        }
    }
    RgbImage::from_raw(w, h, rgb_raw).expect("exact RGB buffer length")
}

/// Decodes user-supplied image bytes (PNG/JPEG/WebP), applies EXIF orientation correction,
/// composites any alpha channel over opaque white, resizes to `(target_width, target_height)`,
/// and converts to a `[-1.0, 1.0]` `[1, H, W, 3]` `Float32` MLX tensor for img2img.
pub fn decode_image_bytes_to_rgb_tensor(
    bytes: &[u8],
    target_width: u32,
    target_height: u32,
) -> Result<MlxArray, ImageError> {
    let oriented = decode_oriented_image(bytes)?;
    // Composite alpha over white BEFORE Lanczos resampling so hidden RGB under transparent
    // pixels cannot ring across semi-transparent boundaries.
    let composited = DynamicImage::ImageRgb8(composite_alpha_over_white(&oriented));
    let resized = if composited.width() != target_width || composited.height() != target_height {
        composited.resize_exact(target_width, target_height, FilterType::Lanczos3)
    } else {
        composited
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

/// Decodes user-supplied image bytes (PNG/JPEG/WebP), applies EXIF orientation correction,
/// preserves the alpha channel, resizes to `(target_width, target_height)`, and converts to
/// a `[-1.0, 1.0]` `[1, H, W, 4]` `Float32` MLX tensor.
pub fn decode_image_bytes_to_rgba_tensor(
    bytes: &[u8],
    target_width: u32,
    target_height: u32,
) -> Result<MlxArray, ImageError> {
    let oriented = decode_oriented_image(bytes)?;
    let resized = if oriented.width() != target_width || oriented.height() != target_height {
        oriented.resize_exact(target_width, target_height, FilterType::Lanczos3)
    } else {
        oriented
    };
    let rgba = resized.to_rgba8();
    let raw = rgba.as_raw();
    let mut floats = Vec::with_capacity(raw.len());
    for &b in raw {
        floats.push((b as f32 / 255.0) * 2.0 - 1.0);
    }
    Ok(MlxArray::from_slice_f32(
        &floats,
        &[1, target_height as i32, target_width as i32, 4],
    )?)
}

/// Lightweight fallback EXIF Orientation (TIFF tag `0x0112`) parser for JPEG `APP1` and
/// PNG `eXIf` chunks, complementing `image::ImageDecoder::orientation`.
fn sniff_exif_orientation_fallback(bytes: &[u8]) -> Option<Orientation> {
    // 1. JPEG: starts with SOI 0xFF 0xD8, scan APP1 (0xFF 0xE1) segments with "Exif\0\0"
    if bytes.len() >= 4 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let mut pos = 2usize;
        while pos + 4 <= bytes.len() {
            if bytes[pos] != 0xFF {
                break;
            }
            while pos < bytes.len() && bytes[pos] == 0xFF {
                pos += 1;
            }
            if pos >= bytes.len() {
                break;
            }
            let marker = bytes[pos];
            pos += 1;
            if marker == 0xD9 || marker == 0xDA {
                break; // EOI or SOS
            }
            if pos + 2 > bytes.len() {
                break;
            }
            let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
            if seg_len < 2 || pos + seg_len > bytes.len() {
                break;
            }
            let payload = &bytes[pos + 2..pos + seg_len];
            if marker == 0xE1
                && payload.len() > 6
                && &payload[..6] == b"Exif\0\0"
                && let Some(o) = parse_tiff_orientation(&payload[6..])
            {
                return Some(o);
            }
            pos += seg_len;
        }
    }
    // 2. PNG: signature + chunk scan for `eXIf`
    if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        let mut pos = 8usize;
        while pos + 12 <= bytes.len() {
            let chunk_len =
                u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                    as usize;
            let chunk_type = &bytes[pos + 4..pos + 8];
            let data_start = pos + 8;
            let data_end = data_start.checked_add(chunk_len)?;
            if data_end + 4 > bytes.len() {
                break;
            }
            if chunk_type == b"eXIf" {
                let payload = &bytes[data_start..data_end];
                let tiff = if payload.len() > 6 && &payload[..6] == b"Exif\0\0" {
                    &payload[6..]
                } else {
                    payload
                };
                if let Some(o) = parse_tiff_orientation(tiff) {
                    return Some(o);
                }
            }
            if chunk_type == b"IEND" {
                break;
            }
            pos = data_end + 4;
        }
    }
    None
}

fn parse_tiff_orientation(tiff: &[u8]) -> Option<Orientation> {
    if tiff.len() < 8 {
        return None;
    }
    let le = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let read_u16 = |off: usize| -> Option<u16> {
        let b = tiff.get(off..off + 2)?;
        Some(if le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        })
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let b = tiff.get(off..off + 4)?;
        Some(if le {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        })
    };
    if read_u16(2)? != 42 {
        return None;
    }
    let ifd0 = read_u32(4)? as usize;
    let num_entries = read_u16(ifd0)? as usize;
    for i in 0..num_entries {
        let entry = ifd0 + 2 + i * 12;
        let tag = read_u16(entry)?;
        if tag == 0x0112 {
            let val = read_u16(entry + 8)?;
            return Orientation::from_exif(val as u8);
        }
    }
    None
}
