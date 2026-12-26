use bytemuck::{Pod, Zeroable};

use super::RawElemParams;
use super::elementwise::dispatch_cast;
use crate::MetalError;
use crate::buffer::MetalBuffer;
use crate::device::{KernelBinding, MetalCommandStream};

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawGroupNormParams {
    n: u32,
    c: u32,
    spatial: u32,
    groups: u32,
    silu: u32,
    has_affine: u32,
    eps: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawConv2dParams {
    n: u32,
    c_in: u32,
    h_in: u32,
    w_in: u32,
    c_out: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
    has_bias: u32,
    silu: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawConv3dParams {
    n: u32,
    c_in: u32,
    t_in: u32,
    h_in: u32,
    w_in: u32,
    c_out: u32,
    t_out: u32,
    h_out: u32,
    w_out: u32,
    kt: u32,
    kh: u32,
    kw: u32,
    stride_t: u32,
    stride_h: u32,
    stride_w: u32,
    pad_t: u32,
    pad_h: u32,
    pad_w: u32,
    has_bias: u32,
    silu: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawUpsampleParams {
    n: u32,
    c: u32,
    h_in: u32,
    w_in: u32,
    scale_h: u32,
    scale_w: u32,
    pad0: u32,
    pad1: u32,
}

// ============================================================================
// BF16 VAE Operations (`bf16_vae_ops`)
// ============================================================================

/// Configuration for NCHW 2D convolution (`bf16_vae_ops::conv2d`).
#[derive(Debug, Clone, Copy)]
pub struct Conv2dConfig {
    pub n: usize,
    pub c_in: usize,
    pub h_in: usize,
    pub w_in: usize,
    pub c_out: usize,
    pub kh: usize,
    pub kw: usize,
    pub stride_h: usize,
    pub stride_w: usize,
    pub pad_h: usize,
    pub pad_w: usize,
    pub silu: bool,
}

impl Conv2dConfig {
    pub fn out_hw(&self) -> (usize, usize) {
        let h_out = (self.h_in + 2 * self.pad_h - self.kh) / self.stride_h + 1;
        let w_out = (self.w_in + 2 * self.pad_w - self.kw) / self.stride_w + 1;
        (h_out, w_out)
    }
}

/// Configuration for NCTHW 3D convolution (`bf16_vae_ops::conv3d`).
#[derive(Debug, Clone, Copy)]
pub struct Conv3dConfig {
    pub n: usize,
    pub c_in: usize,
    pub t_in: usize,
    pub h_in: usize,
    pub w_in: usize,
    pub c_out: usize,
    pub kt: usize,
    pub kh: usize,
    pub kw: usize,
    pub stride_t: usize,
    pub stride_h: usize,
    pub stride_w: usize,
    pub pad_t: usize,
    pub pad_h: usize,
    pub pad_w: usize,
    pub silu: bool,
}

impl Conv3dConfig {
    pub fn out_thw(&self) -> (usize, usize, usize) {
        let t_out = (self.t_in + 2 * self.pad_t - self.kt) / self.stride_t + 1;
        let h_out = (self.h_in + 2 * self.pad_h - self.kh) / self.stride_h + 1;
        let w_out = (self.w_in + 2 * self.pad_w - self.kw) / self.stride_w + 1;
        (t_out, h_out, w_out)
    }
}

/// BF16 VAE kernel launchers backed by `rumlx_base.metallib` (M1–M6 compatible).
pub mod bf16_vae_ops {
    use super::*;

    /// BF16 GroupNorm + optional SiLU on NCHW / NCTHW tensors (`spatial = H*W` or `T*H*W`).
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_silu(
        stream: &mut MetalCommandStream,
        x_bf16: &MetalBuffer,
        gamma_f32: Option<&MetalBuffer>,
        beta_f32: Option<&MetalBuffer>,
        out_bf16: &MetalBuffer,
        n: usize,
        c: usize,
        spatial: usize,
        groups: usize,
        eps: f32,
        silu: bool,
    ) -> Result<(), MetalError> {
        if groups == 0 || !c.is_multiple_of(groups) {
            return Err(MetalError::InvalidShape(format!(
                "group_norm_silu channels ({c}) must be divisible by groups ({groups})"
            )));
        }
        let has_affine = gamma_f32.is_some() && beta_f32.is_some();
        let params = RawGroupNormParams {
            n: n as u32,
            c: c as u32,
            spatial: spatial as u32,
            groups: groups as u32,
            silu: u32::from(silu),
            has_affine: u32::from(has_affine),
            eps,
            pad0: 0,
        };
        let bindings = [
            KernelBinding::Buffer {
                buffer: x_bf16,
                offset: 0,
                index: 0,
            },
            KernelBinding::Buffer {
                buffer: gamma_f32.unwrap_or(x_bf16),
                offset: 0,
                index: 1,
            },
            KernelBinding::Buffer {
                buffer: beta_f32.unwrap_or(x_bf16),
                offset: 0,
                index: 2,
            },
            KernelBinding::Buffer {
                buffer: out_bf16,
                offset: 0,
                index: 3,
            },
            KernelBinding::Bytes {
                data: bytemuck::bytes_of(&params),
                index: 4,
            },
        ];
        stream.dispatch_threadgroups(
            "vae_group_norm_silu_bf16",
            false,
            &bindings,
            None,
            (groups as u32, n as u32, 1),
            (256, 1, 1),
        )
    }

    /// BF16 NCHW 2D convolution (`weights [C_out, C_in, kh, kw]` BF16, optional `bias [C_out]` F32).
    pub fn conv2d(
        stream: &mut MetalCommandStream,
        x_bf16: &MetalBuffer,
        w_bf16: &MetalBuffer,
        bias_f32: Option<&MetalBuffer>,
        out_bf16: &MetalBuffer,
        cfg: &Conv2dConfig,
    ) -> Result<(), MetalError> {
        let (h_out, w_out) = cfg.out_hw();
        let params = RawConv2dParams {
            n: cfg.n as u32,
            c_in: cfg.c_in as u32,
            h_in: cfg.h_in as u32,
            w_in: cfg.w_in as u32,
            c_out: cfg.c_out as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
            kh: cfg.kh as u32,
            kw: cfg.kw as u32,
            stride_h: cfg.stride_h as u32,
            stride_w: cfg.stride_w as u32,
            pad_h: cfg.pad_h as u32,
            pad_w: cfg.pad_w as u32,
            has_bias: u32::from(bias_f32.is_some()),
            silu: u32::from(cfg.silu),
            pad0: 0,
        };
        let bindings = [
            KernelBinding::Buffer {
                buffer: x_bf16,
                offset: 0,
                index: 0,
            },
            KernelBinding::Buffer {
                buffer: w_bf16,
                offset: 0,
                index: 1,
            },
            KernelBinding::Buffer {
                buffer: bias_f32.unwrap_or(x_bf16),
                offset: 0,
                index: 2,
            },
            KernelBinding::Buffer {
                buffer: out_bf16,
                offset: 0,
                index: 3,
            },
            KernelBinding::Bytes {
                data: bytemuck::bytes_of(&params),
                index: 4,
            },
        ];
        stream.dispatch_threads(
            "vae_conv2d_bf16",
            false,
            &bindings,
            None,
            (w_out as u32, h_out as u32, (cfg.n * cfg.c_out) as u32),
            (8, 8, 1),
        )
    }

    /// BF16 NCTHW 3D convolution (`weights [C_out, C_in, kt, kh, kw]` BF16, optional `bias` F32).
    pub fn conv3d(
        stream: &mut MetalCommandStream,
        x_bf16: &MetalBuffer,
        w_bf16: &MetalBuffer,
        bias_f32: Option<&MetalBuffer>,
        out_bf16: &MetalBuffer,
        cfg: &Conv3dConfig,
    ) -> Result<(), MetalError> {
        let (t_out, h_out, w_out) = cfg.out_thw();
        let params = RawConv3dParams {
            n: cfg.n as u32,
            c_in: cfg.c_in as u32,
            t_in: cfg.t_in as u32,
            h_in: cfg.h_in as u32,
            w_in: cfg.w_in as u32,
            c_out: cfg.c_out as u32,
            t_out: t_out as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
            kt: cfg.kt as u32,
            kh: cfg.kh as u32,
            kw: cfg.kw as u32,
            stride_t: cfg.stride_t as u32,
            stride_h: cfg.stride_h as u32,
            stride_w: cfg.stride_w as u32,
            pad_t: cfg.pad_t as u32,
            pad_h: cfg.pad_h as u32,
            pad_w: cfg.pad_w as u32,
            has_bias: u32::from(bias_f32.is_some()),
            silu: u32::from(cfg.silu),
        };
        let bindings = [
            KernelBinding::Buffer {
                buffer: x_bf16,
                offset: 0,
                index: 0,
            },
            KernelBinding::Buffer {
                buffer: w_bf16,
                offset: 0,
                index: 1,
            },
            KernelBinding::Buffer {
                buffer: bias_f32.unwrap_or(x_bf16),
                offset: 0,
                index: 2,
            },
            KernelBinding::Buffer {
                buffer: out_bf16,
                offset: 0,
                index: 3,
            },
            KernelBinding::Bytes {
                data: bytemuck::bytes_of(&params),
                index: 4,
            },
        ];
        stream.dispatch_threads(
            "vae_conv3d_bf16",
            false,
            &bindings,
            None,
            (
                w_out as u32,
                h_out as u32,
                (cfg.n * cfg.c_out * t_out) as u32,
            ),
            (8, 8, 1),
        )
    }

    /// BF16 nearest-neighbor spatial upsample (`NCHW`).
    #[allow(clippy::too_many_arguments)]
    pub fn upsample_nearest(
        stream: &mut MetalCommandStream,
        x_bf16: &MetalBuffer,
        out_bf16: &MetalBuffer,
        n: usize,
        c: usize,
        h_in: usize,
        w_in: usize,
        scale_h: usize,
        scale_w: usize,
    ) -> Result<(), MetalError> {
        let params = RawUpsampleParams {
            n: n as u32,
            c: c as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            scale_h: scale_h as u32,
            scale_w: scale_w as u32,
            pad0: 0,
            pad1: 0,
        };
        let bindings = [
            KernelBinding::Buffer {
                buffer: x_bf16,
                offset: 0,
                index: 0,
            },
            KernelBinding::Buffer {
                buffer: out_bf16,
                offset: 0,
                index: 1,
            },
            KernelBinding::Bytes {
                data: bytemuck::bytes_of(&params),
                index: 2,
            },
        ];
        stream.dispatch_threads(
            "vae_upsample_nearest_bf16",
            false,
            &bindings,
            None,
            ((w_in * scale_w) as u32, (h_in * scale_h) as u32, (n * c) as u32),
            (8, 8, 1),
        )
    }

    /// Elementwise BF16 SiLU activation.
    pub fn silu(
        stream: &mut MetalCommandStream,
        src_bf16: &MetalBuffer,
        dst_bf16: &MetalBuffer,
        count: usize,
    ) -> Result<(), MetalError> {
        dispatch_cast(stream, "vae_silu_bf16", src_bf16, dst_bf16, count)
    }

    /// Elementwise BF16 weighted sum `dst = alpha * a + beta * b`.
    pub fn add_scaled(
        stream: &mut MetalCommandStream,
        a_bf16: &MetalBuffer,
        b_bf16: &MetalBuffer,
        dst_bf16: &MetalBuffer,
        count: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<(), MetalError> {
        let p = RawElemParams {
            count: count as u32,
            alpha,
            beta,
            ..Default::default()
        };
        let bindings = [
            KernelBinding::Buffer {
                buffer: a_bf16,
                offset: 0,
                index: 0,
            },
            KernelBinding::Buffer {
                buffer: b_bf16,
                offset: 0,
                index: 1,
            },
            KernelBinding::Buffer {
                buffer: dst_bf16,
                offset: 0,
                index: 2,
            },
            KernelBinding::Bytes {
                data: bytemuck::bytes_of(&p),
                index: 3,
            },
        ];
        stream.dispatch_threads(
            "vae_add_bf16",
            false,
            &bindings,
            None,
            (count as u32, 1, 1),
            (256, 1, 1),
        )
    }
}
