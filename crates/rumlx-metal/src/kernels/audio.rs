use bytemuck::{Pod, Zeroable};

use super::RawElemParams;
use crate::MetalError;
use crate::buffer::MetalBuffer;
use crate::device::{KernelBinding, MetalCommandStream};

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawAudioSnakeParams {
    batch: u32,
    length: u32,
    channels: u32,
    log_params: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawAudioIm2ColParams {
    total_elems: u32,
    batch: u32,
    length: u32,
    channels: u32,
    kernel_size: u32,
    dilation: u32,
    stride: u32,
    pad_left: u32,
    out_len: u32,
    row_offset: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawAudioCol2ImParams {
    total_elems: u32,
    batch: u32,
    in_len: u32,
    out_len: u32,
    channels: u32,
    kernel_size: u32,
    stride: u32,
    padding: u32,
    has_bias: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

// ============================================================================
// Full-GPU AudioVAE Operators (BigVGAN 32 kHz Stereo Decoder — P0-5)
// ============================================================================

/// GPU fused BigVGAN 12-tap anti-alias 2× upsample -> SnakeBeta -> 2× downsample (`[B, T, C]` F32).
/// Eliminates all 127 CPU SnakeBeta sync points in AudioVAE!
#[allow(clippy::too_many_arguments)]
pub fn audio_alias_free_snake_f32(
    stream: &mut MetalCommandStream,
    input: &MetalBuffer,
    alpha_param: &MetalBuffer,
    beta_param: &MetalBuffer,
    up_filter: &MetalBuffer,
    down_filter: &MetalBuffer,
    output: &MetalBuffer,
    batch: usize,
    length: usize,
    channels: usize,
    log_params: bool,
) -> Result<(), MetalError> {
    if batch == 0 || length == 0 || channels == 0 {
        return Ok(());
    }
    let params = RawAudioSnakeParams {
        batch: batch as u32,
        length: length as u32,
        channels: channels as u32,
        log_params: u32::from(log_params),
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: input,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: alpha_param,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: beta_param,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: up_filter,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: down_filter,
            offset: 0,
            index: 4,
        },
        KernelBinding::Buffer {
            buffer: output,
            offset: 0,
            index: 5,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 6,
        },
    ];
    stream.dispatch_threads(
        "audio_alias_free_snake_f32",
        false,
        &bindings,
        None,
        (channels as u32, length as u32, batch as u32),
        (16, 16, 1),
    )
}

/// GPU plain SnakeBeta activation `x + sin^2(alpha * x) * inv_beta` on `[B, T, C]` F32 (P0-5).
#[allow(clippy::too_many_arguments)]
pub fn audio_snake_beta_f32(
    stream: &mut MetalCommandStream,
    input: &MetalBuffer,
    alpha_param: &MetalBuffer,
    beta_param: &MetalBuffer,
    output: &MetalBuffer,
    batch: usize,
    length: usize,
    channels: usize,
    log_params: bool,
) -> Result<(), MetalError> {
    let total = batch * length * channels;
    if total == 0 {
        return Ok(());
    }
    let params = RawAudioSnakeParams {
        batch: batch as u32,
        length: length as u32,
        channels: channels as u32,
        log_params: u32::from(log_params),
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: input,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: alpha_param,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: beta_param,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: output,
            offset: 0,
            index: 3,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 4,
        },
    ];
    stream.dispatch_threads(
        "audio_snake_beta_f32",
        false,
        &bindings,
        None,
        (total as u32, 1, 1),
        (256, 1, 1),
    )
}

/// GPU Conv1d im2col (`[B, T, C]` -> `[rows, kernel_size * C]` F32), supporting causal left-pad,
/// symmetric pad, dilation, stride, and chunked `row_offset` (P0-5).
#[allow(clippy::too_many_arguments)]
pub fn audio_causal_conv1d_im2col_f32(
    stream: &mut MetalCommandStream,
    x: &MetalBuffer,
    col: &MetalBuffer,
    batch: usize,
    length: usize,
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    stride: usize,
    pad_left: usize,
    out_len: usize,
    row_offset: usize,
    rows: usize,
) -> Result<(), MetalError> {
    let total_elems = rows * kernel_size * channels;
    if total_elems == 0 {
        return Ok(());
    }
    let params = RawAudioIm2ColParams {
        total_elems: total_elems as u32,
        batch: batch as u32,
        length: length as u32,
        channels: channels as u32,
        kernel_size: kernel_size as u32,
        dilation: dilation as u32,
        stride: stride as u32,
        pad_left: pad_left as u32,
        out_len: out_len as u32,
        row_offset: row_offset as u32,
        pad0: 0,
        pad1: 0,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: x,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: col,
            offset: 0,
            index: 1,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 2,
        },
    ];
    stream.dispatch_threads(
        "audio_causal_conv1d_im2col_f32",
        false,
        &bindings,
        None,
        (total_elems as u32, 1, 1),
        (256, 1, 1),
    )
}

/// GPU ConvTranspose1d gather-based col2im + optional bias (`[B * in_len, K * C]` -> `[B, out_len, C]`,
/// zero atomics, P0-5).
#[allow(clippy::too_many_arguments)]
pub fn audio_conv_transpose1d_col2im_f32(
    stream: &mut MetalCommandStream,
    col: &MetalBuffer,
    bias: Option<&MetalBuffer>,
    y: &MetalBuffer,
    batch: usize,
    in_len: usize,
    out_len: usize,
    channels: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
) -> Result<(), MetalError> {
    let total_elems = batch * out_len * channels;
    if total_elems == 0 {
        return Ok(());
    }
    let params = RawAudioCol2ImParams {
        total_elems: total_elems as u32,
        batch: batch as u32,
        in_len: in_len as u32,
        out_len: out_len as u32,
        channels: channels as u32,
        kernel_size: kernel_size as u32,
        stride: stride as u32,
        padding: padding as u32,
        has_bias: u32::from(bias.is_some()),
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: col,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: bias.unwrap_or(col),
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: y,
            offset: 0,
            index: 2,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 3,
        },
    ];
    stream.dispatch_threads(
        "audio_conv_transpose1d_col2im_f32",
        false,
        &bindings,
        None,
        (total_elems as u32, 1, 1),
        (256, 1, 1),
    )
}

/// GPU F32 weighted sum `dst[i] = alpha * a[i] + beta * b[i]` (AudioVAE residual fusion, P0-5).
pub fn audio_add_scaled_f32(
    stream: &mut MetalCommandStream,
    a: &MetalBuffer,
    b: &MetalBuffer,
    dst: &MetalBuffer,
    count: usize,
    alpha: f32,
    beta: f32,
) -> Result<(), MetalError> {
    if count == 0 {
        return Ok(());
    }
    let p = RawElemParams {
        count: count as u32,
        alpha,
        beta,
        ..Default::default()
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: a,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: b,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: dst,
            offset: 0,
            index: 2,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&p),
            index: 3,
        },
    ];
    stream.dispatch_threads(
        "audio_add_scaled_f32",
        false,
        &bindings,
        None,
        (count as u32, 1, 1),
        (256, 1, 1),
    )
}

/// GPU F32 clamp `dst[i] = clamp(src[i], min_val, max_val)` (AudioVAE final waveform clip).
pub fn audio_clip_f32(
    stream: &mut MetalCommandStream,
    src: &MetalBuffer,
    dst: &MetalBuffer,
    count: usize,
    min_val: f32,
    max_val: f32,
) -> Result<(), MetalError> {
    if count == 0 {
        return Ok(());
    }
    let p = RawElemParams {
        count: count as u32,
        alpha: min_val,
        beta: max_val,
        ..Default::default()
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: src,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: dst,
            offset: 0,
            index: 1,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&p),
            index: 2,
        },
    ];
    stream.dispatch_threads(
        "audio_clip_f32",
        false,
        &bindings,
        None,
        (count as u32, 1, 1),
        (256, 1, 1),
    )
}

