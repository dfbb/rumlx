use bytemuck::{Pod, Zeroable};

use super::attention::VsaAttentionDtype;
use super::{BufferSlice, RawElemParams};
use crate::MetalError;
use crate::buffer::MetalBuffer;
use crate::device::{KernelBinding, MetalCommandStream};

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawRmsNormParams {
    m: u32,
    d: u32,
    x_stride: u32,
    out_stride: u32,
    has_weight: u32,
    has_mod: u32,
    mod_stride: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawRopeParams {
    m: u32,
    h: u32,
    d: u32,
    rot_dim: u32,
    in_stride: u32,
    out_stride: u32,
    qk_norm: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawGatedResidualParams {
    m: u32,
    d: u32,
    x_stride: u32,
    y_stride: u32,
    g_stride: u32,
    has_gate: u32,
    has_rtype: u32,
    alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawLayerNormParams {
    m: u32,
    d: u32,
    x_stride: u32,
    out_stride: u32,
    has_weight: u32,
    has_bias: u32,
    silu: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawVitQkvSplitRopeParams {
    m: u32,
    h: u32,
    d: u32,
    rot_dim: u32,
    qk_norm: u32,
    has_bias: u32,
    head_major: u32,
    eps: f32,
}

// ============================================================================
// Core Metal 3.1 Ops: RMSNorm, RoPE, SwiGLU, Precision Casts
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn rms_norm_f32(
    stream: &mut MetalCommandStream,
    x: &MetalBuffer,
    weight: Option<&MetalBuffer>,
    modulation: Option<(&MetalBuffer, &MetalBuffer, usize)>,
    out: &MetalBuffer,
    m: usize,
    d: usize,
    eps: f32,
) -> Result<(), MetalError> {
    let (has_mod, mod_buf, rtype_buf, mod_stride) = match modulation {
        Some((md, rt, ms)) => (1u32, md, rt, ms as u32),
        None => (0u32, x, x, 0u32),
    };
    let params = RawRmsNormParams {
        m: m as u32,
        d: d as u32,
        x_stride: d as u32,
        out_stride: d as u32,
        has_weight: u32::from(weight.is_some()),
        has_mod,
        mod_stride,
        eps,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: x,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: weight.unwrap_or(x),
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: mod_buf,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: rtype_buf,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: out,
            offset: 0,
            index: 4,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 5,
        },
    ];
    stream.dispatch_threadgroups("rms_norm_f32", false, &bindings, None, (m as u32, 1, 1), (256, 1, 1))
}

#[allow(clippy::too_many_arguments)]
pub fn rms_norm_bf16(
    stream: &mut MetalCommandStream,
    x: &MetalBuffer,
    weight_f32: Option<&MetalBuffer>,
    modulation: Option<(&MetalBuffer, &MetalBuffer, usize)>,
    out: &MetalBuffer,
    m: usize,
    d: usize,
    eps: f32,
) -> Result<(), MetalError> {
    let (has_mod, mod_buf, rtype_buf, mod_stride) = match modulation {
        Some((md, rt, ms)) => (1u32, md, rt, ms as u32),
        None => (0u32, x, x, 0u32),
    };
    let params = RawRmsNormParams {
        m: m as u32,
        d: d as u32,
        x_stride: d as u32,
        out_stride: d as u32,
        has_weight: u32::from(weight_f32.is_some()),
        has_mod,
        mod_stride,
        eps,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: x,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: weight_f32.unwrap_or(x),
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: mod_buf,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: rtype_buf,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: out,
            offset: 0,
            index: 4,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 5,
        },
    ];
    stream.dispatch_threadgroups("rms_norm_bf16", false, &bindings, None, (m as u32, 1, 1), (256, 1, 1))
}

#[allow(clippy::too_many_arguments)]
fn rms_norm_dispatch(
    stream: &mut MetalCommandStream,
    kernel_name: &str,
    x: &MetalBuffer,
    weight_f32: Option<&MetalBuffer>,
    modulation: Option<(&MetalBuffer, &MetalBuffer, usize)>,
    out: &MetalBuffer,
    m: usize,
    d: usize,
    eps: f32,
) -> Result<(), MetalError> {
    if m == 0 || d == 0 {
        return Ok(());
    }
    let (has_mod, mod_buf, rtype_buf, mod_stride) = match modulation {
        Some((md, rt, ms)) => (1u32, md, rt, ms as u32),
        None => (0u32, x, x, 0u32),
    };
    let params = RawRmsNormParams {
        m: m as u32,
        d: d as u32,
        x_stride: d as u32,
        out_stride: d as u32,
        has_weight: u32::from(weight_f32.is_some()),
        has_mod,
        mod_stride,
        eps,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: x,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: weight_f32.unwrap_or(x),
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: mod_buf,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: rtype_buf,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: out,
            offset: 0,
            index: 4,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 5,
        },
    ];
    stream.dispatch_threadgroups(kernel_name, false, &bindings, None, (m as u32, 1, 1), (256, 1, 1))
}

/// FP16 RMSNorm (+ optional F32 weight & AdaLN modulation) on GPU (`rumlx_base.metallib`).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_f16(
    stream: &mut MetalCommandStream,
    x: &MetalBuffer,
    weight_f32: Option<&MetalBuffer>,
    modulation: Option<(&MetalBuffer, &MetalBuffer, usize)>,
    out: &MetalBuffer,
    m: usize,
    d: usize,
    eps: f32,
) -> Result<(), MetalError> {
    rms_norm_dispatch(stream, "rms_norm_f16", x, weight_f32, modulation, out, m, d, eps)
}

/// Fused F32-input -> BF16-output RMSNorm (+ optional weight & modulation).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_f32_to_bf16(
    stream: &mut MetalCommandStream,
    x_f32: &MetalBuffer,
    weight_f32: Option<&MetalBuffer>,
    modulation: Option<(&MetalBuffer, &MetalBuffer, usize)>,
    out_bf16: &MetalBuffer,
    m: usize,
    d: usize,
    eps: f32,
) -> Result<(), MetalError> {
    rms_norm_dispatch(
        stream,
        "rms_norm_f32_to_bf16",
        x_f32,
        weight_f32,
        modulation,
        out_bf16,
        m,
        d,
        eps,
    )
}

/// Fused F32-input -> FP16-output RMSNorm (+ optional weight & modulation).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_f32_to_f16(
    stream: &mut MetalCommandStream,
    x_f32: &MetalBuffer,
    weight_f32: Option<&MetalBuffer>,
    modulation: Option<(&MetalBuffer, &MetalBuffer, usize)>,
    out_f16: &MetalBuffer,
    m: usize,
    d: usize,
    eps: f32,
) -> Result<(), MetalError> {
    rms_norm_dispatch(
        stream,
        "rms_norm_f32_to_f16",
        x_f32,
        weight_f32,
        modulation,
        out_f16,
        m,
        d,
        eps,
    )
}

#[allow(clippy::too_many_arguments)]
fn layernorm_silu_dispatch(
    stream: &mut MetalCommandStream,
    kernel_name: &str,
    x: &MetalBuffer,
    weight_f32: Option<&MetalBuffer>,
    bias_f32: Option<&MetalBuffer>,
    out: &MetalBuffer,
    m: usize,
    d: usize,
    silu: bool,
    eps: f32,
) -> Result<(), MetalError> {
    if m == 0 || d == 0 {
        return Ok(());
    }
    let params = RawLayerNormParams {
        m: m as u32,
        d: d as u32,
        x_stride: d as u32,
        out_stride: d as u32,
        has_weight: u32::from(weight_f32.is_some()),
        has_bias: u32::from(bias_f32.is_some()),
        silu: u32::from(silu),
        eps,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: x,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: weight_f32.unwrap_or(x),
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: bias_f32.unwrap_or(x),
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: out,
            offset: 0,
            index: 3,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 4,
        },
    ];
    stream.dispatch_threadgroups(kernel_name, false, &bindings, None, (m as u32, 1, 1), (256, 1, 1))
}

/// GPU LayerNorm (+ optional F32 affine weight/bias + optional SiLU) on F32 tensors (P0-7).
#[allow(clippy::too_many_arguments)]
pub fn layernorm_silu_f32(
    stream: &mut MetalCommandStream,
    x: &MetalBuffer,
    weight_f32: Option<&MetalBuffer>,
    bias_f32: Option<&MetalBuffer>,
    out: &MetalBuffer,
    m: usize,
    d: usize,
    silu: bool,
    eps: f32,
) -> Result<(), MetalError> {
    layernorm_silu_dispatch(stream, "layernorm_silu_f32", x, weight_f32, bias_f32, out, m, d, silu, eps)
}

/// GPU LayerNorm (+ optional F32 affine weight/bias + optional SiLU) on BF16 tensors (P0-7).
#[allow(clippy::too_many_arguments)]
pub fn layernorm_silu_bf16(
    stream: &mut MetalCommandStream,
    x: &MetalBuffer,
    weight_f32: Option<&MetalBuffer>,
    bias_f32: Option<&MetalBuffer>,
    out: &MetalBuffer,
    m: usize,
    d: usize,
    silu: bool,
    eps: f32,
) -> Result<(), MetalError> {
    layernorm_silu_dispatch(stream, "layernorm_silu_bf16", x, weight_f32, bias_f32, out, m, d, silu, eps)
}

/// GPU LayerNorm (+ optional F32 affine weight/bias + optional SiLU) on FP16 tensors (P0-7).
#[allow(clippy::too_many_arguments)]
pub fn layernorm_silu_f16(
    stream: &mut MetalCommandStream,
    x: &MetalBuffer,
    weight_f32: Option<&MetalBuffer>,
    bias_f32: Option<&MetalBuffer>,
    out: &MetalBuffer,
    m: usize,
    d: usize,
    silu: bool,
    eps: f32,
) -> Result<(), MetalError> {
    layernorm_silu_dispatch(stream, "layernorm_silu_f16", x, weight_f32, bias_f32, out, m, d, silu, eps)
}

/// VideoVAE ViT fused QKV split + optional F32 bias + optional Q/K per-head RMSNorm + RoPE (P0-7).
/// Input `qkv` is `[M, 3 * H * D]`; writes `q_out`, `k_out`, `v_out` in `[H, M, D]` (`head_major`)
/// or `[M, H, D]` layout without intermediate casts or host syncs.
#[allow(clippy::too_many_arguments)]
pub fn qkv_split_rope_vit(
    stream: &mut MetalCommandStream,
    qkv: &MetalBuffer,
    bias_f32: Option<&MetalBuffer>,
    q_norm_w: Option<&MetalBuffer>,
    k_norm_w: Option<&MetalBuffer>,
    cos_tab: &MetalBuffer,
    sin_tab: &MetalBuffer,
    q_out: &MetalBuffer,
    k_out: &MetalBuffer,
    v_out: &MetalBuffer,
    dtype: VsaAttentionDtype,
    m: usize,
    heads: usize,
    head_dim: usize,
    rot_dim: usize,
    eps: f32,
    head_major: bool,
) -> Result<(), MetalError> {
    if m == 0 || heads == 0 || head_dim == 0 {
        return Ok(());
    }
    let qk_norm = q_norm_w.is_some() && k_norm_w.is_some();
    let params = RawVitQkvSplitRopeParams {
        m: m as u32,
        h: heads as u32,
        d: head_dim as u32,
        rot_dim: rot_dim as u32,
        qk_norm: u32::from(qk_norm),
        has_bias: u32::from(bias_f32.is_some()),
        head_major: u32::from(head_major),
        eps,
    };
    let kernel_name = match dtype {
        VsaAttentionDtype::Bf16 => "qkv_split_rope_vit_bf16",
        VsaAttentionDtype::F16 => "qkv_split_rope_vit_f16",
        VsaAttentionDtype::F32 => "qkv_split_rope_vit_f32",
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: qkv,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: bias_f32.unwrap_or(qkv),
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: q_norm_w.unwrap_or(qkv),
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: k_norm_w.unwrap_or(qkv),
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: cos_tab,
            offset: 0,
            index: 4,
        },
        KernelBinding::Buffer {
            buffer: sin_tab,
            offset: 0,
            index: 5,
        },
        KernelBinding::Buffer {
            buffer: q_out,
            offset: 0,
            index: 6,
        },
        KernelBinding::Buffer {
            buffer: k_out,
            offset: 0,
            index: 7,
        },
        KernelBinding::Buffer {
            buffer: v_out,
            offset: 0,
            index: 8,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 9,
        },
    ];
    stream.dispatch_threadgroups(
        kernel_name,
        false,
        &bindings,
        None,
        (m as u32, (3 * heads) as u32, 1),
        (32, 1, 1),
    )
}

#[allow(clippy::too_many_arguments)]
fn rope_dispatch(
    stream: &mut MetalCommandStream,
    kernel_name: &str,
    input: &MetalBuffer,
    norm_w: Option<&MetalBuffer>,
    cos_tab: &MetalBuffer,
    sin_tab: &MetalBuffer,
    output: &MetalBuffer,
    m: usize,
    heads: usize,
    head_dim: usize,
    rot_dim: usize,
    eps: f32,
) -> Result<(), MetalError> {
    let params = RawRopeParams {
        m: m as u32,
        h: heads as u32,
        d: head_dim as u32,
        rot_dim: rot_dim as u32,
        in_stride: (heads * head_dim) as u32,
        out_stride: (heads * head_dim) as u32,
        qk_norm: u32::from(norm_w.is_some()),
        eps,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: input,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: norm_w.unwrap_or(input),
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: cos_tab,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: sin_tab,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: output,
            offset: 0,
            index: 4,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 5,
        },
    ];
    stream.dispatch_threadgroups(
        kernel_name,
        false,
        &bindings,
        None,
        (m as u32, heads as u32, 1),
        (32, 1, 1),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rope_f32(
    stream: &mut MetalCommandStream,
    input: &MetalBuffer,
    norm_w: Option<&MetalBuffer>,
    cos_tab: &MetalBuffer,
    sin_tab: &MetalBuffer,
    output: &MetalBuffer,
    m: usize,
    heads: usize,
    head_dim: usize,
    rot_dim: usize,
    eps: f32,
) -> Result<(), MetalError> {
    rope_dispatch(
        stream, "rope_f32", input, norm_w, cos_tab, sin_tab, output, m, heads, head_dim, rot_dim,
        eps,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rope_f16(
    stream: &mut MetalCommandStream,
    input: &MetalBuffer,
    norm_w: Option<&MetalBuffer>,
    cos_tab: &MetalBuffer,
    sin_tab: &MetalBuffer,
    output: &MetalBuffer,
    m: usize,
    heads: usize,
    head_dim: usize,
    rot_dim: usize,
    eps: f32,
) -> Result<(), MetalError> {
    rope_dispatch(
        stream, "rope_f16", input, norm_w, cos_tab, sin_tab, output, m, heads, head_dim, rot_dim,
        eps,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rope_bf16(
    stream: &mut MetalCommandStream,
    input: &MetalBuffer,
    norm_w: Option<&MetalBuffer>,
    cos_tab: &MetalBuffer,
    sin_tab: &MetalBuffer,
    output: &MetalBuffer,
    m: usize,
    heads: usize,
    head_dim: usize,
    rot_dim: usize,
    eps: f32,
) -> Result<(), MetalError> {
    rope_dispatch(
        stream, "rope_bf16", input, norm_w, cos_tab, sin_tab, output, m, heads, head_dim, rot_dim,
        eps,
    )
}

pub fn swiglu_f32(
    stream: &mut MetalCommandStream,
    input: &MetalBuffer,
    output: &MetalBuffer,
    rows: usize,
    cols: usize,
) -> Result<(), MetalError> {
    let p = RawElemParams {
        rows: rows as u32,
        cols: cols as u32,
        ..Default::default()
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: input,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: output,
            offset: 0,
            index: 1,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&p),
            index: 2,
        },
    ];
    stream.dispatch_threads(
        "swiglu_f32",
        false,
        &bindings,
        None,
        (cols as u32, rows as u32, 1),
        (16, 16, 1),
    )
}

pub fn swiglu_bf16(
    stream: &mut MetalCommandStream,
    input: &MetalBuffer,
    output: &MetalBuffer,
    rows: usize,
    cols: usize,
) -> Result<(), MetalError> {
    let p = RawElemParams {
        rows: rows as u32,
        cols: cols as u32,
        ..Default::default()
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: input,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: output,
            offset: 0,
            index: 1,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&p),
            index: 2,
        },
    ];
    stream.dispatch_threads(
        "swiglu_bf16",
        false,
        &bindings,
        None,
        (cols as u32, rows as u32, 1),
        (16, 16, 1),
    )
}

fn swiglu_packed_dispatch(
    stream: &mut MetalCommandStream,
    kernel_name: &str,
    input: &MetalBuffer,
    output: &MetalBuffer,
    rows: usize,
    cols: usize,
) -> Result<(), MetalError> {
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    let p = RawElemParams {
        rows: rows as u32,
        cols: cols as u32,
        ..Default::default()
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: input,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: output,
            offset: 0,
            index: 1,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&p),
            index: 2,
        },
    ];
    stream.dispatch_threads(
        kernel_name,
        false,
        &bindings,
        None,
        (cols as u32, rows as u32, 1),
        (16, 16, 1),
    )
}

/// GPU FP16 SwiGLU (`[rows, 2*cols] -> [rows, cols]`, eliminates CPU fallback in MPS path, P0-4).
pub fn swiglu_f16(
    stream: &mut MetalCommandStream,
    input: &MetalBuffer,
    output: &MetalBuffer,
    rows: usize,
    cols: usize,
) -> Result<(), MetalError> {
    swiglu_packed_dispatch(stream, "swiglu_f16", input, output, rows, cols)
}

/// Fused F32-input -> FP16-output SwiGLU (`[rows, 2*cols] -> [rows, cols]`).
pub fn swiglu_f32_to_f16(
    stream: &mut MetalCommandStream,
    input_f32: &MetalBuffer,
    output_f16: &MetalBuffer,
    rows: usize,
    cols: usize,
) -> Result<(), MetalError> {
    swiglu_packed_dispatch(stream, "swiglu_f32_to_f16", input_f32, output_f16, rows, cols)
}

/// Fused F32-input -> BF16-output SwiGLU (`[rows, 2*cols] -> [rows, cols]`).
pub fn swiglu_f32_to_bf16(
    stream: &mut MetalCommandStream,
    input_f32: &MetalBuffer,
    output_bf16: &MetalBuffer,
    rows: usize,
    cols: usize,
) -> Result<(), MetalError> {
    swiglu_packed_dispatch(stream, "swiglu_f32_to_bf16", input_f32, output_bf16, rows, cols)
}

fn swiglu_split_dispatch(
    stream: &mut MetalCommandStream,
    kernel_name: &str,
    gate: &MetalBuffer,
    up: &MetalBuffer,
    out: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    if count == 0 {
        return Ok(());
    }
    let p = RawElemParams {
        count: count as u32,
        ..Default::default()
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: gate,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: up,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: out,
            offset: 0,
            index: 2,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&p),
            index: 3,
        },
    ];
    stream.dispatch_threads(kernel_name, false, &bindings, None, (count as u32, 1, 1), (256, 1, 1))
}

/// Separate-buffer GPU SwiGLU `silu(gate_f32) * up_f32 -> out_bf16` (Qwen3-VL TextEncoder, P0-6).
pub fn swiglu_split_f32_to_bf16(
    stream: &mut MetalCommandStream,
    gate_f32: &MetalBuffer,
    up_f32: &MetalBuffer,
    out_bf16: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    swiglu_split_dispatch(stream, "swiglu_split_f32_to_bf16", gate_f32, up_f32, out_bf16, count)
}

/// Separate-buffer GPU SwiGLU `silu(gate_f32) * up_f32 -> out_f16` (Qwen3-VL TextEncoder, P0-6).
pub fn swiglu_split_f32_to_f16(
    stream: &mut MetalCommandStream,
    gate_f32: &MetalBuffer,
    up_f32: &MetalBuffer,
    out_f16: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    swiglu_split_dispatch(stream, "swiglu_split_f32_to_f16", gate_f32, up_f32, out_f16, count)
}

/// Separate-buffer GPU SwiGLU `silu(gate_bf16) * up_bf16 -> out_bf16`.
pub fn swiglu_split_bf16(
    stream: &mut MetalCommandStream,
    gate_bf16: &MetalBuffer,
    up_bf16: &MetalBuffer,
    out_bf16: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    swiglu_split_dispatch(stream, "swiglu_split_bf16", gate_bf16, up_bf16, out_bf16, count)
}

/// Separate-buffer GPU SwiGLU `silu(gate_f16) * up_f16 -> out_f16`.
pub fn swiglu_split_f16(
    stream: &mut MetalCommandStream,
    gate_f16: &MetalBuffer,
    up_f16: &MetalBuffer,
    out_f16: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    swiglu_split_dispatch(stream, "swiglu_split_f16", gate_f16, up_f16, out_f16, count)
}

/// GPU tanh-approx GELU on F32 tensors (VideoVAE ViT FFN, P0-7).
pub fn gelu_approx_f32(
    stream: &mut MetalCommandStream,
    src: &MetalBuffer,
    dst: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    dispatch_cast(stream, "gelu_approx_f32_kernel", src, dst, count)
}

/// GPU tanh-approx GELU on BF16 tensors (VideoVAE ViT FFN, P0-7).
pub fn gelu_approx_bf16(
    stream: &mut MetalCommandStream,
    src: &MetalBuffer,
    dst: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    dispatch_cast(stream, "gelu_approx_bf16_kernel", src, dst, count)
}

/// GPU tanh-approx GELU on FP16 tensors (VideoVAE ViT FFN, P0-7).
pub fn gelu_approx_f16(
    stream: &mut MetalCommandStream,
    src: &MetalBuffer,
    dst: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    dispatch_cast(stream, "gelu_approx_f16_kernel", src, dst, count)
}

#[allow(clippy::too_many_arguments)]
fn gated_residual_dispatch(
    stream: &mut MetalCommandStream,
    kernel_name: &str,
    x: &MetalBuffer,
    y: &MetalBuffer,
    gate_f32: Option<&MetalBuffer>,
    rtype: Option<&MetalBuffer>,
    gate_stride: usize,
    alpha: f32,
    m: usize,
    d: usize,
) -> Result<(), MetalError> {
    if m == 0 || d == 0 {
        return Ok(());
    }
    let params = RawGatedResidualParams {
        m: m as u32,
        d: d as u32,
        x_stride: d as u32,
        y_stride: d as u32,
        g_stride: gate_stride as u32,
        has_gate: u32::from(gate_f32.is_some()),
        has_rtype: u32::from(gate_f32.is_some() && rtype.is_some()),
        alpha,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: x,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: y,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: gate_f32.unwrap_or(x),
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: rtype.unwrap_or(x),
            offset: 0,
            index: 3,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 4,
        },
    ];
    stream.dispatch_threads(
        kernel_name,
        false,
        &bindings,
        None,
        (d as u32, m as u32, 1),
        (16, 16, 1),
    )
}

/// GPU in-place gated residual add on F32: `x[m, d] += (gate[rt, d] or alpha) * y[m, d]` (P0-4).
#[allow(clippy::too_many_arguments)]
pub fn gated_residual_f32(
    stream: &mut MetalCommandStream,
    x: &MetalBuffer,
    y: &MetalBuffer,
    gate_f32: Option<&MetalBuffer>,
    rtype: Option<&MetalBuffer>,
    gate_stride: usize,
    alpha: f32,
    m: usize,
    d: usize,
) -> Result<(), MetalError> {
    gated_residual_dispatch(
        stream,
        "gated_residual_f32",
        x,
        y,
        gate_f32,
        rtype,
        gate_stride,
        alpha,
        m,
        d,
    )
}

/// GPU in-place gated residual add on BF16: `x[m, d] += (gate[rt, d] or alpha) * y[m, d]` (P0-4).
#[allow(clippy::too_many_arguments)]
pub fn gated_residual_bf16(
    stream: &mut MetalCommandStream,
    x: &MetalBuffer,
    y: &MetalBuffer,
    gate_f32: Option<&MetalBuffer>,
    rtype: Option<&MetalBuffer>,
    gate_stride: usize,
    alpha: f32,
    m: usize,
    d: usize,
) -> Result<(), MetalError> {
    gated_residual_dispatch(
        stream,
        "gated_residual_bf16",
        x,
        y,
        gate_f32,
        rtype,
        gate_stride,
        alpha,
        m,
        d,
    )
}

/// GPU in-place gated residual add on FP16: `x[m, d] += (gate[rt, d] or alpha) * y[m, d]` (P0-4).
#[allow(clippy::too_many_arguments)]
pub fn gated_residual_f16(
    stream: &mut MetalCommandStream,
    x: &MetalBuffer,
    y: &MetalBuffer,
    gate_f32: Option<&MetalBuffer>,
    rtype: Option<&MetalBuffer>,
    gate_stride: usize,
    alpha: f32,
    m: usize,
    d: usize,
) -> Result<(), MetalError> {
    gated_residual_dispatch(
        stream,
        "gated_residual_f16",
        x,
        y,
        gate_f32,
        rtype,
        gate_stride,
        alpha,
        m,
        d,
    )
}

pub(crate) fn dispatch_cast(
    stream: &mut MetalCommandStream,
    kernel_name: &str,
    src: &MetalBuffer,
    dst: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    dispatch_cast_sliced(stream, kernel_name, BufferSlice::whole(src), 0, dst, count)
}

fn dispatch_cast_sliced(
    stream: &mut MetalCommandStream,
    kernel_name: &str,
    src: BufferSlice<'_>,
    src_elem_bytes: usize,
    dst: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    if count == 0 {
        return Ok(());
    }
    if src_elem_bytes > 0 {
        let src_bytes = count
            .checked_mul(src_elem_bytes)
            .ok_or_else(|| MetalError::InvalidShape(format!("{kernel_name} byte size overflow for {count} elements")))?;
        src.check_bounds(src_bytes, kernel_name)?;
    }
    let p = RawElemParams {
        count: count as u32,
        ..Default::default()
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: src.buf,
            offset: src.byte_offset,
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
    stream.dispatch_threads(kernel_name, false, &bindings, None, (count as u32, 1, 1), (256, 1, 1))
}

pub fn cast_bf16_to_f32(
    stream: &mut MetalCommandStream,
    src: &MetalBuffer,
    dst: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    dispatch_cast(stream, "cast_bf16_to_f32", src, dst, count)
}

pub fn cast_f32_to_bf16(
    stream: &mut MetalCommandStream,
    src: &MetalBuffer,
    dst: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    dispatch_cast(stream, "cast_f32_to_bf16", src, dst, count)
}

pub fn cast_f32_to_f16(
    stream: &mut MetalCommandStream,
    src: &MetalBuffer,
    dst: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    dispatch_cast(stream, "cast_f32_to_f16", src, dst, count)
}

pub fn cast_f16_to_f32(
    stream: &mut MetalCommandStream,
    src: &MetalBuffer,
    dst: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    dispatch_cast(stream, "cast_f16_to_f32", src, dst, count)
}

pub fn cast_f16_to_bf16(
    stream: &mut MetalCommandStream,
    src: &MetalBuffer,
    dst: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    dispatch_cast(stream, "cast_f16_to_bf16", src, dst, count)
}

pub fn cast_bf16_to_f16(
    stream: &mut MetalCommandStream,
    src: &MetalBuffer,
    dst: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    dispatch_cast(stream, "cast_bf16_to_f16", src, dst, count)
}


/// GPU-side cast from a byte-offset BF16 [`BufferSlice`] into an FP16 [`MetalBuffer`].
pub fn cast_bf16_to_f16_offset(
    stream: &mut MetalCommandStream,
    src: BufferSlice<'_>,
    dst: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    dispatch_cast_sliced(stream, "cast_bf16_to_f16", src, 2, dst, count)
}

/// GPU-side cast from a byte-offset F32 [`BufferSlice`] into an FP16 [`MetalBuffer`].
pub fn cast_f32_to_f16_offset(
    stream: &mut MetalCommandStream,
    src: BufferSlice<'_>,
    dst: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    dispatch_cast_sliced(stream, "cast_f32_to_f16", src, 4, dst, count)
}
