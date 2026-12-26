use bytemuck::{Pod, Zeroable};

use super::gemm::GemmOutputDtype;
use super::quant::HadamardInputDtype;
use super::{HADAMARD_BLOCK_SIZE, RawElemParams};
use crate::MetalError;
use crate::buffer::MetalBuffer;
use crate::device::{KernelBinding, MetalCommandStream};

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawQkvRopeFusedParams {
    m: i32,
    k: i32,
    heads: i32,
    head_dim: i32,
    rot_dim: i32,
    has_bias: i32,
    has_qk_norm: i32,
    head_major: i32,
    has_gate_out: i32,
    gate_dim: i32,
    eps: f32,
    pad0: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawFc1SwigluParams {
    m: i32,
    n_half: i32,
    k: i32,
    a_stride: i32,
    w_stride: i32,
    c_stride: i32,
    has_bias: i32,
    interleaved: i32,
    hadamard_seed: u32,
    apply_hadamard: i32,
    pad0: i32,
    pad1: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawGateResAdalnQuantParams {
    m: u32,
    k: u32,
    x_stride: u32,
    out_stride: u32,
    gate_stride: u32,
    mod_stride: u32,
    seed: u32,
    flags: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

// ============================================================================
// DiT Cross-Op Fused Kernels (P0-1 / P0-9)
//   (a) `qkv_int8_split_qknorm_rope`
//   (b) `fc1_swiglu_int8` & `fc1_swiglu_hadamard_q8_nax`
//   (c) `gate_residual_adaln_hadamard_q8`
// ============================================================================

/// Fused DiT QKV(+optional `gate_compress`) INT8 NAX projection + Split + Q/K per-head RMSNorm
/// + 3D RoPE (`rumlx_nax.metallib`).
///
/// Single pass over `act_i8 [M, K]` with concatenated rotated INT8 weight
/// `w_qkv_i8 [3*H*D (+ gate_dim), K]`. When `head_major == true`, writes `[H, M, D]` directly
/// so VSA / FlashAttention runs with zero transpose!
#[allow(clippy::too_many_arguments)]
pub fn qkv_int8_split_qknorm_rope(
    stream: &mut MetalCommandStream,
    act_i8: &MetalBuffer,
    sa: &MetalBuffer,
    w_qkv_i8: &MetalBuffer,
    sw: &MetalBuffer,
    bias: Option<&MetalBuffer>,
    q_norm_w: Option<&MetalBuffer>,
    k_norm_w: Option<&MetalBuffer>,
    cos_tab: &MetalBuffer,
    sin_tab: &MetalBuffer,
    q_out: &MetalBuffer,
    k_out: &MetalBuffer,
    v_out: &MetalBuffer,
    gate_out: Option<(&MetalBuffer, usize)>,
    out_dtype: GemmOutputDtype,
    m: usize,
    k: usize,
    heads: usize,
    head_dim: usize,
    rot_dim: usize,
    eps: f32,
    head_major: bool,
) -> Result<(), MetalError> {
    if !stream.context().has_metal4_nax() || !stream.context().has_nax_library() {
        return Err(MetalError::NaxUnsupported(
            stream.context().device_info().name.clone(),
        ));
    }
    if m == 0 || k == 0 || heads == 0 {
        return Ok(());
    }
    if head_dim != 64 && head_dim != 128 {
        return Err(MetalError::InvalidShape(format!(
            "qkv_int8_split_qknorm_rope supports head_dim 64 or 128, got {head_dim}"
        )));
    }
    if rot_dim > head_dim || !rot_dim.is_multiple_of(2) {
        return Err(MetalError::InvalidShape(format!(
            "qkv_int8_split_qknorm_rope invalid rot_dim {rot_dim} for head_dim {head_dim}"
        )));
    }
    let has_qk_norm = q_norm_w.is_some() && k_norm_w.is_some();
    let (has_gate_out, gate_buf, gate_dim) = match gate_out {
        Some((gb, gd)) => (1i32, gb, gd),
        None => (0i32, v_out, 0usize),
    };

    let params = RawQkvRopeFusedParams {
        m: m as i32,
        k: k as i32,
        heads: heads as i32,
        head_dim: head_dim as i32,
        rot_dim: rot_dim as i32,
        has_bias: i32::from(bias.is_some()),
        has_qk_norm: i32::from(has_qk_norm),
        head_major: i32::from(head_major),
        has_gate_out,
        gate_dim: gate_dim as i32,
        eps,
        pad0: 0,
    };

    let (kernel_name, tm): (&str, u32) = match (out_dtype, head_dim) {
        (GemmOutputDtype::Bf16, 64) => ("qkv_int8_split_qknorm_rope_bf16_d64", 64),
        (GemmOutputDtype::Bf16, 128) => ("qkv_int8_split_qknorm_rope_bf16_d128", 32),
        (GemmOutputDtype::F16, 64) => ("qkv_int8_split_qknorm_rope_f16_d64", 64),
        (GemmOutputDtype::F16, 128) => ("qkv_int8_split_qknorm_rope_f16_d128", 32),
        (GemmOutputDtype::F32, 64) => ("qkv_int8_split_qknorm_rope_f32_d64", 64),
        (GemmOutputDtype::F32, 128) => ("qkv_int8_split_qknorm_rope_f32_d128", 32),
        _ => unreachable!(),
    };

    let bindings = [
        KernelBinding::Buffer {
            buffer: act_i8,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: w_qkv_i8,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: sw,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: sa,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: bias.unwrap_or(sw),
            offset: 0,
            index: 4,
        },
        KernelBinding::Buffer {
            buffer: q_norm_w.unwrap_or(sw),
            offset: 0,
            index: 5,
        },
        KernelBinding::Buffer {
            buffer: k_norm_w.unwrap_or(sw),
            offset: 0,
            index: 6,
        },
        KernelBinding::Buffer {
            buffer: cos_tab,
            offset: 0,
            index: 7,
        },
        KernelBinding::Buffer {
            buffer: sin_tab,
            offset: 0,
            index: 8,
        },
        KernelBinding::Buffer {
            buffer: q_out,
            offset: 0,
            index: 9,
        },
        KernelBinding::Buffer {
            buffer: k_out,
            offset: 0,
            index: 10,
        },
        KernelBinding::Buffer {
            buffer: v_out,
            offset: 0,
            index: 11,
        },
        KernelBinding::Buffer {
            buffer: gate_buf,
            offset: 0,
            index: 12,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 13,
        },
    ];

    let num_col_tiles = 3 * heads + if has_gate_out != 0 { gate_dim.div_ceil(head_dim) } else { 0 };
    stream.dispatch_threadgroups(
        kernel_name,
        true,
        &bindings,
        None,
        (num_col_tiles as u32, (m as u32).div_ceil(tm), 1),
        (128, 1, 1),
    )
}

/// Fused DiT FC1 INT8 NAX projection + register-resident SwiGLU (`rumlx_nax.metallib`).
///
/// Weight `w_fc1_i8` is `[2 * N_half, K]` stacked `[up(N_half) | gate(N_half)]`.
/// Computes `out[m, n] = up[m, n] * silu(gate[m, n])` directly into `[M, N_half]` without ever
/// materializing `[M, 2 * N_half]` (`[S, 28672]`) to global memory!
#[allow(clippy::too_many_arguments)]
pub fn fc1_swiglu_int8(
    stream: &mut MetalCommandStream,
    act_i8: &MetalBuffer,
    sa: &MetalBuffer,
    w_fc1_i8: &MetalBuffer,
    sw: &MetalBuffer,
    bias: Option<&MetalBuffer>,
    out: &MetalBuffer,
    out_dtype: GemmOutputDtype,
    m: usize,
    n_half: usize,
    k: usize,
) -> Result<(), MetalError> {
    if !stream.context().has_metal4_nax() || !stream.context().has_nax_library() {
        return Err(MetalError::NaxUnsupported(
            stream.context().device_info().name.clone(),
        ));
    }
    if m == 0 || n_half == 0 || k == 0 {
        return Ok(());
    }
    let params = RawFc1SwigluParams {
        m: m as i32,
        n_half: n_half as i32,
        k: k as i32,
        a_stride: k as i32,
        w_stride: k as i32,
        c_stride: n_half as i32,
        has_bias: i32::from(bias.is_some()),
        interleaved: 0,
        hadamard_seed: 0,
        apply_hadamard: 0,
        pad0: 0,
        pad1: 0,
    };
    let kernel_name = match out_dtype {
        GemmOutputDtype::Bf16 => "fc1_swiglu_int8_bf16",
        GemmOutputDtype::F16 => "fc1_swiglu_int8_f16",
        GemmOutputDtype::F32 => "fc1_swiglu_int8_f32",
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: act_i8,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: w_fc1_i8,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: sw,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: sa,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: bias.unwrap_or(sw),
            offset: 0,
            index: 4,
        },
        KernelBinding::Buffer {
            buffer: out,
            offset: 0,
            index: 5,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 6,
        },
    ];
    stream.dispatch_threadgroups(
        kernel_name,
        true,
        &bindings,
        None,
        ((n_half as u32).div_ceil(128), (m as u32).div_ceil(128), 1),
        (256, 1, 1),
    )
}

/// Fused DiT FC1 INT8 NAX projection + register-resident SwiGLU + optional 256-pt Radix-4
/// Sylvester WHT + direct per-row INT8 quantization (`out_i8 [M, N_half]`, `out_scales [M]`).
///
/// Eliminates both `[M, 2*N_half]` materialization AND a standalone Hadamard pass before FC2.
/// Caller supplies scratch buffers `rot_bf16_scratch` (`>= M * N_half * 2` bytes) and
/// `row_amax_u32_scratch` (`>= M * 4` bytes, automatically zeroed on GPU with zero host sync).
#[allow(clippy::too_many_arguments)]
pub fn fc1_swiglu_hadamard_q8_nax(
    stream: &mut MetalCommandStream,
    act_i8: &MetalBuffer,
    sa: &MetalBuffer,
    w_fc1_i8: &MetalBuffer,
    sw: &MetalBuffer,
    bias: Option<&MetalBuffer>,
    rot_bf16_scratch: &MetalBuffer,
    row_amax_u32_scratch: &MetalBuffer,
    out_i8: &MetalBuffer,
    out_scales: &MetalBuffer,
    m: usize,
    n_half: usize,
    k: usize,
    hadamard_seed: u32,
    apply_hadamard: bool,
) -> Result<(), MetalError> {
    if !stream.context().has_metal4_nax() || !stream.context().has_nax_library() {
        return Err(MetalError::NaxUnsupported(
            stream.context().device_info().name.clone(),
        ));
    }
    if m == 0 || n_half == 0 || k == 0 {
        return Ok(());
    }
    if !n_half.is_multiple_of(HADAMARD_BLOCK_SIZE) {
        return Err(MetalError::InvalidShape(format!(
            "fc1_swiglu_hadamard_q8_nax requires N_half ({n_half}) to be a multiple of {HADAMARD_BLOCK_SIZE}"
        )));
    }
    // Step 1: GPU-zero `row_amax_u32_scratch` (0 host sync).
    let zero_params = RawElemParams {
        count: m as u32,
        ..Default::default()
    };
    let zero_bindings = [
        KernelBinding::Buffer {
            buffer: row_amax_u32_scratch,
            offset: 0,
            index: 0,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&zero_params),
            index: 1,
        },
    ];
    stream.dispatch_threads(
        "zero_u32_buffer",
        false,
        &zero_bindings,
        None,
        (m as u32, 1, 1),
        (256, 1, 1),
    )?;

    // Step 2: FC1 + SwiGLU + 256-pt Radix-4 WHT + atomic row amax (`TM=16, TN=256, 4 SG`).
    let fc1_params = RawFc1SwigluParams {
        m: m as i32,
        n_half: n_half as i32,
        k: k as i32,
        a_stride: k as i32,
        w_stride: k as i32,
        c_stride: n_half as i32,
        has_bias: i32::from(bias.is_some()),
        interleaved: 0,
        hadamard_seed,
        apply_hadamard: i32::from(apply_hadamard),
        pad0: 0,
        pad1: 0,
    };
    let stage1_bindings = [
        KernelBinding::Buffer {
            buffer: act_i8,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: w_fc1_i8,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: sw,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: sa,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: bias.unwrap_or(sw),
            offset: 0,
            index: 4,
        },
        KernelBinding::Buffer {
            buffer: rot_bf16_scratch,
            offset: 0,
            index: 5,
        },
        KernelBinding::Buffer {
            buffer: row_amax_u32_scratch,
            offset: 0,
            index: 6,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&fc1_params),
            index: 7,
        },
    ];
    stream.dispatch_threadgroups(
        "fc1_swiglu_hadamard_stage1_nax",
        true,
        &stage1_bindings,
        None,
        ((n_half as u32).div_ceil(256), (m as u32).div_ceil(32), 1),
        (128, 1, 1),
    )?;

    // Step 3: Streaming vectorized `rot_bf16 -> out_i8 + out_scales`.
    let q_params = RawElemParams {
        rows: m as u32,
        cols: n_half as u32,
        stride: n_half as u32,
        ..Default::default()
    };
    let q_bindings = [
        KernelBinding::Buffer {
            buffer: rot_bf16_scratch,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: row_amax_u32_scratch,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: out_i8,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: out_scales,
            offset: 0,
            index: 3,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&q_params),
            index: 4,
        },
    ];
    stream.dispatch_threads(
        "quantize_rotated_bf16_to_i8",
        true,
        &q_bindings,
        None,
        ((n_half as u32).div_ceil(4), m as u32, 1),
        (16, 16, 1),
    )
}

/// Optional inputs & outputs for [`gate_residual_adaln_hadamard_q8`].
#[derive(Default)]
pub struct GateResAdalnConfig<'a> {
    /// Sublayer delta (`h = residual + gate[rtype] * delta`). If `None`, uses `residual` directly.
    pub delta: Option<&'a MetalBuffer>,
    /// Gate table `[num_rtypes, gate_stride]` (`f32`) + `gate_stride`.
    pub gate: Option<(&'a MetalBuffer, usize)>,
    /// Destination buffer for updated residual `h` (may alias `residual` for in-place update).
    pub out_residual: Option<&'a MetalBuffer>,
    /// Optional RMSNorm weight `[K]` (`f32`).
    pub norm_w: Option<&'a MetalBuffer>,
    /// Optional AdaLN modulation table `[num_rtypes, mod_stride]` (`f32`, `[scale | shift]`) + `mod_stride`.
    pub mod_table: Option<(&'a MetalBuffer, usize)>,
    /// Row-type index buffer `[M]` (`u8`), required when `gate` or `mod_table` is `Some`.
    pub rtype: Option<&'a MetalBuffer>,
    /// Optional pre-computed ±1 signs buffer `[K]` (`f32`); if `None`, uses `hadamard_sign(c, seed)`.
    pub signs_buf: Option<&'a MetalBuffer>,
    /// Optional F32 output buffer `[M, K]` receiving modulated activation before WHT (for LoRA `X @ A`).
    pub out_normed: Option<&'a MetalBuffer>,
    /// When `true`, AdaLN uses `(1.0 + mod[c]) * y + mod[K + c]`; when `false`, uses `mod[c]` directly.
    pub mod_add_one: bool,
    /// Hadamard hash seed (used when `signs_buf` is `None`; `0` = all `+1.0`).
    pub seed: u32,
    /// RMSNorm epsilon (e.g. `1e-6`).
    pub eps: f32,
}

/// Fused DiT sublayer boundary kernel (`rumlx_base.metallib`, P0-9):
/// combines `h = residual + gate[rtype] * delta` -> next-sublayer RMSNorm + AdaLN modulation
/// -> optional `out_normed` export (for LoRA) -> Radix-4 Sylvester 256-pt WHT -> per-row INT8
/// quantization in a single GPU dispatch (eliminating 2–3 global round-trips per DiT sublayer!).
#[allow(clippy::too_many_arguments)]
pub fn gate_residual_adaln_hadamard_q8(
    stream: &mut MetalCommandStream,
    dtype: HadamardInputDtype,
    residual: &MetalBuffer,
    out_i8: &MetalBuffer,
    out_scales: &MetalBuffer,
    m: usize,
    k: usize,
    cfg: &GateResAdalnConfig<'_>,
) -> Result<(), MetalError> {
    if k == 0 || !k.is_multiple_of(HADAMARD_BLOCK_SIZE) {
        return Err(MetalError::InvalidShape(format!(
            "gate_residual_adaln_hadamard_q8 requires K ({k}) to be a positive multiple of {HADAMARD_BLOCK_SIZE}"
        )));
    }
    if m == 0 {
        return Ok(());
    }
    if (cfg.gate.is_some() || cfg.mod_table.is_some()) && cfg.rtype.is_none() {
        return Err(MetalError::InvalidShape(
            "gate_residual_adaln_hadamard_q8 requires rtype when gate or mod_table is provided"
                .to_string(),
        ));
    }
    let mut flags = 0u32;
    if cfg.delta.is_some() {
        flags |= 1;
    }
    let (gate_buf, gate_stride) = match cfg.gate {
        Some((gb, gs)) => {
            flags |= 2;
            (gb, gs as u32)
        }
        None => (residual, 0u32),
    };
    let out_res_buf = match cfg.out_residual {
        Some(buf) => {
            flags |= 4;
            buf
        }
        None => residual,
    };
    let norm_w_buf = match cfg.norm_w {
        Some(buf) => {
            flags |= 8;
            buf
        }
        None => residual,
    };
    let (mod_buf, mod_stride) = match cfg.mod_table {
        Some((mb, ms)) => {
            flags |= 16;
            (mb, ms as u32)
        }
        None => (residual, 0u32),
    };
    let out_norm_buf = match cfg.out_normed {
        Some(buf) => {
            flags |= 32;
            buf
        }
        None => out_scales,
    };
    let signs_buf = match cfg.signs_buf {
        Some(buf) => {
            flags |= 64;
            buf
        }
        None => residual,
    };
    if cfg.mod_add_one {
        flags |= 128;
    }

    let params = RawGateResAdalnQuantParams {
        m: m as u32,
        k: k as u32,
        x_stride: k as u32,
        out_stride: k as u32,
        gate_stride,
        mod_stride,
        seed: cfg.seed,
        flags,
        eps: cfg.eps,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };

    let kernel_name = match dtype {
        HadamardInputDtype::F32 => "gate_residual_adaln_hadamard_q8_f32",
        HadamardInputDtype::Bf16 => "gate_residual_adaln_hadamard_q8_bf16",
        HadamardInputDtype::F16 => "gate_residual_adaln_hadamard_q8_f16",
    };

    let bindings = [
        KernelBinding::Buffer {
            buffer: residual,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: cfg.delta.unwrap_or(residual),
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: gate_buf,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: norm_w_buf,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: mod_buf,
            offset: 0,
            index: 4,
        },
        KernelBinding::Buffer {
            buffer: cfg.rtype.unwrap_or(residual),
            offset: 0,
            index: 5,
        },
        KernelBinding::Buffer {
            buffer: signs_buf,
            offset: 0,
            index: 6,
        },
        KernelBinding::Buffer {
            buffer: out_res_buf,
            offset: 0,
            index: 7,
        },
        KernelBinding::Buffer {
            buffer: out_norm_buf,
            offset: 0,
            index: 8,
        },
        KernelBinding::Buffer {
            buffer: out_i8,
            offset: 0,
            index: 9,
        },
        KernelBinding::Buffer {
            buffer: out_scales,
            offset: 0,
            index: 10,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 11,
        },
    ];

    stream.dispatch_threadgroups(kernel_name, false, &bindings, None, (m as u32, 1, 1), (256, 1, 1))
}

