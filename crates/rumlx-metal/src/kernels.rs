use bytemuck::{Pod, Zeroable};
use half::{bf16, f16};

use crate::MetalError;
use crate::buffer::MetalBuffer;
use crate::device::{KernelBinding, MetalCommandStream, MetalContext, MpsGemmDtype};

/// Default non-zero seed for 256-block randomized Hadamard rotation.
pub const DEFAULT_HADAMARD_SEED: u32 = 0x517C_C1B7;

/// Hadamard rotation block width (256 channels, orthonormal scaling 1/16).
pub const HADAMARD_BLOCK_SIZE: usize = 256;

/// VSA tile capacity (64 tokens per tile).
pub const VSA_TILE: usize = 64;

/// VSA 3D video cube dimensions: `[latent_frames, patch_rows, patch_cols]`.
pub const VSA_CUBE: [usize; 3] = [4, 4, 4];

// ============================================================================
// POD parameter structs mirroring `kernels/params.h` verbatim
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawGemmParams {
    m: i32,
    n: i32,
    k: i32,
    a_stride: i32,
    w_stride: i32,
    c_stride: i32,
    groups: i32,
    g_stride: i32,
    has_bias: i32,
    has_residual: i32,
    has_gate: i32,
    has_lora: i32,
    lora_rank: i32,
    lora_t_stride: i32,
    lora_b_stride: i32,
    lora_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawHadamardQuantParams {
    m: u32,
    k: u32,
    in_stride: u32,
    out_stride: u32,
    seed: u32,
    mode: u32,
    mod_stride: u32,
    eps: f32,
}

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
struct RawVsaParams {
    tokens: u32,
    heads: u32,
    head_dim: u32,
    num_tiles: u32,
    prefix_tiles: u32,
    kept_video_tiles: u32,
    has_gate: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawFlashAttnParams {
    tokens: u32,
    heads: u32,
    head_dim: u32,
    scale: f32,
}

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

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawElemParams {
    count: u32,
    rows: u32,
    cols: u32,
    stride: u32,
    alpha: f32,
    beta: f32,
    pad0: u32,
    pad1: u32,
}

// ============================================================================
// Hadamard-256 Weight Rotation (load/conversion time) & Activation Quantization
// ============================================================================

/// Deterministic randomized ±1 sign for channel `c` and `seed`.
/// Bit-exact match with `hadamard_sign()` inside `kernels/ops_vae.metal`.
/// When `seed == 0`, returns `+1.0` (pure Sylvester Walsh-Hadamard).
#[inline]
pub fn hadamard_sign(channel: usize, seed: u32) -> f32 {
    if seed == 0 {
        return 1.0;
    }
    let mut h = ((channel as u32).wrapping_add(1)).wrapping_mul(0x2545_F491) ^ seed;
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    if (h & 1) != 0 { -1.0 } else { 1.0 }
}

/// In-place orthonormal 256-point Sylvester Walsh-Hadamard transform (`H_256 / 16`).
pub fn fwht_256_inplace(block: &mut [f32; 256]) {
    let mut stride = 1usize;
    while stride < 256 {
        let step = stride * 2;
        let mut base = 0usize;
        while base < 256 {
            for j in 0..stride {
                let a = block[base + j];
                let b = block[base + j + stride];
                block[base + j] = a + b;
                block[base + j + stride] = a - b;
            }
            base += step;
        }
        stride = step;
    }
    for v in block.iter_mut() {
        *v *= 0.0625;
    }
}

/// CPU-quantized INT8 weight matrix `[N, K]` rotated along input dimension `K`
/// by 256-block randomized Hadamard transform at load/conversion time.
#[derive(Debug, Clone)]
pub struct QuantizedWeightI8 {
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
    pub n: usize,
    pub k: usize,
    pub seed: u32,
}

impl QuantizedWeightI8 {
    /// Uploads quantized weights and per-row scales into shared `MetalBuffer`s.
    pub fn upload(&self, ctx: &MetalContext) -> Result<(MetalBuffer, MetalBuffer), MetalError> {
        let w_buf = ctx.buffer_from_slice(&self.data)?;
        let sw_buf = ctx.buffer_from_slice(&self.scales)?;
        Ok((w_buf, sw_buf))
    }
}

/// CPU-quantized packed INT4 weight matrix `[N, K/2]` rotated along input dimension `K`.
#[derive(Debug, Clone)]
pub struct QuantizedWeightI4 {
    /// Two signed 4-bit codes (-8..=7) per byte, even `k` in the low nibble.
    pub packed: Vec<u8>,
    /// Per-row scales (`[N]`) when `group_size == 0`, or group-major `[K / group_size, N]`.
    pub scales: Vec<f32>,
    pub n: usize,
    pub k: usize,
    pub group_size: usize,
    pub seed: u32,
}

impl QuantizedWeightI4 {
    pub fn upload(&self, ctx: &MetalContext) -> Result<(MetalBuffer, MetalBuffer), MetalError> {
        let w_buf = ctx.buffer_from_slice(&self.packed)?;
        let sw_buf = ctx.buffer_from_slice(&self.scales)?;
        Ok((w_buf, sw_buf))
    }
}

fn rotate_row_hadamard_256(src: &[f32], dst: &mut [f32], signs: &[f32]) {
    let k = src.len();
    debug_assert_eq!(k % HADAMARD_BLOCK_SIZE, 0);
    for blk in (0..k).step_by(HADAMARD_BLOCK_SIZE) {
        let mut buf = [0.0f32; HADAMARD_BLOCK_SIZE];
        for i in 0..HADAMARD_BLOCK_SIZE {
            buf[i] = src[blk + i] * signs[blk + i];
        }
        fwht_256_inplace(&mut buf);
        dst[blk..blk + HADAMARD_BLOCK_SIZE].copy_from_slice(&buf);
    }
}

/// Applies 256-block randomized Hadamard rotation along input dimension `K` to weight matrix
/// `W [N, K]` (row-major `f32`) and quantizes per output row to symmetric INT8.
///
/// Applied at weight load/conversion time so `x W^T = (x R)(W R)^T` without any rotation in the
/// GEMM epilogue.
pub fn hadamard_rotate_weights_i8(
    weights_f32: &[f32],
    n: usize,
    k: usize,
    seed: u32,
) -> Result<QuantizedWeightI8, MetalError> {
    if k == 0 || !k.is_multiple_of(HADAMARD_BLOCK_SIZE) {
        return Err(MetalError::InvalidShape(format!(
            "hadamard_rotate_weights_i8 requires K ({k}) to be a positive multiple of {HADAMARD_BLOCK_SIZE}"
        )));
    }
    if weights_f32.len() != n.saturating_mul(k) {
        return Err(MetalError::InvalidShape(format!(
            "weight slice len {} != N*K ({}*{})",
            weights_f32.len(),
            n,
            k
        )));
    }

    let signs: Vec<f32> = (0..k).map(|c| hadamard_sign(c, seed)).collect();
    let mut data = vec![0i8; n * k];
    let mut scales = vec![0.0f32; n];
    let mut row_rot = vec![0.0f32; k];

    for r in 0..n {
        let src = &weights_f32[r * k..(r + 1) * k];
        rotate_row_hadamard_256(src, &mut row_rot, &signs);
        let amax = row_rot.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        let scale = (amax / 127.0).max(1e-12);
        let inv = 1.0 / scale;
        scales[r] = scale;
        let dst = &mut data[r * k..(r + 1) * k];
        for (d, &v) in dst.iter_mut().zip(row_rot.iter()) {
            *d = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }

    Ok(QuantizedWeightI8 {
        data,
        scales,
        n,
        k,
        seed,
    })
}

/// Convenience variant converting BF16 weights (`[N, K]`) directly through 256-block randomized
/// Hadamard rotation and per-row symmetric INT8 quantization.
pub fn hadamard_rotate_weights_bf16_i8(
    weights_bf16: &[bf16],
    n: usize,
    k: usize,
    seed: u32,
) -> Result<QuantizedWeightI8, MetalError> {
    if k == 0 || !k.is_multiple_of(HADAMARD_BLOCK_SIZE) {
        return Err(MetalError::InvalidShape(format!(
            "hadamard_rotate_weights_bf16_i8 requires K ({k}) to be a positive multiple of {HADAMARD_BLOCK_SIZE}"
        )));
    }
    if weights_bf16.len() != n.saturating_mul(k) {
        return Err(MetalError::InvalidShape(format!(
            "weight slice len {} != N*K ({}*{})",
            weights_bf16.len(),
            n,
            k
        )));
    }

    let signs: Vec<f32> = (0..k).map(|c| hadamard_sign(c, seed)).collect();
    let mut data = vec![0i8; n * k];
    let mut scales = vec![0.0f32; n];
    let mut row_f32 = vec![0.0f32; k];
    let mut row_rot = vec![0.0f32; k];

    for r in 0..n {
        let src = &weights_bf16[r * k..(r + 1) * k];
        for (dst_f, &b) in row_f32.iter_mut().zip(src.iter()) {
            *dst_f = b.to_f32();
        }
        rotate_row_hadamard_256(&row_f32, &mut row_rot, &signs);
        let amax = row_rot.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        let scale = (amax / 127.0).max(1e-12);
        let inv = 1.0 / scale;
        scales[r] = scale;
        let dst = &mut data[r * k..(r + 1) * k];
        for (d, &v) in dst.iter_mut().zip(row_rot.iter()) {
            *d = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }

    Ok(QuantizedWeightI8 {
        data,
        scales,
        n,
        k,
        seed,
    })
}

/// Applies 256-block randomized Hadamard rotation along `K` and packs weights to signed INT4
/// (`-8..=7`, two nibbles per byte, even `k` in low nibble).
/// Set `group_size = 0` for per-row scales `[N]` or `group_size = 128` for group-major scales `[K/128, N]`.
pub fn hadamard_rotate_weights_i4(
    weights_f32: &[f32],
    n: usize,
    k: usize,
    group_size: usize,
    seed: u32,
) -> Result<QuantizedWeightI4, MetalError> {
    if k == 0 || !k.is_multiple_of(HADAMARD_BLOCK_SIZE) {
        return Err(MetalError::InvalidShape(format!(
            "hadamard_rotate_weights_i4 requires K ({k}) to be a positive multiple of {HADAMARD_BLOCK_SIZE}"
        )));
    }
    if group_size != 0 && (group_size != 128 || !k.is_multiple_of(group_size)) {
        return Err(MetalError::InvalidShape(format!(
            "unsupported INT4 group_size {group_size} (expected 0 or 128 dividing K={k})"
        )));
    }
    if weights_f32.len() != n.saturating_mul(k) {
        return Err(MetalError::InvalidShape(format!(
            "weight slice len {} != N*K ({}*{})",
            weights_f32.len(),
            n,
            k
        )));
    }

    let signs: Vec<f32> = (0..k).map(|c| hadamard_sign(c, seed)).collect();
    let mut packed = vec![0u8; n * (k / 2)];
    let num_groups = k.checked_div(group_size).unwrap_or(1);
    let mut scales = vec![0.0f32; num_groups * n];
    let mut row_rot = vec![0.0f32; k];
    let mut row_q = vec![0i8; k];

    for r in 0..n {
        let src = &weights_f32[r * k..(r + 1) * k];
        rotate_row_hadamard_256(src, &mut row_rot, &signs);
        if group_size == 0 {
            let amax = row_rot.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let scale = (amax / 7.0).max(1e-12);
            let inv = 1.0 / scale;
            scales[r] = scale;
            for (q, &v) in row_q.iter_mut().zip(row_rot.iter()) {
                *q = (v * inv).round().clamp(-8.0, 7.0) as i8;
            }
        } else {
            for g in 0..num_groups {
                let g0 = g * group_size;
                let slice = &row_rot[g0..g0 + group_size];
                let amax = slice.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let scale = (amax / 7.0).max(1e-12);
                let inv = 1.0 / scale;
                scales[g * n + r] = scale;
                for i in 0..group_size {
                    row_q[g0 + i] = (slice[i] * inv).round().clamp(-8.0, 7.0) as i8;
                }
            }
        }
        let dst = &mut packed[r * (k / 2)..(r + 1) * (k / 2)];
        for (pair_idx, byte) in dst.iter_mut().enumerate() {
            let lo = (row_q[pair_idx * 2] as u8) & 0x0F;
            let hi = (row_q[pair_idx * 2 + 1] as u8) & 0x0F;
            *byte = lo | (hi << 4);
        }
    }

    Ok(QuantizedWeightI4 {
        packed,
        scales,
        n,
        k,
        group_size,
        seed,
    })
}

/// Input activation precision for [`hadamard_rotate_quant_i8`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HadamardInputDtype {
    F32,
    Bf16,
    F16,
}

/// Optional fused producer transform executed immediately BEFORE Hadamard-256 rotation and
/// per-row INT8 quantization.
pub enum HadamardQuantMode<'a> {
    /// Plain `[M, K]` activation input.
    Plain,
    /// SwiGLU `[M, 2*K]` input (`[value | gate]`) -> `value * silu(gate)` -> Hadamard -> INT8.
    SwiGlu,
    /// Fused `RMSNorm(x, eps) * scale'[rtype] + shift[rtype]` -> Hadamard -> INT8.
    RmsNormMod {
        mod_table: &'a MetalBuffer,
        rtype: &'a MetalBuffer,
        mod_stride: usize,
        eps: f32,
    },
}

/// GPU producing kernel (`rumlx_base.metallib`): applies optional producer op, then 256-block
/// randomized Hadamard rotation along `K`, then dynamic per-row symmetric INT8 quantization.
///
/// Produces `out_i8: [M, K]` (`i8`) and `scales: [M]` (`f32`).
#[allow(clippy::too_many_arguments)]
pub fn hadamard_rotate_quant_i8(
    stream: &mut MetalCommandStream,
    input: &MetalBuffer,
    dtype: HadamardInputDtype,
    out_i8: &MetalBuffer,
    scales: &MetalBuffer,
    m: usize,
    k: usize,
    seed: u32,
    mode: HadamardQuantMode<'_>,
) -> Result<(), MetalError> {
    if k == 0 || !k.is_multiple_of(HADAMARD_BLOCK_SIZE) {
        return Err(MetalError::InvalidShape(format!(
            "hadamard_rotate_quant_i8 requires K ({k}) to be a positive multiple of {HADAMARD_BLOCK_SIZE}"
        )));
    }
    if m == 0 {
        return Ok(());
    }

    let (mode_id, in_stride, mod_buf, rtype_buf, mod_stride, eps) = match mode {
        HadamardQuantMode::Plain => (0u32, k as u32, input, input, 0u32, 0.0f32),
        HadamardQuantMode::SwiGlu => (1u32, (2 * k) as u32, input, input, 0u32, 0.0f32),
        HadamardQuantMode::RmsNormMod {
            mod_table,
            rtype,
            mod_stride,
            eps,
        } => (2u32, k as u32, mod_table, rtype, mod_stride as u32, eps),
    };

    let params = RawHadamardQuantParams {
        m: m as u32,
        k: k as u32,
        in_stride,
        out_stride: k as u32,
        seed,
        mode: mode_id,
        mod_stride,
        eps,
    };

    let kernel_name = match dtype {
        HadamardInputDtype::F32 => "hadamard_rotate_quant_i8_f32",
        HadamardInputDtype::Bf16 => "hadamard_rotate_quant_i8_bf16",
        HadamardInputDtype::F16 => "hadamard_rotate_quant_i8_f16",
    };

    let bindings = [
        KernelBinding::Buffer {
            buffer: input,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: mod_buf,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: rtype_buf,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: out_i8,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: scales,
            offset: 0,
            index: 4,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 5,
        },
    ];

    // 256 threads = 8 SIMD-groups per threadgroup, 1 threadgroup per row m.
    stream.dispatch_threadgroups(kernel_name, false, &bindings, None, (m as u32, 1, 1), (256, 1, 1))
}

// ============================================================================
// Metal 4 NAX GEMMs (`rumlx_nax.metallib`) & M1-M4 MPS GEMM fallback
// ============================================================================

/// Output dtype for Metal 4 NAX GEMM kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmOutputDtype {
    F32,
    F16,
    Bf16,
}

/// Optional GEMM epilogue operations: dequant scaling (always applied for quantized GEMMs),
/// bias add, LoRA low-rank accumulation, and gated residual add.
///
/// Never performs Hadamard rotation in the epilogue.
#[derive(Default)]
pub struct GemmEpilogue<'a> {
    pub bias: Option<&'a MetalBuffer>,
    pub residual_add: bool,
    pub gate: Option<(&'a MetalBuffer, &'a MetalBuffer, usize)>, // (rtype, gate_table, gate_stride)
    pub lora: Option<(&'a MetalBuffer, &'a MetalBuffer, usize, f32)>, // (lora_t [M,R], lora_b [N,R], rank, scale)
}

/// Dispatches M5/M6 Metal 4 NAX dynamic row-wise INT8 × INT8 GEMM (`rumlx_nax.metallib`):
/// `C[M, N] = (sa[m] * sw[n] * (A_i8[m] · W_i8[n])) + optional bias/LoRA/residual`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_w8a8_nax(
    stream: &mut MetalCommandStream,
    a_i8: &MetalBuffer,
    sa: &MetalBuffer,
    w_i8: &MetalBuffer,
    sw: &MetalBuffer,
    out: &MetalBuffer,
    out_dtype: GemmOutputDtype,
    m: usize,
    n: usize,
    k: usize,
    epilogue: &GemmEpilogue<'_>,
) -> Result<(), MetalError> {
    if !stream.context().has_metal4_nax() || !stream.context().has_nax_library() {
        return Err(MetalError::NaxUnsupported(
            stream.context().device_info().name.clone(),
        ));
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }

    let (has_gate, rtype_buf, gate_buf, g_stride) = match epilogue.gate {
        Some((rt, g, gs)) => (1i32, rt, g, gs as i32),
        None => (0i32, out, out, 0i32),
    };
    let (has_lora, lora_t_buf, lora_b_buf, lora_rank, lora_scale) = match epilogue.lora {
        Some((lt, lb, r, sc)) => (1i32, lt, lb, r as i32, sc),
        None => (0i32, out, out, 0i32, 1.0f32),
    };
    let (has_bias, bias_buf) = match epilogue.bias {
        Some(b) => (1i32, b),
        None => (0i32, out),
    };

    let params = RawGemmParams {
        m: m as i32,
        n: n as i32,
        k: k as i32,
        a_stride: k as i32,
        w_stride: k as i32,
        c_stride: n as i32,
        groups: 1,
        g_stride,
        has_bias,
        has_residual: i32::from(epilogue.residual_add || has_gate != 0),
        has_gate,
        has_lora,
        lora_rank,
        lora_t_stride: lora_rank,
        lora_b_stride: lora_rank,
        lora_scale,
    };

    let kernel_name = match out_dtype {
        GemmOutputDtype::F32 => "gemm_w8a8_nax_f32",
        GemmOutputDtype::F16 => "gemm_w8a8_nax_f16",
        GemmOutputDtype::Bf16 => "gemm_w8a8_nax_bf16",
    };

    let bindings = [
        KernelBinding::Buffer {
            buffer: a_i8,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: w_i8,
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
            buffer: out,
            offset: 0,
            index: 4,
        },
        KernelBinding::Buffer {
            buffer: bias_buf,
            offset: 0,
            index: 5,
        },
        KernelBinding::Buffer {
            buffer: rtype_buf,
            offset: 0,
            index: 6,
        },
        KernelBinding::Buffer {
            buffer: gate_buf,
            offset: 0,
            index: 7,
        },
        KernelBinding::Buffer {
            buffer: lora_t_buf,
            offset: 0,
            index: 8,
        },
        KernelBinding::Buffer {
            buffer: lora_b_buf,
            offset: 0,
            index: 9,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 10,
        },
    ];

    let grid_x = (n as u32).div_ceil(128);
    let grid_y = (m as u32).div_ceil(64);
    stream.dispatch_threadgroups(
        kernel_name,
        true,
        &bindings,
        None,
        (grid_x, grid_y, 1),
        (128, 1, 1), // 4 SIMD-groups (NAX_NSG = 4)
    )
}

/// Dispatches M5/M6 Metal 4 NAX W4A8 GEMM (`rumlx_nax.metallib`):
/// packed signed INT4 weights `[N, K/2]` multiplied against dynamic per-row INT8 activations `[M, K]`.
/// Set `group_size = 0` for per-row scales `[N]` or `group_size = 128` for group-major scales `[K/128, N]`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_w4a8_nax(
    stream: &mut MetalCommandStream,
    a_i8: &MetalBuffer,
    sa: &MetalBuffer,
    w_i4_packed: &MetalBuffer,
    sw: &MetalBuffer,
    out_f32: &MetalBuffer,
    m: usize,
    n: usize,
    k: usize,
    group_size: usize,
    epilogue: &GemmEpilogue<'_>,
) -> Result<(), MetalError> {
    if !stream.context().has_metal4_nax() || !stream.context().has_nax_library() {
        return Err(MetalError::NaxUnsupported(
            stream.context().device_info().name.clone(),
        ));
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    if group_size != 0 && (group_size != 128 || !k.is_multiple_of(128)) {
        return Err(MetalError::InvalidShape(format!(
            "gemm_w4a8_nax requires group_size 0 or 128 dividing K ({k})"
        )));
    }
    let groups = k.checked_div(group_size).unwrap_or(1);

    let (has_gate, rtype_buf, gate_buf, g_stride) = match epilogue.gate {
        Some((rt, g, gs)) => (1i32, rt, g, gs as i32),
        None => (0i32, out_f32, out_f32, 0i32),
    };
    let (has_lora, lora_t_buf, lora_b_buf, lora_rank, lora_scale) = match epilogue.lora {
        Some((lt, lb, r, sc)) => (1i32, lt, lb, r as i32, sc),
        None => (0i32, out_f32, out_f32, 0i32, 1.0f32),
    };
    let (has_bias, bias_buf) = match epilogue.bias {
        Some(b) => (1i32, b),
        None => (0i32, out_f32),
    };

    let params = RawGemmParams {
        m: m as i32,
        n: n as i32,
        k: k as i32,
        a_stride: k as i32,
        w_stride: k as i32,
        c_stride: n as i32,
        groups: groups as i32,
        g_stride,
        has_bias,
        has_residual: i32::from(epilogue.residual_add || has_gate != 0),
        has_gate,
        has_lora,
        lora_rank,
        lora_t_stride: lora_rank,
        lora_b_stride: lora_rank,
        lora_scale,
    };

    let bindings = [
        KernelBinding::Buffer {
            buffer: a_i8,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: w_i4_packed,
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
            buffer: out_f32,
            offset: 0,
            index: 4,
        },
        KernelBinding::Buffer {
            buffer: bias_buf,
            offset: 0,
            index: 5,
        },
        KernelBinding::Buffer {
            buffer: rtype_buf,
            offset: 0,
            index: 6,
        },
        KernelBinding::Buffer {
            buffer: gate_buf,
            offset: 0,
            index: 7,
        },
        KernelBinding::Buffer {
            buffer: lora_t_buf,
            offset: 0,
            index: 8,
        },
        KernelBinding::Buffer {
            buffer: lora_b_buf,
            offset: 0,
            index: 9,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 10,
        },
    ];

    let grid_x = (n as u32).div_ceil(128);
    let grid_y = (m as u32).div_ceil(64);
    stream.dispatch_threadgroups(
        "gemm_w4a8_nax_f32",
        true,
        &bindings,
        None,
        (grid_x, grid_y, 1),
        (128, 1, 1),
    )
}

/// Dispatches M5/M6 Metal 4 NAX BF16 GEMM (`rumlx_nax.metallib`) with configurable output dtype:
/// `C[M, N] = A_bf16 * W_bf16^T`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_bf16_nax_typed(
    stream: &mut MetalCommandStream,
    a_bf16: &MetalBuffer,
    w_bf16: &MetalBuffer,
    out: &MetalBuffer,
    out_dtype: GemmOutputDtype,
    m: usize,
    n: usize,
    k: usize,
    epilogue: &GemmEpilogue<'_>,
) -> Result<(), MetalError> {
    if !stream.context().has_metal4_nax() || !stream.context().has_nax_library() {
        return Err(MetalError::NaxUnsupported(
            stream.context().device_info().name.clone(),
        ));
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }

    let (has_gate, rtype_buf, gate_buf, g_stride) = match epilogue.gate {
        Some((rt, g, gs)) => (1i32, rt, g, gs as i32),
        None => (0i32, out, out, 0i32),
    };
    let (has_lora, lora_t_buf, lora_b_buf, lora_rank, lora_scale) = match epilogue.lora {
        Some((lt, lb, r, sc)) => (1i32, lt, lb, r as i32, sc),
        None => (0i32, out, out, 0i32, 1.0f32),
    };
    let (has_bias, bias_buf) = match epilogue.bias {
        Some(b) => (1i32, b),
        None => (0i32, out),
    };

    let params = RawGemmParams {
        m: m as i32,
        n: n as i32,
        k: k as i32,
        a_stride: k as i32,
        w_stride: k as i32,
        c_stride: n as i32,
        groups: 1,
        g_stride,
        has_bias,
        has_residual: i32::from(epilogue.residual_add || has_gate != 0),
        has_gate,
        has_lora,
        lora_rank,
        lora_t_stride: lora_rank,
        lora_b_stride: lora_rank,
        lora_scale,
    };

    let kernel_name = match out_dtype {
        GemmOutputDtype::F32 => "gemm_bf16_nax_f32",
        GemmOutputDtype::F16 => "gemm_bf16_nax_f16",
        GemmOutputDtype::Bf16 => "gemm_bf16_nax_bf16",
    };

    let bindings = [
        KernelBinding::Buffer {
            buffer: a_bf16,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: w_bf16,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: out,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: bias_buf,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: rtype_buf,
            offset: 0,
            index: 4,
        },
        KernelBinding::Buffer {
            buffer: gate_buf,
            offset: 0,
            index: 5,
        },
        KernelBinding::Buffer {
            buffer: lora_t_buf,
            offset: 0,
            index: 6,
        },
        KernelBinding::Buffer {
            buffer: lora_b_buf,
            offset: 0,
            index: 7,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 8,
        },
    ];

    let grid_x = (n as u32).div_ceil(128);
    let grid_y = (m as u32).div_ceil(64);
    stream.dispatch_threadgroups(
        kernel_name,
        true,
        &bindings,
        None,
        (grid_x, grid_y, 1),
        (128, 1, 1),
    )
}

/// Dispatches M5/M6 Metal 4 NAX BF16 GEMM (`rumlx_nax.metallib`): `C[M, N] = A_bf16 * W_bf16^T` (F32 output).
#[allow(clippy::too_many_arguments)]
pub fn gemm_bf16_nax(
    stream: &mut MetalCommandStream,
    a_bf16: &MetalBuffer,
    w_bf16: &MetalBuffer,
    out_f32: &MetalBuffer,
    m: usize,
    n: usize,
    k: usize,
    epilogue: &GemmEpilogue<'_>,
) -> Result<(), MetalError> {
    gemm_bf16_nax_typed(
        stream,
        a_bf16,
        w_bf16,
        out_f32,
        GemmOutputDtype::F32,
        m,
        n,
        k,
        epilogue,
    )
}

/// M1–M4 fallback (also runnable on M5/M6) FP16 GEMM via `MPSMatrixMultiplication`:
/// computes `C[M, N] = A[M, K] * W[N, K]^T` (+ optional FP16 bias via `rumlx_base.metallib`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_fp16_mps(
    stream: &mut MetalCommandStream,
    a_f16: &MetalBuffer,
    w_f16: &MetalBuffer,
    out_f16: &MetalBuffer,
    m: usize,
    n: usize,
    k: usize,
    bias_f16: Option<&MetalBuffer>,
) -> Result<(), MetalError> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let elem = std::mem::size_of::<f16>();
    if a_f16.capacity_bytes() < m * k * elem
        || w_f16.capacity_bytes() < n * k * elem
        || out_f16.capacity_bytes() < m * n * elem
    {
        return Err(MetalError::Buffer(format!(
            "gemm_fp16_mps buffer too small for [{m}, {k}] x [{n}, {k}]^T"
        )));
    }
    stream.encode_mps_gemm(
        a_f16,
        0,
        w_f16,
        0,
        out_f16,
        0,
        m as u32,
        n as u32,
        k as u32,
        k as u32,
        k as u32,
        n as u32,
        false,
        true,
        1.0,
        0.0,
        MpsGemmDtype::Float16,
    )?;

    if let Some(bias) = bias_f16 {
        let p = RawElemParams {
            count: (m * n) as u32,
            rows: m as u32,
            cols: n as u32,
            stride: n as u32,
            ..Default::default()
        };
        let bindings = [
            KernelBinding::Buffer {
                buffer: out_f16,
                offset: 0,
                index: 0,
            },
            KernelBinding::Buffer {
                buffer: bias,
                offset: 0,
                index: 1,
            },
            KernelBinding::Bytes {
                data: bytemuck::bytes_of(&p),
                index: 2,
            },
        ];
        stream.dispatch_threads(
            "add_bias_f16",
            false,
            &bindings,
            None,
            (n as u32, m as u32, 1),
            (16, 16, 1),
        )?;
    }
    Ok(())
}

/// FP32 GEMM via `MPSMatrixMultiplication`: `C[M, N] = A[M, K] * W[N, K]^T` (+ optional bias).
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32_mps(
    stream: &mut MetalCommandStream,
    a_f32: &MetalBuffer,
    w_f32: &MetalBuffer,
    out_f32: &MetalBuffer,
    m: usize,
    n: usize,
    k: usize,
    bias_f32: Option<&MetalBuffer>,
) -> Result<(), MetalError> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    stream.encode_mps_gemm(
        a_f32,
        0,
        w_f32,
        0,
        out_f32,
        0,
        m as u32,
        n as u32,
        k as u32,
        k as u32,
        k as u32,
        n as u32,
        false,
        true,
        1.0,
        0.0,
        MpsGemmDtype::Float32,
    )?;
    if let Some(bias) = bias_f32 {
        let p = RawElemParams {
            count: (m * n) as u32,
            rows: m as u32,
            cols: n as u32,
            stride: n as u32,
            ..Default::default()
        };
        let bindings = [
            KernelBinding::Buffer {
                buffer: out_f32,
                offset: 0,
                index: 0,
            },
            KernelBinding::Buffer {
                buffer: bias,
                offset: 0,
                index: 1,
            },
            KernelBinding::Bytes {
                data: bytemuck::bytes_of(&p),
                index: 2,
            },
        ];
        stream.dispatch_threads(
            "add_bias_f32",
            false,
            &bindings,
            None,
            (n as u32, m as u32, 1),
            (16, 16, 1),
        )?;
    }
    Ok(())
}

// ============================================================================
// Video Sparse Attention (VSA) — Full Pooled-QKV Coarse + Dynamic-K Fine + Gate
// ============================================================================

/// Precision of `Q, K, V, gate, output` tensors passed to VSA / FlashAttention kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VsaAttentionDtype {
    F32,
    F16,
    Bf16,
}

/// 64-token VSA tiling plan aligned with `3rd/mmh3/crates/mmh3-core/src/dit/vsa.rs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VsaTilePlan {
    pub tile_starts: Vec<u32>,
    pub tile_lengths: Vec<u32>,
    pub prefix_tiles: usize,
    pub video_start: usize,
    pub video_order: Vec<usize>,
}

impl VsaTilePlan {
    /// Builds a VSA tiling plan from explicit non-video prefix segment lengths and a 3D video
    /// patch grid `[latent_frames, patch_rows, patch_cols]` grouped into `4x4x4` cubes.
    pub fn for_grid(
        prefix_segment_lengths: &[usize],
        latent_frames: usize,
        patch_rows: usize,
        patch_cols: usize,
    ) -> Self {
        let mut tile_starts = Vec::new();
        let mut tile_lengths = Vec::new();
        let mut cursor = 0usize;

        for &seg_len in prefix_segment_lengths {
            let seg_end = cursor + seg_len;
            let mut pos = cursor;
            while pos < seg_end {
                let len = (seg_end - pos).min(VSA_TILE);
                tile_starts.push(pos as u32);
                tile_lengths.push(len as u32);
                pos += len;
            }
            cursor = seg_end;
        }
        let prefix_tiles = tile_starts.len();
        let video_start = cursor;

        let mut video_order = Vec::with_capacity(latent_frames * patch_rows * patch_cols);
        for ft in (0..latent_frames).step_by(VSA_CUBE[0]) {
            for rt in (0..patch_rows).step_by(VSA_CUBE[1]) {
                for ct in (0..patch_cols).step_by(VSA_CUBE[2]) {
                    let before = video_order.len();
                    for f in ft..(ft + VSA_CUBE[0]).min(latent_frames) {
                        for r in rt..(rt + VSA_CUBE[1]).min(patch_rows) {
                            for c in ct..(ct + VSA_CUBE[2]).min(patch_cols) {
                                video_order.push((f * patch_rows + r) * patch_cols + c);
                            }
                        }
                    }
                    let len = video_order.len() - before;
                    tile_starts.push(cursor as u32);
                    tile_lengths.push(len as u32);
                    cursor += len;
                }
            }
        }

        Self {
            tile_starts,
            tile_lengths,
            prefix_tiles,
            video_start,
            video_order,
        }
    }

    /// Builds a VSA tiling plan directly from contiguous tile lengths (`<= 64` each).
    pub fn from_tile_lengths(prefix_tiles: usize, tile_lengths: &[usize]) -> Result<Self, MetalError> {
        if prefix_tiles > tile_lengths.len() {
            return Err(MetalError::InvalidShape(format!(
                "prefix_tiles ({prefix_tiles}) exceeds total tiles ({})",
                tile_lengths.len()
            )));
        }
        let mut tile_starts = Vec::with_capacity(tile_lengths.len());
        let mut lens_u32 = Vec::with_capacity(tile_lengths.len());
        let mut cursor = 0usize;
        let mut video_start = 0usize;
        for (i, &len) in tile_lengths.iter().enumerate() {
            if len == 0 || len > VSA_TILE {
                return Err(MetalError::InvalidShape(format!(
                    "VSA tile {i} has length {len}, expected 1..={VSA_TILE}"
                )));
            }
            if i == prefix_tiles {
                video_start = cursor;
            }
            tile_starts.push(cursor as u32);
            lens_u32.push(len as u32);
            cursor += len;
        }
        if prefix_tiles == tile_lengths.len() {
            video_start = cursor;
        }
        let video_tokens = cursor - video_start;
        Ok(Self {
            tile_starts,
            tile_lengths: lens_u32,
            prefix_tiles,
            video_start,
            video_order: (0..video_tokens).collect(),
        })
    }

    pub fn num_tiles(&self) -> usize {
        self.tile_starts.len()
    }

    pub fn num_video_tiles(&self) -> usize {
        self.num_tiles() - self.prefix_tiles
    }

    pub fn total_tokens(&self) -> usize {
        self.tile_lengths.iter().map(|&l| l as usize).sum()
    }

    /// Dynamic video key tile count: `K = ceil((1.0 - sparsity) * num_video_tiles).clamp(1, num_video_tiles)`.
    pub fn kept_video_tiles(&self, sparsity: f64) -> usize {
        let tiles = self.num_video_tiles();
        if tiles == 0 {
            return 0;
        }
        (((1.0 - sparsity) * tiles as f64).ceil() as usize).clamp(1, tiles)
    }

    /// Reorders video rows `[num_video_tokens, width]` from raster order into 4x4x4 cube order.
    pub fn reorder_video<T: Copy>(&self, rows: &[T], width: usize) -> Vec<T> {
        assert_eq!(rows.len(), self.video_order.len() * width);
        self.video_order
            .iter()
            .flat_map(|&idx| rows[idx * width..(idx + 1) * width].iter().copied())
            .collect()
    }

    /// Restores video rows `[num_video_tokens, width]` from 4x4x4 cube order back to raster order.
    pub fn restore_video<T: Copy + Default>(&self, rows: &[T], width: usize) -> Vec<T> {
        assert_eq!(rows.len(), self.video_order.len() * width);
        let mut out = vec![T::default(); rows.len()];
        for (pos, &idx) in self.video_order.iter().enumerate() {
            out[idx * width..(idx + 1) * width]
                .copy_from_slice(&rows[pos * width..(pos + 1) * width]);
        }
        out
    }
}

/// Reusable GPU scratch buffers for [`vsa_attention_forward`].
pub struct VsaScratch {
    pub tile_starts: MetalBuffer,
    pub tile_lengths: MetalBuffer,
    pub pooled_qkv: MetalBuffer,
    pub coarse_out: MetalBuffer,
    pub selected_tiles: MetalBuffer,
    pub num_tiles: usize,
    pub heads: usize,
    pub head_dim: usize,
}

impl VsaScratch {
    pub fn new(
        ctx: &MetalContext,
        plan: &VsaTilePlan,
        heads: usize,
        head_dim: usize,
    ) -> Result<Self, MetalError> {
        let num_tiles = plan.num_tiles();
        let tile_starts = ctx.buffer_from_slice(&plan.tile_starts)?;
        let tile_lengths = ctx.buffer_from_slice(&plan.tile_lengths)?;
        let pooled_elems = 3 * num_tiles * heads * head_dim;
        let coarse_elems = num_tiles * heads * head_dim;
        let select_elems = heads * num_tiles * (num_tiles + 1);

        let pooled_qkv = ctx.alloc_private(pooled_elems * std::mem::size_of::<f32>())?;
        let coarse_out = ctx.alloc_private(coarse_elems * std::mem::size_of::<f32>())?;
        let selected_tiles = ctx.alloc_private(select_elems * std::mem::size_of::<u32>())?;

        Ok(Self {
            tile_starts,
            tile_lengths,
            pooled_qkv,
            coarse_out,
            selected_tiles,
            num_tiles,
            heads,
            head_dim,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn vsa_attention_impl(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    gate: Option<&MetalBuffer>,
    output: &MetalBuffer,
    plan: &VsaTilePlan,
    heads: usize,
    head_dim: usize,
    scale: f32,
    sparsity: f64,
    dtype: VsaAttentionDtype,
    scratch: Option<&VsaScratch>,
) -> Result<(), MetalError> {
    let tokens = plan.total_tokens();
    let num_tiles = plan.num_tiles();
    if tokens == 0 || num_tiles == 0 || heads == 0 || head_dim == 0 {
        return Err(MetalError::InvalidShape(
            "VSA dimensions must be positive".to_string(),
        ));
    }
    if head_dim > 256 {
        return Err(MetalError::InvalidShape(format!(
            "VSA head_dim {head_dim} exceeds maximum supported 256"
        )));
    }
    if num_tiles > 4096 {
        return Err(MetalError::InvalidShape(format!(
            "VSA num_tiles {num_tiles} exceeds threadgroup score cache limit 4096"
        )));
    }

    let owned_scratch;
    let sc = match scratch {
        Some(existing)
            if existing.num_tiles == num_tiles
                && existing.heads == heads
                && existing.head_dim == head_dim =>
        {
            existing
        }
        _ => {
            owned_scratch = VsaScratch::new(stream.context(), plan, heads, head_dim)?;
            &owned_scratch
        }
    };

    let kept = plan.kept_video_tiles(sparsity);
    let params = RawVsaParams {
        tokens: tokens as u32,
        heads: heads as u32,
        head_dim: head_dim as u32,
        num_tiles: num_tiles as u32,
        prefix_tiles: plan.prefix_tiles as u32,
        kept_video_tiles: kept as u32,
        has_gate: u32::from(gate.is_some()),
        scale,
    };

    let (pool_kernel, fine_kernel, bq, threads_per_tg): (&str, &str, u32, u32) = match (dtype, head_dim) {
        (VsaAttentionDtype::F32, 1..=64) => ("vsa_pool_qkv_f32", "vsa_fine_fuse_f32_d64", 64, 256),
        (VsaAttentionDtype::F32, 65..=128) => ("vsa_pool_qkv_f32", "vsa_fine_fuse_f32_d128", 64, 256),
        (VsaAttentionDtype::F32, _) => ("vsa_pool_qkv_f32", "vsa_fine_fuse_f32_d256", 32, 128),
        (VsaAttentionDtype::F16, 1..=64) => ("vsa_pool_qkv_f16", "vsa_fine_fuse_f16_d64", 64, 256),
        (VsaAttentionDtype::F16, 65..=128) => ("vsa_pool_qkv_f16", "vsa_fine_fuse_f16_d128", 64, 256),
        (VsaAttentionDtype::F16, _) => ("vsa_pool_qkv_f16", "vsa_fine_fuse_f16_d256", 32, 128),
        (VsaAttentionDtype::Bf16, 1..=64) => ("vsa_pool_qkv_bf16", "vsa_fine_fuse_bf16_d64", 64, 256),
        (VsaAttentionDtype::Bf16, 65..=128) => ("vsa_pool_qkv_bf16", "vsa_fine_fuse_bf16_d128", 64, 256),
        (VsaAttentionDtype::Bf16, _) => ("vsa_pool_qkv_bf16", "vsa_fine_fuse_bf16_d256", 32, 128),
    };

    // Stage 1: Simultaneously mean-pool Q, K, V over each tile.
    let pool_bindings = [
        KernelBinding::Buffer {
            buffer: query,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: key,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: value,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: &sc.tile_starts,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: &sc.tile_lengths,
            offset: 0,
            index: 4,
        },
        KernelBinding::Buffer {
            buffer: &sc.pooled_qkv,
            offset: 0,
            index: 5,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 6,
        },
    ];
    let tpg_x = (head_dim as u32).min(128);
    stream.dispatch_threads(
        pool_kernel,
        false,
        &pool_bindings,
        None,
        (head_dim as u32, heads as u32, num_tiles as u32),
        (tpg_x, 1, 1),
    )?;

    // Stage 2: Coarse block scores + dynamic-K top-k selection + softmax(S_coarse) * V_pool.
    let coarse_bindings = [
        KernelBinding::Buffer {
            buffer: &sc.pooled_qkv,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: &sc.tile_lengths,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: &sc.coarse_out,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: &sc.selected_tiles,
            offset: 0,
            index: 3,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 4,
        },
    ];
    let tg_scores_bytes = num_tiles * std::mem::size_of::<f32>();
    stream.dispatch_threadgroups(
        "vsa_coarse_select",
        false,
        &coarse_bindings,
        Some((tg_scores_bytes, 0)),
        (heads as u32, num_tiles as u32, 1),
        (128, 1, 1),
    )?;

    // Stage 3: Token-level fine sparse attention + fused `gate * broadcast(coarse_out)`.
    let gate_buf = gate.unwrap_or(output);
    let fine_bindings = [
        KernelBinding::Buffer {
            buffer: query,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: key,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: value,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: gate_buf,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: &sc.coarse_out,
            offset: 0,
            index: 4,
        },
        KernelBinding::Buffer {
            buffer: &sc.tile_starts,
            offset: 0,
            index: 5,
        },
        KernelBinding::Buffer {
            buffer: &sc.tile_lengths,
            offset: 0,
            index: 6,
        },
        KernelBinding::Buffer {
            buffer: &sc.selected_tiles,
            offset: 0,
            index: 7,
        },
        KernelBinding::Buffer {
            buffer: output,
            offset: 0,
            index: 8,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 9,
        },
    ];
    let max_tile_len = plan.tile_lengths.iter().copied().max().unwrap_or(1);
    let q_groups = max_tile_len.div_ceil(bq);
    stream.dispatch_threadgroups(
        fine_kernel,
        false,
        &fine_bindings,
        None,
        (q_groups, num_tiles as u32, heads as u32),
        (threads_per_tg, 1, 1),
    )
}

/// Full exact VSA attention forward pass on F32 tensors (`[tokens, heads, head_dim]`):
/// - Simultaneously mean-pools `Q, K, V` over each tile (<= 64 tokens).
/// - Computes `S_coarse = Q_pool K_pool^T * scale` and dynamic `K = ceil((1 - sparsity) * num_video_tiles)`,
///   preserving full prefix attention.
/// - Computes `fine_attn + gate * broadcast(softmax(S_coarse) * V_pool)`.
#[allow(clippy::too_many_arguments)]
pub fn vsa_attention_forward(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    gate: Option<&MetalBuffer>,
    output: &MetalBuffer,
    plan: &VsaTilePlan,
    heads: usize,
    head_dim: usize,
    scale: f32,
    sparsity: f64,
    scratch: Option<&VsaScratch>,
) -> Result<(), MetalError> {
    vsa_attention_impl(
        stream,
        query,
        key,
        value,
        gate,
        output,
        plan,
        heads,
        head_dim,
        scale,
        sparsity,
        VsaAttentionDtype::F32,
        scratch,
    )
}

/// FP16 variant of [`vsa_attention_forward`] using tiled `simdgroup_matrix` MMA + FP32 accumulation.
#[allow(clippy::too_many_arguments)]
pub fn vsa_attention_forward_f16(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    gate: Option<&MetalBuffer>,
    output: &MetalBuffer,
    plan: &VsaTilePlan,
    heads: usize,
    head_dim: usize,
    scale: f32,
    sparsity: f64,
    scratch: Option<&VsaScratch>,
) -> Result<(), MetalError> {
    vsa_attention_impl(
        stream,
        query,
        key,
        value,
        gate,
        output,
        plan,
        heads,
        head_dim,
        scale,
        sparsity,
        VsaAttentionDtype::F16,
        scratch,
    )
}

/// BF16 variant of [`vsa_attention_forward`] for production FastH3 DiT execution.
#[allow(clippy::too_many_arguments)]
pub fn vsa_attention_forward_bf16(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    gate: Option<&MetalBuffer>,
    output: &MetalBuffer,
    plan: &VsaTilePlan,
    heads: usize,
    head_dim: usize,
    scale: f32,
    sparsity: f64,
    scratch: Option<&VsaScratch>,
) -> Result<(), MetalError> {
    vsa_attention_impl(
        stream,
        query,
        key,
        value,
        gate,
        output,
        plan,
        heads,
        head_dim,
        scale,
        sparsity,
        VsaAttentionDtype::Bf16,
        scratch,
    )
}

#[allow(clippy::too_many_arguments)]
fn flash_attention_dense_impl(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
    dtype: VsaAttentionDtype,
) -> Result<(), MetalError> {
    if tokens == 0 || heads == 0 || head_dim == 0 {
        return Err(MetalError::InvalidShape(
            "FlashAttention dimensions must be positive".to_string(),
        ));
    }
    if head_dim > 256 {
        return Err(MetalError::InvalidShape(format!(
            "FlashAttention head_dim {head_dim} exceeds maximum supported 256"
        )));
    }
    let (kernel_name, bq, threads_per_tg): (&str, u32, u32) = match (dtype, head_dim) {
        (VsaAttentionDtype::F32, 1..=64) => ("flash_attn_dense_f32_d64", 64, 256),
        (VsaAttentionDtype::F32, 65..=128) => ("flash_attn_dense_f32_d128", 64, 256),
        (VsaAttentionDtype::F32, _) => ("flash_attn_dense_f32_d256", 32, 128),
        (VsaAttentionDtype::F16, 1..=64) => ("flash_attn_dense_f16_d64", 64, 256),
        (VsaAttentionDtype::F16, 65..=128) => ("flash_attn_dense_f16_d128", 64, 256),
        (VsaAttentionDtype::F16, _) => ("flash_attn_dense_f16_d256", 32, 128),
        (VsaAttentionDtype::Bf16, 1..=64) => ("flash_attn_dense_bf16_d64", 64, 256),
        (VsaAttentionDtype::Bf16, 65..=128) => ("flash_attn_dense_bf16_d128", 64, 256),
        (VsaAttentionDtype::Bf16, _) => ("flash_attn_dense_bf16_d256", 32, 128),
    };
    let params = RawFlashAttnParams {
        tokens: tokens as u32,
        heads: heads as u32,
        head_dim: head_dim as u32,
        scale,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: query,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: key,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: value,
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
    let q_groups = (tokens as u32).div_ceil(bq);
    stream.dispatch_threadgroups(
        kernel_name,
        false,
        &bindings,
        None,
        (q_groups, heads as u32, 1),
        (threads_per_tg, 1, 1),
    )
}

/// Independent tiled `simdgroup_matrix` Dense FlashAttention on FP16 tensors (`[tokens, heads, head_dim]`).
/// Completely bypasses VSA tile pooling and coarse selection (ideal for VideoVAE & Token Refiner).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_dense_f16(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<(), MetalError> {
    flash_attention_dense_impl(
        stream,
        query,
        key,
        value,
        output,
        tokens,
        heads,
        head_dim,
        scale,
        VsaAttentionDtype::F16,
    )
}

/// Independent tiled `simdgroup_matrix` Dense FlashAttention on BF16 tensors (`[tokens, heads, head_dim]`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_dense_bf16(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<(), MetalError> {
    flash_attention_dense_impl(
        stream,
        query,
        key,
        value,
        output,
        tokens,
        heads,
        head_dim,
        scale,
        VsaAttentionDtype::Bf16,
    )
}

/// Independent tiled `simdgroup_matrix` Dense FlashAttention on F32 tensors (`[tokens, heads, head_dim]`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_dense_f32(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<(), MetalError> {
    flash_attention_dense_impl(
        stream,
        query,
        key,
        value,
        output,
        tokens,
        heads,
        head_dim,
        scale,
        VsaAttentionDtype::F32,
    )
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

fn dispatch_cast(
    stream: &mut MetalCommandStream,
    kernel_name: &str,
    src: &MetalBuffer,
    dst: &MetalBuffer,
    count: usize,
) -> Result<(), MetalError> {
    let p = RawElemParams {
        count: count as u32,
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
