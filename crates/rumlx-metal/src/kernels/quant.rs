use bytemuck::{Pod, Zeroable};
use half::bf16;

use super::HADAMARD_BLOCK_SIZE;
use crate::MetalError;
use crate::buffer::MetalBuffer;
use crate::device::{KernelBinding, MetalCommandStream, MetalContext};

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
struct RawWeightQuantParams {
    n: u32,
    k: u32,
    in_stride: u32,
    out_stride: u32,
    seed: u32,
    group_size: u32,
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

/// GPU offline weight quantization (`rumlx_base.metallib`): applies 256-block randomized
/// Hadamard rotation along input dimension `K` and per-row symmetric INT8 quantization on GPU,
/// replacing multi-second single-core CPU quantization at cold start (P0-8).
///
/// - `weights`: `[N, K]` row-major (`F32` / `Bf16` / `F16`)
/// - `out_i8`: `[N, K]` (`i8`), `out_scales`: `[N]` (`f32`)
#[allow(clippy::too_many_arguments)]
pub fn hadamard_quantize_weights_i8_gpu(
    stream: &mut MetalCommandStream,
    weights: &MetalBuffer,
    src_dtype: HadamardInputDtype,
    out_i8: &MetalBuffer,
    out_scales: &MetalBuffer,
    n: usize,
    k: usize,
    seed: u32,
) -> Result<(), MetalError> {
    if k == 0 || !k.is_multiple_of(HADAMARD_BLOCK_SIZE) {
        return Err(MetalError::InvalidShape(format!(
            "hadamard_quantize_weights_i8_gpu requires K ({k}) to be a positive multiple of {HADAMARD_BLOCK_SIZE}"
        )));
    }
    if n == 0 {
        return Ok(());
    }
    let params = RawWeightQuantParams {
        n: n as u32,
        k: k as u32,
        in_stride: k as u32,
        out_stride: k as u32,
        seed,
        group_size: 0,
        pad0: 0,
        pad1: 0,
    };
    let kernel_name = match src_dtype {
        HadamardInputDtype::F32 => "hadamard_quantize_weights_i8_f32",
        HadamardInputDtype::Bf16 => "hadamard_quantize_weights_i8_bf16",
        HadamardInputDtype::F16 => "hadamard_quantize_weights_i8_f16",
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: weights,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: out_i8,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: out_scales,
            offset: 0,
            index: 2,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 3,
        },
    ];
    stream.dispatch_threadgroups(kernel_name, false, &bindings, None, (n as u32, 1, 1), (256, 1, 1))
}

/// GPU offline weight quantization (`rumlx_base.metallib`): applies 256-block randomized
/// Hadamard rotation along `K` and packs weights to signed INT4 (`-8..=7`, two nibbles/byte,
/// even `k` in low nibble) for mixed INT8-Attn + INT4-MLP (`gemm_w4a8_nax`, P1-1).
///
/// Set `group_size = 0` for per-row scales `[N]` or `group_size = 128` for group-major `[K/128, N]`.
#[allow(clippy::too_many_arguments)]
pub fn quantize_weights_i4_gpu(
    stream: &mut MetalCommandStream,
    weights: &MetalBuffer,
    src_dtype: HadamardInputDtype,
    out_packed: &MetalBuffer,
    out_scales: &MetalBuffer,
    n: usize,
    k: usize,
    group_size: usize,
    seed: u32,
) -> Result<(), MetalError> {
    if k == 0 || !k.is_multiple_of(HADAMARD_BLOCK_SIZE) {
        return Err(MetalError::InvalidShape(format!(
            "quantize_weights_i4_gpu requires K ({k}) to be a positive multiple of {HADAMARD_BLOCK_SIZE}"
        )));
    }
    if group_size != 0 && (group_size != 128 || !k.is_multiple_of(128)) {
        return Err(MetalError::InvalidShape(format!(
            "quantize_weights_i4_gpu requires group_size 0 or 128 dividing K ({k})"
        )));
    }
    if n == 0 {
        return Ok(());
    }
    let params = RawWeightQuantParams {
        n: n as u32,
        k: k as u32,
        in_stride: k as u32,
        out_stride: k as u32,
        seed,
        group_size: group_size as u32,
        pad0: 0,
        pad1: 0,
    };
    let kernel_name = match src_dtype {
        HadamardInputDtype::F32 => "hadamard_quantize_weights_i4_f32",
        HadamardInputDtype::Bf16 => "hadamard_quantize_weights_i4_bf16",
        HadamardInputDtype::F16 => "hadamard_quantize_weights_i4_f16",
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: weights,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: out_packed,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: out_scales,
            offset: 0,
            index: 2,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 3,
        },
    ];
    stream.dispatch_threadgroups(kernel_name, false, &bindings, None, (n as u32, 1, 1), (256, 1, 1))
}

