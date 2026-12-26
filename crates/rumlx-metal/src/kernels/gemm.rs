use bytemuck::{Pod, Zeroable};
use half::f16;

use super::{BufferSlice, RawElemParams};
use crate::MetalError;
use crate::buffer::MetalBuffer;
use crate::device::{FragmentLayout, KernelBinding, MetalCommandStream, MpsGemmDtype};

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
struct RawSplitKGemmParams {
    m: i32,
    n: i32,
    k: i32,
    a_stride: i32,
    w_stride: i32,
    k_splits: i32,
    k_per_split: i32,
    pad0: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawSplitKReduceParams {
    m: i32,
    n: i32,
    k_splits: i32,
    c_stride: i32,
    g_stride: i32,
    has_bias: i32,
    has_residual: i32,
    has_gate: i32,
    apply_scales: i32,
    pad0: i32,
    pad1: i32,
    pad2: i32,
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

/// Explicit tile schedule selector for W8A8 Metal 4 NAX GEMMs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum W8A8NaxTile {
    /// Automatic shape- and epilogue-adaptive tile selection.
    Auto,
    /// Explicit register-fragment `rumlx_nax::mma` 128×128 (8 SG, `K=256 unroll_count(4)`).
    Reg128x128,
    /// Narrow-M cooperative-tensor 32×256 (4 SG).
    Tile32x256,
    /// Legacy-compatible 64×128 (4 SG).
    Tile64x128,
    /// Wide-N 64×256 (8 SG).
    Tile64x256,
    /// Balanced 128×128 (8 SG).
    Tile128x128,
    /// Maximum compute-density 128×256 (16 SG).
    Tile128x256,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpecializedEpi {
    Plain,
    Bias,
    Gate,
    Gen,
}

fn classify_epilogue(epilogue: &GemmEpilogue<'_>) -> SpecializedEpi {
    if epilogue.lora.is_some() {
        SpecializedEpi::Gen
    } else if epilogue.gate.is_some() && epilogue.bias.is_none() {
        SpecializedEpi::Gate
    } else if epilogue.residual_add || epilogue.gate.is_some() {
        SpecializedEpi::Gen
    } else if epilogue.bias.is_some() {
        SpecializedEpi::Bias
    } else {
        SpecializedEpi::Plain
    }
}

fn select_w8a8_tile(
    requested: W8A8NaxTile,
    m: usize,
    n: usize,
    _k: usize,
    epilogue: &GemmEpilogue<'_>,
    _layout: FragmentLayout,
) -> W8A8NaxTile {
    if requested != W8A8NaxTile::Auto {
        return requested;
    }
    // Route LoRA through `Reg128x128` (`rumlx_nax::mma` FP32 LoRA) for guaranteed exact
    // register-fragment alignment across arbitrary ranks (8, 12, 16, 32, 64).
    if epilogue.lora.is_some() {
        return W8A8NaxTile::Reg128x128;
    }
    // Empirically tuned on Apple M5 Max (`--test-threads=1` isolated benchmarks):
    //   - `Tile128x128` (8 SG + Morton 4x4 + local_scales + specialized epilogue) peaks at
    //     103.2 TOPS on `[2048, 5376, 5376]` (1.66x over legacy `64x128` at 62.1 TOPS!).
    //   - `Tile64x256` (8 SG) reaches 95.8 TOPS for medium-M wide-N projections.
    //   - `Tile32x256` (4 SG) maximizes N-parallelism on narrow-M batches (`M <= 48`).
    if m <= 48 && n >= 256 {
        return W8A8NaxTile::Tile32x256;
    }
    if m <= 96 && n >= 256 {
        return W8A8NaxTile::Tile64x256;
    }
    if m > 96 && n >= 128 {
        return W8A8NaxTile::Tile128x128;
    }
    W8A8NaxTile::Tile64x128
}

/// Dispatches Metal 4 NAX dynamic row-wise INT8 × INT8 GEMM (`rumlx_nax.metallib`) with an
/// explicit [`W8A8NaxTile`] schedule, compile-time specialized epilogue, Morton 4×4 tile walk,
/// threadgroup `local_scales` cache, and hardware NAX LoRA epilogue.
#[allow(clippy::too_many_arguments)]
pub fn gemm_w8a8_nax_with_tile(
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
    tile: W8A8NaxTile,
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

    let layout = stream.context().fragment_layout();
    let chosen_tile = select_w8a8_tile(tile, m, n, k, epilogue, layout);
    let epi = classify_epilogue(epilogue);

    let (kernel_name, tm, tn, tpg): (&str, u32, u32, u32) = match chosen_tile {
        W8A8NaxTile::Reg128x128 => {
            let name = match (out_dtype, epi) {
                (GemmOutputDtype::F32, SpecializedEpi::Plain) => "gemm_w8a8_nax_reg128x128_plain_f32",
                (GemmOutputDtype::F32, SpecializedEpi::Bias) => "gemm_w8a8_nax_reg128x128_bias_f32",
                (GemmOutputDtype::F32, SpecializedEpi::Gate) => "gemm_w8a8_nax_reg128x128_gate_f32",
                (GemmOutputDtype::F32, SpecializedEpi::Gen) => "gemm_w8a8_nax_reg128x128_gen_f32",
                (GemmOutputDtype::Bf16, SpecializedEpi::Plain) => "gemm_w8a8_nax_reg128x128_plain_bf16",
                (GemmOutputDtype::Bf16, SpecializedEpi::Bias) => "gemm_w8a8_nax_reg128x128_bias_bf16",
                (GemmOutputDtype::Bf16, SpecializedEpi::Gate) => "gemm_w8a8_nax_reg128x128_gate_bf16",
                (GemmOutputDtype::Bf16, SpecializedEpi::Gen) => "gemm_w8a8_nax_reg128x128_gen_bf16",
                (GemmOutputDtype::F16, SpecializedEpi::Plain) => "gemm_w8a8_nax_reg128x128_plain_f16",
                (GemmOutputDtype::F16, SpecializedEpi::Bias) => "gemm_w8a8_nax_reg128x128_bias_f16",
                (GemmOutputDtype::F16, SpecializedEpi::Gate) => "gemm_w8a8_nax_reg128x128_gate_f16",
                (GemmOutputDtype::F16, SpecializedEpi::Gen) => "gemm_w8a8_nax_reg128x128_gen_f16",
            };
            (name, 128, 128, 256)
        }
        W8A8NaxTile::Tile32x256 => {
            let name = match (out_dtype, epi) {
                (GemmOutputDtype::F32, SpecializedEpi::Plain) => "gemm_w8a8_nax_t32x256_plain_f32",
                (GemmOutputDtype::F32, SpecializedEpi::Bias) => "gemm_w8a8_nax_t32x256_bias_f32",
                (GemmOutputDtype::F32, SpecializedEpi::Gate) => "gemm_w8a8_nax_t32x256_gate_f32",
                (GemmOutputDtype::F32, SpecializedEpi::Gen) => "gemm_w8a8_nax_t32x256_gen_f32",
                (GemmOutputDtype::Bf16, SpecializedEpi::Plain) => "gemm_w8a8_nax_t32x256_plain_bf16",
                (GemmOutputDtype::Bf16, SpecializedEpi::Bias) => "gemm_w8a8_nax_t32x256_bias_bf16",
                (GemmOutputDtype::Bf16, SpecializedEpi::Gate) => "gemm_w8a8_nax_t32x256_gate_bf16",
                (GemmOutputDtype::Bf16, SpecializedEpi::Gen) => "gemm_w8a8_nax_t32x256_gen_bf16",
                (GemmOutputDtype::F16, SpecializedEpi::Plain) => "gemm_w8a8_nax_t32x256_plain_f16",
                (GemmOutputDtype::F16, _) => "gemm_w8a8_nax_t32x256_gen_f16",
            };
            (name, 32, 256, 128)
        }
        W8A8NaxTile::Tile64x256 => {
            let name = match (out_dtype, epi) {
                (GemmOutputDtype::F32, SpecializedEpi::Plain) => "gemm_w8a8_nax_t64x256_plain_f32",
                (GemmOutputDtype::F32, SpecializedEpi::Bias) => "gemm_w8a8_nax_t64x256_bias_f32",
                (GemmOutputDtype::F32, SpecializedEpi::Gate) => "gemm_w8a8_nax_t64x256_gate_f32",
                (GemmOutputDtype::F32, SpecializedEpi::Gen) => "gemm_w8a8_nax_t64x256_gen_f32",
                (GemmOutputDtype::Bf16, SpecializedEpi::Plain) => "gemm_w8a8_nax_t64x256_plain_bf16",
                (GemmOutputDtype::Bf16, SpecializedEpi::Bias) => "gemm_w8a8_nax_t64x256_bias_bf16",
                (GemmOutputDtype::Bf16, SpecializedEpi::Gate) => "gemm_w8a8_nax_t64x256_gate_bf16",
                (GemmOutputDtype::Bf16, SpecializedEpi::Gen) => "gemm_w8a8_nax_t64x256_gen_bf16",
                (GemmOutputDtype::F16, SpecializedEpi::Plain) => "gemm_w8a8_nax_t64x256_plain_f16",
                (GemmOutputDtype::F16, _) => "gemm_w8a8_nax_t64x256_gen_f16",
            };
            (name, 64, 256, 256)
        }
        W8A8NaxTile::Tile128x128 => {
            let name = match (out_dtype, epi) {
                (GemmOutputDtype::F32, SpecializedEpi::Plain) => "gemm_w8a8_nax_t128x128_plain_f32",
                (GemmOutputDtype::F32, SpecializedEpi::Bias) => "gemm_w8a8_nax_t128x128_bias_f32",
                (GemmOutputDtype::F32, SpecializedEpi::Gate) => "gemm_w8a8_nax_t128x128_gate_f32",
                (GemmOutputDtype::F32, SpecializedEpi::Gen) => "gemm_w8a8_nax_t128x128_gen_f32",
                (GemmOutputDtype::Bf16, SpecializedEpi::Plain) => "gemm_w8a8_nax_t128x128_plain_bf16",
                (GemmOutputDtype::Bf16, SpecializedEpi::Bias) => "gemm_w8a8_nax_t128x128_bias_bf16",
                (GemmOutputDtype::Bf16, SpecializedEpi::Gate) => "gemm_w8a8_nax_t128x128_gate_bf16",
                (GemmOutputDtype::Bf16, SpecializedEpi::Gen) => "gemm_w8a8_nax_t128x128_gen_bf16",
                (GemmOutputDtype::F16, SpecializedEpi::Plain) => "gemm_w8a8_nax_t128x128_plain_f16",
                (GemmOutputDtype::F16, _) => "gemm_w8a8_nax_t128x128_gen_f16",
            };
            (name, 128, 128, 256)
        }
        W8A8NaxTile::Tile128x256 => {
            let name = match (out_dtype, epi) {
                (GemmOutputDtype::F32, SpecializedEpi::Plain) => "gemm_w8a8_nax_t128x256_plain_f32",
                (GemmOutputDtype::F32, SpecializedEpi::Bias) => "gemm_w8a8_nax_t128x256_bias_f32",
                (GemmOutputDtype::F32, SpecializedEpi::Gate) => "gemm_w8a8_nax_t128x256_gate_f32",
                (GemmOutputDtype::F32, SpecializedEpi::Gen) => "gemm_w8a8_nax_t128x256_gen_f32",
                (GemmOutputDtype::Bf16, SpecializedEpi::Plain) => "gemm_w8a8_nax_t128x256_plain_bf16",
                (GemmOutputDtype::Bf16, SpecializedEpi::Bias) => "gemm_w8a8_nax_t128x256_bias_bf16",
                (GemmOutputDtype::Bf16, SpecializedEpi::Gate) => "gemm_w8a8_nax_t128x256_gate_bf16",
                (GemmOutputDtype::Bf16, SpecializedEpi::Gen) => "gemm_w8a8_nax_t128x256_gen_bf16",
                (GemmOutputDtype::F16, SpecializedEpi::Plain) => "gemm_w8a8_nax_t128x256_plain_f16",
                (GemmOutputDtype::F16, _) => "gemm_w8a8_nax_t128x256_gen_f16",
            };
            (name, 128, 256, 512)
        }
        W8A8NaxTile::Tile64x128 | W8A8NaxTile::Auto => {
            let name = match (out_dtype, epi) {
                (GemmOutputDtype::F32, SpecializedEpi::Plain) => "gemm_w8a8_nax_t64x128_plain_f32",
                (GemmOutputDtype::F32, SpecializedEpi::Bias) => "gemm_w8a8_nax_t64x128_bias_f32",
                (GemmOutputDtype::F32, SpecializedEpi::Gate) => "gemm_w8a8_nax_t64x128_gate_f32",
                (GemmOutputDtype::F32, SpecializedEpi::Gen) => "gemm_w8a8_nax_f32",
                (GemmOutputDtype::Bf16, SpecializedEpi::Plain) => "gemm_w8a8_nax_t64x128_plain_bf16",
                (GemmOutputDtype::Bf16, SpecializedEpi::Bias) => "gemm_w8a8_nax_t64x128_bias_bf16",
                (GemmOutputDtype::Bf16, SpecializedEpi::Gate) => "gemm_w8a8_nax_t64x128_gate_bf16",
                (GemmOutputDtype::Bf16, SpecializedEpi::Gen) => "gemm_w8a8_nax_bf16",
                (GemmOutputDtype::F16, SpecializedEpi::Plain) => "gemm_w8a8_nax_t64x128_plain_f16",
                (GemmOutputDtype::F16, _) => "gemm_w8a8_nax_f16",
            };
            (name, 64, 128, 128)
        }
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

    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    stream.dispatch_threadgroups(
        kernel_name,
        true,
        &bindings,
        None,
        (grid_x, grid_y, 1),
        (tpg, 1, 1),
    )
}

/// Dispatches Metal 4 NAX dynamic row-wise INT8 × INT8 GEMM (`rumlx_nax.metallib`) using
/// shape-adaptive tile selection & compile-time specialized epilogues:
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
    gemm_w8a8_nax_with_tile(
        stream,
        a_i8,
        sa,
        w_i8,
        sw,
        out,
        out_dtype,
        m,
        n,
        k,
        epilogue,
        W8A8NaxTile::Auto,
    )
}

/// Recommends Split-K factor for long-K GEMMs (`fc2 K=14336`, `out_proj K=7168`) based on `(M, N, K)`.
pub fn recommended_split_k(m: usize, _n: usize, k: usize) -> usize {
    if k >= 12288 && m <= 512 {
        4
    } else if k >= 6144 && m <= 1024 {
        2
    } else {
        1
    }
}

/// Dispatches Split-K W8A8 Metal 4 NAX GEMM + `split_k_reduce_{f32,bf16,f16}` (P0-1).
///
/// Targets long-K projections (`fc2 K=14336`, `out_proj K=7168`). Caller supplies a scratch
/// `partial_f32` buffer of at least `k_splits * m * n * 4` bytes (reusable via [`MetalBufferPool`]).
/// Falls back directly to [`gemm_w8a8_nax`] when `k_splits <= 1`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_w8a8_nax_splitk(
    stream: &mut MetalCommandStream,
    a_i8: &MetalBuffer,
    sa: &MetalBuffer,
    w_i8: &MetalBuffer,
    sw: &MetalBuffer,
    partial_f32: &MetalBuffer,
    out: &MetalBuffer,
    out_dtype: GemmOutputDtype,
    m: usize,
    n: usize,
    k: usize,
    k_splits: usize,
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
    if k_splits <= 1 {
        return gemm_w8a8_nax(stream, a_i8, sa, w_i8, sw, out, out_dtype, m, n, k, epilogue);
    }
    if epilogue.lora.is_some() {
        return Err(MetalError::InvalidShape(
            "gemm_w8a8_nax_splitk does not fuse LoRA in the reduce pass; use gemm_w8a8_nax or accumulate LoRA separately"
                .to_string(),
        ));
    }
    let need_bytes = k_splits * m * n * std::mem::size_of::<f32>();
    if partial_f32.capacity_bytes() < need_bytes {
        return Err(MetalError::Buffer(format!(
            "gemm_w8a8_nax_splitk partial_f32 too small: {} < {need_bytes} bytes",
            partial_f32.capacity_bytes()
        )));
    }
    // Round `k_per_split` up to a multiple of 64 bytes for aligned `a + k_start` slices.
    let k_per_split = k.div_ceil(k_splits).div_ceil(64) * 64;
    let actual_splits = k.div_ceil(k_per_split);

    let split_params = RawSplitKGemmParams {
        m: m as i32,
        n: n as i32,
        k: k as i32,
        a_stride: k as i32,
        w_stride: k as i32,
        k_splits: actual_splits as i32,
        k_per_split: k_per_split as i32,
        pad0: 0,
    };
    let (split_kernel, tm, tn) = if m <= 48 && n >= 256 {
        ("gemm_w8a8_nax_splitk_t32x256", 32u32, 256u32)
    } else {
        ("gemm_w8a8_nax_splitk_t64x128", 64u32, 128u32)
    };
    let split_bindings = [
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
            buffer: partial_f32,
            offset: 0,
            index: 2,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&split_params),
            index: 3,
        },
    ];
    stream.dispatch_threadgroups(
        split_kernel,
        true,
        &split_bindings,
        None,
        (
            (n as u32).div_ceil(tn),
            (m as u32).div_ceil(tm),
            actual_splits as u32,
        ),
        (128, 1, 1),
    )?;

    let (has_gate, rtype_buf, gate_buf, g_stride) = match epilogue.gate {
        Some((rt, g, gs)) => (1i32, rt, g, gs as i32),
        None => (0i32, out, out, 0i32),
    };
    let (has_bias, bias_buf) = match epilogue.bias {
        Some(b) => (1i32, b),
        None => (0i32, out),
    };
    let reduce_params = RawSplitKReduceParams {
        m: m as i32,
        n: n as i32,
        k_splits: actual_splits as i32,
        c_stride: n as i32,
        g_stride,
        has_bias,
        has_residual: i32::from(epilogue.residual_add || has_gate != 0),
        has_gate,
        apply_scales: 1,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    let reduce_kernel = match out_dtype {
        GemmOutputDtype::F32 => "split_k_reduce_f32",
        GemmOutputDtype::Bf16 => "split_k_reduce_bf16",
        GemmOutputDtype::F16 => "split_k_reduce_f16",
    };
    let reduce_bindings = [
        KernelBinding::Buffer {
            buffer: partial_f32,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: sw,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: sa,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: out,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: bias_buf,
            offset: 0,
            index: 4,
        },
        KernelBinding::Buffer {
            buffer: rtype_buf,
            offset: 0,
            index: 5,
        },
        KernelBinding::Buffer {
            buffer: gate_buf,
            offset: 0,
            index: 6,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&reduce_params),
            index: 7,
        },
    ];
    stream.dispatch_threads(
        reduce_kernel,
        true,
        &reduce_bindings,
        None,
        (n as u32, m as u32, 1),
        (16, 16, 1),
    )
}

/// Dispatches Metal 4 NAX W4A8 GEMM (`rumlx_nax.metallib`) with configurable output dtype
/// (`F32`, `Bf16`, or `F16`): packed signed INT4 weights `[N, K/2]` × dynamic INT8 activations `[M, K]`.
/// Uses `float4`-vectorized threadgroup scale caching + Morton 4×4 walk + hardware NAX LoRA epilogue.
#[allow(clippy::too_many_arguments)]
pub fn gemm_w4a8_nax_typed(
    stream: &mut MetalCommandStream,
    a_i8: &MetalBuffer,
    sa: &MetalBuffer,
    w_i4_packed: &MetalBuffer,
    sw: &MetalBuffer,
    out: &MetalBuffer,
    out_dtype: GemmOutputDtype,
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

    let kernel_name = match out_dtype {
        GemmOutputDtype::F32 => "gemm_w4a8_nax_f32",
        GemmOutputDtype::Bf16 => "gemm_w4a8_nax_bf16",
        GemmOutputDtype::F16 => "gemm_w4a8_nax_f16",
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
        (128, 1, 1),
    )
}

/// Dispatches Metal 4 NAX W4A8 GEMM (`rumlx_nax.metallib`) writing F32 output.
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
    gemm_w4a8_nax_typed(
        stream,
        a_i8,
        sa,
        w_i4_packed,
        sw,
        out_f32,
        GemmOutputDtype::F32,
        m,
        n,
        k,
        group_size,
        epilogue,
    )
}

/// Dispatches Metal 4 NAX BF16 GEMM (`rumlx_nax.metallib`) with adaptive tiles, byte-offset
/// input/weight [`BufferSlice`] views, and configurable output dtype:
/// `C[M, N] = A_bf16 * W_bf16^T`.
///
/// Enforces `has_metal4_nax()` / `has_nax_library()` guards, tile selection, and binding slots
/// `0..8` strictly inside `rumlx-metal`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_bf16_nax_typed_sliced(
    stream: &mut MetalCommandStream,
    a_bf16: BufferSlice<'_>,
    w_bf16: BufferSlice<'_>,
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

    let plain = classify_epilogue(epilogue) == SpecializedEpi::Plain;
    let (kernel_name, tm, tn, tpg): (&str, u32, u32, u32) = if m >= 128 && n >= 128 {
        let name = match (out_dtype, plain) {
            (GemmOutputDtype::F32, true) => "gemm_bf16_nax_t128x128_plain_f32",
            (GemmOutputDtype::F32, false) => "gemm_bf16_nax_t128x128_gen_f32",
            (GemmOutputDtype::Bf16, true) => "gemm_bf16_nax_t128x128_plain_bf16",
            (GemmOutputDtype::Bf16, false) => "gemm_bf16_nax_t128x128_gen_bf16",
            (GemmOutputDtype::F16, true) => "gemm_bf16_nax_t128x128_plain_f16",
            (GemmOutputDtype::F16, false) => "gemm_bf16_nax_t128x128_gen_f16",
        };
        (name, 128, 128, 256)
    } else if m <= 96 && n >= 256 && out_dtype != GemmOutputDtype::F16 {
        let name = match (out_dtype, plain) {
            (GemmOutputDtype::F32, true) => "gemm_bf16_nax_t64x256_plain_f32",
            (GemmOutputDtype::F32, false) => "gemm_bf16_nax_t64x256_gen_f32",
            (GemmOutputDtype::Bf16, true) => "gemm_bf16_nax_t64x256_plain_bf16",
            (GemmOutputDtype::Bf16, false) => "gemm_bf16_nax_t64x256_gen_bf16",
            _ => unreachable!(),
        };
        (name, 64, 256, 256)
    } else {
        let name = match out_dtype {
            GemmOutputDtype::F32 => "gemm_bf16_nax_f32",
            GemmOutputDtype::F16 => "gemm_bf16_nax_f16",
            GemmOutputDtype::Bf16 => "gemm_bf16_nax_bf16",
        };
        (name, 64, 128, 128)
    };

    let a_bytes = m
        .checked_mul(k)
        .and_then(|elems| elems.checked_mul(2))
        .ok_or_else(|| MetalError::InvalidShape(format!("BF16 GEMM A shape overflow: [{m}, {k}]")))?;
    let w_bytes = n
        .checked_mul(k)
        .and_then(|elems| elems.checked_mul(2))
        .ok_or_else(|| MetalError::InvalidShape(format!("BF16 GEMM W shape overflow: [{n}, {k}]")))?;
    a_bf16.check_bounds(a_bytes, "gemm_bf16_nax A")?;
    w_bf16.check_bounds(w_bytes, "gemm_bf16_nax W")?;

    let bindings = [
        KernelBinding::Buffer {
            buffer: a_bf16.buf,
            offset: a_bf16.byte_offset,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: w_bf16.buf,
            offset: w_bf16.byte_offset,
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

    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    stream.dispatch_threadgroups(
        kernel_name,
        true,
        &bindings,
        None,
        (grid_x, grid_y, 1),
        (tpg, 1, 1),
    )
}

/// Dispatches Metal 4 NAX BF16 GEMM (`rumlx_nax.metallib`) with adaptive tiles and configurable output dtype:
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
    gemm_bf16_nax_typed_sliced(
        stream,
        BufferSlice::whole(a_bf16),
        BufferSlice::whole(w_bf16),
        out,
        out_dtype,
        m,
        n,
        k,
        epilogue,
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

/// Mixed-dtype FP16-inputs -> FP32-output GEMM via cached `MPSMatrixMultiplication` (P0-4/P0-6):
/// computes `C_f32[M, N] = A_f16[M, K] * W_f16[N, K]^T` (+ optional FP32 bias).
#[allow(clippy::too_many_arguments)]
pub fn gemm_fp16_to_f32_mps(
    stream: &mut MetalCommandStream,
    a_f16: &MetalBuffer,
    w_f16: &MetalBuffer,
    out_f32: &MetalBuffer,
    m: usize,
    n: usize,
    k: usize,
    bias_f32: Option<&MetalBuffer>,
) -> Result<(), MetalError> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let elem_in = std::mem::size_of::<f16>();
    let elem_out = std::mem::size_of::<f32>();
    if a_f16.capacity_bytes() < m * k * elem_in
        || w_f16.capacity_bytes() < n * k * elem_in
        || out_f32.capacity_bytes() < m * n * elem_out
    {
        return Err(MetalError::Buffer(format!(
            "gemm_fp16_to_f32_mps buffer too small for [{m}, {k}] x [{n}, {k}]^T"
        )));
    }
    stream.encode_mps_gemm_ex(
        a_f16,
        0,
        w_f16,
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
        MpsGemmDtype::Float16,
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

