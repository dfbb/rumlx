use bytemuck::{Pod, Zeroable};
use half::{bf16, f16};

use crate::MetalError;
use crate::buffer::MetalBuffer;
use crate::device::{
    FragmentLayout, KernelBinding, MetalCommandStream, MetalContext, MpsGemmDtype,
};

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

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawAttnNaxParams {
    tokens: u32,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    causal: u32,
    head_major: u32,
    num_tiles: u32,
    has_gate: u32,
    scale: f32,
    scale_log2: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawQkQuantParams {
    tokens: u32,
    heads: u32,
    head_dim: u32,
    head_major: u32,
    apply_wht: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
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

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawVideoUnpatchParams {
    total_elems: u32,
    tiles: u32,
    frames: u32,
    height: u32,
    width: u32,
    patch_frames: u32,
    patch_h: u32,
    patch_w: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawVideoBlendTileParams {
    total_elems: u32,
    canvas_w: u32,
    canvas_h: u32,
    tile_h: u32,
    tile_w: u32,
    dst_y: u32,
    dst_x: u32,
    keep_h: u32,
    keep_w: u32,
    ov_top: u32,
    ov_left: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawVideoCrossfadeParams {
    total_elems: u32,
    plane_hw: u32,
    src_frames: u32,
    dst_frames: u32,
    src_offset: u32,
    copy_frames: u32,
    has_tail: u32,
    tail_frames: u32,
    dst_offset: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawNv12Params {
    width: u32,
    height: u32,
    frames: u32,
    frame_idx: u32,
    planar_rgb: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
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
    plan_tile_starts: Vec<u32>,
    plan_tile_lengths: Vec<u32>,
}

impl VsaScratch {
    pub fn new(
        ctx: &MetalContext,
        plan: &VsaTilePlan,
        heads: usize,
        head_dim: usize,
    ) -> Result<Self, MetalError> {
        let num_tiles = plan.num_tiles();
        if num_tiles == 0 || heads == 0 || head_dim == 0 {
            return Err(MetalError::InvalidShape(
                "VsaScratch dimensions must be positive".to_string(),
            ));
        }
        if num_tiles > 4096 {
            return Err(MetalError::InvalidShape(format!(
                "VSA num_tiles {num_tiles} exceeds threadgroup score cache limit 4096"
            )));
        }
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
            plan_tile_starts: plan.tile_starts.clone(),
            plan_tile_lengths: plan.tile_lengths.clone(),
        })
    }

    /// Returns `true` iff this scratch's GPU `tile_starts` / `tile_lengths` metadata and shape
    /// match `plan`, `heads`, and `head_dim` element-for-element.
    pub fn matches_plan(&self, plan: &VsaTilePlan, heads: usize, head_dim: usize) -> bool {
        self.num_tiles == plan.num_tiles()
            && self.heads == heads
            && self.head_dim == head_dim
            && self.plan_tile_starts == plan.tile_starts
            && self.plan_tile_lengths == plan.tile_lengths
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
    head_major: bool,
    force_m31: bool,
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
        Some(existing) if existing.matches_plan(plan, heads, head_dim) => existing,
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

    let pool_kernel = match (dtype, head_major) {
        (VsaAttentionDtype::F32, false) => "vsa_pool_qkv_f32",
        (VsaAttentionDtype::F16, false) => "vsa_pool_qkv_f16",
        (VsaAttentionDtype::Bf16, false) => "vsa_pool_qkv_bf16",
        (VsaAttentionDtype::F32, true) => "vsa_pool_qkv_hm_f32",
        (VsaAttentionDtype::F16, true) => "vsa_pool_qkv_hm_f16",
        (VsaAttentionDtype::Bf16, true) => "vsa_pool_qkv_hm_bf16",
    };

    // Stage 1: Simultaneously 4-wide vectorized mean-pool Q, K, V over each tile.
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
    let grid_d4 = (head_dim as u32).div_ceil(4);
    let tpg_x = grid_d4.min(128);
    stream.dispatch_threads(
        pool_kernel,
        false,
        &pool_bindings,
        None,
        (grid_d4, heads as u32, num_tiles as u32),
        (tpg_x, 1, 1),
    )?;

    // Stage 2: Coarse block scores + O(32 * T / 256) 32-bit Radix Top-K + softmax(S_coarse)*V_pool.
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
        (256, 1, 1), // 8 SIMD-groups for 32-bit Radix Top-K
    )?;

    // Stage 3: Token-level fine sparse attention + fused `gate * broadcast(coarse_out)`.
    let gate_buf = gate.unwrap_or(output);
    let max_tile_len = plan.tile_lengths.iter().copied().max().unwrap_or(1);
    let use_nax = !force_m31
        && stream.context().has_metal4_nax()
        && stream.context().has_nax_library()
        && (head_dim == 64 || head_dim == 128);

    if use_nax {
        let fine_kernel = match (dtype, head_dim) {
            (VsaAttentionDtype::F16, 64) => "vsa_fine_nax_f16_d64",
            (VsaAttentionDtype::F16, 128) => "vsa_fine_nax_f16_d128",
            (VsaAttentionDtype::Bf16, 64) => "vsa_fine_nax_bf16_d64",
            (VsaAttentionDtype::Bf16, 128) => "vsa_fine_nax_bf16_d128",
            (VsaAttentionDtype::F32, 64) => "vsa_fine_nax_f32_d64",
            (VsaAttentionDtype::F32, 128) => "vsa_fine_nax_f32_d128",
            _ => unreachable!(),
        };
        let nax_params = RawAttnNaxParams {
            tokens: tokens as u32,
            q_heads: heads as u32,
            kv_heads: heads as u32,
            head_dim: head_dim as u32,
            causal: 0,
            head_major: u32::from(head_major),
            num_tiles: num_tiles as u32,
            has_gate: u32::from(gate.is_some()),
            scale,
            scale_log2: scale * std::f32::consts::LOG2_E,
            pad0: 0,
            pad1: 0,
        };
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
                data: bytemuck::bytes_of(&nax_params),
                index: 9,
            },
        ];
        let q_groups = max_tile_len.div_ceil(64);
        return stream.dispatch_threadgroups(
            fine_kernel,
            true,
            &fine_bindings,
            None,
            (q_groups, num_tiles as u32, heads as u32),
            (128, 1, 1), // 4 SIMD-groups (BQ = 64 via 16x16 NAX fragments)
        );
    }

    if head_major {
        return Err(MetalError::InvalidShape(format!(
            "head-major VSA fine attention requires Metal 4 NAX with head_dim 64 or 128 (got {head_dim})"
        )));
    }

    let (fine_kernel, bq, threads_per_tg): (&str, u32, u32) = match (dtype, head_dim) {
        (VsaAttentionDtype::F32, 1..=64) => ("vsa_fine_fuse_f32_d64", 64, 256),
        (VsaAttentionDtype::F32, 65..=128) => ("vsa_fine_fuse_f32_d128", 64, 256),
        (VsaAttentionDtype::F32, _) => ("vsa_fine_fuse_f32_d256", 32, 128),
        (VsaAttentionDtype::F16, 1..=64) => ("vsa_fine_fuse_f16_d64", 64, 256),
        (VsaAttentionDtype::F16, 65..=128) => ("vsa_fine_fuse_f16_d128", 64, 256),
        (VsaAttentionDtype::F16, _) => ("vsa_fine_fuse_f16_d256", 32, 128),
        (VsaAttentionDtype::Bf16, 1..=64) => ("vsa_fine_fuse_bf16_d64", 64, 256),
        (VsaAttentionDtype::Bf16, 65..=128) => ("vsa_fine_fuse_bf16_d128", 64, 256),
        (VsaAttentionDtype::Bf16, _) => ("vsa_fine_fuse_bf16_d256", 32, 128),
    };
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

/// Full exact VSA attention forward pass on F32 tensors (`[tokens, heads, head_dim]`).
/// Automatically dispatches Metal 4 NAX (`rumlx_nax::mma`) on M5/M6 and probed M1–M4 devices,
/// with zero-matmul direct-register Metal 3.1 fallback.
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
        false,
        false,
        scratch,
    )
}

/// FP16 variant of [`vsa_attention_forward`] (auto-selects Metal 4 NAX or upgraded Metal 3.1).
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
        false,
        false,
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
        false,
        false,
        scratch,
    )
}

/// Head-major `[heads, tokens, head_dim]` VSA forward pass (zero-transpose consumer of
/// [`qkv_int8_split_qknorm_rope`] with `head_major = true`).
#[allow(clippy::too_many_arguments)]
pub fn vsa_attention_forward_head_major(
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
        dtype,
        true,
        false,
        scratch,
    )
}

/// Explicitly runs the upgraded Metal 3.1 (`simdgroup_half8x8`, zero-matmul register scaling)
/// VSA path (useful for fallback verification and M3.1 vs NAX A/B benchmarks).
#[allow(clippy::too_many_arguments)]
pub fn vsa_attention_forward_m31(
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
        dtype,
        false,
        true,
        scratch,
    )
}

#[allow(clippy::too_many_arguments)]
fn flash_attention_core(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    tokens: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
    dtype: VsaAttentionDtype,
    causal: bool,
    head_major: bool,
    force_m31: bool,
) -> Result<(), MetalError> {
    if tokens == 0 || q_heads == 0 || kv_heads == 0 || head_dim == 0 {
        return Err(MetalError::InvalidShape(
            "FlashAttention dimensions must be positive".to_string(),
        ));
    }
    if !q_heads.is_multiple_of(kv_heads) {
        return Err(MetalError::InvalidShape(format!(
            "GQA requires q_heads ({q_heads}) to be divisible by kv_heads ({kv_heads})"
        )));
    }
    if head_dim > 256 {
        return Err(MetalError::InvalidShape(format!(
            "FlashAttention head_dim {head_dim} exceeds maximum supported 256"
        )));
    }

    let use_nax = !force_m31
        && stream.context().has_metal4_nax()
        && stream.context().has_nax_library()
        && (head_dim == 64 || head_dim == 128);

    if use_nax {
        let kernel_name = match (dtype, head_dim) {
            (VsaAttentionDtype::F16, 64) => "flash_attn_dense_nax_f16_d64",
            (VsaAttentionDtype::F16, 128) => "flash_attn_dense_nax_f16_d128",
            (VsaAttentionDtype::Bf16, 64) => "flash_attn_dense_nax_bf16_d64",
            (VsaAttentionDtype::Bf16, 128) => "flash_attn_dense_nax_bf16_d128",
            (VsaAttentionDtype::F32, 64) => "flash_attn_dense_nax_f32_d64",
            (VsaAttentionDtype::F32, 128) => "flash_attn_dense_nax_f32_d128",
            _ => unreachable!(),
        };
        let params = RawAttnNaxParams {
            tokens: tokens as u32,
            q_heads: q_heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: head_dim as u32,
            causal: u32::from(causal),
            head_major: u32::from(head_major),
            num_tiles: 0,
            has_gate: 0,
            scale,
            scale_log2: scale * std::f32::consts::LOG2_E,
            pad0: 0,
            pad1: 0,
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
        let q_groups = (tokens as u32).div_ceil(64);
        return stream.dispatch_threadgroups(
            kernel_name,
            true,
            &bindings,
            None,
            (q_groups, q_heads as u32, 1),
            (128, 1, 1),
        );
    }

    if causal || q_heads != kv_heads || head_major {
        let (kernel_name, bq, threads_per_tg): (&str, u32, u32) = match (dtype, head_dim) {
            (VsaAttentionDtype::F32, 1..=64) => ("causal_gqa_attn_f32_d64", 64, 256),
            (VsaAttentionDtype::F32, 65..=128) => ("causal_gqa_attn_f32_d128", 64, 256),
            (VsaAttentionDtype::F32, _) => ("causal_gqa_attn_f32_d256", 32, 128),
            (VsaAttentionDtype::F16, 1..=64) => ("causal_gqa_attn_f16_d64", 64, 256),
            (VsaAttentionDtype::F16, 65..=128) => ("causal_gqa_attn_f16_d128", 64, 256),
            (VsaAttentionDtype::F16, _) => ("causal_gqa_attn_f16_d256", 32, 128),
            (VsaAttentionDtype::Bf16, 1..=64) => ("causal_gqa_attn_bf16_d64", 64, 256),
            (VsaAttentionDtype::Bf16, 65..=128) => ("causal_gqa_attn_bf16_d128", 64, 256),
            (VsaAttentionDtype::Bf16, _) => ("causal_gqa_attn_bf16_d256", 32, 128),
        };
        let params = RawAttnNaxParams {
            tokens: tokens as u32,
            q_heads: q_heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: head_dim as u32,
            causal: u32::from(causal),
            head_major: u32::from(head_major),
            num_tiles: 0,
            has_gate: 0,
            scale,
            scale_log2: scale * std::f32::consts::LOG2_E,
            pad0: 0,
            pad1: 0,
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
        return stream.dispatch_threadgroups(
            kernel_name,
            false,
            &bindings,
            None,
            (q_groups, q_heads as u32, 1),
            (threads_per_tg, 1, 1),
        );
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
        heads: q_heads as u32,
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
        (q_groups, q_heads as u32, 1),
        (threads_per_tg, 1, 1),
    )
}

/// Independent Dense FlashAttention on FP16 tensors (`[tokens, heads, head_dim]`).
/// Auto-dispatches Metal 4 NAX (`rumlx_nax::mma`) when available, else upgraded Metal 3.1.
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
    flash_attention_core(
        stream,
        query,
        key,
        value,
        output,
        tokens,
        heads,
        heads,
        head_dim,
        scale,
        VsaAttentionDtype::F16,
        false,
        false,
        false,
    )
}

/// Independent Dense FlashAttention on BF16 tensors (`[tokens, heads, head_dim]`).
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
    flash_attention_core(
        stream,
        query,
        key,
        value,
        output,
        tokens,
        heads,
        heads,
        head_dim,
        scale,
        VsaAttentionDtype::Bf16,
        false,
        false,
        false,
    )
}

/// Independent Dense FlashAttention on F32 tensors (`[tokens, heads, head_dim]`).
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
    flash_attention_core(
        stream,
        query,
        key,
        value,
        output,
        tokens,
        heads,
        heads,
        head_dim,
        scale,
        VsaAttentionDtype::F32,
        false,
        false,
        false,
    )
}

/// Dense FlashAttention supporting explicit layout (`head_major = [H, T, D]` or token-major
/// `[T, H, D]`) and optional causal mask.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_dense_with_layout(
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
    causal: bool,
    head_major: bool,
) -> Result<(), MetalError> {
    flash_attention_core(
        stream, query, key, value, output, tokens, heads, heads, head_dim, scale, dtype, causal,
        head_major, false,
    )
}

/// Explicitly runs the upgraded Metal 3.1 Dense FlashAttention kernel (for fallback & A/B testing).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_dense_m31(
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
    flash_attention_core(
        stream, query, key, value, output, tokens, heads, heads, head_dim, scale, dtype, false,
        false, true,
    )
}

/// Full-GPU Causal GQA Attention (P0-6: Qwen3-VL-32B 64Q / 8KV TextEncoder).
/// Automatically dispatches Metal 4 NAX (`head_dim == 64 || 128`) with Metal 3.1 fallback.
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    dtype: VsaAttentionDtype,
    tokens: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
    head_major: bool,
) -> Result<(), MetalError> {
    flash_attention_core(
        stream, query, key, value, output, tokens, q_heads, kv_heads, head_dim, scale, dtype, true,
        head_major, false,
    )
}

/// FP16 convenience wrapper for [`causal_gqa_attention`] (token-major `[T, H, D]`).
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_f16(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    tokens: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<(), MetalError> {
    causal_gqa_attention(
        stream,
        query,
        key,
        value,
        output,
        VsaAttentionDtype::F16,
        tokens,
        q_heads,
        kv_heads,
        head_dim,
        scale,
        false,
    )
}

/// BF16 convenience wrapper for [`causal_gqa_attention`] (token-major `[T, H, D]`).
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_bf16(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    tokens: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<(), MetalError> {
    causal_gqa_attention(
        stream,
        query,
        key,
        value,
        output,
        VsaAttentionDtype::Bf16,
        tokens,
        q_heads,
        kv_heads,
        head_dim,
        scale,
        false,
    )
}

/// F32 convenience wrapper for [`causal_gqa_attention`] (token-major `[T, H, D]`).
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_f32(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    tokens: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<(), MetalError> {
    causal_gqa_attention(
        stream,
        query,
        key,
        value,
        output,
        VsaAttentionDtype::F32,
        tokens,
        q_heads,
        kv_heads,
        head_dim,
        scale,
        false,
    )
}

/// Quantizes `Q` or `K` per `(token, head)` to symmetric INT8 + FP32 scale, with optional
/// orthonormal 64-pt / 128-pt Sylvester WHT smoothing (`apply_wht = true`), feeding
/// [`flash_attention_dense_qk8`] and [`vsa_attention_forward_qk8`] (P0-2).
#[allow(clippy::too_many_arguments)]
pub fn quantize_qk_int8(
    stream: &mut MetalCommandStream,
    src: &MetalBuffer,
    dtype: VsaAttentionDtype,
    out_i8: &MetalBuffer,
    out_scales: &MetalBuffer,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    head_major: bool,
    apply_wht: bool,
) -> Result<(), MetalError> {
    if tokens == 0 || heads == 0 || head_dim == 0 {
        return Ok(());
    }
    let params = RawQkQuantParams {
        tokens: tokens as u32,
        heads: heads as u32,
        head_dim: head_dim as u32,
        head_major: u32::from(head_major),
        apply_wht: u32::from(apply_wht),
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    let kernel_name = match dtype {
        VsaAttentionDtype::F32 => "quantize_qk_int8_f32",
        VsaAttentionDtype::Bf16 => "quantize_qk_int8_bf16",
        VsaAttentionDtype::F16 => "quantize_qk_int8_f16",
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: src,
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
    stream.dispatch_threadgroups(
        kernel_name,
        false,
        &bindings,
        None,
        (tokens as u32, heads as u32, 1),
        (32, 1, 1),
    )
}

/// INT8 QK quantized Metal 4 NAX Dense / Causal GQA FlashAttention (`rumlx_nax.metallib`, P0-2).
/// Doubles QK^T NAX MAC throughput & cuts K threadgroup bandwidth in half (`BK = 64` for `D = 128`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_dense_qk8(
    stream: &mut MetalCommandStream,
    q_i8: &MetalBuffer,
    k_i8: &MetalBuffer,
    q_scales: &MetalBuffer,
    k_scales: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    dtype: VsaAttentionDtype,
    tokens: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
    causal: bool,
    head_major: bool,
) -> Result<(), MetalError> {
    if !stream.context().has_metal4_nax() || !stream.context().has_nax_library() {
        return Err(MetalError::NaxUnsupported(
            stream.context().device_info().name.clone(),
        ));
    }
    if head_dim != 64 && head_dim != 128 {
        return Err(MetalError::InvalidShape(format!(
            "flash_attention_dense_qk8 requires head_dim 64 or 128, got {head_dim}"
        )));
    }
    if tokens == 0 || q_heads == 0 || kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
        return Err(MetalError::InvalidShape(
            "invalid flash_attention_dense_qk8 dimensions".to_string(),
        ));
    }
    let kernel_name = match (dtype, head_dim) {
        (VsaAttentionDtype::F16, 64) => "flash_attn_dense_nax_qk8_f16_d64",
        (VsaAttentionDtype::F16, 128) => "flash_attn_dense_nax_qk8_f16_d128",
        (VsaAttentionDtype::Bf16, 64) => "flash_attn_dense_nax_qk8_bf16_d64",
        (VsaAttentionDtype::Bf16, 128) => "flash_attn_dense_nax_qk8_bf16_d128",
        (VsaAttentionDtype::F32, 64) => "flash_attn_dense_nax_qk8_f32_d64",
        (VsaAttentionDtype::F32, 128) => "flash_attn_dense_nax_qk8_f32_d128",
        _ => unreachable!(),
    };
    let params = RawAttnNaxParams {
        tokens: tokens as u32,
        q_heads: q_heads as u32,
        kv_heads: kv_heads as u32,
        head_dim: head_dim as u32,
        causal: u32::from(causal),
        head_major: u32::from(head_major),
        num_tiles: 0,
        has_gate: 0,
        scale,
        scale_log2: scale * std::f32::consts::LOG2_E,
        pad0: 0,
        pad1: 0,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: q_i8,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: k_i8,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: q_scales,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: k_scales,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: value,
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
    stream.dispatch_threadgroups(
        kernel_name,
        true,
        &bindings,
        None,
        ((tokens as u32).div_ceil(64), q_heads as u32, 1),
        (128, 1, 1),
    )
}

/// INT8 QK quantized Metal 4 NAX VSA attention (`rumlx_nax.metallib`, P0-2):
/// runs float QKV pooling + 32-bit Radix Top-K coarse selection, then INT8 QK NAX fine attention.
#[allow(clippy::too_many_arguments)]
pub fn vsa_attention_forward_qk8(
    stream: &mut MetalCommandStream,
    query_float: &MetalBuffer,
    key_float: &MetalBuffer,
    q_i8: &MetalBuffer,
    k_i8: &MetalBuffer,
    q_scales: &MetalBuffer,
    k_scales: &MetalBuffer,
    value: &MetalBuffer,
    gate: Option<&MetalBuffer>,
    output: &MetalBuffer,
    plan: &VsaTilePlan,
    heads: usize,
    head_dim: usize,
    scale: f32,
    sparsity: f64,
    dtype: VsaAttentionDtype,
    head_major: bool,
    scratch: Option<&VsaScratch>,
) -> Result<(), MetalError> {
    if !stream.context().has_metal4_nax() || !stream.context().has_nax_library() {
        return Err(MetalError::NaxUnsupported(
            stream.context().device_info().name.clone(),
        ));
    }
    let tokens = plan.total_tokens();
    let num_tiles = plan.num_tiles();
    if head_dim != 64 && head_dim != 128 {
        return Err(MetalError::InvalidShape(format!(
            "vsa_attention_forward_qk8 requires head_dim 64 or 128, got {head_dim}"
        )));
    }
    if tokens == 0 || num_tiles == 0 || heads == 0 || num_tiles > 4096 {
        return Err(MetalError::InvalidShape(
            "invalid vsa_attention_forward_qk8 dimensions".to_string(),
        ));
    }

    let owned_scratch;
    let sc = match scratch {
        Some(existing) if existing.matches_plan(plan, heads, head_dim) => existing,
        _ => {
            owned_scratch = VsaScratch::new(stream.context(), plan, heads, head_dim)?;
            &owned_scratch
        }
    };

    let kept = plan.kept_video_tiles(sparsity);
    let vsa_params = RawVsaParams {
        tokens: tokens as u32,
        heads: heads as u32,
        head_dim: head_dim as u32,
        num_tiles: num_tiles as u32,
        prefix_tiles: plan.prefix_tiles as u32,
        kept_video_tiles: kept as u32,
        has_gate: u32::from(gate.is_some()),
        scale,
    };

    let pool_kernel = match (dtype, head_major) {
        (VsaAttentionDtype::F32, false) => "vsa_pool_qkv_f32",
        (VsaAttentionDtype::F16, false) => "vsa_pool_qkv_f16",
        (VsaAttentionDtype::Bf16, false) => "vsa_pool_qkv_bf16",
        (VsaAttentionDtype::F32, true) => "vsa_pool_qkv_hm_f32",
        (VsaAttentionDtype::F16, true) => "vsa_pool_qkv_hm_f16",
        (VsaAttentionDtype::Bf16, true) => "vsa_pool_qkv_hm_bf16",
    };
    let pool_bindings = [
        KernelBinding::Buffer {
            buffer: query_float,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: key_float,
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
            data: bytemuck::bytes_of(&vsa_params),
            index: 6,
        },
    ];
    let grid_d4 = (head_dim as u32).div_ceil(4);
    stream.dispatch_threads(
        pool_kernel,
        false,
        &pool_bindings,
        None,
        (grid_d4, heads as u32, num_tiles as u32),
        (grid_d4.min(128), 1, 1),
    )?;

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
            data: bytemuck::bytes_of(&vsa_params),
            index: 4,
        },
    ];
    stream.dispatch_threadgroups(
        "vsa_coarse_select",
        false,
        &coarse_bindings,
        Some((num_tiles * std::mem::size_of::<f32>(), 0)),
        (heads as u32, num_tiles as u32, 1),
        (256, 1, 1),
    )?;

    let fine_kernel = match (dtype, head_dim) {
        (VsaAttentionDtype::F16, 64) => "vsa_fine_nax_qk8_f16_d64",
        (VsaAttentionDtype::F16, 128) => "vsa_fine_nax_qk8_f16_d128",
        (VsaAttentionDtype::Bf16, 64) => "vsa_fine_nax_qk8_bf16_d64",
        (VsaAttentionDtype::Bf16, 128) => "vsa_fine_nax_qk8_bf16_d128",
        (VsaAttentionDtype::F32, 64) => "vsa_fine_nax_qk8_f32_d64",
        (VsaAttentionDtype::F32, 128) => "vsa_fine_nax_qk8_f32_d128",
        _ => unreachable!(),
    };
    let nax_params = RawAttnNaxParams {
        tokens: tokens as u32,
        q_heads: heads as u32,
        kv_heads: heads as u32,
        head_dim: head_dim as u32,
        causal: 0,
        head_major: u32::from(head_major),
        num_tiles: num_tiles as u32,
        has_gate: u32::from(gate.is_some()),
        scale,
        scale_log2: scale * std::f32::consts::LOG2_E,
        pad0: 0,
        pad1: 0,
    };
    let gate_buf = gate.unwrap_or(output);
    let fine_bindings = [
        KernelBinding::Buffer {
            buffer: q_i8,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: k_i8,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: q_scales,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: k_scales,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: value,
            offset: 0,
            index: 4,
        },
        KernelBinding::Buffer {
            buffer: gate_buf,
            offset: 0,
            index: 5,
        },
        KernelBinding::Buffer {
            buffer: &sc.coarse_out,
            offset: 0,
            index: 6,
        },
        KernelBinding::Buffer {
            buffer: &sc.tile_starts,
            offset: 0,
            index: 7,
        },
        KernelBinding::Buffer {
            buffer: &sc.tile_lengths,
            offset: 0,
            index: 8,
        },
        KernelBinding::Buffer {
            buffer: &sc.selected_tiles,
            offset: 0,
            index: 9,
        },
        KernelBinding::Buffer {
            buffer: output,
            offset: 0,
            index: 10,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&nax_params),
            index: 11,
        },
    ];
    let max_tile_len = plan.tile_lengths.iter().copied().max().unwrap_or(1);
    stream.dispatch_threadgroups(
        fine_kernel,
        true,
        &fine_bindings,
        None,
        (max_tile_len.div_ceil(64), num_tiles as u32, heads as u32),
        (128, 1, 1),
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

// ============================================================================
// Full-GPU VideoVAE Post-Processing & NV12 Buffer Converters (P0-7 / P0-10)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn video_unpatchify_dispatch(
    stream: &mut MetalCommandStream,
    kernel_name: &str,
    x: &MetalBuffer,
    y_f32: &MetalBuffer,
    tiles: usize,
    frames: usize,
    height: usize,
    width: usize,
    patch_frames: usize,
    patch_h: usize,
    patch_w: usize,
) -> Result<(), MetalError> {
    let total_elems = tiles * 3 * frames * height * width;
    if total_elems == 0 {
        return Ok(());
    }
    let params = RawVideoUnpatchParams {
        total_elems: total_elems as u32,
        tiles: tiles as u32,
        frames: frames as u32,
        height: height as u32,
        width: width as u32,
        patch_frames: patch_frames as u32,
        patch_h: patch_h as u32,
        patch_w: patch_w as u32,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: x,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: y_f32,
            offset: 0,
            index: 1,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 2,
        },
    ];
    stream.dispatch_threads(
        kernel_name,
        false,
        &bindings,
        None,
        (total_elems as u32, 1, 1),
        (256, 1, 1),
    )
}

/// GPU VideoVAE unpatchify from F32 ViT tokens -> `[tiles, 3, frames, H, W]` F32 (P0-7).
#[allow(clippy::too_many_arguments)]
pub fn video_unpatchify_f32(
    stream: &mut MetalCommandStream,
    x: &MetalBuffer,
    y_f32: &MetalBuffer,
    tiles: usize,
    frames: usize,
    height: usize,
    width: usize,
    patch_frames: usize,
    patch_h: usize,
    patch_w: usize,
) -> Result<(), MetalError> {
    video_unpatchify_dispatch(
        stream,
        "video_unpatchify_f32",
        x,
        y_f32,
        tiles,
        frames,
        height,
        width,
        patch_frames,
        patch_h,
        patch_w,
    )
}

/// GPU VideoVAE unpatchify from BF16 ViT tokens -> `[tiles, 3, frames, H, W]` F32 (P0-7).
#[allow(clippy::too_many_arguments)]
pub fn video_unpatchify_bf16(
    stream: &mut MetalCommandStream,
    x: &MetalBuffer,
    y_f32: &MetalBuffer,
    tiles: usize,
    frames: usize,
    height: usize,
    width: usize,
    patch_frames: usize,
    patch_h: usize,
    patch_w: usize,
) -> Result<(), MetalError> {
    video_unpatchify_dispatch(
        stream,
        "video_unpatchify_bf16",
        x,
        y_f32,
        tiles,
        frames,
        height,
        width,
        patch_frames,
        patch_h,
        patch_w,
    )
}

/// GPU VideoVAE unpatchify from FP16 ViT tokens -> `[tiles, 3, frames, H, W]` F32 (P0-7).
#[allow(clippy::too_many_arguments)]
pub fn video_unpatchify_f16(
    stream: &mut MetalCommandStream,
    x: &MetalBuffer,
    y_f32: &MetalBuffer,
    tiles: usize,
    frames: usize,
    height: usize,
    width: usize,
    patch_frames: usize,
    patch_h: usize,
    patch_w: usize,
) -> Result<(), MetalError> {
    video_unpatchify_dispatch(
        stream,
        "video_unpatchify_f16",
        x,
        y_f32,
        tiles,
        frames,
        height,
        width,
        patch_frames,
        patch_h,
        patch_w,
    )
}

/// GPU spatial tile feather blending onto `[3 * frames, canvas_h, canvas_w]` F32 canvas (P0-7).
#[allow(clippy::too_many_arguments)]
pub fn video_blend_tile_f32(
    stream: &mut MetalCommandStream,
    tile: &MetalBuffer,
    above: Option<&MetalBuffer>,
    left: Option<&MetalBuffer>,
    canvas: &MetalBuffer,
    channels_times_frames: usize,
    canvas_h: usize,
    canvas_w: usize,
    tile_h: usize,
    tile_w: usize,
    dst_y: usize,
    dst_x: usize,
    keep_h: usize,
    keep_w: usize,
    ov_top: usize,
    ov_left: usize,
) -> Result<(), MetalError> {
    let total_elems = channels_times_frames * keep_h * keep_w;
    if total_elems == 0 {
        return Ok(());
    }
    let params = RawVideoBlendTileParams {
        total_elems: total_elems as u32,
        canvas_w: canvas_w as u32,
        canvas_h: canvas_h as u32,
        tile_h: tile_h as u32,
        tile_w: tile_w as u32,
        dst_y: dst_y as u32,
        dst_x: dst_x as u32,
        keep_h: keep_h as u32,
        keep_w: keep_w as u32,
        ov_top: if above.is_some() { ov_top as u32 } else { 0 },
        ov_left: if left.is_some() { ov_left as u32 } else { 0 },
        pad0: 0,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: tile,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: above.unwrap_or(tile),
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: left.unwrap_or(tile),
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: canvas,
            offset: 0,
            index: 3,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 4,
        },
    ];
    stream.dispatch_threads(
        "video_blend_tile_f32",
        false,
        &bindings,
        None,
        (total_elems as u32, 1, 1),
        (256, 1, 1),
    )
}

/// GPU temporal crossfade + ImageNet denormalization + `[0, 1]` clamp to planar RGB F32 (P0-7).
#[allow(clippy::too_many_arguments)]
pub fn video_temporal_crossfade_f32(
    stream: &mut MetalCommandStream,
    canvas: &MetalBuffer,
    tail: Option<&MetalBuffer>,
    out: &MetalBuffer,
    plane_hw: usize,
    src_frames: usize,
    dst_frames: usize,
    src_offset: usize,
    copy_frames: usize,
    tail_frames: usize,
    dst_offset: usize,
) -> Result<(), MetalError> {
    let total_elems = 3 * copy_frames * plane_hw;
    if total_elems == 0 {
        return Ok(());
    }
    let params = RawVideoCrossfadeParams {
        total_elems: total_elems as u32,
        plane_hw: plane_hw as u32,
        src_frames: src_frames as u32,
        dst_frames: dst_frames as u32,
        src_offset: src_offset as u32,
        copy_frames: copy_frames as u32,
        has_tail: u32::from(tail.is_some() && tail_frames > 0),
        tail_frames: tail_frames as u32,
        dst_offset: dst_offset as u32,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: canvas,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: tail.unwrap_or(canvas),
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: out,
            offset: 0,
            index: 2,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 3,
        },
    ];
    stream.dispatch_threads(
        "video_temporal_crossfade_f32",
        false,
        &bindings,
        None,
        (total_elems as u32, 1, 1),
        (256, 1, 1),
    )
}

/// GPU BT.709 limited-range RGB F32 -> NV12 Y (`[H, W]`) + UV (`[H/2, W]`) buffer converter (P0-10).
/// Set `planar_rgb = true` for `[3, frames, H, W]` planar F32 or `false` for packed `[frames, H, W, 3]`.
#[allow(clippy::too_many_arguments)]
pub fn rgb_f32_to_nv12_buf(
    stream: &mut MetalCommandStream,
    rgb_f32: &MetalBuffer,
    y_plane: &MetalBuffer,
    uv_plane: &MetalBuffer,
    width: usize,
    height: usize,
    frames: usize,
    frame_idx: usize,
    planar_rgb: bool,
) -> Result<(), MetalError> {
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) || width == 0 || height == 0 {
        return Err(MetalError::InvalidShape(format!(
            "rgb_f32_to_nv12_buf requires positive even dimensions, got {width}x{height}"
        )));
    }
    let params = RawNv12Params {
        width: width as u32,
        height: height as u32,
        frames: frames as u32,
        frame_idx: frame_idx as u32,
        planar_rgb: u32::from(planar_rgb),
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: rgb_f32,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: y_plane,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: uv_plane,
            offset: 0,
            index: 2,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 3,
        },
    ];
    stream.dispatch_threads(
        "rgb_f32_to_nv12_buf",
        false,
        &bindings,
        None,
        ((width / 2) as u32, (height / 2) as u32, 1),
        (16, 16, 1),
    )
}

/// GPU BT.709 limited-range packed RGB24 (`u8 [H, W, 3]`) -> NV12 Y + UV buffer converter (P0-10).
pub fn rgb_u8_to_nv12_buf(
    stream: &mut MetalCommandStream,
    rgb24: &MetalBuffer,
    y_plane: &MetalBuffer,
    uv_plane: &MetalBuffer,
    width: usize,
    height: usize,
) -> Result<(), MetalError> {
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) || width == 0 || height == 0 {
        return Err(MetalError::InvalidShape(format!(
            "rgb_u8_to_nv12_buf requires positive even dimensions, got {width}x{height}"
        )));
    }
    let params = RawNv12Params {
        width: width as u32,
        height: height as u32,
        frames: 1,
        frame_idx: 0,
        planar_rgb: 0,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: rgb24,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: y_plane,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: uv_plane,
            offset: 0,
            index: 2,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 3,
        },
    ];
    stream.dispatch_threads(
        "rgb_u8_to_nv12_buf",
        false,
        &bindings,
        None,
        ((width / 2) as u32, (height / 2) as u32, 1),
        (16, 16, 1),
    )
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
