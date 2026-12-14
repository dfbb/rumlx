//! Unified verify-shape & M5 NAX quantized matrix multiplication dispatch:
//! - [`QmmDispatchMode`] + RAII guard [`with_qmm_dispatch_mode`]
//! - Thread-local kernel hit probe ([`VerifyQmmKernelKind`],
//!   [`verify_qmm_last_dispatched_kernel`], [`verify_qmm_dispatch_count`])
//! - Automatic dispatch for [`QuantizedLinear::forward`] across:
//!   - `msg` (`N >= 16384`, `M in 2..=8` & 2-tile `9..=16`, 4/5/6/8-bit affine)
//!   - `sg8` (`M in 2..=8` & 2-tile `9..=16`, 2/3/4/5/6/8-bit affine, `N % 8 == 0`)
//!   - `row_exact_qmv` (`VerifyRowExact` bit-exact M=1 `qmv_fast`/`qmv` arithmetic)
//!   - `nax_skinny_qmm` (M5/M6 `M in 9..=48`, 4/5/6/8-bit GS64/GS128, `N >= 32`, `N % 32 == 0`)
//!   - `oq_a8_nax` (M5/M6 whitelist `AF4/5/6/8G64` long Prefill `M >= 128`)
//! - Carrier-safe [`grouped_linear_forward`] (`row_exact_qmv` / `vk_group_sg8` +
//!   mixed Dense/Quantized splitting) and [`swiglu_mlp_forward_dispatched`]
//!   (`vk_swiglu_sg8`).
//! - M5 NAX segmented MoE helper [`m5_gather_qmm_nax_dispatch`].

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::kernels::elementwise::fused_swiglu;
use crate::metallib::has_nax_jit_consecutive;
use crate::nn::linear::{MaybeQuantizedLinear, QuantizedLinear};
use crate::ops;
use crate::primitives;
use crate::quant::QuantMode;

/// NVFP4 tensor-level scale normalization divisor (`F8E4M3_MAX * F4E2M1_MAX = 448 * 6`).
const NVFP4_GLOBAL_SCALE_DIVISOR: f32 = 2688.0;

/// Thread-local dispatch policy for quantized matrix multiplications.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QmmDispatchMode {
    /// Standard decode & prefill dispatch (enables `oq_a8_nax` on M5/M6 `M >= 128`).
    #[default]
    Normal,
    /// Speculative verification fast-path dispatch (`msg`, `sg8`, `vk_group_sg8`,
    /// `vk_swiglu_sg8`, `nax_skinny_qmm`, `oq_a8_nax`).
    VerifyFast,
    /// Row-exact speculative verification (`row_exact_qmv`), guaranteeing every row
    /// matches `M=1` serial decode `quantized_matmul` bit-for-bit.
    VerifyRowExact,
}

/// Identifies the concrete kernel path actually taken by a QMM / MoE dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VerifyQmmKernelKind {
    StockQuantizedMatmul,
    Msg,
    Sg8,
    VkGroupSg8,
    VkSwigluSg8,
    RowExactQmv,
    RowExactQmvGroup,
    NaxSkinnyQmm,
    OqA8Nax,
    M5GatherQmmNax,
    M5GatherQmmNaxSwiglu,
    MoeInlineRouterGateUp,
    MoeRoutedDecodeVerify,
}

#[derive(Default)]
struct DispatchStats {
    last: Option<VerifyQmmKernelKind>,
    counts: HashMap<VerifyQmmKernelKind, u64>,
}

thread_local! {
    static QMM_DISPATCH_MODE: Cell<QmmDispatchMode> = const { Cell::new(QmmDispatchMode::Normal) };
    static QMM_DISPATCH_STATS: RefCell<DispatchStats> = RefCell::new(DispatchStats::default());
}

struct ModeResetGuard {
    prev: QmmDispatchMode,
}

impl Drop for ModeResetGuard {
    fn drop(&mut self) {
        QMM_DISPATCH_MODE.with(|c| c.set(self.prev));
    }
}

/// Returns the active thread-local [`QmmDispatchMode`].
#[inline]
pub fn current_qmm_dispatch_mode() -> QmmDispatchMode {
    QMM_DISPATCH_MODE.with(Cell::get)
}

/// Runs `f` with the thread-local [`QmmDispatchMode`] armed to `mode`, restoring
/// the previous mode via RAII even on panic or early `?` return.
pub fn with_qmm_dispatch_mode<F, R>(mode: QmmDispatchMode, f: F) -> R
where
    F: FnOnce() -> R,
{
    let prev = QMM_DISPATCH_MODE.with(|c| c.replace(mode));
    let _guard = ModeResetGuard { prev };
    f()
}

/// Resets the thread-local kernel dispatch statistics and last-dispatched probe.
pub fn reset_verify_qmm_dispatch_stats() {
    QMM_DISPATCH_STATS.with(|s| {
        let mut st = s.borrow_mut();
        st.last = None;
        st.counts.clear();
    });
}

/// Returns the most recently dispatched QMM/MoE kernel kind on this thread.
pub fn verify_qmm_last_dispatched_kernel() -> Option<VerifyQmmKernelKind> {
    QMM_DISPATCH_STATS.with(|s| s.borrow().last)
}

/// Returns the number of times `kind` was dispatched on this thread since reset.
pub fn verify_qmm_dispatch_count(kind: VerifyQmmKernelKind) -> u64 {
    QMM_DISPATCH_STATS.with(|s| s.borrow().counts.get(&kind).copied().unwrap_or(0))
}

#[inline]
pub(crate) fn record_dispatched_kernel(kind: VerifyQmmKernelKind) {
    QMM_DISPATCH_STATS.with(|s| {
        let mut st = s.borrow_mut();
        st.last = Some(kind);
        *st.counts.entry(kind).or_insert(0) += 1;
    });
}

/// Exact MLX v0.32.5 `qmv_fast` K-alignment predicate (`quantized.cpp:151,487`):
/// `K % (pack_factor * (bits == 2 ? 1 : 2) * 32) == 0` (512 for 2/3/4/5-bit, 256 for 6/8-bit).
#[inline]
pub fn mlx_qmv_fast_layout_for_bits(k: i32, bits: i32) -> bool {
    let pack = match bits {
        3 | 5 => 8,
        6 => 4,
        _ => 32 / bits,
    };
    let align = pack * if bits == 2 { 1 } else { 2 } * 32;
    k % align == 0
}

/// Legacy helper kept for backward compatibility (4-bit `K % 512 == 0 && N % 8 == 0`).
#[inline]
pub fn mlx_qmv_fast_layout(k: i32, n: i32) -> bool {
    n % 8 == 0 && k % 512 == 0
}

fn affine_common_eligible<'a>(
    ql: &'a QuantizedLinear,
    x: &MlxArray,
) -> Option<(i32, i32, i32, &'a MlxArray)> {
    if ql.mode != QuantMode::Affine || ql.global_scale.is_some() {
        return None;
    }
    let biases = ql.biases.as_ref()?;
    let dtype = x.dtype();
    if !matches!(dtype, Dtype::BFloat16 | Dtype::Float16)
        || x.ndim() < 2
        || ql.weight.dtype() != Dtype::UInt32
        || ql.weight.ndim() != 2
        || ql.scales.dtype() != dtype
        || biases.dtype() != dtype
        || !matches!(ql.group_size, 32 | 64 | 128)
    {
        return None;
    }
    let k = *x.shape().last()?;
    if k <= 0 || k != ql.in_features() || k % ql.group_size != 0 {
        return None;
    }
    let n = ql.out_features();
    if n <= 0 {
        return None;
    }
    let m = (x.size() / (k as usize)) as i32;
    if m <= 0 {
        return None;
    }
    Some((m, n, k, biases))
}

fn row_exact_eligible(bits: i32, gs: i32, k: i32, _n: i32) -> bool {
    if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) || !matches!(gs, 32 | 64 | 128) || k % 8 != 0 {
        return false;
    }
    // MLX routes K in {64, 128} with power-of-2 bits to `qmv_quad` instead of `qmv`.
    if matches!(k, 64 | 128) && matches!(bits, 2 | 4 | 8) {
        return false;
    }
    let fast = mlx_qmv_fast_layout_for_bits(k, bits);
    let pack = if bits == 3 || bits == 5 {
        8
    } else if bits == 6 {
        4
    } else {
        32 / bits
    };
    let vpt = pack * if fast && bits > 2 { 2 } else { 1 };
    gs % vpt == 0
}

fn apply_linear_bias(out: MlxArray, bias: Option<&MlxArray>) -> Result<MlxArray, MlxError> {
    match bias {
        Some(b) => {
            if b.dtype() == out.dtype() {
                out.add(b)
            } else {
                let b_cast = b.astype(out.dtype())?;
                out.add(&b_cast)
            }
        }
        None => Ok(out),
    }
}

fn stock_quantized_linear_raw(ql: &QuantizedLinear, x: &MlxArray) -> Result<MlxArray, MlxError> {
    record_dispatched_kernel(VerifyQmmKernelKind::StockQuantizedMatmul);
    let raw_out = ops::quantized_matmul(
        x,
        &ql.weight,
        &ql.scales,
        ql.biases.as_ref(),
        true,
        Some(ql.group_size),
        Some(ql.bits),
        ql.mode.as_str(),
    )?;
    if ql.mode == QuantMode::Nvfp4
        && let Some(gs) = &ql.global_scale
    {
        let scale = gs
            .astype(Dtype::Float32)?
            .div(&MlxArray::from_f32(NVFP4_GLOBAL_SCALE_DIVISOR))?;
        let out_dtype = raw_out.dtype();
        return if out_dtype == Dtype::Float32 {
            raw_out.mul(&scale)
        } else {
            raw_out
                .astype(Dtype::Float32)?
                .mul(&scale)?
                .astype(out_dtype)
        };
    }
    Ok(raw_out)
}

#[inline]
fn nax_skinny_eligible(bits: i32, group_size: i32, m: i32, n: i32, k: i32) -> bool {
    (9..=48).contains(&m)
        && matches!(bits, 4 | 5 | 6 | 8)
        && matches!(group_size, 64 | 128)
        && k % group_size == 0
        && k % 64 == 0
        && n >= 32
        && n % 32 == 0
}

fn oq_a8_nax_linear_raw(
    ql: &QuantizedLinear,
    biases: &MlxArray,
    x: &MlxArray,
) -> Result<MlxArray, MlxError> {
    // AF8G64 uses GS64 activation scaling + natural K order + checkpoint [N, groups] metadata.
    // AF4/AF5G64 uses rowwise activation scaling + v8 permuted K order + [groups, N] metadata.
    let (act_mode, v8_permute) = if ql.bits == 8 { (1, false) } else { (0, true) };
    let (qa, sa, ra) = primitives::oq_a8_quantize(x, act_mode, v8_permute)?;
    let (scales_for_kernel, biases_for_kernel) = if ql.bits == 8 {
        (ql.scales.clone(), biases.clone())
    } else {
        (
            ql.scales.transpose()?.contiguous()?,
            biases.transpose()?.contiguous()?,
        )
    };
    record_dispatched_kernel(VerifyQmmKernelKind::OqA8Nax);
    primitives::oq_a8_nax_qmm(
        &qa,
        &sa,
        &ra,
        &ql.weight,
        &scales_for_kernel,
        &biases_for_kernel,
        ql.bits,
        act_mode,
    )
}

/// Automatic dispatch entry point for [`QuantizedLinear::forward`].
pub fn quantized_linear_forward_dispatched(
    ql: &QuantizedLinear,
    x: &MlxArray,
) -> Result<MlxArray, MlxError> {
    let mode = current_qmm_dispatch_mode();

    if let Some((m, n, k, biases)) = affine_common_eligible(ql, x) {
        let has_metal4 = crate::runtime::has_metal4_nax();
        let has_nax = has_nax_jit_consecutive();

        match mode {
            QmmDispatchMode::VerifyRowExact => {
                if (2..=16).contains(&m) && row_exact_eligible(ql.bits, ql.group_size, k, n) {
                    let fast = mlx_qmv_fast_layout_for_bits(k, ql.bits);
                    record_dispatched_kernel(VerifyQmmKernelKind::RowExactQmv);
                    let mut outs = primitives::row_exact_qmv(
                        x,
                        &[(&ql.weight, &ql.scales, biases)],
                        ql.group_size,
                        ql.bits,
                        fast,
                    )?;
                    return apply_linear_bias(outs.pop().unwrap(), ql.bias.as_ref());
                } else if m > 1 {
                    // Fallback row-by-row 1-row stock QMM so row-exactness is preserved even outside kernel envelope.
                    let lead = x.shape()[..x.ndim() - 1].to_vec();
                    let flat = x.reshape(&[m, k])?;
                    let mut rows = Vec::with_capacity(m as usize);
                    for r in 0..m {
                        let xr = flat.slice_axis(0, r, r + 1)?;
                        rows.push(stock_quantized_linear_raw(ql, &xr)?);
                    }
                    let row_refs: Vec<&MlxArray> = rows.iter().collect();
                    let mut out_shape = lead;
                    out_shape.push(n);
                    let y = ops::concatenate(&row_refs, 0)?.reshape(&out_shape)?;
                    return apply_linear_bias(y, ql.bias.as_ref());
                }
            }
            QmmDispatchMode::VerifyFast => {
                // 1. Large-vocab lm_head `msg` kernel: strictly M in 2..=4 (`M>=5` is slower
                //    than stock MLX v0.32.5 NAX QMM by 1.35-2.43x), N >= 16384, 4/5/6/8-bit affine.
                if n >= 16384
                    && (2..=4).contains(&m)
                    && matches!(ql.bits, 4 | 5 | 6 | 8)
                    && k % 8 == 0
                {
                    record_dispatched_kernel(VerifyQmmKernelKind::Msg);
                    let y = primitives::verify_msg(
                        x,
                        &ql.weight,
                        &ql.scales,
                        biases,
                        ql.group_size,
                        ql.bits,
                    )?;
                    return apply_linear_bias(y, ql.bias.as_ref());
                }

                // 2. Narrow-batch `sg8` (M1–M4 / non-NAX ONLY!):
                //    On M5/M6 Metal 4 NAX, MLX v0.32.5 stock `quantized_matmul` runs hardware NAX
                //    and beats Metal 3.2 `sg8` by 1.3-1.75x while avoiding 4-bit BF16 cancellation.
                if !has_metal4
                    && (2..=8).contains(&m)
                    && matches!(ql.bits, 2..=6 | 8)
                    && n >= 8
                    && n % 8 == 0
                {
                    record_dispatched_kernel(VerifyQmmKernelKind::Sg8);
                    let y = primitives::verify_sg8(
                        x,
                        &ql.weight,
                        &ql.scales,
                        biases,
                        ql.group_size,
                        ql.bits,
                    )?;
                    return apply_linear_bias(y, ql.bias.as_ref());
                }

                // 3. M5/M6 NAX skinny QMM: M in 9..=48, bits 4/5/6/8 GS64/GS128, N >= 32, N % 32 == 0
                if has_nax && nax_skinny_eligible(ql.bits, ql.group_size, m, n, k) {
                    record_dispatched_kernel(VerifyQmmKernelKind::NaxSkinnyQmm);
                    let y = primitives::nax_skinny_qmm(
                        x,
                        &ql.weight,
                        &ql.scales,
                        biases,
                        ql.group_size,
                        ql.bits,
                    )?;
                    return apply_linear_bias(y, ql.bias.as_ref());
                }

                // 4. M1–M4 / NAX-disabled 2-tile `sg8` for M in 9..=16
                //    (splits into 2 zero-copy 8-row dispatches inside eval_gpu).
                if !has_metal4
                    && (9..=16).contains(&m)
                    && matches!(ql.bits, 2..=6 | 8)
                    && n >= 8
                    && n % 8 == 0
                {
                    record_dispatched_kernel(VerifyQmmKernelKind::Sg8);
                    let y = primitives::verify_sg8(
                        x,
                        &ql.weight,
                        &ql.scales,
                        biases,
                        ql.group_size,
                        ql.bits,
                    )?;
                    return apply_linear_bias(y, ql.bias.as_ref());
                }

                // 5. M5/M6 NAX INT8-activation Prefill whitelist: M >= 128, AF4/5/6/8G64
                if has_nax
                    && m >= 128
                    && matches!(ql.bits, 4 | 5 | 6 | 8)
                    && ql.group_size == 64
                    && k % 64 == 0
                    && n % 64 == 0
                {
                    let y = oq_a8_nax_linear_raw(ql, biases, x)?;
                    return apply_linear_bias(y, ql.bias.as_ref());
                }
            }
            QmmDispatchMode::Normal => {
                // M5/M6 NAX INT8-activation Prefill whitelist: M >= 128, AF4/5/6/8G64
                if has_nax
                    && m >= 128
                    && matches!(ql.bits, 4 | 5 | 6 | 8)
                    && ql.group_size == 64
                    && k % 64 == 0
                    && n % 64 == 0
                {
                    let y = oq_a8_nax_linear_raw(ql, biases, x)?;
                    return apply_linear_bias(y, ql.bias.as_ref());
                }
            }
        }
    }

    let raw = stock_quantized_linear_raw(ql, x)?;
    apply_linear_bias(raw, ql.bias.as_ref())
}

/// Carrier-safe multi-projection forward sharing input `x`.
///
/// Inspects each layer's carrier (`Dense` vs `Quantized`, quantization bits/GS/bias),
/// fuses compatible quantized subsets into single-launch `row_exact_qmv` (in
/// `VerifyRowExact`) or `vk_group_sg8` (in `VerifyFast`, supporting mixed 2..=6-bit
/// projections with shared GS), and safely projects remaining / mixed carriers
/// independently while preserving exact output ordering.
pub fn grouped_linear_forward(
    layers: &[&MaybeQuantizedLinear],
    x: &MlxArray,
) -> Result<Vec<MlxArray>, MlxError> {
    if layers.is_empty() {
        return Ok(Vec::new());
    }
    if layers.len() == 1 {
        return Ok(vec![layers[0].forward(x)?]);
    }

    let mode = current_qmm_dispatch_mode();
    let dtype = x.dtype();
    let mut results: Vec<Option<MlxArray>> = vec![None; layers.len()];

    if matches!(dtype, Dtype::BFloat16 | Dtype::Float16) && x.ndim() >= 2 {
        let k = *x.shape().last().unwrap();
        let m = if k > 0 {
            (x.size() / (k as usize)) as i32
        } else {
            0
        };

        match mode {
            QmmDispatchMode::VerifyRowExact if (2..=16).contains(&m) => {
                // Bucket compatible bias-free affine quantized layers by (bits, gs, fast_layout).
                let mut buckets: Vec<((i32, i32, bool), Vec<usize>)> = Vec::new();
                for (idx, layer) in layers.iter().enumerate() {
                    if let MaybeQuantizedLinear::Quantized(ql) = layer
                        && ql.bias.is_none()
                        && let Some((_, n, lk, _)) = affine_common_eligible(ql, x)
                        && lk == k
                        && row_exact_eligible(ql.bits, ql.group_size, k, n)
                    {
                        let key = (ql.bits, ql.group_size, mlx_qmv_fast_layout_for_bits(k, ql.bits));
                        if let Some((_, list)) = buckets.iter_mut().find(|(bk, _)| *bk == key) {
                            list.push(idx);
                        } else {
                            buckets.push((key, vec![idx]));
                        }
                    }
                }
                for ((bits, gs, fast), idxs) in buckets {
                    if idxs.len() < 2 {
                        continue;
                    }
                    for chunk in idxs.chunks(4) {
                        if chunk.len() < 2 {
                            continue;
                        }
                        let mut parts = Vec::with_capacity(chunk.len());
                        for &i in chunk {
                            if let MaybeQuantizedLinear::Quantized(ql) = layers[i] {
                                parts.push((&ql.weight, &ql.scales, ql.biases.as_ref().unwrap()));
                            }
                        }
                        record_dispatched_kernel(VerifyQmmKernelKind::RowExactQmvGroup);
                        let outs = primitives::row_exact_qmv(x, &parts, gs, bits, fast)?;
                        for (&i, out) in chunk.iter().zip(outs) {
                            results[i] = Some(out);
                        }
                    }
                }
            }
            QmmDispatchMode::VerifyFast if (2..=16).contains(&m) && !crate::runtime::has_metal4_nax() => {
                // M1–M4 / non-NAX ONLY: bucket compatible bias-free affine quantized layers
                // ({2,3,4,5,6,8}-bit) by shared GS into `vk_group_sg8`.
                // On M5/M6 Metal 4 NAX, skip `vk_group_sg8` so layers run native hardware NAX QMM
                // (or load-time concatenated single `QuantizedLinear`), avoiding the 1.49-1.75x
                // regression and 4-bit BF16 cancellation.
                let mut buckets: Vec<(i32, Vec<usize>)> = Vec::new();
                for (idx, layer) in layers.iter().enumerate() {
                    if let MaybeQuantizedLinear::Quantized(ql) = layer
                        && ql.bias.is_none()
                        && matches!(ql.bits, 2..=6 | 8)
                        && let Some((_, n, lk, _)) = affine_common_eligible(ql, x)
                        && lk == k
                        && n % 8 == 0
                    {
                        if let Some((_, list)) =
                            buckets.iter_mut().find(|(bgs, _)| *bgs == ql.group_size)
                        {
                            list.push(idx);
                        } else {
                            buckets.push((ql.group_size, vec![idx]));
                        }
                    }
                }
                for (gs, idxs) in buckets {
                    if idxs.len() < 2 {
                        continue;
                    }
                    for chunk in idxs.chunks(4) {
                        if chunk.len() < 2 {
                            continue;
                        }
                        let mut parts = Vec::with_capacity(chunk.len());
                        for &i in chunk {
                            if let MaybeQuantizedLinear::Quantized(ql) = layers[i] {
                                parts.push((
                                    &ql.weight,
                                    &ql.scales,
                                    ql.biases.as_ref().unwrap(),
                                    ql.bits,
                                ));
                            }
                        }
                        record_dispatched_kernel(VerifyQmmKernelKind::VkGroupSg8);
                        let outs = primitives::verify_group_sg8(x, &parts, gs)?;
                        for (&i, out) in chunk.iter().zip(outs) {
                            results[i] = Some(out);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Independently project any remaining layers (Dense, mixed carriers, singletons, etc.).
    let mut final_outs = Vec::with_capacity(layers.len());
    for (idx, slot) in results.into_iter().enumerate() {
        match slot {
            Some(y) => final_outs.push(y),
            None => final_outs.push(layers[idx].forward(x)?),
        }
    }
    Ok(final_outs)
}

/// Fused SwiGLU MLP projection `silu(gate(x)) * up(x)` using 1-launch `vk_swiglu_sg8`
/// in `VerifyFast` (`M in 2..=8`, plus 2-tile `M in 9..=16` when not using `nax_skinny_qmm`)
/// when `gate` and `up` share compatible affine quantization (`bits in {2,3,4,5,6,8}`),
/// or `grouped_forward` + `fused_swiglu` otherwise.
pub fn swiglu_mlp_forward_dispatched(
    gate: &MaybeQuantizedLinear,
    up: &MaybeQuantizedLinear,
    x: &MlxArray,
) -> Result<MlxArray, MlxError> {
    if current_qmm_dispatch_mode() == QmmDispatchMode::VerifyFast
        && !crate::runtime::has_metal4_nax()
        && let (MaybeQuantizedLinear::Quantized(gq), MaybeQuantizedLinear::Quantized(uq)) =
            (gate, up)
        && gq.bias.is_none()
        && uq.bias.is_none()
        && gq.bits == uq.bits
        && gq.group_size == uq.group_size
        && matches!(gq.bits, 2..=6 | 8)
        && let (Some((m, gn, gk, gb)), Some((_, un, uk, ub))) = (
            affine_common_eligible(gq, x),
            affine_common_eligible(uq, x),
        )
        && gn == un
        && gk == uk
        && gn % 8 == 0
        && (2..=16).contains(&m)
    {
        record_dispatched_kernel(VerifyQmmKernelKind::VkSwigluSg8);
        return primitives::verify_swiglu_sg8(
            x,
            &gq.weight,
            &gq.scales,
            gb,
            &uq.weight,
            &uq.scales,
            ub,
            gq.group_size,
            gq.bits,
        );
    }

    let mut outs = grouped_linear_forward(&[gate, up], x)?;
    let up_out = outs.pop().unwrap();
    let gate_out = outs.pop().unwrap();
    fused_swiglu(&gate_out, &up_out)
}

/// Dispatches M5/M6 NAX segmented single-expert MoE `gather_qmm` (with optional
/// fused SwiGLU epilogue `epi = 1` and zero-copy `row_map`) using 1-expert views
/// to bypass MLX's 50 MiB command buffer auto-flush.
///
/// Returns `Ok(None)` if NAX JIT is unavailable/disabled or shapes fall outside
/// supported affine NAX geometry so callers fall back cleanly.
#[allow(clippy::too_many_arguments)]
pub fn m5_gather_qmm_nax_dispatch(
    x: &MlxArray,
    w_view: &MlxArray,
    scales_view: &MlxArray,
    biases_view: &MlxArray,
    sorted_indices: &MlxArray,
    row_map: Option<&MlxArray>,
    num_experts: i32,
    n_out: i32,
    k_in: i32,
    group_size: i32,
    bits: i32,
    epi: i32,
) -> Result<Option<MlxArray>, MlxError> {
    if !has_nax_jit_consecutive() {
        return Ok(None);
    }
    let dtype = x.dtype();
    if !matches!(dtype, Dtype::BFloat16 | Dtype::Float16)
        || !matches!(bits, 4 | 5 | 6 | 8)
        || !matches!(group_size, 32 | 64 | 128)
        || num_experts <= 0
        || num_experts > 2048
        || n_out <= 0
        || n_out % 32 != 0
        || k_in <= 0
        || k_in % 32 != 0
        || k_in % group_size != 0
        || scales_view.dtype() != dtype
        || biases_view.dtype() != dtype
        || (epi != 0 && n_out % 64 != 0)
    {
        return Ok(None);
    }

    let idx_u32 = if sorted_indices.dtype() == Dtype::UInt32 {
        sorted_indices.clone()
    } else {
        sorted_indices.astype(Dtype::UInt32)?
    };
    let (use_row_map, rmap_u32) = match row_map {
        Some(rm) => {
            let r = if rm.dtype() == Dtype::UInt32 {
                rm.clone()
            } else {
                rm.astype(Dtype::UInt32)?
            };
            (true, r)
        }
        None => (false, idx_u32.clone()),
    };

    record_dispatched_kernel(if epi != 0 {
        VerifyQmmKernelKind::M5GatherQmmNaxSwiglu
    } else {
        VerifyQmmKernelKind::M5GatherQmmNax
    });

    let out = primitives::m5_gather_qmm_nax(
        x,
        w_view,
        scales_view,
        biases_view,
        &idx_u32,
        &rmap_u32,
        num_experts,
        n_out,
        k_in,
        group_size,
        bits,
        epi,
        use_row_map,
    )?;
    Ok(Some(out))
}
