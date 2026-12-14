//! Real-time GGUF `MDGG0001` & native-row Metal 3.2 / Metal 4.0 NAX compute
//! dispatchers and thread-local kernel-hit telemetry.
//!
//! Dispatch matrix:
//! - Linear (`MaybeQuantizedLinear::Gguf`):
//!   - `M in 1..=2` -> `gguf_column` (`rumlx_mlx_base.metallib`, M1–M6)
//!   - `M >= 4` on M5/M6 (`has_metal4_nax()`):
//!     - `M >= 32`, `K % 64 == 0`, format in `{Q8_0, AF4G64, AF5G64, AF8G64}` -> `gguf_staged_nax_int8`
//!     - Otherwise (all non-whitelisted formats including `IQ3_XXS`, `IQ4_NL`, `Q4_K`, `Q5_K`,
//!       `Q6_K`, `IQ2_S`, `IQ3_S`, `BF16`, `MXFP4`, `NVFP4`, ...) -> `gguf_staged_nax` (BF16/FP16 exact)
//!   - `M == 3` or M1–M4 / `RUMLX_FORCE_DISABLE_NAX=1` -> `gguf_sgmatrix` (`rumlx_mlx_base.metallib`)
//! - MoE (`SwitchLinear::Gguf`):
//!   - M5/M6 (`has_metal4_nax()`) -> `moe_gguf_nax` (`rumlx_mlx_nax.metallib`, 16-row tiles + 1-expert views)
//!   - M1–M4 / `RUMLX_FORCE_DISABLE_NAX=1` -> `moe_gguf_base` (`rumlx_mlx_base.metallib`, 16-row tiles + 1-expert views)
//! - Embedding (`MaybeQuantizedEmbedding::Gguf`):
//!   - `gguf_embed_gather` (`rumlx_mlx_base.metallib`, native GGML row gather)

use std::cell::Cell;

use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::gguf::{GgufExperts, GgufLinear, GgufRawEmbedTable};
use crate::ops;
use crate::primitives::{gguf_embed_gather_prim, gguf_linear_prim, moe_gguf_prim};
use crate::runtime::has_metal4_nax;

/// Identifies which real-time GGUF Metal kernel executed a dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgufKernelKind {
    /// Metal 3.2 register-resident column GEMV (`M in 1..=2`).
    Column,
    /// Metal 3.2 universal `simdgroup_matrix<half, 8, 8>` GEMM (`M=3` or non-NAX fallback).
    SgMatrix,
    /// Metal 4.0 NAX exact BF16/FP16 dequantized staged GEMM (`execution_simdgroups<4>`).
    StagedNax,
    /// Metal 4.0 NAX INT8 Prefill GEMM (strict whitelist: `Q8_0`/`AF4G64`/`AF5G64`/`AF8G64`).
    StagedNaxInt8,
    /// Metal 4.0 NAX 16-row single-expert MoE GEMM (`execution_simdgroups<4>`, 1-expert views).
    MoeNax,
    /// Metal 3.2 16-row single-expert MoE GEMM fallback (M1–M4 / NAX-disabled, 1-expert views).
    MoeBase,
    /// Metal 3.2 native GGML row embedding gather (`IQ3_S`, `IQ4_NL`, `Q6_K`, `Q8_0`, ...).
    EmbedGather,
}

/// Thread-local dispatch counters across all real-time GGUF Metal kernels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GgufDispatchCounts {
    pub column: u64,
    pub sgmatrix: u64,
    pub staged_nax: u64,
    pub staged_nax_int8: u64,
    pub moe_nax: u64,
    pub moe_base: u64,
    pub embed_gather: u64,
}

thread_local! {
    static GGUF_DISPATCH_COUNTS: Cell<GgufDispatchCounts> = const { Cell::new(GgufDispatchCounts {
        column: 0,
        sgmatrix: 0,
        staged_nax: 0,
        staged_nax_int8: 0,
        moe_nax: 0,
        moe_base: 0,
        embed_gather: 0,
    }) };
    static GGUF_LAST_DISPATCHED: Cell<Option<GgufKernelKind>> = const { Cell::new(None) };
}

fn record_gguf_dispatch(kind: GgufKernelKind) {
    GGUF_DISPATCH_COUNTS.with(|c| {
        let mut counts = c.get();
        match kind {
            GgufKernelKind::Column => counts.column += 1,
            GgufKernelKind::SgMatrix => counts.sgmatrix += 1,
            GgufKernelKind::StagedNax => counts.staged_nax += 1,
            GgufKernelKind::StagedNaxInt8 => counts.staged_nax_int8 += 1,
            GgufKernelKind::MoeNax => counts.moe_nax += 1,
            GgufKernelKind::MoeBase => counts.moe_base += 1,
            GgufKernelKind::EmbedGather => counts.embed_gather += 1,
        }
        c.set(counts);
    });
    GGUF_LAST_DISPATCHED.with(|l| l.set(Some(kind)));
}

/// Resets thread-local real-time GGUF kernel dispatch counters and last-dispatched kind.
pub fn reset_gguf_kernel_dispatch_stats() {
    GGUF_DISPATCH_COUNTS.with(|c| c.set(GgufDispatchCounts::default()));
    GGUF_LAST_DISPATCHED.with(|l| l.set(None));
}

/// Returns how many times `kind` was dispatched on the current thread since the last reset.
pub fn gguf_kernel_dispatch_count(kind: GgufKernelKind) -> u64 {
    let counts = GGUF_DISPATCH_COUNTS.with(Cell::get);
    match kind {
        GgufKernelKind::Column => counts.column,
        GgufKernelKind::SgMatrix => counts.sgmatrix,
        GgufKernelKind::StagedNax => counts.staged_nax,
        GgufKernelKind::StagedNaxInt8 => counts.staged_nax_int8,
        GgufKernelKind::MoeNax => counts.moe_nax,
        GgufKernelKind::MoeBase => counts.moe_base,
        GgufKernelKind::EmbedGather => counts.embed_gather,
    }
}

/// Returns a snapshot of all thread-local real-time GGUF kernel dispatch counters.
pub fn gguf_kernel_dispatch_counts() -> GgufDispatchCounts {
    GGUF_DISPATCH_COUNTS.with(Cell::get)
}

/// Returns the most recently dispatched real-time GGUF kernel kind on the current thread.
pub fn gguf_kernel_last_dispatched() -> Option<GgufKernelKind> {
    GGUF_LAST_DISPATCHED.with(Cell::get)
}

/// Dispatches a real-time `MDGG0001` linear projection `y = x @ W^T [+ bias]`.
pub fn gguf_linear_forward(linear: &GgufLinear, x: &MlxArray) -> Result<MlxArray, MlxError> {
    let x_shape = x.shape();
    if x_shape.is_empty() {
        return Err(MlxError::ShapeMismatch(
            "gguf_linear_forward: 0-D input is not supported".into(),
        ));
    }
    let k_in = *x_shape.last().unwrap() as usize;
    if k_in != linear.in_features {
        return Err(MlxError::ShapeMismatch(format!(
            "gguf_linear_forward: input last dim {k_in} != linear.in_features {}",
            linear.in_features
        )));
    }
    let m = x.size() / k_in;
    if m == 0 {
        let mut out_shape = x_shape;
        *out_shape.last_mut().unwrap() = linear.out_features as i32;
        return MlxArray::zeros(&out_shape, x.dtype());
    }

    let x_cast;
    let x_ref = match x.dtype() {
        Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32 => x,
        _ => {
            x_cast = x.astype(Dtype::BFloat16)?;
            &x_cast
        }
    };

    let bias_cast;
    let bias_ref = match &linear.bias {
        Some(b) if b.dtype() == x_ref.dtype() => Some(b),
        Some(b) => {
            bias_cast = b.astype(x_ref.dtype())?;
            Some(&bias_cast)
        }
        None => None,
    };

    let (mode, kind) = if m <= 2 {
        (0, GgufKernelKind::Column)
    } else if has_metal4_nax() && m >= 4 {
        if m >= 32
            && linear.in_features.is_multiple_of(64)
            && linear.fmt.is_int8_prefill_whitelisted()
        {
            (3, GgufKernelKind::StagedNaxInt8)
        } else {
            (2, GgufKernelKind::StagedNax)
        }
    } else {
        (1, GgufKernelKind::SgMatrix)
    };

    let out = gguf_linear_prim(
        x_ref,
        &linear.plane0,
        linear.plane1.as_ref(),
        &linear.meta,
        bias_ref,
        linear.out_features as u32,
        linear.in_features as u32,
        linear.fmt.id(),
        mode,
    )?;
    record_gguf_dispatch(kind);
    Ok(out)
}

/// Dispatches a real-time `MDGG0001` segmented MoE projection over `experts`
/// using zero-copy 1-expert views (`experts.one_expert_views`) to bypass MLX's
/// 50 MiB command-buffer auto-flush.
pub fn moe_gguf_switch_apply(
    experts: &GgufExperts,
    x: &MlxArray,
    indices: &MlxArray,
    sorted_indices: bool,
) -> Result<MlxArray, MlxError> {
    let x_shape = x.shape();
    let idx_shape = indices.shape();
    if x_shape.is_empty() || idx_shape.is_empty() {
        return Err(MlxError::ShapeMismatch(
            "moe_gguf_switch_apply: x and indices must have ndim >= 1".into(),
        ));
    }
    let k_in = *x_shape.last().unwrap() as usize;
    if k_in != experts.in_features {
        return Err(MlxError::ShapeMismatch(format!(
            "moe_gguf_switch_apply: x last dim {k_in} != experts.in_features {}",
            experts.in_features
        )));
    }

    let total_routes: usize = idx_shape.iter().map(|&d| d.max(0) as usize).product();
    let x_rows = x.size() / k_in;
    let keep_inner_one = x_shape.len() >= idx_shape.len() + 2 && x_shape[x_shape.len() - 2] == 1;
    let mut target_shape = idx_shape.clone();
    if keep_inner_one {
        target_shape.push(1);
    }
    target_shape.push(experts.out_features as i32);

    if total_routes == 0 {
        return MlxArray::zeros(&target_shape, x.dtype());
    }
    if x_rows == 0 || !total_routes.is_multiple_of(x_rows) {
        return Err(MlxError::ShapeMismatch(format!(
            "moe_gguf_switch_apply: incompatible x_rows={x_rows} for total_routes={total_routes} (x={x_shape:?}, indices={idx_shape:?})"
        )));
    }
    let repeat_k = total_routes / x_rows;

    let x_cast;
    let x_ref = match x.dtype() {
        Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32 => x,
        _ => {
            x_cast = x.astype(Dtype::BFloat16)?;
            &x_cast
        }
    };
    let x_2d = x_ref.reshape(&[x_rows as i32, k_in as i32])?;

    let use_nax = has_metal4_nax();
    let kind = if use_nax {
        GgufKernelKind::MoeNax
    } else {
        GgufKernelKind::MoeBase
    };
    let views = &experts.one_expert_views;

    if sorted_indices && repeat_k == 1 {
        let idx_u32 = indices.flatten(0, -1)?.astype(Dtype::UInt32)?;
        let out_sorted = moe_gguf_prim(
            &x_2d,
            &views.plane0_view,
            views.plane1_view.as_ref(),
            &views.meta_view,
            &idx_u32,
            None,
            experts.num_experts as u32,
            experts.out_features as u32,
            experts.in_features as u32,
            experts.fmt.id(),
            views.expert_stride_p0,
            views.expert_stride_p1,
            views.expert_stride_meta,
            use_nax,
        )?;
        record_gguf_dispatch(kind);
        let out_scaled = apply_gguf_expert_scales(out_sorted, &idx_u32, experts)?;
        return out_scaled.reshape(&target_shape);
    }

    // Zero-copy route sort: build `(idx_sorted, row_map, inv_order)` without copying `x`.
    let idx_flat = indices.flatten(0, -1)?;
    let order = ops::argsort(&idx_flat)?;
    let inv_order = ops::argsort(&order)?;
    let idx_sorted = ops::take_axis(&idx_flat, &order, 0)?.astype(Dtype::UInt32)?;
    let row_map = if repeat_k == 1 {
        order.astype(Dtype::UInt32)?
    } else {
        ops::floor_divide(&order, &MlxArray::from_i32(repeat_k as i32))?.astype(Dtype::UInt32)?
    };

    let out_sorted = moe_gguf_prim(
        &x_2d,
        &views.plane0_view,
        views.plane1_view.as_ref(),
        &views.meta_view,
        &idx_sorted,
        Some(&row_map),
        experts.num_experts as u32,
        experts.out_features as u32,
        experts.in_features as u32,
        experts.fmt.id(),
        views.expert_stride_p0,
        views.expert_stride_p1,
        views.expert_stride_meta,
        use_nax,
    )?;
    record_gguf_dispatch(kind);

    let out_sorted_2d = out_sorted.reshape(&[total_routes as i32, experts.out_features as i32])?;
    let out_scaled_2d = apply_gguf_expert_scales(out_sorted_2d, &idx_sorted, experts)?;
    let out_unsorted = ops::take_axis(&out_scaled_2d, &inv_order, 0)?;
    out_unsorted.reshape(&target_shape)
}

fn apply_gguf_expert_scales(
    out_sorted: MlxArray,
    idx_u32: &MlxArray,
    experts: &GgufExperts,
) -> Result<MlxArray, MlxError> {
    let Some(ref escales) = experts.expert_scales else {
        return Ok(out_sorted);
    };
    let out_dtype = out_sorted.dtype();
    let orig_shape = out_sorted.shape();
    let n_routes = idx_u32.size() as i32;
    let out_2d = out_sorted.reshape(&[n_routes, experts.out_features as i32])?;
    let max_e = MlxArray::from_slice_u32(&[experts.num_experts.saturating_sub(1) as u32], &[])?;
    let num_e = MlxArray::from_slice_u32(&[experts.num_experts as u32], &[])?;
    let safe_idx = ops::minimum(idx_u32, &max_e)?;
    let valid = ops::less(idx_u32, &num_e)?;
    let gathered = ops::take_axis(escales, &safe_idx, 0)?;
    let zero = MlxArray::zeros(&[n_routes], Dtype::Float32)?;
    let row_scales = ops::where_cond(&valid, &gathered, &zero)?.reshape(&[n_routes, 1])?;
    let scaled = ops::multiply(&out_2d.astype(Dtype::Float32)?, &row_scales)?;
    let cast = if out_dtype == Dtype::Float32 {
        scaled
    } else {
        scaled.astype(out_dtype)?
    };
    cast.reshape(&orig_shape)
}

/// Dispatches Metal 3.2 on-the-fly native GGML row gather (`gguf_embed_gather`).
pub fn gguf_embed_gather(
    table: &GgufRawEmbedTable,
    indices: &MlxArray,
    out_dtype: Dtype,
) -> Result<MlxArray, MlxError> {
    let idx_shape = indices.shape();
    if idx_shape.is_empty() {
        return Err(MlxError::ShapeMismatch(
            "gguf_embed_gather: 0-D indices tensor is not supported".into(),
        ));
    }
    let dt_tag = match out_dtype {
        Dtype::BFloat16 => 0,
        Dtype::Float16 => 1,
        Dtype::Float32 => 2,
        other => {
            return Err(MlxError::InvalidArg(format!(
                "gguf_embed_gather: unsupported output dtype {other:?} (expected BFloat16/Float16/Float32)"
            )));
        }
    };
    if indices.size() == 0 {
        let mut out_shape = idx_shape;
        out_shape.push(table.embed_dim as i32);
        return MlxArray::zeros(&out_shape, out_dtype);
    }

    let tok_cast;
    let tok_ref = match indices.dtype() {
        Dtype::Int32 | Dtype::UInt32 => indices,
        _ => {
            tok_cast = indices.astype(Dtype::UInt32)?;
            &tok_cast
        }
    };

    let out = gguf_embed_gather_prim(
        tok_ref,
        &table.raw_rows,
        table.ggml_type as u32,
        table.vocab_size as u32,
        table.embed_dim as u32,
        table.row_bytes as u32,
        dt_tag,
    )?;
    record_gguf_dispatch(GgufKernelKind::EmbedGather);
    Ok(out)
}
