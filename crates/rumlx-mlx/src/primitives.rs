//! Safe Rust bindings for custom C++ `RumlxMetalPrimitive` operations backed by:
//! - Embedded offline `rumlx_mlx_base.metallib` (Metal 3.2, M1–M6)
//! - Embedded offline `rumlx_mlx_nax.metallib` (Metal 4.0 plural `execution_simdgroups`, M5/M6)
//! - Runtime-JIT compiled Metal 4.0 NAX singular `execution_simdgroup` shaders
//!   (`nax_skinny_qmm`, `m5_gather_qmm_nax`, `oq_a8_nax`), strictly gated by
//!   [`has_nax_jit_consecutive`].

use std::os::raw::c_int;

use crate::array::{MlxArray, default_gpu_stream};
use crate::error::{MlxError, check_status, clear_last_error};
use crate::metallib::{ensure_all_metallibs_loaded, has_nax_jit_consecutive};
use crate::runtime::has_metal4_nax;

/// Smoke-test custom `RumlxMetalPrimitive`: computes elementwise `a + b` (F32).
pub fn smoke_add(a: &MlxArray, b: &MlxArray) -> Result<MlxArray, MlxError> {
    smoke_add_explicit(a, b, has_metal4_nax())
}

/// Smoke-test custom `RumlxMetalPrimitive` with explicit base vs NAX metallib selection.
pub fn smoke_add_explicit(
    a: &MlxArray,
    b: &MlxArray,
    use_nax: bool,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    if use_nax && !has_metal4_nax() {
        return Err(MlxError::InvalidArg(
            "smoke_add_explicit(use_nax=true) requested while Metal 4 NAX is unavailable or disabled"
                .into(),
        ));
    }

    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_smoke_add(&mut res, a.raw(), b.raw(), use_nax, default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "rumlx_prim_smoke_add") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Metal 3.2 `msg` verify QMM (`N >= 16384`, `M in 2..=8`, 4/5/6/8-bit affine).
pub fn verify_msg(
    x: &MlxArray,
    w: &MlxArray,
    scales: &MlxArray,
    biases: &MlxArray,
    group_size: i32,
    bits: i32,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_verify_msg(
            &mut res,
            x.raw(),
            w.raw(),
            scales.raw(),
            biases.raw(),
            group_size as c_int,
            bits as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_verify_msg") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Metal 3.2 `sg8` register `128+q` verify QMM (`M in 1..=8`, 2..=6-bit affine).
pub fn verify_sg8(
    x: &MlxArray,
    w: &MlxArray,
    scales: &MlxArray,
    biases: &MlxArray,
    group_size: i32,
    bits: i32,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_verify_sg8(
            &mut res,
            x.raw(),
            w.raw(),
            scales.raw(),
            biases.raw(),
            group_size as c_int,
            bits as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_verify_sg8") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Metal 3.2 `vk_swiglu_sg8` fused gate+up+SwiGLU `128+q` single-launch MLP.
#[allow(clippy::too_many_arguments)]
pub fn verify_swiglu_sg8(
    x: &MlxArray,
    wg: &MlxArray,
    sg: &MlxArray,
    bg: &MlxArray,
    wu: &MlxArray,
    su: &MlxArray,
    bu: &MlxArray,
    group_size: i32,
    bits: i32,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_verify_swiglu_sg8(
            &mut res,
            x.raw(),
            wg.raw(),
            sg.raw(),
            bg.raw(),
            wu.raw(),
            su.raw(),
            bu.raw(),
            group_size as c_int,
            bits as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_verify_swiglu_sg8") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Metal 3.2 `vk_group_sg8` 2/3/4-way grouped multi-projection single launch
/// supporting mixed bit widths in `{2, 3, 4, 5, 6}` with shared `group_size`.
pub fn verify_group_sg8(
    x: &MlxArray,
    projections: &[(&MlxArray, &MlxArray, &MlxArray, i32)],
    group_size: i32,
) -> Result<Vec<MlxArray>, MlxError> {
    let count = projections.len();
    if !(2..=4).contains(&count) {
        return Err(MlxError::InvalidArg(format!(
            "verify_group_sg8 expects 2..=4 projections, got {count}"
        )));
    }
    let _ = ensure_all_metallibs_loaded()?;

    let mut raw_outs: Vec<mlx_sys::mlx_array> =
        (0..count).map(|_| MlxArray::new_empty_raw()).collect();
    let ws: Vec<mlx_sys::mlx_array> = projections.iter().map(|p| p.0.raw()).collect();
    let ss: Vec<mlx_sys::mlx_array> = projections.iter().map(|p| p.1.raw()).collect();
    let bs: Vec<mlx_sys::mlx_array> = projections.iter().map(|p| p.2.raw()).collect();
    let bits: Vec<c_int> = projections.iter().map(|p| p.3 as c_int).collect();

    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_verify_group_sg8(
            raw_outs.as_mut_ptr(),
            count as c_int,
            x.raw(),
            ws.as_ptr(),
            ss.as_ptr(),
            bs.as_ptr(),
            bits.as_ptr(),
            group_size as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_verify_group_sg8") {
        for raw in raw_outs {
            unsafe { mlx_sys::mlx_array_free(raw) };
        }
        return Err(e);
    }
    Ok(raw_outs
        .into_iter()
        .map(|raw| unsafe { MlxArray::from_raw(raw) })
        .collect())
}

/// Metal 3.2 `row_exact_qmv` single or 2/3/4-way grouped bit-exact M=1
/// MLX v0.32.5 `qmv_fast` / `qmv` arithmetic.
pub fn row_exact_qmv(
    x: &MlxArray,
    projections: &[(&MlxArray, &MlxArray, &MlxArray)],
    group_size: i32,
    bits: i32,
    fast_layout: bool,
) -> Result<Vec<MlxArray>, MlxError> {
    let count = projections.len();
    if !(1..=4).contains(&count) {
        return Err(MlxError::InvalidArg(format!(
            "row_exact_qmv expects 1..=4 projections, got {count}"
        )));
    }
    let _ = ensure_all_metallibs_loaded()?;

    let mut raw_outs: Vec<mlx_sys::mlx_array> =
        (0..count).map(|_| MlxArray::new_empty_raw()).collect();
    let ws: Vec<mlx_sys::mlx_array> = projections.iter().map(|p| p.0.raw()).collect();
    let ss: Vec<mlx_sys::mlx_array> = projections.iter().map(|p| p.1.raw()).collect();
    let bs: Vec<mlx_sys::mlx_array> = projections.iter().map(|p| p.2.raw()).collect();

    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_row_exact_qmv(
            raw_outs.as_mut_ptr(),
            count as c_int,
            x.raw(),
            ws.as_ptr(),
            ss.as_ptr(),
            bs.as_ptr(),
            group_size as c_int,
            bits as c_int,
            fast_layout,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_row_exact_qmv") {
        for raw in raw_outs {
            unsafe { mlx_sys::mlx_array_free(raw) };
        }
        return Err(e);
    }
    Ok(raw_outs
        .into_iter()
        .map(|raw| unsafe { MlxArray::from_raw(raw) })
        .collect())
}

/// Metal 3.2 Stage-A INT8 activation quantizer for `oq_a8_nax`.
pub fn oq_a8_quantize(
    x: &MlxArray,
    act_mode: i32,
    v8_permute: bool,
) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut qa = MlxArray::new_empty_raw();
    let mut sa = MlxArray::new_empty_raw();
    let mut ra = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_oq_a8_quantize(
            &mut qa,
            &mut sa,
            &mut ra,
            x.raw(),
            act_mode as c_int,
            v8_permute,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_oq_a8_quantize") {
        unsafe {
            mlx_sys::mlx_array_free(qa);
            mlx_sys::mlx_array_free(sa);
            mlx_sys::mlx_array_free(ra);
        }
        return Err(e);
    }
    Ok(unsafe {
        (
            MlxArray::from_raw(qa),
            MlxArray::from_raw(sa),
            MlxArray::from_raw(ra),
        )
    })
}

/// Metal 4.0 NAX runtime-JIT `nax_skinny_qmm` (`M in 9..=48`, 4/5/6/8-bit GS64).
pub fn nax_skinny_qmm(
    x: &MlxArray,
    w: &MlxArray,
    scales: &MlxArray,
    biases: &MlxArray,
    bits: i32,
) -> Result<MlxArray, MlxError> {
    if !has_nax_jit_consecutive() {
        return Err(MlxError::InvalidArg(
            "nax_skinny_qmm requested while Metal 4 NAX JIT is unavailable or disabled".into(),
        ));
    }
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_nax_skinny_qmm(
            &mut res,
            x.raw(),
            w.raw(),
            scales.raw(),
            biases.raw(),
            bits as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_nax_skinny_qmm") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Metal 4.0 NAX runtime-JIT `oq_a8_nax` INT8-activation GEMM (AF4/5/6/8G64).
#[allow(clippy::too_many_arguments)]
pub fn oq_a8_nax_qmm(
    qa: &MlxArray,
    sa: &MlxArray,
    ra: &MlxArray,
    w: &MlxArray,
    scales: &MlxArray,
    biases: &MlxArray,
    bits: i32,
    act_mode: i32,
) -> Result<MlxArray, MlxError> {
    if !has_nax_jit_consecutive() {
        return Err(MlxError::InvalidArg(
            "oq_a8_nax_qmm requested while Metal 4 NAX JIT is unavailable or disabled".into(),
        ));
    }
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_oq_a8_nax_qmm(
            &mut res,
            qa.raw(),
            sa.raw(),
            ra.raw(),
            w.raw(),
            scales.raw(),
            biases.raw(),
            bits as c_int,
            act_mode as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_oq_a8_nax_qmm") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Metal 4.0 NAX runtime-JIT `m5_gather_qmm_nax` segmented single-expert MoE
/// gather QMM with optional fused SwiGLU epilogue (`epi = 1`) and zero-copy
/// `row_map` (`use_row_map = true`), binding 1-expert views (`data_size` shrunk
/// by `1/E >= 8` elements) to avoid MLX's 50 MiB command buffer flush.
#[allow(clippy::too_many_arguments)]
pub fn m5_gather_qmm_nax(
    x: &MlxArray,
    w_view: &MlxArray,
    scales_view: &MlxArray,
    biases_view: &MlxArray,
    sorted_indices: &MlxArray,
    row_map: &MlxArray,
    num_experts: i32,
    n_out: i32,
    k_in: i32,
    group_size: i32,
    bits: i32,
    epi: i32,
    use_row_map: bool,
) -> Result<MlxArray, MlxError> {
    if !has_nax_jit_consecutive() {
        return Err(MlxError::InvalidArg(
            "m5_gather_qmm_nax requested while Metal 4 NAX JIT is unavailable or disabled".into(),
        ));
    }
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_m5_gather_qmm_nax(
            &mut res,
            x.raw(),
            w_view.raw(),
            scales_view.raw(),
            biases_view.raw(),
            sorted_indices.raw(),
            row_map.raw(),
            num_experts as c_int,
            n_out as c_int,
            k_in as c_int,
            group_size as c_int,
            bits as c_int,
            epi as c_int,
            use_row_map,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_m5_gather_qmm_nax") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}
